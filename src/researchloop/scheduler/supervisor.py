"""Detached experiment supervisor.

    python -m researchloop.scheduler.supervisor <launch.json>

Started by the scheduler in its own session, so it survives a crash of the runtime. It:
  * runs the experiment argv (never via a shell) in a *new process group*,
  * enforces the timeout and handles cancellation (SIGTERM to the supervisor),
  * samples peak RAM over the whole process tree and peak VRAM via NVML,
  * kills the whole group (and any escaped descendants it saw) and waits until they are gone,
  * writes ``result.json`` atomically as the very last step.

``status.json`` (child pid/pgid) lets recovery kill an orphaned group if the supervisor
itself dies (e.g. SIGKILL / OOM killer).
"""

from __future__ import annotations

import json
import os
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import psutil

from researchloop.experiments.schema import ExperimentKind, ExperimentResult, ExperimentSpec, ExperimentStatus

OOM_MARKERS = ("CUDA out of memory", "OutOfMemoryError", "CUBLAS_STATUS_ALLOC_FAILED",
               "cudaErrorMemoryAllocation", "out of memory")


def atomic_write(path: Path, data: str) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    with open(tmp, "w") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _tree(root: psutil.Process) -> list[psutil.Process]:
    try:
        return [root, *root.children(recursive=True)]
    except psutil.Error:
        return []


def kill_group(pgid: int, extra: dict[int, float], grace_s: float) -> bool:
    """SIGTERM then SIGKILL the process group plus tracked descendants. True if all gone."""
    def alive_procs() -> list[psutil.Process]:
        out = []
        for p in psutil.process_iter(["pid"]):
            try:
                if os.getpgid(p.pid) == pgid and p.status() != psutil.STATUS_ZOMBIE:
                    out.append(p)
            except (psutil.Error, ProcessLookupError, PermissionError):
                continue
        for pid, ctime in extra.items():
            try:
                q = psutil.Process(pid)
                if abs(q.create_time() - ctime) < 0.01 and q.status() != psutil.STATUS_ZOMBIE and q not in out:
                    out.append(q)
            except psutil.Error:
                continue
        return out

    for sig, wait in ((signal.SIGTERM, grace_s), (signal.SIGKILL, 5.0)):
        procs = alive_procs()
        if not procs:
            return True
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, PermissionError):
            pass
        for p in procs:
            try:
                p.send_signal(sig)
            except psutil.Error:
                pass
        _, still = psutil.wait_procs(procs, timeout=wait)
        if not still:
            return not alive_procs()
    return not alive_procs()


def main(launch_path: str) -> int:
    launch = json.loads(Path(launch_path).read_text())
    spec = ExperimentSpec.model_validate(launch["spec"])
    env: dict[str, str] = launch["env"]
    gpu_uuids: list[str] = launch.get("gpu_uuids", [])
    grace = float(launch.get("kill_grace_s", 10))
    interval = float(launch.get("sample_interval_s", 0.5))
    art = Path(spec.artifact_dir)
    art.mkdir(parents=True, exist_ok=True)
    result_path = Path(launch["result_path"])
    status_path = Path(launch["status_path"])
    metrics_file = Path(launch["metrics_file"])

    cancel = {"flag": False}

    def on_term(signum: int, frame: Any) -> None:
        cancel["flag"] = True

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)

    stdout_path, stderr_path = art / "stdout.log", art / "stderr.log"
    res = ExperimentResult(experiment_id=spec.experiment_id, status=ExperimentStatus.FAILED,
                           stdout_path=str(stdout_path), stderr_path=str(stderr_path), gpu_uuids=gpu_uuids,
                           actual_environment={
                               "CUDA_VISIBLE_DEVICES": env.get("CUDA_VISIBLE_DEVICES"),
                               "cwd": spec.working_directory, "argv": spec.command,
                               "python": sys.version.split()[0], "hostname": os.uname().nodename,
                           })
    nv = None
    if gpu_uuids:
        from researchloop.scheduler import nvml as nv  # noqa: PLC0415

        nv.init()
        res.actual_environment["nvidia_driver"] = nv.driver_version()
    base_used = {u: (nv.memory_used_mb(u) or 0.0) for u in gpu_uuids} if nv else {}

    start = time.time()
    res.start_time = start
    try:
        with open(stdout_path, "wb") as out, open(stderr_path, "wb") as err:
            child = subprocess.Popen(spec.command, cwd=spec.working_directory, env=env, stdout=out,
                                     stderr=err, stdin=subprocess.DEVNULL, start_new_session=True,
                                     close_fds=True)
    except OSError as e:
        res.status, res.failure_reason = ExperimentStatus.FAILED, f"launch failed: {e}"
        res.end_time = time.time()
        res.elapsed_time = res.end_time - start
        atomic_write(result_path, res.model_dump_json(indent=2))
        return 0

    pgid = child.pid  # start_new_session -> pgid == pid
    try:
        child_ctime = psutil.Process(child.pid).create_time()
    except psutil.Error:
        child_ctime = 0.0
    atomic_write(status_path, json.dumps({"supervisor_pid": os.getpid(), "child_pid": child.pid,
                                          "child_pgid": pgid, "child_ctime": child_ctime, "start": start}))

    seen: dict[int, float] = {}
    peak_ram = 0.0
    peak_proc_vram = 0.0
    peak_dev_delta = 0.0
    proc_vram_supported = False
    tele_max: dict[str, dict[str, float]] = {}
    timed_out = False
    try:
        root = psutil.Process(child.pid)
    except psutil.Error:
        root = None

    while child.poll() is None:
        if root is not None:
            procs = _tree(root)
            rss = 0.0
            for p in procs:
                try:
                    seen.setdefault(p.pid, p.create_time())
                    rss += p.memory_info().rss
                except psutil.Error:
                    continue
            peak_ram = max(peak_ram, rss / 2**20)
            if nv:
                pids = {p.pid for p in procs}
                total = 0.0
                for u in gpu_uuids:
                    pm = nv.process_memory_mb(u)
                    for pid, mb in pm.items():
                        if pid in pids and mb is not None:
                            proc_vram_supported = True
                            total += mb
                    used = nv.memory_used_mb(u)
                    if used is not None:
                        peak_dev_delta = max(peak_dev_delta, used - base_used.get(u, 0.0))
                    for k, v in nv.telemetry(u).items():
                        if v is not None:
                            d = tele_max.setdefault(u, {})
                            d[f"max_{k}"] = max(d.get(f"max_{k}", v), v)
                peak_proc_vram = max(peak_proc_vram, total)
        if cancel["flag"]:
            break
        if time.time() - start > spec.timeout_s:
            timed_out = True
            break
        time.sleep(interval)

    if child.poll() is None:
        kill_group(pgid, seen, grace)
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    # leftover descendants (e.g. daemonized helpers) are never allowed to outlive the experiment
    all_gone = kill_group(pgid, seen, min(grace, 2.0))

    end = time.time()
    res.end_time, res.elapsed_time, res.exit_code = end, end - start, child.returncode
    # fallback for processes that exit before the first sample: max RSS of waited-for children (KiB)
    peak_ram = max(peak_ram, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0)
    res.peak_ram_mb = round(peak_ram, 1)
    if gpu_uuids:
        res.peak_vram_mb = round(peak_proc_vram if proc_vram_supported else peak_dev_delta, 1)
        res.gpu_telemetry = {"per_gpu": tele_max,
                             "vram_source": "nvml_per_process" if proc_vram_supported else "nvml_device_delta"}
    if not all_gone:
        res.gpu_telemetry["warning"] = "some processes could not be confirmed dead"

    metrics: dict[str, Any] | None = None
    if metrics_file.exists():
        try:
            m = json.loads(metrics_file.read_text())
            metrics = m if isinstance(m, dict) else None
        except (OSError, ValueError):
            metrics = None
    res.metrics = metrics or {}
    res.artifact_paths = sorted(str(p) for p in art.rglob("*") if p.is_file())

    tail = ""
    try:
        with open(stderr_path, "rb") as f:
            f.seek(max(0, os.path.getsize(stderr_path) - 20000))
            tail = f.read().decode(errors="replace")
    except OSError:
        pass

    if cancel["flag"]:
        res.status, res.failure_reason = ExperimentStatus.CANCELLED, "cancelled"
    elif timed_out:
        res.status, res.failure_reason = ExperimentStatus.TIMEOUT, f"timeout after {spec.timeout_s}s"
    elif child.returncode != 0:
        if any(mk in tail for mk in OOM_MARKERS):
            res.status, res.failure_reason = ExperimentStatus.OOM, "out of memory (see stderr)"
        elif child.returncode == -signal.SIGKILL:
            res.status, res.failure_reason = ExperimentStatus.OOM, "killed by SIGKILL (possible host OOM killer)"
        else:
            last = tail.strip().splitlines()[-1:] or [""]
            res.status, res.failure_reason = ExperimentStatus.FAILED, f"exit code {child.returncode}: {last[0][:300]}"
    elif metrics is None and spec.kind != ExperimentKind.VALIDATION:
        res.status, res.failure_reason = ExperimentStatus.FAILED, "exit 0 but no valid metrics file written"
    else:
        missing = [k for k in spec.expected_metrics if k not in metrics]
        if missing:
            res.status, res.failure_reason = ExperimentStatus.FAILED, f"missing expected metrics: {missing}"
        else:
            res.status = ExperimentStatus.SUCCEEDED
    atomic_write(result_path, res.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
