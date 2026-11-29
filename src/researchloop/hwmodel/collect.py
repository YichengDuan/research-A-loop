"""Measurement collection through the Phase 1 scheduler (GPU locks, supervisor, idempotent ids).

Every probe run is an ordinary experiment. Before submitting, collection waits until the target
GPUs are idle by utilization and foreign compute processes, not only by VRAM: on this workstation
a render job using 426 MiB at 94% utilization halved GEMM throughput and was invisible to the
scheduler's VRAM-based busy check. Measurements are never taken next to such a job, and
collection never disturbs it.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from researchloop.experiments.schema import ExperimentResult, ExperimentSpec, ExperimentStatus, ResourceRequest
from researchloop.scheduler import nvml

PROBE_PATH = str((Path(__file__).parent / "probe.py").resolve())  # run by a torch env, never imported here


def device_load(uuid: str) -> dict[str, Any]:
    if not nvml.init():
        return {"util": None, "procs": []}
    p = nvml.pynvml
    try:
        h = nvml._handle(uuid)
        util = p.nvmlDeviceGetUtilizationRates(h).gpu
        procs = [{"pid": x.pid, "mb": (x.usedGpuMemory or 0) / 2 ** 20} for x in
                 p.nvmlDeviceGetComputeRunningProcesses(h)]
    except Exception:
        return {"util": None, "procs": []}
    return {"util": util, "procs": procs}


def wait_idle(uuids: list[str], *, max_util: int = 10, settle_s: float = 6.0, timeout_s: float = 3600,
              poll_s: float = 2.0, log: Any = print) -> dict[str, Any]:
    """Block until every GPU has stayed below `max_util`% utilization for `settle_s` seconds.
    Foreign compute processes that are idle (e.g. a model server waiting for requests) are tolerated
    and recorded; busy ones are not. Returns what was seen."""
    t0 = time.time()
    quiet_since: float | None = None
    last: dict[str, Any] = {}
    while True:
        last = {u: device_load(u) for u in uuids}
        busy = [u for u, l in last.items() if l["util"] is not None and l["util"] > max_util]
        now = time.time()
        if not busy:
            quiet_since = quiet_since or now
            if now - quiet_since >= settle_s:
                return {"waited_s": now - t0, "load": last}
        else:
            quiet_since = None
        if now - t0 > timeout_s:
            raise TimeoutError(f"GPUs stayed busy for {timeout_s:.0f}s: {last}")
        if int(now - t0) % 60 < poll_s and busy:
            log(f"waiting for idle GPU(s) {busy}: {last}")
        time.sleep(poll_s)


def probe_spec(cfg: Any, run_id: str, experiment_id: str, python: str, params: dict[str, Any],
               gpu_uuids: list[str], timeout_s: float = 3600, command: list[str] | None = None,
               min_free_vram_mb: int = 0) -> ExperimentSpec:
    art = str(cfg.state_dir / "artifacts" / experiment_id)
    return ExperimentSpec(
        experiment_id=experiment_id, run_id=run_id, command=command or [python, PROBE_PATH],
        working_directory=str(cfg.repo_path),
        environment={"CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
        resources=ResourceRequest(gpus=len(gpu_uuids), gpu_uuids=gpu_uuids, min_free_vram_mb=min_free_vram_mb,
                                  ram_mb=2000),
        timeout_s=timeout_s, benchmark_params=params, artifact_dir=art)


def run_probe(executor: Any, cfg: Any, run_id: str, experiment_id: str, python: str, params: dict[str, Any],
              gpu_uuids: list[str], *, idle: bool = True, timeout_s: float = 3600,
              command: list[str] | None = None, log: Any = print) -> tuple[ExperimentResult, dict[str, Any] | None]:
    """Submit (idempotently) and wait. Returns the result and the probe's output document."""
    existing = executor.result(experiment_id)
    pre = None
    if existing is None:
        if idle:
            pre = wait_idle(gpu_uuids, log=log)
        executor.submit(probe_spec(cfg, run_id, experiment_id, python, params, gpu_uuids, timeout_s, command))
        res = executor.wait(experiment_id)
    else:
        res = existing
    out = None
    mf = Path(cfg.state_dir / "artifacts" / experiment_id / "metrics.json")
    if res.status == ExperimentStatus.SUCCEEDED and mf.exists():
        out = json.loads(mf.read_text())
        if pre is not None:
            out["idle_gate"] = pre
        out["gpu_uuids"] = res.gpu_uuids
        out["gpu_telemetry"] = res.gpu_telemetry
    return res, out
