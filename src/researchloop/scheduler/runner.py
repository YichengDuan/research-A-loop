"""Spec validation (security boundary), environment filtering and supervisor launch."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import psutil

from researchloop.config import Config
from researchloop.experiments.schema import ExperimentSpec


class SpecRejected(ValueError):
    pass


def _under(path: Path, roots: list[Path]) -> bool:
    rp = path.resolve()
    for r in roots:
        try:
            rp.relative_to(r.resolve())
            return True
        except ValueError:
            continue
    return False


def allowed_roots(cfg: Config) -> list[Path]:
    roots = [cfg.repo_path, cfg.worktree_root, cfg.state_dir]
    roots += [cfg.resolve(p) for p in cfg.security.allowed_workdirs]
    return roots


def validate_spec(cfg: Config, spec: ExperimentSpec) -> None:
    """Reject specs that escape the configured security boundary."""
    wd = Path(spec.working_directory)
    if not wd.is_absolute():
        raise SpecRejected("working_directory must be absolute")
    if not _under(wd, allowed_roots(cfg)):
        raise SpecRejected(f"working_directory {wd} is outside the allowed roots")
    if not _under(Path(spec.artifact_dir), [cfg.state_dir]):
        raise SpecRejected("artifact_dir must live under the runtime state dir")
    exe = spec.command[0]
    allowed = cfg.security.allowed_executables
    if allowed:
        resolved = shutil.which(exe, path=os.environ.get("PATH")) if not os.path.isabs(exe) else exe
        names = {exe, os.path.basename(exe)}
        if resolved:
            names |= {resolved, os.path.realpath(resolved)}
        if not any(a in names or os.path.realpath(os.path.expanduser(a)) in names for a in allowed):
            raise SpecRejected(f"executable {exe!r} is not in security.allowed_executables")
    deny = [re.compile(p) for p in cfg.security.env_deny_patterns]
    for k in spec.environment:
        if any(d.search(k) for d in deny):
            raise SpecRejected(f"environment variable {k!r} matches a deny pattern (credentials stay out)")
    if spec.resources.gpus and spec.resources.gpu_uuids and len(spec.resources.gpu_uuids) != spec.resources.gpus:
        raise SpecRejected("gpu_uuids length must equal gpus")


def build_env(cfg: Config, spec: ExperimentSpec, gpu_uuids: list[str], extra: dict[str, str]) -> dict[str, str]:
    deny = [re.compile(p) for p in cfg.security.env_deny_patterns]
    env: dict[str, str] = {}
    for k in cfg.security.env_passthrough:
        if k in os.environ and not any(d.search(k) for d in deny):
            env[k] = os.environ[k]
    for k, v in spec.environment.items():
        if any(d.search(k) for d in deny):
            raise SpecRejected(f"environment variable {k!r} matches a deny pattern (credentials stay out)")
        env[k] = str(v)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_uuids)  # empty string hides all GPUs
    env["PYTHONUNBUFFERED"] = "1"
    env.update(extra)
    return env


def launch_supervisor(exp_dir: Path, launch: dict[str, Any]) -> tuple[subprocess.Popen, float]:
    exp_dir.mkdir(parents=True, exist_ok=True)
    launch_path = exp_dir / "launch.json"
    launch_path.write_text(json.dumps(launch, indent=2))
    log = open(exp_dir / "supervisor.log", "ab")
    proc = subprocess.Popen(
        [sys.executable, "-m", "researchloop.scheduler.supervisor", str(launch_path)],
        stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True, close_fds=True,
        cwd=str(exp_dir),
    )
    log.close()
    try:
        ctime = psutil.Process(proc.pid).create_time()
    except psutil.Error:
        ctime = 0.0
    return proc, ctime


def process_alive(pid: int | None, ctime: float | None) -> bool:
    """True if ``pid`` is alive and is the same process (create_time guards PID reuse)."""
    if not pid:
        return False
    try:
        p = psutil.Process(pid)
        if p.status() == psutil.STATUS_ZOMBIE:
            try:
                os.waitpid(pid, os.WNOHANG)  # reap if it is our child
            except ChildProcessError:
                pass
            return False
        return ctime is None or ctime == 0 or abs(p.create_time() - ctime) < 0.01
    except psutil.Error:
        return False
