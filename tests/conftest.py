from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from researchloop.adapters.mock import MockAdapter
from researchloop.config import Config
from researchloop.core.loop import ResearchLoop
from researchloop.experiments.schema import ExperimentResult, ExperimentSpec, ExperimentStatus
from researchloop.scheduler.queue import SimulatedExecutor
from researchloop.storage.sqlite import Store

# toy "performance model": seconds_per_step and numerical error per block size
PERF = {None: (1.20, 0.0), 32: (1.00, 0.0), 64: (0.80, 0.0), 128: (0.85, 0.0), 256: (0.50, 0.5)}


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q", "-b", "main")
    (r / "bench.py").write_text("# protected benchmark harness\n")
    (r / "kernel.py").write_text("BLOCK = None\n")
    git(r, "add", "-A")
    git(r, "-c", "user.name=t", "-c", "user.email=t@localhost", "commit", "-q", "-m", "init")
    return r


def base_config(tmp_path: Path, repo: Path, **over: Any) -> Config:
    d: dict[str, Any] = {
        "project": {"name": "toy", "repo": str(repo), "state_dir": str(tmp_path / "state"),
                    "worktree_root": str(tmp_path / "wt")},
        "research": {"goal": "reduce seconds_per_step"},
        "harnesses": {"mock": {"type": "mock", "options": {
            "candidates": [{"block": 32}, {"block": 64}, {"block": 128}]}}},
        "roles": {"coordinator": {"harness": "mock"}, "engineer": {"harness": "mock"}},
        "budget": {"max_iterations": 3, "no_progress_iterations": None},
        "benchmark": {"command": [sys.executable, "-c", "pass"], "timeout_s": 30,
                      "tunable_params": {"block": {"type": "int", "choices": [32, 64, 128, 256]}}},
        "metrics": {"objective": {"name": "seconds_per_step", "direction": "minimize",
                                  "min_improvement_pct": 2.0},
                    "constraints": [{"metric": "correctness_passed", "op": "==", "value": True},
                                    {"metric": "max_abs_error", "op": "<=", "value": 1e-3}]},
        "security": {"protected_paths": ["bench.py"]},
    }
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            d[k] = {**d[k], **v}
        else:
            d[k] = v
    cfg = Config.model_validate(d)
    cfg.base_dir = str(tmp_path)
    return cfg


def simulated_fn(spec: ExperimentSpec) -> ExperimentResult:
    cand = Path(spec.worktree or "") / "rl_candidate.json"
    block = json.loads(cand.read_text()).get("block") if cand.exists() else None
    sps, err = PERF.get(block, (1.1, 0.0))
    now = time.time()
    return ExperimentResult(experiment_id=spec.experiment_id, status=ExperimentStatus.SUCCEEDED, exit_code=0,
                            start_time=now, end_time=now, elapsed_time=0.01,
                            metrics={"seconds_per_step": sps, "max_abs_error": err, "correctness_passed": err < 0.1})


class Harness:
    """Bundle of cfg/store/adapters/executor for a test."""

    def __init__(self, cfg: Config, adapters: dict[str, MockAdapter] | None = None, fn=simulated_fn):
        self.cfg = cfg
        self.store = Store(cfg.state_dir / "state.db")
        self.adapters = adapters or {n: MockAdapter(n, h.options) for n, h in cfg.harnesses.items()}
        self.executor = SimulatedExecutor(self.store, cfg, fn)

    def loop(self) -> ResearchLoop:
        return ResearchLoop(self.cfg, self.store, self.adapters, self.executor)

    def new_run(self) -> str:
        return ResearchLoop.create_run(self.cfg, self.store)

    def run(self, run_id: str):
        return self.store.one("SELECT * FROM runs WHERE run_id=?", run_id)

    def iterations(self, run_id: str):
        return self.store.all("SELECT * FROM iterations WHERE run_id=? ORDER BY idx", run_id)
