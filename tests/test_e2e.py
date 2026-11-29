"""M2: the full loop with the real scheduler (subprocesses), example project, CLI and evaluator."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from researchloop.adapters.registry import build_adapters
from researchloop.cli.main import app
from researchloop.config import load_config
from researchloop.core.loop import ResearchLoop
from researchloop.experiments.evaluator import evaluate
from researchloop.experiments.schema import ExperimentResult, ExperimentStatus
from researchloop.scheduler import nvml
from researchloop.scheduler.queue import Scheduler
from researchloop.storage.sqlite import Store

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def setup_example(name: str, tmp_path: Path, monkeypatch, edit=None) -> Path:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-data"))
    dest = tmp_path / name
    shutil.copytree(EXAMPLES / name, dest)
    cfgp = dest / "researchloop.yaml"
    text = cfgp.read_text().replace("python: python3", f"python: {sys.executable}")
    if edit:
        text = edit(text)
    cfgp.write_text(text)
    for cmd in (["git", "init", "-q", "-b", "main"], ["git", "add", "-A"],
                ["git", "-c", "user.name=t", "-c", "user.email=t@l", "commit", "-q", "-m", "base"]):
        subprocess.run(cmd, cwd=dest, check=True)
    return cfgp


def test_toy_cpu_loop_with_real_processes(tmp_path, monkeypatch):
    cfg = load_config(setup_example("toy-cpu", tmp_path, monkeypatch))
    store = Store(cfg.state_dir / "state.db")
    loop = ResearchLoop(cfg, store, build_adapters(cfg), Scheduler(store, cfg))
    rid = ResearchLoop.create_run(cfg, store)
    assert loop.drive(rid) == "stopped"
    its = store.all("SELECT * FROM iterations WHERE run_id=? ORDER BY idx", rid)
    assert len(its) == 3
    assert its[0]["decision"] == "ACCEPT"  # block 8 vs block 1: much faster, identical result
    run = store.one("SELECT * FROM runs WHERE run_id=?", rid)
    base = json.loads(run["baseline_metrics_json"])["seconds_per_step"]
    best = json.loads(run["best_metrics_json"])["seconds_per_step"]
    assert best < base
    # every benchmark experiment has a commit, logs and a machine-readable result
    for e in store.all("SELECT * FROM experiments WHERE run_id=?", rid):
        spec, res = json.loads(e["spec_json"]), json.loads(e["result_json"])
        assert spec["git_commit"] and Path(res["stdout_path"]).exists(), e["experiment_id"]
        assert res["status"] == "succeeded", (e["experiment_id"], res["failure_reason"])
    kinds = {e["kind"] for e in store.all("SELECT kind FROM experiments WHERE run_id=?", rid)}
    assert kinds == {"baseline", "validation", "benchmark"}
    assert store.one("SELECT COUNT(*) n FROM reservations")["n"] == 0


def test_engineer_cannot_change_benchmark(tmp_path, monkeypatch):
    cfgp = setup_example("toy-cpu", tmp_path, monkeypatch, edit=lambda t: t.replace(
        "candidates: [{block: 8}, {block: 256}, {block: 4096}]",
        "candidates: [{block: 8}]\n      touch_files: [bench/bench.py]").replace("max_iterations: 3", "max_iterations: 1"))
    cfg = load_config(cfgp)
    store = Store(cfg.state_dir / "state.db")
    rid = ResearchLoop.create_run(cfg, store)
    ResearchLoop(cfg, store, build_adapters(cfg), Scheduler(store, cfg)).drive(rid)
    it = store.one("SELECT * FROM iterations WHERE run_id=?", rid)
    assert it["decision"] == "REJECT" and "bench/bench.py" in it["decision_rationale"]


def test_cli_end_to_end(tmp_path, monkeypatch):
    cfgp = setup_example("toy-cpu", tmp_path, monkeypatch,
                         edit=lambda t: t.replace("max_iterations: 3", "max_iterations: 1"))
    r = CliRunner()
    c = ["-c", str(cfgp)]
    res = r.invoke(app, ["doctor", *c])
    assert res.exit_code == 0, res.output
    res = r.invoke(app, ["run", *c])
    assert res.exit_code == 0 and "stopped" in res.output, res.output
    res = r.invoke(app, ["status", "--json", *c])
    st = json.loads(res.output)
    assert st["status"] == "stopped" and len(st["iterations"]) == 1
    res = r.invoke(app, ["report", *c])
    assert "## Iterations" in res.output
    res = r.invoke(app, ["experiment", "list", *c])
    assert "baseline" in res.output
    init_dir = tmp_path / "newproj"
    init_dir.mkdir()
    for profile in ("default", "low-cost", "mock"):
        res = r.invoke(app, ["init", str(init_dir), "--profile", profile, "--force"])
        assert res.exit_code == 0, res.output
        load_config(init_dir / "researchloop.yaml")  # templates are valid configs


def test_evaluator_noise_and_constraints(tmp_path, repo):
    from tests.conftest import base_config

    cfg = base_config(tmp_path, repo)
    m = cfg.metrics
    base = {"seconds_per_step": 1.0, "seconds_per_step_samples": [0.9, 1.0, 1.1]}  # ~10% noise
    ok = ExperimentResult(experiment_id="e", status=ExperimentStatus.SUCCEEDED,
                          metrics={"seconds_per_step": 0.95, "seconds_per_step_samples": [0.9, 0.95, 1.0],
                                   "correctness_passed": True, "max_abs_error": 0})
    ev = evaluate(m, ok, base, base)
    assert not ev.acceptable and ev.needs_repeat and ev.suggestion == "RETRY"  # 5% inside noise band
    fast = ok.model_copy(update={"metrics": {**ok.metrics, "seconds_per_step": 0.5,
                                             "seconds_per_step_samples": [0.5, 0.5, 0.5]}})
    assert evaluate(m, fast, base, base).acceptable
    wrong = fast.model_copy(update={"metrics": {**fast.metrics, "max_abs_error": 1.0}})
    ev = evaluate(m, wrong, base, base)
    assert not ev.acceptable and ev.suggestion == "REJECT"
    missing = fast.model_copy(update={"metrics": {"seconds_per_step": 0.5}})
    assert not evaluate(m, missing, base, base).acceptable  # missing constraint metric fails closed
    crashed = ok.model_copy(update={"status": ExperimentStatus.FAILED})
    assert evaluate(m, crashed, base, base).suggestion == "REJECT"
    vram = cfg.metrics.model_copy(update={"max_peak_vram_mb": 1000})
    big = fast.model_copy(update={"peak_vram_mb": 5000.0, "metrics": {**fast.metrics, "peak_vram_mb": 10}})
    assert not evaluate(vram, big, base, base).acceptable  # measured VRAM beats self-report


def _free_gpu(threshold_mb: float = 1024) -> dict | None:
    for d in nvml.devices():
        if d["memory_used_mb"] < threshold_mb and d["memory_free_mb"] > 2000:
            return d
    return None


def _torch_python() -> str | None:
    env_py = os.environ.get("RL_BENCH_PYTHON")
    candidates = [env_py] if env_py else [sys.executable]
    for cand in candidates:
        if not cand or not Path(cand).exists():
            continue
        try:
            r = subprocess.run([cand, "-c", "import torch; assert torch.cuda.is_available()"],
                               capture_output=True, timeout=15)
            if r.returncode == 0:
                return cand
        except Exception:
            pass
    return None


@pytest.mark.gpu
def test_real_gpu_experiment(tmp_path, monkeypatch):
    if not nvml.init():
        pytest.skip(f"NVML unavailable: {nvml.error()}")
    gpu = _free_gpu()
    if gpu is None:
        pytest.skip("no idle GPU (all GPUs are in use by other processes); not disturbing them")
    torch_py = _torch_python()
    if torch_py is None:
        pytest.skip("no PyTorch+CUDA python found (set RL_BENCH_PYTHON)")

    def edit(t: str) -> str:
        t = t.replace(f"python: {sys.executable}", f"python: {torch_py}").replace("python: python3", f"python: {torch_py}")
        return t.replace("params: {m: 4096, k: 4096, n: 4096, warmup: 5, repeats: 20, seed: 0}",
                         "params: {m: 1024, k: 1024, n: 1024, warmup: 2, repeats: 5, seed: 0}") \
                .replace("max_iterations: 3", "max_iterations: 1").replace("busy_vram_threshold_mb: 2048",
                                                                            "busy_vram_threshold_mb: 1024")
    cfg = load_config(setup_example("torch-gpu", tmp_path, monkeypatch, edit=edit))
    store = Store(cfg.state_dir / "state.db")
    rid = ResearchLoop.create_run(cfg, store)
    assert ResearchLoop(cfg, store, build_adapters(cfg), Scheduler(store, cfg)).drive(rid) == "stopped"
    base = json.loads(store.one("SELECT result_json FROM experiments WHERE kind='baseline'")["result_json"])
    assert base["status"] == "succeeded", base["failure_reason"]
    assert base["gpu_uuids"] and base["gpu_uuids"][0].startswith("GPU-")
    assert base["peak_vram_mb"] and base["peak_vram_mb"] > 50
    assert base["gpu_telemetry"]["vram_source"] in ("nvml_per_process", "nvml_device_delta")
