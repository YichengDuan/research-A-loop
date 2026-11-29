"""M2/M4: real process execution, GPU reservation, timeouts, cancellation, recovery."""

from __future__ import annotations

import json
import os
import signal
import sys
import textwrap
import time
from pathlib import Path

import psutil
import pytest

from researchloop.experiments.schema import ExperimentSpec, ExperimentStatus, ResourceRequest
from researchloop.scheduler import queue as qmod
from researchloop.scheduler.queue import DuplicateExperiment, Scheduler
from researchloop.scheduler.runner import SpecRejected
from researchloop.storage.sqlite import Store
from tests.conftest import base_config

FAKE_GPUS = [
    {"index": 0, "uuid": "GPU-fake-0", "name": "Fake A", "memory_total_mb": 8192, "memory_used_mb": 100,
     "memory_free_mb": 8092, "pci_bus_id": "0"},
    {"index": 1, "uuid": "GPU-fake-1", "name": "Fake B", "memory_total_mb": 8192, "memory_used_mb": 100,
     "memory_free_mb": 8092, "pci_bus_id": "1"},
]


@pytest.fixture
def fake_gpus(monkeypatch):
    devs = [dict(d) for d in FAKE_GPUS]
    monkeypatch.setattr(qmod.nvml, "devices", lambda: devs)
    return devs


@pytest.fixture
def sched(tmp_path, repo):
    cfg = base_config(tmp_path, repo, scheduler={"poll_interval_s": 0.1, "kill_grace_s": 1.0,
                                                 "sample_interval_s": 0.1, "max_concurrent_gpu_experiments": 2})
    store = Store(cfg.state_dir / "state.db")
    return Scheduler(store, cfg)


def mkspec(s: Scheduler, eid: str, code: str, gpus: int = 0, timeout: float = 30, **kw) -> ExperimentSpec:
    return ExperimentSpec(experiment_id=eid, run_id="r1", command=[sys.executable, "-c", textwrap.dedent(code)],
                          working_directory=str(s.cfg.repo_path), timeout_s=timeout,
                          resources=ResourceRequest(gpus=gpus, **kw.pop("res", {})),
                          artifact_dir=str(s.cfg.state_dir / "artifacts" / eid), **kw)


WRITE_METRICS = """
import json, os, time
t0 = time.time(); time.sleep({sleep})
json.dump({{"seconds_per_step": 1.0, "t0": t0, "t1": time.time(),
           "cvd": os.environ.get("CUDA_VISIBLE_DEVICES"), "secret": os.environ.get("MY_API_TOKEN")}},
          open(os.environ["RL_METRICS_FILE"], "w"))
"""


def gone(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


def test_success_records_metrics_and_filters_env(sched, monkeypatch):
    monkeypatch.setenv("MY_API_TOKEN", "sk-should-not-leak")
    monkeypatch.setattr(sched.cfg.security, "env_passthrough", [*sched.cfg.security.env_passthrough, "MY_API_TOKEN"])
    eid = sched.submit(mkspec(sched, "ok", WRITE_METRICS.format(sleep=0)))
    res = sched.wait(eid)
    assert res.status == ExperimentStatus.SUCCEEDED, res.failure_reason
    assert res.metrics["seconds_per_step"] == 1.0
    assert res.metrics["secret"] is None  # deny pattern beats passthrough
    assert res.metrics["cvd"] == ""  # no GPU requested -> all GPUs hidden
    assert Path(res.stdout_path).exists() and Path(res.stderr_path).exists()
    assert res.peak_ram_mb is not None and res.peak_ram_mb > 0
    row = sched.store.one("SELECT value FROM metrics WHERE experiment_id='ok' AND name='seconds_per_step'")
    assert row["value"] == 1.0


def test_failure_modes_are_never_success(sched):
    cases = {
        "exit1": ("import json,os,sys; json.dump({'seconds_per_step': 0.1}, open(os.environ['RL_METRICS_FILE'],'w')); "
                  "sys.exit(1)", ExperimentStatus.FAILED),
        "nometrics": ("pass", ExperimentStatus.FAILED),
        "oom": ("import sys; sys.stderr.write('RuntimeError: CUDA out of memory. Tried to allocate'); sys.exit(1)",
                ExperimentStatus.OOM),
        "badjson": ("import os; open(os.environ['RL_METRICS_FILE'],'w').write('not json')", ExperimentStatus.FAILED),
    }
    for eid, (code, _) in cases.items():
        sched.submit(mkspec(sched, eid, code))
    sched.submit(mkspec(sched, "missing", "import json,os; json.dump({'x':1}, open(os.environ['RL_METRICS_FILE'],'w'))",
                        expected_metrics=["seconds_per_step"]))
    for eid, (_, want) in cases.items():
        assert sched.wait(eid).status == want, eid
    r = sched.wait("missing")
    assert r.status == ExperimentStatus.FAILED and "missing expected metrics" in r.failure_reason


def test_timeout_kills_whole_tree_including_escaped_child(sched, tmp_path):
    pidfile = tmp_path / "pids.json"
    code = f"""
    import json, subprocess, sys, time
    a = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)'])
    b = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)'], start_new_session=True)
    json.dump([a.pid, b.pid], open({str(pidfile)!r}, 'w'))
    time.sleep(300)
    """
    eid = sched.submit(mkspec(sched, "slow", code, timeout=2))
    t0 = time.time()
    res = sched.wait(eid)
    assert res.status == ExperimentStatus.TIMEOUT
    assert time.time() - t0 < 30
    for pid in json.loads(pidfile.read_text()):
        assert gone(pid), f"pid {pid} survived the timeout"


def test_cancel_running(sched, tmp_path):
    eid = sched.submit(mkspec(sched, "long", "import time; time.sleep(300)", timeout=600))
    sched.tick()
    time.sleep(0.5)
    sched.cancel(eid)
    res = sched.wait(eid)
    assert res.status == ExperimentStatus.CANCELLED
    st = json.loads((sched.exp_dir(eid) / "status.json").read_text())
    assert gone(st["child_pid"])


def test_cancel_queued(sched, fake_gpus):
    fake_gpus[0]["memory_used_mb"] = fake_gpus[1]["memory_used_mb"] = 7000  # both busy -> stays queued
    eid = sched.submit(mkspec(sched, "q", "pass", gpus=1))
    sched.tick()
    assert sched.store.one("SELECT status FROM experiments WHERE experiment_id='q'")["status"] == "queued"
    sched.cancel(eid)
    assert sched.result(eid).status == ExperimentStatus.CANCELLED


def test_idempotent_submit(sched):
    s = mkspec(sched, "dup", WRITE_METRICS.format(sleep=0))
    assert sched.submit(s) == sched.submit(s) == "dup"
    assert sched.store.one("SELECT COUNT(*) n FROM experiments")["n"] == 1
    sched.wait("dup")
    sched.submit(s)  # after completion: still not re-run
    starts = sched.store.one("SELECT COUNT(*) n FROM events WHERE type='experiment_started'")["n"]
    assert starts == 1
    with pytest.raises(DuplicateExperiment):
        sched.submit(mkspec(sched, "dup", "print('different')"))


def test_two_experiments_never_share_a_gpu(sched, fake_gpus):
    del fake_gpus[1]  # one schedulable GPU
    for eid in ("g1", "g2"):
        sched.submit(mkspec(sched, eid, WRITE_METRICS.format(sleep=1.0), gpus=1))
    a, b = sched.wait("g1"), sched.wait("g2")
    assert a.status == b.status == ExperimentStatus.SUCCEEDED
    assert a.metrics["cvd"] == b.metrics["cvd"] == "GPU-fake-0"
    first, second = sorted([a.metrics, b.metrics], key=lambda m: m["t0"])
    assert first["t1"] <= second["t0"], "GPU experiments overlapped"


def test_multi_gpu_reservation_is_atomic_and_deadlock_free(sched, fake_gpus):
    jobs = {"a2": 2, "b1": 1, "c2": 2, "d1": 1, "e1": 1}
    for eid, n in jobs.items():
        sched.submit(mkspec(sched, eid, WRITE_METRICS.format(sleep=0.3), gpus=n))
    deadline = time.time() + 60
    while time.time() < deadline:
        sched.tick()
        held: dict[str, int] = {}
        for r in sched.store.all("SELECT experiment_id FROM reservations"):
            held[r["experiment_id"]] = held.get(r["experiment_id"], 0) + 1
        for eid, n in held.items():
            assert n == jobs[eid], f"{eid} holds {n}/{jobs[eid]} GPUs (partial reservation)"
        if sched.store.one("SELECT COUNT(*) n FROM experiments WHERE status IN ('queued','running')")["n"] == 0:
            break
        time.sleep(0.05)
    for eid, n in jobs.items():
        r = sched.result(eid)
        assert r is not None and r.status == ExperimentStatus.SUCCEEDED, eid
        assert len(r.metrics["cvd"].split(",")) == n
    assert sched.store.one("SELECT COUNT(*) n FROM reservations")["n"] == 0


def test_busy_and_unsatisfiable_gpus(sched, fake_gpus):
    fake_gpus[0]["memory_used_mb"] = 6000  # foreign process on GPU 0
    eid = sched.submit(mkspec(sched, "one", WRITE_METRICS.format(sleep=0), gpus=1))
    assert sched.wait(eid).metrics["cvd"] == "GPU-fake-1"
    eid = sched.submit(mkspec(sched, "three", "pass", gpus=3))
    r = sched.wait(eid)
    assert r.status == ExperimentStatus.FAILED and "unsatisfiable" in r.failure_reason


def test_supervisor_killed_orphan_is_cleaned_and_lock_released(sched, fake_gpus):
    eid = sched.submit(mkspec(sched, "orph", "import time; time.sleep(300)", gpus=1, timeout=600))
    sched.tick()
    st_path = sched.exp_dir(eid) / "status.json"
    for _ in range(100):
        if st_path.exists():
            break
        time.sleep(0.05)
    st = json.loads(st_path.read_text())
    sup = sched.store.one("SELECT supervisor_pid FROM experiments WHERE experiment_id=?", eid)["supervisor_pid"]
    assert sched.store.one("SELECT COUNT(*) n FROM reservations")["n"] == 1
    os.kill(sup, signal.SIGKILL)  # supervisor dies (e.g. OOM killer); experiment child keeps running
    time.sleep(0.3)
    assert not gone(st["child_pid"])
    res = sched.wait(eid)
    assert res.status == ExperimentStatus.INTERRUPTED
    assert gone(st["child_pid"])
    assert sched.store.one("SELECT COUNT(*) n FROM reservations")["n"] == 0


def test_runtime_crash_adopts_running_experiment(sched, tmp_path, repo):
    eid = sched.submit(mkspec(sched, "adopt", WRITE_METRICS.format(sleep=1.5)))
    sched.tick()
    cfg, path = sched.cfg, sched.store.path
    del sched  # runtime "crashes": the detached supervisor keeps running
    s2 = Scheduler(Store(path), cfg)
    s2.recover()  # finds it still running, does not relaunch
    res = s2.wait(eid)
    assert res.status == ExperimentStatus.SUCCEEDED
    assert s2.store.one("SELECT COUNT(*) n FROM events WHERE type='experiment_started'")["n"] == 1


def test_stale_reservation_released_on_recover(sched):
    with sched.store.tx():
        sched.store.execute("INSERT INTO reservations VALUES ('GPU-x', 'ghost', 0)")
    sched.recover()
    assert sched.store.one("SELECT COUNT(*) n FROM reservations")["n"] == 0


def test_spec_security_boundary(sched, tmp_path):
    with pytest.raises(SpecRejected, match="outside the allowed roots"):
        sched.submit(mkspec(sched, "x1", "pass").model_copy(update={"working_directory": "/"}))
    with pytest.raises(SpecRejected, match="deny pattern"):
        sched.submit(mkspec(sched, "x2", "pass", environment={"HF_TOKEN": "abc"}))
    sched.cfg.security.allowed_executables = ["/usr/bin/true"]
    with pytest.raises(SpecRejected, match="allowed_executables"):
        sched.submit(mkspec(sched, "x3", "pass"))


def test_concurrent_first_open_migrates_once(tmp_path):
    """Two processes opening a brand-new store at the same time must not both run the migrations."""
    import multiprocessing as mp

    from researchloop.storage.sqlite import Store

    path = tmp_path / "state.db"
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=Store, args=(path,)) for _ in range(6)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
    assert [p.exitcode for p in procs] == [0] * 6
    assert Store(path).schema_version >= 2
