"""Phase 2 evidence layer inside the real loop (mock agents, simulated executor, real git)."""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from pathlib import Path

import pytest

from researchloop.adapters.mock import MockAdapter, _git
from researchloop.core.loop import ResearchLoop
from researchloop.core.state import RunStatus
from researchloop.evidence.replay import load_traces, replay
from researchloop.experiments.schema import ExperimentResult, ExperimentStatus
from researchloop.report import render_report
from tests.conftest import PERF, Harness, base_config

LADDER = {"levels": [{"level": 2, "name": "micro", "params": {"n": 1000}}]}


def adaptive(tmp_path, repo, **over):
    ev = {"policy": "adaptive_v1", "fidelity": LADDER, **over.pop("evidence", {})}
    return base_config(tmp_path, repo, evidence=ev,
                       benchmark={"command": ["python3", "-c", "pass"], "timeout_s": 30, "params": {"n": 100000},
                                  "tunable_params": {"block": {"type": "int", "choices": [32, 64, 128, 256, 512]}}},
                       **over)


def noisy_fn(noise=0.0, perf=None):
    perf = perf or PERF

    def fn(spec):
        cand = Path(spec.worktree or "") / "rl_candidate.json"
        block = json.loads(cand.read_text()).get("block") if cand.exists() else None
        sps, err = perf.get(block, (1.1, 0.0))
        key = spec.experiment_id[len(spec.run_id):]  # same noise for the same experiment in any run
        rng = random.Random(int(hashlib.sha256(key.encode()).hexdigest()[:12], 16))
        sps *= math.exp(rng.gauss(0, noise))
        now = time.time()
        return ExperimentResult(experiment_id=spec.experiment_id, status=ExperimentStatus.SUCCEEDED, exit_code=0,
                                start_time=now, end_time=now, elapsed_time=0.01,
                                metrics={"seconds_per_step": sps, "max_abs_error": err,
                                         "correctness_passed": err < 0.1})
    return fn


def test_linear_v1_default_is_phase1(tmp_path, repo):
    h = Harness(base_config(tmp_path, repo))
    rid = h.new_run()
    h.loop().drive(rid)
    assert [i["decision"] for i in h.iterations(rid)] == ["ACCEPT", "ACCEPT", "REJECT"]
    assert h.store.one("SELECT COUNT(*) n FROM experiments WHERE run_id=?", rid)["n"] == 4
    assert all(i["evidence_json"] is None for i in h.iterations(rid))
    traces = load_traces(h.store, rid)
    assert [t.point for t in traces] == ["linear"] * 3  # passive record only


def test_adaptive_loop_paired_evidence_and_replay(tmp_path, repo):
    cfg = adaptive(tmp_path, repo)
    h = Harness(cfg, fn=noisy_fn(0.004))
    rid = h.new_run()
    assert h.loop().drive(rid) == RunStatus.STOPPED.value
    its = h.iterations(rid)
    assert [i["decision"] for i in its] == ["ACCEPT", "ACCEPT", "REJECT"]
    run = h.run(rid)
    assert run["best_iteration"] == 2
    ev1 = json.loads(its[0]["evidence_json"])
    assert ev1["terminal"] == "promote" and ev1["paired"]["verdict"] == "accept"
    assert "L2" in ev1["low_diffs"] and ev1["primary_experiment_id"] == f"{rid}-it1-r0"
    # the reference arm of iteration 3 is the best commit (it2), measured fresh in its own worktree
    ref_obs = h.store.all("SELECT * FROM evidence_observations WHERE iteration_id=? AND arm='ref' AND fidelity=4",
                          its[2]["iteration_id"])
    assert ref_obs
    spec = json.loads(h.store.one("SELECT spec_json FROM experiments WHERE experiment_id=?",
                                  ref_obs[0]["experiment_id"])["spec_json"])
    assert spec["git_commit"] == its[1]["candidate_commit"] and spec["worktree"].endswith("ref-it2")
    # low fidelity overrides only declared params
    low = json.loads(h.store.one("SELECT spec_json FROM experiments WHERE experiment_id=?",
                                 f"{rid}-it1-r0-L2-p0-cand")["spec_json"])
    assert low["benchmark_params"]["n"] == 1000 and low["command"] == cfg.benchmark.command
    ev3 = json.loads(its[2]["evaluation_json"])
    assert not ev3["acceptable"] and "paired vs fresh reference" in ev3["summary"]
    # replay with the same config reproduces every recorded choice
    rep = replay(h.store, rid, cfg.evidence)
    assert rep["decisions"] >= 6 and rep["agreement"] == 1.0
    md = render_report(h.store, rid)
    assert "## Evidence (Phase 2)" in md and "adaptive_v1" in md


def test_low_fidelity_failure_is_pruned_without_full_run(tmp_path, repo):
    cfg = adaptive(tmp_path, repo, budget={"max_iterations": 1},
                   harnesses={"mock": {"type": "mock", "options": {"candidates": [{"block": 256}]}}})
    h = Harness(cfg, fn=noisy_fn())
    rid = h.new_run()
    h.loop().drive(rid)
    it = h.iterations(rid)[0]
    assert it["decision"] == "REJECT"
    ev = json.loads(it["evidence_json"])
    assert ev["terminal"] == "prune" and "correctness" in ev["reason"]
    full = h.store.one("SELECT COUNT(*) n FROM evidence_observations WHERE iteration_id=? AND fidelity=4",
                       it["iteration_id"])["n"]
    assert full == 0


def test_evidence_triggered_review_routes_to_independent_reviewer(tmp_path, repo):
    cfg = adaptive(tmp_path, repo,
                   harnesses={"mock": {"type": "mock", "options": {"candidates": [{"block": 32}, {"block": 256}]}},
                              "rev_same": {"type": "mock", "options": {}},
                              "rev_other": {"type": "mock", "options": {"model": "other-model"}}},
                   roles={"coordinator": {"harness": "mock"}, "engineer": {"harness": "mock"},
                          "reviewer": {"harness": "rev_same"}},
                   evidence={"routing": {"reviewer_pool": ["rev_same", "rev_other"]}},
                   budget={"max_iterations": 2})
    h = Harness(cfg, fn=noisy_fn(0.004))
    rid = h.new_run()
    h.loop().drive(rid)
    its = h.iterations(rid)
    assert [i["decision"] for i in its] == ["ACCEPT", "REJECT"]  # 256 fails correctness at low fidelity
    assert not h.adapters["rev_same"].calls
    reviews = h.adapters["rev_other"].calls
    assert len(reviews) == 1 and reviews[0].iteration_id == its[0]["iteration_id"]  # promotion only
    assert reviews[0].model == "other-model"  # a routed harness runs with its own model, not the role's
    info = json.loads(its[0]["evidence_json"])["review"]
    assert info["reasons"] == ["promotion"] and info["independent"] is True
    assert json.loads(its[1]["evidence_json"])["review"]["harness"] is None


def test_review_mode_never_is_a_human_override(tmp_path, repo):
    cfg = adaptive(tmp_path, repo, harnesses={"mock": {"type": "mock", "options": {"candidates": [{"block": 32}]}},
                                              "rev": {"type": "mock", "options": {"model": "m"}}},
                   roles={"coordinator": {"harness": "mock"}, "engineer": {"harness": "mock"},
                          "reviewer": {"harness": "rev"}},
                   evidence={"routing": {"mode": "never"}}, budget={"max_iterations": 1})
    h = Harness(cfg, fn=noisy_fn(0.004))
    h.loop().drive(h.new_run())
    assert not h.adapters["rev"].calls


def test_anti_thrash_switches_strategy_then_stops(tmp_path, repo):
    cfg = adaptive(tmp_path, repo, budget={"max_iterations": 10, "max_consecutive_failures": 10,
                                           "no_progress_iterations": None},
                   harnesses={"mock": {"type": "mock", "options": {"candidates": [{"block": 64}],
                                                                    "fail_implement": list(range(1, 20))}}},
                   evidence={"anti_thrash": {"switch_after": 2, "stop_after": 3}})
    h = Harness(cfg)
    rid = h.new_run()
    assert h.loop().drive(rid) == RunStatus.STOPPED.value
    run = h.run(rid)
    assert "anti-thrash" in run["stop_reason"] and "engineer_failed" in run["stop_reason"]
    its = h.iterations(rid)
    assert len(its) == 3
    assert its[2]["next_direction"].startswith("[anti-thrash]")
    hyp3 = [t for t in h.adapters["mock"].calls if t.kind == "hypothesize" and t.context["iteration_index"] == 3][0]
    assert "[anti-thrash]" in hyp3.context["direction_hint"]
    assert {t.point for t in load_traces(h.store, rid)} >= {"next_iteration"}


def test_identical_candidate_reuses_evidence(tmp_path, repo):
    def implement(task):
        wt = Path(task.cwd)
        (wt / "rl_candidate.json").write_text(json.dumps({"block": 512}) + "\n")
        _git(wt, "add", "-A")
        _git(wt, "-c", "user.name=m", "-c", "user.email=m@l", "commit", "-q", "-m", f"block 512 (iteration {task.context['iteration_index']})")
        return {"status": "implemented", "commit": _git(wt, "rev-parse", "HEAD").strip(), "summary": "512",
                "tunable_params": {"block": 512}}

    cfg = adaptive(tmp_path, repo, budget={"max_iterations": 2},
                   harnesses={"mock": {"type": "mock", "options": {"candidates": [{"block": 512}]}}})
    adapters = {"mock": MockAdapter("mock", cfg.harnesses["mock"].options, behaviors={"implement": implement})}
    h = Harness(cfg, adapters=adapters, fn=noisy_fn(0.004, {**PERF, 512: (1.30, 0.0)}))  # worse than baseline
    rid = h.new_run()
    h.loop().drive(rid)
    its = h.iterations(rid)
    assert [i["decision"] for i in its] == ["REJECT", "REJECT"]
    assert its[0]["candidate_commit"] != its[1]["candidate_commit"]  # different commits, identical tree
    ev2 = json.loads(its[1]["evidence_json"])
    assert ev2["reused_from_iteration"] == its[0]["iteration_id"]
    assert h.store.one("SELECT COUNT(*) n FROM experiments WHERE iteration_id=?", its[1]["iteration_id"])["n"] == 0


def test_crash_mid_evidence_resumes_without_duplicates(tmp_path, repo):
    cfg = adaptive(tmp_path, repo)
    ref = Harness(cfg, fn=noisy_fn(0.004))
    rid_ref = ref.new_run()
    ref.loop().drive(rid_ref)
    expected = [i["decision"] for i in ref.iterations(rid_ref)]
    n_ref = ref.store.one("SELECT COUNT(*) n FROM experiments WHERE run_id=?", rid_ref)["n"]

    cfg2 = adaptive(tmp_path / "b", repo)
    h = Harness(cfg2, fn=noisy_fn(0.004))
    rid = h.new_run()
    real_submit = h.executor.submit
    calls = {"n": 0}

    def crashing_submit(spec):
        calls["n"] += 1
        if calls["n"] == 6:
            raise KeyboardInterrupt("simulated runtime crash")
        return real_submit(spec)

    h.executor.submit = crashing_submit
    with pytest.raises(KeyboardInterrupt):
        h.loop().drive(rid)
    assert h.run(rid)["state"] == "EXECUTE"
    h.executor.submit = real_submit
    assert ResearchLoop(h.cfg, h.store, h.adapters, h.executor).drive(rid) == RunStatus.STOPPED.value
    assert [i["decision"] for i in h.iterations(rid)] == expected
    assert h.store.one("SELECT COUNT(*) n FROM experiments WHERE run_id=?", rid)["n"] == n_ref
    assert replay(h.store, rid, cfg2.evidence)["agreement"] == 1.0


def test_evidence_measurements_are_pinned_to_the_baseline_gpu(tmp_path, repo):
    def fn(spec):
        r = noisy_fn(0.004)(spec)
        return r.model_copy(update={"gpu_uuids": spec.resources.gpu_uuids or ["GPU-base"]})

    cfg = adaptive(tmp_path, repo, budget={"max_iterations": 1})
    cfg.benchmark.resources.gpus = 1
    h = Harness(cfg, fn=fn)
    rid = h.new_run()
    h.loop().drive(rid)
    specs = [json.loads(r["spec_json"]) for r in h.store.all(
        "SELECT spec_json FROM experiments WHERE run_id=? AND kind='benchmark'", rid)]
    assert specs and all(s["resources"]["gpu_uuids"] == ["GPU-base"] for s in specs)
