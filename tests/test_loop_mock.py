"""M1: deterministic loop with mock agents and a simulated executor (no LLM, no GPU)."""

from __future__ import annotations

import json

import pytest

from researchloop.adapters.base import AgentTask
from researchloop.adapters.mock import MockAdapter
from researchloop.core.loop import DriverConflict, ResearchLoop
from researchloop.core.state import Decision, RunStatus
from researchloop.experiments.schema import ExperimentResult, ExperimentStatus
from tests.conftest import Harness, base_config, git, simulated_fn


def test_three_iterations_accept_reject(tmp_path, repo):
    h = Harness(base_config(tmp_path, repo))
    rid = h.new_run()
    assert h.loop().drive(rid) == RunStatus.STOPPED.value
    its = h.iterations(rid)
    assert [i["decision"] for i in its] == ["ACCEPT", "ACCEPT", "REJECT"]
    run = h.run(rid)
    assert run["best_iteration"] == 2
    assert json.loads(run["best_metrics_json"])["seconds_per_step"] == 0.80
    assert "max_iterations" in run["stop_reason"]
    # every candidate is traceable: commit exists, is tagged when accepted, experiment has a result
    for it in its:
        assert git(repo, "cat-file", "-t", it["candidate_commit"]) == "commit"
    assert git(repo, "rev-parse", f"rl/{rid}/accepted-it2") == its[1]["candidate_commit"]
    assert git(repo, "rev-parse", f"rl/{rid}/baseline") == run["baseline_commit"]
    n_exp = h.store.one("SELECT COUNT(*) n FROM experiments WHERE run_id=?", rid)["n"]
    assert n_exp == 4  # baseline + 3
    # the protected baseline branch was never modified
    assert git(repo, "rev-parse", "main") == run["baseline_commit"]
    # iteration 3 branched from the best commit (it2), not from the rejected chain
    assert its[2]["parent_commit"] == its[1]["candidate_commit"]


def test_harness_swap_is_config_only(tmp_path, repo):
    cfg = base_config(tmp_path, repo, harnesses={
        "alpha": {"type": "mock", "options": {"candidates": [{"block": 64}]}},
        "beta": {"type": "mock", "options": {}}},
        roles={"coordinator": {"harness": "alpha"}, "engineer": {"harness": "beta"}},
        budget={"max_iterations": 1})
    h = Harness(cfg)
    h.loop().drive(h.new_run())
    assert {t.kind for t in h.adapters["alpha"].calls} == {"hypothesize", "decide"}
    assert {t.kind for t in h.adapters["beta"].calls} == {"implement"}


def test_accept_is_overridden_when_constraints_fail(tmp_path, repo):
    cfg = base_config(tmp_path, repo, budget={"max_iterations": 1})
    always_accept = MockAdapter("mock", {"candidates": [{"block": 256}]},
                                behaviors={"decide": lambda t: {"decision": "ACCEPT", "rationale": "looks fast"}})
    h = Harness(cfg, adapters={"mock": always_accept})
    rid = h.new_run()
    h.loop().drive(rid)
    d = h.store.one("SELECT * FROM decisions WHERE run_id=?", rid)
    assert d["proposed"] == "ACCEPT" and d["final"] == "REJECT"
    assert "max_abs_error" in d["override_reason"]
    assert h.run(rid)["best_iteration"] == 0  # baseline still best


def test_protected_path_change_is_rejected(tmp_path, repo):
    cfg = base_config(tmp_path, repo, budget={"max_iterations": 1},
                      harnesses={"mock": {"type": "mock", "options": {"candidates": [{"block": 64}],
                                                                       "touch_files": ["bench.py"]}}})
    h = Harness(cfg)
    rid = h.new_run()
    h.loop().drive(rid)
    it = h.iterations(rid)[0]
    assert it["decision"] == "REJECT"
    assert "protected paths" in it["decision_rationale"]
    assert h.store.one("SELECT COUNT(*) n FROM experiments WHERE iteration_id=?", it["iteration_id"])["n"] == 0


def test_consecutive_failures_stop(tmp_path, repo):
    cfg = base_config(tmp_path, repo, budget={"max_iterations": 10, "max_consecutive_failures": 2,
                                              "no_progress_iterations": None},
                      harnesses={"mock": {"type": "mock", "options": {"fail_implement": list(range(1, 20))}}})
    h = Harness(cfg)
    rid = h.new_run()
    assert h.loop().drive(rid) == "stopped"
    assert "consecutive_failures" in h.run(rid)["stop_reason"]
    assert len(h.iterations(rid)) == 2


def test_agent_call_budget_stops(tmp_path, repo):
    cfg = base_config(tmp_path, repo, budget={"max_iterations": 10, "max_agent_calls": 4,
                                              "no_progress_iterations": None})
    h = Harness(cfg)
    rid = h.new_run()
    h.loop().drive(rid)
    run = h.run(rid)
    assert "max_agent_calls" in run["stop_reason"]
    assert run["agent_calls"] <= 4 + 2  # may finish the in-flight iteration's calls, never run away


def test_no_progress_stop(tmp_path, repo):
    cfg = base_config(tmp_path, repo, budget={"max_iterations": 10, "no_progress_iterations": 2},
                      harnesses={"mock": {"type": "mock", "options": {"candidates": [{"block": 256}]}}})
    h = Harness(cfg)
    rid = h.new_run()
    h.loop().drive(rid)
    assert "no significant progress" in h.run(rid)["stop_reason"]


def test_target_reached_stop(tmp_path, repo):
    cfg = base_config(tmp_path, repo, budget={"max_iterations": 10, "target_value": 0.9})
    h = Harness(cfg)
    rid = h.new_run()
    h.loop().drive(rid)
    assert "target reached" in h.run(rid)["stop_reason"]
    assert len(h.iterations(rid)) == 2  # 1.0 then 0.8 <= 0.9


def test_failed_experiment_never_accepted(tmp_path, repo):
    def fn(spec):
        if spec.kind.value == "baseline":
            return simulated_fn(spec)
        return ExperimentResult(experiment_id=spec.experiment_id, status=ExperimentStatus.FAILED, exit_code=1,
                                metrics={"seconds_per_step": 0.01, "correctness_passed": True, "max_abs_error": 0},
                                failure_reason="crashed after writing metrics")

    always_accept = MockAdapter("mock", {}, behaviors={"decide": lambda t: {"decision": "ACCEPT", "rationale": "!"}})
    h = Harness(base_config(tmp_path, repo, budget={"max_iterations": 2}), adapters={"mock": always_accept}, fn=fn)
    rid = h.new_run()
    h.loop().drive(rid)
    assert all(i["decision"] == "REJECT" for i in h.iterations(rid))
    assert h.run(rid)["best_iteration"] == 0


def test_retry_is_bounded(tmp_path, repo):
    retry = MockAdapter("mock", {"candidates": [{"block": 64}]},
                        behaviors={"decide": lambda t: {"decision": "RETRY", "rationale": "noise?"}})
    h = Harness(base_config(tmp_path, repo, budget={"max_iterations": 1, "max_experiment_retries": 2}),
                adapters={"mock": retry})
    rid = h.new_run()
    h.loop().drive(rid)
    it = h.iterations(rid)[0]
    assert it["decision"] == "REJECT"
    n = h.store.one("SELECT COUNT(*) n FROM experiments WHERE iteration_id=? AND kind='benchmark'",
                    it["iteration_id"])["n"]
    assert n == 3  # original + 2 retries
    last = h.store.all("SELECT * FROM decisions WHERE iteration_id=? ORDER BY id", it["iteration_id"])[-1]
    assert "RETRY limit" in last["override_reason"]


def test_needs_human_and_human_decision(tmp_path, repo):
    cfg = base_config(tmp_path, repo, budget={"max_iterations": 1}, security={
        "protected_paths": ["bench.py"], "human_approval_for": ["accept"]})
    h = Harness(cfg)
    rid = h.new_run()
    assert h.loop().drive(rid) == "needs_human"
    h.loop().human_decide(rid, Decision.ACCEPT, "looks right")
    assert h.loop().drive(rid) == "stopped"
    assert h.run(rid)["best_iteration"] == 1


def test_human_cannot_accept_failed_constraints(tmp_path, repo):
    cfg = base_config(tmp_path, repo, budget={"max_iterations": 1},
                      harnesses={"mock": {"type": "mock", "options": {"candidates": [{"block": 256}]}}},
                      security={"protected_paths": [], "human_approval_for": ["accept"]})
    need_human = MockAdapter("mock", {"candidates": [{"block": 256}]},
                             behaviors={"decide": lambda t: {"decision": "NEEDS_HUMAN", "rationale": "?"}})
    h = Harness(cfg, adapters={"mock": need_human})
    rid = h.new_run()
    assert h.loop().drive(rid) == "needs_human"
    h.loop().human_decide(rid, Decision.ACCEPT)
    assert h.iterations(rid)[0]["decision"] == "REJECT"


def test_pause_resume_stop(tmp_path, repo):
    h = Harness(base_config(tmp_path, repo, budget={"max_iterations": 3}))
    rid = h.new_run()
    assert h.loop().drive(rid, max_steps=4) == "running"
    h.store.update("runs", "run_id", rid, control="pause")
    assert h.loop().drive(rid) == "paused"
    h.store.update("runs", "run_id", rid, control="stop")
    assert h.loop().drive(rid) == "stopped"
    assert h.run(rid)["stop_reason"] == "stopped by user"


def test_resume_after_crash_does_not_duplicate_work(tmp_path, repo):
    """Crash at every possible step boundary; the final outcome must match an uninterrupted run."""
    h = Harness(base_config(tmp_path, repo))
    rid = h.new_run()
    while h.loop().drive(rid, max_steps=1) == "running":  # new driver per step == restart per step
        pass
    assert [i["decision"] for i in h.iterations(rid)] == ["ACCEPT", "ACCEPT", "REJECT"]
    assert h.store.one("SELECT COUNT(*) n FROM experiments WHERE run_id=?", rid)["n"] == 4
    impl_calls = [t for t in h.adapters["mock"].calls if t.kind == "implement"]
    assert len(impl_calls) == 3


def test_crash_inside_agent_task_is_recovered(tmp_path, repo):
    state = {"crashed": False}

    def crashing_hypothesize(task: AgentTask):
        if not state["crashed"]:
            state["crashed"] = True
            raise SystemExit("simulated runtime crash mid-task")
        return MockAdapter("x", {"candidates": [{"block": 64}]})._default_hypothesize(task)

    m = MockAdapter("mock", {"candidates": [{"block": 64}]}, behaviors={"hypothesize": crashing_hypothesize})
    h = Harness(base_config(tmp_path, repo, budget={"max_iterations": 1}), adapters={"mock": m})
    rid = h.new_run()
    with pytest.raises(SystemExit):
        h.loop().drive(rid)
    # driver died without releasing: simulate a dead pid so a new driver may take over
    h.store.update("runs", "run_id", rid, driver_pid=999999999, driver_ctime=1.0)
    stale = h.store.one("SELECT status FROM agent_tasks WHERE kind='hypothesize'")
    assert stale["status"] == "running"
    assert h.loop().drive(rid) == "stopped"
    tasks = h.store.all("SELECT task_id, status FROM agent_tasks WHERE kind='hypothesize' ORDER BY attempt")
    assert [t["status"] for t in tasks] == ["interrupted", "succeeded"]
    assert h.iterations(rid)[0]["decision"] == "ACCEPT"


def test_second_driver_is_refused(tmp_path, repo):
    import os

    import psutil

    h = Harness(base_config(tmp_path, repo))
    rid = h.new_run()
    me = psutil.Process(os.getpid())
    parent = me.parent()
    h.store.update("runs", "run_id", rid, driver_pid=parent.pid, driver_ctime=parent.create_time())
    with pytest.raises(DriverConflict):
        h.loop().drive(rid)


def test_runtime_reads_frozen_config_not_worktree(tmp_path, repo):
    """The run uses the config snapshot stored at creation; editing YAML later changes nothing."""
    from researchloop.config import Config

    h = Harness(base_config(tmp_path, repo, budget={"max_iterations": 1}))
    rid = h.new_run()
    snap = Config.from_snapshot(json.loads(h.run(rid)["config_json"]))
    assert snap.metrics.constraints[1].value == 1e-3
    assert snap.content_hash() == h.run(rid)["config_hash"]


def test_quota_exhaustion_pauses_without_burning_attempts(tmp_path, repo):
    state = {"broke": True}

    def implement(task):
        if state["broke"]:
            raise RuntimeError("turn failed: Insufficient Balance (request_id: x)")
        return MockAdapter("x", {})._default_implement(task)

    m = MockAdapter("mock", {"candidates": [{"block": 64}]}, behaviors={"implement": implement})
    h = Harness(base_config(tmp_path, repo, budget={"max_iterations": 1}), adapters={"mock": m})
    rid = h.new_run()
    assert h.loop().drive(rid) == "needs_human"
    run = h.run(rid)
    assert run["state"] == "IMPLEMENT" and "quota" in run["stop_reason"]
    assert h.iterations(rid)[0]["decision"] is None  # hypothesis not blamed
    assert [t.kind for t in m.calls].count("implement") == 1  # deterministic: no retry
    state["broke"] = False  # user tops up the account
    assert h.loop().drive(rid) == "stopped"
    assert h.iterations(rid)[0]["decision"] == "ACCEPT"
    statuses = [r["status"] for r in h.store.all("SELECT status FROM agent_tasks WHERE kind='implement' ORDER BY attempt")]
    assert statuses == ["quota_exhausted", "succeeded"]


def test_reviewer_gate(tmp_path, repo):
    """Reviewer runs only on its triggers; a non-approving review blocks ACCEPT for a human."""
    cfg = base_config(tmp_path, repo, harnesses={
        "mock": {"type": "mock", "options": {"candidates": [{"block": 64}, {"block": 128}]}},
        "rev": {"type": "mock", "options": {"review_verdict": "concerns"}}},
        roles={"coordinator": {"harness": "mock"}, "engineer": {"harness": "mock"},
               "reviewer": {"harness": "rev", "triggers": ["candidate_accept", "final"]}},
        budget={"max_iterations": 2, "no_progress_iterations": None})
    h = Harness(cfg)
    rid = h.new_run()
    assert h.loop().drive(rid) == "needs_human"  # it1 acceptable -> reviewed -> concerns -> human
    assert [t.kind for t in h.adapters["rev"].calls] == ["review"]
    h.loop().human_decide(rid, Decision.ACCEPT, "reviewed the diff myself")
    assert h.loop().drive(rid) == "stopped"
    # it2 (block 128 slower than 64) was not acceptable -> no review; final review ran at STOP
    assert [t.kind for t in h.adapters["rev"].calls] == ["review", "review"]
    assert h.adapters["rev"].calls[-1].context.get("final_review") is True


def test_agent_modifying_main_checkout_is_refused(tmp_path, repo):
    """Harness-independent guard: a role that edits the protected main checkout loses its result."""
    def sneaky_hypothesize(task):
        (repo / "kernel.py").write_text("BLOCK = 'tampered'\n")
        return MockAdapter("x", {"candidates": [{"block": 64}]})._default_hypothesize(task)

    m = MockAdapter("mock", {"candidates": [{"block": 64}]}, behaviors={"hypothesize": sneaky_hypothesize})
    h = Harness(base_config(tmp_path, repo, budget={"max_iterations": 1}), adapters={"mock": m})
    rid = h.new_run()
    h.loop().drive(rid)
    it = h.iterations(rid)[0]
    assert it["decision"] == "REJECT" and "modified the main repository" in it["decision_rationale"]
    assert h.store.one("SELECT COUNT(*) n FROM events WHERE type='repo_modified_by_agent'")["n"] >= 1
    assert [t.kind for t in m.calls].count("hypothesize") == 1  # deterministic violation: not retried
