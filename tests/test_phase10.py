"""Opt-in runtime changes, exercised with real git and an offline executor."""
import json

import pytest

from researchloop.report import render_report
from tests.conftest import Harness
from tests.test_evidence_loop import adaptive, noisy_fn


@pytest.mark.parametrize("grace,hint,cap,count", [
    (True, "try a different tile", 5, 3),
    (False, "try a different tile", 5, 2),
    (True, "", 5, 2),
    (True, "try a different tile", 2, 2),
])
def test_directed_grace_is_bounded(tmp_path, repo, grace, hint, cap, count):
    cfg = adaptive(tmp_path, repo, budget=dict(max_iterations=cap, no_progress_iterations=2, directed_grace=grace),
                   evidence={"ablate": ["anti_thrash"]})
    h = Harness(cfg)
    h.adapters["mock"].behaviors["decide"] = lambda t: dict(
        decision="BRANCH", rationale="explore", next_direction="old" if t.context["iteration_index"] == 1 else hint)
    rid = h.new_run()
    assert h.loop().drive(rid) == "stopped"
    assert len(h.iterations(rid)) == count
    assert ("max_iterations" if cap == 2 else "no significant progress") in h.run(rid)["stop_reason"]


def test_full_first_keeps_checks_and_restores_ladder(tmp_path, repo):
    cfg = adaptive(tmp_path, repo, budget={"max_iterations": 2})
    cfg.evidence.fidelity.full_first = True
    cfg.harnesses["mock"].options["candidates"] = [{"block": 256}, {"block": 32}]
    h = Harness(cfg, fn=noisy_fn())
    rid = h.new_run()
    assert h.loop().drive(rid) == "stopped"
    a, b = h.iterations(rid)
    assert a["decision"] == "REJECT" and b["decision"] == "ACCEPT"
    assert {o["fidelity"] for o in json.loads(a["evidence_json"])["observations"]} == {4}
    assert "L2" in json.loads(b["evidence_json"])["low_diffs"]


def test_acp_last_message_tracks_chunks():
    from researchloop.adapters.acp import AcpClientHandler, json_from_message

    handler = AcpClientHandler(".", ".", {}, [])
    for mid, text in [("progress", "Checking…"), ("answer", '{"verdict":'), ("answer", '"approve"}')]:
        handler.on_notification("session/update", {"update": {
            "sessionUpdate": "agent_message_chunk", "messageId": mid, "content": {"type": "text", "text": text}}})
    assert json_from_message(handler.final_message()) == {"verdict": "approve"}


def test_acp_expired_session_starts_fresh_and_replay_cannot_supply_result(tmp_path, repo):
    from tests.test_adapters import _adapter, _task

    task = _task(tmp_path, repo, resume_session="expired")
    result = _adapter("message_json", tmp_path / "log").run_task(task, lambda _: None)
    assert result.output["hypothesis_id"] == "fake-h1"
    assert result.external["session_id"] != "expired" and "resumed_via" not in result.external
    task.resume_session = "replayed"
    result = _adapter("no_result", tmp_path / "log").run_task(task, lambda _: None)
    assert result.output is None and result.status == "failed"


@pytest.mark.parametrize("reuse", [False, True])
def test_acp_continuation_scoped_to_coordinator_and_run(tmp_path, repo, reuse):
    from tests.test_adapters import ACP_CMD

    cfg = adaptive(tmp_path, repo, agents={"reuse_coordinator_session": reuse},
                   harnesses={"acp": {"type": "acp", "options": {"command": ACP_CMD,
                               "env": {"FAKE_ACP_MODE": "message_json"}}}},
                   roles={"coordinator": {"harness": "acp"}, "reviewer": {"harness": "acp"}},
                   budget={"max_iterations": 1}, evidence={"routing": {"mode": "always"}})
    from researchloop.adapters.registry import build_adapters
    h = Harness(cfg, adapters=build_adapters(cfg))
    ids = []
    for _ in range(2):
        rid = h.new_run()
        assert h.loop().drive(rid) == "stopped"
        calls = h.store.all("SELECT kind,request_json,external_json FROM agent_tasks WHERE run_id=? AND harness='acp' "
                            "ORDER BY created_at", rid)
        assert [c["kind"] for c in calls] == ["hypothesize", "review", "decide"]
        hyp, review, decision = [json.loads(c["external_json"]) for c in calls]
        assert not json.loads(calls[0]["request_json"])["resume_session"]
        assert not json.loads(calls[1]["request_json"])["resume_session"]
        assert review["session_id"] != hyp["session_id"]
        assert (decision.get("resumed_via") == "session/resume") == reuse
        assert (decision["session_id"] == hyp["session_id"]) == reuse
        report = render_report(h.store, rid)
        assert "First acceptance came" in report
        assert ("continuation succeeded on 1 of 1" in report) == reuse
        ids.append(hyp["session_id"])
    assert ids[0] != ids[1]


def confirmation_harness(tmp_path, repo, reviews, *, enabled=True, fn=None, **budget):
    cfg = adaptive(tmp_path, repo, roles={"reviewer": {"harness": "mock"}},
                   research={"auto_decide_clear": True},
                   budget={"max_iterations": 1, **budget},
                   evidence={"routing": {"mode": "always", "confirm_statistical_concerns": enabled},
                             "stats": {"pairing": "promotion", "min_df_accept": 1, "max_pairs": 4}})
    h = Harness(cfg, fn=fn or noisy_fn(0.0001))
    answers = iter(reviews)
    h.adapters["mock"].behaviors["review"] = lambda t: next(answers)
    return h


STAT = {"verdict": "concerns", "statistical_only": True}
OK = {"verdict": "approve"}


def decisions(h, rid):
    return [r["final"] for r in h.store.all("SELECT final FROM decisions WHERE run_id=? ORDER BY id", rid)]


def test_confirmation_appends_once_across_crash_and_requires_review(tmp_path, repo):
    from researchloop.evidence.replay import replay
    h = confirmation_harness(tmp_path, repo, [STAT, OK])
    rid = h.new_run()
    real = h.executor.submit

    def crash(spec):
        if "-r1-L4-p2-ref" in spec.experiment_id:
            raise KeyboardInterrupt
        return real(spec)

    h.executor.submit = crash
    with pytest.raises(KeyboardInterrupt):
        h.loop().drive(rid)
    assert decisions(h, rid) == ["RETRY"]
    h.executor.submit = real
    assert h.loop().drive(rid) == "stopped"
    assert decisions(h, rid) == ["RETRY", "ACCEPT"]
    ev = json.loads(h.iterations(rid)[0]["evidence_json"])
    assert ev["paired"]["previous_pairs"] == 2 and ev["paired"]["n"] == 3
    assert ev["paired"]["variance"] == "own"
    assert ev["paired"]["alpha_look"] == pytest.approx(h.cfg.evidence.stats.alpha / 4)
    assert len({o["experiment_id"] for o in ev["observations"]}) == 8
    assert h.store.one("SELECT COUNT(*) n FROM evidence_observations")["n"] == 8
    reviews = [t for t in h.adapters["mock"].calls if t.kind == "review"]
    assert len(reviews) == 2 and reviews[1].context["previous_review"]["statistical_only"]
    assert replay(h.store, rid, h.cfg.evidence)["agreement"] == 1
    assert "Statistical follow-up" in render_report(h.store, rid)


@pytest.mark.parametrize("review,enabled", [
    ({"verdict": "concerns", "summary": "statistical only"}, True),
    ({"verdict": "reject", "statistical_only": True}, True),
    (STAT, False),
    ({"verdict": "concerns", "statistical_only": "yes"}, True),
])
def test_no_implicit_statistical_waiver(tmp_path, repo, review, enabled):
    h = confirmation_harness(tmp_path, repo, [review, review], enabled=enabled)
    rid = h.new_run()
    assert h.loop().drive(rid) == "needs_human"
    assert decisions(h, rid) == ["NEEDS_HUMAN"]


@pytest.mark.parametrize("limit,expected", [(0, ["REJECT"]), (1, ["RETRY", "REJECT"]),
                                             (8, ["RETRY", "RETRY", "REJECT"])])
def test_unresolved_concerns_keep_incumbent_and_bound_pairs(tmp_path, repo, limit, expected):
    h = confirmation_harness(tmp_path, repo, [STAT]*4, max_experiment_retries=limit)
    rid = h.new_run()
    assert h.loop().drive(rid) == "stopped"
    assert decisions(h, rid) == expected
    assert h.run(rid)["best_commit"] == h.run(rid)["baseline_commit"]
    assert json.loads(h.iterations(rid)[0]["evidence_json"])["paired"]["n"] <= 4


def test_failed_confirmation_constraint_cannot_promote(tmp_path, repo):
    def fn(spec):
        res = noisy_fn(0.0001)(spec)
        if "-r1-" in spec.experiment_id and spec.experiment_id.endswith("-cand"):
            res.metrics["correctness_passed"] = False
        return res

    h = confirmation_harness(tmp_path, repo, [STAT, OK], fn=fn)
    rid = h.new_run()
    assert h.loop().drive(rid) == "stopped"
    assert decisions(h, rid) == ["RETRY", "REJECT"]


def test_confirmation_budget_cannot_reuse_old_accept(tmp_path, repo):
    h = confirmation_harness(tmp_path, repo, [STAT, OK])
    rid = h.new_run()
    while not decisions(h, rid):
        assert h.loop().drive(rid, max_steps=1) == "running"
    h.cfg.budget.max_wall_seconds = 0
    assert h.loop().drive(rid) == "stopped"
    assert decisions(h, rid) == ["RETRY", "REJECT"]
    ev = json.loads(h.iterations(rid)[0]["evidence_json"])
    assert ev["paired"]["verdict"] == "continue" and ev["paired"]["n"] == 2


def test_explicit_human_approval_retained(tmp_path, repo):
    h = confirmation_harness(tmp_path, repo, [STAT])
    h.cfg.security.human_approval_for = ["accept"]
    rid = h.new_run()
    assert h.loop().drive(rid) == "needs_human"
    assert decisions(h, rid) == ["NEEDS_HUMAN"]


@pytest.mark.parametrize("floor", [1, 2])
def test_pooled_variance_respects_own_sample_floor(tmp_path, repo, floor):
    cfg = adaptive(tmp_path, repo, budget={"max_iterations": 2},
                   evidence={"stats": {"min_df_accept": 1, "min_own_pairs_accept": floor}})
    h = Harness(cfg, fn=noisy_fn(0.0001))
    rid = h.new_run()
    assert h.loop().drive(rid) == "stopped"
    it = h.iterations(rid)[1]
    assert it["decision"] == "ACCEPT"
    paired = json.loads(it["evidence_json"])["paired"]
    assert paired["variance"] == "pooled" and paired["n"] == floor


def test_confirmation_rejects_device_change(tmp_path, repo):
    def fn(spec):
        gpu = "other" if "-r1-" in spec.experiment_id else "original"
        return noisy_fn(0.0001)(spec).model_copy(update={"gpu_uuids": [gpu]})

    h = confirmation_harness(tmp_path, repo, [STAT, OK], fn=fn)
    h.cfg.benchmark.resources.gpus = 1
    rid = h.new_run()
    assert h.loop().drive(rid) == "stopped"
    assert decisions(h, rid) == ["RETRY", "REJECT"]
    assert "device mismatch" in h.iterations(rid)[0]["evaluation_json"]


def test_confirmation_requires_new_approval(tmp_path, repo):
    h = confirmation_harness(tmp_path, repo, [STAT, {"verdict": "reject"}])
    rid = h.new_run()
    assert h.loop().drive(rid) == "needs_human"
    assert decisions(h, rid) == ["RETRY", "NEEDS_HUMAN"]


def test_inconclusive_candidate_does_not_stop_next_hypothesis(tmp_path, repo):
    h = confirmation_harness(tmp_path, repo, [STAT, OK], max_iterations=2, max_experiment_retries=0)
    rid = h.new_run()
    assert h.loop().drive(rid) == "stopped"
    assert decisions(h, rid) == ["REJECT", "ACCEPT"]
    assert h.run(rid)["best_iteration"] == 2


@pytest.mark.parametrize("arm", ["baseline", "optimized", "strong-first", "diverse"])
def test_effective_pilot_configuration(tmp_path, monkeypatch, arm):
    from pathlib import Path
    from researchloop.config import Config
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import phase10_pilot as pilot

    p9 = pilot.p9
    for task in p9.RLBENCH2_TASKS:
        c, _ = pilot.real.load(p9.suite_dir("rlbench2") / task)
        inst = pilot.real.instance(c, p9.iid("rtx3070ti"))
        rd = tmp_path / task / arm
        d = pilot.pilot_config(c, rd / "repo", rd, inst, "GPU-test", "rtx3070ti", arm)
        cfg = Config.model_validate(d)
        assert not pilot.check_project(c, cfg, instance_id=p9.iid("rtx3070ti"))
        assert cfg.agents.reuse_coordinator_session == (arm != "baseline")
        assert cfg.evidence.routing.confirm_statistical_concerns == (arm != "baseline")
        assert cfg.evidence.stats.strong_effect_min_df == (1 if arm == "strong-first" else None)
        assert "quality_failure" in cfg.evidence.routing.triggers
        assert cfg.evidence.stats.min_own_pairs_accept == (1 if arm == "baseline" else 2)
        assert cfg.budget.max_iterations == (1 if arm == "strong-first" else 4)
        assert cfg.research.diversify_before_stop == (arm == "diverse")
        assert not cfg.memory.enabled
    monkeypatch.setitem(p9.V2_OVERLAY["stats"], "strong_effect_min_df", 1)
    with pytest.raises(ValueError, match="overlay was not applied"):
        pilot.pilot_config(c, rd / "repo", rd, inst, "GPU-test", "rtx3070ti", arm)


@pytest.mark.parametrize("enabled,limit", [(True, 2), (False, 2), (True, None)])
def test_exploration_hint_uses_measured_history_only_at_boundary(tmp_path, repo, enabled, limit):
    cfg = adaptive(tmp_path, repo, research={"diversify_before_stop": enabled},
                   budget={"max_iterations": 3, "no_progress_iterations": limit})
    cfg.roles.coordinator.history_window = 0
    cfg.harnesses["mock"].options["candidates"] = [{"block": 32}, {"block": 512}, {"block": 64}]
    h = Harness(cfg)
    rid = h.new_run()
    assert h.loop().drive(rid) == "stopped"
    assert decisions(h, rid) == ["ACCEPT", "REJECT", "ACCEPT"]
    first, second, third = [t.context for t in h.adapters["mock"].calls if t.kind == "hypothesize"]
    assert "exploration" not in first and "exploration" not in second
    if enabled and limit:
        assert third["history"] == []
        assert third["exploration"]["untried_values"] == {"block": [64, 128, 256]}
    else:
        assert "exploration" not in third


def test_pilot_usage_counts_only_prompt_replies_and_preserves_missing(tmp_path, monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from phase10_score import usage

    path = tmp_path / "transcript"
    assert all(v is None for v in usage(path).values())
    messages = [
        ("in", {"id": 0, "result": {"usage": {"inputTokens": 9000}}}),
        ("out", {"id": 1, "method": "session/prompt"}),
        ("in", {"id": 1, "result": {"usage": {"inputTokens": 2, "outputTokens": 0, "totalTokens": 8}}}),
        ("out", {"id": 2, "method": "session/prompt"}),
        ("in", {"id": 2, "result": {"usage": {"inputTokens": 3, "outputTokens": 4, "cachedReadTokens": 7}}}),
    ]
    path.write_text("".join(json.dumps(dict(dir=d, msg=m)) + "\n" for d, m in messages))
    assert usage(path) == dict(inputTokens=5, outputTokens=4, cachedReadTokens=None, totalTokens=None)
