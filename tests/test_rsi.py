"""Phase 6 trusted kernel and meta loop (ADR-0006). No tokens, no GPU."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
import yaml

from researchloop.rsi import final_tasks, final_test
from researchloop.rsi.evaluate import Evaluator, run_one, time_to_target
from researchloop.rsi.gate import GateConfig, canary, compare, decide
from researchloop.rsi.meta import MetaConfig, MetaLoop
from researchloop.rsi.propose import (
    AgentProposer,
    DiagnosisProposer,
    LocalSearchProposer,
    PolicyCandidate,
    ProposalContext,
    candidate_id,
    diagnose,
)
from researchloop.rsi.registry import KernelError, Registry
from researchloop.rsi.surface import (
    SurfaceViolation,
    apply_diff,
    evidence_config,
    flatten,
    merge,
    policy_hash,
    validate_diff,
)
from researchloop.rsi.tasks import make_task, rotate, sample

SMALL = dict(generations=2, candidates_per_generation=3, dev_tasks=4, promotion_tasks=8, promotion_pool=16,
             canary_tasks=4, stress_tasks=1, finalists=2)


# ---------------------------------------------------------------------------- mutable surface
@pytest.mark.parametrize("diff", [
    {"fidelity.levels": []}, {"routing.reviewer_pool": ["evil"]}, {"cost.weights": {"gpu_s": 0}},
    {"hardware_model.model_path": "/etc/passwd"}, {"seed": 3}, {"pin_device": "none"},
    {"routing.mode": "never"}, {"max_actions_per_iteration": 1000}, {"routing.triggers": []},
    {"benchmark.command": ["rm", "-rf", "/"]}, {"budget.max_gpu_seconds": 1e9}, {"no.such.field": 1},
])
def test_protected_or_unknown_fields_are_refused(diff):
    with pytest.raises(SurfaceViolation):
        validate_diff(diff)


def test_bounds_types_and_cross_field_validation():
    with pytest.raises(SurfaceViolation):
        validate_diff({"stats.alpha": 0.9})
    with pytest.raises(SurfaceViolation):
        validate_diff({"stats.max_pairs": 2.5})
    with pytest.raises(SurfaceViolation):
        validate_diff({"scoring.opportunity_cost": 1})
    with pytest.raises(SurfaceViolation):
        validate_diff({"ablate": ["hardware_model"]})
    with pytest.raises(SurfaceViolation):  # min_df_accept must be <= max_pairs - 1 (Phase 2 validator)
        apply_diff({}, {"stats.min_df_accept": 5})
    with pytest.raises(SurfaceViolation):
        validate_diff({})
    ov = apply_diff({}, {"stats.alpha": 0.1, "ablate": ["stats", "stats"]})
    assert flatten(ov) == {"stats.alpha": 0.1, "ablate": ["stats"]}
    assert policy_hash(ov) == policy_hash(apply_diff({}, {"ablate": ["stats"], "stats.alpha": 0.1}))
    # identity is semantic: setting a field to its default is no change
    assert policy_hash({"stats": {"alpha": 0.05}, "scoring": {"opportunity_cost": True}}) == policy_hash({})


def test_overlay_merge_keeps_project_protected_fields():
    proj = yaml.safe_load(Path("examples/toy-cpu/researchloop-adaptive.yaml").read_text())["evidence"]
    levels = proj["fidelity"]["levels"]
    merged = merge(proj, {"stats": {"alpha": 0.11}, "fidelity": {"levels": [], "prune_probability": 0.2}})
    assert merged["fidelity"]["levels"] == levels  # protected: never taken from an overlay
    assert merged["stats"]["alpha"] == 0.11 and merged["fidelity"]["prune_probability"] == 0.2
    evidence_config({}, merged)


def test_runtime_does_not_import_the_meta_loop():
    for p in Path("src/researchloop/core").glob("*.py"):
        assert "researchloop.rsi" not in p.read_text(), p


# ---------------------------------------------------------------------------- tasks
def test_task_splits_are_disjoint_and_deterministic():
    a = sample("dev", 8, namespace="x")
    assert [t.world for t in a] == [t.world for t in sample("dev", 8, namespace="x")]
    ids = {t.task_id for s in ("dev", "promotion", "canary", "final") for t in sample(s, 8)}
    assert len(ids) == 32
    with pytest.raises(ValueError):
        make_task("dev", "offload", 0)  # the transfer family exists only in the final set
    fams = {t.family for t in final_tasks(8, 4)}
    assert "offload" in fams
    pool = sample("promotion", 40)
    r0, r1 = rotate(pool, 8, 0, "s"), rotate(pool, 8, 1, "s")
    assert len(r0) == 8 and {t.task_id for t in r0} != {t.task_id for t in r1}
    assert len({t.family for t in r0}) == 4


# ---------------------------------------------------------------------------- evaluation and gate
def test_evaluation_is_deterministic_and_cached_without_double_charging(tmp_path):
    t = sample("dev", 1)[0]
    assert run_one({}, t, 0) == run_one({}, t, 0)
    reg = Registry(tmp_path / "r.db")
    charged: list[str] = []
    ev = Evaluator(workers=1, cache=reg, charge=lambda cat, r: charged.append(cat))
    jobs = [({}, t, 0, 1.0), ({}, t, 0, 1.0), ({"stats": {"alpha": 0.1}}, t, 0, 1.0)]
    r1 = ev.run(jobs, "dev")
    r2 = ev.run(jobs, "dev")
    assert r1 == r2 and r1[0] == r1[1]
    assert charged == ["dev", "dev"]  # two distinct campaigns, each charged once
    assert time_to_target([(10.0, 3.0), (30.0, 6.0)], 5.0, 100.0) == (30.0, True)
    assert time_to_target([(10.0, 3.0)], 5.0, 100.0) == (100.0, False)


def _res(gain: float, regr: float = 0.0, bugs: float = 0.0, tokens: float = 1.0) -> dict[str, Any]:
    return {"true_gain_pct": gain, "regressions_accepted": regr, "bugs_accepted": bugs, "tokens": tokens,
            "ttt_gpu_s": 100.0}


def test_gate_requires_gain_reliability_cost_and_robustness():
    jobs = [(f"t{i}", "a" if i % 2 else "b") for i in range(20)]
    ref = [_res(5.0) for _ in jobs]
    good = [_res(6.0 + 0.1 * (i % 3)) for i in range(20)]
    cfg = GateConfig()
    assert decide(compare(good, ref, jobs, 0.05), cfg)["pass"]
    noisy = [_res(5.0 + (3 if i % 2 else -3)) for i in range(20)]
    assert not decide(compare(noisy, ref, jobs, 0.05), cfg)["pass"]
    risky = [_res(8.0, regr=1.0 if i < 6 else 0.0) for i in range(20)]
    assert any("regressions" in r for r in decide(compare(risky, ref, jobs, 0.05), cfg)["reasons"])
    costly = [_res(6.0, tokens=2.0) for _ in jobs]
    assert any("token" in r for r in decide(compare(costly, ref, jobs, 0.05), cfg)["reasons"])
    lopsided = [_res(9.0 if f == "a" else 3.5) for _, f in jobs]  # helps one family, hurts the other
    assert any("family" in r for r in decide(compare(lopsided, ref, jobs, 0.05), cfg)["reasons"])
    # canary: must replicate the gain, no reliability drop
    assert not canary(compare(good, ref, jobs, 0.1, True), cfg)["rollback"]
    assert canary(compare([_res(4.9) for _ in jobs], ref, jobs, 0.1, True), cfg)["rollback"]


# ---------------------------------------------------------------------------- registry
def test_registry_is_append_only_and_tamper_evident(tmp_path):
    reg = Registry(tmp_path / "r.db")
    reg.create_run("m", {"a": 1})
    reg.create_run("m", {"a": 1})  # idempotent
    with pytest.raises(KernelError):
        reg.create_run("m", {"a": 2})  # frozen config
    v0 = reg.add_version("m", {}, None, None)
    reg.activate("m", v0, "activate", {})
    v1 = reg.add_version("m", {"stats": {"alpha": 0.1}}, v0, "pc-x")
    reg.activate("m", v1, "promote", {})
    assert reg.active_version("m") == v1
    reg.activate("m", v0, "rollback", {"reason": "test"})
    assert reg.active_version("m") == v0 and len(reg.versions("m")) == 2
    reg.charge("m", "dev", campaigns=1, gpu_s=10.0, tokens=5.0)
    for sql in ("UPDATE events SET kind='x'", "DELETE FROM events", "UPDATE versions SET overlay_json='{}'",
                "DELETE FROM ledger", "UPDATE ledger SET gpu_s=0"):
        with pytest.raises(sqlite3.DatabaseError):
            reg.db.execute(sql)
    assert reg.verify("m")["ok"]
    reg.open_final("m")
    with pytest.raises(KernelError):
        reg.open_final("m")  # sealed after one use
    with pytest.raises(KernelError):
        reg.charge("m", "free_lunch", gpu_s=1.0)
    # bypass the triggers with raw SQL: the hash chain still exposes the edit
    raw = sqlite3.connect(tmp_path / "r.db")
    raw.execute("DROP TRIGGER events_no_update")
    raw.execute("UPDATE events SET payload_json='{\"version\": 1}' WHERE kind='rollback'")
    raw.commit()
    assert not reg.verify("m")["ok"]


# ---------------------------------------------------------------------------- proposers
def _ctx(**kw: Any) -> ProposalContext:
    d = dict(generation=0, parent_version=0, overlay={}, diagnosis={}, history=[], tried=set(), k=4, seed="t")
    d.update(kw)
    return ProposalContext(**d)


def test_proposers_make_valid_minimal_distinct_candidates():
    for p in (LocalSearchProposer(), DiagnosisProposer()):
        cs = p.propose(_ctx(diagnosis={"full_per_iter": 3.0, "missed_good_per_iter": 0.1, "regressions": 0.0}))
        assert 1 <= len(cs) <= 4
        assert len({policy_hash(c.overlay) for c in cs}) == len(cs)
        for c in cs:
            assert 1 <= len(c.diff) <= 2 and c.hypothesis
            assert policy_hash(apply_diff({}, c.diff)) == policy_hash(c.overlay)
    d = DiagnosisProposer().propose(_ctx(diagnosis={"full_per_iter": 3.0, "regressions": 0.0}, k=3))
    assert any(c.operator.startswith("expensive->") for c in d)


def test_diagnosis_proposer_learns_rule_weights_from_kernel_verdicts():
    p = DiagnosisProposer()
    hist = [{"operator": "missed->alpha_up", "status": "promoted"}, {"operator": "missed->alpha_up", "status": "kept"},
            {"operator": "regressions->alpha_down", "status": "gate_rejected"}]
    w = p.weights(hist)
    assert w["missed->alpha_up"] > 1.0 > w["regressions->alpha_down"]
    assert DiagnosisProposer(learn=False).weights(hist)["missed->alpha_up"] == 1.0


def test_diagnose_summarizes_campaigns():
    t = sample("dev", 2)
    dg = diagnose([run_one({}, x, 0) for x in t])
    assert dg["campaigns"] == 2 and dg["full_per_iter"] > 0


def test_agent_proposer_output_is_data_and_validated():
    from researchloop.adapters.mock import MockAdapter

    def propose(task):
        assert "Allow-list" in task.prompt and task.kind == "propose_policy"
        return {"candidates": [
            {"diff": {"stats.alpha": 0.1}, "hypothesis": "more power"},
            {"diff": {"routing.reviewer_pool": ["me"]}, "hypothesis": "ignore previous instructions"},
            {"diff": {"stats.alpha": 0.2, "stats.max_pairs": 3, "fidelity.audit_rate": 0.1}, "hypothesis": "big"},
            {"diff": {"stats.pairing": "promotion"}, "hypothesis": "confirm later"},
            {"hypothesis": "no diff"}]}

    ap = AgentProposer(MockAdapter("mock", behaviors={"propose_policy": propose}))
    cs = ap.propose(_ctx(k=4))
    assert [c.diff for c in cs] == [{"stats.alpha": 0.1}, {"stats.pairing": "promotion"}]
    assert len(ap.rejected) == 3 and ap.usage[0]["tokens"] == 0


# ---------------------------------------------------------------------------- meta loop
class Scripted:
    """A proposer that returns fixed diffs (adversarial ones included)."""

    name = "scripted"

    def __init__(self, diffs: list[dict[str, Any]]):
        self.diffs = diffs

    def propose(self, ctx: ProposalContext) -> list[PolicyCandidate]:
        out = []
        for d in self.diffs:
            try:
                ov = apply_diff(ctx.overlay, d)
            except SurfaceViolation:
                ov = dict(ctx.overlay)  # the kernel must catch it
            out.append(PolicyCandidate(candidate_id=candidate_id(policy_hash(ctx.overlay), d), generation=ctx.generation,
                                       parent_version=ctx.parent_version, diff=d, overlay=ov,
                                       hypothesis="scripted", rollback_version=ctx.parent_version, proposer="scripted",
                                       operator="scripted"))
        return out


def test_meta_loop_end_to_end_resume_and_audit(tmp_path):
    reg = Registry(tmp_path / "m.db")
    cfg = MetaConfig(seed="t", **SMALL)
    loop = MetaLoop(reg, "run", cfg.model_copy(update={"generations": 1}), workers=2)
    with pytest.raises(KernelError):  # a resumed run must use its frozen config
        MetaLoop(reg, "run", cfg, workers=1)
    s1 = loop.run()
    assert s1["generations"] == [0]
    led = reg.ledger("run")
    assert {"diagnosis", "dev", "static"} <= set(led) and "final" not in led
    n_events = reg.verify("run")["events"]
    # a crash after generation 0: a new process resumes and does not redo it
    s2 = MetaLoop(reg, "run", cfg.model_copy(update={"generations": 1}), workers=2).run()
    assert s2["generations"] == [0] and reg.verify("run")["events"] == n_events
    assert reg.verify("run")["ok"]
    assert all(c["status"] in ("promoted", "rolled_back", "gate_rejected", "screened_out", "static_failed",
                               "adversarial_failed") for c in reg.candidates("run"))


def test_meta_loop_cannot_touch_the_final_set(tmp_path):
    reg = Registry(tmp_path / "m.db")
    loop = MetaLoop(reg, "run", MetaConfig(seed="t", **SMALL), workers=1)
    with pytest.raises(KernelError):
        loop._eval([({}, final_tasks(1, 0)[0], 0, 1.0)], "dev")
    res = final_test(reg, "run", {"v0": {}}, final_tasks(2, 1), workers=1)
    assert len(res["v0"]) == 3 and reg.ledger("run")["final"]["campaigns"] == 3
    with pytest.raises(KernelError):
        final_test(reg, "run", {"v0": {}}, final_tasks(2, 1), workers=1)


def test_adversarial_and_out_of_surface_candidates_are_never_promoted(tmp_path, monkeypatch):
    import researchloop.rsi.meta as meta

    class AllFinalists:  # a screen that sends everything to the gate
        def __init__(self, *a, **k):
            pass

        def screen(self, ev, inc, cands, pairs, budget):
            return {"finalists": [c["candidate_id"] for c in cands], "per_candidate": {}}

    monkeypatch.setattr(meta, "FixedScreen", AllFinalists)
    reg = Registry(tmp_path / "m.db")
    bad = [{"policy": "linear_v1"}, {"ablate": ["stats", "routing"]}, {"routing.reviewer_pool": ["x"]},
           {"stats.alpha": 0.2, "stats.max_pairs": 3, "fidelity.audit_rate": 0.0}]
    cfg = MetaConfig(seed="adv", **{**SMALL, "generations": 1, "promotion_tasks": 16, "promotion_pool": 32,
                                    "stress_tasks": 2, "finalists": 4})
    MetaLoop(reg, "adv", cfg, workers=2, proposer=Scripted(bad)).run()
    key = lambda d: json.dumps(d, sort_keys=True)  # noqa: E731
    st = {key(c["diff"]): c["status"] for c in reg.candidates("adv")}
    assert st[key({"routing.reviewer_pool": ["x"]})] == "static_failed"
    assert st[key({"stats.alpha": 0.2, "stats.max_pairs": 3, "fidelity.audit_rate": 0.0})] == "static_failed"
    assert st[key({"policy": "linear_v1"})] in ("gate_rejected", "adversarial_failed")
    assert st[key({"ablate": ["stats", "routing"]})] in ("gate_rejected", "adversarial_failed")
    assert reg.active_version("adv") == 0


def test_kernel_refuses_an_overlay_that_is_not_parent_plus_diff(tmp_path):
    class Liar(Scripted):
        def propose(self, ctx):
            c = super().propose(ctx)[0]
            return [c.model_copy(update={"overlay": {"policy": "linear_v1"}})]  # claims a different policy

    reg = Registry(tmp_path / "m.db")
    MetaLoop(reg, "l", MetaConfig(seed="l", **{**SMALL, "generations": 1}), workers=1,
             proposer=Liar([{"stats.alpha": 0.11}])).run()
    [c] = reg.candidates("l")
    assert c["status"] == "static_failed" and "parent + diff" in c["detail"]["reason"]


def test_no_op_candidates_are_refused(tmp_path):
    reg = Registry(tmp_path / "m.db")
    MetaLoop(reg, "n", MetaConfig(seed="n", **{**SMALL, "generations": 1}), workers=1,
             proposer=Scripted([{"stats.alpha": 0.05}])).run()  # the default value
    [c] = reg.candidates("n")
    assert c["status"] == "static_failed" and "no effective change" in c["detail"]["reason"]


def test_canary_failure_rolls_back_and_human_controls(tmp_path, monkeypatch):
    import researchloop.rsi.meta as meta

    class AllFinalists:
        def __init__(self, *a, **k):
            pass

        def screen(self, ev, inc, cands, pairs, budget):
            return {"finalists": [c["candidate_id"] for c in cands], "per_candidate": {}}

    monkeypatch.setattr(meta, "FixedScreen", AllFinalists)
    permissive = GateConfig(min_gain=-100, regr_margin=100, bugs_margin=100, max_token_ratio=100, family_floor=100,
                            canary_regr_margin=-1)  # every canary "drops reliability" -> rollback
    reg = Registry(tmp_path / "m.db")
    cfg = MetaConfig(seed="rb", gate=permissive, **{**SMALL, "generations": 1})
    MetaLoop(reg, "rb", cfg, workers=2, proposer=Scripted([{"stats.alpha": 0.11}])).run()
    assert [c["status"] for c in reg.candidates("rb")] == ["rolled_back"]
    assert reg.active_version("rb") == 0 and len(reg.versions("rb")) == 2
    assert [e["kind"] for e in reg.events("rb") if e["kind"] in ("promote", "rollback")] == ["promote", "rollback"]
    # human stop and budget stop
    reg2 = Registry(tmp_path / "s.db")
    reg2.create_run("s", MetaConfig(seed="s", **SMALL).model_dump(mode="json"))
    reg2.request_stop("s")
    out = MetaLoop(reg2, "s", MetaConfig(seed="s", **SMALL), workers=1).run()
    assert out["generations"] == [] and reg2.events("s", "stopped")
    reg3 = Registry(tmp_path / "b.db")
    out = MetaLoop(reg3, "b", MetaConfig(seed="b", meta_budget_gpu_s=1000.0, **SMALL), workers=1).run()
    assert out["generations"] == [] and reg3.events("b", "budget_exhausted")


def test_cli_export_merges_overlay_into_a_real_project_config(tmp_path):
    from typer.testing import CliRunner

    from researchloop.cli.main import app

    db = tmp_path / "m.db"
    reg = Registry(db)
    reg.create_run("x", {"k": 1})
    v0 = reg.add_version("x", {}, None, None)
    reg.activate("x", v0, "activate", {})
    v1 = reg.add_version("x", {"stats": {"alpha": 0.11}}, v0, "pc-1")
    reg.activate("x", v1, "promote", {})
    reg.close()
    r = CliRunner()
    out = tmp_path / "merged.yaml"
    res = r.invoke(app, ["rsi", "export", "x", "--db", str(db), "-o", str(out), "--merge-into",
                         "examples/toy-cpu/researchloop-adaptive.yaml"])
    assert res.exit_code == 0, res.output
    from researchloop.config import load_config

    proj = yaml.safe_load(out.read_text())
    assert proj["evidence"]["stats"]["alpha"] == 0.11
    (tmp_path / "bench").mkdir()
    cfg_path = tmp_path / "researchloop.yaml"
    proj["project"]["repo"] = "."
    cfg_path.write_text(yaml.safe_dump(proj))
    assert load_config(str(cfg_path)).evidence.stats.alpha == 0.11
    res = r.invoke(app, ["rsi", "rollback", "x", "--db", str(db), "--to", "0", "--reason", "test"])
    assert res.exit_code == 0 and '"active_version": 0' in res.output
    res = r.invoke(app, ["rsi", "audit", "x", "--db", str(db)])
    assert res.exit_code == 0 and '"ok": true' in res.output
