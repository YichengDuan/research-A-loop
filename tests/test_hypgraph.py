"""Phase 4 hypothesis graph: M4.0 rules, M4.1 discrimination, M4.2 interactions, M4.3 search, loop hooks."""

from __future__ import annotations

import json
import math
import random

import pytest

from researchloop.hypgraph import discriminate as D
from researchloop.hypgraph import interaction as X
from researchloop.hypgraph import search as S
from researchloop.hypgraph.graph import GraphRuleError, GraphStore, HypothesisGraph
from researchloop.hypgraph.schema import (
    Design,
    EvidenceKind,
    EvidenceRecord,
    NodeKind,
    Relation,
    Scope,
    Source,
    Status,
)
from researchloop.storage.sqlite import Store
from tests.conftest import Harness, base_config

SC = Scope(model_hash="abc", device_profile="GPU-1", workload_signature="w1")


def ev(kind=EvidenceKind.CONTROLLED, eids=("e1",), scope=SC, **design) -> EvidenceRecord:
    return EvidenceRecord(evidence_id=f"ev-{kind.value}-{'-'.join(eids)}-{scope.model_hash}", kind=kind,
                          experiment_ids=list(eids), scope=scope, design=Design(**design))


# ----------------------------------------------------------------------------- M4.0 contracts and rules
def test_llm_claims_stay_proposed_and_cannot_be_promoted_by_llm_or_model():
    g = HypothesisGraph()
    h = g.node(NodeKind.HYPOTHESIS, "offload dominates", source=Source.LLM)
    m = g.node(NodeKind.MECHANISM, "pcie")
    e = g.add_edge(h.node_id, Relation.EXPLAINS, m.node_id, source=Source.LLM)
    assert h.status == Status.PROPOSED and e.status == Status.PROPOSED and not e.causal
    # an LLM node that claims a status is reset
    h2 = g.add_node(h.model_copy(update={"node_id": "x", "status": Status.SUPPORTED, "confidence": 0.99}))
    assert h2.status == Status.PROPOSED and h2.confidence is None
    with pytest.raises(GraphRuleError, match="LLM"):
        g.set_status(h.node_id, Status.SUPPORTED, actor=Source.LLM, evidence=[ev()])
    with pytest.raises(GraphRuleError, match="prediction"):
        g.set_status(h.node_id, Status.SUPPORTED, actor=Source.MODEL, evidence=[ev()])


@pytest.mark.parametrize("bad,match", [
    (dict(kind=EvidenceKind.PREDICTION), "prediction evidence"),
    (dict(kind=EvidenceKind.OBSERVATIONAL), "observational"),
    (dict(eids=()), "without experiment ids"),
    (dict(isolated=False, confounders=["clock boost"]), "not isolated"),
])
def test_promotion_needs_promoting_isolated_measured_evidence(bad, match):
    g = HypothesisGraph()
    h = g.node(NodeKind.HYPOTHESIS, "h")
    with pytest.raises(GraphRuleError, match=match):
        g.set_status(h.node_id, Status.SUPPORTED, actor=Source.RUNTIME, evidence=[ev(**bad)])
    g.set_status(h.node_id, Status.INCONCLUSIVE, actor=Source.RUNTIME, evidence=[ev(**bad)], reason="weak")
    assert g.nodes[h.node_id].status == Status.INCONCLUSIVE


def test_scope_adoption_and_cross_scope_rule():
    g = HypothesisGraph()
    h = g.node(NodeKind.HYPOTHESIS, "fp16 helps")
    g.set_status(h.node_id, Status.SUPPORTED, actor=Source.RUNTIME, evidence=[ev()])
    assert g.nodes[h.node_id].scope == SC  # the claim holds where it was tested
    other = Scope(model_hash="abc", device_profile="GPU-2", workload_signature="w1")
    with pytest.raises(GraphRuleError, match="device_profile"):
        g.set_status(h.node_id, Status.REFUTED, actor=Source.RUNTIME, evidence=[ev(eids=("e9",), scope=other)])
    assert g.facts(SC) and not g.facts(other)  # never reported outside its scope
    with pytest.raises(GraphRuleError, match="different scopes"):
        h3 = g.node(NodeKind.HYPOTHESIS, "pooled")
        g.set_status(h3.node_id, Status.SUPPORTED, actor=Source.RUNTIME,
                     evidence=[ev(), ev(eids=("e2",), scope=other)])


def test_causal_only_from_local_controlled_design():
    g = HypothesisGraph()
    a, b = g.node(NodeKind.INTERVENTION, "A"), g.node(NodeKind.INTERVENTION, "B")
    e = g.add_edge(a.node_id, Relation.CONFLICTS_WITH, b.node_id)
    with pytest.raises(GraphRuleError, match="controlled design"):
        g.set_status(e.edge_id, Status.SUPPORTED, actor=Source.RUNTIME, evidence=[ev(EvidenceKind.PAIRED)],
                     causal=True)
    with pytest.raises(GraphRuleError, match="controlled design"):
        g.set_status(e.edge_id, Status.SUPPORTED, actor=Source.RUNTIME,
                     evidence=[ev(EvidenceKind.FACTORIAL, confounders=["thermal drift"], isolated=True)], causal=True)
    with pytest.raises(GraphRuleError, match="only together with a promotion"):
        g.set_status(e.edge_id, Status.INCONCLUSIVE, actor=Source.RUNTIME, evidence=[], causal=True)
    g.set_status(e.edge_id, Status.SUPPORTED, actor=Source.RUNTIME, evidence=[ev(EvidenceKind.FACTORIAL)], causal=True)
    assert g.edges[e.edge_id].causal
    t = g.trace(e.edge_id)
    assert t["evidence"][0]["experiment_ids"] == ["e1"] and t["audit"][0]["new"] == "supported"


def test_human_override_is_audited_and_persistence_roundtrip(tmp_path):
    g = HypothesisGraph()
    h = g.node(NodeKind.HYPOTHESIS, "h", source=Source.LLM)
    g.set_status(h.node_id, Status.REFUTED, actor=Source.HUMAN, reason="known from vendor docs")
    assert g.audit[-1].actor == Source.HUMAN and g.audit[-1].evidence_ids == []
    store = Store(tmp_path / "s.db")
    assert store.schema_version >= 4
    GraphStore(store, "run1").save(g)
    g.add_evidence(ev())
    g.set_status(h.node_id, Status.SUPPORTED, actor=Source.RUNTIME, evidence=[ev()])
    GraphStore(store, "run1").save(g)  # incremental save
    g2 = GraphStore(store, "run1").load()
    assert g2.to_json() == g.to_json()
    assert GraphStore(store, "run2").load().nodes == {}  # per run only (no cross-run memory)
    assert HypothesisGraph.from_json(json.loads(json.dumps(g.to_json()))).to_json() == g.to_json()


# ----------------------------------------------------------------------------- M4.1 discrimination
def P(m, s=3.0):
    return D.Pred(mean=m, sd=s)


def test_mutual_information_limits():
    prior = {"a": 0.5, "b": 0.5}
    assert D.mutual_information(prior, {"a": P(0), "b": P(0)}) == pytest.approx(0.0, abs=1e-6)
    assert D.mutual_information(prior, {"a": P(0, 1), "b": P(100, 1)}) == pytest.approx(1.0, abs=1e-3)
    mid = D.mutual_information(prior, {"a": P(0, 3), "b": P(4, 3)})
    assert 0.05 < mid < 0.6


def test_active_choice_cost_isolation_and_baselines():
    prior = {"pcie": 0.4, "launch": 0.3, "compute": 0.3}
    opts = [
        # generic speed-up predicted under every hypothesis: high predicted gain, no discrimination
        D.InterventionOption(option_id="generic", cost=0.5, predictions={h: P(30) for h in prior}),
        # discriminates, cheap
        D.InterventionOption(option_id="pin", cost=0.3, targets="pcie",
                             predictions={"pcie": P(35), "launch": P(1), "compute": P(1)}),
        # discriminates fully but expensive
        D.InterventionOption(option_id="timeline", cost=3.0,
                             predictions={"pcie": P(0, 2), "launch": P(30, 2), "compute": P(60, 2)}),
        # most informative, but confounded
        D.InterventionOption(option_id="mixed", cost=0.1, isolated=False,
                             predictions={"pcie": P(0, 1), "launch": P(50, 1), "compute": P(100, 1)}),
    ]
    best, sc = D.choose(prior, opts, strategy="active")
    assert best.option_id == "pin"
    assert next(s for s in sc if s.option_id == "mixed").feasible is False
    assert next(s for s in sc if s.option_id == "generic").info_gain_bits < 0.01
    assert D.choose(prior, opts, strategy="predicted_gain")[0].option_id in ("generic", "pin")
    assert D.choose(prior, opts, strategy="info_only")[0].option_id == "timeline"
    assert D.choose(prior, opts, strategy="active", budget_left=0.2)[0] is None or \
        D.choose(prior, opts, strategy="active", budget_left=0.2)[0].cost <= 0.2


def test_discriminator_identifies_true_cause_and_catch_all():
    prior = {"pcie": 1 / 3, "launch": 1 / 3, "compute": 1 / 3}
    opts = [D.InterventionOption(option_id="pin", cost=0.3, predictions={"pcie": P(35), "launch": P(1),
                                                                        "compute": P(1)}),
            D.InterventionOption(option_id="graphs", cost=0.3, predictions={"pcie": P(1), "launch": P(40),
                                                                           "compute": P(2)}),
            D.InterventionOption(option_id="fp16", cost=0.5, predictions={"pcie": P(2), "launch": P(2),
                                                                         "compute": P(45)})]
    truth = {"pin": 1.5, "graphs": 38.0, "fp16": 3.0}  # launch-bound
    d = D.Discriminator(prior, opts)
    while True:
        nxt, _ = d.next()
        if nxt is None:
            break
        d.observe(nxt.option_id, truth[nxt.option_id])
    c = d.conclusion(final=True)
    assert c.leader == "launch" and c.status["launch"] == "supported"
    assert c.status["pcie"] == "refuted" and len(d.done) <= 2
    # nothing fits: the catch-all leads and no proposed hypothesis is supported
    d2 = D.Discriminator(prior, opts, p_other=0.1, other_sd=40)
    for o in opts:
        d2.observe(o.option_id, -60.0)
    c2 = d2.conclusion(final=True)
    assert c2.leader == D.OTHER and "supported" not in c2.status.values()


# ----------------------------------------------------------------------------- M4.2 interactions
def cells(u, blocks=4, noise=0.004, seed=0, scope=None, fail=None):
    rng = random.Random(seed)
    out = []
    for b in range(blocks):
        for c in X.block_order(b):
            lat = math.exp(-(u[c] + rng.gauss(0, noise)))
            out.append(X.Cell(cell=c, block=b, value=lat, quality_ok=not (fail and c in fail),
                              experiment_id=f"x-{b}-{c}",
                              scope=scope or {"baseline_commit": "c0", "inputs": "seed0", "device": "G"}))
    return out


def test_factorial_verdicts_and_proposals():
    base = {"00": 0.0, "10": 0.30, "01": 0.10}
    red = X.estimate("fp16", "tf32", cells({**base, "11": 0.30}))  # redundant: B adds nothing on top of A
    assert red.verdict == "antagonism" and red.delta == pytest.approx(-0.10, abs=0.01)
    assert red.additive_prediction_pct > red.pct_vs_00["11"] + 5  # blind addition over-predicts
    p = X.propose_combination(red)
    assert p.action == "keep_best_single" and p.best_cell == "10"
    add = X.estimate("a", "b", cells({**base, "11": 0.40}))
    assert add.verdict == "additive"
    assert X.propose_combination(add).action == "merge_and_retest" and X.propose_combination(add).requires_retest
    syn = X.estimate("a", "b", cells({**base, "11": 0.55}))
    assert syn.verdict == "synergy"
    inv = X.estimate("a", "b", cells({**base, "11": 0.5}, fail={"11"}))
    assert inv.verdict == "invalid" and X.propose_combination(inv).action == "review_premises"


def test_factorial_refuses_cross_scope_and_balanced_order():
    cs = cells({"00": 0, "10": .1, "01": .1, "11": .2})
    cs[5] = cs[5].model_copy(update={"scope": {"baseline_commit": "c0", "inputs": "seed0", "device": "OTHER"}})
    with pytest.raises(X.ScopeMismatch, match="device"):
        X.estimate("a", "b", cs)
    for pos in range(4):
        assert sorted(X.block_order(b)[pos] for b in range(4)) == sorted(X.CELLS)


def test_precheck_conflicts():
    pre = X.precheck({"name": "int4", "formats": {"weights": "int4"}},
                     {"name": "sparse24", "formats": {"weights": "fp16-2:4"}})
    assert not pre.compatible and "format conflict" in pre.reasons[0]
    pre2 = X.precheck({"name": "prune", "changes_shape": True, "affects": ["gemm"]},
                      {"name": "fp16", "affects": ["gemm"]})
    assert pre2.compatible and len(pre2.cheap_checks) == 2
    assert not X.precheck({"params": {"dtype": "float16"}}, {"params": {"dtype": "bfloat16"}}).compatible


# ----------------------------------------------------------------------------- M4.3 search
def mk(cid, mech, keep=0.5, req=(), key=None):
    return S.SearchCandidate(cand_id=cid, key=key or cid, mechanism=mech, keep=keep, requires=list(req))


def test_search_dedup_conditions_amdahl_and_diversity():
    cfg = S.SearchConfig()
    b = S.Beliefs.from_prior({"pcie": 0.6, "compute": 0.3, "launch": 0.1})
    cands = [mk("a", "pcie", 0.4), mk("a2", "pcie", 0.4, key="a"), mk("b", "compute", 0.5, req=["fp16"]),
             mk("c", "compute", 0.5, req=["fp16"]), mk("d", "launch", 0.2)]
    first = S.select(cands, b, cfg, budget_left=10)
    assert first["cand_id"] == "a"
    gain_before = S.predicted_effect(cands[0], b, cfg)[0]
    b = S.observe_measure(b, cands[0], 24.0, accepted=True, cfg=cfg)
    rows = {(r["cand_id"], r["action"]): r for r in S.score_candidates(cands, b, cfg, 10)}
    assert rows[("a2", "measure")]["feasible"] is False  # rephrased duplicate
    assert S.predicted_effect(cands[1], b, cfg)[0] < gain_before  # bottleneck migrated (Amdahl)
    # a shared condition failure -> precheck, not a ban
    b = S.observe_measure(b, cands[2], None, accepted=False, cfg=cfg, failed_conditions=["fp16"])
    b = S.observe_measure(b, mk("z", "launch", req=["fp16"]), None, accepted=False, cfg=cfg,
                          failed_conditions=["fp16"])
    rows = {(r["cand_id"], r["action"]): r for r in S.score_candidates(cands, b, cfg, 10)}
    assert ("c", "precheck") in rows and rows[("c", "measure")]["feasible"] is False
    b = S.observe_precheck(b, "c", "fp16", True, cfg)
    rows = {(r["cand_id"], r["action"]): r for r in S.score_candidates(cands, b, cfg, 10)}
    assert rows[("c", "measure")]["feasible"] and rows[("c", "measure")]["p_conditions"] == 1.0
    # strawman ban prunes c even though its condition holds (false pruning)
    banb = S.apply_bans(cands, S.observe_measure(b, cands[2], None, False,
                                                 cfg.model_copy(update={"ban_on_shared_failure": True}), ["fp16"]))
    assert "c" in banb.banned
    # diversity: at most max_streak in a row on one non-dominant mechanism
    bb = S.Beliefs.uniform(["m1", "m2"])
    bb = bb.model_copy(update={"streak_mech": "m1", "streak": 2})
    rows = {r["cand_id"]: r for r in S.score_candidates([mk("p", "m1"), mk("q", "m2", keep=0.9)], bb, cfg, 10)
            if r["action"] == "measure"}
    assert rows["p"]["feasible"] is False and "diversity" in rows["p"]["reason"]


# ----------------------------------------------------------------------------- loop integration
def graph_cfg(tmp_path, repo, **hg):
    return base_config(tmp_path, repo, hypothesis_graph={"enabled": True, "mechanisms": ["tiling"], **hg})


def test_disabled_graph_writes_nothing(tmp_path, repo):
    h = Harness(base_config(tmp_path, repo))
    rid = h.new_run()
    h.loop().drive(rid)
    assert [i["decision"] for i in h.iterations(rid)] == ["ACCEPT", "ACCEPT", "REJECT"]
    for t in ("hg_nodes", "hg_edges", "hg_evidence", "hg_versions", "hg_audit"):
        assert h.store.one(f"SELECT COUNT(*) n FROM {t}")["n"] == 0
    task = h.store.one("SELECT request_json FROM agent_tasks WHERE kind='hypothesize' LIMIT 1")
    assert "hypothesis_graph" not in json.loads(task["request_json"])["context"]


def test_loop_records_traceable_evidence(tmp_path, repo):
    cfg = graph_cfg(tmp_path, repo)
    cfg.harnesses["mock"].options["mechanisms"] = ["tiling", "tiling", "tiling"]
    h = Harness(cfg)
    rid = h.new_run()
    h.loop().drive(rid)
    its = h.iterations(rid)
    assert [i["decision"] for i in its] == ["ACCEPT", "ACCEPT", "REJECT"]  # the graph never changes decisions
    g = GraphStore(h.store, rid).load()
    hyps = {n.attrs["hypothesis_id"]: n for n in g.of_kind(NodeKind.HYPOTHESIS) if "hypothesis_id" in n.attrs}
    st = [hyps[i["hypothesis_id"]].status for i in its]
    assert st == [Status.SUPPORTED, Status.SUPPORTED, Status.REFUTED]
    for i, n in zip(its, (hyps[i["hypothesis_id"]] for i in its)):
        t = g.trace(n.node_id)
        assert t["evidence"][0]["experiment_ids"] == [f"{i['iteration_id']}-r0"]
        assert t["scope"]["model_hash"] == i["parent_commit"]  # scope = the version it was measured on
    # LLM mechanism claims stay proposed
    assert all(e.status == Status.PROPOSED for e in g.edges.values() if e.rel == Relation.EXPLAINS)
    # Version DAG mirrors lineage
    v2 = g.versions[its[1]["candidate_commit"]]
    assert v2.parents == [its[0]["candidate_commit"]] and v2.status.value == "accepted"
    assert g.versions[its[2]["candidate_commit"]].status.value == "rejected"
    # the coordinator saw the graph from iteration 2 on
    ctxs = [json.loads(r["request_json"])["context"] for r in h.store.all(
        "SELECT request_json FROM agent_tasks WHERE run_id=? AND kind='hypothesize' ORDER BY created_at", rid)]
    assert all("hypothesis_graph" in c for c in ctxs)
    assert ctxs[2]["hypothesis_graph"]["tried_interventions"]
    assert ctxs[2]["hypothesis_graph"]["mechanisms"]["tiling"]["supported"] == 2


def test_skip_duplicates_avoids_remeasuring(tmp_path, repo):
    cfg = graph_cfg(tmp_path, repo, skip_duplicates=True)
    cfg.harnesses["mock"].options["candidates"] = [{"block": 128}, {"block": 128}, {"block": 64}]
    cfg.budget.max_iterations = 3
    h = Harness(cfg)
    rid = h.new_run()
    h.loop().drive(rid)
    its = h.iterations(rid)
    assert its[0]["decision"] == "ACCEPT"
    # same intervention, but measured on a different version (it1 was accepted): new scope -> measured again
    assert its[1]["decision"] == "REJECT" and h.executor.result(f"{its[1]['iteration_id']}-r0") is not None
    cfg2 = graph_cfg(tmp_path / "b", repo, skip_duplicates=True)
    cfg2.harnesses["mock"].options["candidates"] = [{"block": 256}, {"block": 256}]
    cfg2.budget.max_iterations = 2
    h2 = Harness(cfg2)
    rid2 = h2.new_run()
    h2.loop().drive(rid2)
    its2 = h2.iterations(rid2)
    assert [i["decision"] for i in its2] == ["REJECT", "REJECT"]
    # block=256 failed a constraint on the baseline; the duplicate in the same scope is not re-measured
    assert h2.executor.result(f"{its2[1]['iteration_id']}-r0") is None
    d = h2.store.one("SELECT override_reason FROM decisions WHERE iteration_id=?", its2[1]["iteration_id"])
    assert "hypothesis graph" in d["override_reason"]
    g = GraphStore(h2.store, rid2).load()
    con = [e for e in g.edges.values() if e.rel == Relation.CONFLICTS_WITH and e.status == Status.SUPPORTED]
    assert {g.nodes[e.dst].label for e in con} == {"max_abs_error", "correctness_passed"}


# ----------------------------------------------------------------------------- runtime designs (runner)
def _cell_fn(spec):
    """Toy latency: A halves 'gemm' time, B removes 0.2 s of a separate stage; A and B redundant if 'red'."""
    from pathlib import Path

    from researchloop.experiments.schema import ExperimentResult, ExperimentStatus

    f = Path(spec.worktree) / "rl_candidate.json"
    p = json.loads(f.read_text()) if f.exists() else {}
    t = 1.0 * (0.5 if p.get("a") else 1.0) + (0.0 if p.get("b") else 0.2)
    if p.get("c"):  # c does the same thing as a
        t = 1.0 * 0.5 + (0.0 if p.get("b") else 0.2)
    k = sum(map(ord, spec.experiment_id)) % 7
    t *= 1 + (k - 3) * 0.001
    return ExperimentResult(experiment_id=spec.experiment_id, status=ExperimentStatus.SUCCEEDED, exit_code=0,
                            start_time=0, end_time=0, elapsed_time=0.01,
                            metrics={"seconds_per_step": t, "max_abs_error": 0.0, "correctness_passed": True})


def test_runner_factorial_records_versions_and_causal_claim(tmp_path, repo):
    from researchloop.hypgraph.runner import BenchRunner, record_factorial, run_factorial

    cfg = base_config(tmp_path, repo, benchmark={"command": ["python3", "-c", "pass"], "timeout_s": 30,
                                                 "tunable_params": {"a": {"type": "bool"}, "b": {"type": "bool"},
                                                                    "c": {"type": "bool"}}})
    h = Harness(cfg, fn=_cell_fn)
    r = BenchRunner(cfg, h.store, h.executor, "study")
    A, B, C = ({"name": "a", "params": {"a": True}}, {"name": "b", "params": {"b": True}},
               {"name": "c", "params": {"c": True}})
    ab = run_factorial(r, A, B, blocks=3, tag="ab")
    e = ab["estimate"]
    assert abs(e["delta_raw_pct"]) < 1.0 and e["verdict"] == "synergy"  # additive in time, super-additive in log
    assert ab["proposal"]["action"] == "merge_and_retest"
    ac = run_factorial(r, A, C, blocks=3, tag="ac")
    assert ac["estimate"]["verdict"] == "antagonism" and ac["proposal"]["action"] == "keep_best_single"
    # cells are distinct commits on the same base; idempotent ids: a re-run reuses the experiments
    commits = {x["cell"]: x["commit"] for x in ab["cells"]}
    assert len(set(commits.values())) == 4 and commits["00"] == r.base
    n = h.store.one("SELECT COUNT(*) n FROM experiments")["n"]
    run_factorial(r, A, B, blocks=3, tag="ab")
    assert h.store.one("SELECT COUNT(*) n FROM experiments")["n"] == n
    info = record_factorial(h.store, "study", r, A, C, ac)
    g = GraphStore(h.store, "study").load()
    con = [x for x in g.edges.values() if x.rel == Relation.CONFLICTS_WITH]
    assert con[0].status == Status.SUPPORTED and con[0].causal
    assert g.versions[commits["00"]].status.value == "baseline"
    merged = [v for v in g.versions.values() if v.status.value == "merged"]
    assert merged and merged[0].requires_retest
    assert info["facts"] and all(f["evidence"][0]["experiment_ids"] for f in info["facts"])


# ----------------------------------------------------------------------------- Phase 3 model in the graph
def test_graph_uses_phase3_model_for_priors_and_predictions(tmp_path, repo):
    from pathlib import Path

    from researchloop.experiments.schema import ExperimentResult, ExperimentStatus

    model = Path(__file__).resolve().parent.parent / "examples/torch-gpu/hw-model.json"
    times = {"float32": 0.060, "float32+tf32": 0.030, "float16": 0.016, "bfloat16": 0.016}

    def fn(spec):
        f = Path(spec.worktree or "") / "rl_candidate.json"
        p = json.loads(f.read_text()) if f.exists() else {}
        dt = p.get("dtype", "float32")
        key = "float32+tf32" if dt == "float32" and p.get("tf32") else dt
        return ExperimentResult(experiment_id=spec.experiment_id, status=ExperimentStatus.SUCCEEDED, exit_code=0,
                                start_time=0, end_time=0, elapsed_time=0.01,
                                metrics={"seconds_per_step": times[key], "max_abs_error": 0.0,
                                         "correctness_passed": True})

    cfg = base_config(
        tmp_path, repo,
        harnesses={"mock": {"type": "mock", "options": {"candidates": [{"dtype": "float32", "tf32": True},
                                                                       {"dtype": "float16"}, {"dtype": "float16"}],
                                                        "mechanisms": ["compute"]}}},
        benchmark={"command": ["python3", "-c", "pass"], "timeout_s": 30,
                   "params": {"m": 4096, "k": 4096, "n": 4096},
                   "tunable_params": {"dtype": {"type": "str", "choices": ["float32", "float16", "bfloat16"]},
                                      "tf32": {"type": "bool"}}},
        evidence={"hardware_model": {"enabled": False, "model_path": str(model),
                                     "workload": {"kind": "linear_cast", "m": "{m}", "k": "{k}", "n": "{n}",
                                                  "dtype": "{dtype}", "tf32": "{tf32}"},
                                     "defaults": {"dtype": "float32", "tf32": False}}},
        hypothesis_graph={"enabled": True, "mechanisms": ["pcie", "launch", "memory", "compute"],
                          "skip_duplicates": True})
    h = Harness(cfg, fn=fn)
    rid = h.new_run()
    h.loop().drive(rid)
    its = h.iterations(rid)
    assert [i["decision"] for i in its] == ["ACCEPT", "ACCEPT", "REJECT"]
    g = GraphStore(h.store, rid).load()
    hyps = {n.attrs["hypothesis_id"]: n for n in g.of_kind(NodeKind.HYPOTHESIS) if "hypothesis_id" in n.attrs}
    h1 = hyps[its[0]["hypothesis_id"]]
    p1 = h1.attrs["hw_prediction"]
    assert p1["changes"] == {"tf32": True} and p1["mean"] > 20 and p1["low"] is not None
    assert "hw_check" in h1.attrs and h1.attrs["hw_check"]["measured_pct"] == pytest.approx(50.0)
    # the prediction is model evidence: kept, never promoting
    ev = g.evidence[h1.attrs["hw_prediction_evidence"]]
    assert ev.kind == EvidenceKind.PREDICTION and ev.source == Source.MODEL
    assert ev.evidence_id not in [e for a in g.audit for e in a.evidence_ids]
    # the third hypothesis repeats fp16 on the version where fp16 was accepted: new scope, measured again
    assert h.executor.result(f"{its[2]['iteration_id']}-r0") is not None
    ctxs = [json.loads(r["request_json"])["context"] for r in h.store.all(
        "SELECT request_json FROM agent_tasks WHERE run_id=? AND kind='hypothesize' ORDER BY created_at", rid)]
    hw0 = ctxs[0]["hypothesis_graph"]["hardware_model"]
    pri = hw0["mechanism_prior_of_current_best"]
    assert max(pri["shares"], key=pri["shares"].get) == "compute"  # a 4096^3 fp32 matmul is compute-bound
    assert ctxs[2]["hypothesis_graph"]["hardware_model"]["prediction_checks"]
    # ablation switches it off
    cfg2 = cfg.model_copy(deep=True)
    cfg2.hypothesis_graph.ablate = ["hardware_prior"]
    cfg2.project.state_dir = str(tmp_path / "state2")
    h2 = Harness(cfg2, fn=fn)
    r2 = h2.new_run()
    h2.loop().drive(r2)
    c2 = json.loads(h2.store.one("SELECT request_json FROM agent_tasks WHERE kind='hypothesize' LIMIT 1")
                    ["request_json"])["context"]
    assert "hardware_model" not in c2["hypothesis_graph"]


def test_human_rejection_becomes_a_human_constraint():
    """Found in the real run: a human REJECT of a measured-positive candidate (output-dtype contract) was
    invisible in the graph; it now appears as a human-sourced constraint and in the coordinator context."""
    from researchloop.hypgraph.config import HypothesisGraphConfig
    from researchloop.hypgraph.policy import HypothesisGraphPolicy

    pol = HypothesisGraphPolicy(HypothesisGraphConfig(enabled=True, skip_duplicates=True))
    ids = pol.record_hypothesis(hypothesis_id="h-drop-cast", iteration_id="it3", claim="drop .float()",
                                params={}, scope=SC)
    pol.update_evidence(hypothesis_node=ids["hypothesis"], intervention_node=ids["intervention"], iteration_id="it3",
                        experiment_ids=["it3-r0", "it3-ref"], scope=SC,
                        evaluation={"valid": True, "all_constraints_passed": True, "constraints": []},
                        evidence={"paired": {"mean": 7.0, "verdict": "accept", "ci_low": 4.9, "ci_high": 9.1},
                                  "attempt": 0}, min_effect_pct=3.0)
    pol.record_human_rejection(ids["intervention"], "keep the float32 output contract", SC, "it3")
    g = pol.g
    assert g.nodes[ids["hypothesis"]].status == Status.SUPPORTED  # the measurement stands
    con = [e for e in g.edges.values() if e.rel == Relation.CONFLICTS_WITH]
    assert con[0].status == Status.SUPPORTED and con[0].source == Source.HUMAN and not con[0].causal
    assert g.audit[-1].actor == Source.HUMAN
    ctx = pol.propose(SC)
    assert ctx["tried_interventions"][0]["human_rejected"] == "keep the float32 output contract"
    assert any("human:" in c["constraint"] for c in ctx["constraint_conflicts"])
    dup = pol.duplicate_of({}, "drop .float()", SC)
    assert dup is not None and "rejected by a human" in dup["status"]


def test_same_params_different_change_is_not_a_duplicate():
    """Found in the real run: the coordinator restated the current tunables ({dtype: float16, tf32: true}) for a
    different code change, which was wrongly skipped as a duplicate."""
    from researchloop.hypgraph.config import HypothesisGraphConfig
    from researchloop.hypgraph.policy import HypothesisGraphPolicy

    pol = HypothesisGraphPolicy(HypothesisGraphConfig(enabled=True, skip_duplicates=True))
    p = {"dtype": "float16", "tf32": True}
    ids = pol.record_hypothesis(hypothesis_id="h3", iteration_id="it3", claim="Remove the trailing .float() cast",
                                params=p, scope=SC)
    pol.update_evidence(hypothesis_node=ids["hypothesis"], intervention_node=ids["intervention"], iteration_id="it3",
                        experiment_ids=["e"], scope=SC, evaluation={"valid": True, "all_constraints_passed": True},
                        evidence={"paired": {"mean": 7.0, "verdict": "accept"}, "attempt": 0}, min_effect_pct=3.0)
    assert pol.duplicate_of(p, "Enable FP16 accumulation, keep the float32 output", SC) is None
    assert pol.duplicate_of(p, "remove the trailing   .float() CAST", SC) is not None  # exact restatement
    assert pol.g.nodes[ids["hypothesis"]].attrs["intervention"] == ids["intervention"]
