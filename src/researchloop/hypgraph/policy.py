"""`HypothesisGraphPolicy`: the Phase 4 contract over one run's hypothesis graph.

    propose(scope)                 -> guidance for the coordinator (facts in scope, tried
                                      interventions, open competitors, mechanism beliefs,
                                      combination proposals, recommended next action)
    select_intervention(spec)      -> M4.1 choice among interventions that discriminate competitors
    update_evidence(...)           -> structured results -> evidence records -> status changes
    propose_combinations()         -> M4.2 proposals from measured factorials
    prune(candidates, scope)       -> candidates to skip, each with its reason and scope boundary
    explain_decision(target)       -> the evidence trail behind a claim or a choice

It consumes Phase 2 evidence outcomes and (optionally) Phase 3 hardware predictions, never
measures anything itself, and never promotes a claim from LLM text or a model prediction. With
`hypothesis_graph.enabled: false` it is not constructed at all.
"""

from __future__ import annotations

from typing import Any

from researchloop.hypgraph.config import HypothesisGraphConfig
from researchloop.hypgraph.discriminate import Discriminator, InterventionOption, Pred
from researchloop.hypgraph.graph import GraphRuleError, HypothesisGraph
from researchloop.hypgraph.interaction import CombinationProposal, InteractionEstimate, Precheck, propose_combination
from researchloop.hypgraph.schema import (
    Design,
    EvidenceKind,
    EvidenceRecord,
    NodeKind,
    Relation,
    Scope,
    Source,
    Status,
    VersionNode,
    VersionStatus,
    intervention_key,
    stable_id,
)


class HypothesisGraphPolicy:
    name = "hypothesis_graph_v1"

    def __init__(self, cfg: HypothesisGraphConfig, graph: HypothesisGraph | None = None):
        self.cfg = cfg
        self.g = graph or HypothesisGraph()

    # ================================================================== recording (loop -> graph)
    def record_hypothesis(self, *, hypothesis_id: str, iteration_id: str, claim: str, params: dict[str, Any],
                          scope: Scope, mechanism: str | None = None, competing: list[str] | None = None,
                          parent_commit: str | None = None) -> dict[str, str]:
        """A coordinator hypothesis enters as `proposed` (source llm). The intervention node is keyed by
        its declared parameters so a rephrased duplicate maps to the same intervention."""
        g = self.g
        hn = g.node(NodeKind.HYPOTHESIS, claim, source=Source.LLM, node_id=f"hyp-{hypothesis_id}",
                    hypothesis_id=hypothesis_id, iteration_id=iteration_id)
        key = intervention_key(params, claim)
        inode = g.node(NodeKind.INTERVENTION, _short(params) or claim[:80], node_id=stable_id("int", key),
                       key=key, params=params)
        g.add_edge(inode.node_id, Relation.TESTS, hn.node_id, attrs={"iteration_id": iteration_id})
        hn = g.add_node(hn.model_copy(update={"attrs": {**g.nodes[hn.node_id].attrs,
                                                        "intervention": inode.node_id}}))
        out = {"hypothesis": hn.node_id, "intervention": inode.node_id}
        if mechanism and self.cfg.on("mechanism"):
            mn = g.node(NodeKind.MECHANISM, mechanism, node_id=stable_id("mec", mechanism.lower()))
            g.add_edge(hn.node_id, Relation.EXPLAINS, mn.node_id, source=Source.LLM, scope=scope)
            g.add_edge(inode.node_id, Relation.TARGETS, mn.node_id, source=Source.LLM, scope=scope)
            out["mechanism"] = mn.node_id
        for other in competing or []:
            on = g.node(NodeKind.HYPOTHESIS, other, source=Source.LLM)
            g.add_edge(hn.node_id, Relation.COMPETES_WITH, on.node_id, source=Source.LLM, scope=scope)
        return out

    def record_prediction(self, hypothesis_node: str, pred: dict[str, Any] | None, scope: Scope,
                          iteration_id: str) -> None:
        """A model prediction is attached as `prediction` evidence (source model). The graph rules never
        let it promote anything; it is kept to be checked against the measurement."""
        if not pred:
            return
        g = self.g
        rec = g.add_evidence(EvidenceRecord(evidence_id=stable_id("ev-hw", iteration_id, hypothesis_node),
                                            kind=EvidenceKind.PREDICTION, source=Source.MODEL, scope=scope,
                                            result=pred))
        n = g.nodes[hypothesis_node]
        g.add_node(n.model_copy(update={"attrs": {**n.attrs, "hw_prediction": pred,
                                                  "hw_prediction_evidence": rec.evidence_id}}))

    def record_human_rejection(self, intervention_node: str, note: str, scope: Scope, iteration_id: str) -> None:
        """A human REJECT whatever the measurement said: a human-sourced constraint the intervention conflicts
        with, in this scope. Audited as a human override; it carries no fabricated evidence."""
        g = self.g
        if intervention_node not in g.nodes:
            return
        cn = g.node(NodeKind.CONSTRAINT, f"human: {note}"[:200], node_id=stable_id("con", "human", note),
                    source=Source.HUMAN, iteration_id=iteration_id)
        e = g.add_edge(intervention_node, Relation.CONFLICTS_WITH, cn.node_id, scope=scope, source=Source.HUMAN)
        g.set_status(e.edge_id, Status.SUPPORTED, actor=Source.HUMAN, reason=f"human decision ({iteration_id}): {note}")
        n = g.nodes[intervention_node]
        g.add_node(n.model_copy(update={"attrs": {**n.attrs, "human_rejected": note}}))

    def record_version(self, commit: str, parent: str | None, iteration_id: str | None, params: dict[str, Any],
                       status: VersionStatus, interventions: list[str], measured: dict[str, Any] | None = None,
                       requires_retest: bool = False) -> None:
        self.g.add_version(VersionNode(commit=commit, parents=[parent] if parent else [], iteration_id=iteration_id,
                                       interventions=interventions, params=params, status=status,
                                       measured=measured or {}, requires_retest=requires_retest))

    def update_evidence(self, *, hypothesis_node: str, intervention_node: str, iteration_id: str,
                        experiment_ids: list[str], scope: Scope, evaluation: dict[str, Any] | None,
                        evidence: dict[str, Any] | None, min_effect_pct: float) -> dict[str, Any]:
        """Turn one iteration's structured measurements into evidence and (maybe) a status change of the
        hypothesis "this intervention improves the objective by >= min_effect in this scope".

        - paired test (Phase 2): accept -> supported; futile (CI below the minimum) -> refuted;
        - single run (Phase 1): improved & significant -> supported; valid, constraints passed and
          the improvement below the noise band (not significant, <= 0) -> refuted;
        - a failed frozen constraint -> `conflicts_with` the constraint (supported, not causal);
        - pruned before full fidelity, or anything else -> inconclusive.
        Mechanism-level claims are never promoted from one candidate's result."""
        g = self.g
        ev = evaluation or {}
        out = evidence or {}
        paired = (out.get("paired") or {}) if out else {}
        kind = EvidenceKind.PAIRED if paired.get("mean") is not None else EvidenceKind.SINGLE
        if out.get("terminal") == "prune" or not experiment_ids:
            kind = EvidenceKind.OBSERVATIONAL
        rec = EvidenceRecord(
            evidence_id=stable_id("ev", iteration_id, out.get("attempt"), sorted(experiment_ids)), kind=kind,
            experiment_ids=sorted(experiment_ids), scope=scope,
            design=Design(interventions=[intervention_node], metrics=[ev.get("objective") or "objective"],
                          isolated=True, notes="candidate vs current best (frozen benchmark)"),
            result={"improvement_pct": paired.get("mean", ev.get("improvement_vs_best_pct")),
                    "ci": [paired.get("ci_low"), paired.get("ci_high")] if paired else None,
                    "verdict": paired.get("verdict"), "significant": ev.get("significant"),
                    "constraints_passed": ev.get("all_constraints_passed"), "valid": ev.get("valid"),
                    "acceptable": ev.get("acceptable")})
        g.add_evidence(rec)
        exp = g.node(NodeKind.EXPERIMENT, f"{iteration_id}", node_id=stable_id("exp", iteration_id,
                                                                                 out.get("attempt")),
                     experiment_ids=sorted(experiment_ids))
        g.add_edge(exp.node_id, Relation.TESTS, hypothesis_node)
        obs = g.node(NodeKind.OBSERVATION, f"{iteration_id}: {rec.result.get('improvement_pct')}",
                     node_id=stable_id("obs", rec.evidence_id), **rec.result)
        g.add_edge(exp.node_id, Relation.PRODUCED, obs.node_id)
        status, reason = Status.INCONCLUSIVE, "no decisive measurement"
        failed = [c.get("metric") for c in ev.get("constraints") or [] if not c.get("passed")]
        if kind == EvidenceKind.PAIRED and not failed:
            v = paired.get("verdict")
            if v == "accept" and ev.get("all_constraints_passed", True):
                status, reason = Status.SUPPORTED, f"paired test accepted ({paired['mean']:+.2f}%)"
            elif v == "futile":
                status, reason = Status.REFUTED, (f"paired CI upper {paired.get('ci_high'):+.2f}% below the "
                                                  f"minimum {min_effect_pct}%")
        if failed and ev.get("valid") and kind != EvidenceKind.OBSERVATIONAL:
            status, reason = Status.REFUTED, f"frozen constraint(s) failed: {', '.join(map(str, failed))}"
        elif kind == EvidenceKind.SINGLE and ev.get("valid"):
            imp = ev.get("improvement_vs_best_pct")
            if ev.get("improved") and ev.get("significant"):
                status, reason = Status.SUPPORTED, f"single run {imp:+.2f}% beyond the noise band"
            elif ev.get("all_constraints_passed") and imp is not None and imp <= 0 and not ev.get("needs_repeat"):
                status, reason = Status.REFUTED, f"single run {imp:+.2f}% (no improvement)"
        result: dict[str, Any] = {"evidence_id": rec.evidence_id, "status": status.value, "reason": reason}
        try:
            g.set_status(hypothesis_node, status, actor=Source.RUNTIME, evidence=[rec], reason=reason)
        except GraphRuleError as e:
            g.set_status(hypothesis_node, Status.INCONCLUSIVE, actor=Source.RUNTIME, evidence=[rec],
                         reason=f"{reason}; not promoted: {e}")
            result.update(status=Status.INCONCLUSIVE.value, blocked=str(e))
        for m in failed:
            cn = g.node(NodeKind.CONSTRAINT, str(m), node_id=stable_id("con", m))
            e = g.add_edge(intervention_node, Relation.CONFLICTS_WITH, cn.node_id, scope=scope)
            if rec.can_promote()[0]:
                g.set_status(e.edge_id, Status.SUPPORTED, actor=Source.RUNTIME, evidence=[rec],
                             reason=f"frozen constraint '{m}' failed on a full-fidelity measurement")
        return result

    def record_factorial(self, a: dict[str, Any], b: dict[str, Any], est: InteractionEstimate, scope: Scope,
                         pre: Precheck | None = None) -> CombinationProposal:
        """A 2x2 factorial is a local controlled design: its verdict may be a causal claim, in its scope."""
        g = self.g
        na = g.node(NodeKind.INTERVENTION, a["name"], node_id=stable_id("int", intervention_key(a.get("params"),
                                                                                                a["name"])),
                    key=intervention_key(a.get("params"), a["name"]), params=a.get("params") or {})
        nb = g.node(NodeKind.INTERVENTION, b["name"], node_id=stable_id("int", intervention_key(b.get("params"),
                                                                                                b["name"])),
                    key=intervention_key(b.get("params"), b["name"]), params=b.get("params") or {})
        rec = g.add_evidence(EvidenceRecord(
            evidence_id=stable_id("ev-fx", na.node_id, nb.node_id, scope.key(), sorted(est.experiment_ids)),
            kind=EvidenceKind.FACTORIAL, experiment_ids=sorted(est.experiment_ids), scope=scope,
            design=Design(interventions=[na.node_id, nb.node_id], metrics=["utility=-ln(latency)"],
                          isolated=True, blocks=est.blocks, notes="2x2 factorial, balanced cell order per block"),
            result=est.model_dump()))
        syn = g.add_edge(na.node_id, Relation.SYNERGIZES_WITH, nb.node_id, scope=scope)
        con = g.add_edge(na.node_id, Relation.CONFLICTS_WITH, nb.node_id, scope=scope)
        why = (f"delta {est.delta:+.4f} CI [{est.ci_low:+.4f}, {est.ci_high:+.4f}]" if est.ci_low is not None
               else est.note)
        if est.verdict == "synergy":
            g.set_status(syn.edge_id, Status.SUPPORTED, actor=Source.RUNTIME, evidence=[rec], reason=why, causal=True)
            g.set_status(con.edge_id, Status.REFUTED, actor=Source.RUNTIME, evidence=[rec], reason=why, causal=True)
        elif est.verdict == "antagonism":
            g.set_status(con.edge_id, Status.SUPPORTED, actor=Source.RUNTIME, evidence=[rec], reason=why, causal=True)
            g.set_status(syn.edge_id, Status.REFUTED, actor=Source.RUNTIME, evidence=[rec], reason=why, causal=True)
        elif est.verdict == "additive":
            for e in (syn, con):
                g.set_status(e.edge_id, Status.REFUTED, actor=Source.RUNTIME, evidence=[rec],
                             reason=f"additive within +-{est.equivalence}: {why}", causal=True)
        else:
            for e in (syn, con):
                g.set_status(e.edge_id, Status.INCONCLUSIVE, actor=Source.RUNTIME, evidence=[rec],
                             reason=f"{est.verdict}: {why}")
        prop = propose_combination(est, pre)
        syn_attrs = {"combination": prop.model_dump(), "verdict": est.verdict}
        g.edges[syn.edge_id] = g.edges[syn.edge_id].model_copy(update={"attrs": {**g.edges[syn.edge_id].attrs,
                                                                                 **syn_attrs}})
        g._dirty.add(("edge", syn.edge_id))
        return prop

    def record_discrimination(self, disc: Discriminator, hyp_labels: dict[str, str], scope: Scope,
                              experiment_ids: dict[str, list[str]], final: bool = True) -> dict[str, Any]:
        """Each measured intervention is a controlled single-factor experiment; the conclusion's statuses
        are applied with that evidence (supported needs >= support_at and an isolated observation)."""
        g = self.g
        recs = []
        for step in disc.history:
            o = disc.option(step["option"])
            recs.append(g.add_evidence(EvidenceRecord(
                evidence_id=stable_id("ev-dx", o.option_id, scope.key(), experiment_ids.get(o.option_id, [])),
                kind=EvidenceKind.CONTROLLED if (o.isolated and not o.confounders) else EvidenceKind.OBSERVATIONAL,
                experiment_ids=experiment_ids.get(o.option_id, []), scope=scope,
                design=Design(interventions=[o.option_id], metrics=["effect_pct"], isolated=o.isolated,
                              confounders=o.confounders, notes="predictions declared before measuring: "
                              + ", ".join(f"{h}={p.mean:+.1f}+-{p.sd:.1f}" for h, p in o.predictions.items())),
                result={"y": step["y"], "posterior": step["posterior"]})))
        concl = disc.conclusion(final=final)
        applied = {}
        for h, st in concl.status.items():
            if h not in hyp_labels:
                continue
            node = g.node(NodeKind.HYPOTHESIS, hyp_labels[h], node_id=stable_id("hyp", "disc", hyp_labels[h]),
                          tag=h)
            g.set_confidence(node.node_id, concl.posterior[h])
            target = Status(st) if st != "proposed" else Status.PROPOSED
            if target == Status.PROPOSED:
                applied[h] = "proposed"
                continue
            try:
                g.set_status(node.node_id, target, actor=Source.RUNTIME, evidence=recs, reason=concl.reason,
                             confidence=concl.posterior[h])
                applied[h] = target.value
            except GraphRuleError as e:
                g.set_status(node.node_id, Status.INCONCLUSIVE, actor=Source.RUNTIME, evidence=recs,
                             reason=f"not promoted: {e}", confidence=concl.posterior[h])
                applied[h] = "inconclusive"
        return {"conclusion": concl.model_dump(), "applied": applied}

    # ================================================================== decisions (graph -> loop)
    def select_intervention(self, hypotheses: dict[str, float], options: list[dict[str, Any]],
                            done: dict[str, float] | None = None, budget_left: float | None = None) -> dict[str, Any]:
        """M4.1: next intervention for competing hypotheses. `options` items: {option_id, cost,
        predictions: {h: {mean, sd}}, isolated?, confounders?}. `done`: option_id -> observed value."""
        dc = self.cfg.discrimination
        opts = [InterventionOption(option_id=o["option_id"], label=o.get("label", ""), cost=float(o.get("cost", 1.0)),
                                   predictions={h: Pred(**p) for h, p in o["predictions"].items()},
                                   isolated=o.get("isolated", True), confounders=o.get("confounders", []))
                for o in options]
        d = Discriminator(hypotheses, opts, p_other=dc.p_other, other_sd=dc.other_sd, eps=dc.eps,
                          support_at=dc.support_at, refute_at=dc.refute_at, utility_weight=dc.utility_weight)
        for oid, y in (done or {}).items():
            d.observe(oid, y)
        strategy = "active" if self.cfg.on("info_gain") else "predicted_gain"
        nxt, scored = d.next(strategy=strategy, budget_left=budget_left)  # type: ignore[arg-type]
        return {"next": nxt.option_id if nxt else None, "scored": [s.model_dump() for s in scored],
                "posterior": d.posterior, "conclusion": d.conclusion().model_dump(), "strategy": strategy}

    def propose_combinations(self) -> list[dict[str, Any]]:
        out = []
        for e in self.g.edges.values():
            comb = e.attrs.get("combination")
            if e.rel == Relation.SYNERGIZES_WITH and comb:
                out.append({**comb, "scope": e.scope.model_dump(), "evidence_ids": e.evidence_ids})
        return out

    def duplicate_of(self, params: dict[str, Any], claim: str, scope: Scope) -> dict[str, Any] | None:
        """An earlier measurement of the same intervention in a covering scope (for skip_duplicates)."""
        key = intervention_key(params, claim)
        inode = self.g.nodes.get(stable_id("int", key))
        if inode is None:
            return None
        for e in self.g.out(inode.node_id, Relation.TESTS):
            h = self.g.nodes.get(e.dst)
            if h is None or h.kind != NodeKind.HYPOTHESIS:
                continue
            if h.status in (Status.SUPPORTED, Status.REFUTED) and h.scope.covers(scope):
                st = h.status.value
                if inode.attrs.get("human_rejected"):
                    st = f"{st} by measurement but rejected by a human ({inode.attrs['human_rejected']})"
                return {"hypothesis": h.node_id, "hypothesis_id": h.attrs.get("hypothesis_id"),
                        "status": st, "iteration_id": h.attrs.get("iteration_id"),
                        "evidence_ids": h.evidence_ids, "scope": h.scope.model_dump()}
        return None

    def prune(self, candidates: list[dict[str, Any]], scope: Scope) -> list[dict[str, Any]]:
        """Candidates ({params, claim}) to skip because the same intervention already has a decisive result in
        this scope. Each skip states its boundary: outside this scope the candidate may be tried again."""
        out = []
        for c in candidates:
            dup = self.duplicate_of(c.get("params") or {}, c.get("claim", ""), scope)
            if dup is not None:
                out.append({"candidate": c, "reason": f"already {dup['status']} in this scope "
                                                      f"({dup['iteration_id']})", "boundary": dup["scope"],
                            "evidence_ids": dup["evidence_ids"]})
        return out

    def propose(self, scope: Scope) -> dict[str, Any]:
        """Guidance for the coordinator's next hypothesis (context JSON). Claims are labelled with their
        status; only supported/refuted ones are findings."""
        g, lim = self.g, self.cfg.context_limit
        facts = [f for f in g.facts() if f.get("type") == "node" and f.get("kind") == "hypothesis"]
        tried = []
        for n in g.of_kind(NodeKind.INTERVENTION):
            hs = [g.nodes[e.dst] for e in g.out(n.node_id, Relation.TESTS) if e.dst in g.nodes]
            if not hs:
                continue
            tried.append({"intervention": n.label, "params": n.attrs.get("params"),
                          **({"human_rejected": n.attrs["human_rejected"]} if n.attrs.get("human_rejected") else {}),
                          "results": [{"hypothesis_id": h.attrs.get("hypothesis_id"), "status": h.status.value,
                                       "in_this_scope": h.scope.covers(scope)} for h in hs]})
        mechs: dict[str, dict[str, int]] = {}
        for e in g.edges.values():
            if e.rel != Relation.EXPLAINS:
                continue
            h, m = g.nodes[e.src], g.nodes[e.dst].label
            d = mechs.setdefault(m, {"tried": 0, "supported": 0, "refuted": 0})
            d["tried"] += 1
            if h.status == Status.SUPPORTED:
                d["supported"] += 1
            elif h.status == Status.REFUTED:
                d["refuted"] += 1
        conflicts = [{"intervention": g.nodes[e.src].label, "constraint": g.nodes[e.dst].label}
                     for e in g.edges.values() if e.rel == Relation.CONFLICTS_WITH and e.status == Status.SUPPORTED
                     and g.nodes[e.dst].kind == NodeKind.CONSTRAINT]
        guidance = []
        if tried:
            guidance.append("Do not re-propose an intervention already measured in this scope; cite its result.")
        sat = [m for m, d in mechs.items() if d["tried"] >= 2 and d["supported"] == 0]
        if sat and self.cfg.on("mechanism"):
            guidance.append("Mechanisms tried repeatedly without support: " + ", ".join(sat)
                            + ". Prefer a different mechanism, or first propose a diagnostic that distinguishes them.")
        if conflicts:
            guidance.append("Interventions that broke a frozen constraint are listed; variants need a premise check.")
        return {"policy": self.name, "scope": scope.model_dump(),
                "findings": facts[:lim], "tried_interventions": tried[-lim:], "mechanisms": mechs,
                "mechanism_vocabulary": self.cfg.mechanisms, "constraint_conflicts": conflicts[:lim],
                "combination_proposals": self.propose_combinations()[:lim], "guidance": guidance,
                "note": "Relations proposed by agents stay 'proposed' until a controlled measurement supports or "
                        "refutes them. You may add optional 'mechanism' and 'competing_explanations' fields to "
                        "your hypothesis."}

    def explain_decision(self, target: str) -> dict[str, Any]:
        return self.g.trace(target)


def _short(params: dict[str, Any]) -> str:
    return ", ".join(f"{k}={v}" for k, v in sorted(params.items()))
