"""Hooks through which the Phase 4 hypothesis graph plugs into the loop.

With `hypothesis_graph.enabled: false` (the default) every hook returns immediately: no rows, no
context, no gate, so the loop is exactly Phase 2/3. When enabled:

- HYPOTHESIZE: the coordinator context gets `hypothesis_graph` (findings in scope, tried
  interventions, mechanism tallies, constraint conflicts, combination proposals, guidance);
  the returned hypothesis is recorded as `proposed` (source llm), with its optional `mechanism`
  and `competing_explanations`. With `skip_duplicates`, a hypothesis whose intervention already
  has a decisive result in this scope is rejected before IMPLEMENT (no agent or GPU time).
- DECIDE: in the same transaction as the decision, the iteration's structured measurements become
  an evidence record and (maybe) a status change, and the Version DAG gets the candidate's commit.

The graph never changes a decision, an evaluation, a budget or a quality gate.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from researchloop.hypgraph.graph import GraphStore
from researchloop.hypgraph.policy import HypothesisGraphPolicy
from researchloop.hypgraph.schema import Scope, VersionStatus, intervention_key, stable_id
from researchloop.storage.sqlite import loads


class GraphHooks:
    cfg: Any
    store: Any
    executor: Any

    @property
    def hg_enabled(self) -> bool:
        return bool(self.cfg.hypothesis_graph.enabled)

    def _hg_policy(self, run_id: str) -> tuple[HypothesisGraphPolicy, GraphStore]:
        gs = GraphStore(self.store, run_id)
        return HypothesisGraphPolicy(self.cfg.hypothesis_graph, gs.load()), gs

    def _hg_scope(self, run_id: str, base_commit: str | None = None) -> Scope:
        r = self.run(run_id)  # type: ignore[attr-defined]
        b = self.executor.result(f"{run_id}-baseline")
        dev = ",".join(sorted(b.gpu_uuids)) if b is not None and b.gpu_uuids else "cpu"
        wl = hashlib.sha256(json.dumps({"benchmark": self.cfg.benchmark.model_dump(mode="json"),
                                        "metrics": self.cfg.metrics.model_dump(mode="json")},
                                       sort_keys=True, default=str).encode()).hexdigest()[:16]
        return Scope(model_hash=base_commit or r["best_commit"] or r["baseline_commit"], device_profile=dev,
                     workload_signature=wl)

    # ------------------------------------------------------------ Phase 3 hardware model (optional)
    def _hg_hw(self) -> Any:
        if not hasattr(self, "_hg_hw_obj"):
            self._hg_hw_obj = None
            hg = self.cfg.hypothesis_graph
            path = hg.hardware_model_path or self.cfg.evidence.hardware_model.model_path
            if hg.on("hardware_prior") and path and self.cfg.evidence.hardware_model.workload:
                from researchloop.hypgraph.hardware import GraphHardware

                self._hg_hw_obj = GraphHardware(self.cfg, self.cfg.resolve(path))
        return self._hg_hw_obj

    def _hg_device(self, run_id: str) -> str | None:
        b = self.executor.result(f"{run_id}-baseline")
        return b.gpu_uuids[0] if b is not None and b.gpu_uuids else None

    def _hg_best_params(self, run_id: str) -> dict[str, Any]:
        r = self.run(run_id)  # type: ignore[attr-defined]
        k = r["best_iteration"] or 0
        if k == 0:
            return {n: d["default"] for n, d in self.cfg.benchmark.tunable_params.items() if "default" in d}
        row = self.store.one("SELECT tunable_params_json FROM iterations WHERE run_id=? AND idx=?", run_id, k)
        return (loads(row["tunable_params_json"]) if row else None) or {}

    # ------------------------------------------------------------ HYPOTHESIZE
    def _hg_context(self, run_id: str, it: Any) -> dict[str, Any] | None:
        if not self.hg_enabled:
            return None
        pol, _ = self._hg_policy(run_id)
        ctx = pol.propose(self._hg_scope(run_id, it["parent_commit"]))
        hw = self._hg_hw()
        if hw is not None:
            prior = hw.mechanism_prior(self._hg_best_params(run_id), self._hg_device(run_id))
            checks = [{"hypothesis_id": n.attrs.get("hypothesis_id"), **n.attrs["hw_check"]}
                      for n in pol.g.nodes.values() if n.attrs.get("hw_check")]
            cov = sum(c["inside"] for c in checks) / len(checks) if checks else None
            ctx["hardware_model"] = {
                "mechanism_prior_of_current_best": prior,
                "prediction_checks": checks[-self.cfg.hypothesis_graph.context_limit:],
                "interval_coverage_so_far": cov,
                "note": "Predictions of the Phase 3 hardware model: priors, not measurements. They never "
                        "accept or refute anything; only the frozen benchmark does."}
        return ctx

    def _hg_on_hypothesis(self, run_id: str, it: Any, h: Any, hid: str, params: dict[str, Any]) -> dict[str, Any] | None:
        """Record the hypothesis. Returns the earlier result when it must be skipped as a duplicate."""
        if not self.hg_enabled:
            return None
        pol, gs = self._hg_policy(run_id)
        scope = self._hg_scope(run_id, it["parent_commit"])
        claim = h.proposed_change
        dup = pol.duplicate_of(params, claim, scope) if (self.cfg.hypothesis_graph.skip_duplicates
                                                         and self.cfg.hypothesis_graph.on("dedup")) else None
        ids = pol.record_hypothesis(hypothesis_id=hid, iteration_id=it["iteration_id"], claim=claim, params=params,
                                    scope=scope, mechanism=getattr(h, "mechanism", None),
                                    competing=list(getattr(h, "competing_explanations", None) or []),
                                    parent_commit=it["parent_commit"])
        hw = self._hg_hw()
        pred = None
        if hw is not None:
            pred = hw.predict(self._hg_best_params(run_id), params, self._hg_device(run_id))
            pol.record_prediction(ids["hypothesis"], pred, scope, it["iteration_id"])
        with self.store.tx():
            gs.save(pol.g)
            self.store.event("graph_hypothesis", run_id, it["iteration_id"], duplicate=dup, hw_prediction=pred,
                             **ids)
        return dup

    # ------------------------------------------------------------ DECIDE (inside the decision transaction)
    def _hg_on_decision(self, run_id: str, it: Any, final: str, ev: Any, rationale: str = "") -> None:
        if not self.hg_enabled or it["hypothesis_id"] is None or final in ("RETRY", "NEEDS_HUMAN"):
            return
        pol, gs = self._hg_policy(run_id)
        scope = self._hg_scope(run_id, it["parent_commit"])
        hyp = pol.g.nodes.get(f"hyp-{it['hypothesis_id']}")
        if hyp is None:
            return
        params = loads(it["tunable_params_json"]) or {}
        inode = hyp.attrs.get("intervention") or stable_id("int", intervention_key(params, hyp.label))
        out = loads(it["evidence_json"]) if "evidence_json" in it.keys() else None
        if out:
            eids = sorted({o["experiment_id"] for o in out.get("observations", [])})
        else:
            eid = self._primary_exp(it)  # type: ignore[attr-defined]
            eids = [eid] if eid and self.executor.result(eid) is not None else []
        res = pol.update_evidence(hypothesis_node=hyp.node_id, intervention_node=inode,
                                  iteration_id=it["iteration_id"], experiment_ids=eids, scope=scope,
                                  evaluation=ev.model_dump() if ev is not None else None, evidence=out,
                                  min_effect_pct=self.cfg.metrics.objective.min_improvement_pct)
        if hyp.attrs.get("hw_prediction") and ev is not None:
            from researchloop.hypgraph.hardware import check

            measured = (out.get("paired") or {}).get("mean") if out else None
            if measured is None and ev.valid:
                measured = ev.improvement_vs_best_pct
            c = check(hyp.attrs["hw_prediction"], measured)
            if c is not None:
                pol.g.add_node(hyp.model_copy(update={"attrs": {**pol.g.nodes[hyp.node_id].attrs, "hw_check": c}}))
                res["hw_check"] = c
        if final == "REJECT" and rationale.startswith("human:"):
            # a human rejection is a premise the measurement cannot express (e.g. an API contract): keep it
            pol.record_human_rejection(inode, rationale[len("human:"):].strip(), scope, it["iteration_id"])
            res["human_rejection"] = rationale
        if it["candidate_commit"]:
            pol.record_version(it["candidate_commit"], it["parent_commit"], it["iteration_id"], params,
                               VersionStatus.ACCEPTED if final == "ACCEPT" else VersionStatus.REJECTED,
                               [inode], measured={"improvement_pct": (ev.improvement_vs_best_pct if ev else None),
                                                  "graph_status": res["status"]})
        gs.save(pol.g)
        self.store.event("graph_evidence", run_id, it["iteration_id"], **res)
