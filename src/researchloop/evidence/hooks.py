"""Hooks through which the Phase 2 evidence layer plugs into the Phase 1 loop.

With `evidence.policy: linear_v1` (the default) none of these change what the loop does: the
only addition is a passive DecisionTrace of the fixed Phase 1 choice, for offline replay.
With `adaptive_v1`:

- EXECUTE runs the EvidenceController (fidelity ladder, paired sequential measurements, pruning
  with audits, in-run reuse of identical experiments) instead of one benchmark run;
- EVALUATE still runs the frozen Phase 1 evaluator on the full-fidelity result. The paired test
  replaces only the single-run noise rule for *significance*; constraints are checked on every
  full-fidelity candidate measurement. Nothing reaches ACCEPT without full-fidelity evidence;
- REVIEW is triggered by evidence and routed among authorized reviewer harnesses;
- NEXT_ITERATION applies anti-thrash (strategy switch, then stop).
"""

from __future__ import annotations

from typing import Any

from researchloop.core.state import Decision, DecisionProposal, LoopState
from researchloop.evidence.actions import FULL, ActionKind, ActionSpec, Belief, DecisionTrace, EvidenceOutcome
from researchloop.evidence.controller import EvidenceController
from researchloop.evidence.fidelity import category_of
from researchloop.evidence.fingerprint import fingerprint, tree_of
from researchloop.evidence.loopenv import LoopEnv, diff_stats, record_trace
from researchloop.evidence.routing import choose_reviewer, harness_stats, identity, triggers
from researchloop.evidence.thrash import assess, failure_category, switch_hint
from researchloop.experiments.evaluator import Evaluation, evaluate
from researchloop.experiments.schema import ExperimentStatus
from researchloop.storage.sqlite import dumps, loads


class EvidenceHooks:
    # attributes provided by ResearchLoop
    cfg: Any
    store: Any
    executor: Any
    policy: Any
    repo: Any

    @property
    def adaptive(self) -> bool:
        return self.cfg.evidence.policy != "linear_v1"

    # ------------------------------------------------------------ experiment id of record
    def _primary_exp(self, it: Any) -> str | None:
        ev = loads(it["evidence_json"]) if "evidence_json" in it.keys() else None
        if ev and ev.get("attempt") == it["experiment_attempt"]:
            return ev.get("primary_experiment_id")
        return self._exp_id(it)  # type: ignore[attr-defined]

    def _outcome(self, it: Any) -> EvidenceOutcome | None:
        ev = loads(it["evidence_json"])
        return EvidenceOutcome.model_validate(ev) if ev else None

    # ------------------------------------------------------------ reference arm
    def _reference(self, run_id: str) -> dict[str, Any]:
        from researchloop.core import workspace

        r = self.run(run_id)  # type: ignore[attr-defined]
        k = r["best_iteration"] or 0
        if k == 0:
            wt = self.cfg.worktree_root / run_id / "baseline"
            wt = workspace.ensure_worktree(self.repo, wt, f"rl/{run_id}/baseline", r["baseline_commit"],
                                           self.cfg.project.protected_branches)
            params = {n: d["default"] for n, d in self.cfg.benchmark.tunable_params.items() if "default" in d}
        else:
            wt = workspace.ensure_worktree(self.repo, self.cfg.worktree_root / run_id / f"ref-it{k}",
                                           f"rl/{run_id}/ref-it{k}", r["best_commit"],
                                           self.cfg.project.protected_branches)
            best = self.store.one("SELECT tunable_params_json FROM iterations WHERE run_id=? AND idx=?", run_id, k)
            params = loads(best["tunable_params_json"]) or {}
        return {"commit": r["best_commit"], "worktree": str(wt), "params": params}

    # ------------------------------------------------------------ EXECUTE
    def _confirmation_enabled(self) -> bool:
        ec = self.cfg.evidence
        return ec.on("stats") and ec.on("routing") and ec.routing.confirm_statistical_concerns

    def _confirmation_decision(self, run_id: str, it: Any, out: EvidenceOutcome) -> DecisionProposal:
        b = self.cfg.budget
        run = self.run(run_id)  # type: ignore[attr-defined]
        full = [o for o in out.observations if o.fidelity == FULL]
        n = out.paired.get("n", 0)
        if not n or len(full) != 2 * n or out.reused_from_iteration:
            reason = "no complete original sequence"
        elif n >= self.cfg.evidence.stats.max_pairs or it["experiment_attempt"] >= b.max_experiment_retries:
            reason = "pair or retry limit reached"
        elif ((b.max_agent_calls is not None and run["agent_calls"] >= b.max_agent_calls)
              or (b.max_cost_usd is not None and run["cost_usd"] >= b.max_cost_usd)):
            reason = "no review budget left"
        else:
            return DecisionProposal(decision=Decision.RETRY,
                                    rationale="Statistical concerns require more full pairs and fresh approval")
        return DecisionProposal(decision=Decision.REJECT, rationale=f"Unresolved statistical concerns: {reason}")

    def _ev_execute(self, run_id: str, it: Any) -> None:
        ecfg = self.cfg.evidence
        params = loads(it["tunable_params_json"]) or {}
        attempt = it["experiment_attempt"]
        ref = self._reference(run_id)
        cand = {"commit": it["candidate_commit"], "worktree": it["worktree"], "params": params}
        category = category_of(params, ecfg.fidelity.category_keys)
        env = LoopEnv(self, run_id, it, attempt, cand=cand, ref=ref)  # type: ignore[arg-type]
        fp = env.fingerprint(FULL, "cand")
        outcome: EvidenceOutcome | None = None
        if ecfg.on("anti_thrash") and ecfg.anti_thrash.reuse_identical and attempt == 0:
            for prev in self.store.all("SELECT iteration_id, evidence_json FROM iterations WHERE run_id=? AND "
                                       "iteration_id!=? AND evidence_json IS NOT NULL ORDER BY idx DESC",
                                       run_id, it["iteration_id"]):
                pe = loads(prev["evidence_json"]) or {}
                if pe.get("fingerprint") == fp and pe.get("attempt") == 0:
                    outcome = EvidenceOutcome.model_validate(pe).model_copy(
                        update={"reused_from_iteration": prev["iteration_id"]})
                    self.store.event("evidence_reused", run_id, it["iteration_id"], source=prev["iteration_id"],
                                     fingerprint=fp)
                    break
        if outcome is None:
            levels = [] if ecfg.fidelity.full_first and it["idx"] == 1 else [lv.level for lv in ecfg.fidelity.levels]
            ctl = EvidenceController(ecfg, self.policy, env, direction=self.cfg.metrics.objective.direction,
                                     min_effect_pct=self.cfg.metrics.objective.min_improvement_pct,
                                     screening_levels=levels)
            previous = None
            prior = loads(it["evidence_json"]) or {}
            if attempt and (prior.get("review") or {}).get("confirm_next"):
                previous = self._outcome(it)
                if (previous is None or previous.attempt != attempt - 1 or previous.fingerprint != fp
                        or previous.reference_commit != ref["commit"] or previous.paired.get("verdict") != "accept"):
                    self._auto_decide(run_id, it, Decision.REJECT,
                                      "Cannot confirm against changed or incomplete evidence", failure=False)
                    return
            outcome = ctl.acquire(run_id, it["iteration_id"], attempt, category, reference=ref["commit"],
                                  previous=previous)
            if previous is not None and not env.same_devices(outcome.observations):
                outcome.paired.update(verdict="continue", blocked_accept="confirmation device mismatch or missing UUID")
                outcome.reason = outcome.paired["blocked_accept"]
            outcome.fingerprint = fp
        with self.store.tx():
            self.store.update("iterations", "iteration_id", it["iteration_id"], evidence_json=outcome.model_dump_json(),
                              state=LoopState.EVALUATE.value)
            self.store.update("runs", "run_id", run_id, state=LoopState.EVALUATE.value)
            self.store.event("evidence", run_id, it["iteration_id"], terminal=outcome.terminal.value,
                             reason=outcome.reason, experiments=len(outcome.observations),
                             paired=outcome.paired.get("verdict"), low=outcome.low_diffs, audit=outcome.audit)

    def _ev_linear_trace(self, run_id: str, it: Any, res: Any) -> None:
        """Passive record of the fixed Phase 1 choice (no behavioural effect)."""
        chosen = ActionSpec(action=ActionKind.MEASURE, fidelity=FULL, role="runner",
                            reason="linear_v1: one full-fidelity measurement")
        obj = self.cfg.metrics.objective.name
        state = {"iteration_id": it["iteration_id"], "attempt": it["experiment_attempt"],
                 "category": category_of(loads(it["tunable_params_json"]) or {},
                                         self.cfg.evidence.fidelity.category_keys)}
        record_trace(self.store, DecisionTrace(
            run_id=run_id, iteration_id=it["iteration_id"], attempt=it["experiment_attempt"], step=0, point="linear",
            policy="linear_v1", state=state, candidates=[chosen], chosen=chosen,
            observation={"experiment_id": self._exp_id(it), "status": res.status.value if res else None,  # type: ignore[attr-defined]
                         "value": (res.metrics or {}).get(obj) if res else None,
                         "elapsed_s": res.elapsed_time if res else None}))

    # ------------------------------------------------------------ EVALUATE
    def _ev_evaluate(self, run_id: str, it: Any) -> None:
        r = self.run(run_id)  # type: ignore[attr-defined]
        out = self._outcome(it)
        if out is None:
            raise RuntimeError("EVALUATE without evidence")
        mcfg = self.cfg.metrics
        base, best = loads(r["baseline_metrics_json"]), loads(r["best_metrics_json"])
        phase1_acceptable = None
        if out.terminal == ActionKind.PRUNE or out.primary_experiment_id is None:
            ev = Evaluation(valid=True, correctness_passed=out.reason.find("correctness") < 0,
                            objective=mcfg.objective.name, direction=mcfg.objective.direction,
                            improvement_vs_best_pct=out.belief.mean, suggestion="REJECT",
                            summary=f"pruned before full fidelity: {out.reason}; belief D={out.belief.mean:+.2f}% "
                                    f"(sd {out.belief.sd:.2f}, P(D>{mcfg.objective.min_improvement_pct}%)="
                                    f"{out.belief.p_improve:.3f}); low-fidelity diffs {out.low_diffs}")
            if any(not o.ok for o in out.observations if o.arm == "cand"):
                ev.valid = False
        else:
            res = self.executor.result(out.primary_experiment_id)
            if res is None:
                raise RuntimeError("EVALUATE without a full-fidelity result")
            ev = evaluate(mcfg, res, base, best)
            phase1_acceptable = ev.acceptable
            if out.paired.get("confirmation") and out.paired.get("mean") is None:
                ev.acceptable = ev.improved = ev.significant = False
                ev.suggestion = "REJECT"
                ev.summary += f" | no new confirmation evidence: {out.reason}"
            if self.cfg.evidence.on("stats") and out.paired.get("mean") is None and ev.acceptable:
                # promotion pairing: an unconfirmed screen is never enough to ACCEPT
                ev.acceptable = ev.improved = False
                ev.suggestion = "REJECT"
                ev.summary += (f" | unpaired screen {out.screen_diff if out.screen_diff is not None else 'n/a'}"
                               f"% not confirmed with a fresh reference: not acceptable")
            if self.cfg.evidence.on("stats") and out.paired.get("mean") is not None:
                full_c = [o for o in out.observations if o.arm == "cand" and o.fidelity == FULL]
                cons_ok = all(o.ok and o.constraints_ok for o in full_c)
                verdict = out.paired.get("verdict")
                mean = out.paired["mean"]
                ev.improvement_vs_best_pct = mean
                ev.significant = verdict == "accept"
                ev.needs_repeat = False
                ev.anomaly = abs(mean) >= mcfg.anomaly_improvement_pct
                ev.all_constraints_passed = ev.all_constraints_passed and cons_ok
                ev.improved = bool(ev.significant and ev.all_constraints_passed and ev.correctness_passed)
                ev.acceptable = ev.improved
                ev.suggestion = "ACCEPT" if ev.acceptable else "REJECT"
                lo, hi = out.paired.get("ci_low"), out.paired.get("ci_high")
                ci = "n/a" if lo is None else f"[{lo:+.2f}, {hi:+.2f}]"
                ev.summary += (f" | paired vs fresh reference ({out.paired['n']} pairs): mean {mean:+.2f}%, "
                               f"CI {ci} at alpha/look {out.paired.get('alpha_look'):.4f}, verdict {verdict}; "
                               f"constraints on all {len(full_c)} full runs {'ok' if cons_ok else 'FAILED'}")
                if out.paired.get("blocked_accept"):
                    ev.summary += f" | {out.paired['blocked_accept']}"
        if out.paired.get("confirmation") and not ev.acceptable:
            review, info = False, {"reasons": ["confirmation unsuccessful"], "harness": None}
        else:
            review, info = self._ev_route_review(run_id, it, ev, out, phase1_acceptable)
        if out.paired.get("confirmation") and ev.acceptable and not review:
            ev.acceptable = ev.improved = False
            ev.suggestion = "REJECT"
            ev.summary += " | required follow-up reviewer unavailable"
        out.review = info
        nxt = LoopState.REVIEW if review else LoopState.DECIDE
        with self.store.tx():
            self.store.update("iterations", "iteration_id", it["iteration_id"], evaluation_json=ev.model_dump_json(),
                              evidence_json=out.model_dump_json(), state=nxt.value)
            self.store.update("runs", "run_id", run_id, state=nxt.value)
            self.store.event("evaluated", run_id, it["iteration_id"], suggestion=ev.suggestion, summary=ev.summary)

    # ------------------------------------------------------------ REVIEW routing
    def _reviewer_pool(self) -> list[str]:
        pool = list(self.cfg.evidence.routing.reviewer_pool)
        if not pool and self.cfg.roles.reviewer.harness:
            pool = [self.cfg.roles.reviewer.harness]
        return pool

    def _ev_route_review(self, run_id: str, it: Any, ev: Evaluation, out: EvidenceOutcome,
                         phase1_acceptable: bool | None) -> tuple[bool, dict[str, Any]]:
        ecfg = self.cfg.evidence
        rc = self.cfg.roles.reviewer
        key = f"{it['iteration_id']}:r{it['experiment_attempt']}"
        evd = {**ev.model_dump(), "phase1_acceptable": phase1_acceptable}
        if not ecfg.on("routing"):
            # ablated: the Phase 1 trigger rules
            reasons = [t for t in rc.triggers if t == "always" or (t == "candidate_accept" and ev.acceptable)
                       or (t == "anomaly" and ev.anomaly)]
        elif ecfg.routing.mode == "always":
            reasons = ["human override: always"]
        elif ecfg.routing.mode == "never":
            reasons = []
        else:
            diff = None
            if "high_risk" in ecfg.routing.triggers and it["candidate_commit"]:
                diff = diff_stats(self.repo, it["parent_commit"], it["candidate_commit"],
                                  ecfg.routing.high_risk_paths)
            reasons = triggers(ecfg, evd, out.model_dump(mode="json"), diff, rc.triggers, key)
        if out.paired.get("confirmation"):
            reasons.append("statistical confirmation requires fresh review")
        pool = self._reviewer_pool()
        info: dict[str, Any] = {"reasons": reasons, "pool": pool, "harness": None}
        cands: list[ActionSpec] = []
        if reasons and pool:
            eng = self.cfg.roles.engineer
            eng_id = identity(eng.harness, self.cfg.harnesses[eng.harness].model_dump(), eng.model)
            members = [{"harness": h, "identity": identity(h, self.cfg.harnesses[h].model_dump(),
                                                           rc.model if h == rc.harness else None)} for h in pool]
            rows = [{"harness": t["harness"], "status": t["status"],
                     "tokens": _tokens(t["usage_json"])} for t in self.store.all(
                "SELECT harness, status, usage_json FROM agent_tasks WHERE run_id=? AND role='reviewer'", run_id)]
            choice, cands = choose_reviewer(ecfg, members, eng_id, harness_stats(rows, ecfg.routing.prior_pass), key)
            if choice is not None:
                info.update(harness=choice["harness"], independent=choice["independent"])
            else:
                info["blocked"] = "no feasible reviewer (independence requirement)"
        elif reasons:
            info["blocked"] = "no authorized reviewer configured"
        review = info["harness"] is not None
        skip = ActionSpec(action=ActionKind.PROMOTE, reason="no review trigger fired" if not reasons
                          else info.get("blocked", ""))
        chosen = next((c for c in cands if c.harness == info["harness"]), skip) if review else skip
        record_trace(self.store, DecisionTrace(
            run_id=run_id, iteration_id=it["iteration_id"], attempt=it["experiment_attempt"], step=0, point="review",
            policy=self.policy.name, state={"reasons": reasons, "evaluation": evd, "pool": pool},
            candidates=[*cands, skip], chosen=chosen,
            constraints=[f"{c.label()}: {c.infeasible_reason}" for c in cands if not c.feasible]))
        if reasons:
            self.store.event("review_routed", run_id, it["iteration_id"], **info)
        return review, info

    def _ev_review_harness(self, it: Any) -> str | None:
        if not self.adaptive:
            return None
        out = loads(it["evidence_json"]) or {}
        return (out.get("review") or {}).get("harness")

    # ------------------------------------------------------------ NEXT_ITERATION
    def _ev_anti_thrash(self, run_id: str) -> dict[str, Any]:
        rows = self.store.all("SELECT i.iteration_id, i.decision, i.evaluation_json, i.decision_rationale, "
                              "(SELECT override_reason FROM decisions d WHERE d.iteration_id=i.iteration_id "
                              " ORDER BY id DESC LIMIT 1) AS ovr FROM iterations i WHERE run_id=? AND "
                              "decision IS NOT NULL ORDER BY idx", run_id)
        cats = [failure_category(r["decision"], f"{r['ovr'] or ''} {r['decision_rationale'] or ''}",
                                 loads(r["evaluation_json"])) for r in rows]
        verdict = assess(self.cfg.evidence.anti_thrash, cats)
        if verdict["action"] != "none":
            last = rows[-1]["iteration_id"] if rows else None
            acts = [ActionSpec(action=ActionKind.PROPOSE, reason="continue with the coordinator's next hypothesis"),
                    ActionSpec(action=ActionKind.REVISE, reason=switch_hint(verdict["category"], verdict["streak"])),
                    ActionSpec(action=ActionKind.STOP, reason=f"anti-thrash: '{verdict['category']}' "
                                                              f"{verdict['streak']}x in a row")]
            chosen = acts[2] if verdict["action"] == "stop" else acts[1]
            record_trace(self.store, DecisionTrace(
                run_id=run_id, iteration_id=last, step=0, point="next_iteration", policy=self.policy.name,
                state={"categories": cats, **verdict}, candidates=acts, chosen=chosen))
            self.store.event("anti_thrash", run_id, last, **verdict)
        return verdict


def _tokens(usage_json: str | None) -> float | None:
    u = loads(usage_json) or {}
    if u.get("input_tokens") is None and u.get("output_tokens") is None:
        return None
    return float((u.get("input_tokens") or 0) + (u.get("output_tokens") or 0))


__all__ = ["EvidenceHooks", "Belief", "fingerprint", "tree_of", "dumps", "ExperimentStatus"]
