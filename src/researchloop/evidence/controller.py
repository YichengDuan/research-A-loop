"""Evidence acquisition for one candidate: policy decisions + side effects through an environment.

The controller is deterministic given the environment's observations (experiment ids are
derived from iteration/attempt/fidelity/pair, and every random choice is seeded from them), so
re-running it after a crash re-submits the same idempotent experiments, reuses their results
and makes the same decisions. The same controller drives the real loop (`LoopEnv`) and the
offline simulator (`sim.SimEnv`).
"""

from __future__ import annotations

from typing import Any, Protocol

from researchloop.evidence.actions import (
    FULL,
    ActionKind,
    ActionSpec,
    Belief,
    CostVector,
    DecisionTrace,
    EvidenceOutcome,
    EvidenceState,
    Observation,
)
from researchloop.evidence.config import EvidenceConfig
from researchloop.evidence.fidelity import FidelityModel
from researchloop.evidence.policy import TERMINAL, EvidencePolicy
from researchloop.evidence.routing import uniform
from researchloop.evidence.stats import p_greater, paired_test, rel_improvement_pct


class EvidenceEnv(Protocol):
    def measure(self, fidelity: int, arm: str, pair: int, experiment_id: str) -> Observation: ...

    def budget_remaining(self) -> dict[str, float | None]: ...

    def cost_estimate(self, fidelity: int) -> CostVector: ...  # one experiment at that level

    def fidelity_pairs(self) -> list[dict[str, Any]]: ...  # earlier low/full pairs of this run

    def record_trace(self, trace: DecisionTrace) -> None: ...

    # optional: noise_pool() -> (ss, df) | None ; iteration_overhead() -> CostVector


def hardware_calibration(checks: list[dict[str, Any]], cfg: EvidenceConfig) -> dict[str, Any]:
    """In-run coverage of the hardware model's effect intervals: checks are earlier candidates'
    predictions joined with their full-fidelity paired means."""
    ok = [c for c in checks if c.get("observed") is not None and c.get("low") is not None]
    if not ok:
        return {"n": 0, "coverage": None}
    inside = sum(c["low"] <= c["observed"] <= c["high"] for c in ok)
    return {"n": len(ok), "coverage": inside / len(ok)}


class EvidenceController:
    def __init__(self, cfg: EvidenceConfig, policy: EvidencePolicy, env: EvidenceEnv, *,
                 direction: str, min_effect_pct: float, screening_levels: list[int]):
        self.cfg, self.policy, self.env = cfg, policy, env
        self.direction, self.min_effect = direction, min_effect_pct
        self.levels = screening_levels

    # ------------------------------------------------------------ ids
    @staticmethod
    def exp_id(iteration_id: str, attempt: int, fidelity: int, pair: int, arm: str) -> str:
        if fidelity == FULL and pair == 0 and arm == "cand":
            return f"{iteration_id}-r{attempt}"  # the Phase 1 primary experiment id
        return f"{iteration_id}-r{attempt}-L{fidelity}-p{pair}-{arm}"

    # ------------------------------------------------------------ main
    def acquire(self, run_id: str, iteration_id: str, attempt: int, category: str,
                reference: str | None = None, previous: EvidenceOutcome | None = None) -> EvidenceOutcome:
        audit = (self.cfg.on("fidelity") and self.cfg.fidelity.audit_rate > 0
                 and uniform(self.cfg.seed, iteration_id, attempt, "fidelity-audit") < self.cfg.fidelity.audit_rate)
        obs: list[Observation] = []
        done_levels: list[int] = []
        low_diffs: dict[str, float] = {}
        full_diffs: list[float] = []
        full_pairs = 0
        constraint_failure: str | None = None
        predicted_full: dict[str, Any] | None = None
        seq: dict[str, Any] = {}
        min_pairs, max_pairs = self.policy.stats_pairs()
        n_looks = max_pairs - min_pairs + 1
        alpha_look = self.cfg.stats.alpha / n_looks
        primary: str | None = None
        cost = CostVector()
        chosen: ActionSpec | None = None
        stored = getattr(self.env, "stored_reference", lambda: None)()
        promo = self.policy.paired and self.cfg.stats.pairing == "promotion" and stored is not None
        screened, screen_diff = False, None
        if previous is not None:
            # Continue the original sequence within its planned looks. Discard the old
            # acceptance verdict. Even a budget stop before the next pair must fail closed.
            obs = list(previous.observations)
            full = [o for o in obs if o.fidelity == FULL]
            full_diffs = self._diffs(full)
            full_pairs = len(full_diffs)
            if (not full_pairs or len(full) != 2 * full_pairs or
                    {o.pair for o in full} != set(range(full_pairs)) or previous.reference_commit != reference):
                raise ValueError("confirmation requires complete pairs against the same reference")
            primary, cost = previous.primary_experiment_id, previous.cost
            low_diffs, predicted_full = dict(previous.low_diffs), previous.predicted_full
            done_levels = sorted({o.fidelity for o in obs if o.fidelity < FULL})
            screened, screen_diff, audit = promo, previous.screen_diff, previous.audit
            seq = {"verdict": "continue", "mean": None, "n": full_pairs, "confirmation": True}
        sd_u = self.cfg.stats.unpaired_noise_pct
        errs = getattr(self.env, "screen_errors", lambda: [])()
        if len(errs) >= 3:  # this run's screens vs their paired confirmation (conservative: selected ones)
            sd_u = max(sd_u, (sum(e * e for e in errs) / len(errs)) ** 0.5)

        pairs_hist = self.env.fidelity_pairs()
        overhead = getattr(self.env, "iteration_overhead", lambda: CostVector(tokens=None, usd=None))()
        hwq = (getattr(self.env, "hardware_prediction", None)
               if self.cfg.on("hardware_model") and self.cfg.hardware_model.enabled else None)
        hw_full = hwq(FULL) if hwq else None
        hw_cal = hardware_calibration(getattr(self.env, "hardware_checks", lambda: [])(), self.cfg) if hwq else {}
        hw: dict[str, Any] = {}
        for step in range(self.cfg.max_actions_per_iteration):
            hw = self._hw_state(hwq, hw_full, hw_cal, low_diffs)
            fm_pred = self._fuse(self._fidelity_prediction(pairs_hist, low_diffs, category), hw)
            belief = self._belief(full_diffs, seq, fm_pred, screen_diff, sd_u, hw)
            costs = {f"L{lv}": self._block_estimate(lv) for lv in [*self.levels, FULL]}
            if promo:
                costs["L4single"] = self.env.cost_estimate(FULL)
            state = EvidenceState(
                run_id=run_id, iteration_id=iteration_id, attempt=attempt, step=step, category=category,
                min_effect_pct=self.min_effect, direction=self.direction, levels=self.levels,
                done_levels=done_levels, full_pairs=full_pairs, full_diffs=full_diffs, low_diffs=low_diffs,
                constraint_failure=constraint_failure, screened=screened, screen_diff=screen_diff,
                confirming=previous is not None,
                belief=belief, sequential=seq,
                fidelity_model=fm_pred or {}, budget_remaining=self.env.budget_remaining(),
                cost_estimates=costs, audit=audit,
                iteration_overhead=overhead, hardware_model=hw)
            if self.cfg.scoring.opportunity_cost and self.cfg.policy != "linear_v1":
                state.opportunity = self.policy.opportunity(state)
            cands = [self.policy.score(state, self.policy.feasibility(state, a))
                     for a in self.policy.propose_actions(state)]
            chosen = self.policy.choose(state, cands)
            trace = DecisionTrace(run_id=run_id, iteration_id=iteration_id, attempt=attempt, step=step,
                                  point="evidence", policy=self.policy.name, state=state.model_dump(mode="json"),
                                  candidates=cands, chosen=chosen,
                                  constraints=[f"{a.label()}: {a.infeasible_reason}" for a in cands
                                               if not a.feasible])
            if previous is not None:
                # A crash between arms must not charge the pair's budget twice or
                # change the plan after observing just one arm. Experiment IDs are idempotent.
                planned = getattr(self.env, "planned_trace", lambda _: None)(step)
                if planned is not None:
                    trace, chosen = planned, planned.chosen
                elif chosen.action not in TERMINAL:
                    self.env.record_trace(trace)
            if chosen.action in TERMINAL:
                self.env.record_trace(trace)
                break
            # ------------------------------------------------------- execute
            new: list[Observation] = []
            fid = chosen.fidelity if chosen.fidelity is not None else FULL
            blocks = 1
            if fid == FULL and chosen.action == ActionKind.MEASURE:
                blocks = min_pairs
                if done_levels and fm_pred is not None:
                    predicted_full = {k: fm_pred.get(k) for k in ("mean", "scale", "df", "scope", "n_pairs", "level",
                                                                 "calibrated", "p_improve")}
            start_pair = full_pairs if fid == FULL else 0
            if promo and fid == FULL and not screened:  # unpaired screen: candidate only
                new.append(self.env.measure(FULL, "cand", 0, self.exp_id(iteration_id, attempt, FULL, 0, "cand")))
                blocks = 0
            elif promo and fid == FULL and full_pairs == 0:  # confirmation completes block 0 (cand, ref)
                new.append(self.env.measure(FULL, "ref", 0, self.exp_id(iteration_id, attempt, FULL, 0, "ref")))
                blocks = 1
            else:
                for pair in range(start_pair, start_pair + blocks):
                    new += self._paired_block(iteration_id, attempt, fid, pair, flip=promo)
            obs += new
            for o in new:
                cost = cost + CostVector(gpu_s=o.gpu_s if o.gpu_s is not None else None,
                                         wall_s=o.elapsed_s, tokens=0.0, usd=0.0)
            cand_fail = next((o for o in new if o.arm == "cand" and (
                not o.ok or (fid < FULL and "correctness_passed" in o.failed_constraints)
                or (fid == FULL and o.constraints_ok is False))), None)
            if cand_fail is not None:
                constraint_failure = cand_fail.failure or (
                    "constraints failed: " + ",".join(cand_fail.failed_constraints))
            if fid == FULL:
                if primary is None:
                    primary = self.exp_id(iteration_id, attempt, FULL, 0, "cand")
                if promo and not screened:
                    screened = True
                    c0 = next((o for o in new if o.arm == "cand"), None)
                    if c0 is not None and c0.ok and c0.value is not None:
                        screen_diff = rel_improvement_pct(stored, c0.value, self.direction)
                full_pairs += blocks
                full_diffs = self._diffs([o for o in obs if o.fidelity == FULL])
                if self.policy.paired:
                    pool = None if previous is not None else getattr(self.env, "noise_pool", lambda: None)()
                    seq = paired_test(full_diffs, self.min_effect, alpha_look, self.cfg.stats.prior_noise_pct, pool,
                                      self.cfg.stats.accept_rule, self.cfg.stats.min_df_accept,
                                      strong_effect_min_df=self.cfg.stats.strong_effect_min_df,
                                      strong_effect_sigma=self.cfg.stats.strong_effect_sigma)
                    if full_pairs < min_pairs and seq.get("verdict") != "continue":
                        seq["verdict"] = "continue"
                    if seq["verdict"] == "accept" and len(full_diffs) < self.cfg.stats.min_own_pairs_accept:
                        seq.update(verdict="continue", needs_own_pairs=True)
                    if previous is not None:
                        seq.update(confirmation=True, previous_pairs=previous.paired["n"])
                        if len(full_diffs) != full_pairs or cand_fail is not None:
                            constraint_failure = constraint_failure or "incomplete confirmation pair"
                            seq.update(verdict="continue", blocked_accept=constraint_failure)
            else:
                done_levels = sorted({*done_levels, fid})
                d = self._diffs([o for o in obs if o.fidelity == fid])
                if d:
                    low_diffs[f"L{fid}"] = d[0]
            trace.observation = {"experiments": [o.model_dump(mode="json") for o in new],
                                 "low_diffs": dict(low_diffs), "full_diffs": list(full_diffs),
                                 "sequential": dict(seq), "constraint_failure": constraint_failure}
            self.env.record_trace(trace)
        else:  # action budget for this iteration exhausted
            chosen = ActionSpec(action=ActionKind.PROMOTE if (full_pairs or screened) else ActionKind.PRUNE,
                                reason="max_actions_per_iteration reached")

        hw = self._hw_state(hwq, hw_full, hw_cal, low_diffs)
        fm_pred = self._fuse(self._fidelity_prediction(pairs_hist, low_diffs, category), hw)
        belief = self._belief(full_diffs, seq, fm_pred, screen_diff, sd_u, hw)
        assert chosen is not None
        return EvidenceOutcome(policy=self.policy.name, attempt=attempt, category=category,
                               terminal=chosen.action, reason=chosen.reason, primary_experiment_id=primary,
                               observations=obs, belief=belief, paired=seq, low_diffs=low_diffs,
                               predicted_full=predicted_full, audit=audit, reference_commit=reference,
                               screen_diff=screen_diff,
                               cost=cost, hardware_prediction=hw or None)

    # ------------------------------------------------------------ helpers
    def _block_estimate(self, fidelity: int) -> CostVector:
        one = self.env.cost_estimate(fidelity)
        return one + one if self.policy.paired else one

    def _paired_block(self, iteration_id: str, attempt: int, fid: int, pair: int,
                      flip: bool = False) -> list[Observation]:
        if not self.policy.paired:
            arms = ["cand"]
        else:
            # alternate the order between blocks (ABBA) so drift does not favour one arm; with promotion
            # pairing block 0 was (cand, ref), so the parity is flipped
            arms = ["ref", "cand"] if (pair % 2 == 0) != flip else ["cand", "ref"]
        return [self.env.measure(fid, arm, pair, self.exp_id(iteration_id, attempt, fid, pair, arm))
                for arm in arms]

    def _diffs(self, obs: list[Observation]) -> list[float]:
        by_pair: dict[int, dict[str, Observation]] = {}
        for o in obs:
            by_pair.setdefault(o.pair, {})[o.arm] = o
        out = []
        for pair in sorted(by_pair):
            p = by_pair[pair]
            c, r = p.get("cand"), p.get("ref")
            if c and r and c.ok and r.ok and c.value is not None and r.value is not None:
                d = rel_improvement_pct(r.value, c.value, self.direction)
                if d is not None:
                    out.append(d)
        return out

    def _fidelity_prediction(self, pairs: list[dict[str, Any]], low_diffs: dict[str, float],
                             category: str) -> dict[str, Any] | None:
        if not low_diffs or not self.cfg.on("fidelity"):
            # even without low evidence, report how calibrated the model is for the first level
            if self.levels and self.cfg.on("fidelity"):
                fm = FidelityModel(self.cfg.fidelity, pairs, self.levels[-1])
                pred = fm.predict(0.0, category)
                return {"calibrated": pred["calibrated"], "n_pairs": pred["n_pairs"], "slope": pred["slope"],
                        "scale": pred["scale"], "level": None}
            return None
        lv = max(int(k[1:]) for k in low_diffs)
        fm = FidelityModel(self.cfg.fidelity, pairs, lv)
        pred = fm.predict(low_diffs[f"L{lv}"], category)
        pred["p_improve"] = FidelityModel.p_improve(pred, self.min_effect)
        return pred

    # ------------------------------------------------------------ Phase 3 hardware model
    def _hw_state(self, hwq: Any, hw_full: dict[str, Any] | None, cal: dict[str, Any],
                  low_diffs: dict[str, float]) -> dict[str, Any]:
        """The hardware model's prediction of the full-fidelity effect and whether it may be used."""
        if hwq is None or hw_full is None:
            return {}
        hc = self.cfg.hardware_model
        st: dict[str, Any] = {k: hw_full.get(k) for k in ("mean", "sd", "df", "low", "high", "ood", "ood_reasons",
                                                          "bottleneck", "candidate_bottleneck", "prediction_id")}
        st.update(checks=cal.get("n", 0), coverage=cal.get("coverage"), conflict=None)
        usable = not hw_full.get("ood") and hw_full.get("sd") is not None
        for key, obs in low_diffs.items():  # the model must agree with what low fidelity showed
            pl = hwq(int(key[1:]))
            if pl is None or pl.get("sd") in (None, 0):
                continue
            z = abs(obs - pl["mean"]) / pl["sd"]
            st[f"low_pred_{key}"] = pl["mean"]
            if z > hc.conflict_sigma:
                usable = False
                st["conflict"] = f"{key}: observed {obs:+.2f}% vs predicted {pl['mean']:+.2f}% ({z:.1f} sd)"
        cal_ok = cal.get("n", 0) >= hc.min_checks and (cal.get("coverage") is None
                                                       or cal["coverage"] >= hc.coverage_floor)
        st["usable"] = usable
        st["calibrated"] = cal_ok
        st["prune_ok"] = bool(usable and cal_ok and hc.allow_prune)
        return st

    def _fuse(self, fm_pred: dict[str, Any] | None, hw: dict[str, Any]) -> dict[str, Any] | None:
        """Precision-weighted fusion of the fidelity-model prediction with the hardware model's."""
        if (fm_pred is None or fm_pred.get("level") is None or not hw.get("usable")
                or not self.cfg.hardware_model.use_transfer):
            return fm_pred
        a_m, a_s = fm_pred["mean"], fm_pred["scale"]
        b_m, b_s = hw["mean"], hw["sd"]
        wa, wb = 1 / a_s ** 2, 1 / b_s ** 2
        out = dict(fm_pred)
        out.update(mean=(wa * a_m + wb * b_m) / (wa + wb), scale=(wa + wb) ** -0.5, source="fused",
                   hw_weight=wb / (wa + wb), fidelity_mean=a_m, fidelity_scale=a_s)
        out["p_improve"] = FidelityModel.p_improve(out, self.min_effect)
        return out

    def _belief(self, full_diffs: list[float], seq: dict[str, Any], fm_pred: dict[str, Any] | None,
                screen_diff: float | None = None, sd_u: float = 6.0, hw: dict[str, Any] | None = None) -> Belief:
        m = self.min_effect
        if not full_diffs and screen_diff is not None:
            return Belief(source="screen", fidelity=FULL, mean=screen_diff, sd=sd_u, n=0,
                          p_improve=p_greater(screen_diff, sd_u, m))
        if full_diffs and seq.get("se"):
            df = seq.get("df")
            return Belief(source="paired", fidelity=FULL, mean=seq["mean"], sd=seq["se"], n=len(full_diffs),
                          df=df, p_improve=p_greater(seq["mean"], seq["se"], m, df))
        if full_diffs:
            sd = self.cfg.stats.prior_noise_pct / max(1, len(full_diffs)) ** 0.5
            mean = sum(full_diffs) / len(full_diffs)
            return Belief(source="paired", fidelity=FULL, mean=mean, sd=sd, n=len(full_diffs),
                          p_improve=p_greater(mean, sd, m))
        if fm_pred is not None and fm_pred.get("level") is not None:
            return Belief(source="fidelity_model", fidelity=fm_pred["level"], mean=fm_pred["mean"],
                          sd=fm_pred["scale"], df=fm_pred["df"],
                          p_improve=p_greater(fm_pred["mean"], fm_pred["scale"], m, fm_pred["df"]))
        if hw and hw.get("usable") and self.cfg.hardware_model.use_prior:
            return Belief(source="hardware_model", mean=hw["mean"], sd=hw["sd"], df=hw.get("df"),
                          p_improve=p_greater(hw["mean"], hw["sd"], m, hw.get("df")))
        sd = self.cfg.scoring.prior_effect_sd_pct
        return Belief(source="prior", mean=0.0, sd=sd, p_improve=p_greater(0.0, sd, m))
