"""Evidence policies: which evidence to acquire next for a candidate, at which fidelity, at what cost.

    (a*, f*) = argmax_{feasible}  (E[dU] + lambda * I(H; Y | S, a, f)) / (eps + C(S, a, f))

U is the candidate's relative improvement above the pre-declared minimum effect (only when the
frozen constraints pass), I the expected entropy reduction (bits) of H = "the true improvement
exceeds the minimum", C the normalized resource cost. Terminal actions (PROMOTE to the frozen
evaluator, PRUNE) score exactly `continue_threshold`: evidence is acquired only while it is worth
more than that. Hard budgets are feasibility constraints and are never traded against the score.

`linear_v1` is the frozen Phase 1 behaviour (one full measurement, no pairing, no pruning);
`adaptive_v1` is the Phase 2 policy. Policies are pure functions of an EvidenceState, which
makes every decision replayable offline from its DecisionTrace.
"""

from __future__ import annotations

import abc
import math

from researchloop.evidence.actions import FULL, ActionKind, ActionSpec, CostVector, EvidenceState, Observation
from researchloop.evidence.config import EvidenceConfig
from researchloop.evidence.stats import bernoulli_entropy, expected_positive, info_gain_next

TERMINAL = (ActionKind.PROMOTE, ActionKind.PRUNE)


class EvidencePolicy(abc.ABC):
    name: str = "abstract"
    paired: bool = True  # measure the reference alongside the candidate

    def __init__(self, cfg: EvidenceConfig):
        self.cfg = cfg

    @abc.abstractmethod
    def propose_actions(self, state: EvidenceState) -> list[ActionSpec]: ...

    @abc.abstractmethod
    def score(self, state: EvidenceState, action: ActionSpec) -> ActionSpec: ...

    def choose(self, state: EvidenceState, actions: list[ActionSpec]) -> ActionSpec:
        feasible = [a for a in actions if a.feasible]
        if not feasible:
            # nothing is feasible (budget): stop spending on this candidate
            return ActionSpec(action=ActionKind.PRUNE if state.full_pairs == 0 else ActionKind.PROMOTE,
                              reason="no feasible action (budget/limits)")
        # ties go to the terminal action: never spend for zero expected value
        return max(feasible, key=lambda a: ((a.score if a.score is not None else -math.inf),
                                            a.action in TERMINAL))

    def update(self, observation: Observation) -> None:
        """Learning happens from persisted in-run records (FidelityModel, harness stats), so a
        restarted runtime makes the same decisions. Kept for the contract."""
        return None

    # ------------------------------------------------------------ shared helpers
    def stats_pairs(self) -> tuple[int, int]:
        s = self.cfg.stats
        if not self.cfg.on("stats"):
            return 1, 1
        return s.min_pairs, s.max_pairs

    def promotion_pairing(self, state: EvidenceState) -> bool:
        return self.paired and self.cfg.stats.pairing == "promotion" and "L4single" in state.cost_estimates

    def single_cost(self, state: EvidenceState) -> CostVector:
        return state.cost_estimates.get("L4single") or CostVector(gpu_s=None, wall_s=None)

    def block_cost(self, state: EvidenceState, fidelity: int, blocks: int) -> CostVector:
        c = state.cost_estimates.get(f"L{fidelity}") or CostVector(gpu_s=None, wall_s=None)
        out = CostVector()
        for _ in range(blocks):
            out = out + c
        return out

    def normalize(self, state: EvidenceState, cost: CostVector) -> float:
        cc = self.cfg.cost
        total = 0.0
        for k, w in cc.weights.items():
            v = getattr(cost, k)
            if v is None:
                total += cc.unknown_penalty
                continue
            scale = state.budget_remaining.get(f"{k}_total") or cc.scales.get(k) or 1.0
            total += w * v / scale
        return total

    def opportunity(self, state: EvidenceState) -> float:
        """Score of the outside option: a fresh candidate (prior belief), with its agent overhead and
        its full-fidelity validation, under the same formula. Continuing to spend on this candidate
        must beat it."""
        sc = self.cfg.scoring
        m = state.min_effect_pct
        prior_sd = sc.prior_effect_sd_pct
        eu = expected_positive(0.0, prior_sd, m)
        lam = sc.info_gain_weight if self.cfg.on("info_gain") else 0.0
        k = self.stats_pairs()[0]
        if self.promotion_pairing(state):
            ig = info_gain_next(0.0, prior_sd, self.cfg.stats.unpaired_noise_pct, 0, m, 1)
            cost = self.single_cost(state) + state.iteration_overhead
        else:
            ig = info_gain_next(0.0, prior_sd, self.cfg.stats.prior_noise_pct, 0, m, k)
            cost = self.block_cost(state, FULL, k) + state.iteration_overhead
        c = self.normalize(state, cost) if self.cfg.on("cost") else 1.0
        return (eu + lam * ig) / (self.cfg.cost.epsilon + c)

    def feasibility(self, state: EvidenceState, a: ActionSpec) -> ActionSpec:
        if a.action in TERMINAL:
            return a
        rem = state.budget_remaining
        need = a.estimated_cost
        reserve = CostVector()
        if a.fidelity is not None and a.fidelity < FULL and state.full_pairs == 0:
            # keep enough budget for the full validation this candidate would still need
            reserve = (self.single_cost(state) if self.promotion_pairing(state)
                       else self.block_cost(state, FULL, self.stats_pairs()[0]))
        for k in ("gpu_s", "wall_s"):
            left = rem.get(k)
            if left is None:
                continue
            v = getattr(need, k)
            r = getattr(reserve, k) or 0.0
            if v is not None and v + r > left:
                return a.model_copy(update={"feasible": False, "infeasible_reason":
                                            f"{k}: needs {v:.1f}+{r:.1f} reserved, {left:.1f} left"})
        return a


class LinearV1(EvidencePolicy):
    """Frozen Phase 1: a single full-fidelity measurement, judged by the Phase 1 evaluator."""

    name = "linear_v1"
    paired = False

    def propose_actions(self, state: EvidenceState) -> list[ActionSpec]:
        if state.full_pairs == 0 and state.constraint_failure is None:
            return [ActionSpec(action=ActionKind.MEASURE, fidelity=FULL, role="runner",
                               estimated_cost=self.block_cost(state, FULL, 1),
                               reason="linear_v1: one full-fidelity measurement")]
        return [ActionSpec(action=ActionKind.PROMOTE, reason="linear_v1: hand the result to the evaluator")]

    def score(self, state: EvidenceState, action: ActionSpec) -> ActionSpec:
        return action.model_copy(update={"score": 1.0})

    def feasibility(self, state: EvidenceState, a: ActionSpec) -> ActionSpec:
        return a  # Phase 1 checks budgets between iterations, not inside one


class AdaptiveV1(EvidencePolicy):
    name = "adaptive_v1"

    def __init__(self, cfg: EvidenceConfig):
        super().__init__(cfg)
        self.paired = cfg.on("stats")

    def levels(self, state: EvidenceState) -> list[int]:
        return state.levels if self.cfg.on("fidelity") else []

    def propose_actions(self, state: EvidenceState) -> list[ActionSpec]:
        min_pairs, max_pairs = self.stats_pairs()
        acts: list[ActionSpec] = []
        promo = self.promotion_pairing(state)
        if state.constraint_failure is not None:
            if state.full_pairs == 0 and not state.screened:
                return [ActionSpec(action=ActionKind.PRUNE, reason=f"failed at low fidelity: "
                                                                    f"{state.constraint_failure}")]
            return [ActionSpec(action=ActionKind.PROMOTE, reason="full-fidelity failure: the frozen evaluator "
                                                                 "rejects it")]
        verdict = state.sequential.get("verdict")
        if state.full_pairs > 0 and (verdict in ("accept", "futile") or state.full_pairs >= max_pairs):
            return [ActionSpec(action=ActionKind.PROMOTE,
                               reason=f"sequential test verdict '{verdict}' after {state.full_pairs} pairs"
                               if verdict in ("accept", "futile") else f"max_pairs ({max_pairs}) reached")]
        if state.full_pairs and (state.confirming or state.sequential.get("needs_own_pairs")):
            return [ActionSpec(action=ActionKind.REPLICATE, fidelity=FULL, role="runner",
                               estimated_cost=self.block_cost(state, FULL, 1),
                               reason="collect another full pair for confirmation")]
        if state.full_pairs == 0 and state.screened:
            acts.append(ActionSpec(action=ActionKind.REPLICATE, fidelity=FULL, role="runner",
                                   estimated_cost=self.single_cost(state),
                                   reason="confirm with a fresh reference run (completes paired block 0)"))
            acts.append(ActionSpec(action=ActionKind.PROMOTE,
                                   reason="not worth confirming: the frozen evaluator judges the unpaired screen"))
        elif state.full_pairs == 0:
            higher_done = max(state.done_levels, default=-1)
            for lv in self.levels(state):
                if lv not in state.done_levels and lv > higher_done:
                    acts.append(ActionSpec(action=ActionKind.MEASURE, fidelity=lv, role="runner",
                                           estimated_cost=self.block_cost(state, lv, 1),
                                           required_evidence=["validation passed"],
                                           reason=f"screen at L{lv}"))
            acts.append(ActionSpec(action=ActionKind.MEASURE, fidelity=FULL, role="runner",
                                   estimated_cost=self.single_cost(state) if promo
                                   else self.block_cost(state, FULL, min_pairs),
                                   required_evidence=["validation passed"],
                                   reason="unpaired full-fidelity screen against the stored best" if promo
                                   else f"{min_pairs} paired full-fidelity block(s)" if self.paired
                                   else "one full-fidelity measurement"))
            prune_ok, why = self._prune_allowed(state)
            acts.append(ActionSpec(action=ActionKind.PRUNE, feasible=prune_ok, infeasible_reason=why,
                                   reason="low-fidelity evidence predicts the minimum effect will not be met"))
        else:
            acts.append(ActionSpec(action=ActionKind.REPLICATE, fidelity=FULL, role="runner",
                                   estimated_cost=self.block_cost(state, FULL, 1),
                                   reason=f"one more paired block (have {state.full_pairs}/{max_pairs})"))
            acts.append(ActionSpec(action=ActionKind.PROMOTE,
                                   reason="stop acquiring; the frozen evaluator and the paired test decide"))
        return acts

    def _prune_allowed(self, state: EvidenceState) -> tuple[bool, str | None]:
        hw = state.hardware_model
        if hw.get("prune_ok") and not state.audit:
            return True, None  # Phase 3: calibrated hardware-model prediction (opt-in allow_prune)
        if not state.done_levels:
            return False, "no low-fidelity evidence yet"
        fm = state.fidelity_model
        if not fm.get("calibrated"):
            return False, (f"fidelity model not calibrated ({fm.get('n_pairs', 0)} pairs, need "
                           f"{self.cfg.fidelity.min_pairs_for_model}): fixed-ladder fallback")
        if state.audit:
            return False, "selected for a selection-bias audit: measured at full fidelity regardless"
        return True, None

    def bar(self, state: EvidenceState) -> float:
        th = self.cfg.scoring.continue_threshold
        return max(th, state.opportunity) if state.opportunity is not None else th

    def score(self, state: EvidenceState, a: ActionSpec) -> ActionSpec:
        th = self.bar(state)
        b = state.belief
        m = state.min_effect_pct
        if a.action == ActionKind.PRUNE:
            # pruning is worth exactly the bar when the predicted chance of success is below the cut,
            # and never chosen otherwise
            p = b.p_improve
            ok = p < self.cfg.fidelity.prune_probability
            return a.model_copy(update={"score": th if ok else -math.inf, "uncertainty": b.sd,
                                        "reason": a.reason + f" (P(improve)={p:.3f} vs cut "
                                                             f"{self.cfg.fidelity.prune_probability})"})
        if a.action == ActionKind.PROMOTE:
            if state.full_pairs == 0 and not state.screened:
                return a.model_copy(update={"score": -math.inf, "feasible": False,
                                            "infeasible_reason": "no full-fidelity evidence: low fidelity "
                                                                 "alone can never lead to ACCEPT"})
            return a.model_copy(update={"score": th})
        eu = expected_positive(b.mean, b.sd, m)
        lam = self.cfg.scoring.info_gain_weight if self.cfg.on("info_gain") else 0.0
        if a.fidelity == FULL:
            noise = state.sequential.get("sd") or self.cfg.stats.prior_noise_pct
            k = 1 if a.action == ActionKind.REPLICATE else self.stats_pairs()[0]
            if a.action == ActionKind.MEASURE and self.promotion_pairing(state):
                noise, k = self.cfg.stats.unpaired_noise_pct, 1
            ig = info_gain_next(b.mean, b.sd, noise, b.n, m, k)
        else:
            fm = state.fidelity_model
            if not fm.get("calibrated") and not state.hardware_model.get("usable"):
                ig = None  # fixed-ladder fallback: run the ladder, which also trains the model
            else:
                # a low-fidelity block observes D through the learned map: noise = residual / |slope|
                resid = fm.get("scale") or self.cfg.fidelity.prior_noise_pct
                slope = max(abs(fm.get("slope") or 0.0), 0.1)
                ig = info_gain_next(b.mean, b.sd, resid / slope, 0, m, 1)
        cost = self.normalize(state, a.estimated_cost) if self.cfg.on("cost") else 1.0
        if ig is None:
            score = math.inf  # deterministic ladder step
            reason = a.reason + " (fixed-ladder fallback until the fidelity model is calibrated)"
        else:
            score = (eu + lam * ig) / (self.cfg.cost.epsilon + cost)
            reason = a.reason
        unknown = a.estimated_cost.unknown()
        if unknown:
            reason += f"; cost unknown for {unknown}"
        return a.model_copy(update={"expected_utility": eu, "info_gain": ig, "normalized_cost": cost,
                                    "score": score, "uncertainty": b.sd, "reason": reason})


def build_policy(cfg: EvidenceConfig, name: str | None = None) -> EvidencePolicy:
    n = name or cfg.policy
    if n == "linear_v1":
        return LinearV1(cfg)
    if n == "adaptive_v1":
        return AdaptiveV1(cfg)
    raise ValueError(f"unknown evidence policy {n!r}")


def entropy_of(p: float) -> float:
    return bernoulli_entropy(p)
