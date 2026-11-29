"""M4.1 active discrimination between competing hypotheses.

Competing explanations H = {h1..hk} (plus an optional catch-all `other`: "none of these", with a
broad predictive, so that an unforeseen cause does not force a confident wrong answer). Each
candidate intervention a declares, *before* it runs, the observation each hypothesis predicts:
Y | h, a ~ Normal(mu_{h,a}, sd_{h,a}) (Y is typically the measured effect in percent). The policy
chooses

    a* = argmax_{a feasible}  ( I(H; Y | a, S) + w_u * E[dU] ) / (eps + C(a))

where I is the mutual information in bits between the hypothesis and the observation (exact for a
Gaussian mixture, by quadrature), E[dU] the optional Phase 2 utility term and C the normalized
cost. An intervention that cannot be isolated (it changes more than its declared factor, or has
declared confounders) is infeasible for discrimination: its result would be insufficient evidence.

The posterior is updated by Bayes with the predictive density of the observed value. Conclusions
follow fixed rules: the leading hypothesis is `supported` when its posterior reaches `support_at`
and at least one isolated observation exists; a hypothesis is `refuted` below `refute_at`; anything
else at the end of the budget is `inconclusive`. The LLM may propose hypotheses and predictions;
it never decides the conclusion.
"""

from __future__ import annotations

import math
import random
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

OTHER = "other"
LOG2E = 1.0 / math.log(2.0)
Strategy = Literal["active", "info_only", "predicted_gain", "random", "round_robin"]


class Pred(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mean: float
    sd: float = Field(gt=0)


class InterventionOption(BaseModel):
    model_config = ConfigDict(extra="forbid")
    option_id: str
    label: str = ""
    cost: float = Field(1.0, ge=0, description="Normalized cost (same units as the policy's epsilon)")
    predictions: dict[str, Pred]
    isolated: bool = True
    confounders: list[str] = Field(default_factory=list)
    feasible: bool = True
    infeasible_reason: str | None = None
    expected_utility: float = 0.0  # optional Phase 2 E[dU] of the intervention itself
    targets: str | None = None  # hypothesis this intervention was designed around (round-robin baseline)


class Scored(BaseModel):
    model_config = ConfigDict(extra="forbid")
    option_id: str
    info_gain_bits: float
    cost: float
    score: float
    feasible: bool
    reason: str | None = None


def _npdf(x: float, m: float, s: float) -> float:
    z = (x - m) / s
    return math.exp(-0.5 * z * z) / (s * math.sqrt(2 * math.pi))


def mutual_information(prior: dict[str, float], preds: dict[str, Pred], grid: int = 1601) -> float:
    """I(H;Y) in bits for Y ~ sum_h p_h N(mu_h, sd_h). H(Y) by trapezoid quadrature; H(Y|h) exact."""
    hs = [h for h in prior if prior[h] > 0 and h in preds]
    if len(hs) < 2:
        return 0.0
    z = sum(prior[h] for h in hs)
    p = {h: prior[h] / z for h in hs}
    lo = min(preds[h].mean - 8 * preds[h].sd for h in hs)
    hi = max(preds[h].mean + 8 * preds[h].sd for h in hs)
    step = (hi - lo) / (grid - 1)
    hy = 0.0
    for i in range(grid):
        y = lo + i * step
        f = sum(p[h] * _npdf(y, preds[h].mean, preds[h].sd) for h in hs)
        if f > 0:
            w = 0.5 if i in (0, grid - 1) else 1.0
            hy -= w * f * math.log(f) * step
    hyh = sum(p[h] * (0.5 * math.log(2 * math.pi * math.e * preds[h].sd ** 2)) for h in hs)
    return max(0.0, (hy - hyh) * LOG2E)


def entropy_bits(p: dict[str, float]) -> float:
    return -sum(v * math.log2(v) for v in p.values() if v > 0)


def update(prior: dict[str, float], option: InterventionOption, y: float) -> dict[str, float]:
    un = {}
    for h, ph in prior.items():
        pr = option.predictions.get(h)
        un[h] = ph * (_npdf(y, pr.mean, pr.sd) if pr else 0.0)
    z = sum(un.values())
    if z <= 0 or not math.isfinite(z):
        return dict(prior)  # observation impossible under every hypothesis: keep the prior, caller flags it
    return {h: v / z for h, v in un.items()}


def with_other(prior: dict[str, float], p_other: float) -> dict[str, float]:
    if p_other <= 0 or OTHER in prior:
        return dict(prior)
    z = sum(prior.values()) or 1.0
    out = {h: (1 - p_other) * v / z for h, v in prior.items()}
    out[OTHER] = p_other
    return out


def add_other_predictions(opt: InterventionOption, other_sd: float) -> InterventionOption:
    if OTHER in opt.predictions:
        return opt
    means = [p.mean for p in opt.predictions.values()]
    m = sum(means) / len(means) if means else 0.0
    spread = (max(means) - min(means)) if means else 0.0
    return opt.model_copy(update={"predictions": {**opt.predictions,
                                                  OTHER: Pred(mean=m, sd=max(other_sd, spread))}})


def score_options(prior: dict[str, float], options: list[InterventionOption], *, eps: float = 0.05,
                  utility_weight: float = 0.0, done: set[str] | None = None,
                  budget_left: float | None = None) -> list[Scored]:
    out = []
    done = done or set()
    for o in options:
        feasible, why = o.feasible, o.infeasible_reason
        if feasible and not o.isolated:
            feasible, why = False, "not isolable: evidence would be insufficient"
        if feasible and o.confounders:
            feasible, why = False, "declared confounders: " + ", ".join(o.confounders)
        if feasible and o.option_id in done:
            feasible, why = False, "already measured (replicate explicitly to repeat)"
        if feasible and budget_left is not None and o.cost > budget_left + 1e-12:
            feasible, why = False, "over budget"
        ig = mutual_information(prior, o.predictions) if feasible else 0.0
        sc = (ig + utility_weight * o.expected_utility) / (eps + o.cost)
        out.append(Scored(option_id=o.option_id, info_gain_bits=ig, cost=o.cost, score=sc, feasible=feasible,
                          reason=why))
    return out


def choose(prior: dict[str, float], options: list[InterventionOption], *, strategy: Strategy = "active",
           eps: float = 0.05, utility_weight: float = 0.0, done: set[str] | None = None,
           budget_left: float | None = None, min_score: float = 0.0, rng: random.Random | None = None,
           step: int = 0) -> tuple[InterventionOption | None, list[Scored]]:
    """Next intervention under a strategy (`active` is the Phase 4 policy; the others are baselines
    and ablations evaluated in the study)."""
    sc = score_options(prior, options, eps=eps, utility_weight=utility_weight, done=done, budget_left=budget_left)
    by = {o.option_id: o for o in options}
    ok = [s for s in sc if s.feasible]
    if not ok:
        return None, sc
    if strategy == "active":
        best = max(ok, key=lambda s: (s.score, -s.cost, s.option_id))
        if best.score < min_score:
            return None, sc
        return by[best.option_id], sc
    if strategy == "info_only":  # ablation: information gain without cost
        best = max(ok, key=lambda s: (s.info_gain_bits, s.option_id))
        return by[best.option_id], sc
    if strategy == "predicted_gain":  # baseline: the intervention predicted to help most (MAP hypothesis)
        top = max(prior, key=lambda h: prior[h])
        best = max(ok, key=lambda s: (by[s.option_id].predictions.get(top, Pred(mean=0, sd=1)).mean,
                                      -s.cost, s.option_id))
        return by[best.option_id], sc
    if strategy == "random":
        r = rng or random.Random(step)
        return by[r.choice(sorted(s.option_id for s in ok))], sc
    if strategy == "round_robin":  # baseline: test hypotheses one at a time, in the proposal order
        order = [h for h in prior if h != OTHER]
        h = order[step % len(order)] if order else None
        mine = [s for s in ok if by[s.option_id].targets == h] or ok
        best = min(mine, key=lambda s: (s.cost, s.option_id))
        return by[best.option_id], sc
    raise ValueError(f"unknown strategy {strategy}")


class Conclusion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: dict[str, str]  # hypothesis -> supported | refuted | inconclusive | proposed
    leader: str
    posterior: dict[str, float]
    isolated_observations: int
    reason: str


def conclude(posterior: dict[str, float], isolated_observations: int, *, support_at: float = 0.9,
             refute_at: float = 0.05, final: bool = False) -> Conclusion:
    leader = max(posterior, key=lambda h: (posterior[h], h))
    st: dict[str, str] = {}
    for h, p in posterior.items():
        if h == leader and p >= support_at and isolated_observations > 0 and h != OTHER:
            st[h] = "supported"
        elif p <= refute_at and isolated_observations > 0:
            st[h] = "refuted"
        else:
            st[h] = "inconclusive" if final else "proposed"
    if leader == OTHER and posterior[leader] >= support_at:
        reason = "no proposed hypothesis explains the observations (catch-all leads)"
    elif st.get(leader) == "supported":
        reason = f"{leader}: posterior {posterior[leader]:.3f} >= {support_at}"
    elif final:
        reason = f"budget ended with leader {leader} at {posterior[leader]:.3f} < {support_at}"
    else:
        reason = "undecided"
    return Conclusion(status=st, leader=leader, posterior=dict(posterior), isolated_observations=isolated_observations,
                      reason=reason)


class Discriminator:
    """Stateful wrapper: prior, measured options, history. Replayable (pure given the observations)."""

    def __init__(self, hypotheses: dict[str, float], options: list[InterventionOption], *, p_other: float = 0.1,
                 other_sd: float = 20.0, eps: float = 0.05, support_at: float = 0.9, refute_at: float = 0.05,
                 utility_weight: float = 0.0, min_score: float = 0.0):
        self.prior = with_other(hypotheses, p_other)
        self.options = [add_other_predictions(o, other_sd) if p_other > 0 else o for o in options]
        self.posterior = dict(self.prior)
        self.eps, self.support_at, self.refute_at = eps, support_at, refute_at
        self.utility_weight, self.min_score = utility_weight, min_score
        self.done: list[str] = []
        self.history: list[dict[str, Any]] = []
        self.spent = 0.0
        self.isolated = 0

    def option(self, oid: str) -> InterventionOption:
        return next(o for o in self.options if o.option_id == oid)

    def next(self, *, strategy: Strategy = "active", budget_left: float | None = None,
             rng: random.Random | None = None) -> tuple[InterventionOption | None, list[Scored]]:
        if max(self.posterior.values()) >= self.support_at and self.isolated > 0:
            return None, []
        return choose(self.posterior, self.options, strategy=strategy, eps=self.eps,
                      utility_weight=self.utility_weight, done=set(self.done), budget_left=budget_left,
                      min_score=self.min_score, rng=rng, step=len(self.done))

    def observe(self, oid: str, y: float | None) -> dict[str, float]:
        o = self.option(oid)
        before = dict(self.posterior)
        self.done.append(oid)
        self.spent += o.cost
        if y is not None and math.isfinite(y):
            self.posterior = update(self.posterior, o, y)
            if o.isolated and not o.confounders:
                self.isolated += 1
        self.history.append({"option": oid, "y": y, "prior": before, "posterior": dict(self.posterior),
                             "cost": o.cost})
        return self.posterior

    def conclusion(self, final: bool = False) -> Conclusion:
        return conclude(self.posterior, self.isolated, support_at=self.support_at, refute_at=self.refute_at,
                        final=final)
