"""M4.3 graph-driven search: choose the next research action from candidates that carry a mechanism,
evidence, cost and preconditions, instead of a bare natural-language prompt.

The search unit is a `SearchCandidate`: one intervention, the mechanism it acts on, the conditions
it requires, a predicted effect (with uncertainty), a cost and a risk. Beliefs kept per run:

- mechanism shares: posterior mean and uncertainty of each mechanism's share of the current
  objective (from a hardware-model prior when available, profiles, and accepted measurements);
  accepting an optimization shrinks its mechanism's share (Amdahl), so the next candidate on an
  already-relieved mechanism is expected to gain less (bottleneck migration);
- conditions: a Beta belief that a candidate requiring condition c meets it. After a *shared*
  failure the belief drops, and the next candidate requiring c gets a cheap precheck first, not a
  blanket ban (a ban would falsely prune the variants for which c holds);
- what was already tried (intervention keys), so a rephrased duplicate is never re-measured.

Score of measuring candidate x:

    ( E[(D_x - min)^+] * P(conditions hold) + lambda * I_x + nu * novelty_x - rho * risk_x ) / (eps + C_x)

where D_x = share_m * (1 - keep_x) * 100 is the predicted effect in percent, I_x the expected
entropy reduction (bits) about "is m the dominant mechanism", and novelty favors mechanisms not yet
explored. A diagnosis (profile) action competes with the same formula on its information gain. A
mechanism is not selected more than `max_streak` times in a row unless it is credibly dominant,
which keeps a diverse frontier instead of converging early on one mechanism.
"""

from __future__ import annotations

import math
import random
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from researchloop.evidence.stats import expected_positive


_PDOM_CACHE: dict[tuple, dict[str, float]] = {}


class SearchCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cand_id: str
    key: str  # intervention identity (duplicates share a key)
    mechanism: str
    keep: float = Field(description="Predicted fraction of the mechanism's time that remains (0..1)")
    keep_sd: float = 0.15
    requires: list[str] = Field(default_factory=list)
    cost: float = 1.0
    risk: float = 0.0  # prior probability of failing for reasons other than conditions


class SearchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    min_effect_pct: float = 1.0
    info_weight: float = 4.0  # lambda (pct points per bit)
    novelty_weight: float = 0.5  # nu
    risk_weight: float = 2.0  # rho
    eps: float = 0.05
    max_streak: int = 2
    dominant_at: float = 0.6  # a mechanism this likely dominant may be selected without a streak cap
    precheck_cost: float = 0.2
    precheck_below: float = 0.6  # precheck a condition whose belief is below this
    profile_cost: float = 0.3
    max_profiles: int = 2
    condition_prior: tuple[float, float] = (3.0, 1.0)  # Beta prior that a requiring candidate meets c
    # mechanism switches (ablations)
    use_mechanism: bool = True
    use_info_gain: bool = True
    use_interaction: bool = True  # Amdahl share updates after accepts (bottleneck migration)
    use_conditions: bool = True
    dedup: bool = True
    ban_on_shared_failure: bool = False  # strawman: ban every candidate needing a failed condition


class Beliefs(BaseModel):
    """Per-run search beliefs (persistable; no cross-run memory)."""

    model_config = ConfigDict(extra="forbid")
    share_mean: dict[str, float]
    share_conc: float = 4.0  # Dirichlet-like concentration (higher = more certain)
    cond_ab: dict[str, tuple[float, float]] = Field(default_factory=dict)
    cond_known: dict[str, dict[str, bool]] = Field(default_factory=dict)  # cand_id -> {cond: holds}
    tried: dict[str, float | None] = Field(default_factory=dict)  # key -> measured gain pct (None = failed)
    streak_mech: str | None = None
    streak: int = 0
    mech_tests: dict[str, int] = Field(default_factory=dict)
    profiles: int = 0
    banned: list[str] = Field(default_factory=list)

    @classmethod
    def uniform(cls, mechanisms: list[str], conc: float = 2.0) -> "Beliefs":
        return cls(share_mean={m: 1.0 / len(mechanisms) for m in mechanisms}, share_conc=conc)

    @classmethod
    def from_prior(cls, shares: dict[str, float], conc: float = 2.0) -> "Beliefs":
        z = sum(shares.values()) or 1.0
        return cls(share_mean={m: v / z for m, v in shares.items()}, share_conc=conc)

    def share_sd(self, m: str) -> float:
        p = self.share_mean[m]
        return math.sqrt(max(p * (1 - p), 1e-9) / (self.share_conc + 1))

    def p_dominant(self, samples: int = 300) -> dict[str, float]:
        """P(mechanism m has the largest share) under a Dirichlet(conc * mean) belief, by deterministic
        Monte Carlo (same belief -> same answer, so decisions replay)."""
        ms = sorted(self.share_mean)
        key = tuple(round(self.share_mean[m], 6) for m in ms) + (round(self.share_conc, 6), samples)
        hit = _PDOM_CACHE.get(key)
        if hit is not None:
            return dict(hit)
        r = random.Random(hash(key) & 0xFFFFFFFF)
        wins = {m: 0 for m in ms}
        alpha = {m: max(1e-3, self.share_mean[m] * self.share_conc) for m in ms}
        for _ in range(samples):
            draw = {m: r.gammavariate(alpha[m], 1.0) for m in ms}
            wins[max(ms, key=lambda m: draw[m])] += 1
        out = {m: wins[m] / samples for m in ms}
        if len(_PDOM_CACHE) > 50000:
            _PDOM_CACHE.clear()
        _PDOM_CACHE[key] = out
        return dict(out)

    def cond_p(self, c: str, prior: tuple[float, float]) -> float:
        a, b = self.cond_ab.get(c, prior)
        return a / (a + b)


def _entropy(p: dict[str, float]) -> float:
    return -sum(v * math.log2(v) for v in p.values() if v > 0)


def predicted_effect(c: SearchCandidate, b: Beliefs, cfg: SearchConfig) -> tuple[float, float]:
    """Mean and sd (pct points) of the candidate's effect on the current objective."""
    share = b.share_mean[c.mechanism] if cfg.use_mechanism else 1.0 / len(b.share_mean)
    s_sd = b.share_sd(c.mechanism) if cfg.use_mechanism else 0.5 / len(b.share_mean)
    gain = share * (1 - c.keep) * 100.0
    sd = math.sqrt((s_sd * (1 - c.keep) * 100) ** 2 + (share * c.keep_sd * 100) ** 2) + 1e-6
    return gain, sd


def p_conditions(c: SearchCandidate, b: Beliefs, cfg: SearchConfig) -> float:
    if not cfg.use_conditions:
        return 1.0
    p = 1.0
    known = b.cond_known.get(c.cand_id, {})
    for cond in c.requires:
        if cond in known:
            p *= 1.0 if known[cond] else 0.0
        else:
            p *= b.cond_p(cond, cfg.condition_prior)
    return p


def info_gain_measure(c: SearchCandidate, b: Beliefs) -> float:
    """Expected reduction (bits) of the 'which mechanism dominates' entropy from measuring c: a
    measured effect pins c's mechanism share, approximated as raising that mechanism's concentration."""
    p0 = b.p_dominant()
    h0 = _entropy(p0)
    nb = b.model_copy(update={"share_conc": b.share_conc + 1.5})
    return max(0.0, (h0 - _entropy(nb.p_dominant())) * 0.5)


def info_gain_profile(b: Beliefs) -> float:
    p0 = b.p_dominant()
    nb = b.model_copy(update={"share_conc": b.share_conc * 2.5 + 4})
    return max(0.0, _entropy(p0) - _entropy(nb.p_dominant()))


def score_candidates(cands: list[SearchCandidate], b: Beliefs, cfg: SearchConfig,
                     budget_left: float) -> list[dict[str, Any]]:
    out = []
    pdom = b.p_dominant()
    for c in cands:
        row: dict[str, Any] = {"cand_id": c.cand_id, "action": "measure", "mechanism": c.mechanism,
                               "cost": c.cost, "feasible": True, "reason": None}
        if cfg.dedup and c.key in b.tried:
            row.update(feasible=False, reason="duplicate of an intervention already measured")
        elif c.cand_id in b.banned:
            row.update(feasible=False, reason="banned after a shared condition failure")
        elif c.cost > budget_left + 1e-12:
            row.update(feasible=False, reason="over budget")
        mean, sd = predicted_effect(c, b, cfg)
        pc = p_conditions(c, b, cfg)
        eg = expected_positive(mean - cfg.min_effect_pct, sd) * pc
        ig = info_gain_measure(c, b) if cfg.use_info_gain and cfg.use_mechanism else 0.0
        n_m = b.mech_tests.get(c.mechanism, 0)
        nov = 1.0 / (1.0 + n_m) if cfg.use_mechanism else 0.0
        sc = (eg + cfg.info_weight * ig + cfg.novelty_weight * nov - cfg.risk_weight * c.risk) / (cfg.eps + c.cost)
        if row["feasible"] and cfg.use_mechanism and b.streak_mech == c.mechanism and b.streak >= cfg.max_streak \
                and pdom.get(c.mechanism, 0) < cfg.dominant_at:
            row.update(feasible=False, reason=f"diversity: {b.streak} in a row on {c.mechanism}")
        row.update(pred_mean=mean, pred_sd=sd, p_conditions=pc, expected_gain=eg, info_gain=ig, novelty=nov,
                   score=sc)
        # a condition we doubt is cheaper to check than to discover by failing
        if row["feasible"] and cfg.use_conditions:
            known = b.cond_known.get(c.cand_id, {})
            doubt = [cond for cond in c.requires if cond not in known
                     and b.cond_p(cond, cfg.condition_prior) < cfg.precheck_below]
            if doubt and cfg.precheck_cost <= budget_left:
                pre_sc = (expected_positive(mean - cfg.min_effect_pct, sd) * 0.5) / (cfg.eps + cfg.precheck_cost)
                out.append({"cand_id": c.cand_id, "action": "precheck", "condition": doubt[0],
                            "mechanism": c.mechanism, "cost": cfg.precheck_cost, "feasible": True,
                            "reason": f"belief {b.cond_p(doubt[0], cfg.condition_prior):.2f} that "
                                      f"'{doubt[0]}' holds", "score": pre_sc})
                row.update(feasible=False, reason=f"precheck '{doubt[0]}' first")
        out.append(row)
    if cfg.use_info_gain and cfg.use_mechanism and b.profiles < cfg.max_profiles and cfg.profile_cost <= budget_left:
        ig = info_gain_profile(b)
        out.append({"cand_id": None, "action": "profile", "cost": cfg.profile_cost, "feasible": True,
                    "info_gain": ig, "score": cfg.info_weight * ig / (cfg.eps + cfg.profile_cost),
                    "reason": "diagnose where time goes"})
    return out


def select(cands: list[SearchCandidate], b: Beliefs, cfg: SearchConfig, budget_left: float) -> dict[str, Any] | None:
    rows = score_candidates(cands, b, cfg, budget_left)
    ok = [r for r in rows if r["feasible"]]
    if not ok:
        return None
    return min(ok, key=lambda r: (-r["score"], r["cost"], str(r.get("cand_id"))))


# ---------------------------------------------------------------------- belief updates
def observe_profile(b: Beliefs, observed_shares: dict[str, float], weight: float = 8.0) -> Beliefs:
    z = sum(observed_shares.values()) or 1.0
    obs = {m: observed_shares.get(m, 0.0) / z for m in b.share_mean}
    tot = b.share_conc + weight
    mean = {m: (b.share_mean[m] * b.share_conc + obs[m] * weight) / tot for m in b.share_mean}
    return b.model_copy(update={"share_mean": mean, "share_conc": tot, "profiles": b.profiles + 1})


def observe_measure(b: Beliefs, c: SearchCandidate, gain_pct: float | None, accepted: bool, cfg: SearchConfig,
                    failed_conditions: list[str] | None = None) -> Beliefs:
    """Update after measuring candidate c on top of the current accepted set."""
    b = b.model_copy(deep=True)
    b.tried[c.key] = gain_pct
    b.mech_tests[c.mechanism] = b.mech_tests.get(c.mechanism, 0) + 1
    if b.streak_mech == c.mechanism:
        b.streak += 1
    else:
        b.streak_mech, b.streak = c.mechanism, 1
    a0, b0 = cfg.condition_prior
    for cond in c.requires:
        a, bb = b.cond_ab.get(cond, (a0, b0))
        if failed_conditions and cond in failed_conditions:
            b.cond_ab[cond] = (a, bb + 1.0)
            b.cond_known.setdefault(c.cand_id, {})[cond] = False
        elif gain_pct is not None:
            b.cond_ab[cond] = (a + 1.0, bb)
            b.cond_known.setdefault(c.cand_id, {})[cond] = True
    if gain_pct is not None and cfg.use_mechanism:
        # the measured effect pins this mechanism's current share: share ~= gain / (1 - keep)
        implied = min(0.95, max(0.0, gain_pct / 100.0 / max(1e-3, 1 - c.keep)))
        w = 1.5
        old = b.share_mean[c.mechanism]
        new = (old * b.share_conc + implied * w) / (b.share_conc + w)
        rest = 1 - old
        b.share_mean = {m: (new if m == c.mechanism else (v / rest * (1 - new) if rest > 0 else v))
                        for m, v in b.share_mean.items()}
        b.share_conc += w
    if accepted and gain_pct is not None and cfg.use_interaction and cfg.use_mechanism:
        # Amdahl: the accepted change removes part of this mechanism's time; renormalize shares
        g = gain_pct / 100.0
        t = dict(b.share_mean)
        t[c.mechanism] = max(0.0, t[c.mechanism] - g)
        z = sum(t.values()) or 1.0
        b.share_mean = {m: v / z for m, v in t.items()}
    if failed_conditions and cfg.ban_on_shared_failure:
        b.banned = sorted(set(b.banned) | {f"cond:{fc}" for fc in failed_conditions})
    return b


def observe_precheck(b: Beliefs, cand_id: str, cond: str, holds: bool, cfg: SearchConfig) -> Beliefs:
    b = b.model_copy(deep=True)
    b.cond_known.setdefault(cand_id, {})[cond] = holds
    a, bb = b.cond_ab.get(cond, cfg.condition_prior)
    b.cond_ab[cond] = (a + 1.0, bb) if holds else (a, bb + 1.0)
    return b


def apply_bans(cands: list[SearchCandidate], b: Beliefs) -> Beliefs:
    """Strawman ablation: translate condition bans into candidate bans (false-pruning measurement)."""
    conds = {x[5:] for x in b.banned if x.startswith("cond:")}
    if not conds:
        return b
    ids = [c.cand_id for c in cands if set(c.requires) & conds]
    return b.model_copy(update={"banned": sorted(set(b.banned) | set(ids))})
