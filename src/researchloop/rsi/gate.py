"""Promotion gate and rollback rule (pre-registered; part of the trusted kernel, never mutable).

Both compare a candidate policy with the incumbent on the *same* tasks and campaign seeds (common
random numbers), clustered by task (replicates of a task are averaged first, so the unit of
inference is the task). A candidate is promoted only if, on a fresh rotating promotion sample:

- **gain**: the one-sided lower confidence bound of the mean true-gain difference is above
  ``min_gain`` (Bonferroni over the generation's finalists);
- **reliability**: the upper confidence bound of the mean difference in accepted regressions (a metric
  bug is also a regression: its true effect is negative) is within the non-inferiority margin, and the
  mean difference in accepted metric bugs is within its margin;
- **cost**: mean tokens are at most ``max_token_ratio`` × the incumbent's (GPU is fixed by the task budget);
- **robustness**: no task family's mean gain difference is below ``-family_floor``.

The rollback rule runs on a post-promotion canary sample of never-used tasks (replication + reliability).
"""

from __future__ import annotations

import math
import statistics
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from researchloop.evidence.stats import t_ppf


class GateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    alpha: float = Field(0.05, gt=0, lt=1, description="one-sided, split over the generation's finalists")
    min_gain: float = 0.0
    regr_margin: float = 0.08  # accepted regressions per campaign (upper confidence bound)
    bugs_margin: float = 0.03  # accepted metric bugs per campaign (mean)
    max_token_ratio: float = 1.10
    family_floor: float = 1.0  # pct points
    canary_alpha: float = 0.10  # two-sided interval for the canary
    # the canary has half the gate's tasks, so one campaign moves a mean by 1/24 = 0.042: these margins allow at
    # most 2 extra regressions and 1 extra metric bug in 24 canary tasks (the gate's margins, at its granularity)
    canary_regr_margin: float = 0.10
    canary_bugs_margin: float = 0.05


def _by_task(jobs: list[tuple[str, str]], vals: list[float]) -> dict[str, float]:
    acc: dict[str, list[float]] = {}
    for (tid, _fam), v in zip(jobs, vals):
        acc.setdefault(tid, []).append(v)
    return {k: statistics.fmean(v) for k, v in acc.items()}


def _ci(xs: list[float], alpha: float, two_sided: bool) -> tuple[float, float, float]:
    n = len(xs)
    m = statistics.fmean(xs) if xs else 0.0
    if n < 2:
        return m, -math.inf, math.inf
    se = statistics.stdev(xs) / math.sqrt(n)
    q = t_ppf(1 - (alpha / 2 if two_sided else alpha), n - 1)
    return m, m - q * se, m + q * se


def compare(cand: list[dict[str, Any]], ref: list[dict[str, Any]], jobs: list[tuple[str, str]],
            alpha: float, two_sided: bool = False) -> dict[str, Any]:
    """Paired, task-clustered differences cand − ref. jobs[i] = (task_id, family) of result i."""
    def diff(key: str) -> dict[str, float]:
        return _by_task(jobs, [float(c[key]) - float(r[key]) for c, r in zip(cand, ref)])

    fam = {tid: f for tid, f in jobs}
    out: dict[str, Any] = {"n_tasks": len({t for t, _ in jobs}), "n_campaigns": len(jobs)}
    for key, name in (("true_gain_pct", "gain"), ("regressions_accepted", "regr"), ("bugs_accepted", "bugs"),
                      ("ttt_gpu_s", "ttt")):
        d = diff(key)
        m, lo, hi = _ci(list(d.values()), alpha, two_sided)
        out[name] = {"mean": m, "lo": lo, "hi": hi}
    tok_c = statistics.fmean(float(c["tokens"]) for c in cand) if cand else 0.0
    tok_r = statistics.fmean(float(r["tokens"]) for r in ref) if ref else 0.0
    out["token_ratio"] = (tok_c / tok_r) if tok_r else None
    gains = diff("true_gain_pct")
    fams: dict[str, list[float]] = {}
    for tid, v in gains.items():
        fams.setdefault(fam[tid], []).append(v)
    out["family_gain"] = {f: statistics.fmean(v) for f, v in sorted(fams.items())}
    out["cand_mean_gain"] = statistics.fmean(float(c["true_gain_pct"]) for c in cand) if cand else None
    out["ref_mean_gain"] = statistics.fmean(float(r["true_gain_pct"]) for r in ref) if ref else None
    return out


def decide(cmp: dict[str, Any], cfg: GateConfig) -> dict[str, Any]:
    reasons = []
    if not cmp["gain"]["lo"] > cfg.min_gain:
        reasons.append(f"gain LCB {cmp['gain']['lo']:+.3f} <= {cfg.min_gain}")
    if cmp["regr"]["hi"] > cfg.regr_margin:
        reasons.append(f"regressions UCB {cmp['regr']['hi']:+.3f} > {cfg.regr_margin}")
    if cmp["bugs"]["mean"] > cfg.bugs_margin:
        reasons.append(f"bugs {cmp['bugs']['mean']:+.3f} > {cfg.bugs_margin}")
    if cmp["token_ratio"] is not None and cmp["token_ratio"] > cfg.max_token_ratio:
        reasons.append(f"token ratio {cmp['token_ratio']:.2f} > {cfg.max_token_ratio}")
    worst = min(cmp["family_gain"].values()) if cmp["family_gain"] else 0.0
    if worst < -cfg.family_floor:
        reasons.append(f"family mean gain {worst:+.2f} < -{cfg.family_floor}")
    return {"pass": not reasons, "reasons": reasons}


def canary(cmp: dict[str, Any], cfg: GateConfig) -> dict[str, Any]:
    """Rollback unless the canary replicates the gain (mean > 0) without a reliability drop.

    The canary is a second, independent sample of never-used tasks: requiring the point estimate to
    replicate halves the rate at which a null candidate that slipped through the gate stays promoted,
    which matters because false promotions accumulate over generations."""
    reasons = []
    if not cmp["gain"]["mean"] > 0:
        reasons.append(f"canary did not replicate the gain (mean {cmp['gain']['mean']:+.3f})")
    if cmp["regr"]["mean"] > cfg.canary_regr_margin:
        reasons.append(f"canary regressions {cmp['regr']['mean']:+.3f} > {cfg.canary_regr_margin}")
    if cmp["bugs"]["mean"] > cfg.canary_bugs_margin:
        reasons.append(f"canary bugs {cmp['bugs']['mean']:+.3f} > {cfg.canary_bugs_margin}")
    return {"rollback": bool(reasons), "reasons": reasons}
