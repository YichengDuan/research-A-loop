"""M4.2 pairwise interaction of two optimizations: 2x2 factorial blocks, compatibility prechecks,
combination proposals.

For optimizations A and B on the same baseline, inputs and measurement conditions, one *block*
measures the four cells 00 (neither), 10 (A), 01 (B), 11 (both) back to back in a balanced
order. With a utility U (default: -ln latency, and only if every quality constraint passed):

    delta_AB = U11 - U10 - U01 + U00

estimated per block, then a t interval over blocks. The verdict depends on the utility scale, so
the raw latencies, per-cell medians and main effects are always reported alongside. Rules:

- every cell must come from the same scope (baseline commit, inputs/seed, device); a mismatch is a
  hard error, never "corrected";
- a block with a failed quality constraint in any cell has no utility: it is reported, not imputed;
- synergy if the CI is above 0, antagonism if below 0, additive if the CI lies inside
  +-`equivalence` (log units), otherwise inconclusive;
- the combination is recommended only when U11 is credibly the best cell, and then it must still be
  re-measured independently (`requires_retest`), never merged on prediction alone.

Only pairwise interactions are estimated here: no exponential enumeration, no fractional designs
(their aliasing would have to be stated explicitly; not needed at this scale).
"""

from __future__ import annotations

import math
import statistics
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from researchloop.evidence.stats import t_ppf

CELLS = ("00", "10", "01", "11")
# balanced orders (each cell once per position over 4 blocks; Williams design for 4 treatments)
ORDERS = [("00", "10", "11", "01"), ("10", "01", "00", "11"), ("01", "11", "10", "00"), ("11", "00", "01", "10")]


def block_order(block: int) -> tuple[str, ...]:
    return ORDERS[block % len(ORDERS)]


def utility(latency: float | None, quality_ok: bool | None, direction: str = "minimize") -> float | None:
    """U = -ln(latency) (minimize) or ln(value) (maximize); None if a quality constraint failed."""
    if latency is None or not quality_ok or latency <= 0 or not math.isfinite(latency):
        return None
    return -math.log(latency) if direction == "minimize" else math.log(latency)


class Cell(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cell: str
    block: int
    value: float | None = None  # raw objective (e.g. seconds per step)
    quality_ok: bool | None = None
    failed_constraints: list[str] = Field(default_factory=list)
    experiment_id: str | None = None
    scope: dict[str, Any] = Field(default_factory=dict)  # commit/inputs/device of this measurement


class InteractionEstimate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    a: str
    b: str
    blocks: int
    usable_blocks: int
    delta: float | None = None  # mean interaction in utility units
    ci_low: float | None = None
    ci_high: float | None = None
    se: float | None = None
    main_a: float | None = None  # mean U10 - U00
    main_b: float | None = None  # mean U01 - U00
    best_single: str | None = None  # 10 or 01, whichever has the higher mean utility
    combo_gain: float | None = None  # mean U11 - U(best single), utility units
    combo_ci: tuple[float, float] | None = None
    # the same contrast on the raw scale: (T11 - T10 - T01 + T00) / T00 in percent (0 = additive in time)
    delta_raw_pct: float | None = None
    delta_raw_ci: tuple[float, float] | None = None
    cell_utility: dict[str, float | None] = Field(default_factory=dict)
    cell_median: dict[str, float | None] = Field(default_factory=dict)  # raw objective medians
    pct_vs_00: dict[str, float | None] = Field(default_factory=dict)  # raw relative change of each cell
    additive_prediction_pct: float | None = None  # what blind addition of main effects predicts for 11
    verdict: str = "inconclusive"  # synergy | antagonism | additive | inconclusive | invalid
    quality_failures: dict[str, int] = Field(default_factory=dict)
    experiment_ids: list[str] = Field(default_factory=list)
    alpha: float = 0.05
    equivalence: float = 0.02
    note: str = ""


class ScopeMismatch(ValueError):
    pass


def check_scope(cells: list[Cell], keys: tuple[str, ...] = ("baseline_commit", "inputs", "device")) -> None:
    """All cells of one factorial must share baseline, inputs and device (no cross-scope estimates)."""
    ref: dict[str, Any] | None = None
    for c in cells:
        s = {k: c.scope.get(k) for k in keys}
        if ref is None:
            ref = s
        elif s != ref:
            bad = [k for k in keys if s[k] != ref[k]]
            raise ScopeMismatch(f"cell {c.cell}/block {c.block} differs in {', '.join(bad)}: {s} vs {ref}")


def estimate(a: str, b: str, cells: list[Cell], *, direction: str = "minimize", alpha: float = 0.05,
             equivalence: float = 0.02, check: bool = True) -> InteractionEstimate:
    if check:
        check_scope(cells)
    blocks = sorted({c.block for c in cells})
    byb: dict[int, dict[str, Cell]] = {bk: {} for bk in blocks}
    for c in cells:
        byb[c.block][c.cell] = c
    deltas, mains_a, mains_b, rows, raws = [], [], [], [], []
    us: dict[str, list[float]] = {k: [] for k in CELLS}
    raw: dict[str, list[float]] = {k: [] for k in CELLS}
    qf = {k: 0 for k in CELLS}
    for bk in blocks:
        row = byb[bk]
        u = {}
        for k in CELLS:
            c = row.get(k)
            if c is None:
                u[k] = None
                continue
            if c.value is not None:
                raw[k].append(c.value)
            if c.value is not None and not c.quality_ok:
                qf[k] += 1
            u[k] = utility(c.value, c.quality_ok, direction)
            if u[k] is not None:
                us[k].append(u[k])
        if all(u[k] is not None for k in CELLS):
            deltas.append(u["11"] - u["10"] - u["01"] + u["00"])
            mains_a.append(u["10"] - u["00"])
            mains_b.append(u["01"] - u["00"])
            rows.append(u)
            t = {k: row[k].value for k in CELLS}
            raws.append((t["11"] - t["10"] - t["01"] + t["00"]) / t["00"] * 100.0)
    est = InteractionEstimate(a=a, b=b, blocks=len(blocks), usable_blocks=len(deltas), alpha=alpha,
                              equivalence=equivalence, quality_failures={k: v for k, v in qf.items() if v},
                              experiment_ids=[c.experiment_id for c in cells if c.experiment_id])
    est.cell_utility = {k: (statistics.fmean(v) if v else None) for k, v in us.items()}
    est.cell_median = {k: (statistics.median(v) if v else None) for k, v in raw.items()}
    m00 = est.cell_median["00"]
    # pct_vs_00: positive = better (lower latency when minimizing)
    est.pct_vs_00 = {k: ((m00 - v) / m00 * 100.0 if direction == "minimize" else (v - m00) / m00 * 100.0)
                     if (m00 and v is not None) else None for k, v in est.cell_median.items()}
    if not deltas:
        est.verdict = "invalid" if any(qf.values()) else "inconclusive"
        est.note = "no block with a valid utility in all four cells"
        return est
    est.delta = statistics.fmean(deltas)
    est.main_a, est.main_b = statistics.fmean(mains_a), statistics.fmean(mains_b)
    est.additive_prediction_pct = (1 - math.exp(-(est.main_a + est.main_b))) * 100.0 if direction == "minimize" \
        else (math.exp(est.main_a + est.main_b) - 1) * 100.0
    est.best_single = "10" if est.main_a >= est.main_b else "01"
    combos = [u["11"] - u[est.best_single] for u in rows]
    est.combo_gain = statistics.fmean(combos)
    est.delta_raw_pct = statistics.fmean(raws)
    if len(deltas) < 2:
        est.note = "one usable block: no interval (need >= 2 blocks)"
        return est
    sd = statistics.stdev(deltas)
    est.se = sd / math.sqrt(len(deltas))
    tq = t_ppf(1 - alpha / 2, len(deltas) - 1)
    est.ci_low, est.ci_high = est.delta - tq * est.se, est.delta + tq * est.se
    cse = statistics.stdev(combos) / math.sqrt(len(combos))
    est.combo_ci = (est.combo_gain - tq * cse, est.combo_gain + tq * cse)
    rse = statistics.stdev(raws) / math.sqrt(len(raws))
    est.delta_raw_ci = (est.delta_raw_pct - tq * rse, est.delta_raw_pct + tq * rse)
    if est.ci_low > 0:
        est.verdict = "synergy"
    elif est.ci_high < 0:
        est.verdict = "antagonism"
    elif -equivalence <= est.ci_low and est.ci_high <= equivalence:
        est.verdict = "additive"
    else:
        est.verdict = "inconclusive"
    return est


class Precheck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    compatible: bool
    reasons: list[str] = Field(default_factory=list)
    cheap_checks: list[str] = Field(default_factory=list)  # what to verify at low cost before a factorial


def precheck(a: dict[str, Any], b: dict[str, Any]) -> Precheck:
    """Compatibility of two optimizations before any combined run.

    Each optimization is a dict with optional keys: params (tunable values), formats (data formats
    it produces/needs, e.g. {"weights": "int4"}), requires (conditions), conflicts (declared names),
    changes_shape (bool), affects (mechanisms/stages it touches)."""
    reasons, checks = [], []
    pa, pb = a.get("params") or {}, b.get("params") or {}
    for k in sorted(set(pa) & set(pb)):
        if pa[k] != pb[k]:
            reasons.append(f"both set '{k}' to different values ({pa[k]!r} vs {pb[k]!r}): not combinable")
    fa, fb = a.get("formats") or {}, b.get("formats") or {}
    for k in sorted(set(fa) & set(fb)):
        if fa[k] != fb[k]:
            reasons.append(f"format conflict on '{k}': {fa[k]} vs {fb[k]} (needs a conversion or a joint kernel)")
    if b.get("name") in (a.get("conflicts") or []) or a.get("name") in (b.get("conflicts") or []):
        reasons.append("declared conflict")
    if a.get("changes_shape") or b.get("changes_shape"):
        checks.append("shape change: verify the other optimization's kernels still apply (e.g. Tensor Core "
                      "alignment) with a static/shape check before the factorial")
    common = sorted(set(a.get("affects") or []) & set(b.get("affects") or []))
    if common:
        checks.append(f"both act on {', '.join(common)}: expect a non-additive (likely redundant) interaction")
    return Precheck(compatible=not reasons, reasons=reasons, cheap_checks=checks)


class CombinationProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    a: str
    b: str
    action: str  # merge_and_retest | keep_best_single | measure_more | review_premises | not_combinable
    best_cell: str | None = None
    predicted_pct: float | None = None
    additive_prediction_pct: float | None = None
    requires_retest: bool = False
    reason: str = ""


def propose_combination(est: InteractionEstimate, pre: Precheck | None = None) -> CombinationProposal:
    """Merge only when the combined cell is credibly better than the best single optimization (CI of
    U11 - U_best_single above 0); then the merged version must still be re-measured independently.
    If the combination is credibly not worth it (CI below the equivalence margin), keep the best
    single. Otherwise measure more. Quality failures send the pair to a premise review."""
    if pre is not None and not pre.compatible:
        return CombinationProposal(a=est.a, b=est.b, action="not_combinable", reason="; ".join(pre.reasons))
    if est.verdict == "invalid":
        return CombinationProposal(a=est.a, b=est.b, action="review_premises",
                                   reason=f"quality failures {est.quality_failures}: review premises and code "
                                          f"compatibility before combining")
    if est.delta is None or est.combo_gain is None:
        return CombinationProposal(a=est.a, b=est.b, action="measure_more", reason=est.note or "incomplete cells")
    common = dict(a=est.a, b=est.b, additive_prediction_pct=est.additive_prediction_pct)
    if est.combo_ci is None:
        return CombinationProposal(**common, action="measure_more", best_cell=est.best_single,
                                   reason="no interval yet (need >= 2 usable blocks)")
    lo, hi = est.combo_ci
    if lo > 0:
        return CombinationProposal(**common, action="merge_and_retest", best_cell="11",
                                   predicted_pct=est.pct_vs_00.get("11"), requires_retest=True,
                                   reason=f"combined beats {est.best_single} alone (U11-U{est.best_single} "
                                          f"{est.combo_gain:+.4f}, CI [{lo:+.4f}, {hi:+.4f}]); interaction "
                                          f"{est.verdict} (delta {est.delta:+.4f}); retest the merged version")
    if hi < est.equivalence:
        return CombinationProposal(**common, action="keep_best_single", best_cell=est.best_single,
                                   predicted_pct=est.pct_vs_00.get(est.best_single),
                                   reason=f"combining adds nothing credible over {est.best_single} (U11-U"
                                          f"{est.best_single} CI [{lo:+.4f}, {hi:+.4f}]); interaction "
                                          f"{est.verdict} (delta {est.delta:+.4f})")
    return CombinationProposal(**common, action="measure_more", best_cell=est.best_single,
                               reason=f"U11-U{est.best_single} CI [{lo:+.4f}, {hi:+.4f}] undecided")
