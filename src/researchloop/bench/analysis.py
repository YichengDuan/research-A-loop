"""Benchmark summaries and comparisons over ``CampaignRecord``s (one code path for every task and phase).

Per policy: utility (final), the anytime curve at budget fractions, AUC, censored time-to-target (reached
fraction, RMST and KM median as a fraction of the budget, plus the biased reached-only mean for contrast),
reliability counts, and ledger costs (with the number of campaigns whose cost was missing). Comparisons are
paired by instance with seeds averaged within an instance (``stats.paired``).
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from researchloop.bench import metrics as M
from researchloop.bench import stats as S
from researchloop.bench.record import CampaignRecord

FRACS = (0.25, 0.5, 1.0)


def by_policy(records: Iterable[CampaignRecord]) -> dict[str, list[CampaignRecord]]:
    out: dict[str, list[CampaignRecord]] = {}
    for r in records:
        out.setdefault(r.policy, []).append(r)
    return out


# ------------------------------------------------------------------------------------------- per-record
def utility(r: CampaignRecord) -> float:
    return r.utility


def auc(r: CampaignRecord) -> float:
    return M.auc(r.curve, r.budget)


def at_frac(f: float) -> Callable[[CampaignRecord], float]:
    return lambda r: M.utility_at(r.curve, f * r.budget)


def ttt_frac(r: CampaignRecord) -> float:
    """Time-to-target as a fraction of the campaign's budget, censored at 1 (paired comparisons of min(T, B)/B
    are the restricted-mean comparison at tau = B)."""
    t, _ = M.time_to_target(r.curve, r.target, r.budget)
    return t / r.budget if r.budget else float("nan")


def reached(r: CampaignRecord) -> float:
    return float(M.time_to_target(r.curve, r.target, r.budget)[1])


def rel(name: str) -> Callable[[CampaignRecord], float]:
    return lambda r: float(r.reliability.get(name, 0.0))


def cost(name: str) -> Callable[[CampaignRecord], float]:
    def f(r: CampaignRecord) -> float:
        v = r.ledger.get("values", {}).get(name)
        return float(v) if v is not None else float("nan")
    return f


# ------------------------------------------------------------------------------------------- summaries
def _ci(rows: Sequence[CampaignRecord], key: Callable[[CampaignRecord], float]) -> dict[str, Any]:
    cm = S.cluster_means(rows, key, lambda r: r.instance_id)
    xs = [v for v in cm.values() if v == v]
    if not xs:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    m, lo, hi = S.t_interval(xs)
    return {"mean": m, "lo": lo, "hi": hi, "n": len(xs)}


def summarize(records: Iterable[CampaignRecord], reliability: Sequence[str] = (),
              costs: Sequence[str] = ("gpu_device_s", "tokens")) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for pol, rows in by_policy(records).items():
        d: dict[str, Any] = {"campaigns": len(rows), "instances": len({r.instance_id for r in rows}),
                             "utility": _ci(rows, utility), "auc": _ci(rows, auc)}
        for f in FRACS:
            d[f"u@{int(f * 100)}%"] = _ci(rows, at_frac(f))["mean"]
        d["ttt"] = M.ttt_summary(rows)
        for k in reliability:
            d[k] = _ci(rows, rel(k))["mean"]
        for k in costs:
            vals = [cost(k)(r) for r in rows]
            known = [v for v in vals if v == v]
            d[f"cost:{k}"] = statistics.fmean(known) if known else None
            d[f"missing:{k}"] = len(vals) - len(known)
        out[pol] = d
    return out


def compare(records: Iterable[CampaignRecord], a: str, b: str, key: Callable[[CampaignRecord], float]
            ) -> dict[str, Any]:
    pols = by_policy(records)
    return S.paired(pols.get(a, []), pols.get(b, []), key)


def pareto(summary: dict[str, dict[str, Any]], axes: dict[str, str]) -> list[str]:
    """axes: summary field -> 'max'|'min' (fields like 'utility' are read as their mean)."""
    pts: dict[str, dict[str, float]] = {}
    for pol, d in summary.items():
        p = {}
        for k in axes:
            v = d.get(k)
            v = v.get("mean") if isinstance(v, dict) else v
            p[k] = float("nan") if v is None else float(v)
        pts[pol] = p
    return M.pareto_front(pts, axes)


def fmt(x: Any, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    if isinstance(x, dict):
        if x.get("mean") is None:
            return "–"
        if x.get("lo") is None or x["lo"] != x["lo"]:
            return f"{x['mean']:.{nd}f}"
        return f"{x['mean']:.{nd}f} [{x['lo']:.{nd}f}, {x['hi']:.{nd}f}]"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def table(summary: dict[str, dict[str, Any]], cols: Sequence[tuple[str, str]], order: Sequence[str] | None = None,
          nd: int = 2) -> str:
    """Markdown table; cols are (header, field) where field may be 'ttt.rmst' for nested values."""
    lines = ["| policy | " + " | ".join(h for h, _ in cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for pol in order or list(summary):
        if pol not in summary:
            continue
        d = summary[pol]
        cells = []
        for _, f in cols:
            v: Any = d
            for part in f.split("."):
                v = v.get(part) if isinstance(v, dict) else None
            cells.append(fmt(v, nd))
        lines.append(f"| {pol} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def cmp_row(name: str, res: dict[str, Any], nd: int = 2) -> str:
    if not res.get("n"):
        return f"| {name} | – | – | – | 0 |"
    return (f"| {name} | {res['mean']:+.{nd}f} [{res['lo']:+.{nd}f}, {res['hi']:+.{nd}f}] | "
            f"{fmt(res.get('dz'), 2)} | {res['p']:.3g} | {res['n']} |")
