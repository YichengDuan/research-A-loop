"""Benchmark metrics (roadmap 07, "公平比较").

Two budget views, both computed from the same records:

1. **Fixed budget.** The best verifiable utility at a budget: the anytime curve u(b) (utility of the last
   change made with at most b spent), its normalized area (AUC: mean utility over [0, B]), the final value,
   and a budget sweep (separate campaigns at several budgets, because a policy may plan by its budget).
2. **Fixed target.** Resource spent until the utility first reaches the target. A campaign that never reaches it
   is *right-censored* at its budget and stays in the sample: Kaplan-Meier for the distribution, the
   restricted mean (RMST) for the mean. ``naive_mean_reached`` (drop the censored ones) is provided only to
   measure how much that common shortcut biases a comparison.

Multi-resource trade-offs are reported as a Pareto front; a composite score is computed only from weights and a
normalization declared in advance, and always next to the raw metrics.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

Curve = Sequence[tuple[float, float]]


def utility_at(curve: Curve, budget: float, start: float = 0.0) -> float:
    """Utility of the last change made with at most ``budget`` spent (a step function; ``start`` before any)."""
    u = start
    for c, v in curve:
        if c <= budget + 1e-12:
            u = v
        else:
            break
    return u


def auc(curve: Curve, budget: float, start: float = 0.0) -> float:
    """Normalized area under the anytime curve on [0, budget]: the mean utility over the budget."""
    if budget <= 0:
        return start
    area, last_c, last_u = 0.0, 0.0, start
    for c, v in curve:
        if c >= budget:
            break
        c = max(c, 0.0)
        area += last_u * (c - last_c)
        last_c, last_u = c, v
    area += last_u * (budget - last_c)
    return area / budget


def time_to_target(curve: Curve, target: float, budget: float) -> tuple[float, bool]:
    """(resource spent when the utility first reaches ``target``, reached?); censored at ``budget``."""
    for c, v in curve:
        if c > budget + 1e-12:
            break
        if v >= target - 1e-12:
            return float(c), True
    return float(budget), False


def kaplan_meier(times: Sequence[float], events: Sequence[bool]) -> list[tuple[float, float]]:
    """Survival S(t) = P(target not reached by t), as (t, S) steps at each event time."""
    data = sorted(zip(times, events), key=lambda x: (x[0], not x[1]))
    n = len(data)
    s, out, i = 1.0, [(0.0, 1.0)], 0
    while i < n:
        t = data[i][0]
        d = sum(1 for tt, e in data if tt == t and e)
        at_risk = n - i
        if d:
            s *= 1 - d / at_risk
            out.append((t, s))
        i += sum(1 for tt, _ in data if tt == t)
    return out


def km_quantile(times: Sequence[float], events: Sequence[bool], q: float = 0.5) -> float | None:
    """Smallest t with P(reached by t) >= q (None if never reached: the quantile is censored)."""
    for t, s in kaplan_meier(times, events):
        if 1 - s >= q - 1e-12:
            return t
    return None


def rmst(times: Sequence[float], events: Sequence[bool], tau: float) -> float:
    """Restricted mean time-to-target up to ``tau`` (area under the KM survival curve)."""
    steps = kaplan_meier(times, events)
    area, last_t, last_s = 0.0, 0.0, 1.0
    for t, s in steps[1:]:
        if t >= tau:
            break
        area += last_s * (t - last_t)
        last_t, last_s = t, s
    return area + last_s * (tau - last_t)


def naive_mean_reached(times: Sequence[float], events: Sequence[bool]) -> float | None:
    """Mean over campaigns that reached the target only. Biased (survivorship); for comparison only."""
    xs = [t for t, e in zip(times, events) if e]
    return sum(xs) / len(xs) if xs else None


def ttt_summary(records: Sequence[Any], normalize: bool = True) -> dict[str, Any]:
    """Time-to-target over records (each with .curve, .target, .budget). With ``normalize`` the time is a fraction
    of the campaign's own budget, so tasks with different budgets can be pooled (tau = 1)."""
    ts, es = [], []
    for r in records:
        t, e = time_to_target(r.curve, r.target, r.budget)
        ts.append(t / r.budget if normalize and r.budget else t)
        es.append(e)
    tau = 1.0 if normalize else max((r.budget for r in records), default=0.0)
    return {"n": len(ts), "reached": sum(es) / len(es) if es else None,
            "rmst": rmst(ts, es, tau) if ts else None, "km_median": km_quantile(ts, es, 0.5),
            "naive_mean_reached": naive_mean_reached(ts, es)}


# --------------------------------------------------------------------------------------------- Pareto
def dominates(a: dict[str, float], b: dict[str, float], senses: dict[str, str]) -> bool:
    better = False
    for k, s in senses.items():
        x, y = a[k], b[k]
        if s == "max":
            if x < y:
                return False
            better |= x > y
        else:
            if x > y:
                return False
            better |= x < y
    return better


def pareto_front(points: dict[str, dict[str, float]], senses: dict[str, str]) -> list[str]:
    """Names of the non-dominated points. ``senses``: metric -> 'max' | 'min'. Points with a missing metric
    (None/NaN) cannot be compared and are left out."""
    ok = {n: p for n, p in points.items() if all(p.get(k) is not None and not math.isnan(p[k]) for k in senses)}
    return sorted(n for n, p in ok.items() if not any(dominates(q, p, senses) for m, q in ok.items() if m != n))


def composite(points: dict[str, dict[str, float]], weights: dict[str, float], senses: dict[str, str],
              reference: str) -> dict[str, float]:
    """Pre-declared composite: sum_k w_k * signed relative change vs the reference point, in percent.
    A missing metric makes the composite missing (None) rather than silently dropping a term."""
    ref = points[reference]
    out: dict[str, float] = {}
    for n, p in points.items():
        tot = 0.0
        for k, w in weights.items():
            if p.get(k) is None or ref.get(k) is None:
                tot = float("nan")
                break
            base = abs(ref[k]) if ref[k] else 1.0
            d = (p[k] - ref[k]) / base * 100.0
            tot += w * (d if senses[k] == "max" else -d)
        out[n] = tot
    return out
