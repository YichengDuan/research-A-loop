"""Paired, task-clustered statistics for benchmark comparisons (roadmap 07, "统计与复现").

The unit of a claim is the task instance: several seeds on one instance are averaged first, so seeds never
masquerade as independent tasks. Two policies are compared only on the instances both ran (paired). Reported:
the mean difference with a t-interval and a cluster-bootstrap interval, the two-sided p-value, the paired
effect size d_z, and the number of instances. A family of comparisons is corrected with Holm's step-down
procedure. Sequential designs declare their looks in advance and split alpha over them (Bonferroni over looks,
as in the Phase 2 runtime). ``sample_size`` turns a pilot's paired SD into the number of instances needed.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Callable, Sequence
from statistics import NormalDist
from typing import Any

from researchloop.evidence.stats import t_cdf, t_ppf

_N = NormalDist()


def cluster_means(rows: Sequence[Any], key: Callable[[Any], float],
                  cluster: Callable[[Any], str]) -> dict[str, float]:
    acc: dict[str, list[float]] = {}
    for r in rows:
        acc.setdefault(cluster(r), []).append(key(r))
    return {c: statistics.fmean(v) for c, v in acc.items()}


def t_interval(xs: Sequence[float], conf: float = 0.95) -> tuple[float, float, float]:
    m = statistics.fmean(xs)
    if len(xs) < 2:
        return m, float("nan"), float("nan")
    se = statistics.stdev(xs) / math.sqrt(len(xs))
    if se == 0:
        return m, m, m
    q = t_ppf(1 - (1 - conf) / 2, len(xs) - 1)
    return m, m - q * se, m + q * se


def bootstrap_interval(xs: Sequence[float], conf: float = 0.95, n: int = 4000, seed: int = 7) -> tuple[float, float]:
    if len(xs) < 2:
        return float("nan"), float("nan")
    r = random.Random(seed)
    k = len(xs)
    ms = sorted(statistics.fmean(xs[r.randrange(k)] for _ in range(k)) for _ in range(n))
    lo = ms[int((1 - conf) / 2 * n)]
    hi = ms[min(n - 1, int((1 + conf) / 2 * n))]
    return lo, hi


def p_two_sided(xs: Sequence[float]) -> float:
    if len(xs) < 2:
        return float("nan")
    sd = statistics.stdev(xs)
    m = statistics.fmean(xs)
    if sd == 0:
        return 1.0 if m == 0 else 0.0
    t = m / (sd / math.sqrt(len(xs)))
    return 2 * (1 - t_cdf(abs(t), len(xs) - 1))


def describe(diffs: Sequence[float], conf: float = 0.95) -> dict[str, Any]:
    """Summary of per-instance paired differences."""
    diffs = list(diffs)
    if not diffs:
        return {"n": 0, "mean": None, "lo": None, "hi": None, "boot_lo": None, "boot_hi": None, "p": None,
                "dz": None}
    m, lo, hi = t_interval(diffs, conf)
    blo, bhi = bootstrap_interval(diffs, conf)
    sd = statistics.stdev(diffs) if len(diffs) > 1 else float("nan")
    return {"n": len(diffs), "mean": m, "lo": lo, "hi": hi, "boot_lo": blo, "boot_hi": bhi,
            "p": p_two_sided(diffs), "sd": sd, "dz": (m / sd) if sd and not math.isnan(sd) else None}


def paired(a_rows: Sequence[Any], b_rows: Sequence[Any], key: Callable[[Any], float],
           cluster: Callable[[Any], str] = lambda r: r.instance_id, conf: float = 0.95) -> dict[str, Any]:
    """a - b on the instances both ran, seeds averaged within an instance first."""
    ma, mb = cluster_means(a_rows, key, cluster), cluster_means(b_rows, key, cluster)
    common = sorted(set(ma) & set(mb))
    out = describe([ma[c] - mb[c] for c in common], conf)
    out["a_mean"] = statistics.fmean(ma[c] for c in common) if common else None
    out["b_mean"] = statistics.fmean(mb[c] for c in common) if common else None
    out["unpaired_dropped"] = len(set(ma) ^ set(mb))
    return out


def holm(pvalues: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Holm step-down: adjusted p-values and reject flags for a family of tests (NaN p never rejects)."""
    items = sorted(((p if p == p else 1.0), k) for k, p in pvalues.items())
    m = len(items)
    out: dict[str, dict[str, Any]] = {}
    running, stop = 0.0, False
    for i, (p, k) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        rej = (not stop) and p <= alpha / (m - i)
        stop |= not rej
        out[k] = {"p": pvalues[k], "p_holm": running, "reject": rej}
    return out


def noninferior(lo: float | None, margin: float) -> bool | None:
    """Higher is better: non-inferior if the lower bound of (new - old) is above -margin."""
    return None if lo is None or lo != lo else lo > -margin


def sample_size(sd: float, delta: float, alpha: float = 0.05, power: float = 0.8, two_sided: bool = True) -> int:
    """Instances needed for a paired t-test to detect a mean difference ``delta`` with paired SD ``sd``."""
    if delta <= 0 or sd <= 0:
        return 2
    za = _N.inv_cdf(1 - alpha / (2 if two_sided else 1))
    zb = _N.inv_cdf(power)
    n = max(2, math.ceil(((za + zb) * sd / delta) ** 2))
    for _ in range(50):  # refine with t quantiles
        ta = t_ppf(1 - alpha / (2 if two_sided else 1), n - 1)
        tb = t_ppf(power, n - 1)
        n2 = max(2, math.ceil(((ta + tb) * sd / delta) ** 2))
        if n2 == n:
            break
        n = n2
    return n


def sequential_alpha(alpha: float, looks: int) -> float:
    """Per-look alpha of a pre-declared design with ``looks`` interim analyses (Bonferroni over looks)."""
    return alpha / max(1, looks)


def sequential_decide(diffs_by_look: Sequence[Sequence[float]], alpha: float, min_effect: float = 0.0) -> dict[str, Any]:
    """Run a pre-declared sequential test: at look k use all data so far; stop for efficacy when the one-sided
    lower bound at the per-look alpha exceeds ``min_effect``, for futility when the upper bound is below it."""
    a = sequential_alpha(alpha, len(diffs_by_look))
    data: list[float] = []
    for k, chunk in enumerate(diffs_by_look, 1):
        data += list(chunk)
        if len(data) < 2:
            continue
        m, lo, hi = t_interval(data, 1 - 2 * a)
        if lo > min_effect:
            return {"decision": "efficacy", "look": k, "n": len(data), "mean": m, "lo": lo}
        if hi < min_effect:
            return {"decision": "futility", "look": k, "n": len(data), "mean": m, "hi": hi}
    return {"decision": "inconclusive", "look": len(diffs_by_look), "n": len(data)}
