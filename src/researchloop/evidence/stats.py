"""Small, dependency-free statistics for paired evidence (no scipy).

- Student t CDF/quantile via the regularized incomplete beta function (continued fraction).
- Paired-difference confidence intervals and a bounded sequential test: at most K looks,
  each at alpha/K (Bonferroni), so repeated peeking cannot inflate the false-accept rate
  above alpha. Stopping early for futility never inflates it either.
- Bernoulli entropy and the expected information gain of one more paired block.
"""

from __future__ import annotations

import math
import statistics
from statistics import NormalDist

_N = NormalDist()


# ------------------------------------------------------------------ t distribution
def _betacf(a: float, b: float, x: float) -> float:
    tiny, eps = 1e-300, 3e-14
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lbeta) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbeta) * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: float) -> float:
    if df <= 0:
        raise ValueError("df must be positive")
    if math.isinf(df):
        return _N.cdf(t)
    x = df / (df + t * t)
    tail = 0.5 * betainc(df / 2.0, 0.5, x)
    return 1.0 - tail if t > 0 else tail


def t_ppf(p: float, df: float) -> float:
    """Quantile of Student t (bisection on the CDF; accurate to ~1e-10)."""
    if not 0 < p < 1:
        raise ValueError("p must be in (0, 1)")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -t_ppf(1 - p, df)
    lo, hi = 0.0, 1.0
    while t_cdf(hi, df) < p:
        hi *= 2.0
        if hi > 1e12:
            return hi
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12 * max(1.0, hi):
            break
    return (lo + hi) / 2


# ------------------------------------------------------------------ improvements
def rel_improvement_pct(ref: float, cand: float, direction: str) -> float | None:
    """Positive = candidate better, in percent of the reference."""
    if ref == 0 or not (math.isfinite(ref) and math.isfinite(cand)):
        return None
    return (ref - cand) / abs(ref) * 100.0 if direction == "minimize" else (cand - ref) / abs(ref) * 100.0


def paired_test(diffs: list[float], min_effect: float, alpha_look: float,
                prior_sd: float | None = None, pool: tuple[float, float] | None = None,
                rule: str = "significant_and_min", min_df_accept: float = 0,
                strong_effect_min_df: float | None = None, strong_effect_sigma: float = 8.0) -> dict:
    """CI of the mean paired difference and a three-way verdict.

    accept   : rule "significant_and_min" (default): CI lower bound > 0 and mean >= min_effect;
               rule "ci_above_min": CI lower bound > min_effect (stricter)
    futile   : CI upper bound < min_effect (cannot reach the minimum)
    continue : otherwise
    With a single pair the sd is unknown; a prior sd is used only to report a belief, never to accept.
    """
    n = len(diffs)
    out: dict = {"n": n, "min_effect": min_effect, "alpha_look": alpha_look}
    if n == 0:
        return {**out, "verdict": "continue", "mean": None}
    mean = statistics.fmean(diffs)
    ss_own = sum((d - mean) ** 2 for d in diffs)
    out.update(mean=mean, ss_own=ss_own, df_own=n - 1)
    ss_pool, df_pool = pool if pool else (0.0, 0.0)
    df = (n - 1) + df_pool
    if df < 1:
        sd = prior_sd
        out.update(sd=sd, se=None if sd is None else sd, ci_low=None, ci_high=None, df=None, verdict="continue",
                   variance="prior")
        return out
    sd = math.sqrt((ss_own + ss_pool) / df)
    out["variance"] = "pooled" if df_pool else "own"
    if df_pool and n >= 3:
        own_sd = math.sqrt(ss_own / (n - 1))
        if own_sd > 2 * sd:  # this candidate is noisier than the run's benchmark: do not borrow strength
            sd, df = own_sd, n - 1
            out["variance"] = "own (heteroscedastic)"
    se = sd / math.sqrt(n)
    q = t_ppf(1 - alpha_look / 2, df)
    lo, hi = mean - q * se, mean + q * se
    if rule == "ci_above_min":
        accept = lo > min_effect
    else:  # significant improvement (CI excludes 0) whose estimate reaches the practical minimum
        accept = lo > 0 and mean >= min_effect
    effective_min_df = min_df_accept
    if (accept and strong_effect_min_df is not None and n >= 2 and df >= strong_effect_min_df
            and se > 0 and lo > min_effect and (mean - min_effect) / se >= strong_effect_sigma):
        effective_min_df = strong_effect_min_df
        out["fast_accept"] = f"strong effect ({(mean - min_effect) / se:.1f} sigma >= {strong_effect_sigma:g})"
    if accept and df < effective_min_df:
        accept = False  # too little information about the noise to accept yet (futility is still allowed)
        out["blocked_accept"] = f"df {df:g} < min_df_accept {effective_min_df:g}"
    verdict = "accept" if accept else ("futile" if hi < min_effect else "continue")
    out.update(sd=sd, se=se, df=df, ci_low=lo, ci_high=hi, verdict=verdict, pool_df=df_pool)
    return out


def p_greater(mean: float, se: float, threshold: float, df: float | None = None) -> float:
    if se <= 0:
        return 1.0 if mean > threshold else 0.0
    z = (mean - threshold) / se
    return t_cdf(z, df) if df else _N.cdf(z)


def expected_positive(mean: float, sd: float, floor: float = 0.0) -> float:
    """E[max(0, D - floor)] for D ~ N(mean, sd^2)."""
    if sd <= 0:
        return max(0.0, mean - floor)
    z = (mean - floor) / sd
    return (mean - floor) * _N.cdf(z) + sd * _N.pdf(z)


def bernoulli_entropy(p: float) -> float:
    if p <= 0 or p >= 1:
        return 0.0
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def info_gain_next(mean: float, se: float, noise_sd: float, n: int, threshold: float, k: int = 1) -> float:
    """Expected reduction (bits) in the entropy of H = [D > threshold] after k more observations.

    Normal-normal preposterior: with n observations of noise sd sigma the posterior sd is se;
    after k more it is se' = sigma/sqrt(n+k) (or the combination with the prior when n == 0),
    and the future posterior mean is distributed N(mean, se^2 - se'^2).
    """
    if se <= 0 or noise_sd <= 0:
        return 0.0
    prec_now = 1.0 / se ** 2
    se_new = 1.0 / math.sqrt(prec_now + k / noise_sd ** 2)
    spread = math.sqrt(max(se ** 2 - se_new ** 2, 0.0))
    h_now = bernoulli_entropy(_N.cdf((mean - threshold) / se))
    if spread == 0:
        return 0.0
    # 41-point quadrature over +-4 sd of the preposterior mean
    pts = [(-4 + 8 * i / 40) for i in range(41)]
    w = [_N.pdf(z) for z in pts]
    sw = sum(w)
    h_future = sum(wi * bernoulli_entropy(_N.cdf((mean + z * spread - threshold) / se_new))
                   for z, wi in zip(pts, w)) / sw
    return max(0.0, h_now - h_future)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def mean_ci(xs: list[float], conf: float = 0.95) -> tuple[float, float, float] | None:
    if not xs:
        return None
    m = statistics.fmean(xs)
    if len(xs) < 2:
        return m, m, m
    se = statistics.stdev(xs) / math.sqrt(len(xs))
    q = t_ppf(1 - (1 - conf) / 2, len(xs) - 1)
    return m, m - q * se, m + q * se
