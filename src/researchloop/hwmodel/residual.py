"""Residual predictor g_theta, prediction intervals and out-of-distribution detection (M3.3).

    T_hat(x) = T_schedule(DAG, x) * exp(g_theta(phi(x)))

g is a Bayesian linear regression with a Normal-Inverse-Gamma prior centred on zero (the
analytical model is trusted until data says otherwise), fitted on y = ln(T_measured /
T_schedule). The predictive distribution of y is a Student t, so the latency interval is
multiplicative. Two safeguards keep the intervals honest:

- **Calibration.** Leave-one-out standardized residuals of the training set give an inflation
  factor so that the central interval reaches its nominal coverage on held-out training points
  (a split-conformal style correction).
- **Out of distribution.** A query whose leverage (phi^T V phi) exceeds the training maximum by a
  margin, or whose features leave the training range, is flagged and its interval widened. Such
  a prediction must not be used to prune a candidate.

No numpy dependency: the feature dimension is small, so plain Python linear algebra suffices.
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from researchloop.evidence.stats import t_ppf


def _inv(a: list[list[float]]) -> list[list[float]]:
    n = len(a)
    m = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(a)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        pv = m[c][c]
        if abs(pv) < 1e-300:
            raise ZeroDivisionError("singular matrix")
        m[c] = [v / pv for v in m[c]]
        for r in range(n):
            if r != c and m[r][c] != 0.0:
                f = m[r][c]
                m[r] = [vr - f * vc for vr, vc in zip(m[r], m[c])]
    return [row[n:] for row in m]


def _quad(x: list[float], a: list[list[float]], y: list[float] | None = None) -> float:
    y = x if y is None else y
    return sum(x[i] * a[i][j] * y[j] for i in range(len(x)) for j in range(len(y)))


def _mv(a: list[list[float]], x: list[float]) -> list[float]:
    return [sum(r[j] * x[j] for j in range(len(x))) for r in a]


class ResidualModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    names: list[str]
    prior_sd: float = Field(0.5, description="Prior sd of each coefficient (log-time units)")
    prior_noise: float = Field(0.15, description="Prior residual sd of ln(T_meas/T_sched)")
    level: float = 0.9
    # fitted state
    n: int = 0
    mean: list[float] = Field(default_factory=list)
    cov: list[list[float]] = Field(default_factory=list)  # V_n (in units of sigma^2)
    an: float = 2.0
    bn: float = 0.0
    inflation: float = 1.0
    loo_coverage: float | None = None
    max_leverage: float = 0.0
    lo: list[float] = Field(default_factory=list)
    hi: list[float] = Field(default_factory=list)
    effect_inflation: float = 1.0
    rho: float = Field(0.5, description="Correlation of the residual noise of two configurations of one workload")

    # ------------------------------------------------------------------ fitting
    def fit(self, X: list[list[float]], y: list[float]) -> "ResidualModel":
        d = len(self.names)
        s0 = self.prior_noise
        a0 = 2.0
        b0 = s0 * s0 * (a0 - 1)
        p = s0 * s0 / self.prior_sd ** 2  # prior precision in units of sigma^2, prior mean 0
        A = [[(p if i == j else 0.0) + sum(x[i] * x[j] for x in X) for j in range(d)] for i in range(d)]
        V = _inv(A)
        xty = [sum(x[i] * yy for x, yy in zip(X, y)) for i in range(d)]
        m = _mv(V, xty)
        an = a0 + len(y) / 2
        yty = sum(v * v for v in y)
        bn = b0 + 0.5 * (yty - _quad(m, A))
        self.n, self.mean, self.cov, self.an, self.bn = len(y), m, V, an, max(bn, 1e-12)
        self.lo = [min(x[i] for x in X) for i in range(d)] if X else []
        self.hi = [max(x[i] for x in X) for i in range(d)] if X else []
        self.max_leverage = max((_quad(x, V) for x in X), default=0.0)
        self.inflation = 1.0
        self._calibrate(X, y)
        return self

    def _calibrate(self, X: list[list[float]], y: list[float]) -> None:
        if len(y) < 8:
            self.loo_coverage = None
            return
        q = t_ppf(1 - (1 - self.level) / 2, 2 * self.an)
        s2 = self.bn / self.an
        zs = []
        for x, yy in zip(X, y):
            h = _quad(x, self.cov)
            r = yy - sum(a * b for a, b in zip(self.mean, x))
            r_loo = r / max(1e-9, 1 - h)  # ridge leave-one-out residual
            sd = math.sqrt(s2 * (1 + h / max(1e-9, 1 - h)))
            zs.append(abs(r_loo) / sd)
        cov = sum(z <= q for z in zs) / len(zs)
        self.loo_coverage = cov
        zs.sort()
        k = min(len(zs) - 1, int(math.ceil(self.level * len(zs))) - 1)
        self.inflation = max(1.0, zs[k] / q)

    # ------------------------------------------------------------------ prediction
    def scale(self, x: list[float]) -> float:
        h = _quad(x, self.cov) if self.cov else 0.0
        return math.sqrt(self.bn / self.an * (1 + h)) * self.inflation

    def ood(self, x: list[float]) -> list[str]:
        out = []
        if not self.cov:
            return ["uncalibrated: no training data"]
        h = _quad(x, self.cov)
        if self.max_leverage > 0 and h > 2.0 * self.max_leverage:
            out.append(f"leverage {h:.3g} > 2x training max {self.max_leverage:.3g}")
        for i, nm in enumerate(self.names):
            span = max(1e-9, self.hi[i] - self.lo[i])
            if x[i] < self.lo[i] - 0.25 * span - 1e-9 or x[i] > self.hi[i] + 0.25 * span + 1e-9:
                out.append(f"{nm}={x[i]:.3g} outside training range [{self.lo[i]:.3g}, {self.hi[i]:.3g}]")
        return out

    def predict(self, x: list[float]) -> dict[str, Any]:
        mu = sum(a * b for a, b in zip(self.mean, x)) if self.mean else 0.0
        sc = self.scale(x) if self.cov else self.prior_noise * 2
        reasons = self.ood(x)
        if reasons:
            sc *= 2.0
        df = 2 * self.an
        q = t_ppf(1 - (1 - self.level) / 2, df)
        return {"mu": mu, "scale": sc, "df": df, "q": q, "ood": bool(reasons), "ood_reasons": reasons}

    def effect(self, xb: list[float], xc: list[float]) -> dict[str, Any]:
        """Distribution of g(x_b) - g(x_c) (log-ratio correction of a baseline/candidate pair)."""
        diff = [a - b for a, b in zip(xb, xc)]
        mu = sum(a * b for a, b in zip(self.mean, diff)) if self.mean else 0.0
        s2 = self.bn / self.an if self.cov else self.prior_noise ** 2
        par = _quad(diff, self.cov) if self.cov else 0.0
        sc = math.sqrt(s2 * (par + 2 * (1 - self.rho))) * self.inflation * self.effect_inflation
        reasons = sorted(set(self.ood(xb) + self.ood(xc)))
        if reasons:
            sc *= 2.0
        df = 2 * self.an
        return {"mu": mu, "scale": sc, "df": df, "q": t_ppf(1 - (1 - self.level) / 2, df), "ood": bool(reasons),
                "ood_reasons": reasons}

    def calibrate_effects(self, pairs: list[tuple[list[float], list[float], float]]) -> None:
        """pairs: (phi_b, phi_c, observed log-ratio residual = ln(Tb/Tc)_meas - ln(Sb/Sc)_sched).
        Sets the inflation of effect intervals so that they reach nominal coverage on these pairs."""
        if len(pairs) < 8:
            return
        self.effect_inflation = 1.0
        zs = []
        for xb, xc, r in pairs:
            e = self.effect(xb, xc)
            zs.append(abs(r - e["mu"]) / e["scale"])
        q = t_ppf(1 - (1 - self.level) / 2, 2 * self.an)
        zs.sort()
        k = min(len(zs) - 1, int(math.ceil(self.level * len(zs))) - 1)
        self.effect_inflation = max(1.0, zs[k] / q)
