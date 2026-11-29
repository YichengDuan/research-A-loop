"""Dynamic fidelity ladder: learn P(Y_full | Y_low, x) from paired low/full measurements of this run.

Model (per candidate category x, pooled when a category has too few pairs):

    D_full = a + b * D_low + e,   e ~ N(0, s^2)

with a Normal-Inverse-Gamma prior (b centred on 1, i.e. "low fidelity transfers"), so the
predictive for a new candidate is a Student t. Predictions made before a full measurement are
stored and later scored; if the empirical coverage of the central interval falls short, the
predictive scale is inflated (calibration) and, below a floor, low fidelity stops pruning
(fallback to the fixed ladder). Only this run's records are used: no long-term memory.
"""

from __future__ import annotations

import math
from typing import Any

from researchloop.evidence.config import FidelityConfig
from researchloop.evidence.stats import p_greater, t_cdf, t_ppf


def category_of(params: dict[str, Any], keys: list[str] | None) -> str:
    if keys:
        return ",".join(f"{k}={params.get(k)}" for k in keys)
    return "+".join(sorted(params)) or "default"


class FidelityModel:
    def __init__(self, cfg: FidelityConfig, pairs: list[dict[str, Any]], level: int):
        """pairs: [{category, level, low, full, predicted?: {mean, scale, df}}] from this run."""
        self.cfg = cfg
        self.level = level
        self.pairs = [p for p in pairs if p.get("level") == level and p.get("low") is not None
                      and p.get("full") is not None]

    # -------------------------------------------------------------- calibration
    def calibration(self) -> dict[str, Any]:
        checks = [p for p in self.pairs if p.get("predicted")]
        if not checks:
            return {"checks": 0, "coverage": None, "inflation": 1.0}
        conf = self.cfg.calibration_coverage
        inside, z2 = 0, []
        for p in checks:
            pr = p["predicted"]
            q = t_ppf(1 - (1 - conf) / 2, pr["df"])
            z = (p["full"] - pr["mean"]) / pr["scale"] if pr["scale"] > 0 else 0.0
            inside += abs(z) <= q
            z2.append(z * z)
        cov = inside / len(checks)
        infl = max(1.0, math.sqrt(sum(z2) / len(z2))) if len(checks) >= 3 else 1.0
        return {"checks": len(checks), "coverage": cov, "inflation": infl}

    # -------------------------------------------------------------- fit / predict
    def _fit(self, rows: list[dict[str, Any]]) -> dict[str, float]:
        c = self.cfg
        s0 = c.prior_noise_pct
        a0 = 2.0
        b0 = s0 * s0 * (a0 - 1)
        # prior precision (in units of s^2): V0^-1 = s0^2 * diag(1/sd_a^2, 1/sd_b^2)
        p00, p11, p01 = s0 * s0 / c.prior_intercept_sd ** 2, s0 * s0 / c.prior_slope_sd ** 2, 0.0
        m0 = (0.0, c.prior_slope_mean)
        xtx00 = float(len(rows))
        xtx01 = sum(r["low"] for r in rows)
        xtx11 = sum(r["low"] ** 2 for r in rows)
        xty0 = sum(r["full"] for r in rows)
        xty1 = sum(r["low"] * r["full"] for r in rows)
        yty = sum(r["full"] ** 2 for r in rows)
        A00, A01, A11 = p00 + xtx00, p01 + xtx01, p11 + xtx11  # Vn^-1
        det = A00 * A11 - A01 * A01
        V00, V01, V11 = A11 / det, -A01 / det, A00 / det
        r0 = p00 * m0[0] + p01 * m0[1] + xty0
        r1 = p01 * m0[0] + p11 * m0[1] + xty1
        mn0, mn1 = V00 * r0 + V01 * r1, V01 * r0 + V11 * r1
        an = a0 + len(rows) / 2
        m0Pm0 = p00 * m0[0] ** 2 + 2 * p01 * m0[0] * m0[1] + p11 * m0[1] ** 2
        mnAmn = A00 * mn0 ** 2 + 2 * A01 * mn0 * mn1 + A11 * mn1 ** 2
        bn = b0 + 0.5 * (yty + m0Pm0 - mnAmn)
        return {"a": mn0, "b": mn1, "V00": V00, "V01": V01, "V11": V11, "an": an, "bn": max(bn, 1e-9),
                "n": len(rows)}

    def predict(self, low: float, category: str) -> dict[str, Any]:
        own = [r for r in self.pairs if r["category"] == category]
        min_n = self.cfg.min_pairs_for_model
        if len(own) >= min_n:
            rows, scope = own, "category"
        else:
            rows, scope = self.pairs, "pooled"
        fit = self._fit(rows)
        x = (1.0, low)
        quad = fit["V00"] + 2 * fit["V01"] * low + fit["V11"] * low * low
        df = 2 * fit["an"]
        cal = self.calibration()
        scale = math.sqrt(fit["bn"] / fit["an"] * (1 + quad)) * cal["inflation"]
        mean = fit["a"] * x[0] + fit["b"] * x[1]
        calibrated = len(rows) >= min_n and (
            cal["coverage"] is None or cal["checks"] < 3
            or cal["coverage"] >= self.cfg.calibration_coverage - 0.15)
        return {"mean": mean, "scale": scale, "df": df, "scope": scope, "n_pairs": len(rows),
                "slope": fit["b"], "intercept": fit["a"], "calibrated": calibrated, "calibration": cal,
                "level": self.level}

    @staticmethod
    def p_improve(pred: dict[str, Any], min_effect: float) -> float:
        return p_greater(pred["mean"], pred["scale"], min_effect, pred["df"])

    @staticmethod
    def z_disagreement(pred: dict[str, Any], observed: float) -> float:
        if pred["scale"] <= 0:
            return 0.0
        return abs(observed - pred["mean"]) / pred["scale"]

    @staticmethod
    def tail_prob(pred: dict[str, Any], observed: float) -> float:
        z = (observed - pred["mean"]) / pred["scale"] if pred["scale"] > 0 else 0.0
        return 2 * min(t_cdf(z, pred["df"]), 1 - t_cdf(z, pred["df"]))
