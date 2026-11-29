"""Deterministic metric evaluation. LLMs may explain results; they never override these."""

from __future__ import annotations

import math
import operator
import statistics
from typing import Any

from pydantic import BaseModel, Field

from researchloop.config import Constraint, MetricsConfig
from researchloop.experiments.schema import ExperimentResult, ExperimentStatus

_OPS = {"==": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le,
        ">": operator.gt, ">=": operator.ge}


class ConstraintCheck(BaseModel):
    metric: str
    op: str
    threshold: Any
    actual: Any
    passed: bool
    reason: str = ""


class Evaluation(BaseModel):
    valid: bool  # experiment ran and produced the metrics needed to judge it
    correctness_passed: bool
    constraints: list[ConstraintCheck] = Field(default_factory=list)
    all_constraints_passed: bool = False
    objective: str
    direction: str
    candidate_value: float | None = None
    baseline_value: float | None = None
    best_value: float | None = None
    improvement_vs_baseline_pct: float | None = None
    improvement_vs_best_pct: float | None = None
    noise_pct: float | None = None
    significant: bool = False
    improved: bool = False  # improved over current best, significantly, constraints passed
    acceptable: bool = False  # the runtime may ACCEPT this candidate
    needs_repeat: bool = False
    anomaly: bool = False
    suggestion: str = "REJECT"
    summary: str = ""


def _num(x: Any) -> float | None:
    if isinstance(x, bool) or x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _improvement_pct(new: float, ref: float, direction: str) -> float | None:
    if ref == 0:
        return None
    return (ref - new) / abs(ref) * 100.0 if direction == "minimize" else (new - ref) / abs(ref) * 100.0


def _rel_noise_pct(metrics: dict[str, Any], name: str) -> float | None:
    """Relative stdev (%) from '<name>_samples' if the benchmark reported repeats."""
    samples = metrics.get(f"{name}_samples")
    if isinstance(samples, list):
        vals = [v for v in (_num(s) for s in samples) if v is not None]
        if len(vals) >= 2 and statistics.fmean(vals) != 0:
            return statistics.stdev(vals) / abs(statistics.fmean(vals)) * 100.0
    return None


def check_constraint(c: Constraint, metrics: dict[str, Any], baseline: dict[str, Any] | None,
                     peak_vram_mb: float | None) -> ConstraintCheck:
    actual = metrics.get(c.metric)
    if actual is None and c.metric == "peak_vram_mb":
        actual = peak_vram_mb
    if actual is None:
        return ConstraintCheck(metric=c.metric, op=c.op, threshold=c.value, actual=None,
                               passed=False, reason="metric missing")
    threshold = c.value
    if c.relative_to_baseline:
        b = _num((baseline or {}).get(c.metric))
        if b is None:
            return ConstraintCheck(metric=c.metric, op=c.op, threshold=c.value, actual=actual,
                                   passed=False, reason="baseline value missing for relative constraint")
        threshold = b * float(c.value)
    try:
        passed = bool(_OPS[c.op](actual, threshold))
    except TypeError:
        passed = False
    return ConstraintCheck(metric=c.metric, op=c.op, threshold=threshold, actual=actual, passed=passed)


def evaluate(cfg: MetricsConfig, result: ExperimentResult, baseline_metrics: dict[str, Any] | None,
             best_metrics: dict[str, Any] | None) -> Evaluation:
    obj = cfg.objective
    ev = Evaluation(valid=False, correctness_passed=False, objective=obj.name, direction=obj.direction)

    if result.status != ExperimentStatus.SUCCEEDED:
        ev.summary = f"experiment {result.status.value}: {result.failure_reason or ''}".strip()
        # transient failures (interrupted / timeout) are worth one retry; deterministic ones are not
        ev.needs_repeat = result.status in (ExperimentStatus.INTERRUPTED,)
        ev.suggestion = "RETRY" if ev.needs_repeat else "REJECT"
        return ev

    m = dict(result.metrics)
    # runtime measurements are authoritative over anything the benchmark self-reports
    if result.peak_vram_mb is not None:
        m["peak_vram_mb"] = result.peak_vram_mb
    if result.peak_ram_mb is not None:
        m["peak_ram_mb"] = result.peak_ram_mb

    val = _num(m.get(obj.name))
    if val is None:
        ev.summary = f"objective metric '{obj.name}' missing or non-numeric"
        return ev
    ev.valid = True
    ev.candidate_value = val

    checks = [check_constraint(c, m, baseline_metrics, result.peak_vram_mb) for c in cfg.constraints]
    if cfg.max_peak_vram_mb is not None:
        checks.append(check_constraint(
            Constraint(metric="peak_vram_mb", op="<=", value=cfg.max_peak_vram_mb), m, baseline_metrics,
            result.peak_vram_mb))
    ev.constraints = checks
    ev.all_constraints_passed = all(c.passed for c in checks)
    corr = [c for c in checks if c.metric == "correctness_passed"]
    ev.correctness_passed = all(c.passed for c in corr) if corr else bool(m.get("correctness_passed", True))

    ev.baseline_value = _num((baseline_metrics or {}).get(obj.name))
    ev.best_value = _num((best_metrics or baseline_metrics or {}).get(obj.name))
    if ev.baseline_value is not None:
        ev.improvement_vs_baseline_pct = _improvement_pct(val, ev.baseline_value, obj.direction)
    if ev.best_value is not None:
        ev.improvement_vs_best_pct = _improvement_pct(val, ev.best_value, obj.direction)

    noise = [n for n in (_rel_noise_pct(m, obj.name),
                         _rel_noise_pct(best_metrics or baseline_metrics or {}, obj.name)) if n is not None]
    ev.noise_pct = max(noise) if noise else None
    threshold = max(obj.min_improvement_pct, (ev.noise_pct or 0.0) * obj.noise_sigma)
    imp = ev.improvement_vs_best_pct

    if imp is not None:
        ev.significant = imp > threshold
        # positive but inside the noise band -> worth repeating, if noise drove the threshold
        ev.needs_repeat = (0 < imp <= threshold and ev.noise_pct is not None
                           and ev.noise_pct * obj.noise_sigma > obj.min_improvement_pct)
        ev.anomaly = abs(imp) >= cfg.anomaly_improvement_pct
    ev.improved = bool(ev.significant and ev.all_constraints_passed and ev.correctness_passed)
    ev.acceptable = ev.improved

    failed = [f"{c.metric}{c.op}{c.threshold} (actual={c.actual}{', ' + c.reason if c.reason else ''})"
              for c in checks if not c.passed]
    if ev.acceptable:
        ev.suggestion = "ACCEPT"
    elif failed:
        ev.suggestion = "REJECT"
    elif ev.needs_repeat:
        ev.suggestion = "RETRY"
    else:
        ev.suggestion = "REJECT"
    imp_s = "n/a" if imp is None else f"{imp:+.2f}%"
    ev.summary = (f"{obj.name}={val:.6g} vs best={ev.best_value} ({imp_s}, threshold {threshold:.2f}%); "
                  f"constraints {'ok' if not failed else 'FAILED: ' + '; '.join(failed)}")
    return ev
