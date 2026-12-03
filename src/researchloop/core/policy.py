"""Budgets, stop conditions and decision validation (deterministic)."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass

from researchloop.config import Config
from researchloop.core.state import Decision
from researchloop.experiments.evaluator import Evaluation


def _num(x: object) -> float | None:
    try:
        return float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def stop_reason(cfg: Config, run: sqlite3.Row, completed_iterations: int,
                best_metrics: dict | None, *, directed: bool = False) -> str | None:
    """Return why the run must stop now, or None. Checked between steps."""
    b = cfg.budget
    if completed_iterations >= b.max_iterations:
        return f"max_iterations reached ({b.max_iterations})"
    if b.max_wall_seconds is not None and time.time() - run["created_at"] >= b.max_wall_seconds:
        return f"max_wall_seconds exceeded ({b.max_wall_seconds}s)"
    if b.max_gpu_seconds is not None and run["gpu_seconds"] >= b.max_gpu_seconds:
        return f"max_gpu_seconds exceeded ({run['gpu_seconds']:.1f}/{b.max_gpu_seconds}s)"
    if b.max_agent_calls is not None and run["agent_calls"] >= b.max_agent_calls:
        return f"max_agent_calls reached ({b.max_agent_calls})"
    if b.max_cost_usd is not None and run["cost_usd"] >= b.max_cost_usd:
        return f"max_cost_usd reached (${run['cost_usd']:.4f}; {run['cost_unavailable_calls']} calls without cost data)"
    if run["consecutive_failures"] >= b.max_consecutive_failures:
        return f"max_consecutive_failures reached ({b.max_consecutive_failures})"
    if b.no_progress_iterations is not None and run["no_progress_count"] >= b.no_progress_iterations:
        if not (b.directed_grace and directed and run["no_progress_count"] == b.no_progress_iterations):
            return f"no significant progress for {run['no_progress_count']} iterations"
    if b.target_value is not None and best_metrics:
        v = _num(best_metrics.get(cfg.metrics.objective.name))
        if v is not None:
            hit = v <= b.target_value if cfg.metrics.objective.direction == "minimize" else v >= b.target_value
            if hit:
                return f"target reached: {cfg.metrics.objective.name}={v} (target {b.target_value})"
    return None


@dataclass
class FinalDecision:
    decision: Decision
    override_reason: str | None = None


def validate_decision(cfg: Config, proposed: Decision, ev: Evaluation | None, experiment_attempts: int,
                      review_verdict: str | None, candidate_exists: bool) -> FinalDecision:
    """The coordinator proposes; the runtime disposes. Every override is explained."""
    if proposed == Decision.ACCEPT:
        if not candidate_exists or ev is None:
            return FinalDecision(Decision.REJECT, "ACCEPT without a measured candidate")
        if not ev.acceptable:
            return FinalDecision(Decision.REJECT,
                                 f"ACCEPT overridden: evaluator says not acceptable ({ev.summary})")
        if review_verdict is not None and review_verdict != "approve":
            return FinalDecision(Decision.NEEDS_HUMAN, f"ACCEPT blocked by reviewer verdict '{review_verdict}'")
        if "accept" in cfg.security.human_approval_for:
            return FinalDecision(Decision.NEEDS_HUMAN, "ACCEPT requires human approval (security.human_approval_for)")
    if proposed == Decision.RETRY:
        if not candidate_exists:
            return FinalDecision(Decision.REJECT, "RETRY without a candidate to re-measure")
        if experiment_attempts > cfg.budget.max_experiment_retries:
            return FinalDecision(Decision.REJECT,
                                 f"RETRY limit reached ({cfg.budget.max_experiment_retries} retries)")
        if ev is not None and ev.valid is False and not ev.needs_repeat:
            return FinalDecision(Decision.REJECT, "RETRY refused: failure is deterministic, not transient")
    if proposed == Decision.STOP and "stop" in cfg.security.human_approval_for:
        return FinalDecision(Decision.NEEDS_HUMAN, "STOP requires human approval")
    return FinalDecision(proposed)
