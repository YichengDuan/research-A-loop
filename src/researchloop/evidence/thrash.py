"""Anti-thrash: recognise loops of the same failure and react (switch strategy, then stop).

Failure categories are derived from the runtime's own records (decision rationale / override
reason / evaluation), never from free agent text alone. "Not significant" and "pruned" are not
failures: lack of progress is already bounded by `budget.no_progress_iterations`.
"""

from __future__ import annotations

import re
from typing import Any

from researchloop.evidence.config import AntiThrashConfig

_RULES: list[tuple[str, str]] = [
    (r"protected path", "protected_path"),
    (r"frozen file changed", "frozen_file"),
    (r"invalid tunable params", "invalid_params"),
    (r"coordinator failed", "coordinator_failed"),
    (r"no new commit|does not exist|not the worktree HEAD|uncommitted changes|does not descend", "bad_commit"),
    (r"engineer (task failed|reported)", "engineer_failed"),
    (r"spec rejected|unsatisfiable resources|resources:", "resources"),
    (r"\boom\b|out of memory", "oom"),
    (r"timeout|timed out", "timeout"),
    (r"validation failed: ([A-Za-z0-9_.-]+)", "validation:{0}"),
    (r"objective metric .* missing", "missing_objective"),
]


def failure_category(decision: str | None, text: str | None, evaluation: dict[str, Any] | None) -> str | None:
    """None when the iteration was not a failure (accepted, or a valid but unhelpful candidate)."""
    if decision in (None, "ACCEPT", "RETRY", "NEEDS_HUMAN"):
        return None
    t = text or ""
    for pat, cat in _RULES:
        m = re.search(pat, t, re.I)
        if m:
            return cat.format(*m.groups()) if m.groups() else cat
    ev = evaluation or {}
    if ev:
        if ev.get("valid") is False:
            return "experiment_failed"
        failed = [c["metric"] for c in ev.get("constraints") or [] if not c.get("passed")]
        if failed:
            return "constraint:" + ",".join(sorted(failed))
    return None


def assess(cfg: AntiThrashConfig, recent: list[str | None]) -> dict[str, Any]:
    """recent: failure categories of completed iterations, oldest first."""
    streak, cat = 0, None
    for c in reversed(recent):
        if c is None:
            break
        if cat is None:
            cat = c
        if c != cat:
            break
        streak += 1
    action = "none"
    if cat is not None and streak >= cfg.stop_after:
        action = "stop"
    elif cat is not None and streak >= cfg.switch_after:
        action = "switch"
    return {"category": cat, "streak": streak, "action": action}


def switch_hint(category: str, streak: int) -> str:
    return (f"[anti-thrash] The last {streak} iterations failed with the same failure category "
            f"'{category}'. Do not repeat that approach: change strategy (a different kind of change, "
            f"a smaller step, or address the cause of '{category}' first).")
