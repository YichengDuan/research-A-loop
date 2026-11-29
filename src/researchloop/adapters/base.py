"""Minimal harness adapter interface.

The loop only talks to adapters through ``run_task`` / ``recover`` / ``cancel``. Roles are
mapped to adapter instances by configuration; no adapter knows which role it plays.
"""

from __future__ import annotations

import abc
from collections.abc import Callable
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class Capabilities(BaseModel):
    supports_structured_output: bool = False
    supports_resume: bool = False
    supports_cancel: bool = False
    supports_worker_dispatch: bool = False
    supports_usage_reporting: bool = False


class Usage(BaseModel):
    """Token / cost usage. ``None`` means *unavailable*, never an estimate."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None

    @property
    def cost_available(self) -> bool:
        return self.cost_usd is not None


class AgentTask(BaseModel):
    task_id: str
    run_id: str
    iteration_id: str | None = None
    role: str
    kind: str  # hypothesize | implement | decide | review
    prompt: str
    output_schema: dict[str, Any]
    context: dict[str, Any] = Field(default_factory=dict)
    cwd: str
    result_path: str
    timeout_s: float = 1800
    model: str | None = None
    effort: str | None = None
    allowed_tools: list[str] | None = None
    max_budget_usd: float | None = None
    resume_session: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class AgentStatus(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    INTERRUPTED = "interrupted"  # lost/crashed; safe to re-dispatch
    CANCELLED = "cancelled"


class AgentResult(BaseModel):
    status: AgentStatus
    output: dict[str, Any] | None = None  # raw structured output; validated by the gateway
    error: str | None = None
    usage: Usage = Field(default_factory=Usage)
    external: dict[str, Any] = Field(default_factory=dict)
    retryable: bool = True  # False for deterministic errors (bad config, missing binary)
    error_class: str | None = None  # "quota": provider balance/quota exhausted -> pause for a human


QUOTA_PATTERNS = (r"insufficient[ _]balance", r"\bquota\b", r"exceeded your current", r"billing",
                  r"payment required", r"\b402\b", r"credit balance", r"out of credits", r"usage limit",
                  r"hit your .{0,40}limit")


def classify_error(msg: str | None) -> str | None:
    import re

    if msg and any(re.search(p, msg, re.I) for p in QUOTA_PATTERNS):
        return "quota"
    return None


class AdapterError(Exception):
    def __init__(self, msg: str, retryable: bool = False):
        super().__init__(msg)
        self.retryable = retryable


OnStarted = Callable[[dict[str, Any]], None]


class HarnessAdapter(abc.ABC):
    name: str

    def __init__(self, name: str, options: dict[str, Any] | None = None):
        self.name = name
        self.options = options or {}

    @abc.abstractmethod
    def capabilities(self) -> Capabilities: ...

    @abc.abstractmethod
    def discover(self) -> dict[str, Any]:
        """Probe availability (used by `doctor`). Must not spend tokens."""

    @abc.abstractmethod
    def run_task(self, task: AgentTask, on_started: OnStarted) -> AgentResult:
        """Run one task to completion. Call ``on_started(external_refs)`` as soon as the
        external process/dispatch exists so the runtime can persist it for recovery."""

    def recover(self, task: AgentTask, external: dict[str, Any]) -> AgentResult | None:
        """Re-attach to a task started by a previous runtime process.

        Return a result if the outcome can be determined (finished, or still running and
        waited on), or None if the task is lost and must be re-dispatched.
        """
        return None

    def cancel(self, task: AgentTask, external: dict[str, Any]) -> None:
        return None
