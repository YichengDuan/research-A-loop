"""Loop states, decisions and the structured contracts exchanged with agents."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictBool


class LoopState(StrEnum):
    INITIALIZE = "INITIALIZE"
    BASELINE = "BASELINE"
    HYPOTHESIZE = "HYPOTHESIZE"
    IMPLEMENT = "IMPLEMENT"
    VALIDATE = "VALIDATE"
    QUEUE_EXPERIMENT = "QUEUE_EXPERIMENT"
    EXECUTE = "EXECUTE"
    EVALUATE = "EVALUATE"
    REVIEW = "REVIEW"
    DECIDE = "DECIDE"
    NEXT_ITERATION = "NEXT_ITERATION"
    STOP = "STOP"


class RunStatus(StrEnum):
    RUNNING = "running"  # a driver process is (or was) advancing it
    PAUSED = "paused"
    NEEDS_HUMAN = "needs_human"
    STOPPED = "stopped"  # terminal: stop condition / STOP decision / user stop
    FAILED = "failed"  # terminal: unrecoverable runtime error


class Control(StrEnum):
    NONE = "none"
    PAUSE = "pause"
    STOP = "stop"


class Decision(StrEnum):
    ACCEPT = "ACCEPT"
    REJECT = "REJECT"
    RETRY = "RETRY"
    REVISE = "REVISE"
    BRANCH = "BRANCH"
    STOP = "STOP"
    NEEDS_HUMAN = "NEEDS_HUMAN"


# ---------------------------------------------------------------- agent contracts
# These are the *only* shapes the runtime accepts from agents. Free text is never
# interpreted as a result.


class Hypothesis(BaseModel):
    model_config = ConfigDict(extra="ignore")
    hypothesis_id: str = Field(description="Short unique slug, e.g. 'h-tile-64'")
    problem: str
    proposed_change: str
    expected_improvement: str
    expected_risks: str
    experiment_plan: str
    acceptance_criteria: str
    tunable_params: dict[str, Any] = Field(
        default_factory=dict,
        description="Values for benchmark tunable_params declared in the project config",
    )


class GraphHypothesis(Hypothesis):
    """Phase 4 contract (used only when `hypothesis_graph.enabled`): the same hypothesis plus optional
    claims for the graph. They are recorded as *proposed* claims, never as findings."""

    mechanism: str | None = Field(None, description="Optional: the mechanism this change acts on "
                                                    "(e.g. pcie, launch, memory, compute)")
    competing_explanations: list[str] = Field(default_factory=list,
                                              description="Optional: alternative explanations of the problem")


class ImplementationReport(BaseModel):
    model_config = ConfigDict(extra="ignore")
    status: str = Field(description="'implemented' or 'failed'")
    commit: str | None = Field(None, description="Full git commit SHA in the worktree")
    summary: str
    tests_added: list[str] = Field(default_factory=list)
    how_to_run: str = ""
    tunable_params: dict[str, Any] = Field(default_factory=dict)
    failure_reason: str | None = None


class DecisionProposal(BaseModel):
    model_config = ConfigDict(extra="ignore")
    decision: Decision
    rationale: str
    next_direction: str = Field("", description="Hint for the next hypothesis (optional)")


class ReviewReport(BaseModel):
    model_config = ConfigDict(extra="ignore")
    verdict: str = Field(description="'approve', 'reject' or 'concerns'")
    findings: list[str] = Field(default_factory=list)
    summary: str = ""


class ConfirmationReview(ReviewReport):
    statistical_only: StrictBool = Field(False, description=(
        "Set true only with verdict 'concerns' when additional full paired measurements can resolve ALL "
        "findings. Leave false for any correctness, integrity, execution or other concern. A new review "
        "must still approve before promotion."))


CONTRACTS: dict[str, type[BaseModel]] = {
    "hypothesize": Hypothesis,
    "implement": ImplementationReport,
    "decide": DecisionProposal,
    "review": ReviewReport,
}
