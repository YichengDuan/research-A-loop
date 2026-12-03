"""Contracts of the evidence layer: research actions, cost vectors, observations, decision traces."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

TRACE_SCHEMA_VERSION = "2.0"
FULL = 4  # full fidelity = the frozen Phase 1 benchmark


class ActionKind(StrEnum):
    PROPOSE = "propose"
    IMPLEMENT = "implement"
    STATIC_CHECK = "static_check"
    PROFILE = "profile"
    MEASURE = "measure"  # first measurement of a candidate at a fidelity level (paired with the reference)
    REPLICATE = "replicate"  # one more paired block at the same fidelity
    ABLATE = "ablate"
    REVIEW = "review"
    REVISE = "revise"
    PRUNE = "prune"  # stop spending on this candidate: evidence says it will not pass
    PROMOTE = "promote"  # stop acquiring: hand the evidence to the frozen evaluator / decision
    STOP = "stop"


class CostVector(BaseModel):
    """Separate resource costs. ``None`` = unknown (never treated as zero)."""

    model_config = ConfigDict(extra="forbid")
    gpu_s: float | None = 0.0
    wall_s: float | None = 0.0
    tokens: float | None = 0.0
    usd: float | None = 0.0

    def unknown(self) -> list[str]:
        return [k for k, v in self.model_dump().items() if v is None]

    def __add__(self, other: "CostVector") -> "CostVector":
        def add(a: float | None, b: float | None) -> float | None:
            return None if a is None or b is None else a + b
        return CostVector(**{k: add(getattr(self, k), getattr(other, k)) for k in type(self).model_fields})


class ActionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: ActionKind
    fidelity: int | None = None
    role: str | None = None  # agent role, or "runner" for deterministic execution
    harness: str | None = None
    estimated_cost: CostVector = Field(default_factory=CostVector)
    normalized_cost: float | None = None
    required_evidence: list[str] = Field(default_factory=list)
    expected_utility: float | None = None
    info_gain: float | None = None
    uncertainty: float | None = None
    score: float | None = None
    feasible: bool = True
    infeasible_reason: str | None = None
    reason: str = ""

    def label(self) -> str:
        return f"{self.action.value}" + (f"@L{self.fidelity}" if self.fidelity is not None else "") + (
            f"[{self.harness}]" if self.harness else "")


class Observation(BaseModel):
    """One measurement the evidence layer used (an experiment, possibly reused from earlier)."""

    model_config = ConfigDict(extra="forbid")
    experiment_id: str
    fidelity: int
    arm: str  # "cand" | "ref"
    pair: int
    value: float | None = None  # objective value (None if the experiment failed)
    ok: bool = False  # experiment succeeded and reported the objective
    constraints_ok: bool | None = None  # frozen Phase 1 constraints on this measurement
    failed_constraints: list[str] = Field(default_factory=list)
    failure: str | None = None
    elapsed_s: float | None = None
    gpu_s: float | None = None
    reused_from: str | None = None


class Belief(BaseModel):
    """Posterior over the candidate's true relative improvement D (pct points) vs the reference."""

    model_config = ConfigDict(extra="forbid")
    source: str  # prior | fidelity_model | paired
    fidelity: int | None = None
    mean: float
    sd: float
    n: int = 0
    p_improve: float  # P(D > min_effect)
    df: float | None = None


class EvidenceState(BaseModel):
    """Everything a policy may look at when choosing the next evidence action."""

    model_config = ConfigDict(extra="forbid")
    run_id: str
    iteration_id: str
    attempt: int
    step: int
    category: str
    min_effect_pct: float
    direction: str
    levels: list[int]  # screening levels configured (below FULL)
    done_levels: list[int] = Field(default_factory=list)
    full_pairs: int = 0
    confirming: bool = False
    full_diffs: list[float] = Field(default_factory=list)
    low_diffs: dict[str, float] = Field(default_factory=dict)  # "L2" -> paired diff
    constraint_failure: str | None = None
    screened: bool = False  # promotion pairing: the unpaired full-fidelity screen has run
    screen_diff: float | None = None  # its improvement vs the stored best (pct)
    belief: Belief
    sequential: dict[str, Any] = Field(default_factory=dict)  # last paired test result
    fidelity_model: dict[str, Any] = Field(default_factory=dict)
    budget_remaining: dict[str, float | None] = Field(default_factory=dict)
    cost_estimates: dict[str, CostVector] = Field(default_factory=dict)  # "L2"/"L4" -> per paired block
    audit: bool = False
    opportunity: float | None = None  # score of spending the same resources on a fresh candidate
    iteration_overhead: CostVector = Field(default_factory=CostVector)  # agent cost of a fresh candidate
    hardware_model: dict[str, Any] = Field(default_factory=dict)  # Phase 3 prediction (empty when disabled)


class DecisionTrace(BaseModel):
    """Candidates, scores, constraints, chosen action and what was observed next (offline replay)."""

    model_config = ConfigDict(extra="forbid")
    schema_version: str = TRACE_SCHEMA_VERSION
    run_id: str
    iteration_id: str | None
    attempt: int = 0
    step: int
    point: str  # "evidence" | "review" | "next_iteration" | "linear"
    policy: str
    state: dict[str, Any]
    candidates: list[ActionSpec]
    chosen: ActionSpec
    constraints: list[str] = Field(default_factory=list)
    observation: dict[str, Any] | None = None


class EvidenceOutcome(BaseModel):
    """What evidence acquisition produced for one candidate (persisted in iterations.evidence_json)."""

    model_config = ConfigDict(extra="forbid")
    policy: str
    attempt: int
    category: str
    terminal: ActionKind  # PROMOTE | PRUNE
    reason: str
    primary_experiment_id: str | None = None  # first full-fidelity candidate measurement
    observations: list[Observation] = Field(default_factory=list)
    belief: Belief
    paired: dict[str, Any] = Field(default_factory=dict)
    low_diffs: dict[str, float] = Field(default_factory=dict)
    screen_diff: float | None = None  # promotion pairing: unpaired full run vs stored best (pct)
    predicted_full: dict[str, Any] | None = None  # fidelity-model prediction made before the full run
    audit: bool = False
    reused_from_iteration: str | None = None
    fingerprint: str | None = None
    reference_commit: str | None = None
    cost: CostVector = Field(default_factory=CostVector)
    review: dict[str, Any] | None = None
    hardware_prediction: dict[str, Any] | None = None  # Phase 3: predicted full effect before measuring
