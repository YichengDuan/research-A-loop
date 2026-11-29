"""M5.1 contracts of the Phase 5 research memory (schema `em-5.0`).

An `Experience` is an object under continuing test, not a fact. It groups every measurement of one
intervention (canonical technique set + declared parameter change) on one workload family, and keeps
each measurement as an `EvidenceRef` with its own scope, design, effect and environment. Nothing is
averaged away: contradicting results are kept as counterexamples and the experience becomes
`contested` with the scope dimensions in which the results differ.

Rules (enforced by `store.MemoryStore`):

- only runtime- or human-sourced evidence with experiment ids can make an experience `supported` /
  `refuted`; LLM text (problem statements, claimed mechanisms) is stored as data, source `llm`, and
  never verifies anything;
- the `claim` is generated from structured fields by the extractor, never copied from an agent;
- applicability is computed per target scope at retrieval time (`retrieve.py`), not stored as truth;
- a verification procedure is a declarative `ProbeSpec` (parameter change on the target's own frozen
  benchmark). Memory cannot run it; the runtime does, through the Phase 1 scheduler.
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "em-5.0"
EXTRACTOR_VERSION = "ex-5.0"


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Kind(StrEnum):
    OBSERVATION = "observation"  # measured fact in a scope ("X changed the objective by Y here")
    CANDIDATE_HYPOTHESIS = "candidate_hypothesis"  # proposed, no decisive measurement yet
    VERIFIED_MECHANISM = "verified_mechanism"  # mechanism supported by an active discrimination design
    METHOD = "method"  # an experimental method (how to measure / discriminate)
    PROCEDURE = "procedure"  # an engineering procedure (how to apply a change)
    NEGATIVE_RESULT = "negative_result"  # measured not to help in a scope


class Status(StrEnum):
    PROPOSED = "proposed"
    SUPPORTED = "supported"
    REFUTED = "refuted"
    CONTESTED = "contested"  # decisive evidence both ways (kept; conflict dimensions recorded)
    INCONCLUSIVE = "inconclusive"
    RETRACTED = "retracted"  # withdrawn by a human / provenance failure; kept for audit, never retrieved


class Source(StrEnum):
    RUNTIME = "runtime"
    HUMAN = "human"
    LLM = "llm"
    MODEL = "model"


class Design(StrEnum):
    PAIRED = "paired"  # Phase 2 paired candidate-vs-reference test
    SINGLE = "single"  # Phase 1 single full-fidelity run against the stored best
    CONTROLLED = "controlled"  # predeclared single-factor intervention (Phase 4 / probes)
    FACTORIAL = "factorial"  # Phase 4 2x2 blocks
    DISCRIMINATION = "discrimination"  # Phase 4 active discrimination (mechanism level)
    PROBE = "probe"  # Phase 5 transfer probe (controlled, paired, on the target scope)
    OBSERVATIONAL = "observational"  # no isolated intervention: cannot verify


DECISIVE = {Design.PAIRED, Design.SINGLE, Design.CONTROLLED, Design.FACTORIAL, Design.DISCRIMINATION, Design.PROBE}


class Verdict(StrEnum):
    SUPPORTED = "supported"  # improved the objective by >= the declared minimum, quality gates passed
    REFUTED = "refuted"  # did not improve, or broke a frozen constraint
    INCONCLUSIVE = "inconclusive"


class Scope(_M):
    """Conditions under which a measurement was taken. Unset = unknown (not a wildcard)."""

    device_name: str | None = None
    device_arch: str | None = None  # e.g. ampere
    compute_capability: str | None = None  # e.g. "8.6"
    device_uuid: str | None = None
    workload_family: str | None = None  # e.g. gemm, attention_fwd
    workload_signature: str | None = None  # benchmark params + metric contract fingerprint
    regime: str | None = None  # memory_bound | compute_bound | launch_bound | transfer_bound | unknown
    dtype: str | None = None  # dtype the candidate ran in
    tolerance: float | None = None  # accuracy budget of the frozen contract (e.g. max_rel_error bound)
    shape: dict[str, int] = Field(default_factory=dict)
    base_techniques: list[str] = Field(default_factory=list)  # techniques already applied in the parent
    code_hash: str | None = None  # baseline commit of the run
    evaluator_version: str | None = None  # hash of the metrics contract (objective + constraints)
    env: dict[str, str] = Field(default_factory=dict)  # driver, python, torch... (staleness checks)


class EvidenceRef(_M):
    evidence_id: str
    design: Design
    verdict: Verdict
    source: Source = Source.RUNTIME
    run_id: str | None = None
    iteration_id: str | None = None
    experiment_ids: list[str] = Field(default_factory=list)
    metric: str | None = None
    effect_pct: float | None = None  # improvement of the objective (positive = better)
    ci: list[float] | None = None  # [lo, hi] of effect_pct when the design gives one
    n: int | None = None  # pairs / blocks / repeats behind the effect
    failed_constraints: list[str] = Field(default_factory=list)
    scope: Scope = Field(default_factory=Scope)
    human_note: str | None = None
    created_at: float | None = None

    def can_verify(self) -> tuple[bool, str | None]:
        if self.source == Source.LLM:
            return False, "LLM-produced evidence cannot verify an experience"
        if self.source == Source.MODEL:
            return False, "model predictions cannot verify an experience"
        if self.design not in DECISIVE:
            return False, f"{self.design.value} evidence cannot verify an experience"
        if self.source == Source.RUNTIME and not self.experiment_ids:
            return False, "runtime evidence without experiment ids cannot verify an experience"
        return True, None


class MechanismHypothesis(_M):
    name: str  # e.g. tensor_cores, memory_traffic, launch_overhead, pcie_transfer
    source: Source = Source.LLM
    status: Status = Status.PROPOSED
    evidence_ids: list[str] = Field(default_factory=list)


class Confidence(_M):
    method: str = "not_calibrated"  # beta_counts: Beta(1+support, 1+refute) over decisive evidence
    value: float | None = None
    n_support: int = 0
    n_refute: int = 0


class ProbeSpec(_M):
    """A cheap transfer probe: the parameter change measured against the target's own base, paired.

    Only candidate-file parameters; the command, inputs and evaluator always come from the target config.
    """

    intervention_params: dict[str, Any]
    base_params: dict[str, Any] = Field(default_factory=dict)
    reps: int = Field(2, ge=1, le=8)
    min_effect_pct: float | None = None  # default: the target's objective min_improvement_pct


class Verification(_M):
    procedure: ProbeSpec | None = None  # None: only a full measurement can verify (e.g. code changes)
    expected_metrics: list[str] = Field(default_factory=list)


class Provenance(_M):
    source_run_ids: list[str] = Field(default_factory=list)
    code_hashes: list[str] = Field(default_factory=list)
    evaluator_versions: list[str] = Field(default_factory=list)
    extracted_by: str = EXTRACTOR_VERSION
    extracted_at: float | None = None


class HistoryEntry(_M):
    ts: float | None = None
    actor: Source
    action: str  # ingest | consolidate | status | retract | stale | probe | merge
    old: str | None = None
    new: str | None = None
    reason: str = ""
    evidence_ids: list[str] = Field(default_factory=list)


class Experience(_M):
    schema_version: str = SCHEMA_VERSION
    experience_id: str
    namespace: str
    kind: Kind = Kind.CANDIDATE_HYPOTHESIS
    claim: str  # generated from structured fields
    status: Status = Status.PROPOSED
    intervention_key: str  # canonical identity (techniques + param delta + workload family)
    techniques: list[str] = Field(default_factory=list)
    param_delta: dict[str, Any] = Field(default_factory=dict)
    workload_family: str | None = None
    mechanism_hypotheses: list[MechanismHypothesis] = Field(default_factory=list)
    preconditions: list[str] = Field(default_factory=list)  # e.g. "cc>=8.0", "tolerance>=1e-3"
    evidence_ids: list[str] = Field(default_factory=list)
    counterexample_ids: list[str] = Field(default_factory=list)
    conflict_dims: list[str] = Field(default_factory=list)  # scope fields where support and refutation differ
    confidence: Confidence = Field(default_factory=Confidence)
    verification: Verification = Field(default_factory=Verification)
    provenance: Provenance = Field(default_factory=Provenance)
    llm_text: list[str] = Field(default_factory=list)  # agent wording, data only; never injected by default
    history: list[HistoryEntry] = Field(default_factory=list)
    merged_from: list[str] = Field(default_factory=list)


def stable_id(prefix: str, *parts: Any) -> str:
    h = hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:12]
    return f"{prefix}-{h}"


def intervention_key(techniques: list[str], param_delta: dict[str, Any], workload_family: str | None) -> str:
    return json.dumps({"t": sorted(set(techniques)), "p": param_delta, "w": workload_family}, sort_keys=True,
                      default=str)
