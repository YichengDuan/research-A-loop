"""M4.0 contracts of the Phase 4 causal hypothesis graph.

Two separate structures (roadmap 4.1):

- the **Version DAG** (`VersionNode`): git commits/worktrees and which interventions each carries.
  It mirrors lineage and never changes git;
- the **Scientific Hypothesis Graph** (`GraphNode`, `GraphEdge`): hypotheses, mechanisms,
  interventions, conditions, experiments, observations, constraints and outcomes, with typed
  relations that each carry a scope, provenance, a confidence and a status.

A relation is a *claim*, not a verified causal edge. Status is one of proposed / supported /
refuted / inconclusive. Only structured runtime evidence (`EvidenceRecord` from a controlled
design) can move a claim away from `proposed`; an LLM may only propose (enforced in
`graph.HypothesisGraph`). `causal=True` is set only by a local controlled design (a predeclared
single-factor intervention or a 2x2 factorial) and only within that design's scope.
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "hg-4.0"


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NodeKind(StrEnum):
    HYPOTHESIS = "hypothesis"
    MECHANISM = "mechanism"
    INTERVENTION = "intervention"
    CONDITION = "condition"
    EXPERIMENT = "experiment"
    OBSERVATION = "observation"
    CONSTRAINT = "constraint"
    OUTCOME = "outcome"


class Relation(StrEnum):
    # semantic relations of the roadmap (claims; never causal by default)
    SUPPORTS = "supports"
    REFUTES = "refutes"
    DEPENDS_ON = "depends_on"
    CONFLICTS_WITH = "conflicts_with"
    SYNERGIZES_WITH = "synergizes_with"
    SHARES_MECHANISM = "shares_mechanism"
    TRANSFERS_TO = "transfers_to"
    # structural relations (bookkeeping; true by construction)
    EXPLAINS = "explains"  # hypothesis -> mechanism it claims is at work
    TARGETS = "targets"  # intervention -> mechanism it acts on
    TESTS = "tests"  # experiment -> hypothesis/intervention it tests
    PRODUCED = "produced"  # experiment -> observation
    COMPETES_WITH = "competes_with"  # hypothesis <-> hypothesis (mutually exclusive explanations)


STRUCTURAL = {Relation.EXPLAINS, Relation.TARGETS, Relation.TESTS, Relation.PRODUCED, Relation.COMPETES_WITH}


class Status(StrEnum):
    PROPOSED = "proposed"
    SUPPORTED = "supported"
    REFUTED = "refuted"
    INCONCLUSIVE = "inconclusive"


class Source(StrEnum):
    LLM = "llm"  # an agent proposed it: may only ever be `proposed`
    RUNTIME = "runtime"  # derived by the runtime from structured measurements
    HUMAN = "human"
    MODEL = "model"  # a predictive model (Phase 3); predictions never promote a claim


class Scope(_M):
    """Where a claim applies. A claim is only compared, combined or reused inside a matching scope."""

    model_hash: str | None = None  # code/model version (baseline commit or weights hash)
    device_profile: str | None = None  # hardware fingerprint / GPU UUID
    workload_signature: str | None = None  # benchmark argv + params + metrics fingerprint
    extra: dict[str, str] = Field(default_factory=dict)

    def key(self) -> str:
        return json.dumps(self.model_dump(), sort_keys=True)

    def covers(self, other: "Scope") -> bool:
        """True when every field this scope pins is equal in `other` (unset = wildcard)."""
        for k in ("model_hash", "device_profile", "workload_signature"):
            mine = getattr(self, k)
            if mine is not None and getattr(other, k) != mine:
                return False
        return all(other.extra.get(k) == v for k, v in self.extra.items())

    def same(self, other: "Scope") -> bool:
        return self.key() == other.key()

    def mismatch(self, other: "Scope") -> list[str]:
        out = [k for k in ("model_hash", "device_profile", "workload_signature")
               if getattr(self, k) != getattr(other, k)]
        keys = set(self.extra) | set(other.extra)
        out += [f"extra.{k}" for k in sorted(keys) if self.extra.get(k) != other.extra.get(k)]
        return out


class GraphNode(_M):
    node_id: str
    kind: NodeKind
    label: str
    scope: Scope = Field(default_factory=Scope)
    status: Status = Status.PROPOSED
    source: Source = Source.RUNTIME
    confidence: float | None = None  # posterior probability (hypotheses), when one exists
    attrs: dict[str, Any] = Field(default_factory=dict)
    evidence_ids: list[str] = Field(default_factory=list)


class GraphEdge(_M):
    edge_id: str
    src: str
    rel: Relation
    dst: str
    scope: Scope = Field(default_factory=Scope)
    status: Status = Status.PROPOSED
    source: Source = Source.RUNTIME
    confidence: float | None = None
    causal: bool = False  # only a local controlled design may set this
    evidence_ids: list[str] = Field(default_factory=list)
    attrs: dict[str, Any] = Field(default_factory=dict)


class EvidenceKind(StrEnum):
    CONTROLLED = "controlled"  # predeclared single-factor intervention, same baseline/inputs/device
    FACTORIAL = "factorial"  # 2x2 factorial blocks (M4.2)
    PAIRED = "paired"  # Phase 2 paired candidate-vs-reference test
    SINGLE = "single"  # Phase 1 single full-fidelity run against the stored best
    OBSERVATIONAL = "observational"  # no isolated intervention (e.g. a profile): cannot promote causal claims
    PREDICTION = "prediction"  # a model's prediction: never evidence for promotion


PROMOTING = {EvidenceKind.CONTROLLED, EvidenceKind.FACTORIAL, EvidenceKind.PAIRED, EvidenceKind.SINGLE}
CAUSAL_DESIGNS = {EvidenceKind.CONTROLLED, EvidenceKind.FACTORIAL}


class Design(_M):
    """What was declared *before* measuring (pre-declaration is part of the evidence)."""

    interventions: list[str] = Field(default_factory=list)  # node ids of the manipulated factors
    metrics: list[str] = Field(default_factory=list)
    confounders: list[str] = Field(default_factory=list)  # suspected confounders the design does not control
    isolated: bool = True  # False: the intervention changes more than the declared factor
    blocks: int | None = None
    notes: str = ""


class EvidenceRecord(_M):
    evidence_id: str
    kind: EvidenceKind
    experiment_ids: list[str] = Field(default_factory=list)
    design: Design = Field(default_factory=Design)
    scope: Scope = Field(default_factory=Scope)
    result: dict[str, Any] = Field(default_factory=dict)
    source: Source = Source.RUNTIME
    created_at: float | None = None

    def can_promote(self) -> tuple[bool, str | None]:
        if self.source == Source.LLM:
            return False, "evidence produced by an LLM cannot promote a claim"
        if self.kind not in PROMOTING:
            return False, f"{self.kind.value} evidence cannot promote a claim"
        if not self.experiment_ids:
            return False, "evidence without experiment ids cannot promote a claim"
        if not self.design.isolated:
            return False, "intervention not isolated: evidence insufficient (" + (
                ", ".join(self.design.confounders) or "undeclared confounding") + ")"
        return True, None

    def causal_design(self) -> bool:
        return self.kind in CAUSAL_DESIGNS and self.design.isolated and not self.design.confounders


class VersionStatus(StrEnum):
    BASELINE = "baseline"
    CANDIDATE = "candidate"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    MERGED = "merged"  # produced by combining other versions (must be re-measured independently)


class VersionNode(_M):
    """Version DAG node: a commit and its lineage. Mirrors git; never rewrites it."""

    commit: str
    parents: list[str] = Field(default_factory=list)
    iteration_id: str | None = None
    interventions: list[str] = Field(default_factory=list)  # intervention node ids this version carries
    params: dict[str, Any] = Field(default_factory=dict)
    status: VersionStatus = VersionStatus.CANDIDATE
    measured: dict[str, Any] = Field(default_factory=dict)
    requires_retest: bool = False


class AuditEntry(_M):
    """Every status change of a claim, with the evidence that justified it."""

    target: str  # node or edge id
    target_type: str  # node | edge
    old: Status | None
    new: Status
    actor: Source
    evidence_ids: list[str] = Field(default_factory=list)
    reason: str = ""
    ts: float | None = None


def stable_id(prefix: str, *parts: Any) -> str:
    h = hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:12]
    return f"{prefix}-{h}"


def intervention_key(params: dict[str, Any] | None, label: str | None = None) -> str:
    """Canonical identity of an intervention: its declared parameter values *and* its normalized description.

    Parameters alone are not enough: a coordinator restates the current tunable values in every hypothesis,
    so two different code changes can carry identical params (found in the Phase 4 real run). Before
    implementation only an exact restatement is therefore a duplicate; identical implementations (same
    tree) are caught after implementation by the Phase 2 fingerprint reuse."""
    p = "params:" + json.dumps(params or {}, sort_keys=True, default=str)
    lab = " ".join((label or "").lower().split())
    return f"{p}|label:{lab}" if lab else p
