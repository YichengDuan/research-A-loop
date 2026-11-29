"""Contracts of the Phase 3 hardware world model.

HardwareSnapshot     what the machine is (static capabilities, measured sustained rates, the
                     instantaneous state at capture time, and what could not be observed)
ExecutionGraph       a workload as a DAG of kernels, transfers, host work and synchronizations,
                     with the resource each node occupies and the CUDA stream it is ordered on
ProfileObservation   what a diagnostic action (timeline, allocator snapshot, counters) observed
Intervention         a candidate change, expressed as workload-parameter deltas
Prediction           baseline/candidate latency and VRAM with intervals, bottleneck, assumptions,
                     recommended measurement and provenance (model version, hardware, calibration
                     range). A prediction never replaces a measurement.
CalibrationRecord    a measured outcome joined to the prediction made before it
"""

from __future__ import annotations

import hashlib
import json
import time
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

MODEL_VERSION = "hwm-3.1"  # 3.1: host-cost model, cold pageable copies, curve-extrapolation OOD
SCHEMA_VERSION = "3.0"


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ----------------------------------------------------------------------------- hardware
class Observed(StrEnum):
    STATIC = "static"  # property of the device/driver (name, memory size, max link width)
    MEASURED = "measured"  # sustained rate measured by the probe under the frozen protocol
    INSTANT = "instant"  # state at capture time (clocks, temperature, current link width)
    UNOBSERVED = "unobserved"  # known to matter, not observable here (recorded so it is not forgotten)


class Fact(_M):
    value: Any = None
    kind: Observed
    source: str = ""  # nvml | torch | probe | nsys | os | ...
    note: str | None = None


class DeviceSnapshot(_M):
    uuid: str
    index: int
    name: str
    facts: dict[str, Fact] = Field(default_factory=dict)


class HardwareSnapshot(_M):
    schema_version: str = SCHEMA_VERSION
    captured_at: float = Field(default_factory=time.time)
    host: dict[str, Fact] = Field(default_factory=dict)
    devices: list[DeviceSnapshot] = Field(default_factory=list)
    links: list[dict[str, Any]] = Field(default_factory=list)  # pairwise topology / P2P
    tools: dict[str, Fact] = Field(default_factory=dict)  # driver, CUDA, torch, nsys, ncu, permissions

    def fingerprint(self) -> str:
        """Identity of the hardware/software stack a model was calibrated on (not its state)."""
        keys = {"devices": sorted((d.uuid, d.name) for d in self.devices),
                "driver": (self.tools.get("driver") or Fact(kind=Observed.STATIC)).value,
                "torch": (self.tools.get("torch") or Fact(kind=Observed.STATIC)).value}
        return hashlib.sha256(json.dumps(keys, sort_keys=True, default=str).encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------- graph
NodeKind = Literal["kernel", "h2d", "d2h", "d2d", "host", "sync"]


class Node(_M):
    id: str
    kind: NodeKind
    op: str  # op class used for the cost model: gemm_float16, ew, softmax, h2d_pinned, ...
    device: int = 0  # local device index for kernels; source device for d2d
    dst_device: int | None = None  # d2d destination
    stream: str = "s0"  # CUDA stream (nodes on one stream run in issue order)
    flops: float = 0.0
    bytes: float = 0.0
    deps: list[str] = Field(default_factory=list)  # explicit cross-stream dependencies (events)
    host_blocking: bool = False  # the issuing host thread waits for completion (pageable copy, sync)
    dispatch: str | None = None  # host dispatch class (add, matmul, cast, sdpa, ...); None = no launch cost
    host: str | None = None  # 3.1 host-cost class (matmul_nd, view, select, event_record, ...); None = dispatch
    alloc_bytes: float = 0.0  # bytes allocated by this node (its output)
    free_after: list[str] = Field(default_factory=list)  # node ids whose outputs are released after this one
    meta: dict[str, Any] = Field(default_factory=dict)


class ExecutionGraph(_M):
    workload: dict[str, Any]
    nodes: list[Node]  # in host program (issue) order
    persistent_bytes: dict[int, float] = Field(default_factory=dict)  # weights/inputs per device
    devices: list[int] = Field(default_factory=lambda: [0])
    timer: Literal["events", "wall"] = "events"

    def totals(self) -> dict[str, float]:
        out = {"flops": 0.0, "bytes": 0.0, "xfer_bytes": 0.0, "kernels": 0.0}
        for n in self.nodes:
            out["flops"] += n.flops
            if n.kind == "kernel":
                out["bytes"] += n.bytes
                out["kernels"] += 1
            elif n.kind in ("h2d", "d2h", "d2d"):
                out["xfer_bytes"] += n.bytes
        return out


# ----------------------------------------------------------------------------- observations
class ProfileObservation(_M):
    schema_version: str = SCHEMA_VERSION
    action: str  # timeline | allocator | link_test | counters | model_roofline
    available: bool = True
    degraded_from: str | None = None  # e.g. counters -> model_roofline when counters need admin
    profiled_timing: bool = True  # timings taken under a profiler are never mixed with benchmark timings
    cost_s: float | None = None
    summary: dict[str, Any] = Field(default_factory=dict)
    outcome: str | None = None  # the discrete outcome the diagnosis policy consumes
    error: str | None = None
    raw_path: str | None = None


# ----------------------------------------------------------------------------- interventions / predictions
class Intervention(_M):
    name: str
    changes: dict[str, Any] = Field(default_factory=dict)  # workload parameter deltas
    description: str = ""
    verified_mechanism: bool = True  # False: modelled, never measured on this machine (e.g. INT4)


class Interval(_M):
    low: float
    high: float
    level: float = 0.9


class Prediction(_M):
    schema_version: str = SCHEMA_VERSION
    model_version: str = MODEL_VERSION
    created_at: float = Field(default_factory=time.time)
    hardware: str  # HardwareSnapshot fingerprint
    device_uuid: str | None = None
    workload: dict[str, Any]
    intervention: Intervention | None = None
    baseline_s: float
    baseline_interval: Interval
    candidate_s: float | None = None
    candidate_interval: Interval | None = None
    speedup: float | None = None  # baseline / candidate
    effect_pct: float | None = None  # relative improvement of the candidate (positive = faster)
    effect_interval: Interval | None = None
    effect_sd_pct: float | None = None
    baseline_vram_mb: float | None = None
    candidate_vram_mb: float | None = None
    vram_upper_mb: float | None = None
    oom_risk: bool | None = None
    bottleneck: str | None = None
    candidate_bottleneck: str | None = None
    resource_shares: dict[str, float] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)
    recommended: str | None = None
    out_of_distribution: bool = False
    ood_reasons: list[str] = Field(default_factory=list)
    calibration_range: dict[str, Any] = Field(default_factory=dict)
    components: dict[str, float] = Field(default_factory=dict)  # schedule / residual parts
    provenance: dict[str, Any] = Field(default_factory=dict)


class CalibrationRecord(_M):
    schema_version: str = SCHEMA_VERSION
    model_version: str = MODEL_VERSION
    hardware: str
    device_uuid: str | None = None
    device_uuids: list[str] | None = None  # all devices of a multi-GPU workload, in local index order
    workload: dict[str, Any]
    measured_s: float
    predicted_s: float | None = None
    predicted_interval: Interval | None = None
    measured_vram_mb: float | None = None
    measured_host_s: float | None = None  # probe 3.1: host issue time of one forward pass
    predicted_vram_mb: float | None = None
    source: str = ""  # experiment id / dataset file
    sentinel: dict[str, float] | None = None
    split: str | None = None  # train | test | heldout (for offline evaluation)
