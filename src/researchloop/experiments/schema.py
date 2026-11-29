"""Versioned, machine-readable experiment protocol (ExperimentSpec / ExperimentResult)."""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

SCHEMA_VERSION = "1.0"


class ExperimentKind(StrEnum):
    BENCHMARK = "benchmark"
    VALIDATION = "validation"
    BASELINE = "baseline"


class ExperimentStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"  # process exited 0 and produced metrics
    FAILED = "failed"  # non-zero exit, missing/invalid metrics
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    OOM = "oom"
    INTERRUPTED = "interrupted"  # supervisor vanished without a result (crash/reboot)

    @property
    def terminal(self) -> bool:
        return self not in (ExperimentStatus.QUEUED, ExperimentStatus.RUNNING)


class ResourceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    gpus: int = Field(0, ge=0, description="Number of whole GPUs (exclusive)")
    gpu_uuids: list[str] | None = Field(None, description="Pin to specific GPU UUIDs")
    min_free_vram_mb: int = Field(0, ge=0, description="Required free VRAM on each GPU")
    ram_mb: int = Field(0, ge=0, description="Required available system RAM")
    cpus: int = Field(1, ge=0)
    exclusive_machine: bool = False


class ExperimentSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    schema_version: str = SCHEMA_VERSION
    kind: ExperimentKind = ExperimentKind.BENCHMARK
    run_id: str
    iteration_id: str | None = None
    hypothesis_id: str | None = None
    git_commit: str | None = None
    worktree: str | None = None
    command: list[str] = Field(min_length=1, description="argv; never run through a shell")
    working_directory: str
    environment: dict[str, str] = Field(default_factory=dict)
    resources: ResourceRequest = Field(default_factory=ResourceRequest)
    timeout_s: float = Field(gt=0)
    priority: int = 0
    benchmark_params: dict[str, Any] = Field(default_factory=dict)
    expected_metrics: list[str] = Field(default_factory=list)
    artifact_dir: str

    @field_validator("command")
    @classmethod
    def _argv_strings(cls, v: list[str]) -> list[str]:
        for a in v:
            if not isinstance(a, str) or "\x00" in a:
                raise ValueError("argv entries must be strings without NUL bytes")
        return v

    def content_hash(self) -> str:
        """Hash of everything that defines *what* runs (for idempotency checks)."""
        d = self.model_dump(mode="json", exclude={"priority"})
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


class ExperimentResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    schema_version: str = SCHEMA_VERSION
    status: ExperimentStatus
    exit_code: int | None = None
    start_time: float | None = None
    end_time: float | None = None
    elapsed_time: float | None = None
    actual_environment: dict[str, Any] = Field(default_factory=dict)
    gpu_uuids: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    peak_vram_mb: float | None = None
    peak_ram_mb: float | None = None
    gpu_telemetry: dict[str, Any] = Field(default_factory=dict)
    stdout_path: str | None = None
    stderr_path: str | None = None
    artifact_paths: list[str] = Field(default_factory=list)
    failure_reason: str | None = None
