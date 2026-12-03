"""YAML project configuration (validated with Pydantic)."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from researchloop.evidence.config import EvidenceConfig
from researchloop.hypgraph.config import HypothesisGraphConfig
from researchloop.memory.config import MemoryConfig
from researchloop.experiments.schema import ResourceRequest


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProjectConfig(_Strict):
    name: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    repo: str = "."
    base_ref: str = "HEAD"
    state_dir: str | None = None
    worktree_root: str | None = None
    protected_branches: list[str] = Field(default_factory=lambda: ["main", "master"])
    review_in_repo: bool = Field(
        False, description="Run read-only Reviewer tasks in the main repo cwd instead of the per-iteration worktree "
                           "(avoids Orca external-worktree discovery waits; candidate diff/worktree path are in context)"
    )


class HarnessConfig(_Strict):
    type: Literal["mock", "acp", "orca"]
    options: dict[str, Any] = Field(default_factory=dict)


class PermissionPolicy(_Strict):
    """How the runtime answers a harness's tool-permission requests (ACP session/request_permission).

    The runtime is the confirmation UI; nothing here disables the harness's own checks.
    """

    mode: Literal["policy", "deny_all", "allow_all"] = "policy"
    allow_kinds: list[str] = Field(default_factory=lambda: ["read", "search", "think"])
    write_scope: Literal["result_only", "worktree"] = "result_only"
    allow_execute: bool = False
    allow_readonly_execute: bool = Field(
        True, description="Allow simple read-only shell commands (ls, cat, grep, git log/diff/show...) even "
                          "when allow_execute is false; pipes into non-read-only commands and redirections are denied")
    execute_deny_patterns: list[str] = Field(default_factory=lambda: [
        r"\bsudo\b", r"\brm\s+-rf\s+/", r"\bgit\s+push\b", r"\bgit\s+reset\s+--hard\b",
        r"\bcurl\b.*\|\s*(ba)?sh", r"\bmkfs\b", r"\bdd\s+if=", r"\bshutdown\b|\breboot\b",
        r"researchloop\.ya?ml", r"\.local/state/researchloop",
    ])
    allow_fetch: bool = False


class RoleConfig(_Strict):
    harness: str | None = None
    model: str | None = None
    effort: str | None = None
    prompt_file: str | None = None
    allowed_tools: list[str] | None = None
    timeout_s: float = 1800
    max_budget_usd: float | None = None
    permissions: PermissionPolicy = Field(default_factory=PermissionPolicy)
    history_window: int = Field(8, ge=0, description="Past iterations included in the context")
    extra: dict[str, Any] = Field(default_factory=dict)


class ReviewerConfig(RoleConfig):
    triggers: list[Literal["candidate_accept", "anomaly", "final", "always"]] = Field(
        default_factory=lambda: ["candidate_accept", "anomaly"]
    )


class RolesConfig(_Strict):
    coordinator: RoleConfig
    engineer: RoleConfig
    reviewer: ReviewerConfig = Field(default_factory=ReviewerConfig)


class AgentsConfig(_Strict):
    reuse_coordinator_session: bool = Field(False, description="Request ACP continuation for successive "
                                            "coordinator turns within this run. Always send current state.")
    max_concurrent: int = Field(2, ge=1)
    max_task_attempts: int = Field(2, ge=1)


class BudgetConfig(_Strict):
    max_iterations: int = Field(5, ge=1)
    max_gpu_seconds: float | None = None
    max_wall_seconds: float | None = None
    max_agent_calls: int | None = 50
    max_cost_usd: float | None = None
    max_consecutive_failures: int = Field(3, ge=1)
    max_experiment_retries: int = Field(2, ge=0)
    no_progress_iterations: int | None = 3
    directed_grace: bool = Field(False, description="Allow one extra directed BRANCH or REVISE exactly "
                                 "at the no-progress limit. Other limits still apply.")
    target_value: float | None = Field(
        None, description="Stop once the objective reaches this value (respecting direction)"
    )


class SchedulerConfig(_Strict):
    poll_interval_s: float = 0.5
    max_concurrent_gpu_experiments: int = Field(1, ge=1)
    busy_vram_threshold_mb: int = Field(
        2048, description="A GPU with more VRAM used by foreign processes than this is busy"
    )
    kill_grace_s: float = 10.0
    allowed_gpu_uuids: list[str] | None = None
    sample_interval_s: float = 0.5


class BenchmarkConfig(_Strict):
    command: list[str] = Field(min_length=1)
    working_directory: str = "{worktree}"
    environment: dict[str, str] = Field(default_factory=dict)
    resources: ResourceRequest = Field(default_factory=ResourceRequest)
    timeout_s: float = 900
    params: dict[str, Any] = Field(default_factory=dict, description="Fixed parameters")
    tunable_params: dict[str, dict[str, Any]] = Field(
        default_factory=dict,
        description="name -> {type: int|float|str|bool, choices?: [...], min?: x, max?: y}",
    )
    expected_metrics: list[str] = Field(default_factory=list)
    frozen_files: list[str] = Field(
        default_factory=list,
        description="Files (data, weights, eval sets) hashed at baseline and re-verified before every run",
    )
    param_file: str | None = Field(
        None,
        description="Optional relative JSON file (e.g. 'rl_candidate.json') for deterministic fast-path "
                    "implementation of tunable_params without dispatching an Engineer agent",
    )


class ValidationCommand(_Strict):
    name: str
    command: list[str] = Field(min_length=1)
    working_directory: str = "{worktree}"
    timeout_s: float = 300
    resources: ResourceRequest = Field(default_factory=ResourceRequest)


class ValidationConfig(_Strict):
    commands: list[ValidationCommand] = Field(default_factory=list)
    check_protected_paths: bool = True


class Objective(_Strict):
    name: str
    direction: Literal["minimize", "maximize"] = "minimize"
    min_improvement_pct: float = Field(1.0, ge=0)
    noise_sigma: float = Field(
        2.0, ge=0, description="Improvement must exceed noise_sigma * relative stdev"
    )


class Constraint(_Strict):
    metric: str
    op: Literal["==", "!=", "<", "<=", ">", ">="]
    value: Any
    relative_to_baseline: bool = Field(
        False, description="Compare value as a fraction of baseline (e.g. <= 1.05)"
    )


class MetricsConfig(_Strict):
    objective: Objective
    constraints: list[Constraint] = Field(default_factory=list)
    anomaly_improvement_pct: float = 50.0
    max_peak_vram_mb: float | None = None


class SecurityConfig(_Strict):
    allowed_executables: list[str] = Field(default_factory=list)
    allowed_workdirs: list[str] = Field(default_factory=list)
    env_passthrough: list[str] = Field(
        default_factory=lambda: [
            "PATH", "HOME", "USER", "LANG", "LC_ALL", "TERM", "TMPDIR",
            "LD_LIBRARY_PATH", "CUDA_HOME", "CUDA_PATH", "PYTHONPATH", "CONDA_PREFIX",
        ]
    )
    env_deny_patterns: list[str] = Field(
        default_factory=lambda: [r"(?i)key", r"(?i)token", r"(?i)secret", r"(?i)passw", r"(?i)credential"]
    )
    protected_paths: list[str] = Field(default_factory=list)
    human_approval_for: list[Literal["accept", "stop"]] = Field(default_factory=list)


class ResearchConfig(_Strict):
    goal: str = ""
    context: str = ""
    diversify_before_stop: bool = Field(False, description="Ask for a different mechanism when one more "
                                       "non-improving iteration would reach the patience limit")
    auto_decide_clear: bool = Field(
        False, description="Bypass the coordinator:decide LLM call when the evaluator verdict is unambiguous "
                           "(clear ACCEPT or clear REJECT with no reviewer concerns/rejections)"
    )


class Config(_Strict):
    version: int = 1
    project: ProjectConfig
    research: ResearchConfig = Field(default_factory=ResearchConfig)
    vars: dict[str, str] = Field(default_factory=dict)
    harnesses: dict[str, HarnessConfig]
    roles: RolesConfig
    agents: AgentsConfig = Field(default_factory=AgentsConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    benchmark: BenchmarkConfig
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    metrics: MetricsConfig
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    evidence: EvidenceConfig = Field(default_factory=EvidenceConfig)
    hypothesis_graph: HypothesisGraphConfig = Field(default_factory=HypothesisGraphConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)

    # set by load(); not part of the YAML
    base_dir: str = Field(".", exclude=True)

    @model_validator(mode="after")
    def _check_roles(self) -> "Config":
        for role_name in ("coordinator", "engineer", "reviewer"):
            role = getattr(self.roles, role_name)
            if role.harness is not None and role.harness not in self.harnesses:
                raise ValueError(f"roles.{role_name}.harness '{role.harness}' is not defined in harnesses")
        if self.roles.coordinator.harness is None or self.roles.engineer.harness is None:
            raise ValueError("coordinator and engineer roles must have a harness")
        for h in self.evidence.routing.reviewer_pool:
            if h not in self.harnesses:
                raise ValueError(f"evidence.routing.reviewer_pool: harness '{h}' is not defined in harnesses")
        return self

    # ------------------------------------------------------------------ helpers
    def resolve(self, p: str) -> Path:
        path = Path(os.path.expanduser(p))
        return path if path.is_absolute() else (Path(self.base_dir) / path).resolve()

    @property
    def repo_path(self) -> Path:
        return self.resolve(self.project.repo)

    @property
    def state_dir(self) -> Path:
        if self.project.state_dir:
            return self.resolve(self.project.state_dir)
        base = os.environ.get("XDG_STATE_HOME", os.path.expanduser("~/.local/state"))
        return Path(base) / "researchloop" / self.project.name

    @property
    def worktree_root(self) -> Path:
        if self.project.worktree_root:
            return self.resolve(self.project.worktree_root)
        base = os.environ.get("XDG_DATA_HOME", os.path.expanduser("~/.local/share"))
        return Path(base) / "researchloop" / "worktrees" / self.project.name

    def snapshot(self) -> dict[str, Any]:
        d = self.model_dump(mode="json")
        d["base_dir"] = self.base_dir
        return d

    def content_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.snapshot(), sort_keys=True).encode()).hexdigest()

    @classmethod
    def from_snapshot(cls, d: dict[str, Any]) -> "Config":
        d = dict(d)
        base = d.pop("base_dir", ".")
        cfg = cls.model_validate(d)
        cfg.base_dir = base
        return cfg


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top-level YAML must be a mapping")
    cfg = Config.model_validate(data)
    cfg.base_dir = str(path.parent)
    return cfg


_PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def render(template: str, variables: dict[str, str]) -> str:
    """Substitute {name} placeholders. Only plain identifiers; unknown names are an error.

    Deliberately not str.format: no attribute/index access, no format specs.
    """

    def sub(m: re.Match[str]) -> str:
        key = m.group(1)
        if key not in variables:
            raise KeyError(f"unknown placeholder {{{key}}} in {template!r}")
        return str(variables[key])

    return _PLACEHOLDER.sub(sub, template)
