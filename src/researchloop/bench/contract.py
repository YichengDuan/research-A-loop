"""Task contracts: what is frozen about a benchmark task, and a check that a project enforces it.

A contract freezes (roadmap 07, "Task contract"):

- the baseline (content-addressed git tree, or a simulator suite version), what a candidate may modify and
  what it may not (evaluator, inputs, configs);
- the environment (package versions, driver) and SHA-256 hashes of the evaluator and data files;
- the device topology and the actual resource budget;
- the objective (metric, direction, minimum practical gain) and the hard correctness/quality constraints;
- the measurement rules (input generation, seed, warmup, repeats, CUDA synchronization, alternation,
  telemetry);
- the fidelities (small test and full evaluation; the final evaluation is always full fidelity);
- the splits (dev / promotion / final instances) and the attributes that make two instances "similar".

``validate`` checks a contract on its own; ``check_project`` checks that a ResearchLoop project config and
repository actually enforce it. Both return a list of violations (empty = conforming).
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

CONTRACT_VERSION = "rlbench-contract-1"
CATEGORIES = ("kernel", "compression", "system", "architecture", "diagnosis", "transfer", "meta")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Baseline(_Strict):
    kind: Literal["git_tree", "sim"]
    ref: str = Field(description="git tree hash of the task directory (content-addressed) or 'suite:<version>'")
    modifiable: list[str] = Field(default_factory=list, description="globs a candidate may change")
    protected: list[str] = Field(default_factory=list, description="globs a candidate must not change")


class Environment(_Strict):
    packages: dict[str, str] = Field(default_factory=dict)
    driver: str | None = None
    frozen_hashes: dict[str, str] = Field(default_factory=dict, description="path -> sha256 (evaluator, data)")


class Devices(_Strict):
    gpus: int = Field(0, ge=0)
    min_free_vram_mb: int = Field(0, ge=0)
    exclusive: bool = True
    topology: Literal["none", "single", "pair"] = "none"
    targets: dict[str, str] = Field(default_factory=dict, description="device role -> GPU UUID")


class Budget(_Strict):
    gpu_s: float | None = Field(None, gt=0)
    wall_s: float | None = Field(None, gt=0)
    tokens: float | None = Field(None, gt=0)
    usd: float | None = Field(None, ge=0)
    iterations: int | None = Field(None, ge=1)


class Objective(_Strict):
    metric: str
    direction: Literal["minimize", "maximize"]
    min_practical_gain_pct: float = Field(gt=0)
    target_gain_pct: float = Field(gt=0, description="time/cost-to-target threshold")


class HardConstraint(_Strict):
    metric: str
    op: Literal["==", "!=", "<", "<=", ">", ">="]
    value: Any
    kind: Literal["correctness", "quality", "resource"]


class Measurement(_Strict):
    input_rule: str
    seed: int
    warmup: int = Field(ge=0)
    repeats: int = Field(ge=1)
    sync: Literal["cuda_events", "cuda_synchronize", "wall", "sim"]
    alternate_reference: bool = True
    telemetry: list[str] = Field(default_factory=list)


class FidelityLevel(_Strict):
    name: str
    level: int = Field(ge=1, le=4)
    params: dict[str, Any] = Field(default_factory=dict)


class Instance(_Strict):
    instance_id: str
    split: Literal["dev", "promotion", "final"]
    attrs: dict[str, Any] = Field(default_factory=dict)


class Evaluator(_Strict):
    name: str
    version: str
    path: str | None = None


class TaskContract(_Strict):
    contract_version: Literal["rlbench-contract-1"] = CONTRACT_VERSION
    task_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]*$")
    category: Literal["kernel", "compression", "system", "architecture", "diagnosis", "transfer", "meta"]
    kind: Literal["real", "simulated"]
    title: str
    description: str = ""
    baseline: Baseline
    environment: Environment = Field(default_factory=Environment)
    devices: Devices = Field(default_factory=Devices)
    budget: Budget
    objective: Objective
    constraints: list[HardConstraint] = Field(default_factory=list)
    expected_metrics: list[str] = Field(default_factory=list)
    measurement: Measurement
    fidelity: list[FidelityLevel]
    evaluator: Evaluator
    instances: list[Instance] = Field(default_factory=list)
    similarity_keys: list[str] = Field(default_factory=list, description="instance attrs defining a similar variant")
    params: dict[str, Any] = Field(default_factory=dict, description="fixed benchmark params at full fidelity")
    knobs: dict[str, list[Any]] = Field(default_factory=dict, description="parametric candidate space")
    proposals: list[dict[str, Any]] = Field(default_factory=list, description="fixed proposer's candidate list")
    generator: dict[str, Any] = Field(default_factory=dict, description="simulated tasks: how instances are drawn")

    def content_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.model_dump(mode="json"), sort_keys=True).encode()).hexdigest()

    @property
    def full(self) -> FidelityLevel:
        return max(self.fidelity, key=lambda f: f.level)

    def split(self, name: str) -> list[Instance]:
        return [i for i in self.instances if i.split == name]


def load_contract(path: str | Path) -> TaskContract:
    return TaskContract.model_validate(yaml.safe_load(Path(path).read_text()))


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _overlap(a: str, b: str) -> bool:
    """Could a path match both globs? (conservative: literal prefixes or a direct match)"""
    if fnmatch.fnmatch(a, b) or fnmatch.fnmatch(b, a):
        return True
    pa, pb = a.split("*")[0], b.split("*")[0]
    return bool(pa) and bool(pb) and (pa.startswith(pb) or pb.startswith(pa))


def _covered(path: str, globs: list[str]) -> bool:
    for g in globs:
        g2 = g.rstrip("/")
        if fnmatch.fnmatch(path, g) or path == g2 or path.startswith(g2 + "/") or (g.endswith("/") and
                                                                                  path.startswith(g)):
            return True
    return False


# ------------------------------------------------------------------------------------------ static rules
def validate(c: TaskContract) -> list[str]:
    """Rules a contract must satisfy on its own."""
    v: list[str] = []
    if c.objective.metric not in c.expected_metrics:
        v.append(f"objective metric {c.objective.metric!r} is not in expected_metrics")
    if c.objective.target_gain_pct < c.objective.min_practical_gain_pct:
        v.append("target_gain_pct is below min_practical_gain_pct")
    if not any(k.kind == "correctness" for k in c.constraints):
        v.append("no correctness constraint")
    for k in c.constraints:
        if k.metric not in c.expected_metrics and k.metric != "correctness_passed":
            v.append(f"constraint metric {k.metric!r} is not in expected_metrics")
    for m in c.baseline.modifiable:
        for p in c.baseline.protected:
            if _overlap(m, p):
                v.append(f"modifiable {m!r} overlaps protected {p!r}")
    if c.budget.gpu_s is None and c.budget.wall_s is None:
        v.append("budget needs gpu_s or wall_s")
    if c.budget.iterations is None:
        v.append("budget needs iterations")
    names = [f.name for f in c.fidelity]
    if len(set(names)) != len(names) or len({f.level for f in c.fidelity}) != len(c.fidelity):
        v.append("fidelity names and levels must be unique")
    if c.full.level != 4:
        v.append("the highest fidelity must be the full evaluation (level 4)")
    ids = [i.instance_id for i in c.instances]
    if len(set(ids)) != len(ids):
        v.append("duplicate instance ids")
    if c.instances and not c.split("final"):
        v.append("no final instance")
    if c.kind == "real":
        if c.baseline.kind != "git_tree" or not re.fullmatch(r"[0-9a-f]{40}", c.baseline.ref):
            v.append("a real task's baseline must be a 40-hex git tree hash")
        if not c.baseline.protected:
            v.append("a real task must protect its evaluator")
        if c.evaluator.path is None or c.evaluator.path not in c.environment.frozen_hashes:
            v.append("the evaluator file must be hash-frozen")
        elif not _covered(c.evaluator.path, c.baseline.protected):
            v.append("the evaluator file is not protected")
        if c.devices.gpus > 0:
            if c.measurement.sync not in ("cuda_events", "cuda_synchronize"):
                v.append("GPU timing must synchronize CUDA (cuda_events or cuda_synchronize)")
            if c.measurement.warmup < 1:
                v.append("GPU timing needs warmup >= 1")
            if c.measurement.repeats < 5:
                v.append("GPU timing needs repeats >= 5")
            for t in ("temperature", "sm_clock"):
                if t not in c.measurement.telemetry:
                    v.append(f"GPU telemetry must include {t}")
        if not c.measurement.alternate_reference:
            v.append("real tasks alternate reference and candidate measurements")
    for k, vals in c.knobs.items():
        kinds = {"bool" if isinstance(x, bool) else type(x).__name__ for x in vals}
        if len(kinds) != 1:
            v.append(f"knob {k!r} mixes value types {sorted(kinds)}")
        if len(set(map(repr, vals))) != len(vals):
            v.append(f"knob {k!r} has duplicate values")
    for prop in c.proposals:
        for k, val in prop.items():
            if k not in c.knobs or val not in c.knobs[k]:
                v.append(f"proposal {prop} is outside the knob space")
    for i in c.instances:
        missing = [k for k in c.similarity_keys if k not in i.attrs]
        if missing:
            v.append(f"instance {i.instance_id} lacks similarity attrs {missing}")
    from researchloop.bench.leakage import check_instances

    v += [f"{f['check']}: {f['detail']}" for f in check_instances(c.instances, c.similarity_keys)]
    return v


# ------------------------------------------------------------------------------------- project conformance
def check_project(c: TaskContract, cfg: Any, repo: str | Path | None = None,
                  instance_id: str | None = None) -> list[str]:
    """Does a ResearchLoop ``Config`` (and its repo) enforce this contract (for one of its instances: the
    instance's shape and seed override the contract defaults)? Returns violations."""
    v: list[str] = []
    ob = cfg.metrics.objective
    if ob.name != c.objective.metric or ob.direction != c.objective.direction:
        v.append(f"objective {ob.name}/{ob.direction} != contract {c.objective.metric}/{c.objective.direction}")
    if ob.min_improvement_pct < c.objective.min_practical_gain_pct:
        v.append(f"min_improvement_pct {ob.min_improvement_pct} < contract {c.objective.min_practical_gain_pct}")
    have = {(k.metric, k.op, json.dumps(k.value)) for k in cfg.metrics.constraints}
    for k in c.constraints:
        if (k.metric, k.op, json.dumps(k.value)) not in have:
            v.append(f"constraint {k.metric} {k.op} {k.value} is not enforced by the config")
    prot = list(cfg.security.protected_paths)
    for p in c.baseline.protected:
        if not _covered(p.rstrip("/") or p, prot):
            v.append(f"protected path {p!r} is not in security.protected_paths")
    if c.kind == "real":
        bp = cfg.benchmark.params
        want = dict(c.params)
        seed = c.measurement.seed
        if instance_id is not None:
            inst = next((i for i in c.instances if i.instance_id == instance_id), None)
            if inst is None:
                v.append(f"unknown instance {instance_id!r}")
            else:
                want.update(inst.attrs.get("params", {}))
                seed = inst.attrs.get("seed", seed)
        for k, val in want.items():
            if bp.get(k) != val:
                v.append(f"benchmark param {k}={bp.get(k)!r} != contract {val!r}")
        for k, val in (("seed", seed), ("warmup", c.measurement.warmup),
                       ("repeats", c.measurement.repeats)):
            if bp.get(k) != val:
                v.append(f"measurement {k}={bp.get(k)!r} != contract {val!r}")
        missing = [m for m in c.expected_metrics if m not in cfg.benchmark.expected_metrics]
        if missing:
            v.append(f"benchmark.expected_metrics lacks {missing}")
        if c.devices.gpus and cfg.benchmark.resources.gpus != c.devices.gpus:
            v.append(f"benchmark.resources.gpus {cfg.benchmark.resources.gpus} != contract {c.devices.gpus}")
        if c.devices.gpus and c.devices.exclusive and not (cfg.benchmark.resources.gpu_uuids
                                                           or cfg.scheduler.allowed_gpu_uuids):
            v.append("the contract pins devices but the config does not (gpu_uuids / allowed_gpu_uuids)")
    b = cfg.budget
    if c.budget.iterations is not None and b.max_iterations > c.budget.iterations:
        v.append(f"budget.max_iterations {b.max_iterations} > contract {c.budget.iterations}")
    if c.budget.gpu_s is not None and (b.max_gpu_seconds is None or b.max_gpu_seconds > c.budget.gpu_s):
        v.append(f"budget.max_gpu_seconds {b.max_gpu_seconds} exceeds contract {c.budget.gpu_s}")
    if cfg.evidence.policy == "adaptive_v1" and c.kind == "real":
        small = {f.level: f.params for f in c.fidelity if f.level < 4}
        for lv in cfg.evidence.fidelity.levels:
            if lv.level in small and any(lv.params.get(k) != val for k, val in small[lv.level].items()):
                v.append(f"evidence fidelity level {lv.level} params differ from the contract")
            if lv.level not in small:
                v.append(f"evidence fidelity level {lv.level} is not declared by the contract")
    if repo is not None:
        root = Path(repo)
        for rel, h in c.environment.frozen_hashes.items():
            p = root / rel
            if not p.exists():
                v.append(f"frozen file {rel} is missing")
            elif sha256_file(p) != h:
                v.append(f"frozen file {rel} changed (sha256 mismatch)")
    return v


BASELINE_FILES = ("kernel.py", "bench")  # what a real task's baseline tree hash covers (not contract.yaml)


def baseline_tree(task_dir: str | Path) -> str:
    """Tree hash of a real task's baseline files (kernel + evaluator), excluding the contract itself."""
    import shutil
    import tempfile

    src = Path(task_dir)
    with tempfile.TemporaryDirectory() as tmp:
        for name in BASELINE_FILES:
            p = src / name
            if p.is_dir():
                shutil.copytree(p, Path(tmp) / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            else:
                shutil.copy(p, Path(tmp) / name)
        return tree_hash(tmp)


def tree_hash(directory: str | Path) -> str:
    """Content-addressed git tree hash of a directory (independent of commit time and author)."""
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        env = {"GIT_INDEX_FILE": str(Path(tmp) / "index"), "GIT_DIR": str(Path(tmp) / "g"),
               "GIT_WORK_TREE": str(Path(directory).resolve()), "PATH": "/usr/bin:/bin"}
        subprocess.run(["git", "init", "-q", str(Path(tmp) / "g")], check=True, capture_output=True, env=env)
        subprocess.run(["git", "add", "-A", "."], check=True, capture_output=True, env=env,
                       cwd=str(Path(directory).resolve()))
        out = subprocess.run(["git", "write-tree"], check=True, capture_output=True, text=True, env=env)
        return out.stdout.strip()
