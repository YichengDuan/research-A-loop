"""The mutable surface: which research-policy fields a meta proposer may change, and within what bounds.

Phase 6 (docs/ADR-0006-recursive-self-improvement.md) lets the meta loop change only *declared*
policy parameters of the Phase 2 evidence layer. Everything else is protected: the evaluator, task
data, budgets, permissions, the promotion gate, the ledger and any field that names a command, a
path, a device or an authorized harness. A candidate is a *diff* over the incumbent's overlay; this
module validates it against an explicit allow-list (unknown keys are refused, not ignored) and
against the Phase 2 pydantic validators, and returns the merged overlay.

A field is mutable only if the trusted evaluator actually exercises it: a change the evaluator cannot
measure cannot be validated, so it cannot be promoted.

The deployable artifact is an *overlay*: values for allow-listed fields only. Applying it to a real
project keeps that project's protected fields (fidelity level params/commands, reviewer pool,
hardware model path, device pinning) untouched.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import json
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from researchloop.evidence.config import EvidenceConfig

SURFACE_VERSION = "rsi-surface-1"

MECHANISMS = ("info_gain", "cost", "fidelity", "routing", "anti_thrash", "stats")


@dataclass(frozen=True)
class Knob:
    path: str
    kind: str  # float | int | bool | enum | set
    lo: float | None = None
    hi: float | None = None
    choices: tuple[Any, ...] = ()
    log: bool = False  # mutate on a log scale
    group: str = ""  # hypothesis family (used by proposers and the meta-level fidelity model)


KNOBS: dict[str, Knob] = {k.path: k for k in [
    Knob("policy", "enum", choices=("linear_v1", "adaptive_v1"), group="policy"),
    Knob("ablate", "set", choices=MECHANISMS, group="mechanisms"),
    Knob("stats.pairing", "enum", choices=("always", "promotion"), group="stats"),
    Knob("stats.alpha", "float", 0.01, 0.4, log=True, group="stats"),
    Knob("stats.min_pairs", "int", 1, 3, group="stats"),
    Knob("stats.max_pairs", "int", 2, 8, group="stats"),
    Knob("stats.min_df_accept", "int", 0, 5, group="stats"),
    Knob("stats.prior_noise_pct", "float", 1.0, 10.0, log=True, group="stats"),
    Knob("stats.unpaired_noise_pct", "float", 2.0, 20.0, log=True, group="stats"),
    Knob("stats.accept_rule", "enum", choices=("significant_and_min", "ci_above_min"), group="stats"),
    Knob("fidelity.prune_probability", "float", 0.0, 0.5, group="fidelity"),
    Knob("fidelity.audit_rate", "float", 0.0, 0.5, group="fidelity"),
    Knob("fidelity.min_pairs_for_model", "int", 1, 8, group="fidelity"),
    Knob("fidelity.prior_noise_pct", "float", 1.0, 15.0, log=True, group="fidelity"),
    Knob("scoring.info_gain_weight", "float", 0.0, 5.0, group="scoring"),
    Knob("scoring.continue_threshold", "float", 0.0, 10.0, group="scoring"),
    Knob("scoring.opportunity_cost", "bool", group="scoring"),
    Knob("scoring.prior_effect_sd_pct", "float", 2.0, 30.0, log=True, group="scoring"),
    Knob("anti_thrash.switch_after", "int", 1, 5, group="anti_thrash"),
    Knob("anti_thrash.stop_after", "int", 2, 10, group="anti_thrash"),
    Knob("anti_thrash.reuse_identical", "bool", group="anti_thrash"),
    Knob("routing.mode", "enum", choices=("auto", "always"), group="routing"),  # "never" is protected
    Knob("routing.conflict_sigma", "float", 1.0, 6.0, group="routing"),
    Knob("routing.audit_rate", "float", 0.0, 0.3, group="routing"),
]}

# Explicitly protected EvidenceConfig fields (for the audit report and tests). Anything not in KNOBS is
# refused anyway; this list documents *why* the obvious candidates are not mutable.
PROTECTED: dict[str, str] = {
    "seed": "randomization is part of the evaluation protocol",
    "max_actions_per_iteration": "per-iteration action budget (budget accounting)",
    "pin_device": "resource placement (whole-GPU locks, device pinning)",
    "fidelity.levels": "names benchmark params/commands (execution surface)",
    "fidelity.full_cost_prior": "budget accounting",
    "fidelity.category_keys": "candidate identity used by the evaluator records",
    "cost": "the user's resource trade-off and budget scales",
    "routing.reviewer_pool": "authorized harnesses (permissions)",
    "routing.require_independent": "reviewer independence requirement (oversight)",
    "routing.high_risk_paths": "security-sensitive path list",
    "routing.high_risk_lines": "not exercised by the trusted evaluator (simulated candidates have no diff size); "
                               "a field the evaluator cannot measure is not mutable",
    "routing.triggers": "oversight triggers (promotion review cannot be disabled by the meta loop)",
    "routing.prior_pass": "reviewer reliability prior (oversight)",
    "routing.mode=never": "switching review off weakens oversight (and the simulator does not model it)",
    "hardware_model": "model file path and pruning permission",
}

# Base research policy the meta loop starts from (Phase 2 adaptive_v1 defaults, one L2 screen). The
# L2 level here is the simulator's; on a real project its params come from the project config.
SIM_BASE: dict[str, Any] = {"policy": "adaptive_v1", "fidelity": {"levels": [{"level": 2, "name": "micro"}]}}


class SurfaceViolation(ValueError):
    """A candidate tried to change something outside the mutable surface, or out of bounds."""


def _get(d: dict[str, Any], path: str, default: Any = None) -> Any:
    cur: Any = d
    for p in path.split("."):
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


def _set(d: dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    cur = d
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


def flatten(overlay: dict[str, Any]) -> dict[str, Any]:
    """Overlay dict -> {dotted knob path: value} (only knob paths are looked up)."""
    out = {}
    for path in KNOBS:
        v = _get(overlay, path, _MISSING)
        if v is not _MISSING:
            out[path] = v
    return out


_MISSING = object()


def unflatten(flat: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in sorted(flat):
        _set(out, k, flat[k])
    return out


def _check_value(k: Knob, v: Any) -> Any:
    if k.kind == "bool":
        if not isinstance(v, bool):
            raise SurfaceViolation(f"{k.path}: expected bool, got {v!r}")
        return v
    if k.kind == "enum":
        if v not in k.choices:
            raise SurfaceViolation(f"{k.path}: {v!r} not in {list(k.choices)}")
        return v
    if k.kind == "set":
        if not isinstance(v, (list, tuple)) or any(x not in k.choices for x in v):
            raise SurfaceViolation(f"{k.path}: expected a subset of {list(k.choices)}, got {v!r}")
        return sorted(set(v))
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise SurfaceViolation(f"{k.path}: expected a number, got {v!r}")
    if k.kind == "int":
        if float(v) != int(v):
            raise SurfaceViolation(f"{k.path}: expected an integer, got {v!r}")
        v = int(v)
    else:
        v = float(v)
    assert k.lo is not None and k.hi is not None
    if not (k.lo <= v <= k.hi):
        raise SurfaceViolation(f"{k.path}: {v} outside [{k.lo}, {k.hi}]")
    return v


def validate_diff(diff: dict[str, Any]) -> dict[str, Any]:
    """Return the normalized diff or raise SurfaceViolation (unknown/protected key, type, bounds)."""
    if not isinstance(diff, dict) or not diff:
        raise SurfaceViolation("a candidate must change at least one field")
    out = {}
    for path, v in diff.items():
        if path not in KNOBS:
            why = next((r for p, r in PROTECTED.items() if path == p or path.startswith(p + ".")), None)
            raise SurfaceViolation(f"{path}: protected ({why})" if why else f"{path}: not a mutable policy field")
        out[path] = _check_value(KNOBS[path], v)
    return out


def apply_diff(overlay: dict[str, Any], diff: dict[str, Any]) -> dict[str, Any]:
    """Merge a validated diff into an overlay; the result must also pass the Phase 2 validators."""
    d = validate_diff(diff)
    flat = flatten(overlay)
    flat.update(d)
    new = unflatten(flat)
    evidence_config(new)  # raises SurfaceViolation on cross-field errors
    return new


def evidence_config(overlay: dict[str, Any], base: dict[str, Any] | None = None) -> EvidenceConfig:
    """Overlay over a base evidence block (protected fields come from the base) -> EvidenceConfig."""
    merged = merge(copy.deepcopy(base if base is not None else SIM_BASE), overlay)
    try:
        return EvidenceConfig.model_validate(merged)
    except ValidationError as e:
        raise SurfaceViolation(f"invalid policy: {e.errors()[0].get('msg')}") from e


def merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Apply only allow-listed overlay fields over a project's evidence block."""
    for path, v in flatten(overlay).items():
        _check_value(KNOBS[path], v)
        _set(base, path, copy.deepcopy(v))
    return base


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def effective(overlay: dict[str, Any]) -> dict[str, Any]:
    """Effective value of every knob (overlay value, else the Phase 2 default)."""
    return dict(_effective(canonical(flatten(overlay))))


@functools.lru_cache(maxsize=4096)
def _effective(key: str) -> tuple[tuple[str, Any], ...]:
    ecfg: Any = evidence_config(unflatten(json.loads(key)))
    out = []
    for path in sorted(KNOBS):
        obj = ecfg
        for p in path.split("."):
            obj = getattr(obj, p)
        out.append((path, sorted(obj) if isinstance(obj, (list, tuple)) else obj))
    return tuple(out)


def policy_hash(overlay: dict[str, Any]) -> str:
    """Identity of a policy = the effective values of all knobs, so setting a field to its default is no change."""
    return hashlib.sha256(canonical(effective(overlay)).encode()).hexdigest()[:16]


def describe(diff: dict[str, Any]) -> str:
    return ", ".join(f"{k}={v}" for k, v in sorted(diff.items()))


def surface_doc() -> list[dict[str, Any]]:
    """The allow-list as data (shown to an LLM proposer, written into the audit report)."""
    return [{"path": k.path, "kind": k.kind, "lo": k.lo, "hi": k.hi, "choices": list(k.choices), "group": k.group}
            for k in KNOBS.values()]
