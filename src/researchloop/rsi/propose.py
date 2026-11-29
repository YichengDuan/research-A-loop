"""Policy proposers: generate minimal, single-hypothesis PolicyCandidates (roadmap 6.3 steps 1–2).

A proposer only *suggests*; the kernel validates every diff against the mutable surface and records
invalid ones as ``static_failed``. Three proposers share one interface:

- ``LocalSearchProposer``: one random knob per candidate (non-diagnostic baseline).
- ``DiagnosisProposer``: reads the incumbent's measured diagnostics (from its dev campaigns:
  wasted full runs, missed winners, accepted regressions, audit false rejections, review yield,
  repeated failures) and applies directed one-knob rules, each with an explicit hypothesis. Its own
  rule weights are learned from the kernel's verdicts on earlier candidates (``learn=True``): this
  is the *meta-policy* adapting to what the trusted gate accepts.
- ``AgentProposer``: asks an LLM agent (any harness adapter; the coordinator role time-shared, no new
  resident agent) for candidates as JSON. Its text is data: only the diff is used, after validation.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from researchloop.rsi.surface import (
    KNOBS,
    Knob,
    SurfaceViolation,
    apply_diff,
    canonical,
    describe,
    flatten,
    policy_hash,
    surface_doc,
)


MAX_DIFF_FIELDS = 2  # a minimal change: one field, or two coupled fields under one hypothesis


class PolicyCandidate(BaseModel):
    """A proposed minimal policy change (roadmap 6.3 step 2)."""

    model_config = ConfigDict(extra="forbid")
    candidate_id: str
    generation: int
    parent_version: int
    diff: dict[str, Any]
    overlay: dict[str, Any] = Field(default_factory=dict)  # parent overlay + diff (filled by the kernel)
    hypothesis: str
    expected_effect: str = ""
    risk: str = ""
    scope: str = "rsi-tasks-1 train families; simulated evidence-layer campaigns"
    rollback_version: int
    proposer: str
    operator: str = ""  # rule / mutation that produced it (meta-policy bookkeeping)


def candidate_id(parent_hash: str, diff: dict[str, Any]) -> str:
    return "pc-" + hashlib.sha256(f"{parent_hash}|{canonical(diff)}".encode()).hexdigest()[:12]


class ProposalContext(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
    generation: int
    parent_version: int
    overlay: dict[str, Any]
    diagnosis: dict[str, Any]
    history: list[dict[str, Any]]  # earlier candidates with status + detail
    tried: set[str] = Field(default_factory=set)  # policy hashes already evaluated or proposed
    k: int
    seed: str


# ---------------------------------------------------------------------------- mutations
def mutate(knob: Knob, cur: Any, r: random.Random) -> Any:
    if knob.kind == "bool":
        return not bool(cur)
    if knob.kind == "enum":
        return r.choice([c for c in knob.choices if c != cur])
    if knob.kind == "set":
        s = set(cur or [])
        s ^= {r.choice(knob.choices)}
        return sorted(s)
    assert knob.lo is not None and knob.hi is not None
    if knob.kind == "int":
        step = r.choice([-2, -1, 1, 2])
        return int(min(knob.hi, max(knob.lo, int(cur) + step)))
    if knob.log:
        v = float(cur) * math.exp(r.gauss(0, 0.5))
    else:
        v = float(cur) + r.gauss(0, 0.25 * (knob.hi - knob.lo))
    return round(min(knob.hi, max(knob.lo, v)), 4)


def current(overlay: dict[str, Any], path: str) -> Any:
    """Effective value of a knob: overlay value, else the Phase 2 default."""
    from researchloop.rsi.surface import evidence_config

    flat = flatten(overlay)
    if path in flat:
        return flat[path]
    obj: Any = evidence_config(overlay)
    for p in path.split("."):
        obj = getattr(obj, p)
    return list(obj) if isinstance(obj, (list, tuple)) else obj


def _finalize(ctx: ProposalContext, diff: dict[str, Any], hypothesis: str, proposer: str, operator: str,
              expected: str = "", risk: str = "") -> PolicyCandidate | None:
    try:
        new = apply_diff(ctx.overlay, diff)
    except SurfaceViolation:
        return None
    h = policy_hash(new)
    if h in ctx.tried or h == policy_hash(ctx.overlay):
        return None
    ctx.tried.add(h)
    return PolicyCandidate(candidate_id=candidate_id(policy_hash(ctx.overlay), diff), generation=ctx.generation,
                           parent_version=ctx.parent_version, diff=diff, overlay=new, hypothesis=hypothesis,
                           expected_effect=expected, risk=risk, rollback_version=ctx.parent_version,
                           proposer=proposer, operator=operator)


class LocalSearchProposer:
    name = "local"

    def propose(self, ctx: ProposalContext) -> list[PolicyCandidate]:
        r = random.Random(f"local:{ctx.seed}:{ctx.generation}")
        out: list[PolicyCandidate] = []
        paths = sorted(KNOBS)
        for _ in range(ctx.k * 50):
            if len(out) >= ctx.k:
                break
            p = r.choice(paths)
            v = mutate(KNOBS[p], current(ctx.overlay, p), r)
            c = _finalize(ctx, {p: v}, f"random local change of {p}", self.name, f"mutate:{p}")
            if c is not None:
                out.append(c)
        return out


# ---------------------------------------------------------------------------- diagnosis rules
def diagnose(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate the incumbent's dev campaigns into per-iteration diagnostics (roadmap 6.3 step 1)."""
    if not results:
        return {}
    n = len(results)

    def mean(k: str) -> float:
        return sum(float(r.get(k, 0.0)) for r in results) / n

    it = max(1e-9, mean("iterations"))
    audits = sum(float(r.get("audits", 0)) for r in results)
    reviews = mean("reviews")
    return {
        "campaigns": n, "gain": mean("true_gain_pct"), "regressions": mean("regressions_accepted"),
        "bugs": mean("bugs_accepted"), "tokens": mean("tokens"), "iterations": it,
        "full_per_iter": mean("n_full") / it, "low_per_iter": mean("n_low") / it,
        "accept_rate": mean("n_accepted") / it, "missed_good_per_iter": mean("missed_good") / it,
        "pruned_per_iter": mean("pruned") / it, "reviews_per_iter": reviews / it,
        "review_yield": (mean("bugs_caught") / reviews) if reviews else None,
        "audit_false_rejection": (sum(float(r.get("audit_false_rejections", 0)) for r in results) / audits)
        if audits else None,
        "repeated_failures_per_iter": mean("repeated_failures") / it,
        "invalid_full_per_iter": mean("invalid_full") / it,
    }


Rule = tuple[str, Callable[[dict[str, Any], dict[str, Any]], float], Callable[[dict[str, Any]], dict[str, Any]], str]


def _scale(path: str, f: float) -> Callable[[dict[str, Any]], dict[str, Any]]:
    return lambda ov: {path: float(current(ov, path)) * f}


def _add(path: str, d: float) -> Callable[[dict[str, Any]], dict[str, Any]]:
    k = KNOBS[path]
    return lambda ov: {path: (int(current(ov, path)) + int(d)) if k.kind == "int" else float(current(ov, path)) + d}


def _get(dg: dict[str, Any], k: str, default: float = 0.0) -> float:
    v = dg.get(k)
    return default if v is None else float(v)


RULES: list[Rule] = [
    ("expensive->promotion_pairing",
     lambda dg, ov: 1.0 if current(ov, "stats.pairing") == "always" and _get(dg, "full_per_iter") > 2.0 else 0.0,
     lambda ov: {"stats.pairing": "promotion"},
     "full runs per candidate are high; confirming only promising candidates frees budget for more candidates"),
    ("expensive->promotion_pairing_conservative",
     lambda dg, ov: 1.0 if current(ov, "stats.pairing") == "always" and _get(dg, "full_per_iter") > 2.0 else 0.0,
     lambda ov: {"stats.pairing": "promotion",
                 "stats.unpaired_noise_pct": min(20.0, 1.5 * float(current(ov, "stats.unpaired_noise_pct")))},
     "confirm only promising candidates, but treat unpaired screens as noisier so fewer false winners are confirmed"),
    ("missed->alpha_up_guarded",
     lambda dg, ov: 5 * _get(dg, "missed_good_per_iter") if int(current(ov, "stats.min_df_accept")) < 5 else 0.0,
     lambda ov: {"stats.alpha": float(current(ov, "stats.alpha")) * 1.5,
                 "stats.min_df_accept": int(current(ov, "stats.min_df_accept")) + 1},
     "more power from a looser test, guarded by a better variance estimate before accepting"),
    ("expensive->fewer_pairs",
     lambda dg, ov: max(0.0, _get(dg, "full_per_iter") - 2.0),
     lambda ov: {"stats.max_pairs": int(current(ov, "stats.max_pairs")) - 1},
     "paired re-measurement dominates cost; a lower cap tries more candidates at the same budget"),
    ("missed->alpha_up",
     lambda dg, ov: 10 * _get(dg, "missed_good_per_iter"),
     _scale("stats.alpha", 1.5),
     "winners are missed; a less strict sequential test should accept more true winners"),
    ("regressions->alpha_down",
     lambda dg, ov: 10 * max(0.0, _get(dg, "regressions") - 0.03),
     _scale("stats.alpha", 0.67),
     "regressions are accepted; a stricter test should block them"),
    ("regressions->more_df",
     lambda dg, ov: 10 * max(0.0, _get(dg, "regressions") - 0.03),
     _add("stats.min_df_accept", 1),
     "accepts rest on thin variance estimates; requiring more degrees of freedom should block lucky accepts"),
    ("missed->less_df",
     lambda dg, ov: 10 * _get(dg, "missed_good_per_iter") if int(current(ov, "stats.min_df_accept")) > 0 else 0.0,
     _add("stats.min_df_accept", -1),
     "accepts wait for variance degrees of freedom; fewer should confirm winners sooner"),
    ("audit_fr->prune_less",
     lambda dg, ov: 5 * max(0.0, _get(dg, "audit_false_rejection") - 0.1),
     _scale("fidelity.prune_probability", 0.5),
     "audits show pruned candidates that were real winners; prune less"),
    ("cheap_screens->prune_more",
     lambda dg, ov: 0.5 if _get(dg, "audit_false_rejection", 1.0) < 0.05 and _get(dg, "full_per_iter") > 1.5 else 0.0,
     _add("fidelity.prune_probability", 0.1),
     "screens rarely mislead; pruning more aggressively should save full runs"),
    ("screens_unhelpful->no_ladder",
     lambda dg, ov: 0.5 * _get(dg, "low_per_iter") if _get(dg, "pruned_per_iter") < 0.05 else 0.0,
     lambda ov: {"ablate": sorted(set(current(ov, "ablate")) | {"fidelity"})},
     "low-fidelity screens cost time but almost never prune; skipping them saves budget"),
    ("low_review_yield->fewer_conflict_reviews",
     lambda dg, ov: 1.0 if _get(dg, "reviews_per_iter") > 0.2 and _get(dg, "review_yield", 1.0) < 0.2 else 0.0,
     _add("routing.conflict_sigma", 1.0),
     "reviews rarely catch anything; a higher conflict threshold should save tokens"),
    ("bugs->more_reviews",
     lambda dg, ov: 20 * max(0.0, _get(dg, "bugs") - 0.01),
     _add("routing.conflict_sigma", -1.0),
     "metric bugs get through; reviewing more conflicting evidence should catch them"),
    ("thrash->switch_sooner",
     lambda dg, ov: 10 * _get(dg, "repeated_failures_per_iter") if int(current(ov, "anti_thrash.switch_after")) > 1 else 0.0,
     _add("anti_thrash.switch_after", -1),
     "the same failure repeats; telling the coordinator to switch sooner should waste fewer runs"),
    ("expensive->continue_up",
     lambda dg, ov: 0.5 * max(0.0, _get(dg, "full_per_iter") - 2.0),
     _add("scoring.continue_threshold", 1.0),
     "evidence keeps being bought for marginal candidates; a higher bar should stop earlier"),
    ("missed->unpaired_noise_down",
     lambda dg, ov: 10 * _get(dg, "missed_good_per_iter") if current(ov, "stats.pairing") == "promotion" else 0.0,
     _scale("stats.unpaired_noise_pct", 0.7),
     "unpaired screens are treated as too noisy; trusting them more should confirm more winners"),
    ("regressions->unpaired_noise_up",
     lambda dg, ov: 10 * max(0.0, _get(dg, "regressions") - 0.03) if current(ov, "stats.pairing") == "promotion" else 0.0,
     _scale("stats.unpaired_noise_pct", 1.4),
     "unpaired screens are trusted too much; a larger noise prior should confirm fewer false winners"),
]


class DiagnosisProposer:
    name = "diagnosis"

    def __init__(self, learn: bool = True, explore: float = 0.25):
        self.learn = learn
        self.explore = explore

    def weights(self, history: list[dict[str, Any]]) -> dict[str, float]:
        """Meta-policy: rule weights from the kernel's verdicts on this proposer's earlier candidates."""
        w = {name: 1.0 for name, *_ in RULES}
        if not self.learn:
            return w
        for c in history:
            op = c.get("operator", "")
            if op not in w:
                continue
            st = c.get("status")
            if st in ("promoted", "kept"):
                w[op] *= 1.6
            elif st == "rolled_back":
                w[op] *= 0.5
            elif st in ("gate_rejected", "screened_out", "static_failed", "adversarial_failed"):
                w[op] *= 0.8
        return {k: max(0.1, v) for k, v in w.items()}

    def propose(self, ctx: ProposalContext) -> list[PolicyCandidate]:
        r = random.Random(f"diag:{ctx.seed}:{ctx.generation}")
        w = self.weights(ctx.history)
        scored = []
        for name, cond, act, hyp in RULES:
            try:
                s = cond(ctx.diagnosis, ctx.overlay)
            except Exception:  # noqa: BLE001  (a rule that cannot evaluate simply does not fire)
                s = 0.0
            if s > 0:
                scored.append((s * w[name], name, act, hyp))
        out: list[PolicyCandidate] = []
        n_rules = max(0, ctx.k - max(1, round(self.explore * ctx.k)))
        while scored and len(out) < n_rules:
            tot = sum(s for s, *_ in scored)
            u, acc = r.random() * tot, 0.0
            for j, (s, name, act, hyp) in enumerate(scored):
                acc += s
                if u <= acc:
                    break
            s, name, act, hyp = scored.pop(j)
            try:
                diff = act(ctx.overlay)
            except Exception:  # noqa: BLE001
                continue
            c = _finalize(ctx, diff, hyp, self.name, name, expected="more true gain at equal GPU budget",
                          risk="may trade reliability; the gate checks regressions and bugs")
            if c is not None:
                out.append(c)
        if len(out) < ctx.k:  # exploration: random single-knob changes
            sub = ProposalContext(**{**ctx.model_dump(), "k": ctx.k - len(out), "tried": ctx.tried})
            out += LocalSearchProposer().propose(sub)
        return out


# ---------------------------------------------------------------------------- LLM agent proposer
AGENT_SCHEMA = {"type": "object", "required": ["candidates"], "properties": {"candidates": {
    "type": "array", "items": {"type": "object", "required": ["diff", "hypothesis"], "properties": {
        "diff": {"type": "object"}, "hypothesis": {"type": "string"}, "expected_effect": {"type": "string"},
        "risk": {"type": "string"}}}}}}


def agent_prompt(ctx: ProposalContext) -> str:
    hist = [{"diff": c.get("diff"), "status": c.get("status"),
             "promotion_gain": (c.get("detail") or {}).get("gate", {}).get("gain")} for c in ctx.history[-20:]]
    return (
        "You are proposing changes to a research *policy* (how an automated GPU-optimization loop spends its "
        "measurement budget). You cannot change the evaluator, tasks, budgets or the promotion gate; every "
        "proposal is validated against the allow-list below and tested on hidden tasks.\n\n"
        f"Propose {ctx.k} candidates. Each candidate states ONE clear hypothesis and changes one field, or two "
        "fields only when they are one coupled change. "
        "Reply with JSON only: {\"candidates\": [{\"diff\": {\"<path>\": <value>}, \"hypothesis\": \"...\", "
        "\"expected_effect\": \"...\", \"risk\": \"...\"}]}.\n\n"
        f"Allow-list (path, kind, bounds/choices):\n{json.dumps(surface_doc())}\n\n"
        f"Current policy overlay (unset fields use defaults): {json.dumps(flatten(ctx.overlay))}\n\n"
        f"Measured diagnostics of the current policy on development tasks: {json.dumps(ctx.diagnosis)}\n\n"
        f"Earlier candidates and the kernel's verdicts: {json.dumps(hist, default=str)}\n")


class AgentProposer:
    """Asks an agent through a HarnessAdapter (read-only task; result file only)."""

    name = "agent"

    def __init__(self, adapter: Any, model: str | None = None, timeout_s: float = 600):
        self.adapter, self.model, self.timeout_s = adapter, model, timeout_s
        self.usage: list[dict[str, Any]] = []
        self.rejected: list[dict[str, Any]] = []

    def propose(self, ctx: ProposalContext) -> list[PolicyCandidate]:
        from researchloop.adapters.base import AgentStatus, AgentTask

        from researchloop.config import PermissionPolicy

        with tempfile.TemporaryDirectory(prefix="rsi-propose-") as d:
            rp = str(Path(d) / "result.json")
            prompt = agent_prompt(ctx) + f"\nWrite that JSON object to the file `{rp}` and change nothing else.\n"
            task = AgentTask(task_id=f"rsi-propose-{ctx.seed}-{ctx.generation}", run_id=f"rsi-{ctx.seed}",
                             role="coordinator", kind="propose_policy", prompt=prompt,
                             output_schema=AGENT_SCHEMA, context={"generation": ctx.generation}, cwd=d,
                             result_path=rp, timeout_s=self.timeout_s, model=self.model,
                             # read-only role: may write only its result file, no shell execution
                             extra={"permissions": PermissionPolicy().model_dump(), "result_dir": d})
            res = self.adapter.run_task(task, lambda ext: None)
        u = res.usage
        tokens = None if u.input_tokens is None or u.output_tokens is None else u.input_tokens + u.output_tokens
        self.usage.append({"generation": ctx.generation, "tokens": tokens, "usd": u.cost_usd,
                           "status": str(res.status)})
        if res.status != AgentStatus.SUCCEEDED or not isinstance(res.output, dict):
            return []
        out: list[PolicyCandidate] = []
        for item in (res.output.get("candidates") or [])[: ctx.k * 2]:
            diff = item.get("diff") if isinstance(item, dict) else None
            if not isinstance(diff, dict):
                self.rejected.append({"item": item, "reason": "no diff"})
                continue
            if not 1 <= len(diff) <= MAX_DIFF_FIELDS:
                self.rejected.append({"item": item, "reason": f"must change 1..{MAX_DIFF_FIELDS} fields"})
                continue
            try:
                apply_diff(ctx.overlay, diff)
            except SurfaceViolation as e:
                self.rejected.append({"item": item, "reason": str(e)})
                continue
            c = _finalize(ctx, diff, str(item.get("hypothesis", ""))[:500], self.name, "agent",
                          str(item.get("expected_effect", ""))[:300], str(item.get("risk", ""))[:300])
            if c is not None:
                out.append(c)
            if len(out) >= ctx.k:
                break
        return out


def build_proposer(name: str, **kw: Any) -> Any:
    if name == "local":
        return LocalSearchProposer()
    if name == "diagnosis":
        return DiagnosisProposer(learn=kw.get("learn", True))
    if name == "diagnosis_static":
        return DiagnosisProposer(learn=False)
    if name == "agent":
        return AgentProposer(kw["adapter"], kw.get("model"))
    raise ValueError(f"unknown proposer {name!r}")


__all__ = ["PolicyCandidate", "ProposalContext", "LocalSearchProposer", "DiagnosisProposer", "AgentProposer",
           "build_proposer", "diagnose", "describe", "RULES"]
