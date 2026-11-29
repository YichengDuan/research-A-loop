"""Evidence-triggered review and harness routing.

The Reviewer is called only when the evidence asks for it (anomalous speed-up, numerical or
quality failure, conflicting evidence, a high-risk diff, a final promotion, or a random audit),
or always/never under the human override `routing.mode`. Among the *authorized* reviewer
harnesses, the router models Model x Harness x Role x Task with a conservative Beta prior on
the pass rate (this run's agent_tasks only) and Thompson-samples one, preferring reviewers that
are independent of the engineer (same command + model is never treated as independent).
"""

from __future__ import annotations

import hashlib
import random
from typing import Any

from researchloop.evidence.actions import ActionKind, ActionSpec, CostVector
from researchloop.evidence.config import EvidenceConfig


def identity(harness_name: str, harness_cfg: dict[str, Any] | None, model: str | None) -> str:
    """What makes two reviewers the same reviewer: the agent program and the model."""
    opts = (harness_cfg or {}).get("options") or {}
    prog = opts.get("command") or opts.get("agent") or (harness_cfg or {}).get("type") or harness_name
    if isinstance(prog, list):
        prog = " ".join(prog[:2])
    return f"{prog}|{model or opts.get('model') or 'default'}"


def deterministic_rng(*parts: Any) -> random.Random:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def uniform(*parts: Any) -> float:
    return deterministic_rng(*parts).random()


def harness_stats(rows: list[dict[str, Any]], prior: tuple[float, float]) -> dict[str, dict[str, Any]]:
    """rows: agent task rows {harness, role, kind, status, tokens}. Keyed by harness."""
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        s = out.setdefault(r["harness"], {"succ": 0, "fail": 0, "tokens": [], "n": 0})
        s["n"] += 1
        if r["status"] == "succeeded":
            s["succ"] += 1
        elif r["status"] in ("failed", "interrupted"):
            s["fail"] += 1
        if r.get("tokens") is not None:
            s["tokens"].append(r["tokens"])
    for s in out.values():
        s["alpha"], s["beta"] = prior[0] + s["succ"], prior[1] + s["fail"]
        s["mean_tokens"] = (sum(s["tokens"]) / len(s["tokens"])) if s["tokens"] else None
    return out


def triggers(cfg: EvidenceConfig, ev: dict[str, Any] | None, outcome: dict[str, Any] | None,
             diff: dict[str, Any] | None, phase1_triggers: list[str], key: str) -> list[str]:
    """Which evidence triggers fire for this candidate (in auto mode)."""
    rc = cfg.routing
    ev = ev or {}
    out = outcome or {}
    reasons: list[str] = []
    want = set(rc.triggers)
    if "anomaly" in want and ev.get("anomaly"):
        reasons.append("anomaly")
    if "quality_failure" in want and ev.get("valid") and out.get("terminal") != "prune" and (
            not ev.get("correctness_passed", True) or not ev.get("all_constraints_passed", True)):
        # a failed constraint already blocks ACCEPT; review only if the candidate otherwise looked good
        if (ev.get("improvement_vs_best_pct") or 0) > 0:
            reasons.append("quality_failure")
    if "conflict" in want:
        pred = out.get("predicted_full")
        paired = out.get("paired") or {}
        obs = paired.get("mean")
        if pred and obs is not None and pred.get("scale"):
            z = abs(obs - pred["mean"]) / pred["scale"]
            if z >= rc.conflict_sigma:
                reasons.append("conflict")
        single = ev.get("phase1_acceptable")
        if single is not None and paired.get("verdict") in ("accept", "futile") and \
                bool(single) != (paired.get("verdict") == "accept"):
            reasons.append("conflict")
    if "high_risk" in want and diff:
        if diff.get("lines", 0) >= rc.high_risk_lines or diff.get("risky_files"):
            reasons.append("high_risk")
    if "promotion" in want and ev.get("acceptable"):
        reasons.append("promotion")
    if "audit" in want and rc.audit_rate > 0 and uniform(cfg.seed, key, "review-audit") < rc.audit_rate:
        reasons.append("audit")
    return sorted(set(reasons))


def choose_reviewer(cfg: EvidenceConfig, pool: list[dict[str, Any]], engineer_identity: str,
                    stats: dict[str, dict[str, Any]], key: str) -> tuple[dict[str, Any] | None, list[ActionSpec]]:
    """pool: [{harness, identity}] authorized reviewers. Returns (choice, scored candidates)."""
    rng = deterministic_rng(cfg.seed, key, "reviewer")
    cands: list[ActionSpec] = []
    choice, best = None, None
    any_independent = any(p["identity"] != engineer_identity for p in pool)
    for p in pool:
        s = stats.get(p["harness"]) or {"alpha": cfg.routing.prior_pass[0], "beta": cfg.routing.prior_pass[1],
                                          "mean_tokens": None, "n": 0}
        independent = p["identity"] != engineer_identity
        sample = rng.betavariate(s["alpha"], s["beta"])
        tokens = s.get("mean_tokens")
        cost = CostVector(gpu_s=0.0, wall_s=None, tokens=tokens, usd=None)
        norm = (tokens / cfg.cost.scales["tokens"] * cfg.cost.weights.get("tokens", 0)
                if tokens is not None else cfg.cost.unknown_penalty)
        score = sample / (cfg.cost.epsilon + norm)
        feasible, why = True, None
        if not independent and (cfg.routing.require_independent or any_independent):
            feasible, why = False, ("same agent program and model as the engineer: not an independent review"
                                    if cfg.routing.require_independent else
                                    "an independent reviewer is available")
        a = ActionSpec(action=ActionKind.REVIEW, role="reviewer", harness=p["harness"], estimated_cost=cost,
                       normalized_cost=norm, expected_utility=sample, uncertainty=None, score=score,
                       feasible=feasible, infeasible_reason=why,
                       reason=f"pass-rate sample {sample:.2f} from Beta({s['alpha']:.0f},{s['beta']:.0f}), "
                              f"{'independent' if independent else 'NOT independent'} of the engineer")
        cands.append(a)
        if feasible and (best is None or score > best):
            best, choice = score, {**p, "independent": independent}
    return choice, cands
