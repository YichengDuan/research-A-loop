"""The meta loop: propose -> check -> screen -> independent promotion gate -> canary/rollback, per generation.

Roadmap 6.1/6.3. The **trusted kernel** (this module's ``MetaLoop`` with ``Registry``, ``Evaluator``,
``gate`` and ``surface``) owns versions, budgets, task splits, evaluation and promotion. Proposers and
screening only suggest. The frozen ``MetaConfig`` is hashed into the registry when the run is created;
resuming with a different config is refused. Each generation:

1. **Diagnose** the incumbent on this generation's fresh development tasks.
2. **Propose** k single-hypothesis candidates (proposer = local | diagnosis | agent).
3. **Static + adversarial checks**: re-validate the diff against the mutable surface (never trusting the
   proposer), then a stress check on high-bug tasks.
4. **Screen** on development tasks (fixed, or the Phase 2 evidence controller; in recursive mode the
   controller runs with the currently promoted research policy).
5. **Promotion gate** on a fresh rotating sample of the promotion pool (Bonferroni over finalists).
6. **Canary** on never-used tasks; a confident loss or a reliability drop rolls back to the parent.

Resource use of every campaign is charged to the ledger; the run stops when the meta budget cannot
fund another generation, on a human stop request, or after the configured generations.
"""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from researchloop.rsi.evaluate import Evaluator
from researchloop.rsi.gate import GateConfig, canary, compare, decide
from researchloop.rsi.propose import MAX_DIFF_FIELDS, ProposalContext, build_proposer, diagnose
from researchloop.rsi.registry import KernelError, Registry
from researchloop.rsi.screen import EvidenceScreen, FixedScreen
from researchloop.rsi.surface import SurfaceViolation, apply_diff, evidence_config, policy_hash, validate_diff
from researchloop.rsi.tasks import Task, make_task, rotate, sample

META_VERSION = "rsi-meta-1"


class MetaConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    meta_version: str = META_VERSION
    seed: str = "0"
    generations: int = Field(8, ge=1)
    candidates_per_generation: int = Field(8, ge=1)
    proposer: str = "diagnosis"  # local | diagnosis | diagnosis_static | agent
    screen: str = "fixed"  # fixed | evidence_fixed | recursive
    dev_tasks: int = Field(16, ge=2)
    dev_resample: bool = True
    finalists: int = Field(2, ge=1)
    promotion_pool: int = Field(240, ge=4)
    promotion_tasks: int = Field(48, ge=4)
    rotate_promotion: bool = True
    independent_gate: bool = True
    canary: bool = True
    canary_tasks: int = Field(24, ge=4)
    stress_tasks: int = Field(4, ge=0)
    stress_bug_margin: float = 0.25
    meta_budget_gpu_s: float | None = None
    dev_budget_factor: float = Field(1.0, gt=0, description="evidence screen budget = factor x fixed-screen cost")
    gate: GateConfig = Field(default_factory=GateConfig)
    base_overlay: dict[str, Any] = Field(default_factory=dict)


class MetaLoop:
    def __init__(self, registry: Registry, run_id: str, cfg: MetaConfig, *, workers: int | None = None,
                 proposer: Any = None, log: Any = None):
        self.reg, self.run_id, self.cfg = registry, run_id, cfg
        self.reg.create_run(run_id, cfg.model_dump(mode="json"))
        self.ev = Evaluator(workers=workers, cache=registry, charge=self._charge)
        self.proposer = proposer or build_proposer(cfg.proposer)
        self.log = log or (lambda msg: None)
        if not self.reg.versions(run_id):
            evidence_config(cfg.base_overlay)  # must be a valid policy
            v0 = self.reg.add_version(run_id, cfg.base_overlay, None, None)
            self.reg.activate(run_id, v0, "activate", {"reason": "base policy"})
        self._promo_pool = sample("promotion", cfg.promotion_pool, namespace=f"m{cfg.seed}")

    # ------------------------------------------------------------------ kernel helpers
    def _charge(self, category: str, r: dict[str, Any]) -> None:
        self.reg.charge(self.run_id, category, campaigns=1, gpu_s=float(r["gpu_s"]), tokens=float(r["tokens"]))

    def _eval(self, jobs: list[tuple[dict[str, Any], Task, int, float]], category: str) -> list[dict[str, Any]]:
        if any(t.split == "final" for _, t, _, _ in jobs):
            raise KernelError("the meta loop may not evaluate on the sealed final test set")
        return self.ev.run(jobs, category)

    def done_generations(self) -> list[int]:
        return [e["payload"]["generation"] for e in self.reg.events(self.run_id, "generation_done")]

    def _history(self) -> list[dict[str, Any]]:
        return self.reg.candidates(self.run_id)

    def _gen_cost(self) -> float:
        ev = self.reg.events(self.run_id, "generation_done")
        if ev:
            return max(e["payload"]["meta_gpu_s"] for e in ev)
        k, n = self.cfg.candidates_per_generation, self.cfg.dev_tasks
        per = sum(t.world_params().gpu_budget for t in sample("dev", 8, namespace="est")) / 8
        return per * ((k + 1) * n + 2 * k * self.cfg.stress_tasks
                      + (self.cfg.finalists + 1) * self.cfg.promotion_tasks + 2 * self.cfg.canary_tasks)

    # ------------------------------------------------------------------ main
    def run(self) -> dict[str, Any]:
        cfg = self.cfg
        try:
            for g in range(cfg.generations):
                if g in self.done_generations():
                    continue
                if self.reg.stop_requested(self.run_id):
                    self.reg.event(self.run_id, "stopped", {"generation": g, "reason": "human stop request"})
                    break
                if cfg.meta_budget_gpu_s is not None and \
                        self.reg.meta_spent(self.run_id) + self._gen_cost() > cfg.meta_budget_gpu_s:
                    self.reg.event(self.run_id, "budget_exhausted",
                                   {"generation": g, "spent": self.reg.meta_spent(self.run_id)})
                    break
                self.generation(g)
        finally:
            self.ev.close()
        return self.summary()

    def generation(self, g: int) -> dict[str, Any]:
        cfg, reg, rid = self.cfg, self.reg, self.run_id
        t0, spent0 = time.time(), reg.meta_spent(rid)
        inc_v = reg.active_version(rid)
        inc = reg.version(rid, inc_v)["overlay"]
        dev = sample("dev", cfg.dev_tasks, start=(g * cfg.dev_tasks if cfg.dev_resample else 0),
                     namespace=f"m{cfg.seed}")
        pairs = [(t, 0) for t in dev]
        diag = diagnose(self._eval([(inc, t, r, 1.0) for t, r in pairs], "diagnosis"))

        # ---- propose
        hist = self._history()
        tried = {policy_hash(v["overlay"]) for v in reg.versions(rid)} | {policy_hash(c["overlay"]) for c in hist}
        ctx = ProposalContext(generation=g, parent_version=inc_v, overlay=inc, diagnosis=diag, history=hist,
                              tried=tried, k=cfg.candidates_per_generation, seed=f"{rid}:{cfg.seed}")
        cands = [c.model_dump(mode="json") for c in self.proposer.propose(ctx)]
        usage = getattr(self.proposer, "usage", None)
        if usage:
            u = usage[-1]
            reg.charge(rid, "proposer", tokens=u.get("tokens"), note=f"generation {g}")
        for rej in getattr(self.proposer, "rejected", [])[:]:
            reg.event(rid, "proposal_refused", {"generation": g, **{k: str(v) for k, v in rej.items()}})
        if hasattr(self.proposer, "rejected"):
            self.proposer.rejected.clear()

        # ---- static + adversarial checks (the kernel never trusts the proposer's overlay)
        ok: list[dict[str, Any]] = []
        stress = [make_task("dev", "fragile", 10_000 + i, namespace=f"m{cfg.seed}:stress") for i in range(cfg.stress_tasks)]
        for c in cands:
            try:
                if len(c["diff"]) > MAX_DIFF_FIELDS:
                    raise SurfaceViolation(f"not a minimal change: {len(c['diff'])} fields (max {MAX_DIFF_FIELDS})")
                validate_diff(c["diff"])
                expect = apply_diff(inc, c["diff"])
                if policy_hash(expect) != policy_hash(c["overlay"]):
                    raise SurfaceViolation("overlay does not equal parent + diff")
                if policy_hash(expect) == policy_hash(inc):
                    raise SurfaceViolation("no effective change (every changed field already has that value)")
                c["overlay"] = expect
            except SurfaceViolation as e:
                reg.put_candidate(rid, c, "static_failed", {"reason": str(e)})
                continue
            if stress:
                try:
                    rc = self._eval([(c["overlay"], t, 0, 1.0) for t in stress], "static")
                    rr = self._eval([(inc, t, 0, 1.0) for t in stress], "static")
                except Exception as e:  # noqa: BLE001  (a policy that crashes the runtime is rejected)
                    reg.put_candidate(rid, c, "adversarial_failed", {"reason": f"crash: {type(e).__name__}: {e}"})
                    continue
                dbugs = sum(a["bugs_accepted"] - b["bugs_accepted"] for a, b in zip(rc, rr)) / len(stress)
                if dbugs > cfg.stress_bug_margin:
                    reg.put_candidate(rid, c, "adversarial_failed", {"reason": f"stress: +{dbugs:.2f} bugs/campaign"})
                    continue
            ok.append(c)

        # ---- screen
        per_campaign = sum(t.world_params().gpu_budget for t in dev) / len(dev)
        if cfg.screen == "fixed":
            scr = FixedScreen(cfg.dev_tasks, cfg.finalists, cfg.gate.regr_margin, cfg.gate.bugs_margin,
                              cfg.gate.max_token_ratio)
        else:
            ecfg = evidence_config(cfg.base_overlay if cfg.screen == "evidence_fixed" else inc)
            scr = EvidenceScreen(ecfg, cfg.finalists)
        budget = cfg.dev_budget_factor * per_campaign * cfg.dev_tasks * max(1, len(ok))
        sres = scr.screen(self.ev, inc, ok, pairs, budget) if ok else {"finalists": [], "per_candidate": {}}
        finalists = [c for cid in sres["finalists"] for c in ok if c["candidate_id"] == cid]
        for c in ok:
            if c not in finalists:
                reg.put_candidate(rid, c, "screened_out", {"screen": _jsonable(sres["per_candidate"].get(c["candidate_id"]))})

        # ---- independent promotion gate
        promoted: dict[str, Any] | None = None
        gate_info: dict[str, Any] = {}
        if finalists and cfg.independent_gate:
            ptasks = (rotate(self._promo_pool, cfg.promotion_tasks, g, f"{rid}:{cfg.seed}") if cfg.rotate_promotion
                      else self._promo_pool[: cfg.promotion_tasks])
            reg.event(rid, "promotion_sample", {"generation": g, "tasks": [t.task_id for t in ptasks]})
            jobs_meta = [(t.task_id, t.family) for t in ptasks]
            ref = self._eval([(inc, t, 0, 1.0) for t in ptasks], "promotion")
            best = None
            for c in finalists:
                res = self._eval([(c["overlay"], t, 0, 1.0) for t in ptasks], "promotion")
                cmp = compare(res, ref, jobs_meta, alpha=cfg.gate.alpha / len(finalists))
                dec = decide(cmp, cfg.gate)
                gate_info[c["candidate_id"]] = {"cmp": cmp, "decision": dec}
                if dec["pass"] and (best is None or cmp["gain"]["mean"] > best[1]):
                    best = (c, cmp["gain"]["mean"])
            promoted = best[0] if best else None
        elif finalists:  # ABLATION (offline only): promote on development evidence alone
            promoted = finalists[0]
        for c in finalists:
            if c is not promoted:
                reg.put_candidate(rid, c, "gate_rejected", {"gate": _jsonable(gate_info.get(c["candidate_id"])),
                                                            "screen": _jsonable(sres["per_candidate"].get(c["candidate_id"]))})

        # ---- promote + canary
        new_v = None
        rolled_back = False
        if promoted is not None:
            new_v = reg.add_version(rid, promoted["overlay"], inc_v, promoted["candidate_id"])
            reg.activate(rid, new_v, "promote", {"generation": g, "candidate_id": promoted["candidate_id"],
                                                 "diff": promoted["diff"]})
            detail = {"gate": _jsonable(gate_info.get(promoted["candidate_id"])),
                      "screen": _jsonable(sres["per_candidate"].get(promoted["candidate_id"])), "version": new_v}
            status = "promoted"
            if cfg.canary:
                ctasks = sample("canary", cfg.canary_tasks, start=g * cfg.canary_tasks, namespace=f"m{cfg.seed}")
                cm = [(t.task_id, t.family) for t in ctasks]
                rn = self._eval([(promoted["overlay"], t, 0, 1.0) for t in ctasks], "canary")
                ro = self._eval([(inc, t, 0, 1.0) for t in ctasks], "canary")
                cc = compare(rn, ro, cm, alpha=cfg.gate.canary_alpha, two_sided=True)
                cd = canary(cc, cfg.gate)
                detail["canary"] = {"cmp": cc, "decision": cd}
                if cd["rollback"]:
                    reg.activate(rid, inc_v, "rollback", {"generation": g, "from": new_v, "reasons": cd["reasons"]})
                    status, rolled_back = "rolled_back", True
            reg.put_candidate(rid, promoted, status, detail)
        meta = reg.meta_spent(rid) - spent0
        summary = {"generation": g, "incumbent": inc_v, "proposed": len(cands), "checked": len(ok),
                   "finalists": [c["candidate_id"] for c in finalists],
                   "promoted": promoted["candidate_id"] if promoted else None, "new_version": new_v,
                   "rolled_back": rolled_back, "active": reg.active_version(rid), "meta_gpu_s": meta,
                   "wall_s": time.time() - t0, "diagnosis": diag}
        reg.event(rid, "generation_done", _jsonable(summary))
        self.log(f"[{rid}] gen {g}: proposed {len(cands)}, checked {len(ok)}, finalists {len(finalists)}, "
                 f"promoted {summary['promoted']} (v{new_v}){' ROLLED BACK' if rolled_back else ''}; "
                 f"meta {meta:.0f} GPU-s")
        return summary

    def summary(self) -> dict[str, Any]:
        rid = self.run_id
        return {"run_id": rid, "active_version": self.reg.active_version(rid),
                "versions": [{k: v[k] for k in ("version", "parent", "candidate_id", "overlay")}
                             for v in self.reg.versions(rid)],
                "generations": self.done_generations(), "ledger": self.reg.ledger(rid),
                "meta_gpu_s": self.reg.meta_spent(rid), "audit": self.reg.verify(rid)}


def lineage(reg: Registry, run_id: str) -> list[int]:
    """Versions that were active at the end of each completed generation (generation-wise policy path)."""
    return [e["payload"]["active"] for e in reg.events(run_id, "generation_done")]


def _jsonable(x: Any) -> Any:
    import json
    import math

    def fix(o: Any) -> Any:
        if isinstance(o, float) and (math.isinf(o) or math.isnan(o)):
            return None
        if isinstance(o, dict):
            return {str(k): fix(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [fix(v) for v in o]
        return o

    return fix(json.loads(json.dumps(x, default=str)))
