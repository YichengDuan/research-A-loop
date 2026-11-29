"""Development screening: which candidates are worth sending to the independent promotion gate.

Screening only *chooses finalists*; it never promotes. Two implementations:

- ``FixedScreen``: every candidate and the incumbent run the same n development (task, seed) pairs at
  full fidelity; finalists are the best feasible mean gains (the non-recursive baseline).
- ``EvidenceScreen``: the Phase 2 ``EvidenceController`` itself buys the evidence, treating each
  candidate *policy* as a candidate and each development task as a paired block (candidate vs
  incumbent on the same task and seed), with short campaigns as the low-fidelity screen. Its
  configuration is an ``EvidenceConfig``. In **recursive** mode the meta loop passes the *currently
  promoted research policy*: the policy being improved is also the policy that runs the improvement
  research. The promotion gate stays fixed and outside this loop.
"""

from __future__ import annotations

from typing import Any

from researchloop.evidence.actions import FULL, ActionKind, CostVector, DecisionTrace, Observation
from researchloop.evidence.config import EvidenceConfig
from researchloop.evidence.controller import EvidenceController
from researchloop.evidence.policy import build_policy
from researchloop.rsi.evaluate import Evaluator
from researchloop.rsi.gate import compare
from researchloop.rsi.surface import KNOBS
from researchloop.rsi.tasks import Task

LOW_SCALE = 0.35  # a low-fidelity meta measurement is a campaign with 35% of the task's budget
META_MIN_EFFECT = 0.5  # pct of final relative runtime


def feasible(cmp: dict[str, Any], regr_margin: float, bugs_margin: float, token_ratio: float) -> bool:
    return (cmp["regr"]["mean"] <= regr_margin and cmp["bugs"]["mean"] <= bugs_margin
            and (cmp["token_ratio"] is None or cmp["token_ratio"] <= token_ratio))


class FixedScreen:
    name = "fixed"

    def __init__(self, n_pairs: int, finalists: int, regr_margin: float = 0.08, bugs_margin: float = 0.03,
                 token_ratio: float = 1.10):
        self.n, self.m = n_pairs, finalists
        self.margins = (regr_margin, bugs_margin, token_ratio)

    def screen(self, ev: Evaluator, incumbent: dict[str, Any], cands: list[dict[str, Any]],
               pairs: list[tuple[Task, int]], budget_gpu_s: float) -> dict[str, Any]:
        pairs = pairs[: self.n]
        jobs_meta = [(t.task_id, t.family) for t, _ in pairs]
        ref = ev.run([(incumbent, t, r, 1.0) for t, r in pairs], "dev")
        allres = ev.run([(c["overlay"], t, r, 1.0) for c in cands for t, r in pairs], "dev")
        out = {}
        for i, c in enumerate(cands):
            res = allres[i * len(pairs):(i + 1) * len(pairs)]
            cmp = compare(res, ref, jobs_meta, alpha=0.05)
            out[c["candidate_id"]] = {"gain": cmp["gain"]["mean"], "cmp": cmp,
                                      "feasible": feasible(cmp, *self.margins)}
        ranked = sorted((cid for cid, v in out.items() if v["feasible"] and v["gain"] > 0),
                        key=lambda cid: -out[cid]["gain"])
        return {"finalists": ranked[: self.m], "per_candidate": out}


class MetaEnv:
    """EvidenceEnv over policies: arm 'cand' = candidate policy, 'ref' = incumbent, pair k = dev task k."""

    def __init__(self, ev: Evaluator, cand: dict[str, Any], incumbent: dict[str, Any], pairs: list[tuple[Task, int]],
                 budget: float, spent: list[float], hist: list[dict[str, Any]], noise: list[tuple[float, float]]):
        self.ev, self.cand, self.inc, self.pairs = ev, cand, incumbent, pairs
        self.budget, self.spent, self.hist, self.noise = budget, spent, hist, noise
        self.traces = 0
        self.mean_budget = sum(t.world_params().gpu_budget for t, _ in pairs) / max(1, len(pairs))

    def _run(self, overlay: dict[str, Any], fidelity: int, pair: int) -> dict[str, Any]:
        t, r = self.pairs[pair % len(self.pairs)]
        res = self.ev.run([(overlay, t, r, 1.0 if fidelity == FULL else LOW_SCALE)], "dev")[0]
        return res

    def measure(self, fidelity: int, arm: str, pair: int, experiment_id: str) -> Observation:
        before = self.ev.new_gpu_s
        res = self._run(self.cand["overlay"] if arm == "cand" else self.inc, fidelity, pair)
        ok_c = True
        if arm == "cand":
            ref = self._run(self.inc, fidelity, pair)
            ok_c = res["bugs_accepted"] <= ref["bugs_accepted"] and res["regressions_accepted"] <= ref["regressions_accepted"] + 1
        self.spent[0] += self.ev.new_gpu_s - before  # only campaigns actually run count against the budget
        return Observation(experiment_id=experiment_id, fidelity=fidelity, arm=arm, pair=pair,
                           value=max(1e-6, res["true_gain_factor"]), ok=True, constraints_ok=ok_c,
                           failed_constraints=[] if ok_c else ["reliability"], elapsed_s=res["gpu_s"],
                           gpu_s=res["gpu_s"])

    def budget_remaining(self) -> dict[str, float | None]:
        return {"gpu_s": max(0.0, self.budget - self.spent[0]), "gpu_s_total": self.budget, "wall_s": None,
                "wall_s_total": None}

    def cost_estimate(self, fidelity: int) -> CostVector:
        g = self.mean_budget * (1.0 if fidelity == FULL else LOW_SCALE)
        return CostVector(gpu_s=g, wall_s=g, tokens=0.0, usd=0.0)

    def fidelity_pairs(self) -> list[dict[str, Any]]:
        return self.hist

    def noise_pool(self) -> tuple[float, float] | None:
        df = sum(d for _, d in self.noise)
        return (sum(s for s, _ in self.noise), df) if df else None

    def iteration_overhead(self) -> CostVector:
        return CostVector(gpu_s=0.0, wall_s=0.0, tokens=0.0, usd=0.0)

    def record_trace(self, trace: DecisionTrace) -> None:
        self.traces += 1


class EvidenceScreen:
    name = "evidence"

    def __init__(self, ecfg: EvidenceConfig, finalists: int):
        self.ecfg, self.m = ecfg, finalists

    def screen(self, ev: Evaluator, incumbent: dict[str, Any], cands: list[dict[str, Any]],
               pairs: list[tuple[Task, int]], budget_gpu_s: float) -> dict[str, Any]:
        spent = [0.0]
        hist: list[dict[str, Any]] = []
        noise: list[tuple[float, float]] = []
        out: dict[str, Any] = {}
        pol = build_policy(self.ecfg)
        for i, c in enumerate(cands):
            env = MetaEnv(ev, c, incumbent, pairs, budget_gpu_s, spent, hist, noise)
            if env.budget_remaining()["gpu_s"] <= env.cost_estimate(FULL).gpu_s * 2:
                out[c["candidate_id"]] = {"skipped": "dev budget exhausted", "gain": None, "feasible": False}
                continue
            cat = KNOBS[sorted(c["diff"])[0]].group if c["diff"] else "other"
            ctl = EvidenceController(self.ecfg, pol, env, direction="minimize", min_effect_pct=META_MIN_EFFECT,
                                     screening_levels=[lv.level for lv in self.ecfg.fidelity.levels])
            o = ctl.acquire("meta", f"{c['candidate_id']}", 0, cat)
            if o.paired.get("df_own"):
                noise.append((o.paired["ss_own"], o.paired["df_own"]))
            full_est = o.paired.get("mean")
            if full_est is not None:
                for k, low in o.low_diffs.items():
                    hist.append({"category": cat, "level": int(k[1:]), "low": low, "full": full_est, "predicted": None})
            cons_ok = all(ob.constraints_ok is not False for ob in o.observations if ob.fidelity == FULL and ob.arm == "cand")
            n_full = sum(1 for ob in o.observations if ob.fidelity == FULL and ob.arm == "cand")
            out[c["candidate_id"]] = {
                "terminal": str(o.terminal), "verdict": o.paired.get("verdict"), "gain": o.belief.mean,
                "belief_sd": o.belief.sd, "n_full_pairs": n_full, "low_diffs": o.low_diffs, "traces": env.traces,
                "feasible": o.terminal == ActionKind.PROMOTE and cons_ok and n_full > 0}
        ranked = sorted((cid for cid, v in out.items() if v["feasible"] and (v["gain"] or 0) > 0),
                        key=lambda cid: (out[cid].get("verdict") != "accept", -(out[cid]["gain"] or 0)))
        return {"finalists": ranked[: self.m], "per_candidate": out, "dev_gpu_s": spent[0]}
