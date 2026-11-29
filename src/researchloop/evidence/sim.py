"""Offline simulator: compare evidence policies under identical tasks and budgets (no GPU, no LLM).

The world is a synthetic GPU-optimization campaign with known ground truth, so false accepts,
false rejections and wasted experiments are measurable. It is a model with stated assumptions
(see docs/phase2/), not evidence about real hardware. The adaptive policy and its ablations run
through the *same* EvidenceController/policy code as the runtime; baselines that do not exist
in the runtime (fixed ladder, successive halving, fixed reviewer) are implemented here.

World (per seed, defaults in `WorldParams`):
- candidate categories with different low->full transfer: D_low = a + b*D + N(0, tau)
- true effect D (pct vs current best): mixture of bad / modest / strong candidates
- some candidates fail correctness (visible at every fidelity), a few are "metric bugs"
  (huge apparent speed-up, truly slower; only a reviewer catches them, with prob. `review_catch`)
- measurements: lognormal noise per fidelity + a slow multiplicative drift (thermal/system state)
  shared by consecutive runs, which is what paired, alternated measurement cancels
- the coordinator sometimes repeats a failing approach (sticky) or an identical candidate
"""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass, field
from typing import Any

from researchloop.config import MetricsConfig
from researchloop.evidence.actions import FULL, ActionKind, CostVector, DecisionTrace, Observation
from researchloop.evidence.config import EvidenceConfig
from researchloop.evidence.controller import EvidenceController
from researchloop.evidence.policy import build_policy
from researchloop.evidence.routing import triggers, uniform
from researchloop.evidence.stats import mean_ci, paired_test
from researchloop.evidence.thrash import assess
from researchloop.experiments.evaluator import evaluate
from researchloop.experiments.schema import ExperimentResult, ExperimentStatus


@dataclass
class WorldParams:
    categories: dict[str, tuple[float, float, float]] = field(default_factory=lambda: {
        "tiling": (0.0, 1.0, 1.5), "fusion": (1.0, 0.7, 3.0), "precision": (0.0, 0.3, 6.0)})
    mix: tuple[tuple[float, float, float], ...] = ((0.55, -6.0, 5.0), (0.35, 3.0, 2.5), (0.10, 12.0, 4.0))
    p_fail: float = 0.10
    p_bug: float = 0.04
    bug_apparent: float = 60.0
    bug_true: float = -3.0
    sigma_full: float = 0.03
    sigma_low: float = 0.05
    within_sigma: float = 0.01  # spread of repeats inside one benchmark process
    drift_step: float = 0.01
    full_gpu_s: float = 20.0
    low_gpu_s: float = 2.0
    tokens_per_iteration: float = 30_000.0
    tokens_per_review: float = 20_000.0
    review_catch: float = 0.9
    p_sticky: float = 0.6  # after a failure, repeat the same failing approach (unless told to switch)
    p_duplicate: float = 0.08
    gpu_budget: float = 600.0
    max_iterations: int = 40
    min_effect: float = 2.0


@dataclass
class Candidate:
    idx: int
    category: str
    true: float
    low_true: float
    fails: bool
    bug: bool
    key: str  # identity of the code change (duplicates share it)


class World:
    def __init__(self, seed: int, wp: WorldParams):
        self.seed, self.wp = seed, wp
        self.cand_rng = random.Random(f"cand-{seed}")
        self.cache: dict[int, Candidate] = {}

    def candidate(self, idx: int, sticky_fail: Candidate | None, duplicate_of: Candidate | None) -> Candidate:
        wp = self.wp
        r = random.Random(f"cand-{self.seed}-{idx}")
        if duplicate_of is not None:
            return Candidate(idx, duplicate_of.category, duplicate_of.true, duplicate_of.low_true,
                             duplicate_of.fails, duplicate_of.bug, duplicate_of.key)
        if sticky_fail is not None:
            return Candidate(idx, sticky_fail.category, sticky_fail.true, sticky_fail.low_true, True, False,
                             f"{sticky_fail.key}~{idx}")
        cat = r.choice(sorted(wp.categories))
        u, acc = r.random(), 0.0
        mu, sd = wp.mix[-1][1], wp.mix[-1][2]
        for p, m, s in wp.mix:
            acc += p
            if u <= acc:
                mu, sd = m, s
                break
        true = r.gauss(mu, sd)
        a, b, tau = wp.categories[cat]
        low = a + b * true + r.gauss(0, tau)
        bug = r.random() < wp.p_bug
        fails = (not bug) and r.random() < wp.p_fail
        if bug:
            true, low = wp.bug_true, wp.bug_apparent
        return Candidate(idx, cat, true, low, fails, bug, f"c{idx}")


class Lab:
    """Measurement process with drift; one per (policy, seed)."""

    def __init__(self, seed: int, wp: WorldParams, tag: str):
        self.wp = wp
        self.rng = random.Random(f"lab-{seed}-{tag}")
        self.drift = 1.0
        self.gpu_s = 0.0
        self.n_full = 0
        self.n_low = 0
        self.base_time = 1.0

    def run(self, effect_pct: float, fidelity: int, fails: bool) -> dict[str, Any]:
        wp = self.wp
        self.drift *= math.exp(self.rng.gauss(0, wp.drift_step))
        if fidelity == FULL:
            self.gpu_s += wp.full_gpu_s
            self.n_full += 1
            sigma, cost = wp.sigma_full, wp.full_gpu_s
        else:
            self.gpu_s += wp.low_gpu_s
            self.n_low += 1
            sigma, cost = wp.sigma_low, wp.low_gpu_s
        t = self.base_time * (1 - effect_pct / 100.0) * self.drift * math.exp(self.rng.gauss(0, sigma))
        samples = [t * math.exp(self.rng.gauss(0, wp.within_sigma)) for _ in range(5)]
        return {"value": statistics.median(samples), "samples": samples, "fails": fails, "gpu_s": cost}


class SimEnv:
    def __init__(self, lab: Lab, cand: Candidate, history_pairs: list[dict[str, Any]], budget_left: float,
                 traces: list[DecisionTrace], noise: list[tuple[float, float]] | None = None,
                 stored: float | None = None, screen_errs: list[float] | None = None):
        self.lab, self.cand, self.hist, self.left, self.traces = lab, cand, history_pairs, budget_left, traces
        self.noise = noise or []
        self.stored = stored
        self.screen_errs = screen_errs or []
        self.spent = 0.0

    def stored_reference(self) -> float | None:
        return self.stored

    def screen_errors(self) -> list[float]:
        return self.screen_errs

    def noise_pool(self) -> tuple[float, float] | None:
        df = sum(d for _, d in self.noise)
        return (sum(s for s, _ in self.noise), df) if df else None

    def measure(self, fidelity: int, arm: str, pair: int, experiment_id: str) -> Observation:
        c = self.cand
        eff = 0.0 if arm == "ref" else (c.true if fidelity == FULL else c.low_true)
        if arm == "cand" and c.bug:
            eff = self.lab.wp.bug_apparent if fidelity == FULL else c.low_true
        fails = arm == "cand" and c.fails
        m = self.lab.run(eff, fidelity, fails)
        self.spent += m["gpu_s"]
        return Observation(experiment_id=experiment_id, fidelity=fidelity, arm=arm, pair=pair, value=m["value"],
                           ok=True, constraints_ok=not fails,
                           failed_constraints=["correctness_passed"] if fails else [], elapsed_s=m["gpu_s"],
                           gpu_s=m["gpu_s"])

    def iteration_overhead(self) -> CostVector:
        return CostVector(gpu_s=0.0, wall_s=0.0, tokens=self.lab.wp.tokens_per_iteration, usd=0.0)

    def budget_remaining(self) -> dict[str, float | None]:
        return {"gpu_s": max(0.0, self.left - self.spent), "gpu_s_total": self.lab.wp.gpu_budget,
                "wall_s": None, "wall_s_total": None}

    def cost_estimate(self, fidelity: int) -> CostVector:
        g = self.lab.wp.full_gpu_s if fidelity == FULL else self.lab.wp.low_gpu_s
        return CostVector(gpu_s=g, wall_s=g, tokens=0.0, usd=0.0)

    def fidelity_pairs(self) -> list[dict[str, Any]]:
        return self.hist

    def record_trace(self, trace: DecisionTrace) -> None:
        self.traces.append(trace)


def _metrics_cfg(wp: WorldParams) -> MetricsConfig:
    return MetricsConfig.model_validate({
        "objective": {"name": "t", "direction": "minimize", "min_improvement_pct": wp.min_effect, "noise_sigma": 2.0},
        "constraints": [{"metric": "correctness_passed", "op": "==", "value": True}],
        "anomaly_improvement_pct": 50.0})


def _result(m: dict[str, Any]) -> ExperimentResult:
    return ExperimentResult(experiment_id="sim", status=ExperimentStatus.SUCCEEDED,
                            metrics={"t": m["value"], "t_samples": m["samples"], "correctness_passed": not m["fails"]})


# ---------------------------------------------------------------------------- one campaign
def run_campaign(policy: str, seed: int, wp: WorldParams | None = None,
                 ecfg: EvidenceConfig | None = None) -> dict[str, Any]:
    """policy: linear_v1 | fixed_reviewer | fixed_ladder | successive_halving | adaptive_v1"""
    wp = wp or WorldParams()
    world = World(seed, wp)
    lab = Lab(seed, wp, policy + ("-" + "-".join(ecfg.ablate) if ecfg and ecfg.ablate else ""))
    mcfg = _metrics_cfg(wp)
    st = {"tokens": 0.0, "reviews": 0, "accepted": [], "false_accepts": 0, "regressions_accepted": 0, "bugs_accepted": 0, "bugs_caught": 0,
          "missed_good": 0, "invalid_full": 0, "repeated_failures": 0, "pruned": 0, "audits": 0,
          "audit_false_rejections": 0, "iterations": 0, "duplicates_reused": 0, "true_gain_factor": 1.0,
          "trajectory": []}  # (gpu_s, true gain %) after each accept: time-to-target (Phase 6)
    best_store = lab.run(0.0, FULL, False)  # baseline measurement (stored, Phase 1 style)
    hist_pairs: list[dict[str, Any]] = []
    seen: dict[str, dict[str, Any]] = {}
    fail_cats: list[str | None] = []
    last: Candidate | None = None
    switch = False
    traces: list[DecisionTrace] = []
    noise: list[tuple[float, float]] = []
    screen_errs: list[float] = []
    acfg = ecfg or EvidenceConfig(policy="adaptive_v1")
    i = 0

    def accept(c: Candidate, measured: dict[str, Any] | None) -> None:
        nonlocal best_store
        st["accepted"].append(c.true)
        st["true_gain_factor"] *= (1 - c.true / 100.0)
        st["trajectory"].append((lab.gpu_s, (1 - st["true_gain_factor"]) * 100.0))
        if c.true < wp.min_effect:
            st["false_accepts"] += 1
        if c.true < 0:
            st["regressions_accepted"] += 1
        if c.bug:
            st["bugs_accepted"] += 1
        if measured is not None:
            best_store = measured

    def review(c: Candidate) -> bool:
        """True if the reviewer blocks the candidate."""
        st["reviews"] += 1
        st["tokens"] += wp.tokens_per_review
        caught = c.bug and uniform(seed, c.idx, "catch") < wp.review_catch
        st["bugs_caught"] += caught
        return caught

    def next_candidate() -> Candidate:
        nonlocal last, switch
        sticky = last if (last is not None and last.fails and not switch
                          and uniform(seed, i, "sticky") < wp.p_sticky) else None
        dup = None
        if sticky is None and seen and uniform(seed, i, "dup") < wp.p_duplicate:
            keys = sorted(seen)
            dup_key = keys[int(uniform(seed, i, "dupk") * len(keys))]
            dup = seen[dup_key]["cand"]
        switch = False
        return world.candidate(i, sticky, dup)

    def record_failure(c: Candidate, failed: bool) -> None:
        nonlocal last, switch
        cat = f"correctness:{c.category}" if failed else None
        if failed and fail_cats and fail_cats[-1] == cat:
            st["repeated_failures"] += 1
        fail_cats.append(cat)
        last = c
        if acfg.on("anti_thrash") and policy == "adaptive_v1":
            v = assess(acfg.anti_thrash, fail_cats)
            if v["action"] in ("switch", "stop"):
                switch = True  # the coordinator is told to change strategy

    # stop when the budget can no longer validate a candidate the way this policy requires
    paired = policy in ("adaptive_v1",) and acfg.on("stats") and acfg.stats.pairing == "always"
    min_full = wp.full_gpu_s * (2 * acfg.stats.min_pairs if paired else 1)
    while i < wp.max_iterations and lab.gpu_s <= wp.gpu_budget - min_full:
        i += 1
        st["iterations"] += 1
        if policy == "successive_halving":
            _sh_round(world, lab, wp, st, accept, review, seed, i)
            i += 7
            continue
        c = next_candidate()
        st["tokens"] += wp.tokens_per_iteration
        if policy in ("linear_v1", "fixed_reviewer"):
            m = lab.run(c.bug and wp.bug_apparent or c.true, FULL, c.fails)
            st["invalid_full"] += int(c.fails or c.bug)
            ev = evaluate(mcfg, _result(m), None, {"t": best_store["value"], "t_samples": best_store["samples"]})
            if policy == "fixed_reviewer" or ev.acceptable or ev.anomaly:
                if review(c):
                    record_failure(c, False)
                    continue
            if ev.acceptable:
                accept(c, m)
            elif c.true >= 5.0 and not c.fails:
                st["missed_good"] += 1
            record_failure(c, c.fails)
            continue
        if policy == "fixed_ladder":
            ref_l, cand_l = lab.run(0.0, 2, False), lab.run(c.low_true, 2, c.fails)
            if c.fails or (ref_l["value"] - cand_l["value"]) / ref_l["value"] * 100 < 0:
                st["pruned"] += 1
                if c.true >= 5.0 and not c.fails:
                    st["missed_good"] += 1
                record_failure(c, c.fails)
                continue
            m = lab.run(c.bug and wp.bug_apparent or c.true, FULL, c.fails)
            st["invalid_full"] += int(c.bug)
            ev = evaluate(mcfg, _result(m), None, {"t": best_store["value"], "t_samples": best_store["samples"]})
            if (ev.acceptable or ev.anomaly) and review(c):
                record_failure(c, False)
                continue
            if ev.acceptable:
                accept(c, m)
            elif c.true >= 5.0:
                st["missed_good"] += 1
            record_failure(c, False)
            continue
        # ---------------------------------------------------------------- adaptive (+ ablations)
        if acfg.on("anti_thrash") and acfg.anti_thrash.reuse_identical and c.key in seen \
                and seen[c.key]["best_at"] == len(st["accepted"]):
            st["duplicates_reused"] += 1
            record_failure(c, c.fails)
            continue
        env = SimEnv(lab, c, hist_pairs, wp.gpu_budget - lab.gpu_s, traces, noise, best_store["value"],
                     screen_errs)
        ctl = EvidenceController(acfg, build_policy(acfg), env, direction="minimize", min_effect_pct=wp.min_effect,
                                 screening_levels=[lv.level for lv in acfg.fidelity.levels])
        out = ctl.acquire(f"sim{seed}", f"sim{seed}-it{i}", 0, c.category)
        seen[c.key] = {"cand": c, "best_at": len(st["accepted"])}
        st["invalid_full"] += sum(1 for o in out.observations if o.fidelity == FULL and o.arm == "cand"
                                  and (c.fails or c.bug))
        if out.audit and out.low_diffs and out.paired.get("mean") is not None:
            pred = out.predicted_full
            if pred is not None and out.belief is not None:
                st["audits"] += 1
                # would the calibrated model have pruned it? and was it actually good?
                from researchloop.evidence.fidelity import FidelityModel
                if pred.get("calibrated") and FidelityModel.p_improve(pred, wp.min_effect) < acfg.fidelity.prune_probability \
                        and c.true >= wp.min_effect:
                    st["audit_false_rejections"] += 1
        if out.paired.get("df_own"):
            noise.append((out.paired["ss_own"], out.paired["df_own"]))
        if out.screen_diff is not None and out.paired.get("mean") is not None:
            screen_errs.append(out.screen_diff - out.paired["mean"])
        full_est = out.paired.get("mean") if out.paired.get("mean") is not None else out.screen_diff
        if full_est is not None:
            for k, low in out.low_diffs.items():
                pred = out.predicted_full
                hist_pairs.append({"category": c.category, "level": int(k[1:]), "low": low,
                                   "full": full_est,
                                   "predicted": pred if pred and pred.get("level") == int(k[1:]) else None})
        if out.terminal == ActionKind.PRUNE:
            st["pruned"] += 1
            if c.true >= 5.0 and not c.fails:
                st["missed_good"] += 1
            record_failure(c, c.fails)
            continue
        full_c = [o for o in out.observations if o.fidelity == FULL and o.arm == "cand"]
        cons_ok = all(o.constraints_ok for o in full_c)
        if acfg.on("stats"):
            verdict = out.paired.get("verdict")
            mean = out.paired.get("mean") or 0.0
            acceptable = verdict == "accept" and cons_ok
            evd = {"valid": True, "anomaly": abs(mean if out.paired.get("mean") is not None
                                                else (out.screen_diff or 0.0)) >= 50.0,
                   "acceptable": acceptable, "correctness_passed": cons_ok, "all_constraints_passed": cons_ok,
                   "improvement_vs_best_pct": mean}
            # like the runtime, the stored best becomes the accepted candidate's primary measurement
            measured = {"value": full_c[0].value, "samples": [full_c[0].value] * 5, "fails": False} if full_c else None
        else:
            first = full_c[0]
            m = {"value": first.value, "samples": [first.value] * 5, "fails": not cons_ok}
            ev = evaluate(mcfg, _result(m), None, {"t": best_store["value"], "t_samples": best_store["samples"]})
            acceptable = ev.acceptable
            evd = {**ev.model_dump()}
            measured = m
        if acfg.on("routing") and acfg.routing.mode == "always":
            reasons = ["always"]
        elif acfg.on("routing"):
            reasons = triggers(acfg, evd, out.model_dump(mode="json"), None, [], f"{seed}-{i}")
        else:
            reasons = ["phase1"] if (evd.get("acceptable") or evd.get("anomaly")) else []
        if reasons and review(c):
            record_failure(c, False)
            continue
        if acceptable:
            accept(c, measured)
        elif c.true >= 5.0 and not c.fails:
            st["missed_good"] += 1
        record_failure(c, c.fails)

    st["gpu_s"] = lab.gpu_s
    st["n_full"] = lab.n_full
    st["n_low"] = lab.n_low
    st["true_gain_pct"] = (1 - st["true_gain_factor"]) * 100.0
    st["gain_per_1000_gpu_s"] = st["true_gain_pct"] / lab.gpu_s * 1000.0 if lab.gpu_s else 0.0
    st["n_accepted"] = len(st.pop("accepted"))
    st["decision_points"] = len(traces)
    return st


def _sh_round(world: World, lab: Lab, wp: WorldParams, st: dict[str, Any], accept: Any, review: Any,
              seed: int, i: int) -> None:
    """Successive halving over a batch of 8 candidates (a batch baseline; not a runtime policy)."""
    cands = [world.candidate(i + k, None, None) for k in range(8)]
    st["tokens"] += wp.tokens_per_iteration * 8
    scored = []
    for c in cands:
        r, x = lab.run(0.0, 2, False), lab.run(c.low_true, 2, c.fails)
        if not c.fails:
            scored.append(((r["value"] - x["value"]) / r["value"] * 100, c))
    scored.sort(key=lambda t: -t[0])
    stage2 = []
    for _, c in scored[:4]:
        r, x = lab.run(0.0, FULL, False), lab.run(wp.bug_apparent if c.bug else c.true, FULL, False)
        st["invalid_full"] += int(c.bug)
        stage2.append(([(r["value"] - x["value"]) / r["value"] * 100], c))
    stage2.sort(key=lambda t: -t[0][0])
    for diffs, c in stage2[:2]:
        for _ in range(2):
            r, x = lab.run(0.0, FULL, False), lab.run(wp.bug_apparent if c.bug else c.true, FULL, False)
            st["invalid_full"] += int(c.bug)
            diffs.append((r["value"] - x["value"]) / r["value"] * 100)
    best = None
    for diffs, c in stage2[:2]:
        t = paired_test(diffs, wp.min_effect, 0.05)
        if t["verdict"] == "accept" and (best is None or t["mean"] > best[0]):
            best = (t["mean"], c)
    if best is not None:
        c = best[1]
        if not review(c):
            accept(c, None)
    for c in cands:
        if c.true >= 5.0 and not c.fails and (best is None or c is not best[1]):
            st["missed_good"] += 1


# ---------------------------------------------------------------------------- study
SIM_LADDER = {"levels": [{"level": 2, "name": "micro", "params": {}}]}


def study_configs() -> dict[str, tuple[str, EvidenceConfig | None]]:
    def ad(**kw: Any) -> EvidenceConfig:
        return EvidenceConfig.model_validate({"policy": "adaptive_v1", "fidelity": SIM_LADDER, **kw})
    return {
        "linear_v1": ("linear_v1", None),
        "fixed_reviewer": ("fixed_reviewer", None),
        "fixed_ladder": ("fixed_ladder", None),
        "successive_halving": ("successive_halving", None),
        "adaptive_v1": ("adaptive_v1", ad()),
        "ablate:info_gain": ("adaptive_v1", ad(ablate=["info_gain"])),
        "ablate:cost": ("adaptive_v1", ad(ablate=["cost"])),
        "ablate:fidelity": ("adaptive_v1", ad(ablate=["fidelity"])),
        "ablate:routing": ("adaptive_v1", ad(ablate=["routing"])),
        "ablate:anti_thrash": ("adaptive_v1", ad(ablate=["anti_thrash"])),
        "ablate:stats": ("adaptive_v1", ad(ablate=["stats"])),
        "adaptive:review_always": ("adaptive_v1", ad(routing={"mode": "always"})),
    }


METRICS = ["true_gain_pct", "gpu_s", "gain_per_1000_gpu_s", "tokens", "n_full", "n_low", "n_accepted",
           "false_accepts", "regressions_accepted", "bugs_accepted", "missed_good", "invalid_full", "repeated_failures", "reviews",
           "pruned", "duplicates_reused"]


WORLDS = {
    # many sizeable winners, moderate noise (the development world)
    "default": lambda: WorldParams(),
    # same candidates, twice the run-to-run noise and drift
    "noisy": lambda: WorldParams(sigma_full=0.06, sigma_low=0.08, drift_step=0.02),
    # mostly marginal or slightly harmful candidates, rare winners, noisy measurements
    "marginal": lambda: WorldParams(mix=((0.65, -1.0, 2.0), (0.30, 1.5, 1.5), (0.05, 8.0, 3.0)),
                                    sigma_full=0.05, sigma_low=0.07, drift_step=0.015),
    # HELD OUT: defined before the policy search (docs/phase2/PREREGISTRATION-2.md); never used to tune.
    # Different categories/transfer, costlier full runs, more bugs and failures.
    "heldout": lambda: WorldParams(
        categories={"tiling": (0.0, 0.9, 2.0), "memory": (-1.0, 0.5, 3.0), "overlap": (2.0, 0.2, 5.0)},
        mix=((0.50, -4.0, 4.0), (0.38, 2.5, 2.0), (0.12, 8.0, 3.0)), sigma_full=0.035, sigma_low=0.06,
        drift_step=0.012, p_bug=0.06, p_fail=0.12, full_gpu_s=30.0, low_gpu_s=3.0, gpu_budget=900.0),
}
DEV_WORLDS = ["default", "noisy", "marginal"]


def run_study(seeds: int = 100, wp: WorldParams | None = None,
              which: list[str] | None = None, seed_offset: int = 0) -> dict[str, Any]:
    wp = wp or WorldParams()
    cfgs = study_configs()
    out: dict[str, Any] = {"seeds": seeds, "seed_offset": seed_offset, "world": wp.__dict__, "results": {},
                           "per_seed": {}}
    for name, (pol, ecfg) in cfgs.items():
        if which and name not in which:
            continue
        rows = [run_campaign(pol, s, wp, ecfg) for s in range(seed_offset, seed_offset + seeds)]
        out["per_seed"][name] = rows
        agg = {}
        for k in METRICS:
            ci = mean_ci([float(r[k]) for r in rows])
            agg[k] = {"mean": ci[0], "lo": ci[1], "hi": ci[2]} if ci else None
        audits = sum(r["audits"] for r in rows)
        fr = sum(r["audit_false_rejections"] for r in rows)
        agg["audit_false_rejection_rate"] = (fr / audits) if audits else None
        agg["audits"] = audits
        out["results"][name] = agg
    return out


def format_study(study: dict[str, Any], metrics: list[str] | None = None) -> str:
    metrics = metrics or ["true_gain_pct", "gain_per_1000_gpu_s", "tokens", "n_full", "false_accepts",
                          "regressions_accepted", "bugs_accepted", "missed_good", "invalid_full", "repeated_failures", "reviews"]
    head = "| policy | " + " | ".join(metrics) + " |"
    lines = [head, "|" + "---|" * (len(metrics) + 1)]
    for name, agg in study["results"].items():
        cells = []
        for m in metrics:
            a = agg[m]
            cells.append("-" if a is None else f"{a['mean']:.3g} [{a['lo']:.3g}, {a['hi']:.3g}]")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
