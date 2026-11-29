"""Simulated benchmark tasks: the Phase 2/4/5/6 simulators run as ResearchLoopBench tasks.

Every adapter returns ``CampaignRecord``s scored with the simulator's ground truth, with an anytime utility
curve (or a budget sweep where the simulator has no trajectory), a target, reliability counts and a ledger.
The simulators themselves are not modified: Phase 5 and Phase 6 hash-froze ``memory/sim.py`` and
``evidence/sim.py``, so the adapters wrap them from outside.

Fresh instances: every task here draws its instances from the namespace ``rlbench1`` (or a seed range that no
earlier phase used), so nothing tuned in Phases 2-6 is evaluated on its own tuning data.

| task               | simulator                      | category              | policies (roadmap baseline/ablation row) |
|--------------------|--------------------------------|-----------------------|------------------------------------------|
| sim-evidence       | Phase 2 campaigns, Phase 6 task families | kernel / system / transfer | P2 row (+ manual, P6 overlays) |
| sim-diagnosis      | Phase 4 world A (discrimination) | diagnosis           | P4 discrimination strategies             |
| sim-search         | Phase 4 world C (mechanism search) | system            | P4 row: linear, tree, MCTS, evolution, graph ablations |
| sim-memory         | Phase 5 memory worlds          | kernel / transfer     | P5 row: none, full history, BM25, structured ablations |
| sim-meta           | Phase 6 final overlays on fresh tasks | meta           | P6 row: static, manual, one-shot, iterated... |
"""

from __future__ import annotations

import math
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from researchloop.bench import BENCH_VERSION
from researchloop.bench.ledger import from_sim
from researchloop.bench.record import CampaignRecord

NAMESPACE = "rlbench1"
P2_TARGET_PCT = 5.0  # same threshold as Phase 6 (time-to-target)

# ------------------------------------------------------------------------------------------------ P2 / P6
P2_FAMILY_CATEGORY = {"kernel": "kernel", "systems": "system", "fragile": "kernel", "screen_trap": "kernel",
                      "offload": "transfer"}
MANUAL = {"stats": {"pairing": "promotion", "alpha": 0.2, "max_pairs": 3, "min_df_accept": 2,
                    "unpaired_noise_pct": 10.0}}  # Phase 2 round-2 recommendation (README)

# arm -> (simulator policy, overlay or None). Overlays go through the Phase 6 surface's evidence_config.
P2_POLICIES: dict[str, tuple[str, dict[str, Any] | None]] = {
    "linear_v1": ("linear_v1", None),                    # Phase 1 loop
    "fixed_reviewer": ("fixed_reviewer", None),          # Phase 1 + a reviewer on every candidate
    "fixed_ladder": ("fixed_ladder", None),              # fixed fidelity ladder
    "successive_halving": ("successive_halving", None),  # batch baseline
    "adaptive_v1": ("adaptive_v1", {}),                  # Phase 2 defaults (= Phase 6 v0)
    "ablate:info_gain": ("adaptive_v1", {"ablate": ["info_gain"]}),
    "ablate:cost": ("adaptive_v1", {"ablate": ["cost"]}),
    "ablate:fidelity": ("adaptive_v1", {"ablate": ["fidelity"]}),
    "ablate:routing": ("adaptive_v1", {"ablate": ["routing"]}),
    "ablate:anti_thrash": ("adaptive_v1", {"ablate": ["anti_thrash"]}),
    "ablate:stats": ("adaptive_v1", {"ablate": ["stats"]}),
    "manual": ("adaptive_v1", MANUAL),                   # human tuning (Phase 2 round 2)
}


def p2_tasks(split: str, n: int, families: tuple[str, ...] | None = None, start: int = 0) -> list[Any]:
    from researchloop.rsi.tasks import TRAIN_FAMILIES, sample

    return sample(split, n, start=start, families=families or TRAIN_FAMILIES, namespace=NAMESPACE)


def p2_campaign(task: Any, arm: str, rep: int = 0, scale: float = 1.0,
                overlay: dict[str, Any] | None = None, policy: str | None = None,
                meta_gpu_s: float | None = None) -> CampaignRecord:
    from researchloop.evidence.sim import run_campaign
    from researchloop.rsi.surface import evidence_config
    from researchloop.rsi.tasks import campaign_seed

    if overlay is None and policy is None:
        policy, overlay = P2_POLICIES[arm]
    policy = policy or "adaptive_v1"
    wp = task.world_params(scale)
    seed = campaign_seed(task.task_id, rep)
    ecfg = evidence_config(overlay or {}) if policy == "adaptive_v1" else None
    if ecfg is not None and ecfg.policy == "linear_v1":
        policy, ecfg = "linear_v1", None
    st = run_campaign(policy, seed, wp, ecfg)
    curve = [(float(g), float(u)) for g, u in st.get("trajectory", [])]
    return CampaignRecord(
        task_id="sim-evidence", instance_id=task.task_id, split=task.split,
        category=P2_FAMILY_CATEGORY[task.family], family=task.family, policy=arm, seed=seed,
        budget=float(wp.gpu_budget), budget_unit="sim_gpu_s", utility=float(st["true_gain_pct"]), curve=curve,
        target=P2_TARGET_PCT,
        reliability={"regressions": float(st["regressions_accepted"]), "bugs": float(st["bugs_accepted"]),
                     "false_accepts": float(st["false_accepts"]), "missed_good": float(st["missed_good"])},
        ledger=from_sim(float(st["gpu_s"]), float(st["tokens"]), reviews=int(st["reviews"]),
                        meta_gpu_s=meta_gpu_s).to_dict(),
        extra={"scale": scale, "rep": rep, "reviews": st["reviews"], "n_full": st["n_full"], "n_low": st["n_low"],
               "spent_gpu_s": st["gpu_s"], "tokens": st["tokens"]},
        source="evidence.sim (Phase 2) on rsi.tasks families (rsi-tasks-1)")


# ------------------------------------------------------------------------------------------------ P4
P4C_STRATEGIES = ["linear", "random", "greedy", "tree", "mcts", "evolution", "graph", "graph_no_mechanism",
                  "graph_no_info_gain", "graph_no_interaction", "graph_no_conditions", "graph_no_dedup",
                  "graph_no_hw_prior"]
P4A_STRATEGIES = ["active", "predicted_gain", "random", "round_robin", "info_only", "active_no_other", "active_hw"]
P4C_TARGET_PCT = 40.0  # declared in docs/phase7/PREREGISTRATION.md (from the dev worlds)
P4C_SEED0 = 70_000     # Phase 4 used seeds 0-199 (dev) and 10000-10499 (confirmatory)


def p4_search_campaign(seed: int, strategy: str, scale: float = 1.0, split: str = "final") -> CampaignRecord:
    """Phase 4 world C (mechanism-aware search), replicating ``hypgraph.sim.run_c`` with our own lab so the full
    (spent, true gain) curve can be read."""
    from researchloop.hypgraph import sim as H

    w = H.make_world_c(seed)
    w.budget = w.budget * scale
    lab = H.LabC(w, seed, strategy)
    pool = w.pool
    if strategy in ("linear", "random", "greedy"):
        if strategy == "linear":
            order = list(pool)
        elif strategy == "random":
            import random

            order = list(pool)
            random.Random(H._seed("C-rand", seed)).shuffle(order)
        else:
            order = sorted(pool, key=lambda c: (c.keep_pred, c.cid))
        it = iter(order)
        res = H._finish(w, lab, H._accept_loop(w, lab, lambda s, st: next(it, None)))
    elif strategy == "tree":
        res = H._finish(w, lab, H._accept_loop(w, lab, H._tree_order(pool)))
    elif strategy == "mcts":
        res = H._finish(w, lab, H._accept_loop(w, lab, H._mcts_order(pool)))
    elif strategy == "evolution":
        res = H._evolution(w, lab, seed)
    elif strategy.startswith("graph"):
        res = H._graph(w, lab, seed, strategy)
    else:
        raise ValueError(strategy)
    curve = [(float(c), float(g)) for c, g in lab.curve[1:]]
    return CampaignRecord(
        task_id="sim-search", instance_id=f"{NAMESPACE}:C{seed}", split=split, category="system", family="worldC",
        policy=strategy, seed=seed, budget=float(w.budget), budget_unit="cost_units", utility=float(res["gain_pct"]),
        curve=curve, target=P4C_TARGET_PCT,
        reliability={"false_accepts": float(res["false_accepts"]), "repeat_ratio": float(res["repeat_ratio"])},
        ledger=from_sim(float(lab.spent), None).to_dict(),
        extra={"scale": scale, "measurements": res["measurements"], "mechanisms_tried": res["mechanisms_tried"]},
        source="hypgraph.sim world C (Phase 4)")


def p4_diagnosis_campaign(seed: int, strategy: str, split: str = "final") -> CampaignRecord:
    from researchloop.hypgraph import sim as H

    w = H.make_world_a(seed)
    r = H.run_a(w, seed, **H.A_STRATEGIES[strategy])
    correct = bool(r["correct"])
    curve = [(float(r["cost_to_correct"]), 1.0)] if correct else []
    return CampaignRecord(
        task_id="sim-diagnosis", instance_id=f"{NAMESPACE}:A{seed}", split=split, category="diagnosis",
        family="outside" if r["outside"] else "inside", policy=strategy, seed=seed, budget=float(w.budget),
        budget_unit="cost_units", utility=1.0 if correct else 0.0, curve=curve, target=1.0,
        reliability={"wrong": float(r["wrong"]), "inconclusive": float(r["inconclusive"])},
        ledger=from_sim(float(r["cost"]), None).to_dict(),
        extra={"experiments": r["experiments"]}, source="hypgraph.sim world A (Phase 4)")


# ------------------------------------------------------------------------------------------------ P5
P5_POLICIES = ["none", "full_history", "bm25", "success_only", "structured", "no_conditions", "no_mechanism",
               "no_counterexamples", "no_verification", "no_uncertainty", "no_verif_no_cx", "structured_budget",
               "long_context"]
P5_BUDGETS = (1.0, 2.0, 3.0, 4.0, 5.0)  # budget sweep in full measurements (5 = the Phase 5 study budget)
P5_TARGET_PCT = 40.0  # declared in docs/phase7/PREREGISTRATION.md (from the dev worlds)
P5_SEED0 = 50_000     # Phase 5 used seeds 0-199 (dev) and 10000-10499 (confirmatory)


def p5_world(seed: int, n_test: int = 6, budgets: tuple[float, ...] = P5_BUDGETS,
             policies: list[str] | None = None, split: str = "final") -> list[CampaignRecord]:
    """One Phase 5 memory world: history on old architectures, then test campaigns on old and new ones. The
    curve is a budget sweep (separate campaigns), since the simulator records no trajectory."""
    from researchloop.memory import sim as M
    from researchloop.memory.store import MemoryStore

    w = M.make_world(seed)
    with tempfile.TemporaryDirectory() as d:
        st = MemoryStore(Path(d) / "m.db")
        hist = M.history(w, st, "sim")
        records = st.readable("sim")
        st.close()
    tests = [M.make_task(w, 1000 + i, M.NEW if i % 2 else M.OLD, 1000.0 + i) for i in range(n_test)]
    pols = {p.name: p for p in M.policies()}
    out: list[CampaignRecord] = []
    for name in policies or P5_POLICIES:
        pol = pols[name]
        for ti, t in enumerate(tests):
            sweep = [(b, M.campaign(w, pol, t, records, hist, budget=b)) for b in budgets]
            def pct(g: float) -> float:
                return (1 - math.exp(-g)) * 100.0
            curve = []
            for b, res in sweep:
                curve.append((b, pct(res["gain"])))
            last = sweep[-1][1]
            new = t.arch in M.NEW
            out.append(CampaignRecord(
                task_id="sim-memory", instance_id=f"{NAMESPACE}:M{seed}", split=split,
                category="transfer" if new else "kernel", family="new_arch" if new else "old_arch", policy=name,
                seed=seed, budget=float(budgets[-1]), budget_unit="measurements", utility=pct(last["gain"]),
                curve=_monotone_sweep(curve), target=P5_TARGET_PCT,
                reliability={"misapply": float(last["misapply"]), "repeat_failures": float(last["repeat_failures"]),
                             "failures": float(last["failures"])},
                ledger=from_sim(float(last["measured"]) + 0.25 * float(last["probes"]), None).to_dict(),
                extra={"task_index": ti, "arch": t.arch, "probes": last["probes"],
                       "sweep": [(b, pct(r["gain"])) for b, r in sweep]},
                source="memory.sim (Phase 5)"))
    return out


def _monotone_sweep(curve: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """A budget sweep is not an anytime curve: utility at budget b comes from a separate campaign. For AUC and
    time-to-target the curve is read as 'best utility achievable with at most b', i.e. its running maximum."""
    out, best = [], -math.inf
    for b, u in curve:
        best = max(best, u)
        out.append((b, best))
    return out


# ------------------------------------------------------------------------------------------------ P6
def p6_tasks(n_in: int, n_transfer: int, namespace: str = NAMESPACE + "-meta") -> list[Any]:
    """Fresh meta held-out tasks (namespace rlbench1-meta), never seen by any Phase 6 meta run."""
    from researchloop.rsi.tasks import TRAIN_FAMILIES, TRANSFER_FAMILIES, sample

    ns = namespace
    return (sample("final", n_in, families=TRAIN_FAMILIES, namespace=ns)
            + sample("final", n_transfer, start=100_000, families=TRANSFER_FAMILIES, namespace=ns))


def p6_campaign(task: Any, arm: str, overlay: dict[str, Any], meta_gpu_s: float | None) -> CampaignRecord:
    rec = p2_campaign(task, arm, 0, 1.0, overlay=overlay, policy="adaptive_v1", meta_gpu_s=meta_gpu_s)
    rec.task_id, rec.category = "sim-meta", "meta" if task.family != "offload" else "transfer"
    rec.source = "Phase 6 final overlay on rlbench1-meta tasks"
    return rec


# ------------------------------------------------------------------------------------------------ batch
def _run(job: tuple[str, tuple[Any, ...]]) -> Any:
    kind, args = job
    if kind == "p2":
        td, arm, rep, scale = args
        from researchloop.rsi.tasks import task_from_dict

        return p2_campaign(task_from_dict(td), arm, rep, scale).to_dict()
    if kind == "p6":
        td, arm, overlay, meta = args
        from researchloop.rsi.tasks import task_from_dict

        return p6_campaign(task_from_dict(td), arm, overlay, meta).to_dict()
    if kind == "p4c":
        return p4_search_campaign(*args).to_dict()
    if kind == "p4a":
        return p4_diagnosis_campaign(*args).to_dict()
    if kind == "p5":
        return [r.to_dict() for r in p5_world(*args)]
    raise ValueError(kind)


def run_jobs(jobs: list[tuple[str, tuple[Any, ...]]], workers: int | None = None) -> list[CampaignRecord]:
    """Run simulator jobs (in parallel processes); results are deterministic and independent of ``workers``."""
    workers = workers if workers is not None else max(1, (os.cpu_count() or 2) - 2)
    if workers > 1 and len(jobs) > 8:
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(_run, jobs, chunksize=max(1, len(jobs) // (workers * 8))))
    else:
        res = [_run(j) for j in jobs]
    out: list[CampaignRecord] = []
    for r in res:
        for d in (r if isinstance(r, list) else [r]):
            out.append(CampaignRecord.from_dict(d))
    return out


__all__ = ["BENCH_VERSION", "NAMESPACE", "P2_POLICIES", "P4A_STRATEGIES", "P4C_STRATEGIES", "P5_POLICIES",
           "p2_campaign", "p2_tasks", "p4_diagnosis_campaign", "p4_search_campaign", "p5_world", "p6_campaign",
           "p6_tasks", "run_jobs"]
