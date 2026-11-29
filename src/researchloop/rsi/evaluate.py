"""Trusted evaluation: run a research policy on a task and score it with ground truth it never sees.

This is the "independent evaluation program" of the roadmap (6.2). The candidate policy is *data*
(a validated overlay); the code that runs it is the Phase 2 runtime controller inside the Phase 2
simulator, and the score uses the simulator's ground truth (true effects, metric bugs, regressions),
which the policy only ever sees through noisy measurements. The policy cannot reach this module, the
task definitions, the budgets or the scoring rule.

The utility of one campaign is its *true* end-to-end speed-up at the task's fixed GPU budget
(``gain_pct``); reliability is the number of regressions and metric bugs it accepted; costs are the
simulated GPU-seconds and tokens it spent. Time-to-target is read from the accept trajectory.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from researchloop.evidence.sim import run_campaign
from researchloop.rsi.surface import evidence_config, policy_hash
from researchloop.rsi.tasks import Task, campaign_seed, task_dict, task_from_dict

EVAL_VERSION = "rsi-eval-1"
TARGET_GAIN_PCT = 5.0  # pre-registered time-to-target threshold (docs/phase6/PREREGISTRATION.md)
RESULT_KEYS = ("true_gain_pct", "true_gain_factor", "regressions_accepted", "bugs_accepted", "false_accepts",
               "missed_good", "gpu_s", "tokens", "reviews", "n_full", "n_low", "n_accepted", "iterations",
               "pruned", "repeated_failures", "duplicates_reused", "audits", "audit_false_rejections",
               "bugs_caught", "invalid_full")


def eval_key(overlay: dict[str, Any], task_id: str, rep: int, scale: float) -> str:
    return f"{EVAL_VERSION}|{policy_hash(overlay)}|{task_id}|{rep}|{scale:g}"


def time_to_target(traj: list[tuple[float, float]], target: float, budget: float) -> tuple[float, bool]:
    """GPU-s until the true gain first reaches ``target`` (censored at the budget)."""
    for g, gain in traj:
        if gain >= target:
            return float(g), True
    return float(budget), False


def run_one(overlay: dict[str, Any], task: Task, rep: int, scale: float = 1.0) -> dict[str, Any]:
    ecfg = evidence_config(overlay)
    wp = task.world_params(scale)
    pol = "linear_v1" if ecfg.policy == "linear_v1" else "adaptive_v1"
    st = run_campaign(pol, campaign_seed(task.task_id, rep), wp, ecfg if pol == "adaptive_v1" else None)
    out = {k: float(st.get(k, 0.0) or 0.0) for k in RESULT_KEYS}
    ttt, reached = time_to_target(st.get("trajectory", []), TARGET_GAIN_PCT, wp.gpu_budget)
    out.update(ttt_gpu_s=ttt, reached_target=reached, budget_gpu_s=wp.gpu_budget, family=task.family)
    return out


def _job(args: tuple[dict[str, Any], dict[str, Any], int, float]) -> dict[str, Any]:
    overlay, td, rep, scale = args
    return run_one(overlay, task_from_dict(td), rep, scale)


class Evaluator:
    """Batched, cached evaluation. ``charge`` is called once per *new* campaign (the ledger)."""

    def __init__(self, workers: int | None = None, cache: Any = None, charge: Any = None):
        self.workers = workers if workers is not None else max(1, (os.cpu_count() or 2) - 2)
        self.cache = cache  # object with get(key) -> dict | None and put(key, dict)
        self.charge = charge  # callable(category, result) for campaigns actually run
        self._pool: ProcessPoolExecutor | None = None
        self.new_gpu_s = 0.0  # GPU-s of campaigns actually run (cache hits are free)
        self.new_campaigns = 0

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None

    def run(self, jobs: list[tuple[dict[str, Any], Task, int, float]], category: str) -> list[dict[str, Any]]:
        keys = [eval_key(o, t.task_id, r, s) for o, t, r, s in jobs]
        out: list[dict[str, Any] | None] = [None] * len(jobs)
        todo: list[int] = []
        seen: dict[str, int] = {}
        for i, k in enumerate(keys):
            hit = self.cache.get(k) if self.cache is not None else None
            if hit is not None:
                out[i] = hit
            elif k in seen:
                continue
            else:
                seen[k] = i
                todo.append(i)
        args = [(jobs[i][0], task_dict(jobs[i][1]), jobs[i][2], jobs[i][3]) for i in todo]
        if args:
            if self.workers > 1 and len(args) > 4:
                if self._pool is None:
                    self._pool = ProcessPoolExecutor(self.workers)
                res = list(self._pool.map(_job, args, chunksize=max(1, len(args) // (self.workers * 4))))
            else:
                res = [_job(a) for a in args]
            for i, r in zip(todo, res):
                out[i] = r
                if self.charge is not None:  # charge before caching: a crash in between over-charges, never under-
                    self.charge(category, r)
                if self.cache is not None:
                    self.cache.put(keys[i], r)
                self.new_gpu_s += r["gpu_s"]
                self.new_campaigns += 1
        for i, k in enumerate(keys):  # duplicates inside one batch
            if out[i] is None:
                out[i] = out[seen[k]]
        return [o for o in out if o is not None]
