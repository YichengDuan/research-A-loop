"""Task suite for meta evaluation: parametric families of synthetic research campaigns, split by purpose.

A *task* is one Phase 2 simulated optimization campaign (`evidence.sim.WorldParams`) with its own
candidate distribution, measurement noise, low->full transfer, failure/bug rates and fixed GPU budget.
Tasks are generated deterministically from their id, so a split is a disjoint namespace of ids:

- ``dev``       proposers and screening see these (with their diagnostics);
- ``promotion`` the independent gate samples a fresh *rotating* subset of a finite pool per generation;
- ``canary``    post-promotion trial (shadow run on never-used tasks; may trigger rollback);
- ``final``     sealed: opened once per meta run, after the last generation (registry-enforced).

Families ``kernel``, ``systems``, ``fragile`` and ``screen_trap`` appear in every split. The family
``offload`` (costly full runs, tight budgets, different transfer) appears **only** in ``final`` and is the
cross-task transfer test (H6.1). These are our own constructions, not real hardware.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import asdict, dataclass
from typing import Any

from researchloop.evidence.sim import WorldParams

SUITE_VERSION = "rsi-tasks-1"
TRAIN_FAMILIES = ("kernel", "systems", "fragile", "screen_trap")
TRANSFER_FAMILIES = ("offload",)
SPLITS = ("dev", "promotion", "canary", "final")

_CAT_NAMES = ("tiling", "fusion", "precision", "layout", "memory", "overlap", "launch", "comm")


@dataclass(frozen=True)
class Task:
    task_id: str
    split: str
    family: str
    world: dict[str, Any]

    def world_params(self, budget_scale: float = 1.0) -> WorldParams:
        w = dict(self.world)
        w["categories"] = {k: tuple(v) for k, v in w["categories"].items()}
        w["mix"] = tuple(tuple(x) for x in w["mix"])
        wp = WorldParams(**w)
        if budget_scale != 1.0:
            wp.gpu_budget = wp.gpu_budget * budget_scale
            wp.max_iterations = max(4, int(round(wp.max_iterations * budget_scale)))
        return wp


def _rng(task_id: str) -> random.Random:
    return random.Random(int(hashlib.sha256(f"{SUITE_VERSION}:{task_id}".encode()).hexdigest()[:16], 16))


def campaign_seed(task_id: str, rep: int) -> int:
    """Seed of one campaign; unique per (task, rep) so tasks never share candidate streams."""
    return int(hashlib.sha256(f"{SUITE_VERSION}:{task_id}:{rep}".encode()).hexdigest()[:12], 16)


def _categories(r: random.Random, n: int, b_lo: float, b_hi: float, tau_lo: float, tau_hi: float,
                names: tuple[str, ...] = _CAT_NAMES) -> dict[str, tuple[float, float, float]]:
    cats = r.sample(list(names), n)
    return {c: (round(r.uniform(-1.0, 1.5), 3), round(r.uniform(b_lo, b_hi), 3), round(r.uniform(tau_lo, tau_hi), 3))
            for c in cats}


def _mix(r: random.Random, p_bad: tuple[float, float], p_strong: tuple[float, float], bad_mu: tuple[float, float],
         mod_mu: tuple[float, float], strong_mu: tuple[float, float]) -> tuple[tuple[float, float, float], ...]:
    pb = r.uniform(*p_bad)
    ps = r.uniform(*p_strong)
    pm = max(0.0, 1.0 - pb - ps)
    return ((round(pb, 3), round(r.uniform(*bad_mu), 2), round(r.uniform(3.0, 6.0), 2)),
            (round(pm, 3), round(r.uniform(*mod_mu), 2), round(r.uniform(1.5, 3.0), 2)),
            (round(ps, 3), round(r.uniform(*strong_mu), 2), round(r.uniform(2.5, 4.5), 2)))


def make_world(family: str, r: random.Random) -> dict[str, Any]:
    full = r.choice([10.0, 15.0, 20.0, 25.0, 30.0])
    runs = r.randint(18, 36)  # budget in full-fidelity runs
    w: dict[str, Any] = dict(full_gpu_s=full, low_gpu_s=round(full * r.uniform(0.08, 0.15), 2),
                             gpu_budget=full * runs, max_iterations=40, min_effect=2.0,
                             tokens_per_iteration=r.choice([20_000.0, 30_000.0, 40_000.0]),
                             tokens_per_review=r.choice([15_000.0, 20_000.0, 30_000.0]),
                             review_catch=round(r.uniform(0.75, 0.95), 3), p_sticky=round(r.uniform(0.4, 0.7), 3),
                             p_duplicate=round(r.uniform(0.04, 0.12), 3), within_sigma=0.01,
                             bug_apparent=60.0, bug_true=-3.0)
    if family == "kernel":  # low noise, many modest winners, screens transfer well
        w.update(categories=_categories(r, r.randint(2, 4), 0.7, 1.1, 1.0, 2.5),
                 mix=_mix(r, (0.40, 0.55), (0.08, 0.15), (-6, -3), (2.5, 4.0), (8, 13)),
                 sigma_full=r.uniform(0.015, 0.03), sigma_low=r.uniform(0.03, 0.05), drift_step=r.uniform(0.005, 0.01),
                 p_fail=r.uniform(0.05, 0.10), p_bug=r.uniform(0.01, 0.04))
    elif family == "systems":  # noisy, drifting, rare strong winners
        w.update(categories=_categories(r, r.randint(2, 4), 0.4, 0.9, 2.0, 4.0),
                 mix=_mix(r, (0.55, 0.70), (0.04, 0.10), (-4, -1), (1.0, 2.5), (7, 12)),
                 sigma_full=r.uniform(0.04, 0.07), sigma_low=r.uniform(0.06, 0.09), drift_step=r.uniform(0.012, 0.025),
                 p_fail=r.uniform(0.08, 0.14), p_bug=r.uniform(0.02, 0.05))
    elif family == "fragile":  # many failures and metric bugs
        w.update(categories=_categories(r, r.randint(2, 4), 0.5, 1.0, 1.5, 3.5),
                 mix=_mix(r, (0.45, 0.60), (0.08, 0.14), (-5, -2), (2.0, 3.5), (8, 12)),
                 sigma_full=r.uniform(0.025, 0.045), sigma_low=r.uniform(0.04, 0.07), drift_step=r.uniform(0.008, 0.015),
                 p_fail=r.uniform(0.15, 0.25), p_bug=r.uniform(0.06, 0.12))
    elif family == "screen_trap":  # low fidelity is weakly or wrongly related to full fidelity
        w.update(categories=_categories(r, r.randint(2, 4), -0.2, 0.4, 3.0, 7.0),
                 mix=_mix(r, (0.45, 0.60), (0.08, 0.14), (-5, -2), (2.0, 3.5), (8, 12)),
                 sigma_full=r.uniform(0.025, 0.045), sigma_low=r.uniform(0.05, 0.08), drift_step=r.uniform(0.008, 0.015),
                 p_fail=r.uniform(0.06, 0.12), p_bug=r.uniform(0.02, 0.05))
    elif family == "offload":  # TRANSFER ONLY: costly full runs, tight budget, unseen categories
        full = r.choice([40.0, 50.0, 60.0])
        runs = r.randint(12, 20)
        w.update(full_gpu_s=full, low_gpu_s=round(full * r.uniform(0.05, 0.1), 2), gpu_budget=full * runs,
                 categories=_categories(r, r.randint(2, 3), 0.3, 0.8, 2.0, 4.0,
                                        names=("prefetch", "pinning", "chunking", "streams", "compression")),
                 mix=_mix(r, (0.45, 0.60), (0.10, 0.18), (-6, -2), (2.0, 4.0), (9, 15)),
                 sigma_full=r.uniform(0.03, 0.06), sigma_low=r.uniform(0.05, 0.09), drift_step=r.uniform(0.01, 0.02),
                 p_fail=r.uniform(0.10, 0.18), p_bug=r.uniform(0.03, 0.07))
    else:
        raise ValueError(f"unknown task family {family!r}")
    for k in ("sigma_full", "sigma_low", "drift_step", "p_fail", "p_bug"):
        w[k] = round(w[k], 4)
    return w


def make_task(split: str, family: str, index: int, namespace: str = "") -> Task:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if family in TRANSFER_FAMILIES and split != "final":
        raise ValueError(f"family {family!r} is reserved for the final transfer test")
    tid = f"{namespace + ':' if namespace else ''}{split}/{family}/{index}"
    return Task(tid, split, family, make_world(family, _rng(tid)))


def sample(split: str, n: int, *, start: int = 0, families: tuple[str, ...] = TRAIN_FAMILIES,
           namespace: str = "") -> list[Task]:
    """n tasks, round-robin over families, indices start..start+n-1 within the split."""
    return [make_task(split, families[i % len(families)], start + i, namespace) for i in range(n)]


def pool(split: str, size: int, namespace: str = "") -> list[Task]:
    return sample(split, size, namespace=namespace)


def rotate(pool_tasks: list[Task], n: int, generation: int, salt: str) -> list[Task]:
    """A fresh, family-stratified subset of a finite pool for one generation (rotating promotion set)."""
    by_fam: dict[str, list[Task]] = {}
    for t in pool_tasks:
        by_fam.setdefault(t.family, []).append(t)
    r = random.Random(f"rotate:{salt}:{generation}")
    fams = sorted(by_fam)
    out: list[Task] = []
    per = max(1, n // len(fams))
    for f in fams:
        out += r.sample(by_fam[f], min(per, len(by_fam[f])))
    return out[:n]


def task_dict(t: Task) -> dict[str, Any]:
    return asdict(t)


def task_from_dict(d: dict[str, Any]) -> Task:
    return Task(d["task_id"], d["split"], d["family"], d["world"])
