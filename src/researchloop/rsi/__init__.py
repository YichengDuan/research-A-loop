"""Phase 6: resource-constrained recursive self-improvement of the research policy (ADR-0006).

Optional and external to the research runtime: nothing in `core/loop.py` imports this package. The
meta loop produces versioned *policy overlays* for the Phase 2 evidence layer; a project uses one only
when a human exports it into its config (`researchloop rsi export`). With the meta loop unused, the
runtime is the ordinary Phase 1–5 runtime.
"""

from __future__ import annotations

from typing import Any

from researchloop.rsi.tasks import TRAIN_FAMILIES, TRANSFER_FAMILIES, Task, sample


def final_tasks(n_in: int, n_transfer: int) -> list[Task]:
    """The sealed final test set: in-distribution families plus the unseen transfer family."""
    return (sample("final", n_in, families=TRAIN_FAMILIES)
            + sample("final", n_transfer, start=100_000, families=TRANSFER_FAMILIES))


def final_test(registry: Any, run_id: str, overlays: dict[str, dict[str, Any]], tasks: list[Task],
               workers: int | None = None, cache: Any = None) -> dict[str, list[dict[str, Any]]]:
    """Open the meta run's sealed final test once and evaluate the given policies on it.

    ``cache`` (default: the run's registry) may be a store shared between meta runs: final results are a
    pure function of (policy, task), and nothing computed here ever flows back into a meta run."""
    from researchloop.rsi.evaluate import Evaluator

    registry.open_final(run_id)
    ev = Evaluator(workers=workers, cache=cache if cache is not None else registry,
                   charge=lambda cat, r: registry.charge(run_id, "final", campaigns=1, gpu_s=float(r["gpu_s"]),
                                                         tokens=float(r["tokens"])))
    try:
        out = {name: ev.run([(ov, t, 0, 1.0) for t in tasks], "final") for name, ov in overlays.items()}
    finally:
        ev.close()
    registry.event(run_id, "final_evaluated", {"policies": sorted(overlays), "tasks": len(tasks)})
    return out
