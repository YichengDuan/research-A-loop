"""EXPLORATORY (not pre-registered): extend the round-2 grid past its edge (alpha, unpaired noise) on dev seeds.

    uv run python scripts/phase2_boundary_explore.py
"""

from __future__ import annotations

import itertools
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from phase2_policy_search import LADDER, _job  # noqa: E402

from researchloop.evidence.sim import DEV_WORLDS  # noqa: E402


def main():
    seeds = list(range(100))
    g = {"linear_v1": None}
    for alpha, unp, maxp in itertools.product([0.2, 0.3, 0.4, 0.5], [10.0, 15.0, 25.0], [3, 4]):
        g[f"promotion|ladder=1|a={alpha}|maxp={maxp}|mindf=2|unp={unp}|prune=0.1"] = {
            "policy": "adaptive_v1", "fidelity": {**LADDER, "prune_probability": 0.1},
            "stats": {"pairing": "promotion", "alpha": alpha, "max_pairs": maxp, "min_df_accept": 2,
                      "unpaired_noise_pct": unp}}
    jobs = [(n, c, w, seeds) for n, c in g.items() for w in DEV_WORLDS]
    res: dict = {}
    with ProcessPoolExecutor(18) as ex:
        for name, world, m in ex.map(_job, jobs, chunksize=2):
            res.setdefault(name, {})[world] = m
    lin = res["linear_v1"]
    rows = []
    for n, per in res.items():
        feas = all(per[w]["regressions_accepted"] <= 0.5 * lin[w]["regressions_accepted"]
                   and per[w]["bugs_accepted"] <= lin[w]["bugs_accepted"] for w in DEV_WORLDS)
        rows.append((statistics.fmean(per[w]["true_gain_pct"] for w in DEV_WORLDS),
                     statistics.fmean(per[w]["regressions_accepted"] for w in DEV_WORLDS), feas, n))
    out = ["# EXPLORATORY boundary extension (dev seeds 0..99; not pre-registered, not confirmed)", "",
           "| config | feasible | mean gain % | mean regressions |", "|---|---|---|---|"]
    for gain, reg, feas, n in sorted(rows, reverse=True):
        out.append(f"| `{n}` | {'yes' if feas else 'no'} | {gain:.2f} | {reg:.3f} |")
    Path("docs/phase2/search/boundary_exploratory.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
