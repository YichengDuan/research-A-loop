"""Policy search on DEVELOPMENT seeds/worlds only (docs/phase2/PREREGISTRATION-2.md).

    uv run python scripts/phase2_policy_search.py --seeds 100 --out docs/phase2/search

Objective (fixed before the search): maximize the mean over the dev worlds of true_gain_pct,
subject to, in every dev world, regressions_accepted <= 0.5 x linear_v1 and bugs_accepted <= linear_v1.
Tie-break: fewer tokens. The full grid and the Pareto front are written out.
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from researchloop.evidence.config import EvidenceConfig
from researchloop.evidence.sim import DEV_WORLDS, WORLDS, run_campaign

LADDER = {"levels": [{"level": 2, "name": "micro"}]}
KEYS = ["true_gain_pct", "regressions_accepted", "bugs_accepted", "tokens", "gpu_s", "reviews", "false_accepts",
        "missed_good", "iterations", "invalid_full", "repeated_failures"]


def grid() -> dict[str, dict | None]:
    g: dict[str, dict | None] = {"linear_v1": None}
    for ladder, ab_stats in itertools.product([True, False], [True]):
        g[f"stats_off|ladder={int(ladder)}"] = {"policy": "adaptive_v1", "fidelity": LADDER,
                                                "ablate": ["stats"] + ([] if ladder else ["fidelity"])}
    for pairing, ladder, alpha, maxp, mindf, unp, prune in itertools.product(
            ["always", "promotion"], [True, False], [0.05, 0.10, 0.20], [3, 4, 6], [2, 3], [4.0, 6.0, 10.0],
            [0.1, 0.3]):
        if mindf > maxp - 1 or (pairing == "always" and unp != 6.0) or (not ladder and prune != 0.1):
            continue
        name = f"{pairing}|ladder={int(ladder)}|a={alpha}|maxp={maxp}|mindf={mindf}" + (
            f"|unp={unp}" if pairing == "promotion" else "") + (f"|prune={prune}" if ladder else "")
        g[name] = {"policy": "adaptive_v1", "fidelity": {**LADDER, "prune_probability": prune},
                   "ablate": [] if ladder else ["fidelity"],
                   "stats": {"pairing": pairing, "alpha": alpha, "max_pairs": maxp, "min_df_accept": mindf,
                             "unpaired_noise_pct": unp}}
    return g


def _job(args):
    name, cfgd, world, seeds = args
    wp = WORLDS[world]()
    ecfg = EvidenceConfig.model_validate(cfgd) if cfgd else None
    pol = "adaptive_v1" if cfgd else "linear_v1"
    rows = [run_campaign(pol, s, wp, ecfg) for s in seeds]
    return name, world, {k: statistics.fmean(float(r[k]) for r in rows) for k in KEYS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("docs/phase2/search"))
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    seeds = list(range(a.offset, a.offset + a.seeds))
    g = grid()
    jobs = [(n, c, w, seeds) for n, c in g.items() for w in DEV_WORLDS]
    res: dict[str, dict[str, dict]] = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for name, world, m in ex.map(_job, jobs, chunksize=4):
            res.setdefault(name, {})[world] = m
    lin = res["linear_v1"]
    table = []
    for name, per in res.items():
        gain = statistics.fmean(per[w]["true_gain_pct"] for w in DEV_WORLDS)
        reg = statistics.fmean(per[w]["regressions_accepted"] for w in DEV_WORLDS)
        tok = statistics.fmean(per[w]["tokens"] for w in DEV_WORLDS)
        feasible = all(per[w]["regressions_accepted"] <= 0.5 * lin[w]["regressions_accepted"]
                       and per[w]["bugs_accepted"] <= lin[w]["bugs_accepted"] for w in DEV_WORLDS)
        table.append({"name": name, "gain": gain, "regressions": reg, "tokens": tok, "feasible": feasible,
                      "per_world": per, "config": g[name]})
    table.sort(key=lambda r: (-r["gain"], r["tokens"]))
    best = next((r for r in table if r["feasible"] and r["name"] != "linear_v1"), None)
    pareto, best_reg = [], float("inf")
    for r in sorted(table, key=lambda r: (-r["gain"], r["regressions"])):
        if r["regressions"] < best_reg:
            pareto.append(r["name"])
            best_reg = r["regressions"]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "grid.json").write_text(json.dumps({"seeds": [seeds[0], seeds[-1]], "worlds": DEV_WORLDS,
                                                 "best": best and best["name"], "pareto": pareto,
                                                 "table": table}, indent=1))
    md = [f"# Policy search (dev seeds {seeds[0]}..{seeds[-1]}, worlds {DEV_WORLDS})", "",
          f"{len(table)} configurations. Objective: max mean true gain s.t. regressions <= 50% and bugs <= "
          f"linear_v1 in every dev world.", "", f"**Selected:** `{best and best['name']}`", "",
          "| rank | config | feasible | mean gain % | mean regressions | mean tokens | "
          + " | ".join(f"gain {w}" for w in DEV_WORLDS) + " |", "|---|---|---|---|---|---|" + "---|" * len(DEV_WORLDS)]
    for i, r in enumerate(table[:40], 1):
        md.append(f"| {i} | `{r['name']}` | {'yes' if r['feasible'] else 'no'} | {r['gain']:.2f} | "
                  f"{r['regressions']:.3f} | {r['tokens']:.3g} | "
                  + " | ".join(f"{r['per_world'][w]['true_gain_pct']:.2f}" for w in DEV_WORLDS) + " |")
    md += ["", "Pareto front (gain vs regressions): " + ", ".join(f"`{p}`" for p in pareto)]
    (a.out / "summary.md").write_text("\n".join(md))
    print("\n".join(md[:50]))


if __name__ == "__main__":
    main()
