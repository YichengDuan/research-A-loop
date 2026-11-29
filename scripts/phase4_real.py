"""Phase 4 real checks on this workstation's GPUs (pre-registered: docs/phase4/PREREGISTRATION.md §4).

    uv run python scripts/phase4_real.py --work /tmp/p4 --out docs/phase4/real/results.json

1. Discrimination (M4.1): for each hidden bottleneck case x GPU, measure every isolable intervention
   against the base in paired, order-alternated replicates (through the scheduler; each version a
   commit). Strategies are then replayed on the same measured effects; the active policy's
   conclusion is recorded in the graph (label phase4-real-<gpu>).
2. Factorials (M4.2): F1 fp16 x TF32 on examples/torch-gpu, F2 pinned copy x fused chain on
   examples/bottleneck-gpu, 2x2 blocks per GPU, recorded as local controlled designs.
Every measurement waits for an idle GPU (Phase 3 idle gate). Ids are idempotent: re-running the
script reuses finished experiments.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

from researchloop.config import load_config
from researchloop.hwmodel.collect import wait_idle
from researchloop.hypgraph.graph import GraphStore
from researchloop.hypgraph.policy import HypothesisGraphPolicy
from researchloop.hypgraph.runner import (
    BenchRunner,
    _cfg_on,
    measure_options,
    record_factorial,
    replay_discrimination,
    run_factorial,
)
from researchloop.scheduler.queue import Scheduler
from researchloop.storage.sqlite import Store

ROOT = Path(__file__).resolve().parent.parent
GPUS = {"A2000": "GPU-4a0036d6-e688-1855-305d-d79937ae735c", "3070Ti": "GPU-50906442-4da9-44a7-4825-4f4f88288a00"}
STRATEGIES = ["active", "round_robin", "predicted_gain", "random", "info_only"]


def setup(example: str, work: Path) -> Path:
    dest = work / example
    if not (dest / ".git").exists():
        subprocess.run(["sh", str(ROOT / "examples" / "setup_example.sh"), example, str(dest)], check=True,
                       capture_output=True)
    return dest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, default=ROOT / "docs/phase4/real/cases.json")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpus", nargs="*", default=list(GPUS))
    ap.add_argument("--tag", default="p4")
    ap.add_argument("--no-idle-gate", action="store_true",
                    help="Skip the utilization idle gate (measurements may share the GPU with other work)")
    ap.add_argument("--busy-vram-mb", type=int, default=None,
                    help="Override scheduler.busy_vram_threshold_mb (an idle desktop/model server holding VRAM); "
                         "the utilization-based idle gate still applies")
    a = ap.parse_args()
    spec = json.loads(a.cases.read_text())
    a.work.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {"started": time.time(), "discrimination": [], "factorials": []}
    dx = spec["discrimination"]
    bn = setup("bottleneck-gpu", a.work)
    cfg_bn = load_config(str(bn / "researchloop.yaml"))
    if a.busy_vram_mb:
        cfg_bn.scheduler.busy_vram_threshold_mb = a.busy_vram_mb
    store_bn = Store(cfg_bn.state_dir / "state.db")
    ex_bn = Scheduler(store_bn, cfg_bn)
    for gname in a.gpus:
        uuid = GPUS[gname]
        for case, params in dx["cases"].items():
            base = {**spec["common_params"], **params}
            label = f"phase4-real-{gname}"
            runner = BenchRunner(cfg_bn, store_bn, ex_bn, label, base_params=base, gpu_uuids=[uuid])
            if not a.no_idle_gate:
                wait_idle([uuid])
            iso = [o for o in dx["options"] if o.get("isolated", True)]
            m = measure_options(runner, iso, reps=spec["reps"], tag=f"{a.tag}-{case}")
            obs = m["observations"]
            reps = {}
            for st in STRATEGIES:
                r = replay_discrimination(dx, obs, st)
                reps[st] = {k: r[k] for k in ("measured", "cost", "conclusion")}
            act = replay_discrimination(dx, obs, "active")
            gs = GraphStore(store_bn, f"{label}-{case}")
            pol = HypothesisGraphPolicy(_cfg_on(cfg_bn), gs.load())
            rec = pol.record_discrimination(act["_disc"], {h: dx["labels"][h] for h in dx["hypotheses"]},
                                            runner.scope(), {k: v for k, v in m["experiments"].items()
                                                             if k in act["measured"]})
            with store_bn.tx():
                gs.save(pol.g)
            row = {"gpu": gname, "uuid": uuid, "case": case, "params": base, "observations": obs,
                   "raw": m["raw"], "strategies": reps, "graph": rec, "facts": pol.g.facts()}
            out["discrimination"].append(row)
            print(json.dumps({"gpu": gname, "case": case, "obs": obs,
                              "active": reps["active"]["measured"],
                              "leader": reps["active"]["conclusion"]["leader"],
                              "status": reps["active"]["conclusion"]["status"]}), flush=True)
            a.out.write_text(json.dumps(out, indent=1, default=str))
    for f in spec["factorials"]:
        repo = setup(f["example"], a.work)
        cfg = load_config(str(repo / "researchloop.yaml"))
        if a.busy_vram_mb:
            cfg.scheduler.busy_vram_threshold_mb = a.busy_vram_mb
        store = Store(cfg.state_dir / "state.db")
        ex = Scheduler(store, cfg)
        for gname in a.gpus:
            uuid = GPUS[gname]
            base = {**(spec["common_params"] if f["example"] == "bottleneck-gpu" else {}), **f["base_params"]}
            label = f"phase4-real-{f['id']}-{gname}"
            runner = BenchRunner(cfg, store, ex, label, base_params=base, gpu_uuids=[uuid])
            if not a.no_idle_gate:
                wait_idle([uuid])
            res = run_factorial(runner, f["a"], f["b"], blocks=spec["blocks"], tag=f"{a.tag}-{f['id']}")
            if res["estimate"] is not None:
                res["graph"] = record_factorial(store, label, runner, f["a"], f["b"], res)
            out["factorials"].append({"id": f["id"], "gpu": gname, "uuid": uuid, **res})
            e = res["estimate"] or {}
            print(json.dumps({"id": f["id"], "gpu": gname, "verdict": e.get("verdict"), "delta": e.get("delta"),
                              "ci": [e.get("ci_low"), e.get("ci_high")], "raw": e.get("delta_raw_ci"),
                              "pct": e.get("pct_vs_00"), "proposal": res["proposal"]["action"]}), flush=True)
            a.out.write_text(json.dumps(out, indent=1, default=str))
    out["finished"] = time.time()
    a.out.write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
