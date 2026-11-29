"""Collect Phase 3 diagnosis cases: an Nsight Systems timeline of each case (through the scheduler) plus
an unprofiled verification measurement that checks the case's designed cause by a pre-registered rule.

    uv run python scripts/phase3_diagnosis.py --cases docs/phase3/workloads/test-diagnosis.json \
        --profiles docs/phase3/data/profiles-dev --out docs/phase3/data/test/diagnosis.json

Verification rules (PREREGISTRATION.md §5), computed from unprofiled timings and the measured device
curves, never from the timeline being evaluated:
  pcie     the resident (no-offload) counterpart is >= 2x faster
  launch   the measured host dispatch of the graph's ops accounts for >= 60% of the measured time
  memory   sum of the memory-curve times of its kernels >= 60% of the measured time
  compute  sum of the compute-curve times of its kernels >= 60% of the measured time
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from researchloop.config import load_config
from researchloop.hwmodel import collect, diagnosis
from researchloop.hwmodel.model import HardwareModel
from researchloop.hwmodel.profile import DeviceProfile
from researchloop.scheduler.queue import Scheduler
from researchloop.storage.sqlite import Store

A = "GPU-4a0036d6-e688-1855-305d-d79937ae735c"
B = "GPU-50906442-4da9-44a7-4825-4f4f88288a00"


def verify(case: dict, meas: dict[str, float], m: HardwareModel, dev: str) -> tuple[bool, dict]:
    T = meas["case"]
    g, sr = m.schedule(case["workload"], [dev])
    p = m.profiles[dev]
    lab = case["label"]
    if lab == "pcie":
        r = T / meas["resident"]
        return r >= 2.0, {"resident_speedup": r}
    if lab == "launch":
        share = sr.host_issue_s / T
        return share >= 0.6, {"host_dispatch_share": share}
    mem = p.curve("copy") or p.curve("ew")
    tm = sum(mem.time(n.bytes) for n in g.nodes if n.kind == "kernel")
    tc = sum(p.curve(n.op).time(n.flops) for n in g.nodes
             if n.kind == "kernel" and n.op.startswith(("gemm_", "bmm_", "sdpa_")))
    if lab == "memory":
        return tm / T >= 0.6, {"memory_curve_share": tm / T}
    return tc / T >= 0.6, {"compute_curve_share": tc / T}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--profiles", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", default="examples/hw-probe/researchloop.yaml")
    ap.add_argument("--tag", default="diag")
    ap.add_argument("--gpus", nargs="*", default=[A, B])
    a = ap.parse_args()
    cfg = load_config(a.config)
    store = Store(cfg.state_dir / "state.db")
    ex = Scheduler(store, cfg)
    py = cfg.vars["python"]
    m = HardwareModel()
    for f in sorted(a.profiles.glob("*.profile.json")):
        m.add_profile(DeviceProfile.model_validate_json(f.read_text()))
    cases = json.loads(a.cases.read_text())
    out = []
    for dev in a.gpus:
        for i, c in enumerate(cases):
            eid = f"hw-{a.tag}-{dev[-8:]}-{i}"
            prefix = str(cfg.state_dir / "artifacts" / eid / "timeline")
            t0 = time.time()
            res, _ = collect.run_probe(ex, cfg, f"hw-{a.tag}", eid, py,
                                       {"suite": "workloads", "workloads": [c["workload"]], "repeats": 5,
                                        "warmup": 2, "marker": True}, [dev], command=diagnosis.nsys_argv(prefix, [py, collect.PROBE_PATH]))
            text, err = diagnosis.finish_report(prefix)
            cost = time.time() - t0
            if text is None:
                ob = {"action": "timeline", "available": False, "error": err, "cost_s": cost}
            else:
                o = diagnosis.classify_timeline(diagnosis.parse_gputrace(text), m, c["workload"], [dev])
                o.cost_s = cost
                ob = o.model_dump()
            vw = [c["workload"]] + [v for v in c.get("verify", {}).values()]
            vres, vdoc = collect.run_probe(ex, cfg, f"hw-{a.tag}", eid + "-verify", py,
                                           {"suite": "workloads", "workloads": vw, "repeats": 15, "warmup": 3}, [dev])
            meas = {}
            if vdoc:
                recs = vdoc["records"]
                meas["case"] = recs[0]["median_s"]
                for (k, _), r in zip(c.get("verify", {}).items(), recs[1:]):
                    meas[k] = r["median_s"]
            ok, why = verify(c, meas, m, dev) if "case" in meas else (False, {"error": "verification failed"})
            row = {"label": c["label"], "workload": c["workload"], "device": dev, "observation": ob,
                   "verification": {"measured_s": meas, **why}, "verified": ok, "experiment": res.status.value}
            out.append(row)
            print(json.dumps({k: row[k] for k in ("label", "device", "verified")}),
                  ob.get("outcome"), json.dumps(why), f"cost {cost:.1f}s", flush=True)
    a.out.write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
