"""Phase 5 real GPU transfer probes (pre-registered: docs/phase5/PREREGISTRATION.md §4).

    uv run python scripts/phase5_probe.py --work <dir> --out docs/phase5/probe

Memory = every real observation (run state DBs + Phase 4 controlled checks) in a fresh memory DB under
--work. For each target (a copy of examples/torch-gpu with its own state dir) the retrieval prediction is
written to predictions.json BEFORE any probe runs; then each experience's declared ProbeSpec is run through
the Phase 1 scheduler (3 paired, order-alternated replicates) behind the Phase 3 idle gate, recorded as
probe evidence, and the prediction is recomputed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import yaml

from researchloop.config import load_config
from researchloop.hwmodel.collect import wait_idle
from researchloop.memory.extract import from_phase4_real, from_state_db
from researchloop.memory.probe import run_probe, target_scope
from researchloop.memory.retrieve import Target, lookup, retrieve
from researchloop.memory.store import MemoryStore
from researchloop.scheduler.queue import Scheduler
from researchloop.storage.sqlite import Store

ROOT = Path(__file__).resolve().parent.parent
GPUS = {"A2000": ("GPU-4a0036d6-e688-1855-305d-d79937ae735c", "NVIDIA RTX A2000 Laptop GPU"),
        "3070Ti": ("GPU-50906442-4da9-44a7-4825-4f4f88288a00", "NVIDIA GeForce RTX 3070 Ti")}
TESTS = [  # id, target name, params override, tolerance, techniques of the experience
    ("P1a", "shape1024", {"m": 1024, "n": 1024, "k": 1024}, 2e-3, ["tf32"]),
    ("P1b", "shape1024", {"m": 1024, "n": 1024, "k": 1024}, 2e-3, ["fp16", "tf32"]),
    ("P2", "tol1e-2", {}, 1e-2, ["bf16"]),
]


def make_target(work: Path, name: str, params: dict, tol: float) -> Path:
    dest = work / f"torch-gpu-{name}"
    if not (dest / ".git").exists():
        subprocess.run(["sh", str(ROOT / "examples/setup_example.sh"), "torch-gpu", str(dest)], check=True,
                       capture_output=True)
    y = yaml.safe_load((dest / "researchloop.yaml").read_text())
    y["project"].update(name=f"p5probe-{name}", state_dir=str(dest / ".state"), worktree_root=str(dest / ".wt"))
    y["benchmark"]["params"].update(params)
    y["benchmark"]["params"].update(warmup=10, repeats=30)
    for c in y["metrics"]["constraints"]:
        if c["metric"] == "max_rel_error":
            c["value"] = tol
    y["memory"] = {"workload_family": "gemm"}
    (dest / "researchloop-p5.yaml").write_text(yaml.safe_dump(y, sort_keys=False))
    return dest / "researchloop-p5.yaml"


def predict(st: MemoryStore, tg: Target, techs: list[str]) -> dict:
    out = {}
    for m in ("structured", "full_history", "success_only"):
        it = lookup(retrieve(st.readable("real"), tg, method=m), techs)
        out[m] = None if it is None else {"p": it.p_applicable, "expected_gain_pct": it.expected_gain_pct,
                                          "excluded": it.excluded, "recommend_probe": it.recommend_probe,
                                          "closest_differs_in": it.nearest.get("differs"),
                                          "experience_id": it.experience_id}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpus", nargs="*", default=list(GPUS))
    ap.add_argument("--state-root", type=Path, default=Path.home() / ".local/state/researchloop")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    st = MemoryStore(a.work / "memory.db")
    for db in sorted(a.state_root.glob("*/state.db")):
        if "p5probe" not in db.parent.name:
            st.ingest("real", from_state_db(db))
    st.ingest("real", from_phase4_real(ROOT / "docs/phase4/real/results.json"))

    cfgs = {name: make_target(a.work, name, params, tol) for _, name, params, tol, _ in TESTS}
    preds = {}
    for tid, name, _, _, techs in TESTS:
        cfg = load_config(cfgs[name])
        for g in a.gpus:
            uuid, dname = GPUS[g]
            sc = target_scope(cfg, device_name=dname, device_uuid=uuid, code_hash=None, base_params={})
            preds[f"{tid}@{g}"] = predict(st, Target(scope=sc, capabilities={"triton": True}), techs)
    pfile = a.out / "predictions.json"
    if not pfile.exists():  # never overwrite the pre-probe predictions
        pfile.write_text(json.dumps({"written_at": time.time(), "predictions": preds}, indent=2))
    preds = json.loads(pfile.read_text())["predictions"]

    results = {}
    for g in a.gpus:
        uuid, dname = GPUS[g]
        try:
            gate = wait_idle([uuid], timeout_s=900)
        except TimeoutError as e:
            results[g] = {"skipped": f"GPU busy for 15 min: {e}"}
            continue
        for tid, name, _, _, techs in TESTS:
            cfg = load_config(cfgs[name])
            p = preds[f"{tid}@{g}"]["structured"]
            e = st.get("real", p["experience_id"])
            spec = e.verification.procedure.model_copy(update={"reps": 3})
            store = Store(cfg.state_dir / "state.db")
            obs = run_probe(cfg, store, Scheduler(store, cfg), spec, label=f"p5-{tid}-{g}", gpu_uuids=[uuid],
                            device_name=dname, techniques=e.techniques)
            obs = obs.model_copy(update={"workload_family": e.workload_family})
            st.ingest("real", [obs])
            sc = target_scope(cfg, device_name=dname, device_uuid=uuid, code_hash=None, base_params={})
            after = predict(st, Target(scope=sc, capabilities={"triton": True}), techs)
            ev = obs.evidence
            results[f"{tid}@{g}"] = {"idle_gate": gate, "probe": {"verdict": ev.verdict.value, "effect_pct": ev.effect_pct,
                                                                  "ci": ev.ci, "failed_constraints": ev.failed_constraints,
                                                                  "experiment_ids": ev.experiment_ids,
                                                                  "spec": spec.model_dump()},
                                     "before": preds[f"{tid}@{g}"], "after": after}
            (a.out / "results.json").write_text(json.dumps(results, indent=2, default=str))
            print(tid, g, ev.verdict.value, ev.effect_pct, "P before", p["p"], "after", after["structured"]["p"])
    (a.out / "results.json").write_text(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
