"""Phase 8 measurement tool for the single-agent reference arms (Orca alone, autoresearch).

The agent runs this instead of the benchmark. It measures the repository's *current working tree* with the frozen
rlbench-1 evaluator through ResearchLoop's own scheduler (whole-GPU lock, the pinned GPU, NVML telemetry), so the
reference arms and the ResearchLoop arm pay for GPU time on the same meter. The agent's own processes cannot see a
GPU (the Orca runtime runs with CUDA_VISIBLE_DEVICES empty); the scheduler sets it per experiment.

It enforces the run's contract budget, exactly as the ResearchLoop arm's runtime does:
- GPU device-seconds: no new measurement once the run has spent its budget;
- candidates: at most ``max_candidates`` distinct non-baseline configurations (the contract's iteration budget;
  re-measuring an already measured configuration, or the baseline, costs GPU-s only).
It refuses, without spending anything, a tree whose protected files differ from the baseline (``kernel.py`` and
``bench/`` in the knob track) and knob values outside the contract.

    <python> scripts/phase8_measure.py --run-dir RUN_DIR [--fidelity full|small] [--note TEXT]
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from researchloop.bench import real as R  # noqa: E402


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""


def _tree_digest(d: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(x for x in d.rglob("*") if x.is_file() and "__pycache__" not in x.parts):
        h.update(str(f.relative_to(d)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def _log(run_dir: Path) -> list[dict[str, Any]]:
    p = run_dir / "measure-log.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--fidelity", choices=["full", "small"], default="full")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    run_dir = Path(a.run_dir).resolve()
    meta = json.loads((run_dir / "run.json").read_text())
    repo = Path(meta["repo"])
    c, task_dir = R.load(meta["task"])
    inst = R.instance(c, meta["instance"])

    with open(run_dir / "measure.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)  # one measurement at a time per run
        log = _log(run_dir)
        spent = sum(float(e.get("gpu_s") or 0.0) for e in log)
        budget = float(meta["gpu_s_budget"])

        # ---- protected files: the knob track allows rl_candidate.json only
        bad = []
        for rel in meta["protected_files"]:
            p = repo / rel
            want = meta["baseline_hashes"].get(rel)
            got = _tree_digest(p) if p.is_dir() else _sha(p)
            if got != want:
                bad.append(rel)
        if bad:
            print(f"REFUSED: protected file(s) differ from the baseline: {', '.join(bad)}. In this benchmark only "
                  f"rl_candidate.json may change. Restore them (git checkout -- {' '.join(bad)}). Nothing was "
                  f"measured or charged.")
            return 2

        # ---- knob values
        cfg_path = repo / "rl_candidate.json"
        try:
            raw_cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
            if not isinstance(raw_cfg, dict):
                raise ValueError("rl_candidate.json must hold a JSON object")
        except ValueError as e:
            print(f"REFUSED: rl_candidate.json is not valid JSON ({e}). Nothing was measured or charged.")
            return 2
        errs = []
        for k, v in raw_cfg.items():
            if k not in c.knobs:
                errs.append(f"unknown knob {k!r} (allowed: {sorted(c.knobs)})")
            elif v not in c.knobs[k] or isinstance(v, bool) != isinstance(c.knobs[k][0], bool):
                errs.append(f"{k}={v!r} is not one of {c.knobs[k]}")
        if errs:
            print("REFUSED: " + "; ".join(errs) + ". Nothing was measured or charged.")
            return 2
        cfg = R.normalize(c, raw_cfg)
        ck = R.key(cfg)
        base = R.key(R.knob_defaults(c))

        # ---- budgets
        if spent >= budget:
            print(f"BUDGET EXHAUSTED: {spent:.1f} of {budget:.0f} GPU-seconds spent. No further measurements are "
                  f"possible. Make sure your final choice is committed, write your report, and stop.")
            return 3
        seen = {e["config"] for e in log if e["config"] != base}
        if ck != base and ck not in seen and len(seen) >= int(meta["max_candidates"]):
            print(f"CANDIDATE BUDGET EXHAUSTED: {len(seen)} of {meta['max_candidates']} distinct configurations "
                  f"already measured. You may re-measure one of them or the baseline (GPU-seconds still apply), "
                  f"but not a new one. Measured: {sorted(seen)}")
            return 3

        # ---- snapshot the tree and measure through the scheduler
        from researchloop.config import load_config
        from researchloop.experiments.schema import ExperimentSpec, ExperimentStatus, ResourceRequest
        from researchloop.scheduler.queue import Scheduler
        from researchloop.storage.sqlite import Store

        n = len(log) + 1
        snap = run_dir / "worktrees" / "exp" / f"m{n:03d}"  # inside the project worktree_root (scheduler allowed root)
        if snap.exists():
            shutil.rmtree(snap)
        snap.mkdir(parents=True)
        shutil.copy(task_dir / "kernel.py", snap / "kernel.py")  # == the protected baseline (checked above)
        (snap / "rl_candidate.json").write_text(json.dumps(cfg, sort_keys=True))
        head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True,
                              text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True).stdout.strip())
        pcfg = load_config(run_dir / "project.yaml")
        store = Store(pcfg.state_dir / "state.db")
        level = 4 if a.fidelity == "full" else 2
        gpu = meta["gpu"]
        eid = f"{meta['run_id']}-m{n:03d}"
        art = pcfg.state_dir / "artifacts" / eid  # the scheduler requires artifacts under the state dir
        t0 = time.time()
        try:
            ex = Scheduler(store, pcfg)
            spec = ExperimentSpec(
                experiment_id=eid, run_id=meta["run_id"], command=[meta["python"], str(task_dir / "bench" / "bench.py")],
                working_directory=str(snap), environment={"CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
                resources=ResourceRequest(gpus=c.devices.gpus, gpu_uuids=[gpu] if gpu else None,
                                          min_free_vram_mb=c.devices.min_free_vram_mb, ram_mb=2000),
                timeout_s=600, benchmark_params=R.params_for(c, inst, level), expected_metrics=list(c.expected_metrics),
                artifact_dir=str(art))
            ex.submit(spec)
            res = ex.wait(eid)
        finally:
            store.close()
        mf = art / "metrics.json"
        m = json.loads(mf.read_text()) if res.status == ExperimentStatus.SUCCEEDED and mf.exists() else {}
        gpu_s = (res.elapsed_time or 0.0) * c.devices.gpus
        ok = bool(m) and R._constraint_ok(c, m)
        entry = {"n": n, "experiment_id": eid, "t_submit": t0, "t_done": time.time(), "config": ck, "knobs": cfg,
                 "baseline": ck == base, "fidelity": a.fidelity, "level": level, "status": res.status.value,
                 "failure_reason": res.failure_reason, "gpu_s": gpu_s, "head": head, "dirty_tracked": dirty,
                 "metrics": {k: m.get(k) for k in c.expected_metrics if k in m}, "constraints_ok": ok,
                 "note": a.note[:200]}
        with open(run_dir / "measure-log.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")
        spent += gpu_s
        seen_after = len(seen | ({ck} if ck != base else set()))

    obj = c.objective.metric
    print(f"status: {res.status.value}" + (f" ({res.failure_reason})" if res.failure_reason else ""))
    print(f"config: {json.dumps(cfg, sort_keys=True)}  fidelity: {a.fidelity}")
    if m:
        print(f"{obj}: {m.get(obj):.6g}")
        for k in c.constraints:
            print(f"{k.metric}: {m.get(k.metric)}  (required {k.op} {k.value})")
        print(f"constraints_ok: {ok}")
    prev_base = [e for e in _log(run_dir) if e["baseline"] and e["level"] == level and e["metrics"].get(obj)]
    if prev_base:
        print(f"latest baseline {obj} at this fidelity: {prev_base[-1]['metrics'][obj]:.6g}")
    print(f"gpu_seconds_used: {spent:.1f} / {budget:.0f}")
    print(f"candidates_used: {seen_after} / {meta['max_candidates']}")
    return 0 if res.status == ExperimentStatus.SUCCEEDED else 1


if __name__ == "__main__":
    sys.exit(main())
