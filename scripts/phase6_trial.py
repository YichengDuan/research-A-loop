"""Phase 6 M6.5: controlled trial of a promoted policy in the real runtime on a real GPU (no tokens).

    uv run python scripts/phase6_trial.py --overlay '{"stats": {"alpha": 0.1125}}' --gpu <UUID> \
        --reps 2 --work /tmp/p6trial --out docs/phase6/trial

The real torch-gpu example (4096^3 matmul; mock coordinator/engineer proposing tf32, fp16, bf16; frozen
accuracy constraint max_rel_error <= 2e-3) runs under the Phase 2 adaptive defaults (v0) and under the promoted
overlay, alternating, each in a fresh git repo and state dir, pinned to one GPU. This is a reliability trial
(does the promoted policy run cleanly in the real runtime, within budget, with the same correct decisions:
accept tf32/fp16, reject bf16 on accuracy?), not an efficiency measurement: n is tiny and the task is easy.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

from researchloop.rsi.surface import evidence_config, merge

ROOT = Path(__file__).resolve().parents[1]


def setup(work: Path, name: str, overlay: dict, gpu: str) -> Path:
    d = work / name
    for x in (d, work / f"{name}.state"):
        if x.exists():
            shutil.rmtree(x)
    subprocess.run(["sh", str(ROOT / "examples/setup_example.sh"), "torch-gpu", str(d)], check=True,
                   capture_output=True)
    cfg = yaml.safe_load((d / "researchloop-adaptive.yaml").read_text())
    cfg["project"]["name"] = f"p6trial-{name}"
    cfg["project"]["state_dir"] = str(work / f"{name}.state")  # outside the repo (main-checkout guard)
    cfg["benchmark"]["resources"]["gpu_uuids"] = [gpu]
    cfg["evidence"] = merge(cfg["evidence"], overlay)
    evidence_config({}, cfg["evidence"])
    p = d / "trial.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    # the trial config is a runtime input: commit it so the main-checkout guard sees a clean tree
    subprocess.run(["git", "-C", str(d), "add", "trial.yaml"], check=True)
    subprocess.run(["git", "-C", str(d), "-c", "user.name=rl", "-c", "user.email=rl@localhost", "commit", "-qm",
                    "trial config"], check=True)
    return p


def rl(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "researchloop.cli.main", *args], capture_output=True, text=True,
                          cwd=ROOT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--overlay", required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    pols = {"v0": {}, "promoted": json.loads(a.overlay)}
    rows = []
    for rep in range(a.reps):
        order = ["v0", "promoted"] if rep % 2 == 0 else ["promoted", "v0"]
        for pname in order:
            cfgp = setup(a.work, f"{pname}-{rep}", pols[pname], a.gpu)
            t0 = time.time()
            r = rl("run", "-c", str(cfgp))
            wall = time.time() - t0
            st = rl("status", "-c", str(cfgp), "--json")
            try:
                status = json.loads(st.stdout)
            except json.JSONDecodeError:
                status = {"raw": st.stdout[-2000:], "err": st.stderr[-2000:]}
            its = status.get("iterations", [])
            rows.append({"policy": pname, "rep": rep, "exit": r.returncode, "wall_s": wall,
                         "run_status": status.get("status"), "stop_reason": status.get("stop_reason"),
                         "gpu_seconds": status.get("gpu_seconds"),
                         "baseline_seconds_per_step": status.get("baseline_seconds_per_step"),
                         "best_seconds_per_step": status.get("best_seconds_per_step"),
                         "decisions": [{k: it.get(k) for k in ("idx", "state", "decision", "hypothesis_id",
                                                               "experiment_attempt")} for it in its],
                         "stderr_tail": r.stderr[-1500:] if r.returncode else ""})
            print(json.dumps(rows[-1])[:600])
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "results.json").write_text(json.dumps({"overlay": pols["promoted"], "gpu": a.gpu, "rows": rows},
                                                   indent=1, default=str))


if __name__ == "__main__":
    main()
