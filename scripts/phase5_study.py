"""Phase 5 studies (pre-registered: docs/phase5/PREREGISTRATION.md).

    uv run python scripts/phase5_study.py sim --seeds 0:200 --out docs/phase5/sim-dev
    uv run python scripts/phase5_study.py sim --seeds 10000:10500 --out docs/phase5/sim
    uv run python scripts/phase5_study.py replay --out docs/phase5/replay
"""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _commit_time(path: str) -> float:
    out = subprocess.run(["git", "log", "-1", "--format=%ct", "--", path], cwd=ROOT, capture_output=True, text=True)
    return float(out.stdout.strip())


def sim(a: argparse.Namespace) -> None:
    from researchloop.memory.sim import evaluate, format_summary, run_world

    lo, hi = (int(x) for x in a.seeds.split(":"))
    with ProcessPoolExecutor(a.workers) as ex:
        worlds = list(ex.map(run_world, range(lo, hi), chunksize=4))
    ev = evaluate(worlds)
    a.out.mkdir(parents=True, exist_ok=True)
    with gzip.open(a.out / "per_world.json.gz", "wt") as f:
        json.dump(worlds, f)
    (a.out / "summary.json").write_text(json.dumps(ev, indent=2))
    md = format_summary(ev, f"seeds {a.seeds}")
    (a.out / "summary.md").write_text(md)
    print(md)


def replay(a: argparse.Namespace) -> None:
    from researchloop.memory.extract import from_phase4_real, from_state_db
    from researchloop.memory.replay import replay as run_replay
    from researchloop.memory.replay import summarize

    run_obs = []
    for db in sorted(a.state_root.glob("*/state.db")):
        run_obs += from_state_db(db)
    # the Phase 4 controlled checks precede the Phase 4 agent runs; their measurement time is bounded by
    # the commit of each GPU's results file (the merged results.json has the checkout's mtime)
    t = {"3070Ti": _commit_time("docs/phase4/real/results-3070Ti.json"),
         "A2000": _commit_time("docs/phase4/real/results-A2000.json")}
    p4 = []
    for o in from_phase4_real(ROOT / "docs/phase4/real/results.json"):
        gpu = "3070Ti" if "3070" in (o.evidence.scope.device_name or "") else "A2000"
        p4.append(o.model_copy(update={"created_at": t[gpu],
                                       "evidence": o.evidence.model_copy(update={"created_at": t[gpu]})}))
    rows = run_replay(run_obs, p4)
    s = summarize(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "rows.json").write_text(json.dumps(rows, indent=1))
    (a.out / "summary.json").write_text(json.dumps(s, indent=2))
    lines = [f"# Phase 5 real-data replay ({s['targets']} targets)", "",
             "| method | coverage | Brier | false-warning rate | warned-repeat rate | supported / refuted |",
             "|---|---|---|---|---|---|"]
    f = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    for m, v in s["per_method"].items():
        lines.append(f"| {m} | {v['coverage']} | {f(v['brier'])} | {f(v['false_warning_rate'])} | "
                     f"{f(v['warned_repeat_rate'])} | {v['n_supported']} / {v['n_refuted']} |")
    lines += ["", "| test | n | mean | 95% CI |", "|---|---|---|---|"]
    for k in ("R1_brier_structured_minus_bm25", "R2_brier_structured_minus_full_history",
              "R3_false_warning_structured_minus_full_history"):
        v = s[k]
        lines.append(f"| {k} | {v['n']} | {f(v['mean'])} | [{f(v['ci'][0])}, {f(v['ci'][1])}] |")
    lines += ["", f"R4 warned-repeat rate (structured): {f(s['R4_warned_repeat_rate_structured'])}",
              f"R5 cross-device (3070 Ti, supported tf32/fp16 targets): {json.dumps(s['R5_cross_device_3070Ti'])}"]
    md = "\n".join(lines) + "\n"
    (a.out / "summary.md").write_text(md)
    print(md)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sim")
    s.add_argument("--seeds", required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--workers", type=int, default=8)
    r = sub.add_parser("replay")
    r.add_argument("--state-root", type=Path, default=Path.home() / ".local/state/researchloop")
    r.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"sim": sim, "replay": replay}[a.cmd](a)


if __name__ == "__main__":
    main()
