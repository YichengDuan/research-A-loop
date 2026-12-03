"""Replay fixed patience limits on recorded decision prefixes, without rerunning an agent."""
from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
DATA = DOCS / "phase10" / "timings.json"


def extract(home: Path) -> dict:
    """Export only elapsed times, decisions and task names from the original local run clocks."""
    groups = {}
    for phase, arm, folder in [(8, "researchloop", "rlbench8"), (9, "researchloop_v2", "rlbench9/rlbench2")]:
        db = home / folder / "rtx3070ti/state/state.db"
        records = json.loads((DOCS / f"phase{phase}/results/analysis.json").read_text())["records"]
        group = groups[str(phase)] = {}
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as con:
            for r in records:
                if r["policy"] != arm:
                    continue
                rid = r["extra"]["run_id"]
                start, end = con.execute("SELECT created_at,updated_at FROM runs WHERE run_id=?", (rid,)).fetchone()
                steps = [[d, round(t-start, 3)] for d, t in con.execute(
                    "SELECT final,created_at FROM decisions WHERE run_id=? ORDER BY id", (rid,))]
                group[r["task_id"]] = dict(seconds=round(end-start, 3), decisions=steps)
    return groups


def truncate(run: dict, patience: int) -> tuple[float, int]:
    """Seconds after the stopping decision and later acceptances lost. Ignore shutdown overhead."""
    count = 0
    for i, (decision, elapsed) in enumerate(run["decisions"]):
        if decision == "ACCEPT":
            count = 0
        elif decision == "STOP":
            break
        elif decision not in ("RETRY", "NEEDS_HUMAN"):
            count += 1
        if count >= patience:
            lost = sum(d == "ACCEPT" for d, _ in run["decisions"][i+1:])
            return run["seconds"] - elapsed, lost
    return 0.0, 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--extract", type=Path, metavar="HOME", help="print timing JSON from local Phase 8/9 databases")
    args = ap.parse_args()
    if args.extract:
        print(json.dumps(extract(args.extract.resolve()), indent=2))
        return
    for phase, group in json.loads(DATA.read_text()).items():
        runs = group.values()
        total = sum(r["seconds"] for r in runs)
        tail = sum(r["seconds"] - max(t for d, t in r["decisions"] if d == "ACCEPT") for r in runs)
        print(f"Phase {phase}, {len(group)} runs, mean {total/len(group):.1f}s, after last acceptance {tail/total:.1%}")
        for k in (1, 2, 3):
            saved, lost = map(sum, zip(*(truncate(r, k) for r in runs)))
            print(f"  k={k}  truncated {saved/total:.1%}  mean {(total-saved)/len(group):.1f}s  lost {lost}")


if __name__ == "__main__":
    main()
