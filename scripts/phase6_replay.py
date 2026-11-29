"""Phase 6 M6.1/M6.5: offline replay of promoted policies on the real recorded evidence decisions.

    uv run python scripts/phase6_replay.py --policies docs/phase6/study/analysis.json --out docs/phase6/replay

Each real adaptive run (Phase 2 round 3 attention runs, Phase 4 GEMM runs) stored every evidence decision
state. A policy overlay is merged into *that run's own* evidence block (its protected fields: fidelity levels,
reviewer pool, ... stay), and the policy re-decides at each recorded state.

What this can show: determinism (the recorded policy replays to 100% agreement), how often a promoted policy
would have chosen differently on real states, and which way (more/less evidence). What it cannot show: what
would have happened after a different choice. Logged states have no counterfactual observations, so this is
**not** evidence of a causal gain (roadmap 6.3 step 3).
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from researchloop.cli.main import _run_config
from researchloop.evidence.replay import replay
from researchloop.rsi.surface import merge
from researchloop.storage.sqlite import Store

DBS = ["attn-heldout", "torch-gpu", "torch-gpu-p4real"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", type=Path, required=True, help="analysis.json of the study (final overlays)")
    ap.add_argument("--arm", default="iterated")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--state", type=Path, default=Path.home() / ".local/state/researchloop")
    a = ap.parse_args()
    ana = json.loads(a.policies.read_text())
    overlays = {}
    for r in ana["per_run"]:
        if r["arm"] == a.arm and r["final_overlay"]:
            overlays[r["run_id"]] = r["final_overlay"]
    distinct = {json.dumps(v, sort_keys=True): k for k, v in overlays.items()}
    pols = {"recorded": None, **{f"{k}": json.loads(o) for o, k in distinct.items()}}
    rows, summary = [], {}
    with tempfile.TemporaryDirectory(prefix="rsi-replay-") as tmp:
        for name in DBS:
            src = a.state / name / "state.db"
            if not src.exists():
                continue
            dst = Path(tmp) / f"{name}.db"
            shutil.copy(src, dst)  # never open a real run DB for writing
            for suffix in ("-wal", "-shm"):
                if Path(str(src) + suffix).exists():
                    shutil.copy(str(src) + suffix, str(dst) + suffix)
            store = Store(dst)
            runs = [r["run_id"] for r in store.all("SELECT DISTINCT run_id FROM decision_traces WHERE point='evidence'")]
            for rid in runs:
                base = _run_config(store, rid).evidence
                for pname, ov in pols.items():
                    ecfg = base if ov is None else type(base).model_validate(merge(base.model_dump(mode="json"), ov))
                    rep = replay(store, rid, ecfg)
                    changes = Counter((x["recorded"], x["replayed"]) for x in rep["rows"] if not x["agree"])
                    rows.append({"db": name, "run_id": rid, "policy": pname, "decisions": rep["decisions"],
                                 "agreement": rep["agreement"],
                                 "changes": {f"{k[0]} -> {k[1]}": v for k, v in changes.most_common()}})
    for pname in pols:
        rs = [r for r in rows if r["policy"] == pname]
        n = sum(r["decisions"] for r in rs)
        agree = sum(r["agreement"] * r["decisions"] for r in rs if r["agreement"] is not None)
        ch: Counter[str] = Counter()
        for r in rs:
            ch.update(r["changes"])
        summary[pname] = {"overlay": pols[pname], "runs": len(rs), "decisions": n,
                          "agreement": agree / n if n else None, "changes": dict(ch.most_common(8))}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "replay.json").write_text(json.dumps({"rows": rows, "summary": summary}, indent=1))
    md = ["# Phase 6 offline replay on real decision states", "",
          "Not causal evidence: a replay re-decides at recorded states; it has no observations for actions that were "
          "not taken.", "", "| policy | overlay | runs | decisions | agreement with recorded | most common changes |",
          "|---|---|---|---|---|---|"]
    for p, s in summary.items():
        md.append(f"| {p} | `{json.dumps(s['overlay'])}` | {s['runs']} | {s['decisions']} | "
                  f"{(s['agreement'] or 0):.0%} | {'; '.join(f'{k} ×{v}' for k, v in s['changes'].items()) or '-'} |")
    (a.out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
