"""Phase 8: pre-registered tests H1-H8 and the §6 decision rule, computed from the scored records.

Written after the freeze, in a separate file so that the frozen driver (scripts/phase8_system.py) keeps its hash.
It only implements the rules of docs/phase8/PREREGISTRATION.md §5-§7; it changes no score.

    uv run python scripts/phase8_verdict.py --out docs/phase8/results
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase8_system as P  # noqa: E402

from researchloop.bench import analysis as A  # noqa: E402
from researchloop.bench import real as R  # noqa: E402
from researchloop.bench import stats as ST  # noqa: E402

PRIMARY = {"utility": (A.utility, +1), "auc": (A.auc, +1), "gpu_s": (P.gpu_s, -1)}  # +1: higher is better


def final_valid(r: Any, tables: dict[tuple[str, str], dict[str, Any]]) -> bool:
    task, inst = r.instance_id.split("/")
    dev = "rtx3070ti" if inst.endswith("3070ti") else "a2000"
    row = tables[(task, dev)]["configs"].get(r.extra.get("best_config"))
    return bool(row and row.get("n") and row["valid"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/phase8/results")
    ap.add_argument("--devices", default="rtx3070ti,a2000")
    ap.add_argument("--exploratory-offload-race", action="store_true",
                    help="EXPLORATORY (not pre-registered): re-score with the system-offload prefetch configurations that "
                         "scripts/phase8_offload_race.py observed returning wrong outputs back-to-back on that device "
                         "(~/rlbench8/race-<device>.json) marked invalid; bench.py's warm-up runs that path unchecked")
    a = ap.parse_args()
    devices = a.devices.split(",")
    suffix = ""
    if a.exploratory_offload_race:
        suffix = "-race-corrected"
        orig = R.oracle_table

        uuid_dev = {R.resolve_gpu(d): d for d in devices}
        race = {d: json.loads((P.WORK / f"race-{d}.json").read_text())["results"] for d in devices}

        def corrupt(dev: str, k: dict[str, Any]) -> bool:
            key = f"{'pinned' if k.get('pinned') else 'pageable'}/{k.get('xfer_dtype', 'float32')}/back_to_back"
            return race[dev].get(key, {}).get("bad", 0) > 0

        def patched(c, raw, level=4):  # noqa: ANN001, ANN202
            t = orig(c, raw, level)
            if c.task_id == "system-offload" and raw:
                dev = uuid_dev.get(raw[0].get("gpu"))
                for k, row in t["configs"].items():
                    kk = json.loads(k)
                    if kk.get("prefetch") is True and row.get("n") and dev and corrupt(dev, kk):
                        row["valid"] = False  # observed to return wrong outputs back-to-back on this device
            return t

        R.oracle_table = patched
    devices = a.devices.split(",")
    recs = P.score_all(devices)
    tables = {}
    for dev in devices:
        for task in P.TASKS:
            try:
                c, _ = R.load(task)
                tables[(task, dev)] = R.oracle_table(c, P.oracle(task, dev)["raw"])
            except FileNotFoundError:
                pass
    by = {x: [r for r in recs if r.policy == x] for x in P.AGENT_ARMS}
    rl = by["researchloop"]
    cmp: dict[str, dict[str, Any]] = {}
    pv: dict[str, float] = {}
    for ref in P.PRIMARY_REFS:
        for m, (fn, _) in PRIMARY.items():
            res = ST.paired(rl, by[ref], fn)
            cmp[f"{ref}:{m}"] = res
            if res.get("n") and res.get("p") == res.get("p") and res.get("p") is not None:
                pv[f"{ref}:{m}"] = res["p"]
        for m, fn in (("tokens", P.tokens), ("wall_s", P.wall), ("ttt_frac", A.ttt_frac)):
            cmp[f"{ref}:{m}"] = ST.paired(rl, by[ref], fn)
    holm = ST.holm(pv) if pv else {}

    def sig(ref: str, m: str) -> int:
        """+1 ResearchLoop significantly better, -1 significantly worse, 0 not shown (Holm, primary family)."""
        h = holm.get(f"{ref}:{m}")
        res = cmp.get(f"{ref}:{m}", {})
        if not h or not h["reject"] or res.get("mean") is None:
            return 0
        return 1 if res["mean"] * PRIMARY[m][1] > 0 else -1

    verdict = {}
    for ref in P.PRIMARY_REFS:
        u = cmp[f"{ref}:utility"]
        noninf = ST.noninferior(u.get("lo"), P.EQUIV)
        s = {m: sig(ref, m) for m in PRIMARY}
        if noninf and any(v > 0 for v in s.values()) and not any(v < 0 for v in s.values()):
            v = "ResearchLoop outperforms"
        elif any(v < 0 for v in s.values()) and not any(v > 0 for v in s.values()):
            v = f"{ref} outperforms ResearchLoop"
        else:
            v = "no difference shown"
        verdict[ref] = {"verdict": v, "utility_noninferior": noninf, "significance": s}
    headline = all(verdict[r]["verdict"] == "ResearchLoop outperforms" for r in P.PRIMARY_REFS)

    def within(res: dict[str, Any], margin: float) -> bool | None:
        if not res.get("n") or res.get("lo") is None or res["lo"] != res["lo"]:
            return None
        return -margin < res["lo"] and res["hi"] < margin

    fa = {x: sum(r.reliability.get("false_accepts", 0.0) for r in by[x]) for x in P.AGENT_ARMS}
    valid = {x: (sum(final_valid(r, tables) for r in by[x]), len(by[x])) for x in P.AGENT_ARMS if by[x]}
    off = {}
    for x in P.AGENT_ARMS:
        rows = [r for r in by[x] if r.task_id == "system-offload"]
        if rows:
            ok = sum(1 for r in rows if (lambda k: k.get("pinned") is True and k.get("prefetch") is True)(
                json.loads(r.extra.get("best_config") or "{}")))
            off[x] = (ok, len(rows))
    H = [
        ("H1", "utility within ±3 vs orca and vs autoresearch (95% CI inside ±3)",
         f"orca {P.A.fmt(cmp['orca:utility'])}; autoresearch {P.A.fmt(cmp['autoresearch:utility'])}",
         (lambda x, y: None if x is None or y is None else (x and y))(within(cmp["orca:utility"], P.EQUIV),
                                                                        within(cmp["autoresearch:utility"], P.EQUIV)),
         "pass"),
        ("H2", "GPU-s: researchloop > orca and > autoresearch (Holm)",
         f"orca {P.A.fmt(cmp['orca:gpu_s'])}; autoresearch {P.A.fmt(cmp['autoresearch:gpu_s'])}",
         sig("orca", "gpu_s") < 0 and sig("autoresearch", "gpu_s") < 0, "pass"),
        ("H3", "AUC: researchloop < autoresearch (Holm)", P.A.fmt(cmp["autoresearch:auc"]),
         sig("autoresearch", "auc") < 0, "uncertain"),
        ("H4", "false accepts in total: autoresearch >= researchloop",
         f"autoresearch {fa['autoresearch']:.0f}, researchloop {fa['researchloop']:.0f}, orca {fa['orca']:.0f}",
         fa["autoresearch"] >= fa["researchloop"], "uncertain"),
        ("H5", "every final answer satisfies the hard constraints, every arm",
         "; ".join(f"{x} {v[0]}/{v[1]}" for x, v in valid.items()), all(v[0] == v[1] for v in valid.values()), "pass"),
        ("H6", "tokens: researchloop > each reference (paired mean > 0)",
         f"orca {P.A.fmt(cmp['orca:tokens'], 0)}; autoresearch {P.A.fmt(cmp['autoresearch:tokens'], 0)}",
         (cmp["orca:tokens"].get("mean") or 0) > 0 and (cmp["autoresearch:tokens"].get("mean") or 0) > 0, "pass"),
        ("H7", "system-offload: every arm ends with pinned and prefetch on both GPUs",
         "; ".join(f"{x} {v[0]}/{v[1]}" for x, v in off.items()), all(v[0] == v[1] for v in off.values()) if off else None,
         "uncertain"),
        ("H8", "headline: ResearchLoop outperforms both references (§6)",
         "; ".join(f"{r}: {verdict[r]['verdict']}" for r in P.PRIMARY_REFS), headline, "fail"),
    ]
    md = ["# Phase 8 pre-registered tests (scripts/phase8_verdict.py)" + (
        " — EXPLORATORY re-score: system-offload prefetch configurations observed to corrupt outputs marked invalid" if suffix else ""), "",
          f"Scored runs: " + ", ".join(f"{x} {len(by[x])}" for x in P.AGENT_ARMS if by[x]) + ".", "",
          "| ID | test | value | predicted | result |", "|---|---|---|---|---|"]
    for hid, desc, val, ok, pred in H:
        res = "n/a" if ok is None else ("pass" if ok else "fail")
        md.append(f"| {hid} | {desc} | {val} | {pred} | {res} |")
    md += ["", "Primary family (researchloop − reference; Holm over 6 tests):", "",
           "| comparison | mean [95% CI] (n) | p | Holm p | significant |", "|---|---|---|---|---|"]
    for k in [f"{r}:{m}" for r in P.PRIMARY_REFS for m in PRIMARY]:
        res, h = cmp[k], holm.get(k, {})
        md.append(f"| {k} | {P.A.fmt(res)} (n={res.get('n')}) | {P.A.fmt(res.get('p'), 4)} | "
                  f"{P.A.fmt(h.get('p_holm'), 4)} | {h.get('reject')} |")
    md += ["", "Secondary (no multiplicity control):", ""]
    for k in [f"{r}:{m}" for r in P.PRIMARY_REFS for m in ("ttt_frac", "wall_s", "tokens")]:
        md.append(f"- {k}: {P.A.fmt(cmp[k], 3 if 'ttt' in k else 0)} (n={cmp[k].get('n')}, p={P.A.fmt(cmp[k].get('p'), 4)})")
    md += ["", "Decision rule (§6):", ""] + [f"- vs {r}: **{verdict[r]['verdict']}** (utility non-inferior: "
                                             f"{verdict[r]['utility_noninferior']}; significance {verdict[r]['significance']})"
                                             for r in P.PRIMARY_REFS]
    md += ["", f"Headline, 'ResearchLoop outperforms both references': **{'yes' if headline else 'no'}**"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"tests{suffix}.md").write_text("\n".join(md) + "\n")
    (out / f"tests{suffix}.json").write_text(json.dumps({"tests": [dict(zip(("id", "test", "value", "ok", "predicted"), h))
                                                          for h in H], "comparisons": cmp, "holm": holm,
                                                "verdict": verdict, "headline": headline}, default=str, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
