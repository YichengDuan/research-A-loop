"""Phase 4 study: synthetic worlds with known causal structure + evaluation of the real checks.

    uv run python scripts/phase4_study.py --seeds 10000:10500 --out docs/phase4/results          # confirmatory
    uv run python scripts/phase4_study.py --seeds 0:200 --out docs/phase4/dev                    # development
    uv run python scripts/phase4_study.py --real docs/phase4/real/results.json --out docs/phase4/real

The tests and their rules are fixed in docs/phase4/PREREGISTRATION.md; this script only evaluates them.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
from typing import Any

from researchloop.hypgraph import sim


def ci_str(t: tuple[float, float, float], fmt: str = "{:+.3f}") -> str:
    return f"{fmt.format(t[0])} [{fmt.format(t[1])}, {fmt.format(t[2])}]"


def sim_tests(A: dict, B: dict, C: dict) -> list[dict[str, Any]]:
    sa, sb, sc = sim.summarize_a(A), sim.summarize_b(B), sim.summarize_c(C)
    T: list[dict[str, Any]] = []

    def add(tid: str, rule: str, ok: bool, result: str, predicted: str) -> None:
        T.append({"test": tid, "rule": rule, "pass": bool(ok), "result": result, "predicted": predicted})

    inside = lambda r: not r["outside"]  # noqa: E731
    for tid, other, pred in (("A1", "predicted_gain", "pass"), ("A2a", "round_robin", "pass"),
                             ("A2b", "random", "pass")):
        d = sim.paired(A, "active", other, "cost_to_correct", inside)
        add(tid, f"cost to correct support: active - {other}, 95% CI < 0", d[2] < 0, ci_str(d), pred)
    add("A3", "wrong-conclusion rate of active <= 0.05 (all worlds)", sa["active"]["wrong"] <= 0.05,
        f"{sa['active']['wrong']:.3f}", "uncertain")
    d = sim.paired(A, "active", "active_no_other", "wrong", lambda r: r["outside"])
    add("A4", "unforeseen-cause worlds: wrong rate active - no catch-all, CI < 0", d[2] < 0, ci_str(d), "pass")
    d = sim.paired(B, "graph", "blind_merge", "u_final")
    add("B1", "final utility graph - blind merge, CI > 0", d[1] > 0, ci_str(d, "{:+.4f}"), "pass")
    d = sim.paired(B, "graph", "blind_merge", "degraded")
    add("B2", "degradation rate graph - blind merge, CI < 0", d[2] < 0, ci_str(d), "fail")
    d = sim.paired(B, "graph", "graph_no_interaction", "u_final")
    add("B3", "final utility graph - graph without interaction estimates, CI > 0", d[1] > 0, ci_str(d, "{:+.4f}"),
        "uncertain")
    d = sim.paired(B, "graph", "greedy_sequential", "u_final")
    add("B4", "final utility graph - greedy sequential merge, CI > 0", d[1] > 0, ci_str(d, "{:+.4f}"), "fail")
    for tid, other, pred in (("C1a", "linear", "pass"), ("C1b", "tree", "pass"), ("C2a", "random", "pass"),
                             ("C2b", "greedy", "pass"), ("C2c", "mcts", "pass"), ("C2d", "evolution", "pass")):
        d = sim.paired(C, "graph", other, "gain_pct")
        add(tid, f"final gain graph - {other} (pct points), CI > 0", d[1] > 0, ci_str(d, "{:+.2f}"), pred)
    add("C3", "repeat ratio graph < linear", sc["graph"]["repeat_ratio"] < sc["linear"]["repeat_ratio"],
        f"{sc['graph']['repeat_ratio']:.3f} vs {sc['linear']['repeat_ratio']:.3f}", "pass")
    for tid, abl, pred in (("C4a", "graph_no_mechanism", "pass"), ("C4b", "graph_no_hw_prior", "pass"),
                           ("C4c", "graph_no_info_gain", "uncertain"), ("C4d", "graph_no_interaction", "uncertain"),
                           ("C4e", "graph_no_conditions", "uncertain"), ("C4f", "graph_no_dedup", "uncertain")):
        d = sim.paired(C, "graph", abl, "gain_pct")
        add(tid, f"final gain graph - {abl}, CI > 0", d[1] > 0, ci_str(d, "{:+.2f}"), pred)
    add("C5", "false prunes: graph == 0 and ban-on-shared-failure > 0",
        sc["graph"]["false_prunes"] == 0 and sc["graph_ban"]["false_prunes"] > 0,
        f"{sc['graph']['false_prunes']:.2f} vs {sc['graph_ban']['false_prunes']:.2f}", "pass")
    add("C6", "wrong dominant-mechanism claims (p>=0.9) of graph <= 0.15 of campaigns",
        sc["graph"]["wrong_dominant"] <= 0.15, f"{sc['graph']['wrong_dominant']:.3f}", "uncertain")
    d = sim.paired(C, "graph", "mcts", lambda r: r["curve"]["25"])
    add("C7", "gain after 25% of the budget: graph - mcts, CI > 0", d[1] > 0, ci_str(d, "{:+.2f}"), "pass")
    return T


def table(summary: dict[str, dict[str, float]], keys: list[str] | None = None) -> str:
    keys = keys or list(next(iter(summary.values())).keys())
    lines = ["| strategy | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for s, v in summary.items():
        lines.append(f"| {s} | " + " | ".join("n/a" if (isinstance(v.get(k), float) and math.isnan(v[k]))
                                               else f"{v.get(k, float('nan')):.3f}" for k in keys) + " |")
    return "\n".join(lines)


def run_sim(seeds: list[int], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    A, B, C = sim.study_a(seeds), sim.study_b(seeds), sim.study_c(seeds)
    tests = sim_tests(A, B, C)
    with gzip.open(out / "per_world.json.gz", "wt") as f:
        json.dump({"seeds": [seeds[0], seeds[-1]], "A": A, "B": B, "C": C}, f)
    summ = {"A": sim.summarize_a(A), "B": sim.summarize_b(B), "C": sim.summarize_c(C)}
    (out / "summary.json").write_text(json.dumps({"seeds": [seeds[0], seeds[-1] + 1], "summary": summ,
                                                  "tests": tests}, indent=1))
    md = [f"# Phase 4 synthetic study, seeds {seeds[0]}..{seeds[-1]} ({len(seeds)} worlds per study)", "",
          "Generated by `scripts/phase4_study.py`. Rules: docs/phase4/PREREGISTRATION.md.", "",
          "## Tests", "", "| test | rule | result | pass | predicted |", "|---|---|---|---|---|"]
    md += [f"| {t['test']} | {t['rule']} | {t['result']} | {'PASS' if t['pass'] else 'FAIL'} | {t['predicted']} |"
           for t in tests]
    md += ["", "## A: discrimination (H4.2)", "", table(summ["A"]), "",
           "## B: combination (H4.3)", "", table(summ["B"]), "",
           "## C: graph-driven search (H4.1)", "",
           table(summ["C"], ["gain_pct", "curve_25", "curve_50", "curve_75", "repeat_ratio", "mechanisms_tried",
                             "false_accepts", "measurements"]), "",
           "Graph variants only:", "",
           table({k: v for k, v in summ["C"].items() if k.startswith("graph")},
                 ["false_prunes", "claimed_dominant", "wrong_dominant", "decisions", "policy_ms"])]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


# ---------------------------------------------------------------------------- real checks
def real_tests(doc: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    T: list[dict[str, Any]] = []
    md: list[str] = []

    def add(tid: str, rule: str, ok: bool | None, result: str, predicted: str = "pass") -> None:
        T.append({"test": tid, "rule": rule, "pass": ok, "result": result, "predicted": predicted})

    verified = []
    md += ["## Discrimination cases", "", "| GPU | case | pin | fuse | half | manipulation check | active measured | "
           "active leader | status | round robin | predicted gain | random | info only |", "|---|" + "---|" * 12]
    for r in doc["discrimination"]:
        o = r["observations"]
        target = {"pcie": "pin", "launch": "fuse", "compute": "half"}[r["case"]]
        others = [k for k in ("pin", "fuse", "half") if k != target]
        ok = (o.get(target) or -1e9) >= 25 and all(abs(o.get(k) or 1e9) <= 10 for k in others)
        if ok:
            verified.append(r)
        st = r["strategies"]
        act = st["active"]["conclusion"]
        md.append(f"| {r['gpu']} | {r['case']} | " + " | ".join(f"{o.get(k):+.1f}" if o.get(k) is not None else "n/a"
                                                             for k in ("pin", "fuse", "half"))
                  + f" | {'ok' if ok else 'FAILED'} | {','.join(st['active']['measured'])} | {act['leader']} "
                    f"({act['posterior'][act['leader']]:.3f}) | {act['status'].get(r['case'])} | "
                  + " | ".join(str(len(st[s]['measured'])) for s in ("round_robin", "predicted_gain", "random",
                                                                       "info_only")) + " |")
    add("M", "manipulation check: designed intervention >= 25% and the other two within +-10% (per case)",
        len(verified) == len(doc["discrimination"]), f"{len(verified)}/{len(doc['discrimination'])} cases verified",
        "uncertain")
    sup_ok = all(r["strategies"]["active"]["conclusion"]["status"].get(r["case"]) == "supported" for r in verified)
    wrong = sum(1 for r in doc["discrimination"] for h, s in r["strategies"]["active"]["conclusion"]["status"].items()
                if s == "supported" and h != r["case"])
    add("D1", "active supports the designed cause in every verified case; no wrong support in any case",
        sup_ok and wrong == 0, f"supported {sum(r['strategies']['active']['conclusion']['status'].get(r['case']) == 'supported' for r in verified)}/{len(verified)}, wrong {wrong}")
    n = [len(r["strategies"]["active"]["measured"]) for r in verified]
    add("D2", "active needs <= 2 measurements per verified case on average", bool(n) and sum(n) / len(n) <= 2,
        f"{sum(n) / len(n):.2f}" if n else "n/a")
    md += ["", "## Factorials", "", "| id | GPU | 00 | 10 | 01 | 11 (pct vs 00) | additive prediction | log delta [CI] | "
           "verdict | raw delta pct [CI] | U11-U(best single) [CI] | proposal |", "|---|" + "---|" * 11]
    f1, f2 = [], []
    for f in doc["factorials"]:
        e = f["estimate"] or {}
        p = e.get("pct_vs_00") or {}
        rc = e.get("delta_raw_ci") or [None, None]
        cc = e.get("combo_ci") or [None, None]
        md.append(f"| {f['id']} | {f['gpu']} | " + " | ".join(f"{p.get(c):+.1f}" if p.get(c) is not None else "n/a"
                                                           for c in ("00", "10", "01", "11"))
                  + f" | {e.get('additive_prediction_pct', float('nan')):+.1f} | {e.get('delta', float('nan')):+.4f} "
                    f"[{e.get('ci_low', float('nan')):+.4f}, {e.get('ci_high', float('nan')):+.4f}] | {e.get('verdict')} | "
                    f"{e.get('delta_raw_pct', float('nan')):+.2f} [{(rc[0] or float('nan')):+.2f}, "
                    f"{(rc[1] or float('nan')):+.2f}] | {e.get('combo_gain', float('nan')):+.4f} "
                    f"[{(cc[0] or float('nan')):+.4f}, {(cc[1] or float('nan')):+.4f}] | {f['proposal']['action']} |")
        (f1 if f["id"] == "F1" else f2).append(f)
    ok1 = all((f["estimate"] or {}).get("verdict") == "antagonism" and f["proposal"]["action"] == "keep_best_single"
              and f["proposal"]["best_cell"] == "10"
              and f["estimate"]["additive_prediction_pct"] - f["estimate"]["pct_vs_00"]["11"] >= 5 for f in f1)
    add("F1", "fp16 x TF32: antagonism, keep_best_single with fp16 (10), additive prediction >= 5 pts above 11",
        ok1 and bool(f1), "; ".join(f"{f['gpu']}: {(f['estimate'] or {}).get('verdict')}, {f['proposal']['action']}"
                                     f"/{f['proposal']['best_cell']}" for f in f1))
    ok2 = all((f["estimate"] or {}).get("delta_raw_ci") and f["estimate"]["delta_raw_ci"][0] <= 0 <=
              f["estimate"]["delta_raw_ci"][1] and f["estimate"]["verdict"] == "synergy"
              and f["proposal"]["action"] == "merge_and_retest" for f in f2)
    add("F2", "pin x fuse: raw-scale interaction CI contains 0, log-scale verdict synergy, merge_and_retest",
        ok2 and bool(f2), "; ".join(f"{f['gpu']}: raw CI {[round(x, 2) for x in (f['estimate'] or {}).get('delta_raw_ci') or []]}"
                                     f", {(f['estimate'] or {}).get('verdict')}, {f['proposal']['action']}" for f in f2),
        "uncertain")
    # traceability: every finding cites experiment ids
    facts = [x for r in doc["discrimination"] for x in r.get("facts", [])]
    facts += [x for f in doc["factorials"] for x in ((f.get("graph") or {}).get("facts") or [])]
    trace_ok = all(all(e["experiment_ids"] for e in x["evidence"]) and x["evidence"] for x in facts)
    add("G", "every supported/refuted claim recorded from the real runs cites experiment ids", trace_ok and bool(facts),
        f"{len(facts)} findings")
    return T, md


def run_real(path: Path, out: Path) -> None:
    doc = json.loads(path.read_text())
    T, md = real_tests(doc)
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# Phase 4 real checks", "", f"Data: `{path}`. Rules: docs/phase4/PREREGISTRATION.md §4.", "",
             "| test | rule | result | pass | predicted |", "|---|---|---|---|---|"]
    lines += [f"| {t['test']} | {t['rule']} | {t['result']} | {'PASS' if t['pass'] else 'FAIL'} | {t['predicted']} |"
              for t in T]
    (out / "summary.md").write_text("\n".join(lines + [""] + md) + "\n")
    (out / "tests.json").write_text(json.dumps(T, indent=1))
    print("\n".join(lines + [""] + md))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=None, help="start:stop")
    ap.add_argument("--real", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.real:
        run_real(a.real, a.out)
    if a.seeds:
        s0, s1 = map(int, a.seeds.split(":"))
        run_sim(list(range(s0, s1)), a.out)


if __name__ == "__main__":
    main()
