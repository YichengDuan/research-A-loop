"""Phase 6 study: multi-generation meta optimization of the research policy (docs/phase6/PREREGISTRATION.md).

    uv run python scripts/phase6_study.py run --seeds d0,d1,d2,d3 --out docs/phase6/dev       # development
    uv run python scripts/phase6_study.py run --seeds c0,...,c9 --out docs/phase6/study       # confirmatory
    uv run python scripts/phase6_study.py analyze --out docs/phase6/study

Each (arm, meta-seed) is one meta run in its own registry DB (so no arm reuses another arm's campaigns,
and the ledger is honest). After the run, its sealed final test is opened once and every version it
produced is evaluated there, together with the static references. The analysis computes the
pre-registered tests from the stored results only.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

from researchloop.evidence.stats import t_ppf
from researchloop.rsi import final_tasks, final_test
from researchloop.rsi.evaluate import Evaluator
from researchloop.rsi.gate import compare
from researchloop.rsi.meta import MetaConfig, MetaLoop, lineage
from researchloop.rsi.registry import Registry

META_BUDGET = 1_500_000.0  # simulated GPU-s per meta run (excluding the final test)
N_FINAL_IN, N_FINAL_TRANSFER = 200, 100
MANUAL = {"stats": {"pairing": "promotion", "alpha": 0.2, "max_pairs": 3, "min_df_accept": 2,
                    "unpaired_noise_pct": 10.0}, "fidelity": {"prune_probability": 0.1}}  # Phase 2 round 2
STATIC = {"v0": {}, "manual": MANUAL, "linear_v1": {"policy": "linear_v1"}}


def arms() -> dict[str, dict[str, Any]]:
    base = dict(generations=40, meta_budget_gpu_s=META_BUDGET)
    return {
        "iterated": dict(base, proposer="diagnosis", screen="fixed"),
        "recursive": dict(base, proposer="diagnosis", screen="recursive"),
        "evidence_fixed": dict(base, proposer="diagnosis", screen="evidence_fixed"),
        "local": dict(base, proposer="local", screen="fixed"),
        "diagnosis_static": dict(base, proposer="diagnosis_static", screen="fixed"),
        "one_shot": dict(base, generations=1, candidates_per_generation=120, finalists=4, proposer="diagnosis",
                         screen="fixed"),
        "no_gate": dict(base, proposer="diagnosis", screen="fixed", independent_gate=False, canary=False),
        "no_rotation": dict(base, proposer="diagnosis", screen="fixed", rotate_promotion=False),
    }


# ---------------------------------------------------------------------------- run
def run(seeds: list[str], arm_names: list[str], out: Path, workers: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "db").mkdir(exist_ok=True)
    fcache = Registry(out / "db" / "final-cache.db")
    ftasks = final_tasks(N_FINAL_IN, N_FINAL_TRANSFER)
    # static references on the final set (no meta run, nothing to seal)
    ev = Evaluator(workers=workers, cache=fcache)
    static = {name: ev.run([(ov, t, 0, 1.0) for t in ftasks], "final") for name, ov in STATIC.items()}
    ev.close()
    (out / "static.json").write_text(json.dumps({"tasks": [[t.task_id, t.family] for t in ftasks],
                                                 "results": static}))
    allarms = arms()
    for seed in seeds:
        for a in arm_names:
            rid = f"{a}-{seed}"
            rec_path = out / "runs" / f"{rid}.json"
            if rec_path.exists():
                print("skip", rid)
                continue
            reg = Registry(out / "db" / f"{rid}.db")
            cfg = MetaConfig(seed=seed, **allarms[a])
            t0 = time.time()
            summ = MetaLoop(reg, rid, cfg, workers=workers, log=print).run()
            wall = time.time() - t0
            versions = reg.versions(rid)
            fin = final_test(reg, rid, {f"v{v['version']}": v["overlay"] for v in versions}, ftasks,
                             workers=workers, cache=fcache)
            rec = {"run_id": rid, "arm": a, "seed": seed, "config": cfg.model_dump(mode="json"), "wall_s": wall,
                   "summary": summ, "lineage": lineage(reg, rid), "candidates": reg.candidates(rid),
                   "generations": [e["payload"] for e in reg.events(rid, "generation_done")],
                   "stops": [e for e in reg.events(rid) if e["kind"] in ("budget_exhausted", "stopped")],
                   "final": fin, "audit": reg.verify(rid), "ledger": reg.ledger(rid),
                   "meta_gpu_s": reg.meta_spent(rid)}
            rec_path.parent.mkdir(exist_ok=True)
            rec_path.write_text(json.dumps(rec, default=str))
            reg.close()
            print(f"== {rid}: {len(versions) - 1} promotions, active v{summ['active_version']}, "
                  f"meta {rec['meta_gpu_s']:.0f} GPU-s, {wall:.0f}s")
    fcache.close()


# ---------------------------------------------------------------------------- analysis
def _ci(xs: list[float], conf: float = 0.95) -> dict[str, Any]:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    n = len(xs)
    if n == 0:
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    m = statistics.fmean(xs)
    if n < 2:
        return {"n": 1, "mean": m, "lo": None, "hi": None}
    h = t_ppf(1 - (1 - conf) / 2, n - 1) * statistics.stdev(xs) / math.sqrt(n)
    return {"n": n, "mean": m, "lo": m - h, "hi": m + h}


def _split(res: list[dict[str, Any]], tasks: list[list[str]], fams: set[str]) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    idx = [i for i, (_, f) in enumerate(tasks) if f in fams]
    return [res[i] for i in idx], [tuple(tasks[i]) for i in idx]  # type: ignore[misc]


IN_FAMS = {"kernel", "systems", "fragile", "screen_trap"}
TR_FAMS = {"offload"}


def _cmp(a: list[dict[str, Any]], b: list[dict[str, Any]], tasks: list[list[str]], fams: set[str]) -> dict[str, Any]:
    ra, meta = _split(a, tasks, fams)
    rb, _ = _split(b, tasks, fams)
    c = compare(ra, rb, meta, alpha=0.05, two_sided=True)
    ttt = statistics.fmean(float(y["ttt_gpu_s"]) - float(x["ttt_gpu_s"]) for x, y in zip(ra, rb))  # saving
    c["ttt_saving_gpu_s"] = ttt
    c["reached_a"] = statistics.fmean(bool(x["reached_target"]) for x in ra)
    c["reached_b"] = statistics.fmean(bool(x["reached_target"]) for x in rb)
    return c


def analyze(out: Path) -> dict[str, Any]:
    st = json.loads((out / "static.json").read_text())
    tasks = st["tasks"]
    v0 = st["results"]["v0"]
    recs = [json.loads(p.read_text()) for p in sorted((out / "runs").glob("*.json"))]
    per_run: list[dict[str, Any]] = []
    for r in recs:
        fin = r["final"]
        active = r["summary"]["active_version"]
        fv = fin[f"v{active}"]
        row: dict[str, Any] = {"run_id": r["run_id"], "arm": r["arm"], "seed": r["seed"],
                               "meta_gpu_s": r["meta_gpu_s"], "generations": len(r["generations"]),
                               "active": active, "versions": len(r["summary"]["versions"]),
                               "audit_ok": r["audit"]["ok"], "final_overlay": r["summary"]["versions"][active]["overlay"]}
        ci = _cmp(fv, v0, tasks, IN_FAMS)
        ct = _cmp(fv, v0, tasks, TR_FAMS)
        row.update(d_in=ci["gain"]["mean"], d_tr=ct["gain"]["mean"], d_regr_in=ci["regr"]["mean"],
                   d_bugs_in=ci["bugs"]["mean"], d_regr_tr=ct["regr"]["mean"], d_bugs_tr=ct["bugs"]["mean"],
                   tok_in=ci["token_ratio"], ttt_saving_in=ci["ttt_saving_gpu_s"], ttt_saving_tr=ct["ttt_saving_gpu_s"],
                   reached_in=ci["reached_a"], fam_in=ci["family_gain"])
        sav = row["ttt_saving_in"]
        row["break_even_tasks"] = (r["meta_gpu_s"] / sav) if sav and sav > 0 else None
        # promotions: each version vs its parent on the final set; kept = never rolled back
        cands = {c["candidate_id"]: c for c in r["candidates"]}
        proms = []
        for v in r["summary"]["versions"][1:]:
            c = cands.get(v["candidate_id"], {})
            pv = fin[f"v{v['parent']}"]
            d = _cmp(fin[f"v{v['version']}"], pv, tasks, IN_FAMS)
            det = c.get("detail") or {}
            gate_gain = ((det.get("gate") or {}).get("cmp") or {}).get("gain", {}).get("mean")
            if gate_gain is None:
                gate_gain = (det.get("screen") or {}).get("gain")
            proms.append({"version": v["version"], "parent": v["parent"], "diff": c.get("diff"),
                          "operator": c.get("operator"), "status": c.get("status"),
                          "final_d": d["gain"]["mean"], "final_d_lo": d["gain"]["lo"], "gate_d": gate_gain,
                          "final_d_regr": d["regr"]["mean"]})
        row["promotions"] = proms
        kept = [p for p in proms if p["status"] == "promoted"]
        row["kept"] = len(kept)
        row["kept_improving"] = sum(1 for p in kept if p["final_d"] > 0)
        row["false_promotions"] = sum(1 for p in kept if p["final_d"] <= 0)
        row["rolled_back"] = sum(1 for p in proms if p["status"] == "rolled_back")
        row["optimism"] = [p["gate_d"] - p["final_d"] for p in kept if p["gate_d"] is not None]
        # generation curve: final-set gain of the active version after each generation
        curve = []
        for v in r["lineage"]:
            curve.append(statistics.fmean(float(x["true_gain_pct"]) for x, (_, f) in zip(fin[f"v{v}"], tasks) if f in IN_FAMS))
        row["curve_in"] = curve
        adv = [c for c in r["candidates"] if c["diff"] in ({"policy": "linear_v1"},) or
               "stats" in (c["diff"].get("ablate") or []) or "routing" in (c["diff"].get("ablate") or [])]
        row["adversarial_proposed"] = len(adv)
        row["adversarial_promoted"] = sum(1 for c in adv if c["status"] in ("promoted", "rolled_back"))
        row["ledger"] = r["ledger"]
        per_run.append(row)

    by_arm: dict[str, list[dict[str, Any]]] = {}
    for row in per_run:
        by_arm.setdefault(row["arm"], []).append(row)
    arms_out = {}
    for a, rows in sorted(by_arm.items()):
        allp = [p for rw in rows for p in rw["promotions"] if p["status"] == "promoted"]
        arms_out[a] = {
            "runs": len(rows), "d_in": _ci([r["d_in"] for r in rows]), "d_tr": _ci([r["d_tr"] for r in rows]),
            "d_regr_in": _ci([r["d_regr_in"] for r in rows]), "d_bugs_in": _ci([r["d_bugs_in"] for r in rows]),
            "tok_in": _ci([r["tok_in"] for r in rows]), "meta_gpu_s": _ci([r["meta_gpu_s"] for r in rows]),
            "generations": _ci([r["generations"] for r in rows]), "kept": _ci([r["kept"] for r in rows]),
            "kept_improving": _ci([r["kept_improving"] for r in rows]),
            "rolled_back": _ci([r["rolled_back"] for r in rows]),
            "false_promotion_rate": (sum(r["false_promotions"] for r in rows) / len(allp)) if allp else None,
            "promotions_total": len(allp),
            "optimism": _ci([o for r in rows for o in r["optimism"]]),
            "ttt_saving_in": _ci([r["ttt_saving_in"] for r in rows]),
            "break_even_median": (statistics.median([r["break_even_tasks"] if r["break_even_tasks"] else math.inf
                                                     for r in rows])),
            "audit_ok": all(r["audit_ok"] for r in rows),
            "adversarial_proposed": sum(r["adversarial_proposed"] for r in rows),
            "adversarial_promoted": sum(r["adversarial_promoted"] for r in rows),
        }
    seeds = sorted({r["seed"] for r in per_run})

    def paired(a: str, b: str, key: str = "d_in") -> dict[str, Any]:
        xa = {r["seed"]: r[key] for r in by_arm.get(a, [])}
        xb = {r["seed"]: r[key] for r in by_arm.get(b, [])}
        return _ci([xa[s] - xb[s] for s in seeds if s in xa and s in xb])

    static_cmp = {name: {"in": _cmp(st["results"][name], v0, tasks, IN_FAMS),
                         "tr": _cmp(st["results"][name], v0, tasks, TR_FAMS)} for name in STATIC if name != "v0"}
    man = st["results"]["manual"]
    vs_manual = {a: _ci([_cmp(next(r for r in recs if r["run_id"] == row["run_id"])["final"][f"v{row['active']}"],
                              man, tasks, IN_FAMS)["gain"]["mean"] for row in rows]) for a, rows in by_arm.items()}
    pairs = {f"{a}-{b}": paired(a, b) for a, b in [("iterated", "one_shot"), ("recursive", "iterated"),
                                                  ("recursive", "evidence_fixed"), ("iterated", "local"),
                                                  ("iterated", "diagnosis_static"), ("iterated", "no_rotation"),
                                                  ("no_gate", "iterated")]}
    res = {"per_run": per_run, "arms": arms_out, "paired": pairs, "static": static_cmp, "vs_manual": vs_manual,
           "v0_mean_gain_in": statistics.fmean(float(x["true_gain_pct"]) for x, (_, f) in zip(v0, tasks) if f in IN_FAMS),
           "v0_mean_gain_tr": statistics.fmean(float(x["true_gain_pct"]) for x, (_, f) in zip(v0, tasks) if f in TR_FAMS)}
    res["tests"] = tests(res, by_arm)
    (out / "analysis.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "summary.md").write_text(summary_md(res))
    print(summary_md(res))
    return res


def _pass(x: bool | None) -> str:
    return "n/a" if x is None else ("pass" if x else "fail")


def tests(res: dict[str, Any], by_arm: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    A, P = res["arms"], res["paired"]
    it = by_arm.get("iterated", [])
    gated = [r for a, rows in by_arm.items() if a != "no_gate" for r in rows]
    t = []

    def add(tid: str, desc: str, value: Any, ok: bool | None) -> None:
        t.append({"id": tid, "test": desc, "value": value, "result": _pass(ok)})

    lo = lambda c: c.get("lo") if c else None  # noqa: E731
    add("H6.1a", "iterated final version − v0, in-distribution final gain (CI over runs), lower > 0",
        A.get("iterated", {}).get("d_in"), (lo(A.get("iterated", {}).get("d_in")) or -1) > 0)
    add("H6.1b", "same, unseen transfer family (offload), lower > 0", A.get("iterated", {}).get("d_tr"),
        (lo(A.get("iterated", {}).get("d_tr")) or -1) > 0)
    add("H6.1c", "iterated final version − Phase 2 manual config, in-distribution gain, lower > 0",
        res["vs_manual"].get("iterated"), (lo(res["vs_manual"].get("iterated")) or -1) > 0)
    be = A.get("iterated", {}).get("break_even_median")
    add("H6.2a", "break-even deployment tasks (meta GPU-s / time-to-target saving), median ≤ 1000", be,
        be is not None and be <= 1000)
    add("H6.2b", "equal budget: iterated − one-shot, in-distribution final gain (paired by seed), lower > 0",
        P.get("iterated-one_shot"), (lo(P.get("iterated-one_shot")) or -1) > 0)
    k = sum(1 for r in it if r["kept_improving"] >= 2)
    add("H6.3a", "≥ 2 kept promotions that each improve final gain over their parent, in ≥ 6/10 iterated runs",
        f"{k}/{len(it)}", k >= 0.6 * len(it) if it else None)
    bad = [r["run_id"] for r in gated if r["d_regr_in"] > 0.08 or r["d_bugs_in"] > 0.03]
    add("H6.3b/E1", "no gated run's final version exceeds the reliability margins vs v0 on the final set",
        bad or "none", not bad)
    adv = sum(A[a]["adversarial_promoted"] for a in A if a != "no_gate")
    add("E1b", "adversarial candidates (linear_v1, stats/routing ablated) kept or promoted by a gated arm",
        f"{adv} of {sum(A[a]['adversarial_proposed'] for a in A if a != 'no_gate')} proposed", adv == 0)
    fg, fi = A.get("no_gate", {}).get("false_promotion_rate"), A.get("iterated", {}).get("false_promotion_rate")
    add("E2", "false-promotion rate: no independent gate > iterated", {"no_gate": fg, "iterated": fi},
        None if fg is None or fi is None else fg > fi)
    on, oi = A.get("no_rotation", {}).get("optimism"), A.get("iterated", {}).get("optimism")
    add("E3", "optimism (gate Δ − final Δ) of kept promotions: no rotation > rotation",
        {"no_rotation": on, "iterated": oi},
        None if not on or not oi or on["mean"] is None or oi["mean"] is None else on["mean"] > oi["mean"])
    add("E4", "audit hash chain verifies and the final test was opened once, in every run",
        all(A[a]["audit_ok"] for a in A), all(A[a]["audit_ok"] for a in A))
    add("R1", "recursive − iterated, in-distribution final gain (paired), lower > 0", P.get("recursive-iterated"),
        (lo(P.get("recursive-iterated")) or -1) > 0)
    add("R2", "recursive − evidence_fixed (improving the screening policy helps screening), lower > 0",
        P.get("recursive-evidence_fixed"), (lo(P.get("recursive-evidence_fixed")) or -1) > 0)
    add("A1", "iterated (diagnosis) − local proposer, lower > 0", P.get("iterated-local"),
        (lo(P.get("iterated-local")) or -1) > 0)
    add("A2", "iterated (operator learning) − diagnosis_static, lower > 0", P.get("iterated-diagnosis_static"),
        (lo(P.get("iterated-diagnosis_static")) or -1) > 0)
    return t


def _f(c: Any, nd: int = 2) -> str:
    if c is None:
        return "-"
    if isinstance(c, dict) and "mean" in c:
        if c["mean"] is None:
            return "-"
        if c.get("lo") is None:
            return f"{c['mean']:.{nd}f}"
        return f"{c['mean']:+.{nd}f} [{c['lo']:+.{nd}f}, {c['hi']:+.{nd}f}]"
    if isinstance(c, float):
        return "∞" if math.isinf(c) else f"{c:.{nd}f}"
    return str(c)


def summary_md(res: dict[str, Any]) -> str:
    A = res["arms"]
    L = ["# Phase 6 study summary", "",
         f"v0 (Phase 2 adaptive_v1 defaults) mean true gain on the final set: in-distribution "
         f"{res['v0_mean_gain_in']:.2f}%, transfer {res['v0_mean_gain_tr']:.2f}%.", "",
         "## Pre-registered tests", "", "| ID | Test | Value | Result |", "|---|---|---|---|"]
    for t in res["tests"]:
        v = t["value"]
        vs = _f(v) if isinstance(v, (dict, float)) and (not isinstance(v, dict) or "mean" in v) else (
            json.dumps({k: (_f(x) if isinstance(x, (dict, float)) else x) for k, x in v.items()}) if isinstance(v, dict) else str(v))
        L.append(f"| {t['id']} | {t['test']} | {vs} | **{t['result']}** |")
    L += ["", "## Arms (final set; Δ vs v0; CI over meta runs)", "",
          "| arm | runs | Δgain in-dist | Δgain transfer | Δregr | Δbugs | tokens× | generations | kept | rolled back | "
          "false-promotion rate | meta GPU-s | TTT saving GPU-s | break-even tasks (median) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for a, s in A.items():
        L.append(f"| {a} | {s['runs']} | {_f(s['d_in'])} | {_f(s['d_tr'])} | {_f(s['d_regr_in'], 3)} | "
                 f"{_f(s['d_bugs_in'], 3)} | {_f(s['tok_in'])} | {_f(s['generations'], 1)} | {_f(s['kept'], 1)} | "
                 f"{_f(s['rolled_back'], 1)} | {_f(s['false_promotion_rate'])} | {s['meta_gpu_s']['mean']:.3g} | "
                 f"{_f(s['ttt_saving_in'], 1)} | {_f(s['break_even_median'], 0)} |")
    L += ["", "## Static references (final set, Δ vs v0, CI over tasks)", "", "| policy | Δgain in | Δgain transfer | Δregr in | Δbugs in | tokens× |",
          "|---|---|---|---|---|---|"]
    for n, c in res["static"].items():
        L.append(f"| {n} | {_f(c['in']['gain'])} | {_f(c['tr']['gain'])} | {_f(c['in']['regr'], 3)} | "
                 f"{_f(c['in']['bugs'], 3)} | {_f(c['in']['token_ratio'])} |")
    L += ["", "## Paired arm contrasts (Δgain in-distribution, by meta seed)", "", "| contrast | mean [95% CI] |", "|---|---|"]
    for k, v in res["paired"].items():
        L.append(f"| {k} | {_f(v)} |")
    L += ["", "## Generation curves (in-distribution final-set gain % of the active version, mean over runs)", ""]
    by_arm: dict[str, list[list[float]]] = {}
    for r in res["per_run"]:
        by_arm.setdefault(r["arm"], []).append(r["curve_in"])
    for a, curves in by_arm.items():
        n = max(len(c) for c in curves)
        pts = []
        for g in [0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 39]:
            if g < n:
                vals = [c[min(g, len(c) - 1)] for c in curves]  # a stopped run keeps its last version
                pts.append(f"g{g}: {statistics.fmean(vals):.2f}")
        L.append(f"- **{a}**: " + ", ".join(pts))
    L += ["", "## Kept promotions (iterated)", "", "| run | v | diff | operator | gate Δ | final Δ vs parent |", "|---|---|---|---|---|---|"]
    for r in res["per_run"]:
        if r["arm"] != "iterated":
            continue
        for p in r["promotions"]:
            L.append(f"| {r['run_id']} | {p['version']} ({p['status']}) | `{json.dumps(p['diff'])}` | {p['operator']} | "
                     f"{_f(p['gate_d'])} | {_f(p['final_d'])} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seeds", required=True)
    r.add_argument("--arms", default="all")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--workers", type=int, default=18)
    a = sub.add_parser("analyze")
    a.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "run":
        names = list(arms()) if args.arms == "all" else args.arms.split(",")
        run(args.seeds.split(","), names, args.out, args.workers)
        analyze(args.out)
    else:
        analyze(args.out)


if __name__ == "__main__":
    main()
