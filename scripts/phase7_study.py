"""Phase 7 study driver (ResearchLoopBench, rlbench-1). Pre-registered in docs/phase7/PREREGISTRATION.md.

    # simulated cross-phase matrix (CPU; run while no GPU measurement is running)
    uv run python scripts/phase7_study.py sim --split final --out docs/phase7/sim
    # real GPU tasks, one process per device (oracle session s1 -> loop runs -> re-test session s2)
    uv run python scripts/phase7_study.py real --device rtx3070ti --work ~/rlbench7 --out docs/phase7/real
    uv run python scripts/phase7_study.py real --device a2000     --work ~/rlbench7 --out docs/phase7/real
    # every pre-registered test
    uv run python scripts/phase7_study.py analyze --sim docs/phase7/sim --real docs/phase7/real --out docs/phase7/results

Development used ``--split dev`` (fresh dev instances) and the dev real instance (pilot); see the
pre-registration for what was decided from them.
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from researchloop.bench import BENCH_VERSION
from researchloop.bench import analysis as A
from researchloop.bench import metrics as M
from researchloop.bench import real as R
from researchloop.bench import sims as S
from researchloop.bench import stats as ST
from researchloop.bench.record import CampaignRecord

ROOT = Path(__file__).resolve().parents[1]
P6_ANALYSIS = ROOT / "docs" / "phase6" / "study" / "analysis.json"

# ---------------------------------------------------------------------------------------------- design
SIM_N = {"dev": {"p2": 48, "p4c": 60, "p4a": 100, "p5": 10},
         "final": {"p2_train": 320, "p2_offload": 80, "p4c": 200, "p4a": 300, "p5": 60, "p6_in": 400,
                   "p6_offload": 200}}
SCALES = (0.5, 1.0, 2.0)
REAL_TASKS = ("kernel-gemm", "kernel-attention", "kernel-norm", "compression-lowrank", "system-offload",
              "architecture-window")
REAL_ARMS: dict[str, tuple[str, dict[str, Any] | None]] = {
    "linear_v1": ("linear_v1", None),                              # Phase 1
    "adaptive_v1": ("adaptive_v1", {}),                            # Phase 2 defaults (Phase 6 v0)
    "adaptive_p6": ("adaptive_v1", {"stats": {"alpha": 0.075}}),   # Phase 6 promoted overlay (trial overlay)
    "manual": ("adaptive_v1", S.MANUAL),                           # Phase 2 round-2 human tuning
}
REAL_REPS = 4
ORACLE_ROUNDS = 5
RETEST_ROUNDS = 3
EQUIV_MARGIN = 3.0  # points of true time reduction (%), C4 / C7
# idle gate before each oracle round: the A2000 drives the desktop (GNOME compositing uses 15-45% of it), so it is
# measured under that contention, as in Phase 4; the RTX 3070 Ti has no display and must be idle
MAX_UTIL = {"rtx3070ti": 10, "a2000": 70}


def _dump(path: Path, recs: list[CampaignRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        for r in recs:
            f.write(json.dumps(r.to_dict()) + "\n")


def _load(path: Path) -> list[CampaignRecord]:
    with gzip.open(path, "rt") as f:
        return [CampaignRecord.from_dict(json.loads(x)) for x in f if x.strip()]


# ---------------------------------------------------------------------------------------------- sim
def sim_jobs(split: str) -> dict[str, list[tuple[str, tuple[Any, ...]]]]:
    from researchloop.rsi.tasks import TRANSFER_FAMILIES, task_dict

    n = SIM_N[split]
    if split == "dev":
        p2 = S.p2_tasks("dev", n["p2"])
        p4base, p5base = 69000, 49000
    else:
        p2 = S.p2_tasks("final", n["p2_train"]) + S.p2_tasks("final", n["p2_offload"], families=TRANSFER_FAMILIES,
                                                             start=100_000)
        p4base, p5base = S.P4C_SEED0, S.P5_SEED0
    jobs: dict[str, list[tuple[str, tuple[Any, ...]]]] = {}
    jobs["sim-evidence"] = [("p2", (task_dict(t), arm, 0, sc)) for sc in SCALES for t in p2 for arm in S.P2_POLICIES]
    jobs["sim-search"] = [("p4c", (p4base + i, s, sc, split)) for sc in SCALES for i in range(n["p4c"])
                          for s in S.P4C_STRATEGIES]
    jobs["sim-diagnosis"] = [("p4a", (p4base + i, s, split)) for i in range(n["p4a"]) for s in S.P4A_STRATEGIES]
    jobs["sim-memory"] = [("p5", (p5base + i, 6, S.P5_BUDGETS, S.P5_POLICIES, split)) for i in range(n["p5"])]
    return jobs


def p6_policies() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """The 80 Phase 6 confirmatory meta runs and the distinct overlays to evaluate (plus static references)."""
    from researchloop.rsi.surface import policy_hash

    runs = json.loads(P6_ANALYSIS.read_text())["per_run"]
    ovs: dict[str, dict[str, Any]] = {"v0": {}, "manual": S.MANUAL, "linear_v1": {"policy": "linear_v1"}}
    for r in runs:
        ovs.setdefault("ov:" + policy_hash(r["final_overlay"])[:12], r["final_overlay"])
    meta = [{"run_id": r["run_id"], "arm": r["arm"], "seed": r["seed"], "meta_gpu_s": r["meta_gpu_s"],
             "policy": "ov:" + policy_hash(r["final_overlay"])[:12] if r["final_overlay"] else "v0",
             "overlay": r["final_overlay"]} for r in runs]
    return meta, ovs


def cmd_sim(a: argparse.Namespace) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, jobs in sim_jobs(a.split).items():
        p = out / f"{name}.jsonl.gz"
        if p.exists() and not a.force:
            print(f"{name}: exists, skipped")
            continue
        t = time.time()
        recs = S.run_jobs(jobs, a.workers)
        _dump(p, recs)
        print(f"{name}: {len(recs)} records in {time.time() - t:.0f}s")
    if True:
        from researchloop.rsi.tasks import task_dict

        p = out / "sim-meta.jsonl.gz"
        if p.exists() and not a.force:
            print("sim-meta: exists, skipped")
        else:
            meta, ovs = p6_policies()
            if a.split == "final":
                tasks = S.p6_tasks(SIM_N["final"]["p6_in"], SIM_N["final"]["p6_offload"])
            else:
                tasks = S.p6_tasks(40, 20, namespace=S.NAMESPACE + "-meta-dev")
            jobs = [("p6", (task_dict(t), name, ov, None)) for name, ov in ovs.items() for t in tasks]
            t = time.time()
            recs = S.run_jobs(jobs, a.workers)
            _dump(p, recs)
            (out / "sim-meta-runs.json").write_text(json.dumps({"runs": meta, "overlays": ovs}, indent=1))
            print(f"sim-meta: {len(recs)} records ({len(ovs)} policies) in {time.time() - t:.0f}s")


# ---------------------------------------------------------------------------------------------- real
def cmd_real(a: argparse.Namespace) -> None:
    py = R.python_for_tasks()
    gpu = R.resolve_gpu(a.device)
    work = Path(a.work).expanduser() / a.device
    out = Path(a.out) / a.device
    out.mkdir(parents=True, exist_ok=True)
    iid = a.instance or f"final-{a.device.replace('rtx', '')}"
    phases = a.phase.split(",") if a.phase != "all" else ["oracle", "loops", "retest"]
    tasks = a.tasks.split(",") if a.tasks else list(REAL_TASKS)
    log = open(out / "log.txt", "a")

    def say(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    say(f"device {a.device} = {gpu}; instance {iid}; phases {phases}")
    if "oracle" in phases:
        for task in tasks:
            p = out / f"oracle-s1-{task}.json"
            if p.exists():
                continue
            c, d = R.load(task)
            t = time.time()
            raw = R.oracle_collect(c, d, iid, gpu, work / "oracle" / task, python=py, rounds=a.rounds,
                                   levels=(2, 4), session="s1", log=say, max_util=MAX_UTIL[a.device])
            p.write_text(json.dumps({"task": task, "instance": iid, "gpu": gpu, "session": "s1",
                                     "contract_hash": c.content_hash(), "raw": raw}))
            say(f"oracle s1 {task}: {len(raw)} runs in {time.time() - t:.0f}s")
    if "loops" in phases:
        arms = list(REAL_ARMS)
        for task in tasks:
            c, d = R.load(task)
            for rep in range(a.reps):
                order = arms[rep % len(arms):] + arms[:rep % len(arms)]  # rotate arm order per rep
                for arm in order:
                    p = out / "runs" / f"{task}--{arm}--{rep}.json"
                    if p.exists():
                        continue
                    pol, ov = REAL_ARMS[arm]
                    t = time.time()
                    info = R.run_loop(c, d, iid, gpu, work / "runs" / task / f"{arm}-{rep}", python=py, policy=pol,
                                      overlay=ov, rep=rep, name=f"rlb7-{task}-{a.device}-{arm}-{rep}")
                    info["arm"] = arm
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(json.dumps(info, default=str))
                    say(f"run {task} {arm} rep{rep}: exit {info['exit']} in {time.time() - t:.0f}s"
                        f"{' CONFORMANCE ' + str(info['conformance']) if info['conformance'] else ''}")
    if "retest" in phases:
        for task in tasks:
            p = out / f"oracle-s2-{task}.json"
            if p.exists():
                continue
            c, d = R.load(task)
            t = time.time()
            raw = R.oracle_collect(c, d, iid, gpu, work / "oracle" / task, python=py, rounds=a.retest_rounds,
                                   levels=(4,), session="s2", log=say, max_util=MAX_UTIL[a.device])
            p.write_text(json.dumps({"task": task, "instance": iid, "gpu": gpu, "session": "s2",
                                     "contract_hash": c.content_hash(), "raw": raw}))
            say(f"oracle s2 {task}: {len(raw)} runs in {time.time() - t:.0f}s")
    say("done")


# ---------------------------------------------------------------------------------------------- analysis
def _p(v: Any) -> bool | None:
    return None if v is None else bool(v)


class Tests:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def add(self, tid: str, desc: str, value: Any, passed: bool | None, predicted: str) -> None:
        self.rows.append({"id": tid, "test": desc, "value": value, "pass": passed, "predicted": predicted})


def _fmt_cmp(res: dict[str, Any], nd: int = 2) -> str:
    if not res or not res.get("n"):
        return "n/a"
    return f"{res['mean']:+.{nd}f} [{res['lo']:+.{nd}f}, {res['hi']:+.{nd}f}] (n={res['n']})"


def load_real(real_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"oracle": {}, "retest": {}, "runs": []}
    for dev_dir in sorted(p for p in real_dir.iterdir() if p.is_dir()):
        for f in sorted(dev_dir.glob("oracle-s1-*.json")):
            d = json.loads(f.read_text())
            out["oracle"][(d["task"], d["instance"])] = d
        for f in sorted(dev_dir.glob("oracle-s2-*.json")):
            d = json.loads(f.read_text())
            out["retest"][(d["task"], d["instance"])] = d
        for f in sorted((dev_dir / "runs").glob("*.json")) if (dev_dir / "runs").exists() else []:
            out["runs"].append(json.loads(f.read_text()))
    return out


def real_records(real: dict[str, Any]) -> list[CampaignRecord]:
    recs = []
    tables: dict[tuple[str, str], dict[str, Any]] = {}
    for info in real["runs"]:
        k = (info["task"], info["instance"])
        if k not in real["oracle"]:
            continue
        c, _ = R.load(info["task"])
        raw = real["oracle"][k]["raw"]
        if k not in tables:
            tables[k] = R.oracle_table(c, raw)
        rec = R.score_run(c, info, raw, info["arm"], tables[k])
        rec.instance_id = f"{info['task']}/{info['instance']}"
        recs.append(rec)
    return recs


def kendall_tau(a: list[str], b: list[str]) -> float:
    pos = {x: i for i, x in enumerate(b)}
    n = len(a)
    conc = disc = 0
    for i, j in itertools.combinations(range(n), 2):
        s = (pos[a[i]] - pos[a[j]])
        if s > 0:
            disc += 1
        elif s < 0:
            conc += 1
    return (conc - disc) / (conc + disc) if conc + disc else 1.0


def censoring_disagreements(recs: list[CampaignRecord]) -> dict[str, Any]:
    """Pairs of policies ranked one way by the reached-only mean time-to-target and the other way by RMST."""
    pols = A.by_policy(recs)
    s = {p: M.ttt_summary(rows) for p, rows in pols.items()}
    pairs = list(itertools.combinations(sorted(pols), 2))
    dis, ex = 0, []
    usable = 0
    for x, y in pairs:
        nx, ny = s[x]["naive_mean_reached"], s[y]["naive_mean_reached"]
        rx, ry = s[x]["rmst"], s[y]["rmst"]
        if None in (nx, ny, rx, ry) or nx == ny or rx == ry:
            continue
        usable += 1
        if (nx < ny) != (rx < ry):
            dis += 1
            if len(ex) < 4:
                ex.append({"a": x, "b": y, "naive": [round(nx, 3), round(ny, 3)], "rmst": [round(rx, 3), round(ry, 3)],
                           "reached": [round(s[x]["reached"], 3), round(s[y]["reached"], 3)]})
    return {"pairs": usable, "disagree": dis, "fraction": dis / usable if usable else None, "examples": ex}


def rank(summary: dict[str, dict[str, Any]], field: str, higher: bool = True) -> list[str]:
    def v(p: str) -> float:
        x = summary[p]
        for part in field.split("."):
            x = x[part] if isinstance(x, dict) and not (part == field and "mean" in x) else x
        x = x["mean"] if isinstance(x, dict) and "mean" in x else x
        return float("nan") if x is None else float(x)
    return sorted(summary, key=lambda p: (-v(p) if higher else v(p)))


def cmd_analyze(a: argparse.Namespace) -> None:
    sim_dir, real_dir, out = Path(a.sim), Path(a.real), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    T = Tests()
    res: dict[str, Any] = {"bench_version": BENCH_VERSION}
    md: list[str] = [f"# Phase 7 results tables ({BENCH_VERSION})", "",
                     "Generated by `scripts/phase7_study.py analyze`. Intervals are 95% t-intervals over task instances "
                     "(seeds averaged within an instance first).", ""]

    # ------------------------------------------------------------------ simulated matrix
    sim: dict[str, list[CampaignRecord]] = {}
    for name in ("sim-evidence", "sim-search", "sim-diagnosis", "sim-memory", "sim-meta"):
        p = sim_dir / f"{name}.jsonl.gz"
        if p.exists():
            sim[name] = _load(p)
    if "sim-evidence" in sim:
        ev = sim["sim-evidence"]
        at1 = [r for r in ev if r.extra.get("scale") == 1.0]
        summ = A.summarize(at1, reliability=["regressions", "bugs", "false_accepts", "missed_good"])
        res["p2_summary"] = summ
        md += ["## P2 evidence policies (sim-evidence, budget 1x)", "",
               A.table(summ, [("utility", "utility"), ("AUC", "auc"), ("u@25%", "u@25%"), ("u@50%", "u@50%"),
                              ("reached", "ttt.reached"), ("RMST", "ttt.rmst"), ("naive TTT", "ttt.naive_mean_reached"),
                              ("regressions", "regressions"), ("bugs", "bugs"), ("tokens", "cost:tokens")]), ""]
        c = lambda x, y, f: A.compare(at1, x, y, f)  # noqa: E731
        fam = {
            "D2.1": ("adaptive_v1 - linear_v1, regressions", c("adaptive_v1", "linear_v1", A.rel("regressions")), "hi<0", "pass"),
            "D2.2": ("adaptive_v1 - linear_v1, metric bugs", c("adaptive_v1", "linear_v1", A.rel("bugs")), "hi<0", "pass"),
            "D2.3": ("adaptive_v1 - linear_v1, final utility", c("adaptive_v1", "linear_v1", A.utility), "hi<0", "pass"),
            "D2.4": ("manual - adaptive_v1, final utility", c("manual", "adaptive_v1", A.utility), "lo>0", "pass"),
            "D2.5": ("ablate:info_gain - adaptive_v1, utility", c("ablate:info_gain", "adaptive_v1", A.utility), "hi<0",
                     "uncertain"),
            "D2.6": ("ablate:stats - adaptive_v1, regressions", c("ablate:stats", "adaptive_v1", A.rel("regressions")), "lo>0", "pass"),
            "D2.7": ("fixed_ladder - linear_v1, utility", c("fixed_ladder", "linear_v1", A.utility), "lo>0", "uncertain"),
        }
        _family(T, fam, md, "P2 family (Holm over D2.*)")
        res["p2_pairs"] = {k: v[1] for k, v in fam.items()}
        # E2: budget dependence
        rk = {}
        for sc in SCALES:
            s2 = A.summarize([r for r in ev if r.extra.get("scale") == sc])
            rk[sc] = rank(s2, "utility")
        tau = kendall_tau(rk[0.5], rk[2.0])
        cross = []
        for x, y in itertools.combinations(sorted(S.P2_POLICIES), 2):
            lo_ = A.compare([r for r in ev if r.extra.get("scale") == 0.5], x, y, A.utility)
            hi_ = A.compare([r for r in ev if r.extra.get("scale") == 2.0], x, y, A.utility)
            if lo_["n"] and hi_["n"] and ((lo_["lo"] > 0 and hi_["hi"] < 0) or (lo_["hi"] < 0 and hi_["lo"] > 0)):
                cross.append({"a": x, "b": y, "at_0.5": round(lo_["mean"], 2), "at_2": round(hi_["mean"], 2)})
        res["budget_rankings"] = {str(k): v for k, v in rk.items()}
        T.add("E2a", "P2: utility rankings at 0.5x and 2x budget differ (Kendall tau < 1)", round(tau, 3), tau < 1,
              "pass")
        T.add("E2b", "P2: at least one pair reverses significantly between 0.5x and 2x budget", cross[:4],
              bool(cross), "uncertain")
        md += ["### Budget-to-utility (P2, separate campaigns per budget)", "",
               "| budget | ranking by final utility |", "|---|---|"] + [
            f"| {sc}x | {', '.join(rk[sc])} |" for sc in SCALES] + ["", f"Kendall tau(0.5x, 2x) = {tau:.3f}; "
                                                                        f"significant reversals: {cross}", ""]
        # E3 / E5: fixed-budget vs fixed-target vs anytime
        r_util, r_rmst, r_auc = rank(summ, "utility"), rank(summ, "ttt.rmst", higher=False), rank(summ, "auc")
        dis3 = [(x, y) for x, y in itertools.combinations(sorted(summ), 2)
                if (r_util.index(x) < r_util.index(y)) != (r_rmst.index(x) < r_rmst.index(y))]
        dis5 = [(x, y) for x, y in itertools.combinations(sorted(summ), 2)
                if (r_util.index(x) < r_util.index(y)) != (r_auc.index(x) < r_auc.index(y))]
        T.add("E3", "P2: final utility and RMST time-to-target rank at least one pair differently", dis3[:6],
              bool(dis3), "uncertain")
        T.add("E5", "P2: final utility and AUC rank at least one pair differently", dis5[:6], bool(dis5), "pass")
        res["p2_rank"] = {"utility": r_util, "rmst": r_rmst, "auc": r_auc}
        cd = censoring_disagreements(at1)
        res["censoring_p2"] = cd
    if "sim-search" in sim:
        sr = [r for r in sim["sim-search"] if r.extra.get("scale") == 1.0]
        summ = A.summarize(sr, reliability=["false_accepts", "repeat_ratio"])
        res["p4_summary"] = summ
        md += ["## P4 mechanism-aware search (sim-search, budget 1x)", "",
               A.table(summ, [("utility", "utility"), ("AUC", "auc"), ("u@25%", "u@25%"), ("reached", "ttt.reached"),
                              ("RMST", "ttt.rmst"), ("naive TTT", "ttt.naive_mean_reached"),
                              ("false accepts", "false_accepts")]), ""]
        c = lambda x, y, f: A.compare(sr, x, y, f)  # noqa: E731
        fam = {
            "D4.1": ("graph - mcts, utility", c("graph", "mcts", A.utility), "lo>0", "pass"),
            "D4.2": ("graph - linear, utility", c("graph", "linear", A.utility), "lo>0", "pass"),
            "D4.3": ("graph_no_hw_prior - graph, utility", c("graph_no_hw_prior", "graph", A.utility), "hi<0", "pass"),
            "D4.4": ("graph_no_mechanism - graph, utility", c("graph_no_mechanism", "graph", A.utility), "hi<0", "pass"),
            "D4.5": ("graph_no_interaction - graph, utility", c("graph_no_interaction", "graph", A.utility), "hi<0", "uncertain"),
        }
        if "sim-diagnosis" in sim:
            dg = sim["sim-diagnosis"]
            fam["D4.6"] = ("diagnosis: active - predicted_gain, time-to-correct (fraction of budget)",
                           A.compare(dg, "active", "predicted_gain", A.ttt_frac), "hi<0", "pass")
            sd = A.summarize(dg, reliability=["wrong", "inconclusive"])
            res["p4_diagnosis_summary"] = sd
            md += ["### P4 discrimination (sim-diagnosis)", "",
                   A.table(sd, [("correct", "utility"), ("reached", "ttt.reached"), ("RMST", "ttt.rmst"),
                                ("naive", "ttt.naive_mean_reached"), ("wrong", "wrong"), ("cost", "cost:gpu_device_s")]),
                   ""]
        _family(T, fam, md, "P4 family (Holm over D4.*)")
        res["p4_pairs"] = {k: v[1] for k, v in fam.items()}
        rk = {sc: rank(A.summarize([r for r in sim["sim-search"] if r.extra.get("scale") == sc]), "utility")
              for sc in SCALES}
        res["p4_budget_rankings"] = {str(k): v for k, v in rk.items()}
        res["censoring_p4"] = censoring_disagreements(sr)
    if "sim-memory" in sim:
        mm = sim["sim-memory"]
        summ = A.summarize(mm, reliability=["misapply", "repeat_failures"])
        res["p5_summary"] = summ
        md += ["## P5 research memory (sim-memory, budget sweep 1..5 measurements)", "",
               A.table(summ, [("utility", "utility"), ("AUC", "auc"), ("u@50%", "u@50%"), ("reached", "ttt.reached"),
                              ("RMST", "ttt.rmst"), ("misapply", "misapply"), ("repeats", "repeat_failures")]), ""]
        c = lambda x, y, f: A.compare(mm, x, y, f)  # noqa: E731
        fam = {
            "D5.1": ("structured - none, utility", c("structured", "none", A.utility), "lo>0", "pass"),
            "D5.2": ("structured - bm25, utility", c("structured", "bm25", A.utility), "lo>0", "fail"),
            "D5.3": ("structured - full_history, utility", c("structured", "full_history", A.utility), "lo>0", "fail"),
            "D5.4": ("structured - success_only, misapplications", c("structured", "success_only", A.rel("misapply")),
                     "hi<0", "pass"),
        }
        _family(T, fam, md, "P5 family (Holm over D5.*)")
        res["p5_pairs"] = {k: v[1] for k, v in fam.items()}
        res["censoring_p5"] = censoring_disagreements(mm)
    if "sim-meta" in sim:
        _p6(T, sim["sim-meta"], json.loads((sim_dir / "sim-meta-runs.json").read_text()), md, res)
    cds = [res[k] for k in ("censoring_p2", "censoring_p4", "censoring_p5") if k in res]
    if cds:
        tot = sum(d["pairs"] for d in cds)
        dis = sum(d["disagree"] for d in cds)
        T.add("E1", "censoring: reached-only mean time-to-target and RMST rank >= 1 pair of arms oppositely "
                    "(P2, P4, P5 pooled)", f"{dis}/{tot} pairs", dis > 0, "pass")
        md += ["## Censoring (E1)", "", "| task | pairs | disagree | examples |", "|---|---|---|---|"] + [
            f"| {k} | {res[k]['pairs']} | {res[k]['disagree']} | {res[k]['examples'][:2]} |"
            for k in ("censoring_p2", "censoring_p4", "censoring_p5") if k in res] + [""]

    # ------------------------------------------------------------------ real
    real = load_real(real_dir) if real_dir.exists() else {"oracle": {}, "retest": {}, "runs": []}
    _real(T, real, md, res)

    # ------------------------------------------------------------------ engineering: determinism, leakage
    _engineering(T, sim, sim_dir, real, md, res, Path(a.p6_db_dir) if a.p6_db_dir else None)

    # ------------------------------------------------------------------ write
    md += ["## Pre-registered tests", "", "| ID | test | value | predicted | result |", "|---|---|---|---|---|"]
    for r in T.rows:
        val = r["value"]
        if isinstance(val, dict) and "mean" in val:
            val = _fmt_cmp(val)
        md.append(f"| {r['id']} | {r['test']} | {val} | {r['predicted']} | "
                  f"{'–' if r['pass'] is None else ('**pass**' if r['pass'] else 'fail')} |")
    res["tests"] = T.rows
    (out / "analysis.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[-len(T.rows) - 3:]))


def _engineering(T: Tests, sim: dict[str, list[CampaignRecord]], sim_dir: Path, real: dict[str, Any], md: list[str],
                 res: dict[str, Any], p6_db_dir: Path | None) -> None:
    import shutil
    import subprocess
    import tempfile

    from researchloop.bench import leakage as L

    # A1: contracts and frozen files
    chk = subprocess.run([sys.executable, str(ROOT / "scripts" / "phase7_contracts.py"), "--check"], capture_output=True,
                         text=True)
    T.add("A1", "all 11 contracts valid; evaluator hashes and baseline trees match the files", chk.stdout.count("ok"),
          chk.returncode == 0, "pass")
    # A2: determinism (re-run the first 24 jobs of every simulated task, 1 worker, compare bit for bit)
    split = sim["sim-evidence"][0].split if sim.get("sim-evidence") else "final"
    jobs = sim_jobs(split)
    same, checked = True, 0
    for name, js in jobs.items():
        if name not in sim:
            continue
        norm = lambda r: json.loads(json.dumps(r.to_dict()))  # noqa: E731  (tuples vs lists after a round trip)
        stored = [norm(r) for r in sim[name]]
        sub = js[:24] if name != "sim-memory" else js[:2]
        rerun = [norm(r) for r in S.run_jobs(sub, workers=1)]
        same &= rerun == stored[:len(rerun)]
        checked += len(rerun)
    T.add("A2", "simulated records reproduce bit for bit from (instance, policy, seed) with 1 worker", checked,
          same and checked > 0, "pass")
    # A4: leakage
    find: list[dict[str, str]] = []
    from researchloop.bench.contract import load_contract

    for p in sorted((ROOT / "benchmarks" / "rlbench1").glob("*/contract.yaml")):
        c = load_contract(p)
        find += L.check_instances(c.instances, c.similarity_keys)
    dev_ids = {t.task_id for t in S.p2_tasks("dev", SIM_N["dev"]["p2"])} | {"dev-3070ti"}
    final_ids = {r.instance_id for v in sim.values() for r in v if r.split == "final"}
    find += L.check_tuning(dev_ids, final_ids)
    bad_ns = [i for i in final_ids if not i.startswith("rlbench1")]
    if bad_ns:
        find.append({"check": "namespace", "severity": "error", "detail": f"{len(bad_ns)} final ids outside rlbench1"})
    seeds = [int(i.split(":")[1][1:]) for i in final_ids if i.startswith("rlbench1:") and i.split(":")[1][:1] in "ACM"
             and i.split(":")[1][1:].isdigit()]
    if any(s_ < 10500 for s_ in seeds):
        find.append({"check": "seed_range", "severity": "error", "detail": "a final seed overlaps Phase 4/5 seeds"})
    mem = Path.home() / ".local" / "share" / "researchloop" / "memory" / "memory.db"
    run_ids = [r["run_id"] for r in real["runs"]]
    if mem.exists() and run_ids:
        find += L.check_memory(mem, run_ids)
    n_meta = 0
    if p6_db_dir and p6_db_dir.exists():
        from researchloop.rsi.registry import Registry

        with tempfile.TemporaryDirectory() as tmp:
            for db in sorted(p6_db_dir.glob("*.db")):
                cp = Path(tmp) / db.name
                shutil.copy(db, cp)
                reg = Registry(cp)
                for row in reg.db.execute("SELECT DISTINCT run_id FROM events").fetchall():
                    rid = row[0]
                    n_meta += 1
                    find += L.check_meta_final(reg.events(rid))
                    if not reg.verify(rid)["ok"]:
                        find.append({"check": "meta_audit_chain", "severity": "error", "detail": rid})
                reg.db.close()
    res["leakage"] = {"findings": find, "meta_runs_checked": n_meta, "memory_db_checked": mem.exists()}
    T.add("A4", "no split leakage: contract instances, dev vs final ids, fresh namespaces and seeds, memory DB, "
                "Phase 6 final sets opened once with intact audit chains", f"{len(find)} findings, {n_meta} meta runs",
          not any(f["severity"] == "error" for f in find), "pass")


def _family(T: Tests, fam: dict[str, tuple[str, dict[str, Any], str, str]], md: list[str], title: str) -> None:
    ps = {k: v[1].get("p", float("nan")) for k, v in fam.items()}
    h = ST.holm({k: (p if p == p else 1.0) for k, p in ps.items()})
    md += [f"### {title}", "", "| ID | comparison | mean [95% CI] | d_z | p | p (Holm) | n |", "|---|---|---|---|---|---|---|"]
    for k, (desc, r, rule, pred) in fam.items():
        ok_dir = (r.get("n") or 0) > 1 and ((rule == "lo>0" and r["lo"] > 0) or (rule == "hi<0" and r["hi"] < 0))
        passed = bool(ok_dir and h[k]["reject"])
        T.add(k, f"{desc} ({'lower bound > 0' if rule == 'lo>0' else 'upper bound < 0'}, Holm)", r, passed, pred)
        md.append(f"| {k} | {desc} | {_fmt_cmp(r)} | {A.fmt(r.get('dz'))} | {A.fmt(r.get('p'), 3)} | "
                  f"{h[k]['p_holm']:.3g} | {r.get('n')} |")
    md.append("")


def _p6(T: Tests, recs: list[CampaignRecord], meta: dict[str, Any], md: list[str], res: dict[str, Any]) -> None:
    by: dict[str, dict[str, CampaignRecord]] = {}
    for r in recs:
        by.setdefault(r.policy, {})[r.instance_id] = r
    v0 = by["v0"]
    tids = sorted(v0)
    fam_of = {t: v0[t].family for t in tids}

    def delta(pol: str, key: Any, offload: bool) -> float:
        xs = [key(by[pol][t]) - key(v0[t]) for t in tids if (fam_of[t] == "offload") == offload]
        return statistics.fmean(xs)

    def ttt_gpu(r: CampaignRecord) -> float:
        return M.time_to_target(r.curve, r.target, r.budget)[0]

    per_run = []
    for m in meta["runs"]:
        pol = m["policy"]
        d_in = delta(pol, A.utility, False)
        d_tr = delta(pol, A.utility, True)
        saving = -delta(pol, ttt_gpu, False)
        per_run.append({**{k: m[k] for k in ("run_id", "arm", "seed", "meta_gpu_s", "policy")}, "d_in": d_in,
                        "d_tr": d_tr, "d_regr": delta(pol, A.rel("regressions"), False),
                        "d_bugs": delta(pol, A.rel("bugs"), False), "ttt_saving_gpu_s": saving,
                        "break_even_tasks": m["meta_gpu_s"] / saving if saving > 0 else None})
    arms = sorted({r["arm"] for r in per_run})
    summ = {}
    for arm in arms:
        rows = [r for r in per_run if r["arm"] == arm]
        summ[arm] = {k: ST.t_interval([r[k] for r in rows]) for k in ("d_in", "d_tr", "d_regr", "d_bugs")}
        be = [r["break_even_tasks"] for r in rows]
        summ[arm]["break_even_median"] = statistics.median([x if x is not None else math.inf for x in be])
    static = {s: {"d_in": delta(s, A.utility, False), "d_tr": delta(s, A.utility, True),
                  "d_regr": delta(s, A.rel("regressions"), False)} for s in ("manual", "linear_v1")}
    res["p6"] = {"per_run": per_run, "arms": {a: {k: (list(v) if isinstance(v, tuple) else v) for k, v in s.items()}
                                              for a, s in summ.items()}, "static": static,
                 "v0_gain_in": statistics.fmean(v0[t].utility for t in tids if fam_of[t] != "offload"),
                 "v0_gain_tr": statistics.fmean(v0[t].utility for t in tids if fam_of[t] == "offload")}
    md += ["## P6 promoted policies on fresh meta tasks (sim-meta; unit = Phase 6 meta run, n = 10 per arm)", "",
           f"v0 gain: {res['p6']['v0_gain_in']:.2f}% in-distribution, {res['p6']['v0_gain_tr']:.2f}% offload "
           f"({sum(fam_of[t] != 'offload' for t in tids)} + {sum(fam_of[t] == 'offload' for t in tids)} fresh tasks, "
           f"namespace {tids[0].split(':')[0]}).", "",
           "| arm | Δgain in-dist | Δgain offload | Δregressions | Δbugs | median break-even tasks |",
           "|---|---|---|---|---|---|"]
    f3 = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"  # noqa: E731
    for arm in arms:
        s = summ[arm]
        md.append(f"| {arm} | {f3(s['d_in'])} | {f3(s['d_tr'])} | {f3(s['d_regr'])} | {f3(s['d_bugs'])} | "
                  f"{s['break_even_median']:.3g} |")
    for st_, v in static.items():
        md.append(f"| static: {st_} | {v['d_in']:+.2f} | {v['d_tr']:+.2f} | {v['d_regr']:+.3f} | – | – |")
    md.append("")
    it = summ.get("iterated")
    ng = summ.get("no_gate")
    if it:
        T.add("D6.1", "iterated final overlays - v0 on fresh in-distribution tasks (meta runs, lower > 0)",
              {"mean": it["d_in"][0], "lo": it["d_in"][1], "hi": it["d_in"][2], "n": 10}, it["d_in"][1] > 0, "pass")
        T.add("D6.2", "same on fresh offload (unseen family) tasks", {"mean": it["d_tr"][0], "lo": it["d_tr"][1],
                                                                       "hi": it["d_tr"][2], "n": 10},
              it["d_tr"][1] > 0, "pass")
        T.add("D6.4", "iterated median break-even <= 1000 deployment tasks", round(it["break_even_median"]),
              it["break_even_median"] <= 1000, "fail")
    gated = [a_ for a_ in arms if a_ != "no_gate"]
    if gated:
        worst = max(summ[a_]["d_regr"][0] for a_ in gated)
        T.add("D6.5", "every gated arm's final overlays stay within +0.08 regressions per campaign vs v0 (fresh tasks)",
              round(worst, 4), worst <= 0.08, "pass")
    if ng:
        T.add("D6.3", "no_gate final overlays - v0, regressions per campaign (lower > 0)",
              {"mean": ng["d_regr"][0], "lo": ng["d_regr"][1], "hi": ng["d_regr"][2], "n": 10},
              ng["d_regr"][1] > 0, "pass")


def _real(T: Tests, real: dict[str, Any], md: list[str], res: dict[str, Any]) -> None:
    tabs4, tabs2, ret = {}, {}, {}
    for k, d in real["oracle"].items():
        c, _ = R.load(k[0])
        tabs4[k] = R.oracle_table(c, d["raw"], 4)
        tabs2[k] = R.oracle_table(c, d["raw"], 2)
        if k in real["retest"]:
            ret[k] = R.retest_agreement(c, tabs4[k], R.oracle_table(c, real["retest"][k]["raw"], 4))
    res["oracle"] = {f"{k[0]}/{k[1]}": {"full": tabs4[k], "small": tabs2[k]} for k in tabs4}
    md += ["## Real tasks: oracle tables (full fidelity, 5 rounds, mean per-round time reduction vs baseline)", ""]
    for k in sorted(tabs4):
        t = tabs4[k]
        md += [f"**{k[0]} / {k[1]}**", "", "| config | utility % [95% CI] | valid | CV % | small-fidelity utility % |",
               "|---|---|---|---|---|"]
        for cfg, row in sorted(t["configs"].items(), key=lambda kv: -(kv[1].get("utility") or -1e9)):
            sm = tabs2[k]["configs"].get(cfg, {})
            md.append(f"| `{cfg}` | {row.get('utility', float('nan')):.1f} [{row.get('lo', float('nan')):.1f}, "
                      f"{row.get('hi', float('nan')):.1f}] | {row.get('valid')} | {A.fmt(row.get('cv_pct'), 1)} | "
                      f"{A.fmt(sm.get('utility'), 1)} |")
        md.append("")
    # B1 test-retest
    if ret:
        n = sum(r["n"] for r in ret.values())
        ca = sum(r["class_agreement"] * r["n"] for r in ret.values()) / n
        n_ci = sum(r["n_ci"] for r in ret.values())
        ci = sum((r["ci_agreement"] or 0) * r["n_ci"] for r in ret.values()) / n_ci if n_ci else float("nan")
        res["retest"] = {f"{k[0]}/{k[1]}": v for k, v in ret.items()}
        T.add("B1a", "test-retest: practical class (valid and >= min gain) agrees between sessions, pooled",
              f"{ca:.3f} (n={n})", ca >= 0.9, "pass")
        T.add("B1b", "test-retest: utilities agree within their combined 95% CI, pooled", f"{ci:.3f} (n={n_ci})",
              (ci >= 0.8) if n_ci else None, "uncertain")
        md += ["## Test-retest (session s2, 3 rounds, ~2 h after s1)", "", "| instance | configs | class agreement | "
               "CI agreement | max abs diff (points) |", "|---|---|---|---|---|"] + [
            f"| {k[0]}/{k[1]} | {v['n']} | {v['class_agreement']:.2f} | {A.fmt(v['ci_agreement'])} | "
            f"{max(abs(r['diff']) for r in v['rows']):.1f} |" for k, v in sorted(ret.items())] + [""]
    # B2 fidelity relation
    rhos = {}
    for k in tabs4:
        cf = [x for x in tabs4[k]["configs"] if tabs4[k]["configs"][x].get("n") and tabs2[k]["configs"].get(x, {}).get("n")]
        rho = R.spearman([tabs2[k]["configs"][x]["utility"] for x in cf], [tabs4[k]["configs"][x]["utility"] for x in cf])
        rhos[f"{k[0]}/{k[1]}"] = rho
    res["fidelity_spearman"] = rhos
    vals = [v for v in rhos.values() if v is not None]
    if vals:
        med = statistics.median(vals)
        T.add("B2a", "small vs full fidelity: median Spearman rho over instances >= 0.7", round(med, 3), med >= 0.7,
              "pass")
        low = {k: round(v, 2) for k, v in rhos.items() if v is not None and v < 0.5}
        T.add("B2b", "at least one instance has rho < 0.5 (a real screen trap)", low, bool(low), "uncertain")
        md += ["## Fidelity relation (Spearman rho, small vs full utilities over all configs)", "",
               "| instance | rho |", "|---|---|"] + [f"| {k} | {A.fmt(v)} |" for k, v in sorted(rhos.items())] + [""]
    # B3 device transfer
    agree = n = same_best = n_tasks = 0
    rows = []
    for task in REAL_TASKS:
        ka, kb = (task, "final-3070ti"), (task, "final-a2000")
        if ka not in tabs4 or kb not in tabs4:
            continue
        c, _ = R.load(task)
        mg = c.objective.min_practical_gain_pct
        ta, tb = tabs4[ka]["configs"], tabs4[kb]["configs"]
        for cfg in ta:
            if cfg == tabs4[ka]["baseline"] or not ta[cfg].get("n") or not tb.get(cfg, {}).get("n"):
                continue
            n += 1
            agree += (ta[cfg]["valid"] and ta[cfg]["utility"] >= mg) == (tb[cfg]["valid"] and tb[cfg]["utility"] >= mg)
        best = lambda t: max((x for x in t if t[x].get("n") and t[x]["valid"]), key=lambda x: t[x]["utility"])  # noqa: E731
        ba, bb = best(ta), best(tb)
        n_tasks += 1
        same_best += ba == bb
        rows.append({"task": task, "best_3070ti": ba, "best_a2000": bb,
                     "rho": R.spearman([ta[x]["utility"] for x in ta if x in tb and ta[x].get("n") and tb[x].get("n")],
                                       [tb[x]["utility"] for x in ta if x in tb and ta[x].get("n") and tb[x].get("n")])})
    if n:
        res["transfer"] = {"class_agreement": agree / n, "n": n, "same_best": same_best, "tasks": rows}
        T.add("B3a", "device transfer: practical class of each config agrees between RTX 3070 Ti and A2000",
              f"{agree / n:.3f} (n={n})", agree / n >= 0.8, "pass")
        T.add("B3b", "device transfer: same best valid config on both GPUs in >= 4 of 6 tasks",
              f"{same_best}/{n_tasks}", same_best >= 4, "uncertain")
        md += ["## Device transfer (oracle, RTX 3070 Ti -> A2000)", "", "| task | best on 3070 Ti | best on A2000 | "
               "rho |", "|---|---|---|---|"] + [f"| {r['task']} | `{r['best_3070ti']}` | `{r['best_a2000']}` | "
                                                 f"{A.fmt(r['rho'])} |" for r in rows] + [""]
    # B4 sample size
    ss = {}
    for k, t in tabs4.items():
        c, _ = R.load(k[0])
        sds = [statistics.stdev(r["per_round"]) for x, r in t["configs"].items()
               if r.get("n", 0) > 1 and x != t["baseline"]]
        if sds:
            sd = statistics.median(sds)
            ss[f"{k[0]}/{k[1]}"] = {"median_round_sd_points": sd,
                                    "rounds_for_min_gain": ST.sample_size(sd, c.objective.min_practical_gain_pct)}
    res["sample_size"] = ss
    if ss:
        md += ["## Sample size (rounds needed to detect the minimum practical gain, paired, alpha 0.05, power 0.8)", "",
               "| instance | median per-round SD (points) | rounds |", "|---|---|---|"] + [
            f"| {k} | {v['median_round_sd_points']:.2f} | {v['rounds_for_min_gain']} |" for k, v in sorted(ss.items())] + [""]
    # Pareto of configs (compression)
    for k, t in tabs4.items():
        if k[0] != "compression-lowrank":
            continue
        d = real["oracle"][k]["raw"]
        wmb: dict[str, list[float]] = {}
        err: dict[str, list[float]] = {}
        for r in d:
            if r["level"] == 4 and r["status"] == "succeeded":
                wmb.setdefault(r["config"], []).append(r["metrics"].get("weight_mb", float("nan")))
                err.setdefault(r["config"], []).append(r["metrics"].get("rel_fro_error", float("nan")))
        pts = {x: {"utility": t["configs"][x]["utility"], "weight_mb": statistics.fmean(wmb[x]),
                   "error": statistics.fmean(err[x])} for x in t["configs"] if t["configs"][x].get("n")}
        front = M.pareto_front(pts, {"utility": "max", "weight_mb": "min", "error": "min"})
        res.setdefault("pareto_compression", {})[k[1]] = {"points": pts, "front": front}
        md += [f"## Pareto front of configs, compression-lowrank / {k[1]} (speed, weight memory, error)", "",
               "| config | utility % | weight MB | rel. Frobenius error | on front |", "|---|---|---|---|---|"] + [
            f"| `{x}` | {p['utility']:.1f} | {p['weight_mb']:.0f} | {p['error']:.4f} | {'yes' if x in front else ''} |"
            for x, p in sorted(pts.items(), key=lambda kv: -kv[1]["utility"])] + [""]
    # C: loop comparison
    recs = real_records(real)
    if not recs:
        return
    res["real_records"] = [r.to_dict() for r in recs]
    summ = A.summarize(recs, reliability=["accepts", "regressions", "false_accepts", "violations", "missed_good"],
                       costs=("gpu_device_s", "wall_s", "experiments"))
    res["real_summary"] = summ
    md += ["## Real loop runs (fixed mock proposer, 12 instances x 4 proposal orders)", "",
           A.table(summ, [("utility", "utility"), ("AUC", "auc"), ("reached", "ttt.reached"), ("RMST", "ttt.rmst"),
                          ("accepts", "accepts"), ("regressions", "regressions"), ("false accepts", "false_accepts"),
                          ("violations", "violations"), ("missed good", "missed_good"), ("GPU-s", "cost:gpu_device_s"),
                          ("wall s", "cost:wall_s"), ("experiments", "cost:experiments")], order=list(REAL_ARMS)), ""]
    pols = A.by_policy(recs)
    tot = lambda arm, k: sum(r.reliability.get(k, 0) for r in pols.get(arm, []))  # noqa: E731
    viol = sum(r.reliability.get("violations", 0) for r in recs)
    T.add("C1", "no arm accepts a constraint-violating configuration (oracle)", int(viol), viol == 0, "pass")
    T.add("C2", "oracle regressions accepted: adaptive_v1 total <= linear_v1 total",
          f"{tot('adaptive_v1', 'regressions'):.0f} vs {tot('linear_v1', 'regressions'):.0f}",
          tot("adaptive_v1", "regressions") <= tot("linear_v1", "regressions"), "pass")
    c3 = A.compare(recs, "adaptive_v1", "linear_v1", A.cost("gpu_device_s"))
    T.add("C3", "GPU-s per run, adaptive_v1 - linear_v1 (lower > 0)", c3, c3["n"] > 1 and c3["lo"] > 0, "pass")
    c4 = A.compare(recs, "adaptive_v1", "linear_v1", A.utility)
    T.add("C4", f"final true utility, adaptive_v1 - linear_v1, equivalent within ±{EQUIV_MARGIN} points", c4,
          c4["n"] > 1 and c4["lo"] > -EQUIV_MARGIN and c4["hi"] < EQUIV_MARGIN, "pass")
    c5 = A.compare(recs, "linear_v1", "adaptive_v1", A.auc)
    T.add("C5", "AUC (mean true utility over the budget), linear_v1 - adaptive_v1 (lower > 0)", c5,
          c5["n"] > 1 and c5["lo"] > 0, "pass")
    c6 = A.compare(recs, "adaptive_v1", "linear_v1", A.ttt_frac)
    T.add("C6", "time-to-target (fraction of budget, censored), adaptive_v1 - linear_v1 (lower > 0)", c6,
          c6["n"] > 1 and c6["lo"] > 0, "pass")
    c7 = A.compare(recs, "adaptive_p6", "adaptive_v1", A.utility)
    T.add("C7", f"final utility, adaptive_p6 - adaptive_v1, equivalent within ±{EQUIV_MARGIN} points", c7,
          c7["n"] > 1 and c7["lo"] > -EQUIV_MARGIN and c7["hi"] < EQUIV_MARGIN, "pass")
    c8 = A.compare(recs, "adaptive_v1", "manual", A.cost("gpu_device_s"))
    T.add("C8", "GPU-s per run, adaptive_v1 - manual (lower > 0)", c8, c8["n"] > 1 and c8["lo"] > 0, "pass")
    res["real_pairs"] = {"C3 GPU-s adaptive_v1 - linear_v1": c3, "C4 utility adaptive_v1 - linear_v1": c4,
                         "C5 AUC linear_v1 - adaptive_v1": c5, "C6 TTT fraction adaptive_v1 - linear_v1": c6,
                         "C7 utility adaptive_p6 - adaptive_v1": c7, "C8 GPU-s adaptive_v1 - manual": c8}
    # E4: clustering
    a_rows = sorted(pols["adaptive_v1"], key=lambda r: (r.instance_id, r.seed))
    b_rows = sorted(pols["linear_v1"], key=lambda r: (r.instance_id, r.seed))
    naive = ST.describe([x.utility - y.utility for x, y in zip(a_rows, b_rows)
                         if (x.instance_id, x.seed) == (y.instance_id, y.seed)])
    if naive["n"] > 1 and c4["n"] > 1:
        ratio = (naive["hi"] - naive["lo"]) / (c4["hi"] - c4["lo"]) if c4["hi"] != c4["lo"] else None
        T.add("E4", "treating proposal orders as independent tasks narrows the C4 interval (width ratio < 1)",
              None if ratio is None else round(ratio, 3), None if ratio is None else ratio < 1, "pass")
    res["censoring_real"] = censoring_disagreements(recs)
    # ledger completeness (A3)
    led_ok = all(r.ledger["values"].get(k) is not None for r in recs
                 for k in ("gpu_device_s", "wall_s", "tokens", "model_calls", "experiments"))
    cpu_missing = all(r.ledger["values"].get("cpu_s") is None for r in recs)
    T.add("A3", "every real run's ledger has GPU-s, wall, tokens, calls, experiments; CPU time reported missing",
          f"{len(recs)} runs", led_ok and cpu_missing, "pass")
    conf_ok = all(not r.extra.get("conformance") for r in recs)
    T.add("A1b", "every generated real-run config conforms to its contract", f"{len(recs)} runs", conf_ok, "pass")
    md += ["### Real pairs", "", "| comparison | mean [95% CI] | d_z | p | n |", "|---|---|---|---|---|"] + [
        A.cmp_row(f"{k}", v) for k, v in res["real_pairs"].items()] + [""]
    # per-task view
    md += ["### Per task (mean over both GPUs and 4 orders)", "", "| task | arm | utility | regret vs oracle best | "
           "GPU-s | accepts | missed good |", "|---|---|---|---|---|---|---|"]
    for task in REAL_TASKS:
        for arm in REAL_ARMS:
            rr = [r for r in recs if r.task_id == task and r.policy == arm]
            if rr:
                md.append(f"| {task} | {arm} | {statistics.fmean(r.utility for r in rr):.1f} | "
                          f"{statistics.fmean(r.extra['regret'] for r in rr):.1f} | "
                          f"{statistics.fmean(r.ledger['values']['gpu_device_s'] for r in rr):.1f} | "
                          f"{statistics.fmean(r.reliability['accepts'] for r in rr):.2f} | "
                          f"{statistics.fmean(r.reliability['missed_good'] for r in rr):.2f} |")
    md.append("")
    # Pareto / composite over arms (reported only)
    front = A.pareto(summ, {"utility": "max", "cost:gpu_device_s": "min", "cost:wall_s": "min"})
    pts = {p: {"utility": summ[p]["utility"]["mean"], "gpu": summ[p]["cost:gpu_device_s"]} for p in summ}
    comp = M.composite(pts, {"utility": 1.0, "gpu": 0.25}, {"utility": "max", "gpu": "min"}, "linear_v1")
    res["real_pareto"], res["real_composite"] = front, comp
    md += [f"Pareto front over arms (utility max, GPU-s min, wall min): {front}. Pre-declared composite "
           f"(utility +1, GPU-s -0.25, relative to linear_v1, %): " + ", ".join(f"{k} {v:+.1f}" for k, v in comp.items()),
           ""]


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sim")
    s.add_argument("--split", choices=["dev", "final"], required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--workers", type=int, default=None)
    s.add_argument("--force", action="store_true")
    r = sub.add_parser("real")
    r.add_argument("--device", choices=["rtx3070ti", "a2000"], required=True)
    r.add_argument("--work", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--phase", default="all", help="all | oracle,loops,retest")
    r.add_argument("--instance", default=None, help="default: final-<device> (dev runs: dev-3070ti)")
    r.add_argument("--tasks", default=None)
    r.add_argument("--rounds", type=int, default=ORACLE_ROUNDS)
    r.add_argument("--retest-rounds", type=int, default=RETEST_ROUNDS)
    r.add_argument("--reps", type=int, default=REAL_REPS)
    z = sub.add_parser("analyze")
    z.add_argument("--sim", required=True)
    z.add_argument("--real", required=True)
    z.add_argument("--out", required=True)
    z.add_argument("--p6-db-dir", default=None, help="Phase 6 registry DBs (read from copies) for the A4 audit check")
    a = ap.parse_args()
    {"sim": cmd_sim, "real": cmd_real, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
