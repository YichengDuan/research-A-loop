"""Real GPU benchmark tasks: oracle tables, independent re-tests, and loop runs scored against the oracle.

A real task (``benchmarks/rlbench1/<task>/``) is a small repository: a modifiable ``kernel.py`` whose behaviour is
set by knobs in ``rl_candidate.json``, a protected evaluator ``bench/bench.py``, and ``contract.yaml``.

- **Oracle table.** Every configuration in the knob space is measured with the frozen evaluator through the
  runtime's own scheduler (whole-GPU lock, NVML telemetry), in ``rounds``. Each round runs every
  (configuration, fidelity) once in a seeded random order, so the baseline and every candidate are measured
  close together in time and drift cancels in the per-round ratio. The table gives each configuration's true
  utility (mean per-round time reduction vs the baseline, %), a confidence interval, and whether every round met
  the hard constraints. A second, independent session of the same protocol is the re-test.
- **Loop runs.** A fresh git repository and project config are generated *from the contract* (so they conform
  by construction; ``contract.check_project`` verifies it), with the fixed mock proposer whose candidate order is
  a seeded permutation of the contract's proposals. The runtime then runs unmodified.
- **Scoring.** A run's decisions are replayed against the oracle: the effective configuration of every
  candidate commit is read from git, and its utility, the accepts that the oracle says were regressions or below
  the practical minimum, constraint violations and missed winners are counted. The curve is (GPU-s spent by the
  end of an accepted iteration, true utility of the new best). The run's own measurements are never used as the
  score.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import random
import shutil
import sqlite3
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from researchloop.bench.contract import BASELINE_FILES, TaskContract, load_contract, tree_hash
from researchloop.bench.ledger import from_run_db
from researchloop.bench.record import CampaignRecord

ROOT = Path(__file__).resolve().parents[3]
TASKS_DIR = ROOT / "benchmarks" / "rlbench1"
ORACLE_VERSION = "rlbench1-oracle-1"
DEVICE_NAMES = {"rtx3070ti": "3070 Ti", "a2000": "A2000"}


# ----------------------------------------------------------------------------------------------- tasks
def task_dirs() -> list[Path]:
    return sorted(p.parent for p in TASKS_DIR.glob("*/contract.yaml"))


def load(task: str | Path) -> tuple[TaskContract, Path]:
    d = Path(task)
    if not d.exists():
        d = TASKS_DIR / str(task)
    return load_contract(d / "contract.yaml"), d


def knob_defaults(c: TaskContract) -> dict[str, Any]:
    return {k: v[0] for k, v in c.knobs.items()}


def all_configs(c: TaskContract) -> list[dict[str, Any]]:
    names = list(c.knobs)
    return [dict(zip(names, vals)) for vals in itertools.product(*[c.knobs[n] for n in names])]


def key(cfg: dict[str, Any]) -> str:
    return json.dumps({k: cfg[k] for k in sorted(cfg) if not k.startswith("_")}, sort_keys=True)


def normalize(c: TaskContract, cfg: dict[str, Any]) -> dict[str, Any]:
    """An effective configuration: defaults overridden by the knob values present (other keys dropped)."""
    out = knob_defaults(c)
    out.update({k: v for k, v in cfg.items() if k in c.knobs})
    return out


def instance(c: TaskContract, instance_id: str) -> Any:
    for i in c.instances:
        if i.instance_id == instance_id:
            return i
    raise KeyError(f"{c.task_id}: no instance {instance_id!r}")


def params_for(c: TaskContract, inst: Any, level: int = 4) -> dict[str, Any]:
    p = dict(c.params)
    p.update(inst.attrs.get("params", {}))
    p.update(seed=inst.attrs.get("seed", c.measurement.seed), warmup=c.measurement.warmup,
             repeats=c.measurement.repeats)
    if level < 4:
        lv = next(f for f in c.fidelity if f.level == level)
        p.update(lv.params)
        p.update(inst.attrs.get("small_params", {}))
    return p


def resolve_gpu(device: str) -> str:
    """GPU UUID for a device role, found by NVML name (probed, not hard-coded)."""
    from researchloop.scheduler import nvml

    want = DEVICE_NAMES.get(device, device)
    for d in nvml.devices() if nvml.init() else []:
        if want in d.get("name", ""):
            return d["uuid"]
    raise RuntimeError(f"no GPU matching {want!r}")


def setup_repo(task_dir: Path, dest: Path) -> str:
    """Copy a task into a fresh git repository; returns the baseline tree hash (kernel + evaluator, which must
    equal the contract's baseline), computed before the contract file is added."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for name in BASELINE_FILES:
        p = task_dir / name
        if p.is_dir():
            shutil.copytree(p, dest / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            shutil.copy(p, dest / name)
    th = tree_hash(dest)
    shutil.copy(task_dir / "contract.yaml", dest / "contract.yaml")
    git = ["git", "-C", str(dest), "-c", "user.name=rlbench", "-c", "user.email=rlbench@localhost"]
    subprocess.run(["git", "init", "-q", "-b", "main", str(dest)], check=True)
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-qm", "rlbench baseline"], check=True)
    return th


# ----------------------------------------------------------------------------------------------- configs
def project_config(c: TaskContract, repo: Path, work: Path, inst: Any, gpu: str | None, *, name: str, python: str,
                   policy: str = "linear_v1", overlay: dict[str, Any] | None = None,
                   proposals: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """A ResearchLoop project config generated from the contract (mock proposer, pinned GPU)."""
    from researchloop.rsi.surface import merge

    props = proposals if proposals is not None else c.proposals
    tun: dict[str, Any] = {}
    for k, vals in c.knobs.items():  # knob values are all bool, all int, or all str (contract rule)
        if all(isinstance(v, bool) for v in vals):
            tun[k] = {"type": "bool"}
        elif all(isinstance(v, int) and not isinstance(v, bool) for v in vals):
            tun[k] = {"type": "int", "choices": list(vals)}
        else:
            tun[k] = {"type": "str", "choices": [str(v) for v in vals]}
    p_full = params_for(c, inst, 4)
    cfg: dict[str, Any] = {
        "version": 1,
        "project": {"name": name, "repo": str(repo), "state_dir": str(work / "state"),
                    "worktree_root": str(work / "worktrees")},
        "research": {"goal": c.title},
        "vars": {"python": python},
        "harnesses": {"mock": {"type": "mock", "options": {"candidates": props}}},
        "roles": {"coordinator": {"harness": "mock"}, "engineer": {"harness": "mock"}},
        "budget": {"max_iterations": c.budget.iterations or len(props), "max_gpu_seconds": c.budget.gpu_s,
                   "max_agent_calls": 10 * (c.budget.iterations or len(props)) + 10,
                   "max_consecutive_failures": len(props) + 1, "no_progress_iterations": None},
        "scheduler": {"busy_vram_threshold_mb": 2048, **({"allowed_gpu_uuids": [gpu]} if gpu else {})},
        "benchmark": {"command": ["{python}", "{repo}/bench/bench.py"], "working_directory": "{worktree}",
                      "timeout_s": 600, "resources": {"gpus": c.devices.gpus,
                                                      **({"gpu_uuids": [gpu]} if gpu and c.devices.gpus else {}),
                                                      "min_free_vram_mb": c.devices.min_free_vram_mb,
                                                      "ram_mb": 2000},
                      "params": p_full, "tunable_params": tun, "expected_metrics": list(c.expected_metrics)},
        "validation": {"commands": [{"name": "import", "command": ["{python}", "-c", "import kernel"],
                                     "timeout_s": 120}]},
        "metrics": {"objective": {"name": c.objective.metric, "direction": c.objective.direction,
                                  "min_improvement_pct": c.objective.min_practical_gain_pct, "noise_sigma": 3.0},
                    "constraints": [{"metric": k.metric, "op": k.op, "value": k.value} for k in c.constraints],
                    **({"max_peak_vram_mb": 7500} if c.devices.gpus else {})},
        "security": {"protected_paths": list(c.baseline.protected)},
    }
    if policy != "linear_v1":
        levels = [{"level": f.level, "name": f.name, "params": {**f.params, **inst.attrs.get("small_params", {})}}
                  for f in c.fidelity if f.level < 4]
        ev = merge({"policy": "adaptive_v1", "fidelity": {"levels": levels}}, overlay or {})
        cfg["evidence"] = ev
    return cfg


def proposal_order(c: TaskContract, rep: int) -> list[dict[str, Any]]:
    props = list(c.proposals)
    random.Random(f"{c.task_id}:proposals:{rep}").shuffle(props)
    return props


# ----------------------------------------------------------------------------------------------- oracle
def _oracle_project(c: TaskContract, task_dir: Path, work: Path, inst: Any, gpu: str | None, python: str) -> Any:
    from researchloop.config import Config

    repo = work / "repo"
    if not (repo / ".git").exists():
        th = setup_repo(task_dir, repo)
        if th != c.baseline.ref:
            raise RuntimeError(f"{c.task_id}: tree {th} != contract baseline {c.baseline.ref}")
    d = project_config(c, repo, work, inst, gpu, name=f"rlb-oracle-{c.task_id}", python=python)
    cfg = Config.model_validate(d)
    cfg.base_dir = str(work)
    return cfg


def oracle_collect(c: TaskContract, task_dir: Path, instance_id: str, gpu: str | None, work: Path, *, python: str,
                   rounds: int, levels: tuple[int, ...] = (2, 4), session: str = "s1",
                   log: Any = print, max_util: int = 10) -> list[dict[str, Any]]:
    """Measure every configuration at every fidelity in ``rounds`` randomized rounds (resumable: ids are
    idempotent). Returns the raw measurements."""
    from researchloop.experiments.schema import ExperimentSpec, ExperimentStatus, ResourceRequest
    from researchloop.hwmodel.collect import wait_idle
    from researchloop.scheduler.queue import Scheduler
    from researchloop.storage.sqlite import Store

    inst = instance(c, instance_id)
    work.mkdir(parents=True, exist_ok=True)
    cfg = _oracle_project(c, task_dir, work, inst, gpu, python)
    store = Store(cfg.state_dir / "state.db")
    ex = Scheduler(store, cfg)
    cfgs = all_configs(c)
    dirs: dict[str, Path] = {}
    for x in cfgs:
        h = hashlib.sha256(key(x).encode()).hexdigest()[:10]
        d = cfg.worktree_root / f"cfg-{h}"
        if not d.exists():
            d.mkdir(parents=True)
            shutil.copy(task_dir / "kernel.py", d / "kernel.py")
            (d / "rl_candidate.json").write_text(json.dumps(x, sort_keys=True))
        dirs[key(x)] = d
    out: list[dict[str, Any]] = []
    try:
        for r in range(rounds):
            jobs = [(x, lv) for x in cfgs for lv in levels]
            random.Random(f"{ORACLE_VERSION}:{c.task_id}:{instance_id}:{session}:{r}").shuffle(jobs)
            gate = None
            for x, lv in jobs:
                h = hashlib.sha256(key(x).encode()).hexdigest()[:10]
                eid = f"or-{c.task_id}-{instance_id}-{session}-L{lv}-{h}-r{r}"
                res = ex.result(eid)
                if res is None:
                    if gate is None:
                        gate = wait_idle([gpu], max_util=max_util, log=log) if gpu else {"waited_s": 0.0}
                    spec = ExperimentSpec(
                        experiment_id=eid, run_id=f"oracle-{c.task_id}-{instance_id}-{session}",
                        command=[python, str(cfg.repo_path / "bench" / "bench.py")],
                        working_directory=str(dirs[key(x)]), environment={"CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
                        resources=ResourceRequest(gpus=c.devices.gpus, gpu_uuids=[gpu] if gpu and c.devices.gpus else None,
                                                  min_free_vram_mb=c.devices.min_free_vram_mb, ram_mb=256),
                        timeout_s=600, benchmark_params=params_for(c, inst, lv),
                        expected_metrics=list(c.expected_metrics), artifact_dir=str(cfg.state_dir / "artifacts" / eid))
                    ex.submit(spec)
                    res = ex.wait(eid)
                mf = cfg.state_dir / "artifacts" / eid / "metrics.json"
                m = json.loads(mf.read_text()) if res.status == ExperimentStatus.SUCCEEDED and mf.exists() else {}
                tel = (res.gpu_telemetry.get("per_gpu") or {}).get(gpu, {}) if gpu else {}
                out.append({"task": c.task_id, "instance": instance_id, "session": session, "round": r, "level": lv,
                            "config": key(x), "status": res.status.value, "elapsed_s": res.elapsed_time,
                            "metrics": m, "peak_vram_mb": res.peak_vram_mb, "peak_ram_mb": res.peak_ram_mb,
                            "telemetry": tel, "gpu": gpu, "start_time": res.start_time,
                            "failure_reason": res.failure_reason, "idle_gate": gate if gate else None})
                gate = gate if gate is None else {"waited_s": gate.get("waited_s")}
            log(f"{c.task_id}/{instance_id}/{session}: round {r + 1}/{rounds} done")
    finally:
        store.close()
    return out


def _constraint_ok(c: TaskContract, m: dict[str, Any]) -> bool:
    import operator

    ops = {"==": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le, ">": operator.gt,
           ">=": operator.ge}
    for k in c.constraints:
        if k.metric not in m or not ops[k.op](m[k.metric], k.value):
            return False
    return True


def oracle_table(c: TaskContract, raw: list[dict[str, Any]], level: int = 4) -> dict[str, Any]:
    """Per configuration: per-round paired time reduction vs the baseline (%), CI, constraint status."""
    from researchloop.bench.stats import t_interval

    base = key(knob_defaults(c))
    by: dict[str, dict[int, dict[str, Any]]] = {}
    for r in raw:
        if r["level"] != level:
            continue
        by.setdefault(r["config"], {})[r["round"]] = r
    rounds = sorted(by.get(base, {}))
    table: dict[str, Any] = {"task": c.task_id, "level": level, "baseline": base, "configs": {},
                             "rounds": len(rounds), "oracle_version": ORACLE_VERSION}
    for cfgk, rs in by.items():
        eff, ok_all, vals, errs, n_fail = [], True, [], [], 0
        for rd in rounds:
            x, b = rs.get(rd), by[base].get(rd)
            if x is None or b is None or x["status"] != "succeeded" or b["status"] != "succeeded":
                n_fail += int(x is not None and x["status"] != "succeeded")
                continue
            tx, tb = x["metrics"][c.objective.metric], b["metrics"][c.objective.metric]
            sign = 1.0 if c.objective.direction == "minimize" else -1.0
            eff.append(sign * (1 - tx / tb) * 100.0)
            vals.append(tx)
            ok_all &= _constraint_ok(c, x["metrics"])
            errs.append({k.metric: x["metrics"].get(k.metric) for k in c.constraints})
        if not eff:
            table["configs"][cfgk] = {"n": 0, "valid": False, "failures": n_fail}
            continue
        m, lo, hi = t_interval(eff) if len(eff) > 1 else (eff[0], float("nan"), float("nan"))
        table["configs"][cfgk] = {"n": len(eff), "utility": m, "lo": lo, "hi": hi, "valid": ok_all,
                                  "median_value": statistics.median(vals),
                                  "cv_pct": (statistics.stdev(vals) / statistics.fmean(vals) * 100) if len(vals) > 1 else None,
                                  "per_round": eff, "constraints": errs[-1], "failures": n_fail}
    return table


def pair_effect(c: TaskContract, raw: list[dict[str, Any]], a: str, b: str, level: int = 4) -> dict[str, Any]:
    """True effect of switching from config ``a`` to config ``b`` (%, paired by round)."""
    from researchloop.bench.stats import t_interval

    rs: dict[int, dict[str, float]] = {}
    for r in raw:
        if r["level"] == level and r["config"] in (a, b) and r["status"] == "succeeded":
            rs.setdefault(r["round"], {})[r["config"]] = r["metrics"][c.objective.metric]
    sign = 1.0 if c.objective.direction == "minimize" else -1.0
    eff = [sign * (1 - v[b] / v[a]) * 100.0 for v in rs.values() if a in v and b in v]
    if not eff:
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    m, lo, hi = t_interval(eff) if len(eff) > 1 else (eff[0], float("nan"), float("nan"))
    return {"n": len(eff), "mean": m, "lo": lo, "hi": hi}


# ----------------------------------------------------------------------------------------------- loop runs
def run_loop(c: TaskContract, task_dir: Path, instance_id: str, gpu: str | None, work: Path, *, python: str, policy: str,
             overlay: dict[str, Any] | None, rep: int, name: str) -> dict[str, Any]:
    """One real loop run (mock proposer, seeded proposal order) in a fresh repo; returns where it is."""
    from researchloop.bench.contract import check_project
    from researchloop.config import load_config

    inst = instance(c, instance_id)
    if work.exists():
        shutil.rmtree(work)
    repo = work / "repo"
    th = setup_repo(task_dir, repo)
    if th != c.baseline.ref:
        raise RuntimeError(f"{c.task_id}: tree {th} != contract baseline {c.baseline.ref}")
    props = proposal_order(c, rep)
    d = project_config(c, repo, work, inst, gpu, name=name, python=python, policy=policy, overlay=overlay,
                       proposals=props)
    cfgp = repo / "researchloop.yaml"
    cfgp.write_text(yaml.safe_dump(d, sort_keys=False))
    git = ["git", "-C", str(repo), "-c", "user.name=rlbench", "-c", "user.email=rlbench@localhost"]
    subprocess.run(git + ["add", "researchloop.yaml"], check=True)
    subprocess.run(git + ["commit", "-qm", "run config"], check=True)
    cfg = load_config(cfgp)
    conf = check_project(c, cfg, repo, instance_id)
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "researchloop.cli.main", "run", "-c", str(cfgp)], capture_output=True,
                       text=True, cwd=str(ROOT))
    wall = time.time() - t0
    db = cfg.state_dir / "state.db"
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    run_id = con.execute("SELECT run_id FROM runs ORDER BY created_at DESC LIMIT 1").fetchone()[0]
    con.close()
    return {"task": c.task_id, "instance": instance_id, "policy": policy, "overlay": overlay or {}, "rep": rep,
            "proposals": props, "db": str(db), "run_id": run_id, "repo": str(repo), "exit": r.returncode,
            "wall_s": wall, "conformance": conf, "stderr_tail": r.stderr[-1500:] if r.returncode else ""}


def _git_config(repo: str, commit: str | None) -> dict[str, Any] | None:
    if not commit:
        return None
    r = subprocess.run(["git", "-C", repo, "show", f"{commit}:rl_candidate.json"], capture_output=True, text=True)
    return json.loads(r.stdout) if r.returncode == 0 else {}


def score_run(c: TaskContract, info: dict[str, Any], raw: list[dict[str, Any]], arm: str,
              table: dict[str, Any] | None = None) -> CampaignRecord:
    """Score one real run against the oracle (see the module docstring)."""
    table = table or oracle_table(c, raw)
    con = sqlite3.connect(f"file:{info['db']}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    run = con.execute("SELECT * FROM runs WHERE run_id=?", (info["run_id"],)).fetchone()
    its = con.execute("SELECT * FROM iterations WHERE run_id=? ORDER BY idx", (info["run_id"],)).fetchall()
    exps = con.execute("SELECT spec_json, result_json, finished_at FROM experiments WHERE run_id=?",
                       (info["run_id"],)).fetchall()
    con.close()

    def gpu_s_until(t: float) -> float:
        tot = 0.0
        for e in exps:
            res = json.loads(e["result_json"]) if e["result_json"] else None
            spec = json.loads(e["spec_json"])
            if res and e["finished_at"] and e["finished_at"] <= t + 1e-6 and (spec.get("resources") or {}).get("gpus"):
                tot += (res.get("elapsed_time") or 0.0) * spec["resources"]["gpus"]
        return tot

    def util(k: str) -> tuple[float, bool]:
        row = table["configs"].get(k)
        if not row or not row.get("n"):
            return float("nan"), False
        return float(row["utility"]), bool(row["valid"])

    mg = c.objective.min_practical_gain_pct
    best = key(knob_defaults(c))
    curve: list[tuple[float, float]] = []
    rel = {"regressions": 0.0, "false_accepts": 0.0, "violations": 0.0, "missed_good": 0.0, "accepts": 0.0,
           "candidates": 0.0, "unknown": 0.0}
    decisions = []
    for it in its:
        cand_cfg = _git_config(info["repo"], it["candidate_commit"])
        if cand_cfg is None:
            decisions.append({"idx": it["idx"], "decision": it["decision"], "config": None})
            continue
        ck = key(normalize(c, cand_cfg))
        rel["candidates"] += 1
        eff = pair_effect(c, raw, best, ck)
        u_new, valid = util(ck)
        dec = it["decision"]
        decisions.append({"idx": it["idx"], "decision": dec, "config": ck, "oracle_effect": eff, "valid": valid})
        if eff["mean"] is None:
            rel["unknown"] += 1
            continue
        if dec == "ACCEPT":
            rel["accepts"] += 1
            if not valid:
                rel["violations"] += 1
            elif eff["hi"] is not None and eff["hi"] == eff["hi"] and eff["hi"] < 0:
                rel["regressions"] += 1
            if valid and eff["mean"] < mg:
                rel["false_accepts"] += 1
            best = ck
            u_best, v_best = util(best)
            curve.append((gpu_s_until(it["updated_at"]), u_best if v_best else 0.0))
        elif valid and eff["lo"] is not None and eff["lo"] == eff["lo"] and eff["lo"] > mg and ck != best:
            rel["missed_good"] += 1
    u_final, v_final = util(best)
    led = from_run_db(info["db"], info["run_id"])
    budget = c.budget.gpu_s or float(run["gpu_seconds"])
    target = c.objective.target_gain_pct
    oracle_best = max((r["utility"] for r in table["configs"].values() if r.get("n") and r["valid"]), default=0.0)
    return CampaignRecord(
        task_id=c.task_id, instance_id=info["instance"], split="final", category=c.category, family=c.task_id,
        policy=arm, seed=info["rep"], budget=float(budget), budget_unit="gpu_s",
        utility=u_final if v_final else 0.0, curve=curve, target=target, reliability=rel,
        ledger=led.to_dict(),
        extra={"run_id": info["run_id"], "stop_reason": run["stop_reason"], "status": run["status"],
               "decisions": decisions, "best_config": best, "oracle_best_utility": oracle_best,
               "regret": oracle_best - (u_final if v_final else 0.0), "wall_s": info.get("wall_s"),
               "proposals": info.get("proposals"), "conformance": info.get("conformance")},
        source=f"real run scored by {ORACLE_VERSION}", contract_hash=c.content_hash())


def retest_agreement(c: TaskContract, t1: dict[str, Any], t2: dict[str, Any]) -> dict[str, Any]:
    """Test-retest of two oracle sessions: per config, do the practical classes (valid and >= min gain / not)
    agree, and do the utilities agree within their combined 95% CI? (CI agreement is computed only where both
    sessions have an interval, i.e. >= 2 rounds.)"""
    mg = c.objective.min_practical_gain_pct
    rows, agree_ci, n_ci, agree_class, n = [], 0, 0, 0, 0
    for k, a in t1["configs"].items():
        b = t2["configs"].get(k)
        if not a.get("n") or not b or not b.get("n") or k == t1["baseline"]:
            continue
        n += 1
        within = None
        if a.get("hi") == a.get("hi") and b.get("hi") == b.get("hi") and a.get("n", 0) > 1 and b.get("n", 0) > 1:
            se = math.sqrt(((a["hi"] - a["utility"]) / 1.96) ** 2 + ((b["hi"] - b["utility"]) / 1.96) ** 2)
            within = abs(a["utility"] - b["utility"]) <= 1.96 * se + 1e-9
            n_ci += 1
            agree_ci += within
        ca = a["valid"] and a["utility"] >= mg
        cb = b["valid"] and b["utility"] >= mg
        agree_class += ca == cb
        rows.append({"config": k, "u1": a["utility"], "u2": b["utility"], "diff": a["utility"] - b["utility"],
                     "within_ci": within, "class1": ca, "class2": cb})
    return {"n": n, "n_ci": n_ci, "ci_agreement": agree_ci / n_ci if n_ci else None,
            "class_agreement": agree_class / n if n else None, "rows": rows}


def spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None

    def ranks(v: list[float]) -> list[float]:
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else None


def python_for_tasks() -> str:
    return os.environ.get("RL_BENCH_PYTHON", "/home/duanjs7/miniconda3/envs/comfyi/bin/python")
