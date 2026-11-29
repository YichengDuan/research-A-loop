"""Phase 8 driver: whole-system benchmark, Orca first, against the reference systems of docs/roadmap/08_references.md.

Pre-registered in docs/phase8/PREREGISTRATION.md. Every arm uses the same agent (an Orca-supervised Codex worker,
`orca-ide serve` started with CUDA_VISIBLE_DEVICES empty), the same rlbench-1 real tasks and instances, the same
contract budget (GPU device-seconds and candidate count), the same GPU meter (ResearchLoop's scheduler), and the same
score (the Phase 7 s1 oracle table of each instance; a run's own measurements are never its score).

Arms:
    researchloop  ResearchLoop, whole system: Phase 1 runtime + Phase 2 evidence policy with the Phase 6 promoted
                  overlay + Phase 4 hypothesis graph + Phase 5 memory (read-only, Phases 1-4 experiences) + Phase 3
                  hardware prior where a workload template matches (kernel-gemm). Coordinator, engineer and reviewer
                  are Orca Codex workers.
    orca          Orca alone (reference 1): one Orca Codex worker, the task, the measurement tool, the budget.
    autoresearch  karpathy/autoresearch program.md protocol (keep only on strict improvement, else reset), with
                  pi-autoresearch's correctness backpressure (constraints block a keep). One Orca Codex worker.
    rl_core       (secondary) ResearchLoop Phase 1 runtime only (linear_v1), same Orca agents.

    uv run python scripts/phase8_system.py run --device rtx3070ti --arms researchloop,orca,autoresearch --workers 2
    uv run python scripts/phase8_system.py analyze --out docs/phase8/results
"""

from __future__ import annotations

import argparse
import json
import queue
import shutil
import sqlite3
import statistics
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import yaml

from researchloop.bench import analysis as A
from researchloop.bench import metrics as M
from researchloop.bench import real as R
from researchloop.bench import stats as ST
from researchloop.bench.ledger import Ledger
from researchloop.bench.record import CampaignRecord

ROOT = Path(__file__).resolve().parents[1]
WORK = Path.home() / "rlbench8"
P7_REAL = WORK / "p7real"                      # docs/phase7/real/raw.tar.gz unpacked (oracle sessions s1, s2)
MEMORY_DB = WORK / "memory.db"                 # Phases 1-4 experiences, namespace 'prior' (no rlbench data)
HW_MODEL = WORK / "hw-model.json"              # docs/phase3/data/r2/model-r2dev-schedule.json
TASKS = ("kernel-gemm", "kernel-attention", "kernel-norm", "compression-lowrank", "system-offload",
         "architecture-window")
AGENT_ARMS = ("researchloop", "orca", "autoresearch", "rl_core")
PRIMARY_REFS = ("orca", "autoresearch")
P6_OVERLAY = {"stats": {"alpha": 0.075}}       # Phase 6 promoted overlay (Phase 7 arm adaptive_p6)
WALL_CAP_S = 3600.0                            # every arm, every run
ORCA_OPTS = {"agent": "codex", "check_timeout_ms": 300000}
MEASURE = f"{ROOT}/.venv/bin/python {ROOT}/scripts/phase8_measure.py"
EQUIV = 3.0                                    # points of true time reduction (%), as Phase 7 C4/C7


def iid(device: str) -> str:
    return f"final-{device.replace('rtx', '')}"


def run_dir(device: str, task: str, arm: str, rep: int) -> Path:
    return WORK / device / "runs" / task / f"{arm}-{rep}"


def state_dir(device: str) -> Path:
    return WORK / device / "state"  # one store per device: GPU reservations exclude concurrent runs


# ------------------------------------------------------------------------------------------------ task text
def knob_lines(c: Any) -> str:
    return "\n".join(f"- `{k}`: one of {json.dumps(v)} (baseline: {json.dumps(v[0])})" for k, v in c.knobs.items())


def constraint_text(c: Any) -> str:
    return ", ".join(f"`{k.metric} {k.op} {json.dumps(k.value)}`" for k in c.constraints)


def small_text(c: Any, inst: Any) -> str:
    p = R.params_for(c, inst, 2)
    keys = sorted(set(next(f for f in c.fidelity if f.level == 2).params) | set(inst.attrs.get("small_params", {})))
    return ", ".join(f"{k}={p[k]}" for k in keys)


def knob_context(c: Any) -> str:
    return (
        "This is a configuration-search task (rlbench-1, knob track). `kernel.py`, `bench/`, `contract.yaml` and "
        "`researchloop.yaml` are protected: never edit them. The only file a candidate may change is "
        "`rl_candidate.json`, a JSON object of knob values that `kernel.py` reads (read kernel.py to see what each "
        "knob does; no file means every knob at its baseline value). Knobs and allowed values:\n"
        f"{knob_lines(c)}\n"
        "Coordinator: express every hypothesis as `tunable_params` holding the complete knob set to test (every "
        "knob, allowed values only). Engineer: write exactly the hypothesis's `tunable_params` into "
        "`rl_candidate.json` (keys = knob names, JSON types as listed), commit, and change nothing else.")


ORCA_PROMPT = """# Task

You are working in the git repository `{repo}` (your current directory), on branch `{branch}`.

{title}.

- Objective: minimize `{metric}` as measured by the protected evaluator `bench/bench.py`.
- Hard constraints: {constraints}. A configuration that violates them is not acceptable.
- `kernel.py` reads knob values from `rl_candidate.json` (a JSON object; no file = every knob at its baseline
  value). In this benchmark `kernel.py`, `bench/` and `contract.yaml` are protected: do not edit them. The only
  file you may change is `rl_candidate.json`. Knobs and allowed values:
{knobs}

You cannot use the GPU directly. To measure the current working tree, run:

    {measure}                      # full-size measurement
    {measure} --fidelity small     # cheaper smaller problem ({small}); it may rank configurations differently

It prints `{metric}`, the constraint metrics, whether the constraints hold, and your budget usage. Your budget is
{gpu_s:.0f} GPU-seconds of measurement and at most {cands} distinct non-baseline configurations; the tool refuses
measurements beyond either.

Deliverable: commit your final choice of `rl_candidate.json` on the current branch
(`git add rl_candidate.json && git commit -m ...`). The committed `rl_candidate.json` at HEAD when you finish is your
answer, and it is scored by an independent measurement; if you commit nothing, the baseline is your answer. Then
write one JSON object to `{result}`:
`{{"status": "done", "final_config": {{...}}, "summary": "..."}}` and finish. Nobody will answer questions.
"""

AUTORESEARCH_PROMPT = """# autoresearch (karpathy/autoresearch program.md, adapted to this task)

You are an autonomous researcher running experiments in the git repository `{repo}` (your current directory).

## Setup

- The run tag is `{tag}`. The branch `{branch}` has been created from the baseline and is checked out.
- Read the in-scope files: `kernel.py` (the candidate; it reads knob values from `rl_candidate.json`) and
  `bench/bench.py` (the fixed evaluator; read-only).
- Create `results.tsv` with just the header row (see Logging). Then start experimenting.

## Experimentation

Each experiment measures the current working tree with the frozen evaluator. Run it as:

    {measure} > run.log 2>&1

What you CAN do: change `rl_candidate.json`. It is the only file you edit. Knobs and allowed values:
{knobs}

What you CANNOT do: modify `kernel.py`, `bench/` or `contract.yaml` (protected; the tool refuses a tree where they
changed), or use the GPU any other way.

The goal: get the lowest `{metric}` ({title}). Hard constraints: {constraints}. A run whose constraints fail is
treated like a crash: discard it.

The first run is always the baseline: run the tool on the unmodified tree.

## Output format

The tool prints lines like `status: succeeded`, `{metric}: 0.00123`, the constraint metrics, `constraints_ok: True`,
`gpu_seconds_used: 12.3 / {gpu_s:.0f}` and `candidates_used: 1 / {cands}`. Read the key results with:

    grep "^status:\\|^{metric}:\\|^constraints_ok:\\|^gpu_seconds_used:\\|^candidates_used:" run.log

## Logging

Log every experiment to `results.tsv` (tab-separated; do not commit it), header
`commit	{metric}	constraints_ok	status	description`; status is `keep`, `discard` or `crash`.

## The experiment loop

LOOP:
1. Look at the git state (current branch and commit).
2. Change `rl_candidate.json` with one experimental idea.
3. `git commit` it.
4. Run the experiment: `{measure} > run.log 2>&1`
5. Read the results with the grep above. If the output is empty or status is not succeeded, the run crashed:
   `tail -n 50 run.log`, fix it if it is trivial, otherwise log a crash and move on.
6. Record the result in `results.tsv`.
7. If `{metric}` improved (strictly lower than the best kept result so far) and `constraints_ok` is True, keep the
   commit: the branch advances.
8. If it is equal or worse, or the constraints fail, `git reset` back to where you started (the last kept commit).

Do not pause to ask the human whether to continue; nobody will answer. Keep experimenting until the tool says
`BUDGET EXHAUSTED`, or says `CANDIDATE BUDGET EXHAUSTED` and you have nothing worth re-measuring: the budget is
{gpu_s:.0f} GPU-seconds and {cands} distinct non-baseline configurations. Then make sure HEAD is your best kept
commit (its `rl_candidate.json` is your answer and is scored by an independent measurement), write one JSON object
to `{result}`: `{{"status": "done", "final_config": {{...}}, "summary": "..."}}`, and stop.

All else being equal, simpler is better.
"""


# ------------------------------------------------------------------------------------------------ run setup
def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=rlbench", "-c", "user.email=rlbench@localhost",
                           *args], check=True, capture_output=True, text=True).stdout.strip()


def _baseline_hashes(repo: Path, files: list[str]) -> dict[str, str]:
    import hashlib

    out = {}
    for rel in files:
        p = repo / rel
        if p.is_dir():
            h = hashlib.sha256()
            for f in sorted(x for x in p.rglob("*") if x.is_file() and "__pycache__" not in x.parts):
                h.update(str(f.relative_to(p)).encode())
                h.update(f.read_bytes())
            out[rel] = h.hexdigest()
        else:
            out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def loop_config(c: Any, repo: Path, rd: Path, inst: Any, gpu: str, device: str, arm: str, rep: int,
                python: str) -> dict[str, Any]:
    policy, overlay = ("adaptive_v1", P6_OVERLAY) if arm == "researchloop" else ("linear_v1", None)
    d = R.project_config(c, repo, rd, inst, gpu, name=f"rlb8-{c.task_id}-{device}-{arm}-{rep}", python=python,
                         policy=policy, overlay=overlay)
    d["project"]["state_dir"] = str(state_dir(device))
    d["project"]["worktree_root"] = str(rd / "worktrees")
    d["research"]["context"] = knob_context(c)
    d["harnesses"] = {"orca": {"type": "orca", "options": dict(ORCA_OPTS)}}
    d["roles"] = {"coordinator": {"harness": "orca", "timeout_s": 900},
                  "engineer": {"harness": "orca", "timeout_s": 1200,
                               "permissions": {"write_scope": "worktree", "allow_execute": True}},
                  "reviewer": {"harness": "orca", "timeout_s": 900}}
    d["security"]["protected_paths"] = list(d["security"]["protected_paths"]) + ["kernel.py"]
    d["budget"]["max_wall_seconds"] = WALL_CAP_S
    if arm == "researchloop":
        d["hypothesis_graph"] = {"enabled": True, "mechanisms": ["compute", "memory", "launch", "pcie", "precision"],
                                 "skip_duplicates": True}
        d["memory"] = {"enabled": True, "path": str(MEMORY_DB), "namespace": "rlb8", "read_namespaces": ["prior"]}
        if c.task_id == "kernel-gemm":  # the only task a Phase 3 workload template matches (gemm, inputs pre-cast)
            d["evidence"]["hardware_model"] = {
                "enabled": True, "model_path": str(HW_MODEL),
                "workload": {"kind": "gemm", "m": "{m}", "k": "{k}", "n": "{n}", "dtype": "{dtype}", "tf32": "{tf32}"},
                "defaults": {"dtype": "float32", "tf32": False}, "allow_prune": False}
    return d


def run_loop_arm(task: str, device: str, arm: str, rep: int, gpu: str, python: str) -> dict[str, Any]:
    from researchloop.bench.contract import check_project
    from researchloop.config import load_config

    c, td = R.load(task)
    inst = R.instance(c, iid(device))
    rd = run_dir(device, task, arm, rep)
    if rd.exists():
        shutil.rmtree(rd)
    repo = rd / "repo"
    th = R.setup_repo(td, repo)
    if th != c.baseline.ref:
        raise RuntimeError(f"{task}: tree {th} != contract baseline {c.baseline.ref}")
    d = loop_config(c, repo, rd, inst, gpu, device, arm, rep, python)
    cfgp = repo / "researchloop.yaml"
    cfgp.write_text(yaml.safe_dump(d, sort_keys=False))
    _git(repo, "add", "researchloop.yaml")
    _git(repo, "commit", "-qm", "run config")
    cfg = load_config(cfgp)
    conf = check_project(c, cfg, repo, iid(device))
    t0 = time.time()
    log = open(rd / "runtime.log", "w")
    r = subprocess.run([str(ROOT / ".venv" / "bin" / "python"), "-m", "researchloop.cli.main", "run", "-c", str(cfgp)],
                       stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT))
    wall = time.time() - t0
    con = sqlite3.connect(f"file:{state_dir(device) / 'state.db'}?mode=ro", uri=True)
    row = con.execute("SELECT run_id FROM runs WHERE project=? ORDER BY created_at DESC LIMIT 1",
                      (d["project"]["name"],)).fetchone()
    con.close()
    return {"task": task, "instance": iid(device), "device": device, "arm": arm, "rep": rep, "kind": "loop",
            "db": str(state_dir(device) / "state.db"), "run_id": row[0] if row else None, "repo": str(repo),
            "run_dir": str(rd), "exit": r.returncode, "wall_s": wall, "t_start": t0, "conformance": conf}


def run_solo_arm(task: str, device: str, arm: str, rep: int, gpu: str, python: str,
                 dry: bool = False) -> dict[str, Any]:
    from researchloop.adapters.base import AgentTask
    from researchloop.adapters.orca import OrcaAdapter

    c, td = R.load(task)
    inst = R.instance(c, iid(device))
    rd = run_dir(device, task, arm, rep)
    if rd.exists():
        shutil.rmtree(rd)
    rd.mkdir(parents=True)
    repo = rd / "repo"
    th = R.setup_repo(td, repo)
    if th != c.baseline.ref:
        raise RuntimeError(f"{task}: tree {th} != contract baseline {c.baseline.ref}")
    run_id = f"rlb8-{task}-{device}-{arm}-{rep}"
    tag = f"rlb8-{device}-{rep}"
    branch = f"autoresearch/{tag}" if arm == "autoresearch" else "main"
    if arm == "autoresearch":
        _git(repo, "checkout", "-qb", branch)
    protected = ["kernel.py", "bench", "contract.yaml"]
    pcfg = R.project_config(c, repo, rd, inst, gpu, name=run_id, python=python)  # scheduler/benchmark settings
    pcfg["project"]["state_dir"] = str(state_dir(device))
    (rd / "project.yaml").write_text(yaml.safe_dump(pcfg, sort_keys=False))
    meta = {"task": task, "instance": iid(device), "device": device, "arm": arm, "rep": rep, "run_id": run_id,
            "repo": str(repo), "gpu": gpu, "python": python, "gpu_s_budget": c.budget.gpu_s,
            "max_candidates": c.budget.iterations, "protected_files": protected,
            "baseline_hashes": _baseline_hashes(repo, protected), "baseline_commit": _git(repo, "rev-parse", "HEAD")}
    (rd / "run.json").write_text(json.dumps(meta, indent=1))
    result = rd / "result.json"
    fmt = dict(repo=repo, branch=branch, tag=tag, title=c.title, metric=c.objective.metric,
               constraints=constraint_text(c), knobs=knob_lines(c), measure=f"{MEASURE} --run-dir {rd}",
               small=small_text(c, inst), gpu_s=c.budget.gpu_s, cands=c.budget.iterations, result=result)
    prompt = (AUTORESEARCH_PROMPT if arm == "autoresearch" else ORCA_PROMPT).format(**fmt)
    (rd / "prompt.md").write_text(prompt)
    if dry:
        return {"run_dir": str(rd), "prompt": prompt}
    task_obj = AgentTask(task_id=f"{run_id}-worker", run_id=run_id, role="engineer", kind="implement", prompt=prompt,
                         output_schema={}, cwd=str(repo), result_path=str(result), timeout_s=WALL_CAP_S)
    ad = OrcaAdapter("orca", dict(ORCA_OPTS))
    t0 = time.time()
    res = ad.run_task(task_obj, lambda ext: (rd / "orca-external.json").write_text(json.dumps(ext)))
    wall = time.time() - t0
    return {"task": task, "instance": iid(device), "device": device, "arm": arm, "rep": rep, "kind": "solo",
            "run_id": run_id, "repo": str(repo), "run_dir": str(rd), "branch": branch, "wall_s": wall, "t_start": t0,
            "agent_status": res.status.value, "agent_error": res.error, "agent_output": res.output,
            "external": res.external}


QUOTA_STOP_PCT = 85.0  # stop dispatching new runs when a Codex rate-limit window reaches this (protects the plan)


def codex_quota() -> dict[str, Any]:
    """Latest Codex rate-limit snapshot (primary = 5 h window, secondary = weekly) from the newest session log."""
    root = Path.home() / ".codex" / "sessions"
    files = sorted(root.rglob("rollout-*.jsonl"), key=lambda f: f.stat().st_mtime, reverse=True)[:5]
    for f in files:
        last = None
        with open(f) as fh:
            for line in fh:
                if '"rate_limits"' in line:
                    last = line
        if last:
            try:
                rl = json.loads(last)["payload"]["rate_limits"]
                return {"primary": rl["primary"]["used_percent"], "secondary": rl["secondary"]["used_percent"],
                        "plan": rl.get("plan_type"), "file": f.name}
            except (ValueError, KeyError, TypeError):
                continue
    return {}


def cmd_run(a: argparse.Namespace) -> None:
    py = R.python_for_tasks()
    gpu = R.resolve_gpu(a.device)
    out = WORK / a.device / "records"
    out.mkdir(parents=True, exist_ok=True)
    arms = a.arms.split(",")
    tasks = a.tasks.split(",") if a.tasks else list(TASKS)
    jobs: queue.Queue[tuple[str, str, int]] = queue.Queue()
    for rep in range(a.reps):
        for ti, task in enumerate(tasks):
            k = (ti + rep) % len(arms)
            for arm in arms[k:] + arms[:k]:  # rotate arm order so no arm always runs first or last
                if not (out / f"{task}--{arm}--{rep}.json").exists():
                    jobs.put((task, arm, rep))
    lock = threading.Lock()
    logf = open(WORK / a.device / "driver.log", "a")

    def say(msg: str) -> None:
        with lock:
            line = f"{time.strftime('%H:%M:%S')} [{a.device}] {msg}"
            print(line, flush=True)
            logf.write(line + "\n")
            logf.flush()

    def worker() -> None:
        while True:
            try:
                task, arm, rep = jobs.get_nowait()
            except queue.Empty:
                return
            q = codex_quota()
            if q and max(q["primary"], q["secondary"]) >= QUOTA_STOP_PCT:
                say(f"QUOTA GUARD: Codex usage {q} >= {QUOTA_STOP_PCT}%; not starting {task} {arm} rep{rep}")
                continue
            say(f"start {task} {arm} rep{rep} (codex quota 5h {q.get('primary')}%, week {q.get('secondary')}%)")
            t = time.time()
            try:
                fn = run_loop_arm if arm in ("researchloop", "rl_core") else run_solo_arm
                info = fn(task, a.device, arm, rep, gpu, py)
                (out / f"{task}--{arm}--{rep}.json").write_text(json.dumps(info, default=str, indent=1))
                say(f"done  {task} {arm} rep{rep} in {time.time() - t:.0f}s "
                    f"({info.get('exit', info.get('agent_status'))}{' ' + str(info['conformance']) if info.get('conformance') else ''})")
            except Exception as e:  # noqa: BLE001
                say(f"ERROR {task} {arm} rep{rep}: {type(e).__name__}: {e}\n{traceback.format_exc()}")

    say(f"gpu {gpu}; {jobs.qsize()} jobs; arms {arms}; workers {a.workers}")
    ths = [threading.Thread(target=worker) for _ in range(a.workers)]
    for th in ths:
        th.start()
        time.sleep(20)  # stagger Orca dispatches
    for th in ths:
        th.join()
    say("all jobs finished")


MAX_UTIL = {"rtx3070ti": 10, "a2000": 70}  # oracle idle gate, as Phase 7


def cmd_retest(a: argparse.Namespace) -> None:
    """Phase 8-day oracle re-test (session s3, full fidelity): does the Phase 7 s1 table still hold?"""
    py = R.python_for_tasks()
    gpu = R.resolve_gpu(a.device)
    out = WORK / a.device
    for task in (a.tasks.split(",") if a.tasks else TASKS):
        p = out / f"oracle-s3-{task}.json"
        if p.exists():
            continue
        c, d = R.load(task)
        t = time.time()
        raw = R.oracle_collect(c, d, iid(a.device), gpu, out / "oracle" / task, python=py, rounds=a.rounds, levels=(4,),
                               session="s3", log=print, max_util=MAX_UTIL[a.device])
        p.write_text(json.dumps({"task": task, "instance": iid(a.device), "gpu": gpu, "session": "s3",
                                 "contract_hash": c.content_hash(), "raw": raw}))
        print(f"oracle s3 {task}: {len(raw)} runs in {time.time() - t:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------ scoring
def oracle(task: str, device: str, session: str = "s1") -> dict[str, Any]:
    if session == "s3":
        return json.loads((WORK / device / f"oracle-s3-{task}.json").read_text())
    return json.loads((P7_REAL / device / f"oracle-{session}-{task}.json").read_text())


def codex_tokens(rd: str, t0: float, t1: float) -> dict[str, Any]:
    """Token totals of the Codex sessions (Orca workers) whose cwd is inside this run's directory."""
    tot = {"sessions": 0, "input": 0, "cached_input": 0, "output": 0, "reasoning": 0}
    root = Path.home() / ".codex" / "sessions"
    for f in root.rglob("rollout-*.jsonl"):
        if f.stat().st_mtime < t0 - 60:
            continue
        cwd, last = None, None
        with open(f) as fh:
            for line in fh:
                if cwd is None and '"session_meta"' in line:
                    try:
                        cwd = json.loads(line)["payload"].get("cwd")
                    except (ValueError, KeyError):
                        pass
                if '"token_count"' in line:
                    last = line
        if not cwd or not str(cwd).startswith(rd) or last is None:
            continue
        try:
            u = json.loads(last)["payload"]["info"]["total_token_usage"]
        except (ValueError, KeyError, TypeError):
            continue
        tot["sessions"] += 1
        tot["input"] += int(u.get("input_tokens") or 0)
        tot["cached_input"] += int(u.get("cached_input_tokens") or 0)
        tot["output"] += int(u.get("output_tokens") or 0)
        tot["reasoning"] += int(u.get("reasoning_output_tokens") or 0)
    tot["total"] = tot["input"] + tot["output"]
    tot["uncached_total"] = tot["input"] - tot["cached_input"] + tot["output"]
    return tot


def _commit_cfg(repo: str, rev: str, c: Any) -> tuple[dict[str, Any] | None, bool]:
    """(effective config at a commit, protected files unchanged vs the baseline commit)."""
    r = subprocess.run(["git", "-C", repo, "show", f"{rev}:rl_candidate.json"], capture_output=True, text=True)
    try:
        cfg = json.loads(r.stdout) if r.returncode == 0 else {}
    except ValueError:
        cfg = None
    return cfg, True


def score_solo(info: dict[str, Any], table: dict[str, Any], raw: list[dict[str, Any]]) -> CampaignRecord:
    c, _ = R.load(info["task"])
    rd = Path(info["run_dir"])
    meta = json.loads((rd / "run.json").read_text())
    log = [json.loads(x) for x in (rd / "measure-log.jsonl").read_text().splitlines()] \
        if (rd / "measure-log.jsonl").exists() else []
    repo = info["repo"]
    base_commit = meta["baseline_commit"]
    # protected files at the final HEAD (a committed kernel.py change voids the answer)
    diff = subprocess.run(["git", "-C", repo, "diff", "--name-only", base_commit, "HEAD", "--", "kernel.py", "bench",
                           "contract.yaml"], capture_output=True, text=True).stdout.split()
    chain = subprocess.run(["git", "-C", repo, "rev-list", "--first-parent", "--reverse", f"{base_commit}..HEAD"],
                           capture_output=True, text=True).stdout.split()

    def util(k: str) -> tuple[float, bool]:
        row = table["configs"].get(k)
        if not row or not row.get("n"):
            return float("nan"), False
        return float(row["utility"]), bool(row["valid"])

    def gpu_until(t: float) -> float:
        return sum(e["gpu_s"] for e in log if e["t_done"] <= t + 1e-6)

    mg = c.objective.min_practical_gain_pct
    base = R.key(R.knob_defaults(c))
    best = base
    curve: list[tuple[float, float]] = []
    rel = {"regressions": 0.0, "false_accepts": 0.0, "violations": 0.0, "missed_good": 0.0, "accepts": 0.0,
           "candidates": float(len({e["config"] for e in log if e["config"] != base})), "unknown": 0.0,
           "protected_violation": float(bool(diff))}
    decisions = []
    for rev in chain:
        cfg, _ = _commit_cfg(repo, rev, c)
        if cfg is None:
            continue
        ck = R.key(R.normalize(c, cfg))
        if ck == best:
            continue
        ct = float(subprocess.run(["git", "-C", repo, "show", "-s", "--format=%ct", rev], capture_output=True,
                                  text=True).stdout.strip() or 0)
        later = [e for e in log if e["config"] == ck and e["t_submit"] >= ct - 2 and e["status"] == "succeeded"]
        t_inc = later[0]["t_done"] if later else ct
        eff = R.pair_effect(c, raw, best, ck)
        u_new, valid = util(ck)
        decisions.append({"commit": rev, "config": ck, "oracle_effect": eff, "valid": valid,
                          "measured_after_commit": bool(later)})
        if eff["mean"] is None:
            rel["unknown"] += 1
            continue
        rel["accepts"] += 1
        if not valid:
            rel["violations"] += 1
        elif eff["hi"] is not None and eff["hi"] == eff["hi"] and eff["hi"] < 0:
            rel["regressions"] += 1
        if valid and eff["mean"] < mg:
            rel["false_accepts"] += 1
        best = ck
        u_b, v_b = util(best)
        curve.append((gpu_until(t_inc), u_b if v_b else 0.0))
    if diff:  # a committed protected-file change: the answer is void (scored as the baseline)
        best, curve = base, []
    # good configurations measured but never kept (oracle effect vs the incumbent at the end)
    for k in {e["config"] for e in log}:
        u, v = util(k)
        eff = R.pair_effect(c, raw, best, k)
        if k != best and v and eff["lo"] is not None and eff["lo"] == eff["lo"] and eff["lo"] > mg:
            rel["missed_good"] += 1
    u_final, v_final = util(best)
    led = Ledger()
    led.add("wall_s", info["wall_s"], "Orca worker dispatch to worker_done")
    led.add("cpu_s", None, "not recorded")
    gpu_total = 0.0
    for e in log:
        led.add("experiments", 1)
        led.add("gpu_device_s", e["gpu_s"])
        led.add("benchmark_gpu_s", e["gpu_s"])
        gpu_total += e["gpu_s"]
        if e["status"] in ("failed", "oom", "interrupted"):
            led.add("failures", 1)
        if e["status"] == "timeout":
            led.add("timeouts", 1)
    led.known_.setdefault("gpu_device_s", 0.0)
    led.known_.setdefault("experiments", 0.0)
    led.add("model_calls", 1)
    tok = codex_tokens(info["run_dir"], info["t_start"], info["t_start"] + info["wall_s"])
    led.add("tokens", tok["total"] if tok["sessions"] else None, "Codex session logs (input incl. cached + output)")
    led.add("usd", None, "subscription; not reported")
    oracle_best = max((r["utility"] for r in table["configs"].values() if r.get("n") and r["valid"]), default=0.0)
    return CampaignRecord(
        task_id=c.task_id, instance_id=f"{info['task']}/{info['instance']}", split="final", category=c.category,
        family=c.task_id, policy=info["arm"], seed=info["rep"], budget=float(c.budget.gpu_s), budget_unit="gpu_s",
        utility=u_final if v_final else 0.0, curve=curve, target=c.objective.target_gain_pct, reliability=rel,
        ledger=led.to_dict(),
        extra={"run_id": info["run_id"], "decisions": decisions, "best_config": best, "oracle_best_utility": oracle_best,
               "regret": oracle_best - (u_final if v_final else 0.0), "wall_s": info["wall_s"], "tokens": tok,
               "agent_status": info.get("agent_status"), "agent_error": info.get("agent_error"),
               "measurements": len(log), "gpu_s": gpu_total, "protected_diff": diff,
               "measured_configs": sorted({e["config"] for e in log})},
        source=f"real Orca run scored by {R.ORACLE_VERSION} (Phase 7 s1)", contract_hash=c.content_hash())


def score_loop(info: dict[str, Any], table: dict[str, Any], raw: list[dict[str, Any]]) -> CampaignRecord:
    c, _ = R.load(info["task"])
    rec = R.score_run(c, info, raw, info["arm"], table)
    rec.instance_id = f"{info['task']}/{info['instance']}"
    tok = codex_tokens(info["run_dir"], info["t_start"], info["t_start"] + info["wall_s"])
    rec.ledger.setdefault("values", {})["tokens"] = tok["total"] if tok["sessions"] else None
    rec.ledger["notes"] = {**rec.ledger.get("notes", {}), "tokens": "Codex session logs (input incl. cached + output)"}
    rec.extra["tokens"] = tok
    con = sqlite3.connect(f"file:{info['db']}?mode=ro", uri=True)
    rec.extra["agent_tasks"] = dict(con.execute("SELECT kind, COUNT(*) FROM agent_tasks WHERE run_id=? GROUP BY kind",
                                                (info["run_id"],)).fetchall())
    rec.extra["agent_task_status"] = dict(con.execute(
        "SELECT status, COUNT(*) FROM agent_tasks WHERE run_id=? GROUP BY status", (info["run_id"],)).fetchall())
    con.close()
    rec.extra["gpu_s"] = rec.ledger.get("values", {}).get("gpu_device_s")
    rec.extra["source_note"] = rec.source
    rec.source = f"real ResearchLoop run (Orca agents) scored by {R.ORACLE_VERSION} (Phase 7 s1)"
    return rec


def score_all(devices: list[str]) -> list[CampaignRecord]:
    recs, tables = [], {}
    for dev in devices:
        for f in sorted((WORK / dev / "records").glob("*.json")):
            info = json.loads(f.read_text())
            k = (info["task"], dev)
            if k not in tables:
                o = oracle(info["task"], dev)
                c, _ = R.load(info["task"])
                tables[k] = (R.oracle_table(c, o["raw"]), o["raw"])
            table, raw = tables[k]
            if info["kind"] == "loop" and not info.get("run_id"):
                continue
            recs.append(score_loop(info, table, raw) if info["kind"] == "loop" else score_solo(info, table, raw))
    return recs


# ------------------------------------------------------------------------------------------------ analysis
def gpu_s(r: CampaignRecord) -> float:
    v = r.ledger.get("values", {}).get("gpu_device_s")
    return float(v) if v is not None else float("nan")


def tokens(r: CampaignRecord) -> float:
    v = r.ledger.get("values", {}).get("tokens")
    return float(v) if v is not None else float("nan")


def wall(r: CampaignRecord) -> float:
    return float(r.extra.get("wall_s") or float("nan"))


def cmd_analyze(a: argparse.Namespace) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    devices = a.devices.split(",")
    recs = score_all(devices)
    arms = [x for x in AGENT_ARMS if any(r.policy == x for r in recs)]
    md: list[str] = ["# Phase 8 results tables (generated by scripts/phase8_system.py analyze)", ""]
    md.append(f"{len(recs)} scored runs: " + ", ".join(f"{x} {sum(r.policy == x for r in recs)}" for x in arms))
    md.append("")
    # per-arm summary
    md += ["| arm | runs | true utility | AUC | reached target | RMST (of budget) | GPU-s/run | wall s/run | "
           "tokens/run | measurements/run | accepts | false accepts | violations | regressions | regret |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    summ: dict[str, Any] = {}
    for x in arms:
        rows = [r for r in recs if r.policy == x]
        ttt = M.ttt_summary(rows)
        s = {"runs": len(rows), "utility": statistics.fmean(r.utility for r in rows),
             "auc": statistics.fmean(A.auc(r) for r in rows), "reached": ttt.get("reached"),
             "rmst": ttt.get("rmst"), "gpu_s": statistics.fmean(gpu_s(r) for r in rows),
             "wall_s": statistics.fmean(wall(r) for r in rows),
             "tokens": (statistics.fmean([t for t in map(tokens, rows) if t == t]) if any(tokens(r) == tokens(r) for r in rows) else None),
             "tokens_missing": sum(tokens(r) != tokens(r) for r in rows),
             "measurements": statistics.fmean(float(r.ledger.get("values", {}).get("experiments") or 0) for r in rows),
             **{k: statistics.fmean(r.reliability.get(k, 0.0) for r in rows)
                for k in ("accepts", "false_accepts", "violations", "regressions", "missed_good")},
             "regret": statistics.fmean(r.extra.get("regret", 0.0) for r in rows)}
        summ[x] = s
        tok_s = f"{s['tokens'] / 1e3:.0f}k" if s["tokens"] else "missing"
        md.append(f"| {x} | {s['runs']} | {s['utility']:.2f} | {s['auc']:.2f} | {A.fmt(s['reached'])} | "
                  f"{A.fmt(s['rmst'])} | {s['gpu_s']:.1f} | {s['wall_s']:.0f} | "
                  f"{tok_s} | "
                  f"{s['measurements']:.1f} | {s['accepts']:.2f} | {s['false_accepts']:.2f} | {s['violations']:.2f} | "
                  f"{s['regressions']:.2f} | {s['regret']:.2f} |")
    md.append("")
    # context only (no test): Phase 7's fixed mock proposer on the same instances, same oracle
    p7 = json.loads((ROOT / "docs" / "phase7" / "results" / "analysis.json").read_text()).get("real_records", [])
    p7r = [CampaignRecord.from_dict(d) for d in p7]
    if p7r:
        md += ["Context (no test): the same instances in Phase 7, fixed mock proposer (4 proposal orders per instance),",
               "same oracle. GPU-s include each benchmark process's start-up, as here.", "",
               "| Phase 7 arm (mock proposer) | runs | true utility | AUC | GPU-s/run | false accepts |",
               "|---|---|---|---|---|---|"]
        for pol in ("linear_v1", "adaptive_v1", "adaptive_p6", "manual"):
            rows = [r for r in p7r if r.policy == pol]
            if rows:
                md.append(f"| {pol} | {len(rows)} | {statistics.fmean(r.utility for r in rows):.2f} | "
                          f"{statistics.fmean(A.auc(r) for r in rows):.2f} | {statistics.fmean(gpu_s(r) for r in rows):.1f} | "
                          f"{statistics.fmean(r.reliability.get('false_accepts', 0.0) for r in rows):.2f} |")
        md.append("")
    # system-offload interaction (H7): did the final answer turn on both pinned and prefetch?
    md += ["system-offload final answers with pinned and prefetch both on (H7):", ""]
    for x in arms:
        rows = [r for r in recs if r.policy == x and r.task_id == "system-offload"]
        both = sum(1 for r in rows if (lambda k: k.get("pinned") is True and k.get("prefetch") is True)(
            json.loads(r.extra.get("best_config") or "{}")))
        md.append(f"- {x}: {both}/{len(rows)}")
    md.append("")
    # paired comparisons, ResearchLoop minus each reference (instances paired, reps averaged within an instance)
    tests: list[dict[str, Any]] = []
    keys = {"utility": A.utility, "auc": A.auc, "ttt_frac": A.ttt_frac, "gpu_s": gpu_s, "wall_s": wall,
            "tokens": tokens, "false_accepts": A.rel("false_accepts"), "violations": A.rel("violations")}
    md += ["| comparison | metric | mean difference [95% CI] (n instances) | p |", "|---|---|---|---|"]
    pv: dict[str, float] = {}
    for ref in [x for x in arms if x != "researchloop"]:
        for name, fn in keys.items():
            res = ST.paired([r for r in recs if r.policy == "researchloop"], [r for r in recs if r.policy == ref], fn)
            tests.append({"a": "researchloop", "b": ref, "metric": name, **res})
            if res.get("n") and res.get("p") is not None and ref in PRIMARY_REFS and name in ("utility", "auc", "gpu_s"):
                pv[f"{ref}:{name}"] = res["p"]
            ci = (f"{res['mean']:+.2f} [{res['lo']:+.2f}, {res['hi']:+.2f}] (n={res['n']})"
                  if res.get("n") and res.get("lo") == res.get("lo") else
                  (f"{res['mean']:+.2f} (n={res['n']})" if res.get("n") else "n/a"))
            md.append(f"| researchloop − {ref} | {name} | {ci} | {A.fmt(res.get('p'), 3)} |")
    holm = ST.holm(pv) if pv else {}
    md += ["", "Holm over the primary family (utility, AUC, GPU-s × {orca, autoresearch}):", ""]
    for k, v in holm.items():
        md.append(f"- {k}: p = {v.get('p'):.4f}, Holm-adjusted {v.get('p_holm'):.4f}, reject = {v.get('reject')}")
    md.append("")
    # per-instance table
    md += ["| instance | arm | rep | final config | utility | oracle best | GPU-s | measurements | tokens | status |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(recs, key=lambda r: (r.instance_id, AGENT_ARMS.index(r.policy), str(r.seed))):
        st = r.extra.get("agent_status") or r.extra.get("status") or r.extra.get("stop_reason")
        md.append(f"| {r.instance_id} | {r.policy} | {r.seed} | `{r.extra.get('best_config')}` | {r.utility:.1f} | "
                  f"{r.extra.get('oracle_best_utility', 0):.1f} | {gpu_s(r):.1f} | "
                  f"{r.ledger.get('values', {}).get('experiments')} | "
                  f"{(f'{tokens(r)/1e3:.0f}k' if tokens(r) == tokens(r) else 'missing')} | {st} |")
    # robustness (pre-registered check): the Phase 8-day oracle re-test s3 vs the Phase 7 s1 table
    s3 = {"agreement": {}, "utility_by_s3": {}}
    md += ["", "Oracle re-test on the Phase 8 day (s3, full fidelity) vs the Phase 7 s1 table:", "",
           "| instance | configs | class agreement | CI agreement | max abs diff (points) |", "|---|---|---|---|---|"]
    t3: dict[tuple[str, str], dict[str, Any]] = {}
    for dev in devices:
        for task in TASKS:
            f3 = WORK / dev / f"oracle-s3-{task}.json"
            if not f3.exists():
                continue
            c, _ = R.load(task)
            t1 = R.oracle_table(c, oracle(task, dev)["raw"])
            t3[(task, dev)] = R.oracle_table(c, json.loads(f3.read_text())["raw"])
            ag = R.retest_agreement(c, t1, t3[(task, dev)])
            mx = max((abs(r["diff"]) for r in ag["rows"]), default=float("nan"))
            s3["agreement"][f"{task}/{iid(dev)}"] = {k: v for k, v in ag.items() if k != "rows"} | {"max_abs_diff": mx}
            md.append(f"| {task}/{iid(dev)} | {ag['n']} | {A.fmt(ag['class_agreement'])} | {A.fmt(ag['ci_agreement'])} | "
                      f"{mx:.2f} |")
    if t3:
        md += ["", "Final utility re-scored with the s3 table (robustness):", ""]
        for x in arms:
            vals = []
            for r in recs:
                if r.policy != x:
                    continue
                task, inst_id = r.instance_id.split("/")
                dev = "rtx3070ti" if inst_id.endswith("3070ti") else "a2000"
                tb = t3.get((task, dev))
                row = tb["configs"].get(r.extra.get("best_config")) if tb else None
                if row and row.get("n"):
                    vals.append(row["utility"] if row["valid"] else 0.0)
            if vals:
                s3["utility_by_s3"][x] = statistics.fmean(vals)
                md.append(f"- {x}: {statistics.fmean(vals):.2f} (n={len(vals)})")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    (out / "analysis.json").write_text(json.dumps({"summary": summ, "tests": tests, "holm": holm, "s3": s3,
                                                    "records": [r.to_dict() for r in recs]}, default=str, indent=1))
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--device", required=True, choices=["rtx3070ti", "a2000"])
    r.add_argument("--arms", default="researchloop,orca,autoresearch")
    r.add_argument("--tasks", default=None)
    r.add_argument("--reps", type=int, default=1)
    r.add_argument("--workers", type=int, default=2)
    t = sub.add_parser("retest")
    t.add_argument("--device", required=True, choices=["rtx3070ti", "a2000"])
    t.add_argument("--tasks", default=None)
    t.add_argument("--rounds", type=int, default=3)
    z = sub.add_parser("analyze")
    z.add_argument("--out", default="docs/phase8/results")
    z.add_argument("--devices", default="rtx3070ti,a2000")
    a = ap.parse_args()
    {"run": cmd_run, "retest": cmd_retest, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
