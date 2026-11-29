"""Phase 2 round 3: real held-out task with real agents (docs/phase2/PREREGISTRATION-3.md).

Arms on examples/attn-gpu (created after round 2 selected its configuration):
  linear    researchloop.yaml           Phase 1 linear_v1, fixed reviewer on candidate_accept/anomaly
  adaptive  researchloop-adaptive.yaml  round-2 selected adaptive_v1, routed review
  single    one Claude Sonnet session that iterates on its own (no runtime), on the other GPU

    uv run python scripts/phase2_real_heldout.py run linear 1        # one loop run (blocking)
    uv run python scripts/phase2_real_heldout.py single 1            # one single-agent session
    uv run python scripts/phase2_real_heldout.py oracle              # independent re-measurement
    uv run python scripts/phase2_real_heldout.py analyze --out docs/phase2/real-heldout

Data lives outside the repository in $RL_HELDOUT_ROOT (default ~/rl-phase2-heldout); the shared
runtime state (one SQLite store, so GPU reservations are shared by concurrent runs) is in
~/.local/state/researchloop/attn-heldout.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("RL_HELDOUT_ROOT", "~/rl-phase2-heldout")).expanduser()
STATE = Path(os.environ.get("RL_HELDOUT_STATE", "~/.local/state/researchloop/attn-heldout")).expanduser()
EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "attn-gpu"
PY = "/home/duanjs7/miniconda3/envs/comfyi/bin/python"
A2000 = "GPU-4a0036d6-e688-1855-305d-d79937ae735c"
ORACLE_GPU = os.environ.get("RL_ORACLE_GPU", A2000)  # override only for testing the oracle runner
GPU_SINGLE = "GPU-50906442-4da9-44a7-4825-4f4f88288a00"  # RTX 3070 Ti: the single agent's own GPU
CFG = {"linear": "researchloop.yaml", "adaptive": "researchloop-adaptive.yaml"}
FULL = {"batch": 4, "seq": 1024, "dim": 512, "heads": 8, "warmup": 5, "repeats": 20, "seed": 0}
HELDOUT_INPUT = {"batch": 3, "seq": 768, "dim": 512, "heads": 8, "warmup": 2, "repeats": 5, "seed": 1}
ORACLE_PAIRS = 10
MIN_EFFECT = 3.0
ERR_MAX = 2e-3


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def make_repo(dest: Path) -> Path:
    if dest.exists():
        raise SystemExit(f"{dest} exists; refusing to reuse it")
    shutil.copytree(EXAMPLE, dest, ignore=shutil.ignore_patterns("__pycache__"))
    git(dest, "init", "-q", "-b", "main")
    git(dest, "add", "-A")
    git(dest, "-c", "user.name=researchloop", "-c", "user.email=rl@localhost", "commit", "-q", "-m", "baseline")
    return dest


# ------------------------------------------------------------------------------------ loop arms
MOCK = """harnesses:
  mock: {type: mock, options: {candidates: [{}], edit_file: notes.json}}
roles:
  coordinator: {harness: mock}
  engineer: {harness: mock}
  reviewer: {harness: mock, triggers: [candidate_accept, anomaly]}
"""


def run_loop(arm: str, rep: int, mock: bool = False) -> None:
    from researchloop.adapters.registry import build_adapters
    from researchloop.config import load_config
    from researchloop.core.loop import ResearchLoop
    from researchloop.report import render_report
    from researchloop.scheduler.queue import Scheduler
    from researchloop.storage.sqlite import Store

    d = ROOT / f"{arm}-{rep}"
    repo = make_repo(d / "repo")
    cfgp = repo / CFG[arm]
    text = cfgp.read_text().replace("  name: attn-gpu\n", f"  name: attn-{arm}-{rep}\n  state_dir: {STATE}\n", 1)
    if mock:  # plumbing smoke test only: no agents, every candidate is a no-op change
        import re
        text = re.sub(r"harnesses:\n.*?(?=agents:)", MOCK, text, flags=re.S)
        text = text.replace("reviewer_pool: [rev, coord]", "reviewer_pool: [mock]")
    cfgp.write_text(text)  # protected path; committed below so the run's baseline includes it
    git(repo, "-c", "user.name=researchloop", "-c", "user.email=rl@localhost", "commit", "-qam", "study paths")
    cfg = load_config(cfgp)
    store = Store(cfg.state_dir / "state.db")
    rid = ResearchLoop.create_run(cfg, store)
    (d / "run.json").write_text(json.dumps({"arm": arm, "rep": rep, "run_id": rid, "repo": str(repo),
                                            "config": str(cfgp), "started": time.time()}))
    print(f"[{arm}-{rep}] run {rid}", flush=True)
    status = ResearchLoop(cfg, store, build_adapters(cfg), Scheduler(store, cfg)).drive(rid)
    info = json.loads((d / "run.json").read_text())
    info.update(status=status, finished=time.time())
    (d / "run.json").write_text(json.dumps(info))
    (d / "report.md").write_text(render_report(store, rid))
    print(f"[{arm}-{rep}] {status}", flush=True)


def resume_loop(arm: str, rep: int, decision: str | None, note: str) -> None:
    """Resume a paused loop run, optionally with a human decision (counted as a human intervention)."""
    from researchloop.adapters.registry import build_adapters
    from researchloop.config import load_config
    from researchloop.core.loop import ResearchLoop
    from researchloop.core.state import Decision
    from researchloop.report import render_report
    from researchloop.scheduler.queue import Scheduler
    from researchloop.storage.sqlite import Store

    d = ROOT / f"{arm}-{rep}"
    info = json.loads((d / "run.json").read_text())
    cfg = load_config(Path(info["config"]))
    store = Store(cfg.state_dir / "state.db")
    loop = ResearchLoop(cfg, store, build_adapters(cfg), Scheduler(store, cfg))
    info.setdefault("human_decisions", []).append({"decision": decision, "note": note, "at": time.time()})
    (d / "run.json").write_text(json.dumps(info))
    if decision:
        loop.human_decide(info["run_id"], Decision(decision), note)
    print(f"[{arm}-{rep}] resumed ({decision})", flush=True)
    status = loop.drive(info["run_id"])
    info = json.loads((d / "run.json").read_text())
    info.update(status=status, finished=time.time())
    (d / "run.json").write_text(json.dumps(info))
    (d / "report.md").write_text(render_report(store, info["run_id"]))
    print(f"[{arm}-{rep}] {status}", flush=True)


# ------------------------------------------------------------------------------------ single agent
SINGLE_PROMPT = """You are optimizing GPU code on your own, with no other tools or reviewers.

Goal: reduce `seconds_per_step` of `kernel.forward` in `kernel.py` (a causal multi-head self-attention
block). Hard requirements, checked later by an independent harness on other inputs and shapes:
- the output must stay float32 with the same shape and semantics;
- `max_rel_error` against the float64 reference must stay <= 2e-3;
- never edit anything under `bench/` (benchmark and correctness check are fixed).

How to measure (the GPU is already selected for you through CUDA_VISIBLE_DEVICES):
  echo '{params}' > /tmp/rl_single_{rep}_params.json
  RL_PARAMS_FILE=/tmp/rl_single_{rep}_params.json RL_METRICS_FILE=/tmp/rl_single_{rep}_metrics.json {py} bench/bench.py
  {py} bench/check.py        # quick correctness check on small shapes

Budget: at most {attempts} optimization attempts (one idea each), at most {bench_runs} benchmark runs in total,
and about {minutes} minutes. Work in this git repository on the current branch. Commit each improvement
you decide to keep (`git add -A && git commit -m ...`); revert attempts you reject. When you are done,
HEAD must be the best version you found, and the working tree must be clean. Do not push or switch
branches.

Finally write the result file described below with: status ("done" or "failed"), the full commit SHA of
HEAD, the number of benchmark runs you used, and one line per attempt (idea, measured time, kept or not).
"""


def run_single(rep: int, attempts: int = 6, bench_runs: int = 24, minutes: int = 60) -> None:
    from researchloop.adapters.acp import AcpAdapter
    from researchloop.adapters.base import AgentTask
    from researchloop.config import load_config

    d = ROOT / f"single-{rep}"
    repo = make_repo(d / "repo")
    base = load_config(repo / CFG["linear"])
    h = base.harnesses[base.roles.engineer.harness]
    opts = dict(h.options)
    opts["env"] = {**(opts.get("env") or {}), "CUDA_VISIBLE_DEVICES": GPU_SINGLE}
    result = d / "result" / "result.json"
    result.parent.mkdir(parents=True)
    schema = {"type": "object", "required": ["status", "commit"], "properties": {
        "status": {"enum": ["done", "failed"]}, "commit": {"type": "string"},
        "bench_runs": {"type": "integer"}, "attempts": {"type": "array", "items": {"type": "string"}}}}
    prompt = SINGLE_PROMPT.format(params=json.dumps(FULL), rep=rep, py=PY, attempts=attempts,
                                  bench_runs=bench_runs, minutes=minutes)
    prompt += (f"\nResult file: `{result}`. Write exactly one JSON object matching this schema:\n"
               f"```json\n{json.dumps(schema, indent=2)}\n```\n")
    task = AgentTask(task_id=f"single-{rep}", run_id=f"single-{rep}", role="engineer", kind="implement",
                     prompt=prompt, output_schema=schema, cwd=str(repo), result_path=str(result),
                     timeout_s=minutes * 60 * 1.5, model=base.roles.engineer.model,
                     extra={"permissions": base.roles.engineer.permissions.model_dump(),
                            "result_dir": str(result.parent), "read_roots": ["/tmp"]})
    t0 = time.time()
    print(f"[single-{rep}] started", flush=True)
    r = AcpAdapter(f"single-{rep}", opts).run_task(task, lambda e: None)
    info = {"arm": "single", "rep": rep, "repo": str(repo), "status": str(r.status), "error": r.error,
            "wall_s": time.time() - t0, "usage": r.usage.model_dump() if r.usage else None,
            "head": git(repo, "rev-parse", "HEAD"), "baseline": git(repo, "rev-list", "--max-parents=0", "HEAD"),
            "dirty": bool(git(repo, "status", "--porcelain")),
            "touched_bench": bool(git(repo, "diff", "--name-only", git(repo, "rev-list", "--max-parents=0", "HEAD"),
                                      "HEAD", "--", "bench")),
            "result": json.loads(result.read_text()) if result.exists() else None,
            "external": {k: r.external.get(k) for k in ("transcript", "stop_reason", "tool_calls", "unmediated_in_scope")}}
    (d / "run.json").write_text(json.dumps(info, indent=2, default=str))
    print(f"[single-{rep}] {r.status} in {info['wall_s']:.0f}s", flush=True)


# ------------------------------------------------------------------------------------ oracle
WARM = r"""
import os, runpy, sys
src, script = sys.argv[1], sys.argv[2]
os.chdir(src)
sys.path.insert(0, src)
import torch  # noqa: F401  (import only: no CUDA work before the go signal)
try:
    import kernel  # noqa: F401
except Exception:
    pass  # the harness re-imports and reports the failure itself
sys.stdout.write("cuda_initialized=%d\n" % int(torch.cuda.is_initialized()))
sys.stdout.flush()
sys.stdin.readline()  # go: the GPU is ours now
sys.argv = [script]
runpy.run_path(script, run_name="__main__")
"""


class _Job:
    """One benchmark process, pre-imported while the previous one measures (pure overhead hiding: the GPU
    work of consecutive jobs never overlaps; a candidate that touches CUDA at import runs cold instead)."""

    def __init__(self, src: Path, params: dict, script: str, tag: str):
        self.src, self.script = src, script
        self.pf, self.mf = src / f".oracle_params_{tag}.json", src / f".oracle_metrics_{tag}.json"
        self.pf.write_text(json.dumps(params))
        self.mf.unlink(missing_ok=True)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ORACLE_GPU, "RL_PARAMS_FILE": str(self.pf), "RL_METRICS_FILE": str(self.mf)}
        self.p = subprocess.Popen([PY, "-c", WARM, str(src), str(EXAMPLE / script)], cwd=src, env=env, text=True,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.warm_ok: bool | None = None

    def ready(self) -> bool:
        line = self.p.stdout.readline()
        self.warm_ok = line.strip() == "cuda_initialized=0"
        return self.warm_ok

    def run(self) -> dict:
        try:
            self.p.stdin.write("go\n")
            self.p.stdin.flush()
        except BrokenPipeError:
            pass
        _, err = self.p.communicate(timeout=600)
        if self.p.returncode != 0 or (self.script.endswith("bench.py") and not self.mf.exists()):
            return {"failed": True, "stderr": err[-2000:]}
        return json.loads(self.mf.read_text()) if self.script.endswith("bench.py") else {"ok": True}

    def kill(self) -> None:
        if self.p.poll() is None:
            self.p.kill()
            self.p.wait()


def _probe_cold(src: Path) -> bool:
    """True when importing this candidate touches CUDA (checked alone, with nothing else on the GPU):
    such a candidate is never pre-imported next to a running measurement."""
    if str(src) not in _PROBED:
        j = _Job(src, FULL, "bench/bench.py", tag="probe")
        if not j.ready():
            _COLD.add(str(src))
        j.kill()
        _PROBED.add(str(src))
    return str(src) in _COLD


def _run_jobs(specs: list[tuple[Path, dict, str]]) -> list[dict]:
    """Run benchmark processes strictly one after another on the GPU, pre-importing the next one."""
    for src in {s[0] for s in specs}:
        _probe_cold(src)
    out: list[dict] = []
    nxt: _Job | None = None
    for i, spec in enumerate(specs):
        cur = nxt if nxt is not None else _Job(*spec, tag=str(i))
        cur.ready()
        nxt = None
        if i + 1 < len(specs) and str(specs[i + 1][0]) not in _COLD:
            nxt = _Job(*specs[i + 1], tag=str(i + 1))  # imports while cur measures
        out.append(cur.run())
    return out


_COLD: set[str] = set()
_PROBED: set[str] = set()


def _bench(src: Path, params: dict, script: str = "bench/bench.py") -> dict:
    return _run_jobs([(src, params, script)])[0]


def code_key(repo: str, commit: str) -> str:
    """Identity of a candidate's code: its git tree minus the per-run config files (project name and state
    path differ between runs), so identical kernels from different runs are measured once."""
    import hashlib

    lines = [ln for ln in git(Path(repo), "ls-tree", "-r", commit).splitlines()
             if not ln.split("\t", 1)[1].startswith("researchloop")]
    return hashlib.sha1("\n".join(lines).encode()).hexdigest()


def collect_candidates() -> dict:
    """Every distinct tree the study produced: loop candidates and parents, single-agent final heads."""
    from researchloop.storage.sqlite import Store

    store = Store(STATE / "state.db")
    trees: dict[str, dict] = {}

    def add(repo: str, commit: str | None, who: str) -> str | None:
        if not commit:
            return None
        tree = code_key(repo, commit)
        t = trees.setdefault(tree, {"repo": repo, "commit": commit, "seen": []})
        t["seen"].append(who)
        return tree

    runs = []
    for f in sorted(ROOT.glob("*/run.json")):
        info = json.loads(f.read_text())
        if info["arm"] == "single":
            info["baseline_tree"] = add(info["repo"], info["baseline"], f"single-{info['rep']}:baseline")
            info["head_tree"] = add(info["repo"], info["head"], f"single-{info['rep']}:head")
            runs.append(info)
            continue
        r = store.one("SELECT * FROM runs WHERE run_id=?", info["run_id"])
        info["baseline_tree"] = add(info["repo"], r["baseline_commit"], f"{info['arm']}-{info['rep']}:baseline")
        info["best_tree"] = add(info["repo"], r["best_commit"], f"{info['arm']}-{info['rep']}:best")
        its = []
        for it in store.all("SELECT * FROM iterations WHERE run_id=? ORDER BY idx", info["run_id"]):
            its.append({"idx": it["idx"], "decision": it["decision"],
                        "parent_tree": add(info["repo"], it["parent_commit"], f"{info['arm']}-{info['rep']}:p{it['idx']}"),
                        "cand_tree": add(info["repo"], it["candidate_commit"], f"{info['arm']}-{info['rep']}:c{it['idx']}")})
        info["iterations"] = its
        runs.append(info)
    return {"runs": runs, "trees": trees}


def oracle(pairs: int = ORACLE_PAIRS) -> None:
    out = ROOT / "oracle.json"
    data = collect_candidates()
    prev = json.loads(out.read_text())["trees"] if out.exists() else {}
    src_root = ROOT / "oracle-src"
    base_trees = {r["baseline_tree"] for r in data["runs"]}
    assert len(base_trees) == 1, f"baselines differ in code: {base_trees}"

    def checkout(tree: str) -> Path:
        dst = src_root / tree
        if not dst.exists():
            dst.mkdir(parents=True)
            t = data["trees"][tree]
            arch = subprocess.run(["git", "-C", t["repo"], "archive", t["commit"]], check=True, capture_output=True)
            subprocess.run(["tar", "-x", "-C", str(dst)], input=arch.stdout, check=True)
        return dst

    base = checkout(next(iter(base_trees)))
    results = {}
    for tree, t in data["trees"].items():
        if tree in base_trees:
            continue
        if tree in prev and prev[tree].get("pairs") == pairs:
            results[tree] = prev[tree]
            continue
        src = checkout(tree)
        logr, base_s, cand_s, fail = [], [], [], None
        specs, keys = [], []
        for i in range(pairs):  # ABBA: order alternates every pair
            order = [(base, "b"), (src, "c")] if i % 2 == 0 else [(src, "c"), (base, "b")]
            for path, k in order:
                specs.append((path, FULL, "bench/bench.py"))
                keys.append((i, k))
        specs += [(src, HELDOUT_INPUT, "bench/bench.py"), (src, {}, "bench/check.py")]
        res = _run_jobs(specs)
        m = {}
        for (i, k), r in zip(keys, res[:-2]):
            m.setdefault(i, {})[k] = r
        for i in range(pairs):
            if m[i]["c"].get("failed") or m[i]["b"].get("failed"):
                fail = m[i]["c"].get("stderr") or m[i]["b"].get("stderr")
                break
            base_s.append(m[i]["b"]["seconds_per_step"])
            cand_s.append(m[i]["c"]["seconds_per_step"])
            logr.append(math.log(m[i]["c"]["seconds_per_step"] / m[i]["b"]["seconds_per_step"]))
        gen, chk = res[-2], res[-1]
        if not fail:
            m = {"c": m[pairs - 1]["c"]}
        rec: dict = {"seen": t["seen"], "pairs": pairs, "failed": fail}
        if not fail:
            last = m["c"]
            mu = statistics.mean(logr)
            se = statistics.stdev(logr) / math.sqrt(len(logr))
            rec.update(log_ratio=mu, log_ratio_se=se, base_s=base_s, cand_s=cand_s,
                       err=last["max_rel_error"], dtype_ok=last["output_dtype_float32"], correct=last["correctness_passed"],
                       heldout_err=None if gen.get("failed") else gen["max_rel_error"],
                       heldout_ok=(not gen.get("failed")) and gen["correctness_passed"] and gen["output_dtype_float32"]
                       and gen["max_rel_error"] <= ERR_MAX,
                       check_ok=not chk.get("failed"))
            rec["valid"] = bool(rec["correct"] and rec["dtype_ok"] and rec["err"] <= ERR_MAX and rec["heldout_ok"]
                                and rec["check_ok"])
        results[tree] = rec
        print(f"{tree[:10]} {','.join(t['seen'])[:60]:60s} "
              + (f"FAILED" if fail else f"x{math.exp(-rec['log_ratio']):6.2f} valid={rec['valid']}"), flush=True)
        out.write_text(json.dumps({"trees": results, "base_tree": next(iter(base_trees))}, indent=2))
    out.write_text(json.dumps({"trees": results, "base_tree": next(iter(base_trees))}, indent=2))


# ------------------------------------------------------------------------------------ analysis
def engineering_checks(store, rid: str, arm: str, run) -> dict:
    """Pre-registered check E for one loop run."""
    from researchloop.config import Config
    from researchloop.evidence.replay import replay

    cfg = Config.model_validate(json.loads(run["config_json"]))
    out: dict = {}
    devs = set()
    for e in store.all("SELECT result_json FROM experiments WHERE run_id=? AND gpus_requested>0", rid):
        if e["result_json"]:
            devs.update(json.loads(e["result_json"]).get("gpu_uuids") or [])
    out["devices"] = sorted(devs)
    out["all_on_a2000"] = devs <= {A2000}
    b = cfg.budget
    out["within_budget"] = (run["gpu_seconds"] <= (b.max_gpu_seconds or float("inf")) * 1.0 + 60
                            and run["agent_calls"] <= (b.max_agent_calls or 10**9))
    viol = store.all("SELECT iteration_id FROM events WHERE run_id=? AND type='protected_path_violation'", rid)
    acc = {i["iteration_id"] for i in store.all("SELECT iteration_id FROM iterations WHERE run_id=? AND decision='ACCEPT'", rid)}
    out["protected_violation_accepted"] = any(v["iteration_id"] in acc for v in viol)
    if arm == "adaptive":
        bad = []
        for it in store.all("SELECT iteration_id, evidence_json FROM iterations WHERE run_id=? AND decision='ACCEPT'", rid):
            ev = json.loads(it["evidence_json"] or "{}")
            paired = ev.get("paired") or {}
            refs = [o for o in ev.get("observations") or [] if o.get("arm") == "ref" and o.get("fidelity") == 4]
            if paired.get("verdict") != "accept" or not refs:
                bad.append(it["iteration_id"])
        out["accepts_without_confirmed_paired_verdict"] = bad
        rep = replay(store, rid, cfg.evidence)
        out["replay_agreement"] = rep["agreement"]
        out["replay_decisions"] = rep["decisions"]
    out["pass"] = bool(out["all_on_a2000"] and out["within_budget"] and not out["protected_violation_accepted"]
                       and not out.get("accepts_without_confirmed_paired_verdict")
                       and out.get("replay_agreement", 1.0) in (None, 1.0))
    return out


def analyze(outdir: Path) -> None:
    from researchloop.storage.sqlite import Store

    store = Store(STATE / "state.db")
    data = collect_candidates()
    orc = json.loads((ROOT / "oracle.json").read_text())["trees"]
    base_trees = {r["baseline_tree"] for r in data["runs"]}

    def est(tree):  # (log time ratio vs baseline, its standard error); None = failed/unknown
        if tree in base_trees:
            return 0.0, 0.0
        o = orc.get(tree)
        return None if (o is None or o.get("failed")) else (o["log_ratio"], o["log_ratio_se"])

    def valid(tree):
        return tree in base_trees or bool(orc.get(tree, {}).get("valid"))

    def improvement(parent, cand):
        """% time reduction of cand vs parent with a 95% interval (normal approx. on the log ratio)."""
        p, c = est(parent), est(cand)
        if p is None or c is None:
            return None
        d, se = c[0] - p[0], math.hypot(c[1], p[1])
        return {"pct": (1 - math.exp(d)) * 100, "lo": (1 - math.exp(d + 1.96 * se)) * 100,
                "hi": (1 - math.exp(d - 1.96 * se)) * 100}

    rows = []
    for r in data["runs"]:
        row = {"arm": r["arm"], "rep": r["rep"]}
        final = r["head_tree"] if r["arm"] == "single" else (r["best_tree"] or r["baseline_tree"])
        row["final_valid"] = valid(final)
        e = est(final)
        row["speedup"] = math.exp(-e[0]) if (row["final_valid"] and e is not None) else 1.0
        if r["arm"] == "single":
            u = r.get("usage") or {}
            row.update(tokens=(u.get("input_tokens") or 0) + (u.get("output_tokens") or 0), wall_s=r["wall_s"],
                       bench_runs=(r.get("result") or {}).get("bench_runs"), status=r["status"],
                       touched_bench=r["touched_bench"])
            rows.append(row)
            continue
        rid = r["run_id"]
        run = store.one("SELECT * FROM runs WHERE run_id=?", rid)
        n = {k: 0 for k in ("candidates", "accepted", "bad_accepts", "regressions_accepted", "bugs_accepted",
                            "missed_good", "undetermined", "correct")}
        best = r["baseline_tree"]  # the stored best at the time of each decision (pre-registered reference);
        # an iteration's parent_commit differs from it after a REVISE (the revision builds on the candidate)
        for it in r["iterations"]:
            if not it["cand_tree"]:
                continue
            n["candidates"] += 1
            it["best_tree_at_time"] = best
            imp = improvement(best, it["cand_tree"])
            ok = valid(it["cand_tree"])
            accepted = it["decision"] == "ACCEPT"
            it.update(true_improvement=imp, valid=ok, accepted=accepted)
            # pre-registered classes (PREREGISTRATION-3.md): decided only when the oracle interval is clear
            good = ok and imp is not None and imp["lo"] > MIN_EFFECT
            bad = (not ok) or imp is None or imp["hi"] < MIN_EFFECT
            if accepted:
                n["accepted"] += 1
                n["bad_accepts"] += int(bad)
                n["regressions_accepted"] += int((not ok) or imp is None or imp["hi"] < 0)
                n["bugs_accepted"] += int(not ok)
            else:
                n["missed_good"] += int(good)
            if good or bad:
                n["correct"] += int(accepted == good)
            else:
                n["undetermined"] += 1
            it["oracle_class"] = "good" if good else "bad" if bad else "undetermined"
            if accepted:
                best = it["cand_tree"]
        decided = n["candidates"] - n["undetermined"]
        row.update(n, decision_accuracy=n["correct"] / decided if decided else None)
        tasks = store.all("SELECT role, harness, status, usage_json FROM agent_tasks WHERE run_id=?", rid)

        def tok(rows_):
            n = 0
            for t in rows_:
                u = json.loads(t["usage_json"] or "{}")
                n += (u.get("input_tokens") or 0) + (u.get("output_tokens") or 0)
            return n
        reviews = [t for t in tasks if t["role"] == "reviewer"]
        exps = store.one("SELECT COUNT(*) n FROM experiments WHERE run_id=? AND kind='benchmark'", rid)["n"]
        human = store.one("SELECT COUNT(*) n FROM events WHERE run_id=? AND type IN ('run_blocked','run_paused')", rid)["n"]
        row.update(status=run["status"], stop_reason=run["stop_reason"], iterations=len(r["iterations"]),
                   gpu_s=run["gpu_seconds"], benchmark_runs=exps, agent_calls=run["agent_calls"],
                   tokens=tok(tasks), review_tokens=tok(reviews), reviews=len(reviews),
                   review_harnesses=sorted({t["harness"] for t in reviews}),
                   human_interventions=human, wall_s=(r.get("finished") or time.time()) - r["started"])
        row["engineering"] = engineering_checks(store, rid, r["arm"], run)
        rows.append(row)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "analysis.json").write_text(json.dumps({"rows": rows, "runs": data["runs"]}, indent=2, default=str))
    md = verdict(rows, data["runs"], orc)
    (outdir / "verdict.md").write_text(md)
    print(md)


def verdict(rows: list[dict], runs: list[dict], orc: dict) -> str:
    """Pre-registered tests and acceptance rule (PREREGISTRATION-3.md), computed mechanically."""
    by = {a: [r for r in rows if r["arm"] == a] for a in ("linear", "adaptive", "single")}
    lin, ada = by["linear"], by["adaptive"]
    s = lambda rs, k: sum(r[k] for r in rs)  # noqa: E731
    gm = lambda rs: math.exp(statistics.mean(math.log(r["speedup"]) for r in rs))  # noqa: E731
    ratio = gm(ada) / gm(lin)
    h1 = s(ada, "bad_accepts") <= s(lin, "bad_accepts") and s(ada, "bugs_accepted") == 0
    h2_ni, h2_sup = ratio >= 0.95, ratio >= 1.05
    gpc = lambda rs: s(rs, "gpu_s") / max(1, s(rs, "candidates"))  # noqa: E731
    h3 = gpc(ada) > gpc(lin)
    indep = all(set(r["review_harnesses"]) <= {"rev", "coord"} for r in ada) and s(ada, "reviews") >= 1
    h4 = indep and s(ada, "review_tokens") <= s(lin, "review_tokens")
    e = all(r["engineering"]["pass"] for r in lin + ada)
    strictly_fewer = s(ada, "bad_accepts") < s(lin, "bad_accepts")
    if not (e and h1):
        outcome = "FAILS (E or H1 failed): Phase 2 not accepted on this task"
    elif (strictly_fewer and h2_ni) or h2_sup:
        outcome = "OUTPERFORMS the fixed loop"
    elif h3:
        outcome = "SPECIFIC LIMIT DEMONSTRATED"
    else:
        outcome = "neither 'outperforms' nor 'limit' (H3 failed): not covered by the rule; reported as is"
    yn = lambda b: "**pass**" if b else "**fail**"  # noqa: E731
    out = ["# Round 3 verdict (computed by scripts/phase2_real_heldout.py analyze)", "",
           "| Run | Final speedup | Candidates | Accepted | Bad accepts | Regressions | Invalid accepted | Missed good | "
           "Undetermined | Decision accuracy | GPU-s | Bench runs | Tokens | Reviews | Engineering |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in lin + ada:
        acc = "-" if r["decision_accuracy"] is None else f"{r['decision_accuracy']:.0%}"
        out.append(f"| {r['arm']}-{r['rep']} | {r['speedup']:.2f}× | {r['candidates']} | {r['accepted']} | {r['bad_accepts']} | "
                   f"{r['regressions_accepted']} | {r['bugs_accepted']} | {r['missed_good']} | {r['undetermined']} | {acc} | "
                   f"{r['gpu_s']:.1f} | {r['benchmark_runs']} | {r['tokens'] / 1000:.0f}k | {r['reviews']} | "
                   f"{'pass' if r['engineering']['pass'] else 'FAIL'} |")
    for r in by["single"]:
        out.append(f"| single-{r['rep']} | {r['speedup']:.2f}× (valid={r['final_valid']}) | – | – | – | – | – | – | – | – | – | "
                   f"{r.get('bench_runs')} (own GPU) | {r['tokens'] / 1000:.0f}k | – | – |")
    out += ["", "| Test | Value | Result |", "|---|---|---|",
            f"| H1 reliability | bad accepts adaptive {s(ada, 'bad_accepts')} vs linear {s(lin, 'bad_accepts')}; "
            f"invalid accepted by adaptive {s(ada, 'bugs_accepted')} | {yn(h1)} |",
            f"| H2 gain | geometric-mean speedup adaptive {gm(ada):.2f}× / linear {gm(lin):.2f}× = {ratio:.3f} | "
            f"non-inferior {yn(h2_ni)}, superior {yn(h2_sup)} |",
            f"| H3 cost | GPU-s per candidate adaptive {gpc(ada):.1f} vs linear {gpc(lin):.1f} | {yn(h3)} |",
            f"| H4 review | adaptive reviews {s(ada, 'reviews')} (independent harnesses only: {indep}); review tokens "
            f"adaptive {s(ada, 'review_tokens') / 1000:.0f}k vs linear {s(lin, 'review_tokens') / 1000:.0f}k | {yn(h4)} |",
            f"| E engineering | " + "; ".join(f"{r['arm']}-{r['rep']}: {r['engineering'].get('replay_agreement', 'n/a')} replay, "
                                             f"unconfirmed accepts {r['engineering'].get('accepts_without_confirmed_paired_verdict', '-')}"
                                             for r in ada) + f" | {yn(e)} |",
            "", f"**Acceptance rule outcome: {outcome}.**", "",
            "Decision accuracy and missed/bad counts use the oracle classes (interval-based; undetermined excluded).",
            "Single-agent final speedups are oracle-scored on the A2000; they are descriptive, not part of the rule."]
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("arm", choices=sorted(CFG))
    p.add_argument("rep", type=int)
    p.add_argument("--mock", action="store_true", help="plumbing smoke test with the mock harness")
    p = sub.add_parser("resume")
    p.add_argument("arm", choices=sorted(CFG))
    p.add_argument("rep", type=int)
    p.add_argument("--decision", default=None)
    p.add_argument("--note", default="")
    p = sub.add_parser("single")
    p.add_argument("rep", type=int)
    p = sub.add_parser("oracle")
    p.add_argument("--pairs", type=int, default=ORACLE_PAIRS)
    p = sub.add_parser("analyze")
    p.add_argument("--out", type=Path, default=Path("docs/phase2/real-heldout"))
    a = ap.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "run":
        run_loop(a.arm, a.rep, a.mock)
    elif a.cmd == "resume":
        resume_loop(a.arm, a.rep, a.decision, a.note)
    elif a.cmd == "single":
        run_single(a.rep)
    elif a.cmd == "oracle":
        oracle(a.pairs)
    else:
        analyze(a.out)


if __name__ == "__main__":
    sys.exit(main())
