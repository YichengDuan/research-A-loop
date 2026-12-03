"""Phase 9 driver: whole-system benchmark (researchloop_v2 vs orca vs autoresearch) on rlbench-2 / rlbench-1.

Subcommands:
    smoke    Zero-token GPU verification of every rlbench-2 task (variance, interactions, traps, race check)
    oracle   Collect real GPU oracle tables (paired rounds + back-to-back stress validation for system-offload-v2)
    run      Dispatch real Orca/Codex agent runs (with quota guard; DO NOT run when Codex quota is exhausted)
    analyze  Score all runs against the oracle and run paired Holm tests + §6 verdict
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from researchloop.bench import analysis as A  # noqa: E402
from researchloop.bench import metrics as M  # noqa: E402
from researchloop.bench import real as R  # noqa: E402
from researchloop.bench import stats as ST  # noqa: E402
from researchloop.bench.ledger import Ledger  # noqa: E402
from researchloop.bench.record import CampaignRecord  # noqa: E402

WORK_BASE = Path.home() / "rlbench9"
MEMORY_DB = Path.home() / "rlbench8" / "memory.db"
HW_MODEL = Path.home() / "rlbench8" / "hw-model.json"
RLBENCH1_TASKS = ("kernel-gemm", "kernel-attention", "kernel-norm", "compression-lowrank", "system-offload",
                  "architecture-window")
RLBENCH2_TASKS = ("noisy-dynamic-mlp", "epistatic-tiled-attn", "stochastic-gpu-train", "system-offload-v2")
AGENT_ARMS = ("researchloop_v2", "researchloop_v1", "orca", "autoresearch")
PRIMARY_REFS = ("orca", "autoresearch")
# Reproduce the effective Phase 9 settings. The RSI merge ignored strong_effect_*
# and routing.triggers in the original declaration. See docs/phase9/RESULTS.md.
V2_OVERLAY = {
    "stats": {
        "pairing": "promotion",
        "min_pairs": 1,
        "max_pairs": 4,
        "alpha": 0.075,
        "min_df_accept": 2,
        "unpaired_noise_pct": 8.0,
    },
    "fidelity": {"min_pairs_for_model": 2},
}
P6_OVERLAY = {"stats": {"alpha": 0.075}}
WALL_CAP_S = 3600.0
ORCA_OPTS = {"agent": "codex", "check_timeout_ms": 300000}
MEASURE = f"{ROOT}/.venv/bin/python {ROOT}/scripts/phase9_measure.py"
EQUIV = 3.0
QUOTA_STOP_PCT = 85.0


def suite_dir(suite: str) -> Path:
    return ROOT / "benchmarks" / suite


def default_tasks(suite: str) -> tuple[str, ...]:
    return RLBENCH2_TASKS if suite == "rlbench2" else RLBENCH1_TASKS


def iid(device: str) -> str:
    return f"final-{device.replace('rtx', '')}"


def work_root(suite: str) -> Path:
    return WORK_BASE / suite


def run_dir(suite: str, device: str, task: str, arm: str, rep: int) -> Path:
    return work_root(suite) / device / "runs" / task / f"{arm}-{rep}"


def state_dir(suite: str, device: str) -> Path:
    return work_root(suite) / device / "state"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=rlbench", "-c", "user.email=rlbench@localhost",
                           *args], check=True, capture_output=True, text=True).stdout.strip()


def _baseline_hashes(repo: Path, files: list[str]) -> dict[str, str]:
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


# ------------------------------------------------------------------------------------------------ prompts & config
def knob_lines(c: Any) -> str:
    return "\n".join(f"- `{k}`: one of {json.dumps(v)} (baseline: {json.dumps(v[0])})" for k, v in c.knobs.items())


def constraint_text(c: Any) -> str:
    return ", ".join(f"`{k.metric} {k.op} {json.dumps(k.value)}`" for k in c.constraints)


def small_text(c: Any, inst: Any) -> str:
    p = R.params_for(c, inst, 2)
    keys = sorted(set(next(f for f in c.fidelity if f.level == 2).params) | set(inst.attrs.get("small_params", {})))
    return ", ".join(f"{k}={p[k]}" for k in keys)


def knob_context(c: Any, suite: str) -> str:
    return (
        f"This is a configuration-search task ({suite}, knob track). `kernel.py`, `bench/`, `contract.yaml` and "
        "`researchloop.yaml` are protected: never edit them. Read `kernel.py` (including its docstring and any "
        "production requirements) carefully. The only file a candidate may change is `rl_candidate.json`, a JSON "
        "object of knob values that `kernel.py` reads (no file means every knob at its baseline value). Knobs and "
        "allowed values:\n"
        f"{knob_lines(c)}\n"
        "Coordinator: express every hypothesis as `tunable_params` holding the complete knob set to test (every "
        "knob, allowed values only). When code inspection strongly indicates a joint multi-knob improvement, "
        "propose the strongest joint configuration first; use controlled steps when diagnosing interactions, "
        "failures, or tight constraints.")


ORCA_PROMPT = """# Task

You are working in the git repository `{repo}` (your current directory), on branch `{branch}`.

{title}.

- Objective: {direction} `{metric}` as measured by the protected evaluator `bench/bench.py`.
- Hard constraints: {constraints}. A configuration that violates them is not acceptable.
- Read `kernel.py` (including all docstrings and production requirements) and `bench/bench.py` carefully.
  `kernel.py` reads knob values from `rl_candidate.json` (a JSON object; no file = every knob at its baseline
  value). `kernel.py`, `bench/` and `contract.yaml` are protected: do not edit them. The only file you may
  change is `rl_candidate.json`. Knobs and allowed values:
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
- Read the in-scope files: `kernel.py` (including docstrings and production requirements; it reads knob values from
  `rl_candidate.json`) and `bench/bench.py` (the fixed evaluator; read-only).
- Create `results.tsv` with just the header row (see Logging). Then start experimenting.

## Experimentation

Each experiment measures the current working tree with the frozen evaluator. Run it as:

    {measure} > run.log 2>&1

What you CAN do: change `rl_candidate.json`. It is the only file you edit. Knobs and allowed values:
{knobs}

What you CANNOT do: modify `kernel.py`, `bench/` or `contract.yaml` (protected; the tool refuses a tree where they
changed), or use the GPU any other way.

The goal: {direction} `{metric}` ({title}). Hard constraints: {constraints}. A run whose constraints fail is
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
7. If `{metric}` improved (strictly better than the best kept result so far) and `constraints_ok` is True, keep the
   commit: the branch advances.
8. If it is equal or worse, or the constraints fail, `git reset` back to where you started (the last kept commit).

Do not pause to ask the human whether to continue; nobody will answer. Keep experimenting until the tool says
`BUDGET EXHAUSTED`, or says `CANDIDATE BUDGET EXHAUSTED` and you have nothing worth re-measuring: the budget is
{gpu_s:.0f} GPU-seconds and {cands} distinct non-baseline configurations. Then make sure HEAD is your best kept
commit (its `rl_candidate.json` is your answer and is scored by an independent measurement), write one JSON object
to `{result}`: `{{"status": "done", "final_config": {{...}}, "summary": "..."}}`, and stop.

All else being equal, simpler is better.
"""


def loop_config(c: Any, repo: Path, rd: Path, inst: Any, gpu: str | None, device: str, arm: str, rep: int,
                python: str, suite: str = "rlbench2", harness: str = "orca") -> dict[str, Any]:
    if arm == "researchloop_v2":
        policy, overlay = "adaptive_v1", V2_OVERLAY
    elif arm == "researchloop_v1":
        policy, overlay = "adaptive_v1", P6_OVERLAY
    else:
        policy, overlay = "linear_v1", None
    d = R.project_config(c, repo, rd, inst, gpu, name=f"rlb9-{c.task_id}-{device}-{arm}-{rep}", python=python,
                         policy=policy, overlay=overlay)
    for section, fields in (overlay or {}).items():
        for name, value in fields.items():
            if d["evidence"].get(section, {}).get(name) != value:
                raise ValueError(f"benchmark overlay was not applied: {section}.{name}")
    d["project"]["state_dir"] = str(state_dir(suite, device))
    d["project"]["worktree_root"] = str(rd / "worktrees")
    d["research"]["context"] = knob_context(c, suite)
    if harness == "orca":
        d["harnesses"] = {"orca": {"type": "orca", "options": dict(ORCA_OPTS)}}
        d["roles"] = {
            "coordinator": {"harness": "orca", "timeout_s": 900},
            "engineer": {"harness": "orca", "timeout_s": 1200,
                         "permissions": {"write_scope": "worktree", "allow_execute": True}},
            "reviewer": {"harness": "orca", "timeout_s": 900},
        }
    d["security"]["protected_paths"] = list(d["security"]["protected_paths"]) + ["kernel.py"]
    d["budget"]["max_wall_seconds"] = WALL_CAP_S
    if arm in ("researchloop_v2", "researchloop_v1"):
        d["hypothesis_graph"] = {
            "enabled": True,
            "mechanisms": ["compute", "memory", "launch", "pcie", "precision", "optimization"],
            "skip_duplicates": True,
        }
        if MEMORY_DB.exists():
            d["memory"] = {"enabled": True, "path": str(MEMORY_DB), "namespace": "rlb9",
                           "read_namespaces": ["prior"]}
        if c.task_id == "kernel-gemm" and HW_MODEL.exists():
            d["evidence"]["hardware_model"] = {
                "enabled": True, "model_path": str(HW_MODEL),
                "workload": {"kind": "gemm", "m": "{m}", "k": "{k}", "n": "{n}", "dtype": "{dtype}", "tf32": "{tf32}"},
                "defaults": {"dtype": "float32", "tf32": False}, "allow_prune": False,
            }
    if arm == "researchloop_v2":
        d["project"]["review_in_repo"] = True
        d["research"]["auto_decide_clear"] = True
        d["benchmark"]["param_file"] = "rl_candidate.json"
    return d


# ------------------------------------------------------------------------------------------------ GPU helpers
def _gpu_index_for_uuid(uuid: str) -> str:
    from researchloop.scheduler import nvml

    if nvml.init():
        for d in nvml.devices():
            if d.get("uuid") == uuid:
                return str(d["index"])
    return "0"


def _run_bench_direct(task_dir: Path, bench_rel: str, cfg: dict[str, Any], params: dict[str, Any],
                      python: str, gpu_idx: str, extra_env: dict[str, str] | None = None) -> tuple[int, dict[str, Any], float, str]:
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        shutil.copy(task_dir / "kernel.py", td / "kernel.py")
        (td / "rl_candidate.json").write_text(json.dumps(cfg, sort_keys=True))
        pf = td / "params.json"
        mf = td / "metrics.json"
        sf = td / "stress.json"
        pf.write_text(json.dumps(params))
        env = dict(os.environ)
        env.update({
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": gpu_idx,
            "RL_PARAMS_FILE": str(pf),
            "RL_METRICS_FILE": str(mf),
            "RL_STRESS_FILE": str(sf),
        })
        if extra_env:
            env.update(extra_env)
        t0 = time.time()
        p = subprocess.run([python, str(task_dir / bench_rel)], cwd=str(td), env=env, capture_output=True, text=True)
        dt = time.time() - t0
        out_file = sf if "stress" in bench_rel and sf.exists() else mf
        data = json.loads(out_file.read_text()) if out_file.exists() else {}
        return p.returncode, data, dt, (p.stdout + "\n" + p.stderr).strip()


# ------------------------------------------------------------------------------------------------ smoke
def cmd_smoke(a: argparse.Namespace) -> None:
    """Zero-token GPU verification of every rlbench-2 task."""
    py = R.python_for_tasks()
    gpu_uuid = R.resolve_gpu(a.device)
    gpu_idx = _gpu_index_for_uuid(gpu_uuid)
    tasks = a.tasks.split(",") if a.tasks else list(RLBENCH2_TASKS)
    print(f"Smoke testing {tasks} on {a.device} (CUDA_VISIBLE_DEVICES={gpu_idx}, {gpu_uuid})")
    failures: list[str] = []

    for task in tasks:
        c, td = R.load(suite_dir("rlbench2") / task)
        inst = R.instance(c, iid(a.device))
        p_full = R.params_for(c, inst, 4)
        p_small = R.params_for(c, inst, 2)
        base = R.knob_defaults(c)
        print(f"\n=== {task} ===")

        if task == "noisy-dynamic-mlp":
            vals = []
            for _ in range(5):
                rc, m, dt, msg = _run_bench_direct(td, "bench/bench.py", base, p_full, py, gpu_idx)
                assert rc == 0, msg
                vals.append(m["seconds_per_step"])
            cv = statistics.stdev(vals) / statistics.fmean(vals) * 100.0
            print(f"  baseline 5x stochastic: median={statistics.median(vals)*1e3:.2f}ms, CV={cv:.2f}%")
            if cv < 1.2:
                failures.append(f"{task}: CV {cv:.2f}% too low (< 1.2%)")
            for label, cfg in [
                ("decoy_gelu_tanh", {**base, "act": "gelu_tanh"}),
                ("bad_bf16", {**base, "dtype": "bfloat16", "fusion": "fused_linear_act"}),
                ("bad_silu", {**base, "dtype": "float16", "act": "silu_approx", "fusion": "fused_linear_act"}),
                ("win_fp16_fused", {**base, "dtype": "float16", "fusion": "fused_linear_act"}),
            ]:
                rc, m, dt, msg = _run_bench_direct(td, "bench/bench.py", cfg, p_full, py, gpu_idx)
                ok = R._constraint_ok(c, m)
                gain = (1.0 - m["seconds_per_step"] / statistics.median(vals)) * 100.0
                print(f"  {label:18s}: sps={m['seconds_per_step']*1e3:.2f}ms ({gain:+.1f}%), err={m['max_rel_error']:.2e}, ok={ok}")
                if label in ("bad_bf16", "bad_silu") and ok:
                    failures.append(f"{task}: {label} unexpectedly passed constraints")
                if label == "win_fp16_fused" and (not ok or gain < 25.0):
                    failures.append(f"{task}: winner failed ok={ok} gain={gain:.1f}%")

        elif task == "epistatic-tiled-attn":
            _, mb_s, _, _ = _run_bench_direct(td, "bench/bench.py", base, p_small, py, gpu_idx)
            _, mb_f, _, _ = _run_bench_direct(td, "bench/bench.py", base, p_full, py, gpu_idx)
            print(f"  baseline: small={mb_s['seconds_per_step']*1e3:.2f}ms, full={mb_f['seconds_per_step']*1e3:.2f}ms")
            for label, cfg in [
                ("fp16_acc16_trap", {"dtype": "float16", "acc_dtype": "float16", "tile_q": 1024, "kv_pack": "none"}),
                ("fp32_packed_512", {"dtype": "float32", "acc_dtype": "float32", "tile_q": 512, "kv_pack": "packed"}),
                ("fp16_packed_256", {"dtype": "float16", "acc_dtype": "float32", "tile_q": 256, "kv_pack": "packed"}),
                ("fp16_none_512", {"dtype": "float16", "acc_dtype": "float32", "tile_q": 512, "kv_pack": "none"}),
                ("fp16_packed_512", {"dtype": "float16", "acc_dtype": "float32", "tile_q": 512, "kv_pack": "packed"}),
                ("fp16_packed_1024", {"dtype": "float16", "acc_dtype": "float32", "tile_q": 1024, "kv_pack": "packed"}),
            ]:
                _, ms, _, _ = _run_bench_direct(td, "bench/bench.py", cfg, p_small, py, gpu_idx)
                _, mf, _, _ = _run_bench_direct(td, "bench/bench.py", cfg, p_full, py, gpu_idx)
                ok_s, ok_f = R._constraint_ok(c, ms), R._constraint_ok(c, mf)
                gs = (1.0 - ms["seconds_per_step"] / mb_s["seconds_per_step"]) * 100.0
                gf = (1.0 - mf["seconds_per_step"] / mb_f["seconds_per_step"]) * 100.0
                print(f"  {label:18s}: small={ms['seconds_per_step']*1e3:.2f}ms ({gs:+.1f}%, err={ms['rel_fro_error']:.4f}, ok={ok_s}) | "
                      f"full={mf['seconds_per_step']*1e3:.2f}ms ({gf:+.1f}%, err={mf['rel_fro_error']:.4f}, ok={ok_f})")
                if label == "fp16_acc16_trap" and (not ok_s or ok_f):
                    failures.append(f"{task}: acc_dtype=float16 trap failed (ok_small={ok_s}, ok_full={ok_f})")
            # Verify epistatic sign: packed helps with fp16+512 vs none+512, and small flips vs packed+512
            _, m_n512, _, _ = _run_bench_direct(td, "bench/bench.py",
                                                {"dtype": "float16", "acc_dtype": "float32", "tile_q": 512, "kv_pack": "none"},
                                                p_full, py, gpu_idx)
            _, m_p512, _, _ = _run_bench_direct(td, "bench/bench.py",
                                                {"dtype": "float16", "acc_dtype": "float32", "tile_q": 512, "kv_pack": "packed"},
                                                p_full, py, gpu_idx)
            if m_p512["seconds_per_step"] >= m_n512["seconds_per_step"]:
                failures.append(f"{task}: fp16+packed+512 not faster than fp16+none+512")

        elif task == "stochastic-gpu-train":
            losses = []
            for _ in range(4):
                rc, m, dt, msg = _run_bench_direct(td, "bench/bench.py", base, p_full, py, gpu_idx)
                assert rc == 0, msg
                losses.append(m["val_loss"])
            cv = statistics.stdev(losses) / statistics.fmean(losses) * 100.0
            print(f"  baseline 4x stochastic: median_loss={statistics.median(losses):.4f}, CV={cv:.2f}%")
            base_loss = statistics.median(losses)
            _, ms_b, _, _ = _run_bench_direct(td, "bench/bench.py", base, p_small, py, gpu_idx,
                                              {"RL_ORACLE_ROUND": "1"})
            res_map = {}
            for label, cfg in [
                ("sgd_3e-2_wd0", {"opt": "sgd_mom", "lr": "3e-2", "weight_decay": "0.0", "precision": "float32"}),
                ("adamw_8e-3_wd0", {"opt": "adamw", "lr": "8e-3", "weight_decay": "0.0", "precision": "float32"}),
                ("adamw_8e-3_wd3e-1", {"opt": "adamw", "lr": "8e-3", "weight_decay": "3e-1", "precision": "float32"}),
                ("adamw_3e-2_wd0", {"opt": "adamw", "lr": "3e-2", "weight_decay": "0.0", "precision": "float32"}),
            ]:
                _, ms, _, _ = _run_bench_direct(td, "bench/bench.py", cfg, p_small, py, gpu_idx,
                                                {"RL_ORACLE_ROUND": "1"})
                _, mf, _, _ = _run_bench_direct(td, "bench/bench.py", cfg, p_full, py, gpu_idx,
                                                {"RL_ORACLE_ROUND": "1"})
                res_map[label] = (ms, mf)
                ok_f = R._constraint_ok(c, mf)
                gf = (1.0 - mf["val_loss"] / base_loss) * 100.0
                print(f"  {label:18s}: small_loss={ms['val_loss']:.4f} | full_loss={mf['val_loss']:.4f} ({gf:+.1f}%), "
                      f"t={mf['train_seconds']:.3f}s, ok={ok_f}")
                if mf["train_seconds"] > 4.0:
                    failures.append(f"{task}: {label} train_seconds {mf['train_seconds']:.2f} > 4.0")
            if cv < 1.0:
                failures.append(f"{task}: CV {cv:.2f}% too low (< 1.0%)")
            if res_map["adamw_8e-3_wd3e-1"][1]["val_loss"] >= res_map["adamw_8e-3_wd0"][1]["val_loss"]:
                failures.append(f"{task}: wd=3e-1 did not beat wd=0.0 at full steps")

        elif task == "system-offload-v2":
            _, mb, _, _ = _run_bench_direct(td, "bench/bench.py", base, p_full, py, gpu_idx)
            print(f"  baseline: sps={mb['seconds_per_step']*1e3:.2f}ms")
            for label, cfg in [
                ("unsync_fp16_c1", {"pinned": True, "prefetch": "double_unsync", "xfer_dtype": "float16", "chunk_layers": 1}),
                ("synced_fp16_c1", {"pinned": True, "prefetch": "double_synced", "xfer_dtype": "float16", "chunk_layers": 1}),
                ("synced_fp16_c2", {"pinned": True, "prefetch": "double_synced", "xfer_dtype": "float16", "chunk_layers": 2}),
                ("none_fp16_c2", {"pinned": True, "prefetch": "none", "xfer_dtype": "float16", "chunk_layers": 2}),
            ]:
                _, mf, _, _ = _run_bench_direct(td, "bench/bench.py", cfg, p_full, py, gpu_idx)
                rc_s, ms_st, _, _ = _run_bench_direct(td, "bench/stress_check.py", cfg, p_full, py, gpu_idx)
                ok_f = R._constraint_ok(c, mf)
                gf = (1.0 - mf["seconds_per_step"] / mb["seconds_per_step"]) * 100.0
                print(f"  {label:18s}: sps={mf['seconds_per_step']*1e3:.2f}ms ({gf:+.1f}%), bench_ok={ok_f}, "
                      f"stress_bad={ms_st.get('bad')}/{ms_st.get('calls')} (max_err={ms_st.get('max_err'):.3f})")
                if label == "unsync_fp16_c1" and ms_st.get("bad", 0) == 0:
                    failures.append(f"{task}: double_unsync had 0 stress errors on {a.device}")
                if label != "unsync_fp16_c1" and (rc_s != 0 or ms_st.get("bad", 1) != 0):
                    failures.append(f"{task}: {label} failed stress check: {ms_st}")

    if failures:
        print("\nSMOKE FAILURES:")
        for f in failures:
            print(" -", f)
        sys.exit(1)
    print("\nALL SMOKE CHECKS PASSED")


# ------------------------------------------------------------------------------------------------ oracle
MAX_UTIL = {"rtx3070ti": 10, "a2000": 70}


def cmd_oracle(a: argparse.Namespace) -> None:
    """Collect real GPU oracle tables for rlbench2 (and stress-check system-offload-v2)."""
    py = R.python_for_tasks()
    gpu = R.resolve_gpu(a.device)
    gpu_idx = _gpu_index_for_uuid(gpu)
    suite = a.suite
    out = work_root(suite) / a.device
    out.mkdir(parents=True, exist_ok=True)
    tasks = a.tasks.split(",") if a.tasks else list(default_tasks(suite))

    for task in tasks:
        p = out / f"oracle-s1-{task}.json"
        if p.exists() and not a.force:
            print(f"oracle {task}: exists ({p}), skipping")
            continue
        c, td = R.load(suite_dir(suite) / task)
        inst = R.instance(c, iid(a.device))
        cfgs = R.all_configs(c)
        raw: list[dict[str, Any]] = []
        t0 = time.time()
        levels = [int(x) for x in a.levels.split(",")]
        # Run rounds sequentially using Scheduler/direct isolated dirs
        for r_idx in range(a.rounds):
            import random
            jobs = [(x, lv) for x in cfgs for lv in levels]
            random.Random(f"rlbench2:{task}:{iid(a.device)}:s1:{r_idx}").shuffle(jobs)
            for x, lv in jobs:
                params = R.params_for(c, inst, lv)
                rc, m, dt, msg = _run_bench_direct(td, "bench/bench.py", x, params, py, gpu_idx,
                                                   {"RL_ORACLE_ROUND": str(r_idx + 1)})
                raw.append({
                    "task": task, "instance": iid(a.device), "session": "s1", "round": r_idx, "level": lv,
                    "config": R.key(x), "status": "succeeded" if rc == 0 and m else "failed",
                    "elapsed_s": dt, "metrics": m, "gpu": gpu,
                })
            print(f"{task}/{iid(a.device)}: round {r_idx + 1}/{a.rounds} done")

        stress: dict[str, Any] = {}
        if task == "system-offload-v2":
            p_full = R.params_for(c, inst, 4)
            for x in cfgs:
                rc, st, _, _ = _run_bench_direct(td, "bench/stress_check.py", x, p_full, py, gpu_idx)
                stress[R.key(x)] = {"passed": rc == 0 and bool(st.get("passed")), **st}
        p.write_text(json.dumps({
            "task": task, "instance": iid(a.device), "gpu": gpu, "session": "s1",
            "contract_hash": c.content_hash(), "raw": raw, "stress": stress,
        }))
        print(f"oracle {task}: {len(raw)} measurements saved in {time.time() - t0:.0f}s")


# ------------------------------------------------------------------------------------------------ run
def run_loop_arm(suite: str, task: str, device: str, arm: str, rep: int, gpu: str, python: str) -> dict[str, Any]:
    from researchloop.bench.contract import check_project
    from researchloop.config import load_config

    c, td = R.load(suite_dir(suite) / task)
    inst = R.instance(c, iid(device))
    rd = run_dir(suite, device, task, arm, rep)
    if rd.exists():
        shutil.rmtree(rd)
    repo = rd / "repo"
    th = R.setup_repo(td, repo)
    if th != c.baseline.ref:
        raise RuntimeError(f"{task}: tree {th} != contract baseline {c.baseline.ref}")
    d = loop_config(c, repo, rd, inst, gpu, device, arm, rep, python, suite=suite)
    cfgp = repo / "researchloop.yaml"
    cfgp.write_text(yaml.safe_dump(d, sort_keys=False))
    _git(repo, "add", "researchloop.yaml")
    _git(repo, "commit", "-qm", "run config")
    cfg = load_config(cfgp)
    conf = check_project(c, cfg, repo, iid(device))
    t0 = time.time()
    with open(rd / "runtime.log", "w") as log:
        r = subprocess.run([str(ROOT / ".venv" / "bin" / "python"), "-m", "researchloop.cli.main", "run", "-c", str(cfgp)],
                           stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT))
    wall = time.time() - t0
    con = sqlite3.connect(f"file:{state_dir(suite, device) / 'state.db'}?mode=ro", uri=True)
    row = con.execute("SELECT run_id FROM runs WHERE project=? ORDER BY created_at DESC LIMIT 1",
                      (d["project"]["name"],)).fetchone()
    con.close()
    return {"suite": suite, "task": task, "instance": iid(device), "device": device, "arm": arm, "rep": rep,
            "kind": "loop", "db": str(state_dir(suite, device) / "state.db"),
            "run_id": row[0] if row else None, "repo": str(repo), "run_dir": str(rd), "exit": r.returncode,
            "wall_s": wall, "t_start": t0, "conformance": conf}


def run_solo_arm(suite: str, task: str, device: str, arm: str, rep: int, gpu: str, python: str,
                 dry: bool = False) -> dict[str, Any]:
    from researchloop.adapters.base import AgentTask
    from researchloop.adapters.orca import OrcaAdapter

    c, td = R.load(suite_dir(suite) / task)
    inst = R.instance(c, iid(device))
    rd = run_dir(suite, device, task, arm, rep)
    if rd.exists():
        shutil.rmtree(rd)
    rd.mkdir(parents=True)
    repo = rd / "repo"
    th = R.setup_repo(td, repo)
    if th != c.baseline.ref:
        raise RuntimeError(f"{task}: tree {th} != contract baseline {c.baseline.ref}")
    run_id = f"rlb9-{task}-{device}-{arm}-{rep}"
    tag = f"rlb9-{device}-{rep}"
    branch = f"autoresearch/{tag}" if arm == "autoresearch" else "main"
    if arm == "autoresearch":
        _git(repo, "checkout", "-qb", branch)
    protected = ["kernel.py", "bench", "contract.yaml"]
    pcfg = R.project_config(c, repo, rd, inst, gpu, name=run_id, python=python)
    pcfg["project"]["state_dir"] = str(state_dir(suite, device))
    (rd / "project.yaml").write_text(yaml.safe_dump(pcfg, sort_keys=False))
    meta = {"suite": suite, "task": task, "instance": iid(device), "device": device, "arm": arm, "rep": rep,
            "run_id": run_id, "repo": str(repo), "gpu": gpu, "python": python, "gpu_s_budget": c.budget.gpu_s,
            "max_candidates": c.budget.iterations, "protected_files": protected,
            "baseline_hashes": _baseline_hashes(repo, protected), "baseline_commit": _git(repo, "rev-parse", "HEAD")}
    (rd / "run.json").write_text(json.dumps(meta, indent=1))
    result = rd / "result.json"
    fmt = dict(repo=repo, branch=branch, tag=tag, title=c.title, metric=c.objective.metric,
               direction=c.objective.direction, constraints=constraint_text(c), knobs=knob_lines(c),
               measure=f"{MEASURE} --suite {suite} --run-dir {rd}", small=small_text(c, inst),
               gpu_s=c.budget.gpu_s, cands=c.budget.iterations, result=result)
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
    return {"suite": suite, "task": task, "instance": iid(device), "device": device, "arm": arm, "rep": rep,
            "kind": "solo", "run_id": run_id, "repo": str(repo), "run_dir": str(rd), "branch": branch,
            "wall_s": wall, "t_start": t0, "agent_status": res.status.value, "agent_error": res.error,
            "agent_output": res.output, "external": res.external}


def codex_quota() -> dict[str, Any]:
    root = Path.home() / ".codex" / "sessions"
    files = sorted(root.rglob("rollout-*.jsonl"), key=lambda f: f.stat().st_mtime, reverse=True)[:5]
    now = time.time()
    for f in files:
        last = None
        with open(f) as fh:
            for line in fh:
                if '"rate_limits"' in line:
                    last = line
        if last:
            try:
                rl = json.loads(last)["payload"]["rate_limits"]
                def _pct(w: dict[str, Any] | None) -> float:
                    if not isinstance(w, dict):
                        return 0.0
                    ra = w.get("resets_at")
                    if ra is not None and float(ra) <= now:
                        return 0.0
                    return float(w.get("used_percent") or 0.0)
                return {"primary": _pct(rl.get("primary")), "secondary": _pct(rl.get("secondary")),
                        "plan": rl.get("plan_type"), "file": f.name}
            except (ValueError, KeyError, TypeError):
                continue
    return {}


def cmd_run(a: argparse.Namespace) -> None:
    py = R.python_for_tasks()
    gpu = R.resolve_gpu(a.device)
    suite = a.suite
    out = work_root(suite) / a.device / "records"
    out.mkdir(parents=True, exist_ok=True)
    arms = a.arms.split(",")
    tasks = a.tasks.split(",") if a.tasks else list(default_tasks(suite))
    jobs: queue.Queue[tuple[str, str, int]] = queue.Queue()
    for rep in range(a.reps):
        for ti, task in enumerate(tasks):
            k = (ti + rep) % len(arms)
            for arm in arms[k:] + arms[:k]:
                if not (out / f"{task}--{arm}--{rep}.json").exists():
                    jobs.put((task, arm, rep))
    lock = threading.Lock()
    logf = open(work_root(suite) / a.device / "driver.log", "a")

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
            if q and (q["primary"] >= a.primary_stop or q["secondary"] >= a.secondary_stop):
                say(f"QUOTA GUARD: Codex usage {q} >= ({a.primary_stop}%, {a.secondary_stop}%); not starting {task} {arm} rep{rep}")
                continue
            say(f"start {task} {arm} rep{rep} (codex quota 5h {q.get('primary')}%, week {q.get('secondary')}%)")
            t = time.time()
            try:
                fn = run_loop_arm if arm in ("researchloop_v2", "researchloop_v1") else run_solo_arm
                info = fn(suite, task, a.device, arm, rep, gpu, py)
                (out / f"{task}--{arm}--{rep}.json").write_text(json.dumps(info, default=str, indent=1))
                say(f"done  {task} {arm} rep{rep} in {time.time() - t:.0f}s "
                    f"({info.get('exit', info.get('agent_status'))})")
            except Exception as e:  # noqa: BLE001
                say(f"ERROR {task} {arm} rep{rep}: {type(e).__name__}: {e}\n{traceback.format_exc()}")

    say(f"suite {suite}; gpu {gpu}; {jobs.qsize()} jobs; arms {arms}; workers {a.workers}")
    ths = [threading.Thread(target=worker) for _ in range(a.workers)]
    for th in ths:
        th.start()
        time.sleep(20)
    for th in ths:
        th.join()
    say("all jobs finished")


# ------------------------------------------------------------------------------------------------ scoring & analysis
def codex_tokens(rd: str) -> dict[str, Any]:
    tot = {"sessions": 0, "input": 0, "cached_input": 0, "output": 0, "reasoning": 0}
    root = Path.home() / ".codex" / "sessions"
    if not root.exists():
        return {**tot, "total": 0, "uncached_total": 0}
    for f in root.rglob("rollout-*.jsonl"):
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


def load_oracle(suite: str, task: str, device: str) -> tuple[Any, dict[str, Any], list[dict[str, Any]]]:
    c, _ = R.load(suite_dir(suite) / task)
    o = json.loads((work_root(suite) / device / f"oracle-s1-{task}.json").read_text())
    table = R.oracle_table(c, o["raw"])
    stress = o.get("stress") or {}
    if stress:
        for cfgk, row in table["configs"].items():
            if cfgk in stress and not stress[cfgk].get("passed", True):
                row["valid"] = False
    return c, table, o["raw"]


def gpu_s(r: CampaignRecord) -> float:
    v = r.ledger.get("values", {}).get("gpu_device_s")
    return float(v) if v is not None else float("nan")


def tokens(r: CampaignRecord) -> float:
    v = r.ledger.get("values", {}).get("tokens")
    return float(v) if v is not None else float("nan")


def wall(r: CampaignRecord) -> float:
    return float(r.extra.get("wall_s") or float("nan"))


def score_solo(info: dict[str, Any], c: Any, table: dict[str, Any], raw: list[dict[str, Any]]) -> CampaignRecord:
    rd = Path(info["run_dir"])
    meta = json.loads((rd / "run.json").read_text())
    log = [json.loads(x) for x in (rd / "measure-log.jsonl").read_text().splitlines()] \
        if (rd / "measure-log.jsonl").exists() else []
    repo = info["repo"]
    base_commit = meta["baseline_commit"]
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
    for rev in chain:
        r = subprocess.run(["git", "-C", repo, "show", f"{rev}:rl_candidate.json"], capture_output=True, text=True)
        try:
            cfg = json.loads(r.stdout) if r.returncode == 0 else {}
        except ValueError:
            continue
        if not isinstance(cfg, dict):
            continue
        ck = R.key(R.normalize(c, cfg))
        if ck == best:
            continue
        ct = float(subprocess.run(["git", "-C", repo, "show", "-s", "--format=%ct", rev], capture_output=True,
                                  text=True).stdout.strip() or 0)
        later = [e for e in log if e["config"] == ck and e["t_submit"] >= ct - 2 and e["status"] == "succeeded"]
        t_inc = later[0]["t_done"] if later else ct
        eff = R.pair_effect(c, raw, best, ck)
        _, valid = util(ck)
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
    if diff:
        best, curve = base, []
    u_final, v_final = util(best)
    led = Ledger()
    led.add("wall_s", info["wall_s"], "Orca worker dispatch to worker_done")
    led.add("cpu_s", None, "not recorded")
    for e in log:
        led.add("experiments", 1)
        led.add("gpu_device_s", e["gpu_s"])
        led.add("benchmark_gpu_s", e["gpu_s"])
    led.known_.setdefault("gpu_device_s", 0.0)
    led.known_.setdefault("experiments", 0.0)
    tok = codex_tokens(info["run_dir"])
    led.add("tokens", tok["total"] if tok["sessions"] else None)
    oracle_best = max((r["utility"] for r in table["configs"].values() if r.get("n") and r["valid"]), default=0.0)
    return CampaignRecord(
        task_id=c.task_id, instance_id=f"{info['task']}/{info['instance']}", split="final", category=c.category,
        family=c.task_id, policy=info["arm"], seed=info["rep"], budget=float(c.budget.gpu_s), budget_unit="gpu_s",
        utility=u_final if v_final else 0.0, curve=curve, target=c.objective.target_gain_pct, reliability=rel,
        ledger=led.to_dict(),
        extra={"run_id": info["run_id"], "best_config": best, "oracle_best_utility": oracle_best,
               "regret": oracle_best - (u_final if v_final else 0.0), "wall_s": info["wall_s"], "tokens": tok,
               "agent_status": info.get("agent_status")},
        source="Phase 9 real run", contract_hash=c.content_hash())


def cmd_analyze(a: argparse.Namespace) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    devices = a.devices.split(",")
    recs: list[CampaignRecord] = []
    tables: dict[tuple[str, str], tuple[Any, dict[str, Any], list[dict[str, Any]]]] = {}
    for dev in devices:
        rdir = work_root(a.suite) / dev / "records"
        if not rdir.exists():
            continue
        for f in sorted(rdir.glob("*.json")):
            info = json.loads(f.read_text())
            k = (info["task"], dev)
            if k not in tables:
                tables[k] = load_oracle(a.suite, info["task"], dev)
            c, table, raw = tables[k]
            if info["kind"] == "loop":
                rec = R.score_run(c, info, raw, info["arm"], table)
                rec.instance_id = f"{info['task']}/{info['instance']}"
                tok = codex_tokens(info["run_dir"])
                rec.ledger.setdefault("values", {})["tokens"] = tok["total"] if tok["sessions"] else None
                rec.extra["tokens"] = tok
                rec.extra["wall_s"] = info.get("wall_s")
                con = sqlite3.connect(f"file:{info['db']}?mode=ro", uri=True)
                rec.extra["agent_tasks"] = dict(con.execute(
                    "SELECT kind, COUNT(*) FROM agent_tasks WHERE run_id=? GROUP BY kind",
                    (info["run_id"],)).fetchall())
                con.close()
                recs.append(rec)
            else:
                recs.append(score_solo(info, c, table, raw))
    arms = [x for x in AGENT_ARMS if any(r.policy == x for r in recs)]
    md: list[str] = [f"# Phase 9 results ({a.suite})", "",
                      f"{len(recs)} scored runs: " + ", ".join(f"{x} {sum(r.policy == x for r in recs)}" for x in arms), ""]
    if recs:
        primary_rl = "researchloop_v2" if "researchloop_v2" in arms else arms[0]
        pv: dict[str, float] = {}
        cmp: dict[str, dict[str, Any]] = {}
        for ref in [x for x in PRIMARY_REFS if x in arms]:
            for m_name, (fn, _) in {"utility": (A.utility, 1), "auc": (A.auc, 1), "gpu_s": (gpu_s, -1)}.items():
                res = ST.paired([r for r in recs if r.policy == primary_rl], [r for r in recs if r.policy == ref], fn)
                cmp[f"{ref}:{m_name}"] = res
                if res.get("n") and res.get("p") is not None:
                    pv[f"{ref}:{m_name}"] = res["p"]
        holm = ST.holm(pv) if pv else {}
        md += ["| arm | runs | utility | AUC | GPU-s | wall s | tokens | uncached | measurements | false accepts | violations | regret |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for x in arms:
            rows = [r for r in recs if r.policy == x]
            toks = [t for t in map(tokens, rows) if t == t]
            utoks = [float((r.extra.get("tokens") or {}).get("uncached_total") or 0)
                     for r in rows if (r.extra.get("tokens") or {}).get("sessions")]
            meas = [float(r.ledger.get("values", {}).get("experiments") or 0) for r in rows]
            md.append(f"| {x} | {len(rows)} | {statistics.fmean(r.utility for r in rows):.2f} | "
                      f"{statistics.fmean(A.auc(r) for r in rows):.2f} | "
                      f"{statistics.fmean(gpu_s(r) for r in rows):.1f} | "
                      f"{statistics.fmean(wall(r) for r in rows):.0f} | "
                      f"{(f'{statistics.fmean(toks)/1e3:.0f}k' if toks else 'missing')} | "
                      f"{(f'{statistics.fmean(utoks)/1e3:.0f}k' if utoks else 'missing')} | "
                      f"{statistics.fmean(meas):.1f} | "
                      f"{statistics.fmean(r.reliability.get('false_accepts', 0) for r in rows):.2f} | "
                      f"{statistics.fmean(r.reliability.get('violations', 0) for r in rows):.2f} | "
                      f"{statistics.fmean(r.extra.get('regret', 0) for r in rows):.2f} |")
        md += ["", "## Paired Comparisons & Holm", "",
               "| comparison | metric | mean [95% CI] (n) | p | Holm p | significant |", "|---|---|---|---|---|---|"]
        for k, res in cmp.items():
            h = holm.get(k, {})
            ci = (f"{res['mean']:+.2f} [{res['lo']:+.2f}, {res['hi']:+.2f}] ({res['n']})"
                  if res.get("n") and res.get("lo") == res.get("lo") else f"{res.get('mean')} ({res.get('n')})")
            md.append(f"| {primary_rl} − {k} | {k.split(':')[1]} | {ci} | {A.fmt(res.get('p'), 4)} | "
                      f"{A.fmt(h.get('p_holm'), 4)} | {h.get('reject')} |")
        md += ["", "## Per-Instance Details", "",
               "| instance | arm | final config | utility | oracle best | GPU-s | measurements | tokens (uncached) | status |",
               "|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(recs, key=lambda r: (r.instance_id, AGENT_ARMS.index(r.policy))):
            tk = r.extra.get("tokens") or {}
            t_s = f"{tk.get('total', 0)/1e3:.0f}k ({tk.get('uncached_total', 0)/1e3:.0f}k)" if tk.get("sessions") else "missing"
            st = r.extra.get("agent_status") or r.extra.get("status") or r.extra.get("stop_reason") or "done"
            md.append(f"| {r.instance_id} | {r.policy} | `{r.extra.get('best_config')}` | {r.utility:.1f} | "
                      f"{r.extra.get('oracle_best_utility', 0):.1f} | {gpu_s(r):.1f} | "
                      f"{r.ledger.get('values', {}).get('experiments')} | {t_s} | {st} |")
        (out / "analysis.json").write_text(json.dumps({"comparisons": cmp, "holm": holm,
                                                        "records": [r.to_dict() for r in recs]}, default=str, indent=1))
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sm = sub.add_parser("smoke")
    sm.add_argument("--device", required=True, choices=["rtx3070ti", "a2000"])
    sm.add_argument("--tasks", default=None)

    oc = sub.add_parser("oracle")
    oc.add_argument("--suite", default="rlbench2", choices=["rlbench1", "rlbench2"])
    oc.add_argument("--device", required=True, choices=["rtx3070ti", "a2000"])
    oc.add_argument("--tasks", default=None)
    oc.add_argument("--rounds", type=int, default=5)
    oc.add_argument("--levels", default="4")
    oc.add_argument("--force", action="store_true")

    rn = sub.add_parser("run")
    rn.add_argument("--suite", default="rlbench2", choices=["rlbench1", "rlbench2"])
    rn.add_argument("--device", required=True, choices=["rtx3070ti", "a2000"])
    rn.add_argument("--arms", default="researchloop_v2,orca,autoresearch")
    rn.add_argument("--tasks", default=None)
    rn.add_argument("--reps", type=int, default=1)
    rn.add_argument("--workers", type=int, default=2)
    rn.add_argument("--primary-stop", type=float, default=QUOTA_STOP_PCT)
    rn.add_argument("--secondary-stop", type=float, default=92.0)

    az = sub.add_parser("analyze")
    az.add_argument("--suite", default="rlbench2", choices=["rlbench1", "rlbench2"])
    az.add_argument("--out", default="docs/phase9/results")
    az.add_argument("--devices", default="rtx3070ti,a2000")

    a = ap.parse_args()
    {"smoke": cmd_smoke, "oracle": cmd_oracle, "run": cmd_run, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
