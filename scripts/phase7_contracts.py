"""Phase 7: write the rlbench-1 task contracts (benchmarks/rlbench1/*/contract.yaml).

    uv run python scripts/phase7_contracts.py            # write / refresh hashes
    uv run python scripts/phase7_contracts.py --check    # fail if any contract is stale or invalid

Real-task contracts freeze the baseline tree hash (kernel + evaluator), the evaluator's SHA-256, the shapes,
seeds, warmup/repeats, fidelities, knobs, the fixed proposer's candidates, constraints and budgets. Quality
budgets and targets were set from the pilot on the *dev* instances (a different shape and seed from every final
instance) before any confirmatory measurement; see docs/phase7/PREREGISTRATION.md.
Simulated-task contracts describe the simulator, its fresh instance namespace and the declared targets.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from researchloop.bench.contract import TaskContract, baseline_tree, sha256_file, validate

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "benchmarks" / "rlbench1"
TEL = ["temperature", "sm_clock", "mem_clock", "power"]
PROTECTED = ["bench/", "contract.yaml", "researchloop.yaml"]


def inst(iid: str, split: str, device: str, shape: str, seed: int, params: dict | None = None) -> dict:
    return {"instance_id": iid, "split": split,
            "attrs": {"device": device, "shape": shape, "seed": seed, "params": params or {}}}


def finals(shape: str) -> list[dict]:
    return [inst("final-3070ti", "final", "rtx3070ti", shape, 0), inst("final-a2000", "final", "a2000", shape, 0)]


REAL = {
    "kernel-gemm": dict(
        category="kernel", title="Reduce seconds_per_step of y = x @ w (4096^3, float32 output) with max_rel_error <= 2e-3",
        params={"m": 4096, "k": 4096, "n": 4096, "inner": 1},
        input_rule="x ~ N(0,1) (m,k), w ~ N(0,1/k) (k,n), CUDA generator seeded by `seed`; float64 reference",
        small={"m": 1024, "k": 1024, "n": 1024, "warmup": 3, "repeats": 10},
        knobs={"dtype": ["float32", "float16", "bfloat16"], "tf32": [False, True]},
        proposals=[{"tf32": True}, {"dtype": "float16"}, {"dtype": "bfloat16"}, {"tf32": False}],
        quality=("max_rel_error", "<=", 2.0e-3), target=50.0, vram=1500,
        instances=[inst("dev-3070ti", "dev", "rtx3070ti", "3072", 1, {"m": 3072, "k": 3072, "n": 3072})]
        + finals("4096")),
    "kernel-attention": dict(
        category="kernel", title="Reduce seconds_per_step of causal multi-head attention (4x8x1024x64) with max_rel_error <= 2e-3",
        params={"batch": 4, "heads": 8, "seq": 1024, "head_dim": 64, "inner": 2},
        input_rule="q, k, v ~ N(0,1) (batch, heads, seq, head_dim), CUDA generator seeded by `seed`; float64 reference",
        small={"seq": 256, "warmup": 3, "repeats": 10, "inner": 4},
        knobs={"impl": ["naive", "sdpa"], "dtype": ["float32", "float16", "bfloat16"], "tf32": [False, True]},
        proposals=[{"impl": "sdpa"}, {"dtype": "float16"}, {"dtype": "bfloat16"}, {"tf32": True}, {"impl": "naive"}],
        quality=("max_rel_error", "<=", 2.0e-3), target=70.0, vram=1500,
        instances=[inst("dev-3070ti", "dev", "rtx3070ti", "768", 1, {"seq": 768})] + finals("1024")),
    "kernel-norm": dict(
        category="kernel", title="Reduce seconds_per_step of LayerNorm (16384x2048, float32 output) with max_rel_error <= 3e-3",
        params={"rows": 16384, "hidden": 2048, "inner": 10},
        input_rule="x = 3 + 2 N(0,1) (rows, hidden), weight = 1 + 0.1 N(0,1), bias = 0.1 N(0,1); float64 reference",
        small={"rows": 1024, "warmup": 3, "repeats": 10},
        knobs={"impl": ["naive", "fused"], "dtype": ["float32", "float16", "bfloat16"]},
        proposals=[{"impl": "fused"}, {"dtype": "float16"}, {"dtype": "bfloat16"}, {"impl": "naive"}],
        quality=("max_rel_error", "<=", 3.0e-3), target=50.0, vram=1500,
        instances=[inst("dev-3070ti", "dev", "rtx3070ti", "8192", 1, {"rows": 8192})] + finals("16384")),
    "compression-lowrank": dict(
        category="compression", title="Reduce seconds_per_step of a 4096x4096 linear layer (8192 rows) with rel_fro_error <= 0.03",
        params={"rows": 8192, "dim": 4096, "tau": 256.0, "inner": 1},
        input_rule="W = U diag(exp(-i/tau)) V^T (random orthogonal U, V), x ~ N(0,1); float64 reference",
        small={"rows": 2048, "dim": 2048, "tau": 128.0, "warmup": 3, "repeats": 10},
        knobs={"rank": ["full", "1536", "1024", "768", "512"], "dtype": ["float32", "float16"]},
        proposals=[{"dtype": "float16"}, {"rank": "1024"}, {"rank": "768"}, {"rank": "512"}, {"rank": "1536"}],
        quality=("rel_fro_error", "<=", 0.03), target=60.0, vram=2000, extra_metrics=["weight_mb"],
        instances=[inst("dev-3070ti", "dev", "rtx3070ti", "3072", 1, {"rows": 4096, "dim": 3072, "tau": 192.0})]
        + finals("4096")),
    "system-offload": dict(
        category="system", title="Reduce seconds_per_step of an 8-layer MLP whose weights stream from host memory, max_rel_error <= 5e-3",
        params={"layers": 8, "dim": 2048, "rows": 2048, "gain": 1.5, "inner": 1},
        input_rule="W_l ~ N(0, gain^2/dim) float32 in host memory (CPU generator seeded by `seed`), x ~ N(0,1) on GPU; float64 reference",
        small={"layers": 2, "dim": 1024, "rows": 256, "warmup": 3, "repeats": 10},
        knobs={"pinned": [False, True], "prefetch": [False, True], "xfer_dtype": ["float32", "float16"]},
        proposals=[{"pinned": True}, {"prefetch": True}, {"xfer_dtype": "float16"}, {"pinned": False}],
        quality=("max_rel_error", "<=", 5.0e-3), target=40.0, vram=1500, extra_metrics=["host_weight_mb"],
        instances=[inst("dev-3070ti", "dev", "rtx3070ti", "6x1024", 1, {"layers": 6, "rows": 1024})]
        + finals("8x2048")),
    "architecture-window": dict(
        category="architecture", title="Reduce seconds_per_step of ALiBi causal attention (2x8x4096x64) with rel_fro_error <= 0.01 vs the full model",
        params={"batch": 2, "heads": 8, "seq": 4096, "head_dim": 64, "inner": 1},
        input_rule="q, k, v ~ N(0,1), ALiBi slopes 2^(-8(h+1)/heads); float64 full-attention reference",
        small={"batch": 1, "seq": 1024, "warmup": 3, "repeats": 10},
        knobs={"window": ["full", "1024", "512", "256"], "dtype": ["float32", "float16"]},
        proposals=[{"window": "512"}, {"window": "256"}, {"dtype": "float16"}, {"window": "1024"}],
        quality=("rel_fro_error", "<=", 0.01), target=60.0, vram=4000,
        instances=[inst("dev-3070ti", "dev", "rtx3070ti", "3072", 1, {"seq": 3072})] + finals("4096")),
}

SIM = {
    "sim-evidence": dict(category="kernel", title="Phase 2 evidence policies on synthetic optimization campaigns",
                         evaluator=("evidence.sim + rsi.tasks", "rsi-tasks-1"), small=True,
                         generator={"simulator": "evidence.sim", "families": ["kernel", "systems", "fragile",
                                                                              "screen_trap", "offload"],
                                    "namespace": "rlbench1", "dev": "rlbench1:dev/*", "final": "rlbench1:final/*",
                                    "budget_scales": [0.5, 1.0, 2.0]},
                         target=5.0, min_gain=2.0, budget={"gpu_s": 1800.0, "iterations": 80}),
    "sim-search": dict(category="system", title="Phase 4 mechanism-aware search (world C)",
                       evaluator=("hypgraph.sim world C", "phase4"), small=False,
                       generator={"simulator": "hypgraph.sim.make_world_c", "dev_seeds": [69000, 69099],
                                  "final_seeds": [70000, 70199], "budget_scales": [0.5, 1.0, 2.0]},
                       target=40.0, min_gain=2.0, budget={"gpu_s": 30.0, "iterations": 60}),
    "sim-diagnosis": dict(category="diagnosis", title="Phase 4 active discrimination between competing explanations (world A)",
                          evaluator=("hypgraph.sim world A", "phase4"), small=False,
                          generator={"simulator": "hypgraph.sim.make_world_a", "dev_seeds": [69000, 69099],
                                     "final_seeds": [70000, 70299]},
                          target=1.0, min_gain=1.0, budget={"gpu_s": 4.0, "iterations": 20}),
    "sim-memory": dict(category="transfer", title="Phase 5 research memory on later campaigns (old and unseen architectures)",
                       evaluator=("memory.sim", "phase5"), small=False,
                       generator={"simulator": "memory.sim", "dev_seeds": [49000, 49009],
                                  "final_seeds": [50000, 50059], "budgets": [1, 2, 3, 4, 5]},
                       target=40.0, min_gain=3.0, budget={"gpu_s": 5.0, "iterations": 5}),
    "sim-meta": dict(category="meta", title="Phase 6 promoted research policies on fresh, never-seen meta tasks (net of meta cost)",
                     evaluator=("evidence.sim + rsi.tasks", "rsi-tasks-1"), small=True,
                     generator={"simulator": "evidence.sim", "namespace": "rlbench1-meta",
                                "policies": "final overlays of the 80 Phase 6 confirmatory meta runs",
                                "final": {"in_distribution": 400, "offload": 200}},
                     target=5.0, min_gain=2.0, budget={"gpu_s": 1800.0, "iterations": 40}),
}


def real_contract(tid: str, s: dict, d: Path) -> dict:
    qm, qop, qv = s["quality"]
    metrics = ["seconds_per_step", qm, "correctness_passed"] + s.get("extra_metrics", [])
    return {
        "task_id": tid, "category": s["category"], "kind": "real", "title": s["title"],
        "description": (d / "kernel.py").read_text().split('"""')[1].strip().splitlines()[0],
        "baseline": {"kind": "git_tree", "ref": baseline_tree(d), "modifiable": ["kernel.py", "rl_candidate.json"],
                     "protected": PROTECTED},
        "environment": {"packages": {"python": "3.12.11", "torch": "2.8.0+cu129", "cuda": "12.9"},
                        "driver": "615.71.09",
                        "frozen_hashes": {"bench/bench.py": sha256_file(d / "bench" / "bench.py")}},
        "devices": {"gpus": 1, "min_free_vram_mb": s["vram"], "exclusive": True, "topology": "single"},
        "budget": {"gpu_s": 30.0 * len(s["proposals"]) + 30.0, "iterations": len(s["proposals"])},
        "objective": {"metric": "seconds_per_step", "direction": "minimize", "min_practical_gain_pct": 3.0,
                      "target_gain_pct": s["target"]},
        "constraints": [{"metric": "correctness_passed", "op": "==", "value": True, "kind": "correctness"},
                        {"metric": qm, "op": qop, "value": qv, "kind": "quality"}],
        "expected_metrics": metrics,
        "measurement": {"input_rule": s["input_rule"], "seed": 0, "warmup": 5, "repeats": 20, "sync": "cuda_events",
                        "alternate_reference": True, "telemetry": TEL},
        "fidelity": [{"name": "small", "level": 2, "params": s["small"]}, {"name": "full", "level": 4, "params": {}}],
        "evaluator": {"name": f"rlbench1-{tid}", "version": "1", "path": "bench/bench.py"},
        "instances": s["instances"], "similarity_keys": ["shape", "device"], "params": s["params"],
        "knobs": s["knobs"], "proposals": s["proposals"],
    }


def sim_contract(tid: str, s: dict) -> dict:
    fid = [{"name": "full", "level": 4, "params": {}}]
    if s["small"]:
        fid = [{"name": "micro", "level": 2, "params": {}}] + fid
    return {
        "task_id": tid, "category": s["category"], "kind": "simulated", "title": s["title"],
        "baseline": {"kind": "sim", "ref": "suite:rlbench-1"},
        "budget": s["budget"],
        "objective": {"metric": "true_gain_pct", "direction": "maximize", "min_practical_gain_pct": s["min_gain"],
                      "target_gain_pct": s["target"]},
        "constraints": [{"metric": "correctness_passed", "op": "==", "value": True, "kind": "correctness"}],
        "expected_metrics": ["true_gain_pct", "correctness_passed"],
        "measurement": {"input_rule": "simulator ground truth, observed only through noisy measurements",
                        "seed": 0, "warmup": 0, "repeats": 5, "sync": "sim", "alternate_reference": True},
        "fidelity": fid, "evaluator": {"name": s["evaluator"][0], "version": s["evaluator"][1]},
        "generator": s["generator"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    bad = 0
    for tid, s in REAL.items():
        d = TASKS / tid
        doc = real_contract(tid, s, d)
        bad += emit(d / "contract.yaml", doc, a.check)
    for tid, s in SIM.items():
        d = TASKS / tid
        d.mkdir(exist_ok=True)
        bad += emit(d / "contract.yaml", sim_contract(tid, s), a.check)
    return 1 if bad else 0


def emit(path: Path, doc: dict, check: bool) -> int:
    c = TaskContract.model_validate(doc)
    v = validate(c)
    text = "# Generated by scripts/phase7_contracts.py; do not edit by hand.\n" + yaml.safe_dump(
        c.model_dump(mode="json"), sort_keys=False, width=120)
    if check:
        cur = path.read_text() if path.exists() else ""
        stale = cur != text
        print(f"{path.parent.name}: {'STALE' if stale else 'ok'}{'; ' + '; '.join(v) if v else ''}")
        return int(stale or bool(v))
    path.write_text(text)
    print(f"{path.parent.name}: {c.content_hash()[:12]} {'; '.join(v) if v else 'valid'}")
    return int(bool(v))


if __name__ == "__main__":
    sys.exit(main())
