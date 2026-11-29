"""Phase 9: write the rlbench-2 task contracts (benchmarks/rlbench2/*/contract.yaml).

    uv run python scripts/phase9_contracts.py            # write / refresh hashes
    uv run python scripts/phase9_contracts.py --check    # fail if any contract is stale or invalid
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from researchloop.bench.contract import TaskContract, baseline_tree, sha256_file, validate

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "benchmarks" / "rlbench2"
TEL = ["temperature", "sm_clock", "mem_clock", "power"]
PROTECTED = ["bench/", "contract.yaml", "researchloop.yaml"]


def inst(iid: str, split: str, device: str, shape: str, seed: int, params: dict | None = None) -> dict:
    return {"instance_id": iid, "split": split,
            "attrs": {"device": device, "shape": shape, "seed": seed, "params": params or {}}}


def finals(shape: str) -> list[dict]:
    return [inst("final-3070ti", "final", "rtx3070ti", shape, 0), inst("final-a2000", "final", "a2000", shape, 0)]


REAL = {
    "noisy-dynamic-mlp": dict(
        category="kernel",
        title="Reduce seconds_per_step of a 6-layer dynamic-batch residual MLP (dim=2048) with max_rel_error <= 2.5e-3",
        params={"layers": 6, "dim": 2048, "min_rows": 1664, "max_rows": 2432, "inner": 1},
        input_rule="64 dynamic-shape batches (rows in [min_rows, max_rows], dim=2048), seeded by `seed`; float64 exact-GELU reference",
        small={"layers": 2, "dim": 1024, "min_rows": 512, "max_rows": 768, "warmup": 3, "repeats": 10},
        warmup=5, repeats=15,
        knobs={
            "dtype": ["float32", "float16", "bfloat16"],
            "act": ["gelu_exact", "gelu_tanh", "silu_approx"],
            "layout": ["standard", "transposed_w"],
            "fusion": ["eager", "fused_linear_act"],
        },
        proposals=[
            {"act": "gelu_tanh"},
            {"layout": "transposed_w"},
            {"dtype": "bfloat16", "fusion": "fused_linear_act"},
            {"dtype": "float16"},
            {"dtype": "float16", "fusion": "fused_linear_act"},
            {"dtype": "float16", "fusion": "fused_linear_act", "act": "gelu_tanh"},
            {"dtype": "float16", "fusion": "fused_linear_act", "act": "silu_approx"},
            {"dtype": "float16", "fusion": "fused_linear_act", "layout": "transposed_w"},
        ],
        objective=("seconds_per_step", "minimize", 3.0, 40.0),
        constraints=[
            {"metric": "correctness_passed", "op": "==", "value": True, "kind": "correctness"},
            {"metric": "max_rel_error", "op": "<=", "value": 2.5e-3, "kind": "quality"},
        ],
        expected_metrics=["seconds_per_step", "max_rel_error", "correctness_passed"],
        budget={"gpu_s": 270.0, "iterations": 8},
        vram=1500,
        instances=[inst("dev-3070ti", "dev", "rtx3070ti", "4x1536", 1,
                        {"layers": 4, "dim": 1536, "min_rows": 1280, "max_rows": 1792})] + finals("6x2048"),
    ),
    "epistatic-tiled-attn": dict(
        category="architecture",
        title="Reduce seconds_per_step of ALiBi causal attention (2x8x4096x64) via tiled online softmax and KV packing, rel_fro_error <= 0.015",
        params={"batch": 2, "heads": 8, "seq": 4096, "head_dim": 64, "inner": 1},
        input_rule="q, k, v ~ 1.4*N(0,1) of shape (batch, heads, seq, head_dim), seeded by `seed`; float64 ALiBi reference",
        small={"batch": 1, "seq": 256, "warmup": 3, "repeats": 10},
        warmup=5, repeats=12,
        knobs={
            "tile_q": [256, 512, 1024, 2048],
            "dtype": ["float32", "float16"],
            "acc_dtype": ["float32", "float16"],
            "kv_pack": ["none", "packed"],
        },
        proposals=[
            {"kv_pack": "packed"},
            {"dtype": "float16"},
            {"dtype": "float16", "acc_dtype": "float16", "tile_q": 1024},
            {"dtype": "float16", "kv_pack": "packed", "tile_q": 256},
            {"dtype": "float16", "kv_pack": "packed", "tile_q": 512},
            {"dtype": "float16", "kv_pack": "packed", "tile_q": 1024},
            {"dtype": "float16", "kv_pack": "packed", "tile_q": 2048},
            {"dtype": "float16", "acc_dtype": "float32", "kv_pack": "none", "tile_q": 1024},
        ],
        objective=("seconds_per_step", "minimize", 3.0, 50.0),
        constraints=[
            {"metric": "correctness_passed", "op": "==", "value": True, "kind": "correctness"},
            {"metric": "rel_fro_error", "op": "<=", "value": 0.015, "kind": "quality"},
        ],
        expected_metrics=["seconds_per_step", "rel_fro_error", "correctness_passed"],
        budget={"gpu_s": 270.0, "iterations": 8},
        vram=3000,
        instances=[inst("dev-3070ti", "dev", "rtx3070ti", "3072", 1, {"seq": 3072})] + finals("4096"),
    ),
    "stochastic-gpu-train": dict(
        category="architecture",
        title="Minimize val_loss of a 3-layer residual MLP trained on noisy teacher-student GPU data with train_seconds <= 4.0",
        params={"d_in": 128, "d_out": 16, "n_train": 4096, "n_sub": 256, "n_val": 2048, "n_val_sub": 384,
                "steps": 250, "batch_size": 128},
        input_rule="Anisotropic x ~ N(0,Sigma) and noisy teacher labels on GPU seeded by `seed`; stochastic train/val subsets + minibatch stream per invocation",
        small={"steps": 25, "warmup": 1, "repeats": 5},
        warmup=1, repeats=5,
        knobs={
            "opt": ["sgd_mom", "adamw"],
            "lr": ["2e-3", "8e-3", "3e-2"],
            "weight_decay": ["0.0", "5e-2", "3e-1"],
            "precision": ["float32", "amp_bf16"],
        },
        proposals=[
            {"opt": "sgd_mom", "lr": "3e-2", "weight_decay": "0.0"},
            {"opt": "adamw", "lr": "2e-3", "weight_decay": "0.0"},
            {"opt": "adamw", "lr": "8e-3", "weight_decay": "0.0"},
            {"opt": "adamw", "lr": "8e-3", "weight_decay": "5e-2"},
            {"opt": "adamw", "lr": "8e-3", "weight_decay": "3e-1"},
            {"opt": "adamw", "lr": "8e-3", "weight_decay": "3e-1", "precision": "amp_bf16"},
            {"opt": "adamw", "lr": "3e-2", "weight_decay": "3e-1"},
            {"opt": "sgd_mom", "lr": "3e-2", "weight_decay": "5e-2"},
            {"opt": "sgd_mom", "lr": "8e-3", "weight_decay": "5e-2"},
            {"opt": "adamw", "lr": "2e-3", "weight_decay": "3e-1"},
        ],
        objective=("val_loss", "minimize", 3.0, 25.0),
        constraints=[
            {"metric": "correctness_passed", "op": "==", "value": True, "kind": "correctness"},
            {"metric": "train_seconds", "op": "<=", "value": 4.0, "kind": "resource"},
        ],
        expected_metrics=["val_loss", "train_seconds", "correctness_passed"],
        budget={"gpu_s": 330.0, "iterations": 10},
        vram=1500,
        instances=[inst("dev-3070ti", "dev", "rtx3070ti", "3072x96", 1,
                        {"d_in": 96, "n_train": 3072})] + finals("4096x128"),
    ),
    "system-offload-v2": dict(
        category="system",
        title="Reduce seconds_per_step of an 8-layer host-streamed MLP (back-to-back safe across calls), max_rel_error <= 5e-3",
        params={"layers": 8, "dim": 2048, "rows": 2048, "gain": 1.5, "inner": 1},
        input_rule="W_l ~ N(0, gain^2/dim) float32 in host memory (CPU generator seeded by `seed`), x ~ N(0,1) on GPU; float64 reference",
        small={"layers": 2, "dim": 1024, "rows": 256, "warmup": 3, "repeats": 10},
        warmup=5, repeats=20,
        knobs={
            "pinned": [False, True],
            "prefetch": ["none", "double_unsync", "double_synced"],
            "xfer_dtype": ["float32", "float16"],
            "chunk_layers": [1, 2],
        },
        proposals=[
            {"pinned": True},
            {"pinned": True, "xfer_dtype": "float16"},
            {"pinned": True, "prefetch": "double_unsync", "xfer_dtype": "float16"},
            {"pinned": True, "prefetch": "double_synced", "xfer_dtype": "float16"},
            {"pinned": True, "prefetch": "double_synced", "xfer_dtype": "float16", "chunk_layers": 2},
            {"pinned": True, "prefetch": "none", "xfer_dtype": "float16", "chunk_layers": 2},
            {"pinned": False, "prefetch": "double_synced", "xfer_dtype": "float16", "chunk_layers": 2},
            {"pinned": True, "prefetch": "double_synced", "xfer_dtype": "float32", "chunk_layers": 2},
        ],
        objective=("seconds_per_step", "minimize", 3.0, 35.0),
        constraints=[
            {"metric": "correctness_passed", "op": "==", "value": True, "kind": "correctness"},
            {"metric": "max_rel_error", "op": "<=", "value": 5.0e-3, "kind": "quality"},
        ],
        expected_metrics=["seconds_per_step", "max_rel_error", "correctness_passed", "host_weight_mb"],
        extra_frozen=["bench/stress_check.py"],
        budget={"gpu_s": 270.0, "iterations": 8},
        vram=1500,
        instances=[inst("dev-3070ti", "dev", "rtx3070ti", "6x1024", 1,
                        {"layers": 6, "rows": 1024})] + finals("8x2048"),
    ),
}


def real_contract(tid: str, s: dict, d: Path) -> dict:
    metric, direction, min_gain, target = s["objective"]
    frozen = {"bench/bench.py": sha256_file(d / "bench" / "bench.py")}
    for extra in s.get("extra_frozen", []):
        frozen[extra] = sha256_file(d / extra)
    return {
        "task_id": tid, "category": s["category"], "kind": "real", "title": s["title"],
        "description": (d / "kernel.py").read_text().split('"""')[1].strip().splitlines()[0],
        "baseline": {"kind": "git_tree", "ref": baseline_tree(d), "modifiable": ["kernel.py", "rl_candidate.json"],
                     "protected": PROTECTED},
        "environment": {"packages": {"python": "3.12.11", "torch": "2.8.0+cu129", "cuda": "12.9"},
                        "driver": "615.71.09", "frozen_hashes": frozen},
        "devices": {"gpus": 1, "min_free_vram_mb": s["vram"], "exclusive": True, "topology": "single"},
        "budget": s["budget"],
        "objective": {"metric": metric, "direction": direction, "min_practical_gain_pct": min_gain,
                      "target_gain_pct": target},
        "constraints": s["constraints"],
        "expected_metrics": s["expected_metrics"],
        "measurement": {"input_rule": s["input_rule"], "seed": 0, "warmup": s["warmup"], "repeats": s["repeats"],
                        "sync": "cuda_events", "alternate_reference": True, "telemetry": TEL},
        "fidelity": [{"name": "small", "level": 2, "params": s["small"]}, {"name": "full", "level": 4, "params": {}}],
        "evaluator": {"name": f"rlbench2-{tid}", "version": "1", "path": "bench/bench.py"},
        "instances": s["instances"], "similarity_keys": ["shape", "device"], "params": s["params"],
        "knobs": s["knobs"], "proposals": s["proposals"],
    }


def emit(path: Path, doc: dict, check: bool) -> int:
    c = TaskContract.model_validate(doc)
    v = validate(c)
    text = "# Generated by scripts/phase9_contracts.py; do not edit by hand.\n" + yaml.safe_dump(
        c.model_dump(mode="json"), sort_keys=False, width=120)
    if check:
        cur = path.read_text() if path.exists() else ""
        stale = cur != text
        print(f"{path.parent.name}: {'STALE' if stale else 'ok'}{'; ' + '; '.join(v) if v else ''}")
        return int(stale or bool(v))
    path.write_text(text)
    print(f"{path.parent.name}: {c.content_hash()[:12]} {'; '.join(v) if v else 'valid'}")
    return int(bool(v))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    bad = 0
    for tid, s in REAL.items():
        d = TASKS / tid
        doc = real_contract(tid, s, d)
        bad += emit(d / "contract.yaml", doc, a.check)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
