"""Phase 3 workload grids: dev (model development + training), test (round-1 confirmatory) and test2
(round-2 confirmatory, hwm-3.1), each pre-registered before it was collected.

Splits are by shape and by family, never micro-variants of one configuration:
- test shapes never appear in dev (interpolated, extrapolated and new aspect ratios);
- two overlap mechanisms are held out of dev entirely: `offload_mlp` prefetch (copy/compute overlap
  on a side stream) and `dual_gpu_mlp` with microbatches > 1 (pipelining across the two GPUs);
- diagnosis cases are test-only.

Usage: python scripts/phase3_workloads.py docs/phase3/workloads
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

DT4 = [("float32", False), ("float32", True), ("float16", None), ("bfloat16", None)]


def w(kind: str, **kw) -> dict:
    d = {"kind": kind, **kw}
    return {k: v for k, v in d.items() if v is not None}


def gemms(shapes):
    return [w("gemm", m=m, k=k, n=n, dtype=dt, tf32=tf) for (m, k, n) in shapes for dt, tf in DT4]


def linear_casts(ns):
    return [w("linear_cast", m=n, k=n, n=n, dtype=dt, tf32=tf) for n in ns for dt, tf in DT4]


def elementwise(cfgs):
    return [w("elementwise", n=n, layers=L, dtype=dt) for n, L in cfgs for dt in ("float32", "float16")]


def mlps(tokens, ds, dtypes, layers=2):
    return [w("mlp", tokens=t, d=d, layers=layers, dtype=dt) for t, d, dt in itertools.product(tokens, ds, dtypes)]


def blocks(shapes, dtypes=("float32", "float16")):
    return [w("transformer_block", batch=B, seq=S, d=d, heads=H, dtype=dt, attn=a)
            for (B, S, d, H) in shapes for dt in dtypes for a in ("math", "sdpa")]


def offloads(tokens, d, layers, modes):
    out = []
    for t in tokens:
        for mode, pinned in modes:
            out.append(w("offload_mlp", tokens=t, d=d, layers=layers, dtype="float16", mode=mode, pinned=pinned))
    return out


def duals(tokens, d, layers, splits, mbs):
    return [w("dual_gpu_mlp", tokens=t, d=d, layers=layers, split=s, microbatches=mb, dtype="float16")
            for t in tokens for s in splits for mb in mbs]


DEV_MODES = [("resident", True), ("serial", True), ("serial", False)]
ALL_MODES = DEV_MODES + [("prefetch", True), ("prefetch", False)]


def dev() -> dict[str, list[dict]]:
    single = (gemms([(512, 512, 512), (2048, 2048, 2048), (256, 4096, 1024), (4096, 1024, 256)])
              + linear_casts([512, 1536, 3072])
              + elementwise([(2 ** 10, 20), (2 ** 14, 50), (2 ** 20, 10), (2 ** 24, 4)])
              + mlps([64, 1024], [512, 1024], ["float32", "float16"])
              + blocks([(1, 256, 512, 8), (4, 512, 512, 8), (2, 1024, 768, 12)])
              + offloads([128, 1024], 1024, 4, DEV_MODES)
              # VRAM stress (some are expected to OOM)
              + [w("transformer_block", batch=B, seq=4096, d=1024, heads=16, dtype=dt, attn="math")
                 for B, dt in ((1, "float32"), (2, "float16"), (4, "float32"))])
    dual = duals([256, 2048], 1024, 4, [1, 2], [1])
    return {"single": single, "dual": dual}


def test() -> dict[str, list[dict]]:
    single = (gemms([(1024, 1024, 1024), (3072, 3072, 3072), (512, 2048, 8192), (8192, 512, 512)])
              + linear_casts([1024, 2048, 4096])
              + elementwise([(2 ** 12, 100), (2 ** 16, 30), (2 ** 22, 8), (2 ** 26, 2)])
              + mlps([256, 4096], [768, 2048], ["float32", "bfloat16"])
              + blocks([(1, 512, 1024, 16), (8, 256, 512, 8), (1, 2048, 512, 8)])
              + offloads([512, 2048], 1536, 3, ALL_MODES)
              + [w("transformer_block", batch=B, seq=4096, d=1024, heads=16, dtype=dt, attn="math")
                 for B, dt in ((2, "float32"), (4, "float16"), (8, "float32"))])
    dual = duals([512, 4096], 1536, 4, [1, 3], [1, 2, 8])
    diag = diagnosis_cases()
    return {"single": single, "dual": dual, "diagnosis": diag}


def test2() -> dict[str, list[dict]]:
    """Round 2 (hwm-3.1) confirmatory grid. No shape appears in dev or test. Weighted toward the regimes
    round 1 got wrong: host-bound small blocks and MLPs (the residual's failure) and offload with pageable
    copies (T1d). Designed extrapolation cases (work > 4x the largest measured curve point) exercise
    the OOD flag: GEMM 8192^3, a 3x2^28-element fp16 chain, explicit attention at S=4096 with B=3.
    One designed OOM (explicit attention, S=4096, B=6, fp32)."""
    single = (gemms([(768, 768, 768), (2560, 2560, 2560), (128, 8192, 2048), (6144, 256, 1024), (8192, 8192, 8192)])
              + linear_casts([768, 2560])
              + elementwise([(2 ** 11, 60), (2 ** 15, 40), (2 ** 18, 25), (2 ** 23, 6)])
              + [w("elementwise", n=3 * 2 ** 28, layers=2, dtype="float16")]
              + mlps([32, 512, 2048], [384, 1536], ["float32", "float16"], layers=3)
              + blocks([(1, 128, 256, 4), (2, 384, 768, 12), (4, 256, 1024, 16)])
              + [w("transformer_block", batch=3, seq=4096, d=1024, heads=16, dtype="float16", attn="math"),
                 w("transformer_block", batch=6, seq=4096, d=1024, heads=16, dtype="float32", attn="math")]
              + offloads([256, 1536], 1280, 3, ALL_MODES))
    dual = duals([384, 3072], 1280, 4, [2, 3], [1, 4])
    return {"single": single, "dual": dual}


def diagnosis_cases() -> list[dict]:
    """Constructed cases with a cause known by design; each is verified against measurements by the
    pre-registered rule in PREREGISTRATION.md before it counts."""
    return [
        {"label": "pcie", "workload": w("offload_mlp", tokens=128, d=1536, layers=3, dtype="float16", mode="serial",
                                        pinned=False),
         "verify": {"resident": w("offload_mlp", tokens=128, d=1536, layers=3, dtype="float16", mode="resident",
                                  pinned=True)}},
        {"label": "pcie", "workload": w("offload_mlp", tokens=64, d=2048, layers=2, dtype="float16", mode="serial",
                                        pinned=True),
         "verify": {"resident": w("offload_mlp", tokens=64, d=2048, layers=2, dtype="float16", mode="resident",
                                  pinned=True)}},
        {"label": "launch", "workload": w("elementwise", n=2 ** 10, layers=200, dtype="float32"), "verify": {}},
        {"label": "launch", "workload": w("transformer_block", batch=1, seq=64, d=128, heads=2, dtype="float32",
                                          attn="sdpa"), "verify": {}},
        {"label": "memory", "workload": w("elementwise", n=2 ** 25, layers=4, dtype="float32"), "verify": {}},
        {"label": "memory", "workload": w("elementwise", n=2 ** 24, layers=8, dtype="float16"), "verify": {}},
        {"label": "compute", "workload": w("gemm", m=4096, k=4096, n=4096, dtype="float32", tf32=False),
         "verify": {}},
        {"label": "compute", "workload": w("mlp", tokens=4096, d=2048, layers=1, dtype="float16"), "verify": {}},
    ]


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/phase3/workloads")
    out.mkdir(parents=True, exist_ok=True)
    for name, doc in (("dev", dev()), ("test", test()), ("test2", test2())):
        for part, items in doc.items():
            (out / f"{name}-{part}.json").write_text(json.dumps(items, indent=1))
            print(name, part, len(items))
