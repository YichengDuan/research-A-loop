"""Phase 8 exploratory check: does the rlbench-1 system-offload prefetch path corrupt back-to-back outputs?

The Phase 8 ResearchLoop reviewer rejected `pinned + prefetch` on system-offload. Its reason: the frozen kernel.py
creates new "buffer free" events in every forward() call, so the next call's first two copies into the shared
device buffers do not wait for the previous call's reads. bench.py's warm-up runs forward() back-to-back and never
checks those outputs; the timed samples synchronize after each call, so they cannot show it.

This script reproduces the evaluator's inputs and calls forward() N times back-to-back without a host sync,
cloning every output on the compute stream. It then compares each output with the float64 reference, and repeats
the test with a synchronize after every call as the control. The frozen task files are imported, never modified.

    CUDA_VISIBLE_DEVICES=<uuid> <torch python> scripts/phase8_offload_race.py [--n 200]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

import torch

TASK = Path(__file__).resolve().parents[1] / "benchmarks" / "rlbench1" / "system-offload"


def load_kernel(cfg: dict) -> object:
    d = Path(tempfile.mkdtemp(prefix="rlb8-race-"))
    (d / "kernel.py").write_text((TASK / "kernel.py").read_text())  # byte-identical copy of the frozen kernel
    (d / "rl_candidate.json").write_text(json.dumps(cfg))
    spec = importlib.util.spec_from_file_location(f"kernel_{abs(hash(json.dumps(cfg)))}", d / "kernel.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--dim", type=int, default=2048)
    ap.add_argument("--rows", type=int, default=2048)
    a = ap.parse_args()
    dev = torch.device("cuda")
    gc = torch.Generator().manual_seed(0)
    host = [torch.randn(a.dim, a.dim, generator=gc) * (1.5 / a.dim ** 0.5) for _ in range(a.layers)]
    x = torch.randn(a.rows, a.dim, generator=gc).to(dev)
    ref = x.double()
    for w in host:
        ref = torch.tanh(ref @ w.to(dev).double())
    out = {"device": torch.cuda.get_device_name(0), "n": a.n, "tolerance": 5e-3, "results": {}}
    for pinned, xd in [(pn, x_) for pn in (True, False) for x_ in ("float32", "float16")]:
        cfg = {"pinned": pinned, "prefetch": True, "xfer_dtype": xd}
        k = load_kernel(cfg)
        st = k.prepare(host, x)
        torch.cuda.synchronize()
        for mode in ("back_to_back", "synchronized"):
            ys = []
            for _ in range(a.n):
                ys.append(k.forward(st).clone())
                if mode == "synchronized":
                    torch.cuda.synchronize()
            torch.cuda.synchronize()
            errs = [((y.double() - ref).abs().max() / ref.abs().max()).item() for y in ys]
            out["results"][f"{'pinned' if pinned else 'pageable'}/{xd}/{mode}"] = {
                "max_err": max(errs), "median_err": sorted(errs)[len(errs) // 2], "bad": sum(e > 5e-3 for e in errs)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.exit(main())
