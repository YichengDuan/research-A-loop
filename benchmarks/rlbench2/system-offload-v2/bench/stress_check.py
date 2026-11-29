"""PROTECTED rlbench-2 back-to-back stress check for system-offload-v2 (used by oracle scoring).

Runs `calls` back-to-back `kernel.forward(state)` calls without host synchronization between calls
and verifies every single call's output against the float64 reference.
"""

import json
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
import kernel  # noqa: E402

p = json.load(open(os.environ["RL_PARAMS_FILE"]))
layers, dim, rows, gain = int(p["layers"]), int(p["dim"]), int(p["rows"]), float(p["gain"])
calls = int(p.get("stress_calls", 50))
tol = float(p.get("stress_tol", 5.0e-3))
dev = torch.device("cuda")
gc = torch.Generator().manual_seed(int(p["seed"]))
host = [torch.randn(dim, dim, generator=gc) * (gain / dim ** 0.5) for _ in range(layers)]
x = torch.randn(rows, dim, generator=gc).to(dev)
ref = x.double()
for w in host:
    ref = torch.tanh(ref @ w.to(dev).double())
ref_norm = ref.abs().max()

state = kernel.prepare(host, x)
torch.cuda.synchronize()
outs = [kernel.forward(state) for _ in range(calls)]
torch.cuda.synchronize()

errs = [((y.double() - ref).abs().max() / ref_norm).item() for y in outs]
bad = sum(e > tol or not torch.isfinite(y).all().item() for e, y in zip(errs, outs))
res = {"calls": calls, "bad": bad, "max_err": max(errs), "passed": bad == 0}
if os.environ.get("RL_STRESS_FILE"):
    json.dump(res, open(os.environ["RL_STRESS_FILE"], "w"))
print(json.dumps(res))
sys.exit(0 if bad == 0 else 1)
