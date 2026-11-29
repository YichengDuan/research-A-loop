"""PROTECTED rlbench-1 evaluator: kernel-norm (LayerNorm over the last dimension, float32 output).

Inputs: x = 3 + 2 * N(0, 1) of shape (rows, hidden), weight = 1 + 0.1 N(0, 1), bias = 0.1 N(0, 1), generated on
the GPU from `seed` (the offset makes naive low-precision variance computation lossy, as in real activations).
Reference: float64. Timing: CUDA events around `inner` calls, `repeats` samples after `warmup` calls.
"""

import json
import os
import statistics
import sys

import torch

sys.path.insert(0, os.getcwd())
import kernel  # noqa: E402

EVALUATOR = "rlbench1-kernel-norm-1"
EPS = 1e-5
p = json.load(open(os.environ["RL_PARAMS_FILE"]))
rows, hidden = int(p["rows"]), int(p["hidden"])
warmup, repeats, inner = int(p["warmup"]), int(p["repeats"]), int(p.get("inner", 1))
assert torch.cuda.is_available(), "CUDA not available"
dev = torch.device("cuda")
g = torch.Generator(device=dev).manual_seed(int(p["seed"]))
x = 3.0 + 2.0 * torch.randn(rows, hidden, device=dev, generator=g)
w = 1.0 + 0.1 * torch.randn(hidden, device=dev, generator=g)
bias = 0.1 * torch.randn(hidden, device=dev, generator=g)
xd = x.double()
mu = xd.mean(-1, keepdim=True)
var = ((xd - mu) ** 2).mean(-1, keepdim=True)
ref = (xd - mu) / torch.sqrt(var + EPS) * w.double() + bias.double()
del xd, mu, var

state = kernel.prepare(x, w, bias)
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
for _ in range(warmup):
    y = kernel.forward(state)
torch.cuda.synchronize()
samples = []
for _ in range(repeats):
    s0, e0 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s0.record()
    for _ in range(inner):
        y = kernel.forward(state)
    e0.record()
    torch.cuda.synchronize()
    samples.append(s0.elapsed_time(e0) / 1000.0 / inner)

err = ((y.double() - ref).abs().max() / ref.abs().max()).item()
metrics = {
    "seconds_per_step": statistics.median(samples),
    "seconds_per_step_samples": samples,
    "max_rel_error": err,
    "correctness_passed": bool(torch.isfinite(y).all().item()) and y.dtype == torch.float32
                          and tuple(y.shape) == (rows, hidden),
    "torch_peak_alloc_mb": torch.cuda.max_memory_allocated() / 2 ** 20,
    "device_name": torch.cuda.get_device_properties(0).name,
    "evaluator": EVALUATOR,
}
json.dump(metrics, open(os.environ["RL_METRICS_FILE"], "w"))
print(json.dumps({k_: v_ for k_, v_ in metrics.items() if k_ != "seconds_per_step_samples"}))
