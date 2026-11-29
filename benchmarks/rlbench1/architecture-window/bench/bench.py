"""PROTECTED rlbench-1 evaluator: architecture-window (causal attention with ALiBi bias; quality vs the full model).

Inputs: q, k, v ~ N(0, 1) of shape (batch, heads, seq, head_dim) from `seed`; per-head ALiBi slopes
2^(-8 (h + 1) / heads). Reference: the full model (every earlier position, bias -slope * distance) in float64,
computed one batch element at a time. Quality: relative Frobenius error of the candidate's output against it.
Timing: CUDA events around `inner` calls, `repeats` samples after `warmup` calls.
"""

import json
import math
import os
import statistics
import sys

import torch

sys.path.insert(0, os.getcwd())
import kernel  # noqa: E402

EVALUATOR = "rlbench1-architecture-window-1"
p = json.load(open(os.environ["RL_PARAMS_FILE"]))
b, h, s, d = int(p["batch"]), int(p["heads"]), int(p["seq"]), int(p["head_dim"])
warmup, repeats, inner = int(p["warmup"]), int(p["repeats"]), int(p.get("inner", 1))
assert torch.cuda.is_available(), "CUDA not available"
dev = torch.device("cuda")
g = torch.Generator(device=dev).manual_seed(int(p["seed"]))
q, k, v = (torch.randn(b, h, s, d, device=dev, generator=g) for _ in range(3))
slopes = torch.tensor([2.0 ** (-8.0 * (i + 1) / h) for i in range(h)], device=dev)
i = torch.arange(s, device=dev)
dist = (i[:, None] - i[None, :]).double()
bias = (-slopes.double()[:, None, None] * dist).masked_fill(dist < 0, float("-inf"))  # (h, s, s)
ref = torch.empty(b, h, s, d, dtype=torch.float64, device=dev)
for bi in range(b):
    a = (q[bi].double() @ k[bi].double().transpose(-2, -1)) / math.sqrt(d) + bias
    ref[bi] = torch.softmax(a, dim=-1) @ v[bi].double()
del bias, dist, a

state = kernel.prepare(q, k, v, slopes)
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

rel_fro = ((y.double() - ref).norm() / ref.norm()).item()
metrics = {
    "seconds_per_step": statistics.median(samples),
    "seconds_per_step_samples": samples,
    "rel_fro_error": rel_fro,
    "correctness_passed": bool(torch.isfinite(y).all().item()) and y.dtype == torch.float32
                          and tuple(y.shape) == (b, h, s, d),
    "torch_peak_alloc_mb": torch.cuda.max_memory_allocated() / 2 ** 20,
    "device_name": torch.cuda.get_device_properties(0).name,
    "evaluator": EVALUATOR,
}
json.dump(metrics, open(os.environ["RL_METRICS_FILE"], "w"))
print(json.dumps({k_: v_ for k_, v_ in metrics.items() if k_ != "seconds_per_step_samples"}))
