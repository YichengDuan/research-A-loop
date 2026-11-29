"""PROTECTED rlbench-1 evaluator: kernel-attention (causal multi-head attention, float32 output).

Inputs: q, k, v ~ N(0, 1) of shape (batch, heads, seq, head_dim), generated on the GPU from `seed`.
Reference: float64 causal softmax attention. Timing: CUDA events around `inner` calls, `repeats` samples
after `warmup` calls, synchronized before reading.
"""

import json
import math
import os
import statistics
import sys

import torch

sys.path.insert(0, os.getcwd())
import kernel  # noqa: E402

EVALUATOR = "rlbench1-kernel-attention-1"
p = json.load(open(os.environ["RL_PARAMS_FILE"]))
b, h, s, d = int(p["batch"]), int(p["heads"]), int(p["seq"]), int(p["head_dim"])
warmup, repeats, inner = int(p["warmup"]), int(p["repeats"]), int(p.get("inner", 1))
assert torch.cuda.is_available(), "CUDA not available"
dev = torch.device("cuda")
g = torch.Generator(device=dev).manual_seed(int(p["seed"]))
q, k, v = (torch.randn(b, h, s, d, device=dev, generator=g) for _ in range(3))
qd, kd, vd = q.double(), k.double(), v.double()
att = (qd @ kd.transpose(-2, -1)) / math.sqrt(d)
att = att.masked_fill(~torch.ones(s, s, dtype=torch.bool, device=dev).tril(), float("-inf"))
ref = torch.softmax(att, dim=-1) @ vd
del att, qd, kd, vd

state = kernel.prepare(q, k, v)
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
                          and tuple(y.shape) == (b, h, s, d),
    "torch_peak_alloc_mb": torch.cuda.max_memory_allocated() / 2 ** 20,
    "device_name": torch.cuda.get_device_properties(0).name,
    "evaluator": EVALUATOR,
}
json.dump(metrics, open(os.environ["RL_METRICS_FILE"], "w"))
print(json.dumps({k_: v_ for k_, v_ in metrics.items() if k_ != "seconds_per_step_samples"}))
