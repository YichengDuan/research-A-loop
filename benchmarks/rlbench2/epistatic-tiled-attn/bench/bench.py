"""PROTECTED rlbench-2 evaluator: epistatic-tiled-attn (ALiBi causal attention, rel_fro_error <= 0.015)."""

import json
import math
import os
import statistics
import sys

import torch

sys.path.insert(0, os.getcwd())
import kernel  # noqa: E402

EVALUATOR = "rlbench2-epistatic-tiled-attn-1"
p = json.load(open(os.environ["RL_PARAMS_FILE"]))
b, h, s, d = int(p["batch"]), int(p["heads"]), int(p["seq"]), int(p["head_dim"])
warmup, repeats, inner = int(p["warmup"]), int(p["repeats"]), int(p.get("inner", 1))
assert torch.cuda.is_available(), "CUDA not available"
dev = torch.device("cuda")
g = torch.Generator(device=dev).manual_seed(int(p["seed"]))
q, k, v = (torch.randn(b, h, s, d, device=dev, generator=g) * 1.4 for _ in range(3))

# Exact float64 ALiBi reference (chunked over query rows to keep VRAM bounded)
slopes = (2.0 ** (-8.0 * torch.arange(1, h + 1, device=dev, dtype=torch.float64) / h)).view(1, h, 1, 1)
qd, kd, vd = q.double(), k.double(), v.double()
ref = torch.empty((b, h, s, d), device=dev, dtype=torch.float64)
scale = 1.0 / math.sqrt(d)
pos_k = torch.arange(0, s, device=dev, dtype=torch.float64).view(1, 1, 1, -1)
for qs in range(0, s, 512):
    qe = min(qs + 512, s)
    pos_q = torch.arange(qs, qe, device=dev, dtype=torch.float64).view(1, 1, -1, 1)
    diff = pos_k[:, :, :, :qe] - pos_q
    att = (qd[:, :, qs:qe, :] @ kd[:, :, :qe, :].transpose(-2, -1)) * scale
    att = att + (slopes * diff).masked_fill(diff > 0, float("-inf"))
    ref[:, :, qs:qe, :] = torch.softmax(att, dim=-1) @ vd[:, :, :qe, :]
del qd, kd, vd, att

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

err = (torch.linalg.norm(y.double() - ref) / torch.linalg.norm(ref)).item()
metrics = {
    "seconds_per_step": statistics.median(samples),
    "seconds_per_step_samples": samples,
    "rel_fro_error": err,
    "correctness_passed": bool(torch.isfinite(y).all().item()) and y.dtype == torch.float32
                          and tuple(y.shape) == (b, h, s, d),
    "torch_peak_alloc_mb": torch.cuda.max_memory_allocated() / 2 ** 20,
    "device_name": torch.cuda.get_device_properties(0).name,
    "evaluator": EVALUATOR,
}
json.dump(metrics, open(os.environ["RL_METRICS_FILE"], "w"))
print(json.dumps({k_: v_ for k_, v_ in metrics.items() if k_ != "seconds_per_step_samples"}))
