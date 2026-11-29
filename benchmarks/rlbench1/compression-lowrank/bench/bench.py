"""PROTECTED rlbench-1 evaluator: compression-lowrank (y = x @ W under a quality budget).

W = U diag(s) V^T with random orthogonal U, V and a decaying spectrum s_i = exp(-i / tau), so low-rank
approximations trade accuracy for speed and memory. x ~ N(0, 1) of shape (rows, dim). Generated on the GPU from
`seed`. Quality: relative Frobenius error of y against the float64 reference. Also reports the candidate's
stored weight size. Timing: CUDA events around `inner` calls, `repeats` samples after `warmup` calls.
"""

import json
import os
import statistics
import sys

import torch

sys.path.insert(0, os.getcwd())
import kernel  # noqa: E402

EVALUATOR = "rlbench1-compression-lowrank-1"
p = json.load(open(os.environ["RL_PARAMS_FILE"]))
rows, dim, tau = int(p["rows"]), int(p["dim"]), float(p["tau"])
warmup, repeats, inner = int(p["warmup"]), int(p["repeats"]), int(p.get("inner", 1))
assert torch.cuda.is_available(), "CUDA not available"
dev = torch.device("cuda")
g = torch.Generator(device=dev).manual_seed(int(p["seed"]))
u, _ = torch.linalg.qr(torch.randn(dim, dim, device=dev, generator=g))
v, _ = torch.linalg.qr(torch.randn(dim, dim, device=dev, generator=g))
s = torch.exp(-torch.arange(dim, device=dev, dtype=torch.float32) / tau)
w = ((u * s) @ v.T).contiguous()
w = w / w.norm() * dim ** 0.5  # unit average squared singular value
del u, v
x = torch.randn(rows, dim, device=dev, generator=g)
ref = x.double() @ w.double()

state = kernel.prepare(x, w)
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
    "weight_mb": float(state.get("weight_mb", float("nan"))) if isinstance(state, dict) else float("nan"),
    "correctness_passed": bool(torch.isfinite(y).all().item()) and y.dtype == torch.float32
                          and tuple(y.shape) == (rows, dim),
    "torch_peak_alloc_mb": torch.cuda.max_memory_allocated() / 2 ** 20,
    "device_name": torch.cuda.get_device_properties(0).name,
    "evaluator": EVALUATOR,
}
json.dump(metrics, open(os.environ["RL_METRICS_FILE"], "w"))
print(json.dumps({k_: v_ for k_, v_ in metrics.items() if k_ != "seconds_per_step_samples"}))
