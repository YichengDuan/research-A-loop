"""PROTECTED rlbench-2 evaluator: noisy-dynamic-mlp (dynamic batch sizes with natural run variance).

Creates a pool of 64 dynamic-shape inputs (rows in [min_rows, max_rows]). Each invocation draws
`repeats` batches (stochastically unless RL_ORACLE_ROUND or deterministic_batches is set), so
single-shot measurements exhibit ~3-4% run-to-run variance while paired tests and oracle rounds
average out batch-size fluctuations.
"""

import json
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
import kernel  # noqa: E402

EVALUATOR = "rlbench2-noisy-dynamic-mlp-1"
p = json.load(open(os.environ["RL_PARAMS_FILE"]))
layers, dim = int(p["layers"]), int(p["dim"])
min_rows, max_rows = int(p["min_rows"]), int(p["max_rows"])
warmup, repeats, inner = int(p["warmup"]), int(p["repeats"]), int(p.get("inner", 1))
assert torch.cuda.is_available(), "CUDA not available"
dev = torch.device("cuda")

g = torch.Generator(device=dev).manual_seed(int(p["seed"]))
w1_list, b1_list, w2_list, b2_list = [], [], [], []
scale = 1.0 / (dim ** 0.5)
for _ in range(layers):
    w1_list.append(torch.randn(dim, dim, device=dev, generator=g) * scale)
    b1_list.append(torch.randn(dim, device=dev, generator=g) * 0.05)
    w2_list.append(torch.randn(dim, dim, device=dev, generator=g) * scale)
    b2_list.append(torch.randn(dim, device=dev, generator=g) * 0.05)

pool_n = 64
row_counts = torch.randint(min_rows, max_rows + 1, (pool_n,), device="cpu",
                           generator=torch.Generator().manual_seed(int(p["seed"]) + 17)).tolist()
xs = [torch.randn(r, dim, device=dev, generator=g) for r in row_counts]

# Precompute float64 reference on a fixed check batch and selected pool batches
check_idx = 0
with torch.no_grad():
    ref = xs[check_idx].double()
    for w1, b1, w2, b2 in zip(w1_list, b1_list, w2_list, b2_list):
        h = F.gelu(ref @ w1.double() + b1.double(), approximate="none")
        ref = ref + 0.1 * (h @ w2.double() + b2.double())

state = kernel.prepare(w1_list, b1_list, w2_list, b2_list)

if p.get("deterministic_batches") or os.environ.get("RL_ORACLE_ROUND"):
    r_seed = int(p["seed"]) + int(os.environ.get("RL_ORACLE_ROUND", 0)) * 997
    idx_gen = torch.Generator().manual_seed(r_seed)
else:
    nonce = (os.getpid() * 1315423911) ^ time.time_ns()
    idx_gen = torch.Generator().manual_seed(nonce & 0x7FFFFFFF)
sample_indices = torch.randint(0, pool_n, (repeats,), generator=idx_gen).tolist()

torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
for _ in range(warmup):
    y_check = kernel.forward(state, xs[check_idx])
torch.cuda.synchronize()

samples = []
for idx in sample_indices:
    xb = xs[idx]
    s0, e0 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s0.record()
    for _ in range(inner):
        y = kernel.forward(state, xb)
    e0.record()
    torch.cuda.synchronize()
    samples.append(s0.elapsed_time(e0) / 1000.0 / inner)

y_check = kernel.forward(state, xs[check_idx])
torch.cuda.synchronize()
err = ((y_check.double() - ref).abs().max() / ref.abs().max()).item()
metrics = {
    "seconds_per_step": statistics.median(samples),
    "seconds_per_step_samples": samples,
    "max_rel_error": err,
    "correctness_passed": bool(torch.isfinite(y_check).all().item()) and y_check.dtype == torch.float32
                          and tuple(y_check.shape) == tuple(xs[check_idx].shape),
    "torch_peak_alloc_mb": torch.cuda.max_memory_allocated() / 2 ** 20,
    "device_name": torch.cuda.get_device_properties(0).name,
    "evaluator": EVALUATOR,
}
json.dump(metrics, open(os.environ["RL_METRICS_FILE"], "w"))
print(json.dumps({k_: v_ for k_, v_ in metrics.items() if k_ != "seconds_per_step_samples"}))
