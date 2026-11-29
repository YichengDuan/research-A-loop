"""PROTECTED rlbench-1 evaluator: kernel-gemm (y = x @ w, float32 output).

Inputs: x ~ N(0, 1) of shape (m, k), w ~ N(0, 1/k) of shape (k, n), generated on the GPU from `seed`.
Reference: float64 on the GPU. Timing: `warmup` untimed calls, then `repeats` samples, each `inner` calls
between two CUDA events, synchronized before reading. Metrics are written to $RL_METRICS_FILE.
"""

import json
import os
import statistics
import sys

import torch

sys.path.insert(0, os.getcwd())
import kernel  # noqa: E402

EVALUATOR = "rlbench1-kernel-gemm-1"
p = json.load(open(os.environ["RL_PARAMS_FILE"]))
m, k, n = int(p["m"]), int(p["k"]), int(p["n"])
warmup, repeats, inner = int(p["warmup"]), int(p["repeats"]), int(p.get("inner", 1))
assert torch.cuda.is_available(), "CUDA not available"
dev = torch.device("cuda")
g = torch.Generator(device=dev).manual_seed(int(p["seed"]))
x = torch.randn(m, k, device=dev, generator=g)
w = torch.randn(k, n, device=dev, generator=g) / k ** 0.5
ref = x.double() @ w.double()

state = kernel.prepare(x, w)
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
for _ in range(warmup):
    y = kernel.forward(state)
torch.cuda.synchronize()
samples = []
for _ in range(repeats):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(inner):
        y = kernel.forward(state)
    e.record()
    torch.cuda.synchronize()
    samples.append(s.elapsed_time(e) / 1000.0 / inner)

err = ((y.double() - ref).abs().max() / ref.abs().max()).item()
metrics = {
    "seconds_per_step": statistics.median(samples),
    "seconds_per_step_samples": samples,
    "max_rel_error": err,
    "correctness_passed": bool(torch.isfinite(y).all().item()) and y.dtype == torch.float32
                          and tuple(y.shape) == (m, n),
    "torch_peak_alloc_mb": torch.cuda.max_memory_allocated() / 2 ** 20,
    "device_name": torch.cuda.get_device_properties(0).name,
    "evaluator": EVALUATOR,
}
json.dump(metrics, open(os.environ["RL_METRICS_FILE"], "w"))
print(json.dumps({k_: v for k_, v in metrics.items() if k_ != "seconds_per_step_samples"}))
