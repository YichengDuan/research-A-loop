"""PROTECTED GPU benchmark harness.

Correct CUDA timing: warmup, then CUDA events around each repeat, synchronize before reading.
Reference output is computed in float64. Peak allocator memory is self-reported as
`torch_peak_alloc_mb`; the runtime separately measures process VRAM via NVML.
"""

import json
import os
import statistics
import sys

import torch

sys.path.insert(0, os.getcwd())
import kernel  # noqa: E402

p = json.load(open(os.environ["RL_PARAMS_FILE"]))
m, k, n = int(p.get("m", 4096)), int(p.get("k", 4096)), int(p.get("n", 4096))
warmup, repeats = int(p.get("warmup", 5)), int(p.get("repeats", 20))
torch.manual_seed(int(p.get("seed", 0)))
assert torch.cuda.is_available(), "CUDA not available"
dev = torch.device("cuda")
x = torch.randn(m, k, device=dev)
w = torch.randn(k, n, device=dev) / k**0.5
ref = (x.double() @ w.double())

torch.cuda.reset_peak_memory_stats()
for _ in range(warmup):
    kernel.forward(x, w)
torch.cuda.synchronize()
samples = []
for _ in range(repeats):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    y = kernel.forward(x, w)
    e.record()
    torch.cuda.synchronize()
    samples.append(s.elapsed_time(e) / 1000.0)

err = ((y.double() - ref).abs().max() / ref.abs().max()).item()
props = torch.cuda.get_device_properties(0)
metrics = {
    "seconds_per_step": statistics.median(samples),
    "seconds_per_step_samples": samples,
    "tflops": 2 * m * k * n / statistics.median(samples) / 1e12,
    "max_rel_error": err,
    "correctness_passed": bool(torch.isfinite(y).all().item()),
    "torch_peak_alloc_mb": torch.cuda.max_memory_allocated() / 2**20,
    "device_name": props.name,
}
json.dump(metrics, open(os.environ["RL_METRICS_FILE"], "w"))
print(json.dumps(metrics))
