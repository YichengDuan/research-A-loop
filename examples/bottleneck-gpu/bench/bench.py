"""PROTECTED benchmark of the synthetic bottleneck pipeline (Phase 4 M4.1 / M4.2 real checks).

Params: xfer_mb (host->device bytes per step), n_small (elementwise chain length), m (matmul size),
warmup, repeats, seed. CUDA events around each step, synchronize before reading. Correctness is
checked against an unfused float32 reference of the same step.
"""

import json
import os
import statistics
import sys

import torch

sys.path.insert(0, os.getcwd())
import kernel  # noqa: E402

p = json.load(open(os.environ["RL_PARAMS_FILE"]))
xfer_mb, n_small, m = float(p.get("xfer_mb", 2)), int(p.get("n_small", 20)), int(p.get("m", 512))
warmup, repeats = int(p.get("warmup", 3)), int(p.get("repeats", 15))
torch.manual_seed(int(p.get("seed", 0)))
assert torch.cuda.is_available(), "CUDA not available"
dev = torch.device("cuda")
host = kernel.prepare(torch.randn(int(xfer_mb * 2**20 / 4)))
y0 = torch.rand(4096, device=dev)
a = torch.randn(m, m, device=dev) / m**0.5
b = torch.randn(m, m, device=dev)

# reference (float32, unfused) for the numerical check
yr = y0.clone()
for _ in range(n_small):
    yr = yr * 1.0001 + 0.0001
zr = a.double() @ b.double()

for _ in range(warmup):
    kernel.step(host, y0, a, b, n_small)
torch.cuda.synchronize()
samples = []
for _ in range(repeats):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    x, y, z = kernel.step(host, y0, a, b, n_small)
    e.record()
    torch.cuda.synchronize()
    samples.append(s.elapsed_time(e) / 1000.0)

y_err = ((y - yr).abs().max() / yr.abs().max()).item()
z_err = ((z.double() - zr).abs().max() / zr.abs().max()).item()
metrics = {
    "seconds_per_step": statistics.median(samples),
    "seconds_per_step_samples": samples,
    "max_rel_error": max(y_err, z_err),
    "correctness_passed": bool(torch.isfinite(z).all().item() and torch.isfinite(y).all().item()
                               and x.numel() == host.numel()),
    "device_name": torch.cuda.get_device_properties(0).name,
}
json.dump(metrics, open(os.environ["RL_METRICS_FILE"], "w"))
print(json.dumps({k: v for k, v in metrics.items() if k != "seconds_per_step_samples"}))
