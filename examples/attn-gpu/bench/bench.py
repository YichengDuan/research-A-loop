"""PROTECTED GPU benchmark harness for the attention block.

Warmup, then CUDA events around each repeat, synchronized before reading. The reference output
is computed in float64 by a fixed implementation inside this file (not by kernel.py).
"""

import json
import math
import os
import statistics
import sys

import torch

sys.path.insert(0, os.getcwd())
import kernel  # noqa: E402

p = json.load(open(os.environ["RL_PARAMS_FILE"]))
B, T, C, H = int(p.get("batch", 4)), int(p.get("seq", 1024)), int(p.get("dim", 512)), int(p.get("heads", 8))
warmup, repeats = int(p.get("warmup", 5)), int(p.get("repeats", 20))
torch.manual_seed(int(p.get("seed", 0)))
assert torch.cuda.is_available(), "CUDA not available"
dev = torch.device("cuda")
x = torch.randn(B, T, C, device=dev)
w_qkv = torch.randn(C, 3 * C, device=dev) / C**0.5
w_out = torch.randn(C, C, device=dev) / C**0.5


def reference(x, w_qkv, w_out, n_heads):
    x, w_qkv, w_out = x.double(), w_qkv.double(), w_out.double()
    Bx, Tx, Cx = x.shape
    D = Cx // n_heads
    q, k, v = (x @ w_qkv).split(Cx, dim=-1)
    q, k, v = (t.view(Bx, Tx, n_heads, D).transpose(1, 2) for t in (q, k, v))
    s = q @ k.transpose(-1, -2) / math.sqrt(D)
    s = s.masked_fill(torch.triu(torch.ones(Tx, Tx, dtype=torch.bool, device=x.device), 1), float("-inf"))
    o = torch.softmax(s, dim=-1) @ v
    return o.transpose(1, 2).reshape(Bx, Tx, Cx) @ w_out


ref = reference(x, w_qkv, w_out, H)
torch.cuda.reset_peak_memory_stats()
for _ in range(warmup):
    kernel.forward(x, w_qkv, w_out, H)
torch.cuda.synchronize()
samples = []
for _ in range(repeats):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    y = kernel.forward(x, w_qkv, w_out, H)
    e.record()
    torch.cuda.synchronize()
    samples.append(s.elapsed_time(e) / 1000.0)

ok = tuple(y.shape) == (B, T, C) and bool(torch.isfinite(y).all().item())
err = ((y.double() - ref).abs().max() / ref.abs().max()).item() if ok else float("inf")
metrics = {
    "seconds_per_step": statistics.median(samples),
    "seconds_per_step_samples": samples,
    "max_rel_error": err,
    "correctness_passed": ok,
    "output_dtype_float32": y.dtype == torch.float32,
    "torch_peak_alloc_mb": torch.cuda.max_memory_allocated() / 2**20,
    "device_name": torch.cuda.get_device_properties(0).name,
}
json.dump(metrics, open(os.environ["RL_METRICS_FILE"], "w"))
print(json.dumps(metrics))
