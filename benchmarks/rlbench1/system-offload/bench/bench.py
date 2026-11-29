"""PROTECTED rlbench-1 evaluator: system-offload (an MLP whose weights are streamed from host memory).

`layers` weights W_l ~ N(0, gain^2 / dim) of shape (dim, dim) are created in host memory (float32, CPU generator
seeded by `seed`); x ~ N(0, 1) of shape (rows, dim) on the GPU. One step: y = tanh(y @ W_l) for every layer,
including the host-to-device weight transfers. Reference: float64 on the GPU from the float32 weights.
Timing: CUDA events around `inner` steps, `repeats` samples after `warmup` steps (the default stream waits for
every copy, so all transfers are inside the timed region). Also reports the host memory held by the weights.
"""

import json
import os
import statistics
import sys

import torch

sys.path.insert(0, os.getcwd())
import kernel  # noqa: E402

EVALUATOR = "rlbench1-system-offload-1"
p = json.load(open(os.environ["RL_PARAMS_FILE"]))
layers, dim, rows, gain = int(p["layers"]), int(p["dim"]), int(p["rows"]), float(p["gain"])
warmup, repeats, inner = int(p["warmup"]), int(p["repeats"]), int(p.get("inner", 1))
assert torch.cuda.is_available(), "CUDA not available"
dev = torch.device("cuda")
gc = torch.Generator().manual_seed(int(p["seed"]))
host = [torch.randn(dim, dim, generator=gc) * (gain / dim ** 0.5) for _ in range(layers)]
x = torch.randn(rows, dim, generator=gc).to(dev)
ref = x.double()
for w in host:
    ref = torch.tanh(ref @ w.to(dev).double())

state = kernel.prepare(host, x)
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
hw = state.get("hw", []) if isinstance(state, dict) else []
metrics = {
    "seconds_per_step": statistics.median(samples),
    "seconds_per_step_samples": samples,
    "max_rel_error": err,
    "host_weight_mb": sum(t.numel() * t.element_size() for t in hw) / 2 ** 20,
    "correctness_passed": bool(torch.isfinite(y).all().item()) and y.dtype == torch.float32
                          and tuple(y.shape) == (rows, dim),
    "torch_peak_alloc_mb": torch.cuda.max_memory_allocated() / 2 ** 20,
    "device_name": torch.cuda.get_device_properties(0).name,
    "evaluator": EVALUATOR,
}
json.dump(metrics, open(os.environ["RL_METRICS_FILE"], "w"))
print(json.dumps({k_: v_ for k_, v_ in metrics.items() if k_ != "seconds_per_step_samples"}))
