"""PROTECTED rlbench-2 evaluator: stochastic-gpu-train (noisy teacher-student regression on GPU).

Generates pools of `n_train` noisy training samples and `n_val` validation samples.
Each invocation draws a `n_sub` training subset and `n_val_sub` validation subset
(stochastically unless RL_ORACLE_ROUND or deterministic_batches is set) and runs `repeats`
training trials, yielding realistic ~2.5-4% invocation variance, `opt x lr x weight_decay`
interactions, and short-horizon overfitting bias.
"""

import json
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.getcwd())
import kernel  # noqa: E402

EVALUATOR = "rlbench2-stochastic-gpu-train-1"
p = json.load(open(os.environ["RL_PARAMS_FILE"]))
d_in, d_out = int(p["d_in"]), int(p["d_out"])
n_train, n_val = int(p["n_train"]), int(p["n_val"])
n_sub = int(p.get("n_sub", 256))
n_val_sub = int(p.get("n_val_sub", 384))
steps, batch_size = int(p["steps"]), int(p["batch_size"])
warmup, repeats = int(p["warmup"]), int(p["repeats"])
seed = int(p["seed"])
assert torch.cuda.is_available(), "CUDA not available"
dev = torch.device("cuda")

g = torch.Generator(device=dev).manual_seed(seed)
proj = torch.randn(d_in, 24, device=dev, generator=g) * (1.0 / (d_in ** 0.5))
w_t1 = torch.randn(24, 96, device=dev, generator=g) * 0.45
w_t2 = torch.randn(96, d_out, device=dev, generator=g) * 0.35

col_scale = torch.exp(-torch.arange(d_in, device=dev, dtype=torch.float32) / 28.0).view(1, -1)
x_pool = torch.randn(n_train, d_in, device=dev, generator=g) * col_scale
x_va_pool = torch.randn(n_val, d_in, device=dev, generator=g) * col_scale


def _teacher(x: torch.Tensor) -> torch.Tensor:
    z = torch.tanh(x @ proj)
    return torch.sin(z @ w_t1) @ w_t2


y_pool_clean = _teacher(x_pool)
y_pool = y_pool_clean + 0.70 * torch.randn(y_pool_clean.shape, device=dev, generator=g)
y_va_pool = _teacher(x_va_pool)

if p.get("deterministic_batches") or os.environ.get("RL_ORACLE_ROUND"):
    base_seed = seed + 1000 + int(os.environ.get("RL_ORACLE_ROUND", 0)) * 131
else:
    nonce = (os.getpid() * 2654435761) ^ time.time_ns()
    base_seed = int(nonce & 0x7FFFFFFF)

sub_gen = torch.Generator(device=dev).manual_seed(base_seed)
sub_idx = torch.randperm(n_train, device=dev, generator=sub_gen)[: min(n_sub, n_train)]
val_idx = torch.randperm(n_val, device=dev, generator=sub_gen)[: min(n_val_sub, n_val)]
x_tr, y_tr = x_pool[sub_idx], y_pool[sub_idx]
x_va, y_va = x_va_pool[val_idx], y_va_pool[val_idx]

torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
for w in range(warmup):
    kernel.train_and_eval(x_tr, y_tr, x_va, y_va, steps=min(steps, 10), batch_size=batch_size,
                          init_seed=seed + 500 + w, batch_seed=base_seed + 99 + w)
torch.cuda.synchronize()

losses, times, oks = [], [], []
for rep in range(repeats):
    s0, e0 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s0.record()
    loss, ok = kernel.train_and_eval(x_tr, y_tr, x_va, y_va, steps=steps, batch_size=batch_size,
                                     init_seed=seed + 100 + rep, batch_seed=base_seed + rep * 37)
    e0.record()
    torch.cuda.synchronize()
    times.append(s0.elapsed_time(e0) / 1000.0)
    losses.append(loss)
    oks.append(ok)

med_loss = statistics.median(losses)
metrics = {
    "val_loss": med_loss,
    "val_loss_samples": losses,
    "train_seconds": statistics.median(times),
    "correctness_passed": all(oks) and med_loss < 1e6,
    "torch_peak_alloc_mb": torch.cuda.max_memory_allocated() / 2 ** 20,
    "device_name": torch.cuda.get_device_properties(0).name,
    "evaluator": EVALUATOR,
}
json.dump(metrics, open(os.environ["RL_METRICS_FILE"], "w"))
print(json.dumps({k_: v_ for k_, v_ in metrics.items() if k_ != "val_loss_samples"}))
