"""rlbench-2 stochastic-gpu-train: hyperparameter optimization of a noisy GPU mini-training task.

Knobs (rl_candidate.json):
- opt in {sgd_mom, adamw}
- lr in {2e-3, 8e-3, 3e-2}
- weight_decay in {0.0, 5e-2, 3e-1}
- precision in {float32, amp_bf16}

Trains a 2-hidden-layer residual MLP on a noisy ill-conditioned teacher-student regression problem
on GPU and minimizes `val_loss` subject to `correctness_passed == true` and `train_seconds <= 4.0`.
"""

import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

_CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rl_candidate.json")


def config() -> dict:
    if os.path.exists(_CFG):
        with open(_CFG) as f:
            return json.load(f)
    return {}


class _Student(nn.Module):
    def __init__(self, d_in: int, hidden: int, d_out: int):
        super().__init__()
        self.fc1 = nn.Linear(d_in, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.fc1(x))
        h = h + 0.5 * F.gelu(self.fc2(h))
        return self.fc3(h)


def train_and_eval(x_tr: torch.Tensor, y_tr: torch.Tensor, x_va: torch.Tensor, y_va: torch.Tensor,
                   *, steps: int, batch_size: int, init_seed: int, batch_seed: int) -> tuple[float, bool]:
    cfg = config()
    opt_name = cfg.get("opt", "sgd_mom")
    lr = float(cfg.get("lr", "2e-3"))
    wd = float(cfg.get("weight_decay", "0.0"))
    prec = cfg.get("precision", "float32")
    use_amp = prec == "amp_bf16"

    torch.manual_seed(init_seed)
    torch.cuda.manual_seed_all(init_seed)
    model = _Student(x_tr.shape[1], 512, y_tr.shape[1]).to(x_tr.device)
    if opt_name == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)

    bg = torch.Generator(device=x_tr.device).manual_seed(batch_seed)
    n = x_tr.shape[0]
    model.train()
    for _ in range(steps):
        idx = torch.randint(0, n, (batch_size,), device=x_tr.device, generator=bg)
        xb, yb = x_tr[idx], y_tr[idx]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            pred = model(xb)
            loss = F.mse_loss(pred, yb)
        if not torch.isfinite(loss):
            return 1e9, False
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        val_loss = F.mse_loss(model(x_va), y_va).item()
    ok = math.isfinite(val_loss)
    return float(val_loss), ok
