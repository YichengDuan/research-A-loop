"""rlbench-1 kernel-norm: candidate LayerNorm over the last dimension (the engineer edits this file).

Knobs (rl_candidate.json): impl in {naive, fused}; dtype in {float32, float16, bfloat16}.
The output must be float32 of the input's shape.
"""

import json
import os

import torch
import torch.nn.functional as F

_CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rl_candidate.json")
EPS = 1e-5


def config() -> dict:
    if os.path.exists(_CFG):
        with open(_CFG) as f:
            return json.load(f)
    return {}


def prepare(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor):
    cfg = config()
    dtype = getattr(torch, cfg.get("dtype", "float32"))
    return {"x": x.to(dtype), "w": weight.to(dtype), "b": bias.to(dtype), "impl": cfg.get("impl", "naive")}


def forward(st) -> torch.Tensor:
    x, w, b = st["x"], st["w"], st["b"]
    if st["impl"] == "fused":
        return F.layer_norm(x, (x.shape[-1],), w, b, EPS).float()
    mu = x.mean(dim=-1, keepdim=True)
    xc = x - mu
    var = (xc * xc).mean(dim=-1, keepdim=True)
    return (xc * torch.rsqrt(var + EPS) * w + b).float()
