"""rlbench-1 kernel-attention: candidate causal multi-head attention (the engineer edits this file).

Knobs (rl_candidate.json): impl in {naive, sdpa}; dtype in {float32, float16, bfloat16}; tf32 in {false, true}.
Inputs q, k, v have shape (batch, heads, seq, head_dim); the output must be float32 of the same shape.
"""

import json
import math
import os

import torch
import torch.nn.functional as F

_CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rl_candidate.json")


def config() -> dict:
    if os.path.exists(_CFG):
        with open(_CFG) as f:
            return json.load(f)
    return {}


def prepare(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    cfg = config()
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg.get("tf32", False))
    torch.backends.cudnn.allow_tf32 = bool(cfg.get("tf32", False))
    dtype = getattr(torch, cfg.get("dtype", "float32"))
    s = q.shape[-2]
    mask = torch.ones(s, s, dtype=torch.bool, device=q.device).tril()
    return {"q": q.to(dtype), "k": k.to(dtype), "v": v.to(dtype), "impl": cfg.get("impl", "naive"), "mask": mask}


def forward(st) -> torch.Tensor:
    q, k, v = st["q"], st["k"], st["v"]
    if st["impl"] == "sdpa":
        return F.scaled_dot_product_attention(q, k, v, is_causal=True).float()
    a = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    a = a.masked_fill(~st["mask"], float("-inf"))
    a = torch.softmax(a.float(), dim=-1).to(q.dtype)
    return (a @ v).float()
