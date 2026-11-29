"""rlbench-1 kernel-gemm: candidate implementation of y = x @ w (the engineer edits this file).

Knobs (rl_candidate.json): dtype in {float32, float16, bfloat16}; tf32 in {false, true}.
The output must be float32.
"""

import json
import os

import torch

_CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rl_candidate.json")


def config() -> dict:
    if os.path.exists(_CFG):
        with open(_CFG) as f:
            return json.load(f)
    return {}


def prepare(x: torch.Tensor, w: torch.Tensor):
    """Called once, outside the timed region."""
    cfg = config()
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg.get("tf32", False))
    dtype = getattr(torch, cfg.get("dtype", "float32"))
    return {"x": x.to(dtype), "w": w.to(dtype)}


def forward(state) -> torch.Tensor:
    return (state["x"] @ state["w"]).float()
