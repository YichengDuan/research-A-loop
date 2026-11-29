"""Candidate implementation of a linear layer forward pass (the Engineer edits this)."""

import json
import os

import torch

_CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rl_candidate.json")


def config() -> dict:
    if os.path.exists(_CFG):
        with open(_CFG) as f:
            return json.load(f)
    return {}


def forward(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    cfg = config()
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg.get("tf32", False))
    dtype = getattr(torch, cfg.get("dtype", "float32"))
    return (x.to(dtype) @ w.to(dtype)).float()
