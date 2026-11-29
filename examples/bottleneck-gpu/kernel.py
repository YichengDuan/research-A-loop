"""Candidate implementation of one step of a synthetic pipeline (the Engineer edits this).

One step = host->device transfer of an input buffer, a chain of small elementwise updates, and a
square matmul. Which part dominates is set by the (frozen) benchmark parameters; the three
interventions each relieve one part:

    pin   pinned host buffer + non_blocking copy      (transfer)
    fuse  closed form of the elementwise chain        (kernel launches)
    half  float16 matmul (tensor cores)               (compute)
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


def prepare(host: torch.Tensor) -> torch.Tensor:
    """Host input buffer as the candidate wants it (called once, outside the timed region)."""
    return host.pin_memory() if config().get("pin") else host


def step(host: torch.Tensor, y: torch.Tensor, a: torch.Tensor, b: torch.Tensor, n_small: int):
    cfg = config()
    dev = y.device
    x = host.to(dev, non_blocking=bool(cfg.get("pin")))
    if cfg.get("fuse"):
        # y_{k+1} = c*y_k + d, n times  ==  c^n*y + d*(c^n - 1)/(c - 1)
        c, d = 1.0001, 0.0001
        cn = c ** n_small
        y = y * cn + d * (cn - 1) / (c - 1)
    else:
        for _ in range(n_small):
            y = y * 1.0001 + 0.0001
    if cfg.get("half"):
        z = (a.half() @ b.half()).float()
    else:
        z = a @ b
    return x, y, z
