"""rlbench-1 compression-lowrank: candidate compressed linear layer y = x @ W (the engineer edits this file).

Knobs (rl_candidate.json): rank in {full, 1536, 1024, 768, 512}; dtype in {float32, float16}.
A rank-r candidate replaces W by its rank-r factorization A @ B (computed once in `prepare`, outside the timed
region, with a randomized SVD). The output must be float32.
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
    cfg = config()
    dtype = getattr(torch, cfg.get("dtype", "float32"))
    rank = cfg.get("rank", "full")
    if rank == "full":
        mats = [w.to(dtype)]
    else:
        r = int(rank)
        torch.manual_seed(0)
        u, s, v = torch.svd_lowrank(w, q=min(r + 32, min(w.shape)), niter=3)
        mats = [(u[:, :r] * s[:r]).to(dtype).contiguous(), v[:, :r].T.to(dtype).contiguous()]
    return {"x": x.to(dtype), "mats": mats,
            "weight_mb": sum(m.numel() * m.element_size() for m in mats) / 2 ** 20}


def forward(st) -> torch.Tensor:
    y = st["x"]
    for m in st["mats"]:
        y = y @ m
    return y.float()
