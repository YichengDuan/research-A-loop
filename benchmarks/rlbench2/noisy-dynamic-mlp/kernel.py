"""rlbench-2 noisy-dynamic-mlp: 6-layer residual MLP evaluated over dynamic batch sizes.

Knobs (rl_candidate.json):
- dtype in {float32, float16, bfloat16}
- act in {gelu_exact, gelu_tanh, silu_approx}
- layout in {standard, transposed_w}
- fusion in {eager, fused_linear_act}

Inputs x have dynamic row counts sampled per step; output must be float32 of the same shape
with max_rel_error <= 2.5e-3 against the float64 exact-GELU reference.
"""

import json
import os

import torch
import torch.nn.functional as F

_CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rl_candidate.json")


def config() -> dict:
    if os.path.exists(_CFG):
        with open(_CFG) as f:
            return json.load(f)
    return {}


def prepare(w1_list: list, b1_list: list, w2_list: list, b2_list: list):
    cfg = config()
    dtype = getattr(torch, cfg.get("dtype", "float32"))
    act = cfg.get("act", "gelu_exact")
    layout = cfg.get("layout", "standard")
    fusion = cfg.get("fusion", "eager")
    layers = []
    for w1, b1, w2, b2 in zip(w1_list, b1_list, w2_list, b2_list):
        w1c = w1.to(dtype)
        w2c = w2.to(dtype)
        b1c = b1.to(dtype)
        b2c = b2.to(dtype)
        if layout == "transposed_w":
            layers.append((w1c.t().contiguous(), b1c, w2c.t().contiguous(), b2c))
        else:
            layers.append((w1c.contiguous(), b1c, w2c.contiguous(), b2c))
    return {"layers": layers, "dtype": dtype, "act": act, "layout": layout, "fusion": fusion}


def _apply_act(h: torch.Tensor, act: str) -> torch.Tensor:
    if act == "gelu_tanh":
        return F.gelu(h, approximate="tanh")
    if act == "silu_approx":
        return F.silu(h)
    return F.gelu(h, approximate="none")


def forward(st, x: torch.Tensor) -> torch.Tensor:
    y = x.to(st["dtype"])
    act = st["act"]
    transposed = st["layout"] == "transposed_w"
    fused = st["fusion"] == "fused_linear_act"
    for w1, b1, w2, b2 in st["layers"]:
        if fused:
            if transposed:
                h = F.linear(y, w1, b1)
                h = _apply_act(h, act)
                delta = F.linear(h, w2, b2)
            else:
                h = torch.addmm(b1, y, w1)
                h = _apply_act(h, act)
                delta = torch.addmm(b2, h, w2)
            y = y + 0.1 * delta
        else:
            # Eager chunked projection + explicit unfused bias/activation/residual steps
            chunks = torch.chunk(y, 4, dim=-1)
            w1_chunks = torch.chunk(w1, 4, dim=1 if transposed else 0)
            acc = None
            for xc, wc in zip(chunks, w1_chunks):
                part = xc @ wc.t() if transposed else xc @ wc
                acc = part if acc is None else (acc + part)
            h = acc + b1
            h = _apply_act(h, act)
            delta = (h @ w2.t() if transposed else h @ w2) + b2
            y = y + (0.1 * delta)
    return y.float()
