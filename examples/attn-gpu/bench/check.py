"""PROTECTED quick correctness check (validation step): small shapes, compared with float64."""

import math
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
import kernel  # noqa: E402

torch.manual_seed(1)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
for B, T, C, H in [(1, 7, 32, 4), (2, 64, 64, 2), (2, 33, 96, 3)]:
    x = torch.randn(B, T, C, device=dev)
    wq = torch.randn(C, 3 * C, device=dev) / C**0.5
    wo = torch.randn(C, C, device=dev) / C**0.5
    xd, wqd, wod = x.double(), wq.double(), wo.double()
    D = C // H
    q, k, v = ((xd @ wqd).split(C, -1))
    q, k, v = (t.view(B, T, H, D).transpose(1, 2) for t in (q, k, v))
    s = (q @ k.transpose(-1, -2) / math.sqrt(D)).masked_fill(
        torch.triu(torch.ones(T, T, dtype=torch.bool, device=dev), 1), float("-inf"))
    ref = (torch.softmax(s, -1) @ v).transpose(1, 2).reshape(B, T, C) @ wod
    y = kernel.forward(x, wq, wo, H)
    assert tuple(y.shape) == (B, T, C), f"shape {tuple(y.shape)} != {(B, T, C)}"
    assert y.dtype == torch.float32, f"output dtype {y.dtype}"
    err = ((y.double() - ref).abs().max() / ref.abs().max()).item()
    assert err < 1e-2, f"error {err:.3g} at {(B, T, C, H)}"
print("ok")
