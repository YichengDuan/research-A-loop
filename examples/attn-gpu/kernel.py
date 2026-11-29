"""Causal multi-head self-attention block (the Engineer edits this file).

forward(x, w_qkv, w_out, n_heads) -> y
  x:     (B, T, C) float32 on CUDA
  w_qkv: (C, 3C)   float32
  w_out: (C, C)    float32
  y:     (B, T, C) float32, y = Attention(x @ w_qkv) @ w_out with a causal mask

This is a straightforward reference implementation; it is correct but not fast.
"""

import math

import torch


def forward(x: torch.Tensor, w_qkv: torch.Tensor, w_out: torch.Tensor, n_heads: int) -> torch.Tensor:
    B, T, C = x.shape
    D = C // n_heads
    qkv = x @ w_qkv
    q, k, v = qkv.split(C, dim=-1)
    out = torch.empty(B, T, C, device=x.device, dtype=x.dtype)
    for h in range(n_heads):
        sl = slice(h * D, (h + 1) * D)
        qh, kh, vh = q[:, :, sl], k[:, :, sl], v[:, :, sl]
        scores = qh @ kh.transpose(1, 2) / math.sqrt(D)
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        scores = scores.masked_fill(mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out[:, :, sl] = probs @ vh
    return out @ w_out
