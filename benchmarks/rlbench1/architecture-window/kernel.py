"""rlbench-1 architecture-window: candidate causal attention with ALiBi distance bias (the engineer edits this).

The full model attends to every earlier position with bias -slope_h * distance. A sliding-window candidate
(an architecture change) splits the sequence into blocks of `window` and lets each query block attend only to
its own block (causally) and the previous one, i.e. to the last `window`..`2 * window` positions. Knobs
(rl_candidate.json): window in {full, 1024, 512, 256}; dtype in {float32, float16}. Output float32.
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


def prepare(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, slopes: torch.Tensor):
    cfg = config()
    dtype = getattr(torch, cfg.get("dtype", "float32"))
    b, h, s, d = q.shape
    win = cfg.get("window", "full")
    dev = q.device
    if win == "full":
        i = torch.arange(s, device=dev)
        dist = (i[:, None] - i[None, :]).float()
        bias = -slopes[:, None, None] * dist
        mask = bias.masked_fill(dist < 0, float("-inf")).to(dtype)[None]  # (1, h, s, s)
        return {"q": q.to(dtype), "k": k.to(dtype), "v": v.to(dtype), "mask": mask, "win": None}
    w = int(win)
    nb = s // w
    qi = torch.arange(w, device=dev)[:, None] + w          # query position inside [prev | cur]
    kj = torch.arange(2 * w, device=dev)[None, :]
    dist = (qi - kj).float()                               # (w, 2w)
    bias = -slopes[:, None, None] * dist                   # (h, w, 2w)
    bias = bias.masked_fill(dist < 0, float("-inf"))
    m = bias[:, None].expand(h, nb, w, 2 * w).clone()
    m[:, 0, :, :w] = float("-inf")                         # the first block has no previous block
    return {"q": q.to(dtype), "k": k.to(dtype), "v": v.to(dtype), "win": w, "nb": nb,
            "mask": m.reshape(1, h * nb, w, 2 * w).to(dtype)}


def forward(st) -> torch.Tensor:
    q, k, v, w = st["q"], st["k"], st["v"], st["win"]
    if w is None:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=st["mask"]).float()
    b, h, s, d = q.shape
    nb = st["nb"]
    qb = q.reshape(b, h, nb, w, d)
    kb, vb = k.reshape(b, h, nb, w, d), v.reshape(b, h, nb, w, d)
    pad = torch.zeros(b, h, 1, w, d, dtype=q.dtype, device=q.device)
    kc = torch.cat([torch.cat([pad, kb[:, :, :-1]], 2), kb], 3)  # (b, h, nb, 2w, d)
    vc = torch.cat([torch.cat([pad, vb[:, :, :-1]], 2), vb], 3)
    o = F.scaled_dot_product_attention(qb.reshape(b, h * nb, w, d), kc.reshape(b, h * nb, 2 * w, d),
                                       vc.reshape(b, h * nb, 2 * w, d), attn_mask=st["mask"])
    return o.reshape(b, h, s, d).float()
