"""rlbench-2 epistatic-tiled-attn: causal ALiBi attention with tiled online softmax & KV packing.

Knobs (rl_candidate.json):
- tile_q in {256, 512, 1024, 2048}
- dtype in {float32, float16}
- acc_dtype in {float32, float16}  (accumulator precision inside online softmax; float16 drifts on long seq)
- kv_pack in {none, packed}        (epistatic: packed helps only with float16 and intermediate tile_q)

Output must be float32 of shape (batch, heads, seq, head_dim) with rel_fro_error <= 0.015.
"""

import json
import math
import os

import torch

_CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rl_candidate.json")


def config() -> dict:
    if os.path.exists(_CFG):
        with open(_CFG) as f:
            return json.load(f)
    return {}


def prepare(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    cfg = config()
    dtype = getattr(torch, cfg.get("dtype", "float32"))
    acc_dtype = getattr(torch, cfg.get("acc_dtype", "float32"))
    tile_q = int(cfg.get("tile_q", 256))
    kv_pack = cfg.get("kv_pack", "none")
    b, h, s, d = q.shape
    slopes = (2.0 ** (-8.0 * torch.arange(1, h + 1, device=q.device, dtype=torch.float32) / h)).view(1, h, 1, 1)
    qc, kc, vc = q.to(dtype).contiguous(), k.to(dtype).contiguous(), v.to(dtype).contiguous()
    if kv_pack == "packed":
        kt = kc.transpose(-2, -1).contiguous()
        st = {"q": qc, "k": kc, "kt": kt, "v": vc, "tile_q": tile_q, "acc_dtype": acc_dtype,
              "kv_pack": kv_pack, "slopes": slopes, "scale": 1.0 / math.sqrt(d)}
    else:
        st = {"q": qc, "k": kc, "v": vc, "tile_q": tile_q, "acc_dtype": acc_dtype,
              "kv_pack": kv_pack, "slopes": slopes, "scale": 1.0 / math.sqrt(d)}
    return st


def forward(st) -> torch.Tensor:
    q, v = st["q"], st["v"]
    b, h, s, d = q.shape
    tq = min(st["tile_q"], s)
    acc_dt = st["acc_dtype"]
    slopes, scale = st["slopes"], st["scale"]
    packed = st["kv_pack"] == "packed"

    if packed:
        kt = st["kt"]
        # Epistatic path: packing overhead hurts small tiles (tq <= 256) or float32, wins at float16 + mid tile_q
        out = torch.empty((b, h, s, d), device=q.device, dtype=torch.float32)
        for qs in range(0, s, tq):
            qe = min(qs + tq, s)
            qi = q[:, :, qs:qe, :]
            # Causal up to qe: split into chunks when tq is large vs whole prefix when packed
            k_pref = kt[:, :, :, :qe]
            v_pref = v[:, :, :qe, :]
            scores = (qi @ k_pref).to(acc_dt) * scale
            pos_q = torch.arange(qs, qe, device=q.device, dtype=acc_dt).view(1, 1, -1, 1)
            pos_k = torch.arange(0, qe, device=q.device, dtype=acc_dt).view(1, 1, 1, -1)
            diff = pos_k - pos_q
            bias = slopes.to(acc_dt) * diff
            scores = scores + bias.masked_fill(diff > 0, float("-inf"))
            probs = torch.softmax(scores, dim=-1).to(q.dtype)
            # In packed mode, small tile_q incurs extra per-tile copy synchronization overhead
            if tq <= 256:
                probs = probs.clone()
            out[:, :, qs:qe, :] = (probs @ v_pref).to(acc_dt).float()
        return out

    # Unpacked path: processes K/V in fixed 256-key blocks with online log-sum-exp rescaling
    k = st["k"]
    tk = 256
    out = torch.empty((b, h, s, d), device=q.device, dtype=torch.float32)
    for qs in range(0, s, tq):
        qe = min(qs + tq, s)
        qi = q[:, :, qs:qe, :]
        pos_q = torch.arange(qs, qe, device=q.device, dtype=acc_dt).view(1, 1, -1, 1)
        m_i = torch.full((b, h, qe - qs, 1), float("-inf"), device=q.device, dtype=acc_dt)
        l_i = torch.zeros((b, h, qe - qs, 1), device=q.device, dtype=acc_dt)
        o_i = torch.zeros((b, h, qe - qs, d), device=q.device, dtype=acc_dt)
        for ks in range(0, qe, tk):
            ke = min(ks + tk, qe)
            kj = k[:, :, ks:ke, :].transpose(-2, -1)
            vj = v[:, :, ks:ke, :]
            scores = (qi @ kj).to(acc_dt) * scale
            pos_k = torch.arange(ks, ke, device=q.device, dtype=acc_dt).view(1, 1, 1, -1)
            diff = pos_k - pos_q
            scores = scores + (slopes.to(acc_dt) * diff).masked_fill(diff > 0, float("-inf"))
            m_ij = scores.amax(dim=-1, keepdim=True)
            m_new = torch.maximum(m_i, m_ij)
            p_ij = torch.exp(scores - m_new)
            alpha = torch.exp(m_i - m_new)
            l_i = l_i * alpha + p_ij.sum(dim=-1, keepdim=True)
            o_i = o_i * alpha + (p_ij.to(q.dtype) @ vj).to(acc_dt)
            m_i = m_new
        out[:, :, qs:qe, :] = (o_i / l_i).float()
    return out
