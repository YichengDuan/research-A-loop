"""Heat accumulation from January 1 gated by day length only (chilling ablation).

Daily heat increments are scaled by (1 - b(1 - L)), where L is a photoperiod ramp.
b = 0 recovers plain growing degree days. This is the chilling+photoperiod model with
chilling suppression fixed at zero; u columns 2 and 3 are left unused.
"""
import torch


def margin(x, u):
    dl = ((x[:, 91:, 1] - 10.0) / 4.0).clamp(0.0, 1.0)  # [N, 181]

    base = -5 + 15 * u[:, 0, None, None]
    target = 10 + 990 * u[:, 1, None, None]
    b = u[:, 4, None, None]

    gate = 1 - b * (1 - dl[None])
    heat = ((x[None, :, 91:, 0] - base).relu() * gate).cumsum(-1)
    return heat - target
