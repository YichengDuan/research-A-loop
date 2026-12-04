"""Heat accumulation from January 1 gated by chilling fulfillment and day length.

Daily heat increments are scaled by (1 - a(1 - C)) * (1 - b(1 - L)), where C is the
fraction of a chilling requirement accumulated (from Oct 2, through the preceding day)
and L is a photoperiod ramp. a = b = 0 recovers plain growing degree days.
"""
import torch


def margin(x, u):
    t = x[:, :, 0]
    # Triangular chilling weight: peak 1 at 5 C, zero at -5 C and 15 C.
    w = (1.0 - (t - 5.0).abs() / 10.0).clamp(min=0.0)
    chill = w.cumsum(-1)[:, 90:271]  # through the preceding day, days 1..181 (causal)
    dl = ((x[:, 91:, 1] - 10.0) / 4.0).clamp(0.0, 1.0)  # [N, 181]

    base = -5 + 15 * u[:, 0, None, None]
    target = 10 + 990 * u[:, 1, None, None]
    creq = 30 + 80 * u[:, 2, None, None]
    a = u[:, 3, None, None]
    b = u[:, 4, None, None]

    c = (chill[None] / creq).clamp(0.0, 1.0)
    gate = (1 - a * (1 - c)) * (1 - b * (1 - dl[None]))
    heat = ((x[None, :, 91:, 0] - base).relu() * gate).cumsum(-1)
    return heat - target
