"""Candidate implementation (the Engineer edits this file or rl_candidate.json)."""

import json
import os

_CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rl_candidate.json")


def config() -> dict:
    if os.path.exists(_CFG):
        with open(_CFG) as f:
            return json.load(f)
    return {}


def sum_squares(xs: list[float], block: int | None = None) -> float:
    """Sum of squares, processed in blocks of `block` elements (1 = element at a time)."""
    block = block or config().get("block", 1)
    total = 0.0
    for i in range(0, len(xs), block):
        total += sum(x * x for x in xs[i:i + block])
    return total
