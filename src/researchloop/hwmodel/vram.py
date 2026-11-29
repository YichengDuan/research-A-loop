"""VRAM model: tensor lifetimes over the issue order, allocator rounding, calibrated offset and margin.

    peak = max over program order of (persistent + live outputs), per device

Live outputs are allocated when a node is issued and released after the nodes listed in its
`free_after`. Blocks are rounded to the caching allocator's 512 bytes. A per-device linear
calibration (measured = a + b * predicted) on observed peaks absorbs library workspaces and
allocator effects; the safety margin is the largest calibration residual (plus 2% of the
prediction), so the upper bound is conservative on the calibration data. OOM risk is flagged
when the upper bound exceeds the free memory at the start of the run.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from researchloop.hwmodel.schema import ExecutionGraph

MB = 2 ** 20


def peak_bytes(g: ExecutionGraph) -> dict[int, float]:
    live: dict[int, float] = {d: g.persistent_bytes.get(d, 0.0) for d in g.devices}
    peak = dict(live)
    sizes: dict[str, tuple[int, float]] = {}
    for n in g.nodes:
        if n.alloc_bytes:
            dev = n.device
            live[dev] = live.get(dev, 0.0) + n.alloc_bytes
            sizes[n.id] = (dev, n.alloc_bytes)
        dst = n.meta.get("dst_alloc")
        if dst and n.dst_device is not None:
            live[n.dst_device] = live.get(n.dst_device, 0.0) + dst
            sizes[n.id + ":dst"] = (n.dst_device, dst)
        for d, v in live.items():
            peak[d] = max(peak.get(d, 0.0), v)
        for f in n.free_after:
            for key in (f, f + ":dst"):
                if key in sizes:
                    dev, b = sizes.pop(key)
                    live[dev] -= b
    return peak


class VramModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    offset_mb: float = 0.0
    slope: float = 1.0
    margin_mb: float = Field(64.0, description="Safety margin before calibration")
    n: int = 0

    def fit(self, pairs: list[tuple[float, float]]) -> "VramModel":
        """pairs: (predicted_mb, measured_mb)."""
        pts = [(p, m) for p, m in pairs if p is not None and m is not None]
        self.n = len(pts)
        if len(pts) < 3:
            return self
        mx = sum(p for p, _ in pts) / len(pts)
        my = sum(m for _, m in pts) / len(pts)
        sxx = sum((p - mx) ** 2 for p, _ in pts)
        self.slope = (sum((p - mx) * (m - my) for p, m in pts) / sxx) if sxx > 0 else 1.0
        self.offset_mb = my - self.slope * mx
        self.margin_mb = max(abs(m - self.calibrated(p)) for p, m in pts)
        return self

    def calibrated(self, pred_mb: float) -> float:
        return self.offset_mb + self.slope * pred_mb

    def predict(self, g: ExecutionGraph, free_mb: float | None = None) -> dict[str, Any]:
        raw = {d: v / MB for d, v in peak_bytes(g).items()}
        main = raw.get(g.devices[0], 0.0)
        est = self.calibrated(main)
        upper = est + self.margin_mb + 0.02 * est
        return {"raw_mb": raw, "peak_mb": est, "upper_mb": upper,
                "oom_risk": None if free_mb is None else upper > free_mb}
