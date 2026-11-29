"""Measured device capability (from the probe's `micro` suite) and the per-node cost model.

A DeviceProfile holds *measured* efficiency curves, never datasheet peaks:

    compute classes  (gemm_*, bmm_*_{qk,av}, sdpa_*):    work = FLOPs  -> seconds
    memory classes   (ew, cast, copy, gelu, softmax, layernorm): work = bytes -> seconds
    transfer classes (h2d_*, d2h_*, d2d_*):               work = bytes  -> seconds

Seconds for a work amount are interpolated log-log between measured points. Below the smallest
point the time is held at the smallest measured time (fixed per-kernel overhead); above the
largest point the largest point's rate is extrapolated. A kernel's time is the roofline of its
compute curve and the device's measured copy bandwidth:

    t_i = max(T_compute(F_i), T_copy(B_i))

The time already includes the GPU-side per-kernel overhead (the curves were measured back to
back on the GPU); the host dispatch cost is modelled separately by the scheduler simulation.

Host cost (hwm-3.1). The 3.0 profile measured each launch's host cost in a tight loop on 8x8
tensors, and charged nothing for non-kernel Python ops (view, permute, select, events, stream
switches). Probe 3.1's `host` suite measures each class's isolated cost on representative tensors
and times random sequences of mixed classes after a synchronize. Per-op host cost grows with how
varied the sequence is (instruction-cache and branch-predictor pressure): a run of one op class
costs its isolated cost, a varied block costs more per op. The model, fitted on the random
sequences only (non-negative least squares, two parameters):

    host time of a sequence = entry + sum_i iso(c_i) + kappa * L * ln(D)

with L ops whose class is in the table and D distinct such classes. `host_s` holds the isolated
costs and `entry`, `kappa`, `timer_end`. A profile without `host_s` behaves exactly as in 3.0.
"""

from __future__ import annotations

import bisect
import math
import statistics
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

COMPUTE_PREFIX = ("gemm_", "bmm_", "sdpa_")
MEMORY_CLASSES = ("ew", "cast", "copy", "gelu", "softmax", "layernorm")
DEFAULT_DISPATCH_S = 8e-6
HOST_PARAMS = ("entry", "kappa", "timer_end")  # host_s keys that are not op classes
# the probe measures copies between local devices 0 (the calibrated GPU) and 1 (its peer)
_D2D = {"d2d_0to1": "d2d_out", "d2d_1to0": "d2d_in"}


class Curve(BaseModel):
    model_config = ConfigDict(extra="forbid")
    work: list[float]  # sorted ascending
    seconds: list[float]

    def time(self, w: float) -> float:
        if w <= 0:
            return 0.0
        xs, ys = self.work, self.seconds
        if w <= xs[0]:
            return ys[0]
        if w >= xs[-1]:
            return ys[-1] * w / xs[-1]
        j = bisect.bisect_left(xs, w)
        x0, x1, y0, y1 = math.log(xs[j - 1]), math.log(xs[j]), math.log(ys[j - 1]), math.log(ys[j])
        f = (math.log(w) - x0) / (x1 - x0)
        return math.exp(y0 + f * (y1 - y0))

    def peak_rate(self) -> float:
        return max(w / s for w, s in zip(self.work, self.seconds) if s > 0)


class DeviceProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    uuid: str
    name: str
    sm_count: int | None = None
    total_memory_mb: float | None = None
    curves: dict[str, Curve] = Field(default_factory=dict)
    dispatch_s: dict[str, float] = Field(default_factory=dict)
    kernel_min_s: float | None = None
    host_blocking: dict[str, bool] = Field(default_factory=dict)  # transfer kind -> blocks the host thread
    p2p: bool | None = None
    sentinel: dict[str, float] | None = None  # sentinel at calibration time
    host_s: dict[str, float] = Field(default_factory=dict)  # 3.1: host cost per class in a mixed sequence
    host_fit: dict[str, Any] = Field(default_factory=dict)  # 3.1: regression diagnostics and isolated costs
    probe: dict[str, Any] = Field(default_factory=dict)  # versions / provenance

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_probe(cls, out: dict[str, Any], uuid: str | None = None) -> "DeviceProfile":
        dev = out.get("device", {})
        pts: dict[str, dict[float, list[float]]] = {}
        dispatch: dict[str, list[float]] = {}
        blocking: dict[str, bool] = {}
        kmin = None
        p2p = None
        seqs: list[dict[str, Any]] = []
        iso: dict[str, float] = {}
        timer_end = None
        for r in out.get("records", []):
            c = r.get("cls")
            if c == "host_seq":
                seqs.append(r)
                continue
            if c == "host_iso":
                iso[r["op"]] = r["median_s"]
                continue
            if c == "timer_end":
                timer_end = r["median_s"]
                continue
            if c in ("host_dispatch",):
                dispatch.setdefault(r["op"], []).append(r["median_s"])
                continue
            if c == "kernel_min":
                kmin = r["median_s"]
                continue
            if c == "transfer_semantics":
                blocking[_D2D.get(r["kind"], r["kind"])] = bool(r["host_blocking"])
                continue
            if c == "p2p_access":
                p2p = bool(r.get("can_access_0_1")) and bool(r.get("can_access_1_0"))
                continue
            if "median_s" not in r:
                continue
            if c.startswith(COMPUTE_PREFIX):
                key = f"{c}_{r['family']}" if r.get("family") else c
                w = r["flops"]
            elif c in MEMORY_CLASSES:
                key = c if c == "cast" else f"{c}"
                w = r["bytes"]
            else:  # transfers and h2h; device-to-device curves are named from this device's view
                key, w = _D2D.get(c, c), r["bytes"]
            pts.setdefault(key, {}).setdefault(float(w), []).append(r["median_s"])
        curves = {}
        for k, d in pts.items():
            ws = sorted(d)
            secs = [statistics.median(d[w]) for w in ws]
            # enforce monotone non-decreasing time in work (measurement noise at tiny sizes)
            for i in range(1, len(secs)):
                secs[i] = max(secs[i], secs[i - 1])
            curves[k] = Curve(work=ws, seconds=secs)
        host_s, host_fit = fit_host(seqs, iso, timer_end) if seqs else ({}, {})
        return cls(uuid=uuid or ("GPU-" + dev.get("uuid", "")), name=dev.get("name", "?"),
                   sm_count=dev.get("sm_count"), total_memory_mb=dev.get("total_memory_mb"),
                   curves=curves, dispatch_s={k: statistics.median(v) for k, v in dispatch.items()},
                   kernel_min_s=kmin, host_blocking=blocking, p2p=p2p,
                   sentinel=out.get("sentinel_start"), host_s=host_s, host_fit=host_fit,
                   probe={"probe_version": out.get("probe_version"), "torch": out.get("torch"),
                          "cuda": out.get("cuda"), "cudnn": out.get("cudnn")})

    def merged(self, other: "DeviceProfile") -> "DeviceProfile":
        """This profile refined by another probe run of the same device (e.g. the 3.1 `host` suite):
        the other's curves, host costs and semantics are added or replace these; the rest is kept."""
        if other.uuid != self.uuid:
            raise ValueError(f"cannot merge profiles of different devices ({self.uuid} vs {other.uuid})")
        return self.model_copy(update={
            "curves": {**self.curves, **other.curves}, "host_s": other.host_s or self.host_s,
            "host_fit": other.host_fit or self.host_fit,
            "probe": {**self.probe, "refined_by": other.probe}}, deep=True)

    def host_class(self, cls_: str | None, fallback: str | None = None) -> str | None:
        """The host-table class of a node, or None when the table does not have it."""
        for c in (cls_, fallback):
            if c is not None and c in self.host_s and c not in HOST_PARAMS:
                return c
        return None

    def host_cost(self, cls_: str | None, fallback: str | None = None, distinct: int = 1) -> float:
        """3.1 host cost of one node in a sequence with `distinct` table classes: isolated cost plus
        kappa * ln(distinct). A class the table does not have (blocking copies, device-to-device) keeps
        its 3.0 dispatch cost."""
        if cls_ is None and fallback is None:
            return 0.0
        c = self.host_class(cls_, fallback)
        if c is None:
            return self.dispatch(cls_ or fallback)
        return self.host_s[c] + self.host_s.get("kappa", 0.0) * math.log(max(1, distinct))

    # ------------------------------------------------------------------ cost model
    def curve(self, op: str) -> Curve | None:
        if op in self.curves:
            return self.curves[op]
        # fallbacks: bmm family -> any family of that dtype -> gemm of that dtype; memory class -> ew/copy
        if op.startswith("bmm_"):
            base = op.rsplit("_", 1)[0] if op.endswith(("_qk", "_av")) else op
            for k in (f"{base}_av", f"{base}_qk"):
                if k in self.curves:
                    return self.curves[k]
            return self.curves.get(base.replace("bmm_", "gemm_"))
        if op in MEMORY_CLASSES:
            return self.curves.get("ew") or self.curves.get("copy")
        if op.startswith("d2d"):
            return self.curves.get(op) or self.curves.get("d2d_out")
        return None

    def kernel_time(self, op: str, flops: float, nbytes: float, scale: dict[str, float] | None = None,
                    static: bool = False) -> tuple[float, str]:
        """(seconds, 'compute'|'memory'|'transfer') for one node. `static` = single-op roofline baseline
        (peak measured rate, no small-size overhead)."""
        sc = scale or {}
        c = self.curve(op)
        mem = self.curve("copy") or self.curve("ew")
        if op.startswith(COMPUTE_PREFIX):
            if c is None:
                raise KeyError(f"no measured curve for {op} on {self.name}")
            tc = flops / c.peak_rate() if static else c.time(flops)
            tm = (nbytes / mem.peak_rate() if static else mem.time(nbytes)) if mem is not None else 0.0
            tc *= sc.get("compute", 1.0)
            tm *= sc.get("memory", 1.0)
            return (tc, "compute") if tc >= tm else (tm, "memory")
        if op in MEMORY_CLASSES:
            if c is None:
                raise KeyError(f"no measured curve for {op} on {self.name}")
            t = nbytes / c.peak_rate() if static else c.time(nbytes)
            return t * sc.get("memory", 1.0), "memory"
        if c is None:
            raise KeyError(f"no measured curve for {op} on {self.name}")
        return (nbytes / c.peak_rate() if static else c.time(nbytes)), "transfer"

    def dispatch(self, cls_: str | None) -> float:
        if cls_ is None:
            return 0.0
        if cls_ in self.dispatch_s:
            return self.dispatch_s[cls_]
        return self.dispatch_s.get("add", DEFAULT_DISPATCH_S)

    def peak(self, op: str) -> float | None:
        c = self.curve(op)
        return None if c is None else c.peak_rate()

    def work_range(self, op: str) -> tuple[float, float] | None:
        c = self.curve(op)
        return None if c is None else (c.work[0], c.work[-1])


def nnls(A: list[list[float]], b: list[float], iters: int = 20000, tol: float = 1e-10) -> list[float]:
    """Non-negative least squares by cyclic coordinate descent on the normal equations (pure Python)."""
    n = len(A[0])
    AtA = [[sum(r[i] * r[j] for r in A) for j in range(n)] for i in range(n)]
    Atb = [sum(r[i] * y for r, y in zip(A, b)) for i in range(n)]
    x = [0.0] * n
    for _ in range(iters):
        delta = 0.0
        for j in range(n):
            if AtA[j][j] <= 0:
                continue
            num = Atb[j] - sum(AtA[j][k] * x[k] for k in range(n) if k != j)
            new = max(0.0, num / AtA[j][j])
            delta = max(delta, abs(new - x[j]))
            x[j] = new
        if delta < tol:
            break
    return x


def _r2(pred: list[float], y: list[float]) -> tuple[float, float]:
    mu = statistics.fmean(y)
    sse = sum((p - v) ** 2 for p, v in zip(pred, y))
    sst = sum((v - mu) ** 2 for v in y) or 1e-12
    return 1 - sse / sst, math.sqrt(sse / len(y))


def fit_host(seqs: list[dict[str, Any]], iso: dict[str, float], timer_end: float | None
             ) -> tuple[dict[str, float], dict[str, Any]]:
    """Host-cost model from the `host` suite (microseconds inside the fit):

        sequence host time = entry + sum_i iso(c_i) + kappa * L * ln(D),   entry, kappa >= 0

    `iso` are the measured isolated costs. For comparison, the purely additive mixed-sequence fit
    (one free cost per class) is stored in `host_fit["additive"]`; it fits the random sequences
    better but over-predicts runs of few classes (round-2 dev check)."""
    y = [r["median_s"] * 1e6 for r in seqs]
    iso_us = {k: v * 1e6 for k, v in iso.items()}
    base, A = [], []
    for r in seqs:
        known = {k: n for k, n in r["counts"].items() if k in iso_us}
        L, D = sum(known.values()), len(known)
        base.append(sum(iso_us[k] * n for k, n in known.items()))
        A.append([1.0, L * math.log(max(1, D))])
    entry, kappa = nnls(A, [v - b for v, b in zip(y, base)])
    r2, rmse = _r2([b + entry + kappa * a[1] for b, a in zip(base, A)], y)
    names = sorted({k for r in seqs for k in r["counts"]} | set(iso))
    Aa = [[1.0] + [float(r["counts"].get(k, 0)) for k in names] for r in seqs]
    xa = nnls(Aa, y)
    r2a, rmsea = _r2([sum(a * c for a, c in zip(row, xa)) for row in Aa], y)
    host = {**iso, "entry": entry * 1e-6, "kappa": kappa * 1e-6}
    if timer_end is not None:
        host["timer_end"] = timer_end
    fit = {"n_sequences": len(seqs), "r2": r2, "rmse_s": rmse * 1e-6,
           "method": "isolated cost + kappa * L * ln(distinct classes) + entry; nnls on random sequences",
           "additive": {"r2": r2a, "rmse_s": rmsea * 1e-6, "entry": xa[0] * 1e-6,
                        "cost_s": {k: c * 1e-6 for k, c in zip(names, xa[1:])}}}
    return host, fit
