"""Standalone GPU probe for the Phase 3 hardware model (depends on torch only, never on researchloop).

It runs as an ordinary Phase 1 experiment (scheduler, GPU locks, supervisor), so it reads its
parameters from ``$RL_PARAMS_FILE`` and writes its records to ``$RL_METRICS_FILE``. It can also be
run by hand: ``python probe.py params.json out.json``.

Suites
------
``micro``      synthetic micro-benchmarks that calibrate a device: per-op-class efficiency curves
               (GEMM/BMM/SDPA per dtype, elementwise/cast/softmax/layernorm bandwidth), host<->device
               and device<->device transfer curves (pinned and pageable), host dispatch cost per op
               and the minimum GPU time of a kernel.
``host``       (3.1) host-side cost model: random sequences of eager ops (kernel launches and
               non-kernel ops such as view/permute/select, events, stream switches) timed on the
               host after a synchronize, for a regression of host time on op counts; the end-of-
               region event cost; and pageable-copy curves with cold (rotating) source buffers.
``workloads``  end-to-end timings of explicit workloads whose structure the analytical model mirrors
               (``researchloop.hwmodel.workloads``): gemm, linear_cast, elementwise, mlp,
               transformer_block, offload_mlp, dual_gpu_mlp.

Measurement protocol (frozen, see docs/phase3/MEASUREMENT_PROTOCOL.md): warmup, then repeats;
single-device timings use CUDA events around the work with a synchronize before reading; the
dual-GPU workload synchronizes both devices around a wall-clock timer. Per-op curves time R
back-to-back launches and divide by R (GPU throughput time; the host dispatch cost is measured
separately). Medians are reported with all samples. Nothing here is profiled: profiler timings
are never mixed with these.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

PROBE_VERSION = "3.1"  # 3.1 adds the `host` suite and workload host timing; 3.0 suites unchanged
DT = {"float32": torch.float32, "tf32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def esize(dtype: str) -> int:
    return 4 if dtype in ("float32", "tf32") else 2


def set_tf32(dtype: str, tf32: bool | None = None) -> None:
    on = (dtype == "tf32") if tf32 is None else bool(tf32)
    torch.backends.cuda.matmul.allow_tf32 = on
    torch.backends.cudnn.allow_tf32 = on


# ----------------------------------------------------------------------------- telemetry (NVML via ctypes)
class Nvml:
    """Minimal NVML reader through ctypes, so the probe needs no extra Python package. Every read
    is optional: a missing library or call yields None, never an error."""

    def __init__(self) -> None:
        self.lib = None
        self.handles: dict[int, ctypes.c_void_p] = {}
        try:
            self.lib = ctypes.CDLL("libnvidia-ml.so.1")
            if self.lib.nvmlInit_v2() != 0:
                self.lib = None
        except OSError:
            self.lib = None

    def handle(self, index: int):
        if self.lib is None:
            return None
        if index not in self.handles:
            uuid = str(getattr(torch.cuda.get_device_properties(index), "uuid", ""))
            if not uuid:
                return None
            h = ctypes.c_void_p()
            if self.lib.nvmlDeviceGetHandleByUUID(f"GPU-{uuid}".encode(), ctypes.byref(h)) != 0:
                return None
            self.handles[index] = h
        return self.handles[index]

    def read(self, index: int = 0) -> dict:
        h = self.handle(index)
        if h is None:
            return {}
        out: dict = {}
        v = ctypes.c_uint()
        if self.lib.nvmlDeviceGetClockInfo(h, 1, ctypes.byref(v)) == 0:  # NVML_CLOCK_SM
            out["sm_clock_mhz"] = v.value
        if self.lib.nvmlDeviceGetClockInfo(h, 2, ctypes.byref(v)) == 0:  # NVML_CLOCK_MEM
            out["mem_clock_mhz"] = v.value
        if self.lib.nvmlDeviceGetTemperature(h, 0, ctypes.byref(v)) == 0:
            out["temperature_c"] = v.value
        if self.lib.nvmlDeviceGetPowerUsage(h, ctypes.byref(v)) == 0:
            out["power_w"] = v.value / 1000.0
        r = ctypes.c_ulonglong()
        if self.lib.nvmlDeviceGetCurrentClocksThrottleReasons(h, ctypes.byref(r)) == 0:
            out["throttle_reasons"] = r.value
        return out


NVML: Nvml | None = None


def tele(index: int = 0) -> dict:
    return NVML.read(index) if NVML is not None else {}


_SENT: dict = {}


def sentinel(dev: torch.device) -> dict:
    """Short fixed reference kernels: a compute-bound fp32 GEMM and a memory-bound add. Their
    times estimate the device's current performance state, which NVML does not always show
    (observed on this workstation: a 2x GEMM slowdown at an unchanged reported SM clock)."""
    if dev not in _SENT:
        _SENT[dev] = (torch.randn(1024, 1024, device=dev), torch.randn(2 ** 22, device=dev))
    a, x = _SENT[dev]
    out = {}
    for name, fn in (("gemm_s", lambda: a @ a), ("ew_s", lambda: torch.add(x, 1.0))):
        fn()
        torch.cuda.synchronize(dev)
        vals = []
        for _ in range(5):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(4):
                fn()
            e.record()
            torch.cuda.synchronize(dev)
            vals.append(s.elapsed_time(e) / 1000.0 / 4)
        out[name] = statistics.median(vals)
    return out


def warm_up(dev: torch.device, seconds: float) -> dict:
    """Sustained load until clocks settle (laptop GPUs start in a low-power state)."""
    a = torch.randn(2048, 2048, device=dev)
    t0 = time.time()
    while time.time() - t0 < seconds:
        for _ in range(10):
            a @ a
        torch.cuda.synchronize(dev)
    del a
    return tele(dev.index or 0)


# ----------------------------------------------------------------------------- timing helpers
def time_events(fn, warmup: int, repeats: int, dev: torch.device) -> list[float]:
    with torch.cuda.device(dev):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(dev)
        out = []
        for _ in range(repeats):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize(dev)
            out.append(s.elapsed_time(e) / 1000.0)
        return out


def time_throughput(fn, dev: torch.device, min_total_s: float = 0.02, samples: int = 5) -> list[float]:
    """Per-call GPU time from R back-to-back launches between two events."""
    with torch.cuda.device(dev):
        fn()
        torch.cuda.synchronize(dev)
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize(dev)
        one = max(s.elapsed_time(e) / 1000.0, 1e-6)
        reps = int(min(2000, max(3, math.ceil(min_total_s / one))))
        out = []
        for _ in range(samples):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            # keep the GPU busy while the host enqueues the reps, so the events see GPU time only
            torch.cuda._sleep(int(min(2e8, reps * 15e-6 * 2.1e9)))
            s.record()
            for _ in range(reps):
                fn()
            e.record()
            torch.cuda.synchronize(dev)
            out.append(s.elapsed_time(e) / 1000.0 / reps)
        return out


def summary(samples: list[float], index: int = 0) -> dict:
    srt = sorted(samples)
    q1 = srt[len(srt) // 4]
    q3 = srt[(3 * len(srt)) // 4]
    return {"median_s": statistics.median(samples), "iqr_s": q3 - q1, "min_s": srt[0], "samples": samples,
            "tele": tele(index), "sentinel": _LAST_SENT.get("v")}


_LAST_SENT: dict = {}


def mark(dev: torch.device) -> None:
    """Refresh the sentinel attached to the records that follow."""
    _LAST_SENT["v"] = sentinel(dev)


# ----------------------------------------------------------------------------- micro suite
def micro(p: dict, dev: torch.device) -> list[dict]:
    recs: list[dict] = []
    quick = bool(p.get("quick", False))
    sizes = p.get("gemm_sizes") or ([256, 1024, 4096] if quick else
                                    [128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096])
    for dt in p.get("gemm_dtypes", ["float32", "tf32", "float16", "bfloat16"]):
        set_tf32("float32")
        mark(dev)
        set_tf32(dt)
        for s in sizes:
            a = torch.randn(s, s, device=dev, dtype=DT[dt])
            b = torch.randn(s, s, device=dev, dtype=DT[dt])
            r = summary(time_throughput(lambda: a @ b, dev))
            recs.append({"cls": f"gemm_{dt}", "flops": 2.0 * s ** 3, "bytes": 3.0 * s * s * esize(dt),
                         "shape": [s, s, s], **r})
            del a, b
        # batched GEMM as used by explicit attention: (b, S, dh) x (b, dh, S) and (b, S, S) x (b, S, dh)
        for S in ([128, 512, 2048] if quick else [64, 128, 256, 512, 1024, 2048]):
            for fam, (m, k, n) in (("qk", (S, 64, S)), ("av", (S, S, 64))):
                bt = 32
                a = torch.randn(bt, m, k, device=dev, dtype=DT[dt])
                b = torch.randn(bt, k, n, device=dev, dtype=DT[dt])
                r = summary(time_throughput(lambda: torch.bmm(a, b), dev))
                recs.append({"cls": f"bmm_{dt}", "flops": 2.0 * bt * m * k * n,
                             "bytes": float(bt * (m * k + k * n + m * n) * esize(dt)), "shape": [bt, m, k, n],
                             "family": fam, **r})
                del a, b
    set_tf32("float32")
    # fused attention (SDPA) per dtype
    mark(dev)
    for dt in p.get("sdpa_dtypes", ["float32", "float16", "bfloat16"]):
        for S in ([128, 512, 2048] if quick else [64, 128, 256, 512, 1024, 2048]):
            B, H, dh = 4, 8, 64
            q, k, v = (torch.randn(B, H, S, dh, device=dev, dtype=DT[dt]) for _ in range(3))
            r = summary(time_throughput(lambda: F.scaled_dot_product_attention(q, k, v), dev))
            recs.append({"cls": f"sdpa_{dt}", "flops": 4.0 * B * H * S * S * dh,
                         "bytes": 4.0 * B * H * S * dh * esize(dt), "shape": [B, H, S, dh], **r})
            del q, k, v
    # memory-bound classes (bytes moved -> achieved bandwidth)
    exps = [12, 16, 20, 24] if quick else [10, 12, 14, 16, 18, 20, 22, 24, 26]
    for dt in ("float32", "float16"):
        es = esize(dt)
        mark(dev)
        for e in exps:
            n = 2 ** e
            x = torch.randn(n, device=dev, dtype=DT[dt])
            r = summary(time_throughput(lambda: torch.add(x, 1.0), dev))
            recs.append({"cls": "ew", "dtype": dt, "elements": n, "bytes": 2.0 * n * es, "flops": float(n), **r})
            if dt == "float32":
                r = summary(time_throughput(lambda: x.to(torch.float16), dev))
                recs.append({"cls": "cast", "elements": n, "bytes": 6.0 * n, "flops": 0.0, **r})
            cols = 1024
            if n >= cols:
                xr = x.view(n // cols, cols)
                r = summary(time_throughput(lambda: torch.softmax(xr, -1), dev))
                recs.append({"cls": "softmax", "dtype": dt, "elements": n, "bytes": 2.0 * n * es,
                             "flops": 5.0 * n, **r})
                r = summary(time_throughput(lambda: F.layer_norm(xr, (cols,)), dev))
                recs.append({"cls": "layernorm", "dtype": dt, "elements": n, "bytes": 2.0 * n * es,
                             "flops": 8.0 * n, **r})
            r = summary(time_throughput(lambda: x.clone(), dev))
            recs.append({"cls": "copy", "dtype": dt, "elements": n, "bytes": 2.0 * n * es, "flops": 0.0, **r})
            r = summary(time_throughput(lambda: F.gelu(x), dev))
            recs.append({"cls": "gelu", "dtype": dt, "elements": n, "bytes": 2.0 * n * es, "flops": 8.0 * n, **r})
            del x
    # host <-> device transfers
    texps = [12, 18, 24, 27] if quick else [12, 14, 16, 18, 20, 22, 24, 26, 28]
    for e in texps:
        nbytes = 2 ** e
        for pinned in (True, False):
            h = torch.empty(nbytes, dtype=torch.uint8, pin_memory=pinned)
            d = torch.empty(nbytes, dtype=torch.uint8, device=dev)
            r = summary(time_throughput(lambda: d.copy_(h, non_blocking=pinned), dev, samples=3))
            recs.append({"cls": f"h2d_{'pinned' if pinned else 'pageable'}", "bytes": float(nbytes), **r})
            r = summary(time_throughput(lambda: h.copy_(d, non_blocking=pinned), dev, samples=3))
            recs.append({"cls": f"d2h_{'pinned' if pinned else 'pageable'}", "bytes": float(nbytes), **r})
            del h, d
    # device <-> device (P2P or driver-staged through the host)
    if torch.cuda.device_count() >= 2:
        d0, d1 = torch.device("cuda:0"), torch.device("cuda:1")
        recs.append({"cls": "p2p_access", "can_access_0_1": torch.cuda.can_device_access_peer(0, 1),
                     "can_access_1_0": torch.cuda.can_device_access_peer(1, 0)})
        for e in texps:
            nbytes = 2 ** e
            for src, dst, tag in ((d0, d1, "d2d_0to1"), (d1, d0, "d2d_1to0")):
                a = torch.empty(nbytes, dtype=torch.uint8, device=src)
                b = torch.empty(nbytes, dtype=torch.uint8, device=dst)

                def cp() -> None:
                    b.copy_(a)
                ts = []
                for _ in range(3):
                    torch.cuda.synchronize(src)
                    torch.cuda.synchronize(dst)
                    reps = max(1, int(min(200, 2e8 / nbytes)))
                    t0 = time.perf_counter()
                    for _ in range(reps):
                        cp()
                    torch.cuda.synchronize(src)
                    torch.cuda.synchronize(dst)
                    ts.append((time.perf_counter() - t0) / reps)
                recs.append({"cls": tag, "bytes": float(nbytes), **summary(ts)})
                del a, b
    # host dispatch cost per op (GPU fast relative to host) and minimum GPU kernel time
    tiny = torch.ones(8, 8, device=dev)
    tq = torch.ones(1, 1, 8, 64, device=dev, dtype=torch.float16)
    hp = torch.ones(8, 8).pin_memory()
    hq = torch.ones(8, 8)
    ops = {"add": lambda: torch.add(tiny, 1.0), "matmul": lambda: tiny @ tiny,
           "cast": lambda: tiny.to(torch.float16), "softmax": lambda: torch.softmax(tiny, -1),
           "layernorm": lambda: F.layer_norm(tiny, (8,)), "gelu": lambda: F.gelu(tiny),
           "sdpa": lambda: F.scaled_dot_product_attention(tq, tq, tq),
           "copy_view": lambda: tiny.t().contiguous(), "noop_to": lambda: tiny.to(torch.float32),
           "h2d": lambda: hp.to(dev, non_blocking=True), "h2d_pageable": lambda: hq.to(dev)}
    if torch.cuda.device_count() >= 2:
        t1 = torch.ones(8, 8, device="cuda:1")
        ops["d2d"] = lambda: t1.to(dev)
    for name, fn in ops.items():
        for _ in range(50):
            fn()
        torch.cuda.synchronize(dev)
        vals = []
        for _ in range(5):
            N = 2000
            t0 = time.perf_counter()
            for _ in range(N):
                fn()
            vals.append((time.perf_counter() - t0) / N)
            torch.cuda.synchronize(dev)
        recs.append({"cls": "host_dispatch", "op": name, **summary(vals)})
    vals = []
    for _ in range(5):
        torch.cuda.synchronize(dev)
        torch.cuda._sleep(int(2e7))  # keeps the GPU busy so the host runs ahead of it
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(200):
            torch.add(tiny, 1.0)
        e.record()
        torch.cuda.synchronize(dev)
        vals.append(s.elapsed_time(e) / 1000.0 / 200)
    recs.append({"cls": "kernel_min", **summary(vals)})
    # does the issuing host thread wait for a transfer? (host return time vs completion time, 64 MiB)
    nb = 2 ** 26
    cases = {"h2d_pinned": (torch.empty(nb, dtype=torch.uint8).pin_memory(), dev, True),
             "h2d_pageable": (torch.empty(nb, dtype=torch.uint8), dev, False)}
    if torch.cuda.device_count() >= 2:
        cases["d2d_1to0"] = (torch.empty(nb, dtype=torch.uint8, device="cuda:1"), dev, False)
        cases["d2d_0to1"] = (torch.empty(nb, dtype=torch.uint8, device=dev), torch.device("cuda:1"), False)
    for tag, (src_t, dst, nbk) in cases.items():
        ret, done = [], []
        for _ in range(3):
            for i in range(torch.cuda.device_count()):
                torch.cuda.synchronize(i)
            t0 = time.perf_counter()
            y = src_t.to(dst, non_blocking=nbk)
            t1 = time.perf_counter()
            for i in range(torch.cuda.device_count()):
                torch.cuda.synchronize(i)
            t2 = time.perf_counter()
            ret.append(t1 - t0)
            done.append(t2 - t0)
            del y
        r, d_ = statistics.median(ret), statistics.median(done)
        recs.append({"cls": "transfer_semantics", "kind": tag, "bytes": float(nb), "host_return_s": r,
                     "complete_s": d_, "host_blocking": r >= 0.8 * d_})
    # host -> host (memcpy bandwidth of system memory)
    src = torch.empty(2 ** 27, dtype=torch.uint8)
    dst = torch.empty_like(src)
    vals = []
    for _ in range(5):
        t0 = time.perf_counter()
        dst.copy_(src)
        vals.append(time.perf_counter() - t0)
    recs.append({"cls": "h2h", "bytes": float(2 ** 27), **summary(vals)})
    return recs


# ----------------------------------------------------------------------------- host suite (3.1)
def host_issue(fn, repeats: int) -> dict:
    """Host time to issue one forward pass: synchronize every device, then time the call on the host
    (no synchronize inside). Launches are asynchronous, so this is the host's issue time, plus any time
    the host is blocked (pageable copies)."""
    n = torch.cuda.device_count()
    v = []
    for _ in range(repeats):
        for i in range(n):
            torch.cuda.synchronize(i)
        t0 = time.perf_counter()
        fn()
        v.append(time.perf_counter() - t0)
    for i in range(n):
        torch.cuda.synchronize(i)
    srt = sorted(v)
    return {"median_s": statistics.median(v), "min_s": srt[0], "samples": v}


def host_vocab(dev: torch.device) -> dict:
    """One callable per host-cost class, on representative (not tiny) tensors, written the way the
    workloads write them. Copies that block the host are not included (they keep their 3.0 classes)."""
    d, B, S, H, dh = 512, 2, 256, 8, 64
    x2 = torch.randn(256, 1024, device=dev)
    x1 = torch.randn(2 ** 18, device=dev)
    a3 = torch.randn(B, S, d, device=dev)
    b3 = torch.randn(B, S, d, device=dev)
    w = torch.randn(d, d, device=dev)
    m = torch.randn(384, 384, device=dev)
    q4 = torch.randn(B, H, S, dh, device=dev)
    kt = q4.transpose(-2, -1)
    nc = q4.transpose(1, 2)  # non-contiguous view
    qkv = torch.randn(B, S, 3 * d, device=dev)
    q5 = qkv.view(B, S, 3, H, dh).permute(2, 0, 3, 1, 4)
    hp = torch.empty(2 ** 16, dtype=torch.uint8).pin_memory()
    side = torch.cuda.Stream(device=dev)
    cur = torch.cuda.current_stream(dev)
    ev0 = torch.cuda.Event()
    ev0.record(cur)
    g = torch.empty(2 ** 16, device=dev)

    def ev_rec():
        e = torch.cuda.Event()
        e.record(side)

    def stream_ctx():
        with torch.cuda.stream(side):
            pass
    return {
        "ew": lambda: torch.add(x1, 1.0), "ew_nd": lambda: a3 + b3, "mul_scalar": lambda: q4 * 0.125,
        "cast": lambda: x2.to(torch.float16), "noop_to": lambda: x2.to(torch.float32),
        "gelu": lambda: F.gelu(x2), "softmax": lambda: torch.softmax(q4, -1),
        "layernorm": lambda: F.layer_norm(a3, (d,)), "matmul": lambda: m @ m, "matmul_nd": lambda: a3 @ w,
        "bmm": lambda: torch.matmul(q4, kt), "sdpa": lambda: F.scaled_dot_product_attention(q4, q4, q4),
        "copy_view": lambda: nc.contiguous(), "view": lambda: qkv.view(B, S, 3, H, dh),
        "permute": lambda: qkv.permute(2, 0, 1), "select": lambda: q5[0], "transpose": lambda: q4.transpose(-2, -1),
        "h2d": lambda: hp.to(dev, non_blocking=True), "event_record": ev_rec, "wait_event": lambda: cur.wait_event(ev0),
        "record_stream": lambda: g.record_stream(cur), "stream_ctx": stream_ctx,
    }


def host_suite(p: dict, dev: torch.device) -> list[dict]:
    import random
    recs: list[dict] = []
    mark(dev)
    vocab = host_vocab(dev)
    names = sorted(vocab)
    # isolated cost per class (tight loop), reported for comparison with the regression
    for name in names:
        fn = vocab[name]
        for _ in range(30):
            fn()
        torch.cuda.synchronize(dev)
        vals = []
        for _ in range(5):
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for _ in range(200):
                fn()
            vals.append((time.perf_counter() - t0) / 200)
        torch.cuda.synchronize(dev)
        recs.append({"cls": "host_iso", "op": name, **summary(vals)})
    # random sequences: host time after a synchronize (as at the start of every timed forward pass)
    rng = random.Random(int(p.get("seed", 0)))
    n_seq, lo, hi = int(p.get("host_sequences", 160)), int(p.get("host_len_min", 2)), int(p.get("host_len_max", 30))
    reps = int(p.get("host_repeats", 9))
    for _ in range(n_seq):
        seq = [rng.choice(names) for _ in range(rng.randint(lo, hi))]
        fns = [vocab[k] for k in seq]

        def run():
            for f in fns:
                f()
        for _ in range(2):
            run()
        v = []
        for _ in range(reps):
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            run()
            v.append(time.perf_counter() - t0)
        torch.cuda.synchronize(dev)
        counts: dict = {}
        for k in seq:
            counts[k] = counts.get(k, 0) + 1
        recs.append({"cls": "host_seq", "counts": counts, "length": len(seq), "median_s": statistics.median(v),
                     "samples": v})
    # cost of closing an event-timed region: GPU-side gap between two event records issued back to back
    vals = []
    for _ in range(15):
        torch.cuda.synchronize(dev)
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        e.record()
        torch.cuda.synchronize(dev)
        vals.append(s.elapsed_time(e) / 1000.0)
    recs.append({"cls": "timer_end", **summary(vals)})
    # pageable copies with cold sources: rotate over distinct host buffers (>= 256 MiB in total), so the
    # source is not resident in the CPU caches, as when a workload streams distinct weights
    mark(dev)
    for e in p.get("cold_exps", [16, 18, 20, 22, 23, 24, 26, 28]):
        nbytes = 2 ** e
        k = max(2, (2 ** 28) // nbytes)
        hs = [torch.empty(nbytes, dtype=torch.uint8) for _ in range(k)]
        for h in hs:
            h.fill_(1)  # touch every page once
        dd = torch.empty(nbytes, dtype=torch.uint8, device=dev)
        for tag, fn in (("h2d_pageable_cold", lambda h: dd.copy_(h)), ("d2h_pageable_cold", lambda h: h.copy_(dd))):
            fn(hs[0])
            torch.cuda.synchronize(dev)
            ts = []
            for _ in range(3):
                torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                for h in hs:
                    fn(h)
                torch.cuda.synchronize(dev)
                ts.append((time.perf_counter() - t0) / k)
            recs.append({"cls": tag, "bytes": float(nbytes), "buffers": k, **summary(ts)})
        del hs, dd
    return recs


# ----------------------------------------------------------------------------- workloads
def _rand(shape, dt, dev, scale=1.0):
    return torch.randn(*shape, device=dev, dtype=DT[dt]) * scale


def build_workload(w: dict, dev: torch.device):
    """Return a zero-arg callable that runs one forward pass of the workload."""
    kind = w["kind"]
    dt = w.get("dtype", "float32")
    set_tf32(dt, w.get("tf32"))
    if kind == "gemm":
        a, b = _rand((w["m"], w["k"]), dt, dev), _rand((w["k"], w["n"]), dt, dev)
        return lambda: a @ b
    if kind == "linear_cast":
        x = torch.randn(w["m"], w["k"], device=dev)
        wt = torch.randn(w["k"], w["n"], device=dev) / w["k"] ** 0.5
        tdt = DT[dt]

        def f():
            return (x.to(tdt) @ wt.to(tdt)).float()
        return f
    if kind == "elementwise":
        x0 = _rand((w["n"],), dt, dev)

        def f():
            x = x0
            for _ in range(w["layers"]):
                x = torch.add(x, 1.0)
            return x
        return f
    if kind == "mlp":
        d, r, L = w["d"], w.get("ratio", 4), w.get("layers", 1)
        x0 = _rand((w["tokens"], d), dt, dev)
        ws = [(_rand((d, r * d), dt, dev, d ** -0.5), _rand((r * d, d), dt, dev, (r * d) ** -0.5)) for _ in range(L)]

        def f():
            x = x0
            for w1, w2 in ws:
                h = x @ w1
                h = F.gelu(h)
                x = h @ w2
                del h
            return x
        return f
    if kind == "transformer_block":
        B, S, d, H = w["batch"], w["seq"], w["d"], w["heads"]
        dh = d // H
        r = w.get("ratio", 4)
        x0 = _rand((B, S, d), dt, dev)
        wqkv, wo = _rand((d, 3 * d), dt, dev, d ** -0.5), _rand((d, d), dt, dev, d ** -0.5)
        w1, w2 = _rand((d, r * d), dt, dev, d ** -0.5), _rand((r * d, d), dt, dev, (r * d) ** -0.5)
        scale = dh ** -0.5
        math_attn = w.get("attn", "sdpa") == "math"

        def f():
            h = F.layer_norm(x0, (d,))
            qkv = h @ wqkv
            del h
            qkv = qkv.view(B, S, 3, H, dh).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0].contiguous(), qkv[1].contiguous(), qkv[2].contiguous()
            del qkv
            if math_attn:
                s = torch.matmul(q, k.transpose(-2, -1))
                s = s * scale
                p_ = torch.softmax(s, -1)
                del s
                o = torch.matmul(p_, v)
                del p_
            else:
                o = F.scaled_dot_product_attention(q, k, v)
            del q, k, v
            o = o.transpose(1, 2).reshape(B, S, d)
            y = o @ wo
            del o
            x = x0 + y
            del y
            h2 = F.layer_norm(x, (d,))
            m = h2 @ w1
            del h2
            m = F.gelu(m)
            m2 = m @ w2
            del m
            out = x + m2
            return out
        return f
    if kind == "offload_mlp":
        d, r, L = w["d"], w.get("ratio", 4), w["layers"]
        mode, pinned = w.get("mode", "serial"), bool(w.get("pinned", True))
        x0 = _rand((w["tokens"], d), dt, dev)
        if mode == "resident":
            ws = [(_rand((d, r * d), dt, dev, d ** -0.5), _rand((r * d, d), dt, dev, (r * d) ** -0.5))
                  for _ in range(L)]
        else:
            ws = []
            for _ in range(L):
                a = torch.randn(d, r * d, dtype=DT[dt]) * d ** -0.5
                b = torch.randn(r * d, d, dtype=DT[dt]) * (r * d) ** -0.5
                if pinned:
                    a, b = a.pin_memory(), b.pin_memory()
                ws.append((a, b))
        side = torch.cuda.Stream(device=dev)

        def layer(x, w1, w2):
            h = x @ w1
            h = F.gelu(h)
            return h @ w2

        def f():
            x = x0
            if mode == "resident":
                for w1, w2 in ws:
                    x = layer(x, w1, w2)
                return x
            if mode == "serial":
                for w1, w2 in ws:
                    g1 = w1.to(dev, non_blocking=pinned)
                    g2 = w2.to(dev, non_blocking=pinned)
                    x = layer(x, g1, g2)
                    del g1, g2
                return x
            # prefetch: copies of layer l+1 on a side stream overlap compute of layer l
            cur = torch.cuda.current_stream(dev)

            def fetch(i):
                with torch.cuda.stream(side):
                    g = (ws[i][0].to(dev, non_blocking=pinned), ws[i][1].to(dev, non_blocking=pinned))
                    ev = torch.cuda.Event()
                    ev.record(side)
                return g, ev
            nxt = fetch(0)
            for i in range(L):
                (g1, g2), ev = nxt
                cur.wait_event(ev)
                g1.record_stream(cur)
                g2.record_stream(cur)
                if i + 1 < L:
                    nxt = fetch(i + 1)
                x = layer(x, g1, g2)
                del g1, g2
            return x
        return f
    if kind == "dual_gpu_mlp":
        d, r, L, split, M = w["d"], w.get("ratio", 4), w["layers"], w["split"], w.get("microbatches", 1)
        d0, d1 = torch.device("cuda:0"), torch.device("cuda:1")
        set_tf32(dt, w.get("tf32"))
        xs = [_rand((w["tokens"], d), dt, d0) for _ in range(M)]
        ws = [(_rand((d, r * d), dt, d0 if i < split else d1, d ** -0.5),
               _rand((r * d, d), dt, d0 if i < split else d1, (r * d) ** -0.5)) for i in range(L)]

        def f():
            outs = []
            for x in xs:
                for i in range(split):
                    x = F.gelu(x @ ws[i][0]) @ ws[i][1]
                if split < L:
                    x = x.to(d1)
                    for i in range(split, L):
                        x = F.gelu(x @ ws[i][0]) @ ws[i][1]
                outs.append(x)
            return outs
        return f
    raise ValueError(f"unknown workload kind {kind!r}")


def run_workloads(p: dict, dev: torch.device) -> list[dict]:
    recs = []
    warmup, repeats = int(p.get("warmup", 3)), int(p.get("repeats", 15))
    # allocate library workspaces (cuBLAS per dtype, SDPA) once, so they are not attributed to a workload
    for i in range(torch.cuda.device_count()):
        d_ = torch.device(f"cuda:{i}")
        for dt in ("float32", "float16", "bfloat16"):
            a = torch.ones(64, 64, device=d_, dtype=DT[dt])
            (a @ a).sum().item()
            q = torch.ones(1, 1, 64, 64, device=d_, dtype=DT[dt])
            F.scaled_dot_product_attention(q, q, q)
            torch.bmm(a[None], a[None])
        torch.cuda.synchronize(d_)
    for w in p["workloads"]:
        rec = {"workload": w, "ok": False, "oom": False}
        try:
            mark(dev)
            torch.cuda.empty_cache()
            for i in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(i)
            base_alloc = torch.cuda.memory_allocated(dev)
            fn = build_workload(w, dev)
            torch.cuda.synchronize(dev)
            for i in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(i)  # build-time temporaries are not the workload's
            if w["kind"] == "dual_gpu_mlp":
                for _ in range(warmup):
                    fn()
                samples = []
                for _ in range(repeats):
                    torch.cuda.synchronize(0)
                    torch.cuda.synchronize(1)
                    t0 = time.perf_counter()
                    fn()
                    torch.cuda.synchronize(0)
                    torch.cuda.synchronize(1)
                    samples.append(time.perf_counter() - t0)
            else:
                samples = time_events(fn, warmup, repeats, dev)
            if p.get("host_timing"):
                rec["host_issue"] = host_issue(fn, repeats)
            if p.get("marker"):
                torch.cuda._sleep(1000)  # a spin kernel that marks the end of the timed region in a profiler trace
                torch.cuda.synchronize(dev)
            rec.update(summary(samples))
            rec["peak_alloc_mb"] = (torch.cuda.max_memory_allocated(dev) - base_alloc) / 2 ** 20
            rec["peak_alloc_total_mb"] = torch.cuda.max_memory_allocated(dev) / 2 ** 20
            rec["peak_reserved_mb"] = torch.cuda.max_memory_reserved(dev) / 2 ** 20
            if w["kind"] == "dual_gpu_mlp":
                rec["peak_alloc_mb_dev1"] = torch.cuda.max_memory_allocated(1) / 2 ** 20
            rec["ok"] = True
            del fn
        except torch.cuda.OutOfMemoryError as e:
            rec.update(oom=True, error=str(e).splitlines()[0][:300])
        except Exception as e:  # recorded, never hidden
            rec.update(error=f"{type(e).__name__}: {e}"[:300])
        finally:
            set_tf32("float32")
            torch.cuda.empty_cache()
        recs.append(rec)
    return recs


def device_info(dev: torch.device) -> dict:
    pr = torch.cuda.get_device_properties(dev)
    free, total = torch.cuda.mem_get_info(dev)
    return {"name": pr.name, "sm_count": pr.multi_processor_count, "cc": f"{pr.major}.{pr.minor}",
            "total_memory_mb": pr.total_memory / 2 ** 20, "free_memory_mb_at_start": free / 2 ** 20,
            "l2_cache_bytes": getattr(pr, "L2_cache_size", None), "uuid": str(getattr(pr, "uuid", "")),
            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "device_count": torch.cuda.device_count()}


def main() -> None:
    if len(sys.argv) >= 3:
        params_file, out_file = sys.argv[1], sys.argv[2]
    else:
        params_file, out_file = os.environ["RL_PARAMS_FILE"], os.environ["RL_METRICS_FILE"]
    p = json.load(open(params_file))
    torch.manual_seed(int(p.get("seed", 0)))
    assert torch.cuda.is_available(), "CUDA not available"
    dev = torch.device("cuda:0")
    torch.cuda.init()
    global NVML
    NVML = Nvml()
    t0 = time.time()
    tele_start = tele(0)
    tele_warm = warm_up(dev, float(p.get("warmup_s", 1.0)))
    sent_start = sentinel(dev)
    info = device_info(dev)
    devices = [device_info(torch.device(f"cuda:{i}")) for i in range(torch.cuda.device_count())]
    suite = p.get("suite", "micro")
    recs = micro(p, dev) if suite == "micro" else host_suite(p, dev) if suite == "host" else run_workloads(p, dev)
    out = {"probe_version": PROBE_VERSION, "suite": suite, "device": info, "devices": devices,
           "torch": torch.__version__, "cuda": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version(), "elapsed_probe_s": time.time() - t0,
           "tele_start": tele_start, "tele_after_warmup": tele_warm, "tele_end": tele(0),
           "sentinel_start": sent_start, "sentinel_end": sentinel(dev),
           "records": recs, "n_records": len(recs),
           "n_ok": sum(1 for r in recs if r.get("ok", True))}
    with open(out_file, "w") as f:
        json.dump(out, f)
    print(json.dumps({k: v for k, v in out.items() if k != "records"}))


if __name__ == "__main__":
    main()
