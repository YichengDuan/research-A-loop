"""Execution graphs of the probe's workloads (M3.1/M3.2).

Each builder mirrors, op for op, the eager PyTorch code in `probe.build_workload`: one node per
kernel launch, transfer, synchronization and (3.1) non-kernel host op (view, permute, select,
transpose, event record/wait, stream switch), in host issue order, with the CUDA stream it is
ordered on, explicit cross-stream dependencies (events), whether the host thread blocks, the
host dispatch class (3.0) and host-cost class (3.1, `Node.host`), and the bytes each node
allocates and releases (for the VRAM model).

Graphs for other workloads can be built the same way, or derived from a profiler timeline
(`diagnosis.graph_from_timeline`).
"""

from __future__ import annotations

from typing import Any, Callable

from researchloop.hwmodel.schema import ExecutionGraph, Node

ALIGN = 512  # PyTorch caching allocator rounds every block to 512 bytes


def esize(dtype: str) -> int:
    return 4 if dtype in ("float32", "tf32") else 2


def mm_class(dtype: str, tf32: bool | None) -> str:
    if dtype in ("float32", "tf32"):
        return "tf32" if (dtype == "tf32" or tf32) else "float32"
    return dtype


def rnd(b: float) -> float:
    return float(-(-int(b) // ALIGN) * ALIGN) if b > 0 else 0.0


class _G:
    def __init__(self, w: dict[str, Any]):
        self.w = w
        self.nodes: list[Node] = []
        self.persist: dict[int, float] = {}
        self.n = 0

    def persistent(self, dev: int, nbytes: float) -> None:
        self.persist[dev] = self.persist.get(dev, 0.0) + rnd(nbytes)

    def add(self, kind: str, op: str, *, flops: float = 0.0, nbytes: float = 0.0, alloc: float = 0.0,
            dispatch: str | None = "add", stream: str = "s0", device: int = 0, deps: list[str] | None = None,
            free: list[str] | None = None, host_blocking: bool = False, dst: int | None = None,
            host: str | None = None, **meta: Any) -> str:
        self.n += 1
        nid = f"n{self.n}"
        self.nodes.append(Node(id=nid, kind=kind, op=op, flops=flops, bytes=nbytes, alloc_bytes=rnd(alloc),
                               dispatch=dispatch, stream=stream, device=device, deps=deps or [],
                               free_after=free or [], host_blocking=host_blocking, dst_device=dst, host=host,
                               meta=meta))
        return nid

    def hop(self, cls_: str, device: int = 0) -> str:
        """A non-kernel host op (3.1): host time only, no GPU resource, no launch in the 3.0 model."""
        return self.add("host", "noop", dispatch=None, host=cls_, device=device)

    def graph(self, devices: list[int] | None = None, timer: str = "events") -> ExecutionGraph:
        return ExecutionGraph(workload=self.w, nodes=self.nodes, persistent_bytes=self.persist,
                              devices=devices or [0], timer=timer)  # type: ignore[arg-type]


def gemm(g: _G, m: int, k: int, n: int, dtype: str, tf32: bool | None, *, free: list[str] | None = None,
         stream: str = "s0", device: int = 0, deps: list[str] | None = None, op: str | None = None,
         host: str = "matmul") -> str:
    """`host`: matmul (2-D @ 2-D) or matmul_nd (a 3-D activation @ 2-D weight, folded by PyTorch)."""
    es = esize(dtype)
    return g.add("kernel", op or f"gemm_{mm_class(dtype, tf32)}", flops=2.0 * m * k * n,
                 nbytes=float((m * k + k * n + m * n) * es), alloc=m * n * es, dispatch="matmul", free=free,
                 stream=stream, device=device, deps=deps, host=host)


def ew(g: _G, op: str, elements: float, dtype: str, *, reads: int = 1, free: list[str] | None = None,
       dispatch: str = "add", stream: str = "s0", device: int = 0, deps: list[str] | None = None,
       out_dtype: str | None = None, host: str | None = None) -> str:
    """`host` defaults to the dispatch class (add -> ew)."""
    es_in, es_out = esize(dtype), esize(out_dtype or dtype)
    return g.add("kernel", op, nbytes=float(elements * (reads * es_in + es_out)), flops=float(elements),
                 alloc=elements * es_out, dispatch=dispatch, free=free, stream=stream, device=device, deps=deps,
                 host=host or {"add": "ew"}.get(dispatch, dispatch))


# ----------------------------------------------------------------------------- builders
def b_gemm(w: dict[str, Any]) -> ExecutionGraph:
    g = _G(w)
    dt, es = w.get("dtype", "float32"), esize(w.get("dtype", "float32"))
    g.persistent(0, w["m"] * w["k"] * es)
    g.persistent(0, w["k"] * w["n"] * es)
    gemm(g, w["m"], w["k"], w["n"], dt, w.get("tf32"))
    return g.graph()


def b_linear_cast(w: dict[str, Any]) -> ExecutionGraph:
    g = _G(w)
    m, k, n, dt = w["m"], w["k"], w["n"], w.get("dtype", "float32")
    g.persistent(0, m * k * 4)
    g.persistent(0, k * n * 4)
    if dt in ("float32", "tf32"):
        g.add("host", "noop", dispatch="noop_to", host="noop_to")  # x.to(float32) returns x: host cost only
        g.add("host", "noop", dispatch="noop_to", host="noop_to")
        o = gemm(g, m, k, n, "float32", w.get("tf32") or dt == "tf32")
        g.add("host", "noop", dispatch="noop_to", host="noop_to", free=[o])  # .float() on float32 returns itself
        return g.graph()
    cx = ew(g, "cast", m * k, "float32", out_dtype=dt, dispatch="cast")
    cw = ew(g, "cast", k * n, "float32", out_dtype=dt, dispatch="cast")
    o = gemm(g, m, k, n, dt, None, free=[cx, cw])
    ew(g, "cast", m * n, dt, out_dtype="float32", dispatch="cast", free=[o])
    return g.graph()


def b_elementwise(w: dict[str, Any]) -> ExecutionGraph:
    g = _G(w)
    n, dt = w["n"], w.get("dtype", "float32")
    g.persistent(0, n * esize(dt))
    prev = None
    for _ in range(w["layers"]):
        prev = ew(g, "ew", n, dt, free=[prev] if prev else None)
    return g.graph()


def _mlp_layer(g: _G, T: int, d: int, r: int, dt: str, tf32: bool | None, x: str | None, *,
               w_ids: list[str] | None = None, stream: str = "s0", device: int = 0,
               deps: list[str] | None = None) -> str:
    h = gemm(g, T, d, r * d, dt, tf32, stream=stream, device=device, deps=deps)
    a = ew(g, "gelu", T * r * d, dt, dispatch="gelu", free=[h], stream=stream, device=device)
    return gemm(g, T, r * d, d, dt, tf32, free=[a] + ([x] if x else []) + (w_ids or []), stream=stream,
                device=device)


def b_mlp(w: dict[str, Any]) -> ExecutionGraph:
    g = _G(w)
    T, d, r, L, dt = w["tokens"], w["d"], w.get("ratio", 4), w.get("layers", 1), w.get("dtype", "float32")
    es = esize(dt)
    g.persistent(0, T * d * es)
    for _ in range(L):
        g.persistent(0, d * r * d * es)
        g.persistent(0, r * d * d * es)
    x = None
    for _ in range(L):
        x = _mlp_layer(g, T, d, r, dt, w.get("tf32"), x)
    return g.graph()


def b_transformer_block(w: dict[str, Any]) -> ExecutionGraph:
    g = _G(w)
    B, S, d, H, dt = w["batch"], w["seq"], w["d"], w["heads"], w.get("dtype", "float32")
    r = w.get("ratio", 4)
    dh = d // H
    es = esize(dt)
    tf = w.get("tf32")
    BS, BHSS = B * S, B * H * S * S
    g.persistent(0, BS * d * es)
    for nb in (d * 3 * d, d * d, d * r * d, r * d * d):
        g.persistent(0, nb * es)
    ln1 = ew(g, "layernorm", BS * d, dt, dispatch="layernorm")
    qkv = gemm(g, BS, d, 3 * d, dt, tf, free=[ln1], host="matmul_nd")
    g.hop("view")  # qkv.view(B, S, 3, H, dh)
    g.hop("permute")  # .permute(2, 0, 3, 1, 4)
    g.hop("select")  # qkv[0]
    q = ew(g, "copy", BS * d, dt, dispatch="copy_view")  # .contiguous()
    g.hop("select")
    k = ew(g, "copy", BS * d, dt, dispatch="copy_view")
    g.hop("select")
    v = ew(g, "copy", BS * d, dt, dispatch="copy_view", free=[qkv])
    if w.get("attn", "sdpa") == "math":
        mc = mm_class(dt, tf)
        g.hop("transpose")  # k.transpose(-2, -1)
        s = g.add("kernel", f"bmm_{mc}_qk", flops=2.0 * BHSS * dh, nbytes=float((2 * BS * d + BHSS) * es),
                  alloc=BHSS * es, dispatch="matmul", host="bmm")
        s2 = ew(g, "ew", BHSS, dt, free=[s], host="mul_scalar")
        p = ew(g, "softmax", BHSS, dt, dispatch="softmax", free=[s2])
        o = g.add("kernel", f"bmm_{mc}_av", flops=2.0 * BHSS * dh, nbytes=float((BHSS + 2 * BS * d) * es),
                  alloc=BS * d * es, dispatch="matmul", free=[p, q, k, v], host="bmm")
    else:
        sd = "float32" if dt in ("float32", "tf32") else dt
        o = g.add("kernel", f"sdpa_{sd}", flops=4.0 * BHSS * dh, nbytes=float(4 * BS * d * es),
                  alloc=BS * d * es + B * H * S * 4, dispatch="sdpa", free=[q, k, v])
    g.hop("transpose")  # o.transpose(1, 2)
    oc = ew(g, "copy", BS * d, dt, dispatch="copy_view", free=[o])  # .reshape(B, S, d) copies
    y = gemm(g, BS, d, d, dt, tf, free=[oc], host="matmul_nd")
    x = ew(g, "ew", BS * d, dt, reads=2, free=[y], host="ew_nd")
    ln2 = ew(g, "layernorm", BS * d, dt, dispatch="layernorm")
    m = gemm(g, BS, d, r * d, dt, tf, free=[ln2], host="matmul_nd")
    a = ew(g, "gelu", BS * r * d, dt, dispatch="gelu", free=[m])
    m2 = gemm(g, BS, r * d, d, dt, tf, free=[a], host="matmul_nd")
    ew(g, "ew", BS * d, dt, reads=2, free=[x, m2], host="ew_nd")
    return g.graph()


def b_offload_mlp(w: dict[str, Any], blocking: dict[str, bool] | None = None) -> ExecutionGraph:
    g = _G(w)
    T, d, r, L, dt = w["tokens"], w["d"], w.get("ratio", 4), w["layers"], w.get("dtype", "float32")
    mode, pinned = w.get("mode", "serial"), bool(w.get("pinned", True))
    es = esize(dt)
    tf = w.get("tf32")
    g.persistent(0, T * d * es)
    if mode == "resident":
        for _ in range(L):
            g.persistent(0, 2 * d * r * d * es)
        x = None
        for _ in range(L):
            x = _mlp_layer(g, T, d, r, dt, tf, x)
        return g.graph()
    kind = "h2d_pinned" if pinned else "h2d_pageable"
    blocks = (blocking or {}).get(kind, not pinned)
    wb = d * r * d * es

    def copy(stream: str) -> str:
        return g.add("h2d", kind, nbytes=float(wb), alloc=wb, dispatch="h2d" if pinned else "h2d_pageable",
                     stream=stream, host_blocking=blocks, host="h2d" if pinned else None)

    def fetch() -> list[str]:  # with torch.cuda.stream(side): two copies; Event(); ev.record(side)
        g.hop("stream_ctx")
        out = [copy("s1"), copy("s1")]
        g.hop("event_record")
        return out

    x = None
    if mode == "serial":
        for _ in range(L):
            c1, c2 = copy("s0"), copy("s0")
            x = _mlp_layer(g, T, d, r, dt, tf, x, w_ids=[c1, c2])
        return g.graph()
    # prefetch: layer l+1's copies are issued on a side stream before layer l's compute
    fetched = fetch()
    for i in range(L):
        cur = fetched
        g.hop("wait_event")  # cur.wait_event(ev)
        g.hop("record_stream")  # g1.record_stream(cur)
        g.hop("record_stream")
        if i + 1 < L:
            fetched = fetch()
        x = _mlp_layer(g, T, d, r, dt, tf, x, w_ids=cur, deps=[cur[-1]])
    return g.graph()


def b_dual_gpu_mlp(w: dict[str, Any], blocking: dict[str, bool] | None = None) -> ExecutionGraph:
    g = _G(w)
    T, d, r, L, dt = w["tokens"], w["d"], w.get("ratio", 4), w["layers"], w.get("dtype", "float32")
    split, M = w["split"], w.get("microbatches", 1)
    es = esize(dt)
    tf = w.get("tf32")
    for _ in range(M):
        g.persistent(0, T * d * es)
    for i in range(L):
        g.persistent(0 if i < split else 1, 2 * d * r * d * es)
    blocks = (blocking or {}).get("d2d_out", False)
    for _ in range(M):
        x = None
        for _ in range(split):
            x = _mlp_layer(g, T, d, r, dt, tf, x, stream="d0", device=0)
        if split < L:
            last1 = next((n.id for n in reversed(g.nodes) if n.stream == "d1"), None)
            t = g.add("d2d", "d2d", nbytes=float(T * d * es), alloc=0.0, dispatch="d2d", stream="d0",
                      device=0, dst=1, deps=[last1] if last1 else [], host_blocking=blocks,
                      free=[x] if x else [])
            g.nodes[-1].meta["dst_alloc"] = rnd(T * d * es)
            x = None
            for j in range(split, L):
                x = _mlp_layer(g, T, d, r, dt, tf, x, stream="d1", device=1, deps=[t] if j == split else None)
    return g.graph(devices=[0, 1], timer="wall")


BUILDERS: dict[str, Callable[..., ExecutionGraph]] = {
    "gemm": b_gemm, "linear_cast": b_linear_cast, "elementwise": b_elementwise, "mlp": b_mlp,
    "transformer_block": b_transformer_block, "offload_mlp": b_offload_mlp, "dual_gpu_mlp": b_dual_gpu_mlp,
}


def build(w: dict[str, Any], blocking: dict[str, bool] | None = None) -> ExecutionGraph:
    kind = w["kind"]
    if kind not in BUILDERS:
        raise KeyError(f"no graph builder for workload kind {kind!r}")
    if kind in ("offload_mlp", "dual_gpu_mlp"):
        return BUILDERS[kind](w, blocking)
    return BUILDERS[kind](w)


def family(w: dict[str, Any]) -> str:
    """Workload family for train/test splits (kind + structural mode, not shape or dtype)."""
    k = w["kind"]
    if k == "offload_mlp":
        return f"offload_mlp:{w.get('mode')}:{'pinned' if w.get('pinned', True) else 'pageable'}"
    if k == "transformer_block":
        return f"transformer_block:{w.get('attn', 'sdpa')}"
    return k
