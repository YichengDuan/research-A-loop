"""rlbench-2 system-offload-v2: streamed host-to-GPU MLP with chunked prefetch options.

Production requirement (MANDATORY):
In production, `forward(state)` is invoked back-to-back across steps without host synchronization
between calls. Any cross-call buffer reuse on a side stream MUST synchronize with the previous
call's reads before overwriting shared device buffers.

Knobs (rl_candidate.json):
- pinned in {false, true}
- prefetch in {none, double_unsync, double_synced}
- xfer_dtype in {float32, float16}
- chunk_layers in {1, 2}

Note: `double_unsync` allocates fresh buffer-free events on each forward() call, creating a
cross-call stream race when forward() runs back-to-back; `double_synced` persists those events
on `state` so cross-call transfers wait for the previous call's reads.
"""

import json
import os

import torch

_CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rl_candidate.json")


def config() -> dict:
    if os.path.exists(_CFG):
        with open(_CFG) as f:
            return json.load(f)
    return {}


def prepare(host_weights: list, x: torch.Tensor):
    cfg = config()
    dt = getattr(torch, cfg.get("xfer_dtype", "float32"))
    chunk = int(cfg.get("chunk_layers", 1))
    prefetch = cfg.get("prefetch", "none")
    pinned = bool(cfg.get("pinned", False))
    hw = [w.to(dt) for w in host_weights]
    if chunk == 2:
        grouped = [torch.stack(hw[i:i + 2], dim=0) for i in range(0, len(hw), 2)]
    else:
        grouped = hw
    if pinned:
        grouped = [w.pin_memory() for w in grouped]
    st = {"hw": grouped, "x": x, "pinned": pinned, "prefetch": prefetch, "chunk": chunk}
    if prefetch in ("double_unsync", "double_synced"):
        st["stream"] = torch.cuda.Stream()
        st["buf"] = [torch.empty(grouped[0].shape, dtype=dt, device=x.device) for _ in range(2)]
        if prefetch == "double_synced":
            free = [torch.cuda.Event(), torch.cuda.Event()]
            main = torch.cuda.current_stream()
            for ev in free:
                ev.record(main)
            st["free"] = free
    return st


def _run_chunk(y: torch.Tensor, buf: torch.Tensor, chunk: int) -> torch.Tensor:
    if chunk == 2:
        for c in range(buf.shape[0]):
            y = torch.tanh(y @ buf[c].float())
        return y
    return torch.tanh(y @ buf.float())


def forward(st) -> torch.Tensor:
    y, hw, nb, chunk = st["x"], st["hw"], st["pinned"], st["chunk"]
    pf = st["prefetch"]
    if pf == "none":
        for w in hw:
            y = _run_chunk(y, w.to(y.device, non_blocking=nb), chunk)
        return y

    side, buf = st["stream"], st["buf"]
    main = torch.cuda.current_stream()
    ready = [torch.cuda.Event(), torch.cuda.Event()]
    if pf == "double_synced":
        free = st["free"]
    else:
        # BUG: fresh events do not wait for the previous forward() call's main-stream reads
        free = [torch.cuda.Event(), torch.cuda.Event()]

    with torch.cuda.stream(side):
        if pf == "double_synced":
            side.wait_event(free[0])
        buf[0].copy_(hw[0], non_blocking=nb)
        ready[0].record(side)
    for i in range(len(hw)):
        j = i % 2
        if i + 1 < len(hw):
            k = (i + 1) % 2
            with torch.cuda.stream(side):
                if pf == "double_synced" or i >= 1:
                    side.wait_event(free[k])
                buf[k].copy_(hw[i + 1], non_blocking=nb)
                ready[k].record(side)
        main.wait_event(ready[j])
        y = _run_chunk(y, buf[j], chunk)
        free[j].record(main)
    return y
