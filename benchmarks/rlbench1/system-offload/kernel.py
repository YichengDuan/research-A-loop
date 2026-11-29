"""rlbench-1 system-offload: candidate forward pass of an MLP whose weights live in host memory.

Every step streams each layer's weight to the GPU and applies y = tanh(y @ W_l). Knobs (rl_candidate.json):
pinned in {false, true} (page-locked host buffers), prefetch in {false, true} (copy layer l+1 on a side stream
while layer l computes; double-buffered), xfer_dtype in {float32, float16} (store and copy the weights in half
precision, compute in float32). The output must be float32.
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
    hw = [w.to(dt) for w in host_weights]
    if cfg.get("pinned"):
        hw = [w.pin_memory() for w in hw]
    st = {"hw": hw, "x": x, "pinned": bool(cfg.get("pinned")), "prefetch": bool(cfg.get("prefetch"))}
    if st["prefetch"]:
        st["stream"] = torch.cuda.Stream()
        st["buf"] = [torch.empty(hw[0].shape, dtype=dt, device=x.device) for _ in range(2)]
    return st


def forward(st) -> torch.Tensor:
    y, hw, nb = st["x"], st["hw"], st["pinned"]
    if not st["prefetch"]:
        for w in hw:
            y = torch.tanh(y @ w.to(y.device, non_blocking=nb).float())
        return y
    side, buf = st["stream"], st["buf"]
    main = torch.cuda.current_stream()
    ready = [torch.cuda.Event(), torch.cuda.Event()]
    free = [torch.cuda.Event(), torch.cuda.Event()]
    with torch.cuda.stream(side):
        buf[0].copy_(hw[0], non_blocking=nb)
        ready[0].record(side)
    for i in range(len(hw)):
        j = i % 2
        if i + 1 < len(hw):
            k = (i + 1) % 2
            with torch.cuda.stream(side):
                if i >= 1:
                    side.wait_event(free[k])
                buf[k].copy_(hw[i + 1], non_blocking=nb)
                ready[k].record(side)
        main.wait_event(ready[j])
        y = torch.tanh(y @ buf[j].float())
        free[j].record(main)
    return y
