"""Resource-constrained execution simulation of an ExecutionGraph (M3.1/M3.2).

The host thread issues nodes in program order. Each launch costs the host its measured dispatch
time. A node starts when all of these hold:

  - it has been issued by the host;
  - the previous node on its CUDA stream has finished (streams run in issue order);
  - its explicit dependencies (cross-stream events) have finished;
  - every resource it occupies is free.

Resources (capacity 1 each, allocated in issue order, no backfilling):

  kernel on device d          gpu{d}.sm
  host->device copy on d      gpu{d}.h2d   (copy engine + downstream link)
  device->host copy on d      gpu{d}.d2h
  device a -> device b        gpu{a}.d2h + gpu{b}.h2d  (staged through the host without P2P)
  host work                   host.cpu

A host-blocking node (pageable copy, synchronization) holds the host thread until it finishes.
Overlap therefore happens only where dependencies, streams and resources allow it: concurrent
kernels on one GPU are not assumed to overlap (documented assumption), copies on a separate
stream overlap kernels, and a pageable copy serializes the host.

Host model (hwm-3.1, `host_model=True` and a profile with `host_s`): each node costs the host its
class's isolated cost plus kappa * ln(D), D = distinct host classes in the graph
(`DeviceProfile.host_cost`), non-kernel host ops included; the host
starts at the profile's `entry` cost, and an event-timed region ends no earlier than the host's
last issue plus the cost of recording the end event. Without `host_s` the 3.0 dispatch model applies.
`variants` substitutes measured curves (e.g. cold-source pageable copies for `h2d_pageable`).

Baselines for the evaluation:
  sum        every node and dispatch back to back (no overlap)
  dag        longest path through stream order and dependencies, no resources, no host
  roofline   sum of single-op roofline times at the measured peak rates (static Roofline/Amdahl)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from researchloop.hwmodel.profile import DeviceProfile
from researchloop.hwmodel.schema import ExecutionGraph, Node

SYNC_OVERHEAD_S = 15e-6  # wall timer: cost of synchronizing a device around the timed region


@dataclass
class NodeTiming:
    id: str
    start: float
    finish: float
    issue: float
    dur: float
    bound: str
    resources: tuple[str, ...]


@dataclass
class SimResult:
    makespan: float
    timings: list[NodeTiming]
    busy: dict[str, float]  # resource -> busy seconds
    host_issue_s: float  # time the host spent dispatching
    host_blocked_s: float
    host_end_s: float  # when the host returns from issuing the workload (compare: measured host issue time)
    bound_time: dict[str, float]  # compute / memory / transfer seconds of node work
    baselines: dict[str, float] = field(default_factory=dict)

    def shares(self) -> dict[str, float]:
        T = self.makespan or 1e-12
        out = {k: v / T for k, v in self.busy.items()}
        out["host.issue"] = self.host_issue_s / T
        return out

    def bottleneck(self) -> str:
        """compute | memory | pcie | launch, from where the critical time went."""
        T = self.makespan or 1e-12
        xfer = max([v for k, v in self.busy.items() if k.endswith((".h2d", ".d2h"))] or [0.0])
        sm = max([v for k, v in self.busy.items() if k.endswith(".sm")] or [0.0])
        idle_gpu = max(0.0, T - max(sm, xfer))
        if self.host_issue_s >= 0.8 * T and self.host_issue_s > sm and self.host_issue_s > xfer:
            return "launch"  # the GPU mostly waits for the host to issue work
        cand = {"pcie": xfer, "launch": idle_gpu if self.host_issue_s > 0.3 * T else 0.0,
                "compute": self.bound_time.get("compute", 0.0), "memory": self.bound_time.get("memory", 0.0)}
        # sm busy time split by what bounded each kernel; scale so compute+memory == sm busy
        cm = cand["compute"] + cand["memory"]
        if cm > 0:
            cand["compute"] *= sm / cm
            cand["memory"] *= sm / cm
        return max(cand, key=lambda k: cand[k])

    def features(self) -> dict[str, float]:
        T = self.makespan or 1e-12
        sm = sum(v for k, v in self.busy.items() if k.endswith(".sm"))
        xfer = sum(v for k, v in self.busy.items() if k.endswith((".h2d", ".d2h")))
        return {"share_issue": min(1.0, self.host_issue_s / T), "share_xfer": min(1.0, xfer / T),
                "share_mem": min(1.0, self.bound_time.get("memory", 0.0) / T),
                "share_compute": min(1.0, self.bound_time.get("compute", 0.0) / T),
                "share_sm": min(2.0, sm / T)}


def resources_of(n: Node) -> tuple[str, ...]:
    if n.kind == "kernel":
        return (f"gpu{n.device}.sm",)
    if n.kind == "h2d":
        return (f"gpu{n.device}.h2d",)
    if n.kind == "d2h":
        return (f"gpu{n.device}.d2h",)
    if n.kind == "d2d":
        return (f"gpu{n.device}.d2h", f"gpu{n.dst_device}.h2d")
    if n.kind == "host":
        return ("host.cpu",) if n.op != "noop" else ()
    return ()


COLD_PAGEABLE = {"h2d_pageable": "h2d_pageable_cold", "d2h_pageable": "d2h_pageable_cold"}


def node_cost(n: Node, prof: DeviceProfile | dict[int, DeviceProfile], scale: dict[str, float] | None = None,
              static: bool = False, variants: dict[str, str] | None = None) -> tuple[float, str]:
    p = prof[n.device] if isinstance(prof, dict) else prof
    if variants and n.op in variants and variants[n.op] in p.curves:
        n = n.model_copy(update={"op": variants[n.op]})
    if n.kind in ("sync",) or (n.kind == "host" and n.op == "noop"):
        return 0.0, "none"
    if n.kind == "host":
        return float(n.meta.get("seconds", 0.0)), "host"
    if n.kind == "d2d" and isinstance(prof, dict):
        # a link is a property of the pair: the source's outbound curve, else the destination's inbound one
        src, dst = prof[n.device], prof.get(n.dst_device if n.dst_device is not None else n.device)
        c = src.curves.get("d2d_out") or (dst.curves.get("d2d_in") if dst else None)
        if c is None:  # no measured link for this pair (e.g. the no-topology ablation): the device's H2D curve
            c = src.curves.get("h2d_pinned")
        if c is None:
            raise KeyError(f"no measured device-to-device curve between devices {n.device} and {n.dst_device}")
        return (n.bytes / c.peak_rate() if static else c.time(n.bytes)), "transfer"
    return p.kernel_time(n.op, n.flops, n.bytes, scale, static=static)


def _host_fn(g: ExecutionGraph, prof: DeviceProfile | dict[int, DeviceProfile], launch: bool, host_model: bool):
    """Host cost of one node under the selected model."""
    def pr(n: Node) -> DeviceProfile:
        return prof[n.device] if isinstance(prof, dict) else prof
    distinct = len({c for n in g.nodes if (c := pr(n).host_class(n.host, n.dispatch)) is not None})

    def cost(n: Node) -> float:
        if not launch:
            return 0.0
        p = pr(n)
        if host_model and p.host_s:
            return p.host_cost(n.host, n.dispatch, distinct)
        return p.dispatch(n.dispatch)
    return cost


def simulate(g: ExecutionGraph, prof: DeviceProfile | dict[int, DeviceProfile],
             scale: dict[str, float] | None = None, *, overlap: bool = True, launch: bool = True,
             host_model: bool = True, variants: dict[str, str] | None = None) -> SimResult:
    """`overlap=False` / `launch=False` are the ablations (no cross-stream/resource overlap; no host cost).
    `host_model=False` is the 3.0 dispatch model (the ablation of 3.1's host-cost model)."""
    hcost = _host_fn(g, prof, launch, host_model)
    p0 = prof[g.devices[0]] if isinstance(prof, dict) else prof
    hm = bool(launch and host_model and p0.host_s)
    host_t = p0.host_s.get("entry", 0.0) if hm else 0.0
    stream_last: dict[str, float] = {}
    res_free: dict[str, float] = {}
    fin: dict[str, float] = {}
    busy: dict[str, float] = {}
    bound: dict[str, float] = {}
    timings: list[NodeTiming] = []
    issue_total = blocked = 0.0
    serial_t = 0.0
    for n in g.nodes:
        disp = hcost(n)
        issue = host_t + disp
        issue_total += disp
        dur, b = node_cost(n, prof, scale, variants=variants)
        res = resources_of(n)
        ready = max([issue, stream_last.get(n.stream, 0.0), *[fin.get(d, 0.0) for d in n.deps],
                     *[res_free.get(r, 0.0) for r in res]])
        if not overlap:
            ready = max(ready, serial_t)
        start, finish = ready, ready + dur
        serial_t = max(serial_t, finish)
        fin[n.id] = finish
        stream_last[n.stream] = finish
        for r in res:
            res_free[r] = finish
            busy[r] = busy.get(r, 0.0) + dur
        bound[b] = bound.get(b, 0.0) + dur
        if n.host_blocking:
            blocked += max(0.0, finish - issue)
            host_t = finish
        else:
            host_t = issue
        timings.append(NodeTiming(n.id, start, finish, issue, dur, b, res))
    if g.timer == "events":
        first = g.nodes[0].stream if g.nodes else "s0"
        end = max(stream_last.get(first, 0.0), host_t, max(fin.values(), default=0.0))
        if hm:  # the end event is recorded after the host returns
            end = max(end, host_t + p0.host_s.get("timer_end", 0.0))
    else:
        end = max(max(fin.values(), default=0.0), host_t) + SYNC_OVERHEAD_S * len(g.devices)
    sr = SimResult(makespan=end, timings=timings, busy=busy, host_issue_s=issue_total, host_blocked_s=blocked,
                   host_end_s=host_t, bound_time=bound)
    sr.baselines = baselines(g, prof, host_model=host_model, variants=variants)
    return sr


def baselines(g: ExecutionGraph, prof: DeviceProfile | dict[int, DeviceProfile], *,
              host_model: bool = True, variants: dict[str, str] | None = None) -> dict[str, float]:
    """The comparators use the same measured inputs as the schedule (host costs, curve variants); only
    the static roofline uses peak rates and no host cost."""
    hcost = _host_fn(g, prof, True, host_model)
    total = 0.0
    roof = 0.0
    fin: dict[str, float] = {}
    stream_last: dict[str, float] = {}
    for n in g.nodes:
        dur, _ = node_cost(n, prof, variants=variants)
        sdur, _ = node_cost(n, prof, static=True, variants=variants)
        total += dur + hcost(n)
        roof += sdur
        st = max([stream_last.get(n.stream, 0.0), *[fin.get(d, 0.0) for d in n.deps]])
        fin[n.id] = st + dur
        stream_last[n.stream] = fin[n.id]
    return {"sum": total, "dag": max(fin.values(), default=0.0), "roofline": roof}


def summarize(sr: SimResult) -> dict[str, Any]:
    return {"makespan_s": sr.makespan, "bottleneck": sr.bottleneck(), "shares": sr.shares(),
            "host_issue_s": sr.host_issue_s, "host_end_s": sr.host_end_s, "host_blocked_s": sr.host_blocked_s, "bound_time": sr.bound_time,
            "baselines": sr.baselines}
