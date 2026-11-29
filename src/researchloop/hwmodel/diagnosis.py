"""Active hardware diagnosis (M3.4): profiling as a research action chosen by value of information.

Competing explanations of where a workload's time goes:

    pcie     transfers (offload, host staging) dominate
    launch   the GPU waits for the host to issue work
    memory   kernels are bandwidth-bound
    compute  kernels are compute-bound (including fp32 without tensor cores)

The prior comes from the model's own simulation (time shares). Each diagnostic action has a cost
(seconds, measured on this machine where possible), an availability check and an observation
model P(outcome | true cause). The policy picks the action with the largest expected entropy
reduction per second, updates the posterior with the observed outcome, and stops when the
posterior is confident, the budget is spent or nothing is worth its cost. Timings taken under a
profiler are flagged `profiled_timing` and never mixed with benchmark timings.

Actions on this workstation:
  timeline   Nsight Systems CUDA trace of a short run (kernel/memcpy/gap shares; the kernel time
             is split into compute/memory by comparing each kernel's achieved FLOP/s and B/s with
             the device's measured peaks: a roofline from measured kernel durations)
  counters   Nsight Compute metrics; needs admin when RmProfilingAdminOnly=1 (the case here), so it
             degrades to the timeline roofline. ResearchLoop never changes system permissions.
"""

from __future__ import annotations

import csv
import io
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from researchloop.hwmodel.schema import ProfileObservation

if TYPE_CHECKING:  # pragma: no cover
    from researchloop.hwmodel.model import HardwareModel

CAUSES = ["pcie", "launch", "memory", "compute"]

# P(outcome | cause). Rows: true cause; columns: outcome. Design assumptions (documented, then
# checked against measured diagnosis cases in the Phase 3 evaluation).
OBS_MODEL: dict[str, dict[str, dict[str, float]]] = {
    "timeline": {
        "pcie": {"pcie": 0.92, "launch": 0.03, "memory": 0.03, "compute": 0.02},
        "launch": {"pcie": 0.03, "launch": 0.85, "memory": 0.08, "compute": 0.04},
        "memory": {"pcie": 0.02, "launch": 0.05, "memory": 0.80, "compute": 0.13},
        "compute": {"pcie": 0.02, "launch": 0.03, "memory": 0.12, "compute": 0.83},
    },
    "counters": {
        "pcie": {"pcie": 0.90, "launch": 0.04, "memory": 0.03, "compute": 0.03},
        "launch": {"pcie": 0.03, "launch": 0.85, "memory": 0.06, "compute": 0.06},
        "memory": {"pcie": 0.01, "launch": 0.02, "memory": 0.95, "compute": 0.02},
        "compute": {"pcie": 0.01, "launch": 0.02, "memory": 0.02, "compute": 0.95},
    },
}
DEFAULT_COST_S = {"timeline": 12.0, "counters": 30.0}


def entropy(p: dict[str, float]) -> float:
    return -sum(v * math.log2(v) for v in p.values() if v > 0)


def posterior(prior: dict[str, float], action: str, outcome: str) -> dict[str, float]:
    m = OBS_MODEL[action]
    un = {h: prior[h] * m[h][outcome] for h in prior}
    z = sum(un.values()) or 1.0
    return {h: v / z for h, v in un.items()}


def expected_info_gain(prior: dict[str, float], action: str) -> float:
    m = OBS_MODEL[action]
    h0 = entropy(prior)
    eg = 0.0
    for o in CAUSES:
        po = sum(prior[h] * m[h][o] for h in prior)
        if po > 0:
            eg += po * (h0 - entropy(posterior(prior, action, o)))
    return eg


def prior_from_sim(sim: Any, temperature: float = 2.0) -> dict[str, float]:
    """Model prior over causes from simulated time shares."""
    T = sim.makespan or 1e-12
    xfer = max([v for k, v in sim.busy.items() if k.endswith((".h2d", ".d2h"))] or [0.0]) / T
    sm = max([v for k, v in sim.busy.items() if k.endswith(".sm")] or [0.0]) / T
    issue = sim.host_issue_s / T
    cm = sim.bound_time.get("compute", 0.0) + sim.bound_time.get("memory", 0.0) or 1.0
    s = {"pcie": xfer, "launch": max(0.0, min(1.0, issue) - sm) if issue > 0.5 else 0.0,
         "compute": sm * sim.bound_time.get("compute", 0.0) / cm, "memory": sm * sim.bound_time.get("memory", 0.0) / cm}
    un = {h: (v + 0.05) ** temperature for h, v in s.items()}
    z = sum(un.values())
    return {h: v / z for h, v in un.items()}


def availability(tools: dict[str, Any] | None) -> dict[str, tuple[bool, str | None]]:
    t = tools or {}
    nsys_ok = bool(t.get("nsys", shutil.which("nsys")))
    admin_only = t.get("counters_admin_only")
    is_root = t.get("is_root", os.geteuid() == 0)
    ncu_ok = bool(t.get("ncu", shutil.which("ncu"))) and (not admin_only or is_root)
    return {"timeline": (nsys_ok, None if nsys_ok else "nsys not found"),
            "counters": (ncu_ok, None if ncu_ok else ("GPU counters need admin (RmProfilingAdminOnly=1); "
                                                      "degraded to the timeline roofline"
                                                      if admin_only else "ncu not found"))}


def choose(prior: dict[str, float], done: list[str], avail: dict[str, tuple[bool, str | None]],
           costs: dict[str, float], budget_s: float, *, stop_at: float = 0.9, min_gain_per_s: float = 0.005,
           strategy: str = "active") -> tuple[str | None, list[dict[str, Any]]]:
    """Next action (or None) and the scored candidates. strategy: active | fixed_full | timeline | none."""
    cands = []
    spent = sum(costs.get(a, DEFAULT_COST_S[a]) for a in done)
    for a in OBS_MODEL:
        ok, why = avail.get(a, (False, "unknown"))
        c = costs.get(a, DEFAULT_COST_S[a])
        g = expected_info_gain(prior, a) if a not in done else 0.0
        cands.append({"action": a, "available": ok, "unavailable_reason": why, "cost_s": c, "info_gain_bits": g,
                      "score": g / c if c > 0 else g, "done": a in done,
                      "within_budget": spent + c <= budget_s})
    if strategy == "none":
        return None, cands
    if strategy == "fixed_full":
        for c in cands:
            if not c["done"] and c["available"]:
                return c["action"], cands
        return None, cands
    if strategy == "timeline":
        return ("timeline" if "timeline" not in done and avail.get("timeline", (False,))[0] else None), cands
    if max(prior.values()) >= stop_at:
        return None, cands
    ok = [c for c in cands if c["available"] and not c["done"] and c["within_budget"]
          and c["score"] >= min_gain_per_s]
    if not ok:
        return None, cands
    return max(ok, key=lambda c: c["score"])["action"], cands


def plan(model: "HardwareModel", workload: dict[str, Any], uuids: list[str], *, budget_s: float = 60.0,
         tools: dict[str, Any] | None = None, costs: dict[str, float] | None = None,
         strategy: str = "active", observe: Any = None) -> dict[str, Any]:
    """Run the diagnosis loop. `observe(action) -> ProfileObservation` performs an action (real or
    replayed); without it the plan stops after the first choice (dry run)."""
    g, sim = model.schedule(workload, uuids)
    prior = prior_from_sim(sim)
    p = dict(prior)
    avail = availability(tools)
    costs = costs or {}
    done: list[str] = []
    steps: list[dict[str, Any]] = []
    spent = 0.0
    while True:
        a, cands = choose(p, done, avail, costs, budget_s, strategy=strategy)
        if a is None:
            break
        if observe is None:
            steps.append({"chosen": a, "candidates": cands, "dry_run": True})
            break
        ob: ProfileObservation = observe(a)
        done.append(a)
        spent += ob.cost_s if ob.cost_s is not None else costs.get(a, DEFAULT_COST_S[a])
        if ob.available and ob.outcome in CAUSES:
            p = posterior(p, a, ob.outcome)
        steps.append({"chosen": a, "candidates": cands, "observation": ob.model_dump(), "posterior": dict(p)})
    best = max(p, key=lambda h: p[h])
    return {"strategy": strategy, "prior": prior, "posterior": p, "diagnosis": best, "confidence": p[best],
            "model_bottleneck": sim.bottleneck(), "steps": steps, "cost_s": spent,
            "actions": done, "availability": {k: {"available": v[0], "reason": v[1]} for k, v in avail.items()}}


# ----------------------------------------------------------------------------- Nsight Systems timeline
def _importer(nsys: str) -> str | None:
    real = Path(os.path.realpath(shutil.which(nsys) or nsys))
    for c in (real.parent.parent / "host-linux-x64" / "QdstrmImporter",
              Path("/usr/lib/nsight-systems/host-linux-x64/QdstrmImporter"),
              Path("/opt/nvidia/nsight-systems/host-linux-x64/QdstrmImporter")):
        if c.exists():
            return str(c)
    return None


def nsys_argv(out_prefix: str, cmd: list[str], nsys: str = "nsys") -> list[str]:
    return [nsys, "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none", "-f", "true", "-o", out_prefix,
            *cmd]


def finish_report(out_prefix: str, nsys: str = "nsys") -> tuple[str | None, str | None]:
    """Make sure a .nsys-rep exists (some distro packages cannot find their importer: run it
    ourselves), then export the GPU trace as CSV. Returns (csv text, error)."""
    rep = Path(out_prefix + ".nsys-rep")
    if not rep.exists():
        q = Path(out_prefix + ".qdstrm")
        imp = _importer(nsys)
        if q.exists() and imp:
            subprocess.run([imp, "-i", str(q)], capture_output=True, timeout=600)
        if not rep.exists():
            return None, "no .nsys-rep produced (importer missing?)"
    r = subprocess.run([nsys, "stats", "--report", "gputrace", "--format", "csv", "-q", str(rep)],
                       capture_output=True, text=True, timeout=600)
    if r.returncode != 0 or not r.stdout.strip():
        return None, (r.stderr or r.stdout)[-400:]
    return r.stdout, None


def parse_gputrace(text: str) -> list[dict[str, Any]]:
    start = text.find("Start (ns)")
    rows = []
    for r in csv.DictReader(io.StringIO(text[start:] if start >= 0 else text)):
        try:
            name = r.get("Name", "")
            is_copy = name.startswith("[CUDA memcpy")
            is_set = name.startswith("[CUDA memset")
            rows.append({"start": float(r["Start (ns)"]) * 1e-9, "dur": float(r["Duration (ns)"]) * 1e-9,
                         "name": name, "kind": "memcpy" if is_copy else ("memset" if is_set else "kernel"),
                         "dir": ("h2d" if "HtoD" in name else "d2h" if "DtoH" in name else
                                 "d2d" if ("DtoD" in name or "PtoP" in name) else None),
                         "device": r.get("Device"), "stream": r.get("Strm")})
        except (KeyError, ValueError, TypeError):
            continue
    rows.sort(key=lambda x: x["start"])
    return rows


def _union(intervals: list[tuple[float, float]]) -> float:
    tot, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                tot += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        tot += cur_e - cur_s
    return tot


def classify_timeline(rows: list[dict[str, Any]], model: "HardwareModel", workload: dict[str, Any],
                      uuids: list[str]) -> ProfileObservation:
    """Outcome of a timeline: the last iteration's window, shares, and a roofline of its kernels."""
    g = model.graph(workload, uuids)
    gpu_nodes = [n for n in g.nodes if n.kind in ("kernel", "h2d", "d2h", "d2d")]
    marks = [i for i, r in enumerate(rows) if "spin_kernel" in r["name"]]
    if marks:  # the probe marks the end of its timed region with a spin kernel
        rows = rows[:marks[-1]]
    ops = [r for r in rows if r["kind"] in ("kernel", "memcpy")]
    k = len(gpu_nodes)
    if not ops:
        return ProfileObservation(action="timeline", available=False, error="empty GPU trace")
    win = ops[-k:] if len(ops) >= k else ops
    span = (win[-1]["start"] + win[-1]["dur"]) - win[0]["start"]
    kern = [r for r in win if r["kind"] == "kernel"]
    copy = [r for r in win if r["kind"] == "memcpy"]
    busy = _union([(r["start"], r["start"] + r["dur"]) for r in win])
    kshare = _union([(r["start"], r["start"] + r["dur"]) for r in kern]) / span if span > 0 else 0.0
    cshare = _union([(r["start"], r["start"] + r["dur"]) for r in copy]) / span if span > 0 else 0.0
    gap = max(0.0, 1.0 - busy / span) if span > 0 else 0.0
    # roofline of measured kernels, aligned in issue order with the graph's kernel nodes
    knodes = [n for n in g.nodes if n.kind == "kernel"]
    aligned = len(kern) == len(knodes)
    comp_t = mem_t = 0.0
    profs = model._profiles(uuids)
    for i, r in enumerate(kern):
        if aligned:
            n = knodes[i]
            p = profs[n.device]
            # how close the measured kernel came to the device's measured compute curve and copy curve
            # at this kernel's size: the curve it nearly reaches is the one that binds it
            cc, mc = p.curve(n.op), (p.curve("copy") or p.curve("ew"))
            fr = (cc.time(n.flops) / r["dur"]) if (cc and n.flops and r["dur"] > 0
                                                   and n.op.startswith(("gemm_", "bmm_", "sdpa_"))) else 0.0
            br = (mc.time(n.bytes) / r["dur"]) if (mc and r["dur"] > 0) else 0.0
            if fr >= br and fr > 0:
                comp_t += r["dur"]
            else:
                mem_t += r["dur"]
        else:
            nm = r["name"].lower()
            if any(s in nm for s in ("gemm", "sgemm", "hgemm", "cutlass", "flash", "fmha", "attention")):
                comp_t += r["dur"]
            else:
                mem_t += r["dur"]
    if cshare >= 0.5 or (cshare > kshare and cshare > gap):
        outcome = "pcie"
    elif gap >= 0.5:
        outcome = "launch"
    else:
        outcome = "compute" if comp_t >= mem_t else "memory"
    return ProfileObservation(action="timeline", profiled_timing=True, outcome=outcome, summary={
        "window_ops": len(win), "graph_gpu_nodes": k, "aligned": aligned, "span_s": span,
        "kernel_share": kshare, "copy_share": cshare, "gap_share": gap, "compute_kernel_s": comp_t,
        "memory_kernel_s": mem_t})


def run_timeline(cmd: list[str], env: dict[str, str], out_prefix: str, model: "HardwareModel",
                 workload: dict[str, Any], uuids: list[str], cwd: str | None = None,
                 timeout: float = 600) -> ProfileObservation:
    """Profile a command directly (outside the scheduler; the caller holds the GPU reservation)."""
    t0 = time.time()
    r = subprocess.run(nsys_argv(out_prefix, cmd), env=env, cwd=cwd, capture_output=True, text=True,
                       timeout=timeout)
    text, err = finish_report(out_prefix)
    cost = time.time() - t0
    if text is None:
        return ProfileObservation(action="timeline", available=False, cost_s=cost,
                                  error=err or (r.stderr or "")[-400:])
    ob = classify_timeline(parse_gputrace(text), model, workload, uuids)
    ob.cost_s = cost
    ob.raw_path = out_prefix + ".nsys-rep"
    return ob
