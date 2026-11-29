"""Resource ledger (roadmap 07, "资源账本"): every observable cost, and *missing* for every unknown one.

Each field keeps the sum (or max, for peaks) of its known contributions plus a count of contributions whose
value was not observed. ``value(field)`` is ``None`` unless every contribution was observed, so an unknown
cost is never silently reported as zero; ``known(field)`` is the observed lower bound. Failed, timed-out and
cancelled experiments are charged like successful ones: the ledger never counts only what worked.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SUM_FIELDS = (
    "gpu_device_s",        # GPU-seconds summed per card (two cards for 10 s = 20)
    "wall_s",              # wall time of the campaign
    "cpu_s",               # CPU time (not recorded by the Phase 1 runtime: missing)
    "benchmark_gpu_s",     # part of gpu_device_s spent in full/low-fidelity benchmark runs
    "validation_s",        # cheap validation commands (elapsed)
    "profiling_s",         # profiler / diagnosis runs (elapsed)
    "experiments",         # every experiment submitted, whatever its outcome
    "model_calls",         # agent tasks (all outcomes)
    "tokens",              # input + output tokens reported by harnesses
    "usd",                 # harness-reported cost
    "failures",            # failed/OOM/interrupted experiments + failed agent tasks
    "timeouts",            # timed-out experiments + agent tasks
    "human_interventions",  # human resumes / decisions
    "needs_human",         # times the runtime stopped to ask a human
    "meta_gpu_s",          # Phase 6: GPU-s spent developing the research policy
    "meta_tokens",
)
PEAK_FIELDS = ("ram_peak_mb", "vram_peak_mb")
FIELDS = SUM_FIELDS + PEAK_FIELDS


@dataclass
class Ledger:
    known_: dict[str, float] = field(default_factory=dict)
    missing_: dict[str, int] = field(default_factory=dict)
    per_device: dict[str, float] = field(default_factory=dict)
    notes: dict[str, str] = field(default_factory=dict)

    # -------------------------------------------------------------------------------- recording
    def add(self, name: str, value: float | None, note: str | None = None) -> None:
        if name not in FIELDS:
            raise KeyError(f"unknown ledger field {name!r}")
        if value is None:
            self.missing_[name] = self.missing_.get(name, 0) + 1
            self.known_.setdefault(name, 0.0)
        elif name in PEAK_FIELDS:
            self.known_[name] = max(self.known_.get(name, 0.0), float(value))
        else:
            self.known_[name] = self.known_.get(name, 0.0) + float(value)
        if note:
            self.notes[name] = note

    def merge(self, other: "Ledger") -> "Ledger":
        out = Ledger(dict(self.known_), dict(self.missing_), dict(self.per_device), {**self.notes, **other.notes})
        for k, v in other.known_.items():
            out.known_[k] = max(out.known_.get(k, 0.0), v) if k in PEAK_FIELDS else out.known_.get(k, 0.0) + v
        for k, n in other.missing_.items():
            out.missing_[k] = out.missing_.get(k, 0) + n
        for d, s in other.per_device.items():
            out.per_device[d] = out.per_device.get(d, 0.0) + s
        return out

    # -------------------------------------------------------------------------------- reading
    def value(self, name: str) -> float | None:
        if self.missing_.get(name, 0) or name not in self.known_:
            return None
        return self.known_[name]

    def known(self, name: str) -> float:
        return self.known_.get(name, 0.0)

    def missing(self, name: str) -> int:
        return self.missing_.get(name, 0) if name in self.known_ else 1

    def to_dict(self) -> dict[str, Any]:
        return {"values": {k: self.value(k) for k in FIELDS},
                "known": {k: self.known_[k] for k in FIELDS if k in self.known_},
                "missing": {k: self.missing(k) for k in FIELDS if self.missing(k)},
                "per_device": self.per_device, "notes": self.notes}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Ledger":
        led = cls(dict(d.get("known", {})), {}, dict(d.get("per_device", {})), dict(d.get("notes", {})))
        for k, n in d.get("missing", {}).items():
            if k in led.known_:
                led.missing_[k] = int(n)
        return led


# ------------------------------------------------------------------------------------------ extractors
def from_sim(gpu_s: float, tokens: float | None, *, reviews: int | None = None, failures: int | None = None,
             meta_gpu_s: float | None = None) -> Ledger:
    """A simulated campaign: simulated GPU-s and tokens are known; wall/CPU/RAM/VRAM/USD are not observed."""
    led = Ledger()
    led.add("gpu_device_s", gpu_s, "simulated GPU-s")
    led.add("tokens", tokens, "simulated tokens")
    for k in ("wall_s", "cpu_s", "usd", "ram_peak_mb", "vram_peak_mb"):
        led.add(k, None, "not observed in simulation")
    if failures is not None:
        led.add("failures", failures)
    if meta_gpu_s is not None:
        led.add("meta_gpu_s", meta_gpu_s, "Phase 6 meta ledger")
    return led


def from_run_db(db: str | Path, run_id: str) -> Ledger:
    """Ledger of one real ResearchLoop run, read (read-only) from its state DB."""
    con = sqlite3.connect(f"file:{Path(db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        run = con.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if run is None:
            raise KeyError(f"run {run_id} not in {db}")
        led = Ledger()
        ev = con.execute("SELECT MIN(ts) a, MAX(ts) b FROM events WHERE run_id=?", (run_id,)).fetchone()
        led.add("wall_s", (ev["b"] - ev["a"]) if ev["a"] is not None else None, "first to last run event")
        led.add("cpu_s", None, "the Phase 1 supervisor does not record CPU time")
        for r in con.execute("SELECT experiment_id, kind, status, spec_json, result_json FROM experiments "
                             "WHERE run_id=?", (run_id,)):
            led.add("experiments", 1)
            spec = json.loads(r["spec_json"])
            res = json.loads(r["result_json"]) if r["result_json"] else None
            ngpu = int((spec.get("resources") or {}).get("gpus", 0) or 0)
            el = res.get("elapsed_time") if res else None
            status = res.get("status") if res else r["status"]
            if status in ("failed", "oom", "interrupted"):
                led.add("failures", 1)
            if status == "timeout":
                led.add("timeouts", 1)
            if not ngpu:
                led.add("gpu_device_s", 0.0)
            else:
                uu = (res or {}).get("gpu_uuids") or []
                if el is None:
                    led.add("gpu_device_s", None)
                else:
                    led.add("gpu_device_s", el * max(ngpu, len(uu)))
                    for u in uu:
                        led.per_device[u] = led.per_device.get(u, 0.0) + el
                    if r["kind"] in ("benchmark", "baseline"):
                        led.add("benchmark_gpu_s", el * max(ngpu, len(uu)))
            if r["kind"] == "validation":
                led.add("validation_s", el)
            if "diag" in r["experiment_id"] or (spec.get("benchmark_params") or {}).get("profiler"):
                led.add("profiling_s", el)
            if res is not None or status in ("queued", "running"):
                led.add("ram_peak_mb", (res or {}).get("peak_ram_mb"))
                led.add("vram_peak_mb", (res or {}).get("peak_vram_mb") if ngpu else 0.0)
        led.known_.setdefault("profiling_s", 0.0)
        led.known_.setdefault("validation_s", 0.0)
        for r in con.execute("SELECT status, usage_json FROM agent_tasks WHERE run_id=?", (run_id,)):
            led.add("model_calls", 1)
            u = json.loads(r["usage_json"]) if r["usage_json"] else {}
            ti, to = u.get("input_tokens"), u.get("output_tokens")
            led.add("tokens", None if ti is None or to is None else ti + to)
            led.add("usd", u.get("cost_usd"))
            if r["status"] in ("failed", "interrupted"):
                led.add("failures", 1)
            if r["status"] == "timeout":
                led.add("timeouts", 1)
        led.known_.setdefault("model_calls", 0.0)
        led.known_.setdefault("tokens", 0.0)
        led.known_.setdefault("usd", 0.0)
        for k in ("failures", "timeouts"):
            led.known_.setdefault(k, 0.0)
        n = {row["type"]: row["n"] for row in con.execute(
            "SELECT type, COUNT(*) n FROM events WHERE run_id=? AND type IN ('run_resumed','run_blocked') "
            "GROUP BY type", (run_id,))}
        led.add("human_interventions", n.get("run_resumed", 0))
        led.add("needs_human", n.get("run_blocked", 0))
        return led
    finally:
        con.close()
