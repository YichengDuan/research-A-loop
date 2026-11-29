"""Ingest: turn real runtime records into memory evidence (M5.1).

Sources (all read-only):

- a run state DB (`state.db`, Phases 1-4): one observation per decided iteration, with the
  verdict derived from the *runtime's* measurements exactly as the Phase 4 graph does (paired
  accept / significant single run -> supported; paired futile / no improvement / failed frozen
  constraint -> refuted; anything else -> inconclusive). The coordinator's text is kept as data.
- Phase 4 real-check results JSON (`docs/phase4/real/results.json`): controlled discrimination
  measurements (per option and case) and 2x2 factorial cells, plus the supported mechanism of
  each discrimination case (a mechanism-level verified experience).

Only metrics, ids and scopes are taken; no artifacts, stdout or environment values beyond the
driver / python versions (secrets never enter memory).
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import statistics
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from researchloop.memory import tags
from researchloop.memory.schema import Design, EvidenceRef, Scope, Source, Verdict, stable_id

_NON_SHAPE = {"warmup", "repeats", "seed"}


class Observation(BaseModel):
    """One measured intervention, before consolidation into an Experience."""

    model_config = ConfigDict(extra="forbid")

    evidence: EvidenceRef
    techniques: list[str]
    param_delta: dict[str, Any] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)
    workload_family: str | None = None
    hypothesis_id: str | None = None
    llm_text: str | None = None
    llm_mechanism: str | None = None
    created_at: float = 0.0
    idx: int | None = None
    decision: str | None = None
    mechanism_supported: str | None = None  # discrimination: the supported cause in this case


def infer_family(params: dict[str, Any], fallback: str) -> str:
    keys = set(params)
    if {"seq", "heads"} <= keys:
        return "attention_fwd"
    if "xfer_mb" in keys:
        return "h2d_elementwise_chain"
    if {"m", "n", "k"} <= keys:
        return "gemm"
    return fallback


def contract_hash(metrics: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(metrics, sort_keys=True, default=str).encode()).hexdigest()[:12]


def workload_signature(bench_params: dict[str, Any], metrics: dict[str, Any]) -> str:
    """Benchmark parameters + metric contract (paths excluded so copies of one example compare equal)."""
    return hashlib.sha256(json.dumps({"params": bench_params, "metrics": metrics}, sort_keys=True,
                                     default=str).encode()).hexdigest()[:16]


def tolerance_of(metrics: dict[str, Any]) -> float | None:
    for c in metrics.get("constraints", []) or []:
        if c.get("metric") in ("max_rel_error", "max_abs_error") and c.get("op") in ("<=", "<"):
            try:
                return float(c["value"])
            except (TypeError, ValueError, KeyError):
                return None
    return None


def device_fields(name: str | None, uuid: str | None) -> dict[str, Any]:
    arch, cc = tags.device_arch(name)
    return {"device_name": name, "device_arch": arch, "compute_capability": cc, "device_uuid": uuid}


def _loads(s: str | None) -> Any:
    return json.loads(s) if s else None


def _ro(db: Path) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def _has(con: sqlite3.Connection, table: str, col: str | None = None) -> bool:
    if col is None:
        return con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone() is not None
    return any(r[1] == col for r in con.execute(f"PRAGMA table_info({table})"))


def verdict_of(evaluation: dict[str, Any] | None, evidence: dict[str, Any] | None,
               min_effect: float) -> tuple[Verdict, Design, float | None, list[float] | None, int | None, list[str]]:
    """Runtime verdict of one iteration (mirrors hypgraph.policy.update_evidence)."""
    failed = [c["metric"] for c in (evaluation or {}).get("constraints", []) if not c.get("passed", True)]
    paired = (evidence or {}).get("paired") or None
    if paired and paired.get("verdict"):
        eff, ci, n = paired.get("mean"), [paired.get("ci_low"), paired.get("ci_high")], paired.get("n")
        if failed:
            return Verdict.REFUTED, Design.PAIRED, eff, ci, n, failed
        v = {"accept": Verdict.SUPPORTED, "futile": Verdict.REFUTED}.get(paired["verdict"], Verdict.INCONCLUSIVE)
        if v == Verdict.INCONCLUSIVE and ci[1] is not None and ci[1] < min_effect:
            v = Verdict.REFUTED
        return v, Design.PAIRED, eff, ci, n, failed
    if evaluation is None:
        return Verdict.INCONCLUSIVE, Design.SINGLE, None, None, None, failed
    if not evaluation.get("valid", False):
        return Verdict.INCONCLUSIVE, Design.SINGLE, None, None, None, failed
    eff = evaluation.get("improvement_vs_best_pct")
    if failed or not evaluation.get("all_constraints_passed", True):
        return Verdict.REFUTED, Design.SINGLE, eff, None, 1, failed
    if evaluation.get("improved") and evaluation.get("significant"):
        return Verdict.SUPPORTED, Design.SINGLE, eff, None, 1, failed
    if eff is not None and eff < min_effect:
        return Verdict.REFUTED, Design.SINGLE, eff, None, 1, failed
    return Verdict.INCONCLUSIVE, Design.SINGLE, eff, None, 1, failed


def from_state_db(db: str | Path, *, family: str | None = None, run_ids: list[str] | None = None) -> list[Observation]:
    """Observations of every decided iteration in a run state DB (opened read-only)."""
    con = _ro(Path(db))
    out: list[Observation] = []
    has_ev = _has(con, "iterations", "evidence_json")
    runs = con.execute("SELECT * FROM runs ORDER BY created_at").fetchall()
    for r in runs:
        if run_ids and r["run_id"] not in run_ids:
            continue
        cfg = _loads(r["config_json"]) or {}
        info = _loads(r["baseline_info_json"]) or {}
        bench = cfg.get("benchmark", {})
        metrics = cfg.get("metrics", {})
        bparams = bench.get("params", {}) or {}
        fam = family or infer_family(bparams, cfg.get("project", {}).get("name", "unknown"))
        min_eff = float(metrics.get("objective", {}).get("min_improvement_pct", 0.0))
        gpus = {g["uuid"]: g["name"] for g in (info.get("environment", {}) or {}).get("gpus", [])}
        defaults = {n: d["default"] for n, d in (bench.get("tunable_params") or {}).items()
                    if isinstance(d, dict) and "default" in d}
        brow = con.execute("SELECT result_json FROM experiments WHERE experiment_id=?",
                           (f"{r['run_id']}-baseline",)).fetchone()
        base_res = (_loads(brow["result_json"]) if brow else None) or {}
        its = con.execute("SELECT * FROM iterations WHERE run_id=? ORDER BY idx", (r["run_id"],)).fetchall()
        by_commit = {i["candidate_commit"]: i for i in its if i["candidate_commit"]}
        accepted_techs: list[str] = []
        accepted_params: dict[str, Any] = dict(defaults)
        for it in its:
            if not it["decision"] or it["decision"] in ("RETRY", "NEEDS_HUMAN") or not it["hypothesis_id"]:
                continue
            hrow = con.execute("SELECT body_json FROM hypotheses WHERE run_id=? AND hypothesis_id=?",
                               (r["run_id"], it["hypothesis_id"])).fetchone()
            h = _loads(hrow["body_json"]) if hrow else {}
            params = _loads(it["tunable_params_json"]) or {}
            parent = by_commit.get(it["parent_commit"])
            parent_params = (_loads(parent["tunable_params_json"]) or {}) if parent is not None else accepted_params
            base = list(accepted_techs)
            ts, delta = tags.techniques(proposed_change=h.get("proposed_change", ""), params=params,
                                        parent_params=parent_params, base=base)
            ev = _loads(it["evidence_json"]) if has_ev else None
            evaluation = _loads(it["evaluation_json"])
            verdict, design, eff, ci, n, failed = verdict_of(evaluation, ev, min_eff)
            if ev and ev.get("observations"):
                eids = sorted({o["experiment_id"] for o in ev["observations"]})
            else:
                eids = [e["experiment_id"] for e in con.execute(
                    "SELECT experiment_id FROM experiments WHERE iteration_id=? AND status='succeeded' "
                    "ORDER BY queued_at", (it["iteration_id"],))]
            res = next((x for x in (_loads(row["result_json"]) for row in con.execute(
                "SELECT result_json FROM experiments WHERE iteration_id=? AND result_json IS NOT NULL ORDER BY queued_at",
                (it["iteration_id"],))) if x and x.get("gpu_uuids")), None) or base_res
            uuid = (res.get("gpu_uuids") or [None])[0] if res else None
            env = (res or {}).get("actual_environment", {}) or {}
            dtype = params.get("dtype") or ("float16" if "fp16" in set(base) | set(ts) else "float32")
            scope = Scope(**device_fields(gpus.get(uuid), uuid), workload_family=fam,
                          workload_signature=workload_signature(bparams, metrics),
                          dtype=dtype, tolerance=tolerance_of(metrics),
                          shape={k: int(v) for k, v in bparams.items() if k not in _NON_SHAPE
                                 and isinstance(v, (int, float)) and not isinstance(v, bool)},
                          base_techniques=sorted(set(base)), code_hash=r["baseline_commit"],
                          evaluator_version=contract_hash(metrics),
                          env={k: str(env[k]) for k in ("nvidia_driver", "python") if env.get(k)})
            note = it["decision_rationale"] if (it["decision_rationale"] or "").startswith("human:") else None
            evref = EvidenceRef(evidence_id=stable_id("mev", r["run_id"], it["iteration_id"]), design=design,
                                verdict=verdict, run_id=r["run_id"], iteration_id=it["iteration_id"],
                                experiment_ids=eids if verdict != Verdict.INCONCLUSIVE or eids else [],
                                metric=metrics.get("objective", {}).get("name"), effect_pct=eff, ci=ci, n=n,
                                failed_constraints=failed, scope=scope, human_note=note, created_at=it["updated_at"])
            out.append(Observation(evidence=evref, techniques=ts, param_delta=delta, params=params,
                                   workload_family=fam, hypothesis_id=it["hypothesis_id"],
                                   llm_text=h.get("proposed_change"), llm_mechanism=h.get("mechanism"),
                                   created_at=it["updated_at"], idx=it["idx"], decision=it["decision"]))
            if it["decision"] == "ACCEPT":
                accepted_techs = sorted(set(accepted_techs) | set(t for t in ts if t != "other"))
                accepted_params = params or accepted_params
    con.close()
    return out


_CASE_REGIME = {"pcie": "transfer_bound", "launch": "launch_bound", "compute": "compute_bound"}
_OPTION_TECH = {"pin": ["pinned_memory"], "fuse": ["fusion"], "half": ["fp16"]}


def _paired_effects(raw: list[dict[str, Any]], option: str) -> list[float]:
    reps: dict[int, dict[str, float]] = {}
    for x in raw:
        if x.get("option") == option and x.get("quality_ok") and x.get("value"):
            reps.setdefault(x["rep"], {})[x["arm"]] = x["value"]
    return [100.0 * (d["base"] - d["opt"]) / d["base"] for d in reps.values() if "base" in d and "opt" in d]


def _ci(xs: list[float]) -> list[float] | None:
    if len(xs) < 2:
        return None
    m, s = statistics.fmean(xs), statistics.stdev(xs) / math.sqrt(len(xs))
    t = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57}.get(len(xs) - 1, 2.0)
    return [m - t * s, m + t * s]


def from_phase4_real(path: str | Path, *, names: dict[str, str] | None = None, min_effect: float = 3.0,
                     created_at: float | None = None, code_hash: str | None = None) -> list[Observation]:
    """Controlled discrimination options and factorial cells of the Phase 4 real checks."""
    d = json.loads(Path(path).read_text())
    names = names or {"3070Ti": "NVIDIA GeForce RTX 3070 Ti", "A2000": "NVIDIA RTX A2000 Laptop GPU"}
    ts0 = created_at or Path(path).stat().st_mtime
    out: list[Observation] = []
    for x in d.get("discrimination", []):
        params = {k: v for k, v in x["params"].items()}
        shape = {k: int(v) for k, v in params.items() if k not in _NON_SHAPE}
        concl = (x.get("strategies", {}).get("active", {}) or {}).get("conclusion", {})
        leader = concl.get("leader") if concl.get("status", {}).get(concl.get("leader")) == "supported" else None
        for opt, techs in _OPTION_TECH.items():
            effs = _paired_effects(x.get("raw", []), opt)
            if not effs:
                continue
            m, ci = statistics.fmean(effs), _ci(effs)
            v = Verdict.SUPPORTED if m >= min_effect and (ci is None or ci[0] > 0) else (
                Verdict.REFUTED if ci is None or ci[1] < min_effect else Verdict.INCONCLUSIVE)
            eids = sorted({r["experiment_id"] for r in x["raw"] if r.get("option") == opt})
            scope = Scope(**device_fields(names.get(x["gpu"], x["gpu"]), x.get("uuid")),
                          workload_family="h2d_elementwise_chain", workload_signature=f"p4-{x['case']}",
                          regime=_CASE_REGIME.get(x["case"]), dtype="float32", shape=shape, code_hash=code_hash)
            ev = EvidenceRef(evidence_id=stable_id("mev", "p4dx", x["gpu"], x["case"], opt), design=Design.CONTROLLED,
                             verdict=v, run_id=f"phase4-real-{x['gpu']}", experiment_ids=eids,
                             metric="seconds_per_step", effect_pct=m, ci=ci, n=len(effs), scope=scope, created_at=ts0)
            out.append(Observation(evidence=ev, techniques=techs, param_delta={opt: True}, params={opt: True},
                                   workload_family="h2d_elementwise_chain", created_at=ts0))
        if leader:  # mechanism level: the case's dominant cause, supported by the active discrimination design
            scope = Scope(**device_fields(names.get(x["gpu"], x["gpu"]), x.get("uuid")),
                          workload_family="h2d_elementwise_chain", workload_signature=f"p4-{x['case']}",
                          regime=_CASE_REGIME.get(x["case"]), dtype="float32", shape=shape, code_hash=code_hash)
            ev = EvidenceRef(evidence_id=stable_id("mev", "p4mech", x["gpu"], x["case"]),
                             design=Design.DISCRIMINATION, verdict=Verdict.SUPPORTED, run_id=f"phase4-real-{x['gpu']}",
                             experiment_ids=sorted({r["experiment_id"] for r in x.get("raw", [])}),
                             metric="seconds_per_step", n=int(concl.get("isolated_observations") or 0), scope=scope,
                             created_at=ts0)
            out.append(Observation(evidence=ev, techniques=[], workload_family="h2d_elementwise_chain",
                                   created_at=ts0, mechanism_supported=_CASE_REGIME.get(leader)))
    for f in d.get("factorials", []):
        est = f.get("estimate", {})
        an, bn = est.get("a"), est.get("b")
        fam = "gemm" if f["id"] == "F1" else "h2d_elementwise_chain"
        tech = {"fp16": ["fp16"], "tf32": ["tf32"], "pin": ["pinned_memory"], "fuse": ["fusion"]}
        pdelta = {"fp16": {"dtype": "float16"}, "tf32": {"tf32": True}, "pin": {"pin": True}, "fuse": {"fuse": True}}
        cells: dict[str, dict[int, float]] = {}
        for c in f.get("cells", []):
            if c.get("quality_ok") and c.get("value"):
                cells.setdefault(c["cell"], {})[c["block"]] = c["value"]
        for cell, ts in (("10", tech[an]), ("01", tech[bn]), ("11", tech[an] + tech[bn])):
            effs = [100.0 * (cells["00"][k] - cells[cell][k]) / cells["00"][k]
                    for k in cells.get(cell, {}) if k in cells.get("00", {})]
            if not effs:
                continue
            m, ci = statistics.fmean(effs), _ci(effs)
            v = Verdict.SUPPORTED if m >= min_effect and (ci is None or ci[0] > 0) else (
                Verdict.REFUTED if ci is None or ci[1] < min_effect else Verdict.INCONCLUSIVE)
            delta = {**(pdelta[an] if cell in ("10", "11") else {}), **(pdelta[bn] if cell in ("01", "11") else {})}
            eids = sorted(c["experiment_id"] for c in f["cells"] if c["cell"] in (cell, "00"))
            scope = Scope(**device_fields(names.get(f["gpu"], f["gpu"]), f.get("uuid")), workload_family=fam,
                          workload_signature=f"p4-{f['id']}", dtype=delta.get("dtype", "float32"),
                          tolerance=2e-3 if fam == "gemm" else None, code_hash=code_hash)
            ev = EvidenceRef(evidence_id=stable_id("mev", "p4fx", f["id"], f["gpu"], cell), design=Design.FACTORIAL,
                             verdict=v, run_id=f"phase4-real-{f['gpu']}", experiment_ids=eids,
                             metric="seconds_per_step", effect_pct=m, ci=ci, n=len(effs), scope=scope, created_at=ts0)
            out.append(Observation(evidence=ev, techniques=sorted(ts), param_delta=delta, params=delta,
                                   workload_family=fam, created_at=ts0))
    return out
