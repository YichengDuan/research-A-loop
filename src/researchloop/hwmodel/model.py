"""HardwareModel: the Phase 3 plugin facade (observe / predict / diagnose / calibrate).

    T_hat(x) = T_schedule(DAG(x), measured device profile) * exp(g_theta(phi(x)))

- `calibrate(measurements)` fits the residual g and the VRAM calibration on measured workloads;
- `predict(workload, intervention, hardware)` returns a Prediction for a baseline and, with an
  intervention, the candidate: latency and VRAM with intervals, the predicted bottleneck before
  and after, assumptions, a recommended measurement, an out-of-distribution flag and provenance;
- `observe(experiment, trace)` turns a measured experiment into a CalibrationRecord (kept for
  error analysis; it does not refit by itself, so predictions stay reproducible);
- `diagnose(hypotheses, budget)` delegates to the active diagnosis policy (`diagnosis.py`).

The model is a plain JSON document (profiles + residual + VRAM calibration + version), so a
prediction can always be traced to the exact model that made it. It never replaces a measurement.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from researchloop.evidence.stats import t_ppf
from researchloop.hwmodel import workloads as W
from researchloop.hwmodel.profile import DeviceProfile
from researchloop.hwmodel.residual import ResidualModel
from researchloop.hwmodel.schema import (
    MODEL_VERSION,
    CalibrationRecord,
    ExecutionGraph,
    Intervention,
    Interval,
    Prediction,
)
from researchloop.hwmodel.simulate import COLD_PAGEABLE, SimResult, simulate
from researchloop.hwmodel.vram import VramModel

NO_RESIDUAL_DF = 30.0  # t degrees of freedom of the prior-only intervals when the residual is off
EXTRAPOLATION_OOD = 4.0  # a node whose work is > 4x its curve's largest measured point is extrapolated
FEATURES = ["bias", "log10_T", "share_issue", "share_xfer", "share_mem", "log10_kernels", "multi_device",
            "fp32_compute"]


def features(g: ExecutionGraph, sr: SimResult) -> list[float]:
    f = sr.features()
    tot = g.totals()
    fp32 = sum(t.dur for t, n in zip(sr.timings, g.nodes)
               if n.kind == "kernel" and n.op.endswith(("float32", "float32_qk", "float32_av")))
    return [1.0, math.log10(max(sr.makespan, 1e-7)), f["share_issue"], f["share_xfer"], f["share_mem"],
            math.log10(max(1.0, tot["kernels"])), 1.0 if len(g.devices) > 1 else 0.0,
            min(1.0, fp32 / max(sr.makespan, 1e-12))]


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")
    residual: bool = True  # False: schedule only, prior-only intervals. `hw fit` writes False by default since
    #                        round 2 (RESULTS §12.3); the library default stays True so the frozen analyses reproduce
    overlap: bool = True  # ablation: no overlap (serialized execution)
    launch: bool = True  # ablation: no host dispatch model
    topology: bool = True  # ablation: one device profile for all devices, no measured transfer semantics
    uncertainty: bool = True  # ablation: point predictions only
    state_scaling: bool = False  # scale curves by the current sentinel (contention / power state)
    # hwm-3.1 (each is a no-op for profiles without the probe-3.1 `host` suite):
    host_model: bool = True  # mixed-sequence host costs incl. non-kernel ops (False: the 3.0 dispatch model)
    cold_pageable: bool = True  # pageable copies use the cold-source curve when the profile has it
    ood_extrapolation: bool = True  # OOD when a node's work exceeds its measured curve by > EXTRAPOLATION_OOD


class HardwareModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str = MODEL_VERSION
    hardware: str = ""  # HardwareSnapshot fingerprint
    profiles: dict[str, DeviceProfile] = Field(default_factory=dict)  # uuid -> profile
    residual: ResidualModel = Field(default_factory=lambda: ResidualModel(names=FEATURES))
    vram: dict[str, VramModel] = Field(default_factory=dict)  # uuid -> calibration
    options: Options = Field(default_factory=Options)
    calibration_range: dict[str, Any] = Field(default_factory=dict)
    trained_on: dict[str, Any] = Field(default_factory=dict)

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.model_dump_json(indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "HardwareModel":
        return cls.model_validate_json(Path(path).read_text())

    def add_profile(self, prof: DeviceProfile) -> None:
        self.profiles[prof.uuid] = prof

    # ------------------------------------------------------------------ core
    def _profiles(self, uuids: list[str]) -> dict[int, DeviceProfile]:
        missing = [u for u in uuids if u not in self.profiles]
        if missing:
            raise KeyError(f"no calibrated profile for {missing}; run `researchloop hw calibrate`")
        if not self.options.topology:
            return {i: self.profiles[uuids[0]] for i in range(len(uuids))}
        return {i: self.profiles[u] for i, u in enumerate(uuids)}

    def graph(self, workload: dict[str, Any], uuids: list[str]) -> ExecutionGraph:
        blocking = {}
        if self.options.topology:
            for u in uuids:
                blocking.update(self.profiles[u].host_blocking)
        return W.build(workload, blocking)

    def _scale(self, uuid: str, sentinel: dict[str, float] | None) -> dict[str, float] | None:
        if not self.options.state_scaling or not sentinel:
            return None
        cal = self.profiles[uuid].sentinel or {}
        out = {}
        if cal.get("gemm_s") and sentinel.get("gemm_s"):
            out["compute"] = sentinel["gemm_s"] / cal["gemm_s"]
        if cal.get("ew_s") and sentinel.get("ew_s"):
            out["memory"] = sentinel["ew_s"] / cal["ew_s"]
        return out

    def schedule(self, workload: dict[str, Any], uuids: list[str],
                 sentinel: dict[str, float] | None = None) -> tuple[ExecutionGraph, SimResult]:
        g = self.graph(workload, uuids)
        o = self.options
        sr = simulate(g, self._profiles(uuids), self._scale(uuids[0], sentinel), overlap=o.overlap,
                      launch=o.launch, host_model=o.host_model, variants=COLD_PAGEABLE if o.cold_pageable else None)
        return g, sr

    def extrapolated(self, g: ExecutionGraph, uuids: list[str]) -> list[str]:
        """Nodes whose work lies far beyond the largest size the probe measured for their curve."""
        profs = self._profiles(uuids)
        out = set()
        for n in g.nodes:
            if n.kind not in ("kernel", "h2d", "d2h"):
                continue
            p = profs.get(n.device)
            op = COLD_PAGEABLE.get(n.op, n.op) if self.options.cold_pageable else n.op
            c = (p.curves.get(op) or p.curve(n.op)) if p else None
            if c is None:
                out.add(f"no measured curve for {n.op}")
                continue
            w = n.flops if n.op.startswith(("gemm_", "bmm_", "sdpa_")) else n.bytes
            if w > EXTRAPOLATION_OOD * c.work[-1]:
                out.add(f"{n.op} work {w:.3g} > {EXTRAPOLATION_OOD:g}x largest measured {c.work[-1]:.3g}")
        return sorted(out)

    def point(self, workload: dict[str, Any], uuids: list[str],
              sentinel: dict[str, float] | None = None) -> dict[str, Any]:
        """Latency prediction for one configuration: schedule time, residual, interval, VRAM."""
        g, sr = self.schedule(workload, uuids, sentinel)
        phi = features(g, sr)
        if self.options.residual:
            r = self.residual.predict(phi)
        else:
            r = {"mu": 0.0, "scale": self.residual.prior_noise, "df": NO_RESIDUAL_DF,
                 "q": t_ppf(1 - (1 - self.residual.level) / 2, NO_RESIDUAL_DF), "ood": False, "ood_reasons": []}
        if self.options.ood_extrapolation and any(self.profiles[u].host_s for u in uuids):  # 3.1 profiles only
            ext = self.extrapolated(g, uuids)
            if ext:
                if not r["ood"]:
                    r = {**r, "scale": r["scale"] * 2.0}  # as for a residual OOD flag
                r = {**r, "ood": True, "ood_reasons": list(r["ood_reasons"]) + ext}
        if not self.options.uncertainty:
            r = {**r, "scale": 0.0}
        T = sr.makespan * math.exp(r["mu"])
        lo, hi = T * math.exp(-r["q"] * r["scale"]), T * math.exp(r["q"] * r["scale"])
        vm = self.vram.get(uuids[0], VramModel()).predict(g)
        return {"graph": g, "sim": sr, "phi": phi, "T": T, "lo": lo, "hi": hi, "res": r, "vram": vm}

    # ------------------------------------------------------------------ public contract
    def predict(self, workload: dict[str, Any], intervention: Intervention | None = None,
                hardware: list[str] | str | None = None, *, sentinel: dict[str, float] | None = None,
                min_effect_pct: float | None = None, free_vram_mb: float | None = None) -> Prediction:
        uuids = self._uuids(hardware, workload)
        b = self.point(workload, uuids, sentinel)
        assumptions = self._assumptions(b["graph"])
        pred = Prediction(
            hardware=self.hardware, device_uuid=uuids[0], workload=workload, intervention=intervention,
            baseline_s=b["T"], baseline_interval=Interval(low=b["lo"], high=b["hi"], level=self.residual.level),
            baseline_vram_mb=b["vram"]["peak_mb"], bottleneck=b["sim"].bottleneck(),
            resource_shares={k: round(v, 4) for k, v in b["sim"].shares().items()},
            out_of_distribution=b["res"]["ood"], ood_reasons=list(b["res"]["ood_reasons"]),
            calibration_range=self.calibration_range,
            components={"schedule_s": b["sim"].makespan, "residual_log": b["res"]["mu"],
                        **{f"baseline_{k}_s": v for k, v in b["sim"].baselines.items()}},
            provenance={"model_version": self.version, "options": self.options.model_dump(),
                        "trained_on": self.trained_on, "profiles": {u: self.profiles[u].probe for u in uuids}},
            assumptions=assumptions)
        if intervention is None:
            pred.vram_upper_mb = b["vram"]["upper_mb"]
            pred.oom_risk = None if free_vram_mb is None else b["vram"]["upper_mb"] > free_vram_mb
            pred.recommended = "measure (no intervention given)"
            return pred
        cand_w = {**workload, **intervention.changes}
        c = self.point(cand_w, self._uuids(hardware, cand_w), sentinel)
        e = self.effect(b, c)
        pred.candidate_s = c["T"]
        pred.candidate_interval = Interval(low=c["lo"], high=c["hi"], level=self.residual.level)
        pred.speedup = b["T"] / c["T"]
        pred.effect_pct = e["mean"]
        pred.effect_interval = Interval(low=e["low"], high=e["high"], level=self.residual.level)
        pred.effect_sd_pct = e["sd"]
        pred.candidate_vram_mb = c["vram"]["peak_mb"]
        pred.vram_upper_mb = c["vram"]["upper_mb"]
        pred.oom_risk = None if free_vram_mb is None else c["vram"]["upper_mb"] > free_vram_mb
        pred.candidate_bottleneck = c["sim"].bottleneck()
        pred.out_of_distribution = pred.out_of_distribution or e["ood"] or c["res"]["ood"]
        pred.ood_reasons = sorted(set(pred.ood_reasons + e["ood_reasons"] + list(c["res"]["ood_reasons"])))
        pred.assumptions = sorted(set(assumptions + self._assumptions(c["graph"])))
        if not intervention.verified_mechanism:
            pred.assumptions.append(f"mechanism of '{intervention.name}' modelled but never measured here")
        pred.components.update({"candidate_schedule_s": c["sim"].makespan, "candidate_residual_log": c["res"]["mu"],
                                **{f"candidate_{k}_s": v for k, v in c["sim"].baselines.items()}})
        pred.recommended = self.recommend(pred, min_effect_pct)
        return pred

    def effect(self, b: dict[str, Any], c: dict[str, Any]) -> dict[str, Any]:
        """Relative improvement of candidate over baseline, in percent (positive = faster)."""
        log_sched = math.log(b["sim"].makespan / c["sim"].makespan)
        if self.options.residual:
            r = self.residual.effect(b["phi"], c["phi"])
        else:
            r = {"mu": 0.0, "scale": self.residual.prior_noise * math.sqrt(2 * (1 - self.residual.rho)),
                 "df": NO_RESIDUAL_DF, "q": t_ppf(1 - (1 - self.residual.level) / 2, NO_RESIDUAL_DF), "ood": False,
                 "ood_reasons": []}
        ext = [x for x in list(b["res"]["ood_reasons"]) + list(c["res"]["ood_reasons"]) if x not in r["ood_reasons"]]
        if self.options.ood_extrapolation and ext and (b["res"]["ood"] or c["res"]["ood"]):
            r = {**r, "scale": r["scale"] * (1.0 if r["ood"] else 2.0), "ood": True,
                 "ood_reasons": sorted(set(list(r["ood_reasons"]) + ext))}
        if not self.options.uncertainty:
            r = {**r, "scale": 0.0}
        lr = log_sched + r["mu"]  # ln(Tb/Tc)

        def pct(v: float) -> float:
            return (1.0 - math.exp(-v)) * 100.0
        lo, hi = lr - r["q"] * r["scale"], lr + r["q"] * r["scale"]
        # sd on the percent scale (delta method) for the evidence layer's Normal/t beliefs
        sd = math.exp(-lr) * 100.0 * r["scale"]
        return {"mean": pct(lr), "low": pct(lo), "high": pct(hi), "sd": sd, "df": r["df"], "log_ratio": lr,
                "log_scale": r["scale"], "ood": r["ood"], "ood_reasons": r["ood_reasons"]}

    def effect_df(self) -> float:
        """Degrees of freedom of the effect distribution behind `Prediction.effect_sd_pct`."""
        return 2 * self.residual.an if self.options.residual else NO_RESIDUAL_DF

    def recommend(self, p: Prediction, min_effect: float | None) -> str:
        if p.out_of_distribution:
            return "measure at full fidelity (prediction out of distribution: never prune on it); " \
                   "recalibrate with a probe covering this range"
        if p.oom_risk:
            return "do not run as is: the VRAM upper bound exceeds free memory"
        if min_effect is None or p.effect_interval is None:
            return "measure at full fidelity"
        if p.effect_interval.high < min_effect:
            return f"low priority: the whole interval is below the {min_effect}% minimum (audit a sample)"
        if p.effect_interval.low > min_effect:
            return "measure at full fidelity to confirm (predicted to pass the minimum)"
        if p.bottleneck != p.candidate_bottleneck:
            return (f"measure at full fidelity; bottleneck predicted to move {p.bottleneck} -> "
                    f"{p.candidate_bottleneck}: a timeline would confirm it")
        return "measure at full fidelity (interval straddles the minimum)"

    def _uuids(self, hardware: list[str] | str | None, workload: dict[str, Any]) -> list[str]:
        if isinstance(hardware, str):
            hw = [hardware]
        elif hardware:
            hw = list(hardware)
        else:
            hw = list(self.profiles)[:1]
        if workload.get("kind") == "dual_gpu_mlp" and len(hw) < 2:
            others = [u for u in self.profiles if u not in hw]
            hw = hw + others[:1]
        return hw

    def _assumptions(self, g: ExecutionGraph) -> list[str]:
        out = ["kernels on one GPU do not overlap each other (capacity 1 per SM pool)",
               "op-class efficiency curves interpolated log-log between measured shapes"]
        kinds = {n.kind for n in g.nodes}
        if kinds & {"h2d", "d2h", "d2d"}:
            out.append("transfers use measured per-direction link curves; host blocking as measured")
        if "d2d" in kinds:
            out.append("device-to-device copies occupy both devices' links (no P2P on this machine)")
        if any(n.op.startswith("sdpa_") for n in g.nodes):
            out.append("fused attention cost from the measured SDPA curve (kernel choice may change with shape)")
        return out

    # ------------------------------------------------------------------ calibration / observation
    def calibrate(self, measurements: list[CalibrationRecord]) -> dict[str, Any]:
        """Fit the residual and the per-device VRAM calibration on measured workloads."""
        X, y, vpairs = [], [], {}
        rows = []
        for m in measurements:
            uuids = self._uuids(m.device_uuids or m.device_uuid, m.workload)
            g, sr = self.schedule(m.workload, uuids, m.sentinel)
            phi = features(g, sr)
            X.append(phi)
            y.append(math.log(m.measured_s / sr.makespan))
            rows.append((m, g, sr, phi))
            if m.measured_vram_mb is not None:
                from researchloop.hwmodel.vram import peak_bytes

                vpairs.setdefault(uuids[0], []).append((peak_bytes(g)[g.devices[0]] / 2 ** 20, m.measured_vram_mb))
        if self.options.residual and X:
            self.residual.fit(X, y)
            pairs = []
            for i, (mi, gi, si, pi) in enumerate(rows):
                for j, (mj, gj, sj, pj) in enumerate(rows):
                    if j <= i or mi.device_uuid != mj.device_uuid or W.family(mi.workload) != W.family(mj.workload):
                        continue
                    obs = math.log(mi.measured_s / mj.measured_s) - math.log(si.makespan / sj.makespan)
                    pairs.append((pi, pj, obs))
            self.residual.calibrate_effects(pairs)
        for u, pts in vpairs.items():
            self.vram[u] = VramModel().fit(pts)
        self.calibration_range = {
            "n": len(measurements), "devices": sorted({m.device_uuid or "" for m in measurements}),
            "families": sorted({W.family(m.workload) for m in measurements}),
            "T_s": [min((m.measured_s for m in measurements), default=None),
                    max((m.measured_s for m in measurements), default=None)]}
        return {"n": len(X), "loo_coverage": self.residual.loo_coverage, "inflation": self.residual.inflation,
                "effect_inflation": self.residual.effect_inflation, "noise_sd": math.sqrt(
                    self.residual.bn / self.residual.an) if X else None}

    def observe(self, experiment: Any, trace: dict[str, Any] | None = None, *, workload: dict[str, Any],
                prediction: Prediction | None = None) -> CalibrationRecord:
        res = experiment
        uuid = (res.gpu_uuids or [None])[0] if hasattr(res, "gpu_uuids") else None
        metrics = getattr(res, "metrics", {}) or {}
        meas = float(metrics.get("seconds_per_step") or metrics.get("median_s"))
        return CalibrationRecord(hardware=self.hardware, device_uuid=uuid, workload=workload, measured_s=meas,
                                 predicted_s=prediction.candidate_s or prediction.baseline_s if prediction else None,
                                 predicted_interval=(prediction.candidate_interval or prediction.baseline_interval)
                                 if prediction else None,
                                 measured_vram_mb=metrics.get("torch_peak_alloc_mb"),
                                 source=getattr(res, "experiment_id", ""))

    def diagnose(self, workload: dict[str, Any], hardware: list[str] | str | None = None,
                 budget_s: float = 60.0, **kw: Any) -> dict[str, Any]:
        from researchloop.hwmodel import diagnosis

        uuids = self._uuids(hardware, workload)
        return diagnosis.plan(self, workload, uuids, budget_s=budget_s, **kw)


def records_from_probe(out: dict[str, Any], uuid: str, *, split: str | None = None,
                       source: str = "") -> list[CalibrationRecord]:
    """CalibrationRecords from a `workloads` probe result (successful, non-OOM records only)."""
    recs = []
    for r in out.get("records", []):
        if not r.get("ok"):
            continue
        recs.append(CalibrationRecord(hardware="", device_uuid=uuid, device_uuids=out.get("gpu_uuids") or [uuid],
                                      workload=r["workload"],
                                      measured_s=r["median_s"], measured_vram_mb=r.get("peak_alloc_mb"),
                                      measured_host_s=(r.get("host_issue") or {}).get("median_s"),
                                      source=source, sentinel=r.get("sentinel"), split=split))
    return recs


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())
