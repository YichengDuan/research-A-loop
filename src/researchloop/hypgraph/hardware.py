"""Phase 3 hardware world model as a source of *priors and predictions* for the hypothesis graph.

The graph uses the calibrated `HardwareModel` (ADR-0003) in two ways, both strictly non-promoting:

- mechanism prior: the model's simulated schedule of the current best configuration gives a prior
  over where time goes (pcie / launch / memory / compute, `diagnosis.prior_from_sim`). It seeds the
  mechanism beliefs shown to the coordinator and used by graph-driven search;
- per-hypothesis prediction: before a candidate is implemented, the model predicts its effect relative
  to the current best (mean, interval, bottleneck shift, OOD flag). The prediction is stored as a
  `prediction` evidence record (source `model`), which the graph rules never let promote a claim; after
  the measurement it is checked against the measured effect (in-run calibration shown to the coordinator).

The workload template and defaults are the Phase 2/3 ones (`evidence.hardware_model.workload/defaults`),
so one description serves the evidence layer and the graph. When the model abstains (no builder, no
profile for the device) the graph simply has no prior or prediction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from researchloop.hwmodel.diagnosis import CAUSES, prior_from_sim
from researchloop.hwmodel.prior import load_model, render
from researchloop.hwmodel.schema import Intervention


class GraphHardware:
    def __init__(self, cfg: Any, model_path: str | Path):
        self.cfg = cfg
        self.hc = cfg.evidence.hardware_model
        self.model = load_model(model_path)

    def workload(self, params: dict[str, Any]) -> dict[str, Any]:
        return render(self.hc.workload, {**self.cfg.benchmark.params, **params}, self.hc.defaults)

    def mechanism_prior(self, params: dict[str, Any], device: str | None) -> dict[str, Any] | None:
        try:
            wl = self.workload(params)
            uuids = self.model._uuids(device, wl)
            _, sim = self.model.schedule(wl, uuids)
        except (KeyError, ValueError) as e:
            return {"error": f"model abstains: {e}"}
        prior = prior_from_sim(sim)
        return {"shares": {c: round(prior[c], 4) for c in CAUSES}, "bottleneck": sim.bottleneck(),
                "resource_shares": {k: round(v, 4) for k, v in sim.shares().items()},
                "model_version": self.model.version, "device": uuids[0], "workload": wl}

    def predict(self, ref_params: dict[str, Any], cand_params: dict[str, Any], device: str | None) -> dict[str, Any]:
        if self.cfg.metrics.objective.direction != "minimize":
            return {"error": "model predicts latency; abstains for other objectives"}
        wb, wc = self.workload(ref_params), self.workload(cand_params)
        changes = {k: v for k, v in wc.items() if wb.get(k) != v}
        if not changes:
            return {"error": "candidate changes no modelled workload parameter", "changes": {}}
        try:
            p = self.model.predict(wb, Intervention(name="candidate", changes=changes), device,
                                   min_effect_pct=self.cfg.metrics.objective.min_improvement_pct)
        except (KeyError, ValueError) as e:
            return {"error": f"model abstains: {e}", "changes": changes}
        return {"mean": p.effect_pct, "sd": p.effect_sd_pct,
                "low": p.effect_interval.low if p.effect_interval else None,
                "high": p.effect_interval.high if p.effect_interval else None,
                "ood": p.out_of_distribution, "bottleneck": p.bottleneck,
                "candidate_bottleneck": p.candidate_bottleneck, "baseline_s": p.baseline_s,
                "candidate_s": p.candidate_s, "recommended": p.recommended, "changes": changes,
                "model_version": self.model.version, "device": p.device_uuid}


def check(prediction: dict[str, Any] | None, measured_pct: float | None) -> dict[str, Any] | None:
    """Compare a stored prediction with the measured effect (pct, positive = better)."""
    if not prediction or prediction.get("low") is None or measured_pct is None:
        return None
    return {"measured_pct": measured_pct, "predicted_pct": prediction["mean"],
            "interval": [prediction["low"], prediction["high"]],
            "inside": prediction["low"] <= measured_pct <= prediction["high"],
            "error_pct_points": measured_pct - prediction["mean"]}
