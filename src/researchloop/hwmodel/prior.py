"""Phase 2 integration: the hardware model as a source of evidence inside the evidence controller.

`HardwarePrior` maps a candidate's benchmark parameters to a workload description (a template in
`evidence.hardware_model.workload`), asks the calibrated HardwareModel for the effect of the
candidate relative to the reference arm at a fidelity level, and persists the prediction
(`hw_predictions`) so it can later be checked against the measured full-fidelity effect. All of it
is deterministic for a given model file, so a replay makes the same decisions.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from researchloop.hwmodel.model import HardwareModel
from researchloop.hwmodel.schema import Intervention

_CACHE: dict[str, HardwareModel] = {}


def load_model(path: str | Path) -> HardwareModel:
    p = str(Path(path).resolve())
    if p not in _CACHE:
        _CACHE[p] = HardwareModel.load(p)
    return _CACHE[p]


def render(template: dict[str, Any], params: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    merged = {**defaults, **{k: v for k, v in params.items() if v is not None}}
    out = {}
    for k, v in template.items():
        if isinstance(v, str) and v.startswith("{") and v.endswith("}"):
            name = v[1:-1]
            if name in merged:
                out[k] = merged[name]
            continue
        out[k] = v
    return out


class HardwarePrior:
    def __init__(self, cfg: Any, store: Any, run_id: str, model_path: str | Path):
        self.cfg, self.store, self.run_id = cfg, store, run_id
        self.hc = cfg.evidence.hardware_model
        self.model = load_model(model_path)

    def predict(self, ref_params: dict[str, Any], cand_params: dict[str, Any], device: str | None, *,
                iteration_id: str, attempt: int, fidelity: int) -> dict[str, Any] | None:
        if self.cfg.metrics.objective.direction != "minimize":
            return None  # the model predicts latency; it abstains for other objectives
        wb = render(self.hc.workload, ref_params, self.hc.defaults)
        wc = render(self.hc.workload, cand_params, self.hc.defaults)
        changes = {k: v for k, v in wc.items() if wb.get(k) != v}
        try:
            pred = self.model.predict(wb, Intervention(name="candidate", changes=changes), device,
                                      min_effect_pct=self.cfg.metrics.objective.min_improvement_pct)
        except KeyError as e:  # no profile for this device / no builder: the model abstains
            return {"error": str(e), "ood": True, "sd": None}
        d = {"mean": pred.effect_pct or 0.0, "sd": pred.effect_sd_pct,
             "df": self.model.effect_df(),
             "low": pred.effect_interval.low if pred.effect_interval else None,
             "high": pred.effect_interval.high if pred.effect_interval else None,
             "ood": pred.out_of_distribution, "ood_reasons": pred.ood_reasons, "bottleneck": pred.bottleneck,
             "candidate_bottleneck": pred.candidate_bottleneck, "baseline_s": pred.baseline_s,
             "candidate_s": pred.candidate_s, "recommended": pred.recommended, "workload": wb, "changes": changes}
        pid = hashlib.sha256(json.dumps([self.run_id, iteration_id, attempt, fidelity], default=str)
                             .encode()).hexdigest()[:20]
        d["prediction_id"] = pid
        with self.store.tx():
            self.store.execute(
                "INSERT OR IGNORE INTO hw_predictions(prediction_id, run_id, iteration_id, attempt, fidelity,"
                " model_version, hardware, device_uuid, prediction_json, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                pid, self.run_id, iteration_id, attempt, fidelity, self.model.version, self.model.hardware, device,
                pred.model_dump_json(), time.time())
        return d

    def checks(self, exclude_iteration: str) -> list[dict[str, Any]]:
        """Earlier candidates of this run: full-fidelity prediction vs measured paired effect."""
        out = []
        for it in self.store.all("SELECT iteration_id, evidence_json FROM iterations WHERE run_id=? AND "
                                 "evidence_json IS NOT NULL AND iteration_id!=?", self.run_id, exclude_iteration):
            e = json.loads(it["evidence_json"]) or {}
            hp = e.get("hardware_prediction") or {}
            obs = (e.get("paired") or {}).get("mean")
            if obs is None:
                obs = e.get("screen_diff")
            if hp.get("low") is None or obs is None or e.get("reused_from_iteration"):
                continue
            out.append({"low": hp["low"], "high": hp["high"], "mean": hp.get("mean"), "observed": obs})
            if hp.get("prediction_id"):
                with self.store.tx():
                    self.store.execute("UPDATE hw_predictions SET observed_effect_pct=? WHERE prediction_id=?",
                                       obs, hp["prediction_id"])
        return out
