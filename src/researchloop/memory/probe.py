"""Transfer probes (M5.2): verify an experience's key premise on the target before relying on it.

Memory only *declares* a probe (`ProbeSpec`: a candidate-file parameter change). The runtime runs it
here, on the TARGET config's own frozen benchmark, through the Phase 4 `BenchRunner` (each arm a
commit on the same base, every measurement a Phase 1 experiment behind the scheduler with an
idempotent id). The command, inputs, evaluator, resources and permissions all come from the target
config, so nothing from memory is executed. The result becomes `probe` evidence in the target scope.
"""

from __future__ import annotations

import math
import statistics
import time
from typing import Any

from researchloop.config import Config
from researchloop.memory import tags
from researchloop.memory.extract import (
    Observation,
    contract_hash,
    device_fields,
    infer_family,
    tolerance_of,
    workload_signature,
)
from researchloop.memory.schema import Design, EvidenceRef, ProbeSpec, Scope, Verdict, stable_id

_T = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36}


def target_scope(cfg: Config, *, device_name: str | None, device_uuid: str | None, code_hash: str | None,
                 base_params: dict[str, Any], env: dict[str, str] | None = None) -> Scope:
    metrics = cfg.metrics.model_dump(mode="json")
    bp = cfg.benchmark.params
    return Scope(**device_fields(device_name, device_uuid),
                 workload_family=cfg.memory.workload_family or infer_family(bp, cfg.project.name),
                 workload_signature=workload_signature(bp, metrics), regime=cfg.memory.regime,
                 dtype=base_params.get("dtype", "float32"), tolerance=tolerance_of(metrics),
                 shape={k: int(v) for k, v in bp.items() if k not in ("warmup", "repeats", "seed")
                        and isinstance(v, (int, float)) and not isinstance(v, bool)},
                 base_techniques=tags.param_techniques(base_params), code_hash=code_hash,
                 evaluator_version=contract_hash(metrics), env=dict(env or {}))


def run_probe(cfg: Config, store: Any, executor: Any, probe: ProbeSpec, *, label: str,
              gpu_uuids: list[str] | None = None, device_name: str | None = None,
              base_commit: str | None = None, techniques: list[str] | None = None) -> Observation:
    from researchloop.hypgraph.runner import BenchRunner

    runner = BenchRunner(cfg, store, executor, label, base_commit=base_commit, base_params=probe.base_params,
                         gpu_uuids=gpu_uuids)
    opt_params = {**probe.base_params, **probe.intervention_params}
    direction = cfg.metrics.objective.direction
    effects, eids, failed, uuids, env = [], [], set(), set(), {}
    for r in range(probe.reps):
        arms = [("base", probe.base_params), ("opt", opt_params)]
        if r % 2:
            arms.reverse()
        vals: dict[str, dict[str, Any]] = {}
        for arm, params in arms:
            m = runner.measure(f"{label}-r{r}-{arm}", arm, params)
            vals[arm] = m
            eids.append(m["experiment_id"])
            uuids |= set(m.get("gpu_uuids") or [])
            res = executor.result(m["experiment_id"])
            if res is not None and res.actual_environment:
                env = {k: str(res.actual_environment[k]) for k in ("nvidia_driver", "python")
                       if res.actual_environment.get(k)}
        if vals["opt"].get("failed_constraints"):
            failed |= set(vals["opt"]["failed_constraints"])
        b, o = vals["base"].get("value"), vals["opt"].get("value")
        if b and o:
            effects.append(100.0 * ((b - o) / b if direction == "minimize" else (o - b) / b))
    min_eff = probe.min_effect_pct if probe.min_effect_pct is not None else cfg.metrics.objective.min_improvement_pct
    mean = statistics.fmean(effects) if effects else None
    ci = None
    if len(effects) >= 2:
        se = statistics.stdev(effects) / math.sqrt(len(effects))
        t = _T.get(len(effects) - 1, 2.0)
        ci = [mean - t * se, mean + t * se]
    if failed:
        v = Verdict.REFUTED
    elif mean is None:
        v = Verdict.INCONCLUSIVE
    elif mean >= min_eff and (ci is None or ci[0] > 0):
        v = Verdict.SUPPORTED
    elif ci is None and mean < min_eff or ci is not None and ci[1] < min_eff:
        v = Verdict.REFUTED
    else:
        v = Verdict.INCONCLUSIVE
    uuid = sorted(uuids)[0] if uuids else (gpu_uuids or [None])[0]
    scope = target_scope(cfg, device_name=device_name, device_uuid=uuid, code_hash=runner.base,
                         base_params=probe.base_params, env=env)
    ev = EvidenceRef(evidence_id=stable_id("mev", "probe", label), design=Design.PROBE, verdict=v,
                     run_id=label, experiment_ids=eids, metric=cfg.metrics.objective.name, effect_pct=mean, ci=ci,
                     n=len(effects), failed_constraints=sorted(failed), scope=scope, created_at=time.time())
    ts = techniques or tags.param_techniques(tags.param_delta(opt_params, probe.base_params)) or ["other"]
    return Observation(evidence=ev, techniques=sorted(ts), param_delta=probe.intervention_params,
                       params=opt_params, workload_family=scope.workload_family, created_at=time.time())
