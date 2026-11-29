"""Runtime execution of Phase 4 designs (M4.1 discrimination, M4.2 factorials) on the frozen benchmark.

Every measurement is an ordinary Phase 1 experiment: the frozen benchmark argv from the config,
the scheduler (GPU locks, supervisor), idempotent experiment ids. Each design cell is its own
git commit on top of the same base commit (the cell's parameters written to the candidate file,
as an Engineer would), so the Version DAG records exactly which versions were compared and the
"both" cell of a factorial is a real merged version. Nothing here edits the benchmark, the
evaluator or the main checkout.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

from researchloop.config import Config, Constraint, render
from researchloop.core import workspace
from researchloop.experiments.evaluator import check_constraint
from researchloop.experiments.schema import ExperimentKind, ExperimentSpec, ExperimentStatus
from researchloop.hypgraph import interaction as X
from researchloop.hypgraph.discriminate import Discriminator, InterventionOption, Pred
from researchloop.hypgraph.graph import GraphStore
from researchloop.hypgraph.policy import HypothesisGraphPolicy
from researchloop.hypgraph.schema import Scope, VersionStatus
from researchloop.scheduler.runner import SpecRejected


class BenchRunner:
    def __init__(self, cfg: Config, store: Any, executor: Any, label: str, *, base_commit: str | None = None,
                 candidate_file: str = "rl_candidate.json", base_params: dict[str, Any] | None = None,
                 gpu_uuids: list[str] | None = None):
        self.cfg, self.store, self.ex, self.label = cfg, store, executor, label
        self.repo = cfg.repo_path
        self.base = workspace.rev_parse(self.repo, base_commit or "HEAD")
        self.candidate_file = candidate_file
        self.base_params = base_params or {}
        self.gpu_uuids = gpu_uuids
        self._versions: dict[str, tuple[str, str]] = {}  # params json -> (commit, worktree)

    # ------------------------------------------------------------ versions
    def version(self, name: str, params: dict[str, Any]) -> tuple[str, str]:
        """A commit on top of the base with `params` written to the candidate file (idempotent)."""
        key = json.dumps(params, sort_keys=True)
        if key in self._versions:
            return self._versions[key]
        wt = self.cfg.worktree_root / self.label / name
        wt = workspace.ensure_worktree(self.repo, wt, f"rl/{self.label}/{name}", self.base,
                                       self.cfg.project.protected_branches)
        path = Path(wt) / self.candidate_file
        cur = workspace.git(wt, "rev-parse", "HEAD")
        if not params and cur != self.base:
            workspace.git(wt, "reset", "-q", "--hard", self.base)
        if params:
            want = json.dumps(params, indent=2, sort_keys=True) + "\n"
            if cur == self.base or not path.exists() or path.read_text() != want:
                workspace.git(wt, "reset", "-q", "--hard", self.base)
                path.write_text(want)
                workspace.git(wt, "add", self.candidate_file)
                workspace.git(wt, "-c", "user.name=researchloop", "-c", "user.email=researchloop@localhost",
                              "commit", "-q", "-m", f"hypgraph {self.label}: {name} {params}")
        commit = workspace.git(wt, "rev-parse", "HEAD")
        self._versions[key] = (commit, str(wt))
        return commit, str(wt)

    # ------------------------------------------------------------ measurement
    def spec(self, eid: str, worktree: str, commit: str, params: dict[str, Any]) -> ExperimentSpec:
        b = self.cfg.benchmark
        art = str(self.cfg.state_dir / "artifacts" / eid)
        v = dict(self.cfg.vars)
        v.update(worktree=worktree, repo=str(self.repo), artifact_dir=art, run_id=self.label,
                 state_dir=str(self.cfg.state_dir), metrics_file=str(Path(art) / "metrics.json"))
        res = b.resources.model_copy(update={"gpu_uuids": self.gpu_uuids}) if self.gpu_uuids else b.resources
        return ExperimentSpec(experiment_id=eid, kind=ExperimentKind.BENCHMARK, run_id=self.label, git_commit=commit,
                              worktree=worktree, command=[render(a, v) for a in b.command],
                              working_directory=render(b.working_directory, v),
                              environment={k: render(val, v) for k, val in b.environment.items()},
                              resources=res, timeout_s=b.timeout_s,
                              benchmark_params={**b.params, **self.base_params, **params},
                              expected_metrics=b.expected_metrics, artifact_dir=art)

    def measure(self, eid: str, name: str, params: dict[str, Any],
                reference: dict[str, Any] | None = None) -> dict[str, Any]:
        commit, wt = self.version(name, params)
        spec = self.spec(eid, wt, commit, params)
        try:
            self.ex.submit(spec)
            res = self.ex.wait(eid)
        except SpecRejected as e:
            return {"experiment_id": eid, "value": None, "ok": False, "failure": f"spec rejected: {e}",
                    "commit": commit}
        obj = self.cfg.metrics.objective.name
        m = dict(res.metrics or {})
        if res.peak_vram_mb is not None:
            m["peak_vram_mb"] = res.peak_vram_mb
        val = m.get(obj)
        ok = res.status == ExperimentStatus.SUCCEEDED and isinstance(val, (int, float)) and not isinstance(val, bool)
        failed: list[str] = []
        if ok:
            cons = list(self.cfg.metrics.constraints)
            if self.cfg.metrics.max_peak_vram_mb is not None:
                cons.append(Constraint(metric="peak_vram_mb", op="<=", value=self.cfg.metrics.max_peak_vram_mb))
            failed = [c.metric for c in cons if not check_constraint(c, m, reference or m, res.peak_vram_mb).passed]
        return {"experiment_id": eid, "value": float(val) if ok else None, "ok": ok, "failed_constraints": failed,
                "quality_ok": ok and not failed, "commit": commit, "gpu_uuids": list(res.gpu_uuids or []),
                "elapsed_s": res.elapsed_time, "metrics": {k: v for k, v in m.items() if not isinstance(v, list)},
                "failure": None if ok else (res.failure_reason or res.status.value)}

    def scope(self) -> Scope:
        import hashlib

        wl = hashlib.sha256(json.dumps({"benchmark": self.cfg.benchmark.model_dump(mode="json"),
                                        "base_params": self.base_params,
                                        "metrics": self.cfg.metrics.model_dump(mode="json")},
                                       sort_keys=True, default=str).encode()).hexdigest()[:16]
        return Scope(model_hash=self.base, device_profile=",".join(self.gpu_uuids) if self.gpu_uuids else None,
                     workload_signature=wl)


# ---------------------------------------------------------------------- M4.2 factorial
def run_factorial(runner: BenchRunner, a: dict[str, Any], b: dict[str, Any], *, blocks: int = 3,
                  base_params: dict[str, Any] | None = None, tag: str = "fx") -> dict[str, Any]:
    """a/b: {name, params, ...precheck keys}. Measures `blocks` balanced blocks of the four cells."""
    pre = X.precheck(a, b)
    base = dict(base_params or {})
    cells_params = {"00": base, "10": {**base, **a["params"]}, "01": {**base, **b["params"]},
                    "11": {**base, **a["params"], **b["params"]}}
    if not pre.compatible:
        return {"precheck": pre.model_dump(), "estimate": None, "proposal": X.propose_combination(
            X.InteractionEstimate(a=a["name"], b=b["name"], blocks=0, usable_blocks=0), pre).model_dump()}
    cells: list[X.Cell] = []
    raw: list[dict[str, Any]] = []
    ref: dict[str, Any] | None = None
    devices: set[str] = set()
    for blk in range(blocks):
        for c in X.block_order(blk):
            eid = f"{runner.label}-{tag}-b{blk}-{c}"
            r = runner.measure(eid, f"{tag}-{c}", cells_params[c], reference=ref)
            if c == "00" and r["ok"] and ref is None:
                ref = r["metrics"]
            devices.add(",".join(r.get("gpu_uuids") or []))
            raw.append({"cell": c, "block": blk, **{k: r[k] for k in ("experiment_id", "value", "quality_ok",
                                                                     "failed_constraints", "commit")}})
            cells.append(X.Cell(cell=c, block=blk, value=r["value"], quality_ok=r["quality_ok"],
                                failed_constraints=r["failed_constraints"], experiment_id=eid,
                                scope={"baseline_commit": runner.base, "inputs": json.dumps(
                                    {**runner.cfg.benchmark.params, **runner.base_params}, sort_keys=True),
                                       "device": ",".join(r.get("gpu_uuids") or [])}))
    est = X.estimate(a["name"], b["name"], cells, direction=runner.cfg.metrics.objective.direction,
                     alpha=0.05, equivalence=0.02)
    prop = X.propose_combination(est, pre)
    return {"precheck": pre.model_dump(), "estimate": est.model_dump(), "proposal": prop.model_dump(),
            "cells": raw, "devices": sorted(devices), "cells_params": cells_params}


def record_factorial(store: Any, label: str, runner: BenchRunner, a: dict[str, Any], b: dict[str, Any],
                     out: dict[str, Any]) -> dict[str, Any]:
    gs = GraphStore(store, label)
    pol = HypothesisGraphPolicy(_cfg_on(runner.cfg), gs.load())
    est = X.InteractionEstimate.model_validate(out["estimate"])
    scope = runner.scope()
    if out.get("devices") and len(out["devices"]) == 1 and out["devices"][0]:
        scope = scope.model_copy(update={"device_profile": out["devices"][0]})
    prop = pol.record_factorial(a, b, est, scope, X.Precheck.model_validate(out["precheck"]))
    for c in ("00", "10", "01", "11"):
        commit = next(x["commit"] for x in out["cells"] if x["cell"] == c)
        pol.record_version(commit, runner.base, None, out["cells_params"][c],
                           VersionStatus.BASELINE if c == "00" else
                           (VersionStatus.MERGED if c == "11" else VersionStatus.CANDIDATE), [],
                           measured={"median": est.cell_median.get(c), "pct_vs_00": est.pct_vs_00.get(c)},
                           requires_retest=c == "11")
    with store.tx():
        gs.save(pol.g)
    return {"proposal": prop.model_dump(), "facts": pol.g.facts(scope)}


# ---------------------------------------------------------------------- M4.1 discrimination
def measure_options(runner: BenchRunner, options: list[dict[str, Any]], *, reps: int = 2, tag: str = "dx",
                    base_params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Measure every intervention against the base in paired blocks (base, option) with alternating
    order; y = median paired effect in percent (positive = better). Used both online and for replay."""
    base = dict(base_params or {})
    direction = runner.cfg.metrics.objective.direction
    out: dict[str, Any] = {"observations": {}, "experiments": {}, "raw": []}
    for o in options:
        diffs, eids = [], []
        for rep in range(reps):
            order = ("base", "opt") if rep % 2 == 0 else ("opt", "base")
            vals: dict[str, float | None] = {}
            for arm in order:
                params = base if arm == "base" else {**base, **o["params"]}
                eid = f"{runner.label}-{tag}-{o['option_id']}-r{rep}-{arm}"
                r = runner.measure(eid, f"{tag}-{'base' if arm == 'base' else o['option_id']}", params)
                vals[arm] = r["value"] if r["quality_ok"] else None
                eids.append(eid)
                out["raw"].append({"option": o["option_id"], "rep": rep, "arm": arm, **{
                    k: r[k] for k in ("experiment_id", "value", "quality_ok", "commit")}})
            if vals["base"] and vals["opt"]:
                d = (vals["base"] - vals["opt"]) / vals["base"] * 100 if direction == "minimize" else \
                    (vals["opt"] - vals["base"]) / vals["base"] * 100
                diffs.append(d)
        out["observations"][o["option_id"]] = statistics.median(diffs) if diffs else None
        out["experiments"][o["option_id"]] = eids
    return out


def replay_discrimination(spec: dict[str, Any], observations: dict[str, float | None], strategy: str,
                          budget: float | None = None) -> dict[str, Any]:
    """Run a selection strategy on pre-measured observations (same data for every strategy)."""
    opts = [InterventionOption(option_id=o["option_id"], label=o.get("label", ""), cost=float(o.get("cost", 1.0)),
                               targets=o.get("targets"), isolated=o.get("isolated", True),
                               confounders=o.get("confounders", []),
                               predictions={h: Pred(**p) for h, p in o["predictions"].items()})
            for o in spec["options"]]
    d = Discriminator(spec["hypotheses"], opts, p_other=spec.get("p_other", 0.1), other_sd=spec.get("other_sd", 20.0),
                      support_at=spec.get("support_at", 0.9))
    budget = budget if budget is not None else spec.get("budget", sum(o.cost for o in opts))
    while True:
        nxt, _ = d.next(strategy=strategy, budget_left=budget - d.spent)  # type: ignore[arg-type]
        if nxt is None:
            break
        y = observations.get(nxt.option_id)
        d.observe(nxt.option_id, y if y is not None and math.isfinite(y) else None)
    c = d.conclusion(final=True)
    return {"strategy": strategy, "measured": list(d.done), "cost": d.spent, "conclusion": c.model_dump(),
            "history": d.history, "_disc": d}


def _cfg_on(cfg: Config) -> Any:
    return cfg.hypothesis_graph.model_copy(update={"enabled": True})
