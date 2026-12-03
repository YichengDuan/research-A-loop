"""The real-runtime environment of the evidence controller.

Every measurement is an ordinary Phase 1 experiment (frozen benchmark argv, scheduler, GPU
locks, supervisor, idempotent ids). Lower fidelity only overrides declared benchmark params
(or uses a declared alternative argv) and is never used to ACCEPT.
"""

from __future__ import annotations

import statistics
import time
from typing import TYPE_CHECKING, Any

from researchloop.evidence.actions import FULL, CostVector, DecisionTrace, Observation
from researchloop.evidence.fingerprint import fingerprint, tree_of
from researchloop.experiments.evaluator import check_constraint
from researchloop.config import Constraint
from researchloop.experiments.schema import ExperimentKind, ExperimentStatus
from researchloop.storage.sqlite import dumps, loads

if TYPE_CHECKING:  # pragma: no cover
    from researchloop.core.loop import ResearchLoop


class LoopEnv:
    def __init__(self, loop: "ResearchLoop", run_id: str, it: Any, attempt: int, *,
                 cand: dict[str, Any], ref: dict[str, Any]):
        """cand/ref: {commit, worktree, params}."""
        self.loop, self.run_id, self.it, self.attempt = loop, run_id, it, attempt
        self.cfg = loop.cfg
        self.store = loop.store
        self.arms = {"cand": cand, "ref": ref}
        self.levels = {lv.level: lv for lv in self.cfg.evidence.fidelity.levels}
        r = loop.run(run_id)
        self.baseline_info = loads(r["baseline_info_json"]) or {}
        self._trees: dict[str, str] = {}

    # ------------------------------------------------------------ fingerprints
    def _tree(self, commit: str) -> str:
        if commit not in self._trees:
            self._trees[commit] = tree_of(self.loop.repo, commit)
        return self._trees[commit]

    def arm_params(self, fidelity: int, arm: str) -> dict[str, Any]:
        lv = self.levels.get(fidelity)
        return {**(lv.params if lv else {}), **(self.arms[arm]["params"] or {})}

    def fingerprint(self, fidelity: int, arm: str) -> str:
        a = self.arms[arm]
        return fingerprint(
            tree=self._tree(a["commit"]), params={**self.cfg.benchmark.params, **self.arm_params(fidelity, arm)},
            fidelity=fidelity,
            benchmark={**self.cfg.benchmark.model_dump(mode="json"),
                       "level": self.levels[fidelity].model_dump(mode="json") if fidelity in self.levels else None},
            metrics=self.cfg.metrics.model_dump(mode="json"), environment=self.baseline_info.get("environment"),
            reference=None if arm == "ref" else self.arms["ref"]["commit"])

    # ------------------------------------------------------------ EvidenceEnv
    def measure(self, fidelity: int, arm: str, pair: int, experiment_id: str) -> Observation:
        fp = self.fingerprint(fidelity, arm)
        iid = self.it["iteration_id"]
        prior = self.store.one("SELECT * FROM evidence_observations WHERE run_id=? AND iteration_id=? AND attempt=?"
                               " AND fidelity=? AND arm=? AND pair=?", self.run_id, iid, self.attempt, fidelity,
                               arm, pair)
        reused_from = prior["reused_from"] if prior else None
        if prior is None and fidelity < FULL and self.cfg.evidence.anti_thrash.reuse_identical \
                and self.cfg.evidence.on("anti_thrash"):
            # an identical, successful low-fidelity measurement from earlier in this run is reused
            hit = self.store.one(
                "SELECT experiment_id FROM evidence_observations WHERE run_id=? AND fingerprint=? AND ok=1 "
                "AND reused_from IS NULL AND NOT (iteration_id=? AND attempt=?) ORDER BY created_at LIMIT 1",
                self.run_id, fp, iid, self.attempt)
            if hit is not None:
                reused_from = hit["experiment_id"]
        eid = reused_from or experiment_id
        if reused_from is None:
            a = self.arms[arm]
            lv = self.levels.get(fidelity)
            spec = self.loop._build_spec(self.run_id, experiment_id, ExperimentKind.BENCHMARK, a["worktree"],
                                         a["commit"], iid, self.it["hypothesis_id"], self.arm_params(fidelity, arm),
                                         command=lv.command if lv else None,
                                         timeout_s=lv.timeout_s if lv else None, resources=self.resources())
            res = self.loop._run_experiment(self.run_id, spec)
        else:
            res = self.loop.executor.result(reused_from)
        o = self._to_obs(res, eid, fidelity, arm, pair, reused_from)
        with self.store.tx():
            self.store.execute(
                "INSERT OR IGNORE INTO evidence_observations(run_id, iteration_id, attempt, experiment_id, fidelity,"
                " arm, pair, fingerprint, value, ok, elapsed_s, reused_from, created_at) VALUES"
                " (?,?,?,?,?,?,?,?,?,?,?,?,?)", self.run_id, iid, self.attempt, eid, fidelity, arm, pair, fp,
                o.value, int(o.ok), o.elapsed_s, reused_from, time.time())
        return o

    def same_devices(self, observations: list[Observation]) -> bool:
        """A supplemental test must compare the same devices across all original and new full pairs."""
        count = self.cfg.benchmark.resources.gpus
        if not count:
            return True
        devices = set()
        for o in observations:
            if o.fidelity != FULL:
                continue
            result = self.loop.executor.result(o.experiment_id)
            if result is None or len(set(result.gpu_uuids)) != count:
                return False
            devices.add(tuple(result.gpu_uuids))
        return len(devices) == 1

    def resources(self) -> Any:
        """Benchmark resources, pinned to the baseline's GPU(s) unless the config pins devices itself."""
        req = self.cfg.benchmark.resources
        if self.cfg.evidence.pin_device != "baseline" or req.gpus == 0 or req.gpu_uuids:
            return req
        base = self.loop.executor.result(f"{self.run_id}-baseline")
        if base is None or len(base.gpu_uuids) != req.gpus:
            return req
        return req.model_copy(update={"gpu_uuids": list(base.gpu_uuids)})

    def _to_obs(self, res: Any, eid: str, fidelity: int, arm: str, pair: int, reused_from: str | None) -> Observation:
        obj = self.cfg.metrics.objective.name
        if res is None:
            return Observation(experiment_id=eid, fidelity=fidelity, arm=arm, pair=pair, failure="no result",
                               reused_from=reused_from)
        m = dict(res.metrics)
        if res.peak_vram_mb is not None:
            m["peak_vram_mb"] = res.peak_vram_mb
        val = m.get(obj)
        ok = res.status == ExperimentStatus.SUCCEEDED and isinstance(val, (int, float)) and not isinstance(val, bool)
        failed: list[str] = []
        if ok:
            r = self.loop.run(self.run_id)
            base = loads(r["baseline_metrics_json"])
            cons = list(self.cfg.metrics.constraints)
            if self.cfg.metrics.max_peak_vram_mb is not None:
                cons.append(Constraint(metric="peak_vram_mb", op="<=", value=self.cfg.metrics.max_peak_vram_mb))
            failed = [c.metric for c in cons if not check_constraint(c, m, base, res.peak_vram_mb).passed]
        gpus = len(res.gpu_uuids) or self.cfg.benchmark.resources.gpus
        return Observation(
            experiment_id=eid, fidelity=fidelity, arm=arm, pair=pair, value=float(val) if ok else None, ok=ok,
            constraints_ok=(not failed) if ok else None, failed_constraints=failed,
            failure=None if ok else f"experiment {res.status.value}: {res.failure_reason or 'objective missing'}",
            elapsed_s=res.elapsed_time, gpu_s=(res.elapsed_time or 0.0) * gpus if res.elapsed_time is not None
            else None, reused_from=reused_from)

    def budget_remaining(self) -> dict[str, float | None]:
        b = self.cfg.budget
        r = self.loop.run(self.run_id)
        return {
            "gpu_s": None if b.max_gpu_seconds is None else max(0.0, b.max_gpu_seconds - r["gpu_seconds"]),
            "gpu_s_total": b.max_gpu_seconds,
            "wall_s": None if b.max_wall_seconds is None else max(0.0, b.max_wall_seconds
                                                                  - (time.time() - r["created_at"])),
            "wall_s_total": b.max_wall_seconds,
        }

    def cost_estimate(self, fidelity: int) -> CostVector:
        rows = self.store.all("SELECT elapsed_s FROM evidence_observations WHERE run_id=? AND fidelity=? AND ok=1 "
                              "AND reused_from IS NULL AND elapsed_s IS NOT NULL", self.run_id, fidelity)
        elapsed = [r["elapsed_s"] for r in rows]
        if not elapsed and fidelity == FULL:
            base = self.loop.executor.result(f"{self.run_id}-baseline")
            if base is not None and base.elapsed_time is not None:
                elapsed = [base.elapsed_time]
        gpus = self.cfg.benchmark.resources.gpus
        if elapsed:
            e = statistics.median(elapsed)
            return CostVector(gpu_s=e * gpus, wall_s=e, tokens=0.0, usd=0.0)
        lv = self.levels.get(fidelity)
        prior = lv.cost_prior if lv else self.cfg.evidence.fidelity.full_cost_prior
        return CostVector(gpu_s=prior.gpu_s if gpus else 0.0, wall_s=prior.wall_s, tokens=0.0, usd=0.0)

    def fidelity_pairs(self) -> list[dict[str, Any]]:
        out = []
        for it in self.store.all("SELECT iteration_id, evidence_json FROM iterations WHERE run_id=? AND "
                                 "evidence_json IS NOT NULL AND iteration_id!=? ORDER BY idx", self.run_id,
                                 self.it["iteration_id"]):
            out += pairs_from_outcome(loads(it["evidence_json"]) or {})
        return out

    def noise_pool(self) -> tuple[float, float] | None:
        """Pooled repeated-measurement variance of earlier candidates in this run (see stats.paired_test)."""
        ss = df = 0.0
        for it in self.store.all("SELECT evidence_json FROM iterations WHERE run_id=? AND evidence_json IS NOT NULL"
                                 " AND iteration_id!=?", self.run_id, self.it["iteration_id"]):
            e = loads(it["evidence_json"]) or {}
            p = e.get("paired") or {}
            if e.get("reused_from_iteration") or not p.get("df_own"):
                continue
            ss += p["ss_own"]
            df += p["df_own"]
        return (ss, df) if df else None

    def stored_reference(self) -> float | None:
        """Objective value of the current best as stored (for the unpaired screen of promotion pairing)."""
        r = self.loop.run(self.run_id)
        v = (loads(r["best_metrics_json"]) or {}).get(self.cfg.metrics.objective.name)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    def screen_errors(self) -> list[float]:
        out = []
        for it in self.store.all("SELECT evidence_json FROM iterations WHERE run_id=? AND evidence_json IS NOT NULL"
                                 " AND iteration_id!=?", self.run_id, self.it["iteration_id"]):
            e = loads(it["evidence_json"]) or {}
            pm = (e.get("paired") or {}).get("mean")
            if e.get("screen_diff") is not None and pm is not None and not e.get("reused_from_iteration"):
                out.append(e["screen_diff"] - pm)
        return out

    def iteration_overhead(self) -> CostVector:
        """Mean agent cost of one iteration so far in this run (unknown components stay unknown)."""
        rows = self.store.all("SELECT iteration_id, usage_json FROM agent_tasks WHERE run_id=? AND iteration_id "
                              "IS NOT NULL AND role!='reviewer'", self.run_id)
        if not rows:
            return CostVector(tokens=None, usd=None)
        tok: dict[str, float] = {}
        usd: dict[str, float] = {}
        tok_unknown = usd_unknown = False
        for r in rows:
            u = loads(r["usage_json"]) or {}
            if u.get("input_tokens") is None and u.get("output_tokens") is None:
                tok_unknown = True
            tok[r["iteration_id"]] = tok.get(r["iteration_id"], 0.0) + (u.get("input_tokens") or 0) + (
                u.get("output_tokens") or 0)
            if u.get("cost_usd") is None:
                usd_unknown = True
            usd[r["iteration_id"]] = usd.get(r["iteration_id"], 0.0) + (u.get("cost_usd") or 0.0)
        n = len(tok)
        return CostVector(gpu_s=0.0, wall_s=None, tokens=None if tok_unknown else sum(tok.values()) / n,
                          usd=None if usd_unknown else sum(usd.values()) / n)

    def planned_trace(self, step: int) -> DecisionTrace | None:
        row = self.store.one("SELECT trace_json FROM decision_traces WHERE run_id=? AND iteration_id=? "
                             "AND attempt=? AND point='evidence' AND step=?",
                             self.run_id, self.it["iteration_id"], self.attempt, step)
        return DecisionTrace.model_validate_json(row["trace_json"]) if row else None

    def record_trace(self, trace: DecisionTrace) -> None:
        record_trace(self.store, trace)

    # ------------------------------------------------------------ Phase 3 hardware model (optional)
    def _hw(self) -> Any:
        if not hasattr(self, "_hw_prior"):
            hc = self.cfg.evidence.hardware_model
            self._hw_prior = None
            self._hw_cache: dict[int, Any] = {}
            if hc.enabled and hc.model_path:
                from researchloop.hwmodel.prior import HardwarePrior

                self._hw_prior = HardwarePrior(self.cfg, self.store, self.run_id, self.cfg.resolve(hc.model_path))
        return self._hw_prior

    def hardware_prediction(self, fidelity: int) -> dict[str, Any] | None:
        hp = self._hw()
        if hp is None:
            return None
        if fidelity not in self._hw_cache:
            base = dict(self.cfg.benchmark.params)
            res = self.resources()
            dev = (res.gpu_uuids or [None])[0] if getattr(res, "gpu_uuids", None) else None
            if dev is None:
                b = self.loop.executor.result(f"{self.run_id}-baseline")
                dev = (b.gpu_uuids or [None])[0] if b is not None else None
            self._hw_cache[fidelity] = hp.predict({**base, **self.arm_params(fidelity, "ref")},
                                                  {**base, **self.arm_params(fidelity, "cand")}, dev,
                                                  iteration_id=self.it["iteration_id"], attempt=self.attempt,
                                                  fidelity=fidelity)
        return self._hw_cache[fidelity]

    def hardware_checks(self) -> list[dict[str, Any]]:
        hp = self._hw()
        return [] if hp is None else hp.checks(self.it["iteration_id"])


def pairs_from_outcome(ev: dict[str, Any]) -> list[dict[str, Any]]:
    if ev.get("reused_from_iteration"):
        return []  # the original iteration already contributed this pair
    full = (ev.get("paired") or {}).get("mean")
    if full is None:
        full = ev.get("screen_diff")  # unconfirmed promotion-pairing screen (noisier, but not selected)
    out = []
    if full is None:
        return out
    for k, low in (ev.get("low_diffs") or {}).items():
        pred = ev.get("predicted_full")
        out.append({"category": ev.get("category"), "level": int(k[1:]), "low": low, "full": full,
                    "predicted": pred if pred and pred.get("level") == int(k[1:]) else None,
                    "audit": ev.get("audit", False)})
    return out


def record_trace(store: Any, trace: DecisionTrace) -> None:
    with store.tx():
        store.execute("INSERT OR REPLACE INTO decision_traces(run_id, iteration_id, attempt, point, step, policy,"
                      " chosen, trace_json, created_at) VALUES (?,?,?,?,?,?,?,?,?)", trace.run_id,
                      trace.iteration_id or "", trace.attempt, trace.point, trace.step, trace.policy,
                      trace.chosen.label(), trace.model_dump_json(), time.time())


def diff_stats(repo: Any, a: str, b: str, risky: list[str]) -> dict[str, Any]:
    from researchloop.core import workspace

    lines = 0
    for ln in workspace.git(repo, "diff", "--numstat", a, b).splitlines():
        parts = ln.split("\t")
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            lines += int(parts[0]) + int(parts[1])
    files = workspace.changed_files(repo, a, b)
    return {"lines": lines, "files": len(files),
            "risky_files": workspace.protected_violations(files, risky) if risky else []}


__all__ = ["LoopEnv", "record_trace", "diff_stats", "pairs_from_outcome", "dumps"]
