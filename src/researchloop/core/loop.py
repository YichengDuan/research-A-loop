"""The research loop: an explicit, persisted, budgeted state machine.

Each handler does its work idempotently and then commits the next state together with its
results in one transaction. A crash at any point resumes from the last committed state:
agent tasks are recovered (not re-dispatched blindly) and experiments are reconciled by id
(never re-launched blindly).
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from typing import Any

import psutil

from researchloop.adapters.base import HarnessAdapter
from researchloop.config import Config, render
from researchloop.core import policy, workspace
from researchloop.core.agents import AgentGateway
from researchloop.core.state import (
    ConfirmationReview,
    Control,
    Decision,
    DecisionProposal,
    Hypothesis,
    ImplementationReport,
    GraphHypothesis,
    LoopState,
    ReviewReport,
    RunStatus,
)
from researchloop.evidence.hooks import EvidenceHooks
from researchloop.evidence.policy import build_policy
from researchloop.hypgraph.hooks import GraphHooks
from researchloop.memory.hooks import MemoryHooks
from researchloop.experiments.evaluator import Evaluation, evaluate
from researchloop.experiments.schema import (
    ExperimentKind,
    ExperimentResult,
    ExperimentSpec,
    ExperimentStatus,
)
from researchloop.scheduler.queue import ExecutorBase
from researchloop.scheduler.runner import SpecRejected, process_alive
from researchloop.storage.sqlite import Store, dumps, loads

log = logging.getLogger("researchloop.loop")


class LoopError(RuntimeError):
    pass


class DriverConflict(LoopError):
    pass


def new_run_id(project: str) -> str:
    return f"{project}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"


class ResearchLoop(EvidenceHooks, GraphHooks, MemoryHooks):
    def __init__(self, cfg: Config, store: Store, adapters: dict[str, HarnessAdapter], executor: ExecutorBase):
        self.cfg, self.store, self.executor = cfg, store, executor
        self.agents = AgentGateway(cfg, store, adapters)
        self.repo = cfg.repo_path
        self.policy = build_policy(cfg.evidence)  # Phase 2 evidence policy (linear_v1 = Phase 1 behaviour)

    # ================================================================ run lifecycle
    @classmethod
    def create_run(cls, cfg: Config, store: Store, goal: str | None = None, run_id: str | None = None) -> str:
        run_id = run_id or new_run_id(cfg.project.name)
        now = time.time()
        with store.tx():
            store.execute(
                "INSERT INTO runs(run_id, project, status, state, config_json, config_hash, goal, created_at, updated_at)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                run_id, cfg.project.name, RunStatus.RUNNING.value, LoopState.INITIALIZE.value,
                dumps(cfg.snapshot()), cfg.content_hash(), goal or cfg.research.goal, now, now)
            store.event("run_created", run_id, config_hash=cfg.content_hash())
        return run_id

    def run(self, run_id: str) -> sqlite3_row_like:
        return self.store.one("SELECT * FROM runs WHERE run_id=?", run_id)

    def _claim_driver(self, run_id: str) -> None:
        me = os.getpid()
        ctime = psutil.Process(me).create_time()
        with self.store.tx():
            r = self.run(run_id)
            if r is None:
                raise LoopError(f"unknown run {run_id}")
            if r["driver_pid"] and r["driver_pid"] != me and process_alive(r["driver_pid"], r["driver_ctime"]):
                raise DriverConflict(f"run {run_id} is already being driven by pid {r['driver_pid']}")
            self.store.update("runs", "run_id", run_id, driver_pid=me, driver_ctime=ctime)
            if r["driver_pid"] and r["driver_pid"] != me:
                self.store.event("run_recovered", run_id, previous_driver=r["driver_pid"], state=r["state"])

    def _release_driver(self, run_id: str) -> None:
        with self.store.tx():
            r = self.run(run_id)
            if r and r["driver_pid"] == os.getpid():
                self.store.update("runs", "run_id", run_id, driver_pid=None, driver_ctime=None)

    def drive(self, run_id: str, max_steps: int | None = None) -> str:
        """Advance the run until it stops, pauses or needs a human. Returns the final status."""
        self._claim_driver(run_id)
        try:
            self.executor.recover()
            r = self.run(run_id)
            if RunStatus(r["status"]) in (RunStatus.STOPPED, RunStatus.FAILED):
                return r["status"]
            if r["status"] != RunStatus.RUNNING.value:
                with self.store.tx():
                    # resuming clears a pending pause, but never a pending stop
                    ctl = "stop" if r["control"] == Control.STOP.value else "none"
                    self.store.update("runs", "run_id", run_id, status=RunStatus.RUNNING.value, control=ctl,
                                      stop_reason=None)
                    self.store.event("run_resumed", run_id, state=r["state"])
            steps = 0
            while True:
                r = self.run(run_id)
                state = LoopState(r["state"])
                if r["status"] != RunStatus.RUNNING.value:
                    return r["status"]
                ctl = Control(r["control"])
                if ctl == Control.STOP and state != LoopState.STOP:
                    self._goto(run_id, LoopState.STOP, stop_reason="stopped by user")
                    continue
                if ctl == Control.PAUSE:
                    with self.store.tx():
                        self.store.update("runs", "run_id", run_id, status=RunStatus.PAUSED.value, control="none")
                        self.store.event("run_paused", run_id, state=state.value)
                    return RunStatus.PAUSED.value
                if state == LoopState.STOP:
                    self._handle_stop(run_id)
                    return self.run(run_id)["status"]
                if max_steps is not None and steps >= max_steps:
                    return RunStatus.RUNNING.value
                handler = getattr(self, f"_h_{state.value.lower()}")
                try:
                    handler(run_id)
                except DriverConflict:
                    raise
                except Exception as e:
                    log.exception("handler %s failed", state)
                    with self.store.tx():
                        self.store.update("runs", "run_id", run_id, status=RunStatus.FAILED.value,
                                          stop_reason=f"runtime error in {state.value}: {type(e).__name__}: {e}")
                        self.store.event("run_failed", run_id, state=state.value, error=str(e))
                    return RunStatus.FAILED.value
                steps += 1
        finally:
            self._release_driver(run_id)

    # ================================================================ helpers
    def _goto(self, run_id: str, state: LoopState, iteration_id: str | None = None, **run_fields: Any) -> None:
        with self.store.tx():
            self.store.update("runs", "run_id", run_id, state=state.value, **run_fields)
            if iteration_id:
                self.store.update("iterations", "iteration_id", iteration_id, state=state.value)
            self.store.event("state", run_id, iteration_id, state=state.value)

    def _block(self, run_id: str, reason: str) -> None:
        """Pause for a human without consuming the step (resume re-runs it)."""
        with self.store.tx():
            self.store.update("runs", "run_id", run_id, status=RunStatus.NEEDS_HUMAN.value,
                              stop_reason=f"blocked: {reason}")
            self.store.event("run_blocked", run_id, reason=reason)

    def _iter(self, run_id: str) -> Any:
        r = self.run(run_id)
        return self.store.one("SELECT * FROM iterations WHERE run_id=? AND idx=?", run_id, r["current_iteration"])

    def _control_stop(self, run_id: str) -> bool:
        return self.run(run_id)["control"] == Control.STOP.value

    def _template_vars(self, run_id: str, worktree: str, artifact_dir: str) -> dict[str, str]:
        v = dict(self.cfg.vars)
        v.update(worktree=worktree, repo=str(self.repo), artifact_dir=artifact_dir, run_id=run_id,
                 state_dir=str(self.cfg.state_dir), metrics_file=os.path.join(artifact_dir, "metrics.json"))
        return v

    def _completed_iterations(self, run_id: str) -> int:
        return self.store.one("SELECT COUNT(*) AS n FROM iterations WHERE run_id=? AND decision IS NOT NULL",
                              run_id)["n"]

    def _history(self, run_id: str, window: int) -> list[dict[str, Any]]:
        rows = self.store.all("SELECT * FROM iterations WHERE run_id=? AND decision IS NOT NULL ORDER BY idx DESC "
                              "LIMIT ?", run_id, window)
        out = []
        for it in reversed(rows):
            h = self.store.one("SELECT body_json FROM hypotheses WHERE run_id=? AND hypothesis_id=?",
                               run_id, it["hypothesis_id"]) if it["hypothesis_id"] else None
            ev = loads(it["evaluation_json"]) or {}
            out.append({"iteration": it["idx"], "hypothesis": (loads(h["body_json"]) if h else {}).get("proposed_change"),
                        "tunable_params": loads(it["tunable_params_json"]), "decision": it["decision"],
                        "evaluation": ev.get("summary"), "rationale": it["decision_rationale"]})
        return out

    def _base_context(self, run_id: str, role: str) -> dict[str, Any]:
        r = self.run(run_id)
        rc = self.agents.role_cfg(role)
        context = self.cfg.research.context
        language = self.store.one("SELECT payload_json FROM events WHERE run_id=? AND type='reporting_language' "
                                  "ORDER BY id DESC LIMIT 1", run_id)
        if language:
            name = loads(language["payload_json"])["language"]
            context += (f"\nOperator update overriding all earlier language preferences. Write all explanations, "
                        f"hypotheses, reviews, commit messages and logs in {name}. Preserve schema keys and enums.")
        return {
            "goal": r["goal"], "research_context": context,
            "objective": self.cfg.metrics.objective.model_dump(),
            "constraints": [c.model_dump() for c in self.cfg.metrics.constraints],
            "tunable_params": self.cfg.benchmark.tunable_params,
            "baseline_commit": r["baseline_commit"], "baseline_metrics": loads(r["baseline_metrics_json"]),
            "best_commit": r["best_commit"], "best_metrics": loads(r["best_metrics_json"]),
            "history": self._history(run_id, rc.history_window),
            "protected_paths": self.cfg.security.protected_paths,
            "allowed_decisions": [d.value for d in Decision],
        }

    def _validate_params(self, params: dict[str, Any]) -> dict[str, Any]:
        decl = self.cfg.benchmark.tunable_params
        out = {}
        for k, v in params.items():
            if k not in decl:
                raise ValueError(f"tunable param {k!r} is not declared in benchmark.tunable_params")
            d = decl[k]
            t = d.get("type")
            casts = {"int": int, "float": float, "str": str, "bool": bool}
            if t in casts:
                if t == "int" and (isinstance(v, bool) or not isinstance(v, int)):
                    raise ValueError(f"{k} must be int")
                if t == "float" and (isinstance(v, bool) or not isinstance(v, (int, float))):
                    raise ValueError(f"{k} must be a number")
                if t == "bool" and not isinstance(v, bool):
                    raise ValueError(f"{k} must be bool")
                if t == "str" and not isinstance(v, str):
                    raise ValueError(f"{k} must be str")
            if "choices" in d and v not in d["choices"]:
                raise ValueError(f"{k}={v!r} not in {d['choices']}")
            if "min" in d and v < d["min"]:
                raise ValueError(f"{k}={v} < min {d['min']}")
            if "max" in d and v > d["max"]:
                raise ValueError(f"{k}={v} > max {d['max']}")
            out[k] = v
        return out

    def _build_spec(self, run_id: str, experiment_id: str, kind: ExperimentKind, worktree: str,
                    commit: str | None, iteration_id: str | None, hypothesis_id: str | None,
                    params: dict[str, Any], command: list[str] | None = None, workdir: str | None = None,
                    timeout_s: float | None = None, resources: Any = None) -> ExperimentSpec:
        b = self.cfg.benchmark
        art = str(self.cfg.state_dir / "artifacts" / experiment_id)
        v = self._template_vars(run_id, worktree, art)
        return ExperimentSpec(
            experiment_id=experiment_id, kind=kind, run_id=run_id, iteration_id=iteration_id,
            hypothesis_id=hypothesis_id, git_commit=commit, worktree=worktree,
            command=[render(a, v) for a in (command or b.command)],
            working_directory=render(workdir or b.working_directory, v),
            environment={k: render(val, v) for k, val in b.environment.items()},
            resources=resources if resources is not None else b.resources,
            timeout_s=timeout_s or b.timeout_s,
            benchmark_params={**b.params, **params},
            expected_metrics=b.expected_metrics if kind != ExperimentKind.VALIDATION else [],
            artifact_dir=art,
        )

    def _run_experiment(self, run_id: str, spec: ExperimentSpec) -> ExperimentResult:
        try:
            self.executor.submit(spec)
        except SpecRejected as e:
            return ExperimentResult(experiment_id=spec.experiment_id, status=ExperimentStatus.FAILED,
                                    failure_reason=f"spec rejected: {e}")
        return self.executor.wait(spec.experiment_id, should_abort=lambda: self._control_stop(run_id))

    # ================================================================ state handlers
    def _h_initialize(self, run_id: str) -> None:
        r = self.run(run_id)
        if not (self.repo / ".git").exists():
            raise LoopError(f"{self.repo} is not a git repository")
        if not workspace.is_clean(self.repo) and self.cfg.project.base_ref == "HEAD":
            self.store.event("warning", run_id, message="repository has uncommitted changes; baseline uses HEAD")
        commit = r["baseline_commit"] or workspace.rev_parse(self.repo, self.cfg.project.base_ref)
        workspace.tag(self.repo, f"rl/{run_id}/baseline", commit)
        frozen = {}
        for f in self.cfg.benchmark.frozen_files:
            p = self.cfg.resolve(f) if os.path.isabs(f) else self.repo / f
            frozen[f] = workspace.sha256_file(p)
        info = {"commit": commit, "config_hash": r["config_hash"], "frozen_files": frozen,
                "environment": workspace.environment_info(), "benchmark": self.cfg.benchmark.model_dump(mode="json"),
                "metrics": self.cfg.metrics.model_dump(mode="json"), "frozen_at": time.time()}
        self._goto(run_id, LoopState.BASELINE, baseline_commit=commit, baseline_info_json=dumps(info))

    def _h_baseline(self, run_id: str) -> None:
        r = self.run(run_id)
        commit = r["baseline_commit"]
        wt = workspace.ensure_worktree(self.repo, self.cfg.worktree_root / run_id / "baseline",
                                       f"rl/{run_id}/baseline", commit, self.cfg.project.protected_branches)
        defaults = {k: d["default"] for k, d in self.cfg.benchmark.tunable_params.items() if "default" in d}
        spec = self._build_spec(run_id, f"{run_id}-baseline", ExperimentKind.BASELINE, str(wt), commit, None, None,
                                defaults)
        res = self._run_experiment(run_id, spec)
        if res.status != ExperimentStatus.SUCCEEDED:
            self._goto(run_id, LoopState.STOP, stop_reason=f"baseline experiment {res.status.value}: "
                                                           f"{res.failure_reason}")
            return
        m = dict(res.metrics)
        if res.peak_vram_mb is not None:
            m["peak_vram_mb"] = res.peak_vram_mb
        if self.cfg.metrics.objective.name not in m:
            self._goto(run_id, LoopState.STOP, stop_reason=f"baseline did not report objective "
                                                           f"'{self.cfg.metrics.objective.name}'")
            return
        with self.store.tx():
            self.store.update("runs", "run_id", run_id, baseline_metrics_json=dumps(m), best_commit=commit,
                              best_metrics_json=dumps(m), best_iteration=0)
            self.store.event("baseline_frozen", run_id, commit=commit, metrics=m)
        self._new_iteration(run_id, mode="new")

    def _new_iteration(self, run_id: str, mode: str, revise_of: Any = None) -> None:
        r = self.run(run_id)
        idx = r["current_iteration"] + 1
        iid = f"{run_id}-it{idx}"
        if mode == "revise" and revise_of is not None:
            parent = revise_of["candidate_commit"] or revise_of["parent_commit"]
        else:
            parent = r["best_commit"]
        now = time.time()
        next_state = LoopState.IMPLEMENT if mode == "revise" else LoopState.HYPOTHESIZE
        with self.store.tx():
            self.store.execute(
                "INSERT OR IGNORE INTO iterations(iteration_id, run_id, idx, state, mode, parent_commit, branch,"
                " worktree, hypothesis_id, tunable_params_json, next_direction, created_at, updated_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                iid, run_id, idx, next_state.value, mode, parent, f"rl/{run_id}/it{idx}",
                str(self.cfg.worktree_root / run_id / f"it{idx}"),
                revise_of["hypothesis_id"] if (mode == "revise" and revise_of is not None) else None,
                revise_of["tunable_params_json"] if (mode == "revise" and revise_of is not None) else None,
                revise_of["next_direction"] if revise_of is not None else None, now, now)
            self.store.update("runs", "run_id", run_id, current_iteration=idx, state=next_state.value)
            self.store.event("iteration_started", run_id, iid, idx=idx, mode=mode, parent_commit=parent)

    def _exploration_hint(self, run_id: str) -> dict[str, Any] | None:
        limit = self.cfg.budget.no_progress_iterations
        if not self.cfg.research.diversify_before_stop or not limit:
            return None
        if self.run(run_id)["no_progress_count"] != limit - 1:
            return None
        # Cover the whole run even when the role's history window is short. A proposed
        # value that never reached measurement is still available for exploration.
        rows = self.store.all(
            "SELECT tunable_params_json FROM iterations i WHERE i.run_id=? AND EXISTS "
            "(SELECT 1 FROM experiments e WHERE e.iteration_id=i.iteration_id AND e.kind='benchmark' "
            "AND e.status='succeeded' AND json_extract(e.spec_json, '$.git_commit')=i.candidate_commit)", run_id)
        if not rows:
            return None
        measured = [loads(row["tunable_params_json"]) or {} for row in rows]
        remaining = {}
        for name, spec in self.cfg.benchmark.tunable_params.items():
            values = [p[name] for p in measured if name in p]
            unseen = [v for v in spec.get("choices") or [] if v not in values]
            if unseen:
                remaining[name] = unseen[:8]
        return {
            "reason": "One more non-improving iteration reaches the patience limit.",
            "instruction": ("Prefer a different plausible mechanism over another nearby variation. "
                            "When switching algorithms, choose interacting settings jointly for the new regime. "
                            "Respect prior failures, correctness constraints and explicit direction. "
                            "Explain why this alternative could win. Novelty alone is insufficient."),
            "coverage": "Examples absent from recorded candidate parameters. Baseline defaults may appear.",
            "untried_values": remaining,
        }

    def _h_hypothesize(self, run_id: str) -> None:
        it = self._iter(run_id)
        ctx = self._base_context(run_id, "coordinator")
        ctx.update(iteration_index=it["idx"], mode=it["mode"], direction_hint=it["next_direction"])
        hint = self._exploration_hint(run_id)
        if hint:
            ctx["exploration"] = hint
        graph_ctx = self._hg_context(run_id, it)  # Phase 4 (None when disabled)
        if graph_ctx is not None:
            ctx["hypothesis_graph"] = graph_ctx
        mem_ctx = self._mem_context(run_id, it)  # Phase 5 (None when disabled)
        if mem_ctx is not None:
            ctx["research_memory"] = mem_ctx
        res = self.agents.run(run_id, it["iteration_id"], "coordinator", "hypothesize",
                              f"{it['iteration_id']}:hypothesize", ctx, cwd=str(self.repo),
                              contract=GraphHypothesis if graph_ctx is not None else None)
        if res.blocked:
            return self._block(run_id, res.error or "harness blocked")
        if not res.ok:
            self._auto_decide(run_id, it, Decision.REJECT, f"coordinator failed to produce a hypothesis: {res.error}",
                              failure=True)
            return
        h: Hypothesis = res.output  # type: ignore[assignment]
        try:
            params = self._validate_params(h.tunable_params)
        except ValueError as e:
            self._auto_decide(run_id, it, Decision.REJECT, f"invalid tunable params: {e}", failure=True)
            return
        hid = h.hypothesis_id
        if self.store.one("SELECT 1 FROM hypotheses WHERE run_id=? AND hypothesis_id=? AND iteration_id!=?",
                          run_id, hid, it["iteration_id"]):
            hid = f"{hid}-it{it['idx']}"
        dup = self._hg_on_hypothesis(run_id, it, h, hid, params)  # Phase 4 (None when disabled)
        with self.store.tx():
            body = h.model_copy(update={"hypothesis_id": hid}).model_dump()
            self.store.execute("INSERT OR REPLACE INTO hypotheses(run_id, hypothesis_id, iteration_id, body_json, "
                               "created_at) VALUES (?,?,?,?,?)", run_id, hid, it["iteration_id"], dumps(body),
                               time.time())
            self.store.update("iterations", "iteration_id", it["iteration_id"], hypothesis_id=hid,
                              tunable_params_json=dumps(params), state=LoopState.IMPLEMENT.value)
            self.store.update("runs", "run_id", run_id, state=LoopState.IMPLEMENT.value)
            self.store.event("hypothesis", run_id, it["iteration_id"], hypothesis_id=hid, change=h.proposed_change)
        if dup is not None:
            self._auto_decide(run_id, self._iter(run_id), Decision.REJECT,
                              f"hypothesis graph: intervention already {dup['status']} in this scope "
                              f"({dup['iteration_id']}, evidence {', '.join(dup['evidence_ids'])}); not re-measured",
                              failure=False)

    def _fast_path_implement(self, run_id: str, it: Any, wt: Any) -> bool:
        """Deterministically materialize `benchmark.param_file` and commit without invoking an Engineer agent."""
        from pathlib import Path

        param_file = self.cfg.benchmark.param_file
        if not param_file or it["mode"] == "revise":
            return False
        params = loads(it["tunable_params_json"]) or {}
        if not params:
            return False
        pf = Path(param_file)
        if pf.is_absolute() or ".." in pf.parts:
            return False
        if workspace.protected_violations([param_file], self.cfg.security.protected_paths):
            return False
        target = wt / param_file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(params, indent=2, sort_keys=True) + "\n")
        if workspace.is_clean(wt):
            self._auto_decide(run_id, it, Decision.REJECT,
                              f"fast-path: {param_file} unchanged from parent commit", failure=False)
            return True
        workspace.git(wt, "add", param_file)
        workspace.git(wt, "-c", "user.name=researchloop", "-c", "user.email=researchloop@localhost",
                      "commit", "-qm", f"Apply tunable_params for {it['hypothesis_id']}")
        sha = workspace.git(wt, "rev-parse", "HEAD")
        rep = ImplementationReport(status="implemented", commit=sha,
                                   summary=f"fast-path wrote {param_file}", tunable_params=params)
        problem = self._check_commit(wt, it, rep)
        if problem:
            self._auto_decide(run_id, it, Decision.REJECT, problem, failure=True)
            return True
        with self.store.tx():
            self.store.update("iterations", "iteration_id", it["iteration_id"], candidate_commit=rep.commit,
                              tunable_params_json=dumps(params), state=LoopState.VALIDATE.value)
            self.store.update("runs", "run_id", run_id, state=LoopState.VALIDATE.value)
            self.store.event("implemented", run_id, it["iteration_id"], commit=rep.commit,
                             summary=rep.summary, fast_path=True)
        return True

    def _h_implement(self, run_id: str) -> None:
        it = self._iter(run_id)
        wt = workspace.ensure_worktree(self.repo, it["worktree"], it["branch"], it["parent_commit"],
                                       self.cfg.project.protected_branches)
        if self._fast_path_implement(run_id, it, wt):
            return
        hyp = self.store.one("SELECT body_json FROM hypotheses WHERE run_id=? AND hypothesis_id=?",
                             run_id, it["hypothesis_id"])
        ctx = self._base_context(run_id, "engineer")
        ctx.update(iteration_index=it["idx"], mode=it["mode"], hypothesis=loads(hyp["body_json"]) if hyp else None,
                   worktree=str(wt), branch=it["branch"], parent_commit=it["parent_commit"],
                   revise_feedback=it["next_direction"] if it["mode"] == "revise" else None,
                   validation_commands=[c.model_dump() for c in self.cfg.validation.commands])
        res = self.agents.run(run_id, it["iteration_id"], "engineer", "implement",
                              f"{it['iteration_id']}:implement", ctx, cwd=str(wt))
        if res.blocked:
            return self._block(run_id, res.error or "harness blocked")
        if not res.ok:
            self._auto_decide(run_id, it, Decision.REJECT, f"engineer task failed: {res.error}", failure=True)
            return
        rep: ImplementationReport = res.output  # type: ignore[assignment]
        problem = self._check_commit(wt, it, rep)
        if problem:
            self._auto_decide(run_id, it, Decision.REJECT, problem, failure=True)
            return
        params = loads(it["tunable_params_json"]) or {}
        if rep.tunable_params:
            try:
                params = {**params, **self._validate_params(rep.tunable_params)}
            except ValueError as e:
                self._auto_decide(run_id, it, Decision.REJECT, f"invalid tunable params from engineer: {e}",
                                  failure=True)
                return
        with self.store.tx():
            self.store.update("iterations", "iteration_id", it["iteration_id"], candidate_commit=rep.commit,
                              tunable_params_json=dumps(params), state=LoopState.VALIDATE.value)
            self.store.update("runs", "run_id", run_id, state=LoopState.VALIDATE.value)
            self.store.event("implemented", run_id, it["iteration_id"], commit=rep.commit, summary=rep.summary)

    def _check_commit(self, wt: Any, it: Any, rep: ImplementationReport) -> str | None:
        if rep.status != "implemented" or not rep.commit:
            return f"engineer reported '{rep.status}': {rep.failure_reason or rep.summary}"
        if not workspace.commit_exists(self.repo, rep.commit):
            return f"reported commit {rep.commit} does not exist"
        head = workspace.git(wt, "rev-parse", "HEAD")
        sha = workspace.rev_parse(self.repo, rep.commit)
        if head != sha:
            return f"reported commit {sha[:12]} is not the worktree HEAD {head[:12]}"
        if sha == it["parent_commit"]:
            return "no new commit was created"
        if not workspace.is_ancestor(self.repo, it["parent_commit"], sha):
            return "candidate commit does not descend from the iteration's parent commit"
        if not workspace.is_clean(wt):
            return "worktree has uncommitted changes; results would not be reproducible from the commit"
        branch = workspace.git(wt, "rev-parse", "--abbrev-ref", "HEAD")
        if branch in self.cfg.project.protected_branches:
            return f"candidate is on protected branch {branch}"
        return None

    def _h_validate(self, run_id: str) -> None:
        it = self._iter(run_id)
        r = self.run(run_id)
        report: dict[str, Any] = {"checks": []}

        def fail(reason: str) -> None:
            report["passed"] = False
            report["reason"] = reason
            with self.store.tx():
                self.store.update("iterations", "iteration_id", it["iteration_id"], validation_json=dumps(report))
            self._auto_decide(run_id, it, Decision.REJECT, f"validation failed: {reason}", failure=True)

        cand = it["candidate_commit"]
        if self.cfg.validation.check_protected_paths and self.cfg.security.protected_paths:
            files = workspace.changed_files(self.repo, r["baseline_commit"], cand)
            bad = workspace.protected_violations(files, self.cfg.security.protected_paths)
            report["checks"].append({"name": "protected_paths", "passed": not bad, "violations": bad})
            if bad:
                self.store.event("protected_path_violation", run_id, it["iteration_id"], files=bad)
                return fail(f"candidate modifies protected paths {bad}")
        info = loads(r["baseline_info_json"]) or {}
        for f, h in (info.get("frozen_files") or {}).items():
            p = self.cfg.resolve(f) if os.path.isabs(f) else self.repo / f
            ok = p.exists() and workspace.sha256_file(p) == h
            report["checks"].append({"name": f"frozen:{f}", "passed": ok})
            if not ok:
                return fail(f"frozen file changed since baseline: {f}")
        req = self.cfg.benchmark.resources
        unsat = getattr(self.executor, "unsatisfiable", None)
        if unsat is not None:
            probe = self._build_spec(run_id, f"{it['iteration_id']}-probe", ExperimentKind.BENCHMARK, it["worktree"],
                                     cand, it["iteration_id"], it["hypothesis_id"], {}, resources=req)
            reason = unsat(probe)
            report["checks"].append({"name": "resources", "passed": reason is None, "reason": reason})
            if reason:
                return fail(f"resources: {reason}")
        for vc in self.cfg.validation.commands:
            eid = f"{it['iteration_id']}-val-{vc.name}"
            spec = self._build_spec(run_id, eid, ExperimentKind.VALIDATION, it["worktree"], cand, it["iteration_id"],
                                    it["hypothesis_id"], loads(it["tunable_params_json"]) or {}, command=vc.command,
                                    workdir=vc.working_directory, timeout_s=vc.timeout_s, resources=vc.resources)
            res = self._run_experiment(run_id, spec)
            ok = res.status == ExperimentStatus.SUCCEEDED
            report["checks"].append({"name": vc.name, "passed": ok, "status": res.status.value,
                                     "reason": res.failure_reason, "stderr": res.stderr_path})
            if not ok:
                return fail(f"{vc.name}: {res.status.value} {res.failure_reason or ''}")
        report["passed"] = True
        with self.store.tx():
            self.store.update("iterations", "iteration_id", it["iteration_id"], validation_json=dumps(report),
                              state=LoopState.QUEUE_EXPERIMENT.value)
            self.store.update("runs", "run_id", run_id, state=LoopState.QUEUE_EXPERIMENT.value)

    def _exp_id(self, it: Any) -> str:
        return f"{it['iteration_id']}-r{it['experiment_attempt']}"

    def _h_queue_experiment(self, run_id: str) -> None:
        it = self._iter(run_id)
        if self.adaptive:  # the evidence controller submits its own (idempotent) experiments in EXECUTE
            self._goto(run_id, LoopState.EXECUTE, it["iteration_id"])
            return
        spec = self._build_spec(run_id, self._exp_id(it), ExperimentKind.BENCHMARK, it["worktree"],
                                it["candidate_commit"], it["iteration_id"], it["hypothesis_id"],
                                loads(it["tunable_params_json"]) or {})
        try:
            self.executor.submit(spec)
        except SpecRejected as e:
            self._auto_decide(run_id, it, Decision.REJECT, f"experiment spec rejected: {e}", failure=True)
            return
        self._goto(run_id, LoopState.EXECUTE, it["iteration_id"])

    def _h_execute(self, run_id: str) -> None:
        it = self._iter(run_id)
        if self.adaptive:
            self._ev_execute(run_id, it)
            return
        res = self.executor.wait(self._exp_id(it), should_abort=lambda: self._control_stop(run_id))
        self._ev_linear_trace(run_id, it, res)
        self._goto(run_id, LoopState.EVALUATE, it["iteration_id"])

    def _h_evaluate(self, run_id: str) -> None:
        it = self._iter(run_id)
        if self.adaptive:
            self._ev_evaluate(run_id, it)
            return
        r = self.run(run_id)
        res = self.executor.result(self._exp_id(it))
        if res is None:
            raise LoopError("EVALUATE without an experiment result")
        ev = evaluate(self.cfg.metrics, res, loads(r["baseline_metrics_json"]), loads(r["best_metrics_json"]))
        rc = self.cfg.roles.reviewer
        review = rc.harness is not None and (
            "always" in rc.triggers or ("candidate_accept" in rc.triggers and ev.acceptable)
            or ("anomaly" in rc.triggers and ev.anomaly))
        nxt = LoopState.REVIEW if review else LoopState.DECIDE
        with self.store.tx():
            self.store.update("iterations", "iteration_id", it["iteration_id"], evaluation_json=ev.model_dump_json(),
                              state=nxt.value)
            self.store.update("runs", "run_id", run_id, state=nxt.value)
            self.store.event("evaluated", run_id, it["iteration_id"], suggestion=ev.suggestion, summary=ev.summary)

    def _h_review(self, run_id: str) -> None:
        it = self._iter(run_id)
        ctx = self._base_context(run_id, "reviewer")
        res_obj = self.executor.result(self._primary_exp(it))
        hyp = self.store.one("SELECT body_json FROM hypotheses WHERE run_id=? AND hypothesis_id=?", run_id,
                             it["hypothesis_id"])
        ctx.update(iteration_index=it["idx"], hypothesis=loads(hyp["body_json"]) if hyp else None,
                   candidate_commit=it["candidate_commit"], parent_commit=it["parent_commit"],
                   worktree=it["worktree"], evaluation=loads(it["evaluation_json"]),
                   experiment_result=res_obj.model_dump(mode="json") if res_obj else None,
                   evidence=loads(it["evidence_json"]))
        review_cwd = str(self.repo) if self.cfg.project.review_in_repo else it["worktree"]
        confirm = self._confirmation_enabled()
        if confirm and (ctx["evidence"] or {}).get("paired", {}).get("confirmation"):
            ctx["previous_review"] = loads(it["review_json"])
        res = self.agents.run(run_id, it["iteration_id"], "reviewer", "review",
                              f"{it['iteration_id']}:review:r{it['experiment_attempt']}", ctx, cwd=review_cwd,
                              harness=self._ev_review_harness(it), contract=ConfirmationReview if confirm else None)
        if res.blocked:
            return self._block(run_id, res.error or "harness blocked")
        rv = res.output.model_dump() if res.ok else {"verdict": "concerns", "findings": [f"review failed: {res.error}"]}
        with self.store.tx():
            self.store.update("iterations", "iteration_id", it["iteration_id"], review_json=dumps(rv),
                              state=LoopState.DECIDE.value)
            self.store.update("runs", "run_id", run_id, state=LoopState.DECIDE.value)

    def _h_decide(self, run_id: str, human: Decision | None = None, human_note: str = "") -> None:
        it = self._iter(run_id)
        ev = Evaluation.model_validate_json(it["evaluation_json"]) if it["evaluation_json"] else None
        review = loads(it["review_json"])
        confirmation = False
        if human is not None:
            prop = DecisionProposal(decision=human, rationale=f"human: {human_note}")
        else:
            review_verdict = review.get("verdict") if review else None
            prop = None
            if self._confirmation_enabled() and ev is not None:
                outcome = self._outcome(it)
                if outcome and outcome.paired.get("confirmation") and not ev.acceptable:
                    prop = DecisionProposal(decision=Decision.REJECT,
                                            rationale="Confirmation did not establish an acceptable improvement")
                elif (outcome and ev.acceptable and review_verdict == "concerns"
                      and review.get("statistical_only") is True
                      and "accept" not in self.cfg.security.human_approval_for):
                    prop = self._confirmation_decision(run_id, it, outcome)
                    confirmation = prop.decision == Decision.RETRY
            if prop is None and self.cfg.research.auto_decide_clear and ev is not None:
                if (ev.acceptable and ev.suggestion == "ACCEPT"
                        and "accept" not in self.cfg.security.human_approval_for
                        and review_verdict in (None, "approve")):
                    prop = DecisionProposal(decision=Decision.ACCEPT,
                                            rationale=f"auto-decide (clear accept): {ev.summary}")
                elif (not ev.acceptable and ev.suggestion == "REJECT" and not ev.needs_repeat
                        and review_verdict in (None, "approve")):
                    prop = DecisionProposal(decision=Decision.REJECT,
                                            rationale=f"auto-decide (clear reject): {ev.summary}")
            if prop is None:
                ctx = self._base_context(run_id, "coordinator")
                res_obj = self.executor.result(self._primary_exp(it))
                ctx.update(iteration_index=it["idx"], hypothesis_id=it["hypothesis_id"],
                           candidate_commit=it["candidate_commit"], evaluation=ev.model_dump() if ev else None,
                           review=review, experiment_attempt=it["experiment_attempt"],
                           experiment_status=res_obj.status.value if res_obj else None,
                           experiment_failure=res_obj.failure_reason if res_obj else None,
                           measured_metrics=res_obj.metrics if res_obj else None)
                if self.adaptive and it["evidence_json"]:
                    e = loads(it["evidence_json"])
                    ctx["evidence"] = {k: e.get(k) for k in ("terminal", "reason", "paired", "low_diffs", "belief",
                                                             "audit", "reused_from_iteration")}
                res = self.agents.run(run_id, it["iteration_id"], "coordinator", "decide",
                                      f"{it['iteration_id']}:decide:r{it['experiment_attempt']}", ctx, cwd=str(self.repo))
                if res.blocked:
                    return self._block(run_id, res.error or "harness blocked")
                if not res.ok:
                    # deterministic fallback: follow the evaluator, but never ACCEPT without an LLM/human decision
                    fallback = Decision(ev.suggestion) if ev else Decision.REJECT
                    if fallback == Decision.ACCEPT:
                        fallback = Decision.NEEDS_HUMAN
                    prop = DecisionProposal(decision=fallback, rationale=f"coordinator unavailable ({res.error}); "
                                                                          f"runtime fallback")
                else:
                    prop = res.output  # type: ignore[assignment]
        cfg = self.cfg
        if human is not None:
            # a human may waive the approval gate, never the measured constraints
            cfg = cfg.model_copy(update={"security": cfg.security.model_copy(update={"human_approval_for": []})})
            review_verdict = None
        else:
            review_verdict = review.get("verdict") if review else None
        fd = policy.validate_decision(cfg, prop.decision, ev, it["experiment_attempt"] + 1, review_verdict,
                                      candidate_exists=bool(it["candidate_commit"]))
        self._apply_decision(run_id, it, prop, fd.decision, fd.override_reason, ev, confirmation=confirmation)

    def _auto_decide(self, run_id: str, it: Any, decision: Decision, reason: str, failure: bool) -> None:
        self._apply_decision(run_id, it, DecisionProposal(decision=decision, rationale=reason), decision,
                             "runtime: " + reason, None, failure=failure)

    def _apply_decision(self, run_id: str, it: Any, prop: DecisionProposal, final: Decision,
                        override: str | None, ev: Evaluation | None, failure: bool | None = None,
                        confirmation: bool = False) -> None:
        iid = it["iteration_id"]
        r = self.run(run_id)
        if failure is None:
            failure = ev is None or not ev.valid
        run_fields: dict[str, Any] = {}
        it_fields: dict[str, Any] = {"decision": final.value, "decision_rationale": prop.rationale,
                                     "next_direction": prop.next_direction or it["next_direction"]}
        if self.cfg.budget.directed_grace and final in (Decision.BRANCH, Decision.REVISE):
            # An inherited hint must not buy another iteration.
            it_fields["next_direction"] = prop.next_direction
        next_state = LoopState.NEXT_ITERATION
        if final == Decision.RETRY:
            it_fields = {"experiment_attempt": it["experiment_attempt"] + 1}  # decision stays open
            if confirmation:
                # Persist intent atomically with the attempt increment. A normal RETRY starts fresh.
                evidence = loads(it["evidence_json"])
                evidence["review"]["confirm_next"] = True
                it_fields["evidence_json"] = dumps(evidence)
            next_state = LoopState.QUEUE_EXPERIMENT
        elif final == Decision.ACCEPT:
            res = self.executor.result(self._primary_exp(it))
            m = dict(res.metrics) if res else {}
            if res and res.peak_vram_mb is not None:
                m["peak_vram_mb"] = res.peak_vram_mb
            run_fields.update(best_commit=it["candidate_commit"], best_iteration=it["idx"],
                              best_metrics_json=dumps(m), no_progress_count=0, consecutive_failures=0)
            workspace.tag(self.repo, f"rl/{run_id}/accepted-it{it['idx']}", it["candidate_commit"])
        elif final == Decision.STOP:
            next_state = LoopState.STOP
            run_fields["stop_reason"] = f"coordinator decided STOP: {prop.rationale}"
        elif final == Decision.NEEDS_HUMAN:
            it_fields = {"decision_rationale": prop.rationale}
            next_state = LoopState.DECIDE
            run_fields["status"] = RunStatus.NEEDS_HUMAN.value
        if final not in (Decision.ACCEPT, Decision.RETRY, Decision.NEEDS_HUMAN):
            run_fields["no_progress_count"] = r["no_progress_count"] + 1
            run_fields["consecutive_failures"] = r["consecutive_failures"] + 1 if failure else 0
        with self.store.tx():
            self.store.update("iterations", "iteration_id", iid, state=next_state.value, **it_fields)
            self.store.update("runs", "run_id", run_id, state=next_state.value, **run_fields)
            self.store.execute("INSERT INTO decisions(run_id, iteration_id, proposed, final, rationale, override_reason,"
                               " created_at) VALUES (?,?,?,?,?,?,?)", run_id, iid, prop.decision.value, final.value,
                               prop.rationale, override, time.time())
            self.store.event("decision", run_id, iid, proposed=prop.decision.value, final=final.value,
                             override=override)
            self._hg_on_decision(run_id, it, final.value, ev, prop.rationale)  # Phase 4 graph update, same tx

    def _h_next_iteration(self, run_id: str) -> None:
        r = self.run(run_id)
        last = self._iter(run_id)
        directed = last["decision"] in ("BRANCH", "REVISE") and bool((last["next_direction"] or "").strip())
        reason = policy.stop_reason(self.cfg, r, self._completed_iterations(run_id), loads(r["best_metrics_json"]),
                                    directed=directed)
        if reason:
            self._goto(run_id, LoopState.STOP, stop_reason=reason)
            return
        thrash = self._ev_anti_thrash(run_id) if self.cfg.evidence.on("anti_thrash") else {"action": "none"}
        if thrash["action"] == "stop":
            self._goto(run_id, LoopState.STOP, stop_reason=f"anti-thrash: failure category '{thrash['category']}' "
                                                           f"{thrash['streak']} times in a row")
            return
        mode = {"REVISE": "revise", "BRANCH": "branch"}.get(last["decision"] or "", "new")
        self._new_iteration(run_id, mode, revise_of=last)
        if thrash["action"] == "switch":
            from researchloop.evidence.thrash import switch_hint

            new = self._iter(run_id)
            hint = switch_hint(thrash["category"], thrash["streak"])
            with self.store.tx():
                self.store.update("iterations", "iteration_id", new["iteration_id"],
                                  next_direction=f"{hint} {new['next_direction'] or ''}".strip())

    def _handle_stop(self, run_id: str) -> None:
        r = self.run(run_id)
        rc = self.cfg.roles.reviewer
        if rc.harness is not None and "final" in rc.triggers and r["best_iteration"]:
            ctx = self._base_context(run_id, "reviewer")
            ctx.update(final_review=True, stop_reason=r["stop_reason"])
            res = self.agents.run(run_id, None, "reviewer", "review", f"{run_id}:final-review", ctx, cwd=str(self.repo))
            self.store.event("final_review", run_id, ok=res.ok, review=res.output.model_dump() if res.ok else res.error)
        with self.store.tx():
            self.store.update("runs", "run_id", run_id, status=RunStatus.STOPPED.value,
                              stop_reason=r["stop_reason"] or "stopped")
            self.store.event("run_stopped", run_id, reason=r["stop_reason"])

    # ================================================================ human input
    def human_decide(self, run_id: str, decision: Decision, note: str = "") -> None:
        r = self.run(run_id)
        if r["status"] != RunStatus.NEEDS_HUMAN.value or r["state"] != LoopState.DECIDE.value:
            raise LoopError(f"run is {r['status']}/{r['state']}, not waiting for a human decision")
        self._claim_driver(run_id)
        try:
            with self.store.tx():
                self.store.update("runs", "run_id", run_id, status=RunStatus.RUNNING.value)
            self._h_decide(run_id, human=decision, human_note=note)
        finally:
            self._release_driver(run_id)


sqlite3_row_like = Any
