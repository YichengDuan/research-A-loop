"""Non-preemptive priority queue + atomic whole-GPU reservation.

Any process may call ``tick()``; all decisions that need mutual exclusion happen inside a
single SQLite ``BEGIN IMMEDIATE`` transaction, so concurrent drivers are safe. A request
for N GPUs reserves all N or nothing (no hold-and-wait => no deadlock).
"""

from __future__ import annotations

import json
import logging
import os
import signal
import time
from collections.abc import Callable
from pathlib import Path

import psutil

from researchloop.config import Config
from researchloop.experiments.schema import ExperimentResult, ExperimentSpec, ExperimentStatus
from researchloop.scheduler import nvml
from researchloop.scheduler.runner import (
    SpecRejected,
    build_env,
    launch_supervisor,
    process_alive,
    validate_spec,
)
from researchloop.scheduler.supervisor import atomic_write, kill_group
from researchloop.storage.sqlite import Store, dumps, loads

log = logging.getLogger("researchloop.scheduler")
MACHINE = "__machine__"


class DuplicateExperiment(ValueError):
    pass


class ExecutorBase:
    def __init__(self, store: Store, cfg: Config):
        self.store, self.cfg = store, cfg

    def exp_dir(self, experiment_id: str) -> Path:
        return self.cfg.state_dir / "experiments" / experiment_id

    # ---------------------------------------------------------------- submit
    def submit(self, spec: ExperimentSpec) -> str:
        """Idempotent: re-submitting the same spec returns the existing experiment.

        A different spec under an existing id is rejected (never silently re-run)."""
        validate_spec(self.cfg, spec)
        h = spec.content_hash()
        with self.store.tx():
            row = self.store.one("SELECT spec_hash, status FROM experiments WHERE experiment_id=?",
                                 spec.experiment_id)
            if row is not None:
                if row["spec_hash"] != h:
                    raise DuplicateExperiment(
                        f"experiment {spec.experiment_id} already exists with a different spec")
                self.store.event("experiment_duplicate_submit", spec.run_id, spec.iteration_id,
                                 experiment_id=spec.experiment_id, status=row["status"])
                return spec.experiment_id
            self.store.execute(
                "INSERT INTO experiments(experiment_id, run_id, iteration_id, kind, spec_json, spec_hash, status,"
                " priority, gpus_requested, queued_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                spec.experiment_id, spec.run_id, spec.iteration_id, spec.kind.value,
                spec.model_dump_json(), h, ExperimentStatus.QUEUED.value, spec.priority,
                spec.resources.gpus, time.time())
            self.store.event("experiment_queued", spec.run_id, spec.iteration_id,
                             experiment_id=spec.experiment_id, kind=spec.kind.value)
        return spec.experiment_id

    def result(self, experiment_id: str) -> ExperimentResult | None:
        row = self.store.one("SELECT result_json FROM experiments WHERE experiment_id=?", experiment_id)
        return None if row is None or row["result_json"] is None else ExperimentResult.model_validate_json(
            row["result_json"])

    def _record_result(self, experiment_id: str, res: ExperimentResult) -> None:
        row = self.store.one("SELECT run_id, iteration_id, gpus_requested, started_at FROM experiments "
                             "WHERE experiment_id=?", experiment_id)
        with self.store.tx():
            self.store.update("experiments", "experiment_id", experiment_id, status=res.status.value,
                              result_json=res.model_dump_json(), finished_at=res.end_time or time.time())
            for k, v in res.metrics.items():
                num = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
                self.store.execute("INSERT OR REPLACE INTO metrics(experiment_id, name, value, value_json) "
                                   "VALUES (?,?,?,?)", experiment_id, k, num, json.dumps(v))
            self.store.execute("DELETE FROM reservations WHERE experiment_id=?", experiment_id)
            if row and row["gpus_requested"] and res.elapsed_time:
                self.store.execute("UPDATE runs SET gpu_seconds = gpu_seconds + ? WHERE run_id=?",
                                   res.elapsed_time * row["gpus_requested"], row["run_id"])
            self.store.event("experiment_finished", row["run_id"] if row else None,
                             row["iteration_id"] if row else None, experiment_id=experiment_id,
                             status=res.status.value, failure_reason=res.failure_reason,
                             elapsed=res.elapsed_time)

    def wait(self, experiment_id: str, should_abort: Callable[[], bool] | None = None,
             poll_s: float | None = None) -> ExperimentResult:
        poll_s = poll_s or self.cfg.scheduler.poll_interval_s
        while True:
            self.tick()
            res = self.result(experiment_id)
            if res is not None:
                return res
            if should_abort and should_abort():
                self.cancel(experiment_id)
                should_abort = None  # keep waiting for the cancelled result (lock release)
            time.sleep(poll_s)

    def tick(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def cancel(self, experiment_id: str) -> None:
        with self.store.tx():
            row = self.store.one("SELECT status FROM experiments WHERE experiment_id=?", experiment_id)
            if row is None or ExperimentStatus(row["status"]).terminal:
                return
            self.store.update("experiments", "experiment_id", experiment_id, cancel_requested=1)
            if row["status"] == ExperimentStatus.QUEUED.value:
                res = ExperimentResult(experiment_id=experiment_id, status=ExperimentStatus.CANCELLED,
                                       failure_reason="cancelled before start", end_time=time.time())
                self._record_result(experiment_id, res)

    def recover(self) -> list[str]:
        return []


class Scheduler(ExecutorBase):
    """Real executor: detached supervisors, NVML-aware atomic reservation."""

    def __init__(self, store: Store, cfg: Config):
        super().__init__(store, cfg)
        self._children: dict[int, object] = {}  # Popen handles we spawned (for reaping)

    # ---------------------------------------------------------------- reservation
    def _free_gpus(self, min_free_mb: int) -> list[str]:
        sc = self.cfg.scheduler
        held = {r["resource"] for r in self.store.all("SELECT resource FROM reservations")}
        out = []
        for d in nvml.devices():
            u = d["uuid"]
            if sc.allowed_gpu_uuids is not None and u not in sc.allowed_gpu_uuids:
                continue
            if u in held:
                continue
            if d["memory_used_mb"] > sc.busy_vram_threshold_mb:
                continue  # in use by a foreign process (another benchmark, desktop, ...)
            if d["memory_free_mb"] < min_free_mb:
                continue
            out.append(u)
        return out

    def _try_reserve(self, spec: ExperimentSpec) -> list[str] | None:
        """Called inside a write transaction. Returns reserved GPU UUIDs or None."""
        r = spec.resources
        held = self.store.all("SELECT resource, experiment_id FROM reservations")
        if any(h["resource"] == MACHINE for h in held):
            return None
        if r.exclusive_machine and held:
            return None
        if r.gpus > 0:
            running_gpu = self.store.one(
                "SELECT COUNT(*) AS n FROM experiments WHERE status='running' AND gpus_requested>0")["n"]
            if running_gpu >= self.cfg.scheduler.max_concurrent_gpu_experiments:
                return None
        if r.ram_mb and psutil.virtual_memory().available / 2**20 < r.ram_mb:
            return None
        chosen: list[str] = []
        if r.gpus > 0:
            free = self._free_gpus(r.min_free_vram_mb)
            if r.gpu_uuids:
                if not all(u in free for u in r.gpu_uuids):
                    return None
                chosen = list(r.gpu_uuids)
            else:
                if len(free) < r.gpus:
                    return None
                chosen = free[: r.gpus]
        now = time.time()
        for u in chosen:  # all-or-nothing: same transaction
            self.store.execute("INSERT INTO reservations(resource, experiment_id, created_at) VALUES (?,?,?)",
                               u, spec.experiment_id, now)
        if r.exclusive_machine:
            self.store.execute("INSERT INTO reservations(resource, experiment_id, created_at) VALUES (?,?,?)",
                               MACHINE, spec.experiment_id, now)
        return chosen

    def unsatisfiable(self, spec: ExperimentSpec) -> str | None:
        """Requests that can never be met on this machine fail fast instead of queueing forever."""
        r = spec.resources
        if r.gpus == 0:
            return None
        devs = nvml.devices()
        allowed = self.cfg.scheduler.allowed_gpu_uuids
        pool = [d for d in devs if allowed is None or d["uuid"] in allowed]
        if len(pool) < r.gpus:
            return f"requested {r.gpus} GPUs, machine has {len(pool)} schedulable"
        if r.gpu_uuids and any(u not in {d['uuid'] for d in pool} for u in r.gpu_uuids):
            return f"requested GPU UUIDs not present: {r.gpu_uuids}"
        if r.min_free_vram_mb and sum(d["memory_total_mb"] >= r.min_free_vram_mb for d in pool) < r.gpus:
            return f"no {r.gpus} GPUs with {r.min_free_vram_mb} MiB total memory"
        return None

    # ---------------------------------------------------------------- tick
    def tick(self) -> None:
        self._reconcile_running()
        self._start_queued()

    def _start_queued(self) -> None:
        for row in self.store.all("SELECT experiment_id, spec_json, cancel_requested FROM experiments "
                                  "WHERE status='queued' ORDER BY priority DESC, queued_at"):
            spec = ExperimentSpec.model_validate_json(row["spec_json"])
            reason = self.unsatisfiable(spec)
            if reason:
                self._record_result(spec.experiment_id, ExperimentResult(
                    experiment_id=spec.experiment_id, status=ExperimentStatus.FAILED,
                    failure_reason=f"unsatisfiable resources: {reason}", end_time=time.time()))
                continue
            with self.store.tx():
                cur = self.store.one("SELECT status FROM experiments WHERE experiment_id=?", spec.experiment_id)
                if cur["status"] != "queued":
                    continue
                gpus = self._try_reserve(spec)
                if gpus is None:
                    # strict priority: do not let lower-priority jobs overtake a blocked GPU job
                    if spec.resources.gpus > 0 or spec.resources.exclusive_machine:
                        break
                    continue
                self.store.update("experiments", "experiment_id", spec.experiment_id, status="running",
                                  started_at=time.time())
            try:
                self._launch(spec, gpus)
            except Exception as e:  # launch failed -> release, record failure
                log.exception("launch failed")
                self._record_result(spec.experiment_id, ExperimentResult(
                    experiment_id=spec.experiment_id, status=ExperimentStatus.FAILED,
                    failure_reason=f"supervisor launch failed: {e}", end_time=time.time()))

    def _launch(self, spec: ExperimentSpec, gpus: list[str]) -> None:
        d = self.exp_dir(spec.experiment_id)
        d.mkdir(parents=True, exist_ok=True)
        Path(spec.artifact_dir).mkdir(parents=True, exist_ok=True)
        params_file = d / "params.json"
        params_file.write_text(json.dumps(spec.benchmark_params, sort_keys=True))
        metrics_file = Path(spec.artifact_dir) / "metrics.json"
        if metrics_file.exists():
            metrics_file.unlink()  # never pick up a stale metrics file
        env = build_env(self.cfg, spec, gpus, {
            "RL_EXPERIMENT_ID": spec.experiment_id, "RL_METRICS_FILE": str(metrics_file),
            "RL_ARTIFACT_DIR": spec.artifact_dir, "RL_PARAMS_FILE": str(params_file),
        })
        launch = {"spec": spec.model_dump(mode="json"), "env": env, "gpu_uuids": gpus,
                  "kill_grace_s": self.cfg.scheduler.kill_grace_s,
                  "sample_interval_s": self.cfg.scheduler.sample_interval_s,
                  "result_path": str(d / "result.json"), "status_path": str(d / "status.json"),
                  "metrics_file": str(metrics_file)}
        proc, ctime = launch_supervisor(d, launch)
        self._children[proc.pid] = proc
        with self.store.tx():
            self.store.update("experiments", "experiment_id", spec.experiment_id,
                              supervisor_pid=proc.pid, supervisor_ctime=ctime)
            self.store.event("experiment_started", spec.run_id, spec.iteration_id,
                             experiment_id=spec.experiment_id, gpus=gpus, supervisor_pid=proc.pid)

    # ---------------------------------------------------------------- reconcile / recover
    def _reconcile_running(self) -> list[str]:
        changed = []
        for row in self.store.all("SELECT * FROM experiments WHERE status='running'"):
            eid = row["experiment_id"]
            d = self.exp_dir(eid)
            result_path, status_path = d / "result.json", d / "status.json"
            sup_pid = row["supervisor_pid"]
            p = self._children.get(sup_pid) if sup_pid else None
            if p is not None:
                p.poll()  # reap zombie
            alive = process_alive(sup_pid, row["supervisor_ctime"])
            if alive and row["cancel_requested"]:
                marker = d / "cancel.sent"
                if not marker.exists():
                    try:
                        os.kill(sup_pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    marker.write_text(str(time.time()))
            if alive:
                continue
            if sup_pid is None and time.time() - (row["started_at"] or 0) < 30:
                continue  # between reservation and launch bookkeeping in another process
            res: ExperimentResult | None = None
            if result_path.exists():
                try:
                    res = ExperimentResult.model_validate_json(result_path.read_text())
                except ValueError:
                    res = None
            if res is None:
                # supervisor died without a result: kill any orphaned experiment group first
                confirmed = True
                if status_path.exists():
                    st = json.loads(status_path.read_text())
                    confirmed = kill_group(int(st["child_pgid"]), {int(st["child_pid"]): st["child_ctime"]},
                                           self.cfg.scheduler.kill_grace_s)
                if not confirmed:
                    log.error("experiment %s: processes still alive; keeping GPU reservation", eid)
                    self.store.event("experiment_orphan_unkillable", row["run_id"], row["iteration_id"],
                                     experiment_id=eid)
                    continue
                res = ExperimentResult(experiment_id=eid, status=ExperimentStatus.INTERRUPTED,
                                       failure_reason="supervisor exited without writing a result "
                                                      "(runtime crash, reboot or kill)", end_time=time.time())
                atomic_write(result_path, res.model_dump_json(indent=2))
            self._record_result(eid, res)
            changed.append(eid)
        return changed

    def recover(self) -> list[str]:
        """Startup recovery: adopt running supervisors, finalize finished/orphaned ones,
        and drop reservations whose experiment is not running."""
        changed = self._reconcile_running()
        with self.store.tx():
            stale = self.store.all("SELECT r.resource, r.experiment_id FROM reservations r LEFT JOIN experiments e "
                                   "ON e.experiment_id=r.experiment_id WHERE e.status IS NULL OR e.status!='running'")
            for s in stale:
                self.store.execute("DELETE FROM reservations WHERE resource=?", s["resource"])
                self.store.event("reservation_released_stale", experiment_id=s["experiment_id"],
                                 resource=s["resource"])
        return changed


class SimulatedExecutor(ExecutorBase):
    """M1 executor: no processes, no GPU. ``fn(spec) -> ExperimentResult`` produces results."""

    def __init__(self, store: Store, cfg: Config, fn: Callable[[ExperimentSpec], ExperimentResult]):
        super().__init__(store, cfg)
        self.fn = fn

    def tick(self) -> None:
        for row in self.store.all("SELECT experiment_id, spec_json FROM experiments WHERE status='queued' "
                                  "ORDER BY priority DESC, queued_at"):
            spec = ExperimentSpec.model_validate_json(row["spec_json"])
            with self.store.tx():
                self.store.update("experiments", "experiment_id", spec.experiment_id, status="running",
                                  started_at=time.time())
            res = self.fn(spec)
            self._record_result(spec.experiment_id, res)


def spec_from_row(row) -> ExperimentSpec:  # noqa: ANN001
    return ExperimentSpec.model_validate_json(row["spec_json"])


__all__ = ["Scheduler", "SimulatedExecutor", "ExecutorBase", "DuplicateExperiment", "SpecRejected",
           "dumps", "loads"]
