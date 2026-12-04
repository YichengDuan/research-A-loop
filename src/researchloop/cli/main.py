"""ResearchLoop command line interface."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from importlib import resources
from pathlib import Path
from typing import Any, Optional

import typer

from researchloop.config import Config, load_config
from researchloop.core.state import Control, Decision, RunStatus
from researchloop.experiments.schema import ExperimentSpec
from researchloop.storage.sqlite import Store, loads

app = typer.Typer(no_args_is_help=True, add_completion=False, help="ResearchLoop: autonomous research experiment runtime")
exp_app = typer.Typer(no_args_is_help=True, help="Inspect and submit experiments")
app.add_typer(exp_app, name="experiment")
ev_app = typer.Typer(no_args_is_help=True, help="Phase 2 evidence layer: traces, offline replay, simulation")
app.add_typer(ev_app, name="evidence")
from researchloop.cli.hw import hw_app  # noqa: E402  (Phase 3)

app.add_typer(hw_app, name="hw")
from researchloop.cli.graph import graph_app  # noqa: E402  (Phase 4)

app.add_typer(graph_app, name="graph")
from researchloop.cli.memory import memory_app  # noqa: E402  (Phase 5)

app.add_typer(memory_app, name="memory")
from researchloop.cli.rsi import rsi_app  # noqa: E402  (Phase 6)

app.add_typer(rsi_app, name="rsi")
from researchloop.cli.bench import bench_app  # noqa: E402  (Phase 7)

app.add_typer(bench_app, name="bench")

ConfigOpt = typer.Option("researchloop.yaml", "--config", "-c", help="Project config file")


def _load(config: str) -> tuple[Config, Store]:
    cfg = load_config(config)
    from researchloop.core.events import setup_logging

    setup_logging(cfg.state_dir / "logs")
    return cfg, Store(cfg.state_dir / "state.db")


def _latest_run(store: Store) -> str:
    r = store.one("SELECT run_id FROM runs ORDER BY created_at DESC LIMIT 1")
    if r is None:
        raise typer.BadParameter("no runs yet")
    return r["run_id"]


def _echo_json(obj: Any) -> None:
    typer.echo(json.dumps(obj, indent=2, default=str))


def _make_loop(cfg: Config, store: Store, run_cfg: Config | None = None):
    from researchloop.adapters.registry import build_adapters
    from researchloop.core.loop import ResearchLoop
    from researchloop.scheduler.queue import Scheduler

    c = run_cfg or cfg
    return ResearchLoop(c, store, build_adapters(c), Scheduler(store, c))


def _run_config(store: Store, run_id: str) -> Config:
    r = store.one("SELECT config_json FROM runs WHERE run_id=?", run_id)
    if r is None:
        raise typer.BadParameter(f"unknown run {run_id}")
    return Config.from_snapshot(json.loads(r["config_json"]))


# ---------------------------------------------------------------------------- init
@app.command()
def init(directory: Path = typer.Argument(Path("."), help="Project directory"),
         profile: str = typer.Option("default", help="default | low-cost | mock"),
         force: bool = typer.Option(False, help="Overwrite an existing researchloop.yaml")) -> None:
    """Write a starter researchloop.yaml."""
    target = directory / "researchloop.yaml"
    if target.exists() and not force:
        typer.echo(f"{target} exists (use --force)", err=True)
        raise typer.Exit(1)
    name = {"default": "default.yaml", "low-cost": "low-cost.yaml", "mock": "mock.yaml"}.get(profile)
    if name is None:
        raise typer.BadParameter("profile must be default, low-cost or mock")
    text = resources.files("researchloop.templates").joinpath(name).read_text()
    text = text.replace("__PROJECT_NAME__", directory.resolve().name.replace(" ", "-") or "project")
    target.write_text(text)
    typer.echo(f"wrote {target} (profile: {profile}). Next: researchloop doctor -c {target}")


# ---------------------------------------------------------------------------- doctor
@app.command()
def doctor(config: str = ConfigOpt, as_json: bool = typer.Option(False, "--json")) -> None:
    """Check Orca, harnesses, GPUs/NVML, database, git and tools. Spends no tokens."""
    from researchloop.doctor import run_doctor

    report = run_doctor(config)
    if as_json:
        _echo_json(report)
    else:
        for section in report["checks"]:
            mark = {"ok": "✓", "warn": "!", "fail": "✗", "info": "·"}[section["status"]]
            typer.echo(f"{mark} {section['name']}: {section['summary']}")
            for d in section.get("details", []):
                typer.echo(f"    {d}")
    if any(c["status"] == "fail" for c in report["checks"]):
        raise typer.Exit(1)


# ---------------------------------------------------------------------------- run lifecycle
@app.command()
def run(config: str = ConfigOpt, goal: Optional[str] = typer.Option(None, help="Override research.goal"),
        run_id: Optional[str] = typer.Option(None, "--run-id", help="Continue an existing run instead"),
        max_steps: Optional[int] = typer.Option(None, help="Advance at most N state transitions")) -> None:
    """Create a run (or continue one) and drive it in the foreground."""
    cfg, store = _load(config)
    from researchloop.core.loop import ResearchLoop

    if run_id is None:
        run_id = ResearchLoop.create_run(cfg, store, goal)
        typer.echo(f"run {run_id} created")
    loop = _make_loop(cfg, store, _run_config(store, run_id))

    def on_sigterm(signum: int, frame: Any) -> None:  # graceful: request stop, let handlers wind down
        store.update("runs", "run_id", run_id, control=Control.STOP.value)

    signal.signal(signal.SIGTERM, on_sigterm)
    status = loop.drive(run_id, max_steps=max_steps)
    r = store.one("SELECT * FROM runs WHERE run_id=?", run_id)
    typer.echo(f"run {run_id}: {status} (state {r['state']}){' — ' + r['stop_reason'] if r['stop_reason'] else ''}")


@app.command()
def status(run_id: Optional[str] = typer.Argument(None), config: str = ConfigOpt,
           as_json: bool = typer.Option(False, "--json")) -> None:
    """Show run state, budgets and iterations."""
    _, store = _load(config)
    run_id = run_id or _latest_run(store)
    r = store.one("SELECT * FROM runs WHERE run_id=?", run_id)
    if r is None:
        raise typer.BadParameter(f"unknown run {run_id}")
    its = store.all("SELECT idx, state, mode, hypothesis_id, candidate_commit, decision, experiment_attempt "
                    "FROM iterations WHERE run_id=? ORDER BY idx", run_id)
    cfg = Config.from_snapshot(json.loads(r["config_json"]))
    obj = cfg.metrics.objective.name
    d = {k: r[k] for k in ("run_id", "status", "state", "control", "current_iteration", "stop_reason",
                           "agent_calls", "cost_usd", "cost_unavailable_calls", "gpu_seconds",
                           "consecutive_failures", "no_progress_count", "baseline_commit", "best_commit",
                           "best_iteration", "driver_pid")}
    d["baseline_" + obj] = (loads(r["baseline_metrics_json"]) or {}).get(obj)
    d["best_" + obj] = (loads(r["best_metrics_json"]) or {}).get(obj)
    d["iterations"] = [dict(i) for i in its]
    if as_json:
        _echo_json(d)
        return
    for k, v in d.items():
        if k != "iterations":
            typer.echo(f"{k:24s} {v}")
    typer.echo("iterations:")
    for i in its:
        typer.echo(f"  #{i['idx']:<3} {i['state']:16s} {i['decision'] or '-':12s} {i['hypothesis_id'] or '-':30s} "
                   f"{(i['candidate_commit'] or '')[:10]}")


def _set_control(config: str, run_id: Optional[str], ctl: Control) -> tuple[Store, str]:
    _, store = _load(config)
    run_id = run_id or _latest_run(store)
    with store.tx():
        store.update("runs", "run_id", run_id, control=ctl.value)
        store.event(f"control_{ctl.value}", run_id)
    return store, run_id


@app.command()
def pause(run_id: Optional[str] = typer.Argument(None), config: str = ConfigOpt) -> None:
    """Pause after the current step (running experiments finish; nothing new starts)."""
    _, rid = _set_control(config, run_id, Control.PAUSE)
    typer.echo(f"pause requested for {rid}")


@app.command()
def stop(run_id: Optional[str] = typer.Argument(None), config: str = ConfigOpt) -> None:
    """Stop the run: cancels the running experiment and ends the loop."""
    cfg, _ = _load(config)
    store, rid = _set_control(config, run_id, Control.STOP)
    from researchloop.scheduler.runner import process_alive

    r = store.one("SELECT driver_pid, driver_ctime, status FROM runs WHERE run_id=?", rid)
    if not process_alive(r["driver_pid"], r["driver_ctime"]) and r["status"] not in ("stopped", "failed"):
        status_ = _make_loop(cfg, store, _run_config(store, rid)).drive(rid)  # no live driver: apply now
        typer.echo(f"{rid}: {status_}")
    else:
        typer.echo(f"stop requested for {rid}")


@app.command()
def resume(run_id: Optional[str] = typer.Argument(None), config: str = ConfigOpt,
           decision: Optional[Decision] = typer.Option(None, help="Human decision for a NEEDS_HUMAN run"),
           note: str = typer.Option("", help="Rationale recorded with the human decision"),
           report_language: Optional[str] = typer.Option(None, help="Override the language of future agent reports."),
           max_steps: Optional[int] = typer.Option(None)) -> None:
    """Resume a paused / interrupted / needs-human run in the foreground."""
    cfg, store = _load(config)
    run_id = run_id or _latest_run(store)
    loop = _make_loop(cfg, store, _run_config(store, run_id))
    r = store.one("SELECT status, state, stop_reason FROM runs WHERE run_id=?", run_id)
    if report_language is not None:
        if r["status"] not in ("paused", "needs_human") or not report_language.strip():
            raise typer.BadParameter("set a non-empty reporting language on a paused or needs-human run")
        store.event("reporting_language", run_id, language=report_language.strip())
    if r["status"] == RunStatus.NEEDS_HUMAN.value and r["state"] != "DECIDE":
        typer.echo(f"resuming blocked step {r['state']} ({r['stop_reason']})")
    elif r["status"] == RunStatus.NEEDS_HUMAN.value:
        if decision is None:
            typer.echo("run needs a human decision: pass --decision ACCEPT|REJECT|REVISE|BRANCH|STOP|RETRY", err=True)
            raise typer.Exit(2)
        loop.human_decide(run_id, decision, note)
    status_ = loop.drive(run_id, max_steps=max_steps)
    typer.echo(f"run {run_id}: {status_}")


@app.command()
def report(run_id: Optional[str] = typer.Argument(None), config: str = ConfigOpt,
           output: Optional[Path] = typer.Option(None, "-o", help="Write markdown to this file")) -> None:
    """Markdown report of a run: baseline, iterations, decisions, evidence paths."""
    from researchloop.report import render_report

    _, store = _load(config)
    run_id = run_id or _latest_run(store)
    md = render_report(store, run_id)
    if output:
        output.write_text(md)
        typer.echo(f"wrote {output}")
    else:
        typer.echo(md)


@app.command()
def journal(run_id: Optional[str] = typer.Argument(None), config: str = ConfigOpt,
            output: Optional[Path] = typer.Option(None, "-o", "--output"),
            watch: bool = typer.Option(False, "--watch", help="Refresh the file until the run stops or needs input.")) -> None:
    """Export an English Markdown journal of hypotheses, reviews, measurements and human decisions."""
    from researchloop.journal import render, replace_text, snapshot

    if watch and not output:
        raise typer.BadParameter("--watch requires --output")
    db = load_config(Path(config)).state_dir / "state.db"
    previous = None
    while True:
        records = snapshot(db, run_id)
        run_id = records["RUN"]["run_id"]
        text = render(records, db)
        if output is None:
            typer.echo(text)
        elif text != previous:
            replace_text(output, text)
        previous = text
        if not watch or records["RUN"]["status"] not in ("created", "running"):
            break
        time.sleep(5)


@app.command()
def paper(run_id: Optional[str] = typer.Argument(None), config: str = ConfigOpt,
          output: Path = typer.Option(..., "-o", "--output", help="New directory for one immutable snapshot and draft."),
          skill: Optional[Path] = typer.Option(None, envvar="RL_PAPER_SKILL", help="Writing guide or SCI-Skills manuscript directory."),
          study: Optional[Path] = typer.Option(None, help="JSON with methods and verified references."),
          prepare_only: bool = typer.Option(False, "--prepare-only", help="Export evidence locally without calling ACP.")) -> None:
    """Send run evidence to Antigravity for a local manuscript draft. Uses ACP quota."""
    from researchloop.manuscript import write_paper

    try:
        result = write_paper(load_config(Path(config)).state_dir / "state.db", run_id, output,
                             skill=skill, study=study, prepare_only=prepare_only)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(str(result))


# ---------------------------------------------------------------------------- experiments
@exp_app.command("list")
def exp_list(run_id: Optional[str] = typer.Option(None, "--run"), config: str = ConfigOpt) -> None:
    _, store = _load(config)
    q = "SELECT experiment_id, kind, status, gpus_requested, queued_at, finished_at FROM experiments"
    rows = store.all(q + " WHERE run_id=? ORDER BY queued_at", run_id) if run_id else store.all(q + " ORDER BY queued_at")
    for e in rows:
        dur = f"{e['finished_at'] - e['queued_at']:.1f}s" if e["finished_at"] else "-"
        typer.echo(f"{e['experiment_id']:48s} {e['kind']:10s} {e['status']:12s} gpus={e['gpus_requested']} {dur}")


@exp_app.command("inspect")
def exp_inspect(experiment_id: str, config: str = ConfigOpt) -> None:
    _, store = _load(config)
    e = store.one("SELECT * FROM experiments WHERE experiment_id=?", experiment_id)
    if e is None:
        raise typer.BadParameter("unknown experiment")
    _echo_json({"spec": loads(e["spec_json"]), "status": e["status"], "result": loads(e["result_json"]),
                "supervisor_pid": e["supervisor_pid"]})


@exp_app.command("submit")
def exp_submit(spec_file: Path, config: str = ConfigOpt,
               wait: bool = typer.Option(True, help="Drive the scheduler until it finishes")) -> None:
    """Submit an ExperimentSpec JSON (idempotent per experiment_id)."""
    from researchloop.scheduler.queue import Scheduler

    cfg, store = _load(config)
    spec = ExperimentSpec.model_validate_json(spec_file.read_text())
    sch = Scheduler(store, cfg)
    sch.recover()
    eid = sch.submit(spec)
    typer.echo(f"submitted {eid}")
    if wait:
        res = sch.wait(eid)
        _echo_json(res.model_dump(mode="json"))


@exp_app.command("cancel")
def exp_cancel(experiment_id: str, config: str = ConfigOpt) -> None:
    from researchloop.scheduler.queue import Scheduler

    cfg, store = _load(config)
    Scheduler(store, cfg).cancel(experiment_id)
    typer.echo(f"cancel requested for {experiment_id}")


# ---------------------------------------------------------------------------- evidence (Phase 2)
@ev_app.command("traces")
def ev_traces(run_id: Optional[str] = typer.Argument(None), config: str = ConfigOpt,
              point: Optional[str] = typer.Option(None, help="evidence | review | next_iteration | linear"),
              as_json: bool = typer.Option(False, "--json")) -> None:
    """Decision traces: candidates, scores, constraints, choice and the observation that followed."""
    from researchloop.evidence.replay import load_traces

    _, store = _load(config)
    run_id = run_id or _latest_run(store)
    traces = load_traces(store, run_id, point)
    if as_json:
        _echo_json([t.model_dump(mode="json") for t in traces])
        return
    for t in traces:
        typer.echo(f"{t.iteration_id or '-'} r{t.attempt} {t.point}#{t.step} [{t.policy}] -> {t.chosen.label()}"
                   f"  ({t.chosen.reason[:80]})")
        for a in t.candidates:
            sc = "-" if a.score is None else f"{a.score:.3g}"
            mark = " " if a.feasible else "✗"
            typer.echo(f"     {mark} {a.label():22s} score={sc:>8s}" + (f"  {a.infeasible_reason}" if not a.feasible
                                                                         else ""))


@ev_app.command("replay")
def ev_replay(run_id: Optional[str] = typer.Argument(None), config: str = ConfigOpt,
              policy: Optional[str] = typer.Option(None, help="Replay with another policy (linear_v1|adaptive_v1)"),
              ablate: list[str] = typer.Option([], help="Ablate a mechanism in the replayed policy (repeatable)"),
              as_json: bool = typer.Option(False, "--json")) -> None:
    """Re-run the policy on every recorded evidence decision state and compare the choices."""
    from researchloop.evidence.replay import format_replay, replay

    _, store = _load(config)
    run_id = run_id or _latest_run(store)
    ecfg = _run_config(store, run_id).evidence
    if ablate:
        ecfg = ecfg.model_copy(update={"ablate": list(ablate)})
    rep = replay(store, run_id, ecfg, policy)
    if as_json:
        _echo_json(rep)
    else:
        typer.echo(format_replay(rep))


@ev_app.command("simulate")
def ev_simulate(seeds: int = typer.Option(100, help="Campaigns per policy"),
                seed_offset: int = typer.Option(0, help="First seed (use a fresh range for confirmatory runs)"),
                world: str = typer.Option("default", help="default | noisy | marginal"),
                only: list[str] = typer.Option([], help="Run only these policies/ablations (repeatable)"),
                output: Optional[Path] = typer.Option(None, "-o", help="Write the full JSON result here")) -> None:
    """Offline comparison of evidence policies, baselines and ablations on a synthetic campaign."""
    from researchloop.evidence.sim import WORLDS, format_study, run_study

    if world not in WORLDS:
        raise typer.BadParameter(f"world must be one of {sorted(WORLDS)}")
    study = run_study(seeds, WORLDS[world](), only or None, seed_offset=seed_offset)
    study["world_name"] = world
    typer.echo(format_study(study))
    if output:
        output.write_text(json.dumps(study, default=str))
        typer.echo(f"wrote {output}")


@app.command("scheduler")
def scheduler_cmd(config: str = ConfigOpt, once: bool = typer.Option(False, help="Single tick")) -> None:
    """Drive the experiment queue (recover, start queued, finalize finished)."""
    from researchloop.scheduler.queue import Scheduler

    cfg, store = _load(config)
    sch = Scheduler(store, cfg)
    changed = sch.recover()
    if changed:
        typer.echo(f"recovered: {changed}")
    while True:
        sch.tick()
        if once:
            return
        if store.one("SELECT COUNT(*) n FROM experiments WHERE status IN ('queued','running')")["n"] == 0:
            return
        time.sleep(cfg.scheduler.poll_interval_s)


if __name__ == "__main__":
    app()
