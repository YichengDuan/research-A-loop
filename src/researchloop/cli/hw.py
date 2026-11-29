"""`researchloop hw ...`: Phase 3 hardware world model commands."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

import typer

from researchloop.config import load_config
from researchloop.hwmodel import collect, discovery
from researchloop.hwmodel.model import HardwareModel, Options, records_from_probe
from researchloop.hwmodel.profile import DeviceProfile
from researchloop.hwmodel.schema import Intervention

hw_app = typer.Typer(no_args_is_help=True, help="Phase 3 hardware world model: discovery, calibration, "
                                                 "prediction, diagnosis")
ConfigOpt = typer.Option("researchloop.yaml", "--config", "-c")


def _echo(obj: Any) -> None:
    typer.echo(json.dumps(obj, indent=2, default=str))


def _executor(config: str):
    from researchloop.scheduler.queue import Scheduler
    from researchloop.storage.sqlite import Store

    cfg = load_config(config)
    store = Store(cfg.state_dir / "state.db")
    return cfg, store, Scheduler(store, cfg)


@hw_app.command("discover")
def discover(python: Optional[str] = typer.Option(None, help="Python with torch, for version discovery"),
             out: Optional[Path] = typer.Option(None, "-o")) -> None:
    """Topology, links, versions and profiler permissions (no GPU work)."""
    snap = discovery.snapshot(python)
    doc = snap.model_dump(mode="json") | {"fingerprint": snap.fingerprint()}
    if out:
        out.write_text(json.dumps(doc, indent=1))
    _echo(doc)


@hw_app.command("calibrate")
def calibrate(config: str = ConfigOpt, gpu: list[str] = typer.Option(..., help="GPU UUID (repeatable)"),
              peer: Optional[str] = typer.Option(None, help="Second GPU made visible to measure device-to-device "
                                                            "copies (first --gpu only)"),
              quick: bool = typer.Option(False), out_dir: Path = typer.Option(Path("hw-profiles")),
              tag: str = typer.Option("cal", help="Experiment id prefix (ids are idempotent)"),
              suite: str = typer.Option("micro", help="micro (device curves) | host (3.1 host-cost model and "
                                                      "cold pageable curves, merged into --base)"),
              base: Optional[Path] = typer.Option(None, help="With --suite host: directory of existing "
                                                             "<uuid>.profile.json to refine")) -> None:
    """Run a calibration suite on each GPU through the scheduler and write DeviceProfiles."""
    cfg, store, ex = _executor(config)
    python = cfg.vars.get("python")
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, u in enumerate(gpu):
        uuids = [u] + ([peer] if peer and i == 0 else [])
        eid = f"hw-{tag}-{u[-8:]}{'-peer' if len(uuids) > 1 else ''}"
        if suite == "host":
            uuids, eid = [u], f"hw-{tag}-host-{u[-8:]}"
        res, doc = collect.run_probe(ex, cfg, f"hw-{tag}", eid, python, {"suite": suite, "quick": quick},
                                     uuids)
        if doc is None:
            typer.echo(f"{u}: probe {res.status.value}: {res.failure_reason}", err=True)
            raise typer.Exit(1)
        (out_dir / f"{u}.{'host.' if suite == 'host' else ''}probe.json").write_text(json.dumps(doc))
        prof = DeviceProfile.from_probe(doc, u)
        if suite == "host":
            if base is None or not (base / f"{u}.profile.json").exists():
                typer.echo(f"{u}: --suite host refines an existing profile; pass --base DIR", err=True)
                raise typer.Exit(1)
            prof = DeviceProfile.model_validate_json((base / f"{u}.profile.json").read_text()).merged(prof)
        (out_dir / f"{u}.profile.json").write_text(prof.model_dump_json(indent=1))
        typer.echo(f"{u} ({prof.name}): {len(prof.curves)} curves -> {out_dir / (u + '.profile.json')}")


@hw_app.command("collect")
def collect_cmd(config: str = ConfigOpt, gpu: list[str] = typer.Option(..., help="GPU UUID(s), local index order"),
                workloads: Path = typer.Option(..., help="JSON list of workload specs"),
                exp_id: str = typer.Option(..., "--id"), out: Path = typer.Option(...),
                repeats: int = typer.Option(15), warmup: int = typer.Option(3),
                host_timing: bool = typer.Option(False, help="Also time each workload's host issue (probe 3.1)")) -> None:
    """Measure workloads end to end (probe `workloads` suite) through the scheduler."""
    cfg, store, ex = _executor(config)
    wl = json.loads(workloads.read_text())
    res, doc = collect.run_probe(ex, cfg, "hw-collect", exp_id, cfg.vars.get("python"),
                                 {"suite": "workloads", "workloads": wl, "repeats": repeats, "warmup": warmup,
                                  "host_timing": host_timing}, gpu)
    if doc is None:
        typer.echo(f"probe {res.status.value}: {res.failure_reason}", err=True)
        raise typer.Exit(1)
    out.write_text(json.dumps({"id": exp_id, "collected_at": time.time(), "probe": doc}))
    typer.echo(f"{doc['n_ok']}/{doc['n_records']} workloads measured -> {out}")


def build_model(profiles: list[Path], data: list[Path], options: Options | None = None,
                split: str | None = None, snapshot: Path | None = None) -> tuple[HardwareModel, dict[str, Any]]:
    m = HardwareModel(options=options or Options())
    for p in profiles:
        m.add_profile(DeviceProfile.model_validate_json(p.read_text()))
    if snapshot:
        m.hardware = json.loads(snapshot.read_text()).get("fingerprint", "")
    recs = []
    for d in data:
        doc = json.loads(d.read_text())
        pr = doc["probe"]
        recs += records_from_probe(pr, (pr.get("gpu_uuids") or [None])[0], split=split, source=doc.get("id", ""))
    info = m.calibrate(recs) if recs else {}
    m.trained_on = {"data": [str(d) for d in data], "n": len(recs)}
    return m, info


@hw_app.command("fit")
def fit(profile: list[Path] = typer.Option(..., help="DeviceProfile JSON (repeatable)"),
        data: list[Path] = typer.Option([], help="Collected workload JSON (repeatable)"),
        out: Path = typer.Option(Path("hw-model.json")), snapshot: Optional[Path] = typer.Option(None),
        residual: bool = typer.Option(False, "--residual/--no-residual",
                                      help="Apply the learned residual to predictions. Off by default: in round 2 it "
                                           "added no accuracy over the schedule and biased host-bound chains "
                                           "(docs/phase3/RESULTS.md §12.3). It is fitted and stored either way."),
        state_scaling: bool = typer.Option(False)) -> None:
    """Fit the residual and VRAM calibration; write the HardwareModel JSON (residual applied only with --residual)."""
    m, info = build_model(profile, data, Options(residual=residual, state_scaling=state_scaling),
                          snapshot=snapshot)
    m.save(out)
    _echo({"model": str(out), **info})


@hw_app.command("predict")
def predict(model: Path = typer.Option(...), workload: str = typer.Option(..., help="Workload JSON"),
            intervention: Optional[str] = typer.Option(None, help="Parameter changes JSON"),
            gpu: Optional[list[str]] = typer.Option(None), min_effect: Optional[float] = typer.Option(None)) -> None:
    """Predict a workload's latency/VRAM, and with --intervention a candidate's effect."""
    m = HardwareModel.load(model)
    iv = Intervention(name="cli", changes=json.loads(intervention)) if intervention else None
    _echo(m.predict(json.loads(workload), iv, gpu or None, min_effect_pct=min_effect).model_dump(mode="json"))


@hw_app.command("diagnose")
def diagnose(config: str = ConfigOpt, model: Path = typer.Option(...), workload: str = typer.Option(...),
             gpu: list[str] = typer.Option(...), strategy: str = typer.Option("active"),
             budget: float = typer.Option(60.0)) -> None:
    """Choose and run diagnostic actions (Nsight Systems timeline; counters degrade without admin)."""
    from researchloop.hwmodel import diagnosis

    cfg, store, ex = _executor(config)
    m = HardwareModel.load(model)
    w = json.loads(workload)
    tools = {k: v.value for k, v in discovery.tools().items()}
    n = {"i": 0}

    def observe(action: str):
        n["i"] += 1
        eid = f"hw-diag-{int(time.time())}-{n['i']}"
        prefix = str(cfg.state_dir / "artifacts" / eid / "timeline")
        cmd = diagnosis.nsys_argv(prefix, [cfg.vars.get("python"), collect.PROBE_PATH])
        t0 = time.time()
        res, _ = collect.run_probe(ex, cfg, "hw-diag", eid, cfg.vars.get("python"),
                                   {"suite": "workloads", "workloads": [w], "repeats": 5, "warmup": 2, "marker": True}, gpu,
                                   command=cmd)
        text, err = diagnosis.finish_report(prefix)
        if text is None:
            from researchloop.hwmodel.schema import ProfileObservation
            return ProfileObservation(action=action, available=False, error=err, cost_s=time.time() - t0)
        ob = diagnosis.classify_timeline(diagnosis.parse_gputrace(text), m, w, gpu)
        ob.cost_s = time.time() - t0
        ob.raw_path = prefix + ".nsys-rep"
        with store.tx():
            store.execute("INSERT INTO hw_observations(run_id, iteration_id, action, observation_json, created_at)"
                          " VALUES (?,?,?,?,?)", "hw-diag", None, action, ob.model_dump_json(), time.time())
        return ob

    _echo(m.diagnose(w, gpu, budget_s=budget, tools=tools, strategy=strategy, observe=observe))
