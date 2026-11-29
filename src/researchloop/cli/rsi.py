"""`researchloop rsi ...`: Phase 6 meta loop over the research policy (ADR-0006).

The meta loop is external to the research runtime. It writes versioned policy overlays into its own
registry; a project uses one only when a human exports it (`rsi export --merge-into`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import typer

rsi_app = typer.Typer(no_args_is_help=True, help="Phase 6: meta loop that improves the research policy under a "
                                                 "trusted kernel (versions, ledger, gate, rollback)")
DbOpt = typer.Option(None, "--db", help="Registry DB (default: $XDG_STATE_HOME/researchloop/rsi/<name>.db)")


def _echo(obj: Any) -> None:
    typer.echo(json.dumps(obj, indent=2, default=str))


def _reg(name: str, db: str | None):
    from researchloop.rsi.registry import Registry, default_path

    return Registry(Path(db) if db else default_path(name))


@rsi_app.command("run")
def run_cmd(name: str = typer.Argument(..., help="Meta run name"), db: Optional[str] = DbOpt,
            config: Optional[str] = typer.Option(None, "--config", help="MetaConfig YAML/JSON (frozen at creation)"),
            generations: Optional[int] = typer.Option(None), proposer: Optional[str] = typer.Option(None),
            screen: Optional[str] = typer.Option(None), seed: Optional[str] = typer.Option(None),
            budget: Optional[float] = typer.Option(None, help="meta budget, simulated GPU-s"),
            workers: Optional[int] = typer.Option(None)) -> None:
    """Create (or resume) a meta run and drive it until done, out of budget, or stopped."""
    import yaml

    from researchloop.rsi.meta import MetaConfig, MetaLoop

    reg = _reg(name, db)
    if name in reg.runs():
        cfg = MetaConfig.model_validate(reg.run_config(name))  # resume: the frozen config wins
        if any(x is not None for x in (config, generations, proposer, screen, seed, budget)):
            typer.echo("note: resuming an existing meta run; its frozen config is used, options ignored")
    else:
        d: dict[str, Any] = yaml.safe_load(Path(config).read_text()) if config else {}
        for k, v in (("generations", generations), ("proposer", proposer), ("screen", screen), ("seed", seed),
                     ("meta_budget_gpu_s", budget)):
            if v is not None:
                d[k] = v
        cfg = MetaConfig.model_validate(d)
    if cfg.proposer == "agent":
        raise typer.BadParameter("the agent proposer needs a harness; use scripts/phase6_agent.py")
    s = MetaLoop(reg, name, cfg, workers=workers, log=typer.echo).run()
    _echo({k: s[k] for k in ("active_version", "generations", "meta_gpu_s", "audit", "ledger")})


@rsi_app.command("status")
def status_cmd(name: str, db: Optional[str] = DbOpt) -> None:
    from researchloop.rsi.meta import lineage

    reg = _reg(name, db)
    _echo({"active_version": reg.active_version(name), "lineage": lineage(reg, name),
           "versions": reg.versions(name), "ledger": reg.ledger(name), "meta_gpu_s": reg.meta_spent(name),
           "stop_requested": reg.stop_requested(name), "audit": reg.verify(name)})


@rsi_app.command("history")
def history_cmd(name: str, db: Optional[str] = DbOpt, generation: Optional[int] = typer.Option(None)) -> None:
    """Every candidate: diff, hypothesis, operator, kernel verdict."""
    reg = _reg(name, db)
    for c in reg.candidates(name, generation):
        d = c["detail"]
        gate = ((d.get("gate") or {}).get("cmp") or {}).get("gain") or {}
        why = (d.get("gate") or {}).get("decision", {}).get("reasons") or d.get("reason") or ""
        typer.echo(f"g{c['generation']} {c['candidate_id']} {c['status']:<18} {json.dumps(c['diff'])}  "
                   f"[{c['operator']}] gate Δ={gate.get('mean', float('nan')):+.2f} {why}")


@rsi_app.command("export")
def export_cmd(name: str, db: Optional[str] = DbOpt, version: Optional[int] = typer.Option(None),
               out: Path = typer.Option(..., "-o", "--out"),
               merge_into: Optional[Path] = typer.Option(None, help="project researchloop.yaml: write it with the "
                                                                    "overlay merged into its evidence block")) -> None:
    """Write a policy version as an `evidence:` overlay (or a merged project config). Human action only."""
    import yaml

    from researchloop.rsi.surface import evidence_config, flatten, merge, policy_hash

    reg = _reg(name, db)
    v = reg.version(name, reg.active_version(name) if version is None else version)
    if merge_into is None:
        out.write_text(f"# researchloop rsi export {name} v{v['version']} (policy {policy_hash(v['overlay'])})\n"
                       + yaml.safe_dump({"evidence": v["overlay"]}, sort_keys=True))
    else:
        proj = yaml.safe_load(merge_into.read_text())
        ev = proj.get("evidence") or {"policy": "adaptive_v1"}
        merged = merge(ev, v["overlay"])
        evidence_config({}, merged)  # the merged block must validate
        proj["evidence"] = merged
        out.write_text(yaml.safe_dump(proj, sort_keys=False))
    reg.event(name, "exported", {"version": v["version"], "path": str(out), "merged": bool(merge_into)})
    _echo({"version": v["version"], "overlay": flatten(v["overlay"]), "written": str(out)})


@rsi_app.command("rollback")
def rollback_cmd(name: str, to: int = typer.Option(..., "--to"), reason: str = typer.Option(...),
                 db: Optional[str] = DbOpt) -> None:
    """Human rollback: make an earlier version active (history is kept)."""
    reg = _reg(name, db)
    reg.activate(name, to, "rollback", {"reason": reason, "by": "human"})
    _echo({"active_version": reg.active_version(name)})


@rsi_app.command("stop")
def stop_cmd(name: str, db: Optional[str] = DbOpt, reason: str = typer.Option("human")) -> None:
    """Ask a running meta loop to stop at its next checkpoint."""
    _reg(name, db).request_stop(name, reason)
    typer.echo("stop requested")


@rsi_app.command("audit")
def audit_cmd(name: Optional[str] = typer.Argument(None), db: Optional[str] = DbOpt) -> None:
    """The mutable surface, the protected fields, and (with a name) the audit-chain check."""
    from researchloop.rsi.surface import PROTECTED, SURFACE_VERSION, surface_doc

    out: dict[str, Any] = {"surface_version": SURFACE_VERSION, "mutable": surface_doc(), "protected": PROTECTED}
    if name:
        out["chain"] = _reg(name, db).verify(name)
    _echo(out)


@rsi_app.command("final")
def final_cmd(name: str, db: Optional[str] = DbOpt, n_in: int = typer.Option(200), n_transfer: int = typer.Option(100),
              workers: Optional[int] = typer.Option(None)) -> None:
    """Open the sealed final test set (once per meta run) and compare every version with v0."""
    from researchloop.rsi import final_tasks, final_test
    from researchloop.rsi.gate import compare

    reg = _reg(name, db)
    tasks = final_tasks(n_in, n_transfer)
    res = final_test(reg, name, {f"v{v['version']}": v["overlay"] for v in reg.versions(name)}, tasks, workers)
    meta = [(t.task_id, t.family) for t in tasks]
    for k, r in res.items():
        c = compare(r, res["v0"], meta, alpha=0.05, two_sided=True)
        typer.echo(f"{k}: gain {c['cand_mean_gain']:.2f}%  Δ vs v0 {c['gain']['mean']:+.2f} "
                   f"[{c['gain']['lo']:+.2f}, {c['gain']['hi']:+.2f}]  Δregr {c['regr']['mean']:+.3f} "
                   f"Δbugs {c['bugs']['mean']:+.3f}  families {json.dumps({f: round(x, 2) for f, x in c['family_gain'].items()})}")
