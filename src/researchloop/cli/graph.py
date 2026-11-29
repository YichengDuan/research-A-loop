"""`researchloop graph ...`: Phase 4 causal hypothesis graph commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import typer

from researchloop.config import load_config

graph_app = typer.Typer(no_args_is_help=True, help="Phase 4 hypothesis graph: inspect, factorials, "
                                                    "discrimination, simulation")
ConfigOpt = typer.Option("researchloop.yaml", "--config", "-c")


def _echo(obj: Any) -> None:
    typer.echo(json.dumps(obj, indent=2, default=str))


def _ctx(config: str):
    from researchloop.scheduler.queue import Scheduler
    from researchloop.storage.sqlite import Store

    cfg = load_config(config)
    store = Store(cfg.state_dir / "state.db")
    return cfg, store, Scheduler(store, cfg)


@graph_app.command("show")
def show(run_id: str = typer.Argument(..., help="Run id (or a graph study label)"), config: str = ConfigOpt,
         facts_only: bool = typer.Option(False, "--facts", help="Only supported/refuted claims with evidence")) -> None:
    """Summary and findings of one run's hypothesis graph."""
    from researchloop.hypgraph.graph import GraphStore
    from researchloop.storage.sqlite import Store

    cfg = load_config(config)
    g = GraphStore(Store(cfg.state_dir / "state.db"), run_id).load()
    _echo(g.facts() if facts_only else {"summary": g.summary(), "facts": g.facts()})


@graph_app.command("export")
def export(run_id: str, config: str = ConfigOpt, out: Path = typer.Option(..., "-o")) -> None:
    """Write the full graph (nodes, edges, evidence, versions, audit) as versioned JSON."""
    from researchloop.hypgraph.graph import GraphStore, dumps_graph
    from researchloop.storage.sqlite import Store

    cfg = load_config(config)
    out.write_text(dumps_graph(GraphStore(Store(cfg.state_dir / "state.db"), run_id).load()))
    typer.echo(f"-> {out}")


@graph_app.command("factorial")
def factorial(config: str = ConfigOpt, a: str = typer.Option(..., help='Optimization A as JSON: {"name":..,'
                                                                       '"params":{..}}'),
              b: str = typer.Option(..., help="Optimization B as JSON"),
              blocks: int = typer.Option(3), tag: str = typer.Option("fx", help="Experiment id prefix (idempotent)"),
              label: str = typer.Option("graph-study", help="Graph label the result is recorded under"),
              gpu: Optional[list[str]] = typer.Option(None, help="Pin GPU UUID(s)"),
              base_params: str = typer.Option("{}", help="Benchmark params for every cell (JSON)"),
              out: Optional[Path] = typer.Option(None, "-o")) -> None:
    """M4.2: 2x2 factorial of two optimizations on the frozen benchmark (each cell a commit), interaction
    estimate, combination proposal; recorded in the graph as a local controlled design."""
    from researchloop.hypgraph.runner import BenchRunner, record_factorial, run_factorial

    cfg, store, ex = _ctx(config)
    A, B = json.loads(a), json.loads(b)
    runner = BenchRunner(cfg, store, ex, label, base_params=json.loads(base_params), gpu_uuids=gpu or None)
    res = run_factorial(runner, A, B, blocks=blocks, tag=tag)
    if res["estimate"] is not None:
        res["graph"] = record_factorial(store, label, runner, A, B, res)
    if out:
        out.write_text(json.dumps(res, indent=1, default=str))
    _echo({k: res.get(k) for k in ("precheck", "proposal")} | {"estimate": {
        k: (res["estimate"] or {}).get(k) for k in ("verdict", "delta", "ci_low", "ci_high", "pct_vs_00",
                                                    "additive_prediction_pct", "combo_gain", "combo_ci")}})


@graph_app.command("discriminate")
def discriminate(config: str = ConfigOpt, spec: Path = typer.Option(..., help="JSON: hypotheses, options "
                                                                              "(params, predictions, cost)"),
                 tag: str = typer.Option("dx"), label: str = typer.Option("graph-study"),
                 gpu: Optional[list[str]] = typer.Option(None), reps: int = typer.Option(2),
                 strategy: str = typer.Option("active"), out: Optional[Path] = typer.Option(None, "-o")) -> None:
    """M4.1 online: measure the intervention that best separates the competing hypotheses, update, repeat,
    then record the conclusion (supported only with posterior >= support_at and controlled evidence)."""
    from researchloop.hypgraph.graph import GraphStore
    from researchloop.hypgraph.policy import HypothesisGraphPolicy
    from researchloop.hypgraph.runner import BenchRunner, _cfg_on, measure_options, replay_discrimination

    cfg, store, ex = _ctx(config)
    sp = json.loads(spec.read_text())
    runner = BenchRunner(cfg, store, ex, label, base_params=sp.get("base_params", {}), gpu_uuids=gpu or None)
    obs: dict[str, float | None] = {}
    exps: dict[str, list[str]] = {}
    while True:  # online: each step measures only the option the policy picks next
        r = replay_discrimination(sp, obs, strategy)
        pending = [o for o in r["measured"] if o not in obs]
        if not pending:
            break
        oid = pending[0]
        m = measure_options(runner, [o for o in sp["options"] if o["option_id"] == oid], reps=reps, tag=tag)
        obs[oid] = m["observations"][oid]
        exps[oid] = m["experiments"][oid]
        typer.echo(f"measured {oid}: effect {obs[oid]}", err=True)
    final = replay_discrimination(sp, obs, strategy)
    gs = GraphStore(store, label)
    pol = HypothesisGraphPolicy(_cfg_on(cfg), gs.load())
    rec = pol.record_discrimination(final["_disc"], {h: sp.get("labels", {}).get(h, h) for h in sp["hypotheses"]},
                                    runner.scope(), exps)
    with store.tx():
        gs.save(pol.g)
    doc = {"observations": obs, "measured": final["measured"], "conclusion": final["conclusion"], "graph": rec}
    if out:
        out.write_text(json.dumps(doc, indent=1, default=str))
    _echo(doc)


@graph_app.command("simulate")
def simulate(study: str = typer.Option("all", help="a | b | c | all"), seeds: int = typer.Option(100),
             start: int = typer.Option(0), out: Optional[Path] = typer.Option(None, "-o")) -> None:
    """Synthetic worlds with known causal structure (no GPU, no LLM); prints per-strategy summaries."""
    from researchloop.hypgraph import sim

    ss = list(range(start, start + seeds))
    res: dict[str, Any] = {}
    for name, fn, summ in (("a", sim.study_a, sim.summarize_a), ("b", sim.study_b, sim.summarize_b),
                           ("c", sim.study_c, sim.summarize_c)):
        if study in (name, "all"):
            res[name] = summ(fn(ss))
    if out:
        out.write_text(json.dumps(res, indent=1))
    _echo(res)
