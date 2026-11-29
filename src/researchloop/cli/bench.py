"""`researchloop bench ...`: Phase 7 ResearchLoopBench (ADR-0007).

Contracts, conformance, ledgers, leakage checks, oracle tables, scored real loop runs and simulated tasks.
External to the runtime: nothing here changes how a run behaves.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import typer

bench_app = typer.Typer(no_args_is_help=True, help="Phase 7 ResearchLoopBench: task contracts, resource ledger, "
                                                   "oracle-scored real tasks, simulated tasks, paired comparisons")


def _echo(obj: Any) -> None:
    typer.echo(json.dumps(obj, indent=2, default=str))


def _contracts() -> list[tuple[Any, Path]]:
    from researchloop.bench.contract import load_contract
    from researchloop.bench.real import TASKS_DIR

    return [(load_contract(p), p.parent) for p in sorted(TASKS_DIR.glob("*/contract.yaml"))]


@bench_app.command("list")
def list_cmd() -> None:
    """Tasks of the suite: id, category, kind, contract hash, static validity."""
    from researchloop.bench.contract import validate

    for c, _ in _contracts():
        v = validate(c)
        typer.echo(f"{c.task_id:22s} {c.category:13s} {c.kind:9s} {c.content_hash()[:12]}  "
                   f"{'valid' if not v else '; '.join(v)}")


@bench_app.command("show")
def show(task: str) -> None:
    """Print a task contract."""
    from researchloop.bench.real import load

    c, _ = load(task)
    _echo(c.model_dump(mode="json") | {"content_hash": c.content_hash()})


@bench_app.command("validate")
def validate_cmd(task: Optional[list[str]] = typer.Argument(None)) -> None:
    """Static contract rules, plus (real tasks) the evaluator hash and baseline tree against the files."""
    from researchloop.bench.contract import baseline_tree, sha256_file, validate

    bad = 0
    for c, d in _contracts():
        if task and c.task_id not in task:
            continue
        v = validate(c)
        if c.kind == "real":
            for rel, h in c.environment.frozen_hashes.items():
                if sha256_file(d / rel) != h:
                    v.append(f"{rel} sha256 differs from the contract")
            if baseline_tree(d) != c.baseline.ref:
                v.append("baseline tree hash differs from the contract")
        bad += bool(v)
        typer.echo(f"{c.task_id}: {'ok' if not v else '; '.join(v)}")
    raise typer.Exit(1 if bad else 0)


@bench_app.command("check")
def check_cmd(task: str, config: str = typer.Option(..., "--config", "-c"),
              instance: Optional[str] = typer.Option(None)) -> None:
    """Does a project config (and its repo) enforce a task contract?"""
    from researchloop.bench.contract import check_project
    from researchloop.bench.real import load
    from researchloop.config import load_config

    c, _ = load(task)
    cfg = load_config(config)
    v = check_project(c, cfg, cfg.repo_path, instance)
    _echo({"task": c.task_id, "conforms": not v, "violations": v})
    raise typer.Exit(1 if v else 0)


@bench_app.command("ledger")
def ledger_cmd(run_id: str, db: Optional[Path] = typer.Option(None, help="state.db"),
               config: Optional[str] = typer.Option(None, "--config", "-c")) -> None:
    """Resource ledger of a real run (unknown costs are reported as missing, never zero)."""
    from researchloop.bench.ledger import from_run_db

    if db is None:
        from researchloop.config import load_config

        if config is None:
            raise typer.BadParameter("pass --db or --config")
        db = load_config(config).state_dir / "state.db"
    _echo(from_run_db(db, run_id).to_dict())


@bench_app.command("leakage")
def leakage_cmd(task: Optional[str] = typer.Option(None, help="check a contract's instance splits"),
                memory_db: Optional[Path] = typer.Option(None, help="Phase 5 memory DB"),
                final_runs: Optional[str] = typer.Option(None, help="comma-separated final run ids"),
                rsi_db: Optional[Path] = typer.Option(None, help="Phase 6 registry DB"),
                rsi_run: Optional[str] = typer.Option(None)) -> None:
    """Split-isolation checks: instance ids and similar variants, memory holding final runs, meta final set."""
    from researchloop.bench import leakage as L

    out: list[dict[str, str]] = []
    if task:
        from researchloop.bench.real import load

        c, _ = load(task)
        out += L.check_instances(c.instances, c.similarity_keys)
    if memory_db and final_runs:
        out += L.check_memory(memory_db, final_runs.split(","))
    if rsi_db and rsi_run:
        from researchloop.rsi.registry import Registry

        out += L.check_meta_final(Registry(rsi_db).events(rsi_run))
    _echo({"findings": out})
    raise typer.Exit(1 if any(f["severity"] == "error" for f in out) else 0)


@bench_app.command("oracle")
def oracle_cmd(task: str, instance: str = typer.Option(...), device: Optional[str] = typer.Option(None),
               gpu: Optional[str] = typer.Option(None, help="GPU UUID (default: resolved from the instance device)"),
               rounds: int = typer.Option(5), levels: str = typer.Option("2,4"), session: str = typer.Option("s1"),
               work: Path = typer.Option(..., help="work dir (repo, state, config dirs)"),
               out: Path = typer.Option(..., "-o"), python: Optional[str] = typer.Option(None)) -> None:
    """Measure the task's whole knob space with the frozen evaluator (randomized alternating rounds)."""
    from researchloop.bench import real as R

    c, d = R.load(task)
    inst = R.instance(c, instance)
    uuid = gpu or R.resolve_gpu(device or inst.attrs["device"])
    raw = R.oracle_collect(c, d, instance, uuid, work, python=python or R.python_for_tasks(), rounds=rounds,
                           levels=tuple(int(x) for x in levels.split(",")), session=session)
    out.parent.mkdir(parents=True, exist_ok=True)
    tab = {lv: R.oracle_table(c, raw, int(lv)) for lv in levels.split(",")}
    out.write_text(json.dumps({"task": c.task_id, "instance": instance, "gpu": uuid, "session": session,
                               "contract_hash": c.content_hash(), "raw": raw, "tables": tab}, default=str))
    for k, row in tab[levels.split(",")[-1]]["configs"].items():
        typer.echo(f"{k:55s} {row.get('utility', float('nan')):7.2f}% valid={row.get('valid')}")


@bench_app.command("run")
def run_cmd(task: str, instance: str = typer.Option(...), oracle: Path = typer.Option(..., help="oracle JSON"),
            policy: str = typer.Option("linear_v1"), overlay: str = typer.Option("{}", help="evidence overlay JSON"),
            rep: int = typer.Option(0, help="proposal-order seed"), work: Path = typer.Option(...),
            gpu: Optional[str] = typer.Option(None), python: Optional[str] = typer.Option(None),
            out: Optional[Path] = typer.Option(None, "-o")) -> None:
    """Run the real loop on a task instance (fixed mock proposer) and score it against an oracle."""
    from researchloop.bench import real as R

    c, d = R.load(task)
    inst = R.instance(c, instance)
    uuid = gpu or R.resolve_gpu(inst.attrs["device"])
    ov = json.loads(overlay)
    info = R.run_loop(c, d, instance, uuid, work, python=python or R.python_for_tasks(), policy=policy,
                      overlay=ov, rep=rep, name=f"rlb-{c.task_id}-{policy}-{rep}")
    raw = json.loads(oracle.read_text())["raw"]
    rec = R.score_run(c, info, raw, policy)
    if out:
        out.write_text(json.dumps(rec.to_dict(), default=str))
    _echo({k: v for k, v in rec.to_dict().items() if k in ("utility", "curve", "reliability", "extra")})


@bench_app.command("simulate")
def simulate_cmd(task: str = typer.Argument(..., help="sim-evidence | sim-search | sim-diagnosis | sim-memory"),
                 policies: Optional[str] = typer.Option(None, help="comma-separated (default: the task's matrix)"),
                 n: int = typer.Option(40, help="instances"), split: str = typer.Option("dev"),
                 workers: Optional[int] = typer.Option(None), out: Optional[Path] = typer.Option(None, "-o")) -> None:
    """Run a simulated task under the unified metrics and print the per-policy summary."""
    from researchloop.bench import analysis as A
    from researchloop.bench import sims as S
    from researchloop.rsi.tasks import task_dict

    jobs: list[tuple[str, tuple[Any, ...]]] = []
    if task == "sim-evidence":
        pols = policies.split(",") if policies else list(S.P2_POLICIES)
        for t in S.p2_tasks(split, n):
            jobs += [("p2", (task_dict(t), p, 0, 1.0)) for p in pols]
    elif task == "sim-search":
        pols = policies.split(",") if policies else S.P4C_STRATEGIES
        base = 69000 if split == "dev" else S.P4C_SEED0
        jobs = [("p4c", (base + i, p, 1.0, split)) for i in range(n) for p in pols]
    elif task == "sim-diagnosis":
        pols = policies.split(",") if policies else S.P4A_STRATEGIES
        base = 69000 if split == "dev" else S.P4C_SEED0
        jobs = [("p4a", (base + i, p, split)) for i in range(n) for p in pols]
    elif task == "sim-memory":
        pols = policies.split(",") if policies else S.P5_POLICIES
        base = 49000 if split == "dev" else S.P5_SEED0
        jobs = [("p5", (base + i, 6, S.P5_BUDGETS, pols, split)) for i in range(n)]
    else:
        raise typer.BadParameter(f"unknown simulated task {task!r}")
    recs = S.run_jobs(jobs, workers)
    if out:
        out.write_text("\n".join(json.dumps(r.to_dict()) for r in recs) + "\n")
    summ = A.summarize(recs, reliability=sorted({k for r in recs for k in r.reliability}))
    typer.echo(A.table(summ, [("utility", "utility"), ("AUC", "auc"), ("u@50%", "u@50%"),
                              ("reached", "ttt.reached"), ("RMST", "ttt.rmst"), ("GPU-s", "cost:gpu_device_s")]))


@bench_app.command("compare")
def compare_cmd(records: Path, a: str, b: str, metric: str = typer.Option("utility")) -> None:
    """Paired comparison a - b over a records file (JSON lines), clustered by instance."""
    from researchloop.bench import analysis as A
    from researchloop.bench.record import CampaignRecord

    recs = [CampaignRecord.from_dict(json.loads(x)) for x in records.read_text().splitlines() if x.strip()]
    keys = {"utility": A.utility, "auc": A.auc, "ttt": A.ttt_frac, "reached": A.reached}
    fn = keys.get(metric) or (A.rel(metric[4:]) if metric.startswith("rel:") else A.cost(metric[5:]))
    _echo(A.compare(recs, a, b, fn))
