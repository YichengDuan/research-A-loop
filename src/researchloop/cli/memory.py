"""`researchloop memory ...`: Phase 5 research memory (ingest, inspect, retrieve, probe, lifecycle)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Optional

import typer

memory_app = typer.Typer(no_args_is_help=True, help="Phase 5 research memory: ingest real runs, inspect, "
                                                    "retrieve, transfer probes, retract/purge")
NsOpt = typer.Option(None, "--namespace", "-n", help="Namespace (default: project name of --config, else 'default')")
DbOpt = typer.Option(None, "--memory-db", help="Memory DB path (default: memory.path of --config, else XDG data)")


def _echo(obj: Any) -> None:
    typer.echo(json.dumps(obj, indent=2, default=str))


def _store(config: str | None, memory_db: str | None):
    from researchloop.memory.config import MemoryConfig
    from researchloop.memory.store import MemoryStore

    mc = MemoryConfig()
    if config:
        from researchloop.config import load_config

        mc = load_config(config).memory
    return MemoryStore(Path(memory_db) if memory_db else mc.db_path())


def _ns(namespace: str | None, config: str | None) -> str:
    if namespace:
        return namespace
    if config:
        from researchloop.config import load_config

        cfg = load_config(config)
        return cfg.memory.namespace or cfg.project.name
    return "default"


def _gpu_name(uuid: str | None) -> str | None:
    if not uuid:
        return None
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            h = pynvml.nvmlDeviceGetHandleByUUID(uuid.encode() if isinstance(uuid, str) else uuid)
            n = pynvml.nvmlDeviceGetName(h)
            return n.decode() if isinstance(n, bytes) else n
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001
        return None


@memory_app.command("ingest")
def ingest(db: list[Path] = typer.Option([], "--db", help="Run state DB(s) to ingest (read-only)"),
           config: Optional[str] = typer.Option(None, "--config", "-c", help="Ingest this project's state DB"),
           run: list[str] = typer.Option([], "--run", help="Only these run ids"),
           phase4: Optional[Path] = typer.Option(None, "--phase4", help="Phase 4 real-check results JSON"),
           family: Optional[str] = typer.Option(None, help="Workload family override"),
           namespace: Optional[str] = NsOpt, memory_db: Optional[str] = DbOpt) -> None:
    """Extract observations from real runs and consolidate them into experiences."""
    from researchloop.memory.extract import from_phase4_real, from_state_db

    st, ns = _store(config, memory_db), _ns(namespace, config)
    dbs = list(db)
    if config:
        from researchloop.config import load_config

        dbs.append(load_config(config).state_dir / "state.db")
    out = {}
    for p in dbs:
        out[str(p)] = st.ingest(ns, from_state_db(p, family=family, run_ids=run or None))
    if phase4:
        out[str(phase4)] = st.ingest(ns, from_phase4_real(phase4))
    _echo({"namespace": ns, "ingested": out, "experiences": len(st.list(ns))})


@memory_app.command("list")
def list_cmd(namespace: Optional[str] = NsOpt, config: Optional[str] = typer.Option(None, "--config", "-c"),
             memory_db: Optional[str] = DbOpt, all_: bool = typer.Option(False, "--all", help="Include retracted")) -> None:
    st, ns = _store(config, memory_db), _ns(namespace, config)
    _echo([{"id": e.experience_id, "status": e.status.value, "kind": e.kind.value, "claim": e.claim,
            "conflict_dims": e.conflict_dims} for e in st.list(ns, include_retracted=all_)])


@memory_app.command("show")
def show(experience_id: str, namespace: Optional[str] = NsOpt,
         config: Optional[str] = typer.Option(None, "--config", "-c"), memory_db: Optional[str] = DbOpt) -> None:
    """One experience with all its evidence and audit trail."""
    st, ns = _store(config, memory_db), _ns(namespace, config)
    _echo({"experience": st.get(ns, experience_id).model_dump(mode="json"),
           "evidence": [x.model_dump(mode="json") for x in st.evidence(ns, experience_id)],
           "audit": st.audit(ns, experience_id)})


@memory_app.command("retrieve")
def retrieve_cmd(config: str = typer.Option("researchloop.yaml", "--config", "-c"),
                 gpu: Optional[str] = typer.Option(None, "--gpu", help="Target GPU UUID"),
                 base: str = typer.Option("", help="Techniques already applied, comma-separated"),
                 method: Optional[str] = typer.Option(None, help="structured|bm25|full_history|success_only"),
                 namespace: Optional[str] = NsOpt, memory_db: Optional[str] = DbOpt) -> None:
    """What memory would tell a coordinator on this config's target scope."""
    from researchloop.config import load_config
    from researchloop.memory.probe import target_scope
    from researchloop.memory.retrieve import RetrievalConfig, Target, retrieve

    cfg = load_config(config)
    st, ns = _store(config, memory_db), _ns(namespace, config)
    sc = target_scope(cfg, device_name=_gpu_name(gpu), device_uuid=gpu, code_hash=None, base_params={})
    sc = sc.model_copy(update={"base_techniques": sorted(t for t in base.split(",") if t)})
    tg = Target(scope=sc, capabilities=dict(cfg.memory.capabilities),
                query_text=" ".join([cfg.research.goal, sc.workload_family or "", sc.device_name or ""]))
    rc = dataclasses.replace(RetrievalConfig(top_k=cfg.memory.top_k),
                             **{f"use_{a}": False for a in cfg.memory.ablate})
    items = retrieve(st.readable(ns, [ns, *cfg.memory.read_namespaces]), tg, rc, method=method or cfg.memory.method)
    _echo({"target": sc.model_dump(mode="json"), "items": [dict(i.as_context(), score=round(i.score, 3),
                                                                excluded=i.excluded) for i in items]})


@memory_app.command("probe")
def probe_cmd(experience_id: str, config: str = typer.Option("researchloop.yaml", "--config", "-c"),
              gpu: Optional[str] = typer.Option(None, "--gpu", help="Pin the probe to this GPU UUID"),
              reps: Optional[int] = typer.Option(None, help="Paired replicates (default: the probe's)"),
              label: Optional[str] = typer.Option(None, help="Probe label (idempotent experiment ids)"),
              ingest: bool = typer.Option(True, help="Record the result as probe evidence"),
              namespace: Optional[str] = NsOpt, memory_db: Optional[str] = DbOpt) -> None:
    """Run an experience's declared transfer probe on this config's frozen benchmark (via the scheduler)."""
    from researchloop.config import load_config
    from researchloop.memory.probe import run_probe
    from researchloop.scheduler.queue import Scheduler
    from researchloop.storage.sqlite import Store

    cfg = load_config(config)
    st, ns = _store(config, memory_db), _ns(namespace, config)
    e = st.get(ns, experience_id)
    if e.verification.procedure is None:
        raise typer.BadParameter("this experience has no parameter-level probe; only a full measurement can verify it")
    spec = e.verification.procedure
    if reps:
        spec = spec.model_copy(update={"reps": reps})
    store = Store(cfg.state_dir / "state.db")
    lab = label or f"probe-{experience_id}-{(gpu or 'any')[-8:]}"
    obs = run_probe(cfg, store, Scheduler(store, cfg), spec, label=lab, gpu_uuids=[gpu] if gpu else None,
                    device_name=_gpu_name(gpu), techniques=e.techniques)
    res = st.ingest(ns, [obs.model_copy(update={"workload_family": e.workload_family})]) if ingest else None
    _echo({"probe": obs.evidence.model_dump(mode="json"), "ingested": res})


@memory_app.command("retract")
def retract(experience_id: str, reason: str = typer.Option(..., "--reason"), namespace: Optional[str] = NsOpt,
            config: Optional[str] = typer.Option(None, "--config", "-c"), memory_db: Optional[str] = DbOpt) -> None:
    st, ns = _store(config, memory_db), _ns(namespace, config)
    _echo(st.retract(ns, experience_id, reason).model_dump(mode="json")["history"][-1])


@memory_app.command("grant")
def grant(owner: str, reader: str, memory_db: Optional[str] = DbOpt) -> None:
    """Let namespace READER read OWNER's experiences."""
    _store(None, memory_db).grant(owner, reader)
    _echo({"granted": {"owner": owner, "reader": reader}})


@memory_app.command("revoke")
def revoke(owner: str, reader: str, memory_db: Optional[str] = DbOpt) -> None:
    _store(None, memory_db).revoke(owner, reader)
    _echo({"revoked": {"owner": owner, "reader": reader}})


@memory_app.command("purge")
def purge(namespace: str, yes: bool = typer.Option(False, "--yes", help="Required: this deletes permanently"),
          memory_db: Optional[str] = DbOpt) -> None:
    """Permanently delete a namespace's experiences and evidence (privacy / revocation)."""
    if not yes:
        raise typer.BadParameter("purge deletes permanently; pass --yes")
    _echo({"purged": namespace, "experiences": _store(None, memory_db).purge(namespace)})


@memory_app.command("stale")
def stale(driver: Optional[str] = typer.Option(None), python: Optional[str] = typer.Option(None),
          namespace: Optional[str] = NsOpt, config: Optional[str] = typer.Option(None, "--config", "-c"),
          memory_db: Optional[str] = DbOpt) -> None:
    """Experiences never measured under this driver/python (retest before relying on them)."""
    env = {k: v for k, v in (("nvidia_driver", driver), ("python", python)) if v}
    st, ns = _store(config, memory_db), _ns(namespace, config)
    _echo(st.stale_report(ns, env))
