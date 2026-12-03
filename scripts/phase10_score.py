"""Summarize completed pilot cells without publishing prompts, transcripts or machine identifiers."""
from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import phase9_system as p9
from researchloop.bench import metrics, real
from researchloop.bench.contract import check_project
from researchloop.config import Config, load_config


def usage(path: Path) -> dict[str, int | None]:
    """Count only responses to session/prompt. Replayed history is excluded."""
    fields = ("inputTokens", "outputTokens", "cachedReadTokens", "totalTokens")
    requests = set()
    responses = {}
    if path.is_file():
        with path.open() as lines:
            for line in lines:
                item = json.loads(line)
                msg = item["msg"]
                if item["dir"] == "out" and msg.get("method") == "session/prompt":
                    requests.add(msg["id"])
                elif item["dir"] == "in" and msg.get("id") in requests and "result" in msg:
                    responses[msg["id"]] = (msg["result"] or {}).get("usage") or {}
    totals = {}
    for field in fields:
        counts = [responses.get(k, {}).get(field) for k in requests]
        totals[field] = sum(counts) if counts and all(isinstance(v, int) for v in counts) else None
    return totals


def score(path: Path) -> dict:
    rd = path.parent
    task, arm, device = rd.parent.name, rd.name, rd.parent.parent.name
    result = json.loads(path.read_text())
    rid = result["run_id"]
    db = rd.parent.parent / "state/state.db"
    repo = rd / "repo"
    c, table, raw = p9.load_oracle("rlbench2", task, device)
    cfg = load_config(repo / "researchloop.yaml")
    instance = p9.iid(device)
    archive = p9.work_root("rlbench2") / device / f"oracle-s1-{task}.json"
    meta = json.loads(archive.read_text())
    if meta["contract_hash"] != c.content_hash() or meta["instance"] != instance or meta["task"] != task:
        raise ValueError(f"oracle does not match task contract and instance: {archive}")
    violations = check_project(c, cfg, repo, instance)
    if violations:
        raise ValueError(violations)
    rec = real.score_run(c, dict(db=str(db), repo=str(repo), run_id=rid, instance=instance, rep=0,
                                 wall_s=result["wall_s"]), raw, arm, table)
    calls = []
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as con:
        saved, status, start = con.execute(
            "SELECT config_json,status,created_at FROM runs WHERE run_id=?", (rid,)).fetchone()
        if Config.from_snapshot(json.loads(saved)).snapshot() != cfg.snapshot() or status != result["status"]:
            raise ValueError(f"run changed since pilot completion: {rid}")
        decisions = [dict(iteration=idx, proposed=proposed, final=final) for idx, proposed, final in con.execute(
            "SELECT i.idx,d.proposed,d.final FROM decisions d JOIN iterations i USING(iteration_id) "
            "WHERE d.run_id=? ORDER BY d.id", (rid,))]
        first = con.execute("SELECT min(created_at) FROM decisions WHERE run_id=? AND final='ACCEPT'", (rid,)).fetchone()[0]
        for role, kind, status, ext, elapsed, hinted in con.execute(
                "SELECT role,kind,status,external_json,finished_at-created_at, "
                "json_type(request_json,'$.context.exploration') IS NOT NULL FROM agent_tasks "
                "WHERE run_id=? ORDER BY created_at", (rid,)):
            data = json.loads(ext or "{}")
            calls.append(dict(role=role, kind=kind, status=status, exploration=bool(hinted),
                              seconds=None if elapsed is None else round(elapsed, 2),
                              resumed=data.get("resumed_via"), usage=usage(Path(data.get("transcript", "")))))
        iterations = []
        for idx, decision, params, evidence, evaluation, review in con.execute(
                "SELECT idx,decision,tunable_params_json,evidence_json,evaluation_json,review_json "
                "FROM iterations WHERE run_id=? ORDER BY idx", (rid,)):
            ev = json.loads(evidence or "{}")
            check = json.loads(evaluation or "{}")
            rv = json.loads(review or "{}")
            iterations.append(dict(iteration=idx, decision=decision, params=json.loads(params or "{}"),
                                   pairs=ev.get("paired", {}).get("n"), confirmation=ev.get("paired", {}).get("confirmation"),
                                   fast_accept=ev.get("paired", {}).get("fast_accept"),
                                   constraints=check.get("all_constraints_passed"),
                                   review=rv.get("verdict"), statistical_only=rv.get("statistical_only")))
    if sum(i["decision"] == "ACCEPT" for i in iterations) != len(rec.curve):
        raise ValueError("missing oracle score for an accepted candidate")
    settings = dict(max_iterations=cfg.budget.max_iterations, patience=cfg.budget.no_progress_iterations,
                    diversify=cfg.research.diversify_before_stop,
                    directed_grace=cfg.budget.directed_grace, reuse=cfg.agents.reuse_coordinator_session,
                    full_first=cfg.evidence.fidelity.full_first, own_pairs=cfg.evidence.stats.min_own_pairs_accept,
                    confirm=cfg.evidence.routing.confirm_statistical_concerns,
                    strong_effect_min_df=cfg.evidence.stats.strong_effect_min_df)
    return dict(task=task, arm=arm, device=device, contract_hash=c.content_hash(), status=result["status"],
                settings=settings, decisions=decisions,
                stop_reason=result["stop_reason"], first_accept_wall_s=None if first is None else round(first-start, 2),
                wall_s=round(result["wall_s"], 2), gpu_s=round(result["gpu_s"], 2),
                curve=rec.curve, utility=rec.utility, auc=metrics.auc(rec.curve, rec.budget),
                oracle_best=rec.extra["oracle_best_utility"], reliability=rec.reliability,
                iterations=iterations, calls=calls)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("device_dir", type=Path, help="pilot output directory ending in the device name")
    args = ap.parse_args()
    files = sorted(args.device_dir.resolve().glob("*/*/result.json"))
    if not files:
        ap.error("no completed cells")
    print(json.dumps([score(p) for p in files], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
