"""Read one consistent run snapshot without starting a driver or migrating the database."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile


def snapshot(db: Path, run_id: str | None = None) -> dict:
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        con.row_factory = sqlite3.Row
        con.execute("BEGIN")
        r = con.execute("SELECT * FROM runs WHERE run_id=? OR ? IS NULL ORDER BY created_at DESC LIMIT 1",
                        (run_id, run_id)).fetchone()
        if r is None:
            raise ValueError("no matching run")
        rid = r["run_id"]

        def rows(sql):
            return [dict(row) for row in con.execute(sql, (rid,))]

        cfg = json.loads(r["config_json"])
        ec = cfg.get("evidence", {})
        info = json.loads(r["baseline_info_json"] or "{}")
        devices = {g["uuid"]: g["name"] for g in info.get("environment", {}).get("gpus", [])}
        protocol = dict(goal=r["goal"], objective=cfg["metrics"]["objective"],
                        constraints=cfg["metrics"].get("constraints", []), budget=cfg["budget"],
                        policy=ec.get("policy", "linear_v1"), stats=ec.get("stats"), config_hash=r["config_hash"],
                        max_peak_vram_mb=cfg["metrics"].get("max_peak_vram_mb"),
                        frozen={Path(k).name: v for k, v in info.get("frozen_files", {}).items()})
        run = {k: r[k] for k in ("run_id", "status", "state", "current_iteration", "stop_reason", "baseline_commit",
                                  "best_commit", "best_iteration", "agent_calls", "gpu_seconds")}
        run["best_metrics"] = json.loads(r["best_metrics_json"] or "{}")
        records = {"RUN": run, "PROTOCOL": protocol}
        for it in rows("SELECT i.*,h.body_json FROM iterations i LEFT JOIN hypotheses h "
                       "ON i.run_id=h.run_id AND i.iteration_id=h.iteration_id WHERE i.run_id=? ORDER BY i.idx"):
            ev = json.loads(it["evidence_json"] or "{}")
            records[f"I{it['idx']}"] = dict(iteration=it["idx"], state=it["state"], parent=it["parent_commit"],
                commit=it["candidate_commit"], hypothesis=json.loads(it["body_json"] or "{}"),
                evaluation=json.loads(it["evaluation_json"] or "{}"), paired=ev.get("paired"),
                reference=ev.get("reference_commit"), reused_from=ev.get("reused_from_iteration"),
                review=json.loads(it["review_json"] or "{}"), decision=it["decision"], direction=it["next_direction"])
        for i, t in enumerate(rows("SELECT i.idx AS iteration,t.role,t.harness,t.kind,t.status,t.result_json "
                                   "FROM agent_tasks t LEFT JOIN iterations i USING(iteration_id) "
                                   "WHERE t.run_id=? ORDER BY t.created_at,t.task_id"), 1):
            output = json.loads(t.pop("result_json") or "{}")
            t["summary"] = output.get("summary") or output.get("failure_reason")
            if t["kind"] == "review":
                t["verdict"], t["findings"] = output.get("verdict"), output.get("findings", [])
            records[f"A{i}"] = t
        for d in rows("SELECT d.id,i.idx AS iteration,d.proposed,d.final,d.rationale,d.override_reason "
                      "FROM decisions d JOIN iterations i USING(iteration_id) WHERE d.run_id=? ORDER BY d.id"):
            records[f"D{d.pop('id')}"] = d
        for i, e in enumerate(rows("SELECT e.experiment_id,i.idx AS iteration,e.kind,e.status,e.spec_json,e.result_json,"
                                   "o.fidelity,o.arm,o.pair,o.attempt FROM experiments e "
                                   "LEFT JOIN iterations i USING(iteration_id) LEFT JOIN evidence_observations o "
                                   "ON e.experiment_id=o.experiment_id AND o.reused_from IS NULL "
                                   "WHERE e.run_id=? ORDER BY e.queued_at,e.experiment_id"), 1):
            spec = json.loads(e.pop("spec_json"))
            result = json.loads(e.pop("result_json") or "{}")
            e.update(commit=spec.get("git_commit"), metrics=result.get("metrics", {}),
                     devices=[devices.get(uid, "unknown") for uid in result.get("gpu_uuids", [])],
                     elapsed_s=result.get("elapsed_time"), failure=result.get("failure_reason"))
            if "seconds" in spec.get("benchmark_params", {}):
                e["budget_seconds"] = spec["benchmark_params"]["seconds"]
            records[f"E{i}"] = e
        return records


def value(x):
    if x is None:
        return "—"
    return f"{x:.6g}" if isinstance(x, float) else str(x)


def training_progress(db: Path, eid: str) -> str | None:
    """Display the last complete training heartbeat locally. It is never a scored result."""
    if not eid or Path(eid).name != eid or eid in (".", ".."):
        return None
    try:
        with (db.parent / "artifacts" / eid / "stdout.log").open("rb") as f:
            f.seek(max(0, f.seek(0, 2) - 8192))
            lines = f.read(8192).splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        try:
            item = json.loads(line)
            return (f"训练已用 {float(item['seconds']):.1f} 秒，完成 {int(item['steps'])} 步，"
                    f"最近一批训练损失 {float(item['loss']):.4f}。验证结果待测。")
        except (ValueError, TypeError, KeyError, OverflowError):
            continue
    return None


def render(records: dict, db: Path | None = None) -> str:
    run, protocol = records["RUN"], records["PROTOCOL"]
    objective = protocol["objective"]["name"]
    lines = ["# 研究日志", "", f"`{run['run_id']}` · **{run['status']}** · {run['state']}", "",
             protocol["goal"], "", f"当前保留版本 `{run['best_commit'] or '尚未确定'}`，"
             f"{objective} 为 {value(run['best_metrics'].get(objective))}。"
             f"已调用代理 {run['agent_calls']} 次，已结算 GPU 时间 {run['gpu_seconds']:.1f} 秒。", ""]
    if run["status"] == "needs_human":
        lines += ["## 需要人工判断", "", "请核对下方最近一次裁决和评审意见。" if run["state"] == "DECIDE"
                  else "运行在当前步骤受阻。先处理阻塞原因，再恢复该步骤。", ""]
    if run["stop_reason"]:
        lines += [run["stop_reason"], ""]
    if db:
        for ref, e in records.items():
            if ref.startswith("E") and e["status"] == "running":
                progress = training_progress(db, e["experiment_id"])
                if progress:
                    lines += [f"**{ref}**　{progress}", ""]
    labels = dict(problem="问题", proposed_change="假设与改动", expected_improvement="预期", expected_risks="风险",
                  experiment_plan="实验计划", acceptance_criteria="接受标准")
    for key, it in records.items():
        if not key.startswith("I"):
            continue
        lines += [f"## 第 {it['iteration']} 轮 · {it['decision'] or it['state']}", "",
                  f"候选提交 `{it['commit'] or '待生成'}`", ""]
        for field, label in labels.items():
            if it["hypothesis"].get(field):
                lines += [f"**{label}**　{it['hypothesis'][field]}", ""]
        for ref, row in records.items():
            if row.get("iteration") != it["iteration"]:
                continue
            if ref.startswith("A"):
                lines += [f"- {ref}　{row['harness']} / {row['kind']}　{row['status']}　"
                          f"{row.get('verdict') or ''} {row['summary'] or ''}", *[
                              f"  - {finding}" for finding in row.get("findings", [])]]
        if it["evaluation"]:
            lines += ["", f"**测量判断**　{it['evaluation'].get('summary', '')}"]
        for ref, d in records.items():
            if ref.startswith("D") and d["iteration"] == it["iteration"]:
                lines += ["", f"**{ref}　{d['proposed']} → {d['final']}**　{d['rationale']}"]
                if d["override_reason"]:
                    lines += ["", d["override_reason"]]
        lines.append("")
    lines += ["## 实验记录", "", f"| 编号 | 实验 | 状态 | {objective} | 耗时（秒） |",
              "|---|---|---|---:|---:|"]
    for ref, e in records.items():
        if ref.startswith("E"):
            lines.append(f"| {ref} | `{e['experiment_id']}` | {e['status']} | "
                         f"{value(e['metrics'].get(objective))} | {value(e['elapsed_s'])} |")
    for ref, e in records.items():
        if ref.startswith("E") and e["failure"]:
            lines += ["", f"{ref}　{e['failure']}"]
    return "\n".join(lines) + "\n"


def replace_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        f.write(text)
    Path(f.name).replace(path)
