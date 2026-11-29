#!/usr/bin/env python3
"""ResearchLoop trace viewer: a non-system phase (docs/roadmap/N1_trace_viewer.md).

Shows the trace of one research loop: the loop states, what each harness did (ACP permissions,
tool calls, tokens, transcript), the GPU experiments, the evaluations and the decisions.

Isolation contract: Python standard library only, never imports `researchloop`, opens the state
DB read-only (`mode=ro` + `query_only`), reads files only when the DB names them and they lie
under that DB's state directory, and binds to 127.0.0.1 by default.

    python3 tools/traceview/traceview.py runs   [--db PATH ...]
    python3 tools/traceview/traceview.py serve  [--db PATH ...] [--port 8765]
    python3 tools/traceview/traceview.py export --db PATH [--run ID] -o trace.html
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import parse_qs, quote, urlparse

HERE = Path(__file__).resolve().parent
INDEX = HERE / "index.html"
SCHEMA = 1
CLIP = 4000          # max chars of one text field sent to the browser
MAX_STEPS = 600      # max condensed transcript steps per agent task
LOG_TAIL = 6000      # bytes of an experiment log tail

# Phase 6 RSI may change only these Phase 2 evidence knobs (rsi-surface-1, docs/ADR-0006); values are the
# Phase 2 defaults. An RSI policy reaches a run only as values merged into its `evidence:` config block,
# and the runtime records no provenance, so the viewer reports knobs that differ from these defaults.
RSI_KNOB_DEFAULTS: dict[str, Any] = {
    "ablate": [], "anti_thrash.reuse_identical": True, "anti_thrash.stop_after": 4, "anti_thrash.switch_after": 2,
    "fidelity.audit_rate": 0.25, "fidelity.min_pairs_for_model": 3, "fidelity.prior_noise_pct": 5.0,
    "fidelity.prune_probability": 0.1, "routing.audit_rate": 0.0, "routing.conflict_sigma": 3.0, "routing.mode": "auto",
    "scoring.continue_threshold": 2.0, "scoring.info_gain_weight": 1.0, "scoring.opportunity_cost": True,
    "scoring.prior_effect_sd_pct": 10.0, "stats.accept_rule": "significant_and_min", "stats.alpha": 0.05,
    "stats.max_pairs": 4, "stats.min_df_accept": 3, "stats.min_pairs": 1, "stats.pairing": "always",
    "stats.prior_noise_pct": 3.0, "stats.unpaired_noise_pct": 6.0,
}


def rsi_tuned(evidence: Any) -> dict[str, Any] | None:
    """RSI-mutable evidence knobs whose value differs from the Phase 2 default (None: no evidence layer)."""
    if not isinstance(evidence, dict) or not evidence:
        return None
    out = {}
    for path, default in RSI_KNOB_DEFAULTS.items():
        v: Any = evidence
        for part in path.split("."):
            v = v.get(part) if isinstance(v, dict) else None
        if v is None:
            continue
        same = sorted(v) == sorted(default) if isinstance(v, list) else (
            abs(v - default) <= 1e-12 * max(1.0, abs(default)) if isinstance(v, float) else v == default)
        if not same:
            out[path] = {"value": v, "default": default}
    return out


# ---------------------------------------------------------------- read-only access
def connect_ro(db: Path) -> sqlite3.Connection:
    """Open the DB so that no statement can modify it (URI mode=ro and PRAGMA query_only)."""
    con = sqlite3.connect(f"file:{quote(str(db))}?mode=ro", uri=True, timeout=5)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA query_only=ON")
    return con


@contextmanager
def ro(db: Path) -> Iterator[sqlite3.Connection]:
    con = connect_ro(db)
    try:
        yield con
    finally:
        con.close()


def discover(paths: list[str] | None) -> list[Path]:
    """State DBs to offer: the given files/dirs, else every ~/.local/state/researchloop/*/state.db."""
    if paths:
        out = [Path(p).expanduser() for p in paths]
        out = [p / "state.db" if p.is_dir() else p for p in out]
    else:
        base = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "researchloop"
        out = sorted(base.glob("*/state.db"))
    return [p.resolve() for p in out if p.is_file()]


def _j(s: str | None) -> Any:
    if not s:
        return None
    try:
        return json.loads(s)
    except ValueError:
        return s


def clip(v: Any, n: int = CLIP) -> Any:
    """Bound every string inside a JSON value so one huge field cannot bloat the page."""
    if isinstance(v, str):
        return v if len(v) <= n else v[:n] + f"… [{len(v) - n} more chars]"
    if isinstance(v, list):
        return [clip(x, n) for x in v[:200]]
    if isinstance(v, dict):
        return {k: clip(x, n) for k, x in v.items()}
    return v


def under(path: str | os.PathLike | None, root: Path) -> Path | None:
    """`path` resolved, if it is an existing file under `root`; else None."""
    if not path:
        return None
    p = Path(path).resolve()
    return p if p.is_file() and p.is_relative_to(root.resolve()) else None


def _cols(con: sqlite3.Connection, table: str) -> set[str]:
    return {r[1] for r in con.execute(f"PRAGMA table_info({table})")}


# ---------------------------------------------------------------- queries
def list_runs(db: Path) -> list[dict[str, Any]]:
    with ro(db) as con:
        rows = con.execute("SELECT run_id, project, status, state, current_iteration, stop_reason, agent_calls,"
                           " gpu_seconds, created_at, updated_at FROM runs ORDER BY created_at DESC").fetchall()
    return [dict(r) for r in rows]


def _num(x: Any) -> float | None:
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _task(r: sqlite3.Row, idx_of: dict[str, int], root: Path) -> dict[str, Any]:
    ext = _j(r["external_json"]) or {}
    use = _j(r["usage_json"]) or {}
    req = _j(r["request_json"]) or {}
    ext = ext if isinstance(ext, dict) else {"raw": ext}
    perms = ext.get("permissions") or []
    keep = {k: ext[k] for k in ("agent_info", "session_config", "stop_reason", "tool_calls", "update_counts",
                                "warnings", "output_source", "nudged", "injected_files", "final_message_tail",
                                "unmediated_in_scope", "unmediated_sandboxed", "unmediated_tool_calls")
            if k in ext}
    orca = {k: v for k, v in ext.items() if k.startswith("orca") or k in ("mailbox", "dispatch_id", "worker")}
    return {
        "id": r["task_id"], "it": idx_of.get(r["iteration_id"] or ""), "role": r["role"], "kind": r["kind"],
        "harness": r["harness"], "attempt": r["attempt"], "status": r["status"], "error": clip(r["error"]),
        "t_created": r["created_at"], "t_start": r["started_at"], "t_end": r["finished_at"],
        "tokens_in": _num(use.get("input_tokens")), "tokens_out": _num(use.get("output_tokens")),
        "cost_usd": _num(use.get("cost_usd")), "prompt_chars": len(req.get("prompt") or ""),
        "model": req.get("model"), "result": clip(_j(r["result_json"])),
        "permissions": clip([{"ok": bool(p.get("allowed")), "kind": p.get("kind") or p.get("tool"),
                              "title": p.get("title") or p.get("path"),
                              "reason": p.get("reason") or ("" if p.get("allowed") else "outside the role's file scope")}
                             for p in perms if isinstance(p, dict)], 600),
        "ext": clip(keep, 1500), "orca": clip(orca, 300),
        "has_transcript": under(ext.get("transcript"), root) is not None,
    }


def _experiment(r: sqlite3.Row, idx_of: dict[str, int], objective: str, root: Path) -> dict[str, Any]:
    spec = _j(r["spec_json"]) or {}
    res = _j(r["result_json"]) or {}
    metrics = res.get("metrics") or {}
    art = Path(spec.get("artifact_dir") or "/nonexistent")
    return {
        "id": r["experiment_id"], "it": idx_of.get(r["iteration_id"] or ""), "kind": r["kind"],
        "status": r["status"], "t_queued": r["queued_at"], "t_start": r["started_at"], "t_end": r["finished_at"],
        "elapsed": res.get("elapsed_time"), "exit_code": res.get("exit_code"),
        "failure": clip(res.get("failure_reason") or res.get("error"), 800),
        "gpus": res.get("gpu_uuids") or [], "value": _num(metrics.get(objective)),
        "metrics": {k: v for k, v in metrics.items() if isinstance(v, (int, float, str, bool)) and len(str(v)) < 80},
        "peak_vram_mb": res.get("peak_vram_mb"), "commit": spec.get("git_commit"),
        "command": clip(" ".join(map(str, spec.get("command") or [])), 400),
        "logs": [s for s in ("stdout", "stderr") if under(art / f"{s}.log", root)],
    }


def load_run(db: Path, run_id: str | None = None) -> dict[str, Any]:
    """Everything the page needs for one run, as one JSON-able dict (prompts and transcripts excluded)."""
    root = db.parent
    with ro(db) as con:
        r = (con.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone() if run_id else
             con.execute("SELECT * FROM runs ORDER BY created_at DESC LIMIT 1").fetchone())
        if r is None:
            raise KeyError(f"unknown run {run_id!r}")
        run_id = r["run_id"]
        cfg = _j(r["config_json"]) or {}
        obj = (cfg.get("metrics") or {}).get("objective") or {}
        name = obj.get("name", "")
        its = con.execute("SELECT * FROM iterations WHERE run_id=? ORDER BY idx", (run_id,)).fetchall()
        idx_of = {i["iteration_id"]: i["idx"] for i in its}
        tasks = [_task(t, idx_of, root) for t in con.execute(
            "SELECT * FROM agent_tasks WHERE run_id=? ORDER BY created_at", (run_id,))]
        exps = [_experiment(e, idx_of, name, root) for e in con.execute(
            "SELECT * FROM experiments WHERE run_id=? ORDER BY queued_at", (run_id,))]
        decisions: dict[str, list[dict[str, Any]]] = {}
        for d in con.execute("SELECT * FROM decisions WHERE run_id=? ORDER BY id", (run_id,)):
            decisions.setdefault(d["iteration_id"], []).append(
                {"proposed": d["proposed"], "final": d["final"], "override": clip(d["override_reason"], 800),
                 "rationale": clip(d["rationale"], 1500), "t": d["created_at"]})
        hyps = {h["hypothesis_id"]: _j(h["body_json"]) for h in con.execute(
            "SELECT hypothesis_id, body_json FROM hypotheses WHERE run_id=?", (run_id,))}
        events = [{"id": e["id"], "ts": e["ts"], "it": idx_of.get(e["iteration_id"] or ""), "type": e["type"],
                   "p": clip(_j(e["payload_json"]), 300)}
                  for e in con.execute("SELECT * FROM events WHERE run_id=? ORDER BY id", (run_id,))]
        has_evidence = "evidence_json" in _cols(con, "iterations")

    iterations = []
    for i in its:
        hist = decisions.get(i["iteration_id"]) or []
        d = hist[-1] if hist else {}
        iterations.append({
            "idx": i["idx"], "id": i["iteration_id"], "mode": i["mode"], "state": i["state"], "status": i["status"],
            "parent": i["parent_commit"], "commit": i["candidate_commit"],
            "hypothesis": clip(hyps.get(i["hypothesis_id"]) or ({"hypothesis_id": i["hypothesis_id"]}
                                                                if i["hypothesis_id"] else None), 1500),
            "params": _j(i["tunable_params_json"]), "validation": clip(_j(i["validation_json"]), 800),
            "evaluation": clip(_j(i["evaluation_json"]), 1500), "review": clip(_j(i["review_json"]), 1500),
            "decision": i["decision"], "proposed": d.get("proposed"), "override": d.get("override"), "decisions": hist,
            "rationale": clip(i["decision_rationale"]), "next": clip(i["next_direction"], 1500),
            "evidence": clip(_j(i["evidence_json"]), 800) if has_evidence else None,
            "t0": i["created_at"], "t1": i["updated_at"],
        })

    roles = {name_: {"harness": rc.get("harness"), "model": rc.get("model"),
                     "write_scope": (rc.get("permissions") or {}).get("write_scope"),
                     "allow_execute": (rc.get("permissions") or {}).get("allow_execute")}
             for name_, rc in (cfg.get("roles") or {}).items() if isinstance(rc, dict)}
    harnesses = []
    for hname, hc in (cfg.get("harnesses") or {}).items():
        mine = [t for t in tasks if t["harness"] == hname]
        if not mine and not any(v["harness"] == hname for v in roles.values()):
            continue    # declared but unused in this run
        opts = (hc or {}).get("options") or {}
        perms = [p for t in mine for p in t["permissions"]]
        info = next((t["ext"].get("agent_info") for t in mine if t["ext"].get("agent_info")), None)
        harnesses.append({
            "name": hname, "type": (hc or {}).get("type"), "agent_info": info,
            "command": " ".join(map(str, opts.get("command") or [])) or opts.get("agent"),
            "session_config": opts.get("session_config"), "sandbox": opts.get("harness_sandbox"),
            "roles": sorted({t["role"] for t in mine} | {k for k, v in roles.items() if v["harness"] == hname}),
            "tasks": len(mine), "ok": sum(t["status"] == "succeeded" for t in mine),
            "failed": sum(t["status"] not in ("succeeded", "running", "pending") for t in mine),
            "seconds": sum((t["t_end"] or 0) - (t["t_start"] or t["t_end"] or 0) for t in mine if t["t_end"]),
            "tokens_in": sum(t["tokens_in"] or 0 for t in mine), "tokens_out": sum(t["tokens_out"] or 0 for t in mine),
            "cost_usd": sum(t["cost_usd"] or 0 for t in mine),
            "cost_unknown": sum(t["cost_usd"] is None for t in mine),
            "perm_ok": sum(p["ok"] for p in perms), "perm_denied": sum(not p["ok"] for p in perms),
            "tool_calls": sum(t["ext"].get("tool_calls") or 0 for t in mine),
            "unmediated": sum(len(t["ext"].get("unmediated_tool_calls") or []) for t in mine),
            "unmediated_ok": sum((t["ext"].get("unmediated_in_scope") or 0) + (t["ext"].get("unmediated_sandboxed") or 0)
                                 for t in mine),
        })

    base = _j(r["baseline_metrics_json"]) or {}
    best = _j(r["best_metrics_json"]) or {}
    times = [x for x in [r["created_at"], r["updated_at"]] + [e["ts"] for e in events] if x]
    run = {k: r[k] for k in ("run_id", "project", "status", "state", "control", "goal", "current_iteration",
                             "stop_reason", "agent_calls", "gpu_seconds", "cost_usd", "cost_unavailable_calls",
                             "baseline_commit", "best_commit", "best_iteration", "config_hash",
                             "created_at", "updated_at")}
    mem = cfg.get("memory") if isinstance(cfg.get("memory"), dict) else {}
    ev_cfg = cfg.get("evidence")
    mem_out = {k: mem.get(k) for k in ("enabled", "namespace", "read_namespaces", "method", "top_k")
               if k in mem} if mem.get("enabled") else {}
    run.update(memory=mem_out,
               evidence_policy=ev_cfg.get("policy") if isinstance(ev_cfg, dict) else None, rsi=rsi_tuned(ev_cfg))
    run.update(objective=obj, baseline_value=_num(base.get(name)), best_value=_num(best.get(name)),
               budget=cfg.get("budget") or {}, roles=roles, t0=min(times), t1=max(times),
               tokens_in=sum(t["tokens_in"] or 0 for t in tasks), tokens_out=sum(t["tokens_out"] or 0 for t in tasks))
    return {"schema": SCHEMA, "db": str(db), "generated_at": time.time(), "run": clip(run), "harnesses": harnesses,
            "iterations": iterations, "tasks": tasks, "experiments": exps, "events": events}


# ---------------------------------------------------------------- ACP transcript → steps
def _text(content: Any) -> str:
    if isinstance(content, dict):
        return content.get("text") or ""
    if isinstance(content, list):
        return "".join(_text(c) for c in content)
    return ""


def condense_transcript(path: Path, max_steps: int = MAX_STEPS) -> dict[str, Any]:
    """Turn an ACP JSON-RPC transcript (one message per line) into a short list of readable steps.

    Step kinds: rpc, prompt, msg, thought, tool, perm, fs, end, error. Message chunks are merged;
    tool_call_update only updates the status of the tool step it refers to.
    """
    steps: list[dict[str, Any]] = []
    tools: dict[str, dict[str, Any]] = {}
    pending: dict[Any, dict[str, Any]] = {}   # JSON-RPC id of an agent→client request → its step
    out_ids: dict[Any, str] = {}              # JSON-RPC id of a client→agent request → method
    options: dict[Any, dict[str, str]] = {}   # permission request id → {optionId: kind}
    counts: dict[str, int] = {}
    t0 = None
    truncated = False

    def add(t: float, step: str, text: str, **kw: Any) -> dict[str, Any] | None:
        nonlocal truncated
        if len(steps) >= max_steps:
            truncated = True
            return None
        s = {"t": round(t - (t0 or t), 2), "k": step, "text": text[:1200], **kw}
        steps.append(s)
        return s

    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                rec = json.loads(line)
                msg, d, t = rec["msg"], rec.get("dir"), float(rec.get("t") or 0)
            except (ValueError, KeyError, TypeError):
                continue
            t0 = t if t0 is None else t0
            method = msg.get("method")
            if d == "out" and method:                       # client → agent request/notification
                out_ids[msg.get("id")] = method
                p = msg.get("params") or {}
                if method == "session/prompt":
                    add(t, "prompt", _text(p.get("prompt")))
                elif method == "session/new":
                    add(t, "rpc", f"session/new  cwd={p.get('cwd', '')}")
                elif method == "session/cancel":
                    add(t, "error", "session/cancel (runtime cancelled the turn)")
                else:
                    add(t, "rpc", method + ("  " + json.dumps({k: v for k, v in p.items() if k != "sessionId"})[:200]
                                           if method.startswith("session/set") else ""))
            elif d == "in" and method == "session/update":
                u = (msg.get("params") or {}).get("update") or {}
                su = u.get("sessionUpdate", "?")
                counts[su] = counts.get(su, 0) + 1
                if su in ("agent_message_chunk", "agent_thought_chunk"):
                    kind = "msg" if su == "agent_message_chunk" else "thought"
                    txt = _text(u.get("content"))
                    if steps and steps[-1]["k"] == kind:
                        steps[-1]["text"] = (steps[-1]["text"] + txt)[:1200]
                    else:
                        add(t, kind, txt)
                elif su == "tool_call":
                    s = add(t, "tool", u.get("title") or u.get("kind") or "tool", kind=u.get("kind"),
                            status=u.get("status") or "pending")
                    if s is not None:
                        tools[u.get("toolCallId")] = s
                elif su == "tool_call_update":
                    s = tools.get(u.get("toolCallId"))
                    if s is not None and u.get("status"):
                        s["status"] = u["status"]
                        s["dt"] = round(t - (t0 or t) - s["t"], 2)
                elif su == "plan":
                    add(t, "rpc", "plan: " + "; ".join(e.get("content", "") for e in u.get("entries") or [])[:400])
            elif d == "in" and method:                      # agent → client request
                p = msg.get("params") or {}
                if method == "session/request_permission":
                    tc = p.get("toolCall") or {}
                    s = add(t, "perm", tc.get("title") or "", kind=tc.get("kind"))
                    if s is not None:   # option ids are the agent's own; their `kind` says allow or reject
                        options[msg.get("id")] = {o.get("optionId"): o.get("kind") or "" for o in p.get("options") or []}
                elif method.startswith("fs/"):
                    s = add(t, "fs", f"{method}  {p.get('path', '')}")
                elif "id" in msg:
                    s = add(t, "rpc", f"agent asks {method}")
                else:                                       # agent notification (auth status etc.)
                    counts[method] = counts.get(method, 0) + 1
                    s = None
                if s is not None:
                    pending[msg.get("id")] = s
            elif d == "out" and "id" in msg:                # client's answer to an agent request
                s = pending.pop(msg["id"], None)
                if s is not None:
                    res = msg.get("result") or {}
                    opt = ((res.get("outcome") or {}).get("optionId") or "") if isinstance(res, dict) else ""
                    if "error" in msg:
                        s["status"] = "denied" if s["k"] == "perm" else "error"
                        s["note"] = str((msg["error"] or {}).get("message", ""))[:200]
                    elif s["k"] == "perm":
                        kind = (options.pop(msg["id"], {}).get(opt) or opt).lower()
                        s["status"] = "allowed" if kind.startswith("allow") else "denied"
                        s["note"] = opt
                    else:
                        s["status"] = "ok"
            elif d == "in" and "id" in msg:                 # agent's answer to a client request
                m = out_ids.pop(msg["id"], "")
                if "error" in msg:
                    add(t, "error", f"{m}: {str((msg['error'] or {}).get('message', ''))[:300]}")
                elif m == "session/prompt":
                    add(t, "end", f"turn ended: {(msg.get('result') or {}).get('stopReason')}")
                elif m == "initialize":
                    ai = (msg.get("result") or {}).get("agentInfo") or {}
                    add(t, "rpc", f"agent: {ai.get('name', '?')} {ai.get('version', '')}".strip())
    return {"steps": steps, "counts": counts, "truncated": truncated,
            "duration": steps[-1]["t"] if steps else 0}


def task_transcript(db: Path, task_id: str) -> dict[str, Any]:
    with ro(db) as con:
        r = con.execute("SELECT external_json FROM agent_tasks WHERE task_id=?", (task_id,)).fetchone()
    if r is None:
        raise KeyError(f"unknown task {task_id!r}")
    ext = _j(r["external_json"]) or {}
    p = under(ext.get("transcript") if isinstance(ext, dict) else None, db.parent)
    if p is None:
        raise KeyError("no transcript recorded for this task")
    return condense_transcript(p)


def experiment_log(db: Path, exp_id: str, stream: str) -> dict[str, Any]:
    if stream not in ("stdout", "stderr"):
        raise KeyError("stream must be stdout or stderr")
    with ro(db) as con:
        r = con.execute("SELECT spec_json FROM experiments WHERE experiment_id=?", (exp_id,)).fetchone()
    if r is None:
        raise KeyError(f"unknown experiment {exp_id!r}")
    art = (_j(r["spec_json"]) or {}).get("artifact_dir")
    p = under(Path(art) / f"{stream}.log", db.parent) if art else None
    if p is None:
        raise KeyError("no log file")
    size = p.stat().st_size
    with open(p, "rb") as f:
        f.seek(max(0, size - LOG_TAIL))
        return {"text": f.read().decode("utf-8", "replace"), "size": size, "truncated": size > LOG_TAIL}


# ---------------------------------------------------------------- static export ("build")
def export_html(db: Path, run_id: str | None, out: Path) -> Path:
    data = load_run(db, run_id)
    data["transcripts"] = {}
    for t in data["tasks"]:
        if t["has_transcript"]:
            try:
                data["transcripts"][t["id"]] = task_transcript(db, t["id"])
            except (KeyError, OSError):
                pass
    data["logs"] = {}
    for e in data["experiments"]:
        if e["status"] != "succeeded":
            for s in e["logs"]:
                data["logs"][f"{e['id']}|{s}"] = experiment_log(db, e["id"], s)
    blob = json.dumps(data, separators=(",", ":"), default=str).replace("</", "<\\/")
    html = INDEX.read_text().replace("<!--RL-DATA-->",
                                     f'<script id="rl-data" type="application/json">{blob}</script>', 1)
    out.write_text(html)
    return out


# ---------------------------------------------------------------- HTTP server
class Handler(BaseHTTPRequestHandler):
    dbs: list[Path] = []
    verbose = False

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet by default
        if self.verbose:
            super().log_message(fmt, *args)

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: Any, code: int = 200) -> None:
        self._send(code, json.dumps(obj, separators=(",", ":"), default=str).encode(), "application/json")

    def do_GET(self) -> None:  # noqa: N802
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                return self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/dbs":
                return self._json([{"i": i, "path": str(p), "project": p.parent.parent.name if p.parent.name == "state" else
                                    p.parent.name} for i, p in enumerate(self.dbs)])
            db = self.dbs[int(q.get("db", 0))]
            if u.path == "/api/runs":
                return self._json(list_runs(db))
            if u.path == "/api/run":
                return self._json(load_run(db, q.get("id")))
            if u.path == "/api/transcript":
                return self._json(task_transcript(db, q["task"]))
            if u.path == "/api/log":
                return self._json(experiment_log(db, q["exp"], q.get("stream", "stdout")))
            self._json({"error": "not found"}, 404)
        except (KeyError, IndexError, ValueError) as e:
            self._json({"error": str(e).strip("'\"")}, 404)
        except sqlite3.Error as e:
            self._json({"error": f"database: {e}"}, 500)


def make_server(dbs: list[Path], host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"dbs": dbs})
    srv = ThreadingHTTPServer((host, port), handler)
    srv.daemon_threads = True
    return srv


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="traceview", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("runs", "serve", "export"):
        p = sub.add_parser(name)
        p.add_argument("--db", action="append", help="state.db file or state dir (repeatable)")
    sub.choices["serve"].add_argument("--host", default="127.0.0.1")
    sub.choices["serve"].add_argument("--port", type=int, default=8765)
    sub.choices["serve"].add_argument("-v", "--verbose", action="store_true")
    sub.choices["export"].add_argument("--run", help="run id (default: the newest run)")
    sub.choices["export"].add_argument("-o", "--out", default="trace.html")
    a = ap.parse_args(argv)
    dbs = discover(a.db)
    if not dbs:
        print("no state.db found (pass --db PATH)", file=sys.stderr)
        return 2
    if a.cmd == "runs":
        for db in dbs:
            print(f"# {db}")
            for r in list_runs(db):
                print(f"  {r['run_id']:<48} {r['status']:<12} it={r['current_iteration']:<3} "
                      f"{r['stop_reason'] or ''}"[:160])
        return 0
    if a.cmd == "export":
        out = export_html(dbs[0], a.run, Path(a.out))
        print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KiB)")
        return 0
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"warning: serving on {a.host}; transcripts contain prompts and local paths", file=sys.stderr)
    srv = make_server(dbs, a.host, a.port)
    Handler.verbose = a.verbose
    print(f"traceview: http://{a.host}:{srv.server_address[1]}/  ({len(dbs)} state DB(s), read-only; Ctrl-C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
