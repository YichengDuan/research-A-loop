"""Markdown run report built only from persisted state (measurements, not narratives)."""

from __future__ import annotations

import json
import time

from researchloop.storage.sqlite import Store, loads


def _fmt(v: object) -> str:
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def render_report(store: Store, run_id: str) -> str:
    r = store.one("SELECT * FROM runs WHERE run_id=?", run_id)
    if r is None:
        raise ValueError(f"unknown run {run_id}")
    cfg = json.loads(r["config_json"])
    obj = cfg["metrics"]["objective"]
    base = loads(r["baseline_metrics_json"]) or {}
    best = loads(r["best_metrics_json"]) or {}
    info = loads(r["baseline_info_json"]) or {}
    missing = r["cost_unavailable_calls"]
    cost = "unavailable" if missing and missing == r["agent_calls"] else f"${r['cost_usd']:.4f}"
    if missing and missing < r["agent_calls"]:
        cost += f" known ({missing} calls with cost unavailable)"
    out = [f"# ResearchLoop report: `{run_id}`", ""]
    out += [f"- **Status:** {r['status']} (state {r['state']})",
            f"- **Stop reason:** {r['stop_reason'] or '-'}",
            f"- **Goal:** {r['goal'] or '-'}",
            f"- **Objective:** {obj['direction']} `{obj['name']}` (min improvement {obj['min_improvement_pct']}%)",
            f"- **Baseline commit:** `{r['baseline_commit']}` → {obj['name']} = {_fmt(base.get(obj['name']))}",
            f"- **Best commit:** `{r['best_commit']}` (iteration {r['best_iteration']}) → {obj['name']} = "
            f"{_fmt(best.get(obj['name']))}",
            f"- **Budget used:** {r['agent_calls']} agent calls, GPU {r['gpu_seconds']:.1f}s, cost {cost}",
            f"- **Created:** {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(r['created_at']))}",
            f"- **Config hash:** `{r['config_hash'][:16]}`", ""]
    first = store.one("SELECT MIN(created_at) AS t FROM decisions WHERE run_id=? AND final='ACCEPT'", run_id)
    if first["t"] is not None:
        out.append(f"First acceptance came {first['t'] - r['created_at']:.1f} wall seconds after run creation.")
        out.append("")
    if (cfg.get("agents") or {}).get("reuse_coordinator_session"):
        calls = store.all("SELECT request_json,external_json FROM agent_tasks WHERE run_id=? "
                          "AND role='coordinator' AND finished_at IS NOT NULL", run_id)
        requested = sum(bool(loads(t["request_json"]).get("resume_session")) for t in calls)
        resumed = sum(bool((loads(t["external_json"]) or {}).get("resumed_via")) for t in calls)
        out.extend([f"Coordinator session continuation succeeded on {resumed} of {requested} requests "
                    f"across {len(calls)} finished calls.", ""])
    gpus = (info.get("environment") or {}).get("gpus") or []
    if gpus:
        out += ["## Environment (frozen at baseline)", ""]
        out += [f"- {g['name']} `{g['uuid']}` ({g['memory_total_mb']:.0f} MiB)" for g in gpus]
        out.append("")
    out += ["## Iterations", "", "| # | hypothesis | params | commit | experiment | " + obj["name"]
            + " | Δ vs best | decision | note |", "|---|---|---|---|---|---|---|---|---|"]
    for it in store.all("SELECT * FROM iterations WHERE run_id=? ORDER BY idx", run_id):
        ev = loads(it["evaluation_json"]) or {}
        primary = (loads(it["evidence_json"]) or {}).get("primary_experiment_id") if it["evidence_json"] else None
        exp = store.one("SELECT experiment_id, status FROM experiments WHERE experiment_id=?", primary) if primary \
            else store.one("SELECT experiment_id, status FROM experiments WHERE iteration_id=? AND kind='benchmark' "
                           "ORDER BY queued_at DESC LIMIT 1", it["iteration_id"])
        d = store.one("SELECT override_reason FROM decisions WHERE iteration_id=? ORDER BY id DESC LIMIT 1",
                      it["iteration_id"])
        imp = ev.get("improvement_vs_best_pct")
        note = (d["override_reason"] if d and d["override_reason"] else (it["decision_rationale"] or ""))[:120]
        out.append(" | ".join([
            f"| {it['idx']}", it["hypothesis_id"] or "-", json.dumps(loads(it["tunable_params_json"]) or {}),
            f"`{(it['candidate_commit'] or '')[:10]}`", f"{exp['experiment_id']} ({exp['status']})" if exp else "-",
            _fmt(ev.get("candidate_value")), "-" if imp is None else f"{imp:+.2f}%", it["decision"] or "(open)",
            note.replace("|", "/").replace("\n", " ") + " |"]))
    out += ["", "## Decisions (proposed → final)", ""]
    for d in store.all("SELECT * FROM decisions WHERE run_id=? ORDER BY id", run_id):
        o = f" — override: {d['override_reason']}" if d["override_reason"] else ""
        out.append(f"- `{d['iteration_id']}`: {d['proposed']} → **{d['final']}**{o}")
    out += _evidence_section(store, run_id, cfg)
    out += ["", "## Evidence", "",
            "Each experiment's spec, result, stdout/stderr and metrics are under the state directory:",
            "`researchloop experiment inspect <experiment_id>`.", ""]
    return "\n".join(out)


def _evidence_section(store: Store, run_id: str, cfg: dict) -> list[str]:
    """Phase 2: how evidence was acquired per candidate (only when the run used an evidence policy)."""
    ev_cfg = cfg.get("evidence") or {}
    rows = store.all("SELECT idx, iteration_id, evidence_json FROM iterations WHERE run_id=? AND evidence_json IS NOT "
                     "NULL ORDER BY idx", run_id)
    if not rows:
        return []
    out = ["", "## Evidence (Phase 2)", "",
           f"Policy `{ev_cfg.get('policy')}`" + (f", ablated: {ev_cfg.get('ablate')}" if ev_cfg.get("ablate") else "")
           + ". Low fidelity never leads to ACCEPT; the frozen evaluator judges full-fidelity results.", "",
           "| # | terminal | low-fidelity Δ | full pairs | paired Δ (CI) | verdict | experiments (reused) | GPU s | "
           "review | note |", "|---|---|---|---|---|---|---|---|---|---|"]
    total_gpu = 0.0
    n_exp = n_reused = audits = 0
    for r in rows:
        e = loads(r["evidence_json"]) or {}
        p = e.get("paired") or {}
        obs = e.get("observations") or []
        reused = sum(1 for o in obs if o.get("reused_from"))
        gpu = (e.get("cost") or {}).get("gpu_s")
        total_gpu += gpu or 0.0
        n_exp += len(obs)
        n_reused += reused
        audits += bool(e.get("audit"))
        ci = "-" if p.get("ci_low") is None else f"[{p['ci_low']:+.2f}, {p['ci_high']:+.2f}]"
        mean = "-" if p.get("mean") is None else f"{p['mean']:+.2f}%"
        rv = e.get("review") or {}
        review = (rv.get("harness") or "-") + (f" ({', '.join(rv.get('reasons') or [])})" if rv.get("reasons") else "")
        note = ("reused from " + e["reused_from_iteration"]) if e.get("reused_from_iteration") else (
            ("audit; " if e.get("audit") else "") + (e.get("reason") or ""))
        if p.get("confirmation"):
            note = "Statistical follow-up. " + (p.get("blocked_accept") or note)
        elif p.get("fast_accept") and p.get("verdict") == "accept":
            note = p["fast_accept"]
        elif p.get("needs_own_pairs"):
            note = "Own pair minimum unmet. " + note
        low = ", ".join(f"{k} {v:+.2f}%" for k, v in (e.get("low_diffs") or {}).items()) or "-"
        out.append(f"| {r['idx']} | {e.get('terminal')} | {low} | {p.get('n', 0)} | {mean} {ci} | "
                   f"{p.get('verdict') or '-'} | {len(obs)} ({reused}) | "
                   f"{'unknown' if gpu is None else f'{gpu:.1f}'} | {review} | "
                   f"{note[:90].replace('|', '/')} |")
    out += ["", f"- Evidence experiments: {n_exp} ({n_reused} reused from identical earlier measurements); "
                f"GPU seconds attributed: {total_gpu:.1f}; fidelity audits: {audits}."]
    th = store.all("SELECT payload_json FROM events WHERE run_id=? AND type='anti_thrash'", run_id)
    if th:
        out.append(f"- Anti-thrash interventions: {len(th)} "
                   + "; ".join(f"{loads(t['payload_json'])['action']} on '{loads(t['payload_json'])['category']}'"
                               for t in th))
    out.append("- Decision traces: `researchloop evidence traces` / `researchloop evidence replay`.")
    hw_rows = [(r["idx"], loads(r["evidence_json"]) or {}) for r in rows]
    hw_rows = [(i, e) for i, e in hw_rows if e.get("hardware_prediction")]
    if hw_rows:
        out += ["", "## Hardware model (Phase 3)", "",
                "Predicted before any of the candidate's measurements; a prediction never leads to ACCEPT.", "",
                "| # | predicted full Δ (90% interval) | measured paired Δ | inside | low-fidelity prediction | "
                "bottleneck (ref → cand) | used | note |", "|---|---|---|---|---|---|---|---|"]
        for i, e in hw_rows:
            h = e["hardware_prediction"]
            obs = (e.get("paired") or {}).get("mean")
            inside = "-" if obs is None or h.get("low") is None else ("yes" if h["low"] <= obs <= h["high"] else "no")
            lows = ", ".join(f"{k[9:]} {v:+.1f}%" for k, v in h.items() if k.startswith("low_pred_")) or "-"
            mean = "-" if h.get("mean") is None else f"{h['mean']:+.1f}%"
            iv = "" if h.get("low") is None else f" [{h['low']:+.1f}, {h['high']:+.1f}]"
            note = h.get("conflict") or ("; ".join(h.get("ood_reasons") or []) if h.get("ood") else "")
            out.append(f"| {i} | {mean}{iv} | {'-' if obs is None else f'{obs:+.2f}%'} | {inside} | {lows} | "
                       f"{h.get('bottleneck')} → {h.get('candidate_bottleneck')} | "
                       f"{'yes' if h.get('usable') else 'no'} | {str(note)[:80].replace('|', '/')} |")
    return out
