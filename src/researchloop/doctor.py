"""`researchloop doctor`: environment and integration checks. Never spends tokens."""

from __future__ import annotations

import os
import shutil
import subprocess
from typing import Any

from researchloop.adapters.orca import resolve_orca_binary


def _check(name: str, status: str, summary: str, details: list[str] | None = None, **data: Any) -> dict[str, Any]:
    return {"name": name, "status": status, "summary": summary, "details": details or [], **data}


def run_doctor(config_path: str) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    # ---- config
    try:
        from researchloop.config import load_config

        cfg = load_config(config_path)
        checks.append(_check("config", "ok", f"{config_path} valid (project {cfg.project.name})"))
    except Exception as e:  # noqa: BLE001
        checks.append(_check("config", "fail", f"{config_path}: {e}"))
        return {"checks": checks}

    # ---- tools
    missing = [t for t in ("git",) if shutil.which(t) is None]
    checks.append(_check("tools", "fail" if missing else "ok", "missing: " + ", ".join(missing) if missing
                         else "git found"))

    # ---- git
    repo = cfg.repo_path
    if (repo / ".git").exists():
        try:
            head = subprocess.run(["git", "rev-parse", cfg.project.base_ref], cwd=repo, capture_output=True,
                                  text=True, check=True).stdout.strip()
            wt = subprocess.run(["git", "worktree", "list"], cwd=repo, capture_output=True, text=True).stdout
            dirty = subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True).stdout
            checks.append(_check("git", "warn" if dirty else "ok",
                                 f"{repo} @ {head[:12]}" + (" (uncommitted changes)" if dirty else ""),
                                 [f"worktrees: {len(wt.splitlines())}", f"worktree root: {cfg.worktree_root}"]))
        except subprocess.CalledProcessError as e:
            checks.append(_check("git", "fail", f"cannot resolve base_ref {cfg.project.base_ref}: {e.stderr.strip()}"))
    else:
        checks.append(_check("git", "fail", f"{repo} is not a git repository"))

    # ---- database
    try:
        from researchloop.storage.sqlite import Store

        st = Store(cfg.state_dir / "state.db")
        jm = st.conn.execute("PRAGMA journal_mode").fetchone()[0]
        n = st.one("SELECT COUNT(*) n FROM runs")["n"]
        held = st.all("SELECT resource, experiment_id FROM reservations")
        checks.append(_check("database", "ok" if jm == "wal" else "warn",
                             f"{st.path} schema v{st.schema_version}, journal={jm}, runs={n}",
                             [f"reservation held: {h['resource']} by {h['experiment_id']}" for h in held]))
        st.close()
    except Exception as e:  # noqa: BLE001
        checks.append(_check("database", "fail", str(e)))

    # ---- GPUs
    from researchloop.scheduler.resources import system_info

    si = system_info()
    if si.nvml_available:
        details = [f"{g.uuid}  {g.name}  {g.memory_used_mb:.0f}/{g.memory_total_mb:.0f} MiB used"
                   + ("  (BUSY: above busy_vram_threshold_mb)" if g.memory_used_mb > cfg.scheduler.busy_vram_threshold_mb
                      else "") for g in si.gpus]
        checks.append(_check("gpu", "ok", f"NVML ok, driver {si.driver_version}, {len(si.gpus)} GPU(s)", details,
                             gpus=[g.model_dump() for g in si.gpus]))
    else:
        status = "warn" if cfg.benchmark.resources.gpus == 0 else "fail"
        checks.append(_check("gpu", status, f"NVML unavailable: {si.nvml_error}"))
    checks.append(_check("system", "info", f"{si.cpu_count} CPUs, {si.ram_available_mb:.0f}/{si.ram_total_mb:.0f} MiB "
                                           f"RAM available, load {si.load_avg_1m:.2f}"))

    # ---- experiment environment
    exe = cfg.benchmark.command[0]
    try:
        from researchloop.config import render

        exe_r = render(exe, {**cfg.vars, "worktree": "", "repo": str(repo), "artifact_dir": "", "run_id": "",
                             "state_dir": "", "metrics_file": ""})
        found = shutil.which(exe_r) or (exe_r if os.path.isabs(exe_r) and os.path.exists(exe_r) else None)
        checks.append(_check("experiment_env", "ok" if found else "fail",
                             f"benchmark executable {exe_r!r} {'found' if found else 'NOT found'}"))
    except KeyError as e:
        checks.append(_check("experiment_env", "warn", f"cannot resolve benchmark executable: {e}"))

    # ---- Orca
    b, why = resolve_orca_binary(next((h.options.get("binary") for h in cfg.harnesses.values()
                                       if h.type == "orca"), None))
    uses_orca = any(h.type == "orca" for h in cfg.harnesses.values())
    gnome = "/usr/bin/orca" if os.path.exists("/usr/bin/orca") else None
    det = [f"note: {gnome} exists but is the GNOME screen reader; it is never invoked"] if gnome and not b else []
    if b:
        checks.append(_check("orca", "info", f"Stably Orca CLI at {b}", det))
    else:
        checks.append(_check("orca", "fail" if uses_orca else "info", why, det))

    # ---- harnesses (handshake only)
    from researchloop.adapters.registry import build_adapter

    roles = {r: getattr(cfg.roles, r).harness for r in ("coordinator", "engineer", "reviewer")}
    for name, h in cfg.harnesses.items():
        used_by = [r for r, hn in roles.items() if hn == name]
        try:
            info = build_adapter(name, h.type, h.options).discover()
        except Exception as e:  # noqa: BLE001
            info = {"available": False, "verified": False, "notes": str(e)}
        if info.get("verified"):
            status = "ok"
        elif info.get("available"):
            status = "warn"
        else:
            status = "fail" if used_by else "warn"
        caps = info.get("capabilities") or {}
        det = [f"roles: {', '.join(used_by) or '(unused)'}", f"notes: {info.get('notes')}"]
        if info.get("agent_info"):
            det.append(f"agent: {info['agent_info']}")
        if info.get("auth_methods"):
            det.append(f"auth methods offered: {info['auth_methods']} (login must already be done in the harness)")
        if caps:
            det.append("capabilities: " + ", ".join(k for k, v in caps.items() if v))
        checks.append(_check(f"harness:{name}", status, f"type={h.type}", det, discovery=info))
    return {"checks": checks}
