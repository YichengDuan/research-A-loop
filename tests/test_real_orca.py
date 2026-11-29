"""Real Stably Orca verification (opt-in: RL_REAL_ORCA=1; spends tokens).

Needs a running Orca runtime started in a clean environment, e.g.

  env -i HOME=$HOME USER=$USER PATH=$HOME/.local/bin:/usr/bin:/bin orca-ide serve --bind 127.0.0.1 --no-pairing
  RL_REAL_ORCA=1 uv run pytest -m harness -s tests/test_real_orca.py

Coordinator = Antigravity over ACP (ACP-only); Engineer = an Orca-supervised worker
(RL_ORCA_AGENT, default codex): ACP coordinator -> Orca worker -> experiment -> ACP coordinator.
"""

from __future__ import annotations

import json
import os

import pytest

from researchloop.adapters.registry import build_adapters
from researchloop.config import load_config
from researchloop.core.loop import ResearchLoop
from researchloop.scheduler.queue import Scheduler
from researchloop.storage.sqlite import Store
from tests.test_e2e import setup_example

pytestmark = [pytest.mark.harness,
              pytest.mark.skipif(os.environ.get("RL_REAL_ORCA") != "1", reason="set RL_REAL_ORCA=1")]

AGENT = os.environ.get("RL_ORCA_AGENT", "codex")


def _edit(text: str) -> str:
    text = text.replace("""harnesses:
  mock:
    type: mock
    options:
      candidates: [{block: 8}, {block: 256}, {block: 4096}]
roles:
  coordinator: {harness: mock}
  engineer: {harness: mock}""", f"""harnesses:
  coord:
    type: acp
    options: {{command: [agy, acp], session_config: {{mode: default}}}}
  orca:
    type: orca
    options: {{agent: {AGENT}}}
roles:
  coordinator:
    harness: coord
    timeout_s: 600
  engineer:
    harness: orca
    timeout_s: 900
    permissions: {{mode: policy, write_scope: worktree, allow_execute: true}}""")
    return text.replace("max_iterations: 3", "max_iterations: 1")


def test_real_orca_worker_iteration(tmp_path, monkeypatch):
    cfgp = setup_example("toy-cpu", tmp_path, monkeypatch, edit=_edit)
    cfg = load_config(cfgp)
    store = Store(cfg.state_dir / "state.db")
    adapters = build_adapters(cfg)
    d = adapters["orca"].discover()
    print("\norca discover:", {k: d.get(k) for k in ("binary", "runtime_ready", "app_version", "installed_agents")})
    assert d.get("runtime_ready"), d.get("notes")
    rid = ResearchLoop.create_run(cfg, store)
    status = ResearchLoop(cfg, store, adapters, Scheduler(store, cfg)).drive(rid)
    tasks = store.all("SELECT task_id, kind, harness, status, error, external_json FROM agent_tasks "
                      "WHERE run_id=? ORDER BY created_at", rid)
    for t in tasks:
        ext = json.loads(t["external_json"] or "{}")
        print(f"\n[{t['harness']}] {t['task_id']}: {t['status']} {t['error'] or ''}")
        print("   ", {k: ext.get(k) for k in ("agent", "orca_run_id", "dispatch_id", "mailbox", "mailbox_closed",
                                              "worker_done", "messages", "duplicates_skipped", "warnings",
                                              "orca_repo_registered", "stop_reason")})
    it = store.one("SELECT * FROM iterations WHERE run_id=?", rid)
    print("\niteration:", {k: it[k] for k in ("candidate_commit", "decision", "state")} if it else None)
    print("run:", dict(store.one("SELECT status, stop_reason, agent_calls FROM runs WHERE run_id=?", rid)))
    print("orca events:", [dict(e) for e in store.all("SELECT type, payload_json FROM events WHERE type='orca_message'")])
    assert status == "stopped"
    by_kind = {t["kind"]: t for t in tasks if t["status"] == "succeeded"}
    assert {"hypothesize", "implement", "decide"} <= set(by_kind), "handoff incomplete"
    impl = json.loads(by_kind["implement"]["external_json"])
    assert by_kind["implement"]["harness"] == "orca" and impl["dispatch_id"] and impl["mailbox_closed"]
    assert impl["worker_done"]["outcome"] == "succeeded"
    assert it["candidate_commit"] and it["decision"]
    exp = store.one("SELECT status FROM experiments WHERE iteration_id=? AND kind='benchmark'", it["iteration_id"])
    assert exp is not None and exp["status"] == "succeeded"
