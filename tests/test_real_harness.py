"""Real harness verification over ACP (opt-in: RL_REAL_HARNESS=1; spends tokens).

  RL_REAL_HARNESS=1 uv run pytest -m harness -s tests/test_real_harness.py
  RL_REAL_HARNESS=1 RL_ENG_CMD="/opt/OpenCode/resources/opencode-cli acp" \
      RL_ENG_MODEL=opencode/nemotron-3.5-super-vl-free uv run pytest -m harness -s tests/test_real_harness.py
  RL_REAL_HARNESS=1 RL_ENG_CMD=codex-acp uv run pytest -m harness -s tests/test_real_harness.py
  RL_REAL_HARNESS=1 RL_ENG_CMD=claude-agent-acp RL_ENG_MODEL=sonnet \
      uv run pytest -m harness -s tests/test_real_harness.py

Coordinator = Antigravity (`agy acp`), Engineer = DeepSeek Harness (`dsh --profile acp`):
a real cross-harness handoff Coordinator -> Engineer -> Experiment Runner -> Coordinator.
"""

from __future__ import annotations

import json
import os
import shutil

import pytest

from researchloop.adapters.registry import build_adapters
from researchloop.config import load_config
from researchloop.core.loop import ResearchLoop
from researchloop.scheduler.queue import Scheduler
from researchloop.storage.sqlite import Store
from tests.test_e2e import setup_example

pytestmark = [pytest.mark.harness,
              pytest.mark.skipif(os.environ.get("RL_REAL_HARNESS") != "1", reason="set RL_REAL_HARNESS=1")]

COORD = os.environ.get("RL_COORD_CMD", "agy acp").split()
ENG = os.environ.get("RL_ENG_CMD", f"{shutil.which('dsh') or 'dsh'} --profile acp").split()
COORD_MODEL = os.environ.get("RL_COORD_MODEL")  # e.g. unset -> harness default
ENG_MODEL = os.environ.get("RL_ENG_MODEL")  # e.g. opencode/nemotron-3.5-super-vl-free
# OpenCode auto-approves tools via its global config; inject a project config so it asks over ACP
OPENCODE_INJECT = {"opencode.json": {"permission": {"bash": "ask", "edit": "ask", "webfetch": "ask"}}}
# Antigravity is ACP-only; pin its session to "ask before edits and commands"
COORD_EXTRA = ", session_config: {mode: default}" if "agy" in COORD[0] else ""
ENG_EXTRA = ", session_config: {mode: default}" if "agy" in ENG[0] else ""
ENG_EXTRA += f", inject_files: {json.dumps(OPENCODE_INJECT)}" if "opencode" in ENG[0] else ""
# Codex ACP bridge: global config may say approval_policy=never / danger-full-access and the
# bridge's default mode is "agent" (auto review) -> pin "read-only" (asks before edits/escalation)
CODEX_EXTRA = ", session_config: {mode: read-only}, harness_sandbox: read-only"
COORD_EXTRA += CODEX_EXTRA if "codex-acp" in COORD[0] else ""
ENG_EXTRA += CODEX_EXTRA if "codex-acp" in ENG[0] else ""
# Claude ACP bridge: default mode is "auto" -> pin "Manual"; never inherit a host Claude Code session
CLAUDE_EXTRA = (', session_config: {mode: default}, effort_config_id: effort, '
                'env_unset: [CLAUDECODE, "CLAUDE_CODE_*", "CLAUDE_AGENT_SDK_*", ANTHROPIC_BASE_URL]')
COORD_EXTRA += CLAUDE_EXTRA if "claude-agent-acp" in COORD[0] else ""
ENG_EXTRA += CLAUDE_EXTRA if "claude-agent-acp" in ENG[0] else ""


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
    options: {{command: {json.dumps(COORD)}{COORD_EXTRA}}}
  eng:
    type: acp
    options: {{command: {json.dumps(ENG)}{ENG_EXTRA}}}
roles:
  coordinator:
    harness: coord
    timeout_s: 600{f"{chr(10)}    model: {COORD_MODEL}" if COORD_MODEL else ""}
  engineer:
    harness: eng
    timeout_s: 900{f"{chr(10)}    model: {ENG_MODEL}" if ENG_MODEL else ""}
    permissions: {{mode: policy, write_scope: worktree, allow_execute: true}}""")
    return text.replace("max_iterations: 3", "max_iterations: 1")


def test_real_cross_harness_iteration(tmp_path, monkeypatch):
    cfgp = setup_example("toy-cpu", tmp_path, monkeypatch, edit=_edit)
    cfg = load_config(cfgp)
    store = Store(cfg.state_dir / "state.db")
    rid = ResearchLoop.create_run(cfg, store)
    status = ResearchLoop(cfg, store, build_adapters(cfg), Scheduler(store, cfg)).drive(rid)
    tasks = store.all("SELECT task_id, kind, harness, status, error, external_json, usage_json FROM agent_tasks "
                      "WHERE run_id=? ORDER BY created_at", rid)
    for t in tasks:
        ext = json.loads(t["external_json"] or "{}")
        print(f"\n[{t['harness']}] {t['task_id']}: {t['status']} {t['error'] or ''}")
        print(f"   agent={ext.get('agent_info')} stop={ext.get('stop_reason')} source={ext.get('output_source')} "
              f"tools={ext.get('tool_calls')} usage={t['usage_json']}")
        for p in ext.get("permissions") or []:
            print(f"   perm: {p}")
        print(f"   transcript: {ext.get('transcript')}")
    it = store.one("SELECT * FROM iterations WHERE run_id=?", rid)
    print("\niteration:", dict(it) if it else None)
    print("run:", dict(store.one("SELECT status, stop_reason, agent_calls FROM runs WHERE run_id=?", rid)))
    assert status == "stopped"
    by_kind = {t["kind"]: t for t in tasks if t["status"] == "succeeded"}
    assert {"hypothesize", "implement", "decide"} <= set(by_kind), "handoff incomplete"
    assert by_kind["hypothesize"]["harness"] == "coord" and by_kind["implement"]["harness"] == "eng"
    for t in tasks:
        e = json.loads(t["external_json"] or "{}")
        print(f"   [{t['kind']}] unmediated out-of-scope={len(e.get('unmediated_tool_calls') or [])} "
              f"in-scope={e.get('unmediated_in_scope', 0)} sandboxed={e.get('unmediated_sandboxed', 0)} "
              f"session_config={e.get('session_config')}")
    unmediated = [json.loads(t["external_json"] or "{}").get("unmediated_tool_calls") for t in tasks]
    assert not any(unmediated), f"harness bypassed the permission policy: {unmediated}"
    assert it["candidate_commit"] and it["decision"] in ("ACCEPT", "REJECT", "REVISE", "BRANCH", "STOP", "RETRY")
    exp = store.one("SELECT status FROM experiments WHERE iteration_id=? AND kind='benchmark'", it["iteration_id"])
    assert exp is not None and exp["status"] == "succeeded"
