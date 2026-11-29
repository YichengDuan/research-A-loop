"""M3: ACP adapter (against a fake ACP agent) and Orca adapter (against a fake Orca CLI).

These prove the adapters' protocol handling and the runtime's use of them. They are NOT
evidence of compatibility with the real harnesses; see test_real_harness.py and
docs/compatibility.md for that.
"""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import pytest

from researchloop.adapters.acp import AcpAdapter, decide_permission, json_from_message
from researchloop.adapters.base import AgentStatus, AgentTask
from researchloop.adapters.orca import OrcaAdapter, is_gnome_screen_reader, resolve_orca_binary
from researchloop.adapters.registry import build_adapters
from researchloop.core.loop import ResearchLoop
from researchloop.core.state import Hypothesis
from tests.conftest import Harness, base_config

FAKES = Path(__file__).parent / "fakes"
ACP_CMD = [sys.executable, str(FAKES / "fake_acp_agent.py")]

POLICY_RO = {"mode": "policy", "allow_kinds": ["read", "search", "think"], "write_scope": "result_only",
             "allow_execute": False, "execute_deny_patterns": [r"\bgit\s+push\b"]}
POLICY_ENG = {**POLICY_RO, "write_scope": "worktree", "allow_execute": True}


# ------------------------------------------------------------------ permission policy (pure)
@pytest.mark.parametrize("policy,tool,allowed", [
    (POLICY_RO, {"kind": "read", "locations": [{"path": "/etc/hosts"}]}, True),
    (POLICY_RO, {"kind": "edit", "locations": [{"path": "/wt/kernel.py"}]}, False),
    (POLICY_RO, {"kind": "edit", "locations": [{"path": "/res/x.json"}]}, True),
    (POLICY_ENG, {"kind": "edit", "locations": [{"path": "/wt/kernel.py"}]}, True),
    (POLICY_ENG, {"kind": "edit", "locations": [{"path": "/wt/../etc/passwd"}]}, False),
    (POLICY_ENG, {"kind": "delete", "rawInput": {"path": "kernel.py"}}, True),  # relative to cwd
    (POLICY_RO, {"kind": "execute", "rawInput": {"command": "make"}}, False),
    (POLICY_ENG, {"kind": "execute", "rawInput": {"command": "pytest -q"}}, True),
    (POLICY_ENG, {"kind": "execute", "rawInput": {"command": "git push origin main"}}, False),
    (POLICY_ENG, {"kind": "fetch"}, False),
    (POLICY_ENG, {"kind": "other"}, False),
    ({"mode": "deny_all"}, {"kind": "read"}, False),
    (POLICY_RO, {"kind": "execute", "rawInput": {"command": "ls -la && find . -maxdepth 3 -not -path '*/.*'"}}, True),
    (POLICY_RO, {"kind": "execute", "rawInput": {"command": "git log --oneline | head -5"}}, True),
    (POLICY_RO, {"kind": "execute", "rawInput": {"command": "cat kernel.py > /tmp/x"}}, False),
    (POLICY_RO, {"kind": "execute", "rawInput": {"CommandLine": "ls -la && cat kernel.py 2>/dev/null || ls -R"}}, True),
    (POLICY_RO, {"kind": "execute", "rawInput": {"command": "find . -delete"}}, False),
    (POLICY_RO, {"kind": "execute", "rawInput": {"command": "ls; rm -rf x"}}, False),
    (POLICY_RO, {"kind": "execute", "rawInput": {"command": "git commit -am x"}}, False),
    (POLICY_RO, {"kind": "execute", "rawInput": {"command": "echo $(whoami)"}}, False),
    ({**POLICY_RO, "allow_readonly_execute": False}, {"kind": "execute", "rawInput": {"command": "ls"}}, False),
])
def test_permission_policy(policy, tool, allowed):
    assert decide_permission(policy, tool, cwd="/wt", result_dir="/res")[0] is allowed


def test_json_from_message():
    assert json_from_message('blah\n```json\n{"a": 1}\n```\nmore') == {"a": 1}
    assert json_from_message('{"b": 2}') == {"b": 2}
    assert json_from_message("no json here") is None


# ------------------------------------------------------------------ ACP adapter
def _task(tmp_path: Path, repo: Path, kind="hypothesize", policy=None, timeout=30, model=None, **kw) -> AgentTask:
    rp = tmp_path / "results" / f"{kind}.json"
    rp.parent.mkdir(parents=True, exist_ok=True)
    ctx = {"iteration_index": 1}
    prompt = (f"# Current task: `{kind}`\n\n## Context (JSON, authoritative)\n```json\n{json.dumps(ctx)}\n```\n\n"
              f"## Output contract (mandatory)\nWrite JSON to this file (create parent directories if needed):\n\n"
              f"`{rp}`\n\n")
    return AgentTask(task_id=f"t-{kind}", run_id="r", role="coordinator", kind=kind, prompt=prompt,
                     output_schema={}, context=ctx, cwd=str(repo), result_path=str(rp), timeout_s=timeout,
                     model=model, extra={"permissions": policy or POLICY_RO, "result_dir": str(rp.parent)}, **kw)


def _adapter(mode: str, log: Path) -> AcpAdapter:
    return AcpAdapter("fake", {"command": ACP_CMD, "env": {"FAKE_ACP_MODE": mode, "FAKE_ACP_LOG": str(log)}})


def _log(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def test_acp_discover_handshake():
    info = AcpAdapter("fake", {"command": ACP_CMD}).discover()
    assert info["verified"] and info["agent_info"]["name"] == "fake-acp"
    assert info["capabilities"]["supports_resume"] is True
    missing = AcpAdapter("nope", {"command": ["/nonexistent/agent"]}).discover()
    assert missing["available"] is False


def test_acp_good_run_enforces_policy(tmp_path, repo):
    log = tmp_path / "agent.log"
    started = []
    res = _adapter("good", log).run_task(_task(tmp_path, repo, model="fake-large"), started.append)
    assert res.status == AgentStatus.SUCCEEDED, res.error
    Hypothesis.model_validate(res.output)
    assert res.external["output_source"] == "result_file"
    assert res.usage.input_tokens == 123 and res.usage.cost_usd is None  # cost unavailable, not estimated
    entries = _log(log)
    perms = {e["permission"]: e["allowed"] for e in entries if "permission" in e}
    assert perms == {"read-file": True, "edit-etc": False}
    assert any(e.get("outside_write_error") for e in entries)
    assert any(e.get("model") == "fake-large" for e in entries if "prompt_kind" in e)
    assert any(e.get("pwd") == str(repo.resolve()) == e.get("cwd") for e in entries)  # $PWD matches cwd
    assert started and "pid" in started[0] and any("session_id" in s for s in started)
    assert Path(res.external["transcript"]).exists()


def test_acp_execute_denied_for_readonly_role(tmp_path, repo):
    log = tmp_path / "agent.log"
    res = _adapter("good", log).run_task(_task(tmp_path, repo, kind="implement"), lambda e: None)
    assert res.output["status"] == "failed"  # agent could not commit: execute denied by the runtime
    res = _adapter("good", log).run_task(_task(tmp_path, repo, kind="implement", policy=POLICY_ENG), lambda e: None)
    assert res.output["status"] == "implemented"


def test_acp_message_json_fallback_and_missing_result(tmp_path, repo):
    res = _adapter("message_json", tmp_path / "l").run_task(_task(tmp_path, repo), lambda e: None)
    assert res.status == AgentStatus.SUCCEEDED and res.external["output_source"] == "final_message_json"
    res = _adapter("no_result", tmp_path / "l").run_task(_task(tmp_path, repo), lambda e: None)
    assert res.status == AgentStatus.FAILED and "without writing the result file" in res.error
    assert res.external["nudged"] is True  # one same-session reminder was sent first


def test_acp_timeout_cancels_and_kills(tmp_path, repo):
    started = []
    res = _adapter("hang", tmp_path / "l").run_task(_task(tmp_path, repo, timeout=2), started.append)
    assert res.status == AgentStatus.FAILED and "did not finish" in res.error and res.retryable
    import psutil

    assert not psutil.pid_exists(started[0]["pid"]) or psutil.Process(started[0]["pid"]).status() == "zombie"


def test_acp_crash_is_failure_not_success(tmp_path, repo):
    res = _adapter("crash", tmp_path / "l").run_task(_task(tmp_path, repo), lambda e: None)
    assert res.status == AgentStatus.FAILED and "exited" in res.error


def test_acp_unsupported_model_is_refused(tmp_path, repo):
    a = AcpAdapter("fake", {"command": ACP_CMD, "model_config_id": "no-such-option",
                            "env": {"FAKE_ACP_MODE": "good"}})
    res = a.run_task(_task(tmp_path, repo, model="x"), lambda e: None)
    assert res.status == AgentStatus.FAILED and not res.retryable and "refusing" in res.error


def test_acp_recover_uses_result_file(tmp_path, repo):
    t = _task(tmp_path, repo)
    a = _adapter("good", tmp_path / "l")
    assert a.recover(t, {"pid": 999999999}) is None
    Path(t.result_path).write_text(json.dumps({"x": 1}))
    assert a.recover(t, {}).status == AgentStatus.SUCCEEDED


def test_full_loop_over_acp(tmp_path, repo):
    """Coordinator and engineer are two independent ACP agent processes; loop is unchanged."""
    cfg = base_config(tmp_path, repo, harnesses={
        "coord": {"type": "acp", "options": {"command": ACP_CMD, "env": {"FAKE_ACP_MODE": "good"}}},
        "eng": {"type": "acp", "options": {"command": ACP_CMD, "env": {"FAKE_ACP_MODE": "good"}}}},
        roles={"coordinator": {"harness": "coord"},
               "engineer": {"harness": "eng", "permissions": {"write_scope": "worktree", "allow_execute": True}}},
        budget={"max_iterations": 3, "no_progress_iterations": None})
    h = Harness(cfg, adapters=build_adapters(cfg))
    rid = h.new_run()
    assert h.loop().drive(rid) == "stopped"
    assert [i["decision"] for i in h.iterations(rid)] == ["ACCEPT", "ACCEPT", "REJECT"]
    harnesses = {r["harness"] for r in h.store.all("SELECT harness FROM agent_tasks WHERE run_id=?", rid)}
    assert harnesses == {"coord", "eng"}


# ------------------------------------------------------------------ Orca adapter
@pytest.fixture
def fake_orca_bin(tmp_path, monkeypatch):
    b = tmp_path / "bin" / "orca-ide"
    b.parent.mkdir()
    b.write_text(f"#!/bin/sh\nexec {sys.executable} {FAKES / 'fake_orca.py'} \"$@\"\n")
    b.chmod(b.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("FAKE_ORCA_STATE", str(tmp_path / "orca-state.json"))
    return b


def test_gnome_orca_is_never_used(tmp_path):
    gnome = tmp_path / "orca"
    gnome.write_text("#!/usr/bin/python3\n# Orca\n# Copyright 2010-2012 The Orca Team\n")
    gnome.chmod(0o755)
    assert is_gnome_screen_reader(str(gnome))
    b, why = resolve_orca_binary(str(gnome))
    assert b is None and "screen reader" in why
    if os.path.exists("/usr/bin/orca") and is_gnome_screen_reader("/usr/bin/orca"):
        assert resolve_orca_binary(None)[0] != "/usr/bin/orca"


def test_full_loop_over_orca(tmp_path, repo, fake_orca_bin):
    cfg = base_config(tmp_path, repo, harnesses={
        "orca-coord": {"type": "orca", "options": {"binary": str(fake_orca_bin), "agent": "codex"}},
        "orca-eng": {"type": "orca", "options": {"binary": str(fake_orca_bin), "agent": "claude"}}},
        roles={"coordinator": {"harness": "orca-coord"}, "engineer": {"harness": "orca-eng"}},
        budget={"max_iterations": 2, "no_progress_iterations": None})
    d = OrcaAdapter("o", {"binary": str(fake_orca_bin)}).discover()
    assert d["available"] and d["runtime_ready"] and "codex" in d["installed_agents"]
    h = Harness(cfg, adapters=build_adapters(cfg))
    rid = h.new_run()
    assert h.loop().drive(rid) == "stopped"
    assert [i["decision"] for i in h.iterations(rid)] == ["ACCEPT", "ACCEPT"]
    state = json.loads(Path(os.environ["FAKE_ORCA_STATE"]).read_text())
    starts = [c for c in state["calls"] if c[:2] == ["orchestration", "worker-start"]]
    assert {c[c.index("--agent") + 1] for c in starts} == {"codex", "claude"}
    assert len(starts) == 6  # 2 iterations x (hypothesize, implement, decide): nothing dispatched twice
    assert all("--from" in c and "--worktree" in c for c in starts)
    # repo registered once, external worktrees made visible; every mailbox terminal closed again
    assert len(state["repos"]) == 1 and next(iter(state["repos"].values()))["externalWorktreeVisibility"] == "show"
    assert state["terminals"] and all(t["command"] == "sleep infinity" and not t["open"]
                                      for t in state["terminals"].values())
    assert all(m["handled"] for m in state["msgs"])
    assert all(c[:2] != ["orchestration", "run"] for c in state["calls"])  # retired command never used


def test_orca_persist_before_consume_and_dedup(tmp_path, repo, fake_orca_bin, monkeypatch):
    """A crash between persisting a message and marking it handled: the message is redelivered,
    its side effects are not repeated, and the task still finishes from it."""
    from researchloop.storage.sqlite import Store

    monkeypatch.setenv("FAKE_ORCA_FAIL_FIRST_CONSUME", "1")
    store = Store(tmp_path / "state.db")
    a = OrcaAdapter("o", {"binary": str(fake_orca_bin), "agent": "codex"})
    task = _task(tmp_path, repo)
    task.extra["state_db"] = str(store.path)
    res = a.run_task(task, lambda e: None)
    assert res.status == AgentStatus.SUCCEEDED, res.error
    assert any("consume failed" in w for w in res.external["warnings"])
    state = json.loads(Path(os.environ["FAKE_ORCA_STATE"]).read_text())
    assert [m["handled"] for m in state["msgs"]] == [False]  # still unread in Orca
    # recovery path re-reads the same mailbox: duplicate skipped, outcome evaluated idempotently
    ext = {**res.external, "mailbox_closed": False}
    state["terminals"][ext["mailbox"]]["open"] = True
    Path(os.environ["FAKE_ORCA_STATE"]).write_text(json.dumps(state))
    again = a._wait(task, ext, store)
    assert again.status == AgentStatus.SUCCEEDED and again.external["duplicates_skipped"] == 1
    assert len(store.all("SELECT * FROM processed_messages WHERE source='orca'")) == 1
    assert len(store.all("SELECT * FROM events WHERE type='orca_message'")) == 1


def test_orca_waits_for_worktree_discovery(tmp_path):
    """Orca 1.4.278 finds a new external worktree only on its periodic scan (~20-25 s, found by a real Phase 8 run):
    `terminal create` answers selector_not_found until then. The adapter waits (bounded) instead of failing."""
    calls = []

    def runner(argv, timeout, cwd):
        calls.append(argv)
        if argv[1:3] == ["terminal", "create"] and len(calls) <= 2:
            return 1, json.dumps({"ok": False, "error": {"code": "selector_not_found", "message": "x"}}), ""
        return 0, json.dumps({"ok": True, "result": {"terminal": {"handle": "term_1"}}}), ""

    a = OrcaAdapter("o", {"binary": sys.executable, "worktree_discovery_poll_s": 0.01}, runner=runner)
    assert a.open_mailbox(str(tmp_path), "t") == "term_1"
    assert len(calls) == 3
    calls.clear()
    b = OrcaAdapter("o", {"binary": sys.executable, "worktree_discovery_poll_s": 0.01,
                          "worktree_discovery_timeout_s": 0.05},
                    runner=lambda argv, t, cwd: (1, json.dumps({"ok": False, "error": {"code": "selector_not_found"}}), ""))
    with pytest.raises(Exception, match="selector_not_found"):
        b.open_mailbox(str(tmp_path), "t")


def test_orca_requires_sender_terminal_error_is_surfaced(tmp_path, repo, fake_orca_bin):
    a = OrcaAdapter("o", {"binary": str(fake_orca_bin), "agent": "codex"})
    with pytest.raises(Exception, match="no_active_sender_terminal"):
        a._cli("orchestration", "run-create", "--objective", "x")


def test_acp_policy_bypass_is_detected(tmp_path, repo):
    res = _adapter("bypass", tmp_path / "l").run_task(_task(tmp_path, repo), lambda e: None)
    assert res.status == AgentStatus.SUCCEEDED
    assert sorted(c["id"] for c in res.external["unmediated_tool_calls"]) == ["sh1", "sh2"]
    assert res.external["unmediated_in_scope"] == 1  # sh0: read-only command, allowed by the policy anyway
    assert any("NOT enforced" in w for w in res.external["warnings"])
    strict = AcpAdapter("fake", {"command": ACP_CMD, "require_mediation": True, "env": {"FAKE_ACP_MODE": "bypass"}})
    res = strict.run_task(_task(tmp_path, repo), lambda e: None)
    assert res.status == AgentStatus.FAILED and not res.retryable


def test_acp_inject_files_and_agent_cancelled_turn(tmp_path, repo):
    """OpenCode-style: injected ask-mode config, read-only to the agent, hidden from git, removed after;
    a turn the agent ends as 'cancelled' after a denial gets the result reminder."""
    from tests.conftest import git

    log = tmp_path / "agent.log"
    cfg = {"permission": {"bash": "ask", "edit": "ask"}}
    a = AcpAdapter("oc", {"command": ACP_CMD, "inject_files": {"opencode.json": cfg},
                          "env": {"FAKE_ACP_MODE": "cancel_on_deny", "FAKE_ACP_LOG": str(log)}})
    res = a.run_task(_task(tmp_path, repo, policy=POLICY_ENG), lambda e: None)
    assert res.status == AgentStatus.SUCCEEDED, res.error
    assert res.external["nudged"] is True and res.usage.input_tokens == 110  # usage summed over both turns
    entries = _log(log)
    assert json.loads(next(e["injected"] for e in entries if "injected" in e)) == cfg
    assert any(e.get("edit_injected_allowed") is False for e in entries)  # even with worktree write scope
    assert not (repo / "opencode.json").exists()  # removed after the task
    assert git(repo, "status", "--porcelain") == ""  # never visible to git while present
    # an existing project file is never overwritten
    (repo / "opencode.json").write_text("{}")
    res = a.run_task(_task(tmp_path, repo, policy=POLICY_ENG), lambda e: None)
    assert (repo / "opencode.json").read_text() == "{}"
    assert any("already exists" in w for w in res.external["warnings"])


def test_antigravity_is_acp_only():
    with pytest.raises(ValueError, match="ACP-only"):
        OrcaAdapter("x", {"agent": "antigravity"})
    with pytest.raises(ValueError, match="ACP-only"):
        build_adapters(base_config(Path("/tmp"), Path("/tmp"), harnesses={
            "agy": {"type": "orca", "options": {"agent": "antigravity"}}},
            roles={"coordinator": {"harness": "agy"}, "engineer": {"harness": "agy"}}))


def test_acp_session_config_and_in_scope_bypass(tmp_path, repo):
    log = tmp_path / "agent.log"
    a = AcpAdapter("agy-like", {"command": ACP_CMD, "session_config": {"mode": "default"},
                                "env": {"FAKE_ACP_MODE": "good", "FAKE_ACP_LOG": str(log)}})
    res = a.run_task(_task(tmp_path, repo), lambda e: None)
    assert res.status == AgentStatus.SUCCEEDED and res.external["session_config"] == {"mode": "default"}
    assert any(e.get("mode") == "default" for e in _log(log) if "prompt_kind" in e)
    bad = AcpAdapter("x", {"command": ACP_CMD, "session_config": {"nope": "1"}, "env": {"FAKE_ACP_MODE": "good"}})
    r = bad.run_task(_task(tmp_path, repo), lambda e: None)
    assert r.status == AgentStatus.FAILED and not r.retryable


def test_unrequested_write_to_own_result_file_is_in_scope():
    from researchloop.adapters.acp import AcpClientHandler

    h = AcpClientHandler("/wt", "/res", POLICY_RO, [])
    upd = lambda i, kind, path: h.on_notification("session/update", {"update": {  # noqa: E731
        "sessionUpdate": "tool_call", "toolCallId": i, "kind": kind, "locations": [{"path": path}] if path else []}})
    upd("a", "edit", "/res/out.json")
    upd("b", "edit", "/wt/kernel.py")
    upd("c", "execute", None)
    out, ok, sbx = h.unmediated_tool_calls()
    assert [x["id"] for x in ok] == ["a"] and sorted(x["id"] for x in out) == ["b", "c"] and not sbx


def test_harness_sandbox_covers_unasked_commands_not_edits():
    from researchloop.adapters.acp import AcpClientHandler

    h = AcpClientHandler("/wt", "/res", {**POLICY_RO, "allow_execute": True}, [], sandboxed_execute=True)
    upd = lambda i, kind, path, cmd=None: h.on_notification("session/update", {"update": {  # noqa: E731
        "sessionUpdate": "tool_call", "toolCallId": i, "kind": kind, "rawInput": {"command": cmd} if cmd else None,
        "locations": [{"path": path}] if path else []}})
    upd("sh", "execute", None, "python -m pytest -q")
    upd("ed", "edit", "/wt/kernel.py")
    out, ok, sbx = h.unmediated_tool_calls()
    assert [x["id"] for x in sbx] == ["sh"] and [x["id"] for x in out] == ["ed"]
    deny = AcpClientHandler("/wt", "/res", {"mode": "deny_all", "allow_readonly_execute": False}, [],
                            sandboxed_execute=True)
    deny.on_notification("session/update", {"update": {"sessionUpdate": "tool_call", "toolCallId": "x",
                                                       "kind": "execute", "rawInput": {"command": "make"}}})
    assert [x["id"] for x in deny.unmediated_tool_calls()[0]] == ["x"]  # deny_all: sandbox does not excuse it


def test_harness_sandbox_rejects_unknown_value():
    with pytest.raises(ValueError, match="harness_sandbox"):
        AcpAdapter("fake", {"command": ACP_CMD, "harness_sandbox": "workspace-write"})


def test_acp_env_unset_strips_host_session(monkeypatch):
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "host")
    monkeypatch.setenv("CLAUDE_EFFORT", "keep")
    a = AcpAdapter("claude", {"command": ACP_CMD, "env_unset": ["CLAUDECODE", "CLAUDE_CODE_*"],
                              "env": {"CLAUDE_CODE_X": "explicit"}})
    env = a._env()
    assert "CLAUDECODE" not in env and "CLAUDE_CODE_SESSION_ID" not in env
    assert env["CLAUDE_EFFORT"] == "keep" and env["CLAUDE_CODE_X"] == "explicit"  # explicit env wins


def test_acp_unasked_readonly_command_out_of_scope_when_policy_forbids(tmp_path, repo):
    policy = {**POLICY_RO, "allow_readonly_execute": False}
    res = _adapter("bypass", tmp_path / "l").run_task(_task(tmp_path, repo, policy=policy), lambda e: None)
    assert sorted(c["id"] for c in res.external["unmediated_tool_calls"]) == ["sh0", "sh1", "sh2"]


def test_acp_prompt_suffix_is_appended(tmp_path, repo):
    log = tmp_path / "agent.log"
    a = AcpAdapter("fake", {"command": ACP_CMD, "env": {"FAKE_ACP_MODE": "good", "FAKE_ACP_LOG": str(log)},
                            "prompt_suffix": "Use your edit tool for the result file."})
    res = a.run_task(_task(tmp_path, repo), lambda e: None)
    assert res.status == AgentStatus.SUCCEEDED, res.error
    sent = [json.loads(x)["msg"] for x in Path(res.external["transcript"]).read_text().splitlines()]
    prompts = [m["params"]["prompt"][0]["text"] for m in sent if m.get("method") == "session/prompt"]
    assert prompts and prompts[0].endswith("\n\nUse your edit tool for the result file.")


def test_readonly_classifier_git_global_options():
    """Found in the Phase 4 real run: a reviewer's `git -C <worktree> status && echo ... && git -C ... diff`
    was denied because the path after -C was taken for the subcommand."""
    from researchloop.adapters.acp import is_readonly_command

    wt = "/home/u/.local/share/researchloop/worktrees/p/run/it2"
    assert is_readonly_command(f'git -C {wt} status && echo "--- DIFF STAT ---" && git -C {wt} diff --stat a b')
    assert is_readonly_command(f"git --no-pager -C {wt} log --oneline -n 5")
    assert is_readonly_command("git status && git log --oneline -n 5 && git diff --stat a b")
    assert not is_readonly_command("git -c core.pager=touch_x log")  # -c can set an executing pager
    assert not is_readonly_command(f"git -C {wt} commit -m x")
    assert not is_readonly_command(f"git -C {wt} checkout main")
    assert not is_readonly_command("git -C")
