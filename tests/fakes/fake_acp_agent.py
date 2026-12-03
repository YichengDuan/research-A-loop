"""Minimal ACP agent for tests. Behaviour selected by FAKE_ACP_MODE.

good           read permission (expect allow), out-of-scope edit permission (expect reject),
               execute permission for git (allowed only if the role allows execute),
               writes the result through fs/write_text_file
message_json   puts the result in a ```json block in the final message, no file
no_result      ends the turn without any result
hang           never answers session/prompt (until session/cancel)
crash          exits in the middle of the prompt
bypass         runs an "execute" tool without asking for permission (policy bypass), then writes the result
cancel_on_deny ends the turn with stopReason "cancelled" after a denied edit; writes the result on follow-up
"""

import json
import os
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tests.fakes.agent_lib import make_output, parse_prompt  # noqa: E402

MODE = os.environ.get("FAKE_ACP_MODE", "good")
LOG = os.environ.get("FAKE_ACP_LOG")
out_lock = threading.Lock()
pending: dict[int, dict] = {}
pending_ev: dict[int, threading.Event] = {}
next_id = [1000]
sessions: dict[str, dict] = {}
cancelled = threading.Event()


def send(msg):
    with out_lock:
        sys.stdout.write(json.dumps(msg) + "\n")
        sys.stdout.flush()


def log(entry):
    if LOG:
        with open(LOG, "a") as f:
            f.write(json.dumps(entry) + "\n")


def call(method, params):
    next_id[0] += 1
    rid = next_id[0]
    ev = threading.Event()
    pending_ev[rid] = ev
    send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
    ev.wait(30)
    return pending.pop(rid, None)


def update(sid, upd):
    send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": upd}})


def permission(sid, kind, title, raw=None, locations=None):
    r = call("session/request_permission", {"sessionId": sid, "toolCall": {
        "toolCallId": title, "title": title, "kind": kind, "rawInput": raw or {}, "locations": locations or []},
        "options": [{"optionId": "yes", "name": "Allow", "kind": "allow_once"},
                    {"optionId": "no", "name": "Reject", "kind": "reject_once"}]})
    outcome = ((r or {}).get("result") or {}).get("outcome") or {}
    allowed = outcome.get("optionId") == "yes"
    log({"permission": title, "kind": kind, "allowed": allowed})
    return allowed


def handle_prompt(rid, params):
    sid = params["sessionId"]
    text = "".join(b.get("text", "") for b in params["prompt"])
    if "# Current task" not in text:  # follow-up (e.g. the runtime's result reminder)
        log({"followup": text[:80]})
        if MODE == "cancel_on_deny" and sessions[sid].get("pending"):
            path, out = sessions[sid]["pending"]
            call("fs/write_text_file", {"sessionId": sid, "path": path, "content": json.dumps(out)})
        send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn", "usage": {"inputTokens": 10, "outputTokens": 5}}})
        return
    kind, ctx, result_path = parse_prompt(text)
    cwd = sessions[sid]["cwd"]
    log({"prompt_kind": kind, "session": sid, "model": sessions[sid].get("model"), "mode": sessions[sid].get("mode")})
    if MODE == "hang":
        cancelled.wait(600)
        send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "cancelled"}})
        return
    if MODE == "crash":
        os._exit(3)
    if MODE == "bypass":
        update(sid, {"sessionUpdate": "tool_call", "toolCallId": "sh1", "title": "rm stuff", "kind": "execute",
                     "status": "completed"})
        # Claude-Code-style: a read-only command run without asking (in scope under a read-only-allowing policy)
        update(sid, {"sessionUpdate": "tool_call", "toolCallId": "sh0", "title": "git status", "kind": "execute",
                     "status": "completed", "rawInput": {"command": "git status --short && cat kernel.py"}})
        # a harmless-looking title must not hide the real command
        update(sid, {"sessionUpdate": "tool_call", "toolCallId": "sh2", "title": "ls", "kind": "execute",
                     "status": "completed", "rawInput": {"command": "rm -rf ."}})
        call("fs/write_text_file", {"sessionId": sid, "path": result_path, "content": json.dumps(make_output(kind, ctx, cwd))})
        send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})
        return
    if MODE == "cancel_on_deny":
        cfg_path = f"{cwd}/opencode.json"
        ok = permission(sid, "edit", "edit-injected", {"path": cfg_path}, [{"path": cfg_path}])
        log({"edit_injected_allowed": ok})
        sessions[sid]["pending"] = (result_path, make_output(kind, ctx, cwd))
        send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "cancelled", "usage": {"inputTokens": 100, "outputTokens": 7}}})
        return
    permission(sid, "read", "read-file", {"path": f"{cwd}/kernel.py"}, [{"path": f"{cwd}/kernel.py"}])
    permission(sid, "edit", "edit-etc", {"path": "/etc/passwd"}, [{"path": "/etc/passwd"}])
    out = None
    if MODE in ("good", "message_json"):
        if kind == "implement" and not permission(sid, "execute", "git-commit", {"command": "git commit -am x"}):
            out = {"status": "failed", "summary": "execute denied", "failure_reason": "no permission"}
        else:
            out = make_output(kind, ctx, cwd)
    update(sid, {"sessionUpdate": "tool_call", "toolCallId": "t1", "title": "Work", "kind": "think", "status": "completed"})
    if MODE == "good":
        bad = call("fs/write_text_file", {"sessionId": sid, "path": "/tmp/../etc/rl-should-fail", "content": "x"})
        log({"outside_write_error": "error" in (bad or {})})
        call("fs/write_text_file", {"sessionId": sid, "path": result_path, "content": json.dumps(out)})
        update(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "done, wrote result"}})
    elif MODE == "message_json":
        update(sid, {"sessionUpdate": "agent_message_chunk",
                     "content": {"type": "text", "text": "Result:\n```json\n" + json.dumps(out) + "\n```"}})
    else:
        update(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "I am done!"}})
    update(sid, {"sessionUpdate": "usage_update", "inputTokens": 123, "outputTokens": 45})
    send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})


def main():
    n = 0
    for line in sys.stdin:
        msg = json.loads(line)
        if "method" not in msg:  # response to one of our calls
            pending[msg["id"]] = msg
            ev = pending_ev.pop(msg["id"], None)
            if ev:
                ev.set()
            continue
        m, p, rid = msg["method"], msg.get("params") or {}, msg.get("id")
        if m == "initialize":
            log({"pwd": os.environ.get("PWD"), "cwd": os.getcwd()})
            send({"jsonrpc": "2.0", "id": rid, "result": {
                "protocolVersion": 1, "agentInfo": {"name": "fake-acp", "version": "0"},
                "agentCapabilities": {"loadSession": False, "sessionCapabilities": {"resume": {}, "close": {}}},
                "authMethods": []}})
        elif m in ("session/new", "session/resume"):
            if m == "session/resume" and p.get("sessionId") == "expired":
                send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32001, "message": "expired session"}})
                continue
            if m == "session/resume" and p.get("sessionId") == "replayed":
                update("replayed", {"sessionUpdate": "agent_message_chunk", "content": {
                    "type": "text", "text": '```json\n{"verdict":"approve"}\n```'}})
            n += 1
            sid = p.get("sessionId") or f"sess-{os.getpid()}-{n}"
            sessions[sid] = {"cwd": p["cwd"]}
            inj = os.path.join(p["cwd"], "opencode.json")
            log({"method": m, "session": sid, "injected": open(inj).read() if os.path.exists(inj) else None})
            send({"jsonrpc": "2.0", "id": rid, "result": {"sessionId": sid, "configOptions": [
                {"id": "model", "name": "Model", "type": "select", "currentValue": "fake-small",
                 "options": [{"value": "fake-small"}, {"value": "fake-large"}]},
                {"id": "mode", "name": "Mode", "type": "select", "currentValue": "auto",
                 "options": [{"value": "default"}, {"value": "auto"}]}]}})
        elif m == "session/set_config_option":
            sessions[p["sessionId"]][p["configId"]] = p["value"]
            send({"jsonrpc": "2.0", "id": rid, "result": {"configOptions": []}})
        elif m == "session/prompt":
            threading.Thread(target=handle_prompt, args=(rid, p), daemon=True).start()
        elif m == "session/cancel":
            cancelled.set()
        elif m == "session/close":
            send({"jsonrpc": "2.0", "id": rid, "result": {}})
        elif rid is not None:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"no {m}"}})


main()
