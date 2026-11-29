"""Fake `orca-ide` CLI for adapter tests. State lives in $FAKE_ORCA_STATE (JSON).

Mirrors the JSON shapes Stably Orca 1.4.278 returned on the real machine ({"ok", "result"} envelopes,
`runId` / `taskId` / `dispatchId`, `result.messages[]` with `id`, `type`, `payload.outcome`), and
its rules: orchestration commands need `--from <terminal>` (no_active_sender_terminal), ResearchLoop
worktrees need `repo set --external-worktree-visibility show` (selector_not_found), `check --peek`
does not mark mail handled, a plain `check` does, and `--ack <message id>` is stale_delivery.

worker-start runs the "worker" synchronously (it writes the result file named in the spec) and
queues a worker_done message in the Run's mailbox. FAKE_ORCA_FAIL_FIRST_CONSUME=1 makes the first
consuming check fail (a crash after persisting but before marking handled).
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tests.fakes.agent_lib import make_output, parse_prompt  # noqa: E402

STATE = os.environ["FAKE_ORCA_STATE"]


def load():
    if os.path.exists(STATE):
        return json.load(open(STATE))
    return {"repos": {}, "terminals": {}, "runs": {}, "tasks": {}, "dispatches": {}, "msgs": [], "consumes": 0,
            "calls": []}


def save(s):
    json.dump(s, open(STATE, "w"))


def arg(args, name, default=None):
    return args[args.index(name) + 1] if name in args else default


def err(code, msg=""):
    print(json.dumps({"ok": False, "error": {"code": code, "message": msg or code}}))
    return 1


def main(argv):
    s = load()
    s["calls"].append(argv)
    try:
        rc, out = run(s, argv)
    finally:
        save(s)
    if rc:
        return err(*out)
    print(json.dumps({"ok": True, "result": out}))
    return 0


def run(s, argv):  # noqa: C901
    head = argv[:2]
    if argv[:1] == ["status"]:
        return 0, {"app": {"running": True}, "runtime": {"state": "ready", "reachable": True, "appVersion": "fake"}}
    if head == ["agent", "installed"]:
        return 0, {"agents": [{"id": "claude"}, {"id": "codex"}, {"id": "antigravity"}]}
    if head == ["repo", "show"]:
        path = arg(argv, "--repo").removeprefix("path:")
        return (0, {"repo": s["repos"][path]}) if path in s["repos"] else (1, ("repo_not_found",))
    if head == ["repo", "add"]:
        path = arg(argv, "--path")
        s["repos"][path] = {"id": f"repo-{len(s['repos']) + 1}", "path": path, "externalWorktreeVisibility": "hide"}
        return 0, {"repo": s["repos"][path]}
    if head == ["repo", "set"]:
        path = arg(argv, "--repo").removeprefix("path:")
        s["repos"][path]["externalWorktreeVisibility"] = arg(argv, "--external-worktree-visibility")
        return 0, {"repo": s["repos"][path]}
    if head == ["terminal", "create"]:
        wt = arg(argv, "--worktree").removeprefix("path:")
        visible = any(wt == p or r["externalWorktreeVisibility"] == "show" for p, r in s["repos"].items())
        if not visible:
            return 1, ("selector_not_found",)
        h = f"term_{len(s['terminals']) + 1}"
        s["terminals"][h] = {"worktree": wt, "command": arg(argv, "--command"), "open": True}
        return 0, {"terminal": {"handle": h, "title": arg(argv, "--title")}}
    if head == ["terminal", "close"]:
        s["terminals"][arg(argv, "--terminal")]["open"] = False
        return 0, {"close": {"handle": arg(argv, "--terminal"), "ptyKilled": True}}
    if head[0] == "orchestration" and head[1] in ("run-create", "task-create", "worker-start", "reply", "send"):
        frm = arg(argv, "--from")
        if not frm or not s["terminals"].get(frm, {}).get("open"):
            return 1, ("no_active_sender_terminal",)
    if head == ["orchestration", "run-create"]:
        rid = f"run_{len(s['runs']) + 1}"
        s["runs"][rid] = {"objective": arg(argv, "--objective"), "home": arg(argv, "--from")}
        return 0, {"runId": rid, "objective": arg(argv, "--objective")}
    if head == ["orchestration", "task-create"]:
        tid = f"task_{len(s['tasks']) + 1}"
        s["tasks"][tid] = {"spec_file": arg(argv, "--spec-file"), "run": arg(argv, "--run"), "status": "ready"}
        return 0, {"taskId": tid, "status": "ready"}
    if head == ["orchestration", "worker-start"]:
        tid = arg(argv, "--task")
        did = f"ctx_{len(s['dispatches']) + 1}"
        cwd = s["terminals"][arg(argv, "--from")]["worktree"]
        prompt = open(s["tasks"][tid]["spec_file"]).read()
        kind, ctx, result_path = parse_prompt(prompt)
        result = make_output(kind, ctx, cwd)
        os.makedirs(os.path.dirname(result_path), exist_ok=True)
        json.dump(result, open(result_path, "w"))
        run_id = s["tasks"][tid]["run"]
        s["dispatches"][did] = {"task": tid, "run": run_id, "agent": arg(argv, "--agent"), "state": "succeeded"}
        s["tasks"][tid]["status"] = "completed"
        s["msgs"].append({"id": f"msg_{len(s['msgs']) + 1}", "run": run_id, "handled": False,
                          "type": "worker_done", "subject": "done", "body": "ok",
                          "payload": {"taskId": tid, "dispatchId": did, "outcome": "succeeded",
                                      "reportPath": result_path}})
        return 0, {"dispatchId": did, "taskId": tid, "runId": run_id, "state": "ready", "agent": arg(argv, "--agent")}
    if head == ["orchestration", "check"]:
        if "--ack" in argv:
            return 1, ("stale_delivery", "message id, not a delivery id")
        run_id = arg(argv, "--run")
        unread = [m for m in s["msgs"] if m["run"] == run_id and not m["handled"]]
        if "--peek" not in argv:
            if os.environ.get("FAKE_ORCA_FAIL_FIRST_CONSUME") and s["consumes"] == 0:
                s["consumes"] += 1
                return 1, ("transport_error", "simulated crash before the batch was marked handled")
            s["consumes"] += 1
            for m in unread:
                m["handled"] = True
        return 0, {"messages": [{k: v for k, v in m.items() if k not in ("run", "handled")} for m in unread]}
    if head == ["orchestration", "worker-release"]:
        s["dispatches"][arg(argv, "--dispatch")]["state"] = "released"
        return 0, {"dispatchId": arg(argv, "--dispatch"), "state": "released", "processAction": "closed_agent_terminal"}
    if head == ["orchestration", "worker-show"]:
        d = s["dispatches"].get(arg(argv, "--dispatch"))
        return (0, {"dispatchId": arg(argv, "--dispatch"), **d}) if d else (1, ("not_found",))
    if head == ["orchestration", "worker-stop"]:
        return 0, {"stopped": True}
    return 1, ("unknown_command", f"fake orca: unknown command {argv}")


sys.exit(main([a for a in sys.argv[1:] if a != "--json"]))
