"""Agent Client Protocol (ACP) adapter: one generic client for every ACP-speaking harness.

ACP (https://agentclientprotocol.com) is JSON-RPC 2.0 over the agent's stdio, one JSON
message per line. ResearchLoop is the *client*: it starts the agent process, opens a
session in the task's working directory, sends one prompt and answers the agent's
requests for permissions and file access according to the role's ``PermissionPolicy``.

Verified harness commands (see docs/compatibility.md):

    antigravity:  ["agy", "acp"]
    deepseek:     ["dsh", "--profile", "acp"]
    opencode:     ["/opt/OpenCode/resources/opencode-cli", "acp"]
    codex:        ["codex-acp"]          (npm @agentclientprotocol/codex-acp; session_config mode: read-only)
    claude:       ["claude-agent-acp"]   (npm @agentclientprotocol/claude-agent-acp)

The result contract is a JSON file written by the agent (``task.result_path``) and
schema-validated by the gateway. The agent's chat text is never treated as success. As a
fallback only, a fenced ```json block in the final agent message is accepted, and it goes
through the same schema validation.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import psutil

from researchloop.adapters.base import (
    AdapterError,
    AgentResult,
    AgentStatus,
    AgentTask,
    Capabilities,
    HarnessAdapter,
    OnStarted,
    Usage,
    classify_error,
)

PROTOCOL_VERSION = 1
CLIENT_INFO = {"name": "researchloop", "title": "ResearchLoop", "version": "0.2.0"}


class AcpError(Exception):
    def __init__(self, msg: str, code: int | None = None, data: Any = None):
        super().__init__(msg)
        self.code, self.data = code, data


# ============================================================================ permissions
_PATH_KEYS = ("path", "file_path", "filePath", "abs_path", "absolute_path", "target", "destination",
              "notebook_path", "TargetFile", "AbsolutePath")


def _under(path: str, roots: list[str]) -> bool:
    try:
        rp = Path(path).expanduser().resolve()
    except (OSError, RuntimeError):
        return False
    for r in roots:
        try:
            rp.relative_to(Path(r).resolve())
            return True
        except ValueError:
            continue
    return False


def _paths_of(tool_call: dict[str, Any], cwd: str) -> list[str]:
    paths = [loc.get("path") for loc in tool_call.get("locations") or [] if isinstance(loc, dict)]
    raw = tool_call.get("rawInput")
    if isinstance(raw, dict):
        for k in _PATH_KEYS:
            if isinstance(raw.get(k), str):
                paths.append(raw[k])
    return [p if os.path.isabs(p) else os.path.join(cwd, p) for p in paths if p]


def _command_of(tool_call: dict[str, Any]) -> str:
    raw = tool_call.get("rawInput")
    if isinstance(raw, dict):
        c = raw.get("command") or raw.get("cmd") or raw.get("CommandLine")
        if isinstance(c, list):
            return " ".join(map(str, c))
        if isinstance(c, str):
            return c
    return str(tool_call.get("title") or "")


_READONLY_CMDS = {"ls", "cat", "head", "tail", "grep", "rg", "wc", "pwd", "tree", "stat", "file", "du", "echo",
                  "which", "basename", "dirname", "realpath", "sort", "uniq", "cut", "nl", "less", "diff"}
_READONLY_GIT = {"log", "diff", "show", "status", "rev-parse", "ls-files", "branch", "blame", "describe", "tag"}


def is_readonly_command(cmd: str) -> bool:
    """Conservative classifier for simple read-only shell commands."""
    cmd = re.sub(r"\s2>\s*/dev/null|\s2>&1", " ", cmd)  # discarding/merging stderr is harmless
    if not cmd.strip() or re.search(r"[<>`]|\$\(|\bsudo\b", cmd):
        return False
    for seg in re.split(r"&&|\|\||;|\|", cmd):
        words = seg.strip().split()
        if not words:
            continue
        w0 = os.path.basename(words[0])
        if w0 == "cd" and len(words) <= 2:
            continue
        if w0 == "find":
            if any(x in words for x in ("-exec", "-execdir", "-delete", "-ok", "-fprint", "-fls")):
                return False
            continue
        if w0 == "git":
            # global options before the subcommand: `-C <path>` and `--no-pager` are harmless; anything else
            # (notably `-c key=value`, which can set an executing pager/alias) is not read-only
            rest = words[1:]
            while rest and rest[0].startswith("-"):
                if rest[0] == "-C" and len(rest) > 1:
                    rest = rest[2:]
                elif rest[0] == "--no-pager":
                    rest = rest[1:]
                else:
                    return False
            sub = rest[0] if rest else ""
            words = ["git", *rest]
            if sub not in _READONLY_GIT or (sub in ("branch", "tag") and len(words) > 2 and not words[2].startswith("-")):
                return False
            continue
        if w0 not in _READONLY_CMDS:
            return False
    return True


def decide_permission(policy: dict[str, Any], tool_call: dict[str, Any], cwd: str,
                      result_dir: str) -> tuple[bool, str]:
    """Pure policy function: (allow?, reason). Unknown or out-of-scope requests are denied."""
    mode = policy.get("mode", "policy")
    if mode == "allow_all":
        return True, "policy allow_all"
    if mode == "deny_all":
        return False, "policy deny_all"
    kind = tool_call.get("kind") or "other"
    if kind in ("edit", "delete", "move"):
        roots = [result_dir] + ([cwd] if policy.get("write_scope") == "worktree" else [])
        paths = _paths_of(tool_call, cwd)
        if not paths:
            ok = policy.get("write_scope") == "worktree"
            return ok, "write without explicit path " + ("allowed in worktree scope" if ok else "denied")
        bad = [p for p in paths if not _under(p, roots)]
        return (not bad), ("write inside allowed roots" if not bad else f"write outside allowed roots: {bad}")
    if kind == "execute":
        cmd = _command_of(tool_call)
        if not policy.get("allow_execute"):
            if policy.get("allow_readonly_execute", True) and is_readonly_command(cmd):
                return True, "read-only command allowed"
            return False, "execute not allowed for this role (only simple read-only commands)"
        for pat in policy.get("execute_deny_patterns", []):
            if re.search(pat, cmd):
                return False, f"command matches deny pattern {pat!r}"
        return True, "execute allowed"
    if kind == "fetch":
        return bool(policy.get("allow_fetch")), "fetch " + ("allowed" if policy.get("allow_fetch") else "denied")
    if kind in policy.get("allow_kinds", ["read", "search", "think"]):
        return True, f"{kind} allowed"
    return False, f"tool kind {kind!r} not allowed"


# ============================================================================ connection
class AcpConnection:
    """Newline-delimited JSON-RPC 2.0 over a child process's stdio."""

    def __init__(self, argv: list[str], cwd: str, env: dict[str, str], stderr_path: Path,
                 transcript_path: Path | None, handler: "AcpClientHandler"):
        stderr_path.parent.mkdir(parents=True, exist_ok=True)
        self._stderr = open(stderr_path, "ab")
        self._transcript = open(transcript_path, "a") if transcript_path else None
        try:
            self.proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=self._stderr, start_new_session=True, close_fds=True)
        except OSError as e:
            self._stderr.close()
            raise AdapterError(f"cannot start ACP agent {argv[0]!r}: {e}", retryable=False) from e
        try:
            self.ctime = psutil.Process(self.proc.pid).create_time()
        except psutil.Error:
            self.ctime = 0.0
        self.handler = handler
        self._wlock = threading.Lock()
        self._plock = threading.Lock()
        self._pending: dict[int, dict[str, Any]] = {}
        self._next = 0
        self.closed = threading.Event()
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _log(self, direction: str, msg: dict[str, Any]) -> None:
        if self._transcript:
            self._transcript.write(json.dumps({"t": round(time.time(), 3), "dir": direction, "msg": msg}) + "\n")
            self._transcript.flush()

    def _send(self, msg: dict[str, Any]) -> None:
        data = (json.dumps(msg) + "\n").encode()
        with self._wlock:
            self._log("out", msg)
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write(data)
                self.proc.stdin.flush()
            except (BrokenPipeError, ValueError, OSError) as e:
                raise AcpError(f"agent stdin closed: {e}") from e

    def _read_loop(self) -> None:
        assert self.proc.stdout is not None
        for raw in self.proc.stdout:
            line = raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                self._log("in-nonjson", {"line": line[:2000].decode(errors="replace")})
                continue
            self._log("in", msg)
            if "method" in msg and "id" in msg:
                threading.Thread(target=self._serve_request, args=(msg,), daemon=True).start()
            elif "method" in msg:
                try:
                    self.handler.on_notification(msg["method"], msg.get("params") or {})
                except Exception:  # noqa: BLE001 - never kill the reader
                    pass
            elif "id" in msg:
                with self._plock:
                    slot = self._pending.get(msg["id"])
                if slot is not None:
                    slot["msg"] = msg
                    slot["event"].set()
        self.closed.set()
        with self._plock:
            for slot in self._pending.values():
                slot["event"].set()

    def _serve_request(self, msg: dict[str, Any]) -> None:
        try:
            result = self.handler.on_request(msg["method"], msg.get("params") or {})
            reply = {"jsonrpc": "2.0", "id": msg["id"], "result": result}
        except AcpError as e:
            reply = {"jsonrpc": "2.0", "id": msg["id"], "error": {"code": e.code or -32603, "message": str(e)}}
        except Exception as e:  # noqa: BLE001
            reply = {"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32603, "message": f"client error: {e}"}}
        try:
            self._send(reply)
        except AcpError:
            pass

    def request(self, method: str, params: dict[str, Any], timeout: float | None = 60) -> Any:
        with self._plock:
            self._next += 1
            rid = self._next
            slot: dict[str, Any] = {"event": threading.Event(), "msg": None}
            self._pending[rid] = slot
        try:
            self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
            if not slot["event"].wait(timeout):
                raise TimeoutError(f"ACP request {method} timed out after {timeout}s")
            msg = slot["msg"]
            if msg is None:
                raise AcpError(f"agent exited before answering {method} (exit code {self.proc.poll()})")
            if "error" in msg:
                err = msg["error"] or {}
                raise AcpError(f"{method}: {err.get('message')}", err.get("code"), err.get("data"))
            return msg.get("result")
        finally:
            with self._plock:
                self._pending.pop(rid, None)

    def notify(self, method: str, params: dict[str, Any]) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def close(self, grace: float = 5.0) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            pass
        kill_process_group(self.proc.pid, self.ctime)
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        self._stderr.close()
        if self._transcript:
            self._transcript.close()


def kill_process_group(pid: int, ctime: float | None) -> None:
    try:
        p = psutil.Process(pid)
        if ctime and abs(p.create_time() - ctime) > 0.01:
            return  # pid reused by something else
    except psutil.Error:
        pass
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        deadline = time.time() + 3
        while time.time() < deadline:
            try:
                os.killpg(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.1)


# ============================================================================ client side
class AcpClientHandler:
    """Answers agent->client requests and accumulates session updates."""

    def __init__(self, cwd: str, result_dir: str, policy: dict[str, Any], extra_read_roots: list[str],
                 protected_files: list[str] | None = None, sandboxed_execute: bool = False):
        self.cwd, self.result_dir, self.policy = cwd, result_dir, policy
        self.sandboxed_execute = sandboxed_execute
        self.protected_files = [str(Path(p).resolve()) for p in protected_files or []]
        self.mediated_ids: set[str] = set()
        self.prompt_usage: dict[str, int] = {}
        self.read_roots = [cwd, result_dir, *extra_read_roots]
        self.write_roots = [result_dir] + ([cwd] if policy.get("write_scope") == "worktree" else [])
        self.message_chunks: list[str] = []
        self.message_id: str | None = None
        self.collect_updates = True
        self.tool_calls: dict[str, dict[str, Any]] = {}
        self.permission_log: list[dict[str, Any]] = []
        self.usage: dict[str, Any] = {}
        self.update_counts: dict[str, int] = {}
        self.last_activity = time.time()

    # notifications
    def on_notification(self, method: str, params: dict[str, Any]) -> None:
        self.last_activity = time.time()
        if method != "session/update" or not self.collect_updates:
            return
        upd = params.get("update") or {}
        kind = upd.get("sessionUpdate", "?")
        self.update_counts[kind] = self.update_counts.get(kind, 0) + 1
        if kind == "agent_message_chunk":
            c = upd.get("content") or {}
            if c.get("type") == "text":
                mid = upd.get("messageId")
                if mid is not None and mid != self.message_id:
                    self.message_chunks.clear()
                    self.message_id = mid
                self.message_chunks.append(c.get("text", ""))
        elif kind in ("tool_call", "tool_call_update"):
            tid = upd.get("toolCallId", "?")
            rec = self.tool_calls.setdefault(tid, {})
            for k in ("title", "kind", "status"):
                if upd.get(k) is not None:
                    rec[k] = upd[k]
            if isinstance(upd.get("rawInput"), dict) and _command_of({"rawInput": upd["rawInput"]}):
                rec["command"] = _command_of({"rawInput": upd["rawInput"]})
            paths = _paths_of(upd, self.cwd)
            if paths:
                rec["paths"] = sorted(set(rec.get("paths", [])) | set(paths))
        elif kind in ("usage_update", "context_usage", "usage"):
            self.usage = {k: v for k, v in upd.items() if k != "sessionUpdate"}

    def final_message(self) -> str:
        return "".join(self.message_chunks)

    def unmediated_tool_calls(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        """Side-effecting tool calls run without asking the runtime: (out_of_scope, in_scope, sandboxed).

        An unrequested write whose every known path is inside the role's write roots (e.g. its own
        result file) is in scope, and so is an unrequested command that the runtime's own conservative
        classifier calls read-only when the policy allows those (Claude Code runs such commands without
        asking, even in "Manual" mode). Other commands and writes elsewhere / to unknown paths are not.

        With ``sandboxed_execute`` (adapter option ``harness_sandbox: read-only``) an unasked command
        ran inside the harness's own read-only OS sandbox (no writes, no network; Codex ``mode:
        read-only``, verified), so it is recorded as sandboxed when the policy permits commands at all.
        Unasked edits are never covered by this.
        """
        ro_ok = self.policy.get("allow_readonly_execute", True)
        exec_ok = self.policy.get("mode") != "deny_all" and (ro_ok or self.policy.get("allow_execute"))
        out, ok, sbx = [], [], []
        for k, v in self.tool_calls.items():
            if v.get("kind") not in ("edit", "delete", "move", "execute") or k in self.mediated_ids:
                continue
            paths = v.get("paths") or []
            if v.get("kind") == "execute":
                in_scope = ro_ok and is_readonly_command(v.get("command") or v.get("title") or "")
                if not in_scope and self.sandboxed_execute and exec_ok:
                    sbx.append({"id": k, **v})
                    continue
            else:
                in_scope = (bool(paths) and all(_under(p, self.write_roots) for p in paths)
                            and not self._is_protected(paths))
            (ok if in_scope else out).append({"id": k, **v})
        return out, ok, sbx

    def add_prompt_usage(self, resp: Any) -> None:
        u = (resp or {}).get("usage") if isinstance(resp, dict) else None
        if isinstance(u, dict):
            for src, dst in (("inputTokens", "input"), ("outputTokens", "output")):
                if isinstance(u.get(src), int):
                    self.prompt_usage[dst] = self.prompt_usage.get(dst, 0) + u[src]

    def _is_protected(self, paths: list[str]) -> bool:
        return any(str(Path(p).resolve()) in self.protected_files for p in paths)

    # requests
    def on_request(self, method: str, params: dict[str, Any]) -> Any:
        self.last_activity = time.time()
        if method == "session/request_permission":
            return self._permission(params)
        if method == "fs/read_text_file":
            path = params.get("path", "")
            if not _under(path, self.read_roots):
                raise AcpError(f"read outside allowed roots: {path}", -32602)
            text = Path(path).read_text(errors="replace")
            line, limit = params.get("line"), params.get("limit")
            if line or limit:
                lines = text.splitlines(keepends=True)
                start = max(0, (line or 1) - 1)
                text = "".join(lines[start:start + limit] if limit else lines[start:])
            return {"content": text}
        if method == "fs/write_text_file":
            path = params.get("path", "")
            if not _under(path, self.write_roots) or self._is_protected([path]):
                self.permission_log.append({"tool": "fs/write_text_file", "path": path, "allowed": False})
                raise AcpError(f"write outside allowed roots: {path}", -32602)
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(params.get("content", ""))
            return None
        raise AcpError(f"method not supported by ResearchLoop client: {method}", -32601)

    def _permission(self, params: dict[str, Any]) -> dict[str, Any]:
        tc = params.get("toolCall") or {}
        if tc.get("toolCallId"):
            self.mediated_ids.add(str(tc["toolCallId"]))
        allow, reason = decide_permission(self.policy, tc, self.cwd, self.result_dir)
        if allow and tc.get("kind") in ("edit", "delete", "move") and self._is_protected(_paths_of(tc, self.cwd)):
            allow, reason = False, "runtime-injected harness config is read-only"
        options = params.get("options") or []
        want = ("allow_once", "allow_always") if allow else ("reject_once", "reject_always")
        chosen = next((o for k in want for o in options if o.get("kind") == k), None)
        self.permission_log.append({"title": tc.get("title"), "kind": tc.get("kind"), "allowed": allow,
                                    "reason": reason, "option": chosen.get("optionId") if chosen else None})
        if chosen is None:
            return {"outcome": {"outcome": "cancelled"}}
        return {"outcome": {"outcome": "selected", "optionId": chosen["optionId"]}}


def _git_exclude(cwd: str, name: str) -> None:
    """Hide an injected file from git (works for linked worktrees: uses the common info/exclude)."""
    p = subprocess.run(["git", "rev-parse", "--git-path", "info/exclude"], cwd=cwd, capture_output=True, text=True)
    if p.returncode != 0:
        return
    path = Path(cwd) / p.stdout.strip()
    line = f"/{name}"
    existing = path.read_text().splitlines() if path.exists() else []
    if line not in existing:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f:
            f.write(("\n" if existing and existing[-1] != "" else "") + line + "\n")


_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)


def json_from_message(text: str) -> dict[str, Any] | None:
    blocks = _JSON_BLOCK.findall(text)
    for b in reversed(blocks):
        try:
            v = json.loads(b)
            if isinstance(v, dict):
                return v
        except ValueError:
            continue
    s = text.strip()
    if s.startswith("{") and s.endswith("}"):
        try:
            v = json.loads(s)
            return v if isinstance(v, dict) else None
        except ValueError:
            return None
    return None


# ============================================================================ adapter
class AcpAdapter(HarnessAdapter):
    """options:
        command: [argv...]            required, e.g. ["agy", "acp"]
        env: {K: V}                   extra environment for the agent process
        env_unset: [name|glob...]     variables removed from the agent's environment (fnmatch globs), e.g.
                                      Claude: ["CLAUDECODE", "CLAUDE_CODE_*"] so a run started inside a
                                      Claude Code session does not leak the host session into the agent
        auth_method: str | null       ACP authenticate methodId (only if the agent needs it)
        init_timeout_s: 60
        session_timeout_s: 120        session/new|resume timeout
        model_config_id: "model"      config option id used for --model (DSH: "model")
        effort_config_id: "reasoning_effort"
        accept_message_json: true     accept a ```json block in the final message as fallback
        prefer_message_json: false    ask for a JSON final message, useful for read-only roles
        nudge_missing_result: true    one same-session reminder when a turn ends without the result file
        inject_files: {name: content} files written into the session cwd for the task's duration, hidden
                                      from git, read-only to the agent, removed afterwards. Used to make
                                      a harness route tool calls through ACP permission requests, e.g.
                                      OpenCode: {"opencode.json": {"permission": {"bash": "ask", ...}}}
        require_mediation: false      fail the task if the agent ran side-effecting tools outside its scope
                                      without asking
        prompt_suffix: str|null       harness-specific instruction appended to every task prompt, e.g. Codex:
                                      write the result file with its edit tool (asked over ACP) rather than a
                                      shell redirect (an execute call a result-only policy denies)
        session_config: {id: value}   ACP session config options set on every session, e.g. Antigravity
                                      {mode: default} ("ask before edits and commands")
        harness_sandbox: null|read-only  declare that commands the agent runs WITHOUT asking execute in
                                      the harness's own read-only OS sandbox (Codex with session_config
                                      {mode: read-only}: read-only filesystem, no network; verified with
                                      `codex sandbox`). Such calls are recorded as `unmediated_sandboxed`
                                      instead of policy violations. Writes still have to be asked for.
    """

    def __init__(self, name: str, options: dict[str, Any] | None = None):
        super().__init__(name, options)
        cmd = self.options.get("command")
        if not cmd or not isinstance(cmd, list):
            raise ValueError(f"harness {name}: ACP options.command must be an argv list")
        if self.options.get("prefer_message_json") and not self.options.get("accept_message_json", True):
            raise ValueError("prefer_message_json requires accept_message_json")
        self.command: list[str] = [os.path.expanduser(str(c)) for c in cmd]
        if self.options.get("harness_sandbox") not in (None, "read-only"):
            raise ValueError(f"harness {name}: unsupported harness_sandbox "
                             f"{self.options.get('harness_sandbox')!r} (only read-only is verified)")
        self._caps: dict[str, Any] | None = None

    # ---------------------------------------------------------------- capabilities
    def capabilities(self) -> Capabilities:
        c = self._caps or {}
        sc = c.get("sessionCapabilities") or {}
        return Capabilities(supports_structured_output=False,
                            supports_resume=bool(sc.get("resume") is not None or c.get("loadSession")),
                            supports_cancel=True, supports_worker_dispatch=False,
                            supports_usage_reporting=False)

    def _env(self) -> dict[str, str]:
        env = dict(os.environ)
        drop = [str(p) for p in self.options.get("env_unset") or []]
        if drop:
            env = {k: v for k, v in env.items() if not any(fnmatch.fnmatchcase(k, p) for p in drop)}
        env.update({k: str(v) for k, v in (self.options.get("env") or {}).items()})
        return env

    def _connect(self, cwd: str, handler: AcpClientHandler, log_dir: Path, tag: str) -> AcpConnection:
        env = self._env()
        env["PWD"] = str(Path(cwd).resolve())  # Popen(cwd=) does not update $PWD; some agents trust it
        return AcpConnection(self.command, cwd, env, log_dir / f"{tag}.stderr.log",
                             log_dir / f"{tag}.transcript.jsonl", handler)

    def _initialize(self, conn: AcpConnection) -> dict[str, Any]:
        res = conn.request("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "clientCapabilities": {"fs": {"readTextFile": True, "writeTextFile": True}, "terminal": False},
            "clientInfo": CLIENT_INFO,
        }, timeout=float(self.options.get("init_timeout_s", 60)))
        if not isinstance(res, dict) or res.get("protocolVersion") != PROTOCOL_VERSION:
            raise AdapterError(f"unsupported ACP protocol version: {res and res.get('protocolVersion')}")
        self._caps = res.get("agentCapabilities") or {}
        return res

    def discover(self) -> dict[str, Any]:
        """ACP `initialize` handshake only: proves the binary speaks ACP. Spends no tokens."""
        import shutil
        import tempfile

        exe = self.command[0]
        if not (os.path.isabs(exe) and os.path.exists(exe)) and shutil.which(exe) is None:
            return {"available": False, "verified": False, "notes": f"{exe} not found on PATH"}
        with tempfile.TemporaryDirectory() as td:
            h = AcpClientHandler(td, td, {"mode": "deny_all"}, [])
            try:
                conn = self._connect(td, h, Path(td), "discover")
            except AdapterError as e:
                return {"available": False, "verified": False, "notes": str(e)}
            try:
                res = self._initialize(conn)
            except Exception as e:  # noqa: BLE001
                return {"available": True, "verified": False, "notes": f"initialize failed: {e}"}
            finally:
                conn.close(grace=1)
        caps = res.get("agentCapabilities") or {}
        return {"available": True, "verified": True, "agent_info": res.get("agentInfo"),
                "protocol_version": res.get("protocolVersion"), "agent_capabilities": caps,
                "auth_methods": [m.get("id") for m in res.get("authMethods") or []],
                "capabilities": self.capabilities().model_dump(),
                "notes": "ACP initialize handshake OK (session/prompt not exercised by doctor)"}

    def _inject(self, cwd: str, external: dict[str, Any]) -> tuple[list[Path], list[str]]:
        created: list[Path] = []
        protected: list[str] = []
        for name, content in (self.options.get("inject_files") or {}).items():
            if "/" in name or name in ("", ".", ".."):
                raise AdapterError(f"inject_files: {name!r} must be a plain file name", retryable=False)
            target = Path(cwd) / name
            protected.append(str(target))
            if target.exists():
                external["warnings"].append(f"{target} already exists; not injecting. The harness's own "
                                            f"permission settings apply")
                continue
            _git_exclude(cwd, name)
            target.write_text(content if isinstance(content, str) else json.dumps(content, indent=2))
            created.append(target)
        if created:
            external["injected_files"] = [str(p) for p in created]
        return created, protected

    # ---------------------------------------------------------------- task
    def run_task(self, task: AgentTask, on_started: OnStarted) -> AgentResult:
        result_dir = task.extra.get("result_dir") or str(Path(task.result_path).parent)
        log_dir = Path(result_dir).parent / "acp_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        policy = task.extra.get("permissions") or {"mode": "policy"}
        tag = re.sub(r"[^A-Za-z0-9_.-]+", "-", task.task_id)
        external: dict[str, Any] = {"transcript": str(log_dir / f"{tag}.transcript.jsonl"),
                                    "stderr": str(log_dir / f"{tag}.stderr.log"), "warnings": []}
        try:
            injected, protected = self._inject(task.cwd, external)
        except AdapterError as e:
            return AgentResult(status=AgentStatus.FAILED, error=str(e), external=external, retryable=False)
        handler = AcpClientHandler(task.cwd, result_dir, policy, list(task.extra.get("read_roots", [])), protected,
                                   sandboxed_execute=self.options.get("harness_sandbox") == "read-only")
        try:
            conn = self._connect(task.cwd, handler, log_dir, tag)
        except AdapterError:
            for f in injected:
                f.unlink(missing_ok=True)
            raise
        external.update(pid=conn.proc.pid, ctime=conn.ctime)
        on_started(dict(external))
        sid: str | None = None
        try:
            init = self._initialize(conn)
            external["agent_info"] = init.get("agentInfo")
            caps = init.get("agentCapabilities") or {}
            if self.options.get("auth_method"):
                conn.request("authenticate", {"methodId": self.options["auth_method"]}, timeout=120)
            # session/load can replay old messages, usage and tool notifications. Only the
            # current prompt may contribute a result. Permission requests remain mediated.
            handler.collect_updates = False
            sid, sess = self._open_session(conn, task, caps, external)
            external["session_id"] = sid
            on_started({"session_id": sid})
            self._configure(conn, sid, sess, task, external)
            handler.collect_updates = True

            prompt_timeout = task.timeout_s
            try:
                text = task.prompt + (f"\n\n{self.options['prompt_suffix']}" if self.options.get("prompt_suffix") else "")
                resp = conn.request("session/prompt", {"sessionId": sid,
                                                        "prompt": [{"type": "text", "text": text}]},
                                    timeout=prompt_timeout)
                handler.add_prompt_usage(resp)
                stop_reason = (resp or {}).get("stopReason")
            except TimeoutError:
                try:
                    conn.notify("session/cancel", {"sessionId": sid})
                except AcpError:
                    pass
                external["stop_reason"] = "timeout"
                return self._finish(task, handler, external, AgentStatus.FAILED,
                                    f"agent did not finish within {prompt_timeout}s (cancelled)", retryable=True)
            external["stop_reason"] = stop_reason
            msg_json = (json_from_message(handler.final_message())
                        if self.options.get("accept_message_json", True) else None)
            # "cancelled" here was not requested by us (we only cancel on timeout, above): some agents
            # (e.g. OpenCode) end the turn that way after a permission denial
            if (stop_reason in ("end_turn", "cancelled") and not Path(task.result_path).exists() and msg_json is None
                    and self.options.get("nudge_missing_result", True)):
                # one reminder in the same session (context preserved) before declaring failure
                external["nudged"] = True
                reminder = ("Return just one JSON object matching the requested schema as your final message."
                            if self.options.get("prefer_message_json") else
                            f"You ended your turn without writing the required result file `{task.result_path}`. "
                            "Write it now: exactly one JSON object matching the schema from the task. If some tool was "
                            "denied, proceed without it and say so inside the JSON.")
                handler.message_chunks.clear()
                resp = conn.request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": reminder}]},
                    timeout=min(300.0, task.timeout_s))
                handler.add_prompt_usage(resp)
                stop_reason = (resp or {}).get("stopReason")
                external["stop_reason"] = stop_reason
            if stop_reason == "refusal":
                return self._finish(task, handler, external, AgentStatus.FAILED, "agent refused", retryable=False)
            return self._finish(task, handler, external, AgentStatus.SUCCEEDED, None)
        except AcpError as e:
            if classify_error(str(e)) == "quota":
                r = self._finish(task, handler, external, AgentStatus.FAILED,
                                 f"provider quota/balance exhausted: {e}", retryable=False)
                r.error_class = "quota"
                return r
            auth = e.code == -32000 or "auth" in str(e).lower()
            msg = f"ACP error: {e}" + (" (authentication required: log in to the harness, or set "
                                       "options.auth_method)" if auth else "")
            return self._finish(task, handler, external, AgentStatus.FAILED, msg, retryable=not auth)
        except AdapterError as e:
            return self._finish(task, handler, external, AgentStatus.FAILED, str(e), retryable=e.retryable)
        except TimeoutError as e:
            return self._finish(task, handler, external, AgentStatus.FAILED, str(e), retryable=True)
        finally:
            keep = task.extra.get("keep_session") and self.capabilities().supports_resume
            if sid and not keep and ((self._caps or {}).get("sessionCapabilities") or {}).get("close") is not None:
                try:
                    conn.request("session/close", {"sessionId": sid}, timeout=15)
                except Exception:  # noqa: BLE001 - best effort
                    pass
            conn.close()
            for f in injected:
                f.unlink(missing_ok=True)

    def _open_session(self, conn: AcpConnection, task: AgentTask, caps: dict[str, Any],
                      external: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        t = float(self.options.get("session_timeout_s", 120))
        base = {"cwd": task.cwd, "mcpServers": []}
        sc = caps.get("sessionCapabilities") or {}
        if task.resume_session:
            for method, ok in (("session/resume", sc.get("resume") is not None),
                               ("session/load", bool(caps.get("loadSession")))):
                if not ok:
                    continue
                try:
                    res = conn.request(method, {"sessionId": task.resume_session, **base}, timeout=t) or {}
                    external["resumed_via"] = method
                    return task.resume_session, res
                except (AcpError, TimeoutError) as e:
                    external["warnings"].append(f"{method} failed ({e}); starting a new session")
        res = conn.request("session/new", base, timeout=t) or {}
        sid = res.get("sessionId")
        if not sid:
            raise AdapterError("session/new returned no sessionId")
        return sid, res

    def _configure(self, conn: AcpConnection, sid: str, sess: dict[str, Any], task: AgentTask,
                   external: dict[str, Any]) -> None:
        opts = sess.get("configOptions") or []
        ids = {o.get("id") for o in opts if isinstance(o, dict)}

        def set_opt(cfg_id: str, value: str, what: str) -> None:
            if cfg_id in ids:
                conn.request("session/set_config_option", {"sessionId": sid, "configId": cfg_id, "value": value},
                             timeout=30)
                return
            if what == "model" and sess.get("models") is not None:
                conn.request("session/set_model", {"sessionId": sid, "modelId": value}, timeout=30)
                return
            raise AdapterError(f"{self.name}: agent does not expose a '{cfg_id}' option; refusing to run with "
                               f"an unrequested default {what}", retryable=False)

        for cfg_id, value in (self.options.get("session_config") or {}).items():
            if cfg_id not in ids:
                raise AdapterError(f"{self.name}: agent has no session config option {cfg_id!r}", retryable=False)
            conn.request("session/set_config_option", {"sessionId": sid, "configId": cfg_id, "value": value},
                         timeout=30)
            external.setdefault("session_config", {})[cfg_id] = value
        if task.model:
            set_opt(self.options.get("model_config_id", "model"), task.model, "model")
        if task.effort:
            try:
                set_opt(self.options.get("effort_config_id", "reasoning_effort"), task.effort, "effort")
            except AdapterError as e:
                external["warnings"].append(str(e))  # effort is advisory; model is not

    def _finish(self, task: AgentTask, handler: AcpClientHandler, external: dict[str, Any], status: AgentStatus,
                error: str | None, retryable: bool = True) -> AgentResult:
        external.update(tool_calls=len(handler.tool_calls), update_counts=handler.update_counts,
                        permissions=handler.permission_log[-50:], usage_raw=handler.usage or None)
        final = handler.final_message()
        external["final_message_tail"] = final[-2000:]
        output = None
        rp = Path(task.result_path)
        if rp.exists():
            try:
                output = json.loads(rp.read_text())
                external["output_source"] = "result_file"
            except ValueError as e:
                error = error or f"result file is not valid JSON: {e}"
        elif status == AgentStatus.SUCCEEDED and self.options.get("accept_message_json", True):
            output = json_from_message(final)
            if output is not None:
                external["output_source"] = "final_message_json"
        if status == AgentStatus.SUCCEEDED and output is None:
            status, error = AgentStatus.FAILED, error or "agent ended its turn without writing the result file"
        unmediated, in_scope, sandboxed = handler.unmediated_tool_calls()
        if in_scope:
            external["unmediated_in_scope"] = len(in_scope)
        if sandboxed:
            external["unmediated_sandboxed"] = len(sandboxed)
        if unmediated:
            external["unmediated_tool_calls"] = unmediated[:50]
            external["warnings"].append(
                f"{len(unmediated)} side-effecting tool call(s) ran without a permission request: the runtime's "
                f"permission policy was NOT enforced for this harness")
            if self.options.get("require_mediation") and status == AgentStatus.SUCCEEDED:
                status, error, retryable = (AgentStatus.FAILED, "harness bypassed the permission policy "
                                            "(require_mediation)", False)
        u = handler.usage or {}
        pu = handler.prompt_usage
        usage = Usage(input_tokens=pu.get("input") or u.get("inputTokens") or u.get("input_tokens"),
                      output_tokens=pu.get("output") or u.get("outputTokens") or u.get("output_tokens"),
                      cost_usd=u.get("costUsd") or u.get("cost_usd"))  # None => unavailable, never estimated
        return AgentResult(status=status, output=output, error=error, usage=usage, external=external,
                           retryable=retryable)

    # ---------------------------------------------------------------- recovery
    def recover(self, task: AgentTask, external: dict[str, Any]) -> AgentResult | None:
        """The stdio connection died with the previous runtime, so it cannot be re-attached.
        Kill any leftover agent process, then use the result file if one was written. Otherwise
        return None so the gateway re-dispatches (resuming ``session_id`` when supported)."""
        pid = external.get("pid")
        if pid:
            kill_process_group(int(pid), external.get("ctime"))
        rp = Path(task.result_path)
        if rp.exists():
            try:
                out = json.loads(rp.read_text())
                return AgentResult(status=AgentStatus.SUCCEEDED, output=out,
                                   external={"recovered_from": "result_file"})
            except ValueError:
                return None
        return None

    def cancel(self, task: AgentTask, external: dict[str, Any]) -> None:
        if external.get("pid"):
            kill_process_group(int(external["pid"]), external.get("ctime"))
