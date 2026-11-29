"""Orca (stablyai/orca) adapter via the Orca CLI's JSON output.

STATUS: verified against Stably Orca 1.4.278 (`orca-ide`, headless `orca-ide serve`, Linux) on
2026-11-26 with a real Codex worker. Field names below are the ones that release returned; the few
that were not observed live (escalation stop reasons) still go through ``_pick``.

Orca's orchestration commands must come from a live Orca terminal (otherwise
``no_active_sender_terminal``): an Orca coordinator is normally an agent inside a terminal that
Orca wakes. ResearchLoop is a program, so each task gets its own **mailbox terminal**: an Orca
terminal in the task worktree that runs ``sleep infinity`` (text Orca injects into it is never
executed). Every orchestration command passes ``--from <handle>``.

Mapping (ResearchLoop -> Orca CLI, all with --json --environment local):
    ensure repo        -> repo show / repo add --path <main checkout>; repo set
                          --external-worktree-visibility show (ResearchLoop worktrees are not
                          Orca-managed and are hidden otherwise: selector_not_found)
    mailbox            -> terminal create --worktree path:<task cwd> --command "sleep infinity"
    create_run         -> orchestration run-create --objective ... --from <mailbox>
    dispatch_task      -> orchestration task-create --spec-file ... --run ... --from ...
                          + orchestration worker-start --task ... --worktree current --agent ...
    receive_result     -> orchestration check --peek --wait --types worker_done,escalation,question
                          (non-consuming), persist each message id, THEN a consuming
                          `orchestration check` marks the batch handled. 1.4.278 returns no
                          deliveryId (a consuming check is the ack; `--ack <message id>` is
                          rejected as stale_delivery).
    question           -> orchestration reply --id <message id>
    get_task_status    -> orchestration worker-show --dispatch ...
    cancel_task        -> orchestration worker-stop --dispatch ...
    release_worker     -> orchestration worker-release --dispatch ...
    cleanup            -> terminal close --terminal <mailbox>
    recover            -> result file, else worker-show + peek the same mailbox (no blind
                          worker-start: it is not idempotent)

Each ResearchLoop agent task gets its own Orca Run, so a Run's mailbox only carries that task's mail.
The retired ``orchestration run`` / ``coordinator-start`` commands are never used.
"""

from __future__ import annotations

import fnmatch
import json
import os
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from researchloop.adapters.base import (
    AdapterError,
    AgentResult,
    AgentStatus,
    AgentTask,
    Capabilities,
    HarnessAdapter,
    OnStarted,
    Usage,
)

Runner = Callable[[list[str], float, str | None], tuple[int, str, str]]

# A host agent session (e.g. ResearchLoop started from inside Claude Code) must not leak into Orca.
DEFAULT_ENV_UNSET = ["CLAUDECODE", "CLAUDE_CODE_*", "CLAUDE_AGENT_SDK_*", "ANTHROPIC_BASE_URL",
                     "ORCA_TERMINAL_HANDLE", "ORCA_PAIRING_CODE"]
WAKE_TYPES = "worker_done,escalation,question"


def _pick(obj: Any, *paths: str) -> Any:
    """First non-null value among dotted paths, e.g. _pick(r, 'runId', 'run.id')."""
    for path in paths:
        cur = obj
        for part in path.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                cur = None
                break
        if cur is not None:
            return cur
    return None


def is_gnome_screen_reader(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            head = f.read(2048)
    except OSError:
        return False
    return b"The Orca Team" in head or b"orca.orca" in head or b"Igalia" in head


def resolve_orca_binary(explicit: str | None = None) -> tuple[str | None, str]:
    candidates = [explicit] if explicit else ["orca-ide", "orca"]
    for c in candidates:
        if not c:
            continue
        p = shutil.which(os.path.expanduser(c)) or (c if os.path.isabs(c) and os.path.exists(c) else None)
        if not p:
            continue
        if is_gnome_screen_reader(os.path.realpath(p)):
            if explicit:
                return None, f"{p} is the GNOME Orca screen reader, not Stably Orca"
            continue
        return p, "ok"
    return None, "Stably Orca CLI not found (expected `orca-ide` on Linux; `/usr/bin/orca` is usually the GNOME screen reader)"


class OrcaError(AdapterError):
    def __init__(self, msg: str, code: str | None = None, retryable: bool = True):
        super().__init__(msg, retryable=retryable)
        self.code = code


class OrcaAdapter(HarnessAdapter):
    """options:
        binary: path to the Orca CLI (default: search orca-ide, then orca; GNOME screen reader rejected)
        agent: Orca agent id for worker-start (e.g. codex, claude, opencode; never antigravity: ACP-only)
        environment: local             (--environment; pins this machine's Orca)
        register_repo: true            register the main checkout with Orca and show external worktrees
        check_timeout_ms: 300000       per `check --peek --wait` call
        cli_timeout_s: 120
        env_unset: [...]               removed from the CLI's environment (default: host agent sessions)
    The Orca runtime must already be running (`orca-ide serve` or the desktop app); this adapter never
    starts it, so the runtime's own environment is the operator's choice.
    """

    # harnesses that must only be driven over ACP (adapters/acp.py), never as Orca workers
    ACP_ONLY_AGENTS = {"antigravity", "agy"}

    def __init__(self, name: str, options: dict[str, Any] | None = None, runner: Runner | None = None):
        super().__init__(name, options)
        if str(self.options.get("agent", "")).lower() in self.ACP_ONLY_AGENTS:
            raise ValueError(f"harness {name}: Antigravity is ACP-only; configure it as "
                             f"`type: acp, options: {{command: [agy, acp]}}`, not through Orca")
        self.runner = runner or self._default_runner
        self._bin: str | None = None

    # ---------------------------------------------------------------- CLI plumbing
    def _env(self) -> dict[str, str]:
        drop = [str(p) for p in self.options.get("env_unset", DEFAULT_ENV_UNSET)]
        return {k: v for k, v in os.environ.items() if not any(fnmatch.fnmatchcase(k, p) for p in drop)}

    def _default_runner(self, argv: list[str], timeout: float, cwd: str | None) -> tuple[int, str, str]:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=self._env(),
                           stdin=subprocess.DEVNULL)
        return p.returncode, p.stdout, p.stderr

    def binary(self) -> str:
        if self._bin is None:
            b, why = resolve_orca_binary(self.options.get("binary"))
            if b is None:
                raise AdapterError(why, retryable=False)
            self._bin = b
        return self._bin

    def _cli(self, *args: str, cwd: str | None = None, timeout: float | None = None, env_flag: bool = True) -> Any:
        """Run one CLI command; returns the `result` object. Errors carry Orca's error code."""
        argv = [self.binary(), *args]
        e = self.options.get("environment", "local")
        if env_flag and e and "--environment" not in args:
            argv += ["--environment", e]
        if "--json" not in args:
            argv.append("--json")
        t = timeout or float(self.options.get("cli_timeout_s", 120))
        try:
            code, out, err = self.runner(argv, t, cwd)
        except subprocess.TimeoutExpired as ex:
            raise OrcaError(f"orca {' '.join(args[:2])} timed out after {t:.0f}s") from ex
        doc: Any = None
        try:  # whole output first (some commands pretty-print), then the last single-line JSON object
            doc = json.loads(out) if out.strip() else None
        except ValueError:
            for line in reversed([ln for ln in out.splitlines() if ln.strip().startswith("{")]):
                try:
                    doc = json.loads(line)
                    break
                except ValueError:
                    continue
        if doc is not None and not isinstance(doc, dict):
            doc = None
        if isinstance(doc, dict) and doc.get("ok") is False:
            er = doc.get("error") or {}
            c = er.get("code")
            raise OrcaError(f"orca {' '.join(args[:2])}: {c}: {str(er.get('message', ''))[:400]}", code=c,
                            retryable=c not in ("selector_not_found", "invalid_argument", "no_active_sender_terminal"))
        if code != 0:
            raise OrcaError(f"orca {' '.join(args[:2])} failed ({code}): {err.strip()[:500] or out.strip()[:500]}",
                            retryable=code not in (2, 64))
        if doc is None:
            if not out.strip():
                return {}
            raise OrcaError(f"orca {' '.join(args[:2])}: non-JSON output: {out[:300]}")
        return doc.get("result", doc) if isinstance(doc, dict) else doc

    # ---------------------------------------------------------------- Orca operations
    def discover_capabilities(self) -> dict[str, Any]:
        return self._cli("status", env_flag=False)

    @staticmethod
    def _main_checkout(cwd: str) -> str:
        p = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=cwd,
                           capture_output=True, text=True)
        if p.returncode != 0:
            raise AdapterError(f"{cwd} is not inside a git repository: {p.stderr.strip()}", retryable=False)
        common = Path(p.stdout.strip())
        return str(common.parent if common.name == ".git" else common)

    def ensure_repo(self, cwd: str, ext: dict[str, Any]) -> None:
        if not self.options.get("register_repo", True):
            return
        root = self._main_checkout(cwd)
        try:
            repo = _pick(self._cli("repo", "show", "--repo", f"path:{root}"), "repo") or {}
        except OrcaError as e:
            if e.code not in ("repo_not_found", "selector_not_found"):  # 1.4.278 says repo_not_found
                raise
            repo = _pick(self._cli("repo", "add", "--path", root), "repo") or {}
            ext["orca_repo_registered"] = root
        if repo.get("externalWorktreeVisibility") != "show":
            self._cli("repo", "set", "--repo", f"path:{root}", "--external-worktree-visibility", "show")
            ext["orca_repo_visibility_set"] = True
        ext["orca_repo_id"] = repo.get("id")

    def open_mailbox(self, cwd: str, title: str) -> str:
        # Orca discovers external worktrees on a periodic scan (1.4.278: ~20-25 s after `git worktree add`, no
        # command forces it), so a fresh ResearchLoop worktree is `selector_not_found` at first. Wait for it.
        deadline = time.time() + float(self.options.get("worktree_discovery_timeout_s", 90))
        while True:
            try:
                r = self._cli("terminal", "create", "--worktree", f"path:{cwd}", "--title", title[:60],
                              "--command", "sleep infinity", cwd=cwd)
                break
            except OrcaError as e:
                if e.code != "selector_not_found" or time.time() >= deadline:
                    raise
                time.sleep(float(self.options.get("worktree_discovery_poll_s", 3)))
        h = _pick(r, "terminal.handle", "handle")
        if not h:
            raise OrcaError(f"terminal create returned no handle: {r}")
        return str(h)

    def close_mailbox(self, handle: str) -> None:
        self._cli("terminal", "close", "--terminal", handle)

    def create_run(self, objective: str, mailbox: str, cwd: str) -> str:
        r = self._cli("orchestration", "run-create", "--objective", objective, "--from", mailbox, cwd=cwd)
        rid = _pick(r, "runId", "run.id")
        if not rid:
            raise OrcaError(f"run-create: no runId in {r}")
        return str(rid)

    def dispatch_task(self, task: AgentTask, spec_file: Path, run_id: str, mailbox: str) -> tuple[str, str]:
        r = self._cli("orchestration", "task-create", "--spec-file", str(spec_file), "--task-title",
                      task.task_id[:80], "--run", run_id, "--from", mailbox, cwd=task.cwd)
        tid = _pick(r, "taskId", "task.id")
        if not tid:
            raise OrcaError(f"task-create: no taskId in {r}")
        args = ["orchestration", "worker-start", "--task", str(tid), "--worktree", "current",
                "--agent", self.options.get("agent", "codex"), "--run", run_id, "--from", mailbox]
        if task.model:
            args += ["--model", task.model]
            if task.effort:
                args += ["--effort", task.effort]
        try:
            r = self._cli(*args, cwd=task.cwd, timeout=float(self.options.get("start_timeout_s", 300)))
        except OrcaError as e:  # never blindly re-run worker-start: it is not idempotent
            raise OrcaError(f"worker-start failed: {e}", code=e.code, retryable=False) from e
        did = _pick(r, "dispatchId", "dispatch.id")
        if not did:
            raise OrcaError(f"worker-start returned no dispatchId (failedStage={_pick(r, 'failedStage')}): {r}",
                            retryable=False)
        return str(tid), str(did)

    def peek(self, run_id: str, mailbox: str, timeout_ms: int, cwd: str) -> list[dict[str, Any]]:
        r = self._cli("orchestration", "check", "--peek", "--wait", "--types", WAKE_TYPES, "--timeout-ms",
                      str(timeout_ms), "--terminal", mailbox, "--run", run_id, cwd=cwd,
                      timeout=timeout_ms / 1000 + 60)
        msgs = _pick(r, "messages")
        return [m for m in msgs if isinstance(m, dict)] if isinstance(msgs, list) else []

    def consume(self, run_id: str, mailbox: str, cwd: str) -> list[dict[str, Any]]:
        r = self._cli("orchestration", "check", "--terminal", mailbox, "--run", run_id, cwd=cwd)
        msgs = _pick(r, "messages")
        return [m for m in msgs if isinstance(m, dict)] if isinstance(msgs, list) else []

    def get_task_status(self, dispatch_id: str) -> dict[str, Any]:
        return self._cli("orchestration", "worker-show", "--dispatch", dispatch_id)

    def send_message(self, dispatch_id: str, subject: str, body: str, mailbox: str) -> None:
        self._cli("orchestration", "send", "--to", f"dispatch:{dispatch_id}", "--subject", subject, "--body", body,
                  "--from", mailbox)

    def cancel_task(self, dispatch_id: str) -> None:
        self._cli("orchestration", "worker-stop", "--dispatch", dispatch_id)

    def release_worker(self, dispatch_id: str) -> dict[str, Any]:
        return self._cli("orchestration", "worker-release", "--dispatch", dispatch_id)

    # ---------------------------------------------------------------- HarnessAdapter
    def capabilities(self) -> Capabilities:
        return Capabilities(supports_structured_output=False, supports_resume=False, supports_cancel=True,
                            supports_worker_dispatch=True, supports_usage_reporting=False)

    def discover(self) -> dict[str, Any]:
        b, why = resolve_orca_binary(self.options.get("binary"))
        if b is None:
            return {"available": False, "verified": False, "notes": why}
        self._bin = b
        try:
            st = self.discover_capabilities()
        except AdapterError as e:
            return {"available": True, "verified": False, "binary": b, "notes": f"`status --json` failed: {e}"}
        rt = _pick(st, "runtime") or {}
        ready = rt.get("state") == "ready" and rt.get("reachable") is True
        try:
            agents = [a.get("id") for a in _pick(self._cli("agent", "installed", env_flag=False), "agents") or []]
        except AdapterError:
            agents = None
        agent = self.options.get("agent", "codex")
        notes = ("Orca runtime ready" if ready else "Orca runtime not ready: start `orca-ide serve` (or the app)")
        if agents is not None and agent not in agents:
            notes += f"; agent {agent!r} not installed on this host (installed: {agents})"
        return {"available": True, "verified": False, "binary": b, "runtime_ready": ready,
                "app_version": rt.get("appVersion"), "installed_agents": agents,
                "notes": notes + "; worker round-trip not exercised by doctor"}

    def run_task(self, task: AgentTask, on_started: OnStarted) -> AgentResult:
        store = self._store(task)
        spec_file = Path(task.result_path).with_suffix(".spec.md")
        spec_file.write_text(task.prompt)
        ext: dict[str, Any] = {"agent": self.options.get("agent", "codex")}
        try:
            self.ensure_repo(task.cwd, ext)
            ext["mailbox"] = self.open_mailbox(task.cwd, f"researchloop {task.task_id}")
            on_started(dict(ext))
            ext["orca_run_id"] = self.create_run(f"ResearchLoop {task.run_id} {task.task_id}", ext["mailbox"],
                                                 task.cwd)
            on_started(dict(ext))
            tid, did = self.dispatch_task(task, spec_file, ext["orca_run_id"], ext["mailbox"])
            ext.update(orca_task_id=tid, dispatch_id=did)
            on_started(dict(ext))
            return self._wait(task, ext, store)
        except AdapterError as e:
            self._close(ext)
            return AgentResult(status=AgentStatus.FAILED, error=str(e), external=ext, retryable=e.retryable)

    def _store(self, task: AgentTask):  # noqa: ANN202
        db = task.extra.get("state_db")
        if not db:
            return None
        from researchloop.storage.sqlite import Store

        return Store(db)

    def _close(self, ext: dict[str, Any]) -> None:
        if ext.get("mailbox") and not ext.get("mailbox_closed"):
            try:
                self.close_mailbox(ext["mailbox"])
                ext["mailbox_closed"] = True
            except AdapterError as e:
                ext.setdefault("warnings", []).append(f"mailbox close failed: {e}")

    def _handle(self, msgs: list[dict[str, Any]], task: AgentTask, ext: dict[str, Any],
                store: Any) -> AgentResult | None:
        """Persist each message once (exactly-once side effects), then evaluate it. A terminal message
        is evaluated even when it is a redelivered duplicate, so a crash after persisting it cannot
        strand the task; evaluating it twice is idempotent (it reads the result file)."""
        did = ext["dispatch_id"]
        result: AgentResult | None = None
        for msg in msgs:
            mid = str(_pick(msg, "id", "messageId") or "")
            mtype = _pick(msg, "type")
            mdid = _pick(msg, "payload.dispatchId", "dispatchId")
            outcome = _pick(msg, "payload.outcome", "outcome")
            first = True
            if store is not None and mid:
                with store.tx():
                    first = store.mark_message_processed("orca", mid, task.task_id)
                    if first:
                        store.event("orca_message", task.run_id, task.iteration_id, message=mid, type=mtype,
                                    outcome=outcome, dispatch=mdid, subject=_pick(msg, "subject"))
            if not first:
                ext["duplicates_skipped"] = ext.get("duplicates_skipped", 0) + 1
            ext.setdefault("messages", [])
            if mid and mid not in ext["messages"]:
                ext["messages"].append(mid)
            if mdid and mdid != did:
                continue  # not ours (cannot normally happen: one Run per task)
            if mtype == "question" and first:
                self._cli("orchestration", "reply", "--id", mid, "--body",
                          "ResearchLoop cannot answer questions mid-task. Use your best judgment, stay within the "
                          "task spec, and report uncertainty in the result file.", "--from", ext["mailbox"])
            elif mtype == "worker_done" and result is None:
                ext["worker_done"] = {"outcome": outcome, "subject": _pick(msg, "subject"),
                                      "files_modified": _pick(msg, "payload.filesModified")}
                if outcome == "succeeded":
                    out = self._read_result(task)
                    result = (AgentResult(status=AgentStatus.SUCCEEDED, output=out, external=ext, usage=Usage())
                              if out is not None else
                              AgentResult(status=AgentStatus.FAILED, external=ext,
                                          error="worker reported success but wrote no result file"))
                else:
                    result = AgentResult(status=AgentStatus.FAILED, external=ext,
                                         error=f"worker reported {outcome}: {str(_pick(msg, 'body'))[:500]}")
            elif mtype == "escalation" and result is None:
                reason = _pick(msg, "payload.stopReason", "stopReason")
                ext.setdefault("escalations", []).append(reason)
                if reason == "exited":
                    result = AgentResult(status=AgentStatus.INTERRUPTED, external=ext, error="worker exited")
        return result

    def _wait(self, task: AgentTask, ext: dict[str, Any], store: Any) -> AgentResult:
        deadline = time.time() + task.timeout_s
        run_id, mailbox, did = ext["orca_run_id"], ext["mailbox"], ext["dispatch_id"]
        result: AgentResult | None = None
        while result is None and time.time() < deadline:
            remaining_ms = int(min(float(self.options.get("check_timeout_ms", 300000)),
                                   (deadline - time.time()) * 1000))
            msgs = self.peek(run_id, mailbox, max(remaining_ms, 1000), task.cwd)
            if not msgs:
                continue
            result = self._handle(msgs, task, ext, store)
            try:  # only now mark the batch handled: everything in it is persisted first
                batch = self.consume(run_id, mailbox, task.cwd)
                result = result or self._handle(batch, task, ext, store)
            except AdapterError as e:  # persisted already; a redelivery is deduplicated
                ext.setdefault("warnings", []).append(f"consume failed: {e}")
        if result is None:
            try:
                self.cancel_task(did)
            except AdapterError:
                pass
            result = AgentResult(status=AgentStatus.FAILED, external=ext, error="timed out waiting for worker_done")
        elif ext.get("worker_done"):
            try:
                self.release_worker(did)
            except AdapterError as e:
                ext.setdefault("warnings", []).append(f"release failed: {e}")
        self._close(ext)
        result.external = ext
        return result

    @staticmethod
    def _read_result(task: AgentTask) -> dict[str, Any] | None:
        p = Path(task.result_path)
        if not p.exists():
            return None
        try:
            v = json.loads(p.read_text())
            return v if isinstance(v, dict) else None
        except ValueError:
            return None

    def recover(self, task: AgentTask, external: dict[str, Any]) -> AgentResult | None:
        did = external.get("dispatch_id")
        if not did:
            if external.get("mailbox"):
                self._close(dict(external))
            return None  # crashed before worker-start returned: nothing to adopt
        out = self._read_result(task)
        if out is not None:
            ext = dict(external)
            self._close(ext)
            return AgentResult(status=AgentStatus.SUCCEEDED, output=out, external=ext)
        try:
            st = self.get_task_status(did)
        except AdapterError:
            return None
        if _pick(st, "stopReason") == "exited" or _pick(st, "state") in ("failed", "stopped", "released"):
            ext = dict(external)
            self._close(ext)
            return None
        return self._wait(task, dict(external), self._store(task))  # running or unread mail: keep waiting

    def cancel(self, task: AgentTask, external: dict[str, Any]) -> None:
        if external.get("dispatch_id"):
            self.cancel_task(external["dispatch_id"])
        self._close(dict(external))
