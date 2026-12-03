"""Agent gateway: the only path from the loop to a harness.

Responsibilities: prompt assembly, persistence of every task *before* it starts, idempotent
re-entry after a crash (recover instead of re-dispatch), bounded attempts, concurrency limit,
schema validation of outputs and usage/budget accounting.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from researchloop.adapters.base import AgentResult, AgentStatus, AgentTask, HarnessAdapter, classify_error
from researchloop.config import Config, RoleConfig
from researchloop.core.state import CONTRACTS
from researchloop.scheduler.runner import process_alive
from researchloop.storage.sqlite import Store, dumps, loads


@dataclass
class GatewayResult:
    ok: bool
    output: BaseModel | None = None
    error: str | None = None
    task_id: str | None = None
    blocked: bool = False  # harness cannot proceed without a human (e.g. quota exhausted)


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", s)


def default_prompt(role: str) -> str:
    return resources.files("researchloop.prompts").joinpath(f"{role}.md").read_text()


class AgentGateway:
    def __init__(self, cfg: Config, store: Store, adapters: dict[str, HarnessAdapter]):
        self.cfg, self.store, self.adapters = cfg, store, adapters

    def role_cfg(self, role: str) -> RoleConfig:
        return getattr(self.cfg.roles, role)

    def adapter_for(self, role: str, harness: str | None = None) -> HarnessAdapter:
        h = harness or self.role_cfg(role).harness
        if h is None:
            raise KeyError(f"role {role} has no harness configured")
        return self.adapters[h]

    def role_enabled(self, role: str) -> bool:
        return self.role_cfg(role).harness is not None

    # ------------------------------------------------------------------ prompts
    def build_prompt(self, role: str, kind: str, context: dict[str, Any], result_path: str,
                     schema: dict[str, Any], *, message_result: bool = False) -> str:
        rc = self.role_cfg(role)
        base = Path(self.cfg.resolve(rc.prompt_file)).read_text() if rc.prompt_file else default_prompt(role)
        header = (
            f"{base.strip()}\n\n"
            f"# Current task: `{kind}`\n\n"
            f"## Context (JSON, authoritative)\n```json\n{json.dumps(context, indent=2, default=str)}\n```\n\n"
            f"## Output contract (mandatory)\n"
        )
        if message_result:
            return (header + "Return exactly one JSON object matching this schema as your entire final message. "
                    "No result file is requested. Report failures using the same schema.\n\n"
                    f"```json\n{json.dumps(schema, indent=2)}\n```\n")
        return header + (
            f"When you are done, write exactly one JSON object that validates against the JSON Schema below "
            f"to this file (create parent directories if needed):\n\n`{result_path}`\n\n"
            f"Write nothing else to that file. The runtime reads only that file; your chat reply is not "
            f"treated as a result. If you cannot complete the task, still write the file with a status/"
            f"verdict that says so. Some tool calls may be denied by the runtime's permission policy; if that "
            f"happens, continue with what you can do and still write the file.\n\n```json\n{json.dumps(schema, indent=2)}\n```\n"
        )

    # ------------------------------------------------------------------ concurrency
    def _acquire_slot(self, task_id: str, deadline: float) -> None:
        limit = self.cfg.agents.max_concurrent
        while True:
            with self.store.tx():
                running = self.store.all(
                    "SELECT t.task_id, r.driver_pid, r.driver_ctime FROM agent_tasks t JOIN runs r "
                    "ON r.run_id=t.run_id WHERE t.status='running' AND t.task_id!=?", task_id)
                live = [r for r in running if process_alive(r["driver_pid"], r["driver_ctime"])]
                if len(live) < limit:
                    self.store.update("agent_tasks", "task_id", task_id, status="running",
                                      started_at=time.time())
                    return
            if time.time() > deadline:
                raise TimeoutError("timed out waiting for an agent concurrency slot")
            time.sleep(1.0)

    # ------------------------------------------------------------------ main entry
    def run(self, run_id: str, iteration_id: str | None, role: str, kind: str, key: str,
            context: dict[str, Any], cwd: str, harness: str | None = None,
            contract: type[BaseModel] | None = None) -> GatewayResult:
        """``harness`` overrides the role's configured harness (evidence-based reviewer routing);
        it must be one of the configured, authorized harnesses. ``contract`` replaces the kind's
        output contract with a compatible extension (Phase 4 hypothesis graph)."""
        contract = contract or CONTRACTS[kind]
        schema = contract.model_json_schema()
        rc = self.role_cfg(role)
        adapter = self.adapter_for(role, harness)
        base_key = _slug(key)
        max_attempts = self.cfg.agents.max_task_attempts

        prior = self.store.all("SELECT * FROM agent_tasks WHERE run_id=? AND task_id LIKE ? ORDER BY attempt",
                               run_id, f"{base_key}:a%")
        for row in prior:  # idempotent re-entry
            if row["status"] == "succeeded":
                return GatewayResult(True, contract.model_validate(loads(row["result_json"])),
                                     task_id=row["task_id"])
            if row["status"] in ("running", "pending"):
                task = AgentTask.model_validate(loads(row["request_json"]))
                res = None
                try:
                    res = adapter.recover(task, loads(row["external_json"]) or {})
                except Exception as e:  # noqa: BLE001
                    self.store.event("agent_recover_error", run_id, iteration_id, task_id=row["task_id"], error=str(e))
                if res is not None:
                    out = self._finish(row["task_id"], task, res, contract)
                    if out.ok:
                        return out
                else:
                    with self.store.tx():
                        self.store.update("agent_tasks", "task_id", row["task_id"], status="interrupted",
                                          finished_at=time.time(), error="lost after runtime restart")
                        self.store.event("agent_task_interrupted", run_id, iteration_id, task_id=row["task_id"])

        attempts_used = len(self.store.all("SELECT 1 FROM agent_tasks WHERE run_id=? AND task_id LIKE ? "
                                           "AND status!='quota_exhausted'", run_id, f"{base_key}:a%"))
        attempt_no = len(self.store.all("SELECT 1 FROM agent_tasks WHERE run_id=? AND task_id LIKE ?",
                                        run_id, f"{base_key}:a%"))
        last_error: str | None = None
        resume_session = None
        if prior:
            ext = loads(prior[-1]["external_json"]) or {}
            resume_session = ext.get("session_id")
            last_error = prior[-1]["error"]
        # a routed harness (reviewer routing) runs with its own model, never the role's: the role's model
        # belongs to the role's harness (found on a real run: Antigravity rejected an OpenCode model id)
        routed = harness is not None and harness != rc.harness
        model = (self.cfg.harnesses[harness].options.get("model") if routed else rc.model)
        effort = None if routed else rc.effort
        reuse = (self.cfg.agents.reuse_coordinator_session and role == "coordinator"
                 and self.cfg.harnesses[adapter.name].type == "acp")
        if reuse and not prior:
            row = self.store.one(
                "SELECT request_json, external_json FROM agent_tasks WHERE run_id=? AND role='coordinator' "
                "AND harness=? AND status='succeeded' ORDER BY finished_at DESC LIMIT 1", run_id, adapter.name)
            if row:
                prev = AgentTask.model_validate_json(row["request_json"])
                if (prev.cwd, prev.model, prev.effort) == (cwd, model, effort):
                    resume_session = (loads(row["external_json"]) or {}).get("session_id")
        while attempts_used < max_attempts:
            attempts_used += 1
            attempt_no += 1
            task_id = f"{base_key}:a{attempt_no}"
            result_path = str(self.cfg.state_dir / "agent_results" / f"{_slug(task_id)}.json")
            ctx = dict(context)
            if reuse:
                ctx["turn_instruction"] = ("Use this turn's context, output schema and result path. "
                                           "They supersede earlier turns, including any old candidate or decision.")
            if last_error:
                ctx["previous_attempt_error"] = last_error
            hc = self.cfg.harnesses[adapter.name]
            message_result = hc.type == "acp" and hc.options.get("prefer_message_json", False)
            prompt = self.build_prompt(role, kind, ctx, result_path, schema, message_result=message_result)
            task = AgentTask(task_id=task_id, run_id=run_id, iteration_id=iteration_id, role=role, kind=kind,
                             prompt=prompt, output_schema=schema,
                             context=ctx, cwd=cwd, result_path=result_path, timeout_s=rc.timeout_s,
                             model=model, effort=effort, allowed_tools=rc.allowed_tools,
                             max_budget_usd=rc.max_budget_usd, resume_session=resume_session,
                             extra={**rc.extra, "permissions": rc.permissions.model_dump(), "keep_session": reuse,
                                    "result_dir": str(Path(result_path).parent),
                                    "state_db": str(self.store.path)})
            Path(result_path).parent.mkdir(parents=True, exist_ok=True)
            if Path(result_path).exists():
                Path(result_path).unlink()
            with self.store.tx():
                self.store.execute(
                    "INSERT INTO agent_tasks(task_id, run_id, iteration_id, role, kind, harness, attempt, status,"
                    " request_json, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    task_id, run_id, iteration_id, role, kind, adapter.name, attempt_no, "pending",
                    task.model_dump_json(), time.time())
                self.store.event("agent_task_created", run_id, iteration_id, task_id=task_id, role=role,
                                 kind=kind, harness=adapter.name)
            self._acquire_slot(task_id, time.time() + rc.timeout_s)

            def on_started(ext: dict[str, Any], _tid: str = task_id) -> None:
                with self.store.tx():
                    row = self.store.one("SELECT external_json FROM agent_tasks WHERE task_id=?", _tid)
                    merged = {**(loads(row["external_json"]) or {}), **ext}
                    self.store.update("agent_tasks", "task_id", _tid, external_json=dumps(merged))

            before = self._repo_state()
            try:
                res = adapter.run_task(task, on_started)
            except Exception as e:  # noqa: BLE001 - adapter bug or harness crash
                res = AgentResult(status=AgentStatus.FAILED, error=f"adapter error: {type(e).__name__}: {e}",
                                  retryable=getattr(e, "retryable", True))
            after = self._repo_state()
            if before is not None and after != before:
                # deterministic, harness-independent: no role may change the protected main checkout
                with self.store.tx():
                    self.store.event("repo_modified_by_agent", run_id, iteration_id, task_id=task_id,
                                     harness=adapter.name, before=before, after=after)
                res = AgentResult(status=AgentStatus.FAILED, external=res.external, usage=res.usage, retryable=False,
                                  error=f"agent modified the main repository checkout {self.cfg.repo_path} "
                                        f"(HEAD/status changed); refusing its result")
            if res.status != AgentStatus.SUCCEEDED and res.error_class is None:
                res.error_class = classify_error(res.error)
            out = self._finish(task_id, task, res, contract)
            if out.ok:
                return out
            if res.error_class == "quota":
                with self.store.tx():
                    self.store.update("agent_tasks", "task_id", task_id, status="quota_exhausted")
                    self.store.event("harness_quota_exhausted", run_id, iteration_id, task_id=task_id,
                                     harness=adapter.name, error=out.error)
                return GatewayResult(False, error=f"harness '{adapter.name}' quota/balance exhausted: {out.error}",
                                     task_id=task_id, blocked=True)
            last_error = out.error
            resume_session = (res.external or {}).get("session_id") or resume_session
            if not res.retryable:
                break
            if self._over_agent_budget(run_id):
                last_error = f"{last_error}; agent budget exhausted"
                break
        return GatewayResult(False, error=last_error)

    def _repo_state(self) -> tuple[str, str] | None:
        """(HEAD, porcelain status) of the main checkout; agents work in worktrees or read-only."""
        import subprocess

        repo = str(self.cfg.repo_path)
        try:
            head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                                  timeout=30).stdout.strip()
            st = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=repo,
                                capture_output=True, text=True, timeout=30).stdout
        except (OSError, subprocess.TimeoutExpired):
            return None
        return head, st

    def _over_agent_budget(self, run_id: str) -> bool:
        b = self.cfg.budget
        run = self.store.one("SELECT agent_calls, cost_usd FROM runs WHERE run_id=?", run_id)
        return bool((b.max_agent_calls is not None and run["agent_calls"] >= b.max_agent_calls)
                    or (b.max_cost_usd is not None and run["cost_usd"] >= b.max_cost_usd))

    def _finish(self, task_id: str, task: AgentTask, res: AgentResult, contract: type[BaseModel]) -> GatewayResult:
        output, error, status = None, res.error, res.status.value
        if res.status == AgentStatus.SUCCEEDED:
            raw = res.output
            if raw is None and Path(task.result_path).exists():
                try:
                    raw = json.loads(Path(task.result_path).read_text())
                except ValueError as e:
                    error = f"result file is not valid JSON: {e}"
            if raw is None and error is None:
                error = "agent finished without writing the result file"
            if raw is not None:
                try:
                    output = contract.model_validate(raw)
                except ValidationError as e:
                    error = f"result failed schema validation: {e.errors()[:3]}"
            if output is None:
                status = "failed"
        u = res.usage
        with self.store.tx():
            self.store.update("agent_tasks", "task_id", task_id, status=status,
                              result_json=None if output is None else output.model_dump_json(),
                              usage_json=u.model_dump_json(), error=error, finished_at=time.time(),
                              external_json=dumps({**(loads(self.store.one(
                                  "SELECT external_json FROM agent_tasks WHERE task_id=?", task_id)["external_json"])
                                  or {}), **res.external}))
            if u.cost_usd is not None:
                self.store.execute("UPDATE runs SET agent_calls=agent_calls+1, cost_usd=cost_usd+? WHERE run_id=?",
                                   u.cost_usd, task.run_id)
            else:
                self.store.execute("UPDATE runs SET agent_calls=agent_calls+1, "
                                   "cost_unavailable_calls=cost_unavailable_calls+1 WHERE run_id=?", task.run_id)
            if res.external.get("unmediated_tool_calls"):
                self.store.event("harness_policy_unenforced", task.run_id, task.iteration_id, task_id=task_id,
                                 harness=self.store.one("SELECT harness FROM agent_tasks WHERE task_id=?",
                                                        task_id)["harness"],
                                 count=len(res.external["unmediated_tool_calls"]))
            self.store.event("agent_task_finished", task.run_id, task.iteration_id, task_id=task_id,
                             status=status, error=error, cost_usd=u.cost_usd,
                             tokens_in=u.input_tokens, tokens_out=u.output_tokens)
        return GatewayResult(output is not None, output, error, task_id)
