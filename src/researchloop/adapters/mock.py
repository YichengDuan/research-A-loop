"""Deterministic mock harness used by all automated tests and the no-LLM demo.

Behaviour per task kind can be overridden with callables (tests) or configured through
``options`` (YAML demo):

    options:
      candidates: [{block: 32}, {block: 64}, {block: 128}]   # one per hypothesis
      edit_file: rl_candidate.json                           # file the engineer writes
      fail_implement: [2]                                    # iteration indices that fail
      crash_on: []                                           # kinds that raise (simulated harness crash)
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from researchloop.adapters.base import (
    AgentResult,
    AgentStatus,
    AgentTask,
    Capabilities,
    HarnessAdapter,
    OnStarted,
    Usage,
)

Behavior = Callable[[AgentTask], dict[str, Any]]


class MockAdapter(HarnessAdapter):
    def __init__(self, name: str = "mock", options: dict[str, Any] | None = None,
                 behaviors: dict[str, Behavior] | None = None):
        super().__init__(name, options)
        self.behaviors = behaviors or {}
        self.calls: list[AgentTask] = []

    def capabilities(self) -> Capabilities:
        return Capabilities(supports_structured_output=True, supports_resume=False,
                            supports_cancel=True, supports_worker_dispatch=False,
                            supports_usage_reporting=True)

    def discover(self) -> dict[str, Any]:
        return {"available": True, "version": "mock", "verified": True, "notes": "in-process"}

    def run_task(self, task: AgentTask, on_started: OnStarted) -> AgentResult:
        self.calls.append(task)
        on_started({"mock": True})
        if task.kind in self.options.get("crash_on", []):
            return AgentResult(status=AgentStatus.INTERRUPTED, error="simulated harness crash")
        fn = self.behaviors.get(task.kind) or getattr(self, f"_default_{task.kind}")
        try:
            out = fn(task)
        except Exception as e:  # behaviour raised -> failed task
            return AgentResult(status=AgentStatus.FAILED, error=f"{type(e).__name__}: {e}")
        Path(task.result_path).parent.mkdir(parents=True, exist_ok=True)
        Path(task.result_path).write_text(json.dumps(out))
        return AgentResult(status=AgentStatus.SUCCEEDED, output=out,
                           usage=Usage(input_tokens=0, output_tokens=0, cost_usd=0.0))

    # ------------------------------------------------------------ default behaviours
    def _candidates(self) -> list[dict[str, Any]]:
        return self.options.get("candidates") or [{"variant": i} for i in range(1, 100)]

    def _default_hypothesize(self, task: AgentTask) -> dict[str, Any]:
        idx = int(task.context.get("iteration_index", 1))
        cands = self._candidates()
        params = cands[(idx - 1) % len(cands)]
        slug = "-".join(f"{k}{v}" for k, v in params.items())
        return {
            "hypothesis_id": f"h{idx}-{slug}"[:60],
            "problem": "objective metric is higher than desired",
            "proposed_change": f"set {params}",
            "expected_improvement": "lower objective",
            "expected_risks": "numerical error",
            "experiment_plan": "run the configured benchmark",
            "acceptance_criteria": "all constraints pass and objective improves",
            "tunable_params": params,
            **({"mechanism": self.options["mechanisms"][(idx - 1) % len(self.options["mechanisms"])]}
               if self.options.get("mechanisms") else {}),
        }

    def _default_implement(self, task: AgentTask) -> dict[str, Any]:
        idx = int(task.context.get("iteration_index", 1))
        if idx in self.options.get("fail_implement", []):
            return {"status": "failed", "summary": "could not implement", "failure_reason": "mock failure"}
        params = (task.context.get("hypothesis") or {}).get("tunable_params", {})
        wt = Path(task.cwd)
        edit = wt / self.options.get("edit_file", "rl_candidate.json")
        prev = json.loads(edit.read_text()) if edit.exists() else {}
        prev.update(params)
        prev["_iteration"] = idx
        edit.write_text(json.dumps(prev, indent=2, sort_keys=True) + "\n")
        for extra in self.options.get("touch_files", []):  # used to test protected-path checks
            (wt / extra).parent.mkdir(parents=True, exist_ok=True)
            (wt / extra).write_text(f"tampered by iteration {idx}\n")
        _git(wt, "add", "-A")
        _git(wt, "-c", "user.name=rl-mock", "-c", "user.email=mock@localhost",
             "commit", "-q", "-m", f"mock: iteration {idx} {params}")
        sha = _git(wt, "rev-parse", "HEAD").strip()
        return {"status": "implemented", "commit": sha, "summary": f"applied {params}",
                "tests_added": [], "how_to_run": "configured benchmark", "tunable_params": params}

    def _default_decide(self, task: AgentTask) -> dict[str, Any]:
        ev = task.context.get("evaluation") or {}
        suggestion = ev.get("suggestion", "REJECT")
        return {"decision": suggestion, "rationale": f"follow evaluator suggestion: {ev.get('summary', '')}"}

    def _default_review(self, task: AgentTask) -> dict[str, Any]:
        return {"verdict": self.options.get("review_verdict", "approve"), "findings": [], "summary": "mock review"}


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout
