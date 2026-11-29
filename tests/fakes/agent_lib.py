"""Shared logic for fake harnesses: parse the runtime's prompt, produce contract outputs."""

from __future__ import annotations

import json
import re
import subprocess


def parse_prompt(prompt: str) -> tuple[str, dict, str]:
    kind = re.search(r"# Current task: `(\w+)`", prompt).group(1)
    ctx = json.loads(re.search(r"## Context \(JSON, authoritative\)\n```json\n(.*?)\n```\n", prompt, re.S).group(1))
    result_path = re.search(r"to this file \(create parent directories if needed\):\n\n`([^`]+)`", prompt).group(1)
    return kind, ctx, result_path


CANDIDATES = [{"block": 32}, {"block": 64}, {"block": 128}]


def make_output(kind: str, ctx: dict, cwd: str) -> dict:
    idx = int(ctx.get("iteration_index", 1))
    if kind == "hypothesize":
        p = CANDIDATES[(idx - 1) % len(CANDIDATES)]
        return {"hypothesis_id": f"fake-h{idx}", "problem": "slow", "proposed_change": f"use {p}",
                "expected_improvement": "faster", "expected_risks": "none", "experiment_plan": "bench",
                "acceptance_criteria": "constraints pass", "tunable_params": p}
    if kind == "implement":
        params = (ctx.get("hypothesis") or {}).get("tunable_params", {})
        path = f"{cwd}/rl_candidate.json"
        with open(path, "w") as f:
            json.dump({**params, "_iteration": idx}, f)
        g = ["git", "-c", "user.name=fake", "-c", "user.email=f@l"]
        subprocess.run([*g, "add", "-A"], cwd=cwd, check=True)
        subprocess.run([*g, "commit", "-q", "-m", f"fake agent: {params}"], cwd=cwd, check=True)
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True).stdout.strip()
        return {"status": "implemented", "commit": sha, "summary": f"set {params}", "tunable_params": params}
    if kind == "decide":
        return {"decision": (ctx.get("evaluation") or {}).get("suggestion", "REJECT"), "rationale": "fake"}
    if kind == "review":
        return {"verdict": "approve", "findings": [], "summary": "fake"}
    raise ValueError(kind)
