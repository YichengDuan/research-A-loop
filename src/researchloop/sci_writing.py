"""Text-only integration with the standalone SCI-Skills manuscript expert, contract 1.0."""
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

NAME = "sci-skills-manuscript-writing"
RESOURCES = (
    "references/_core/expert-contract.md", "references/_core/evidence-labels.md",
    "references/_core/zero-api-policy.md", "references/_core/stage-authority-boundary.md",
    "references/_core/local-adapters.md", "references/playbook.md",
    "references/_core/manual-operation-companion.md", "schemas/expert-task.yaml",
    "schemas/expert-result.yaml", "schemas/specialist-output.yaml",
)


class ExpertResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    contract_version: Literal["1.0"]
    expert_skill: Literal["sci-skills-manuscript-writing"]
    project_id: None
    paper_family: None
    stage_id: None
    task_id: None
    task_status: Literal["PROVISIONAL"]
    inputs_reviewed: list
    outputs: list
    evidence_status: list
    assumptions: list
    author_input_needed: list
    manual_actions: list
    quality_checks: list
    conflicts: list
    conflict_resolution_status: Literal["NOT_REQUIRED", "UNRESOLVED"]
    merge_permission: Literal["orchestrator_only"]
    recommended_next_action: str = Field(min_length=1)
    stage_acceptance_recommendation: Literal["REPAIR", "BLOCKED", "NOT_ASSESSED"]


def guide_text(path: Path | None) -> tuple[str, bool]:
    if path is None:
        return "", False
    text = path.read_text()
    if not text.strip():
        raise ValueError("empty writing guide")
    parts = text.split("---", 2)
    meta = yaml.safe_load(parts[1]) if len(parts) == 3 and not parts[0].strip() else {}
    if not isinstance(meta, dict) or meta.get("name") != NAME:
        return text, False
    root = path.parent.resolve()
    for name in RESOURCES:
        resource = (root / name).resolve()
        if not resource.is_relative_to(root):
            raise ValueError(f"skill resource outside its directory: {name}")
        text += f"\n\n## {name}\n" + resource.read_text()
    text += """
This is a bounded independent drafting request. There are no orchestrator identifiers.
Use null for project_id, paper_family, stage_id and task_id. Return PROVISIONAL.
Within the JSON reply provide the exact expert_result contract, using arrays as specified.
Provide an English audit Markdown string with scope and inputs, a claim ledger with evidence
IDs and labels, specialist findings, section checks, terminology, risks, missing author inputs
and proposed figure placements. Do not render figures. The host writes manuscript.md,
evidence.json, audit.md and expert-result.yaml. The host appends the one recommended next
action from the contract to audit.md. Do not duplicate it. No stage is being advanced.
"""
    return text, True
