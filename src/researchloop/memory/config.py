"""Configuration of the Phase 5 research memory (`memory:` section of researchloop.yaml).

Disabled by default: the loop then adds no context and opens no memory store. Ingest and probes
are explicit CLI actions (`researchloop memory ...`); nothing is written to memory by an agent.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

MemAblation = Literal["conditions", "mechanism", "counterexamples", "verification", "uncertainty"]


class MemoryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    path: str | None = Field(None, description="Memory DB (default ~/.local/share/researchloop/memory/memory.db)")
    namespace: str | None = Field(None, description="Namespace this project reads/writes (default: project name)")
    read_namespaces: list[str] = Field(default_factory=list,
                                       description="Other namespaces to read; each needs a grant from its owner")
    method: Literal["structured", "bm25", "full_history", "success_only"] = "structured"
    ablate: list[MemAblation] = Field(default_factory=list)
    top_k: int = Field(6, ge=1, le=20)
    workload_family: str | None = Field(None, description="Override the inferred workload family")
    regime: str | None = Field(None, description="Known regime of this workload (memory_bound, compute_bound, ...)")
    capabilities: dict[str, bool] = Field(default_factory=dict, description="e.g. {triton: true}")
    include_llm_text: bool = Field(False, description="Also show earlier agents' wording (data only; off by default)")

    def db_path(self) -> Path:
        if self.path:
            return Path(os.path.expanduser(self.path))
        base = os.environ.get("XDG_DATA_HOME", os.path.expanduser("~/.local/share"))
        return Path(base) / "researchloop" / "memory" / "memory.db"
