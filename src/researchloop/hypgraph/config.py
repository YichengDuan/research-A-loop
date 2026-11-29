"""Configuration of the Phase 4 hypothesis graph (`hypothesis_graph:` section of researchloop.yaml).

Disabled by default: the loop then behaves exactly as Phase 2/3 (no graph rows are written, no
context is added, nothing is gated). Every mechanism can be switched off with `ablate:`.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from researchloop.hypgraph.search import SearchConfig


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DiscriminationConfig(_Strict):
    eps: float = Field(0.05, gt=0)
    p_other: float = Field(0.1, ge=0, lt=1, description="Prior of the catch-all 'none of the proposed causes'")
    other_sd: float = Field(20.0, gt=0, description="Predictive sd (pct) of the catch-all")
    support_at: float = Field(0.9, gt=0.5, lt=1)
    refute_at: float = Field(0.05, gt=0, lt=0.5)
    utility_weight: float = Field(0.0, ge=0, description="Weight of the Phase 2 E[dU] term")
    max_actions: int = Field(6, ge=1)


class InteractionConfig(_Strict):
    blocks: int = Field(3, ge=2, description="2x2 factorial blocks (all four cells each)")
    alpha: float = Field(0.05, gt=0, lt=1)
    equivalence: float = Field(0.02, gt=0, description="|delta| (log units) treated as additive")


Ablation = Literal["mechanism", "info_gain", "interaction", "hardware_prior", "conditions", "dedup"]


class HypothesisGraphConfig(_Strict):
    enabled: bool = False
    ablate: list[Ablation] = Field(default_factory=list)
    mechanisms: list[str] = Field(default_factory=list,
                                  description="Mechanism vocabulary offered to the coordinator "
                                              "(e.g. pcie, launch, memory, compute)")
    skip_duplicates: bool = Field(False, description="Reject (before IMPLEMENT) a hypothesis whose intervention "
                                                     "was already measured in the same scope; the earlier "
                                                     "evidence is cited instead of re-measuring")
    context_limit: int = Field(12, ge=1, description="Max claims/interventions listed in the coordinator context")
    hardware_model_path: str | None = Field(
        None, description="Phase 3 HardwareModel JSON for mechanism priors and per-hypothesis predictions "
                          "(default: evidence.hardware_model.model_path; workload template from "
                          "evidence.hardware_model). Predictions never promote a claim")
    discrimination: DiscriminationConfig = Field(default_factory=DiscriminationConfig)
    interaction: InteractionConfig = Field(default_factory=InteractionConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)

    def on(self, mechanism: str) -> bool:
        return self.enabled and mechanism not in self.ablate

    def search_config(self) -> SearchConfig:
        return self.search.model_copy(update={
            "use_mechanism": self.search.use_mechanism and self.on("mechanism"),
            "use_info_gain": self.search.use_info_gain and self.on("info_gain"),
            "use_interaction": self.search.use_interaction and self.on("interaction"),
            "use_conditions": self.search.use_conditions and self.on("conditions"),
            "dedup": self.search.dedup and self.on("dedup")})
