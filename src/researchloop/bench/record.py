"""One uniform record per campaign, whatever produced it (a simulator or a real run scored against an oracle)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from researchloop.bench import BENCH_VERSION


@dataclass
class CampaignRecord:
    task_id: str            # benchmark task (contract id)
    instance_id: str        # the task instance (a world, shape, device...): the pairing/cluster unit
    split: str              # dev | promotion | final
    category: str           # kernel | compression | system | architecture | diagnosis | transfer | meta
    family: str             # sub-family inside the task (simulator family, workload family)
    policy: str             # the research policy / arm
    seed: int | str         # campaign seed (pre-registered)
    budget: float           # the resource the utility curve is indexed by, at this campaign's budget
    budget_unit: str        # gpu_s | measurements | ...
    utility: float          # true utility at the end of the campaign (ground truth or oracle, never self-reported)
    curve: list[tuple[float, float]] = field(default_factory=list)  # (resource spent, true utility) after each change
    target: float | None = None   # time-to-target threshold on the utility scale
    reliability: dict[str, float] = field(default_factory=dict)  # regressions, bugs, false accepts, violations...
    quality: dict[str, Any] = field(default_factory=dict)
    ledger: dict[str, Any] = field(default_factory=dict)  # Ledger.to_dict()
    extra: dict[str, Any] = field(default_factory=dict)
    source: str = ""        # simulator / oracle and version
    contract_hash: str = ""
    bench_version: str = BENCH_VERSION

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["curve"] = [list(p) for p in self.curve]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CampaignRecord":
        d = dict(d)
        d["curve"] = [tuple(p) for p in d.get("curve", [])]
        return cls(**d)
