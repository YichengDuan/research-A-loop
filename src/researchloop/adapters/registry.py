"""Build adapter instances from the `harnesses:` config section."""

from __future__ import annotations

from researchloop.adapters.base import HarnessAdapter
from researchloop.config import Config


def build_adapter(name: str, type_: str, options: dict) -> HarnessAdapter:
    if type_ == "mock":
        from researchloop.adapters.mock import MockAdapter

        return MockAdapter(name, options)
    if type_ == "acp":
        from researchloop.adapters.acp import AcpAdapter

        return AcpAdapter(name, options)
    if type_ == "orca":
        from researchloop.adapters.orca import OrcaAdapter

        return OrcaAdapter(name, options)
    raise ValueError(f"unknown harness type {type_!r}")


def build_adapters(cfg: Config) -> dict[str, HarnessAdapter]:
    return {n: build_adapter(n, h.type, h.options) for n, h in cfg.harnesses.items()}
