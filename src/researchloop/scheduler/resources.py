"""Runtime resource discovery (nothing about the hardware is hard-coded)."""

from __future__ import annotations

import os

import psutil
from pydantic import BaseModel

from researchloop.scheduler import nvml


class GpuInfo(BaseModel):
    index: int  # informational only; scheduling uses uuid
    uuid: str
    name: str
    memory_total_mb: float
    memory_used_mb: float
    memory_free_mb: float
    pci_bus_id: str = ""


class SystemInfo(BaseModel):
    cpu_count: int
    ram_total_mb: float
    ram_available_mb: float
    load_avg_1m: float
    nvml_available: bool
    nvml_error: str | None = None
    driver_version: str | None = None
    gpus: list[GpuInfo]


def discover_gpus() -> list[GpuInfo]:
    return [GpuInfo(**d) for d in nvml.devices()]


def system_info() -> SystemInfo:
    vm = psutil.virtual_memory()
    gpus = discover_gpus()
    return SystemInfo(
        cpu_count=os.cpu_count() or 1,
        ram_total_mb=vm.total / 2**20,
        ram_available_mb=vm.available / 2**20,
        load_avg_1m=os.getloadavg()[0],
        nvml_available=nvml.init(),
        nvml_error=nvml.error(),
        driver_version=nvml.driver_version(),
        gpus=gpus,
    )
