"""Thin, failure-tolerant NVML wrapper (nvidia-ml-py). All identifiers are GPU UUIDs."""

from __future__ import annotations

import threading
from typing import Any

_lock = threading.Lock()
_initialized = False
_error: str | None = None

try:
    import pynvml  # provided by nvidia-ml-py
except Exception as e:  # pragma: no cover
    pynvml = None  # type: ignore[assignment]
    _error = f"nvidia-ml-py not importable: {e}"


def init() -> bool:
    global _initialized, _error
    with _lock:
        if _initialized:
            return True
        if pynvml is None:
            return False
        try:
            pynvml.nvmlInit()
            _initialized = True
            _error = None
        except Exception as e:
            _error = f"nvmlInit failed: {e}"
        return _initialized


def error() -> str | None:
    return _error


def _s(x: Any) -> str:
    return x.decode() if isinstance(x, bytes) else str(x)


def driver_version() -> str | None:
    if not init():
        return None
    try:
        return _s(pynvml.nvmlSystemGetDriverVersion())
    except Exception:
        return None


def devices() -> list[dict[str, Any]]:
    if not init():
        return []
    out = []
    for i in range(pynvml.nvmlDeviceGetCount()):
        h = pynvml.nvmlDeviceGetHandleByIndex(i)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        out.append({
            "index": i,
            "uuid": _s(pynvml.nvmlDeviceGetUUID(h)),
            "name": _s(pynvml.nvmlDeviceGetName(h)),
            "memory_total_mb": mem.total / 2**20,
            "memory_used_mb": mem.used / 2**20,
            "memory_free_mb": mem.free / 2**20,
            "pci_bus_id": _s(pynvml.nvmlDeviceGetPciInfo(h).busId),
        })
    return out


def _handle(uuid: str) -> Any:
    return pynvml.nvmlDeviceGetHandleByUUID(uuid.encode() if isinstance(uuid, str) else uuid)


def process_memory_mb(uuid: str) -> dict[int, float | None]:
    """pid -> used MiB (None when the driver does not expose per-process usage)."""
    if not init():
        return {}
    out: dict[int, float | None] = {}
    try:
        h = _handle(uuid)
    except Exception:
        return {}
    for fn in ("nvmlDeviceGetComputeRunningProcesses", "nvmlDeviceGetGraphicsRunningProcesses"):
        try:
            for p in getattr(pynvml, fn)(h):
                used = getattr(p, "usedGpuMemory", None)
                mb = None if used is None else used / 2**20
                out[p.pid] = max(out.get(p.pid) or 0, mb or 0) if mb is not None else out.get(p.pid)
        except Exception:
            continue
    return out


def memory_used_mb(uuid: str) -> float | None:
    if not init():
        return None
    try:
        return pynvml.nvmlDeviceGetMemoryInfo(_handle(uuid)).used / 2**20
    except Exception:
        return None


def telemetry(uuid: str) -> dict[str, float | None]:
    if not init():
        return {}
    try:
        h = _handle(uuid)
    except Exception:
        return {}

    def safe(f: Any, *a: Any) -> Any:
        try:
            return f(h, *a)
        except Exception:
            return None

    power = safe(pynvml.nvmlDeviceGetPowerUsage)
    util = safe(pynvml.nvmlDeviceGetUtilizationRates)
    return {
        "power_w": None if power is None else power / 1000.0,
        "temperature_c": safe(pynvml.nvmlDeviceGetTemperature, pynvml.NVML_TEMPERATURE_GPU),
        "sm_clock_mhz": safe(pynvml.nvmlDeviceGetClockInfo, pynvml.NVML_CLOCK_SM),
        "mem_clock_mhz": safe(pynvml.nvmlDeviceGetClockInfo, pynvml.NVML_CLOCK_MEM),
        "gpu_util_pct": None if util is None else util.gpu,
    }
