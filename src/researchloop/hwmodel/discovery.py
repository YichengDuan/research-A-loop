"""M3.0 hardware discovery: topology, links, versions and profiler permissions, probed at runtime.

Nothing about the machine is hard-coded. Each value is tagged as static capability, measured rate,
instantaneous state or unobserved, so a model never mistakes a datasheet value or a momentary
reading for a sustained measurement. Every NVML call is optional; a missing value is recorded as
missing.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import psutil

from researchloop.hwmodel.schema import DeviceSnapshot, Fact, HardwareSnapshot, Observed
from researchloop.scheduler import nvml

S, I, U = Observed.STATIC, Observed.INSTANT, Observed.UNOBSERVED


def _call(fn: Any, *a: Any) -> Any:
    try:
        return fn(*a)
    except Exception:
        return None


def _cmd(argv: list[str], timeout: float = 20) -> str | None:
    if shutil.which(argv[0]) is None and not os.path.isabs(argv[0]):
        return None
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or r.stderr).strip() or None
    except Exception:
        return None


def profiling_permissions() -> dict[str, Fact]:
    """Whether GPU performance counters need admin rights. Never changed by ResearchLoop."""
    out: dict[str, Fact] = {}
    params = Path("/proc/driver/nvidia/params")
    val = None
    if params.exists():
        m = re.search(r"RmProfilingAdminOnly:\s*(\d+)", params.read_text(errors="replace"))
        val = None if m is None else m.group(1) == "1"
    out["counters_admin_only"] = Fact(value=val, kind=S, source="/proc/driver/nvidia/params",
                                      note="true: Nsight Compute counters need root (ERR_NVGPUCTRPERM); "
                                           "the diagnosis degrades to a model-based roofline")
    out["is_root"] = Fact(value=os.geteuid() == 0, kind=S, source="os")
    pp = Path("/proc/sys/kernel/perf_event_paranoid")
    out["perf_event_paranoid"] = Fact(value=int(pp.read_text()) if pp.exists() else None, kind=S, source="os")
    return out


def tools(python: str | None = None) -> dict[str, Fact]:
    t: dict[str, Fact] = {"driver": Fact(value=nvml.driver_version(), kind=S, source="nvml")}
    if nvml.init():
        cv = _call(nvml.pynvml.nvmlSystemGetCudaDriverVersion)
        t["cuda_driver"] = Fact(value=None if cv is None else f"{cv // 1000}.{(cv % 1000) // 10}", kind=S,
                                source="nvml")
    for name, argv in (("nsys", ["nsys", "--version"]), ("ncu", ["ncu", "--version"]),
                       ("nvcc", ["nvcc", "--version"])):
        out = _cmd(argv)
        t[name] = Fact(value=out.splitlines()[-1] if out else None, kind=S, source=name)
    if python:
        out = _cmd([python, "-c", "import torch,json;print(json.dumps([torch.__version__, torch.version.cuda,"
                                  " torch.backends.cudnn.version()]))"], timeout=60)
        try:
            import json

            tv, cu, cudnn = json.loads((out or "").splitlines()[-1])
            t["torch"] = Fact(value=tv, kind=S, source=python)
            t["torch_cuda"] = Fact(value=cu, kind=S, source=python)
            t["cudnn"] = Fact(value=cudnn, kind=S, source=python)
        except Exception:
            t["torch"] = Fact(value=None, kind=S, source=python, note=(out or "")[-200:])
    t.update(profiling_permissions())
    return t


def _device(i: int) -> DeviceSnapshot:
    p = nvml.pynvml
    h = p.nvmlDeviceGetHandleByIndex(i)
    uuid = nvml._s(p.nvmlDeviceGetUUID(h))
    name = nvml._s(p.nvmlDeviceGetName(h))
    f: dict[str, Fact] = {}
    mem = _call(p.nvmlDeviceGetMemoryInfo, h)
    if mem is not None:
        f["memory_total_mb"] = Fact(value=mem.total / 2 ** 20, kind=S, source="nvml")
        f["memory_used_mb"] = Fact(value=mem.used / 2 ** 20, kind=I, source="nvml")
    cc = _call(p.nvmlDeviceGetCudaComputeCapability, h)
    f["compute_capability"] = Fact(value=None if cc is None else f"{cc[0]}.{cc[1]}", kind=S, source="nvml")
    f["cuda_cores"] = Fact(value=_call(p.nvmlDeviceGetNumGpuCores, h), kind=S, source="nvml")
    f["memory_bus_width_bits"] = Fact(value=_call(p.nvmlDeviceGetMemoryBusWidth, h), kind=S, source="nvml")
    f["pci_bus_id"] = Fact(value=nvml._s(p.nvmlDeviceGetPciInfo(h).busId), kind=S, source="nvml")
    f["pcie_gen_max"] = Fact(value=_call(p.nvmlDeviceGetMaxPcieLinkGeneration, h), kind=S, source="nvml")
    f["pcie_width_max"] = Fact(value=_call(p.nvmlDeviceGetMaxPcieLinkWidth, h), kind=S, source="nvml")
    f["pcie_gen_current"] = Fact(value=_call(p.nvmlDeviceGetCurrPcieLinkGeneration, h), kind=I, source="nvml",
                                 note="links train down at idle; the probe measures sustained bandwidth")
    f["pcie_width_current"] = Fact(value=_call(p.nvmlDeviceGetCurrPcieLinkWidth, h), kind=I, source="nvml")
    f["sm_clock_max_mhz"] = Fact(value=_call(p.nvmlDeviceGetMaxClockInfo, h, p.NVML_CLOCK_SM), kind=S, source="nvml")
    f["mem_clock_max_mhz"] = Fact(value=_call(p.nvmlDeviceGetMaxClockInfo, h, p.NVML_CLOCK_MEM), kind=S,
                                  source="nvml")
    pl = _call(p.nvmlDeviceGetPowerManagementLimit, h)
    f["power_limit_w"] = Fact(value=None if pl is None else pl / 1000, kind=S, source="nvml")
    for k, v in nvml.telemetry(uuid).items():
        f[k] = Fact(value=v, kind=I, source="nvml")
    f["display_active"] = Fact(value=_call(p.nvmlDeviceGetDisplayActive, h), kind=I, source="nvml")
    f["numa_node"] = Fact(value=_numa_of(f["pci_bus_id"].value), kind=S, source="sysfs")
    f["foreign_compute_processes"] = Fact(value=len(_call(p.nvmlDeviceGetComputeRunningProcesses, h) or []),
                                          kind=I, source="nvml")
    f["contention"] = Fact(
        value=None, kind=U, source="probe sentinel",
        note="another process can take most of the SMs with little VRAM (observed: a 426 MiB render job at "
             "94% utilization halved fp32 GEMM throughput; the VRAM-based busy check does not see it). "
             "Collection waits for an idle device and every probe record carries a sentinel kernel time.")
    return DeviceSnapshot(uuid=uuid, index=i, name=name, facts=f)


def _numa_of(bus_id: str | None) -> int | None:
    if not bus_id:
        return None
    bid = bus_id.lower()
    if bid.count(":") == 2 and len(bid.split(":")[0]) == 8:  # 00000000:17:00.0 -> 0000:17:00.0
        bid = bid[4:]
    p = Path(f"/sys/bus/pci/devices/{bid}/numa_node")
    try:
        return int(p.read_text().strip())
    except Exception:
        return None


def _links(n: int) -> list[dict[str, Any]]:
    p = nvml.pynvml
    out = []
    caps = {"read": getattr(p, "NVML_P2P_CAPS_INDEX_READ", 0), "write": getattr(p, "NVML_P2P_CAPS_INDEX_WRITE", 1),
            "nvlink": getattr(p, "NVML_P2P_CAPS_INDEX_NVLINK", 2)}
    status_names = {0: "ok", 1: "chipset_not_supported", 2: "gpu_not_supported", 3: "iohub_topology_not_supported",
                    4: "disabled_by_regkey", 5: "not_supported", 6: "unknown"}
    topo_names = {0: "internal", 10: "single_switch", 20: "multiple_switches", 30: "host_bridge",
                  40: "numa_node", 50: "system"}
    for a in range(n):
        for b in range(a + 1, n):
            ha, hb = p.nvmlDeviceGetHandleByIndex(a), p.nvmlDeviceGetHandleByIndex(b)
            row: dict[str, Any] = {"a": a, "b": b}
            for k, c in caps.items():
                st = _call(p.nvmlDeviceGetP2PStatus, ha, hb, c)
                row[f"p2p_{k}"] = None if st is None else status_names.get(st, st)
            t = _call(p.nvmlDeviceGetTopologyCommonAncestor, ha, hb)
            row["common_ancestor"] = None if t is None else topo_names.get(t, t)
            out.append(row)
    return out


def snapshot(python: str | None = None) -> HardwareSnapshot:
    vm = psutil.virtual_memory()
    host = {
        "cpu_model": Fact(value=_cpu_model(), kind=S, source="/proc/cpuinfo"),
        "cpu_physical_cores": Fact(value=psutil.cpu_count(logical=False), kind=S, source="psutil"),
        "cpu_logical_cores": Fact(value=psutil.cpu_count(), kind=S, source="psutil"),
        "ram_total_mb": Fact(value=vm.total / 2 ** 20, kind=S, source="psutil"),
        "ram_available_mb": Fact(value=vm.available / 2 ** 20, kind=I, source="psutil"),
        "load_avg_1m": Fact(value=os.getloadavg()[0], kind=I, source="os"),
        "kernel": Fact(value=platform.release(), kind=S, source="os"),
        "numa_nodes": Fact(value=len(list(Path("/sys/devices/system/node").glob("node[0-9]*"))) or None, kind=S,
                           source="sysfs"),
        "system_memory_bandwidth": Fact(value=None, kind=Observed.MEASURED, source="probe h2h",
                                        note="measured by the probe (h2h class), not derived from DIMM specs"),
    }
    devs: list[DeviceSnapshot] = []
    links: list[dict[str, Any]] = []
    if nvml.init():
        n = nvml.pynvml.nvmlDeviceGetCount()
        devs = [_device(i) for i in range(n)]
        links = _links(n)
    return HardwareSnapshot(host=host, devices=devs, links=links, tools=tools(python))


def _cpu_model() -> str | None:
    try:
        for ln in Path("/proc/cpuinfo").read_text().splitlines():
            if ln.startswith("model name"):
                return ln.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or None
