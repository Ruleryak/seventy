"""The machine: GPUs and their NVLink links (NVML), CPU, RAM and disk. No PyTorch.

GPU ids are in PCI bus order, the order CUDA uses with CUDA_DEVICE_ORDER=PCI_BUS_ID (the engine sets it), so an
id in the panel is the id the engine gets in CUDA_VISIBLE_DEVICES.
"""

from __future__ import annotations

import ipaddress
import os
import shutil
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .. import memory

_lock = threading.Lock()
_ready = False


def _nvml():
    global _ready
    import pynvml

    with _lock:
        if not _ready:
            pynvml.nvmlInit()
            _ready = True
    return pynvml


def _text(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


@dataclass
class Gpu:
    id: int
    name: str
    uuid: str
    bus_id: str
    memory_total: int
    compute_capability: tuple[int, int]
    links: dict[int, int] | None = field(default_factory=dict)
    """NVLink link counts to each other GPU id; None when NVML could not tell (nvlinks)."""
    memory_held: int = 0
    """Memory that an engine of the panel cannot get (held_memory): other programs' and the driver's."""
    memory_held_problem: str = ""
    """Why held_memory could not read memory_held (then 0), or "" when it could; the plan warns with it."""
    memory_reserved: int = 0
    """Memory that the driver reserves for itself (NVML's reserved memory, nvmlMemory_v2): CUDA reports memory_total
    less this as the GPU's memory (274 MiB on a V100-SXM2-32GB and 240 MiB on a V100-PCIE-16GB with driver 580)."""
    memory_physical: int = 0
    """The GPU's own memory size when the panel's memory cap (seventy panel --gpu-memory) sets memory_total to less,
    else 0."""


@dataclass
class Inventory:
    driver: str
    gpus: list[Gpu]
    cpu: str
    cpu_threads: int
    ram_total: int | None
    ram_available: int
    disk_free: int
    disk_path: str
    error: str | None = None
    cpu_experts: bool = False
    """Whether the CPU has the features of the CPU expert kernels (memory.CPU_EXPERT_FLAGS)."""
    ram_notes: list[str] = field(default_factory=list)
    """Why the free host memory (ram_available) is not fully known (memory.available_host_memory notes)."""

    def to_dict(self) -> dict:
        d = asdict(self)
        for g in d["gpus"]:
            g["links"] = None if g["links"] is None else {str(k): v for k, v in g["links"].items()}
        return d


def _meminfo() -> dict[str, int]:
    """The fields of /proc/meminfo in bytes (empty when the file cannot be read)."""
    out = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            parts = rest.split()
            if parts:
                out[key] = int(parts[0]) * 1024
    except OSError:
        pass
    return out


def ram_used() -> int:
    """The host memory in use (MemTotal less MemAvailable of /proc/meminfo) in bytes; raises an error (OSError,
    KeyError) when the file or a field cannot be read, so that no reading of 0 stands for an unknown value."""
    mem: dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, rest = line.partition(":")
        parts = rest.split()
        if parts:
            mem[key] = int(parts[0]) * 1024
    return mem["MemTotal"] - mem["MemAvailable"]


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def _session(pid: int) -> int | None:
    """The process session of pid, or None when the process is gone or not visible."""
    try:
        return os.getsid(pid)
    except OSError:
        return None


def held_memory(nv, h, engine_session: int | None = None) -> tuple[int, str]:
    """The memory of a GPU (NVML handle h) that an engine of the panel cannot get: NVML's used memory (version 2,
    without the driver's reserved memory, Gpu.memory_reserved) less that of the processes of the panel's engine
    (engine_session: its process session, which a new start replaces). That is other programs' memory and the memory
    that no process accounts for (0 to 4 MiB on an idle V100; a program in another process namespace, which NVML does
    not list, shows here too), which the engine then does not get either. Returns (bytes, ""), or (0, the reason)
    when NVML cannot tell (an NVML error, or the engine's process listed without its memory): Gpu.memory_held_problem."""
    try:
        used = int(nv.nvmlDeviceGetMemoryInfo(h, version=nv.nvmlMemory_v2).used)
        own = 0
        if engine_session:
            for proc in nv.nvmlDeviceGetComputeRunningProcesses(h):
                if _session(proc.pid) == engine_session:
                    if proc.usedGpuMemory is None:
                        return 0, f"NVML does not give the GPU memory of the engine process {proc.pid}"
                    own += int(proc.usedGpuMemory)
        return max(0, used - own), ""
    except Exception as e:
        return 0, f"NVML cannot read the GPU memory in use ({type(e).__name__}: {e})"


def nvlinks(nv, h, bus_to_id: dict[str, int]) -> dict[int, int] | None:
    """The NVLink link counts of the GPU with NVML handle h to each other GPU (bus_to_id: the ids by PCI bus id).
    NVML's "not supported" or "invalid argument" for a link means that the link does not exist; any other NVML error
    makes the links unknown (None), so that no plan reads a failed query as a GPU without NVLink."""
    links: dict[int, int] = {}
    for link in range(18):
        try:
            if nv.nvmlDeviceGetNvLinkState(h, link) != 1:
                continue
            remote = _text(nv.nvmlDeviceGetNvLinkRemotePciInfo(h, link).busId).lower()
        except nv.NVMLError as e:
            if getattr(e, "value", None) in (nv.NVML_ERROR_NOT_SUPPORTED, nv.NVML_ERROR_INVALID_ARGUMENT):
                continue
            return None
        j = bus_to_id.get(remote)
        if j is not None:
            links[j] = links.get(j, 0) + 1
    return links


def gpus(engine_session: int | None = None) -> list[Gpu]:
    """The GPUs in PCI bus order, with NVLink link counts to each other GPU and the memory that an engine of the
    panel cannot get (held_memory; engine_session: the process session of the panel's engine)."""
    nv = _nvml()
    found = []
    for i in range(nv.nvmlDeviceGetCount()):
        h = nv.nvmlDeviceGetHandleByIndex(i)
        found.append((_text(nv.nvmlDeviceGetPciInfo(h).busId), h))
    found.sort(key=lambda x: x[0].lower())
    bus_to_id = {bus.lower(): i for i, (bus, _) in enumerate(found)}
    out = []
    for i, (bus, h) in enumerate(found):
        links = nvlinks(nv, h, bus_to_id)
        held, problem = held_memory(nv, h, engine_session)
        out.append(Gpu(i, _text(nv.nvmlDeviceGetName(h)), _text(nv.nvmlDeviceGetUUID(h)), bus,
                       int(nv.nvmlDeviceGetMemoryInfo(h).total), tuple(nv.nvmlDeviceGetCudaComputeCapability(h)),
                       links, held, problem, int(nv.nvmlDeviceGetMemoryInfo(h, version=nv.nvmlMemory_v2).reserved)))
    return out


def busy_gpus() -> set[int] | str:
    """The ids (PCI bus order, as gpus()) of the GPUs on which some process runs CUDA work (NVML compute
    processes), or why NVML cannot tell (a str): a probe must then not start, since it could share a GPU with
    another program and take a lack of memory for a model that does not fit."""
    try:
        nv = _nvml()
        found = []
        for i in range(nv.nvmlDeviceGetCount()):
            h = nv.nvmlDeviceGetHandleByIndex(i)
            found.append((_text(nv.nvmlDeviceGetPciInfo(h).busId).lower(), h))
        found.sort(key=lambda x: x[0])
        return {i for i, (_, h) in enumerate(found) if nv.nvmlDeviceGetComputeRunningProcesses(h)}
    except (ImportError, OSError) as e:
        return f"NVML cannot be loaded ({type(e).__name__}: {e})"
    except Exception as e:
        import pynvml

        if isinstance(e, pynvml.NVMLError):
            return f"NVML cannot list the GPUs' processes ({e})"
        raise


def driver_version() -> str:
    """The version of the NVIDIA driver, for example 580.178.04 (raises an exception when NVML is missing)."""
    return _text(_nvml().nvmlSystemGetDriverVersion())


CONTAINER_MARKERS = ("/.dockerenv", "/run/.containerenv")
"""Files that Docker and Podman put in a container."""


def in_container() -> bool:
    """Whether this process runs in a container (CONTAINER_MARKERS): its own addresses are then not those of the
    machine, and its ports may be published as others."""
    return any(Path(m).exists() for m in CONTAINER_MARKERS)


def is_loopback(host: str) -> bool:
    """Whether host (a name or an IP address, IPv6 with or without brackets) is this machine's loopback address:
    localhost, a name that ends in .localhost, 127.0.0.0/8 or ::1."""
    h = host.strip("[]").lower().rstrip(".")
    if h == "localhost" or h.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


CAP_HIDDEN = 288 << 20
"""The memory that CUDA does not show of a GPU that the panel's GPU memory size caps (seventy panel --gpu-memory): at
least the driver's reserved memory of the V100s (274 MiB on a V100-SXM2-32GB, 240 MiB on a V100-PCIE-16GB with driver
580). A capped start's engine gets the size less this as its --gpu-memory (planner.engine_gpu_memory), and the plans
take the capped GPU with this reserved memory, so that both have the same memory."""


def cap_gpus(gpus: list[Gpu], memory_cap: int | None) -> list[Gpu]:
    """gpus with memory_total at most memory_cap (the panel's --gpu-memory, a memory size as NVML reports it), the
    GPU's own size in memory_physical and CAP_HIDDEN as its reserved memory: the plans, the Models page and the starts
    then take each GPU as a GPU of that size."""
    for g in gpus:
        if memory_cap and g.memory_total > memory_cap:
            g.memory_physical, g.memory_total = g.memory_total, int(memory_cap)
            g.memory_reserved = CAP_HIDDEN
    return gpus


def inventory(disk_path: str | None = None, engine_session: int | None = None,
              memory_cap: int | None = None) -> Inventory:
    """The machine; engine_session: the process session of the panel's engine, whose GPU memory a new start frees
    (gpus); memory_cap: the panel's GPU memory size (cap_gpus)."""
    from .models import hub_cache

    mem = _meminfo()
    path = disk_path or str(hub_cache())
    probe = Path(path)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    disk = shutil.disk_usage(probe).free if probe.exists() else 0
    try:
        driver, found, error = driver_version(), cap_gpus(gpus(engine_session), memory_cap), None
    except Exception as e:
        driver, found, error = "", [], f"NVML is not available: {e}"
    notes: list[str] = []
    free = memory.available_host_bytes(notes=notes)
    return Inventory(driver, found, _cpu_name(), os.cpu_count() or 0, mem.get("MemTotal"), free, disk, str(probe),
                     error, memory.cpu_has_expert_kernels(), notes)


def cuda_memory(g: Gpu) -> int:
    """The memory of GPU g as CUDA reports it (cudaMemGetInfo's total, the engine's budget base): NVML's total less
    the driver's reserved memory."""
    return g.memory_total - g.memory_reserved


def usable_memory(gpus: list[Gpu]) -> int:
    """The memory of the smallest GPU as CUDA reports it (cuda_memory) less what other programs hold on it
    (Gpu.memory_held): what the Models page sizes the rows of every GPU count with. 0 without GPUs."""
    return min((cuda_memory(g) - g.memory_held for g in gpus), default=0)


def gpu_set_problems(inv: Inventory, ids: list[int]) -> list[str]:
    """Why a set of GPU ids cannot run one tensor-parallel engine (empty when it can)."""
    problems = []
    known = {g.id: g for g in inv.gpus}
    if not ids:
        return ["choose at least one GPU"]
    if len(set(ids)) != len(ids):
        problems.append("a GPU is listed twice")
    missing = [i for i in ids if i not in known]
    if missing:
        problems.append(f"no GPU with id {', '.join(map(str, missing))}")
        return problems
    if len(ids) not in (1, 2, 3, 4, 8):
        problems.append("tensor parallel needs 1, 2, 3, 4 or 8 GPUs")
    for i in ids:
        if known[i].compute_capability != (7, 0):
            problems.append(f"GPU {i} ({known[i].name}) is not a V100 (sm_70)")
    return problems


def nvlink_full(inv: Inventory, ids: list[int]) -> bool | None:
    """Whether every pair of the GPUs has a direct NVLink link; None when the links of one of them are unknown
    (nvlinks)."""
    known = {g.id: g for g in inv.gpus}
    if any(known[i].links is None for i in ids if i in known):
        return None
    return all(known[a].links.get(b, 0) > 0 for a in ids for b in ids if a != b and a in known and b in known)


@dataclass
class GpuSample:
    """Live readings of one GPU; a value that NVML cannot give is None (shown as not available, never as 0)."""
    id: int
    util: int | None
    memory_used: int | None
    temperature: int | None
    power: float | None
    power_limit: float | None
    sm_clock: int | None
    energy: float | None = None


def sample() -> list[GpuSample]:
    """Live GPU readings in PCI bus order (GpuSample)."""
    nv = _nvml()
    handles = []
    for i in range(nv.nvmlDeviceGetCount()):
        h = nv.nvmlDeviceGetHandleByIndex(i)
        handles.append((_text(nv.nvmlDeviceGetPciInfo(h).busId).lower(), h))
    handles.sort(key=lambda x: x[0])
    out = []
    for i, (_, h) in enumerate(handles):
        def read(fn, *args, scale=None):
            try:
                v = fn(h, *args)
            except nv.NVMLError:
                return None
            return v / scale if scale else int(v)

        util = read(lambda h: nv.nvmlDeviceGetUtilizationRates(h).gpu)
        mem = read(lambda h: nv.nvmlDeviceGetMemoryInfo(h).used)
        out.append(GpuSample(i, util, mem, read(nv.nvmlDeviceGetTemperature, nv.NVML_TEMPERATURE_GPU),
                             read(nv.nvmlDeviceGetPowerUsage, scale=1000.0),
                             read(nv.nvmlDeviceGetEnforcedPowerLimit, scale=1000.0),
                             read(nv.nvmlDeviceGetClockInfo, nv.NVML_CLOCK_SM),
                             read(nv.nvmlDeviceGetTotalEnergyConsumption, scale=1000.0)))
    return out


def seventy_memory(session: int | None) -> int:
    """Host memory in use by this process and by the processes of `session` (the engine's process session), in
    bytes: resident anonymous and shared memory (RssAnon + RssShmem). The kernel can drop file pages (for example the
    pages of the model files) when it needs memory, so they are not counted."""
    me = os.getpid()
    pids = [me]
    if session:
        for name in os.listdir("/proc"):
            if not name.isdigit() or int(name) == me:
                continue
            try:
                stat = Path(f"/proc/{name}/stat").read_text()
                if int(stat[stat.rindex(")") + 2 :].split()[3]) == session:
                    pids.append(int(name))
            except (OSError, ValueError, IndexError):
                continue
    total = 0
    for pid in pids:
        try:
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith(("RssAnon:", "RssShmem:")):
                    total += int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            continue
    return total
