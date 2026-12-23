"""The machine: GPUs and their NVLink links (NVML), CPU, RAM and disk. No PyTorch.

GPU ids are in PCI bus order, the order CUDA uses with CUDA_DEVICE_ORDER=PCI_BUS_ID (the engine sets it), so an
id in the panel is the id the engine gets in CUDA_VISIBLE_DEVICES.
"""

from __future__ import annotations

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
    links: dict[int, int] = field(default_factory=dict)
    memory_held: int = 0
    """Memory that an engine of the panel cannot get (held_memory): other programs' and the driver's."""
    memory_held_problem: str = ""
    """Why held_memory could not read memory_held (then 0), or "" when it could; the plan warns with it."""


@dataclass
class Inventory:
    driver: str
    gpus: list[Gpu]
    cpu: str
    cpu_threads: int
    ram_total: int
    ram_available: int
    disk_free: int
    disk_path: str
    error: str | None = None
    cpu_experts: bool = False
    """Whether the CPU has the features of the CPU expert kernels (memory.CPU_EXPERT_FLAGS)."""

    def to_dict(self) -> dict:
        d = asdict(self)
        for g in d["gpus"]:
            g["links"] = {str(k): v for k, v in g["links"].items()}
        return d


def _meminfo() -> dict[str, int]:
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
    without the driver's reserved memory, which planner.CUDA_HIDDEN counts) less that of the processes of the panel's
    engine (engine_session: its process session, which a new start replaces). That is other programs' memory and the
    memory that no process accounts for (about 4 MiB on an idle V100; 0.12 GiB on a V100 where the driver keeps
    memory), which the engine then does not get either. Returns (bytes, ""), or (0, the reason) when NVML cannot tell
    (an NVML error, or the engine listed without its memory)."""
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
        links: dict[int, int] = {}
        for link in range(18):
            try:
                if nv.nvmlDeviceGetNvLinkState(h, link) != 1:
                    continue
                remote = _text(nv.nvmlDeviceGetNvLinkRemotePciInfo(h, link).busId).lower()
            except nv.NVMLError:
                continue
            j = bus_to_id.get(remote)
            if j is not None:
                links[j] = links.get(j, 0) + 1
        held, problem = held_memory(nv, h, engine_session)
        out.append(Gpu(i, _text(nv.nvmlDeviceGetName(h)), _text(nv.nvmlDeviceGetUUID(h)), bus,
                       int(nv.nvmlDeviceGetMemoryInfo(h).total), tuple(nv.nvmlDeviceGetCudaComputeCapability(h)),
                       links, held, problem))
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


def inventory(disk_path: str | None = None, engine_session: int | None = None) -> Inventory:
    """The machine; engine_session: the process session of the panel's engine, whose GPU memory a new start frees
    (gpus)."""
    mem = _meminfo()
    path = disk_path or os.environ.get("HF_HUB_CACHE") or str(Path.home() / ".cache" / "huggingface")
    probe = Path(path)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    disk = shutil.disk_usage(probe).free if probe.exists() else 0
    try:
        driver, found, error = driver_version(), gpus(engine_session), None
    except Exception as e:
        driver, found, error = "", [], f"NVML is not available: {e}"
    return Inventory(driver, found, _cpu_name(), os.cpu_count() or 0, mem.get("MemTotal", 0),
                     memory.available_host_bytes(), disk, str(probe), error, memory.cpu_has_expert_kernels())


def usable_memory(gpus: list[Gpu]) -> int:
    """The memory of the smallest GPU less what other programs and the driver hold on it (Gpu.memory_held), as NVML
    reports it: what the Models page sizes the rows of every GPU count with. 0 without GPUs."""
    return min((g.memory_total - g.memory_held for g in gpus), default=0)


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


def nvlink_full(inv: Inventory, ids: list[int]) -> bool:
    """Whether every pair of the GPUs has a direct NVLink link."""
    known = {g.id: g for g in inv.gpus}
    return all(known[a].links.get(b, 0) > 0 for a in ids for b in ids if a != b and a in known and b in known)


@dataclass
class GpuSample:
    id: int
    util: int
    memory_used: int
    temperature: int
    power: float
    power_limit: float
    sm_clock: int
    energy: float | None = None


def sample() -> list[GpuSample]:
    """Live GPU readings in PCI bus order."""
    nv = _nvml()
    handles = []
    for i in range(nv.nvmlDeviceGetCount()):
        h = nv.nvmlDeviceGetHandleByIndex(i)
        handles.append((_text(nv.nvmlDeviceGetPciInfo(h).busId).lower(), h))
    handles.sort(key=lambda x: x[0])
    out = []
    for i, (_, h) in enumerate(handles):
        def read(fn, *args, default=0):
            try:
                return fn(h, *args)
            except nv.NVMLError:
                return default

        util = read(nv.nvmlDeviceGetUtilizationRates, default=None)
        mem = read(nv.nvmlDeviceGetMemoryInfo, default=None)
        out.append(GpuSample(i, int(util.gpu) if util else 0, int(mem.used) if mem else 0,
                             int(read(nv.nvmlDeviceGetTemperature, nv.NVML_TEMPERATURE_GPU)),
                             read(nv.nvmlDeviceGetPowerUsage) / 1000.0,
                             read(nv.nvmlDeviceGetEnforcedPowerLimit) / 1000.0,
                             int(read(nv.nvmlDeviceGetClockInfo, nv.NVML_CLOCK_SM)),
                             _joules(read(nv.nvmlDeviceGetTotalEnergyConsumption, default=None))))
    return out


def _joules(millijoules) -> float | None:
    """NVML's energy counter (millijoules since the driver loaded) in joules; None where the GPU has no counter."""
    return None if millijoules is None else millijoules / 1000.0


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
