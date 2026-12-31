"""Process group setup for tensor parallel: one process per GPU, NCCL between them (gloo for CPU tests)."""

from __future__ import annotations

import ctypes
import datetime
import itertools
import mmap
import os
import socket
import tempfile
import threading
import time

import torch
import torch.distributed as dist


TIMEOUT = datetime.timedelta(seconds=600)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def master_store(size: int) -> dist.TCPStore:
    """The rendezvous store of rank 0, listening from the start on a port that the system chooses (its .port).

    A port from free_port() is free only until the socket closes. Until rank 0 listens on it, another connection
    can take it as its local port (the panel's health checks, or a worker that retries its connection and
    connects to itself), and rank 0 then fails with EADDRINUSE. Rank 0 makes this store before it starts the
    workers, so the port stays taken by the store.
    """
    return dist.TCPStore("127.0.0.1", 0, size, is_master=True, timeout=TIMEOUT, wait_for_workers=False)


_store: dist.Store | None = None
_keys = itertools.count()
_failure: FailureWord | None = None


def init(rank: int, size: int, port: int, backend: str, store: dist.TCPStore | None = None) -> None:
    """Join the process group: with the store of rank 0 (master_store), else with a TCP store at port. NCCL makes
    its communicator at the first collective, so environment settings for NCCL still take effect until then. The
    count of store_key starts again at 0. With more than one rank, every rank also maps the group's failure word
    (FailureWord). NCCL takes the settings of nccl_environment."""
    global _store, _keys, _failure
    if backend == "nccl":
        nccl_environment()
    if store is None:
        store = dist.TCPStore("127.0.0.1", port, size, is_master=rank == 0, timeout=TIMEOUT, wait_for_workers=False)
    dist.init_process_group(backend=backend, store=store, rank=rank, world_size=size, timeout=TIMEOUT)
    _store = store
    _keys = itertools.count()
    _failure = FailureWord(store, store_key("seventy/failure"), rank, size) if size > 1 else None


def expandable_segments() -> bool:
    """Whether PyTorch's CUDA allocator uses expandable segments (PYTORCH_CUDA_ALLOC_CONF, else PYTORCH_ALLOC_CONF,
    as PyTorch reads them)."""
    import re

    conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", os.environ.get("PYTORCH_ALLOC_CONF", ""))
    return re.search(r"(?:^|,)\s*expandable_segments\s*:\s*True\s*(?:,|$)", conf) is not None


def nccl_environment() -> None:
    """NCCL settings that every NCCL process group of the engine needs (set before NCCL makes its communicator).

    With expandable segments, NCCL_GRAPH_REGISTER=0: NCCL 2.27.5 (PyTorch 2.10) registers the buffers of the
    collectives that a CUDA graph captures, and a registered all-gather into a buffer of an expandable segment writes
    the wrong memory. On 2 V100s, an all-gather of FP32 logit shards [16, 124160] captured in a graph gave a wrong
    own part at every replay (8 rows and fewer were right); without the registration, or without expandable
    segments, every replay was right. A value that the user set is replaced, with a message."""
    if not expandable_segments():
        return
    given = os.environ.get("NCCL_GRAPH_REGISTER")
    if given not in (None, "0"):
        print(f"seventy: NCCL_GRAPH_REGISTER={given} is replaced by 0: with expandable segments, NCCL's registered "
              "all-gathers in CUDA graphs write the wrong memory", flush=True)
    os.environ["NCCL_GRAPH_REGISTER"] = "0"


class SharedPage:
    """Host memory that all ranks map (4096 bytes, or size rounded up to whole pages): a file in /dev/shm (else the
    temporary directory), removed once every rank has mapped it. Every rank must make it at the same time (store
    rendezvous under key). The file's pages are allocated at once (posix_fallocate): a full /dev/shm gives an
    OSError here, not a bus error at the first write."""

    def __init__(self, store, key: str, rank: int, world: int, size: int = mmap.PAGESIZE, prefix: str = "seventy-ar-"):
        self.size = -(-size // mmap.PAGESIZE) * mmap.PAGESIZE
        if rank == 0:
            folder = "/dev/shm" if os.access("/dev/shm", os.W_OK) else tempfile.gettempdir()
            fd, path = tempfile.mkstemp(prefix=prefix, dir=folder)
            try:
                os.posix_fallocate(fd, 0, self.size)
            except OSError:
                os.close(fd)
                os.unlink(path)
                raise
            store.set(f"{key}/page", path)
        else:
            path = store.get(f"{key}/page").decode()
            fd = os.open(path, os.O_RDWR)
        try:
            self.map = mmap.mmap(fd, self.size)
        finally:
            os.close(fd)
        self._view = ctypes.c_char.from_buffer(self.map)
        self.address = ctypes.addressof(self._view)
        store.set(f"{key}/mapped/{rank}", "1")
        if rank == 0:
            store.wait([f"{key}/mapped/{r}" for r in range(world)])
            os.unlink(path)

    def word(self) -> int:
        return int.from_bytes(self.map[0:4], "little")


SITES = {1: "FP16 push data", 2: "FP32 push data", 3: "one-shot flags", 4: "two-shot flags", 5: "two-shot gather",
         6: "FP32 flags", 7: "split attention parts", 8: "all-gather flags"}
"""The waits of the peer-to-peer all-reduce kernels (csrc/allreduce.cu) by the site number they write."""
FAILED = 0xff
"""The site of a rank that stopped with an error (FailureWord.fail)."""
REASON_AT = 64
"""The first byte of the ranks' reasons in the failure page: rank r's reason is at REASON_AT + r * reason_bytes."""
WATCH_S = 0.05
"""Seconds between two reads of the failure word by each rank's watch thread."""
ABORT_WAIT_S = 30.0
"""Seconds that shutdown waits for the abort of the NCCL communicators after a failure."""


def describe(word: int) -> str:
    """The failure that a nonzero failure word (site << 8 | rank + 1) records."""
    site, rank = word >> 8, (word & 0xff) - 1
    return f"rank {rank} waited more than the time limit for {SITES.get(site, f'site {site}')}"


class FailureWord:
    """The failure word of a tensor-parallel group: word 0 of a SharedPage that every rank maps. It is nonzero once
    any rank failed: the peer-to-peer all-reduce kernels write site << 8 | rank + 1 when a wait gives up (they read the
    word as their abort flag, seventy_ar_guard), and fail() writes FAILED << 8 | rank + 1 with the reason in the
    rank's part of the page. A thread on each rank reads the word every WATCH_S seconds; once it is nonzero, the
    thread aborts this rank's NCCL communicators (abort_collectives). A rank that waits in a collective for a rank
    that failed then leaves the collective at once (its result is not used: the engine checks the word after each
    step), instead of waiting until NCCL's time limit."""

    def __init__(self, store, key: str, rank: int, world: int, abort=None):
        self.page = SharedPage(store, key, rank, world)
        self.rank, self.world = rank, world
        self.reason_bytes = (mmap.PAGESIZE - REASON_AT) // world
        self.abort_collectives = abort or abort_collectives
        self.aborted = threading.Event()
        self.abort_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        threading.Thread(target=self._watch, daemon=True, name="seventy-failure-watch").start()

    def word(self) -> int:
        return self.page.word()

    def reason(self) -> str | None:
        """Why the group stopped (the first rank that failed), or None."""
        word = self.word()
        if not word:
            return None
        site, rank = word >> 8, (word & 0xff) - 1
        if site != FAILED:
            return describe(word)
        at = REASON_AT + rank * self.reason_bytes
        text = bytes(self.page.map[at : at + self.reason_bytes]).split(b"\0", 1)[0].decode(errors="replace")
        return f"rank {rank} stopped: {text}"

    def fail(self, reason: str) -> None:
        """Record that this rank stopped with an error (the first rank's word stays), then abort this rank's NCCL
        communicators. The other ranks abort theirs when their watch thread reads the word."""
        at = REASON_AT + self.rank * self.reason_bytes
        data = reason.encode(errors="replace")[: self.reason_bytes - 1]
        self.page.map[at : at + len(data) + 1] = data + b"\0"
        if not self.word():
            self.page.map[0:4] = ((FAILED << 8) | (self.rank + 1)).to_bytes(4, "little")
        self._abort()

    def close(self) -> None:
        self._stop.set()

    def _abort(self) -> None:
        """abort_collectives in a thread of its own: NCCL ends the kernels of the communicators at once, but the
        abort itself returns only when no CUDA graph that holds their work is left, so the caller goes on and drops
        its graphs (Engine.close, worker_main) while it waits."""
        with self._lock:
            if self.abort_thread is not None:
                return
            thread = threading.Thread(target=self.abort_collectives, daemon=True, name="seventy-nccl-abort")
            thread.start()
            self.abort_thread = thread
            self.aborted.set()

    def _watch(self) -> None:
        while not self._stop.is_set() and not self.aborted.is_set():
            if self.word():
                self._abort()
                return
            time.sleep(WATCH_S)


def abort_collectives() -> None:
    """Abort every NCCL communicator of this process: their kernels end and their waits return an error. A CPU
    (gloo) group cannot abort and keeps its own time limit."""
    if dist.is_initialized() and dist.get_backend() == "nccl":
        dist.distributed_c10d._abort_process_group()


def failure() -> FailureWord | None:
    """The failure word of the process group (init), or None with one rank."""
    return _failure


def failure_reason() -> str | None:
    """Why the tensor-parallel group stopped (FailureWord.reason), or None."""
    return _failure.reason() if _failure is not None else None


def fail(reason: str) -> None:
    """Record that this rank stopped with an error and abort its collectives (FailureWord.fail); nothing with one
    rank."""
    if _failure is not None:
        _failure.fail(reason)


def store_key(prefix: str) -> str:
    """A new key of the process group's store: prefix and the count of keys taken since init(). The ranks take their
    keys in the same order, so each rank gets the same key. The count belongs to the process group, not to the
    process: rank 0 of an engine that runs after another engine in the same process (a test run) gets the keys of
    the new worker processes."""
    return f"{prefix}/{next(_keys)}"


def store() -> dist.Store:
    """The key-value store of the process group (TCP, through rank 0): for exchanges that must not use NCCL."""
    if _store is not None:
        return _store
    return dist.distributed_c10d._get_default_store()


def shutdown() -> None:
    """Tear the process group down. Call it on every rank, after dropping CUDA graphs that contain collectives (NCCL
    waits until they are gone). Only an NCCL group waits for the GPU first: a CPU (gloo) group does not touch CUDA,
    also when an earlier user of the process left CUDA in an error state. After a failure, the abort of the
    collectives (FailureWord) ends first."""
    global _store, _failure
    _store = None
    import gc

    gc.collect()
    if _failure is not None:
        failure, _failure = _failure, None
        failure.close()
        if failure.abort_thread is not None:
            failure.abort_thread.join(ABORT_WAIT_S)
            if failure.abort_thread.is_alive():
                print(f"seventy: the abort of the NCCL communicators did not end in {ABORT_WAIT_S:.0f} s (a CUDA "
                      "graph with NCCL work is still referenced); the process group is left as it is", flush=True)
                return
    if dist.is_initialized():
        gc.collect()
        if dist.get_backend() == "nccl" and torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
        dist.destroy_process_group()


def usable_cpus(cgroup: str = "/sys/fs/cgroup") -> int:
    """CPUs this process may run on: its affinity mask, or fewer under a CPU quota of its cgroup (v2 cpu.max, or v1
    cpu.cfs_quota_us), as in a container."""
    n = len(os.sched_getaffinity(0))
    try:
        with open(os.path.join(cgroup, "cpu.max")) as f:
            quota, period = f.read().split()
        if quota != "max":
            n = min(n, int(quota) // int(period))
    except (OSError, ValueError):
        try:
            with open(os.path.join(cgroup, "cpu", "cpu.cfs_quota_us")) as f:
                quota = int(f.read())
            with open(os.path.join(cgroup, "cpu", "cpu.cfs_period_us")) as f:
                period = int(f.read())
            if quota > 0:
                n = min(n, quota // period)
        except (OSError, ValueError):
            pass
    return max(1, n)


def share_cpus(size: int) -> None:
    """Give each of the size engine processes an equal share of the usable CPUs for PyTorch's CPU threads (unless
    OMP_NUM_THREADS is set). PyTorch's default counts the cores of the machine and ignores a CPU quota; the
    tensor-parallel processes then run many more threads than CPUs, and on a busy host each multithreaded CPU
    operation (weight conversions at load time) waits for its slowest thread. On one 4-GPU machine with 80
    cores, a quota of 38 CPUs and other load, small CPU operations took minutes."""
    if "OMP_NUM_THREADS" not in os.environ:
        torch.set_num_threads(max(1, usable_cpus() // size))


def _cpu_list(text: str) -> set[int]:
    cpus = set()
    for part in text.strip().split(","):
        if part:
            a, _, b = part.partition("-")
            cpus.update(range(int(a), int(b or a) + 1))
    return cpus


def gpu_numa_node(index: int) -> int | None:
    """The NUMA node of CUDA device index (from its PCI address in sysfs), or None when unknown."""
    p = torch.cuda.get_device_properties(index)
    path = f"/sys/bus/pci/devices/{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0/numa_node"
    try:
        with open(path) as f:
            node = int(f.read())
    except (OSError, ValueError):
        return None
    return node if node >= 0 else None


def bind_numa(device: torch.device, size: int) -> int | None:
    """Run this process on the CPUs of its GPU's NUMA node (on hosts with more than one node), so that its pinned
    host memory (offloaded experts, the PLE tables) is allocated on the node next to the GPU: with 4 V100s copying
    from host memory at once, each copy runs at 9.3 GB/s from local memory and at 4.7 to 6.4 GB/s when the memory of
    all GPUs is on one node. The process's PyTorch CPU threads become an equal share of the node's CPUs among the
    size GPUs on that node. Call it after starting the other ranks' processes, which would inherit the binding.
    SEVENTY_NUMA=0 turns it off. Returns the node."""
    if os.environ.get("SEVENTY_NUMA", "1") == "0" or device.type != "cuda":
        return None
    try:
        nodes = [n for n in os.listdir("/sys/devices/system/node") if n.startswith("node") and n[4:].isdigit()]
    except OSError:
        return None
    node = gpu_numa_node(device.index)
    if len(nodes) < 2 or node is None:
        return None
    try:
        with open(f"/sys/devices/system/node/node{node}/cpulist") as f:
            cpus = _cpu_list(f.read()) & os.sched_getaffinity(0)
    except OSError:
        return None
    if not cpus:
        return None
    os.sched_setaffinity(0, cpus)
    if "OMP_NUM_THREADS" not in os.environ:
        peers = sum(1 for i in range(size) if gpu_numa_node(i) == node) or 1
        torch.set_num_threads(max(1, usable_cpus() // peers))
    return node


def peer_access(size: int) -> bool:
    """Whether each pair of the first size CUDA devices can map the other's memory (NVLink, or PCIe peer-to-peer).
    The custom all-reduce needs it; without it every all-reduce goes through NCCL. All ranks get the same answer."""
    return all(torch.cuda.can_device_access_peer(a, b) for a in range(size) for b in range(size) if a != b)


def memory_size(device: torch.device, limit: int | None = None) -> int:
    """The memory size that the engine plans with on device: the GPU's total memory, at most limit bytes
    (--gpu-memory). With a limit, the engine runs as on a GPU of that size."""
    total = torch.cuda.get_device_properties(device).total_memory
    return min(total, int(limit)) if limit else total


def memory_cap(device: torch.device, utilization: float, limit: int | None = None) -> int:
    """The most memory in use on device that the engine allows: utilization (--gpu-memory-utilization) of
    memory_size."""
    return int(memory_size(device, limit) * utilization)


EXPANDABLE_PASS = (20 << 20) - (2 << 20)
"""The most that one allocation can take above PyTorch's memory fraction with expandable segments (PyTorch 2.10,
c10/cuda/CUDACachingAllocator.cpp): alloc_block compares the fraction with the allocation's size, a multiple of 2 MiB
(kRoundLarge) in the large pool, but the segment maps whole pages of 20 MiB (kLargeBuffer); the small pool's
allocations are whole pages. On one V100 under an 11.72 GiB cap, Mistral 5 Nano UD-IQ2_XXS with the CPU computing
the experts had 5.3 MiB more in use than the cap in the first step of a 31,701-token prompt: the pool held 11,484
MiB with a limit of 11,478.7 MiB, while the memory outside the pool stayed at 521.4 MiB."""


def hold_cap(device: torch.device, cap: int, keep: int = 0) -> None:
    """Keep the memory in use on device at cap bytes or less: PyTorch's allocator may then hold cap less the memory
    in use outside its pool (the CUDA context, NCCL and library buffers, other programs on the GPU), less
    EXPANDABLE_PASS with expandable segments, and a request for more raises a CUDA out-of-memory error (as on a GPU
    of that size, which has no page to map). The pool holds the weights, the KV cache, the activations and the CUDA
    graphs' memory. The memory outside the pool can grow (NCCL connections, library workspaces): call it again after
    each start stage. No limit when cap is the GPU's total memory or more and keep is 0.

    keep (memory.SERVE_KEEP while the engine serves): bytes below the cap that the pool leaves free for the
    allocations outside it (CUDA loads the code of a kernel when it first runs; libraries make buffers at first
    use). PyTorch's allocator gives its cached blocks back only to its own allocations: without a limit, its cache
    takes every free byte under a long mixed load, and such an allocation then fails. The pass of an expandable
    segment takes part of keep (it replaces EXPANDABLE_PASS when it is larger)."""
    free, total = torch.cuda.mem_get_info(device)
    if cap >= total and not keep:
        return
    outside = total - free - torch.cuda.memory_reserved(device)
    limit = min(cap, total) - outside - max(keep, EXPANDABLE_PASS if expandable_segments() else 0)
    if limit <= 0:
        raise RuntimeError(f"GPU memory cap of {cap / 2**30:.2f} GiB: {outside / 2**30:.2f} GiB of the GPU is already "
                           f"in use outside seventy's tensors (the CUDA context, other programs); use a larger cap")
    torch.cuda.set_per_process_memory_fraction(limit / total, device)


def alloc_retries(device: torch.device) -> int:
    """The allocations on device that PyTorch's allocator retried since the process started: it had no free cached
    block that fits, could not map more memory under its limit, gave every cached block that it could back to CUDA
    (a device synchronization) and tried again (torch.cuda.memory_stats, num_alloc_retries)."""
    return int(torch.cuda.memory_stats(device).get("num_alloc_retries", 0))


class PoolProfile:
    """What the steps of the engine's profile run map on one GPU (Engine._measure_reserve). start gives the
    allocator's cached blocks back and sets the bases; note folds in the peaks since the last reset of the peak
    statistics (call it before each reset); result gives (memory mapped above the base at the most, memory allocated
    above the base at the most, allocations that the allocator retried meanwhile). The steps' allocations take free
    cached blocks of the same stream; when none fits, the allocator maps more memory. The mapped memory grows beyond
    the allocated memory when blocks that steps freed are in pieces too small for later allocations, when a block
    that stays (a buffer that a later step reads) sits between free blocks, and when a stream's cached blocks wait for
    that stream's allocations only. The mapped memory of the whole profile, also from one step to the next, is the
    memory that the activations need: the allocated peak alone missed 0.21 to 0.54 GiB of it (Inkling 2 Mini, one
    GPU, an 8,192-token prompt step after the cached blocks went back: 2,233,798,656 bytes allocated, 2,459,959,296
    to 2,816,475,136 bytes mapped with 0 to 0.9 of the experts in host memory), and the steps that did not have it
    retried allocations under load."""

    def __init__(self, device: torch.device):
        self.device = device
        self.alloc_base = self.mapped_base = self.alloc_top = self.mapped_top = self.retries = 0

    def start(self) -> None:
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)
        self.alloc_base = self.alloc_top = torch.cuda.memory_allocated(self.device)
        self.mapped_base = self.mapped_top = torch.cuda.memory_reserved(self.device)
        self.retries = alloc_retries(self.device)

    def note(self) -> None:
        self.alloc_top = max(self.alloc_top, torch.cuda.max_memory_allocated(self.device))
        self.mapped_top = max(self.mapped_top, torch.cuda.max_memory_reserved(self.device))

    def result(self) -> tuple[int, int, int]:
        torch.cuda.synchronize(self.device)
        self.note()
        return (self.mapped_top - self.mapped_base, self.alloc_top - self.alloc_base,
                alloc_retries(self.device) - self.retries)


def memory_in_use(device: torch.device) -> int:
    """The memory in use on device (by every program, as cudaMemGetInfo counts it)."""
    free, total = torch.cuda.mem_get_info(device)
    return total - free


def start_peak(device: torch.device, pool_peak: int) -> int:
    """An upper bound of the memory in use on device at any time of the start so far: the memory in use now outside
    PyTorch's pool (it only grows during a start) plus the largest that the pool held (pool_peak: the peaks before
    the last resets of the peak statistics, and max_memory_reserved since)."""
    free, total = torch.cuda.mem_get_info(device)
    outside = total - free - torch.cuda.memory_reserved(device)
    return outside + max(pool_peak, torch.cuda.max_memory_reserved(device))


def memory_budget(device: torch.device, utilization: float, reserve_bytes: int,
                  limit: int | None = None) -> tuple[int, int]:
    """(bytes this GPU can still give to the KV cache and state slots, the memory size the engine plans with:
    memory_size). Every rank gets the KV cache of the rank with the smallest budget; on GPUs with different memory
    sizes, that is the smallest GPU. The memory in use counts that of other programs on the GPU too."""
    return memory_cap(device, utilization, limit) - memory_in_use(device) - reserve_bytes, memory_size(device, limit)
