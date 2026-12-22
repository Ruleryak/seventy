"""Routed experts in host memory, computed on the CPU (csrc/cpu/cpu_experts.cpp: libseventy_cpu.so with AVX-512, or
libseventy_cpu_avx2.so with AVX2, picked from the CPU's features).

The experts stay in their GGUF blocks (MXFP4 checkpoints are laid out as ggml block_mxfp4 rows, without rounding).
The kernels decode each run of 32 weights to the dequantized FP32 weights of the exact GPU kernels and multiply them
with the FP16 activations in FP32, so that a CPU expert gives the GPU's result up to the order of the FP32 sums. Each
NUMA node holds and computes one half of every expert (see the C++ source).

A decode step of a latent MoE layer posts the latent rows, the picks and their weights to pinned host buffers, runs
the experts in a CUDA host function (cudaLaunchHostFunc, captured in the CUDA graphs) and copies the FP32 sums back.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np
import torch

from .. import pinned
from ..gguf import TYPE_NAMES
from ..memory import CPU_EXPERT_FLAGS as CPU_FLAGS
from ..memory import cpu_flags as _cpu_flags
from ..memory import cpu_has_expert_kernels as cpu_supported

COMPUTE = os.environ.get("SEVENTY_EXPERT_COMPUTE", "gpu")
"""Where the routed experts in host memory (--expert-offload) run in decode steps: "gpu" (read over PCIe) or "cpu"
(--expert-compute; SEVENTY_EXPERT_COMPUTE)."""
THREADS = os.environ.get("SEVENTY_CPU_EXPERT_THREADS", "")
"""SEVENTY_CPU_EXPERT_THREADS=N: workers per NUMA node (default: one per physical core of the node)."""
GPU_SHARE = float(os.environ.get("SEVENTY_CPU_EXPERT_GPU_SHARE", "0"))
"""Share of the experts in host memory that the GPU reads over PCIe in decode steps while the CPU computes the others
(SEVENTY_CPU_EXPERT_GPU_SHARE, 0 to 1): both read host memory at once."""
SMT = os.environ.get("SEVENTY_CPU_EXPERT_SMT", "0") == "1"
"""SEVENTY_CPU_EXPERT_SMT=1: a worker on every hardware thread (both threads of each core)."""
TYPE_IDS = {name: tid for tid, name in TYPE_NAMES.items()}
MAX_TOKENS = 64
AVX512_FLAGS = ("avx512f", "avx512bw", "avx512vl", "avx512dq")
"""The x86 features of the faster libseventy_cpu.so."""
MODE_GGUF, MODE_NVFP4 = 0, 1
"""Hidden-value rounding of the GPU kernels to follow: the GGUF kernels round the up product to FP16 before the
activation, the NVFP4 kernels apply it to the FP32 product."""

_lib: ctypes.CDLL | None = None
_cudart: ctypes.CDLL | None = None


def enabled() -> bool:
    """Whether the CPU computes the routed experts in host memory (COMPUTE "cpu")."""
    return COMPUTE == "cpu"


def library_name() -> str:
    """The kernel library for this CPU: libseventy_cpu.so with AVX512_FLAGS, else libseventy_cpu_avx2.so."""
    flags = _cpu_flags()
    return "libseventy_cpu.so" if all(f in flags for f in AVX512_FLAGS) else "libseventy_cpu_avx2.so"


def has_type(kind: str) -> bool:
    """Whether the CPU kernels have GGUF type kind."""
    return kind in TYPE_IDS and bool(_library().seventy_cpu_experts_has_type(TYPE_IDS[kind]))


def library_path() -> str:
    """The path of the CPU kernel library: SEVENTY_CPU_LIB, else library_name() beside the GPU kernel library."""
    path = os.environ.get("SEVENTY_CPU_LIB")
    if not path:
        kernels = os.environ.get("SEVENTY_KERNELS_LIB")
        if not kernels:
            from ._lib import lib

            kernels = lib()._name
        path = str(Path(kernels).parent / library_name())
    return path


def load_problem() -> str | None:
    """Why the CPU experts cannot start (the end of a sentence after "--expert-compute cpu"): the CPU kernel library
    does not load, or SEVENTY_CPU_EXPERT_THREADS is not 1 or more (threads_per_node). None when they can."""
    try:
        _library()
        threads_per_node()
    except (RuntimeError, ValueError) as e:
        return str(e)
    return None


def _library() -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib
    if not cpu_supported():
        raise RuntimeError("the CPU expert kernels need a CPU with " + ", ".join(CPU_FLAGS))
    path = library_path()
    try:
        handle = ctypes.CDLL(path)
    except OSError as e:
        raise RuntimeError(f"cannot load the CPU expert kernels {path}: {e}. The library needs Linux x86_64 with "
                           "glibc 2.28 or later; leave out --expert-compute cpu to run the experts on the GPU "
                           "path") from None
    handle.seventy_cpu_experts_init.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
                                                ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
    handle.seventy_cpu_experts_add_layer.argtypes = [ctypes.c_int] * 6 + [ctypes.c_float, ctypes.c_int]
    handle.seventy_cpu_experts_region.argtypes = [ctypes.c_int] * 2 + [ctypes.POINTER(ctypes.c_void_p),
                                                                       ctypes.POINTER(ctypes.c_size_t)]
    handle.seventy_cpu_experts_region.restype = None
    handle.seventy_cpu_experts_seal.argtypes = [ctypes.c_int]
    handle.seventy_cpu_experts_seal.restype = None
    handle.seventy_cpu_dot.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_int,
                                       ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    handle.seventy_cpu_experts_load.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                                                ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    handle.seventy_cpu_experts_run.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 4
    _lib = handle
    return handle


SYSFS = Path("/sys/devices/system")
"""The sysfs folder of the CPUs and NUMA nodes (node/nodeN/cpulist, cpu/cpuN/topology/thread_siblings_list)."""


def cpu_list(text: str) -> list[int]:
    """The CPUs of a sysfs CPU list ("0-3,8,10-11"; empty for a node without CPUs, such as a memory-only node)."""
    cpus = []
    for part in text.strip().split(","):
        if part.strip():
            a, _, b = part.partition("-")
            cpus.extend(range(int(a), int(b or a) + 1))
    return cpus


def _cores(cpus: list[int]) -> list[int]:
    """The first hardware thread of each physical core among cpus (all of them with SMT)."""
    if SMT:
        return cpus
    first = []
    for c in cpus:
        sib = SYSFS / f"cpu/cpu{c}/topology/thread_siblings_list"
        lead = min(cpu_list(sib.read_text()) or [c]) if sib.is_file() else c
        if lead == c:
            first.append(c)
    return first


def threads_per_node() -> int | None:
    """THREADS as a number of workers per node group (None: one per core), or ValueError when it is not 1 or more."""
    if not THREADS:
        return None
    if not THREADS.strip().isdigit() or int(THREADS) < 1:
        raise ValueError(f"SEVENTY_CPU_EXPERT_THREADS is the number of CPU expert workers per NUMA node, 1 or more, "
                         f"not {THREADS!r}")
    return int(THREADS)


def worker_plan() -> tuple[tuple[list[int], int], tuple[list[int], int]]:
    """The two node groups of the CPU workers, each (CPUs, NUMA node or -1): the first two NUMA nodes that have CPUs
    (SYSFS node/nodeN/cpulist; nodes with memory only are left out), each with the first thread of its cores. With
    one such node (or no NUMA information: the CPUs of this process), its cores split into two halves without a NUMA
    node. threads_per_node() limits each group."""
    nodes = []
    for d in sorted(SYSFS.glob("node/node[0-9]*"), key=lambda p: int(p.name[4:])):
        cpus = cpu_list((d / "cpulist").read_text()) if (d / "cpulist").is_file() else []
        if cpus:
            nodes.append((_cores(cpus), int(d.name[4:])))
    if len(nodes) >= 2:
        groups = nodes[:2]
    else:
        cores = nodes[0][0] if nodes else _cores(sorted(os.sched_getaffinity(0)))
        half = len(cores) // 2
        groups = [(cores[:half], -1), (cores[half:], -1)]
    limit = threads_per_node()
    if limit is not None:
        groups = [(cpus[:limit], numa) for cpus, numa in groups]
    return groups[0], groups[1]


_started = False


def start() -> None:
    """Start the CPU workers (once) on the node groups of worker_plan."""
    global _started
    if _started:
        return
    lib = _library()
    (cpus0, numa0), (cpus1, numa1) = worker_plan()
    arrays = [(ctypes.c_int * len(c))(*c) for c in (cpus0, cpus1)]
    if lib.seventy_cpu_experts_init(arrays[0], len(cpus0), numa0, arrays[1], len(cpus1), numa1):
        raise RuntimeError(f"the CPU expert kernels cannot start workers on CPUs {cpus0} (NUMA node {numa0}) and "
                           f"{cpus1} (NUMA node {numa1})")
    _started = True


def dot(kind: str, rows: np.ndarray, x: torch.Tensor) -> torch.Tensor:
    """The products FP32 [rows, tokens] of GGUF rows uint8 [rows, bytes] of type kind with x FP32 [tokens, k], on one
    thread (the kernel of the experts; for tests)."""
    rows = np.ascontiguousarray(rows)
    x = x.contiguous().float()
    out = torch.empty(rows.shape[0], x.shape[0], dtype=torch.float32)
    err = _library().seventy_cpu_dot(TYPE_IDS[kind], rows.ctypes.data, rows.shape[0], rows.shape[1], x.shape[1],
                                     x.data_ptr(), x.shape[0], out.data_ptr())
    if err:
        raise ValueError(f"no CPU kernel for {kind} rows of {x.shape[1]} values")
    return out


def mxfp4_to_ggml(packed: torch.Tensor, scales: torch.Tensor, flush: bool = False) -> np.ndarray:
    """ggml block_mxfp4 rows uint8 [..., n, k / 32 * 17] of MXFP4 codes (packed uint8 [..., n, k / 2], value 2i in
    the low nibble of byte i) and E8M0 scale bytes [..., n, k / 32]: the inverse of seventy.mxfp4.from_ggml. flush:
    the codes of the groups that the NVFP4 form flushes (mxfp4.nvfp4_scales: more than 17 exponents below the row's
    largest) become 0, so that the rows hold the GPU's weights."""
    p = packed.cpu()
    elems = torch.stack((p & 0x0F, p >> 4), dim=-1).flatten(-2)
    groups = elems.unflatten(-1, (-1, 32))
    qs = groups[..., :16] | (groups[..., 16:] << 4)
    if flush:
        from .. import mxfp4

        e4m3, _ = mxfp4.nvfp4_scales(scales.cpu())
        qs = qs.masked_fill((e4m3[..., ::2] == 0).unsqueeze(-1), 0)
    blocks = torch.cat((scales.cpu().unsqueeze(-1), qs), dim=-1)
    return blocks.flatten(-2).numpy()


def gpu_read(hosted: list[int], share: float | None = None) -> list[int]:
    """The experts among hosted (in order of preference) that the GPU reads over PCIe in decode steps (GPU_SHARE):
    evenly spread over the list."""
    share = GPU_SHARE if share is None else share
    count = int(round(len(hosted) * min(max(share, 0.0), 1.0)))
    if not count:
        return []
    return [hosted[int(i * len(hosted) / count)] for i in range(count)]


class CpuExpertLayer:
    """One MoE layer's experts in host memory (the C++ store), and its decode step."""

    def __init__(self, up_type: str, down_type: str, experts: int, latent: int, hidden: int, clamp: float,
                 mode: int = MODE_GGUF, device: torch.device | None = None, top_k: int = 16,
                 slots: int | None = None):
        start()
        self.lib = _library()
        self.latent, self.hidden, self.experts = latent, hidden, experts
        self.slots = experts if slots is None else slots
        self.id = self.lib.seventy_cpu_experts_add_layer(TYPE_IDS[up_type], TYPE_IDS[down_type], experts, self.slots,
                                                         latent, hidden, float(clamp), mode)
        self._pinned: list[int] = []
        if self.id < 0:
            raise RuntimeError(f"cannot place {experts} experts of {up_type}/{down_type} in host memory")
        self.held: list[int] = []
        self._jobs: dict = {}
        self._buffers = None
        if device is not None and torch.device(device).type == "cuda":
            rows, picks = MAX_TOKENS, MAX_TOKENS * top_k
            self._buffers = (pinned.empty((rows * latent,), torch.float16), pinned.empty((picks,), torch.int32),
                             pinned.empty((picks,), torch.float32), pinned.empty((rows * latent,), torch.float32),
                             torch.empty(rows * latent, dtype=torch.float32, device=device))

    def load(self, experts: list[int], up_rows: np.ndarray, down_rows: np.ndarray) -> int:
        """Copy experts (ids) from their GGUF rows into the next free slots, in order: up uint8 [count, hidden,
        bytes] and down uint8 [count, latent, bytes] (an expert's rows contiguous; one expert also as [rows, bytes]).
        Returns the first slot."""
        up_rows, down_rows = np.asarray(up_rows), np.asarray(down_rows)
        if up_rows.ndim == 2:
            up_rows, down_rows = up_rows[None], down_rows[None]
        for a in (up_rows, down_rows):
            if not a[0].flags.c_contiguous:
                raise ValueError("the rows of each expert must be contiguous")
        ids = (ctypes.c_int * len(experts))(*experts)
        first = self.lib.seventy_cpu_experts_load(self.id, len(experts), ids, up_rows.ctypes.data,
                                                  up_rows.strides[0], down_rows.ctypes.data, down_rows.strides[0])
        if first < 0:
            raise ValueError(f"experts {list(experts)[:4]}...: no free slots, or already held")
        self.held.extend(experts)
        return first

    def region(self, proj: int) -> tuple[int, int]:
        """(address, bytes) of the host memory of proj: 0 up [slots, hidden, row bytes], 1 down [slots, latent, row
        bytes]."""
        ptr, size = ctypes.c_void_p(), ctypes.c_size_t()
        self.lib.seventy_cpu_experts_region(self.id, proj, ctypes.byref(ptr), ctypes.byref(size))
        return ptr.value or 0, size.value

    def expert_pointers(self, proj: int) -> dict[int, int]:
        """{expert: address of its rows of proj} of the held experts (for the GPU kernels' pointer tables)."""
        ptr, size = self.region(proj)
        per = size // self.slots
        return {e: ptr + slot * per for slot, e in enumerate(self.held)}

    def pin(self) -> None:
        """After the last load: page-lock the experts' host memory (cudaHostRegister), so that the GPU kernels can
        read it."""
        self.lib.seventy_cpu_experts_seal(self.id)
        rt = _runtime()
        for proj in (0, 1):
            ptr, size = self.region(proj)
            if size and ptr not in self._pinned:
                err = rt.cudaHostRegister(ctypes.c_void_p(ptr), ctypes.c_size_t(size), 0)
                if err:
                    raise RuntimeError(f"cudaHostRegister of {size / 2**30:.2f} GiB failed ({err})")
                self._pinned.append(ptr)

    def run(self, latent: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """y FP32 [tokens, latent] of the held experts among the picks (CPU tensors: latent FP16 [tokens, latent],
        ids int32 and weights FP32 [tokens, k]). Synchronous."""
        t, k = ids.shape
        latent = latent.contiguous().half()
        ids = ids.contiguous().int()
        weights = weights.contiguous().float()
        y = torch.empty(t, self.latent, dtype=torch.float32)
        self.lib.seventy_cpu_experts_run(self.id, t, k, latent.data_ptr(), ids.data_ptr(), weights.data_ptr(),
                                         y.data_ptr())
        return y

    def step(self, latent: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """y FP32 [tokens, latent] on the GPU of latent's device, in stream order: copies to pinned buffers, the CPU
        experts as a CUDA host function, the copy back. Works in CUDA graph capture: the buffers (made with the
        layer, up to MAX_TOKENS tokens) are shared by all token counts, and the steps of one layer never overlap."""
        t, k = ids.shape
        job = self._jobs.get((t, k))
        if job is None:
            job = self._new_job(t, k, latent.device)
        lat_h, ids_h, w_h, y_h, y_d, args = job
        lat_h.copy_(latent, non_blocking=True)
        ids_h.copy_(ids, non_blocking=True)
        w_h.copy_(weights, non_blocking=True)
        stream = torch.cuda.current_stream(latent.device).cuda_stream
        fn = ctypes.cast(self.lib.seventy_cpu_experts_host_fn, ctypes.c_void_p)
        err = _runtime().cudaLaunchHostFunc(ctypes.c_void_p(stream), fn, ctypes.byref(args))
        if err:
            raise RuntimeError(f"cudaLaunchHostFunc failed ({err})")
        y_d.copy_(y_h, non_blocking=True)
        return y_d

    def _new_job(self, t: int, k: int, device: torch.device):
        if self._buffers is None or t > MAX_TOKENS or t * k > self._buffers[1].numel():
            raise ValueError(f"CPU experts: {t} tokens of {k} picks do not fit the step buffers")
        lat, ids, wts, yh, yd = self._buffers
        lat_h = lat[: t * self.latent].view(t, self.latent)
        ids_h, w_h = ids[: t * k].view(t, k), wts[: t * k].view(t, k)
        y_h, y_d = yh[: t * self.latent].view(t, self.latent), yd[: t * self.latent].view(t, self.latent)
        args = _HostJob(self.id, t, k, lat_h.data_ptr(), ids_h.data_ptr(), w_h.data_ptr(), y_h.data_ptr())
        job = (lat_h, ids_h, w_h, y_h, y_d, args)
        self._jobs[(t, k)] = job
        return job


class _HostJob(ctypes.Structure):
    _fields_ = [("layer", ctypes.c_int), ("tokens", ctypes.c_int), ("k", ctypes.c_int),
                ("latent", ctypes.c_void_p), ("ids", ctypes.c_void_p), ("weights", ctypes.c_void_p),
                ("y", ctypes.c_void_p)]


def _runtime() -> ctypes.CDLL:
    """The CUDA runtime that PyTorch loaded (libcudart.so.12), with cudaLaunchHostFunc."""
    global _cudart
    if _cudart is None:
        torch.cuda.init()
        names = [line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                 if "libcudart.so" in line]
        _cudart = ctypes.CDLL(names[0] if names else "libcudart.so.12")
        _cudart.cudaLaunchHostFunc.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        _cudart.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
    return _cudart

