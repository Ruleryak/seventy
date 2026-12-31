"""Routed experts in host memory, computed on the CPU (csrc/cpu/cpu_experts.cpp: libseventy_cpu.so with AVX-512, or
libseventy_cpu_avx2.so with AVX2, picked from the CPU's features).

The experts stay in the form that the GPU kernels read: GGUF blocks, or the GPU's planar rows and 32-row tiles of them
(kernels.gguf_planar, kernels.gguf_tile_k), so that the GPU reads the same host copy in prefill steps (MXFP4
checkpoints are laid out as ggml block_mxfp4 rows, without rounding). The kernels decode each run of 32 weights to
the dequantized FP32 weights of the exact GPU kernels and multiply them with the FP16 activations in FP32, so that a
CPU expert gives the GPU's result up to the order of the FP32 sums. Each NUMA node holds and computes one half of
every expert (see the C++ source).

Activations: the clamped squared ReLU of the latent MoE (Nano), SwiGLU (Qwen, MiniCPM5) and SiTU-GLU (Inkling 2),
each rounded to FP16 where the GPU kernels round.

A decode step posts the MoE input rows, the picks and their weights to pinned host buffers, runs the experts in a
CUDA host function (cudaLaunchHostFunc, captured in the CUDA graphs) and copies the FP32 results back: the sums per
token (latent MoE), or one row per pick (the GPU adds them with its own picks, in the order of the GPU path).

LoRA adapters on the routed experts: each layer holds the parts of the mix slots (set_lora_slot, from
seventy.lora_host), and a step with adapter rows passes the step table of its rows (LoraStepBuffers, copied to pinned
memory once per step). The library adds the terms in FP32 in one order that the GPU expert pool repeats
(csrc/cpu/cpu_experts.cpp).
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
GPU_FORMS = {"Q8_0P": 108, "Q6_KP": 114, "IQ4_NLP": 120, "Q2_0P": 142, "Q4_KT": 212, "Q5_KT": 213, "Q6_KT": 214,
             "NVFP4G": 250, "NVFP4G32": 251}
"""The GPU's repacked forms that the CPU kernels read as stored: of GGUF types (kernels.GGUF_PLANAR and GGUF_TILED),
and NVFP4 GEMM tiles (nvfp4.pack_for_gemm: NVFP4G, codes and scales in two regions, per-row factors by set_alpha;
NVFP4G32 with one scale per 32 values, the repacked MXFP4 of Mistral's Nano checkpoint)."""
REGIONS = 5
"""Store regions per layer: 0 W1, 1 down, 2 the up rows of two-tensor gated forms, 3 and 4 the scales of NVFP4G W1
and down."""
FUSED_ROWS, INTERLEAVED = 1, 2
"""Gated forms in one tensor: the gate rows, then the up rows (FUSED_ROWS), or alternating gate and up rows
(INTERLEAVED: the NVFP4 GEMM tiles of Inkling 2)."""
TYPE_IDS = {**{name: tid for tid, name in TYPE_NAMES.items()}, **GPU_FORMS}
MAX_TOKENS = 64
AVX512_FLAGS = ("avx512f", "avx512bw", "avx512vl", "avx512dq")
"""The x86 features of the faster libseventy_cpu.so."""
MODE_GGUF, MODE_NVFP4 = 0, 1
"""Hidden-value rounding of the squared ReLU of the GPU kernels to follow: the GGUF kernels round the up product to
FP16 before the activation, the NVFP4 kernels apply it to the FP32 product."""
ACT_RELU2, ACT_SWIGLU, ACT_SITU = 0, 1, 2
"""Expert activations: the clamped squared ReLU (latent MoE: up rows only), SwiGLU and SiTU-GLU (gate and up rows)."""

_lib: ctypes.CDLL | None = None
_cudart: ctypes.CDLL | None = None


class LoraPart(ctypes.Structure):
    """A LoRA part of a mix slot of a layer (csrc/cpu/cpu_experts.cpp LoraPart): A FP16 [experts, rank, k] and B
    transposed FP16 [experts, rank, n] (host addresses), the factor, the target (0 W1, 1 down), the first output
    (W1: gate rows 0 .., up rows width .., or the up rows of the squared ReLU; down: output rows), the outputs, the
    rank and the first column of u among the parts of the target."""

    _fields_ = [("a", ctypes.c_void_p), ("bt", ctypes.c_void_p), ("scale", ctypes.c_float), ("down", ctypes.c_int),
                ("col", ctypes.c_int), ("n", ctypes.c_int), ("rank", ctypes.c_int), ("u_col", ctypes.c_int)]


class _LoraStep(ctypes.Structure):
    _fields_ = [("entries", ctypes.c_void_p), ("rows", ctypes.c_void_p), ("weights", ctypes.c_void_p),
                ("n", ctypes.c_int)]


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
    handle.seventy_cpu_experts_region.argtypes = [ctypes.c_int] * 2 + [ctypes.POINTER(ctypes.c_void_p),
                                                                       ctypes.POINTER(ctypes.c_size_t)]
    handle.seventy_cpu_experts_region.restype = None
    handle.seventy_cpu_experts_seal.argtypes = [ctypes.c_int]
    handle.seventy_cpu_experts_seal.restype = None
    handle.seventy_cpu_experts_attach.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
                                                  ctypes.POINTER(ctypes.c_size_t), ctypes.c_int,
                                                  ctypes.POINTER(ctypes.c_int)]
    handle.seventy_cpu_dot.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_int,
                                       ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    handle.seventy_cpu_experts_add_layer2.argtypes = [ctypes.c_int] * 9 + [ctypes.POINTER(ctypes.c_float),
                                                                           ctypes.c_int, ctypes.c_int]
    handle.seventy_cpu_experts_load2.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                                                 ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t)]
    handle.seventy_cpu_experts_set_alpha.argtypes = [ctypes.c_int] * 3 + [ctypes.POINTER(ctypes.c_int),
                                                                          ctypes.c_void_p]
    handle.seventy_cpu_experts_slot_table.argtypes = [ctypes.c_int]
    handle.seventy_cpu_experts_slot_table.restype = ctypes.c_void_p
    handle.seventy_cpu_dot32.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                                         ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    handle.seventy_cpu_experts_run2.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 5
    handle.seventy_cpu_experts_run3.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 6
    handle.seventy_cpu_experts_lora_slot.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                                     ctypes.POINTER(LoraPart)]
    handle.seventy_cpu_unpack.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    handle.seventy_cpu_experts_shutdown.argtypes = []
    handle.seventy_cpu_experts_shutdown.restype = None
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


def worker_plan(rank: int = 0, ranks: int = 1) -> tuple[tuple[list[int], int], tuple[list[int], int]]:
    """The two node groups of the CPU workers of tensor-parallel rank `rank` of `ranks`, each (CPUs, NUMA node or
    -1): the first two NUMA nodes that have CPUs (SYSFS node/nodeN/cpulist; nodes with memory only are left out),
    each with the first thread of its cores. With one such node (or no NUMA information: the CPUs of this process),
    its cores split into two halves without a NUMA node. threads_per_node() limits each group. With several ranks
    (one process per GPU, each with its own experts) each group's CPUs split into `ranks` parts in rank order, so
    that the ranks' workers never share a core; a group with fewer cores than ranks gives each rank one core of it."""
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
    if ranks > 1:
        groups = [(_rank_part(cpus, rank, ranks), numa) for cpus, numa in groups]
    limit = threads_per_node()
    if limit is not None:
        groups = [(cpus[:limit], numa) for cpus, numa in groups]
    return groups[0], groups[1]


def _rank_part(cpus: list[int], rank: int, ranks: int) -> list[int]:
    """Rank `rank`'s part of cpus split into `ranks` parts in order (with fewer CPUs than ranks: one CPU, the ranks
    spread evenly over the CPUs)."""
    part = cpus[rank * len(cpus) // ranks : (rank + 1) * len(cpus) // ranks]
    return part or ([cpus[rank * len(cpus) // ranks]] if cpus else [])


def tensor_rank() -> tuple[int, int]:
    """(rank, ranks) of this process in the tensor-parallel group (torch.distributed), or (0, 1)."""
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


_started = False
_LAYERS: list["CpuExpertLayer"] = []
"""The CPU expert layers of this process (shutdown frees them)."""


def start() -> None:
    """Start the CPU workers (once) on the node groups of worker_plan for this process's tensor-parallel rank."""
    global _started
    if _started:
        return
    lib = _library()
    (cpus0, numa0), (cpus1, numa1) = worker_plan(*tensor_rank())
    arrays = [(ctypes.c_int * len(c))(*c) for c in (cpus0, cpus1)]
    if lib.seventy_cpu_experts_init(arrays[0], len(cpus0), numa0, arrays[1], len(cpus1), numa1):
        raise RuntimeError(f"the CPU expert kernels cannot start workers on CPUs {cpus0} (NUMA node {numa0}) and "
                           f"{cpus1} (NUMA node {numa1})")
    _started = True


def shutdown() -> None:
    """Stop the CPU workers and free every CPU expert layer of this process (engine shutdown, after its streams are
    synchronized): the page-locked regions are unlocked first, then the store frees them; start() then starts new
    workers."""
    global _started
    while _LAYERS:
        layer = _LAYERS.pop()
        for ptr in layer._own_pins:
            _runtime().cudaHostUnregister(ctypes.c_void_p(ptr))
        layer._own_pins, layer._pinned, layer._views = [], [], {}
    if _lib is not None:
        _lib.seventy_cpu_experts_shutdown()
    _started = False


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


def unpack(kind: str, rows: np.ndarray, k: int) -> np.ndarray:
    """GGUF rows uint8 [rows, k / values * block bytes] of rows of a GPU form kind (GPU_FORMS: planar rows, or tiles
    of 32 rows) of k values each, as the CPU kernels read them (for tests)."""
    from ..gguf import BLOCKS

    base = kind[:-1]
    values, size = BLOCKS[base]
    rows = np.ascontiguousarray(rows)
    out = np.empty((rows.shape[0], k // values * size), dtype=np.uint8)
    if _library().seventy_cpu_unpack(TYPE_IDS[kind], rows.ctypes.data, rows.shape[0], k, out.ctypes.data):
        raise ValueError(f"no CPU unpacking of {rows.shape[0]} rows of {kind} with {k} values")
    return out


def dot32(kind: str, rows: np.ndarray, x: torch.Tensor, scales: np.ndarray | None = None) -> torch.Tensor:
    """The products FP32 [32, tokens] of 32 rows of a GPU form kind (GPU_FORMS; rows uint8 [32, stored bytes], or one
    tile of NVFP4G codes with its scales [32, k / 16]) with x FP32 [tokens, k], without row factors (for tests)."""
    rows = np.ascontiguousarray(rows)
    x = x.contiguous().float()
    sc = np.ascontiguousarray(scales) if scales is not None else None
    out = torch.empty(32, x.shape[0], dtype=torch.float32)
    sc_ptr, sc_row = (sc.ctypes.data, sc.shape[-1]) if sc is not None else (None, 0)
    err = _library().seventy_cpu_dot32(TYPE_IDS[kind], rows.ctypes.data, rows.shape[-1], sc_ptr, sc_row, x.shape[1],
                                       x.data_ptr(), x.shape[0], out.data_ptr())
    if err:
        raise ValueError(f"no 32-row CPU kernel for {kind} with {x.shape[1]} values")
    return out


def mxfp4_to_ggml(packed: torch.Tensor, scales: torch.Tensor) -> np.ndarray:
    """ggml block_mxfp4 rows uint8 [..., n, k / 32 * 17] of MXFP4 codes (packed uint8 [..., n, k / 2], value 2i in
    the low nibble of byte i) and E8M0 scale bytes [..., n, k / 32]: the inverse of seventy.mxfp4.from_ggml, every
    code and scale byte as stored."""
    p = packed.cpu()
    elems = torch.stack((p & 0x0F, p >> 4), dim=-1).flatten(-2)
    groups = elems.unflatten(-1, (-1, 32))
    qs = groups[..., :16] | (groups[..., 16:] << 4)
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


_BUFFERS: dict[tuple, tuple] = {}
"""Pinned host buffers and the GPU buffer of the decode steps, per (device, dim, picks per token, rows per token): all
layers share them (one layer's step at a time on side stream 5, consumed before the next layer's step starts)."""


class LoraStepBuffers:
    """The LoRA inputs of the CPU expert layers in one step on one device: the step table of the step's rows
    (seventy.lora_runtime.StepTables: entries int32 [n, 4], rows int32) in pinned host memory, copied once per step
    on the stream of the first layer call that needs it (post; the later layer calls of the step run after that one
    on the streams, so they read the same copy). Addresses never change, so CUDA graphs capture the copy and the
    calls."""

    def __init__(self):
        from .kernels import LORA_STEPS

        self.entries = pinned.empty((LORA_STEPS * 4,), torch.int32)
        self.rows = pinned.empty((MAX_TOKENS,), torch.int32)
        self.src: tuple | None = None
        self.posted = False
        self._structs: dict[tuple, _LoraStep] = {}

    def begin(self, entries: torch.Tensor, rows: torch.Tensor, n: int, total: int) -> None:
        """A new step: its table (device tensors: entries [>= n, 4], rows [>= total]) with n entries and total rows;
        the copy waits for the first post."""
        self.src = (entries, rows, n, total)
        self.posted = False

    def end(self) -> None:
        """The step is over: no table until the next begin."""
        self.src = None

    def struct(self, weights: torch.Tensor | None) -> int:
        """Copy the step table to pinned memory on the current stream unless this step did; returns the address of
        the C structure of the call (LoraStep) with the down-term weights of the call (pinned FP32 [tokens * k], or
        None: the pick weights). ValueError when the step holds more rows than a CPU layer call takes."""
        entries, rows, n, total = self.src
        if total > self.rows.numel():
            raise ValueError(f"a LoRA step of {total} rows does not fit the {self.rows.numel()} rows of a CPU layer "
                             "call")
        if not self.posted:
            self.entries[: 4 * n].view(n, 4).copy_(entries[:n], non_blocking=True)
            self.rows[:total].copy_(rows[:total], non_blocking=True)
            self.posted = True
        key = (n, 0 if weights is None else weights.data_ptr())
        if key not in self._structs:
            self._structs[key] = _LoraStep(self.entries.data_ptr(), self.rows.data_ptr(), key[1] or None, n)
        return ctypes.addressof(self._structs[key])


def _step_buffers(device: torch.device, dim: int, top_k: int, per_token: int) -> tuple:
    """(x FP16, ids int32, weights FP32, scales FP32, y FP32 pinned host buffers, y FP32 on device) for up to MAX_TOKENS
    tokens of top_k picks with per_token output rows each."""
    key = (str(device), dim, top_k, per_token)
    if key not in _BUFFERS:
        rows, picks = MAX_TOKENS * per_token, MAX_TOKENS * top_k
        _BUFFERS[key] = (pinned.empty((MAX_TOKENS * dim,), torch.float16), pinned.empty((picks,), torch.int32),
                         pinned.empty((picks,), torch.float32), pinned.empty((picks,), torch.float32),
                         pinned.empty((rows * dim,), torch.float32),
                         torch.empty(rows * dim, dtype=torch.float32, device=device))
    return _BUFFERS[key]


class CpuExpertLayer:
    """One MoE layer's experts in host memory (the C++ store), and its decode step.

    up_type, down_type, gate_type: the type names of the projections as the GPU kernels read them (GGUF types or
    GPU_FORMS). dim: values of the MoE input (rows of down), width: the expert's hidden values (rows of gate and of
    up). act: ACT_RELU2 (up rows only; clamp, mode), ACT_SWIGLU or ACT_SITU (caps = (gate_cap, up_cap)), with the
    gate and up rows in one tensor (fused FUSED_ROWS: region 0 holds per expert the gate rows, then the up rows;
    INTERLEAVED: alternating gate and up rows of up_type) or two (fused 0: region 0 gate, region 2 up). mode for gated
    forms: MODE_GGUF rounds the gate and up products to FP16 before the activation, MODE_NVFP4 not (the SiTU epilogue
    of the NVFP4 kernel). pairs: the step returns one row per pick (y [tokens * k, dim]) instead of the sum per token.
    scaled: each pick's gate and up products have a scale factor (step scales)."""

    def __init__(self, up_type: str, down_type: str, experts: int, latent: int, hidden: int, clamp: float,
                 mode: int = MODE_GGUF, device: torch.device | None = None, top_k: int = 16,
                 slots: int | None = None, act: int = ACT_RELU2, gate_type: str | None = None, fused: int = 0,
                 caps: tuple[float, float] = (1.0, 1.0), pairs: bool = False, scaled: bool = False):
        start()
        self.lib = _library()
        self.latent, self.hidden, self.experts = latent, hidden, experts
        self.dim, self.width = latent, hidden
        self.act, self.fused, self.pairs, self.scaled, self.top_k = act, fused, pairs, scaled, top_k
        self.slots = experts if slots is None else slots
        params = (ctypes.c_float * 3)(float(clamp), float(caps[0]), float(caps[1]))
        gate_id = TYPE_IDS[gate_type] if gate_type is not None else -1
        self.id = self.lib.seventy_cpu_experts_add_layer2(act, gate_id, TYPE_IDS[up_type], TYPE_IDS[down_type],
                                                          int(fused), experts, self.slots, latent, hidden, params,
                                                          mode, int(pairs))
        self._pinned: list[int] = []
        self._own_pins: list[int] = []
        self._views: dict[int, torch.Tensor] = {}
        if self.id < 0:
            raise RuntimeError(f"cannot place {experts} experts of {gate_type}/{up_type}/{down_type} in host memory")
        _LAYERS.append(self)
        self.held: list[int] = []
        self._jobs: dict = {}
        self._lora_jobs: dict = {}
        self._lora_weights: torch.Tensor | None = None
        self._buffers = None
        if device is not None and torch.device(device).type == "cuda":
            self._buffers = _step_buffers(torch.device(device), latent, top_k, top_k if pairs else 1)

    def load(self, experts: list[int], up_rows: np.ndarray, down_rows: np.ndarray, up2_rows: np.ndarray | None = None,
             up_scales: np.ndarray | None = None, down_scales: np.ndarray | None = None) -> int:
        """Copy experts (ids) in the store's form into the next free slots, in order: up_rows = region 0 (the up rows
        [count, hidden, bytes], or the gate rows, or the gate and the up rows [count, 2 hidden, bytes] when fused),
        down_rows [count, latent, bytes], up2_rows = region 2 (the up rows of two-tensor gated forms), up_scales and
        down_scales = regions 3 and 4 (NVFP4G scales). An expert's arrays contiguous (any shape after the first
        axis); one expert also as [rows, bytes]. Returns the first slot."""
        given = [up_rows, down_rows, up2_rows, up_scales, down_scales]
        arrays = [None if a is None else np.asarray(a) for a in given]
        arrays = [None if a is None else (a[None] if a.ndim == 2 else a) for a in arrays]
        for a in arrays:
            if a is not None and not a[0].flags.c_contiguous:
                raise ValueError("the rows of each expert must be contiguous")
        src = (ctypes.c_void_p * REGIONS)(*[None if a is None else a.ctypes.data for a in arrays])
        strides = (ctypes.c_size_t * REGIONS)(*[0 if a is None else a.strides[0] for a in arrays])
        ids = (ctypes.c_int * len(experts))(*experts)
        first = self.lib.seventy_cpu_experts_load2(self.id, len(experts), ids, src, strides)
        if first < 0:
            raise ValueError(f"experts {list(experts)[:4]}...: no free slots, or already held")
        self.held.extend(experts)
        return first

    def set_alpha(self, proj: int, experts: list[int], alpha: np.ndarray) -> None:
        """The FP32 factor of each output row of projection proj (0 W1, rows as region 0; 1 down) for experts of the
        layer, held or not (kept per expert): alpha [count, rows] (NVFP4G: the GPU's alpha without its factor 2^7)."""
        alpha = np.ascontiguousarray(alpha, dtype=np.float32)
        ids = (ctypes.c_int * len(experts))(*experts)
        if self.lib.seventy_cpu_experts_set_alpha(self.id, proj, len(experts), ids, alpha.ctypes.data):
            raise ValueError(f"experts {list(experts)[:4]}...: out of range")

    def region(self, proj: int) -> tuple[int, int]:
        """(address, bytes) of the host memory of region proj ([slots, rows, row bytes]): 0 the up rows (latent MoE),
        the gate rows, or the gate then the up rows (fused), 1 down, 2 the up rows of two-tensor gated forms (0 bytes
        when unused)."""
        ptr, size = ctypes.c_void_p(), ctypes.c_size_t()
        self.lib.seventy_cpu_experts_region(self.id, proj, ctypes.byref(ptr), ctypes.byref(size))
        return ptr.value or 0, size.value

    def expert_pointers(self, proj: int, offset: int = 0) -> dict[int, int]:
        """{expert: address of its rows of region proj, plus offset bytes} of the held experts (for the GPU kernels'
        pointer tables)."""
        ptr, size = self.region(proj)
        per = size // self.slots
        return {e: ptr + slot * per + offset for slot, e in enumerate(self.held)}

    def slot_table(self) -> np.ndarray:
        """The store slot of each expert (int32 [experts], -1: not in the store) as the layer calls read it, without a
        copy: with a GPU expert pool that keeps a single host copy (expert_pool.ExpertPool spares), its filler moves
        experts between the store and the GPU slots through it."""
        address = self.lib.seventy_cpu_experts_slot_table(self.id)
        return np.ctypeslib.as_array((ctypes.c_int32 * self.experts).from_address(address))

    def host_view(self, proj: int) -> torch.Tensor:
        """Region proj as a uint8 CPU tensor [slots, rows, row bytes] without a copy (page-locked after pin; for the
        prefill stage's copies)."""
        if proj not in self._views:
            ptr, size = self.region(proj)
            rows = self.latent if proj in (1, 4) else self.hidden * (2 if proj in (0, 3) and self.fused else 1)
            buf = (ctypes.c_uint8 * size).from_address(ptr)
            self._views[proj] = torch.from_numpy(np.ctypeslib.as_array(buf)).view(self.slots, rows, -1)
        return self._views[proj]

    def attach(self, regions: dict[int, torch.Tensor], experts: list[int]) -> None:
        """Compute from host memory that the caller owns instead of the store's own (the staging bank of the expert
        disk tier, page-locked already, which holds a step's experts when the step runs): regions {region: uint8 CPU
        tensor [len(experts), ...] in the store's form of that region}, expert experts[i] at index i. Replaces load
        and pin; the caller keeps the tensors alive while the layer runs."""
        ptrs = (ctypes.c_void_p * REGIONS)(*[regions[r].data_ptr() if r in regions else None for r in range(REGIONS)])
        sizes = (ctypes.c_size_t * REGIONS)(*[regions[r][0].numel() if r in regions and len(experts) else 0
                                              for r in range(REGIONS)])
        ids = (ctypes.c_int * max(1, len(experts)))(*experts)
        if self.lib.seventy_cpu_experts_attach(self.id, ptrs, sizes, len(experts), ids) != 0:
            have = {r: self.region(r)[1] // max(1, self.slots) for r in range(REGIONS)}
            raise RuntimeError(f"the CPU expert store cannot compute from the given host memory (bytes per expert "
                               f"{ {r: sizes[r] for r in range(REGIONS)} }, the store's {have})")
        self.slots = len(experts)
        self.held = list(experts)
        self._views = {}
        self._pinned = [ptrs[r] for r in range(REGIONS) if ptrs[r]]
        self._attached = regions

    def pin(self) -> None:
        """After the last load: page-lock the experts' host memory (cudaHostRegister), so that the GPU kernels can
        read it."""
        self.lib.seventy_cpu_experts_seal(self.id)
        rt = _runtime()
        for proj in range(REGIONS):
            ptr, size = self.region(proj)
            if size and ptr not in self._pinned:
                err = rt.cudaHostRegister(ctypes.c_void_p(ptr), ctypes.c_size_t(size), 0)
                if err:
                    raise RuntimeError(f"cudaHostRegister of {size / 2**30:.2f} GiB failed ({err})")
                self._pinned.append(ptr)
                self._own_pins.append(ptr)

    def set_lora_slot(self, slot: int, parts: list[LoraPart]) -> None:
        """The LoRA parts of mix slot `slot` (in table order; [] clears it). The caller keeps their A and B alive and
        calls this only while no step of the layer runs or is queued."""
        arr = (LoraPart * max(1, len(parts)))(*parts)
        if self.lib.seventy_cpu_experts_lora_slot(self.id, slot, len(parts), arr) != 0:
            raise ValueError(f"LoRA parts of slot {slot} do not fit this layer of {self.latent} inputs and "
                             f"{self.hidden} hidden values")

    def run(self, latent: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
            scales: torch.Tensor | None = None, lora: tuple | None = None) -> torch.Tensor:
        """y FP32 of the held experts among the picks (CPU tensors: latent FP16 [tokens, latent], ids int32, weights
        and scales FP32 [tokens, k]): [tokens, latent], or with pairs [tokens * k, latent] (zero rows for the other
        picks). lora: (entries int32 [n, 4], rows int32, down-term weights FP32 [tokens, k] or None) of the rows
        with adapter terms (the mix slots of set_lora_slot), or None. Synchronous."""
        t, k = ids.shape
        latent = latent.contiguous().half()
        ids = ids.contiguous().int()
        weights = weights.contiguous().float()
        scales = scales.contiguous().float() if scales is not None else None
        y = torch.zeros(t * k if self.pairs else t, self.latent, dtype=torch.float32)
        step = None
        if lora is not None:
            entries, rows, lw = (lora[0].contiguous().int(), lora[1].contiguous().int(),
                                 None if lora[2] is None else lora[2].contiguous().float())
            step = _LoraStep(entries.data_ptr(), rows.data_ptr(), None if lw is None else lw.data_ptr(),
                             entries.shape[0])
        self.lib.seventy_cpu_experts_run3(self.id, t, k, latent.data_ptr(), ids.data_ptr(), weights.data_ptr(),
                                          scales.data_ptr() if scales is not None else None, y.data_ptr(),
                                          ctypes.addressof(step) if step is not None else None)
        return y

    def step(self, latent: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
             scales: torch.Tensor | None = None, lora: LoraStepBuffers | None = None,
             lora_weights: torch.Tensor | None = None) -> torch.Tensor:
        """y FP32 on the GPU of latent's device, in stream order ([tokens, latent], or with pairs [tokens * k, latent]
        with the rows of the host picks only): copies to pinned buffers, the CPU experts as a CUDA host function, the
        copy back. scales: with scaled, FP32 [tokens, k]. lora: the step's LoRA buffers when the step has adapter
        terms on this layer (with lora_weights: the routing weights of the down terms, FP32 [tokens, k], when the
        pick weights hold more than them), else None. Works in CUDA graph capture: the buffers (shared by the
        layers, up to MAX_TOKENS tokens) serve all token counts, and the steps of the layers never overlap."""
        t, k = ids.shape
        lat_h, ids_h, w_h, s_h, y_h, y_d, args = self._job(t, k)
        lat_h.copy_(latent, non_blocking=True)
        ids_h.copy_(ids, non_blocking=True)
        w_h.copy_(weights, non_blocking=True)
        if self.scaled:
            s_h.copy_(scales, non_blocking=True)
        self._launch(latent.device, self._lora_args(t, k, lora, lora_weights) if lora is not None else args)
        y_d.copy_(y_h, non_blocking=True)
        return y_d

    def pick_ids(self, t: int, k: int) -> torch.Tensor:
        """The pinned int32 picks [t * k] of a step_picks call of t tokens with k picks each: the caller writes them
        in stream order before step_picks (-1: a pick that the CPU skips). Layers with pairs only."""
        if not self.pairs:
            raise ValueError("step_picks needs a layer with one row per pick (pairs)")
        return self._job(t, k)[1].view(-1)

    def step_picks(self, latent: torch.Tensor, weights: torch.Tensor, scales: torch.Tensor | None = None,
                   lora: LoraStepBuffers | None = None, lora_weights: torch.Tensor | None = None) -> torch.Tensor:
        """step with the picks that the caller wrote to pick_ids(t, k) (weights FP32 [t, k]; scales FP32 [t, k] with
        scaled): the weighted output of each pick, FP32 [t * k, latent] in pinned host memory (the rows of the picks
        that the CPU computes; the others are not written), in stream order, without the copy back (the GPU reads the
        rows from host memory: expert_pool.ExpertPool.merge). lora, lora_weights: as step. Works in CUDA graph
        capture, as step."""
        t, k = weights.shape
        lat_h, _, w_h, s_h, y_h, _, args = self._job(t, k)
        lat_h.copy_(latent, non_blocking=True)
        w_h.copy_(weights, non_blocking=True)
        if self.scaled:
            s_h.copy_(scales, non_blocking=True)
        self._launch(latent.device, self._lora_args(t, k, lora, lora_weights) if lora is not None else args)
        return y_h

    def _lora_args(self, t: int, k: int, lora: LoraStepBuffers, lora_weights: torch.Tensor | None) -> "_HostJob":
        """The host-function arguments of a step of t tokens with k picks each with the LoRA inputs of the step
        (lora.struct: the step table, posted once per step on the current stream), and the down-term weights
        lora_weights copied to a pinned buffer of the layer, or None. Made once per shape and step-table size."""
        lw_h = None
        if lora_weights is not None:
            if self._lora_weights is None or self._lora_weights.numel() < MAX_TOKENS * self.top_k:
                self._lora_weights = pinned.empty((MAX_TOKENS * self.top_k,), torch.float32)
            lw_h = self._lora_weights[: t * k].view(t, k)
            lw_h.copy_(lora_weights, non_blocking=True)
        step = lora.struct(lw_h)
        key = (t, k, step)
        job = self._lora_jobs.get(key)
        if job is None:
            base = self._job(t, k)[6]
            job = _HostJob(base.layer, base.tokens, base.k, base.latent, base.ids, base.weights, base.y, base.scales,
                           step)
            self._lora_jobs[key] = job
        return job

    def _launch(self, device: torch.device, args) -> None:
        """The CPU experts of a job (args) as a CUDA host function on the current stream of device."""
        stream = torch.cuda.current_stream(device).cuda_stream
        fn = ctypes.cast(self.lib.seventy_cpu_experts_host_fn, ctypes.c_void_p)
        err = _runtime().cudaLaunchHostFunc(ctypes.c_void_p(stream), fn, ctypes.byref(args))
        if err:
            raise RuntimeError(f"cudaLaunchHostFunc failed ({err})")

    def _job(self, t: int, k: int):
        """The pinned buffers and the host-function arguments of steps of t tokens with k picks each (made once per
        shape)."""
        job = self._jobs.get((t, k))
        if job is not None:
            return job
        if self._buffers is None or t > MAX_TOKENS or k > self.top_k:
            raise ValueError(f"CPU experts: {t} tokens of {k} picks do not fit the step buffers")
        lat, ids, wts, scs, yh, yd = self._buffers
        rows = t * k if self.pairs else t
        lat_h = lat[: t * self.latent].view(t, self.latent)
        ids_h, w_h, s_h = ids[: t * k].view(t, k), wts[: t * k].view(t, k), scs[: t * k].view(t, k)
        y_h, y_d = yh[: rows * self.latent].view(rows, self.latent), yd[: rows * self.latent].view(rows, self.latent)
        args = _HostJob(self.id, t, k, lat_h.data_ptr(), ids_h.data_ptr(), w_h.data_ptr(), y_h.data_ptr(),
                        s_h.data_ptr() if self.scaled else None)
        job = (lat_h, ids_h, w_h, s_h, y_h, y_d, args)
        self._jobs[(t, k)] = job
        return job


class _HostJob(ctypes.Structure):
    _fields_ = [("layer", ctypes.c_int), ("tokens", ctypes.c_int), ("k", ctypes.c_int),
                ("latent", ctypes.c_void_p), ("ids", ctypes.c_void_p), ("weights", ctypes.c_void_p),
                ("y", ctypes.c_void_p), ("scales", ctypes.c_void_p), ("lora", ctypes.c_void_p)]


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

