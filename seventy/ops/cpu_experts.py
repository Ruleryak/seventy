"""Routed experts in host memory, computed on the CPU (libseventy_cpu.so, csrc/cpu/cpu_experts.cpp).

The experts stay in their GGUF blocks (MXFP4 checkpoints are laid out as ggml block_mxfp4 rows, without rounding).
The dot products are ggml's CPU kernels (llama.cpp, MIT License, ggml/src/ggml-cpu), loaded from the libggml-cpu
that SEVENTY_CPU_EXPERTS names. Each NUMA node holds and computes one half of every expert (see the C++ source).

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

GGML_CPU = os.environ.get("SEVENTY_CPU_EXPERTS", "")
"""SEVENTY_CPU_EXPERTS=/path/libggml-cpu.so: compute the routed experts in host memory (--expert-offload) on the CPU
in decode steps."""
THREADS = os.environ.get("SEVENTY_CPU_EXPERT_THREADS", "")
"""SEVENTY_CPU_EXPERT_THREADS=N: workers per NUMA node (default: one per physical core of the node)."""
TYPE_IDS = {name: tid for tid, name in TYPE_NAMES.items()}
MXFP4_BLOCK = 17
MAX_TOKENS = 64

_lib: ctypes.CDLL | None = None
_cudart: ctypes.CDLL | None = None


def enabled() -> bool:
    """Whether the CPU computes the routed experts in host memory."""
    return bool(GGML_CPU)


def _library() -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib
    path = os.environ.get("SEVENTY_CPU_LIB")
    if not path:
        kernels = os.environ.get("SEVENTY_KERNELS_LIB")
        if not kernels:
            from ._lib import lib

            kernels = lib()._name
        path = str(Path(kernels).parent / "libseventy_cpu.so")
    handle = ctypes.CDLL(path)
    handle.seventy_cpu_experts_init.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                                                ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    handle.seventy_cpu_experts_add_layer.argtypes = [ctypes.c_int] * 5 + [ctypes.c_float]
    handle.seventy_cpu_experts_load.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    handle.seventy_cpu_experts_run.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 4
    _lib = handle
    return handle


def _cpus(node: int) -> list[int]:
    """The first hardware thread of each physical core of a NUMA node."""
    text = Path(f"/sys/devices/system/node/node{node}/cpulist").read_text().strip()
    cpus = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        cpus.extend(range(int(a), int(b or a) + 1))
    first = []
    for c in cpus:
        sib = Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read_text().strip()
        lead = int(sib.replace("-", ",").split(",")[0])
        if lead == c:
            first.append(c)
    return first


_started = False


def start() -> None:
    """Start the CPU workers (once): one per physical core of each of the two NUMA nodes, or THREADS per node."""
    global _started
    if _started:
        return
    lib = _library()
    nodes = [_cpus(0), _cpus(1) if Path("/sys/devices/system/node/node1").exists() else []]
    if not nodes[1]:
        half = len(nodes[0]) // 2
        nodes = [nodes[0][:half], nodes[0][half:]]
    if THREADS:
        nodes = [n[: int(THREADS)] for n in nodes]
    arrays = [(ctypes.c_int * len(n))(*n) for n in nodes]
    if lib.seventy_cpu_experts_init(GGML_CPU.encode(), arrays[0], len(nodes[0]), arrays[1], len(nodes[1])) != 0:
        raise RuntimeError(f"SEVENTY_CPU_EXPERTS={GGML_CPU}: cannot load ggml's CPU kernels")
    _started = True


def mxfp4_to_ggml(packed: torch.Tensor, scales: torch.Tensor) -> np.ndarray:
    """ggml block_mxfp4 rows uint8 [..., n, k / 32 * 17] of MXFP4 codes (packed uint8 [..., n, k / 2], value 2i in
    the low nibble of byte i) and E8M0 scale bytes [..., n, k / 32]: the inverse of seventy.mxfp4.from_ggml."""
    p = packed.cpu()
    elems = torch.stack((p & 0x0F, p >> 4), dim=-1).flatten(-2)
    groups = elems.unflatten(-1, (-1, 32))
    qs = groups[..., :16] | (groups[..., 16:] << 4)
    blocks = torch.cat((scales.cpu().unsqueeze(-1), qs), dim=-1)
    return blocks.flatten(-2).numpy()


class CpuExpertLayer:
    """One MoE layer's experts in host memory (the C++ store), and its decode step."""

    def __init__(self, up_type: str, down_type: str, experts: int, latent: int, hidden: int, clamp: float,
                 device: torch.device | None = None, top_k: int = 16):
        start()
        self.lib = _library()
        self.latent, self.hidden, self.experts = latent, hidden, experts
        self.id = self.lib.seventy_cpu_experts_add_layer(TYPE_IDS[up_type], TYPE_IDS[down_type], experts, latent,
                                                         hidden, float(clamp))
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

    def load(self, e: int, up_rows: np.ndarray, down_rows: np.ndarray) -> None:
        """Copy expert e from its GGUF rows: up uint8 [hidden, bytes], down uint8 [latent, bytes]."""
        up_rows = np.ascontiguousarray(up_rows)
        down_rows = np.ascontiguousarray(down_rows)
        self.lib.seventy_cpu_experts_load(self.id, e, up_rows.ctypes.data, down_rows.ctypes.data)
        self.held.append(e)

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
        lat_h, ids_h, w_h = lat[: t * self.latent].view(t, self.latent), ids[: t * k].view(t, k), wts[: t * k].view(t, k)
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
    return _cudart


def reference(up: torch.Tensor, down: torch.Tensor, latent: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
              clamp: float, held: set[int]) -> torch.Tensor:
    """FP32 reference of CpuExpertLayer.run on dequantized weights: up FP32 [experts, hidden, latent], down FP32
    [experts, latent, hidden]."""
    t, k = ids.shape
    y = torch.zeros(t, latent.shape[1])
    x = latent.float()
    for i in range(t):
        for j in range(k):
            e = int(ids[i, j])
            if e not in held:
                continue
            h = up[e] @ x[i]
            if clamp > 0:
                h = clamp * torch.tanh(h / clamp)
            h = torch.relu(h) ** 2
            y[i] += float(weights[i, j]) * (down[e] @ h)
    return y
