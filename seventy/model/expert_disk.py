"""Expert disk tier (--expert-disk): offloaded experts that host memory does not keep stay in the model files and are
read as the router picks them.

With --expert-offload, a share of each layer's routed experts leaves GPU memory (moe.MoE._offload_gguf). Without the
disk tier all of them are in pinned host memory (the host banks). With --expert-disk D, a layer keeps only
hosted - round(hosted x D) of its offloaded experts in host memory (its host cache, least recently used out), and
the host banks of all layers are one pinned staging bank that holds one layer's offloaded experts. Before the plan of
a decode step (moe.MoE._route_plan) or the bank copy of a prompt step (moe.PrefillStage), a host function on the
stream writes the experts that the step needs into the staging bank: from the host cache, or read from the model
files and converted to the layout of the host banks (csrc/expert_disk.cu, the same bytes as the GPU repack at load).
The GPU kernels then read the same bytes through the same pointer tables as with all offloaded experts in host
memory: the replies are the same bit for bit; decoding is slower by the reads.

The model files are read with O_DIRECT (no page cache): host memory holds only the host cache and the staging bank.
Nothing is written to the disk.
"""

from __future__ import annotations

import ctypes
import os
import weakref

import numpy as np
import torch

from .. import memory, pinned

KINDS = {"zero": 0, "raw": 1, "Q4_KT": 2, "Q5_KT": 3, "Q6_KT": 4, "planar": 5, "iq_tile": 6, "nvfp4_codes": 7,
         "nvfp4_scales": 8, "mxfp4_scales": 9, "mxfp8_fp16": 10, "nvfp4_blocks": 11, "nvfp4_block_scales": 12,
         "mxfp4_blocks": 13, "mxfp4_block_scales": 14}
"""Transform kinds of csrc/expert_disk.cu by the type a host bank holds."""

DESC = 16
"""int64 values per array descriptor."""

THREADS = memory.EXPERT_DISK_THREADS
"""Reads in parallel (memory.EXPERT_DISK_THREADS)."""

AHEAD = memory.EXPERT_DISK_AHEAD
"""Decode steps also read the next disk layer's predicted experts (its router on this layer's input) into its host
cache, in the same parallel batch as this layer's reads (more reads in flight; the replies do not change). A layer
then has at least top k host cache slots (slots), also with all of its offloaded experts on disk."""

DIRECT = os.environ.get("SEVENTY_EXPERT_DISK_DIRECT", "1") != "0"
"""Read the model files with O_DIRECT (no page cache); 0: buffered reads that drop their pages after each read."""


def _iq_ranges(raw: str) -> tuple[int, list[int]]:
    """(bytes per block, the byte ranges of the 8-row tiles of i-quant type raw) as the IQ_TILE transform of
    csrc/expert_disk.cu reads them: per range of each plane of ops.kernels.GGUF_IQ_PLANES, start | z << 16 | u << 32,
    with bit 48 for a lane plane and bit 49 for the first range of a plane."""
    from ..ops import kernels

    block, planes = kernels.GGUF_IQ_PLANES[raw]
    ranges = []
    for plane, spans in planes:
        for i, span in enumerate(spans):
            start, z, u = span if plane == "lane" else (*span, 0)
            ranges.append(start | z << 16 | u << 32 | (plane == "lane") << 48 | (i == 0) << 49)
    return block, ranges


def gguf_desc(loaded: str, raw: str, rows: int, width: int, file: int = -1, offset0: int = 0) -> list[int]:
    """The descriptor of one host array of GGUF experts: loaded is the type in the host bank (the raw GGUF type raw,
    or its tiled or planar type of ops.kernels), rows the rows per expert, width the raw bytes per row, file the index
    of the model file and offset0 the file offset of the rank's first expert."""
    from ..ops import kernels

    desc = [0] * DESC
    planes: tuple = ()
    if loaded in kernels.GGUF_TILED.values():
        kind, size = KINDS[loaded], rows * width
    elif loaded in kernels.GGUF_PLANAR.values():
        block, planes = kernels.GGUF_PLANES[raw]
        out = width // block * sum(z - a for a, z in planes)
        kind, size = KINDS["planar"], rows * (out + -out % 16)
        desc[4], desc[5] = block, len(planes)
    elif loaded in kernels.GGUF_IQ_TILED.values():
        block, ranges = _iq_ranges(raw)
        kind, size = KINDS["iq_tile"], rows * width
        desc[4], desc[5] = block, len(ranges)
        desc[6 : 6 + len(ranges)] = ranges
    elif loaded == raw:
        kind, size = KINDS["raw"], rows * width
    else:
        raise ValueError(f"the disk tier has no layout for {raw} experts loaded as {loaded}")
    desc[0], desc[1], desc[2], desc[3] = kind, size, rows, width
    for p, (a, z) in enumerate(planes):
        desc[6 + 2 * p], desc[7 + 2 * p] = a, z
    desc[14], desc[15] = file, offset0
    return desc


def gguf_tensor_desc(t, loaded: str, e0: int, file_index) -> list[int]:
    """gguf_desc of a GGUF tensor of routed experts t (gguf.Tensor, dims [k, n, experts], mapped from its file) for
    the rank whose first expert is e0, loaded as type loaded; file_index(path) gives the index of its file."""
    rows, width = t.data.shape[0] // t.dims[2], t.data.shape[1]
    path, offset = file_span(t.data)
    return gguf_desc(loaded, t.type, rows, width, file_index(path), offset + e0 * rows * width)


def nvfp4_desc(part: str, rows: int, k: int, group: int = 16, file: int = -1, offset0: int = 0) -> list[int]:
    """The descriptor of one host array of NVFP4 experts after ExpertStack.to_gemm: part "codes" (wpk, from rows of
    k / 2 code bytes), "scales" (wsc, from rows of k / 16 E4M3 bytes; group 32 keeps one scale byte per 32 values,
    as scale_group 32) or "mxfp4_scales" (wsc of MXFP4 experts in NVFP4 form, from their rows of k / 32 UE8M0 bytes
    and then their code rows: mxfp4.nvfp4_scales), rows the rows per expert (padded to whole 32-row tiles)."""
    desc = [0] * DESC
    tiles = -(-rows // 32)
    if part == "codes":
        desc[0], desc[1], desc[3] = KINDS["nvfp4_codes"], tiles * 32 * k // 2, k // 2
    elif part == "mxfp4_scales":
        desc[0], desc[1], desc[3] = KINDS["mxfp4_scales"], tiles * (k // 64) * 32 * 2, k // 32
    else:
        desc[0], desc[1], desc[3] = KINDS["nvfp4_scales"], tiles * (k // 64) * 32 * (4 if group == 16 else 2), k // 16
        desc[4] = group
    desc[2], desc[14], desc[15] = rows, file, offset0
    return desc


def mxfp8_desc(rows: int, k: int, alternate: bool = False, file: int = -1, offset0: int = 0) -> list[int]:
    """The descriptor of one host array of MXFP8 experts kept as FP16 values (the 16-bit stacks of ExpertStack.to_bank):
    rows rows of k values per expert, from their rows of k E4M3 bytes and then their rows of k / 32 UE8M0 exponents
    (two sources). alternate: the source rows alternate gate and up rows, and the array holds the gate rows first."""
    desc = [0] * DESC
    desc[0], desc[1], desc[2], desc[3], desc[4] = KINDS["mxfp8_fp16"], rows * k * 2, rows, k, int(alternate)
    desc[14], desc[15] = file, offset0
    return desc


def block_descs(fmt: str, rows: int, width: int, alternate: bool = False, file: int = -1, offset0: int = 0
                ) -> list[list[int]]:
    """The descriptors of the two host arrays (wpk, wsc of ExpertStack.to_gemm) of GGUF NVFP4 experts (fmt "NVFP4",
    gguf.nvfp4_blocks_to_modelopt) or of ggml MXFP4 experts in their NVFP4 form (fmt "MXFP4", mxfp4.from_ggml and
    mxfp4.nvfp4_scales, scale group 32): rows rows of width block bytes per expert at offset0 + expert x rows x width
    of file. The first array reads each expert's blocks once for both (SHARED READ). alternate: the rows of the file
    are the gate rows and then the up rows, and the host arrays alternate them (Inkling 2)."""
    nv = fmt == "NVFP4"
    size, values = (36, 64) if nv else (17, 32)
    if width % size:
        raise ValueError(f"{fmt} rows of {width} bytes are not whole blocks of {size}")
    k = width // size * values
    tiles = -(-rows // 32)
    out = []
    for part, nbytes in (("blocks", tiles * 32 * k // 2), ("block_scales", tiles * (k // 64) * 32 * (4 if nv else 2))):
        desc = [0] * DESC
        desc[0], desc[1], desc[2], desc[3] = KINDS[f"{fmt.lower()}_{part}"], nbytes, rows, width
        desc[4], desc[5] = int(alternate), int(part == "blocks")
        desc[14], desc[15] = file, offset0
        out.append(desc)
    return out


def zero_desc(size: int) -> list[int]:
    """The descriptor of an array of size zero bytes per expert (the GGUF pad array)."""
    desc = [0] * DESC
    desc[0], desc[1], desc[14] = KINDS["zero"], size, -1
    return desc


def transform(desc: list[int], raw: np.ndarray) -> np.ndarray:
    """The host-bank bytes of one expert from its raw bytes (seventy_expert_disk_transform)."""
    from ..ops import kernels

    src = np.ascontiguousarray(raw, dtype=np.uint8)
    out = np.empty(desc[1], dtype=np.uint8)
    d = (ctypes.c_int64 * DESC)(*desc)
    kernels.check("expert_disk_transform", kernels.lib().seventy_expert_disk_transform(d, src.ctypes.data,
                                                                                         out.ctypes.data))
    return out


def file_span(a: np.ndarray) -> tuple[str, int]:
    """(path, file offset) of the first byte of an array that is a mapping of a file (/proc/self/maps)."""
    addr = a.ctypes.data
    with open("/proc/self/maps") as f:
        for line in f:
            parts = line.split(maxsplit=5)
            lo, hi = (int(x, 16) for x in parts[0].split("-"))
            if lo <= addr < hi and len(parts) == 6 and parts[5].startswith("/"):
                return parts[5].rstrip("\n"), int(parts[2], 16) + addr - lo
    raise ValueError("the expert data is not in a mapped file")


class _Layer:
    """One layer of the disk tier: the MoE module, its index in the C tier, its host index (local expert -> row of
    the host banks, -1 on the GPU), its 4 array descriptors and host-bank shapes, and its host cache slots."""

    def __init__(self, module, index: int, host_index: list[int], descs: list[list[int]], shapes: list[tuple],
                 slots: int):
        self.module, self.index, self.host_index, self.descs, self.shapes = module, index, host_index, descs, shapes
        self.slots = slots
        self.hosted = sum(1 for h in host_index if h >= 0)


class ExpertDisk:
    """The disk tier of one rank: the C tier (csrc/expert_disk.cu) with the model files and the layers (their host
    caches filled at load), and after finish() the pinned staging bank (4 arrays) that is every disk layer's host
    banks. A failed read stops the engine before it uses the step (check() on rank 0; exit_on_failure on the ranks of
    tensor-parallel workers ends their process with the reason)."""

    def __init__(self, share: float, device, threads: int = THREADS, direct: bool = DIRECT, pin: bool | None = None,
                 exit_on_failure: bool = False):
        from ..ops import kernels

        self.share, self.device, self.threads, self.direct = share, torch.device(device), threads, direct
        self.pin = self.device.type == "cuda" if pin is None else pin
        self.paths: list[str] = []
        self.layers: list[_Layer] = []
        self.staging: list[torch.Tensor] | None = None
        self.ids_host: torch.Tensor | None = None
        self.slot_host: torch.Tensor | None = None
        self._old: list = []
        self.handle = kernels.lib().seventy_expert_disk_new(threads, int(direct), int(exit_on_failure))
        if not self.handle:
            raise RuntimeError("the expert disk tier could not start")
        self._free = weakref.finalize(self, kernels.lib().seventy_expert_disk_free, self.handle)

    def file(self, path: str) -> int:
        """The index of a model file (opened on first use)."""
        from ..ops import kernels

        if path not in self.paths:
            with open(path, "rb"):
                pass
            if kernels.lib().seventy_expert_disk_file(self.handle, path.encode()) != len(self.paths):
                raise RuntimeError(f"the expert disk tier cannot open {path}")
            self.paths.append(path)
        return self.paths.index(path)

    def slots(self, hosted: int, top_k: int = 0) -> int:
        """Host cache slots of a layer with `hosted` offloaded experts: the ones that the share does not move to disk;
        with AHEAD at least top_k (the reads ahead go into the host cache)."""
        kept = hosted - int(round(hosted * self.share))
        return max(kept, min(hosted, top_k)) if AHEAD else kept

    def add_layer(self, module, host_index: list[int], descs: list[list[int]], shapes: list[tuple],
                  cached: list[tuple[int, list[torch.Tensor]]],
                  sources: dict[int, list[tuple[int, int, list[int]]]] | None = None) -> _Layer:
        """Register a layer: host_index per local expert, the 4 array descriptors (file indices from file()) and
        host-bank shapes per expert; cached: (local expert, its 4 host-bank arrays on the CPU) to put into the host
        cache, most used first (as many as there are slots: the least used of them leaves the cache first).
        sources: for an array whose expert rows come from separate tensors (as the gate and up rows of NVFP4
        checkpoint experts), {array: [(rows, [(file index, file offset) of each local expert]), ...]} in row order,
        or (rows, width, [...]) for a source of another width than the array's (the code rows of MXFP4_SCALES)
        (seventy_expert_disk_sources)."""
        from ..ops import kernels

        hosted = sum(1 for h in host_index if h >= 0)
        layer = _Layer(module, len(self.layers), list(host_index), descs, shapes,
                       self.slots(hosted, getattr(module, "top_k", 0)))
        hi = (ctypes.c_int32 * len(host_index))(*host_index)
        desc = (ctypes.c_int64 * (4 * DESC))(*[v for d in descs for v in d])
        if kernels.lib().seventy_expert_disk_layer(self.handle, len(host_index), hi, desc, layer.slots) != layer.index:
            raise RuntimeError("the expert disk tier refused a layer (its sizes, files or host memory)")
        self.layers.append(layer)
        for array, parts in (sources or {}).items():
            parts = [(p[0], descs[array][3], p[1]) if len(p) == 2 else p for p in parts]
            files = (ctypes.c_int * (len(parts) * len(host_index)))(*[f for _, _, at in parts for f, _ in at])
            rows = (ctypes.c_int64 * len(parts))(*[r for r, _, _ in parts])
            widths = (ctypes.c_int64 * len(parts))(*[w for _, w, _ in parts])
            offsets = (ctypes.c_int64 * (len(parts) * len(host_index)))(*[o for _, _, at in parts for _, o in at])
            kernels.check("expert_disk_sources", kernels.lib().seventy_expert_disk_sources(
                self.handle, layer.index, array, len(parts), files, rows, widths, offsets))
        for e, arrays in reversed(cached[: layer.slots]):
            data = [a.contiguous().view(torch.uint8) for a in arrays]
            src = (ctypes.c_uint64 * 4)(*[d.data_ptr() for d in data])
            kernels.check("expert_disk_put", kernels.lib().seventy_expert_disk_put(self.handle, layer.index, e, src))
        return layer

    def finish(self) -> None:
        """Give the C tier its staging bank: per array the largest layer's offloaded experts."""
        from ..ops import kernels

        sizes = [max(layer.hosted * layer.descs[a][1] for layer in self.layers) for a in range(4)]
        self.staging = [self._host(max(s, 16)) for s in sizes]
        ptrs = (ctypes.c_uint64 * 4)(*[s.data_ptr() for s in self.staging])
        nbytes = (ctypes.c_int64 * 4)(*[s.numel() for s in self.staging])
        kernels.check("expert_disk_staging", kernels.lib().seventy_expert_disk_staging(self.handle, ptrs, nbytes))
        self.ids_host = self._host(65536 * 4).view(torch.int32)
        self.ahead_host = self._host(4096 * 4).view(torch.int32)
        widest = max(len(layer.host_index) for layer in self.layers)
        self.slot_host = self._host(widest * 4).view(torch.int32)
        self.ahead_slot_host = self._host(widest * 4).view(torch.int32)

    def _host(self, size: int) -> torch.Tensor:
        """size bytes of host memory at a page boundary: pinned (pinned.empty) for a GPU rank, else plain."""
        if self.pin:
            return pinned.empty(size)
        buf = torch.empty(size + pinned.ALIGN, dtype=torch.uint8)
        start = -buf.data_ptr() % pinned.ALIGN
        return buf[start : start + size]

    def host_views(self, layer: _Layer) -> list[torch.Tensor]:
        """The layer's host banks: views of the staging bank, [hosted, *shape] per array."""
        return [self.staging[a][: layer.hosted * layer.descs[a][1]].view(layer.hosted, *layer.shapes[a])
                for a in range(4)]

    def fill(self, layer: _Layer, ids, slot_of=None, ahead: tuple | None = None) -> None:
        """Write the needed experts of the global expert ids (int sequence) into the staging bank now (decode rule
        with slot_of, an int sequence per local expert; prompt-step rule without). ahead: (another layer, its
        predicted global ids, its slot_of or None): those that it has in neither its GPU slots nor its host cache are
        read into its host cache in the same batch."""
        from ..ops import kernels

        arr = lambda v: None if v is None else np.ascontiguousarray(np.asarray(v, dtype=np.int32))
        ptr = lambda a: None if a is None else a.ctypes.data
        ids, so = arr(ids), arr(slot_of)
        nxt, pred, nso = (ahead[0], arr(ahead[1]), arr(ahead[2])) if ahead else (None, None, None)
        rc = kernels.lib().seventy_expert_disk_fill(self.handle, layer.index, ids.ctypes.data, ids.size,
                                                    layer.module.e0, ptr(so), nxt.index if nxt else -1, ptr(pred),
                                                    pred.size if pred is not None else 0, ptr(nso))
        self.check()
        kernels.check("expert_disk_fill", rc)

    def stage(self, layer: _Layer, ids: torch.Tensor, slot_of: torch.Tensor | None,
              ahead: tuple | None = None) -> None:
        """Enqueue on the current stream the copy of ids (int32 global expert ids on the GPU; slot_of: the expert
        cache's slots for the decode rule) and the host function that writes the needed experts into the staging
        bank (seventy_expert_disk_stage). ahead: (the next layer, its predicted ids int32 on the GPU, its slot_of or
        None), as fill. Capturable in a CUDA graph."""
        from ..ops import kernels

        nxt, pred, nso = ahead if ahead else (None, None, None)
        if pred is not None and (pred.numel() > self.ahead_host.numel() or pred.dtype != torch.int32
                                 or not pred.is_contiguous()):
            raise ValueError(f"the predicted expert ids of the disk tier must be contiguous int32, at most "
                             f"{self.ahead_host.numel()}")
        pairs = ids.numel()
        if pairs > self.ids_host.numel():
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("the expert disk tier's id buffer is too small for a captured step")
            self._old.append(self.ids_host)
            self.ids_host = self._host(pairs * 4).view(torch.int32)
        if ids.dtype != torch.int32 or not ids.is_contiguous():
            raise ValueError("the expert ids of the disk tier must be contiguous int32")
        stream = torch.cuda.current_stream(ids.device).cuda_stream
        kernels.check("expert_disk_stage", kernels.lib().seventy_expert_disk_stage(
            self.handle, layer.index, ids.data_ptr(), self.ids_host.data_ptr(), pairs, layer.module.e0,
            None if slot_of is None else slot_of.data_ptr(), self.slot_host.data_ptr(),
            nxt.index if nxt is not None else -1, pred.data_ptr() if pred is not None else None,
            self.ahead_host.data_ptr(), pred.numel() if pred is not None else 0,
            nso.data_ptr() if nso is not None else None, self.ahead_slot_host.data_ptr(), stream))

    def check(self) -> None:
        """Raise the reason of a failed read (the step's experts are then not the model's)."""
        from ..ops import kernels

        buf = ctypes.create_string_buffer(512)
        if kernels.lib().seventy_expert_disk_failed(self.handle, buf, 512):
            raise RuntimeError(f"seventy: the expert disk tier failed: {buf.value.decode(errors='replace')}")

    def stats(self) -> dict:
        """Host cache hits, misses (experts read from the files for a step), bytes read, read seconds, filled steps,
        experts read ahead (predicted for the next layer) and of them the ones that a step then used."""
        from ..ops import kernels

        out = (ctypes.c_int64 * 7)()
        kernels.lib().seventy_expert_disk_stats(self.handle, out)
        return {"hits": out[0], "misses": out[1], "bytes": out[2], "read_s": out[3] / 1e9, "steps": out[4],
                "ahead": out[5], "ahead_used": out[6]}

    def jobs(self) -> int:
        """The host-function jobs that the tier keeps: one per distinct stage of a captured CUDA graph (an eager
        stage's job ends with its host function)."""
        from ..ops import kernels

        return int(kernels.lib().seventy_expert_disk_jobs(self.handle))

    def cached(self, layer: _Layer) -> list[int]:
        """The host cache slot of each local expert of the layer (-1: not in host memory)."""
        from ..ops import kernels

        out = (ctypes.c_int32 * len(layer.host_index))()
        kernels.check("expert_disk_cached", kernels.lib().seventy_expert_disk_cached(self.handle, layer.index, out))
        return list(out)

    def close(self) -> None:
        """Free the C tier (its host caches and file handles)."""
        self._free()
        self.handle = None
