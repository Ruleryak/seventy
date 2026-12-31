"""Linear layers, built from one or more checkpoint modules and sliced for tensor parallel at load."""

from __future__ import annotations

import contextlib
import os

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .. import nvfp4, ops
from ..checkpoint import Checkpoint
from ..nvfp4 import GemmWeight, Nvfp4Weight
from ..ops import kernels
from ..ops import latent_moe as block_ops
from ..upload import to_device

SMALL_BATCH = 64
GGUF_COLS = 8
GGUF_ROWS = 32
GGUF_Q8_ROWS = 64
GGUF_STEP_ROWS = 128
"""GGUF weights: up to GGUF_ROWS rows of x in one launch of the exact tensor-core kernel (csrc/gguf_gemv.cu) per
part; rows that kernel does not take (reported, INT8_PATH) on llama.cpp's int8 product (csrc/gguf_mmvq.cu: the
activations in Q8_1 blocks, GGUF_COLS rows per launch). Up to GGUF_STEP_ROWS rows (a verify step of several
sequences) take the same kernels GGUF_ROWS rows at a time (GGUF_Q8_ROWS when every part of the projection is Q8_0 in
tiles, and 64 when every part is Q2_0P (kernels.gguf_dense_rows): one launch reads the weight once for up to 64 rows);
more rows (prefill) dequantize the weight to FP16 for cuBLAS."""
ACTIVE_LORA: dict = {}
"""The low-rank terms of the layer visit that runs now (a looped model, seventy/model/loop.py): id(Linear) ->
LoraGroup. Linear.__call__ adds them to its output."""


class LoraHook:
    """The multi-adapter LoRA runtime of the step that runs now (seventy.lora_runtime.LoraRuntime), or None: then
    Linear.__call__ adds no LoRA term and launches nothing (the plain CUDA graphs)."""

    runtime = None


LORA_HOOK = LoraHook()
GGUF_INT8 = os.environ.get("SEVENTY_GGUF_INT8", "0") == "1"
"""With SEVENTY_GGUF_INT8=1 (engine option --gguf-int8), dense GGUF products of up to 8 rows of x take the int8 configs
of kernels.GGUF_INT8_DENSE_TABLE where they measured faster (the plan of one slot, kernels.gguf_row_plan); the other
dense products stay exact."""
GGUF_TILE_ROWS = 4096
"""Dense Q4_K, Q5_K and Q6_K weights (kernels.GGUF_TILED) with whole 32-row tiles load as tiles for the tiled
kernel, this many rows at a time (a multiple of 32)."""
INT8_PATH = "their products use llama.cpp's int8 kernel, which rounds the activations to 8 bits"
"""The path of GGUF weights that the exact kernel does not take (kernels.gguf_exact)."""
DENSE_Q8 = os.environ.get("SEVENTY_DENSE_Q8", "0") == "1"
"""With SEVENTY_DENSE_Q8=1 (engine option --dense-q8), the dense FP16 and BF16 projections on the GPU become Q8_0
blocks when they load (one FP16 scale per 32 values, as GGUF's Q8_0), in the tiles of the Q8_0 kernel: half the
memory and half the bytes that decoding reads; lossy (about as exact as a GGUF Q8_0 checkpoint)."""
MXFP8_ROWS = os.environ.get("SEVENTY_MXFP8_ROWS", "0") == "1"
"""MXFP8 modules (E4M3 values with a power-of-two scale per 32 inputs: Flash-Next's attention, Gated DeltaNet and
shared experts) keep their block scales for the FP8 block GEMM (latent_moe.Fp8BlockWeight: exact). With
SEVENTY_MXFP8_ROWS=1 they become FP8 with one scale per row for the per-row FP8 GEMM (Checkpoint.mxfp8_rows: lossy,
each block's values move by its exponent below the row's largest, which rounds the smallest values to E4M3
subnormals)."""


PARALLEL_PARTS = os.environ.get("SEVENTY_PARALLEL_PARTS", "1") == "1"
"""The parts of a GGUF Linear (as a Gated DeltaNet layer's in_proj) run side by side on side streams in decode steps
(SEVENTY_PARALLEL_PARTS)."""
PARALLEL_ROWS = 16
_SIDE: dict = {}


def device_index(device) -> int:
    """The index of a CUDA device; a device without an index ("cuda") is the current device."""
    index = torch.device(device).index
    return torch.cuda.current_device() if index is None else index


def side_stream(device, i: int = 0) -> "torch.cuda.Stream":
    """Side stream i of a CUDA device (made on first use); "cuda" and "cuda:N" of the current device N give the same
    stream."""
    key = (device_index(device), i)
    if key not in _SIDE:
        _SIDE[key] = torch.cuda.Stream(device=device)
    return _SIDE[key]


@dataclass(frozen=True)
class Source:
    """Rows of one checkpoint module that go into a linear layer, in order. None means all rows. name: the module
    name that LoRA adapter terms use for these rows (row_map), when it is not the checkpoint's name module."""

    module: str
    rows: tuple[tuple[int, int], ...] | None = None
    name: str | None = None


def source_rows(ckpt: Checkpoint, sources: list[Source]) -> tuple[list[tuple[str, int, int, int]], dict[str, int]]:
    """(row_map, module_rows) of a product that stacks the row ranges of sources: per source range (module, first
    row, end row, offset in the output), where module is Source.name, else the checkpoint module; the rows of each
    source module's whole weight under that name (the shape that a LoRA adapter's B must have; a module whose rows
    the checkpoint does not give is left out when the source names its rows)."""
    row_map: list[tuple[str, int, int, int]] = []
    module_rows: dict[str, int] = {}
    off = 0
    for s in sources:
        name = s.name or s.module
        if not s.rows:
            module_rows[name] = ckpt.out_rows(s.module)
        else:
            with contextlib.suppress(KeyError, AttributeError, ValueError):
                module_rows[name] = ckpt.out_rows(s.module)
        for r0, r1 in s.rows or ((0, module_rows[name]),):
            row_map.append((name, r0, r1, off))
            off += r1 - r0
    return row_map, module_rows


class LoraSite:
    """The checkpoint rows of a product that does not run through Linear (row_map, module_rows and cols as Linear
    has them), so that LoRA adapters add terms to it (seventy.lora_runtime.LoraRuntime): the product's caller runs
    LORA_HOOK.runtime.begin(site, x) and finish(token, y) around it, as Linear.__call__ does. An empty row_map takes
    no term. side: the product can run on a side stream beside other hooked products (the runtime then keeps side
    workspaces, LoraRuntime.side)."""

    kind = "linear"
    """The kind of LoRA term that the site takes (lora.Term.kind): "linear" (a decoder projection), "router" (FP32
    router or gate logits of a MoE layer, before its top k), "embedding" (the token rows of the step:
    LoraRuntime.embed_terms) or "head" (this rank's span of the logits: LoraRuntime.head_terms)."""
    vocab = None
    """An embedding site: the tokens of the table (the columns of an adapter's A)."""

    def __init__(self, ckpt: Checkpoint | None = None, sources: list[Source] | None = None,
                 cols: tuple[int, int] | None = None, side: bool = False):
        self.cols = cols
        self.side = side
        self.row_map, self.module_rows = source_rows(ckpt, sources) if sources else ([], {})

    @classmethod
    def term(cls, name: str, rows: tuple[int, int], whole: int, kind: str, vocab: int | None = None) -> "LoraSite":
        """The site of the rows rows[0] .. rows[1] - 1 of a module outside the decoder Linears: name is the module's
        name in the adapters' terms (lora.Term.module; with the text prefix for modules below it), whole the rows of
        its whole weight (the rows that an adapter's B must have), kind as LoraSite.kind, vocab the tokens of an
        embedding table."""
        site = cls()
        site.row_map, site.module_rows = [(name, rows[0], rows[1], 0)], {name: whole}
        site.kind, site.vocab = kind, vocab
        return site

    def takes_terms(self) -> bool:
        """Whether the step that runs now has adapter rows (LORA_HOOK) and a loaded adapter has terms on this site."""
        runtime = LORA_HOOK.runtime
        return runtime is not None and bool(self.row_map) and runtime.takes(self)

    def add_terms(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """y (the product of the input x) plus the LoRA terms of the step's adapters on this site (LORA_HOOK); y as it
        is without them. Returns y."""
        runtime = LORA_HOOK.runtime
        token = runtime.begin(self, x) if runtime is not None and self.row_map else None
        if token is not None:
            runtime.finish(token, y)
        return y


class HadamardInput:
    """The rotation of the input of GGUF weights that hold a Hadamard rotation (gguf.Rotation, prism.hadamard), on the
    device of the weights: x -> H (D x) (kernels.hadamard_rows); with after, D (H x), the latent rows of a token
    embedding table. grouped: the rotation of a Gated DeltaNet output projection reads the value heads in the grouped
    order."""

    def __init__(self, rot, device, after: bool = False):
        import numpy as np

        self.block, self.grouped, self.after = rot.block, rot.grouped, after
        self.signs = None if rot.signs is None else to_device(torch.from_numpy(rot.signs.astype(np.float16)), device)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return kernels.hadamard_rows(x, self.block, self.signs, after=self.after)


class Linear:
    """y = x W^T, where W stacks the row ranges of all sources (so fused projections are one product). row_map: per
    source range (module, first row, end row, offset in y); module_rows: the rows of each source module's whole weight
    (the shape that a LoRA adapter's B must have).

    cols restricts W to an input column range (the shard of a row-parallel layer). NVFP4 weights stay packed;
    on the GPU, batches of up to SMALL_BATCH rows use the fused NVFP4 GEMM kernel, and larger batches (prefill)
    dequantize the weight to FP16 and use cuBLAS. Row-major FP16 weights (dense) take kernels.dense_rows for steps of
    1 to kernels.DENSE_ROWS rows (in the row-invariant mode up to kernels.ROW_INVARIANT_ROWS rows in launches of that
    many: kernels.dense_rows_parts), whose sums follow k alone, so a decode step and a speculative verify step give a
    row the same bits; cuBLAS above. On the CPU (reference runs) the weight is dequantized at each call.
    quantize rounds dense modules to NVFP4 on the GPU (lossy: for drafters), one global scale per source row range.
    Dense FP16 modules of checkpoints that ask for it (pack_dense: GGUF, whose dense tensors arrive dequantized) are
    kept packed for the dense GEMM kernel, which batches of up to 4 x SMALL_BATCH rows use (in parts of SMALL_BATCH)
    instead of cuBLAS; prefill unpacks them. Block-quantized GGUF weights stay in their blocks (GGUFCheckpoint.
    gguf_part) for the int8 kernel; prefill dequantizes them to FP16. GGUF NVFP4 blocks become NVFP4 weights as stored
    (nvfp4.from_gguf_blocks), also with quantize: a weight of NVFP4 blocks only takes the NVFP4 path above, NVFP4
    blocks beside other GGUF types are a part of their own on the NVFP4 GEMM.
    """

    rot_input: HadamardInput | None = None
    """The rotation of the input of weights kept in GGUF blocks that hold a Hadamard rotation (None: no rotation)."""

    def __init__(
        self,
        ckpt: Checkpoint,
        sources: list[Source],
        dtype: torch.dtype,
        device: torch.device | str,
        cols: tuple[int, int] | None = None,
        keep_dense: bool = False,
        quantize: bool = False,
    ):
        self.dtype = dtype
        self.cols = cols
        self.row_map, self.module_rows = source_rows(ckpt, sources)
        self.parts: list[Nvfp4Weight] = []
        self.dense: torch.Tensor | None = None
        self.packed = None
        self.gemm: GemmWeight | None = None
        quantized = [ckpt.is_nvfp4(s.module) for s in sources]
        if any(quantized) and not all(quantized):
            raise ValueError(f"cannot fuse quantized and dense modules: {[s.module for s in sources]}")
        self.fp8 = self.fp8_tail = self.block = None
        self.gguf: list[tuple[torch.Tensor, str, int]] | None = None
        self.gguf_native = False
        on_gpu = torch.device(device).type == "cuda" and dtype == torch.float16 and not keep_dense and not quantize
        if on_gpu and hasattr(ckpt, "gguf_part") and self._gguf(ckpt, sources, device, cols):
            self.out_features = (self.gemm.n if self.gguf is None
                                 else sum(_part_rows(w) for w, _, _ in self.gguf))
            return
        if (not quantized[0] and on_gpu and self._fp8(ckpt, sources, device, cols)):
            head = self.fp8.n if self.fp8 is not None else self.block.n
            self.out_features = head + (self.fp8_tail.n if self.fp8_tail is not None else 0)
            return
        pieces = []
        stored = quantize and torch.device(device).type == "cuda" and dtype == torch.float16 and hasattr(
            ckpt, "gguf_part")
        for s in sources:
            n = ckpt.out_rows(s.module)
            for r in s.rows or ((0, n),):
                if quantized[0]:
                    self.parts.append(ckpt.nvfp4_part(s.module, rows=r, cols=cols).to(device))
                    continue
                rotated = stored and hasattr(ckpt, "rotation") and ckpt.rotation(s.module) is not None
                part = ckpt.gguf_part(s.module, rows=r, cols=cols) if stored and not rotated else None
                if part is not None and part[1] == "NVFP4":
                    pieces.append(nvfp4.from_gguf_blocks(torch.from_numpy(part[0]), device=device))
                    self.gguf_native = True
                else:
                    pieces.append(ckpt.linear_part(s.module, rows=r, cols=cols))
        if pieces and quantize and torch.device(device).type == "cuda" and dtype == torch.float16 \
                and pieces[0].shape[1] % 64 == 0:
            self.gemm = nvfp4.pack_for_gemm([p if isinstance(p, Nvfp4Weight)
                                             else nvfp4.quantize(to_device(_to_dtype(p, dtype), device))
                                             for p in pieces])
        elif pieces:
            self.dense = to_device(_to_dtype(torch.cat(pieces), dtype), device)
            if DENSE_Q8 and on_gpu and self._q8(self.dense):
                self.dense = None
                return
            if (getattr(ckpt, "pack_dense", False) and self.dense.is_cuda and dtype == torch.float16
                    and self.dense.shape[1] % 64 == 0):
                self.packed = kernels.DenseWeight(self.dense)
                self.dense = None
        elif keep_dense:
            self.dense = self._dequantize()
            self.parts = []
        elif self.parts[0].packed.is_cuda and dtype == torch.float16 and self.parts[0].shape[1] % 64 == 0:
            self.gemm = nvfp4.pack_for_gemm(self.parts)
            self.parts = []
        self.out_features = (self.dense.shape[0] if self.dense is not None else self.packed.n if self.packed is not None
                             else self.gemm.n if self.gemm is not None else sum(p.shape[0] for p in self.parts))

    def _q8(self, w: torch.Tensor) -> bool:
        """Keep the dense weight w (FP16 [n, k] on the GPU) as Q8_0 blocks in the tiles of the Q8_0 kernel (DENSE_Q8):
        per block of 32 values d = max |w| / 127 (FP16) and the values
        round(w / d). False, and nothing kept, when the shape does not fit the kernel."""
        n, k = w.shape
        if not (w.is_cuda and n % 32 == 0 and k % 64 == 0 and kernels.gguf_gemv_fits("Q8_0T", k)):
            return False
        blocks = w.float().view(n, k // 32, 32)
        d = blocks.abs().amax(-1, keepdim=True) / 127.0
        q = torch.where(d > 0, blocks / d, torch.zeros_like(blocks)).round().clamp(-127, 127).to(torch.int8)
        raw = torch.cat((d.half().view(torch.uint8), q.view(torch.uint8)), dim=-1).reshape(n, k // 32 * 34)
        self.gguf = [(kernels.gguf_tile(raw, k), "Q8_0T", k)]
        self.gguf_exact = [True]
        self.out_features = n
        return True

    def _gguf(self, ckpt, sources: list[Source], device, cols) -> bool:
        """Keep the weight in its GGUF blocks (GGUFCheckpoint.gguf_part): one part per run of source row ranges of the
        same type; a row range that is not block-quantized (such as the BF16 gate rows a and b of the Flash-Next Gated
        DeltaNet projection) is an FP16 part (type "F16"). NVFP4 blocks become an NVFP4 GemmWeight as stored (type
        "NVFP4", nvfp4.from_gguf_blocks); when that is the only part, it is self.gemm (the NVFP4 path) and self.gguf
        stays None. False, and nothing kept, when no part is block-quantized. Weights with a Hadamard rotation
        (GGUFCheckpoint.rotation) keep their blocks and the Linear rotates its input (rot_input); the other parts of
        such a projection are FP16 values of the rotated input (gguf.fold_rows)."""
        from ..ops.kernels import GGUF_TYPE_IDS

        rotations = [ckpt.rotation(s.module) if hasattr(ckpt, "rotation") else None for s in sources]
        rot = next((r for r in rotations if r is not None), None)
        if rot is not None and any(r is not None and not r.same(rot) for r in rotations):
            raise ValueError(f"{[s.module for s in sources]}: one projection reads inputs of different Hadamard "
                             f"rotations (prism.hadamard)")
        parts = []
        for s, own in zip(sources, rotations):
            n = ckpt.out_rows(s.module)
            for r in s.rows or ((0, n),):
                part = ckpt.gguf_part(s.module, rows=r, cols=cols)
                if (part is None or (part[1] not in GGUF_TYPE_IDS and part[1] != "NVFP4") or part[2] % 32
                        or (rot is not None and own is None)):
                    dense = ckpt.linear_part(s.module, rows=r, cols=cols)
                    if rot is not None:
                        from ..gguf import fold_rows

                        dense = torch.from_numpy(fold_rows(dense.float().numpy(), rot))
                    part = (dense, "F16", None)
                parts.append(part)
        if all(kind == "F16" for _, kind, _ in parts):
            return False
        self.gguf_native = True
        self.rot_input = HadamardInput(rot, device) if rot is not None else None
        merged: list[list] = []
        for data, kind, k in parts:
            if merged and merged[-1][1] == kind:
                merged[-1][0].append(data)
            else:
                merged.append([[data], kind, k])
        import numpy as np

        self.gguf = []
        for d, kind, k in merged:
            if kind == "F16":
                w = to_device(_to_dtype(torch.cat(d), torch.float16), device)
                if w.is_cuda and w.shape[1] % 64 == 0:
                    w = kernels.DenseWeight(w)
                self.gguf.append((w, kind, w.k if isinstance(w, kernels.DenseWeight) else w.shape[1]))
            elif kind == "NVFP4":
                self.gguf.append((nvfp4.pack_for_gemm([nvfp4.from_gguf_blocks(torch.from_numpy(x), device=device)
                                                       for x in d]), kind, k))
            else:
                w = to_device(torch.from_numpy(np.concatenate(d) if len(d) > 1 else d[0]), device)
                if (kind == "Q8_0" and w.is_cuda and w.shape[0] % 32 == 0
                        and kernels.gguf_gemv_fits("Q8_0T", k)):
                    w, kind = kernels.gguf_tile(w, k), "Q8_0T"
                elif (kind in kernels.GGUF_TILED and w.is_cuda and w.shape[0] % 32 == 0
                        and kernels.gguf_gemv_fits(kernels.GGUF_TILED[kind], k)):
                    for r in range(0, w.shape[0], GGUF_TILE_ROWS):
                        w[r : r + GGUF_TILE_ROWS] = kernels.gguf_tile_k(w[r : r + GGUF_TILE_ROWS], kind)
                    kind = kernels.GGUF_TILED[kind]
                elif kind in kernels.GGUF_PLANAR and w.is_cuda and kernels.gguf_gemv_fits(kind, k):
                    w, kind = kernels.gguf_planar(w, kind), kernels.GGUF_PLANAR[kind]
                self.gguf.append((w, kind, k))
        if len(self.gguf) == 1 and self.gguf[0][1] == "NVFP4":
            self.gemm, self.gguf = self.gguf[0][0], None
            return True
        self.gguf_exact = [kind not in ("F16", "NVFP4") and torch.device(device).type == "cuda"
                           and kernels.gguf_exact(kind, k, "dense weights", INT8_PATH) for _, kind, k in self.gguf]
        if GGUF_INT8 and any(kind not in ("F16", "NVFP4") and kernels.GGUF_INT8_DENSE_TABLE.get((kind, w.shape[0], k))
                             for w, kind, k in self.gguf):
            kernels.gguf_row_plan(1, torch.device(device))
        return True

    def _gguf_call(self, x: torch.Tensor, out: torch.Tensor | None) -> torch.Tensor:
        """x W^T for up to _gguf_rows() rows: each part on the exact kernel (one launch; with GGUF_INT8, the int8
        config of kernels.gguf_int8_dense_config for the rows of kernels.int8_tokens, in launches of up to 8 rows), on
        the int8 kernel (GGUF_COLS rows per launch; rows the exact kernel does not take), or an FP16 part on cuBLAS.
        With several parts and up to PARALLEL_ROWS rows on the GPU, the parts after the first run on side streams
        beside it (they write their own columns)."""
        x = x.contiguous()
        y = out if out is not None else torch.empty(x.shape[0], self.out_features, dtype=x.dtype, device=x.device)
        fork = PARALLEL_PARTS and x.is_cuda and len(self.gguf) > 1 and x.shape[0] <= PARALLEL_ROWS
        cur = torch.cuda.current_stream(x.device) if fork else None
        col, sides = 0, []
        for i, ((w, kind, k), exact) in enumerate(zip(self.gguf, self.gguf_exact)):
            if fork and i > 0:
                side = side_stream(x.device, i - 1)
                side.wait_stream(cur)
                sides.append(side)
                with torch.cuda.stream(side):
                    col = self._gguf_part(x, y, w, kind, k, exact, col)
            else:
                col = self._gguf_part(x, y, w, kind, k, exact, col)
        for side in sides:
            cur.wait_stream(side)
        return y

    @staticmethod
    def _gguf_part(x: torch.Tensor, y: torch.Tensor, w, kind: str, k: int, exact: bool, col: int) -> int:
        """One part of _gguf_call into its columns of y from col; returns the next part's first column."""
        if kind == "NVFP4":
            y[:, col : col + w.n] = kernels.nvfp4_gemm(x, w)
            return col + w.n
        if kind == "F16":
            rows = w.n if isinstance(w, kernels.DenseWeight) else w.shape[0]
            if isinstance(w, kernels.DenseWeight) and x.shape[0] <= 64:
                kernels.dense_gemm(x, w, out_fp32=False, out=y[:, col : col + rows])
            else:
                y[:, col : col + rows] = (kernels.dense_gemm(x, w, out_fp32=False) if isinstance(w, kernels.DenseWeight)
                                          else x @ w.T)
            return col + rows
        if exact:
            rows = kernels.int8_tokens(x.shape[0])
            int8 = kernels.gguf_int8_dense_config(kind, w.shape[0], k, rows) if GGUF_INT8 else 0
            if int8:
                for r in range(0, x.shape[0], kernels.GGUF_DENSE_ROWS[-1]):
                    part = x[r : r + kernels.GGUF_DENSE_ROWS[-1]]
                    plan = kernels.gguf_row_plan(part.shape[0], x.device)
                    kernels.gguf_gemv(part, w, kind, k, y[r : r + part.shape[0], col : col + w.shape[0]], plan,
                                      compact=3, int8=int8)
            else:
                kernels.gguf_gemv(x, w, kind, k, y[:, col : col + w.shape[0]])
        else:
            for r in range(0, x.shape[0], GGUF_COLS):
                q = kernels.gguf_q8_1(x[r : r + GGUF_COLS])
                kernels.gguf_mmvq(q, w, kind, k, y[r : r + q.shape[0], col : col + w.shape[0]])
        return col + w.shape[0]

    @classmethod
    def from_gguf(cls, w: torch.Tensor, kind: str, k: int) -> "Linear":
        """A Linear of one GGUF part w (uint8 [rows, bytes per row] on the GPU) on the exact kernel."""
        lin = cls.__new__(cls)
        lin.dtype, lin.parts, lin.dense, lin.packed, lin.gemm = torch.float16, [], None, None, None
        lin.cols, lin.row_map = None, []
        lin.fp8 = lin.fp8_tail = lin.block = None
        lin.gguf, lin.gguf_native = [(w, kind, k)], True
        lin.gguf_exact = [w.is_cuda and kernels.gguf_exact(kind, k, "dense weights", INT8_PATH)]
        lin.out_features = w.shape[0]
        return lin

    @classmethod
    def dense_q8(cls, w: torch.Tensor) -> "Linear | None":
        """A Linear of the dense weight w (FP16 [n, k] on the GPU) in Q8_0 blocks (_q8, for DENSE_Q8: the LM head of a
        checkpoint that keeps it in BF16), or None when its shape does not fit the kernel."""
        lin = cls.__new__(cls)
        lin.dtype, lin.parts, lin.dense, lin.packed, lin.gemm = torch.float16, [], None, None, None
        lin.cols, lin.row_map = None, []
        lin.fp8 = lin.fp8_tail = lin.block = None
        lin.gguf, lin.gguf_native = None, False
        return lin if lin._q8(w) else None

    def gguf_logits(self, x: torch.Tensor) -> torch.Tensor:
        """FP32 x W^T of a GGUF weight on the exact kernel, _gguf_rows() rows per launch (the LM head: its weight is
        never dequantized)."""
        x = x.contiguous() if self.rot_input is None else self.rot_input(x.contiguous())
        y = torch.empty(x.shape[0], self.out_features, dtype=torch.float32, device=x.device)
        step = self._gguf_rows()
        for r in range(0, x.shape[0], step):
            col = 0
            for w, kind, k in self.gguf:
                rows = _part_rows(w)
                part = y[r : r + step, col : col + rows]
                if kind == "F16":
                    dense = kernels.dense_unpack(w) if isinstance(w, kernels.DenseWeight) else w
                    part.copy_(x[r : r + step].float() @ dense.float().T)
                elif kind == "NVFP4":
                    part.copy_(kernels.nvfp4_gemm(x[r : r + step], w))
                else:
                    kernels.gguf_gemv(x[r : r + step], w, kind, k, part)
                col += rows
        return y

    def _fp8(self, ckpt: Checkpoint, sources: list[Source], device, cols) -> bool:
        """Keep FP8 modules as FP8 for an FP8 GEMM: the leading sources that store FP8 values form one weight, and
        dense sources after them a small FP16 tail (in the Gated DeltaNet projection, the gate rows b and a). FP8
        modules with one scale per tensor or per row take the per-row FP8 GEMM as stored (kernels.DenseWeightFP8);
        MXFP8 modules keep their block scales for the block GEMM (block_ops.Fp8BlockWeight, exact), or with
        SEVENTY_MXFP8_ROWS=1 one scale per row (MXFP8_ROWS: lossy). False, and nothing kept, when no leading source is
        FP8, the leading sources mix the two kinds, k is not a multiple of 64, or a row's block exponents span more than
        the block GEMM takes: the weight is then FP16 (exact). Modules with 16-bit master weights
        (Checkpoint.has_masters) count as dense: their FP8 form would round the masters."""
        masters = getattr(ckpt, "has_masters", lambda module: False)
        kinds = ["dense" if masters(s.module) else ckpt.kind(s.module) for s in sources]
        fp8 = ("fp8", "mxfp8")
        lead = 0
        while lead < len(kinds) and kinds[lead] in fp8:
            lead += 1
        if not lead or any(k in fp8 for k in kinds[lead:]):
            return False
        lead_kinds = set(kinds[:lead])
        blocks = lead_kinds == {"mxfp8"} and not MXFP8_ROWS
        if len(lead_kinds) > 1 and not MXFP8_ROWS:
            return False
        values, scales = [], []
        for s, kind in zip(sources[:lead], kinds):
            n = ckpt.out_rows(s.module)
            for r in s.rows or ((0, n),):
                part = ckpt.mxfp8_blocks if blocks else ckpt.fp8_part if kind == "fp8" else ckpt.mxfp8_rows
                v, sc = part(s.module, rows=r, cols=cols)
                values.append(v)
                scales.append(sc)
        if values[0].shape[1] % 64:
            return False
        if blocks:
            try:
                self.block = block_ops.Fp8BlockWeight.from_fp8(
                    to_device(torch.cat(values), device), to_device(torch.cat(scales).to(torch.int32) - 127, device))
            except ValueError:
                print(f"seventy: {sources[0].module}: the MXFP8 block scales of a row span more than the FP8 block "
                      f"GEMM takes; the module loads in FP16 (exact, twice the memory)", flush=True)
                return False
        else:
            self.fp8 = kernels.DenseWeightFP8.from_fp8(to_device(torch.cat(values), device), torch.cat(scales))
        tail = []
        for s in sources[lead:]:
            n = ckpt.out_rows(s.module)
            for r in s.rows or ((0, n),):
                tail.append(ckpt.linear_part(s.module, rows=r, cols=cols))
        if tail:
            self.fp8_tail = kernels.DenseWeight(to_device(_to_dtype(torch.cat(tail), torch.float16), device))
        return True

    def _dequantize(self) -> torch.Tensor:
        if self.parts[0].packed.is_cuda and self.dtype == torch.float16:
            return torch.cat([ops.nvfp4_dequantize(p) for p in self.parts])
        return torch.cat([nvfp4.dequantize(p, self.dtype) for p in self.parts])

    def weight(self) -> torch.Tensor:
        if self.dense is not None:
            return self.dense
        if self.gguf is not None:
            return torch.cat([(kernels.dense_unpack(w) if isinstance(w, kernels.DenseWeight) else w) if kind == "F16"
                              else kernels.nvfp4_gemm_dequantize(w) if kind == "NVFP4"
                              else kernels.gguf_dequant(w, kind, k) for w, kind, k in self.gguf])
        if self.packed is not None:
            return kernels.dense_unpack(self.packed)
        if self.fp8 is not None or self.block is not None:
            w = (self.fp8 if self.fp8 is not None else self.block).dequantize().to(torch.float16)
            if self.fp8_tail is not None:
                w = torch.cat((w, kernels.dense_unpack(self.fp8_tail)))
            return w
        if self.gemm is not None:
            return kernels.nvfp4_gemm_dequantize(self.gemm)
        return self._dequantize()

    def __call__(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        """x W^T, written to out when given (a contiguous [rows, out_features] tensor), plus the low-rank terms that
        ACTIVE_LORA holds for this layer and the adapters' terms of the step's rows (LORA_HOOK): their first product
        in the product's own launch where the runtime can (LoraRuntime.product), else before it (LoraRuntime.begin);
        their second product after it (LoraRuntime.finish)."""
        runtime = LORA_HOOK.runtime
        fused = runtime.product(self, x, out) if runtime is not None else None
        if fused is not None:
            y, site = fused
        else:
            site = runtime.begin(self, x) if runtime is not None else None
            y = self._product(x, out)
        group = ACTIVE_LORA.get(id(self)) if ACTIVE_LORA else None
        if group is not None:
            group.apply(x, y)
        if site is not None:
            runtime.finish(site, y)
        return y

    def _gguf_rows(self) -> int:
        """Rows of x per launch of the exact GGUF kernels: GGUF_Q8_ROWS when every part is Q8_0 in tiles on the exact
        kernel, the least kernels.gguf_dense_rows of the parts when every part is on the exact kernel (64 for Q2_0P
        parts), else GGUF_ROWS."""
        if not all(self.gguf_exact):
            return GGUF_ROWS
        if all(kind == "Q8_0T" for _, kind, _ in self.gguf):
            return GGUF_Q8_ROWS
        return min(kernels.gguf_dense_rows(kind, k) for _, kind, k in self.gguf)

    def _product(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        """x W^T, written to out when given (weights with a Hadamard rotation: of the rotated x, rot_input)."""
        if self.rot_input is not None:
            x = self.rot_input(x)
        rows = self._gguf_rows() if self.gguf is not None else GGUF_ROWS
        if self.gguf is not None and 0 < x.shape[0] <= rows:
            return self._gguf_call(x, out)
        if self.gguf is not None and x.shape[0] <= GGUF_STEP_ROWS and x.is_cuda:
            y = out if out is not None else torch.empty(x.shape[0], self.out_features, dtype=x.dtype, device=x.device)
            for r in range(0, x.shape[0], rows):
                self._gguf_call(x[r : r + rows], y[r : r + rows])
            return y
        if self.gemm is not None and 0 < x.shape[0] <= SMALL_BATCH and x.is_contiguous():
            return kernels.nvfp4_gemm(x, self.gemm, out=out)
        if self.packed is not None and 0 < x.shape[0] <= 4 * SMALL_BATCH:
            x = x.contiguous()
            parts = [kernels.dense_gemm(x[r : r + SMALL_BATCH], self.packed, out_fp32=False)
                     for r in range(0, x.shape[0], SMALL_BATCH)]
            y = parts[0] if len(parts) == 1 else torch.cat(parts)
            return y if out is None else out.copy_(y)
        if self.block is not None:
            x = x.contiguous()
            y = block_ops.fp8_block_linear(x, self.block)
            if self.fp8_tail is not None:
                tail = (kernels.dense_gemm(x, self.fp8_tail, out_fp32=False) if 0 < x.shape[0] <= SMALL_BATCH
                        else F.linear(x, kernels.dense_unpack(self.fp8_tail)))
                y = torch.cat((y, tail), dim=1)
            return y if out is None else out.copy_(y)
        if self.fp8 is not None and 0 < x.shape[0] <= SMALL_BATCH:
            x = x.contiguous()
            y = kernels.dense_gemm(x, self.fp8, out_fp32=False)
            if self.fp8_tail is not None:
                y = torch.cat((y, kernels.dense_gemm(x, self.fp8_tail, out_fp32=False)), dim=1)
            return y if out is None else out.copy_(y)
        if self.fp8 is not None and x.is_cuda:
            y = torch.mm(x.contiguous(), self.fp8.scaled_fp16().T, out_dtype=torch.float32)
            y = (y * self.fp8.col_scale[: self.fp8.n]).to(x.dtype)
            if self.fp8_tail is not None:
                y = torch.cat((y, F.linear(x, kernels.dense_unpack(self.fp8_tail))), dim=1)
            return y if out is None else out.copy_(y)
        if self.dense is not None and self.dense.dtype == torch.float16 and x.is_cuda:
            direct = out is None or (out.stride(1) == 1 and out.dtype == torch.float16)
            y = kernels.dense_rows_parts(x, self.dense, out=out if direct else None)
            if y is not None:
                return y if direct else out.copy_(y)
        y = F.linear(kernels.pad_rows(x), self.weight())[: x.shape[0]]
        return y if out is None else out.copy_(y)


def _part_rows(w) -> int:
    """Output rows of a part of Linear.gguf: a DenseWeight or GemmWeight (n), or GGUF blocks or FP16 values (rows)."""
    return w.n if isinstance(w, (kernels.DenseWeight, GemmWeight)) else w.shape[0]


def _to_dtype(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if dtype == torch.float16 and t.dtype == torch.bfloat16:
        peak = t.abs().max().item() if t.numel() else 0.0
        if peak > 65504.0:
            raise ValueError(f"a BF16 weight has values up to {peak:g}, beyond the FP16 range")
    return t.to(dtype)
