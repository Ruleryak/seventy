"""The Qwen4-Exp text model (Qwen3.8 Flash-Next): the qwen3_5 hybrid of Gated DeltaNet and gated full-attention
layers with three additions (config.ExpConfig).

- Hyper-connections. The residual is hc_count streams of hidden_size ([tokens, hc_count x hidden]). Before each
  attention and MLP block, a grouped RMS norm of the streams (one norm per stream) feeds a low-rank gate
  (down, silu(. / hc_count), up, sigmoid) that weighs each stream; the block input is the mean of the weighted normed
  streams. The block output adds to every stream, scaled by 2 sigmoid(inject(normed) / hc_count) per stream. After
  the last layer, the same mix without injection gives the LM head's input. There are no other norms around the
  blocks.
- Per-layer n-gram embeddings (PLE) at ple_layers (layer 1 in Flash-Next): see NGramTable and PLE.
- Qwen Sparse Attention: see Indexer. A query attends to all tokens while the context has no more than
  indexer_budget tokens in whole blocks; past that, to the tokens of its best indexer_budget / indexer_compress
  blocks and of the unfinished last block.

The Gated DeltaNet layers gate their output norm with a sigmoid (the qwen3_5 architecture: silu). The MLP of every
layer is a mixture of experts (moe.MoE).

Tensor parallel: attention, Gated DeltaNet and the MoE split as in the qwen3_5 architecture; the hyper-connection and
PLE weights are on every GPU, and the n-gram table rows are read from host memory. Every block output is complete on
every rank after its all-reduce, so each rank keeps the full residual streams.
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from .. import nvfp4, ops, pinned
from ..checkpoint import Checkpoint
from ..config import ModelConfig, TextConfig
from ..engine.cache import ModelCache
from ..engine.step import StepInput
from ..families.qwen import HC_Q8
from ..parallel import SINGLE, VOCAB_ALIGN, Parallel, reduce_scatter_sum
from ..rope import frequencies
from ..upload import to_device
from .layers import ACTIVE_LORA, Linear, Source, _to_dtype
from ..split import balanced, head_split, kv_groups
from .loop import loop_cd
from .moe import MoE, join_prefetch, link_prefetch, link_prefill_stage
from .qwen3_5 import (FINAL, AttentionLayer, GatedDeltaNetLayer, Qwen35TextModel,
                      gguf_head, load_embedding)


def _grouped_norm_weight(ckpt: Checkpoint, name: str, device) -> torch.Tensor:
    return (ckpt.tensor(name).float() + 1.0).to(device)


def kernels_hc_rows() -> int:
    """Most rows of the fused hyper-connection kernels (kernels.HC_ROWS)."""
    from ..ops import kernels

    return kernels.HC_ROWS


def _row_invariant() -> bool:
    """kernels.ROW_INVARIANT: hyper-connections of 9 to 64 rows then run the fused kernels on groups of their rows,
    whose results do not depend on the other rows of a launch (cuBLAS sums depend on the number of rows)."""
    from ..ops import kernels

    return kernels.ROW_INVARIANT



HC_LAUNCH_ROWS = 256
"""Rows of each cuBLAS launch of the hyper-connection products in the row-invariant mode (kernels.ROW_INVARIANT), in
steps of more than kernels.ROW_INVARIANT_ROWS rows (mm_rows). cuBLAS selects its kernel, and so the order of its
sums, by the number of rows: with launches of one row count, each row of such a step gets the same bits in a step of
any size, and the sequence-parallel prefill (each GPU its share of the rows) gives the replicated path's streams bit
for bit. Without the mode, one launch (measured on Flash-Next, 4 layers, 4 V100s: these launches cost 0.6 to 3.3 %
of a prefill step of 1,024 to 32,768 tokens)."""


def mm_rows(a: torch.Tensor, b_t: torch.Tensor) -> torch.Tensor:
    """a @ b_t in FP32 (FP16 a [m, k] and b_t [k, n], FP32 sums): one launch, or in the row-invariant mode for more
    than kernels.ROW_INVARIANT_ROWS rows, launches of HC_LAUNCH_ROWS rows of a that write into the output (zero rows
    fill the last one)."""
    from ..ops import kernels

    m = a.shape[0]
    if not kernels.ROW_INVARIANT or m <= kernels.ROW_INVARIANT_ROWS or m == HC_LAUNCH_ROWS:
        return torch.mm(a, b_t, out_dtype=torch.float32)
    out = torch.empty(m, b_t.shape[1], dtype=torch.float32, device=a.device)
    full = m - m % HC_LAUNCH_ROWS
    for r in range(0, full, HC_LAUNCH_ROWS):
        torch.mm(a[r : r + HC_LAUNCH_ROWS], b_t, out_dtype=torch.float32, out=out[r : r + HC_LAUNCH_ROWS])
    if full < m:
        part = torch.cat((a[full:], a.new_zeros(HC_LAUNCH_ROWS - (m - full), a.shape[1])))
        out[full:] = torch.mm(part, b_t, out_dtype=torch.float32)[: m - full]
    return out


def grouped_rms_norm(x: torch.Tensor, weight: torch.Tensor, group: int, eps: float) -> torch.Tensor:
    """RMS norm of each group of `group` values of x [T, n], times weight [n] (already 1 + w), in FP32."""
    f = x.float().view(x.shape[0], -1, group)
    f = f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps)
    return f.view(x.shape[0], -1) * weight


HC_SIDE = 8
"""The first side stream (model.layers.side_stream) of the parts of a row-invariant hyper-connection that run at once
(HyperConnection._parts: HC_SIDE to HC_SIDE + kernels.HC_PARTS - 1)."""
HC_Q8_FUSED_ROWS = 8
"""Most rows of a Q8_0 hyper-connection on the fused kernels with FP32 activations (seventy_hc_down_split_q8,
seventy_hc_up_combine_q8; at most 8)."""
HC_Q8_ROWS = 32
"""Most rows of the first product of a Q8_0 hyper-connection on hc_down_q8_mma (launches of kernels.HC_MMA_ROWS rows);
more rows take HC_Q8_DOWN_PLANS."""
HC_Q8_DOWN_PLANS = ((112, (2, 0, 0, 2)), (320, (2, 0, 0, 4)))
"""The first product of a Q8_0 hyper-connection above HC_Q8_ROWS rows: (most rows, (kind, warps, slices, n-tiles)
of kernels.hc_down_q8_rows); above the last, cuBLAS on FP16 values that the call dequantizes (kernels.hc_q8_dequant).
Whole calls on one V100 (hidden 2048 and 2560, all variants interleaved): the fastest plan per range or within 4 %
of it at both hidden sizes (16-row blocks up to 112 rows, 32-row blocks above; 24-row blocks were slower at 161 to
168 rows). Against the FP16 copies the whole call is faster at every measured row count but 161 to 176 rows at
hidden 2048 (+0.1 to +2.3 %: one row block more than at 160 rows in both products)."""
HC_Q8_DOWN_PLANS_K = {10240: ((112, (2, 0, 0, 2)), (768, (2, 0, 0, 4)))}
"""HC_Q8_DOWN_PLANS for the first product's width k (hc x hidden) where the measured plans differ: at hidden 2560
(k 10240) the 32-row blocks beat the dequantized weights up to 768 rows (321 to 768 rows: 2 to 8 % faster whole
calls), at hidden 2048 the dequantized weights win from 321 rows."""
HC_Q8_UP_ROWS = 32
"""Most rows of the second product of a Q8_0 hyper-connection on hc_up_q8_mma; more rows take hc_up_q8_rows (4
streams, rank 256 or 320; else cuBLAS on dequantized values and seventy_hc_combine)."""
HC_Q8_UP_LANES = 0
"""The blocks per column group of hc_up_q8_rows (0: chosen by the library)."""


def hc_call(hc: "HyperConnection", h: torch.Tensor):
    """hc(h), and in a LoRA step whose adapters hold copies of hc's norm (ops.NORM_HOOK.norm_groups) the rows of each
    such mix from hc on those rows with the mix's norm weight (the hyper-connection is row-wise)."""
    out = hc(h)
    hook = ops.NORM_HOOK
    if hook is None:
        return out
    for rows, (w,) in hook.norm_groups((hc.norm,)):
        saved, hc.norm = hc.norm, w
        try:
            x, inject = hc(h.index_select(0, rows))
        finally:
            hc.norm = saved
        out[0][rows] = x
        if out[1] is not None:
            out[1][rows] = inject
    return out


class HyperConnection:
    def __init__(self, cfg: TextConfig, ckpt: Checkpoint, p: str, dtype, device, combine: bool = True):
        e = cfg.exp
        self.hc, self.hidden, self.eps = e.hc_count, cfg.hidden_size, cfg.rms_norm_eps
        self.norm = _grouped_norm_weight(ckpt, f"{p}.hc_norm.weight", device)
        self.q8 = None
        on_gpu = torch.device(device).type == "cuda" and dtype == torch.float16
        if on_gpu and HC_Q8 and hasattr(ckpt, "gguf_part") and self._q8(ckpt, p, device, combine):
            return
        self.down = Linear(ckpt, [Source(f"{p}.input_mix_weight_down")], torch.float32, device, keep_dense=True)
        self.up = Linear(ckpt, [Source(f"{p}.input_mix_weight_up")], torch.float32, device, keep_dense=True)
        self.inject = (Linear(ckpt, [Source(f"{p}.block_inject_weight")], torch.float32, device, keep_dense=True)
                       if combine else None)
        self.rank = self.down.dense.shape[0]
        self.packed = None
        self.work = None
        if torch.device(device).type == "cuda" and dtype == torch.float16:
            first = torch.cat([self.down.dense] + ([self.inject.dense] if combine else []))
            self.used = first.shape[0]
            pad = -first.shape[0] % 8
            if pad:
                first = torch.cat((first, first.new_zeros(pad, first.shape[1])))
            self.packed = (first.half().contiguous(), self.up.dense.half().contiguous())
            from ..ops import kernels

            self.work = kernels.hc_split_work(device, self.used, first.shape[1])
            self.works = self._part_works(device, first.shape[1])
            self.down.dense = self.up.dense = None
            if self.inject is not None:
                self.inject.dense = None
            torch.cuda.empty_cache()

    def _q8(self, ckpt: Checkpoint, p: str, device, combine: bool) -> bool:
        """Keep the weights in their GGUF Q8_0 blocks (HC_Q8) when the file stores all of them in Q8_0: the first
        product's rows (the mix rows, then the injection rows) and the up rows, each in Q8_0P (kernels.gguf_planar).
        False, and nothing kept, otherwise."""
        names = [f"{p}.input_mix_weight_down"] + ([f"{p}.block_inject_weight"] if combine else [])
        parts = [ckpt.gguf_part(name) for name in names + [f"{p}.input_mix_weight_up"]]
        if any(part is None or part[1] != "Q8_0" for part in parts):
            return False
        from ..ops import kernels

        k = parts[0][2]
        first = np.concatenate([part[0] for part in parts[:-1]])
        self.rank, self.used = parts[0][0].shape[0], first.shape[0]
        self.q8 = (kernels.gguf_planar(to_device(torch.from_numpy(first), device), "Q8_0"),
                   kernels.gguf_planar(to_device(torch.from_numpy(parts[-1][0]), device), "Q8_0"))
        self.k, self.combine = k, combine
        self.work = kernels.hc_split_work(device, self.used, k)
        self.works = self._part_works(device, k)
        self.packed = self.down = self.up = self.inject = None
        return True

    def _part_works(self, device, k: int) -> list:
        """The split workspaces of the launches of a row-invariant step that run at once (kernels.HC_PARTS, slots 1
        on; slot 0 is self.work): made at load in the row-invariant mode, else none."""
        from ..ops import kernels

        if not kernels.ROW_INVARIANT:
            return []
        return [kernels.hc_split_work(device, self.used, k, slot) for slot in range(1, kernels.HC_PARTS)]

    def _parts(self, h: torch.Tensor, call):
        """call(rows, work) on the parts of kernels.HC_WIDE_ROWS rows of h (a row-invariant step), concatenated: with
        the workspaces of _part_works, up to kernels.HC_PARTS parts at once, each on side stream HC_SIDE + slot, which
        waits for the current stream and which it waits for (each part's bits are those of its launch alone). One
        V100, Qwen4-35B-A3B and Flash-Next shapes, FP16 and Q8_0 weights: 0.69 to 0.92 of the time of the parts one
        after another at 17 to 64 rows."""
        from ..ops import kernels
        from .layers import side_stream

        step = kernels.HC_WIDE_ROWS
        starts = list(range(0, h.shape[0], step))
        works = [self.work] + list(getattr(self, "works", None) or [])
        if len(starts) == 1 or len(works) == 1:
            parts = [call(h[r : r + step], self.work) for r in starts]
        else:
            cur = torch.cuda.current_stream(h.device)
            parts, sides = [], []
            for j, r in enumerate(starts):
                side = side_stream(h.device, HC_SIDE + j % len(works))
                if j < len(works):
                    side.wait_stream(cur)
                    sides.append(side)
                with torch.cuda.stream(side):
                    parts.append(call(h[r : r + step], works[j % len(works)]))
            for side in sides:
                cur.wait_stream(side)
            if not torch.cuda.is_current_stream_capturing():
                for x, inject in parts:
                    x.record_stream(cur)
                    if inject is not None:
                        inject.record_stream(cur)
        if len(parts) == 1:
            return parts[0]
        inject = None if parts[0][1] is None else torch.cat([p[1] for p in parts])
        return torch.cat([p[0] for p in parts]), inject

    def _call_q8(self, h: torch.Tensor):
        """__call__ on the Q8_0 weights. Up to HC_Q8_FUSED_ROWS rows: the fused kernels with FP32 activations
        (seventy_hc_down_split_q8, seventy_hc_up_combine_q8). More rows: seventy_hc_norm, then the first product with
        the act step on tensor cores: seventy_hc_down_q8_mma (in launches of up to kernels.HC_MMA_ROWS rows of nearly
        equal size: each row's sums do not depend on the others) up to HC_Q8_ROWS rows, the GEMM-shaped
        seventy_hc_down_q8_rows (HC_Q8_DOWN_PLANS, HC_Q8_DOWN_PLANS_K) above, and above the last plan cuBLAS with the
        FP16 values of the weight (kernels.hc_q8_dequant, the rows padded with zero rows to a multiple of 32) and
        seventy_hc_act; the second product with the combine step on tensor cores: seventy_hc_up_q8_mma up to
        HC_Q8_UP_ROWS rows, seventy_hc_up_q8_rows above. In the row-invariant mode: _call_q8_invariant."""
        from ..ops import kernels

        if _row_invariant():
            return self._call_q8_invariant(h)
        first, up = self.q8
        rows = h.shape[0]
        if rows <= HC_Q8_FUSED_ROWS:
            s, inject, rs = kernels.hc_down_q8(h, self.norm, first, self.used, self.rank, self.hc, self.eps, self.work)
            return kernels.hc_up_combine_q8(s, up, h, self.norm, rs, self.hc), inject
        n = kernels.hc_norm(h, self.norm, self.hc, self.eps)
        plan = next((p for most, p in HC_Q8_DOWN_PLANS_K.get(self.k, HC_Q8_DOWN_PLANS) if rows <= most), None)
        if rows <= HC_Q8_ROWS or plan is not None:
            s = torch.empty(rows, self.rank, dtype=torch.float16, device=h.device)
            inject = (torch.empty(rows, self.hc, dtype=torch.float32, device=h.device) if self.used > self.rank
                      else None)
            if rows <= HC_Q8_ROWS:
                parts = -(-rows // kernels.HC_MMA_ROWS)
                for i in range(parts):
                    a, b = rows * i // parts, rows * (i + 1) // parts
                    kernels.hc_down_q8_mma(n[a:b], first, self.used, self.rank, self.hc, self.work, s[a:b],
                                           inject[a:b] if inject is not None else None)
            else:
                kind, warps, slices, nt = plan
                kernels.hc_down_q8_rows(n, first, self.used, self.rank, self.hc, s, inject, warps, slices, nt,
                                        kind=kind)
        else:
            w1 = kernels.hc_q8_dequant(first, self.k, -(-self.used // 32) * 32)
            s, inject = kernels.hc_act(torch.mm(n, w1.T, out_dtype=torch.float32), self.rank, self.hc,
                                       self.used > self.rank)
            del w1
        if rows <= HC_Q8_UP_ROWS:
            x = torch.empty(rows, self.hidden, dtype=torch.float16, device=h.device)
            kernels.hc_up_q8_mma(s, up, n, self.hc, x)
            return x, inject
        if self.hc == 4 and self.rank in (256, 320):
            x = torch.empty(rows, self.hidden, dtype=torch.float16, device=h.device)
            kernels.hc_up_q8_rows(s, up, n, self.hc, x, HC_Q8_UP_LANES)
            return x, inject
        u = torch.mm(s, kernels.hc_q8_dequant(up, self.rank, up.shape[0]).T, out_dtype=torch.float32)
        return kernels.hc_combine(u, n, self.hc), inject

    def _call_q8_invariant(self, h: torch.Tensor):
        """_call_q8 in the row-invariant mode (kernels.ROW_INVARIANT), where each row gets the same bits in every
        step; a row of these kernels does not depend on the other rows of the launch. Up to kernels.ROW_INVARIANT_ROWS
        rows: with kernels.PROMPT_DEFAULT (--exact-drafts) the fused kernels in launches of up to kernels.HC_WIDE_ROWS
        rows (the bits of a 1-row step at the default settings); else (--repeatable) seventy_hc_norm,
        seventy_hc_down_q8_mma in one launch and seventy_hc_up_q8_mma in launches of up to HC_Q8_UP_ROWS rows (1.0 to
        3.7 times faster from 4 rows on, 0.6 to 0.9 times at 1 to 2 rows). More rows (prompt steps): cuBLAS on the
        dequantized weights in launches of HC_LAUNCH_ROWS rows (mm_rows)."""
        from ..ops import kernels

        first, up = self.q8
        rows = h.shape[0]
        if rows <= kernels.ROW_INVARIANT_ROWS and not kernels.PROMPT_DEFAULT:
            n = kernels.hc_norm(h, self.norm, self.hc, self.eps)
            s = torch.empty(rows, self.rank, dtype=torch.float16, device=h.device)
            inject = (torch.empty(rows, self.hc, dtype=torch.float32, device=h.device) if self.used > self.rank
                      else None)
            kernels.hc_down_q8_mma(n, first, self.used, self.rank, self.hc, self.work, s, inject)
            x = torch.empty(rows, self.hidden, dtype=torch.float16, device=h.device)
            for a in range(0, rows, HC_Q8_UP_ROWS):
                b = min(rows, a + HC_Q8_UP_ROWS)
                kernels.hc_up_q8_mma(s[a:b], up, n[a:b], self.hc, x[a:b])
            return x, inject
        if rows <= kernels.ROW_INVARIANT_ROWS:
            def call(part, work):
                s, inject, rs = kernels.hc_down_q8(part, self.norm, first, self.used, self.rank, self.hc, self.eps,
                                                   work)
                return kernels.hc_up_combine_q8(s, up, part, self.norm, rs, self.hc), inject

            return self._parts(h, call)
        n = kernels.hc_norm(h, self.norm, self.hc, self.eps)
        w1 = kernels.hc_q8_dequant(first, self.k, -(-self.used // 32) * 32)
        s, inject = kernels.hc_act(mm_rows(n, w1.T), self.rank, self.hc, self.used > self.rank)
        del w1
        u = mm_rows(s, kernels.hc_q8_dequant(up, self.rank, up.shape[0]).T)
        return kernels.hc_combine(u, n, self.hc), inject

    def _fused(self, h: torch.Tensor, work=None):
        """__call__ of rows on the fused kernels with FP32 activations (hc_down, hc_up_combine; with the split
        workspace (work, default self.work) up to kernels.HC_WIDE_ROWS rows, else up to kernels.HC_ROWS): a row's
        sums do not depend on the other rows of the launch."""
        from ..ops import kernels

        first, up = self.packed
        work = self.work if work is None else work
        s, inject, rs = kernels.hc_down(h, self.norm, first, self.used, self.rank, self.hc, self.eps, work=work)
        return kernels.hc_up_combine(s, up, h, self.norm, rs, self.hc), inject

    def __call__(self, h: torch.Tensor):
        """(block input [T, hidden] (FP16 on the GPU, FP32 on the CPU), injection weights [T, hc] FP32 or None) of the
        streams h [T, hc x hidden] FP32. On the GPU (FP16 row-major weights, FP32 sums): for 1 to 8 rows (with the
        split workspace; else kernels.HC_ROWS) all of it in two launches with FP32 activations (_fused:
        seventy_hc_down_split or seventy_hc_down, seventy_hc_up_combine); in the row-invariant mode also 9 to 64 rows,
        in launches of kernels.HC_WIDE_ROWS rows (with the split workspace); else seventy_hc_norm, then cuBLAS tensor
        cores between seventy_hc_act and seventy_hc_combine (mm_rows: in the row-invariant mode, launches of
        HC_LAUNCH_ROWS rows). The first product's weight (the mix and injection rows) has zero rows up to a multiple of
        8, so that cuBLAS takes its aligned kernels. GGUF Q8_0 weights: _call_q8."""
        if self.q8 is not None:
            return self._call_q8(h)
        fused = 8 if self.work is not None else kernels_hc_rows()
        if self.packed is not None and fused < h.shape[0] <= 64 and _row_invariant():
            if self.work is not None:
                return self._parts(h, self._fused)
            parts = [self._fused(h[r : r + fused]) for r in range(0, h.shape[0], fused)]
            if len(parts) == 1:
                return parts[0]
            inject = None if parts[0][1] is None else torch.cat([p[1] for p in parts])
            return torch.cat([p[0] for p in parts]), inject
        if self.packed is not None and 0 < h.shape[0] <= fused:
            return self._fused(h)
        if self.packed is not None:
            from ..ops import kernels

            first, up = self.packed
            n = kernels.hc_norm(h, self.norm, self.hc, self.eps)
            d = mm_rows(n, first.T)
            s, inject = kernels.hc_act(d, self.rank, self.hc, self.inject is not None)
            u = mm_rows(s, up.T)
            return kernels.hc_combine(u, n, self.hc), inject
        n = grouped_rms_norm(h, self.norm, self.hidden, self.eps)
        mix = torch.sigmoid(F.linear(F.silu(F.linear(n, self.down.dense) / self.hc), self.up.dense))
        x = (mix * n).view(-1, self.hc, self.hidden).mean(dim=1)
        if self.inject is None:
            return x, None
        return x, 2.0 * torch.sigmoid(F.linear(n, self.inject.dense) / self.hc)


class NGramTable:
    """The n-gram embedding table of one PLE layer, read where the checkpoint stores it (memory-mapped shards, no
    copy): NVFP4 rows (packed values, E4M3 block scales of 16, one global scale), dense rows (BF16, FP16, or FP8
    with one scale), or the rows of a GGUF file (its blocks; an F8_E4M3 table with its one scale, ple_scale).
    rows(ids) dequantizes the rows of ids [n] to FP32 [n, dim] and applies the scale."""

    def __init__(self, ckpt: Checkpoint, p: str):
        self.gguf = ckpt.ple_table() if hasattr(ckpt, "ple_table") else None
        if self.gguf is not None:
            self.nvfp4, self.dim, self.shards, self.starts = False, self.gguf.dims[0], [], [0, self.gguf.data.shape[0]]
            self.scale, self.dtype = ckpt.ple_scale(), self.gguf.type
            return
        names = [n for n in ckpt.names(f"{p}.shard_") if n.endswith(".weight")]
        names.sort(key=lambda n: int(n[len(f"{p}.shard_") :].split(".")[0]))
        self.shards, self.starts = [], [0]
        self.nvfp4 = f"{p}.weight_scale_2" in ckpt
        for name in names:
            values = _memmap(ckpt, name)
            scales = _memmap(ckpt, name + "_scale") if self.nvfp4 else None
            self.shards.append((values, scales))
            self.starts.append(self.starts[-1] + values.shape[0])
        self.starts_np = np.array(self.starts[:-1], dtype=np.int64)
        if self.nvfp4:
            self.dim = self.shards[0][0].shape[1] * 2
            self.global_scale = 1.0 / float(ckpt.tensor(f"{p}.weight_scale_2").float().reshape(-1)[0])
        else:
            self.dim = self.shards[0][0].shape[1]
            scaled = f"{p}.weight_scale" in ckpt
            self.scale = float(ckpt.tensor(f"{p}.weight_scale").float().reshape(-1)[0]) if scaled else 1.0
            self.dtype = ckpt._slice(names[0]).get_dtype()

    @property
    def num_rows(self) -> int:
        return self.starts[-1]

    def gguf_kind(self) -> dict:
        """The gather kernel's type of a GGUF table (kernels.gguf_gather: its GGUF type, ROW_E4M3 for F8_E4M3) and the
        scale of the gathered rows."""
        return dict(kind="ROW_E4M3" if self.dtype == "F8_E4M3" else self.dtype, scale=self.scale)

    @property
    def nbytes(self) -> int:
        """Bytes of the whole table in its files."""
        if self.gguf is not None:
            return int(self.gguf.data.nbytes)
        return int(sum(v.nbytes + (s.nbytes if s is not None else 0) for v, s in self.shards))

    def rows(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).cpu().numpy().astype(np.int64)
        if self.gguf is not None:
            from .. import gguf

            v = torch.from_numpy(gguf.dequantize(self.gguf.data[flat], self.gguf.type))
            return (v * self.scale if self.scale != 1.0 else v).to(ids.device)
        shard = np.searchsorted(self.starts_np, flat, side="right") - 1
        out = np.empty((flat.size, self.shards[0][0].shape[1]), dtype=self.shards[0][0].dtype)
        sc = np.empty((flat.size, self.shards[0][1].shape[1]), dtype=np.uint8) if self.nvfp4 else None
        for s in np.unique(shard):
            sel = np.nonzero(shard == s)[0]
            local = flat[sel] - self.starts[s]
            out[sel] = self.shards[s][0][local]
            if self.nvfp4:
                sc[sel] = self.shards[s][1][local]
        if self.nvfp4:
            w = nvfp4.Nvfp4Weight(torch.from_numpy(out), torch.from_numpy(sc), self.global_scale)
            return nvfp4.dequantize(w, torch.float32).to(ids.device)
        t = torch.from_numpy(out)
        if self.dtype == "BF16":
            t = t.view(torch.bfloat16)
        elif self.dtype == "F16":
            t = t.view(torch.float16)
        elif self.dtype == "F8_E4M3":
            t = t.view(torch.float8_e4m3fn)
        return (t.float() * self.scale).to(ids.device)


NGRAM_MODE: str | None = None
"""The n-gram table mode of this start (memory.NGRAM_MODES without auto), which the engine's start check chooses for
all ranks (engine._check_weights_fit; worker.load_shard sets it). None: the table chooses it when it loads
(memory.ngram_mode of SEVENTY_NGRAM_TABLE with the host memory that is available then)."""

_NP_DTYPES = {"U8": np.uint8, "F8_E4M3": np.uint8, "BF16": np.uint16, "F16": np.uint16, "F32": np.float32}


def _file_span(a: np.ndarray) -> tuple[str, int]:
    """(path, file offset) of the first byte of an array that is a mapping of a file, from /proc/self/maps."""
    addr = a.ctypes.data
    with open("/proc/self/maps") as f:
        for line in f:
            parts = line.split(maxsplit=5)
            lo, hi = (int(x, 16) for x in parts[0].split("-"))
            if lo <= addr < hi and len(parts) == 6 and parts[5].startswith("/"):
                return parts[5].rstrip("\n"), int(parts[2], 16) + addr - lo
    raise ValueError("the n-gram table is not in a mapped file")


def _memmap(ckpt: Checkpoint, name: str) -> np.ndarray:
    """A read-only memory map of one 2-D tensor in its safetensors file."""
    import json
    import struct

    file = ckpt._files[name]
    with open(file, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(n))[name]
    a, b = meta["data_offsets"]
    rows, cols = meta["shape"]
    return np.memmap(file, dtype=_NP_DTYPES[meta["dtype"]], mode="r", offset=8 + n + a, shape=(rows, cols))


class PLE:
    """Per-layer n-gram embeddings of one layer. For the token at position p and its predecessors (a token before an
    end-of-sequence token, or before the start, counts as the end-of-sequence token), each n-gram size n = 2 ..
    ngram_size mixes the last n tokens (product with a per-position odd multiplier, XOR over the positions, int64),
    and each of heads_per_ngram heads takes a row of the table (mix modulo the head's prime, plus the head's
    offset). The rows (ple_embed_dim values in all) give a key per stream and a shared value; a gate from each
    stream's normed activations and its normed key weighs the value; the weighted values, plus a dilated depthwise
    causal convolution (dilation ngram_size, with SiLU) of their norm, add to the streams. The state of a sequence
    is its last ngram_size - 1 tokens and the last (kernel - 1) x dilation convolution inputs."""

    def __init__(self, cfg: TextConfig, ckpt: Checkpoint, p: str, device, dtype, eos: int, par: Parallel = SINGLE,
                 last: bool = True):
        e = cfg.exp
        self.hc, self.hidden, self.eps, self.eos = e.hc_count, cfg.hidden_size, cfg.rms_norm_eps, eos
        self.n = e.ngram_size
        self.heads_per_ngram = e.heads_per_ngram
        pe = f"{p}.ple_embedding"
        self.multipliers = ckpt.tensor(f"{pe}.layer_multipliers").long()
        self.vocab_sizes = ckpt.tensor(f"{pe}.ngram_heads_vocab_sizes").long()
        self.offsets = ckpt.tensor(f"{pe}.ngram_heads_offsets").long()
        self.table = NGramTable(ckpt, f"{pe}.ngram_embedding")
        self._global_scale = 1.0 / self.table.global_scale if self.table.nvfp4 else 1.0
        self.key_proj = Linear(ckpt, [Source(f"{p}.key_proj")], torch.float32, device, keep_dense=True)
        self.value_proj = Linear(ckpt, [Source(f"{p}.value_proj")], torch.float32, device, keep_dense=True)
        self.norm_key = _grouped_norm_weight(ckpt, f"{p}.norm_key.weight", device)
        self.norm_query = _grouped_norm_weight(ckpt, f"{p}.norm_query.weight", device)
        self.norm_conv = _grouped_norm_weight(ckpt, f"{p}.norm_conv.weight", device)
        self.conv = ckpt.tensor(f"{p}.conv1d.weight").float().squeeze(1).to(device)
        self.taps = self.conv.shape[1]
        self.dilation = self.n
        self.history = (self.taps - 1) * self.dilation
        self.par, self.last = par, last
        self.gpu = None
        dense = self.table.gguf is None and not self.table.nvfp4 and self.table.dtype in ("F8_E4M3", "BF16")
        if torch.device(device).type == "cuda" and (self.table.nvfp4 or self.table.gguf is not None or dense):
            self._to_gpu(ckpt, p, device, dtype)

    def _to_gpu(self, ckpt: Checkpoint, p: str, device, dtype) -> None:
        """The GPU path: this rank's heads (split.balanced) of the table in pinned host memory, which the gather
        kernel reads directly: NVFP4 rows, GGUF blocks, or FP8 E4M3 and BF16 values (ROW_E4M3 with its one scale
        applied to the gathered rows, ROW_BF16; a GGUF F8_E4M3 table is ROW_E4M3 with its scale too). The ranks sum
        their heads' columns of the embedding (an all-gather through the all-reduce) and each computes the key and
        value projections in full."""
        heads = self.vocab_sizes.numel()
        h0, h1 = balanced(heads, self.par.size, self.par.rank)
        dim = self.table.dim // 1
        head_dim = self.key_proj.dense.shape[1] // heads
        r0 = int(self.offsets[h0])
        r1 = int(self.offsets[h1 - 1] + self.vocab_sizes[h1 - 1])
        key = Linear(ckpt, [Source(f"{p}.key_proj")], torch.float16, device)
        value = Linear(ckpt, [Source(f"{p}.value_proj")], torch.float16, device)
        common = dict(h0=h0, h1=h1, row_base=r0, key=key, value=value, mult=self.multipliers.to(device),
                      sizes=self.vocab_sizes.to(device), offsets=self.offsets.to(device), head_dim=head_dim)
        from .. import memory

        mode = NGRAM_MODE or memory.ngram_mode(os.environ.get("SEVENTY_NGRAM_TABLE"), self.table.nbytes)
        if self.par.rank == 0:
            how = {"preload": "copied into pinned host memory", "mapped": "read from its mapped file as used",
                   "stream": "streamed from its file for each step"}[mode]
            print(f"seventy-stage: n-gram table {self.table.nbytes / 1e9:.1f} GB, {how}", flush=True)
        if mode != "preload":
            self._staged(mode, common)
            return
        if self.table.gguf is not None:
            src = self.table.gguf
            rows = pinned.empty((r1 - r0, src.data.shape[1]))
            for a in range(r0, r1, 1 << 22):
                b = min(r1, a + (1 << 22))
                rows.numpy()[a - r0 : b - r0] = src.data[a:b].view(np.uint8)
            self.gpu = dict(common, rows=rows, **self.table.gguf_kind())
            self.key_proj = self.value_proj = None
            self.table = None
            torch.cuda.empty_cache()
            return
        t = self.table
        if not t.nvfp4:
            width = dim * (1 if t.dtype == "F8_E4M3" else 2)
            rows = pinned.empty((r1 - r0, width))
            for s, (values, _) in enumerate(t.shards):
                a, b = max(r0, t.starts[s]), min(r1, t.starts[s + 1])
                if a < b:
                    part = values[a - t.starts[s] : b - t.starts[s]].view(np.uint8)
                    rows.numpy()[a - r0 : b - r0] = part.reshape(b - a, width)
            kind = "ROW_E4M3" if t.dtype == "F8_E4M3" else "ROW_BF16"
            self.gpu = dict(common, rows=rows, kind=kind, scale=t.scale)
            self.key_proj = self.value_proj = None
            self.table = None
            torch.cuda.empty_cache()
            return
        packed = pinned.empty((r1 - r0, dim // 2))
        scales = pinned.empty((r1 - r0, dim // 16))
        for s, (values, sc) in enumerate(t.shards):
            a, b = max(r0, t.starts[s]), min(r1, t.starts[s + 1])
            if a >= b:
                continue
            packed.numpy()[a - r0 : b - r0] = values[a - t.starts[s] : b - t.starts[s]].view(np.uint8)
            scales.numpy()[a - r0 : b - r0] = sc[a - t.starts[s] : b - t.starts[s]].view(np.uint8)
        self.gpu = dict(common, packed=packed, scales=scales)
        self.key_proj = self.value_proj = None
        self.table = None
        torch.cuda.empty_cache()

    def _staged(self, mode: str, common: dict) -> None:
        """The GPU path with the table in its files (mapped or stream): a stager per plane of the table (GGUF blocks,
        FP8 or BF16 rows; NVFP4 packed values and their scales) reads each step's rows into pinned staging buffers,
        and the gather kernels read those (_stage)."""
        from ..ops import kernels

        t = self.table
        if t.gguf is not None:
            planes = [[(0, t.gguf.data)]]
            extra = t.gguf_kind()
        elif not t.nvfp4:
            planes = [[(t.starts[s], v) for s, (v, _) in enumerate(t.shards)]]
            extra = dict(kind="ROW_E4M3" if t.dtype == "F8_E4M3" else "ROW_BF16", scale=t.scale)
        else:
            planes = [[(t.starts[s], v) for s, (v, _) in enumerate(t.shards)],
                      [(t.starts[s], sc) for s, (_, sc) in enumerate(t.shards)]]
            extra = {}
        stagers = []
        for segs in planes:
            spans = [(first, a.shape[0], a.ctypes.data, *_file_span(a)) for first, a in segs]
            row_bytes = segs[0][1].shape[1] * segs[0][1].itemsize
            stager = kernels.PleStager(mode, spans, row_bytes)
            if self.par.rank != 0:
                stager.exit_on_failure()
            stagers.append((stager, row_bytes))
        self.gpu = dict(common, **extra, stage=stagers, bufs=None, old=[])
        self.key_proj = self.value_proj = None
        torch.cuda.empty_cache()

    def _stage(self, ids: torch.Tensor, g: dict) -> tuple[torch.Tensor, list]:
        """(row ids into the staging buffers, the staging buffers) of the step's ids: the stagers read the rows into
        pinned buffers of at least ids' rows (grown outside CUDA graph capture; the old ones stay alive for the graphs
        that captured them)."""
        t = ids.shape[0]
        b = g["bufs"]
        if b is None or t > b["cap"]:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("the n-gram staging buffers are too small for a captured step")
            if b is not None:
                g["old"].append(b)
            b = g["bufs"] = self._stage_buffers(g, max(t, 256), ids.shape[1], ids.device)
        if not torch.cuda.is_current_stream_capturing():
            problem = PLE._stage_error(g)
            if problem:
                raise RuntimeError(f"the n-gram table could not be read: {problem}. The step that read it computed "
                                   "with zeros")
        for i, (stager, _) in enumerate(g["stage"]):
            stager.stage(ids, b["ids_host"], g["h0"], g["h1"], b["staging"][i], copy_ids=i == 0)
        return b["sids"][:t], b["staging"]

    @staticmethod
    def _stage_error(g: dict | None) -> str | None:
        """The reason of the first failed read of the stagers since the last call (a row outside the table, a failed
        read or the end of a truncated file), or None."""
        problem = None
        for stager, _ in (g or {}).get("stage", ()):
            problem = stager.error() or problem
        return problem

    def read_error(self) -> str | None:
        """The reason of a failed read of the n-gram table rows from its files since the last call, or None (the table
        in host memory cannot fail). Call after the step synchronized: the step that read the rows used zeros."""
        return PLE._stage_error(self.gpu) if getattr(self, "gpu", None) else None

    @staticmethod
    def _stage_buffers(g: dict, cap: int, heads: int, device) -> dict:
        """Pinned ids and staging buffers for cap tokens, and the device ids that point the gather kernels at the
        staging rows (token t, head h: t * (h1 - h0) + h - h0)."""
        hl = g["h1"] - g["h0"]
        t = torch.arange(cap, dtype=torch.int64, device=device)[:, None] * hl
        h = torch.arange(heads, dtype=torch.int64, device=device)[None, :] - g["h0"]
        sids = torch.where((h >= 0) & (h < hl), t + h, torch.zeros_like(t + h)).contiguous()
        staging = [pinned.empty((cap * hl, row_bytes)) for _, row_bytes in g["stage"]]
        return dict(cap=cap, ids_host=pinned.empty((cap, heads), dtype=torch.int64), sids=sids, staging=staging)

    def _gpu_call(self, h: torch.Tensor, step: StepInput, cache: ModelCache, index: int,
                  par: Parallel | None, stash: list | None = None, shard=None) -> torch.Tensor:
        """shard (sequence-parallel prefill): (r0, r1, gather) when h holds only the rows r0 .. r1 - 1 of this rank
        (padded to its share), and gather all-gathers each rank's share of a tensor into all rows. The gates of the
        rank's rows come from its streams and are gathered (the factors of kernels.ple_gate_scales: the bits of
        kernels.ple_gate, which the replicated path takes); the rest runs on all rows; returns the rank's rows."""
        from ..ops import kernels

        g = self.gpu
        par = par or self.par
        ids = kernels.ple_ids(step.token_ids, cache.ple_tokens, step.state_slots_t, step.query_start_t,
                              step.context_lens_t, self.n, self.heads_per_ngram, g["mult"], g["sizes"], g["offsets"],
                              self.eos)
        if "stage" in g:
            ids, src = self._stage(ids, g)
            base = 0
        else:
            src = [g["rows"]] if "kind" in g else [g["packed"], g["scales"]]
            base = g["row_base"]
        if "kind" in g:
            part = kernels.gguf_gather(ids, g["h0"], g["h1"], src[0], base, g["head_dim"], g["kind"])
            if g.get("scale", 1.0) != 1.0:
                part = part * g["scale"]
        else:
            part = kernels.ple_gather(ids, g["h0"], g["h1"], src[0], src[1], base, g["head_dim"],
                                      self._global_scale)
        if par.size > 1:
            emb = torch.zeros(part.shape[0], ids.shape[1] * g["head_dim"], dtype=part.dtype, device=part.device)
            emb[:, g["h0"] * g["head_dim"] : g["h1"] * g["head_dim"]] = part
            emb = par.all_reduce(emb)
        else:
            emb = part
        key16, value16 = g["key"](emb), g["value"](emb)
        groups = (ops.NORM_HOOK.norm_groups((self.norm_key, self.norm_query, self.norm_conv))
                  if ops.NORM_HOOK is not None and shard is None else [])
        if shard is None and key16.dtype == torch.float16 and value16.dtype == torch.float16:
            gated, normed = kernels.ple_gate(key16, value16, h, self.norm_key, self.norm_query, self.norm_conv,
                                             self.hc, self.eps)
            for rows, (wk, wq, wc) in groups:
                gated[rows], normed[rows] = kernels.ple_gate(key16.index_select(0, rows),
                                                             value16.index_select(0, rows), h.index_select(0, rows),
                                                             wk, wq, wc, self.hc, self.eps)
            groups = []
        elif key16.dtype == torch.float16 and value16.dtype == torch.float16:
            r0, r1, gather = shard
            scales = torch.zeros(h.shape[0], 2 * self.hc, dtype=torch.float32, device=h.device)
            kernels.ple_gate_scales(key16[r0:r1], value16[r0:r1], h[: r1 - r0], self.norm_key, self.norm_query,
                                    self.hc, self.eps, out=scales[: r1 - r0])
            gated, normed = kernels.ple_gate_apply(value16, gather(scales), self.norm_conv, self.hc)
        else:
            key = grouped_rms_norm(key16.float(), self.norm_key, self.hidden, self.eps)
            value = value16.float()
            query = grouped_rms_norm(h, self.norm_query, self.hidden, self.eps)
            rows = emb.shape[0]
            if shard is not None:
                r0, r1, gather = shard
                k = torch.zeros(h.shape[0], key.shape[1], dtype=key.dtype, device=key.device)
                k[: r1 - r0] = key[r0:r1]
                key = k
            gate = (key.view(-1, self.hc, self.hidden) * query.view(-1, self.hc, self.hidden)).sum(-1)
            if shard is not None:
                gate = gather(gate)
            gate = gate[:, :, None] / math.sqrt(self.hidden)
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
            gated = (torch.sigmoid(gate) * value[:, None, :]).reshape(rows, -1).contiguous()
            normed = grouped_rms_norm(gated, self.norm_conv, self.hidden, self.eps).contiguous()
            for r, (wk, wq, wc) in groups:
                k = grouped_rms_norm(key16.index_select(0, r).float(), wk, self.hidden, self.eps)
                q = grouped_rms_norm(h.index_select(0, r), wq, self.hidden, self.eps)
                g = (k.view(-1, self.hc, self.hidden) * q.view(-1, self.hc, self.hidden)).sum(-1)
                g = g[:, :, None] / math.sqrt(self.hidden)
                g = g.abs().clamp_min(1e-6).sqrt() * g.sign()
                gated[r] = (torch.sigmoid(g) * value.index_select(0, r)[:, None, :]).reshape(r.numel(), -1)
                normed[r] = grouped_rms_norm(gated[r], wc, self.hidden, self.eps)
        out = kernels.ple_conv(gated, normed, cache.ple_conv[index], self.conv, step.state_slots_t,
                               step.query_start_t, step.context_lens_t, self.taps, self.dilation)
        if stash is not None:
            stash.append((self, index, step.token_ids, normed))
            return out
        tok = cache.ple_tokens if self.last else cache.ple_tokens.clone()
        kernels.ple_state(tok, cache.ple_conv[index], step.token_ids, normed, step.state_slots_t,
                          step.query_start_t, step.context_lens_t, self.eos)
        if shard is not None:
            mine = torch.zeros_like(h)
            mine[: shard[1] - shard[0]] = out[shard[0] : shard[1]]
            return mine
        return out

    def ngram_ids(self, tokens: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
        """Table rows [T, heads] of one sequence's new tokens [T] after its previous n - 1 tokens [n - 1]."""
        eos = self.eos
        hist = torch.cat((previous.to(tokens.device), tokens))
        k = self.n - 1
        t = tokens.numel()
        shifted = [tokens.long()]
        for s in range(1, self.n):
            src = hist[k - s : k - s + t].long()
            bad = torch.zeros(t, dtype=torch.bool, device=tokens.device)
            for j in range(1, s + 1):
                bad |= hist[k - j : k - j + t] == eos
            shifted.append(torch.where(bad, torch.full_like(src, eos), src))
        blocks = []
        m = self.multipliers.to(tokens.device)
        for g in range(2, self.n + 1):
            a, b = (g - 2) * self.heads_per_ngram, (g - 1) * self.heads_per_ngram
            mixed = shifted[0] * m[0]
            for pos in range(1, g):
                mixed = torch.bitwise_xor(mixed, shifted[pos] * m[pos])
            sizes = self.vocab_sizes[a:b].to(tokens.device)
            blocks.append(torch.remainder(mixed[:, None], sizes[None, :]) + self.offsets[a:b].to(tokens.device))
        return torch.cat(blocks, dim=1)

    def __call__(self, h: torch.Tensor, step: StepInput, cache: ModelCache, index: int,
                 par: Parallel | None = None, stash: list | None = None) -> torch.Tensor:
        """What this layer adds to the streams h [T, hc x hidden] FP32; updates the sequences' PLE state, or with
        stash (GPU, speculative verify) appends what commit needs instead. par: the model's current layout (with the
        peer-to-peer all-reduce once the engine has set it up)."""
        if self.gpu is not None:
            return self._gpu_call(h, step, cache, index, par, stash)
        if stash is not None:
            raise NotImplementedError("the PLE layer's speculative verify runs on the GPU only")
        out = torch.empty_like(h)
        tokens = step.token_ids
        for b in range(len(step.context_lens)):
            q0, q1 = step.query_start[b], step.query_start[b + 1]
            if q1 == q0:
                continue
            slot, ctx = step.state_slots[b], step.context_lens[b]
            prev = cache.ple_tokens[slot] if ctx else torch.full((self.n - 1,), self.eos, dtype=torch.long)
            ids = self.ngram_ids(tokens[q0:q1], prev.to(tokens.device))
            emb = self.table.rows(ids).view(q1 - q0, -1).to(h.device)
            key = grouped_rms_norm(F.linear(emb, self.key_proj.dense), self.norm_key, self.hidden, self.eps)
            value = F.linear(emb, self.value_proj.dense)
            query = grouped_rms_norm(h[q0:q1], self.norm_query, self.hidden, self.eps)
            gate = (key.view(-1, self.hc, self.hidden) * query.view(-1, self.hc, self.hidden)).sum(-1, keepdim=True)
            gate = gate / math.sqrt(self.hidden)
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
            gated = (torch.sigmoid(gate) * value[:, None, :]).reshape(q1 - q0, -1)
            normed = grouped_rms_norm(gated, self.norm_conv, self.hidden, self.eps)
            past = cache.ple_conv[index, slot].float() if ctx else torch.zeros(self.history, normed.shape[1],
                                                                               device=h.device)
            seq = torch.cat((past.to(h.device), normed))
            conv = torch.zeros_like(normed)
            for k in range(self.taps):
                lag = (self.taps - 1 - k) * self.dilation
                conv += self.conv[:, k] * seq[self.history - lag : self.history - lag + (q1 - q0)]
            out[q0:q1] = gated + F.silu(conv)
            cache.ple_conv[index, slot] = seq[-self.history :].to(cache.ple_conv.dtype)
            new_hist = torch.cat((prev.to(tokens.device), tokens[q0:q1].long()))[-(self.n - 1) :]
            cache.ple_tokens[slot] = new_hist.to(cache.ple_tokens.device)
        return out


def _rms(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMS norm in FP32 of the last dimension, times weight (already 1 + w)."""
    f = x.float()
    return f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + eps) * weight


class Indexer:
    """The Qwen Sparse Attention indexer of one attention layer: indexer_heads query heads and one key head of
    indexer_head_dim, from one projection of the block input. Raw keys go into the cache (cache.idx_k on the CPU;
    on the GPU only the pooled block keys stay, see csrc/qsa.cu). A block of
    indexer_compress consecutive tokens has the key k_norm(mean of its raw keys), rotated at the block's first
    position; a query scores a block with sum over heads of relu(q . key) / sqrt(dim) and attends to the tokens of
    its top indexer_budget / indexer_compress complete blocks and of the unfinished last block (selected())."""

    def __init__(self, cfg: TextConfig, ckpt: Checkpoint, p: str, device):
        e = cfg.exp
        self.heads, self.dim, self.eps = e.indexer_heads, e.indexer_head_dim, cfg.rms_norm_eps
        self.budget, self.compress = e.indexer_budget, e.indexer_compress
        self.proj = Linear(ckpt, [Source(f"{p}.index_qk_proj")], torch.float32, device, keep_dense=True)
        self.q_norm = (ckpt.tensor(f"{p}.q_layernorm.weight").float() + 1.0).to(device)
        self.k_norm = (ckpt.tensor(f"{p}.k_layernorm.weight").float() + 1.0).to(device)
        self.proj16 = None
        self.scale = 1.0
        w = self.proj.dense
        top = float(w.abs().max()) if w.numel() else 0.0
        shift = math.floor(math.log2(65504.0 / top)) if top > 0 else 0
        ws = w * 2.0 ** shift
        if w.is_cuda and torch.equal(ws.half().float(), ws):
            from ..ops.kernels import DenseWeight

            self.proj16 = DenseWeight(ws.half())
            self.proj.dense = ws.half()
            self.scale = 2.0 ** -shift
            torch.cuda.empty_cache()

    def prep(self, x: torch.Tensor, cos, sin) -> tuple[torch.Tensor, torch.Tensor]:
        """The GPU path of queries_and_keys for FP16 x: (queries FP16 [T, heads, dim], raw keys FP16 [T, dim]). With
        FP16 weights (the checkpoint's weights times the power of 2 that keeps them all exact in FP16, its largest
        below 65504): one product with FP32 sums (the dense GEMM kernel up to 64 tokens, else cuBLAS tensor cores),
        then seventy_qsa_index_prep with the inverse power of 2; else queries_and_keys."""
        if self.proj16 is None or x.dtype != torch.float16:
            iq, ik = self.queries_and_keys(x, cos, sin)
            return iq.to(torch.float16), ik.to(torch.float16)
        from ..ops import kernels

        if x.shape[0] <= 64:
            qk = kernels.dense_gemm(x, self.proj16)
        else:
            qk = torch.mm(x, self.proj.dense.T, out_dtype=torch.float32)
        return kernels.qsa_index_prep(qk, self.q_norm, cos, sin, self.heads, self.eps, self.scale)

    def query_copies(self, iq: torch.Tensor, x: torch.Tensor, cos, sin) -> None:
        """In a LoRA step whose adapters hold copies of q_layernorm (ops.NORM_HOOK.norm_groups): the queries iq of the
        rows of each such mix from prep on those rows with the mix's norm weight."""
        for rows, (w,) in ops.NORM_HOOK.norm_groups((self.q_norm,)):
            saved, self.q_norm = self.q_norm, w
            try:
                q, _ = self.prep(x.index_select(0, rows), cos.index_select(0, rows), sin.index_select(0, rows))
            finally:
                self.q_norm = saved
            iq[rows] = q

    def queries_and_keys(self, x: torch.Tensor, cos, sin) -> tuple[torch.Tensor, torch.Tensor]:
        """(normed, rotated queries [T, heads, dim], raw keys [T, dim]) of the block input x [T, hidden]."""
        qk = F.linear(x.float(), self.proj.dense.float()) * self.scale
        q = qk[:, : self.heads * self.dim].view(-1, self.heads, self.dim)
        k = qk[:, self.heads * self.dim :]
        q = _rms(q.reshape(-1, self.dim), self.q_norm, self.eps).view(-1, self.heads, self.dim)
        return ops.apply_rotary(q, cos, sin), k

    def selected(self, q: torch.Tensor, keys: torch.Tensor, cos_all, sin_all, first: int) -> torch.Tensor:
        """Token indices [n_q, budget + compress - 1] (-1: none) that the queries q [n_q, heads, dim] at positions
        first .. first + n_q - 1 attend to, from the raw keys [ctx, dim] of the sequence and the rotary tables of
        every position: all visible tokens while they fit in whole blocks of the budget, else the tokens of the best
        blocks and of the unfinished last block."""
        n_q, ctx = q.shape[0], keys.shape[0]
        c = self.compress
        top = self.budget // c
        width = self.budget + c - 1
        dev = keys.device
        visible = first + torch.arange(n_q, device=dev) + 1
        idx = torch.arange(width, device=dev)
        out = torch.where(idx[None, :] < visible[:, None], idx[None, :], -1)
        long = visible // c > top
        if not bool(long.any()):
            return out
        blocks = ctx // c
        pooled = keys[: blocks * c].float().view(blocks, c, self.dim).mean(1)
        pooled = _rms(pooled, self.k_norm, self.eps)
        starts = torch.arange(blocks, device=dev) * c
        pooled = ops.apply_rotary(pooled[:, None], cos_all[starts], sin_all[starts])[:, 0]
        rows = torch.nonzero(long).reshape(-1)
        scores = torch.relu(torch.einsum("qhd,bd->qbh", q[rows].float(), pooled.float())).sum(-1) / math.sqrt(self.dim)
        nb = visible[rows] // c
        scores = scores.masked_fill(torch.arange(blocks, device=dev)[None, :] >= nb[:, None], float("-inf"))
        best = torch.topk(scores, top, dim=1).indices
        tok = (best[:, :, None] * c + torch.arange(c, device=dev)).reshape(rows.numel(), -1)
        tail = nb[:, None] * c + torch.arange(c - 1, device=dev)[None, :]
        tail = torch.where(tail < visible[rows][:, None], tail, -1)
        out[rows] = torch.cat((tok, tail), dim=1).to(out.dtype)
        return out


def seq_parts(step: StepInput, groups: list) -> list[tuple[list[int], list[int], object]]:
    """The sequences of a step split by the norm copies of their rows: [(sequence indices, their token rows, the
    weights of norm_rows or None for the sequences without copies)]. A sequence's rows share one mix."""
    starts = step.query_start
    owner = {}
    for b in range(len(starts) - 1):
        for r in range(starts[b], starts[b + 1]):
            owner[r] = b
    parts, taken = [], set()
    for _, ts, eff in groups:
        seqs = sorted({owner[r] for r in ts})
        taken.update(seqs)
        parts.append((seqs, [r for b in seqs for r in range(starts[b], starts[b + 1])], eff))
    rest = [b for b in range(len(starts) - 1) if b not in taken]
    if rest:
        parts.append((rest, [r for b in rest for r in range(starts[b], starts[b + 1])], None))
    return parts


class ExpAttention:
    """Gated full attention with the QSA indexer. On the GPU (head size 256), the QSA kernels (_kernels). Elsewhere
    (the reference path), each query attends to the tokens Indexer.selected gives, in chunks of QUERY_CHUNK queries
    over the gathered keys and values (PyTorch), with the raw indexer keys per token in the cache."""

    def _pool_copies(self, pool, raw: torch.Tensor, step: StepInput, groups: list) -> None:
        """The indexer's pooled keys and rings with copies of k_layernorm (groups: norm_rows): pool (qsa_pool of
        the layer) on each part of the step's sequences (seq_parts) with its norm weight, the model's for the
        sequences without copies (a block's pooled key and a ring depend on their own sequence only)."""
        import itertools

        dev = raw.device
        for seqs, rows, eff in seq_parts(step, groups):
            idx = torch.tensor(seqs, device=dev)
            counts = [step.query_start[b + 1] - step.query_start[b] for b in seqs]
            starts = torch.tensor([0, *itertools.accumulate(counts)], dtype=torch.int32, device=dev)
            pool(raw.index_select(0, torch.tensor(rows, device=dev)), self.indexer.k_norm if eff is None else eff[0],
                 step.state_slots_t.index_select(0, idx), step.block_tables.index_select(0, idx), starts,
                 step.context_lens_t.index_select(0, idx), len(rows))

    def __init__(self, cfg: TextConfig, ckpt: Checkpoint, p: str, par: Parallel, dtype, device, keep_dense):
        self.attn = AttentionLayer(cfg, ckpt, p, par, dtype, device, keep_dense)
        self.indexer = Indexer(cfg, ckpt, f"{p}.indexer", device)
        self.cfg = cfg
        self.peer = None
        groups = kv_groups(cfg.num_heads, cfg.num_kv_heads, par.size)
        if groups is not None:
            group = next(g for g in groups if par.rank in g)
            if len(group) == 2:
                peer = group[1 - group.index(par.rank)]
                self.peer = (peer, head_split(cfg.num_heads, cfg.num_kv_heads, peer, par.size).local_own[0])

    def _merge(self, par: Parallel, split: int):
        """The merge of the shares of a KV split group for kernels.qsa_attention: with the peer-to-peer all-reduce
        and two ranks per group, seventy_ar_attn_merge; else the parts of every rank of the group through NCCL
        (attention_partial, all_gather on par.kv_group, attention_merge)."""
        from ..ops import kernels

        own0, own1 = self.attn.own
        own = own1 - own0

        def merge(ws, qkv, rows, hq, splits):
            if par.custom is not None and self.peer is not None:
                out = torch.empty(rows, own * 256, dtype=torch.float16, device=ws.device)
                return par.custom.attn_merge(out, ws, qkv, rows, hq, splits, own0, own, *self.peer)
            part = kernels.attention_partial(ws, rows, hq, splits)
            parts = torch.empty(split, *part.shape, dtype=part.dtype, device=part.device)
            torch.distributed.all_gather_into_tensor(parts, part, group=par.kv_group)
            return kernels.attention_merge(parts, qkv, own0, own)

        return merge

    def _kernels(self, x, step: StepInput, cache: ModelCache, layer: int, cos, sin, par: Parallel) -> torch.Tensor:
        """The GPU path: attn_prep (queries, keys and values into the cache), the indexer queries and raw keys, then
        csrc/qsa.cu (pooled block keys from the raw keys and the slot's ring, selected positions in chunks of
        SELECT_ROWS rows (prefill: block scores from cuBLAS), sparse attention with the output gate). With a split
        KV cache (cache.kv_split > 1) the rank keeps and attends over its share of the tokens for all query heads of
        its KV head, and the shares merge into the output of its own heads (_merge)."""
        from ..ops import kernels

        a, e = self.attn, self.cfg.exp
        t = x.shape[0]

        def pool(raw, k_norm, slots_t, tables, starts, lens, tokens):
            kernels.qsa_pool(cache.pooled[layer], raw, cache.idx_ring[layer], slots_t, cache.positions, tables, starts,
                             lens, tokens, k_norm, a.inv_freq, a.section, self.cfg.rotary_dim, e.indexer_compress,
                             cache.block_size, self.indexer.eps, rope_scale=a.rope_scale)

        def index():
            iq, raw = self.indexer.prep(x, cos, sin)
            hook = ops.NORM_HOOK
            if hook is not None:
                self.indexer.query_copies(iq, x, cos, sin)
                groups = hook.norm_rows((self.indexer.k_norm,))
                if groups:
                    self._pool_copies(pool, raw, step, groups)
                    return iq
            pool(raw, self.indexer.k_norm, step.state_slots_t, step.block_tables, step.query_start_t,
                 step.context_lens_t, t)
            return iq

        side = None
        if INDEXER_SIDE and t <= PREFILL_ROWS:
            from .layers import side_stream

            cur = torch.cuda.current_stream(x.device)
            side = side_stream(x.device, 4)
            side.wait_stream(cur)
            with torch.cuda.stream(side):
                iq16 = index()
        qkv = a.qkv(x)
        ks, vs = cache.k_scale.get(layer), cache.v_scale.get(layer)
        g, part = cache.kv_split, cache.kv_part
        merge = self._merge(par, g) if g > 1 else None
        q = kernels.attn_prep(qkv, a.q_norm, a.k_norm, step.positions, a.inv_freq, a.section, step.kv_slots_t,
                              cache.k[layer], cache.v[layer], a.heads, a.kv_heads, a.eps, ks, vs,
                              rope_scale=a.rope_scale, kv_split=g, kv_part=part)
        if ops.NORM_HOOK is not None:
            a._norm_copies(q, qkv, step, cache, layer, ks, vs, g, part)
        if side is not None:
            cur.wait_stream(side)
            if not torch.cuda.is_current_stream_capturing():
                iq16.record_stream(cur)
        else:
            iq16 = index()
        top = e.indexer_budget // e.indexer_compress
        ld = select_blocks(cache, step, e.indexer_compress)
        parts = []
        if t > PREFILL_ROWS and step.query_start and len(step.query_start) == len(step.context_lens) + 1:
            most = prefill_key_blocks(cache, step, e.indexer_compress)
            pooled = cache.pooled[layer]
            pool = torch.empty(most, pooled.shape[-1], dtype=pooled.dtype, device=x.device)
            room = select_score_values(most)
            for b in range(len(step.context_lens)):
                q0, q1 = step.query_start[b], step.query_start[b + 1]
                if q1 == q0:
                    continue
                blocks = (step.context_lens[b] + q1 - q0) // e.indexer_compress
                keys = self._pooled_keys(cache, layer, step, b, blocks, pool[:blocks])
                rows = select_prefill_rows(blocks)
                for r0 in range(q0, q1, SELECT_ROWS):
                    r1 = min(q1, r0 + SELECT_ROWS)
                    ws = torch.empty(room, dtype=torch.float32, device=x.device)
                    sels = [kernels.qsa_select_prefill(iq16[s0:min(r1, s0 + rows)], keys, step.query_start_t,
                                                       step.context_lens_t, e.indexer_compress, top, s0, scores=ws)
                            for s0 in range(r0, r1, rows)]
                    del ws
                    sel = sels[0] if len(sels) == 1 else torch.cat(sels)
                    parts.append(kernels.qsa_attention(q[r0:r1], qkv[r0:r1], cache.k[layer], cache.v[layer], ks, vs,
                                                       sel, step.block_tables, step.query_start_t, a.scale, row0=r0,
                                                       kv_split=g, kv_part=part, merge=merge))
        else:
            for r0 in range(0, t, SELECT_ROWS):
                r1 = min(t, r0 + SELECT_ROWS)
                sel = kernels.qsa_select(iq16[r0:r1], cache.pooled[layer], step.block_tables, step.query_start_t,
                                         step.context_lens_t, e.indexer_compress, top, ld, cache.block_size, row0=r0)
                parts.append(kernels.qsa_attention(q[r0:r1], qkv[r0:r1], cache.k[layer], cache.v[layer], ks, vs, sel,
                                                   step.block_tables, step.query_start_t, a.scale, row0=r0,
                                                   kv_split=g, kv_part=part, merge=merge))
        o = parts[0] if len(parts) == 1 else torch.cat(parts)
        return a.o_proj(o if g > 1 else a._owned(o))

    def _pooled_keys(self, cache: ModelCache, layer: int, step: StepInput, b: int, blocks: int,
                     out: torch.Tensor) -> torch.Tensor:
        """The pooled block keys [blocks, dim] of blocks 0 .. blocks - 1 of sequence b, from the paged cache, written
        to out (a tensor of that shape). Each cache block holds block_size // compress pooled keys, so key i is row
        i % per of the pooled keys of table block i // per (per = block_size // compress)."""
        pooled = cache.pooled[layer]
        per = cache.block_size // self.cfg.exp.indexer_compress
        table = step.block_tables[b, : -(-blocks // per)].to(pooled.device).long()
        idx = (table[:, None] * per + torch.arange(per, device=pooled.device)).view(-1)[:blocks]
        return torch.index_select(pooled.view(-1, pooled.shape[-1]), 0, idx, out=out)

    def __call__(self, x, step: StepInput, cache: ModelCache, layer: int, rope, slots, model) -> torch.Tensor:
        a = self.attn
        t, d = x.shape[0], a.head_dim
        cos, sin = rope
        if x.is_cuda and d == 256:
            return self._kernels(x, step, cache, layer, cos, sin, model.par)
        iq, ik = self.indexer.queries_and_keys(x, cos, sin)
        cache.idx_k[layer].view(-1, cache.idx_k[layer].shape[-1])[slots] = ik.to(cache.idx_k[layer].dtype)
        qkv = a.qkv(x)
        qg = qkv[:, : 2 * d * a.heads].view(t, a.heads, 2, d)
        q = qg[:, :, 0].contiguous()
        gate = qg[:, :, 1].reshape(t, a.heads * d)
        k = qkv[:, 2 * d * a.heads : 2 * d * a.heads + d * a.kv_heads].contiguous()
        v = qkv[:, 2 * d * a.heads + d * a.kv_heads :].reshape(t, a.kv_heads, d)
        q = ops.rms_norm(q.view(-1, d), a.q_norm, a.eps)[0].view(t, a.heads, d)
        k = ops.rms_norm(k.view(-1, d), a.k_norm, a.eps)[0].view(t, a.kv_heads, d)
        q = ops.apply_rotary(q, cos, sin)
        k = ops.apply_rotary(k, cos, sin)
        ks, vs = cache.k_scale.get(layer), cache.v_scale.get(layer)
        ops.write_kv(cache.k[layer], cache.v[layer], k, v, slots, ks, vs)
        out = torch.empty(t, a.heads, d, dtype=x.dtype, device=x.device)
        bs = step.block_size
        group = a.heads // a.kv_heads
        for b in range(len(step.context_lens)):
            q0, q1 = step.query_start[b], step.query_start[b + 1]
            if q1 == q0:
                continue
            before = step.context_lens[b]
            ctx = before + (q1 - q0)
            table = step.block_tables[b]
            pos = torch.arange(ctx, device=x.device)
            flat = table[pos // bs].long() * bs + pos % bs
            keys_i = cache.idx_k[layer].view(-1, cache.idx_k[layer].shape[-1])[flat]
            cos_all, sin_all = model.position_rope(cache, step, b, ctx)
            for c0 in range(q0, q1, QUERY_CHUNK):
                c1 = min(q1, c0 + QUERY_CHUNK)
                sel = self.indexer.selected(iq[c0:c1], keys_i, cos_all, sin_all, before + (c0 - q0))
                valid = sel >= 0
                rows = flat[sel.clamp(min=0).long()].reshape(-1)
                kk = _read_cache(cache.k[layer], ks, rows).float().view(c1 - c0, -1, a.kv_heads, d)
                vv = _read_cache(cache.v[layer], vs, rows).float().view(c1 - c0, -1, a.kv_heads, d)
                qg = q[c0:c1].float().view(c1 - c0, a.kv_heads, group, d)
                scores = torch.einsum("qgrd,qkgd->qgrk", qg, kk) * a.scale
                scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
                o = torch.einsum("qgrk,qkgd->qgrd", torch.softmax(scores, dim=-1), vv)
                out[c0:c1] = o.reshape(c1 - c0, a.heads, d).to(x.dtype)
        o = ops.sigmoid_gate(out.reshape(t, a.heads * d), gate)
        return a.o_proj(a._owned(o))


STREAMS = -2
SP_ROWS = int(os.environ.get("SEVENTY_SP_ROWS", "256"))
"""Prefill steps with at least this many rows on several GPUs split the streams by rows (_forward_sp); 0 turns it
off (SEVENTY_SP_ROWS)."""
QUERY_CHUNK = 64
SELECT_ROWS = 256
SELECT_SCORE_BYTES = 64 << 20
"""The most bytes of block scores that one prefill selection call holds (select_prefill_rows). Up to 262,144 tokens
of context, SELECT_ROWS rows fit; at 1,048,576 tokens, 64 rows (64 MiB instead of 256 MiB for 256 rows). The score
workspace of a prompt step has the size of the longest context (select_score_values, prefill_key_blocks)."""
PREFILL_ROWS = 64
INDEXER_SIDE = os.environ.get("SEVENTY_INDEXER_SIDE", "1") == "1"
"""Steps of up to PREFILL_ROWS rows run each attention layer's indexer (its queries and pooled keys) on a side stream
of the device, beside the QKV product (SEVENTY_INDEXER_SIDE)."""


def select_blocks(cache: ModelCache, step: StepInput, compress: int) -> int:
    """The row length (pooled key blocks) of the score matrix of kernels.qsa_select: the most blocks that a row of the
    step can see, which is the width of the step's block tables (in a CUDA graph, the captured width for the longest
    context) times the tokens per cache block, never more than the whole cache. A row scores only the blocks it
    sees, so a longer row only takes memory (FP32 per row and block) and thread blocks that end at once: with a cache
    of millions of tokens, the whole cache as the row length took hundreds of MiB per step and tens of thousands of
    empty thread blocks per row."""
    return max(1, min(cache.num_blocks, step.block_tables.shape[1]) * cache.block_size // compress)


def prefill_key_blocks(cache: ModelCache, step: StepInput, compress: int) -> int:
    """The pooled key blocks that the buffers of a prefill selection (ExpAttention._kernels) hold: the blocks of the
    longest context of the cache (cache.max_context), or of the step's longest sequence when that is more. Every
    prompt step then holds the buffers of a prompt at the longest context: the engine's profile reads short prompts
    and measures them as they are at the longest context (FP16 keys and FP32 scores: 128 MiB at 1,048,576 tokens)."""
    step_blocks = max(((step.context_lens[b] + step.query_start[b + 1] - step.query_start[b]) // compress
                       for b in range(len(step.context_lens))), default=0)
    return max(1, step_blocks, cache.max_context // compress)


def select_score_values(blocks: int) -> int:
    """The FP32 values of a score workspace for kernels.qsa_select_prefill calls of select_prefill_rows(n) rows on n
    <= blocks pooled key blocks: the most values that such a call scores."""
    edge = SELECT_SCORE_BYTES // (4 * SELECT_ROWS)
    return max(SELECT_ROWS * min(blocks, edge), select_prefill_rows(blocks) * blocks)


def select_prefill_rows(blocks: int) -> int:
    """Rows per kernels.qsa_select_prefill call for a sequence with this many pooled key blocks: SELECT_ROWS, or
    fewer (whole tiles of 32 rows of the score kernel, at least one) so that the FP32 scores of one call (rows x
    blocks x 4 bytes) stay within SELECT_SCORE_BYTES. Each row selects from its own scores, so the parts give the same
    positions as one call over all rows."""
    fit = SELECT_SCORE_BYTES // (4 * max(1, blocks))
    return max(32, min(SELECT_ROWS, fit // 32 * 32))


def _read_cache(c: torch.Tensor, scale: torch.Tensor | None, flat: torch.Tensor) -> torch.Tensor:
    rows = c.view(-1, *c.shape[2:])[flat]
    if scale is None:
        return rows
    return ops.reference.dequantize_kv(rows, scale.view(-1, *scale.shape[2:])[flat])


class ExpLayer:
    def __init__(self, cfg: TextConfig, ckpt: Checkpoint, index: int, par: Parallel, dtype, device, keep_dense, eos,
                 prefix: str | None = None, kind: str | None = None):
        """Layer index of the model (prefix: the checkpoint prefix and kind of a layer outside the model's layers,
        such as the MTP layer)."""
        p = prefix or f"{ckpt.text_prefix}layers.{index}"
        self.kind = kind or cfg.layer_types[index]
        if self.kind in ("full_attention", "indexed_attention"):
            self.kind = "full_attention"
            self.mixer = ExpAttention(cfg, ckpt, f"{p}.self_attn", par, dtype, device, keep_dense)
        else:
            self.mixer = GatedDeltaNetLayer(cfg, ckpt, f"{p}.linear_attn", par, dtype, device, keep_dense)
        self.mlp = MoE(cfg, ckpt, f"{p}.mlp", par, dtype, device, keep_dense)
        self.attn_hc = HyperConnection(cfg, ckpt, f"{p}.attn_hyper_connection", dtype, device)
        self.mlp_hc = HyperConnection(cfg, ckpt, f"{p}.mlp_hyper_connection", dtype, device)
        self.ple = (PLE(cfg, ckpt, f"{p}.ple", device, dtype, eos, par, last=index == cfg.exp.ple_layers[-1])
                    if index in cfg.exp.ple_layers else None)


class Qwen4ExpTextModel(Qwen35TextModel):
    def __init__(self, cfg: ModelConfig, ckpt: Checkpoint, device: torch.device | str,
                 dtype: torch.dtype = torch.float16, par: Parallel = SINGLE, layers: int | None = None,
                 keep_dense: bool = False):
        t = cfg.text
        self.cfg, self.par, self.dtype, self.device = t, par, dtype, torch.device(device)
        p = ckpt.text_prefix
        v0, v1 = par.span(t.vocab_size, VOCAB_ALIGN)
        self.vocab_span = (v0, v1)
        self.vocab_parts = [Parallel(r, par.size).span(t.vocab_size, VOCAB_ALIGN) for r in range(par.size)]
        self.lora_sites(t.hidden_size, t.vocab_size)
        self.embed, self.embed_gguf = load_embedding(ckpt, f"{p}embed_tokens", v0, v1, dtype, device)
        eos = t.eos_token_ids[0] if t.eos_token_ids else 0
        count = t.num_layers if layers is None else layers
        self.layers = [ExpLayer(t, ckpt, i, par, dtype, device, keep_dense, eos) for i in range(count)]
        self.prefill_stage = link_prefill_stage([layer.mlp for layer in self.layers])
        link_prefetch([layer.mlp for layer in self.layers])
        half = t.rotary_dim // 2
        inv_freq, self.rope_scale = frequencies(t)
        self.inv_freq = inv_freq.to(device)
        idx = torch.arange(half)
        axis = torch.zeros(half, dtype=torch.long)
        axis[(idx % 3 == 1) & (idx < 3 * t.mrope_section[1])] = 1
        axis[(idx % 3 == 2) & (idx < 3 * t.mrope_section[2])] = 2
        self.rope_axis = axis.to(device)
        for layer in self.layers:
            if layer.kind == "full_attention":
                layer.mixer.attn.inv_freq = self.inv_freq
                layer.mixer.attn.rope_scale = self.rope_scale
        self._gdn_and_loop(ckpt, device, dtype, t.hidden_size * t.exp.hc_count)
        self.mixer = HyperConnection(t, ckpt, f"{p}hyper_connection_mixer", dtype, device, combine=False)
        self.lm_head_packed = gguf_head(ckpt, "lm_head", v0, v1, dtype, device)
        self.lm_head = None
        if self.lm_head_packed is not None:
            pass
        elif ckpt.is_nvfp4("lm_head"):
            nv = Linear(ckpt, [Source("lm_head", ((v0, v1),))], dtype, device, keep_dense=self.device.type != "cuda")
            self.lm_head, self.lm_head_packed = nv.dense, nv.gemm
        else:
            self.lm_head = to_device(_to_dtype(ckpt.linear_part("lm_head", rows=(v0, v1)), dtype), device)
        if self.lm_head is not None and self.device.type == "cuda" and dtype == torch.float16:
            from ..ops.kernels import DenseWeight
            from .layers import DENSE_Q8

            q8 = Linear.dense_q8(self.lm_head) if DENSE_Q8 else None
            self.lm_head_packed = q8 if q8 is not None else DenseWeight(self.lm_head)
            self.lm_head = None
            torch.cuda.empty_cache()

    def lora_norms(self) -> dict[str, tuple[torch.Tensor, float]]:
        """The norms whose whole copies LoRA adapters can hold (Qwen35TextModel.lora_norms): the hyper-connection
        norms of each layer and of the final mix (hc_call), the attention q/k norms (ExpAttention: attn_prep again on
        the adapter rows), the indexer's q_layernorm (Indexer.query_copies) and k_layernorm (_pool_copies), the Gated
        DeltaNet norm and the PLE norms (PLE._gpu_call)."""
        out = {"hyper_connection_mixer.hc_norm": (self.mixer.norm, 1.0)}
        for i, layer in enumerate(self.layers):
            p = f"layers.{i}"
            out[f"{p}.attn_hyper_connection.hc_norm"] = (layer.attn_hc.norm, 1.0)
            out[f"{p}.mlp_hyper_connection.hc_norm"] = (layer.mlp_hc.norm, 1.0)
            m = layer.mixer
            if isinstance(m, ExpAttention):
                out[f"{p}.self_attn.q_norm"], out[f"{p}.self_attn.k_norm"] = (m.attn.q_norm, 1.0), (m.attn.k_norm, 1.0)
                out[f"{p}.self_attn.indexer.q_layernorm"] = (m.indexer.q_norm, 1.0)
                out[f"{p}.self_attn.indexer.k_layernorm"] = (m.indexer.k_norm, 1.0)
            elif isinstance(m, GatedDeltaNetLayer):
                out[f"{p}.linear_attn.norm"] = (m.norm, 0.0)
            if layer.ple is not None:
                for name in ("norm_key", "norm_query", "norm_conv"):
                    out[f"{p}.ple.{name}"] = (getattr(layer.ple, name), 1.0)
        return out

    def read_error(self) -> str | None:
        """The reason of a failed read of weight rows that stay in their files (the n-gram table, --ngram-table mapped
        or stream) since the last call, or None. Call after the step synchronized."""
        problem = None
        for layer in self.layers:
            if layer.ple is not None:
                problem = layer.ple.read_error() or problem
        return problem

    def _inject(self, h: torch.Tensor, y: torch.Tensor, inject: torch.Tensor) -> torch.Tensor:
        """h + the block output y added to every stream with its injection weight."""
        if h.is_cuda and y.dtype == torch.float16:
            from ..ops import kernels

            return kernels.hc_inject(h, y, inject, self.cfg.exp.hc_count)
        return h + (y.float()[:, None, :] * inject[:, :, None]).reshape(h.shape)

    def position_rope(self, cache: ModelCache, step: StepInput, b: int, ctx: int):
        """cos and sin of every position 0 .. ctx - 1 of sequence b, from the positions the cache keeps per token."""
        bs = step.block_size
        pos = torch.arange(ctx, device=cache.positions.device)
        flat = step.block_tables[b][pos // bs].long().to(cache.positions.device) * bs + pos % bs
        positions = cache.positions.view(-1, 3)[flat].T.long()
        inv_freq = self.inv_freq.cpu() if positions.device.type == "cpu" else self.inv_freq
        cos, sin = ops.rotary_cos_sin(positions, inv_freq, self.cfg.mrope_section)
        return cos * self.rope_scale, sin * self.rope_scale

    @torch.inference_mode()
    def forward(self, step: StepInput, cache: ModelCache, capture: tuple[int, ...] = (), stash: dict | None = None,
                top: int = 0):
        """Run one step. Returns the logits of step.logit_rows (or head_top) and the captured streams: layer i in
        capture gives the streams after layer i, STREAMS the streams after the last layer (before the final mix,
        the MTP layer's input) and FINAL the final mix (the LM head's input), each for all rows.

        With stash (a dict, speculative verify): the Gated DeltaNet layers leave their state unchanged and keep their
        in_proj outputs, and the PLE layers leave their state unchanged and keep their inputs; commit() then writes
        both states for the accepted rows."""
        t = self.cfg
        e = t.exp
        x0 = self.lora_embedding(step.token_ids, self.embed_tokens(step.token_ids)).float()
        for start, rows in step.embeds.items():
            x0[start : start + rows.shape[0]] = rows.float()
        if x0.is_cuda:
            from ..ops import kernels

            rope = kernels.rope_cos_sin(step.positions, self.rope_axis, self.inv_freq, self.rope_scale)
        else:
            cos, sin = ops.rotary_cos_sin(step.positions, self.inv_freq, t.mrope_section)
            rope = (cos * self.rope_scale, sin * self.rope_scale)
        if x0.is_cuda:
            slots = step.kv_slots_t.long()
        else:
            slots = ops.kv_slots(step.query_start, step.context_lens, step.block_tables, step.block_size)
        cache.positions.view(-1, 3)[slots] = step.positions.T.to(cache.positions.dtype)
        if x0.is_cuda and stash is None and self.splits(x0.shape[0]) and ops.NORM_HOOK is None:
            return self._forward_sp(step, cache, capture, top, x0, rope, slots)
        h = x0.repeat(1, e.hc_count)
        captured = {}
        if stash is not None and self.gdn_params is not None:
            stash["y_all"] = torch.empty(len(self.gdn_slot), h.shape[0], self.gdn[0].in_proj.out_features,
                                         dtype=torch.float16, device=h.device)
        ple_stash = [] if stash is not None else None
        run = (step, cache, rope, slots, stash, ple_stash)
        if self.loop is None:
            last = len(self.layers) - 1
            self._tap_into = captured
            self._tap_layers = {i for i in capture if 0 <= i < last} if self.tap else ()
            for i in range(len(self.layers)):
                h = self._exp_layer(i, i, h, *run)
                if i in capture and i not in self._tap_layers:
                    captured[i] = h.clone()
            self._tap_layers = ()
            self._tap_into = None
        else:
            h = self._looped(h, run, capture, captured)
        if h.is_cuda:
            join_prefetch(h.device)
        if ple_stash:
            stash["ple"] = ple_stash
        if STREAMS in capture:
            captured[STREAMS] = h
        x, _ = hc_call(self.mixer, h)
        x = x.to(self.dtype)
        if FINAL in capture:
            captured[FINAL] = x
        self._taps(captured)
        if top:
            with self.head_rows():
                return self.head_top(x[step.logit_rows], top), captured
        with self.head_rows():
            return self.logits(x[step.logit_rows], host=step.all_logits), captured

    tap = False
    _tap_layers = ()
    _tap_into = None
    """The captured tensors of the step that runs (forward): set for its layer loop only, so that no step's tensors
    stay referenced by the model after it (one GPU, MTP drafter: the step's FP32 streams, 335,544,320 bytes for
    Flash-Next at 8192 rows, stayed allocated until the next prompt step and through the MTP layer's pass)."""

    def _taps(self, captured: dict) -> None:
        """With tap (the features of a DFlash2 drafter, hidden_size values per layer, as RadixArk's drafters for
        Qwen4 read them): layer i gives the mixed input of the attention of layer i + 1 (its attn_hc read of the
        streams after layer i; the final mix after the last layer). The plain forward takes it from layer i + 1;
        here the streams captured by the other paths become it."""
        if not self.tap:
            return
        for i in [k for k in captured if k >= 0 and captured[k].shape[-1] != self.cfg.hidden_size]:
            h = captured[i]
            v, _ = self.layers[i + 1].attn_hc(h) if i + 1 < len(self.layers) else self.mixer(h)
            captured[i] = v.to(self.dtype)

    def _exp_layer(self, i: int, ci: int, h: torch.Tensor, step: StepInput, cache: ModelCache, rope, slots, stash,
                   ple_stash) -> torch.Tensor:
        """Layer i on the streams h (FP32 [rows, hc_count x hidden]), with the cache and state of index ci; returns
        the new streams."""
        e, layer = self.cfg.exp, self.layers[i]
        if layer.ple is not None:
            h = h + layer.ple(h, step, cache, e.ple_layers.index(i), self.par, ple_stash)
        x, inject = hc_call(layer.attn_hc, h)
        xin = x.to(self.dtype)
        if i - 1 in self._tap_layers:
            self._tap_into[i - 1] = xin
        if layer.kind == "full_attention":
            y = layer.mixer(xin, step, cache, ci, rope, slots, self)
        elif stash is not None:
            y = layer.mixer(xin, step, cache, ci, rope, slots, stash, self.gdn_slot[ci])
        else:
            y = layer.mixer(xin, step, cache, ci, rope, slots)
        h = self._inject(h, self.par.all_reduce(y), inject)
        x, inject = hc_call(layer.mlp_hc, h)
        return self._inject(h, self.par.all_reduce(layer.mlp(x.to(self.dtype))), inject)

    def _looped(self, h: torch.Tensor, run: tuple, capture: tuple[int, ...], captured: dict) -> torch.Tensor:
        """The layers of a looped model (seventy/model/loop.py) on the streams h: the prelude, the core layers in every
        pass (pass 0 from the adapter's entry0 when it has one; each pass after the first from its entry, through its
        mixers, with its own caches and low-rank terms, then through its exit when the adapter has exits), LoopCD and
        the coda (with its low-rank terms). Core layers capture their last pass. The layers add their
        outputs to h in place, so the anchor is a copy; each pass's output stays as it is (the next pass starts from
        a new tensor, its entry's)."""
        lp, ad = self.cfg.loop, self.loop
        core = range(lp.core_start, lp.core_end)
        last = lp.passes - 1
        try:
            for i in range(lp.core_start):
                ACTIVE_LORA.clear()
                ACTIVE_LORA.update(ad.terms.get((None, i), {}))
                h = self._exp_layer(i, i, h, *run)
                if i in capture:
                    captured[i] = h.clone()
            anchor = h.clone()
            if ad.entry0 is not None:
                h = ad.entry0(anchor)
            for i in core:
                ACTIVE_LORA.clear()
                ACTIVE_LORA.update(ad.terms.get((0, i), {}))
                h = self._exp_layer(i, i, h, *run)
                if last == 0 and i in capture:
                    captured[i] = h.clone()
            m = ref = h
            for p in range(1, lp.passes):
                ref, h = m, ad.entries[p - 1](anchor, m)
                mixers = ad.mixers[p - 1]
                state = mixers.prepare(m) if mixers is not None else None
                for j, i in enumerate(core):
                    if mixers is not None:
                        h = mixers.stream(j, h, state)
                    ACTIVE_LORA.clear()
                    ACTIVE_LORA.update(ad.terms.get((p, i), {}))
                    h = self._exp_layer(i, lp.visit_index(p, i), h, *run)
                    if p == last and i in capture:
                        captured[i] = h.clone()
                m = ad.exits[p - 1](m, h) if ad.exits else h
            h = loop_cd(m, ref, ad.omega) if ad.omega else m
            for i in range(lp.core_end, len(self.layers)):
                ACTIVE_LORA.clear()
                ACTIVE_LORA.update(ad.terms.get((None, i), {}))
                h = self._exp_layer(i, i, h, *run)
                if i in capture:
                    captured[i] = h.clone()
        finally:
            ACTIVE_LORA.clear()
        return h

    def splits(self, rows: int) -> bool:
        """Whether a step of rows rows without a stash (a prompt step, or a decode step outside the row-invariant
        mode) splits its streams by rows (_forward_sp): several GPUs, no loop adapter, at least SP_ROWS rows (in the
        row-invariant mode more than kernels.ROW_INVARIANT_ROWS rows per GPU) and the PLE tables on the GPUs. Only
        the rows and the engine's settings decide it; in the row-invariant mode the rows of a prompt step follow
        from the prompt's length and the prefill budget (Scheduler single_prefill, exact_reuse)."""
        from ..ops import kernels

        return (self.loop is None and self.par.size > 1 and 0 < SP_ROWS <= rows
                and (not kernels.ROW_INVARIANT or -(-rows // self.par.size) > kernels.ROW_INVARIANT_ROWS)
                and all(layer.ple is None or layer.ple.gpu is not None for layer in self.layers))

    def _forward_sp(self, step: StepInput, cache: ModelCache, capture: tuple[int, ...], top: int, x0: torch.Tensor,
                    rope, slots):
        """forward for a prefill step on several GPUs with the streams split by rows (sequence parallel): rank r
        keeps the streams of rows r S .. (r + 1) S - 1 (S = ceil(rows / ranks); rows past the step are zeros) and runs
        the hyper-connections, the injections and the PLE gates only for them, which every rank ran for all rows
        before (about a third of a prefill step). Each block input is all-gathered for the block, and the block's
        partial sums go back with a reduce-scatter instead of an all-reduce (the same NCCL traffic;
        parallel.reduce_scatter_sum, NCCL's sums also in the prompt steps of the row-invariant mode). The PLE layer
        gathers its gates and runs the rest for all rows; captured streams are gathered."""
        par, e = self.par, self.cfg.exp
        rows = x0.shape[0]
        share = -(-rows // par.size)
        r0, r1 = min(rows, par.rank * share), min(rows, (par.rank + 1) * share)

        def gather(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty(share * par.size, *x.shape[1:], dtype=x.dtype, device=x.device)
            torch.distributed.all_gather_into_tensor(out, x.contiguous())
            return out[:rows]

        def scatter(y: torch.Tensor) -> torch.Tensor:
            if y.shape[0] != share * par.size:
                y = torch.cat((y, y.new_zeros(share * par.size - y.shape[0], *y.shape[1:])))
            out = torch.empty(share, *y.shape[1:], dtype=y.dtype, device=y.device)
            return reduce_scatter_sum(out, y)

        h = torch.zeros(share, e.hc_count * x0.shape[1], dtype=torch.float32, device=x0.device)
        h[: r1 - r0] = x0[r0:r1].repeat(1, e.hc_count)
        captured = {}
        taps = {i for i in capture if 0 <= i < len(self.layers) - 1} if self.tap else set()
        for i, layer in enumerate(self.layers):
            if layer.ple is not None:
                h = h + layer.ple._gpu_call(h, step, cache, e.ple_layers.index(i), self.par, shard=(r0, r1, gather))
            x, inject = layer.attn_hc(h)
            xin = gather(x.to(self.dtype))
            if i - 1 in taps:
                captured[i - 1] = xin
            if layer.kind == "full_attention":
                y = layer.mixer(xin, step, cache, i, rope, slots, self)
            else:
                y = layer.mixer(xin, step, cache, i, rope, slots)
            h = self._inject(h, scatter(y), inject)
            x, inject = layer.mlp_hc(h)
            h = self._inject(h, scatter(layer.mlp(gather(x.to(self.dtype)))), inject)
            if i in capture and i not in taps:
                captured[i] = gather(h)
        if STREAMS in capture:
            captured[STREAMS] = gather(h)
        x, _ = self.mixer(h)
        x = gather(x.to(self.dtype))
        if FINAL in capture:
            captured[FINAL] = x
        self._taps(captured)
        if top:
            with self.head_rows():
                return self.head_top(x[step.logit_rows], top), captured
        with self.head_rows():
            return self.logits(x[step.logit_rows], host=step.all_logits), captured

    @torch.inference_mode()
    def commit(self, step: StepInput, cache: ModelCache, stash: dict, commit_lens: torch.Tensor) -> None:
        """After a speculative verify step: the Gated DeltaNet states (Qwen35TextModel.commit) and the PLE token and
        convolution states as if only the first commit_lens[b] new tokens of every sequence had run."""
        ple = stash.pop("ple", ())
        super().commit(step, cache, stash, commit_lens)
        from ..ops import kernels

        for layer, index, tokens, normed in ple:
            tok = cache.ple_tokens if layer.last else cache.ple_tokens.clone()
            kernels.ple_state(tok, cache.ple_conv[index], tokens, normed, step.state_slots_t, step.query_start_t,
                              step.context_lens_t, layer.eos, lens=commit_lens)
