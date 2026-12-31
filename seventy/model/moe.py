"""The mixture-of-experts MLP of the qwen3_5_moe architecture (Qwen3.6-35B-A3B) and of Qwen3.8 Flash-Next.

A router picks experts_per_token of num_experts experts for each token: a softmax over all experts in FP32, the top
k, and the k weights divided by their sum (unless norm_topk_prob is false). Each expert is a SwiGLU MLP of width
moe_intermediate_size. A shared SwiGLU expert, scaled by sigmoid(shared_expert_gate(x)), adds to every token.

Tensor parallel: each rank keeps a contiguous part of the routed experts (expert parallel, split.balanced) and adds,
for every token, the weighted outputs of the picked experts that it keeps. The shared expert splits its columns over
the ranks like a dense MLP. Both are partial sums, which meet in the all-reduce after the MLP, as for a dense MLP.

Expert weights come per expert (experts.E.gate_proj, up_proj, down_proj: NVFP4 of compressed-tensors or ModelOpt,
or dense) or fused, as the BF16 checkpoints of Qwen store them (experts.gate_up_proj [E, 2 x width, hidden] and
experts.down_proj [E, hidden, width]). The rank stacks its experts: gate_up [E, 2 x width, hidden] (gate rows,
then up rows) and down [E, hidden, width], as NVFP4 (packed values, block scales, and alpha = 1 / global scale per
row) or as FP16 (FP32 on the CPU).

On the GPU, steps of up to SMALL_TOKENS tokens run on the grouped kernels of csrc/moe.cu (plan, gate_up, SwiGLU,
down), with no host synchronization, so they fit in CUDA graphs. Larger steps (prefill) and the CPU run one dense
product per picked expert.
"""

from __future__ import annotations

import contextlib
import ctypes
import math
import os
import weakref

import numpy as np
import torch
import torch.nn.functional as F

from .. import fallbacks, gguf, memory, nvfp4, ops, pinned
from ..checkpoint import Checkpoint
from ..config import TextConfig
from ..expert_profiles import PROFILE_VERSION, builtin_profile, load_profile, profile_key
from ..parallel import MLP_ALIGN, Parallel
from ..split import balanced
from ..upload import to_device
from .layers import ACTIVE_LORA, LORA_HOOK, Linear, LoraSite, Source, _to_dtype, device_index, side_stream

SMALL_TOKENS = 64
FUSED_ROUTE_TOKENS = 8
"""Steps of up to this many tokens route and plan in one launch (kernels.moe_route_plan, the same result); more
tokens route on more blocks first (one block plans)."""
LARGE_ROWS = 8
EXPERT_OFFLOAD = 0.0
GGUF_INT8 = os.environ.get("SEVENTY_GGUF_INT8", "0") == "1"
"""GGUF experts of a decode step: by default on the exact tensor-core kernel (csrc/gguf_gemv.cu); with
SEVENTY_GGUF_INT8=1 (engine option --gguf-int8) the products of the exact kernel's layouts take the int8 configs of
kernels.GGUF_INT8_TABLE where they measured faster (kernels.gguf_int8_config; else exact), and rows that the exact
kernel does not take llama.cpp's int8 products where they take them (gguf_int8_takes; csrc/gguf_mmvq.cu: moe.MoE gate,
up, SwiGLU and the Q8_1 blocks of its output in one launch, then down; the latent MoE of Mistral 5 Nano and
Inkling2MoE: each projection on gguf_int8_products). Other rows take the FP32 kernel of csrc/gguf.cu (reported:
EXPERT_PATH). Prefill steps stay exact."""
EXPERT_PATH = ("decode steps use the slower FP32 kernel and prompt steps one expert at a time with the weights in "
               "FP16")
"""The path of GGUF experts that the exact kernel does not take (kernels.gguf_exact)."""
MTP_EXPERTS = os.environ.get("SEVENTY_MTP_EXPERTS", "model")
"""GGUF MTP drafter's routed experts: "model" keeps the checkpoint's type; "q2_0" (engine option --mtp-experts q2_0)
requantizes them to Q2_0 at load (requantize_q2_0): about a quarter of Q8_0's memory. The drafter only proposes
tokens that the model verifies, so this changes how many drafts are accepted, never the output."""
GGUF_TILE_EXPERTS = 16
"""GGUF experts of the exact kernel that load as tiles (kernels.GGUF_EXPERT_TILED: kernels.gguf_tile_k) are tiled in
place, this many experts at a time (the size of the extra GPU memory while loading)."""
TILE_ALIGN = 64
"""Bytes: the address of every expert's GGUF blocks in a pointer table is a multiple of this (expert_table). The tiled
K-quant kernels (csrc/gguf_gemv.cu, GQ6_KT) keep the lane of a row in the low 6 bits of the row's address."""
PAD_ALIGN = 16
"""Bytes of the placeholder that stands for the second array of a GGUF expert in a stand-in stack, and the alignment
of its addresses (the expert cache copies whole 16-byte words)."""


def expert_table(rows: list, device, align: int = TILE_ALIGN) -> torch.Tensor:
    """The pointer table (int64 [experts], on device) of the experts' blocks rows (one uint8 tensor per expert, in a
    GPU bank or in host memory; None: 0, an entry that the expert disk tier fills later, MoE._disk_finish).
    RuntimeError when an address is not a multiple of align bytes (TILE_ALIGN for GGUF blocks; PAD_ALIGN for the
    16-byte placeholders of a stand-in stack, which no product reads): the kernels would read other bytes than the
    expert's."""
    table = [0 if r is None else r.data_ptr() for r in rows]
    bad = [e for e, ptr in enumerate(table) if ptr % align]
    if bad:
        raise RuntimeError(f"the blocks of expert {bad[0]} start {table[bad[0]] % align} bytes after a multiple "
                           f"of {align}: the GGUF kernels need aligned expert memory")
    return torch.tensor(table, dtype=torch.int64, device=device)


EXPERT_POOL = 8
"""GPU slots per layer and rank for copies of offloaded experts (ExpertCache), taken from the GPU share
(memory.expert_pool)."""
FP8_EXPERTS = os.environ.get("SEVENTY_FP8_EXPERTS", "1") != "0"
"""FP8 routed experts of a checkpoint (block FP8 with weight_scale_inv, FP8 with a scale per row) stay FP8 on the GPU
for seventy_moe_fp8 (Fp8Experts: one byte per value); SEVENTY_FP8_EXPERTS=0 keeps them as FP16 copies (two bytes per
value, the FP16 rounding of each value) on seventy_moe_gemm."""
FP8_PREFILL = os.environ.get("SEVENTY_FP8_PREFILL", "grouped")
"""Prompt steps of FP8 experts: "grouped" runs seventy_moe_fp8 on slots of 16 pairs in plan order (MoE._large; each
row gets the bits that a decode step gives it); "dequant" dequantizes each picked expert to its FP16 values and
multiplies on cuBLAS (MoE._loop; the bits of the FP16 copy)."""
EXPERT_PROFILE: dict[str, list[int]] | None = None
"""Expert use per MoE layer prefix: the layer's expert ids, most used first. The most used stay in GPU memory when
experts are offloaded (default: by index)."""
EXPERT_COUNT = False
"""Count each expert's (token, expert) pairs on the GPU, for save_profile."""
EXPERT_DISK = 0.0
"""Share (0 to 1) of each layer's offloaded experts that host memory does not keep (--expert-disk): they stay in the
model files and are read as the router picks them (expert_disk). 0: every offloaded expert in pinned host memory."""
DISK_TIERS: dict = {}
"""The expert disk tier (expert_disk.ExpertDisk) of each device, made by the first layer that uses it."""
EXPERT_PREFETCH = max(0, min(8, int(os.environ.get("SEVENTY_EXPERT_PREFETCH", "0"))))
"""Decode prefetch of offloaded experts (link_prefetch): the experts per MoE layer, rank and step that are copied
into stage slots of the layer's expert cache ahead of its step (taken from its EXPERT_POOL slots); 0 turns it off
(SEVENTY_EXPERT_PREFETCH)."""
PREFETCH_AHEAD = max(1, int(os.environ.get("SEVENTY_EXPERT_PREFETCH_AHEAD", "2")))
"""The prefetch of a MoE layer starts this many MoE layers before it (SEVENTY_EXPERT_PREFETCH_AHEAD)."""
PREFETCH_TOP = max(1, int(os.environ.get("SEVENTY_EXPERT_PREFETCH_TOP", "16")))
"""The prefetch copies only experts in the top PREFETCH_TOP of a row's predicted logits
(SEVENTY_EXPERT_PREFETCH_TOP)."""
PREFETCH_WAIT = os.environ.get("SEVENTY_EXPERT_PREFETCH_WAIT", "0") == "1"
"""The step of a layer waits until its prefetch is complete (SEVENTY_EXPERT_PREFETCH_WAIT=1). Default: it takes only
the copies that are complete when its plan runs, and the forward pass waits for the prefetch at its end."""
PREFETCH_ROWS = 16
"""Decode steps of up to this many rows prefetch."""
PREFETCH_STREAM = 7
"""The side stream index (layers.side_stream) of the prefetch."""
STAGE_STAMP = -1
"""The stamp of a stage slot (0xffffffff as uint32 in csrc/moe.cu, kStageStamp)."""


def disk_tier(device, rank: int = 0) -> "expert_disk.ExpertDisk":
    """The expert disk tier of a device (one per rank; a worker rank's tier ends its process on a failed read)."""
    from . import expert_disk

    key = str(torch.device(device))
    if key not in DISK_TIERS:
        DISK_TIERS[key] = expert_disk.ExpertDisk(EXPERT_DISK, device, exit_on_failure=rank != 0)
    return DISK_TIERS[key]


def check_disk_tiers() -> None:
    """Raise the reason of a failed read of an expert disk tier of this process (expert_disk.ExpertDisk.check)."""
    for tier in DISK_TIERS.values():
        tier.check()


def save_profile(path, cfg: TextConfig, mlps: list) -> None:
    """Add this rank's expert counts (the MoE layers of mlps that count) to the profile file at path, under a file
    lock, so that the ranks of a run (each with its own experts) and later runs add up. A file for another model is
    replaced."""
    import fcntl
    import json
    import os
    from pathlib import Path

    counted = [m for m in mlps if getattr(m, "cache", None) is not None and m.cache.uses is not None]
    if not counted:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{p}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = json.loads(p.read_text()) if p.is_file() else {}
        if data.get("version") != PROFILE_VERSION or data.get("key") != profile_key(cfg) or "counts" not in data:
            data = {"version": PROFILE_VERSION, "key": profile_key(cfg), "counts": {}}
        for m in counted:
            row = data["counts"].setdefault(m.prefix, [0] * cfg.num_experts)
            for i, c in enumerate(m.cache.uses.tolist()):
                row[m.e0 + i] += int(c)
        tmp = p.with_name(p.name + f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(data, separators=(",", ":")))
        os.replace(tmp, p)


def gpu_path_slots(experts: int, hosted: int) -> int:
    """The EXPERT_POOL slots of a layer on the GPU path with `hosted` of its `experts` in host memory
    (memory.gpu_path_slots, the rule of the panel's plan): from its GPU share, or with --expert-compute cpu at any
    share (the layers whose types the CPU does not compute)."""
    from ..ops import cpu_experts

    return memory.gpu_path_slots(experts, hosted, EXPERT_POOL, cpu_experts.enabled())


class ExpertStack:
    """The rank's experts of one projection, stacked: NVFP4 (packed, scales, alpha), dense (weight), or MXFP8 (mx:
    E4M3 values uint8 [E, n, k] and power-of-two exponents uint8 [E, n, k / 32], dequantized one expert at a time)."""

    def __init__(self, packed=None, scales=None, alpha=None, weight=None, mx=None):
        self.packed, self.scales, self.alpha, self.weight, self.mx = packed, scales, alpha, weight, mx

    gemm = None
    gemm_ptrs = None
    host = None
    bank = None
    """An offloaded 16-bit stack (to_bank): FP16 [resident experts + pool slots, n, k] on the GPU."""
    fp8 = None
    """FP8 E4M3 experts (Fp8Experts) for seventy_moe_fp8."""
    banks = None
    """The two GPU byte arrays per slot of an offloaded stack that is not NVFP4 (cache_banks)."""

    @property
    def nvfp4(self) -> bool:
        return self.packed is not None or self.gemm is not None

    def to_bank(self, resident: list[int], pool: int, device, disk: list[int] | None = None
                ) -> dict[int, list[torch.Tensor]]:
        """Expert offload of a 16-bit stack (weight [E, n, k], on the CPU or the GPU): the resident experts and `pool`
        slots go to a GPU bank (bank, FP16 [resident + pool, n, k]), the other experts to pinned host memory as bytes
        (host), and a pointer table gives the address of every expert's weight in the bank or in host memory
        (gemm_ptrs, with a second table of a BANK_PLACEHOLDER-byte array per expert): bank_split. ExpertCache and
        PrefillStage then handle the stack as an NVFP4 stack (cache_banks), and seventy_moe_gemm_ptrs reads the
        experts through the table: the same values in the same order as from the stack, so the same bits.
        disk: with the expert disk tier, the offloaded experts get no host copy (bank_split); returns {e: [weight
        bytes, placeholder] on the CPU} of the offloaded experts in disk. Else returns {}."""
        w = self.weight
        experts, n, k = w.shape
        place = torch.zeros(experts, BANK_PLACEHOLDER, dtype=torch.uint8, device=w.device)
        kept: dict[int, list[torch.Tensor]] = {}
        banks, self.host, self.gemm_ptrs = bank_split([w.reshape(experts, -1).view(torch.uint8), place], resident,
                                                      pool, device, disk, kept)
        self.bank_index = {e: i for i, e in enumerate(sorted(resident))}
        self.host_index = {e: i for i, e in enumerate(e for e in range(experts) if e not in self.bank_index)}
        self.weight = None
        self.bank = banks[0].view(torch.float16).view(-1, n, k)
        self.banks = tuple(banks)
        self.gemm_experts, self.pool, self.on_gpu = experts, pool, len(resident)
        return kept

    def fp8_bank(self, resident: list[int] | None, pool: int, device) -> None:
        """Place the FP8 experts (fp8: values and scales of all experts) on the device; with resident, expert offload
        as to_bank: the resident experts and `pool` slots in GPU banks (fp8.values, fp8.scales), the others in pinned
        host memory, and the pointer tables (fp8.ptrs, gemm_ptrs) that seventy_moe_fp8 reads them through."""
        f = self.fp8
        experts = f.values.shape[0]
        scale_bytes = f.scales.view(torch.uint8)
        if resident is None:
            f.values, f.scales = to_device(f.values, device), to_device(f.scales, device)
            resident, pool = list(range(experts)), 0
            self.host = None
            self.gemm_ptrs = None
            self.banks = (f.values, f.scales.view(torch.uint8))
        else:
            banks, self.host, self.gemm_ptrs = bank_split([f.values, scale_bytes], resident, pool, device)
            f.values, f.scales = banks[0], banks[1].view(torch.float32)
            f.ptrs = self.gemm_ptrs
            self.banks = tuple(banks)
        self.bank_index = {e: i for i, e in enumerate(sorted(resident))}
        self.host_index = {e: i for i, e in enumerate(e for e in range(experts) if e not in self.bank_index)}
        self.gemm_experts, self.pool, self.on_gpu = experts, pool, len(resident)

    def fp8_weight(self, e: int, stage: tuple | None = None) -> torch.Tensor:
        """Expert e's FP16 weight [n, k] of an FP8 stack (kernels.moe_fp8_dequant: FP16(FP32(e4m3) * scale), the
        values of the FP16 copy): from the GPU bank, or for an expert in host memory from stage (the (values,
        scales) arrays of a PrefillStage bank, experts in host order) when given, else from its host copy."""
        from ..ops import kernels

        f = self.fp8
        if e in self.bank_index:
            values, scales = f.values[self.bank_index[e]], f.scales[self.bank_index[e]]
        elif stage is not None:
            i = self.host_index[e]
            vb, sb = f.values.shape[1], f.scales.shape[1] * 4
            values, scales = stage[0][i * vb : (i + 1) * vb], stage[1][i * sb : (i + 1) * sb]
        else:
            host, i = host_copy(self, e)
            values, scales = (h[i].to(f.values.device) for h in host)
        return kernels.moe_fp8_dequant(values, scales, f.n, f.n_padded, f.k, f.scale_kind)

    def bank_weight(self, e: int, stage: torch.Tensor | None = None) -> torch.Tensor:
        """Expert e's FP16 weight [n, k] of an offloaded 16-bit stack (to_bank): its row of the GPU bank, or for an
        expert in host memory its copy in stage (a PrefillStage bank array, the experts in host order) when given,
        else its host copy on the bank's GPU."""
        n, k = self.bank.shape[1:]
        if e in self.bank_index:
            return self.bank[self.bank_index[e]]
        if stage is not None:
            i = self.host_index[e]
            per = 2 * n * k
            return stage[i * per : (i + 1) * per].view(torch.float16).view(n, k)
        host, i = host_copy(self, e)
        return host[0][i].view(torch.float16).view(n, k).to(self.bank.device)

    scale_group = 16

    def to_gemm(self, resident: list[int] | None = None, pool: int = 0, scale_group: int = 16,
                disk: list[int] | None = None, pin: bool = True,
                last: list[int] | None = None) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        """Repack the NVFP4 experts for seventy_moe_mma (each expert like a GemmWeight: wpk, wsc, alpha with the
        experts first) and drop the plain packed form. resident: the experts that stay in GPU memory (default all);
        the others go to pinned host memory (expert offload), and `pool` more GPU slots after the resident ones take
        copies of host experts (ExpertCache). With host experts, the kernel finds every expert's weights through the
        pointer tables gemm_ptrs, which point into the GPU bank or into host memory. scale_group 32 (experts whose
        scales repeat in pairs, as repacked MXFP4) keeps one scale byte per 32 values (seventy_moe_mma_act).
        disk: with the expert disk tier, the offloaded experts get no host copy (host stays None, their table entries
        0 until MoE._disk_finish points them into the staging bank); returns {e: (wpk, wsc) on the CPU} of the
        offloaded experts in disk (those that start in the tier's host cache). Else returns {}. pin: False when the
        host experts go into the CPU store next (MoE._nvfp4_to_cpu, which page-locks the store): the host arrays are
        then plain host memory, because page-locking new memory costs about as much as the repack itself. last: host
        experts that go after the others in host memory, in this order (the GPU expert pool's first experts:
        store_order)."""
        experts, n, half_k = self.packed.shape
        k = half_k * 2
        dev = self.packed.device
        resident = list(range(experts)) if resident is None else sorted(resident)
        keep = set(resident)
        tail = [e for e in (last or []) if e not in keep]
        hosted = [e for e in range(experts) if e not in keep and e not in set(tail)] + tail
        pool = pool if hosted else 0
        if scale_group == 32 and not torch.equal(self.scales[..., 0::2], self.scales[..., 1::2]):
            raise ValueError("scale_group 32 needs scales that repeat in pairs")

        def packed_for_gemm(e: int):
            g = nvfp4.pack_for_gemm([nvfp4.Nvfp4Weight(self.packed[e], self.scales[e], 1.0)])
            if scale_group == 32:
                g.wsc = g.wsc[..., 0::2].contiguous()
            return g

        self.scale_group = scale_group
        first = packed_for_gemm(0)
        wpk = torch.empty((len(resident) + pool, *first.wpk.shape), dtype=torch.uint8, device=dev)
        wsc = torch.empty((len(resident) + pool, *first.wsc.shape), dtype=torch.uint8, device=dev)
        self.bank_index = {e: i for i, e in enumerate(resident)}
        self.host_index = {e: i for i, e in enumerate(hosted)}
        if hosted and disk is None:
            alloc = pinned.empty if pin else (lambda shape: torch.empty(shape, dtype=torch.uint8))
            self.host = (alloc((len(hosted), *first.wpk.shape)), alloc((len(hosted), *first.wsc.shape)))
        kept = {}
        alpha = torch.zeros(experts, first.alpha.numel(), dtype=torch.float32, device=dev)
        for e in range(experts):
            g = first if e == 0 else packed_for_gemm(e)
            if e in keep:
                wpk[self.bank_index[e]], wsc[self.bank_index[e]] = g.wpk, g.wsc
            elif disk is not None:
                if e in disk:
                    kept[e] = (g.wpk.cpu(), g.wsc.cpu())
            else:
                self.host[0][self.host_index[e]].copy_(g.wpk)
                self.host[1][self.host_index[e]].copy_(g.wsc)
            alpha[e, :n] = self.alpha[e] * nvfp4.GEMM_ALPHA_SHIFT
        self.gemm = nvfp4.GemmWeight(wpk, wsc, alpha.view(-1), n, k)
        self.gemm_experts = experts
        self.gemm_strides = (first.wpk.numel() // 16, first.wsc.numel() // 4)
        self.pool = pool
        self.on_gpu = len(resident)
        if hosted:
            self.gemm_ptrs = tuple(torch.tensor([self._where(e)[a].data_ptr() if e in keep or disk is None else 0
                                                 for e in range(experts)], dtype=torch.int64, device=dev)
                                   for a in (0, 1))
        self.packed = self.scales = self.alpha = None
        return kept

    def _where(self, e: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(wpk, wsc) of expert e after to_gemm: in the GPU bank, or for an offloaded expert its copy in pinned host
        memory (which a pool slot may also hold)."""
        if e in self.bank_index:
            return self.gemm.wpk[self.bank_index[e]], self.gemm.wsc[self.bank_index[e]]
        host, i = host_copy(self, e)
        return host[0][i], host[1][i]

    @property
    def n(self) -> int:
        """Output features of each expert."""
        if self.gemm is not None:
            return self.gemm.n
        if self.mx is not None:
            return self.mx[0].shape[1]
        if self.bank is not None:
            return self.bank.shape[1]
        if self.fp8 is not None:
            return self.fp8.n
        return (self.packed if self.packed is not None else self.weight).shape[1]

    def dense(self, e: int, dtype) -> torch.Tensor:
        """Expert e's weight [n, k] in dtype."""
        if self.mx is not None:
            values, exponents = self.mx
            n, k = values.shape[1:]
            v = values[e].view(torch.float8_e4m3fn).float().view(n, k // 32, 32)
            return (v * torch.exp2(exponents[e].float() - 127.0)[..., None]).view(n, k).to(dtype)
        if self.bank is not None:
            return self.bank_weight(e).to(dtype)
        if self.fp8 is not None:
            return self.fp8_weight(e).to(dtype)
        if not self.nvfp4:
            return self.weight[e].to(dtype)
        if self.gemm is not None:
            from ..ops import kernels

            g = self.gemm
            n_padded = g.alpha.numel() // self.gemm_experts
            wpk, wsc = (t.to(g.alpha.device) for t in self._where(e))
            if self.scale_group == 32:
                wsc = wsc.repeat_interleave(2, dim=-1)
            one = nvfp4.GemmWeight(wpk, wsc, g.alpha[e * n_padded : (e + 1) * n_padded], g.n, g.k)
            return kernels.nvfp4_gemm_dequantize(one)[: g.n].to(dtype)
        w = nvfp4.Nvfp4Weight(self.packed[e], self.scales[e], 1.0)
        if self.packed.is_cuda:
            values = ops.nvfp4_dequantize(w).float()
        else:
            values = nvfp4.dequantize(w, torch.float32)
        return (values * self.alpha[e][:, None]).to(dtype)


class Fp8Experts:
    """The FP8 E4M3 experts of one projection for seventy_moe_fp8 (csrc/moe_fp8.cu): values uint8 [experts or bank
    slots, n_padded * k] (kernels.fp8_expert_pack) and scales FP32 [experts or bank slots, S]: with scale_kind 1
    (block FP8) one per (32-column tile, 64-k step), the block scale times 2^8 (S = tiles * k / 64, padded to a
    multiple of 4), with scale_kind 0 one per column, the row scale times 2^8 (S = n_padded). ptrs: the (values,
    scales) pointer tables of offloaded experts (ExpertStack.fp8_bank), else None."""

    def __init__(self, values: torch.Tensor, scales: torch.Tensor, n: int, k: int, scale_kind: int):
        self.values, self.scales = values, scales
        self.n, self.k, self.scale_kind = n, k, scale_kind
        self.n_padded = -(-n // 32) * 32
        self.ptrs = None


def fp8_tile_scales(scale: torch.Tensor, n: int, k: int) -> torch.Tensor | None:
    """The scale_kind 1 scales of Fp8Experts (FP32 [experts, S]) from per-row, per-64-k-step scales (FP32 [experts, n,
    k / 64]): each (32-row tile, step) needs one scale for all its rows (rows past n take any); None when a tile's rows
    differ (the kernel cannot apply such blocks)."""
    experts = scale.shape[0]
    n_padded = -(-n // 32) * 32
    if n_padded != n:
        scale = torch.cat((scale, scale[:, -1:].expand(-1, n_padded - n, -1)), dim=1)
    tiles = scale.view(experts, n_padded // 32, 32, k // 64)
    first = tiles[:, :, :1]
    if not torch.equal(tiles, first.expand_as(tiles)):
        return None
    out = first[:, :, 0].reshape(experts, -1) * 256.0
    pad = -out.shape[1] % 4
    return torch.cat((out, out.new_zeros(experts, pad)), dim=1) if pad else out.contiguous()


def fp8_experts(ckpt, modules: list[list[str]], device) -> Fp8Experts | None:
    """The FP8 experts of one projection (modules[e]: the module names whose rows make expert e's weight, in order;
    every module "fp8-block" or every module "fp8" in ckpt), or None when they cannot stay FP8 (other kinds, k not a
    multiple of 64, blocks that do not cover whole 32-row tiles and 64-k steps). Values packed on the CUDA device
    (kernels.fp8_expert_pack, BANK_CHUNK experts at a time), scales on the CPU."""
    from ..ops import kernels

    kinds = {ckpt.kind(m) for ms in modules for m in ms}
    if len(kinds) != 1 or not kinds <= {"fp8-block", "fp8"}:
        return None
    kind = kinds.pop()
    values, scales = [], []
    for ms in modules:
        rows, srows = [], []
        for m in ms:
            if kind == "fp8":
                v, rs = ckpt.fp8_part(m)
                srows.append(rs.float()[:, None])
            else:
                v = ckpt.dense_part(f"{m}.weight").view(torch.uint8)
                s = ckpt.tensor(f"{m}.weight_scale_inv").float()
                n_m, k_m = v.shape
                block = -(-n_m // s.shape[0])
                kblock = -(-k_m // s.shape[1])
                if kblock % 64 or (k_m % 64):
                    return None
                step = torch.arange(k_m // 64) * 64 // kblock
                srows.append(s[torch.arange(n_m) // block][:, step])
            rows.append(v.view(torch.uint8))
        values.append(torch.cat(rows))
        scales.append(torch.cat(srows))
    v = torch.stack(values)
    experts, n, k = v.shape
    if k % 64:
        return None
    if kind == "fp8":
        n_padded = -(-n // 32) * 32
        col = torch.zeros(experts, n_padded)
        col[:, :n] = torch.stack(scales)[..., 0] * 256.0
        packed_scales, scale_kind = col, 0
    else:
        packed_scales, scale_kind = fp8_tile_scales(torch.stack(scales), n, k), 1
        if packed_scales is None:
            return None
    packed = torch.empty(experts, -(-n // 32) * 32 * k, dtype=torch.uint8, device=device)
    for e in range(0, experts, BANK_CHUNK):
        packed[e : e + BANK_CHUNK] = kernels.fp8_expert_pack(to_device(v[e : e + BANK_CHUNK], device))
    return Fp8Experts(packed, packed_scales.float().contiguous(), n, k, scale_kind)


def _stack_nvfp4(experts: int, pieces, device) -> ExpertStack:
    """The NVFP4 stack of `experts` experts; pieces(e) gives the NVFP4 pieces (same k) of expert e's rows, in
    order. Each piece goes straight into one host tensor per part, which is copied to the device once."""
    packed = scales = alpha = None
    for e in range(experts):
        row = 0
        for p in pieces(e):
            if packed is None:
                n = sum(q.shape[0] for q in pieces(e))
                packed = torch.empty(experts, n, p.packed.shape[1], dtype=torch.uint8)
                scales = torch.empty(experts, n, p.scales.shape[1], dtype=torch.uint8)
                alpha = torch.empty(experts, n, dtype=torch.float32)
            r = p.shape[0]
            packed[e, row : row + r] = p.packed
            scales[e, row : row + r] = p.scales
            alpha[e, row : row + r] = 1.0 / p.global_scale
            row += r
    return ExpertStack(packed=to_device(packed, device), scales=to_device(scales, device),
                       alpha=to_device(alpha, device))


def _gguf_nvfp4_stacks(experts: dict, scales: dict, e0: int, e1: int, device) -> tuple[ExpertStack, ExpertStack]:
    """The NVFP4 stacks (gate_up: gate rows, then up rows; down) of experts e0 .. e1 - 1 of GGUF NVFP4 experts
    (gguf.GGUFCheckpoint.experts: gate, up, down [k, n, experts]), as _stack_nvfp4 makes them of an NVFP4 checkpoint:
    the blocks as ModelOpt values and E4M3 scales, converted on the device rows at a time (nvfp4.from_gguf_blocks:
    exact), and alpha = the expert's factor (scales: FP32 [experts] per projection, gguf.GGUFCheckpoint.expert_scales;
    1 without one), which llama.cpp multiplies the expert's product by."""
    out = []
    local = e1 - e0
    for names in (("gate", "up"), ("down",)):
        packed, block_scales, alpha = [], [], []
        for which in names:
            t = experts[which]
            _, n, total = t.dims
            rows = np.ascontiguousarray(t.data.reshape(total, n, -1)[e0:e1]).reshape(local * n, -1)
            w = nvfp4.from_gguf_blocks(torch.from_numpy(rows), device=device, rows=1 << 15)
            packed.append(w.packed.view(local, n, -1))
            block_scales.append(w.scales.view(local, n, -1))
            factor = np.asarray(scales.get(which, np.ones(total, dtype=np.float32)), dtype=np.float32)[e0:e1]
            alpha.append(to_device(torch.from_numpy(factor.copy()), device)[:, None].expand(local, n))
        out.append(ExpertStack(packed=torch.cat(packed, dim=1), scales=torch.cat(block_scales, dim=1),
                               alpha=torch.cat(alpha, dim=1).contiguous()))
    return out[0], out[1]


BANK_PLACEHOLDER = 16
"""Bytes per expert of the second array of an offloaded 16-bit stack (ExpertStack.to_bank), which has one array of
values: ExpertCache and PrefillStage move two arrays per projection."""

BANK_CHUNK = 16
"""Experts per copy when bank_split fills a bank or host memory (the size of the extra memory while loading)."""


def bank_split(arrays: list[torch.Tensor], resident: list[int], pool: int, device, disk: list[int] | None = None,
               kept: dict | None = None) -> tuple[list, tuple, tuple]:
    """Expert offload of per-expert arrays (uint8 [experts, bytes], on the CPU or the GPU, bytes a multiple of 16):
    (GPU banks [resident + pool, bytes] with the resident experts first in index order, pinned host copies [the other
    experts in index order, bytes], pointer tables int64 [experts] to each expert's bytes in its bank row or in host
    memory), one of each per array. disk: with the expert disk tier, the other experts get no host copy (None per
    array, their table entries 0 until MoE._disk_finish points them into the staging bank), and kept gets {e: [its
    arrays on the CPU]} of the experts in disk (those that start in the tier's host cache)."""
    dev = torch.device(device)
    resident = sorted(resident)
    keep = set(resident)
    hosted = [e for e in range(arrays[0].shape[0]) if e not in keep]
    banks, hosts, tables = [], [], []
    for a in arrays:
        if a.shape[1] % 16:
            raise ValueError("expert arrays must be a multiple of 16 bytes")
        bank = torch.empty((len(resident) + pool, a.shape[1]), dtype=torch.uint8, device=dev)
        host = pinned.empty((len(hosted), a.shape[1])) if disk is None else None
        for dst, ids in ((bank, resident), (host, hosted)):
            for i in range(0, len(ids) if dst is not None else 0, BANK_CHUNK):
                part = a[torch.tensor(ids[i : i + BANK_CHUNK], device=a.device)]
                dst[i : i + part.shape[0]].copy_(part)
        for e in disk or ():
            kept.setdefault(e, []).append(a[e].cpu())
        where = {e: bank[i].data_ptr() for i, e in enumerate(resident)}
        if host is not None:
            where |= {e: host[i].data_ptr() for i, e in enumerate(hosted)}
        banks.append(bank)
        hosts.append(host)
        tables.append(torch.tensor([where.get(e, 0) for e in range(a.shape[0])], dtype=torch.int64, device=dev))
    return banks, tuple(hosts), tuple(tables)


def store_order(local: int, keep: set, prefer: list[int], slots: int) -> tuple[list[int], list[int]]:
    """(order, warm) of the experts in the CPU store of a layer with GPU expert pool slots: the experts that are not
    in keep (resident on the GPU) in id order, then warm, the first `slots` of them in order of preference (prefer),
    which the pool takes first. The prefill stage copies only the experts before warm (staged_part): a prefill step
    reads warm experts from their pool slot while it is valid."""
    warm = [e for e in prefer if e not in keep][:slots]
    taken = set(warm)
    return [e for e in range(local) if e not in keep and e not in taken] + warm, warm


def staged_part(stack, count: int) -> None:
    """Make the host arrays and host_index of stack (its experts in host memory, in store order) cover only the
    first `count` experts: the size of the prefill stage's banks (store_order). store keeps the arrays of the whole
    store. Without any (count 0) the stack has no host arrays, and the layer no stage."""
    stack.store = stack.host
    stack.store_index = dict(stack.host_index)
    stack.host = tuple(h[:count] for h in stack.host) if count > 0 else None
    stack.host_index = {e: i for e, i in stack.host_index.items() if i < count}


def host_copy(stack, e: int) -> tuple[tuple, int]:
    """(host arrays, row) of local expert e in host memory: its row of the staged part (stack.host, host_index), or
    of the whole store for an expert past it (staged_part: the warm experts that the GPU expert pool takes first).
    With a GPU expert pool that keeps one host copy (stack.single_pool), once the filler has taken the fill requests:
    the store slot of its table, or for an expert that only a GPU slot holds, views of its rows in the slot (on the
    GPU, row 0; ExpertPool.slot_copy)."""
    pool = getattr(stack, "single_pool", None)
    if pool is not None:
        from ..ops import expert_pool

        torch.cuda.current_stream(pool.device).synchronize()
        pool.shared.drain(every=True)
        expert_pool.wait_fills()
        q = int(pool.cpu.slot_table()[e])
        if q >= 0:
            return stack.store, q
        return expert_pool.ExpertPool.slot_copy(pool, stack, e), 0
    i = stack.host_index.get(e)
    if i is not None:
        return stack.host, i
    return stack.store, stack.store_index[e]


def prompt_rows(m: int, width: int, hidden: int, dtype, device, copy: bool = False) -> tuple:
    """(gate and up rows [m, width] of dtype, their copy in [gate | up] order FP16 [m, width] (copy: interleaved
    rows, Inkling2MoE.activation) or None, down rows FP32 [m, hidden]) of the m (token, expert) pairs of a prompt
    step's expert products (MoE._large, MoE._gguf_call, Inkling2MoE._large), as views of one buffer: the first two
    side by side, the down rows over both. The caller writes the down rows only after the activation has read the
    first two (the same stream). The step then holds the larger of the two stages, not their sum.

    Before, each stage had a tensor of its own. Other tensors of a prompt step took parts of the memory that these
    tensors gave back, and with the pool at its limit (a KV cache that fills the GPU), the FP32 down rows (the
    largest) did not fit: the allocator gave its cached memory back and mapped it again. Inkling 2 Mini on one GPU,
    --expert-offload 0.5, a prompt of 8,192 tokens: 1,045 MiB in each MoE layer (288 MiB of gate and up rows, 288
    MiB of their copy, 144 MiB of activation, 576 MiB of down rows), 2.66 GiB mapped for 2.26 GiB allocated, and
    10 to 23 such retries in a prompt, about 35 ms each."""
    size = torch.empty((), dtype=dtype).element_size()
    first = -(-m * width * size // 256) * 256
    second = m * width * 2 if copy else 0
    rows = torch.empty(max(first + second, m * hidden * 4), dtype=torch.uint8, device=device)
    h = rows[: m * width * size].view(dtype).view(m, width)
    order = rows[first : first + second].view(torch.float16).view(m, width) if second else None
    return h, order, rows[: m * hidden * 4].view(torch.float32).view(m, hidden)


def pool_of(m) -> "expert_pool.ExpertPool | None":
    """The GPU expert pool of a MoE layer (cpu_pool of MoE and Inkling2MoE, pool of the latent MoE), or None."""
    from ..ops import expert_pool

    for name in ("cpu_pool", "pool"):
        p = getattr(m, name, None)
        if isinstance(p, expert_pool.ExpertPool):
            return p
    return None


def cache_banks(stack) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The two GPU arrays per slot of a stack whose experts ExpertCache moves (None for a stack without them): wpk and
    wsc of a repacked NVFP4 stack or of a stand-in of GGUF blocks (gemm), else the banks of an offloaded 16-bit stack
    (ExpertStack.to_bank)."""
    gemm = getattr(stack, "gemm", None)
    if gemm is not None:
        return gemm.wpk, gemm.wsc
    return getattr(stack, "banks", None)


class ExpertCache:
    """The GPU slots of one MoE layer's offloaded experts on one rank: `pool` slots after the resident experts in
    each stack's GPU bank, managed on the GPU by the plan of each decode step (seventy_moe_plan_cached, csrc/moe.cu):
    an offloaded expert that a step uses takes the least recently used slot that the step does not use, is copied
    there from host memory once, and is read from the slot until another expert takes it. The pointer tables of the
    stacks always point to the copy the products read. warm: offloaded experts to put in the slots first (in order).
    Prefill steps read the experts that are not in a slot from host memory. stage: slots of the pool kept for the
    decode prefetch (link_prefetch; at most 8, at least one slot stays a cache slot): the prefetch copies experts into
    them ahead of a step, and the step takes a copy that is complete and that it uses (csrc/moe.cu,
    ExpertCacheDev)."""

    def __init__(self, gate_up: ExpertStack, down: ExpertStack, warm: list[int], count: bool = False, stage: int = 0):
        from ..ops.kernels import expert_cache_struct

        dev = cache_banks(gate_up)[0].device
        experts, pool, base = gate_up.gemm_experts, gate_up.pool, gate_up.on_gpu
        stage = max(0, min(stage, 8, pool - 1))
        slot_of = [-2 if e in gate_up.bank_index else -1 for e in range(experts)]
        owner = [-1] * pool
        for s, e in enumerate(warm[: pool - stage]):
            owner[s], slot_of[e] = e, s
            for stack in (gate_up, down):
                i = stack.host_index[e]
                wpk, wsc = cache_banks(stack)
                wpk[base + s].copy_(stack.host[0][i])
                wsc[base + s].copy_(stack.host[1][i])
                stack.gemm_ptrs[0][e] = wpk[base + s].data_ptr()
                stack.gemm_ptrs[1][e] = wsc[base + s].data_ptr()
        self.pool, self.stage = pool, stage
        self.slot_of = torch.tensor(slot_of, dtype=torch.int32, device=dev)
        self.owner = torch.tensor(owner or [-1], dtype=torch.int32, device=dev)
        self.stamp = torch.zeros(max(pool, 1), dtype=torch.int32, device=dev)
        self.stamp[pool - stage : pool] = STAGE_STAMP
        self.stage_slot = torch.arange(pool - stage, pool, dtype=torch.int32, device=dev)
        self.mailbox = torch.zeros(5 + stage, dtype=torch.int32, device=dev)
        self.clock = torch.zeros(1, dtype=torch.int32, device=dev)
        self.host_index = torch.tensor([gate_up.host_index.get(e, -1) for e in range(experts)], dtype=torch.int32,
                                       device=dev)
        self.uses = torch.zeros(experts, dtype=torch.int32, device=dev) if count else None
        arrays = [(gate_up, 0), (gate_up, 1), (down, 0), (down, 1)]
        banks = [cache_banks(s)[a] for s, a in arrays]
        self.dev = expert_cache_struct(
            self.slot_of, self.owner, self.stamp, self.clock, self.host_index, self.uses,
            [s.gemm_ptrs[a] if pool else None for s, a in arrays], [s.host[a] if pool else None for s, a in arrays],
            [b[base:] for b in banks], pool, self.stage_slot, self.mailbox)

    @classmethod
    def counting(cls, experts: int, device) -> "ExpertCache":
        """A cache without slots for a layer whose experts all stay in GPU memory, in any form (NVFP4, GGUF blocks,
        FP16): the plan kernels and count_prefill only add the layer's picks to uses (for save_profile)."""
        from ..ops.kernels import expert_cache_struct

        c = cls.__new__(cls)
        dev = torch.device(device)
        c.pool = 0
        c.slot_of = torch.full((experts,), -2, dtype=torch.int32, device=dev)
        c.owner = torch.full((1,), -1, dtype=torch.int32, device=dev)
        c.stamp = torch.zeros(1, dtype=torch.int32, device=dev)
        c.clock = torch.zeros(1, dtype=torch.int32, device=dev)
        c.host_index = torch.full((experts,), -1, dtype=torch.int32, device=dev)
        c.uses = torch.zeros(experts, dtype=torch.int32, device=dev)
        c.dev = expert_cache_struct(c.slot_of, c.owner, c.stamp, c.clock, c.host_index, c.uses, [], [], [], 0)
        return c

    def residents(self) -> list[int]:
        """The offloaded experts now in a slot (slot order; -1: empty slot or stage slot)."""
        return self.owner.tolist()[: self.pool]

    def prefetch_counts(self) -> tuple[int, int]:
        """(copies the decode prefetch made into the stage slots, copies that steps adopted) so far."""
        mail = self.mailbox.tolist()
        return mail[4], mail[3]

    def count_prefill(self, ids: torch.Tensor, e0: int) -> None:
        """Add the local (token, expert) pairs of a prefill step (ids: global expert ids) to uses."""
        if self.uses is None:
            return
        local = ids.reshape(-1).long() - e0
        local = local[(local >= 0) & (local < self.uses.numel())]
        self.uses += torch.bincount(local, minlength=self.uses.numel()).to(torch.int32)


class PrefillStage:
    """Two GPU banks for the offloaded experts of the MoE layers in prefill steps (MoE._large): before a layer's
    expert products, its experts in host memory are in one bank (bank = the layer's index among the offloaded
    layers % 2), copied on a copy stream (cudaMemcpyAsync of each host bank) while the layer before computes; after
    them the next layer's copy starts into the other bank. A layer with a GPU expert pool (pool_of) copies the experts
    of its store without a valid slot (read at the first layer of each forward pass, _snapshot), as many as the bank
    holds (the store less the pool's first experts, store_order); its pointer tables, written from the host with the
    copy (_tables), send each expert to its bank copy, else to its valid slot, else to host memory. The copy of the
    first layer of the next pass starts early too, with the slots of the pass before: its acquire plans it again
    with the new slots (restage_plan; decode steps between the passes can move experts out of their slots) and copies
    the experts that lost their slot into the bank positions of experts that now have one. At the end of a prompt
    step (prefill_pass) the stage gives the plan of each bank to ExpertPool's filler, which keeps it current while
    the decode steps move experts (seventy_expert_pool_plan): the next prompt step then finds the plan current and
    copies nothing at its start.
    The products then read every offloaded expert from the bank (pointer tables per layer and bank, stage_ptrs),
    not from host memory once per 64-row slot. The banks are
    allocated with the model, so the KV cache budget counts them. order: the layers' indices in the order a forward
    pass visits them, when a layer runs more than once (Inkling 2's loop core); the next copy is then of the next
    visit's layer. Default: each layer once, in list order."""

    def __init__(self, layers: list["MoE"], order: list[int] | None = None):
        self.layers = layers
        self.order = order
        self.visit = -1
        dev = layers[0].device
        arrays = [(lambda m, a=a: (m.gate_up, m.down)[a // 2].host[a % 2]) for a in range(4)]
        sizes = [max(get(m).numel() for m in layers) for get in arrays]
        self.banks = [[torch.empty(n, dtype=torch.uint8, device=dev) for n in sizes] for _ in range(2)]
        self.held: list[int | None] = [None, None]
        self.ready: list[torch.cuda.Event | None] = [None, None]
        self.free: list[torch.cuda.Event | None] = [None, None]
        self.stream = torch.cuda.Stream(dev)
        self.pooled: dict[int, list] = {}
        self.host_tables: dict[int, list] = {}
        self.staging: list[torch.Tensor | None] = [None, None]
        self.staged: list[torch.cuda.Event | None] = [None, None]
        """Per pool layer and array: the base pointer table (int64 [experts]: the CPU store, or the resident bank) and
        the rows of slot 0 and bytes per slot (ExpertPool.slot_rows), for the tables of each copy (_tables)."""
        self.used: list[list[int]] = []
        """Per layer: the arrays (gate_up 0, 1, down 2, 3) that its products read: all but a placeholder (a stack's
        unused halves, such as the 16 bytes per expert beside GGUF down rows), which the copies leave out."""
        for i, m in enumerate(layers):
            m.stage, m.stage_index = self, i
            self.used.append([a for a in range(4) if a % 2 not in getattr((m.gate_up, m.down)[a // 2], "unused", ())])
            m.stage_ptrs = []
            for b in range(2):
                tables = []
                for j, stack in enumerate((m.gate_up, m.down)):
                    pair = []
                    for half in range(2):
                        t = stack.gemm_ptrs[half].clone()
                        bank = self.banks[b][2 * j + half]
                        per = stack.host[half][0].numel()
                        for e, h in stack.host_index.items():
                            t[e] = bank.data_ptr() + h * per
                        pair.append(t)
                    tables.append(tuple(pair))
                m.stage_ptrs.append(tables)
            pool = pool_of(m)
            if pool is not None:
                stacks = (m.gate_up, m.down)
                arrays = [(a, s.gemm_ptrs[a % 2], s.host[a % 2][0].numel(), pool.slot_place(s.gemm_ptrs[a % 2]),
                           s.store[a % 2].view(-1)) for a in range(4) for s in (stacks[a // 2],)]
                self.pooled[i] = (pool, arrays, np.array(pool.cpu.held, dtype=np.int64), m.gate_up.host[0].shape[0])
                self.host_tables[i] = [(base.cpu().numpy().astype(np.int64), pool.slot_rows(place))
                                       for _, base, _, place, _ in arrays]
        self.slots: dict[int, np.ndarray] = {}
        """The valid slot of each expert (-1: none) of the pool layers at the start of the forward pass (_held)."""
        self.raw: np.ndarray | None = None
        """The slot_of and valid arrays of every pool layer at the last snapshot, one after the other."""
        self.raw_parts = [t for pool, *_ in self.pooled.values() for t in (pool.slot_of, pool.valid)]
        """The tensors of raw in its order: one concatenation per snapshot (_snapshot)."""
        self.raw_at: dict[int, tuple[int, int, int]] = {}
        """Per pool layer: the offset of its slot_of in raw, the lengths of its slot_of and valid (_held)."""
        at = 0
        for j, (pool, *_) in self.pooled.items():
            self.raw_at[j] = (at, pool.slot_of.numel(), pool.valid.numel())
            at += pool.slot_of.numel() + pool.valid.numel()
        self.marks: tuple = ()
        """The fill requests published (pub) of each fill ring at the last snapshot."""
        self.passes = 0
        """The snapshots so far (_snapshot)."""
        self.begun = False
        """Whether the forward pass under way read the slots at its start (begin, prefill_pass)."""
        self.written: dict[tuple[int, int], tuple[int, np.ndarray]] = {}
        """Per (pool layer, bank): the snapshot and the plan of the pointer tables last written (_tables_current)."""
        self.planned: list[tuple[int, int, np.ndarray] | None] = [None, None]
        """Per bank: (layer, snapshot, bank position of each expert) of the plan of its last pool copy."""
        self.start = self.order[0] if self.order else 0
        self.mirror_layers = np.array([pool.layer for pool, *_ in self.pooled.values()], dtype=np.int32)
        """The filler's layer numbers (ExpertPool.layer) of the pool layers, for one read of their slots."""
        self.mirror = np.empty(sum(pool.experts for pool, *_ in self.pooled.values()), dtype=np.int32)
        """The valid slot of each expert of the pool layers at the last snapshot, one layer after the other."""
        self.mirror_at: dict[int, tuple[int, int]] = {}
        """Per pool layer: the offset of its experts in mirror and their number."""
        at = 0
        for j, (pool, *_) in self.pooled.items():
            self.mirror_at[j] = (at, pool.experts)
            at += pool.experts
        self.given: list[int | None] = [None, None]
        """Per bank: the pool layer whose plan of that bank the filler keeps (end), or None."""
        self.plan_args: dict[tuple[int, int], tuple] = {}
        """Per (pool layer, bank): the fixed arguments of seventy_expert_pool_plan (_give)."""
        self.stores: dict[int, tuple[np.ndarray, list[np.ndarray]]] = {}
        """Per pool layer with one host copy (ExpertPool single): the expert of each store slot (-1: none) and the
        base pointer tables at the last snapshot (_store)."""
        self.single = any(pool.single for pool, *_ in self.pooled.values())
        if self.pooled:
            weakref.finalize(self, _drop_plans, [int(x) for x in self.mirror_layers])

    def _copy(self, i: int, b: int) -> None:
        m = self.layers[i]
        self._take_back(b)
        if self.free[b] is not None:
            self.stream.wait_event(self.free[b])
        with torch.cuda.stream(self.stream):
            if i in self.pooled:
                self._pool_copy(i, b)
            else:
                for a in self.used[i]:
                    src = (m.gate_up, m.down)[a // 2].host[a % 2].view(-1)
                    self.banks[b][a][: src.numel()].copy_(src, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record(self.stream)
        self.ready[b], self.held[b] = ev, i

    def _snapshot(self) -> None:
        """The valid slot of each expert of every pool layer (slots), read once per forward pass (a wait for the
        current stream, whose decode steps ask for fills and take slots, and for the fills of ExpertPool's filler
        on its own stream; a slot that is filling holds neither expert, so both would need the bank): slots change
        only in decode steps, so the copies of the pass can plan with it. No decode step asked for a fill since the
        last snapshot (pub of the fill rings as then): the slots are the same, and the snapshot stays (the plans of
        the copies made with it too). The copy stream is not waited for: its bank copies do not change the slots,
        and the early copy of the first layer (started by the pass before) goes on while this pass plans (a wait for
        the whole GPU here also waited for that copy, and the GPU then waited for the host after it).

        The slots come from the filler's own record of them (expert_pool.held), once it has taken every fill request
        and its fills are done: no GPU memory is read. Before, the snapshot copied the slot arrays of every pool layer
        from the GPU (a concatenation, a copy to the host and a wait: 0.21 to 0.27 ms of the host with the GPU idle
        at the start of a prompt step of Inkling 2 Mini official on one V100). The GPU arrays are read only when the
        filler has not taken every request after drain's wait (a filler that is held up); with one host copy the wait
        lasts until it has taken them (drain every)."""
        from ..ops import expert_pool

        dev = self.layers[0].device
        torch.cuda.current_stream(dev).synchronize()
        expert_pool.wait_fills()
        shared = {id(pool.shared): pool.shared for pool, *_ in self.pooled.values()}
        marks = tuple(int(s.pub[0]) for s in shared.values())
        if self.passes and marks == self.marks and all(int(s.tail[0]) >= m for s, m in zip(shared.values(), marks)):
            return
        if [s for s in shared.values() if s.drain(every=self.single)]:
            expert_pool.wait_fills()
        self.marks = marks
        self.passes += 1
        self.slots = {}
        self.stores = {}
        if all(int(s.tail[0]) >= m for s, m in zip(shared.values(), marks)):
            expert_pool.held(self.mirror_layers, self.mirror)
            self.raw = None
        else:
            self.raw = torch.cat(self.raw_parts).cpu().numpy()

    def begin(self) -> None:
        """At the start of a prompt step, before its layers are queued (prefill_pass): the snapshot of the slots
        (_snapshot) and, when the bank of the first layer holds an early copy planned with an older snapshot, its new
        plan and patch copies (_restage), so that they run on the copy stream while the GPU computes the work before
        the first layer's products; the first layer's acquire in this pass then neither reads the slots nor plans
        again. Before, both happened at the first layer, and the GPU waited there for the patch copies (Inkling 2
        Mini official on one V100, --expert-offload 0.5: 0.7 to 2 ms per prompt step after decode steps)."""
        i = self.start
        if getattr(self.layers[i], "disk_layer", None) is not None:
            return
        self._snapshot()
        b = i % 2
        if (self.held[b] == i and i in self.pooled and self.planned[b] is not None and self.planned[b][0] == i
                and self.planned[b][1] != self.passes):
            self._restage(i, b)
        self.begun = True

    def _store(self, i: int) -> tuple[np.ndarray, list[np.ndarray]]:
        """(the expert of each store position, -1: none; the base pointer table of each array) of pool layer i: fixed
        for a layer whose store keeps every expert, read from the store's slot table at the last snapshot for a layer
        with one host copy (ExpertPool single; its experts move between the store and the GPU slots in decode
        steps)."""
        pool, arrays, order, _ = self.pooled[i]
        if not pool.single:
            return order, [base for base, _ in self.host_tables[i]]
        got = self.stores.get(i)
        if got is None:
            table = pool.cpu.slot_table().copy()
            have = table >= 0
            order = np.full(pool.cpu.slots, -1, dtype=np.int64)
            order[table[have]] = np.flatnonzero(have)
            bases = []
            for (_, _, per, _, store), (base, _) in zip(arrays, self.host_tables[i]):
                b = base.copy()
                b[have] = store.data_ptr() + table[have].astype(np.int64) * per
                bases.append(b)
            got = self.stores[i] = (order, bases)
        return got

    def _held(self, i: int) -> np.ndarray:
        """The valid slot of each expert of pool layer i (-1: none) at the last snapshot (slots; made from the raw
        copy of the snapshot when a layer's copy needs it, off the path between the host sync and the products)."""
        if not self.passes:
            self._snapshot()
        if i not in self.slots:
            if self.raw is None:
                at, n = self.mirror_at[i]
                self.slots[i] = self.mirror[at : at + n].copy()
            else:
                at, n, k = self.raw_at[i]
                slot, valid = self.raw[at : at + n], self.raw[at + n : at + n + k]
                self.slots[i] = np.where((slot >= 0) & (valid[np.clip(slot, 0, None)] == 1), slot,
                                         -1).astype(np.int32)
        return self.slots[i]

    def _pool_copy(self, i: int, b: int) -> None:
        """The copy of pool layer i into bank b on the current stream (the copy stream): the experts of the CPU store
        without a valid slot (slots), in store order, to bank positions 0, 1, ... (as many as the bank holds; _runs),
        and the layer's pointer tables for bank b (_tables; the plan: each expert's bank position, -1 in a slot, -2
        left in host memory, -3 not in the store)."""
        capacity = self.pooled[i][3]
        order = self._store(i)[0]
        held = self._held(i)
        member = order >= 0
        in_slot = np.zeros(order.size, dtype=bool)
        in_slot[member] = held[order[member]] >= 0
        need = np.flatnonzero(member & ~in_slot)
        take = need[:capacity]
        pos = np.full(held.shape[0], -3, dtype=np.int32)
        pos[held >= 0] = -1
        pos[order[take]] = np.arange(take.size, dtype=np.int32)
        pos[order[need[capacity:]]] = -2
        if not self._tables_current(i, b, pos):
            self._tables(i, b, pos, held)
        self.planned[b] = (i, self.passes, pos)
        self._runs(i, b, take, np.arange(take.size))

    def _tables_current(self, i: int, b: int, pos: np.ndarray) -> bool:
        """Whether the pointer tables of pool layer i in bank b already hold the plan pos with the slots of this
        snapshot (each layer has tables of its own per bank, and the plans of a snapshot repeat for the chunks of a
        prompt and the visits of a loop): then the copy writes no tables. Else it records them as written. Before,
        each copy wrote its 4 tables through small host-to-device copies on the copy stream, which also carries the
        bank copies (a prompt step of 2,048 tokens of Inkling 2 Mini official, 48 MoE layer visits, is bound by
        those copies)."""
        last = self.written.get((i, b))
        if last is not None and last[0] == self.passes and np.array_equal(last[1], pos):
            return True
        self.written[(i, b)] = (self.passes, pos.copy())
        return False

    def _tables(self, i: int, b: int, pos: np.ndarray, held: np.ndarray) -> None:
        """The pointer tables of pool layer i in bank b (stage_ptrs) for the plan pos with the valid slots held, from
        the host, on the current stream (the copy stream; acquire waits for it): an expert with a bank position at
        its copy in the bank, one in a valid slot at its rows in the slot, every other expert at its entry of the
        base table (host memory). The slots that held gives stay valid until the next decode step. The tables go
        through page-locked host memory of the bank (staging; a copy from pageable memory can stall the copy
        stream), reused once its last copy is done (staged)."""
        from .. import pinned

        m = self.layers[i]
        _, arrays, _, _ = self.pooled[i]
        n = pos.shape[0]
        if self.staging[b] is None or self.staging[b].shape[1] < n:
            self.staging[b] = pinned.empty((4, n), torch.int64)
        elif self.staged[b] is not None:
            self.staged[b].synchronize()
        host = self.staging[b].numpy()
        banked, slotted = pos >= 0, (pos == -1) & (held >= 0)
        bases = self._store(i)[1]
        for (a, _, per, _, _), base, (_, slot) in zip(arrays, bases, self.host_tables[i]):
            table = host[a, :n]
            table[:] = base
            table[banked] = self.banks[b][a].data_ptr() + pos[banked].astype(np.int64) * per
            if slot is not None:
                table[slotted] = slot[0] + held[slotted].astype(np.int64) * slot[1]
            m.stage_ptrs[b][a // 2][a % 2].copy_(self.staging[b][a, :n], non_blocking=True)
        self.staged[b] = torch.cuda.Event()
        self.staged[b].record(torch.cuda.current_stream(m.device))

    def _restage(self, i: int, b: int) -> None:
        """On the copy stream: the plan of pool layer i in bank b, copied at an older snapshot, again with the slots of
        this pass (restage_plan): the new pointer tables (_tables), the patch copies and a new ready event. When the
        filler kept the plan current during the decode steps (end, _given_plan), the bank and its tables already
        hold the plan of these slots: nothing is copied or written, unless the filler marked the tables stale (one
        host copy: an expert left its slot without a free bank position, and its rows went to a store slot that the
        plan does not know); the tables are then written again from the store's slot table. Else the plan starts from
        the filler's plan (the bank holds that one), or from the copy's own."""
        order = self._store(i)[0]
        held = self._held(i)
        given = self._given_plan(i, b)
        kept, stale = given if given is not None else (None, False)
        pos, src, dst = restage_plan(order, self.planned[b][2] if kept is None else kept, held)
        if kept is not None and not stale and not src.size and np.array_equal(pos, kept):
            self.planned[b] = (i, self.passes, pos)
            self.written[(i, b)] = (self.passes, pos.copy())
            return
        self._take_back(b)
        if stale:
            self.written.pop((i, b), None)
        with torch.cuda.stream(self.stream):
            if not self._tables_current(i, b, pos):
                self._tables(i, b, pos, held)
            self._runs(i, b, src, dst)
        self.planned[b] = (i, self.passes, pos)
        ev = torch.cuda.Event()
        ev.record(self.stream)
        self.ready[b] = ev

    def end(self) -> None:
        """At the end of a prompt step (prefill_pass), after its layers are queued: give the plan of each bank that
        the next pass reads before it copies into it (the first two layers of a pass) and that holds a pool layer's
        copy planned with this pass's slots to ExpertPool's filler (_give), which keeps it current while the decode
        steps move that layer's experts. The patches wait for the copy stream and the current stream as they are now
        (the bank copies and the products of this step)."""
        if self.single:
            from ..ops._lib import lib
            from ..ops.kernels import check

            cur = torch.cuda.current_stream(self.layers[0].device)
            check("expert_pool_barrier", lib().seventy_expert_pool_barrier(self.stream.cuda_stream, cur.cuda_stream))
        visits = self.order if self.order else range(len(self.layers))
        for b in range(2):
            i, plan = self.held[b], self.planned[b]
            if (i is not None and i in self.pooled and i in visits[:2] and plan is not None and plan[0] == i
                    and plan[1] == self.passes):
                self._give(i, b, plan[2])

    def _give(self, i: int, b: int, pos: np.ndarray) -> None:
        """Give the plan pos of pool layer i in bank b to the filler (seventy_expert_pool_plan)."""
        from ..ops._lib import lib
        from ..ops.kernels import check

        args = self.plan_args.get((i, b))
        if args is None:
            args = self.plan_args[(i, b)] = self._plan_args(i, b)
        layer, where, capacity, arrays = args[0], args[1], args[2], args[3]
        rest = list(args[4:])
        if self.pooled[i][0].single:
            order, bases = self._store(i)
            where = np.full(where.size, -1, dtype=np.int32)
            where[self.pooled[i][0].hosted] = -2
            member = order >= 0
            where[order[member]] = np.flatnonzero(member).astype(np.int32)
            rest[6] = np.ascontiguousarray(np.stack(bases), dtype=np.int64)
        pos = np.ascontiguousarray(pos, dtype=np.int32)
        held = np.ascontiguousarray(self._held(i), dtype=np.int32)
        cur = torch.cuda.current_stream(self.layers[i].device)
        check("expert_pool_plan", lib().seventy_expert_pool_plan(
            layer, pos.size, pos.ctypes.data, where.ctypes.data, held.ctypes.data, capacity, arrays,
            *(a.ctypes.data for a in rest), self.stream.cuda_stream, cur.cuda_stream))
        self.given[b] = i

    def _plan_args(self, i: int, b: int) -> tuple:
        """The fixed arguments of seventy_expert_pool_plan for pool layer i in bank b: (the filler's layer, the store
        position of each expert, bank positions, arrays, bank, per, store, slot rows, slot step, tables, base tables,
        copied), the last eight as numpy arrays."""
        pool, arrays, order, capacity = self.pooled[i]
        m = self.layers[i]
        where = np.full(pool.experts, -1, dtype=np.int32)
        member = order >= 0
        where[order[member]] = np.flatnonzero(member).astype(np.int32)
        n = len(arrays)
        slots = [slot for _, slot in self.host_tables[i]]
        return (pool.layer, where, int(capacity), n,
                np.array([self.banks[b][a].data_ptr() for a, *_ in arrays], dtype=np.int64),
                np.array([per for _, _, per, _, _ in arrays], dtype=np.int64),
                np.array([store.data_ptr() for *_, store in arrays], dtype=np.int64),
                np.array([slot[0] if slot is not None else 0 for slot in slots], dtype=np.int64),
                np.array([slot[1] if slot is not None else 0 for slot in slots], dtype=np.int64),
                np.array([m.stage_ptrs[b][a // 2][a % 2].data_ptr() for a, *_ in arrays], dtype=np.int64),
                np.ascontiguousarray(np.stack([base for base, _ in self.host_tables[i]]), dtype=np.int64),
                np.array([int(a in self.used[i]) for a, *_ in arrays], dtype=np.int32))

    def _given_plan(self, i: int, b: int) -> tuple[np.ndarray, bool] | None:
        """(the plan of pool layer i in bank b as the filler kept it (_give), whether its pointer tables are stale:
        seventy_expert_pool_plan_get), or None when the filler has no plan of that bank."""
        from ..ops._lib import lib

        if self.given[b] != i:
            return None
        pos = np.empty(self.pooled[i][0].experts, dtype=np.int32)
        code = lib().seventy_expert_pool_plan_get(self.pooled[i][0].layer, pos.ctypes.data)
        if code not in (0, 2):
            return None
        return pos, code == 2

    def _take_back(self, b: int) -> None:
        """Before the stage writes bank b: the filler stops keeping the plan of that bank (_give)."""
        i = self.given[b]
        if i is not None:
            self.given[b] = None
            _drop_plans([self.pooled[i][0].layer])

    def _runs(self, i: int, b: int, src_pos: np.ndarray, dst_pos: np.ndarray) -> None:
        """Copies of pool layer i's store positions src_pos (ascending) to the bank positions dst_pos of bank b, every
        array that its products read (used), on the copy stream (stream): one copy per run of neighbours in both and
        array, in one batch call (seventy_copy_runs)."""
        from ..ops._lib import lib
        from ..ops.kernels import check

        if not src_pos.size:
            return
        breaks = (np.diff(src_pos) != 1) | (np.diff(dst_pos) != 1)
        starts = np.concatenate(([0], np.flatnonzero(breaks) + 1))
        counts = np.diff(np.concatenate((starts, [src_pos.size])))
        src_first, dst_first = src_pos[starts].astype(np.int64), dst_pos[starts].astype(np.int64)
        arrays = [entry for entry in self.pooled[i][1] if entry[0] in self.used[i]]
        n = len(arrays)
        dst = (ctypes.c_void_p * n)(*[self.banks[b][a].data_ptr() for a, *_ in arrays])
        src = (ctypes.c_void_p * n)(*[store.data_ptr() for *_, store in arrays])
        per = (ctypes.c_int64 * n)(*[size for _, _, size, _, _ in arrays])
        count = np.ascontiguousarray(counts.astype(np.int64))
        check("copy_runs", lib().seventy_copy_runs(
            n, ctypes.cast(dst, ctypes.c_void_p), ctypes.cast(src, ctypes.c_void_p), ctypes.cast(per, ctypes.c_void_p),
            src_first.size, src_first.ctypes.data, dst_first.ctypes.data, count.ctypes.data, self.stream.cuda_stream))

    def acquire(self, m: "MoE", ids: torch.Tensor | None = None) -> int:
        """The bank with m's offloaded experts, once the current stream waits for their copy. A layer of the expert
        disk tier (m.disk_layer) needs the step's expert ids (int32 on the GPU): the staging bank (its host banks)
        gets the experts that the step uses, then the bank copy runs on the current stream."""
        i = m.stage_index
        b = i % 2
        if self.order:
            n = len(self.order)
            self.visit = next(((self.visit + d) % n for d in range(1, n + 1) if self.order[(self.visit + d) % n] == i),
                              self.visit)
        if getattr(m, "disk_layer", None) is not None:
            if ids is None:
                raise ValueError("a prompt step of an expert disk layer needs its expert ids")
            cur = torch.cuda.current_stream(m.device)
            self._take_back(b)
            if self.free[b] is not None:
                cur.wait_event(self.free[b])
            m.disk_tier.stage(m.disk_layer, ids, None)
            for a in range(4):
                src = (m.gate_up, m.down)[a // 2].host[a % 2].view(-1)
                self.banks[b][a][: src.numel()].copy_(src, non_blocking=True)
            self.held[b] = None
            return b
        if self.pooled and i == self.start and (not self.order or self.visit == 0) and not self.begun:
            self._snapshot()
        if self.held[b] != i:
            self._copy(i, b)
        elif (i in self.pooled and self.planned[b] is not None and self.planned[b][0] == i
              and self.planned[b][1] != self.passes):
            self._restage(i, b)
        torch.cuda.current_stream(m.device).wait_event(self.ready[b])
        return b

    def release(self, m: "MoE", b: int) -> None:
        """After m's products on the current stream: bank b is free once they finish; start the next layer's copy."""
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(m.device))
        self.free[b] = ev
        j = (m.stage_index + 1) % len(self.layers)
        if self.order:
            j = self.order[(self.visit + 1) % len(self.order)]
        if j % 2 != b and self.held[j % 2] != j and getattr(self.layers[j], "disk_layer", None) is None:
            self._copy(j, j % 2)


def _drop_plans(layers: list[int]) -> None:
    """ExpertPool's filler stops keeping the bank plans of these pool layers (PrefillStage._give)."""
    from ..ops._lib import lib
    from ..ops.kernels import check

    for layer in layers:
        check("expert_pool_plan", lib().seventy_expert_pool_plan(layer, 0, None, None, None, 0, 0, None, None, None,
                                                                 None, None, None, None, None, None, None))


def restage_plan(order: np.ndarray, old: np.ndarray, held: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(pos, src, dst) for a pool layer's bank copy made with the plan old (PrefillStage._pool_copy: each expert's
    bank position, -1 in a slot, -2 in host memory, -3 not in the store) when its experts now have the valid slots
    held (-1: none): pos, the plan for held; the experts that lost their slot (and those left in host memory) take
    the bank positions of experts that now have a valid slot (those go to their slot), as far as there are such
    positions, else stay in host memory; src and dst, the store positions (order: the expert of each store position,
    -1 for a free one) and bank positions of their copies, by store position."""
    pos = old.copy()
    slotted = held >= 0
    pos[(old == -2) & slotted] = -1
    want = np.flatnonzero(((old == -1) | (old == -2)) & ~slotted)
    spare = np.flatnonzero((old >= 0) & slotted)
    where = np.zeros(old.shape[0], dtype=np.int64)
    member = order >= 0
    where[order[member]] = np.flatnonzero(member)
    want = want[np.argsort(where[want], kind="stable")]
    k = min(want.size, spare.size)
    pos[want[k:]] = -2
    pos[want[:k]] = old[spare[:k]]
    pos[spare[:k]] = -1
    return pos, where[want[:k]], old[spare[:k]].astype(np.int64)


def finish_disk_tiers(mlps: list) -> None:
    """Make the expert disk tiers of the layers in mlps (expert_disk.ExpertDisk.finish), then give each disk layer
    its host banks in the staging bank (MoE._disk_finish)."""
    layers = [m for m in mlps if getattr(m, "disk_pending", None) is not None]
    for tier in {id(m.disk_tier): m.disk_tier for m in layers}.values():
        tier.finish()
    for m in layers:
        m._disk_finish()
    for m, nxt in zip(layers, layers[1:]):
        if nxt.disk_tier is m.disk_tier:
            m.disk_next = nxt


PREFILL_STAGES: "weakref.WeakSet[PrefillStage]" = weakref.WeakSet()
"""The prefill stages of this process (link_prefill_stage), for prefill_pass."""

STAGELESS: "weakref.WeakSet" = weakref.WeakSet()
"""The GPU expert pools with one host copy that prompt steps read without a prefill stage (the latent MoE of Nano,
stageless_sync)."""

PROMPT_PASS = {"active": False, "synced": False, "number": 0}
"""The prompt step under way (prefill_pass): whether one, whether stageless_sync waited in it, and its number."""


def stageless_sync(pool) -> int:
    """Before a prompt step reads a pool with one host copy without a prefill stage: wait (once per prompt step) for
    the current stream and for the filler to take and finish every fill request, so that the store's slot table and
    the valid slots hold still during the step (decode steps alone move them). prefill_pass waits at the start of a
    prompt step for the pools that a step read so before (STAGELESS), before its layers are queued; a call outside a
    prompt step waits each time. Returns the number of the prompt step (cached tables of an older one are stale)."""
    from ..ops import expert_pool

    STAGELESS.add(pool)
    if PROMPT_PASS["active"] and PROMPT_PASS["synced"]:
        return PROMPT_PASS["number"]
    torch.cuda.current_stream(pool.device).synchronize()
    pool.shared.drain(every=True)
    expert_pool.wait_fills()
    if PROMPT_PASS["active"]:
        PROMPT_PASS["synced"] = True
    else:
        PROMPT_PASS["number"] += 1
    return PROMPT_PASS["number"]


@contextlib.contextmanager
def prefill_pass(tokens: int):
    """The forward pass of a step of `tokens` rows (Runner.run, Runner.run_payload). In a prompt step (more than
    SMALL_TOKENS rows: the products of MoE._large) each prefill stage with pool layers reads the slots and plans the
    copy of its first layer again before the layers are queued (PrefillStage.begin), and gives the plans of its banks
    to the filler after them (PrefillStage.end); the stages read the slots again at their first layer in every other
    pass (decode steps between can move experts). Pools with one host copy that prompt steps read without a stage
    (STAGELESS) get their wait for the filler here too (stageless_sync), once per prompt step."""
    stages = [s for s in PREFILL_STAGES if s.pooled] if tokens > SMALL_TOKENS else []
    prompt = tokens > SMALL_TOKENS
    try:
        if prompt:
            PROMPT_PASS.update(active=True, synced=False, number=PROMPT_PASS["number"] + 1)
            for pool in list(STAGELESS)[:1]:
                stageless_sync(pool)
        for stage in stages:
            PrefillStage.begin(stage)
        yield
        for stage in stages:
            PrefillStage.end(stage)
    finally:
        if prompt:
            PROMPT_PASS["active"] = False
        for stage in stages:
            stage.begun = False


def link_prefill_stage(mlps: list, visits: list[int] | None = None) -> PrefillStage | None:
    """The PrefillStage of a model's MoE layers with offloaded experts (None without): MoE layers and layers with
    the same expert stacks (Inkling2MoE). visits: the indices into mlps in the order a forward pass visits them, when
    layers run more than once (PrefillStage order)."""
    finish_disk_tiers(mlps)

    def offloaded(m) -> bool:
        stack = getattr(m, "gate_up", None)
        return getattr(stack, "host", None) is not None and cache_banks(stack) is not None

    staged = [m for m in mlps if offloaded(m)]
    if not staged:
        return None
    order = None
    if visits is not None:
        index = {id(m): i for i, m in enumerate(staged)}
        order = [index[id(mlps[v])] for v in visits if id(mlps[v]) in index]
    stage = PrefillStage(staged, order)
    PREFILL_STAGES.add(stage)
    return stage


def link_prefetch(mlps: list) -> int:
    """Link each MoE layer of mlps (in forward order) to the MoE layer PREFETCH_AHEAD MoE layers later for the decode
    prefetch (MoE._prefetch) where that layer has an expert cache with stage slots and FP16 gates, and no expert disk
    tier (its host banks are the staging bank, filled only for the step that needs them). Returns the number of
    linked layers."""
    moes = [m for m in mlps if isinstance(m, MoE)]
    linked = 0
    for a, b in zip(moes, moes[PREFETCH_AHEAD:]):
        cache = b.cache
        if (cache is None or not cache.stage or b.gates is None or not b.device.type == "cuda"
                or b.disk_layer is not None):
            continue
        a.prefetch_next = b
        b.pf_logits = torch.empty(PREFETCH_ROWS, b.gates.n, dtype=torch.float32, device=b.device)
        b.pf_event = torch.cuda.Event()
        linked += 1
    return linked


_PREFETCHING: dict = {}
"""Device index -> the MoE layers whose prefetch started since the last join_prefetch (MoE.pf_open)."""


def join_prefetch(device) -> None:
    """Make the current stream of device wait for the prefetch copies started since the last join (the end of a
    forward pass: each request is then complete before the next forward pass requests again, and a CUDA graph joins
    its side stream)."""
    layers = _PREFETCHING.pop(device_index(device), None)
    if layers is not None:
        for m in layers:
            m.pf_open = False
        torch.cuda.current_stream(device).wait_stream(side_stream(device, PREFETCH_STREAM))


def note_gpu_layout(kinds: tuple) -> None:
    """Report once per set of types that --expert-compute cpu leaves experts of these types to the GPU path (the CPU
    kernels do not have one of them; seventy.fallbacks, which /info lists)."""
    fallbacks.report(f"--expert-compute cpu: the {'/'.join(kinds)} experts stay on the GPU path (the GPU reads them "
                     "from host memory over PCIe)")


def cpu_reads_rows(kinds: tuple, prefix: str) -> bool:
    """Whether --expert-compute cpu computes the experts in host memory of a layer (prefix) whose GGUF projections
    are of the types kinds as stored (the rule of the layers' _cpu_layout, with experts in host memory: EXPERT_OFFLOAD
    above 0). The load then keeps the layer's i-quants in GGUF rows: the CPU kernels read rows, not the i-quant tiles
    of the GPU (kernels.GGUF_IQ_TILED)."""
    from ..ops import cpu_experts

    if not cpu_experts.enabled() or EXPERT_OFFLOAD <= 0 or prefix.startswith("mtp."):
        return False
    return memory.cpu_expert_types_ok(*kinds) and all(cpu_experts.has_type(kind) for kind in kinds)


def gguf_int8_takes(kind: str, k: int) -> bool:
    """Whether the int8 products of GGUF_INT8 (csrc/gguf_mmvq.cu) take experts of GGUF type kind with rows of k
    values (whole blocks; the Q8_1 activation blocks hold 32 values)."""
    from ..ops import kernels

    return kind in kernels.GGUF_MMVQ_TYPE_IDS and k % gguf.BLOCKS[kind][0] == 0 and k % 32 == 0


def expert_lora(layer):
    """The LoRA runtime (seventy.lora_runtime.LoraRuntime) when the step that runs now adds adapter terms on the
    routed experts of layer (LoraRuntime.expert_terms), else None. Fixed for a start: a path takes its form with terms
    on it, also in a CUDA graph capture; the plain graph set never has a runtime."""
    lora = LORA_HOOK.runtime
    return lora if lora is not None and lora.expert_terms(layer) else None


def loop_terms(layer, lora, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, up, act, down
               ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """The products of the one-expert-at-a-time paths (prefill on cuBLAS, GPU) with the step's adapter terms on the
    routed experts: up(e, rows) the gate/up product FP16 of local expert e for its token rows, act the activation of
    those rows (all experts at once), down(e, a) the down product (FP16 or FP32) of the activated rows. The gate/up
    products of all local pairs go into one buffer in plan order (by local expert, then pair), the terms go in before
    the activation and after the down product (lora.moe_terms), so each row gets the bits of the plain loop plus its
    terms. Returns (y FP32 [local pairs, out] with the pair weights in, the pairs in that order, the pair count of each
    local expert)."""
    k = layer.top_k
    flat = ids.reshape(-1).long()
    local = flat - layer.e0
    mine = torch.nonzero((local >= 0) & (local < layer.e1 - layer.e0)).reshape(-1)
    order = mine[torch.argsort(local[mine], stable=True)]
    counts = torch.bincount(local[order], minlength=layer.e1 - layer.e0).tolist()
    prow = torch.full((flat.numel(),), -1, dtype=torch.int32, device=x.device)
    prow[order] = torch.arange(order.numel(), dtype=torch.int32, device=x.device)
    pw = weights.reshape(-1).float()
    hs, start = [], 0
    for e, c in enumerate(counts):
        if c:
            hs.append(up(e, x[order[start : start + c] // k]))
            start += c
    if not hs:
        return x.new_zeros(0, x.shape[1], dtype=torch.float32), order, counts
    h = torch.cat(hs).contiguous()
    lora.moe_terms(layer, "gate_up", x, h, ids, prow=prow)
    a = act(h).contiguous()
    ys, start = [], 0
    for e, c in enumerate(counts):
        if c:
            ys.append(down(e, a[start : start + c]).float() * pw[order[start : start + c], None])
            start += c
    y = torch.cat(ys).contiguous()
    lora.moe_terms(layer, "down", a, y, ids, prow=prow, pair_weight=pw.contiguous())
    return y, order, counts


def gguf_int8_products(x: torch.Tensor, w: torch.Tensor, kind: str, k: int, out: torch.Tensor, plan: tuple,
                       row_div: int = 1, pair_weight: torch.Tensor | None = None, compact: int = 0,
                       ptrs: torch.Tensor | None = None) -> None:
    """The plan's pairs (slots of up to 8) of GGUF experts w (rows as stored, or the pointer table ptrs) times FP16 x
    on the int8 products of GGUF_INT8: x rounded to Q8_1 blocks (kernels.gguf_q8_1), then kernels.gguf_mmvq_rows
    (whole warps per weight row). Output as kernels.gguf_gemv: FP16 rows, or FP32 times pair_weight."""
    from ..ops import kernels

    kernels.gguf_mmvq_rows(kernels.gguf_q8_1(x), w, kind, k, out, plan, row_div=row_div, pair_weight=pair_weight,
                           compact=compact, ptrs=ptrs)


def requantize_q2_0(w: torch.Tensor, kind: str, k: int, chunk: int = 32) -> torch.Tensor:
    """GGUF expert blocks w (uint8 [experts, rows, bytes per row] on the GPU, type kind, rows of k values) as Q2_0
    blocks (uint8 [experts, rows, k / 64 * 18]): each block of 64 values gets the FP16 scale d with the least squared
    error over the grid {-1, 0, 1, 2} * d among 17 scales from max|x| / 2 to max|x|, and codes q + 1 four to a byte, as
    Strata quantizes its MTP drafter (github.com/Niko1221/Strata, MIT License, terminal/tools/mtp_pack.py q2_0)."""
    from ..ops import kernels

    experts, rows = w.shape[0], w.shape[1]
    out = torch.empty(experts, rows, k // 64 * 18, dtype=torch.uint8, device=w.device)
    factors = torch.linspace(0.5, 1.0, 17, device=w.device)
    for e0 in range(0, experts, chunk):
        e1 = min(experts, e0 + chunk)
        x = kernels.gguf_dequant(w[e0:e1].reshape(-1, w.shape[2]), kind, k).float().reshape(-1, 64)
        amax = x.abs().amax(dim=1, keepdim=True)
        best_err = torch.full_like(amax, float("inf"))
        best_d = torch.zeros_like(amax)
        for f in factors:
            d = amax * f
            inv = torch.where(d > 0, 1.0 / torch.where(d > 0, d, torch.ones_like(d)), torch.zeros_like(d))
            q = torch.clamp(torch.round(x * inv), -1, 2)
            err = ((q * d - x) ** 2).sum(dim=1, keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_d = torch.where(better, d, best_d)
        d16 = best_d.half()
        d = d16.float()
        inv = torch.where(d > 0, 1.0 / torch.where(d > 0, d, torch.ones_like(d)), torch.zeros_like(d))
        codes = (torch.clamp(torch.round(x * inv), -1, 2) + 1).to(torch.uint8).reshape(-1, 16, 4)
        packed = codes[:, :, 0] | (codes[:, :, 1] << 2) | (codes[:, :, 2] << 4) | (codes[:, :, 3] << 6)
        blocks = torch.cat((d16.view(torch.uint8).reshape(-1, 2), packed), dim=1)
        out[e0:e1] = blocks.reshape(e1 - e0, rows, -1)
    return out


class MoE:
    stage = None
    stage_index = -1
    stage_ptrs = None
    gguf = None
    cpu = None
    """The CPU store of the experts in host memory (cpu_experts.CpuExpertLayer) with --expert-compute cpu, else None."""
    nvfp4_src = None
    """(checkpoint, experts prefix) of NVFP4 experts with the expert disk tier: where _disk_nvfp4 finds each expert's
    tensors in the safetensors files."""
    cpu_pool = None
    """The GPU expert pool (expert_pool.ExpertPool) of the CPU store with --expert-compute cpu, else None."""
    gpu_resident = False
    """Whether some experts stay resident on the GPU beside the GPU expert pool (cpu_pool)."""
    disk_tier = None
    disk_layer = None
    disk_pending = None
    disk_next = None
    _disk_ahead = None
    _gguf_raw = None
    prefetch_next = None
    pf_pending = False
    pf_open = False
    SHARED = "shared_expert"
    """The name of the shared expert's module under the MLP."""
    lora_router = LoraSite()
    """The LoRA site of the router logits (layers.LoraSite.term, kind router; empty: none)."""
    lora_shared_gate = LoraSite()
    """The LoRA site of the shared expert's gate logit (one column; empty: none)."""

    def __init__(self, cfg: TextConfig, ckpt: Checkpoint, p: str, par: Parallel, dtype, device, keep_dense):
        self.cfg, self.par, self.dtype, self.device = cfg, par, dtype, torch.device(device)
        self.prefix = p
        self.keep_dense = keep_dense
        self.top_k = cfg.experts_per_token
        self.e0, self.e1 = balanced(cfg.num_experts, par.size, par.rank)
        self._load_router(ckpt, p, device)
        s0, s1 = par.span(cfg.shared_expert_intermediate_size, MLP_ALIGN)
        sp = f"{p}.{self.SHARED}"
        self.shared_gate_up = Linear(ckpt, [Source(f"{sp}.gate_proj", ((s0, s1),)),
                                            Source(f"{sp}.up_proj", ((s0, s1),))], dtype, device, keep_dense=keep_dense)
        self.shared_down = Linear(ckpt, [Source(f"{sp}.down_proj")], dtype, device, cols=(s0, s1),
                                  keep_dense=keep_dense)
        local = range(self.e0, self.e1)
        ep = f"{p}.experts"
        self.gguf = None
        self.cache = None
        scales = ckpt.expert_scales(ep) if hasattr(ckpt, "expert_scales") else {}
        if hasattr(ckpt, "experts") and all(t.type == "NVFP4" for t in ckpt.experts(ep).values()):
            self.gate_up, self.down = _gguf_nvfp4_stacks(ckpt.experts(ep), scales, self.e0, self.e1, device)
        elif scales:
            kinds = sorted({t.type for t in ckpt.experts(ep).values()})
            raise ValueError(f"{ep}: GGUF experts of {', '.join(kinds)} with a factor per expert (*_exps.scale): "
                             "seventy reads the factors of NVFP4 experts only")
        elif hasattr(ckpt, "experts") and any(t.type in gguf.FLOAT_TYPES for t in ckpt.experts(ep).values()):
            self._load_gguf_float(ckpt.experts(ep), dtype, device)
        elif hasattr(ckpt, "experts"):
            self._load_gguf(ckpt.experts(ep), device)
        elif f"{ep}.gate_up_proj" in ckpt:
            gate_up = _to_dtype(ckpt._slice(f"{ep}.gate_up_proj")[self.e0 : self.e1], dtype)
            down = _to_dtype(ckpt._slice(f"{ep}.down_proj")[self.e0 : self.e1], dtype)
            self._place_dense(gate_up, down, device)
        elif (FP8_EXPERTS and self.device.type == "cuda" and dtype == torch.float16 and not keep_dense
              and self._load_fp8(ckpt, ep, device)):
            pass
        elif ckpt.is_nvfp4(f"{ep}.{self.e0}.gate_proj"):
            n = self.e1 - self.e0
            if EXPERT_DISK > 0 and hasattr(ckpt, "tensor_span"):
                self.nvfp4_src = (ckpt, ep)
            gate_up = _stack_nvfp4(n, lambda e: [ckpt.nvfp4_part(f"{ep}.{self.e0 + e}.{m}_proj")
                                                 for m in ("gate", "up")], device)
            down = _stack_nvfp4(n, lambda e: [ckpt.nvfp4_part(f"{ep}.{self.e0 + e}.down_proj")], device)
            self.gate_up, self.down = gate_up, down
        else:
            gate_up = torch.stack([_to_dtype(torch.cat((ckpt.linear_part(f"{ep}.{e}.gate_proj"),
                                                        ckpt.linear_part(f"{ep}.{e}.up_proj"))), dtype) for e in local])
            down = torch.stack([_to_dtype(ckpt.linear_part(f"{ep}.{e}.down_proj"), dtype) for e in local])
            self._place_dense(gate_up, down, device)
        if self.gguf is not None:
            pass
        elif keep_dense and self.gate_up.nvfp4:
            n = self.e1 - self.e0
            self.gate_up = ExpertStack(weight=torch.stack([self.gate_up.dense(e, dtype) for e in range(n)]))
            self.down = ExpertStack(weight=torch.stack([self.down.dense(e, dtype) for e in range(n)]))
        elif self.device.type == "cuda" and dtype == torch.float16 and self.gate_up.packed is not None:
            n = self.e1 - self.e0
            offload = EXPERT_OFFLOAD if not p.startswith("mtp.") else 0.0
            hosted = int(round(n * offload))
            if hosted:
                cpu = self._cpu_nvfp4()
                pool = 0 if cpu else gpu_path_slots(n, hosted)
                slots = (self._cpu_pool_slots(n, hosted, (self._nvfp4_form(),), self._family(), nvfp4=True)
                         if cpu and self.nvfp4_src is None else 0)
                prefer = self._preference(p)
                resident = prefer[: max(0, n - hosted - pool - slots)]
                if self.nvfp4_src is not None:
                    self._disk_nvfp4(resident, pool, prefer, cpu)
                    resident = None
                    cpu = False
                else:
                    warm = store_order(n, set(resident), prefer, slots)[1]
                    for stack in (self.gate_up, self.down):
                        stack.to_gemm(resident, pool, pin=not cpu, last=warm)
                if cpu:
                    self.cpu_pool = self._nvfp4_to_cpu(prefer, slots=slots)
                if resident is not None and (pool or EXPERT_COUNT):
                    self.cache = ExpertCache(self.gate_up, self.down, [e for e in prefer if e not in set(resident)],
                                             count=EXPERT_COUNT, stage=EXPERT_PREFETCH)
            else:
                for stack in (self.gate_up, self.down):
                    stack.to_gemm()
                if EXPERT_COUNT and not p.startswith("mtp."):
                    self.cache = ExpertCache(self.gate_up, self.down, [], count=True)
            torch.cuda.empty_cache()
        if self.cache is None and EXPERT_COUNT and self.device.type == "cuda" and not p.startswith("mtp."):
            self.cache = ExpertCache.counting(self.e1 - self.e0, self.device)
        self.width = cfg.moe_intermediate_size
        self.gates = None
        self.gate_scale = 1.0
        if self.device.type == "cuda" and dtype == torch.float16:
            self.use_fp16_gates()

    @property
    def offloadable(self) -> bool:
        """Whether --expert-offload can keep a share of this layer's experts in host memory: NVFP4, FP8 and 16-bit
        stacks (BF16 and FP16 checkpoints, FP8 experts, GGUF float experts: _place_dense) and GGUF blocks on the exact
        kernel or on the int8 kernels (--gguf-int8); not on the CPU, not GGUF blocks on the other kernels."""
        if self.device.type != "cuda" or self.dtype != torch.float16 or getattr(self, "keep_dense", False):
            return False
        return self.gguf is None or bool(getattr(self, "gguf_exact", False) or getattr(self, "gguf_int8", False))

    def _load_gguf_float(self, experts: dict, dtype, device) -> None:
        """Routed experts of a GGUF file with a projection of a float type (gguf.FLOAT_TYPES) load as the experts of
        a BF16 checkpoint do: dense stacks gate_up [experts, 2 x width, hidden] (the gate rows, then the up rows) and
        down [experts, hidden, width] in dtype (FP16 on the GPU), from this rank's experts e0 .. e1 - 1
        (gguf.expert_values; a block type in such a layer is dequantized), with expert offload as _place_dense. The
        expert disk tier reads GGUF blocks as stored, not these stacks: with --expert-disk such a layer stops the
        load with the reason."""
        if EXPERT_DISK > 0 and not self.keep_dense and self._offload_plan() is not None:
            raise ValueError(f"{self.prefix}: --expert-disk reads GGUF experts of block types; these experts are of "
                             "a float type and load as 16-bit stacks (use --expert-offload without --expert-disk)")
        w = {name: _to_dtype(gguf.expert_values(experts[name], self.e0, self.e1), dtype)
             for name in ("gate", "up", "down")}
        self._place_dense(torch.cat((w.pop("gate"), w.pop("up")), dim=1), w.pop("down"), device)

    def _place_dense(self, gate_up: torch.Tensor, down: torch.Tensor, device) -> None:
        """The rank's 16-bit expert stacks (gate_up [experts, 2 x width, hidden], down [experts, hidden, width], in
        the layer's dtype, on the CPU): on the device; with expert offload (EXPERT_OFFLOAD of the experts of a CUDA
        layer in FP16 that is not the MTP layer and not keep_dense) the most used (_preference) in a GPU bank with
        EXPERT_POOL slots after them and the others in pinned host memory (ExpertStack.to_bank), with an ExpertCache
        for the slots, as for NVFP4 stacks."""
        plan = self._offload_plan() if not self.keep_dense else None
        if plan is None:
            self.gate_up = ExpertStack(weight=to_device(gate_up, device))
            self.down = ExpertStack(weight=to_device(down, device))
            return
        resident, pool, prefer = plan
        self.gate_up, self.down = ExpertStack(weight=gate_up), ExpertStack(weight=down)
        for stack in (self.gate_up, self.down):
            stack.to_bank(resident, pool, device)
        self._offload_cache(resident, pool, prefer)

    def _offload_plan(self) -> tuple[list[int], int, list[int]] | None:
        """(resident experts, pool slots, the experts by preference) of this rank's experts with expert offload
        (EXPERT_OFFLOAD of them in host memory, EXPERT_POOL slots, the most used resident: _preference), or None
        without it (no share, not CUDA FP16, the MTP layer), as the NVFP4 stacks take it."""
        n = self.e1 - self.e0
        offload = EXPERT_OFFLOAD if not self.prefix.startswith("mtp.") else 0.0
        hosted = int(round(n * offload))
        if not (hosted and self.device.type == "cuda" and self.dtype == torch.float16):
            return None
        pool = gpu_path_slots(n, hosted)
        prefer = self._preference(self.prefix)
        return prefer[: max(0, n - hosted - pool)], pool, prefer

    def _offload_cache(self, resident: list[int], pool: int, prefer: list[int]) -> None:
        """The ExpertCache of offloaded stacks (pool slots, warm with the preferred host experts; or counting only)."""
        if pool or EXPERT_COUNT:
            keep = set(resident)
            self.cache = ExpertCache(self.gate_up, self.down, [e for e in prefer if e not in keep], count=EXPERT_COUNT)
        torch.cuda.empty_cache()

    def _load_fp8(self, ckpt, ep: str, device) -> bool:
        """FP8 routed experts of a checkpoint (fp8_experts: block FP8 or FP8 with a scale per row, the gate rows then
        the up rows) as FP8 stacks for seventy_moe_fp8, with expert offload as _place_dense (ExpertStack.fp8_bank).
        False, with nothing kept, when the experts are not FP8 or cannot stay FP8 (they then load as FP16 copies)."""
        local = range(self.e0, self.e1)
        gate_up = fp8_experts(ckpt, [[f"{ep}.{e}.gate_proj", f"{ep}.{e}.up_proj"] for e in local], device)
        down = fp8_experts(ckpt, [[f"{ep}.{e}.down_proj"] for e in local], device) if gate_up is not None else None
        if down is None:
            return False
        self.gate_up, self.down = ExpertStack(), ExpertStack()
        self.gate_up.fp8, self.down.fp8 = gate_up, down
        plan = self._offload_plan()
        if plan is None:
            for stack in (self.gate_up, self.down):
                stack.fp8_bank(None, 0, device)
            if EXPERT_COUNT and not self.prefix.startswith("mtp."):
                self.cache = ExpertCache(self.gate_up, self.down, [], count=True)
            return True
        resident, pool, prefer = plan
        for stack in (self.gate_up, self.down):
            stack.fp8_bank(resident, pool, device)
        self._offload_cache(resident, pool, prefer)
        return True

    def _load_router(self, ckpt: Checkpoint, p: str, device) -> None:
        """The router (FP32 [E, H]: the rows of the num_experts experts that the layer loads) and the shared expert's
        gate (FP32 [1, H]). A router with more rows is cut to them: the MTP layer of a model with fewer experts than
        the MTP file (ggml-org's MTP file of Flash-Next, 512 experts, with ISTA-DASLab's Coder build, 256) when it
        loads the model's count (families.qwen.mtp_layer_experts: with --expert-offload). The layer then routes over
        the experts that it loads, and the FP16 gates (use_fp16_gates) keep the shared expert's gate at column
        num_experts, where _logits reads it (with the whole router, that column was the router's row 256: the MTP
        layer's decode steps took that expert's logit as the shared expert's gate)."""
        router = ckpt.tensor(f"{p}.gate.weight")
        self.router = to_device(router[: self.cfg.num_experts].float(), device)
        self.shared_gate = to_device(ckpt.tensor(f"{p}.shared_expert_gate.weight").float(), device)
        n = self.router.shape[0]
        self.lora_router = LoraSite.term(f"{p}.gate", (0, n), n, "router")
        self.lora_shared_gate = LoraSite.term(f"{p}.shared_expert_gate", (0, 1), 1, "router")

    def _route_logits(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(expert ids int32 [tokens, k], weights FP32 [tokens, k]) of router logits FP32 [tokens, >= E] on the GPU
        (kernels.moe_route: the softmax rule of the module docstring)."""
        from ..ops import kernels

        return kernels.moe_route(logits, self.top_k, self.cfg.norm_topk_prob, experts=self.cfg.num_experts)

    def _load_gguf(self, experts: dict, device) -> None:
        """Routed experts in GGUF blocks (gguf.GGUFCheckpoint.experts): this rank's experts e0 .. e1 - 1 of each of
        gate, up and down as uint8 [experts, rows, bytes per row] on the device, with their GGUF type and k. On the
        exact kernel, the types of kernels.GGUF_TILED (Q4_K, Q5_K, Q6_K) load as 32-row tiles, the i-quants of
        kernels.GGUF_IQ_TILED as 8-row tiles (not in a layer whose host experts the CPU computes: cpu_reads_rows) and
        the other types of kernels.GGUF_PLANAR repacked into planes. With GGUF_INT8 the decode steps of these layouts
        take the int8 configs of kernels.gguf_int8_config (int8_configs); rows that the exact kernel does not take, with
        gate and up of one type, llama.cpp's int8 products (gguf_int8)."""
        import numpy as np

        self.gguf = {}
        self._gguf_raw = experts if EXPERT_DISK > 0 else None
        for name, t in experts.items():
            k, n, total = t.dims
            rows = t.data.reshape(total, n, -1)[self.e0 : self.e1]
            w = to_device(torch.from_numpy(np.ascontiguousarray(rows)), device)
            if (MTP_EXPERTS == "q2_0" and self.prefix.startswith("mtp.") and t.type != "Q2_0" and k % 64 == 0
                    and w.is_cuda):
                self.gguf[name] = (requantize_q2_0(w, t.type, k), "Q2_0", k)
                del w
                torch.cuda.empty_cache()
            else:
                self.gguf[name] = (w, t.type, k)
        self.gate_up = self.down = ExpertStack()
        from ..ops import kernels

        (_, gkind, _), (_, ukind, _) = self.gguf["gate"], self.gguf["up"]
        fits = torch.device(device).type == "cuda" and all(
            kernels.gguf_gemv_fits(kind, k) for _, kind, k in self.gguf.values())
        self.gguf_int8 = GGUF_INT8 and not fits and gkind == ukind and all(
            gguf_int8_takes(kind, k) for _, kind, k in self.gguf.values())
        self.gguf_exact = not self.gguf_int8 and torch.device(device).type == "cuda" and all([
            kernels.gguf_exact(kind, k, "routed experts", EXPERT_PATH) for _, kind, k in self.gguf.values()])
        self.int8_configs = GGUF_INT8 and self.gguf_exact
        self.gguf_ptrs = {}
        if self.gguf_exact:
            cpu_rows = cpu_reads_rows(tuple(self.gguf[m][1] for m in ("gate", "up", "down")), self.prefix)
            for name, (w, kind, k) in list(self.gguf.items()):
                if cpu_rows and kind in kernels.GGUF_IQ_TILED:
                    continue
                if kind in kernels.GGUF_EXPERT_TILED and w.shape[1] % 32 == 0 and kernels.gguf_gemv_fits(
                        kernels.GGUF_EXPERT_TILED[kind], k):
                    for a in range(0, w.shape[0], GGUF_TILE_EXPERTS):
                        w[a : a + GGUF_TILE_EXPERTS] = kernels.gguf_tile_k(w[a : a + GGUF_TILE_EXPERTS], kind)
                    self.gguf[name] = (w, kernels.GGUF_EXPERT_TILED[kind], k)
                elif kind in kernels.GGUF_PLANAR:
                    self.gguf[name] = (kernels.gguf_planar(w, kind), kernels.GGUF_PLANAR[kind], k)
                    del w
            torch.cuda.empty_cache()
        if self.gguf_exact or (self.gguf_int8 and torch.device(device).type == "cuda"):
            offload = EXPERT_OFFLOAD if not self.prefix.startswith("mtp.") else 0.0
            local = self.e1 - self.e0
            hosted = int(round(local * offload))
            if hosted and torch.device(device).type == "cuda":
                if self._cpu_layout():
                    self._offload_gguf_cpu(hosted)
                else:
                    self._offload_gguf(hosted)

    def _family(self):
        """The model family of the layer (families.Family of its TextConfig: Qwen, or MiniCPM5 for SigmoidMoE)."""
        from .. import families

        return families.of(self.cfg)

    def _cpu_nvfp4(self) -> bool:
        """Whether the CPU computes this layer's repacked NVFP4 experts in host memory in decode steps
        (--expert-compute cpu; not the MTP layer)."""
        from ..ops import cpu_experts

        return cpu_experts.enabled() and not self.prefix.startswith("mtp.")

    def _cpu_layout(self) -> bool:
        """Whether the CPU computes this layer's experts in host memory in decode steps (--expert-compute cpu): the
        CPU kernels have each projection's type in the form that the exact GPU kernels read. Else a note (once per set
        of types) says that the experts stay on the GPU path."""
        from ..ops import cpu_experts

        if not cpu_experts.enabled() or self.prefix.startswith("mtp."):
            return False
        kinds = tuple(self.gguf[m][1] for m in ("gate", "up", "down"))
        if memory.cpu_expert_types_ok(*kinds) and all(cpu_experts.has_type(kind) for kind in kinds):
            return True
        note_gpu_layout(kinds)
        return False

    def _offload_gguf(self, hosted: int, pairs: tuple = (("gate", "up"), ("down", "pad"))) -> None:
        """Expert offload of GGUF experts (the exact kernel's tiles and planes, or the blocks as stored for the int8
        kernels of --gguf-int8): the most used experts (_preference) stay in a GPU bank per
        projection with EXPERT_POOL slots after them; the others go to pinned host memory, and each projection gets a
        pointer table (gguf_ptrs) to every expert's weights. Two stand-in stacks (pairs of projections of self.gguf;
        "pad" is a 16-byte placeholder), by default (gate, up) and (down, pad), present the banks as ExpertStack does,
        so that ExpertCache (decode) and PrefillStage (prefill) handle them as NVFP4 experts. The slots:
        gpu_path_slots."""
        from types import SimpleNamespace

        local = self.e1 - self.e0
        pool = gpu_path_slots(local, hosted)
        prefer = self._preference(self.prefix)
        resident = sorted(prefer[: max(0, local - hosted - pool)])
        keep = set(resident)
        off = [e for e in range(local) if e not in keep]
        bank_index = {e: i for i, e in enumerate(resident)}
        host_index = {e: i for i, e in enumerate(off)}
        banks, hosts, ptrs = {}, {}, {}
        first = next(iter(self.gguf.values()))[0]
        placeholder = torch.zeros(local, 1, 16, dtype=torch.uint8, device=first.device)
        names = [name for pair in pairs for name in pair if name != "pad"] + ["pad"]
        disk = EXPERT_DISK > 0 and first.is_cuda and self._gguf_raw is not None
        cached = [e for e in prefer if e not in keep]
        first_cached = cached[: disk_tier(first.device, self.par.rank).slots(len(off), self.top_k)] if disk else []
        arrays = {}
        for name in names:
            w = self.gguf[name][0] if name != "pad" else placeholder
            bank = torch.empty((len(resident) + pool, *w.shape[1:]), dtype=torch.uint8, device=w.device)
            if resident:
                bank[: len(resident)] = w[torch.tensor(resident, device=w.device)]
            if disk:
                host = None
                arrays[name] = w[torch.tensor(first_cached or [0], device=w.device)].cpu()
            else:
                host = pinned.empty((len(off), *w.shape[1:]))
                host.copy_(w[torch.tensor(off, device=w.device)].cpu())
            banks[name], hosts[name] = bank, host
            rows = [bank[bank_index[e]] if e in keep else None if host is None else host[host_index[e]]
                    for e in range(local)]
            ptrs[name] = expert_table(rows, w.device, PAD_ALIGN if name == "pad" else TILE_ALIGN)
            if name != "pad":
                self.gguf[name] = (bank, *self.gguf[name][1:])
            del w
        torch.cuda.empty_cache()

        def stack(a, b):
            return SimpleNamespace(gemm=SimpleNamespace(wpk=banks[a], wsc=banks[b]), gemm_ptrs=(ptrs[a], ptrs[b]),
                                   host=(hosts[a], hosts[b]), host_index=host_index, bank_index=bank_index,
                                   gemm_experts=local, pool=pool, on_gpu=len(resident), nvfp4=False,
                                   unused=(1,) if b == "pad" else ())

        self.gate_up, self.down = stack(*pairs[0]), stack(*pairs[1])
        self.gguf_ptrs = {name: ptrs[name] for name in names if name != "pad"}
        if disk:
            self._disk_register([name for pair in pairs for name in pair], host_index, banks, ptrs, arrays, cached,
                                pool)
            return
        if pool or EXPERT_COUNT:
            self.cache = ExpertCache(self.gate_up, self.down, [e for e in prefer if e not in keep],
                                     count=EXPERT_COUNT, stage=EXPERT_PREFETCH)

    def _prefetched(self) -> None:
        """Before this layer's plan: the request of its prefetch is consumed (one per step); with PREFETCH_WAIT the
        current stream waits until the copies are complete."""
        if self.pf_pending:
            self.pf_pending = False
            if PREFETCH_WAIT:
                torch.cuda.current_stream(self.device).wait_event(self.pf_event)

    def _prefetch(self, x: torch.Tensor) -> None:
        """After this layer's plan in a decode step: start the prefetch of the linked layer's experts (link_prefetch):
        its router on this layer's input x on the current stream (Eliseev and Mazur, "Fast Inference of
        Mixture-of-Experts Language Models with Offloading", 2023), its request, then kernels.expert_prefetch on the
        side stream while the layers in between compute. A layer that runs several times in one forward pass (the
        core layers of a looped model) requests again only after its previous prefetch is complete: the current
        stream waits for it first. A prefetch kernel therefore never runs beside the next request of its layer (it
        publishes its copies under the request it was started for), beside the plan that adopts them, or beside the
        router product that writes its logits."""
        nxt = self.prefetch_next
        t = x.shape[0]
        if nxt is None or t > PREFETCH_ROWS or nxt.pf_pending:
            return
        from ..ops import kernels

        cur = torch.cuda.current_stream(x.device)
        if nxt.pf_open:
            cur.wait_event(nxt.pf_event)
        logits = nxt.pf_logits[:t]
        kernels.dense_gemm(x, nxt.gates, out=logits)
        kernels.expert_prefetch_request(nxt.cache)
        side = side_stream(x.device, PREFETCH_STREAM)
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            kernels.expert_prefetch(logits, nxt.cfg.num_experts, nxt.e0, nxt.e1, PREFETCH_TOP, EXPERT_PREFETCH,
                                    nxt.cache)
            nxt.pf_event.record(side)
        nxt.pf_pending = True
        if not nxt.pf_open:
            nxt.pf_open = True
            _PREFETCHING.setdefault(x.device.index, []).append(nxt)

    def _offload_gguf_cpu(self, hosted: int) -> None:
        """Expert offload of GGUF experts with the experts in host memory computed on the CPU in decode steps
        (--expert-compute cpu): the most used experts (_preference) stay in a GPU bank per projection (no GPU slots),
        the others go to the CPU store (cpu_experts.CpuExpertLayer, SwiGLU, gate and up in two regions) in the form
        that the exact GPU kernels read (GGUF rows, planes or tiles): one host copy, page-locked. The pointer tables
        (gguf_ptrs) lead to the bank or to the CPU store, and the stand-in stacks present the store's regions as the
        host arrays of _offload_gguf, so that prefill steps read the experts in host memory as there (PrefillStage).
        With the expert disk tier (--expert-disk) the host experts stay in the model files: the store computes from
        the tier's staging bank (CpuExpertLayer.attach in _disk_finish), which each step fills with the experts that
        it uses before the CPU and the GPU read them (_cpu_side, PrefillStage)."""
        from types import SimpleNamespace

        from ..ops import cpu_experts

        from ..ops import expert_pool

        local = self.e1 - self.e0
        prefer = self._preference(self.prefix)
        (gw, gkind, dim), (uw, ukind, _), (dw, dkind, width) = (self.gguf[m] for m in ("gate", "up", "down"))
        disk = EXPERT_DISK > 0 and self.device.type == "cuda" and self._gguf_raw is not None
        slots = 0 if disk else self._cpu_pool_slots(local, hosted, (gkind, ukind, dkind), self._family())
        resident = sorted(prefer[: local - hosted - slots])
        keep = set(resident)
        off, warm = store_order(local, keep, prefer, slots)
        bank_index = {e: i for i, e in enumerate(resident)}
        host_index = {e: i for i, e in enumerate(off)}
        cached = [e for e in prefer if e not in keep]
        first = cached[: disk_tier(self.device, self.par.rank).slots(len(off), self.top_k)] if disk else []
        single = bool(slots) and memory.EXPERT_CACHE_COPY == "single"
        stored = off[: len(off) - len(warm)] if single else off
        capacity = len(stored) + (memory.CACHE_COPY_SPARES if single else 0)
        self.cpu = cpu_experts.CpuExpertLayer(ukind, dkind, local, dim, width, 0.0, device=self.device,
                                              top_k=self.top_k, slots=capacity, act=cpu_experts.ACT_SWIGLU,
                                              gate_type=gkind, pairs=True)
        if not disk:
            for a in range(0, len(stored), 64):
                part = torch.tensor(stored[a : a + 64], device=gw.device)
                self.cpu.load(stored[a : a + 64], gw[part].cpu().numpy(), dw[part].cpu().numpy(),
                              uw[part].cpu().numpy())
            self.cpu.pin()
        warm_rows = None
        if single:
            rows = {region: {e: w[e].cpu().numpy() for e in warm} for region, w in ((0, gw), (2, uw), (1, dw))}

            def warm_rows(region: int, e: int, rows=rows) -> np.ndarray:
                return rows[region][e]
        del gw, uw, dw
        regions = {"gate": 0, "up": 2, "down": 1}
        banks, hosts, ptrs, arrays = {}, {}, {}, {}
        for name, region in regions.items():
            w = self.gguf[name][0]
            bank = torch.empty((len(resident), *w.shape[1:]), dtype=torch.uint8, device=w.device)
            if resident:
                bank[:] = w[torch.tensor(resident, device=w.device)]
            if disk:
                arrays[name] = w[torch.tensor(first or [0], device=w.device)].cpu()
                hosts[name] = None
                ptrs[name] = expert_table([bank[bank_index[e]] if e in keep else None for e in range(local)],
                                          w.device)
            else:
                host = self.cpu.expert_pointers(region)
                table = [bank[bank_index[e]].data_ptr() if e in keep else host.get(e, 0) for e in range(local)]
                hosts[name] = self.cpu.host_view(region)
                ptrs[name] = torch.tensor(table, dtype=torch.int64, device=w.device)
            banks[name] = bank
            self.gguf[name] = (bank, *self.gguf[name][1:])
            del w
        banks["pad"] = torch.zeros(len(resident), 1, 16, dtype=torch.uint8, device=self.device)
        if disk:
            hosts["pad"] = None
            ptrs["pad"] = expert_table([banks["pad"][bank_index[e]] if e in keep else None for e in range(local)],
                                       self.device, PAD_ALIGN)
        else:
            hosts["pad"] = pinned.empty((max(len(off), self.cpu.slots), 1, 16))
            hosts["pad"].zero_()
            ptrs["pad"] = torch.tensor([banks["pad"][bank_index[e]].data_ptr() if e in keep
                                        else hosts["pad"][host_index[e]].data_ptr() for e in range(local)],
                                       dtype=torch.int64, device=self.device)
        torch.cuda.empty_cache()

        def stack(a, b):
            return SimpleNamespace(gemm=SimpleNamespace(wpk=banks[a], wsc=banks[b]), gemm_ptrs=(ptrs[a], ptrs[b]),
                                   host=(hosts[a], hosts[b]), host_index=host_index, bank_index=bank_index,
                                   gemm_experts=local, pool=0, on_gpu=len(resident), nvfp4=False,
                                   unused=(1,) if b == "pad" else ())

        self.gate_up, self.down = stack("gate", "up"), stack("down", "pad")
        if not disk:
            for st in (self.gate_up, self.down):
                staged_part(st, len(off) - len(warm))
        self.gguf_ptrs = {name: ptrs[name] for name in regions}
        self._set_cpu_mask(off, [e for e in prefer if e not in keep])
        if disk:
            arrays["pad"] = torch.zeros(max(1, len(first)), 1, 16, dtype=torch.uint8)
            self.disk_cpu_regions = regions
            self._disk_register(["gate", "up", "down", "pad"], host_index, banks, ptrs, arrays, cached, 0)
            return
        self.gpu_resident = bool(resident)
        if slots:
            self.cpu_pool = expert_pool.ExpertPool(
                self.cpu, off, slots, (ukind, dkind), (0, 0), 0.0, self.device, [e for e in prefer if e not in keep],
                e0=self.e0, gated=expert_pool.Gated(cpu_experts.ACT_SWIGLU, cpu_experts.MODE_GGUF, 0, (1.0, 1.0),
                                                    {0: gkind, 2: ukind, 1: dkind}), single=single,
                warm_rows=warm_rows)
            if single:
                self.gate_up.single_pool = self.down.single_pool = self.cpu_pool
        if EXPERT_COUNT:
            self.cache = ExpertCache(self.gate_up, self.down, [], count=True)

    def _cpu_pool_slots(self, local: int, hosted: int, kinds: tuple, family, nvfp4: bool = False) -> int:
        """The GPU expert pool slots (the GPU expert cache: expert_pool.slots_for of the GPU share local - hosted) of a
        gated or NVFP4 layer whose experts the CPU computes, for the stored forms kinds that the pool kernels read
        (expert_pool.has_types; else a note once and 0); 0 when the cache is off for the layer's family
        (families.Family) and the form of its experts (nvfp4: NVFP4 GEMM tiles, else GGUF blocks;
        memory.expert_cache_on)."""
        from ..ops import expert_pool

        if not memory.expert_cache_on(family, nvfp4):
            return 0
        pooled = expert_pool.enabled() and expert_pool.has_types(*kinds)
        if expert_pool.enabled() and not pooled and hosted < local:
            expert_pool.note_no_pool(tuple(kinds))
        return expert_pool.slots_for(local - hosted) if pooled and not self.prefix.startswith("mtp.") else 0

    def _pool_step(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, gpu_rows,
                   pair_weight: torch.Tensor | None = None, scales: torch.Tensor | None = None) -> torch.Tensor:
        """The weighted output row of each pick (FP32 [t * k, dim]) of a decode step with the GPU expert pool
        (cpu_pool, --expert-compute cpu): the pool's classify sorts the picks into the GPU's resident experts
        (gpu_rows(plan, y, gids): the layer's own GPU kernels write the rows of the picks gids, the others -1), those
        in a valid slot (the pool kernels with the CPU's numerics) and the misses (the CPU, on side stream 5, at the
        same time; the pool requests fills for some of them). ids int [t, k]; weights: the routing weights; pair_weight:
        FP32 [t * k] of the down product (default weights); scales: each pick's factor on its gate and up sums (FP32
        [t * k]) or None. LoRA terms on the routed experts (seventy.lora_host): the CPU and the pool add them in one
        order, the resident rows in gpu_rows; the down terms take the routing weights. At one pool setting the rows do
        not depend on which experts the pool holds. The rows of other ranks' picks are not written."""
        from ..ops import kernels

        t, k = ids.shape
        flat = ids.reshape(-1).int().contiguous()
        pw = (weights.reshape(-1).float() if pair_weight is None else pair_weight.reshape(-1).float()).contiguous()
        sc = scales.reshape(-1).float().contiguous() if scales is not None else None
        lora = LORA_HOOK.runtime
        buffers = lora.host.step_buffers(self) if lora is not None else None
        tw = weights.reshape(-1).float().contiguous() if buffers is not None and pair_weight is not None else None
        cpu_ids = self.cpu.pick_ids(t, k)
        gids, pool_ids, plan = self.cpu_pool.classify(flat, cpu_ids)
        cur = torch.cuda.current_stream(x.device)
        side = side_stream(x.device, 5)
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            y_cpu = self.cpu.step_picks(x, pw.view(t, k), sc.view(t, k) if sc is not None else None, lora=buffers,
                                        lora_weights=tw.view(t, k) if tw is not None else None)
        y = torch.empty(t * k, x.shape[1], dtype=torch.float32, device=x.device)
        if self.gpu_resident:
            gpu_rows(kernels.moe_plan(gids, self.e0, self.e1, 8), y, gids)
        terms = lora.host.pool(self, tw if tw is not None else pw) if buffers is not None else None
        self.cpu_pool.gated_rows(x, plan, pool_ids, y, k, pw, sc, tokens=t, lora=terms)
        cur.wait_stream(side)
        self.cpu_pool.merge(y, y_cpu, cpu_ids)
        return y

    def _set_cpu_mask(self, hosted: list[int], prefer: list[int]) -> None:
        """cpu_mask (bool [local experts] on the GPU): the host experts that the CPU computes in decode steps, all
        but cpu_experts.gpu_read of them (prefer: the host experts in order of preference); gpu_any: whether the GPU
        computes any expert in decode steps."""
        from ..ops import cpu_experts

        local = self.e1 - self.e0
        read = set(cpu_experts.gpu_read(prefer))
        mask = torch.zeros(local, dtype=torch.bool)
        mask[[e for e in hosted if e not in read]] = True
        self.cpu_mask = mask.to(self.device)
        self.gpu_any = len(hosted) - int(mask.sum()) + (local - len(hosted)) > 0

    def _count_picks(self, ids: torch.Tensor) -> None:
        """Add every local pick of a decode step with experts on the CPU to the expert use counts (--expert-profile),
        without host synchronization."""
        if self.cache is None or self.cache.uses is None:
            return
        local = ids.reshape(-1).long() - self.e0
        inside = (local >= 0) & (local < self.cache.uses.numel())
        self.cache.uses.index_add_(0, local.clamp(0, self.cache.uses.numel() - 1), inside.int())

    def _host_picks(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(host bool: the picks of this rank's experts of cpu_mask, cpu_ids int32: their local expert ids, the ids
        of the CPU store, and -1 for the others) of the global expert ids of a step."""
        local = ids.long() - self.e0
        n = self.cpu_mask.numel()
        host = (local >= 0) & (local < n) & self.cpu_mask[local.clamp(0, n - 1)]
        return host, torch.where(host, local, -1).int()

    def _cpu_side(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
                  scales: torch.Tensor | None = None, routing: torch.Tensor | None = None) -> tuple:
        """The CPU's part of a step, (host [t, k]: the picks of cpu_mask, inputs, y_cpu, current stream, side stream):
        the CPU computes the host picks (cpu_experts step, one row per pick, local expert ids: _host_picks) on side
        stream 5 while the current stream goes on. inputs holds the tensors that the side stream reads (the local ids,
        weights, scales): the caller keeps the tuple until _cpu_join. A tensor that is freed before the streams join
        goes back to the current stream's cache at once, and the current stream can write the memory before the side
        stream reads it (wrong or NaN rows of the host picks). A layer of the expert disk tier first gets the host
        experts that the step uses into the staging bank (_stage_disk, on the current stream, which the side stream
        and the GPU's picks wait for); the next layer's stage comes after _cpu_join. Without GPU picks (gpu_any False:
        the CPU holds every local expert) host is None and the CPU takes the local ids as they are: the library skips
        the ids of other ranks' experts (below 0 or above its experts). In a LoRA step with adapter terms on the
        layer's experts (seventy.lora_host) the CPU adds the terms of its picks; routing: the routing weights [t, k] of
        the down terms when weights hold more than them (else the weights)."""
        if getattr(self, "disk_layer", None) is not None:
            self._stage_disk(ids.reshape(-1).to(torch.int32).contiguous())
        if self.gpu_any:
            host, cpu_ids = MoE._host_picks(self, ids)
        else:
            host, cpu_ids = None, ids if self.e0 == 0 else ids - self.e0
        lora = LORA_HOOK.runtime
        buffers = lora.host.step_buffers(self) if lora is not None else None
        routing = routing if buffers is not None else None
        cur = torch.cuda.current_stream(x.device)
        side = side_stream(x.device, 5)
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            y_cpu = self.cpu.step(x, cpu_ids, weights, scales, lora=buffers, lora_weights=routing)
        return host, (x, cpu_ids, weights, scales, routing), y_cpu, cur, side

    @staticmethod
    def _cpu_join(y: torch.Tensor | None, job: tuple) -> torch.Tensor:
        """The rows of a step's picks (job: the result of _cpu_side): y_cpu for the host picks, y (the GPU's rows,
        None without GPU picks) for the others, once the current stream waits for the side stream."""
        host, _, y_cpu, cur, side = job
        cur.wait_stream(side)
        out = y_cpu if y is None else torch.where(host.reshape(-1, 1), y_cpu, y)
        if not torch.cuda.is_current_stream_capturing():
            y_cpu.record_stream(cur)
        return out

    def _gguf_cpu_step(self, x: torch.Tensor, norm: tuple | None = None):
        """A step of up to SMALL_TOKENS tokens with experts on the CPU (--expert-compute cpu): the picks of cpu_mask
        run on the CPU (cpu_experts, on side stream 5) and give one row per pick; the others run on the GPU at the
        same time on the kernels of _gguf_call (the plan skips the CPU picks, whose id becomes -1 there). moe_finish
        adds the rows of both in the order of the GPU path."""
        from ..ops import kernels

        t, k = x.shape[0], self.top_k
        (gw, gkind, hidden), (uw, ukind, _), (dw, dkind, width) = (self.gguf[m] for m in ("gate", "up", "down"))
        shared, join = self._shared_side(x)
        logits, gate = self._logits(x)
        ids, weights = self._route_logits(logits)
        ids = ids.reshape(t, k)
        self._count_picks(ids)

        lora = expert_lora(self)

        def gpu_rows(plan, y, gids):
            gp = self.gguf_ptrs
            if gkind == ukind:
                a = torch.empty(t * k, gw.shape[1], dtype=torch.float16, device=x.device)
                kernels.gguf_gemv_swiglu(x, gw, uw, gkind, hidden, a, plan, row_div=k, gate_ptrs=gp["gate"],
                                         up_ptrs=gp["up"],
                                         addend=lora.expert_addend(self, x, gids) if lora is not None else None)
            else:
                h = torch.empty(t * k, 2 * gw.shape[1], dtype=torch.float16, device=x.device)
                kernels.gguf_gemv(x, gw, gkind, hidden, h[:, : gw.shape[1]], plan, row_div=k, ptrs=gp["gate"])
                kernels.gguf_gemv(x, uw, ukind, hidden, h[:, gw.shape[1] :], plan, row_div=k, ptrs=gp["up"])
                if lora is not None:
                    lora.moe_terms(self, "gate_up", x, h, gids)
                a = ops.silu_mul(h)
            kernels.gguf_gemv(a, dw, dkind, width, y, plan, pair_weight=weights.reshape(-1), ptrs=gp["down"])
            if lora is not None:
                lora.moe_terms(self, "down", a, y, gids, pair_weight=weights.reshape(-1))

        if self.cpu_pool is not None:
            y = self._pool_step(x, ids, weights, gpu_rows)
            return kernels.moe_finish(y, ids.reshape(-1), k, self.e0, self.e1, join(shared), gate, norm=norm)
        job = self._cpu_side(x, ids, weights)
        y = None
        if self.gpu_any:
            gids = torch.where(job[0], -1, ids).int().reshape(-1)
            y = torch.empty(t * k, dw.shape[1], dtype=torch.float32, device=x.device)
            gpu_rows(kernels.moe_plan(gids, self.e0, self.e1, 8), y, gids)
        y = self._cpu_join(y, job)
        return kernels.moe_finish(y, ids.reshape(-1), k, self.e0, self.e1, join(shared), gate, norm=norm)

    def _nvfp4_cpu_step(self, x: torch.Tensor, norm: tuple | None = None):
        """A step of up to SMALL_TOKENS tokens of repacked NVFP4 experts with the experts in host memory on the CPU
        (--expert-compute cpu): as _gguf_cpu_step, with the GPU picks on the kernels of _small."""
        from ..ops import kernels

        t, k = x.shape[0], self.top_k
        logits, gate = self._logits(x)
        ids, weights = self._route_logits(logits)
        ids = ids.reshape(t, k)
        self._count_picks(ids)
        shared = self.shared_down(ops.silu_mul(self.shared_gate_up(x)))
        lora = expert_lora(self)

        def gpu_rows(plan, y, gids):
            h = torch.empty(t * k, self.gate_up.n, dtype=torch.float16, device=x.device)
            self._experts(x, k, self.gate_up, plan, 8, h)
            if lora is not None:
                lora.moe_terms(self, "gate_up", x, h, gids)
            a = ops.silu_mul(h)
            self._experts(a, 1, self.down, plan, 8, y, pair_weight=weights.reshape(-1))
            if lora is not None:
                lora.moe_terms(self, "down", a, y, gids, pair_weight=weights.reshape(-1))

        if self.cpu_pool is not None:
            y = self._pool_step(x, ids, weights, gpu_rows)
            return kernels.moe_finish(y, ids.reshape(-1), k, self.e0, self.e1, shared, gate, norm=norm)
        job = self._cpu_side(x, ids, weights)
        y = None
        if self.gpu_any:
            gids = torch.where(job[0], -1, ids).int().reshape(-1)
            y = torch.empty(t * k, x.shape[1], dtype=torch.float32, device=x.device)
            gpu_rows(kernels.moe_plan(gids, self.e0, self.e1, 8), y, gids)
        y = self._cpu_join(y, job)
        return kernels.moe_finish(y, ids.reshape(-1), k, self.e0, self.e1, shared, gate, norm=norm)

    def _nvfp4_form(self) -> str:
        """The CPU store's form of the repacked NVFP4 experts: NVFP4G32 for one scale per 32 values
        (ExpertStack.scale_group), else NVFP4G."""
        return "NVFP4G32" if getattr(self.gate_up, "scale_group", 16) == 32 else "NVFP4G"

    def _nvfp4_cpu_layer(self, slots: int, interleaved: bool = False, act: int | None = None, clamp: float = 0.0,
                         pool: bool = False):
        """The CPU store (cpu_experts.CpuExpertLayer) of the repacked NVFP4 stacks with `slots` experts (see
        _nvfp4_to_cpu for the forms). pool: the layer has GPU expert pool slots (one row per pick, also for the
        clamped squared ReLU)."""
        from ..ops import cpu_experts

        gu, dn = self.gate_up, self.down
        if act is None:
            act = cpu_experts.ACT_SWIGLU
        kind = MoE._nvfp4_form(self)
        relu2 = act == cpu_experts.ACT_RELU2
        return cpu_experts.CpuExpertLayer(
            kind, kind, self.e1 - self.e0, gu.gemm.k, dn.gemm.k, clamp, device=self.device, top_k=self.top_k,
            slots=slots, act=act, gate_type=None if relu2 else kind,
            fused=0 if relu2 else cpu_experts.INTERLEAVED if interleaved else cpu_experts.FUSED_ROWS,
            caps=getattr(self, "caps", (1.0, 1.0)), pairs=not relu2 or pool,
            mode=cpu_experts.MODE_NVFP4 if interleaved or relu2 else cpu_experts.MODE_GGUF)

    def _nvfp4_to_cpu(self, prefer: list[int], interleaved: bool = False, act: int | None = None,
                      clamp: float = 0.0, slots: int = 0) -> "expert_pool.ExpertPool | None":
        """Move the host experts of the repacked NVFP4 stacks (ExpertStack.to_gemm without GPU slots) into the CPU
        store (cpu_experts.CpuExpertLayer, NVFP4 GEMM tiles: codes and scales as the GPU kernels read them, one scale
        per 16 values or per 32 (ExpertStack.scale_group: NVFP4G32), the row factors alpha / 2^7): the stacks' host
        arrays become views of the store (one host copy, read by the GPU in prefill steps) and their pointer tables
        lead there. gate_up holds the gate rows, then the up rows (SwiGLU), or alternating rows (interleaved: SiTU-GLU
        of Inkling 2, as its kernel's epilogue, without FP16 rounding of the gate and up products), or the up rows of
        the clamped squared ReLU (act ACT_RELU2 with clamp: the latent MoE of Nano, applied to the FP32 product as
        seventy_moe_mma_act does, and the sums per token). slots: the GPU expert pool slots (the store holds their
        experts too, with one row per pick); returns the pool (expert_pool.ExpertPool) when there are slots, else
        None."""
        from ..ops import cpu_experts, expert_pool

        gu, dn = self.gate_up, self.down
        hosted = sorted(gu.host_index, key=gu.host_index.get)
        local = self.e1 - self.e0
        if act is None:
            act = cpu_experts.ACT_SWIGLU
        kind = MoE._nvfp4_form(self)
        relu2 = act == cpu_experts.ACT_RELU2
        warm = [e for e in prefer if e in set(hosted)][:slots]
        single = bool(warm) and memory.EXPERT_CACHE_COPY == "single"
        stored = hosted[: len(hosted) - len(warm)] if single else hosted
        capacity = len(stored) + (memory.CACHE_COPY_SPARES if single else 0)
        self.cpu = MoE._nvfp4_cpu_layer(self, capacity, interleaved, act, clamp, pool=slots > 0)
        shift = nvfp4.GEMM_ALPHA_SHIFT
        for a in range(0, len(hosted), 64):
            part = hosted[a : a + 64]
            if a < len(stored):
                load = part[: len(stored) - a]
                n = len(load)
                self.cpu.load(load, gu.host[0][a : a + n].numpy(), dn.host[0][a : a + n].numpy(), None,
                              gu.host[1][a : a + n].numpy(), dn.host[1][a : a + n].numpy())
            for proj, stack in ((0, gu), (1, dn)):
                alpha = stack.gemm.alpha.view(local, -1)[torch.tensor(part, device=stack.gemm.alpha.device)]
                self.cpu.set_alpha(proj, part, (alpha[:, : stack.gemm.n] / shift).cpu().numpy())
        self.cpu.pin()
        warm_rows = None
        if single:
            at = {e: i for i, e in enumerate(hosted)}
            rows = {region: {e: stack.host[half][at[e]].numpy().copy() for e in warm}
                    for region, stack, half in ((0, gu, 0), (3, gu, 1), (1, dn, 0), (4, dn, 1))}

            def warm_rows(region: int, e: int, rows=rows) -> np.ndarray:
                return rows[region][e]
        for stack, (codes, scales) in ((gu, (0, 3)), (dn, (1, 4))):
            shapes = ((self.cpu.slots, *stack.host[0].shape[1:]), (self.cpu.slots, *stack.host[1].shape[1:]))
            stack.host = (self.cpu.host_view(codes).view(shapes[0]), self.cpu.host_view(scales).view(shapes[1]))
            tables = [stack.gemm_ptrs[0].cpu(), stack.gemm_ptrs[1].cpu()]
            for half, region in enumerate((codes, scales)):
                where = self.cpu.expert_pointers(region)
                for e in hosted:
                    tables[half][e] = where.get(e, 0)
            stack.gemm_ptrs = tuple(t.to(self.device) for t in tables)
        if slots:
            for stack in (gu, dn):
                staged_part(stack, len(hosted) - min(slots, len(hosted)))
        MoE._set_cpu_mask(self, hosted, [e for e in prefer if e in set(hosted)])
        if not slots:
            return None
        self.gpu_resident = len(hosted) < local
        alpha = {r: (stack.gemm.alpha.view(local, -1)[:, : stack.gemm.n] / shift).float().contiguous()
                 for r, stack in ((0, gu), (1, dn))}
        fused = 0 if relu2 else cpu_experts.INTERLEAVED if interleaved else cpu_experts.FUSED_ROWS
        mode = cpu_experts.MODE_NVFP4 if interleaved or relu2 else cpu_experts.MODE_GGUF
        pool = expert_pool.ExpertPool(
            self.cpu, hosted, slots, (kind, kind), (0, 0), 0.0, self.device, [e for e in prefer if e in set(hosted)],
            e0=self.e0, gated=expert_pool.Gated(act, mode, fused, getattr(self, "caps", (1.0, 1.0)),
                                                {0: kind, 1: kind}, alpha, clamp=clamp), single=single,
            warm_rows=warm_rows)
        if single:
            gu.single_pool = dn.single_pool = pool
        return pool

    def _disk_register(self, names: list[str], host_index: dict, banks: dict, ptrs: dict, arrays: dict,
                       cached: list[int], pool: int) -> None:
        """Register the layer's offloaded GGUF experts with the device's expert disk tier (expert_disk): the
        descriptor of each of the 4 host-bank arrays (names: the arrays of gate_up, then of down, as _offload_gguf
        pairs them; "pad" is the 16-byte placeholder) from the GGUF tensors in their mapped files (_gguf_raw), and
        the host-bank arrays of the first offloaded experts by use (cached) for the host cache. The host banks,
        pointer table entries of the offloaded experts and the expert cache follow when the tier has its staging
        bank (_disk_finish)."""
        from .. import gguf
        from . import expert_disk

        tier = disk_tier(self.device, self.par.rank)
        descs, shapes = [], []
        for name in names:
            if name == "pad":
                descs.append(expert_disk.zero_desc(16))
                shapes.append((1, 16))
                continue
            t = self._gguf_raw[name]
            if getattr(self, "gguf_float", False) and t.type in gguf.FLOAT_TYPES and t.type != "F16":
                raise ValueError(f"{self.prefix} {name}: the expert disk tier reads the experts as stored, and "
                                 f"{t.type} experts load as FP16 values (F16 and the quantized types can stay on disk)")
            desc = expert_disk.gguf_tensor_desc(t, self.gguf[name][1], self.e0, tier.file)
            if desc[1] != banks[name][0].numel():
                raise ValueError(f"the disk tier's layout of {self.prefix} {name} ({t.type}) has {desc[1]} bytes "
                                 f"per expert, the GPU bank {banks[name][0].numel()}")
            descs.append(desc)
            shapes.append(tuple(banks[name].shape[1:]))
        slots = tier.slots(len(host_index), self.top_k)
        initial = [(e, [arrays[name][i] for name in names]) for i, e in enumerate(cached[:slots])]
        MoE._disk_add(self, names, host_index, descs, shapes, initial, ptrs, cached, pool)
        self._gguf_raw = None

    def _disk_add(self, names: list[str], host_index: dict, descs: list, shapes: list, initial: list, ptrs: dict,
                  cached: list[int], pool: int, sources: dict | None = None) -> None:
        """Add the layer to the device's tier (ExpertDisk.add_layer: the 4 arrays' descriptors, host-bank shapes per
        expert and sources, the initial host cache) and keep what _disk_finish needs."""
        tier = disk_tier(self.device, self.par.rank)
        hi = [host_index.get(e, -1) for e in range(self.e1 - self.e0)]
        self.disk_tier = tier
        self.disk_pending = (names, ptrs, cached, pool)
        self.disk_layer = tier.add_layer(self, hi, descs, shapes, initial, sources)

    def _disk_nvfp4(self, resident: list[int], pool: int, prefer: list[int], cpu: bool = False) -> None:
        """Expert offload of NVFP4 checkpoint experts with the expert disk tier (--expert-disk; _disk_gemm): the tier
        reads each offloaded expert's codes and E4M3 scales from the safetensors files (the gate rows, then the up
        rows, of their own tensors) into the GEMM tiles of the host banks. ValueError for scales that the files do
        not hold as E4M3 bytes (CSF-coded). cpu (--expert-compute cpu): the CPU store of _nvfp4_to_cpu computes from
        the staging bank."""
        ckpt, ep = self.nvfp4_src

        def name(proj: str, part: str):
            def at(e: int) -> str:
                module = f"{ep}.{self.e0 + e}.{proj}_proj"
                if part == "scales":
                    if f"{module}.weight_scale" not in ckpt:
                        raise ValueError(f"{module}: --expert-disk reads the E4M3 block scales of NVFP4 experts as "
                                         "stored; this checkpoint keeps them CSF-coded")
                    return f"{module}.weight_scale"
                return f"{module}.weight" if ckpt.kind(module) == "modelopt-nvfp4" else f"{module}.weight_packed"
            return at

        sources = [[name("gate", "codes"), name("up", "codes")], [name("gate", "scales"), name("up", "scales")],
                   [name("down", "codes")], [name("down", "scales")]]
        self._disk_gemm(resident, pool, prefer, ckpt, sources, ["codes", "scales", "codes", "scales"],
                        self._nvfp4_cpu_layer if cpu else None)
        self.nvfp4_src = None

    def _disk_gemm(self, resident: list[int], pool: int, prefer: list[int], ckpt, sources: list | None,
                   parts: list[str] | None, cpu_layer=None, group: int = 16, blocks: dict | None = None) -> None:
        """Expert offload of repacked NVFP4 stacks (ExpertStack.to_gemm) with the expert disk tier: the stacks repack
        without host copies of the offloaded experts, and the tier reads each offloaded expert from the safetensors
        files into the GEMM tiles of the host banks (seventy_expert_disk_sources; transforms NVFP4_CODES,
        NVFP4_SCALES or MXFP4_SCALES, expert_disk.nvfp4_desc), the most used first in its host cache. sources: per
        host array (gate_up codes and scales, down codes and scales) the tensor name of each source for a local
        expert (functions e -> name, or e -> (name, index) in a stacked tensor), in row order; parts: the nvfp4_desc
        part of each array (an "mxfp4_scales" array reads its scale rows, then the code rows of its stack). blocks:
        instead of ckpt, sources and parts, the GGUF tensors of the two projections read in place ({"gate_up": (tensor,
        "NVFP4" or "MXFP4", alternate), "down": ...}: expert_disk.block_descs, each expert's blocks read once for its
        codes and scales). cpu_layer (--expert-compute cpu): makes the CPU store (slots) that _disk_finish attaches to
        the staging bank. group: ExpertStack.to_gemm scale_group."""
        from . import expert_disk

        tier = disk_tier(self.device, self.par.rank)
        local = self.e1 - self.e0
        keep = set(resident)
        cached = [e for e in prefer if e not in keep]
        first = cached[: tier.slots(local - len(keep), self.top_k)]
        kept = [stack.to_gemm(resident, pool, scale_group=group, disk=first) for stack in (self.gate_up, self.down)]
        names = ["gate_up_codes", "gate_up_scales", "down_codes", "down_scales"]
        stacks = (self.gate_up, self.gate_up, self.down, self.down)
        descs, spans = [], {}
        for which in blocks or ():
            t, fmt, alternate = blocks[which]
            rows, width = t.data.shape[0] // t.dims[2], t.data.shape[1]
            path, offset = expert_disk.file_span(t.data)
            descs += expert_disk.block_descs(fmt, rows, width, alternate, tier.file(path),
                                             offset + self.e0 * rows * width)
        for a, stack in enumerate(stacks):
            if blocks is None:
                spans[a] = [MoE._expert_rows(ckpt, of, local, tier) for of in sources[a]]
                rows = spans[a][0][0] if parts[a] == "mxfp4_scales" else sum(r for r, _, _ in spans[a])
                descs.append(expert_disk.nvfp4_desc(parts[a], rows, stack.gemm.k, stack.scale_group,
                                                    spans[a][0][2][0][0]))
            desc = descs[a]
            bank = stack.gemm.wpk if a % 2 == 0 else stack.gemm.wsc
            if desc[1] != bank[0].numel():
                raise ValueError(f"the disk tier's layout of {self.prefix} {names[a]} has {desc[1]} bytes per expert, "
                                 f"the GPU bank {bank[0].numel()}")
        shapes = [tuple((s.gemm.wpk if a % 2 == 0 else s.gemm.wsc).shape[1:]) for a, s in enumerate(stacks)]
        initial = [(e, [kept[0][e][0], kept[0][e][1], kept[1][e][0], kept[1][e][1]]) for e in first]
        ptrs = dict(zip(names, (*self.gate_up.gemm_ptrs, *self.down.gemm_ptrs)))
        MoE._disk_add(self, names, self.gate_up.host_index, descs, shapes, initial, ptrs, cached, pool, spans)
        if cpu_layer is not None:
            hosted = sorted(self.gate_up.host_index, key=self.gate_up.host_index.get)
            self.cpu = cpu_layer(len(hosted))
            self.disk_cpu_regions = dict(zip(names, (0, 3, 1, 4)))
            MoE._set_cpu_mask(self, hosted, [e for e in prefer if e in set(hosted)])

    @staticmethod
    def _expert_rows(ckpt, of, local: int, tier) -> tuple[int, int, list[tuple[int, int]]]:
        """(rows, bytes per row, [(file index of the tier, file offset) per local expert]) of one source of the expert
        disk tier in a safetensors checkpoint: of(e) gives local expert e's tensor name (experts as separate tensors)
        or (name, index) of its rows in a stacked tensor [experts, rows, ...] (Inkling 2)."""
        at, rows, width = [], 0, 0
        for e in range(local):
            source = of(e)
            if isinstance(source, tuple):
                name, index = source
                path, offset, nbytes = ckpt.tensor_span(name)
                shape = ckpt.shape(name)
                nbytes //= shape[0]
                offset += index * nbytes
                rows = shape[1]
            else:
                path, offset, nbytes = ckpt.tensor_span(source)
                rows = ckpt.shape(source)[0]
            at.append((tier.file(path), offset))
            width = nbytes // rows
        return rows, width, at

    def _prompt_bank(self, ids: torch.Tensor) -> int | None:
        """The prefill stage bank of a prompt step with these picks (PrefillStage.acquire), or None without a stage;
        a layer of the expert disk tier without a stage first gets the offloaded experts that the step uses into the
        staging bank."""
        if self.disk_layer is None:
            return self.stage.acquire(self) if self.stage is not None else None
        ids = ids.reshape(-1).to(torch.int32).contiguous()
        if self.stage is not None:
            return self.stage.acquire(self, ids)
        self.disk_tier.stage(self.disk_layer, ids, None)
        return None

    def _disk_finish(self) -> None:
        """After the tier's finish(): the host banks are views of the staging bank, the pointer tables of the
        offloaded experts point into them, and the expert cache starts with the most used offloaded experts in its
        GPU slots (read into the staging bank first)."""
        names, ptrs, cached, pool = self.disk_pending
        tier, layer = self.disk_tier, self.disk_layer
        views = tier.host_views(layer)
        for name, view in zip(names, views):
            table = ptrs[name].cpu()
            for e, h in enumerate(layer.host_index):
                if h >= 0:
                    table[e] = view[h].data_ptr()
            ptrs[name].copy_(table)
        self.gate_up.host, self.down.host = (views[0], views[1]), (views[2], views[3])
        if getattr(self, "cpu", None) is not None:
            held = [e for _, e in sorted((h, e) for e, h in enumerate(layer.host_index) if h >= 0)]
            self.cpu.attach({r: views[names.index(name)] for name, r in self.disk_cpu_regions.items()}, held)
            local = self.e1 - self.e0
            for proj, stack in ((0, self.gate_up), (1, self.down)):
                alpha = getattr(stack.gemm, "alpha", None)
                if alpha is not None:
                    alpha = alpha.view(local, -1)[torch.tensor(held, device=alpha.device)][:, : stack.gemm.n]
                    self.cpu.set_alpha(proj, held, (alpha / nvfp4.GEMM_ALPHA_SHIFT).cpu().numpy())
            if EXPERT_COUNT and self.cache is None:
                self.cache = ExpertCache(self.gate_up, self.down, [], count=True)
            self.disk_pending = None
            return
        warm = cached[:pool]
        if warm:
            tier.fill(layer, [self.e0 + e for e in warm])
        if pool or EXPERT_COUNT:
            self.cache = ExpertCache(self.gate_up, self.down, cached, count=EXPERT_COUNT)
        torch.cuda.synchronize(self.device)
        self.disk_pending = None

    def _shared_side(self, x: torch.Tensor):
        """(the shared expert's output, join) for a decode step: on the GPU the shared expert runs on the device's side
        stream, beside the router and the routed experts on the current stream (in a CUDA graph two branches);
        join(shared) makes the current stream wait for it and returns it. On the CPU both run on the current stream, and
        so they do in a step that adds LoRA terms to the router or the shared expert's gate (_router_terms): those
        terms use the LoRA runtime's workspaces on the current stream, which the shared expert's own terms use too."""
        if not x.is_cuda or self._router_terms():
            return self.shared_down(ops.silu_mul(self.shared_gate_up(x))), lambda v: v
        cur = torch.cuda.current_stream(x.device)
        side = side_stream(x.device, 3)
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            shared = self.shared_down(ops.silu_mul(self.shared_gate_up(x)))

        def join(v):
            cur.wait_stream(side)
            if not torch.cuda.is_current_stream_capturing():
                v.record_stream(cur)
            return v

        return shared, join

    def _gguf_call(self, x: torch.Tensor, norm: tuple | None = None):
        """The MoE output with GGUF experts: up to SMALL_TOKENS tokens on the grouped GGUF kernels (the exact kernel,
        with int8_configs its int8 configs: kernels.gguf_int8_config, for gate and up of one type
        kernels.gguf_int8_swiglu_config; gguf_int8: llama.cpp's int8 kernels): gate and up on the fused kernel
        (kernels.gguf_gemv_swiglu) or into the two halves of one row, SwiGLU, down with the pair weights, moe_finish;
        prefill on the exact tiled kernel (gguf_moe_gemm) with slots of 64 pairs in plan order (moe_plan_large, as
        _large; the gate and up rows and the down rows share one buffer: prompt_rows), or (other types) one expert
        at a time, dequantized to FP16, on cuBLAS."""
        from ..ops import kernels

        t, k, n = x.shape[0], self.top_k, self.cfg.num_experts
        (gw, gkind, hidden), (uw, ukind, _), (dw, dkind, width) = (self.gguf[m] for m in ("gate", "up", "down"))
        if t <= SMALL_TOKENS and self.cpu is not None:
            return self._gguf_cpu_step(x, norm)
        if t <= SMALL_TOKENS:
            shared, join = self._shared_side(x)
            logits, gate = self._logits(x)
            self._ahead(x)
            self._prefetched()
            ids, weights, plan = self._route_plan(logits, 8)
            self._prefetch(x)
            y = torch.empty(t * k, dw.shape[1], dtype=torch.float32, device=x.device)
            lora = expert_lora(self)
            if self.gguf_int8:
                gp = self.gguf_ptrs
                addend = lora.expert_addend(self, x, ids) if lora is not None else None
                a = torch.empty(t * k, gw.shape[1], dtype=torch.float16, device=x.device) if lora is not None else None
                aq = kernels.gguf_gate_up(kernels.gguf_q8_1(x), gw, uw, gkind, hidden, plan, t * k, k,
                                          gate_ptrs=gp.get("gate"), up_ptrs=gp.get("up"), addend=addend, act=a)
                kernels.gguf_mmvq_rows(aq, dw, dkind, width, y, plan, pair_weight=weights.reshape(-1),
                                       ptrs=gp.get("down"))
                if lora is not None:
                    lora.moe_terms(self, "down", a, y, ids, pair_weight=weights.reshape(-1))
                return kernels.moe_finish(y, ids, k, self.e0, self.e1, join(shared), gate, norm=norm)
            pairs = kernels.local_pairs(t, k, self.e1 - self.e0, n)
            p8 = kernels.local_pairs(kernels.int8_tokens(t), k, self.e1 - self.e0, n)
            c = ({m: kernels.gguf_int8_config(kind, w.shape[-2], kk, p8) for m, (w, kind, kk) in self.gguf.items()}
                 if self.int8_configs else {})
            if c and gkind == ukind:
                c["gate"] = c["up"] = kernels.gguf_int8_swiglu_config(gkind, gw.shape[-2], hidden, p8)
            if self.gguf_exact and gkind == ukind and not c.get("gate"):
                gp = self.gguf_ptrs
                a = torch.empty(t * k, gw.shape[1], dtype=torch.float16, device=x.device)
                kernels.gguf_gemv_swiglu(x, gw, uw, gkind, hidden, a, plan, row_div=k, gate_ptrs=gp.get("gate"),
                                         up_ptrs=gp.get("up"),
                                         variant=kernels.gguf_swiglu_variant(gkind, gw.shape[-2], hidden, pairs),
                                         addend=lora.expert_addend(self, x, ids) if lora is not None else None)
                kernels.gguf_gemv(a, dw, dkind, width, y, plan, pair_weight=weights.reshape(-1), ptrs=gp.get("down"),
                                  int8=c.get("down", 0))
                if lora is not None:
                    lora.moe_terms(self, "down", a, y, ids, pair_weight=weights.reshape(-1))
                return kernels.moe_finish(y, ids, k, self.e0, self.e1, join(shared), gate, norm=norm)
            h = torch.empty(t * k, 2 * gw.shape[1], dtype=torch.float16, device=x.device)
            if self.gguf_exact:
                gp = self.gguf_ptrs
                kernels.gguf_gemv(x, gw, gkind, hidden, h[:, : gw.shape[1]], plan, row_div=k, ptrs=gp.get("gate"),
                                  int8=c.get("gate", 0))
                kernels.gguf_gemv(x, uw, ukind, hidden, h[:, gw.shape[1] :], plan, row_div=k, ptrs=gp.get("up"),
                                  int8=c.get("up", 0))
                if lora is not None:
                    lora.moe_terms(self, "gate_up", x, h, ids)
                a = ops.silu_mul(h)
                kernels.gguf_gemv(a, dw, dkind, width, y, plan, pair_weight=weights.reshape(-1),
                                  ptrs=gp.get("down"), int8=c.get("down", 0))
            else:
                kernels.gguf_moe(x, k, gw, gkind, hidden, plan, h[:, : gw.shape[1]])
                kernels.gguf_moe(x, k, uw, ukind, hidden, plan, h[:, gw.shape[1] :])
                if lora is not None:
                    lora.moe_terms(self, "gate_up", x, h, ids)
                a = ops.silu_mul(h)
                kernels.gguf_moe(a, 1, dw, dkind, width, plan, y, pair_weight=weights.reshape(-1))
            if lora is not None:
                lora.moe_terms(self, "down", a, y, ids, pair_weight=weights.reshape(-1))
            return kernels.moe_finish(y, ids, k, self.e0, self.e1, join(shared), gate, norm=norm)
        if self.gguf_exact:
            logits, gate = self._logits(x)
            ids, weights = self._route_logits(logits)
            shared = self.shared_down(ops.silu_mul(self.shared_gate_up(x)))
            ids = ids.reshape(-1)
            plan, rows, local = kernels.moe_plan_large(ids, self.e0, self.e1, 64)
            if self.cache is not None:
                self.cache.count_prefill(ids, self.e0)
            m = max(1, int(local))
            bank = self.stage.acquire(self, ids) if self.stage is not None else None
            if bank is None and self.disk_layer is not None:
                self.disk_tier.stage(self.disk_layer, ids, None)
            gp = self.gguf_ptrs
            ptrs = ((self.stage_ptrs[bank][0][0], self.stage_ptrs[bank][0][1], self.stage_ptrs[bank][1][0])
                    if bank is not None else (gp.get("gate"), gp.get("up"), gp.get("down")))
            h, _, y = prompt_rows(m, 2 * gw.shape[1], dw.shape[1], torch.float16, x.device)
            kernels.gguf_moe_gemm(x, gw, gkind, hidden, h[:, : gw.shape[1]], plan, row_div=k, compact=2, ptrs=ptrs[0])
            kernels.gguf_moe_gemm(x, uw, ukind, hidden, h[:, gw.shape[1] :], plan, row_div=k, compact=2, ptrs=ptrs[1])
            lora = expert_lora(self)
            if lora is not None:
                lora.moe_terms(self, "gate_up", x, h, ids, prow=rows)
            a = ops.silu_mul(h)
            kernels.gguf_moe_gemm(a, dw, dkind, width, y, plan, pair_weight=weights.reshape(-1), compact=3,
                                  ptrs=ptrs[2])
            if lora is not None:
                lora.moe_terms(self, "down", a, y, ids, prow=rows, pair_weight=weights.reshape(-1))
            if bank is not None:
                self.stage.release(self, bank)
            return kernels.moe_finish(y, ids, k, self.e0, self.e1, shared, gate, rows=rows, norm=norm)
        out = self._shared(x)
        ids, weights = self.route(x)
        ids, weights = ids.reshape(-1).long(), weights.reshape(-1)
        if self.cache is not None:
            self.cache.count_prefill(ids, self.e0)
        experts = self.e1 - self.e0
        local = ids - self.e0
        mine = torch.nonzero((local >= 0) & (local < experts)).reshape(-1)
        order = mine[torch.argsort(local[mine], stable=True)]
        counts = torch.bincount(local[order], minlength=experts).tolist()
        ids32 = ids.to(torch.int32).contiguous()
        bank = self.stage.acquire(self, ids32) if self.stage is not None else None
        if bank is None and self.disk_layer is not None:
            self.disk_tier.stage(self.disk_layer, ids32, None)
        arrays = self.stage.banks[bank] if bank is not None else None
        lora = expert_lora(self) if x.is_cuda else None
        if lora is not None:
            dense = {m: (kind, kk) for m, (_, kind, kk) in self.gguf.items()}

            def weight(m, e):
                return kernels.gguf_dequant(self._gguf_blocks(m, e, arrays), *dense[m])

            y, order, counts = loop_terms(
                self, lora, x, ids, weights, lambda e, rows: torch.cat((rows @ weight("gate", e).T,
                                                                       rows @ weight("up", e).T), dim=1),
                ops.silu_mul, lambda e, a: a @ weight("down", e).T)
            start = 0
            for c in counts:
                if c:
                    out.index_add_(0, order[start : start + c] // k, y[start : start + c])
                    start += c
            counts = []
        start = 0
        for e, c in enumerate(counts):
            if not c:
                continue
            pairs = order[start : start + c]
            start += c
            rows = pairs // k
            xe = x[rows]
            g = xe @ kernels.gguf_dequant(self._gguf_blocks("gate", e, arrays), gkind, hidden).T
            u = xe @ kernels.gguf_dequant(self._gguf_blocks("up", e, arrays), ukind, hidden).T
            ye = ops.silu_mul(torch.cat((g, u), dim=1)) @ kernels.gguf_dequant(self._gguf_blocks("down", e, arrays),
                                                                                dkind, width).T
            out.index_add_(0, rows, ye.float() * weights[pairs, None])
        if bank is not None:
            self.stage.release(self, bank)
        return out.to(x.dtype)

    def _gguf_blocks(self, name: str, e: int, arrays: list | None = None) -> torch.Tensor:
        """Local expert e's GGUF blocks [rows, bytes per row] of projection name: of the GPU stack, or with expert
        offload (_offload_gguf) of its bank row, or for an expert in host memory of the layer's PrefillStage bank
        (arrays: the bank's four arrays, gate, up, down and a placeholder, experts in host order) when given, else
        of its host copy."""
        w = self.gguf[name][0]
        if name not in self.gguf_ptrs:
            return w[e]
        stack = self.gate_up if name in ("gate", "up") else self.down
        if e in stack.bank_index:
            return w[stack.bank_index[e]]
        if arrays is not None:
            i = stack.host_index[e]
            per = math.prod(w.shape[1:])
            a = {"gate": 0, "up": 1, "down": 2}[name]
            return arrays[a][i * per : (i + 1) * per].view(w.shape[1:])
        host, i = host_copy(stack, e)
        return host[0 if name in ("gate", "down") else 1][i].to(w.device)

    def _preference(self, p: str) -> list[int]:
        """This rank's local experts, the ones to keep in GPU memory first: by EXPERT_PROFILE for layer p (most used
        first, then the others by index), else by index."""
        n = self.e1 - self.e0
        ranked = [e - self.e0 for e in (EXPERT_PROFILE or {}).get(p, []) if self.e0 <= e < self.e1]
        seen = set(ranked)
        return ranked + [e for e in range(n) if e not in seen]

    def use_fp16_gates(self) -> bool:
        """Keep the router and the shared expert's gate (FP32 [E, H] and [1, H]) as FP16 times 2^e when that is
        exact (BF16 weights whose range fits), for the one-product route of _small. Returns whether it is."""
        from ..ops.kernels import DenseWeight

        both = torch.cat((self.router.float(), self.shared_gate.float()))
        top = both.abs().max().item()
        e = math.floor(math.log2(32768.0 / top)) if top > 0 else 0
        scaled = both * 2.0**e
        if not torch.equal(scaled.half().float(), scaled):
            return False
        self.gates = DenseWeight(scaled.half())
        self.gate_scale = 2.0**-e
        self.gate_rows = torch.full((SMALL_TOKENS,), self.gate_scale, device=both.device)
        n = self.router.shape[0]
        self.router, self.shared_gate = scaled[:n].half(), scaled[n:].half()
        torch.cuda.empty_cache()
        return True

    def set_router(self, weight: torch.Tensor) -> None:
        """Replace the router weight (FP32 [E, H], a loop adapter's), then keep it as FP16 times 2^e again when that
        is exact (use_fp16_gates), else FP32 with an FP32 shared expert's gate."""
        if tuple(weight.shape) != tuple(self.router.shape):
            raise ValueError(f"router weight {tuple(weight.shape)} for a router of {tuple(self.router.shape)}")
        self.shared_gate = self.shared_gate.float() * self.gate_scale
        self.router = weight.float().to(self.router.device)
        self.gates, self.gate_scale = None, 1.0
        if self.device.type == "cuda" and self.dtype == torch.float16:
            self.use_fp16_gates()
            torch.cuda.empty_cache()

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(expert ids [tokens, k] int64, or int32 from the kernel, weights [tokens, k] FP32) of each token. The router
        weights are FP32, or FP16 times 2^e (gate_scale = 2^-e) when that holds the BF16 weights exactly (with
        self.gates); the logits are FP32 either way."""
        if self.router.dtype == torch.float16 and x.dtype == torch.float16 and x.is_cuda:
            logits = torch.mm(x, self.router.T, out_dtype=torch.float32)
        else:
            logits = x.float() @ self.router.float().T
        if self.gate_scale != 1.0:
            logits = logits * self.gate_scale
        self._router_term(x, logits)
        if logits.is_cuda:
            from ..ops import kernels

            return kernels.moe_route(logits, self.top_k, self.cfg.norm_topk_prob)
        probs = torch.softmax(logits, dim=-1)
        weights, ids = torch.topk(probs, self.top_k, dim=-1)
        if not self.cfg.norm_topk_prob:
            return ids, weights
        return ids, weights / weights.sum(dim=-1, keepdim=True)

    def _shared(self, x: torch.Tensor) -> torch.Tensor:
        shared = self.shared_down(ops.silu_mul(self.shared_gate_up(x)))
        if self.shared_gate.dtype == torch.float16 and x.dtype == torch.float16 and x.is_cuda:
            g = torch.mm(x, self.shared_gate.T, out_dtype=torch.float32)
        else:
            g = x.float() @ self.shared_gate.float().T
        return shared.float() * torch.sigmoid(self.lora_shared_gate.add_terms(x, g * self.gate_scale))

    fuses_norm = True
    """With norm, __call__ also applies the next RMS norm (one GPU: the MoE output is complete)."""

    def __call__(self, x: torch.Tensor, norm: tuple | None = None):
        """This rank's partial sum of the MoE output (the all-reduce after the MLP completes it). norm (weight, eps,
        residual), on one GPU: (the RMS norm of the output plus residual, that sum) as ops.rms_norm, on the GPU in
        the launch of moe_finish."""
        t = x.shape[0]
        if not t:
            out = x.new_zeros(0, x.shape[1])
        elif self.gguf is not None and x.is_cuda:
            out = self._gguf_call(x, norm)
        elif x.is_cuda and x.dtype == torch.float16 and (t <= SMALL_TOKENS or self.gate_up.gemm is not None or (
                self.gate_up.fp8 is not None and FP8_PREFILL == "grouped")):
            out = self._small(x, norm) if t <= SMALL_TOKENS else self._large(x, norm)
        else:
            shared = self._shared(x)
            ids, weights = self.route(x)
            out = self._loop(x, ids, weights, shared).to(x.dtype)
        if norm is not None and not isinstance(out, tuple):
            out = ops.rms_norm(out, norm[0], norm[1], norm[2])
        elif norm is not None:
            ops.norm_copies(norm[0], out[0], out[1], norm[1])
        return out

    def _logits(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(router logits FP32 [t, >= E] (strided), the shared expert's gate logit FP32 [t] (strided)) on the GPU:
        one dense GEMM of the FP16 gates up to SMALL_TOKENS tokens, else cuBLAS with FP32 sums; FP32 weights when
        FP16 would not hold them exactly (kernels.router_rows: 1 to 8 rows, 64 in the row-invariant mode)."""
        if self.gates is not None and x.shape[0] <= SMALL_TOKENS:
            from ..ops import kernels

            lg = kernels.dense_gemm(x, self.gates, row_scale=self.gate_rows[: x.shape[0]])
            self._router_term(x, lg)
            n = self.cfg.num_experts
            self.lora_shared_gate.add_terms(x, lg[:, n : n + 1])
            return lg, lg[:, n]
        from ..ops import kernels

        t, xp = x.shape[0], kernels.pad_rows(x)
        if self.router.dtype == torch.float16:
            logits = torch.mm(xp, self.router.T, out_dtype=torch.float32)[:t] * self.gate_scale
            gate = torch.mm(xp, self.shared_gate.T, out_dtype=torch.float32)[:t] * self.gate_scale
        else:
            logits, gate = kernels.router_rows(x, self.router), kernels.router_rows(x, self.shared_gate)
            if logits is None or gate is None:
                logits = (xp.float() @ self.router.T)[:t]
                gate = (xp.float() @ self.shared_gate.T)[:t]
        self._router_term(x, logits)
        return logits, self.lora_shared_gate.add_terms(x, gate)[:, 0]

    def _router_term(self, x: torch.Tensor, logits: torch.Tensor) -> None:
        """Adds the active loop adapter's low-rank term of this router (model.layers.ACTIVE_LORA) and the LoRA terms
        of the step's adapters on the router (lora_router, LORA_HOOK) to its logits FP32 [t, >= E], before the top k."""
        term = ACTIVE_LORA.get(id(self)) if ACTIVE_LORA else None
        if term is not None:
            term.apply(x, logits)
        self.lora_router.add_terms(x, logits)

    def _router_terms(self) -> bool:
        """Whether the step that runs now adds LoRA terms to the router or to the shared expert's gate."""
        return LORA_HOOK.runtime is not None and (self.lora_router.takes_terms() or
                                                  self.lora_shared_gate.takes_terms())

    def _small(self, x: torch.Tensor, norm: tuple | None = None):
        """Up to SMALL_TOKENS tokens on the GPU, without host synchronization (with experts on the CPU:
        _nvfp4_cpu_step): the logits (_logits: with FP16 gates
        one product gives the router logits and the shared expert's gate logit; the BF16 weights times a power of
        two are exact in FP16, the tensor-core products are exact and the sums FP32, and the output scale 2^-e is
        exact), the route, the plan and the two grouped expert products, then moe_finish adds the gated shared
        expert."""
        from ..ops import kernels

        if self.cpu is not None:
            return self._nvfp4_cpu_step(x, norm)
        t, k, n = x.shape[0], self.top_k, self.cfg.num_experts
        logits, gate = self._logits(x)
        per = self._per(False)
        self._prefetched()
        ids, weights, plan = self._route_plan(logits, per)
        self._prefetch(x)
        shared = self.shared_down(ops.silu_mul(self.shared_gate_up(x)))
        pairs = t * k
        h = torch.empty(pairs, self.gate_up.n, dtype=torch.float16, device=x.device)
        self._experts(x, k, self.gate_up, plan, per, h)
        lora = LORA_HOOK.runtime
        if lora is not None:
            lora.moe_terms(self, "gate_up", x, h, ids)
        a = ops.silu_mul(h)
        y = torch.empty(pairs, x.shape[1], dtype=torch.float32, device=x.device)
        self._experts(a, 1, self.down, plan, per, y, pair_weight=weights.reshape(-1))
        if lora is not None:
            lora.moe_terms(self, "down", a, y, ids, pair_weight=weights.reshape(-1))
        return kernels.moe_finish(y, ids, k, self.e0, self.e1, shared, gate, norm=norm)

    def _large(self, x: torch.Tensor, norm: tuple | None = None):
        """More than SMALL_TOKENS tokens on the GPU (prefill) with repacked NVFP4 experts or FP8 experts
        (FP8_PREFILL grouped): the same grouped expert products as _small with slots of 64 (NVFP4) or 16 (FP8)
        pairs, on rows in plan order (only this rank's pairs; one host synchronization for their number); the gate
        and up rows and the down rows share one buffer (prompt_rows). FP16 experts (BF16 checkpoints) take _loop:
        cuBLAS per expert."""
        from ..ops import kernels

        k = self.top_k
        logits, gate = self._logits(x)
        ids, weights = self._route_logits(logits)
        shared = self.shared_down(ops.silu_mul(self.shared_gate_up(x)))
        ids = ids.reshape(-1)
        per = self._per(True)
        plan, rows, local = kernels.moe_plan_large(ids, self.e0, self.e1, per)
        if self.cache is not None:
            self.cache.count_prefill(ids, self.e0)
        m = max(1, int(local))
        bank = MoE._prompt_bank(self, ids)
        ptrs = self.stage_ptrs[bank] if bank is not None else (None, None)
        h, _, y = prompt_rows(m, self.gate_up.n, x.shape[1], torch.float16, x.device)
        self._experts(x, k, self.gate_up, plan, per, h, compact=2, ptrs=ptrs[0])
        lora = LORA_HOOK.runtime
        if lora is not None:
            lora.moe_terms(self, "gate_up", x, h, ids, prow=rows)
        a = ops.silu_mul(h)
        self._experts(a, 1, self.down, plan, per, y, pair_weight=weights.reshape(-1), compact=3, ptrs=ptrs[1])
        if lora is not None:
            lora.moe_terms(self, "down", a, y, ids, prow=rows, pair_weight=weights.reshape(-1))
        if bank is not None:
            self.stage.release(self, bank)
        return kernels.moe_finish(y, ids, k, self.e0, self.e1, shared, gate, rows=rows, norm=norm)

    def _route_plan(self, logits: torch.Tensor, per: int) -> tuple:
        """(ids [tokens * top_k], weights [tokens, top_k], the plan with slots of per pairs) of router logits: in one
        launch up to FUSED_ROUTE_TOKENS tokens, else moe_route then moe_plan (the same result)."""
        from ..ops import kernels

        k, n = self.top_k, self.cfg.num_experts
        if logits.shape[0] <= FUSED_ROUTE_TOKENS and self.disk_layer is None:
            return kernels.moe_route_plan(logits, k, self.cfg.norm_topk_prob, n, self.e0, self.e1, per,
                                          cache=self.cache)
        ids, weights = self._route_logits(logits)
        ids = ids.reshape(-1)
        self._stage_disk(ids)
        return ids, weights, kernels.moe_plan(ids, self.e0, self.e1, per, cache=self.cache)

    def _stage_disk(self, ids: torch.Tensor) -> None:
        """Before the plan of a decode step (ids: int32 global expert ids on the GPU): a layer of the expert disk tier
        gets the offloaded experts that the step uses and that are in no GPU slot into its host banks (the staging
        bank; expert_disk.ExpertDisk.stage), with the next disk layer's predicted experts (_ahead) when they are
        there. The plan of such a layer runs apart from the router (the same result as the one launch of both), after
        the stage."""
        if self.disk_layer is None:
            return
        ahead, self._disk_ahead = self._disk_ahead, None
        self.disk_tier.stage(self.disk_layer, ids, self.cache.slot_of if self.cache is not None else None, ahead)

    def _ahead(self, x: torch.Tensor) -> None:
        """With expert_disk.AHEAD, before a decode step's router: the next disk layer's predicted experts for this
        layer's input x (its router on x), for _stage_disk. Only the reads change, not the products."""
        from . import expert_disk

        nxt = self.disk_next
        if nxt is None or not expert_disk.AHEAD:
            return
        runtime, LORA_HOOK.runtime = LORA_HOOK.runtime, None
        try:
            score = nxt._predict_score(nxt._logits(x)[0][:, : nxt.cfg.num_experts])
        finally:
            LORA_HOOK.runtime = runtime
        ids = torch.topk(score, nxt.top_k, dim=1).indices.to(torch.int32).reshape(-1)
        self._disk_ahead = (nxt.disk_layer, ids, nxt.cache.slot_of if nxt.cache is not None else None)

    def _predict_score(self, logits: torch.Tensor) -> torch.Tensor:
        """The values whose top k are this layer's picks, from its router logits (softmax routing: the logits)."""
        return logits

    def _per(self, large: bool) -> int:
        """Pairs per slot of a plan: for the tensor-core kernel (experts after to_gemm) 8 (small batches, one 8-row
        tile) or 64 (prefill); for FP8 experts (seventy_moe_fp8) 8 or 16; for moe_gemm
        MOE_ROWS_PER_SLOT or LARGE_ROWS."""
        from ..ops import kernels

        if self.gate_up.gemm is not None:
            return 64 if large else 8
        if self.gate_up.fp8 is not None:
            return 16 if large else 8
        return LARGE_ROWS if large else kernels.MOE_ROWS_PER_SLOT

    @staticmethod
    def _experts(x: torch.Tensor, row_div: int, stack: ExpertStack, plan: tuple, per: int, out: torch.Tensor,
                 pair_weight: torch.Tensor | None = None, compact: int = 0, ptrs=None) -> torch.Tensor:
        """The grouped product of one projection of the plan's pairs into out: seventy_moe_mma for repacked NVFP4
        experts (ptrs: pointer tables to use instead of the stack's), else seventy_moe_gemm."""
        from ..ops import kernels

        if stack.gemm is not None:
            return kernels.moe_mma(x, row_div, stack, plan, out, per, warps=4, pair_weight=pair_weight,
                                   compact=compact, ptrs=ptrs)
        if stack.fp8 is not None:
            return kernels.moe_fp8(x, row_div, stack.fp8, plan, out, per, pair_weight=pair_weight, compact=compact,
                                   ptrs=ptrs)
        if stack.bank is not None:
            table = ptrs[0] if ptrs is not None else stack.gemm_ptrs[0]
            return kernels.moe_gemm(x, row_div, stack.bank, None, None, plan, out.shape[0], pair_weight=pair_weight,
                                    out=out, rows=per, compact=compact, ptrs=table)
        w = stack.packed if stack.packed is not None else stack.weight
        return kernels.moe_gemm(x, row_div, w, stack.scales, stack.alpha, plan, out.shape[0], pair_weight=pair_weight,
                                out=out, rows=per, compact=compact)

    def _loop(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """One dense product per picked local expert (prefill and the CPU): FP16 weights on cuBLAS (FP8 experts
        dequantized one expert at a time to their FP16 values). Offloaded 16-bit and FP8 stacks read the experts in
        host memory from the layer's PrefillStage bank. With adapter terms on the experts: loop_terms."""
        lora = expert_lora(self) if x.is_cuda else None
        if lora is not None:
            return self._loop_terms(lora, x, ids, weights, out)
        t = x.shape[0]
        flat = ids.reshape(-1).long()
        token = torch.arange(t, device=x.device).repeat_interleave(self.top_k)
        mine = (flat >= self.e0) & (flat < self.e1)
        local = flat[mine] - self.e0
        token, weight = token[mine], weights.reshape(-1)[mine]
        order = torch.argsort(local, stable=True)
        local, token, weight = local[order], token[order], weight[order]
        counts = torch.bincount(local, minlength=self.e1 - self.e0).tolist()
        if self.cache is not None:
            self.cache.count_prefill(flat, self.e0)
        bank = self.stage.acquire(self) if self.stage is not None else None
        arrays = self.stage.banks[bank] if bank is not None else None
        start = 0
        for e, n in enumerate(counts):
            if not n:
                continue
            rows = token[start : start + n]
            h = F.linear(x[rows], self._expert_weight(0, e, x.dtype, arrays))
            y = F.linear(ops.silu_mul(h), self._expert_weight(1, e, x.dtype, arrays))
            out.index_add_(0, rows, y.float() * weight[start : start + n, None])
            start += n
        if bank is not None:
            self.stage.release(self, bank)
        return out

    def _loop_terms(self, lora, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
                    out: torch.Tensor) -> torch.Tensor:
        """_loop with the step's adapter terms on the routed experts (loop_terms): the same products, then each
        expert's rows into out in expert order, as _loop adds them."""
        if self.cache is not None:
            self.cache.count_prefill(ids.reshape(-1).long(), self.e0)
        bank = self.stage.acquire(self) if self.stage is not None else None
        arrays = self.stage.banks[bank] if bank is not None else None
        y, order, counts = loop_terms(
            self, lora, x, ids, weights, lambda e, rows: F.linear(rows, self._expert_weight(0, e, x.dtype, arrays)),
            ops.silu_mul, lambda e, a: F.linear(a, self._expert_weight(1, e, x.dtype, arrays)))
        start = 0
        for c in counts:
            if c:
                out.index_add_(0, order[start : start + c] // self.top_k, y[start : start + c])
                start += c
        if bank is not None:
            self.stage.release(self, bank)
        return out

    def _expert_weight(self, j: int, e: int, dtype, arrays: list | None = None) -> torch.Tensor:
        """Local expert e's weight [n, k] in dtype of projection j (0: gate_up, 1: down). arrays: the four arrays of
        the layer's PrefillStage bank (the offloaded experts of gate_up and down, two arrays each, in host order) in a
        prompt step: offloaded 16-bit and FP8 experts are read there."""
        stack = (self.gate_up, self.down)[j]
        if stack.bank is not None:
            return stack.bank_weight(e, arrays[2 * j] if arrays is not None else None).to(dtype)
        if stack.fp8 is not None:
            return stack.fp8_weight(e, (arrays[2 * j], arrays[2 * j + 1]) if arrays is not None else None).to(dtype)
        return stack.dense(e, dtype)

    def lora_dense(self, proj: str, e: int) -> torch.Tensor:
        """Local expert e's weight FP32 [n, k] of the product proj ("gate_up": its gate rows, then its up rows;
        "down"), as the layer computes with it (dequantized), for the whole copies of LoRA adapters
        (seventy.lora_runtime.LoraRuntime: a copy less this weight)."""
        if self.gguf is not None:
            from ..ops import kernels

            names = [m for m in (("gate", "up") if proj == "gate_up" else ("down",)) if m in self.gguf]
            return torch.cat([kernels.gguf_dequant(self._gguf_blocks(m, e), *self.gguf[m][1:]).float()
                              for m in names])
        return self._expert_weight(0 if proj == "gate_up" else 1, e, torch.float32)

    def lora_experts(self) -> dict | None:
        """The routed experts of the layer as LoRA sites (seventy.lora_runtime.expert_sites), the same for every
        expert format: the experts' module name, the parts of the gate/up product before the activation (gate on the
        first half of its columns, up on the second) and the part of the down product, each (part, inputs, first
        output column, outputs). None when this rank holds no expert of the layer."""
        if self.e1 <= self.e0:
            return None
        hidden, inter = self.cfg.hidden_size, self.cfg.moe_intermediate_size
        return {"module": f"{self.prefix}.experts",
                "gate_up": [("gate", hidden, 0, inter), ("up", hidden, inter, inter)],
                "down": [("down", inter, 0, hidden)]}


ROUTE_EPS = 1e-20
"""Added to the sum of the picked scores before it divides them (transformers' Inkling2LoopTopKRouter)."""


def sigmoid_route(logits: torch.Tensor, bias: torch.Tensor, k: int, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """(ids int64 [tokens, k], weights FP32 [tokens, k]) of router logits: the top k of sigmoid(logits) + bias, weighted
    by their sigmoid scores divided by their sum (plus 1e-20), times scale (transformers' Inkling2LoopTopKRouter)."""
    scores = torch.sigmoid(logits.float())
    ids = torch.topk(scores + bias, k, dim=-1, sorted=False).indices
    weights = scores.gather(1, ids)
    return ids, weights / (weights.sum(dim=-1, keepdim=True) + ROUTE_EPS) * scale


def situ_glu(gate_up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    """SiTU-GLU of [gate | up] rows in FP32, in the dtype of gate_up: gate_cap tanh(g / gate_cap) sigmoid(g) *
    up_cap tanh(u / up_cap)."""
    g, u = gate_up.float().chunk(2, dim=-1)
    out = torch.tanh(g / gate_cap) * gate_cap * torch.sigmoid(g) * torch.tanh(u / up_cap) * up_cap
    return out.to(gate_up.dtype)


class Inkling2MoE:
    """The mixture of experts of the Inkling 2 models (seventy/model/inkling2.py; transformers'
    Inkling2LoopSparseMoeBlock, Apache-2.0): no shared expert; the router scores are sigmoid(x R^T) (FP32), the top k
    of scores + bias are picked, and their scores, divided by their sum (plus 1e-20) and times route_scale, weight
    them. Each expert computes gate_cap tanh(g / gate_cap) sigmoid(g) * up_cap tanh(u / up_cap) of its gate g and up
    u rows, then its down projection; the weighted sum is FP32.

    Checkpoint experts (experts.w13_weight [E, 2 x width, hidden] with the gate and up rows alternating, w2_weight
    [E, hidden, width]): NVFP4 (packed uint8, _scale FP8 E4M3 per 16 values, _amax [E] and _outer_scale_denominator
    [1]: each expert's factor is amax / denominator) or MXFP8 (E4M3 with uint8 exponents per 32 values; FP16 on the
    GPU, exact). On the GPU, the NVFP4 experts are repacked for seventy_moe_mma, with the gate and up rows
    alternating (interleaved), so that decode and verify steps apply the activation in the epilogue of the gate and up
    product (seventy_moe_mma_situ).

    Expert offload (EXPERT_OFFLOAD, --expert-offload): in a layer whose projections are NVFP4 stacks, GGUF blocks or
    FP16 stacks (offloadable), the share of the rank's experts goes to pinned host memory as for MoE: the
    most used stay in the GPU bank (EXPERT_PROFILE, else the built-in profile of the model, else by index), GPU slots
    take turns for the others in decode and verify steps (ExpertCache), and prefill steps read them from the banks of
    the model's PrefillStage. A layer gets EXPERT_POOL slots for each of its runs per token (visits: 3 in the loop
    core of Inkling 2 Mini): the slots then hold the picks of all passes of a token, and the next token finds most of
    them there. The extra slots add GPU memory (memory.loop_pool_bytes), at most half of what the layer's offload
    frees; the resident experts stay those of one run. The FP16 stacks (the MXFP8 layers of the checkpoint, GGUF float
    experts) move as 16-bit stacks (ExpertStack.to_bank); prefill steps read them on cuBLAS (_loop)."""

    stage = None
    stage_index = -1
    stage_ptrs = None
    cpu = None
    """The CPU store of the experts in host memory (cpu_experts.CpuExpertLayer) with --expert-compute cpu, else None."""
    disk_tier = None
    disk_layer = None
    disk_pending = None
    disk_next = None
    _disk_ahead = None
    _gguf_raw = None
    disk_src = None
    """(checkpoint, experts prefix) of safetensors experts with the expert disk tier: where _disk_safetensors finds
    each expert's rows in the stacked tensors (until the layer registers with the tier)."""
    cpu_pool = None
    """The GPU expert pool (expert_pool.ExpertPool) of the CPU store with --expert-compute cpu, else None."""
    gpu_resident = False
    """Whether some experts stay resident on the GPU beside the GPU expert pool (cpu_pool)."""

    def __init__(self, cfg, ckpt: Checkpoint, p: str, dtype, device, keep_dense: bool, par: Parallel | None = None,
                 visits: int = 1):
        self.cfg, self.dtype, self.device = cfg, dtype, torch.device(device)
        self.prefix = p
        self.par = par if par is not None else Parallel()
        self.visits = visits
        self.tp = par.size if par is not None else 1
        self.top_k = cfg.experts_per_token
        self.experts = cfg.num_experts
        self.e0, self.e1 = par.span(self.experts) if par is not None else (0, self.experts)
        local = self.e1 - self.e0
        self.router = to_device(ckpt.tensor(f"{p}.gate.weight").float(), device)
        self.lora_router = LoraSite.term(f"{p}.gate", (0, self.router.shape[0]), self.router.shape[0], "router")
        self.bias = to_device(ckpt.tensor(f"{p}.gate.bias").float(), device)
        self.scale = cfg.route_scale
        self.caps = (cfg.gate_softcap, cfg.up_softcap)
        self.width = cfg.moe_intermediate_size
        ep = f"{p}.experts"
        two = 2 * self.width
        order = torch.cat((torch.arange(0, two, 2), torch.arange(1, two, 2)))
        stacks = []
        self.gguf = {}
        self.gguf_ptrs = {}
        self.exact_kernel: dict[str, bool] = {}
        self.gguf_int8: dict[str, bool] = {}
        self.int8_configs = GGUF_INT8
        self.gguf_scale: dict[str, torch.Tensor] = {}
        self.interleaved = False
        fast = self.device.type == "cuda" and dtype == torch.float16 and not keep_dense
        if hasattr(ckpt, "experts"):
            stacks = self._load_gguf(ckpt.experts(ep), dtype, device, keep_dense)
        for name, rows in (() if stacks else ((f"{ep}.w13_weight", order), (f"{ep}.w2_weight", None))):
            values = ckpt.rows(name, self.e0, self.e1)
            scale = ckpt.rows(f"{name}_scale", self.e0, self.e1).view(torch.uint8)
            if rows is not None and fast and f"{name}_amax" in ckpt:
                self.interleaved = True
            elif rows is not None:
                values, scale = values.index_select(1, rows), scale.index_select(1, rows)
            if f"{name}_amax" in ckpt:
                amax = ckpt.tensor(f"{name}_amax").float()[self.e0 : self.e1]
                factor = amax / ckpt.tensor(f"{name}_outer_scale_denominator").float()
                alpha = factor[:, None].expand(-1, values.shape[1]).contiguous()
                stacks.append(ExpertStack(packed=to_device(values.contiguous(), device),
                                          scales=to_device(scale.contiguous(), device), alpha=to_device(alpha, device)))
            else:
                mx = ExpertStack(mx=(values.view(torch.uint8).contiguous(), scale.contiguous()))
                if self.device.type == "cuda" and dtype == torch.float16 and not keep_dense:
                    dense = torch.stack([mx.dense(e, torch.float32) for e in range(values.shape[0])])
                    if dense.abs().max().item() >= 65504.0:
                        raise ValueError(f"MXFP8 experts {name} do not fit FP16")
                    mx = ExpertStack(weight=to_device(dense.half(), device))
                    del dense
                stacks.append(mx)
        self.gate_up, self.down = stacks
        if EXPERT_DISK > 0 and not hasattr(ckpt, "experts"):
            self.disk_src = (ckpt, ep)
        self.gates = None
        self.counter = None
        self.cache = None
        if self.device.type == "cuda" and dtype == torch.float16:
            self._fp16_router()
        if keep_dense and self.gate_up.nvfp4:
            self.gate_up = ExpertStack(weight=torch.stack([self.gate_up.dense(e, dtype) for e in range(local)]))
            self.down = ExpertStack(weight=torch.stack([self.down.dense(e, dtype) for e in range(local)]))
        elif self.device.type == "cuda" and dtype == torch.float16:
            self._to_gemm(local)
            torch.cuda.empty_cache()
        if self.cache is None and EXPERT_COUNT and self.device.type == "cuda":
            self.cache = ExpertCache.counting(local, self.device)

    @property
    def offloadable(self) -> bool:
        """Whether --expert-offload can keep a share of this layer's experts in host memory: each projection is an
        NVFP4 stack (packed, or repacked for seventy_moe_mma), GGUF blocks (self.gguf: the types of
        families.inkling2.gguf_expert_offloads, the rule of the memory estimate too) or a 16-bit stack on the GPU
        (the MXFP8 experts of the checkpoint and GGUF float experts, as FP16 values), also after ExpertStack.to_bank
        moved it into a GPU bank and host memory."""
        return all(which in self.gguf or getattr(stack, "packed", None) is not None or stack.gemm is not None
                   or getattr(stack, "bank", None) is not None
                   or (getattr(stack, "weight", None) is not None and stack.weight.is_cuda
                       and stack.weight.dtype == torch.float16)
                   for which, stack in (("gate_up", self.gate_up), ("down", self.down)))

    def _to_gemm(self, local: int) -> None:
        """Repack the NVFP4 stacks for seventy_moe_mma. In an offloadable layer, the share EXPERT_OFFLOAD of the
        rank's experts goes to host memory (ExpertStack.to_gemm for NVFP4, _host_gguf for GGUF blocks,
        ExpertStack.to_bank for FP16 stacks), with
        EXPERT_POOL GPU slots for each visit in an ExpertCache (the slots beyond EXPERT_POOL: at most half of the
        offloaded experts, memory.extra_pool_slots). The resident experts are those of MoE with EXPERT_POOL slots."""
        hosted = int(round(local * EXPERT_OFFLOAD)) if self.offloadable else 0
        if not hosted:
            for stack in (self.gate_up, self.down):
                if stack.packed is not None:
                    stack.to_gemm()
            if EXPERT_COUNT and self.offloadable and not self.gguf:
                self.cache = ExpertCache.counting(local, self.device)
            return
        if self._cpu_layout():
            self._host_gguf_cpu(hosted)
            return
        cpu = self._cpu_nvfp4()
        pool = 0 if cpu else gpu_path_slots(local, hosted)
        slots = (MoE._cpu_pool_slots(self, local, hosted, (MoE._nvfp4_form(self),), self._family(), nvfp4=True)
                 if cpu and EXPERT_DISK <= 0 else 0)
        prefer = MoE._preference(self, self.prefix)
        resident = sorted(prefer[: max(0, local - hosted - pool - slots)])
        pool += min(pool * (self.visits - 1), hosted // 2)
        if EXPERT_DISK > 0 and self.disk_src is not None:
            self._disk_safetensors(resident, pool, prefer, cpu)
            return
        if EXPERT_DISK > 0:
            self._disk_gguf(resident, pool, prefer, cpu)
            return
        stacks = []
        for which, stack in (("gate_up", self.gate_up), ("down", self.down)):
            if which in self.gguf:
                stacks.append(self._host_gguf(which, resident, pool))
            elif stack.weight is not None:
                stack.to_bank(resident, pool, self.device)
                stacks.append(stack)
            else:
                stack.to_gemm(resident, pool, pin=not cpu, last=store_order(local, set(resident), prefer, slots)[1])
                stacks.append(stack)
        self.gate_up, self.down = stacks
        if cpu:
            from ..ops import cpu_experts

            self.cpu_pool = MoE._nvfp4_to_cpu(self, prefer, interleaved=self.interleaved, act=cpu_experts.ACT_SITU,
                                              slots=slots)
        if pool or EXPERT_COUNT:
            keep = set(resident)
            self.cache = ExpertCache(self.gate_up, self.down, [e for e in prefer if e not in keep], count=EXPERT_COUNT)

    def _cpu_layout(self) -> bool:
        """Whether the CPU computes this layer's experts in host memory in decode steps (--expert-compute cpu):
        both projections are GGUF blocks on the exact GPU kernels, in a form that the CPU kernels have. NVFP4 stacks
        stay on the GPU path (with a note)."""
        from ..ops import cpu_experts

        if not cpu_experts.enabled():
            return False
        kinds = tuple(self.gguf[w][1] if w in self.gguf else "NVFP4" for w in ("gate_up", "down"))
        if all(w in self.gguf and self._exact(w) for w in ("gate_up", "down")) and memory.cpu_expert_types_ok(
                *kinds) and all(cpu_experts.has_type(kind) for kind in kinds):
            return True
        if not self.gguf:
            return False
        note_gpu_layout(kinds)
        return False

    def _family(self):
        """The model family of the layer: Inkling 2 (families.Family)."""
        from .. import families

        return families.named("inkling2")

    def _cpu_nvfp4(self) -> bool:
        """Whether the CPU computes this layer's NVFP4 experts in host memory in decode steps (--expert-compute
        cpu): both projections NVFP4 stacks (MoE._nvfp4_to_cpu after to_gemm)."""
        from ..ops import cpu_experts

        return (cpu_experts.enabled() and not self.gguf
                and all(stack.packed is not None for stack in (self.gate_up, self.down)))

    def _host_gguf_cpu(self, hosted: int) -> None:
        """Expert offload with the experts in host memory computed on the CPU in decode steps (--expert-compute cpu):
        the most used experts (MoE._preference) stay in a GPU bank per projection (no GPU slots), the others go to the
        CPU store (cpu_experts.CpuExpertLayer, SiTU-GLU, the gate and up rows of one tensor) in the form that the exact
        GPU kernels read: one host copy, page-locked. The pointer tables (gguf_ptrs) lead to the bank or to the store,
        and the stand-in stacks of _host_gguf present the store's regions as host arrays, so that prefill steps read
        the experts in host memory as there (PrefillStage).
        With the expert disk tier (--expert-disk) the host experts stay in the model files and the store computes from
        the tier's staging bank (MoE._offload_gguf_cpu)."""
        from types import SimpleNamespace

        from ..ops import cpu_experts, expert_pool

        local = self.e1 - self.e0
        prefer = MoE._preference(self, self.prefix)
        (w1, kind1, dim), (w2, kind2, width) = self.gguf["gate_up"], self.gguf["down"]
        disk = EXPERT_DISK > 0 and self.device.type == "cuda" and self._gguf_raw is not None
        slots = 0 if disk else MoE._cpu_pool_slots(self, local, hosted, (kind1, kind2), self._family())
        resident = sorted(prefer[: local - hosted - slots])
        keep = set(resident)
        off, warm = store_order(local, keep, prefer, slots)
        bank_index = {e: i for i, e in enumerate(resident)}
        host_index = {e: i for i, e in enumerate(off)}
        cached = [e for e in prefer if e not in keep]
        first = cached[: disk_tier(self.device, self.par.rank).slots(len(off), self.top_k)] if disk else []
        single = bool(slots) and memory.EXPERT_CACHE_COPY == "single"
        stored = off[: len(off) - len(warm)] if single else off
        capacity = len(stored) + (memory.CACHE_COPY_SPARES if single else 0)
        self.cpu = cpu_experts.CpuExpertLayer(kind1, kind2, local, dim, width, 0.0, device=self.device,
                                              top_k=self.top_k, slots=capacity, act=cpu_experts.ACT_SITU,
                                              gate_type=kind1, fused=cpu_experts.FUSED_ROWS, caps=self.caps,
                                              pairs=True, scaled="gate_up" in self.gguf_scale)
        if not disk:
            for a in range(0, len(stored), 64):
                part = torch.tensor(stored[a : a + 64], device=w1.device)
                self.cpu.load(stored[a : a + 64], w1[part].cpu().numpy(), w2[part].cpu().numpy())
            self.cpu.pin()
        warm_rows = None
        if single:
            rows = {region: {e: w[e].cpu().numpy() for e in warm} for region, w in ((0, w1), (1, w2))}

            def warm_rows(region: int, e: int, rows=rows) -> np.ndarray:
                return rows[region][e]
        del w1, w2
        stacks = []
        banks, ptrs, arrays = {}, {}, {}
        pad_bank = torch.zeros(len(resident), 1, 16, dtype=torch.uint8, device=self.device)
        if disk:
            pad_host = None
            pad_table = expert_table([pad_bank[bank_index[e]] if e in keep else None for e in range(local)],
                                     self.device, PAD_ALIGN)
        else:
            pad_host = pinned.empty((max(len(off), self.cpu.slots), 1, 16))
            pad_host.zero_()
            pad_table = torch.tensor([pad_bank[bank_index[e]].data_ptr() if e in keep
                                      else pad_host[host_index[e]].data_ptr() for e in range(local)],
                                     dtype=torch.int64, device=self.device)
        banks["pad"], ptrs["pad"] = pad_bank, pad_table
        for which, region in (("gate_up", 0), ("down", 1)):
            w, kind, k = self.gguf[which]
            bank = torch.empty((len(resident), *w.shape[1:]), dtype=torch.uint8, device=w.device)
            if resident:
                bank[:] = w[torch.tensor(resident, device=w.device)]
            if disk:
                arrays[which] = w[torch.tensor(first or [0], device=w.device)].cpu()
                table = expert_table([bank[bank_index[e]] if e in keep else None for e in range(local)], w.device)
                host = None
            else:
                where = self.cpu.expert_pointers(region)
                table = torch.tensor([bank[bank_index[e]].data_ptr() if e in keep else where.get(e, 0)
                                      for e in range(local)], dtype=torch.int64, device=w.device)
                host = self.cpu.host_view(region)
            self.gguf[which] = (bank, kind, k)
            self.gguf_ptrs[which] = table
            banks[which], ptrs[which] = bank, table
            stacks.append(SimpleNamespace(gemm=SimpleNamespace(wpk=bank, wsc=pad_bank), gemm_ptrs=(table, pad_table),
                                          host=(host, pad_host), host_index=host_index,
                                          bank_index=bank_index, gemm_experts=local, pool=0, on_gpu=len(resident),
                                          nvfp4=False, packed=None))
            del w
        torch.cuda.empty_cache()
        self.gate_up, self.down = stacks
        if not disk:
            for st in stacks:
                staged_part(st, len(off) - len(warm))
        MoE._set_cpu_mask(self, off, [e for e in prefer if e not in keep])
        if disk:
            arrays["pad"] = torch.zeros(max(1, len(first)), 1, 16, dtype=torch.uint8)
            self.disk_cpu_regions = {"gate_up": 0, "down": 1}
            MoE._disk_register(self, ["gate_up", "pad", "down", "pad"], host_index, banks, ptrs, arrays, cached, 0)
            return
        self.gpu_resident = bool(resident)
        if slots:
            self.cpu_pool = expert_pool.ExpertPool(
                self.cpu, off, slots, (kind1, kind2), (0, 0), 0.0, self.device, [e for e in prefer if e not in keep],
                e0=self.e0, gated=expert_pool.Gated(cpu_experts.ACT_SITU, cpu_experts.MODE_GGUF,
                                                    cpu_experts.FUSED_ROWS, self.caps, {0: kind1, 1: kind2}),
                single=single, warm_rows=warm_rows)
            if single:
                self.gate_up.single_pool = self.down.single_pool = self.cpu_pool
        if EXPERT_COUNT:
            self.cache = ExpertCache(self.gate_up, self.down, [], count=True)

    def _disk_gguf(self, resident: list[int], pool: int, prefer: list[int], cpu: bool = False) -> None:
        """Expert offload with the expert disk tier (--expert-disk; both projections GGUF blocks): the GPU banks and
        pointer tables of _host_gguf, one 16-byte placeholder array for both projections, and the offloaded experts
        registered with the device's tier (MoE._disk_register: in the model files, the most used of them in the
        host cache). MoE._disk_finish (moe.finish_disk_tiers) makes the host banks and the expert cache. Both
        projections NVFP4 blocks (NVFP4 stacks, gate and up rows alternating): MoE._disk_gemm reads the blocks into
        the GEMM tiles (with cpu, --expert-compute cpu, the CPU store computes from the staging bank)."""
        from types import SimpleNamespace

        from ..ops import cpu_experts

        raw = self._gguf_raw or {}
        if not self.gguf and self.interleaved and all(raw.get(w) is not None and raw[w].type == "NVFP4"
                                                      for w in ("gate_up", "down")):
            def store(slots: int):
                return MoE._nvfp4_cpu_layer(self, slots, True, cpu_experts.ACT_SITU)

            blocks = {"gate_up": (raw["gate_up"], "NVFP4", True), "down": (raw["down"], "NVFP4", False)}
            MoE._disk_gemm(self, resident, pool, prefer, None, None, None, store if cpu else None, blocks=blocks)
            self._gguf_raw = None
            return
        if self._gguf_raw is None or set(self.gguf) != {"gate_up", "down"}:
            kinds = ", ".join("NVFP4" if stack.packed is not None or stack.gemm is not None else "FP16"
                              for which, stack in (("gate_up", self.gate_up), ("down", self.down))
                              if which not in self.gguf)
            raise ValueError(f"{self.prefix}: --expert-disk reads GGUF experts of block types; this layer has {kinds} "
                             "experts (use --expert-offload without --expert-disk)")
        local = self.e1 - self.e0
        keep = set(resident)
        off = [e for e in range(local) if e not in keep]
        bank_index = {e: i for i, e in enumerate(resident)}
        host_index = {e: i for i, e in enumerate(off)}
        cached = [e for e in prefer if e not in keep]
        first = cached[: disk_tier(self.device, self.par.rank).slots(len(off), self.top_k)]
        placeholder = torch.zeros(local, 1, 16, dtype=torch.uint8, device=self.device)
        banks, ptrs, arrays = {}, {}, {}
        for name in ("gate_up", "down", "pad"):
            w = self.gguf[name][0] if name != "pad" else placeholder
            bank = torch.empty((len(resident) + pool, *w.shape[1:]), dtype=torch.uint8, device=w.device)
            if resident:
                bank[: len(resident)] = w[torch.tensor(resident, device=w.device)]
            arrays[name] = w[torch.tensor(first or [0], device=w.device)].cpu()
            banks[name] = bank
            ptrs[name] = expert_table([bank[bank_index[e]] if e in keep else None for e in range(local)], w.device,
                                      PAD_ALIGN if name == "pad" else TILE_ALIGN)
            if name != "pad":
                self.gguf[name] = (bank, *self.gguf[name][1:])
                self.gguf_ptrs[name] = ptrs[name]
            del w
        torch.cuda.empty_cache()

        def stack(a):
            return SimpleNamespace(gemm=SimpleNamespace(wpk=banks[a], wsc=banks["pad"]),
                                   gemm_ptrs=(ptrs[a], ptrs["pad"]), host=(None, None), host_index=host_index,
                                   bank_index=bank_index, gemm_experts=local, pool=pool, on_gpu=len(resident),
                                   nvfp4=False, packed=None)

        self.gate_up, self.down = stack("gate_up"), stack("down")
        MoE._disk_register(self, ["gate_up", "pad", "down", "pad"], host_index, banks, ptrs, arrays, cached, pool)

    def _disk_safetensors(self, resident: list[int], pool: int, prefer: list[int], cpu: bool) -> None:
        """Expert offload of the checkpoint's experts with the expert disk tier (--expert-disk): the offloaded experts
        stay in the stacked tensors of the safetensors files (experts.w13_weight [E, 2 x width, ...], w2_weight and
        their scales), and the tier reads each one into the layout of the host banks as the router picks it.
        NVFP4 layers (MoE._disk_gemm): codes and E4M3 scales into the GEMM tiles of the repacked stacks, the gate and
        up rows alternating as stored (interleaved); with cpu (--expert-compute cpu) the CPU store computes from the
        staging bank. MXFP8 layers (FP16 stacks): _disk_mxfp8. ValueError for other layers."""
        from ..ops import cpu_experts

        ckpt, ep = self.disk_src
        stacks = (self.gate_up, self.down)
        if self.interleaved and all(stack.packed is not None for stack in stacks):
            def at(name: str):
                return lambda e: (f"{ep}.{name}", self.e0 + e)

            def store(slots: int):
                return MoE._nvfp4_cpu_layer(self, slots, True, cpu_experts.ACT_SITU)

            sources = [[at("w13_weight")], [at("w13_weight_scale")], [at("w2_weight")], [at("w2_weight_scale")]]
            MoE._disk_gemm(self, resident, pool, prefer, ckpt, sources, ["codes", "scales", "codes", "scales"],
                           store if cpu else None)
        elif all(stack.weight is not None and stack.weight.is_cuda for stack in stacks):
            self._disk_mxfp8(resident, pool, prefer)
        else:
            raise ValueError(f"{self.prefix}: --expert-disk reads NVFP4 experts with alternating gate and up rows or "
                             "MXFP8 experts from the checkpoint; this layer has other experts (use --expert-offload "
                             "without --expert-disk)")
        self.disk_src = None

    def _disk_mxfp8(self, resident: list[int], pool: int, prefer: list[int]) -> None:
        """Expert offload of the MXFP8 experts of the checkpoint (FP16 stacks, ExpertStack.to_bank) with the expert
        disk tier: the stacks go to their GPU banks without host copies of the offloaded experts, and the tier reads
        each offloaded expert's E4M3 codes and UE8M0 exponents from the safetensors files into the FP16 rows of the
        host banks (transform MXFP8_FP16: the values of the load, the gate rows of w13 first, then its up rows), the
        most used offloaded experts first in its host cache."""
        from . import expert_disk

        ckpt, ep = self.disk_src
        tier = disk_tier(self.device, self.par.rank)
        local = self.e1 - self.e0
        keep = set(resident)
        cached = [e for e in prefer if e not in keep]
        first = cached[: tier.slots(local - len(keep), self.top_k)]
        kept = [stack.to_bank(resident, pool, self.device, disk=first) for stack in (self.gate_up, self.down)]
        names = ["gate_up", "gate_up_pad", "down", "down_pad"]
        descs, spans = [], {}

        def rows_of(name: str):
            return lambda e: (name, self.e0 + e)

        for a, (stack, proj) in enumerate(((self.gate_up, "w13"), (self.down, "w2"))):
            n, k = stack.bank.shape[1:]
            parts = [MoE._expert_rows(ckpt, rows_of(f"{ep}.{proj}_{part}"), local, tier)
                     for part in ("weight", "weight_scale")]
            if parts[0][:2] != (n, k) or parts[1][:2] != (n, k // 32):
                raise ValueError(f"{self.prefix} {proj}: the MXFP8 experts in the files have rows of {parts[0][:2]} "
                                 f"and {parts[1][:2]} bytes, the FP16 stack [{n}, {k}]")
            spans[2 * a] = parts
            descs += [expert_disk.mxfp8_desc(n, k, proj == "w13", parts[0][2][0][0]),
                      expert_disk.zero_desc(BANK_PLACEHOLDER)]
        shapes = [(d[1],) for d in descs]
        initial = [(e, [*kept[0][e], *kept[1][e]]) for e in first]
        ptrs = dict(zip(names, (*self.gate_up.gemm_ptrs, *self.down.gemm_ptrs)))
        MoE._disk_add(self, names, self.gate_up.host_index, descs, shapes, initial, ptrs, cached, pool, spans)

    def _disk_finish(self) -> None:
        """MoE._disk_finish: the host banks in the staging bank, the tables, the expert cache."""
        MoE._disk_finish(self)

    def _stage_disk(self, ids: torch.Tensor) -> None:
        """MoE._stage_disk: a disk layer's experts of a decode step into the staging bank before the plan."""
        MoE._stage_disk(self, ids)

    def _prompt_bank(self, ids: torch.Tensor) -> int | None:
        """The prefill stage bank of a prompt step with these picks (PrefillStage.acquire), or None without a stage;
        a disk layer without a stage first gets the offloaded experts that the step uses into the staging bank."""
        if self.disk_layer is None:
            return self.stage.acquire(self) if self.stage is not None else None
        ids = ids.reshape(-1).to(torch.int32).contiguous()
        if self.stage is not None:
            return self.stage.acquire(self, ids)
        self.disk_tier.stage(self.disk_layer, ids, None)
        return None

    def _host_gguf(self, which: str, resident: list[int], pool: int):
        """Expert offload of a projection in GGUF blocks (as MoE._offload_gguf): the resident experts and pool slots
        in a GPU bank, the others in pinned host memory, and a pointer table to every expert's blocks (gguf_ptrs).
        Returns a stand-in stack (the bank and a 16-byte placeholder as wpk and wsc) that ExpertCache and
        PrefillStage handle as an NVFP4 stack."""
        from types import SimpleNamespace

        w, kind, k = self.gguf[which]
        local = w.shape[0]
        keep = set(resident)
        off = [e for e in range(local) if e not in keep]
        bank_index = {e: i for i, e in enumerate(resident)}
        host_index = {e: i for i, e in enumerate(off)}
        placeholder = torch.zeros(local, 1, 16, dtype=torch.uint8, device=w.device)
        banks, hosts, tables = [], [], []
        for t in (w, placeholder):
            bank = torch.empty((len(resident) + pool, *t.shape[1:]), dtype=torch.uint8, device=t.device)
            if resident:
                bank[: len(resident)] = t[torch.tensor(resident, device=t.device)]
            host = pinned.empty((len(off), *t.shape[1:]))
            host.copy_(t[torch.tensor(off, device=t.device)].cpu())
            banks.append(bank)
            hosts.append(host)
            tables.append(expert_table([bank[bank_index[e]] if e in keep else host[host_index[e]]
                                        for e in range(local)], t.device, TILE_ALIGN if t is w else PAD_ALIGN))
        self.gguf[which] = (banks[0], kind, k)
        self.gguf_ptrs[which] = tables[0]
        del w, placeholder
        return SimpleNamespace(gemm=SimpleNamespace(wpk=banks[0], wsc=banks[1]), gemm_ptrs=tuple(tables),
                               host=tuple(hosts), host_index=host_index, bank_index=bank_index, gemm_experts=local,
                               pool=pool, on_gpu=len(resident), nvfp4=False, packed=None)

    def _load_gguf(self, experts: dict, dtype, device, keep_dense: bool) -> list:
        """The rank's experts of a GGUF file (gguf_inkling2.Inkling2GGUFCheckpoint.experts), one projection at a time:
        NVFP4 blocks become the NVFP4 stack (gguf.nvfp4_blocks_to_modelopt, the .scale factor as alpha: exact); other
        block types stay in their blocks (self.gguf: (uint8 [experts, rows, bytes], type, k)): for the exact GGUF
        kernels, K-quants as 32-row tiles, i-quants as 8-row tiles (kernels.GGUF_IQ_TILED) and the types of
        kernels.GGUF_PLANAR in planes; rows that those kernels do not take (kernels.gguf_exact) as stored, for
        kernels.gguf_moe (_exact). With GGUF_INT8 the decode steps of the exact kernel's layouts take its int8 configs
        (kernels.gguf_int8_config), and rows that only kernels.gguf_moe takes the int8 products of the GGUF rows where
        they take them (gguf_int8, gguf_int8_takes; gguf_int8_products); prefill steps stay exact. Float
        tensors become FP16 (FP32 on the CPU). The .scale factor of each expert applies to every block type, as
        llama.cpp applies it (unsloth's low-bit UD files store the IQ1_S, IQ2_XXS and Q2_0 experts of layers 0 to 19
        with one; their values are about 10^4 times the model's): blocks keep it in gguf_scale (FP32, on the
        products of decode and prefill steps: _pair_scale), FP16 stacks are multiplied by it. Returns [gate_up,
        down] (an empty stack for a projection in self.gguf)."""
        import numpy as np

        from .. import gguf
        from ..families.inkling2 import gguf_expert_offloads
        from ..ops import kernels

        cuda = self.device.type == "cuda" and dtype == torch.float16
        local = self.e1 - self.e0
        out = []
        self._gguf_raw = {w: experts[w] for w in ("gate_up", "down")} if EXPERT_DISK > 0 else None
        cpu_rows = cuda and cpu_reads_rows(tuple(experts[w].type for w in ("gate_up", "down")), self.prefix)
        for which in ("gate_up", "down"):
            t = experts[which]
            k, n, total = t.dims
            rows = t.data.reshape(total, n, -1)[self.e0 : self.e1]
            factor = None
            if t.type != "NVFP4" and f"{which}_scale" in experts:
                scale = np.asarray(experts[f"{which}_scale"].dequantize(), dtype=np.float32).reshape(-1)
                factor = torch.from_numpy(scale[self.e0 : self.e1].copy())
            if t.type == "NVFP4":
                parts = [gguf.nvfp4_blocks_to_modelopt(rows[e]) for e in range(local)]
                factor = torch.from_numpy(np.asarray(experts[f"{which}_scale"].dequantize(), dtype=np.float32))
                alpha = factor.reshape(-1)[self.e0 : self.e1, None].expand(-1, n).contiguous()
                packed = torch.from_numpy(np.stack([a for a, _ in parts]))
                scales = torch.from_numpy(np.stack([b for _, b in parts]))
                if which == "gate_up" and cuda and not keep_dense:
                    alternate = torch.stack((torch.arange(n // 2), n // 2 + torch.arange(n // 2)), dim=1).reshape(-1)
                    packed, scales = packed.index_select(1, alternate), scales.index_select(1, alternate)
                    alpha = alpha.index_select(1, alternate)
                    self.interleaved = True
                out.append(ExpertStack(packed=to_device(packed, device), scales=to_device(scales, device),
                                       alpha=to_device(alpha, device)))
            elif cuda and not keep_dense and gguf_expert_offloads(t.type):
                w = to_device(torch.from_numpy(np.ascontiguousarray(rows)), device)
                kind = t.type
                relayout = kernels.gguf_gemv_fits(kind, k)
                self.gguf_int8[which] = GGUF_INT8 and gguf_int8_takes(kind, k) and not relayout
                if (relayout and kind in kernels.GGUF_EXPERT_TILED and not (cpu_rows and kind in kernels.GGUF_IQ_TILED)
                        and n % 32 == 0 and kernels.gguf_gemv_fits(kernels.GGUF_EXPERT_TILED[kind], k)):
                    for a in range(0, local, GGUF_TILE_EXPERTS):
                        w[a : a + GGUF_TILE_EXPERTS] = kernels.gguf_tile_k(w[a : a + GGUF_TILE_EXPERTS], kind)
                    kind = kernels.GGUF_EXPERT_TILED[kind]
                elif relayout and kind in kernels.GGUF_PLANAR:
                    w, kind = kernels.gguf_planar(w, kind), kernels.GGUF_PLANAR[kind]
                self.gguf[which] = (w, kind, k)
                self.exact_kernel[which] = (not self.gguf_int8[which]
                                            and kernels.gguf_exact(kind, k, "routed experts", EXPERT_PATH))
                if factor is not None:
                    self.gguf_scale[which] = to_device(factor, device)
                out.append(ExpertStack())
            else:
                values = np.stack([gguf.dequantize(rows[e], t.type).reshape(n, k) for e in range(local)])
                w = torch.from_numpy(values)
                if factor is not None:
                    w = w * factor[:, None, None]
                out.append(ExpertStack(weight=to_device(w.half() if cuda else w.to(dtype), device)))
        return out

    def _fp16_router(self) -> None:
        """Keep the router (FP32 [E, H] from BF16) as FP16 times 2^e for seventy's dense GEMM when that is exact (as
        MoE.use_fp16_gates); the products are then exact and the sums FP32."""
        from ..ops.kernels import DenseWeight

        top = self.router.abs().max().item()
        e = math.floor(math.log2(32768.0 / top)) if top > 0 else 0
        scaled = self.router * 2.0**e
        if self.router.shape[1] % 64 or not torch.equal(scaled.half().float(), scaled):
            return
        self.gates = DenseWeight(scaled.half())
        self.gate_rows = torch.full((SMALL_TOKENS,), 2.0**-e, device=self.router.device)

    def _logits(self, x: torch.Tensor) -> torch.Tensor:
        """The router logits, FP32 [tokens, experts] (the dense GEMM of the FP16 router when it is exact, else the FP32
        router on kernels.router_rows: 1 to 8 rows, 64 in the row-invariant mode), with the LoRA terms of the step's
        adapters on the router (lora_router)."""
        from ..ops import kernels

        if self.gates is not None and x.dtype == torch.float16 and x.shape[0] <= SMALL_TOKENS:
            logits = kernels.dense_gemm(x.contiguous(), self.gates, row_scale=self.gate_rows[: x.shape[0]])
        else:
            logits = kernels.router_rows(x, self.router)
            if logits is None:
                logits = x.float() @ self.router.T
        return self.lora_router.add_terms(x, logits)

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(expert ids [tokens, k], weights FP32 [tokens, k]) of each token: int32 from the kernel on the GPU
        (latent_moe.moe_route_sigmoid), else int64 (sigmoid_route)."""
        logits = self._logits(x)
        if logits.is_cuda:
            from ..ops import latent_moe

            return latent_moe.moe_route_sigmoid(logits, self.top_k, self.bias, self.scale, eps=ROUTE_EPS)
        return sigmoid_route(logits, self.bias, self.top_k, self.scale)

    def activation(self, gate_up: torch.Tensor, order: torch.Tensor | None = None) -> torch.Tensor:
        """The expert activation of [gate | up] rows (situ_glu; the kernel for FP16 rows on the GPU); with alternating
        gate and up rows (interleaved), the columns are put in that order first, into order when it is given (a
        tensor of gate_up's shape and type that the caller owns; else a new tensor)."""
        if self.interleaved:
            rows = gate_up.shape[0]
            pairs = gate_up.view(rows, -1, 2).transpose(1, 2)
            if order is None:
                gate_up = pairs.reshape(rows, -1)
            else:
                order.view(rows, 2, -1).copy_(pairs)
                gate_up = order
        if gate_up.is_cuda and gate_up.dtype == torch.float16 and gate_up.dim() == 2:
            from ..ops import inkling_model

            return inkling_model.situ(gate_up, *self.caps)
        return situ_glu(gate_up, *self.caps)

    def _halves(self, gate_up: torch.Tensor) -> torch.Tensor:
        """gate/up rows in [gate | up] order: with alternating gate and up columns (interleaved) the columns are put in
        that order (a copy), else gate_up itself."""
        if not self.interleaved:
            return gate_up
        rows = gate_up.shape[0]
        return gate_up.view(rows, -1, 2).transpose(1, 2).reshape(rows, -1)

    def _act_terms(self, lora, x: torch.Tensor, h: torch.Tensor, ids: torch.Tensor,
                   prow: torch.Tensor | None = None) -> torch.Tensor:
        """activation(h) with the step's adapter terms on the experts added to the gate/up product h (FP16, or FP32
        with the .scale factors in) before the activation (lora.moe_terms, in [gate | up] order): rows without terms
        get the bits of activation(h)."""
        h = self._halves(h).contiguous()
        lora.moe_terms(self, "gate_up", x, h, ids, prow=prow)
        h = h if h.dtype == torch.float16 else h.half()
        if h.is_cuda and h.dim() == 2:
            from ..ops import inkling_model

            return inkling_model.situ(h, *self.caps)
        return situ_glu(h, *self.caps)

    def _situ_terms(self, lora, x: torch.Tensor, plan: tuple, per: int, ids: torch.Tensor) -> torch.Tensor:
        """The activated rows of a decode step of interleaved NVFP4 experts (moe_mma_situ: gate, up and SiTU-GLU in
        one launch) with the step's adapter terms on the experts: the terms of the gate and up products
        (lora.expert_addend, [gate | up] order) go into the launch's FP32 products before its activation
        (seventy_moe_mma_situ_lora), so rows without terms keep the bits of moe_mma_situ."""
        from ..ops import kernels

        a = torch.empty(ids.numel(), self._rows("gate_up") // 2, dtype=torch.float16, device=x.device)
        kernels.moe_mma_situ(x, self.top_k, self.gate_up, plan, a, per, *self.caps,
                             addend=lora.expert_addend(self, x, ids))
        return a

    def lora_dense(self, proj: str, e: int) -> torch.Tensor:
        """Local expert e's weight FP32 [n, k] of the product proj (MoE.lora_dense): gate_up with its gate rows, then
        its up rows (alternating rows of an interleaved layer put in that order), with the GGUF .scale factors."""
        w = self._dense(proj, e, torch.float32).float()
        if proj == "gate_up" and getattr(self, "interleaved", False):
            w = torch.cat((w[0::2], w[1::2]))
        return w

    def lora_experts(self) -> dict | None:
        """The routed experts as LoRA sites (MoE.lora_experts): gate and up on the two halves of the gate/up columns
        (a layer with alternating gate and up rows puts them in that order before the terms); None when this rank
        holds no expert."""
        if self.e1 <= self.e0:
            return None
        hidden, inter = self.router.shape[-1], self.width
        return {"module": f"{self.prefix}.experts",
                "gate_up": [("gate", hidden, 0, inter), ("up", hidden, inter, inter)],
                "down": [("down", inter, 0, hidden)]}

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """The MoE output [tokens, hidden] of FP16 (GPU) or FP32 (CPU) rows: FP16 from the grouped kernels (the sum of
        the picks in FP32, rounded once), else FP32."""
        t = x.shape[0]
        if not t:
            return x.new_zeros(0, x.shape[1], dtype=torch.float32)
        if x.is_cuda and x.dtype == torch.float16 and t <= SMALL_TOKENS:
            return self._small(x)
        ids, weights = self.route(x)
        tiled = all(self._exact(which) if which in self.gguf else stack.gemm is not None
                    for which, stack in (("gate_up", self.gate_up), ("down", self.down)))
        if x.is_cuda and x.dtype == torch.float16 and tiled:
            return self._large(x, ids, weights)
        out = torch.zeros(t, x.shape[1], dtype=torch.float32, device=x.device)
        out = self._loop(x, ids, weights, out)
        return out.to(x.dtype) if x.is_cuda else out

    def _rows(self, which: str) -> int:
        """Output rows of each expert of a projection."""
        if which in self.gguf:
            return self.gguf[which][0].shape[1]
        return (self.gate_up if which == "gate_up" else self.down).n

    def _exact(self, which: str) -> bool:
        """Whether the exact GGUF kernels (gguf_gemv, gguf_moe_gemm) take the GGUF experts of a projection (found at
        load, exact_kernel)."""
        return self.exact_kernel[which]

    def _project(self, which: str, x: torch.Tensor, row_div: int, plan: tuple, per: int, out: torch.Tensor,
                 pair_weight: torch.Tensor | None = None, compact: int = 0, ptrs=None, tokens: int = 0) -> None:
        """One projection of the plan's pairs into out: the exact GGUF kernels (gguf_gemv, or gguf_moe_gemm for the
        prefill plan of slots of 64; with gguf_int8, gguf_int8_products for slots of up to 8 pairs),
        kernels.gguf_moe for the GGUF rows that they do not take (slots of up to 8 pairs; larger steps take _loop),
        else MoE._experts (seventy_moe_mma for NVFP4, seventy_moe_gemm for FP16).
        ptrs: the pointer tables of a PrefillStage bank (offloaded experts). tokens: the tokens of a decode step
        (with int8_configs, GGUF_INT8 at load, the int8 config of gguf_gemv; 0: exact)."""
        from ..ops import kernels

        if which in self.gguf:
            w, kind, k = self.gguf[which]
            table = ptrs[0] if ptrs is not None else self.gguf_ptrs.get(which)
            if per <= 8 and self.gguf_int8.get(which, False):
                gguf_int8_products(x, w, kind, k, out, plan, row_div=row_div, pair_weight=pair_weight,
                                   compact=compact, ptrs=table)
            elif not self._exact(which):
                kernels.gguf_moe(x, row_div, w, kind, k, plan, out, pair_weight=pair_weight, compact=compact,
                                 ptrs=table)
            elif per > 8:
                kernels.gguf_moe_gemm(x, w, kind, k, out, plan, row_div=row_div, pair_weight=pair_weight,
                                      compact=compact, ptrs=table)
            else:
                pairs = kernels.local_pairs(kernels.int8_tokens(tokens), self.top_k, self.e1 - self.e0, self.experts)
                int8 = kernels.gguf_int8_config(kind, w.shape[-2], k, pairs) if self.int8_configs and tokens else 0
                kernels.gguf_gemv(x, w, kind, k, out, plan, row_div=row_div, pair_weight=pair_weight, compact=compact,
                                  ptrs=table, int8=int8)
            return
        MoE._experts(x, row_div, self.gate_up if which == "gate_up" else self.down, plan, per, out,
                     pair_weight=pair_weight, compact=compact, ptrs=ptrs)

    def _small(self, x: torch.Tensor) -> torch.Tensor:
        """Up to SMALL_TOKENS tokens on the grouped expert kernels, without host synchronization: the route and the
        plan in one launch (latent_moe.moe_route_sigmoid_plan), the two expert products and moe_finish."""
        from ..ops import kernels, latent_moe

        if self.cpu is not None:
            return self._cpu_small(x)
        k = self.top_k
        quantized = self.gguf or self.gate_up.gemm is not None or self.down.gemm is not None
        per = 8 if quantized else kernels.MOE_ROWS_PER_SLOT
        if self.counter is None:
            self.counter = torch.zeros(1, dtype=torch.int32, device=x.device)
        if self.disk_layer is not None:
            ids, weights = latent_moe.moe_route_sigmoid(self._logits(x), k, self.bias, self.scale, eps=ROUTE_EPS)
            ids = ids.reshape(-1)
            self._stage_disk(ids)
            plan = kernels.moe_plan(ids, self.e0, self.e1, per, cache=self.cache)
        else:
            ids, weights, plan = latent_moe.moe_route_sigmoid_plan(self._logits(x), k, self.bias, self.scale,
                                                                   self.e0, self.e1, per, self.counter,
                                                                   eps=ROUTE_EPS, cache=self.cache)
        pairs = ids.numel()
        lora = expert_lora(self)
        if self.interleaved and "gate_up" not in self.gguf and self.gate_up.gemm is not None:
            if lora is not None:
                a = self._situ_terms(lora, x, plan, per, ids)
            else:
                a = torch.empty(pairs, self._rows("gate_up") // 2, dtype=torch.float16, device=x.device)
                kernels.moe_mma_situ(x, k, self.gate_up, plan, a, per, *self.caps)
        elif "gate_up" in self.gguf_scale:
            h = torch.empty(pairs, self._rows("gate_up"), dtype=torch.float32, device=x.device)
            self._project("gate_up", x, k, plan, per, h, pair_weight=self._pair_scale("gate_up", ids),
                          tokens=x.shape[0])
            a = self.activation(h.half()) if lora is None else self._act_terms(lora, x, h, ids)
        else:
            h = torch.empty(pairs, self._rows("gate_up"), dtype=torch.float16, device=x.device)
            self._project("gate_up", x, k, plan, per, h, tokens=x.shape[0])
            a = self.activation(h) if lora is None else self._act_terms(lora, x, h, ids)
        y = torch.empty(pairs, x.shape[1], dtype=torch.float32, device=x.device)
        pair_weight = weights.reshape(-1).float()
        if "down" in self.gguf_scale:
            pair_weight = pair_weight * self._pair_scale("down", ids)
        self._project("down", a, 1, plan, per, y, pair_weight=pair_weight, tokens=x.shape[0])
        if lora is not None:
            lora.moe_terms(self, "down", a, y, ids, pair_weight=weights.reshape(-1).float())
        return kernels.moe_finish(y, ids, k, self.e0, self.e1, None, None)

    def _cpu_small(self, x: torch.Tensor) -> torch.Tensor:
        """Up to SMALL_TOKENS tokens with experts on the CPU (--expert-compute cpu): the picks of cpu_mask run on the
        CPU (cpu_experts, on side stream 5) and give one row per pick (the .scale factors of gguf_scale on the gate
        and up products and in the pair weights, as in _small); the others run on the GPU at the same time on the
        kernels of _small (the plan skips the CPU picks, whose id becomes -1 there). moe_finish adds the rows of both
        in the order of the GPU path."""
        from ..ops import kernels, latent_moe

        t, k = x.shape[0], self.top_k
        ids, weights = latent_moe.moe_route_sigmoid(self._logits(x), k, self.bias, self.scale, eps=ROUTE_EPS)
        ids = ids.reshape(t, k)
        MoE._count_picks(self, ids)
        pair_weight = weights.reshape(-1).float()
        if "down" in self.gguf_scale:
            pair_weight = pair_weight * self._pair_scale("down", ids)
        up_scale = self._pair_scale("gate_up", ids) if "gate_up" in self.gguf_scale else None
        lora = expert_lora(self)

        def gpu_rows(plan, y, gids):
            if self.interleaved and "gate_up" not in self.gguf and self.gate_up.gemm is not None:
                if lora is not None:
                    a = self._situ_terms(lora, x, plan, 8, gids)
                else:
                    a = torch.empty(t * k, self._rows("gate_up") // 2, dtype=torch.float16, device=x.device)
                    kernels.moe_mma_situ(x, k, self.gate_up, plan, a, 8, *self.caps)
            elif up_scale is not None:
                h = torch.empty(t * k, self._rows("gate_up"), dtype=torch.float32, device=x.device)
                self._project("gate_up", x, k, plan, 8, h, pair_weight=up_scale)
                a = self.activation(h.half()) if lora is None else self._act_terms(lora, x, h, gids)
            else:
                h = torch.empty(t * k, self._rows("gate_up"), dtype=torch.float16, device=x.device)
                self._project("gate_up", x, k, plan, 8, h)
                a = self.activation(h) if lora is None else self._act_terms(lora, x, h, gids)
            self._project("down", a, 1, plan, 8, y, pair_weight=pair_weight)
            if lora is not None:
                lora.moe_terms(self, "down", a, y, gids, pair_weight=weights.reshape(-1).float().contiguous())

        if self.cpu_pool is not None:
            y = MoE._pool_step(self, x, ids, weights, gpu_rows, pair_weight=pair_weight, scales=up_scale)
            return kernels.moe_finish(y, ids.reshape(-1), k, self.e0, self.e1, None, None)
        job = MoE._cpu_side(self, x, ids, pair_weight.view(t, k), up_scale.view(t, k) if up_scale is not None else None,
                            routing=weights.float().view(t, k) if "down" in self.gguf_scale else None)
        y = None
        if self.gpu_any:
            gids = torch.where(job[0], -1, ids).int().reshape(-1)
            y = torch.empty(t * k, x.shape[1], dtype=torch.float32, device=x.device)
            gpu_rows(kernels.moe_plan(gids, self.e0, self.e1, 8), y, gids)
        y = MoE._cpu_join(y, job)
        return kernels.moe_finish(y, ids.reshape(-1), k, self.e0, self.e1, None, None)

    def _pair_scale(self, which: str, ids: torch.Tensor) -> torch.Tensor:
        """The .scale factor of the expert of each pair (FP32 [pairs]) of a GGUF projection with factors
        (gguf_scale); the pairs of experts on other ranks take any factor (their rows are not used)."""
        scale = self.gguf_scale[which]
        local = (ids.reshape(-1).long() - self.e0).clamp(0, scale.numel() - 1)
        return scale.index_select(0, local)

    def _large(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """More than SMALL_TOKENS tokens with repacked NVFP4 experts or GGUF experts of the exact kernels: slots of 64
        pairs in plan order. A .scale factor (gguf_scale) applies in FP32 to each pair's product, as in _small. The
        gate and up rows, their [gate | up] copy and the down rows share one buffer (prompt_rows)."""
        from ..ops import kernels

        k = self.top_k
        ids = ids.reshape(-1).int()
        plan, rows, local = kernels.moe_plan_large(ids, self.e0, self.e1, 64)
        if self.cache is not None:
            self.cache.count_prefill(ids, self.e0)
        m = max(1, int(local))
        bank = self._prompt_bank(ids)
        ptrs = self.stage_ptrs[bank] if bank is not None else (None, None)
        lora = expert_lora(self)
        scaled = "gate_up" in self.gguf_scale
        h, order, y = prompt_rows(m, self._rows("gate_up"), x.shape[1], torch.float32 if scaled else torch.float16,
                                  x.device, copy=self.interleaved)
        if scaled:
            self._project("gate_up", x, k, plan, 64, h, pair_weight=self._pair_scale("gate_up", ids), compact=2,
                          ptrs=ptrs[0])
            a = self.activation(h.half(), order) if lora is None else self._act_terms(lora, x, h, ids, prow=rows)
        else:
            self._project("gate_up", x, k, plan, 64, h, compact=2, ptrs=ptrs[0])
            a = self.activation(h, order) if lora is None else self._act_terms(lora, x, h, ids, prow=rows)
        pair_weight = weights.reshape(-1).float()
        if "down" in self.gguf_scale:
            pair_weight = pair_weight * self._pair_scale("down", ids)
        self._project("down", a, 1, plan, 64, y, pair_weight=pair_weight, compact=3, ptrs=ptrs[1])
        if lora is not None:
            lora.moe_terms(self, "down", a, y, ids, prow=rows, pair_weight=weights.reshape(-1).float())
        if bank is not None:
            self.stage.release(self, bank)
        return kernels.moe_finish(y, ids, k, self.e0, self.e1, None, None, rows=rows)

    def _dense(self, which: str, e: int, dtype, arrays: list | None = None) -> torch.Tensor:
        """Local expert e's weight of a projection [n, k] in dtype (an offloaded GGUF projection, _host_gguf: from
        its GPU bank or its pinned host copy; an offloaded 16-bit stack, ExpertStack.to_bank: from its bank, or from
        arrays, the four arrays of the layer's PrefillStage bank in a prompt step, else from host memory)."""
        stack = self.gate_up if which == "gate_up" else self.down
        if which not in self.gguf and getattr(stack, "bank", None) is not None:
            j = 0 if which == "gate_up" else 2
            return stack.bank_weight(e, arrays[j] if arrays is not None else None).to(dtype)
        if which in self.gguf:
            from ..ops import kernels

            w, kind, k = self.gguf[which]
            blocks = w[e]
            if which in self.gguf_ptrs:
                stack = self.gate_up if which == "gate_up" else self.down
                if e in stack.bank_index:
                    blocks = w[stack.bank_index[e]]
                else:
                    host, i = host_copy(stack, e)
                    blocks = host[0][i].to(w.device)
            values = kernels.gguf_dequant(blocks, kind, k)
            if which in self.gguf_scale:
                values = values.float() * self.gguf_scale[which][e]
            return values.to(dtype)
        return (self.gate_up if which == "gate_up" else self.down).dense(e, dtype)

    def _loop(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """One dense product per picked local expert (prefill of FP16 experts, and the CPU). With adapter terms on the
        experts: _loop_terms."""
        if self.cache is not None:
            self.cache.count_prefill(ids, self.e0)
        lora = expert_lora(self) if x.is_cuda else None
        if lora is not None:
            return self._loop_terms(lora, x, ids, weights, out)
        t = x.shape[0]
        flat = ids.reshape(-1).long()
        token = torch.arange(t, device=x.device).repeat_interleave(self.top_k)
        mine = (flat >= self.e0) & (flat < self.e1)
        flat, token, weight = flat[mine] - self.e0, token[mine], weights.reshape(-1)[mine]
        order = torch.argsort(flat, stable=True)
        flat, token, weight = flat[order], token[order], weight[order]
        counts = torch.bincount(flat, minlength=self.e1 - self.e0).tolist()
        bank = self._prompt_bank(ids) if x.is_cuda else None
        arrays = self.stage.banks[bank] if bank is not None else None
        start = 0
        for e, n in enumerate(counts):
            if not n:
                continue
            rows = token[start : start + n]
            h = F.linear(x[rows], self._dense("gate_up", e, x.dtype, arrays))
            y = F.linear(self.activation(h), self._dense("down", e, x.dtype, arrays))
            out.index_add_(0, rows, y.float() * weight[start : start + n, None])
            start += n
        if bank is not None:
            self.stage.release(self, bank)
        return out

    def _loop_terms(self, lora, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
                    out: torch.Tensor) -> torch.Tensor:
        """_loop with the step's adapter terms on the routed experts (loop_terms; the gate/up rows in [gate | up]
        order for the terms): the same products, then each expert's rows into out in expert order, as _loop adds
        them."""
        bank = self._prompt_bank(ids)
        arrays = self.stage.banks[bank] if bank is not None else None

        def act(h):
            from ..ops import inkling_model

            return inkling_model.situ(h, *self.caps)

        y, order, counts = loop_terms(
            self, lora, x, ids, weights,
            lambda e, rows: self._halves(F.linear(rows, self._dense("gate_up", e, x.dtype, arrays))), act,
            lambda e, a: F.linear(a, self._dense("down", e, x.dtype, arrays)))
        start = 0
        for c in counts:
            if c:
                out.index_add_(0, order[start : start + c] // self.top_k, y[start : start + c])
                start += c
        if bank is not None:
            self.stage.release(self, bank)
        return out
