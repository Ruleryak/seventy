"""Small-batch tensor-parallel all-reduce over NVLink peer memory, fused with residual add and RMS norm
(csrc/allreduce.cu). Larger messages use NCCL.

Some hosts report peer access between their GPUs but drop or delay the peer writes (seen on PCIe machines). The
kernels' waits are bounded, and before first use every rank runs each kernel on known data (check). If any rank
fails, no rank uses these kernels, and NCCL runs without peer-to-peer transfers (NCCL_P2P_DISABLE=1). The setup
and the check exchange data through the process group's TCP store, so NCCL makes its communicator only after the
decision. After the check, a wait that gives up (30 s) marks the group's failure word (distributed.FailureWord), in
host memory that all ranks map: every rank then aborts its NCCL communicators, and the engine reads the word after
each step (failure). A rank that fails marks the same word, and every wait of these kernels then ends at once."""

from __future__ import annotations

import ctypes
import functools
import os

import torch

from .. import fallbacks
from ..ops._lib import KernelError, check, lib
from . import distributed
from .distributed import SharedPage, describe

CHECK_TIMEOUT_NS = 5 * 10**9
RUN_TIMEOUT_NS = 30 * 10**9


class CustomAllReduce:
    """The peer-to-peer all-reduce of rank of world ranks on device. Every rank must make it at the same time. Its
    setup (peer buffers, context) and its start check run on every rank; a failure of either on any rank becomes
    the problem of every rank (usable False, problem names the GPUs and the reasons), so no rank stops or waits for
    another, and NCCL then runs without peer-to-peer transfers (rank 0 reports it: seventy.fallbacks)."""

    def __init__(self, rank: int, world: int, device: torch.device, max_rows: int = 64, dim: int = 5120):
        self.rank, self.world, self.max_rows, self.dim = rank, world, max_rows, dim
        self.device = torch.device(device)
        store = distributed.store()
        key = distributed.store_key("seventy/ar")
        slot = -(-max_rows * dim * 4 // 32) * 32
        self.ctx = None
        setup = ""
        ptr = ctypes.c_void_p()
        handle = (ctypes.c_char * 64)()
        try:
            check("ar_alloc", lib().seventy_ar_alloc(world, slot, ctypes.byref(ptr), handle))
            store.set(f"{key}/handle/{rank}", bytes(handle))
        except KernelError as e:
            setup = str(e)
            store.set(f"{key}/handle/{rank}", b"")
        ptrs = []
        for r in range(world):
            if r == rank:
                ptrs.append(ptr.value)
                continue
            got = store.get(f"{key}/handle/{r}")
            if setup or not got:
                setup = setup or f"GPU {r} has no peer buffer"
                continue
            peer = ctypes.c_void_p()
            try:
                check("ar_open", lib().seventy_ar_open((ctypes.c_char * 64).from_buffer_copy(got), ctypes.byref(peer)))
            except KernelError as e:
                setup = f"{e} (the buffer of GPU {r})"
                continue
            ptrs.append(peer.value)
        self.page = SharedPage(store, key, rank, world)
        if not setup:
            ctx = ctypes.c_void_p()
            try:
                check("ar_context", lib().seventy_ar_context(rank, world, (ctypes.c_void_p * world)(*ptrs), slot,
                                                             ctypes.byref(ctx)))
                self.ctx = ctx
                check("ar_guard", lib().seventy_ar_guard(ctx, self.page.address, CHECK_TIMEOUT_NS))
            except KernelError as e:
                setup = str(e)
        store.set(f"{key}/setup/{rank}", setup)
        setups = {r: store.get(f"{key}/setup/{r}").decode() for r in range(world)}
        problem = "" if any(setups.values()) else self.check()
        store.set(f"{key}/check/{rank}", setup or problem)
        problems = {r: store.get(f"{key}/check/{r}").decode() for r in range(world)}
        bad = sorted((r, p) for r, p in problems.items() if p)
        self.problem = "; ".join(f"GPU {r}: {p}" for r, p in bad)
        self.usable = not bad
        if self.usable:
            group = distributed.failure()
            if group is not None:
                self.page = group.page
            check("ar_guard", lib().seventy_ar_guard(self.ctx, self.page.address if group is not None else None,
                                                     RUN_TIMEOUT_NS))
        else:
            os.environ.setdefault("NCCL_P2P_DISABLE", "1")
            if rank == 0:
                fallbacks.report(f"the GPUs report peer access, but the peer-to-peer check failed ({self.problem}); "
                                 f"every all-reduce uses NCCL without peer-to-peer transfers "
                                 f"(NCCL_P2P_DISABLE={os.environ.get('NCCL_P2P_DISABLE')}), which is slower")

    def check(self) -> str:
        """Run every kernel of this all-reduce on small integers (exact sums in any order) and compare: '' when all
        match, else what failed. Every rank must call it at the same time."""
        dev, world, dim = self.device, self.world, self.dim

        def inputs(rows: int, r: int, scale: int = 4):
            g = torch.Generator().manual_seed(rows * 131 + r)
            return torch.randint(-scale, scale + 1, (rows, dim), generator=g).float()

        try:
            for rows in sorted({1, min(8, self.max_rows), min(9, self.max_rows), self.max_rows}):
                xs = [inputs(rows, r) for r in range(world)]
                total = sum(xs)
                res0 = inputs(rows, 1000, 50)
                w = torch.full((dim,), 0.5)
                want_res = total + res0
                want_out = want_res * torch.rsqrt(want_res.pow(2).mean(-1, keepdim=True) + 1e-6) * w
                x16, w32 = xs[self.rank].half().to(dev), w.to(dev)
                got = self.reduce(x16).float().cpu()
                got32 = self.reduce(xs[self.rank].to(dev)).cpu()
                res = res0.half().to(dev)
                out, res = self.norm(x16, res, w32, 1e-6, True)
                out_flags, _ = self.norm(x16, None, w32, 1e-6)
                torch.cuda.synchronize(dev)
                word = self.page.word()
                if word:
                    return describe(word)
                if not torch.equal(got, total) or not torch.equal(got32, total):
                    return f"wrong all-reduce sums ({rows} rows)"
                if not torch.equal(res.float().cpu(), want_res):
                    return f"wrong residual after the all-reduce ({rows} rows)"
                if (out.float().cpu() - want_out).abs().max().item() > 1e-2:
                    return f"wrong RMS norm after the all-reduce ({rows} rows)"
                ref_flags = total * torch.rsqrt(total.pow(2).mean(-1, keepdim=True) + 1e-6) * w
                if (out_flags.float().cpu() - ref_flags).abs().max().item() > 1e-2:
                    return f"wrong one-shot all-reduce ({rows} rows)"
            for words in (1, 3, 1025, self.gather_max // 4):
                mine = torch.arange(words, dtype=torch.int32) * 7919 + self.rank * 1_000_003 - 2**30
                got = self.gather(mine.to(dev)).cpu()
                want = torch.cat([torch.arange(words, dtype=torch.int32) * 7919 + r * 1_000_003 - 2**30
                                  for r in range(world)])
                torch.cuda.synchronize(dev)
                word = self.page.word()
                if word:
                    return describe(word)
                if not torch.equal(got, want):
                    return f"wrong all-gather ({words * 4} bytes)"
        except Exception as e:
            return f"{type(e).__name__}: {e}"
        word = self.page.word()
        return describe(word) if word else ""

    def failure(self) -> str | None:
        """Why a wait gave up since the check, or why a rank stopped (on any rank), or None."""
        word = self.page.word()
        if not word:
            return None
        group = distributed.failure()
        return group.reason() if group is not None and group.page is self.page else describe(word)

    @functools.cached_property
    def gather_max(self) -> int:
        """The largest tensor in bytes that gather takes."""
        return int(lib().seventy_ar_gather_max_bytes())

    def gathers(self, x: torch.Tensor, last_dim: bool = False) -> bool:
        """Whether gather takes x: a CUDA tensor of whole 32-bit words (whole words per row with last_dim), at most
        gather_max bytes."""
        n = x.numel() * x.element_size()
        row = x.shape[-1] * x.element_size() if last_dim and x.dim() else n
        return (x.is_cuda and 0 < n <= self.gather_max and n % 4 == 0 and row % 4 == 0
                and os.environ.get("SEVENTY_AR_GATHER") != "0")

    def gather(self, x: torch.Tensor, out: torch.Tensor | None = None, last_dim: bool = False) -> torch.Tensor:
        """The all-gather of x (any dtype, any bits) from every rank in one launch over peer memory
        (seventy_ar_gather): [world * rows, ...] in rank order, or with last_dim [..., world * columns] (each rank's
        columns next to each other in every row), into out when given (contiguous, world times the size of x)."""
        x = x.contiguous()
        if out is None:
            shape = (*x.shape[:-1], self.world * x.shape[-1]) if last_dim else (self.world * x.shape[0], *x.shape[1:])
            out = torch.empty(shape, dtype=x.dtype, device=x.device)
        nbytes = x.numel() * x.element_size()
        row = x.shape[-1] * x.element_size() if last_dim else nbytes
        check("ar_gather", lib().seventy_ar_gather(self.ctx, out.data_ptr(), x.data_ptr(), nbytes, row,
                                                   torch.cuda.current_stream(x.device).cuda_stream))
        return out

    def fits(self, x: torch.Tensor) -> bool:
        return (x.is_cuda and x.dtype in (torch.float16, torch.float32) and x.dim() == 2 and x.shape[-1] == self.dim
                and x.shape[0] <= self.max_rows)

    def norm(self, x: torch.Tensor, residual: torch.Tensor | None, weight: torch.Tensor, eps: float,
             full_residual: bool = True):
        """(rms_norm(residual + all_reduce(x)) * weight, the new residual). FP16 rows with a residual take the
        two-shot kernel (faster than the one-shot kernel at every row count on V100), which updates the full
        residual on every rank; with SEVENTY_AR=home it updates only this rank's shard of rows unless full_residual
        is set, so callers keep treating the residual stream as sharded between calls."""
        x = x.contiguous()
        out = torch.empty_like(x)
        if residual is not None and x.dtype == torch.float16:
            code = lib().seventy_ar_norm_2shot(self.ctx, out.data_ptr(), residual.data_ptr(), x.data_ptr(),
                                               weight.data_ptr(), x.shape[0], x.shape[1], eps,
                                               1 if full_residual else 0,
                                               torch.cuda.current_stream(x.device).cuda_stream)
            check("ar_norm_2shot", code)
            return out, residual
        code = lib().seventy_ar_norm(self.ctx, out.data_ptr(), residual.data_ptr() if residual is not None else None,
                                     x.data_ptr(), weight.data_ptr(), x.shape[0], x.shape[1], eps,
                                     torch.cuda.current_stream(x.device).cuda_stream)
        check("ar_norm", code)
        return out, residual

    def attn_merge(self, out: torch.Tensor, ws: torch.Tensor, qkv: torch.Tensor, rows: int, hq: int, splits: int,
                   own0: int, own: int, peer: int, peer_own0: int) -> torch.Tensor:
        """The split attention merge with the peer rank that shares this rank's KV head (seventy_ar_attn_merge):
        out FP16 [rows, own * 256] of the heads own0 .. own0 + own - 1 from this rank's seventy_qsa_attention
        workspace ws and the peer's; the peer's own heads start at peer_own0."""
        check("ar_attn_merge", lib().seventy_ar_attn_merge(
            self.ctx, out.data_ptr(), ws.data_ptr(), qkv.data_ptr(), qkv.stride(0), rows, hq, splits, own0, own, peer,
            peer_own0, torch.cuda.current_stream(out.device).cuda_stream))
        return out

    def nano_streams(self, x: torch.Tensor, streams: torch.Tensor, retention: torch.Tensor, write: torch.Tensor,
                     reads: list[tuple[torch.Tensor, torch.Tensor]], eps: float) -> list[torch.Tensor] | None:
        """all_reduce(x) of FP16 partial sums [rows, dim] written into Mistral 5 Nano's residual streams (FP32
        [rows, 3, dim]) and the normed reads of up to two (factors, norm weight) pairs, FP16 [rows, dim] each, in one
        launch (seventy_ar_nano_streams; the arithmetic of seventy.ops.nano_streams). None when this call does not fit
        (then all_reduce and nano_streams do it)."""
        rows = x.shape[0]
        if (x.dtype != torch.float16 or x.dim() != 2 or x.shape[1] != self.dim or not 0 < rows <= self.max_rows
                or not x.is_contiguous() or not streams.is_contiguous() or tuple(streams.shape) != (rows, 3, self.dim)
                or not 1 <= len(reads) <= 2 or os.environ.get("SEVENTY_AR") in ("home", "flags")):
            return None
        outs = [torch.empty(rows, self.dim, dtype=torch.float16, device=x.device) for _ in reads]
        (r1, n1), (r2, n2) = reads[0], reads[1] if len(reads) > 1 else (None, None)
        check("ar_nano_streams", lib().seventy_ar_nano_streams(
            self.ctx, x.data_ptr(), rows, self.dim, streams.data_ptr(), 3, retention.data_ptr(), write.data_ptr(),
            r1.data_ptr(), n1.data_ptr(), outs[0].data_ptr(), r2.data_ptr() if r2 is not None else None,
            n2.data_ptr() if n2 is not None else None, outs[1].data_ptr() if len(outs) > 1 else None, eps,
            torch.cuda.current_stream(x.device).cuda_stream))
        return outs

    def nano_streams_latent(self, x: torch.Tensor, streams: torch.Tensor, retention: torch.Tensor,
                            write: torch.Tensor, read: tuple[torch.Tensor, torch.Tensor], eps: float,
                            sums: torch.Tensor, weight: torch.Tensor,
                            latent_eps: float) -> tuple[torch.Tensor, torch.Tensor] | None:
        """nano_streams with one read, and the FP32 latent sums of the routed experts [rows, lw] in the same transfer:
        (the read FP16 [rows, dim], rms_norm(all_reduce(sums)) * weight FP16 [rows, lw]) in one launch
        (seventy_ar_nano_streams_latent), or None when this call does not fit."""
        rows, lw = sums.shape
        if (x.dtype != torch.float16 or x.dim() != 2 or x.shape[1] != self.dim or not 0 < rows <= self.max_rows
                or x.shape[0] != rows or not x.is_contiguous() or not streams.is_contiguous()
                or tuple(streams.shape) != (rows, 3, self.dim) or sums.dtype != torch.float32
                or not sums.is_contiguous() or lw % 8 or lw > self.dim // 2
                or os.environ.get("SEVENTY_AR") in ("home", "flags")):
            return None
        out = torch.empty(rows, self.dim, dtype=torch.float16, device=x.device)
        z = torch.empty(rows, lw, dtype=torch.float16, device=x.device)
        check("ar_nano_streams_latent", lib().seventy_ar_nano_streams_latent(
            self.ctx, x.data_ptr(), rows, self.dim, streams.data_ptr(), 3, retention.data_ptr(), write.data_ptr(),
            read[0].data_ptr(), read[1].data_ptr(), out.data_ptr(), sums.data_ptr(), lw, weight.data_ptr(),
            z.data_ptr(), latent_eps, eps, torch.cuda.current_stream(x.device).cuda_stream))
        return out, z

    def reduce(self, x: torch.Tensor) -> torch.Tensor:
        """all_reduce(x): FP16 (FP32 sum rounded once) or FP32."""
        x = x.contiguous()
        if x.dtype == torch.float32:
            out = torch.empty_like(x)
            check("ar_sum_f32", lib().seventy_ar_sum_f32(self.ctx, out.data_ptr(), x.data_ptr(), x.shape[0], x.shape[1],
                                                         torch.cuda.current_stream(x.device).cuda_stream))
            return out
        out = torch.empty_like(x)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        if os.environ.get("SEVENTY_AR") not in ("home", "flags"):
            code = lib().seventy_ar_norm_2shot(self.ctx, out.data_ptr(), None, x.data_ptr(), None, x.shape[0],
                                               x.shape[1], 0.0, 0, stream)
        else:
            code = lib().seventy_ar_norm(self.ctx, out.data_ptr(), None, x.data_ptr(), None, x.shape[0], x.shape[1],
                                         0.0, stream)
        check("ar_reduce", code)
        return out
