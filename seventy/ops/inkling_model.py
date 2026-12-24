"""Kernels of the Inkling 2 text model (csrc/inkling_model.cu): the block attention residual with the input norm, the
SiTU-GLU expert activation and the message gates. The PyTorch definitions they match are in seventy/model/inkling2.py
(mix, MessageGate) and seventy/model/moe.py (situ_glu); tests/test_inkling_model_kernels.py compares them, and the
experts' sigmoid routing (seventy/ops/latent_moe.py) against sigmoid_route."""

from __future__ import annotations

import torch

from ._lib import check, lib
from .kernels import _stream


def _expect(t: torch.Tensor, name: str, dtype: torch.dtype) -> None:
    """A CUDA tensor of dtype (any strides: the callers check the ones they need)."""
    if not t.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor")
    if t.dtype != dtype:
        raise ValueError(f"{name} must be {dtype}, not {t.dtype}")


def mix(blocks: torch.Tensor | None, cur: torch.Tensor, query: torch.Tensor, weight: torch.Tensor | None = None,
        mixed: bool = True, cur_normed: torch.Tensor | None = None, eps: float = 1e-6, norm_eps: float = 1e-6,
        query_major: bool = False) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """The block attention residual (model.inkling2.mix) of cur FP32 [T, H] over the normed block states blocks FP32
    [S <= 7, T, H] (a view with unit strides in the last two dimensions; None for none) and the queries FP32 [Q, H]:
    (FP32 [T, Q, H] or None without mixed, FP16 [T, Q, H] rms(mix) * weight[q] or None without weight; weight FP32
    [Q, H] or [H]). query_major: both outputs as [Q, T, H] instead. cur_normed: FP32 [T, H] that takes the normed
    cur."""
    _expect(cur, "cur", torch.float32)
    _expect(query, "query", torch.float32)
    t, dim = cur.shape
    q = query.shape[0]
    cur = cur.contiguous()
    query = query.contiguous()
    nb = 0 if blocks is None else blocks.shape[0]
    if nb:
        _expect(blocks, "blocks", torch.float32)
        if blocks.stride(2) != 1 or blocks.stride(1) != dim:
            raise ValueError("mix: the block states need rows of unit stride")
    shape = (q, t, dim) if query_major else (t, q, dim)
    row_ld, q_ld = (dim, t * dim) if query_major else (q * dim, dim)
    out = torch.empty(shape, dtype=torch.float32, device=cur.device) if mixed else None
    normed = None
    if weight is not None:
        _expect(weight, "weight", torch.float32)
        weight = weight.contiguous()
        normed = torch.empty(shape, dtype=torch.float16, device=cur.device)
    check("inkling_mix", lib().seventy_inkling_mix(
        out.data_ptr() if out is not None else None, row_ld, q_ld,
        normed.data_ptr() if normed is not None else None, row_ld, q_ld,
        cur_normed.data_ptr() if cur_normed is not None else None,
        blocks.data_ptr() if nb else None, blocks.stride(0) if nb else 0, nb, cur.data_ptr(), query.data_ptr(), q,
        weight.data_ptr() if weight is not None else None, dim if weight is not None and weight.dim() == 2 else 0,
        t, dim, eps, norm_eps, _stream(cur)))
    return out, normed


def rms(x: torch.Tensor, f32: tuple | None = None, f16: tuple | None = None, out: torch.Tensor | None = None
        ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """RMS norms of the FP32 rows x [T, H] (unit column stride) in one launch (seventy_inkling_rms): f32 = (eps,
    weight FP32 [H] or None) gives FP32 [T, H] (into out, a contiguous [T, H] tensor, when given), f16 = (eps, weight
    or None) gives FP16 [T, H]. Returns (the FP32 rows or None, the FP16 rows or None). A row gets the same bits in a
    call of any number of rows (PyTorch's mean, model.inkling2.rms, adds a row in an order that depends on the
    number of rows)."""
    _expect(x, "x", torch.float32)
    if x.dim() != 2 or x.stride(1) != 1:
        raise ValueError("rms: x must be [T, H] with unit column stride")
    if f32 is None and f16 is None:
        raise ValueError("rms: give f32, f16 or both")
    t, dim = x.shape
    y32 = y16 = None
    w32 = w16 = None
    if f32 is not None:
        y32 = out if out is not None else torch.empty(t, dim, dtype=torch.float32, device=x.device)
        if y32.dtype != torch.float32 or tuple(y32.shape) != (t, dim) or not y32.is_contiguous():
            raise ValueError("rms: out must be a contiguous FP32 [T, H] tensor")
        w32 = f32[1].contiguous() if f32[1] is not None else None
    if f16 is not None:
        y16 = torch.empty(t, dim, dtype=torch.float16, device=x.device)
        w16 = f16[1].contiguous() if f16[1] is not None else None
    for w in (w32, w16):
        if w is not None:
            _expect(w, "weight", torch.float32)
            if w.numel() != dim:
                raise ValueError(f"rms: a weight has {w.numel()} values for rows of {dim}")
    check("inkling_rms", lib().seventy_inkling_rms(
        y32.data_ptr() if y32 is not None else None, y16.data_ptr() if y16 is not None else None, x.data_ptr(),
        x.stride(0) if t > 1 else dim, w32.data_ptr() if w32 is not None else None,
        w16.data_ptr() if w16 is not None else None, t, dim, float(f32[0]) if f32 is not None else 0.0,
        float(f16[0]) if f16 is not None else 0.0, _stream(x)))
    return y32, y16


def situ(gate_up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    """SiTU-GLU of FP16 [rows, 2 * inter] = [gate | up] -> FP16 [rows, inter]."""
    _expect(gate_up, "gate_up", torch.float16)
    gate_up = gate_up.contiguous()
    rows, two = gate_up.shape
    out = torch.empty(rows, two // 2, dtype=torch.float16, device=gate_up.device)
    check("inkling_situ", lib().seventy_inkling_situ(out.data_ptr(), gate_up.data_ptr(), rows, two // 2, gate_cap,
                                                     up_cap, _stream(gate_up)))
    return out


def message_gates(x: torch.Tensor, m: torch.Tensor, down: torch.Tensor, fg: torch.Tensor, weight: torch.Tensor,
                  eps: float) -> torch.Tensor:
    """G message gates at once: x and m FP32 [G, T, H] (views with unit stride rows), down FP32 [G, R, 2H], fg FP32
    [G, 2H, R] (the forget rows, then the gain rows), weight FP32 [G, H]: FP16 [G, T, H] = rms(y) * weight[g] with
    y = (1 - tanh(F u)) x + tanh(G u) m, u = down [rms(x); rms(m)]."""
    _expect(x, "x", torch.float32)
    _expect(m, "m", torch.float32)
    g, t, dim = x.shape
    if x.stride(2) != 1 or m.stride(2) != 1:
        raise ValueError("message_gates: x and m need rows of unit stride")
    z = torch.empty(g, t, 2 * dim, dtype=torch.float32, device=x.device)
    check("inkling_gate_prep", lib().seventy_inkling_gate_prep(
        z.data_ptr(), x.data_ptr(), x.stride(1), x.stride(0), m.data_ptr(), m.stride(1), m.stride(0), g, t, dim, eps,
        _stream(x)))
    u = torch.bmm(z, down.transpose(1, 2))
    gates = torch.bmm(u, fg.transpose(1, 2))
    out = torch.empty(g, t, dim, dtype=torch.float16, device=x.device)
    weight = weight.contiguous()
    check("inkling_gate_out", lib().seventy_inkling_gate_out(
        out.data_ptr(), dim, t * dim, gates.data_ptr(), x.data_ptr(), x.stride(1), x.stride(0), m.data_ptr(),
        m.stride(1), m.stride(0), weight.data_ptr(), weight.stride(0), g, t, dim, eps, _stream(x)))
    return out


FUSED_GATE_TOKENS = 16
"""Most tokens of a step for gates_fused (decode and verify steps)."""
ROW_INVARIANT_GATE_TOKENS = 64
"""Most tokens of a step for gates_fused in the row-invariant mode (kernels.ROW_INVARIANT; hidden sizes that take the
kernel's row path: a multiple of 8, at most 2,304): message_gates multiplies on cuBLAS, whose sums for a row depend on
the number of rows."""


def gates_fused(x: torch.Tensor, m: torch.Tensor, down: torch.Tensor, fg: torch.Tensor, weight: torch.Tensor,
                eps: float) -> torch.Tensor:
    """message_gates with BF16 weights in two launches (seventy_inkling_gates_fused), for at most FUSED_GATE_TOKENS
    tokens (ROW_INVARIANT_GATE_TOKENS on the kernel's row path): x and m FP32 [G, T, H] (unit stride rows), down BF16
    [G, R, 2H], fg BF16 [G, 2, H, R] (forget, gain), weight FP32 [G, H]. FP16 [G, T, H]."""
    _expect(x, "x", torch.float32)
    _expect(m, "m", torch.float32)
    g, t, dim = x.shape
    rank = down.shape[1]
    if x.stride(2) != 1 or m.stride(2) != 1:
        raise ValueError("gates_fused: x and m need rows of unit stride")
    if down.dtype != torch.bfloat16 or fg.dtype != torch.bfloat16:
        raise ValueError("gates_fused: down and fg must be BF16")
    u = torch.empty(g, t, rank, dtype=torch.float32, device=x.device)
    y = torch.empty(g, t, dim, dtype=torch.float32, device=x.device)
    ssq = torch.empty(2, g, t, dtype=torch.float32, device=x.device)
    out = torch.empty(g, t, dim, dtype=torch.float16, device=x.device)
    weight = weight.contiguous()
    check("inkling_gates_fused", lib().seventy_inkling_gates_fused(
        out.data_ptr(), dim, t * dim, u.data_ptr(), y.data_ptr(), ssq.data_ptr(), down.contiguous().data_ptr(),
        fg.contiguous().data_ptr(), x.data_ptr(), x.stride(1), x.stride(0), m.data_ptr(), m.stride(1), m.stride(0),
        weight.data_ptr(), weight.stride(0), g, t, dim, rank, eps, _stream(x)))
    return out
