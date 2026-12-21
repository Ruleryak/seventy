"""Element-wise parts of a pre-norm ViT block in one launch each (csrc/vit_fused.cu), with their PyTorch references:
the residual adds with the LayerNorm that follows them, and the rotary embedding of q and k with the move of q, k, v
to head-major tensors. The Inkling 2 vision tower (seventy/model/inkling_vision.py) uses them; tests/test_vit_fused.py
compares them with the references."""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from ._lib import available, check, lib
from .kernels import _expect, _stream

MAX_DIM = 2048
"""The widest row that residual_ln takes."""


def fits(x: torch.Tensor) -> bool:
    """Whether the kernels take the FP32 residual rows x [rows, dim] (CUDA, dim at most MAX_DIM, library present)."""
    return x.is_cuda and x.dtype == torch.float32 and x.shape[-1] <= MAX_DIM and available()


def enabled(x: torch.Tensor) -> bool:
    """Whether a vision tower runs its blocks on these kernels: fits(x), unless SEVENTY_VISION_FUSED=0 (the separate
    PyTorch operations, for A/B runs)."""
    return os.environ.get("SEVENTY_VISION_FUSED", "1") != "0" and fits(x)


def residual_ln_reference(x: torch.Tensor, y: torch.Tensor | None, bias: torch.Tensor | None,
                          norm: tuple[torch.Tensor, torch.Tensor] | None, eps: float) -> torch.Tensor | None:
    """x += y; x += bias (each when given, in place); then LayerNorm(x) in FP16 when norm (weight, bias) is given."""
    if y is not None:
        x += y
    if bias is not None:
        x += bias
    if norm is None:
        return None
    return F.layer_norm(x, (x.shape[-1],), norm[0], norm[1], eps).half()


def residual_ln(x: torch.Tensor, y: torch.Tensor | None, bias: torch.Tensor | None,
                norm: tuple[torch.Tensor, torch.Tensor] | None, eps: float) -> torch.Tensor | None:
    """residual_ln_reference in one launch: x FP32 [rows, dim] (rows contiguous), y FP32 [rows, dim] or None, bias,
    norm weight and norm bias FP32 [dim]. Returns the FP16 LayerNorm rows, or None without norm."""
    _expect(x, "x", torch.float32)
    rows, dim = x.shape
    if x.stride(1) != 1 or (y is not None and (y.shape != x.shape or y.stride(1) != 1 or y.dtype != torch.float32)):
        raise ValueError("residual_ln takes FP32 rows with contiguous columns")
    for t, name in ((bias, "bias"), *(((norm[0], "weight"), (norm[1], "beta")) if norm is not None else ())):
        if t is not None:
            _expect(t, name, torch.float32)
    out = torch.empty(rows, dim, dtype=torch.float16, device=x.device) if norm is not None else None
    if not rows:
        return out
    check("vit_residual_ln", lib().seventy_vit_residual_ln(
        x.data_ptr(), x.stride(0), None if y is None else y.data_ptr(), 0 if y is None else y.stride(0),
        None if bias is None else bias.data_ptr(), None if norm is None else norm[0].data_ptr(),
        None if norm is None else norm[1].data_ptr(), None if out is None else out.data_ptr(), dim, rows, dim, eps,
        _stream(x)))
    return out


def rope_qkv_reference(qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, q: torch.Tensor, k: torch.Tensor,
                       v: torch.Tensor, start: int) -> None:
    """qkv FP16 [rows, 3, heads, dim] to q, k, v [1, heads, n, dim] rows start .. start + rows, the rotary embedding
    (pair halves) on q and k with cos, sin FP32 [rows, dim]."""

    def rotate(x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        half = xf.shape[-1] // 2
        rot = torch.cat([-xf[..., half:], xf[..., :half]], dim=-1)
        return (xf * cos[:, None] + rot * sin[:, None]).half()

    rows = qkv.shape[0]
    q[0, :, start : start + rows] = rotate(qkv[:, 0]).transpose(0, 1)
    k[0, :, start : start + rows] = rotate(qkv[:, 1]).transpose(0, 1)
    v[0, :, start : start + rows] = qkv[:, 2].transpose(0, 1)


def rope_qkv(qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, q: torch.Tensor, k: torch.Tensor,
             v: torch.Tensor, start: int) -> None:
    """rope_qkv_reference in one launch, the same bits: qkv FP16 [rows, 3, heads, dim] (rows of 3 * heads * dim
    contiguous values), cos and sin FP32 [rows, dim] (contiguous columns), q, k, v contiguous [1, heads, n, dim]."""
    _expect(qkv, "qkv", torch.float16)
    rows, three, heads, dim = qkv.shape
    n = q.shape[-2]
    if three != 3 or qkv.stride(1) != heads * dim or qkv.stride(2) != dim or qkv.stride(3) != 1:
        raise ValueError("qkv must be rows of [3, heads, dim] contiguous values")
    for t, name in ((q, "q"), (k, "k"), (v, "v")):
        _expect(t, name, torch.float16)
        if t.shape[-3:] != (heads, n, dim) or not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous [1, heads, n, dim]")
    for t, name in ((cos, "cos"), (sin, "sin")):
        _expect(t, name, torch.float32)
        if t.shape != (rows, dim) or t.stride(1) != 1 or t.stride(0) != cos.stride(0):
            raise ValueError(f"{name} must be [rows, dim] with contiguous columns")
    if not rows:
        return
    check("vit_rope_qkv", lib().seventy_vit_rope_qkv(
        q.data_ptr(), k.data_ptr(), v.data_ptr(), qkv.data_ptr(), qkv.stride(0), cos.data_ptr(), sin.data_ptr(),
        cos.stride(0), rows, heads, dim, n, start, _stream(qkv)))
