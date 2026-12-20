"""LayerNorm of FP16 rows on the GPU (csrc/layer_norm.cu), with its PyTorch reference: FP32 math, biased variance,
FP16 output, in one launch (PyTorch's layer_norm of a few rows takes about 3 launches and 20 us on a V100)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ._lib import check, lib
from .kernels import _expect, _stream


def layer_norm_reference(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    """layer_norm in PyTorch: FP32 math, the output in the dtype of x."""
    return F.layer_norm(x.float(), (x.shape[-1],), weight.float(), bias.float(), eps).to(x.dtype)


def layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    """(x - mean) / sqrt(var + eps) * weight + bias over the last dimension of x FP16 [rows, dim] (contiguous),
    weight and bias FP32 [dim]: FP16 [rows, dim]."""
    _expect(x, "x", torch.float16)
    _expect(weight, "weight", torch.float32)
    _expect(bias, "bias", torch.float32)
    if x.dim() != 2:
        raise ValueError("layer_norm takes x [rows, dim]")
    rows, dim = x.shape
    out = torch.empty(rows, dim, dtype=torch.float16, device=x.device)
    if not rows:
        return out
    check("layer_norm", lib().seventy_layer_norm(out.data_ptr(), dim, x.data_ptr(), x.stride(0), weight.data_ptr(),
                                                 bias.data_ptr(), rows, dim, eps, _stream(x)))
    return out
