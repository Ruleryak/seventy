"""The operations the models use. CUDA tensors run our kernels where one exists; CPU tensors and operations
without a kernel yet run the PyTorch reference in reference.py."""

from __future__ import annotations

import torch

from .. import fallbacks
from ..nvfp4 import Nvfp4Weight
from . import kernels, reference
from ._lib import KernelError
from ._lib import available as kernels_available
from .reference import (
    apply_rotary,
    causal_conv1d,
    gated_delta_rule,
    gated_rms_norm,
    gdn_gates,
    kv_slots,
    paged_attention,
    rotary_cos_sin,
    sigmoid_gate,
    write_kv,
)

__all__ = [
    "KernelError",
    "apply_rotary",
    "causal_conv1d",
    "gated_delta_rule",
    "gated_rms_norm",
    "gdn_gates",
    "kernels_available",
    "kv_slots",
    "nvfp4_dequantize",
    "paged_attention",
    "rms_norm",
    "rotary_cos_sin",
    "sigmoid_gate",
    "silu_mul",
    "vocab_chunk_sums",
    "write_kv",
]


NORM_HOOK = None
"""The LoRA runtime of the step that runs now when one of its adapters holds whole copies of norms
(seventy.lora_runtime.LoraRuntime.norm; set by its run context), else None."""


def rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, residual: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """RMS norm of the last dimension. With a residual, the norm is of x + residual, which is also returned. In a
    LoRA step whose adapters hold a whole copy of this norm (NORM_HOOK), the rows of their requests take the copy
    (norm_copies)."""
    if x.is_cuda:
        out = kernels.rms_norm(x, weight, eps, residual)
        if NORM_HOOK is not None:
            norm_copies(weight, out[0], x if residual is None else out[1], eps)
        return out
    return reference.rms_norm(x, weight, eps, residual)


def norm_copies(weight: torch.Tensor, out: torch.Tensor, s: torch.Tensor, eps: float) -> None:
    """In a LoRA step whose adapters hold whole copies of the RMS norm of weight (NORM_HOOK), the rows of their
    requests in out (the norm of s, FP16 [rows, dim]) become the norm of s with the copy (LoraRuntime.norm). Nothing
    otherwise."""
    if NORM_HOOK is not None:
        NORM_HOOK.norm(weight, out, lambda rows, w: kernels.rms_norm(s.index_select(0, rows), w, eps)[0])


def nvfp4_dequantize(w: Nvfp4Weight) -> torch.Tensor:
    if w.packed.is_cuda:
        return kernels.nvfp4_dequantize(w)
    return reference.nvfp4_dequantize(w)


def silu_mul(gate_up: torch.Tensor) -> torch.Tensor:
    """silu(gate) * up, where gate_up holds [gate | up] along the last dimension. FP16 CUDA tensors of any shape take
    the kernel (kernels.silu_mul, which takes an even number of gate values); an odd number takes PyTorch operations
    and is reported (seventy.fallbacks). Without the kernel library, PyTorch operations."""
    if gate_up.is_cuda and gate_up.dtype == torch.float16 and kernels_available():
        width = gate_up.shape[-1]
        if width % 4 == 0:
            out = kernels.silu_mul(gate_up.reshape(-1, width).contiguous())
            return out.reshape(*gate_up.shape[:-1], width // 2)
        fallbacks.report(f"SwiGLU layers of {width // 2} gate values (an odd number; the kernel takes even numbers) "
                         "use PyTorch operations, which are slower")
    return reference.silu_mul(gate_up)


def vocab_chunk_sums(x: torch.Tensor, top: torch.Tensor, temp: torch.Tensor, min_p: torch.Tensor,
                     chunk: int) -> torch.Tensor:
    """Per chunk of each row of FP32 logits x [rows, n]: the sum of exp((x - top) / temp) over the elements where
    that value is at least min_p (the min_p filter relative to the row's largest logit top); zeros for rows with
    temp <= 0. [rows, ceil(n / chunk)]."""
    if x.is_cuda:
        return kernels.vocab_chunk_sums(x, top, temp, min_p, chunk)
    return reference.vocab_chunk_sums(x, top, temp, min_p, chunk)
