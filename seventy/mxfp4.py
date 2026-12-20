"""The MXFP4 weight format (OCP Microscaling FP4), as Mistral's packed routed experts store it.

A weight W with n output rows and k input columns is stored as:

- packed: uint8 [n, k / 2]. Two E2M1 values per byte; the even column is in the low nibble (the code order of
  seventy.nvfp4).
- scales: uint8 [n, k / 32]. One UE8M0 scale per group of 32 columns: the biased exponent E, scale 2^(E - 127).
  The byte 255 is NaN.

W[i, j] = e2m1(packed, i, j) * 2^(scales[i, j // 32] - 127)

to_nvfp4 repacks an MXFP4 weight into an NVFP4 weight with a power-of-two scale per row (alpha), with no rounding:
each group of 32 becomes two groups of 16 with the same E4M3 scale. E4M3 holds the powers of two 2^-9 to 2^8, so the
repack is exact for the groups within 17 exponents of their row's largest. Groups further below (a few rows of
Nano's experts with dead hidden units) become zero: their values are 2^-18 of the row's largest or less. The kernels
of seventy.nvfp4 then read the weight.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .nvfp4 import E2M1_VALUES, Nvfp4Weight

GROUP = 32
E4M3_POW2_MIN = -9
E4M3_POW2_MAX = 8
E4M3_POW2_SPAN = E4M3_POW2_MAX - E4M3_POW2_MIN


@dataclass
class Mxfp4Weight:
    """An MXFP4 weight: packed E2M1 codes uint8 [..., n, k / 2] and UE8M0 scale bytes uint8 [..., n, k / 32] (leading
    dimensions: stacked experts)."""

    packed: torch.Tensor
    scales: torch.Tensor

    def __post_init__(self):
        *lead, n, half_k = self.packed.shape
        if self.packed.dtype != torch.uint8 or self.scales.dtype != torch.uint8:
            raise ValueError("packed values and scales must be uint8 tensors")
        if (2 * half_k) % GROUP or tuple(self.scales.shape) != (*lead, n, 2 * half_k // GROUP):
            raise ValueError(f"scales {tuple(self.scales.shape)} do not match packed values {tuple(self.packed.shape)}")

    @property
    def shape(self) -> tuple[int, int]:
        return self.packed.shape[-2], 2 * self.packed.shape[-1]


def unpack(packed: torch.Tensor) -> torch.Tensor:
    """E2M1 values of packed codes uint8 [..., k / 2] as FP32 [..., k]."""
    table = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=packed.device)
    codes = torch.stack(((packed & 0x0F).long(), (packed >> 4).long()), dim=-1)
    return table[codes].reshape(*packed.shape[:-1], 2 * packed.shape[-1])


def scale_values(scales: torch.Tensor) -> torch.Tensor:
    """UE8M0 scale bytes as FP32 powers of two (the byte 0 gives 2^-127, a subnormal FP32 number)."""
    return torch.exp2(scales.float() - 127.0)


def dequantize(w: Mxfp4Weight, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """The dense weight [..., n, k] in dtype. The products are exact in FP32; the rounding to dtype comes last."""
    if bool((w.scales == 255).any()):
        raise ValueError("MXFP4 scale byte 255 (NaN)")
    values = unpack(w.packed)
    shape = values.shape
    grouped = values.view(*shape[:-1], shape[-1] // GROUP, GROUP) * scale_values(w.scales)[..., None]
    return grouped.view(shape).to(dtype)


def row_exponent_span(scales: torch.Tensor) -> torch.Tensor:
    """For each row of scale bytes uint8 [..., n, k / 32]: the largest minus the smallest exponent (int32)."""
    s = scales.to(torch.int32)
    return s.amax(dim=-1) - s.amin(dim=-1)


def flushed_groups(scales: torch.Tensor) -> torch.Tensor:
    """Per row of scale bytes uint8 [..., n, k / 32]: the groups more than 17 exponents below the row's largest
    (int64 count), which nvfp4_scales flushes to zero."""
    s = scales.to(torch.int32)
    return (s < s.amax(dim=-1, keepdim=True) - E4M3_POW2_SPAN).sum(dim=-1)


def nvfp4_scales(scales: torch.Tensor, flush: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """The NVFP4 scales of MXFP4 scale bytes uint8 [..., n, k / 32], on their device: (E4M3 bytes uint8
    [..., n, k / 16], alpha FP32 [..., n]) with W = e2m1 * e4m3 * alpha. For a row with largest exponent E, each
    group's E4M3 scale is 2^(E_group - E + 8) and alpha is 2^(E - 127 - 8): exact for the groups within 17 exponents
    of E (the E4M3 powers of two 2^-9 .. 2^8). Groups further below get the scale 0 (flush): their values are at
    most 2^-18 of the row's largest. flush=False raises ValueError for such rows instead. The byte 255 (NaN)
    raises ValueError."""
    if bool((scales == 255).any()):
        raise ValueError("MXFP4 scale byte 255 (NaN)")
    if not flush:
        span = row_exponent_span(scales)
        if bool((span > E4M3_POW2_SPAN).any()):
            raise ValueError(f"MXFP4 rows span up to {int(span.max())} exponents; E4M3 holds {E4M3_POW2_SPAN + 1}")
    s = scales.to(torch.int32)
    top = s.amax(dim=-1, keepdim=True)
    rel = s - top + E4M3_POW2_MAX
    normal = (rel + 7).clamp(min=0) << 3
    subnormal = torch.bitwise_left_shift(torch.ones_like(rel), (rel - E4M3_POW2_MIN).clamp(min=0, max=2))
    e4m3 = torch.where(rel >= -6, normal, torch.where(rel >= E4M3_POW2_MIN, subnormal, torch.zeros_like(rel)))
    e4m3 = e4m3.to(torch.uint8).repeat_interleave(2, dim=-1)
    alpha = torch.exp2((top.squeeze(-1) - 127 - E4M3_POW2_MAX).double()).float()
    return e4m3.contiguous(), alpha


def to_nvfp4(w: Mxfp4Weight, flush: bool = True) -> tuple[Nvfp4Weight, torch.Tensor]:
    """The NVFP4 form of w (nvfp4_scales): (an Nvfp4Weight with global scale 1 and the same codes, alpha FP32 [n]),
    so that W[i, j] = nvfp4.dequantize(...)[i, j] * alpha[i] (exact, except flushed groups)."""
    e4m3, alpha = nvfp4_scales(w.scales, flush)
    return Nvfp4Weight(packed=w.packed.contiguous(), scales=e4m3, global_scale=1.0), alpha


GGML_BLOCK_BYTES = 17


def from_ggml(blocks: torch.Tensor) -> Mxfp4Weight:
    """The MXFP4 weight of GGUF MXFP4 rows (ggml block_mxfp4, uint8 [..., n, k / 32 * 17]): per group, one E8M0
    scale byte, then 16 bytes where byte j holds element j (low nibble) and element j + 16 (high nibble). The codes
    and the scale bytes stay as they are (ggml reads the codes as doubled values and the scale halved: the same
    numbers), only the nibble order changes. Inverse of llama.cpp's converter (convert_hf_to_gguf.py,
    repack_mxfp4_blocks, MIT License). Leading dimensions (experts) are kept: packed uint8 [..., n, k / 2], scales
    [..., n, k / 32]."""
    lead = blocks.shape[:-1]
    if blocks.shape[-1] % GGML_BLOCK_BYTES:
        raise ValueError(f"GGUF MXFP4 rows of {blocks.shape[-1]} bytes are not whole blocks of 17")
    b = blocks.reshape(*lead, -1, GGML_BLOCK_BYTES)
    scales = b[..., 0].contiguous()
    q = b[..., 1:]
    elems = torch.cat((q & 0x0F, q >> 4), dim=-1)
    packed = elems[..., 0::2] | (elems[..., 1::2] << 4)
    groups = b.shape[-2]
    return Mxfp4Weight(packed=packed.reshape(*lead, groups * 16).contiguous(), scales=scales)


def quantize(weight: torch.Tensor) -> Mxfp4Weight:
    """Round a dense weight [n, k] to MXFP4 (OCP rule: the group scale is 2^(floor(log2(max |w|)) - 2), codes by
    round to nearest, ties to the even code). Used to make test data."""
    n, k = weight.shape
    if k % GROUP:
        raise ValueError(f"k = {k} is not a multiple of {GROUP}")
    w = weight.float().view(n, k // GROUP, GROUP)
    amax = w.abs().amax(-1)
    e = torch.where(amax > 0, torch.floor(torch.log2(amax.clamp(min=2.0**-126))) - 2, torch.full_like(amax, -127.0))
    e = e.clamp(-127, 127)
    scaled = w / torch.exp2(e)[..., None]
    mags = torch.tensor(E2M1_VALUES[:8], dtype=torch.float32, device=weight.device)
    dist = (scaled.abs().clamp(max=6.0).unsqueeze(-1) - mags).abs()
    best = dist.min(-1, keepdim=True).values
    ties = dist == best
    even = ties & (torch.arange(8, device=weight.device) % 2 == 0)
    code = torch.where(even.any(-1), even.int().argmax(-1), ties.int().argmax(-1))
    code = code | torch.where(scaled < 0, 8, 0)
    code = code.to(torch.uint8).view(n, k)
    packed = code[:, 0::2] | (code[:, 1::2] << 4)
    return Mxfp4Weight(packed=packed.contiguous(), scales=(e + 127).to(torch.uint8).contiguous())
