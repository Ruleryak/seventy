"""The MXFP4 weight format (OCP Microscaling FP4), as Mistral's packed routed experts store it.

A weight W with n output rows and k input columns is stored as:

- packed: uint8 [n, k / 2]. Two E2M1 values per byte; the even column is in the low nibble (the code order of
  seventy.nvfp4).
- scales: uint8 [n, k / 32]. One UE8M0 scale per group of 32 columns: the biased exponent E, scale 2^(E - 127).
  The byte 255 is NaN.

W[i, j] = e2m1(packed, i, j) * 2^(scales[i, j // 32] - 127)

to_nvfp4 repacks an MXFP4 weight into an NVFP4 weight with a power-of-two scale per row (alpha), with no rounding:
each group of 32 becomes two groups of 16 with the same E4M3 scale, and the kernels of seventy.nvfp4 then read the
weight. E4M3 holds the powers of two 2^-9 to 2^8, so a row has an NVFP4 form only when all its groups with a value
other than zero are within 17 exponents of the largest of them (fits_nvfp4). A weight with a wider row has no NVFP4
form: the repack raises ValueError and changes no value. Such a weight stays in its MXFP4 blocks
(seventy.model.latent_moe keeps the layer's experts on the exact GGUF kernel, which applies each E8M0 scale in FP32).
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


def live_groups(packed: torch.Tensor) -> torch.Tensor:
    """For packed codes uint8 [..., n, k / 2]: bool [..., n, k / 32], the groups with a value other than zero (the
    codes 0 and 8 are +0 and -0). The scale of a group of zeros changes no value."""
    nonzero = (packed & 0x77) != 0
    return nonzero.view(*packed.shape[:-1], packed.shape[-1] // (GROUP // 2), GROUP // 2).any(dim=-1)


def row_exponent_span(scales: torch.Tensor, packed: torch.Tensor | None = None) -> torch.Tensor:
    """For each row of scale bytes uint8 [..., n, k / 32]: the largest minus the smallest exponent (int32); with
    packed (the row's codes), of the groups that hold a value other than zero (0 for a row of zeros)."""
    s = scales.to(torch.int32)
    if packed is None:
        return s.amax(dim=-1) - s.amin(dim=-1)
    live = live_groups(packed)
    top = torch.where(live, s, torch.full_like(s, -1)).amax(dim=-1)
    low = torch.where(live, s, torch.full_like(s, 256)).amin(dim=-1)
    return (top - low).clamp(min=0)


ALPHA_MIN_TOP = E4M3_POW2_MAX + 1
"""The smallest row maximum of scale bytes whose alpha 2^(E - 127 - 8) is a normal FP32 number."""
ZERO_ROW_TOP = 127
"""The scale byte that stands for the largest exponent of a row of zeros (alpha 2^-8)."""


def _row_top(scales: torch.Tensor, packed: torch.Tensor | None) -> torch.Tensor:
    """The largest scale byte (int32 [..., n]) of each row's groups with a value other than zero (all groups without
    packed); ZERO_ROW_TOP for a row of zeros."""
    s = scales.to(torch.int32)
    if packed is None:
        return s.amax(dim=-1)
    top = torch.where(live_groups(packed), s, torch.full_like(s, -1)).amax(dim=-1)
    return torch.where(top < 0, torch.full_like(top, ZERO_ROW_TOP), top)


def fits_nvfp4(scales: torch.Tensor, packed: torch.Tensor | None = None) -> bool:
    """Whether every row of scale bytes uint8 [..., n, k / 32] has an NVFP4 form (nvfp4_scales): no group more than
    17 exponents below its row's largest, and a largest byte of ALPHA_MIN_TOP or more (a normal FP32 alpha). With
    packed (the codes uint8 [..., n, k / 2]) the groups of zeros do not count: any scale holds them."""
    if not scales.numel():
        return True
    if int(row_exponent_span(scales, packed).max()) > E4M3_POW2_SPAN:
        return False
    return int(_row_top(scales, packed).min()) >= ALPHA_MIN_TOP


def nvfp4_scales(scales: torch.Tensor, packed: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The NVFP4 scales of MXFP4 scale bytes uint8 [..., n, k / 32], on their device: (E4M3 bytes uint8
    [..., n, k / 16], alpha FP32 [..., n]) with W = e2m1 * e4m3 * alpha, every value as stored. For a row with largest
    exponent E, each group's E4M3 scale is 2^(E_group - E + 8) and alpha is 2^(E - 127 - 8): the E4M3 powers of two
    2^-9 .. 2^8. With packed (the codes), E is the largest exponent of the groups with a value other than zero, and
    a group of zeros gets the scale 0 (its values stay zero). A row without such a form (fits_nvfp4) raises
    ValueError, as does the byte 255 (NaN)."""
    if bool((scales == 255).any()):
        raise ValueError("MXFP4 scale byte 255 (NaN)")
    if not fits_nvfp4(scales, packed):
        span = int(row_exponent_span(scales, packed).max())
        raise ValueError(f"MXFP4 rows span up to {span} exponents (E4M3 holds {E4M3_POW2_SPAN + 1}) or have a scale "
                         f"below 2^{ALPHA_MIN_TOP - 127}: no NVFP4 form")
    s = scales.to(torch.int32)
    top = _row_top(scales, packed).unsqueeze(-1)
    rel = s - top + E4M3_POW2_MAX
    normal = (rel + 7).clamp(min=0) << 3
    subnormal = torch.bitwise_left_shift(torch.ones_like(rel), (rel - E4M3_POW2_MIN).clamp(min=0, max=2))
    e4m3 = torch.where(rel >= -6, normal, subnormal)
    if packed is not None:
        e4m3 = torch.where(live_groups(packed), e4m3, torch.zeros_like(e4m3))
    e4m3 = e4m3.to(torch.uint8).repeat_interleave(2, dim=-1)
    alpha = torch.exp2((top.squeeze(-1) - 127 - E4M3_POW2_MAX).double()).float()
    return e4m3.contiguous(), alpha


def to_nvfp4(w: Mxfp4Weight) -> tuple[Nvfp4Weight, torch.Tensor]:
    """The NVFP4 form of w (nvfp4_scales): (an Nvfp4Weight with global scale 1 and the same codes, alpha FP32 [n]),
    so that W[i, j] = nvfp4.dequantize(...)[i, j] * alpha[i] with no rounding. ValueError when a row has no NVFP4
    form (fits_nvfp4)."""
    e4m3, alpha = nvfp4_scales(w.scales, w.packed)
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
