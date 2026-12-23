"""The MXFP4 format (seventy/mxfp4.py): the repack into NVFP4 with a power-of-two alpha per row keeps every value
(rows within 17 exponents, groups of zeros not counted) and refuses a row that has no NVFP4 form, so no value is ever
changed; GGUF MXFP4 blocks convert to the same codes and scale bytes as Mistral's packed experts."""

import pytest
import torch

from seventy import mxfp4, nvfp4


def _nvfp4_values(w: mxfp4.Mxfp4Weight) -> torch.Tensor:
    """The FP32 values of the NVFP4 form of w [experts, n, k]."""
    e4m3, alpha = mxfp4.nvfp4_scales(w.scales, w.packed)
    return torch.stack([nvfp4.dequantize(nvfp4.Nvfp4Weight(w.packed[e], e4m3[e], 1.0), torch.float32)
                        * alpha[e][:, None] for e in range(w.packed.shape[0])])


def _random(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(0, 256, (5, 3, 64), dtype=torch.uint8, generator=g),
            torch.randint(110, 120, (5, 3, 4), dtype=torch.uint8, generator=g))


def test_repack_keeps_every_value_of_rows_within_the_window():
    packed, scales = _random(0)
    scales[0, 0] = torch.tensor([100, 117, 110, 105])
    scales[1, 2] = torch.tensor([106, 123, 106, 122])
    w = mxfp4.Mxfp4Weight(packed, scales)
    assert mxfp4.fits_nvfp4(scales, packed) and mxfp4.fits_nvfp4(scales)
    assert int(mxfp4.row_exponent_span(scales, packed).max()) == 17
    assert torch.equal(_nvfp4_values(w), mxfp4.dequantize(w))
    nv, alpha = mxfp4.to_nvfp4(mxfp4.Mxfp4Weight(packed[1], scales[1]))
    assert torch.equal(nvfp4.dequantize(nv, torch.float32) * alpha[:, None], mxfp4.dequantize(w)[1])


@pytest.mark.parametrize("low", [105, 90, 0])
def test_a_row_wider_than_the_window_has_no_nvfp4_form_and_no_value_becomes_zero(low):
    """A group with values more than 17 exponents below its row's largest: the repack raises ValueError (seventy
    2.0.1 gave the group the scale 0, which made its 32 values zero)."""
    packed, scales = _random(0)
    scales[1, 2] = torch.tensor([low, 123, 106, 122])
    packed[1, 2, :16] = 0x21
    w = mxfp4.Mxfp4Weight(packed, scales)
    assert float(mxfp4.dequantize(w)[1, 2, :32].abs().min()) > 0.0
    assert not mxfp4.fits_nvfp4(scales, packed) and not mxfp4.fits_nvfp4(scales)
    with pytest.raises(ValueError, match="no NVFP4 form"):
        mxfp4.nvfp4_scales(scales, packed)
    with pytest.raises(ValueError, match="no NVFP4 form"):
        mxfp4.nvfp4_scales(scales)
    with pytest.raises(ValueError, match="no NVFP4 form"):
        mxfp4.to_nvfp4(mxfp4.Mxfp4Weight(packed[1], scales[1]))
    assert not hasattr(mxfp4, "flushed_groups")


@pytest.mark.parametrize("low", [90, 0, 200])
def test_groups_of_zeros_take_any_scale(low):
    """A group whose 32 codes are +0 or -0 holds zeros with every scale byte: it does not count for the window, and
    the NVFP4 form (scale 0 for the group) keeps the row's values."""
    packed, scales = _random(3)
    scales[1, 2] = torch.tensor([low, 123, 106, 122])
    packed[1, 2, :16] = torch.tensor([0x00, 0x08, 0x80, 0x88] * 4, dtype=torch.uint8)
    w = mxfp4.Mxfp4Weight(packed, scales)
    assert not mxfp4.fits_nvfp4(scales) and mxfp4.fits_nvfp4(scales, packed)
    assert torch.equal(_nvfp4_values(w), mxfp4.dequantize(w))
    rows = torch.zeros(2, 64, dtype=torch.uint8), torch.tensor([[3, 250, 7, 9], [0, 0, 0, 0]], dtype=torch.uint8)
    zero = mxfp4.Mxfp4Weight(rows[0][None], rows[1][None])
    assert mxfp4.fits_nvfp4(rows[1], rows[0]) and float(_nvfp4_values(zero).abs().max()) == 0.0


def test_a_row_whose_alpha_is_not_a_normal_fp32_number_has_no_nvfp4_form():
    packed, scales = _random(4)
    scales[2, 1] = torch.tensor([3, 5, 8, 2])
    assert not mxfp4.fits_nvfp4(scales, packed)
    with pytest.raises(ValueError, match="no NVFP4 form"):
        mxfp4.nvfp4_scales(scales, packed)
    scales[2, 1] = torch.tensor([9, 12, 20, 26])
    w = mxfp4.Mxfp4Weight(packed, scales)
    assert mxfp4.fits_nvfp4(scales, packed) and torch.equal(_nvfp4_values(w), mxfp4.dequantize(w))


def test_the_nan_scale_byte_is_refused():
    packed, scales = _random(5)
    scales[0, 0, 0] = 255
    with pytest.raises(ValueError, match="NaN"):
        mxfp4.nvfp4_scales(scales, packed)


def test_ggml_blocks_convert_to_the_packed_codes():
    g = torch.Generator().manual_seed(1)
    packed = torch.randint(0, 256, (2, 4, 48), dtype=torch.uint8, generator=g)
    scales = torch.randint(100, 130, (2, 4, 3), dtype=torch.uint8, generator=g)
    elems = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(2, 4, 3, 32)
    q = elems[..., :16] | (elems[..., 16:] << 4)
    blocks = torch.cat((scales[..., None], q), dim=-1).reshape(2, 4, 3 * 17)
    w = mxfp4.from_ggml(blocks)
    assert torch.equal(w.packed, packed) and torch.equal(w.scales, scales)
