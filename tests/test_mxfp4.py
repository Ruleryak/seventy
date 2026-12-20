"""The MXFP4 format (seventy/mxfp4.py): the repack into NVFP4 with a power-of-two alpha per row is exact for
groups within 17 exponents of their row's largest and flushes the others to zero; GGUF MXFP4 blocks convert to the
same codes and scale bytes as Mistral's packed experts."""

import pytest
import torch

from seventy import mxfp4, nvfp4


def test_repack_is_exact_within_the_window_and_flushes_below_it():
    g = torch.Generator().manual_seed(0)
    packed = torch.randint(0, 256, (5, 3, 64), dtype=torch.uint8, generator=g)
    scales = torch.randint(110, 120, (5, 3, 4), dtype=torch.uint8, generator=g)
    scales[0, 0] = torch.tensor([100, 117, 110, 105])
    scales[1, 2] = torch.tensor([90, 123, 106, 122])
    w = mxfp4.Mxfp4Weight(packed, scales)
    exact = mxfp4.dequantize(w)
    e4m3, alpha = mxfp4.nvfp4_scales(scales)
    for e in range(5):
        nv = nvfp4.Nvfp4Weight(packed[e], e4m3[e], 1.0)
        got = nvfp4.dequantize(nv, torch.float32) * alpha[e][:, None]
        want = exact[e].clone()
        if e == 1:
            want[2, :32] = 0.0
        assert torch.equal(got, want)
    assert mxfp4.flushed_groups(scales).sum().item() == 1
    with pytest.raises(ValueError):
        mxfp4.nvfp4_scales(scales, flush=False)


def test_ggml_blocks_convert_to_the_packed_codes():
    g = torch.Generator().manual_seed(1)
    packed = torch.randint(0, 256, (2, 4, 48), dtype=torch.uint8, generator=g)
    scales = torch.randint(100, 130, (2, 4, 3), dtype=torch.uint8, generator=g)
    elems = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(2, 4, 3, 32)
    q = elems[..., :16] | (elems[..., 16:] << 4)
    blocks = torch.cat((scales[..., None], q), dim=-1).reshape(2, 4, 3 * 17)
    w = mxfp4.from_ggml(blocks)
    assert torch.equal(w.packed, packed) and torch.equal(w.scales, scales)
