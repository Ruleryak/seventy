"""kernels.embed_rows (csrc/embed_rows.cu): the gather of embedding rows for token ids, with the vocabulary shard's
mask, against the PyTorch steps of Qwen35TextModel.embed_tokens, bit for bit."""

import pytest
import torch

from seventy.ops import kernels_available

pytestmark = pytest.mark.gpu
if not kernels_available():
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and the kernel library")]


@pytest.mark.parametrize("tokens", [1, 4, 37, 300])
@pytest.mark.parametrize("v0,v1", [(0, 1000), (1000, 2000), (3000, 4000)])
def test_embed_rows_equal_the_masked_gather(tokens, v0, v1):
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(tokens + v0)
    table = (torch.randn(v1 - v0, 3072, generator=g) * 0.05).half().cuda()
    table[3, :8] = torch.tensor([-0.0, 0.0, -1.0, 1.0, -65504.0, 65504.0, 6e-8, -6e-8]).half()
    ids = torch.randint(0, 4000, (tokens,), generator=g).cuda()
    ids[0] = v0 + 3
    inside = (ids >= v0) & (ids < v1)
    want = table[(ids - v0).clamp(0, v1 - v0 - 1)] * inside[:, None].to(torch.float16)
    got = kernels.embed_rows(ids, table, v0, v1)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


def test_embed_rows_whole_vocabulary_is_a_gather():
    from seventy.ops import kernels

    table = torch.randn(500, 64).half().cuda()
    ids = torch.tensor([0, 499, 7, 7], device="cuda")
    assert torch.equal(kernels.embed_rows(ids, table).view(torch.int16), table[ids].view(torch.int16))
    assert kernels.embed_rows(ids[:0], table).shape == (0, 64)
