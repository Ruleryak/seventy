"""kernels.top_merge (csrc/top_merge.cu): the top k of the vocabulary shards' candidates after their all-gather,
against the concatenation and kernels.topk that head_top used before (values, ids and argmax, bit for bit)."""

import pytest
import torch

from seventy.ops import kernels_available

pytestmark = pytest.mark.gpu
if not kernels_available():
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and the kernel library")]


@pytest.mark.parametrize("size,rows,k", [(2, 1, 1), (4, 1, 1), (4, 8, 1), (3, 5, 4), (4, 32, 16), (4, 2, 64)])
def test_top_merge_equals_concatenation_and_topk(size, rows, k):
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(size * 100 + rows * 10 + k)
    shard = 1000
    logits = torch.randn(size, rows, shard, generator=g).cuda()
    logits[:, :, :7] = 3.0
    logits[0, 0, 7] = -0.0
    logits[1 % size, 0, 7] = 0.0
    parts = []
    for s in range(size):
        v, i = kernels.topk(logits[s].contiguous(), k, id_offset=s * shard)
        parts.append(torch.cat((v, i.view(torch.float32)), dim=-1))
    gathered = torch.stack(parts)
    vals = torch.cat([p[:, :k] for p in parts], dim=-1)
    ids = torch.cat([p[:, k:].view(torch.int32) for p in parts], dim=-1)
    want_v, want_i = kernels.topk(vals, k, ids=ids)
    argmax, got_v, got_i = kernels.top_merge(gathered, k)
    assert torch.equal(got_v.view(torch.int32), want_v.view(torch.int32))
    assert torch.equal(got_i, want_i.long())
    assert torch.equal(argmax, want_i[:, 0].long())
