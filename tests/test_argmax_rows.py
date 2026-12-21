"""kernels.argmax_rows (csrc/argmax_rows.cu): the argmax of FP16 rows in one launch, against kernels.topk with k = 1 on
the FP32 copy (value and id, bit for bit) and an FP32 reference, and the draft head's head_top on it against the copy
and topk (Qwen35TextModel._draft_argmax, HEAD_ARGMAX)."""

import pytest
import torch

from seventy.ops import kernels_available

pytestmark = pytest.mark.gpu
if not kernels_available():
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and the kernel library")]


def _reference(x: torch.Tensor, id_offset: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The largest FP32 value of each row and the smallest id that holds it (+0 above -0)."""
    xf = x.float().cpu()
    keys = xf.view(torch.int32).long() & 0xFFFFFFFF
    keys = torch.where(keys >= 0x80000000, 0xFFFFFFFF - keys, keys | 0x80000000)
    best = keys.max(dim=1, keepdim=True).values
    ids = torch.where(keys == best, torch.arange(x.shape[1]), x.shape[1]).min(dim=1).values
    return xf.gather(1, ids[:, None])[:, 0], ids + id_offset


@pytest.mark.parametrize("rows,n,id_offset", [(1, 8, 0), (3, 1000, 5), (8, 65536, 196608), (64, 4096, 0),
                                              (2, 65544, 7), (5, 131072, 0)])
def test_argmax_rows_equals_topk_of_the_fp32_copy(rows, n, id_offset):
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(rows * 7 + n)
    x = (torch.randn(rows, n, generator=g) * 4).half()
    x[0, n // 3] = 30.0
    x[0, n // 2] = 30.0
    if rows > 1:
        x[1] = 0.0
        x[1, : n // 2] = -0.0
    if rows > 2:
        x[2] = float("-inf")
        x[2, n - 1] = -60000.0
    x = x.cuda()
    got = kernels.argmax_rows(x, id_offset)
    want_v, want_i = kernels.topk(x.float(), 1, id_offset=id_offset)
    assert torch.equal(got[:, 0].view(torch.int32), want_v[:, 0].view(torch.int32))
    assert torch.equal(got[:, 1].view(torch.int32), want_i[:, 0])
    ref_v, ref_i = _reference(x, id_offset)
    assert torch.equal(got[:, 0].cpu().view(torch.int32), ref_v.view(torch.int32))
    assert torch.equal(got[:, 1].cpu().view(torch.int32).long(), ref_i)


def test_argmax_rows_of_a_strided_view():
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(3)
    full = torch.randn(4, 1024, generator=g).half().cuda()
    x = full[:, :512]
    got = kernels.argmax_rows(x, 100)
    want_v, want_i = kernels.topk(x.float().contiguous(), 1, id_offset=100)
    assert torch.equal(got[:, 0], want_v[:, 0]) and torch.equal(got[:, 1].view(torch.int32), want_i[:, 0])


@pytest.mark.parametrize("rows", [1, 4, 64])
def test_draft_head_top_equals_copy_and_topk(monkeypatch, rows):
    """head_top of an NVFP4 draft head with k = 1 on one GPU: the argmax launch gives the argmax, value and id of the
    FP32 copy and topk."""
    from seventy import nvfp4
    from seventy.model import qwen3_5
    from seventy.parallel import SINGLE

    g = torch.Generator().manual_seed(rows)
    vocab, hidden = 4096, 256
    weight = nvfp4.pack_for_gemm([nvfp4.quantize((torch.randn(vocab, hidden, generator=g) * 0.05).cuda())])
    model = qwen3_5.Qwen35TextModel.__new__(qwen3_5.Qwen35TextModel)
    model.par, model.vocab_span = SINGLE, (0, vocab)
    x = torch.randn(rows, hidden, generator=g).half().cuda()
    outs = {}
    for on in (False, True):
        monkeypatch.setattr(qwen3_5, "HEAD_ARGMAX", on)
        outs[on] = model.head_top(x, 1, weight)
    assert torch.equal(outs[True][0], outs[False][0])
    assert torch.equal(outs[True][1].contiguous().view(torch.int32), outs[False][1].view(torch.int32))
    assert torch.equal(outs[True][2], outs[False][2])
