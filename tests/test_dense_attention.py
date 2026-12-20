"""The dense vision attention kernel (csrc/dense_attention.cu, seventy/ops/dense_attention.py) against the PyTorch
reference (seventy.ops.reference.dense_attention): heads of 64 and 128 values, one image or several (block-diagonal),
token counts that are not multiples of the 128-row query tile or the 64-key tile."""

import pytest
import torch

from seventy.ops import dense_attention, reference

pytestmark = pytest.mark.gpu


def needs_gpu():
    if not torch.cuda.is_available() or not dense_attention.available():
        pytest.skip("needs a GPU and the kernel library")


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("heads, lengths", [(2, [1]), (3, [100]), (2, [128]), (4, [1000]), (2, [37, 200, 128, 1]),
                                           (1, [2500, 63])])
def test_dense_attention_matches_reference(d, heads, lengths):
    needs_gpu()
    torch.manual_seed(len(lengths) * 13 + heads + d)
    n = sum(lengths)
    q, k, v = (torch.randn(heads, n, d, device="cuda").mul_(2).half() for _ in range(3))
    got = dense_attention.attention(q, k, v, lengths).float()
    want = reference.dense_attention(q, k, v, lengths).float()
    assert torch.isfinite(got).all()
    assert (got - want).abs().max().item() < 4e-3 * max(1.0, want.abs().max().item())


def test_dense_attention_four_dims_and_scale():
    needs_gpu()
    torch.manual_seed(5)
    q, k, v = (torch.randn(1, 2, 300, 128, device="cuda").half() for _ in range(3))
    got = dense_attention.attention(q, k, v, scale=0.05)
    assert got.shape == q.shape
    want = reference.dense_attention(q[0], k[0], v[0], scale=0.05)
    assert (got[0].float() - want.float()).abs().max().item() < 4e-3 * max(1.0, want.abs().max().item())


def test_dense_attention_equals_sdpa_on_one_image():
    needs_gpu()
    torch.manual_seed(6)
    q, k, v = (torch.randn(1, 4, 777, 64, device="cuda").half() for _ in range(3))
    got = dense_attention.attention(q, k, v).float()
    want = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float())
    assert (got - want).abs().max().item() < 4e-3 * max(1.0, want.abs().max().item())
