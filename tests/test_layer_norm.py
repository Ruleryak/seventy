"""The LayerNorm kernel (csrc/layer_norm.cu) against its PyTorch reference."""

import pytest
import torch

from seventy.ops.layer_norm import layer_norm, layer_norm_reference

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("rows,dim", [(1, 3072), (5, 3072), (300, 3072), (3, 4096), (2, 1000), (0, 3072)])
def test_layer_norm(rows, dim):
    g = torch.Generator().manual_seed(rows + dim)
    x = (torch.randn(rows, dim, generator=g) * 4 + 1.5).half()
    weight = torch.rand(dim, generator=g) + 0.5
    bias = torch.randn(dim, generator=g) * 0.1
    expected = layer_norm_reference(x, weight, bias, 1e-6)
    dev = torch.device("cuda")
    got = layer_norm(x.to(dev), weight.to(dev), bias.to(dev), 1e-6)
    assert got.shape == (rows, dim) and got.dtype == torch.float16
    if rows:
        assert (got.cpu().float() - expected.float()).abs().max().item() < 4e-3
