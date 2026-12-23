"""The lane order of the hyper-connection up weight (kernels.hc_up_lanes) on the CPU: where each rank goes, and the
column order that takes the rows back for the cuBLAS path."""

import pytest
import torch

from seventy.ops import kernels


@pytest.mark.parametrize("rank", kernels.HC_LANE_RANKS)
def test_up_weight_lane_order_and_its_inverse(rank):
    up = torch.arange(3 * rank, dtype=torch.float32).view(3, rank).half()
    lanes = kernels.hc_up_lanes(up)
    assert lanes.shape == up.shape and lanes.is_contiguous()
    for lane in range(32):
        for i in range(rank // 64):
            for e in range(2):
                at = 8 * lane + 2 * i + e if i < 4 else 256 + 2 * lane + e
                assert torch.equal(lanes[:, at], up[:, 2 * lane + 64 * i + e]), (lane, i, e)
    assert torch.equal(lanes[:, kernels.hc_up_order(rank)], up)
