"""kernels.step_rows (csrc/step_rows.cu): the device inputs of verify and draft steps in one launch, against the
PyTorch steps of SpecGraphs._body (verify blocks) and MtpDrafter.one_row_step (draft rows, scratch block past the
table)."""

import pytest
import torch

from seventy.ops import kernels_available

pytestmark = pytest.mark.gpu
if not kernels_available():
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and the kernel library")]


def _reference(starts, delta, tables, bs, rows, slots, scratch):
    b, width = tables.shape
    pos = starts[:, None] + torch.arange(rows, device=starts.device)
    col = pos // bs
    blk = tables.gather(1, col.clamp(max=width - 1)).long()
    blk = torch.where(col < width, blk, torch.full_like(blk, scratch))
    kv = (blk * bs + pos % bs).reshape(-1).int()
    positions = (pos + delta[:, None]).reshape(1, -1).expand(3, -1).contiguous()
    return (kv, positions, starts.int(), slots.int(), torch.arange(b * rows, device=starts.device),
            torch.arange(b + 1, dtype=torch.int32, device=starts.device) * rows)


@pytest.mark.parametrize("b,rows", [(1, 1), (1, 4), (8, 4), (5, 1), (64, 1), (16, 8)])
def test_step_rows_equal_the_pytorch_steps(b, rows):
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(b * 10 + rows)
    bs, width, scratch = 16, 9, 7777
    tables = torch.randint(0, 5000, (b, width), generator=g, dtype=torch.int32).cuda()
    starts = torch.randint(0, width * bs + 20, (b,), generator=g).cuda()
    starts[0] = width * bs - 1
    delta = torch.randint(-3, 4, (b,), generator=g).cuda()
    slots = torch.randint(0, 100, (b,), generator=g).cuda()
    got = kernels.step_rows(starts, delta, tables, bs, rows, slots, scratch)
    want = _reference(starts, delta, tables, bs, rows, slots, scratch)
    for a, w in zip(got, want):
        assert a.dtype == w.dtype and a.shape == w.shape and torch.equal(a, w)


def test_one_row_step_kernel_equals_pytorch():
    """MtpDrafter.one_row_step with and without the kernel: the same StepInput tensors."""
    from seventy.model import mtp

    class Cache:
        block_size = 16
        scratch_block = 999

    g = torch.Generator().manual_seed(3)
    tables = torch.randint(0, 900, (4, 6), generator=g, dtype=torch.int32).cuda()
    positions = torch.tensor([0, 17, 95, 120]).cuda()
    delta = torch.tensor([0, 2, -1, 5]).cuda()
    slots = torch.tensor([3, 1, 2, 0]).cuda()
    before = mtp.STEP_ROWS_KERNEL
    try:
        mtp.STEP_ROWS_KERNEL = True
        a = mtp.MtpDrafter.one_row_step(tables, positions, delta, Cache(), slots)
        mtp.STEP_ROWS_KERNEL = False
        b = mtp.MtpDrafter.one_row_step(tables, positions, delta, Cache(), slots)
    finally:
        mtp.STEP_ROWS_KERNEL = before
    for name in ("token_ids", "positions", "logit_rows", "query_start_t", "context_lens_t", "state_slots_t",
                 "kv_slots_t"):
        x, y = getattr(a, name), getattr(b, name)
        assert x.dtype == y.dtype and torch.equal(x, y), name
    assert a.query_start == b.query_start and a.context_lens == b.context_lens
