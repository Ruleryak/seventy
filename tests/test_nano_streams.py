"""The Nano residual-stream kernel (csrc/nano_streams.cu) against its PyTorch reference."""

import pytest
import torch

from seventy.ops.nano_streams import nano_streams, nano_streams_reference

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("rows,update,reads", [(1, True, 2), (7, True, 1), (64, False, 1), (300, True, 2)])
def test_nano_streams(rows, update, reads):
    g = torch.Generator().manual_seed(rows)
    hidden, count = 3072, 3
    streams = torch.randn(rows, count, hidden, generator=g) * 3
    up = (torch.randn(rows, hidden, generator=g)).half() if update else None
    retention = 1 - 0.1 * torch.rand(count, generator=g)
    write = 2 * torch.rand(count, generator=g)
    pairs = [(torch.rand(count, generator=g), torch.rand(hidden, generator=g) + 0.5) for _ in range(reads)]
    expected_streams = streams.clone()
    expected = nano_streams_reference(expected_streams, up, retention, write, pairs, 1e-5)
    dev = torch.device("cuda")
    got_streams = streams.to(dev)
    got = nano_streams(got_streams, up.to(dev) if up is not None else None, retention.to(dev), write.to(dev),
                       [(f.to(dev), n.to(dev)) for f, n in pairs], 1e-5)
    assert (got_streams.cpu() - expected_streams).abs().max().item() < 1e-5
    for a, b in zip(got, expected):
        assert (a.cpu().float() - b.float()).abs().max().item() < 4e-3


@pytest.mark.parametrize("update,reads", [(True, 2), (True, 1), (False, 1)])
def test_a_row_gets_the_same_bits_at_any_number_of_rows(update, reads):
    """Each row's streams and reads are the same bits in a call of any number of rows: the launch for few rows (one
    block per 256 columns of a row) adds a row's squares in the order of the launch for many rows (one block per row).
    The row-invariant mode (--repeatable) needs this: a speculative verify step has more rows than a decode step."""
    g = torch.Generator().manual_seed(11)
    hidden, count, most = 3072, 3, 80
    streams = torch.randn(most, count, hidden, generator=g) * 3
    up = (torch.randn(most, hidden, generator=g)).half() if update else None
    retention = 1 - 0.1 * torch.rand(count, generator=g)
    write = 2 * torch.rand(count, generator=g)
    pairs = [(torch.rand(count, generator=g), torch.rand(hidden, generator=g) + 0.5) for _ in range(reads)]
    dev = torch.device("cuda")
    pairs = [(f.to(dev), n.to(dev)) for f, n in pairs]

    def run(rows):
        s = streams[:rows].to(dev)
        outs = nano_streams(s, up[:rows].to(dev) if up is not None else None, retention.to(dev), write.to(dev), pairs,
                            1e-5)
        return s.cpu(), [o.cpu() for o in outs]

    want_streams, want = run(most)
    for rows in (1, 2, 4, 16, 17, 20, 64):
        got_streams, got = run(rows)
        assert torch.equal(got_streams, want_streams[:rows]), rows
        for a, b in zip(got, want):
            assert torch.equal(a.view(torch.int16), b[:rows].view(torch.int16)), rows
