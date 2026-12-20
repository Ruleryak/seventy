"""The all-reduce with Mistral 5 Nano's residual streams in one launch (seventy_ar_nano_streams, csrc/allreduce.cu) on
2, 3 or 4 GPUs: the same streams and reads as the FP16 all-reduce followed by seventy_nano_streams, for one-shot and
two-shot row counts, with one and two reads, with the experts' latent sums in the same rows
(seventy_ar_nano_streams_latent), many calls in a row mixed with the plain all-reduces (slot reuse)."""

import pytest
import torch
import torch.multiprocessing as mp
from conftest import from_ranks

pytestmark = pytest.mark.gpu

HIDDEN = 3072


def run_rank(rank, world, port, queue):
    from seventy.engine import distributed
    from seventy.engine.allreduce import CustomAllReduce
    from seventy.ops.nano_streams import nano_streams

    distributed.share_cpus(world)
    torch.cuda.set_device(rank)
    distributed.init(rank, world, port, "nccl")
    dev = torch.device("cuda", rank)
    ar = CustomAllReduce(rank, world, dev, dim=HIDDEN)
    errors = [] if ar.usable else [f"the start check failed: {ar.problem}"]
    g = torch.Generator().manual_seed(7)
    for it in range(60):
        rows = (1, 3, 8, 9, 17, 32, 64, 2)[it % 8]
        reads_count = 1 + it % 2
        x = ((torch.randn(rows, HIDDEN, generator=g) * 2).half() * (rank + 1)).to(dev)
        streams = (torch.randn(rows, 3, HIDDEN, generator=g) * 3).to(dev)
        retention = (1 - 0.1 * torch.rand(3, generator=g)).to(dev)
        write = (2 * torch.rand(3, generator=g)).to(dev)
        reads = [((torch.rand(3, generator=g)).to(dev), (torch.rand(HIDDEN, generator=g) + 0.5).to(dev))
                 for _ in range(reads_count)]
        want_streams = streams.clone()
        want = nano_streams(want_streams, ar.reduce(x), retention, write, reads, 1e-5)
        got_streams = streams.clone()
        got = ar.nano_streams(x, got_streams, retention, write, reads, 1e-5)
        torch.cuda.synchronize()
        if got is None:
            errors.append(f"rows {rows}: the fused call refused")
            break
        if (got_streams - want_streams).abs().max().item() > 0:
            errors.append(f"call {it}, rows {rows}: streams differ")
        for a, b in zip(got, want):
            if (a.float() - b.float()).abs().max().item() > 4e-3 * max(1.0, b.float().abs().max().item()):
                errors.append(f"call {it}, rows {rows}: a read differs")
        if reads_count == 1:
            sums = (torch.randn(rows, 768, generator=g) * (rank + 1)).to(dev)
            lat_w = (torch.rand(768, generator=g) + 0.5).to(dev)
            total = sums.clone()
            torch.distributed.all_reduce(total)
            want_z = (total * torch.rsqrt(total.pow(2).mean(-1, keepdim=True) + 1e-5) * lat_w).half()
            lat_streams = streams.clone()
            fused = ar.nano_streams_latent(x, lat_streams, retention, write, reads[0], 1e-5, sums, lat_w, 1e-5)
            torch.cuda.synchronize()
            if fused is None:
                errors.append(f"rows {rows}: the fused call with the latent sums refused")
                break
            if not torch.equal(lat_streams, want_streams):
                errors.append(f"call {it}, rows {rows}: streams differ (with the latent sums)")
            if (fused[0].float() - want[0].float()).abs().max().item() > 4e-3 * max(1.0, want[0].float().abs().max()):
                errors.append(f"call {it}, rows {rows}: the read differs (with the latent sums)")
            if (fused[1].float() - want_z.float()).abs().max().item() > 4e-3 * max(1.0, want_z.float().abs().max()):
                errors.append(f"call {it}, rows {rows}: the latent norm differs")
        if it % 3 == 0:
            base = torch.randn(rows, HIDDEN, generator=g).to(dev)
            got32 = ar.reduce(base * (rank + 1))
            want32 = base * 1
            for p in range(1, world):
                want32 = want32 + base * (p + 1)
            if not torch.equal(got32, want32):
                errors.append(f"call {it}: FP32 all-reduce after the fused calls differs")
    queue.put((rank, errors))
    distributed.shutdown()


def _peer_gpus() -> bool:
    from seventy.engine.distributed import peer_access

    return torch.cuda.is_available() and torch.cuda.device_count() >= 2 and peer_access(2)


@pytest.mark.skipif(not _peer_gpus(), reason="needs 2 GPUs with peer-to-peer access (NVLink or PCIe P2P)")
@pytest.mark.parametrize("world", [2, 3, 4])
def test_fused_all_reduce_and_streams(world):
    from seventy.engine import distributed

    if torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = distributed.free_port()
    procs = [ctx.Process(target=run_rank, args=(r, world, port, queue)) for r in range(world)]
    for p in procs:
        p.start()
    results = dict(from_ranks(queue, procs, 300) for _ in range(world))
    for p in procs:
        p.join(timeout=60)
    assert all(not e for e in results.values()), results
