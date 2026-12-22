"""An all-gather of FP32 logit shards captured in CUDA graphs (as the decode graphs gather the logits) on 2 GPUs,
with PyTorch's expandable segments, through seventy's process group (distributed.init, as Engine used as a library
makes it): every replay gives every rank's part. With NCCL's registration of graph buffers (NCCL 2.27.5), the
16-row graph gave a wrong own part at every replay. The graphs go before the process group (NCCL waits for them)."""

import os

import pytest
import torch
import torch.multiprocessing as mp
from conftest import from_ranks

pytestmark = pytest.mark.gpu

VOCAB = 248320
BUCKETS = (1, 2, 4, 8, 16)


def run_rank(rank: int, world: int, port: int, queue) -> None:
    import faulthandler

    from seventy.engine import distributed

    faulthandler.dump_traceback_later(240, exit=True)
    torch.cuda.set_device(rank)
    distributed.init(rank, world, port, "nccl")
    dev = torch.device("cuda", rank)
    hidden, shard = 256, VOCAB // world
    w = torch.randn(hidden, shard, device=dev, generator=torch.Generator(dev).manual_seed(rank)) * 0.01
    junk = [torch.empty(m << 20, dtype=torch.uint8, device=dev) for m in (3, 7, 1, 13, 5, 2, 30, 11)]
    del junk[1::2]

    def body(x):
        local = x @ w
        out = torch.empty(world * local.shape[0], shard, device=dev)
        torch.distributed.all_gather_into_tensor(out, local)
        return out

    graphs, pool, side = {}, torch.cuda.graph_pool_handle(), torch.cuda.Stream(dev)
    for b in sorted(BUCKETS, reverse=True):
        x = torch.zeros(b, hidden, device=dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            for _ in range(2):
                body(x)
        torch.cuda.current_stream(dev).wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=pool):
            out = body(x)
        graphs[b] = (g, x, out)
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()
    wrong = []
    for rep in range(3):
        for b, (g, x, out) in graphs.items():
            x.copy_(torch.randn(b, hidden, device=dev, generator=torch.Generator(dev).manual_seed(100 * rep + b)))
            g.replay()
            torch.cuda.synchronize(dev)
            mine = x @ w
            parts = out.view(world, b, shard)
            others = [parts[r] for r in range(world) if r != rank]
            if not torch.equal(parts[rank], mine) or any(not torch.isfinite(p).all() for p in others):
                wrong.append((rep, b))
    sums = torch.stack([(x @ w).sum() for _, x, _ in graphs.values()])
    gathered = torch.empty(world * len(sums), device=dev)
    torch.distributed.all_gather_into_tensor(gathered, sums)
    peer_ok = all(torch.equal(graphs[b][2].view(world, b, shard)[r].sum(), gathered.view(world, -1)[r][i])
                  for i, b in enumerate(graphs) for r in range(world))
    queue.put((rank, (wrong, peer_ok, os.environ.get("NCCL_GRAPH_REGISTER"))))
    del g, x, out
    graphs.clear()
    distributed.shutdown()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
def test_graph_all_gathers_in_expandable_segments_give_every_part(monkeypatch):
    from seventy.engine import distributed

    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    monkeypatch.delenv("NCCL_GRAPH_REGISTER", raising=False)
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = distributed.free_port()
    procs = [ctx.Process(target=run_rank, args=(r, 2, port, queue)) for r in range(2)]
    for p in procs:
        p.start()
    try:
        results = dict(from_ranks(queue, procs, 300) for _ in range(2))
    finally:
        for p in procs:
            p.join(timeout=120)
    for rank, (wrong, peer_ok, register) in results.items():
        assert register == "0" and not wrong and peer_ok, (rank, results)
