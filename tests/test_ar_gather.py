"""The peer-to-peer all-gather (seventy_ar_gather, CustomAllReduce.gather, Parallel.all_gather) on 2, 3 or 4 GPUs:
the same bytes as NCCL's all_gather_into_tensor for every dtype and size up to the limit (NaN bit patterns and the
push protocol's empty word included), the gather along the last dimension, 300 calls in a row mixed with the all-reduce kernels and NCCL (slot and flag
reuse), and calls inside a CUDA graph replayed several times."""

import pytest
import torch
import torch.multiprocessing as mp
from conftest import from_ranks

pytestmark = pytest.mark.gpu


def run_rank(rank, world, port, queue):
    from seventy.engine import distributed
    from seventy.engine.allreduce import CustomAllReduce
    from seventy.parallel import Parallel

    distributed.share_cpus(world)
    torch.cuda.set_device(rank)
    distributed.init(rank, world, port, "nccl")
    dev = torch.device("cuda", rank)
    ar = CustomAllReduce(rank, world, dev, dim=3072)
    errors = [] if ar.usable else [f"the start check failed: {ar.problem}"]
    par = Parallel(rank, world, custom=ar)

    def nccl(x):
        out = torch.empty(world * x.shape[0], *x.shape[1:], dtype=x.dtype, device=dev)
        torch.distributed.all_gather_into_tensor(out, x)
        return out

    g = torch.Generator().manual_seed(17 + rank)
    max_words = ar.gather_max // 4
    cases = [(torch.int32, (1,)), (torch.float32, (4,)), (torch.int64, (32,)), (torch.float32, (32, 256)),
             (torch.float16, (6, 2)), (torch.float32, (8, 2 * 64)), (torch.int32, (max_words,)),
             (torch.int32, (1025,)), (torch.float32, (4097,))]
    for dtype, shape in cases:
        words = torch.Size(shape).numel() * torch.empty(0, dtype=dtype).element_size() // 4
        bits = torch.randint(-2**31, 2**31 - 1, (words,), generator=g, dtype=torch.int64)
        special = torch.tensor([0x7f7f7f7f, 0x7fc00000, -1, 0])
        bits[: min(4, words)] = special[: min(4, words)]
        x = bits.to(torch.int32).view(dtype).view(shape).to(dev)
        if not ar.gathers(x):
            errors.append(f"{dtype} {shape}: not taken")
            continue
        got, want = ar.gather(x), nccl(x)
        if not torch.equal(got.view(torch.uint8), want.view(torch.uint8)):
            errors.append(f"{dtype} {shape}: bytes differ from NCCL")
        parts = par.all_gather(x)
        if not all(torch.equal(p.view(torch.uint8), w.view(torch.uint8))
                   for p, w in zip(parts, want.view(world, *shape).unbind(0))):
            errors.append(f"{dtype} {shape}: Parallel.all_gather differs")
    for rows, cols in ((1, 768), (4, 768), (8, 6)):
        x = torch.randn(rows, cols, generator=g).half().to(dev)
        want = torch.cat(nccl(x).view(world, rows, cols).unbind(0), dim=-1)
        if not ar.gathers(x, last_dim=True) or not torch.equal(ar.gather(x, last_dim=True), want):
            errors.append(f"last-dimension gather of [{rows}, {cols}] differs from NCCL")
    if ar.gathers(torch.empty(max_words + 1, dtype=torch.int32, device=dev)):
        errors.append("a tensor over the limit is taken")
    for it in range(300):
        n = (1, 7, 300, 2048, 5000, max_words)[it % 6]
        x = torch.randint(-2**30, 2**30, (n,), generator=g, dtype=torch.int32).to(dev)
        got = ar.gather(x)
        if it % 3 == 0:
            y = torch.randn(it % 7 + 1, 3072, generator=g).half().to(dev)
            ar.reduce(y)
        want = nccl(x)
        if not torch.equal(got, want):
            errors.append(f"repeat {it}: differs from NCCL")
            break
    xs = torch.zeros(4, 256, device=dev)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(dev)
    with torch.cuda.stream(stream):
        ar.gather(xs)
        torch.cuda.synchronize(dev)
        with torch.cuda.graph(graph, stream=stream):
            gathered = ar.gather(xs)
            gathered2 = ar.gather(gathered[:8] * 2)
    for rep in range(5):
        xs.copy_(torch.randn(4, 256, generator=g))
        graph.replay()
        torch.cuda.synchronize(dev)
        want = nccl(xs)
        if not torch.equal(gathered, want) or not torch.equal(gathered2, nccl(want[:8] * 2)):
            errors.append(f"graph replay {rep}: differs from NCCL")
            break
    torch.cuda.synchronize(dev)
    if ar.failure():
        errors.append(ar.failure())
    queue.put((rank, errors))
    distributed.shutdown()


def _peer_gpus() -> bool:
    from seventy.engine.distributed import peer_access

    n = torch.cuda.device_count()
    return n >= 2 and peer_access(4 if n >= 4 else 2)


@pytest.mark.skipif(not _peer_gpus(), reason="needs 2 GPUs with peer-to-peer access (NVLink or PCIe P2P)")
@pytest.mark.parametrize("world", [2, 3, 4])
def test_gather_gives_the_bytes_of_nccl(world):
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
