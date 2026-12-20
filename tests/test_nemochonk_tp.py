"""seventy's NemoChonk text model in tensor parallel on 3 and 4 GPUs against one GPU, with the first
SEVENTY_TEST_NANO_BLOCKS blocks (default 4: GDP blocks with the dense FFN, a GDP block alone, a sparse-attention block
with the latent MoE, so the GDP heads, the query heads of the one K/V head, the shared expert and the experts all
split) of the real checkpoint: a prompt and four decode steps. The logits of every row must agree to 1 % of their
largest value."""

import pytest
import torch
import torch.multiprocessing as mp
from conftest import from_ranks

from seventy.ops import kernels_available
from test_nemochonk_reference import BLOCKS, PROMPT, checkpoint_path

pytestmark = [pytest.mark.gpu, pytest.mark.model, pytest.mark.slow,
              pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.device_count() >= 4
                                      and kernels_available()),
                                 reason="needs 4 CUDA GPUs and the kernel library")]


def run_rank(rank, size, port, path, queue):
    from seventy.engine import distributed
    from seventy.engine.cache import ModelCache
    from seventy.engine.step import SequenceChunk, StepInput
    from seventy.engine.worker import load_shard
    from seventy.parallel import Parallel

    distributed.share_cpus(size)
    torch.cuda.set_device(rank)
    if size > 1:
        distributed.init(rank, size, port, "nccl")
    dev = torch.device("cuda", rank)
    cfg, model = load_shard(str(path), rank, size, dev, torch.float16, layers=BLOCKS)
    cache = ModelCache(cfg.text, 8, 16, 2, torch.float16, dev, par=Parallel(rank, size))
    table = [1, 2, 3, 4]
    split = len(PROMPT) - 4
    step = StepInput.build([SequenceChunk(PROMPT[:split], 0, table, 1, logits="all")], 16, dev)
    rows = [model.forward(step, cache)[0].float().cpu()]
    for i in range(split, len(PROMPT)):
        step = StepInput.build([SequenceChunk([PROMPT[i]], i, table, 1)], 16, dev)
        rows.append(model.forward(step, cache)[0].float().cpu())
    if rank == 0:
        queue.put(torch.cat(rows).numpy())
    if size > 1:
        distributed.shutdown()


def logits(size: int, path) -> torch.Tensor:
    from seventy.engine import distributed

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = distributed.free_port()
    procs = [ctx.Process(target=run_rank, args=(r, size, port, path, queue)) for r in range(size)]
    for p in procs:
        p.start()
    out = from_ranks(queue, procs, 900)
    for p in procs:
        p.join(timeout=120)
    return torch.from_numpy(out)


@pytest.mark.parametrize("size", [3, 4])
def test_tensor_parallel_matches_one_gpu(size):
    path = checkpoint_path()
    if path is None:
        pytest.skip("needs the NemoChonk checkpoint")
    one = logits(1, path)
    many = logits(size, path)
    diff = (many - one).abs().max().item()
    print(f"\nTP{size} vs 1 GPU, blocks={BLOCKS}: max |logit diff| {diff:.4f} (max |logit| {one.abs().max():.1f})")
    assert diff < 0.01 * max(one.abs().max().item(), 1.0)
