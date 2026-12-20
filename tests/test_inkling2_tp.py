"""seventy's Inkling 2 text model in tensor parallel on 2, 3 and 4 GPUs against one GPU, with the first
SEVENTY_TEST_INKLING_TP_LAYERS layers of the real checkpoint (default 12: the local layers, the global layer 5, the
first core block of the loop in 3 passes with messages, the global layer 11). On 3 GPUs the 8 KV heads split 3, 3
and 2 with whole groups of query heads (split.head_split), and the 128 experts 43, 43 and 42. Two sequences of
different lengths in one step (more than 64 rows: the prefill projections): a prompt of each, then four decode
steps of both. Every logit must agree to 1 % of the largest one, and the greedy token must be the same in every row
whose two best logits differ by more than twice the largest difference."""

import os

import pytest
import torch
import torch.multiprocessing as mp
from conftest import from_ranks

from seventy.ops import kernels_available

pytestmark = [pytest.mark.gpu, pytest.mark.model, pytest.mark.slow,
              pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.device_count() >= 2
                                      and kernels_available()),
                                 reason="needs 2 or more CUDA GPUs and the kernel library")]

LAYERS = int(os.environ.get("SEVENTY_TEST_INKLING_TP_LAYERS", "12"))
PROMPTS = (
    [371, 157021, 161319, 220, 32329, 160581, 82, 150053, 149876, 161703, 153350, 13, 151337, 150332, 160358,
     149914, 149881, 149876, 151290, 193381, 36026, 30, 220, 80730] * 4,
    [200005, 1428, 200008, 4827, 382, 290, 9029, 328, 290, 6928, 30, 200007, 200005, 173781, 200008],
)
"""Two prompts of 96 and 15 tokens: the first step (107 rows) takes the projections of prefill steps (more than 64
rows: one product per side), the decode steps the fused one."""
DECODE = 4


def checkpoint_path():
    """The Inkling 2 Mini folder (SEVENTY_TEST_INKLING_MODEL, else the Hugging Face cache), or None."""
    from pathlib import Path

    if os.environ.get("SEVENTY_TEST_INKLING_MODEL"):
        return Path(os.environ["SEVENTY_TEST_INKLING_MODEL"])
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download("thinkingmachines/Inkling-2-Mini", local_files_only=True))
    except Exception:
        return None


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
    cfg, model = load_shard(str(path), rank, size, dev, torch.float16, layers=LAYERS, vision=False)
    bs = 16
    cache = ModelCache(cfg.text, 12, bs, 3, torch.float16, dev, par=Parallel(rank, size))
    tables = [list(range(1, 8)), [8, 9]]
    lens = [len(p) - DECODE for p in PROMPTS]
    step = StepInput.build([SequenceChunk(p[:n], 0, t, s + 1, logits="all")
                            for s, (p, n, t) in enumerate(zip(PROMPTS, lens, tables))], bs, dev)
    rows = [model.forward(step, cache)[0].float().cpu()]
    for i in range(DECODE):
        step = StepInput.build([SequenceChunk([p[n + i]], n + i, t, s + 1)
                                for s, (p, n, t) in enumerate(zip(PROMPTS, lens, tables))], bs, dev)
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


@pytest.fixture(scope="module")
def one_gpu():
    path = checkpoint_path()
    if path is None:
        pytest.skip("needs the Inkling 2 Mini checkpoint")
    return path, logits(1, path)


@pytest.mark.parametrize("size", [2, 3, 4])
def test_tensor_parallel_matches_one_gpu(one_gpu, size):
    if torch.cuda.device_count() < size:
        pytest.skip(f"needs {size} GPUs")
    path, one = one_gpu
    many = logits(size, path)
    finite = torch.isfinite(one)
    assert torch.equal(finite, torch.isfinite(many))
    diff = (many - one)[finite].abs().max().item()
    largest = one[finite].abs().max().item()
    print(f"\nInkling TP{size} vs 1 GPU, {LAYERS} layers: max |logit diff| {diff:.4f} (max |logit| {largest:.1f})")
    assert diff < 0.01 * max(largest, 1.0)
    top2 = one.topk(2, dim=-1).values
    clear = (top2[:, 0] - top2[:, 1]) > 2 * diff
    assert torch.equal(many.argmax(-1)[clear], one.argmax(-1)[clear])
