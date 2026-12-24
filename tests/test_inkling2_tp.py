"""seventy's Inkling 2 text model in tensor parallel on 2, 3 and 4 GPUs against one GPU, the whole model
(SEVENTY_TEST_INKLING_TP_LAYERS layers, default all 24), with the expert picks of the one-GPU run replayed. On 3 GPUs
the 8 KV heads split 3, 3 and 2 with whole groups of query heads (split.head_split), and the 128 experts 43, 43 and
42. Two sequences of different lengths in one step (more than 64 rows: the prefill projections): a prompt of each,
then four decode steps of both. Every logit must agree with the one-GPU logit to the FP16 rounding envelope of the
GPU count (BOUNDS) of the largest one, and the greedy token must be the same in every row whose two best logits differ
by more than twice the largest difference.

The top-8 expert picks are the one discrete step of the model: a pick that a last-bit difference tips (8th and 9th
router scores 7.6e-6 apart in the first visit) changes the row by a whole expert, and the looped layers spread it to
logits of unlikely tokens (one GPU against itself with +-1 ulp at 0.05 % of the all-reduce outputs: 17.9 % of the
largest logit). No FP16 tensor-parallel split keeps such picks, so the test records the one-GPU picks of every
routing call (latent_moe.moe_route_sigmoid_plan and moe_route_sigmoid) and replays them on every rank: the weights
come from each run's own router logits, and what is left is the arithmetic of the split. Answer quality across GPU
counts is checked by a known-answer eval of the served model."""

import os

import pytest
import torch
import torch.multiprocessing as mp
from conftest import from_ranks
from huggingface_hub.errors import LocalEntryNotFoundError

from seventy.ops import kernels_available

pytestmark = [pytest.mark.gpu, pytest.mark.model, pytest.mark.slow,
              pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.device_count() >= 2
                                      and kernels_available()),
                                 reason="needs 2 or more CUDA GPUs and the kernel library")]

LAYERS = int(os.environ.get("SEVENTY_TEST_INKLING_TP_LAYERS", "24"))

BOUNDS = {2: 0.012545, 3: 0.007795, 4: 0.008685}
"""Largest logit difference per GPU count, as a share of the largest logit: the measured rounding envelope of the
FP16 partial sums of the split (24 layers, 111 rows, the one-GPU picks replayed), over the two sum orders of the
all-reduce: NCCL's (the default mode) 1.254 %, 0.606 % and 0.671 % on 2, 3 and 4 V100s, and the rank-order sums of
the peer-to-peer kernels 1.254 %, 0.779 % and 0.868 % (each measured to 0.001 %; a bound is the top of that interval).
The split itself is exact: the same split in FP32 on the CPU is within 5e-7 of one process, and FP32 partial sums
give 0.341 % on 2 GPUs. Answer quality across GPU counts is checked by a known-answer eval of the served model (1, 2,
3 and 4 GPUs: 384, 384, 386 and 383 of 500 answers, 30 to 31 of 32 math answers)."""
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
    except LocalEntryNotFoundError:
        return None


class Picks:
    """The expert ids of every routing call: recorded in call order (replay None), or handed back in call order from
    replay (each rank makes the same calls). A replayed call takes the weights of its ids from its own router logits
    (sigmoid scores over their sum, times the scale)."""

    def __init__(self, replay=None):
        self.calls, self.replay, self.next = [], replay, 0

    def patch(self):
        from seventy.ops import kernels, latent_moe

        plain_plan, plain_route = latent_moe.moe_route_sigmoid_plan, latent_moe.moe_route_sigmoid
        picks = self

        def forced(logits, k):
            ids = picks.replay[picks.next].to(logits.device)
            picks.next += 1
            w = torch.sigmoid(logits.float()).gather(1, ids.view(logits.shape[0], k).long())
            return ids, w / (w.sum(-1, keepdim=True) + 1e-20)

        def route_plan(logits, k, bias, scale, e0, e1, per, counter, renorm=True, eps=0.0, bias_on_logits=False,
                       experts=None, cache=None):
            if picks.replay is None:
                ids, w, plan = plain_plan(logits, k, bias, scale, e0, e1, per, counter, renorm=renorm, eps=eps,
                                          bias_on_logits=bias_on_logits, experts=experts, cache=cache)
                picks.calls.append(ids.reshape(-1).int().cpu())
                return ids, w, plan
            ids, w = forced(logits, k)
            return ids, w * scale, kernels.moe_plan(ids, e0, e1, per, cache=cache)

        def route(logits, k, bias, scale, renorm=True, eps=0.0, bias_on_logits=False, experts=None, ids=None,
                  weights=None):
            if picks.replay is None:
                out = plain_route(logits, k, bias, scale, renorm=renorm, eps=eps, bias_on_logits=bias_on_logits,
                                  experts=experts, ids=ids, weights=weights)
                picks.calls.append(out[0].reshape(-1).int().cpu())
                return out
            ids, w = forced(logits, k)
            return ids.view(-1, k), w * scale

        latent_moe.moe_route_sigmoid_plan, latent_moe.moe_route_sigmoid = route_plan, route


def run_rank(rank, size, port, path, queue, picks_file, record):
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
    picks = Picks(None if record else torch.load(picks_file))
    picks.patch()
    bs = 16
    cache = ModelCache(cfg.text, 12, bs, 3, torch.float16, dev, par=Parallel(rank, size))
    tables = [list(range(1, 8)), [8, 9]]
    lens = [len(p) - DECODE for p in PROMPTS]
    step = StepInput.build([SequenceChunk(p[:n], 0, t, s + 1, logits="all")
                            for s, (p, n, t) in enumerate(zip(PROMPTS, lens, tables))], bs, dev)
    rows = [model.forward(step, cache)[0]]
    for i in range(DECODE):
        step = StepInput.build([SequenceChunk([p[n + i]], n + i, t, s + 1)
                                for s, (p, n, t) in enumerate(zip(PROMPTS, lens, tables))], bs, dev)
        rows.append(model.forward(step, cache)[0])
    if record and rank == 0:
        torch.save(picks.calls, picks_file)
    if not record and picks.next != len(picks.replay):
        raise RuntimeError(f"replayed {picks.next} of {len(picks.replay)} routing calls")
    if rank == 0:
        queue.put(torch.cat([r.float().cpu() for r in rows]).numpy())
    if size > 1:
        distributed.shutdown()


def logits(size: int, path, picks_file, record: bool = False) -> torch.Tensor:
    """Rank 0's logits of every step (run_rank) on size GPUs: record writes the routing calls' ids to picks_file,
    else they are replayed from it."""
    from seventy.engine import distributed

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = distributed.free_port()
    procs = [ctx.Process(target=run_rank, args=(r, size, port, path, queue, str(picks_file), record))
             for r in range(size)]
    for p in procs:
        p.start()
    out = from_ranks(queue, procs, 900)
    for p in procs:
        p.join(timeout=120)
    return torch.from_numpy(out)


@pytest.fixture(scope="module")
def one_gpu(tmp_path_factory):
    """(checkpoint, picks file, one GPU's logits with its own picks replayed): the replay takes the weights from the
    router logits as the engine's route does, so it must give the recorded run's logits."""
    path = checkpoint_path()
    if path is None:
        pytest.skip("needs the Inkling 2 Mini checkpoint")
    picks_file = tmp_path_factory.mktemp("inkling_tp") / "picks.pt"
    recorded = logits(1, path, picks_file, record=True)
    replayed = logits(1, path, picks_file)
    assert torch.equal(recorded, replayed)
    return path, picks_file, replayed


@pytest.mark.parametrize("size", [2, 3, 4])
def test_tensor_parallel_matches_one_gpu(one_gpu, size):
    if torch.cuda.device_count() < size:
        pytest.skip(f"needs {size} GPUs")
    path, picks_file, one = one_gpu
    many = logits(size, path, picks_file)
    finite = torch.isfinite(one)
    assert torch.equal(finite, torch.isfinite(many))
    diff = (many - one)[finite].abs().max().item()
    largest = one[finite].abs().max().item()
    print(f"\nInkling TP{size} vs 1 GPU with the 1-GPU picks, {LAYERS} layers: max |logit diff| {diff:.4f} "
          f"(max |logit| {largest:.1f}, {diff / max(largest, 1.0):.3%})")
    assert diff <= BOUNDS[size] * max(largest, 1.0)
    top2 = one.topk(2, dim=-1).values
    clear = (top2[:, 0] - top2[:, 1]) > 2 * diff
    assert torch.equal(many.argmax(-1)[clear], one.argmax(-1)[clear])
