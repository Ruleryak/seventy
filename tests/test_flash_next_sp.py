"""The sequence-parallel prefill of Qwen4-Exp on 4 GPUs (Qwen4ExpTextModel._forward_sp: the streams split by rows
over the ranks) against the replicated path, on the first 4 layers of a real checkpoint (flash_next_path: Gated
DeltaNet layers, the PLE layer, a QSA attention layer, the experts; with the KV split of 4 GPUs). Sequence A
prefills 1500 tokens with the split, sequence B the same tokens without it. Default mode: each layer's streams must
agree in every row to 0.05 and the last row's logits to 0.05; that row and four decode steps after it (the caches,
the Gated DeltaNet and PLE states of both prefills) must pick the same token. The decode logits are not bounded: the
QSA layer picks its key blocks by score, and a near tie can take another block after a last-bit difference (fourth
decode step: 0.42 with the same token). In the row-invariant mode the prompt step takes NCCL's sums
(parallel.prompt_step), so the split prefill differs from the replicated one by sum order; there the same prompt
prefilled twice with the split (sequences A and B), and four decode steps of both, must give the same bits, and both
prefills must take the split (Qwen4ExpTextModel.splits: the rows and the settings decide). With the taps of a DFlash2
drafter
(Qwen4ExpTextModel.tap), both paths give each layer's hidden_size values per row, the same to 3 % (the norm of
the difference over the norm of the values)."""

import pytest
import torch
import torch.multiprocessing as mp
from conftest import from_ranks

from seventy.ops import kernels_available

pytestmark = [pytest.mark.gpu, pytest.mark.model,
              pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.device_count() >= 4
                                      and kernels_available()),
                                 reason="needs 4 CUDA GPUs and the kernel library")]


def run_rank(rank, port, path, queue, row_invariant=False):
    from seventy import memory
    from seventy.engine import distributed
    from seventy.engine.cache import ModelCache
    from seventy.engine.step import SequenceChunk, StepInput
    from seventy.engine.worker import load_shard
    from seventy.model import qwen4_exp
    from seventy.ops import kernels
    from seventy.parallel import Parallel, prompt_step

    kernels.ROW_INVARIANT = row_invariant
    distributed.share_cpus(4)
    torch.cuda.set_device(rank)
    distributed.init(rank, 4, port, "nccl")
    dev = torch.device("cuda", rank)
    cfg, model = load_shard(str(path), rank, 4, dev, torch.float16, layers=4)
    cache = ModelCache(cfg.text, 260, 16, 3, torch.float16, dev, par=Parallel(rank, 4),
                       kv_split=memory.kv_split(cfg, 4, 16))
    g = torch.Generator().manual_seed(2)
    prompt = torch.randint(1000, 60000, (1500,), generator=g).tolist()
    cont = torch.randint(1000, 60000, (4,), generator=g).tolist()
    tables = [list(range(0, 120)), list(range(120, 240))]

    def run(slot, tokens, start, capture=()):
        step = StepInput.build([SequenceChunk(tokens, start, tables[slot], slot, logits="last")], 16, dev)
        with prompt_step(step):
            logits, captured = model.forward(step, cache, capture=capture)
        return logits.float()[-1], captured

    splits, plain_sp = [], model._forward_sp

    def counted(*args, **kwargs):
        """_forward_sp, counted."""
        splits.append(1)
        return plain_sp(*args, **kwargs)

    model._forward_sp = counted
    split_b = 256 if row_invariant else 0
    layers = (0, 1, 2, 3)
    qwen4_exp.SP_ROWS = 256
    first_a, streams_a = run(0, prompt, 0, layers)
    qwen4_exp.SP_ROWS = split_b
    first_b, streams_b = run(1, prompt, 0, layers)
    streams = max((streams_a[i].float() - streams_b[i].float()).abs().max().item() for i in layers)
    a, b = [first_a], [first_b]
    for i in range(4):
        a.append(run(0, [cont[i]], len(prompt) + i)[0])
        b.append(run(1, [cont[i]], len(prompt) + i)[0])
    model.tap = True
    qwen4_exp.SP_ROWS = 256
    taps_a = run(0, prompt, 0, layers)[1]
    qwen4_exp.SP_ROWS = split_b
    taps_b = run(1, prompt, 0, layers)[1]
    widths = sorted({t[i].shape[-1] for t in (taps_a, taps_b) for i in layers} | {cfg.text.hidden_size})
    taps = [round(((taps_a[i].float() - taps_b[i].float()).norm() / taps_b[i].float().norm()).item(), 5)
            for i in layers]
    torch.cuda.synchronize()
    queue.put((rank, (streams, [((x - y).abs().max().item(), int(x.argmax()), int(y.argmax())) for x, y in zip(a, b)],
                      widths, taps, len(splits))))
    distributed.shutdown()


def compare(path, row_invariant):
    """(streams, logits, widths, taps) of rank 0 (run_rank)."""
    from seventy.engine import distributed

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = distributed.free_port()
    procs = [ctx.Process(target=run_rank, args=(r, port, path, queue, row_invariant)) for r in range(4)]
    for p in procs:
        p.start()
    results = dict(from_ranks(queue, procs, 900) for _ in range(4))
    for p in procs:
        p.join(timeout=60)
    return results[0]


def test_sequence_parallel_prefill_matches_the_replicated_path(flash_next_path):
    result = compare(flash_next_path, False)
    streams, logits, widths, taps, splits = result
    assert splits == 2, result
    assert streams < 0.05, result
    assert len(widths) == 1 and max(taps) < 0.03, result
    assert logits[0][0] < 0.05, result
    assert all(top_a == top_b for _, top_a, top_b in logits), result


def test_the_same_prompt_gets_the_same_bits_in_row_invariant_mode(flash_next_path):
    result = compare(flash_next_path, True)
    streams, logits, widths, taps, splits = result
    assert splits == 4, result
    assert streams == 0.0 and all(diff == 0.0 and top_a == top_b for diff, top_a, top_b in logits), result
    assert len(widths) == 1 and max(taps) == 0.0, result
