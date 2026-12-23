"""seventy's NemoChonk text model on one GPU (FP16, INT8 K/V cache, the kernels that exist) against the FP32
reference on the CPU (tests/nemochonk_reference.py), with the first SEVENTY_TEST_NANO_BLOCKS blocks (default 4) of the
real checkpoint: a prompt in two chunks, then decode steps, with the indexer top at 8 so that the sparse selection
runs. The logits must agree to 2 % of their largest value and pick the reference's token in every row whose two best
reference logits are further apart than twice the largest difference; at most one row of the prompt may fall under
that gap (a truncated model has near ties: on the GPU one of 25 rows had another token at a largest difference of
0.005)."""

import dataclasses
import os

import pytest
import torch

import nemochonk_reference as ref
from seventy.checkpoint import Checkpoint
from seventy.config import load_config
from seventy.engine.cache import ModelCache
from seventy.engine.step import SequenceChunk, StepInput
from seventy.ops import kernels_available
from test_nemochonk_reference import BLOCKS, PROMPT, checkpoint_path

pytestmark = [pytest.mark.gpu, pytest.mark.model, pytest.mark.slow,
              pytest.mark.skipif(not (torch.cuda.is_available() and kernels_available()),
                                 reason="needs a CUDA GPU and the kernel library")]


def test_first_blocks_on_the_gpu():
    from seventy.model.nemochonk import NemoChonkTextModel

    path = checkpoint_path()
    if path is None:
        pytest.skip("needs the NemoChonk checkpoint")
    top = 8
    cfg = load_config(path)
    nano = cfg.text.family_config
    nano = dataclasses.replace(nano, dsa=dataclasses.replace(nano.dsa, top=top))
    cfg = dataclasses.replace(cfg, text=dataclasses.replace(cfg.text, family_config=nano))
    dev = torch.device("cuda")
    with Checkpoint(path) as ckpt:
        ours = NemoChonkTextModel(cfg, ckpt, dev, torch.float16, layers=BLOCKS)
    oracle = ref.NemoChonkReference(path, ref.Options(threads=max(1, os.cpu_count() // 2)), blocks=BLOCKS)
    oracle.dsa = dict(oracle.dsa, topk=top)
    expected, _ = oracle.forward(PROMPT, ref.SequenceCache())
    blocks = -(-len(PROMPT) // 16)
    cache = ModelCache(cfg.text, num_blocks=blocks + 2, block_size=16, num_slots=2, dtype=torch.float16, device=dev)
    table = list(range(1, blocks + 1))
    rows, start = [], 0
    for end in [9, 20] + list(range(21, len(PROMPT) + 1)):
        step = StepInput.build([SequenceChunk(PROMPT[start:end], start, table, 1, logits="all")], 16, dev)
        rows.append(ours.forward(step, cache)[0].float().cpu())
        start = end
    got = torch.cat(rows)
    diff = (got - expected).abs().max().item()
    scale = expected.abs().max().item()
    print(f"\nGPU blocks={BLOCKS}: max |logit diff| {diff:.3f} (max |logit| {scale:.1f}); "
          f"argmax agree {(got.argmax(-1) == expected.argmax(-1)).float().mean().item():.3f}")
    assert diff < 0.02 * max(scale, 1.0)
    top2 = expected.topk(2, dim=-1).values
    gap = top2[:, 0] - top2[:, 1]
    clear = gap > 2 * diff
    print(f"rows under the gap of {2 * diff:.4f}: {(~clear).nonzero().view(-1).tolist()} (gaps {gap[~clear].tolist()})")
    assert int((~clear).sum()) <= 1
    assert torch.equal(got.argmax(-1)[clear], expected.argmax(-1)[clear])


def test_verify_and_commit_on_the_gpu():
    from seventy.model.nemochonk import NemoChonkTextModel

    path = checkpoint_path()
    if path is None:
        pytest.skip("needs the NemoChonk checkpoint")
    cfg = load_config(path)
    dev = torch.device("cuda")
    with Checkpoint(path) as ckpt:
        ours = NemoChonkTextModel(cfg, ckpt, dev, torch.float16, layers=BLOCKS)
    blocks = -(-len(PROMPT) // 16)
    table = list(range(1, blocks + 1))
    split = 16

    def fresh():
        cache = ModelCache(cfg.text, num_blocks=blocks + 2, block_size=16, num_slots=2, dtype=torch.float16,
                           device=dev)
        ours.forward(StepInput.build([SequenceChunk(PROMPT[:split], 0, table, 1)], 16, dev), cache)
        return cache

    cache = fresh()
    one = [ours.forward(StepInput.build([SequenceChunk([PROMPT[i]], i, table, 1)], 16, dev), cache)[0].float()
           for i in range(split, split + 4)]
    cache2 = fresh()
    step = StepInput.build([SequenceChunk(PROMPT[split : split + 4], split, table, 1, logits="all")], 16, dev)
    stash: dict = {}
    verify = ours.forward(step, cache2, stash=stash)[0].float()
    scale = torch.cat(one).abs().max().item()
    assert (verify - torch.cat(one)).abs().max().item() < 0.01 * scale
    ours.commit(step, cache2, stash, torch.tensor([2], device=dev))
    after = ours.forward(StepInput.build([SequenceChunk([PROMPT[split + 2]], split + 2, table, 1)], 16, dev),
                         cache2)[0].float()
    assert (after - one[2]).abs().max().item() < 0.01 * scale


def test_mtp_layer_on_the_gpu():
    from seventy.model.nemochonk import NemoChonkTextModel
    from seventy.model.nemochonk_mtp import NanoMtpDrafter
    from seventy.model.qwen3_5 import FINAL

    path = checkpoint_path()
    if path is None:
        pytest.skip("needs the NemoChonk checkpoint")
    cfg = load_config(path)
    dev = torch.device("cuda")
    with Checkpoint(path) as ckpt:
        ours = NemoChonkTextModel(cfg, ckpt, dev, torch.float16, layers=BLOCKS)
    drafter = NanoMtpDrafter(path, ours, dev, torch.float16)
    blocks = -(-len(PROMPT) // 16)
    cache = ModelCache(cfg.text, num_blocks=blocks + 2, block_size=16, num_slots=2, dtype=torch.float16, device=dev,
                       extra_attention_layers=(cfg.text.num_layers,))
    step = StepInput.build([SequenceChunk(PROMPT[:-1], 0, list(range(1, blocks + 1)), 1, logits="all")], 16, dev)
    _, captured = ours.forward(step, cache, capture=(FINAL,))
    hidden = captured[FINAL]
    out = drafter.run(torch.tensor(PROMPT[1:], device=dev), hidden, step, cache)
    got = out.float().cpu()
    draft_ids = ours.head_top(out, 1, drafter.head)[0]
    head_ids = ours.head_top(out, 1)[0]
    agree = (draft_ids == head_ids).float().mean().item()
    print(f"\nNVFP4 draft head: argmax equal to the FP16 head's on {agree:.0%} of {len(head_ids)} rows")
    assert drafter.head is not None and agree >= 0.75
    oracle = ref.NemoChonkReference(path, ref.Options(threads=max(1, os.cpu_count() // 2)), blocks=BLOCKS)
    _, expected = oracle.mtp(hidden.float().cpu(), PROMPT[1:], ref.SequenceCache())
    diff = (got - expected).abs().max().item()
    scale = expected.abs().max().item()
    print(f"\nMTP layer on the GPU: max |output diff| {diff:.3f} (max |output| {scale:.1f})")
    assert diff < 0.02 * scale


def test_mtp_overlap_gives_the_same_bits(monkeypatch):
    """The MTP layer with its routed experts on a side stream beside the attention (nemochonk_mtp.MOE_OVERLAP) gives
    the same output bits as with the experts after the attention."""
    from seventy.model import nemochonk_mtp
    from seventy.model.nemochonk import NemoChonkTextModel
    from seventy.model.qwen3_5 import FINAL

    path = checkpoint_path()
    if path is None:
        pytest.skip("needs the NemoChonk checkpoint")
    cfg = load_config(path)
    dev = torch.device("cuda")
    with Checkpoint(path) as ckpt:
        ours = NemoChonkTextModel(cfg, ckpt, dev, torch.float16, layers=BLOCKS)
    drafter = nemochonk_mtp.NanoMtpDrafter(path, ours, dev, torch.float16)
    blocks = -(-len(PROMPT) // 16)
    cache = ModelCache(cfg.text, num_blocks=blocks + 2, block_size=16, num_slots=2, dtype=torch.float16, device=dev,
                       extra_attention_layers=(cfg.text.num_layers,))
    step = StepInput.build([SequenceChunk(PROMPT[:-1], 0, list(range(1, blocks + 1)), 1, logits="all")], 16, dev)
    _, captured = ours.forward(step, cache, capture=(FINAL,))
    hidden = captured[FINAL]
    tokens = torch.tensor(PROMPT[1:], device=dev)
    outs = {}
    for overlap in (False, True, False):
        monkeypatch.setattr(nemochonk_mtp, "MOE_OVERLAP", overlap)
        outs.setdefault(overlap, []).append(drafter.run(tokens, hidden, step, cache).clone())
    assert torch.equal(outs[False][0], outs[False][1])
    assert torch.equal(outs[True][0], outs[False][0])


def test_decode_graphs_match_eager():
    """Decode steps of two sequences through the CUDA graphs (seventy.engine.graphs.DecodeGraphs) give the logits of
    the same steps run eagerly."""
    from seventy.engine.graphs import DecodeGraphs
    from seventy.model.nemochonk import NemoChonkTextModel

    path = checkpoint_path()
    if path is None:
        pytest.skip("needs the NemoChonk checkpoint")
    cfg = load_config(path)
    dev = torch.device("cuda")
    with Checkpoint(path) as ckpt:
        ours = NemoChonkTextModel(cfg, ckpt, dev, torch.float16, layers=BLOCKS)
    tables = [[1, 2, 3, 4], [5, 6, 7, 8]]
    prompts = [PROMPT[:12], PROMPT[3:20]]

    def prefill():
        cache = ModelCache(cfg.text, num_blocks=10, block_size=16, num_slots=3, dtype=torch.float16, device=dev)
        for b in range(2):
            ours.forward(StepInput.build([SequenceChunk(prompts[b], 0, tables[b], b)], 16, dev), cache)
        return cache

    cache = prefill()
    eager = []
    for i in range(3):
        chunks = [SequenceChunk([PROMPT[i]], len(prompts[b]) + i, tables[b], b) for b in range(2)]
        eager.append(ours.forward(StepInput.build(chunks, 16, dev), cache)[0].float())
    cache = prefill()
    graphs = DecodeGraphs(ours, cache, dev, max_blocks_per_seq=4, buckets=(2,))
    graphs.capture()
    updates = graphs.table_updates([(b, tables[b], (b, 0)) for b in range(2)])
    for i in range(3):
        payload = [(PROMPT[i], len(prompts[b]) + i, b, 0) for b in range(2)]
        got = graphs.run(payload, updates if i == 0 else []).float()
        scale = eager[i].abs().max().item()
        assert (got - eager[i]).abs().max().item() < 1e-3 * scale


def test_long_prefill_with_sparse_selection():
    """A prefill of 700 rows with the indexer top at 128: the selection runs in parts (DSAMixer.select) and agrees
    with the FP32 reference on the last rows."""
    from seventy.model.nemochonk import NemoChonkTextModel

    path = checkpoint_path()
    if path is None:
        pytest.skip("needs the NemoChonk checkpoint")
    top = 128
    cfg = load_config(path)
    nano = cfg.text.family_config
    nano = dataclasses.replace(nano, dsa=dataclasses.replace(nano.dsa, top=top))
    cfg = dataclasses.replace(cfg, text=dataclasses.replace(cfg.text, family_config=nano))
    dev = torch.device("cuda")
    with Checkpoint(path) as ckpt:
        ours = NemoChonkTextModel(cfg, ckpt, dev, torch.float16, layers=BLOCKS)
    g = torch.Generator().manual_seed(1)
    prompt = [1] + torch.randint(1000, 60000, (699,), generator=g).tolist()
    blocks = -(-len(prompt) // 16)
    cache = ModelCache(cfg.text, num_blocks=blocks + 2, block_size=16, num_slots=2, dtype=torch.float16, device=dev)
    step = StepInput.build([SequenceChunk(prompt, 0, list(range(1, blocks + 1)), 1, logits="all")], 16, dev)
    got = ours.forward(step, cache)[0].float().cpu()[-8:]
    oracle = ref.NemoChonkReference(path, ref.Options(threads=max(1, os.cpu_count() // 2), fp8_indexer=True),
                                    blocks=BLOCKS)
    oracle.dsa = dict(oracle.dsa, topk=top)
    expected = oracle.forward(prompt, ref.SequenceCache())[0][-8:]
    diff = (got - expected).abs().max().item()
    scale = expected.abs().max().item()
    print(f"\nprefill of 700 rows, top {top}: max |logit diff| {diff:.3f} of {scale:.1f}")
    assert diff < 0.03 * scale
