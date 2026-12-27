"""seventy's NemoChonk text model (seventy/model/nemochonk.py) against the FP32 reference
(tests/nemochonk_reference.py), both in FP32 on the CPU, with the first SEVENTY_TEST_NANO_BLOCKS blocks (default 4:
two GDP blocks with a dense FFN, a GDP block alone and a sparse-attention block with the latent MoE) of the real
checkpoint. The prompt runs in chunks with decode steps after them; a second run uses a top of 8 tokens for the
indexer, so that the sparse selection runs on a short prompt. A speculative verify step with a commit must equal
decoding one token at a time. Needs the checkpoint (SEVENTY_TEST_NANO_MODEL, else
mistralai/NemoChonk-Nano-95B-A7B-Preview in the Hugging Face cache)."""

import dataclasses
import os
from pathlib import Path

import pytest
import torch
from huggingface_hub.errors import LocalEntryNotFoundError

import nemochonk_reference as ref
from seventy.checkpoint import Checkpoint
from seventy.config import load_config
from seventy.engine.cache import ModelCache
from seventy.engine.step import SequenceChunk, StepInput

REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
BLOCKS = int(os.environ.get("SEVENTY_TEST_NANO_BLOCKS", "4"))
PROMPT = [1, 1784, 6233, 1394, 1032, 1050, 1395, 1032, 1052, 1046, 1531, 5765, 13573, 1307, 1278, 1838, 1307,
          5498, 1395, 1278, 6233, 1294, 21015, 1063, 1531]

pytestmark = [pytest.mark.model, pytest.mark.slow]


def checkpoint_path() -> Path | None:
    """SEVENTY_TEST_NANO_MODEL, else the snapshot in the Hugging Face cache (None when neither is complete)."""
    override = os.environ.get("SEVENTY_TEST_NANO_MODEL")
    if override:
        return Path(override)
    try:
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download(REPO, local_files_only=True))
    except LocalEntryNotFoundError:
        return None
    return path if len(list(path.glob("consolidated-*.safetensors"))) == 4 else None


@pytest.fixture(scope="module")
def setup():
    path = checkpoint_path()
    if path is None:
        pytest.skip(f"needs the {REPO} checkpoint")
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    cfg = load_config(path)
    with Checkpoint(path) as ckpt:
        from seventy.model.nemochonk import NemoChonkTextModel

        ours = NemoChonkTextModel(cfg, ckpt, "cpu", torch.float32, layers=BLOCKS)
    oracle = ref.NemoChonkReference(path, ref.Options(threads=max(1, os.cpu_count() // 2)), blocks=BLOCKS)
    return cfg, ours, oracle


def with_top(cfg, ours, oracle, top: int):
    """The config, the model and the reference with the indexer's top set to top."""
    nano = cfg.text.family_config
    nano = dataclasses.replace(nano, dsa=dataclasses.replace(nano.dsa, top=top))
    cfg = dataclasses.replace(cfg, text=dataclasses.replace(cfg.text, family_config=nano))
    for layer in ours.layers:
        if layer.kind != "linear_attention":
            layer.mixer.top = top
    oracle.dsa = dict(oracle.dsa, topk=top)
    return cfg


def run(ours, cfg, prompt: list[int], splits: list[int]) -> torch.Tensor:
    """Logits of every row: the prompt in chunks that end at splits, then one token per step."""
    blocks = -(-len(prompt) // 16)
    cache = ModelCache(cfg.text, num_blocks=blocks + 2, block_size=16, num_slots=2, dtype=torch.float32, device="cpu")
    table = list(range(1, blocks + 1))
    rows, start = [], 0
    for end in splits + list(range(splits[-1] + 1, len(prompt) + 1)):
        step = StepInput.build([SequenceChunk(prompt[start:end], start, table, 1, logits="all")], 16, "cpu")
        rows.append(ours.forward(step, cache)[0])
        start = end
    return torch.cat(rows)


def compare(cfg, ours, oracle, prompt, splits):
    expected, _ = oracle.forward(prompt, ref.SequenceCache())
    got = run(ours, cfg, prompt, splits)
    diff = (got - expected).abs().max().item()
    scale = expected.abs().max().item()
    print(f"\nblocks={BLOCKS} tokens={len(prompt)} max |logit diff| {diff:.2e} (max |logit| {scale:.1f})")
    assert diff < 1e-3 * max(scale, 1.0), (diff, scale)
    assert torch.equal(got.argmax(-1), expected.argmax(-1))


def test_dense_attention(setup):
    cfg, ours, oracle = setup
    compare(cfg, ours, oracle, PROMPT, [7, 19])


def test_sparse_selection(setup):
    cfg, ours, oracle = setup
    small = with_top(cfg, ours, oracle, 8)
    try:
        compare(small, ours, oracle, PROMPT, [5, 13])
    finally:
        with_top(cfg, ours, oracle, cfg.text.family_config.dsa.top)


def test_verify_commit_equals_decoding(setup):
    cfg, ours, _ = setup
    blocks = -(-len(PROMPT) // 16)
    split = 16

    def fresh():
        cache = ModelCache(cfg.text, num_blocks=blocks + 2, block_size=16, num_slots=2, dtype=torch.float32,
                           device="cpu")
        table = list(range(1, blocks + 1))
        ours.forward(StepInput.build([SequenceChunk(PROMPT[:split], 0, table, 1)], 16, "cpu"), cache)
        return cache, table

    cache, table = fresh()
    one = []
    for i in range(split, split + 4):
        one.append(ours.forward(StepInput.build([SequenceChunk([PROMPT[i]], i, table, 1)], 16, "cpu"), cache)[0])
    cache2, _ = fresh()
    step = StepInput.build([SequenceChunk(PROMPT[split : split + 4], split, table, 1, logits="all")], 16, "cpu")
    stash: dict = {}
    verify = ours.forward(step, cache2, stash=stash)[0]
    assert (verify - torch.cat(one)).abs().max().item() < 1e-4
    ours.commit(step, cache2, stash, torch.tensor([2]))
    after = ours.forward(StepInput.build([SequenceChunk([PROMPT[split + 2]], split + 2, table, 1)], 16, "cpu"),
                         cache2)[0]
    assert (after - one[2]).abs().max().item() < 1e-4


def test_mtp_layer(setup):
    from seventy.model.nemochonk_mtp import NanoMtpDrafter
    from seventy.model.qwen3_5 import FINAL

    cfg, ours, oracle = setup
    path = checkpoint_path()
    drafter = NanoMtpDrafter(path, ours, "cpu", torch.float32)
    blocks = -(-len(PROMPT) // 16)
    cache = ModelCache(cfg.text, num_blocks=blocks + 2, block_size=16, num_slots=2, dtype=torch.float32, device="cpu",
                       extra_attention_layers=(cfg.text.num_layers,))
    table = list(range(1, blocks + 1))
    step = StepInput.build([SequenceChunk(PROMPT[:-1], 0, table, 1, logits="all")], 16, "cpu")
    _, captured = ours.forward(step, cache, capture=(FINAL,))
    hidden = captured[FINAL]
    got = drafter.run(torch.tensor(PROMPT[1:]), hidden, step, cache)
    expected_logits, expected = oracle.mtp(hidden, PROMPT[1:], ref.SequenceCache())
    diff = (got - expected).abs().max().item()
    print(f"\nMTP layer: max |output diff| {diff:.2e} (max |output| {expected.abs().max().item():.1f})")
    assert diff < 1e-3 * max(expected.abs().max().item(), 1.0)
    assert torch.equal(ours.logits(got).argmax(-1), expected_logits.argmax(-1))
