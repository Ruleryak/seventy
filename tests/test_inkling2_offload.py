"""Expert offload of Inkling 2 (--expert-offload, seventy/model/moe.py Inkling2MoE): with half of the experts in
pinned host memory, the banks of the prefill stage (a step of 90 tokens, in the visit order of the loop core), the
GPU slots of the expert cache (a step of 40 tokens) and the decode steps give the same bits as the experts on the
GPU. Two runs of the same steps give the same bits (decode steps too: the message gates and the attention add their
partial sums in a fixed order). The checkpoint's first SEVENTY_TEST_INKLING_OFFLOAD_LAYERS layers (default 8: the
loop core's first two layers run 3 times), one GPU."""

import gc
import os

import pytest
import torch
from huggingface_hub.errors import LocalEntryNotFoundError

from seventy.ops import kernels_available

pytestmark = [pytest.mark.gpu, pytest.mark.model,
              pytest.mark.skipif(not (torch.cuda.is_available() and kernels_available()),
                                 reason="needs a CUDA GPU and the kernel library")]

LAYERS = int(os.environ.get("SEVENTY_TEST_INKLING_OFFLOAD_LAYERS", "8"))
PROMPT = [371, 157021, 161319, 220, 32329, 160581, 82, 150053, 149876, 161703, 153350, 13, 151337, 150332, 160358,
          149914, 149881, 149876, 151290, 193381, 36026, 30, 220, 80730] * 4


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


def run(offload: float, path) -> tuple[torch.Tensor, dict]:
    """The logits of prompts of 90 tokens (the MoE's large path) and 40 tokens (its small path), then of 6 decode
    steps of both sequences, with the share offload of the experts in host memory; and facts about the layers'
    experts. The model's modules refer to each other, so a garbage collection gives its GPU memory back before the
    next load."""
    from seventy.engine.cache import ModelCache
    from seventy.engine.step import SequenceChunk, StepInput
    from seventy.engine.worker import load_shard
    from seventy.model import moe

    dev = torch.device("cuda", 0)
    cfg, model = load_shard(str(path), 0, 1, dev, torch.float16, layers=LAYERS, expert_offload=offload, vision=False)
    bs = 16
    cache = ModelCache(cfg.text, 20, bs, 3, torch.float16, dev)
    tables = [list(range(1, 9)), list(range(9, 17))]
    split = [len(PROMPT) - 6, 40]
    step = StepInput.build([SequenceChunk(PROMPT[: split[0]], 0, tables[0], 1, logits="all")], bs, dev)
    rows = [model.forward(step, cache)[0].float().cpu()]
    step = StepInput.build([SequenceChunk(PROMPT[: split[1]], 0, tables[1], 2, logits="all")], bs, dev)
    rows.append(model.forward(step, cache)[0].float().cpu())
    for i in range(6):
        step = StepInput.build([SequenceChunk([PROMPT[n + i]], n + i, t, s + 1)
                                for s, (n, t) in enumerate(zip(split, tables))], bs, dev)
        rows.append(model.forward(step, cache)[0].float().cpu())
    mlps = [layer.mlp for layer in model.layers]
    facts = {"host": [m.gate_up.host is not None for m in mlps],
             "cached": [m.cache is not None for m in mlps],
             "movable": [m.offloadable for m in mlps],
             "staged": model.prefill_stage is not None and len(model.prefill_stage.layers),
             "order": model.prefill_stage.order if model.prefill_stage is not None else None}
    moe.EXPERT_OFFLOAD = 0.0
    del model, cache, mlps, step
    gc.collect()
    torch.cuda.empty_cache()
    return torch.cat(rows), facts


@pytest.mark.parametrize("source", ["checkpoint", "gguf"])
def test_offloaded_experts_give_the_same_logits(source):
    """The official checkpoint (NVFP4 experts), and a GGUF folder (SEVENTY_TEST_INKLING_GGUF, for example a Q4_K_M
    build: K-quant experts on the exact GGUF kernels; an NVFP4 build: NVFP4 stacks)."""
    from pathlib import Path

    if source == "gguf":
        path = Path(os.environ["SEVENTY_TEST_INKLING_GGUF"]) if os.environ.get("SEVENTY_TEST_INKLING_GGUF") else None
    else:
        path = checkpoint_path()
    if path is None:
        pytest.skip(f"needs the Inkling 2 Mini {source} (SEVENTY_TEST_INKLING_MODEL, SEVENTY_TEST_INKLING_GGUF)")
    want, plain = run(0.0, path)
    got, off = run(0.5, path)
    assert not any(plain["host"]) and plain["staged"] is False
    assert any(off["host"]) and off["host"] == off["movable"] == off["cached"]
    assert off["staged"] == sum(off["host"])
    if source == "checkpoint" and LAYERS == 8:
        assert all(off["host"]) and off["order"] == list(range(6)) + [6, 7] * 3
    assert torch.equal(got, want)


def test_decode_steps_are_repeatable():
    """Two runs of the same prompts and decode steps give the same logits, bit for bit."""
    path = checkpoint_path()
    if path is None:
        pytest.skip("needs the Inkling 2 Mini checkpoint (SEVENTY_TEST_INKLING_MODEL)")
    first, _ = run(0.0, path)
    again, _ = run(0.0, path)
    assert torch.equal(again, first)
