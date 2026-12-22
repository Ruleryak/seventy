"""The MiniCPM5 MoE text model with the first SEVENTY_TEST_MINICPM5_LAYERS layers (default 3: the dense layer and two
MoE layers) of the real checkpoint (openbmb/MiniCPM5-15B-A2.5B in the Hugging Face cache, or the folder in
SEVENTY_TEST_MINICPM5_MODEL) against transformers' MiniCPM5 (a transformers with models/minicpm5_moe, after 5.24),
both in FP32 on the CPU with the same BF16 weights. Needs about 20 GiB of free host memory."""

import json
import os
from pathlib import Path

import pytest
import torch
from huggingface_hub.errors import LocalEntryNotFoundError

from conftest import available_memory
from seventy.checkpoint import Checkpoint
from seventy.config import load_config
from seventy.engine.cache import ModelCache
from seventy.engine.step import SequenceChunk, StepInput
from seventy.model.minicpm5 import MiniCPM5TextModel

NEED_MEMORY = 20 << 30
LAYERS = int(os.environ.get("SEVENTY_TEST_MINICPM5_LAYERS", "3"))
PROMPT = [130072, 8448, 220, 2928, 357, 285, 6918, 304, 8181, 47, 18925, 304, 834, 11546, 35, 130073, 220, 130072,
          77524, 220, 1741, 1178, 4219, 947, 15046, 35, 25071, 3212, 9467, 5863]

pytestmark = [
    pytest.mark.model,
    pytest.mark.slow,
    pytest.mark.skipif(available_memory() < NEED_MEMORY,
                       reason=f"needs about {NEED_MEMORY >> 30} GiB of free host memory"),
]


@pytest.fixture(scope="module")
def minicpm5_model_path():
    given = os.environ.get("SEVENTY_TEST_MINICPM5_MODEL")
    if given:
        return Path(given)
    from huggingface_hub import snapshot_download

    try:
        path = Path(snapshot_download("openbmb/MiniCPM5-15B-A2.5B", local_files_only=True))
    except LocalEntryNotFoundError:
        pytest.skip("openbmb/MiniCPM5-15B-A2.5B is not in the Hugging Face cache")
    if not (path / "model.safetensors.index.json").is_file():
        pytest.skip("the MiniCPM5 checkpoint is not complete")
    return path


def hf_reference(path: Path, layers: int):
    """transformers' MiniCPM5 with the first `layers` layers of the checkpoint, FP32."""
    mod = pytest.importorskip("transformers.models.minicpm5_moe.modeling_minicpm5_moe")
    from transformers.models.minicpm5_moe.configuration_minicpm5_moe import MiniCPM5MoeConfig

    raw = json.loads((path / "config.json").read_text())
    raw["num_hidden_layers"] = layers
    for k in ("architectures", "torch_dtype", "transformers_version", "_name_or_path", "use_gated_attention"):
        raw.pop(k, None)
    cfg = MiniCPM5MoeConfig(**raw)
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    with torch.device("meta"):
        model = mod.MiniCPM5MoeForCausalLM(cfg)
    model.to_empty(device="cpu")
    model.model.rotary_emb = mod.MiniCPM5MoeRotaryEmbedding(cfg)
    state = {}
    with Checkpoint(path) as ckpt:
        for name in model.state_dict():
            if name.endswith("self_attn.q_gate_proj.weight"):
                state[name] = ckpt.tensor(name.replace("q_gate_proj", "q_proj")).float()
            elif name.endswith("mlp.experts.gate_up_proj"):
                base = name[: -len(".gate_up_proj")]
                state[name] = torch.stack([torch.cat((ckpt.tensor(f"{base}.{e}.gate_proj.weight"),
                                                      ckpt.tensor(f"{base}.{e}.up_proj.weight"))).float()
                                           for e in range(cfg.n_routed_experts)])
            elif name.endswith("mlp.experts.down_proj"):
                base = name[: -len(".down_proj")]
                state[name] = torch.stack([ckpt.tensor(f"{base}.{e}.down_proj.weight").float()
                                           for e in range(cfg.n_routed_experts)])
            else:
                state[name] = ckpt.tensor(name).float()
    model.load_state_dict(state, strict=True)
    return model.eval()


def test_first_layers_match_transformers(minicpm5_model_path):
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    cfg = load_config(minicpm5_model_path)
    with Checkpoint(minicpm5_model_path) as ckpt:
        ours = MiniCPM5TextModel(cfg, ckpt, "cpu", torch.float32, layers=LAYERS, keep_dense=True)
    ref = hf_reference(minicpm5_model_path, LAYERS)
    with torch.inference_mode():
        expected = ref(torch.tensor([PROMPT])).logits[0].float()
    cache = ModelCache(cfg.text, num_blocks=8, block_size=16, num_slots=2, dtype=torch.float32, device="cpu")
    split = len(PROMPT) - 4
    table = [5, 1, 6]
    step = StepInput.build([SequenceChunk(PROMPT[:split], 0, table, 1, logits="all")], 16, "cpu")
    rows = [ours.forward(step, cache)[0]]
    for i in range(split, len(PROMPT)):
        step = StepInput.build([SequenceChunk([PROMPT[i]], i, table, 1)], 16, "cpu")
        rows.append(ours.forward(step, cache)[0])
    got = torch.cat(rows)
    diff = (got - expected).abs().max().item()
    scale = expected.abs().max().item()
    print(f"\nlayers={LAYERS} max |logit diff| {diff:.2e} (max |logit| {scale:.1f})")
    assert diff < 2e-3 * max(scale, 1.0), (diff, scale)
    assert torch.equal(got.argmax(-1), expected.argmax(-1))
