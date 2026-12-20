"""The llama family (dense MiniCPM5-2B and -1B: LlamaForCausalLM) on MiniCPM5's text model, against transformers'
LlamaForCausalLM on a small model with random BF16 weights: FP32 on the CPU, and FP16 on one GPU with the attention
kernels for heads of 128 (no gate)."""

import json

import pytest
import torch

from seventy.checkpoint import Checkpoint
from seventy.config import load_config
from seventy.engine.cache import ModelCache
from seventy.engine.step import SequenceChunk, StepInput
from seventy.model.minicpm5 import MiniCPM5TextModel

PROMPT = [5, 77, 12, 200, 31, 9, 140, 66, 3, 250, 18, 99, 41, 7, 123, 64, 2, 180, 55, 11, 90, 33]
SMALL = dict(vocab_size=256, hidden_size=256, intermediate_size=512, num_hidden_layers=3, num_attention_heads=8,
             num_key_value_heads=2, head_dim=128, max_position_embeddings=512, rms_norm_eps=1e-6,
             rope_theta=5000000.0, tie_word_embeddings=False)


def llama_checkpoint(path):
    """A small transformers LlamaForCausalLM with random weights rounded to BF16, saved as a Hugging Face folder."""
    from safetensors.torch import save_file
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(**SMALL)
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    model = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_((torch.randn_like(p) * (0.2 if "norm" in name else 0.06) + (1.0 if "norm" in name else 0.0))
                    .bfloat16().float())
    save_file({k: v.bfloat16().contiguous() for k, v in model.state_dict().items()}, str(path / "model.safetensors"))
    raw = dict(SMALL, architectures=["LlamaForCausalLM"], model_type="llama", torch_dtype="bfloat16",
               eos_token_id=[1], hidden_act="silu", attention_bias=False, mlp_bias=False)
    (path / "config.json").write_text(json.dumps(raw))
    return model


def logits_of(model, cfg, device, dtype, kv_dtype=None):
    cache = ModelCache(cfg.text, num_blocks=8, block_size=16, num_slots=2, dtype=dtype, device=device,
                       par=model.par, kv_dtype=kv_dtype)
    split = len(PROMPT) - 4
    table = [5, 1, 6]
    step = StepInput.build([SequenceChunk(PROMPT[:split], 0, table, 1, logits="all")], 16, device)
    rows = [model.forward(step, cache)[0].float().cpu()]
    for i in range(split, len(PROMPT)):
        step = StepInput.build([SequenceChunk([PROMPT[i]], i, table, 1)], 16, device)
        rows.append(model.forward(step, cache)[0].float().cpu())
    return torch.cat(rows)


def test_llama_matches_transformers_on_the_cpu(tmp_path):
    ref = llama_checkpoint(tmp_path)
    cfg = load_config(tmp_path)
    assert cfg.family == "llama" and not cfg.text.is_moe and not cfg.text.family_config.gated_attention
    with Checkpoint(tmp_path) as ckpt:
        ours = MiniCPM5TextModel(cfg, ckpt, "cpu", torch.float32, keep_dense=True)
    with torch.inference_mode():
        expected = ref(torch.tensor([PROMPT])).logits[0].float()
    got = logits_of(ours, cfg, "cpu", torch.float32)
    assert (got - expected).abs().max().item() < 1e-4 * max(expected.abs().max().item(), 1.0)


@pytest.mark.gpu
def test_llama_matches_transformers_on_the_gpu(tmp_path):
    from seventy.ops import attention_hd

    if not torch.cuda.is_available() or not attention_hd.fits(128):
        pytest.skip("needs a GPU and the kernel library")
    ref = llama_checkpoint(tmp_path)
    cfg = load_config(tmp_path)
    with Checkpoint(tmp_path) as ckpt:
        ours = MiniCPM5TextModel(cfg, ckpt, torch.device("cuda"), torch.float16)
    with torch.inference_mode():
        expected = ref(torch.tensor([PROMPT])).logits[0].float()
    got = logits_of(ours, cfg, torch.device("cuda"), torch.float16, torch.float16)
    assert (got - expected).abs().max().item() < 1e-2 * max(expected.abs().max().item(), 1.0)
    assert torch.equal(got.argmax(-1), expected.argmax(-1))
