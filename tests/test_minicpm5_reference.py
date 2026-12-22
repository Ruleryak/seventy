"""The MiniCPM5 MoE text model (seventy/model/minicpm5.py) against the transformers implementation, both in FP32 on
the CPU, on a small model with random BF16 weights saved in the names of the Hugging Face checkpoints (q_proj with
the query and gate rows of each head, one tensor per expert). Needs transformers 5.25.0 (the reference extra), the
first release with models/minicpm5_moe."""

import json

import pytest
import torch

from conftest import minicpm5_reference_module
from seventy.checkpoint import Checkpoint
from seventy.config import load_config
from seventy.engine.cache import ModelCache
from seventy.engine.step import SequenceChunk, StepInput
from seventy.model.minicpm5 import MiniCPM5TextModel

PROMPT = [5, 77, 12, 200, 31, 9, 140, 66, 3, 250, 18, 99, 41, 7, 123, 64, 2, 180, 55, 11, 90, 33]

SMALL = dict(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
             num_key_value_heads=2, head_dim=32, n_routed_experts=8, num_experts_per_tok=3, moe_intermediate_size=64,
             n_shared_experts=1, routed_scaling_factor=2.5, max_position_embeddings=512, rms_norm_eps=1e-6,
             rope_theta=10000.0, first_k_dense_replace=1)


def hf_model(**over):
    """A small transformers MiniCPM5MoeForCausalLM with random weights rounded to BF16 (FP32 values)."""
    mod = minicpm5_reference_module()
    from transformers.models.minicpm5_moe.configuration_minicpm5_moe import MiniCPM5MoeConfig

    cfg = MiniCPM5MoeConfig(**{**SMALL, **over})
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    torch.manual_seed(0)
    model = mod.MiniCPM5MoeForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_((torch.randn_like(p) * (0.5 if "norm" in name else 0.08) + (1.0 if "norm" in name else 0.0))
                    .bfloat16().float())
        for layer in model.model.layers:
            gate = getattr(layer.mlp, "gate", None)
            if gate is not None and hasattr(gate, "e_score_correction_bias"):
                gate.e_score_correction_bias.copy_((torch.randn_like(gate.e_score_correction_bias) * 0.3).float())
    return model, cfg


def save_checkpoint(model, cfg, path):
    """The model in the files of a Hugging Face MiniCPM5 checkpoint: config.json and model.safetensors (BF16)."""
    from safetensors.torch import save_file

    out = {}
    for name, t in model.state_dict().items():
        if name.endswith("self_attn.q_gate_proj.weight"):
            out[name.replace("q_gate_proj", "q_proj")] = t
        elif name.endswith("mlp.experts.gate_up_proj"):
            base = name[: -len(".gate_up_proj")]
            w = cfg.moe_intermediate_size
            for e in range(t.shape[0]):
                out[f"{base}.{e}.gate_proj.weight"] = t[e, :w]
                out[f"{base}.{e}.up_proj.weight"] = t[e, w:]
        elif name.endswith("mlp.experts.down_proj"):
            base = name[: -len(".down_proj")]
            for e in range(t.shape[0]):
                out[f"{base}.{e}.down_proj.weight"] = t[e]
        else:
            out[name] = t
    dtype = {k: (v.float() if k.endswith("e_score_correction_bias") else v.bfloat16()).contiguous()
             for k, v in out.items()}
    save_file(dtype, str(path / "model.safetensors"))
    raw = {k: v for k, v in SMALL.items()}
    raw.update(architectures=["MiniCPM5MoEForCausalLM"], model_type="minicpm5_moe", torch_dtype="bfloat16",
               eos_token_id=[1, 2], use_gated_attention=True, hidden_act="silu", tie_word_embeddings=False,
               n_group=1, topk_group=1, norm_topk_prob=True)
    (path / "config.json").write_text(json.dumps(raw))


def run(model, cfg, prompt):
    """Logits of every prompt row: a prefill of all but the last 4 tokens, then one decode step per token."""
    cache = ModelCache(cfg.text, num_blocks=8, block_size=16, num_slots=2, dtype=torch.float32, device="cpu",
                       par=model.par)
    split = len(prompt) - 4
    table = [5, 1, 6]
    step = StepInput.build([SequenceChunk(prompt[:split], 0, table, 1, logits="all")], 16, "cpu")
    rows = [model.forward(step, cache)[0]]
    for i in range(split, len(prompt)):
        step = StepInput.build([SequenceChunk([prompt[i]], i, table, 1)], 16, "cpu")
        rows.append(model.forward(step, cache)[0])
    return torch.cat(rows)


@pytest.mark.parametrize("over", [{}, dict(n_group=4, topk_group=2)])
def test_prefill_and_decode_match_transformers(tmp_path, over):
    ref, hf_cfg = hf_model(**over)
    save_checkpoint(ref, hf_cfg, tmp_path)
    if over:
        raw = json.loads((tmp_path / "config.json").read_text())
        (tmp_path / "config.json").write_text(json.dumps({**raw, **over}))
    cfg = load_config(tmp_path)
    assert cfg.family == "minicpm5" and cfg.text.family_config.dense_layers == (0,)
    with Checkpoint(tmp_path) as ckpt:
        ours = MiniCPM5TextModel(cfg, ckpt, "cpu", torch.float32, keep_dense=True)
    with torch.inference_mode():
        expected = ref(torch.tensor([PROMPT])).logits[0].float()
    got = run(ours, cfg, PROMPT)
    assert got.shape == expected.shape
    diff = (got - expected).abs().max().item()
    scale = expected.abs().max().item()
    assert diff < 1e-4 * max(scale, 1.0), (diff, scale)
    assert torch.equal(got.argmax(-1), expected.argmax(-1))


def test_hidden_states_of_captured_layers_match_transformers(tmp_path):
    """forward(capture=...) gives the residual stream after a layer: transformers' hidden_states[layer + 1] (the
    target features of a DSpark or DFlash2 drafter)."""
    ref, hf_cfg = hf_model()
    save_checkpoint(ref, hf_cfg, tmp_path)
    cfg = load_config(tmp_path)
    with Checkpoint(tmp_path) as ckpt:
        ours = MiniCPM5TextModel(cfg, ckpt, "cpu", torch.float32, keep_dense=True)
    with torch.inference_mode():
        hidden = ref(torch.tensor([PROMPT]), output_hidden_states=True).hidden_states
    cache = ModelCache(cfg.text, num_blocks=4, block_size=16, num_slots=1, dtype=torch.float32, device="cpu")
    step = StepInput.build([SequenceChunk(PROMPT, 0, [0, 1], 0)], 16, "cpu")
    _, captured = ours.forward(step, cache, capture=(0, 1))
    for layer in (0, 1):
        assert torch.allclose(captured[layer].float(), hidden[layer + 1][0].float(), atol=1e-4, rtol=1e-4)


GPU_SIZES = dict(hidden_size=256, intermediate_size=512, num_attention_heads=8, num_key_value_heads=2, head_dim=128,
                 moe_intermediate_size=128, n_routed_experts=16, num_experts_per_tok=4)


def gpu_logits(model, cfg, kv: str) -> torch.Tensor:
    """run() on the GPU with a KV cache in kv (int8 or float16)."""
    dev = torch.device("cuda")
    cache = ModelCache(cfg.text, num_blocks=8, block_size=16, num_slots=2, dtype=torch.float16, device=dev,
                       par=model.par, kv_dtype=getattr(torch, kv))
    split = len(PROMPT) - 4
    table = [5, 1, 6]
    step = StepInput.build([SequenceChunk(PROMPT[:split], 0, table, 1, logits="all")], 16, dev)
    rows = [model.forward(step, cache)[0].float().cpu()]
    for i in range(split, len(PROMPT)):
        step = StepInput.build([SequenceChunk([PROMPT[i]], i, table, 1)], 16, dev)
        rows.append(model.forward(step, cache)[0].float().cpu())
    return torch.cat(rows)


@pytest.mark.gpu
def test_gpu_kernels_match_transformers(tmp_path, monkeypatch):
    """The model on one GPU in FP16 (attention kernels for heads of 128, the MoE kernels with FP16 experts): with an
    FP16 KV cache against transformers in FP32 on the CPU; with an INT8 KV cache against the PyTorch attention of
    seventy (FP32 products) on its own INT8 cache: the median row and the argmax of 90 % of the rows (in this random
    model a few rows react strongly to the FP16 rounding of the kernels' keys and probabilities)."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from seventy.ops import attention_hd

    if not attention_hd.fits(128):
        pytest.skip("needs the kernel library")
    ref, hf_cfg = hf_model(**GPU_SIZES)
    save_checkpoint(ref, hf_cfg, tmp_path)
    raw = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps({**raw, **GPU_SIZES}))
    cfg = load_config(tmp_path)
    with Checkpoint(tmp_path) as ckpt:
        ours = MiniCPM5TextModel(cfg, ckpt, torch.device("cuda"), torch.float16)
    with torch.inference_mode():
        expected = ref(torch.tensor([PROMPT])).logits[0].float()
    got = gpu_logits(ours, cfg, "float16")
    scale = expected.abs().max().item()
    assert (got - expected).abs().max().item() < 1e-2 * max(scale, 1.0)
    assert torch.equal(got.argmax(-1), expected.argmax(-1))
    got = gpu_logits(ours, cfg, "int8")
    monkeypatch.setattr(attention_hd, "fits", lambda head_dim: False)
    want = gpu_logits(ours, cfg, "int8")
    rows = (got - want).abs().max(-1).values
    assert rows.median().item() < 1e-2 * max(scale, 1.0), rows
    assert (got.argmax(-1) == want.argmax(-1)).float().mean().item() >= 0.9


@pytest.mark.gpu
def test_engine_greedy_matches_transformers(tmp_path):
    """The engine (CUDA graphs, FP16 KV cache) gives transformers' greedy tokens on the small model, for three
    prompts at once and with the decode graphs off."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from seventy.engine.engine import Engine, EngineConfig
    from seventy.engine.sampling import SamplingParams
    from seventy.ops import attention_hd

    if not attention_hd.fits(128):
        pytest.skip("needs the kernel library")
    ref, hf_cfg = hf_model(**GPU_SIZES)
    save_checkpoint(ref, hf_cfg, tmp_path)
    raw = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps({**raw, **GPU_SIZES, "eos_token_id": [255]}))
    prompts = [PROMPT, PROMPT[3:17], [9, 8, 7, 6, 5, 4, 3]]
    expected = []
    with torch.inference_mode():
        for p in prompts:
            ids = torch.tensor([p])
            for _ in range(12):
                ids = torch.cat((ids, ref(ids).logits[:, -1:].argmax(-1)), dim=1)
            expected.append(ids[0, len(p):].tolist())
    params = SamplingParams(max_tokens=12, temperature=0.0, ignore_eos=True)
    for graphs in (True, False):
        eng = Engine(EngineConfig(model=str(tmp_path), max_num_seqs=4, max_model_len=512, kv_dtype="fp16",
                                  cuda_graphs=graphs, gpu_memory_utilization=0.5, activation_reserve_gib=1.0))
        try:
            got = eng.generate(prompts, params)
        finally:
            eng.close()
        assert got == expected, graphs


@pytest.mark.gpu
def test_engine_measures_its_reserve_with_a_context_shorter_than_the_prefill_budget(tmp_path):
    """With a longest context (512 tokens) below the prefill budget (8192 tokens), the engine measures the
    activation reserve with prompts that fit the context, the most that one prompt step of 4 streams can take, and
    then serves."""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from seventy.engine.engine import Engine, EngineConfig
    from seventy.engine.sampling import SamplingParams
    from seventy.ops import attention_hd

    if not attention_hd.fits(128):
        pytest.skip("needs the kernel library")
    ref, hf_cfg = hf_model(**GPU_SIZES)
    save_checkpoint(ref, hf_cfg, tmp_path)
    raw = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps({**raw, **GPU_SIZES, "eos_token_id": [255]}))
    eng = Engine(EngineConfig(model=str(tmp_path), max_num_seqs=4, max_model_len=512, kv_dtype="fp16",
                              gpu_memory_utilization=0.5))
    try:
        assert eng.memory["activations_prompt"] > 0
        got = eng.generate([PROMPT], SamplingParams(max_tokens=4, temperature=0.0, ignore_eos=True))
    finally:
        eng.close()
    assert len(got[0]) == 4
