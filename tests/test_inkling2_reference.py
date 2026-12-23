"""The Inkling 2 text model (seventy/model/inkling2.py) against the transformers implementation, both in FP32 on the
CPU, with the first SEVENTY_TEST_INKLING_LAYERS layers of a real checkpoint (inkling_path; default 6 and 12: the
layers before the loop core, with the global layer 5, and the first core block run in 3 passes with messages).
transformers' experts would take 98 GB in FP32; here they stay packed, and each expert that a token picks is
dequantized when it runs, with transformers' own dequantization (Inkling2LoopDequantizeExperts, then the
gate/up de-interleave). Prefill and one-token decode steps of seventy, with its caches, give the logits of every row;
transformers runs the whole prompt at once without a cache. Needs the `reference` extra and about 24 GiB of free
host memory; with less, the tests skip."""

import json
import os
import re
import types

import pytest
import torch
import torch.nn.functional as F
from huggingface_hub.errors import LocalEntryNotFoundError

from conftest import available_memory
from seventy.checkpoint import Checkpoint
from seventy.engine.step import SequenceChunk, StepInput

NEED_MEMORY = 24 << 30

pytestmark = [
    pytest.mark.model,
    pytest.mark.slow,
    pytest.mark.skipif(available_memory() < NEED_MEMORY,
                       reason=f"needs about {NEED_MEMORY >> 30} GiB of free host memory "
                              f"({available_memory() >> 30} GiB available)"),
]

LAYERS = [int(n) for n in os.environ.get("SEVENTY_TEST_INKLING_LAYERS", "6,12").split(",")]
PROMPT = [371, 157021, 161319, 220, 32329, 160581, 82, 150053, 149876, 161703, 153350, 13, 151337, 150332, 160358,
          149914, 149881, 149876, 151290, 193381, 36026, 30, 220, 80730]
LLM = "model.llm."
RENAMES = [
    (r"self_attn\.q_proj\.linear\.", "attn.wq_du."), (r"self_attn\.q_proj\.norm\.", "attn.q_l2_clip."),
    (r"self_attn\.k_proj\.linear\.", "attn.wk_dv."), (r"self_attn\.v_proj\.linear\.", "attn.wv_dv."),
    (r"self_attn\.(k|v)_proj\.sconv\.conv1d\.weight", r"attn.\1_sconv.weight"),
    (r"self_attn\.(k|v)_proj\.sconv\.static_weight", r"attn.\1_sconv.static_w"),
    (r"self_attn\.(k|v)_proj\.sconv\.weight_proj\.weight", r"attn.\1_sconv.weight_proj"),
    (r"self_attn\.o_proj\.gate_proj\.", "attn.gate_attn."), (r"self_attn\.o_proj\.linear\.", "attn.wo_ud."),
    (r"self_attn\.sink_proj\.", "attn.attn_sink_proj."),
    (r"self_attn\.relative_position_bias\.proj", "attn.rel_logits_proj.proj"),
    (r"self_attn\.relative_position_bias\.linear\.", "attn.wr_du."),
    (r"self_attn\.relative_position_bias\.norm\.", "attn.rel_l2_clip."),
    (r"mlp\.gate\.e_score_correction_bias", "mlp.gate.bias"),
    (r"post_attention_layernorm", "mlp_norm"), (r"^input_layernorm", "attn_norm"),
    (r"(q|k|v)_input_layernorm", r"\1_input_norm"),
    (r"post_attention_convolution\.conv1d\.", "attn_sconv."), (r"post_mlp_convolution\.conv1d\.", "mlp_sconv."),
    (r"q_message_gate\.", "controllers.attn."), (r"(k|v|mlp)_message_gate\.", r"controllers.\1."),
    (r"down_proj\.weight", "down_weight"), (r"forget_gate_proj\.weight", "forget_weight"),
    (r"message_gate_proj\.weight", "gain_weight"),
]
"""transformers' parameter names (after model.layers.N.) to the checkpoint's (after model.llm.layers.N.): the inverse
of transformers' conversion mapping for inkling2_loop_text."""


def checkpoint_name(name: str) -> str:
    """The checkpoint tensor of a transformers parameter (not the experts, the message queries or the head)."""
    fixed = {"model.embed_tokens.weight": "embed.weight", "model.embed_tokens.embed_norm.weight": "embed_norm.weight",
             "model.norm.weight": "norm.weight", "model.final_input.query": "attn_res.output_query"}
    if name in fixed:
        return LLM + fixed[name]
    m = re.match(r"model\.layers\.(\d+)\.(.*)", name)
    i, rest = int(m.group(1)), m.group(2)
    if rest == "attention_input.query":
        return f"{LLM}attn_res.attn_queries.{i - 1}"
    if rest == "mlp_input.query":
        return f"{LLM}attn_res.mlp_queries.{i}"
    for pattern, repl in RENAMES:
        rest = re.sub(pattern, repl, rest)
    return f"{LLM}layers.{i}.{rest}"


E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def dequantize(ckpt: Checkpoint, name: str, e: int) -> torch.Tensor:
    """Expert e of a checkpoint expert tensor in FP32, as transformers' Inkling2LoopDequantizeExperts."""
    weight = ckpt.rows(name, e, e + 1)[0]
    scale = ckpt.rows(f"{name}_scale", e, e + 1)[0].float()
    rows = weight.shape[0]
    if f"{name}_amax" not in ckpt:
        values = weight.float().view(*scale.shape, 32) * torch.exp2(scale - 127)[..., None]
        return values.reshape(rows, -1)
    table = torch.tensor(E2M1)
    byte = torch.arange(256)
    byte_to_values = torch.stack((table[byte & 0xF], table[byte >> 4]), dim=-1)
    factor = ckpt.tensor(f"{name}_amax").float()[e] / ckpt.tensor(f"{name}_outer_scale_denominator").float()
    values = byte_to_values[weight.long()].view(*scale.shape, 16) * scale[..., None] * factor
    return values.reshape(rows, -1)


def lazy_experts(module, ckpt: Checkpoint, prefix: str):
    """Replace transformers' expert weights of one layer with a forward pass that dequantizes each picked expert
    (transformers' eager expert loop otherwise)."""
    del module.gate_up_proj
    del module.down_proj

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states, dtype=torch.float32)
        mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        for e in torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()[:, 0].tolist():
            if e == self.num_experts:
                continue
            pos, token = torch.where(mask[e])
            w13 = dequantize(ckpt, f"{prefix}.w13_weight", e)
            gate_up = w13.view(-1, 2, w13.shape[1]).transpose(0, 1).reshape(w13.shape)
            h = self._apply_gate(F.linear(hidden_states[token], gate_up))
            h = F.linear(h, dequantize(ckpt, f"{prefix}.w2_weight", e)) * top_k_weights[token, pos, None]
            final.index_add_(0, token, h.float())
        return final.to(hidden_states.dtype)

    module.forward = types.MethodType(forward, module)


def hf_reference(path, layers: int):
    hf = pytest.importorskip("transformers.models.inkling2_loop.modeling_inkling2_loop")
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

    raw = dict(json.loads((path / "config.json").read_text())["text_config"])
    raw.pop("model_type", None)
    raw.pop("torch_dtype", None)
    raw["num_hidden_layers"] = layers
    cfg = Inkling2LoopTextConfig(**raw)
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    with torch.device("meta"):
        model = hf.Inkling2LoopForCausalLM(cfg)
    ckpt = Checkpoint(path)
    for i, layer in enumerate(model.model.layers):
        lazy_experts(layer.mlp.experts, ckpt, f"{LLM}layers.{i}.mlp.experts")
    state = {}
    for name in model.state_dict():
        if name == "lm_head.weight":
            state[name] = ckpt.rows(f"{LLM}unembed.weight", 0, cfg.unpadded_vocab_size).float()
        elif name == "model.message_input.query":
            qs = ckpt.tensor(f"{LLM}middle_cycle_cross_pass_queries").float().unflatten(0, (-1, 2))
            kvs = ckpt.tensor(f"{LLM}middle_cycle_cross_pass_kv_queries").float().unflatten(0, (-1, 2))
            state[name] = torch.cat([qs[:, :1], kvs, qs[:, 1:]], dim=1)
        else:
            state[name] = ckpt.tensor(checkpoint_name(name)).float().reshape(model.state_dict()[name].shape)
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval()


@pytest.fixture(scope="module")
def inkling_path():
    override = os.environ.get("SEVENTY_TEST_INKLING_MODEL")
    if override:
        from pathlib import Path

        return Path(override)
    try:
        from pathlib import Path

        from huggingface_hub import snapshot_download

        return Path(snapshot_download("thinkingmachines/Inkling-2-Mini", local_files_only=True))
    except LocalEntryNotFoundError:
        pytest.skip("thinkingmachines/Inkling-2-Mini is not in the Hugging Face cache (SEVENTY_TEST_INKLING_MODEL)")


def run(ours, cfg, prompt, split):
    from seventy.engine.cache import ModelCache

    bs = 16
    blocks = -(-len(prompt) // bs) + 1
    cache = ModelCache(cfg.text, num_blocks=blocks + 2, block_size=bs, num_slots=2, dtype=torch.float32, device="cpu")
    table = list(range(1, blocks + 1))
    step = StepInput.build([SequenceChunk(prompt[:split], 0, table, 1, logits="all")], bs, "cpu")
    rows = [ours.forward(step, cache)[0]]
    for i in range(split, len(prompt)):
        step = StepInput.build([SequenceChunk([prompt[i]], i, table, 1)], bs, "cpu")
        rows.append(ours.forward(step, cache)[0])
    return torch.cat(rows)


@pytest.mark.parametrize("layers", LAYERS)
def test_logits_match_transformers(inkling_path, layers):
    from seventy.config import load_config
    from seventy.model.inkling2 import Inkling2TextModel

    torch.set_num_threads(max(1, os.cpu_count() // 2))
    cfg = load_config(inkling_path)
    with torch.inference_mode():
        ref = hf_reference(inkling_path, layers)
        expected = ref(torch.tensor([PROMPT]), use_cache=False).logits[0].float()
        del ref
        with Checkpoint(inkling_path) as ckpt:
            ours = Inkling2TextModel(cfg, ckpt, "cpu", torch.float32, layers=layers)
        got = run(ours, cfg, PROMPT, 15)
    assert torch.isneginf(got[:, expected.shape[1] :]).all()
    got = got[:, : expected.shape[1]]
    err = (got - expected).abs().max().item()
    scale = expected.abs().max().item()
    assert err <= 2e-3 * scale, f"{layers} layers: max logit error {err} (largest logit {scale})"
    assert torch.equal(got.argmax(-1), expected.argmax(-1))
