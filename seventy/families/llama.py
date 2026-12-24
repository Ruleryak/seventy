"""The llama family: dense Llama-architecture models (LlamaForCausalLM, model_type llama) with heads of 128 values, such
as openbmb/MiniCPM5-2B and openbmb/MiniCPM5-1B. Every layer is grouped-query attention (RoPE on the whole head, no
gate, no query or key norm) and a SwiGLU MLP. The text model is MiniCPM5's (seventy/model/minicpm5.py) with every
layer dense and the attention without a gate; the cache is one KV cache per layer."""

from __future__ import annotations

from . import ChatSetup
from .minicpm5 import HEAD_DIMS, MiniCPM5Config, MiniCPM5Family, _rope

ARCHITECTURES = ("LlamaForCausalLM",)
MODEL_TYPES = ("llama",)


def parse_llama(raw: dict, path, generation: dict | None, yarn_factor: float | None):
    """The ModelConfig of a Llama config.json."""
    from ..config import ModelConfig, TextConfig, UnsupportedModel, _parse_quant, _token_ids, with_yarn

    reasons: list[str] = []
    architectures = raw.get("architectures") or []
    architecture = architectures[0] if architectures else ""
    if architecture not in ARCHITECTURES:
        reasons.append(f"architecture {architecture or '(none)'} is not a Llama architecture")
    if yarn_factor:
        if yarn_factor < 1:
            reasons.append(f"the YaRN factor {yarn_factor} is below 1")
        raw = with_yarn(raw, yarn_factor)

    def need(key: str, kind=int):
        value = raw.get(key)
        if value is None:
            reasons.append(f"the config has no {key}")
            return kind()
        return kind(value)

    layers = need("num_hidden_layers")
    heads = need("num_attention_heads")
    kv_heads = int(raw.get("num_key_value_heads") or heads)
    hidden = need("hidden_size")
    if kv_heads and heads % kv_heads:
        reasons.append(f"{heads} attention heads are not a multiple of {kv_heads} KV heads")
    if raw.get("hidden_act", "silu") != "silu":
        reasons.append(f"hidden_act {raw.get('hidden_act')!r} is not supported (only silu)")
    if raw.get("attention_bias", False) or raw.get("mlp_bias", False):
        reasons.append("attention or MLP biases are not supported")
    eos = _token_ids(raw.get("eos_token_id"))
    if generation:
        eos = tuple(dict.fromkeys(eos + _token_ids(generation.get("eos_token_id"))))
    sub = MiniCPM5Config(dense_layers=tuple(range(layers)), routed_scaling_factor=1.0, gated_attention=False)
    text = TextConfig(
        hidden_size=hidden, intermediate_size=need("intermediate_size"), num_layers=layers,
        layer_types=("full_attention",) * layers, vocab_size=need("vocab_size"),
        rms_norm_eps=need("rms_norm_eps", float), num_heads=heads, num_kv_heads=kv_heads,
        head_dim=int(raw.get("head_dim") or (hidden // heads if heads else 0)),
        max_position_embeddings=need("max_position_embeddings"),
        tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)), eos_token_ids=eos, family="llama",
        family_config=sub, **_rope(raw, reasons))
    dtype = raw.get("dtype") or raw.get("torch_dtype")
    quant = _parse_quant(raw.get("quantization_config"), dtype, reasons)
    if reasons:
        raise UnsupportedModel(reasons)
    return ModelConfig(path=path, architecture=architecture, text=text, vision=None, quant=quant, image_token_id=None,
                       video_token_id=None, vision_start_token_id=None, vision_end_token_id=None)


class LlamaFamily(MiniCPM5Family):
    """The llama family (module docstring): MiniCPM5Family's model, cache and GGUF reading for dense Llama models."""

    name = "llama"
    title = "Llama"
    cpu_experts = False
    """Dense models: no experts."""
    expert_disk = False

    architectures = ARCHITECTURES
    model_types = MODEL_TYPES
    gguf_architectures = {"llama": "LlamaForCausalLM"}

    def row_invariant_gap(self, cfg, kv_dtype: str) -> str | None:
        """Not covered: no Llama model ran in the row-invariant mode."""
        return "Llama models have no row-invariant kernels"

    def parse(self, raw, path, generation, yarn_factor):
        """parse_llama."""
        return parse_llama(raw, path, generation, yarn_factor)

    def kernel_problems(self, cfg) -> list[str]:
        """The attention kernels of this family take heads of HEAD_DIMS."""
        d = cfg.text.head_dim
        if d not in HEAD_DIMS:
            return [f"attention head size {d} is not supported (the kernels take {', '.join(map(str, HEAD_DIMS))})"]
        return []

    def chat(self, model_path, cfg) -> ChatSetup:
        """The chat template of the folder with its bos_token; MiniCPM5's tool calls when the template writes them,
        else the Qwen format of seventy.api.parsing."""
        from ..api.minicpm5_chat import chat_setup

        return chat_setup(model_path)

    def panel_details(self, cfg) -> dict:
        """Thinking on or off (enable_thinking); the templates of these models have no preserve_thinking option."""
        return {"thinking": "switch", "preserve": False}

    def split_counts(self, cfg) -> list[tuple[str, int]]:
        """Attention heads."""
        return [("attention heads", cfg.text.num_heads)]


FAMILY = LlamaFamily()
