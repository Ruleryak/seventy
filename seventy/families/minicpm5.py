"""The minicpm5 family: MiniCPM5 mixture-of-experts models (openbmb/MiniCPM5-15B-A2.5B, model_type minicpm5_moe).

Every layer is gated grouped-query attention (the query projection gives a query and a gate per head, RoPE on the
whole head, no query or key norm) and an MLP: dense in the first layers (mlp_layer_types, or first_k_dense_replace),
else a mixture of experts with a sigmoid router (an expert bias for the choice, the picked scores renormalized and
scaled by routed_scaling_factor) and an ungated shared expert. The cache is one KV cache per layer.

The configuration follows transformers' MiniCPM5MoeConfig (Apache-2.0, models/minicpm5_moe)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..folder_cache import per_folder_state
from . import CacheLayout, ChatSetup, Family, KVSpec, LayerCache

ARCHITECTURES = ("MiniCPM5MoEForCausalLM", "MiniCPM5MoeForCausalLM")
QUERY_PROJECTIONS = re.compile(r"(\.self_attn\.(q_proj|o_proj)\.weight|blk\.\d+\.attn_(q|output)\.weight)$")
"""The names of the query and output projections of the attention layers, in safetensors and GGUF files."""
KV_PROJECTIONS = re.compile(r"(\.self_attn\.(k_proj|v_proj)\.weight|blk\.\d+\.attn_(k|v)\.weight)$")
"""The names of the key and value projections of the attention layers, in safetensors and GGUF files."""
MODEL_TYPES = ("minicpm5_moe",)
HEAD_DIMS = (128,)
"""The attention head sizes of the CUDA kernels for this family (csrc/attention_hd.cu)."""


@dataclass(frozen=True)
class MiniCPM5Config:
    """The MiniCPM5 parts of the text config (TextConfig.family_config): the layers with a dense MLP, the router's
    scale and groups, the shared experts (their width is TextConfig.shared_expert_intermediate_size), and whether
    the attention has a gate (the dense Llama models of the llama family have none)."""

    dense_layers: tuple[int, ...]
    routed_scaling_factor: float
    n_group: int = 1
    topk_group: int = 1
    shared_experts: int = 1
    gated_attention: bool = True


def _rope(raw: dict, reasons: list[str]) -> dict:
    """The rotary fields of TextConfig from a config (default or YaRN rope)."""
    from ..config import yarn_attention_factor

    rope = raw.get("rope_parameters") or raw.get("rope_scaling") or {}
    kind = rope.get("rope_type", rope.get("type", "default"))
    theta = rope.get("rope_theta", raw.get("rope_theta"))
    if theta is None:
        reasons.append("the config has no rope_theta")
        theta = 0.0
    head_dim = int(raw.get("head_dim") or raw.get("hidden_size", 0) // max(1, raw.get("num_attention_heads", 1)))
    factor = float(rope.get("partial_rotary_factor", raw.get("partial_rotary_factor", 1.0)))
    rotary = int(round(head_dim * factor))
    if rotary <= 0 or rotary % 2 or rotary > head_dim:
        reasons.append(f"partial_rotary_factor {factor} does not give an even rotary size for head_dim {head_dim}")
        rotary = head_dim
    out = dict(rotary_dim=rotary, rope_theta=float(theta), mrope_section=(rotary // 2, 0, 0))
    if kind == "yarn":
        yarn_f = float(rope.get("factor") or 0)
        original = int(rope.get("original_max_position_embeddings") or raw.get("max_position_embeddings") or 0)
        if yarn_f < 1 or original <= 0:
            reasons.append("the YaRN rope parameters need a factor of at least 1 and the original length")
        attention = rope.get("attention_factor")
        if attention is None:
            attention = yarn_attention_factor(yarn_f, rope.get("mscale"), rope.get("mscale_all_dim"))
        out.update(rope_type="yarn", rope_factor=yarn_f, rope_original_max=original,
                   rope_attention_factor=float(attention), rope_beta_fast=float(rope.get("beta_fast") or 32),
                   rope_beta_slow=float(rope.get("beta_slow") or 1), rope_truncate=bool(rope.get("truncate", True)))
    elif kind != "default":
        reasons.append(f"rope type {kind!r} is not supported (only default and yarn)")
    return out


def parse_minicpm5(raw: dict, path, generation: dict | None, yarn_factor: float | None):
    """The ModelConfig of a MiniCPM5 MoE config.json."""
    from ..config import ModelConfig, TextConfig, UnsupportedModel, _parse_quant, _token_ids, with_yarn

    reasons: list[str] = []
    architectures = raw.get("architectures") or []
    architecture = architectures[0] if architectures else ""
    if architecture not in ARCHITECTURES:
        reasons.append(f"architecture {architecture or '(none)'} is not a MiniCPM5 MoE architecture")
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
    heads, kv_heads = need("num_attention_heads"), need("num_key_value_heads")
    hidden = need("hidden_size")
    head_dim = int(raw.get("head_dim") or (hidden // heads if heads else 0))
    if kv_heads and heads % kv_heads:
        reasons.append(f"{heads} attention heads are not a multiple of {kv_heads} KV heads")
    if raw.get("hidden_act", "silu") != "silu":
        reasons.append(f"hidden_act {raw.get('hidden_act')!r} is not supported (only silu)")
    if raw.get("use_gated_attention", True) is False:
        reasons.append("MiniCPM5 MoE without gated attention is not supported")
    if raw.get("attention_bias", False):
        reasons.append("attention bias is not supported")
    if raw.get("scoring_func", "sigmoid") != "sigmoid":
        reasons.append(f"router scoring {raw.get('scoring_func')!r} is not supported (only sigmoid)")
    kinds = raw.get("mlp_layer_types")
    if kinds is None:
        dense = int(raw.get("first_k_dense_replace", 1))
        kinds = ["dense" if i < dense else "sparse" for i in range(layers)]
    if len(kinds) != layers or set(kinds) - {"dense", "sparse"}:
        reasons.append(f"mlp_layer_types {kinds} do not give dense or sparse for each of {layers} layers")
    experts = int(raw["num_experts"]) if raw.get("num_experts") else need("n_routed_experts")
    top_k = need("num_experts_per_tok")
    if not 0 < top_k <= experts:
        reasons.append(f"num_experts_per_tok {top_k} is not between 1 and {experts}")
    n_group, topk_group = int(raw.get("n_group") or 1), int(raw.get("topk_group") or 1)
    if n_group < 1 or experts % n_group or not 1 <= topk_group <= n_group:
        reasons.append(f"router groups n_group {n_group}, topk_group {topk_group} do not fit {experts} experts")
    shared = int(raw.get("n_shared_experts", 1) or 0)
    if shared < 1:
        reasons.append("MiniCPM5 MoE without a shared expert is not supported")
    eos = _token_ids(raw.get("eos_token_id"))
    if generation:
        eos = tuple(dict.fromkeys(eos + _token_ids(generation.get("eos_token_id"))))
    width = need("moe_intermediate_size")
    sub = MiniCPM5Config(dense_layers=tuple(i for i, k in enumerate(kinds) if k == "dense"),
                         routed_scaling_factor=float(raw.get("routed_scaling_factor", 1.0)), n_group=n_group,
                         topk_group=topk_group, shared_experts=shared)
    text = TextConfig(
        hidden_size=hidden, intermediate_size=need("intermediate_size"), num_layers=layers,
        layer_types=("full_attention",) * layers, vocab_size=need("vocab_size"),
        rms_norm_eps=need("rms_norm_eps", float), num_heads=heads, num_kv_heads=kv_heads, head_dim=head_dim,
        max_position_embeddings=need("max_position_embeddings"),
        tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)), eos_token_ids=eos,
        num_experts=experts, experts_per_token=top_k, moe_intermediate_size=width,
        shared_expert_intermediate_size=width * shared, norm_topk_prob=bool(raw.get("norm_topk_prob", True)),
        family="minicpm5", family_config=sub, **_rope(raw, reasons))
    dtype = raw.get("dtype") or raw.get("torch_dtype")
    quant = _parse_quant(raw.get("quantization_config"), dtype, reasons)
    if reasons:
        raise UnsupportedModel(reasons)
    return ModelConfig(path=path, architecture=architecture, text=text, vision=None, quant=quant, image_token_id=None,
                       video_token_id=None, vision_start_token_id=None, vision_end_token_id=None)


GRAPHS_PLAIN = 36 << 20
"""MiniCPM5Family.graph_bytes without a drafter: the most of the measured starts (0 to 34 MiB)."""
GRAPHS_DRAFT = 28 << 20
GRAPHS_DRAFT_MOE = 68 << 20
GRAPHS_DRAFT_SPLIT = 116 << 20
"""MiniCPM5Family.graph_bytes with DSpark: GRAPHS_DRAFT + GRAPHS_DRAFT_SPLIT / GPUs, plus GRAPHS_DRAFT_MOE for a
mixture of experts (the MoE layers' buffers of the verify rows), holds the measured graphs of MiniCPM5-15B-A2.5B (212
MiB with Q8_0 and 210 with Q4_K_M on one GPU, 2026-12-26 to 2026-12-31; 150, 106 and 104 MiB on 2 to 4 GPUs) and of
the dense MiniCPM5-2B (144 MiB with Q8_0 on one GPU, 2026-12-26 and 2026-12-28)."""
GGUF_ROW_VALUE = 10
GGUF_FINISH_VALUE = 4
GGUF_ROW_BYTES = 6080
"""MiniCPM5Family.layer_peak_bytes of GGUF experts: per row 10 bytes per hidden value (two FP32 RMS norm buffers and
the FP16 gathered rows) and 6080 bytes (the layer's products 5136, the FP32 router logits 640, the route, the plan and
the step's own buffers 304), as the allocations at the MoE layer's peak showed (Q8_0, one GPU). On one GPU the peak
is in kernels.moe_finish, which adds GGUF_FINISH_VALUE bytes per hidden value: its FP16 output and the residual of
its fused RMS norm, while the buffer of moe.prompt_rows and the SwiGLU product stay alive (the allocations at the
peak of a Q4_K_M start with DSpark, 2026-12-31: 1,660,361,216 bytes, this count 58,880 more)."""
GGUF_PAIR_SHARE = (0.3, 0.75)
"""The share of a prompt step's (token, expert) pairs on the fullest of tp GPUs with the engine's profile prompt (one
token repeated: its 16 experts are where the router puts them): 0.3 + 0.75 / tp, which holds the 0.637 (Q4_K_M) and
0.666 (Q8_0) that starts on two GPUs measured; all of them on one GPU."""
BF16_MOE_VALUE = 26
DENSE_QUARTERS = 115
"""MiniCPM5Family.layer_peak_bytes: bytes per hidden value of each prompt row, without the drafter's features: 26 for
BF16 experts (MiniCPM5-15B-A2.5B: 412 to 413 MiB measured on 1 to 4 GPUs at 8192 rows, 25.8 bytes) and 115 / 4 for
the dense models (MiniCPM5-2B: 456 MiB, 28.5 bytes; MiniCPM5-1B: 344 MiB, 28.67 bytes)."""


class MiniCPM5Family(Family):
    """The minicpm5 family (module docstring)."""

    name = "minicpm5"
    gguf_float_layers_whole = True
    title = "MiniCPM5"
    cpu_experts = True
    """--expert-compute cpu: the GGUF experts of the MiniCPM5 MoE models."""
    cpu_expert_pool = True
    """With --expert-compute cpu the GPU share of the gated experts can be a GPU expert pool (ops.expert_pool, the GPU
    expert cache), for GGUF builds and NVFP4 checkpoints: off with --expert-cache auto (MiniCPM5 Q4_K_M, 1 V100,
    --expert-offload 0.5: prompts of 32K tokens 1.1 % slower; memory.EXPERT_CACHE)."""
    cpu_expert_pool_nvfp4 = True

    architectures = ARCHITECTURES
    model_types = MODEL_TYPES
    gguf_architectures = {"minicpm5_moe": "MiniCPM5MoEForCausalLM"}
    expert_disk = True
    expert_pool = 16
    """16 expert cache slots per layer (8 elsewhere): top 16 of 160 experts. Q4_K_M GGUF on 1 GPU with
    --expert-offload 0.5, decode at 1 / 8 streams went from 25-28 / 43-46 tok/s to 33 / 50-60. The slots come out of
    the experts that stay on the GPU: the same GPU memory."""
    lora_kv = "fp16"
    """Starts with LoRA adapters keep the KV cache in FP16 (also the Llama family, which has MiniCPM5's text model).
    With the INT8 cache (one scale per token and KV head) a change of one unit in the last place of a key or value
    can change its INT8 step: the log probabilities of an adapted model moved from an FP32 reference of the same
    terms by 0.080 on MiniCPM5-15B-A2.5B (the adapter check allows 0.05) and by 0.045 on MiniCPM5-1B, where the
    adapter itself moved them by only 0.152 (the check asks for 10 times the gap). With FP16 the same runs moved by
    0.007 and 0.0008; one scale per 32 values (emulated on MiniCPM5-15B-A2.5B) gave 0.055. MiniCPM5-2B passed with
    INT8 (0.027) at half the check's margin."""

    def row_invariant_gap(self, cfg, kv_dtype: str) -> str | None:
        """None: MiniCPM5 (and the Llama models on its text model) with an INT8 KV cache
        (seventy.ops.attention_hd.decode_canon or decode_tokens) or an FP16 KV cache (decode_tokens)."""
        return None

    def exact_drafts_changes(self, cfg) -> bool:
        """Heads of 128 (attention_hd.decode): the split count follows the rows of the step."""
        return True

    def row_invariant_tokens(self, cfg) -> int | None:
        """attention_hd's decode path (decode_canon, decode_tokens) covers memory.HD_DECODE_ROWS rows per KV head."""
        from ..memory import HD_DECODE_ROWS

        return HD_DECODE_ROWS // max(1, cfg.text.num_heads // cfg.text.num_kv_heads)

    def parse(self, raw, path, generation, yarn_factor):
        """parse_minicpm5."""
        return parse_minicpm5(raw, path, generation, yarn_factor)

    def kernel_problems(self, cfg) -> list[str]:
        """The attention kernels of this family take heads of HEAD_DIMS."""
        d = cfg.text.head_dim
        if d not in HEAD_DIMS:
            return [f"attention head size {d} is not supported (the kernels take {', '.join(map(str, HEAD_DIMS))})"]
        return []

    def text_model(self, cfg) -> type:
        """MiniCPM5TextModel."""
        from ..model.minicpm5 import MiniCPM5TextModel

        return MiniCPM5TextModel

    def cache_layout(self, text, tp=1, rank=None, extra_attention_layers=(), kv_split=1, device_type="cuda"):
        """One KV cache ("attn") of this rank's KV heads per layer."""
        from ..split import head_split, max_head_split

        if rank is None:
            kv_heads = max_head_split(text.num_heads, text.num_kv_heads, tp)[0]
        else:
            kv_heads = head_split(text.num_heads, text.num_kv_heads, rank, tp).num_kv
        indices = tuple(text.attention_layers) + tuple(extra_attention_layers)
        return CacheLayout(tuple(LayerCache(i, kv=(KVSpec("attn", kv_heads, text.head_dim, split=kv_split),))
                                 for i in indices))

    def bind_cache(self, cache) -> None:
        """k, v, k_scale and v_scale per layer, as the attention layers read them."""
        attn = cache.kv_groups["attn"]
        cache.k, cache.v = attn.views("k"), attn.views("v")
        cache.k_scale = attn.views("k_scale") if attn.k_scale is not None else {}
        cache.v_scale = attn.views("v_scale") if attn.v_scale is not None else {}

    def gguf_checkpoint(self, path):
        """gguf_minicpm5.MiniCPM5GGUF."""
        from ..gguf_minicpm5 import MiniCPM5GGUF

        return MiniCPM5GGUF(path)

    def chat(self, model_path, cfg) -> ChatSetup:
        """The chat template of the folder (with its bos_token), the Qwen3 reasoning rule (<think> ... </think>) and
        MiniCPM5's tool calls (seventy.api.minicpm5_chat)."""
        from ..api.minicpm5_chat import chat_setup

        return chat_setup(model_path)

    def layer_kind(self, cfg, index: int) -> str:
        """The layer's MLP for the probe: dense (the first layers) or moe; the attention is the same in every
        layer."""
        return "dense" if index in cfg.text.family_config.dense_layers else "moe"

    def graph_bytes(self, cfg, tp: int = 1, captures: bool = False, drafter: str | None = None, *,
                    streams: int | None = None, least: bool = False) -> int:
        """Family.graph_bytes: the most that MiniCPM5's CUDA graphs took in starts with 8 streams (the 15B, 2B and 1B
        models, BF16 and GGUF builds): without a drafter 0 to 34 MiB on 1 to 4 GPUs (GRAPHS_PLAIN); with DSpark (its
        blocks of verify rows and their logits, which split over the GPUs) GRAPHS_DRAFT plus GRAPHS_DRAFT_SPLIT over
        the GPU count, plus GRAPHS_DRAFT_MOE for a mixture of experts. least: Family.graph_bytes' least."""
        if least:
            return super().graph_bytes(cfg, tp, captures, drafter, streams=streams, least=True)
        if not captures:
            return GRAPHS_PLAIN
        return GRAPHS_DRAFT + GRAPHS_DRAFT_SPLIT // tp + (GRAPHS_DRAFT_MOE if cfg.text.is_moe else 0)

    def layer_peak_bytes(self, cfg, rows: int, tp: int = 1, captures: bool = False, gguf: bool = False,
                         scaled: bool = False, *, tower: bool = False, least: bool = False) -> int:
        """Family.layer_peak_bytes: the prompt step of rows tokens on one GPU of tp, all of its tensors together,
        plus the captured features of 5 layers for a drafter (FP16). A mixture of experts with GGUF experts peaks in
        the MoE layer (moe.MoE._gguf_call, as the allocations at the peak showed: 1,693,915,648 bytes on one GPU with
        8192 rows): per row GGUF_ROW_VALUE bytes per hidden value (the normed rows, the residual and the gathered
        rows) and GGUF_ROW_BYTES, on one GPU kernels.moe_finish's output and residual (GGUF_FINISH_VALUE), and per
        (token, expert) pair of the GPU's experts the FP32 down output over the FP16 gate and up values in one buffer
        and their SwiGLU product (memory.moe_gguf_pair_bytes); the pairs of the GPU are its share of the step's pairs
        (GGUF_PAIR_SHARE); plus the block tables of AUTO_STREAMS streams at the model's context, which the engine adds
        to the measured step (Engine._measure_reserve). The buffers hold the GPU's pairs only: the slots of 64 pairs
        index them (kernels.moe_plan_large) and add no rows, so the profile with spread tokens gave the same buffers
        (131,072 pairs on one GPU, Q4_K_M) as one token repeated. BF16 experts take a dense product per expert
        (moe.MoE._loop) and the dense models (MiniCPM5-2B, MiniCPM5-1B) peak in their MLP: BF16_MOE_VALUE and
        DENSE_VALUE bytes per hidden value of each row, the most that starts measured on 1 to 4 GPUs (413 MiB for
        MiniCPM5-15B-A2.5B, 456 and 344 MiB for the 2B and the 1B at 8192 rows without the drafter's features)."""
        t = cfg.text
        h = t.hidden_size
        if not t.is_moe:
            peak = rows * h * DENSE_QUARTERS // 4
        elif not gguf:
            peak = rows * h * BF16_MOE_VALUE
        else:
            from ..memory import AUTO_STREAMS, table_bytes

            share = 1.0 if tp == 1 else min(1.0, GGUF_PAIR_SHARE[0] + GGUF_PAIR_SHARE[1] / tp)
            pairs = int(rows * t.experts_per_token * share)
            pair = max(4 * t.moe_intermediate_size, 4 * h) + 2 * t.moe_intermediate_size
            finish = rows * h * GGUF_FINISH_VALUE if tp == 1 else 0
            peak = rows * (h * GGUF_ROW_VALUE + GGUF_ROW_BYTES) + finish + pairs * pair
            peak += table_bytes(AUTO_STREAMS, t.max_context, 16)
        return peak + (rows * h * 10 if captures else 0)

    def panel_details(self, cfg) -> dict:
        """The dense layers; thinking on or off (enable_thinking), no preserve_thinking option in the template."""
        sub = cfg.text.family_config
        return {"dense_layers": list(sub.dense_layers), "thinking": "switch", "preserve": False}

    def split_counts(self, cfg) -> list[tuple[str, int]]:
        """Attention heads."""
        return [("attention heads", cfg.text.num_heads)]

    def weight_growth(self, cfg, path, tp: int = 1, mtp: bool = False, routed: int | None = None,
                      offload: float = 0.0) -> int:
        """Family.weight_growth on the first GPU (rank 0, whose weights GET /info gives; the start overheads of
        memory.start_overhead hold the other ranks' differences): each MoE layer's router [experts, hidden] and score
        bias [experts] in FP32, whole on every GPU (model.minicpm5.SigmoidMoE._load_router; the files count them at
        2 bytes a value: BF16, or GGUF F32 as memory.gguf_gpu_bytes counts it), and rank 0's part beyond an equal
        share of the attention projections (split.head_split, narrowed: with 2 KV heads on 3 or 4 GPUs, rank 0 keeps
        one KV head and 8 of the 32 query heads) and of the routed experts (split.balanced: 54 of 160 on 3 GPUs),
        from the bytes of the files (QUERY_PROJECTIONS, KV_PROJECTIONS, memory.routed_expert_bytes; without a folder,
        from the shapes at 2 bytes a value). MiniCPM5-15B BF16 starts of seventy 2.1.0 measured 16, 25, 40 and 44 MiB
        more on the first GPU than the files' share on 1, 2, 3 and 4 GPUs."""
        from ..split import balanced, head_split

        t = cfg.text
        moe = t.num_layers - len(t.family_config.dense_layers) if t.is_moe else 0
        router = moe * (t.num_experts * t.hidden_size + t.num_experts)
        out = 4 * router - 2 * router // tp
        if tp == 1:
            return out
        split = head_split(t.num_heads, t.num_kv_heads, 0, tp).narrow()
        heads, kv = split.heads[1] - split.heads[0], split.kv[1] - split.kv[0]
        e0, e1 = balanced(t.num_experts, tp, 0) if t.is_moe else (0, 0)
        if path is not None:
            q, k, experts = self.split_part_bytes(path, t.is_moe)
        else:
            d, gate = t.head_dim, 2 if t.family_config.gated_attention else 1
            q = 2 * t.num_layers * t.hidden_size * d * (gate + 1) * t.num_heads
            k = 2 * t.num_layers * t.hidden_size * d * 2 * t.num_kv_heads
            experts = 2 * moe * t.num_experts * 3 * t.hidden_size * t.moe_intermediate_size
        out += int(q * heads / t.num_heads) - q // tp + int(k * kv / t.num_kv_heads) - k // tp
        if t.is_moe:
            out += int(experts * (e1 - e0) / t.num_experts) - experts // tp
        return out

    @per_folder_state
    def split_part_bytes(self, path, moe: bool) -> tuple[int, int, int]:
        """(bytes of the query projections (QUERY_PROJECTIONS), of the key and value projections (KV_PROJECTIONS),
        of the routed experts with moe (memory.routed_expert_bytes), else 0) in the files of the model folder path, as
        weight_growth counts them (memory.counted_bytes); read once per state of the folder's files
        (folder_cache.per_folder_state)."""
        from ..memory import counted_bytes, routed_expert_bytes

        return (counted_bytes(path, lambda name: QUERY_PROJECTIONS.search(name) is not None),
                counted_bytes(path, lambda name: KV_PROJECTIONS.search(name) is not None),
                routed_expert_bytes(path) if moe else 0)

    def activation_bytes(self, cfg, rows: int, tp: int = 1, gguf: bool = False, least: bool = False) -> int:
        """The expert buffers of a prompt step of a mixture-of-experts model (0 for the dense models). GGUF experts:
        0.96 of memory.moe_gguf_pair_bytes, fitted to starts of MiniCPM5-15B-A2.5B GGUF with DSpark on 16 GB V100s
        (prompt step of 8192 rows: 1.73 GiB on one GPU, 1.23 GiB with Q4_K_M and 1.27 GiB with Q8_0 on two, 1.02 GiB
        on three, 0.96 GiB on four). BF16 experts: 10 bytes per hidden value of each row: MiniCPM5-15B-A2.5B with
        DSpark measured a prompt step of 0.56 GiB at 8192 rows on 1, 2, 3 and 4 GPUs, 0.15 GiB more than the shared
        terms of memory.activation_estimate (0.41 GiB); without this term the estimate on one GPU was 0.08 GiB below
        the measured reserve (CUDA graphs 0.18 GiB there). least: the same count."""
        from ..memory import moe_gguf_pair_bytes

        if not cfg.text.is_moe:
            return 0
        return int(0.96 * moe_gguf_pair_bytes(cfg, rows, tp)) if gguf else rows * cfg.text.hidden_size * 10

    def lora_names(self, raw: dict):
        """The LoRA names of the MiniCPM5 models (and of the llama family's dense models): the Hugging Face module
        names, the GGUF names of gguf_minicpm5, the experts in all three layouts. The query projection of a
        minicpm5_moe model is self_attn.q_proj in its checkpoint and self_attn.q_gate_proj in transformers (the name
        of PEFT adapters made there): both names go to q_proj, the name of the model's query rows (GatedAttention).
        In minicpm5_moe GGUF files attn_q and attn_gate hold the query and gate rows of each head of q_proj (joined
        again per head); in llama GGUF files the rows of attn_q and attn_k are in llama.cpp's rotary order (put
        back). A config without head_dim or num_key_value_heads gets the parsers' values (hidden_size over the heads;
        one KV head per head)."""
        import numpy as np

        from .. import gguf_minicpm5
        from ..lora import NameMap, table_places

        llama = (raw.get("model_type") or "") == "llama"
        heads = int(raw["num_attention_heads"])
        kv = int(raw.get("num_key_value_heads") or heads)
        d = int(raw.get("head_dim") or int(raw["hidden_size"]) // heads)
        linear = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj",
                  "mlp.up_proj", "mlp.down_proj", "mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj",
                  "mlp.shared_experts.down_proj")
        targets = {m: (m, "linear") for m in linear} | {"mlp.gate": ("mlp.gate", "router")}
        gguf_linear = {k[:-7]: targets[v[:-7]] for k, v in gguf_minicpm5._LAYER.items()
                       if k.endswith(".weight") and v[:-7] in targets}
        joins = {}
        if llama:
            gguf_linear["attn_q"] = targets["self_attn.q_proj"]
        else:
            joins = {"attn_q": ("self_attn.q_proj", "linear", 0, 2), "attn_gate": ("self_attn.q_proj", "linear", 1, 2)}

        def rotary(n: int) -> np.ndarray:
            i = np.arange(n * d)
            return i // d * d + 2 * (i % (d // 2)) + (i % d) // (d // 2)

        def join(module, parts):
            import torch

            if not module.endswith("self_attn.q_proj") or len(parts) != 2:
                return None
            both = torch.cat(parts, dim=-2)
            rows = both.shape[-2]
            i = np.arange(rows)
            order = (i // d) % 2 * (rows // 2) + i // (2 * d) * d + i % d
            return both[..., torch.as_tensor(order), :]

        def order(place):
            return rotary(heads if place.order == "rope_q" else kv), None

        experts = {f"mlp.experts.{{e}}.{p}_proj": ("mlp.experts", p) for p in ("gate", "up", "down")}
        top = {"embed_tokens": ("embed_tokens", "embedding"), "lm_head": ("lm_head", "head")}
        fused = {"mlp.experts": "mlp.experts", "mlp.experts.base_layer": "mlp.experts"}
        named = targets if llama else targets | {"self_attn.q_gate_proj": targets["self_attn.q_proj"]}
        peft = table_places(named, experts, top, fused)
        gguf_places = table_places(gguf_linear, {f"ffn_{p}_exps": ("mlp.experts", p) for p in ("gate", "up", "down")},
                                   {"token_embd": ("embed_tokens", "embedding"), "output": ("lm_head", "head")},
                                   joins=joins, suffix=".weight",
                                   orders={"self_attn.q_proj": "rope_q", "self_attn.k_proj": "rope_k"} if llama else {})
        return NameMap(peft, gguf_places, experts=int(raw.get("n_routed_experts") or 0), hidden=int(raw["hidden_size"]),
                       inter=int(raw.get("moe_intermediate_size") or 0), join=join, order=order)


FAMILY = MiniCPM5Family()
