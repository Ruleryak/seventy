"""The qwen family: Qwen3.5 dense models and Qwen3.8-27B (qwen3_5), Qwen3.6-35B-A3B (qwen3_5_moe), Qwen3.8
Flash-Next and Qwen4-35B-A3B (the Qwen4-Exp architecture). Gated DeltaNet layers with a recurrent state and a
convolution state per sequence, gated attention layers with a paged KV cache, and for Qwen4-Exp the QSA indexer keys,
the rotary positions of each token and the n-gram embedding (PLE) states."""

from __future__ import annotations

import os
import re
from pathlib import Path

from ..folder_cache import per_folder_state
from . import ACTIVATION, CacheLayout, ChatSetup, Family, KVSpec, LayerCache, StateSpec

HC_Q8 = os.environ.get("SEVENTY_HC_Q8", "1") == "1"
"""Qwen4-Exp hyper-connection weights that a GGUF file stores in Q8_0 stay in Q8_0 on the GPU
(model.qwen4_exp.HyperConnection): half the bytes of an FP16 copy, and the products use the exact values of the
file. SEVENTY_HC_Q8=0: FP16 copies. Qwen4-35B-A3B UD-Q4_K_XL with the MTP drafter on one V100, Q8_0 against FP16
copies: 6.6 % more KV tokens, the same step time at 1 and 2 streams and 3.8 to 6.7 % less at 4 to 16 streams, the
same prompt time."""

NVFP4_GEMM_TILE = 32
"""Rows of a tile of the NVFP4 GEMM weights (nvfp4.GEMM_TILE): pack_for_gemm pads the rows of a weight to it."""

MTP_EXP_ROWS = 16384
"""Most rows of one MTP pass of a Qwen4-Exp model on the GPU (model.mtp_exp.MTP_ROWS: the unit weights of the
embedding add, FP32 [rows, hc_count] on every GPU, made before any graph capture)."""

IDX_RING = 32
"""The raw indexer keys of the last IDX_RING tokens that each attention layer of a Qwen4-Exp model keeps per state
slot (csrc/qsa.cu, qsa_pool)."""


SPLIT_PARTS = {
    "query": re.compile(r"\.self_attn\.q_proj\.|\.attn_q\.weight$"),
    "kv": re.compile(r"\.self_attn\.[kv]_proj\.|\.attn_[kv]\.weight$"),
    "output": re.compile(r"\.self_attn\.o_proj\.|\.attn_output\.weight$"),
    "gdn_qkv": re.compile(r"\.linear_attn\.in_proj_qkv\.|\.attn_qkv\.weight$"),
    "gdn_qkvz": re.compile(r"\.attn_qkv_gate\.weight$"),
    "gdn_value": re.compile(r"\.linear_attn\.in_proj_[zab]\.|\.(attn_gate|ssm_alpha|ssm_beta|ssm_beta_alpha)\.weight$"),
    "gdn_conv": re.compile(r"\.linear_attn\.conv1d\.|\.ssm_conv1d\.weight$"),
    "gdn_out": re.compile(r"\.linear_attn\.out_proj\.|\.ssm_out\.weight$"),
    "shared": re.compile(r"\.mlp\.shared_expert\.|\.ffn_(gate|up|down)_shexp\.weight$"),
    "dense": re.compile(r"\.mlp\.(gate|up|down)_proj\.|\.ffn_(gate|up|down)\.weight$"),
    "vocab": re.compile(r"^lm_head\.|embed_tokens\.|^output\.weight$"),
}
"""The tensors (Hugging Face and llama.cpp names) that tensor parallel splits by heads, columns, experts or rows, by
the part of QwenFamily.uneven_bytes that splits them."""

SPLIT_ANY = re.compile("|".join(f"(?:{rx.pattern})" for rx in SPLIT_PARTS.values()))
"""The names that one pattern of SPLIT_PARTS or more finds (a single search before the search of each part)."""


GDN_CHUNK = 64
"""Rows per chunk of the chunked gated delta rule in a prompt step (ops.gdn_prefill.CHUNK)."""
STEP_ROW_BYTES = 640
"""Bytes per row of a prompt step's small buffers beside the layer's tensors: the rotary cos and sin tables
(kernels.rope_cos_sin, 1 MiB at 8192 rows) and the rest that the peaks of measured starts on 2 and 4 GPUs held
(3.7 MB at 8192 rows)."""


def mtp_layer_experts(model: int, own: int, offload: float) -> int:
    """The routed experts that the MoE MTP layer of a Qwen model loads (model.mtp_exp.ExpMtpDrafter), of the model's
    count (model) and the count of the MTP layer's own router (own): all of its own when all of the model's experts
    are on the GPUs (offload 0: no --expert-offload), else as many as the model has (moe.MoE loads the first ones and
    cuts its router to them: MoE._load_router). They differ for an MTP file of the base model beside an
    expert-pruned build: ggml-org's MTP file of Flash-Next has 512 experts, ISTA-DASLab's Coder build 256. Coder
    IQ1_M with that file, 2.1.0 code, 4 chat prompts at temperature 1 with 2 seeds each, 256 tokens, 1 stream, the
    same prompt and seed paired: on 2 GPUs all 512 experts gave MTP acceptance 0.371 against 0.323 with 256 and the
    cut router (+0.048 in 8 of 8 pairs, sd 0.014) and 111.9 against 103.1 tok/s (+8.9 in 8 of 8, sd 2.3) for
    1,328,192 instead of 1,405,824 KV tokens (5.5 % fewer); on 1 GPU at --expert-offload 0.25, 0.380 against 0.314
    (+0.066, 7 of 8) and 45.9 against 42.8 tok/s (+3.0, 7 of 8), but 50,736 instead of 123,248 KV tokens, so the
    model's count stays there."""
    return own if offload <= 0 and own > model else model


LORA_LINEAR = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "self_attn.indexer.index_qk_proj",
    "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a", "linear_attn.in_proj_b",
    "linear_attn.out_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj", "ple.key_proj", "ple.value_proj",
    *(f"{b}_hyper_connection.{p}" for b in ("attn", "mlp")
      for p in ("input_mix_weight_down", "input_mix_weight_up", "block_inject_weight")),
)
"""The projections of the Qwen models that a LoRA adapter can change (module names after layers.N.)."""
LORA_ROUTERS = ("mlp.gate", "mlp.shared_expert_gate")
"""The router and the shared-expert gate: FP32 terms outside the Linear products."""
LORA_GDN_ORDERS = {"linear_attn.in_proj_qkv": "gdn_qkv", "linear_attn.in_proj_z": "gdn_z",
                   "linear_attn.in_proj_a": "gdn_heads", "linear_attn.in_proj_b": "gdn_heads",
                   "linear_attn.out_proj": "gdn_out"}
"""The Gated DeltaNet projections whose value heads llama.cpp's converter stores tile-major, also in LoRA files (B
rows; out_proj: A columns): gguf.GGUFCheckpoint undoes the same order for the base weights."""


class QwenFamily(Family):
    """The qwen family (module docstring)."""

    name = "qwen"
    gguf_float_layers_whole = True
    title = "Qwen"
    dense_q8_keep = (r"embed_tokens\.weight$", r"\.mlp\.gate\.weight$", r"\.input_mix_weight_(?:down|up)\.weight$",
                     r"\.block_inject_weight$", r"\.index_qk_proj\.weight$")
    """--dense-q8 (memory.dense_q8_change) leaves the embeddings, the MoE routers (FP32), the hyper-connection mixes
    and the indexer's query/key projection (FP32 Linear layers) in their form. RadixArk's Qwen4-35B-A3B NVFP4 on one
    V100 kept 24,879,290,880 B of weights without the option and 23,061,864,448 B with it (2.1.0 starts): 1,817,426,432
    B less, and the term gives 1,817,395,200 B."""
    cpu_experts = True
    """--expert-compute cpu: the GGUF and NVFP4 experts of Qwen3.6-35B-A3B and the Qwen4 MoE models
    (cpu_experts_model)."""
    cpu_expert_pool = True
    """With --expert-compute cpu the GPU share of the gated experts can be a GPU expert pool (ops.expert_pool, the GPU
    expert cache), for GGUF builds and NVFP4 checkpoints: off with --expert-cache auto (Qwen4-35B-A3B, 1 V100,
    --expert-offload 0.5: prompts 0.6 to 1.0 % slower at 32K and 128K tokens; memory.EXPERT_CACHE)."""
    cpu_expert_pool_nvfp4 = True

    gguf_architectures = {"qwen35": "Qwen3_5ForConditionalGeneration",
                          "qwen35moe": "Qwen3_5MoeForConditionalGeneration",
                          "qwen4exp": "Qwen4ExpForConditionalGeneration"}
    expert_disk = True
    disk_nvfp4 = True
    disk_refused_types = ("F32", "F16", "BF16", "NVFP4")
    """GGUF NVFP4 experts (gate and up in separate tensors) load as NVFP4 stacks (moe._gguf_nvfp4_stacks), which the
    expert disk tier does not read from the files."""
    expert_pool = 16
    """16 expert cache slots per layer and GPU (8 by default) for the mixture-of-experts models, with the same tokens
    in both. Qwen4-35B-A3B (top 8 of 256 experts) on one GPU with --expert-offload 0.5, decode at 1 / 4 / 8 streams,
    8 -> 16 slots: RadixArk's NVFP4 37.5 / 43.8 / 52.3 -> 44.3 / 53.1 / 59.8 tok/s, unsloth's UD-Q4_K_XL 38.6 / 37.3 /
    44.0 -> 43.2 / 40.9 / 46.1. Flash-Next (top 10 of 512) FP4-Local on 4 GPUs with 0.5: 51.4 / 74.3 / 86.4 -> 56.7 /
    88.8 / 107.9 tok/s, prefill of 32K / 128K tokens 6.68 / 28.39 -> 6.11 / 26.08 s. The slots come out of the
    experts that stay on the GPU: the same GPU memory."""
    expert_prefetch = True
    gguf_fp16_names = ("hc_",)
    """Qwen4-Exp's hyper-connection weights (hc_*, output_hc_*): model.qwen4_exp.HyperConnection keeps them in FP16,
    except Q8_0 ones (gguf_fp16_keep)."""
    gguf_fp16_keep = ("Q8_0",) if HC_Q8 else ()
    """model.qwen4_exp.HyperConnection keeps Q8_0 hyper-connection weights in Q8_0 (HC_Q8)."""

    def row_invariant_gap(self, cfg, kv_dtype: str) -> str | None:
        """None: the Qwen3.5 family and Qwen4-Exp with an INT8 KV cache (kernels.canon_attention) or an FP16 KV cache
        (each new token as a plain decode row with the split count of one sequence: AttentionLayer._tokens_attention;
        Qwen4-Exp's sparse attention in fixed parts, for each of its KV formats)."""
        return None

    def exact_drafts_changes(self, cfg) -> bool:
        """The full attention of the Qwen3.5 family (qwen3_5.AttentionLayer: verify_attention in verify steps); not
        Qwen4-Exp (its sparse attention keeps a row's sums for 1 to 8 rows)."""
        return cfg.text.exp is None

    def row_invariant_tokens(self, cfg) -> int | None:
        """kernels.canon_attention covers 64 rows per KV head."""
        return 64 // max(1, cfg.text.num_heads // cfg.text.num_kv_heads)

    def cpu_experts_model(self, cfg) -> bool:
        """Qwen3.6-35B-A3B (no ExpConfig) and the Qwen4 MoE models (model_type qwen4_moe: ExpConfig.mtp_full_norm);
        not Flash-Next (its CPU path is not tested)."""
        return cfg.text.exp is None or cfg.text.exp.mtp_full_norm

    @property
    def architectures(self) -> tuple[str, ...]:
        from ..config import ARCHITECTURES

        return ARCHITECTURES

    @property
    def model_types(self) -> tuple[str, ...]:
        from ..config import TEXT_MODEL_TYPES

        return TEXT_MODEL_TYPES

    def parse(self, raw, path, generation, yarn_factor):
        """config.parse_qwen."""
        from ..config import parse_qwen

        return parse_qwen(raw, path=path, generation=generation, yarn_factor=yarn_factor)

    def kernel_problems(self, cfg) -> list[str]:
        """config.qwen_kernel_problems."""
        from ..config import qwen_kernel_problems

        return qwen_kernel_problems(cfg)

    def text_model(self, cfg) -> type:
        """Qwen4ExpTextModel for Qwen4-Exp models, else Qwen35TextModel."""
        if cfg.text.exp is not None:
            from ..model.qwen4_exp import Qwen4ExpTextModel

            return Qwen4ExpTextModel
        from ..model.qwen3_5 import Qwen35TextModel

        return Qwen35TextModel

    def cache_layout(self, text, tp=1, rank=None, extra_attention_layers=(), kv_split=1, device_type="cuda"):
        """Per Gated DeltaNet layer (and its visits in the extra passes of a looped model) the convolution state
        ("conv", activation dtype) and the FP32 recurrent state ("ssm"); per attention layer (with the MTP layer and
        the loop visits) the KV cache ("attn"). Qwen4-Exp models add per attention layer the pooled indexer keys
        ("pooled", one per indexer_compress tokens) and on CUDA the ring of raw indexer keys ("idx_ring", per slot),
        on the CPU the raw indexer key of every token ("idx"); per PLE layer the convolution inputs ("ple_conv"); per
        token its rotary positions ("positions"); and per slot the last tokens ("ple_tokens")."""
        from ..split import head_split, max_head_split

        if rank is None:
            kv_heads = max_head_split(text.num_heads, text.num_kv_heads, tp)[0]
            hk, hv = max_head_split(text.gdn_v_heads, text.gdn_k_heads, tp)
        else:
            kv_heads = head_split(text.num_heads, text.num_kv_heads, rank, tp).num_kv
            gdn = head_split(text.gdn_v_heads, text.gdn_k_heads, rank, tp)
            hk, hv = gdn.num_kv, gdn.num_heads
        conv_dim = 2 * hk * text.gdn_k_dim + hv * text.gdn_v_dim
        kv: dict[int, list] = {}
        states: dict[int, list] = {}
        for i in tuple(text.linear_layers) + text.loop_linear_visits:
            states.setdefault(i, []).extend((
                StateSpec("conv", (conv_dim, text.conv_kernel - 1), ACTIVATION, "window"),
                StateSpec("ssm", (hv, text.gdn_k_dim, text.gdn_v_dim), "float32", "recurrent")))
        e = text.exp
        cuda = device_type == "cuda"
        key_dtype = "float16" if cuda else ACTIVATION
        for i in tuple(text.attention_layers) + tuple(extra_attention_layers) + text.loop_attention_visits:
            kv.setdefault(i, []).append(KVSpec("attn", kv_heads, text.head_dim, split=kv_split))
            if e is None:
                continue
            if not cuda:
                kv[i].append(KVSpec("idx", 0, e.indexer_head_dim, values=False, dtype=key_dtype))
            kv[i].append(KVSpec("pooled", 0, e.indexer_head_dim, values=False, dtype=key_dtype,
                                pool=e.indexer_compress))
            if cuda:
                states.setdefault(i, []).append(StateSpec("idx_ring", (IDX_RING, e.indexer_head_dim), key_dtype,
                                                          "positional"))
        token, slot = (), ()
        if e is not None:
            history = (e.ple_conv_kernel - 1) * e.ngram_size
            for i in e.ple_layers:
                states.setdefault(i, []).append(StateSpec("ple_conv", (history, e.hc_count * text.hidden_size),
                                                          "float32", "window"))
            token = (KVSpec("positions", 0, 3, values=False, dtype="int32"),)
            slot = (StateSpec("ple_tokens", (e.ngram_size - 1,), "int64", "window"),)
        layers = tuple(LayerCache(i, tuple(kv.get(i, ())), tuple(states.get(i, ())))
                       for i in sorted(set(kv) | set(states)))
        return CacheLayout(layers, token, slot)

    def bind_cache(self, cache) -> None:
        """The attribute names that the Qwen model code reads: k_all, v_all, k_scale_all, v_scale_all and the
        per-layer k, v, k_scale, v_scale; conv_all, state_all, conv, state; idx_all, idx_k, pooled_all, pooled,
        idx_ring_all, idx_ring, positions, ple_tokens, ple_conv (None or empty when the model has none)."""
        attn = cache.kv_groups.get("attn")
        cache.k_all = attn.k if attn is not None else None
        cache.v_all = attn.v if attn is not None else None
        cache.k_scale_all = attn.k_scale if attn is not None else None
        cache.v_scale_all = attn.v_scale if attn is not None else None
        cache.k = attn.views("k") if attn is not None else {}
        cache.v = attn.views("v") if attn is not None else {}
        cache.k_scale = attn.views("k_scale") if attn is not None and attn.k_scale is not None else {}
        cache.v_scale = attn.views("v_scale") if attn is not None and attn.v_scale is not None else {}
        for name, stacked, per_layer in (("conv", "conv_all", "conv"), ("ssm", "state_all", "state"),
                                         ("idx_ring", "idx_ring_all", "idx_ring")):
            group = cache.state_groups.get(name)
            setattr(cache, stacked, group.data if group is not None else None)
            setattr(cache, per_layer, group.views() if group is not None else {})
        for name, stacked, per_layer in (("idx", "idx_all", "idx_k"), ("pooled", "pooled_all", "pooled")):
            group = cache.kv_groups.get(name)
            setattr(cache, stacked, group.k if group is not None else None)
            setattr(cache, per_layer, group.views("k") if group is not None else {})
        positions = cache.token_data.get("positions")
        cache.positions = positions
        cache.ple_tokens = cache.slot_data.get("ple_tokens")
        ple = cache.state_groups.get("ple_conv")
        cache.ple_conv = ple.data if ple is not None else None

    def kv_split(self, cfg, tp, block_size) -> int:
        """Qwen4-Exp models on more GPUs than KV heads split when the ranks form equal groups per KV head
        (split.kv_groups) and the group size divides the indexer's block of tokens and the cache block, unless
        SEVENTY_KV_SPLIT=0. Rank i of a group keeps the tokens at cache slots s with s % group == i."""
        from ..split import kv_groups

        t = cfg.text
        if t.exp is None or tp < 2 or os.environ.get("SEVENTY_KV_SPLIT", "1") == "0":
            return 1
        groups = kv_groups(t.num_heads, t.num_kv_heads, tp)
        if groups is None:
            return 1
        g = len(groups[0])
        return g if t.exp.indexer_compress % g == 0 and block_size % g == 0 else 1

    def can_split_kv(self, cfg) -> bool:
        """Qwen4-Exp models only."""
        return cfg.text.exp is not None

    def layer_kind(self, cfg, index: int) -> str:
        """The mixer type, and "+ple" for a Qwen4-Exp layer with n-gram embeddings."""
        exp = cfg.text.exp
        return cfg.text.layer_types[index] + ("+ple" if exp is not None and index in exp.ple_layers else "")

    def names_have_mtp(self, names) -> bool:
        """config.qwen_names_have_mtp."""
        from ..config import qwen_names_have_mtp

        return qwen_names_have_mtp(names)

    def mtp_drafter(self, model_path, model, device, dtype, par, tokens):
        """ExpMtpDrafter for Qwen4-Exp models, else MtpDrafter."""
        if getattr(model.cfg, "exp", None) is not None:
            from ..model.mtp_exp import ExpMtpDrafter

            return ExpMtpDrafter(model_path, model, device, dtype, par=par, tokens=tokens)
        from ..model.mtp import MtpDrafter

        return MtpDrafter(model_path, model, device, dtype, par=par, tokens=tokens)

    def tokenizer_file(self, path: Path) -> Path:
        """qwen4_chat.tokenizer_path: tokenizer.json, or Qwen4's tokenizer-compat/tokenizer.json."""
        from ..api.qwen4_chat import tokenizer_path

        return tokenizer_path(path)

    def chat(self, model_path: Path, cfg) -> ChatSetup:
        """Qwen4's own chat encoding (qwen4_chat.Encoder) for a folder with encoding_qwen4.py, else the chat template
        of the folder: thinking is on when the rendered prompt ends in an open thinking block (a template can default
        to thinking off); the reply parser of seventy.api.parsing."""
        from tokenizers import Tokenizer

        from .. import multimodal
        from ..api import qwen4_chat
        from ..api.chat import ChatTemplate, take_prompt_options
        from ..api.parsing import THINK_START, OutputParser
        from ..api.prefix_tokens import PrefixTokenizer
        from ..api.server import closing_tokens

        tokenizer_file = qwen4_chat.tokenizer_path(model_path)
        qwen4 = qwen4_chat.is_qwen4_folder(model_path)
        tokenizer = qwen4_chat.decoding_tokenizer(tokenizer_file) if qwen4 else \
            Tokenizer.from_file(str(tokenizer_file))
        encoder = qwen4_chat.Encoder.from_file(tokenizer_file) if qwen4 else None
        template = ChatTemplate(model_path) if encoder is None else None
        prompt_tokens = PrefixTokenizer(tokenizer)

        def prompt(messages, tools, kwargs, has_media):
            gen, cont = take_prompt_options(kwargs)
            if encoder is not None:
                options = {k: kwargs[k] for k in ("enable_thinking", "reasoning_effort", "preserve_thinking")
                           if k in kwargs}
                segments = encoder.encode(messages, tools, add_generation_prompt=gen, continue_final_message=cont,
                                          **options)
                return encoder.ids(segments), encoder.thinking_open(segments)
            text = template.render(multimodal.template_messages(messages) if has_media else messages, tools=tools,
                                   add_generation_prompt=gen, continue_final_message=cont, **kwargs)
            return prompt_tokens.encode(text), gen and text.rstrip().endswith(THINK_START)

        return ChatSetup(tokenizer=tokenizer, prompt=prompt,
                         prompt_options=template.prompt_options() if template is not None
                         else frozenset({"add_generation_prompt", "continue_final_message"}),
                         parser=lambda reasoning, tools: OutputParser(reasoning=reasoning, tools=tools),
                         closing=closing_tokens(encoder, tokenizer), reply_format="qwen",
                         close_with=lambda text: closing_tokens(encoder, tokenizer, text))

    def kv_dtype_default(self, cfg) -> str:
        """int8g32 for the Qwen4-Exp models (Qwen4 MoE and Flash-Next: ExpConfig), int8 for the others. With int8
        (one scale per token and KV head) a few large value channels coarsen the steps of all the others: the
        attention output moves from the fp16 one by 1.4 % on Qwen4-35B-A3B NVFP4 (median layer, 48 multiple-choice
        prompts; one FP16 rounding of the output: 0.02 %) and by 1.65 % on a Flash-Next GGUF build (IQ4_XS, median of
        its 12 attention layers), and the log probabilities of Qwen4's answer letters are 0.26 to 0.34 nats from an
        FP32 run of the same weights on 1, 2 and 4 GPUs (fp16: 0.18 to 0.26; median per letter). int8g32 gives each
        group of 32 values its own scale: the attention output then moves by 0.58 % on Qwen4 (worst layer 0.88 %, int8
        1.94 %) and 0.94 % on Flash-Next (worst layer 1.17 %, int8 2.39 %), for 4.3 % more KV cache memory per token
        than int8 (Qwen4, one GPU, with the MTP layer; 544 instead of 520 bytes per token and KV head)."""
        return "int8g32" if cfg.text.exp is not None else "int8"

    def kv_formats(self, cfg) -> tuple[str, ...]:
        """int8, int8g32 and fp16 for the Qwen4-Exp models (their sparse attention kernels, csrc/qsa.cu, and the
        reference path read the grouped format); int8 and fp16 for the others."""
        return ("int8", "int8g32", "fp16") if cfg.text.exp is not None else self.kv_dtypes

    def panel_details(self, cfg) -> dict:
        """The residual streams of a Qwen4-Exp model (hyper-connections); thinking on or off and the thinking of
        earlier turns (enable_thinking, preserve_thinking)."""
        return {"streams": cfg.text.exp.hc_count if cfg.text.exp is not None else 1, "thinking": "switch",
                "preserve": True}

    def split_counts(self, cfg) -> list[tuple[str, int]]:
        """Attention heads and Gated DeltaNet value heads."""
        return [("attention heads", cfg.text.num_heads), ("Gated DeltaNet value heads", cfg.text.gdn_v_heads)]

    @staticmethod
    def _nextn_inside(path) -> list:
        """The tensors (name, dims, type) of the MTP layer (llama.cpp's nextn block) inside the model files of a GGUF
        folder, without the block's own embedding table and output head; [] without one. gguf.GGUFCheckpoint loads
        this block, not a separate MTP file, when the model files hold it."""
        from ..config import is_gguf_folder
        from ..gguf import header, model_files

        if not is_gguf_folder(path):
            return []
        main = model_files(path)[0]
        if not main:
            return []
        meta = header(main[0]).metadata
        arch = meta.get("general.architecture")
        nextn = int(meta.get(f"{arch}.nextn_predict_layers", 0) or 0)
        if not nextn:
            return []
        block = f"blk.{int(meta[f'{arch}.block_count']) - nextn}."
        own = ("nextn.embed_tokens.weight", "nextn.shared_head_head.weight")
        return [(name, dims, kind) for f in main for name, dims, kind, _ in header(f).tensors
                if name.startswith(block) and not name.endswith(own)]

    def gguf_mtp_bytes(self, path, offload: float = 0.0) -> int:
        """Family.gguf_mtp_bytes, or 0 when the model files hold the MTP layer (checkpoint_bytes counts it there),
        with the routed experts and the router rows that the MTP layer loads (_gguf_mtp_file). ISTA-DASLab's Coder
        build with ggml-org's MTP file on one GPU at --expert-offload 0.25: 1.47 GB (256 of the file's 512 experts),
        2.81 GB with all 512 (2.1.0 engine starts)."""
        from ..memory import gguf_gpu_bytes

        tensors = self._gguf_mtp_file(path, offload)
        return gguf_gpu_bytes(tensors, False, self.gguf_fp16_names, fp16_keep=self.gguf_fp16_keep)[0] if tensors else 0

    @per_folder_state
    def _gguf_mtp_file(self, path, offload: float = 0.0) -> list:
        """The tensors (name, dims, type) of the MTP layer of a separate MTP file of a GGUF folder (_gguf_mtp_layer;
        [] when the model files hold the layer or there is no such file), with the routed experts and the router
        rows that moe.MoE loads: mtp_layer_experts of the model's count (gguf.config_overrides), the file's and the
        share of the experts in host memory (offload). Read once per state of the folder's files
        (folder_cache.per_folder_state); the list is shared: callers read it only."""
        from ..config import is_gguf_folder

        if path is None or not is_gguf_folder(path) or self._nextn_inside(path):
            return []
        tensors = self._gguf_mtp_layer(path)
        count = self.mtp_experts(path, offload) if tensors else None
        return [(n, tuple(dims[:2]) + (count,) if n.endswith("_exps.weight") and count and len(dims) == 3
                 and dims[2] > count else (dims[0], count) if n.endswith(".ffn_gate_inp.weight") and count
                 and len(dims) == 2 and dims[1] > count else dims, kind) for n, dims, kind in tensors]

    def mtp_experts(self, path, offload: float = 0.0) -> int | None:
        """Family.mtp_experts: mtp_layer_experts of the model's count (gguf.config_overrides) and the rows of the MTP
        file's router, or None without such a file."""
        from ..config import is_gguf_folder
        from ..gguf import config_overrides

        if path is None or not is_gguf_folder(path) or self._nextn_inside(path):
            return None
        rows = [dims[1] for n, dims, _ in self._gguf_mtp_layer(path) if n.endswith(".ffn_gate_inp.weight")
                and len(dims) == 2]
        model = config_overrides(path).get("num_experts")
        if not rows or not model:
            return None
        return mtp_layer_experts(model, int(rows[0]), offload)

    def gguf_mtp_layer_bytes(self, path) -> int:
        """The MTP layer inside the model files (_nextn_inside) as memory.gguf_gpu_bytes keeps it. Unsloth's
        Qwen4-35B-A3B UD-Q4_K_XL: 0.61 GB; the engine's MTP drafter took 0.62 GB (its separate Q8_0 MTP file counts
        0.91 GB and stays unread)."""
        from ..memory import gguf_gpu_bytes

        inside = self._nextn_inside(path)
        return gguf_gpu_bytes(inside, False, self.gguf_fp16_names, fp16_keep=self.gguf_fp16_keep)[0] if inside else 0

    def _gguf_mtp_layer(self, path) -> list:
        """The tensors (name, dims, type) of the MTP layer that gguf.GGUFCheckpoint loads from a GGUF folder: the
        block inside the model files (_nextn_inside), else the last block of the first MTP file, without the block's
        own embedding table and output head; [] without one."""
        from ..gguf import header, model_files

        inside = self._nextn_inside(path)
        files = model_files(path)[1] if not inside else []
        if inside or not files:
            return inside
        h = header(files[0])
        arch = h.metadata.get("general.architecture")
        block = f"blk.{int(h.metadata[f'{arch}.block_count']) - 1}."
        own = ("nextn.embed_tokens.weight", "nextn.shared_head_head.weight")
        return [(name, dims, kind) for name, dims, kind, _ in h.tensors
                if name.startswith(block) and not name.endswith(own)]

    @per_folder_state
    def gguf_hc_bytes(self, cfg, path, mtp: bool = False) -> tuple[int, int] | None:
        """(GPU bytes that each GPU keeps of the hyper-connections' weights, the bytes of them that
        memory.checkpoint_bytes and the MTP layer's count hold) of a Qwen4-Exp GGUF folder (with mtp, the MTP layer's
        two and its mixer too); None for other folders and without a folder. Each GPU keeps all of them
        (model.qwen4_exp.HyperConnection): in Q8_0 (HC_Q8) when all weights of the hyper-connection are Q8_0 in the
        file, as memory.gguf_gpu_bytes counts them; else in FP16, the first product's rows (mix rows, then injection
        rows) padded to 8. The MTP layer's two hyper-connections stay in FP16 when the file has their mix and
        injection rows in one tensor (gguf.GGUFCheckpoint reads it in slices). Unsloth's Qwen4-35B-A3B UD-Q4_K_XL
        (80 Q8_0 hyper-connections, the output mixer in Q8_0): 0.364 GB on each GPU, the FP16 count 0.690 GB. Read
        once per state of the folder's files (folder_cache.per_folder_state)."""
        from ..config import is_gguf_folder
        from ..gguf import header, model_files
        from ..memory import gguf_gpu_bytes

        e = cfg.text.exp
        if e is None or path is None or not is_gguf_folder(path):
            return None
        main = model_files(path)[0]
        if not main:
            return None
        width, rank = cfg.text.hidden_size * e.hc_count, e.hc_lowrank
        layers = cfg.text.num_layers
        block = re.compile(r"^blk\.(\d+)\.hc_(attn|ffn)_(down_inject|down|inject|up)\.weight$")
        mixer = re.compile(r"^(output_hc_|blk\.\d+\.nextn\.hc_head_)(down|up)\.weight$")
        sources = [(False, [(n, dims, kind) for f in main for n, dims, kind, _ in header(f).tensors])]
        if mtp:
            sources.append((True, self._gguf_mtp_layer(path)))
        groups: dict[tuple, list] = {}
        for in_mtp, tensors in sources:
            for name, dims, kind in tensors:
                b, m = block.match(name), mixer.match(name)
                if b and (in_mtp or int(b.group(1)) < layers):
                    groups.setdefault((in_mtp, b.group(1), b.group(2)), []).append((name, dims, kind, b.group(3)))
                elif m and in_mtp == m.group(1).startswith("blk."):
                    groups.setdefault((in_mtp, None, "mixer"), []).append((name, dims, kind, m.group(2)))
        kept = counted = 0
        for (in_mtp, _, branch), parts in groups.items():
            count = gguf_gpu_bytes([p[:3] for p in parts], False, self.gguf_fp16_names,
                                   fp16_keep=self.gguf_fp16_keep)[0]
            q8 = HC_Q8 and all(p[2] == "Q8_0" for p in parts) and not (
                in_mtp and any(p[3] == "down_inject" for p in parts))
            first = rank + (e.hc_count if branch != "mixer" else 0)
            kept += count if q8 else (-(-first // 8) * 8 + rank) * width * 2
            counted += count
        return kept, counted

    @per_folder_state
    def mtp_fc_bytes(self, path, default: int) -> int:
        """The bytes that the counts of the weights (memory.checkpoint_bytes, the MTP layer's) hold of the input
        projections of a Qwen4-Exp MTP layer (fc_embedding and fc_hidden; llama.cpp's eh_proj): from the files of a
        folder (a GGUF folder: as memory.gguf_gpu_bytes counts them), else default. Read once per state of the
        folder's files (folder_cache.per_folder_state)."""
        from ..config import is_gguf_folder
        from ..memory import counted_bytes, gguf_gpu_bytes

        if path is None:
            return default
        if is_gguf_folder(path):
            fc = [t for t in self._gguf_mtp_layer(path) if t[0].endswith(".nextn.eh_proj.weight")]
            return gguf_gpu_bytes(fc, False, self.gguf_fp16_names, fp16_keep=self.gguf_fp16_keep)[0] if fc else default
        return counted_bytes(path, lambda n: n in ("mtp.fc_embedding.weight", "mtp.fc_hidden.weight")) or default

    def activation_bytes(self, cfg, rows: int, tp: int = 1, gguf: bool = False, least: bool = False) -> int:
        """The buffers of the tiled GGUF expert kernel of a mixture-of-experts model with GGUF experts
        (memory.moe_gguf_pair_bytes); 0 otherwise. A Qwen4-Exp model: 0 on every GPU count, its prompt step is
        layer_peak_bytes and mtp_pass_bytes, which count the MTP layer's expert buffers (with these terms the estimate
        of UD-Q4_K_XL with MTP was 165 MB above its measured steps on 2 to 4 GPUs, and 176 MiB on one GPU since the
        buffers share one allocation: moe.prompt_rows). Qwen4-35B-A3B UD-Q4_K_XL with its MTP file on one GPU measured
        a prompt step of 1,551,363,072 bytes (2026-12-31), as the GGUF builds on one GPU without a drafter
        (bartowski's Q4_K_M; unsloth's UD-Q4_K_XL with --expert-offload 0.5 and --expert-compute cpu): 2.5 MiB below
        layer_peak_bytes; before moe.prompt_rows the MTP layer's experts took 1.73 GiB. least: 0
        (Family.activation_bytes)."""
        from ..memory import moe_gguf_pair_bytes

        if least or cfg.text.exp is not None:
            return 0
        return moe_gguf_pair_bytes(cfg, rows, tp) if gguf else 0

    def graph_bytes(self, cfg, tp: int = 1, captures: bool = False, drafter: str | None = None, *,
                    streams: int | None = None, least: bool = False) -> int:
        """Family.graph_bytes: on one GPU a quarter GiB when the prompt steps capture features for a DFlash2 or DSpark
        drafter (its blocks of 8 rows per stream; Qwen4-35B-A3B NVFP4 with RadixArk's DFlash2: 0.217 and 0.236 GiB,
        Qwen3.8 27B NVFP4 with incoai's DFlash2: 0.219 GiB), else an eighth (the MTP layer's 4 rows per stream or none;
        UD-Q4_K_XL with MTP: 0.115 GiB). On tp GPUs, with such a drafter a quarter of it plus three quarters over tp
        (the verify rows' logits and the drafter's work split over the GPUs), the most that starts on 2 to 4 GPUs took
        (Qwen4 NVFP4 with DFlash2 0.14 and 0.10 GiB on 2 and 4 GPUs; the 27B with DFlash2 0.121, 0.105 and 0.084 GiB
        on 2, 3 and 4 GPUs; half of it plus half over tp gave 0.07 GiB more on 4 GPUs); without, half of it plus half
        over tp (UD-Q4_K_XL with MTP 0.074 GiB on 2 to 4 GPUs); a Qwen4-Exp model without such a drafter
        EXP_GRAPHS_BASE plus half of the eighth GiB over tp.
        A model without hyper-connections whose linear layers are NVFP4 (compressed-tensors, cfg.quant), without a
        drafter and a loop adapter, has the graphs of plain decode steps: the logits and block tables of their buckets
        (memory.decode_graph_bytes at the model's context, the same on every GPU count) and DECODE_GRAPH_REST (least:
        without it). Qwen3.8 27B QUASAR NVFP4 with 8 streams measured 42,807,296 and 42,844,160 bytes on 1 and 4
        GPUs; the rule above gave 128 and 80 MiB (it holds the speculative graphs of the MTP layer, 4 rows a stream).
        Other weight formats keep the rule above: the decode graphs of the BF16 builds of Qwen3.8 2B and 4B measured
        27,529,216 and 41,485,312 bytes more than their logits and tables on one GPU.
        least: Family.graph_bytes' least with every drafter and weight format. The rules above take the most that
        starts measured: Qwen3.8 27B NVFP4 with the MTP layer on 4 GPUs measured 49,131,520 bytes for the rule's 80
        MiB, Qwen3.8 Flash-Next FP4-Local without a drafter on 4 GPUs 67,764,224 bytes for its 83 MiB."""
        from ..memory import decode_graph_bytes

        t = cfg.text
        if least:
            return super().graph_bytes(cfg, tp, captures, drafter, streams=streams, least=True)
        if captures:
            return self.graph_reserve // 4 + 3 * self.graph_reserve // (4 * tp)
        if drafter is None and cfg.quant.method == "nvfp4" and t.exp is None and t.loop is None:
            return decode_graph_bytes(t.vocab_size, streams, t.max_context) + DECODE_GRAPH_REST
        one = self.graph_reserve // 2
        if cfg.text.exp is not None:
            return EXP_GRAPHS_BASE + one // (2 * tp)
        return one // 2 + one // (2 * tp)

    def dense_q8_whole(self, cfg) -> tuple[str, ...]:
        """Family.dense_q8_whole: each GPU computes the key and value projections of the n-gram embedding in full
        (qwen4_exp, the GPU path)."""
        return (r"\.ple\.(?:key|value)_proj\.weight$",)

    def weight_growth(self, cfg, path, tp: int = 1, mtp: bool = False, routed: int | None = None,
                      offload: float = 0.0) -> int:
        """Family.weight_growth, the parts that every GPU holds in full: each MoE layer's router and its FP16 copy with
        the shared expert's gate for the decode product (moe.MoE.use_fp16_gates: rows padded to 32; the MTP layer's
        with the experts that it loads: mtp_experts, by offload); the fullest GPU's part beyond an equal share where
        the split is not even (uneven_bytes); the vision tower as the GPUs keep it (vision_growth); the padded rows and
        the row factors of NVFP4 GEMM weights (nvfp4_gemm_growth); for the models without hyper-connections the norms of
        the layers, of the attention heads and of the Gated DeltaNet output in FP32 (the files count 2 bytes a value);
        and for Qwen4-Exp models each attention layer's indexer projection and its FP16 copy
        (qwen4_exp.QSAIndexer.proj16), the hyper-connections (packed with their injection rows padded to 8; the
        Q8_0 ones of a GGUF folder in Q8_0: gguf_hc_bytes), their norms in FP32 (the files count 2 bytes a value)
        and workspace (hc_work_bytes), the n-gram embedding's key and value projections and norms (FP32), and
        EXP_SMALL_BYTES; with mtp the MTP layer's too, its two input projections (mtp_exp.ExpMtpDrafter:
        fc_embedding and fc_hidden, FP16 on every GPU; mtp_fc_bytes), its input norms (FP32) and the unit weights of
        its embedding add (MTP_EXP_ROWS). Measured weights of rank 0: Qwen4-35B-A3B NVFP4 on 1 / 2 / 4 GPUs 24.877
        / 12.884 / 6.983 GB, the estimate within 0.3 %; on 3 GPUs Qwen4 9.075 GB and Qwen3.8 Flash-Next FP4 26.833
        GB, the estimate 2 MiB above (before the uneven split and the vision tower, 129 and 245 MiB below); unsloth's
        Qwen4-35B-A3B UD-Q4_K_XL on 1 / 2 / 4 GPUs 24.761 / 12.664 / 6.667 GB, the estimate 0.7 to 0.9 MiB above
        (before the Q8_0 hyper-connections and the vision projector's names, 0.6 and 103 MiB below on 1 and 2 GPUs
        and 102 MiB above on 4); Qwen3.8 27B QUASAR NVFP4 on 1 to 4 GPUs 19.736 / 9.880 / 6.827 / 4.951 GB, the
        estimate 0.03 to 0.3 MiB above (before the NVFP4 GEMM weights and the FP32 norms, 9.8 to 19.7 MiB below)."""
        t, fp16 = cfg.text, 2
        layers = t.num_layers + (1 if mtp else 0)
        attention = sum(1 for k in t.layer_types if k == "full_attention") + (1 if mtp else 0)
        out = 0
        if t.is_moe:
            own = (self.mtp_experts(path, offload) or t.num_experts) if mtp else t.num_experts
            for rows, count in ((t.num_experts, t.num_layers), (own, 1 if mtp else 0)):
                router = rows * t.hidden_size * fp16
                gates = -(-(rows + 1) // 32) * 32 * t.hidden_size * fp16
                out += count * (router - router // tp + gates)
        out += self.uneven_bytes(cfg, path, tp, mtp, routed, offload) + self.vision_growth(cfg, path, tp)
        out += self.nvfp4_gemm_growth(cfg, path, tp)
        if t.exp is None:
            gdn = sum(1 for k in t.layer_types if k != "full_attention")
            norms = 2 * t.num_layers * t.hidden_size + 2 * (attention - (1 if mtp else 0)) * t.head_dim
            norms += gdn * t.gdn_v_dim + t.hidden_size if t.gdn_v_heads else t.hidden_size
            out += 2 * norms * fp16 - norms * fp16 // tp
        e = t.exp
        if e is not None:
            proj = (e.indexer_heads + e.indexer_kv_heads) * e.indexer_head_dim * t.hidden_size * fp16
            out += attention * (2 * proj - proj // tp)
            width = t.hidden_size * e.hc_count
            hc = self.gguf_hc_bytes(cfg, path, mtp)
            if hc is None:
                stored = 2 * e.hc_lowrank * width * fp16 + e.hc_count * width * fp16
                blocks = 2 * layers
                mixers = 1 + (1 if mtp else 0)
                hc = (blocks * (2 * e.hc_lowrank + 8) * width * fp16 + mixers * 2 * e.hc_lowrank * width * fp16,
                      blocks * stored + mixers * 2 * e.hc_lowrank * width * fp16)
            out += hc[0] - hc[1] // tp
            ple = (width * e.ple_embed_dim + e.ple_embed_dim ** 2) * fp16 * len(e.ple_layers)
            out += ple - ple // tp
            norms = (2 * layers + 1 + (1 if mtp else 0) + 3 * len(e.ple_layers)) * width
            norms += t.hidden_size + width if mtp else 0
            out += 2 * norms * fp16 - norms * fp16 // tp + hc_work_bytes(cfg) + EXP_SMALL_BYTES
            if mtp:
                fc = 2 * t.hidden_size * t.hidden_size * fp16
                out += fc - self.mtp_fc_bytes(path, fc) // tp + MTP_EXP_ROWS * e.hc_count * 4
        if mtp and path is not None:
            out += self.mtp_drafter_growth(cfg, path, tp)
        return out

    def mtp_drafter_growth(self, cfg, path, tp: int = 1) -> int:
        """What the MTP drafter keeps on the fullest of tp GPUs beyond an equal share of the MTP layer's file bytes:
        an NVFP4 copy of the GPU's rows of an LM head that the model keeps in FP16 (memory.head_in_fp16; model.mtp
        _nvfp4_head: half a byte per value and an E4M3 scale per 16 values, 9/16 bytes a value), and for the MTP
        layer of a dense model (model.mtp.MtpDrafter) its 16-bit projections in
        NVFP4: the input projection whole on every GPU, the attention and MLP projections split by heads and columns.
        Measured drafters (engine starts of the 2.1.0 code): Qwen3.8 27B QUASAR NVFP4 955,396,096 bytes on one GPU
        and 261,091,840 on 4 (the file share: 849,398,784 and 212,349,696); Flash-Next FP4-Local on one GPU at
        --expert-offload 0.8 1,969,731,072 (the allocations: its head copy 357,580,800; the file share
        1,604,584,960). Without a folder (the catalog): 0 (the growth_bytes fact counts it)."""
        from ..memory import VOCAB_ALIGN, balanced, head_in_fp16
        from ..config import is_gguf_folder

        t = cfg.text
        out = 0
        if head_in_fp16(cfg, path):
            v0, v1 = balanced(t.vocab_size, tp, 0, VOCAB_ALIGN)
            out += (v1 - v0) * t.hidden_size // 2 + (v1 - v0) * t.hidden_size // 16
        if t.exp is not None or is_gguf_folder(path):
            return out
        whole, split = self.mtp_projection_values(path)
        return out + whole * 9 // 16 - whole * 2 // tp + split * 9 // 16 // tp - split * 2 // tp

    @per_folder_state
    def mtp_projection_values(self, path) -> tuple[int, int]:
        """(values of the MTP layer's 16-bit input projection, values of its 16-bit attention and MLP projections)
        in the safetensors files of the model folder path (mtp_drafter_growth); read once per state of the folder's
        files (folder_cache.per_folder_state)."""
        from ..memory import _shard_files, _shard_meta

        whole = split = 0
        names = re.compile(r"^mtp\.(fc|layers\.0\.self_attn\.[qkvo]_proj|layers\.0\.mlp\.(gate|up|down)_proj)\.weight$")
        for f in _shard_files(Path(path)):
            st = f.stat()
            for name, dtype, shape, _ in _shard_meta(str(f), st.st_size, st.st_mtime_ns):
                m = names.match(name)
                if m and dtype in ("BF16", "F16"):
                    values = 1
                    for d in shape:
                        values *= d
                    if m.group(1) == "fc":
                        whole += values
                    else:
                        split += values
        return whole, split

    def uneven_bytes(self, cfg, path, tp: int, mtp: bool = False, routed: int | None = None,
                     offload: float = 0.0) -> int:
        """What the fullest of tp GPUs keeps beyond an equal share of the files' bytes (memory.counted_bytes: FP8
        rows at one byte a value, GGUF blocks as the GPUs keep them) where the split is not even (SPLIT_PARTS): the
        attention layers' query, key, value and output projections by the GPU's heads (split.head_split, narrowed
        as model.qwen3_5.AttentionLayer narrows it: with fewer KV heads than GPUs, a GPU of a Qwen4-Exp model
        computes all query heads of its KV head), the Gated DeltaNet projections by the GPU's key heads and value
        heads (head_split of the value heads over the key heads; the convolution in FP32, also on one GPU: the
        files count 2 bytes a value), the routed experts
        (split.balanced: 171 of 512 on 3 GPUs; memory.routed_expert_bytes), the columns of the shared expert and of
        the dense MLP (split.MLP_ALIGN units) and the rows of the output head and the embedding (split.VOCAB_ALIGN
        units). Without mtp, not the MTP layer's tensors; with mtp, also those of a separate GGUF MTP file
        (_gguf_mtp_file: Flash-Next Coder's MTP drafter on 3 and 4 GPUs keeps all query heads of its KV head, 8.3
        and 9.1 MB above the estimate without them). Not the vision tower (vision_growth; the names of a GGUF
        vision projector file are like those of the layers: Qwen4-35B-A3B's ffn_up, ffn_down and attn_qkv, 0.75 GB,
        counted 0.27 GB below the GPU's share on 2 GPUs). Without a folder (the catalog), from the shapes at 2 bytes
        a value, the routed experts from routed when given. Qwen3.8 Flash-Next FP4 on 3 GPUs: 0.15 GiB (experts
        42 MiB, Gated DeltaNet 62 MiB, attention 52 MiB, shared expert 16 MiB)."""
        from ..split import MLP_ALIGN, VOCAB_ALIGN, balanced, head_split

        t = cfg.text
        if tp == 1 and not t.gdn_v_heads:
            return 0
        h, d = t.hidden_size, t.head_dim
        ks, vs = t.gdn_key_size, t.gdn_value_size
        if path is not None:
            files, experts = self.split_part_bytes(path, t.is_moe, mtp)
            files = dict(files)
            own = self._gguf_mtp_file(path, offload) if mtp else []
            if own:
                from ..memory import gguf_gpu_bytes

                count = lambda keep: gguf_gpu_bytes([x for x in own if keep(x[0])], False, self.gguf_fp16_names,
                                                    fp16_keep=self.gguf_fp16_keep)[0]
                files = {part: files[part] + count(lambda n, rx=rx: rx.search(n) is not None)
                         for part, rx in SPLIT_PARTS.items()}
                experts += count(lambda n: n.endswith("_exps.weight")) if t.is_moe else 0
        else:
            attention = sum(1 for k in t.layer_types if k == "full_attention") + (1 if mtp else 0)
            gdn = sum(1 for k in t.layer_types if k != "full_attention")
            mlp = t.num_layers + (1 if mtp else 0)
            files = {"query": 2 * attention * 2 * t.num_heads * d * h, "kv": 2 * attention * 2 * t.num_kv_heads * d * h,
                     "output": 2 * attention * t.num_heads * d * h, "gdn_qkv": 2 * gdn * (2 * ks + vs) * h,
                     "gdn_qkvz": 0, "gdn_value": 2 * gdn * (vs + 2 * t.gdn_v_heads) * h,
                     "gdn_conv": 2 * gdn * (2 * ks + vs) * t.conv_kernel,
                     "gdn_out": 2 * gdn * vs * h, "vocab": 2 * 2 * t.vocab_size * h,
                     "shared": 2 * mlp * 3 * h * t.shared_expert_intermediate_size if t.is_moe else 0,
                     "dense": 0 if t.is_moe else 2 * mlp * 3 * h * t.intermediate_size}
            experts = (routed or 2 * mlp * t.num_experts * 3 * h * t.moe_intermediate_size) if t.is_moe else 0
        if tp == 1:
            return files["gdn_conv"]
        qkv = 2 * ks + vs
        sizes = (("shared", t.shared_expert_intermediate_size), ("dense", t.intermediate_size))

        def extra(rank: int) -> float:
            a = head_split(t.num_heads, t.num_kv_heads, rank, tp)
            a = a.narrow() if t.exp is None else a
            out = (files["query"] * a.num_heads / t.num_heads + files["kv"] * a.num_kv / t.num_kv_heads
                   + files["output"] * a.num_own / t.num_heads)
            if t.gdn_v_heads:
                g = head_split(t.gdn_v_heads, t.gdn_k_heads, rank, tp)
                key, value = g.num_kv / t.gdn_k_heads, g.num_heads / t.gdn_v_heads
                out += (files["gdn_qkv"] * (2 * ks * key + vs * value) / qkv + files["gdn_value"] * value
                        + files["gdn_qkvz"] * (2 * ks * key + 2 * vs * value) / (qkv + vs)
                        + 2 * files["gdn_conv"] * (2 * ks * key + vs * value) / qkv
                        + files["gdn_out"] * g.num_own / t.gdn_v_heads)
            for part, total in sizes:
                if files[part] and total:
                    c0, c1 = balanced(total, tp, rank, MLP_ALIGN)
                    out += files[part] * (c1 - c0) / total
            v0, v1 = balanced(t.vocab_size, tp, rank, VOCAB_ALIGN)
            out += files["vocab"] * (v1 - v0) / t.vocab_size
            if experts:
                e0, e1 = balanced(t.num_experts, tp, rank)
                out += experts * (e1 - e0) / t.num_experts
            return out + self.gguf_dense_split_bytes(cfg, path, tp, rank, mtp)

        even = sum(files.values()) + experts
        return int(max(extra(rank) for rank in range(tp)) - even / tp)

    def nvfp4_gemm_growth(self, cfg, path, tp: int = 1) -> int:
        """What the fullest of tp GPUs keeps beyond the files' share of the NVFP4 projections of the layers of a
        safetensors folder (compressed-tensors weight_packed or ModelOpt weight_scale_2): nvfp4.pack_for_gemm pads
        the rows of each fused weight to NVFP4_GEMM_TILE and keeps an FP32 factor per padded row (the files keep one
        global scale per tensor). The attention, Gated DeltaNet and dense MLP projections, fused and split as
        model.qwen3_5 splits them; 0 without NVFP4 projections and without a folder. Qwen3.8 27B QUASAR NVFP4: 15.6 MB
        on one GPU (the factors), 11.3, 11.1 and 7.0 MB on 2, 3 and 4 GPUs."""
        from ..config import is_gguf_folder
        from ..split import MLP_ALIGN, balanced, head_split

        if path is None or is_gguf_folder(path):
            return 0
        packed = dict(self.nvfp4_projections(path))
        if not packed:
            return 0
        t = cfg.text
        h, d, pad = t.hidden_size, t.head_dim, lambda n: -(-n // NVFP4_GEMM_TILE) * NVFP4_GEMM_TILE

        def kept(rank: int) -> int:
            out = 0
            for i, kind in enumerate(t.layer_types):
                have = packed.get(i, set())
                weights = []
                if kind == "full_attention":
                    s = head_split(t.num_heads, t.num_kv_heads, rank, tp)
                    s = s.narrow() if t.exp is None else s
                    (h0, h1), (k0, k1), (o0, o1) = s.heads, s.kv, s.own
                    weights += [({"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"},
                                 2 * d * (h1 - h0) + 2 * d * (k1 - k0), h), ({"self_attn.o_proj"}, h, d * (o1 - o0))]
                else:
                    s = head_split(t.gdn_v_heads, t.gdn_k_heads, rank, tp)
                    (a0, a1), (b0, b1), (o0, o1) = s.kv, s.heads, s.own
                    weights += [({f"linear_attn.in_proj_{x}" for x in ("qkv", "z", "a", "b")},
                                 2 * (a1 - a0) * t.gdn_k_dim + 2 * (b1 - b0) * (t.gdn_v_dim + 1), h),
                                ({"linear_attn.out_proj"}, h, (o1 - o0) * t.gdn_v_dim)]
                if not t.is_moe:
                    i0, i1 = balanced(t.intermediate_size, tp, rank, MLP_ALIGN)
                    weights += [({"mlp.gate_proj", "mlp.up_proj"}, 2 * (i1 - i0), h), ({"mlp.down_proj"}, h, i1 - i0)]
                for modules, n, k in weights:
                    if n and k and modules <= have:
                        out += (pad(n) - n) * (k // 2 + k // 16) + 4 * pad(n)
            return out

        return max(kept(rank) for rank in range(tp))

    @per_folder_state
    def nvfp4_projections(self, path) -> tuple[tuple[int, frozenset[str]], ...]:
        """(layer, the projections of the layer with NVFP4 tensors: weight_packed or weight_scale_2) of each layer of
        the safetensors files of the model folder path, without the MTP layer (nvfp4_gemm_growth). Read once per state
        of the folder's files (folder_cache.per_folder_state)."""
        from ..memory import _header_meta

        names = re.compile(r"layers\.(\d+)\.(self_attn\.[qkvo]_proj|linear_attn\.(in_proj_(qkv|z|a|b)|out_proj)|"
                           r"mlp\.(gate|up|down)_proj)\.(weight_packed|weight_scale_2)$")
        packed: dict[int, set[str]] = {}
        for name in _header_meta(path, lambda n: names.search(n) is not None and not n.startswith("mtp.")):
            m = names.search(name)
            packed.setdefault(int(m.group(1)), set()).add(m.group(2))
        return tuple((layer, frozenset(parts)) for layer, parts in sorted(packed.items()))

    @per_folder_state
    def gguf_dense_split_bytes(self, cfg, path, tp: int, rank: int, mtp: bool = False) -> int:
        """What rank of tp GPUs keeps beyond its share of the files' bytes (the share of uneven_bytes) of the GGUF
        projections that split by input columns where their blocks do not split (gguf.GGUFCheckpoint.gguf_part: the
        Gated DeltaNet output projection takes whole groups of the value heads of a key head, the attention output
        and the down projections whole blocks): model.layers.Linear keeps those columns in FP16; and the FP16 rows b
        and a of the Gated DeltaNet input projection of a file that stores them as F32, F16 or BF16 (Flash-Next GGUF
        builds: ssm_beta, ssm_alpha), padded to 32 rows (kernels.DenseWeight). ISTA-DASLab's Flash-Next Coder IQ1_M
        on 3 GPUs: each GPU owns 16 of the 48 value heads (groups of 3), so the 36 output projections are FP16, 230
        MB beyond the share of their K-quant blocks, and its 36 rows b and a are padded from 36 to 64 (5.2 MB); 2.1.0
        engine starts on 2, 3 and 4 GPUs were 4.0, 235 and 1.7 MB above the estimate without these terms. 0 on one
        GPU and for other folders. Read once per state of the folder's files (folder_cache.per_folder_state)."""
        from ..config import is_gguf_folder
        from ..gguf import BLOCKS, FLOAT_TYPES, header, model_files
        from ..split import MLP_ALIGN, balanced, head_split

        if tp == 1 or path is None or not is_gguf_folder(path):
            return 0
        t = cfg.text
        a = head_split(t.num_heads, t.num_kv_heads, rank, tp)
        a = a.narrow() if t.exp is None else a
        cols = {"attn_output": (a.own[0] * t.head_dim, a.own[1] * t.head_dim)}
        if t.gdn_v_heads:
            g = head_split(t.gdn_v_heads, t.gdn_k_heads, rank, tp)
            cols["ssm_out"] = (g.own[0] * t.gdn_v_dim, g.own[1] * t.gdn_v_dim)
        for kind, size in (("ffn_down_shexp", t.shared_expert_intermediate_size), ("ffn_down", t.intermediate_size)):
            if size:
                cols[kind] = balanced(size, tp, rank, MLP_ALIGN)
        names = re.compile(r"^blk\.(\d+)\.(attn_output|ssm_out|ffn_down_shexp|ffn_down)\.weight$")
        layers = t.num_layers + (1 if mtp else 0)
        out = 0
        for f in model_files(path)[0]:
            for name, dims, kind, nbytes in header(f).tensors:
                m = names.match(name)
                if not m or int(m.group(1)) >= layers or kind in FLOAT_TYPES or kind not in BLOCKS or len(dims) != 2:
                    continue
                (c0, c1), values, k = cols[m.group(2)], BLOCKS[kind][0], dims[0]
                if m.group(2) == "ssm_out":
                    group, keys = t.gdn_v_heads // t.gdn_k_heads * t.gdn_v_dim, t.gdn_k_heads
                    g0, g1 = c0 // group, c1 // group
                    whole = not (c0 % group or c1 % group) and not any(
                        (r * keys + g0) * t.gdn_v_dim % values or (r * keys + g1) * t.gdn_v_dim % values
                        for r in range(t.gdn_v_heads // t.gdn_k_heads))
                else:
                    whole = not (c0 % values or c1 % values)
                if c1 > c0 and not whole:
                    out += 2 * dims[1] * (c1 - c0) - nbytes * (c1 - c0) // k
        if t.gdn_v_heads:
            gates = {kind for f in model_files(path)[0] for name, _, kind, _ in header(f).tensors
                     if re.match(r"^blk\.\d+\.ssm_(alpha|beta)\.weight$", name)}
            if gates and gates <= set(FLOAT_TYPES):
                g = head_split(t.gdn_v_heads, t.gdn_k_heads, rank, tp)
                rows = 2 * (g.heads[1] - g.heads[0])
                gdn = sum(1 for kind in t.layer_types if kind != "full_attention")
                out += gdn * (-(-rows // 32) * 32 - rows) * t.hidden_size * 2
        return out

    @per_folder_state
    def split_part_bytes(self, path, moe: bool, mtp: bool = False) -> tuple[tuple[tuple[str, int], ...], int]:
        """((part, bytes) of each part of SPLIT_PARTS, bytes of the routed experts) in the files of the model folder
        path, as uneven_bytes counts them (memory.counted_bytes, memory.routed_expert_bytes): without mtp, not the
        MTP layer's tensors; with mtp and moe, the MTP layer's experts are in the routed experts; not the tensors of a
        GGUF vision projector file. Read once per state of the folder's files (memory.per_folder_state): the parts do
        not change with the GPU count."""
        from ..memory import counted_bytes, counted_parts, routed_expert_bytes

        skip = () if mtp else tuple(self.mtp_prefixes)
        nextn = set() if mtp else {name for name, _, _ in self._nextn_inside(path)}
        parts = counted_parts(path, {part: (lambda n, rx=rx: rx.search(n) is not None and n not in nextn
                                            and not (skip and n.startswith(skip)))
                                     for part, rx in SPLIT_PARTS.items()},
                              near=lambda n: SPLIT_ANY.search(n) is not None, vision=False)
        files = tuple((part, parts[part]) for part in SPLIT_PARTS)
        experts = routed_expert_bytes(path) if moe else 0
        if mtp and moe:
            experts += counted_bytes(path, lambda n: n.startswith(tuple(self.mtp_prefixes)) and ".experts." in n)
        return files, experts

    def vision_growth(self, cfg, path, tp: int = 1) -> int:
        """What the fullest of tp GPUs keeps of the vision tower (model.vision.VisionTower: FP16 weights, the
        attention by heads and the MLP and the merger by columns; the norms, the position table, the patch
        projection's bias and the biases after the reductions in FP32, whole on every GPU; the patch projection
        whole) beyond an equal share of the tower's bytes in the files (memory.vision_bytes, which counts quantized
        weights at 2 bytes a value; without a folder, the shapes at 2 bytes a value). 0 without a vision tower."""
        from ..split import balanced

        v = cfg.vision
        if v is None:
            return 0
        d, hd, wide = v.hidden_size, v.hidden_size // v.num_heads, v.hidden_size * v.spatial_merge_size ** 2
        patch = v.in_channels * v.temporal_patch_size * v.patch_size ** 2
        whole = (v.depth * 6 * d + d + v.num_position_embeddings * d + 2 * d + v.out_hidden_size) * 4 + d * patch * 2

        def kept(rank: int) -> int:
            h0, h1 = balanced(v.num_heads, tp, rank)
            i0, i1 = balanced(v.intermediate_size, tp, rank, 8 if v.intermediate_size % 8 == 0 else 1)
            j0, j1 = balanced(wide, tp, rank)
            heads, inter, cols = (h1 - h0) * hd, i1 - i0, j1 - j0
            block = 3 * heads * d + 3 * heads + d * heads + inter * d + inter + d * inter
            return 2 * (v.depth * block + cols * wide + cols + v.out_hidden_size * cols) + whole

        if path is not None:
            from ..memory import vision_bytes

            files = vision_bytes(path, self.vision_prefixes)
        else:
            files = 2 * (v.depth * (4 * d * d + 3 * d + 2 * d * v.intermediate_size + v.intermediate_size + 5 * d)
                         + d * patch + d + v.num_position_embeddings * d + 2 * d + wide * wide + wide
                         + v.out_hidden_size * wide + v.out_hidden_size)
        return max(kept(rank) for rank in range(tp)) - files // tp

    def layer_peak_bytes(self, cfg, rows: int, tp: int = 1, captures: bool = False, gguf: bool = False,
                         scaled: bool = False, *, tower: bool = False, least: bool = False) -> int:
        """A model with Gated DeltaNet layers and no hyper-connections (Qwen3.8 27B and the smaller Qwen3.8 models):
        hybrid_layer_peak_bytes on every GPU count (tower, least: as Family.layer_peak_bytes).
        A Qwen4-Exp model on one GPU: a Gated DeltaNet layer of the prompt step holds the old and the new residual
        streams (FP32, hc_count of them), the embeddings (FP32) and the layer's input (FP16), the in_proj and the
        convolution outputs (FP16), and the chunked gated delta rule's buffers (ops.gdn_prefill, FP16, per value
        head: w, u, gq and klt over the key dimension and vt and the output over the value dimension for each row,
        p for each row and chunk position, and hs for each chunk of GDN_CHUNK rows). Qwen4-35B-A3B NVFP4 with
        RadixArk's DFlash2 drafter measured a prompt step of 1.443 GiB at 8192 rows in its first Gated DeltaNet
        layer (this model: 1.439 GiB); the shared terms of memory.activation_estimate give 1.21 GiB. On more GPUs
        the prompt step splits the streams by rows (Qwen4ExpTextModel._forward_sp) and peaks in the n-gram embedding
        layer (ple_layer_peak_bytes). On one GPU this count also has the gates g and beta (FP32), the step's small
        buffers (STEP_ROW_BYTES a row) and the block tables of AUTO_STREAMS streams at the model's context: the
        allocations at the peak of Qwen4-35B-A3B NVFP4 with its DFlash2 drafter (the first Gated DeltaNet layer,
        1,549,244,928 bytes at 8192 rows, and 2,097,152 bytes of tables) were 6.8 MB above the count without them."""
        t = cfg.text
        if not t.gdn_v_heads:
            return 0
        if t.exp is None:
            return hybrid_layer_peak_bytes(cfg, rows, tp, captures, tower, least)
        if tp > 1:
            return ple_layer_peak_bytes(cfg, rows, tp) if t.exp.ple_layers else 0
        from ..memory import AUTO_STREAMS, table_bytes

        hidden, heads = t.hidden_size, t.gdn_v_heads
        streams = rows * hidden * (8 * t.exp.hc_count + 4 + 2)
        projections = rows * (t.conv_dim + t.gdn_value_size + 2 * heads) * 2 + rows * t.conv_dim * 2
        small = rows * heads * 8 + rows * STEP_ROW_BYTES + table_bytes(AUTO_STREAMS, t.max_context, 16)
        return streams + projections + gdn_rule_bytes(cfg, rows, heads) + small

    def mtp_pass_bytes(self, cfg, rows: int, tp: int = 1, gguf: bool = False, scaled: bool = False) -> int:
        """Family.mtp_pass_bytes: a Qwen4-Exp model, exp_mtp_pass_bytes; 0 otherwise."""
        if cfg.text.exp is None:
            return 0
        return exp_mtp_pass_bytes(cfg, rows, tp)

    def lora_output_norm(self, module: str) -> bool:
        """The input, post-attention and final norms of the Qwen decoder (Qwen35TextModel.lora_output_norms)."""
        return module == "norm" or module.rsplit(".", 1)[-1] in ("input_layernorm", "post_attention_layernorm")

    def lora_names(self, raw: dict):
        """The LoRA names of the Qwen models: the Hugging Face module names (prefix model.language_model. or model.),
        the GGUF names of gguf.GGUFCheckpoint, the experts in all three layouts, the MTP layer (mtp.layers.0), and the
        GGUF orders of the Gated DeltaNet value heads (LORA_GDN_ORDERS)."""
        import numpy as np

        from .. import gguf
        from ..lora import NameMap, head_order, table_places, with_vision

        t = raw.get("text_config") or raw
        layers, experts = int(t["num_hidden_layers"]), int(t.get("num_experts") or 0)
        kh, vh = int(t.get("linear_num_key_heads") or 0), int(t.get("linear_num_value_heads") or 0)
        kd, vd = int(t.get("linear_key_head_dim") or 0), int(t.get("linear_value_head_dim") or 0)
        hc_rank = int(t.get("hc_lowrank") or 0)
        targets = {m: (m, "linear") for m in LORA_LINEAR} | {m: (m, "router") for m in LORA_ROUTERS}
        gguf_linear = {k[:-7]: targets[v[:-7]] for k, v in gguf._LAYER.items()
                       if k.endswith(".weight") and v[:-7] in targets}
        orders = LORA_GDN_ORDERS if kh and vh and kh != vh else {}
        qkv = 2 * kh * kd

        def splits(rest, pair):
            out = pair.b_shape[-2]
            if rest == "attn_qkv_gate":
                return [("linear_attn.in_proj_qkv", "linear", 0, qkv + vh * vd),
                        ("linear_attn.in_proj_z", "linear", qkv + vh * vd, out)]
            if rest == "ssm_beta_alpha":
                return [("linear_attn.in_proj_b", "linear", 0, vh), ("linear_attn.in_proj_a", "linear", vh, out)]
            if rest in ("hc_attn_down_inject", "hc_ffn_down_inject") and hc_rank:
                branch = "attn" if rest.startswith("hc_attn") else "mlp"
                return [(f"{branch}_hyper_connection.input_mix_weight_down", "linear", 0, hc_rank),
                        (f"{branch}_hyper_connection.block_inject_weight", "linear", hc_rank, out)]
            return None

        def order(place):
            name = place.order
            if name == "gdn_out":
                return None, head_order(kh, vd, vh // kh)
            if name == "gdn_qkv":
                return np.concatenate([np.arange(qkv), qkv + head_order(kh, vd, vh // kh)]), None
            return head_order(kh, vd if name == "gdn_z" else 1, vh // kh), None

        per_expert = {f"mlp.experts.{{e}}.{p}_proj": ("mlp.experts", p) for p in ("gate", "up", "down")}
        peft = with_vision(table_places(targets, per_expert,
                                        {"embed_tokens": ("embed_tokens", "embedding"), "lm_head": ("lm_head", "head")},
                                        {"mlp.experts": "mlp.experts", "mlp.experts.base_layer": "mlp.experts"},
                                        mtp=("mtp.", "mtp.", None)))
        joins = {"indexer.q_proj": ("self_attn.indexer.index_qk_proj", "linear", 0, 2),
                 "indexer.k_proj": ("self_attn.indexer.index_qk_proj", "linear", 1, 2)}
        gguf_places = table_places(gguf_linear, {f"ffn_{p}_exps": ("mlp.experts", p) for p in ("gate", "up", "down")},
                                   {"token_embd": ("embed_tokens", "embedding"), "output": ("lm_head", "head")},
                                   splits=splits, joins=joins, orders=orders, mtp=(None, "mtp.", layers),
                                   suffix=".weight")
        return NameMap(peft, gguf_places, experts=experts, hidden=int(t["hidden_size"]),
                       inter=int(t.get("moe_intermediate_size") or 0), order=order)



def gdn_rule_bytes(cfg, rows: int, heads: int) -> int:
    """The buffers of the chunked gated delta rule of a prompt step of rows tokens over heads value heads
    (ops.gdn_prefill, FP16, per value head): w, u, gq and klt over the key dimension and vt and the output over the
    value dimension for each row, p for each row and chunk position, and hs for each chunk of GDN_CHUNK rows."""
    t = cfg.text
    dk, dv = t.gdn_k_dim, t.gdn_v_dim
    chunks = -(-rows // GDN_CHUNK)
    return heads * (chunks * GDN_CHUNK * (4 * dk + 2 * dv + GDN_CHUNK) + chunks * dk * dv) * 2


HC_TILE = 1024
"""Weight columns per tile of the sliced first product of a hyper-connection (csrc/hyper.cu kHcTileNarrow)."""
HC_MMA_SLICE = 512
"""Weight columns per slice of the first product of a Q8_0 hyper-connection on tensor cores (csrc/hyper.cu
kHcMmaSlice)."""
HC_MMA_ROWS = 128
"""Most rows of one launch of that product (ops.kernels.HC_MMA_ROWS)."""


def hc_work_bytes(cfg) -> int:
    """GPU bytes on each GPU of the workspace and the counters of the hyper-connections of a Qwen4-Exp model
    (ops.kernels.hc_split_work: one for all hyper-connections of a GPU, for the first product of the mix and injection
    rows over hc x hidden values): the most of csrc/hyper.cu seventy_hc_split_workspace and
    seventy_hc_q8_mma_workspace, and at least 64 counters. Qwen4-35B-A3B: 2.36 MB; Flash-Next: 3.6 MB."""
    e = cfg.text.exp
    rows, k = e.hc_lowrank + e.hc_count, cfg.text.hidden_size * e.hc_count
    groups = -(-rows // 8)
    split = groups * (k // HC_TILE) * 72 * 4 + groups * 4
    mma = -(-rows // 32) * (k // HC_MMA_SLICE) * (HC_MMA_ROWS // 8) * 256 * 4
    return (max(split, mma) // 4 + 4) * 4 + max(groups, 64) * 4


EXP_SMALL_BYTES = 5 << 19
"""GPU bytes on each GPU beyond the other terms of QwenFamily.weight_growth of a Qwen4-Exp model: the small tensors
that its layers keep in FP32 (the attention layers' query and key norms, the Gated DeltaNet norms, A_log and dt_bias;
the files count 2 bytes a value) and the allocator's 512-byte blocks of every tensor. 2.1.0 engine starts measured
0.20, 0.32 and 0.38 MB on 1, 2 and 4 GPUs (unsloth's Qwen4-35B-A3B UD-Q4_K_XL) and 0.63, 2.10, 1.46 and 1.24 MB on
1 to 4 GPUs (ISTA-DASLab's Flash-Next Coder IQ1_M); 2.5 MiB is the most of them rounded up to a half MiB."""


EXP_GRAPHS_BASE = 67 << 20
"""The part of the CUDA graphs of a Qwen4-Exp model without a drafter that captures features that does not split over
the GPUs: the most that starts measured less the split part, Flash-Next FP4-Local with its MTP layer on one GPU at
--expert-offload 0.8 (130.6 MiB, with the step's captured tensors released after the step; before, the engine measured
the graphs less those tensors) and the Coder build on 2 GPUs (96.6 MiB). Half of the eighth GiB gave 2.6 and 0.6 MiB
less."""
MTP_PAIR_SHARE = {2: 0.697, 3: 0.597, 4: 0.499}
"""The share of the prompt step's (token, expert) pairs that the fullest of tp GPUs takes in the MTP layer's pass of a
Qwen4-Exp model (exp_mtp_pass_bytes) on 2 to 4 GPUs: the most that a measured start took, nvidia's Flash-Next FP4-Local
with its MTP layer (2.1.0 code, 2026-12-25): 57,045 of 81,920 pairs on 2 GPUs (40 % of the experts in host memory),
48,864 on 3 (with none and with 25 % in host memory) and 40,838 on 4, as its measured prompt steps (1,916,252,672 /
1,801,063,936 / 1,688,056,320 bytes) give with this count. The other measured starts took less (the profile's token
puts fewer of its experts on one GPU): ISTA's Flash-Next GSQ-RCO 44,851 on 3 GPUs and 37,383 on 4, AtomicChat's 37,889
on 4, ISTA's Coder 37,342 on 2 (its allocations); on 2 to 4 GPUs the steps of Qwen4-35B-A3B peak in the n-gram
embedding layer. One GPU takes all pairs (81,920 on one GPU, the allocations of Flash-Next FP4-Local); more than 4 GPUs:
the 4-GPU share (no start measured)."""


def exp_mtp_pass_bytes(cfg, rows: int, tp: int) -> int:
    """The MTP layer's prefill pass of a Qwen4-Exp model on one of tp GPUs (mtp_exp.MtpExpDrafter.run after the
    prompt step: all rows on every GPU, the target's streams kept as the drafter's features), as the allocations at its
    peaks showed: the larger of its MLP hyper-connection, with the FP32 features, its input streams and the streams
    after the attention, their two FP16 normed copies, and five FP16 rows of the hidden size (the normed embedding,
    its projection, the attention's input and output and the MLP input), and the small buffers of the
    hyper-connection (pad8(hc_lowrank + hc_count) FP32 values, hc_lowrank FP16 values and hc_count FP32 values a
    row), and of its mixture of experts, with the features, the input streams, one normed copy, four of the five
    rows, the shared expert's output and the mixture's output (FP16) and the router logits (FP32), and for each (token,
    expert) pair of the GPU's experts the FP32 down output over the gate and up values in one buffer and their SwiGLU
    product (FP16; memory.moe_gguf_pair_bytes, also for NVFP4 experts: moe.MoE._large, moe.prompt_rows). The profile
    repeats one token, so all of a row's pairs go to the experts of that token, and the GPUs that hold them take the
    pairs: the fullest GPU's share is MTP_PAIR_SHARE. Plus the step's small buffers (STEP_ROW_BYTES a row) and the
    block tables of AUTO_STREAMS streams at the model's context. Flash-Next Coder IQ1_M on 4 GPUs: the MLP
    hyper-connection 1,570,676,772 bytes (this count of its tensors 1,570,546,176); Flash-Next FP4-Local on one GPU at
    --expert-offload 0.8: the mixture of experts, a prompt step of 2,265,284,608 bytes with the block tables (this
    count 2,266,497,024)."""
    from ..memory import AUTO_STREAMS, table_bytes

    t, e = cfg.text, cfg.text.exp
    width, hidden = t.hidden_size * e.hc_count, t.hidden_size
    hc = -(-(e.hc_lowrank + e.hc_count) // 8) * 8 * 4 + e.hc_lowrank * 2 + e.hc_count * 4
    mix = rows * (width * 4 * 3 + width * 2 * 2 + hidden * 2 * 5 + hc)
    share = 1.0 if tp == 1 else MTP_PAIR_SHARE.get(tp, MTP_PAIR_SHARE[max(MTP_PAIR_SHARE)])
    pairs = -(-rows * t.experts_per_token * int(share * 1000) // 1000)
    pair = max(4 * t.moe_intermediate_size, 4 * hidden) + 2 * t.moe_intermediate_size
    moe = rows * (width * 4 * 2 + width * 2 + hidden * 2 * 6 + t.num_experts * 4) + pairs * pair
    return max(mix, moe) + rows * STEP_ROW_BYTES + table_bytes(AUTO_STREAMS, t.max_context, 16)


HYBRID_ROW_BYTES = 47
"""Bytes per row of the small buffers of a prompt step of the Qwen models without hyper-connections
(hybrid_layer_peak_bytes): the most that the peaks of Qwen3.8 27B QUASAR NVFP4 held beside the layer's tensors and
the block tables, 382,464 bytes at 8192 rows (with the MTP layer on 4 GPUs; 316,928 to 378,880 bytes on 1 to 4 GPUs
with and without a DFlash2 drafter)."""
DECODE_GRAPH_REST = 6 << 20
"""Bytes of the CUDA graphs of plain decode steps beside their logits and block tables (QwenFamily.graph_bytes,
memory.decode_graph_bytes): the step's buffers of the largest bucket and the allocator's 2 MiB pages. Qwen3.8 27B
QUASAR NVFP4 with 8 streams: 4,689,920 and 4,726,784 bytes on 1 and 4 GPUs, rounded up to whole 2 MiB pages."""
DRAFTER_CAPTURES = 5
"""Layers whose output a prompt step keeps for a DFlash2 drafter (target_layer_ids of the drafters of this family;
memory.activation_estimate counts as many)."""


def hybrid_layer_peak_bytes(cfg, rows: int, tp: int, captures: bool, tower: bool = False, least: bool = False) -> int:
    """The prompt step of rows tokens of a Qwen model with Gated DeltaNet layers and no hyper-connections (t.exp None)
    on the fullest of tp GPUs: the larger of two layers. A Gated DeltaNet layer holds 3 FP16 rows of the hidden size
    (the embedding output, which the forward pass keeps, the layer's input and its residual), the in_proj and the
    convolution outputs of the GPU's key and value heads (FP16; split.max_head_split), the chunked delta rule's
    buffers (gdn_rule_bytes) and the gates g and beta (FP32). The MLP of a dense model holds 5 FP16 rows of the
    hidden size (also the input and the residual that the caller keeps), the gate and up output of the GPU's columns
    (FP16; split.balanced in MLP_ALIGN units) and an FP16 copy of their weights (the prompt-step product dequantizes
    NVFP4, FP8, GGUF and --dense-q8 weights; BF16 weights without --dense-q8 have no copy, so the count is high by
    the copy there). Plus, for a drafter that captures features, the outputs of DRAFTER_CAPTURES layers (FP16; the
    peak layers come after the last of them), the step's small buffers (HYBRID_ROW_BYTES a row), the block tables of
    AUTO_STREAMS streams at the model's context (memory.table_bytes, which the engine adds to its profile's step) and,
    without the vision tower (tower False), cuBLAS's workspace (CUBLAS_WORKSPACE: the first GEMM of the prompt step
    makes it; with the tower, the tower's profile makes it before the step). least: without the small buffers and
    the workspace. Qwen3.8 27B QUASAR NVFP4 at 8192 rows with the vision tower (the allocations at the peaks, rank 0):
    with incoai's DFlash2 drafter 1,968,029,420 / 1,319,710,476 / 1,157,636,876 bytes in the last Gated DeltaNet layer
    on 1 / 2 / 3 GPUs and an MLP on 4 GPUs; the steps that the engine measured (activations_prompt, with the tables)
    held this count's tensors and 316,928 to 382,464 bytes of small buffers on 1 to 4 GPUs, with and without a
    drafter. The 2B Q8_0 GGUF build with its MTP layer and without the vision tower measured 8,519,680 bytes more than
    the 2B BF16 build: the cuBLAS workspace."""
    from ..memory import AUTO_STREAMS, table_bytes
    from ..split import MLP_ALIGN, balanced, max_head_split
    from . import CUBLAS_WORKSPACE

    t = cfg.text
    hidden = t.hidden_size
    hk, hv = max_head_split(t.gdn_v_heads, t.gdn_k_heads, tp)
    conv = 2 * hk * t.gdn_k_dim + hv * t.gdn_v_dim
    gdn = (rows * hidden * 3 * 2 + rows * (conv + hv * t.gdn_v_dim + 2 * hv) * 2 + rows * conv * 2
           + gdn_rule_bytes(cfg, rows, hv) + rows * hv * 8)
    mlp = 0
    if not t.is_moe:
        cols = max(b - a for a, b in (balanced(t.intermediate_size, tp, r, MLP_ALIGN) for r in range(tp)))
        mlp = rows * hidden * 5 * 2 + rows * 2 * cols * 2 + 2 * cols * hidden * 2
    held = rows * hidden * DRAFTER_CAPTURES * 2 if captures else 0
    small = 0 if least else rows * HYBRID_ROW_BYTES + (0 if tower else CUBLAS_WORKSPACE)
    return max(gdn, mlp) + held + small + table_bytes(AUTO_STREAMS, t.max_context, 16)


def ple_layer_peak_bytes(cfg, rows: int, tp: int) -> int:
    """The prompt step of a Qwen4-Exp n-gram embedding layer on the fullest of tp GPUs with the streams split by rows
    (S = rows / tp per GPU, qwen4_exp.PLELayer._gpu_call with a shard, the fused FP16 gate kernels), as the
    allocations at its peak showed (rank 0, 8192 rows). For all rows: the FP32 token embeddings that the forward pass
    keeps, the FP16 n-gram embedding and the GPU's heads of it (split.balanced of the (ngram_size - 1) x
    heads_per_ngram heads), the FP16 key projection over the hc_count streams and the FP16 value projection, and the
    FP32 gated, normed and convolution outputs over the streams. For its S rows: the FP32 streams and the layer's
    output rows. When the layer is not the first: what the previous layer leaves bound in the loop, its gathered block
    input and its mixer output for all rows (FP16) and its MLP input for the S rows (FP16). The step's small buffers
    (STEP_ROW_BYTES a row: the rotary cos and sin, the n-gram ids, the step's tables and the gate scales, 3.7 MB at
    8192 rows) and the block tables of AUTO_STREAMS streams at the model's context (memory.table_bytes). Flash-Next
    Coder IQ1_M at 8192 rows: 1,807,264,256 / 1,683,151,872 / 1,618,422,272 bytes on 2 / 3 / 4 GPUs, this count
    1.6 MB more on each (the small buffers); before, the count of the FP32 gate path gave 0.42 / 0.31 / 0.25 GB
    more."""
    from ..memory import AUTO_STREAMS, table_bytes
    from ..split import balanced

    t, e = cfg.text, cfg.text.exp
    width, hidden, embed = t.hidden_size * e.hc_count, t.hidden_size, e.ple_embed_dim
    heads = (e.ngram_size - 1) * e.heads_per_ngram
    part = max(b - a for a, b in (balanced(heads, tp, r) for r in range(tp))) * (embed // heads)
    share = -(-rows // tp)
    full = rows * (hidden * 4 + embed * 2 + part * 2 + width * 2 + hidden * 2 + width * 4 * 3)
    left = rows * hidden * 2 * 2 + share * hidden * 2 if min(e.ple_layers) > 0 else 0
    small = rows * STEP_ROW_BYTES + table_bytes(AUTO_STREAMS, t.max_context, 16)
    return full + share * width * 4 * 2 + left + small


FAMILY = QwenFamily()
