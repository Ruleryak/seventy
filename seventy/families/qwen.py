"""The qwen family: Qwen3.5 dense models and Qwen3.8-27B (qwen3_5), Qwen3.6-35B-A3B (qwen3_5_moe), Qwen3.8
Flash-Next and Qwen4-35B-A3B (the Qwen4-Exp architecture). Gated DeltaNet layers with a recurrent state and a
convolution state per sequence, gated attention layers with a paged KV cache, and for Qwen4-Exp the QSA indexer keys,
the rotary positions of each token and the n-gram embedding (PLE) states."""

from __future__ import annotations

import os
from pathlib import Path

from . import ACTIVATION, CacheLayout, ChatSetup, Family, KVSpec, LayerCache, StateSpec

IDX_RING = 32
"""The raw indexer keys of the last IDX_RING tokens that each attention layer of a Qwen4-Exp model keeps per state
slot (csrc/qsa.cu, qsa_pool)."""


GDN_CHUNK = 64
"""Rows per chunk of the chunked gated delta rule in a prompt step (ops.gdn_prefill.CHUNK)."""


class QwenFamily(Family):
    """The qwen family (module docstring)."""

    name = "qwen"
    title = "Qwen"
    gguf_architectures = {"qwen35": "Qwen3_5ForConditionalGeneration",
                          "qwen35moe": "Qwen3_5MoeForConditionalGeneration",
                          "qwen4exp": "Qwen4ExpForConditionalGeneration"}
    expert_pool = 16
    """16 expert cache slots per layer and GPU (8 by default) for the mixture-of-experts models (top 8 of 256 experts
    for Qwen4-35B-A3B and Qwen3.6-35B-A3B, top 10 of 512 for Flash-Next). Qwen4-35B-A3B on one GPU with
    --expert-offload 0.5, decode at 1 / 4 / 8 streams, 8 -> 16 slots: RadixArk's NVFP4 37.5 / 43.8 / 52.3 -> 44.3 /
    53.1 / 59.8 tok/s, unsloth's UD-Q4_K_XL 38.6 / 37.3 / 44.0 -> 43.2 / 40.9 / 46.1 (the same tokens and log
    probabilities). The slots come out of the experts that stay on the GPU: the same GPU memory."""
    gguf_fp16_names = ("hc_",)
    """Qwen4-Exp's hyper-connection weights (hc_*, output_hc_*): model.qwen4_exp.HyperConnection keeps them in FP16
    (unsloth's Qwen4-35B-A3B UD-Q4_K_XL stores 356 M of their values in Q8_0 and Q5_K: 0.32 GB more on the GPU)."""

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
        of the folder; the reply parser of seventy.api.parsing."""
        from tokenizers import Tokenizer

        from .. import multimodal
        from ..api import qwen4_chat
        from ..api.chat import ChatTemplate
        from ..api.parsing import OutputParser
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
            if encoder is not None:
                options = {k: kwargs[k] for k in ("enable_thinking", "reasoning_effort", "preserve_thinking")
                           if k in kwargs}
                thinking = qwen4_chat.effort(options.get("enable_thinking"), options.get("reasoning_effort")) != "off"
                return encoder.ids(encoder.encode(messages, tools, add_generation_prompt=True, **options)), thinking
            text = template.render(multimodal.template_messages(messages) if has_media else messages, tools=tools,
                                   add_generation_prompt=True, **kwargs)
            return prompt_tokens.encode(text), kwargs.get("enable_thinking", True) is not False

        return ChatSetup(tokenizer=tokenizer, prompt=prompt,
                         parser=lambda reasoning, tools: OutputParser(reasoning=reasoning, tools=tools),
                         closing=closing_tokens(encoder, tokenizer))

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

    def gguf_mtp_bytes(self, path) -> int:
        """Family.gguf_mtp_bytes, or 0 when the model files hold the MTP layer (checkpoint_bytes counts it there)."""
        return 0 if self._nextn_inside(path) else super().gguf_mtp_bytes(path)

    def gguf_mtp_layer_bytes(self, path) -> int:
        """The MTP layer inside the model files (_nextn_inside) as memory.gguf_gpu_bytes keeps it. Unsloth's
        Qwen4-35B-A3B UD-Q4_K_XL: 0.61 GB; the engine's MTP drafter took 0.62 GB (its separate Q8_0 MTP file counts
        0.91 GB and stays unread)."""
        from ..memory import gguf_gpu_bytes

        inside = self._nextn_inside(path)
        return gguf_gpu_bytes(inside, False, self.gguf_fp16_names)[0] if inside else 0

    def activation_bytes(self, cfg, rows: int, tp: int = 1, gguf: bool = False) -> int:
        """The buffers of the tiled GGUF expert kernel of a mixture-of-experts model with GGUF experts
        (memory.moe_gguf_pair_bytes); 0 otherwise. Qwen4-35B-A3B UD-Q4_K_XL with its MTP file on one GPU measured a
        prompt step of 1.73 GiB at 8192 rows, in the MTP layer's experts."""
        from ..memory import moe_gguf_pair_bytes

        return moe_gguf_pair_bytes(cfg, rows, tp) if gguf else 0

    def layer_peak_bytes(self, cfg, rows: int, tp: int = 1) -> int:
        """A Qwen4-Exp model on one GPU: a Gated DeltaNet layer of the prompt step holds the old and the new residual
        streams (FP32, hc_count of them), the embeddings (FP32) and the layer's input (FP16), the in_proj and the
        convolution outputs (FP16), and the chunked gated delta rule's buffers (ops.gdn_prefill, FP16, per value
        head: w, u, gq and klt over the key dimension and vt and the output over the value dimension for each row,
        p for each row and chunk position, and hs for each chunk of GDN_CHUNK rows). Qwen4-35B-A3B NVFP4 with
        RadixArk's DFlash2 drafter measured a prompt step of 1.443 GiB at 8192 rows in its first Gated DeltaNet
        layer (this model: 1.439 GiB); the shared terms of memory.activation_estimate give 1.21 GiB. On more GPUs
        the prompt step splits the streams by rows (Qwen4ExpTextModel._forward_sp): 0, the shared terms."""
        t = cfg.text
        if t.exp is None or tp > 1 or not t.gdn_v_heads:
            return 0
        hidden, heads, dk, dv = t.hidden_size, t.gdn_v_heads, t.gdn_k_dim, t.gdn_v_dim
        streams = rows * hidden * (8 * t.exp.hc_count + 4 + 2)
        projections = rows * (t.conv_dim + t.gdn_value_size + 2 * heads) * 2 + rows * t.conv_dim * 2
        chunks = -(-rows // GDN_CHUNK)
        rule = heads * (chunks * GDN_CHUNK * (4 * dk + 2 * dv + GDN_CHUNK) + chunks * dk * dv) * 2
        return streams + projections + rule


FAMILY = QwenFamily()
