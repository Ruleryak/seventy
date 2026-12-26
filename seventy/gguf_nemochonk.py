"""llama.cpp GGUF files of Mistral 5 Nano (GGUF architecture nemochonk) read like the Mistral checkpoint
(consolidated-*.safetensors), which seventy.model.nemochonk loads: the tensors under the checkpoint's names, in its
layout. The converter (llama.cpp, MIT: conversion/nemochonk.py and conversion/base.py of convert_hf_to_gguf)
changes these, and this module undoes them:

- 72 sublayers become 40 blocks (a mixer and the FFN after it); the MoE tensors of an "E" FFN stay under the
  mixer's sublayer, a dense "-" FFN under its own (seventy.families.nemochonk.parse_blocks). Block 40, in the model
  file or a separate MTP file, is the MTP layer (mtp_layers.0, mtp_linear, mtp_norm_e, mtp_norm_h, mtp_norm).
- The Householder keys, values and betas of a GDP block go update-major ([update, head, d] rows instead of
  [head, update, d]); the three convolutions are one tensor of channels q, then k, then v.
- A_log is stored as -exp(A_log); the stream reads as sigmoid(read_logit), the writes as 2 sigmoid(write_logit), the
  retentions as the 3 x 3 matrix diag(1 - max_forget sigmoid(-retention_logit)): this module returns the logits whose
  values the model computes again (the stored values, up to FP32 rounding).
- The routed experts of each block are one tensor per projection. In the MXFP4 files (ggml-org's, the release's
  bits) it is ggml's block_mxfp4 (an E8M0 scale byte, then byte j holds value j in its low nibble and value j + 16 in
  its high one); the checkpoint keeps each expert's codes two per byte (value 2i low, 2i + 1 high) and its scale bytes
  apart. The repacking is lossless. Requantized files (unsloth's UD files, K-quants, i-quants) hold other GGUF types,
  often a different type per block and projection: gguf_experts gives their blocks as stored, for the GGUF expert
  kernels of seventy.model.latent_moe.
- A split model (-00001-of-0000n.gguf) is read from all its files (gguf.open_model).

The GGUF files of DwarfStar (github.com/antirez/ds4: architecture mistral5, antirez/mistral-5-nano-gguf) keep the
checkpoint's layout: one block per "M", "*" or "-" of hybrid_layer_pattern (44), the tensors of an "E" FFN in the
block of its mixer, the checkpoint's row orders and logits as they are, the MTP layer as mtp.* tensors in the model
file (M5_NAMES, M5_TOP, M5_MTP). This module only renames them.

Block-quantized projections (Q8_0 and the other GGUF types) stay in their blocks for the GGUF kernels (gguf_part,
rows in the checkpoint's order). The FP8 scales of the checkpoint (qscale_weight) are not in GGUF files.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import mapped
from .gguf import BLOCKS, GGUFFile, Tensor, model_files, open_model

ARCH = "nemochonk"
MAX_FORGET = 0.1
"""params.json residual.wide_residual.retention.max_forget of the Preview, which llama.cpp keeps fixed."""
HOUSEHOLDER = 3
"""Householder updates per GDP token (params.json gdp.num_householder), fixed in llama.cpp."""
CLAMP = 16.0
"""The squared ReLU's tanh clamp (params.json squared_relu_tanh_clamp_scale), fixed in llama.cpp."""
MTP_DEPTH = 3
"""Drafts of the Preview's MTP layer (params.json mtp.depth), which GGUF files do not hold."""

MIXER = {
    "attn_norm.weight": "attention_norm.weight",
    "attn_q.weight": "attention.wq.weight",
    "attn_k.weight": "attention.wk.weight",
    "attn_v.weight": "attention.wv.weight",
    "attn_output.weight": "attention.wo.weight",
    "attn_gate.weight": "attention.wo_gate.weight",
    "ssm_alpha.weight": "attention.w_decay.weight",
    "ssm_beta.weight": "attention.w_beta.weight",
    "ssm_a.weight": "attention.decay.A_log",
    "ssm_dt.bias": "attention.decay.dt_bias",
    "ssm_norm.weight": "attention.o_norm.weight",
    "indexer.attn_q_b.weight": "attention.indexer.wq_b.weight",
    "indexer.attn_k.weight": "attention.indexer.wk.weight",
    "indexer.proj.weight": "attention.indexer.weights_proj.weight",
    "indexer.q_norm.weight": "attention.indexer.q_input_norm.weight",
    "indexer.q_norm.bias": "attention.indexer.q_input_norm.bias",
    "indexer.k_norm.weight": "attention.indexer.k_norm.weight",
    "indexer.k_norm.bias": "attention.indexer.k_norm.bias",
    "hc_attn_read.weight": "attention_connection.reader.read_logit",
    "hc_attn_write.weight": "attention_connection.writer.write_logit",
    "hc_attn_mix.weight": "attention_connection.writer.discount.retention_logit",
    "ffn_gate_inp.weight": "gate.weight",
    "exp_probs_b.bias": "router_biases",
    "ffn_latent_down.weight": "routed_expert_down_proj.weight",
    "ffn_latent_up.weight": "routed_expert_up_proj.weight",
    "ffn_routed_norm.weight": "routed_expert_norm.weight",
    "ffn_up_shexp.weight": "shared_experts.w1.weight",
    "ffn_down_shexp.weight": "shared_experts.w2.weight",
    "ffn_pre_exp_norm.weight": "shortcut_moe_pre_norm.weight",
    "hc_moe_read.weight": "shortcut_moe_reader.read_logit",
}
"""GGUF block tensors under the mixer's sublayer (the MoE of an "E" FFN included)."""
FFN = {
    "ffn_norm.weight": "ffn_norm.weight",
    "hc_ffn_read.weight": "ffn_connection.reader.read_logit",
    "hc_ffn_write.weight": "ffn_connection.writer.write_logit",
    "hc_ffn_mix.weight": "ffn_connection.writer.discount.retention_logit",
    "ffn_up.weight": "ffn.ffn.w1.weight",
    "ffn_down.weight": "ffn.ffn.w2.weight",
}
"""GGUF block tensors under the FFN's sublayer."""
NEXTN = {"nextn.eh_proj.weight": "mtp_linear.weight", "nextn.enorm.weight": "mtp_norm_e.weight",
         "nextn.hnorm.weight": "mtp_norm_h.weight", "nextn.shared_head_norm.weight": "mtp_norm.weight"}
TOP = {"token_embd.weight": "tok_embeddings.weight", "output.weight": "output.weight",
       "output_norm.weight": "norm.weight", "hc_head_read.weight": "wide_residual_readout.read_logit"}
EXPERTS = {"ffn_up_exps.weight": "w1", "ffn_down_exps.weight": "w2"}
IMG_BREAK_ROW = "vision_encoder.img_break_embedding"
"""seventy's name of the [IMG_BREAK] row of the token embeddings, which llama.cpp keeps in the projector file."""
VISION_BLOCK = {"attn_q": "attention.wq", "attn_k": "attention.wk", "attn_v": "attention.wv",
                "attn_out": "attention.wo", "ln1": "attention_norm", "ln2": "ffn_norm", "ffn_gate": "feed_forward.w1",
                "ffn_up": "feed_forward.w3", "ffn_down": "feed_forward.w2"}
"""A projector block's tensors (v.blk.N.<key>.weight) by their checkpoint names
(vision_encoder.transformer.layers.N.<value>.weight)."""
VISION_TOP = {"v.patch_embd.weight": "vision_encoder.patch_conv.weight",
              "v.pre_ln.weight": "vision_encoder.ln_pre.weight",
              "mm.input_norm.weight": "pre_mm_projector_norm.weight",
              "mm.patch_merger.weight": "patch_merger.merging_layer.weight",
              "mm.1.weight": "vision_language_adapter.w_in.weight",
              "mm.2.weight": "vision_language_adapter.w_out.weight",
              "v.token_embd.img_break": IMG_BREAK_ROW}
"""The projector's other tensors by their checkpoint names. The converter (llama.cpp, MIT: conversion/pixtral.py and
conversion/llava.py) keeps the layouts of the Mistral checkpoint (no query or key permutation)."""
EXPERT_NAME = re.compile(r"^(?P<stem>.*\.experts)\.(?P<expert>\d+)\.(?P<proj>w[12])\.(?P<part>weight|weight_scale)$")
"""A routed expert's tensor in the checkpoint: {stem}.{expert}.{proj}.{part}."""


M5_ARCH = "mistral5"
"""DwarfStar's GGUF architecture of Mistral 5 Nano."""
M5_NAMES = {
    "attn_norm.weight": "attention_norm.weight", "attn_read.weight": "attention_connection.reader.read_logit",
    "attn_write.weight": "attention_connection.writer.write_logit",
    "attn_retain.weight": "attention_connection.writer.discount.retention_logit",
    "gdp_q.weight": "attention.wq.weight", "gdp_k.weight": "attention.wk.weight", "gdp_v.weight": "attention.wv.weight",
    "gdp_decay.weight": "attention.w_decay.weight", "gdp_beta.weight": "attention.w_beta.weight",
    "gdp_gate.weight": "attention.wo_gate.weight", "gdp_out.weight": "attention.wo.weight",
    "gdp_q_conv.weight": "attention.q_conv1d.weight", "gdp_k_conv.weight": "attention.k_conv1d.weight",
    "gdp_v_conv.weight": "attention.v_conv1d.weight", "gdp_a_log.weight": "attention.decay.A_log",
    "gdp_dt_bias.weight": "attention.decay.dt_bias", "gdp_o_norm.weight": "attention.o_norm.weight",
    "attn_q.weight": "attention.wq.weight", "attn_k.weight": "attention.wk.weight",
    "attn_v.weight": "attention.wv.weight", "attn_output.weight": "attention.wo.weight",
    "idx_q_norm.weight": "attention.indexer.q_input_norm.weight",
    "idx_q_norm.bias": "attention.indexer.q_input_norm.bias", "idx_wq_b.weight": "attention.indexer.wq_b.weight",
    "idx_wk.weight": "attention.indexer.wk.weight", "idx_k_norm.weight": "attention.indexer.k_norm.weight",
    "idx_k_norm.bias": "attention.indexer.k_norm.bias", "idx_weights.weight": "attention.indexer.weights_proj.weight",
    "ffn_read.weight": "ffn_connection.reader.read_logit", "ffn_write.weight": "ffn_connection.writer.write_logit",
    "ffn_retain.weight": "ffn_connection.writer.discount.retention_logit", "ffn_norm.weight": "ffn_norm.weight",
    "ffn_up.weight": "ffn.ffn.w1.weight", "ffn_down.weight": "ffn.ffn.w2.weight",
    "moe_sc_read.weight": "shortcut_moe_reader.read_logit", "moe_sc_norm.weight": "shortcut_moe_pre_norm.weight",
    "ffn_gate_inp.weight": "gate.weight", "ffn_exp_probs_b": "router_biases",
    "moe_down_proj.weight": "routed_expert_down_proj.weight", "moe_up_norm.weight": "routed_expert_norm.weight",
    "moe_up_proj.weight": "routed_expert_up_proj.weight", "ffn_up_shexp.weight": "shared_experts.w1.weight",
    "ffn_down_shexp.weight": "shared_experts.w2.weight",
}
"""A mistral5 block's tensors (after blk.N. or mtp.) by their checkpoint names (after layers.S. or mtp_layers.0.)."""
M5_TOP = {"token_embd.weight": "tok_embeddings.weight", "output.weight": "output.weight",
          "output_norm.weight": "norm.weight", "output_wide_read.weight": "wide_residual_readout.read_logit"}
"""The other tensors of a mistral5 model by their checkpoint names."""
M5_MTP = {"mtp.enorm.weight": "mtp_norm_e.weight", "mtp.hnorm.weight": "mtp_norm_h.weight",
          "mtp.eh_proj.weight": "mtp_linear.weight", "mtp.shared_head_norm.weight": "mtp_norm.weight"}
"""The MTP layer's own tensors of a mistral5 model by their checkpoint names."""


def m5_params(meta: dict, vocab: int) -> dict:
    """A params.json from the metadata of a mistral5 GGUF file (as params_from_gguf for nemochonk; vocab: the rows of
    its token embedding). A decay lower bound of 0 is no bound (the decay factor is never below 0): params.json has
    none."""
    a = M5_ARCH + "."
    pattern = str(meta[a + "hybrid_layer_pattern"]).strip()
    dsa = {"topk": int(meta[a + "dsa.top_k"]), "n_heads": int(meta[a + "dsa.head_count"]),
           "head_dim": int(meta[a + "dsa.head_dim"]), "rope_head_dim": 0, "match_nope": True, "ssmax_scaling": False,
           "norm_eps": 1e-06, "sharing": None, "fp8_indexer": True, "fp8_kv_cache": True}
    lower = meta.get(a + "gdp.decay_lower_bound")
    has_mtp = int(meta.get(a + "nextn_predict_layers", 0) or 0) > 0
    return {
        "dim": int(meta[a + "embedding_length"]), "n_layers": len(pattern),
        "head_dim": int(meta[a + "attention.key_length"]),
        "hidden_dim": int(meta[a + "feed_forward_length"]), "n_heads": int(meta[a + "attention.head_count"]),
        "n_kv_heads": int(meta[a + "attention.head_count_kv"]), "rope_theta": 10000.0,
        "norm_eps": decimal(meta[a + "attention.layer_norm_rms_epsilon"]),
        "vocab_size": vocab, "tied_embeddings": False,
        "max_position_embeddings": int(meta[a + "context_length"]), "nope": "nope", "dsa": dsa,
        "hybrid_layer_pattern": pattern, "layer_naming_convention": "megatron", "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": decimal(meta.get(a + "squared_relu_tanh_clamp_scale", CLAMP)),
        "unemb_logits_in_fp32": True,
        "gdp": {"n_qk_heads": int(meta[a + "gdp.qk_head_count"]), "n_v_heads": int(meta[a + "gdp.v_head_count"]),
                "qk_head_dim": int(meta[a + "gdp.qk_head_dim"]), "v_head_dim": int(meta[a + "gdp.v_head_dim"]),
                "conv_kernel_size": int(meta[a + "gdp.conv_kernel"]), "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": float(lower) if lower else None},
                "num_householder": int(meta.get(a + "gdp.num_householder", HOUSEHOLDER))},
        "moe": {"num_experts": int(meta[a + "expert_count"]), "num_experts_per_tok": int(meta[a + "expert_used_count"]),
                "num_expert_groups": 1, "num_expert_groups_per_tok": 1, "route_every_n": 1,
                "first_k_dense_replace": 0, "routed_scale": decimal(meta.get(a + "expert_weight_scale", 1.0)),
                "expert_hidden_dim": int(meta[a + "expert_feed_forward_length"]),
                "num_shared_experts": int(meta.get(a + "expert_shared_count", 1)),
                "expert_latent_dim": int(meta[a + "expert_latent_dim"]), "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True, "renorm_strategy": "NORMALIZED_SIGMOID", "use_load_balancing_bias": True,
                "router_bias_space": meta.get(a + "router_bias_space", "score")},
        "residual": {"residual_discount": None, "wide_residual": {
            "num_residuals": int(meta[a + "wide_residual.count"]), "wide_embedding": False,
            "retention": {"max_forget": decimal(meta.get(a + "wide_residual.max_forget", MAX_FORGET))}}},
        "mtp": {"n_layers": 1, "depth": MTP_DEPTH, "norm_strategy": "megatron", "is_moe": True, "shortcut_moe": True,
                "nope": "nope", "dspark": None, "dsa": {**dsa, "fp8_kv_cache": False}} if has_mtp else None,
    }


def pattern_of(metadata: dict) -> str:
    """The hybrid_layer_pattern of a nemochonk GGUF model (without its MTP block): per block, "*" for an attention
    mixer (KV heads) or "M", then "-" for a dense FFN, "E" for a MoE or nothing."""
    a = ARCH + "."
    blocks = int(metadata[a + "block_count"]) - int(metadata.get(a + "nextn_predict_layers", 0) or 0)

    def per_block(key: str) -> list[int]:
        value = metadata.get(a + key, 0)
        return [int(v) for v in value] if isinstance(value, (list, np.ndarray)) else [int(value)] * blocks

    kv, dense, moe = per_block("attention.head_count_kv"), per_block("feed_forward_length"), \
        per_block("expert_feed_forward_length")
    return "".join(("*" if kv[i] else "M") + ("-" if dense[i] else "E" if moe[i] else "") for i in range(blocks))


def decimal(value) -> float:
    """A metadata value stored as FP32 as the shortest decimal that rounds to it (1e-06, not 9.99999997e-07), as
    params.json writes it."""
    return float(str(np.float32(value)))


def params_from_gguf(path: str | Path) -> dict | None:
    """A params.json of a nemochonk GGUF folder (or file), from the metadata of its model file, or None when it holds
    no nemochonk model (ValueError when its model file cannot be read). The values that GGUF files do not hold are the
    Preview's, which llama.cpp keeps fixed too (HOUSEHOLDER, CLAMP, MAX_FORGET, MTP_DEPTH); every attention block runs
    its own indexer; the projections have no FP8 quantization section."""
    from .gguf import header

    try:
        main, mtp = model_files(path)
        head = header(main[0]) if main else None
    except (OSError, ValueError) as e:
        raise ValueError(f"the GGUF model file of {path} cannot be read: {e}") from None
    meta = head.metadata if head else None
    if meta and meta.get("general.architecture") == M5_ARCH:
        params = m5_params(meta, vocabulary_size(main, meta.get(M5_ARCH + ".vocab_size")))
        vision = vision_params(path, main[0])
        if vision is not None:
            params["vision_encoder"] = vision
        return params
    if not meta or meta.get("general.architecture") != ARCH:
        return None
    a = ARCH + "."
    vocab = vocabulary_size(main, meta.get(a + "vocab_size"))

    def per_block(key: str) -> list[int]:
        value = meta.get(a + key, 0)
        return [int(v) for v in value] if isinstance(value, (list, np.ndarray)) else [int(value)]

    pattern = pattern_of(meta)
    v_heads = int(meta[a + "ssm.time_step_rank"])
    dsa = {"topk": int(meta[a + "attention.indexer.top_k"]), "n_heads": int(meta[a + "attention.indexer.head_count"]),
           "head_dim": int(meta[a + "attention.indexer.key_length"]), "rope_head_dim": 0, "match_nope": True,
           "ssmax_scaling": False, "norm_eps": decimal(meta.get(a + "attention.layer_norm_epsilon", 1e-6)),
           "sharing": None, "fp8_indexer": True, "fp8_kv_cache": True}
    has_mtp = int(meta.get(a + "nextn_predict_layers", 0) or 0) > 0 or bool(mtp)
    kv = [v for v in per_block("attention.head_count_kv") if v]
    params = {
        "dim": int(meta[a + "embedding_length"]), "n_layers": len(pattern),
        "head_dim": int(meta[a + "attention.key_length"]), "hidden_dim": max(per_block("feed_forward_length")),
        "n_heads": int(meta[a + "attention.head_count"]), "n_kv_heads": kv[0] if kv else 1,
        "rope_theta": decimal(meta.get(a + "rope.freq_base", 10000.0)),
        "norm_eps": decimal(meta[a + "attention.layer_norm_rms_epsilon"]),
        "vocab_size": vocab,
        "tied_embeddings": False, "max_position_embeddings": int(meta[a + "context_length"]), "nope": "nope",
        "dsa": dsa, "hybrid_layer_pattern": pattern, "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": CLAMP, "unemb_logits_in_fp32": True,
        "gdp": {"n_qk_heads": int(meta[a + "ssm.group_count"]), "n_v_heads": v_heads,
                "qk_head_dim": int(meta[a + "ssm.state_size"]),
                "v_head_dim": int(meta[a + "ssm.inner_size"]) // v_heads,
                "conv_kernel_size": int(meta[a + "ssm.conv_kernel"]), "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": meta.get(a + "ssm.decay_min")},
                "num_householder": HOUSEHOLDER},
        "moe": {"num_experts": int(meta[a + "expert_count"]), "num_experts_per_tok": int(meta[a + "expert_used_count"]),
                "num_expert_groups": 1, "num_expert_groups_per_tok": 1, "route_every_n": 1,
                "first_k_dense_replace": 0, "routed_scale": decimal(meta.get(a + "expert_weights_scale", 1.0)),
                "expert_hidden_dim": max(per_block("expert_feed_forward_length")),
                "num_shared_experts": int(meta.get(a + "expert_shared_count", 1)),
                "expert_latent_dim": int(meta[a + "moe_latent_size"]), "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True,
                "renorm_strategy": "NORMALIZED_SIGMOID" if meta.get(a + "expert_weights_norm", True) else "SIGMOID",
                "use_load_balancing_bias": True, "router_bias_space": meta.get(a + "router_bias_space", "score")},
        "residual": {"residual_discount": None, "wide_residual": {
            "num_residuals": int(meta[a + "hyper_connection.count"]), "wide_embedding": False,
            "retention": {"max_forget": MAX_FORGET}}},
        "mtp": {"n_layers": 1, "depth": MTP_DEPTH, "norm_strategy": "megatron", "is_moe": True, "shortcut_moe": True,
                "nope": "nope", "dspark": None, "dsa": {**dsa, "fp8_kv_cache": False}} if has_mtp else None,
    }
    vision = vision_params(path, main[0])
    if vision is not None:
        params["vision_encoder"] = vision
    return params


IMAGE_TOKENS = ("[IMG]", "[IMG_BREAK]", "[IMG_END]")
"""The tokens of an image's span, by the vision_encoder keys image_token_id, image_break_token_id and
image_end_token_id."""


def vocabulary_size(files: list[Path], stated) -> int:
    """The vocabulary of a nemochonk or mistral5 GGUF model (its files, split parts in order): the rows of its token
    embedding. A vocab_size key (stated) of another count, or a model without the embedding, raises ValueError."""
    from .gguf import embedding_rows, header

    for f in files:
        rows = embedding_rows(header(f))
        if rows is None:
            continue
        if stated is not None and int(stated) != rows:
            raise ValueError(f"{f}: vocab_size {int(stated)} differs from the {rows} rows of token_embd.weight")
        return rows
    raise ValueError(f"{files[0]} has no token_embd.weight, so its vocabulary size is unknown")


def vision_params(path: str | Path, model_file: str | Path | None) -> dict | None:
    """The vision_encoder section of params.json from the folder's Pixtral projector file (mmproj-*.gguf), or None
    without one. The image token ids come from the vocabulary of model_file (ValueError when it has no [IMG],
    [IMG_BREAK] or [IMG_END] token); model_file None leaves them out (to check that a projector is there). The GELU
    tanh approximation of the adapter is the Preview's (llama.cpp's GELU is the tanh form too)."""
    from .gguf import header, token_ids, vision_file

    f = vision_file(path)
    if f is None:
        return None
    h = header(f)
    m = h.metadata
    if m.get("clip.projector_type") != "pixtral":
        return None
    names = {name for name, _, _, _ in h.tensors}
    c = "clip.vision."
    out = {"hidden_size": int(m[c + "embedding_length"]), "intermediate_size": int(m[c + "feed_forward_length"]),
            "num_hidden_layers": int(m[c + "block_count"]), "num_attention_heads": int(m[c + "attention.head_count"]),
            "num_channels": 3, "patch_size": int(m[c + "patch_size"]), "image_size": int(m[c + "image_size"]),
            "max_image_size": int(m.get(c + "preproc_image_size") or m[c + "image_size"]),
            "spatial_merge_size": int(m.get(c + "spatial_merge_size", 1)),
            "rope_theta": decimal(m.get("clip.rope.freq_base", 10000.0)),
            "mm_projector_id": "patch_merge" if "mm.patch_merger.weight" in names else "",
            "add_pre_mm_projector_layer_norm": "mm.input_norm.weight" in names, "adapter_bias": "mm.1.bias" in names,
            "projector_gelu_tanh_approximate": True}
    if model_file is None:
        return out
    ids = token_ids(model_file, IMAGE_TOKENS)
    missing = [t for t in IMAGE_TOKENS if t not in ids]
    if missing:
        raise ValueError(f"{model_file}: the vocabulary has no {', '.join(missing)} token, which the image projector "
                         f"{f.name} needs")
    out.update(image_token_id=ids["[IMG]"], image_break_token_id=ids["[IMG_BREAK]"],
               image_end_token_id=ids["[IMG_END]"])
    return out


def logit(x: np.ndarray) -> np.ndarray:
    """log(x / (1 - x)), with x held in [0, 1] (0 and 1 give -inf and inf)."""
    x = np.clip(x.astype(np.float64), 0.0, 1.0)
    with np.errstate(divide="ignore"):
        return (np.log(x) - np.log1p(-x)).astype(np.float32)


def unpack_mxfp4(rows: np.ndarray, values: int) -> tuple[np.ndarray, np.ndarray]:
    """(codes uint8 [n, values / 2]: value 2i in the low nibble of byte i, 2i + 1 in the high one; scales uint8
    [n, values / 32]) of block_mxfp4 rows uint8 [n, values / 32 * 17]."""
    n = rows.shape[0]
    blocks = rows.reshape(n, values // 32, 17)
    qs = blocks[:, :, 1:]
    ordered = np.concatenate((qs & 0x0F, qs >> 4), axis=2)
    codes = (ordered[:, :, 0::2] | (ordered[:, :, 1::2] << 4)).reshape(n, values // 2)
    return np.ascontiguousarray(codes), np.ascontiguousarray(blocks[:, :, 0])


def unpack_mxfp4_torch(rows, values: int):
    """unpack_mxfp4 of a uint8 tensor [n, values / 32 * 17] (for example on the GPU): (codes uint8 [n, values / 2],
    scales uint8 [n, values / 32]) on its device."""
    import torch

    n = rows.shape[0]
    blocks = rows.reshape(n, values // 32, 17)
    qs = blocks[:, :, 1:]
    ordered = torch.cat((qs & 0x0F, qs >> 4), dim=2)
    codes = (ordered[:, :, 0::2] | (ordered[:, :, 1::2] << 4)).reshape(n, values // 2)
    return codes.contiguous(), blocks[:, :, 0].contiguous()


@dataclass
class StackedMxfp4:
    """The MXFP4 weights of several experts (the fields of seventy.mxfp4.Mxfp4Weight): packed codes uint8
    [experts, n, k / 2] (value 2i in the low nibble of byte i) and E8M0 scale bytes uint8 [experts, n, k / 32]."""

    packed: object
    scales: object


class NemoChonkGGUF:
    """A nemochonk GGUF folder (or file) with the reading methods of seventy.checkpoint.Checkpoint and of
    gguf.GGUFCheckpoint that seventy.model.nemochonk uses (module docstring)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        main, mtp = model_files(path)
        if not main:
            raise ValueError(f"no GGUF model file in {path} (only MTP layers)")
        metadata, tensors = open_model(main[0])
        self.plain = metadata.get("general.architecture") == M5_ARCH
        if self.plain:
            self._setup_m5(metadata, main[0])
            self._add_m5(tensors)
        else:
            self._setup(metadata, main[0])
            self._add(tensors, "", len(self.blocks))
        if not self.plain and not any(n.startswith(f"blk.{len(self.blocks)}.") for n in tensors):
            for f in mtp[:1]:
                self._add(GGUFFile(f).tensors, "mtp:", len(self.blocks), mtp_only=True)
        from .gguf import vision_file

        vision = vision_file(path)
        if vision is not None:
            self._add_vision(GGUFFile(vision))

    def _add_vision(self, g: GGUFFile) -> None:
        """The Pixtral projector file's tensors under the checkpoint's names (VISION_BLOCK, VISION_TOP); another
        projector type is left out (the model then takes text only)."""
        if g.metadata.get("clip.projector_type") != "pixtral":
            return
        for name, t in g.tensors.items():
            parts = name.split(".")
            if parts[:2] == ["v", "blk"] and parts[3] in VISION_BLOCK and parts[4] == "weight":
                target = f"vision_encoder.transformer.layers.{parts[2]}.{VISION_BLOCK[parts[3]]}.weight"
            elif name in VISION_TOP:
                target = VISION_TOP[name]
            else:
                raise ValueError(f"{g.path}: vision tensor that seventy does not map: {name}")
            self.raw["vision:" + name] = t
            self.names_map[target] = ("vision:" + name, "vision:" + name)

    def _setup(self, metadata: dict, where: Path) -> None:
        """The model's dimensions and blocks from a nemochonk GGUF file's metadata."""
        from .families.nemochonk import parse_blocks

        self.metadata = metadata
        if metadata.get("general.architecture") != ARCH:
            raise ValueError(f"{where}: GGUF architecture {metadata.get('general.architecture')!r} is not {ARCH}")
        a = ARCH + "."
        self.heads = int(metadata[a + "ssm.group_count"])
        self.updates = 3
        self.k_dim = int(metadata[a + "ssm.state_size"])
        self.v_dim = int(metadata[a + "ssm.inner_size"]) // int(metadata[a + "ssm.time_step_rank"])
        problems: list[str] = []
        self.pattern = pattern_of(metadata)
        self.blocks = parse_blocks(self.pattern, None, problems)
        if problems:
            raise ValueError(f"{where}: {'; '.join(problems)}")
        self.raw: dict[str, Tensor] = {}
        self.names_map: dict[str, tuple[str, str]] = {}
        self.experts_map: dict[str, tuple[str, str, int]] = {}
        self._cache: dict[str, np.ndarray] = {}
        self._experts: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _setup_m5(self, metadata: dict, where: Path) -> None:
        """The model's dimensions and blocks from a mistral5 GGUF file's metadata."""
        from .families.nemochonk import parse_blocks

        self.metadata = metadata
        a = M5_ARCH + "."
        self.heads = int(metadata[a + "gdp.qk_head_count"])
        self.updates = int(metadata.get(a + "gdp.num_householder", HOUSEHOLDER))
        self.k_dim = int(metadata[a + "gdp.qk_head_dim"])
        self.v_dim = int(metadata[a + "gdp.v_head_dim"])
        problems: list[str] = []
        self.pattern = str(metadata[a + "hybrid_layer_pattern"]).strip()
        self.blocks = parse_blocks(self.pattern, None, problems)
        if problems:
            raise ValueError(f"{where}: {'; '.join(problems)}")
        self.raw: dict[str, Tensor] = {}
        self.names_map: dict[str, tuple[str, str]] = {}
        self.experts_map: dict[str, tuple[str, str, int]] = {}
        self._cache: dict[str, np.ndarray] = {}
        self._experts: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _add_m5(self, tensors: dict[str, Tensor]) -> None:
        """Map a mistral5 file's tensors: block N is the sublayer of the N-th "M", "*" or "-" of the pattern."""
        sublayers = [i for i, ch in enumerate(self.pattern) if ch in "M*-"]
        for name, t in tensors.items():
            self.raw[name] = t
            if name in M5_TOP or name in M5_MTP:
                self.names_map[{**M5_TOP, **M5_MTP}[name]] = (name, name)
                continue
            if name.startswith("blk."):
                _, block, suffix = name.split(".", 2)
                prefix = f"layers.{sublayers[int(block)]}"
            elif name.startswith("mtp."):
                prefix, suffix = "mtp_layers.0", name[4:]
            else:
                raise ValueError(f"GGUF tensor that seventy does not map: {name}")
            if suffix in EXPERTS:
                self.experts_map[f"{prefix}.experts.{EXPERTS[suffix]}"] = (name, EXPERTS[suffix], t.dims[2])
            elif suffix in M5_NAMES:
                self.names_map[f"{prefix}.{M5_NAMES[suffix]}"] = (name, suffix)
            else:
                raise ValueError(f"GGUF tensor that seventy does not map: {name}")

    def _add(self, tensors: dict[str, Tensor], mark: str, mtp_block: int, mtp_only: bool = False) -> None:
        """Map a file's tensors (mark: a prefix that keeps the raw names of two files apart)."""
        for name, t in tensors.items():
            raw = mark + name
            if not name.startswith("blk."):
                if mtp_only:
                    continue
                if name not in TOP:
                    raise ValueError(f"GGUF tensor that seventy does not map: {name}")
                self.raw[raw] = t
                self.names_map[TOP[name]] = (raw, name)
                continue
            _, block, suffix = name.split(".", 2)
            b = int(block)
            if mtp_only and b != mtp_block:
                continue
            self.raw[raw] = t
            if b == mtp_block:
                if suffix in NEXTN:
                    self.names_map[NEXTN[suffix]] = (raw, suffix)
                    continue
                mixer = ffn = "mtp_layers.0"
            else:
                blk = self.blocks[b]
                mixer = f"layers.{blk.mixer_sublayer}"
                ffn = f"layers.{blk.ffn_sublayer}" if blk.ffn_sublayer is not None else None
            if suffix in EXPERTS:
                self.experts_map[f"{mixer}.experts.{EXPERTS[suffix]}"] = (raw, EXPERTS[suffix], t.dims[2])
            elif suffix in MIXER:
                self.names_map[f"{mixer}.{MIXER[suffix]}"] = (raw, suffix)
            elif suffix in FFN and ffn is not None:
                self.names_map[f"{ffn}.{FFN[suffix]}"] = (raw, suffix)
            elif suffix == "ssm_conv1d.weight":
                for part in ("q", "k", "v"):
                    self.names_map[f"{mixer}.attention.{part}_conv1d.weight"] = (raw, f"conv_{part}")
            else:
                raise ValueError(f"GGUF tensor that seventy does not map: {name}")

    def _expert(self, name: str) -> tuple[str, int, str] | None:
        """(the experts_map key, the expert, "weight" or "weight_scale") of a routed expert's tensor name, else
        None."""
        m = EXPERT_NAME.match(name)
        if m is None:
            return None
        key = f"{m['stem']}.{m['proj']}"
        if key not in self.experts_map or int(m["expert"]) >= self.experts_map[key][2]:
            return None
        return key, int(m["expert"]), m["part"]

    def __contains__(self, name: str) -> bool:
        return name in self.names_map or self._expert(name) is not None

    def names(self, prefix: str = "") -> list[str]:
        out = list(self.names_map)
        for key, (_, proj, count) in self.experts_map.items():
            stem = key.rsplit(".", 1)[0]
            out += [f"{stem}.{e}.{proj}.{p}" for e in range(count) for p in ("weight", "weight_scale")]
        return sorted(n for n in out if n.startswith(prefix))

    @property
    def text_prefix(self) -> str:
        return ""

    def _update_major_order(self, rows: int) -> np.ndarray:
        """The GGUF rows of the checkpoint rows [head, update, d] of a Householder tensor stored [update, head, d]."""
        d = rows // (self.heads * self.updates)
        idx = np.arange(rows).reshape(self.updates, self.heads, d)
        return np.ascontiguousarray(idx.transpose(1, 0, 2)).reshape(-1)

    def _row_order(self, name: str, rows: int) -> np.ndarray | None:
        """The GGUF rows of the checkpoint's rows of a weight, None when the order is the same: the Householder keys,
        values and betas of a GDP block are stored update-major."""
        suffix = self.names_map[name][1]
        if self.plain:
            return None
        if suffix in ("attn_k.weight", "attn_v.weight", "ssm_beta.weight") and self._is_gdp(name):
            return self._update_major_order(rows)
        return None

    def _is_gdp(self, name: str) -> bool:
        """Whether a checkpoint name is of a GDP mixer's sublayer."""
        parts = name.split(".")
        if parts[0] != "layers":
            return False
        sub = int(parts[1])
        return any(blk.mixer_sublayer == sub and blk.mixer == "M" for blk in self.blocks)

    def _value(self, name: str) -> np.ndarray:
        """The tensor of name in the checkpoint's layout, FP32 (the last few stay cached)."""
        hit = self._cache.get(name)
        if hit is not None:
            return hit
        x = self._restore(name)
        self._cache[name] = x
        while len(self._cache) > 3:
            self._cache.pop(next(iter(self._cache)))
        return x

    @staticmethod
    def _dequantize(t: Tensor) -> np.ndarray:
        """FP32 values of a GGUF tensor in its PyTorch shape without its outer dimensions of 1 (on the GPU for large
        block-quantized tensors when the kernel library is there)."""
        from .gguf import GGUFCheckpoint

        shape = t.shape
        while len(shape) > 1 and shape[0] == 1:
            shape = shape[1:]
        return GGUFCheckpoint._dequantize(t).reshape(shape)

    def _restore(self, name: str) -> np.ndarray:
        raw, suffix = self.names_map[name]
        x = self._dequantize(self.raw[raw])
        if self.plain:
            return np.ascontiguousarray(x, dtype=np.float32)
        if suffix.startswith("conv_"):
            key, value = self.heads * self.k_dim, self.heads * self.v_dim
            spans = {"conv_q": (0, key), "conv_k": (key, key + self.updates * key),
                     "conv_v": (key + self.updates * key, key + self.updates * (key + value))}
            a, b = spans[suffix]
            x = x[a:b] if suffix == "conv_q" else x[a:b][self._update_major_order(b - a)]
        elif x.ndim == 2:
            order = self._row_order(name, x.shape[0])
            if order is not None:
                x = x[order]
        if suffix == "ssm_a.weight":
            x = np.log(-x.astype(np.float64)).astype(np.float32)
        elif suffix.endswith("read.weight"):
            x = logit(x)
        elif suffix.endswith("_write.weight"):
            x = logit(x / 2.0)
        elif suffix.endswith("_mix.weight"):
            x = -logit((1.0 - np.diagonal(x.reshape(3, 3)).astype(np.float64)) / MAX_FORGET)
        return np.ascontiguousarray(x, dtype=np.float32)

    def _expert_stack(self, stem: str) -> tuple[np.ndarray, np.ndarray]:
        """(codes uint8 [experts, rows, values / 2], scales uint8 [experts, rows, values / 32]) of a MoE projection
        (the last one stays cached: the loaders read one expert after the other)."""
        hit = self._experts.get(stem)
        if hit is not None:
            return hit
        raw, _, count = self.experts_map[stem]
        t = self.raw[raw]
        if t.type != "MXFP4":
            raise ValueError(f"{raw}: routed experts of GGUF type {t.type} are not supported yet (MXFP4 is)")
        values, rows = t.dims[0], t.dims[1]
        mapped.prefetch(t.data)
        codes, scales = unpack_mxfp4(np.asarray(t.data), values)
        out = codes.reshape(count, rows, values // 2), scales.reshape(count, rows, values // 32)
        self._experts.clear()
        self._experts[stem] = out
        return out

    def expert_kind(self, prefix: str, proj: str) -> str:
        """The GGUF type of the routed experts of a MoE projection (prefix: the sublayer, proj: "w1" or "w2")."""
        return self.raw[self.experts_map[f"{prefix}.experts.{proj}"][0]].type

    def gguf_expert_tensor(self, prefix: str, proj: str):
        """The GGUF tensor (gguf.Tensor, mapped from its file) of all experts of a MoE projection, for the expert
        disk tier (seventy.model.expert_disk)."""
        return self.raw[self.experts_map[f"{prefix}.experts.{proj}"][0]]

    def gguf_experts(self, prefix: str, proj: str, e0: int, e1: int) -> tuple[np.ndarray, str, int]:
        """Experts e0 .. e1 - 1 of a MoE projection in their GGUF blocks as stored: (uint8 [experts, rows, bytes per
        row], the GGUF type, values per row). Row r of expert e is output r of W_e (w1: [expert hidden, latent], w2:
        [latent, expert hidden]), as in the checkpoint."""
        raw, _, count = self.experts_map[f"{prefix}.experts.{proj}"]
        t = self.raw[raw]
        values, rows = t.dims[0], t.dims[1]
        data = np.asarray(t.data).reshape(count, rows, -1)
        mapped.prefetch(data[e0:e1])
        return np.ascontiguousarray(data[e0:e1]), t.type, values

    def mxfp4_experts(self, prefix: str, proj: str, e0: int, e1: int, device=None) -> StackedMxfp4:
        """Experts e0 .. e1 - 1 of a MoE projection (prefix: the sublayer, proj: "w1" or "w2"), unpacked from their
        GGUF blocks only (seventy.model.latent_moe.load_mxfp4_experts takes them). With a CUDA device, the blocks
        go to it as stored and unpack there (unpack_mxfp4_torch), and the result is on it."""
        import torch

        raw, _, count = self.experts_map[f"{prefix}.experts.{proj}"]
        t = self.raw[raw]
        if t.type != "MXFP4":
            raise ValueError(f"{raw}: routed experts of GGUF type {t.type} are not MXFP4 (see gguf_experts)")
        values, rows = t.dims[0], t.dims[1]
        data = np.asarray(t.data[e0 * rows : e1 * rows])
        if device is not None and torch.device(device).type == "cuda":
            from .upload import to_device

            codes, scales = unpack_mxfp4_torch(to_device(torch.from_numpy(data), device), values)
        else:
            mapped.prefetch(data)
            codes, scales = (torch.from_numpy(x) for x in unpack_mxfp4(data, values))
        return StackedMxfp4(codes.reshape(e1 - e0, rows, values // 2), scales.reshape(e1 - e0, rows, values // 32))

    def tensor(self, name: str):
        import torch

        expert = None if name in self.names_map else self._expert(name)
        if expert is not None:
            key, e, part = expert
            codes, scales = self._expert_stack(key)
            return torch.from_numpy((codes if part == "weight" else scales)[e].copy())
        return torch.from_numpy(np.array(self._value(name)))

    def shape(self, name: str) -> tuple[int, ...]:
        """The checkpoint shape of a tensor; from the GGUF dimensions alone when the layout keeps them (no
        dequantization)."""
        entry = self.names_map.get(name)
        if entry is not None and not entry[1].startswith("conv_"):
            shape = self.raw[entry[0]].shape
            while len(shape) > 1 and shape[0] == 1:
                shape = shape[1:]
            return tuple(shape)
        return tuple(self._value(name).shape)

    def rows(self, name: str, start: int, stop: int):
        """Rows [start, stop) of a tensor (the embedding and output head rows dequantized on the GPU when the kernel
        library is there)."""
        import torch

        raw, suffix = self.names_map[name]
        t = self.raw[raw]
        if suffix in ("token_embd.weight", "output.weight") and t.type not in ("F32", "F16", "BF16") \
                and torch.cuda.is_available():
            from .ops import kernels, kernels_available

            if kernels_available():
                from .upload import to_device

                data = to_device(torch.from_numpy(np.ascontiguousarray(t.data[start:stop])), "cuda")
                return kernels.gguf_dequant(data, t.type, t.dims[0]).reshape(stop - start, t.dims[0])
        if suffix in ("token_embd.weight", "output.weight"):
            from .gguf import dequantize

            mapped.prefetch(t.data[start:stop])
            return torch.from_numpy(dequantize(t.data[start:stop], t.type).reshape(stop - start, t.dims[0]))
        return torch.from_numpy(np.array(self._value(name)[start:stop]))

    def gguf_type(self, module: str) -> str | None:
        """The GGUF type of a linear module's weight when it is block-quantized, else None."""
        entry = self.names_map.get(f"{module}.weight")
        if entry is None or entry[1].startswith("conv_"):
            return None
        t = self.raw[entry[0]]
        return None if t.type in ("F32", "F16", "BF16") or len(t.dims) != 2 and t.dims[2] != 1 else t.type

    def gguf_part(self, module: str, rows: tuple[int, int] | None = None, cols: tuple[int, int] | None = None):
        """Rows and columns [start, stop) of a linear module's weight in its GGUF blocks, rows in the checkpoint's
        order: (uint8 [rows, bytes per row], type, columns), or None when the weight is not block-quantized or the
        columns do not start and end on blocks."""
        name = f"{module}.weight"
        kind = self.gguf_type(module)
        if kind is None:
            return None
        t = self.raw[self.names_map[name][0]]
        values, size = BLOCKS[kind]
        k, n = t.dims[0], t.dims[1]
        c0, c1 = cols or (0, k)
        r0, r1 = rows or (0, n)
        if c0 % values or c1 % values:
            return None
        order = self._row_order(name, n)
        mapped.prefetch(t.data[int(order[r0:r1].min()) : int(order[r0:r1].max()) + 1]
                        if order is not None and r1 > r0 else t.data[r0:r1])
        data = t.data[order[r0:r1]] if order is not None else t.data[r0:r1]
        return np.ascontiguousarray(data[:, c0 // values * size : c1 // values * size]), kind, c1 - c0

    def kind(self, module: str) -> str:
        return "dense"

    def is_nvfp4(self, module: str) -> bool:
        return False

    def out_rows(self, module: str) -> int:
        entry = self.names_map[f"{module}.weight"]
        return self.raw[entry[0]].dims[1]

    def linear_part(self, module: str, rows: tuple[int, int] | None = None, cols: tuple[int, int] | None = None):
        """Rows and columns [start, stop) of a linear module's weight, FP32."""
        w = self.tensor(f"{module}.weight") if rows is None else self.rows(f"{module}.weight", *rows)
        if cols is not None:
            w = w[:, cols[0] : cols[1]]
        return w.contiguous()

    def dense_part(self, name: str, rows: tuple[int, int] | None = None, cols: tuple[int, int] | None = None):
        return self.linear_part(name.removesuffix(".weight"), rows, cols)

    def close(self) -> None:
        self._cache.clear()
        self._experts.clear()

    def __enter__(self) -> "NemoChonkGGUF":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
