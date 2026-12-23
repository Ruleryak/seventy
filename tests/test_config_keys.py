"""Configuration keys that set shapes, token ids or numbers of a model are required: a config without one is refused
with the key's name (config.RequiredKeys), never loaded with the values of another model (Inkling 2 Mini, Flash-Next,
Mistral 5 Nano). Covers the Inkling 2 text, vision and DSpark drafter configs, the Qwen4-Exp keys, and the
vocabulary and image tokens of Nano GGUF files."""

import copy
import json

import numpy as np
import pytest

from seventy.config import UnsupportedModel, parse_config
from seventy.families.inkling2 import FAMILY, Inkling2Config
from test_families import qwen_exp
from test_gguf import write_gguf

INKLING_TEXT = {
    "model_type": "inkling2_loop_text", "model_max_length": 1048576, "hidden_size": 2304, "num_hidden_layers": 24,
    "vocab_size": 201024, "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128, "d_rel": 16,
    "rel_extent": 1024, "log_scaling_n_floor": 8192, "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-06,
    "qk_l2_clip_threshold": 22.627416997969522, "rel_l2_clip_threshold": 8.0,
    "local_layer_ids": [i for i in range(24) if (i + 1) % 6], "sconv_kernel_size": 4, "unpadded_vocab_size": 200058,
    "final_logit_softcapping": 30.0, "swa_head_dim": 128, "swa_num_attention_heads": 24,
    "swa_num_key_value_heads": 8, "sliding_window_size": 1024, "n_layers_per_attn_res_block": 6,
    "n_routed_experts": 128, "num_experts_per_tok": 8, "intermediate_size": 1152, "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0, "route_scale": 8.0,
    "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": False},
}
"""The text_config of Inkling 2 Mini's config.json (thinkingmachines/Inkling-2-Mini), without unused keys."""
INKLING_VISION = {
    "model_type": "inkling2_vision", "text_hidden_size": 2304, "temporal_patch_size": 2, "native_patch_size": 20,
    "adapter_merge_size": 2, "projection_hidden_dim": 4096, "projector_bias": False, "hidden_size": 1024,
    "num_hidden_layers": 23, "num_attention_heads": 16, "mlp_ratio": 4.0, "posemb_grid_size": 32,
    "layer_norm_eps": 1e-05,
}
INKLING_MTP = {
    "hidden_size": 2304, "num_hidden_layers": 3, "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128,
    "intermediate_size": 9216, "rms_norm_eps": 1e-06, "rope_theta": 1000000.0, "local_layer_ids": [0, 2],
    "sliding_window_size": 1024, "block_size": 8, "markov_rank": 256, "markov_head_type": "rnn_hidden",
    "target_layer_ids": [5, 23, 41, 48],
}
TEXT_KEYS = [k for k in INKLING_TEXT if k not in ("model_type", "loop_config")]
LOOP_KEYS = ["core_start", "core_end", "num_passes", "gate_rank"]


def inkling_raw(text=None, vision=None) -> dict:
    return {"architectures": ["Inkling2LoopForConditionalGeneration"], "model_type": "inkling2_loop",
            "eos_token_id": 200006, "text_config": copy.deepcopy(text or INKLING_TEXT),
            "vision_config": copy.deepcopy(vision or INKLING_VISION)}


def refusal(raw: dict) -> str:
    with pytest.raises(UnsupportedModel) as info:
        FAMILY.parse(raw, None, None, None)
    return "; ".join(info.value.reasons)


def test_inkling_2_mini_config_parses():
    cfg = FAMILY.parse(inkling_raw(), None, None, None)
    ic = cfg.text.family_config
    assert (ic.loop_start, ic.loop_end, ic.loop_passes, ic.route_scale, ic.logit_softcap) == (6, 18, 3, 8.0, 30.0)
    assert cfg.vision.num_position_embeddings == 1024 and cfg.vision.intermediate_size == 4096


@pytest.mark.parametrize("key", TEXT_KEYS)
def test_inkling_text_key_missing_is_refused_with_its_name(key):
    raw = inkling_raw()
    del raw["text_config"][key]
    assert key in refusal(raw)


@pytest.mark.parametrize("key", LOOP_KEYS)
def test_inkling_loop_key_missing_is_refused_with_its_name(key):
    raw = inkling_raw()
    del raw["text_config"]["loop_config"][key]
    assert key in refusal(raw)


def test_inkling_without_loop_config_is_refused():
    raw = inkling_raw()
    del raw["text_config"]["loop_config"]
    assert "core_start" in refusal(raw)


def test_inkling_without_end_token_is_refused():
    raw = inkling_raw()
    del raw["eos_token_id"]
    assert "eos_token_id" in refusal(raw)
    ic = Inkling2Config.from_raw(raw, {"eos_token_id": 200006})
    assert ic.eos_token_ids == (200006,)


def test_inkling_config_under_transformers_names_is_the_same_model():
    """transformers' Inkling2LoopTextConfig names (save_pretrained writes them): the same configuration."""
    t = copy.deepcopy(INKLING_TEXT)
    for old, new in (("intermediate_size", "moe_intermediate_size"), ("sconv_kernel_size", "conv_kernel_size"),
                     ("model_max_length", "max_position_embeddings"), ("n_routed_experts", "num_local_experts")):
        t[new] = t.pop(old)
    local = t.pop("local_layer_ids")
    t["layer_types"] = ["hybrid_sliding" if i in local else "hybrid" for i in range(24)]
    loop = t.pop("loop_config")
    t.update(loop_layer_index_start=loop["core_start"], loop_layer_index_end=loop["core_end"],
             loop_num_passes=loop["num_passes"], loop_gate_rank=loop["gate_rank"])
    assert Inkling2Config.from_raw(inkling_raw(t)) == Inkling2Config.from_raw(inkling_raw())


@pytest.mark.parametrize("key", ["hidden_size", "num_hidden_layers", "num_attention_heads", "native_patch_size",
                                 "adapter_merge_size", "posemb_grid_size", "layer_norm_eps", "mlp_ratio"])
def test_inkling_vision_key_missing_is_refused_with_its_name(key):
    vision = copy.deepcopy(INKLING_VISION)
    del vision[key]
    assert key in refusal(inkling_raw(vision=vision))


@pytest.mark.parametrize("key", list(INKLING_MTP) + ["final_logit_softcapping"])
def test_inkling_drafter_key_missing_is_refused_with_its_name(tmp_path, key):
    from seventy.model.inkling2_dspark import Inkling2DraftConfig

    raw = inkling_raw()
    raw["mtp_config"] = copy.deepcopy(INKLING_MTP)
    (tmp_path / "config.json").write_text(json.dumps(raw))
    full = Inkling2DraftConfig.load(tmp_path)
    assert (full.local_layers, full.pass_rows, full.softcap, full.rope_theta) == ((0, 2), 8, 30.0, 1e6)
    raw["mtp_config" if key in INKLING_MTP else "text_config"].pop(key)
    (tmp_path / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match=key):
        Inkling2DraftConfig.load(tmp_path)


EXP_KEYS = ["hc_count", "hc_lowrank", "ple_layer_ids", "ple_embed_dim", "ple_conv_kernel_size", "ngram_size",
            "heads_per_ngram", "ngram_vocab_size_base", "make_ngram_vocab_size_divisible_by", "indexer_n_heads",
            "indexer_kv_heads", "indexer_head_dim", "indexer_budget", "indexer_compress_ratio", "output_gate_type"]


def test_qwen4_exp_keys_are_read():
    e = parse_config(qwen_exp()).text.exp
    assert (e.hc_lowrank, e.ngram_vocab_base, e.ngram_divisor, e.ngram_seed) == (8, 20_000_000, 128, 1234)


@pytest.mark.parametrize("key", EXP_KEYS)
def test_qwen4_exp_key_missing_is_refused_with_its_name(key):
    """Flash-Next and Qwen4 MoE differ in these keys (hc_lowrank 320 / 256, n-gram tables of 20 / 10 million rows,
    divisor 128 / 512): a config without one is refused, not loaded with Flash-Next's value."""
    raw = qwen_exp()
    del raw["text_config"][key]
    with pytest.raises(UnsupportedModel) as info:
        parse_config(raw)
    assert any(key in r for r in info.value.reasons), info.value.reasons


def _m5_meta(vocab_key: int | None = None) -> dict:
    """The metadata keys that m5_params reads (a one-block mistral5 model; uint32 values only)."""
    a = "mistral5."
    meta = {"general.architecture": "mistral5", a + "hybrid_layer_pattern": "*E", a + "dsa.top_k": 4,
            a + "dsa.head_count": 2, a + "dsa.head_dim": 8, a + "embedding_length": 8, a + "attention.key_length": 8,
            a + "feed_forward_length": 16, a + "attention.head_count": 2, a + "attention.head_count_kv": 1,
            a + "attention.layer_norm_rms_epsilon": 0, a + "context_length": 4096, a + "gdp.qk_head_count": 1,
            a + "gdp.v_head_count": 1, a + "gdp.qk_head_dim": 8, a + "gdp.v_head_dim": 8, a + "gdp.conv_kernel": 4,
            a + "expert_count": 4, a + "expert_used_count": 2, a + "expert_feed_forward_length": 16,
            a + "expert_latent_dim": 8, a + "wide_residual.count": 2}
    if vocab_key is not None:
        meta[a + "vocab_size"] = vocab_key
    return meta


def _vocab(n: int, special: dict[str, int]) -> list[str]:
    tokens = [f"<t{i}>" for i in range(n)]
    for token, i in special.items():
        tokens[i] = token
    return tokens


def _projector(folder) -> None:
    c = "clip.vision."
    write_gguf(folder / "mmproj-test.gguf",
               {"clip.projector_type": "pixtral", c + "embedding_length": 16, c + "feed_forward_length": 32,
                c + "block_count": 1, c + "attention.head_count": 2, c + "patch_size": 14, c + "image_size": 1540,
                c + "spatial_merge_size": 2},
               [("v.blk.0.attn_q.weight", (16, 16), "F32", np.zeros((16, 16), np.float32).tobytes())])


def _m5_folder(tmp_path, rows: int, special: dict[str, int], vocab_key: int | None = None):
    folder = tmp_path / "m5"
    folder.mkdir()
    meta = dict(_m5_meta(vocab_key), **{"tokenizer.ggml.tokens": _vocab(rows, special)})
    write_gguf(folder / "nano-test.gguf", meta,
               [("token_embd.weight", (8, rows), "F32", np.zeros((rows, 8), np.float32).tobytes())])
    _projector(folder)
    return folder


def test_gguf_vocabulary_and_image_tokens_come_from_the_model_file(tmp_path):
    """The vocabulary is the token embedding's row count and the image tokens are the ids that the model file's
    vocabulary gives them (here 3, 5 and 7, not Nano's 10, 12 and 13)."""
    from seventy.gguf_nemochonk import params_from_gguf

    folder = _m5_folder(tmp_path, 300, {"[IMG]": 3, "[IMG_BREAK]": 5, "[IMG_END]": 7})
    params = params_from_gguf(folder)
    assert params["vocab_size"] == 300
    v = params["vision_encoder"]
    assert (v["image_token_id"], v["image_break_token_id"], v["image_end_token_id"]) == (3, 5, 7)


def test_gguf_vocabulary_without_an_image_token_is_refused(tmp_path):
    from seventy.gguf_nemochonk import params_from_gguf

    folder = _m5_folder(tmp_path, 300, {"[IMG]": 3, "[IMG_END]": 7})
    with pytest.raises(ValueError, match=r"\[IMG_BREAK\]"):
        params_from_gguf(folder)


def test_gguf_vocab_size_key_that_disagrees_with_the_embedding_is_refused(tmp_path):
    from seventy.gguf_nemochonk import params_from_gguf

    folder = _m5_folder(tmp_path, 300, {"[IMG]": 3, "[IMG_BREAK]": 5, "[IMG_END]": 7}, vocab_key=262144)
    with pytest.raises(ValueError, match="262144"):
        params_from_gguf(folder)


def test_gguf_folder_refusal_reaches_the_model_check(tmp_path):
    """load_config of such a folder is a refusal (UnsupportedModel) that names the missing token."""
    from seventy.config import load_config

    folder = _m5_folder(tmp_path, 300, {"[IMG]": 3, "[IMG_BREAK]": 5})
    with pytest.raises(UnsupportedModel, match=r"\[IMG_END\]"):
        load_config(folder)


def test_string_list_metadata_round_trips(tmp_path):
    from seventy.gguf import GGUFFile, token_ids

    write_gguf(tmp_path / "t.gguf", {"tokenizer.ggml.tokens": ["a", "[IMG]", "b", "[IMG]"]}, [])
    assert list(GGUFFile(tmp_path / "t.gguf").metadata["tokenizer.ggml.tokens"]) == ["a", "[IMG]", "b", "[IMG]"]
    assert token_ids(tmp_path / "t.gguf", ("[IMG]", "[IMG_END]")) == {"[IMG]": 1}
