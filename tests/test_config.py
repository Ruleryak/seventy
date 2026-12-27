import copy
import re

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from seventy.config import UnsupportedModel, load_config, parse_config


def small_config() -> dict:
    return {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "dtype": "bfloat16",
        "image_token_id": 9,
        "text_config": {
            "model_type": "qwen3_5_text",
            "attn_output_gate": True,
            "attention_bias": False,
            "eos_token_id": 2,
            "head_dim": 32,
            "hidden_act": "silu",
            "hidden_size": 64,
            "intermediate_size": 128,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 16,
            "mamba_ssm_dtype": "float32",
            "max_position_embeddings": 4096,
            "num_attention_heads": 4,
            "num_hidden_layers": 4,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [2, 1, 1],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000.0,
                "rope_type": "default",
            },
            "vocab_size": 100,
        },
        "vision_config": {
            "depth": 2,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "in_channels": 3,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "out_hidden_size": 64,
            "num_position_embeddings": 64,
        },
    }


def test_small_config_parses():
    cfg = parse_config(small_config())
    t = cfg.text
    assert t.rotary_dim == 8
    assert t.linear_layers == (0, 1, 2)
    assert t.attention_layers == (3,)
    assert t.conv_dim == 2 * 2 * 16 + 4 * 16
    assert cfg.quant.method == "bf16"
    assert cfg.vision is not None and cfg.vision.depth == 2


def test_generation_config_adds_eos():
    cfg = parse_config(small_config(), generation={"eos_token_id": [2, 7]})
    assert cfg.text.eos_token_ids == (2, 7)


@pytest.mark.parametrize(
    "change, fragment",
    [
        (lambda c: c.update(architectures=["LlamaForCausalLM"]), "architecture"),
        (lambda c: c["text_config"].update(attn_output_gate=False), "output gate"),
        (lambda c: c["text_config"].update(layer_types=["linear_attention"] * 3 + ["sliding"]), "unknown layer"),
        (lambda c: c["text_config"]["rope_parameters"].update(rope_type="longrope"), "rope type"),
        (lambda c: c["text_config"]["rope_parameters"].update(mrope_section=[2, 2, 2]), "mrope_section"),
        (lambda c: c["text_config"]["rope_parameters"].update(mrope_interleaved=False), "interleaved"),
        (lambda c: c["text_config"].update(linear_num_value_heads=3), "multiple"),
        (lambda c: c.update(dtype="float32"), "bfloat16 or float16"),
        (lambda c: c.pop("vision_config"), "vision_config"),
    ],
)
def test_unsupported(change, fragment):
    raw = copy.deepcopy(small_config())
    change(raw)
    with pytest.raises(UnsupportedModel) as info:
        parse_config(raw)
    assert any(fragment in r for r in info.value.reasons), info.value.reasons


def test_all_reasons_reported():
    raw = small_config()
    raw["architectures"] = ["Other"]
    raw["text_config"]["hidden_act"] = "gelu"
    with pytest.raises(UnsupportedModel) as info:
        parse_config(raw)
    assert len(info.value.reasons) == 2


def nvfp4_quant(group_size=16):
    return {
        "quant_method": "compressed-tensors",
        "format": "nvfp4-pack-quantized",
        "config_groups": {
            "group_0": {
                "weights": {
                    "num_bits": 4,
                    "type": "float",
                    "strategy": "tensor_group",
                    "symmetric": True,
                    "group_size": group_size,
                    "scale_dtype": "torch.float8_e4m3fn",
                }
            }
        },
        "ignore": ["lm_head", "re:.*visual.*"],
    }


def test_nvfp4_config():
    raw = small_config()
    raw["quantization_config"] = nvfp4_quant()
    cfg = parse_config(raw)
    assert cfg.quant.method == "nvfp4" and cfg.quant.group_size == 16


def test_nvfp4_wrong_group():
    raw = small_config()
    raw["quantization_config"] = nvfp4_quant(group_size=32)
    with pytest.raises(UnsupportedModel, match="group size 16"):
        parse_config(raw)


def mixed_quant() -> dict:
    """A compressed-tensors mixed-precision config as Unsloth's NVFP4 builds of Qwen3.8 have it: FP8 with one scale
    per output channel on the attention projections, NVFP4 on the MLP, the vision blocks in ignore."""
    fp8 = {"num_bits": 8, "type": "float", "strategy": "channel", "symmetric": True, "dynamic": False,
           "group_size": None}
    nv = nvfp4_quant()["config_groups"]["group_0"]
    return {"quant_method": "compressed-tensors", "format": "mixed-precision", "config_groups": {
        "group_0": {"format": "float-quantized", "targets": ["re:.*self_attn\\.(q|k|v|o)_proj$"], "weights": fp8,
                    "input_activations": {"num_bits": 8, "type": "float", "strategy": "token", "dynamic": True}},
        "group_1": {"format": "nvfp4-pack-quantized", "targets": ["re:.*mlp\\.(gate|up|down)_proj$"], **nv}},
        "ignore": ["model.visual.blocks.0.attn.qkv", "re:^mtp.*"]}


def test_compressed_tensors_mixed_precision_of_fp8_channel_and_nvfp4_groups():
    raw = small_config()
    raw["quantization_config"] = mixed_quant()
    cfg = parse_config(raw)
    assert cfg.quant.method == "nvfp4" and cfg.quant.group_size == 16
    assert cfg.quant.ignore == ("model.visual.blocks.0.attn.qkv", "re:^mtp.*")


@pytest.mark.parametrize("change,reason", [
    (("group_0", "weights", "strategy", "block"), "one scale per output channel"),
    (("group_0", "weights", "strategy", "tensor"), "one scale per output channel"),
    (("group_0", "weights", "type", "int"), "8-bit float weights"),
    (("group_0", "weights", "symmetric", False), "symmetric"),
    (("group_0", "format", None, "int-quantized"), "group_0 (int-quantized) is not supported"),
    (("group_1", "format", None, "pack-quantized"), "group_1 (pack-quantized) is not supported"),
    (("group_1", "weights", "group_size", 32), "group size 16"),
])
def test_compressed_tensors_mixed_precision_refuses_other_groups(change, reason):
    raw = small_config()
    raw["quantization_config"] = q = mixed_quant()
    group, part, key, value = change
    if key is None:
        q["config_groups"][group][part] = value
    else:
        q["config_groups"][group][part] = {**q["config_groups"][group][part], key: value}
    with pytest.raises(UnsupportedModel, match=re.escape(reason)):
        parse_config(raw)


def test_compressed_tensors_mixed_precision_needs_groups():
    raw = small_config()
    raw["quantization_config"] = {**mixed_quant(), "config_groups": {}}
    with pytest.raises(UnsupportedModel, match="no weight groups"):
        parse_config(raw)


@pytest.mark.model
def test_real_model_config(model_path):
    cfg = load_config(model_path)
    t = cfg.text
    assert cfg.quant.method == "nvfp4"
    assert t.num_layers == 64 and len(t.attention_layers) == 16
    assert t.attention_layers[:2] == (3, 7)
    assert t.rotary_dim == 64 and t.mrope_section == (11, 11, 10)
    assert t.conv_dim == 10240
    assert 248044 in t.eos_token_ids


def test_dtype_in_the_text_config_counts():
    raw = small_config()
    del raw["dtype"]
    raw["text_config"]["dtype"] = "bfloat16"
    assert parse_config(raw).quant.method == "bf16"


def test_kernel_problems_name_the_head_sizes():
    from seventy.config import kernel_problems

    problems = kernel_problems(parse_config(small_config()))
    assert any("attention head size 32" in p for p in problems)
    assert any("Gated DeltaNet head sizes 16/16" in p for p in problems)
    raw = small_config()
    raw["text_config"].update(head_dim=256, linear_key_head_dim=128, linear_value_head_dim=128,
                              rope_parameters=dict(raw["text_config"]["rope_parameters"], mrope_section=[11, 11, 10]))
    assert kernel_problems(parse_config(raw)) == []


def test_gguf_folder_ignores_the_quantization_config(tmp_path):
    """A GGUF folder takes config.json from the Hugging Face model: its quantization_config describes that model's
    files, not the GGUF files, and does not count. In a safetensors folder it does."""
    import json

    from test_gguf import write_gguf

    raw = small_config()
    raw["quantization_config"] = nvfp4_quant()
    (tmp_path / "config.json").write_text(json.dumps(raw))
    write_gguf(tmp_path / "m.gguf", {"general.architecture": "qwen35"}, [])
    assert load_config(tmp_path).quant.method == "bf16"
    (tmp_path / "model.safetensors").write_bytes(b"")
    assert load_config(tmp_path).quant.method == "nvfp4"


def test_load_config_without_config_json_raises_unsupported_model(tmp_path, capsys):
    from seventy.__main__ import main
    from seventy.config import UnsupportedModel

    with pytest.raises(UnsupportedModel) as e:
        load_config(tmp_path)
    assert any("no config.json" in r for r in e.value.reasons)

    from test_gguf import write_gguf

    write_gguf(tmp_path / "model.gguf", {"general.architecture": "qwen35"}, [])
    with pytest.raises(UnsupportedModel) as e:
        load_config(tmp_path)
    assert any("GGUF folder" in r and "config.json" in r for r in e.value.reasons)

    assert main(["check-model", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "seventy cannot serve this model:" in out and "no config.json" in out


def test_mtp_tokens_default_per_architecture():
    """Qwen4 MoE models and Mistral 5 Nano draft 3 tokens per step with their MTP layer by default, Inkling 2 Mini 2
    with its DSpark drafter, the others 4."""
    from seventy.config import mtp_tokens_default
    from seventy.families import nemochonk

    assert mtp_tokens_default("Qwen4MoeForConditionalGeneration") == 3
    assert mtp_tokens_default("Qwen4MoeForCausalLM") == 3
    assert mtp_tokens_default("Qwen4ExpForConditionalGeneration") == 4
    assert mtp_tokens_default("Qwen3_5MoeForConditionalGeneration") == 4
    assert mtp_tokens_default(nemochonk.ARCHITECTURE) == 3
    assert mtp_tokens_default("Inkling2LoopForConditionalGeneration") == 2


def test_mtp_input_norm_per_architecture(qwen4_path, flash_next_path):
    """The MTP layer of Qwen4 MoE models takes one norm over all its input streams; Flash-Next one per stream."""
    assert load_config(qwen4_path).text.exp.mtp_full_norm
    assert not load_config(flash_next_path).text.exp.mtp_full_norm


def test_an_awq_checkpoint_is_refused_with_the_formats_that_seventy_reads():
    """An AWQ checkpoint (openbmb/MiniCPM5-15B-A2.5B-GPTQ: quant_method awq, version gemm) is refused, and the reason
    names the formats that seventy reads, GGUF files among them."""
    from seventy.config import _parse_quant

    reasons: list[str] = []
    quant = _parse_quant({"quant_method": "awq", "format": "gemm", "bits": 4, "group_size": 128}, "float16", reasons)
    assert quant.method == "unsupported"
    assert reasons[0].startswith("quantization awq (gemm) is not supported") and "GGUF" in reasons[0]


def test_packed_integer_weights_are_refused_whatever_the_config_says(tmp_path):
    """GPTQ, AWQ and AutoRound weights (qweight, qzeros, g_idx, also with a prefix as in Inkling's w13_qweight) and
    compressed-tensors INT weights (weight_shape, weight_zero_point) are refused from the index names. Some builds
    keep a config.json that names another format (Pentium95/Inkling-2-Mini-W4A16-g128-gptq says ModelOpt NVFP4).
    NVFP4, FP8 and BF16 names pass."""
    import json

    from seventy.config import folder_packed_integer_reason, packed_integer_reason

    for name in ("model.layers.0.self_attn.q_proj.qweight", "model.layers.0.mlp.down_proj.qzeros",
                 "model.layers.0.mlp.down_proj.g_idx", "model.llm.layers.0.mlp.experts.w13_qweight",
                 "layers.0.attention.wk.weight_shape", "model.layers.0.mlp.gate_proj.weight_zero_point"):
        reason = packed_integer_reason(["model.embed_tokens.weight", name])
        assert reason is not None and name in reason and "GGUF" in reason
    expert = "model.layers.0.mlp.experts.0.down_proj"
    plain = [f"{expert}.weight_packed", f"{expert}.weight_scale", f"{expert}.weight_global_scale",
             "model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.q_proj.weight_scale_2",
             "model.layers.0.self_attn.q_proj.input_scale"]
    assert packed_integer_reason(plain) is None
    (tmp_path / "config.json").write_text(json.dumps(small_config()))
    load_config(tmp_path)
    index = {"weight_map": {"model.language_model.layers.0.mlp.down_proj.qweight": "model-00001.safetensors"}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    assert "qweight" in folder_packed_integer_reason(tmp_path)
    with pytest.raises(UnsupportedModel) as e:
        load_config(tmp_path)
    assert "packed integers" in e.value.reasons[0]


@pytest.mark.model
def test_a_nano_params_json_with_a_quantization_config_is_refused():
    """A Mistral 5 Nano build in Mistral's format whose params.json adds a quantization_config (AutoRound INT4 of
    urakozz/NemoChonk-Nano-95B-A7B-Preview-W4A16-g64-AutoRound) is refused with the formats that seventy reads."""
    import json
    from pathlib import Path

    from huggingface_hub import snapshot_download

    from seventy.families.nemochonk import parse_params

    try:
        snap = Path(snapshot_download("mistralai/NemoChonk-Nano-95B-A7B-Preview", local_files_only=True))
    except LocalEntryNotFoundError:
        pytest.skip("the Nano checkpoint is not in the Hugging Face cache")
    params = json.loads((snap / "params.json").read_text())
    problems: list[str] = []
    parse_params(params, problems)
    assert not problems
    params["quantization_config"] = {"quant_method": "auto-round", "bits": 4, "group_size": 64}
    parse_params(params, problems)
    assert problems and problems[0].startswith("quantization auto-round is not supported") and "GGUF" in problems[0]


def test_a_quantized_drafter_is_refused(tmp_path):
    """A drafter with a quantization_config (urakozz/Inkling-2-Mini-DFlash2-W4A16-g64-AutoRound) is refused in the
    panel's check and for --draft-model: seventy reads drafters with BF16 or FP16 weights."""
    import json

    from seventy.memory import drafter_problems, drafter_quant_problem
    from seventy.panel import models

    raw = {"architectures": ["DFlash2DraftModel"], "dflash_config": {"block_size": 8}}
    assert drafter_quant_problem(raw) is None and models.classify(raw, "d", "d", 5, False).ok
    raw["quantization_config"] = {"quant_method": "auto-round", "bits": 4}
    info = models.classify(raw, "d", "d", 5, False)
    assert info.kind == "drafter" and not info.ok and "quantized (auto-round)" in info.reasons[0]
    assert drafter_quant_problem(raw) == info.reasons[0]
    (tmp_path / "config.json").write_text(json.dumps(raw))
    assert info.reasons[0] in drafter_problems(parse_config(small_config()), tmp_path)
