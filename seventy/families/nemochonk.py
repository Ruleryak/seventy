"""Mistral 5 Nano (NemoChonk, mistralai/NemoChonk-Nano-95B-A7B-Preview): the configuration of its Mistral-format
checkpoint (params.json, consolidated-*.safetensors, tekken.json; there is no config.json).

The text model is a hybrid of 40 blocks in the order of params.json's hybrid_layer_pattern: a mixer (M: Gated
DeltaProduct, *: sparse attention with a lightning indexer) and an optional FFN (-: dense squared-ReLU MLP, E: latent
mixture of experts) per block, on three residual streams. docs/DESIGN.md (Mistral 5 Nano) describes it.

The mapping of params.json follows Mistral's vLLM fork (Apache-2.0), vllm/transformers_utils/configs/mistral.py
(_remap_mistral_large5_args) and vllm/models/mistral/common/layer_pattern.py.
"""

from __future__ import annotations

import functools
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from ..folder_cache import per_folder_state
from . import (ACTIVATION, CUBLAS_WORKSPACE, VISION_CHUNK, CacheLayout, Family, KVSpec, LayerCache, StateSpec,
               allocation_bytes, all_reduce_bytes)

NAME = "nemochonk"
ARCHITECTURE = "NemoChonkForCausalLM"
"""The architecture name that seventy gives a NemoChonk params.json (the Mistral format has none)."""

MIXER_KINDS = {"M": "linear_attention", "*": "indexed_attention"}
FFN_KINDS = {"-": "dense", "E": "moe"}
SHARING_MODES = ("full", "shared", "off")


@dataclass(frozen=True)
class NanoBlock:
    """One block: its mixer ("M" or "*"), its FFN ("-", "E" or ""), the sublayer index whose tensors hold the mixer
    (and the MoE of an "E" block), the sublayer index whose tensors hold the FFN (the mixer's for "E", the "-"
    sublayer's own for "-"; None without an FFN), and for an attention block its indexer mode (dsa.sharing: "full"
    runs its own indexer, "shared" uses the last indexer's selection, "off" attends to all tokens)."""

    mixer: str
    ffn: str
    mixer_sublayer: int
    ffn_sublayer: int | None
    sharing: str = "full"

    @property
    def kind(self) -> str:
        """The layer type of the mixer: linear_attention or indexed_attention."""
        return MIXER_KINDS[self.mixer]


@dataclass(frozen=True)
class NanoDSA:
    """Sparse attention: the lightning indexer (heads x head_dim, LayerNorm eps) picks the top tokens."""

    top: int
    heads: int
    head_dim: int
    norm_eps: float
    fp8_indexer: bool
    fp8_kv_cache: bool


@dataclass(frozen=True)
class NanoConfig:
    """What NemoChonk adds to the shared TextConfig fields (TextConfig.family_config)."""

    pattern: str
    blocks: tuple[NanoBlock, ...]
    streams: int
    max_forget: float
    clamp: float
    dense_hidden: int
    gdp_heads: int
    gdp_k_dim: int
    gdp_v_dim: int
    gdp_conv: int
    householder: int
    decay_lower_bound: float | None
    dsa: NanoDSA
    num_experts: int
    experts_per_token: int
    latent_dim: int
    expert_hidden: int
    shared_experts: int
    routed_scale: float
    router_bias: bool
    bias_on_logits: bool
    mtp_layers: int
    mtp_depth: int
    mtp_shortcut: bool
    mtp_dsa: NanoDSA | None
    logits_fp32: bool
    fp8_block: int
    image_token_id: int | None = None

    def block_kinds(self) -> tuple[str, ...]:
        """The layer type of each block (TextConfig.layer_types)."""
        return tuple(b.kind for b in self.blocks)


def parse_blocks(pattern: str, sharing: list[str] | None, problems: list[str]) -> tuple[NanoBlock, ...]:
    """The blocks of a hybrid_layer_pattern: each mixer with the FFN character right after it. sharing: dsa.sharing
    per sublayer (one value repeats over all sublayers), or None (every attention block runs its own indexer)."""
    if sharing is not None:
        if len(sharing) == 1:
            sharing = sharing * len(pattern)
        elif len(sharing) != len(pattern):
            problems.append(f"dsa.sharing has {len(sharing)} values for {len(pattern)} sublayers")
            sharing = None
    blocks: list[NanoBlock] = []
    for position, symbol in enumerate(pattern):
        if symbol in MIXER_KINDS:
            mode = sharing[position] if sharing is not None else "full"
            if symbol == "*" and mode not in SHARING_MODES:
                problems.append(f"dsa.sharing value {mode!r} at sublayer {position} is not one of {SHARING_MODES}")
            blocks.append(NanoBlock(symbol, "", position, None, mode if symbol == "*" else "off"))
        elif symbol in FFN_KINDS and blocks and not blocks[-1].ffn:
            last = blocks[-1]
            holder = last.mixer_sublayer if symbol == "E" else position
            blocks[-1] = NanoBlock(last.mixer, symbol, last.mixer_sublayer, holder, last.sharing)
        else:
            problems.append(f"unexpected {symbol!r} at sublayer {position} of hybrid_layer_pattern: a block is a "
                            f"mixer (M or *) and at most one FFN (- or E)")
    if blocks and blocks[0].mixer == "*" and blocks[0].sharing == "shared":
        problems.append("the first attention block shares an indexer that no earlier block has")
    return tuple(blocks)


def _dsa(raw: dict, problems: list[str], where: str) -> NanoDSA:
    for key, want in (("rope_head_dim", 0), ("ssmax_scaling", False)):
        if raw.get(key, want) not in (want, None):
            problems.append(f"{where}.{key} = {raw.get(key)!r} is not supported (only {want!r})")
    return NanoDSA(top=int(raw["topk"]), heads=int(raw["n_heads"]), head_dim=int(raw["head_dim"]),
                   norm_eps=float(raw.get("norm_eps") or 1e-6), fp8_indexer=bool(raw.get("fp8_indexer", True)),
                   fp8_kv_cache=bool(raw.get("fp8_kv_cache", False)))


def is_nemochonk_params(params: dict) -> bool:
    """Whether a params.json is of a NemoChonk model (a hybrid pattern with Gated DeltaProduct mixers)."""
    return bool(params.get("hybrid_layer_pattern")) and bool(params.get("gdp"))


def read_params(path: str | Path) -> dict | None:
    """params.json of a checkpoint folder when it describes a NemoChonk model, else None."""
    file = Path(path) / "params.json"
    if not file.is_file():
        return None
    params = json.loads(file.read_text())
    return params if is_nemochonk_params(params) else None


def parse_params(params: dict, problems: list[str]) -> NanoConfig | None:
    """The NanoConfig of a params.json. Appends every unsupported setting to problems (and returns None when a
    required section is missing)."""
    required = ("dim", "n_layers", "n_heads", "n_kv_heads", "head_dim", "hidden_dim", "norm_eps", "vocab_size",
                "hybrid_layer_pattern", "gdp", "moe", "residual")
    missing = [key for key in required if key not in params]
    if missing:
        problems.append(f"params.json has no {', '.join(missing)}")
        return None
    pattern = params["hybrid_layer_pattern"]
    if len(pattern) != params["n_layers"]:
        problems.append(f"hybrid_layer_pattern has {len(pattern)} sublayers, n_layers is {params['n_layers']}")
    for key, want in (("layer_naming_convention", "megatron"), ("ffn_type", "squared_relu"), ("nope", "nope")):
        if params.get(key) != want:
            problems.append(f"{key} = {params.get(key)!r} is not supported (only {want!r})")
    for key in ("ragged_attention", "softmax_tanh_gating", "llama_4_scaling", "yarn", "kv_sharing", "q_lora_rank",
                "kv_lora_rank"):
        if params.get(key) is not None:
            problems.append(f"{key} = {params[key]!r} is not supported")
    for key in ("ssmax_scaling", "lerope"):
        if params.get(key):
            problems.append(f"{key} is not supported")
    gdp = params["gdp"]
    decay = gdp.get("decay") or {"activation": "softplus", "lower_bound": gdp.get("decay_lower_bound")}
    if gdp.get("n_qk_heads") != gdp.get("n_v_heads"):
        problems.append(f"GDP with {gdp.get('n_qk_heads')} key heads and {gdp.get('n_v_heads')} value heads is not "
                        f"supported (only equal counts)")
    if gdp.get("output_gate") != "mamba2" or decay.get("activation") != "softplus":
        problems.append(f"GDP output gate {gdp.get('output_gate')!r} with {decay.get('activation')!r} decay is not "
                        f"supported (only mamba2 and softplus)")
    moe = params["moe"]
    if not moe.get("shortcut_moe_pos1", False) or not moe.get("expert_latent_rms_norm", False):
        problems.append("only the latent MoE with its RMS norm and the shortcut at position 1 is supported")
    if moe.get("renorm_strategy", "NORMALIZED_SIGMOID") != "NORMALIZED_SIGMOID":
        problems.append(f"MoE routing {moe.get('renorm_strategy')!r} is not supported (only NORMALIZED_SIGMOID)")
    if moe.get("num_expert_groups", 1) != 1 or moe.get("route_every_n", 1) != 1:
        problems.append("grouped expert routing and MoE on every n-th layer are not supported")
    if moe.get("router_bias_space", "score") not in ("score", "logit"):
        problems.append(f"router_bias_space {moe.get('router_bias_space')!r} is not supported")
    if moe.get("num_shared_experts", 1) != 1:
        problems.append(f"{moe.get('num_shared_experts')} shared experts are not supported (only 1)")
    wide = (params["residual"] or {}).get("wide_residual")
    if not wide or (params["residual"] or {}).get("residual_discount") is not None or wide.get("wide_embedding"):
        problems.append("only the wide residual (several streams, no discount, no wide embedding) is supported")
        wide = wide or {"num_residuals": 1, "retention": {"max_forget": 0.0}}
    dsa_raw = params.get("dsa") or {}
    if not dsa_raw.get("topk"):
        problems.append("attention without the DSA indexer (dsa.topk) is not supported")
        return None
    sharing = dsa_raw.get("sharing")
    blocks = parse_blocks(pattern, sharing.split(",") if sharing else None, problems)
    if any(b.mixer == "*" and b.sharing != "full" for b in blocks):
        problems.append("attention blocks without their own indexer (dsa.sharing shared or off) are not supported yet")
    if params["n_kv_heads"] != 1:
        problems.append(f"{params['n_kv_heads']} KV heads are not supported (the sparse attention is MQA: 1)")
    quant = params.get("quantization") or {}
    if quant and (quant.get("qformat_weight") != "fp8_e4m3" or quant.get("qscheme_weight") != "BLOCK"
                  or quant.get("block_size_out") != 1 or not quant.get("use_ue8m0_for_qscales")):
        problems.append(f"quantization {quant} is not supported (only FP8 E4M3 in blocks of 1 x n with UE8M0 scales)")
    extra = params.get("quantization_config")
    if extra:
        from ..config import unsupported_quant_reason

        problems.append(unsupported_quant_reason(extra.get("quant_method"), extra.get("format")))
    mtp = params.get("mtp") or {}
    mtp_dsa = None
    if mtp:
        if mtp.get("n_layers") != 1 or not mtp.get("is_moe") or mtp.get("norm_strategy") != "megatron":
            problems.append("only an MTP of one MoE layer with megatron norms is supported")
        if mtp.get("dspark") is not None:
            problems.append("a DSpark MTP block is not supported")
        mtp_dsa = _dsa(mtp.get("dsa") or dsa_raw, problems, "mtp.dsa")
    vision = params.get("vision_encoder") or {}
    return NanoConfig(
        pattern=pattern,
        blocks=blocks,
        streams=int(wide["num_residuals"]),
        max_forget=float(wide["retention"]["max_forget"]),
        clamp=float(params.get("squared_relu_tanh_clamp_scale") or 0.0),
        dense_hidden=int(params["hidden_dim"]),
        gdp_heads=int(gdp["n_qk_heads"]),
        gdp_k_dim=int(gdp["qk_head_dim"]),
        gdp_v_dim=int(gdp["v_head_dim"]),
        gdp_conv=int(gdp["conv_kernel_size"]),
        householder=int(gdp["num_householder"]),
        decay_lower_bound=decay.get("lower_bound"),
        dsa=_dsa(dsa_raw, problems, "dsa"),
        num_experts=int(moe["num_experts"]),
        experts_per_token=int(moe["num_experts_per_tok"]),
        latent_dim=int(moe["expert_latent_dim"]),
        expert_hidden=int(moe["expert_hidden_dim"]),
        shared_experts=int(moe.get("num_shared_experts", 1)),
        routed_scale=float(moe.get("routed_scale", 1.0)),
        router_bias=bool(moe.get("use_load_balancing_bias", True)),
        bias_on_logits=moe.get("router_bias_space", "score") == "logit",
        mtp_layers=int(mtp.get("n_layers", 0)) if mtp else 0,
        mtp_depth=int(mtp.get("depth", 0)) if mtp else 0,
        mtp_shortcut=bool(mtp.get("shortcut_moe", False)) if mtp else False,
        mtp_dsa=mtp_dsa,
        logits_fp32=bool(params.get("unemb_logits_in_fp32", False)),
        fp8_block=int(quant.get("block_size_in", 0)) if quant else 0,
        image_token_id=vision.get("image_token_id"),
    )


def vision_config(params: dict):
    """The config.VisionConfig of the vision_encoder of a params.json dictionary (a Pixtral tower with the 2 x 2 patch
    merger, the projector norm and an adapter without biases), or None when there is none or it is of another kind
    (the model then takes text only)."""
    from ..config import VisionConfig

    v = params.get("vision_encoder") or {}
    supported = (v.get("mm_projector_id") == "patch_merge" and v.get("add_pre_mm_projector_layer_norm")
                 and not v.get("adapter_bias", True) and int(v.get("num_channels", 3)) == 3
                 and v.get("image_break_token_id") is not None)
    if not v or not supported:
        return None
    return VisionConfig(
        depth=int(v["num_hidden_layers"]), hidden_size=int(v["hidden_size"]),
        intermediate_size=int(v["intermediate_size"]), num_heads=int(v["num_attention_heads"]), in_channels=3,
        patch_size=int(v["patch_size"]), temporal_patch_size=1, spatial_merge_size=int(v.get("spatial_merge_size", 1)),
        out_hidden_size=int(params["dim"]), num_position_embeddings=0, hidden_act="silu",
        rope_theta=float(v.get("rope_theta", 10000.0)), norm_eps=float(params["norm_eps"]),
        max_image_size=int(v.get("max_image_size") or v["image_size"]),
        break_token_id=int(v["image_break_token_id"]), end_token_id=v.get("image_end_token_id"))


TEKKEN_TAIL = 1 << 16
"""Bytes at the end of tekken.json where Mistral's exporter writes model_settings_builder (after the vocabulary)."""


def tekken_settings(path: str | Path) -> dict:
    """The model settings of a folder's tekken.json (its model_settings_builder: reasoning_effort, json_schema), from
    the end of the file; {} without the file or without the settings. A tekken.json that cannot be read raises
    ValueError with the reason (its settings are not dropped without a message)."""
    file = Path(path) / "tekken.json"
    if not file.is_file():
        return {}
    try:
        st = file.stat()
        return _tekken_settings(str(file), st.st_size, st.st_mtime_ns)
    except (OSError, ValueError) as e:
        raise ValueError(f"{file} cannot be read: {e}") from None


@functools.lru_cache(maxsize=16)
def _tekken_settings(file: str, size: int, mtime: int) -> dict:
    """tekken_settings of one version of a tekken.json (path, size and time of change): the tail of the file, else
    the whole file."""
    key = '"model_settings_builder"'
    with open(file, "rb") as f:
        f.seek(max(0, size - TEKKEN_TAIL))
        tail = f.read().decode("utf-8", errors="replace")
    at = tail.rfind(key)
    if at >= 0:
        start = tail.find(":", at + len(key)) + 1
        while 0 < start < len(tail) and tail[start].isspace():
            start += 1
        try:
            value = json.JSONDecoder().raw_decode(tail, start)[0]
            return value if isinstance(value, dict) else {}
        except ValueError:
            pass
    value = json.loads(Path(file).read_text()).get("model_settings_builder")
    return value if isinstance(value, dict) else {}


def _eos_ids(path: Path | None) -> tuple[int, ...]:
    """The end-of-sequence token of tekken.json (its special token "</s>"), else 2 (Mistral's tekken default)."""
    if path is not None and (Path(path) / "tekken.json").is_file():
        st = (Path(path) / "tekken.json").stat()
        return _tekken_eos(str(Path(path) / "tekken.json"), st.st_size, st.st_mtime_ns)
    return (2,)


@functools.lru_cache(maxsize=16)
def _tekken_eos(file: str, size: int, mtime: int) -> tuple[int, ...]:
    """_eos_ids of one version of a tekken.json (path, size and time of change): the file has 33 MB of vocabulary,
    and the control panel reads the configuration at each scan."""
    for entry in json.loads(Path(file).read_text()).get("special_tokens") or []:
        if entry.get("token_str") == "</s>":
            return (int(entry["rank"]),)
    return (2,)


class NemoChonkFamily(Family):
    """The nemochonk family: Mistral 5 Nano (module docstring)."""

    name = NAME
    title = "Mistral 5 Nano"
    vision_prefixes = ("vision_encoder.", "vision_language_adapter.", "patch_merger.", "pre_mm_projector_norm.")
    vision_whole = ("vision_encoder.patch_conv.", "vision_encoder.ln_pre.", "vision_language_adapter.", "patch_merger.",
                    "pre_mm_projector_norm.", "v.patch_embd.", "v.pre_ln.", "v.token_embd.", "mm.")
    """Family.vision_whole: the patch convolution, the merger, the adapter and the norms (model.pixtral.PixtralTower;
    the projector file's names: gguf_nemochonk.VISION_TOP); the encoder blocks split over the GPUs."""
    architectures = (ARCHITECTURE,)
    gguf_architectures = {"nemochonk": ARCHITECTURE, "mistral5": ARCHITECTURE}
    mtp_tokens = 3
    sampling_defaults = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}
    """The sampling of the model card."""
    prefill_banks = False
    """The latent MoE reads its offloaded experts from host memory in prefill too (no PrefillStage banks)."""
    expert_pool = 16
    """16 expert cache slots per layer and GPU (8 by default): top 10 of 512 experts. The official checkpoint, decode at
    1 / 4 / 8 streams, 8 -> 16 slots: 3 GPUs with --expert-offload 0.25 70.2 / 93.8 / 111.0 -> 81.5 / 125.5 / 151.6
    tok/s, with 0.5 46.8 / 57.7 / 66.6 -> 55.4 / 67.4 / 76.5 (the same tokens and log probabilities); 2 GPUs with 0.25
    63.1 / 90.5 / 108.2 -> 71.4 / 110.6 / 134.2, prefill of 32K / 128K tokens 9.84 / 34.61 -> 8.92 / 29.26 s; 1 GPU
    with 0.8 18.1 / 18.1 / 20.8 -> 20.9 / 19.9 / 22.0, prefill 38.28 / 144.22 -> 37.70 / 135.23 s (the same greedy
    replies). GGUF builds on 1 GPU, 8 -> 16 slots: unsloth's UD-IQ2_XXS with 0.5 45.3 / 51.9 / 60.3 -> 50.9 / 59.6 /
    66.1 tok/s, Q4_K_M with 0.8 16.4 / 15.4 / 17.6 -> 19.2 / 16.8 / 18.7; 16 slots also decode faster after 32K and
    128K prompts and fill a 128K prompt 7 % faster (the same greedy tokens). The slots come out of the experts that
    stay on the GPU: the same GPU memory."""
    cpu_experts = True
    """The latent MoE computes its experts in host memory on the CPU in decode steps (--expert-compute cpu)."""
    cpu_expert_pool = True
    """With --expert-compute cpu the GPU share of the latent MoE's experts is a GPU expert pool (the GPU expert cache;
    GGUF builds and Mistral's MXFP4 checkpoint), on with --expert-cache auto."""
    cpu_expert_pool_default = True
    cpu_expert_pool_nvfp4 = True
    cpu_expert_pool_nvfp4_default = True
    """Family.cpu_expert_pool_nvfp4_default: Mistral's MXFP4 checkpoint, 1 V100, --dense-q8 --expert-offload 0.6
    --expert-compute cpu, without and with the pool: prompts of 2K / 32K / 128K / 240K tokens 585.6 / 858.5 / 853.5
    / 844 -> 706.5 / 1155.8 / 1187.6 / 958 tok/s, decode of one stream 27.9 / 27.0 / 26.3 / 26.5 -> 49.2 / 55.5 /
    55.2 / 54.2 tok/s (prompt steps read the pool's experts from their slots: the latent MoE has no prefill stage);
    host memory 26.8 -> 44.6 GiB (the copies of the slot experts)."""
    expert_disk = True
    disk_mxfp4 = True
    disk_refused_types = ("F32", "BF16")
    """F16 experts stay F16 in the latent MoE (the disk tier reads them as stored); F32 and BF16 experts load as FP16
    values. MXFP4 experts load as GEMM tiles of their NVFP4 form, which the disk tier makes from the blocks as it
    reads them (or stay MXFP4 blocks: rows without an NVFP4 form, --expert-compute cpu)."""
    mtp_prefixes = ("mtp_layers.", "mtp_linear.", "mtp_norm")
    """The MTP layer of Mistral's checkpoint (model.nemochonk_mtp)."""
    dense_q8_keep = (r"^tok_embeddings\.weight$", r"(?:^|\.)gate\.weight$")
    """--dense-q8 (memory.dense_q8_change) leaves the embeddings and the MoE routers (FP16 copies outside the Linear
    layers) in their form; the output head goes to FP8 blocks, which the term counts as Q8_0 blocks (it frees a little
    less than the engine). Mistral's checkpoint with its MTP layer, the dense weights as FP16 copies of the masters
    (starts of 2026-12-26): weights and MTP drafter 1,408,396,288 B less on each of 3 GPUs (the term: 1,377,361,920 B)
    and 1,072,744,448 B less on each of 4 (the term: 1,055,692,800 B)."""
    gguf_fp16_names = ("ffn_latent_", "moe_down_proj", "moe_up_proj")
    """The latent projections of the routed experts (llama.cpp's ffn_latent_down / ffn_latent_up, DwarfStar's
    moe_down_proj / moe_up_proj): latent_moe.LatentMoE keeps them in FP16 (unsloth's UD-IQ2_XXS stores them in Q8_0:
    0.12 GB more on the GPU, measured)."""

    def row_invariant_gap(self, cfg, kv_dtype: str) -> str | None:
        """None: Mistral 5 Nano with an INT8 or FP16 KV cache. The FP8 block GEMM in the configuration of 8 rows, the
        GDP decode kernel with a fixed split count and the DSA attention in fixed parts of SPLIT_POSITIONS selected
        positions per row (INT8 and FP16 caches, ops.dsa.attention) give each row the same bits (token identity across
        step choices and batches at 1 and 4 streams on 4 GPUs with the MTP layer)."""
        return None

    def folder_config(self, path: Path) -> dict | None:
        """{"architectures": [ARCHITECTURE], "params": params} for a folder with a NemoChonk params.json, or for a
        GGUF folder of llama.cpp's nemochonk architecture (the params from its metadata,
        seventy.gguf_nemochonk.params_from_gguf)."""
        params = read_params(path)
        if params is None:
            from ..config import is_gguf_folder

            if is_gguf_folder(path):
                from ..config import UnsupportedModel
                from ..gguf_nemochonk import params_from_gguf

                try:
                    params = params_from_gguf(path)
                except ValueError as e:
                    raise UnsupportedModel([str(e)]) from None
        return None if params is None else {"architectures": [ARCHITECTURE], "params": params}

    def gguf_checkpoint(self, path: Path):
        """The reader of a nemochonk GGUF folder under the consolidated names (seventy.gguf_nemochonk)."""
        from ..gguf_nemochonk import NemoChonkGGUF

        return NemoChonkGGUF(path)

    def parse(self, raw, path, generation, yarn_factor):
        """The ModelConfig of a NemoChonk params.json: the blocks are the layers of TextConfig (layer_types
        linear_attention for GDP blocks, indexed_attention for sparse-attention blocks), NanoConfig the rest."""
        from ..config import ModelConfig, QuantConfig, TextConfig, UnsupportedModel

        problems: list[str] = []
        params = raw.get("params") or {}
        nano = parse_params(params, problems)
        if yarn_factor:
            problems.append("YaRN does not apply: the model has no rotary positions (its context is 1M tokens)")
        if nano is None or problems:
            raise UnsupportedModel(problems or ["params.json is not a NemoChonk model"])
        vision = vision_config(params)
        if vision is not None and path is not None:
            from ..config import is_gguf_folder
            from ..gguf_nemochonk import vision_params

            if is_gguf_folder(path) and vision_params(path, None) is None:
                vision = None
        text = TextConfig(
            hidden_size=int(params["dim"]),
            intermediate_size=nano.dense_hidden,
            num_layers=len(nano.blocks),
            layer_types=nano.block_kinds(),
            vocab_size=int(params["vocab_size"]),
            rms_norm_eps=float(params["norm_eps"]),
            num_heads=int(params["n_heads"]),
            num_kv_heads=int(params["n_kv_heads"]),
            head_dim=int(params["head_dim"]),
            max_position_embeddings=int(params.get("max_position_embeddings") or params.get("max_seq_len") or 0),
            tie_word_embeddings=bool(params.get("tied_embeddings", False)),
            eos_token_ids=_eos_ids(path),
            num_experts=nano.num_experts,
            experts_per_token=nano.experts_per_token,
            moe_intermediate_size=nano.expert_hidden,
            shared_expert_intermediate_size=nano.expert_hidden * nano.shared_experts,
            norm_topk_prob=True,
            family=NAME,
            family_config=nano,
        )
        return ModelConfig(path=Path(path) if path is not None else None, architecture=ARCHITECTURE, text=text,
                           vision=vision, quant=QuantConfig(method="mxfp4", block=nano.fp8_block),
                           image_token_id=nano.image_token_id, video_token_id=None, vision_start_token_id=None,
                           vision_end_token_id=None)

    def kernel_problems(self, cfg) -> list[str]:
        """The head sizes that the Nano kernels take: attention 256, GDP keys 128 and values 64, indexer 128."""
        nano, t, out = cfg.text.family_config, cfg.text, []
        if t.head_dim != 256:
            out.append(f"attention head size {t.head_dim} is not supported (the kernels need 256)")
        if (nano.gdp_k_dim, nano.gdp_v_dim) != (128, 64):
            out.append(f"GDP heads of {nano.gdp_k_dim} x {nano.gdp_v_dim} are not supported (the kernels need "
                       f"128 x 64)")
        if nano.dsa.head_dim != 128:
            out.append(f"indexer head size {nano.dsa.head_dim} is not supported (the kernels need 128)")
        return out

    def text_model(self, cfg) -> type:
        """NemoChonkTextModel."""
        from ..model.nemochonk import NemoChonkTextModel

        return NemoChonkTextModel

    def cache_layout(self, text, tp=1, rank=None, extra_attention_layers=(), kv_split=1, device_type="cuda"):
        """Per GDP block the delta-rule state ("gdp", FP32 [heads, value 64, key 128] of this rank's heads) and the
        convolution inputs ("gdp_conv", [channels, kernel - 1]); per sparse-attention block and the MTP layer the
        K/V cache of the one KV head ("mqa", replicated on every rank) and the indexer keys: on a GPU E4M3 bytes
        ("index", uint8 [128]) with one FP32 power-of-two scale per token ("index_scale"), as the reference's FP8
        indexer (csrc/dsa.cu); on the CPU the keys in the activation dtype ("index")."""
        from ..split import balanced

        nano = text.family_config
        if rank is None:
            heads = max(b - a for a, b in (balanced(nano.gdp_heads, tp, r) for r in range(tp)))
        else:
            a, b = balanced(nano.gdp_heads, tp, rank)
            heads = b - a
        channels = heads * (nano.gdp_k_dim + nano.householder * (nano.gdp_k_dim + nano.gdp_v_dim))
        cuda = device_type == "cuda"

        def attention_caches(dsa) -> tuple:
            index = KVSpec("index", 0, dsa.head_dim, values=False, dtype="uint8" if cuda else ACTIVATION)
            scale = (KVSpec("index_scale", 0, 1, values=False, dtype="float32"),) if cuda else ()
            return (KVSpec("mqa", text.num_kv_heads, text.head_dim), index) + scale

        layers = []
        for i, kind in enumerate(text.layer_types):
            if kind == "linear_attention":
                layers.append(LayerCache(i, states=(
                    StateSpec("gdp_conv", (channels, nano.gdp_conv - 1), ACTIVATION, "window"),
                    StateSpec("gdp", (heads, nano.gdp_v_dim, nano.gdp_k_dim), "float32", "recurrent"))))
            else:
                layers.append(LayerCache(i, kv=attention_caches(nano.dsa)))
        for i in extra_attention_layers:
            layers.append(LayerCache(i, kv=attention_caches(nano.mtp_dsa or nano.dsa)))
        return CacheLayout(tuple(layers))

    def layer_kind(self, cfg, index: int) -> str:
        """The block's mixer and FFN: gdp, gdp+dense, gdp+moe or dsa+moe."""
        block = cfg.text.family_config.blocks[index]
        mixer = "gdp" if block.mixer == "M" else "dsa"
        return mixer + {"": "", "-": "+dense", "E": "+moe"}[block.ffn]

    def names_have_mtp(self, names) -> bool:
        """Whether the names hold the MTP layer (mtp_layers.0.*)."""
        return any(n.startswith("mtp_layers.") for n in names)

    def mtp_drafter(self, model_path, model, device, dtype, par, tokens):
        """NanoMtpDrafter (seventy/model/nemochonk_mtp.py)."""
        from ..model.nemochonk_mtp import NanoMtpDrafter

        return NanoMtpDrafter(model_path, model, device, dtype, par=par, tokens=tokens)

    def chat(self, model_path, cfg):
        """The Mistral chat handling (seventy.api.mistral_chat.chat_setup)."""
        from ..api.mistral_chat import chat_setup

        return chat_setup(model_path, cfg)

    vision_precisions = ("fp16", "fp32")

    def vision_fp32_activation(self, cfg, pixels: int, tp: int = 1) -> int:
        """Family.vision_fp32_activation: both towers peak in a block's MLP on its first chunk; the FP32 tower holds
        there the FP32 copies of the block's output and MLP projections (4 bytes a value), 2 bytes more per patch and
        hidden value (the attention output in FP32, not FP16) and 16 more per row of the chunk and hidden value (the
        chunk's MLP values in FP32), split over the GPUs. The tower code on the engine's allocator measured for a
        1540 x 1540 image (12,100 patches) 0.3273, 0.1558, 0.0954 and 0.0701 GiB more on 1 to 4 GPUs (this count:
        0.3274, 0.1637, 0.1091 and 0.0819), and on one GPU for 1,656 and 8,800 patches 0.2004 and 0.3147 GiB (0.2131
        and 0.3148)."""
        v = cfg.vision
        d = v.hidden_size
        patches = pixels // v.patch_size ** 2
        return (4 * (d * d + 3 * d * v.intermediate_size) + 2 * patches * d + min(patches, VISION_CHUNK) * d * 16) // tp

    def vision_tower(self, cfg, ckpt, device, par, precision: str = "fp16"):
        """The Pixtral tower (seventy.model.pixtral.PixtralTower) with the [IMG_BREAK] row of the token embeddings (a
        GGUF folder: the projector file's copy), or None when the checkpoint has no vision tensors. precision fp32:
        the tower's FP32 path."""
        if not ckpt.names("vision_encoder.transformer."):
            return None
        from ..gguf_nemochonk import IMG_BREAK_ROW
        from ..model.pixtral import PixtralTower

        token = cfg.vision.break_token_id
        row = ckpt.tensor(IMG_BREAK_ROW) if ckpt.names(IMG_BREAK_ROW) else \
            ckpt.rows("tok_embeddings.weight", token, token + 1)
        return PixtralTower(cfg.vision, ckpt, device, par=par, break_row=row.cpu(), fp32=precision == "fp32")

    def vision_probes(self, cfg, model_path, max_image_pixels):
        """The largest image the server takes (PixtralSettings.largest: the most tokens of one image, a square at
        max_image_size without max_image_pixels): one image, whose peak the engine takes as is."""
        import numpy as np

        from .. import multimodal

        v = cfg.vision
        settings = multimodal.PixtralSettings(v.patch_size, v.spatial_merge_size, v.max_image_size, max_image_pixels)
        cols, rows = settings.largest()
        u = settings.unit
        return [np.zeros((rows * u, cols * u, 3), dtype=np.float32)], rows * u * cols * u

    def largest_image(self, cfg, max_image_pixels: int | None) -> tuple[int, int]:
        """Family.largest_image: the engine's probe (vision_probes), the nearly square grid of whole image tokens of
        pixtral_largest (multimodal.PixtralSettings.largest) at max_image_size or within max_image_pixels, and its
        tokens with an [IMG_BREAK] token after each row but the last."""
        v = cfg.vision
        unit = v.patch_size * v.spatial_merge_size
        cols, rows = pixtral_largest(unit, v.max_image_size, max_image_pixels)
        return rows * unit * cols * unit, rows * cols + rows - 1

    def vision_peak_bytes(self, cfg, max_image_pixels: int | None, tp: int = 1, row_invariant: bool | None = None
                          ) -> int:
        """Family.vision_peak_bytes: the tensors of the Pixtral tower (model.pixtral.PixtralTower) alive at its peak on
        rank 0 (the most heads and MLP columns), the larger of two points of a block's MLP on its first chunk of
        VISION_CHUNK rows. For each patch: the FP32 residual stream, the rotary cos and sin (FP32, head size) and the
        attention output of the rank's heads (FP16); cuBLAS's workspace (CUBLAS_WORKSPACE); on more than one GPU, the
        image's FP32 pixels, which rank 0 broadcasts. In the down projection: for each row of the chunk its attention
        output (FP16), the gate and up values (FP16), their SwiGLU product (FP32), the FP32 down projection output and
        the larger of the product's FP16 copy and the output scaled back (FP32), and three FP32 row scales. On more
        than one GPU, in the sum of the down projection's output over the GPUs: the chunk's attention output, gate and
        up values and FP32 output and the temporaries of the all-reduce (all_reduce_bytes). Each tensor
        takes whole allocation blocks (allocation_bytes). The tower code on the engine's allocator (expandable
        segments) measured exactly this count for the largest image (1540 x 1540 pixels, 12,100 patches) on 1 to 4
        GPUs: 471,633,920, 349,483,520, 307,636,736 and 282,567,168 bytes (row-invariant mode: 352,328,704 and
        299,295,232 on 3 and 4; the old code's peaks with this method equal those of engine starts)."""
        from ..split import balanced

        v = cfg.vision
        d, inter, head = v.hidden_size, v.intermediate_size, v.hidden_size // v.num_heads
        pixels = self.largest_image(cfg, max_image_pixels)[0]
        patches = pixels // v.patch_size ** 2
        rows = min(patches, VISION_CHUNK)
        h0, h1 = balanced(v.num_heads, tp, 0)
        i0, i1 = balanced(inter, tp, 0, 8 if inter % 8 == 0 else 1)
        width, columns = (h1 - h0) * head, i1 - i0
        base = [patches * d * 4, patches * head * 4, patches * head * 4, patches * width * 2, rows * width * 2,
                CUBLAS_WORKSPACE] + ([pixels * 3 * 4] if tp > 1 else [])
        down = [rows * columns * 4, rows * columns * 4, rows * d * 4, max(rows * columns * 2, rows * d * 4), rows * 4,
                rows * 4, rows * 4]
        peak = sum(allocation_bytes(n) for n in base + down)
        if tp > 1:
            summed = [rows * 2 * columns * 2, rows * d * 4] + all_reduce_bytes(rows * d, tp, row_invariant)
            peak = max(peak, sum(allocation_bytes(n) for n in base + summed))
        return peak

    def tokenizer_file(self, path: Path) -> Path:
        """tekken.json."""
        return Path(path) / "tekken.json"

    def panel_details(self, cfg) -> dict:
        """The block counts, the expert format, and the reasoning efforts of tekken.json (the Start page sets the
        default effort instead of thinking on or off; the chat format has no preserve_thinking option)."""
        nano = cfg.text.family_config
        kinds = [self.layer_kind(cfg, i) for i in range(cfg.text.num_layers)]
        effort = tekken_settings(cfg.path).get("reasoning_effort") or {} if cfg.path is not None else {}
        efforts = {"values": list(effort["values"]), "default": effort.get("default"),
                   "default_label": effort.get("default")} if effort.get("values") else None
        return {"blocks": {k: kinds.count(k) for k in sorted(set(kinds))}, "expert_format": "MXFP4",
                "mtp_layers": nano.mtp_layers, "efforts": efforts, "thinking": "effort" if efforts else "always",
                "preserve": False}

    def activation_bytes(self, cfg, rows: int, tp: int = 1, gguf: bool = False, least: bool = False) -> int:
        """42 bytes per hidden value of each prompt row (the GDP, sparse-attention and MoE buffers of a prompt step)
        and cuBLAS's workspace (CUBLAS_WORKSPACE, which a start without the vision tower makes in its first prompt
        step): the prompt steps of 8192 rows of the official checkpoint measured 1.349 GiB on 1 to 4 GPUs with and
        without MTP, of which the shared terms of memory.activation_estimate are 0.41 GiB (this count: 1.42 GiB with
        the workspace). The CUDA graphs are graph_bytes. A GGUF build's dense layers (`-` in the layer pattern) run
        their up projection through Linear, then clamped_relu2 in FP32: the FP16 product and two FP32 temporaries of
        the rank's dense_hidden columns (10 bytes per value); the fit holds the MoE layer's pair buffers (the FP16
        expert_hidden and FP32 latent values of each of the experts_per_token pairs of a row), so the dense layer adds
        what it holds beyond them.
        UD-IQ2_XXS on one GPU (--expert-offload 0.25, 8192 rows): the prompt step peaks in a dense layer at
        1.46 GiB (two FP32 temporaries of 384 MiB). The official checkpoint has no such temporaries: with the 16-bit
        masters (the default) and with --nano-fp8, the GEMM gives an FP32 product to latent_moe.scale_act_f16 (one
        launch, one rounding to FP16); one GPU, --expert-offload 0.8, MTP: 1.35 GiB measured with each. Without the
        vision tower, UD-IQ2_XXS on one GPU measured 1,577,626,112 bytes (this count: 1,585,577,984). least: the same
        count."""
        fc = cfg.text.family_config
        dense = rows * (-(-fc.dense_hidden // tp)) * 10 if gguf else 0
        pairs = rows * fc.experts_per_token * (2 * fc.expert_hidden + 4 * fc.latent_dim)
        return rows * cfg.text.hidden_size * 42 + max(0, dense - pairs) + CUBLAS_WORKSPACE

    def graph_bytes(self, cfg, tp: int = 1, captures: bool = False, drafter: str | None = None, *,
                    streams: int | None = None, least: bool = False) -> int:
        """Family.graph_bytes: the most that the CUDA graphs of starts took with 8 streams (graphs_measured, less the
        sparse-attention selection workspace that their warm-up makes: workspace_bytes, which the plan counts in the
        overhead and the engine's reserve leaves out since it stays allocated): GRAPHS_MTP with the MTP layer
        (drafter "MTP"), else GRAPHS_PLAIN, by one GPU and more. least: Family.graph_bytes' least."""
        if least:
            return super().graph_bytes(cfg, tp, captures, drafter, streams=streams, least=True)
        table = GRAPHS_MTP if drafter == "MTP" or captures else GRAPHS_PLAIN
        return table[0 if tp == 1 else 1]

    def weight_growth(self, cfg, path, tp: int = 1, mtp: bool = False, routed: int | None = None,
                      offload: float = 0.0) -> int:
        """Family.weight_growth: each MoE layer's router [experts, hidden] on every GPU twice in FP16 (the router of
        latent_moe.LatentMoE._set_router and its DenseWeight for the decode product; the files hold it once, 88 MB),
        its latent down projection [latent, hidden] whole on every GPU in FP16 (LatentMoE.down_proj; 132 MB in all),
        and the other tensors that every GPU keeps whole (whole_bytes: 0.1 GB in Mistral's checkpoint), and on an
        uneven split the larger share of the fullest GPU (uneven_bytes),
        and with mtp the MTP layer's router so, and the drafts' NVFP4 copy of the output head shard
        (nemochonk_mtp.draft_head: half a byte per value, a scale byte per 8 values in the product's layout and 8 bytes
        per row; 0.45 GB on one GPU). The official checkpoint on one GPU, --expert-offload 0.8: 22.06 GB of weights and
        2.27 GB of MTP drafter measured, the estimate with these terms within 0.01 GB. A GGUF folder with
        a separate MTP file counts its nextn block in gguf_mtp_bytes, and the head copy here too."""
        from ..memory import VOCAB_ALIGN, balanced

        t, n = cfg.text, cfg.text.family_config
        router = n.num_experts * t.hidden_size * 2
        layers = sum(1 for b in n.blocks if b.ffn == "E") + (n.mtp_layers if mtp else 0)
        down = sum(1 for b in n.blocks if b.ffn == "E") * n.latent_dim * t.hidden_size * 2
        whole = down + (self.whole_bytes(cfg, path) if path is not None else 0)
        out = (layers * (2 * router - router // tp) + whole - whole // tp + self.uneven_bytes(cfg, path, tp)
               + self.gguf_split_bytes(cfg, path, tp) + (self.small_fp32_bytes(path, mtp) if path is not None else 0))
        if mtp:
            v0, v1 = balanced(t.vocab_size, tp, 0, VOCAB_ALIGN)
            values = (v1 - v0) * t.hidden_size
            out += values // 2 + values // 8 + 8 * (v1 - v0)
        return out

    @per_folder_state
    def small_fp32_bytes(self, path, mtp: bool = False) -> int:
        """Bytes that the loader keeps beyond the plan's count of the files for small tensors: the one-dimensional
        tensors (norms, biases, gates, the residual connections' logits) and the Gated DeltaProduct convolutions in
        FP32, 2 bytes a value more than the files count them (BF16 in Mistral's files, F32 at 2 bytes a value in a GGUF
        folder: memory.gguf_gpu_bytes), and in a GGUF folder the rows of each indexer's weights_proj (F32), which the
        loader keeps as an FP16 dense weight of rows padded to 32 (kernels.DenseWeight). Not the vision tower's, not
        the MTP layer's without mtp. A load census of unsloth's UD-IQ2_XXS on one GPU: 4.1 MiB of convolutions, 0.8 MiB
        of norms and 1.3 MiB of padded rows (this count: 6.2 MiB)."""
        from ..config import is_gguf_folder
        from ..memory import _header_meta

        def small(name: str, dims) -> bool:
            return "conv1d" in name or sum(1 for d in dims if d > 1) <= 1

        if is_gguf_folder(path):
            from ..gguf import header, model_files

            main, extra = model_files(path)
            out = 0
            for f in main + (extra if mtp else []):
                for name, dims, kind, _ in header(f).tensors:
                    if kind == "F32" and small(name, dims):
                        out += 2 * math.prod(dims)
                    elif kind == "F32" and name.endswith("indexer.proj.weight"):
                        cols, rows = dims[0], math.prod(dims[1:])
                        out += (-(-rows // 32) * 32 - rows) * cols * 2
            return out
        skip = self.vision_prefixes + (() if mtp else self.mtp_prefixes)
        return sum(2 * math.prod(shape) for name, (dtype, shape, _) in _header_meta(path).items()
                   if dtype in ("BF16", "F16") and not name.startswith(skip) and small(name, shape))

    def dense_q8_whole(self, cfg) -> tuple[str, ...]:
        """Family.dense_q8_whole: the K/V head and the lightning indexer of the sparse-attention layers and the latent
        down projections, which every GPU keeps whole (whole_bytes, weight_growth)."""
        dsa = "|".join(str(b.mixer_sublayer) for b in cfg.text.family_config.blocks if b.mixer == "*")
        keep = (r"\.routed_expert_down_proj\.weight$",)
        if dsa:
            keep += (rf"^layers\.(?:{dsa})\.attention\.(?:wk|wv|indexer\.(?:wq_b|wk))\.weight$",)
        return keep

    @per_folder_state
    def whole_bytes(self, cfg, path) -> int:
        """Bytes (as memory.counted_bytes counts them) of the tensors that every GPU keeps whole besides the routers
        and the latent down projections: the K/V head and the lightning indexer of the sparse-attention layers
        (model.nemochonk.SparseMQA) and the vision tower's patch merger and adapter (model.pixtral), in the names of
        Mistral's files (layers.S: the mixer's sublayer) and of llama.cpp's GGUF files (blk.N: the block)."""
        from ..memory import counted_bytes

        blocks = cfg.text.family_config.blocks
        dsa = "|".join(str(b.mixer_sublayer) for b in blocks if b.mixer == "*")
        gguf = "|".join(str(i) for i, b in enumerate(blocks) if b.mixer == "*")
        keep = re.compile(rf"(^layers\.({dsa})\.attention\.(wk|wv|indexer\.(wq_b|wk|weights_proj))\.|"
                          rf"^blk\.({gguf})\.(attn_k|attn_v|indexer\.attn_q_b|indexer\.attn_k|indexer\.proj|"
                          rf"idx_wq_b|idx_wk|idx_weights)\.|^patch_merger\.|^vision_language_adapter\.|"
                          rf"^mm\.(patch_merger|1|2)\.)")
        return counted_bytes(path, lambda name: keep.search(name) is not None) if dsa else 0

    @per_folder_state
    def gguf_split_bytes(self, cfg, path, tp: int) -> int:
        """What the first GPU of tp keeps beyond its share of a GGUF folder's weights that split by columns (the
        output projections of the sparse-attention and GDP mixers, the shared experts' and the dense FFNs' down
        projections): a column range that does not start and end on the blocks of the weight's type loads in FP16
        (gguf.GGUFCheckpoint.gguf_part gives None; latent_moe.block_linear and layers.Linear then take the FP16
        values), two bytes a value instead of the blocks. 0 without a GGUF folder or on one GPU. unsloth's UD-Q3_K_XL on
        3 GPUs: the shared experts' 1,408 of 4,096 columns are not on the 256-value blocks of its K-quants."""
        from ..config import is_gguf_folder

        if tp == 1 or path is None or not is_gguf_folder(path):
            return 0
        import math

        from ..gguf import BLOCKS, header, model_files
        from ..split import MLP_ALIGN, balanced, head_split

        t, n = cfg.text, cfg.text.family_config
        o0, o1 = head_split(t.num_heads, t.num_kv_heads, 0, tp).narrow().own
        g0, g1 = balanced(n.gdp_heads, tp, 0)
        cols = {"ffn_down_shexp": balanced(n.expert_hidden * n.shared_experts, tp, 0, MLP_ALIGN),
                "ffn_down": balanced(n.dense_hidden, tp, 0, MLP_ALIGN)}
        out = 0
        for f in model_files(path)[0]:
            for name, dims, kind, _ in header(f).tensors:
                parts = name.split(".")
                if len(parts) != 4 or parts[0] != "blk" or kind not in BLOCKS or kind in ("F32", "F16", "BF16"):
                    continue
                if not parts[1].isdigit() or int(parts[1]) >= len(n.blocks):
                    continue
                block = n.blocks[int(parts[1])]
                if parts[2] == "attn_output":
                    c0, c1 = ((o0 * t.head_dim, o1 * t.head_dim) if block.mixer == "*"
                              else (g0 * n.gdp_v_dim, g1 * n.gdp_v_dim))
                elif parts[2] in cols:
                    c0, c1 = cols[parts[2]]
                else:
                    continue
                per, size = BLOCKS[kind]
                if c0 % per == 0 and c1 % per == 0:
                    continue
                rows = math.prod(dims[1:])
                out += 2 * rows * (c1 - c0) - rows * dims[0] // per * size // tp
        return out

    def uneven_bytes(self, cfg, path, tp: int) -> int:
        """What the fullest of tp GPUs keeps beyond an equal share when the split is not even (3 GPUs): its routed
        experts (split.balanced: 171 of 512; memory.routed_expert_bytes, without a folder from the shapes at the
        MXFP4 size of 17 bytes per 32 values), the query and output projections of its sparse-attention heads (6 of
        16) and its shared-expert columns (MLP_ALIGN units), counted from the files (memory.counted_bytes), and the
        vision tower's attention heads (6 of 16, FP16). Mistral's checkpoint on 3 GPUs: 0.09 GB."""
        from ..split import MLP_ALIGN, balanced

        t, n = cfg.text, cfg.text.family_config
        share = lambda part, total: part / total - 1 / tp
        e0, e1 = balanced(n.num_experts, tp, 0)
        h0, h1 = balanced(t.num_heads, tp, 0)
        s0, s1 = balanced(n.expert_hidden * n.shared_experts, tp, 0, MLP_ALIGN)
        out = 0.0
        v = cfg.vision
        if v is not None:
            v0, v1 = balanced(v.num_heads, tp, 0)
            out += 2 * v.depth * 4 * v.hidden_size * v.hidden_size * share(v1 - v0, v.num_heads)
        moe = sum(1 for b in n.blocks if b.ffn == "E")
        if path is None:
            experts = moe * n.num_experts * 2 * n.expert_hidden * n.latent_dim * 17 // 32
            return int(out + experts * share(e1 - e0, n.num_experts))
        experts, query, shared = self.split_part_bytes(cfg, path)
        out += experts * share(e1 - e0, n.num_experts)
        out += query * share(h1 - h0, t.num_heads)
        out += shared * share(s1 - s0, n.expert_hidden * n.shared_experts)
        return int(out)

    @per_folder_state
    def split_part_bytes(self, cfg, path) -> tuple[int, int, int]:
        """(bytes of the routed experts (memory.routed_expert_bytes), of the query and output projections of the
        sparse-attention layers, of the shared experts) in the files of the model folder path, as uneven_bytes counts
        them (memory.counted_bytes); read once per state of the folder's files (folder_cache.per_folder_state)."""
        from ..memory import counted_bytes, routed_expert_bytes

        dsa = "|".join(str(b.mixer_sublayer) for b in cfg.text.family_config.blocks if b.mixer == "*")
        query = re.compile(rf"^layers\.({dsa})\.attention\.(wq|wo)\.")
        shared = re.compile(r"^layers\.\d+\.shared_experts\.")
        return (routed_expert_bytes(path), counted_bytes(path, lambda name: query.search(name) is not None),
                counted_bytes(path, lambda name: shared.search(name) is not None))

    def workspace_bytes(self, cfg, max_len: int, tp: int = 1) -> int:
        """The sparse-attention selection workspace of decode and verify steps (model.nemochonk.select_workspace, one
        per GPU, kept after the profile steps): ops.dsa.SelectWorkspace of SELECT_ROWS rows for the longest block table
        of the CUDA graphs (max_len tokens and SELECT_ROWS more): FP32 scores and two bit maps per row and key, the
        histograms and SELECT_CAP candidate pairs per row. 0.32 GB at a context of 1,048,576 tokens."""
        ld = -(-max(-(-max_len // 16) * 16 + SELECT_ROWS, SELECT_TOP) // 32) * 32
        return SELECT_ROWS * (ld * 4 + 2048 * 4 + 4 * 4 + SELECT_CAP * 2 * 4 + 2 * (ld // 32) * 4)

    def gguf_mtp_bytes(self, path, offload: float = 0.0) -> int:
        """GPU bytes of the nextn block of the folder's MTP file, all GPUs together, by the rules of the model's GGUF
        tensors (memory.gguf_gpu_bytes with gguf_fp16_names: MXFP4 experts with the FP32 factor of each row, Q8_0 and
        other block types in their blocks, latent_moe.block_linear); 0 without an MTP file. The file's own head and
        embedding table do not load (the drafter takes the target's); the drafts' copy of the output head is in
        weight_growth."""
        from ..config import is_gguf_folder
        from ..gguf import header, model_files
        from ..memory import gguf_gpu_bytes

        if not is_gguf_folder(path):
            return 0
        tensors = [(name, dims, kind) for f in model_files(path)[1] for name, dims, kind, _ in header(f).tensors
                   if name.startswith("blk.")]
        return gguf_gpu_bytes(tensors, fp16_names=self.gguf_fp16_names)[0] if tensors else 0

    def split_counts(self, cfg) -> list[tuple[str, int]]:
        """The attention query heads and the GDP heads."""
        return [("attention heads", cfg.text.num_heads), ("GDP heads", cfg.text.family_config.gdp_heads)]

    def lora_names(self, raw: dict):
        """The LoRA names of Mistral 5 Nano: the names of the consolidated checkpoint (layers.S.attention.wq, S the
        sublayer: lora.read's base layout), the names of the Hugging Face port (layers.B.self_attn.in_proj_qkv, B the
        block; in_proj_qkv holds the rows of wq, wk and wv one after the other), and the GGUF names of gguf_nemochonk
        (blk.B; the converter's update-major rows of wk, wv and w_beta of the "M" mixers put back)."""
        from .. import gguf_nemochonk as gn
        from ..lora import NANO_VISION, NameMap, head_order, nano_vision_name, table_places, with_vision

        params = raw.get("params") or raw
        blocks = parse_blocks(params["hybrid_layer_pattern"], None, [])
        gdp, moe = params["gdp"], params.get("moe") or {}
        heads, updates = int(gdp["n_qk_heads"]), int(gdp["num_householder"])
        q, k = heads * int(gdp["qk_head_dim"]), heads * updates * int(gdp["qk_head_dim"])
        v = int(gdp["n_v_heads"]) * updates * int(gdp["v_head_dim"])
        linear = ("attention.wq", "attention.wk", "attention.wv", "attention.wo", "attention.wo_gate",
                  "attention.w_decay", "attention.w_beta", "attention.indexer.wq_b", "attention.indexer.wk",
                  "attention.indexer.weights_proj", "ffn.ffn.w1", "ffn.ffn.w2", "shared_experts.w1",
                  "shared_experts.w2", "routed_expert_down_proj", "routed_expert_up_proj")
        native = {m: (m, "linear") for m in linear} | {"gate": ("gate", "router")}
        ffn = ("ffn.ffn.w1", "ffn.ffn.w2")
        mixers = {b.mixer_sublayer for b in blocks if b.mixer == "M"}

        def sublayer(i: int, target: str) -> int | None:
            if i >= len(blocks):
                return None
            return blocks[i].ffn_sublayer if target in ffn else blocks[i].mixer_sublayer

        port = {"self_attn.q_proj": "attention.wq", "self_attn.k_proj": "attention.wk", "self_attn.v_proj":
                "attention.wv", "self_attn.o_proj": "attention.wo", "self_attn.out_proj": "attention.wo",
                "self_attn.in_proj_z": "attention.wo_gate", "mlp.up_proj": "ffn.ffn.w1", "mlp.down_proj": "ffn.ffn.w2",
                "mlp.shared_experts.up_proj": "shared_experts.w1", "mlp.shared_experts.down_proj": "shared_experts.w2",
                "mlp.fc1_latent_proj": "routed_expert_down_proj", "mlp.fc2_latent_proj": "routed_expert_up_proj"}

        def port_splits(rest, pair):
            if rest != "self_attn.in_proj_qkv":
                return None
            return [("attention.wq", "linear", 0, q), ("attention.wk", "linear", q, q + k),
                    ("attention.wv", "linear", q + k, q + k + v)]

        top = {"tok_embeddings": ("tok_embeddings", "embedding"), "output": ("output", "head"),
               "mtp_linear": ("mtp_linear", "linear")}
        by_native = table_places(native, {f"experts.{{e}}.{p}": ("experts", p) for p in ("w1", "w2")}, top,
                                 mtp=("mtp_", "mtp_", None))
        by_port = table_places({r: (t, "linear") for r, t in port.items()} | {"mlp.gate": ("gate", "router")},
                               splits=port_splits, index=sublayer)

        def text(name, pair):
            return by_native(name, pair) or by_port(name, pair)

        peft = with_vision(text, NANO_VISION, nano_vision_name)

        tables = {k[:-7]: native[v[:-7]] for k, v in (gn.MIXER | gn.FFN).items()
                  if k.endswith(".weight") and v.endswith(".weight") and v[:-7] in native}
        orders = {"attention.wk": "updates", "attention.wv": "updates", "attention.w_beta": "updates"}
        gguf_places = table_places(tables, {"ffn_up_exps": ("experts", "w1"), "ffn_down_exps": ("experts", "w2")},
                                   {"token_embd": ("tok_embeddings", "embedding"), "output": ("output", "head")},
                                   orders=orders, index=sublayer, mtp=(None, "mtp_", len(blocks)), suffix=".weight")

        def order(place):
            layer = int(place.module.split(".")[1]) if place.module.startswith("layers.") else -1
            if layer not in mixers:
                return None, None
            rows = {"attention.wk": k, "attention.wv": v}.get(place.module.split(".", 2)[2], heads * updates)
            return head_order(heads, rows // (heads * updates), updates), None

        return NameMap(peft, gguf_places, prefixes=("model.language_model.", "model."),
                       experts=int(moe.get("num_experts") or 0), order=order)


def pixtral_max_tokens(unit: int, max_image_size: int, max_pixels: int | None) -> int:
    """The most image tokens of one image of a Pixtral tower (multimodal.PixtralSettings.max_tokens): a square of
    max_image_size pixels per side in whole tokens of unit x unit pixels; with max_pixels (--max-image-pixels) at most
    max_pixels // unit**2 tokens, one at least."""
    side = -(-max_image_size // unit)
    limit = side * side
    if max_pixels:
        limit = min(limit, max(1, max_pixels // (unit * unit)))
    return limit


def pixtral_largest(unit: int, max_image_size: int, max_pixels: int | None) -> tuple[int, int]:
    """(columns, rows) of the largest token grid of a Pixtral tower (multimodal.PixtralSettings.largest, the engine's
    memory probe): a nearly square grid of pixtral_max_tokens tokens or a few more, at most max_image_size per side.
    Without PyTorch, so that the panel's estimate takes the engine's rule."""
    limit = pixtral_max_tokens(unit, max_image_size, max_pixels)
    side = -(-max_image_size // unit)
    cols = min(side, math.isqrt(limit))
    return cols, min(side, -(-limit // cols))


GRAPHS_PLAIN = (72 << 20, 96 << 20)
"""The CUDA graphs of Mistral 5 Nano without a drafter on one GPU and on more (8 streams): UD-IQ2_XXS on one GPU
measured 69.5 MiB (8 streams; 49.5 with 4, 38.0 with 4 at a context of 159,744 tokens), on 2 and 4 GPUs 91.5 and
71.5 MiB (graphs_measured less workspace_bytes)."""
GRAPHS_MTP = (184 << 20, 120 << 20)
"""The CUDA graphs of Mistral 5 Nano with its MTP layer (8 streams) on one GPU and on more: the official checkpoint
and UD-IQ2_XXS on one GPU measured 169.5 to 175.5 MiB, on 2 to 4 GPUs 91.5 to 113.5 MiB (graphs_measured less
workspace_bytes)."""
SELECT_ROWS = 64
"""model.nemochonk.SELECT_ROWS (the family module does not import PyTorch)."""
SELECT_TOP = 2048
"""ops.dsa.TOP: the keys that each row selects."""
SELECT_CAP = 65536
"""ops.dsa.SELECT_CAP: the candidate pairs per row of the selection workspace."""


FAMILY = NemoChonkFamily()
