"""The inkling2 family: Inkling 2 models (Inkling2LoopForConditionalGeneration, model_type inkling2_loop, for example
thinkingmachines/Inkling-2-Mini). The text model is seventy/model/inkling2.py; its module docstring describes the
architecture.

Cache layout: each layer visit has a cache index (config.LoopSpec.visit_index: the layer in the first pass, p * 1000 +
layer in pass p of the loop core). A local visit keeps a windowed KV cache ("local", a ring of window + 64 rows per
state slot), FP16 on CUDA (INT8 keys and values of the local visits put errors of 1 to 1.5 nats into a few early
positions; FP16 keeps them under 0.3 nats). A
global visit keeps a paged KV cache ("global") in the engine's KV format (INT8 by default). Every visit keeps the last
conv_kernel - 1 inputs of its four short convolutions, oldest first, in the activation dtype: "conv_k" and "conv_v"
[KV heads x head size, 3], "conv_attn" and "conv_mlp" [hidden, 3] (the layout of the attention ops of
seventy/ops/inkling.py).

Images: the vision tower of config.json's vision_config (seventy/model/inkling_vision.py); the chat template's image
token (200054) becomes one token per 40 x 40 pixel tile (seventy/api/inkling2_chat.py, seventy.multimodal)."""

from __future__ import annotations

import functools
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

from ..folder_cache import per_folder_state
from . import (ACTIVATION, CUBLAS_WORKSPACE, CUBLASLT_WORKSPACE, KV_FORMAT, VISION_CHUNK, CacheLayout, ChatSetup,
               Family, KVSpec, LayerCache, StateSpec, allocation_bytes, all_reduce_bytes)

def mxfp8_expert_layers(path: str | Path) -> frozenset[int]:
    """The layers of a checkpoint folder whose routed experts are MXFP8: the experts of its safetensors index with no
    NVFP4 factor (w13_weight_amax). Empty without an index (a GGUF folder)."""
    index = Path(path) / "model.safetensors.index.json"
    try:
        st = index.stat()
    except OSError:
        return frozenset()
    return _mxfp8_expert_layers(str(index), st.st_size, st.st_mtime_ns)


@functools.lru_cache(maxsize=16)
def _mxfp8_expert_layers(index: str, size: int, mtime: int) -> frozenset[int]:
    """mxfp8_expert_layers of one version of an index file (path, size and time of change)."""
    names = json.loads(Path(index).read_text()).get("weight_map", {})
    out = set()
    for name in names:
        parts = name.split(".")
        if name.endswith(".mlp.experts.w13_weight") and "layers" in parts:
            layer = parts[parts.index("layers") + 1]
            if layer.isdigit() and name + "_amax" not in names:
                out.add(int(layer))
    return frozenset(out)


GGUF_FLOAT_TYPES = ("F32", "F16", "BF16")
"""GGUF float types. Inkling2MoE loads float experts as FP16 stacks (moved by --expert-offload as 16-bit stacks)."""


def gguf_expert_offloads(kind: str) -> bool:
    """Whether Inkling2MoE keeps Inkling 2 GGUF experts of a type in their blocks for the GGUF kernels, which
    --expert-offload moves as blocks: NVFP4 (an NVFP4 stack) and every other block type that seventy.gguf reads; float
    types load as FP16 stacks instead (Inkling2MoE._load_gguf)."""
    from ..gguf import BLOCKS

    return kind in BLOCKS and kind not in GGUF_FLOAT_TYPES


def gguf_nvfp4_factor_bytes(path: str | Path | None) -> int:
    """Bytes of the FP32 row factors (alpha, one per row of each expert) that Inkling2MoE._load_gguf makes for the
    NVFP4 experts of a GGUF folder (the files hold one F32 factor per expert); they stay on the GPUs with
    --expert-offload. 0 for other folders."""
    from .. import gguf
    from ..config import is_gguf_folder

    if path is None or not is_gguf_folder(path):
        return 0
    out = 0
    for f in gguf.model_files(path)[0]:
        for name, dims, kind, _ in gguf.header(f).tensors:
            if kind == "NVFP4" and name.endswith("_exps.weight") and len(dims) == 3:
                out += 4 * dims[1] * dims[2]
    return out


SMALL_FP32 = 10 << 20
"""GPU bytes beyond the files of the small tensors that Inkling 2 Mini keeps in FP32 (norms, convolution weights,
the residual queries, the relative-position tables and their transposed copies; the files count 2 bytes per value)
and of the allocator's blocks of all tensors: 8.0 MB measured (lmstudio Q4_K_M, engine starts on one GPU at
--expert-offload 0.5 and 0.9), with a margin."""


LOOP_INDEX = 1000
"""Cache index of layer l in pass p >= 1 of the loop core: p * LOOP_INDEX + l (as config.LoopSpec.visit_index)."""


ATTENTION_PROJECTIONS = re.compile(r"(\.attn\.(wq_du|wk_dv|wv_dv|wo_ud|gate_attn|wr_du)\.weight|"
                                   r"blk\.\d+\.attn_(q|k|v|output|gate|rel)\.weight)$")
"""The names of the attention projections of a layer of the language model, in safetensors and GGUF files: the
rows of a GPU's KV heads and their query heads (Inkling2Family.uneven_bytes)."""


@dataclass(frozen=True)
class Inkling2Config:
    """The text configuration of an inkling2_loop checkpoint (config.json text_config)."""

    hidden_size: int
    num_layers: int
    vocab_size: int
    unpadded_vocab_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    swa_num_heads: int
    swa_num_kv_heads: int
    swa_head_dim: int
    d_rel: int
    rel_extent: int
    window: int
    log_floor: int
    log_alpha: float
    rms_norm_eps: float
    qk_clip: float
    rel_clip: float
    local_layers: tuple[int, ...]
    conv_kernel: int
    block_layers: int
    num_experts: int
    experts_per_token: int
    moe_intermediate_size: int
    gate_softcap: float
    up_softcap: float
    route_scale: float
    logit_softcap: float
    loop_start: int
    loop_end: int
    loop_passes: int
    gate_rank: int
    eos_token_ids: tuple[int, ...]
    max_position_embeddings: int = 1 << 20

    def is_local(self, layer: int) -> bool:
        """Whether a layer has sliding-window attention."""
        return layer in self.local_layers

    def heads(self, layer: int) -> tuple[int, int, int]:
        """(query heads, KV heads, head size) of a layer."""
        if self.is_local(layer):
            return self.swa_num_heads, self.swa_num_kv_heads, self.swa_head_dim
        return self.num_heads, self.num_kv_heads, self.head_dim

    def visits(self, layers: int | None = None) -> tuple[tuple[int, int], ...]:
        """(layer, pass) of every layer visit in the order of a forward pass, for the first `layers` layers (default
        all): the layers before the loop core, the core in each pass, then the layers after it."""
        n = self.num_layers if layers is None else layers
        core_end = min(self.loop_end, n)
        out = [(i, 0) for i in range(min(self.loop_start, n))]
        if n > self.loop_start:
            out += [(i, p) for p in range(self.loop_passes) for i in range(self.loop_start, core_end)]
        out += [(i, 0) for i in range(self.loop_end, n)]
        return tuple(out)

    @staticmethod
    def cache_index(layer: int, p: int) -> int:
        """The cache index of a layer visit: the layer in pass 0, else p * LOOP_INDEX + layer."""
        return layer if p == 0 else p * LOOP_INDEX + layer

    @staticmethod
    def from_raw(raw: dict, generation: dict | None = None) -> "Inkling2Config":
        """The configuration of config.json (the whole file, or its text_config); raises ValueError with every problem
        that the model module cannot run. Every key that sets a shape, a token id or a number of the model is
        required (config.RequiredKeys): a config without it is refused with its name, never given Inkling 2 Mini's
        value. Each key is read under the checkpoint's name or transformers' name (Inkling2LoopTextConfig: for example
        moe_intermediate_size, conv_kernel_size, layer_types, loop_layer_index_start). The end tokens are those of
        config.json and of generation_config.json (generation)."""
        from ..config import RequiredKeys

        text = raw.get("text_config", raw)
        need = RequiredKeys(text, "config.json text_config")
        loop = text.get("loop_config")
        loop_need = RequiredKeys(loop, "config.json loop_config") if isinstance(loop, dict) else need
        loop = loop if isinstance(loop, dict) else {}
        n = need("num_hidden_layers")
        if text.get("local_layer_ids") is not None:
            local = [int(i) for i in text["local_layer_ids"]]
        elif text.get("layer_types") is not None:
            local = [i for i, kind in enumerate(text["layer_types"]) if kind == "hybrid_sliding"]
        else:
            need.missing.append("local_layer_ids or layer_types")
            local = []
        eos = [raw.get("eos_token_id"), text.get("eos_token_id"), (generation or {}).get("eos_token_id")]
        eos_ids = tuple(dict.fromkeys(int(i) for e in eos if e is not None
                                      for i in (e if isinstance(e, list) else [e])))
        if not eos_ids:
            need.missing.append("eos_token_id")
        cfg = Inkling2Config(
            hidden_size=need("hidden_size"),
            num_layers=n,
            vocab_size=need("vocab_size"),
            unpadded_vocab_size=need("unpadded_vocab_size"),
            num_heads=need("num_attention_heads"),
            num_kv_heads=need("num_key_value_heads"),
            head_dim=need("head_dim"),
            swa_num_heads=need("swa_num_attention_heads"),
            swa_num_kv_heads=need("swa_num_key_value_heads"),
            swa_head_dim=need("swa_head_dim"),
            d_rel=need("d_rel"),
            rel_extent=need("rel_extent"),
            window=need("sliding_window_size", "sliding_window"),
            log_floor=need("log_scaling_n_floor"),
            log_alpha=need("log_scaling_alpha", kind=float),
            rms_norm_eps=need("rms_norm_eps", kind=float),
            qk_clip=need("qk_l2_clip_threshold", kind=float),
            rel_clip=need("rel_l2_clip_threshold", kind=float),
            local_layers=tuple(local),
            conv_kernel=need("sconv_kernel_size", "conv_kernel_size"),
            block_layers=need("n_layers_per_attn_res_block"),
            num_experts=need("n_routed_experts", "num_local_experts"),
            experts_per_token=need("num_experts_per_tok"),
            moe_intermediate_size=need("intermediate_size", "moe_intermediate_size"),
            gate_softcap=need("mlp_gate_softcap", kind=float),
            up_softcap=need("mlp_up_softcap", kind=float),
            route_scale=need("route_scale", "routed_scaling_factor", kind=float),
            logit_softcap=float(text["final_logit_softcapping"] or 0.0) if "final_logit_softcapping" in text
            else need("final_logit_softcapping", kind=float),
            loop_start=loop_need("core_start", "loop_layer_index_start"),
            loop_end=loop_need("core_end", "loop_layer_index_end"),
            loop_passes=loop_need("num_passes", "loop_num_passes"),
            gate_rank=loop_need("gate_rank", "loop_gate_rank"),
            eos_token_ids=eos_ids,
            max_position_embeddings=need("model_max_length", "max_position_embeddings"),
        )
        if loop_need is not need:
            need.missing += loop_need.missing
        need.check()
        problems = cfg.problems(loop)
        if problems:
            raise ValueError("; ".join(problems))
        return cfg

    def problems(self, loop: dict | None = None) -> list[str]:
        """What the model module cannot run in the configuration."""
        out = []
        if (loop or {}).get("is_varloop"):
            out.append("variable loop passes (is_varloop) are not supported")
        if self.loop_passes < 1 or not (0 < self.loop_start <= self.loop_end <= self.num_layers):
            out.append(f"loop core [{self.loop_start}, {self.loop_end}) of {self.num_layers} layers")
        if self.loop_start % self.block_layers or self.loop_end % self.block_layers:
            out.append(f"loop core [{self.loop_start}, {self.loop_end}) not on blocks of {self.block_layers}")
        for i in range(self.num_layers):
            h, kv, _ = self.heads(i)
            if kv <= 0 or h % kv:
                out.append(f"layer {i}: {h} query heads over {kv} KV heads")
        if self.unpadded_vocab_size > self.vocab_size:
            out.append(f"unpadded vocabulary {self.unpadded_vocab_size} above {self.vocab_size}")
        if self.conv_kernel < 2:
            out.append(f"short convolutions of {self.conv_kernel} taps")
        return out


def tp_problems(ic: Inkling2Config, tp: int) -> list[str]:
    """Why Inkling2TextModel cannot split over tp GPUs: each GPU keeps whole KV heads with all their query heads
    (split.head_split; uneven counts split into parts that differ by one head, as 3, 3 and 2 of 8 KV heads on 3 GPUs)
    and at least one expert (split.balanced)."""
    out = []
    for what, count in (("KV heads", min(ic.num_kv_heads, ic.swa_num_kv_heads)), ("experts", ic.num_experts)):
        if count < tp:
            out.append(f"{count} {what} do not split over {tp} GPUs")
    return out


def kv_heads_of_rank(ic: Inkling2Config, layer: int, tp: int, rank: int | None) -> int:
    """The KV heads of a layer that a rank keeps (split.head_split), or with rank None the most that any rank keeps
    (the size that plans the memory of every rank)."""
    from ..split import head_split, max_head_split

    heads, kv, _ = ic.heads(layer)
    if rank is None:
        return max_head_split(heads, kv, tp)[0]
    return head_split(heads, kv, rank, tp).num_kv


MAX_IMAGE_SIDE = 4096
"""The longest image side in pixels: the model card's limit for best results. Larger images are scaled down."""
IMAGE_TOKEN_ID = 200054
"""The image token of the chat template (<|unused_200054|>), when config.json does not name one."""


def vision_config(raw: dict):
    """The config.VisionConfig of config.json's vision_config (an inkling2_vision tower: patch embedding without bias,
    exact GELU, projector without biases), or None when there is none, it is of another kind, or the config is for the
    language model only (a GGUF folder without a projector file): the model then takes text only. The keys that set
    the tower's shapes are required (ValueError with their names); the keys that Inkling 2 Mini's config.json does
    not hold take the defaults of transformers' Inkling2VisionConfig: 3 channels, rope_theta 10000, intermediate size
    mlp_ratio x hidden size."""
    from ..config import RequiredKeys, VisionConfig

    v = raw.get("vision_config") or {}
    if not v or raw.get("language_model_only") or v.get("model_type", "inkling2_vision") != "inkling2_vision" \
            or v.get("projector_bias") \
            or v.get("hidden_act", "gelu") != "gelu" or "text_hidden_size" not in v:
        return None
    need = RequiredKeys(v, "config.json vision_config")
    hidden = need("hidden_size")
    rope = v.get("rope_parameters") or {}
    intermediate = int(v["intermediate_size"]) if v.get("intermediate_size") else \
        int(hidden * need("mlp_ratio", kind=float))
    cfg = VisionConfig(
        depth=need("num_hidden_layers"), hidden_size=hidden, intermediate_size=intermediate,
        num_heads=need("num_attention_heads"), in_channels=int(v.get("num_channels", 3)),
        patch_size=need("native_patch_size", "patch_size"), temporal_patch_size=1,
        spatial_merge_size=need("adapter_merge_size", "spatial_merge_size"),
        out_hidden_size=int(v["text_hidden_size"]), num_position_embeddings=need("posemb_grid_size") ** 2,
        hidden_act="gelu", rope_theta=float(rope.get("rope_theta", 10000.0)),
        norm_eps=need("layer_norm_eps", kind=float), max_image_size=MAX_IMAGE_SIDE)
    need.check()
    return cfg


GRAPHS_PLAIN = 52 << 20
"""Inkling2Family.graph_bytes without a drafter: the most of the measured starts (28 to 52 MiB on 1 to 4 GPUs)."""
GRAPHS_DRAFT = 89 << 20
GRAPHS_DRAFT_SPLIT = 157 << 20
"""Inkling2Family.graph_bytes with a DFlash2 drafter: GRAPHS_DRAFT + GRAPHS_DRAFT_SPLIT / GPUs holds the measured
246, 152 and 128 MiB of the official build on 1, 2 and 4 GPUs (Engine._build with the cached blocks given back
first) and the 212 (UD-IQ2_XXS), 152, 130 and 124 MiB of the GGUF builds on 1 to 4 GPUs."""
GRAPHS_DSPARK_ONE = 224 << 20
GRAPHS_DSPARK = 194 << 20
"""Inkling2Family.graph_bytes with the own DSpark drafter (--draft-model mtp), on one GPU and on more: the official
build measured 192 MiB with 2 drafts (the default) and 224 MiB with 7 on one GPU, 160, 162 and 158 MiB with 2 drafts
on 2, 3 and 4 GPUs; on more GPUs the most of these and the 32 MiB that 7 drafts added on one GPU."""
LOOP_CORE_THIRDS = 355
"""Bytes per hidden value of each row of a prompt step in the loop core, times 3 (118 1/3): two mixes of 20 and 24
bytes, the message gates (24, 24, 6 and 1/3), the block's stream and its FP32 sums (20 and 4) and the short
convolutions (20), as the allocations at the peak showed (2,233 MB at 8192 rows)."""
STEP_ROW_BYTES = 48
"""The step's own buffers per row (positions, slots, the attention's log scales: 41 bytes per row at the peaks)."""
MOE_ROW_VALUE = 76
MOE_ROW_BYTES = 1040
"""The tensors of each row at the MoE layer's peak besides the pair buffers, as the allocations at the peak showed
(unsloth's UD-IQ1_S with DFlash2 on one GPU, 2026-12-31: the activation of Inkling2MoE._large): per hidden value 76
bytes (the block's stream and sums 20 and 4, the mix 20, the short convolutions 24, the message gates 8) and the
attention buffer (8 / 3 bytes), and 1040 bytes per row (the layer's products and the step's small buffers)."""


def image_token_limit(tile: int, max_image_size: int, max_pixels: int | None) -> int:
    """The most tokens of one Inkling 2 image (multimodal.InklingSettings.max_tokens): a token per tile x tile pixels,
    sides up to max_image_size, the padded area up to max_pixels."""
    side = -(-max_image_size // tile)
    limit = side * side
    if max_pixels:
        limit = min(limit, max(1, max_pixels // (tile * tile)))
    return limit


def largest_image_size(tile: int, max_image_size: int, max_pixels: int | None) -> tuple[int, int]:
    """(width, height) in pixels of a nearly square image of whole tiles with image_token_limit tokens or a few more
    (multimodal.InklingSettings.largest: the engine's probe of the tower's memory)."""
    limit = image_token_limit(tile, max_image_size, max_pixels)
    cols = math.isqrt(limit)
    return cols * tile, -(-limit // cols) * tile


class Inkling2Family(Family):
    """The inkling2 family (module docstring)."""

    name = "inkling2"
    title = "Inkling 2"
    cpu_experts = True
    """--expert-compute cpu: GGUF experts (Inkling2MoE._cpu_layout) and NVFP4 experts (Inkling2MoE._cpu_nvfp4)."""
    cpu_expert_pool = True
    """With --expert-compute cpu the GPU share of the gated experts can be a GPU expert pool (ops.expert_pool, the GPU
    expert cache), for GGUF builds and NVFP4 checkpoints."""
    cpu_expert_pool_default = True
    """Family.cpu_expert_pool_default: Inkling 2 Mini UD-IQ2_XXS, 1 V100, --expert-offload 0.5 --expert-compute cpu,
    without and with the cache: prompts of 2K / 32K / 128K / 240K tokens 2580.8 / 3197.5 / 2512.8 / 2025.7 -> 2578.8 /
    3187.5 / 2512.6 / 2025.7 tok/s (within the ranges of the samples), decode of one stream 26 to 58 % faster. The
    NVFP4 checkpoint keeps it off (cpu_expert_pool_nvfp4_default): prompts of 128K tokens 2566.1 -> 2555.9 tok/s, 0.4 %
    slower, outside the ranges of the samples (memory.EXPERT_CACHE)."""
    cpu_expert_pool_nvfp4 = True

    architectures = ("Inkling2LoopForConditionalGeneration", "Inkling2LoopForCausalLM")
    model_types = ("inkling2_loop", "inkling2_loop_text")
    gguf_architectures = {"inkling2_loop": "Inkling2LoopForConditionalGeneration",
                          "inkling2": "Inkling2LoopForConditionalGeneration"}
    """llama.cpp's inkling2_loop and the early inkling2 layout of Inkling 2 Mini (gguf_inkling2.EARLY_ARCHITECTURE)."""
    gguf_tables_on_gpu = True
    gguf_fp16_names = tuple(f"loop_{m}_" for m in ("attn", "k", "v", "mlp"))
    """The message controllers of an early inkling2 file, which can be in GGUF blocks: they load as FP32 values, as
    the F32 controllers of inkling2_loop files (weight_growth counts them from 2 bytes per value)."""
    expert_disk = True
    disk_nvfp4 = True
    """The NVFP4 checkpoints keep offloaded experts in their stacked tensors, the MXFP8 layers too (read as FP16
    values: Inkling2MoE._disk_safetensors)."""
    disk_refused_types = ("F32", "F16", "BF16")
    """Float experts load as FP16 stacks (Inkling2MoE._load_gguf). NVFP4 experts load as the NVFP4 stack, whose GEMM
    tiles the disk tier makes from the blocks as it reads them."""
    own_drafter_whole = True
    """The DSpark drafter of mtp.safetensors runs whole on every GPU (seventy/model/inkling2_dspark.py)."""
    expert_offload = True
    """--expert-offload keeps a share of the experts of Inkling2MoE (seventy/model/moe.py) in host memory: NVFP4
    experts, GGUF experts in blocks (gguf_expert_offloads), and as FP16 values the MXFP8 experts of the checkpoint
    and GGUF float experts."""
    expert_pool = 16
    """16 expert cache slots per layer and run (8 elsewhere): top 8 of 128 experts with 3 runs of the loop core; on 1
    GPU, decode at 1 / 4 / 8 streams with --expert-offload 0.5 went from 37 / 39 / 48 tok/s to 41 / 58 / 70 (two
    rounds), at 0.9 from 15 / 13 / 15 to 20 / 17 / 20, with the same tokens. The loop core's extra slots take
    0.4 GiB (0.9) to 0.8 GiB (0.5) more GPU memory on 1 GPU (memory.loop_pool_bytes)."""

    def row_invariant_gap(self, cfg, kv_dtype: str) -> str | None:
        """None: the row-invariant attention (seventy.ops.inkling.token_attention) takes INT8 and FP16 caches."""
        return None

    def exact_drafts_changes(self, cfg) -> bool:
        """seventy.ops.inkling.attention: the split count and block shape follow the rows of the step."""
        return True

    def row_invariant_tokens(self, cfg) -> int | None:
        """Decode and verify steps of up to seventy.ops.inkling.MAX_ROWS rows per KV head take the attention kernel
        (and its token form); more rows take the prefill attention."""
        from ..ops.inkling import MAX_ROWS

        return MAX_ROWS // max(1, cfg.text.num_heads // cfg.text.num_kv_heads)

    def graph_bytes(self, cfg, tp: int = 1, captures: bool = False, drafter: str | None = None, *,
                    streams: int | None = None, least: bool = False) -> int:
        """Family.graph_bytes: the most that Inkling 2 Mini's CUDA graphs took in starts with 8 streams of the
        official build and 21 GGUF builds: without a drafter 28 to 52 MiB on 1 to 4 GPUs (GRAPHS_PLAIN); with DFlash2
        (its blocks of verify rows and their logits, which split over the GPUs) GRAPHS_DRAFT plus GRAPHS_DRAFT_SPLIT
        over the GPU count; with the own DSpark drafter (drafter "DSpark") GRAPHS_DSPARK_ONE on one GPU and
        GRAPHS_DSPARK on more. least: Family.graph_bytes' least."""
        if least:
            return super().graph_bytes(cfg, tp, captures, drafter, streams=streams, least=True)
        if not captures:
            return GRAPHS_PLAIN
        if drafter == "DSpark":
            return GRAPHS_DSPARK_ONE if tp == 1 else GRAPHS_DSPARK
        return GRAPHS_DRAFT + GRAPHS_DRAFT_SPLIT // tp
    mtp_tokens = 2
    """Drafts per step of the DSpark drafter by default (its pass gives 7; --mtp-tokens 1 to 7). On 1 GPU, temperature
    1, 4 chat prompts of 384 tokens, tokens per second at 1 / 4 / 8 streams: 2 drafts 93.0 to 94.1 / 197.9 / 278.0,
    3 drafts 88.6 / 186.7 / 262.6, 4 drafts 85.4 to 87.1 / 178.9 / 268.3, 5 drafts 86.2 to 87.9 / 181.0 / 265.4,
    7 drafts 72.2 to 82.2 / 178.7 / 263.8 (no drafter 71.7 / 184.3 at 1 / 4 streams): each verify row reads more
    experts, and the accepted tokens of drafts 3 to 7 do not balance that cost."""

    def parse(self, raw, path, generation, yarn_factor):
        """The ModelConfig: the shared TextConfig fields and the Inkling2Config in family_config. The layer types are
        local_attention and global_attention."""
        from ..config import ModelConfig, QuantConfig, TextConfig, UnsupportedModel

        reasons = []
        if yarn_factor:
            reasons.append("YaRN does not apply to Inkling 2 models (no rotary positions)")
        try:
            ic = Inkling2Config.from_raw(raw, generation)
        except (KeyError, ValueError, TypeError) as e:
            raise UnsupportedModel([f"Inkling 2 configuration: {e}"]) from None
        quant = raw.get("quantization_config") or {}
        if quant and quant.get("quant_method") != "modelopt":
            fmt = quant.get("format")
            reasons.append(f"quantization {quant.get('quant_method')}{f' ({fmt})' if fmt else ''} is not supported: "
                           f"seventy reads Inkling 2 models as ModelOpt checkpoints and GGUF files")
        if reasons:
            raise UnsupportedModel(reasons)
        architectures = raw.get("architectures") or ["Inkling2LoopForConditionalGeneration"]
        text = TextConfig(
            hidden_size=ic.hidden_size,
            intermediate_size=ic.moe_intermediate_size,
            num_layers=ic.num_layers,
            layer_types=tuple("local_attention" if ic.is_local(i) else "global_attention"
                              for i in range(ic.num_layers)),
            vocab_size=ic.vocab_size,
            rms_norm_eps=ic.rms_norm_eps,
            num_heads=ic.num_heads,
            num_kv_heads=ic.num_kv_heads,
            head_dim=ic.head_dim,
            max_position_embeddings=ic.max_position_embeddings,
            tie_word_embeddings=False,
            eos_token_ids=ic.eos_token_ids,
            num_experts=ic.num_experts,
            experts_per_token=ic.experts_per_token,
            moe_intermediate_size=ic.moe_intermediate_size,
            shared_expert_intermediate_size=0,
            norm_topk_prob=True,
            family=self.name,
            family_config=ic,
        )
        try:
            vision = vision_config(raw)
        except ValueError as e:
            raise UnsupportedModel([f"Inkling 2 configuration: {e}"]) from None
        if vision is not None and path is not None:
            from ..config import is_gguf_folder
            from ..gguf_inkling2 import vision_projector

            if is_gguf_folder(path) and vision_projector(path) is None:
                vision = None
        return ModelConfig(path=path, architecture=architectures[0], text=text, vision=vision,
                           quant=QuantConfig(method="modelopt" if quant else "bf16"),
                           image_token_id=int(raw.get("image_token_id", IMAGE_TOKEN_ID)) if vision else None,
                           video_token_id=None, vision_start_token_id=None, vision_end_token_id=None)

    def kernel_problems(self, cfg) -> list[str]:
        """Head sizes other than 128 (the attention kernels)."""
        ic = cfg.text.family_config
        return [f"layer {i}: head size {ic.heads(i)[2]} (the attention kernels take 128)"
                for i in range(ic.num_layers) if ic.heads(i)[2] != 128]

    def text_model(self, cfg) -> type:
        from ..model.inkling2 import Inkling2TextModel

        return Inkling2TextModel

    def cache_layout(self, text, tp=1, rank=None, extra_attention_layers=(), kv_split=1, device_type="cuda"):
        """Per layer visit (module docstring): "local" (FP16 rings on CUDA) or "global" KV caches and the four
        convolution histories, for the KV heads of the rank (kv_heads_of_rank; rank None: the fullest rank)."""
        ic = text.family_config
        lags = ic.conv_kernel - 1
        local_dtype = KV_FORMAT
        if device_type == "cuda":
            local_dtype = "float16"
        hidden = (StateSpec("conv_attn", (ic.hidden_size, lags), ACTIVATION, "window"),
                  StateSpec("conv_mlp", (ic.hidden_size, lags), ACTIVATION, "window"))
        layers = []
        for layer, p in ic.visits():
            d = ic.heads(layer)[2]
            heads = kv_heads_of_rank(ic, layer, tp, rank)
            if ic.is_local(layer):
                spec = KVSpec("local", heads, d, window=ic.window, dtype=local_dtype)
            else:
                spec = KVSpec("global", heads, d)
            states = tuple(StateSpec(f"conv_{m}", (heads * d, lags), ACTIVATION, "window") for m in "kv") + hidden
            layers.append(LayerCache(ic.cache_index(layer, p), (spec,), states))
        return CacheLayout(tuple(sorted(layers, key=lambda c: c.index)))

    def gpu_path_expert_layers(self, path) -> frozenset[int]:
        """The MXFP8 expert layers of a checkpoint (mxfp8_expert_layers): Inkling2MoE computes them on the GPU path
        with --expert-compute cpu (the CPU reads NVFP4 stacks only, Inkling2MoE._cpu_nvfp4)."""
        if path is None:
            return frozenset()
        return mxfp8_expert_layers(path)

    def expert_visits(self, cfg) -> dict[int, int]:
        """The layers of the loop core, each with loop_passes runs per token."""
        ic = cfg.text.family_config
        if ic.loop_passes < 2:
            return {}
        return {i: ic.loop_passes for i in range(ic.loop_start, min(ic.loop_end, ic.num_layers))}

    def layer_kind(self, cfg, index: int) -> str:
        """local_attention or global_attention, "+loop" for the layers of the loop core (3 visits each), and
        "+mxfp8" for the layers whose experts the checkpoint stores in MXFP8 (layers 20 to 23 of Inkling-2-Mini: the
        GPU keeps them in FP16, more than three times the bytes of the NVFP4 experts)."""
        ic = cfg.text.family_config
        loop = ic.loop_passes > 1 and ic.loop_start <= index < ic.loop_end
        mx = cfg.path is not None and index in mxfp8_expert_layers(cfg.path)
        return cfg.text.layer_types[index] + ("+loop" if loop else "") + ("+mxfp8" if mx else "")

    def mtp_ring_bytes(self, path, tp: int = 1) -> int:
        """The FP16 key and value rings of the DSpark drafter in mtp.safetensors (mtp_config of config.json) and its
        FP32 Markov context, as Inkling2Drafter.ring_bytes_per_slot: rings of the longest window that a drafter layer
        reads (SEVENTY_INKLING_DRAFT_WINDOW, default 4096) plus a block, in steps of 16 positions. memory.UnreadableFile
        when config.json or its mtp_config cannot be read (the plan then names it instead of counting no rings)."""
        try:
            m = json.loads((Path(path) / "config.json").read_text()).get("mtp_config") or {}
            block = int(m.get("block_size", 8))
            window = max(int(os.environ.get("SEVENTY_INKLING_DRAFT_WINDOW", "4096")),
                         int(m.get("sliding_window_size", 1024)))
            ring = -(-(window + block) // 16) * 16
            rings = 2 * int(m["num_hidden_layers"]) * ring * int(m["num_key_value_heads"]) * int(m.get("head_dim", 128))
            return rings * 2 + 4 * int(m["hidden_size"])
        except (OSError, ValueError, KeyError, TypeError) as e:
            from ..memory import UnreadableFile

            raise UnreadableFile(f"the DSpark drafter configuration (mtp_config of {Path(path) / 'config.json'}) "
                                 f"cannot be read ({type(e).__name__}: {e})") from e

    def layer_peak_bytes(self, cfg, rows: int, tp: int = 1, captures: bool = False, gguf: bool = False,
                         scaled: bool = False, *, tower: bool = False, least: bool = False) -> int:
        """Family.layer_peak_bytes: the larger of the two peaks of a prompt step, from the tensors that the engine's
        allocations showed alive there (rank 0, 8192 rows), plus the captured features of 5 layers for a drafter (FP16;
        DFlash2 on Inkling reads 4: 144 MiB measured, 180 counted). The loop core (message gates, mixes, short
        convolutions and the block's streams: LOOP_CORE_THIRDS / 3 bytes per hidden value of each row; 2130 MiB measured
        on 2 to 4 GPUs) does not depend on the GPU count. The MoE layer holds, besides the block's tensors of each row
        (MOE_ROW_VALUE and 8 / 3 bytes per hidden value and MOE_ROW_BYTES), for each (token, expert) pair of the rank's
        experts in slots of 64 (moe.Inkling2MoE._large) one buffer (moe.prompt_rows) for the gate and up values (FP16,
        or FP32 when the experts have .scale factors: scaled) with their copy in [gate | up] order (interleaved rows;
        counted for every build without .scale factors) and then for the FP32 output of the down projection, the
        larger of the two, and the SwiGLU product (FP16), with .scale factors also the FP16 copy of the gate and up
        values that the activation reads. Before moe.prompt_rows each had a buffer of its own: 2325 MiB measured on
        one GPU with 65,536 pairs (2611 with .scale factors), the peak there; now 2145 MiB (2433 with .scale factors)
        by this count, 14 MiB above the loop core without .scale factors (the 2026-12-31 starts without a drafter
        peaked in the loop core: 2,233,805,312 bytes and the block tables, LOOP_CORE_THIRDS 54,784 more). The pairs
        of a GPU are its share of the step's pairs: the buffers have no rows for the slots' padding
        (kernels.moe_plan_large counts the local pairs), and the profile with spread tokens (Engine._measure_reserve)
        gave the same 65,536 pairs on one GPU. The captured features count at the loop core's peak only: at the MoE
        layer's peak the layers that a drafter reads hold no buffer of their own (the forward keeps references to the
        layer inputs), and UD-IQ1_S with DFlash2 on one GPU peaked there at 2,543,150,592 bytes (2026-12-31), this
        count 7.2 MiB more. least: the loop core and the captured features only. The MoE layer's row count is the most
        that a start measured there, and the official build without a drafter on one GPU peaked in the loop core
        below it: 2,235,902,464 bytes, this MoE count 12.2 MiB more (2026-12-31 and 2027-01-01)."""
        t, fc = cfg.text, cfg.text.family_config
        h, inter = t.hidden_size, fc.moe_intermediate_size
        core = rows * h * LOOP_CORE_THIRDS // 3 + rows * STEP_ROW_BYTES
        if least:
            return core + (rows * h * 10 if captures else 0)
        pairs = -(-rows * fc.experts_per_token // tp)
        pair = max(8 * inter, 4 * h) + (4 * inter if scaled else 0) + 2 * inter
        moe = rows * (h * MOE_ROW_VALUE + h * 8 // 3 + MOE_ROW_BYTES + STEP_ROW_BYTES) + pairs * pair
        return max(core + (rows * h * 10 if captures else 0), moe)

    def vision_peak_bytes(self, cfg, max_image_pixels: int | None, tp: int = 1, row_invariant: bool | None = None
                          ) -> int:
        """Family.vision_peak_bytes: the tensors of Inkling's vision tower (model.inkling_vision.InklingVisionTower on
        the fused kernels) alive at its peak, the GELU of a block's MLP on its first chunk of VISION_CHUNK rows, on
        rank 0 (the most heads and MLP columns), for the engine's probe image (largest_image_size). For each row (the
        patches and the class token): the FP32 residual stream, the rotary cos and sin (FP32, head size), and the
        attention output and the next block's q, k and v of the rank's heads (FP16). For each row of the chunk: its
        attention output (FP16), the FP32 out_proj output, the FP16 LayerNorm rows, and the fc1 output and its GELU
        (FP16, the rank's MLP columns). cuBLAS's workspace (CUBLAS_WORKSPACE) and cuBLASLt's
        (CUBLASLT_WORKSPACE, for the GEMMs with a bias). On more than one GPU, the image's pixels (uint8), which rank
        0 broadcasts, and the sum of the fc2 output over the GPUs when it holds more: for each row of the chunk its
        attention output and GELU (FP16), the out_proj and fc2 outputs (FP32) and the temporaries of the
        all-reduce (all_reduce_bytes). Each tensor in whole allocation blocks (allocation_bytes). The tower code on
        the engine's allocator (expandable segments) measured exactly this count for the 4120 x 4120 probe on 1 to 4
        GPUs: 653,425,664, 492,778,496, 437,134,336 and 386,993,152 bytes (row-invariant mode: 653,425,664,
        526,332,928, 490,242,048 and 424,741,888; the old code's peaks with this method equal those of engine starts
        with DFlash2 on 1, 2 and 4 GPUs)."""
        from ..split import balanced

        v = cfg.vision
        d, inter, head, p = v.hidden_size, v.intermediate_size, v.hidden_size // v.num_heads, v.patch_size
        width, height = largest_image_size(p * v.spatial_merge_size, v.max_image_size, max_image_pixels)
        h, w = height // p, width // p
        total = h * w + 1
        rows = min(total, VISION_CHUNK)
        h0, h1 = balanced(v.num_heads, tp, 0)
        i0, i1 = balanced(inter, tp, 0, 8 if inter % 8 == 0 else 1)
        heads, columns = (h1 - h0) * head, i1 - i0
        base = [total * d * 4, total * head * 4, total * head * 4] + [total * heads * 2] * 4 + [
            rows * heads * 2, CUBLAS_WORKSPACE, CUBLASLT_WORKSPACE] + ([width * height * 3] if tp > 1 else [])
        gelu = [rows * d * 4, rows * d * 2, rows * columns * 2, rows * columns * 2]
        peak = sum(allocation_bytes(n) for n in base + gelu)
        if tp > 1:
            summed = [rows * columns * 2, rows * d * 4, rows * d * 4] + all_reduce_bytes(rows * d, tp, row_invariant)
            peak = max(peak, sum(allocation_bytes(n) for n in base + summed))
        return peak

    def largest_image(self, cfg, max_image_pixels: int | None) -> tuple[int, int]:
        """Family.largest_image: the engine's probe image (largest_image_size: 4120 x 4120 pixels, 10,609 tokens by
        default)."""
        v = cfg.vision
        tile = v.patch_size * v.spatial_merge_size
        width, height = largest_image_size(tile, v.max_image_size, max_image_pixels)
        return width * height, (width // tile) * (height // tile)

    def gguf_scaled_experts(self, path) -> bool:
        """Family.gguf_scaled_experts: a layer's gate and up experts in GGUF blocks (not NVFP4, which takes its .scale
        as its alpha) with a .scale tensor, as moe.Inkling2MoE._load_gguf keeps them (gguf_scale)."""
        from ..config import is_gguf_folder
        from ..gguf import header, model_files

        if path is None or not is_gguf_folder(path):
            return False
        tensors = {name: kind for f in model_files(path)[0] for name, _, kind, _ in header(f).tensors}
        return any(name.endswith("ffn_gate_up_exps.weight") and kind != "NVFP4" and gguf_expert_offloads(kind)
                   and name[: -len("weight")] + "scale" in tensors for name, kind in tensors.items())

    def weight_growth(self, cfg, path, tp: int = 1, mtp: bool = False, routed: int | None = None,
                      offload: float = 0.0) -> int:
        """Family.weight_growth, on every GPU: the message gates of the loop core (model.inkling2.MessageGate: four
        per layer, each a down [gate_rank, 2 x hidden] and a forget and a gain [hidden, gate_rank]) in FP32 and the
        layer's stacked copies of them in FP32 and BF16 for the gate kernels (10 bytes per value), and each MoE
        layer's router in FP32 with its FP16 copy (moe.Inkling2MoE._fp16_router: 6 bytes per value); the files hold
        both at 2 bytes per value (BF16, or GGUF F32 as memory.gguf_gpu_bytes counts it). The embedding table
        (model.inkling2.Inkling2TextModel.embed: FP16, whole on every GPU; the files count it at 2 bytes per value,
        gguf_tables_on_gpu). Also the FP32 row factors
        of a GGUF folder's NVFP4 experts (gguf_nvfp4_factor_bytes, split with the experts: 47 MB for unsloth's
        UD-Q4_K_XL) and the small FP32 tensors (SMALL_FP32). lmstudio-community's Q4_K_M on one GPU without offload
        (a census of its GPU tensors): 18.911 GB allocated where the files count 18.605 GB; the gates 0.226 GB and
        the routers 0.028 GB of the difference, the Q8_0 experts' row padding 0.028 GB (memory.gguf_stack_bytes)."""
        ic = cfg.text.family_config
        h = cfg.text.hidden_size
        gates = (ic.loop_end - ic.loop_start) * 16 * ic.gate_rank * h if ic.loop_passes > 1 else 0
        router = ic.num_layers * ic.num_experts * h
        embed = 2 * cfg.text.vocab_size * h
        return (10 * gates - 2 * gates // tp + 6 * router - 2 * router // tp + gguf_nvfp4_factor_bytes(path) // tp
                + embed - embed // tp + self.uneven_bytes(cfg, path, tp, routed) + SMALL_FP32)

    def own_drafter_growth(self, cfg, path) -> int:
        """Family.own_drafter_growth: the folded Markov head of the DSpark drafter (model.inkling2_dspark
        DSparkDrafter._fold: the target's head times the file's hidden_out, [vocabulary, markov_rank] in FP16 and
        the bias [vocabulary] in FP32, whole on every GPU), which mtp.safetensors and an unsloth GGUF drafter file do
        not hold (a mainline GGUF drafter file holds it, gguf_drafter.InklingDraftGGUF.folded). 0.10 GB for the
        official drafter: with it, the official build's start on one V100 measured 0.70 GB of drafter, the estimate
        0.69 GB."""
        import json

        from ..config import GGUF_DRAFTER_SAFETENSORS
        from ..gguf_drafter import InklingDraftGGUF, markov_context_file

        p = Path(path)
        try:
            rank = int(json.loads((p / "config.json").read_text())["mtp_config"]["markov_rank"])
        except (OSError, ValueError, KeyError, TypeError):
            return 0
        own = any((p / name).is_file() for name in GGUF_DRAFTER_SAFETENSORS) or not any(p.glob("*.gguf"))
        if not own:
            f = markov_context_file(p)
            if f is None or InklingDraftGGUF(p).folded:
                return 0
        vocab = cfg.text.vocab_size
        return vocab * rank * 2 + vocab * 4

    def uneven_bytes(self, cfg, path, tp: int, routed: int | None = None) -> int:
        """What the fullest of tp GPUs keeps beyond an equal share when the split is not even (3 GPUs): the
        attention projections of its KV heads and their query heads (split.max_head_split: 3 of 8 KV heads) and its
        routed experts (split.balanced: 43 of 128), each from the bytes of the files (ATTENTION_PROJECTIONS,
        memory.routed_expert_bytes; without a folder, the catalog, from the shapes at 2 bytes per value, the experts
        from routed, the catalog fact routed_size, when given); the output
        head's rows (split.VOCAB_ALIGN units) and the vision tower's attention heads (6 of 16) and MLP columns, FP16
        in every format. The official build on 3 GPUs: 0.12 GB."""
        from ..split import VOCAB_ALIGN, balanced, max_head_split

        t, ic = cfg.text, cfg.text.family_config
        kv, _ = max_head_split(t.num_heads, t.num_kv_heads, tp)
        e0, e1 = balanced(ic.num_experts, tp, 0)
        v0, v1 = balanced(t.vocab_size, tp, 0, VOCAB_ALIGN)
        head = 2 * t.vocab_size * t.hidden_size
        out = int(head * (v1 - v0) / t.vocab_size) - head // tp
        v = cfg.vision
        if v is not None:
            h0, h1 = balanced(v.num_heads, tp, 0)
            i0, i1 = balanced(v.intermediate_size, tp, 0, 8 if v.intermediate_size % 8 == 0 else 1)
            attn = 2 * v.depth * 4 * v.hidden_size * v.hidden_size
            mlp = 2 * v.depth * 2 * v.hidden_size * v.intermediate_size
            out += (int(attn * (h1 - h0) / v.num_heads) - attn // tp
                    + int(mlp * (i1 - i0) / v.intermediate_size) - mlp // tp)
        if kv * tp == t.num_kv_heads and (e1 - e0) * tp == ic.num_experts:
            return out
        if path is not None:
            attention, experts = self.split_part_bytes(path)
        else:
            h, d = t.hidden_size, t.head_dim
            attention = 2 * ic.num_layers * h * d * (3 * t.num_heads + 2 * t.num_kv_heads)
            experts = routed or 2 * ic.num_layers * ic.num_experts * 3 * h * t.moe_intermediate_size
        return (out + int(attention * kv / t.num_kv_heads) - attention // tp
                + int(experts * (e1 - e0) / ic.num_experts) - experts // tp)

    @per_folder_state
    def split_part_bytes(self, path) -> tuple[int, int]:
        """(bytes of the attention projections (ATTENTION_PROJECTIONS), bytes of the routed experts
        (memory.routed_expert_bytes)) in the files of the model folder path, as uneven_bytes counts them; read once
        per state of the folder's files (folder_cache.per_folder_state)."""
        from ..memory import _tensor_bytes, routed_expert_bytes

        return (_tensor_bytes(path, lambda name: ATTENTION_PROJECTIONS.search(name) is not None),
                routed_expert_bytes(path))

    def drafter_layers(self, cfg) -> tuple[int, int]:
        """(layer visits, layer visits): a drafter reads the inputs of layer visits (Inkling2Config.visits order) and
        the final-normed hidden state at the index after the last visit (Inkling2TextModel.forward)."""
        visits = len(cfg.text.family_config.visits())
        return visits, visits

    def gguf_problem(self, metadata: dict) -> str | None:
        """Family.gguf_problem, and an inkling2 file without a looped core that its visits hold
        (gguf_inkling2.early_problem)."""
        from ..gguf_inkling2 import early_problem

        return super().gguf_problem(metadata) or early_problem(metadata)

    def gguf_checkpoint(self, path: Path):
        """gguf_inkling2.Inkling2GGUFCheckpoint (llama.cpp's inkling2_loop and the early inkling2 layout)."""
        from ..gguf_inkling2 import Inkling2GGUFCheckpoint

        return Inkling2GGUFCheckpoint(path)

    def folder_has_mtp(self, path: Path) -> bool | None:
        """The DSpark drafter in mtp.safetensors, or in a GGUF file of it beside a GGUF model
        (gguf_drafter.markov_context_file), with mtp_config in config.json."""
        import json

        from ..gguf_drafter import markov_context_file

        p = Path(path)
        try:
            raw = json.loads((p / "config.json").read_text())
        except (OSError, ValueError):
            return False
        own = (p / "mtp.safetensors").is_file() or markov_context_file(p) is not None
        return own and bool(raw.get("mtp_config"))

    def mtp_drafter(self, model_path, model, device, dtype, par, tokens):
        """The DSpark drafter of mtp.safetensors (seventy/model/inkling2_dspark.py); it drafts block - 1 tokens."""
        from ..model.inkling2_dspark import Inkling2Drafter

        return Inkling2Drafter(model_path, model, device, dtype, par=par, num_slots=0, drafts=tokens)

    def tokenizer_file(self, path: Path) -> Path:
        return Path(path) / "tokenizer.json"

    def chat(self, model_path: Path, cfg) -> ChatSetup:
        """The checkpoint's chat template and the message parser of seventy/api/inkling2_chat.py; a thinking budget
        ends the thinking message with <|end_message|>."""
        from ..api.chat import ChatTemplate
        from ..api.inkling2_chat import END_MESSAGE, Inkling2Parser, prompt_encoder

        tokenizer, prompt, images = prompt_encoder(Path(model_path), getattr(cfg, "vision", None),
                                                   getattr(cfg, "image_token_id", None))
        end = tokenizer.token_to_id(END_MESSAGE)
        return ChatSetup(tokenizer=tokenizer, prompt=prompt, parser=lambda reasoning, tools: Inkling2Parser(),
                         closing=((end,), end) if end is not None else ((), -1), images=images,
                         reply_format="inkling", prompt_options=ChatTemplate(model_path).prompt_options())

    def vision_tower(self, cfg, ckpt, device, par, precision: str = "fp16"):
        """The Inkling vision tower (seventy.model.inkling_vision.InklingVisionTower), or None when the checkpoint has
        no vision tensors. precision: fp16 only (Family.vision_precisions)."""
        from ..model.inkling_vision import PREFIX, InklingVisionTower

        if not ckpt.names(f"{PREFIX}backbone."):
            return None
        return InklingVisionTower(cfg.vision, ckpt, device, par=par, prefix=PREFIX)

    def vision_probes(self, cfg, model_path, max_image_pixels):
        """The largest image the server takes (seventy.multimodal.InklingSettings.largest: whole tiles with the most
        tokens or a few more, 4,096 pixels a side or max_image_pixels), whose peak the engine takes as is, and its
        padded area."""
        import numpy as np

        from .. import multimodal

        v = cfg.vision
        tile = v.patch_size * v.spatial_merge_size
        settings = multimodal.InklingSettings(tile, v.max_image_size, max_image_pixels)
        width, height = settings.largest()
        return [np.zeros((height, width, 3), dtype=np.uint8)], width * height

    def panel_details(self, cfg) -> dict:
        """The loop core, the attention window, the DSpark drafter and the reasoning efforts of the chat
        template (without one it takes 0.9, the level of high)."""
        from ..api.inkling2_chat import EFFORTS

        ic = cfg.text.family_config
        return {"loop": f"layers {ic.loop_start}-{ic.loop_end - 1} x {ic.loop_passes}", "window": ic.window,
                "mtp_name": "DSpark drafter (mtp.safetensors or its GGUF file)", "mtp_tokens_fixed": False,
                "efforts": {"values": list(EFFORTS), "default": "high", "default_label": "high"},
                "thinking": "effort", "preserve": False}

    def split_problems(self, cfg, tp: int) -> list[str]:
        """tp_problems: every GPU keeps whole KV heads and at least one expert."""
        return tp_problems(cfg.text.family_config, tp)

    def split_counts(self, cfg) -> list[tuple[str, int]]:
        ic = cfg.text.family_config
        return [("attention heads", ic.num_heads), ("KV heads", ic.num_kv_heads)]

    def lora_names(self, raw: dict):
        """The LoRA names of Inkling 2: the names of the checkpoint (layers.N.attn.wq_du after model.llm.), the
        names of the Hugging Face port (self_attn.q_proj.linear; the output gate self_attn.o_proj.gate_proj, as
        llama.cpp's converter reads them), the GGUF names of gguf_inkling2, and the routed experts as gate, up and
        down (the port's fused gate_up_proj and the GGUF ffn_gate_up_exps hold the gate rows, then the up rows)."""
        from .. import gguf_inkling2
        from ..lora import INKLING_VISION, NameMap, table_places, with_vision

        t = raw.get("text_config") or raw
        inter = int(t.get("intermediate_size") or 0)
        linear = ("attn.wq_du", "attn.wk_dv", "attn.wv_dv", "attn.wo_ud", "attn.gate_attn", "attn.wr_du",
                  "attn.attn_sink_proj")
        native = {m: (m, "linear") for m in linear} | {"mlp.gate": ("mlp.gate", "router")}
        port = {"self_attn.q_proj.linear": "attn.wq_du", "self_attn.k_proj.linear": "attn.wk_dv",
                "self_attn.v_proj.linear": "attn.wv_dv", "self_attn.r_proj.linear": "attn.wr_du",
                "self_attn.o_proj.linear": "attn.wo_ud", "self_attn.o_proj.gate_proj": "attn.gate_attn",
                "self_attn.sink_proj": "attn.attn_sink_proj"}
        fused = {"mlp.experts": "mlp.experts", "mlp.experts.base_layer": "mlp.experts"}
        top = {"embed_tokens": ("embed", "embedding"), "embed": ("embed", "embedding"), "lm_head": ("unembed", "head"),
               "unembed": ("unembed", "head")}
        peft = with_vision(table_places(native | {r: native[m] for r, m in port.items()}, top=top, fused=fused),
                           INKLING_VISION)
        tables = {k[:-7]: native[v[:-7]] for k, v in gguf_inkling2._LAYER.items()
                  if k.endswith(".weight") and v.endswith(".weight") and v[:-7] in native}

        def splits(rest, pair):
            if rest != "ffn_gate_up_exps":
                return None
            return [("mlp.experts", "experts", 0, inter, "gate"), ("mlp.experts", "experts", inter, 2 * inter, "up")]

        gguf_places = table_places(tables, {"ffn_down_exps": ("mlp.experts", "down")},
                                   {"token_embd": ("embed", "embedding"), "output": ("unembed", "head")},
                                   splits=splits, suffix=".weight")
        return NameMap(peft, gguf_places, prefixes=("model.language_model.", "model.llm.", "model.", "language_model."),
                       experts=int(t.get("n_routed_experts") or 0), hidden=int(t["hidden_size"]), inter=inter)


FAMILY = Inkling2Family()
