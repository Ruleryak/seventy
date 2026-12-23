"""The inkling2 family: Inkling 2 models (Inkling2LoopForConditionalGeneration, model_type inkling2_loop, for example
thinkingmachines/Inkling-2-Mini). The text model is seventy/model/inkling2.py; its module docstring describes the
architecture.

Cache layout: each layer visit has a cache index (config.LoopSpec.visit_index: the layer in the first pass, p * 1000 +
layer in pass p of the loop core). A local visit keeps a windowed KV cache ("local", a ring of window + 64 rows per
state slot), FP16 on CUDA (INT8 keys and values of the local visits put errors of 1 to 1.5 nats into a few early
positions; FP16 keeps them under 0.3 nats); SEVENTY_INKLING_LOCAL_KV=kv gives the rings the engine's KV format. A
global visit keeps a paged KV cache ("global") in the engine's KV format (INT8 by default). Every visit keeps the last
conv_kernel - 1 inputs of its four short convolutions, oldest first, in the activation dtype: "conv_k" and "conv_v"
[KV heads x head size, 3], "conv_attn" and "conv_mlp" [hidden, 3] (the layout of the attention ops of
seventy/ops/inkling.py).

Images: the vision tower of config.json's vision_config (seventy/model/inkling_vision.py); the chat template's image
token (200054) becomes one token per 40 x 40 pixel tile (seventy/api/inkling2_chat.py, seventy.multimodal)."""

from __future__ import annotations

import functools
import json
import os
from dataclasses import dataclass
from pathlib import Path

from . import ACTIVATION, KV_FORMAT, CacheLayout, ChatSetup, Family, KVSpec, LayerCache, StateSpec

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
"""GGUF float types. Inkling2MoE loads float experts as FP16 stacks, and they stay on the GPUs with --expert-offload."""


def gguf_expert_offloads(kind: str) -> bool:
    """Whether --expert-offload can move Inkling 2 GGUF experts of a type to host memory: NVFP4 (an NVFP4 stack) and
    every other block type that seventy.gguf reads (Inkling2MoE keeps them in their blocks for the GGUF kernels). The
    loader (Inkling2MoE._load_gguf) and the memory estimate (gguf_gpu_expert_layers) use this one rule."""
    from ..gguf import BLOCKS

    return kind in BLOCKS and kind not in GGUF_FLOAT_TYPES


def gguf_gpu_expert_layers(path: str | Path) -> frozenset[int]:
    """The layers of a GGUF folder with a routed expert tensor (blk.N.ffn_*_exps.weight) of a type that
    gguf_expert_offloads refuses, from the file headers: their experts stay on the GPUs."""
    from .. import gguf

    out = set()
    for f in gguf.model_files(path)[0]:
        for name, _, kind, _ in gguf.header(f).tensors:
            parts = name.split(".")
            if (len(parts) == 4 and parts[0] == "blk" and parts[2].endswith("_exps") and parts[3] == "weight"
                    and not gguf_expert_offloads(kind)):
                out.add(int(parts[1]))
    return frozenset(out)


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


class Inkling2Family(Family):
    """The inkling2 family (module docstring)."""

    name = "inkling2"
    title = "Inkling 2"
    architectures = ("Inkling2LoopForConditionalGeneration", "Inkling2LoopForCausalLM")
    model_types = ("inkling2_loop", "inkling2_loop_text")
    gguf_architectures = {"inkling2_loop": "Inkling2LoopForConditionalGeneration"}
    gguf_tables_on_gpu = True
    own_drafter_whole = True
    """The DSpark drafter of mtp.safetensors runs whole on every GPU (seventy/model/inkling2_dspark.py)."""
    expert_offload = True
    """--expert-offload keeps a share of the experts of Inkling2MoE (seventy/model/moe.py) in host memory: NVFP4
    experts and GGUF experts in blocks (gguf_expert_offloads). The MXFP8 experts of the checkpoint and GGUF float
    experts (FP16 on the GPUs) stay (gpu_expert_layers)."""
    expert_pool = 16
    """16 expert cache slots per layer and run (8 elsewhere): top 8 of 128 experts with 3 runs of the loop core; on 1
    GPU, decode at 1 / 4 / 8 streams with --expert-offload 0.5 went from 37 / 39 / 48 tok/s to 41 / 58 / 70 (two
    rounds), at 0.9 from 15 / 13 / 15 to 20 / 17 / 20, with the same tokens. The loop core's extra slots take
    0.4 GiB (0.9) to 0.8 GiB (0.5) more GPU memory on 1 GPU (memory.loop_pool_bytes)."""
    graph_reserve = 192 << 20
    """Family.graph_reserve: Inkling 2 Mini's CUDA graphs took 0.145 to 0.174 GiB in starts on 1 and 2 GPUs with and
    without the DFlash2 drafter."""
    mtp_tokens = 2
    """Drafts per step of the DSpark drafter by default (its pass gives 7; --mtp-tokens 1 to 7). On 1 GPU, 1 stream,
    temperature 1: 2 drafts 85.4 tokens per second, 7 drafts 66.0, no drafter 71.4 (the later drafts are seldom
    accepted, and each verify row adds experts)."""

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
        if device_type == "cuda" and os.environ.get("SEVENTY_INKLING_LOCAL_KV", "fp16") != "kv":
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

    def gpu_expert_layers(self, path) -> frozenset[int]:
        """The layers whose experts stay on the GPUs with --expert-offload: in a checkpoint the MXFP8 layers
        (mxfp8_expert_layers, FP16 on the GPUs); in a GGUF folder the layers with an expert projection in a float
        type (gguf_gpu_expert_layers)."""
        if path is None:
            return frozenset()
        from ..config import is_gguf_folder

        return gguf_gpu_expert_layers(path) if is_gguf_folder(path) else mxfp8_expert_layers(path)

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

    def activation_bytes(self, cfg, rows: int, tp: int = 1, gguf: bool = False) -> int:
        """112 bytes per hidden value of each row: the FP32 block sums, the stream and the short convolutions of a
        prompt step. Fitted to a start of Inkling-2-Mini on one GPU (prompt step of 8192 rows: 2.27 GiB, of which the
        shared terms of memory.activation_estimate are 0.31 GiB)."""
        return rows * cfg.text.hidden_size * 112

    def weight_growth(self, cfg, path, tp: int = 1, mtp: bool = False) -> int:
        """Family.weight_growth, on every GPU: the message gates of the loop core (model.inkling2.MessageGate: four
        per layer, each a down [gate_rank, 2 x hidden] and a forget and a gain [hidden, gate_rank]) in FP32 and the
        layer's stacked copies of them in FP32 and BF16 for the gate kernels (10 bytes per value), and each MoE
        layer's router in FP32 with its FP16 copy (moe.Inkling2MoE._fp16_router: 6 bytes per value); the files hold
        both at 2 bytes per value (BF16, or GGUF F32 as memory.gguf_gpu_bytes counts it). Also the FP32 row factors
        of a GGUF folder's NVFP4 experts (gguf_nvfp4_factor_bytes, split with the experts: 47 MB for unsloth's
        UD-Q4_K_XL) and the small FP32 tensors (SMALL_FP32). lmstudio-community's Q4_K_M on one GPU without offload
        (a census of its GPU tensors): 18.911 GB allocated where the files count 18.605 GB; the gates 0.226 GB and
        the routers 0.028 GB of the difference, the Q8_0 experts' row padding 0.028 GB (memory.gguf_stack_bytes)."""
        ic = cfg.text.family_config
        h = cfg.text.hidden_size
        gates = (ic.loop_end - ic.loop_start) * 16 * ic.gate_rank * h if ic.loop_passes > 1 else 0
        router = ic.num_layers * ic.num_experts * h
        return (10 * gates - 2 * gates // tp + 6 * router - 2 * router // tp + gguf_nvfp4_factor_bytes(path) // tp
                + SMALL_FP32)

    def drafter_layers(self, cfg) -> tuple[int, int]:
        """(layer visits, layer visits): a drafter reads the inputs of layer visits (Inkling2Config.visits order) and
        the final-normed hidden state at the index after the last visit (Inkling2TextModel.forward)."""
        visits = len(cfg.text.family_config.visits())
        return visits, visits

    def gguf_checkpoint(self, path: Path):
        """gguf_inkling2.Inkling2GGUFCheckpoint (llama.cpp's inkling2_loop)."""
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
        """Square images of 48 and 64 tokens a side (1920 and 2560 pixels; the tower's memory grows linearly with
        the pixels above them), or the largest image alone when it is smaller; and the padded area of the largest
        image the server takes (seventy.multimodal.InklingSettings: 4096 pixels a side, or max_image_pixels)."""
        import numpy as np

        from .. import multimodal

        v = cfg.vision
        tile = v.patch_size * v.spatial_merge_size
        settings = multimodal.InklingSettings(tile, v.max_image_size, max_image_pixels)
        largest = settings.max_tokens() * tile * tile
        sides = [n * tile for n in (48, 64)]
        if largest <= sides[0] ** 2:
            width, height = settings.largest()
            return [np.zeros((height, width, 3), dtype=np.uint8)], largest
        return [np.zeros((s, s, 3), dtype=np.uint8) for s in sides], largest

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


FAMILY = Inkling2Family()
