"""Model families: what each architecture that seventy serves declares, so that the engine, the memory model, the API
process and the control panel do not assume one architecture (no PyTorch import: the control panel uses it too).

A family is one module in this package with one Family subclass. FAMILY_MODULES lists the modules; the registry
imports them at the first lookup. A family declares:

- how it recognizes a checkpoint: the architectures and model types of a Hugging Face config.json (recognizes), or
  a raw configuration that it reads from a folder without config.json (folder_config);
- how it parses the raw configuration into the engine's ModelConfig (parse): the shared TextConfig fields, with
  TextConfig.family set to the family's name and its own sub-configuration in TextConfig.family_config;
- its text model class (text_model) and its MTP drafter (mtp_drafter);
- its cache layout (cache_layout): per layer, the KV caches and the per-sequence states that the engine cache
  (seventy.engine.cache.ModelCache) allocates and that the memory model (seventy.memory) counts;
- its chat encoding, reasoning parser and tool-call parser for the API process (chat);
- its panel check and display information (kernel_problems, panel_details, tokenizer_file);
- its GGUF architecture names (gguf_architectures);
- its vision tower (vision_tower) and the images that measure the tower's memory (vision_probes).
"""

from __future__ import annotations

import importlib
import json
import threading
from dataclasses import dataclass
from pathlib import Path

FAMILY_MODULES = ("qwen", "nemochonk", "minicpm5", "inkling2", "llama")
"""The modules of this package that hold a family, in lookup order."""

KV_FORMAT = "kv"
"""Data type name of a cache in the engine's KV format (KV_FORMATS)."""
KV_FORMATS = ("int8", "int8g32", "fp16")
"""The engine's KV cache formats (--kv-cache-dtype): int8, INT8 with one FP32 scale per token and head; int8g32, INT8
with one BF16 scale per group of KV_GROUP values of each head; fp16. Family.kv_formats gives the ones that a model's
attention kernels read."""
KV_GROUP = 32
"""Values per scale of the int8g32 format."""
ACTIVATION = "act"
"""Data type name of a cache in the activation data type (FP16 on the GPU)."""
WINDOW_SLACK = 64
"""Rows that a windowed KV cache keeps beyond its window: the most rows of a speculative verify step (64)."""
VISION_CHUNK = 4096
"""Rows per chunk of the row-wise work of the vision towers (model.vision.CHUNK)."""
CUBLAS_WORKSPACE = 8_519_680
"""Bytes of the cuBLAS workspace that PyTorch takes from its allocator at the first GEMM of a stream (2 x 4 MiB and
8 x 16 KiB: the default of CUBLAS_WORKSPACE_CONFIG); the vision towers' peaks hold it."""
CUBLASLT_WORKSPACE = 1 << 20
"""Bytes of the cuBLASLt workspace that PyTorch takes from its allocator for a GEMM with a bias (1 MiB, the default
of CUBLASLT_WORKSPACE_SIZE); Inkling's vision tower's peak holds it."""
ALLOCATION_BLOCK = 512
"""PyTorch's CUDA allocator gives each allocation a whole number of blocks of this many bytes (the memory that it
counts as allocated)."""


def allocation_bytes(nbytes: int) -> int:
    """The bytes that PyTorch's CUDA allocator counts for a tensor of nbytes: whole blocks of ALLOCATION_BLOCK."""
    return -(-nbytes // ALLOCATION_BLOCK) * ALLOCATION_BLOCK


def all_reduce_bytes(values: int, world: int, row_invariant: bool | None = None) -> list[int]:
    """The tensors that parallel.all_reduce_sum of a contiguous FP32 tensor of values values on world GPUs holds at
    its peak outside a prompt step (the vision towers): none in the default mode (NCCL's all-reduce sums in place);
    in the row-invariant mode (row_invariant; None: kernels.ROW_INVARIANT, the mode of this process) those of
    parallel.ordered_all_reduce: up to split.GATHER_SUM_BYTES every rank's tensor and their FP32 sum; above, the
    padded copy when the values do not fill world shards of whole parallel.SHARD_ALIGN multiples, the exchanged
    shards, this rank's FP32 sum of its shard and the gathered sums."""
    from ..parallel import SHARD_ALIGN
    from ..split import GATHER_SUM_BYTES

    if row_invariant is None:
        from ..ops import kernels

        row_invariant = kernels.ROW_INVARIANT
    if not row_invariant:
        return []
    if values * 4 <= GATHER_SUM_BYTES:
        return [world * values * 4, values * 4]
    shard = -(-values // (world * SHARD_ALIGN)) * SHARD_ALIGN
    padded = [shard * world * 4] if shard * world != values else []
    return padded + [world * shard * 4, shard * 4, world * shard * 4]


DTYPE_BYTES = {"act": 2, "float16": 2, "bfloat16": 2, "float32": 4, "int32": 4, "int64": 8, "int8": 1, "uint8": 1}

@dataclass(frozen=True)
class KVSpec:
    """One cache of per-token vectors of a layer.

    name: the group of the cache. The caches of one name over all layers are one stacked tensor; every cache of a
    name must have the same shape. heads: the heads per token on this rank (0: no head axis, one vector per token).
    head_dim: values per head. values: the cache holds values next to the keys (False: keys only, as an indexer key
    cache). dtype: KV_FORMAT (the engine's KV format), ACTIVATION, or a name of DTYPE_BYTES. window: 0 to keep every
    token, else the cache keeps only the last window tokens: it is then a ring of window + WINDOW_SLACK rows per state
    slot instead of rows in the KV blocks. pool: one entry per pool tokens (a pooled key per block of tokens).
    split: the ranks that share the KV heads keep one share of the tokens each (memory.kv_split). owner: the cache
    index of the layer whose cache this layer reads (layers that share one cache); None for a cache of its own."""

    name: str
    heads: int
    head_dim: int
    values: bool = True
    dtype: str = KV_FORMAT
    window: int = 0
    pool: int = 1
    split: int = 1
    owner: int | None = None

    def vector_shape(self) -> tuple[int, ...]:
        """The shape of one token's entry: (heads, head_dim), or (head_dim,) without a head axis."""
        return (self.heads, self.head_dim) if self.heads else (self.head_dim,)

    def rows(self, block_size: int) -> int:
        """Rows of the cache in one KV block (window 0) or in one state slot (a windowed ring)."""
        if self.window:
            return self.window + WINDOW_SLACK
        if block_size % (self.split * self.pool):
            raise ValueError(f"cache {self.name}: blocks of {block_size} tokens do not split into {self.split} shares "
                             f"of {self.pool}-token entries")
        return block_size // self.split // self.pool

    def row_bytes(self, kv_dtype: str) -> int:
        """Bytes of one row (keys and values, with their scales). kv_dtype: the engine's KV format (KV_FORMATS)."""
        count = (self.heads or 1) * self.head_dim
        if self.dtype == KV_FORMAT:
            if kv_dtype not in KV_FORMATS:
                raise ValueError(f"unknown KV cache format {kv_dtype!r}")
            per = {"int8": count + 4 * (self.heads or 1), "int8g32": count + 2 * (count // KV_GROUP),
                   "fp16": 2 * count}[kv_dtype]
        else:
            per = count * DTYPE_BYTES[self.dtype]
        return per * (2 if self.values else 1)


@dataclass(frozen=True)
class StateSpec:
    """One per-sequence state (of a layer, or of the whole model in CacheLayout.slot). name: the group, as for
    KVSpec. shape: the state of one sequence on this rank. dtype: ACTIVATION or a name of DTYPE_BYTES. commit: how
    the state follows the accepted tokens of a speculative verify step. recurrent: the state after a token depends on
    all earlier tokens; the verify step keeps the state after each row, and the model's commit (model.commit) keeps
    the one at the accepted length. window: the state holds the last inputs of a short convolution; the model's
    commit rebuilds it at the accepted length from the rows of the step. positional: one entry per position (a ring
    of keys); entries of rejected rows are written again later, and the commit does nothing."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    commit: str = "recurrent"

    def nbytes(self) -> int:
        """Bytes of the state of one sequence."""
        n = DTYPE_BYTES[self.dtype]
        for d in self.shape:
            n *= d
        return n


@dataclass(frozen=True)
class LayerCache:
    """The caches of one cache index: a model layer, a layer past the model's layers (an MTP layer at num_layers),
    or a layer in an extra pass of a looped model (config.LoopSpec.visit_index)."""

    index: int
    kv: tuple[KVSpec, ...] = ()
    states: tuple[StateSpec, ...] = ()


@dataclass(frozen=True)
class CacheLayout:
    """What the engine cache allocates for a model on one rank. layers: the caches of each cache index. token:
    per-token data of no layer (one entry per token in each KV block, as the rotary positions of a token). slot:
    per-sequence data of no layer."""

    layers: tuple[LayerCache, ...]
    token: tuple[KVSpec, ...] = ()
    slot: tuple[StateSpec, ...] = ()

    def kv_groups(self) -> list[tuple[KVSpec, tuple[int, ...], dict[int, int]]]:
        """(spec, the cache indices that own a cache, {reader: owner} of the layers that read another layer's cache)
        of each KV cache name, in the order of first use."""
        found: dict[str, list] = {}
        for c in self.layers:
            for s in c.kv:
                g = found.setdefault(s.name, [None, [], {}])
                if s.owner is not None:
                    g[2][c.index] = s.owner
                    continue
                if g[0] is None:
                    g[0] = s
                elif g[0] != s:
                    raise ValueError(f"the {s.name} caches of the layers differ: {g[0]} and {s}")
                g[1].append(c.index)
        for name, g in found.items():
            if g[0] is None:
                raise ValueError(f"no layer owns the {name} cache that layers {sorted(g[2])} read")
            missing = sorted(set(g[2].values()) - set(g[1]))
            if missing:
                raise ValueError(f"layers {missing} own no {name} cache, but other layers read it")
        return [(g[0], tuple(g[1]), dict(g[2])) for g in found.values()]

    def state_groups(self) -> list[tuple[StateSpec, tuple[int, ...]]]:
        """(spec, cache indices) of each per-layer state name, in the order of first use."""
        found: dict[str, list] = {}
        for c in self.layers:
            for s in c.states:
                g = found.setdefault(s.name, [s, []])
                if g[0] != s:
                    raise ValueError(f"the {s.name} states of the layers differ: {g[0]} and {s}")
                g[1].append(c.index)
        return [(g[0], tuple(g[1])) for g in found.values()]

    def bytes_per_block(self, block_size: int, kv_dtype: str) -> int:
        """Bytes of one KV block of block_size tokens: every unwindowed KV cache of a layer and the per-token data."""
        out = sum(len(idx) * s.rows(block_size) * s.row_bytes(kv_dtype) for s, idx, _ in self.kv_groups()
                  if not s.window)
        return out + sum(s.rows(block_size) * s.row_bytes(kv_dtype) for s in self.token)

    def bytes_per_slot(self, kv_dtype: str = "int8") -> int:
        """Bytes of one state slot: every per-layer state, the per-sequence data and the windowed KV caches."""
        out = sum(len(idx) * s.nbytes() for s, idx in self.state_groups()) + sum(s.nbytes() for s in self.slot)
        return out + sum(len(idx) * s.rows(0) * s.row_bytes(kv_dtype) for s, idx, _ in self.kv_groups() if s.window)

    @property
    def needs_commit(self) -> bool:
        """Whether a speculative verify step needs the model's commit for some state."""
        states = [s for s, _ in self.state_groups()] + list(self.slot)
        return any(s.commit != "positional" for s in states)


@dataclass
class ChatSetup:
    """The API process's chat handling of a model.

    tokenizer: the tokenizers.Tokenizer that decodes replies and encodes plain text. prompt(messages, tools,
    template_options, has_media): (token ids of the chat prompt, whether thinking is on); with has_media, the prompt
    keeps the image and video placeholders that seventy.multimodal.expand fills in. parser(reasoning, tools): a new
    reply parser (seventy.api.parsing.OutputParser's feed(text, final) -> Delta); reasoning: the reply starts inside
    the reasoning (the thinking flag, or continues_reasoning). closing: (the tokens that a
    thinking budget forces, the token that ends the thinking) or ((), -1) without a thinking budget."""

    tokenizer: object
    prompt: object
    parser: object
    closing: tuple[tuple[int, ...], int]
    images: object = None
    """images(messages, tools, template_options, urls, max_pixels): (token ids, whether thinking is on,
    seventy.multimodal.PromptImages) of a chat request with images, for a model whose image tokens depend on the
    image size (the images are fetched, decoded and resized); None: prompt, then seventy.multimodal.expand."""
    reply_tokenizer: object = None
    """The tokenizer that decodes chat replies for the parser, when it differs from tokenizer (Mistral: the tags as
    marks, so that the parser finds them by token); None: tokenizer."""
    reply_format: str | None = None
    """The kind of seventy.api.grammars.ReplyFormat of the replies (the grammars of constrained decoding), or None:
    the server checks the finished reply only."""
    prompt_options: frozenset = frozenset()
    """The request fields of seventy.api.chat.PROMPT_OPTIONS that prompt takes from its template options
    (add_generation_prompt, continue_final_message, documents); the server refuses the others."""
    close_with: object = None
    """close_with(text): the closing tokens of a thinking budget with text before the end of the thinking, as
    closing (llama.cpp's reasoning_budget_message); None: the model's thinking budget closes with `closing` only."""
    continues_reasoning: object = None
    """continues_reasoning(ids): whether the reply to the prompt ids continues a reasoning block that the prompt
    leaves open, for a model whose thinking flag (prompt) does not say it (Mistral: the flag says that the reply can
    think, so that a thinking budget applies, and a continued open thinking part leaves the reasoning open); None:
    the thinking flag says it. The reply parser and the reply grammar start inside the reasoning when it is true."""


class Family:
    """The base class of a model family (module docstring). Subclasses set the class attributes and override the
    methods that raise NotImplementedError."""

    name = ""
    architectures: tuple[str, ...] = ()
    model_types: tuple[str, ...] = ()
    gguf_architectures: dict[str, str] = {}
    """GGUF general.architecture names of the family, with the Hugging Face architecture of each."""
    gguf_tables_on_gpu = False
    """Whether the family's model keeps the embedding table and the output head of a GGUF file in FP16 on the GPUs
    (Inkling 2), not a block-quantized embedding table in host memory and the head in its blocks
    (memory.gguf_gpu_bytes)."""
    gguf_fp16_names: tuple[str, ...] = ()
    """Name parts of GGUF tensors that the family's model keeps in FP16 on the GPUs whatever their type, except the
    types of gguf_fp16_keep (memory.gguf_gpu_bytes)."""
    gguf_fp16_keep: tuple[str, ...] = ()
    """GGUF types that the tensors of gguf_fp16_names keep on the GPUs (as Q8_0P rows: memory.gguf_gpu_bytes)."""
    gguf_float_layers_whole: bool = False
    """True when a MoE layer of a GGUF file with a routed-expert projection of a float type loads all its experts as
    FP16 values, the block types dequantized (moe.MoE._load_gguf_float; memory.gguf_gpu_bytes counts them so)."""
    mtp_tokens = 4
    """Drafts per step of the family's MTP drafter when --mtp-tokens is not given."""
    sampling_defaults: dict = {}
    """The sampling settings of the family's model card, for a checkpoint folder without generation_config.json
    (keys of config.SAMPLING_KEYS)."""

    def recognizes(self, raw: dict) -> bool:
        """Whether a Hugging Face config.json is of this family: its architecture or its text model_type."""
        architectures = raw.get("architectures") or []
        text = raw.get("text_config") or raw
        return bool(architectures and architectures[0] in self.architectures) or \
            text.get("model_type") in self.model_types or raw.get("model_type") in self.model_types

    def folder_config(self, path: Path) -> dict | None:
        """The raw configuration of a checkpoint folder that has no config.json (for example from a params.json),
        or None when the folder is not of this family. parse() takes it."""
        return None

    def parse(self, raw: dict, path: Path | None, generation: dict | None, yarn_factor: float | None):
        """The config.ModelConfig of a raw configuration; raises config.UnsupportedModel with every problem."""
        raise NotImplementedError

    def kernel_problems(self, cfg) -> list[str]:
        """Why the CUDA kernels cannot run the model (empty when they can)."""
        return []

    def text_model(self, cfg) -> type:
        """The text model class. It takes (cfg, ckpt, device, dtype, par=, layers=) as Qwen35TextModel does, and has
        its methods (forward, logits, head_top, commit, ...)."""
        raise NotImplementedError

    def cache_layout(self, text, tp: int = 1, rank: int | None = None, extra_attention_layers: tuple[int, ...] = (),
                     kv_split: int = 1, device_type: str = "cuda") -> CacheLayout:
        """The CacheLayout of the text config on rank `rank` of tp ranks; rank None: the fullest rank (what the memory
        model counts). extra_attention_layers: cache indices past the model's layers with an attention cache of their
        own (the MTP layer). kv_split: memory.kv_split. device_type: "cuda" or "cpu" (the reference path may keep
        other data)."""
        raise NotImplementedError

    def bind_cache(self, cache) -> None:
        """Set the attributes that the family's model code reads on a new engine cache (ModelCache)."""

    def kv_split(self, cfg, tp: int, block_size: int) -> int:
        """How many ranks share each KV head and keep one share of its tokens each (memory.kv_split)."""
        return 1

    def can_split_kv(self, cfg) -> bool:
        """Whether the ranks that share a KV head may split its tokens (the workers then make an NCCL group per KV
        head)."""
        return False

    def layer_kind(self, cfg, index: int) -> str:
        """The kind of a layer for the probe (seventy.probe): layers of one kind take the same memory."""
        return cfg.text.layer_types[index]

    def names_have_mtp(self, names) -> bool:
        """Whether tensor names (of an index or a safetensors header) hold the family's MTP layer."""
        return False

    def folder_has_mtp(self, path: Path) -> bool | None:
        """Whether a checkpoint folder holds the family's MTP drafter in files of its own (None: decide by the
        tensor names of the model files, names_have_mtp)."""
        return None

    def mtp_drafter(self, model_path: str, model, device, dtype, par, tokens: int):
        """The drafter of the model's own MTP layer (tokens drafts per step)."""
        raise ValueError(f"{self.name} models have no MTP drafter in seventy")

    def gguf_problem(self, metadata: dict) -> str | None:
        """Why the family's reader (gguf_checkpoint) cannot read a GGUF model file by the metadata of its header, or
        None: an architecture that is not one of gguf_architectures, or a Hadamard rotation of its weights that seventy
        does not read (gguf.hadamard_problem). The engine's check before loading (config.load_config) and the panel's
        Hub check of a GGUF variant (panel.models.gguf_header_reasons) give this reason, so that both refuse the same
        files."""
        from ..gguf import hadamard_problem

        arch = metadata.get("general.architecture")
        if arch in self.gguf_architectures:
            return hadamard_problem(metadata)
        return (f"the GGUF file's architecture {arch!r} is not one that seventy reads for {self.display_name} models "
                f"({', '.join(self.gguf_architectures) or 'none'})")

    def gguf_checkpoint(self, path: Path):
        """The reader of a GGUF folder of one of the family's gguf_architectures (the methods of
        gguf.GGUFCheckpoint)."""
        from ..gguf import GGUFCheckpoint

        return GGUFCheckpoint(path)

    def tokenizer_file(self, path: Path) -> Path:
        """The tokenizer file of a checkpoint folder (it may not exist)."""
        return Path(path) / "tokenizer.json"

    def chat(self, model_path: Path, cfg) -> ChatSetup:
        """The chat handling of the API process (ChatSetup)."""
        raise NotImplementedError

    def panel_details(self, cfg) -> dict:
        """Display values of the control panel's model check, beyond the shared ones."""
        return {}

    def kv_dtype_default(self, cfg) -> str:
        """The KV cache format (one of kv_formats) of a start that does not choose one (--kv-cache-dtype): int8."""
        return "int8"

    def kv_formats(self, cfg) -> tuple[str, ...]:
        """The KV cache formats (--kv-cache-dtype) that the model's attention kernels read: kv_dtypes."""
        return self.kv_dtypes

    def start_kv_formats(self, cfg, lora: bool = False) -> tuple[str, ...]:
        """The KV cache formats that a start takes: kv_formats; with LoRA adapters (lora) only lora_kv when the family
        sets it."""
        return (self.lora_kv,) if lora and self.lora_kv else self.kv_formats(cfg)

    def start_kv_default(self, cfg, lora: bool = False) -> str:
        """The KV cache format of a start that does not choose one: kv_dtype_default; with LoRA adapters (lora)
        lora_kv when the family sets it."""
        return self.lora_kv if lora and self.lora_kv else self.kv_dtype_default(cfg)

    def start_kv_problem(self, cfg, kv: str, lora: bool = False) -> str | None:
        """Why a start cannot keep its KV cache in the format kv (start_kv_formats), else None."""
        formats = self.start_kv_formats(cfg, lora)
        if kv in formats:
            return None
        with_lora = "with LoRA adapters " if lora and self.lora_kv else ""
        return f"{with_lora}this {self.display_name} model takes only the KV cache format {', '.join(formats)}"

    def split_problems(self, cfg, tp: int) -> list[str]:
        """Why the family's model code cannot split the model over tp GPUs, beyond the shared checks of
        memory.split_problems (empty when it can)."""
        return []

    def split_counts(self, cfg) -> list[tuple[str, int]]:
        """(what, count) of the heads that tensor parallel splits, for memory.split_problems."""
        return [("attention heads", cfg.text.num_heads)]

    title = ""
    """The family's name in the control panel and in messages (empty: name)."""
    max_gpus: int | None = None
    """The most GPUs that the family's model code runs on (None: every count that the split checks allow)."""
    kv_dtypes: tuple[str, ...] = ("int8", "fp16")
    """The KV cache formats (--kv-cache-dtype) that the family's attention kernels read (kv_formats can add more for
    some of its models)."""
    lora_kv: str | None = None
    """The KV cache format of every start with LoRA adapters (None: the formats and the default of a start without
    adapters)."""
    own_drafter_whole: bool = False
    """True when every GPU holds the whole drafter of the model's own drafter file (it does not split over GPUs)."""

    def own_drafter_growth(self, cfg, path) -> int:
        """GPU bytes on each GPU that the drafter in the model's own drafter file (memory.own_drafter_bytes) makes
        at load beyond the file's tensors; 0 by default."""
        return 0
    expert_offload: bool = True
    """True when the family's mixture of experts can keep a share of its routed experts in host memory
    (--expert-offload, memory.can_offload), in every expert format that its loader reads."""
    prefill_banks: bool = True
    """True when the family's model keeps two GPU banks of one layer's offloaded experts for prefill steps
    (moe.link_prefill_stage), which the memory model counts with --expert-offload."""
    cpu_experts: bool = False
    """True when decode steps can compute the experts in host memory on the CPU (--expert-compute cpu) for the
    family's models (cpu_experts_model)."""
    cpu_expert_pool: bool = False
    """True when the family's GGUF layers that the CPU computes have a GPU expert pool (ops.expert_pool: the GPU
    share of the experts as LRU slots that the GPU computes with the CPU's numerics; memory.CPU_POOL_TYPES)."""
    cpu_expert_pool_default: bool = False
    """True when that pool (the GPU expert cache) is on with --expert-cache auto, the default
    (memory.expert_cache_on): where prompts of every size measured as fast as without it (or within the run-to-run
    spread) and decode faster (memory.EXPERT_CACHE has the measurements)."""
    cpu_expert_pool_nvfp4: bool = False
    """True when the layers of the family's NVFP4 (and MXFP4) checkpoints that the CPU computes have a GPU expert pool
    too (the NVFP4 GEMM tiles of moe.MoE, moe.Inkling2MoE and the latent MoE)."""
    cpu_expert_pool_nvfp4_default: bool = False
    """True when the pool of those checkpoints is on with --expert-cache auto (as cpu_expert_pool_default)."""
    expert_disk: bool = False
    """True when a GGUF build of the family's models can keep a share of its offloaded experts in the model files
    (--expert-disk: the GGUF experts of the exact products, read as stored)."""
    disk_nvfp4: bool = False
    """True when the family's NVFP4 checkpoints (ModelOpt or compressed-tensors, E4M3 block scales as stored) can keep
    offloaded experts in the safetensors files (--expert-disk: moe.MoE._disk_nvfp4, moe.Inkling2MoE._disk_safetensors
    for stacked experts)."""
    disk_mxfp4: bool = False
    """True when the family's MXFP4 checkpoints (experts per tensor with UE8M0 scales, read in NVFP4 form) can keep
    offloaded experts in the safetensors files (--expert-disk: latent_moe.LatentMoE._disk_mxfp4)."""
    disk_refused_types: tuple[str, ...] = ("F32", "F16", "BF16")
    """The GGUF types of routed experts that the family's loader converts (to 16-bit stacks or GEMM tiles): the expert
    disk tier reads experts as stored, so --expert-disk refuses a build with them (memory.disk_problem)."""
    expert_prefetch: bool = False
    """True when the family's MoE layers (moe.MoE decode steps with the hooks of moe.link_prefetch) can copy predicted
    host experts ahead of their step (--expert-prefetch; memory.can_prefetch)."""
    expert_pool: int = 8
    """GPU slots per MoE layer and GPU for copies of offloaded experts (the expert cache, moe.EXPERT_POOL) with
    --expert-offload, taken from the GPU share of the experts (memory.expert_pool; SEVENTY_EXPERT_POOL overrides it)."""

    def model_expert_pool(self, cfg) -> int:
        """The expert cache slots per MoE layer and GPU of one of the family's models (memory.expert_pool):
        expert_pool by default."""
        return self.expert_pool

    def cpu_experts_model(self, cfg) -> bool:
        """Whether decode steps can compute this model's experts in host memory on the CPU (--expert-compute cpu):
        cpu_experts by default."""
        return self.cpu_experts

    def gpu_path_expert_layers(self, path) -> frozenset[int]:
        """The layers of an NVFP4 or MXFP4 safetensors checkpoint (memory.cpu_expert_quant) whose routed experts are
        in another form, which the loader keeps on the GPU path with --expert-compute cpu (memory.cpu_expert_layers
        leaves them out): none by default."""
        return frozenset()

    def gpu_expert_layers(self, path) -> frozenset[int]:
        """The layers of a checkpoint folder whose routed experts stay on the GPUs with --expert-offload
        (memory.routed_expert_bytes leaves them out): none by default, as the loaders move the experts of every
        format (memory.can_offload)."""
        return frozenset()

    def expert_visits(self, cfg) -> dict[int, int]:
        """The MoE layers that run more than once for each token, with their runs per token: with --expert-offload
        each of them gets expert_pool GPU slots for each run (memory.loop_pool_bytes). None by default."""
        return {}
    vision_prefixes: tuple[str, ...] = ("model.visual.",)
    """The name starts of the vision tower's tensors in the family's checkpoints (memory.vision_bytes)."""
    mtp_prefixes: tuple[str, ...] = ("mtp.",)
    """The name starts of the MTP layer's tensors in the family's safetensors checkpoints, which only the MTP drafter
    loads (memory.mtp_layer_bytes)."""
    dense_q8_keep: tuple[str, ...] | None = None
    """The 2-D BF16 and F16 weights of the family's safetensors checkpoints that --dense-q8 leaves in their form
    (regular expressions that re.search finds in the names): embeddings, and weights that the model keeps in FP32 or
    reads outside its Linear layers. Routed experts, the vision tower and the MTP layer without the MTP drafter are
    left out for every family. None: the memory model has no --dense-q8 term for the family (memory.dense_q8_change
    gives 0), so a plan counts the weights as without the option (more than the engine keeps)."""

    def dense_q8_whole(self, cfg) -> tuple[str, ...]:
        """The weights that --dense-q8 takes and that every GPU keeps whole (regular expressions, as dense_q8_keep):
        none by default."""
        return ()

    vision_precisions: tuple[str, ...] = ("fp16",)
    """The precisions of the family's vision tower (--vision-precision): fp16 (FP16 GEMM inputs, FP32 sums), and fp32
    for a tower with an FP32 path (vision_fp32_activation and memory.vision_fp32_growth count its memory)."""
    vision_whole: tuple[str, ...] = ()
    """The name starts of the vision tower's tensors that every GPU holds whole (not split over the GPUs), in the
    family's checkpoints and in its GGUF projector files (memory.vision_fp32_growth)."""

    def vision_fp32_activation(self, cfg, pixels: int, tp: int = 1) -> int:
        """The activation memory that the FP32 vision tower adds to the FP16 tower's peak for an image of pixels, on
        each of tp GPUs (memory.activation_estimate): 0 for a family without an FP32 tower."""
        return 0

    def vision_tower(self, cfg, ckpt, device, par, precision: str = "fp16"):
        """The vision tower of the model on one rank (encode(pixels): the FP16 embeddings of an image's token span),
        or None when the checkpoint has no vision tensors: seventy.model.vision.VisionTower by default. precision:
        one of vision_precisions."""
        if not ckpt.names("model.visual."):
            return None
        from ..model.vision import VisionTower

        return VisionTower(cfg.vision, ckpt, device, par=par, prefix="model.visual.")

    def vision_probes(self, cfg, model_path, max_image_pixels: int | None) -> tuple[list, int]:
        """([the resized image that measures the vision tower's peak memory], the pixels of the largest image the
        server takes): the engine takes the image's peak (Engine._vision_peak), scaled to the largest image when the
        probe has a few pixels less. Default: the Qwen image of the most merged patches (factor x factor pixels each)
        that the largest area of the checkpoint's preprocessor_config.json or max_image_pixels holds, as rows x
        columns of patches with the largest product (4,096 x 4,096 pixels: 128 x 128 patches of 32 pixels)."""
        import math

        import numpy as np

        from .. import multimodal

        settings = multimodal.ImageSettings.from_model(model_path)
        side = settings.factor
        largest = max(max_image_pixels or settings.max_pixels, side ** 2)
        patches = largest // side ** 2
        rows = max(range(max(1, math.isqrt(patches) // 2), math.isqrt(patches) + 1),
                   key=lambda r: (r * (patches // r), r))
        return [np.zeros((rows * side, patches // rows * side, 3), dtype=np.uint8)], largest

    def drafter_layers(self, cfg) -> tuple[int, int]:
        """(the layer count that a DFlash2 or DSpark drafter for the model names in num_target_layers, the highest
        index that its target_layer_ids may name): the model's layers by default."""
        return cfg.text.num_layers, cfg.text.num_layers - 1

    def mtp_ring_bytes(self, path: str | Path, tp: int = 1) -> int:
        """Bytes per state slot on one GPU of the context that the family's MTP drafter keeps beside the model's cache
        (a drafter in a file of its own, as the engine's drafter.ring_bytes_per_slot); 0 when the MTP layer's cache
        is an attention layer of the model's cache layout."""
        return 0

    def activation_bytes(self, cfg, rows: int, tp: int = 1, gguf: bool = False, least: bool = False) -> int:
        """The memory of a prompt step of rows tokens on one GPU of tp beyond the shared terms of
        memory.activation_estimate (the family's own buffers, fitted to measured starts; gguf: a GGUF checkpoint;
        least: only the parts that every start has, as graph_bytes); 0 by default."""
        return 0

    graph_reserve: int = 256 << 20
    """The CUDA graphs' memory in the reserve estimate before a start measures it (memory.activation_estimate):
    a quarter GiB by default, the most that starts of most families measured."""

    def graph_bytes(self, cfg, tp: int = 1, captures: bool = False, drafter: str | None = None, *,
                    streams: int | None = None, least: bool = False) -> int:
        """The CUDA graphs' memory on each of tp GPUs in the reserve estimate (memory.activation_estimate); captures:
        the prompt steps capture features for a DFlash2 or DSpark drafter, drafter: its method (memory.drafter_method:
        "DFlash2" or "DSpark"; "MTP": the model's MTP layer; None: no drafter or not known); streams: --max-num-seqs
        (None: the automatic count, memory.AUTO_STREAMS), which sets the buckets of the graphs; least: only the parts
        that every start has, without the rest that the estimate takes at the most that starts measured (the high end
        of a plan's range). graph_reserve by default, for every setting. least, for every family: the logits and block
        tables of the decode buckets (memory.decode_graph_bytes), which the graphs of every start keep (the
        speculative graphs keep the logits of at least as many rows). The families' rules take the most that starts
        measured: with them the high end of a plan's range was below 11 of 36 starts of seventy 2.1.0 (RANGE_STARTS
        of tests/test_panel_families.py)."""
        from ..memory import decode_graph_bytes

        if least:
            return decode_graph_bytes(cfg.text.vocab_size, streams, cfg.text.max_context)
        return self.graph_reserve

    def mtp_pass_bytes(self, cfg, rows: int, tp: int = 1, gguf: bool = False, scaled: bool = False) -> int:
        """The memory of the MTP drafter's pass over the rows of a prompt step on one GPU of tp, where it is more than
        the family's other counts: memory.activation_estimate keeps the larger with the MTP drafter. 0 by default."""
        return 0

    def layer_peak_bytes(self, cfg, rows: int, tp: int = 1, captures: bool = False, gguf: bool = False,
                         scaled: bool = False, *, tower: bool = False, least: bool = False) -> int:
        """The memory of the largest layer of a prompt step of rows tokens on one GPU of tp, all of its tensors
        together, where the family models it: memory.activation_estimate keeps the larger of it and the shared
        terms with Family.activation_bytes. captures: the prompt step captures features for a drafter; gguf: a GGUF
        checkpoint; scaled: its experts have .scale factors (gguf_scaled_experts); tower: the start runs the vision
        tower's profile before the prompt step (it makes cuBLAS's workspace first); least: only the parts that every
        start has (as graph_bytes). 0 by default."""
        return 0

    def vision_peak_bytes(self, cfg, max_image_pixels: int | None, tp: int = 1, row_invariant: bool | None = None
                          ) -> int:
        """The vision tower's peak memory on the fullest of tp GPUs for the largest image that the server takes
        (largest_image, with max_image_pixels), for memory.activation_estimate; row_invariant: the mode of the engine
        (all_reduce_bytes; None: the mode of this process). Default, fitted to the Qwen towers:
        about 0.062 GiB per megapixel at a width of 1152 and 16 x 16 pixel patches (16.8 MP: 1.0 GiB on one GPU; more
        for smaller patches), with its q, k, v and attention output (about 55 %) split over the GPUs and its residual
        stream not. It holds the measured peaks of Qwen4-35B-A3B's tower: 0.98 GiB on one GPU, 0.54 on four."""
        v = cfg.vision
        pixels = self.largest_image(cfg, max_image_pixels)[0]
        per_mp = 0.062 * 2**30 * v.hidden_size / 1152 * (16 / v.patch_size) ** 2
        return int(per_mp * pixels / 1e6 * (0.45 + 0.55 / tp))

    def largest_image(self, cfg, max_image_pixels: int | None) -> tuple[int, int]:
        """(pixels, image tokens) of the largest image that the server takes, for memory.activation_estimate:
        max_image_pixels (16.8 MP by default), at most max_image_size squared (a Pixtral tower), one token per
        (patch x merge) squared pixels."""
        v = cfg.vision
        pixels = max_image_pixels or 16777216
        if v.max_image_size:
            pixels = min(pixels, v.max_image_size ** 2)
        return pixels, pixels // (v.patch_size * v.spatial_merge_size) ** 2

    def gguf_scaled_experts(self, path) -> bool:
        """Whether a GGUF folder's routed experts in GGUF blocks have a .scale factor per expert, which the family's
        prefill keeps in FP32 (unsloth's low-bit files); False by default."""
        return False

    def gguf_mtp_bytes(self, path, offload: float = 0.0) -> int:
        """GPU bytes on all GPUs together of the MTP drafter in a separate MTP file of a GGUF folder (llama.cpp's
        nextn file, gguf.model_files), which checkpoint_bytes leaves out: the tensors of the file's last block as
        memory.gguf_gpu_bytes keeps them, without the block's own embedding table and output head (the drafter takes
        the model's, gguf.GGUFCheckpoint._add_mtp); 0 without such a file. offload: the share of the model's routed
        experts in host memory (--expert-offload), for a family whose MTP layer depends on it."""
        from ..config import is_gguf_folder
        from ..gguf import header, model_files
        from ..memory import gguf_gpu_bytes

        if not is_gguf_folder(path):
            return 0
        files = model_files(path)[1]
        if not files:
            return 0
        h = header(files[0])
        arch = h.metadata.get("general.architecture")
        block = f"blk.{int(h.metadata[f'{arch}.block_count']) - 1}."
        own = ("nextn.embed_tokens.weight", "nextn.shared_head_head.weight")
        return gguf_gpu_bytes([(name, dims, kind) for name, dims, kind, _ in h.tensors
                               if name.startswith(block) and not name.endswith(own)], False, self.gguf_fp16_names,
                              fp16_keep=self.gguf_fp16_keep)[0]

    def mtp_experts(self, path, offload: float = 0.0) -> int | None:
        """The routed experts that the MTP layer of a separate GGUF MTP file loads with the share offload of the
        model's experts in host memory, when that count depends on the share; None by default."""
        return None

    def gguf_mtp_layer_bytes(self, path) -> int:
        """GPU bytes on all GPUs together of an MTP layer inside the model files of a GGUF folder, which
        memory.checkpoint_bytes counts and the engine loads only with the MTP drafter (memory.mtp_layer_bytes); 0 by
        default."""
        return 0

    def weight_growth(self, cfg, path, tp: int = 1, mtp: bool = False, routed: int | None = None,
                      offload: float = 0.0) -> int:
        """GPU bytes on each of tp GPUs that the family's loader keeps beyond its share of memory.checkpoint_bytes
        (the files' bytes over tp, with the format terms of memory.fp8_growth): copies that every GPU holds, second
        copies in another layout, and with mtp the MTP drafter's own copies. The plan adds them until a probe or a
        start measures the weights. routed: without a folder (path None, the catalog), the bytes of the routed
        experts on all GPUs together (the catalog fact routed_size), for the parts that depend on their format;
        offload: the share of the routed experts in host memory (--expert-offload), for the parts that depend on
        it. 0 by default."""
        return 0

    def workspace_bytes(self, cfg, max_len: int, tp: int = 1) -> int:
        """GPU bytes on each of tp GPUs of the buffers that the model keeps after the engine's profile steps for a
        context of max_len tokens, outside the memory that the engine counts (weights, drafter, KV cache, states and
        reserve): the plan adds them to its overhead guess until a start measures the overhead; 0 by default."""
        return 0

    def lora_names(self, raw: dict):
        """The LoRA target names of the family's models (lora.NameMap) for the raw configuration raw (config.json, or
        the family's folder_config), or None when LoRA adapters do not run with the family."""
        return None

    def lora_output_norm(self, module: str) -> bool:
        """Whether an adapter's copy of the norm module (its name in the adapter's terms) applies to the norm's
        output, so that it takes no norm table at run time (the model's lora_output_norms): none by default."""
        return False

    @property
    def display_name(self) -> str:
        """title, else name."""
        return self.title or self.name

    def row_invariant_gap(self, cfg, kv_dtype: str) -> str | None:
        """Why SEVENTY_ROW_INVARIANT=1 (seventy.ops.kernels.ROW_INVARIANT) does not cover a model of the family with
        this KV cache format, or None when every decode and verify step of up to 64 rows gives each row the same
        bits."""
        return f"{self.display_name} models have no row-invariant kernels"

    def row_invariant_tokens(self, cfg) -> int | None:
        """Most new tokens of one sequence in a step that the row-invariant attention of the family covers (its
        rows per KV head limit divided by the query heads per KV head), or None for no limit below 64 rows."""
        return None

    def exact_drafts_changes(self, cfg) -> bool:
        """Whether --exact-drafts (kernels.EXACT_ATTENTION) changes the attention of the model's decode and verify
        steps: True when the default attention splits the keys by the step, so that a verify row can get other bits
        than its plain row. False: a drafter keeps the reply of one stream at the default."""
        return False


_FAMILIES: list[Family] = []


_FAMILIES_LOCK = threading.Lock()


def families() -> list[Family]:
    """Every registered family, in the order of FAMILY_MODULES. The first call imports the modules (once, also when
    several threads call it at the same time, as the control panel's requests do)."""
    if not _FAMILIES:
        with _FAMILIES_LOCK:
            if not _FAMILIES:
                found = [importlib.import_module(f"{__name__}.{module}").FAMILY for module in FAMILY_MODULES]
                _FAMILIES.extend(found)
    return _FAMILIES


def named(name: str) -> Family:
    """The family of a name (TextConfig.family)."""
    for f in families():
        if f.name == name:
            return f
    raise KeyError(f"no model family {name!r}")


def of(cfg) -> Family:
    """The family of a ModelConfig or a TextConfig."""
    text = getattr(cfg, "text", cfg)
    return named(getattr(text, "family", "qwen"))


def for_raw(raw: dict) -> Family | None:
    """The family that recognizes a raw configuration: by its text model type first (more specific than an
    architecture name that several families may use), then by architecture, then by the families' own rules
    (Family.recognizes); None if none."""
    text = raw.get("text_config") or raw
    kind = text.get("model_type") or raw.get("model_type")
    if kind:
        for f in families():
            if kind in f.model_types:
                return f
    architectures = raw.get("architectures") or []
    if architectures:
        for f in families():
            if architectures[0] in f.architectures:
                return f
    return next((f for f in families() if f.recognizes(raw)), None)


def for_architecture(architecture: str) -> Family | None:
    """The family of a Hugging Face architecture name, or None."""
    return next((f for f in families() if architecture in f.architectures), None)


def all_architectures() -> tuple[str, ...]:
    """Every Hugging Face architecture of every family."""
    return tuple(a for f in families() for a in f.architectures)


def gguf_architectures() -> dict[str, str]:
    """Every GGUF architecture name of every family, with its Hugging Face architecture."""
    out: dict[str, str] = {}
    for f in families():
        out.update(f.gguf_architectures)
    return out


def folder_config(path: str | Path) -> dict | None:
    """The raw configuration of a checkpoint folder: its config.json, else the first family's folder_config, else,
    in the folder of a GGUF drafter (gguf_drafter.drafters_only), the configuration of its drafter file
    (gguf_drafter.folder_config: ValueError for a layout that seventy does not read); None when there is none of
    them. A GGUF model folder without config.json gives None, also with a drafter file beside the model."""
    p = Path(path)
    if (p / "config.json").is_file():
        return json.loads((p / "config.json").read_text())
    for f in families():
        raw = f.folder_config(p)
        if raw is not None:
            return raw
    from ..gguf_drafter import drafters_only, folder_config as drafter_config

    return drafter_config(p) if drafters_only(p) else None
