"""The engine: requests in, tokens out. Rank 0 of tensor parallel runs here and drives the other ranks' worker
processes.

Images: a request's images (seventy.multimodal.PromptImages) are encoded by the vision tower on every rank just
before the first prefill chunk that reaches their tokens, and released once prefill has passed them."""

from __future__ import annotations

import faulthandler
import gc
import itertools
import operator
import os
import pickle
import signal
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp

from .. import fallbacks, families, memory, upload
from ..lora_runtime import mix_at as lora_mix_at
from ..memory import ROW_INVARIANT_ROWS, row_invariant_scope
from ..config import load_config, mtp_tokens_default
from ..ops import cpu_experts, kernels
from ..parallel import Parallel
from . import constrain, distributed, penalties
from .cache import ModelCache
from .placement import say as say_placement
from .noise import key_of
from .runner import ModelRunner
from .sampling import (RowState, SamplingParams, TokenLogprobs, chosen_top, logprobs_of, repeats, sample,
                       sample_start)
from .scheduler import Plan, Request, Scheduler, Status, Work


CAP_CHECK_SECONDS = 10.0
"""While the engine serves, the period of the check of its memory cap and of the memory that its pool keeps free
(Engine._recheck_cap, after a step)."""


@dataclass
class EngineConfig:
    """The engine's settings. The defaults are those of `seventy engine` without options (host_cache_gib None: a
    quarter of the free RAM for the host tier of the prefix cache; 0 turns it off)."""

    model: str
    device: str = "cuda"
    max_num_seqs: int | None = None
    """The streams (requests that run at once): exactly this many, as --max-num-seqs N; None, as the command line
    without --max-num-seqs: memory.engine_streams of the measured budget (up to memory.AUTO_STREAMS). The engine then
    sets the count it took here."""
    max_model_len: int = 262144
    block_size: int = 16
    gpu_memory_utilization: float = 1.0
    gpu_memory_limit: int | None = None
    prefill_budget: int = 8192
    kv_dtype: str | None = None
    """The KV cache format, one of the model's Family.kv_formats (int8, int8g32, fp16); None: the model's default
    (Family.kv_dtype_default). The engine sets the format it took here."""
    activation_reserve_gib: float | None = None
    tensor_parallel: int = 1
    cuda_graphs: bool = True
    prefix_cache: bool = True
    cache_entries: int = 0
    host_cache_gib: float | None = None
    draft_model: str | None = None
    mtp_tokens: int | None = None
    yarn_factor: float | None = None
    loop_adapter: str | None = None
    loop_passes: int = 1
    expert_offload: float = 0.0
    expert_profile: str | None = None
    expert_compute: str | None = None
    expert_disk: float = 0.0
    vision: bool = True
    max_image_pixels: int | None = None
    vision_precision: str = "fp16"
    lora_modules: tuple[tuple[str, str], ...] | None = None
    """LoRA adapters: None turns LoRA off (no LoRA launch anywhere); a tuple of (name, path) turns it on and loads
    these adapters at the start (an empty tuple: on, without adapters)."""
    lora_memory_gib: float | None = None
    """GPU memory for LoRA adapters (None: the start adapters' size); the others wait in pinned host memory, and a
    request waits while its adapters do not fit beside those of the running requests."""
    exact_drafts: bool = False
    """--exact-drafts: decode and verify steps of one sequence take the row-invariant attention
    (kernels.EXACT_ATTENTION in every rank), so that a drafter keeps the tokens of decoding without it for one stream
    also on the models whose default attention splits the keys by the step (Qwen3.5-family full attention, heads of
    128, Inkling 2). On a model that the row-invariant mode covers (Family.row_invariant_gap), also the decode and
    verify steps of several streams (kernels.ROW_INVARIANT with kernels.PROMPT_DEFAULT: one prompt per prefill step,
    prompt steps with the default launches), so that a request gets the tokens that it gets alone."""


@dataclass
class RequestOutput:
    id: str
    new_tokens: list[int]
    finished: bool
    finish_reason: str | None
    new_logprobs: list[TokenLogprobs] = field(default_factory=list)
    prompt_logprobs: list[TokenLogprobs | None] | None = None
    prompt_tokens: int = 0
    output_tokens: int = 0


def context_positions(start: int, count: int, marks: list[int], window: int) -> list[int]:
    """The positions of a prefill step's rows [start, start + count) whose drafter context the step writes. The drafter
    reads the window of positions before a mark: the end of the sequence, its branch point, its grid point and its next
    checkpoint (the snapshots that the prefix cache keeps). A mark at or past the step's end takes the step's last
    window rows, not only the rows within the window of the mark: so the rows that a step writes do not depend on where
    the sequence ends, and two requests whose prefill steps end at the same token give their rows to the same products
    and get the same bits (the drafter's product kernels and the tensor-parallel sums take their order from the rows of
    the call). A mark inside the step (not made by the scheduler, which ends a prefill step at each snapshot point)
    takes the rows within its window."""
    end = start + count
    keep = set()
    for m in marks:
        if m >= end:
            if m - window < end:
                keep.update(range(max(start, end - window), end))
        else:
            keep.update(range(max(start, m - window), m))
    return sorted(keep)


def exact_drafts_mode(exact: bool, gap) -> str | None:
    """Sets the kernel settings of --exact-drafts in this process (the workers take them from rank 0):
    kernels.EXACT_ATTENTION = exact; with exact on a model that the row-invariant mode covers (gap(): the family's
    row_invariant_gap, None) also kernels.ROW_INVARIANT and kernels.PROMPT_DEFAULT, so that the decode and verify steps
    of several streams give each row the bits of a decode step of one sequence and the prompt steps keep the default
    launches. SEVENTY_ROW_INVARIANT=1 (--repeatable) keeps its own mode. Settings that an earlier engine of this process
    set for the option are cleared first. Returns a notice when the option covers one stream only, else None."""
    if kernels.PROMPT_DEFAULT:
        kernels.ROW_INVARIANT = kernels.PROMPT_DEFAULT = False
    kernels.EXACT_ATTENTION = bool(exact)
    if not exact or kernels.ROW_INVARIANT:
        return None
    why = gap()
    if why is not None:
        return f"--exact-drafts covers one stream on this model ({why})"
    kernels.ROW_INVARIANT = kernels.PROMPT_DEFAULT = True
    return None


def step_parts(work: list, graphs: bool = True, rows: int = 0) -> list[list]:
    """The parts of a decode step's work that run in this engine step, one after the other (a sequence's rows are its
    new tokens, Work.count). A step of at most `rows` rows (default ROW_INVARIANT_ROWS) runs whole. A larger one runs
    as parts of whole `rows` rows on the CUDA graphs (graphs: the engine has them; their largest decode batch is
    that many rows), in the row-invariant mode (kernels.ROW_INVARIANT) also without graphs, and the sequences
    beyond the last whole part wait for a later step; the sequences that ran longest ago go first (Request.ran: the
    count of RUNS when a part last held the sequence), so the streams take turns. Decode reads every weight in each
    part, so a part of fewer rows gives fewer tokens for much of the time of a whole one (one of 17 to 63 rows
    replays the graph of 64 rows), and one host step of all rows runs without graphs: MiniCPM5-15B Q4_K_M on one V100
    gave 1,973 tokens per second with 100 streams in one host step, 1,749 in the row-invariant mode with parts of 64
    and 36 rows, against 2,311 with 64 streams. The kernels of the row-invariant mode give a row the same bits in a
    step of 1 to ROW_INVARIANT_ROWS rows, and the sequences of a decode step do not depend on each other, so each
    sequence gets the bits of a step of its own at any number of streams. Outside the mode without CUDA graphs: the
    whole work in one host step."""
    rows = rows or ROW_INVARIANT_ROWS
    if not work:
        return []
    total = sum(w.count for w in work)
    if total <= rows or not (kernels.ROW_INVARIANT or graphs):
        return [work]
    order = sorted(work, key=_RAN)
    if total == len(order):
        whole = len(order) // rows * rows
        parts = [order[i : i + rows] for i in range(0, whole, rows)]
    else:
        parts, part, used = [], [], 0
        for w in order:
            if part and used + w.count > rows:
                parts.append(part)
                part, used = [], 0
            part.append(w)
            used += w.count
        if used == rows or not parts:
            parts.append(part)
    for p in parts:
        for w in p:
            w.request.ran = next(RUNS)
    return parts


_RAN = operator.attrgetter("request.ran")


RUNS = itertools.count(1)
"""The count of sequences that ran in parts of steps of more than one part (step_parts)."""


def start_streams(max_num_seqs: int | None) -> int:
    """The streams that the start plans for before it sizes the KV cache (the profile run, its CUDA graphs, the
    host buffers of offloaded experts, the row-invariant scope): a given --max-num-seqs, else memory.AUTO_STREAMS,
    the most that the automatic count (memory.engine_streams) can take."""
    return memory.AUTO_STREAMS if max_num_seqs is None else max_num_seqs


def profile_prompts(budget: int, max_model_len: int, max_num_seqs: int, logprobs_chunk: int,
                    single: bool = False) -> list[int]:
    """The prompt lengths of the engine's profile run: together the largest prompt step that the scheduler makes
    (the prefill budget, or fewer tokens when max_num_seqs prompts of the longest length, max_model_len - 1, take
    less), each at most that long. The first prompt has prompt_logprobs and takes at most logprobs_chunk tokens.
    The scheduler runs at most max_num_seqs prompts in a step, the first max_num_seqs in the first step: when the
    prompts are more, the first max_num_seqs of them stay, and prompts of the largest step follow (at most
    max_num_seqs of them, so they run in one step). With one stream the steps were the chunk and the budget less the
    chunk, and the step of one request of the whole budget was not measured: Qwen3.8 27B QUASAR NVFP4 on one GPU
    measured prompt steps of 1,451,873,792 bytes with one stream and 1,549,125,632 bytes with eight (seventy 2.1.0,
    2026-12-25). single (prefill steps of one request, the row-invariant
    mode): the prompt_logprobs prompt, then one prompt of the whole budget (each its own step, the largest step of
    one request)."""
    longest = max(1, max_model_len - 1)
    if single:
        return [min(logprobs_chunk, budget, longest), min(budget, longest)]
    total = min(budget, max_num_seqs * longest)
    sizes = [min(logprobs_chunk, total, longest)]
    rest = total - sizes[0]
    while rest > 0:
        sizes.append(min(rest, longest))
        rest -= sizes[-1]
    if len(sizes) > max_num_seqs:
        sizes = sizes[:max_num_seqs]
        rest = total
        while rest > 0:
            sizes.append(min(rest, longest))
            rest -= sizes[-1]
    return sizes


PROFILE_TOKEN = 1000
"""The first token id of the profile prompts (a plain token of every family's vocabulary: the special tokens of the
tokenizers that seventy reads come before it or near the end of the vocabulary)."""


def profile_tokens(n: int, index: int, vocab: int, spread: bool) -> list[int]:
    """The token ids of profile prompt index of n tokens: PROFILE_TOKEN repeated, or (spread) a fixed sequence of
    plain tokens from PROFILE_TOKEN (a quarter of a smaller vocabulary) up to the lower half of the vocabulary (at
    most 100,000), each prompt its own, whose rows a mixture of experts routes to many experts."""
    if not spread:
        return [min(PROFILE_TOKEN, vocab - 1)] * n
    low = min(PROFILE_TOKEN, vocab // 4)
    span = max(1, min(100_000, vocab // 2) - low)
    return [low + (j * 40_503 + index * 7_919) % span for j in range(n)]


def display_name(path: str | Path) -> str:
    """owner/name for a Hugging Face cache snapshot folder, else the folder name."""
    for part in Path(path).parts:
        if part.startswith("models--"):
            return part[len("models--"):].replace("--", "/")
    return Path(path).name


class CollectiveFailure(RuntimeError):
    """The tensor-parallel group stopped: another rank failed, or a wait of the peer-to-peer all-reduce gave up
    (distributed.FailureWord). The message has the first reason."""


FAILED_CLOSE_S = 10.0
"""Seconds that rank 0 may take to start closing after a recorded failure of a rank (Engine._watch_workers)."""


def _stage(name: str, detail: str = "") -> None:
    """A startup progress line for the control panel (see seventy.panel.supervisor)."""
    print(f"seventy-stage: {name} {detail}".rstrip(), flush=True)


def _say_cpu_layers(model) -> None:
    """Say how many MoE layers of the model the CPU computes with --expert-compute cpu (the others stay on the GPU
    path: memory.cpu_expert_types_ok), and how many of them keep a GPU expert cache (moe.pool_of; --expert-cache,
    memory.EXPERT_CACHE)."""
    from ..model import moe

    mlps = [getattr(layer, "mlp", None) for layer in getattr(model, "layers", [])]
    layers = [m for m in mlps if isinstance(m, (moe.MoE, moe.Inkling2MoE))]
    if layers:
        cpu = [m for m in layers if m.cpu is not None]
        cached = sum(moe.pool_of(m) is not None for m in cpu)
        print(f"seventy: --expert-compute cpu: the CPU computes the experts of {len(cpu)} of {len(layers)} MoE layers; "
              f"{cached} of them keep a GPU expert cache (--expert-cache {memory.EXPERT_CACHE}, --expert-cache-copy "
              f"{memory.EXPERT_CACHE_COPY})", flush=True)


def _gpu_label(index: int) -> str:
    """The GPU id as the user gave it in --gpus (CUDA_VISIBLE_DEVICES), for the CUDA device index."""
    ids = [s.strip() for s in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if s.strip()]
    return ids[index] if index < len(ids) else str(index)


def _check_gpus(devices: list[int]) -> None:
    """Stop on GPUs other than the V100 (compute capability 7.0), as the control panel does: the kernel library
    holds sm_70 code only, and seventy is tested only on V100 GPUs."""
    for i in devices:
        p = torch.cuda.get_device_properties(i)
        if (p.major, p.minor) != (7, 0):
            raise RuntimeError(f"GPU {_gpu_label(i)} ({p.name}) has compute capability {p.major}.{p.minor}; seventy "
                               f"runs only on V100 GPUs (compute capability 7.0)")


def make_drafter(spec: str, model_path: str, model, device, dtype, par):
    """The drafter of a draft spec: "mtp:K" (the model's own MTP layer, K tokens), a DSpark checkpoint folder or a
    DFlash2 checkpoint folder."""
    if spec.startswith("mtp:"):
        from .. import families

        return families.of(model.cfg).mtp_drafter(model_path, model, device, dtype, par, int(spec[4:]))
    from ..model.dspark import DSparkDrafter, is_dspark

    if is_dspark(spec):
        return DSparkDrafter(spec, model, device, dtype, par=par)
    from ..model.dflash2 import Drafter

    return Drafter(spec, model, device, dtype, par=par)


@contextmanager
def _plain_load_shortage(part: str, config: EngineConfig, tp: int, cfg, device: torch.device):
    """Turns a CUDA out-of-memory error while loading part ("the model" or "the drafter") on device into a
    RuntimeError that says that the start does not fit (memory.load_shortage), with the options that apply."""
    try:
        yield
    except torch.OutOfMemoryError:
        used = torch.cuda.memory_allocated(device)
        total = distributed.memory_cap(device, getattr(config, "gpu_memory_utilization", 1.0),
                                       getattr(config, "gpu_memory_limit", None))
        capped = total < torch.cuda.get_device_properties(device).total_memory
        offload = config.expert_offload < 1.0 and memory.can_offload(cfg, config.model)
        raise RuntimeError(memory.load_shortage(part, used, total, tp, bool(config.draft_model), offload,
                                                capped)) from None


def _check_expert_profile(config: EngineConfig, cfg) -> None:
    """Stop before loading when --expert-profile names a file that cannot be this model's profile
    (expert_profiles.profile_problem): the engine would not use it and would replace it when it stops."""
    if getattr(config, "expert_profile", None):
        from ..expert_profiles import profile_problem

        why = profile_problem(config.expert_profile, cfg.text)
        if why:
            raise ValueError(f"--expert-profile {config.expert_profile}: {why}; give a profile of this model or the "
                             f"path of a new file")


def _check_weights_fit(config: EngineConfig, devices: list[int], cfg) -> str | None:
    """Stop before loading when the checkpoint files divided over the GPUs, with memory.start_minimum (the least memory
    outside the weights of measured starts and the least activation reserve, or the reserve set by hand), are larger
    than the memory cap of the smallest GPU (distributed.memory_cap: its memory, at most --gpu-memory, times
    --gpu-memory-utilization): the load or the first prompt step would end in a CUDA out-of-memory error. The weights
    take about the size of the checkpoint files, less the experts kept in host memory (--expert-offload) and the
    tensors that the start does not load (the MTP layer without the MTP drafter, the vision tower with --no-vision),
    plus the copy of the output head of a model with tied embeddings and the parts that every GPU holds
    (memory.start_weights, the rule of the panel's first plan), a loop adapter (memory.loop_adapter_bytes) and the
    LoRA adapters (memory.lora_adapter_bytes: the --lora-memory room, or the adapters of --lora-modules, and the
    runtime's tables, as the plan counts them); a DFlash2 or DSpark drafter takes memory.drafter_gpu_bytes on each
    GPU. With offload, host memory holds the offloaded experts and the ones that take turns in the GPU slots
    (memory.expert_host_share; in the layers that the CPU computes, memory.cpu_expert_layers, those of their GPU
    expert pool, which keeps a second copy of the row factors of NVFP4 experts on the GPU: memory.pool_factor_bytes),
    and each GPU keeps two banks of its host experts for prefill (moe.PrefillStage). The host-memory
    check counts these experts, a GGUF embedding table, the logits buffer, the copies of the LoRA adapters with
    --lora-memory in page-locked memory and those of their routed-expert terms in the layers that the CPU computes
    (memory.host_memory, the rule of the panel's figure), and the n-gram tables
    when they are preloaded. When the copies of the GPU expert
    pool's experts make the host memory short (the available memory less memory.CPU_POOL_SPARE) and the start fits
    without them, the pool turns off (memory.cpu_pool_off) with a note, and the weights are those without the pool. An
    MTP drafter in a separate GGUF file (Family.gguf_mtp_bytes) counts as a drafter. With --dense-q8 the dense
    weights count in Q8_0 blocks (memory.dense_q8_change, as the plan counts them).
    Returns the n-gram table mode of the start (memory.ngram_mode of --ngram-table, SEVENTY_NGRAM_TABLE, with the
    host memory of the start: the experts in host memory, the page-locked buffers and a host tier of the prefix cache
    set by hand, as the panel's plan counts them), or None for a model without n-gram tables."""
    offload = getattr(config, "expert_offload", 0.0)
    if not 0.0 <= offload <= 1.0:
        raise RuntimeError(f"--expert-offload is a share of the experts from 0 to 1, not {offload}")
    if offload > 0 and not memory.can_offload(cfg, config.model):
        raise RuntimeError("--expert-offload keeps routed experts of a mixture-of-experts model in host memory, and "
                           "this model has none that can stay there; leave it out")
    layers = (memory.cpu_expert_layers(config.model, cfg)
              if (getattr(config, "expert_compute", None) or cpu_experts.COMPUTE) == "cpu" else None)
    pool_layers = layers.pool if layers and not getattr(config, "expert_disk", 0.0) else frozenset()
    need, host = memory.offload_split(config.model, cfg, len(devices), offload,
                                      cpu_layers=layers.cpu if layers else frozenset(), pool_layers=pool_layers)
    vision = getattr(config, "vision", True)
    if vision and getattr(config, "vision_precision", "fp16") == "fp32":
        fam = families.of(cfg)
        need += memory.vision_fp32_growth(config.model, fam.vision_prefixes, len(devices), fam.vision_whole)
    disk = getattr(config, "expert_disk", 0.0)
    problem = memory.disk_problem(cfg, config.model, offload, disk, getattr(config, "expert_compute", None))
    if problem:
        raise RuntimeError(f"--expert-disk {problem}")
    table = memory.host_table_bytes(config.model)
    setting = os.environ.get("SEVENTY_NGRAM_TABLE")
    gib = getattr(config, "host_cache_gib", None)
    hand = int(gib * 2**30) if gib and getattr(config, "prefix_cache", True) else 0
    lora_gib = getattr(config, "lora_memory_gib", None)
    lora = memory.lora_host_bytes(config.model, [p for _, p in getattr(config, "lora_modules", None) or ()],
                                  None if lora_gib is None else int(lora_gib * 2**30), len(devices),
                                  layers.cpu if layers is not None and offload > 0 else frozenset())

    def table_mode(pinned: memory.HostMemory, free: int | None) -> tuple[str | None, int]:
        """The n-gram table mode with the page-locked memory pinned, and the table bytes that it keeps in host
        memory."""
        mode = memory.ngram_mode(setting, table, free, pinned.total + hand) if table else None
        return mode, table if mode == "preload" else 0

    mode = None
    if offload > 0 or table:
        streams = start_streams(getattr(config, "max_num_seqs", None))
        drafts = memory.draft_tokens(cfg, config.draft_model, getattr(config, "mtp_tokens", None))
    if offload > 0:
        ram, _, in_files = memory.expert_disk_split(config.model, cfg, len(devices), offload, disk, host=host)
        pinned = memory.host_memory(config.model, cfg, ram, streams, drafts, lora=lora)
        free = memory.available_host_memory()
        mode, kept = table_mode(pinned, free)
        if (pool_layers and free is not None
                and pinned.total + kept > free - memory.CPU_POOL_SPARE):
            need_alone, host_alone = memory.offload_split(config.model, cfg, len(devices), offload,
                                                          cpu_layers=layers.cpu)
            ram_alone, _, files_alone = memory.expert_disk_split(config.model, cfg, len(devices), offload, disk,
                                                                 host=host_alone)
            pinned_alone = memory.host_memory(config.model, cfg, ram_alone, streams, drafts, lora=lora)
            mode_alone, kept_alone = table_mode(pinned_alone, free)
            if pinned_alone.total + kept_alone <= free:
                fallbacks.report(f"the GPU expert cache is off: with the copies of its experts, host memory needs "
                                 f"{(pinned.total + kept) / 2**30:.1f} GiB, and {free / 2**30:.1f} GiB is available "
                                 f"({memory.CPU_POOL_SPARE >> 30} GiB stays free); decode steps compute the GPU's "
                                 f"experts with its own kernels (as with --expert-cache off)")
                memory.cpu_pool_off()
                ram, in_files, pinned = ram_alone, files_alone, pinned_alone
                need = need_alone
                mode, kept = mode_alone, kept_alone
        if free is not None and pinned.total + kept > free:
            files = f", {in_files / 2**30:.1f} GiB stay in the model files" if disk else ""
            tables = f"the model's n-gram tables take {kept / 2**30:.1f} GiB, " if kept else ""
            adapters = f", the LoRA adapters' copies {lora / 2**30:.1f} GiB" if lora else ""
            raise RuntimeError(f"--expert-offload {offload} keeps about {ram / 2**30:.1f} GiB of "
                               f"experts in host memory{files} (and {tables}its embedding table and logits buffer "
                               f"{pinned.buffers / 2**30:.1f} GiB{adapters}), but {free / 2**30:.1f} GiB is "
                               f"available; use a smaller share{' or a larger --expert-disk' if disk < 1 else ''}")
    elif table:
        mode, _ = table_mode(memory.host_memory(config.model, cfg, 0, streams, drafts, lora=lora),
                             memory.available_host_memory())
    if lora and offload == 0:
        free = memory.available_host_memory()
        if free is not None and lora > free:
            raise RuntimeError(f"--lora-memory keeps a copy of every LoRA adapter in host memory, "
                               f"{lora / 2**30:.1f} GiB, but {free / 2**30:.1f} GiB is available; leave it out")
    drafter = bool(config.draft_model and config.draft_model != "mtp")
    own = 0
    if drafter:
        head = memory.head_in_fp16(cfg, config.model, os.environ.get("SEVENTY_DENSE_Q8") == "1")
        own = memory.drafter_gpu_bytes(memory.drafter_config(config.draft_model), cfg, len(devices), head)
    mtp = config.draft_model == "mtp"
    drafter = drafter or (mtp and families.of(cfg).gguf_mtp_bytes(config.model) > 0)
    per_gpu = (memory.start_weights(cfg, need, len(devices), config.model, mtp, vision, offload)
               + memory.loop_adapter_bytes(cfg) + own
               + memory.lora_adapter_bytes(config.model, [p for _, p in getattr(config, "lora_modules", None) or ()],
                                           None if lora_gib is None else int(lora_gib * 2**30)))
    if os.environ.get("SEVENTY_DENSE_Q8") == "1":
        per_gpu += memory.dense_q8_change(config.model, cfg, len(devices), mtp)
    utilization = getattr(config, "gpu_memory_utilization", 1.0)
    limit = getattr(config, "gpu_memory_limit", None)
    total = min(distributed.memory_cap(i, utilization, limit) for i in devices)
    reserve = getattr(config, "activation_reserve_gib", None)
    reserve = None if reserve is None else int(reserve * 2**30)
    if per_gpu + memory.start_minimum(reserve) > total:
        offloadable = offload < 1.0 and memory.can_offload(cfg, config.model)
        capped = total < min(torch.cuda.get_device_properties(i).total_memory for i in devices)
        raise RuntimeError(memory.weights_shortage(per_gpu, total, len(devices), drafter, offloadable, reserve,
                                                   capped))
    return mode


class Engine:
    def _draft_spec(self, config: EngineConfig) -> str | None:
        """What the ranks build the drafter from: "mtp:K" for the model's MTP layer (K: --mtp-tokens, or
        mtp_tokens_default for the model), else the drafter folder."""
        if config.draft_model == "mtp":
            return f"mtp:{config.mtp_tokens or mtp_tokens_default(self.model_config.architecture)}"
        return config.draft_model

    START_GRACE = 20.0
    """Seconds that rank 0 gets to stop a failed start itself after a tensor-parallel worker exits (it raises the
    worker's error where it waits for a worker message) before the worker watch ends the process."""

    def __init__(self, config: EngineConfig):
        self._closing, self._starting, self.workers = False, True, []
        try:
            self._start(config)
        except BaseException:
            self._closing = True
            for p in self.workers:
                if p.is_alive():
                    p.terminate()
                p.join(timeout=10)
            raise
        self._starting = False

    def _start(self, config: EngineConfig) -> None:
        """Load the model on every rank, size the caches and build the runners (the body of __init__)."""
        self.config = config
        self.fallbacks: list[str] = []
        fallbacks.taken()
        faulthandler.register(signal.SIGUSR1, all_threads=True)
        tp = config.tensor_parallel
        distributed.share_cpus(tp)
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        self.device = torch.device(config.device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", 0 if tp > 1 else torch.cuda.current_device())
        path = Path(config.model)
        loop = (config.loop_adapter, config.loop_passes) if config.loop_adapter and config.loop_passes > 1 else None
        self.model_config = load_config(path, yarn_factor=config.yarn_factor, loop=loop)
        family = families.of(self.model_config)
        with_lora = bool(config.lora_modules) or config.lora_memory_gib is not None
        if config.kv_dtype is None:
            config.kv_dtype = family.start_kv_default(self.model_config, with_lora)
        problem = family.start_kv_problem(self.model_config, config.kv_dtype, with_lora)
        if problem:
            raise ValueError(f"{problem}, not {config.kv_dtype}")
        _check_expert_profile(config, self.model_config)
        if config.vision_precision not in family.vision_precisions:
            raise ValueError(f"the vision tower of {family.display_name} models runs in "
                             f"{' or '.join(family.vision_precisions)}, not {config.vision_precision}")
        notice = exact_drafts_mode(config.exact_drafts, lambda: family.row_invariant_gap(self.model_config,
                                                                                        config.kv_dtype))
        if notice:
            print(f"seventy: {notice}", flush=True)
        gap = family.row_invariant_gap(self.model_config, config.kv_dtype) if kernels.ROW_INVARIANT else None
        if gap is not None:
            raise ValueError(f"SEVENTY_ROW_INVARIANT=1 does not cover this model: {gap}. Unset it to run the model.")
        ngram = None
        if self.device.type == "cuda":
            devices = [self.device.index] if tp == 1 else list(range(tp))
            _check_gpus(devices)
            ngram = _check_weights_fit(config, devices, self.model_config)
        if self.device.type == "cuda" and tp > 1 and not distributed.peer_access(tp):
            fallbacks.report("not every pair of these GPUs has peer-to-peer access (NVLink or PCIe P2P); every "
                             "all-reduce uses NCCL, which is slower")
        torch.cuda.set_device(self.device)
        self._cap = (distributed.memory_cap(self.device, config.gpu_memory_utilization, config.gpu_memory_limit)
                     if self.device.type == "cuda" else 0)
        self._capped = self.device.type == "cuda" and self._cap < torch.cuda.get_device_properties(
            self.device).total_memory
        self._cap_checked = time.monotonic()
        self._keep = 0
        self._pool_peak = 0
        kv_dtype = torch.float16 if config.kv_dtype == "fp16" else torch.int8
        self.workers, peers = [], []
        self._store = distributed.master_store(tp) if tp > 1 else None
        port = self._store.port if self._store is not None else 0
        if tp > 1:
            _stage("workers", f"starting {tp - 1} tensor-parallel worker processes")
            ctx = mp.get_context("spawn")
            for rank in range(1, tp):
                parent, child = ctx.Pipe()
                p = ctx.Process(target=_worker_entry, daemon=True, name=f"rank {rank}",
                                args=(rank, tp, port, "nccl", f"cuda:{rank}", str(path), "float16",
                                      config.gpu_memory_utilization, child, None, self._draft_spec(config),
                                      config.yarn_factor, config.expert_offload, config.expert_profile,
                                      config.vision, loop),
                                kwargs=dict(vision_precision=config.vision_precision,
                                            expert_compute=getattr(config, "expert_compute", None),
                                            expert_disk=config.expert_disk,
                                            memory_limit=config.gpu_memory_limit, ngram_mode=ngram,
                                            row_invariant=kernels.ROW_INVARIANT,
                                            exact_attention=kernels.EXACT_ATTENTION,
                                            prompt_default=kernels.PROMPT_DEFAULT,
                                            lora_modules=config.lora_modules,
                                            lora_budget=self._lora_budget(config)))
                p.start()
                child.close()
                self.workers.append(p)
                peers.append(parent)
            self._watch_start()
            distributed.init(0, tp, port, "nccl", self._store)
        compute = getattr(config, "expert_compute", None)
        if self.device.type == "cuda" and (compute or cpu_experts.COMPUTE) != "cpu":
            distributed.bind_numa(self.device, tp)
        from .worker import load_shard

        distributed.hold_cap(self.device, self._cap)
        with_loop = (f" with the loop adapter {display_name(config.loop_adapter)}, {config.loop_passes} passes"
                     if loop else "")
        _stage("weights", f"loading {display_name(path)} on {tp} GPU(s){with_loop}")
        with _plain_load_shortage("the model", config, tp, self.model_config, self.device):
            _, self.model = load_shard(str(path), 0, tp, self.device, torch.float16, yarn_factor=config.yarn_factor,
                                       expert_offload=config.expert_offload, expert_profile=config.expert_profile,
                                       vision=config.vision, loop=loop, expert_compute=compute,
                                       vision_precision=config.vision_precision, expert_disk=config.expert_disk,
                                       ngram_mode=ngram)
        torch.cuda.synchronize()
        weights = torch.cuda.memory_allocated(self.device)
        if (compute or cpu_experts.COMPUTE) == "cpu":
            _say_cpu_layers(self.model)
        say_placement(self.model)
        self.drafter = None
        if config.draft_model:
            _stage("drafter", "loading the MTP layer" if config.draft_model == "mtp"
                   else f"loading {display_name(config.draft_model)}")
            with _plain_load_shortage("the drafter", config, tp, self.model_config, self.device):
                self.drafter = make_drafter(self._draft_spec(config), str(path), self.model, self.device,
                                            torch.float16, self.model.par)
            if getattr(self.drafter, "notice", None):
                print(f"seventy: {self.drafter.notice}", flush=True)
        if kernels.ROW_INVARIANT:
            why = row_invariant_scope(start_streams(config.max_num_seqs),
                                      family.row_invariant_tokens(self.model_config),
                                      self.drafter.cfg.block if self.drafter is not None else None)
            if why is not None and kernels.PROMPT_DEFAULT:
                raise ValueError(f"--exact-drafts does not cover these settings: {why}. Leave it off or change "
                                 "them.")
            if why is not None:
                raise ValueError(f"SEVENTY_ROW_INVARIANT=1 does not cover these settings: {why}. Unset it or "
                                 "change them.")
        torch.cuda.synchronize()
        drafter_bytes = torch.cuda.memory_allocated(self.device) - weights
        self.lora = None
        self._leaving: set[str] = set()
        self._loaded_later: set[str] = set()
        self._lora_key = None
        if config.lora_modules is not None or config.lora_memory_gib is not None:
            from .. import lora_runtime

            kv_note = f"; {family.display_name} models keep the KV cache in {family.lora_kv.upper()} with adapters" \
                if family.lora_kv else ""
            _stage("adapters", f"loading {len(config.lora_modules or ())} LoRA adapter(s){kv_note}")
            self.lora = lora_runtime.start(self.model, str(path), list(config.lora_modules or ()),
                                           self.model_config.text.hidden_size, self.device, self._lora_budget(config))
            held = ", ".join(self.lora.adapters) or "no adapter yet"
            _stage("adapters", f"{held}: {self.lora.gpu_bytes() / 2**20:.1f} MiB, room for "
                               f"{self.lora.spare() / 2**20:.1f} MiB more, and {self.lora.nbytes() / 2**20:.1f} MiB "
                               "of tables on the first GPU")
        upload.release()
        for conn, proc in zip(peers, self.workers):
            _expect(conn, "loaded", proc)
        self._peers = peers
        self._kv_dtype = kv_dtype
        distributed.hold_cap(self.device, self._cap)
        if config.activation_reserve_gib is None:
            reserve, measured = self._measure_reserve()
        else:
            reserve, measured = int(config.activation_reserve_gib * 2**30), {}
        distributed.hold_cap(self.device, self._cap)
        spare = self.lora.spare() if self.lora is not None else 0
        budgets = [distributed.memory_budget(self.device, config.gpu_memory_utilization, reserve + spare,
                                             config.gpu_memory_limit)]
        for conn, proc in zip(peers, self.workers):
            conn.send(("budget", reserve))
            budgets.append(tuple(_expect(conn, "budget", proc)))
        budget_min, tightest_total = min(budgets)
        mtp = config.draft_model == "mtp"
        split = memory.kv_split(self.model_config, tp, config.block_size)
        per_block = memory.kv_bytes_per_block(self.model_config, config.block_size, config.kv_dtype, tp,
                                              extra_layers=int(mtp), split=split)
        ring = self.drafter.ring_bytes_per_slot() if self.drafter is not None else 0
        per_slot = memory.state_bytes_per_slot(self.model_config, tp, extra_layers=int(mtp),
                                               kv_dtype=config.kv_dtype) + ring
        has_host = memory.host_tier(config.host_cache_gib, config.prefix_cache, tp, per_block, per_slot, 1)[1] > 0
        narrow, extra = self._narrow_set(budget_min, per_slot, per_block, has_host)
        budget_min -= extra
        auto = config.max_num_seqs is None
        config.max_num_seqs = memory.engine_streams(config.max_num_seqs, budget_min, per_slot, per_block,
                                                    config.max_model_len, config.block_size, config.prefix_cache,
                                                    config.cache_entries, has_host)
        num_blocks, entries = memory.kv_blocks(budget_min, config.max_num_seqs, per_slot, per_block,
                                               config.max_model_len, config.block_size, config.prefix_cache,
                                               config.cache_entries, has_host, config.prefill_budget,
                                               kernels.ROW_INVARIANT)
        self._checkpoint, checkpoints, self._checkpoint_tail = memory.checkpoint_slots(
            budget_min, config.max_num_seqs, entries, per_slot, per_block, config.max_model_len, config.block_size,
            config.prefill_budget, kernels.ROW_INVARIANT)
        if auto:
            whole = (num_blocks * config.block_size >= config.max_model_len
                     and config.max_num_seqs >= memory.AUTO_FULL_STREAMS)
            target = (f"hold one request at the full context ({config.max_model_len:,} tokens)" if whole else
                      f"leave a KV cache of at least {min(memory.SMALL_KV_TOKENS, config.max_model_len):,} tokens")
            _stage("cache", f"{config.max_num_seqs} streams: the most of {memory.AUTO_STREAMS} that {target} "
                            f"(--max-num-seqs sets them)")
        slots = config.max_num_seqs
        need = -(-config.max_model_len // config.block_size)
        total_slots = slots + entries + checkpoints
        state = (total_slots + 1) * per_slot
        if num_blocks < min(need, 64):
            offload = getattr(config, "expert_offload", 0.0) < 1.0 and memory.can_offload(self.model_config,
                                                                                         config.model)
            raise RuntimeError(memory.kv_shortage(budget_min, state, slots, entries, offload))
        _stage("cache", f"{num_blocks * config.block_size} KV tokens on each GPU")
        small = memory.small_kv_warning(num_blocks * config.block_size, config.max_model_len, slots, per_slot)
        if small:
            print(f"seventy: {small}", flush=True)
        if entries:
            more = (f" and {checkpoints} checkpoints of long prompts (one every {self._checkpoint:,} tokens)"
                    if checkpoints else "")
            _stage("cache", f"{entries} saved prompt states{more} on each GPU")
        elif config.prefix_cache:
            _stage("cache", "no GPU memory is left for saved prompt states: the prefix cache is off")
        host = memory.host_tier(config.host_cache_gib, config.prefix_cache, tp, per_block, per_slot,
                                need * total_slots)
        if host[0]:
            _stage("cache", f"{host[0] * config.block_size} KV tokens and {host[1]} states in host memory "
                            f"({(host[0] * per_block + host[1] * per_slot) * tp / 2**30:.1f} GiB, all GPUs)")
        graphs = self._build(num_blocks, total_slots, entries, config.cuda_graphs, host, narrow, checkpoints)
        self.fallbacks = self._fallbacks()
        self._keep = memory.SERVE_KEEP if self.device.type == "cuda" else 0
        in_use = self._hold_cap()
        self.memory = {"gpu_total": tightest_total, "cap": self._cap, "in_use": in_use,
                       "start_peak": getattr(self, "_start_peak", 0),
                       "host_cache": (host[0] * per_block + host[1] * per_slot) * tp,
                       "weights": weights, "drafter": drafter_bytes, "kv": num_blocks * per_block, "state": state,
                       "graphs": graphs, "budget_min": budget_min, "reserve": reserve, "second_graph_set": extra,
                       "start_alloc_retries": sum(getattr(self, "_retries_ready", ())), "alloc_retries": 0,
                       "alloc_retries_ranks": [0] * tp, **measured}
        self.peer_alloc_retries = list(getattr(self, "_retries_ready", [0])[1:])

    def _build(self, num_blocks: int, total_slots: int, entries: int, graphs: bool,
               host: tuple[int, int] = (0, 0), narrow: bool = False, checkpoints: int = 0) -> int:
        """The KV cache, state slots, runner, CUDA graphs and scheduler on every rank, for num_blocks blocks and
        total_slots slots (entries of them prefix-cache entries, checkpoints of them the checkpoints of long prompts:
        memory.checkpoint_slots). The graphs have the buckets of the configured
        streams (start_streams of max_num_seqs: the profile run's small cache comes before the automatic count),
        also on a small cache; narrow: the speculative graphs' second set too (_narrow_set). Returns the memory the
        graphs took on this GPU: the allocator gives its cached free blocks back first, because the capture gives them
        back at its end (torch.cuda.empty_cache in graphs.py and spec_graphs.py), which hid the graphs' growth
        (Inkling 2 Mini with its DSpark drafter on one GPU: 0 bytes measured, 186 MiB built)."""
        config, tp = self.config, self.config.tensor_parallel
        for conn in self._peers:
            conn.send_bytes(pickle.dumps(("init", num_blocks, config.block_size, total_slots, config.kv_dtype, host,
                                          config.max_model_len)))
        mtp = config.draft_model == "mtp"
        self.cache = ModelCache(self.model_config.text, num_blocks, config.block_size, total_slots, torch.float16,
                                self.device, par=Parallel(0, tp), kv_dtype=self._kv_dtype,
                                kv_group=families.KV_GROUP if config.kv_dtype == "int8g32" else 0,
                                extra_attention_layers=(self.model_config.text.num_layers,) if mtp else (),
                                kv_split=memory.kv_split(self.model_config, tp, config.block_size),
                                max_context=config.max_model_len)
        if self.drafter is not None:
            self.drafter.allocate(total_slots)
            self.cache.slot_peers.append(self.drafter)
        if host[0]:
            self.cache.allocate_host(*host)
        for conn, proc in zip(self._peers, self.workers):
            _expect(conn, "ok", proc)
        self.runner = ModelRunner(self.model, self.cache, self.device, self._peers, self.drafter,
                                  getattr(self, "lora", None))
        self._mtp_ready: dict[int, bool] = {}
        slots = start_streams(config.max_num_seqs)
        need = -(-config.max_model_len // config.block_size)
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        before_graphs = torch.cuda.memory_reserved(self.device)
        if graphs:
            _stage("graphs", "capturing CUDA graphs")
        if graphs and self.drafter is not None:
            margin = self.drafter.table_margin(config.block_size) if self.runner.mtp else 0
            self.runner.capture_spec(need + margin, *self._spec_buckets(slots), narrow)
            self._spec_driver = self.runner.spec_graphs.driver
        if graphs and self.drafter is None:
            self.runner.capture(need, memory.decode_buckets(slots))
        torch.cuda.synchronize(self.device)
        graph_bytes = max(0, torch.cuda.memory_reserved(self.device) - before_graphs)
        self.scheduler = Scheduler(num_blocks, config.block_size, total_slots, config.max_model_len,
                                   prefill_budget=config.prefill_budget, max_running=min(slots, total_slots),
                                   cache_entries=entries, host_blocks=host[0], host_slots=host[1],
                                   single_prefill=kernels.ROW_INVARIANT, exact_reuse=kernels.ROW_INVARIANT,
                                   max_step_rows=ROW_INVARIANT_ROWS if kernels.ROW_INVARIANT or graphs else 0,
                                   checkpoint_tokens=getattr(self, "_checkpoint", 0) if entries else 0,
                                   checkpoint_slots=checkpoints,
                                   checkpoint_tail=getattr(self, "_checkpoint_tail", 0),
                                   draft_reach=getattr(self.drafter, "draft_reach", lambda: 0)())
        if getattr(self, "lora", None) is not None:
            self.scheduler.admit = self._lora_admit
            self._lora_key = self.lora.graph_key()
        self.eos = tuple(self.model_config.text.eos_token_ids)
        self._ids = itertools.count()
        self.requests: dict[str, Request] = {}
        self.stats = {"steps": 0, "prompt_tokens": 0, "generated_tokens": 0, "preemptions": 0, "cache_hits": 0,
                      "cache_hit_tokens": 0, "host_stored": 0, "host_hits": 0, "host_hit_tokens": 0,
                      "verify_steps": 0, "drafted_tokens": 0, "accepted_tokens": 0,
                      "images": 0, "accepted_at": [0] * (self.drafter.cfg.block - 1 if self.drafter else 0)}
        return graph_bytes

    def _spec_buckets(self, slots: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """(speculative buckets, plain buckets) of the speculative graphs of slots streams."""
        from .graphs import spec_buckets

        limit = max(1, min(slots, 64 // self.drafter.cfg.block))
        return spec_buckets(limit), tuple(b for b in memory.decode_buckets(slots) if b > limit)

    def _narrow_set(self, budget: int, per_slot: int, per_block: int, host: bool) -> tuple[bool, int]:
        """(whether the start captures the speculative graphs' second set, the bytes of the KV budget that it
        takes). The second set (graphs without the whole-vocabulary work, on tensor parallel ranks only: 0.10 to
        0.20 ms less per step on 2 and 4 GPUs) is captured only when it costs no planned capacity: the streams
        and the KV target that the start meets with budget (memory.capacity) stay the same with budget less its
        memory (spec_graphs.narrow_bytes of the profile's graph memory, the driver measure of SpecGraphs.capture).
        Flash-Next with its MTP drafter on three 32 GB GPUs: the second set took 278 MiB on each GPU, and the start
        held one full-context request with 2 streams instead of 8. With --activation-reserve the KV budget does not
        depend on the graphs (they take the set reserve), so the second set is captured."""
        from . import spec_graphs

        config = self.config
        if self.drafter is None or not config.cuda_graphs or not spec_graphs.second_set(self.model):
            return False, 0
        if config.activation_reserve_gib is not None:
            return True, 0
        driver = getattr(self, "_spec_driver", None)
        if not driver:
            return False, 0
        args = (per_slot, per_block, config.max_model_len, config.block_size, config.prefix_cache,
                config.cache_entries, host)
        streams = memory.engine_streams(config.max_num_seqs, budget, *args)
        extra = spec_graphs.narrow_bytes(driver, spec_graphs.key_count(self.drafter, *self._spec_buckets(streams)))
        now = memory.capacity(config.max_num_seqs, budget, *args)
        less = memory.capacity(config.max_num_seqs, budget - extra, *args)
        mib = extra / 2**20
        what = "the second set of speculative graphs (steps without the whole-vocabulary work)"
        if now == less:
            _stage("graphs", f"{what} takes {mib:,.0f} MiB more of each GPU and keeps "
                             f"{memory.capacity_text(now, config.max_model_len)}: captured")
            return True, extra
        _stage("graphs", f"{what} would take {mib:,.0f} MiB more of each GPU and leave "
                         f"{memory.capacity_text(less, config.max_model_len)} instead of "
                         f"{memory.capacity_text(now, config.max_model_len)}: not captured")
        return False, 0

    def _hold_cap(self) -> int:
        """Hold the memory cap again on every rank once the KV cache and the CUDA graphs are in place (the memory
        outside PyTorch's pool can grow during the start: distributed.hold_cap), from now on with the memory that the
        pool keeps free for the allocations outside it (self._keep: memory.SERVE_KEEP, also below a cap of the whole
        GPU), and return the memory in use on the fullest GPU. With a cap below the GPU's memory, a GPU whose memory
        in use is above the cap stops the start: the cap holds for every allocation, also those outside PyTorch (the
        CUDA context, NCCL, the libraries), also for the peak of the start (distributed.start_peak: NCCL makes its
        buffers in the profile run, after the limit of that stage was set)."""
        if self.device.type != "cuda":
            return 0
        self._cap_checked = time.monotonic()
        distributed.hold_cap(self.device, self._cap, self._keep)
        used = [(distributed.memory_in_use(self.device), distributed.start_peak(self.device, self._pool_peak),
                 distributed.alloc_retries(self.device))]
        for conn in self._peers:
            conn.send_bytes(pickle.dumps(("cap", self._keep)))
        for conn, proc in zip(self._peers, self.workers):
            used.append(tuple(_expect(conn, "cap", proc)))
        top, peak = max(u[0] for u in used), max(u[1] for u in used)
        self._start_peak = peak
        self._retries_ready = [u[2] for u in used]
        if self._cap < torch.cuda.get_device_properties(self.device).total_memory:
            gib = lambda b: f"{b / 2**30:.2f}"
            if top > self._cap or peak > self._cap:
                raise RuntimeError(f"GPU memory cap of {gib(self._cap)} GiB: a GPU had up to {gib(peak)} GiB in use "
                                   f"during the start and has {gib(top)} GiB in use after it")
            _stage("memory", f"{gib(top)} GiB of the {gib(self._cap)} GiB cap in use on the fullest GPU (at most "
                             f"{gib(peak)} GiB during the start); the rest is kept for the activations")
        return top

    def _recheck_cap(self) -> None:
        """Hold the memory cap and the pool's free memory (self._keep) again on every rank while the engine serves
        (step calls it every CAP_CHECK_SECONDS): the memory outside PyTorch's pool can grow after the start (CUDA
        loads the code of a kernel when it first runs; NCCL and libraries make buffers at first use), and the pool's
        limit must count it. memory["in_use"] becomes the memory in use on the fullest GPU now. Under a cap below the
        GPU's memory, a GPU above the cap gives one line with the numbers for each new highest."""
        self._cap_checked = time.monotonic()
        distributed.hold_cap(self.device, self._cap, self._keep)
        used = [(distributed.memory_in_use(self.device), 0, distributed.alloc_retries(self.device))]
        for conn in self._peers:
            conn.send_bytes(pickle.dumps(("cap", self._keep)))
        for conn, proc in zip(self._peers, self.workers):
            used.append(tuple(_expect(conn, "cap", proc)))
        top = max(u[0] for u in used)
        self.memory["in_use"] = top
        self._count_retries([u[2] for u in used])
        if self._capped and top > max(self._cap, getattr(self, "_over_cap", 0)):
            self._over_cap = top
            print(f"seventy: GPU memory cap of {self._cap / 2**30:.2f} GiB: a GPU has {top / 2**30:.2f} GiB in use "
                  f"while serving (memory outside seventy's tensors grew after the start)", flush=True)

    def _count_retries(self, counts: list[int]) -> None:
        """Keep the allocator retries of every rank (counts: distributed.alloc_retries of rank 0, 1, ...):
        peer_alloc_retries (ranks 1 and up, since their process started; the engine's stats add them to rank 0's),
        memory["alloc_retries"] (all ranks since the engine was ready) and memory["alloc_retries_ranks"]. A retry
        gives the allocator's cached blocks back to CUDA with a device synchronization (about 35 ms in a prompt step
        of Inkling 2 Mini on one GPU), and the steps then needed more mapped memory than the activation reserve
        holds: each time the count grows, one line gives the numbers."""
        ready = getattr(self, "_retries_ready", None) or [0] * len(counts)
        since = [max(0, c - r) for c, r in zip(counts, ready)]
        self.peer_alloc_retries = counts[1:]
        total = sum(since)
        if total > self.memory.get("alloc_retries", 0):
            ranks = ", ".join(f"rank {i}: {n}" for i, n in enumerate(since) if n)
            print(f"seventy: GPU memory: the allocator retried {total} allocation(s) since the start ({ranks}): the "
                  f"steps needed more mapped memory than the activation reserve of "
                  f"{self.memory.get('reserve', 0) / 2**30:.2f} GiB holds", flush=True)
        self.memory["alloc_retries"], self.memory["alloc_retries_ranks"] = total, since

    def _teardown(self) -> None:
        """Free what _build made, on every rank."""
        self.runner.graphs = None
        self.runner.spec_graphs = None
        if self.drafter is not None:
            self.drafter.release_slots()
        self.cache = self.runner = self.scheduler = None
        self.requests = {}
        for conn in self._peers:
            conn.send_bytes(pickle.dumps(("free",)))
        for conn, proc in zip(self._peers, self.workers):
            _expect(conn, "ok", proc)
        gc.collect()
        torch.cuda.empty_cache()

    def _fallbacks(self) -> list[str]:
        """The reasons for slower paths that every rank reported while it loaded, measured and captured
        (seventy.fallbacks), each once."""
        for conn in self._peers:
            conn.send_bytes(pickle.dumps(("fallbacks",)))
        workers = [_expect(conn, "fallbacks", proc) for conn, proc in zip(self._peers, self.workers)]
        return fallbacks.merged(fallbacks.taken(), *workers)

    def _peak_reset(self) -> None:
        for conn in self._peers:
            conn.send_bytes(pickle.dumps(("peak_reset",)))
        torch.cuda.synchronize(self.device)
        self._pool_peak = max(getattr(self, "_pool_peak", 0), torch.cuda.max_memory_reserved(self.device))
        if getattr(self, "_pool_profile", None) is not None:
            self._pool_profile.note()
        torch.cuda.reset_peak_memory_stats(self.device)
        self._peak_base = torch.cuda.memory_allocated(self.device)

    def _profile_start(self) -> None:
        """Start the measure of the profile run's mapped memory on every rank (distributed.PoolProfile)."""
        for conn in self._peers:
            conn.send_bytes(pickle.dumps(("profile_start",)))
        torch.cuda.synchronize(self.device)
        self._pool_peak = max(getattr(self, "_pool_peak", 0), torch.cuda.max_memory_reserved(self.device))
        self._pool_profile = distributed.PoolProfile(self.device)
        self._pool_profile.start()

    def _profile_end(self) -> tuple[int, int, int]:
        """(fragmentation, mapped, retries) of the profile run since _profile_start: the most memory that a rank
        mapped beyond the memory that it allocated at its peak, the most that a rank mapped, and the allocations that
        the allocators of all ranks retried (distributed.PoolProfile.result)."""
        results = [self._pool_profile.result()]
        self._pool_profile = None
        for conn in self._peers:
            conn.send_bytes(pickle.dumps(("profile",)))
        for conn, proc in zip(self._peers, self.workers):
            results.append(tuple(_expect(conn, "profile", proc)))
        return (max(max(0, mapped - allocated) for mapped, allocated, _ in results),
                max(mapped for mapped, _, _ in results), sum(n for _, _, n in results))

    def _peak(self) -> int:
        """The largest rise of allocated memory above the last _peak_reset on any rank."""
        torch.cuda.synchronize(self.device)
        peaks = [torch.cuda.max_memory_allocated(self.device) - self._peak_base]
        for conn, proc in zip(self._peers, self.workers):
            conn.send_bytes(pickle.dumps(("peak",)))
            peaks.append(_expect(conn, "peak", proc))
        return max(peaks)

    def _measure_reserve(self) -> tuple[int, dict]:
        """The memory each GPU keeps free for activations and CUDA graphs, measured as vLLM does with a profile
        run: on a small cache, one prompt step of the whole prefill budget through the real step (prompt_logprobs
        rows with logits for every token, the drafter), twice: once with one token repeated (a mixture of experts
        routes every row to the same experts, so the GPUs that hold them take all of the step's expert work) and once
        with the tokens of profile_tokens (the rows spread over the experts: every expert active, with its padding),
        with LoRA the largest adapter stack (LoraRuntime.profile_stack: the step's LoRA workspaces), the larger peak
        counts, plus the block tables of a step at the longest context (memory.table_bytes: the
        profile's prompts are short); and the vision tower on the largest image the server takes (_vision_peak). The
        CUDA graphs of the configured buckets are captured once to measure them, less the memory that the profile made
        and keeps after it (kept: buffers that the model makes once and keeps, such as Mistral 5 Nano's
        sparse-attention selection workspace of the graphs' longest block table, 304 MiB at a context of 1,048,576
        tokens, which the graphs' warm-up makes; the KV budget already leaves it out). Reserve = the larger of the
        vision peak with the image embeddings that can wait meanwhile and the prompt step with the image embeddings
        that it can hold (memory.pending_image_bytes), plus the graphs, plus the fragmentation of the profile run:
        the most memory that the allocator of a rank mapped beyond the memory that it allocated at its peak, over the
        whole run (the vision tower, both prompt steps and their decode steps, after the allocator gave its cached
        blocks back: distributed.PoolProfile), plus the memory that the pool keeps free for the allocations outside it
        while the engine serves (memory.SERVE_KEEP, distributed.hold_cap). The steps then find the memory that they
        map, not only the memory that they allocate, and the allocator does not retry allocations
        (seventy:gpu_alloc_retries_total, memory["alloc_retries"])."""
        from .sampling import SamplingParams
        from .scheduler import PROMPT_LOGPROBS_CHUNK

        config = self.config
        _stage("memory", "measuring the activation memory")
        sizes = profile_prompts(config.prefill_budget, config.max_model_len, start_streams(config.max_num_seqs),
                                PROMPT_LOGPROBS_CHUNK, single=kernels.ROW_INVARIANT)
        blocks = sum(-(-(n + 64) // config.block_size) for n in sizes) + 8
        free, total = torch.cuda.mem_get_info(self.device)
        cap = min(total, getattr(self, "_cap", total))
        before = torch.cuda.memory_allocated(self.device)
        try:
            graphs = self._build(blocks, max(2, len(sizes)), 0, config.cuda_graphs)
            self._profile_start()
            vision, embeddings, rows = self._vision_peak() if self.vision else (0, 0, 1)
            peaks = []
            stack = self.lora.profile_stack() if getattr(self, "lora", None) is not None else ()
            for spread in (False, True):
                self._peak_reset()
                for i, n in enumerate(sizes):
                    self.add_request(profile_tokens(n, i, self.model_config.text.vocab_size, spread),
                                     SamplingParams(max_tokens=2, temperature=0.0, ignore_eos=True,
                                                    prompt_logprobs=None if i else 1, lora=stack))
                while self.has_work():
                    self.step()
                peaks.append(self._peak())
            fragmentation, mapped, retries = self._profile_end()
        except torch.OutOfMemoryError:
            offload = getattr(config, "expert_offload", 0.0) < 1.0 and memory.can_offload(self.model_config,
                                                                                         config.model)
            raise RuntimeError(memory.activation_shortage(total - free, cap, config.prefill_budget,
                                                          self.drafter is not None, offload, self.vision,
                                                          cap < total)) from None
        prompt = max(peaks) + memory.table_bytes(start_streams(config.max_num_seqs), config.max_model_len,
                                                 config.block_size)
        later = memory.lora_later_bytes(max(config.prefill_budget, self._graph_rows())) \
            if getattr(self, "lora", None) is not None else 0
        self._teardown()
        torch.cuda.synchronize(self.device)
        kept = max(0, torch.cuda.memory_allocated(self.device) - before)
        graphs = max(0, graphs - kept)
        held, waiting = memory.pending_image_bytes(embeddings // max(1, rows), rows, config.prefill_budget) \
            if self.vision else (0, 0)
        activations = max(vision + waiting, held + prompt)
        keep = memory.SERVE_KEEP
        reserve = activations + graphs + fragmentation + later + keep
        gib = lambda b: f"{b / 2**30:.2f}"
        adapters = f", LoRA adapters loaded later {gib(later)} GiB" if later else ""
        _stage("memory", f"keeping {gib(reserve)} GiB free on each GPU: prompt step {gib(prompt)} GiB (one token "
                         f"repeated {gib(peaks[0])}, spread tokens {gib(peaks[1])}), largest image {gib(vision)} GiB, "
                         f"CUDA graphs {gib(graphs)} GiB, mapped beyond the allocations {gib(fragmentation)} GiB"
                         f"{adapters}, outside PyTorch's pool {gib(keep)} GiB")
        if retries:
            print(f"seventy: GPU memory: the allocator retried {retries} allocation(s) in the profile run (the GPU had "
                  "no free memory to map): the activation reserve counts less than the steps map", flush=True)
        return reserve, {"activations_prompt": prompt, "activations_vision": vision, "graphs_measured": graphs,
                         "profile_kept": kept, "fragmentation": fragmentation, "profile_mapped": mapped,
                         "profile_alloc_retries": retries, "lora_later": later, "outside_keep": keep}

    def _vision_peak(self) -> tuple[int, int, int]:
        """(peak bytes of the vision tower for the largest image the server takes, bytes of its embeddings, its
        embedding rows), measured on the family's probe image (Family.vision_probes: the largest image, or one with
        a few pixels less, whose figures scale to the largest image's pixels)."""
        images, largest = families.of(self.model_config).vision_probes(self.model_config, self.config.model,
                                                                         self.config.max_image_pixels)
        peak = kept = rows = 0
        for pixels in images:
            self._peak_reset()
            self.runner.encode("profile", pixels)
            area = pixels.shape[-3] * pixels.shape[-2]
            scale = max(1.0, largest / area)
            size = self.runner.images["profile"].numel() * self.runner.images["profile"].element_size()
            peak, kept = max(peak, int(self._peak() * scale)), max(kept, int(size * scale))
            rows = max(rows, int(self.runner.images["profile"].shape[0] * scale))
            self.runner.release(["profile"])
        return peak, kept, rows

    def _watch_start(self) -> None:
        """Start the worker watch (_watch_workers) in a daemon thread."""
        import threading

        threading.Thread(target=self._watch_workers, daemon=True, name="worker-watch").start()

    def _watch_workers(self) -> None:
        """A dead tensor-parallel worker leaves rank 0 waiting in a collective forever, also during the start (the
        weight loading ends with NCCL collectives that wait for every rank): end the process instead, with the reason,
        so whoever runs it (the API process, the panel, a script) sees the failure. During the start, rank 0 first
        gets START_GRACE seconds to raise the error itself (__init__ then stops the watch). After a recorded failure
        (distributed.FailureWord), the collectives of rank 0 are aborted and its step stops with the reason; the
        process ends only if it has not started to close after FAILED_CLOSE_S seconds."""
        while not self._closing:
            dead = next((p for p in self.workers if not p.is_alive()), None)
            if dead is None:
                time.sleep(1.0)
                continue
            starting = self._starting
            why = distributed.failure_reason()
            grace = max(self.START_GRACE if starting else 0.0, FAILED_CLOSE_S if why is not None else 0.0)
            end = time.monotonic() + grace
            while not self._closing and time.monotonic() < end:
                time.sleep(0.2)
            if self._closing:
                return
            code = dead.exitcode
            how = f"was killed by signal {-code}" if code is not None and code < 0 else f"exited with code {code}"
            print(f"seventy: tensor-parallel worker {dead.name} {how}{' while the engine started' if starting else ''}"
                  f"{f' ({why})' if why else ''}; stopping (the worker's own error, if it printed one, is above)",
                  flush=True)
            os._exit(70)

    @property
    def kv_capacity_tokens(self) -> int:
        return self.cache.num_blocks * self.cache.block_size

    @property
    def vision(self) -> bool:
        return getattr(self.model, "vision", None) is not None

    def add_request(self, prompt: list[int], params: SamplingParams, request_id: str | None = None,
                    images=None) -> str:
        """images: seventy.multimodal.PromptImages of an expanded prompt, or None."""
        params.check()
        rid = request_id or f"req-{next(self._ids)}"
        if rid in self.requests:
            raise ValueError(f"request id {rid!r} is in use")
        prompt = list(prompt)
        if images is not None and images.images:
            if not self.vision:
                raise ValueError("this model has no vision tower; images are not supported")
            pads = {self.model_config.image_token_id, self.model_config.video_token_id}
            fill = pads | {getattr(self.model_config.vision, "break_token_id", None)}
            for off, n in images.spans:
                if off < 0 or off + n > len(prompt) or prompt[off] not in pads or prompt[off + n - 1] not in pads \
                        or not set(prompt[off : off + n]) <= fill:
                    raise ValueError("image spans do not match the prompt's image and video tokens")
            if images.positions.shape != (3, len(prompt)):
                raise ValueError("image positions do not match the prompt")
        else:
            images = None
        if params.lora:
            params.lora = self._lora_mix(params.lora)
            params.lora_key = self.lora.key(params.lora) if params.lora else ""
            params.lora_starts = tuple(self.lora.start_of(n, prompt) for n, _ in params.lora)
            if params.lora and not self.lora.fits([params.lora]):
                raise ValueError("the adapters of this request do not fit the LoRA GPU memory together")
        grammar = self._grammar(params.constraint) if params.constraint is not None else None
        gen = torch.Generator()
        gen.manual_seed(params.seed if params.seed is not None else torch.randint(0, 2**62, ()).item())
        r = Request(rid, prompt, params, generator=gen, images=images,
                    cache_key=images.cache_key(prompt) if images is not None else None, grammar=grammar)
        self.scheduler.add(r)
        self.requests[rid] = r
        return rid

    def load_lora(self, name: str, path: str) -> None:
        """Load the LoRA adapter at path (a PEFT folder or a GGUF LoRA file on this host) as name while the engine
        runs (POST /v1/load_lora_adapter): every rank reads and places it (lora_runtime.load) and takes the work
        rooms of the adapters loaded while the engine runs (_lora_room), then the adapter graphs are captured again
        on every rank when the ones of the start do not cover it (LoraRuntime.graphs_cover). ValueError with the
        reason when it does not load; the engine is then as it was."""
        from .. import lora as lora_io

        if getattr(self, "lora", None) is None:
            raise ValueError("this engine runs without LoRA adapters; start it with --lora-memory GIB (GPU memory for "
                             "adapters that load while it runs) or with --lora-modules")
        if name in self.lora.adapters or name in self._leaving:
            raise ValueError(f"The lora adapter '{name}' has already been loaded.")
        problem = families.of(self.model_config).start_kv_problem(self.model_config, self.config.kv_dtype, True)
        if problem:
            raise ValueError(problem)
        try:
            self.runner.lora_load(name, path, str(self.config.model))
        except lora_io.AdapterRefused as e:
            raise ValueError(f"adapter {name}: {e}") from e
        self._loaded_later.add(name)
        self._lora_room()
        self._lora_graphs()

    def unload_lora(self, name: str) -> None:
        """Unload the LoRA adapter name (POST /v1/unload_lora_adapter): new requests that name it are refused, and
        lora_unloads unloads it once no request uses it. ValueError when no such adapter is loaded."""
        if getattr(self, "lora", None) is None or name not in self.lora.adapters or name in self._leaving:
            raise ValueError(f"The lora adapter '{name}' cannot be found.")
        self._leaving.add(name)

    def lora_unloads(self) -> list[str]:
        """The adapters of unload_lora that no request uses any more: unloaded now on every rank (then the adapter
        graphs are captured again when they read the adapter's copies)."""
        done = []
        for name in sorted(self._leaving):
            if any(n == name for r in self.requests.values() for n, _ in r.params.lora or ()):
                continue
            self.runner.lora_unload(name)
            self._leaving.discard(name)
            self._loaded_later.discard(name)
            done.append(name)
        if done:
            self._lora_room()
            self._lora_graphs()
        return done

    def _lora_room(self) -> None:
        """Give every rank the work rooms of the adapters loaded while the engine runs (LoraRuntime.plan_room): the
        start's profile run measured the steps without them, so their LoRA work runs in row ranges that fit the room
        that the activation reserve keeps for it (memory["lora_later"], memory.lora_later_bytes of the most rows of
        a step: the prefill budget or the largest graph step)."""
        graph = self._graph_rows()
        rows = max(self.config.prefill_budget, graph)
        room = self.memory.get("lora_later", memory.lora_later_bytes(rows)) if isinstance(self.memory, dict) else \
            memory.lora_later_bytes(rows)
        self.runner.lora_room(tuple(sorted(self._loaded_later)), room, rows, graph)

    def _graph_rows(self) -> int:
        """The most rows of a step of the CUDA graphs (decode buckets; speculative buckets times their verify rows),
        0 without graphs."""
        from .spec_graphs import step_rows

        runner = self.runner
        decode = max(runner.graphs.buckets, default=0) if runner.graphs is not None else 0
        spec = max((b * step_rows(o) for b, o in runner.spec_graphs.keys()), default=0) \
            if runner.spec_graphs is not None else 0
        return max(decode, spec)

    def _lora_graphs(self) -> None:
        """Capture the adapter graphs again on every rank when the loaded adapters need launches that they lack
        (LoraRuntime.graph_key, graphs_cover)."""
        key = self.lora.graph_key()
        if self.runner.graphs is None and self.runner.spec_graphs is None:
            self._lora_key = key
            return
        if self.lora.graphs_cover(self._lora_key, key):
            return
        _stage("adapters", "capturing the adapter graphs again")
        self.runner.capture_lora()
        self._lora_key = self.lora.graph_key()

    @staticmethod
    def _lora_budget(config: EngineConfig) -> int | None:
        """GPU bytes for LoRA adapters per rank (None: the start adapters' size)."""
        return None if config.lora_memory_gib is None else int(config.lora_memory_gib * 2**30)

    def _lora_admit(self, running: list, request) -> bool:
        """Scheduler.admit: the request's adapters fit beside those of the running requests."""
        if not request.params.lora:
            return True
        return self.lora.fits([r.params.lora for r in running] + [request.params.lora])

    def _lora_mix(self, stack) -> tuple:
        """A request's adapter stack as a mix: ((name, weight), ...) in stack order without the zero weights.
        ValueError for adapters that are not loaded, a name given twice, or more than lora_mix.LORA_STACK."""
        from ..lora_mix import LORA_STACK

        names = [n for n, _ in stack]
        loaded = sorted(set(self.lora.adapters) - self._leaving) if self.lora is not None else []
        unknown = [n for n in names if n not in loaded]
        if unknown:
            raise ValueError(f"LoRA adapter {unknown[0]!r} is not loaded; loaded: {', '.join(loaded) or 'none'}")
        if len(set(names)) < len(names):
            raise ValueError("a LoRA stack names an adapter twice")
        if len(names) > LORA_STACK:
            raise ValueError(f"a LoRA stack holds at most {LORA_STACK} adapters")
        return tuple((n, float(w)) for n, w in stack if float(w) != 0.0)

    def _grammar(self, constraint: constrain.Constraint) -> constrain.Constrained:
        """The matcher of a request's grammar, compiled on a worker thread (seventy.engine.constrain.Grammars; the
        tokenizer of the matchers is built when the first constrained request comes, in about a second)."""
        grammars = getattr(self, "_grammars", None)
        if grammars is None:
            path = Path(self.config.model)
            tokenizer = families.of(self.model_config).tokenizer_file(path)
            grammars = self._grammars = constrain.Grammars(path, tokenizer, self.model_config.text.vocab_size,
                                                           self.eos)
        return constrain.Constrained(constraint, grammars.compile(constraint.grammar), grammars.eos,
                                     grammars.token_bytes, grammars.token_text, grammars.tokenize)

    def _masks(self, logits: torch.Tensor, rows: list[int], requests: list[Request],
               drafts: list[list[int]] | None = None) -> None:
        """Apply the grammars of requests to their logits rows in place (seventy.engine.constrain): requests[i] owns
        the rows from rows[i]; with drafts, row rows[i] + j predicts the token after drafts[i][:j]. The matchers of
        all requests compute at the same time into the host rows of the stage; one copy and one kernel apply them."""
        jobs, at = [], 0
        for i, r in enumerate(requests):
            d = drafts[i] if drafts is not None else []
            if r.grammar.needs(d):
                jobs.append((r.grammar, d, at, rows[i]))
                at += len(d) + 1
        if not jobs:
            return
        stage = self._grammars.stage
        out = stage.take(at, logits.shape[0])
        index = np.full(logits.shape[0], -1, dtype=np.int32)
        for (_, _, first, row), has in zip(jobs, self._grammars.fill([j[:3] for j in jobs], out)):
            for j, on in enumerate(has):
                if on:
                    index[row + j] = first + j
        if (index >= 0).any():
            stage.apply(logits, at, index)

    def abort(self, request_id: str) -> None:
        r = self.requests.get(request_id)
        self.scheduler.abort(request_id)
        if r is not None:
            self._release_images(r, everything=True)
        self.requests.pop(request_id, None)

    def _encode_images(self, work: list[Work]) -> None:
        for w in work:
            r = w.request
            for _, i, _, _ in r.image_rows(w.start, w.count):
                key = f"{r.id}/{i}"
                if key not in self.runner.images:
                    self.runner.encode(key, r.images.images[i].pixels, r.params.lora)
                    self.stats["images"] += 1

    def _release_images(self, r: Request, everything: bool = False) -> None:
        if r.images is None:
            return
        keys = [f"{r.id}/{i}" for i, (off, n) in enumerate(r.images.spans)
                if (everything or r.status is Status.FINISHED or r.computed >= off + n)
                and f"{r.id}/{i}" in self.runner.images]
        self.runner.release(keys)

    def has_work(self) -> bool:
        return self.scheduler.has_work()

    @property
    def vocab_parts(self) -> list[tuple[int, int]] | None:
        """The vocabulary parts of the LM head on the tensor parallel ranks in rank order (Qwen35TextModel.
        vocab_parts), for the log probabilities of the gathered logits (sampling.exp_sums: the bits of the
        speculative graph steps), or None on one GPU."""
        parts = getattr(getattr(self, "model", None), "vocab_parts", None)
        return parts if parts is not None and len(parts) > 1 else None

    def _stop_reason(self, r: Request, token: int) -> str | None:
        p = r.params
        if len(r.output) >= p.min_tokens:
            if not p.ignore_eos and token in self.eos:
                return "stop"
            if token in p.stop_token_ids:
                return "stop"
        if len(r.output) >= p.max_tokens:
            return "length"
        if r.length >= self.config.max_model_len or r.length > self.scheduler.capacity:
            return "length"
        if p.repetition_detection and len(r.output) >= p.min_tokens and repeats(r.output, *p.repetition_detection):
            return "repetition"
        return None

    def _sample(self, work: list[Work], logits: torch.Tensor, outputs: dict[str, RequestOutput],
                penalized: list[bool] | None = None) -> None:
        """Sample the next token of each work item that asked for logits. penalized[i]: work item i's logits
        already have its sampling penalties (a decode graph applied them)."""
        self._sample_finish(self._sample_start(work, logits, penalized), outputs)

    def _sample_start(self, work: list[Work], logits: torch.Tensor, penalized: list[bool] | None = None,
                      keep: bool = False) -> tuple | None:
        """The first part of _sample: the grammar masks and the device work of the sampler (sampling.sample_start;
        keep: work queued after this call can write logits). Returns what _sample_finish takes (None: no work item
        asked for logits)."""
        rows, owners, done, bound, row = [], [], [], [], 0
        for i, w in enumerate(work):
            r = w.request
            n = w.count if w.logits == "all" else (1 if w.logits == "last" else 0)
            if w.logits == "all" and r.params.prompt_logprobs is not None:
                targets = r.token_range(w.start + 1, w.start + w.count + 1)
                k = len(targets)
                if k:
                    lps = logprobs_of(logits[row : row + k], torch.tensor(targets, device=self.device),
                                      r.params.prompt_logprobs, parts=self.vocab_parts)
                    if not r.prompt_logprobs:
                        r.prompt_logprobs = [None]
                    r.prompt_logprobs += lps[: max(0, len(r.prompt) - len(r.prompt_logprobs))]
            r.computed = w.start + w.count
            if r.computed == r.length and n:
                if r.grammar is not None:
                    bound.append(len(owners))
                rows.append(row + n - 1)
                owners.append(r)
                done.append(bool(penalized and penalized[i]))
            row += n
        if not owners:
            return None
        states = [RowState(r.params, r.prompt, r.output, r.generator, pen, r.sampler_state)
                  for r, pen in zip(owners, done)]
        picked = logits if rows == list(range(logits.shape[0])) else logits[rows]
        picked = picked.to(self.device)
        raw = None
        if bound:
            if any(owners[i].params.logprobs is not None for i in bound):
                raw = picked.clone()
            self._masks(picked, bound, [owners[i] for i in bound])
        return owners, sample_start(picked, states, self.eos, raw=raw, keep=keep, parts=self.vocab_parts)

    def _sample_finish(self, started: tuple | None, outputs: dict[str, RequestOutput]) -> None:
        """The second part of _sample: the tokens of _sample_start into their requests and outputs."""
        if started is None:
            return
        owners, sampled = started
        tokens, lps = sampled.finish()
        for r, t, lp in zip(owners, tokens, lps):
            r.output.append(t)
            if r.grammar is not None:
                r.grammar.advance([t])
            if lp is not None:
                r.logprobs.append(lp)
            out = outputs.setdefault(r.id, RequestOutput(r.id, [], False, None))
            out.new_tokens.append(t)
            if lp is not None:
                out.new_logprobs.append(lp)
            reason = self._stop_reason(r, t)
            if reason:
                self.scheduler.finish(r, reason)

    def step(self) -> list[RequestOutput]:
        """One engine step. When it fails, the other ranks stop too (distributed.fail): a rank that waits in a
        collective for this one gets an error at once. When another rank failed first, the error names it."""
        try:
            return self._step()
        except BaseException as e:
            first = distributed.failure_reason()
            distributed.fail(f"{type(e).__name__}: {e}")
            if first is not None and not isinstance(e, CollectiveFailure):
                raise CollectiveFailure(f"tensor parallel stopped: {first}") from e
            raise

    def _step(self) -> list[RequestOutput]:
        plan: Plan = self.scheduler.schedule()
        outputs: dict[str, RequestOutput] = {}
        for r in plan.preempted:
            self._release_images(r, everything=True)
        if plan.copies:
            self.runner.copy(plan.copies)
        on_graphs = self.runner.graphs is not None or self.runner.spec_graphs is not None
        for part in step_parts(plan.replay, on_graphs):
            self.runner.run_decode(part)
            for w in part:
                w.request.computed = w.start + w.count
        self.stats["prompt_tokens"] += plan.prompt_tokens()
        self._decode_parts(step_parts(plan.decode, on_graphs), outputs)
        if plan.prefill:
            self._encode_images(plan.prefill)
            kernels.defer_host_work(plan.host_work)
            logits = self.runner.run(plan.prefill, capture=self.drafter is not None, prompt=True)
            if self.drafter is not None:
                self._prefill_context(plan.prefill)
            kernels.run_host_work()
            self._sample(plan.prefill, logits, outputs)
            for w in plan.prefill:
                self._release_images(w.request)
            if self.drafter is not None:
                self._draft_after_prefill(plan.prefill)
        self._check_collectives()
        self._check_reads()
        if self.config.expert_disk:
            from ..model.moe import DISK_TIERS, check_disk_tiers

            check_disk_tiers()
            for tier in DISK_TIERS.values():
                d = tier.stats()
                self.stats.update(expert_disk_hits=d["hits"], expert_disk_reads=d["misses"],
                                  expert_disk_read_bytes=d["bytes"], expert_disk_read_s=round(d["read_s"], 3))
        if self._keep and time.monotonic() - self._cap_checked >= CAP_CHECK_SECONDS and hasattr(self, "memory"):
            self._recheck_cap()
        self.stats["steps"] += 1
        self._after_prefill = bool(plan.prefill)
        self.stats["cache_hits"] = self.scheduler.cache.hits
        self.stats["cache_hit_tokens"] = self.scheduler.cache.hit_tokens
        host = self.scheduler.cache.host
        if host is not None:
            self.stats["host_stored"], self.stats["host_hits"] = host.stored, host.hits
            self.stats["host_hit_tokens"] = host.hit_tokens
        self.stats["preemptions"] = self.scheduler.preempted
        result = []
        for rid, out in outputs.items():
            r = self.requests[rid]
            self.stats["generated_tokens"] += len(out.new_tokens)
            out.finished = r.status is Status.FINISHED
            out.finish_reason = r.finish_reason
            out.prompt_tokens, out.output_tokens = len(r.prompt), len(r.output)
            if r.prompt_logprobs and not r.prompt_logprobs_sent and (out.finished
                                                                      or len(r.prompt_logprobs) >= len(r.prompt)):
                out.prompt_logprobs, r.prompt_logprobs_sent = r.prompt_logprobs, True
            if out.finished:
                self.requests.pop(rid, None)
            result.append(out)
        return result

    def _check_collectives(self) -> None:
        """Stop when a wait of the peer-to-peer all-reduce gave up on any rank (seventy.engine.allreduce): its sums
        are wrong from then on. Also stop when another rank failed (distributed.FailureWord)."""
        problem = distributed.failure_reason()
        if problem is None:
            return
        word = distributed.failure().word()
        if word >> 8 == distributed.FAILED:
            raise CollectiveFailure(f"tensor parallel stopped: {problem}")
        raise CollectiveFailure(f"the peer-to-peer all-reduce stopped: {problem}. Peer writes between these GPUs do "
                                "not arrive reliably. Start seventy again with SEVENTY_CUSTOM_ALLREDUCE=0 and "
                                "NCCL_P2P_DISABLE=1 to use NCCL without peer-to-peer transfers")

    def _check_reads(self) -> None:
        """Stop when the step read weight rows from their files and a read failed (the n-gram table with
        --ngram-table mapped or stream): the step computed with zeros in their place, so its tokens are not
        returned. The sampled tokens synchronized the step, so the reads of this step are done."""
        check = getattr(self.model, "read_error", None)
        problem = check() if check is not None else None
        if problem:
            raise RuntimeError(f"the n-gram table could not be read: {problem}. The step that read it computed with "
                               "zeros; its tokens are not returned. Check the checkpoint files and the disk")

    def _draft_after_prefill(self, work: list[Work]) -> None:
        """First drafts of the sequences whose prompt this prefill step finished."""
        done = lambda w: w.request.status is Status.RUNNING and w.request.computed == w.request.length - 1
        if not self.runner.mtp:
            self._draft([w.request for w in work if done(w)])
            return
        rows, picked, row = [], [], 0
        for w in work:
            if done(w):
                rows.append(row + w.count - 1)
                picked.append(w)
            row += w.count
        if not picked:
            return
        rs = [w.request for w in picked]
        ready = [self._mtp_ready.get(id(w), False) for w in picked]
        d = self.runner.mtp_first(rows, [r.last_token for r in rs], [w.start + w.count - 1 for w in picked],
                                  [r.blocks for r in rs], [r.rope_delta for r in rs], [r.slot for r in rs], ready)
        self._keep_drafts(rs, d)

    def _keep_drafts(self, requests: list[Request], d) -> None:
        tokens = d.tokens.tolist()
        probs, cands = d.probs.cpu(), d.candidates.cpu()
        conf = _confidences(d, len(requests))
        for i, r in enumerate(requests):
            r.draft, r.draft_q, r.draft_cand, r.draft_conf = tokens[i], probs[i], cands[i], conf[i]
        self.stats["drafted_tokens"] += sum(len(t) for t in tokens)

    def _prefill_context(self, work: list[Work]) -> None:
        """Drafter context for the prefill rows within the drafter's window of the sequence end, of the request's branch
        point (scheduler.Request.branch), of its grid point (Request.grid_point) and of its next checkpoint
        (Request.checkpoint), whose snapshots keep the drafter's ring; a step takes its last window rows for a point at
        or past its end (context_positions). With the MTP drafter: its keys and values of every prefill row (the token
        after each row; the last prompt row waits for the first draft, unless the prefill stops before the prompt's last
        token: then this pass takes it)."""
        if self.runner.mtp:
            tokens, self._mtp_ready = [], {}
            for w in work:
                r = w.request
                stop = min(w.start + w.count + 1, r.length)
                nxt = r.token_range(w.start + 1, stop) if stop > w.start + 1 else []
                tokens += list(nxt) + [0] * (w.count - len(nxt))
                self._mtp_ready[id(w)] = len(nxt) == w.count
            self.runner.mtp_prefill(tokens)
            return
        window = self.drafter.cfg.window
        rows, positions, slots, row = [], [], [], 0
        for w in work:
            r = w.request
            marks = [m for m in (r.length, r.branch, r.grid_point, r.checkpoint) if m is not None]
            mine = context_positions(w.start, w.count, marks, window)
            rows += [row + p - w.start for p in mine]
            positions += mine
            slots += [r.slot] * len(mine)
            row += w.count
        self.runner.context(rows, positions, slots)

    def _draft(self, requests: list[Request]) -> None:
        if not requests:
            return
        d = self.runner.draft([r.last_token for r in requests], [r.computed for r in requests],
                              [r.slot for r in requests], [r.params.temperature for r in requests],
                              [r.generator for r in requests])
        tokens = d.tokens.tolist()
        probs, cands = d.probs.cpu(), d.candidates.cpu()
        conf = _confidences(d, len(requests))
        for i, r in enumerate(requests):
            r.draft, r.draft_q, r.draft_cand, r.draft_conf = tokens[i], probs[i], cands[i], conf[i]
        self.stats["drafted_tokens"] += sum(len(t) for t in tokens)

    def _count_accepted(self, n: int) -> None:
        """Count n accepted drafts of one verify row, in total and at each draft position (0 .. n - 1)."""
        self.stats["accepted_tokens"] += n
        at = self.stats["accepted_at"]
        for j in range(min(n, len(at))):
            at[j] += 1

    def _stops(self, r: Request) -> tuple[list[int], int]:
        """A request's stop tokens and the most tokens it may still emit."""
        p = r.params
        stop = ([] if p.ignore_eos else list(self.eos)) + [t for t in p.stop_token_ids if t not in self.eos]
        limit = min(p.max_tokens - len(r.output), self.config.max_model_len - r.length)
        return stop, max(1, limit)

    def _spec_rows(self, work: list[Work]) -> tuple[list[dict], int, list] | None:
        """The packed rows of a speculative graph step, its option (SpecGraphs.choose: the verify rows per sequence,
        or PLAIN for a step without drafts) and the grammar jobs of the step (Grammars.fill: (matcher, drafts, first
        board row) of each constrained sequence, whose row j takes board row first + j: mask_base), or None when the
        work needs the step outside the graphs. The masks themselves come later (_post_masks)."""
        from .penalties import BAN_SLOTS
        from .spec import STOP_SLOTS
        from .spec_graphs import PLAIN, not_eligible, step_rows

        g = self.runner.spec_graphs
        if g is None or g.bucket(len(work)) is None:
            self._host_step("no_graph")
            return None
        verify = g.choose(len(work), [w.request.draft_conf for w in work], min(len(w.request.draft) for w in work))
        k = step_rows(verify) - 1
        rows, masked = [], []
        for w in work:
            r = w.request
            p = r.params
            stop, limit = self._stops(r)
            early = max(0, p.min_tokens - len(r.output))
            ban = [*self.eos, *p.stop_token_ids] if early else []
            reason = ("drafts" if len(r.draft) < k else not_eligible(p)
                      or ("min_tokens" if len(ban) > BAN_SLOTS else None)
                      or ("stop_tokens" if len(stop) > STOP_SLOTS else None)
                      or ("lora_copies" if p.lora and getattr(self, "lora", None) is not None
                          and self.lora.copies_in([p.lora], "spec") else None))
            if reason is not None:
                self._host_step(reason)
                return None
            row = {"tokens": [r.last_token] + r.draft, "start": w.start, "delta": r.rope_delta, "slot": r.slot,
                   "table": r.blocks, "table_key": (r.id, r.blocks_epoch),
                   "temp": p.temperature, "top_k": p.top_k if p.temperature > 0 else 1, "top_p": p.top_p,
                   "min_p": p.min_p, "q": r.draft_q, "cand": r.draft_cand, "stop": stop, "limit": limit,
                   "logprobs": p.logprobs is not None, "bias": p.logit_bias, "ban": ban, "ban_rows": early,
                   "lora": lora_mix_at(p, w.start)}
            if penalties.has_penalty(p):
                row.update(zip(penalties.PEN_FIELDS, penalties.values(p)))
                if r.pen_slot != r.slot or r.pen_len != len(r.output):
                    row["rebuild"] = (penalties.prompt_ids(r),
                                      np.asarray(penalties.windowed(p, r.output), dtype=np.int32))
                if p.penalty_window:
                    row["leaving"] = penalties.leaving_tokens(p, r.output + r.draft[:k], len(r.output), k + 1)
            off, close, end = penalties.force_inputs(r)
            if close:
                row.update(force_off=off, close=close, think_end=end)
            if r.grammar is not None and r.grammar.needs(r.draft[:k]):
                masked.append((r.grammar, r.draft[:k], row))
            if p.temperature > 0 and p.seed is not None:
                row["keys"] = (1, key_of(p.seed), len(r.prompt) + len(r.output))
            elif p.temperature > 0 and verify == PLAIN:
                row["u_residual"] = torch.rand(1, generator=r.generator)
            elif p.temperature > 0:
                gen = r.generator
                row["u_accept"] = torch.rand(k, generator=gen)
                row["u_residual"] = torch.rand(k + 1, generator=gen)
                row["u_gumbel"] = torch.rand(g.block - 1, g.top, generator=gen)
            rows.append(row)
        jobs = []
        for i, (c, d, row) in enumerate(masked):
            row["mask_base"] = i * (k + 1)
            jobs.append((c, d, i * (k + 1)))
        return rows, verify, jobs

    def _post_masks(self, board, jobs: list, step: int) -> None:
        """The grammar masks of a speculative graph step into the mask board (constrain.MaskBoard), then the step's
        number, which lets the graphs of every rank go on. Rows that take no mask (after a refused draft, before a
        trigger) allow every token. The number is written also when the masks fail (rows allow every token, the
        error goes on), so that no GPU waits for it."""
        out = board.rows[: sum(len(d) + 1 for _, d, _ in jobs)]
        try:
            for (_, d, first), has in zip(jobs, self._grammars.fill(jobs, out)):
                for j, taken in enumerate(has):
                    if not taken:
                        out[first + j] = -1
        except BaseException:
            out[:] = -1
            raise
        finally:
            board.post(step)

    def _host_step(self, reason: str) -> None:
        """Count a speculative decode step that runs outside the CUDA graphs (the whole batch takes the host verify
        path), by the reason of the first sequence that needs it: "no_graph" (no graphs, or more sequences than the
        largest bucket), "drafts" (too few drafts), "logprobs", "logit_bias", "host_only" (sampling.host_only),
        "sampling", "min_tokens", "stop_tokens" or "lora_copies" (an adapter with whole module copies that the copy
        graphs do not take, LoraRuntime.copies_in) (/metrics: spec_host_steps_total)."""
        steps = self.stats.setdefault("host_steps", {})
        steps[reason] = steps.get(reason, 0) + 1

    def _decode_parts(self, parts: list[list[Work]], outputs: dict[str, RequestOutput]) -> None:
        """The decode work of a step in its parts (step_parts), pipelined: the step queues the graph of each part
        before it reads the tokens of the parts before it, so the host work of one part (its inputs, then its
        tokens) runs while the GPU computes another. The device work of a part's sampler is queued before the next
        part (sampling.sample_start; the graph path of speculative steps samples in its graph and copies its outputs
        to the part's own host tensors). Before a part that runs outside the graphs (a host verify step), and before
        a speculative part with grammar masks while a part with masks is queued (they share the mask board), the
        queued parts finish. One part: as one step without parts."""
        queued = []
        for k, part in enumerate(parts):
            if self.drafter is None:
                logits = self.runner.run_decode(part)
                queued.append((self._sample_start(part, logits, self.runner.penalized, keep=k + 1 < len(parts)),
                               None))
                continue
            spec = self._spec_rows(part)
            if spec is None or (spec[2] and any(s is not None and s[2] for _, s in queued)):
                self._finish_parts(queued, outputs)
            if spec is None:
                self._spec_host(part, outputs)
            else:
                queued.append((None, self._spec_start(part, spec, k)))
        self._finish_parts(queued, outputs)

    def _finish_parts(self, queued: list[tuple], outputs: dict[str, RequestOutput]) -> None:
        """The tokens of the queued parts of _decode_parts, in their order; empties queued. A part's step time for
        SpecGraphs.observe starts when the part was queued or when the part before it was done, whichever is
        later."""
        ready = 0.0
        for sampled, spec in queued:
            if spec is None:
                self._sample_finish(sampled, outputs)
            else:
                ready = self._spec_finish(spec, outputs, ready)
        queued.clear()

    def _spec_decode(self, work: list[Work], outputs: dict[str, RequestOutput]) -> None:
        spec = self._spec_rows(work)
        if spec is not None:
            self._spec_finish(self._spec_start(work, spec), outputs)
            return
        self._spec_host(work, outputs)

    def _spec_start(self, work: list[Work], spec: tuple, part: int = 0) -> tuple:
        """Queue the speculative graph step of work (spec: what _spec_rows gave) and the copy of its outputs to the
        host tensors of part (SpecGraphs.to_host_start). Returns what _spec_finish takes."""
        rows, verify, jobs = spec
        g = self.runner.spec_graphs
        step = g.board.next() if jobs else 0
        overlap = bool(jobs) and all(c.compiled for c, _, _ in jobs)
        if jobs and not overlap:
            self._post_masks(g.board, jobs, step)
        started = time.perf_counter()
        try:
            launched = self.runner.spec_step(rows, verify, step)
        except BaseException:
            if overlap:
                g.board.rows[: sum(len(d) + 1 for _, d, _ in jobs)] = -1
                g.board.post(step)
            raise
        if overlap:
            self._post_masks(g.board, jobs, step)
        out, copied = g.to_host_start(launched, part)
        return work, verify, jobs, out, copied, started

    def _spec_finish(self, launched: tuple, outputs: dict[str, RequestOutput], ready: float = 0.0) -> float:
        """The tokens and drafts of a speculative graph step of _spec_start into their requests and outputs. ready:
        when the part before it was done (0: none). Returns when this step was done. SpecGraphs.observe gets the
        step's time (none for the first decode step after a prefill step) and the tokens of the sequences whose new
        tokens no token limit (the most tokens a request may still emit, below the step's rows) and no stop token
        cut in the step."""
        from .spec_graphs import PLAIN, step_rows

        work, verify, jobs, out, copied, started = launched
        g = self.runner.spec_graphs
        if copied is not None:
            copied.synchronize()
        done = time.perf_counter()
        problem = g.board.failure() if jobs else None
        if problem:
            raise RuntimeError(f"constrained decoding: {problem}; the step's tokens are not returned")
        ns, news = out["n"].tolist(), out["new"].tolist()
        seconds = None if getattr(self, "_after_prefill", False) else done - max(started, ready)
        plain = verify == PLAIN
        if plain:
            drafts, probs, cands, conf = [[]] * len(work), [None] * len(work), [None] * len(work), \
                [None] * len(work)
            self.stats["plain_steps"] = self.stats.get("plain_steps", 0) + len(work)
        else:
            drafts, probs, cands = out["drafts"].tolist(), out["probs"].clone(), out["cand"].clone()
            conf = out["conf"].numpy().copy() if "conf" in out else [None] * len(work)
        if verify > 1:
            self.stats["verify_steps"] += len(work)
        lps = _graph_logprobs(out, news, [w.request.params.logprobs for w in work])
        rows, max_len = step_rows(verify), self.config.max_model_len
        counted = counted_tokens = 0
        for i, w in enumerate(work):
            r, n = w.request, ns[i]
            if verify > 1:
                self._count_accepted(n)
            r.computed = w.start + n + 1
            r.draft, r.draft_q, r.draft_cand, r.draft_conf = drafts[i], probs[i], cands[i], conf[i]
            o = outputs.setdefault(r.id, RequestOutput(r.id, [], False, None))
            reason, before = None, len(r.output)
            room = min(r.params.max_tokens - before, max_len - r.length)
            for j, t in enumerate(news[i][: n + 1]):
                r.output.append(t)
                o.new_tokens.append(t)
                if lps[i] is not None:
                    r.logprobs.append(lps[i][j])
                    o.new_logprobs.append(lps[i][j])
                reason = self._stop_reason(r, t)
                if reason:
                    if j < n:
                        r.cacheable = False
                    break
            if r.grammar is not None:
                r.grammar.advance(r.output[before:])
            if reason:
                self.scheduler.finish(r, reason)
            if room >= rows and reason != "stop":
                counted, counted_tokens = counted + 1, counted_tokens + n + 1
            r.pen_slot, r.pen_len = (r.slot, len(r.output)) if penalties.has_penalty(r.params) else (None, -1)
        g.observe(len(work), verify, seconds, counted_tokens, counted)
        if verify > 1:
            self.stats["drafted_tokens"] += sum(min(len(d), verify - 1) for d in drafts)
            self.stats["verify_rows"] = self.stats.get("verify_rows", 0) + verify * len(work)
        return done

    def _spec_host(self, work: list[Work], outputs: dict[str, RequestOutput]) -> None:
        """A speculative decode step outside the graphs: the host verify path."""
        from .spec import accept, cut_host

        logits = self.runner.verify(work)
        spans, raws, bound, row = [], {}, ([], [], []), 0
        for i, w in enumerate(work):
            r = w.request
            n_rows = w.count if w.logits == "all" else 1
            spans.append((row, n_rows))
            if r.grammar is not None:
                if r.params.logprobs is not None:
                    raws[i] = logits[row : row + n_rows].clone()
                drafted = bool(r.draft) and n_rows == 1 + len(r.draft)
                bound[0].append(row if drafted else row + n_rows - 1)
                bound[1].append(r)
                bound[2].append(r.draft if drafted else [])
            row += n_rows
        if bound[1]:
            self._masks(logits, *bound)
        lens, rows, positions, slots, results = [], [], [], [], []
        for i, w in enumerate(work):
            r = w.request
            row, n_rows = spans[i]
            L = logits[row : row + n_rows]
            raw = raws.get(i, L)
            state = RowState(r.params, r.prompt, r.output, r.generator, state=r.sampler_state)
            if r.draft and n_rows == 1 + len(r.draft):
                n, new = accept(L, r.draft, r.draft_q.to(L.device), r.draft_cand.to(L.device), state, self.eos)
            else:
                n, new = 0, sample(L[-1:], [state], self.eos)[0]
            stop, limit = self._stops(r)
            n = cut_host(n, new, set(stop), limit)
            new = new[: n + 1]
            results.append((w, n, new, raw))
            lens.append(n + 1)
            rows += list(range(row, row + n + 1))
            positions += list(range(w.start, w.start + n + 1))
            slots += [r.slot] * (n + 1)
        self.runner.accept(lens, rows, positions, slots)
        self.stats["verify_steps"] += len(work)
        mtp_drafts = self._mtp_after_verify(results) if self.runner.mtp else None
        survivors = []
        for w, n, new, L in results:
            r = w.request
            self._count_accepted(n)
            r.computed = w.start + n + 1
            r.draft, r.draft_q, r.draft_cand = [], None, None
            out = outputs.setdefault(r.id, RequestOutput(r.id, [], False, None))
            lp_rows = logprobs_of(L[: len(new)], torch.tensor(new, device=L.device), r.params.logprobs or 0,
                                  parts=self.vocab_parts) if r.params.logprobs is not None else [None] * len(new)
            reason, before = None, len(r.output)
            for i, (t, lp) in enumerate(zip(new, lp_rows)):
                r.output.append(t)
                out.new_tokens.append(t)
                if lp is not None:
                    lp = chosen_top(lp, L[i], r.params, self.vocab_parts)
                    r.logprobs.append(lp)
                    out.new_logprobs.append(lp)
                reason = self._stop_reason(r, t)
                if reason:
                    if i < n:
                        r.cacheable = False
                    break
            if r.grammar is not None:
                r.grammar.advance(r.output[before:])
            if reason:
                self.scheduler.finish(r, reason)
            else:
                survivors.append(r)
        if mtp_drafts is None:
            self._draft(survivors)
            return
        keep = {r.id for r in survivors}
        tokens = mtp_drafts.tokens.tolist()
        probs, cands = mtp_drafts.probs.cpu(), mtp_drafts.candidates.cpu()
        for i, (w, _, _, _) in enumerate(results):
            r = w.request
            if r.id in keep:
                r.draft, r.draft_q, r.draft_cand = tokens[i], probs[i], cands[i]
                self.stats["drafted_tokens"] += len(tokens[i])

    def _mtp_after_verify(self, results):
        """MTP drafts after a verify step outside the CUDA graphs, for every sequence of the step (results: work,
        accepted drafts, new tokens, logits)."""
        row_tokens, last_rows, positions, row = [], [], [], 0
        for w, n, new, L in results:
            rows = L.shape[0]
            row_tokens += [new[i] if i < len(new) else 0 for i in range(rows)]
            last_rows.append(row + n)
            positions.append(w.start + n + 1)
            row += rows
        rs = [w.request for w, _, _, _ in results]
        return self.runner.mtp_verify(row_tokens, last_rows, positions, [r.blocks for r in rs],
                                      [r.rope_delta for r in rs], [r.slot for r in rs])

    def close(self) -> None:
        """Stop the workers. Every rank tears its process group down at the same time (NCCL needs that). With
        --expert-profile, every rank first adds its expert counts to the profile file. Last, the PLE stagers close
        their files and the CPU expert workers stop and free their layers, so that a new engine in this process
        starts clean."""
        self._closing = True
        grammars = getattr(self, "_grammars", None)
        if grammars is not None:
            grammars.pool.shutdown(wait=False, cancel_futures=True)
        if self.config.expert_profile:
            from ..model import moe

            torch.cuda.synchronize(self.device)
            moe.save_profile(self.config.expert_profile, self.model_config.text,
                             [layer.mlp for layer in self.model.layers])
        self.runner.close()
        self.runner.graphs = None
        self.runner.spec_graphs = None
        distributed.shutdown()
        for p in self.workers:
            p.join(timeout=60)
            if p.is_alive():
                p.terminate()
                p.join(timeout=10)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        kernels.close_ple_stagers()
        cpu_experts.shutdown()

    def generate(self, prompts: list[list[int]], params: SamplingParams) -> list[list[int]]:
        """Run prompts to completion (offline use and tests). Returns the generated tokens of each prompt."""
        ids = [self.add_request(p, SamplingParams(**vars(params))) for p in prompts]
        done: dict[str, list[int]] = {i: [] for i in ids}
        while self.has_work():
            for out in self.step():
                done[out.id] += out.new_tokens
        return [done[i] for i in ids]


def _graph_logprobs(out: dict, news: list[list[int]], wanted: list[int | None]) -> list[list[TokenLogprobs] | None]:
    """Each sequence's TokenLogprobs of the new token news[i][j] of every row j of a speculative graph step
    (spec.graph_logprobs outputs in out, host tensors [sequences, rows, ...]), with the top wanted[i] alternatives;
    None for the sequences that did not ask for logprobs (wanted None)."""
    if all(n is None for n in wanted):
        return [None] * len(wanted)
    if "lp" not in out:
        raise RuntimeError("a speculative graph step of a request with logprobs gave no logprobs")
    lp, rank = out["lp"].tolist(), out["lp_rank"].tolist()
    top, ids = out["lp_top"], out["lp_ids"]
    result = []
    for i, n in enumerate(wanted):
        if n is None:
            result.append(None)
            continue
        vals, toks = top[i, :, :n].tolist(), ids[i, :, :n].tolist()
        result.append([TokenLogprobs(news[i][j], lp[i][j], rank[i][j], list(zip(toks[j], vals[j])))
                       for j in range(len(lp[i]))])
    return result


def _confidences(d, n: int) -> list:
    """Each sequence's draft confidences (host numpy [drafts]) from a Draft, or None for each without them."""
    conf = getattr(d, "confidence", None)
    return list(conf.float().cpu().numpy()) if conf is not None else [None] * n


def _worker_entry(*args, **kwargs):
    from .worker import worker_main

    worker_main(*args, **kwargs)


def _expect(conn, kind: str, proc=None, timeout: float = 900.0):
    waited = 0.0
    while not conn.poll(5.0):
        waited += 5.0
        if proc is not None and not proc.is_alive():
            raise RuntimeError(f"tensor-parallel worker {proc.name} exited with code {proc.exitcode}")
        if waited >= timeout:
            raise RuntimeError(f"no {kind!r} message from a tensor-parallel worker after {timeout:.0f} s")
    try:
        msg = conn.recv()
    except EOFError:
        raise RuntimeError("a tensor-parallel worker closed its pipe") from None
    if msg[0] == "error":
        raise RuntimeError(f"a tensor-parallel worker failed:\n{msg[1]}")
    if msg[0] != kind:
        raise RuntimeError(f"unexpected worker message {msg[0]!r}, wanted {kind!r}")
    return msg[1]
