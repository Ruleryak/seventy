"""Checkpoints on this machine and downloads from the Hugging Face Hub. No PyTorch.

A folder is a target model when seventy.config accepts its configuration (config.json, or the raw configuration that
a model family reads from a folder without one, as Mistral's params.json), and a drafter when its architecture is a
drafter's (memory.DRAFTERS: DFlash2, DSpark). A target's details tell whether it holds an MTP layer or an MTP drafter
in a file of its own (the drafter option "mtp"); a drafter's details list the targets of the scan that it fits.
Folders come from the Hugging Face cache (one snapshot of each repository: cache_snapshot) and from folders that
the user adds.
Downloads use huggingface_hub with the endpoint from the panel settings or HF_ENDPOINT (default: the public Hub).
check_remote applies the same checks to a Hub repository before its download, from config.json and the file list.
"""

from __future__ import annotations

import functools
import json
import os
import re
import struct
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .. import families
from ..api.qwen4_chat import tokenizer_path
from ..config import (UnsupportedModel, generation_sampling, has_mtp, is_gguf_folder, kernel_problems, load_config,
                      mtp_tokens_default, names_have_mtp, packed_integer_reason, parse_config)
from ..expert_profiles import has_builtin_profile
from ..hub import hub_cache
from ..memory import (HOST_TABLE, INDEX_FILES, DrafterShape, UnreadableFile, _drafter_block, can_cpu_experts,
                      can_offload, can_prefetch, catalog_bank_bytes, checkpoint_bytes, disk_problem,
                      disk_refused_types,
                      drafter_base, drafter_for_exp, drafter_gpu_bytes, drafter_method, drafter_problems,
                      drafter_quant_problem, expert_host_share, has_fp8_masters, has_mxfp8_values, index_files,
                      kv_bytes_per_block, kv_split,
                      loop_pool_share, nvfp4_csf_scales, split_problems, state_bytes_per_slot, unloaded_bytes,
                      vision_bytes, weights_per_gpu)


@dataclass
class ModelInfo:
    path: str
    name: str
    kind: str
    ok: bool
    size: int
    reasons: list[str] = field(default_factory=list)
    details: dict = field(default_factory=dict)
    parts: list[dict] = field(default_factory=list)
    """The repositories of the Hugging Face cache other than its own GGUF repository that the folder links to (scan):
    {"repo", "files": the folder's links into it, "bytes": the size of their files, "own": the repository holds a
    model of its own (own_weights), "shared": the number of other model folders that link into it}."""


GPU_COUNTS = (1, 2, 3, 4, 8)


def fit_tokens(cfg, size: int, gpu_bytes: int, gpu_count: int, routed: int = 0, offload: float = 0.0,
               gguf: bool = False, mtp: int = 0, drafter: tuple[DrafterShape, dict[int, int]] | None = None,
               mtp_layer: bool = False, bank_arrays: dict[str, int] | None = None, whole: int = 0,
               split: dict[str, int] | None = None, padding: int = 0, rings: int = 0,
               mtp_whole: bool = False, growth: dict[str, int] | None = None, mtp_all: int = 0,
               mtp_experts: int = 0) -> dict[int, int]:
    """The KV cache tokens of each GPU count of this machine (up to gpu_count GPUs of gpu_bytes, as CUDA reports:
    hardware.usable_memory) that the code splits over, with the default settings (supervisor.Settings) and the
    planner's rules for a model whose files are not on this machine: its facts instead of its files. size: the bytes
    of the weights on all GPUs together (as checkpoint_bytes counts them, without an MTP drafter in a file of its
    own), per GPU as the plan counts them (memory.weights_per_gpu, with the head copy of tied embeddings and the parts
    that every GPU holds; routed: the bytes of the routed experts of size, for the family's terms that depend on
    their format). With offload, that share of the routed experts (padding: the bytes
    that the GPU layout adds to their GGUF blocks) stays in host memory as memory.offload_terms moves them
    (round(experts per GPU x share)), with the two prefill banks of the largest layer's host experts
    (memory.catalog_bank_bytes of bank_arrays, the catalog fact, which a family with prefill banks needs) and the
    extra slots of layers that run more than once per token (memory.loop_pool_share). gguf: a GGUF build. The default
    drafter counts as the plan counts it: mtp, the GPU bytes of the model's MTP drafter on one GPU (a file of its
    own, or the catalog fact mtp_size: measured on one GPU), which split over the GPUs except the parts that every
    GPU keeps (Family.weight_growth with mtp: on n GPUs (mtp - growth on one) / n + growth on n; mtp_whole: every GPU
    holds all of it), its attention layer in the KV cache and
    its context per state slot (rings: families.Family.mtp_ring_bytes, which also makes the prompt steps capture
    features); mtp_layer, an MTP layer whose bytes size already holds; drafter, (shape, GPU bytes on one GPU for each
    GPU count: memory.drafter_gpu_bytes) of a DFlash2 or DSpark drafter. whole: bytes of size that every GPU keeps
    whole and that the family counts from the files (the catalog fact whole_size:
    families.nemochonk.NemoChonkFamily.whole_bytes). split: bytes that the first GPU keeps beyond its share for each
    GPU count (the catalog fact split_bytes: NemoChonkFamily.gguf_split_bytes, GGUF weights whose column split loads
    in FP16). growth: what each GPU keeps beyond an equal share, from the build's files for each GPU count (the catalog
    fact growth_bytes: Family.weight_growth with the folder), in place of the count from the shapes, which takes every
    split part at 2 bytes a value (Qwen3.8 27B QUASAR NVFP4 on 3 GPUs: 554 MB more than its NVFP4 files). mtp_all and
    mtp_experts: the MTP drafter on one GPU and the experts of its router when the MTP layer loads its own count of
    experts, with all of the model's experts on the GPUs (offload 0: families.qwen.mtp_layer_experts; the catalog
    facts mtp_size_all, mtp_experts), in place of mtp there. The memory outside the weights is the most of the
    measured starts (planner.overhead_guess), the reserve memory.activation_estimate and the KV cache planner.kv_plan,
    as the plan's first estimate. 0: the weights leave no room for a KV cache."""
    from ..memory import activation_estimate, offload_terms
    from .planner import kv_plan, overhead_guess
    from .supervisor import Settings

    family = families.of(cfg)
    s = Settings(model="", gpus=[], kv_cache_dtype=family.kv_dtype_default(cfg))
    shape, drafter_bytes = drafter if drafter is not None else (None, {})
    if offload > 0 and routed and family.prefill_banks and not bank_arrays:
        raise ValueError("an estimate with experts in host memory needs the bank_arrays fact of the build")
    mtp_cfg = cfg
    if mtp and mtp_all and offload <= 0:
        import dataclasses

        mtp = mtp_all
        if mtp_experts and mtp_experts != cfg.text.num_experts:
            mtp_cfg = dataclasses.replace(cfg, text=dataclasses.replace(cfg.text, num_experts=mtp_experts))
    on_mtp = bool(mtp or mtp_layer)
    max_len = s.max_model_len or cfg.text.max_context

    def mtp_growth(n: int) -> int:
        return (family.weight_growth(mtp_cfg, None, n, True, routed or None)
                - family.weight_growth(mtp_cfg, None, n, False, routed or None))

    def mtp_share(n: int) -> int:
        if not mtp or mtp_whole:
            return mtp
        return (mtp - mtp_growth(1)) // n + mtp_growth(n)

    out = {}
    for n in GPU_COUNTS:
        if n > gpu_count or split_problems(cfg, n, shape):
            continue
        on_gpus = size
        if offload > 0 and routed:
            banks = catalog_bank_bytes(bank_arrays, cfg, n, offload) if family.prefill_banks else 0
            on_gpus = offload_terms(cfg, n, offload, size, routed, padding, banks,
                                    int(routed * loop_pool_share(cfg, n, offload)))[0]
        draft = "mtp" if on_mtp else ("drafter" if shape is not None else None)
        grow = 0
        if growth and str(n) in growth:
            grow = int(growth[str(n)]) - family.weight_growth(cfg, None, n, mtp_layer, routed or None)
        weights = (weights_per_gpu(cfg, on_gpus, n, mtp=mtp_layer, routed=routed or None) + grow + whole - whole // n
                   + int((split or {}).get(str(n), 0)) + mtp_share(n) + drafter_bytes.get(n, 0))
        ring = rings if on_mtp else 0
        reserve = activation_estimate(cfg, n, s.prefill_budget, s.max_image_pixels, s.vision,
                                      dflash2=shape is not None or ring > 0, graphs=s.cuda_graphs, gguf=gguf,
                                      drafter=shape.method if shape is not None else "DSpark" if ring > 0
                                      else "MTP" if on_mtp else None, repeatable=s.repeatable)
        p = kv_plan(s, cfg, n, gpu_bytes, weights + overhead_guess(cfg, n, draft, max_len).most, reserve, shape,
                    ring, on_mtp)[0]
        out[n] = max(0, p.blocks * 16)
    return out


def host_tier_floor(cfg, n: int, mtp: bool = False) -> int:
    """The smallest prefix cache in host memory (memory.host_tier_minimum) of a model on n GPUs with the default
    settings (the model's KV cache format); mtp: with the MTP drafter's attention layer in the KV cache."""
    from ..memory import host_tier_minimum

    kv = families.of(cfg).kv_dtype_default(cfg)
    return host_tier_minimum(state_bytes_per_slot(cfg, n, int(mtp), kv_dtype=kv),
                             kv_bytes_per_block(cfg, 16, kv, n, int(mtp), kv_split(cfg, n, 16)), n)


def fits(cfg, size: int, gpu_bytes: int, gpu_count: int, gguf: bool = False) -> list[int]:
    """The GPU counts of this machine whose memory holds the weights and a KV cache of at least 1024 tokens with the
    default settings (fit_tokens)."""
    return [n for n, tokens in fit_tokens(cfg, size, gpu_bytes, gpu_count, gguf=gguf).items() if tokens >= 1024]


DRAFTER_ORDER = {"nemochonk": ("MTP", "DFlash2", "DSpark"), "inkling2": ("DFlash2", "MTP", "DSpark"),
                 "minicpm5": ("DSpark", "DFlash2", "MTP")}
"""The drafter that the Start page picks by default for a model of each family: the first of these methods that the
model has (MTP: its own MTP layer or MTP drafter file) or that a drafter on this machine fits. Other families:
DEFAULT_DRAFTER_ORDER. A drafter whose RECOMMENDED_DRAFTERS entry has default_with is the default only for the models
it names."""
DEFAULT_DRAFTER_ORDER = ("DFlash2", "DSpark", "MTP")


def is_lora_folder(p: Path) -> bool:
    """Whether p is a PEFT LoRA adapter folder (adapter_config.json and adapter_model.safetensors) without a model."""
    from ..hub import LORA_FILES

    return all((p / f).is_file() for f in LORA_FILES) and not (p / "config.json").is_file()


def lora_info(p: Path, name: str) -> ModelInfo:
    """The check of a PEFT LoRA adapter folder (kind "lora"), from its configuration and tensor header: details name
    (the name that requests use: hub.adapter_name), base (the model of its card), rank and targets (the models that it
    fits: scan); ok when its configuration and header can be read."""
    from ..hub import LORA_FILES, adapter_name

    size = sum((p / f).stat().st_size for f in LORA_FILES)
    try:
        conf = json.loads((p / LORA_FILES[0]).read_text())
        with open(p / LORA_FILES[1], "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            if n > 1 << 27:
                raise ValueError("the safetensors header is too large")
            json.loads(f.read(n))
    except (OSError, ValueError, struct.error) as e:
        return ModelInfo(str(p), name, "lora", False, size, [f"the adapter cannot be read: {e}"])
    return ModelInfo(str(p), name, "lora", True, size, details={
        "name": adapter_name(str(p), str(p)), "base": conf.get("base_model_name_or_path"), "rank": conf.get("r"),
        "targets": None})


def lora_ggufs(p: Path) -> list[Path]:
    """The GGUF LoRA adapter files in folder p (general.type "adapter" in the header; gguf.header reads each file's
    header once per version), in name order. Files of a split model (NAME-00001-of-00003.gguf) are no adapters."""
    from .. import gguf

    out = []
    for f in sorted(p.glob("*.gguf")) if p.is_dir() else ():
        if re.search(r"-\d{5}-of-\d{5}\.gguf$", f.name) or gguf.is_projector_name(f):
            continue
        try:
            if gguf.header(f).metadata.get("general.type") == "adapter":
                out.append(f)
        except FILE_ERRORS:
            continue
    return out


def lora_gguf_info(f: Path) -> ModelInfo:
    """The check of a GGUF LoRA adapter file (kind "lora", path: the file), as lora_info: details name (the name that
    requests use: hub.adapter_name, the file's stem), base (the base model of its header), rank (None: the file has no
    such key) and targets (scan)."""
    from .. import gguf
    from ..hub import adapter_name

    size = f.stat().st_size
    try:
        meta = gguf.header(f).metadata
    except FILE_ERRORS as e:
        return ModelInfo(str(f), _name(f.parent), "lora", False, size, [f"the adapter cannot be read: {e}"])
    return ModelInfo(str(f), _name(f.parent), "lora", True, size, details={
        "name": adapter_name(str(f), str(f)), "file": f.name, "rank": None, "targets": None,
        "base": meta.get("general.base_model.0.repo_url") or meta.get("general.base_model.0.name")})


def entry_folder(path: str | Path) -> Path:
    """The folder of a Models page entry: the entry itself, or for a GGUF LoRA file (lora_gguf_info) the folder that
    holds it (removal and updates work on folders)."""
    p = Path(path)
    return p.parent if p.suffix == ".gguf" and p.is_file() else p


def lora_misfit(cfg, model: str, adapter: str) -> str | None:
    """Why the LoRA adapter folder adapter does not fit the model folder model (cfg: its ModelConfig), else None: the
    start's header check (seventy.lora.plan), every pair outside the vision tower has the model's hidden size on one
    side, and its layers are layers of the model. The start checks the shapes of every projection too."""
    from .. import lora

    if lora.runtime_problem(families.of(cfg)):
        return lora.runtime_problem(families.of(cfg))
    try:
        plan = lora.plan(adapter, families.of(cfg), families.folder_config(Path(model)) or {})
    except (lora.AdapterRefused, OSError, ValueError, KeyError) as e:
        return str(e)
    hidden, layers = cfg.text.hidden_size, cfg.text.num_layers
    for item in plan.items:
        if all(p.kind == "vision" for p in item.places):
            continue
        if hidden not in (*item.pair.a_shape, *item.pair.b_shape):
            return f"the adapter is for a model of another size ({item.pair.a}: {list(item.pair.a_shape)})"
        for place in item.places:
            found = re.search(r"(?:^|\.)layers\.(\d+)\.", place.module)
            if found and not place.module.startswith("mtp.") and int(found.group(1)) >= layers:
                return f"the adapter changes layer {found.group(1)}, and the model has {layers} layers"
    return None


def drafter_details(raw: dict, method: str, name: str, base: str | None) -> dict:
    """The details of a drafter checkpoint (DFlash2 or DSpark) from its config.json: the method, its block (the
    drafts of a step: block_size - 1 for DFlash2, whose block starts with the last accepted token; block_size for
    DSpark), the target layers that it reads and the target layer count that it names (DSpark), its own layers and
    hidden size, the base model of its card, and the default_with and note of its RECOMMENDED_DRAFTERS entry."""
    _, block, layers = _drafter_block(raw)
    rec = next((r for r in RECOMMENDED_DRAFTERS if r["repo"].split("/")[-1] == name.split("/")[-1]), {})
    count = raw.get("num_target_layers") if raw.get("dflash_config") is None else None
    return {"method": method, "block_size": block, "drafts": block - 1 if method == "DFlash2" else block,
            "target_layers": layers or None, "target_count": count, "layers": raw.get("num_hidden_layers"),
            "hidden": raw.get("hidden_size"), "base": base, "exp": drafter_for_exp(base),
            "default_with": rec.get("default_with"), "note": rec.get("note"), "targets": None}


def reads_video(cfg) -> bool:
    """Whether a model with its vision tower also reads videos: it has a video token (Qwen models). Mistral 5 Nano
    and Inkling 2 Mini read images only."""
    return cfg.vision is not None and cfg.video_token_id is not None


def exact_drafts_offered(family, cfg) -> bool:
    """Whether --exact-drafts changes a step of the model: the attention of one stream (Family.exact_drafts_changes)
    or the steps of several streams (a KV format that the row-invariant mode covers, Family.row_invariant_gap)."""
    return bool(family.exact_drafts_changes(cfg)) or any(family.row_invariant_gap(cfg, kv) is None
                                                         for kv in family.kv_formats(cfg))


def classify(raw: dict, where: str, name: str, size: int, tokenizer: bool, mtp: bool | None = None,
             generation: dict | None = None, gpu_bytes: int = 0, gpu_count: int = 0,
             base: str | None = None, gpu_size: int | None = None, path: Path | None = None,
             drafter: dict | None = None) -> ModelInfo:
    """Whether seventy can serve a checkpoint, from its configuration and facts about its files: the size of its
    safetensors files, whether it has its tokenizer file, and whether it holds an MTP layer (None: not known). The
    same rules for a folder on this machine and for a repository on the Hub before its download. With gpu_bytes and
    gpu_count (the smallest GPU and the number of GPUs of this machine), details["fits"] lists the GPU counts whose
    memory holds the weights (gpu_size bytes, default size: the weights that the engine loads). base: the base model
    of a drafter's model card (memory.drafter_base); details["exp"] tells whether the drafter is for a Qwen4-Exp model
    (None: not known). path: the checkpoint folder on this machine, for the details that a family reads from its
    files (Family.panel_details). drafter: the drafter that the estimate counts (remote_drafter; None or {}: none);
    details["rows"] are the GPU columns of the estimate (count_rows) and details["drafter"] the drafter's name."""
    method = drafter_method(raw)
    if method is not None:
        try:
            details = drafter_details(raw, method, name, base)
        except (KeyError, TypeError, ValueError):
            return ModelInfo(where, name, "drafter", False, size, [f"the {method} drafter's config.json has no "
                                                                   f"block size"], {"method": method})
        reasons = [r for r in (drafter_quant_problem(raw), None if size else "no safetensors files") if r]
        return ModelInfo(where, name, "drafter", not reasons, size, reasons, details)
    try:
        cfg = parse_config(raw, path=path, generation=generation)
    except UnsupportedModel as e:
        return ModelInfo(where, name, "target", False, size, list(e.reasons))
    family = families.of(cfg)
    reasons = kernel_problems(cfg)
    if not size:
        reasons.append("no safetensors files")
    if not tokenizer:
        reasons.append(f"no {family.tokenizer_file(Path('.')).name}")
    t = cfg.text
    on_gpus = size if gpu_size is None else gpu_size
    gguf = path is not None and is_gguf_folder(path)
    tokens = (fit_tokens(cfg, on_gpus, gpu_bytes, gpu_count, gguf=gguf, **drafter_terms(drafter or {}))
              if gpu_bytes and on_gpus else None)
    rows = None
    if tokens is not None:
        rows = count_rows({str(n): k for n, k in tokens.items()}, [n for n in GPU_COUNTS if not split_problems(cfg, n)],
                          t.max_context, reasons, gpu_count)
        hint = ("; with a share of the experts in host memory it may fit: after Download the Installed tab plans it"
                if t.is_moe and family.expert_offload else "")
        for row in rows:
            row["drafter"] = (drafter or {}).get("name")
            if row["state"] == "no" and not reasons:
                row["note"] += hint
    sampling = generation_sampling(generation) if generation is not None else dict(family.sampling_defaults)
    source = "generation_config.json" if generation is not None else "model card" if family.sampling_defaults else None
    return ModelInfo(where, name, "target", not reasons, size, reasons, {
        "architecture": cfg.architecture, "layers": t.num_layers, "hidden": t.hidden_size,
        "weights": cfg.quant.method, "vision": cfg.vision is not None, "video": reads_video(cfg),
        "max_context": t.max_context, "max_context_yarn": t.rope_type == "yarn",
        "yarn_original": t.rope_original_max if t.rope_type == "yarn" else None,
        "max_positions": t.max_position_embeddings, "kv_heads": t.num_kv_heads, "mtp": mtp,
        "moe": t.is_moe,
        "experts": t.num_experts if t.is_moe else 0, "experts_per_token": t.experts_per_token if t.is_moe else 0,
        "mtp_tokens": mtp_tokens_default(cfg.architecture),
        "family": t.family, "family_name": family.display_name, "streams": 1, "thinking": "switch",
        "preserve": True, "efforts": None, "mtp_name": "MTP layer", "mtp_tokens_fixed": False,
        **family.panel_details(cfg),
        "repeatable": {kv: family.row_invariant_gap(cfg, kv) for kv in family.kv_formats(cfg)},
        "repeatable_tokens": family.row_invariant_tokens(cfg),
        "exact_drafts": exact_drafts_offered(family, cfg),
        "drafter_order": list(DRAFTER_ORDER.get(t.family, DEFAULT_DRAFTER_ORDER)),
        "kv_dtypes": list(family.kv_formats(cfg)), "kv_default": family.kv_dtype_default(cfg),
        "lora_kv": family.lora_kv,
        "vision_precisions": list(family.vision_precisions),
        "gpu_counts": [n for n in GPU_COUNTS if not split_problems(cfg, n)],
        "fits": [n for n, t in tokens.items() if t >= 1024] if tokens is not None else None,
        "fit_tokens": {str(n): t for n, t in tokens.items()} if tokens is not None else None,
        "rows": rows, "drafter": (drafter or {}).get("name"),
        "sampling": sampling, "sampling_source": source,
        "builtin_profile": bool(t.is_moe) and has_builtin_profile(t),
    })


def check(path: str | Path, gpu_bytes: int = 0, gpu_count: int = 0) -> ModelInfo:
    """What a folder holds and whether seventy can serve it (kind: target, drafter or unknown). gpu_bytes and
    gpu_count: the smallest GPU and the GPU count of this machine, for details["fits"] (classify)."""
    return _check(Path(path), gpu_bytes, gpu_count)[0]


FILE_ERRORS = (OSError, ValueError, KeyError, EOFError, struct.error)
"""The errors of reading a damaged or missing model file (headers, JSON, GGUF metadata); other errors of a folder
check are defects of seventy."""


def _check(p: Path, gpu_bytes: int = 0, gpu_count: int = 0):
    """(check of folder p, its ModelConfig or None). A folder whose files cannot be read (a damaged weight file,
    FILE_ERRORS) is a model that seventy cannot serve, with the reason. Another error is a defect of seventy: the
    folder says so (not "cannot be read") and the panel log gets the traceback. The other folders of a scan stay
    unaffected."""
    try:
        return _check_folder(p, gpu_bytes, gpu_count)
    except FILE_ERRORS as e:
        return ModelInfo(str(p), _name(p), "unknown", False, 0,
                         [f"the folder cannot be read ({type(e).__name__}: {str(e)[:200] or 'damaged file'})"]), None
    except Exception as e:
        import traceback

        print(f"seventy panel: the check of {p} failed:\n{traceback.format_exc()}", file=sys.stderr, flush=True)
        return ModelInfo(str(p), _name(p), "unknown", False, 0,
                         [f"seventy failed to check this folder ({type(e).__name__}: {str(e)[:200]}); this is a "
                          f"defect of seventy (the panel log has the details), not of the files"]), None


def _check_folder(p: Path, gpu_bytes: int = 0, gpu_count: int = 0):
    """_check without the guard."""
    name = _name(p)
    try:
        raw = families.folder_config(p)
        gen_file = p / "generation_config.json"
        generation = json.loads(gen_file.read_text()) if gen_file.is_file() else None
    except (OSError, ValueError) as e:
        return ModelInfo(str(p), name, "unknown", False, 0, [f"config.json cannot be read: {e}"]), None
    if raw is None:
        if is_lora_folder(p):
            return lora_info(p, name), None
        return ModelInfo(str(p), name, "unknown", False, 0, ["the folder has no config.json"]), None
    family = families.for_raw(raw)
    tokenizer = (family.tokenizer_file(p) if family is not None else tokenizer_path(p)).is_file()
    gguf = is_gguf_folder(p)
    if gguf:
        raw = {k: v for k, v in raw.items() if k != "quantization_config"}
    cfg = None
    load_reasons: list[str] = []
    if family is not None and drafter_method(raw) is None:
        try:
            cfg = load_config(p)
        except UnsupportedModel as e:
            load_reasons = list(e.reasons)
        except (OSError, ValueError, KeyError) as e:
            load_reasons = [f"the configuration cannot be read ({type(e).__name__}: {e})"]
    size = checkpoint_bytes(p)
    base = drafter_base(p) if drafter_method(raw) is not None else None
    info = classify(raw, str(p), name, size, tokenizer, has_mtp(p), generation, gpu_bytes, gpu_count,
                    base=base, gpu_size=size - unloaded_bytes(cfg, p) if cfg is not None else None,
                    path=p)
    if gguf and info.details:
        from ..gguf import vision_file

        info.details.update(weights="gguf", vision=bool(info.details.get("vision")) and vision_file(p) is not None)
    if info.details and info.details.get("vision"):
        info.details["vision_bytes"] = vision_bytes(p, family.vision_prefixes if family else ("model.visual.",))
    if info.kind == "target" and info.details and cfg is not None:
        info.details["moe"] = cfg.text.is_moe
        info.details["experts"] = cfg.text.num_experts if cfg.text.is_moe else 0
        info.details["offload"] = can_offload(cfg, p)
        info.details["prefetch"] = can_prefetch(cfg, p)
        info.details["cpu_experts"] = can_cpu_experts(cfg, p)
        info.details["cpu_experts_family"] = family.cpu_experts_model(cfg)
        disk = disk_problem(cfg, p, 0.5, 0.5) if info.details["offload"] else None
        info.details["expert_disk"] = bool(info.details["offload"]) and disk is None
        info.details["expert_disk_csf"] = bool(disk) and not gguf and family.disk_nvfp4 and nvfp4_csf_scales(p)
        info.details["expert_disk_types"] = disk_refused_types(cfg, p) if gguf and family.expert_disk else []
        info.details["expert_disk_family"] = family.expert_disk and cfg.text.is_moe
        info.details["expert_disk_nvfp4"] = ("NVFP4" if family.disk_nvfp4 else "MXFP4" if family.disk_mxfp4
                                             else None)
        info.details["cpu_expert_layers"] = cpu_layers(p, cfg) if info.details["cpu_experts"] else None
        info.details["mtp_file"] = bool(info.details.get("mtp")) and family.folder_has_mtp(p) is True
        info.details["mtp_experts_q2"] = gguf and cfg.text.is_moe and family.name in MTP_Q2_FAMILIES
        info.details["yarn_problem"] = yarn_problem(raw, p, generation)
        info.details["fp8_masters"] = not gguf and has_fp8_masters(p)
        info.details["mxfp8_values"] = not gguf and has_mxfp8_values(p)
    extra = [r for r in load_reasons if r not in info.reasons]
    if extra:
        info.ok = False
        info.reasons = list(info.reasons) + extra
    missing = missing_files(p)
    if missing:
        info.ok = False
        info.reasons = list(info.reasons) + [f"{len(missing)} weight files of the index are missing (an unfinished "
                                             f"download?), for example {missing[0]}"]
    return info, cfg if info.kind == "target" else None


MTP_Q2_FAMILIES = ("qwen",)
"""Families whose GGUF MTP layer takes --mtp-experts q2_0 (the Start page's "Experts of the MTP layer: 2-bit"):
moe.MoE requantizes the routed experts of a layer under the "mtp." prefix, which only the qwen family's MTP layer
(seventy.model.mtp) has. Mistral 5 Nano's MTP layer is a LatentMoE (mtp_layers.0), and Inkling 2's "MTP" is its
dense DSpark drafter."""


def cpu_layers(p: Path, cfg=None) -> dict:
    """The MoE layers of folder p whose routed experts the CPU computes with --expert-compute cpu (memory.
    cpu_expert_layers, the engine's rule; from the local GGUF or safetensors headers, with the model's config cfg for
    NVFP4 and MXFP4 checkpoints): {"cpu": layers the CPU computes, "moe": MoE layers without the MTP layer,
    "refused": the GGUF types of the other layers, "cache_auto" and "cache_on": the layers with a GPU expert cache
    with --expert-cache auto and on}."""
    from .. import memory

    got = memory.cpu_expert_layers(p, cfg, cache="auto")
    on = memory.cpu_expert_layers(p, cfg, cache="on")
    return {"cpu": len(got.cpu), "moe": len(got.moe), "refused": list(got.refused), "cache_auto": len(got.pool),
            "cache_on": len(on.pool)}


def yarn_problem(raw: dict, p: Path, generation: dict | None) -> str | None:
    """Why the engine refuses --yarn-factor for the checkpoint of folder p (raw configuration raw, which parses
    without YaRN), or None: the family's own reason, from parse_config with a factor of 2; a parse that fails
    otherwise gives its error (the engine would refuse the start with it)."""
    try:
        parse_config(raw, path=p, generation=generation, yarn_factor=2.0)
    except UnsupportedModel as e:
        return e.reasons[0] if e.reasons else "the model does not take YaRN"
    except (OSError, ValueError, KeyError, TypeError) as e:
        return f"the configuration with YaRN cannot be read ({type(e).__name__}: {e})"
    return None


def missing_files(p: Path) -> list[str]:
    """The weight files that the safetensors index of folder p (memory.INDEX_FILES) names and the folder does not
    have. An index that cannot be read raises UnreadableFile (the check then names it)."""
    index = next((p / n for n in INDEX_FILES if (p / n).is_file()), None)
    if index is None:
        return []
    try:
        names = index_files(index)
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise UnreadableFile(f"the index {index.name} cannot be read ({type(e).__name__}: {e})") from e
    return [n for n in names if not (p / n).is_file()]


SHARD_SERIES = re.compile(r"^(?P<stem>.+)-(?P<k>\d+)-of-(?P<n>\d+)(?P<ext>\.[^/]+)$")
"""A file of a shard series: NAME-0000k-of-0000n.EXT (safetensors and GGUF shards)."""


def incomplete_files(p: Path) -> list[str]:
    """The files that folder p names and does not have, without a read of a model file: the weight files of its
    safetensors index (missing_files), the members of each shard series (SHARD_SERIES) of which it has a member, and
    its links that point to no file."""
    out = set(missing_files(p))
    names = set()
    for f in p.rglob("*"):
        if f.is_symlink() or f.is_file():
            rel = str(f.relative_to(p))
            names.add(rel)
            if not f.exists():
                out.add(rel)
    for name in names:
        m = SHARD_SERIES.match(name)
        if m is None or int(m["n"]) > 100000:
            continue
        width = len(m["k"])
        for k in range(1, int(m["n"]) + 1):
            want = f"{m['stem']}-{k:0{width}d}-of-{m['n']}{m['ext']}"
            if want not in names:
                out.add(want)
    return sorted(out)


def cache_snapshot(repo: Path) -> Path | None:
    """The snapshot folder of a cache repository (models--OWNER--NAME) that the Models page lists and that `seventy
    update-model OWNER/NAME` checks: the newest checkpoint folder (is_checkpoint, or a LoRA adapter folder:
    is_lora_folder) that lacks no file (incomplete_files), else the newest checkpoint folder (its check then names the
    missing files); None when no snapshot is a checkpoint. A folder that an interrupted download left does not hide an
    older whole one."""
    snaps = (repo / "snapshots").glob("*")
    found = sorted((s for s in snaps if s.is_dir()), key=lambda s: s.stat().st_mtime, reverse=True)
    checkpoints = [s for s in found if is_checkpoint(s) or is_lora_folder(s)]
    return next((s for s in checkpoints if not incomplete_files(s)), checkpoints[0] if checkpoints else None)


WEIGHT_SUFFIXES = (".safetensors", ".gguf", ".bin", ".pt", ".pth")
"""The endings of the names of weight files (own_weights)."""


def folder_links(dirs) -> dict[Path, list[str]]:
    """{resolved target: [the model folders that link to it]} of the links in the folders that the Models page lists
    from dirs (the panel's own model folder and the added folders): each folder and the folders in it, one level, as
    scan reads them. The links in the subfolders of a model folder count (a GGUF folder's tokenizer-compat); the
    subfolders of an added folder itself are model folders, not its own subfolders. The Hugging Face cache, a folder
    in it and a folder that holds it give no links (the cache's snapshot entries are links to its blobs), and neither
    does a folder that cannot be read."""
    out: dict[Path, list[str]] = {}
    cache = hub_cache().resolve()
    for d in dirs or ():
        base = Path(d).expanduser()
        try:
            folders = [base, *(c for c in sorted(base.iterdir()) if c.is_dir())] if base.is_dir() else []
        except OSError:
            continue
        for folder in folders:
            where = folder.resolve()
            if where == cache or cache in where.parents or where in cache.parents:
                continue
            try:
                found = []
                for f in folder.iterdir():
                    if f.is_symlink():
                        found.append(f)
                    elif f.is_dir() and folder != base:
                        found += [x for x in f.rglob("*") if x.is_symlink()]
            except OSError:
                continue
            for f in found:
                users = out.setdefault(Path(os.path.realpath(f)), [])
                if str(folder) not in users:
                    users.append(str(folder))
    return out


def repo_links(repo_dir: Path, links: dict[Path, list[str]]) -> dict[Path, list[str]]:
    """The part of links (folder_links) whose targets are in the cache repository repo_dir (models--OWNER--NAME)."""
    root = repo_dir.resolve()
    return {t: f for t, f in links.items() if root in t.parents}


def own_weights(repo_dir: Path, links: dict[Path, list[str]]) -> bool:
    """Whether a snapshot of the cache repository repo_dir holds a weight file (WEIGHT_SUFFIXES) that no model folder
    of links (folder_links) links to: the repository holds a model of its own."""
    snaps = repo_dir / "snapshots"
    for f in snaps.rglob("*") if snaps.is_dir() else ():
        if f.name.endswith(WEIGHT_SUFFIXES) and Path(os.path.realpath(f)) not in links:
            return True
    return False


def part_of(repo_dir: Path, links: dict[Path, list[str]]) -> list[str]:
    """The model folders (of links: folder_links) whose part the cache repository repo_dir is: the folders that link
    to its files, when it holds no weights of its own (own_weights); empty when no model folder links into it or it
    holds a model of its own. Examples: the base model's configuration and tokenizer files that a GGUF download puts
    into the cache for its GGUF folder, and an MTP file of another repository. The Models page lists such a
    repository with the folders that use it, never as a model of its own, and a removal of the repository itself is
    refused (panel.removal)."""
    users = sorted({f for fs in repo_links(repo_dir, links).values() for f in fs})
    return [] if not users or own_weights(repo_dir, links) else users


def _folder_parts(cache: Path, links: dict[Path, list[str]]) -> dict[str, list[dict]]:
    """{resolved model folder: its ModelInfo.parts} of the model folders of links (folder_links)."""
    root = cache.resolve()
    uses: dict[str, dict[Path, list[Path]]] = {}
    for target, folders in links.items():
        try:
            top = target.relative_to(root).parts[0]
        except (ValueError, IndexError):
            continue
        if top.startswith("models--"):
            for f in folders:
                uses.setdefault(str(Path(f).resolve()), {}).setdefault(root / top, []).append(target)
    out: dict[str, list[dict]] = {}
    for folder, repos in uses.items():
        source = gguf_source(Path(folder))
        for repo_dir, targets in sorted(repos.items()):
            repo = repo_dir.name[len("models--"):].replace("--", "/")
            if source is not None and source[0] == repo:
                continue
            users = {f for fs in repo_links(repo_dir, links).values() for f in fs}
            out.setdefault(folder, []).append({
                "repo": repo, "files": len(targets), "bytes": sum(t.stat().st_size for t in targets if t.is_file()),
                "own": own_weights(repo_dir, links),
                "shared": len({str(Path(u).resolve()) for u in users} - {folder})})
    return out


def check_expert_profile(path: str, model: str) -> dict:
    """Whether path can be the expert profile of model (--expert-profile): a profile of this model (its counts order
    the experts, and each run adds its counts), or a new file in a folder that can be written (the engine makes it
    with the run's counts when it stops). A file that is not a profile would stop the engine at start, and a profile of
    another model would be replaced. Returns {"ok", "message", "path" (absolute, as the engine takes it)}."""
    from ..expert_profiles import PROFILE_VERSION, profile_key

    if not path.strip():
        return {"ok": False, "message": "enter the path of a profile file", "path": ""}
    p = Path(path.strip()).expanduser().absolute()
    out = lambda ok, message: {"ok": ok, "message": message, "path": str(p)}
    try:
        cfg = load_config(model)
    except (OSError, ValueError) as e:
        return out(False, f"the model cannot be read: {e}")
    if not cfg.text.is_moe:
        return out(False, "this model has no routed experts")
    if p.is_dir():
        return out(False, "this is a folder: give the path of a file")
    if p.exists():
        try:
            data = json.loads(p.read_text())
        except (OSError, ValueError) as e:
            return out(False, f"not an expert profile ({type(e).__name__})")
        if not isinstance(data, dict) or data.get("version") != PROFILE_VERSION:
            return out(False, "not an expert profile of this version of seventy")
        if data.get("key") != profile_key(cfg.text):
            return out(False, "a profile of another model: the engine would replace it with this model's counts")
        rows = data.get("counts", data.get("ranking"))
        width = cfg.text.num_experts
        if not isinstance(rows, dict) or any(not isinstance(v, list) or len(v) != width for v in rows.values()):
            return out(False, "the profile's rows do not have one value for each expert")
        uses = sum(sum(v) for v in data.get("counts", {}).values())
        return out(True, f"a profile of this model, {len(rows)} layers" + (f", {uses:,} expert uses" if uses else ""))
    if not p.parent.is_dir():
        return out(False, f"the folder {p.parent} does not exist")
    if not os.access(p.parent, os.W_OK):
        return out(False, f"the folder {p.parent} cannot be written")
    return out(True, "a new file: the engine makes it with the counts of the run when it stops")


def is_lora_files(files) -> bool:
    """Whether a repository's file list is that of a PEFT LoRA adapter: adapter_config.json and
    adapter_model.safetensors (hub.LORA_FILES) at its top, and no config.json (a model)."""
    from ..hub import LORA_FILES

    return all(f in files for f in LORA_FILES) and "config.json" not in files


def check_lora_remote(repo: str, info, files: dict, revision: str | None, endpoint: str | None, token: str | None,
                      tell) -> ModelInfo:
    """The check of a PEFT LoRA adapter repository (kind "lora"), from its adapter_config.json only: the adapter
    settings that seventy refuses (lora.read_settings), size (the two files that Download fetches), details name (the
    name that requests use), base (base_model_name_or_path), rank and revision. Which installed models it fits shows
    after the download (scan)."""
    from huggingface_hub import HfFileSystem

    from .. import lora
    from ..hub import LORA_FILES

    tell("Reading the adapter configuration", 0, 0)
    base = f"{repo}@{revision}" if revision else repo
    conf = json.loads(HfFileSystem(endpoint=endpoint or None, token=token or None).read_text(
        f"{base}/{LORA_FILES[0]}"))
    size = sum(files[f] for f in LORA_FILES)
    details = {"name": repo.split("/")[-1], "base": conf.get("base_model_name_or_path"), "rank": conf.get("r"),
               "revision": getattr(info, "sha", None)}
    try:
        lora.read_settings(conf)
    except lora.AdapterRefused as e:
        return ModelInfo(repo, repo, "lora", False, size, [str(e)], details)
    return ModelInfo(repo, repo, "lora", True, size, details=details)


def is_gguf_lora_files(files) -> bool:
    """Whether a repository's file list is that of GGUF LoRA adapters: GGUF files without config.json, LoRA files
    (hub.lora_gguf_files) and no model variant (gguf_variants)."""
    from ..hub import lora_gguf_files

    files = list(files)
    return is_gguf_files(files) and bool(lora_gguf_files(files)) and not gguf_variants(files)


def gguf_lora_header_reasons(meta: dict, tensors: list) -> list[str]:
    """Why a GGUF LoRA file whose header has metadata meta and tensors [(name, GGUF dims, type)] does not run,
    before the download: not an adapter, an adapter of another type, an architecture of no family
    that applies adapters, tensors that are not LoRA pairs, types that seventy does not read, ranks above
    lora.MAX_RANK. The start also checks each pair against the model."""
    from .. import lora

    if meta.get("general.type") != "adapter":
        return [f"the file is not an adapter (general.type is {meta.get('general.type')!r})"]
    if meta.get("adapter.type") != "lora":
        return [f"the adapter is of type {meta.get('adapter.type')!r}, and only LoRA adapters run"]
    arch = meta.get("general.architecture")
    runs = sorted(a for f in families.families() if not lora.runtime_problem(f) for a in f.gguf_architectures)
    if arch not in runs:
        return [f"the adapter is for the GGUF architecture {arch!r}, and LoRA adapters run with {', '.join(runs)}"]
    try:
        for pair in lora.gguf_pairs({name: (dims[::-1], kind or "unknown") for name, dims, kind in tensors}):
            lora._check_pair(pair, lora.GGUF_TYPES, lora.pair_rank(pair), transposed=pair.embedding)
    except lora.AdapterRefused as e:
        return [str(e)]
    return []


def check_gguf_lora_remote(repo: str, info, files: dict, revision: str | None, endpoint: str | None,
                           token: str | None, tell) -> ModelInfo:
    """The check of a repository of GGUF LoRA adapter files (kind "lora", is_gguf_lora_files), from the header of each
    file (gguf_lora_header_reasons): details format "gguf", name, base (the base model of the first file's header),
    rank (the highest rank of the first good file), revision and files [{"file", "size", "rank", "base", "reasons"}];
    size and file: the first good file, the one that a Download without a file fetches. Which installed models a file
    fits shows after the download (scan)."""
    from huggingface_hub import HfFileSystem

    from .. import lora
    from ..hub import lora_gguf_files

    fs = HfFileSystem(endpoint=endpoint or None, token=token or None)
    at = f"@{revision}" if revision else ""
    names = lora_gguf_files(files)
    headers = _remote_headers(fs, [f"{repo}{at}/{f}" for f in names], tell)
    out = []
    for f in names:
        h = headers[f"{repo}{at}/{f}"]
        if isinstance(h, Exception):
            out.append({"file": f, "size": files[f], "rank": None, "base": None, "reasons": [header_problem(h)]})
            continue
        meta, tensors = h
        reasons = gguf_lora_header_reasons(meta, tensors)
        ranks = [] if reasons else [lora.pair_rank(p) for p in
                                    lora.gguf_pairs({n: (d[::-1], k or "unknown") for n, d, k in tensors})]
        base = meta.get("general.base_model.0.repo_url") or meta.get("general.base_model.0.name")
        out.append({"file": f, "size": files[f], "rank": max(ranks, default=None), "base": base, "reasons": reasons})
    good = [x for x in out if not x["reasons"]]
    first = (good or out)[0]
    details = {"name": repo.split("/")[-1], "format": "gguf", "base": first["base"], "rank": first["rank"],
               "file": first["file"], "files": out, "revision": getattr(info, "sha", None)}
    reasons = [] if good else [f"{x['file']}: {x['reasons'][0]}" for x in out]
    return ModelInfo(repo, repo, "lora", bool(good), first["size"], reasons, details)


def check_remote(repo: str, revision: str | None = None, endpoint: str | None = None,
                 token: str | None = None, gpu_bytes: int = 0, gpu_count: int = 0, progress=None,
                 only: str | None = None, drafters=(), inv=None, use_catalog: bool = True) -> ModelInfo:
    """Whether seventy can serve a Hub repository, before its download: the file list, config.json (or params.json)
    and, for the MTP layer and the files that stay in host memory, model.safetensors.index.json. Without inv it reads
    no weight file: the bytes on the GPUs are the sizes
    of the weight files less the files that hold only host tables (memory.HOST_TABLE) and less a drafter in files of
    its own (safetensors files that the index does not name, counted as its drafter). Nothing is written to the
    Hugging Face cache. With gpu_bytes and gpu_count, details["rows"] are the GPU columns of the Models page
    (count_rows): a recommended build's catalog_rows, else the estimate of fit_tokens with the drafter that the Start
    page picks once the repository is on this machine (remote_drafter; drafters: the scan's drafters), the experts on
    the GPUs. progress(step, done, total) is called as the check goes on; only: for a GGUF repository, the one
    variant whose headers are read (check_gguf_remote). A mixed repository (is_mixed_files) gives the check of its
    safetensors model with details["gguf"]: the facts and the variants of its GGUF files, as check_gguf_remote lists
    them; with only, the check of that GGUF variant. With inv (this machine's Inventory), the rows of a repository
    that is not a recommended build are the plans of its files (header_rows): the check reads the headers of its
    safetensors files from hub_fit.HUB_URL by range requests and its JSON files up to hub_fit.SMALL_FILE;
    details["header_bytes"] counts the bytes read. use_catalog false: a recommended build gets the rows of its headers
    too, not its shipped rows (the Refresh of the Settings page)."""
    from huggingface_hub import HfApi, HfFileSystem

    repo = repo.strip()
    if repo.count("/") != 1 or any(c.isspace() for c in repo):
        raise ValueError("a repository id looks like owner/name")
    tell = progress or (lambda step, done, total: None)
    tell("Reading the file list", 0, 0)
    info = HfApi(endpoint=endpoint or None, token=token or None).model_info(repo, revision=revision,
                                                                             files_metadata=True)
    files = {s.rfilename: s.size or 0 for s in info.siblings or []}
    if is_lora_files(files):
        return check_lora_remote(repo, info, files, revision, endpoint, token, tell)
    if is_gguf_lora_files(files):
        return check_gguf_lora_remote(repo, info, files, revision, endpoint, token, tell)
    size = sum(v for k, v in files.items() if k.endswith(".safetensors"))
    mixed = is_mixed_files(files)
    if is_gguf_files(files) or (mixed and only is not None):
        out = check_gguf_remote(repo, info, files, revision, endpoint, token, gpu_bytes, gpu_count, tell, only,
                                inv, drafters, use_catalog)
        out.details["revision"] = getattr(info, "sha", None)
        return out
    tell("Reading the configuration", 0, 0)
    fs = HfFileSystem(endpoint=endpoint or None, token=token or None)
    base = f"{repo}@{revision}" if revision else repo
    mtp, own, names, texts = None, 0, None, {}
    index = next((n for n in INDEX_FILES if n in files), None)
    if index is not None:
        texts[index] = fs.read_text(f"{base}/{index}")
        names = json.loads(texts[index]).get("weight_map", {})
        mtp = names_have_mtp(names)
        host = {f for f in set(names.values()) if all(HOST_TABLE in n for n, g in names.items() if g == f)}
        size -= sum(files.get(f, 0) for f in host)
        named = set(names.values())
        own = sum(v for k, v in files.items() if k.endswith(".safetensors") and "/" not in k and k not in named)
    card = getattr(info, "card_data", None)
    bases = getattr(card, "base_model", None) if card is not None else None
    card_base = bases if isinstance(bases, str) else (list(bases)[0] if bases else None)
    with tempfile.TemporaryDirectory(prefix="seventy-check-") as tmp:
        skeleton = remote_skeleton(fs, base, files, Path(tmp))
        try:
            raw = families.folder_config(skeleton)
        except (OSError, ValueError):
            raw = None
        if raw is None:
            other = other_format(files)
            reason = (f"the repository holds {other} files, the format of another engine; seventy reads safetensors "
                      f"checkpoints and GGUF files" if other else "the repository has no config.json")
            return ModelInfo(repo, repo, "unknown", False, size, [reason])
        family = families.for_raw(raw)
        own_mtp = family.folder_has_mtp(skeleton) if family is not None else None
        if own_mtp is False and family is families.named("inkling2") and inkling_drafter_file(files):
            own_mtp = bool(raw.get("mtp_config"))
        tokenizer = (family.tokenizer_file(skeleton) if family is not None else tokenizer_path(skeleton)).is_file()
        if own_mtp is not None:
            mtp = own_mtp
        chosen = {}
        if gpu_bytes and gpu_count and family is not None and drafter_method(raw) is None:
            try:
                cfg = parse_config(raw)
                chosen = remote_drafter(cfg, repo, False, mtp, own if own_mtp else 0, skeleton, drafters)
            except (UnsupportedModel, OSError, ValueError, KeyError, TypeError):
                chosen = {}
        entry = (next((r for r in RECOMMENDED if r["repo"] == repo and not r["variant"]), None) if use_catalog
                 else None)
        planned, header_bytes = None, None
        if inv is not None and gpu_bytes and gpu_count and family is not None and entry is None:
            planned, header_bytes = _plan_safetensors(repo, base, files, texts, skeleton, fs, token, gpu_bytes,
                                                      gpu_count, inv, drafters, tell)
    out = classify(raw, repo, repo, size, tokenizer, mtp, gpu_bytes=gpu_bytes, gpu_count=gpu_count, base=card_base,
                   gpu_size=size - own, drafter=chosen)
    packed = packed_integer_reason(names) if names is not None else None
    if packed is not None and not any(r.startswith("quantization") for r in out.reasons):
        out.ok = False
        out.reasons = list(out.reasons) + [packed]
    if planned is not None and out.ok and planned[0] is not None:
        out.details["rows"], out.details["drafter"] = planned
    if header_bytes is not None:
        out.details["header_bytes"] = header_bytes
    if entry is not None and out.ok and out.details.get("rows") is not None:
        out.details["rows"] = catalog_fit_rows(entry, gpu_bytes, gpu_count) or out.details["rows"]
        out.details["drafter"] = out.details["rows"][0].get("drafter") if out.details["rows"] else None
    out.details["revision"] = getattr(info, "sha", None)
    if mixed:
        gguf = check_gguf_remote(repo, info, files, revision, endpoint, token, gpu_bytes, gpu_count, tell, None,
                                 inv, drafters, use_catalog)
        out.details["gguf"] = {k: gguf.details.get(k) for k in ("variants", "base_model", "architecture", "vision",
                                                                  "video", "mmproj_file", "mtp_file", "mtp_problem")}
        out.details["gguf"]["reasons"] = list(gguf.reasons)
    return out


def _plan_safetensors(repo: str, base: str, files: dict, texts: dict, skeleton: Path, fs, token, gpu_bytes: int,
                      gpu_count: int, inv, drafters, tell) -> tuple:
    """((rows, drafter) of header_rows or None, bytes read) of a safetensors repository whose file names are in
    skeleton (remote_skeleton): the files of texts (name: content that the check read), its other JSON files up to
    hub_fit.SMALL_FILE through fs (the download endpoint) and the headers of its safetensors files from
    hub_fit.HUB_URL. None when a read fails."""
    from .hub_fit import SMALL_FILE, hub_files, read_safetensors, write_sparse

    used = 0
    try:
        for name, text in texts.items():
            (skeleton / name).write_text(text)
        for name, size in files.items():
            if (name.endswith(".json") and name not in texts and name not in REMOTE_CONFIG_FILES and size <= SMALL_FILE
                    and (skeleton / name).is_file()):
                (skeleton / name).write_text(fs.read_text(f"{base}/{name}"))
                used += size
        weights = [n for n in files if n.endswith(".safetensors") and (skeleton / n).is_file()]
        tell("Reading the headers of the weight files", 0, len(weights))
        heads, more = read_safetensors(hub_files(token), [f"{base}/{n}" for n in weights],
                                       {f"{base}/{n}": files[n] for n in weights})
        used += more
        for n in weights:
            write_sparse(skeleton / n, files[n], heads[f"{base}/{n}"])
        return header_rows(skeleton, repo, gpu_bytes, gpu_count, inv, drafters), used
    except hub_errors():
        return None, used


REMOTE_CONFIG_FILES = ("config.json", "params.json")
"""The configuration files that the check of a Hub repository reads before its download: Hugging Face's config.json
and the params.json of Mistral's format (families.Family.folder_config)."""


def remote_base_config(fs, repo: str, endpoint=None, token=None) -> dict:
    """The raw configuration of a GGUF repository's base model on the Hub: its config.json, else what a family reads
    from its other configuration files (REMOTE_CONFIG_FILES: Mistral's params.json). Raises an exception when it has
    neither (hub_missing tells that case from a request that failed)."""
    try:
        return json.loads(fs.read_text(f"{repo}/config.json"))
    except hub_errors() as e:
        if not hub_missing(e):
            raise
        from huggingface_hub import HfApi

        names = [s.rfilename for s in HfApi(endpoint=endpoint or None, token=token or None).model_info(repo).siblings]
        if not any(n in REMOTE_CONFIG_FILES for n in names):
            raise
        with tempfile.TemporaryDirectory(prefix="seventy-check-") as tmp:
            raw = families.folder_config(remote_skeleton(fs, repo, dict.fromkeys(names, 0), Path(tmp)))
        if raw is None:
            raise ValueError(f"{repo} has no configuration that seventy reads")
        return raw


def remote_skeleton(fs, base: str, files: dict, folder: Path) -> Path:
    """A folder with the names of a Hub repository's files, for the families' folder rules (folder_config,
    folder_has_mtp, tokenizer_file) before a download: REMOTE_CONFIG_FILES with their content, every other file
    empty, except the GGUF files: the folder rules read the header of a GGUF file (an empty one cannot be read), so
    the check finds GGUF files by their names (inkling_drafter_file, gguf_variants)."""
    for name in files:
        target = folder / name
        if name.endswith(".gguf") or not target.resolve().is_relative_to(folder.resolve()):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if name in REMOTE_CONFIG_FILES:
            target.write_text(fs.read_text(f"{base}/{name}"))
        else:
            target.touch()
    return folder


GGUF_BASE_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                   "chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json",
                   "encoding_qwen4.py", "tokenizer-compat/tokenizer.json", "tokenizer-compat/tokenizer_config.json",
                   "tokenizer-compat/chat_template.jinja", "params.json", "tekken.json")
"""The files of the Hugging Face base model that a GGUF folder takes (configuration and tokenizer; Qwen4 models
keep the Hugging Face tokenizer in tokenizer-compat, and encoding_qwen4.py marks their chat encoding; models in
Mistral's format have params.json and tekken.json). The engine reads the tokenizer from tokenizer.json (or
tekken.json), so vocab.json and merges.txt are not taken."""


GGUF_NOT_MODELS = (("mtp-", "dflash", "imatrix"), ("lora", "ngram", "dflash", "dspark"))
"""GGUF files of a repository that are not model variants: (name starts, words anywhere in the path, any case).
MTP layers, drafters (DFlash and DSpark, for example dspark-Inkling-2-Mini-Q8_0.gguf beside Q8_0 model files),
importance matrices, LoRA adapters and separate n-gram tables (ngram, engram: gguf_table_files). Vision projector files
are not model variants either (gguf.is_projector_name, the rule that the engine also uses)."""


def gguf_variants(files, sizes: dict | None = None) -> dict[str, list[str]]:
    """The model files of a GGUF repository by variant, without the files of GGUF_NOT_MODELS. A variant is the
    quantization in the file name (the last part of the name without its shard suffix); a file in a folder whose
    name holds that quantization (unsloth's layout: UD-Q4_K_XL/...) takes the folder's path, another file in a folder
    the folder's path and the quantization. Files of different names (without their shard suffixes) are different
    variants: when they end in the same quantization (antirez's ...-Q8_0-IQ2_XXS-Q2_K.gguf and ...-Q8_0-Q2_K.gguf), a
    variant is the name after the part that all of them share. With sizes (file -> bytes), variants of less than 5 %
    of the largest one (single small parts of a model) are left out."""
    import re

    from ..gguf import is_projector_name

    out: dict[str, list[str]] = {}
    stems: dict[str, dict[str, str]] = {}
    for name in sorted(files):
        p = Path(name)
        starts, words = GGUF_NOT_MODELS
        if (p.suffix != ".gguf" or p.name.lower().startswith(starts) or any(w in name.lower() for w in words)
                or is_projector_name(p.name)):
            continue
        stem = re.sub(r"-\d{5}-of-\d{5}$", "", p.stem)
        quant = stem.rsplit("-", 1)[-1]
        folder = str(p.parent)
        if folder == ".":
            key = quant
        elif quant.lower() in p.parent.name.lower():
            key = folder
        else:
            key = f"{folder}/{quant}"
        stems.setdefault(key, {})[name] = stem
    for key, by_file in stems.items():
        if len(set(by_file.values())) == 1:
            out[key] = list(by_file)
            continue
        prefix = os.path.commonprefix(sorted(set(by_file.values())))
        shared = prefix[: prefix.rfind("-") + 1]
        for name, stem in by_file.items():
            folder = str(Path(name).parent)
            tail = stem[len(shared):]
            out.setdefault(tail if folder == "." else f"{folder}/{tail}", []).append(name)
    if sizes:
        total = {k: sum(sizes.get(f, 0) for f in v) for k, v in out.items()}
        largest = max(total.values(), default=0)
        out = {k: v for k, v in out.items() if total[k] >= 0.05 * largest}
    return out


def gguf_table_files(files) -> list[str]:
    """The separate n-gram table files of a GGUF repository (GGUF files with "ngram" in their path; not projectors),
    for example ISTA-DASLab's ngram/Qwen4-35B-A3B-ngram-BF16.gguf and ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf: each is
    the last file of the split series of every build of the repository (gguf_variant_tables)."""
    from ..gguf import is_projector_name

    return sorted(f for f in files if f.endswith(".gguf") and "ngram" in f.lower() and not is_projector_name(f))


def gguf_series_gaps(shards) -> list[str]:
    """The files of the split series (SHARD_SERIES: NAME-0000k-of-0000n.gguf) of a variant's files that are not among
    them, as repository paths beside them (by name alone)."""
    have = set(shards)
    out = []
    for f in shards:
        m = SHARD_SERIES.match(f)
        if m is None or int(m["n"]) > 100000:
            continue
        width = len(m["k"])
        for k in range(1, int(m["n"]) + 1):
            want = f"{m['stem']}-{k:0{width}d}-of-{m['n']}{m['ext']}"
            if want not in have and want not in out:
                out.append(want)
    return out


def gguf_variant_tables(shards, files: dict) -> tuple[list[dict], str | None]:
    """([{"file", "size", "as"}], reason) of a GGUF variant whose split series lacks a file: the repository's n-gram
    tables (gguf_table_files) that can be that file, the largest first (the most exact one: ISTA-DASLab's README names
    its BF16 table as the one to use, and Q8_0 for less disk), with "as" the name of the missing file in the model
    folder (the link that their README makes, which llama.cpp and seventy read as file k of n). ([], None) for a
    variant that lacks no file; ([], reason) for one that lacks more than one, or one with no table in its
    repository: seventy cannot read it."""
    gaps = gguf_series_gaps(shards)
    if not gaps:
        return [], None
    tables = gguf_table_files(files)
    if len(gaps) > 1 or not tables:
        return [], (f"the repository lacks {', '.join(Path(g).name for g in gaps)} of this variant (files of its "
                    f"split model)")
    name = Path(gaps[0]).name
    return [{"file": t, "size": files.get(t) or 0, "as": name}
            for t in sorted(tables, key=lambda t: (-(files.get(t) or 0), t))], None


def table_matches(first: dict, table: dict, gap: str) -> bool:
    """Whether the header metadata of an n-gram table file is file k of n of the split model whose first file has the
    metadata first, where gap (NAME-0000k-of-0000n.gguf) is the missing file: split.no k - 1, the same split.count and
    split.tensors.count."""
    m = SHARD_SERIES.match(Path(gap).name)
    if m is None:
        return False
    k, n = int(m["k"]), int(m["n"])
    return (int(table.get("split.no", -1)) == k - 1 and int(table.get("split.count", 0)) == n
            and int(first.get("split.count", 0)) == n
            and table.get("split.tensors.count") == first.get("split.tensors.count"))


def is_gguf_files(files) -> bool:
    """Whether a repository with these files is a GGUF repository: GGUF files and no config.json at its top (a
    folder of safetensors files beside the GGUF files does not count)."""
    return any(k.endswith(".gguf") for k in files) and "config.json" not in files


def is_mixed_files(files) -> bool:
    """Whether a repository with these files holds a safetensors model (config.json and safetensors files at its top)
    and GGUF model variants beside it (gguf_variants): a mixed repository. Its model ID gives the safetensors model
    (without the GGUF files); a named GGUF variant gives that GGUF build (check_gguf_remote)."""
    files = list(files)
    return ("config.json" in files and any(f.endswith(".safetensors") and "/" not in f for f in files)
            and bool(gguf_variants(files)))


OTHER_FORMATS = {".strata": "Strata", ".basalt": "Basalt", ".mlx": "MLX", ".exl2": "ExLlamaV2", ".bin": "PyTorch"}
"""Model file types of other engines, for a clear refusal."""


def other_format(files: dict) -> str | None:
    """'.ext (Engine)' of the largest file of a repository with no config.json and no GGUF files, when it is a model
    file of another engine, else None."""
    if not files:
        return None
    big = max(files, key=lambda f: files[f])
    ext = Path(big).suffix.lower()
    return f"{ext} ({OTHER_FORMATS[ext]})" if ext in OTHER_FORMATS else None


def remote_is_gguf(repo: str, revision: str | None = None, endpoint: str | None = None,
                   token: str | None = None) -> bool:
    """Whether a Hub repository is a GGUF repository, from its file list."""
    from huggingface_hub import HfApi

    info = HfApi(endpoint=endpoint or None, token=token or None).model_info(repo.strip(), revision=revision)
    return is_gguf_files([s.rfilename for s in info.siblings or []])


def hub_errors() -> tuple:
    """The exception types of a failed request to the Hub or to the download endpoint: the operating system's and
    huggingface_hub's (OSError: also its HTTP status errors and FileNotFoundError), an entry that is not there, an
    answer that cannot be parsed (ValueError: also JSON errors), and the transport errors of the HTTP client that
    huggingface_hub uses: the HTTP error base class of HfHubHTTPError (httpx2.HTTPError with huggingface-hub 2.4).
    Other exceptions are program errors and are not caught as these."""
    from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError

    transport = tuple(b for b in HfHubHTTPError.__bases__ if not issubclass(b, OSError))
    return (OSError, ValueError, EntryNotFoundError) + transport


def hub_missing(e: Exception) -> bool:
    """Whether a failed Hub request says that the repository, the revision or the file is not there (hub_errors has
    the other failures: no network, no access, a gated repository, a mirror that fails)."""
    from huggingface_hub.errors import (EntryNotFoundError, GatedRepoError, RepositoryNotFoundError,
                                        RevisionNotFoundError)

    if isinstance(e, GatedRepoError):
        return False
    if isinstance(e, (FileNotFoundError, EntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError)):
        return True
    return getattr(getattr(e, "response", None), "status_code", None) == 404


def hub_error(e: Exception) -> str:
    """A failed request to the Hub or to the download endpoint, in a few plain words (no traceback)."""
    name = type(e).__name__
    response = getattr(e, "response", None)
    status = getattr(response, "status_code", None)
    if isinstance(e, json.JSONDecodeError) or "JSONDecode" in name:
        return "the download source answered with something that is not JSON"
    if status:
        reason = getattr(response, "reason_phrase", None) or getattr(response, "reason", None) or ""
        return f"the download source answered {status}{' ' + reason if reason else ''}"
    if "Timeout" in name:
        return "the download source did not answer in time"
    if "Connect" in name or isinstance(e, OSError):
        return "the download source cannot be reached"
    return f"the request to the download source failed ({name})"


def search_unsupported(e: Exception) -> bool:
    """Whether a failed search means that the download source has no search (a mirror): an answer that is not JSON,
    or the statuses of a missing API (400, 404, 405, 501)."""
    status = getattr(getattr(e, "response", None), "status_code", None)
    return isinstance(e, json.JSONDecodeError) or "JSONDecode" in type(e).__name__ or status in (400, 404, 405, 501)


SEARCH_EXPAND = ["downloads", "likes", "lastModified", "tags", "config", "gguf", "safetensors", "pipeline_tag",
                 "library_name"]
"""The model facts that hub_search asks the Hub for."""
OTHER_FORMAT_TAGS = {"mlx": "MLX", "exl2": "ExLlamaV2", "exl3": "ExLlamaV3", "onnx": "ONNX", "openvino": "OpenVINO",
                     "coreml": "Core ML", "tflite": "TensorFlow Lite"}
"""Hub tags of model formats of other engines, with their names."""
SEARCH_LIMIT = 40


def search_hint(tags: list[str], architecture: str | None, gguf_arch: str | None, library: str | None = None) -> dict:
    """What the Hub's facts of a repository tell before its check: its format ("gguf", "safetensors", the name of
    another engine's format, or None), the model family that seventy would use (its display name; a drafter: its
    method), and likely: True when the family (or drafter) and the format are ones that seventy reads, False when one
    of them is not, None when the facts do not tell (the check of the repository decides)."""
    from ..gguf import ARCHITECTURES
    from ..memory import DRAFTERS

    tags = [t.lower() for t in tags or ()] + ([library.lower()] if library else [])
    other = next((name for tag, name in OTHER_FORMAT_TAGS.items() if tag in tags), None)
    if architecture in DRAFTERS and not other:
        return {"format": "safetensors", "family": f"{DRAFTERS[architecture]} drafter", "likely": True}
    fmt = "gguf" if "gguf" in tags or gguf_arch else other or ("safetensors" if "safetensors" in tags else None)
    family = None
    if gguf_arch:
        hf_arch = ARCHITECTURES.get(gguf_arch)
        family = families.for_architecture(hf_arch) if hf_arch else None
    elif architecture:
        family = families.for_architecture(architecture)
    if family is None and not architecture and not gguf_arch:
        family = next((f for f in families.families() if any(t in f.model_types for t in tags)), None)
    if other:
        likely = False
    elif gguf_arch:
        likely = gguf_arch in ARCHITECTURES
    elif architecture:
        likely = family is not None and fmt == "safetensors"
    else:
        likely = None
    return {"format": fmt, "family": family.display_name if family else None, "likely": likely}


def hub_search(query: str, endpoint: str | None = None, token: str | None = None, limit: int = SEARCH_LIMIT,
               sort: str = "downloads") -> list[dict]:
    """Text-generation repositories of the Hub whose names hold query, most downloaded first (sort "downloads",
    "likes" or "lastModified"), through endpoint (the panel's download endpoint). Each result has the repository,
    its downloads, likes, last change, parameter count (safetensors) and the hint of search_hint."""
    from huggingface_hub import HfApi

    query = query.strip()
    if len(query) < 2:
        raise ValueError("type at least 2 characters to search")
    if sort not in ("downloads", "likes", "lastModified"):
        raise ValueError("sort by downloads, likes or lastModified")
    api = HfApi(endpoint=endpoint or None, token=token or None)
    out = []
    for m in api.list_models(search=query, sort=sort, limit=max(1, min(limit, 100)), expand=SEARCH_EXPAND):
        if m.pipeline_tag not in (None, "text-generation", "image-text-to-text", "any-to-any"):
            continue
        config = m.config or {}
        architectures = config.get("architectures") or []
        gguf_arch = (m.gguf or {}).get("architecture")
        modified = m.last_modified.isoformat() if m.last_modified else None
        params = getattr(m.safetensors, "total", None) if m.safetensors is not None else None
        out.append({"repo": m.id, "downloads": m.downloads or 0, "likes": m.likes or 0, "modified": modified,
                    "params": params, "pipeline": m.pipeline_tag,
                    "architecture": architectures[0] if architectures else None, "gguf_arch": gguf_arch,
                    **search_hint(m.tags or [], architectures[0] if architectures else None, gguf_arch,
                                  getattr(m, "library_name", None))})
    return out


def header_rows(folder: Path, name: str, gpu_bytes: int, gpu_count: int, inv, drafters=()) -> tuple:
    """(rows, drafter) of a folder of header files (hub_fit: the files of a Hub repository as Download makes them, with
    their headers only): the rows of planner.count_plans with the drafter that the Start page picks once the files
    are on this machine (default_drafter among drafters, the scan's drafters), as the Installed tab plans them, and
    the name of that drafter ("MTP", the folder of a drafter, or None). (None, None) when seventy cannot serve the
    folder. The notes of the rows name the repository (name), not the folder."""
    from .planner import count_plans

    info, cfg = _check(folder, gpu_bytes, gpu_count)
    if cfg is None or not info.ok or info.kind != "target":
        return None, None
    path = str(folder)
    others = [ModelInfo(d.path, d.name, d.kind, d.ok, d.size, d.reasons,
                        {**d.details, "targets": [] if drafter_problems(cfg, d.path) else [path]})
              for d in drafters if d.kind == "drafter" and d.ok and d.details]
    draft = default_drafter(info, others)
    named = "MTP" if draft == "mtp" else draft
    rows = count_plans(path, draft, inv)
    for row in rows:
        if row.get("note"):
            row["note"] = row["note"].replace(path, name)
        row["drafter"] = None if row.get("drafter_left_out") else named
    return rows, named


def gguf_header_rows(repo: str, at: str, v: dict, base: str | None, details: dict, cache: dict, files: dict,
                     endpoint, token, gpu_bytes: int, gpu_count: int, inv, drafters=()) -> tuple:
    """(rows, drafter, bytes read) of GGUF variant v of repo (at: "@revision" or "") by header_rows: a folder as
    Download makes it (the base model's files of GGUF_BASE_FILES, JSON files up to hub_fit.SMALL_FILE with their
    content, the others empty; the variant's files and its n-gram table; the MTP file for a variant without an MTP
    layer and the vision projector file of details) with the headers of cache (path: hub_fit.read_ggufs's value),
    which also keeps the files that this reads for the next variant. (None, None, 0) without a base model."""
    from huggingface_hub import HfApi, HfFileSystem

    from .hub_fit import SMALL_FILE, hub_files, read_ggufs, write_sparse

    if base is None:
        return None, None, 0
    used = 0
    if ("base", base) not in cache:
        listing = HfApi(endpoint=endpoint or None, token=token or None).model_info(base, files_metadata=True)
        sizes = {s.rfilename: s.size or 0 for s in listing.siblings or []}
        fs = HfFileSystem(endpoint=endpoint or None, token=token or None)
        texts = {}
        for f in GGUF_BASE_FILES:
            if f in sizes:
                small = f.endswith(".json") and sizes[f] <= SMALL_FILE
                texts[f] = fs.read_text(f"{base}/{f}") if small else ""
                used += sizes[f] if small else 0
        cache[("base", base)] = texts
    extra = [x for x in (None if v.get("mtp") else details.get("mtp_file"), details.get("mmproj_file")) if x]
    for x in extra:
        path = f"{repo}{at}/{x['file']}" if x["repo"] == repo else f"{x['repo']}/{x['file']}"
        if path not in cache:
            size = files.get(x["file"]) if x["repo"] == repo else next(
                (s.size or 0 for s in HfApi(endpoint=endpoint or None, token=token or None).model_info(
                    x["repo"], files_metadata=True).siblings or [] if s.rfilename == x["file"]), 0)
            got, more = read_ggufs(hub_files(token), [path], {path: size or 0})
            cache[path] = (got[path], size or 0)
            used += more
    with tempfile.TemporaryDirectory(prefix="seventy-fit-") as tmp:
        folder = Path(tmp) / f"{repo.split('/')[-1]}-{v['name'].replace('/', '-')}"
        for f, text in cache[("base", base)].items():
            (folder / f).parent.mkdir(parents=True, exist_ok=True)
            (folder / f).write_text(text)
        parts = [(Path(f).name, f"{repo}{at}/{f}", files[f]) for f in v["files"]]
        table = next((t for t in v.get("tables") or () if t["file"] == v.get("table")), None)
        if table is not None:
            parts.append((table["as"], f"{repo}{at}/{table['file']}", files[table["file"]]))
        for name, path, size in parts:
            _, _, segs, fillers = cache[path]
            write_sparse(folder / name, size, segs, fillers)
        for x in extra:
            path = f"{repo}{at}/{x['file']}" if x["repo"] == repo else f"{x['repo']}/{x['file']}"
            got, size = cache[path]
            if isinstance(got, Exception):
                raise got
            write_sparse(folder / Path(x["file"]).name, size, got[2], got[3])
        rows, drafter = header_rows(folder, repo, gpu_bytes, gpu_count, inv, drafters)
    return rows, drafter, used


def _remote_header(fs, path: str) -> tuple[dict, list]:
    """The header of a GGUF file on the Hub, read from the start of the file in steps until it is complete (4 MiB
    steps for the first or only file of a model, whose header holds the tokenizer; 1 MiB first for its later shards).
    The tokenizer's string arrays are skipped (None)."""
    import re

    from ..gguf import TruncatedHeader, read_header

    later = re.search(r"-(\d{5})-of-\d{5}\.gguf$", path)
    step = 1 << 20 if later and int(later.group(1)) > 1 else 4 << 20
    head = bytearray()
    with fs.open(path, "rb", block_size=0) as f:
        while True:
            more = f.read(step)
            head += more
            try:
                return read_header(bytes(head), strings=False)
            except TruncatedHeader:
                if not more or len(head) >= 256 << 20:
                    raise
                step = 4 << 20


def _gguf_gpu_bytes(tensors: list, arch: str | None = None) -> tuple[int, int, list[str]]:
    """(bytes on the GPUs, bytes in host memory, block formats seventy does not read) of GGUF tensors of a GGUF
    architecture, as memory.gguf_gpu_bytes counts them."""
    from ..memory import gguf_float_layers_whole, gguf_fp16_keep, gguf_fp16_names, gguf_gpu_bytes, gguf_tables_on_gpu

    unknown = sorted(name for name, _, kind in tensors if kind is None)
    gpu, host = gguf_gpu_bytes([t for t in tensors if t[2] is not None], gguf_tables_on_gpu(arch),
                               gguf_fp16_names(arch), gguf_float_layers_whole(arch), gguf_fp16_keep(arch))
    return gpu, host, unknown


def header_problem(e: Exception) -> str:
    """Why the header of a GGUF file on the Hub was not read: the reader's own words for a file that is not a GGUF
    header that seventy reads, else the failed request (hub_error)."""
    if isinstance(e, ValueError) and not isinstance(e, json.JSONDecodeError) and str(e):
        return str(e)
    return hub_error(e)


HEADER_READS = 8
"""The GGUF headers that the check of a GGUF repository reads at the same time."""


def _remote_headers(fs, paths: list[str], tell) -> dict[str, tuple[dict, list] | Exception]:
    """The headers of GGUF files on the Hub (_remote_header), HEADER_READS at a time; a file whose read fails twice
    gives the exception (hub_errors; header_problem has its words). tell(step, done, total) is called after each
    file."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def read(path: str):
        try:
            return _remote_header(fs, path)
        except hub_errors():
            try:
                return _remote_header(fs, path)
            except hub_errors() as e:
                return e

    out: dict[str, tuple[dict, list] | Exception] = {}
    step = "Reading the headers of the GGUF files"
    tell(step, 0, len(paths))
    with ThreadPoolExecutor(HEADER_READS) as pool:
        jobs = {pool.submit(read, path): path for path in paths}
        for job in as_completed(jobs):
            out[jobs[job]] = job.result()
            tell(step, len(out), len(paths))
    return out


def gguf_drafter_files(files) -> list[str]:
    """The GGUF drafter files (DSpark, DFlash) among the file names of a repository, by name alone (no file read)."""
    return sorted(f for f in files if f.endswith(".gguf") and any(w in f.lower() for w in ("dspark", "dflash")))


def gguf_twin(repo: str) -> str | None:
    """The repository of the same owner with the name of a GGUF repository less its GGUF ending (openbmb/MiniCPM5-2B
    for openbmb/MiniCPM5-2B-GGUF): the last base model that check_gguf_remote tries, for model cards that name
    none. None for a name without that ending."""
    owner, name = repo.split("/", 1)
    for end in ("-gguf", "_gguf", ".gguf"):
        if name.lower().endswith(end) and len(name) > len(end):
            return f"{owner}/{name[: -len(end)]}"
    return None


MTP_FROM_GGML_ORG = ("qwen4exp", "nemochonk")
"""GGUF architectures whose builds without an MTP layer take the MTP file of ggml-org's GGUF repository of the base
model (AtomicChat's Nano builds, for example, have none)."""
INKLING_GGUF = ("inkling2_loop", "inkling2")
"""GGUF architectures whose DSpark drafter file sits beside the model (gguf_drafter.InklingDraftGGUF)."""


def inkling_drafter_file(files) -> str | None:
    """The DSpark drafter file of an Inkling 2 GGUF repository that a download adds to the model folder (seventy
    reads it as the model's own drafter): a dspark-*.gguf file at the top of the repository, Q8_0 first, a name
    without "_Old" first (unsloth's current file); None without one."""
    found = [f for f in files if "/" not in f and f.endswith(".gguf") and Path(f).name.lower().startswith("dspark")]
    found.sort(key=lambda f: ("_old" in f.lower(), "q8_0" not in f.lower(), f))
    return found[0] if found else None


def _check_gguf_drafter_remote(repo: str, fs, path: str, size: int, tell) -> ModelInfo:
    """A GGUF repository with a drafter file and no model variant (openbmb's MiniCPM5 DSpark GGUF repositories): the
    check of its drafter from the header of that file (gguf_drafter.config_from), as for a safetensors drafter."""
    from ..gguf_drafter import config_from

    headers = _remote_headers(fs, [path], tell)
    h = headers[path]
    if isinstance(h, Exception):
        return ModelInfo(repo, repo, "drafter", False, size, [f"the header of the drafter file cannot be read: "
                                                              f"{header_problem(h)}"])
    meta, tensors = h
    try:
        raw = config_from(meta, tensors)
    except (KeyError, ValueError) as e:
        return ModelInfo(repo, repo, "drafter", False, size, [str(e)])
    out = classify(raw, repo, repo, size, True, None)
    out.details["format"] = "gguf"
    return out


def ggml_org_repo(base: str) -> str:
    """The name of ggml-org's GGUF repository of the base model (where ggml_org_mtp looks for its MTP file)."""
    return "ggml-org/" + base.split("/")[-1] + "-GGUF"


def ggml_org_mtp(base: str, endpoint: str | None = None, token: str | None = None) -> dict | None:
    """The MTP file of ggml-org's GGUF repository of the base model ({"repo", "file"}, Q8_0 first), for builds of
    the architectures of MTP_FROM_GGML_ORG without an MTP layer; None when that repository has none. Raises the
    Hub's error when its file list cannot be read."""
    from huggingface_hub import HfApi

    guess = ggml_org_repo(base)
    names = [x.rfilename for x in HfApi(endpoint=endpoint or None, token=token or None).model_info(guess).siblings
             or []]
    found = sorted(n for n in names if n.startswith("mtp-") and n.endswith(".gguf"))
    return {"repo": guess, "file": next((n for n in found if "Q8_0" in n), found[0])} if found else None


def gguf_header_reasons(meta: dict) -> list[str]:
    """Why seventy cannot read a GGUF model file by the metadata of its header (the Hub check of a variant): an
    architecture that no family reads, or the reason of the family of the architecture (Family.gguf_problem, which the
    engine's check before loading gives too); empty when seventy reads it."""
    from ..gguf import ARCHITECTURES

    arch = meta.get("general.architecture")
    if arch not in ARCHITECTURES:
        return [f"GGUF architecture {arch!r}: seventy reads {', '.join(ARCHITECTURES)}"]
    family = families.for_architecture(ARCHITECTURES[arch])
    problem = family.gguf_problem(meta) if family is not None else None
    return [problem] if problem else []


def check_gguf_remote(repo: str, info, files: dict, revision, endpoint, token, gpu_bytes: int = 0,
                      gpu_count: int = 0, tell=None, only: str | None = None, inv=None,
                      drafters=(), use_catalog: bool = True) -> ModelInfo:
    """A GGUF repository (llama.cpp files, no config.json) before its download: its variants with their files and
    sizes (the Hub's GGUF facts give the architecture; the GPU columns of a variant, "rows", are its catalog_rows when
    it is a recommended build, else "unknown": the bytes on the GPUs need the headers), and for the variant only (the
    one that the user downloads) the headers of its files
    (architecture, block formats, MTP layer, a Hadamard rotation: 1 GPU, memory.HADAMARD_ONE_GPU; bytes on the GPUs);
    the Hugging Face base model of its model card
    for the configuration and the tokenizer (when that model has no config.json, as a GGUF repository, its own base
    model, and so on; then the base of the repository's RECOMMENDED entry; last, the repository of the same name
    without the GGUF ending, gguf_twin), and for Flash-Next a separate MTP file (in the repository, or ggml-org's of
    the base model). seventy reads the GGUF architectures of gguf.ARCHITECTURES (gguf_header_reasons). With only, the
    reasons of that variant are the check's reasons: the check refuses a variant that the engine cannot load.
    With inv (this machine's Inventory), the check reads the headers of every variant (only: of that variant) from
    hub_fit.HUB_URL by range requests, and the rows of a variant that is not a recommended build are the plans of its
    files (gguf_header_rows); details["header_bytes"] counts the bytes read."""
    from ..gguf import ARCHITECTURES, HADAMARD_KEY, is_projector_name, tensor_problems

    from huggingface_hub import HfApi, HfFileSystem

    tell = tell or (lambda step, done, total: None)
    fs = HfFileSystem(endpoint=endpoint or None, token=token or None)
    at = f"@{revision}" if revision else ""
    card = getattr(info, "card_data", None)
    bases = getattr(card, "base_model", None) if card is not None else None
    bases = [bases] if isinstance(bases, str) else list(bases or [])
    if "config.json" in files:
        bases.append(repo)
    bases += [r["base"] for r in RECOMMENDED if r["repo"] == repo and r.get("base") and r["base"] not in bases]
    bases += [b for b in [gguf_twin(repo)] if b and b not in bases]
    base, raw = None, None
    tell("Reading the configuration of the base model", 0, 0)
    tried: set[str] = set()
    base_errors: list[str] = []
    while bases and len(tried) < 6:
        b = bases.pop(0)
        if b in tried:
            continue
        tried.add(b)
        try:
            raw = remote_base_config(fs, b, endpoint, token)
            base = b
            break
        except hub_errors() as e:
            if not hub_missing(e):
                base_errors.append(f"{b}: {type(e).__name__}: {str(e)[:160]}")
            try:
                up = getattr(HfApi(endpoint=endpoint or None, token=token or None).model_info(b), "card_data", None)
                more = getattr(up, "base_model", None) if up is not None else None
                bases += [more] if isinstance(more, str) else list(more or [])
            except hub_errors() as e2:
                if not hub_missing(e2):
                    base_errors.append(f"{b} (model card): {type(e2).__name__}: {str(e2)[:160]}")
                continue
    by_variant = gguf_variants(files, files)
    if not by_variant:
        drafters = gguf_drafter_files(files)
        if drafters:
            return _check_gguf_drafter_remote(repo, fs, f"{repo}{at}/{drafters[0]}", files[drafters[0]], tell)
    tables = {name: gguf_variant_tables(shards, files) for name, shards in by_variant.items()}
    plan = inv is not None and bool(gpu_bytes and gpu_count)
    picked = [name for name, shards in by_variant.items() if name == only or (only is None and plan
                                                                               and not tables[name][1])]
    read = [f for name in picked for f in by_variant[name] + [t["file"] for t in tables[name][0]]]
    images, header_bytes = {}, 0
    if plan and read:
        from .hub_fit import hub_files, read_ggufs

        tell("Reading the headers of the GGUF files", 0, len(read))
        got, header_bytes = read_ggufs(hub_files(token), [f"{repo}{at}/{f}" for f in read],
                                       {f"{repo}{at}/{f}": files.get(f) or 0 for f in read})
        headers = {p: h if isinstance(h, Exception) else (h[0], h[1]) for p, h in got.items()}
        images = {p: h for p, h in got.items() if not isinstance(h, Exception)}
    else:
        headers = _remote_headers(fs, [f"{repo}{at}/{f}" for f in read], tell) if read else {}
    listed_arch = (getattr(info, "gguf", None) or {}).get("architecture") if only is None else None
    variants = []
    for name, shards in by_variant.items():
        v = {"name": name, "files": shards, "size": sum(files[f] for f in shards), "reasons": []}
        found, lacking = tables[name]
        if lacking:
            v["reasons"].append(lacking)
        if found:
            v.update(tables=found, table=found[0]["file"], size=v["size"] + found[0]["size"])
        if f"{repo}{at}/{shards[0]}" not in headers:
            if listed_arch and listed_arch not in ARCHITECTURES:
                v["reasons"].append(f"GGUF architecture {listed_arch!r}: seventy reads {', '.join(ARCHITECTURES)}")
            variants.append(v)
            continue
        try:
            tensors, meta = [], {}
            for f in shards:
                h = headers[f"{repo}{at}/{f}"]
                if isinstance(h, Exception):
                    raise h
                m, t = h
                meta = meta or m
                tensors += t
            if found:
                fits = []
                for x in found:
                    h = headers[f"{repo}{at}/{x['file']}"]
                    if isinstance(h, Exception):
                        raise h
                    if table_matches(meta, h[0], x["as"]):
                        fits.append((x, h[1]))
                if fits:
                    v.update(tables=[x for x, _ in fits], table=fits[0][0]["file"],
                             size=v["size"] - found[0]["size"] + fits[0][0]["size"])
                    tensors += fits[0][1]
                else:
                    v.pop("tables"), v.pop("table")
                    v["size"] -= found[0]["size"]
                    v["reasons"].append(f"no n-gram table of the repository ({', '.join(x['file'] for x in found)}) "
                                        f"is {found[0]['as']} of this variant (the split keys of their headers)")
            arch = meta.get("general.architecture")
            v["reasons"] += gguf_header_reasons(meta)
            v["arch"] = arch
            v["gpu_bytes"], v["host_bytes"], unknown = _gguf_gpu_bytes(tensors, arch)
            if unknown:
                v["reasons"].append(f"{len(unknown)} tensors in block formats that seventy does not read yet")
            v["reasons"] += tensor_problems(tensors)[:1]
            v["mtp"] = int(meta.get(f"{arch}.nextn_predict_layers", 0) or 0) > 0
            v["hadamard"] = f"{HADAMARD_KEY}version" in meta
        except hub_errors() as e:
            v["reasons"].append(f"the header cannot be read: {header_problem(e)}")
        variants.append(v)
    mtp, mtp_problem = None, None
    own = sorted(f for f in files if Path(f).name.startswith("mtp-") and f.endswith(".gguf"))
    if own:
        mtp = {"repo": repo, "file": next((f for f in own if "Q8_0" in f), own[0])}
    elif base and any(v.get("arch") in MTP_FROM_GGML_ORG for v in variants):
        try:
            mtp = ggml_org_mtp(base, endpoint, token)
        except hub_errors() as e:
            if not hub_missing(e):
                mtp_problem = f"the MTP file of {ggml_org_repo(base)} was not looked up ({hub_error(e)})"
    hub_arch = (getattr(info, "gguf", None) or {}).get("architecture")
    if mtp is None and any(a in INKLING_GGUF for a in [hub_arch] + [v.get("arch") for v in variants]):
        drafter = inkling_drafter_file(files)
        if drafter:
            mtp = {"repo": repo, "file": drafter, "kind": "DSpark drafter"}
    twin = gguf_twin(repo)
    reasons = [] if base else [f"the model card names no base model with a config.json (for the configuration and "
                               f"the tokenizer){f', and {twin} has none' if twin else ''}"
                               + (f" (tried {'; '.join(base_errors)})" if base_errors else "")]
    projectors = sorted(f for f in files if f.endswith(".gguf") and is_projector_name(f))
    projector = next((f for end in ("-F16.gguf", "-BF16.gguf", "-F32.gguf") for f in projectors if f.endswith(end)),
                     projectors[0] if projectors else None)
    details = {"format": "gguf", "base_model": base, "variants": variants, "mtp_file": mtp,
               "mtp_problem": mtp_problem,
               "mmproj_file": {"repo": repo, "file": projector} if projector else None,
               "vision": bool(projector and raw and raw.get("vision_config"))}
    if raw is not None:
        raw = {k: v for k, v in raw.items() if k != "quantization_config"}
        base_info = classify(raw, repo, repo, max((v["size"] for v in variants), default=1) or 1, True, None)
        reasons += base_info.reasons if not base_info.ok else []
        details.update({k: base_info.details.get(k) for k in ("architecture", "layers", "hidden", "max_context",
                                                              "kv_heads", "gpu_counts", "experts")})
        try:
            cfg = parse_config(raw)
            details.update(vision=bool(projector) and cfg.vision is not None, video=reads_video(cfg))
            split_ok = [n for n in GPU_COUNTS if not split_problems(cfg, n)]
            for v in variants:
                if v["reasons"] or not gpu_bytes or not gpu_count:
                    continue
                entry = next((r for r in RECOMMENDED if r["repo"] == repo and r["variant"] == v["name"]), None)
                v["rows"] = catalog_fit_rows(entry, gpu_bytes, gpu_count) if entry is not None and use_catalog else None
                why = None
                if v["rows"] is None and plan and v.get("arch") is not None:
                    try:
                        v["rows"], v["drafter"], more = gguf_header_rows(
                            repo, at, v, base, details, images, files, endpoint, token, gpu_bytes, gpu_count, inv,
                            drafters)
                        header_bytes += more
                    except hub_errors() as e:
                        why = f"the file headers that give the fit cannot be read ({header_problem(e)})"
                if v["rows"] is None:
                    counts = [n for n in split_ok if n == 1] if v.get("hadamard") else split_ok
                    v["rows"] = count_rows(None, counts, cfg.text.max_context, [], gpu_count, unknown=why or (
                        f"the GPU bytes of this variant are not known before Download reads the headers of its files "
                        f"(the files hold {v['size'] / 1e9:.1f} GB; the GPUs can need more or less than that); then "
                        f"the Installed tab plans it with its drafter"))
        except UnsupportedModel as e:
            reasons += [r for r in e.reasons if r not in reasons]
    asked = next((v for v in variants if v["name"] == only), None) if only is not None else None
    if asked is not None:
        reasons += [f"variant {asked['name']}: {r}" for r in asked["reasons"]]
        if asked.get("hadamard") and details.get("gpu_counts"):
            details["gpu_counts"] = [n for n in details["gpu_counts"] if n == 1]
    if plan:
        details["header_bytes"] = header_bytes
    ok = not reasons and any(not v["reasons"] for v in variants)
    if not any(not v["reasons"] for v in variants) and variants:
        reasons.append("no variant of this repository can be read")
    if not variants:
        reasons.append("the repository has no GGUF model file")
    return ModelInfo(repo, repo, "gguf", ok, sum(v["size"] for v in variants), reasons, details)


CATALOG_TABS = (
    {"tab": "qwen", "name": "Qwen", "about": "Dense and mixture-of-experts models. Text, images and video."},
    {"tab": "nano", "name": "Mistral 5 Nano",
     "about": "Mixture of experts, 95B parameters, 7B active. Text and images."},
    {"tab": "inkling", "name": "Inkling 2 Mini", "about": "Mixture of experts with looped layers. Text and images."},
    {"tab": "minicpm5", "name": "MiniCPM5", "about": "Small and fast models. Text."},
)
"""The family tabs of the Models page, in order. Each entry of RECOMMENDED, RECOMMENDED_DRAFTERS and
RECOMMENDED_ADAPTERS names its tab and its model (the group of its builds and add-ons in the tab)."""

RECOMMENDED = (
    {"key": "qwen4-35b-a3b-nvfp4", "tab": "qwen", "model": "Qwen4-35B-A3B", "label": "NVFP4",
     "flavor": "Qwen4-35B-A3B", "kind": "mixture of experts, 3B active",
     "repo": "RadixArk/Qwen4-35B-A3B-NVFP4", "variant": None, "size": 46.9e9,
     "needs": "1 GPU of 32 GB and 21 GB of free host memory, or 2 or more GPUs",
     "about": "NVFP4, n-gram tables in host memory, images and video, MTP layer"},
    {"key": "qwen4-35b-a3b", "tab": "qwen", "model": "Qwen4-35B-A3B", "label": "GGUF UD-Q4_K_XL",
     "flavor": "Qwen4-35B-A3B", "kind": "mixture of experts, 3B active",
     "repo": "unsloth/Qwen4-35B-A3B-GGUF", "variant": "UD-Q4_K_XL", "size": 37.2e9,
     "needs": "1 GPU of 32 GB and 12 GB of free host memory, or 2 or more GPUs",
     "about": "GGUF UD-Q4_K_XL, n-gram tables in host memory, images and video, MTP layer"},
    {"key": "27b", "tab": "qwen", "model": "Qwen3.8-27B", "label": "NVFP4, trained for 4-bit",
     "flavor": "Qwen3.8-27B", "kind": "dense model", "repo": "QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4",
     "variant": None, "size": 20.6e9, "needs": "1 GPU of 32 GB, or 2 or more",
     "about": "NVFP4 trained for 4-bit, images and video, with the DFlash2 drafter"},
    {"key": "flash-next", "tab": "qwen", "model": "Qwen3.8 Flash-Next", "label": "NVFP4",
     "flavor": "Qwen3.8 Flash-Next", "kind": "mixture of experts, 512 experts",
     "repo": "nvidia/Qwen3.8-Flash-Next-FP4-Local", "variant": None, "size": 102.3e9,
     "needs": "4 GPUs of 32 GB, or 3 or 16 GB GPUs with experts in host memory",
     "about": "NVFP4 experts trained for 4-bit, images and video, MTP layer"},
    {"key": "flash-next-coder", "tab": "qwen", "model": "Qwen3.8 Flash-Next", "label": "Coder, GGUF IQ1_M",
     "flavor": "Qwen3.8 Flash-Next Coder", "kind": "mixture of experts, half the experts",
     "repo": "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF", "variant": "IQ1_M", "size": 63.4e9,
     "needs": "1 GPU of 32 GB and 32 GB of free host memory, or 2 or more GPUs",
     "about": "GGUF IQ1_M for code and agents, half of the experts, images and video, MTP layer"},
    {"key": "nano", "tab": "nano", "model": "Mistral 5 Nano", "label": "Official (MXFP4 experts)",
     "flavor": "Mistral 5 Nano", "kind": "mixture of experts, 512 experts, 7B active",
     "repo": "mistralai/NemoChonk-Nano-95B-A7B-Preview", "variant": None, "size": 63.3e9,
     "needs": "3 or 4 GPUs of 32 GB; for text also 2 with --expert-offload 0.25 or 1 with --expert-offload 0.75",
     "about": "MXFP4 experts, the rest BF16, text and images, MTP layer"},
    {"key": "nano-mxfp4", "tab": "nano", "model": "Mistral 5 Nano", "label": "GGUF MXFP4",
     "flavor": "Mistral 5 Nano", "kind": "mixture of experts, 512 experts, 7B active",
     "repo": "ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF", "variant": "MXFP4", "size": 53.4e9,
     "gguf_arch": "nemochonk", "needs": "3 or 4 GPUs of 32 GB; for text also 2 with --expert-offload 0.25",
     "about": "GGUF MXFP4 experts, the rest Q8_0, text and images with its vision projector file, MTP file"},
    {"key": "nano-ud-q3", "tab": "nano", "model": "Mistral 5 Nano", "label": "GGUF UD-Q3_K_XL",
     "flavor": "Mistral 5 Nano", "kind": "mixture of experts, 512 experts, 7B active",
     "repo": "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF", "variant": "Q3_K_XL", "size": 49.91e9,
     "gguf_arch": "nemochonk", "base": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
     "needs": "3 GPUs of 32 GB, 2 with --expert-offload 0.3, or 1 with --expert-offload 0.55",
     "about": "GGUF UD-Q3_K_XL, text and images with its vision projector file, MTP file"},
    {"key": "nano-ud-iq2", "tab": "nano", "model": "Mistral 5 Nano", "label": "GGUF UD-IQ2_XXS",
     "flavor": "Mistral 5 Nano", "kind": "mixture of experts, 512 experts, 7B active",
     "repo": "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF", "variant": "IQ2_XXS", "size": 26.76e9,
     "gguf_arch": "nemochonk", "base": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
     "needs": "2, 3 or 4 GPUs of 32 GB, 1 with --expert-offload 0.25, or 1 of 12 GB with 0.95 and no MTP",
     "about": "The smallest GGUF, UD-IQ2_XXS, text and images with its vision projector file, MTP file"},
    {"key": "inkling-2-mini", "tab": "inkling", "model": "Inkling 2 Mini", "label": "Official (NVFP4)",
     "flavor": "Inkling 2 Mini", "kind": "mixture of experts, 128 experts, looped layers",
     "repo": "thinkingmachines/Inkling-2-Mini", "variant": None, "size": 20.2e9,
     "needs": "1 GPU of 32 GB, or 2 to 4 (faster)",
     "about": "NVFP4, text and images, with its own DSpark drafter"},
    {"key": "inkling-2-mini-q4", "tab": "inkling", "model": "Inkling 2 Mini", "label": "GGUF UD-Q4_K_XL",
     "flavor": "Inkling 2 Mini", "kind": "mixture of experts, 128 experts, looped layers",
     "repo": "unsloth/Inkling-2-Mini-GGUF", "variant": "Q4_K_XL", "size": 17.6e9, "gguf_arch": "inkling2_loop",
     "needs": "1 GPU of 32 GB",
     "about": "GGUF UD-Q4_K_XL, experts NVFP4, text and images with its vision projector file"},
    {"key": "inkling-2-mini-nvfp4", "tab": "inkling", "model": "Inkling 2 Mini", "label": "GGUF NVFP4",
     "flavor": "Inkling 2 Mini", "kind": "mixture of experts, 128 experts, looped layers",
     "repo": "ggml-org/Inkling-2-Mini-GGUF", "variant": "NVFP4", "size": 17.63e9, "gguf_arch": "inkling2_loop",
     "needs": "1 GPU of 32 GB",
     "about": "GGUF NVFP4, text and images with its vision projector file"},
    {"key": "inkling-2-mini-q4km", "tab": "inkling", "model": "Inkling 2 Mini", "label": "GGUF Q4_K_M",
     "flavor": "Inkling 2 Mini", "kind": "mixture of experts, 128 experts, looped layers",
     "repo": "lmstudio-community/Inkling-2-Mini-GGUF", "variant": "Q4_K_M", "size": 17.48e9,
     "gguf_arch": "inkling2_loop", "needs": "1 GPU of 32 GB",
     "about": "GGUF Q4_K_M, text and images with its vision projector file"},
    {"key": "minicpm5-15b", "tab": "minicpm5", "model": "MiniCPM5-15B-A2.5B", "label": "Official (BF16)",
     "flavor": "MiniCPM5-15B-A2.5B", "kind": "mixture of experts, 2.5B active",
     "repo": "openbmb/MiniCPM5-15B-A2.5B", "variant": None, "size": 30.0e9,
     "needs": "2 GPUs of 32 GB, or 1 with a short context",
     "about": "BF16, text, with its DSpark drafter"},
    {"key": "minicpm5-15b-q8", "tab": "minicpm5", "model": "MiniCPM5-15B-A2.5B", "label": "GGUF Q8_0",
     "flavor": "MiniCPM5-15B-A2.5B", "kind": "mixture of experts, 2.5B active",
     "repo": "openbmb/MiniCPM5-15B-A2.5B-GGUF", "variant": "Q8_0", "size": 15.97e9,
     "needs": "1 GPU of 32 GB (tested)",
     "about": "GGUF Q8_0, text, with the DSpark drafter"},
    {"key": "minicpm5-15b-q4", "tab": "minicpm5", "model": "MiniCPM5-15B-A2.5B", "label": "GGUF Q4_K_M", "first": True,
     "flavor": "MiniCPM5-15B-A2.5B", "kind": "mixture of experts, 2.5B active",
     "repo": "openbmb/MiniCPM5-15B-A2.5B-GGUF", "variant": "Q4_K_M", "size": 9.1e9,
     "needs": "1 GPU of 32 GB (tested)",
     "about": "GGUF Q4_K_M, text, with the DSpark drafter"},
    {"key": "minicpm5-2b-q8", "tab": "minicpm5", "model": "MiniCPM5-2B", "label": "GGUF Q8_0",
     "flavor": "MiniCPM5-2B", "kind": "dense model", "base": "openbmb/MiniCPM5-2B",
     "repo": "openbmb/MiniCPM5-2B-GGUF", "variant": "Q8_0", "size": 2.68e9, "needs": "1 GPU of 32 GB (tested)",
     "about": "GGUF Q8_0 of the dense 2B model, text, with its DSpark drafter"},
    {"key": "minicpm5-1b-q8", "tab": "minicpm5", "model": "MiniCPM5-1B", "label": "GGUF Q8_0",
     "flavor": "MiniCPM5-1B", "kind": "dense model", "base": "openbmb/MiniCPM5-1B",
     "repo": "openbmb/MiniCPM5-1B-GGUF", "variant": "Q8_0", "size": 1.15e9, "needs": "1 GPU of 32 GB (tested)",
     "about": "GGUF Q8_0 of the dense 1B model, text, no drafter"},
)
"""The recommended models of the Models page (a GGUF repository with the variant to get), by family tab
(CATALOG_TABS) and model: the official checkpoint first, then the most used builds that seventy reads (the tested
models of README.md). label: the build's short name in its model group. first: the build that the Start page offers
when the machine has no model yet (a small build). base:
the base model whose configuration and tokenizer a GGUF repository uses when its model card names none. gguf_arch:
the GGUF architecture of the files; the page lists the entry only when seventy reads that architecture
(gguf.ARCHITECTURES)."""

RECOMMENDED_DRAFTERS = (
    {"key": "dflash2-qwen4-35b-a3b", "tab": "qwen", "model": "Qwen4-35B-A3B", "label": "DFlash2 drafter",
     "flavor": "DFlash2 drafter", "kind": "for Qwen4-35B-A3B",
     "repo": "RadixArk/Qwen4-35B-A3B-Dflash2", "variant": None, "size": 0.79e9,
     "needs": "about 1.1 GB of GPU memory on one GPU, split over the GPUs",
     "about": "drafts 7 tokens per step, faster than the MTP layer for code and math, slower for chat",
     "default_with": ("RadixArk/Qwen4-35B-A3B-NVFP4",),
     "note": "This drafter is faster than the MTP layer for code and math, and slower for chat, tool calls and other "
             "languages."},
    {"key": "dflash2-27b", "tab": "qwen", "model": "Qwen3.8-27B", "label": "DFlash2 drafter",
     "flavor": "DFlash2 drafter", "kind": "for Qwen3.8-27B", "repo": "incoai/Qwen3.8-27B-DFlash2",
     "variant": None, "size": 3.8e9, "needs": "about 3.8 GB of GPU memory on one GPU, split over the GPUs",
     "about": "drafts a block of tokens per step, about 1.3 times the speed of the MTP layer"},
    {"key": "dflash2-inkling-2-mini", "tab": "inkling", "model": "Inkling 2 Mini", "label": "DFlash2 drafter",
     "flavor": "DFlash2 drafter", "kind": "for Inkling 2 Mini",
     "repo": "incoai/Inkling-2-Mini-DFlash2", "variant": None, "size": 0.99e9,
     "needs": "about 1.2 GB of GPU memory on one GPU, split over the GPUs",
     "about": "drafts 7 tokens per step, up to 1.5 times the speed of no drafter"},
    {"key": "dspark-minicpm5-15b", "tab": "minicpm5", "model": "MiniCPM5-15B-A2.5B", "label": "DSpark drafter",
     "flavor": "DSpark drafter", "kind": "for MiniCPM5-15B-A2.5B",
     "repo": "openbmb/MiniCPM5-15B-A2.5B-DSpark", "variant": None, "size": 0.86e9,
     "needs": "about 0.5 GB of GPU memory on one GPU with a GGUF build (0.8 GB with the BF16 checkpoint), split "
              "over the GPUs",
     "about": "drafts 7 tokens per step, about 1.7 times the speed with one stream"},
    {"key": "dspark-minicpm5-2b", "tab": "minicpm5", "model": "MiniCPM5-2B", "label": "DSpark drafter",
     "flavor": "DSpark drafter", "kind": "for MiniCPM5-2B",
     "repo": "openbmb/MiniCPM5-2B-DSpark", "variant": None, "size": 0.65e9,
     "needs": "about 0.4 GB of GPU memory beside the model",
     "about": "drafts 7 tokens per step"},
)
"""DFlash2 and DSpark drafters of the Models page, with their family tab and model (CATALOG_TABS). default_with: the
models with which the Settings page picks the drafter by default (the MTP layer of other models comes first);
without it, the drafter comes first for every model it fits. note: a line that Settings shows when the drafter is
chosen."""


RECOMMENDED_ADAPTERS = (
    {"key": "loop-27b", "tab": "qwen", "model": "Qwen3.8-27B", "label": "Loop adapter",
     "flavor": "Loop adapter", "kind": "for Qwen3.8-27B",
     "repo": "sliderforthewin/Looped-Qwen3.8-27B", "variant": None, "size": 0.25e9,
     "needs": "about 0.2 GB on each GPU; each extra pass adds KV cache and state",
     "about": "runs the middle layers 2 to 4 times for each token, for hard problems",
     "fits": {"layers": 64, "hidden": 5120}, "passes": 3, "max_passes": 4, "base": "Qwen3.8-27B"},
    {"key": "loop-flash-next", "tab": "qwen", "model": "Qwen3.8 Flash-Next", "label": "Loop adapter",
     "flavor": "Loop adapter", "kind": "for Qwen3.8 Flash-Next",
     "repo": "sliderforthewin/Looped-Qwen3.8-Flash-Next", "variant": None, "size": 0.27e9,
     "needs": "about 0.2 GB on each GPU; each extra pass adds KV cache and state",
     "about": "runs the middle layers 2 to 9 times for each token, for hard problems",
     "fits": {"layers": 48, "hidden": 2560, "experts": 512, "streams": 4}, "passes": 2, "max_passes": 9,
     "base": "Flash-Next"},
)
"""Loop adapters (seventy/model/loop.py) of the Models page, with their family tab and model, and the models they fit
(details of check: their shapes); base: the model the adapter was trained for, as the names of its checkpoints say
(the panel notes other models of the same shapes)."""



def installed_adapter(repo: str) -> str | None:
    """The loop adapter file of repo in the Hugging Face cache (config.loop_adapter_file of a snapshot, with its
    companion files), or None."""
    from ..config import loop_adapter_companions, loop_adapter_file

    snaps = hub_cache() / ("models--" + repo.replace("/", "--")) / "snapshots"
    for snap in sorted(snaps.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True) if snaps.is_dir() else ():
        try:
            f = loop_adapter_file(snap)
        except FileNotFoundError:
            continue
        if all((snap / c).is_file() for c in loop_adapter_companions(str(f.relative_to(snap)))):
            return str(f)
    return None


CATALOG_FACTS = Path(__file__).with_name("catalog_facts.json")
"""Facts that ship with the recommended builds, made from local copies of the checkpoints: the configuration of each
base model (configs) and, per entry (entries), its base and the bytes that its weights take on the GPUs (gpu_size;
without it, the size of its files), for a build whose routed experts can stay in host memory the bytes of these
experts (routed_size), for a build whose default drafter is its MTP layer (Mistral 5 Nano) the GPU bytes of that
drafter on all GPUs together (mtp_size, measured in engine starts), the bytes of the n-gram tables that stay in host
memory (host_table, Qwen4-Exp builds), for a build with routed_size whose family keeps prefill banks the bytes of the
largest layer of each bank array (bank_arrays: memory.bank_layer_bytes) and, when it is not 0, the bytes that the GPU
layout adds to the GGUF blocks of those experts (routed_padding: memory.offload_terms; the GGUF builds of Inkling 2
Mini), for a GGUF build the bytes of its embedding table in host memory (host_embed:
memory.gguf_host_embedding_bytes) and the text config values that its GGUF metadata sets over the base model's
configuration (config_overrides: gguf.config_overrides; ISTA-DASLab's Coder build of Flash-Next keeps 256 of each
layer's 512 experts), for a build whose MTP layer loads its own count of experts when all of the model's experts are
on the GPUs (families.qwen.mtp_layer_experts: the Coder with ggml-org's MTP file of 512) the drafter on one GPU and
that count in that case (mtp_size_all, mtp_experts; mtp_size then holds the drafter with the model's count), for a
build whose split parts are not 16-bit the bytes that each GPU keeps beyond an
equal share for each GPU count, from its files (growth_bytes: Family.weight_growth with the folder, with the MTP layer
when growth_mtp is true: the build's default drafter), and for a gpu_size that an engine start or a probe measured on
one GPU the part of it that the family's loader adds on every GPU (size_growth: Family.weight_growth on one GPU), which
the rows take out before they split the rest over the GPUs and add the growth of each GPU count
(memory.weights_per_gpu). The Models
page computes the GPU columns and the host-memory column of a build that is not on the machine from them, this
machine's GPUs and its free host memory, with no request to the Hub."""


@functools.lru_cache(maxsize=1)
def catalog_facts() -> dict:
    """CATALOG_FACTS, read once. A file that cannot be read is a defect of the package: the error names it."""
    try:
        return json.loads(CATALOG_FACTS.read_text())
    except (OSError, ValueError) as e:
        raise RuntimeError(f"the catalog facts that ship with seventy ({CATALOG_FACTS}) cannot be read "
                           f"({type(e).__name__}: {e}); install seventy again") from e


def catalog_drafter(entry: dict, cfg) -> dict:
    """The drafter that the catalog rows of a recommended build count: the one that default_drafter picks once the
    build and the recommended drafters of its model (RECOMMENDED_DRAFTERS) are on this machine. The first method of
    the family's DRAFTER_ORDER that the build has (MTP: the catalog fact mtp_size, a drafter in a file of its own, or
    mtp, an MTP layer in the build's weights) or that a recommended drafter of that method gives (with default_with:
    only for the builds that it names), else the first recommended drafter of the model. {} without one, else
    {"method", "name", "drafts" (memory.draft_tokens)} and for MTP "mtp" (bytes) and "mtp_layer", for a DFlash2 or
    DSpark drafter "shape" (memory.DrafterShape), "per_gpu" (its GPU bytes on one GPU for each count of GPU_COUNTS:
    memory.drafter_gpu_bytes from its config, with the FP8 copy of the build's head when the build keeps it in FP16:
    the catalog fact head_fp16, memory.head_in_fp16 of a local copy, else every safetensors build and the GGUF builds
    of a family that keeps its head in FP16) and "bytes" (per_gpu on one GPU; the catalog fact gpu_size of the drafter
    is what engine starts measured on one GPU)."""
    facts = catalog_facts()
    own = facts["entries"].get(entry["key"]) or {}
    drafters = []
    for d in RECOMMENDED_DRAFTERS:
        known = facts["entries"].get(d["key"]) or {}
        raw = facts["configs"].get(known.get("config"))
        if d["model"] != entry["model"] or raw is None:
            continue
        method = drafter_method(raw)
        if method is None:
            raise ValueError(f"the catalog facts of {d['repo']} name no drafter architecture (a packaging defect)")
        drafters.append((d, method, raw))
    head = own.get("head_fp16", not entry.get("variant") or families.of(cfg).gguf_tables_on_gpu)

    def chosen(d: dict, method: str, raw: dict) -> dict:
        per_gpu = {n: drafter_gpu_bytes(raw, cfg, n, head) for n in GPU_COUNTS}
        block = _drafter_block(raw)[1]
        return {"method": method, "name": d["repo"], "shape": DrafterShape.from_config(raw), "per_gpu": per_gpu,
                "bytes": per_gpu[1], "drafts": block - 1 if method == "DFlash2" else block}

    for method in DRAFTER_ORDER.get(cfg.text.family, DEFAULT_DRAFTER_ORDER):
        if method == "MTP":
            if own.get("mtp_size") or own.get("mtp"):
                return {"method": "MTP", "name": "MTP", "mtp": int(own.get("mtp_size") or 0),
                        "mtp_layer": bool(own.get("mtp")), "drafts": mtp_tokens_default(cfg.architecture)}
            continue
        for d, kind, raw in drafters:
            if kind == method and (not d.get("default_with") or entry["repo"] in d["default_with"]):
                return chosen(d, kind, raw)
    return chosen(*drafters[0]) if drafters else {}


def remote_drafter(cfg, name: str, gguf: bool, mtp: bool | None, own: int = 0, folder: Path | None = None,
                   drafters=()) -> dict:
    """The drafter that the Start page picks for a Hub repository (name) once it is on this machine, as
    default_drafter picks it: the first method of the family's DRAFTER_ORDER that the repository has (MTP: an MTP
    layer in its weights, mtp; or a drafter in files of its own, own bytes of safetensors files that its index does
    not name, with Family.own_drafter_growth and Family.mtp_ring_bytes of folder, the check's copy of its
    configuration) or that a drafter of this machine fits (drafters: the scan's drafters; memory.drafter_problems and
    default_with), else the first drafter that fits. {} without one, else catalog_drafter's keys (for a drafter of
    this machine, name: its folder; per_gpu with the FP8 copy of the head of a safetensors build and of the GGUF builds
    of a family that keeps its head in FP16) and for an MTP drafter in files of its own "rings" and "mtp_whole"."""
    from ..memory import drafter_config

    family = families.of(cfg)
    fits = [d for d in drafters if d.kind == "drafter" and d.ok and not drafter_problems(cfg, d.path)]

    def pairs(d) -> bool:
        names = (d.details or {}).get("default_with")
        return not names or name in names

    def chosen(d) -> dict:
        raw = drafter_config(d.path)
        head = not gguf or family.gguf_tables_on_gpu
        per_gpu = {n: drafter_gpu_bytes(raw, cfg, n, head) for n in GPU_COUNTS}
        method = (d.details or {}).get("method", "DFlash2")
        return {"method": method, "name": d.path, "shape": DrafterShape.from_config(raw), "per_gpu": per_gpu,
                "bytes": per_gpu[1], "drafts": (d.details or {}).get("drafts")}

    for method in DRAFTER_ORDER.get(cfg.text.family, DEFAULT_DRAFTER_ORDER):
        if method == "MTP":
            if own and folder is not None:
                return {"method": "MTP", "name": "MTP", "mtp": own + family.own_drafter_growth(cfg, folder),
                        "mtp_layer": False, "rings": family.mtp_ring_bytes(folder),
                        "mtp_whole": family.own_drafter_whole, "drafts": mtp_tokens_default(cfg.architecture)}
            if mtp:
                return {"method": "MTP", "name": "MTP", "mtp": 0, "mtp_layer": True,
                        "drafts": mtp_tokens_default(cfg.architecture)}
            continue
        hit = next((d for d in fits if pairs(d) and (d.details or {}).get("method", "DFlash2") == method), None)
        if hit is not None:
            return chosen(hit)
    return chosen(fits[0]) if fits else {}


def drafter_terms(chosen: dict) -> dict:
    """The fit_tokens arguments of a drafter of catalog_drafter or remote_drafter."""
    return {"mtp": int(chosen.get("mtp") or 0), "mtp_layer": bool(chosen.get("mtp_layer")),
            "drafter": (chosen["shape"], chosen["per_gpu"]) if "shape" in chosen else None,
            "rings": int(chosen.get("rings") or 0), "mtp_whole": bool(chosen.get("mtp_whole"))}


def _catalog_parts(entry: dict):
    """(facts, ModelConfig (with the build's config_overrides), catalog_drafter, tokens) of a recommended build from
    CATALOG_FACTS, or None without facts: tokens(gpu_bytes, gpu_count, share, drafted) is fit_tokens of the build
    with its default drafter (drafted False: without it) and share of the experts in host memory (the catalog fact
    routed_size; 0 keeps them on the GPUs), by GPU count."""
    facts = catalog_facts()["entries"].get(entry["key"])
    raw = catalog_facts()["configs"].get(facts["config"]) if facts else None
    if raw is None:
        return None
    if facts.get("config_overrides"):
        raw = json.loads(json.dumps(raw))
        (raw.get("text_config") or raw).update(facts["config_overrides"])
    try:
        cfg = parse_config(raw)
    except (UnsupportedModel, ValueError, KeyError, TypeError):
        return None
    size = int(facts.get("gpu_size") or entry["size"]) - int(facts.get("size_growth") or 0)
    gguf = bool(entry.get("variant"))
    chosen = catalog_drafter(entry, cfg)
    routed = int(facts.get("routed_size") or 0)

    def tokens(gpu_bytes: int, gpu_count: int, share: float, drafted: bool = True) -> dict[int, int]:
        terms = drafter_terms(chosen if drafted else {})
        growth = facts.get("growth_bytes") if bool(facts.get("growth_mtp")) == terms["mtp_layer"] else None
        return fit_tokens(cfg, size, gpu_bytes, gpu_count, routed, share, gguf,
                          bank_arrays=facts.get("bank_arrays"), whole=int(facts.get("whole_size") or 0),
                          split=facts.get("split_bytes"), padding=int(facts.get("routed_padding") or 0),
                          growth=growth, mtp_all=int(facts.get("mtp_size_all") or 0),
                          mtp_experts=int(facts.get("mtp_experts") or 0), **terms)

    return facts, cfg, chosen, tokens


def catalog_tokens(entry: dict, gpu_bytes: int, gpu_count: int, share: float = 0.0) -> dict[int, int]:
    """The KV tokens per GPU count (1 to gpu_count) of the catalog estimate of a recommended build with its default
    drafter and share of the experts in host memory, the estimate of catalog_rows; empty without facts."""
    parts = _catalog_parts(entry)
    return parts[3](gpu_bytes, gpu_count, share) if parts else {}


def catalog_rows(entry: dict, gpu_bytes: int, gpu_count: int, ram_available: int = 0) -> list[dict] | None:
    """The rows of planner.count_plans for a recommended build that is not on this machine, from CATALOG_FACTS, this
    machine's GPUs (the smallest GPU's memory and the GPU count) and its free host memory (ram_available; 0: unknown),
    with no network request: the estimate of fit_tokens, with the default drafter of catalog_drafter (each row's
    drafter names it). A count that does not hold a build with routed_size gets the state "ram" with the smallest
    share of planner.OFFLOAD_SHARES that gives at least planner.TINY_KV_TOKENS on the GPUs (else the smallest that
    gives a KV cache; planner.smallest_share), when the host memory holds it, as count_plans gives it; so does a count
    whose KV cache would be tiny when a share gives at least that many tokens. When no share fits with the drafter
    (on the GPUs and in host memory), share 0 and then the same search without it: the row has drafter_left_out and
    NO_DRAFTER_NOTE (share 0 keeps the state of a plain row). Each count that runs the build has host (bytes) and
    host_parts: its n-gram tables when the start preloads them (memory.ngram_mode auto with the experts in host
    memory and the buffers; else tables_in_files: their bytes, read from the model files), its experts in host memory,
    the engine's buffers in host memory (memory.host_memory with the catalog fact host_embed) and the smallest prefix
    cache in host memory (planner.host_fit). None when the entry has no facts (the page then offers Check)."""
    from ..memory import host_memory, ngram_mode
    from .planner import HOST_SPARE, NO_DRAFTER_NOTE, TINY_KV_TOKENS, smallest_share

    parts = _catalog_parts(entry)
    if parts is None or not gpu_bytes or not gpu_count:
        return None
    facts, cfg, chosen, at = parts
    mtp, mtp_layer = int(chosen.get("mtp") or 0), bool(chosen.get("mtp_layer"))
    tokens = at(gpu_bytes, gpu_count, 0.0)
    rows = count_rows({str(n): t for n, t in tokens.items()}, [n for n in GPU_COUNTS if not split_problems(cfg, n)],
                      cfg.text.max_context, [], gpu_count)
    routed = int(facts.get("routed_size") or 0)
    table = int(facts.get("host_table") or 0)
    buffers = host_memory(None, cfg, 0, 8, int(chosen.get("drafts") or 0), int(facts.get("host_embed") or 0)).buffers

    def kept(experts: int) -> int:
        """The bytes of the n-gram tables that a start with experts bytes of experts in host memory preloads."""
        mode = ngram_mode(None, table, ram_available or 2**62, experts + buffers) if table else None
        return table if mode == "preload" else 0

    for row in rows:
        n = row["gpus"]
        experts = 0
        plain = row.get("tokens") if row["state"] in ("yes", "tight") else None
        if routed and (row["state"] == "no" or (plain is not None and plain < TINY_KV_TOKENS)):
            noted = False
            for with_drafter in (True, False) if chosen else (True,):
                got: dict[float, int] = {}

                def tokens_at(share: float, drafted: bool = with_drafter) -> int:
                    if share not in got:
                        got[share] = at(gpu_bytes, gpu_count, share, drafted).get(n, 0)
                    return got[share]

                if not with_drafter and tokens_at(0.0) >= (1024 if plain is None else TINY_KV_TOKENS):
                    longest = row.get("max_len") or 0
                    row.update(state="tight" if longest and got[0.0] < longest else "yes", tokens=got[0.0],
                               offload=0.0, note=NO_DRAFTER_NOTE, drafter_left_out=True)
                    break
                share = smallest_share(lambda x: tokens_at(x) >= TINY_KV_TOKENS)
                if share is None and plain is None:
                    share = smallest_share(lambda x: tokens_at(x) >= 1024)
                if share is None:
                    continue
                host = int(routed * expert_host_share(cfg, n, share))
                if ram_available and kept(host) + host + buffers > ram_available - HOST_SPARE:
                    if not noted:
                        noted = True
                        row["note"] = (f"with {share:.0%} of the experts in host memory, these need "
                                       f"{(kept(host) + host + buffers) / 2**30:.0f} GiB of host memory, more than "
                                       f"is free")
                    continue
                experts = host
                row.update(state="ram", tokens=got[share], offload=share,
                           note=f"with {share:.0%} of the experts in host memory ({host / 2**30:.0f} GiB)" +
                           (f"; without them the KV cache holds {plain:,} tokens" if plain else "") +
                           ("" if with_drafter else f"; {NO_DRAFTER_NOTE}"))
                if not with_drafter:
                    row["drafter_left_out"] = True
                break
        if row["state"] in ("yes", "tight", "ram"):
            row["host_parts"] = {"tables": kept(experts), "experts": experts, "buffers": buffers,
                                 "prefix_cache": host_tier_floor(cfg, n, mtp > 0 or mtp_layer)}
            row["host"] = sum(row["host_parts"].values())
            if table - kept(experts):
                row["tables_in_files"] = table
        row["source"] = "catalog"
        row["drafter"] = None if row.get("drafter_left_out") else chosen.get("name")
    return rows


CATALOG_ROWS = Path(__file__).with_name("catalog_rows.json")
"""The GPU columns of every recommended build, computed from CATALOG_FACTS before the release (build_catalog_rows) for
the GPUs of CATALOG_CLASSES on up to 8 GPUs, with the Hub revision of each build: the Recommended tab reads them with
no computation and no request."""
CATALOG_CLASSES = (34_072_559_616, 16_928_342_016)
"""The GPU memory (as CUDA reports it, hardware.usable_memory) of the GPUs that CATALOG_ROWS covers: a Tesla
V100-SXM2-32GB and a Tesla V100-PCIE-16GB (driver 580)."""


@functools.lru_cache(maxsize=1)
def shipped_rows() -> dict:
    """CATALOG_ROWS, read once ({"classes": {GPU bytes: {build key: rows}}, "revisions": {build key: sha}})."""
    try:
        return json.loads(CATALOG_ROWS.read_text())
    except (OSError, ValueError) as e:
        raise RuntimeError(f"the catalog rows that ship with seventy ({CATALOG_ROWS}) cannot be read "
                           f"({type(e).__name__}: {e}); install seventy again") from e


@functools.lru_cache(maxsize=256)
def _computed_rows(key: str, gpu_bytes: int, gpu_count: int) -> str:
    entry = next(r for r in RECOMMENDED if r["key"] == key)
    return json.dumps(catalog_rows(entry, gpu_bytes, gpu_count))


def catalog_fit_rows(entry: dict, gpu_bytes: int, gpu_count: int) -> list[dict] | None:
    """The GPU columns of a recommended build on gpu_count GPUs of gpu_bytes: the shipped rows (CATALOG_ROWS) for a
    GPU of CATALOG_CLASSES, else catalog_rows of the shipped facts, computed once per process. Neither reads a file
    of the build nor the Hub. The free host memory does not change the rows (the host-memory column compares them
    with it: planner.host_fit)."""
    rows = shipped_rows()["classes"].get(str(gpu_bytes), {}).get(entry["key"])
    if rows is None:
        rows = json.loads(_computed_rows(entry["key"], gpu_bytes, 8))
    return [dict(r) for r in rows[:gpu_count]] if rows is not None else None


def rows_for_ram(rows: list[dict] | None, ram_available: int) -> list[dict] | None:
    """Shipped or refreshed rows against this machine's free host memory, decided at display time from the stored
    requirement (row host: the bytes that a count needs in host memory, host_parts its parts) with the measure and
    margin of the engine's start (ram_available: memory.available_host_memory; memory.HOST_SPARE; 0: unknown, no
    change). As memory.ngram_mode decides at a start, n-gram tables that do not fit stay in the model files (host
    without them, tables_in_files); a count that still needs more than is free becomes "no", with the numbers."""
    from ..memory import HOST_SPARE

    if not rows or not ram_available:
        return rows
    room = ram_available - HOST_SPARE
    out = []
    for r in rows:
        need, tables = r.get("host"), (r.get("host_parts") or {}).get("tables") or 0
        if r.get("state") in ("yes", "tight", "ram") and need is not None and need > room:
            if tables and need - tables <= room:
                r = {**r, "host": need - tables, "host_parts": {**r["host_parts"], "tables": 0},
                     "tables_in_files": (r.get("tables_in_files") or 0) + tables}
            else:
                r = {**r, "state": "no", "tokens": None,
                     "note": f"needs {need / 2**30:.0f} GiB of host memory, {ram_available / 2**30:.0f} GiB is free"}
        out.append(r)
    return out


def build_catalog_rows(revisions: dict) -> dict:
    """The content of CATALOG_ROWS: catalog_rows of each recommended build for the GPUs of CATALOG_CLASSES on 8 GPUs
    (free host memory unknown), and revisions ({build key: Hub sha}) as given."""
    return {"classes": {str(b): {r["key"]: catalog_rows(r, b, 8) for r in RECOMMENDED} for b in CATALOG_CLASSES},
            "revisions": revisions}


def recommended(found: list["ModelInfo"], gguf_dir: Path | None, gpu_bytes: int = 0,
                gpu_count: int = 0, ram_available: int = 0, refreshed: dict | None = None) -> list[dict]:
    """RECOMMENDED, RECOMMENDED_DRAFTERS and RECOMMENDED_ADAPTERS with what this machine has: installed (a folder of the
    scan, found by its Hugging Face cache folder or, for a GGUF variant, the folder that Downloads makes in gguf_dir or
    a folder of the scan whose GGUF_SOURCE names the variant; for an adapter, its file in the cache), its path and
    whether seventy can serve it; for a build that is not installed, rows: its GPU columns from the shipped facts
    (catalog_rows; None without facts) and host: its host-memory column (planner.host_fit of the rows against
    ram_available); for an installed build that seventy cannot serve, rows that say why (count_rows). GGUF entries of an
    architecture that seventy does not read (gguf_arch not in gguf.ARCHITECTURES) are left out. The rows of a build
    that is not installed are the refreshed rows (refreshed: {build key: rows}, the Refresh of the Settings page),
    else catalog_fit_rows, against the free host memory (rows_for_ram)."""
    from ..gguf import ARCHITECTURES
    from .planner import host_fit

    out = []
    for r in RECOMMENDED_ADAPTERS:
        path = installed_adapter(r["repo"])
        out.append({**r, "drafter": False, "adapter": True, "installed": path is not None, "path": path,
                    "ok": path is not None, "rows": None})
    for r in RECOMMENDED + RECOMMENDED_DRAFTERS:
        if r.get("gguf_arch") and r["gguf_arch"] not in ARCHITECTURES:
            continue
        org, name = r["repo"].split("/")
        if r["variant"]:
            want = str((gguf_dir / f"{name}-{r['variant']}").resolve()) if gguf_dir else None
            hit = next((m for m in found if want and str(Path(m.path).resolve()) == want), None)
            hit = hit or next((m for m in found if gguf_source(Path(m.path)) == (r["repo"], r["variant"])), None)
        else:
            hit = next((m for m in found if f"models--{org}--{name}" in m.path), None)
        if r in RECOMMENDED_DRAFTERS or (hit is not None and hit.ok):
            rows = None
        elif hit is not None:
            rows = count_rows(None, [], 0, hit.reasons or ["seventy cannot serve this model"], gpu_count)
        else:
            mine = (refreshed or {}).get(r["key"])
            rows = [dict(x) for x in mine[:gpu_count]] if mine else catalog_fit_rows(r, gpu_bytes, gpu_count) \
                if gpu_bytes and gpu_count else None
            rows = rows_for_ram(rows, ram_available)
        out.append({**r, "drafter": r in RECOMMENDED_DRAFTERS, "adapter": False, "installed": hit is not None,
                    "path": hit.path if hit else None, "ok": bool(hit and hit.ok), "rows": rows,
                    "host": host_fit(rows, ram_available) if rows else None})
    return out


def _name(p: Path) -> str:
    parts = p.parts
    for i, part in enumerate(parts):
        if part.startswith("models--"):
            return part[len("models--"):].replace("--", "/")
    return p.name


def is_checkpoint(p: Path) -> bool:
    """Whether a folder holds a configuration that the model check reads: config.json, or one that a model family
    reads from a folder without it (families.folder_config)."""
    if (p / "config.json").is_file():
        return True
    try:
        return p.is_dir() and families.folder_config(p) is not None
    except (OSError, ValueError):
        return False


def scan(extra_dirs: list[str] = (), gpu_bytes: int = 0, gpu_count: int = 0) -> list[ModelInfo]:
    """Every checkpoint folder in the Hugging Face cache and in extra_dirs (and their subfolders, one level), checked
    with this machine's smallest GPU and GPU count (check), and every GGUF LoRA adapter file (lora_ggufs) of the newest
    snapshot of each cache repository and of those folders (lora_gguf_info). A cache repository that is a part of model folders
    (part_of: a GGUF build's base model files) is not a model of the scan: the parts of each model folder are in its
    ModelInfo.parts. Each drafter's details["targets"] lists the targets of the scan that it fits
    (memory.drafter_problems, the rule of the engine)."""
    folders: list[Path] = []
    adapters: list[Path] = []
    cache = hub_cache()
    links = folder_links(extra_dirs)
    if cache.is_dir():
        for repo in sorted(cache.glob("models--*")):
            snaps = sorted((s for s in (repo / "snapshots").glob("*") if s.is_dir()), key=lambda s: s.stat().st_mtime)
            adapters += lora_ggufs(snaps[-1]) if snaps else []
            if part_of(repo, links):
                continue
            snap = cache_snapshot(repo)
            folders += [snap] if snap is not None else []
    for d in extra_dirs:
        base = Path(d).expanduser()
        if is_checkpoint(base) or is_lora_folder(base):
            folders.append(base)
        elif base.is_dir():
            subs = [c for c in sorted(base.iterdir()) if c.is_dir()]
            folders += [c for c in subs if is_checkpoint(c) or is_lora_folder(c)]
            adapters += lora_ggufs(base) + [f for c in subs for f in lora_ggufs(c)]
    seen, out, configs = set(), [], {}
    for f in folders:
        key = str(f.resolve())
        if key not in seen:
            seen.add(key)
            info, cfg = _check(f, gpu_bytes, gpu_count)
            out.append(info)
            if cfg is not None and info.ok:
                configs[info.path] = cfg
    for f in adapters:
        if str(f.resolve()) not in seen:
            seen.add(str(f.resolve()))
            out.append(lora_gguf_info(f))
    parts = _folder_parts(cache, links) if links else {}
    for m in out:
        m.parts = parts.get(str(Path(m.path).resolve()), [])
    for d in out:
        if d.kind == "drafter" and d.ok:
            d.details["targets"] = [path for path, cfg in configs.items() if not drafter_problems(cfg, d.path)]
        elif d.kind == "lora" and d.ok:
            d.details["targets"] = [path for path, cfg in configs.items() if not lora_misfit(cfg, path, d.path)]
    for m in out:
        if m.kind == "target" and m.details:
            m.details["default_drafter"] = default_drafter(m, out)
    return out


def default_drafter(target: ModelInfo, found: list[ModelInfo]) -> str | None:
    """The drafter that the Start page picks for a target of the scan: "mtp" (its own MTP layer or MTP drafter
    file), the path of a drafter of the scan, or None. The first method of the target's drafter_order that the
    target has or that a drafter fits (details["targets"]) is the default; a drafter whose RECOMMENDED_DRAFTERS entry
    has default_with is the default only for the models that it names. Else the first drafter that fits."""
    details = target.details or {}
    drafters = [d for d in found if d.kind == "drafter" and d.ok and target.path in (d.details.get("targets") or ())]

    def pairs(d: ModelInfo) -> bool:
        names = d.details.get("default_with")
        return not names or any(r == target.name or ("/" not in target.name and r.split("/")[-1] == target.name)
                                for r in names)

    for method in details.get("drafter_order") or DEFAULT_DRAFTER_ORDER:
        if method == "MTP":
            if details.get("mtp"):
                return "mtp"
            continue
        hit = next((d for d in drafters if pairs(d) and d.details.get("method") == method), None)
        if hit is not None:
            return hit.path
    return drafters[0].path if drafters else None


def count_rows(tokens: dict[str, int] | None, split_ok, longest: int, reasons: list[str], gpu_count: int,
               unknown: str | None = None, source: str = "estimate") -> list[dict]:
    """The rows of planner.count_plans for a build that is not on this machine, for 1 to gpu_count GPUs (at most 8),
    from its KV cache tokens per GPU count (tokens, keys "1", "2" and so on): the one row rule of the Models page's
    estimates (catalog_rows, the Hub check, remote_counts; the page shows the rows as the server gives them). Each
    count is "no" with the first of reasons (why seventy cannot serve the build), "split" (not in split_ok, the GPU
    counts that the code splits the model over), "unknown" with the reason unknown (the GPU bytes are not known
    before Download reads the files' headers), "no" below 1024 tokens, "tight" below longest (one request at the
    full context) or "yes"."""
    rows = []
    for n in range(1, min(8, gpu_count) + 1):
        row = {"gpus": n, "tokens": None, "max_len": longest or None, "source": source, "offload": 0.0}
        got = (tokens or {}).get(str(n))
        if reasons:
            row.update(state="no", note=reasons[0])
        elif split_ok and n not in split_ok:
            row.update(state="split", note=f"the model does not split over {n} GPUs")
        elif unknown:
            row.update(state="unknown", note=unknown)
        elif got is None or got < 1024:
            row.update(state="no", note="the weights leave no room for conversations")
        elif longest and got < longest:
            row.update(state="tight", tokens=got,
                       note=f"less than one request at the full context ({longest:,} tokens)")
        else:
            row.update(state="yes", tokens=got)
        rows.append(row)
    return rows


def remote_counts(info: ModelInfo, variant: str | None, gpu_count: int) -> list[dict]:
    """The rows of a Hub check (info; variant: the GGUF variant) by count_rows: its rows when the check gave them
    (details["rows"], a variant's "rows"), else from its fit_tokens."""
    d = info.details or {}
    tokens, reasons, rows = d.get("fit_tokens"), list(info.reasons), d.get("rows")
    if info.kind == "gguf":
        v = next((x for x in d.get("variants") or () if x["name"] == variant), None)
        if v is None:
            reasons = [f"the repository has no variant {variant}"]
        else:
            tokens, reasons, rows = v.get("fit_tokens"), reasons + v["reasons"], v.get("rows")
    elif not info.ok and not reasons:
        reasons = ["seventy cannot serve this repository"]
    if rows is not None and not reasons:
        return [r for r in rows if r["gpus"] <= gpu_count]
    return count_rows(tokens, d.get("gpu_counts") or [], d.get("max_context") or 0, reasons, gpu_count)


SYSTEM_TREES = ("/bin", "/boot", "/dev", "/etc", "/lib", "/lib32", "/lib64", "/libx32", "/proc", "/sbin", "/sys",
                "/usr")
"""System folders that cannot be added on the Models page, with every folder in them."""
SYSTEM_FOLDERS = ("/", "/home", "/media", "/mnt", "/opt", "/root", "/run", "/run/media", "/snap", "/srv", "/tmp",
                  "/var", "/var/lib", "/var/tmp")
"""Folders that cannot be added on the Models page themselves (the folders in them can)."""


def folder_refusal(path: str | Path) -> str | None:
    """Why the folder at path cannot be an added folder of the Models page, or None: the root folder, the user's home
    folder or a folder above it, SYSTEM_FOLDERS, or a folder in SYSTEM_TREES. The panel deletes model folders in
    an added folder, so an added folder must hold models only."""
    p = Path(os.path.realpath(Path(path).expanduser()))
    home = Path(os.path.realpath(Path.home()))
    if p == Path("/"):
        return "the root folder holds the whole system; add the folder that holds your models"
    if p == home or p in home.parents:
        return "this is your home folder or a folder above it; add the folder that holds your models"
    if str(p) in SYSTEM_FOLDERS or any(p == Path(t) or Path(t) in p.parents for t in SYSTEM_TREES):
        return "this is a system folder; add the folder that holds your models"
    return None


def checked_model_dirs(new: object, old: list[str]) -> list[str]:
    """The added folders of the Models page after a change to new (the list that POST /api/prefs gives), with the
    saved list old. Raises ValueError with the reason when new is not a list of paths, when folder_refusal refuses a
    folder, or when a folder that old does not have is not the full path of an existing folder (a saved folder on a
    disk that is not mounted now keeps its place)."""
    if not isinstance(new, list) or len(new) > 64 or not all(isinstance(d, str) for d in new):
        raise ValueError("model_dirs is a list of at most 64 folder paths")
    out: list[str] = []
    for raw in new:
        d = raw.strip()
        if d in out:
            continue
        p = Path(d).expanduser()
        if d not in old and (not d or not p.is_absolute()):
            raise ValueError(f"{d or 'an empty path'}: give the full path of the folder, from /")
        if d not in old and not p.is_dir():
            raise ValueError(f"{d}: there is no folder at this path on this machine")
        why = folder_refusal(p)
        if why:
            raise ValueError(f"{d}: {why}")
        out.append(d)
    return out


def check_folder(path: str, gpu_bytes: int = 0, gpu_count: int = 0, added: list[str] = (), found=(),
                 plans=None) -> dict:
    """What Add on the Models page would bring from a folder, before it is added: the folder itself when it holds a
    checkpoint, else its subfolders that do (one level, as scan reads them), each with its check. state: "ok" (at
    least one model or drafter that seventy can serve), "problems" (checkpoints, none that seventy can serve),
    "empty" (no checkpoint), "missing", "file" (a file, not a folder), "denied" (no permission to read), "system"
    (folder_refusal: a folder that cannot be added) or "added" (the folder or a folder above it is already in added,
    or it is in the Hugging Face cache). reasons: why, in plain words. Each model that seventy can serve has
    details["default_drafter"] (default_drafter among the folder's drafters and found, the scan's models) and, with
    plans (plans(path, draft_model): planner.count_plans with this machine's GPUs), details["rows"]: the GPU columns
    that the Installed tab shows once the folder is added."""
    raw = str(path or "").strip()
    out = {"path": raw, "state": "missing", "models": [], "reasons": []}
    if not raw:
        out["reasons"].append("type the path of a folder")
        return out
    p = Path(raw).expanduser()
    if not p.is_absolute():
        out["reasons"].append("give the full path of the folder, from /")
        return out
    out["path"] = str(p)
    try:
        exists, is_dir = p.exists(), p.is_dir()
    except OSError as e:
        out.update(state="denied", reasons=[f"the folder cannot be read: {e.strerror or e}"])
        return out
    if not exists:
        out["reasons"].append("there is no folder at this path on this machine")
        return out
    if not is_dir:
        out["state"] = "file"
        out["reasons"].append("this is a file; give the folder that holds the model" + (
            " (seventy reads GGUF files from a folder with the base model's config.json and tokenizer: download "
            "GGUF repositories from Find and import)" if p.suffix.lower() == ".gguf" else ""))
        return out
    if not os.access(p, os.R_OK | os.X_OK):
        out.update(state="denied", reasons=["the panel has no permission to read this folder"])
        return out
    refused = folder_refusal(p)
    if refused:
        out.update(state="system", reasons=[refused])
        return out
    resolved = p.resolve()
    cache = hub_cache().resolve()
    above = [d for d in added if resolved == Path(d).expanduser().resolve()
             or Path(d).expanduser().resolve() in resolved.parents]
    if above or resolved == cache or cache in resolved.parents:
        out["state"] = "added"
        out["reasons"].append("the Models page lists this folder already (" + (
            f"it is in {above[0]}" if above and Path(above[0]).expanduser().resolve() != resolved else
            "it was added before" if above else "the Hugging Face cache") + ")")
    try:
        folders = [p] if is_checkpoint(p) else [c for c in sorted(p.iterdir()) if c.is_dir() and is_checkpoint(c)]
    except OSError as e:
        out.update(state="denied", reasons=[f"the folder cannot be read: {e.strerror or e}"])
        return out
    checks, configs = [], {}
    for f in folders:
        info, cfg = _check(f, gpu_bytes, gpu_count)
        checks.append(info)
        if cfg is not None and info.ok:
            configs[info.path] = cfg
    for c in checks:
        if c.kind == "drafter" and c.ok:
            c.details["targets"] = [t for t, cfg in configs.items() if not drafter_problems(cfg, c.path)]
    others = [ModelInfo(d.path, d.name, d.kind, d.ok, d.size, d.reasons, {
        **d.details, "targets": list(d.details.get("targets") or ()) + [
            t for t, cfg in configs.items() if not drafter_problems(cfg, d.path)]})
        for d in found if d.kind == "drafter" and d.ok and d.details]
    for c in checks:
        if c.path in configs:
            c.details["default_drafter"] = default_drafter(c, checks + others)
            if plans is not None:
                c.details["rows"] = plans(c.path, c.details["default_drafter"])
    out["models"] = [vars(c) for c in checks]
    if out["state"] == "added":
        return out
    if not checks:
        ggufs = next(p.glob("*.gguf"), None) or next(p.glob("*/*.gguf"), None)
        out["state"] = "empty"
        out["reasons"].append(
            "the folder holds GGUF files but no config.json: seventy reads GGUF files from a folder with the base "
            "model's config.json and tokenizer (download GGUF repositories from Find and import)" if ggufs else
            "no model in this folder or its subfolders: a model folder holds config.json (or Mistral's params.json) "
            "and its weights")
    elif not any(c.ok for c in checks):
        out["state"] = "problems"
        out["reasons"].append("seventy cannot serve the models in this folder (see each model)")
    else:
        out["state"] = "ok"
    return out


@dataclass
class Download:
    id: str
    repo: str
    revision: str | None
    endpoint: str | None
    state: str = "queued"
    total: int = 0
    done: int = 0
    path: str | None = None
    error: str | None = None
    started: float = field(default_factory=time.time)
    gguf: dict | None = None
    after: str | None = None
    """The id of the download of the same repository that this one waits for while it is queued, or None."""
    progress_error: str | None = None
    """Why the progress (done) cannot be read from the Hugging Face cache, or None."""
    file: str | None = None
    """The file of a GGUF LoRA adapter download (Downloads.start lora_file), or None."""
    update: dict | None = None
    """For the update of an installed model (Downloads.start_update): {"path": the model folder before the update,
    "files", "bytes": the files to fetch, then "fetched", "removed": old files that left the cache, "kept": why the
    old revision stays (or None)}; the folder after the update is path."""

    def to_dict(self) -> dict:
        return asdict(self)


GGUF_SOURCE = ".seventy-source"
"""File in a GGUF model folder made by the panel: the repository and the variant of its links."""


def gguf_source(folder: Path) -> tuple[str, str] | None:
    """(repository, variant) of a GGUF model folder that the panel made (its GGUF_SOURCE file), else None."""
    try:
        lines = (folder / GGUF_SOURCE).read_text().split("\n")
    except OSError:
        return None
    return (lines[0], lines[1]) if len(lines) > 1 and lines[0] and lines[1] else None


def gguf_folder(gguf_dir: Path, repo: str, variant: str) -> Path:
    """The model folder that a GGUF download of repo's variant makes in gguf_dir: NAME-VARIANT, or OWNER-NAME-VARIANT
    when NAME-VARIANT already holds the same variant of another owner's repository of the same name."""
    owner, name = repo.split("/")
    v = variant.replace("/", "-")
    plain = gguf_dir / f"{name}-{v}"
    src = plain / GGUF_SOURCE
    if src.is_file() and src.read_text().split("\n")[0] != repo:
        return gguf_dir / f"{owner}-{name}-{v}"
    return plain


def gguf_fetch(repo: str, g: dict, revision: str | None = None, endpoint: str | None = None,
               token: str | None = None) -> dict[str, Path]:
    """The files of the model folder of a GGUF variant, downloaded into the Hugging Face cache when it does not hold
    them: {name in the folder: cached file}. g: {"variant": name, "files": [repository paths], "base": the base
    model repository, "mtp" and "mmproj": {"repo", "file"} or None (an MTP or drafter file, a vision projector
    file), "table": {"file", "as"} or None (the n-gram table that is the last file of the variant's split model,
    gguf_variant_tables: linked under the name "as")}. The base model gives the files of GGUF_BASE_FILES that it
    has."""
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    api = HfApi(endpoint=endpoint or None, token=token or None)
    base_files = [s.rfilename for s in api.model_info(g["base"]).siblings if s.rfilename in GGUF_BASE_FILES]
    table = g.get("table")
    snap = Path(snapshot_download(repo, revision=revision, endpoint=endpoint or None, token=token or None,
                                  allow_patterns=list(g["files"]) + ([table["file"]] if table else [])))
    links = {Path(f).name: snap / f for f in g["files"]}
    if table:
        links[table["as"]] = snap / table["file"]
    for f in base_files:
        links[f] = Path(hf_hub_download(g["base"], f, endpoint=endpoint or None, token=token or None))
    for x in (g.get("mtp"), g.get("mmproj")):
        if x:
            links[Path(x["file"]).name] = Path(hf_hub_download(x["repo"], x["file"], endpoint=endpoint or None,
                                                               token=token or None))
    return links


def gguf_link(gguf_dir: Path, repo: str, variant: str, links: dict[str, Path]) -> Path:
    """Make (or update) the model folder of repo's GGUF variant in gguf_dir (gguf_folder): its GGUF_SOURCE file and a
    link to each file of links (gguf_fetch). Returns the folder."""
    folder = gguf_folder(gguf_dir, repo, variant)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / GGUF_SOURCE).write_text(f"{repo}\n{variant}\n")
    for name, target in links.items():
        link = folder / name
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(target.resolve())
    return folder


class Downloads:
    """Hub downloads in background threads, one at a time per repository: a download of a repository that another
    download of it is queued for or runs (another GGUF variant, for example) waits in state "queued" and starts when
    that one ends, so that the progress of each counts its own files. A GGUF variant becomes a folder of links in
    gguf_dir: its files, the base model's configuration and tokenizer files, and an MTP file."""

    def __init__(self, gguf_dir: Path | None = None):
        self.items: dict[str, Download] = {}
        self.ended: dict[str, threading.Event] = {}
        self.lock = threading.Lock()
        self.gguf_dir = gguf_dir
        self.moved = None
        """Called with (old folder, new folder) when an update moves a model to a new snapshot folder."""
        self.blocked = None
        """Called with a model folder when its update starts and before the folder changes: why it must not change
        now (the panel's engine that starts with it), or None (updates.fetch's blocked)."""

    def start(self, repo: str, revision: str | None = None, endpoint: str | None = None,
              token: str | None = None, gguf: dict | None = None, adapter: bool = False,
              lora: bool = False, lora_file: str | None = None) -> Download:
        """Start (or queue) a download. The same download (repository and GGUF variant or adapter file) while it is
        queued or runs is the one returned; adapter: a loop adapter repository; only its adapter file and the JSON
        file beside it (config.loop_adapter_choice); lora: a LoRA adapter repository; only its PEFT pair
        (hub.LORA_FILES), or with lora_file only that GGUF LoRA file."""
        repo = repo.strip()
        if repo.count("/") != 1 or any(c.isspace() for c in repo):
            raise ValueError("a repository id looks like owner/name")
        variant = gguf.get("variant") if gguf else None
        with self.lock:
            busy = [d for d in sorted(self.items.values(), key=lambda x: x.started)
                    if d.repo == repo and d.state in ("queued", "running")]
            for d in busy:
                if (d.gguf or {}).get("variant") == variant and d.file == lora_file:
                    return d
            d = Download(uuid.uuid4().hex[:10], repo, revision, endpoint, gguf=gguf,
                         after=busy[-1].id if busy else None, file=lora_file)
            self.items[d.id] = d
            self.ended[d.id] = threading.Event()
        target = self._run_gguf if gguf else self._run
        args = (d, token, adapter, lora) if not gguf else (d, token)
        threading.Thread(target=self._in_turn, args=(d, target, args), daemon=True, name=f"download-{repo}").start()
        return d

    def start_update(self, path: str, result: dict, endpoint: str | None = None, token: str | None = None,
                     link_dirs=()) -> Download:
        """Start (or queue) the update of the installed model at path: updates.fetch of result (an updates.check of
        path), in turn with the other downloads of its first repository that changed. The update of the same folder
        while it is queued or runs is the one returned. link_dirs: updates.fetch's."""
        repos = [r["repo"] for r in result["repos"] if r["changed"] or r["added"]]
        if not repos:
            raise ValueError("the model has no changed file to fetch")
        with self.lock:
            for d in self.items.values():
                if d.update and d.update["path"] == path and d.state in ("queued", "running"):
                    return d
            busy = [d for d in sorted(self.items.values(), key=lambda x: x.started)
                    if d.repo == repos[0] and d.state in ("queued", "running")]
            d = Download(uuid.uuid4().hex[:10], repos[0], None, endpoint, after=busy[-1].id if busy else None,
                         update={"path": path, "files": result["files"], "bytes": result["bytes"]})
            self.items[d.id] = d
            self.ended[d.id] = threading.Event()
        threading.Thread(target=self._in_turn, args=(d, self._run_update, (d, token, result, list(link_dirs))),
                         daemon=True, name=f"update-{repos[0]}").start()
        return d

    def _run_update(self, d: Download, token: str | None, result: dict, link_dirs: list) -> None:
        """updates.fetch of an update download (with the in-use guard and self.blocked); then self.moved when the
        model has a new folder, before the state reads "done" (a client that sees done finds the saved settings
        moved). The progress is the size of the files in the staging folders."""
        from . import updates

        d.state = "running"
        try:
            d.total = result["bytes"]
            repos = [r["repo"] for r in result["repos"] if r["changed"] or r["added"]]
            stop = threading.Event()
            staging = [updates.stage_dir(hub_cache(), r) for r in repos]
            watcher = threading.Thread(target=self._watch, args=(d, stop, None, staging), daemon=True)
            watcher.start()
            path = d.update["path"]
            blocked = (lambda: self.blocked(path)) if self.blocked is not None else None
            try:
                out = updates.fetch(path, result, d.endpoint, token, link_dirs, blocked=blocked)
            finally:
                stop.set()
            d.path = out["path"]
            d.update.update(fetched=len(out["fetched"]), removed=len(out["removed"]), kept=out["kept"])
            if self.moved is not None and out["path"] != d.update["path"]:
                self.moved(d.update["path"], out["path"])
            d.done = d.total
            d.state = "done"
        except Exception as e:
            d.state, d.error = "failed", f"{type(e).__name__}: {e}"

    def _in_turn(self, d: Download, target, args: tuple) -> None:
        """Run target(*args) for d once the download that d waits for (d.after) has ended, then mark d as ended."""
        try:
            if d.after is not None:
                self.ended[d.after].wait()
            target(*args)
        finally:
            self.ended[d.id].set()

    def _run_gguf(self, d: Download, token: str | None) -> None:
        """gguf: {"variant": name, "files": [repo paths], "base": base model repo, "mtp" and "mmproj": {"repo", "file"}
        or None (an MTP file, a vision projector file), "table": {"file", "as"} or None (gguf_fetch)}."""
        from huggingface_hub import HfApi

        d.state = "running"
        g = d.gguf
        try:
            api = HfApi(endpoint=d.endpoint or None, token=token or None)
            sizes = {s.rfilename: s.size or 0 for s in api.model_info(d.repo, revision=d.revision,
                                                                      files_metadata=True).siblings}
            d.total = sum(sizes.get(f, 0) for f in g["files"] + ([g["table"]["file"]] if g.get("table") else []))
            extra = [x for x in (g.get("mtp"), g.get("mmproj")) if x]
            for x in extra:
                d.total += next((s.size or 0 for s in api.model_info(x["repo"], files_metadata=True).siblings
                                 if s.rfilename == x["file"]), 0)
            repos = [d.repo, g["base"]] + [x["repo"] for x in extra]
            stop = threading.Event()
            watcher = threading.Thread(target=self._watch, args=(d, stop, repos), daemon=True)
            watcher.start()
            try:
                links = gguf_fetch(d.repo, g, d.revision, d.endpoint, token)
            finally:
                stop.set()
            d.path = str(gguf_link(self.gguf_dir, d.repo, g["variant"], links))
            d.done = d.total
            d.state = "done"
        except Exception as e:
            d.state, d.error = "failed", f"{type(e).__name__}: {e}"

    def _run(self, d: Download, token: str | None, adapter: bool = False, lora: bool = False) -> None:
        """A repository download into the Hugging Face cache: every file, except the GGUF files of a mixed
        repository (is_mixed_files: its safetensors model); adapter: the loop adapter file and its JSON file; lora:
        the PEFT pair of a LoRA adapter (an adapter repository can also hold large merged models), or d.file, a
        GGUF LoRA file of the repository (hub.lora_gguf_files)."""
        from huggingface_hub import HfApi, snapshot_download

        from ..config import loop_adapter_choice
        from ..hub import LORA_FILES, lora_gguf_files

        d.state = "running"
        try:
            api = HfApi(endpoint=d.endpoint or None, token=token or None)
            info = api.model_info(d.repo, revision=d.revision, files_metadata=True)
            names = [s.rfilename for s in info.siblings or []]
            files = [f for f in names if not f.endswith(".gguf")] if is_mixed_files(names) else None
            if adapter:
                files = loop_adapter_choice(names)
                if files is None:
                    raise ValueError(f"{d.repo} has no loop adapter file with its JSON file")
                files = list(files)
            if lora and d.file:
                if d.file not in lora_gguf_files(names):
                    raise ValueError(f"{d.repo} has no GGUF LoRA file {d.file}")
                files = [d.file]
            elif lora:
                if not is_lora_files(names):
                    raise ValueError(f"{d.repo} has no LoRA adapter ({' and '.join(LORA_FILES)} without config.json)")
                files = list(LORA_FILES)
            d.total = sum(s.size or 0 for s in info.siblings or [] if files is None or s.rfilename in files)
            stop = threading.Event()
            watcher = threading.Thread(target=self._watch, args=(d, stop), daemon=True)
            watcher.start()
            try:
                d.path = snapshot_download(d.repo, revision=d.revision, endpoint=d.endpoint or None,
                                           token=token or None, allow_patterns=files)
            finally:
                stop.set()
            d.done = d.total
            d.state = "done"
        except Exception as e:
            d.state, d.error = "failed", f"{type(e).__name__}: {e}"

    @staticmethod
    def _watch(d: Download, stop: threading.Event, repos: list[str] | None = None,
               staging: list[Path] | None = None) -> None:
        """Set d.done each second until stop: the bytes in the blobs folders of the repositories (repos, else d.repo;
        less those at the start when repos are given), or the bytes of the files in the staging folders of an
        update."""
        dirs = staging or [hub_cache() / ("models--" + r.replace("/", "--")) / "blobs" for r in (repos or [d.repo])]
        start = None
        while not stop.wait(1.0):
            total = 0
            for blobs in dirs:
                try:
                    for f in (blobs.rglob("*") if staging else blobs.glob("*")) if blobs.is_dir() else ():
                        try:
                            total += f.stat().st_size if f.is_file() and not f.is_symlink() else 0
                        except FileNotFoundError:
                            continue
                except OSError as e:
                    d.progress_error = f"the progress cannot be read ({e})"
            if repos:
                start = total if start is None else start
                total -= start
            d.done = max(0, min(total, d.total) if d.total else total)

    def list(self) -> list[dict]:
        with self.lock:
            return [d.to_dict() for d in sorted(self.items.values(), key=lambda x: -x.started)]
