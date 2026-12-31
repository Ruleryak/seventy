"""A tensor-parallel worker: holds one shard of the model and its caches on one GPU, and runs the steps that
rank 0 sends. All ranks run every step together, because the model's collectives need every rank."""

from __future__ import annotations

import faulthandler
import os
import pickle
import signal
import sys
import traceback
from pathlib import Path

import torch

from ..checkpoint import Checkpoint
from .. import fallbacks, families, memory, upload
from ..config import load_config
from ..expert_profiles import builtin_profile, load_profile
from ..model import moe
from ..ops import cpu_experts, kernels
from ..parallel import Parallel
from . import distributed
from .cache import ModelCache
from .graphs import DecodeGraphs
from .runner import ModelRunner


def load_shard(model_path: str, rank: int, size: int, device, dtype, layers=None, yarn_factor: float | None = None,
               expert_offload: float = 0.0, expert_profile: str | None = None, vision: bool = True,
               loop: tuple[str, int] | None = None, expert_compute: str | None = None, vision_precision: str = "fp16",
               expert_disk: float = 0.0, ngram_mode: str | None = None):
    """This rank's shard of the model, with the peer-to-peer all-reduce when the start check passes on every rank
    (peer_check, before the model loads).
    expert_offload: the share of each rank's routed experts kept in pinned host memory (moe.EXPERT_OFFLOAD),
    the most used first in GPU memory by expert_profile (a file of moe.save_profile; the ranks count the experts'
    use for it) or by the built-in profile of the model, else by index. vision=False: no vision tower (text only;
    its memory goes to the KV cache); vision_precision: the tower's (Family.vision_precisions). loop: (loop adapter,
    passes) for recurrent depth (config.loop_spec).
    expert_compute: "cpu" computes the experts in host memory on the CPU in decode steps, "gpu" reads them over PCIe
    (ops.cpu_experts.COMPUTE; None keeps SEVENTY_EXPERT_COMPUTE). expert_disk: the share of the offloaded experts
    that stays in the model files (moe.EXPERT_DISK, the expert disk tier). ngram_mode: the n-gram table mode of the
    start (qwen4_exp.NGRAM_MODE, from the engine's start check; None: the model chooses it when it loads the table).
    With tensor parallel, it ends with a first NCCL all-reduce (in the row-invariant mode also an all_to_all:
    parallel.ordered_all_reduce): NCCL then makes its communicator and its peer connections (and their buffers in GPU
    memory: the all_to_all's take 48, 96 and 144 MiB on each of 2, 3 and 4 V100s) before the caller measures the
    memory that is left for the KV cache. Ranks that may split a KV head's tokens (memory.kv_split) without the
    peer-to-peer merge also get an NCCL group per KV head."""
    cfg = load_config(Path(model_path), yarn_factor=yarn_factor, loop=loop)
    moe.EXPERT_OFFLOAD = expert_offload
    moe.EXPERT_DISK = expert_disk
    moe.DISK_TIERS = {}
    from ..model import qwen4_exp

    qwen4_exp.NGRAM_MODE = ngram_mode
    if expert_compute is not None:
        cpu_experts.COMPUTE = expert_compute
    moe.EXPERT_POOL = memory.expert_pool(cfg)
    moe.EXPERT_COUNT = bool(expert_profile)
    moe.EXPERT_PROFILE = None
    if expert_offload > 0:
        moe.EXPERT_PROFILE = (load_profile(expert_profile, cfg.text) if expert_profile else None) or \
            builtin_profile(cfg.text)
    family = families.of(cfg)
    custom = peer_check(rank, size, device, cfg.text.hidden_size)
    with Checkpoint(Path(model_path)) as ckpt:
        model = family.text_model(cfg)(cfg, ckpt, device, dtype, par=Parallel(rank, size), layers=layers)
        model.vision = None
        if vision and cfg.vision is not None and torch.device(device).type == "cuda":
            model.vision = family.vision_tower(cfg, ckpt, device, Parallel(rank, size), vision_precision)
    if custom is not None:
        import dataclasses

        model.par = dataclasses.replace(model.par, custom=custom)
    if size > 1 and torch.device(device).type == "cuda":
        from ..split import kv_groups

        groups = kv_groups(cfg.text.num_heads, cfg.text.num_kv_heads, size) if family.can_split_kv(cfg) else None
        if (groups is not None and os.environ.get("SEVENTY_KV_SPLIT", "1") != "0"
                and (model.par.custom is None or len(groups[0]) > 2)):
            import dataclasses

            made = [torch.distributed.new_group(list(g)) for g in groups]
            mine = next(m for g, m in zip(groups, made) if rank in g)
            model.par = dataclasses.replace(model.par, kv_group=mine)
            torch.distributed.all_reduce(torch.zeros(1, device=device), group=mine)
        torch.distributed.all_reduce(torch.zeros(1, device=device))
        if kernels.ROW_INVARIANT:
            warm = torch.zeros(size, device=device)
            torch.distributed.all_to_all_single(torch.empty_like(warm), warm)
    return cfg, model


def peer_check(rank: int, size: int, device, dim: int):
    """The peer-to-peer all-reduce (allreduce.CustomAllReduce, its setup and start check on every rank) when the GPUs
    report peer access, before any NCCL collective: some hosts report peer access but drop or delay the peer writes,
    and NCCL's own peer-to-peer transfers would then wait forever too. When the check fails, NCCL runs without
    peer-to-peer transfers (NCCL_P2P_DISABLE=1, read when NCCL makes its communicator at the first collective), and
    rank 0 reports it (seventy.fallbacks). The check also runs with SEVENTY_CUSTOM_ALLREDUCE=0, which only keeps the
    kernels out of use. Returns the all-reduce for Parallel.custom, or None."""
    if size == 1 or torch.device(device).type != "cuda" or not distributed.peer_access(size):
        return None
    from .allreduce import CustomAllReduce

    custom = CustomAllReduce(rank, size, torch.device(device), dim=dim)
    if not custom.usable:
        return None
    return custom if os.environ.get("SEVENTY_CUSTOM_ALLREDUCE", "1") != "0" else None


def _watch_parent() -> None:
    """End this worker when rank 0's process is gone (it may be waiting in a collective that never completes)."""
    import threading
    import time

    parent = os.getppid()

    def watch():
        while True:
            time.sleep(1.0)
            if os.getppid() != parent:
                os._exit(71)

    threading.Thread(target=watch, daemon=True, name="parent-watch").start()


def worker_main(rank: int, size: int, port: int, backend: str, device_name: str, model_path: str, dtype_name: str,
                utilization: float, conn, layers=None, draft_path: str | None = None,
                yarn_factor: float | None = None, expert_offload: float = 0.0,
                expert_profile: str | None = None, vision: bool = True, loop: tuple[str, int] | None = None, *,
                vision_precision: str = "fp16", expert_compute: str | None = None, expert_disk: float = 0.0,
                memory_limit: int | None = None, ngram_mode: str | None = None,
                row_invariant: bool | None = None, exact_attention: bool = False, prompt_default: bool = False,
                lora_modules: tuple | None = None, lora_budget: int | None = None) -> None:
    """A tensor-parallel worker: rank of size, on device_name. utilization and memory_limit
    (--gpu-memory-utilization, --gpu-memory) set the memory cap of its GPU (distributed.memory_cap), which it holds
    from the start (distributed.hold_cap) and again before the KV cache and after the CUDA graphs (the "budget" and
    "cap" messages; "cap" also gives the memory that the pool keeps free while the engine serves). row_invariant:
    the row-invariant mode of rank 0 (kernels.ROW_INVARIANT, which an engine in the same process as its caller can
    get without SEVENTY_ROW_INVARIANT); every rank takes it, so the ranks run the same kernels and collectives (a
    rank without it skipped the start's all-to-all of load_shard, and rank 0 waited for it forever). None: the
    worker's own setting (SEVENTY_ROW_INVARIANT). exact_attention, prompt_default: kernels.EXACT_ATTENTION and
    kernels.PROMPT_DEFAULT of rank 0 (--exact-drafts).
    lora_modules: the LoRA adapters of the engine (EngineConfig), which every rank reads and places itself
    (seventy.lora_runtime.start) within lora_budget GPU bytes (its KV budget leaves out the budget's spare,
    LoraRuntime.spare)."""
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _watch_parent()
    distributed.share_cpus(size)
    model = drafter = cache = runner = graphs = lora = None
    failed = False
    try:
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        device = torch.device(device_name)
        if row_invariant is not None:
            kernels.ROW_INVARIANT = row_invariant
        kernels.EXACT_ATTENTION = exact_attention
        kernels.PROMPT_DEFAULT = prompt_default
        if expert_compute is not None:
            cpu_experts.COMPUTE = expert_compute
        if device.type == "cuda":
            torch.cuda.set_device(device)
            if cpu_experts.COMPUTE != "cpu":
                distributed.bind_numa(device, size)
        distributed.init(rank, size, port, backend)
        cap = distributed.memory_cap(device, utilization, memory_limit) if device.type == "cuda" else 0
        if device.type == "cuda":
            distributed.hold_cap(device, cap)
        dtype = getattr(torch, dtype_name)
        cfg, model = load_shard(model_path, rank, size, device, dtype, layers, yarn_factor=yarn_factor,
                                expert_offload=expert_offload, expert_profile=expert_profile, vision=vision, loop=loop,
                                vision_precision=vision_precision, expert_compute=expert_compute,
                                expert_disk=expert_disk, ngram_mode=ngram_mode)
        drafter = None
        if draft_path:
            from .engine import make_drafter

            drafter = make_drafter(draft_path, model_path, model, device, dtype, model.par)
        mtp = bool(draft_path) and draft_path.startswith("mtp:")
        if lora_modules is not None or lora_budget is not None:
            from .. import lora_runtime

            lora = lora_runtime.start(model, model_path, list(lora_modules or ()), cfg.text.hidden_size, device,
                                      lora_budget)
        upload.release()
        conn.send(("loaded", None))
        cache = runner = graphs = pool_profile = None
        base = pool_peak = 0
        while True:
            msg = pickle.loads(conn.recv_bytes())
            if msg[0] == "budget":
                if device.type == "cuda":
                    distributed.hold_cap(device, cap)
                spare = lora.spare() if lora is not None else 0
                conn.send(("budget", distributed.memory_budget(device, utilization, msg[1] + spare, memory_limit)
                           if device.type == "cuda" else (1 << 40, 1 << 40)))
                continue
            if msg[0] == "cap":
                if device.type == "cuda":
                    distributed.hold_cap(device, cap, msg[1])
                conn.send(("cap", (distributed.memory_in_use(device), distributed.start_peak(device, pool_peak),
                                   distributed.alloc_retries(device)) if device.type == "cuda" else (0, 0, 0)))
                continue
            if msg[0] == "fallbacks":
                conn.send(("fallbacks", fallbacks.taken()))
                continue
            if msg[0] in ("init", "free"):
                graphs = None
                if runner is not None:
                    runner.spec_graphs = None
                cache = runner = None
                if drafter is not None:
                    drafter.release_slots()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            if msg[0] == "free":
                conn.send(("ok", None))
                continue
            if msg[0] == "init":
                _, num_blocks, block_size, slots, kv_format, host, max_context = msg
                cache = ModelCache(cfg.text, num_blocks, block_size, slots, dtype, device, par=Parallel(rank, size),
                                   kv_dtype=torch.float16 if kv_format == "fp16" else torch.int8,
                                   kv_group=families.KV_GROUP if kv_format == "int8g32" else 0,
                                   extra_attention_layers=(cfg.text.num_layers,) if mtp else (),
                                   kv_split=memory.kv_split(cfg, size, block_size), max_context=max_context)
                if drafter is not None:
                    drafter.allocate(slots)
                    cache.slot_peers.append(drafter)
                if host[0]:
                    cache.allocate_host(*host)
                runner = ModelRunner(model, cache, device, (), drafter, lora)
                conn.send(("ok", None))
                continue
            if msg[0] == "profile_start":
                torch.cuda.synchronize(device)
                pool_peak = max(pool_peak, torch.cuda.max_memory_reserved(device))
                pool_profile = distributed.PoolProfile(device)
                pool_profile.start()
                continue
            if msg[0] == "profile":
                conn.send(("profile", pool_profile.result()))
                pool_profile = None
                continue
            if msg[0] == "peak_reset":
                torch.cuda.synchronize(device)
                pool_peak = max(pool_peak, torch.cuda.max_memory_reserved(device))
                if pool_profile is not None:
                    pool_profile.note()
                torch.cuda.reset_peak_memory_stats(device)
                base = torch.cuda.memory_allocated(device)
                continue
            if msg[0] == "peak":
                torch.cuda.synchronize(device)
                conn.send(("peak", torch.cuda.max_memory_allocated(device) - base))
                continue
            if msg[0] == "exit":
                graphs = None
                if runner is not None:
                    runner.spec_graphs = None
                if expert_profile:
                    torch.cuda.synchronize()
                    moe.save_profile(expert_profile, cfg.text, [layer.mlp for layer in model.layers])
                break
            if msg[0] == "step":
                runner.run_payload(*msg[1:])
            elif msg[0] == "verify":
                runner.verify_payload(*msg[1:])
            elif msg[0] == "accept":
                runner.accept(*msg[1:])
            elif msg[0] == "context":
                runner.context(*msg[1:], send=False)
            elif msg[0] == "draft":
                runner.draft(msg[1], msg[2], msg[3], [0.0] * len(msg[1]), [None] * len(msg[1]))
            elif msg[0] == "mtp_prefill":
                runner.mtp_prefill(msg[1], send=False)
            elif msg[0] == "mtp_first":
                runner.mtp_first(*msg[1:], send=False)
            elif msg[0] == "mtp_verify":
                runner.mtp_verify(*msg[1:], send=False)
            elif msg[0] == "decode":
                graphs.run(*msg[1:])
            elif msg[0] == "lora_ops":
                runner.apply_lora(msg[1])
            elif msg[0] == "lora_load":
                from .. import lora as lora_io
                from .. import lora_runtime

                try:
                    lora_runtime.load(lora, msg[3], msg[1], msg[2])
                    conn.send(("lora_loaded", None))
                except (lora_io.AdapterRefused, OSError, ValueError, RuntimeError) as e:
                    conn.send(("lora_refused", str(e)))
            elif msg[0] == "lora_unload":
                lora.remove(msg[1])
            elif msg[0] == "lora_room":
                lora.plan_room(*msg[1:])
            elif msg[0] == "capture_lora":
                if graphs is not None:
                    graphs.capture_lora()
                if runner.spec_graphs is not None:
                    runner.spec_graphs.capture_lora()
                conn.send(("captured", None))
            elif msg[0] == "copy":
                cache.apply(msg[1])
            elif msg[0] == "encode_bcast":
                runner.encode_broadcast(*msg[1:])
            elif msg[0] == "release":
                runner.release_local(msg[1])
            elif msg[0] == "spec":
                runner.spec_graphs.run_packed(*msg[1])
            elif msg[0] == "capture_spec":
                from .spec_graphs import SpecGraphs

                runner.spec_graphs = SpecGraphs(model, drafter, cache, device, msg[1], tuple(msg[2]), tuple(msg[3]),
                                                msg[4], lora)
                runner.spec_graphs.capture()
                conn.send(("captured", None))
            elif msg[0] == "capture":
                graphs = DecodeGraphs(model, cache, device, msg[1], tuple(msg[2]), lora)
                graphs.capture()
                conn.send(("captured", None))
    except Exception as e:
        first = distributed.failure_reason()
        distributed.fail(f"{type(e).__name__}: {e}")
        text = f"stopped because {first}" if first is not None else traceback.format_exc()
        if first is None:
            print(text, file=sys.stderr, flush=True)
            failed = True
        try:
            conn.send(("error", text))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        graphs = cache = drafter = lora = None
        if runner is not None:
            runner.spec_graphs = runner.graphs = None
        runner = model = None
        distributed.shutdown()
    if failed:
        raise SystemExit(1)
