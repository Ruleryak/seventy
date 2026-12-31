"""What a start would give: memory per GPU and the KV cache size, before the engine starts. No PyTorch.

The memory CUDA reports per GPU, the weights, the drafter and the other memory in use after loading come from what
an earlier start with the same model, drafter, GPU count, GPU memory size and KV format measured (profiles.json in
the panel home, written when the engine is ready). Without one, the weights come from a probe (seventy.probe: the
engine's loader builds one layer of each kind on one GPU, probes.json), scaled to the model and the share of experts
in host memory by memory.probe_weights; until the probe has run, from the checkpoint sizes divided over the GPUs.
Until a start measures it, the memory outside the weights (CUDA context, libraries, communication buffers, allocator
blocks) is the most that measured starts of the family on as many GPUs with the same drafter class left
(memory.start_overhead), and the plan also gives the KV cache with the least of them: the range of the estimate.
Memory that other programs hold on a chosen GPU (hardware.held_memory, gpu_held) counts in the overhead: the engine
does not get it either (with a measured start, only what is held beyond what it held then). The GPU's memory is
what CUDA reports: NVML's total less the driver's reserved memory (hardware.cuda_memory). The rest is
seventy.memory, the model the engine itself uses.
A DFlash2 or DSpark drafter takes what memory.drafter_gpu_bytes models (FP8 weights, an FP8 copy of the target's
head, its first context rings), not its file size.
The MTP drafter (draft_model "mtp") is part of the model's checkpoint (or a file of its own beside it, as Inkling's
mtp.safetensors) and adds one attention layer to the KV cache when the family's cache layout gives it one.
GPUs with different memory sizes can run one engine: every GPU gets the KV cache of the smallest GPU, and the plan
shows that GPU.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

from .. import __version__, families, memory
from ..config import UnsupportedModel, has_mtp, is_gguf_folder, kernel_problems, load_config
from ..expert_profiles import has_builtin_profile
from . import store
from .hardware import CAP_HIDDEN, Inventory, cuda_memory, gpu_set_problems, nvlink_full
from .supervisor import Settings

def overhead_guess(cfg, tp: int, draft_model: str | None, max_len: int) -> memory.StartOverhead:
    """The memory outside the weights of a plan before a start measures it: the least and the most of the measured
    starts of the model's family on tp GPUs with the drafter class of draft_model (memory.start_overhead), each with
    the family's buffers for a context of max_len tokens (families.Family.workspace_bytes)."""
    got = memory.start_overhead(families.of(cfg).name, tp, memory.drafter_class(draft_model))
    work = families.of(cfg).workspace_bytes(cfg, max_len, tp)
    return got._replace(least=got.least + work, most=got.most + work)


def gpu_memory(inv: Inventory, ids: list[int]) -> int:
    """The memory size (NVML) of the smallest GPU in ids: the GPU that sets the KV cache size."""
    known = {g.id: g for g in inv.gpus}
    return min(known[i].memory_total for i in ids)


def gpu_cuda_memory(inv: Inventory, ids: list[int]) -> int:
    """The memory of the smallest GPU in ids as CUDA reports it (hardware.cuda_memory)."""
    known = {g.id: g for g in inv.gpus}
    return min(cuda_memory(known[i]) for i in ids)


CUDA_HIDDEN = CAP_HIDDEN
"""The memory that CUDA does not show of a GPU under the panel's GPU memory size (hardware.CAP_HIDDEN)."""


def engine_gpu_memory(memory_cap: int) -> float:
    """The engine's --gpu-memory (GiB, 4 decimals, as the supervisor writes it) for a panel GPU memory size of
    memory_cap bytes (seventy panel --gpu-memory: the size that NVML reports): the size less CUDA_HIDDEN. ValueError
    when nothing is left, since every engine start would refuse that value."""
    value = round((memory_cap - CUDA_HIDDEN) / 2**30, 4)
    if value <= 0:
        raise ValueError(f"--gpu-memory is a GPU memory size in GiB above {CUDA_HIDDEN / 2**30:.4f} (the memory that "
                         f"CUDA does not show)")
    return value


def gpu_held(inv: Inventory, ids: list[int]) -> int:
    """The most memory that one GPU in ids holds for other programs and the driver (hardware.held_memory): the engine
    measures the KV cache budget from the free memory after loading, so this memory is not in it."""
    known = {g.id: g for g in inv.gpus}
    return max(known[i].memory_held for i in ids)


def gpu_held_problems(inv: Inventory, ids: list[int]) -> list[str]:
    """Plan warnings for the GPUs in ids whose held memory NVML could not read (hardware.held_memory): the plan
    counts none of it there."""
    known = {g.id: g for g in inv.gpus}
    return [f"the memory that other programs hold on GPU {i} could not be read: {known[i].memory_held_problem}. The "
            "plan counts none, so the engine can get less KV cache than planned"
            for i in ids if known[i].memory_held_problem]


def cpu_experts_problems(cfg, model: str, tp: int, inv: Inventory) -> list[str]:
    """Why the CPU cannot compute the experts in host memory of model on tp GPUs (--expert-compute cpu; the panel's
    switch "CPU computes the host experts"), empty when it can (memory.can_cpu_experts, and memory.
    cpu_experts_type_problem: no layer whose GGUF expert types the CPU path takes, the engine's rule)."""
    out = []
    if not memory.can_cpu_experts(cfg, model):
        out.append(f"the CPU computes the experts of {memory.CPU_EXPERT_MODELS} only; turn off CPU computes the host "
                   "experts")
    else:
        types = memory.cpu_experts_type_problem(model)
        if types:
            out.append(f"--expert-compute cpu {types}; turn off CPU computes the host experts")
    if not inv.cpu_experts:
        out.append(f"this CPU does not have {', '.join(memory.CPU_EXPERT_FLAGS)}, which the CPU expert kernels need; "
                   "turn off CPU computes the host experts")
    return out


def repeatable_problems(s: Settings, cfg) -> list[str]:
    """Why the engine refuses Repeatable replies (--repeatable) with the settings s, as its start does: the family's
    gap for the KV cache format (Family.row_invariant_gap), then the scope of the mode (memory.row_invariant_scope:
    the streams, and the rows that the drafter verifies for each stream, its drafts and one); empty when the mode
    covers them."""
    fam = families.of(cfg)
    gap = fam.row_invariant_gap(cfg, s.kv_cache_dtype)
    if gap is not None:
        return [f"Repeatable replies do not cover this model with the {s.kv_cache_dtype.upper()} KV cache: {gap}; "
                "turn it off"]
    streams = s.max_num_seqs if s.max_num_seqs is not None else memory.AUTO_STREAMS
    try:
        block = memory.draft_tokens(cfg, s.draft_model, s.mtp_tokens) + 1 if s.draft_model else None
    except memory.UnreadableFile as e:
        return [str(e)]
    why = memory.row_invariant_scope(streams, fam.row_invariant_tokens(cfg), block)
    if why is None:
        return []
    return [f"Repeatable replies do not cover these settings: {why.replace('--max-num-seqs', 'Concurrent streams')}; "
            "turn it off or change them"]


def invariant_mode(s: Settings, cfg) -> bool:
    """Whether the engine runs the row-invariant mode with settings s: Repeatable replies (--repeatable), or Exact
    replies with a drafter (--exact-drafts) on a model that the mode covers with the KV cache format
    (engine.exact_drafts_mode): one prompt per prefill step, the prefix-cache grid, the ordered all-reduce."""
    return s.repeatable or (s.exact_drafts
                            and families.of(cfg).row_invariant_gap(cfg, s.kv_cache_dtype) is None)


def exact_drafts_problems(s: Settings, cfg) -> list[str]:
    """Why the engine refuses Exact replies with a drafter (--exact-drafts) with the settings s, as its start does: on
    a model that the row-invariant mode covers, a drafter that verifies more rows of a stream than the mode's
    attention covers (memory.row_invariant_scope); empty otherwise and with Repeatable replies (their own check)."""
    if s.repeatable or not invariant_mode(s, cfg) or not s.draft_model:
        return []
    try:
        block = memory.draft_tokens(cfg, s.draft_model, s.mtp_tokens) + 1
    except memory.UnreadableFile as e:
        return [str(e)]
    streams = s.max_num_seqs if s.max_num_seqs is not None else memory.AUTO_STREAMS
    why = memory.row_invariant_scope(streams, families.of(cfg).row_invariant_tokens(cfg), block)
    if why is None:
        return []
    return [f"Exact replies with a drafter do not cover these settings: "
            f"{why.replace('--max-num-seqs', 'Concurrent streams')}; turn it off or change them"]


def with_kv(s: Settings, cfg=None) -> Settings:
    """s with its KV cache format: the model's default for a start with or without s's LoRA adapters
    (Family.start_kv_default) when s leaves it open (None), as the engine takes it. cfg: the model's ModelConfig (else
    read from s.model)."""
    if s.kv_cache_dtype is not None:
        return s
    cfg = cfg if cfg is not None else load_config(s.model)
    lora = bool(s.lora_modules) or s.lora_memory is not None
    return dataclasses.replace(s, kv_cache_dtype=families.of(cfg).start_kv_default(cfg, lora))


def profile_key(s: Settings, gpu_bytes: int) -> str:
    """The key of a measured start (Profiles): every setting that changes the weights, the drafter or the memory
    outside them that the start measured. The context length changes only the family's buffers
    (Family.workspace_bytes), which a profile stores apart (profile_entry), so it is not in the key."""
    if s.kv_cache_dtype is None:
        try:
            s = with_kv(s)
        except (OSError, ValueError, KeyError):
            pass
    draft = s.draft_model if s.draft_model in (None, "", "mtp") else str(Path(s.draft_model).resolve())
    key = [str(Path(s.model).resolve()), draft or None, len(s.gpus), s.kv_cache_dtype, gpu_bytes]
    if s.draft_model == "mtp" and s.mtp_experts != "model":
        key += ["mtp experts", s.mtp_experts]
    if s.draft_model == "mtp" and s.mtp_tokens:
        key += ["mtp tokens", s.mtp_tokens]
    if s.gguf_int8:
        key.append("gguf int8")
    if not s.vision:
        key.append("no vision")
    elif s.vision_precision != "fp16":
        key += ["vision", s.vision_precision]
    if s.expert_offload > 0:
        key += ["expert offload", round(s.expert_offload, 3)]
        if s.expert_compute == "cpu":
            key.append("cpu experts")
    if s.yarn_factor and s.yarn_factor > 1:
        key += ["yarn", s.yarn_factor]
    if s.loop_adapter and s.loop_passes > 1:
        key += ["loop", s.loop_passes]
    if s.dense_q8:
        key.append("dense q8")
    if s.nano_fp8:
        key.append("nano fp8")
    if s.mxfp8_rows:
        key.append("mxfp8 rows")
    if s.repeatable:
        key.append("repeatable")
    if s.exact_drafts:
        key.append("exact drafts")
    if s.lora_modules:
        key += ["lora", sorted(str(Path(p).resolve()) for p in s.lora_modules)]
    if s.lora_memory is not None:
        key += ["lora memory", s.lora_memory]
    return json.dumps(key)


def lora_budget(s: Settings) -> int | None:
    """The GPU bytes of Adapter memory (--lora-memory), or None: room for every adapter of the start (none without
    adapters: no adapter loads while the engine runs)."""
    return int(s.lora_memory * 2**30) if s.lora_memory is not None else None


def lora_plan(s: Settings, room: list[str] | None = None) -> dict | None:
    """The adapter memory of s for the Start page, in bytes on each GPU: all (every adapter, the automatic value),
    largest (the smallest size that runs every adapter) and kept (what the start keeps); None without adapters. The
    plan gives it also with errors (an Adapter memory below the largest adapter), so that the page can offer the
    sizes that fix them. room: without adapters of the start, the adapters of the model on this machine (those that
    can load while the engine runs) give the sizes."""
    adapters = s.lora_modules or room
    if not adapters:
        return None
    sizes = memory.lora_sizes(s.model, adapters)
    budget = lora_budget(s)
    kept = (sum(sizes) if s.lora_modules else 0) if budget is None else budget
    return {"all": sum(sizes), "largest": max(sizes), "kept": kept}


def lora_memory_problems(s: Settings) -> list[str]:
    """Why Adapter memory set by hand cannot run the adapters of s (an adapter larger than it never runs)."""
    budget = lora_budget(s)
    if budget is None:
        return []
    if budget <= 0:
        return ["Adapter memory is a size above 0 MiB"]
    if not s.lora_modules:
        return []
    sizes = memory.lora_sizes(s.model, s.lora_modules)
    if max(sizes) > budget:
        return [f"an adapter needs {max(sizes) / 2**20:.1f} MiB of GPU memory, more than the Adapter memory of "
                f"{budget / 2**20:.1f} MiB; give it at least that much"]
    return []


WEIGHT_OPTIONS = (("dense_q8", "dense q8", "SEVENTY_DENSE_Q8"), ("nano_fp8", "nano fp8", "SEVENTY_NANO_FP8"),
                  ("mxfp8_rows", "mxfp8 rows", "SEVENTY_MXFP8_ROWS"))
"""The settings that change the weights that a start loads: (setting, its name in a probe's key, the variable that
the probe process gets)."""


def weight_options(s: Settings) -> tuple[str, ...]:
    """The names of the options of s that change the loaded weights (WEIGHT_OPTIONS), for the key of a probe."""
    return tuple(name for field, name, _ in WEIGHT_OPTIONS if getattr(s, field))


class Profiles:
    """What starts measured, in profiles.json of the panel home (store.write_json; a damaged file is kept aside and
    reported to problems)."""

    def __init__(self, home: Path, problems: store.Problems | None = None):
        self.path = Path(home) / "profiles.json"
        self.problems = problems

    def load(self) -> dict:
        return store.read_json(self.path, {}, self.problems)

    def get(self, s: Settings, gpu_bytes: int) -> dict | None:
        """What a start of s measured on GPUs whose smallest has gpu_bytes of memory (NVML)."""
        return self.load().get(profile_key(s, gpu_bytes))

    def put(self, s: Settings, gpu_bytes: int, measured: dict) -> None:
        data = self.load()
        data[profile_key(s, gpu_bytes)] = measured
        store.write_json(self.path, data)


def profile_entry(s: Settings, info: dict, inv: Inventory) -> dict | None:
    """What a ready engine started with settings s measured (its GET /info: info), as Profiles stores it, or None
    when info has no memory figures. overhead: the memory in use after loading less the weights and the drafter, on
    the GPU with the smallest KV budget; workspace: the part of it that the family's buffers take for the start's
    context length (Family.workspace_bytes; a plan for another context length replaces it); held: the memory that
    other programs held on the GPUs then (gpu_held). A negative overhead (the start's figures do not add up: the
    engine's memory model and its report disagree) is not stored: the entry has overhead_error, its reason, and the
    plans of these settings stay estimates and show it (plan)."""
    mem = info.get("memory") or {}
    if not mem.get("gpu_total") or "budget_min" not in mem:
        return None
    overhead = (int(mem["gpu_total"] * s.gpu_memory_utilization) - int(mem["reserve"]) - int(mem["budget_min"])
                - int(mem["weights"]) - int(mem.get("drafter", 0)))
    max_len = int(info.get("max_model_len") or s.max_model_len or 0)
    cfg = load_config(s.model)
    entry = {"gpu_total": mem["gpu_total"], "weights": mem["weights"], "drafter": mem.get("drafter", 0),
             "graphs": mem.get("graphs", 0), "overhead": overhead,
             "workspace": families.of(cfg).workspace_bytes(cfg, max_len or cfg.text.max_context, len(s.gpus)),
             "max_model_len": max_len, "held": gpu_held(inv, s.gpus), "reserve": int(mem["reserve"]),
             "reserve_for": reserve_settings(s)}
    if overhead < 0:
        del entry["overhead"], entry["workspace"]
        entry["overhead_error"] = (
            f"the last start of these settings reported {-overhead / 2**20:.0f} MiB more for its weights, drafter, KV "
            f"cache and activation reserve than its GPU's budget holds; its figures do not add up (a fault of the "
            f"engine's memory figures), so this plan stays an estimate")
    return entry


class Probes:
    """Measurements of seventy.probe, one per model folder and GPU count, in probes.json of the panel home. run()
    measures in the background, in a process of its own on one GPU (it takes a few seconds to a minute and up to a few
    GiB of that GPU's memory, which the process gives back when it ends)."""

    def __init__(self, home: Path, problems: store.Problems | None = None):
        self.path = Path(home) / "probes.json"
        self.problems = problems
        self.running: set[str] = set()
        self.failed: dict[str, str] = {}
        self.lock = threading.Lock()

    @staticmethod
    def key(model: str, tp: int, options: tuple[str, ...] = ()) -> str:
        """The key of a measurement of model on tp GPUs with the weight options (weight_options) options."""
        return json.dumps([str(Path(model).resolve()), tp] + list(options))

    def load(self) -> dict:
        return store.read_json(self.path, {}, self.problems)

    def get(self, model: str, tp: int, options: tuple[str, ...] = ()) -> dict | None:
        """The stored measurement of model on tp GPUs with the weight options options in the current format
        (memory.PROBE_VERSION) by this version of seventy (the loader of another version can keep other bytes, as
        the vision tower that Inkling 2 Mini loads since 2.0.0), else None: the model is measured again."""
        got = self.load().get(self.key(model, tp, options))
        ok = got and got.get("version") == memory.PROBE_VERSION and got.get("seventy") == __version__
        return got if ok else None

    def status(self, model: str, tp: int, options: tuple[str, ...] = ()) -> str:
        """"measured", "running", "failed: why" or "none"."""
        k = self.key(model, tp, options)
        if k in self.running:
            return "running"
        if k in self.failed:
            return "failed: " + self.failed[k]
        return "measured" if self.get(model, tp, options) else "none"

    def run(self, model: str, tp: int, gpu: int, options: tuple[str, ...] = (), retry: bool = False) -> None:
        """Start a probe of model for tp GPUs with the weight options options on GPU gpu, unless one has run, runs
        or failed; retry (a user's click) starts it again after a failure."""
        k = self.key(model, tp, options)
        with self.lock:
            if retry:
                self.failed.pop(k, None)
            if k in self.running or k in self.failed or self.get(model, tp, options):
                return
            self.running.add(k)
        threading.Thread(target=self._run, args=(model, tp, gpu, k, options), daemon=True, name="probe").start()

    def _run(self, model: str, tp: int, gpu: int, k: str, options: tuple[str, ...] = ()) -> None:
        variables = [variable for _, _, variable in WEIGHT_OPTIONS]
        env = {n: v for n, v in os.environ.items()
               if n not in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONPATH", "PYTHONHOME", "CUDA_VISIBLE_DEVICES",
                            *variables)}
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu),
                   PYTHONPATH=str(Path(memory.__file__).resolve().parent.parent),
                   **{variable: "1" if name in options else "0" for _, name, variable in WEIGHT_OPTIONS})
        try:
            r = subprocess.run([sys.executable, "-m", "seventy.probe", model, str(tp), "--mtp"], env=env,
                               capture_output=True, text=True, timeout=900)
            lines = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
            if r.returncode or not lines:
                raise RuntimeError(probe_failure(r.stderr, tp))
            result = json.loads(lines[-1])
            with self.lock:
                data = self.load()
                data[k] = result
                store.write_json(self.path, data)
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as e:
            self.failed[k] = str(e)
        finally:
            self.running.discard(k)


OOM_FIGURES = re.compile(r"total capacity of ([0-9.]+) (GiB|MiB) of which ([0-9.]+) (GiB|MiB) is free\..*?"
                         r"this process has ([0-9.]+) (GiB|MiB) memory in use", re.S)
"""The figures of PyTorch's CUDA out-of-memory error: the GPU's memory, its free memory and the memory of the process
that failed, each with two decimals in GiB or MiB."""


def probe_failure(stderr: str, tp: int) -> str:
    """The reason of a failed probe in plain words, from its error output. Out of GPU memory: "does not fit on N GPUs"
    (the share of one GPU of tp does not fit in one GPU) only when PyTorch's figures (OOM_FIGURES) show that no other
    program held memory on the GPU: the GPU's memory less its free memory and the probe's own is at most the rounding
    of the three figures (half a unit of the last digit each). Else the memory that others held, or that the error
    gives no figures; the plan does not refuse a start for these, and the user can measure again. Any other failure:
    the last line of the output."""
    if "OutOfMemoryError" in stderr or "CUDA out of memory" in stderr:
        m = OOM_FIGURES.search(stderr)
        if m is None:
            return ("ran out of GPU memory, and the error does not give the memory that other programs held on the "
                    "GPU; measure again when the GPU is free")
        unit = {"GiB": 2**30, "MiB": 2**20}
        total, free, own = (float(m.group(i)) * unit[m.group(i + 1)] for i in (1, 3, 5))
        rounding = sum(0.005 * unit[m.group(i + 1)] for i in (1, 3, 5))
        other = total - free - own
        if other > rounding:
            return (f"ran out of GPU memory while other programs held {other / 2**30:.2f} GiB of the GPU; measure "
                    f"again when the GPU is free")
        return f"does not fit on {tp} GPU{'s' if tp > 1 else ''}: one GPU's share is more than its memory"
    return (stderr.strip().splitlines() or ["no output"])[-1][:300]


def reserve_settings(s: Settings) -> list:
    """The settings that the activation reserve depends on (besides those of the profile key)."""
    return [s.prefill_budget, s.max_image_pixels, s.vision, s.cuda_graphs, s.max_num_seqs, s.activation_reserve]


def reserve_for(s: Settings, cfg, tp: int, drafter, measured: dict | None) -> int:
    """The memory the engine keeps free on each GPU: what the last start with the same settings measured, else the
    estimate of memory.activation_estimate (the engine measures it again when it starts); a reserve set by hand is
    used as it is."""
    if s.activation_reserve is not None:
        return int(s.activation_reserve * 2**30)
    if reserve_measured(s, measured):
        return int(measured["reserve"])
    return estimated_reserve(s, cfg, tp, drafter)


def reserve_measured(s: Settings, measured: dict | None) -> bool:
    """Whether the profile entry measured (Profiles.get) has the reserve of a start with the reserve settings of s."""
    return bool(measured and measured.get("reserve") and measured.get("reserve_for") == reserve_settings(s))


def estimated_reserve(s: Settings, cfg, tp: int, drafter, least: bool = False) -> int:
    """memory.activation_estimate of settings s: a GGUF folder's experts with .scale factors
    (Family.gguf_scaled_experts) count their FP32 prefill buffers; the vision tower's all-reduce takes the
    temporaries of the mode that Repeatable replies set (--repeatable); the CUDA graphs take the buckets of
    s.max_num_seqs (None: the automatic count, as the engine's profile); with LoRA adapters, the room for the work of
    adapters that load while the engine runs (memory.lora_later_bytes of the prefill budget's rows). least: the
    reserve of the high end of the plan's range (activation_estimate's least)."""
    gguf = is_gguf_folder(s.model)
    later = memory.lora_later_bytes(s.prefill_budget) if s.lora_modules or s.lora_memory is not None else 0
    return later + memory.activation_estimate(cfg, tp, s.prefill_budget, s.max_image_pixels, s.vision,
                                              dflash2=captures(s, cfg, drafter), graphs=s.cuda_graphs, gguf=gguf,
                                              scaled=gguf and families.of(cfg).gguf_scaled_experts(s.model),
                                              vision_fp32=vision_fp32(s), drafter=drafter_kind(s, cfg, drafter),
                                              repeatable=invariant_mode(s, cfg), streams=s.max_num_seqs, least=least)


def vision_fp32(s: Settings) -> bool:
    """Whether the settings load the FP32 vision tower (--vision-precision fp32; the panel's pills FP16 / FP32)."""
    return s.vision and s.vision_precision == "fp32"


def captures(s: Settings, cfg, drafter) -> bool:
    """Whether the prompt steps capture target features for a drafter: a DFlash2 or DSpark drafter, or an MTP
    drafter in a file of its own (families.Family.mtp_ring_bytes)."""
    return drafter is not None or (s.draft_model == "mtp" and families.of(cfg).mtp_ring_bytes(s.model) > 0)


def drafter_kind(s: Settings, cfg, drafter) -> str | None:
    """The method of the drafter (memory.drafter_method): the drafter checkpoint's, "DSpark" for an MTP drafter in a
    file of its own whose features the prompt steps capture (Inkling 2's own drafter), "MTP" for the model's MTP
    layer; None without one."""
    if drafter is not None:
        return drafter.method
    if captures(s, cfg, drafter):
        return "DSpark"
    return "MTP" if s.draft_model == "mtp" else None


def kv_plan(s: Settings, cfg, tp: int, gpu_bytes: int, used: int, reserve: int, drafter, rings: int,
            mtp: bool) -> tuple[memory.Plan, int, int, int, int, int]:
    """(memory.plan of the KV cache, prefix cache entries, bytes per state slot, bytes per KV block, streams, checkpoint
    slots) of settings s on tp GPUs of gpu_bytes (as CUDA reports) whose memory before the KV cache holds used bytes
    (weights, drafter and the memory outside them) and keeps reserve free: drafter, the memory.DrafterShape of a DFlash2
    or DSpark drafter; rings, the context of an MTP drafter in a file of its own per state slot; mtp, the MTP drafter
    (its attention layer in the KV cache). Streams: s.max_num_seqs, or with None (no --max-num-seqs) the engine's
    automatic count (memory.auto_streams of the room left). The state slots are those of the streams, the prefix-cache
    entries and the checkpoints of long prompts (memory.checkpoint_slots), as the engine keeps them; where more memory
    would give the entries or the checkpoints more slots (memory.kv_pinned), the KV cache of one request at the full
    context, the least that the engine keeps there. The rule of plan, which the Models page's estimates share
    (models.fit_tokens)."""
    max_len = s.max_model_len or cfg.text.max_context
    per_slot = memory.state_bytes_per_slot(cfg, tp, int(mtp), kv_dtype=s.kv_cache_dtype) + \
        (memory.drafter_bytes_per_slot(drafter, tp) if drafter else 0) + rings
    room = int(gpu_bytes * s.gpu_memory_utilization) - used - reserve
    per_block = memory.kv_bytes_per_block(cfg, 16, s.kv_cache_dtype, tp, int(mtp), memory.kv_split(cfg, tp, 16))
    streams = s.max_num_seqs
    if streams is None:
        streams = memory.auto_streams(room, per_slot, per_block, max_len, 16, s.prefix_cache, s.cache_entries,
                                      s.host_cache_gib != 0)
    _, entries = memory.kv_blocks(room, streams, per_slot, per_block, max_len, 16, s.prefix_cache, s.cache_entries,
                                  s.host_cache_gib != 0)
    exact = invariant_mode(s, cfg)
    checkpoints = memory.checkpoint_slots(room, streams, entries, per_slot, per_block, max_len, 16, s.prefill_budget,
                                          exact)[1]
    p = memory.plan(cfg, gpu_bytes, used, tp, streams + entries + checkpoints, 16, s.kv_cache_dtype,
                    s.gpu_memory_utilization, reserve, drafter, max_len, int(mtp), rings)
    if memory.kv_pinned(room, streams, per_slot, per_block, max_len, 16, s.prefix_cache, s.cache_entries,
                        s.host_cache_gib != 0, s.prefill_budget, exact):
        p = dataclasses.replace(p, blocks=min(p.blocks, -(-max_len // 16)))
    return p, entries, per_slot, per_block, streams, checkpoints


def most_streams(s: Settings, room: int, per_slot: int, per_block: int, max_len: int) -> int:
    """The most streams (--max-num-seqs) whose start the engine accepts with room bytes of KV budget on each GPU:
    their state slots and prefix-cache entries leave the engine's smallest KV cache, 64 blocks or max_len
    (Engine.__init__ refuses fewer: memory.kv_shortage); 0 when one stream does not."""
    least = min(-(-max_len // 16), 64)

    def fits(n: int) -> bool:
        return memory.kv_blocks(room, n, per_slot, per_block, max_len, 16, s.prefix_cache, s.cache_entries,
                                s.host_cache_gib != 0)[0] >= least

    if not fits(1):
        return 0
    top = max(2, room // max(1, per_slot) + 1)
    low, high = 1, 2
    while high < top and fits(high):
        low, high = high, min(top, 2 * high)
    if fits(high):
        return high
    while high - low > 1:
        mid = (low + high) // 2
        low, high = (mid, high) if fits(mid) else (low, mid)
    return low


def _named_read_errors(fn):
    """plan with a file that cannot be read (memory.UnreadableFile: a weight shard, a loop adapter, a drafter
    configuration) as the plan's error that names the file, instead of a plan that counts 0 bytes for it."""
    @functools.wraps(fn)
    def checked(s: Settings, inv: Inventory, *args, **kwargs) -> dict:
        try:
            return fn(s, inv, *args, **kwargs)
        except memory.UnreadableFile as e:
            return {"ok": False, "errors": [str(e)], "warnings": [], "tp": max(1, len(s.gpus))}
    return checked


@_named_read_errors
def plan(s: Settings, inv: Inventory, profiles: Profiles | None = None, probes: Probes | None = None) -> dict:
    """The plan of a start with settings s on this machine (_plan). With --expert-compute cpu, the GPU expert cache
    (s.expert_cache, --expert-cache; memory.cpu_expert_layers: pool) keeps copies of the GPU's experts in host memory
    (host_expert_cache); when the experts in host memory with them, the n-gram tables and the engine's buffers
    (host_need) take more than the free host memory less memory.CPU_POOL_SPARE, and the start fits without them, the
    plan is the one without the cache (expert_cache_off: the bytes of the copies), as the engine's start check decides
    (also with on)."""
    out = _plan(s, inv, profiles, probes)
    cache = out.get("host_expert_cache") or 0
    if cache and inv.ram_available and out.get("host_need", 0) > inv.ram_available - memory.CPU_POOL_SPARE:
        alone = _plan(s, inv, profiles, probes, cache=False)
        if not alone.get("host_short"):
            alone["expert_cache_off"] = cache
            alone["warnings"].append(f"the GPU expert cache is off: with its copies of the GPU's experts "
                                     f"({cache / 2**30:.1f} GiB) the free host memory is too small; decode steps are "
                                     f"slower without it")
            return alone
    return out


def _plan(s: Settings, inv: Inventory, profiles: Profiles | None = None, probes: Probes | None = None,
          cache: bool = True) -> dict:
    """plan, with the GPU expert cache (cache) or without it."""
    errors, warnings = list(gpu_set_problems(inv, s.gpus)), []
    tp = max(1, len(s.gpus))
    out: dict = {"ok": False, "errors": errors, "warnings": warnings, "tp": tp}
    if s.yarn_factor is not None and not 1 <= s.yarn_factor <= 8:
        errors.append("the YaRN factor is from 1 (off) to 8")
        return out
    loop = (s.loop_adapter, s.loop_passes) if s.loop_adapter and s.loop_passes > 1 else None
    try:
        cfg = load_config(s.model, yarn_factor=s.yarn_factor if s.yarn_factor and s.yarn_factor > 1 else None,
                          loop=loop)
    except (OSError, ValueError, KeyError) as e:
        reasons = e.reasons if isinstance(e, UnsupportedModel) else [str(e)]
        errors.extend(reasons)
        return out
    s = with_kv(s, cfg)
    errors.extend(kernel_problems(cfg))
    t = cfg.text
    drafter = None
    mtp = s.draft_model == "mtp"
    if mtp and not has_mtp(s.model):
        errors.append("the model has no MTP layer; choose another drafter or none")
    if mtp and s.mtp_tokens is not None and not 1 <= s.mtp_tokens <= 7:
        errors.append("the MTP drafter drafts 1 to 7 tokens per step")
    if mtp and s.mtp_experts == "q2_0":
        from .models import MTP_Q2_FAMILIES

        if not (is_gguf_folder(s.model) and t.is_moe and families.of(cfg).name in MTP_Q2_FAMILIES):
            warnings.append("2-bit experts of the MTP layer apply to Qwen GGUF mixture-of-experts models only; this "
                            "model's MTP layer loads as stored")
    if s.reasoning_effort:
        efforts = (families.of(cfg).panel_details(cfg).get("efforts") or {}).get("values") or ()
        if s.reasoning_effort not in efforts:
            errors.append(f"this model takes the reasoning efforts {', '.join(efforts)}" if efforts
                          else "this model has no reasoning effort setting")
    if s.draft_model and not mtp:
        errors.extend(memory.drafter_problems(cfg, s.draft_model))
        try:
            drafter = memory.DrafterShape.from_checkpoint(s.draft_model)
        except (OSError, ValueError, KeyError) as e:
            errors.append(f"the drafter cannot be read: {e}")
    errors.extend(memory.split_problems(cfg, tp, drafter))
    if s.kv_cache_dtype not in memory.KV_DTYPES:
        errors.append(f"KV cache format must be one of {', '.join(memory.KV_DTYPES)}")
    elif problem := families.of(cfg).start_kv_problem(cfg, s.kv_cache_dtype, bool(s.lora_modules) or
                                                      s.lora_memory is not None):
        errors.append(problem)
    if s.ngram_table not in memory.NGRAM_MODES:
        errors.append(f"the n-gram table mode must be one of {', '.join(memory.NGRAM_MODES)}")
    if s.vision_precision not in ("fp16", "fp32"):
        errors.append("the vision tower precision is FP16 or FP32")
    elif vision_fp32(s) and "fp32" not in families.of(cfg).vision_precisions:
        errors.append(f"the vision tower of {families.of(cfg).display_name} models has no FP32 path (Mistral 5 "
                      f"Nano's has it); choose FP16")
    if s.nano_fp8 and not memory.has_fp8_masters(s.model):
        errors.append("Nano's 16-bit weights in FP8 applies to Mistral's checkpoint of Mistral 5 Nano only (BF16 "
                      "weights with FP8 scales); turn it off")
    if s.mxfp8_rows and not memory.has_mxfp8_values(s.model):
        errors.append("MXFP8 weights with one scale per row applies to checkpoints with MXFP8 weights only; turn it "
                      "off")
    if s.repeatable:
        errors.extend(repeatable_problems(s, cfg))
    if s.exact_drafts:
        errors.extend(exact_drafts_problems(s, cfg))
    if s.lora_modules:
        problems = memory.lora_problems(s.model, s.lora_modules)
        errors.extend(problems)
        if not problems:
            errors.extend(lora_memory_problems(s))
            out["lora"] = lora_plan(s)
    elif s.lora_memory is not None:
        errors.extend(lora_memory_problems(s))
    max_len = s.max_model_len or t.max_context
    if max_len > t.max_context:
        errors.append(f"the model allows at most {t.max_context} tokens of context")
    offload = s.expert_offload
    if offload and not memory.can_offload(cfg, s.model):
        errors.append("only the routed experts of a mixture-of-experts model can stay in host memory; set Experts in "
                      "host memory to 0")
    if not 0 <= offload <= 1:
        errors.append("Experts in host memory is a share from 0 to 100 %")
    if s.expert_prefetch and not 0 <= s.expert_prefetch <= 8:
        errors.append("Expert prefetch copies 1 to 8 experts per layer")
    elif s.expert_prefetch and offload and not memory.can_prefetch(cfg, s.model):
        errors.append("only the Qwen mixture-of-experts models prefetch experts; turn off Expert prefetch")
    elif s.expert_prefetch and offload and s.expert_disk:
        errors.append("Expert prefetch copies experts from host memory, and Experts on disk reads them in each step; "
                      "turn off one of them")
    if s.expert_compute not in ("gpu", "cpu"):
        errors.append("the experts in host memory are computed by the GPU or by the CPU (gpu or cpu)")
    elif s.expert_compute == "cpu" and offload:
        errors.extend(cpu_experts_problems(cfg, s.model, tp, inv))
    if s.expert_cache not in memory.EXPERT_CACHES:
        errors.append(f"the GPU expert cache is one of {', '.join(memory.EXPERT_CACHES)}")
    if s.expert_cache_copy not in memory.EXPERT_CACHE_COPIES:
        errors.append(f"the GPU expert cache's host copies are one of {', '.join(memory.EXPERT_CACHE_COPIES)}")
    disk = s.expert_disk if offload else 0.0
    problem = memory.disk_problem(cfg, s.model, offload, disk, s.expert_compute)
    if problem:
        errors.append(f"Experts on disk {problem.replace('--expert-offload', 'Experts in host memory')}")
    if errors:
        return out
    pool = memory.expert_pool(cfg)
    cpu_layers = (memory.cpu_expert_layers(s.model, cfg, cache=s.expert_cache)
                  if s.expert_compute == "cpu" and offload else None)
    on_cpu = cpu_layers.cpu if cpu_layers else frozenset()
    on_pool = cpu_layers.pool if cpu_layers and cache and not disk else frozenset()
    known = {g.id: g for g in inv.gpus}
    nvml_bytes = gpu_memory(inv, s.gpus)
    held = gpu_held(inv, s.gpus)
    measured = profiles.get(s, nvml_bytes) if profiles else None
    if measured and measured.get("overhead_error"):
        warnings.append(measured["overhead_error"])
    reserve = reserve_for(s, cfg, tp, drafter, measured)
    fixed = s.activation_reserve is not None or reserve_measured(s, measured)
    asked = s
    guess = None
    if measured and "overhead" in measured:
        gpu_bytes = int(measured.get("gpu_total", gpu_cuda_memory(inv, s.gpus)))
        weights = int(measured["weights"]) + int(measured.get("drafter", 0))
        overhead = (int(measured["overhead"]) - int(measured.get("workspace", 0))
                    + families.of(cfg).workspace_bytes(cfg, max_len, tp) + max(0, held - int(measured.get("held", 0))))
        graphs = int(measured.get("graphs", 0))
    else:
        measured = None
        gpu_bytes = gpu_cuda_memory(inv, s.gpus)
        probe = probes.get(s.model, tp, weight_options(s)) if probes else None
        if probe:
            weights, host_experts = memory.probe_weights(probe, offload, s.vision, mtp, s.mtp_experts,
                                                         families.of(cfg).prefill_banks,
                                                         visits=families.of(cfg).expert_visits(cfg), pool=pool,
                                                         cpu_layers=on_cpu, pool_layers=on_pool,
                                                         copy=s.expert_cache_copy)
        else:
            gpu_total, host_experts = memory.offload_split(s.model, cfg, tp, offload, pool, on_cpu, on_pool,
                                                           copy=s.expert_cache_copy)
            weights = memory.start_weights(cfg, gpu_total, tp, s.model, mtp, s.vision, offload)
        if s.draft_model and not mtp:
            weights += memory.drafter_gpu_bytes(memory.drafter_config(s.draft_model), cfg, tp,
                                                memory.head_in_fp16(cfg, s.model, s.dense_q8))
        if vision_fp32(s) and cfg.vision is not None:
            fam = families.of(cfg)
            weights += memory.vision_fp32_growth(s.model, fam.vision_prefixes, tp, fam.vision_whole) // tp
        weights += memory.loop_adapter_bytes(cfg) + memory.lora_adapter_bytes(s.model, s.lora_modules,
                                                                              lora_budget(s))
        if s.nano_fp8:
            weights += memory.nano_fp8_change(s.model) // tp
        if s.dense_q8:
            weights += memory.dense_q8_change(s.model, cfg, tp, mtp)
        guess = overhead_guess(cfg, tp, s.draft_model, max_len)
        overhead = guess.most + held
        graphs = None
    rings = families.of(cfg).mtp_ring_bytes(s.model, tp) if mtp else 0
    auto = s.max_num_seqs is None
    p, entries, per_slot, per_block, streams, checkpoints = kv_plan(s, cfg, tp, gpu_bytes, weights + overhead,
                                                                    reserve, drafter, rings, mtp)
    room = int(gpu_bytes * s.gpu_memory_utilization) - weights - overhead - reserve
    out["streams_max"] = most_streams(s, room, per_slot, per_block, max_len)
    if auto:
        s = dataclasses.replace(s, max_num_seqs=streams)
    slots = s.max_num_seqs + entries + checkpoints
    if guess is not None:
        least = reserve if fixed else estimated_reserve(asked, cfg, tp, drafter, least=True)
        high = memory.plan(cfg, gpu_bytes, weights + guess.least + held, tp, slots, 16, s.kv_cache_dtype,
                           s.gpu_memory_utilization, least, drafter, max_len, int(mtp), rings)
        out.update({"overhead_least": guess.least + held, "kv_tokens_high": high.kv_tokens,
                    "overhead_basis": guess.basis})
    out.update({
        "ok": p.blocks * 16 >= min(max_len, 1024),
        "measured": bool(measured),
        "weights_source": "start" if measured else ("probe" if probes and probes.get(s.model, tp, weight_options(s))
                                                    else "estimate"),
        "probe": probes.status(s.model, tp, weight_options(s)) if probes else "none",
        "gpu_bytes": gpu_bytes,
        "budget": int(gpu_bytes * s.gpu_memory_utilization),
        "weights": weights,
        "overhead": overhead,
        "graphs": graphs,
        "reserve": reserve,
        "reserve_measured": bool(measured and measured.get("reserve_for") == reserve_settings(s)),
        "state": p.state,
        "cache_entries": entries,
        "checkpoints": checkpoints,
        "streams": s.max_num_seqs,
        "streams_auto": auto,
        "kv": p.blocks * p.kv_per_block,
        "kv_tokens": p.kv_tokens,
        "max_model_len": max_len,
        "nvlink_full": nvlink_full(inv, s.gpus) if tp > 1 else None,
    })
    whole = memory.host_table_bytes(s.model)
    if measured or not (probes and probes.get(s.model, tp, weight_options(s))):
        _, host_experts = memory.offload_split(s.model, cfg, tp, offload, pool, on_cpu, on_pool,
                                               copy=s.expert_cache_copy)
    copies = 0
    if on_pool:
        copies = (memory.offload_split(s.model, cfg, tp, offload, pool, on_cpu, on_pool, copy=s.expert_cache_copy)[1]
                  - memory.offload_split(s.model, cfg, tp, offload, pool, on_cpu)[1])
    disk_experts = staging = 0
    if disk:
        host_experts, staging, disk_experts = memory.expert_disk_split(s.model, cfg, tp, offload, disk, pool,
                                                                       host=host_experts)
    pinned = memory.host_memory(s.model, cfg, host_experts, s.max_num_seqs,
                                memory.draft_tokens(cfg, s.draft_model, s.mtp_tokens),
                                lora=memory.lora_host_bytes(s.model, s.lora_modules, lora_budget(s), tp, on_cpu))
    hand = int(s.host_cache_gib * 2**30) if s.prefix_cache and s.host_cache_gib else 0
    mode = (memory.ngram_mode(s.ngram_table, whole, inv.ram_available or None, pinned.total + hand)
            if whole else None)
    table = whole if mode == "preload" else 0
    host_cache = hand
    if s.prefix_cache and s.host_cache_gib is None and inv.ram_available:
        host_cache = memory.default_host_cache(inv.ram_available, table + pinned.total)
    tier_min = memory.host_tier_minimum(per_slot, per_block, tp) if s.prefix_cache and s.host_cache_gib != 0 else 0
    out.update({"host_table": table, "host_experts": host_experts, "host_expert_cache": copies,
                "host_need": table + pinned.total, "host_buffers": pinned.buffers,
                "disk_experts": disk_experts, "host_staging": staging,
                "host_cache": host_cache, "host_tier_min": tier_min, "ram_available": inv.ram_available,
                "ngram_mode": mode, "ngram_bytes": whole, "host_short": False})
    if inv.ram_available and table + pinned.total > inv.ram_available - HOST_SPARE:
        out["host_short"] = True
        parts = "the n-gram tables, the experts in host memory" if table else "the experts in host memory"
        other = ", or read the n-gram table from its file" if table else ""
        errors.append(f"host memory: {parts} and the engine's buffers need {(table + pinned.total) / 2**30:.1f} GiB, "
                      f"but {inv.ram_available / 2**30:.1f} GiB is free; keep fewer experts in host memory{other}")
    elif inv.ram_available and table + pinned.total + host_cache > inv.ram_available - HOST_SPARE:
        out["host_short"] = True
        errors.append(f"host memory: the prefix cache in host memory ({host_cache / 2**30:.1f} GiB) and the rest "
                      f"need more than the {inv.ram_available / 2**30:.1f} GiB that is free; give it less")
    budget = int(gpu_bytes * s.gpu_memory_utilization)
    if not out["ok"] and weights + overhead + reserve >= budget:
        more = " or keep a larger share of the experts in host memory" if memory.can_offload(cfg, s.model) else ""
        errors.append(f"the model does not fit on {tp} GPU{'s' if tp > 1 else ''}: its weights take "
                      f"{weights / 2**30:.1f} GiB of each GPU's {budget / 2**30:.1f} GiB, and a start needs "
                      f"{(overhead + reserve) / 2**30:.1f} GiB more; use more GPUs{more}")
    elif out["probe"].startswith("failed: does not fit") and not offload:
        more = " or keep a share of the experts in host memory" if memory.can_offload(cfg, s.model) else ""
        errors.append(f"the memory check found that the model {out['probe'][len('failed: '):].split(':')[0]}; use "
                      f"more GPUs{more}")
    elif not out["ok"]:
        more = ", more experts in host memory" if memory.can_offload(cfg, s.model) else ""
        errors.append(f"the GPUs have no room left for a KV cache with these settings; use fewer streams, fewer "
                      f"prompt tokens per step, no prefix cache{more}, or more GPUs")
    elif p.kv_tokens < max_len:
        warnings.append(f"the KV cache holds {p.kv_tokens:,} tokens, less than one request at the maximum context "
                        f"({max_len:,}); long requests will wait or be cut")
    elif p.kv_tokens < max_len * s.max_num_seqs:
        warnings.append(f"{s.max_num_seqs} streams at full context need {max_len * s.max_num_seqs:,} tokens; the KV "
                        f"cache holds {p.kv_tokens:,}, so long requests share it (the newest may wait)")
    if out["ok"] and s.prefix_cache and not entries:
        warnings.append("no GPU memory is left for saved prompt states, so the prefix cache is off; use fewer streams "
                        "or more GPUs to keep it")
    if s.activation_reserve is not None:
        need = estimated_reserve(asked, cfg, tp, drafter)
        if reserve < need:
            warnings.append(f"the activation reserve set by hand ({reserve / 2**30:.2f} GiB) is less than the "
                            f"{need / 2**30:.2f} GiB that these settings need by estimate; a full prompt step or "
                            f"the largest image can run out of GPU memory and stop the engine")
    sizes = sorted({known[i].memory_total for i in s.gpus})
    if len(sizes) > 1:
        listed = " and ".join(f"{b / 2**30:.0f} GiB" for b in sizes)
        warnings.append(f"the GPUs have different memory sizes ({listed}); every GPU gets the KV cache of the smallest "
                        f"one, so the larger GPUs keep memory unused (this plan shows the smallest GPU)")
    if offload and not s.expert_profile and not has_builtin_profile(cfg.text):
        warnings.append("this model has no built-in expert profile: with experts in host memory the GPUs keep the "
                        "experts with the lowest numbers, not the most used ones; a profile file of your own prompts "
                        "(Expert profile) keeps the most used")
    if tp > memory.UNEVEN_MAX_GPUS:
        warnings.append(f"{tp} GPUs in tensor parallel are not tested; the plan's figures for {tp} GPUs are "
                        f"estimates of the 4-GPU rules")
    if tp > 1 and out["nvlink_full"] is None:
        warnings.append("NVML could not read the NVLink links of these GPUs; without NVLink between every pair, "
                        "tensor parallel is slower")
    elif tp > 1 and not out["nvlink_full"]:
        warnings.append("not every GPU pair has NVLink; tensor parallel will be slower")
    if inv.ram_available and inv.ram_available < 16 << 30:
        warnings.append(f"only {inv.ram_available / 2**30:.0f} GiB of RAM is available; loading may be slow")
    warnings.extend(gpu_held_problems(inv, s.gpus))
    warnings.extend(inv.ram_notes)
    return out


OFFLOAD_SHARES = tuple(round(0.05 * i, 2) for i in range(1, 20))
"""The shares of experts in host memory that count_plans, the catalog rows and Guided search (0.05 to 0.95 in steps
of 0.05, the steps of the Start page's slider) for a GPU count whose memory does not hold a model whose experts can
stay in host memory, or holds it with a tiny KV cache (TINY_KV_TOKENS)."""


def smallest_share(gpu_fits) -> float | None:
    """The smallest share of OFFLOAD_SHARES for which gpu_fits(share) is true, or None when it is false for all.
    A larger share leaves more GPU memory (each GPU keeps fewer experts; the experts in host memory and their buffers
    take host memory only), so gpu_fits does not turn false at a larger share, and a bisection finds the smallest
    share with at most 5 calls."""
    lo, hi = 0, len(OFFLOAD_SHARES) - 1
    if not gpu_fits(OFFLOAD_SHARES[hi]):
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if gpu_fits(OFFLOAD_SHARES[mid]):
            hi = mid
        else:
            lo = mid + 1
    return OFFLOAD_SHARES[lo]


TINY_KV_TOKENS = 65536
"""A KV cache of fewer tokens than this (less than one long agent conversation) counts as tiny: count_plans and the
catalog rows then show the smallest share of OFFLOAD_SHARES that gives at least this many tokens, when there is
one (the
engine refuses some of these starts, for example Mistral 5 Nano GGUF with MTP on four 16 GB GPUs)."""


NO_DRAFTER_NOTE = "without the drafter, which does not fit next to the experts"
"""The note of a row whose start leaves the default drafter out (offload_share)."""


def count_gpus(inv: Inventory, n: int) -> list[int]:
    """The GPUs of a plan for n GPUs: the n GPUs with the most memory (the lowest ids among equals). When NVLink does
    not join every pair of them, the first set of n GPUs (lowest ids first) of the same memory sizes whose every pair
    has NVLink, if there is one (each all-reduce then stays on NVLink)."""
    ranked = sorted(inv.gpus, key=lambda g: (-g.memory_total, g.id))
    first = sorted(g.id for g in ranked[:n])
    if n < 2 or nvlink_full(inv, first) is not False:
        return first
    sizes = sorted(g.memory_total for g in ranked[:n])
    by_id = {g.id: g for g in inv.gpus}
    for ids in itertools.combinations(sorted(by_id), n):
        if sorted(by_id[i].memory_total for i in ids) == sizes and nvlink_full(inv, list(ids)):
            return list(ids)
    return first


def default_gpu_count(inv: Inventory, counts: list[int], rows=None) -> int:
    """The GPU count of a model when the user chose none (counts: those that the model splits over, at most the
    machine's): the most of them, except when NVLink does not join every pair of those GPUs (count_gpus). Over PCIe
    each all-reduce crosses PCIe and more GPUs can decode slower (docs/ADVANCED.md, 16 GB GPUs), so there it is the
    fewest count whose row of count_plans (rows(), computed only then) holds one request at the full context (state
    "yes"), else the most. NVLink links that NVML cannot read count as NVLink."""
    most = max(counts)
    if most < 2 or nvlink_full(inv, count_gpus(inv, most)) is not False:
        return most
    states = {r["gpus"]: r.get("state") for r in (rows() if rows else [])}
    return next((n for n in sorted(counts) if states.get(n) == "yes"), most)


def offload_share(s: Settings, inv: Inventory, profiles: Profiles | None = None, probes: Probes | None = None,
                  cfg=None, first: dict | None = None) -> tuple[float, dict]:
    """(the share of experts in host memory that settings s need, its plan), by the rule of the Models page's rows
    (count_plans) and of Guided (guided.derive): 0 and the plan of s when that plan fits with at least TINY_KV_TOKENS,
    when s already keeps experts in host memory or when the model's experts cannot stay there (memory.can_offload);
    else the smallest share of OFFLOAD_SHARES (smallest_share) whose plan gives at least TINY_KV_TOKENS (when the
    plan of s does not fit at all and no share gives that many, the smallest that gives a KV cache), when that plan
    also passes the host-memory checks (a larger share needs more host memory, so no larger share passes them then),
    or 0 when none does. When no share fits with the drafter of s, share 0 and then the same search without it: the
    plan then has drafter_left_out (the drafter's GPU memory goes to the experts and the KV cache; with most experts
    in host memory, drafts are not faster: the verify steps read the experts of every drafted token). cfg: the model's
    ModelConfig, first: the plan of s, when known."""
    p = first if first is not None else plan(s, inv, profiles, probes)
    plain = p.get("kv_tokens") if _fits(p) else None
    if (plain is not None and plain >= TINY_KV_TOKENS) or s.expert_offload:
        return 0.0, p
    if cfg is None:
        try:
            cfg = load_config(s.model)
        except (OSError, ValueError, KeyError):
            return 0.0, p
    if not memory.can_offload(cfg, s.model):
        return 0.0, p
    def search(t: Settings) -> tuple[float, dict] | None:
        """(share, plan) of the smallest share of settings t, or None."""
        tried: dict[float, dict] = {}

        def planned(share: float) -> dict:
            if share not in tried:
                tried[share] = plan(dataclasses.replace(t, expert_offload=share), inv, profiles, probes)
            return tried[share]

        share = smallest_share(lambda x: bool(planned(x).get("ok")) and planned(x)["kv_tokens"] >= TINY_KV_TOKENS)
        if share is None and plain is None:
            share = smallest_share(lambda x: bool(planned(x).get("ok")))
        return (share, tried[share]) if share is not None and _fits(tried[share]) else None

    found = search(s)
    if found is not None:
        return found
    if s.draft_model:
        bare = dataclasses.replace(s, draft_model=None)
        q = plan(bare, inv, profiles, probes)
        if _fits(q) and (plain is None or q["kv_tokens"] >= TINY_KV_TOKENS):
            return 0.0, {**q, "drafter_left_out": True}
        found = search(bare)
        if found is not None:
            return found[0], {**found[1], "drafter_left_out": True}
    return 0.0, p


def _rows_name_read_errors(fn):
    """count_plans with a file that cannot be read (memory.UnreadableFile) as the note of every row ("no")."""
    @functools.wraps(fn)
    def checked(model: str, draft_model: str | None, inv: Inventory, *args, **kwargs) -> list[dict]:
        try:
            return fn(model, draft_model, inv, *args, **kwargs)
        except memory.UnreadableFile as e:
            return [{"gpus": n, "state": "no", "note": str(e)} for n in range(1, min(8, len(inv.gpus)) + 1)]
    return checked


@_rows_name_read_errors
def count_plans(model: str, draft_model: str | None, inv: Inventory, profiles: Profiles | None = None,
                probes: Probes | None = None, **settings) -> list[dict]:
    """The plan of model with its default drafter and the default settings (plus settings) on 1 GPU, 2 GPUs and so
    on, up to the GPUs of the machine (at most 8), for the Models page. Each count has a state:
    "yes" (one request at the full context fits, tokens: the KV cache), "tight" (a KV cache, but less than one full
    request), "ram" (it fits only with a share of the experts in host memory: offload), "split" (the code does not
    split the model over this count) or "no" (the memory does not hold it). note: why, in plain words. source: where
    the weights come from (a start, a probe or an estimate from the file sizes). No probe starts."""
    out = []
    try:
        cfg = load_config(model)
    except (OSError, ValueError, KeyError) as e:
        reasons = e.reasons if isinstance(e, UnsupportedModel) else [str(e)]
        return [{"gpus": n, "state": "no", "note": "; ".join(reasons)} for n in range(1, min(8, len(inv.gpus)) + 1)]
    drafter, drafter_error = None, None
    if draft_model and draft_model != "mtp":
        try:
            drafter = memory.DrafterShape.from_checkpoint(draft_model)
        except (OSError, ValueError, KeyError) as e:
            drafter_error = (f"the default drafter {draft_model} cannot be read ({type(e).__name__}: {e}); this row is "
                             f"planned without it")
            draft_model = None
    host_table = memory.host_table_bytes(model)
    for n in range(1, min(8, len(inv.gpus)) + 1):
        split = memory.split_problems(cfg, n, drafter)
        if split:
            out.append({"gpus": n, "state": "split", "note": split[0]})
            continue
        s = Settings(model=model, gpus=count_gpus(inv, n), draft_model=draft_model, **settings)
        p = plan(s, inv, profiles, probes)
        row = {"gpus": n, "tokens": p.get("kv_tokens"), "max_len": p.get("max_model_len"),
               "source": p.get("weights_source"), "offload": 0.0}
        plain = p.get("kv_tokens") if _fits(p) else None
        share, p = offload_share(s, inv, profiles, probes, cfg=cfg, first=p)
        if share or p.get("drafter_left_out"):
            row.update(tokens=p.get("kv_tokens"), offload=share, source=p.get("weights_source"),
                       drafter_left_out=bool(p.get("drafter_left_out")))
        if not _fits(p):
            errors = p.get("errors") or []
            room = any("no room left" in e or "does not fit on" in e for e in errors)
            row.update(state="no", tokens=None, note="the weights leave no room for conversations" if room or not errors
                       else errors[0])
        elif row["offload"]:
            row.update(state="ram", note=f"with {row['offload']:.0%} of the experts in host memory "
                                         f"({p.get('host_experts', 0) / 2**30:.0f} GiB)" +
                       (f"; without them the KV cache holds {plain:,} tokens" if plain else "") +
                       (f"; {NO_DRAFTER_NOTE}" if p.get("drafter_left_out") else ""))
        elif p.get("drafter_left_out"):
            row.update(state="yes" if p["kv_tokens"] >= p["max_model_len"] else "tight", note=NO_DRAFTER_NOTE)
        elif p["kv_tokens"] < p["max_model_len"]:
            row.update(state="tight", note=f"less than one request at the full context ({p['max_model_len']:,} "
                                           f"tokens)")
        else:
            row["state"] = "yes"
        if row["state"] in ("yes", "tight") and host_table and p.get("ngram_mode") == "preload":
            row["note"] = ((row.get("note") or "") + ("; " if row.get("note") else "") +
                           f"its n-gram tables take {host_table / 2**30:.0f} GiB of host memory")
        if row["state"] != "no":
            copies = int(p.get("host_expert_cache") or 0)
            row["host_parts"] = {"tables": int(p.get("host_table") or 0),
                                 "experts": int(p.get("host_experts") or 0) - copies,
                                 "expert_cache": copies,
                                 "buffers": int(p.get("host_buffers") or 0),
                                 "prefix_cache": int(p.get("host_tier_min") or 0)}
            row["host"] = sum(row["host_parts"].values())
            if (p.get("ngram_bytes") or 0) > (p.get("host_table") or 0):
                row["tables_in_files"] = p["ngram_bytes"]
        out.append(row)
    for row in out if drafter_error else ():
        row.update(drafter_error=drafter_error, note=drafter_error + (f"; {row['note']}" if row.get("note") else ""))
    return out


HOST_SPARE = memory.HOST_SPARE
"""Host memory that a plan leaves free for the system and the engine's processes (the plan's host-memory check)."""
HOST_EASY_SHARE = 0.5
"""The share of the free host memory up to which the host-memory column of the Models page says fits (more: tight;
more than the free memory less HOST_SPARE: no). Up to this share the prefix cache in host memory keeps room."""


def host_fit(rows: list[dict], ram_available: int) -> dict | None:
    """The host-memory column of the Models page for the rows of one build (count_plans or models.catalog_rows):
    least and most, the host memory that the GPU counts which run the build need (row host: n-gram tables, experts
    in host memory, the smallest host tier of the prefix cache), state ("yes", "tight" or "no") of the least against
    ram_available, and the rows (gpus, host, host_parts, tables_in_files: the bytes of n-gram tables that the start
    reads from the model files, not counted in host). None when no count runs the build."""
    runs = [{"gpus": r["gpus"], "host": r["host"], "host_parts": r.get("host_parts") or {},
             "tables_in_files": r.get("tables_in_files") or 0} for r in rows
            if r.get("state") in ("yes", "tight", "ram") and r.get("host") is not None]
    if not runs:
        return None
    least, most = min(r["host"] for r in runs), max(r["host"] for r in runs)
    if not ram_available:
        state = None
    elif least > ram_available - HOST_SPARE:
        state = "no"
    elif least > ram_available * HOST_EASY_SHARE:
        state = "tight"
    else:
        state = "yes"
    return {"least": least, "most": most, "state": state, "ram_available": ram_available, "rows": runs}


def _fits(p: dict) -> bool:
    """Whether a plan starts: a KV cache and no error."""
    return bool(p.get("ok")) and not p.get("errors")
