"""The Guided mode of the Start page: five choices (the model, the GPU count, what the engine is for, speed or
exactness, and thinking) give the engine settings that they decide. No PyTorch.

derive turns a profile into those settings with the panel's plan (planner.plan), as the Start page would start
them; choices gives every choice of every slot with its settings, its plan and, when the plan or the model's checks
refuse it, the reason. The page writes the profile as one sentence (webui/start.js) and shows the other settings in
Advanced, where a value set by hand overrides the Guided value of its slot.
"""

from __future__ import annotations

from .hardware import Inventory
from .planner import Profiles, Probes, count_gpus, default_gpu_count, offload_share, plan
from .supervisor import Settings

USES = ("chat", "agents", "docs", "jobs")
PRIORITIES = ("fast", "balanced", "exact")
THINKS = ("quick", "normal", "deep")
NORMAL_BUDGET = 16384
"""The thinking budget of "think it through": it ends thinking that never stops, far above normal replies."""
STREAM_STEPS = {"agents": ((8, 4, 2), 32768), "jobs": ((32, 16, 8, 4), 8192)}
"""Per use, the stream counts to try (the first whose plan gives each stream at least the tokens given, at the full
context or less) and that minimum."""
JOBS_CONTEXT = 32768
JOBS_REPLY = 8192
DOCS_PREFILL = 16384
GGUF_INT8_FAMILIES: tuple[str, ...] = ("inkling2", "nemochonk")
"""Families (details["family"]) whose GGUF models decode faster with --gguf-int8 than with the exact products: the
only GGUF models for which "speed" turns it on. Measured against exact (decode at 1 / 4 / 8 streams, two starts of
each; 32 sampled replies each to a short question): Inkling 2 unsloth UD-IQ2_XXS on one V100, +3.2 / +5.5 / +8.3 %, 0
replies past 1,024 tokens either way; Mistral 5 Nano unsloth UD-IQ2_XXS on 3 V100s, +1.4 / +2.5 / +3.3 %, 9 replies
past 1,024 tokens against 5 (one-sided Fisher p 0.18). Not the Qwen family: Qwen4 35B-A3B unsloth UD-Q4_K_XL on one
V100, -0.9 / -0.6 / -0.1 %."""


def _settings(model: str, gpus: list[int], values: dict, lora=()) -> Settings:
    """The Settings of values for the model on gpus with the LoRA adapters lora (paths) of the profile."""
    return Settings(model=model, gpus=gpus, lora_modules=list(lora),
                    **{k: v for k, v in values.items() if k not in ("model", "gpus")})


def _fits(p: dict) -> bool:
    return bool(p.get("ok")) and not p.get("errors") and bool(p.get("kv_tokens"))


def thinking_values(details: dict, think: str) -> dict:
    """thinking, reasoning_effort and thinking_budget of a thinking choice for a model with these details: "quick"
    turns thinking off (or takes the lowest effort above none), "deep" takes the highest effort and no budget,
    "normal" keeps the model's default with a budget of NORMAL_BUDGET tokens."""
    mode = details.get("thinking") or "switch"
    efforts = (details.get("efforts") or {}) if mode == "effort" else {}
    values = list(efforts.get("values") or ())
    out = {"thinking": True, "reasoning_effort": None, "thinking_budget": NORMAL_BUDGET if think == "normal" else None}
    if mode == "switch":
        out["thinking"] = think != "quick"
    elif values:
        default = efforts.get("default")
        if think == "quick":
            low = next((v for v in ("low", "minimal") if v in values), values[0])
            out["reasoning_effort"] = None if low == default else low
        elif think == "deep":
            out["reasoning_effort"] = None if values[-1] == default else values[-1]
    if think == "quick" and mode == "switch":
        out["thinking_budget"] = None
    return out


def kv_format(priority: str, details: dict, lora: bool = False) -> str:
    """The KV cache format of a priority: with LoRA adapters (lora) the model's format for them when it has one
    (details["lora_kv"]: Family.lora_kv); FP16 for "exact" when the model takes it, else the model's default
    (details["kv_default"]: Family.kv_dtype_default)."""
    if lora and details.get("lora_kv"):
        return details["lora_kv"]
    if priority == "exact" and "fp16" in (details.get("kv_dtypes") or ("int8", "fp16")):
        return "fp16"
    return details.get("kv_default") or "int8"


def derive(profile: dict, details: dict, inv: Inventory, profiles: Profiles | None = None,
           probes: Probes | None = None) -> dict:
    """The model and the settings that the profile decides: its GPUs (the GPU count with the most
    memory), the share of experts in host memory that the GPU count needs (planner.offload_share, the rule of the
    Models page's rows, with the fewest streams of the use; no drafter when the start fits only without it), the
    stream count of its use that leaves each stream enough room by the plan, the context and the reply limit of many
    short jobs, the KV cache format, the 8-bit options of "speed" (--gguf-int8 for the GGUF models of
    GGUF_INT8_FAMILIES only) and the thinking of its choice. The maximum context shrinks to what the KV cache holds
    when one full request does not fit."""
    model, n = profile["model"], int(profile["gpus"])
    gpus = count_gpus(inv, n)
    use, priority, lora = profile["use"], profile["priority"], profile.get("lora") or []
    gguf = details.get("weights") == "gguf"
    kv = kv_format(priority, details, bool(lora))
    out = {"model": model, "gpus": gpus, "draft_model": details.get("default_drafter"), "kv_cache_dtype": kv,
           "dense_q8": priority == "fast" and not gguf,
           "gguf_int8": priority == "fast" and gguf and details.get("family") in GGUF_INT8_FAMILIES,
           "max_num_seqs": 2, "prefill_budget": DOCS_PREFILL if use == "docs" else 8192,
           "max_model_len": JOBS_CONTEXT if use == "jobs" else None,
           "max_tokens_default": JOBS_REPLY if use == "jobs" else None,
           **thinking_values(details, profile["think"])}
    longest = details.get("max_context") or 0
    fewest = STREAM_STEPS[use][0][-1] if use in STREAM_STEPS else out["max_num_seqs"]
    share, first = offload_share(_settings(model, gpus, {**out, "max_num_seqs": fewest}, lora), inv, profiles,
                                 probes)
    out["expert_offload"] = share
    if first.get("drafter_left_out"):
        out["draft_model"] = None
    if use in STREAM_STEPS:
        steps, least = STREAM_STEPS[use]
        out["max_num_seqs"] = steps[-1]
        for streams in steps:
            p = plan(_settings(model, gpus, {**out, "max_num_seqs": streams}, lora), inv, profiles, probes)
            if _fits(p) and min(out["max_model_len"] or longest, p["kv_tokens"] // streams) >= least:
                out["max_num_seqs"] = streams
                break
    p = plan(_settings(model, gpus, out, lora), inv, profiles, probes)
    if _fits(p) and longest and p["kv_tokens"] < (out["max_model_len"] or longest):
        out["max_model_len"] = max(4096, p["kv_tokens"] // 4096 * 4096)
    return out


def _either(counts: list[int]) -> str:
    """1, 2 or 4."""
    words = [str(n) for n in counts]
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} or {words[-1]}"


def _summary(p: dict) -> dict:
    """The part of a plan that the choices show."""
    return {"ok": _fits(p), "kv_tokens": p.get("kv_tokens"), "max_model_len": p.get("max_model_len"),
            "error": (p.get("errors") or [None])[0]}


def choices(profile: dict, details: dict, inv: Inventory, profiles: Profiles | None = None,
            probes: Probes | None = None) -> dict:
    """The profile's settings and plan, and for each slot every choice with its settings, its plan and blocked (the
    reason that the page shows instead of the choice's outcome, or None). A GPU count is blocked when the model's
    layers do not split over it or its plan has no room; "exact" when the model takes only the INT8 KV cache; "fast"
    for a GGUF model of a family outside GGUF_INT8_FAMILIES (it would set what "balanced" sets); any choice when its
    plan cannot start."""
    gpu_total = len(inv.gpus)
    counts = [n for n in details.get("gpu_counts") or range(1, gpu_total + 1) if n <= gpu_total]
    out: dict = {"profile": dict(profile), "slots": {}}
    mine = derive(profile, details, inv, profiles, probes)
    out["derived"] = mine
    lora = profile.get("lora") or []
    out["plan"] = _summary(plan(_settings(profile["model"], mine["gpus"], mine, lora), inv, profiles, probes))
    family = details.get("family_name") or "This model"
    for slot, keys in (("gpus", tuple(range(gpu_total, 0, -1))), ("use", USES), ("priority", PRIORITIES),
                       ("think", THINKS)):
        rows = []
        for key in keys:
            blocked = None
            if slot == "gpus" and key not in counts:
                blocked = (f"{family} runs on {_either(counts)} GPU{'s' if counts != [1] else ''}"
                           if counts else "the model does not split over this count")
            if slot == "priority" and key == "exact" and "fp16" not in (details.get("kv_dtypes") or ("fp16",)):
                blocked = f"{family} runs only with the INT8 KV cache"
            if (slot == "priority" and key == "fast" and details.get("weights") == "gguf"
                    and details.get("family") not in GGUF_INT8_FAMILIES):
                blocked = f"the 8-bit GGUF products are not faster than the exact ones for {family}"
            if blocked:
                rows.append({"key": key, "blocked": blocked})
                continue
            other = {**profile, slot: key}
            derived = mine if other == profile else derive(other, details, inv, profiles, probes)
            p = _summary(plan(_settings(other["model"], derived["gpus"], derived, lora), inv, profiles, probes))
            if not p["ok"]:
                blocked = ("no room for conversations" if p["error"] and "no room" in p["error"] else
                           p["error"] or "the plan gives no KV cache and names no reason")
            rows.append({"key": key, "derived": derived, "plan": p, "blocked": blocked})
        out["slots"][slot] = rows
    return out


def normalize(profile: dict, details: dict, inv: Inventory, rows=None) -> dict:
    """A profile with every slot set to a choice that exists: a GPU count from 1 to the machine's GPUs (one that the
    model does not run on stays chosen, and its plan says why it cannot start; no count: planner.default_gpu_count,
    the most GPUs that it runs on, or over PCIe the fewest that hold a full request by rows(), the model's
    count_plans), the default choice for an unknown one. lora: the paths of the LoRA adapters that the Start page
    picks for the model (not a slot: the plans of every choice count them, and their KV cache format)."""
    gpu_total = len(inv.gpus)
    counts = [n for n in details.get("gpu_counts") or range(1, gpu_total + 1) if n <= gpu_total] or [1]
    n = int(profile.get("gpus") or default_gpu_count(inv, counts, rows))
    lora = profile.get("lora")
    return {"model": profile["model"], "gpus": n if 1 <= n <= gpu_total else max(counts),
            "use": profile.get("use") if profile.get("use") in USES else "agents",
            "priority": profile.get("priority") if profile.get("priority") in PRIORITIES else "balanced",
            "think": profile.get("think") if profile.get("think") in THINKS else "normal",
            "lora": [str(a) for a in lora if isinstance(a, str)] if isinstance(lora, list) else []}
