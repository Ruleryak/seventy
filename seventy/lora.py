"""LoRA adapters: the reader of PEFT folders (adapter_config.json and adapter_model.safetensors) and of llama.cpp GGUF
LoRA files, the checks that refuse an adapter that seventy cannot apply in full, and the FP32 reference of the adapted
weights.

An adapter becomes Term objects, one for each base module that it changes. A Term holds FP32 A and B in the layout of
the base model's checkpoint (its names after the text model's prefix, its row orders), whatever the file: the reader
undoes the row and column orders that llama.cpp's converter writes. Its delta is scale * B @ A. A model family gives
the names of its targets and its GGUF orders (Family.lora_names, a NameMap). Every pair of the file must have a
target: one pair without a target refuses the whole adapter, and the message names its key.

The reading has three steps: the pairs of the file from its header (peft_pairs, gguf_pairs), their places in the base
model with their scales (plan_peft, plan_gguf: header data only, enough for a check before a download), and the
tensors (load). read() does the three steps for a file or folder.

Conventions (PEFT 0.22, vLLM and llama.cpp at their 2026-12 sources):
- PEFT keys: base_model.model.<module>.lora_A.weight [r, in] and lora_B.weight [out, r]; an embedding has
  lora_embedding_A [r, vocab] and lora_embedding_B [hidden, r]. Scale alpha / r, or alpha / sqrt(r) with use_rslora;
  the keys of rank_pattern and alpha_pattern match the end of the module name at a dot, and the first match wins.
- PEFT fused experts (target_parameters, ParamWrapper): lora_A [E * r, in] holds expert e in rows e * r to
  e * r + r - 1; lora_B [out, r * E] holds rank j of expert e in column j * E + e. Two parameters of one module nest:
  module.experts.base_layer and module.experts; their shapes tell gate_up_proj from down_proj.
- GGUF (llama.cpp convert_lora_to_gguf): <base tensor>.lora_a [r, in] and .lora_b [out, r] (PyTorch order);
  token_embd.lora_a is [vocab, r]; expert tensors are [E, r, in] and [E, out, r]. The scale of each pair is
  adapter.lora.alpha / r, and 1 when alpha is 0, as llama.cpp applies it. The converter writes lora_alpha as it is,
  so a GGUF copy of an rsLoRA adapter has another scale than the PEFT copy.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MAX_RANK = 2048
"""The highest rank that seventy applies: the u columns of one mix on one projection (lora_mix.LORA_U_COLS); a term of
more than 256 ranks runs as several parts (lora_mix.PART_RANK)."""
CONFIG = "adapter_config.json"
WEIGHTS = "adapter_model.safetensors"
PICKLE = "adapter_model.bin"
PEFT_ROOT = "base_model.model."
SAFETENSORS_TYPES = ("F32", "F16", "BF16")
GGUF_TYPES = ("F32", "F16", "BF16", "Q8_0")
SAFE_INITS = ("gaussian", "eva", "orthogonal", "mica", "lora_ga")
"""String values of init_lora_weights that only set the start values of A and B (as vLLM accepts them). The others
(PiSSA, OLoRA, CorDA, LoftQ) change the base weights."""


RUNTIME_FAMILIES = ("qwen", "inkling2", "nemochonk", "minicpm5", "llama")
"""The model families whose engine applies every term of an adapter, as end-to-end checks against an FP32 reference
show (Qwen3.8-27B, Qwen4-35B-A3B, Inkling 2 Mini, Mistral 5 Nano, MiniCPM5-15B-A2.5B, MiniCPM5-2B and MiniCPM5-1B).
The MiniCPM5 and Llama families keep their KV cache in FP16 while adapters are loaded (Family.lora_kv)."""


def runtime_problem(family) -> str | None:
    """Why the engine does not apply LoRA adapters to the models of family (RUNTIME_FAMILIES; None: a model of no
    family), else None."""
    if family is not None and family.name in RUNTIME_FAMILIES:
        return None
    return f"LoRA adapters do not run with {family.display_name if family else 'these'} models."


class AdapterRefused(ValueError):
    """An adapter that seventy does not apply. The message gives the reason; when a key causes it, it names the key."""


def _pattern(patterns: dict, module: str):
    """The value of the first key of patterns that matches the end of module at a dot (PEFT get_pattern_key), or
    None."""
    for key, value in patterns.items():
        if re.match(rf"(.*\.)?({key})$", module):
            return value
    return None


@dataclass(frozen=True)
class Settings:
    """The scale settings of an adapter_config.json (read_settings). The module names of rank_pattern and
    alpha_pattern are the PEFT module names without base_model.model."""

    r: int
    alpha: float
    rslora: bool = False
    rank_pattern: dict = field(default_factory=dict)
    alpha_pattern: dict = field(default_factory=dict)
    target_parameters: tuple[str, ...] = ()
    saved: tuple[str, ...] = ()
    biases: bool = False
    """PEFT bias "all" or "lora_only": the adapter holds trained biases of base modules."""
    tokens: object = None
    """trainable_token_indices: a list of token indices of the input embedding, or {module: list}, or None."""

    def rank(self, module: str) -> int:
        """The rank that the config gives module."""
        value = _pattern(self.rank_pattern, module)
        return self.r if value is None else int(value)

    def scale(self, module: str) -> float:
        """PEFT's scale of module: alpha / r, or alpha / sqrt(r) with rsLoRA, after the patterns."""
        alpha = _pattern(self.alpha_pattern, module)
        alpha = self.alpha if alpha is None else float(alpha)
        r = self.rank(module)
        return alpha / math.sqrt(r) if self.rslora else alpha / r


REFUSED = (
    ("use_dora", lambda v: bool(v), "DoRA adapters do not run in seventy. Merge the adapter into the model with PEFT "
     "merge_and_unload, or use a plain LoRA adapter."),
    ("fan_in_fan_out", lambda v: bool(v), "The adapter is for Conv1D layers (fan_in_fan_out), which the models of "
     "seventy do not have."),
    ("init_lora_weights", lambda v: isinstance(v, str) and v.lower() not in SAFE_INITS, "The adapter's "
     "initialization ({v}) changes the base weights. Convert it to a plain LoRA adapter with PEFT first."),
    ("layer_replication", lambda v: bool(v), "The adapter replicates layers (layer_replication), which seventy does "
     "not do."),
    ("use_bdlora", lambda v: bool(v), "Block-diagonal LoRA (BD-LoRA) adapters do not run in seventy."),
    ("use_qalora", lambda v: bool(v), "QALoRA adapters do not run in seventy."),
    ("kasa_config", lambda v: bool(v), "KaSA adapters do not run in seventy."),
    ("arrow_config", lambda v: bool(v), "Arrow adapter routing does not run in seventy."),
)
"""adapter_config.json fields that refuse an adapter: (field, test of its value, message with {v} for the value)."""


def read_settings(config: dict) -> Settings:
    """The Settings of an adapter_config.json; AdapterRefused for an adapter type or a feature that seventy does not
    apply, and for a rank that is not 1 to MAX_RANK."""
    kind = str(config.get("peft_type", "LORA")).upper()
    if kind != "LORA":
        raise AdapterRefused(f"This adapter type ({kind}) does not run in seventy. Only LoRA adapters do.")
    for name, test, message in REFUSED:
        value = config.get(name)
        if value is not None and test(value):
            raise AdapterRefused(message.format(v=value))
    try:
        r, alpha = int(config["r"]), float(config["lora_alpha"])
    except (KeyError, TypeError, ValueError) as e:
        raise AdapterRefused(f"{CONFIG} has no valid r and lora_alpha ({e})") from None
    ranks = {"r": r, **{f"rank_pattern {k}": v for k, v in (config.get("rank_pattern") or {}).items()}}
    for where, value in ranks.items():
        if not isinstance(value, int) or not 1 <= value <= MAX_RANK:
            raise AdapterRefused(f"The rank of {where} is {value}. seventy applies ranks 1 to {MAX_RANK}.")
    return Settings(r=r, alpha=alpha, rslora=bool(config.get("use_rslora")),
                    rank_pattern=dict(config.get("rank_pattern") or {}),
                    alpha_pattern=dict(config.get("alpha_pattern") or {}),
                    target_parameters=tuple(config.get("target_parameters") or ()),
                    saved=tuple(str(m) for m in config.get("modules_to_save") or ()),
                    biases=config.get("bias") not in (None, "none"),
                    tokens=config.get("trainable_token_indices") or None)


@dataclass(frozen=True)
class Pair:
    """One low-rank pair of an adapter file: its module name in the file (PEFT: without base_model.model.; GGUF: the
    base tensor name), the keys of A and B, their PyTorch shapes, and their type names; bias: the key of B's bias
    (PEFT lora_bias, [out]; "" without)."""

    name: str
    a: str
    b: str
    a_shape: tuple[int, ...]
    b_shape: tuple[int, ...]
    a_type: str
    b_type: str
    embedding: bool = False
    bias: str = ""


_PEFT_KEY = re.compile(r"^(?P<module>.+)\.(?P<which>lora_A|lora_B)\.(?P<what>weight|bias)$|"
                       r"^(?P<emodule>.+)\.(?P<ewhich>lora_embedding_A|lora_embedding_B)$")


@dataclass(frozen=True)
class Saved:
    """A whole copy of a module in a PEFT file (modules_to_save, or the base_layer copy of an embedding layer that
    PEFT saves with save_embedding_layers): the module's name in the file (without base_model.model.), the key,
    PyTorch shape and type of its weight, the key of its bias ("" without), and base_layer for the second form.
    tokens: the token rows that the weight's rows replace, for trainable tokens (trainable_token_indices); empty:
    the weight is the whole module. A trained bias alone (PEFT bias "all" or "lora_only") has no weight key (key
    ""); shape is then the bias's."""

    name: str
    key: str
    shape: tuple[int, ...]
    type: str
    bias: str = ""
    base_layer: bool = False
    tokens: tuple[int, ...] = ()
    param: str = ""
    """The parameter of a module's whole copy that is not its weight: gate_up_proj or down_proj of fused routed
    experts (the module's experts in one tensor [experts, out, in]); empty for a weight."""


_SAVED_KEY = re.compile(r"^(?P<module>.+?)(?P<base>\.base_layer)?\.(?P<which>weight|bias)$")
_PARAM_KEY = re.compile(r"^(?P<module>.+)\.(?P<param>gate_up_proj|down_proj)$")


def _within(module: str, saved: tuple[str, ...]) -> bool:
    """Whether module or a module that holds it ends with an entry of saved (modules_to_save, as PEFT matches the
    module that it wraps: the keys of a wrapped ModuleList name its children)."""
    parts = module.split(".")
    return any(".".join(parts[:i]).endswith(s) for s in saved for i in range(len(parts), 0, -1))


def peft_saved(header: dict, saved: tuple[str, ...], biases: bool = False) -> tuple[dict, list[Saved]]:
    """The LoRA tensors of a PEFT safetensors header (a header without the copies) and its whole module copies: the
    keys <module>.weight and <module>.bias of a module whose name ends with an entry of saved (modules_to_save, as
    PEFT matches them), and <module>.base_layer.weight; with biases (PEFT bias "all" or "lora_only"), a
    <module>.bias or <module>.base_layer.bias of another module is its trained bias (a Saved without a weight key).
    Other keys stay in the header (peft_pairs refuses them)."""
    rest, found = {}, {}
    params = []
    for key, info in header.items():
        p = _PARAM_KEY.match(key) if key.startswith(PEFT_ROOT) and not _PEFT_KEY.match(key) else None
        if p is not None and _within(p["module"][len(PEFT_ROOT):], saved):
            params.append(Saved(p["module"][len(PEFT_ROOT):], key, tuple(info["shape"]), info["dtype"],
                                param=p["param"]))
            continue
        m = None if key == "__metadata__" or _PEFT_KEY.match(key) else _SAVED_KEY.match(key)
        module = m["module"][len(PEFT_ROOT):] if m is not None and key.startswith(PEFT_ROOT) else ""
        whole = bool(module) and _within(module, saved)
        if not module or not (whole or m["base"] and m["which"] == "weight" or biases and m["which"] == "bias"):
            rest[key] = info
            continue
        entry = found.setdefault(module, {"base": bool(m["base"])})
        entry[m["which"]] = (key, tuple(info["shape"]), info["dtype"])
    copies = []
    for module, entry in sorted(found.items()):
        if "weight" not in entry:
            key, shape, kind = entry["bias"]
            copies.append(Saved(module, "", shape, kind, key))
            continue
        key, shape, kind = entry["weight"]
        copies.append(Saved(module, key, shape, kind, entry.get("bias", ("",))[0], entry["base"]))
    return rest, copies + params


_TOKENS_KEY = re.compile(r"^(?P<module>.+)\.token_adapter\.trainable_tokens_delta$")


def peft_tokens(header: dict, indices) -> tuple[dict, list[Saved]]:
    """The header without the trainable tokens of an adapter (PEFT trainable_token_indices), and those tokens as
    Saved copies of token rows: the key <module>.token_adapter.trainable_tokens_delta [tokens, hidden] holds the new
    rows of the tokens that indices gives (a list: the input embedding's; {module: list}: the module's whose name
    ends with the key). AdapterRefused for rows without their indices or of another count."""
    rest, out = {}, []
    for key, info in header.items():
        m = _TOKENS_KEY.match(key) if key.startswith(PEFT_ROOT) else None
        if m is None:
            rest[key] = info
            continue
        module = m["module"][len(PEFT_ROOT):]
        ids = (next((v for k, v in indices.items() if module == k or module.endswith(f".{k}")), None)
               if isinstance(indices, dict) else indices)
        if not ids:
            raise AdapterRefused(f"The adapter has trainable tokens of {module} without their token indices "
                                 f"(trainable_token_indices of {CONFIG}).")
        if len(ids) != info["shape"][0]:
            raise AdapterRefused(f"The adapter has {info['shape'][0]} trainable token rows of {module} for "
                                 f"{len(ids)} token indices.")
        out.append(Saved(module, key, tuple(info["shape"]), info["dtype"], tokens=tuple(int(i) for i in ids)))
    return rest, out


def peft_pairs(header: dict) -> list[Pair]:
    """The pairs of a PEFT safetensors header ({key: {"dtype", "shape"}}, without __metadata__ and the copies of
    peft_saved); AdapterRefused for a key that is not a LoRA tensor of PEFT's form or a pair without one of its
    tensors."""
    parts: dict[str, dict] = {}
    for key, info in header.items():
        if key == "__metadata__":
            continue
        m = _PEFT_KEY.match(key)
        if m is None or not key.startswith(PEFT_ROOT) or (m["what"] == "bias" and m["which"] == "lora_A"):
            raise AdapterRefused(f"The adapter tensor {key} is not a LoRA tensor that seventy reads (PEFT "
                                 f"{PEFT_ROOT}<module>.lora_A.weight / lora_B.weight).")
        module = (m["module"] or m["emodule"])[len(PEFT_ROOT):]
        which = "bias" if m["what"] == "bias" else "a" if (m["which"] or m["ewhich"]).endswith("A") else "b"
        entry = parts.setdefault(module, {"embedding": m["emodule"] is not None})
        entry[which] = (key, tuple(info["shape"]), info["dtype"])
    pairs = []
    for module, entry in sorted(parts.items()):
        if "a" not in entry or "b" not in entry:
            raise AdapterRefused(f"The adapter has only one tensor of the pair of {module}.")
        (ka, sa, ta), (kb, sb, tb) = entry["a"], entry["b"]
        bias = entry.get("bias")
        if bias is not None and tuple(bias[1]) != (sb[0],):
            raise AdapterRefused(f"The bias of lora_B of {module} has shape {list(bias[1])}, not [{sb[0]}].")
        pairs.append(Pair(module, ka, kb, sa, sb, ta, tb, entry["embedding"], bias[0] if bias else ""))
    return pairs


def gguf_pairs(tensors: dict[str, tuple[tuple[int, ...], str]]) -> list[Pair]:
    """The pairs of a GGUF LoRA file from {tensor name: (PyTorch shape, type name)}; AdapterRefused for a tensor that
    is not .lora_a or .lora_b (also the norm vectors that mergekit adds: llama.cpp skips them, so the adapter would
    run in part) and for a pair without one of its tensors. A writer that pads every tensor to 4 dimensions loses the
    rank 1 of a 2D lora_a (gguf.ggml_dims): it comes back here."""
    parts: dict[str, dict] = {}
    for name, (shape, kind) in tensors.items():
        base, _, which = name.rpartition(".")
        if which not in ("lora_a", "lora_b"):
            raise AdapterRefused(f"The adapter tensor {name} is not a LoRA tensor (.lora_a, .lora_b). seventy does not "
                                 "apply it, and the adapter does not work without it.")
        parts.setdefault(base, {})[which[-1]] = (name, tuple(shape), kind)
    pairs = []
    for base, entry in sorted(parts.items()):
        if "a" not in entry or "b" not in entry:
            raise AdapterRefused(f"The adapter has only one tensor of the pair of {base}.")
        (ka, sa, ta), (kb, sb, tb) = entry["a"], entry["b"]
        embedding = base == "token_embd.weight"
        if len(sa) == 1 and not embedding:
            sa = (1, sa[0])
        pairs.append(Pair(base, ka, kb, sa, sb, ta, tb, embedding))
    return pairs


@dataclass(frozen=True)
class Place:
    """Where a pair goes: the base module (its checkpoint name without the text model's prefix and .weight), the kind
    (linear: a projection of the base model; router: an FP32 projection outside the Linear products, MoE routers and
    gates; experts: the routed experts of a MoE layer, one term per projection; embedding: the token embedding;
    head: the output head; vision: a projection of the vision tower; norm: a whole copy of a norm), the expert
    projection (part, for experts), and for pairs that a converter merged or split, the B rows of the pair that belong
    to this module (rows) or the position of this pair among the pairs that make the module up (slot of slots).
    order names the family's GGUF order of the module (NameMap.order). expert is the expert of a PEFT per-expert
    module; fused marks a PEFT fused-expert parameter (its part comes from its shape)."""

    module: str
    kind: str = "linear"
    part: str = ""
    rows: tuple[int, int] | None = None
    slot: int = 0
    slots: int = 1
    order: str = ""
    expert: int | None = None
    fused: bool = False


@dataclass
class NameMap:
    """The LoRA target names of a model family (Family.lora_names) for one base configuration.

    peft maps a module name of a PEFT file (after base_model.model. and one of prefixes) to its places: the family
    gives the function. gguf does the same for a GGUF base tensor name. experts is the number of routed experts per
    MoE layer (0 without), hidden and inter the widths that tell a fused gate_up_proj from a down_proj, and
    gate_up the parts of a fused gate_up_proj in row order. join(module, parts) assembles the B rows of pairs that
    make up one module (the default puts them one after the other), and order(place) gives the row order of B and
    the column order of A that take a GGUF pair to the checkpoint's layout (None: as it is)."""

    peft: object
    gguf: object
    prefixes: tuple[str, ...] = ("model.language_model.", "model.", "language_model.model.", "language_model.")
    experts: int = 0
    hidden: int = 0
    inter: int = 0
    gate_up: tuple[str, ...] = ("gate", "up")
    join: object = None
    order: object = None

    def strip(self, module: str) -> str:
        """module without the first prefix that it starts with."""
        for p in self.prefixes:
            if module.startswith(p):
                return module[len(p):]
        return module


@dataclass
class Planned:
    """One pair of a plan: the pair, its places, its scale and its rank (of each expert, for experts)."""

    pair: Pair
    places: list[Place]
    scale: float
    rank: int


@dataclass
class PlannedSaved:
    """One whole module copy of a plan (Saved) and its place in the base model."""

    saved: Saved
    place: Place


@dataclass
class Plan:
    """The pairs of an adapter file with their places (plan_peft, plan_gguf), and its whole module copies (saved):
    enough to check an adapter and to size it before its tensors are read."""

    format: str
    items: list[Planned]
    base: str = ""
    saved: list[PlannedSaved] = field(default_factory=list)

    def groups(self) -> dict[tuple[str, str], list[tuple[Planned, Place]]]:
        """The pieces of each module (and expert projection) as load() puts them together: (module, part) to
        [(item, place)]."""
        out: dict[tuple[str, str], list[tuple[Planned, Place]]] = {}
        for item in self.items:
            for place in item.places:
                out.setdefault((place.module, place.part), []).append((item, place))
        return out

    def max_rank(self) -> int:
        """The highest rank of the adapter's pairs."""
        return max((i.rank for i in self.items), default=0)



def pair_rank(pair: Pair) -> int:
    """The rank of a pair from its B (the last dimension; the first of a GGUF token_embd.lora_a)."""
    return pair.b_shape[-1]


def _check_pair(pair: Pair, types: tuple[str, ...], rank: int, transposed: bool = False) -> None:
    """AdapterRefused for a type that seventy does not read, shapes of A and B that do not make a pair, and a rank
    outside 1 to MAX_RANK. transposed: A is [in, r] (GGUF token_embd.lora_a)."""
    for t in (pair.a_type, pair.b_type):
        if t not in types:
            raise AdapterRefused(f"The adapter tensor of {pair.name} has type {t}. seventy reads {', '.join(types)}.")
    a, b = pair.a_shape, pair.b_shape
    if len(a) == 2 and len(b) == 2:
        fits = (a[1] if transposed else a[0]) == b[1]
    else:
        fits = len(a) == 3 and len(b) == 3 and a[0] == b[0] and a[1] == b[2]
    if not fits:
        raise AdapterRefused(f"The tensors of {pair.name} have shapes {list(a)} and {list(b)}, which do not make a "
                             "LoRA pair.")
    if not 1 <= rank <= MAX_RANK:
        raise AdapterRefused(f"The rank of {pair.name} is {rank}. seventy applies ranks 1 to {MAX_RANK}.")


def _no_target(name: str, key: str) -> AdapterRefused:
    return AdapterRefused(f"The adapter changes {name} ({key}), which seventy cannot apply to this model. seventy "
                          "applies an adapter only in full.")


def plan_peft(config: dict, header: dict, names: NameMap) -> Plan:
    """The plan of a PEFT adapter from its adapter_config.json and its safetensors header."""
    settings = read_settings(config)
    header, copies = peft_saved(header, settings.saved, settings.biases)
    header, tokens = peft_tokens(header, settings.tokens)
    copies += tokens
    items = []
    for pair in peft_pairs(header):
        places = names.peft(names.strip(pair.name), pair)
        if not places:
            raise _no_target(pair.name, pair.a)
        fused = places[0].fused
        if fused:
            places = _fused_places(places[0], pair, names)
        rank = pair.b_shape[-1] // names.experts if fused else pair_rank(pair)
        _check_pair(pair, SAFETENSORS_TYPES, rank)
        module = _pattern_name(pair.name, places[0], settings)
        if settings.rank(module) != rank:
            raise AdapterRefused(f"The rank of {pair.name} is {rank}, but {CONFIG} gives {settings.rank(module)}.")
        items.append(Planned(pair, places, settings.scale(module), rank))
    saved = [PlannedSaved(c, _saved_place(c, names)) for c in copies]
    return Plan("peft", items, str(config.get("base_model_name_or_path") or ""), saved)


NORM_TABLE_ROWS = 65
"""Rows of the runtime's table of a norm weight that a layer applies per adapter mix (lora_runtime.LoraRuntime
norm_tables: one per mix slot and the model's weight), FP32."""

SAVED_KINDS = ("linear", "router", "embedding", "head")
"""The kinds of module whose whole copies an adapter can hold (Place.kind), besides norms (kind "norm": a weight of
one dimension whose name ends in a norm's name; the runtime finds the model's norm, LoraRuntime.norm_sites)."""


def _saved_place(c: Saved, names: NameMap) -> Place:
    """The place of a whole module copy: the module of the base model that it replaces. AdapterRefused when the model
    has no such module or its type is not one that seventy reads."""
    if c.type not in SAFETENSORS_TYPES:
        raise AdapterRefused(f"The adapter's copy of {c.name} has type {c.type}. seventy reads "
                             f"{', '.join(SAFETENSORS_TYPES)}.")
    shape = c.shape if len(c.shape) == 2 else (c.shape[0], 1)
    pair = Pair(c.name, c.key, c.key, shape, shape, c.type, c.type, c.name.endswith("embed_tokens"))
    found = names.peft(names.strip(c.name), pair)
    experts = [p for p in found if p.kind == "experts"]
    if experts and c.param and len(c.shape) == 3:
        return Place(experts[0].module, "experts", "down" if c.param == "down_proj" else "gate_up", fused=True)
    if experts and not c.param and len(c.shape) == 2 and experts[0].expert is not None:
        return experts[0]
    flat = len(c.shape) == 2 or (not c.key and len(c.shape) == 1)
    places = [p for p in found if p.kind in SAVED_KINDS and p.rows is None and p.slots == 1 and flat]
    what = (f"trainable tokens of {c.name} (trainable_token_indices)" if c.tokens else
            f"a whole copy of {c.name} (modules_to_save)" if c.key else f"a trained bias of {c.name} (bias)")
    if found and not places:
        raise AdapterRefused(f"The adapter holds {what}, a module of the {found[0].kind} kind, which seventy does not "
                             "apply as a copy.")
    if not places and "norm" in c.name.rsplit(".", 1)[-1] and len(c.shape) == 1 and c.key and not c.tokens:
        return Place(names.strip(c.name), "norm")
    if not places or (c.tokens and places[0].kind not in ("embedding", "head")):
        raise AdapterRefused(f"The adapter holds {what}, but the model has no {'embedding ' if c.tokens else ''}"
                             f"module {c.name}.")
    return places[0]


def tied_head(plan: Plan, raw: dict, names: NameMap) -> None:
    """Add the output head's copies of the trainable tokens of the token embedding to plan when the model with the raw
    configuration raw ties its head to the embedding (tie_word_embeddings): PEFT applies them to both."""
    text = raw.get("text_config") or {}
    if not (text.get("tie_word_embeddings") or raw.get("tie_word_embeddings")):
        return
    for p in list(plan.saved):
        if p.saved.tokens and p.place.kind == "embedding":
            pair = Pair("lm_head", p.saved.key, p.saved.key, p.saved.shape, p.saved.shape, p.saved.type, p.saved.type)
            head = [h for h in names.peft("lm_head", pair) if h.kind == "head"]
            if head:
                plan.saved.append(PlannedSaved(p.saved, head[0]))


def vocab_problem(plan: Plan, raw: dict) -> str | None:
    """Why the copies of the token embedding or the output head in plan do not fit the vocabulary of the model with
    the raw configuration raw (another number of tokens, or a trainable token outside it), else None."""
    text = raw.get("text_config") or {}
    vocab = text.get("vocab_size") or raw.get("vocab_size")
    for p in plan.saved:
        rows = p.saved.shape[0]
        if p.saved.tokens:
            if vocab and max(p.saved.tokens) >= int(vocab):
                return (f"The adapter trains token {max(p.saved.tokens)} of {p.saved.name}, but the model's "
                        f"vocabulary has {int(vocab)} tokens.")
            continue
        if p.place.kind in ("embedding", "head") and vocab and rows != int(vocab):
            return (f"The adapter's copy of {p.saved.name} has {rows} tokens, but the model's vocabulary has "
                    f"{int(vocab)}. A start has one vocabulary for the tokenizer, the sampler, the grammar tables and "
                    "the drafters, so it does not take another.")
    return None


def _pattern_name(name: str, place: Place, settings: Settings) -> str:
    """The module name that rank_pattern and alpha_pattern match: a fused expert parameter matches as the parameter
    (experts.gate_up_proj, experts.down_proj), as PEFT and vLLM match it."""
    if not place.fused:
        return name
    base = name.removesuffix(".base_layer")
    return f"{base}.{'down_proj' if place.part == 'down' else 'gate_up_proj'}"


def _fused_places(place: Place, pair: Pair, names: NameMap) -> list[Place]:
    """The places of a PEFT fused expert parameter: down_proj (in = inter, out = hidden) or gate_up_proj (in = hidden,
    out = len(gate_up) * inter), the second split by B rows into its parts."""
    e, (rows_a, n_in), (n_out, cols_b) = names.experts, pair.a_shape, pair.b_shape
    if not e or rows_a % e or cols_b != rows_a:
        raise AdapterRefused(f"The fused expert tensors of {pair.name} ({list(pair.a_shape)}, {list(pair.b_shape)}) "
                             f"do not match the {e} experts of the model.")
    if n_in == names.inter and n_out == names.hidden:
        return [Place(place.module, "experts", "down", fused=True)]
    if n_in == names.hidden and n_out == len(names.gate_up) * names.inter:
        return [Place(place.module, "experts", part, rows=(i * names.inter, (i + 1) * names.inter), fused=True)
                for i, part in enumerate(names.gate_up)]
    raise AdapterRefused(f"The fused expert tensors of {pair.name} ({list(pair.a_shape)}, {list(pair.b_shape)}) are "
                         "neither the gate_up nor the down projection of the model's experts.")


def plan_gguf(metadata: dict, tensors: dict[str, tuple[tuple[int, ...], str]], names: NameMap,
              architectures: dict[str, str]) -> Plan:
    """The plan of a GGUF LoRA file from its metadata and {tensor name: (PyTorch shape, type name)}. architectures
    are the GGUF architectures of the model's family (Family.gguf_architectures)."""
    if metadata.get("general.type") != "adapter":
        raise AdapterRefused("The GGUF file is not an adapter (general.type is "
                             f"{metadata.get('general.type')!r}, not 'adapter').")
    if metadata.get("adapter.type") != "lora":
        raise AdapterRefused(f"The GGUF adapter is of type {metadata.get('adapter.type')!r}. Only LoRA adapters run.")
    arch = metadata.get("general.architecture")
    if arch not in architectures:
        raise AdapterRefused(f"The adapter is for the GGUF architecture {arch!r}. This model is "
                             f"{' or '.join(sorted(architectures))}.")
    alpha = float(metadata.get("adapter.lora.alpha", 0.0) or 0.0)
    items = []
    for pair in gguf_pairs(tensors):
        r = pair_rank(pair)
        _check_pair(pair, GGUF_TYPES, r, transposed=pair.embedding)
        places = names.gguf(pair.name, pair)
        if not places:
            raise _no_target(pair.name, pair.a)
        items.append(Planned(pair, places, alpha / r if alpha else 1.0, r))
    base = str(metadata.get("general.base_model.0.repo_url") or metadata.get("general.base_model.0.name") or "")
    return Plan("gguf", items, base)


@dataclass
class Term:
    """The change of one base module (or of one projection of its experts): FP32 A and B in the checkpoint's layout and
    the scale. linear, router and head: A [r, in], B [out, r]; experts: A [E, r, in], B [E, out, r]; embedding:
    A [r, vocab], B [hidden, r]. keys are the file's tensors."""

    module: str
    kind: str
    part: str
    a: torch.Tensor
    b: torch.Tensor
    scale: float
    keys: tuple[str, ...] = ()
    bias: torch.Tensor | None = None
    """B's bias FP32 [out] (PEFT lora_bias): the term adds scale * bias too."""

    @property
    def rank(self) -> int:
        """The rank (rows of A)."""
        return self.a.shape[-2]

    def delta(self) -> torch.Tensor:
        """The FP32 change of the base weight: scale * B @ A ([out, in]; experts [E, out, in]); for the embedding the
        change of the table [vocab, hidden]."""
        import torch

        d = torch.matmul(self.b.double(), self.a.double()) * self.scale
        return (d.T if self.kind == "embedding" else d).float()


def _fp32(x) -> torch.Tensor:
    import torch

    return torch.as_tensor(np.ascontiguousarray(x) if isinstance(x, np.ndarray) else x).float()


def _join_b(parts: list[torch.Tensor], same_a: bool, module: str, names: NameMap) -> torch.Tensor:
    """The B of a module that several pairs make up: with one shared A the B rows of the pairs; else each pair's B
    placed in its own columns (block-diagonal, its own rank), then the rows assembled."""
    import torch

    if not same_a:
        width = sum(b.shape[-1] for b in parts)
        out, col = [], 0
        for b in parts:
            full = b.new_zeros(*b.shape[:-1], width)
            full[..., col:col + b.shape[-1]] = b
            out.append(full)
            col += b.shape[-1]
        parts = out
    if names.join is not None:
        joined = names.join(module, parts)
        if joined is not None:
            return joined
    return torch.cat(parts, dim=-2)


def _drop_zero_ranks(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A and B without the ranks whose B column is zero in every row (the rest of a block-diagonal pair that a
    converter merged): the product does not change."""
    keep = (b != 0).flatten(0, -2).any(dim=0) if b.dim() == 2 else (b != 0).any(dim=1).any(dim=0)
    if bool(keep.all()) or not bool(keep.any()):
        return a, b
    return a[..., keep, :], b[..., keep]


def load(plan: Plan, fetch, names: NameMap) -> list[Term]:
    """The Terms of a plan. fetch(key) gives a file tensor as FP32 in PyTorch shape."""
    import torch

    groups: dict[tuple[str, str], list] = {}
    for item in plan.items:
        a, b = _fp32(fetch(item.pair.a)), _fp32(fetch(item.pair.b))
        if item.pair.embedding and plan.format == "gguf":
            a = a.T.contiguous()
        for place in item.places:
            pa, pb = _place_tensors(place, item.pair, a, b, names)
            if plan.format == "gguf" and place.order and names.order is not None:
                rows, cols = names.order(place)
                pb = pb if rows is None else pb[..., torch.as_tensor(rows), :]
                pa = pa if cols is None else pa[..., torch.as_tensor(cols)]
            groups.setdefault((place.module, place.part), []).append((place, pa, pb, item.scale, item.pair))
    terms = []
    for (module, part), entries in groups.items():
        term = _term(module, part, entries, names)
        biased = [e for e in entries if e[4].bias]
        if biased:
            if len(entries) > 1 or entries[0][0].rows is not None or term.kind not in ("linear", "router", "head"):
                raise AdapterRefused(f"The adapter has a bias of lora_B of {module}, which seventy applies on whole "
                                     "projections, the routers and the output head only.")
            term.bias = _fp32(fetch(entries[0][4].bias))
        terms.append(term)
    return terms


def _place_tensors(place: Place, pair: Pair, a: torch.Tensor, b: torch.Tensor, names: NameMap):
    """A and B of one place of a pair: the PEFT fused expert layout made [E, r, in] / [E, out, r], and the B rows of
    the place."""
    if place.fused:
        e = names.experts
        r = a.shape[0] // e
        a = a.reshape(e, r, a.shape[1])
        b = b.reshape(b.shape[0], r, e).permute(2, 0, 1).contiguous()
    if place.rows is not None:
        b = b[..., place.rows[0]:place.rows[1], :]
    return a, b


def _term(module: str, part: str, entries: list, names: NameMap) -> Term:
    """One Term from the pieces of a module: a single pair, per-expert PEFT modules (stacked, a missing expert as
    zeros), or pairs that a converter split or merged (joined in slot order, with their scales folded into B when they
    differ)."""
    import torch

    first = entries[0][0]
    keys = tuple(k for e in entries for k in (e[4].a, e[4].b))
    if first.expert is not None:
        r = max(e[1].shape[0] for e in entries)
        n_in, n_out = entries[0][1].shape[1], entries[0][2].shape[0]
        a = torch.zeros(names.experts, r, n_in)
        b = torch.zeros(names.experts, n_out, r)
        scale = entries[0][3]
        for place, pa, pb, s, _ in entries:
            a[place.expert, :pa.shape[0]] = pa
            b[place.expert, :, :pb.shape[1]] = pb * (s / scale)
        return Term(module, "experts", part, a, b, scale, keys)
    if len(entries) == 1:
        place, a, b, scale, _ = entries[0]
        a, b = _drop_zero_ranks(a, b) if place.rows is not None and place.kind != "experts" else (a, b)
        return Term(module, place.kind, part, a.contiguous(), b.contiguous(), scale, keys)
    entries = sorted(entries, key=lambda e: e[0].slot)
    if len(entries) != first.slots:
        raise AdapterRefused(f"The adapter has {len(entries)} of the {first.slots} parts of {module}.")
    scale = entries[0][3]
    a_list = [e[1] for e in entries]
    b_list = [e[2] * (e[3] / scale) for e in entries]
    same_a = all(x.shape == a_list[0].shape and torch.equal(x, a_list[0]) for x in a_list[1:])
    a = a_list[0] if same_a else torch.cat(a_list, dim=-2)
    b = _join_b(b_list, same_a, module, names)
    return Term(module, first.kind, part, a.contiguous(), b.contiguous(), scale, keys)


@dataclass
class SavedWeight:
    """A whole module copy of an adapter (Saved) with its values: the base module (Place.module), its kind (Place.kind),
    the weight in the checkpoint's layout and the file's type ([out, in]; the embedding [vocab, hidden]), the bias FP32
    [out] or None, the file key, and rows: for trainable tokens, the token rows (int64) that the weight's rows replace
    (None: the weight is the whole module). A trained bias alone (PEFT bias "all" or "lora_only") has no weight."""

    module: str
    kind: str
    weight: torch.Tensor | None
    bias: torch.Tensor | None
    key: str
    rows: torch.Tensor | None = None
    part: str = ""
    """Routed experts (kind "experts"): the projection part (gate_up or down of fused experts, [experts, out, in];
    gate, up, down, w1 or w2 of one expert)."""
    expert: int | None = None
    """Routed experts: the expert of a per-expert copy (None: all of them, fused)."""


def load_saved(plan: Plan, fetch) -> list[SavedWeight]:
    """The SavedWeights of a plan's copies. fetch(key) gives a file tensor in its own type (FP16, BF16 or FP32): a
    weight keeps it (a copy of a large embedding then takes no FP32 copy in host memory), a bias becomes FP32."""
    import torch

    out = []
    for p in plan.saved:
        bias = _fp32(fetch(p.saved.bias)) if p.saved.bias else None
        rows = torch.tensor(p.saved.tokens, dtype=torch.int64) if p.saved.tokens else None
        weight = torch.as_tensor(fetch(p.saved.key)) if p.saved.key else None
        out.append(SavedWeight(p.place.module, p.place.kind, weight, bias, p.saved.key or p.saved.bias, rows,
                               p.place.part, p.place.expert))
    return out


@dataclass
class Adapter:
    """A read adapter: its name, path, file format (peft or gguf), the base model it names, its Terms, the SHA-256
    of its tensor file (a reload of changed weights under the same name has another digest) and its whole module
    copies (saved)."""

    name: str
    path: Path
    format: str
    base: str
    terms: list[Term]
    sha256: str
    saved: list[SavedWeight] = field(default_factory=list)
    invocation: tuple[int, ...] = ()
    """Activated LoRA (aLoRA): the invocation tokens; a request's tokens from the start of their last occurrence in
    the prompt on take the adapter (invocation_start), the earlier ones and all tokens of a prompt without them do
    not. Empty: a plain adapter."""

    def nbytes(self) -> int:
        """Bytes of the Terms' A and B as FP16."""
        return sum(2 * (t.a.numel() + t.b.numel()) for t in self.terms)


def invocation_start(prompt: list[int], invocation: tuple[int, ...]) -> int:
    """The first token of a request that an adapter with the invocation tokens invocation takes (PEFT
    calculate_alora_offsets): 0 for a plain adapter (no invocation tokens), the start of the last occurrence of the
    invocation sequence in the prompt, or -1 when the prompt has none (the adapter takes no token)."""
    if not invocation:
        return 0
    n = len(invocation)
    for i in range(len(prompt) - n, -1, -1):
        if tuple(prompt[i:i + n]) == invocation:
            return i
    return -1


def safetensors_header(path: str | Path) -> dict:
    """The header of a safetensors file ({key: {"dtype", "shape", "data_offsets"}}, without __metadata__)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def adapter_file(path: str | Path) -> tuple[str, Path]:
    """The format and tensor file of an adapter path: a PEFT folder (peft, its adapter_model.safetensors), a GGUF LoRA
    file, or a folder with one GGUF file (gguf); AdapterRefused for a PEFT folder with only a pickle file and for a
    path without an adapter."""
    p = Path(path)
    if p.is_file() and p.suffix == ".gguf":
        return "gguf", p
    if p.is_dir():
        if (p / WEIGHTS).is_file() and (p / CONFIG).is_file():
            return "peft", p / WEIGHTS
        if (p / PICKLE).is_file():
            raise AdapterRefused(f"{PICKLE} is a pickle file, which can run code when it loads. seventy reads "
                                 f"{WEIGHTS}: convert the adapter with PEFT (save_pretrained with "
                                 "safe_serialization=True).")
        ggufs = sorted(p.glob("*.gguf"))
        if len(ggufs) == 1:
            return "gguf", ggufs[0]
    raise AdapterRefused(f"{p} is not a LoRA adapter: no {CONFIG} with {WEIGHTS}, and not one GGUF file.")


def _opened(path: str | Path, family, raw: dict):
    """(format, tensor file, Plan, the open GGUFFile or None, NameMap) of the adapter at path for a model of family."""
    names = family.lora_names(raw)
    if names is None:
        raise AdapterRefused(f"LoRA adapters do not run with {family.display_name} models.")
    fmt, file = adapter_file(path)
    if fmt == "peft":
        config = json.loads((file.parent / CONFIG).read_text())
        plan = plan_peft(config, safetensors_header(file), names)
        tied_head(plan, raw, names)
        problem = vocab_problem(plan, raw)
        if problem:
            raise AdapterRefused(problem)
        return fmt, file, plan, None, names
    from .gguf import GGUFFile

    g = GGUFFile(file, tokenizer=False)
    tensors = {n: (t.shape, t.type) for n, t in g.tensors.items()}
    return fmt, file, plan_gguf(g.metadata, tensors, names, family.gguf_architectures), g, names


def plan(path: str | Path, family, raw: dict) -> Plan:
    """The Plan of the adapter at path for a model of family with the raw configuration raw, from the file's header
    only (no tensor data): AdapterRefused with the reason when seventy cannot apply it in full."""
    return _opened(path, family, raw)[2]


def read(path: str | Path, family, raw: dict, name: str | None = None) -> Adapter:
    """Read the adapter at path for a model of family with the raw configuration raw (config.json, or the family's
    folder_config): AdapterRefused with the reason when seventy cannot apply it in full."""
    fmt, file, plan, g, names = _opened(path, family, raw)
    if fmt == "peft":
        from safetensors import safe_open

        with safe_open(str(file), framework="pt") as f:
            terms = load(plan, lambda key: f.get_tensor(key).float(), names)
            saved = load_saved(plan, f.get_tensor)
    else:
        shapes = {i.pair.a: i.pair.a_shape for i in plan.items} | {i.pair.b: i.pair.b_shape for i in plan.items}
        terms = load(plan, lambda key: g.tensors[key].dequantize().reshape(shapes[key]), names)
        saved = []
    label = name or (Path(path).stem if Path(path).is_file() else Path(path).name)
    if fmt == "peft":
        tokens = json.loads((file.parent / CONFIG).read_text()).get("alora_invocation_tokens") or ()
    else:
        tokens = g.metadata.get("adapter.alora.invocation_tokens")
        tokens = () if tokens is None else tokens
    return Adapter(label, Path(path), fmt, plan.base, terms, _sha256(file), saved,
                   tuple(int(t) for t in tokens))


def _ld(rank: int) -> int:
    """The length of a B row in GPU memory: the rank rounded up to a multiple of 4 (ops.kernels.lora_b_rows)."""
    return -(-rank // 4) * 4


def _by_values(entries: list[tuple[Planned, Place]]) -> bool:
    """Whether the layout of the Term of a module's pieces depends on the tensor values (_term): pairs that make one
    module up (one A or one A each) and the parts of a pair that the reader splits (their zero ranks)."""
    place = entries[0][1]
    return place.kind != "experts" and (len(entries) > 1 or place.rows is not None)


def _header_gpu_bytes(entries: list[tuple[Planned, Place]], experts: int) -> int:
    """GPU bytes of the Term of a module's pieces whose layout follows the header: per-expert modules stacked at
    their highest rank, or one pair with the B rows of its place."""
    item, place = entries[0]
    if place.expert is not None:
        r = max(i.rank for i, _ in entries)
        return 2 * experts * (r * item.pair.a_shape[-1] + item.pair.b_shape[-2] * _ld(r))
    b = math.prod(item.pair.b_shape)
    if place.rows is not None:
        b = b // item.pair.b_shape[-2] * (place.rows[1] - place.rows[0])
    return 2 * (math.prod(item.pair.a_shape) + b // max(item.rank, 1) * _ld(item.rank))


def _value_gpu_bytes(entries: list[tuple[Planned, Place]], fetch) -> int:
    """GPU bytes of the Term of a module's pieces whose layout depends on the tensor values, from those values with
    the rules of _term: pairs with one A (A once) or with one A each (their ranks one after the other, B
    block-diagonal); the part of a split pair without the ranks whose B rows are all zero (_drop_zero_ranks)."""
    item, place = entries[0]
    n_in = item.pair.a_shape[-1]
    if len(entries) == 1:
        b = fetch(item.pair.b)[place.rows[0]:place.rows[1]]
        keep = (b != 0).any(axis=0)
        r = int(keep.sum()) if keep.any() and not keep.all() else b.shape[-1]
        return 2 * (r * n_in + b.shape[0] * _ld(r))
    a = [fetch(i.pair.a) for i, _ in entries]
    r = a[0].shape[0] if all(x.shape == a[0].shape and np.array_equal(x, a[0]) for x in a[1:]) else \
        sum(x.shape[0] for x in a)
    rows = sum(p.rows[1] - p.rows[0] if p.rows is not None else i.pair.b_shape[-2] for i, p in entries)
    return 2 * (r * n_in + rows * _ld(r))


def _np_fetch(file: Path, plan: Plan, g):
    """fetch(key) for _value_gpu_bytes: a tensor of the adapter file as FP32 numpy values in PyTorch shape (g: the
    open GGUFFile, else a safetensors file of F32, F16 or BF16 tensors)."""
    shapes = {i.pair.a: i.pair.a_shape for i in plan.items} | {i.pair.b: i.pair.b_shape for i in plan.items}
    if g is not None:
        return lambda key: g.tensors[key].dequantize().reshape(shapes[key])
    header = safetensors_header(file)
    with open(file, "rb") as f:
        start = 8 + struct.unpack("<Q", f.read(8))[0]

    def fetch(key: str) -> np.ndarray:
        m = header[key]
        (a, z) = m["data_offsets"]
        raw = np.fromfile(file, np.uint8, z - a, offset=start + a)
        if m["dtype"] == "BF16":
            return ((raw.view("<u2").astype(np.uint32) << 16).view(np.float32)).reshape(m["shape"])
        return raw.view("<f4" if m["dtype"] == "F32" else "<f2").astype(np.float32).reshape(m["shape"])
    return fetch


_GPU_BYTES: dict[tuple, int] = {}


def gpu_bytes(path: str | Path, family, raw: dict) -> int:
    """GPU bytes of the adapter at path for a model of family on a GPU that holds all of it, as lora_runtime places
    it: A in FP16 and B in FP16 rows of the rank rounded up to 4, per Term. From the header, and from the tensors for
    the modules whose layout depends on their values (_by_values). The result is kept while the adapter's files keep
    their size and time."""
    fmt, file = adapter_file(path)
    files = (file, file.parent / CONFIG) if fmt == "peft" else (file,)
    key = (tuple((str(f.resolve()), f.stat().st_size, f.stat().st_mtime_ns) for f in files), family.name,
           json.dumps(raw, sort_keys=True, default=str))
    if key not in _GPU_BYTES:
        _, file, plan, g, names = _opened(path, family, raw)
        groups = list(plan.groups().values())
        total = sum(_header_gpu_bytes(e, names.experts) for e in groups if not _by_values(e))
        if any(_by_values(e) for e in groups):
            fetch = _np_fetch(file, plan, g)
            total += sum(_value_gpu_bytes(e, fetch) for e in groups if _by_values(e))
        total += sum(saved_bytes(p, p.place.kind == "norm" and family.lora_output_norm(p.place.module))
                     for p in plan.saved)
        if len(_GPU_BYTES) >= 64:
            _GPU_BYTES.clear()
        _GPU_BYTES[key] = total
    return _GPU_BYTES[key]


def saved_bytes(p: PlannedSaved, output: bool = False) -> int:
    """GPU bytes of a whole module copy when every row differs from the base (lora_runtime keeps the rows that
    differ): FP16 values, FP32 for a router, and the bias. A norm copy: FP32 values and bias, and its norm table
    (NORM_TABLE_ROWS FP32 rows) unless the copy applies to the norm's output (output: Family.lora_output_norm)."""
    if p.place.kind == "norm":
        rows = 1 + (0 if output else NORM_TABLE_ROWS)
        return 4 * rows * (math.prod(p.saved.shape) + (p.saved.shape[0] if p.saved.bias else 0))
    size = 4 if p.place.kind == "router" else 2
    if not p.saved.key:
        return 4 * p.saved.shape[0]
    return size * math.prod(p.saved.shape) + (4 * p.saved.shape[0] if p.saved.bias else 0)


def cpu_expert_bytes(path: str | Path, family, raw: dict, layers: frozenset[int]) -> int:
    """Host bytes of the copies that the MoE layers whose CPU computes the experts (--expert-compute cpu; layers: their
    indices) keep of the adapter at path (seventy.lora_host): A and B of the routed-expert Terms in FP16, without the
    rank padding of the GPU rows, for every expert, and its whole copies of routed experts in FP16 (when every
    expert's copy differs from the layer's weight). From the header."""
    if not layers:
        return 0
    _, _, plan, _, names = _opened(path, family, raw)
    total = 0
    for p in plan.saved:
        match = re.search(r"(?:^|\.)layers\.(\d+)\.", p.place.module)
        if p.place.kind == "experts" and match is not None and int(match.group(1)) in layers and p.saved.key:
            total += 2 * math.prod(p.saved.shape)
    for entries in plan.groups().values():
        item, place = entries[0]
        match = re.search(r"(?:^|\.)layers\.(\d+)\.", place.module)
        if place.kind != "experts" or match is None or int(match.group(1)) not in layers:
            continue
        if place.expert is not None:
            r = max(i.rank for i, _ in entries)
            total += 2 * names.experts * r * (item.pair.a_shape[-1] + item.pair.b_shape[-2])
            continue
        b = math.prod(item.pair.b_shape)
        if place.rows is not None:
            b = b // item.pair.b_shape[-2] * (place.rows[1] - place.rows[0])
        total += 2 * (math.prod(item.pair.a_shape) + b)
    return total


def merged_weight(weight: torch.Tensor, terms: list[Term], weights: list[float] | None = None) -> torch.Tensor:
    """The CPU reference of an adapted weight: FP32 W + sum of w_i * scale_i * B_i @ A_i ([out, in]; experts
    [E, out, in]; the embedding table [vocab, hidden])."""
    import torch

    out = weight.float().clone()
    for i, t in enumerate(terms):
        out += t.delta() * (1.0 if weights is None else weights[i])
    return out


def reference_forward(x: torch.Tensor, weight: torch.Tensor, terms: list[Term],
                      weights: list[float] | None = None) -> torch.Tensor:
    """The CPU reference of an adapted linear layer in FP32: x W^T + sum of w_i * scale_i * (x A_i^T) B_i^T, the
    order of the kernels (shrink, then expand)."""
    import torch

    x = x.float()
    y = x @ weight.float().T
    for i, t in enumerate(terms):
        u = x @ t.a.T
        y = y + (u @ t.b.T) * (t.scale * (1.0 if weights is None else weights[i]))
    return y


_LAYERED = re.compile(r"^(?P<stem>(?:[a-z_]+\.)*?(?:mtp_)?)(?P<layers>layers|blk)\.(?P<i>\d+)\.(?P<rest>.+)$")


def table_places(linear: dict, experts: dict | None = None, top: dict | None = None, fused: dict | None = None,
                 splits=None, joins: dict | None = None, orders: dict | None = None, index=None,
                 mtp: tuple[str, str, int | None] | None = None, suffix: str = ""):
    """A NameMap.peft or NameMap.gguf function from tables of a family. A file name is <stem>layers.N.<rest> (GGUF:
    blk.N.<rest>) or a name without a layer (top). suffix is the end that every file name has (GGUF: .weight).

    linear: {rest: (checkpoint rest, kind)}; experts: {rest: (checkpoint rest, part)}, where {e} in rest stands for the
    expert of a PEFT per-expert module; fused: {rest: checkpoint rest} of PEFT fused expert parameters; top: {name:
    (checkpoint name, kind)}; splits(rest, pair): [(checkpoint rest, kind, first row, end row[, part])] of a merged
    tensor, or None; joins: {rest: (checkpoint rest, kind, slot, slots)} of the tensors that make one module up; orders:
    {checkpoint rest: order name} (NameMap.order); index(i, checkpoint rest): the checkpoint layer of file layer i (as
    it is when None); mtp: (file stem of MTP layers or None, checkpoint stem, file layer of the MTP layer or None).
    A name that matches no table has no place (an empty list)."""
    experts, top, fused, joins, orders = experts or {}, top or {}, fused or {}, joins or {}, orders or {}
    per_expert = [(re.compile("^" + re.escape(k).replace(r"\{e\}", r"(\d+)") + "$"), v)
                  for k, v in experts.items() if "{e}" in k]
    whole = {k: v for k, v in experts.items() if "{e}" not in k}

    def places(name: str, pair: Pair) -> list[Place]:
        if suffix:
            if not name.endswith(suffix):
                return []
            name = name[: -len(suffix)]
        if name in top:
            target, kind = top[name]
            return [Place(target, kind)]
        m = _LAYERED.match(name)
        if m is None:
            return []
        stem, i, rest = m["stem"], int(m["i"]), m["rest"]
        prefix = ""
        if mtp is not None and ((mtp[0] is not None and stem == mtp[0]) or (mtp[2] is not None and i == mtp[2])):
            prefix, i = mtp[1], 0 if mtp[2] is not None else i
        elif stem:
            return []
        out = []

        def at(target: str) -> str:
            layer = i if index is None or prefix else index(i, target)
            return f"{prefix}layers.{layer}.{target}" if layer is not None else ""

        if rest in linear:
            target, kind = linear[rest]
            out = [Place(at(target), kind, order=orders.get(target, ""))]
        elif rest in whole:
            target, part = whole[rest]
            out = [Place(at(target), "experts", part)]
        elif rest in fused:
            out = [Place(at(fused[rest]), "experts", fused=True)]
        elif rest in joins:
            target, kind, slot, slots = joins[rest]
            out = [Place(at(target), kind, slot=slot, slots=slots, order=orders.get(target, ""))]
        elif splits is not None and (parts := splits(rest, pair)):
            out = [Place(at(t), kind, (p[0] if p else ""), rows=(a, b), order=orders.get(t, ""))
                   for t, kind, a, b, *p in parts]
        else:
            for rx, (target, part) in per_expert:
                e = rx.match(rest)
                if e is not None:
                    out = [Place(at(target), "experts", part, expert=int(e[1]))]
                    break
        return [p for p in out if p.module]

    return places


QWEN_VISION = re.compile(r"visual\.(blocks\.\d+\.(attn\.qkv|attn\.proj|mlp\.linear_fc1|mlp\.linear_fc2)|"
                         r"merger\.linear_fc[12])")
"""The projections of the Qwen vision tower (seventy.model.vision.VisionTower) that adapters can change, by their PEFT
names without the model prefix."""


INKLING_VISION = re.compile(r"visual\.(backbone\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|out_proj)|"
                            r"mlp\.(c_fc|c_proj))|proj_in|proj_out)")
"""The projections of the Inkling 2 vision tower (seventy.model.inkling_vision) by their PEFT names."""
NANO_VISION = re.compile(r"(vision_encoder\.transformer\.layers\.\d+\.(attention\.w[qkvo]|feed_forward\.w[123])|"
                         r"patch_merger\.merging_layer|vision_language_adapter\.w_(in|out)|"
                         r"vision_tower\.transformer\.layers\.\d+\.(attention\.[qkvo]_proj|"
                         r"feed_forward\.(gate|up|down)_proj)|multi_modal_projector\.(patch_merger\.merging_layer|"
                         r"linear_[12]))")
"""The projections of the Mistral 5 Nano (Pixtral) vision tower (seventy.model.pixtral) by their names in Mistral's
format and in transformers' (nano_vision_name gives the first)."""
_NANO_PORT = (("vision_tower.", "vision_encoder."), ("attention.q_proj", "attention.wq"),
              ("attention.k_proj", "attention.wk"), ("attention.v_proj", "attention.wv"),
              ("attention.o_proj", "attention.wo"), ("feed_forward.gate_proj", "feed_forward.w1"),
              ("feed_forward.up_proj", "feed_forward.w3"), ("feed_forward.down_proj", "feed_forward.w2"),
              ("multi_modal_projector.patch_merger.", "patch_merger."),
              ("multi_modal_projector.linear_1", "vision_language_adapter.w_in"),
              ("multi_modal_projector.linear_2", "vision_language_adapter.w_out"))


def nano_vision_name(name: str) -> str:
    """The Mistral-format name of a Nano vision projection given by its transformers name (or by its own)."""
    for old, new in _NANO_PORT:
        name = name.replace(old, new)
    return name


def with_vision(peft, pattern=QWEN_VISION, rename=None):
    """A NameMap.peft function that also places the vision tower's projections (pattern: their names; rename: the
    tower's name of a matched name, default the same) as kind "vision" Terms (LoraRuntime.vision_terms); other names
    as peft places them."""

    def places(name: str, pair: Pair) -> list[Place]:
        if pattern.fullmatch(name):
            return [Place(rename(name) if rename else name, "vision")]
        return peft(name, pair)

    return places


def head_order(heads: int, per: int, groups: int) -> np.ndarray:
    """The index that undoes a swap of the first two of three row groups: rows [groups, heads, per] in a file that
    the checkpoint holds as [heads, groups, per] (row i of the checkpoint is row order[i] of the file)."""
    return np.arange(heads * groups * per).reshape(groups, heads, per).transpose(1, 0, 2).reshape(-1)


def check_shapes(terms: list[Term], shape_of) -> None:
    """AdapterRefused when a Term does not fit its base weight. shape_of(module) gives the base weight's PyTorch shape
    ([out, in]; experts [E, out, in] of the part; embedding [vocab, hidden]) or None when the model has no such
    module (an adapter for another model)."""
    for t in terms:
        shape = shape_of(t.module) if not t.part else shape_of((t.module, t.part))
        if shape is None:
            raise AdapterRefused(f"The adapter changes {t.module}{'.' + t.part if t.part else ''}, which this model "
                                 "does not have. The adapter is for another model.")
        if t.kind == "embedding":
            want = (t.a.shape[-1], t.b.shape[0])
        elif t.kind == "experts":
            want = (t.a.shape[0], t.b.shape[1], t.a.shape[2])
        else:
            want = (t.b.shape[0], t.a.shape[1])
        if tuple(shape) != want:
            raise AdapterRefused(f"The adapter's {t.module}{'.' + t.part if t.part else ''} is {list(want)}, but the "
                                 f"model's weight is {list(shape)}. The adapter is for another model.")
