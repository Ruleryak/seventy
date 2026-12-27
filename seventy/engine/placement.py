"""Where the routed experts of a loaded model are: the engine's start line (say), from the MoE layers of
model.layers (each layer's mlp) as the loader left them.

The line (docs/ADVANCED.md) is PREFIX, then groups of layers separated by " | ", in the order of their first layer:

    WHERE LAYERS FORMATS[ HOSTED/EXPERTS slots SLOTS][ pool POOL]

- WHERE: gpu (every routed expert of the layers in GPU memory), host (HOSTED of the EXPERTS experts of each GPU in
  host memory: the share of --expert-offload and the experts that take turns in the SLOTS GPU slots; the GPU computes
  them from a copy in a slot, else it reads them over PCIe) or cpu (HOSTED of EXPERTS in host memory; the CPU
  computes them in decode steps, prompt steps read them over PCIe; POOL: the GPU expert pool slots, when the layer
  has a pool). The other EXPERTS - HOSTED experts stay in GPU memory.
- LAYERS: the layer numbers of the model (GGUF block numbers), as ranges a-b joined by commas.
- FORMATS: the expert formats as the GPU kernels read them, joined by "+": GGUF types (Q4_K, Q5_0, IQ3_S, ...; also
  for experts that load as 32-row or 8-row tiles or planes, and F32, F16 or BF16 for GGUF float experts, which the
  GPU holds in FP16), NVFP4, MXFP4 (repacked with one scale per 32 values), FP8, FP16, BF16 or FP32 (16- and 32-bit
  stacks), MXFP8.
- The counts are those of the first GPU: with tensor parallel, each GPU holds about its share of each layer's experts.

The MTP layer's experts are not in the line (they stay on the GPUs)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

PREFIX = "seventy: expert placement: "
"""The start of the line (say)."""
WIDE_NAMES = {torch.float16: "FP16", torch.bfloat16: "BF16", torch.float32: "FP32"}
"""Format names of 16- and 32-bit expert stacks."""


@dataclass(frozen=True)
class LayerPlace:
    """Where the routed experts of one MoE layer are (layer_place)."""

    layer: int
    """The index in model.layers."""
    where: str
    """gpu, host or cpu (module docstring)."""
    formats: tuple[str, ...]
    """The expert formats, sorted."""
    experts: int
    """The layer's experts on this GPU."""
    hosted: int
    """Of them, the experts in host memory (with those that take turns in the GPU slots)."""
    slots: int
    """GPU slots for copies of the experts in host memory (moe.ExpertCache)."""
    pool: int = 0
    """GPU expert pool slots of a layer that the CPU computes."""


def _gguf_names() -> dict[str, str]:
    """The GGUF type of each tiled or planar type name of the GGUF kernels (kernels.GGUF_TILED, GGUF_IQ_TILED,
    GGUF_PLANAR)."""
    from ..ops import kernels

    tables = (kernels.GGUF_TILED, kernels.GGUF_IQ_TILED, kernels.GGUF_PLANAR)
    return {packed: kind for table in tables for kind, packed in table.items()}


def stack_format(stack) -> str | None:
    """The format of an expert stack (moe.ExpertStack, or the stand-in stack of GGUF blocks, which has none):
    FP8, MXFP8, the dtype of a 16- or 32-bit stack (weight, or bank when it is offloaded), NVFP4, or MXFP4 for NVFP4
    stacks with one scale per 32 values."""
    if stack is None:
        return None
    if getattr(stack, "fp8", None) is not None:
        return "FP8"
    if getattr(stack, "mx", None) is not None:
        return "MXFP8"
    wide = getattr(stack, "weight", None)
    if wide is None:
        wide = getattr(stack, "bank", None)
    if wide is not None:
        return WIDE_NAMES.get(wide.dtype, str(wide.dtype).removeprefix("torch."))
    if getattr(stack, "packed", None) is not None or (getattr(stack, "gemm", None) is not None
                                                       and getattr(stack, "nvfp4", False)):
        return "MXFP4" if getattr(stack, "scale_group", 16) == 32 else "NVFP4"
    return None


def layer_formats(mlp) -> tuple[str, ...]:
    """The sorted expert formats of a MoE layer: the GGUF types of its projections in GGUF blocks (mlp.gguf, with the
    tiled and planar names of the kernels mapped back), and the formats of its other stacks (stack_format)."""
    blocks = getattr(mlp, "gguf", None) or {}
    names = _gguf_names() if blocks else {}
    out = {names.get(kind, kind) for _, kind, *_ in blocks.values()}
    for which in ("gate_up", "down"):
        if which not in blocks:
            name = stack_format(getattr(mlp, which, None))
            if name is not None:
                out.add(name)
    return tuple(sorted(out))


def layer_place(layer: int, mlp) -> LayerPlace | None:
    """Where the routed experts of model.layers[layer].mlp are, or None when it is not a MoE layer with expert stacks
    (moe.MoE and its subclasses, moe.Inkling2MoE). The experts in host memory are those of the stacks' host_index;
    the CPU computes them when the layer has a CPU store (mlp.cpu), with a GPU expert pool (mlp.pool of the latent
    MoE, mlp.cpu_pool of the others)."""
    if mlp is None or getattr(mlp, "e1", None) is None or getattr(mlp, "gate_up", None) is None:
        return None
    stacks = [getattr(mlp, which, None) for which in ("gate_up", "down")]
    hosted = max(len(getattr(s, "host_index", None) or {}) for s in stacks)
    slots = max(int(getattr(s, "pool", 0) or 0) for s in stacks) if hosted else 0
    where = "gpu" if not hosted else "cpu" if getattr(mlp, "cpu", None) is not None else "host"
    store_pool = getattr(mlp, "pool", None) or getattr(mlp, "cpu_pool", None)
    pool = int(getattr(store_pool, "slots", 0) or 0) if where == "cpu" else 0
    return LayerPlace(layer, where, layer_formats(mlp), mlp.e1 - mlp.e0, hosted, slots, pool)


def expert_places(model) -> list[LayerPlace]:
    """layer_place of every MoE layer of model.layers, in layer order."""
    places = [layer_place(i, getattr(layer, "mlp", None)) for i, layer in enumerate(getattr(model, "layers", []))]
    return [p for p in places if p is not None]


def layer_ranges(layers: list[int]) -> str:
    """Sorted layer numbers as ranges joined by commas: [3, 4, 5, 7] -> "3-5,7"."""
    out, start, last = [], None, None
    for n in sorted(layers):
        if start is not None and n == last + 1:
            last = n
            continue
        if start is not None:
            out.append(f"{start}-{last}" if last > start else str(start))
        start = last = n
    if start is not None:
        out.append(f"{start}-{last}" if last > start else str(start))
    return ",".join(out)


def placement_line(places: list[LayerPlace]) -> str | None:
    """The start line of the module docstring for places (expert_places), or None without MoE layers. Layers with
    the same place, formats and counts form one group."""
    if not places:
        return None
    groups: dict[tuple, list[int]] = {}
    for p in places:
        groups.setdefault((p.where, p.formats, p.experts, p.hosted, p.slots, p.pool), []).append(p.layer)
    parts = []
    for (where, formats, experts, hosted, slots, pool), layers in sorted(groups.items(), key=lambda g: min(g[1])):
        text = f"{where} {layer_ranges(layers)} {'+'.join(formats) or '-'}"
        if where != "gpu":
            text += f" {hosted}/{experts} slots {slots}"
        if pool:
            text += f" pool {pool}"
        parts.append(text)
    return PREFIX + " | ".join(parts)


def say(model) -> None:
    """Print the placement line of a loaded model (rank 0's shard), if it has MoE layers."""
    line = placement_line(expert_places(model))
    if line is not None:
        print(line, flush=True)
