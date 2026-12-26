"""The GPU memory of a model's weights on one rank, measured before the engine starts.

The control panel plans the KV cache before it starts the engine. The size of the checkpoint files divided by the
GPUs is not the memory the weights take: some weights are copied on every GPU (the hyper-connections and the router
of Qwen4-Exp models, an indexer, the KV heads of tensor-parallel ranks that share a head), some formats grow on the
GPU (NVFP4 scales that the checkpoint compresses, FP8 weights that the engine keeps in FP16, GGUF tensors that it
dequantizes), and the MTP layer's experts never leave the GPU. As llama.cpp sizes its buffers with a dry run of its
loader, probe() builds what rank 0 builds (the first layers up to one of each kind, the embeddings and the output
head, the vision tower, the MTP layer) with the engine's own loader and allocator settings on one GPU, and measures
each part.
memory.probe_weights scales the measurement to all layers and to a share of experts in host memory.

  python -m seventy.probe MODEL TP [--no-vision] [--mtp]   (prints the measurement as JSON)
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import sys
from pathlib import Path

import torch

from . import __version__
from .expert_profiles import builtin_profile
from .memory import PROBE_VERSION
from .parallel import Parallel


@contextlib.contextmanager
def alone():
    """Collectives of rank 0 built without the process group (the probe runs one process for tp ranks): all_gather
    gives tp copies of this rank's tensor in one buffer of the real size, all_reduce gives the tensor itself. The
    probe measures memory only, so the values do not matter. A drafter that gathers its vocabulary parts when it
    loads (Inkling 2's DSpark drafter in mtp.safetensors) then loads in the probe as on rank 0 of the engine."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        yield
        return

    def gather(self, x):
        x = x.contiguous()
        out = x.repeat(self.size, *([1] * (x.dim() - 1))) if self.size > 1 else x.clone()
        return out.view(self.size, *x.shape).unbind(0)

    def reduce(self, x):
        return x

    kept = Parallel.all_gather, Parallel.all_reduce
    Parallel.all_gather, Parallel.all_reduce = gather, reduce
    try:
        yield
    finally:
        Parallel.all_gather, Parallel.all_reduce = kept


def _tensors(obj, seen: set, device_type: str = "cuda"):
    """The tensors on devices of device_type reachable from obj (attributes, lists, tuples, dicts), each object once."""
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, torch.Tensor):
        if obj.device.type == device_type:
            yield obj
        return
    if isinstance(obj, (list, tuple)):
        items = obj
    elif isinstance(obj, dict):
        items = obj.values()
    elif hasattr(obj, "__dict__") and not isinstance(obj, type):
        items = vars(obj).values()
    else:
        return
    for x in items:
        yield from _tensors(x, seen, device_type)


def _device_bytes(obj, seen: set, device_type: str = "cuda") -> int:
    """Bytes of the storages on devices of device_type reachable from obj (_tensors), each storage counted once:
    a storage whose key ("storage", its address) is in seen counts 0."""
    total = 0
    for t in _tensors(obj, seen, device_type):
        key = ("storage", t.untyped_storage().data_ptr())
        if key not in seen:
            seen.add(key)
            total += t.untyped_storage().nbytes()
    return total


def _allocated(dev: torch.device) -> int:
    """The bytes that the caching allocator gives out on dev, after the work queued there."""
    torch.cuda.synchronize(dev)
    return torch.cuda.memory_allocated(dev)


def _kept_storages(obj, device_type: str):
    """A function that gives the storage keys (_device_bytes) of the tensors reachable from obj (and of the tensors
    that their views come from) that are still alive when it is called: after obj is deleted, the buffers that
    outlive the model, such as the workspaces that the kernels keep for each device (kernels.hc_split_work)."""
    import weakref

    refs = []
    for t in _tensors(obj, set(), device_type):
        refs.append(weakref.ref(t))
        if t._base is not None:
            refs.append(weakref.ref(t._base))

    def alive() -> set:
        return {("storage", t.untyped_storage().data_ptr()) for t in (r() for r in refs) if t is not None}

    return alive


@contextlib.contextmanager
def engine_allocator():
    """New GPU memory from PyTorch's CUDA allocator with the settings of the engine (memory.engine_alloc_conf:
    expandable segments by default) while the context is open, then with those of the environment again (PyTorch's
    defaults without PYTORCH_CUDA_ALLOC_CONF). Memory that the allocator holds and nothing uses goes back to the GPU
    first, so that the build takes new memory."""
    from .memory import engine_alloc_conf

    gc.collect()
    torch.cuda.empty_cache()
    torch._C._accelerator_setAllocatorSettings(engine_alloc_conf())
    try:
        yield
    finally:
        torch._C._accelerator_setAllocatorSettings(os.environ.get("PYTORCH_CUDA_ALLOC_CONF",
                                                                  "expandable_segments:False"))


def layer_kind(cfg, i: int) -> str:
    """The kind of layer i for the probe, from the model's family (families.Family.layer_kind): for the qwen family
    its mixer type, and "+ple" for a Qwen4-Exp layer with n-gram embeddings."""
    from . import families

    return families.of(cfg).layer_kind(cfg, i)


def build_rank0(model_path: str, tp: int, layers: int | None = None, vision: bool = True, offload: float = 0.0,
                device: str = "cuda:0"):
    """(model, bytes it allocated on device): rank 0's shard of model_path for tp GPUs, built as the engine builds it
    (worker.load_shard, with the engine's allocator settings: engine_allocator) without the process group, with the
    first `layers` layers (None: all) and the share `offload` of the routed experts in host memory."""
    from . import families, memory
    from .checkpoint import Checkpoint
    from .config import load_config
    from .model import moe
    from .parallel import Parallel

    cfg = load_config(Path(model_path))
    moe.EXPERT_OFFLOAD, moe.EXPERT_POOL, moe.EXPERT_COUNT = offload, memory.expert_pool(cfg), False
    moe.EXPERT_PROFILE = builtin_profile(cfg.text) if offload > 0 else None
    dev = torch.device(device)
    torch.cuda.set_device(dev)
    with engine_allocator():
        torch.empty(1, device=dev)
        torch.cuda.synchronize(dev)
        start = torch.cuda.memory_allocated(dev)
        with Checkpoint(Path(model_path)) as ckpt:
            family = families.of(cfg)
            model = family.text_model(cfg)(cfg, ckpt, dev, torch.float16, par=Parallel(0, tp), layers=layers)
            model.vision = None
            if vision and cfg.vision is not None:
                model.vision = family.vision_tower(cfg, ckpt, dev, Parallel(0, tp))
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        return model, torch.cuda.memory_allocated(dev) - start


@alone()
def _drafter_bytes(model_path, model, dev, experts: str = "model", offload: float = 0.0) -> int:
    """GPU bytes of the MTP drafter of model_path for model on dev with moe.MTP_EXPERTS experts and moe.EXPERT_OFFLOAD
    offload (the MTP layer's own experts stay on the GPU: offload only sets their count, qwen.mtp_layer_experts)."""
    from .engine.engine import make_drafter
    from .model import moe

    gc.collect()
    torch.cuda.empty_cache()
    kept = moe.MTP_EXPERTS, moe.EXPERT_OFFLOAD
    moe.MTP_EXPERTS, moe.EXPERT_OFFLOAD = experts, offload
    try:
        with engine_allocator():
            before = torch.cuda.memory_allocated(dev)
            drafter = make_drafter("mtp:3", str(model_path), model, dev, torch.float16, model.par)
            torch.cuda.synchronize(dev)
            used = torch.cuda.memory_allocated(dev) - before
            del drafter
        return used
    finally:
        moe.MTP_EXPERTS, moe.EXPERT_OFFLOAD = kept


def probe(model_path: str, tp: int, vision: bool = True, mtp: bool = False, device: str = "cuda:0") -> dict:
    """Rank 0's GPU bytes of model_path split over tp GPUs, measured by building the first k layers, up to one of each
    kind (layer_kind), with the engine's loader and allocator settings (engine_allocator), without experts in host
    memory. A layer's bytes are what the allocator gives for it, which can be more than its tensors (a large block
    whose rest is under 1 MiB is not split):
    a second build of 2k layers gives the allocated bytes of k layers, which the tensors of each kind divide. The
    buffers that stay allocated after the 2k-layer model is deleted (the workspaces that the kernels keep for a
    device, which all layers share, such as kernels.hc_split_work; the k-layer build does not allocate them again)
    count once, in base: not in the bytes of the layer that refers to them first, and not in the bytes of k layers.
    Returns base (embeddings, head and the other model parts), vision, mtp (the MTP layer as a drafter, when asked and
    present; for GGUF models also mtp_q2_0, with its experts in Q2_0 as --mtp-experts q2_0 stores them, and when the
    MTP layer loads another count of experts with --expert-offload, mtp_offload and mtp_q2_0_offload), per layer
    kind its bytes, its routed experts' bytes (0 when the layer's experts cannot leave the GPU: an MLP whose
    offloadable is False) and the routed experts per rank, and the count of each kind in the model. For a GGUF model
    also the kind of each layer and, from the file headers, each layer's other tensors and routed experts in bytes
    over those of the measured layer of its kind (other_scale, expert_scale). For a MoE model also the bytes of each
    host array of the prefill banks per layer, from the file headers (memory.bank_arrays)."""
    from . import families
    from .config import has_mtp, is_gguf_folder, load_config

    cfg = load_config(Path(model_path))
    count = len(cfg.text.layer_types)
    kinds = [layer_kind(cfg, i) for i in range(count)]
    first = {}
    for i, k in enumerate(kinds):
        first.setdefault(k, i)
    layers = max(first.values()) + 1
    dev = torch.device(device)
    more = min(count, 2 * layers)
    total_more = None
    outlived: set = set()
    persistent = 0
    if more > layers:
        gc.collect()
        before = _allocated(dev)
        model, total_more = build_rank0(model_path, tp, more, vision, 0.0, device)
        seen: set = set()
        walked = [_device_bytes(layer, seen, dev.type) for layer in model.layers]
        alive = _kept_storages(model, dev.type)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        persistent = _allocated(dev) - before
        outlived = alive()
    model, total = build_rank0(model_path, tp, layers, vision, 0.0, device)
    seen = set(outlived)
    vision_bytes = _device_bytes(model.vision, seen, dev.type) if model.vision is not None else 0
    per_kind, experts, alpha, per_rank = {}, {}, {}, 0
    for i, layer in enumerate(model.layers):
        per_kind.setdefault(kinds[i], _device_bytes(layer, seen, dev.type))
    for k, i in first.items():
        mlp = getattr(model.layers[i], "mlp", None)
        stacks = 0
        movable = mlp is not None and getattr(mlp, "e1", None) is not None and getattr(mlp, "offloadable", True)
        if movable and getattr(mlp, "gguf", None):
            stacks = _device_bytes([w for w, *_ in mlp.gguf.values()], set(), dev.type)
            stacks += _device_bytes([s for w, s in (("gate_up", mlp.gate_up), ("down", mlp.down))
                                     if w not in mlp.gguf], set(), dev.type)
            per_rank = mlp.e1 - mlp.e0
        elif movable and getattr(mlp, "gate_up", None) is not None:
            stacks = _device_bytes((mlp.gate_up, mlp.down), set(), dev.type)
            per_rank = mlp.e1 - mlp.e0
        experts[k] = stacks
        alpha[k] = sum(s.gemm.alpha.nbytes for w, s in (("gate_up", mlp.gate_up), ("down", mlp.down))
                       if getattr(s, "gemm", None) is not None and w not in (getattr(mlp, "gguf", None) or {})) \
            if stacks else 0
    if total_more is not None and sum(walked[layers:]):
        scale = (total_more - persistent - total) / sum(walked[layers:])
        per_kind = {k: int(v * scale) for k, v in per_kind.items()}
    built = sum(per_kind[kinds[i]] for i in range(layers))
    base = total + persistent - vision_bytes - built
    mtp_bytes = mtp_q2_0 = mtp_offload = mtp_q2_0_offload = 0
    if mtp and has_mtp(model_path):
        mtp_bytes = _drafter_bytes(model_path, model, dev)
        if is_gguf_folder(Path(model_path)):
            mtp_q2_0 = _drafter_bytes(model_path, model, dev, experts="q2_0")
            fam = families.of(cfg)
            if fam.mtp_experts(model_path) != fam.mtp_experts(model_path, 1.0):
                mtp_offload = _drafter_bytes(model_path, model, dev, offload=1.0)
                mtp_q2_0_offload = _drafter_bytes(model_path, model, dev, experts="q2_0", offload=1.0)
    out = {"version": PROBE_VERSION, "seventy": __version__, "tp": tp, "vision": vision_bytes, "base": base,
           "mtp": mtp_bytes, "mtp_q2_0": mtp_q2_0, "layer": per_kind, "experts": experts, "alpha": alpha,
           "experts_per_rank": per_rank, "count": {k: kinds.count(k) for k in first}, "layers_built": layers}
    if mtp_offload:
        out.update(mtp_offload=mtp_offload, mtp_q2_0_offload=mtp_q2_0_offload)
    if cfg.text.is_moe:
        from .memory import bank_arrays

        out["bank_arrays"] = bank_arrays(model_path, cfg)
    sizes = gguf_layer_bytes(model_path, count)
    if sizes is not None:
        ratio = lambda v, i: v[i] / v[first[kinds[i]]] if v[first[kinds[i]]] else 1.0
        other = [t - e for t, e in zip(*sizes)]
        out.update(kinds=kinds, other_scale=[ratio(other, i) for i in range(count)],
                   expert_scale=[ratio(sizes[1], i) for i in range(count)])
    return out


def gguf_layer_bytes(model_path: str, count: int) -> tuple[list[int], list[int]] | None:
    """(bytes of all tensors, bytes of the routed experts) of each layer (blk.N.*) in the model files of a GGUF
    folder, else None: GGUF models can store each layer in other formats (mixed precision), so that the probe's first
    layer of a kind does not give the size of the others."""
    from .config import is_gguf_folder
    from .gguf import header, model_files

    if not is_gguf_folder(Path(model_path)):
        return None
    total, experts = [0] * count, [0] * count
    for f in model_files(model_path)[0]:
        for name, _, _, nbytes in header(f).tensors:
            parts = name.split(".")
            if parts[0] == "blk" and parts[1].isdigit() and int(parts[1]) < count:
                total[int(parts[1])] += nbytes
                if "_exps" in name:
                    experts[int(parts[1])] += nbytes
    return total, experts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m seventy.probe", description=__doc__.split("\n\n")[0])
    ap.add_argument("model")
    ap.add_argument("tp", type=int)
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--mtp", action="store_true")
    a = ap.parse_args(argv)
    from .hub import resolve
    from .memory import ENGINE_ALLOC_CONF

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", ENGINE_ALLOC_CONF)

    print(json.dumps(probe(resolve(a.model, draft_mtp=a.mtp, vision=not a.no_vision), a.tp, not a.no_vision, a.mtp)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
