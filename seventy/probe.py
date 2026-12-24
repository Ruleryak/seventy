"""The GPU memory of a model's weights on one rank, measured before the engine starts.

The control panel plans the KV cache before it starts the engine. The size of the checkpoint files divided by the
GPUs is not the memory the weights take: some weights are copied on every GPU (the hyper-connections and the router
of Qwen4-Exp models, an indexer, the KV heads of tensor-parallel ranks that share a head), some formats grow on the
GPU (NVFP4 scales that the checkpoint compresses, FP8 weights that the engine keeps in FP16, GGUF tensors that it
dequantizes), and the MTP layer's experts never leave the GPU. As llama.cpp sizes its buffers with a dry run of its
loader, probe() builds what rank 0 builds (the first layers up to one of each kind, the embeddings and the output
head, the vision tower, the MTP layer) with the engine's own loader on one GPU, and measures each part.
memory.probe_weights scales the measurement to all layers and to a share of experts in host memory.

  python -m seventy.probe MODEL TP [--no-vision] [--mtp]   (prints the measurement as JSON)
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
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


def _cuda_bytes(obj, seen: set) -> int:
    """Bytes of the GPU storages reachable from obj (attributes, lists, tuples, dicts), each storage counted once."""
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    if isinstance(obj, torch.Tensor):
        if not obj.is_cuda:
            return 0
        key = ("storage", obj.untyped_storage().data_ptr())
        if key in seen:
            return 0
        seen.add(key)
        return obj.untyped_storage().nbytes()
    if isinstance(obj, (list, tuple)):
        return sum(_cuda_bytes(x, seen) for x in obj)
    if isinstance(obj, dict):
        return sum(_cuda_bytes(x, seen) for x in obj.values())
    if hasattr(obj, "__dict__") and not isinstance(obj, type):
        return sum(_cuda_bytes(v, seen) for v in vars(obj).values())
    return 0


def layer_kind(cfg, i: int) -> str:
    """The kind of layer i for the probe, from the model's family (families.Family.layer_kind): for the qwen family
    its mixer type, and "+ple" for a Qwen4-Exp layer with n-gram embeddings."""
    from . import families

    return families.of(cfg).layer_kind(cfg, i)


def build_rank0(model_path: str, tp: int, layers: int | None = None, vision: bool = True, offload: float = 0.0,
                device: str = "cuda:0"):
    """(model, bytes it allocated on device): rank 0's shard of model_path for tp GPUs, built as the engine builds it
    (worker.load_shard) without the process group, with the first `layers` layers (None: all) and the share
    `offload` of the routed experts in host memory."""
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
def probe(model_path: str, tp: int, vision: bool = True, mtp: bool = False, device: str = "cuda:0") -> dict:
    """Rank 0's GPU bytes of model_path split over tp GPUs, measured by building the first k layers, up to one of each
    kind (layer_kind), with the engine's loader, without experts in host memory. A layer's bytes are what the
    allocator gives for it, which is more than its tensors (a large block whose rest is under 1 MiB is not split):
    a second build of 2k layers gives the allocated bytes of k layers, which the tensors of each kind divide. Returns
    base (embeddings, head and the other model parts), vision, mtp (the MTP layer as a drafter, when asked and
    present; for GGUF models also mtp_q2_0, with its experts in Q2_0 as --mtp-experts q2_0 stores them), per layer
    kind its bytes, its routed experts' bytes (0 when the layer's experts cannot leave the GPU: an MLP whose
    offloadable is False) and the routed experts per rank, and the count of each kind in the model. For a GGUF model
    also the kind of each layer and, from the file headers, each layer's other tensors and routed experts in bytes
    over those of the measured layer of its kind (other_scale, expert_scale). For a MoE model also the bytes of each
    host array of the prefill banks per layer, from the file headers (memory.bank_arrays)."""
    from .config import has_mtp, is_gguf_folder, load_config
    from .engine.engine import make_drafter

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
    if more > layers:
        model, total_more = build_rank0(model_path, tp, more, vision, 0.0, device)
        seen: set = set()
        walked = [_cuda_bytes(layer, seen) for layer in model.layers]
        del model
        gc.collect()
        torch.cuda.empty_cache()
    model, total = build_rank0(model_path, tp, layers, vision, 0.0, device)
    seen = set()
    vision_bytes = _cuda_bytes(model.vision, seen) if model.vision is not None else 0
    per_kind, experts, alpha, per_rank = {}, {}, {}, 0
    for i, layer in enumerate(model.layers):
        per_kind.setdefault(kinds[i], _cuda_bytes(layer, seen))
    for k, i in first.items():
        mlp = getattr(model.layers[i], "mlp", None)
        stacks = 0
        movable = mlp is not None and getattr(mlp, "e1", None) is not None and getattr(mlp, "offloadable", True)
        if movable and getattr(mlp, "gguf", None):
            stacks = _cuda_bytes([w for w, *_ in mlp.gguf.values()], set())
            stacks += _cuda_bytes([s for w, s in (("gate_up", mlp.gate_up), ("down", mlp.down)) if w not in mlp.gguf],
                                  set())
            per_rank = mlp.e1 - mlp.e0
        elif movable and getattr(mlp, "gate_up", None) is not None:
            stacks = _cuda_bytes((mlp.gate_up, mlp.down), set())
            per_rank = mlp.e1 - mlp.e0
        experts[k] = stacks
        alpha[k] = sum(s.gemm.alpha.nbytes for w, s in (("gate_up", mlp.gate_up), ("down", mlp.down))
                       if getattr(s, "gemm", None) is not None and w not in (getattr(mlp, "gguf", None) or {})) \
            if stacks else 0
    if total_more is not None and sum(walked[layers:]):
        scale = (total_more - total) / sum(walked[layers:])
        per_kind = {k: int(v * scale) for k, v in per_kind.items()}
    built = sum(per_kind[kinds[i]] for i in range(layers))
    base = total - vision_bytes - built
    mtp_bytes = mtp_q2_0 = 0
    if mtp and has_mtp(model_path):
        torch.cuda.synchronize(dev)
        before = torch.cuda.memory_allocated(dev)
        drafter = make_drafter("mtp:3", str(model_path), model, dev, torch.float16, model.par)
        torch.cuda.synchronize(dev)
        mtp_bytes = torch.cuda.memory_allocated(dev) - before
        del drafter
        if is_gguf_folder(Path(model_path)):
            from .model import moe

            gc.collect()
            torch.cuda.empty_cache()
            kept, moe.MTP_EXPERTS = moe.MTP_EXPERTS, "q2_0"
            try:
                before = torch.cuda.memory_allocated(dev)
                drafter = make_drafter("mtp:3", str(model_path), model, dev, torch.float16, model.par)
                torch.cuda.synchronize(dev)
                mtp_q2_0 = torch.cuda.memory_allocated(dev) - before
                del drafter
            finally:
                moe.MTP_EXPERTS = kept
    out = {"version": PROBE_VERSION, "seventy": __version__, "tp": tp, "vision": vision_bytes, "base": base,
           "mtp": mtp_bytes, "mtp_q2_0": mtp_q2_0, "layer": per_kind, "experts": experts, "alpha": alpha,
           "experts_per_rank": per_rank, "count": {k: kinds.count(k) for k in first}, "layers_built": layers}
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

    print(json.dumps(probe(resolve(a.model, draft_mtp=a.mtp, vision=not a.no_vision), a.tp, not a.no_vision, a.mtp)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
