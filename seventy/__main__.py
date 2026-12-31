"""Command line: `seventy <command>`."""

from __future__ import annotations

import argparse
import platform
import sys

from . import __version__
from .families import KV_FORMATS


def cmd_info(args: argparse.Namespace) -> int:
    import os

    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    import torch

    from .ops import _lib

    print(f"seventy {__version__}")
    print(f"python {platform.python_version()}, torch {torch.__version__}, CUDA {torch.version.cuda}")
    try:
        from .panel.hardware import driver_version

        print(f"NVIDIA driver {driver_version()}")
    except Exception as e:
        print(f"NVIDIA driver: not found ({type(e).__name__}: {e})")
    if not torch.cuda.is_available():
        print("GPUs: none visible")
    else:
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            note = "" if (p.major, p.minor) == (7, 0) else " (not a V100: seventy does not run on this GPU)"
            print(f"GPU {i}: {p.name}, {p.total_memory / 2**30:.1f} GiB, sm{p.major}{p.minor}{note}")
        n = torch.cuda.device_count()
        if n > 1:
            missing = [f"{a}-{b}" for a in range(n) for b in range(a + 1, n)
                       if not (torch.cuda.can_device_access_peer(a, b) and torch.cuda.can_device_access_peer(b, a))]
            if missing:
                print(f"GPU peer access: none for {', '.join(missing)} (tensor parallel over these GPUs uses NCCL for "
                      f"every all-reduce, which is slower)")
            else:
                print("GPU peer access: all pairs (as the driver reports; the engine checks peer writes when it "
                      "starts)")
    if _lib.available():
        print(f"kernels: {_lib.path()} (ABI {_lib.ABI_VERSION})")
    else:
        try:
            _lib.lib()
        except Exception as e:
            print(f"kernels: not available: {e}")
    return 0


def cmd_check_model(args: argparse.Namespace) -> int:
    from .config import UnsupportedModel, is_gguf_folder, kernel_problems, load_config

    try:
        cfg = load_config(args.path)
        reasons = kernel_problems(cfg)
    except UnsupportedModel as e:
        reasons = e.reasons
    if reasons:
        print("seventy cannot serve this model:")
        for reason in reasons:
            print(f"  - {reason}")
        return 1
    t = cfg.text
    weights, vision = cfg.quant.method, "yes" if cfg.vision else "no"
    if is_gguf_folder(args.path):
        from collections import Counter

        from .gguf import folder_files, header

        kinds = Counter()
        for f in folder_files(args.path):
            for _, _, kind, nbytes in header(f).tensors:
                kinds[kind] += nbytes
        weights = "GGUF (most bytes in " + ", ".join(k for k, _ in kinds.most_common(3)) + ")"
        vision = ("yes (the vision projector file)" if cfg.vision
                  else "no (no vision projector file: a GGUF file with mmproj in its name)")
    if t.family == "qwen":
        kinds_text = f"{len(t.linear_layers)} Gated DeltaNet, {len(t.attention_layers)} attention"
    else:
        from collections import Counter

        kinds_text = ", ".join(f"{n} {kind}" for kind, n in Counter(t.layer_types).items())
    print(f"{cfg.architecture}: {t.num_layers} layers ({kinds_text}), hidden {t.hidden_size}, weights {weights}, "
          f"vision {vision}")
    return 0


def _gpu_problems(tp: int) -> list[str]:
    """Why the first tp visible GPUs cannot run the engine, from NVML (no CUDA context in this process). Empty
    when they can, or when NVML or the GPU ids are not available (the engine then finds the problems itself)."""
    import os

    from .panel.hardware import gpu_set_problems, inventory

    inv = inventory()
    if inv.error is not None:
        return []
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        ids = list(range(tp))
    else:
        parts = [p.strip() for p in visible.split(",") if p.strip()]
        if not all(p.isdigit() for p in parts):
            return []
        ids = [int(p) for p in parts]
        if len(ids) < tp:
            return [f"tensor parallel {tp} needs {tp} GPUs, but only {len(ids)} are given"]
        ids = ids[:tp]
    return gpu_set_problems(inv, ids)


def _vision_precision_problem(args: argparse.Namespace, cfg, model) -> str | None:
    """Why --vision-precision fp32 cannot apply to this model (resolved path model; the end of a sentence), or None
    (also for fp16, the default)."""
    if args.vision_precision == "fp16":
        return None
    from . import families, memory

    family = families.of(cfg)
    if args.vision_precision not in family.vision_precisions:
        return f"is not available for {family.display_name} (Mistral 5 Nano has it)"
    if args.no_vision:
        return "sets the precision of the vision tower, which --no-vision leaves out: give only one of them"
    if cfg.vision is None or not memory.vision_bytes(model, family.vision_prefixes):
        return "needs the vision tower, and this model folder has none (a GGUF build: add its vision projector file)"
    return None


def _lora_modules(items: list[str] | None, model: str, served: str) -> tuple[tuple | None, str | None]:
    """--lora-modules as ((name, path), ...) with each adapter checked against the model from its header
    (seventy.lora.plan), or (None, the problem); (None, None) without the option (LoRA off)."""
    if not items:
        return None, None
    import json
    from pathlib import Path

    from . import families, lora
    from .hub import ModelNotFound, adapter_name, resolve_lora

    raw = families.folder_config(Path(model)) or {}
    family = families.for_raw(raw)
    if lora.runtime_problem(family):
        return None, lora.runtime_problem(family)
    out: list[tuple[str, str]] = []
    for item in items:
        name, spec = None, item
        if item.lstrip().startswith("{"):
            try:
                given = json.loads(item)
                name, spec = str(given["name"]), str(given["path"])
            except (ValueError, KeyError, TypeError):
                return None, f"{item}: a JSON item needs a name and a path"
        elif "=" in item:
            name, spec = item.split("=", 1)
        try:
            path = resolve_lora(spec)
        except ModelNotFound as e:
            return None, str(e)
        name = name or adapter_name(spec, path)
        if not name or name in {n for n, _ in out}:
            return None, f"{item}: each adapter needs a name of its own"
        if name == served:
            return None, f"{item}: the adapter name {name} is the served model's name"
        try:
            lora.plan(path, family, raw)
        except lora.AdapterRefused as e:
            return None, f"adapter {name}: {e}"
        out.append((name, path))
    return tuple(out), None


def _kv_problem(kv: str | None, cfg, lora: bool) -> str | None:
    """Why the start cannot keep its KV cache in the chosen format kv (--kv-cache-dtype; None: the model's default,
    always taken) for the model cfg with LoRA adapters or without them (Family.start_kv_problem), else None."""
    from . import families

    return families.of(cfg).start_kv_problem(cfg, kv, lora) if kv is not None else None


def _mtp_experts_problem(args: argparse.Namespace, cfg, model, draft_model: str | None) -> str | None:
    """Why --mtp-experts q2_0 cannot apply to this model (resolved path model, drafter draft_model; the end of a
    sentence), or None (also for model, the default). moe.MoE requantizes the routed experts of the MTP layer of a
    GGUF build of a Qwen mixture-of-experts model (panel.models.MTP_Q2_FAMILIES); the MTP layers of the other
    families and of safetensors checkpoints load their experts as stored."""
    if args.mtp_experts == "model":
        return None
    from . import config, families
    from .panel.models import MTP_Q2_FAMILIES

    family = families.of(cfg)
    if family.name not in MTP_Q2_FAMILIES or not cfg.text.is_moe:
        return (f"is not available for {family.display_name}: its MTP layer loads its experts as stored (the GGUF "
                f"builds of the Qwen mixture-of-experts models have it)")
    if not config.is_gguf_folder(model):
        return "applies to the MTP layer of a GGUF build: this checkpoint loads its MTP experts as stored"
    if draft_model != "mtp":
        return "sets the experts of the MTP drafter: give --draft-model mtp with it"
    return None


def _cpu_experts_problem(args: argparse.Namespace, tp: int, cfg, model) -> str | None:
    """Why --expert-compute cpu cannot run with these options and this model (resolved path model; the end of a
    sentence), or None."""
    from . import families
    from .ops import cpu_experts

    if not args.expert_offload:
        return "computes the experts that --expert-offload keeps in host memory: give --expert-offload (0 to 1)"
    if not families.of(cfg).cpu_experts_model(cfg):
        from .memory import CPU_EXPERT_MODELS

        return f"is not available for this model (it is for {CPU_EXPERT_MODELS})"
    from pathlib import Path

    from .gguf import folder_files

    path = Path(model)
    gguf = any(f.suffix == ".gguf" for f in (folder_files(path) if path.is_dir() else [path]))
    from .memory import cpu_expert_quant

    if not gguf and not cpu_expert_quant(cfg):
        return ("needs a GGUF build, an NVFP4 checkpoint or Mistral's MXFP4 checkpoint of the model (with other "
                "checkpoints the experts would be twice in host memory)")
    if not cpu_experts.cpu_supported():
        return "needs a CPU with " + ", ".join(cpu_experts.CPU_FLAGS)
    from .memory import cpu_experts_type_problem

    problem = cpu_experts_type_problem(path)
    if problem:
        return f"{problem}; leave out --expert-compute cpu"
    return cpu_experts.load_problem()


_HELD: list[int] = []
"""The in-use locks that the engine holds for its life (seventy.inuse.hold_engine)."""


def cmd_engine(args: argparse.Namespace) -> int:
    """Start the engine and its API server. The PyTorch allocator uses expandable segments (less fragmentation, so the
    measured activation reserve holds); the process groups then keep NCCL from registering the buffers of collectives
    in CUDA graphs (distributed.nccl_environment)."""
    import json
    import os
    from pathlib import Path

    if args.gpus:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    from . import memory

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", memory.ENGINE_ALLOC_CONF)
    if args.gguf_int8:
        os.environ["SEVENTY_GGUF_INT8"] = "1"
    memory.set_expert_cache(args.expert_cache)
    memory.set_expert_cache_copy(args.expert_cache_copy)
    if args.mtp_tokens is not None and not 1 <= args.mtp_tokens <= 7:
        print(f"seventy: the MTP drafter drafts 1 to 7 tokens per step, not {args.mtp_tokens} (--mtp-tokens)",
              file=sys.stderr)
        return 1
    if not 0 < args.gpu_memory_utilization <= 1:
        print("seventy: --gpu-memory-utilization is a share from 0 to 1", file=sys.stderr)
        return 1
    if args.gpu_memory is not None and args.gpu_memory <= 0:
        print("seventy: --gpu-memory is a memory size in GiB above 0", file=sys.stderr)
        return 1
    if args.lora_memory is not None and args.lora_memory <= 0:
        print("seventy: --lora-memory is a size in GiB above 0", file=sys.stderr)
        return 1
    if args.dense_q8:
        os.environ["SEVENTY_DENSE_Q8"] = "1"
    if args.nano_fp8:
        os.environ["SEVENTY_NANO_FP8"] = "1"
    if args.mxfp8_rows:
        os.environ["SEVENTY_MXFP8_ROWS"] = "1"
    if args.repeatable:
        os.environ["SEVENTY_ROW_INVARIANT"] = "1"
        if args.gguf_int8:
            print("seventy: --repeatable keeps the GGUF products exact: --gguf-int8 picks its int8 products by the "
                  "step size", file=sys.stderr)
    os.environ["SEVENTY_NGRAM_TABLE"] = args.ngram_table
    if args.mtp_experts != "model":
        os.environ["SEVENTY_MTP_EXPERTS"] = args.mtp_experts
    if args.expert_prefetch:
        if not 1 <= args.expert_prefetch <= 8 or not args.expert_offload:
            print("seventy: --expert-prefetch takes 1 to 8 experts per layer and needs --expert-offload (it copies "
                  "experts from host memory)", file=sys.stderr)
            return 1
        if args.expert_disk:
            print("seventy: --expert-prefetch copies experts from host memory ahead of their step, and --expert-disk "
                  "reads them from the model files in the step that needs them; leave out one of them",
                  file=sys.stderr)
            return 1
        os.environ["SEVENTY_EXPERT_PREFETCH"] = str(args.expert_prefetch)
    from .api.server import ServerConfig, SettingsError, run
    from .config import (ENGINE_SAMPLING_KEYS, SAMPLING_KEYS, UnsupportedModel, has_mtp, kernel_problems,
                         load_config, loop_default_passes)
    from .engine.engine import EngineConfig
    from .hub import ModelNotFound, models_dir, resolve, resolve_loop_adapter, served_name

    tp = args.tensor_parallel or (len(args.gpus.split(",")) if args.gpus else 1)
    problems = _gpu_problems(tp)
    if problems:
        print("seventy cannot start on these GPUs:\n" + "\n".join(f"  - {p}" for p in problems), file=sys.stderr)
        return 1
    try:
        model = resolve(args.model, draft_mtp=args.draft_model == "mtp", vision=not args.no_vision)
        if model != args.model and Path(model).parent == models_dir():
            print(f"seventy: the model folder of {args.model}: {model}", file=sys.stderr)
        draft_model = (resolve(args.draft_model, "drafter") if args.draft_model and args.draft_model != "mtp"
                       else args.draft_model)
        loop_adapter = resolve_loop_adapter(args.loop_adapter) if args.loop_adapter else None
    except ModelNotFound as e:
        print(f"seventy: {e}", file=sys.stderr)
        return 1
    from .inuse import InUse, hold_engine

    try:
        _HELD.extend(hold_engine([model, draft_model, loop_adapter]))
    except InUse as e:
        print(f"seventy: {e}", file=sys.stderr)
        return 1
    for name, path in (("model", model), ("drafter", draft_model), ("loop adapter", loop_adapter)):
        if path and path != "mtp" and not Path(path).exists():
            print(f"seventy: the {name} {path} is gone (an update moved it?); start the engine again", file=sys.stderr)
            return 1
    passes = args.loop_passes or (loop_default_passes(loop_adapter) if loop_adapter else 1)
    loop = (loop_adapter, passes) if loop_adapter and passes > 1 else None
    try:
        cfg = load_config(model, yarn_factor=args.yarn_factor)
        reasons = []
        if loop is not None:
            try:
                cfg = load_config(model, yarn_factor=args.yarn_factor, loop=loop)
            except UnsupportedModel:
                raise
            except (OSError, ValueError, KeyError) as e:
                reasons = [f"the loop adapter {args.loop_adapter}: {e}"]
        reasons = reasons or kernel_problems(cfg)
    except UnsupportedModel as e:
        reasons = e.reasons
    except (OSError, ValueError, KeyError) as e:
        reasons = [f"{model}: {e}"]
    if reasons:
        print("seventy cannot serve this model:\n" + "\n".join(f"  - {r}" for r in reasons))
        return 1
    if args.expert_prefetch and not memory.can_prefetch(cfg, model):
        print("seventy: --expert-prefetch needs a mixture-of-experts model of the Qwen family whose experts can stay "
              "in host memory (NVFP4 or GGUF experts)", file=sys.stderr)
        return 1
    if args.expert_compute == "cpu":
        problem = _cpu_experts_problem(args, tp, cfg, model)
        if problem:
            print(f"seventy: --expert-compute cpu {problem}", file=sys.stderr)
            return 1
    problem = _vision_precision_problem(args, cfg, model)
    if problem:
        print(f"seventy: --vision-precision {args.vision_precision} {problem}", file=sys.stderr)
        return 1
    problem = _mtp_experts_problem(args, cfg, model, draft_model)
    if problem:
        print(f"seventy: --mtp-experts {args.mtp_experts} {problem}", file=sys.stderr)
        return 1
    problem = memory.disk_problem(cfg, model, args.expert_offload, args.expert_disk, args.expert_compute)
    if problem:
        print(f"seventy: --expert-disk {problem}", file=sys.stderr)
        return 1
    if draft_model == "mtp":
        if not has_mtp(model):
            print("seventy: --draft-model mtp needs a checkpoint with an MTP layer (mtp.* tensors)", file=sys.stderr)
            return 1
    if draft_model and draft_model != "mtp":
        bad = memory.drafter_problems(cfg, draft_model)
        if bad:
            print("seventy: this drafter does not fit the model:\n" + "\n".join(f"  - {p}" for p in bad),
                  file=sys.stderr)
            return 1
    shape = memory.DrafterShape.from_checkpoint(draft_model) if draft_model and draft_model != "mtp" else None
    problems = memory.split_problems(cfg, tp, shape)
    if problems:
        print(f"seventy cannot split the model over {tp} GPUs:\n" + "\n".join(f"  - {p}" for p in problems),
              file=sys.stderr)
        return 1
    served = args.served_model_name or served_name(args.model, model)
    lora_modules, problem = _lora_modules(args.lora_modules, model, served)
    if problem:
        print(f"seventy: --lora-modules {problem}", file=sys.stderr)
        return 1
    problem = _kv_problem(args.kv_cache_dtype, cfg, bool(lora_modules) or args.lora_memory is not None)
    if problem:
        print(f"seventy: --kv-cache-dtype {args.kv_cache_dtype}: {problem}", file=sys.stderr)
        return 1
    sampling = {k: getattr(args, k) for k in SAMPLING_KEYS + ENGINE_SAMPLING_KEYS if getattr(args, k) is not None}
    if args.generation_config not in ("auto", "vllm") and not (Path(args.generation_config)
                                                              / "generation_config.json").is_file():
        print(f"seventy: no generation_config.json in {args.generation_config}", file=sys.stderr)
        return 1
    engine = EngineConfig(
        model=model, max_num_seqs=args.max_num_seqs,
        max_model_len=min(args.max_model_len or cfg.text.max_context, cfg.text.max_context),
        gpu_memory_utilization=args.gpu_memory_utilization, prefill_budget=args.prefill_budget,
        gpu_memory_limit=int(args.gpu_memory * 2**30) if args.gpu_memory else None,
        activation_reserve_gib=args.activation_reserve,
        kv_dtype=args.kv_cache_dtype, tensor_parallel=tp, cuda_graphs=not args.no_cuda_graphs,
        draft_model=draft_model, mtp_tokens=args.mtp_tokens, prefix_cache=not args.no_prefix_cache,
        cache_entries=args.cache_entries, host_cache_gib=args.host_cache_gib, yarn_factor=args.yarn_factor,
        expert_offload=args.expert_offload, expert_profile=args.expert_profile, expert_compute=args.expert_compute,
        expert_disk=args.expert_disk, vision=not args.no_vision, vision_precision=args.vision_precision,
        max_image_pixels=args.max_image_pixels,
        loop_adapter=loop_adapter, loop_passes=passes, lora_modules=lora_modules, lora_memory_gib=args.lora_memory,
        exact_drafts=args.exact_drafts,
    )
    server = ServerConfig(
        engine=engine, served_model_name=served,
        api_key=args.api_key or os.environ.get("SEVENTY_API_KEY") or None,
        default_chat_template_kwargs=json.loads(args.default_chat_template_kwargs or "{}"),
        max_tokens_default=args.max_tokens_default, max_image_pixels=args.max_image_pixels,
        max_images_per_request=args.max_images_per_request, max_videos_per_request=args.max_videos_per_request,
        sampling=sampling, generation_config=args.generation_config,
    )
    try:
        run(server, args.host, args.port)
    except SettingsError as e:
        print(f"seventy: {e}", file=sys.stderr)
        return 1
    return 0


def cmd_update_model(args: argparse.Namespace) -> int:
    """Check a model of the Hugging Face cache (a snapshot folder or a model ID) or a GGUF folder that the panel made
    for files that changed on the Hub (seventy.panel.updates.check); with --fetch, download only these files."""
    from pathlib import Path

    from .hub import hub_cache, is_model_id
    from .inuse import InUse
    from .panel import updates
    from .panel.models import cache_snapshot

    path = Path(args.model).expanduser()
    if not path.is_dir() and is_model_id(args.model):
        found = cache_snapshot(hub_cache() / ("models--" + args.model.replace("/", "--")))
        if found is None:
            print(f"the Hugging Face cache has no snapshot of {args.model}")
            return 1
        path = found
    try:
        result = updates.check(path, args.endpoint)
    except updates.NoSource as e:
        print(f"seventy cannot check {path}: {e}")
        return 1
    except Exception as e:
        print(f"the update check failed: {type(e).__name__}: {e}")
        return 1
    size = lambda b: f"{b / 1e9:.2f} GB" if b >= 1e8 else f"{b / 1e6:.1f} MB" if b >= 1e5 else f"{b / 1e3:.1f} kB"
    print(path)
    for r in result["repos"]:
        print(f"  {r['repo']}: Hub revision {(r['hub'] or 'unknown')[:7]}, this machine "
              f"{', '.join(x[:7] for x in r['local'])}; {r['same']} files the same")
        for f in r["changed"] + r["added"]:
            print(f"    {'changed' if f in r['changed'] else 'new':8s}{size(f['bytes']):>10s}  {f['file']}")
        for name in r["gone"]:
            print(f"    gone (kept)         {name}")
        if r["note"]:
            print(f"    note: {r['note']}")
    if result["state"] == "incomplete":
        print(f"incomplete: the folder lacks {len(result['missing'])} files that it names, for example "
              f"{result['missing'][0]}; download the model again")
        return 1
    if result["state"] == "current":
        print("up to date")
        return 0
    print(f"{result['files']} files to fetch, {size(result['bytes'])}")
    if not args.fetch:
        print("seventy update-model --fetch downloads them")
        return 0
    from .panel.app import Prefs, default_home, move_saved_model
    from .panel.supervisor import Supervisor

    home = Path(args.home) if args.home else default_home()
    prefs = Prefs(home)
    dirs = prefs.load()["model_dirs"] + [str(home / "models")]
    try:
        out = updates.fetch(path, result, args.endpoint, None, dirs)
    except InUse as e:
        print(f"the update cannot run now: {e}")
        return 1
    except Exception as e:
        print(f"the update failed, the model stays as it was: {type(e).__name__}: {e}")
        return 1
    print(f"fetched {len(out['fetched'])} files; {len(out['removed'])} old files left the cache")
    if out["kept"]:
        print(f"the old revision stays: {out['kept']}")
    if out["path"] != str(path):
        print(f"the model is now in {out['path']}")
        if home.is_dir():
            move_saved_model(prefs, Supervisor(home), str(path), out["path"])
    return 0


def cmd_panel(args: argparse.Namespace) -> int:
    from pathlib import Path

    from .panel.app import run
    from .panel.planner import engine_gpu_memory

    if args.gpu_memory is not None:
        try:
            engine_gpu_memory(int(args.gpu_memory * 2**30))
        except ValueError as e:
            print(f"seventy: {e}", file=sys.stderr)
            return 1
    run(args.host, args.port, Path(args.home) if args.home else None, args.require_token, args.gpu_memory)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """The command line of seventy: its subcommands and their options (the control panel's tests compare the engine
    options with the panel's settings)."""
    from .memory import CPU_EXPERT_FLAGS, CPU_EXPERT_TYPES, EXPERT_CACHE_COPIES, EXPERT_CACHES

    parser = argparse.ArgumentParser(prog="seventy", description=__doc__)
    parser.add_argument("--version", action="version", version=f"seventy {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="show versions, GPUs and the kernel library").set_defaults(fn=cmd_info)
    check = sub.add_parser("check-model", help="check whether seventy can serve a checkpoint folder")
    check.add_argument("path")
    check.set_defaults(fn=cmd_check_model)
    eng = sub.add_parser("engine", help="serve a model with an OpenAI-compatible API")
    eng.add_argument("--model", required=True,
                     help="checkpoint folder, or a Hugging Face model ID (downloaded into the Hugging Face cache); a "
                          "GGUF model as OWNER/NAME:VARIANT (or OWNER/NAME/SUBFOLDER, OWNER/NAME/FILE.gguf): the "
                          "engine downloads that variant with the base model's configuration and tokenizer into a "
                          "model folder of the panel home")
    eng.add_argument("--draft-model", help="drafter for speculative decoding: a DFlash2 folder or model ID, or mtp "
                     "(the model's own MTP layer)")
    eng.add_argument("--mtp-tokens", type=int, default=None,
                     help="tokens that the MTP drafter drafts per step, 1 to 7 (default: 3 for Qwen4 MoE and Mistral 5 "
                          "Nano models, 2 for Inkling 2 models, else 4)")
    eng.add_argument("--mtp-experts", choices=("model", "q2_0"), default="model",
                     help="GGUF builds of the Qwen mixture-of-experts models: q2_0 stores the MTP drafter's experts in "
                          "2 bits (about a quarter of the memory of 8 bits). The output does not change; fewer drafts "
                          "may be accepted")
    eng.add_argument("--served-model-name", help="the model name in the API (default: the name part of the model ID, "
                     "or the folder name)")
    eng.add_argument("--host", default="127.0.0.1")
    eng.add_argument("--port", type=int, default=8000)
    eng.add_argument("--api-key", help="require this key (also SEVENTY_API_KEY)")
    eng.add_argument("--gpus", help="GPU ids to use, for example 0,1,2,3 (default: 0, one GPU)")
    eng.add_argument("--tensor-parallel", type=int, help="GPUs to split the model over (default: the number of --gpus)")
    eng.add_argument("--max-model-len", type=int,
                     help="longest context (default and limit: the model's, times --yarn-factor with it)")
    eng.add_argument("--yarn-factor", type=float,
                     help="extend the context with YaRN by this factor over the checkpoint's trained length "
                          "(for example 2: 262,144 -> 524,288 tokens); a checkpoint whose config has YaRN needs none")
    eng.add_argument("--loop-adapter",
                     help="a loop adapter (recurrent depth: the model's core layers run several times for each token), "
                          "a file, folder or Hugging Face model ID, for example sliderforthewin/Looped-Qwen3.8-27B for "
                          "Qwen3.8-27B or sliderforthewin/Looped-Qwen3.8-Flash-Next for Qwen3.8 Flash-Next")
    eng.add_argument("--loop-passes", type=int,
                     help="passes of the core layers with --loop-adapter (default: the adapter's own, 3 for "
                          "Looped-Qwen3.8-27B and 2 for Looped-Qwen3.8-Flash-Next; 1: the model as it is)")
    eng.add_argument("--max-num-seqs", type=int, default=None,
                     help="requests that run at once (default: up to 8, the most whose state leaves a KV cache that "
                          "holds one request at --max-model-len, when 2 or more streams do; else the most that leave "
                          "at least 32,768 tokens per GPU; as the engine measures it at start)")
    eng.add_argument("--expert-offload", type=float, default=0.0,
                     help="share (0 to 1) of each GPU's routed experts (mixture-of-experts models; NVFP4, MXFP4, "
                          "FP8, BF16, FP16 or GGUF experts) kept in pinned host memory: frees GPU memory for the KV "
                          "cache or for a model that does not fit. The most used experts stay on the GPU, and a few "
                          "GPU slots per layer take turns holding the others; decoding is slower when the router picks "
                          "experts that are in host memory")
    eng.add_argument("--expert-disk", type=float, default=0.0, metavar="SHARE",
                     help="share (0 to 1) of the experts that --expert-offload moves off the GPUs that stays in the "
                          "model files (GGUF builds of the Qwen, MiniCPM5, Mistral 5 Nano and Inkling 2 "
                          "mixture-of-experts models with experts of block types, NVFP4 checkpoints of the Qwen "
                          "models and of Inkling 2 (its MXFP8 layers too) and Mistral's MXFP4 checkpoint of Mistral 5 "
                          "Nano): host memory keeps the rest and a "
                          "buffer of one layer, and the engine reads the others from the disk as the router picks "
                          "them (no page cache, nothing written). For models larger than host memory; decoding is "
                          "as fast as the disk reads them. Replies are the same as with all of them in host memory "
                          "(with --expert-compute cpu the CPU reads them from that buffer, without a GPU expert "
                          "cache: the replies of --expert-cache off)")
    eng.add_argument("--expert-compute", choices=("gpu", "cpu"), default=None,
                     help="where decode steps compute the experts that --expert-offload keeps in host memory: gpu "
                          "(the default: the GPU reads them over PCIe) or cpu (the CPU computes them in place, "
                          "with the GPU's numerics; a GGUF build of Mistral 5 Nano, Qwen4-35B-A3B, MiniCPM5 or "
                          "Inkling 2, an NVFP4 checkpoint of Qwen4-35B-A3B or Inkling 2, or Mistral's checkpoint of "
                          "Mistral 5 Nano, on one or more GPUs, a CPU with "
                          f"{', '.join(f.upper() for f in CPU_EXPERT_FLAGS)}; MoE layers with experts of GGUF types "
                          f"other than {', '.join(CPU_EXPERT_TYPES)} stay on the gpu path)")
    eng.add_argument("--expert-cache", choices=EXPERT_CACHES, default="auto",
                     help="with --expert-compute cpu: the GPU's share of the experts is a cache of the experts that "
                          "the last tokens used, which the GPU computes with the CPU's numerics: faster decoding, and "
                          "host memory keeps a copy of each expert of the cache. auto (the default): on for Mistral 5 "
                          "Nano and the GGUF builds of Inkling 2; off for the Qwen and MiniCPM5 models and Inkling 2 "
                          "checkpoints, where some prompt sizes measured up to 1.1 %% slower with it. on or off: for "
                          "every model. Without enough free host memory for the copies, the engine starts without "
                          "the cache and says so")
    eng.add_argument("--expert-cache-copy", choices=EXPERT_CACHE_COPIES, default="both",
                     help="with the GPU expert cache: both (the default) keeps a copy of each expert of the cache in "
                          "host memory too; single keeps one copy of each expert, in host memory or in the cache, "
                          "and moves an expert to host memory when it leaves the cache (host memory for the experts "
                          "outside the cache and 6 spare experts per layer). The replies are the same bits")
    eng.add_argument("--expert-prefetch", type=int, default=0, metavar="N",
                     help="with --expert-offload: before each decode step of up to 16 rows, copy the N (1 to 8) host "
                          "experts per MoE layer that the router of the layer two MoE layers before predicts into "
                          "GPU slots on a side stream; a step uses a copy only when it is complete (the slots come "
                          "from the expert cache; replies are the same bits as without; off by default)")
    eng.add_argument("--expert-profile", default=None, metavar="FILE",
                     help="expert use counts: with --expert-offload, the most used experts in FILE stay on the GPU "
                          "(else the built-in profile of the model, if there is one); the engine adds the counts of "
                          "this run to FILE when it stops")
    eng.add_argument("--gguf-int8", action="store_true",
                     help="GGUF models: decode steps multiply the routed experts with activations rounded to 8 "
                          "bits, as llama.cpp does, where that measured faster (slightly less exact; exact with "
                          "--repeatable); the other products and the default stay exact")
    eng.add_argument("--dense-q8", action="store_true",
                     help="keep the dense BF16 and FP16 weights in 8-bit blocks (Q8_0, as GGUF Q8_0 files): half "
                          "their memory and faster decoding, slightly less exact")
    eng.add_argument("--nano-fp8", action="store_true",
                     help="Mistral 5 Nano from Mistral's checkpoint: round the 16-bit master weights of its FP8 layers "
                          "to FP8 at load, as Mistral's reference server does: half the memory of these layers and "
                          "faster decoding, less exact; by default they stay 16-bit (exact)")
    eng.add_argument("--mxfp8-rows", action="store_true",
                     help="MXFP8 weights (Flash-Next): FP8 with one scale per row instead of a scale per 32 values, "
                          "which rounds the smallest values; by default the products are exact")
    eng.add_argument("--lora-modules", nargs="+", default=None, metavar="NAME=PATH",
                     help="LoRA adapters to load: NAME=PATH, PATH (the name is the folder, file or repository name) "
                          "or JSON {\"name\": ..., \"path\": ...}; PATH is a PEFT folder, a GGUF LoRA file or a "
                          "model ID (its adapter_config.json and adapter_model.safetensors). A request picks an "
                          "adapter by its name in the model field, or a stack in the lora field")
    eng.add_argument("--lora-memory", type=float, default=None, metavar="GIB",
                     help="GPU memory for the LoRA adapters on each GPU, in GiB (default: room for every adapter of "
                          "--lora-modules); the adapters that do not fit wait in host memory and move to the GPU "
                          "when a request uses them. Adapters that POST /v1/load_lora_adapter loads while the engine "
                          "runs take the room that it leaves (also without --lora-modules)")
    eng.add_argument("--repeatable", action="store_true",
                     help="the same reply to a seeded or greedy request whatever runs beside it (slower; off by "
                          "default)")
    eng.add_argument("--exact-drafts", action="store_true",
                     help="a request gets the same reply with and without a drafter: one stream of Qwen3.8-27B, "
                          "MiniCPM5, Llama or Inkling 2 (the other models do this by default), and several streams "
                          "of any model (slower: one prompt per prefill step, slower steps of more than 8 rows; off "
                          "by default)")
    eng.add_argument("--ngram-table", choices=["auto", "preload", "mapped", "stream"], default="auto",
                     help="Qwen4-Exp models: how the GPUs reach the n-gram table: preload (a copy in pinned host "
                          "memory, fastest), mapped (rows read from the model file as used; the page cache keeps "
                          "them while memory is free), stream (rows read from the file for each step, almost no "
                          "memory); auto (default): preload when the table takes at most half of the free host "
                          "memory and fits next to the experts in host memory, the engine's buffers and a "
                          "--host-cache-gib, with 4 GiB left free; else mapped")
    eng.add_argument("--gpu-memory-utilization", type=float, default=1.0,
                     help="share of each GPU's memory (of --gpu-memory, when given) that seventy may use (default "
                          "1.0: all of it; the engine keeps the activation memory it measured at start free). Lower "
                          "it only to leave memory to other programs on the same GPUs")
    eng.add_argument("--gpu-memory", type=float, default=None, metavar="GIB",
                     help="the most memory in use on each GPU, in GiB (default: all of the GPU's memory): the engine "
                          "runs as on GPUs of this size. The weights check, the activation reserve and the KV cache "
                          "use it, and PyTorch's allocator refuses more (the CUDA graphs too); the memory outside "
                          "PyTorch (the CUDA context, NCCL and library buffers, other programs) counts against it")
    eng.add_argument("--prefill-budget", type=int, default=8192, help="prompt tokens per engine step")
    eng.add_argument("--activation-reserve", type=float, default=None,
                     help="GiB of each GPU kept free for activations and CUDA graphs (default: measured at start with "
                          "a prompt step of the whole prefill budget, the largest image and the CUDA graphs)")
    eng.add_argument("--kv-cache-dtype", choices=KV_FORMATS, default=None,
                     help="the KV cache format (default: the model's: int8g32 for Qwen4 and Flash-Next models, int8 "
                          "for the others). int8: one scale per token and head; int8g32: one scale per 32 values "
                          "(Qwen4 and Flash-Next models only); both take about half the memory of fp16. The attention "
                          "output moves by about 0.6 %% (Qwen4-35B-A3B) and 0.9 %% (Flash-Next) with int8g32, 1.4 %% "
                          "and 1.7 %% with int8")
    eng.add_argument("--no-cuda-graphs", action="store_true")
    eng.add_argument("--no-prefix-cache", action="store_true")
    eng.add_argument("--no-vision", action="store_true",
                     help="do not load the vision tower: text only (requests with images or videos are refused), and "
                          "its GPU memory goes to the KV cache")
    eng.add_argument("--vision-precision", choices=("fp16", "fp32"), default="fp16",
                     help="the numbers of the vision tower: fp16 (default; FP16 products with FP32 sums) or fp32 "
                          "(Mistral 5 Nano only: every product in FP32, image embeddings 0.02 %% off the exact ones "
                          "instead of about 3 %%; 3 to 5 times the time to read an image (3 GPUs to one) and up to "
                          "0.4 GiB more memory per GPU)")
    eng.add_argument("--cache-entries", type=int, default=0,
                     help="prefix-cache entries (state slots) besides the running streams (default: three per stream, "
                          "down to one when they would take more than a tenth of the memory and the host tier is on, "
                          "or when they leave no room for the KV cache; fewer when even one per stream leaves none)")
    eng.add_argument("--host-cache-gib", type=float, default=None,
                     help="host memory (GiB, all GPUs together) for prefix-cache entries that leave the GPUs, so "
                          "that they come back instead of being computed again (default: a quarter of the "
                          "available memory; 0: off)")
    eng.add_argument("--default-chat-template-kwargs", help='JSON, for example {"enable_thinking": false}')
    eng.add_argument("--max-tokens-default", type=int)
    sampling = eng.add_argument_group(
        "sampling", "Each request uses these values unless it gives its own. Default: the value in the model's "
        "generation_config.json (see --generation-config); without one, the value that changes nothing (temperature "
        "1.0, top_p 1.0, top_k 0, min_p 0.0, presence_penalty 0.0, frequency_penalty 0.0, repetition_penalty 1.0).")
    sampling.add_argument("--generation-config", default="auto",
                          help="where the values come from, as in vLLM: auto (default), the model's "
                          "generation_config.json; vllm, none (the values that change nothing); or a folder with a "
                          "generation_config.json")
    sampling.add_argument("--temperature", type=float, help="0: greedy")
    sampling.add_argument("--top-p", type=float, help="keep the most likely tokens up to this total probability")
    sampling.add_argument("--top-k", type=int, help="keep this many of the most likely tokens (0: all)")
    sampling.add_argument("--min-p", type=float, help="drop the tokens below this share of the most likely token's "
                          "probability")
    sampling.add_argument("--presence-penalty", type=float, help="-2 to 2: subtracted from the logit of each token "
                          "that is already in the reply")
    sampling.add_argument("--frequency-penalty", type=float, help="-2 to 2: subtracted from the logit of each token "
                          "once for each time that it is already in the reply")
    sampling.add_argument("--repetition-penalty", type=float, help="divides the positive logits (and multiplies the "
                          "negative logits) of the tokens of the prompt and the reply")
    sampling.add_argument("--penalty-window", type=int, help="the penalties count only the last this many tokens of "
                          "the reply, as llama.cpp's --repeat-last-n (default 0: the whole reply, as vLLM)")
    sampling.add_argument("--thinking-budget", type=int, help="when a reply's thinking reaches this many tokens, the "
                          "engine closes it, and the model goes on with its answer or tool call (default 0: no "
                          "budget)")
    eng.add_argument("--max-image-pixels", type=int,
                     help="resize larger images down to this many pixels (default: the checkpoint's limit)")
    eng.add_argument("--max-images-per-request", type=int, default=20)
    eng.add_argument("--max-videos-per-request", type=int, default=1)
    eng.set_defaults(fn=cmd_engine)
    upd = sub.add_parser("update-model", help="check a downloaded model for files that changed on the Hub; --fetch "
                         "downloads only these files")
    upd.add_argument("model", help="a snapshot folder of the Hugging Face cache, a model ID in it, or a GGUF folder "
                     "that the panel made")
    upd.add_argument("--fetch", action="store_true",
                     help="download the changed files; the old files leave the cache. It refuses a model that an "
                          "engine uses, and engines refuse the model while it runs. The panel's saved start settings "
                          "follow a model to its new folder")
    upd.add_argument("--endpoint", help="the Hub or a mirror (default: HF_ENDPOINT, else the public Hub)")
    upd.add_argument("--home", help="the panel's folder, for its settings and its model folders (default: as panel)")
    upd.set_defaults(fn=cmd_update_model)
    pan = sub.add_parser("panel", help="the control panel: start, watch and stop the engine from a browser")
    pan.add_argument("--host", default="127.0.0.1", help="0.0.0.0 opens the panel to the network")
    pan.add_argument("--require-token", action="store_true",
                     help="every API request needs the UI token, which the panel prints in its URL (for a network that "
                          "other people use)")
    pan.add_argument("--port", type=int, default=8270)
    pan.add_argument("--gpu-memory", type=float, default=None, metavar="GIB",
                     help="take each GPU as a GPU with at most this much memory, in GiB as nvidia-smi shows it "
                          "(default: the GPU's own memory): the plans, the Models page and every engine start use "
                          "it, and the engine gets it as its --gpu-memory, less the memory that CUDA does not show")
    pan.add_argument("--home", help="settings, logs and history (default: $SEVENTY_HOME, else "
                     "$XDG_STATE_HOME/seventy, else ~/.local/state/seventy)")
    pan.set_defaults(fn=cmd_panel)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
