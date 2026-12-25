"""GGUF files of llama.cpp's inkling2_loop architecture (Inkling 2 Mini) read like the checkpoint
(seventy/model/inkling2.py reads the tensors under the checkpoint's model.llm.* names).

The tensor names and the converter's changes follow llama.cpp's converter (MIT License, conversion/inkling2.py,
Inkling2Model and Inkling2LoopModel), checked against published GGUF files of the model.
This undoes:

- the global layers' dynamic convolution weights static_w [4, C], stored as flip(0).T;
- the relative position table rel_logits_proj.proj [16, 1024], stored transposed;
- the static convolution weights [C, 1, 4], stored without the middle axis;
- the cross-pass message queries, stored per core layer as blk.N.loop_msg_query [4, H] (query, key, value, MLP),
  where the checkpoint has two [2 x core, H] tensors (query and MLP queries; key and value queries).

The early files of general.architecture inkling2 (EARLY_ARCHITECTURE: AtomicChat's Inkling-2-Mini Q4_K_M and Q5_K_M)
come from the converter of llama.cpp pull request 32695 (https://github.com/ggml-org/llama.cpp/pull/32695, MIT
License, conversion/inkling2.py and gguf-py/gguf/tensor_mapping.py at 6196d98). They hold the same checkpoint tensors
in another layout (EARLY_LOOP, EARLY_CONTROLLERS): the metadata counts one block per layer visit (block_count 48 for
the 24 layers: early_layers), the loop keys are num_loops, loop.core_start and loop.core_end (early_problem), the
message controllers keep the checkpoint's module names (loop_attn_*, loop_k_*, loop_v_*, loop_mlp_*), and the two
cross-pass query tensors are stored as the checkpoint has them (loop_res_query, loop_kv_res_query). The controllers
can be in GGUF blocks; they load dequantized, as the F32 ones.

The routed experts stay in their GGUF blocks (experts()): ffn_gate_up_exps (each expert's gate rows, then its up
rows: the order that seventy uses) and ffn_down_exps, with the F32 companions ffn_*_exps.scale (one factor per expert)
of the NVFP4 tensors. Norm weights are stored as they are (no 1 + w offset).

The vision tower comes from the folder's projector file (llama.cpp's mmproj-*.gguf of projector type inkling2v, as in
unsloth's Inkling-2-Mini-GGUF): its tensors under the checkpoint's model.visual.* names (VISION_BLOCK, VISION_TOP). The
converter (llama.cpp, MIT: conversion/inkling2.py, Inkling2VisionModel) keeps the checkpoint's layouts except the patch
embedding, which it stores as a convolution [out, 3, 20, 20]: this undoes it to the Linear of (row, column, channel)
values."""

from __future__ import annotations

import numpy as np

from pathlib import Path

from .gguf import GGUFCheckpoint, GGUFFile, header, model_files, open_model, vision_file

PREFIX = "model.llm."
ARCHITECTURE = "inkling2_loop"
EARLY_ARCHITECTURE = "inkling2"
ARCHITECTURES = (ARCHITECTURE, EARLY_ARCHITECTURE)
EARLY_LOOP = {"loop_res_query.weight": "middle_cycle_cross_pass_queries",
              "loop_kv_res_query.weight": "middle_cycle_cross_pass_kv_queries"}
"""The cross-pass query tensors of an early file by their checkpoint names (after model.llm.), stored as they are."""
EARLY_CONTROLLERS = ("attn", "k", "v", "mlp")
"""The checkpoint modules of the message controllers that an early file stores as blk.N.loop_<module>_<part>."""
_LAYER = {
    "attn_q.weight": "attn.wq_du.weight", "attn_k.weight": "attn.wk_dv.weight", "attn_v.weight": "attn.wv_dv.weight",
    "attn_output.weight": "attn.wo_ud.weight", "attn_gate.weight": "attn.gate_attn.weight",
    "attn_rel.weight": "attn.wr_du.weight", "attn_sink_proj.weight": "attn.attn_sink_proj.weight",
    "attn_q_clip.weight": "attn.q_l2_clip.scale", "attn_rel_clip.weight": "attn.rel_l2_clip.scale",
    "attn_rel_bias.weight": "attn.rel_logits_proj.proj",
    "attn_k_conv_proj.weight": "attn.k_sconv.weight_proj.weight",
    "attn_v_conv_proj.weight": "attn.v_sconv.weight_proj.weight",
    "attn_norm.weight": "attn_norm.weight", "attn_q_inp_norm.weight": "q_input_norm.weight",
    "attn_k_inp_norm.weight": "k_input_norm.weight", "attn_v_inp_norm.weight": "v_input_norm.weight",
    "ffn_norm.weight": "mlp_norm.weight", "ffn_gate_inp.weight": "mlp.gate.weight",
    "exp_probs_b.bias": "mlp.gate.bias", "attn_post_conv.weight": "attn_sconv.weight",
    "ffn_post_conv.weight": "mlp_sconv.weight",
}
_CONTROLLERS = {"q": "attn", "k": "k", "v": "v", "ffn": "mlp"}
_CONTROL_PARTS = {"down": "down_weight", "gain": "gain_weight", "forget": "forget_weight"}
_EXPERTS = {"ffn_gate_up_exps.weight": "gate_up", "ffn_down_exps.weight": "down",
            "ffn_gate_up_exps.scale": "gate_up_scale", "ffn_down_exps.scale": "down_scale"}
VISION_PREFIX = "model.visual."
PROJECTOR_TYPE = "inkling2v"
VISION_BLOCK = {"ln1": "ln_1", "ln2": "ln_2", "ls1": "ls_1", "ls2": "ls_2", "ffn_up": "mlp.c_fc",
                "ffn_down": "mlp.c_proj", "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
                "attn_v": "self_attn.v_proj", "attn_out": "self_attn.out_proj"}
"""A projector block's tensors (v.blk.N.<key>.weight or .bias) by their checkpoint modules
(model.visual.backbone.layers.N.<value>); the layer scales ls1 and ls2 are <value>.gamma."""
VISION_TOP = {"v.class_embd": "backbone.embeddings.class_embedding",
              "v.class_position_embd.weight": "backbone.embeddings.cls_position_embedding",
              "v.position_embd.weight": "backbone.embeddings.position_embedding",
              "v.patch_embd.weight": "backbone.embeddings.patch_embedding.weight",
              "v.pre_ln.weight": "backbone.ln_pre.weight", "v.pre_ln.bias": "backbone.ln_pre.bias",
              "mm.1.weight": "proj_in.weight", "mm.2.weight": "proj_out.weight"}
"""The projector's other tensors by their checkpoint names (after model.visual.)."""


def early_problem(metadata: dict) -> str | None:
    """Why seventy cannot read a GGUF file of the early inkling2 architecture (module docstring) by its metadata, or
    None (also for every other architecture): llama.cpp's inkling2 architecture without the keys of a looped core is an
    Inkling 2 model without the loop of Inkling 2 Mini, and a core that the layer visits do not hold (the check of the
    loader of the pull request) is not a layout that seventy can map."""
    if metadata.get("general.architecture") != EARLY_ARCHITECTURE:
        return None
    a = EARLY_ARCHITECTURE + "."
    keys = ("block_count", "num_loops", "loop.core_start", "loop.core_end")
    if any(a + k not in metadata for k in keys):
        return (f"the GGUF file is of llama.cpp's {EARLY_ARCHITECTURE} architecture without a looped core (an Inkling "
                f"2 model without the loop of Inkling 2 Mini), which seventy does not read")
    visits, passes, start, end = (int(metadata[a + k]) for k in keys)
    if passes < 2 or not 0 < start < end or end + (passes - 1) * (end - start) > visits:
        return (f"the GGUF file of llama.cpp's {EARLY_ARCHITECTURE} architecture has a looped core of layers "
                f"[{start}, {end}) x {passes} passes that its {visits} layer visits do not hold")
    return None


def early_layers(metadata: dict) -> int:
    """The layers of an early inkling2 file (block_count counts each visit of the looped core)."""
    a = EARLY_ARCHITECTURE + "."
    start, end = int(metadata[a + "loop.core_start"]), int(metadata[a + "loop.core_end"])
    return int(metadata[a + "block_count"]) - (int(metadata[a + "num_loops"]) - 1) * (end - start)


def _early_controller(suffix: str) -> str | None:
    """The checkpoint name (after model.llm.layers.N.) of a message controller tensor of an early file
    (loop_<module>_<part>.weight, EARLY_CONTROLLERS), or None for another tensor."""
    if not (suffix.startswith("loop_") and suffix.endswith(".weight")):
        return None
    module, _, part = suffix[len("loop_") : -len(".weight")].rpartition("_")
    if module not in EARLY_CONTROLLERS or part not in _CONTROL_PARTS:
        return None
    return f"controllers.{module}.{_CONTROL_PARTS[part]}"


def vision_projector(path) -> Path | None:
    """The folder's Inkling vision projector file (vision_file, of projector type inkling2v), or None."""
    f = vision_file(path)
    if f is None:
        return None
    meta = header(f).metadata
    kind = meta.get("clip.vision.projector_type", meta.get("clip.projector_type"))
    return f if kind == PROJECTOR_TYPE else None


def vision_names(tensors) -> dict[str, str]:
    """{checkpoint name: projector tensor name} of an inkling2v projector file's tensors (names); raises ValueError for
    a tensor that seventy does not map."""
    out = {}
    for name in tensors:
        parts = name.split(".")
        if parts[:2] == ["v", "blk"] and len(parts) == 5 and parts[3] in VISION_BLOCK:
            part = "gamma" if parts[3] in ("ls1", "ls2") else parts[4]
            out[f"{VISION_PREFIX}backbone.layers.{parts[2]}.{VISION_BLOCK[parts[3]]}.{part}"] = name
        elif name in VISION_TOP:
            out[VISION_PREFIX + VISION_TOP[name]] = name
        else:
            raise ValueError(f"vision tensor that seventy does not map: {name}")
    return out


class Inkling2GGUFCheckpoint(GGUFCheckpoint):
    """An inkling2_loop GGUF model, or one of the early inkling2 layout, under the checkpoint's tensor names (module
    docstring), with the reading methods of GGUFCheckpoint (block-quantized projections stay in their blocks:
    gguf_part)."""

    def __init__(self, path, text_prefix: str | None = None):
        main, _ = model_files(path)
        if not main:
            raise ValueError(f"no GGUF model file in {path}")
        self.metadata, self.raw = open_model(main[0])
        arch = self.metadata.get("general.architecture")
        if arch not in ARCHITECTURES:
            raise ValueError(f"{main[0]}: GGUF architecture {arch!r} is not {' or '.join(ARCHITECTURES)}")
        problem = early_problem(self.metadata)
        if problem is not None:
            raise ValueError(f"{main[0]}: {problem}")
        early = arch == EARLY_ARCHITECTURE
        self.arch = arch
        self.prefix = PREFIX
        self.key_heads = self.value_heads = self.key_dim = self.value_dim = 1
        self.layers = early_layers(self.metadata) if early else int(self.metadata[f"{arch}.block_count"])
        self._cache: dict[str, np.ndarray] = {}
        self.names_map: dict[str, tuple] = {}
        self.expert_map: dict[str, dict] = {}
        self.slices, self.row_views, self.stacks, self.meta_tensors = {}, {}, {}, {}
        self.transforms: dict[str, str] = {}
        p = PREFIX
        fixed = {"token_embd.weight": "embed.weight", "token_embd_norm.weight": "embed_norm.weight",
                 "output.weight": "unembed.weight", "output_norm.weight": "norm.weight",
                 "output_res_query.weight": "attn_res.output_query"}
        if early:
            fixed.update(EARLY_LOOP)
        for raw, name in fixed.items():
            if raw in self.raw:
                self.names_map[p + name] = (raw,)
        self.message_layers: list[int] = []
        for raw, t in self.raw.items():
            if not raw.startswith("blk."):
                continue
            _, block, suffix = raw.split(".", 2)
            i = int(block)
            base = f"{p}layers.{i}."
            if early and i >= self.layers:
                raise ValueError(f"GGUF tensor of a layer that the model does not have ({self.layers} layers): {raw}")
            if suffix in _EXPERTS:
                self.expert_map.setdefault(base + "mlp.experts", {})[_EXPERTS[suffix]] = t
            elif suffix == "attn_res_query.weight":
                self.names_map[f"{p}attn_res.attn_queries.{i - 1}"] = (raw,)
            elif suffix == "ffn_res_query.weight":
                self.names_map[f"{p}attn_res.mlp_queries.{i}"] = (raw,)
            elif not early and suffix == "loop_msg_query.weight":
                self.message_layers.append(i)
            elif early and (controller := _early_controller(suffix)) is not None:
                self.names_map[base + controller] = (raw,)
            elif not early and suffix.startswith("loop_") and "_ctrl_" in suffix:
                ctrl, part = suffix[len("loop_") : -len(".weight")].split("_ctrl_")
                self.names_map[f"{base}controllers.{_CONTROLLERS[ctrl]}.{_CONTROL_PARTS[part]}"] = (raw,)
            elif suffix in ("attn_k_conv.weight", "attn_v_conv.weight"):
                m = suffix[5]
                dynamic = f"blk.{i}.attn_{m}_conv_proj.weight" in self.raw
                name = f"{base}attn.{m}_sconv.static_w" if dynamic else f"{base}attn.{m}_sconv.weight"
                self.names_map[name] = (raw,)
                self.transforms[name] = "static_w" if dynamic else "conv"
            elif suffix in _LAYER:
                name = base + _LAYER[suffix]
                self.names_map[name] = (raw,)
                if suffix in ("attn_post_conv.weight", "ffn_post_conv.weight"):
                    self.transforms[name] = "conv"
                elif suffix == "attn_rel_bias.weight":
                    self.transforms[name] = "transpose"
            else:
                raise ValueError(f"GGUF tensor that seventy does not map: {raw}")
        self.message_layers.sort()
        projector = vision_projector(path) if Path(path).is_dir() else None
        if projector is not None:
            tensors = GGUFFile(projector).tensors
            for name, raw in vision_names(tensors).items():
                self.raw["vision:" + raw] = tensors[raw]
                self.names_map[name] = ("vision:" + raw,)
                if raw == "v.patch_embd.weight":
                    self.transforms[name] = "patch"
        if self.message_layers:
            for name in ("middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries"):
                self.names_map[p + name] = tuple(f"blk.{i}.loop_msg_query.weight" for i in self.message_layers)
                self.transforms[p + name] = name

    def _restore(self, name: str) -> np.ndarray:
        """The tensor of name in the checkpoint's layout, FP32 (module docstring)."""
        kind = self.transforms.get(name)
        if kind in ("middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries"):
            per = np.stack([self._dequantize(self.raw[r]).reshape(4, -1) for r in self.names_map[name]])
            pick = (0, 3) if kind == "middle_cycle_cross_pass_queries" else (1, 2)
            return np.ascontiguousarray(per[:, pick].reshape(-1, per.shape[-1]))
        x = np.concatenate([self._dequantize(self.raw[r]) for r in self.names_map[name]], axis=0)
        if kind == "static_w":
            return np.ascontiguousarray(x.T[::-1])
        if kind == "conv":
            return np.ascontiguousarray(x.reshape(x.shape[0], 1, -1))
        if kind == "transpose":
            return np.ascontiguousarray(x.T)
        if kind == "patch":
            return np.ascontiguousarray(x.transpose(0, 2, 3, 1).reshape(x.shape[0], -1))
        return x

    def shape(self, name: str) -> tuple[int, ...]:
        if name in self.transforms:
            return tuple(self._value(name).shape)
        return super().shape(name)

    def rows(self, name: str, start: int, stop: int):
        """Rows [start, stop) of a tensor; the embedding and the output head dequantize only those rows (on the GPU
        when the kernel library is there)."""
        import torch

        if name in (PREFIX + "embed.weight", PREFIX + "unembed.weight"):
            t = self.raw[self.names_map[name][0]]
            if t.type not in ("F32", "F16", "BF16") and torch.cuda.is_available():
                from .ops import kernels, kernels_available

                if kernels_available():
                    raw = torch.from_numpy(np.ascontiguousarray(t.data[start:stop])).cuda()
                    return kernels.gguf_dequant(raw, t.type, t.dims[0]).reshape(stop - start, *t.shape[1:])
            from .gguf import dequantize

            return torch.from_numpy(dequantize(t.data[start:stop], t.type).reshape(stop - start, *t.shape[1:]))
        return super().rows(name, start, stop)

    def experts(self, module: str) -> dict:
        """The routed experts of a MoE module ("...layers.N.mlp.experts"): {"gate_up", "down": Tensor with dims
        [k, n, experts]} and, for NVFP4 tensors, {"gate_up_scale", "down_scale": Tensor [experts]} (F32 factors)."""
        return self.expert_map[module]
