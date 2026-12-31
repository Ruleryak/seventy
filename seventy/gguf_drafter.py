"""llama.cpp's GGUF files of DSpark drafters (architecture dflash with a vanilla Markov head, for example
openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF and openbmb/MiniCPM5-2B-DSpark-GGUF), read as the safetensors checkpoint of
the same drafter (Qwen3DSparkModel, seventy/model/dspark.py).

The converter of llama.cpp (convert_hf_to_gguf.py, conversion/qwen.py DSparkModel, MIT) renames the tensors and
writes the configuration as GGUF metadata. Two of its changes are undone here: the target layers are stored as the
index of the layer output (target_layer_ids + 1), and the mask token id is stored with the tokenizer
(tokenizer.ggml.mask_token_id). The Markov rank and the vocabulary come from the shape of markov_w1. A BF16 file
gives the same values as the safetensors checkpoint; other block types are dequantized to FP32.

The DSpark drafter of Inkling 2 (unsloth's dspark-Inkling-2-Mini-*.gguf: a Markov head with a recurrent state) is
not a drafter folder of its own: config_from() refuses it with the reason, and InklingDraftGGUF reads it beside an
Inkling 2 GGUF model as the model's own drafter (--draft-model mtp), as mtp.safetensors. Two layouts exist: the
mainline layout (llama.cpp's conversion/inkling2.py Inkling2DSparkModel, MIT: context mixes and a folded Markov
head; unsloth's dspark-Inkling-2-Mini-Q8_0.gguf) and unsloth's own layout (every tensor of mtp.safetensors, the F32
ones as exact upcasts: dspark/dspark-Inkling-2-Mini-BF16.gguf, dspark-Inkling-2-Mini-Q8_0_Old.gguf). The BF16 file
of unsloth's layout gives the values of mtp.safetensors bit for bit."""

from __future__ import annotations

import re
from pathlib import Path

from .gguf import DRAFTER_ARCHITECTURES, GGUFFile, header, is_projector

TOP = {"fc.weight": "fc.weight", "hidden_norm.weight": "enc.output_norm.weight", "norm.weight": "output_norm.weight",
       "markov_head.markov_w1.weight": "markov_w1.weight", "markov_head.markov_w2.weight": "markov_w2.weight",
       "confidence_head.proj.weight": "conf_proj.weight", "confidence_head.proj.bias": "conf_proj.bias"}
"""Checkpoint names of the drafter's own tensors and their GGUF names."""
LAYER = {"self_attn.q_proj.weight": "attn_q.weight", "self_attn.k_proj.weight": "attn_k.weight",
         "self_attn.v_proj.weight": "attn_v.weight", "self_attn.o_proj.weight": "attn_output.weight",
         "self_attn.q_norm.weight": "attn_q_norm.weight", "self_attn.k_norm.weight": "attn_k_norm.weight",
         "input_layernorm.weight": "attn_norm.weight", "post_attention_layernorm.weight": "ffn_norm.weight",
         "mlp.gate_proj.weight": "ffn_gate.weight", "mlp.up_proj.weight": "ffn_up.weight",
         "mlp.down_proj.weight": "ffn_down.weight"}
"""Checkpoint names of a drafter layer's tensors (after layers.N.) and their GGUF names (after blk.N.)."""
_LAYER_NAME = re.compile(r"layers\.(\d+)\.(.+)")


def readable_header(f: Path):
    """gguf.header of a file; a header that cannot be read (a damaged or partly written file) raises ValueError that
    names the file, so that a folder scan does not take it as a file of another kind."""
    try:
        return header(f)
    except (OSError, ValueError) as e:
        raise ValueError(f"the GGUF file {f} cannot be read: {e}") from None


def drafter_file(path: str | Path) -> Path | None:
    """The drafter GGUF file (DRAFTER_ARCHITECTURES) of a folder, the first in name order, or the path itself when it
    is one; None without one. A GGUF file whose header cannot be read raises ValueError (readable_header)."""
    p = Path(path)
    files = sorted(p.glob("*.gguf")) if p.is_dir() else [p] if p.suffix == ".gguf" else []
    for f in files:
        if readable_header(f).metadata.get("general.architecture") in DRAFTER_ARCHITECTURES:
            return f
    return None


def drafters_only(path: str | Path) -> bool:
    """Whether a folder holds GGUF files and each of them, other than vision projector files (gguf.is_projector), is
    a drafter file (DRAFTER_ARCHITECTURES): the folder of a GGUF drafter, not of a GGUF model with its drafter beside
    it. A file whose header cannot be read raises ValueError (readable_header)."""
    p = Path(path)
    files = [f for f in sorted(p.glob("*.gguf")) if not is_projector(f)] if p.is_dir() else []
    for f in files:
        if readable_header(f).metadata.get("general.architecture") not in DRAFTER_ARCHITECTURES:
            return False
    return bool(files)


def gguf_name(name: str) -> str:
    """The GGUF name of a checkpoint tensor name of the drafter (KeyError for a name it does not have)."""
    if name in TOP:
        return TOP[name]
    m = _LAYER_NAME.fullmatch(name)
    if m is None or m.group(2) not in LAYER:
        raise KeyError(name)
    return f"blk.{m.group(1)}.{LAYER[m.group(2)]}"


def config_from(meta: dict, tensors) -> dict:
    """The config.json of the drafter of a GGUF header: metadata and [(name, dims, ...)] of its tensors. Raises
    ValueError for a layout that seventy does not read (with the reason)."""
    a = f"{meta.get('general.architecture')}."
    dims = {t[0]: tuple(t[1]) for t in tensors}
    if "joint_proj.weight" in dims or meta.get(a + "has_markov_context"):
        raise ValueError("this GGUF drafter has a Markov head with a recurrent state (the DSpark drafter of Inkling "
                         "2, for example unsloth's dspark-Inkling-2-Mini-*.gguf): put it in the folder of the Inkling "
                         "2 GGUF model and use --draft-model mtp")
    if "markov_w1.weight" not in dims:
        raise ValueError("this GGUF drafter has no Markov head: seventy reads DSpark drafters from GGUF files, and "
                         "DFlash2 drafters as safetensors checkpoints")
    rank, vocab = dims["markov_w1.weight"]
    layers = int(meta[a + "block_count"])
    hidden = int(meta[a + "embedding_length"])
    heads = int(meta[a + "attention.head_count"])
    return {
        "architectures": ["Qwen3DSparkModel"],
        "hidden_size": hidden,
        "num_attention_heads": heads,
        "num_key_value_heads": int(meta[a + "attention.head_count_kv"]),
        "head_dim": int(meta.get(a + "attention.key_length") or hidden // heads),
        "intermediate_size": int(meta[a + "feed_forward_length"]),
        "num_hidden_layers": layers,
        "rms_norm_eps": _short(meta[a + "attention.layer_norm_rms_epsilon"]),
        "rope_parameters": {"rope_theta": float(meta[a + "rope.freq_base"]), "rope_type": "default"},
        "max_position_embeddings": int(meta.get(a + "context_length") or 0),
        "layer_types": ["full_attention"] * layers,
        "block_size": int(meta[a + "block_size"]),
        "target_layer_ids": [int(x) - 1 for x in meta[a + "target_layers"]],
        "mask_token_id": int(meta["tokenizer.ggml.mask_token_id"]),
        "markov_head_type": "vanilla",
        "markov_rank": int(rank),
        "vocab_size": int(vocab),
        "draft_vocab_size": int(vocab),
        "enable_confidence_head": bool(meta.get(a + "has_confidence_head")) and "conf_proj.weight" in dims,
        "sample_from_anchor": bool(meta.get(a + "sample_from_anchor", True)),
    }


def _short(value) -> float:
    """The shortest decimal of an FP32 metadata value (1e-06, not 9.999999974752427e-07), as the config.json that
    the converter read wrote it."""
    import numpy as np

    return float(np.format_float_scientific(np.float32(value), unique=True))


def folder_config(path: str | Path) -> dict | None:
    """The config.json of a folder whose drafter is a GGUF file (config_from), or None without one."""
    f = drafter_file(path)
    if f is None:
        return None
    h = header(f)
    return config_from(h.metadata, h.tensors)


def gpu_bytes(path: str | Path) -> int:
    """Bytes of the drafter's weights at two bytes a value (the drafter keeps them in FP16 or less, as the
    safetensors checkpoint at BF16)."""
    f = drafter_file(path)
    if f is None:
        return 0
    total = 0
    for _, dims, _, _ in header(f).tensors:
        values = 1
        for d in dims:
            values *= d
        total += 2 * values
    return total


class DrafterGGUF:
    """The tensors of a drafter GGUF file under the safetensors checkpoint's names (TOP, LAYER): the reading methods
    of checkpoint.Checkpoint that the DSpark drafter uses, values dequantized to FP32 (exact for BF16, F16, F32)."""

    def __init__(self, path: str | Path):
        f = drafter_file(path)
        if f is None:
            raise FileNotFoundError(f"no GGUF drafter file in {path}")
        self.path = Path(path)
        folder_config(path)
        self.file = GGUFFile(f)

    def __contains__(self, name: str) -> bool:
        try:
            return gguf_name(name) in self.file.tensors
        except KeyError:
            return False

    def names(self, prefix: str = "") -> list[str]:
        """The checkpoint names of the file's tensors that start with prefix."""
        out = list(TOP)
        layers = {int(n.split(".")[1]) for n in self.file.tensors if n.startswith("blk.")}
        out += [f"layers.{i}.{k}" for i in sorted(layers) for k in LAYER]
        return [n for n in out if n.startswith(prefix) and n in self]

    def shape(self, name: str) -> tuple[int, ...]:
        """The PyTorch shape of a tensor."""
        return tuple(self.file.tensors[gguf_name(name)].shape)

    def tensor(self, name: str):
        """A tensor in FP32."""
        import torch

        return torch.from_numpy(self.file.tensors[gguf_name(name)].dequantize().copy())

    def dense_part(self, name: str, rows: tuple[int, int] | None = None, cols: tuple[int, int] | None = None):
        """Rows and columns [start, stop) of a tensor of two dimensions, in FP32."""
        t = self.tensor(name)
        r0, r1 = rows if rows is not None else (0, t.shape[0])
        c0, c1 = cols if cols is not None else (0, t.shape[1])
        return t[r0:r1, c0:c1].contiguous()

    def close(self) -> None:
        """Nothing to release (the file is memory-mapped)."""

    def __enter__(self) -> "DrafterGGUF":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


INKLING_TOP = {"norm.weight": "output_norm.weight", "markov_head.dflare_norm.weight": "markov_ctx_norm.weight",
               "markov_head.markov_w1.weight": "markov_w1.weight", "markov_head.rnn_proj.weight": "joint_proj.weight",
               "markov_head.rnn_proj.bias": "joint_proj.bias"}
"""mtp.safetensors names of the Inkling 2 DSpark drafter's own tensors and their GGUF names (llama.cpp's
conversion/inkling2.py Inkling2DSparkModel)."""
INKLING_LAYER = {**LAYER, "self_attn.k_proj_ctx.weight": "attn_k_ctx.weight",
                 "self_attn.v_proj_ctx.weight": "attn_v_ctx.weight",
                 "self_attn.k_norm_ctx.weight": "attn_k_ctx_norm.weight", "dflare_norm.weight": "ctx_norm.weight"}
"""mtp.safetensors names of an Inkling 2 drafter layer's tensors (after layers.N.) and their GGUF names."""
UNSLOTH_TOP = {"norm.weight": "output_norm.weight", "markov_head.dflare_norm.weight": "dspark_norm.weight",
               "markov_head.markov_w1.weight": "markov_w1.weight", "markov_head.rnn_proj.weight": "joint_proj.weight",
               "markov_head.rnn_proj.bias": "joint_proj.bias", "markov_head.hidden_out.weight":
                   "dspark_hidden_out.weight", "markov_head.hidden_out.bias": "dspark_hidden_out.bias",
               "mask_embed": "mask_embd.weight", "fuse_weight": "dspark_fuse.weight"}
"""mtp.safetensors names of the Inkling 2 DSpark drafter's own tensors and their GGUF names in unsloth's layout."""
UNSLOTH_LAYER = {**INKLING_LAYER, "dflare_norm.weight": "dflare_norm.weight"}
"""mtp.safetensors names of a drafter layer's tensors and their GGUF names in unsloth's layout."""
UNSLOTH_MARK = "dspark_fuse.weight"
"""A tensor that only unsloth's layout has (fuse_weight as it is)."""


def markov_context_file(path: str | Path) -> Path | None:
    """The GGUF file of an Inkling 2 DSpark drafter in a folder (architecture dflash with has_markov_context, or
    unsloth's layout with UNSLOTH_MARK; for example unsloth's dspark-Inkling-2-Mini-Q8_0.gguf beside the model file),
    the first in name order, or None; path may also be that file. A GGUF file whose header cannot be read raises
    ValueError (readable_header)."""
    p = Path(path)
    for f in [p] if p.is_file() else sorted(p.glob("*.gguf")) if p.is_dir() else []:
        h = readable_header(f)
        m = h.metadata
        if m.get("general.architecture") not in DRAFTER_ARCHITECTURES:
            continue
        if m.get("dflash.has_markov_context") or any(t[0] == UNSLOTH_MARK for t in h.tensors):
            return f
    return None


class InklingDraftGGUF:
    """The Inkling 2 DSpark drafter of a GGUF file (markov_context_file) under the names of mtp.safetensors
    (tensor(), FP32), for seventy/model/inkling2_dspark.py. In the mainline layout (folded is True) the converter
    wrote three tensors in another form, given here as the drafter uses them: mask_embed is the first of the
    mask_embd rows (copies of the one embedding), alpha() the softmax rows of fuse_weight (ctx_mix of each layer, then
    markov_ctx_mix, FP32 as the converter computed them), and fold() the target head times hidden_out and its bias
    over the unpadded vocabulary (markov_w2: FP64 products, stored as FP32 or BF16). Unsloth's layout (folded is
    False) keeps fuse_weight, hidden_out and the padded markov_w1 as they are: the drafter folds them with the
    target's head, as from mtp.safetensors."""

    def __init__(self, path: str | Path):
        f = markov_context_file(path)
        if f is None:
            raise FileNotFoundError(f"no Inkling 2 DSpark GGUF file in {path}")
        self.file = GGUFFile(f)
        self.layers = int(self.file.metadata["dflash.block_count"])
        self.folded = UNSLOTH_MARK not in self.file.tensors

    def _value(self, name: str):
        import torch

        return torch.from_numpy(self.file.tensors[name].dequantize().copy())

    def tensor(self, name: str):
        """A tensor of mtp.safetensors (FP32); in the mainline layout markov_w1 has the rows of the unpadded
        vocabulary only."""
        top, layer = (INKLING_TOP, INKLING_LAYER) if self.folded else (UNSLOTH_TOP, UNSLOTH_LAYER)
        if name == "mask_embed" and self.folded:
            return self._value("mask_embd.weight")[0].contiguous()
        if name in top:
            return self._value(top[name])
        m = _LAYER_NAME.fullmatch(name)
        if m is None or m.group(2) not in layer:
            raise KeyError(name)
        return self._value(f"blk.{m.group(1)}.{layer[m.group(2)]}")

    def alpha(self):
        """softmax(fuse_weight, -1) [layers + 1, target features] in FP32."""
        import torch

        if not self.folded:
            return torch.softmax(self.tensor("fuse_weight").float(), dim=-1)
        rows = [self._value(f"blk.{i}.ctx_mix.weight") for i in range(self.layers)]
        return torch.stack(rows + [self._value("markov_ctx_mix.weight")])

    def fold(self):
        """(head x hidden_out [unpadded vocabulary, rank], head x hidden_bias [unpadded vocabulary]) in FP32, from a
        file in the mainline layout (folded)."""
        if not self.folded:
            raise ValueError(f"{self.file.path}: unsloth's layout keeps hidden_out; fold it with the target's head")
        return self._value("markov_w2.weight"), self._value("markov_w2.bias").reshape(-1)
