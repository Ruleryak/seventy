"""GGUF files (llama.cpp): the header, the tensors as memory-mapped blocks, and their dequantization on the CPU.

A GGUF file is a header (magic, version 3, metadata key-value pairs, tensor infos: name, dimensions with the
fastest first, type, offset) and the tensor data after it, aligned (general.alignment, default 32). A model may come
in split files (split.count): the first has the metadata, every file has its own tensor infos. A tensor of type T
is a sequence of T's blocks along its first dimension (ne0), row after row.

The block formats and their dequantization follow ggml (ggml/src/ggml-quants.c and ggml-common.h of llama.cpp, MIT
License, Copyright (c) 2023-2026 The ggml authors), vectorized over the blocks with NumPy: F32, F16, BF16, Q4_0,
Q4_1, Q5_0, Q5_1, Q8_0, Q2_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
IQ4_NL, IQ4_XS, MXFP4, NVFP4 and F8_E4M3. The lookup tables of the i-quants and the E2M1 values of MXFP4 and NVFP4
are in seventy/gguf_tables.py.

An NVFP4 tensor can come with a companion F32 tensor `<name>.scale` (one value, or one value per expert) that
multiplies the product with the weight (llama.cpp's convert_hf_to_gguf.py writes it from the ModelOpt outer scale,
amax / denominator). dequantize() does not apply it; nvfp4_blocks_to_modelopt() gives the blocks in the layout of
seventy.nvfp4.Nvfp4Weight, whose global_scale is 1 / scale.

F8_E4M3 (GGML type 43) holds one OCP FP8 E4M3 byte per value and no block scale; llama.cpp's converter keeps the bytes
of an FP8 checkpoint and writes the checkpoint's scale as the F32 tensor `<name>.scale` (one value). seventy reads this
type only for the tensors of TABLE_TYPES (the PLE n-gram table of qwen4exp, with its scale applied to the gathered
rows, as llama.cpp applies it); a file with an F8_E4M3 tensor elsewhere is refused (table_type_problem).
"""

from __future__ import annotations

import functools
import mmap
import re
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import families, mapped
from .folder_cache import kept_once
from . import gguf_tables as tables

TYPE_NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K",
              12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 16: "IQ2_XXS", 19: "IQ1_S", 29: "IQ1_M",
              17: "IQ2_XS", 18: "IQ3_XXS", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 30: "BF16",
              39: "MXFP4", 40: "NVFP4", 42: "Q2_0", 43: "F8_E4M3"}
"""The GGML types this module reads, by type id."""

BLOCKS = {"F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q4_0": (32, 18), "Q8_0": (32, 34), "Q2_0": (64, 18),
          "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24), "Q2_K": (256, 84), "Q3_K": (256, 110),
          "IQ1_S": (256, 50), "IQ1_M": (256, 56),
          "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210), "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74),
          "IQ2_S": (256, 82), "IQ3_XXS": (256, 98), "IQ3_S": (256, 110), "IQ4_NL": (32, 18), "IQ4_XS": (256, 136),
          "MXFP4": (32, 17), "NVFP4": (64, 36), "F8_E4M3": (1, 1)}
"""(values, bytes) of one block of each type."""

TABLE_TYPES = {"F8_E4M3": ("per_layer_token_embd.weight",)}
"""The types that seventy reads only in some tensors, with those tensors' names: F8_E4M3 only as the PLE n-gram table
(model.qwen4_exp.NGramTable: host memory, rows gathered and multiplied by the table's one scale). No GGUF build writes
F8_E4M3 projections, embedding tables, output heads or experts that seventy serves; a file with one is refused."""

FLOAT_TYPES = ("F32", "F16", "BF16")
"""The types that hold values, not blocks. Routed experts of these types load as FP16 values (expert_values), which
--expert-offload moves as the experts of a BF16 checkpoint (memory.gguf_gpu_stack_bytes)."""

_VALUE_TYPES = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def table_type_problem(name: str, kind: str | None) -> str | None:
    """The reason to refuse tensor name of type kind when kind is a type of TABLE_TYPES and name is not one of the
    tensors that seventy reads in that type, else None."""
    names = TABLE_TYPES.get(kind)
    if names is None or name in names:
        return None
    ids = {v: k for k, v in TYPE_NAMES.items()}
    return (f"tensor {name} is {kind} (GGML type {ids[kind]}), which seventy reads only for {', '.join(names)} (the "
            "PLE n-gram table)")


def tensor_problems(tensors) -> list[str]:
    """The reasons to refuse the GGUF tensors (name, dims, type name) of one model (all its files): a type of
    TABLE_TYPES outside its tensors (table_type_problem), and a scale `<name>.scale` of such a tensor that is not one
    F32 value (llama.cpp refuses it too)."""
    out = []
    found = {name: (dims, kind) for name, dims, kind in tensors}
    for name, _, kind in tensors:
        problem = table_type_problem(name, kind)
        if problem:
            out.append(problem)
        elif kind in TABLE_TYPES:
            scale = name.removesuffix(".weight") + ".scale"
            dims, scale_kind = found.get(scale, ((1,), "F32"))
            if scale_kind != "F32" or int(np.prod(dims, dtype=np.int64)) != 1:
                out.append(f"tensor {scale} must be one F32 value, not {scale_kind} {list(dims)}")
    return out


GGML_MAX_DIMS = 4
"""The dimensions of every ggml tensor (ne)."""


def ggml_dims(dims: tuple[int, ...]) -> tuple[int, ...]:
    """The dimensions of a GGUF tensor as its file gives them (fastest first). Some writers store each tensor with all
    GGML_MAX_DIMS dimensions of ggml (a norm of 256 values as 256 x 1 x 1 x 1, the MTP file of dealignai's
    Qwen4-35B-A3B-UNCENSORED-GGUF and unsloth's NemoChonk files): for those, the dimensions of 1 after the last larger
    one are ggml's padding, not dimensions (ggml_n_dims; llama.cpp reads the two forms as the same tensor). A tensor
    with fewer dimensions keeps them all: the converter writes a [1, n] weight as n x 1 (a confidence head)."""
    if len(dims) != GGML_MAX_DIMS:
        return tuple(dims)
    n = len(dims)
    while n > 1 and dims[n - 1] == 1:
        n -= 1
    return tuple(dims[:n])


@dataclass(frozen=True)
class Tensor:
    """One tensor of a GGUF file: dims with the fastest first (ggml ne, ggml_dims), the type name, and its raw blocks
    as a uint8 array [rows, bytes per row] (memory-mapped, read-only pages: mapped.bytes_of) where rows is the product
    of dims[1:]."""

    name: str
    dims: tuple[int, ...]
    type: str
    data: np.ndarray

    @property
    def shape(self) -> tuple[int, ...]:
        """The PyTorch shape (slowest dimension first)."""
        return tuple(reversed(self.dims))

    def dequantize(self) -> np.ndarray:
        """FP32 values in the PyTorch shape."""
        return dequantize(self.data, self.type).reshape(self.shape)


class TruncatedHeader(ValueError):
    """The bytes end before the GGUF header does (a truncated file, or too few first bytes of a remote file)."""


class _Header:
    def __init__(self, buf: memoryview, strings: bool = True):
        self.buf, self.pos, self.keep = buf, 0, strings

    def take(self, fmt: str):
        if self.pos + struct.calcsize("<" + fmt) > len(self.buf):
            raise TruncatedHeader("the GGUF header ends before its last field (a truncated or partial file)")
        v = struct.unpack_from("<" + fmt, self.buf, self.pos)
        self.pos += struct.calcsize("<" + fmt)
        return v[0] if len(v) == 1 else v

    def string(self) -> str:
        n = self.take("Q")
        s = bytes(self.buf[self.pos : self.pos + n]).decode("utf-8", "replace")
        self.pos += n
        return s

    def strings(self, n: int) -> list[str]:
        """n strings in a row (a string array: a tokenizer vocabulary has hundreds of thousands); without
        self.keep, the strings are skipped and the value is None."""
        buf, pos, end, out = self.buf, self.pos, len(self.buf), []
        for _ in range(n):
            if pos + 8 > end:
                raise TruncatedHeader("the GGUF header ends before its last field (a truncated or partial file)")
            size = struct.unpack_from("<Q", buf, pos)[0]
            if pos + 8 + size > end:
                raise TruncatedHeader("the GGUF header ends before its last field (a truncated or partial file)")
            if self.keep:
                out.append(str(buf[pos + 8 : pos + 8 + size], "utf-8", "replace"))
            pos += 8 + size
        self.pos = pos
        return out if self.keep else None

    def value(self, t: int):
        if t in _VALUE_TYPES:
            return self.take(_VALUE_TYPES[t])
        if t == 8:
            return self.string()
        if t == 9:
            item, n = self.take("I"), self.take("Q")
            if item == 8:
                return self.strings(n)
            if item in _VALUE_TYPES and item != 7:
                fmt = _VALUE_TYPES[item]
                size = struct.calcsize("<" + fmt)
                if self.pos + n * size > len(self.buf):
                    raise TruncatedHeader("the GGUF header ends before its last field (a truncated or partial file)")
                arr = np.frombuffer(self.buf, dtype=np.dtype("<" + fmt), count=n, offset=self.pos)
                self.pos += n * size
                return arr
            return [self.value(item) for _ in range(n)]
        raise ValueError(f"unknown GGUF value type {t}")


def read_header(head: bytes, strings: bool = True) -> tuple[dict, list[tuple[str, tuple[int, ...], str | None]]]:
    """(metadata, [(tensor name, dims, type name or None)]) from the first bytes of a GGUF file (enough of it for
    the header; TruncatedHeader when it is cut off): for files that are not on this machine, such as a repository's
    files before a download. Without strings, string arrays (the tokenizer) are skipped and read as None, except
    those of the Hadamard rotation (HADAMARD_KEY: the names of its weights, which hadamard_problem reads)."""
    h = _Header(memoryview(head), strings)
    if h.take("4s") != b"GGUF":
        raise ValueError("not a GGUF file")
    if h.take("I") != 3:
        raise ValueError("only GGUF version 3 is read")
    n_tensors, n_kv = h.take("Q"), h.take("Q")
    metadata = {}
    for _ in range(n_kv):
        key = h.string()
        h.keep = strings or key.startswith(HADAMARD_KEY)
        metadata[key] = h.value(h.take("I"))
    tensors = []
    for _ in range(n_tensors):
        name = h.string()
        dims = ggml_dims(tuple(h.take("Q") for _ in range(h.take("I"))))
        tensors.append((name, dims, TYPE_NAMES.get(h.take("I"))))
        h.take("Q")
    return metadata, tensors


class GGUFFile:
    """One GGUF file, memory-mapped: metadata (dict; numeric arrays as NumPy arrays) and tensors (dict by name).
    Without tokenizer, the string arrays of the tokenizer.ggml. keys (the vocabulary and the merges: hundreds of
    thousands of strings) are skipped and read as None."""

    def __init__(self, path: str | Path, tokenizer: bool = True):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            self.map = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        mapped.register(self.map, self.path)
        file_bytes = mapped.bytes_of(self.map)
        buf = memoryview(self.map)
        h = _Header(buf)
        magic = h.take("4s")
        if magic != b"GGUF":
            raise ValueError(f"{self.path} is not a GGUF file")
        version = h.take("I")
        if version != 3:
            raise ValueError(f"{self.path}: GGUF version {version} is not supported (3 is)")
        n_tensors, n_kv = h.take("Q"), h.take("Q")
        self.metadata: dict = {}
        for _ in range(n_kv):
            key = h.string()
            h.keep = tokenizer or not key.startswith("tokenizer.ggml.")
            self.metadata[key] = h.value(h.take("I"))
        infos = []
        for _ in range(n_tensors):
            name = h.string()
            dims = ggml_dims(tuple(h.take("Q") for _ in range(h.take("I"))))
            infos.append((name, dims, h.take("I"), h.take("Q")))
        align = int(self.metadata.get("general.alignment", 32))
        start = -(-h.pos // align) * align
        self.tensors: dict[str, Tensor] = {}
        for name, dims, t, offset in infos:
            kind = TYPE_NAMES.get(t)
            if kind is None:
                raise ValueError(f"{self.path}: tensor {name} has GGML type {t}, which seventy does not read")
            problem = table_type_problem(name, kind)
            if problem:
                raise ValueError(f"{self.path}: {problem}")
            values, size = BLOCKS[kind]
            if dims[0] % values:
                raise ValueError(f"{self.path}: tensor {name} rows of {dims[0]} are not whole {kind} blocks")
            rows = int(np.prod(dims[1:], dtype=np.int64)) if len(dims) > 1 else 1
            per_row = dims[0] // values * size
            if start + offset + rows * per_row > len(self.map):
                raise ValueError(f"{self.path}: tensor {name} runs past the end of the file")
            data = file_bytes[start + offset : start + offset + rows * per_row]
            self.tensors[name] = Tensor(name, dims, kind, data.reshape(rows, per_row))


@dataclass(frozen=True)
class Header:
    """A GGUF file's header without its data: metadata (numeric arrays copied, without the tokenizer's arrays) and
    per tensor (name, dims, type name, bytes)."""

    metadata: dict
    tensors: tuple[tuple[str, tuple[int, ...], str, int], ...]


def header(path: str | Path) -> Header:
    """The Header of a GGUF file, read once per version of the file (path, size and time of change) and not kept
    open, so that a deleted file frees its space: the panel checks its folders on each visit, and a header with a
    tokenizer vocabulary takes about a second to read."""
    st = Path(path).stat()
    return _header(str(path), st.st_size, st.st_mtime_ns)


def token_ids(path: str | Path, names: tuple[str, ...]) -> dict[str, int]:
    """The ids of the tokens names in the vocabulary of a GGUF file (tokenizer.ggml.tokens; the first id of a token
    that is there twice), for the names that it holds. Header leaves the vocabulary out; this reads it once per version
    of the file and names."""
    st = Path(path).stat()
    return dict(_token_ids(str(path), st.st_size, st.st_mtime_ns, tuple(names)))


@functools.lru_cache(maxsize=16)
def _token_ids(path: str, size: int, mtime: int, names: tuple[str, ...]) -> tuple[tuple[str, int], ...]:
    want, found = set(names), {}
    for i, token in enumerate(GGUFFile(path).metadata.get("tokenizer.ggml.tokens") or ()):
        if token in want and token not in found:
            found[token] = i
    return tuple(found.items())


def embedding_rows(h: Header, name: str = "token_embd.weight") -> int | None:
    """The rows (vocabulary size) of the token embedding tensor of a GGUF header, or None without one."""
    for tensor, dims, _, _ in h.tensors:
        if tensor == name:
            return int(dims[1]) if len(dims) > 1 else None
    return None


@kept_once(64)
def _header(path: str, size: int, mtime: int) -> Header:
    g = GGUFFile(path, tokenizer=False)
    meta = {k: np.array(v) if isinstance(v, np.ndarray) else v for k, v in g.metadata.items()
            if not (k.startswith("tokenizer.ggml.") and (v is None or isinstance(v, (list, np.ndarray))))}
    return Header(meta, tuple((n, t.dims, t.type, t.data.nbytes) for n, t in g.tensors.items()))


PROJECTOR_WORD = "mmproj"
"""The word that names a vision projector file (llama.cpp's mmproj-F16.gguf; Model-mmproj-BF16.gguf in other
repositories)."""


def is_projector_name(name: str | Path) -> bool:
    """Whether a GGUF file name names a vision projector file: PROJECTOR_WORD (any case) is a part of the file name
    between separators (characters other than letters and digits), at its start or after the model's name. This is
    the rule of each place that sorts files by name only: the panel's GGUF variants and the projector file of its
    Download (and so of --model OWNER/NAME:VARIANT). On local disk, is_projector also reads the header."""
    return PROJECTOR_WORD in re.split(r"[^0-9a-z]+", Path(name).name.lower())


def is_projector_header(metadata: dict) -> bool:
    """Whether the metadata of a GGUF header is that of a vision projector file: GGUF architecture "clip", file type
    "mmproj" or the projector's clip.* keys (llama.cpp writes all three)."""
    return (metadata.get("general.architecture") == "clip" or metadata.get("general.type") == PROJECTOR_WORD
            or any(str(k).startswith("clip.") for k in metadata))


def is_projector(path: str | Path) -> bool:
    """Whether a local GGUF file is a vision projector file: its name (is_projector_name) and its header
    (is_projector_header) agree. A model file whose name holds PROJECTOR_WORD stays a model file. When the header
    cannot be read, the name decides (the read of the file reports the damage)."""
    if not is_projector_name(path):
        return False
    try:
        return is_projector_header(header(path).metadata)
    except (OSError, ValueError):
        return True


def vision_file(path: str | Path) -> Path | None:
    """The vision projector file of a GGUF folder (is_projector; the vision tower and its merger), the first in name
    order, or None."""
    p = Path(path)
    found = [f for f in sorted(p.glob("*.gguf")) if is_projector(f)] if p.is_dir() else []
    return found[0] if found else None


def folder_files(path: str | Path) -> list[Path]:
    """The GGUF files of a GGUF folder: its own, then those of its MTP subfolder (where unsloth's repositories keep
    the MTP file)."""
    p = Path(path)
    return sorted(p.glob("*.gguf")) + sorted(p.glob("MTP/*.gguf"))


DRAFTER_ARCHITECTURES = ("dflash",)
"""GGUF architectures of llama.cpp's drafter files (the DFlash and DSpark drafters, for example unsloth's
dspark-Inkling-2-Mini-Q8_0.gguf and openbmb's MiniCPM5-15B-A2.5B-DSpark.gguf). They are not model files; seventy
reads the DSpark ones as drafters (seventy/gguf_drafter.py): a folder of its own, or the Inkling 2 drafter beside the
model file, as llama.cpp's repositories keep it."""


def model_files(path: str | Path) -> tuple[list[Path], list[Path]]:
    """(the model's GGUF files, the MTP files) in a GGUF folder (or a single GGUF file), the first file of a split
    model first (folder_files). An MTP file is a single file with llama.cpp's nextn layer and few tensors. Vision
    projector files (is_projector) and drafter files (DRAFTER_ARCHITECTURES) are neither. A folder with the files of
    more than one model (names that differ beyond the split suffix -0000k-of-0000n) raises ValueError with their names:
    seventy reads one model per folder and never picks one of them."""
    files = [f for f in folder_files(path) if not is_projector(f)] if Path(path).is_dir() else [Path(path)]
    heads = {f: header(f) for f in files}
    if Path(path).is_dir():
        heads = {f: g for f, g in heads.items()
                 if g.metadata.get("general.architecture") not in DRAFTER_ARCHITECTURES}
        files = list(heads)
    mtp = [f for f, g in heads.items() if int(g.metadata.get(f"{g.metadata.get('general.architecture')}"
                                                              ".nextn_predict_layers", 0) or 0) > 0
           and int(g.metadata.get("split.count", 1)) == 1 and len(g.tensors) < 100]
    main = [f for f in files if f not in mtp]
    models = sorted({re.sub(r"-\d{5}-of-\d{5}$", "", f.stem) for f in main})
    if len(models) > 1:
        raise ValueError(f"{path} holds {len(models)} GGUF models ({', '.join(models)}); seventy reads one model per "
                         f"folder: put each model in a folder of its own")
    first = [f for f in main if "-00001-of-" in f.name] or main[:1]
    return first + [f for f in main if f not in first], mtp


def model_metadata(path: str | Path) -> dict | None:
    """The metadata of the first model file of a GGUF folder (model_files), or None without one. A file that cannot
    be read raises (OSError, ValueError)."""
    main, _ = model_files(path)
    return header(main[0]).metadata if main else None


def model_architecture(path: str | Path) -> str | None:
    """The general.architecture of the first model file of a GGUF folder (model_files), or None without one. A
    file that cannot be read raises (OSError, ValueError)."""
    meta = model_metadata(path)
    return meta.get("general.architecture") if meta is not None else None


def config_overrides(path: str | Path) -> dict:
    """The text config values that a GGUF model's metadata sets over the config.json of its Hugging Face model: the
    count of routed experts and of experts per token (an expert-pruned model, such as ISTA-DASLab's Coder release of
    Flash-Next with 256 of each layer's 512 experts, keeps the original model's config.json). A file that cannot be
    read raises (OSError, ValueError): the counts of the base config.json would then be wrong for a pruned model."""
    main, _ = model_files(path)
    m = header(main[0]).metadata if main else {}
    arch = m.get("general.architecture", "")
    out = {}
    for key, name in (("expert_count", "num_experts"), ("expert_used_count", "num_experts_per_tok")):
        if f"{arch}.{key}" in m:
            out[name] = int(m[f"{arch}.{key}"])
    return out


HADAMARD_KEY = "prism.hadamard."
"""The metadata of GGUF weights that hold a Hadamard rotation (PrismML's format, as llama.cpp reads it:
llama_model_base::load_hparams_hadamard): version, block_size, transform, axis, sign_mode, sign_widths, sign_values,
weight_names, inverse_weight_names, gdn_v_grouped, tied_output."""

HADAMARD_FOLDED = ("attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate", "attn_qkv_gate", "attn_output", "ffn_gate",
                   "ffn_up", "ffn_down", "ssm_out")
"""The weights blk.N.KIND.weight that seventy reads with a Hadamard rotation (the projections of the layers of the Qwen
models that seventy keeps as Linear modules), and output.weight. llama.cpp also reads routed and shared experts and
other architectures so: seventy refuses those files (hadamard_problem)."""

HADAMARD_ARCHITECTURES = ("qwen35", "qwen35moe")
"""The GGUF architectures whose weights seventy reads with a Hadamard rotation."""


@dataclass(frozen=True, eq=False)
class Rotation:
    """The Hadamard rotation of a GGUF weight (prism.hadamard): a weight W_f = W D H holds the weight W, so that
    W x = W_f (H (D x)); a latent table row z (token_embd) holds the row D (H z). H: the normalized
    Sylvester-Walsh-Hadamard matrix of block values (entry (r, c) = (-1)^popcount(r & c) / sqrt(block)) on each run of
    block values of the input; D: the signs of the input width (None: all +1). grouped: a Gated DeltaNet output
    projection whose rotation reads the value heads in the grouped order (key group by key group, as the Hugging Face
    checkpoint) instead of llama.cpp's tile-major order (prism.hadamard.gdn_v_grouped)."""

    block: int
    signs: np.ndarray | None
    grouped: bool = False

    def same(self, other: "Rotation") -> bool:
        """Whether other rotates the same input (the projections that read one input share their rotation)."""
        return (self.block == other.block and self.grouped == other.grouped
                and (self.signs is None) == (other.signs is None)
                and (self.signs is None or np.array_equal(self.signs, other.signs)))


@functools.lru_cache(maxsize=4)
def hadamard_matrix(block: int) -> np.ndarray:
    """H of Rotation for block values (FP32 [block, block], symmetric; H H = I)."""
    r = np.arange(block, dtype=np.int64)
    m = r[:, None] & r[None, :]
    parity = np.zeros_like(m)
    while m.any():
        parity ^= m & 1
        m >>= 1
    return (np.where(parity, -1.0, 1.0) / np.sqrt(block)).astype(np.float32)


def walsh_hadamard(x: np.ndarray, block: int) -> np.ndarray:
    """H x on each run of block values of the last dimension of x (H of Rotation), in FP32: one matrix product (a
    5120 x 17408 weight in 0.4 s on 4 threads; the butterflies in NumPy took 4.6 s)."""
    return (np.asarray(x, dtype=np.float32).reshape(-1, block) @ hadamard_matrix(block)).reshape(x.shape)


def fold_rows(x: np.ndarray, rot: Rotation) -> np.ndarray:
    """The rows of a weight W (the last dimension its input) as the rows of W D H, the weight that reads the rotated
    input H (D x): H (D w) for each row w."""
    return walsh_hadamard(x * rot.signs if rot.signs is not None else x, rot.block)


def unfold_rows(x: np.ndarray, rot: Rotation) -> np.ndarray:
    """The rows of a weight W_f = W D H as the rows of W (D (H w) for each row w); also the rows of a latent table
    (token_embd) as embedding rows."""
    y = walsh_hadamard(x, rot.block)
    return y * rot.signs if rot.signs is not None else y


def hadamard_problem(metadata: dict) -> str | None:
    """Why seventy cannot read the Hadamard rotation of a GGUF model file by the metadata of its header, or None (no
    rotation, or one that seventy reads): version 1 (version 2 ties the output head to the latent token table), the
    normalized Sylvester-Walsh-Hadamard transform of power-of-two blocks on the input (last) dimension, identity or
    explicit signs, an architecture of HADAMARD_ARCHITECTURES, rotated weights of HADAMARD_FOLDED and output.weight,
    and at most the latent token table token_embd.weight. The engine's check before loading and the panel's Hub check
    of a variant give this reason (families.Family.gguf_problem)."""
    if f"{HADAMARD_KEY}version" not in metadata:
        return None
    m = {k[len(HADAMARD_KEY):]: v for k, v in metadata.items() if k.startswith(HADAMARD_KEY)}
    version = int(m["version"])
    if version != 1:
        return (f"prism.hadamard version {version}: seventy reads version 1 of the Hadamard rotation (version 2 ties "
                f"the output head to the token table)")
    if m.get("tied_output"):
        return "prism.hadamard.tied_output: seventy does not read a Hadamard rotation with a tied output head"
    block = int(m.get("block_size", 0) or 0)
    if block < 2 or block & (block - 1):
        return f"prism.hadamard.block_size {block}: the Hadamard block must be a power of two"
    for key, want in (("transform", "normalized-sylvester-walsh-hadamard"), ("axis", "input-last-dimension")):
        if m.get(key) != want:
            return f"prism.hadamard.{key} {m.get(key)!r}: seventy reads {want!r}"
    mode = m.get("sign_mode")
    if mode not in ("identity", "explicit"):
        return f"prism.hadamard.sign_mode {mode!r}: seventy reads 'identity' and 'explicit'"
    if mode == "explicit":
        widths = [int(w) for w in np.asarray(m.get("sign_widths", []), dtype=np.int64)]
        values = np.asarray(m.get("sign_values", []), dtype=np.int64)
        if not widths or any(w <= 0 or w % block for w in widths) or len(set(widths)) != len(widths):
            return f"prism.hadamard.sign_widths {widths}: each must be a positive multiple of the block, once"
        if sum(widths) != len(values) or not np.isin(values, (-1, 1)).all():
            return "prism.hadamard.sign_values: the values must be +1 or -1, as many as the sign widths together"
    arch = metadata.get("general.architecture")
    if arch not in HADAMARD_ARCHITECTURES:
        return (f"a Hadamard rotation (prism.hadamard) of the GGUF architecture {arch!r}: seventy reads it for "
                f"{', '.join(HADAMARD_ARCHITECTURES)}")
    names = m.get("weight_names")
    if not names:
        return "prism.hadamard.weight_names is empty"
    for name in names:
        kind = re.fullmatch(r"blk\.\d+\.(.+)\.weight", str(name))
        if str(name) != "output.weight" and (kind is None or kind.group(1) not in HADAMARD_FOLDED):
            return (f"the weight {name} holds a Hadamard rotation (prism.hadamard): seventy reads it for the "
                    f"projections of the layers ({', '.join(HADAMARD_FOLDED)}) and output.weight only")
    for name in m.get("inverse_weight_names") or ():
        if str(name) != "token_embd.weight":
            return f"prism.hadamard.inverse_weight_names {name}: seventy reads token_embd.weight only"
    return None


def hadamard_folder(path: str | Path) -> bool:
    """Whether the GGUF model of a folder holds a Hadamard rotation (prism.hadamard metadata in its first model file);
    False for a file that cannot be read (the reader reports it)."""
    try:
        meta = model_metadata(path)
    except (OSError, ValueError):
        return False
    return meta is not None and f"{HADAMARD_KEY}version" in meta


def hadamard_rotations(metadata: dict, dims: dict[str, tuple[int, ...]]) -> tuple[dict, dict]:
    """({weight name: Rotation} of the rotated weights, {table name: Rotation} of the latent tables) of a GGUF model
    file by its metadata (hadamard_problem must be None) and its tensors' dims (GGUF order, the input first). Raises
    ValueError for a named weight that the file does not hold, or an input width without its signs or not a multiple
    of the block."""
    if f"{HADAMARD_KEY}version" not in metadata:
        return {}, {}
    m = {k[len(HADAMARD_KEY):]: v for k, v in metadata.items() if k.startswith(HADAMARD_KEY)}
    block = int(m["block_size"])
    signs: dict[int, np.ndarray] = {}
    if m.get("sign_mode") == "explicit":
        values = np.asarray(m["sign_values"], dtype=np.float32)
        off = 0
        for w in np.asarray(m["sign_widths"], dtype=np.int64).tolist():
            signs[w] = values[off : off + w]
            off += w
    grouped = bool(m.get("gdn_v_grouped", False))

    def rotation(name: str) -> Rotation:
        if name not in dims:
            raise ValueError(f"the Hadamard rotation (prism.hadamard) names {name}, which the GGUF file does not hold")
        width = int(dims[name][0])
        if width % block or (signs and width not in signs):
            raise ValueError(f"the Hadamard rotation (prism.hadamard) of {name}: its input of {width} values has no "
                             f"signs or is not a multiple of the block {block}")
        return Rotation(block, signs.get(width), grouped and ".ssm_out." in name)

    return ({str(n): rotation(str(n)) for n in m.get("weight_names") or ()},
            {str(n): rotation(str(n)) for n in m.get("inverse_weight_names") or ()})


def open_model(path: str | Path) -> tuple[dict, dict[str, Tensor]]:
    """(metadata of the first file, tensors of all files) of a GGUF model: path is its first file (a split model's
    other files, -0000k-of-0000n.gguf, are found next to it)."""
    first = GGUFFile(path)
    tensors = dict(first.tensors)
    count = int(first.metadata.get("split.count", 1))
    if count > 1:
        p = Path(path)
        stem = p.name
        marker = f"-00001-of-{count:05d}.gguf"
        if not stem.endswith(marker):
            raise ValueError(f"{p} is a split GGUF model; give its first file (*{marker})")
        for k in range(2, count + 1):
            other = GGUFFile(p.with_name(stem[: -len(marker)] + f"-{k:05d}-of-{count:05d}.gguf"))
            tensors.update(other.tensors)
    return first.metadata, tensors


def _f16(b: np.ndarray) -> np.ndarray:
    return b.copy().view(np.float16).astype(np.float32)[..., 0]


def _u32(b: np.ndarray) -> np.ndarray:
    return b.copy().view("<u4")


def _grid_bytes(grid, n: int) -> np.ndarray:
    return np.array(grid, dtype="<u8" if n == 8 else "<u4").view(np.uint8).reshape(len(grid), n)


_IQ2XXS = _grid_bytes(tables.IQ2XXS_GRID, 8).astype(np.float32)
_IQ2XS = _grid_bytes(tables.IQ2XS_GRID, 8).astype(np.float32)
_IQ2S = _grid_bytes(tables.IQ2S_GRID, 8).astype(np.float32)
_IQ3XXS = _grid_bytes(tables.IQ3XXS_GRID, 4).astype(np.float32)
_IQ3S = _grid_bytes(tables.IQ3S_GRID, 4).astype(np.float32)
_IQ1S = np.array(tables.IQ1S_GRID, dtype="<u8").view(np.int8).reshape(-1, 8).astype(np.float32)
_KSIGNS = np.array(tables.KSIGNS_IQ2XS, dtype=np.uint8)
_KVALUES = np.array(tables.KVALUES_IQ4NL, dtype=np.float32)
_MXFP4 = np.array(tables.KVALUES_MXFP4, dtype=np.float32)


def _ue4m3_half_table() -> np.ndarray:
    """The 256 NVFP4 scale bytes as FP32, halved (ggml_ue4m3_to_fp32): the sign bit is ignored, 0 and 0x7F give 0,
    exponent e = bits 3-6, mantissa m = bits 0-2: m * 2^-9 for e = 0, else (1 + m / 8) * 2^(e - 7)."""
    codes = np.arange(256)
    e, m = (codes >> 3) & 15, (codes & 7).astype(np.float64)
    v = np.where(e == 0, np.ldexp(m, -9), np.ldexp(1 + m / 8, e - 7))
    v[(codes == 0) | (codes == 0x7F)] = 0.0
    return (v * 0.5).astype(np.float32)


_UE4M3_HALF = _ue4m3_half_table()


def _e4m3_table() -> np.ndarray:
    """The 256 F8_E4M3 bytes as FP32 (ggml_f8_e4m3_to_fp32, OCP FP8 E4M3): sign = bit 7, exponent e = bits 3-6 (bias
    7), mantissa m = bits 0-2: m * 2^-9 for e = 0, else (1 + m / 8) * 2^(e - 7); 0x7F and 0xFF are NaN (no infinity;
    the largest value is 448). 0x80 is -0."""
    codes = np.arange(256)
    e, m = (codes >> 3) & 15, (codes & 7).astype(np.float64)
    v = np.where(e == 0, np.ldexp(m, -9), np.ldexp(1 + m / 8, e - 7))
    v = np.where(codes & 0x80, -v, v)
    v[(codes & 0x7F) == 0x7F] = np.nan
    return v.astype(np.float32)


_E4M3 = _e4m3_table()
_IQ1S_DELTA = np.float32(tables.IQ1S_DELTA)
_HALF, _QUARTER = np.float32(0.5), np.float32(0.25)
_BITS8 = np.array(tables.KMASK_IQ2XS, dtype=np.uint8)


def _signs(bits: np.ndarray) -> np.ndarray:
    """+1 / -1 [..., 8] of the 8 bits of each byte of bits [...] (bit j: value j)."""
    return np.where((bits[..., None] & _BITS8) != 0, -1.0, 1.0).astype(np.float32)


def _scale_min_k4(scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The 8 6-bit scales and mins [nb, 8] of the K-quant scales [nb, 12] (ggml get_scale_min_k4)."""
    q = scales.astype(np.int32)
    sc = np.empty(q.shape[:-1] + (8,), np.float32)
    mn = np.empty_like(sc)
    sc[..., :4] = q[..., 0:4] & 63
    mn[..., :4] = q[..., 4:8] & 63
    sc[..., 4:] = (q[..., 8:12] & 0xF) | ((q[..., 0:4] >> 6) << 4)
    mn[..., 4:] = (q[..., 8:12] >> 4) | ((q[..., 4:8] >> 6) << 4)
    return sc, mn


def _blocks(kind: str, b: np.ndarray) -> np.ndarray:
    """FP32 values [nb, block values] of raw blocks b [nb, block bytes]."""
    if kind == "Q8_0":
        return _f16(b[:, 0:2])[:, None] * b[:, 2:].view(np.int8).astype(np.float32)
    if kind == "Q4_0":
        q = b[:, 2:]
        v = np.concatenate((q & 0xF, q >> 4), axis=1).astype(np.float32) - 8
        return _f16(b[:, 0:2])[:, None] * v
    if kind in ("Q4_1", "Q5_0", "Q5_1"):
        d = _f16(b[:, 0:2])
        m = _f16(b[:, 2:4]) if kind != "Q5_0" else None
        q = b[:, -16:]
        v = np.concatenate((q & 0xF, q >> 4), axis=1).astype(np.int32)
        if kind != "Q4_1":
            qh = _u32(b[:, (2 if kind == "Q5_0" else 4) : (6 if kind == "Q5_0" else 8)])
            v |= (((qh >> np.arange(32, dtype=np.uint32)) & 1) << 4).astype(np.int32)
        if kind == "Q5_0":
            return d[:, None] * (v - 16).astype(np.float32)
        return d[:, None] * v.astype(np.float32) + m[:, None]
    if kind == "Q2_K":
        sc = b[:, 0:16].astype(np.int32)
        q = b[:, 16:80].reshape(len(b), 2, 2, 16)
        d, dmin = _f16(b[:, 80:82]), _f16(b[:, 82:84])
        codes = (q[:, :, None, :, :] >> (2 * np.arange(4, dtype=np.uint8))[None, None, :, None, None]) & 3
        s = sc.reshape(len(b), 2, 4, 2)
        dl = d[:, None, None, None, None] * (s & 0xF)[..., None].astype(np.float32)
        ml = dmin[:, None, None, None, None] * (s >> 4)[..., None].astype(np.float32)
        return (dl * codes.astype(np.float32) - ml).reshape(len(b), 256)
    if kind == "Q3_K":
        hm = b[:, 0:32].reshape(len(b), 2, 16)
        q = b[:, 32:96].reshape(len(b), 2, 2, 16)
        s = b[:, 96:108].astype(np.int32)
        d = _f16(b[:, 108:110])
        k = np.arange(16)
        lo = np.where(k < 8, s[:, k % 8] & 0xF, s[:, k % 8] >> 4)
        sc = (lo | (((s[:, 8 + k % 4] >> (2 * (k // 4))) & 3) << 4)) - 32
        j = np.arange(4, dtype=np.uint8)[None, None, :, None, None]
        h = np.arange(2, dtype=np.uint8)[None, :, None, None, None]
        codes = ((q[:, :, None, :, :] >> (2 * j)) & 3).astype(np.int32)
        high = (hm[:, None, None, :, :] >> (4 * h + j)) & 1
        v = (codes - np.where(high != 0, 0, 4)).astype(np.float32)
        dl = d[:, None] * sc.astype(np.float32)
        return (dl.reshape(len(b), 2, 4, 2)[..., None] * v).reshape(len(b), 256)
    if kind == "IQ1_S":
        d = _f16(b[:, 0:2])
        qs = b[:, 2:34].reshape(len(b), 8, 4).astype(np.int32)
        qh = b[:, 34:50].copy().view("<u2").astype(np.int32)
        dl = d[:, None] * (2 * ((qh >> 12) & 7) + 1).astype(np.float32)
        delta = np.where(qh & 0x8000, -_IQ1S_DELTA, _IQ1S_DELTA)
        idx = qs | (((qh[:, :, None] >> (3 * np.arange(4))) & 7) << 8)
        return (dl[:, :, None, None] * (_IQ1S[idx] + delta[:, :, None, None])).reshape(len(b), 256)
    if kind == "IQ1_M":
        qs = b[:, 0:32].reshape(len(b), 8, 4).astype(np.int32)
        qh = b[:, 32:48].reshape(len(b), 8, 2).astype(np.int32)
        sc = b[:, 48:56].copy().view("<u2").astype(np.int32)
        packed = ((sc[:, 0] >> 12) | ((sc[:, 1] >> 8) & 0xF0) | ((sc[:, 2] >> 4) & 0xF00) | (sc[:, 3] & 0xF000))
        d = packed.astype(np.uint16).view(np.float16).astype(np.float32)
        ib = np.arange(8)
        s = sc[:, ib // 2] >> (6 * (ib % 2))
        dl = d[:, None, None] * np.stack((2 * (s & 7) + 1, 2 * ((s >> 3) & 7) + 1), axis=2).astype(np.float32)
        idx = np.stack((qs[:, :, 0] | ((qh[:, :, 0] << 8) & 0x700), qs[:, :, 1] | ((qh[:, :, 0] << 4) & 0x700),
                        qs[:, :, 2] | ((qh[:, :, 1] << 8) & 0x700), qs[:, :, 3] | ((qh[:, :, 1] << 4) & 0x700)), axis=2)
        bits = np.stack((qh[:, :, 0] & 0x08, qh[:, :, 0] & 0x80, qh[:, :, 1] & 0x08, qh[:, :, 1] & 0x80), axis=2)
        delta = np.where(bits != 0, -_IQ1S_DELTA, _IQ1S_DELTA)
        scale = np.repeat(dl, 2, axis=2)
        return (scale[..., None] * (_IQ1S[idx] + delta[..., None])).reshape(len(b), 256)
    if kind == "Q2_0":
        q = b[:, 2:]
        codes = (q[:, :, None] >> np.array([0, 2, 4, 6], np.uint8)) & 3
        return _f16(b[:, 0:2])[:, None] * (codes.reshape(len(b), 64).astype(np.float32) - 1)
    if kind == "IQ4_NL":
        q = b[:, 2:]
        return _f16(b[:, 0:2])[:, None] * _KVALUES[np.concatenate((q & 0xF, q >> 4), axis=1)]
    if kind == "MXFP4":
        q = b[:, 1:]
        d = np.ldexp(np.float32(1.0), b[:, 0].astype(np.int32) - 128).astype(np.float32)
        return d[:, None] * _MXFP4[np.concatenate((q & 0xF, q >> 4), axis=1)]
    if kind == "NVFP4":
        q = b[:, 4:].reshape(len(b), 4, 8)
        codes = np.concatenate((q & 0xF, q >> 4), axis=2)
        return (_UE4M3_HALF[b[:, :4]][:, :, None] * _MXFP4[codes]).reshape(len(b), 64)
    if kind == "IQ4_XS":
        d = _f16(b[:, 0:2])
        sh = b[:, 2:4].copy().view("<u2")[:, 0].astype(np.int32)
        sl = b[:, 4:8].astype(np.int32)
        ib = np.arange(8)
        ls = ((sl[:, ib // 2] >> (4 * (ib % 2))) & 0xF) | (((sh[:, None] >> (2 * ib)) & 3) << 4)
        q = b[:, 8:].reshape(len(b), 8, 16)
        v = _KVALUES[np.concatenate((q & 0xF, q >> 4), axis=2)]
        dl = d[:, None] * (ls - 32).astype(np.float32)
        return (dl[:, :, None] * v).reshape(len(b), 256)
    if kind == "Q4_K":
        d, dmin = _f16(b[:, 0:2]), _f16(b[:, 2:4])
        sc, mn = _scale_min_k4(b[:, 4:16])
        q = b[:, 16:].reshape(len(b), 4, 32)
        v = np.stack((q & 0xF, q >> 4), axis=2).reshape(len(b), 8, 32).astype(np.float32)
        return (d[:, None, None] * sc[:, :, None] * v - dmin[:, None, None] * mn[:, :, None]).reshape(len(b), 256)
    if kind == "Q5_K":
        d, dmin = _f16(b[:, 0:2]), _f16(b[:, 2:4])
        sc, mn = _scale_min_k4(b[:, 4:16])
        qh = b[:, 16:48]
        q = b[:, 48:].reshape(len(b), 4, 32)
        j = np.arange(4)[None, :, None]
        hi_lo = ((qh[:, None, :] >> (2 * j)) & 1) * 16
        hi_hi = ((qh[:, None, :] >> (2 * j + 1)) & 1) * 16
        v = np.stack(((q & 0xF) + hi_lo, (q >> 4) + hi_hi), axis=2).reshape(len(b), 8, 32).astype(np.float32)
        return (d[:, None, None] * sc[:, :, None] * v - dmin[:, None, None] * mn[:, :, None]).reshape(len(b), 256)
    if kind == "Q6_K":
        ql = b[:, 0:128].reshape(len(b), 2, 64)
        qh = b[:, 128:192].reshape(len(b), 2, 32)
        sc = b[:, 192:208].view(np.int8).astype(np.float32).reshape(len(b), 2, 8)
        d = _f16(b[:, 208:210])
        q1 = (ql[:, :, :32] & 0xF) | ((qh & 3) << 4)
        q2 = (ql[:, :, 32:] & 0xF) | (((qh >> 2) & 3) << 4)
        q3 = (ql[:, :, :32] >> 4) | (((qh >> 4) & 3) << 4)
        q4 = (ql[:, :, 32:] >> 4) | (((qh >> 6) & 3) << 4)
        v = np.stack((q1, q2, q3, q4), axis=2).astype(np.float32) - 32
        s = sc.reshape(len(b), 2, 4, 2)
        scale = np.repeat(s, 16, axis=3)
        return (d[:, None, None, None] * scale * v).reshape(len(b), 256)
    if kind == "IQ2_XXS":
        d = _f16(b[:, 0:2])
        w = _u32(b[:, 2:66]).reshape(len(b), 8, 2)
        idx = b[:, 2:66].reshape(len(b), 8, 8)[:, :, :4]
        db = d[:, None] * (0.5 + (w[:, :, 1] >> 28).astype(np.float32)) * 0.25
        sgn = _KSIGNS[(w[:, :, 1, None] >> (7 * np.arange(4, dtype=np.uint32))) & 127]
        v = _IQ2XXS[idx] * _signs(sgn)
        return (db[:, :, None, None] * v).reshape(len(b), 256)
    if kind == "IQ2_XS":
        d = _f16(b[:, 0:2])
        q = b[:, 2:66].copy().view("<u2").reshape(len(b), 8, 4).astype(np.int32)
        s = b[:, 66:74].astype(np.int32)
        db = d[:, None, None] * (_HALF + np.stack((s & 0xF, s >> 4), axis=2).astype(np.float32)) * _QUARTER
        v = _IQ2XS[q & 511] * _signs(_KSIGNS[q >> 9])
        return (np.repeat(db, 2, axis=2)[:, :, :, None] * v).reshape(len(b), 256)
    if kind == "IQ2_S":
        d = _f16(b[:, 0:2])
        qs = b[:, 2:34].reshape(len(b), 8, 4).astype(np.int32)
        sg = b[:, 34:66].reshape(len(b), 8, 4)
        qh = b[:, 66:74].astype(np.int32)
        s = b[:, 74:82].astype(np.int32)
        idx = qs | (((qh[:, :, None] >> (2 * np.arange(4))) & 3) << 8)
        db = d[:, None, None] * (_HALF + np.stack((s & 0xF, s >> 4), axis=2).astype(np.float32)) * _QUARTER
        v = _IQ2S[idx] * _signs(sg)
        return (np.repeat(db, 2, axis=2)[:, :, :, None] * v).reshape(len(b), 256)
    if kind == "IQ3_XXS":
        d = _f16(b[:, 0:2])
        idx = b[:, 2:66].reshape(len(b), 8, 8)
        w = _u32(b[:, 66:98]).reshape(len(b), 8)
        db = d[:, None] * (0.5 + (w >> 28).astype(np.float32)) * 0.5
        sgn = _signs(_KSIGNS[(w[:, :, None] >> (7 * np.arange(4, dtype=np.uint32))) & 127])
        v = _IQ3XXS[idx].reshape(len(b), 8, 4, 8) * sgn
        return (db[:, :, None, None] * v).reshape(len(b), 256)
    if kind == "IQ3_S":
        d = _f16(b[:, 0:2])
        qs = b[:, 2:66].reshape(len(b), 8, 8).astype(np.int32)
        qh = b[:, 66:74].astype(np.int32)
        sg = b[:, 74:106].reshape(len(b), 8, 4)
        s = b[:, 106:110].astype(np.int32)
        idx = qs | (((qh[:, :, None] >> np.arange(8)) & 1) << 8)
        sc = np.stack((s & 0xF, s >> 4), axis=2).reshape(len(b), 8)
        db = d[:, None] * (1 + 2 * sc).astype(np.float32)
        v = _IQ3S[idx].reshape(len(b), 8, 4, 8) * _signs(sg)
        return (db[:, :, None, None] * v).reshape(len(b), 256)
    raise ValueError(f"no dequantization for {kind}")


def dequantize(data: np.ndarray, kind: str) -> np.ndarray:
    """FP32 values [rows, row values] of raw tensor rows data [rows, row bytes] of type kind."""
    rows = data.shape[0]
    if kind == "F32":
        return data.view("<f4").astype(np.float32).reshape(rows, -1)
    if kind == "F16":
        return data.view("<f2").astype(np.float32).reshape(rows, -1)
    if kind == "BF16":
        u = data.view("<u2").astype(np.uint32) << 16
        return u.view(np.float32).reshape(rows, -1)
    if kind == "F8_E4M3":
        return _E4M3[data.view(np.uint8)].reshape(rows, -1)
    values, size = BLOCKS[kind]
    blocks = np.ascontiguousarray(data).reshape(-1, size)
    return _blocks(kind, blocks).reshape(rows, -1)


def float_values(data: np.ndarray, kind: str):
    """A copy of the values of raw rows data (uint8 [..., bytes per row]) of a float type (FLOAT_TYPES) as a torch
    tensor [..., values per row] of that type (FP32, FP16 or BF16)."""
    import torch

    dtype = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}[kind]
    return torch.from_numpy(np.array(data, dtype=np.uint8)).view(dtype)


def expert_values(t: Tensor, e0: int, e1: int):
    """Experts e0 .. e1 - 1 of a tensor of stacked routed experts t (dims: values per row k, rows n, experts) as a
    torch tensor [experts, n, k]: a float type in its own dtype (float_values), a block type dequantized to FP32."""
    import torch

    k, n = t.dims[0], t.dims[1]
    values, size = BLOCKS[t.type]
    rows = t.data.reshape(-1, n, k // values * size)[e0:e1]
    if t.type in FLOAT_TYPES:
        return float_values(rows, t.type)
    return torch.from_numpy(dequantize(rows.reshape((e1 - e0) * n, -1), t.type).reshape(e1 - e0, n, k))


def nvfp4_blocks_to_modelopt(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(packed uint8 [rows, k / 2], scales uint8 [rows, k / 16]) of NVFP4 rows data [rows, k / 64 * 36]: the layout of
    seventy.nvfp4.Nvfp4Weight and of the ModelOpt checkpoints (values 2i and 2i + 1 in the low and high halves of a
    byte; one E4M3 scale byte per 16 values). A GGUF block holds 4 scale bytes, then 32 bytes where byte 8s + j has
    value j of sub-block s in its low half and value j + 8 in its high half. Only bits move: e2m1(code) * e4m3(scale)
    equals ggml's kvalues_mxfp4[code] * ue4m3(scale) / 2 for the scale bytes 0 to 0x7E that llama.cpp writes; other
    bytes become the E4M3 byte of ggml's value as in nvfp4.from_gguf_blocks (0x7F gives 0, the sign bit is ignored,
    0xFF raises ValueError)."""
    rows = data.shape[0]
    b = np.ascontiguousarray(data).reshape(rows, -1, 36)
    scales = b[:, :, :4].reshape(rows, -1)
    if scales.size and int(scales.max()) >= 0x7F:
        if bool((scales == 0xFF).any()):
            raise ValueError("a GGUF NVFP4 scale byte is 0xFF: ggml reads it as 480, which E4M3 does not hold")
        scales = np.where(scales == 0x7F, 0, scales & 0x7F).astype(np.uint8)
    q = b[:, :, 4:].reshape(rows, -1, 8)
    codes = np.concatenate((q & 0xF, q >> 4), axis=2).reshape(rows, -1)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
    return packed, np.ascontiguousarray(scales)


_HC = {"norm": "hc_norm", "down": "input_mix_weight_down", "up": "input_mix_weight_up", "inject": "block_inject_weight"}
_LAYER = {
    "attn_qkv.weight": "linear_attn.in_proj_qkv.weight",
    "attn_gate.weight": "linear_attn.in_proj_z.weight",
    "ssm_alpha.weight": "linear_attn.in_proj_a.weight",
    "ssm_beta.weight": "linear_attn.in_proj_b.weight",
    "ssm_conv1d.weight": "linear_attn.conv1d.weight",
    "ssm_norm.weight": "linear_attn.norm.weight",
    "ssm_out.weight": "linear_attn.out_proj.weight",
    "ssm_dt.bias": "linear_attn.dt_bias",
    "ssm_a": "linear_attn.A_log",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "indexer.q_norm.weight": "self_attn.indexer.q_layernorm.weight",
    "indexer.k_norm.weight": "self_attn.indexer.k_layernorm.weight",
    "ffn_gate_inp.weight": "mlp.gate.weight",
    "ffn_gate_inp_shexp.weight": "mlp.shared_expert_gate.weight",
    "ffn_gate_shexp.weight": "mlp.shared_expert.gate_proj.weight",
    "ffn_up_shexp.weight": "mlp.shared_expert.up_proj.weight",
    "ffn_down_shexp.weight": "mlp.shared_expert.down_proj.weight",
    "ple_key.weight": "ple.key_proj.weight",
    "ple_value.weight": "ple.value_proj.weight",
    "ple_norm_key.weight": "ple.norm_key.weight",
    "ple_norm_query.weight": "ple.norm_query.weight",
    "ple_norm_conv.weight": "ple.norm_conv.weight",
    "ple_conv1d.weight": "ple.conv1d.weight",
    **{f"hc_attn_{k}.weight": f"attn_hyper_connection.{v}.weight" for k, v in _HC.items()},
    **{f"hc_ffn_{k}.weight": f"mlp_hyper_connection.{v}.weight" for k, v in _HC.items()},
}
_LAYER.update({
    "attn_norm.weight": "input_layernorm.weight",
    "post_attention_norm.weight": "post_attention_layernorm.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
})
_EXPERTS = {"ffn_gate_exps.weight": "gate", "ffn_up_exps.weight": "up", "ffn_down_exps.weight": "down"}
_EXPERT_SCALES = {"ffn_gate_exps.scale": "gate", "ffn_up_exps.scale": "up", "ffn_down_exps.scale": "down"}
"""The F32 factor of each routed expert of a projection (one value per expert): llama.cpp's converter writes the
ModelOpt weight_scale_2 of NVFP4 experts there, and llama.cpp multiplies the expert's product by it."""
_INPUT_SCALES = ("ffn_gate_exps.input_scale", "ffn_up_exps.input_scale", "ffn_down_exps.input_scale")
"""The ModelOpt input scales of NVFP4 experts (one value per expert). ggml defines the input scale of a product
(ggml_mul_mat_id_ext) as a divisor of the input before the input is quantized and a factor of the product after it: the
two cancel for the FP16 input of seventy's weight-only products. ggml's CPU and CUDA products do not read it. The loader
does not read it either."""
_VISION_BLOCK = {"ln1": "norm1", "ln2": "norm2", "attn_qkv": "attn.qkv", "attn_out": "attn.proj",
                 "ffn_up": "mlp.linear_fc1", "ffn_down": "mlp.linear_fc2"}
"""A vision projector block's tensors (v.blk.N.<key>) by their checkpoint names (model.visual.blocks.N.<value>)."""
_VISION_TOP = {"v.post_ln": "merger.norm", "mm.0": "merger.linear_fc1", "mm.2": "merger.linear_fc2",
               "v.position_embd": "pos_embed", "v.patch_embd": "patch_embed.proj"}
"""The vision projector's other tensors by their checkpoint names under model.visual."""
ARCHITECTURES = families.gguf_architectures()
"""The GGUF architecture names that seventy reads, with the Hugging Face architecture of each (from the model
families: families.Family.gguf_architectures)."""


def open_checkpoint(path: str | Path):
    """The reader of a GGUF folder: the one of the family of its GGUF architecture (families.Family.gguf_checkpoint),
    else GGUFCheckpoint (which names the architectures it reads when it cannot read the file)."""
    main, _ = model_files(path)
    arch = header(main[0]).metadata.get("general.architecture") if main else None
    if not main and Path(path).is_dir():
        from .gguf_drafter import DrafterGGUF, drafter_file

        if drafter_file(path) is not None:
            return DrafterGGUF(path)
    for family in families.families():
        if arch in family.gguf_architectures:
            return family.gguf_checkpoint(path)
    return GGUFCheckpoint(path)


class GGUFCheckpoint:
    """A llama.cpp GGUF model of the Qwen architectures of ARCHITECTURES (qwen35 for the dense models such as
    Qwen3.8-27B, qwen35moe for the mixture-of-experts models such as Qwen3.6-35B-A3B, qwen4exp for Qwen3.8
    Flash-Next) read like a Hugging Face checkpoint (Checkpoint): its tensors under the checkpoint's names,
    dequantized to FP32 and back in the checkpoint's layout. The MTP layer is llama.cpp's nextn block: the last block of
    the model file (nextn_predict_layers), or a separate MTP file. The converter's changes that this undoes (as
    1Cat-vLLM's GGUF adapter for the format does): norm weights stored as 1 + w (all RMS norms but the Gated DeltaNet
    output norm, the PLE norms included), A_log stored as -exp(A_log), the Gated DeltaNet value heads stored tile-major
    (value head r of key head g at r * key_heads + g instead of g * per_key + r: in_proj_qkv's value rows, in_proj_z,
    in_proj_a, in_proj_b, dt_bias, A_log, the conv1d's value channels, out_proj's input columns), the indexer projection
    split into q_proj and k_proj, the shared expert gate as a vector and the PLE convolution without its middle
    dimension. The routed experts stay in their GGUF blocks (experts()); the PLE n-gram table too (ple_table()).
    Newer converters write projections that read the same input as one tensor of their rows one after the other
    (attn_qkv_gate: in_proj_qkv, then in_proj_z; ssm_beta_alpha: in_proj_b, then in_proj_a; hc_*_down_inject: the
    hyper-connection's mix rows, then its injection rows): each part is a row view of that tensor (row_views), read
    like a tensor of its own. A file with a Hadamard rotation (prism.hadamard, hadamard_problem) gives its rotated
    weights and its latent token table unfolded (unfold_rows) as checkpoint tensors; in their GGUF blocks (gguf_part)
    they stay as stored, and rotation and embedding_rotation give the rotation of their input."""

    pack_dense = True
    rotations: dict = {}
    """{GGUF tensor name: Rotation} of the rotated weights (hadamard_rotations; empty for readers of other formats)."""
    inverses: dict = {}
    """{GGUF tensor name: Rotation} of the latent tables (token_embd.weight)."""

    def __init__(self, path: str | Path, text_prefix: str = "model.language_model."):
        if not (sorted(Path(path).glob("*.gguf")) if Path(path).is_dir() else [Path(path)]):
            raise ValueError(f"no GGUF file in {path}")
        main, mtp = model_files(path)
        if not main:
            raise ValueError(f"no GGUF model file in {path} (only MTP layers)")
        heads = {f: GGUFFile(f) for f in mtp}
        self.metadata, self.raw = open_model(main[0])
        arch = self.metadata.get("general.architecture")
        if arch not in ARCHITECTURES:
            raise ValueError(f"{main[0]}: GGUF architecture {arch!r} is not supported "
                             f"({', '.join(ARCHITECTURES)} are)")
        problems = tensor_problems([(n, t.dims, t.type) for n, t in self.raw.items()])
        if problems:
            raise ValueError(f"{main[0]}: {problems[0]}")
        m = self.metadata
        self.arch = arch
        a = arch + "."
        self.prefix = text_prefix
        self.key_heads = int(m[a + "ssm.group_count"])
        self.value_heads = int(m[a + "ssm.time_step_rank"])
        self.key_dim = int(m[a + "ssm.state_size"])
        self.value_dim = int(m[a + "ssm.inner_size"]) // self.value_heads
        nextn = int(m.get(a + "nextn_predict_layers", 0) or 0)
        self.layers = int(m[a + "block_count"]) - nextn
        self._start_maps()
        unread: set[str] = set()
        rank = int(m.get(a + "hyper_connection.low_rank", 0) or 0)
        p = text_prefix
        inside = f"blk.{self.layers}."
        if nextn and any(r.startswith(inside) for r in self.raw):
            self._add_mtp({r: t for r, t in self.raw.items() if r.startswith(inside)}, m, "")
        else:
            for f in mtp[:1]:
                self._add_mtp(heads[f].tensors, heads[f].metadata, "mtp:")
        self.names_map[f"{p}embed_tokens.weight"] = ("token_embd.weight",)
        if "output.weight" in self.raw:
            self.names_map["lm_head.weight"] = ("output.weight",)
        if "output_norm.weight" in self.raw:
            self.names_map[f"{p}norm.weight"] = ("output_norm.weight",)
        for k in ("norm", "down", "up"):
            if f"output_hc_{k}.weight" in self.raw:
                self.names_map[f"{p}hyper_connection_mixer.{_HC[k]}.weight"] = (f"output_hc_{k}.weight",)
        for raw in self.raw:
            if not raw.startswith("blk.") or raw.startswith(inside) and nextn:
                continue
            _, block, suffix = raw.split(".", 2)
            base = f"{p}layers.{block}."
            if suffix in _LAYER:
                self.names_map[base + _LAYER[suffix]] = (raw,)
            elif suffix in _EXPERTS:
                self.expert_map.setdefault(base + "mlp.experts", {})[_EXPERTS[suffix]] = self.raw[raw]
            elif suffix in _EXPERT_SCALES:
                self.expert_scale_map.setdefault(base + "mlp.experts", {})[_EXPERT_SCALES[suffix]] = self.raw[raw]
            elif suffix in _INPUT_SCALES:
                unread.add(raw)
            elif suffix in ("indexer.q_proj.weight", "indexer.k_proj.weight"):
                q, k = f"blk.{block}.indexer.q_proj.weight", f"blk.{block}.indexer.k_proj.weight"
                self.names_map[base + "self_attn.indexer.index_qk_proj.weight"] = (q, k)
            elif suffix == "attn_qkv_gate.weight":
                qkv = 2 * self.key_heads * self.key_dim + self.value_heads * self.value_dim
                self.row_views[base + "linear_attn.in_proj_qkv.weight"] = (raw, 0, qkv)
                self.row_views[base + "linear_attn.in_proj_z.weight"] = (raw, qkv, self.raw[raw].shape[0])
            elif suffix == "ssm_beta_alpha.weight":
                v = self.value_heads
                self.row_views[base + "linear_attn.in_proj_b.weight"] = (raw, 0, v)
                self.row_views[base + "linear_attn.in_proj_a.weight"] = (raw, v, 2 * v)
            elif suffix in ("hc_attn_down_inject.weight", "hc_ffn_down_inject.weight") and rank:
                branch = "attn_hyper_connection" if suffix.startswith("hc_attn") else "mlp_hyper_connection"
                self.row_views[f"{base}{branch}.input_mix_weight_down.weight"] = (raw, 0, rank)
                self.row_views[f"{base}{branch}.block_inject_weight.weight"] = (raw, rank, self.raw[raw].shape[0])
        problem = hadamard_problem(m)
        if problem is not None:
            raise ValueError(f"{main[0]}: {problem}")
        self.rotations, self.inverses = hadamard_rotations(m, {r: t.dims for r, t in self.raw.items()})
        vision = vision_file(path)
        if vision is not None:
            self._add_vision(GGUFFile(vision))
        for layer in np.asarray(m.get(a + "ple.layers", []), dtype=np.int64).tolist():
            pe = f"{p}layers.{layer}.ple.ple_embedding."
            for name, key in (("layer_multipliers", "multipliers"), ("ngram_heads_vocab_sizes", "head_vocab_sizes"),
                              ("ngram_heads_offsets", "head_offsets")):
                values = m.get(f"{a}ple.{key}" if key != "multipliers" else f"{a}ple.layer_multipliers")
                self.meta_tensors[pe + name] = np.asarray(values, dtype=np.int64)
        known = {r for v in self.names_map.values() for r in v} | {r for r, *_ in self.slices.values()} | {
            r for r, *_ in self.row_views.values()} | {
            r for v in self.stacks.values() for r in v} | {"per_layer_token_embd.weight"} | {
            "per_layer_token_embd.scale"} | self._skipped | unread
        experts = {id(t) for m in (self.expert_map, self.expert_scale_map) for e in m.values() for t in e.values()}
        unknown = sorted(r for r, t in self.raw.items() if r not in known and id(t) not in experts)
        if unknown:
            raise ValueError(f"GGUF tensors that seventy does not map: {unknown[:8]}")

    _skipped: set = set()

    def _start_maps(self) -> None:
        """Make the empty maps from the checkpoint's names to the GGUF tensors that the reading methods of this class
        use. The __init__ of this class and of each subclass (the readers of other GGUF architectures) calls it before
        it fills the maps, so that each reading method finds every map, also one that the architecture does not
        fill."""
        self._cache: dict[str, np.ndarray] = {}
        self.names_map: dict[str, tuple] = {}
        self.expert_map: dict[str, dict[str, Tensor]] = {}
        self.expert_scale_map: dict[str, dict[str, Tensor]] = {}
        self.slices: dict[str, tuple[str, int, int, int]] = {}
        self.row_views: dict[str, tuple[str, int, int]] = {}
        self.stacks: dict[str, tuple[str, str]] = {}
        self.meta_tensors: dict[str, np.ndarray] = {}

    def _add_vision(self, g: "GGUFFile") -> None:
        """The vision tower and merger of a vision projector file (llama.cpp's qwen3vl_merger, from the Qwen3.5 vision
        tower) under the checkpoint's model.visual.* names. The converter splits the patch embedding's 3D convolution
        into its two frames (v.patch_embd.weight and .weight.1); they are stacked again on the time axis."""
        kind = g.metadata.get("clip.projector_type")
        if kind != "qwen3vl_merger":
            raise ValueError(f"{g.path}: vision projector type {kind!r} is not supported (qwen3vl_merger is)")
        p = "model.visual."
        for name, t in g.tensors.items():
            raw = "vision:" + name
            self.raw[raw] = t
            parts = name.split(".")
            if name == "v.patch_embd.weight":
                self.stacks[p + "patch_embed.proj.weight"] = (raw, "vision:v.patch_embd.weight.1")
            elif name == "v.patch_embd.weight.1":
                continue
            elif parts[:2] == ["v", "blk"] and parts[3] in _VISION_BLOCK:
                self.names_map[f"{p}blocks.{parts[2]}.{_VISION_BLOCK[parts[3]]}.{parts[4]}"] = (raw,)
            elif name.rsplit(".", 1)[0] in _VISION_TOP:
                stem, end = name.rsplit(".", 1)
                self.names_map[f"{p}{_VISION_TOP[stem]}.{end}"] = (raw,)
            else:
                raise ValueError(f"{g.path}: vision tensor that seventy does not map: {name}")

    def _add_mtp(self, tensors: dict, metadata: dict, mark: str) -> None:
        """The MTP layer (llama.cpp's nextn layer, the last block of tensors: a separate GGUF file with mark "mtp:",
        or the model file's own with mark "") under the checkpoint's mtp.* names. Its own embedding and output head
        are not used (the drafter uses the model's). eh_proj is the MTP layer's fc (Qwen4-Exp: fc_embedding and
        fc_hidden side by side, input columns [embedding | hidden]), hc_*_down_inject the mix rows and the
        injection rows of a hyper-connection's first product."""
        a = metadata["general.architecture"] + "."
        block = int(metadata[a + "block_count"]) - 1
        b = f"blk.{block}."
        hidden = int(metadata[a + "embedding_length"])
        rank = int(metadata.get(a + "hyper_connection.low_rank", 0))
        self._skipped = set()
        for name, t in tensors.items():
            if not name.startswith(b):
                continue
            raw = mark + name
            self.raw[raw] = t
            suffix = name[len(b):]
            if suffix in ("nextn.embed_tokens.weight", "nextn.shared_head_head.weight"):
                self._skipped.add(raw)
            elif suffix == "nextn.shared_head_norm.weight":
                self.names_map["mtp.norm.weight"] = (raw,)
            elif suffix == "nextn.eh_proj.weight" and a != "qwen4exp.":
                self.names_map["mtp.fc.weight"] = (raw,)
            elif suffix == "nextn.eh_proj.weight":
                self.slices["mtp.fc_embedding.weight"] = (raw, 1, 0, hidden)
                self.slices["mtp.fc_hidden.weight"] = (raw, 1, hidden, 2 * hidden)
            elif suffix == "nextn.enorm.weight":
                self.names_map["mtp.pre_fc_norm_embedding.weight"] = (raw,)
            elif suffix == "nextn.hnorm.weight":
                self.names_map["mtp.pre_fc_norm_hidden.weight"] = (raw,)
            elif suffix.startswith("nextn.hc_head_"):
                part = suffix[len("nextn.hc_head_") : -len(".weight")]
                self.names_map[f"mtp.hyper_connection_mixer.{_HC[part]}.weight"] = (raw,)
            elif suffix.endswith("_down_inject.weight"):
                branch = "attn_hyper_connection" if suffix.startswith("hc_attn") else "mlp_hyper_connection"
                rows = t.dims[1]
                self.slices[f"mtp.layers.0.{branch}.input_mix_weight_down.weight"] = (raw, 0, 0, rank)
                self.slices[f"mtp.layers.0.{branch}.block_inject_weight.weight"] = (raw, 0, rank, rows)
            elif suffix in _LAYER:
                self.names_map["mtp.layers.0." + _LAYER[suffix]] = (raw,)
            elif suffix in _EXPERTS:
                self.expert_map.setdefault("mtp.layers.0.mlp.experts", {})[_EXPERTS[suffix]] = t
            elif suffix in ("indexer.q_proj.weight", "indexer.k_proj.weight"):
                self.names_map["mtp.layers.0.self_attn.indexer.index_qk_proj.weight"] = (
                    mark + b + "indexer.q_proj.weight", mark + b + "indexer.k_proj.weight")
            else:
                raise ValueError(f"GGUF MTP tensor that seventy does not map: {name}")

    def __contains__(self, name: str) -> bool:
        return (name in self.names_map or name in self.meta_tensors or name in self.slices or name in self.stacks
                or name in self.row_views)

    def names(self, prefix: str = "") -> list[str]:
        return sorted(n for n in (*self.names_map, *self.meta_tensors, *self.slices, *self.stacks, *self.row_views)
                      if n.startswith(prefix))

    @property
    def text_prefix(self) -> str:
        return self.prefix

    def rotation(self, module: str) -> Rotation | None:
        """The Hadamard rotation of the input of a linear module's weight in its GGUF blocks (gguf_part), or None.
        Raises ValueError for a module of rotated and other GGUF tensors."""
        name = f"{module}.weight"
        raws = (self.row_views[name][0],) if name in self.row_views else self.names_map.get(name, ())
        rots = [self.rotations.get(r) for r in raws]
        if all(r is None for r in rots):
            return None
        if any(r is None or not r.same(rots[0]) for r in rots):
            raise ValueError(f"{name}: its GGUF tensors mix rotated and other inputs (prism.hadamard)")
        return rots[0]

    def embedding_rotation(self) -> Rotation | None:
        """The rotation of the latent rows of the token embedding table in its GGUF blocks (load_embedding), or
        None: an embedding row is D (H z) of the table row z (unfold_rows)."""
        return self.inverses.get("token_embd.weight")

    def _primal(self, raw: str, x: np.ndarray) -> np.ndarray:
        """Rows x of the GGUF tensor raw as the rows of the checkpoint's weight: a rotated weight or latent table
        unfolded (unfold_rows), other tensors as they are."""
        rot = self.rotations.get(raw) or self.inverses.get(raw)
        return x if rot is None else unfold_rows(x, rot)

    def _grouped(self, name: str) -> bool:
        """Whether the weight of name is rotated in the grouped order of the Gated DeltaNet value heads (its
        unfolded input columns are in the checkpoint's order already)."""
        return any(getattr(self.rotations.get(r), "grouped", False) for r in self.names_map.get(name, ()))

    def _untile(self, x: np.ndarray, axis: int, head: int) -> np.ndarray:
        """Undo the tile-major order of the value heads along axis (head values per head)."""
        g, r = self.key_heads, self.value_heads // self.key_heads
        shape = list(x.shape)
        tiled = shape[:axis] + [r, g, head] + shape[axis + 1 :]
        return np.ascontiguousarray(np.swapaxes(x.reshape(tiled), axis, axis + 1)).reshape(shape)

    def _value(self, name: str) -> np.ndarray:
        """The tensor of name in the checkpoint's layout, FP32. The last few stay cached: the loaders read one
        tensor in several row ranges (the tensor-parallel parts of fused projections)."""
        hit = self._cache.get(name)
        if hit is not None:
            return hit
        x = self._restore(name)
        self._cache[name] = x
        while len(self._cache) > 3:
            self._cache.pop(next(iter(self._cache)))
        return x

    @staticmethod
    def _dequantize(t: Tensor) -> np.ndarray:
        """t's values in the PyTorch shape: on the current GPU for large block-quantized tensors when the kernel
        library is there (FP16, then FP32: the loaders keep FP16 weights), else on the CPU."""
        if t.type not in ("F32", "F16", "BF16") and t.data.size > (1 << 20):
            import torch

            from .ops import kernels, kernels_available

            if torch.cuda.is_available() and kernels_available():
                from .upload import to_device

                raw = to_device(torch.from_numpy(np.ascontiguousarray(t.data)), "cuda")
                return kernels.gguf_dequant(raw, t.type, t.dims[0]).float().cpu().numpy().reshape(t.shape)
        mapped.prefetch(t.data)
        return t.dequantize()

    def _restore(self, name: str) -> np.ndarray:
        if name in self.stacks:
            a, b = self.stacks[name]
            frames = (self._dequantize(self.raw[a]), self._dequantize(self.raw[b]))
            return np.ascontiguousarray(np.stack(frames, axis=2))
        if name in self.slices:
            raw, axis, a, b = self.slices[name]
            x = self._dequantize(self.raw[raw])
            return np.ascontiguousarray(x[:, a:b] if axis == 1 else x[a:b])
        if name in self.row_views:
            raw, a, b = self.row_views[name]
            x = self._primal(raw, self._dequantize(self.raw[raw])[a:b])
        else:
            x = np.concatenate([self._primal(r, self._dequantize(self.raw[r])) for r in self.names_map[name]], axis=0)
        if name.endswith("A_log"):
            x = np.log(-x.astype(np.float64)).astype(np.float32)
        qk = 2 * self.key_heads * self.key_dim
        if name.endswith(("in_proj_z.weight",)):
            x = self._untile(x, 0, self.value_dim)
        elif name.endswith(("in_proj_a.weight", "in_proj_b.weight", "dt_bias", "A_log")):
            x = self._untile(x, 0, 1)
        elif name.endswith(("in_proj_qkv.weight", "linear_attn.conv1d.weight")):
            x = np.concatenate((x[:qk], self._untile(x[qk:], 0, self.value_dim)))
        elif name.endswith("out_proj.weight") and ".linear_attn." in name and not self._grouped(name):
            x = self._untile(x, 1, self.value_dim)
        if (name.endswith(("norm.weight", "ple.norm_key.weight", "ple.norm_query.weight", "ple.norm_conv.weight",
                           "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight"))
                and not name.endswith("linear_attn.norm.weight") and not name.startswith("model.visual.")):
            x = x - 1.0
        if name.endswith("shared_expert_gate.weight") and x.ndim == 1:
            x = x[None]
        if name.endswith("conv1d.weight") and x.ndim == 2:
            x = x[:, None, :]
        return x

    def tensor(self, name: str):
        import torch

        if name in self.meta_tensors:
            return torch.from_numpy(self.meta_tensors[name].copy())
        return torch.from_numpy(np.array(self._value(name)))

    def shape(self, name: str) -> tuple[int, ...]:
        if name in self.stacks:
            first = self.raw[self.stacks[name][0]].shape
            return (first[0], first[1], 2, *first[2:])
        if name in self.slices:
            raw, axis, a, b = self.slices[name]
            full = list(self.raw[raw].shape)
            full[axis] = b - a
            return tuple(full)
        if name in self.row_views:
            raw, a, b = self.row_views[name]
            return (b - a, *self.raw[raw].shape[1:])
        raws = self.names_map[name]
        shapes = [self.raw[r].shape for r in raws]
        return (sum(s[0] for s in shapes), *shapes[0][1:])

    def rows(self, name: str, start: int, stop: int):
        """Rows [start, stop) of a tensor. The embedding and output head rows (a vocabulary shard) are dequantized on
        the current GPU when the kernel library is there (FP16), else on the CPU."""
        import torch

        if name.endswith(("embed_tokens.weight", "lm_head.weight")) and name in self.names_map:
            raws = self.names_map[name]
            t = self.raw[raws[0]]
            if t.type not in ("F32", "F16", "BF16") and torch.cuda.is_available():
                from .ops import kernels, kernels_available

                if kernels_available():
                    from .upload import to_device

                    raw = to_device(torch.from_numpy(np.ascontiguousarray(t.data[start:stop])), "cuda")
                    x = kernels.gguf_dequant(raw, t.type, t.dims[0])
                    rot = self.rotations.get(raws[0]) or self.inverses.get(raws[0])
                    if rot is not None:
                        signs = None if rot.signs is None else torch.from_numpy(rot.signs.astype(np.float16)).cuda()
                        x = kernels.hadamard_rows(x, rot.block, signs, after=True)
                    return x.reshape(stop - start, *t.shape[1:])
            mapped.prefetch(t.data[start:stop])
            x = self._primal(raws[0], dequantize(t.data[start:stop], t.type))
            return torch.from_numpy(x.reshape(stop - start, *t.shape[1:]))
        return torch.from_numpy(np.array(self._value(name)[start:stop]))

    def _row_order(self, name: str, rows: int) -> np.ndarray | None:
        """The checkpoint's row order of a linear weight as rows of the GGUF tensor (the value heads of the Gated
        DeltaNet input projections are stored tile-major), None when the order is the same."""
        idx = np.arange(rows)
        if name.endswith("in_proj_z.weight"):
            return self._untile(idx, 0, self.value_dim)
        if name.endswith(("in_proj_a.weight", "in_proj_b.weight")):
            return self._untile(idx, 0, 1)
        if name.endswith("in_proj_qkv.weight"):
            qk = 2 * self.key_heads * self.key_dim
            return np.concatenate((idx[:qk], self._untile(idx[qk:], 0, self.value_dim)))
        return None

    def gguf_type(self, module: str) -> str | None:
        """The GGUF type of a linear module's weight when it is one block-quantized GGUF tensor, else None."""
        name = f"{module}.weight"
        raws = (self.row_views[name][0],) if name in self.row_views else self.names_map.get(name)
        if raws is None or len(raws) != 1:
            return None
        t = self.raw[raws[0]]
        return None if t.type in ("F32", "F16", "BF16") or len(t.dims) != 2 else t.type

    def gguf_part(self, module: str, rows: tuple[int, int] | None = None, cols: tuple[int, int] | None = None):
        """Rows and columns [start, stop) of a linear module's weight in its GGUF blocks: (uint8 [rows, bytes per
        row], type, columns), or None when the weight is not block-quantized, is several GGUF tensors or the columns
        do not start and end on blocks. The Gated DeltaNet output projection keeps the GGUF's order of its input
        columns (value head r of key group g at r * groups + g): its columns must be whole key groups g0 .. g1, and the
        part holds, for each r, the columns of groups g0 .. g1 (the caller orders the projection's input so). A weight
        with a Hadamard rotation (rotation) keeps its blocks and columns as stored (the caller rotates the input) and
        takes its whole input (ValueError for other columns)."""
        name = f"{module}.weight"
        view = self.row_views.get(name)
        raws = (view[0],) if view is not None else self.names_map.get(name)
        if raws is None or len(raws) != 1:
            return None
        t = self.raw[raws[0]]
        if t.type in ("F32", "F16", "BF16") or len(t.dims) != 2:
            return None
        values, size = BLOCKS[t.type]
        k, n = t.dims
        base = 0
        if view is not None:
            base, n = view[1], view[2] - view[1]
        c0, c1 = cols or (0, k)
        r0, r1 = rows or (0, n)
        if raws[0] in self.rotations and (c0, c1) != (0, k):
            raise ValueError(f"{name}: a weight with a Hadamard rotation (prism.hadamard) takes its whole input on one "
                             f"GPU, not the columns {c0}..{c1} of {k}")
        if name.endswith("out_proj.weight") and ".linear_attn." in name and raws[0] not in self.rotations:
            groups, per, dv = self.key_heads, self.value_heads // self.key_heads, self.value_dim
            if c0 % (per * dv) or c1 % (per * dv):
                return None
            g0, g1 = c0 // (per * dv), c1 // (per * dv)
            spans = [((r * groups + g0) * dv, (r * groups + g1) * dv) for r in range(per)]
            if any(a % values or b % values for a, b in spans):
                return None
            data = t.data[base + r0 : base + r1]
            mapped.prefetch(data)
            return (np.ascontiguousarray(np.concatenate([data[:, a // values * size : b // values * size]
                                                         for a, b in spans], axis=1)), t.type, c1 - c0)
        if c0 % values or c1 % values:
            return None
        order = self._row_order(name, n)
        mapped.prefetch(t.data[base + int(order[r0:r1].min()) : base + int(order[r0:r1].max()) + 1]
                        if order is not None and r1 > r0 else t.data[base + r0 : base + r1])
        data = t.data[base + order[r0:r1]] if order is not None else t.data[base + r0 : base + r1]
        return np.ascontiguousarray(data[:, c0 // values * size : c1 // values * size]), t.type, c1 - c0

    def kind(self, module: str) -> str:
        return "dense"

    def is_nvfp4(self, module: str) -> bool:
        return False

    def out_rows(self, module: str) -> int:
        return self.shape(f"{module}.weight")[0]

    def linear_part(self, module: str, rows: tuple[int, int] | None = None, cols: tuple[int, int] | None = None):
        """Rows and columns [start, stop) of a linear module's weight, FP32."""
        w = self.tensor(f"{module}.weight") if rows is None else self.rows(f"{module}.weight", *rows)
        if cols is not None:
            w = w[:, cols[0] : cols[1]]
        return w.contiguous()

    def dense_part(self, name: str, rows: tuple[int, int] | None = None, cols: tuple[int, int] | None = None):
        return self.linear_part(name.removesuffix(".weight"), rows, cols)

    def experts(self, module: str) -> dict[str, Tensor]:
        """The routed experts of a MoE module ("...layers.N.mlp.experts"): {"gate", "up", "down": Tensor} with dims
        [k, n, experts] (ggml order), each expert's rows in their GGUF blocks."""
        return self.expert_map[module]

    def expert_scales(self, module: str) -> dict[str, np.ndarray]:
        """The factor of each routed expert of a MoE module's projections ({"gate", "up", "down": FP32 [experts]},
        _EXPERT_SCALES), for the projections that have one."""
        return {w: dequantize(t.data, t.type).reshape(-1) for w, t in self.expert_scale_map.get(module, {}).items()}

    def ple_table(self) -> Tensor:
        """The PLE n-gram table [rows, dim] in its GGUF blocks."""
        return self.raw["per_layer_token_embd.weight"]

    def ple_scale(self) -> float:
        """The scale that multiplies the gathered rows of the PLE n-gram table: per_layer_token_embd.scale (one F32
        value; llama.cpp's converter writes the FP8 checkpoint's scale beside an F8_E4M3 table), 1.0 without one."""
        t = self.raw.get("per_layer_token_embd.scale")
        return 1.0 if t is None else float(dequantize(t.data, t.type).reshape(-1)[0])

    def close(self) -> None:
        pass

    def __enter__(self) -> "GGUFCheckpoint":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
