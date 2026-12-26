"""The GGUF readers that take the reading methods of gguf.GGUFCheckpoint (the class itself and each subclass: the
readers of the minicpm5_moe, llama, inkling2_loop and inkling2 architectures) on tiny written files (CPU). Each reader
has every attribute that GGUFCheckpoint.__init__ gives, and each reading method works on it: a reader without a map
that a method reads stops the engine at load (each MoE layer reads expert_scales of its experts). Every subclass of
GGUFCheckpoint in the package has a file here, so that a new reader cannot skip these checks."""

import importlib
import pkgutil

import numpy as np
import pytest

import seventy
from seventy import gguf
from test_gguf import random_blocks, write_gguf
from test_inkling2_early_gguf import _weights, write_early

H, E, V, HD = 32, 4, 8, 16
"""Hidden size (one Q8_0 block per row), routed experts, vocabulary rows, head size of the attention models."""


def _f32(name: str, dims: tuple[int, ...], seed: int) -> tuple:
    """An F32 tensor of small random values (dims fastest first)."""
    count = int(np.prod(dims))
    return name, dims, "F32", (np.random.default_rng(seed).standard_normal(count) * 0.1).astype(np.float32).tobytes()


def _q8(name: str, dims: tuple[int, ...], seed: int) -> tuple:
    """A Q8_0 tensor of random blocks (dims fastest first, the first one a multiple of 32)."""
    return name, dims, "Q8_0", random_blocks("Q8_0", int(np.prod(dims)) // 32, seed).tobytes()


def _common(experts: dict[str, tuple[int, ...]]) -> list:
    """The embedding, the final norm, layer 0's input norm and router and its routed experts (Q8_0)."""
    tensors = [_f32("token_embd.weight", (H, V), 1), _f32("output_norm.weight", (H,), 2),
               _f32("blk.0.attn_norm.weight", (H,), 3), _f32("blk.0.ffn_gate_inp.weight", (H, E), 4)]
    return tensors + [_q8(f"blk.0.{name}", dims, 10 + i) for i, (name, dims) in enumerate(experts.items())]


def _qwen(folder) -> None:
    """A qwen35moe file (GGUFCheckpoint): the common tensors and two Q8_0 projections."""
    a = "qwen35moe."
    meta = {"general.architecture": "qwen35moe", a + "ssm.group_count": 2, a + "ssm.time_step_rank": 2,
            a + "ssm.state_size": 4, a + "ssm.inner_size": 8, a + "block_count": 1}
    tensors = _common({"ffn_gate_exps.weight": (H, H, E), "ffn_up_exps.weight": (H, H, E),
                       "ffn_down_exps.weight": (H, H, E)})
    write_gguf(folder / "Model-Q8_0.gguf", meta, tensors + [_q8("blk.0.attn_output.weight", (H, H), 20),
                                                            _q8("blk.0.ffn_gate_shexp.weight", (H, H), 21)])


def _minicpm5(folder) -> None:
    """A minicpm5_moe file (MiniCPM5GGUF): the common tensors, the query and gate rows, a key projection."""
    a = "minicpm5_moe."
    meta = {"general.architecture": "minicpm5_moe", a + "attention.head_count": 2, a + "attention.head_count_kv": 1,
            a + "attention.key_length": HD, a + "embedding_length": H, a + "block_count": 1}
    tensors = _common({"ffn_gate_exps.weight": (H, H, E), "ffn_up_exps.weight": (H, H, E),
                       "ffn_down_exps.weight": (H, H, E)})
    tensors += [_q8("blk.0.attn_q.weight", (H, 2 * HD), 20), _q8("blk.0.attn_gate.weight", (H, 2 * HD), 21),
                _q8("blk.0.attn_k.weight", (H, HD), 22), _f32("blk.0.exp_probs_b.bias", (E,), 23),
                _q8("blk.0.ffn_gate_shexp.weight", (H, H), 24)]
    write_gguf(folder / "MiniCPM5-Q8_0.gguf", meta, tensors)


def _llama(folder) -> None:
    """A dense llama file (MiniCPM5GGUF, as MiniCPM5-2B): permuted query and key rows, no experts."""
    a = "llama."
    meta = {"general.architecture": "llama", a + "attention.head_count": 2, a + "attention.head_count_kv": 1,
            a + "attention.key_length": HD, a + "embedding_length": H, a + "block_count": 1}
    tensors = [_f32("token_embd.weight", (H, V), 1), _f32("output_norm.weight", (H,), 2),
               _f32("blk.0.attn_norm.weight", (H,), 3), _q8("blk.0.attn_q.weight", (H, 2 * HD), 20),
               _q8("blk.0.attn_k.weight", (H, HD), 21), _q8("blk.0.ffn_gate.weight", (H, H), 22)]
    write_gguf(folder / "MiniCPM5-2B-Q8_0.gguf", meta, tensors)


def _inkling(folder) -> None:
    """An inkling2_loop file (Inkling2GGUFCheckpoint): the common tensors with gate and up experts in one tensor."""
    meta = {"general.architecture": "inkling2_loop", "inkling2_loop.block_count": 1}
    tensors = _common({"ffn_gate_up_exps.weight": (H, 2 * H, E), "ffn_down_exps.weight": (H, H, E)})
    write_gguf(folder / "Inkling-2-Mini-Q8_0.gguf", meta, tensors + [_q8("blk.0.attn_q.weight", (H, H), 20)])


def _inkling_early(folder) -> None:
    """A file of the early inkling2 layout (Inkling2GGUFCheckpoint) of test_inkling2_early_gguf."""
    write_early(folder, _weights())


FILES = {"qwen35moe": _qwen, "minicpm5_moe": _minicpm5, "llama": _llama, "inkling2_loop": _inkling,
         "inkling2": _inkling_early}
"""A tiny model file of each GGUF architecture that a GGUFCheckpoint reader reads (the file's writer)."""


def _reader(tmp_path, arch: str):
    """The reader that gguf.open_checkpoint gives for the file of arch, written in its own folder."""
    folder = tmp_path / arch
    folder.mkdir()
    FILES[arch](folder)
    return gguf.open_checkpoint(folder)


def _subclasses(cls) -> set:
    """All subclasses of cls, also those of its subclasses."""
    found = set()
    for sub in cls.__subclasses__():
        found |= {sub} | _subclasses(sub)
    return found


def test_each_reader_of_the_package_has_a_file_here(tmp_path):
    """The readers of the files of FILES are GGUFCheckpoint and every subclass of it in the package's gguf modules."""
    for module in pkgutil.iter_modules(seventy.__path__):
        if module.name.startswith("gguf"):
            importlib.import_module(f"seventy.{module.name}")
    readers = {type(_reader(tmp_path, arch)) for arch in FILES}
    assert readers == {gguf.GGUFCheckpoint} | _subclasses(gguf.GGUFCheckpoint)


@pytest.mark.parametrize("arch", sorted(FILES))
def test_each_reader_has_the_state_of_the_reading_methods(tmp_path, arch):
    """The reader has each attribute of a GGUFCheckpoint of a qwen35moe file, and the reading methods work on each
    name and module: tensor and shape, the GGUF blocks and type and the rotation of each 2-D weight, the routed
    experts and their factors (none in these files), the rotation of the embedding and the n-gram table's scale."""
    ckpt = _reader(tmp_path, arch)
    base = ckpt if arch == "qwen35moe" else _reader(tmp_path, "qwen35moe")
    assert [a for a in vars(base) if not hasattr(ckpt, a)] == []
    names = ckpt.names()
    assert names and ckpt.text_prefix
    for name in names:
        assert name in ckpt
        assert tuple(ckpt.tensor(name).shape) == tuple(ckpt.shape(name)), name
        if name.endswith(".weight") and len(ckpt.shape(name)) == 2:
            module = name.removesuffix(".weight")
            assert ckpt.rotation(module) is None
            kind = ckpt.gguf_type(module)
            part = ckpt.gguf_part(module)
            assert (part is None) if kind is None else (part[1] == kind), name
    modules = list(ckpt.expert_map) + [f"{ckpt.text_prefix}layers.0.mlp.experts"]
    for module in modules:
        assert ckpt.expert_scales(module) == {}
    for module in ckpt.expert_map:
        assert ckpt.experts(module)
    assert ckpt.embedding_rotation() is None
    assert ckpt.ple_scale() == 1.0
