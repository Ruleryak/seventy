"""NVFP4 routed experts of a qwen-architecture GGUF file with a factor per expert, as ggml-org's Flash-Next NVFP4 build
stores them (blk.N.ffn_{gate,up,down}_exps.weight NVFP4 [k, n, experts], .scale F32 [experts]: the ModelOpt
weight_scale_2 that llama.cpp multiplies the expert's product by, .input_scale F32 [experts]: not read, see
gguf._INPUT_SCALES):

- GGUFCheckpoint maps the factors (expert_scales) and leaves the input scales;
- moe._gguf_nvfp4_stacks gives the NVFP4 stacks of the checkpoint path (_stack_nvfp4 of the same values: gate rows,
  then up rows), with alpha = the expert's factor: the dequantized stack equals ggml's values times the factor;
- the GPU memory count of the Hub check keeps such experts in their blocks (the F32 factors are not float experts);
- the load hands PyTorch no read-only NumPy array (no "The given NumPy array is not writable" warning), and the file
  stays mapped while its arrays live."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from seventy import gguf, memory, nvfp4

from test_gguf import _write_meta

E, K, N, KD = 4, 128, 64, 64
"""Experts, values per row of gate and up (the hidden size), rows of gate and up, values per row of down."""


def nvfp4_blocks(count: int, seed: int) -> np.ndarray:
    """count NVFP4 blocks as llama.cpp writes them: scale bytes 0 to 0x47, random E2M1 codes."""
    rng = np.random.default_rng(seed)
    b = rng.integers(0, 256, (count, 36), dtype=np.uint8)
    b[:, :4] = rng.integers(0, 0x48, (count, 4), dtype=np.uint8)
    return b


def expert_tensors() -> tuple[list, dict]:
    """The tensors of one MoE layer (gate, up, down NVFP4 blocks; factors; input scales) and their parts."""
    parts = {"gate": nvfp4_blocks(E * N * K // 64, 1).reshape(E * N, -1),
             "up": nvfp4_blocks(E * N * K // 64, 2).reshape(E * N, -1),
             "down": nvfp4_blocks(E * K * KD // 64, 3).reshape(E * K, -1)}
    factors = {w: np.float32([0.5, 3e-4, 7.25, 1.0]) * (i + 1) for i, w in enumerate(parts)}
    tensors = []
    for w, data in parts.items():
        dims = (K, N, E) if w != "down" else (KD, K, E)
        tensors.append((f"blk.0.ffn_{w}_exps.weight", dims, "NVFP4", data.tobytes()))
        tensors.append((f"blk.0.ffn_{w}_exps.scale", (E,), "F32", factors[w].tobytes()))
        tensors.append((f"blk.0.ffn_{w}_exps.input_scale", (E,), "F32", np.float32([2.0] * E).tobytes()))
    return tensors, {"blocks": parts, "factors": factors}


def model(folder) -> tuple[gguf.GGUFCheckpoint, dict]:
    tensors, parts = expert_tensors()
    meta = {"general.architecture": "qwen4exp", "qwen4exp.ssm.group_count": 2, "qwen4exp.ssm.time_step_rank": 2,
            "qwen4exp.ssm.state_size": 4, "qwen4exp.ssm.inner_size": 8, "qwen4exp.block_count": 1}
    _write_meta(folder / "m.gguf", meta, tensors)
    return gguf.GGUFCheckpoint(folder), parts


EP = "model.language_model.layers.0.mlp.experts"


def test_the_checkpoint_maps_the_expert_factors_and_leaves_the_input_scales(tmp_path):
    ckpt, parts = model(tmp_path)
    assert {w: t.type for w, t in ckpt.experts(EP).items()} == {"gate": "NVFP4", "up": "NVFP4", "down": "NVFP4"}
    got = ckpt.expert_scales(EP)
    assert sorted(got) == ["down", "gate", "up"]
    for w, f in parts["factors"].items():
        assert got[w].dtype == np.float32 and np.array_equal(got[w], f)


def test_the_nvfp4_stacks_are_those_of_the_checkpoint_path(tmp_path):
    """Experts 1 and 2 (rank 1 of 2): packed values and scales as _stack_nvfp4 makes them of the same NVFP4 weights,
    alpha = the factor; the dequantized rows equal ggml's values times the factor, bit for bit."""
    from seventy.model.moe import _gguf_nvfp4_stacks, _stack_nvfp4

    ckpt, parts = model(tmp_path)
    gate_up, down = _gguf_nvfp4_stacks(ckpt.experts(EP), ckpt.expert_scales(EP), 1, 3, "cpu")

    def weight(w: str, e: int) -> nvfp4.Nvfp4Weight:
        rows = N if w != "down" else K
        packed, scales = gguf.nvfp4_blocks_to_modelopt(parts["blocks"][w][e * rows : (e + 1) * rows])
        return nvfp4.Nvfp4Weight(torch.from_numpy(packed), torch.from_numpy(scales),
                                 1.0 / float(parts["factors"][w][e]))

    want = (_stack_nvfp4(2, lambda e: [weight("gate", 1 + e), weight("up", 1 + e)], "cpu"),
            _stack_nvfp4(2, lambda e: [weight("down", 1 + e)], "cpu"))
    for got, ref in zip((gate_up, down), want):
        assert torch.equal(got.packed, ref.packed) and torch.equal(got.scales, ref.scales)
        assert torch.equal(got.alpha, ref.alpha)
    for e in range(2):
        for stack, names, rows in ((gate_up, ("gate", "up"), N), (down, ("down",), K)):
            values = nvfp4.dequantize(nvfp4.Nvfp4Weight(stack.packed[e], stack.scales[e], 1.0), torch.float32)
            got = values * stack.alpha[e][:, None]
            ref = np.concatenate([gguf.dequantize(parts["blocks"][w][(1 + e) * rows : (2 + e) * rows], "NVFP4")
                                  * parts["factors"][w][1 + e] for w in names])
            assert np.array_equal(got.numpy(), ref)


def test_the_gpu_memory_count_keeps_nvfp4_experts_in_their_blocks():
    """gguf_gpu_bytes of a family that loads float experts as FP16 (float_layers_whole): the F32 factors and input
    scales of NVFP4 experts do not make the layer's experts FP16."""
    tensors, _ = expert_tensors()
    listed = [(name, dims, kind) for name, dims, kind, _ in tensors]
    gpu, host = memory.gguf_gpu_bytes(listed, float_layers_whole=True)
    blocks = sum(len(raw) for name, _, kind, raw in tensors if kind == "NVFP4")
    assert host == 0 and gpu == blocks + 6 * 4 * E



LOAD = """
import sys
import warnings
from pathlib import Path

import torch

sys.path.insert(0, sys.argv[2])
from test_gguf_nvfp4_experts import EP, model
from seventy.model.moe import _gguf_nvfp4_stacks

warnings.filterwarnings("error", category=UserWarning)
ckpt, _ = model(Path(sys.argv[1]))
gate_up, down = _gguf_nvfp4_stacks(ckpt.experts(EP), ckpt.expert_scales(EP), 0, 4, "cpu")
for t in ckpt.raw.values():
    torch.from_numpy(t.data)
    torch.from_numpy(t.data[1:])
print("loaded", gate_up.packed.shape[0], "experts")
"""


def test_a_gguf_load_gives_torch_no_read_only_array(tmp_path):
    """In a new process (PyTorch warns once per process), with UserWarning as an error: the NVFP4 expert stacks and
    torch.from_numpy of every tensor of a GGUF model (and of a slice) load. The tensors share the mapped bytes (no
    copy), and the mapping stays open while an array over it lives (mmap.close fails, as with np.frombuffer)."""
    tests = Path(__file__).parent
    r = subprocess.run([sys.executable, "-c", LOAD, str(tmp_path), str(tests)], capture_output=True, text=True,
                       cwd=tests.parent, timeout=300)
    assert r.returncode == 0 and "loaded 4 experts" in r.stdout, r.stderr[-2000:]
    f = gguf.GGUFFile(tmp_path / "m.gguf")
    t = f.tensors["blk.0.ffn_gate_exps.weight"]
    assert torch.from_numpy(t.data).data_ptr() == t.data.ctypes.data
    with pytest.raises(BufferError):
        f.map.close()
