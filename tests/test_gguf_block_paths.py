"""Every block type that seventy reads in a GGUF file (gguf.TYPE_NAMES: the Models page accepts a file whose tensors
have these types) has a path on every loader path, so that an accepted file also starts:

- the dequantization on the GPU (kernels.gguf_dequant: weights that load in FP16, rows of the embedding table and of
  the output head) and the gather of embedding rows (kernels.gguf_gather), equal to the CPU decoder (gguf.dequantize);
- a dense projection on the GPU (layers.Linear) stays in its blocks: the GGUF kernels, or for NVFP4 the NVFP4 GEMM with
  the blocks as stored, never FP16 values;
- the quantized projections of the MTP layer (Linear with quantize): NVFP4 blocks as stored, other types rounded to
  NVFP4;
- the output head (qwen3_5.gguf_head) in its blocks, and the embedding table (qwen3_5.load_embedding);
- the routed experts on the CPU (memory.CPU_EXPERT_TYPES).

A dense qwen35 model of NVFP4 blocks beside other types loads in its blocks also where one projection fuses both, as a
Gated DeltaNet input projection of Q5_K rows (qkv, z) and NVFP4 rows (b, a). The NVFP4 scale bytes are read as ggml
reads them (UE4M3).

The types of gguf.TABLE_TYPES (F8_E4M3: the PLE n-gram table only, tests/test_gguf_f8_e4m3.py) have none of these
paths: a file with such a tensor anywhere else is refused before any loader path, with the reason."""

import numpy as np
import pytest
import torch

from seventy import gguf, memory, nvfp4
from seventy.ops import kernels_available

from test_gguf import _write_meta, random_blocks

GPU = torch.cuda.is_available() and kernels_available()
BLOCK_TYPES = [kind for kind in gguf.TYPE_NAMES.values() if kind not in gguf.FLOAT_TYPES + tuple(gguf.TABLE_TYPES)]
"""The block types of the GGUF reader that weights of every loader path may have (the types that the Models page
accepts for them)."""
N, K = 512, 4096
"""Rows and values per row of each test weight: more than 1 MB of blocks for every type, so the FP16 path of a weight
takes the GPU kernel (GGUFCheckpoint._dequantize)."""
PREFIX = "model.language_model.layers."


def nvfp4_blocks(count: int, seed: int) -> np.ndarray:
    """count NVFP4 blocks as llama.cpp writes them without a tensor scale: scale bytes 0 to 0x47 (subnormal UE4M3 values
    included), random E2M1 codes."""
    rng = np.random.default_rng(seed)
    b = rng.integers(0, 256, (count, 36), dtype=np.uint8)
    b[:, :4] = rng.integers(0, 0x48, (count, 4), dtype=np.uint8)
    return b


def blocks(kind: str, rows: int, k: int, seed: int) -> np.ndarray:
    """Weight rows [rows, bytes per row] of kind."""
    values, _ = gguf.BLOCKS[kind]
    count = rows * (k // values)
    data = nvfp4_blocks(count, seed) if kind == "NVFP4" else random_blocks(kind, count, seed)
    return data.reshape(rows, -1)


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    """A qwen35 GGUF folder: layer i has ffn_down of BLOCK_TYPES[i] ([N, K]); layer L = len(BLOCK_TYPES) has the Gated
    DeltaNet input projection of the cdiamond NVFP4 build (attn_qkv and attn_gate Q5_K, ssm_beta and ssm_alpha
    NVFP4); the output head and embedding table are NVFP4; an MTP file holds the MTP layer's eh_proj in NVFP4."""
    path = tmp_path_factory.mktemp("gguf-block-paths")
    G, R, kd, vd, h = 2, 2, 64, 64, 256
    L = len(BLOCK_TYPES)
    weights, tensors = {}, []
    for i, kind in enumerate(BLOCK_TYPES):
        weights[f"blk.{i}.ffn_down.weight"] = (kind, blocks(kind, N, K, i))
    qkv_rows = 2 * G * kd + G * R * vd
    for name, kind, rows in (("attn_qkv", "Q5_K", qkv_rows), ("attn_gate", "Q5_K", G * R * vd),
                             ("ssm_beta", "NVFP4", G * R), ("ssm_alpha", "NVFP4", G * R)):
        weights[f"blk.{L}.{name}.weight"] = (kind, blocks(kind, rows, h, 100 + rows))
    weights["token_embd.weight"] = ("NVFP4", blocks("NVFP4", 320, h, 7))
    weights["output.weight"] = ("NVFP4", blocks("NVFP4", 320, h, 8))
    mtp = f"blk.{L + 1}.nextn.eh_proj.weight"
    weights[mtp] = ("NVFP4", blocks("NVFP4", h, 2 * h, 9))
    for name, (kind, data) in weights.items():
        rows = data.shape[0]
        k = data.shape[1] // gguf.BLOCKS[kind][1] * gguf.BLOCKS[kind][0]
        tensors.append((name, (k, rows), kind, data.tobytes()))
    meta = {"general.architecture": "qwen35", "qwen35.ssm.group_count": G, "qwen35.ssm.time_step_rank": G * R,
            "qwen35.ssm.state_size": kd, "qwen35.ssm.inner_size": G * R * vd, "qwen35.block_count": L + 1,
            "qwen35.embedding_length": h}
    _write_meta(path / "m.gguf", meta, [t for t in tensors if t[0] != mtp])
    _write_meta(path / "mtp-m.gguf", dict(meta, **{"qwen35.block_count": L + 2, "qwen35.nextn_predict_layers": 1}),
                [t for t in tensors if t[0] == mtp])
    return gguf.GGUFCheckpoint(path), weights, L, h


def reference(weights: dict, name: str) -> torch.Tensor:
    """The FP32 values of a test weight (gguf.dequantize, the CPU decoder)."""
    kind, data = weights[name]
    return torch.from_numpy(gguf.dequantize(data, kind).reshape(data.shape[0], -1))


def assert_product(lin, w: torch.Tensor, rows: tuple[int, ...] = (1, 8, 40, 200)) -> None:
    """lin(x) against x W^T in FP32 for x of each number of rows (decode steps, prefill)."""
    for m in rows:
        x = (torch.randn(m, w.shape[1], generator=torch.Generator().manual_seed(m)) * 0.5).half()
        want = x.float() @ w.float().T
        got = lin(x.cuda()).float().cpu()
        err = float((got - want).norm() / want.norm())
        assert err < 2e-3, f"{m} rows: relative error {err:.2e}"


def test_nvfp4_scale_bytes_are_read_as_ggml_reads_them():
    """nvfp4.from_gguf_blocks and gguf.nvfp4_blocks_to_modelopt give ggml's values (gguf.dequantize: UE4M3 scales,
    the sign bit ignored, 0 and 0x7F give 0) for every scale byte that has an E4M3 value; 0xFF (480 for ggml) is
    refused."""
    b = nvfp4_blocks(255, 1)
    b[:, 0] = np.arange(255, dtype=np.uint8)
    b[:, 1] = 0x7F
    b[:, 2] = 0x80 | b[:, 3]
    want = gguf.dequantize(b, "NVFP4")
    packed, scales = gguf.nvfp4_blocks_to_modelopt(b)
    w = nvfp4.Nvfp4Weight(torch.from_numpy(packed), torch.from_numpy(scales), 1.0)
    assert np.array_equal(nvfp4.dequantize(w, torch.float32).numpy(), want)
    w = nvfp4.from_gguf_blocks(torch.from_numpy(b))
    assert np.array_equal(nvfp4.dequantize(w, torch.float32).numpy(), want)
    b[3, 0] = 0xFF
    with pytest.raises(ValueError, match="0xFF"):
        gguf.nvfp4_blocks_to_modelopt(b)
    with pytest.raises(ValueError, match="0xFF"):
        nvfp4.from_gguf_blocks(torch.from_numpy(b))


def test_the_cpu_experts_take_every_block_type():
    assert set(BLOCK_TYPES) <= set(memory.CPU_EXPERT_TYPES)


@pytest.mark.parametrize("name", ["blk.0.ffn_down.weight", "blk.0.ffn_down_exps.weight", "token_embd.weight",
                                  "output.weight"])
def test_a_table_type_is_refused_as_a_weight(tmp_path, name):
    """F8_E4M3 as a projection, routed experts, the embedding table or the output head: the model is refused with
    the reason (seventy reads the type only as the PLE n-gram table), before any loader path."""
    dims = (256, 4, 2) if "_exps" in name else (256, 4)
    meta = {"general.architecture": "qwen35", "qwen35.ssm.group_count": 2, "qwen35.ssm.time_step_rank": 2,
            "qwen35.ssm.state_size": 4, "qwen35.ssm.inner_size": 8, "qwen35.block_count": 1}
    _write_meta(tmp_path / "m.gguf", meta, [(name, dims, "F8_E4M3", bytes(int(np.prod(dims))))])
    with pytest.raises(ValueError, match=f"tensor {name} is F8_E4M3 .GGML type 43., which seventy reads only for "
                                         "per_layer_token_embd.weight"):
        gguf.GGUFCheckpoint(tmp_path)


@pytest.mark.parametrize("kind", BLOCK_TYPES)
@pytest.mark.gpu
@pytest.mark.skipif(not GPU, reason="needs a CUDA GPU and the kernel library")
def test_dequantize_and_gather_on_the_gpu(kind):
    """kernels.gguf_dequant and kernels.gguf_gather give the CPU decoder's values in FP16."""
    from seventy.ops import kernels

    data = blocks(kind, 64, K, 11)
    want = torch.from_numpy(gguf.dequantize(data, kind).reshape(64, K)).half()
    raw = torch.from_numpy(data).cuda()
    assert torch.equal(kernels.gguf_dequant(raw, kind, K).cpu(), want)
    ids = torch.tensor([[5, 63, 0], [17, 2, 40]], dtype=torch.int64)
    got = kernels.gguf_gather(ids.cuda(), 0, 3, raw, 0, K, kind).cpu()
    assert torch.equal(got, want[ids].reshape(2, 3 * K))


@pytest.mark.parametrize("kind", BLOCK_TYPES)
@pytest.mark.gpu
@pytest.mark.skipif(not GPU, reason="needs a CUDA GPU and the kernel library")
def test_a_dense_projection_stays_in_its_blocks(model, kind):
    """A projection of each block type on the GPU keeps its blocks (no FP16 part) and gives the product of the
    dequantized weight; an NVFP4 projection is the NVFP4 GemmWeight of its blocks as stored (FP16 values equal)."""
    from seventy.model.layers import Linear, Source

    ckpt, weights, _, _ = model
    i = BLOCK_TYPES.index(kind)
    lin = Linear(ckpt, [Source(f"{PREFIX}{i}.mlp.down_proj")], torch.float16, "cuda")
    w = reference(weights, f"blk.{i}.ffn_down.weight")
    if kind == "NVFP4":
        from seventy.ops import kernels

        assert lin.gguf is None and lin.gemm is not None
        assert torch.equal(kernels.nvfp4_gemm_dequantize(lin.gemm).cpu(), w.half())
    else:
        assert lin.gguf is not None and all(part != "F16" for _, part, _ in lin.gguf)
    assert_product(lin, w)


@pytest.mark.parametrize("kind", BLOCK_TYPES)
@pytest.mark.gpu
@pytest.mark.skipif(not GPU, reason="needs a CUDA GPU and the kernel library")
def test_the_quantized_projections_of_the_mtp_layer(model, kind):
    """Linear with quantize (the MTP layer's NVFP4 copies) loads every block type; NVFP4 blocks stay as stored (no
    second rounding)."""
    from seventy.model.layers import Linear, Source
    from seventy.ops import kernels

    ckpt, weights, _, _ = model
    i = BLOCK_TYPES.index(kind)
    lin = Linear(ckpt, [Source(f"{PREFIX}{i}.mlp.down_proj")], torch.float16, "cuda", quantize=True)
    assert lin.gemm is not None
    if kind == "NVFP4":
        w = reference(weights, f"blk.{i}.ffn_down.weight")
        assert torch.equal(kernels.nvfp4_gemm_dequantize(lin.gemm).cpu(), w.half())


@pytest.mark.gpu
@pytest.mark.skipif(not GPU, reason="needs a CUDA GPU and the kernel library")
def test_nvfp4_beside_other_blocks_in_one_projection(model):
    """The Gated DeltaNet input projection of the cdiamond build (Q5_K qkv and z rows, NVFP4 b and a rows) keeps both
    in their blocks (two parts) and gives the product of the dequantized rows, on one or several streams."""
    from seventy.model import layers
    from seventy.model.layers import Linear, Source

    ckpt, weights, L, _ = model
    p = f"{PREFIX}{L}.linear_attn."
    lin = Linear(ckpt, [Source(p + name) for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")],
                 torch.float16, "cuda")
    assert lin.gguf is not None and [part for _, part, _ in lin.gguf][1:] == ["NVFP4"]
    assert lin.gguf[0][1] != "F16"
    w = torch.cat([ckpt.linear_part(p + name) for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")])
    assert lin.out_features == w.shape[0]
    assert_product(lin, w)
    keep = layers.PARALLEL_PARTS
    try:
        layers.PARALLEL_PARTS = not keep
        assert_product(lin, w, (1, 8))
    finally:
        layers.PARALLEL_PARTS = keep


@pytest.mark.gpu
@pytest.mark.skipif(not GPU, reason="needs a CUDA GPU and the kernel library")
def test_nvfp4_head_embedding_and_mtp_fc(model):
    """The NVFP4 output head is the NVFP4 GemmWeight of its blocks (gguf_head: as an NVFP4 checkpoint's head), the
    NVFP4 embedding table stays in its blocks for the gather (load_embedding), the MTP layer's NVFP4 fc stays as
    stored, and the rows of the table and the head dequantize on the GPU (GGUFCheckpoint.rows)."""
    from seventy.model.layers import Linear, Source
    from seventy.model.qwen3_5 import gguf_head, load_embedding
    from seventy.nvfp4 import GemmWeight
    from seventy.ops import kernels

    ckpt, weights, _, h = model
    head = gguf_head(ckpt, "lm_head", 64, 320, torch.float16, "cuda")
    w = reference(weights, "output.weight")
    assert isinstance(head, GemmWeight) and torch.equal(kernels.nvfp4_gemm_dequantize(head).cpu(), w[64:].half())
    embed, table = load_embedding(ckpt, "model.language_model.embed_tokens", 0, 320, torch.float16, "cuda")
    assert embed is None and table[1] == "NVFP4" and table[2] == h
    e = reference(weights, "token_embd.weight")
    ids = torch.tensor([[3, 300], [0, 319]], dtype=torch.int64)
    got = kernels.gguf_gather(ids.cuda(), 0, 2, table[0], 0, h, table[1]).cpu()
    assert torch.equal(got, e[ids].reshape(2, 2 * h).half())
    torch.testing.assert_close(ckpt.rows("model.language_model.embed_tokens.weight", 10, 40).cpu(),
                               e[10:40].half(), rtol=0, atol=0)
    torch.testing.assert_close(ckpt.rows("lm_head.weight", 0, 64).cpu(), w[:64].half(), rtol=0, atol=0)
    fc = Linear(ckpt, [Source("mtp.fc")], torch.float16, "cuda", quantize=True)
    assert torch.equal(kernels.nvfp4_gemm_dequantize(fc.gemm).cpu(), reference(
        weights, f"blk.{len(BLOCK_TYPES) + 1}.nextn.eh_proj.weight").half())
