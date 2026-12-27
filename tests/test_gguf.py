"""GGUF (seventy/gguf.py, csrc/gguf.cu): the file reader on a small written file (metadata, tensors, split files),
the CPU dequantization of known blocks, the GPU dequantization of every format against the CPU one, and the
grouped expert product of the decode path against dense products."""

import json
import struct

import numpy as np
import pytest
import torch

from seventy import gguf
from seventy.ops import kernels_available

GPU = torch.cuda.is_available() and kernels_available()
KINDS = ["Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ1_S", "IQ1_M",
         "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS", "MXFP4"]
IDS = {v: k for k, v in gguf.TYPE_NAMES.items()}


def _string(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _value(v) -> bytes:
    """A metadata value: a string, a list of strings (a tokenizer vocabulary) or a uint32."""
    if isinstance(v, str):
        return struct.pack("<I", 8) + _string(v)
    if isinstance(v, list):
        return struct.pack("<IIQ", 9, 8, len(v)) + b"".join(_string(s) for s in v)
    return struct.pack("<II", 4, v)


def write_gguf(path, metadata: dict, tensors: list[tuple[str, tuple[int, ...], str, bytes]]):
    """A GGUF v3 file: string, string-list and uint32 metadata, tensors (name, dims fastest first, type, raw
    bytes)."""
    head = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata))
    for k, v in metadata.items():
        head += _string(k) + _value(v)
    offset = 0
    for name, dims, kind, raw in tensors:
        head += _string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        head += struct.pack("<IQ", IDS[kind], offset)
        offset += -(-len(raw) // 32) * 32
    head += b"\0" * (-len(head) % 32)
    body = b"".join(raw + b"\0" * (-len(raw) % 32) for _, _, _, raw in tensors)
    path.write_bytes(head + body)


def random_blocks(kind: str, count: int, seed: int) -> np.ndarray:
    """count random blocks of kind, with small finite FP16 scales; of a float type (gguf.FLOAT_TYPES), count small
    random values (BF16: the upper half of FP32 values)."""
    rng = np.random.default_rng(seed)
    if kind in gguf.FLOAT_TYPES:
        v = (rng.standard_normal(count) * 0.05).astype(np.float32)
        if kind == "F16":
            v = v.astype(np.float16)
        elif kind == "BF16":
            v = (v.view(np.uint32) >> 16).astype(np.uint16)
        return v.view(np.uint8).reshape(count, -1)
    values, size = gguf.BLOCKS[kind]
    b = rng.integers(0, 256, (count, size), dtype=np.uint8)
    two = [(0, 2), (2, 4)]
    halves = {"Q6_K": [(208, 210)], "Q4_K": two, "Q5_K": two, "Q4_1": two, "Q5_1": two, "Q2_K": [(80, 82), (82, 84)],
              "Q3_K": [(108, 110)], "IQ1_M": []}.get(kind, [(0, 2)])
    for a, z in halves:
        b[:, a:z] = (rng.standard_normal(count).astype(np.float16) * 0.01).view(np.uint8).reshape(count, 2)
    if kind == "MXFP4":
        b[:, 0] = rng.integers(118, 128, count, dtype=np.uint8)
    if kind == "IQ1_M":
        h = (rng.standard_normal(count).astype(np.float16) * 0.01).view(np.uint16)
        sc = b[:, 48:56].copy().view("<u2")
        for k in range(4):
            sc[:, k] = (sc[:, k] & 0x0FFF) | (((h >> (4 * k)) & 15) << 12)
        b[:, 48:56] = sc.view(np.uint8)
    return b


def test_reader_and_split_files(tmp_path):
    w = np.arange(64, dtype=np.float32).reshape(2, 32)
    q = np.zeros((2, 18), np.uint8)
    q[:, :2] = np.array([0.5], np.float16).view(np.uint8)
    q[:, 2:] = 0xE4
    write_gguf(tmp_path / "m-00001-of-00002.gguf", {"general.architecture": "qwen4exp", "split.count": 2},
               [("a.weight", (32, 2), "F32", w.tobytes())])
    write_gguf(tmp_path / "m-00002-of-00002.gguf", {"split.count": 2}, [("b.weight", (64, 2), "Q2_0", q.tobytes())])
    meta, tensors = gguf.open_model(tmp_path / "m-00001-of-00002.gguf")
    assert meta["general.architecture"] == "qwen4exp"
    assert tensors["a.weight"].shape == (2, 32) and np.array_equal(tensors["a.weight"].dequantize(), w)
    b = tensors["b.weight"].dequantize()
    assert b.shape == (2, 64) and np.array_equal(b[0], np.tile([-0.5, 0.0, 0.5, 1.0], 16))


def test_the_padding_of_tensors_stored_with_all_4_ggml_dimensions_is_not_dimensions(tmp_path):
    """A writer that stores each tensor with all 4 dimensions of ggml (a norm of 8 values as 8 x 1 x 1 x 1) gives the
    same dims, shapes and values as one that stores ggml_n_dims of them, in GGUFFile and in read_header (llama.cpp
    reads the two forms as the same tensor). A dimension of 1 before a larger one stays, and so does the last
    dimension of 1 of a tensor with fewer than 4 dimensions (the converter's n x 1 for a [1, n] weight)."""
    w = np.arange(64, dtype=np.float32).reshape(2, 32)
    q = random_blocks("Q8_0", 2 * 3, 4)
    norm = np.arange(8, dtype=np.float32)
    tensors = [("a.weight", (32, 2, 1, 1), "F32", w.tobytes()), ("n.weight", (8, 1, 1, 1), "F32", norm.tobytes()),
               ("e.weight", (32, 2, 3, 1), "Q8_0", q.tobytes()), ("c.weight", (1, 8, 1, 1), "F32", norm.tobytes()),
               ("h.weight", (8, 1), "F32", norm.tobytes())]
    write_gguf(tmp_path / "m.gguf", {"general.architecture": "qwen4exp"}, tensors)
    want = {"a.weight": (32, 2), "n.weight": (8,), "e.weight": (32, 2, 3), "c.weight": (1, 8), "h.weight": (8, 1)}
    g = gguf.GGUFFile(tmp_path / "m.gguf")
    assert {n: t.dims for n, t in g.tensors.items()} == want
    assert {n: dims for n, dims, _ in gguf.read_header((tmp_path / "m.gguf").read_bytes())[1]} == want
    np.testing.assert_array_equal(g.tensors["a.weight"].dequantize(), w)
    np.testing.assert_array_equal(g.tensors["n.weight"].dequantize(), norm)
    assert g.tensors["e.weight"].dequantize().shape == (3, 2, 32)
    assert g.tensors["c.weight"].shape == (8, 1) and g.tensors["h.weight"].shape == (1, 8)


def test_known_blocks():
    d = np.array([0.25], np.float16).view(np.uint8)
    nl = np.concatenate((d, np.arange(16, dtype=np.uint8) | (np.arange(16, dtype=np.uint8)[::-1] << 4)))[None]
    kv = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)
    assert np.array_equal(gguf.dequantize(nl, "IQ4_NL")[0], 0.25 * np.concatenate((kv, kv[::-1])))
    q8 = np.concatenate((d, np.arange(-16, 16, dtype=np.int8).view(np.uint8)))[None]
    assert np.array_equal(gguf.dequantize(q8, "Q8_0")[0], 0.25 * np.arange(-16, 16, dtype=np.float32))
    fp4 = np.concatenate(([126], np.arange(16, dtype=np.uint8) | (np.arange(16, dtype=np.uint8)[::-1] << 4)))
    e2m1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)
    assert np.array_equal(gguf.dequantize(fp4.astype(np.uint8)[None], "MXFP4")[0],
                          0.5 * np.concatenate((e2m1, e2m1[::-1])))


def test_nvfp4_blocks():
    scales = np.array([0x38, 0x40, 0x30, 0x00], np.uint8)
    codes = np.arange(16, dtype=np.uint8)
    sub = codes[:8] | (codes[8:] << 4)
    block = np.concatenate((scales, np.tile(sub, 4)))[None]
    e2m1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)
    want = np.concatenate([s * e2m1 for s in (1.0, 2.0, 0.5, 0.0)])
    assert np.array_equal(gguf.dequantize(block, "NVFP4")[0], want)
    packed, sc = gguf.nvfp4_blocks_to_modelopt(block)
    assert np.array_equal(sc[0], scales)
    pairs = np.arange(0, 16, 2, dtype=np.uint8) | (np.arange(1, 16, 2, dtype=np.uint8) << 4)
    assert np.array_equal(packed[0], np.tile(pairs, 4))


def test_nvfp4_blocks_in_the_modelopt_layout():
    from seventy import nvfp4

    rng = np.random.default_rng(7)
    rows, k = 6, 256
    data = rng.integers(0, 256, (rows, k // 64 * 36), dtype=np.uint8)
    b = data.reshape(rows, -1, 36)
    b[:, :, :4] = rng.integers(0x20, 0x50, b[:, :, :4].shape, dtype=np.uint8)
    packed, scales = gguf.nvfp4_blocks_to_modelopt(data)
    w = nvfp4.Nvfp4Weight(torch.from_numpy(packed), torch.from_numpy(scales), 0.25)
    dense = nvfp4.dequantize(w, torch.float32).numpy()
    assert np.array_equal(dense, gguf.dequantize(data, "NVFP4") * 4)


@pytest.mark.gpu
@pytest.mark.skipif(not GPU, reason="needs a CUDA GPU and the kernel library")
@pytest.mark.parametrize("kind", KINDS)
def test_gpu_dequantization_matches_the_cpu(kind):
    from seventy.ops import kernels

    values, size = gguf.BLOCKS[kind]
    k = values * 4 if values < 256 else 512
    rows = random_blocks(kind, 37 * (k // values), hash(kind) % 1000).reshape(37, -1)
    want = gguf.dequantize(rows, kind)
    got = kernels.gguf_dequant(torch.from_numpy(rows).cuda(), kind, k).float().cpu().numpy()
    np.testing.assert_allclose(got, want.astype(np.float16).astype(np.float32), rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not GPU, reason="needs a CUDA GPU and the kernel library")
@pytest.mark.parametrize("kind", ["IQ3_XXS", "IQ3_S", "IQ2_XS", "IQ4_NL", "Q2_0", "Q4_K", "Q6_K"])
@pytest.mark.parametrize("tokens", [1, 5, 40])
def test_grouped_expert_product_matches_dense(kind, tokens):
    from seventy.ops import kernels

    values, size = gguf.BLOCKS[kind]
    experts, n, k, top = 6, 96, 512, 2
    blocks = random_blocks(kind, experts * n * (k // values), tokens + len(kind)).reshape(experts, n, -1)
    w = torch.from_numpy(blocks).cuda()
    dense = torch.from_numpy(gguf.dequantize(blocks.reshape(experts * n, -1), kind).reshape(experts, n, k)).cuda()
    g = torch.Generator().manual_seed(tokens)
    x = torch.randn(tokens, k, generator=g).half().cuda()
    ids = torch.stack([torch.randperm(experts, generator=g)[:top] for _ in range(tokens)]).int().cuda()
    pw = torch.rand(tokens * top, generator=g).cuda()
    plan = kernels.moe_plan(ids.reshape(-1), 0, experts, 8)
    out = torch.zeros(tokens * top, n + 8, dtype=torch.float16, device="cuda")
    kernels.gguf_moe(x, top, w, kind, k, plan, out)
    y = torch.zeros(tokens * top, n, dtype=torch.float32, device="cuda")
    kernels.gguf_moe(x, top, w, kind, k, plan, y, pair_weight=pw)
    want = torch.stack([dense[int(ids.reshape(-1)[p])].float() @ x[p // top].float() for p in range(tokens * top)])
    torch.testing.assert_close(out[:, :n].float(), want, rtol=2e-2, atol=2e-2 * float(want.abs().max()))
    torch.testing.assert_close(y, want * pw[:, None], rtol=2e-2, atol=2e-2 * float(want.abs().max()))


def test_the_loader_rule_of_the_fused_iq_swiglu_kernel():
    """kernels.gguf_iq_swiglu_fused, the loader's copy of the rule of iq_decode in csrc/gguf_gemv.cu: the fused gate,
    up and SwiGLU over 8-row tiles runs on gguf_iq_kernel for the six grid types of iq_dual_type when the steps are
    more than 4 and even and the staged rows, codebook and partial sums fit 48 KiB: k 1536 and 2048 (6 and 8 steps);
    not k 1024 (4 steps), 2304 (9 steps) or 2560 (10 steps: 46,336 bytes of rows, over the limit with any codebook
    of 1,024 bytes or more), and never for IQ1_M or IQ4_XS."""
    from seventy.ops import kernels

    grid = ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S")
    assert set(kernels.GGUF_IQ_SWIGLU_GRID) == set(grid)
    for kind in (*grid, "IQ1_M", "IQ4_XS", "Q4_K"):
        got = {k: kernels.gguf_iq_swiglu_fused(kind, k) for k in (1024, 1536, 2048, 2304, 2560, 4096)}
        assert got == {1024: False, 1536: kind in grid, 2048: kind in grid, 2304: False, 2560: False, 4096: False}, kind


@pytest.mark.gpu
@pytest.mark.skipif(not GPU, reason="needs a CUDA GPU and the kernel library")
@pytest.mark.parametrize("kind", [k for k in KINDS if k not in ("F32", "F16", "BF16")])
@pytest.mark.parametrize("cols", [1, 3, 8])
def test_int8_product_matches_the_dequantized_weight(kind, cols):
    from seventy.ops import kernels

    values, size = gguf.BLOCKS[kind]
    n, k = 70, 1024
    rows = random_blocks(kind, n * (k // values), cols + len(kind)).reshape(n, -1)
    dense = torch.from_numpy(gguf.dequantize(rows, kind)).cuda()
    g = torch.Generator().manual_seed(cols)
    x = torch.randn(cols, k, generator=g).half().cuda()
    out = torch.zeros(cols, n + 5, dtype=torch.float16, device="cuda")
    kernels.gguf_mmvq(kernels.gguf_q8_1(x), torch.from_numpy(rows).cuda(), kind, k, out)
    want = x.float() @ dense.float().T
    torch.testing.assert_close(out[:, :n].float(), want, rtol=3e-2, atol=3e-2 * float(want.abs().max()))


@pytest.mark.gpu
@pytest.mark.skipif(not GPU, reason="needs a CUDA GPU and the kernel library")
@pytest.mark.parametrize("kind", ["IQ3_XXS", "IQ3_S", "IQ2_S", "IQ4_NL", "Q2_0", "Q4_K", "Q6_K"])
@pytest.mark.parametrize("tokens", [1, 5])
def test_int8_expert_product_matches_dense(kind, tokens):
    from seventy.ops import kernels

    values, size = gguf.BLOCKS[kind]
    experts, n, k, top = 6, 96, 512, 2
    blocks = random_blocks(kind, experts * n * (k // values), tokens + len(kind)).reshape(experts, n, -1)
    w = torch.from_numpy(blocks).cuda()
    dense = torch.from_numpy(gguf.dequantize(blocks.reshape(experts * n, -1), kind).reshape(experts, n, k)).cuda()
    g = torch.Generator().manual_seed(tokens)
    x = torch.randn(tokens, k, generator=g).half().cuda()
    ids = torch.stack([torch.randperm(experts, generator=g)[:top] for _ in range(tokens)]).int().cuda()
    pw = torch.rand(tokens * top, generator=g).cuda()
    plan = kernels.moe_plan(ids.reshape(-1), 0, experts, 8)
    xq = kernels.gguf_q8_1(x)
    out = torch.zeros(tokens * top, n + 8, dtype=torch.float16, device="cuda")
    kernels.gguf_mmvq(xq, w, kind, k, out, plan, row_div=top)
    y = torch.zeros(tokens * top, n, dtype=torch.float32, device="cuda")
    kernels.gguf_mmvq(xq, w, kind, k, y, plan, row_div=top, pair_weight=pw)
    want = torch.stack([dense[int(ids.reshape(-1)[p])].float() @ x[p // top].float() for p in range(tokens * top)])
    torch.testing.assert_close(out[:, :n].float(), want, rtol=3e-2, atol=3e-2 * float(want.abs().max()))
    torch.testing.assert_close(y, want * pw[:, None], rtol=3e-2, atol=3e-2 * float(want.abs().max()))


def _write_meta(path, metadata: dict, tensors):
    """write_gguf with int arrays, string arrays and uint32 values in the metadata."""
    head = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata))
    for k, v in metadata.items():
        head += _string(k)
        if isinstance(v, str):
            head += struct.pack("<I", 8) + _string(v)
        elif isinstance(v, list) and v and isinstance(v[0], str):
            head += struct.pack("<IIQ", 9, 8, len(v)) + b"".join(_string(x) for x in v)
        elif isinstance(v, list):
            head += struct.pack("<IIQ", 9, 11, len(v)) + b"".join(struct.pack("<q", x) for x in v)
        else:
            head += struct.pack("<II", 4, v)
    offset = 0
    for name, dims, kind, raw in tensors:
        head += _string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        head += struct.pack("<IQ", IDS[kind], offset)
        offset += -(-len(raw) // 32) * 32
    head += b"\0" * (-len(head) % 32)
    path.write_bytes(head + b"".join(raw + b"\0" * (-len(raw) % 32) for _, _, _, raw in tensors))


def test_checkpoint_undoes_the_converter(tmp_path):
    """Tensors in the Hugging Face layout, put through llama.cpp's qwen4exp converter changes (value heads
    tile-major, norms as 1 + w, -exp(A_log), the indexer projection in two parts, the shared gate as a vector, the
    convolution without its middle dimension), come back from GGUFCheckpoint as they were."""
    rng = np.random.default_rng(1)
    G, R, kd, vd, h = 2, 3, 4, 4, 8
    hf = {
        "linear_attn.A_log": rng.standard_normal(G * R).astype(np.float32),
        "linear_attn.dt_bias": rng.standard_normal(G * R).astype(np.float32),
        "linear_attn.in_proj_a.weight": rng.standard_normal((G * R, h)).astype(np.float32),
        "linear_attn.in_proj_z.weight": rng.standard_normal((G * R * vd, h)).astype(np.float32),
        "linear_attn.in_proj_qkv.weight": rng.standard_normal((2 * G * kd + G * R * vd, h)).astype(np.float32),
        "linear_attn.conv1d.weight": rng.standard_normal((2 * G * kd + G * R * vd, 1, 4)).astype(np.float32),
        "linear_attn.out_proj.weight": rng.standard_normal((h, G * R * vd)).astype(np.float32),
        "linear_attn.norm.weight": rng.standard_normal(vd).astype(np.float32),
        "attn_hyper_connection.hc_norm.weight": rng.standard_normal(h).astype(np.float32),
        "mlp.shared_expert_gate.weight": rng.standard_normal((1, h)).astype(np.float32),
        "self_attn.indexer.index_qk_proj.weight": rng.standard_normal((3 * 4, h)).astype(np.float32),
        "ple.norm_key.weight": rng.standard_normal(h).astype(np.float32),
    }

    def tile(x, axis, head):
        shape = list(x.shape)
        grouped = x.reshape(shape[:axis] + [G, R, head] + shape[axis + 1 :])
        return np.ascontiguousarray(np.swapaxes(grouped, axis, axis + 1)).reshape(shape)

    qk = 2 * G * kd
    raw = {
        "ssm_a": tile(-np.exp(hf["linear_attn.A_log"]), 0, 1),
        "ssm_dt.bias": tile(hf["linear_attn.dt_bias"], 0, 1),
        "ssm_alpha.weight": tile(hf["linear_attn.in_proj_a.weight"], 0, 1),
        "attn_gate.weight": tile(hf["linear_attn.in_proj_z.weight"], 0, vd),
        "attn_qkv.weight": np.concatenate((hf["linear_attn.in_proj_qkv.weight"][:qk],
                                           tile(hf["linear_attn.in_proj_qkv.weight"][qk:], 0, vd))),
        "ssm_conv1d.weight": np.concatenate((hf["linear_attn.conv1d.weight"][:qk, 0],
                                             tile(hf["linear_attn.conv1d.weight"][qk:, 0], 0, vd))),
        "ssm_out.weight": tile(hf["linear_attn.out_proj.weight"], 1, vd),
        "ssm_norm.weight": hf["linear_attn.norm.weight"],
        "hc_attn_norm.weight": hf["attn_hyper_connection.hc_norm.weight"] + 1,
        "ffn_gate_inp_shexp.weight": hf["mlp.shared_expert_gate.weight"][0],
        "indexer.q_proj.weight": hf["self_attn.indexer.index_qk_proj.weight"][:8],
        "indexer.k_proj.weight": hf["self_attn.indexer.index_qk_proj.weight"][8:],
        "ple_norm_key.weight": hf["ple.norm_key.weight"] + 1,
    }
    tensors = [(f"blk.0.{k}", tuple(reversed(v.shape)), "F32", v.astype(np.float32).tobytes()) for k, v in raw.items()]
    meta = {"general.architecture": "qwen4exp", "qwen4exp.ssm.group_count": G, "qwen4exp.ssm.time_step_rank": G * R,
            "qwen4exp.ssm.state_size": kd, "qwen4exp.ssm.inner_size": G * R * vd, "qwen4exp.block_count": 1,
            "qwen4exp.ple.layers": [0], "qwen4exp.ple.layer_multipliers": [3, 5, 7],
            "qwen4exp.ple.head_vocab_sizes": [11, 13], "qwen4exp.ple.head_offsets": [0, 11]}
    _write_meta(tmp_path / "m.gguf", meta, tensors)
    ckpt = gguf.GGUFCheckpoint(tmp_path)
    p = "model.language_model.layers.0."
    for name, want in hf.items():
        np.testing.assert_allclose(ckpt.tensor(p + name).numpy(), want, rtol=1e-6, atol=1e-6, err_msg=name)
    assert ckpt.tensor(p + "ple.ple_embedding.ngram_heads_offsets").tolist() == [0, 11]
    np.testing.assert_allclose(ckpt.linear_part(p + "linear_attn.in_proj_qkv", rows=(2, 5)).numpy(),
                               hf["linear_attn.in_proj_qkv.weight"][2:5], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ckpt.linear_part(p + "linear_attn.out_proj", rows=(0, h), cols=(4, 20)).numpy(),
                               hf["linear_attn.out_proj.weight"][:, 4:20], rtol=1e-6, atol=1e-6)


def _q8_0(x: np.ndarray) -> np.ndarray:
    """Q8_0 blocks (uint8 [rows, k / 32 * 34]) of FP32 x [rows, k]."""
    rows, k = x.shape
    v = x.reshape(rows, k // 32, 32)
    d = np.abs(v).max(axis=2, keepdims=True) / 127.0
    q = np.round(v / np.where(d == 0, 1, d)).astype(np.int8)
    out = np.empty((rows, k // 32, 34), dtype=np.uint8)
    out[:, :, :2] = d.astype(np.float16).view(np.uint8).reshape(rows, k // 32, 2)
    out[:, :, 2:] = q.view(np.uint8)
    return out.reshape(rows, -1)


@pytest.mark.gpu
@pytest.mark.skipif(not GPU, reason="needs a CUDA GPU and the kernel library")
def test_dense_weights_stay_in_blocks(tmp_path):
    """A qwen35 (dense) GGUF model: its Q8_0 projections stay in their blocks on the GPU (gguf_part), with the value
    heads of the Gated DeltaNet input projection back in the checkpoint's order and tensor-parallel row and column
    ranges on block boundaries, and give the product of the dequantized weight."""
    from seventy.model.layers import Linear, Source

    rng = np.random.default_rng(3)
    G, R, kd, vd, h, inter = 2, 3, 32, 32, 64, 96
    qk = 2 * G * kd
    qkv = rng.standard_normal((qk + G * R * vd, h)).astype(np.float32)
    down = rng.standard_normal((h, inter)).astype(np.float32)

    def tile(x, head):
        grouped = x.reshape([G, R, head] + list(x.shape[1:]))
        return np.ascontiguousarray(np.swapaxes(grouped, 0, 1)).reshape(x.shape)

    raw = {"attn_qkv.weight": np.concatenate((qkv[:qk], tile(qkv[qk:], vd))), "ffn_down.weight": down}
    tensors = [(f"blk.0.{k}", tuple(reversed(v.shape)), "Q8_0", _q8_0(v).tobytes()) for k, v in raw.items()]
    meta = {"general.architecture": "qwen35", "qwen35.ssm.group_count": G, "qwen35.ssm.time_step_rank": G * R,
            "qwen35.ssm.state_size": kd, "qwen35.ssm.inner_size": G * R * vd, "qwen35.block_count": 1}
    _write_meta(tmp_path / "m.gguf", meta, tensors)
    ckpt = gguf.GGUFCheckpoint(tmp_path)
    p = "model.language_model.layers.0."
    x = torch.randn(3, h, dtype=torch.float16, device="cuda")
    for module, rows, cols, k in ((p + "linear_attn.in_proj_qkv", ((32, 96), (200, 260)), None, h),
                                  (p + "mlp.down_proj", None, (32, 96), 64)):
        lin = Linear(ckpt, [Source(module, rows)], torch.float16, "cuda", cols=cols)
        assert lin.gguf is not None
        want_w = torch.cat([ckpt.linear_part(module, rows=r, cols=cols) for r in rows or ((0, ckpt.out_rows(module)),)])
        xi = torch.randn(3, k, dtype=torch.float16, device="cuda")
        want = xi.float() @ want_w.cuda().float().T
        got = lin(xi)
        torch.testing.assert_close(got.float(), want, rtol=3e-2, atol=3e-2 * float(want.abs().max()))
        torch.testing.assert_close(lin.weight().float().cpu(), want_w.float(), rtol=1e-3, atol=1e-3)
    assert ckpt.gguf_part(p + "linear_attn.in_proj_qkv", cols=(0, 48)) is None


@pytest.mark.parametrize("where,padded", [("", False), ("MTP/", False), ("", True)])
def test_checkpoint_reads_a_separate_mtp_file(tmp_path, where, padded):
    """A separate MTP file (llama.cpp's nextn layer as the last block) in the folder, or in its MTP subfolder as in
    unsloth's repositories, gives the mtp.* tensors: eh_proj as fc_embedding and fc_hidden, the first hyper-connection
    products as their mix and injection rows, the norms without the + 1, the experts as GGUF blocks. has_mtp sees it;
    the main file is still the model. padded: the file stores each tensor with all 4 dimensions of ggml (as the MTP
    file of dealignai's Qwen4-35B-A3B-UNCENSORED-GGUF does); it reads the same."""
    from seventy.config import has_mtp

    rng = np.random.default_rng(2)
    h, rank, hc = 8, 4, 2
    main = [("blk.0.ssm_norm.weight", (4,), "F32", np.ones(4, np.float32).tobytes())]
    meta = {"general.architecture": "qwen4exp", "qwen4exp.ssm.group_count": 2, "qwen4exp.ssm.time_step_rank": 2,
            "qwen4exp.ssm.state_size": 4, "qwen4exp.ssm.inner_size": 8, "qwen4exp.block_count": 1}
    _write_meta(tmp_path / "m.gguf", meta, main)
    assert not has_mtp(tmp_path)
    eh = rng.standard_normal((h, 2 * h)).astype(np.float32)
    inject = rng.standard_normal((rank + hc, hc * h)).astype(np.float32)
    enorm = rng.standard_normal(h).astype(np.float32)
    q = rng.standard_normal((2 * h, h)).astype(np.float32)
    experts = random_blocks("Q8_0", 3 * h * 32 // 32, 3)
    raw = {"nextn.eh_proj.weight": (eh, "F32"), "hc_attn_down_inject.weight": (inject, "F32"),
           "nextn.enorm.weight": (enorm + 1, "F32"), "attn_q.weight": (q, "F32")}
    tensors = [(f"blk.1.{k}", tuple(reversed(v.shape)), t, v.tobytes()) for k, (v, t) in raw.items()]
    tensors.append(("blk.1.ffn_gate_exps.weight", (32, h, 3), "Q8_0", experts.tobytes()))
    tensors.append(("output.weight", (h, 4), "F32", np.zeros((4, h), np.float32).tobytes()))
    if padded:
        tensors = [(name, dims + (1,) * (4 - len(dims)), t, b) for name, dims, t, b in tensors]
    (tmp_path / where).mkdir(exist_ok=True)
    _write_meta(tmp_path / f"{where}mtp-m.gguf", {"general.architecture": "qwen4exp", "qwen4exp.block_count": 2,
                                                  "qwen4exp.nextn_predict_layers": 1, "qwen4exp.embedding_length": h,
                                                  "qwen4exp.hyper_connection.low_rank": rank}, tensors)
    assert has_mtp(tmp_path)
    ckpt = gguf.GGUFCheckpoint(tmp_path)
    assert "model.language_model.layers.0.linear_attn.norm.weight" in ckpt.names()
    got = {n: ckpt.tensor(n).numpy() for n in ckpt.names("mtp.")}
    np.testing.assert_array_equal(got["mtp.fc_embedding.weight"], eh[:, :h])
    np.testing.assert_array_equal(got["mtp.fc_hidden.weight"], eh[:, h:])
    np.testing.assert_array_equal(got["mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight"], inject[:rank])
    np.testing.assert_array_equal(got["mtp.layers.0.attn_hyper_connection.block_inject_weight.weight"], inject[rank:])
    np.testing.assert_allclose(got["mtp.pre_fc_norm_embedding.weight"], enorm, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(got["mtp.layers.0.self_attn.q_proj.weight"], q)
    assert ckpt.shape("mtp.fc_hidden.weight") == (h, h)
    assert ckpt.shape("mtp.pre_fc_norm_embedding.weight") == (h,)
    assert ckpt.out_rows("mtp.fc_hidden") == h
    np.testing.assert_array_equal(ckpt.rows("mtp.fc_embedding.weight", 2, 5).numpy(), eh[2:5, :h])
    assert ckpt.experts("mtp.layers.0.mlp.experts")["gate"].type == "Q8_0"
    assert not any(n.startswith("model.") and "lm_head" in n for n in ckpt.names("mtp."))


def test_the_estimate_counts_an_mtp_layer_inside_the_model_files_once(tmp_path):
    """When the model files hold llama.cpp's nextn block (nextn_predict_layers, as unsloth's Qwen4-35B-A3B GGUF
    builds do), gguf.GGUFCheckpoint loads it and leaves a separate MTP file unread: the qwen family counts that block
    (in memory.checkpoint_bytes, and as gguf_mtp_layer_bytes, which plans without the MTP drafter leave out) and the
    separate file as 0 (gguf_mtp_bytes). Hyper-connection weights count at two bytes a value (gguf_fp16_names:
    model.qwen4_exp.HyperConnection keeps them in FP16), Q8_0 ones (without SEVENTY_HC_Q8=0) as Q8_0P rows padded to 16
    bytes (gguf_fp16_keep: it keeps them in Q8_0), and expert rows of the planar types with their padding to 16 bytes
    (memory.gguf_stack_bytes). Without the block inside, the separate file counts."""
    from seventy import memory
    from seventy.families.qwen import FAMILY, HC_Q8

    h = 8
    q8 = lambda rows, seed: random_blocks("Q8_0", rows, seed).tobytes()
    meta = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 2, "qwen4exp.nextn_predict_layers": 1,
            "split.count": 2}
    _write_meta(tmp_path / "m-00001-of-00002.gguf", meta,
                [("blk.0.ssm_norm.weight", (4,), "F32", np.ones(4, np.float32).tobytes()),
                 ("blk.0.hc_attn_up.weight", (32, h), "Q8_0", q8(h, 1))])
    inside = [("blk.1.ffn_gate_exps.weight", (32, h, 3), "Q8_0", q8(3 * h, 2)),
              ("blk.1.hc_attn_up.weight", (32, h), "Q8_0", q8(h, 3))]
    _write_meta(tmp_path / "m-00002-of-00002.gguf", {"split.count": 2}, inside)
    separate = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 2, "qwen4exp.nextn_predict_layers": 1}
    _write_meta(tmp_path / "mtp-m.gguf", separate, [("blk.1.ffn_gate_exps.weight", (32, h, 3), "Q8_0", q8(3 * h, 4))])
    hc_bytes = h * 48 if HC_Q8 else 2 * 32 * h
    block = memory.gguf_stack_bytes("Q8_0", (32, h, 3)) + hc_bytes
    assert block == 3 * h * 48 + hc_bytes
    assert FAMILY.gguf_mtp_bytes(tmp_path) == 0 and FAMILY.gguf_mtp_layer_bytes(tmp_path) == block
    assert memory.checkpoint_bytes(tmp_path) == 4 * 2 + hc_bytes + block
    assert memory.gguf_gpu_bytes([("blk.0.hc_attn_up.weight", (32, h), "Q8_0")])[0] == h * 34
    hc = [("blk.0.hc_attn_up.weight", (256, h), "Q5_K"), ("blk.0.hc_attn_down_inject.weight", (8192, h), "Q8_0")]
    assert memory.gguf_gpu_bytes(hc, False, ("hc_",), fp16_keep=("Q8_0",))[0] == 2 * 256 * h + h * 8704
    assert memory.gguf_gpu_bytes(hc, False, ("hc_",))[0] == 2 * 256 * h + 2 * 8192 * h
    (tmp_path / "m-00002-of-00002.gguf").unlink()
    _write_meta(tmp_path / "m-00001-of-00002.gguf", {**meta, "split.count": 1, "qwen4exp.nextn_predict_layers": 0},
                [("blk.0.ssm_norm.weight", (4,), "F32", np.ones(4, np.float32).tobytes())] * 101)
    assert FAMILY.gguf_mtp_layer_bytes(tmp_path) == 0 and FAMILY.gguf_mtp_bytes(tmp_path) == 3 * h * 48


def test_a_drafter_file_beside_the_model_is_not_a_model_file(tmp_path):
    """llama.cpp's repositories keep a DSpark drafter file (architecture dflash, for example
    dspark-Inkling-2-Mini-Q8_0.gguf) beside the model files. In a model folder it is not a model file, also when its
    name sorts first, and its bytes do not count on the GPUs; the panel's variant list of a repository leaves it out
    (AtomicChat's Q8_0 variant is the model file only); --draft-model with a folder of such a file is refused with
    the reason."""
    from seventy import memory
    from seventy.panel import models

    meta = {"general.architecture": "qwen4exp", "qwen4exp.ssm.group_count": 2, "qwen4exp.ssm.time_step_rank": 2,
            "qwen4exp.ssm.state_size": 4, "qwen4exp.ssm.inner_size": 8, "qwen4exp.block_count": 1}
    _write_meta(tmp_path / "m.gguf", meta, [("blk.0.ssm_norm.weight", (4,), "F32", np.ones(4, np.float32).tobytes())])
    alone = memory.checkpoint_bytes(tmp_path)
    drafter = {"general.architecture": "dflash", "dflash.block_count": 1, "dflash.block_size": 7}
    _write_meta(tmp_path / "MiniCPM5-DSpark.gguf", drafter,
                [("blk.0.attn_q.weight", (64, 64), "F32", np.zeros((64, 64), np.float32).tobytes())])
    assert [f.name for f in gguf.model_files(tmp_path)[0]] == ["m.gguf"]
    assert gguf.model_files(tmp_path)[1] == []
    assert memory.checkpoint_bytes(tmp_path) == alone
    files = {"Inkling-2-Mini-Uncensored-Q8_0.gguf": 27_800_000_000, "dspark-Inkling-2-Mini-Q8_0.gguf": 500_000_000,
             "Inkling-2-Mini-Uncensored-AD-Q4_K.gguf": 16_500_000_000}
    assert models.gguf_variants(files, files) == {"Q8_0": ["Inkling-2-Mini-Uncensored-Q8_0.gguf"],
                                                  "Q4_K": ["Inkling-2-Mini-Uncensored-AD-Q4_K.gguf"]}
    draft = tmp_path / "draft"
    draft.mkdir()
    (tmp_path / "MiniCPM5-DSpark.gguf").rename(draft / "MiniCPM5-DSpark.gguf")
    reasons = memory.drafter_problems(None, draft)
    assert len(reasons) == 1 and "safetensors" in reasons[0]


def test_a_gguf_file_that_the_family_does_not_read_is_refused_before_loading(tmp_path):
    """With Inkling 2 Mini's config.json, a GGUF file of llama.cpp's inkling2 architecture without a looped core (not
    the early layout of Inkling 2 Mini, which seventy reads: test_inkling2_early_gguf.py) and a file of an
    architecture of another family: load_config (the engine's check before loading, the plan, the panel's folder
    check) refuses the folder with the reason, instead of a failure while the weights load."""
    from seventy.config import UnsupportedModel, load_config

    for arch, reason in (("inkling2", "inkling2 architecture without a looped core"),
                         ("qwen35", "'qwen35' is not one that seventy reads.*inkling2_loop")):
        folder = tmp_path / arch
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps({"architectures": ["Inkling2LoopForConditionalGeneration"],
                                                        "model_type": "inkling2_loop"}))
        write_gguf(folder / "Inkling-2-Mini-Q4_K_M.gguf", {"general.architecture": arch},
                   [("blk.0.attn_norm.weight", (4,), "F32", np.ones(4, np.float32).tobytes())])
        assert gguf.model_architecture(folder) == arch
        with pytest.raises(UnsupportedModel, match=reason):
            load_config(folder)


def test_checkpoint_reads_the_vision_projector_file(tmp_path):
    """A vision projector file (mmproj-*.gguf, llama.cpp's qwen3vl_merger) in the folder gives the model.visual.*
    tensors: the two frames of the patch embedding stacked on the time axis, the blocks and the merger under the
    checkpoint's names, the LayerNorm weights as stored (no + 1), and the model keeps its vision_config."""
    rng = np.random.default_rng(3)
    main = [("blk.0.ssm_norm.weight", (4,), "F32", np.ones(4, np.float32).tobytes())]
    meta = {"general.architecture": "qwen4exp", "qwen4exp.ssm.group_count": 2, "qwen4exp.ssm.time_step_rank": 2,
            "qwen4exp.ssm.state_size": 4, "qwen4exp.ssm.inner_size": 8, "qwen4exp.block_count": 1}
    _write_meta(tmp_path / "m.gguf", meta, main)
    t0, t1 = rng.standard_normal((8, 3, 4, 4)).astype(np.float32), rng.standard_normal((8, 3, 4, 4)).astype(np.float32)
    qkv, post = rng.standard_normal((24, 8)).astype(np.float32), rng.standard_normal(8).astype(np.float32)
    fc2 = rng.standard_normal((6, 32)).astype(np.float32)
    raw = {"v.patch_embd.weight": t0, "v.patch_embd.weight.1": t1, "v.blk.0.attn_qkv.weight": qkv,
           "v.post_ln.weight": post, "mm.2.weight": fc2}
    projector = {"general.architecture": "clip", "clip.projector_type": "qwen3vl_merger"}
    _write_meta(tmp_path / "mmproj-m-F16.gguf", projector,
                [(k, tuple(reversed(v.shape)), "F32", v.tobytes()) for k, v in raw.items()])
    assert [f.name for f in gguf.model_files(tmp_path)[0]] == ["m.gguf"]
    ckpt = gguf.GGUFCheckpoint(tmp_path)
    np.testing.assert_array_equal(ckpt.tensor("model.visual.patch_embed.proj.weight").numpy(), np.stack((t0, t1), 2))
    assert ckpt.shape("model.visual.patch_embed.proj.weight") == (8, 3, 2, 4, 4)
    np.testing.assert_array_equal(ckpt.tensor("model.visual.blocks.0.attn.qkv.weight").numpy(), qkv)
    np.testing.assert_array_equal(ckpt.tensor("model.visual.merger.norm.weight").numpy(), post)
    np.testing.assert_array_equal(ckpt.tensor("model.visual.merger.linear_fc2.weight").numpy(), fc2)


def test_gguf_folder_in_check_model_and_the_panel(tmp_path, capsys):
    """check-model and the panel's model check name a GGUF folder's weights GGUF (by bytes) and give no vision
    tower, though the Hugging Face config.json has a vision config and an NVFP4 quantization_config."""
    import argparse
    import json

    from test_config import nvfp4_quant, small_config

    from seventy.__main__ import cmd_check_model
    from seventy.panel import models

    raw = small_config()
    raw["text_config"].update(head_dim=256, linear_key_head_dim=128, linear_value_head_dim=128)
    raw["text_config"]["rope_parameters"]["mrope_section"] = [11, 11, 10]
    raw["quantization_config"] = nvfp4_quant()
    (tmp_path / "config.json").write_text(json.dumps(raw))
    (tmp_path / "tokenizer.json").write_text("{}")
    q = random_blocks("Q8_0", 4, 1)
    write_gguf(tmp_path / "m.gguf", {"general.architecture": "qwen4exp"},
               [("a.weight", (32, 4), "Q8_0", q.tobytes()),
                ("b.weight", (4,), "F32", np.zeros(4, np.float32).tobytes())])
    assert cmd_check_model(argparse.Namespace(path=str(tmp_path))) == 0
    out = capsys.readouterr().out
    assert "weights GGUF (most bytes in Q8_0, F32)" in out and "vision no" in out
    info = models.check(tmp_path)
    assert info.details["weights"] == "gguf" and info.details["vision"] is False


PROJECTOR_HEADER = {"general.architecture": "clip", "general.type": "mmproj", "clip.projector_type": "qwen3vl_merger"}
"""The header of a llama.cpp vision projector file (architecture, file type and projector type)."""


@pytest.mark.parametrize("name, projector", [
    ("mmproj-F16.gguf", True), ("mmproj-Qwen3.8-27B-bf16.gguf", True),
    ("Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf", True), ("mmproj-thinkingmachines.Inkling-2-Mini.f16.gguf", True),
    ("vision/MMPROJ_model_f16.gguf", True),
    ("RVN-Q4_K_M-vision.gguf", False), ("mtp-Q8_0.gguf", False), ("Model-Q4_K_M.gguf", False),
    ("mmprojector-Q8_0.gguf", False)])
def test_a_projector_file_is_known_by_the_word_mmproj_in_its_name(name, projector):
    """gguf.is_projector_name: the word mmproj (any case) is a part of the file name between separators, at its start
    (llama.cpp's mmproj-*.gguf) or after the model's name (Model-mmproj-BF16.gguf). A model file with vision in its
    name, an MTP file and a word that only starts with mmproj are not projector files."""
    assert gguf.is_projector_name(name) is projector


def _gguf_folder(path, model: str):
    """A GGUF folder that check-model and the panel accept: a config.json with a vision config, tokenizer.json and
    one Q8_0 model file of the given name."""
    import json

    from test_config import small_config

    raw = small_config()
    raw["text_config"].update(head_dim=256, linear_key_head_dim=128, linear_value_head_dim=128)
    raw["text_config"]["rope_parameters"]["mrope_section"] = [11, 11, 10]
    path.mkdir(exist_ok=True)
    (path / "config.json").write_text(json.dumps(raw))
    (path / "tokenizer.json").write_text("{}")
    write_gguf(path / model, {"general.architecture": "qwen4exp"},
               [("a.weight", (32, 4), "Q8_0", random_blocks("Q8_0", 4, 1).tobytes()),
                ("b.weight", (4,), "F32", np.zeros(4, np.float32).tobytes())])


def test_a_projector_named_after_the_model_is_not_a_second_model(tmp_path, capsys):
    """A GGUF folder with the model file and its vision projector file named after the model (Model-mmproj-BF16.gguf):
    the engine reads one model file with that projector as its vision tower, and check-model and the panel's folder
    check agree (vision yes, no refusal as two models). Without the projector the model has no vision tower."""
    import argparse

    from seventy.__main__ import cmd_check_model
    from seventy.panel import models

    _gguf_folder(tmp_path, "Model-Q2_0.gguf")
    write_gguf(tmp_path / "Model-mmproj-BF16.gguf", PROJECTOR_HEADER,
               [("v.post_ln.weight", (8,), "F32", np.ones(8, np.float32).tobytes())])
    assert [f.name for f in gguf.model_files(tmp_path)[0]] == ["Model-Q2_0.gguf"]
    assert gguf.vision_file(tmp_path).name == "Model-mmproj-BF16.gguf"
    assert cmd_check_model(argparse.Namespace(path=str(tmp_path))) == 0
    assert "vision yes" in capsys.readouterr().out
    info = models.check(tmp_path)
    assert not [r for r in info.reasons if "GGUF models" in r], info.reasons
    assert info.details["weights"] == "gguf" and info.details["vision"] is True


def test_a_model_file_with_mmproj_in_its_name_stays_a_model(tmp_path):
    """On local disk the header confirms the name: a model file whose name holds the word mmproj is a model file, not a
    projector (it is never dropped); beside a projector file it is the model, and beside a second model file the folder
    is refused as two models. A drafter folder with a projector named after the model holds drafters only."""
    from seventy.gguf_drafter import drafters_only

    _gguf_folder(tmp_path, "mmproj-Distill-Q8_0.gguf")
    assert [f.name for f in gguf.model_files(tmp_path)[0]] == ["mmproj-Distill-Q8_0.gguf"]
    assert gguf.vision_file(tmp_path) is None
    write_gguf(tmp_path / "mmproj-F16.gguf", PROJECTOR_HEADER,
               [("v.post_ln.weight", (8,), "F32", np.ones(8, np.float32).tobytes())])
    assert [f.name for f in gguf.model_files(tmp_path)[0]] == ["mmproj-Distill-Q8_0.gguf"]
    assert gguf.vision_file(tmp_path).name == "mmproj-F16.gguf"
    write_gguf(tmp_path / "Other-Q8_0.gguf", {"general.architecture": "qwen4exp"},
               [("b.weight", (4,), "F32", np.zeros(4, np.float32).tobytes())])
    with pytest.raises(ValueError, match=r"holds 2 GGUF models \(Other-Q8_0, mmproj-Distill-Q8_0\)"):
        gguf.model_files(tmp_path)
    drafter = tmp_path / "drafter"
    drafter.mkdir()
    write_gguf(drafter / "dspark-Model-Q8_0.gguf", {"general.architecture": "dflash"},
               [("b.weight", (4,), "F32", np.zeros(4, np.float32).tobytes())])
    write_gguf(drafter / "Model-mmproj-F16.gguf", PROJECTOR_HEADER,
               [("v.post_ln.weight", (8,), "F32", np.ones(8, np.float32).tobytes())])
    assert drafters_only(drafter)


def test_header_of_the_first_bytes_and_the_repository_accounting(tmp_path):
    """gguf.read_header reads the metadata and the tensor list from the first bytes of a file (TruncatedHeader when
    they are cut off); the panel groups a repository's files by variant and counts a variant's bytes like
    memory.gguf_gpu_bytes (experts as stored, the PLE table in host memory, F32 tensors at FP16)."""
    from seventy.panel import models

    q = random_blocks("Q8_0", 4 * 2, 1)
    write_gguf(tmp_path / "m.gguf", {"general.architecture": "qwen4exp"},
               [("blk.0.ffn_gate_exps.weight", (32, 4, 2), "Q8_0", q.tobytes()),
                ("per_layer_token_embd.weight", (32, 2), "Q8_0", q[:2].tobytes()),
                ("blk.0.attn_q.weight", (32, 4), "F32", np.zeros((4, 32), np.float32).tobytes())])
    raw = (tmp_path / "m.gguf").read_bytes()
    meta, tensors = gguf.read_header(raw)
    assert meta["general.architecture"] == "qwen4exp" and [t[0] for t in tensors][0] == "blk.0.ffn_gate_exps.weight"
    with pytest.raises(gguf.TruncatedHeader):
        gguf.read_header(raw[:40])
    arrays = tmp_path / "arrays.gguf"
    head = struct.pack("<4sIQQ", b"GGUF", 3, 0, 1) + _string("scores") + struct.pack("<IIQ", 9, 6, 1000)
    arrays.write_bytes(head + np.zeros(1000, np.float32).tobytes())
    for cut in (len(head) + 8, len(head) + 3999):
        with pytest.raises(gguf.TruncatedHeader):
            gguf.read_header(arrays.read_bytes()[:cut])
    assert gguf.read_header(arrays.read_bytes())[0]["scores"].shape == (1000,)
    gpu, host, unknown = models._gguf_gpu_bytes(tensors)
    assert gpu == 8 * 48 + 2 * 32 * 4 and host == 2 * 34 and unknown == []
    files = ["IQ3_XXS/M-IQ3_XXS-00001-of-00002.gguf", "IQ3_XXS/M-IQ3_XXS-00002-of-00002.gguf", "M-Q8_0.gguf",
             "mtp-M-Q8_0.gguf", "mmproj-M-BF16.gguf", "dflash-M-Q4_0.gguf", "imatrix_M.gguf", "README.md"]
    assert models.gguf_variants(files) == {"IQ3_XXS": files[:2], "Q8_0": ["M-Q8_0.gguf"]}


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["ROW_E4M3", "ROW_BF16"])
def test_gather_of_plain_rows(kind):
    """gguf_gather on rows of plain FP8 E4M3 or BF16 values (the n-gram tables of fine-grained FP8 and BF16
    checkpoints) gives the values that PyTorch's own conversion gives (FP8 NaN codes included)."""
    from seventy.ops import kernels

    g = torch.Generator().manual_seed(4)
    rows, dim, heads = 300, 128, 3
    if kind == "ROW_E4M3":
        raw = torch.randint(0, 256, (rows, dim), generator=g, dtype=torch.uint8)
        raw[10:12] = torch.arange(256, dtype=torch.uint8).reshape(2, dim)
        values = raw.view(torch.float8_e4m3fn).float()
    else:
        values = torch.randn(rows, dim, generator=g).bfloat16()
        raw = values.view(torch.uint8).reshape(rows, 2 * dim)
        values = values.float()
    ids = torch.randint(10, rows, (5, heads + 2), generator=g, dtype=torch.int64)
    ids[0, 1:3] = torch.tensor([20, 21])
    out = kernels.gguf_gather(ids.cuda(), 1, 1 + heads, raw.cuda(), 10, dim, kind)
    want = values[ids[:, 1 : 1 + heads] - 10].reshape(5, heads * dim)
    torch.testing.assert_close(out.float().cpu(), want.half().float(), rtol=0, atol=0, equal_nan=True)


@pytest.mark.gpu
@pytest.mark.parametrize("rows", [1, 5, 40])
def test_dense_weights_as_q8_0_blocks(tmp_path, monkeypatch, rows):
    """With DENSE_Q8 (--dense-q8), a dense BF16 projection loads as Q8_0 blocks (d = max |w| / 127 per 32 values,
    FP16): its products equal those of the dequantized blocks (decode rows on the Q8_0 kernel, prefill rows through
    the dequantized weight), within 2 % of the original weight's."""
    from safetensors.torch import save_file

    from seventy.checkpoint import Checkpoint
    from seventy.model import layers

    g = torch.Generator().manual_seed(rows)
    w = (torch.randn(96, 256, generator=g) * 0.05).bfloat16()
    save_file({"p.weight": w}, str(tmp_path / "model.safetensors"))
    monkeypatch.setattr(layers, "DENSE_Q8", True)
    with Checkpoint(tmp_path) as ckpt:
        lin = layers.Linear(ckpt, [layers.Source("p")], torch.float16, "cuda")
    assert lin.dense is None and lin.gguf[0][1] == "Q8_0T"
    blocks = w.float().view(96, 8, 32)
    d = (blocks.abs().amax(-1, keepdim=True) / 127).half().float()
    q = (blocks / (blocks.abs().amax(-1, keepdim=True) / 127)).round().clamp(-127, 127)
    wq = (q * d).view(96, 256)
    x = torch.randn(rows, 256, generator=g).half()
    got = lin(x.cuda()).float().cpu()
    torch.testing.assert_close(got, x.float() @ wq.T, rtol=2e-3, atol=2e-3)
    want = x.float() @ w.float().T
    assert (got - want).norm() / want.norm() < 0.02


def test_remote_check_reads_no_header_before_a_variant_is_chosen(tmp_path, monkeypatch):
    """check_gguf_remote with no variant chosen lists the variants from the file names and sizes and reads no file
    (a caching mirror turns each range read into a full download); with only (the variant that the user downloads)
    it reads the headers of that variant's shards alone (later shards in smaller steps) and tells its progress."""
    import io

    import huggingface_hub

    from seventy.panel import models

    q = random_blocks("Q8_0", 4 * 2, 1)
    files = {}
    for v in ("Q8_0", "Q4_K_M"):
        for i in (1, 2):
            path = tmp_path / f"{v}-{i}.gguf"
            write_gguf(path, {"general.architecture": "qwen4exp"},
                       [(f"blk.{i}.ffn_gate_exps.weight", (32, 4, 2), "Q8_0", q.tobytes())])
            files[f"{v}/M-{v}-0000{i}-of-00002.gguf"] = path.read_bytes()
    reads = []

    class Fs:
        def read_text(self, path):
            raise FileNotFoundError(path)

        def open(self, path, mode="rb", block_size=0):
            class F(io.BytesIO):
                def read(self, n=-1):
                    reads.append((path, n))
                    return super().read(n)
            return F(files[path.split("/", 2)[2]])

    monkeypatch.setattr(huggingface_hub, "HfFileSystem", lambda **kw: Fs())
    info = type("I", (), {"card_data": None})()
    sizes = {k: len(v) for k, v in files.items()}
    steps = []
    listed = models.check_gguf_remote("o/m", info, sizes, None, None, None, tell=lambda *a: steps.append(a))
    assert reads == [] and {v["name"] for v in listed.details["variants"]} == {"Q8_0", "Q4_K_M"}
    assert all("gpu_bytes" not in v and not v["reasons"] for v in listed.details["variants"])
    one = models.check_gguf_remote("o/m", info, sizes, None, None, None, tell=lambda *a: steps.append(a),
                                   only="Q4_K_M")
    by = {v["name"]: v for v in one.details["variants"]}
    assert by["Q4_K_M"]["arch"] == "qwen4exp" and by["Q4_K_M"]["gpu_bytes"] > 0 and "gpu_bytes" not in by["Q8_0"]
    assert reads and all("Q4_K_M" in p for p, _ in reads) and steps[-1][1:] == (2, 2)
    assert {n for p, n in reads if "-00002-of" in p} == {1 << 20}
    assert {n for p, n in reads if "-00001-of" in p} == {4 << 20}
