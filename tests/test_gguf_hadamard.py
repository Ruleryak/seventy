"""GGUF weights that hold a Hadamard rotation (prism.hadamard, as llama.cpp reads it): a stored weight W_f = W D H holds
the weight W (W x = W_f (H (D x))), the latent token table row z holds the embedding row D (H z); H is the normalized
Sylvester-Walsh-Hadamard matrix on runs of block values, D the signs of the input width. The references here build H
from its definition (entry (r, c) = (-1)^popcount(r & c) / sqrt(block)), not from seventy's transform:

- the block transform (kernels.hadamard_rows, on the CPU and on the GPU, signs before and after; gguf.walsh_hadamard);
- the checkpoint gives the weights W and the embedding rows (dense and reference paths), the Gated DeltaNet output
  projection in the checkpoint's order with and without gdn_v_grouped;
- on the GPU the weights stay in their blocks and the Linear rotates its input: products of 1 to 200 rows, a fused
  projection of rotated blocks and plain F32 rows, the output head, the embedding rows after the gather;
- the metadata that seventy refuses, the names that a header read without strings keeps, and 1 GPU only."""

import functools

import numpy as np
import pytest
import torch

from seventy import gguf
from seventy.ops import kernels_available

from test_gguf import _write_meta, random_blocks

GPU = torch.cuda.is_available() and kernels_available()
PREFIX = "model.language_model.layers.0."
G, R, KD, VD, HID, INTER, VOCAB, BLOCK = 2, 2, 64, 64, 512, 768, 320, 256
"""Key groups, value heads per group, key and value head size, hidden size, MLP size, vocabulary, Hadamard block."""


@functools.lru_cache(maxsize=4)
def hadamard_matrix(block: int) -> np.ndarray:
    """H by its definition (FP64): the parity of popcount(r & c) by folding the bits of r & c with XOR."""
    r = np.arange(block, dtype=np.int64)
    p = r[:, None] & r[None, :]
    for shift in (16, 8, 4, 2, 1):
        p ^= p >> shift
    return np.where(p & 1, -1.0, 1.0) / np.sqrt(block)


def by_blocks(x: np.ndarray, block: int) -> np.ndarray:
    """x [..., width] times H on each run of block values (FP64)."""
    h = hadamard_matrix(block)
    shape = x.shape
    return (x.reshape(-1, block).astype(np.float64) @ h).reshape(shape)


def untile(x: np.ndarray, axis: int, head: int) -> np.ndarray:
    """llama.cpp's tile-major value heads (head r of key group g at r * G + g) in the grouped order, along axis."""
    shape = list(x.shape)
    tiled = shape[:axis] + [R, G, head] + shape[axis + 1 :]
    return np.swapaxes(x.reshape(tiled), axis, axis + 1).reshape(shape)


def tile_cols(x: np.ndarray) -> np.ndarray:
    """Columns of value heads [.., R * G * VD] in the grouped order as llama.cpp's tile-major order."""
    t = x.shape[0]
    return x.reshape(t, G, R, VD).swapaxes(1, 2).reshape(t, -1)


def rotated_model(path, grouped: bool = True, extra: dict | None = None):
    """A qwen35 GGUF folder of one Gated DeltaNet layer with a Hadamard rotation (block 256, explicit signs): rotated
    Q8_0 weights attn_qkv, attn_gate, ssm_out, ffn_down and output, plain F32 ssm_beta and ssm_alpha, the latent table
    token_embd. Returns (folder, the stored FP32 values by name, the signs by width)."""
    rng = np.random.default_rng(5)
    v = R * G * VD
    widths = {HID: rng.choice([-1, 1], HID), INTER: rng.choice([-1, 1], INTER), v: rng.choice([-1, 1], v)}
    shapes = {"blk.0.attn_qkv.weight": (2 * G * KD + G * R * VD, HID), "blk.0.attn_gate.weight": (G * R * VD, HID),
              "blk.0.ssm_out.weight": (HID, G * R * VD), "blk.0.ffn_down.weight": (HID, INTER),
              "output.weight": (VOCAB, HID), "token_embd.weight": (VOCAB, HID)}
    tensors, stored = [], {}
    for i, (name, (rows, k)) in enumerate(shapes.items()):
        data = random_blocks("Q8_0", rows * (k // 32), 40 + i).reshape(rows, -1)
        stored[name] = gguf.dequantize(data, "Q8_0").reshape(rows, k)
        tensors.append((name, (k, rows), "Q8_0", data.tobytes()))
    for i, name in enumerate(("blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight")):
        values = (rng.standard_normal((G * R, HID)) * 0.02).astype(np.float32)
        stored[name] = values
        tensors.append((name, (HID, G * R), "F32", values.tobytes()))
    meta = {"general.architecture": "qwen35", "qwen35.ssm.group_count": G, "qwen35.ssm.time_step_rank": G * R,
            "qwen35.ssm.state_size": KD, "qwen35.ssm.inner_size": G * R * VD, "qwen35.block_count": 1,
            "qwen35.embedding_length": HID, "prism.hadamard.version": 1, "prism.hadamard.block_size": BLOCK,
            "prism.hadamard.transform": "normalized-sylvester-walsh-hadamard",
            "prism.hadamard.axis": "input-last-dimension", "prism.hadamard.sign_mode": "explicit",
            "prism.hadamard.sign_widths": list(widths), "prism.hadamard.sign_values":
                [int(v) for w in widths.values() for v in w],
            "prism.hadamard.weight_names": ["blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_out.weight",
                                            "blk.0.ffn_down.weight", "output.weight"],
            "prism.hadamard.inverse_weight_names": ["token_embd.weight"], "prism.hadamard.gdn_v_grouped": int(grouped)}
    meta.update(extra or {})
    path.mkdir(exist_ok=True)
    _write_meta(path / "m.gguf", meta, tensors)
    return path, stored, {w: s.astype(np.float64) for w, s in widths.items()}


def primal(stored: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """W of a stored rotated weight W_f = W D H (rows times H, then the signs), FP64."""
    return by_blocks(stored, BLOCK) * signs


@pytest.mark.parametrize("block", [4, 256])
@pytest.mark.parametrize("after", [False, True])
def test_the_block_transform_is_the_hadamard_matrix(block, after):
    """gguf.walsh_hadamard and kernels.hadamard_rows on the CPU (PyTorch, FP32) equal H by its definition: H (s x),
    or with after s (H x); H H = I."""
    from seventy.ops import kernels

    rng = np.random.default_rng(block)
    x = rng.standard_normal((3, 2 * block))
    s = rng.choice([-1.0, 1.0], 2 * block)
    want = by_blocks(x, block) * s if after else by_blocks(x * s, block)
    got = kernels.hadamard_rows(torch.from_numpy(x).float(), block, torch.from_numpy(s).float(), after=after).numpy()
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-5)
    np.testing.assert_allclose(gguf.walsh_hadamard(x, block), by_blocks(x, block), rtol=0, atol=1e-5)
    np.testing.assert_allclose(gguf.walsh_hadamard(gguf.walsh_hadamard(x, block), block), x, rtol=0, atol=1e-5)


@pytest.mark.parametrize("grouped", [True, False])
def test_the_checkpoint_gives_the_weights_without_their_rotation(tmp_path, grouped, monkeypatch):
    """The checkpoint's tensors of a file with a Hadamard rotation are the weights W of the stored W_f = W D H (the
    dense and reference paths read them so) and the embedding rows D (H z) of the latent table; the Gated DeltaNet
    output projection's input columns are in the checkpoint's grouped order with and without gdn_v_grouped (without
    it, the rotation read llama.cpp's tile-major order); the plain F32 rows stay as stored. FP32 sums: 1e-5 on values
    up to about 5 (relative 1e-5 on the products). The FP32 path on the CPU: with a GPU, rows() dequantizes in FP16
    on the GPU."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    path, stored, signs = rotated_model(tmp_path, grouped)
    ckpt = gguf.GGUFCheckpoint(path)
    p = "model.language_model."
    down = ckpt.tensor(PREFIX + "mlp.down_proj.weight").double().numpy()
    np.testing.assert_allclose(down, primal(stored["blk.0.ffn_down.weight"], signs[INTER]), rtol=0, atol=1e-5)
    head = ckpt.tensor("lm_head.weight").double().numpy()
    np.testing.assert_allclose(head, primal(stored["output.weight"], signs[HID]), rtol=0, atol=1e-5)
    rows = ckpt.rows(p + "embed_tokens.weight", 10, 20).double().numpy()
    np.testing.assert_allclose(rows, by_blocks(stored["token_embd.weight"][10:20], BLOCK) * signs[HID], rtol=0,
                               atol=1e-5)
    z = ckpt.tensor(PREFIX + "linear_attn.in_proj_z.weight").double().numpy()
    np.testing.assert_allclose(z, untile(primal(stored["blk.0.attn_gate.weight"], signs[HID]), 0, VD), rtol=0,
                               atol=1e-5)
    out = ckpt.tensor(PREFIX + "linear_attn.out_proj.weight").double().numpy()
    x = np.random.default_rng(1).standard_normal((3, G * R * VD))
    w = primal(stored["blk.0.ssm_out.weight"], signs[G * R * VD])
    want = x @ w.T if grouped else tile_cols(x) @ w.T
    np.testing.assert_allclose(x @ out.T, want, rtol=1e-5, atol=1e-5)
    b = ckpt.tensor(PREFIX + "linear_attn.in_proj_b.weight").numpy()
    np.testing.assert_array_equal(b, untile(stored["blk.0.ssm_beta.weight"], 0, 1))
    assert ckpt.rotation(PREFIX + "linear_attn.in_proj_b") is None
    assert ckpt.rotation(PREFIX + "linear_attn.out_proj").grouped is grouped


def test_the_metadata_that_seventy_refuses(tmp_path):
    """gguf.hadamard_problem (the engine's check before loading and the panel's Hub check): a file without the
    rotation and the rotation that seventy reads pass; version 2 (tied output), another transform, axis or sign mode,
    a block that is not a power of two, signs that do not add up, rotated routed experts and another architecture are
    refused with the reason. A header read without strings (the Hub check) keeps the rotated weights' names."""
    path, _, _ = rotated_model(tmp_path)
    head = (path / "m.gguf").read_bytes()
    meta, _ = gguf.read_header(head, strings=False)
    assert len(meta["prism.hadamard.weight_names"]) == 5
    assert gguf.hadamard_problem(meta) is None
    assert gguf.hadamard_problem({"general.architecture": "qwen35"}) is None
    for change, reason in ((("version", 2), "version 2"), (("transform", "dct"), "transform"),
                           (("axis", "output"), "axis"), (("sign_mode", "random"), "sign_mode"),
                           (("block_size", 300), "power of two"), (("sign_values", [1, -1]), "sign_values"),
                           (("weight_names", ["blk.0.ffn_down_exps.weight"]), "ffn_down_exps"),
                           (("inverse_weight_names", ["output.weight"]), "inverse_weight_names")):
        bad = dict(meta, **{f"prism.hadamard.{change[0]}": change[1]})
        assert reason in (gguf.hadamard_problem(bad) or ""), change
    assert "inkling2" in gguf.hadamard_problem(dict(meta, **{"general.architecture": "inkling2"}))


def test_a_model_with_a_hadamard_rotation_runs_on_one_gpu(tmp_path):
    """memory.split_problems: a GGUF folder whose weights hold a Hadamard rotation splits over no other GPU count than
    1 (the rotated input of a row-parallel projection does not split), with the reason; the same model without the
    rotation splits."""
    import json

    from test_config import small_config

    from seventy import memory
    from seventy.config import load_config

    path, _, _ = rotated_model(tmp_path / "m")
    raw = small_config()
    raw["text_config"].update(head_dim=256, linear_key_head_dim=128, linear_value_head_dim=128)
    raw["text_config"]["rope_parameters"]["mrope_section"] = [11, 11, 10]
    (path / "config.json").write_text(json.dumps(raw))
    (path / "tokenizer.json").write_text("{}")
    cfg = load_config(path)
    assert memory.split_problems(cfg, 1) == []
    assert memory.split_problems(cfg, 2) == [memory.HADAMARD_ONE_GPU]


@pytest.mark.gpu
@pytest.mark.skipif(not GPU, reason="needs a CUDA GPU and the kernel library")
@pytest.mark.parametrize("block, width", [(256, 768), (1024, 5120), (1024, 6144), (1024, 17408), (8192, 8192)])
@pytest.mark.parametrize("after", [False, True])
def test_the_gpu_block_transform(block, width, after):
    """seventy_hadamard_rows (FP16 rows, FP32 sums) against H by its definition for 1 to 33 rows, signs before and
    after and none, the output NaN-filled first; in place gives the same values."""
    from seventy.ops import kernels

    rng = np.random.default_rng(width + block)
    signs = rng.choice([-1.0, 1.0], width)
    for rows in (1, 5, 33):
        x = (rng.standard_normal((rows, width)) * 2).astype(np.float16)
        for s in (signs, None):
            ref = x.astype(np.float64)
            want = by_blocks(ref * (s if s is not None and not after else 1), block)
            want = want * (s if s is not None and after else 1)
            st = None if s is None else torch.from_numpy(s).half().cuda()
            xd = torch.from_numpy(x).cuda()
            out = torch.full_like(xd, float("nan"))
            kernels.hadamard_rows(xd, block, st, after=after, out=out)
            np.testing.assert_allclose(out.float().cpu().numpy(), want, rtol=2e-3, atol=2e-3)
            kernels.hadamard_rows(xd, block, st, after=after, out=xd)
            assert torch.equal(xd, out)


@pytest.mark.gpu
@pytest.mark.skipif(not GPU, reason="needs a CUDA GPU and the kernel library")
@pytest.mark.parametrize("grouped", [True, False])
def test_rotated_blocks_on_the_gpu_give_the_products_of_the_weights(tmp_path, grouped):
    """On the GPU the rotated weights stay in their GGUF blocks (no FP16 part) and the Linear rotates its input: the
    products of 1 to 200 rows equal x W^T of the checkpoint's weights (the MLP down projection, the Gated DeltaNet input
    projection that fuses rotated blocks with plain F32 rows, the output projection with its input in the order that
    the layer gives it, the output head); the embedding rows after the gather and the inverse rotation equal D (H z)
    of the latent rows z by the definition, and so do the checkpoint's rows (on the GPU: FP16 rows of the GPU
    decoder)."""
    from seventy.model.layers import HadamardInput, Linear, Source
    from seventy.model.qwen3_5 import gguf_head, load_embedding
    from seventy.ops import kernels

    path, stored, signs = rotated_model(tmp_path, grouped)
    ckpt = gguf.GGUFCheckpoint(path)
    p = "model.language_model."
    a = PREFIX + "linear_attn."

    def check(lin, names, tiled=False, logits=False):
        w = torch.cat([ckpt.tensor(n + ".weight") for n in names]).double()
        assert lin.gguf is not None and lin.rot_input is not None
        for m in (1, 8, 40, 200):
            x = (torch.randn(m, w.shape[1], generator=torch.Generator().manual_seed(m)) * 0.5).half()
            want = x.double() @ w.T
            xin = torch.from_numpy(tile_cols(x.numpy())) if tiled else x
            got = (lin.gguf_logits(xin.cuda()) if logits else lin(xin.cuda())).double().cpu()
            err = float((got - want).norm() / want.norm())
            assert err < 2e-3, f"{names} {m} rows: relative error {err:.2e}"

    down = Linear(ckpt, [Source(PREFIX + "mlp.down_proj")], torch.float16, "cuda")
    assert all(kind != "F16" for _, kind, _ in down.gguf)
    check(down, [PREFIX + "mlp.down_proj"])
    parts = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
    check(Linear(ckpt, [Source(a + n) for n in parts], torch.float16, "cuda"), [a + n for n in parts])
    out = Linear(ckpt, [Source(a + "out_proj")], torch.float16, "cuda")
    assert out.rot_input.grouped is grouped
    check(out, [a + "out_proj"], tiled=not grouped)
    check(gguf_head(ckpt, "lm_head", 0, VOCAB, torch.float16, "cuda"), ["lm_head"], logits=True)
    _, (rows, kind, dim) = load_embedding(ckpt, p + "embed_tokens", 0, VOCAB, torch.float16, "cuda")
    ids = torch.tensor([0, 7, 319, 7], device="cuda")
    got = HadamardInput(ckpt.embedding_rotation(), "cuda", after=True)(
        kernels.gguf_gather(ids.reshape(-1, 1), 0, 1, rows, 0, dim, kind)).double().cpu()
    want = torch.from_numpy(by_blocks(stored["token_embd.weight"], BLOCK) * signs[HID])[ids.cpu()]
    assert float((got - want).norm() / want.norm()) < 2e-3
    rows = ckpt.rows(p + "embed_tokens.weight", 0, VOCAB)[ids].double().cpu()
    assert float((rows - want).norm() / want.norm()) < 2e-3
