"""MXFP4 experts with a row that has no NVFP4 form (a group with values more than 17 exponents below its row's
largest; Mistral 5 Nano has one such expert): the latent MoE layer keeps the layer's experts in their MXFP4 blocks,
so every weight is the stored one. No group becomes zero. CPU: the weights and the FP32 reference of the layer."""

import pytest
import torch

from seventy import mxfp4
from seventy.model import latent_moe as lm
from seventy.ops import kernels_available
from seventy.parallel import Parallel

from test_latent_moe_layer import SPEC, DictCheckpoint, _inputs, random_layer

WIDE = (5, "w2", 7, 2)
"""(expert, projection, row, group) of the wide row of wide_layer."""


def wide_layer(seed: int, zeros: bool = False) -> dict:
    """random_layer with one group of expert 5's w2 at 2^-40 of its row (values 1.0 and 1.5 times the scale, or
    zeros)."""
    t = random_layer(SPEC, seed)
    e, proj, row, group = WIDE
    scales = t[f"layers.0.experts.{e}.{proj}.weight_scale"]
    scales[row, group] = int(scales[row].max()) - 40
    t[f"layers.0.experts.{e}.{proj}.weight"][row, 16 * group : 16 * group + 16] = 0x80 if zeros else 0x32
    return t


def stored(t: dict, e: int, proj: str) -> torch.Tensor:
    """The FP32 values of expert e's projection as the checkpoint stores them."""
    return mxfp4.dequantize(mxfp4.Mxfp4Weight(t[f"layers.0.experts.{e}.{proj}.weight"],
                                              t[f"layers.0.experts.{e}.{proj}.weight_scale"]))


@pytest.mark.parametrize("size, rank", [(1, 0), (2, 0), (2, 1)])
def test_a_layer_with_a_wide_row_keeps_every_stored_weight(size, rank):
    t = wide_layer(11)
    e, proj, row, group = WIDE
    assert float(stored(t, e, proj)[row, 32 * group : 32 * group + 32].abs().min()) > 0.0
    layer = lm.LatentMoE(SPEC, DictCheckpoint(t), "layers.0", Parallel(rank, size), "cpu")
    holds = layer.e0 <= e < layer.e1
    assert layer.mxfp4_blocks == holds and (layer.gguf is not None) == holds
    if holds:
        assert {kind for _, kind, _ in layer.gguf.values()} == {"MXFP4"}
    for local in range(layer.e1 - layer.e0):
        w1, w2 = layer._dense_expert(local)
        assert torch.equal(w1, stored(t, layer.e0 + local, "w1")), local
        assert torch.equal(w2, stored(t, layer.e0 + local, "w2")), local


@pytest.mark.parametrize("tokens", [1, 9])
def test_the_layer_output_is_the_reference_of_the_stored_weights(tokens):
    t = wide_layer(12)
    layer = lm.LatentMoE(SPEC, DictCheckpoint(t), "layers.0", Parallel(), "cpu")
    r, f = _inputs(tokens, 5)
    ref = lm.reference(SPEC, lambda n: t[f"layers.0.{n}"], r, f, shared_fp8=False)
    got = layer._reference(r, f)
    assert layer.mxfp4_blocks and float((got - ref).abs().max()) <= 1e-5 * float(ref.abs().max())


def test_layers_whose_rows_fit_stay_nvfp4_stacks():
    """Rows within the window, and a wide group that holds only zeros: the NVFP4 stacks, with the stored values."""
    for t in (random_layer(SPEC, 13), wide_layer(13, zeros=True)):
        layer = lm.LatentMoE(SPEC, DictCheckpoint(t), "layers.0", Parallel(), "cpu")
        assert not layer.mxfp4_blocks and layer.gguf is None
        for e in range(SPEC.experts):
            w1, w2 = layer._dense_expert(e)
            assert torch.equal(w1, stored(t, e, "w1")) and torch.equal(w2, stored(t, e, "w2")), e


def test_block_experts_are_the_stored_codes_and_scales():
    t = wide_layer(14)
    rows, kind, k = lm.mxfp4_block_experts(DictCheckpoint(t), "layers.0", "w2", 4, 7)
    assert kind == "MXFP4" and k == SPEC.expert_hidden and rows.shape == (3, SPEC.latent, k // 32 * 17)
    back = mxfp4.from_ggml(torch.from_numpy(rows))
    for i, e in enumerate(range(4, 7)):
        assert torch.equal(back.packed[i], t[f"layers.0.experts.{e}.w2.weight"])
        assert torch.equal(back.scales[i], t[f"layers.0.experts.{e}.w2.weight_scale"])


gpu = [pytest.mark.gpu, pytest.mark.skipif(not (torch.cuda.is_available() and kernels_available()),
                                           reason="needs a CUDA GPU and the kernel library")]


@pytest.mark.parametrize("tokens", [pytest.param(t, marks=gpu) for t in (1, 7, 64, 200)])
@pytest.mark.parametrize("offload", [0.0, 0.5])
def test_the_gpu_layer_runs_the_wide_layer_on_its_mxfp4_blocks(tokens, offload):
    """Decode and prompt steps on the GPU, also with experts in host memory: the layer keeps MXFP4 blocks on the
    exact GGUF expert kernels and gives the reference of the stored weights; a layer whose rows fit gives it on the
    NVFP4 stacks."""
    r, f = _inputs(tokens, tokens)
    for t, blocks in ((wide_layer(15), True), (random_layer(SPEC, 15), False)):
        layer = lm.LatentMoE(SPEC, DictCheckpoint(t), "layers.0", Parallel(), "cuda", fp8_shared=False,
                             offload=offload)
        assert layer.mxfp4_blocks == blocks and (layer.gguf is not None) == blocks
        if blocks:
            assert {kind for _, kind, _ in layer.gguf.values()} == {"MXFP4"} and layer.gguf_exact
        got = layer(r.cuda(), f.cuda())
        ref = lm.reference(SPEC, lambda n: t[f"layers.0.{n}"], r, f, shared_fp8=False)
        err = (got.float().cpu() - ref).abs().max().item()
        assert torch.isfinite(got).all() and err <= 3e-3 * ref.abs().max().item(), (blocks, err)
