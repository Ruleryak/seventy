"""The expert products of an Inkling 2 prompt step on the GPU (seventy/model/moe.py, Inkling2MoE._large): the gate and
up rows, their copy in [gate | up] order and the FP32 down rows share one buffer (Inkling2MoE._prompt_rows). The step
then holds the larger of the two stages, not their sum, and its output keeps the bits of separate tensors."""

import pytest
import torch

from seventy.model import moe
from seventy.ops import kernels, kernels_available
from test_expert_disk_families_gpu import (INK_EXPERTS, INK_NV_HIDDEN, INK_PREFIX, INK_TOP_K, INK_WIDTH,
                                           _InklingNvfp4FileCheckpoint)

pytestmark = pytest.mark.gpu
if not (torch.cuda.is_available() and kernels_available()):
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and the kernel library")]

TOKENS = 2048
"""Tokens of the prompt step: 8,192 pairs, so that the gate and up rows (8 MiB) are far above the plan's tensors."""


def _layer(tmp_path, monkeypatch) -> moe.Inkling2MoE:
    from types import SimpleNamespace

    cfg = SimpleNamespace(experts_per_token=INK_TOP_K, num_experts=INK_EXPERTS, route_scale=8.0, gate_softcap=4.0,
                          up_softcap=25.0, moe_intermediate_size=INK_WIDTH)
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.0)
    layer = moe.Inkling2MoE(cfg, _InklingNvfp4FileCheckpoint(47, tmp_path), INK_PREFIX, torch.float16, "cuda", False)
    assert layer.interleaved and not layer.gguf and not layer.gguf_scale
    return layer


def _separate(layer: moe.Inkling2MoE, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """The products of _large with a tensor of their own for each stage (the gate and up rows, the activation's
    [gate | up] copy, the down rows), as before _prompt_rows."""
    k = layer.top_k
    ids = ids.reshape(-1).int()
    plan, rows, local = kernels.moe_plan_large(ids, layer.e0, layer.e1, 64)
    m = max(1, int(local))
    h = torch.empty(m, layer._rows("gate_up"), dtype=torch.float16, device=x.device)
    layer._project("gate_up", x, k, plan, 64, h, compact=2, ptrs=None)
    a = layer.activation(h)
    y = torch.empty(m, x.shape[1], dtype=torch.float32, device=x.device)
    layer._project("down", a, 1, plan, 64, y, pair_weight=weights.reshape(-1).float(), compact=3, ptrs=None)
    return kernels.moe_finish(y, ids, k, layer.e0, layer.e1, None, None, rows=rows)


def _inputs(layer: moe.Inkling2MoE, seed: int) -> tuple:
    x = (torch.randn(TOKENS, INK_NV_HIDDEN, generator=torch.Generator().manual_seed(seed)) * 0.1).half().cuda()
    ids, weights = layer.route(x)
    return x, ids, weights


def test_a_prompt_step_holds_the_larger_stage_of_its_expert_products(tmp_path, monkeypatch):
    """The step's memory above its inputs is at most the larger of the gate and up rows with their [gate | up] copy
    and the down rows, plus the activation, the output and 64 bytes per pair for the plan (order, rows, weights)."""
    layer = _layer(tmp_path, monkeypatch)
    x, ids, weights = _inputs(layer, 5)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = layer._large(x, ids, weights)
    torch.cuda.synchronize()
    held = torch.cuda.max_memory_allocated() - base
    pairs = TOKENS * INK_TOP_K
    gate_up, act = pairs * 2 * INK_WIDTH * 2, pairs * INK_WIDTH * 2
    down, output = pairs * INK_NV_HIDDEN * 4, TOKENS * INK_NV_HIDDEN * 2
    assert torch.isfinite(out).all()
    assert held <= max(2 * gate_up, down) + act + output + 64 * pairs, (held, gate_up, down)


def test_shared_rows_keep_the_bits_of_separate_tensors(tmp_path, monkeypatch):
    """The output of the shared buffer equals the output of a tensor for each stage, with the buffer filled with NaN
    when it is made (a stage that read rows that no stage wrote would give NaN)."""
    layer = _layer(tmp_path, monkeypatch)
    made = moe.Inkling2MoE._prompt_rows

    def poisoned(self, *args):
        h, order, y = made(self, *args)
        for view in (y, h, order):
            view.fill_(float("nan"))
        return h, order, y

    monkeypatch.setattr(moe.Inkling2MoE, "_prompt_rows", poisoned)
    for seed in (6, 7):
        x, ids, weights = _inputs(layer, seed)
        want = _separate(layer, x, ids, weights)
        got = layer._large(x, ids, weights)
        assert torch.isfinite(want).all() and torch.equal(got, want), seed
