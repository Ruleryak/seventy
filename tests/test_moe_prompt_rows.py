"""The expert products of prompt steps on the GPU (seventy/model/moe.py: MoE._large with NVFP4 and FP8 experts,
MoE._gguf_call with GGUF experts of the exact kernels, Inkling2MoE._large with interleaved NVFP4 experts): the gate and
up rows, the [gate | up] copy of interleaved rows and the FP32 down rows share one buffer (moe.prompt_rows). Against a
tensor for each of them (the allocation before prompt_rows), with each buffer filled with NaN when it is made (a stage
that read rows that no stage wrote would give NaN): the output keeps its bits, and the layer holds less by at least
the smaller of the gate and up rows (with their copy) and the down rows."""

from types import SimpleNamespace

import pytest
import torch

from seventy.model import moe
from seventy.ops import kernels_available
from seventy.parallel import Parallel

pytestmark = pytest.mark.gpu
if not (torch.cuda.is_available() and kernels_available()):
    pytestmark = [pytestmark, pytest.mark.skip(reason="needs a CUDA GPU and the kernel library")]

TOKENS = 1024
"""Tokens of the prompt step: 4,096 pairs, so that the expert products (4 to 16 MiB) are far above the step's other
tensors."""
SLACK = 1 << 20
"""Allowance for the allocator's rounding and the plan's small tensors."""
LAYERS = ["inkling-nvfp4", "nvfp4", "fp8", "gguf-q4k"]


def _layer(kind: str, tmp_path, monkeypatch):
    """(layer, hidden size) of one MoE layer of random weights on the GPU, without expert offload."""
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.0)
    if kind == "inkling-nvfp4":
        from test_expert_disk_families_gpu import (INK_EXPERTS, INK_NV_HIDDEN, INK_PREFIX, INK_TOP_K, INK_WIDTH,
                                                   _InklingNvfp4FileCheckpoint)

        cfg = SimpleNamespace(experts_per_token=INK_TOP_K, num_experts=INK_EXPERTS, route_scale=8.0,
                              gate_softcap=4.0, up_softcap=25.0, moe_intermediate_size=INK_WIDTH)
        layer = moe.Inkling2MoE(cfg, _InklingNvfp4FileCheckpoint(47, tmp_path), INK_PREFIX, torch.float16, "cuda",
                                False)
        assert layer.interleaved and not layer.gguf
        return layer, INK_NV_HIDDEN
    if kind == "fp8":
        from test_moe_fp8 import CFG, HIDDEN, PREFIXES, _Fp8Checkpoint

        monkeypatch.setattr(moe, "FP8_EXPERTS", True)
        monkeypatch.setattr(moe, "FP8_PREFILL", "grouped")
        return moe.MoE(CFG, _Fp8Checkpoint(PREFIXES[:1], 31), PREFIXES[0], Parallel(), torch.float16, "cuda",
                       False), HIDDEN
    from test_moe_host_tiles import CFG, HIDDEN, PREFIX, _Checkpoint

    if kind == "nvfp4":
        from test_expert_disk_gpu import _Nvfp4FileCheckpoint

        layer = moe.MoE(CFG, _Nvfp4FileCheckpoint(21, tmp_path), PREFIX, Parallel(), torch.float16, "cuda", False)
        assert layer.gate_up.gemm is not None
        return layer, HIDDEN
    layer = moe.MoE(CFG, _Checkpoint({"gate": "Q4_K", "up": "Q4_K", "down": "Q6_K"}, 23), PREFIX, Parallel(),
                    torch.float16, "cuda", False)
    assert layer.gguf_exact
    return layer, HIDDEN


def _run(layer, x: torch.Tensor, rows, monkeypatch) -> tuple:
    """(output, the most memory that the call allocated above its start, the sizes of each prompt_rows call) with
    rows (a function with prompt_rows' arguments) in place of prompt_rows, its buffers filled with NaN."""
    calls = []

    def made(m, width, hidden, dtype, device, copy=False):
        calls.append((m, width, hidden, torch.empty((), dtype=dtype).element_size(), copy))
        out = rows(m, width, hidden, dtype, device, copy)
        for t in out:
            if t is not None:
                t.fill_(float("nan"))
        return out

    monkeypatch.setattr(moe, "prompt_rows", made, raising=False)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = layer(x)
    torch.cuda.synchronize()
    return out, torch.cuda.max_memory_allocated() - base, calls


def _separate(m, width, hidden, dtype, device, copy=False) -> tuple:
    """A tensor for each of prompt_rows' parts."""
    order = torch.empty(m, width, dtype=torch.float16, device=device) if copy else None
    return (torch.empty(m, width, dtype=dtype, device=device), order,
            torch.empty(m, hidden, dtype=torch.float32, device=device))


@pytest.mark.parametrize("kind", LAYERS)
def test_shared_prompt_rows_keep_the_bits_and_hold_less(kind, tmp_path, monkeypatch):
    shared = moe.prompt_rows if hasattr(moe, "prompt_rows") else _separate
    layer, hidden = _layer(kind, tmp_path, monkeypatch)
    scale = 0.02 if kind.startswith("gguf") else 0.1
    x = (torch.randn(TOKENS, hidden, generator=torch.Generator().manual_seed(5)) * scale).half().cuda()
    want, apart, _ = _run(layer, x, _separate, monkeypatch)
    got, together, calls = _run(layer, x, shared, monkeypatch)
    assert torch.isfinite(want).all() and torch.equal(got, want)
    assert calls, "the prompt step did not take moe.prompt_rows"
    m, width, out, size, copy = calls[0]
    first = m * width * size * (2 if copy else 1)
    assert apart - together >= min(first, m * out * 4) - SLACK, (apart, together, first, m * out * 4)
