"""Experts in host memory read by prompt steps without a prefill stage (MiniCPM5 and Mistral 5 Nano link none): the
general GGUF kernels read the 32-row tiles of Q4_K, Q5_K and Q6_K experts in host memory through pointer tables and
need each tile to start at a multiple of 64 bytes. seventy.pinned.empty starts its memory at a page; NumPy's large
buffers start 16 bytes past one, which gave infinities in these steps. A prompt step with half of the experts in
host memory must give the bits of the same layer with all experts on the GPU."""

from types import SimpleNamespace

import pytest
import torch

from seventy import gguf, pinned
from seventy.model import latent_moe as lm
from seventy.model import moe
from seventy.ops import cpu_experts
from seventy.parallel import Parallel

from test_gguf import random_blocks
from test_latent_moe_gguf import SPEC, _inputs, _layer

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")]

HIDDEN, WIDTH, SHARED, EXPERTS, TOP_K = 512, 512, 256, 16, 4
PREFIX = "layers.0.mlp"
CFG = SimpleNamespace(experts_per_token=TOP_K, num_experts=EXPERTS, shared_expert_intermediate_size=SHARED,
                      moe_intermediate_size=WIDTH, norm_topk_prob=True, hidden_size=HIDDEN, exp=None, family="minicpm5",
                      num_layers=1)


class _Checkpoint:
    """A MoE layer of random weights: the router, the shared expert and its gate as BF16 tensors, the routed experts
    as GGUF tensors of the given types (experts(module), as gguf.GGUFCheckpoint)."""

    def __init__(self, kinds: dict[str, str], seed: int, hidden: int = HIDDEN):
        g = torch.Generator().manual_seed(seed)
        sp = f"{PREFIX}.shared_expert"
        self.t = {f"{PREFIX}.gate.weight": (torch.randn(EXPERTS, hidden, generator=g) * 0.05).bfloat16(),
                  f"{PREFIX}.shared_expert_gate.weight": (torch.randn(1, hidden, generator=g) * 0.05).bfloat16(),
                  f"{sp}.gate_proj.weight": (torch.randn(SHARED, hidden, generator=g) * 0.03).bfloat16(),
                  f"{sp}.up_proj.weight": (torch.randn(SHARED, hidden, generator=g) * 0.03).bfloat16(),
                  f"{sp}.down_proj.weight": (torch.randn(hidden, SHARED, generator=g) * 0.03).bfloat16()}
        self.blocks = {}
        for i, (name, (n, k)) in enumerate((("gate", (WIDTH, hidden)), ("up", (WIDTH, hidden)),
                                            ("down", (hidden, WIDTH)))):
            kind = kinds[name]
            values, _ = gguf.BLOCKS[kind]
            raw = random_blocks(kind, EXPERTS * n * (k // values), seed + 7 * i)
            self.blocks[name] = gguf.Tensor(name=name, dims=(k, n, EXPERTS), type=kind, data=raw)

    def __contains__(self, name):
        return name in self.t

    def tensor(self, name):
        return self.t[name]

    def out_rows(self, module):
        return self.t[f"{module}.weight"].shape[0]

    def kind(self, module):
        return "dense"

    def is_nvfp4(self, module):
        return False

    def linear_part(self, module, rows=None, cols=None):
        w = self.t[f"{module}.weight"]
        r0, r1 = rows or (0, w.shape[0])
        c0, c1 = cols or (0, w.shape[1])
        return w[r0:r1, c0:c1]

    def experts(self, module):
        return self.blocks


def test_pinned_memory_starts_at_a_page():
    for size in (1, 100, 3 << 20, (1 << 24) + 17):
        assert pinned.empty((size,)).data_ptr() % pinned.ALIGN == 0, size
    assert pinned.ALIGN % 64 == 0


@pytest.mark.parametrize("hidden", [2048, 2560])
def test_iq2_xs_experts_load_as_tiles_and_every_swiglu_kernel_gives_the_same_bits(hidden, monkeypatch):
    """IQ2_XS gate, up and down experts load as 8-row tiles at k 2048 (the fused gate, up and SwiGLU on gguf_iq_kernel)
    and at k 2560 (as Qwen3.8 Flash-Next: kernels.GGUF_SWIGLU_TABLE picks the kernel per step size). Decode steps of
    1 to 64 tokens give the bits of the default kernel rule (an empty table); prompt steps are finite."""
    from seventy.ops import kernels

    ckpt = _Checkpoint({"gate": "IQ2_XS", "up": "IQ2_XS", "down": "IQ2_XS"}, 9, hidden)
    cfg = SimpleNamespace(**{**vars(CFG), "hidden_size": hidden})
    monkeypatch.setattr(cpu_experts, "COMPUTE", "gpu")
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.0)
    monkeypatch.setattr(kernels, "GGUF_SWIGLU_TABLE", {("IQ2_XST", WIDTH, hidden): (1, 2, 3, 3, 2, 3, 1, 2, 3)})
    layer = moe.MoE(cfg, ckpt, PREFIX, Parallel(), torch.float16, "cuda", False)
    assert {name: kind for name, (_, kind, _) in layer.gguf.items()} == dict.fromkeys(("gate", "up", "down"), "IQ2_XST")
    xs = {t: (torch.randn(t, hidden, generator=torch.Generator().manual_seed(t)) * 0.02).half().cuda()
          for t in (1, 2, 4, 8, 16, 33, 64, 150)}
    got = {t: layer(x) for t, x in xs.items()}
    monkeypatch.setattr(kernels, "GGUF_SWIGLU_TABLE", {})
    for t, x in xs.items():
        assert torch.isfinite(got[t]).all(), t
        if t <= moe.SMALL_TOKENS:
            assert torch.equal(got[t], layer(x)), t


@pytest.mark.parametrize("kinds", [("Q4_K", "Q4_K", "Q6_K"), ("Q5_K", "Q5_K", "Q4_K"), ("Q8_0", "Q8_0", "Q6_K")])
def test_a_prompt_step_reads_tiles_in_host_memory_without_a_prefill_stage(kinds, monkeypatch):
    """The MoE layer of the Qwen and MiniCPM5 families (moe.MoE, GPU path)."""
    ckpt = _Checkpoint(dict(zip(("gate", "up", "down"), kinds)), 5)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "gpu")
    x = (torch.randn(150, HIDDEN, generator=torch.Generator().manual_seed(3)) * 0.02).half().cuda()
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.0)
    want = moe.MoE(CFG, ckpt, PREFIX, Parallel(), torch.float16, "cuda", False)(x)
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.5)
    layer = moe.MoE(CFG, ckpt, PREFIX, Parallel(), torch.float16, "cuda", False)
    assert layer.gate_up.host[0].numel() and layer.gate_up.on_gpu < EXPERTS
    got = layer(x)
    assert torch.isfinite(got).all() and torch.equal(got, want)


@pytest.mark.parametrize("kind", ["Q4_K", "Q6_K"])
def test_a_nano_prompt_step_reads_tiles_in_host_memory_without_a_prefill_stage(kind, monkeypatch):
    """The latent MoE layer of Mistral 5 Nano (latent_moe.LatentMoE, GPU path)."""
    _, ckpt = _layer({"w1": kind, "w2": kind}, 14)
    monkeypatch.setattr(cpu_experts, "COMPUTE", "gpu")
    monkeypatch.setattr(moe, "EXPERT_POOL", 4)
    r, f = (t.cuda() for t in _inputs(150, 6))
    want = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=0.0)(r, f)
    layer = lm.LatentMoE(SPEC, ckpt, "layers.0", Parallel(), "cuda", offload=0.5)
    assert layer.cache is not None and layer.gate_up.host is not None
    got = layer(r, f)
    assert torch.isfinite(got).all() and torch.equal(got, want)
