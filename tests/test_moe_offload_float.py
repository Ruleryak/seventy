"""Expert offload (--expert-offload) of the 16-bit expert stacks of the MoE layer of the Qwen and MiniCPM5 families
(moe.MoE._place_dense: BF16 and FP16 checkpoints, per expert or fused, and GGUF float experts): the most used experts
stay in a GPU bank, the others go to pinned host memory, GPU slots take turns for them in decode steps
(moe.ExpertCache) and prompt steps read them from the banks of a moe.PrefillStage. The decode kernel reads every
expert through a pointer table (seventy_moe_gemm_ptrs) and the prompt steps multiply the same FP16 values on cuBLAS,
so each step must give the bits of the same layer with every expert on the GPU: decode steps of 1 to 64 tokens in a
row (the slots change owners), prompt steps through a stage of two layers, several shares and ranks."""

from types import SimpleNamespace

import pytest
import torch

from seventy.model import moe
from seventy.parallel import Parallel

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

HIDDEN, WIDTH, SHARED, EXPERTS, TOP_K = 256, 128, 128, 16, 4
CFG = SimpleNamespace(experts_per_token=TOP_K, num_experts=EXPERTS, shared_expert_intermediate_size=SHARED,
                      moe_intermediate_size=WIDTH, norm_topk_prob=True, hidden_size=HIDDEN, exp=None, family="qwen",
                      num_layers=2)


class _Checkpoint:
    """MoE layers of random BF16 weights: the router, the shared expert and its gate, and the routed experts per
    expert (experts.E.gate_proj, ...) or fused as Qwen's BF16 checkpoints store them (experts.gate_up_proj
    [E, 2 x width, hidden], experts.down_proj [E, hidden, width])."""

    def __init__(self, prefixes: list[str], seed: int, fused: bool):
        g = torch.Generator().manual_seed(seed)
        self.t = {}
        self.fused = fused
        for p in prefixes:
            sp = f"{p}.shared_expert"
            self.t.update({
                f"{p}.gate.weight": (torch.randn(EXPERTS, HIDDEN, generator=g) * 0.05).bfloat16(),
                f"{p}.shared_expert_gate.weight": (torch.randn(1, HIDDEN, generator=g) * 0.05).bfloat16(),
                f"{sp}.gate_proj.weight": (torch.randn(SHARED, HIDDEN, generator=g) * 0.03).bfloat16(),
                f"{sp}.up_proj.weight": (torch.randn(SHARED, HIDDEN, generator=g) * 0.03).bfloat16(),
                f"{sp}.down_proj.weight": (torch.randn(HIDDEN, SHARED, generator=g) * 0.03).bfloat16()})
            gate_up = (torch.randn(EXPERTS, 2 * WIDTH, HIDDEN, generator=g) * 0.04).bfloat16()
            down = (torch.randn(EXPERTS, HIDDEN, WIDTH, generator=g) * 0.04).bfloat16()
            if fused:
                self.t[f"{p}.experts.gate_up_proj"] = gate_up
                self.t[f"{p}.experts.down_proj"] = down
            else:
                for e in range(EXPERTS):
                    self.t[f"{p}.experts.{e}.gate_proj.weight"] = gate_up[e, :WIDTH]
                    self.t[f"{p}.experts.{e}.up_proj.weight"] = gate_up[e, WIDTH:]
                    self.t[f"{p}.experts.{e}.down_proj.weight"] = down[e]

    def __contains__(self, name):
        return name in self.t

    def tensor(self, name):
        return self.t[name]

    def _slice(self, name):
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


PREFIXES = ["layers.0.mlp", "layers.1.mlp"]


def _layers(ckpt, par: Parallel, offload: float, pool: int, monkeypatch) -> list:
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", offload)
    monkeypatch.setattr(moe, "EXPERT_POOL", pool)
    layers = [moe.MoE(CFG, ckpt, p, par, torch.float16, "cuda", False) for p in PREFIXES]
    if offload:
        moe.link_prefill_stage(layers)
    return layers


def _run(layers: list, x: torch.Tensor) -> list[torch.Tensor]:
    """The outputs of the two layers, each on the input: the stage copies the second layer's experts while the
    first computes."""
    return [m(x) for m in layers]


@gpu
@pytest.mark.gpu
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("offload,pool", [(0.25, 4), (0.5, 2), (0.9, 0), (0.5, 0), (1.0, 4)])
@pytest.mark.parametrize("rank,size", [(0, 1), (1, 3)])
def test_offloaded_16_bit_experts_give_the_bits_of_the_gpu_layer(fused, offload, pool, rank, size, monkeypatch):
    ckpt = _Checkpoint(PREFIXES, 11, fused)
    par = Parallel(rank=rank, size=size)
    want = _layers(ckpt, par, 0.0, pool, monkeypatch)
    got = _layers(ckpt, par, offload, pool, monkeypatch)
    local = got[0].e1 - got[0].e0
    hosted = int(round(local * offload))
    assert got[0].offloadable and got[0].gate_up.weight is None and got[0].gate_up.bank is not None
    assert got[0].gate_up.on_gpu == local - hosted - max(0, min(pool, local - hosted - 1))
    assert got[0].stage is not None and (got[0].cache is not None) == bool(got[0].gate_up.pool)
    g = torch.Generator().manual_seed(7)
    for step, tokens in enumerate((1, 3, 8, 1, 64, 2, 5, 150, 1, 33, 300, 4)):
        x = (torch.randn(tokens, HIDDEN, generator=g) * 0.05).half().cuda()
        for a, b in zip(_run(want, x), _run(got, x)):
            assert torch.isfinite(b).all() and torch.equal(a, b), (step, tokens)


@gpu
@pytest.mark.gpu
def test_a_layer_without_offload_keeps_its_stacks(monkeypatch):
    """No offload: the stacks stay as they were (FP16 [experts, n, k] on the GPU), without a cache."""
    layer = _layers(_Checkpoint(PREFIXES, 3, True), Parallel(), 0.0, 8, monkeypatch)[0]
    assert layer.gate_up.weight is not None and layer.gate_up.bank is None and layer.cache is None
    assert layer.gate_up.weight.shape == (EXPERTS, 2 * WIDTH, HIDDEN) and layer.offloadable


@gpu
@pytest.mark.gpu
def test_the_mtp_layer_keeps_its_experts_on_the_gpu(monkeypatch):
    ckpt = _Checkpoint(["mtp.layers.0.mlp"], 5, True)
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.5)
    layer = moe.MoE(CFG, ckpt, "mtp.layers.0.mlp", Parallel(), torch.float16, "cuda", False)
    assert layer.gate_up.weight is not None and layer.gate_up.bank is None


@gpu
@pytest.mark.gpu
def test_the_slots_hold_the_most_used_experts_first(monkeypatch):
    """With a profile, the most used experts stay in the bank and the next ones fill the slots first."""
    ckpt = _Checkpoint(PREFIXES, 9, False)
    ranking = [5, 2, 9, 0, 1, 3, 4, 6, 7, 8, 10, 11, 12, 13, 14, 15]
    monkeypatch.setattr(moe, "EXPERT_PROFILE", {PREFIXES[0]: ranking})
    layer = _layers(ckpt, Parallel(), 0.5, 2, monkeypatch)[0]
    assert sorted(layer.gate_up.bank_index) == sorted(ranking[:6])
    assert layer.cache.residents() == ranking[6:8]
    for e in range(EXPERTS):
        want = ckpt.t[f"{PREFIXES[0]}.experts.{e}.down_proj.weight"].half().cuda()
        assert torch.equal(layer.down.bank_weight(e), want)


@pytest.mark.parametrize("gguf_int8", [False, True])
def test_bf16_moe_checkpoints_and_int8_gguf_products_take_expert_offload(qwen4_bf16_path, gguf_int8):
    """A BF16 MoE checkpoint can keep experts in host memory (memory.can_offload), and the plan takes a share of them
    with or without the 8-bit GGUF products (the int8 kernels read experts through the pointer tables too):
    Qwen4-35B-A3B in BF16 fits one 32 GB GPU with 80 % of its experts in host memory, not with 50 % (its weights then
    take 37.9 GiB of the GPU)."""
    from seventy import memory
    from seventy.config import load_config
    from seventy.panel import planner
    from seventy.panel.supervisor import Settings

    from test_panel import fake_inventory

    cfg = load_config(qwen4_bf16_path)
    assert cfg.quant.method in ("bf16", "fp16") and memory.can_offload(cfg, qwen4_bf16_path)
    plans = {share: planner.plan(Settings(model=str(qwen4_bf16_path), gpus=[0], expert_offload=share,
                                          gguf_int8=gguf_int8), fake_inventory()) for share in (0.5, 0.8)}
    assert plans[0.8]["errors"] == [] and plans[0.8]["kv_tokens"] > 0
    assert [e for e in plans[0.5]["errors"] if "does not fit on 1 GPU" in e and "larger share" in e]


@pytest.mark.gpu
@gpu
def test_a_profile_run_without_offload_counts_the_16_bit_experts_of_inkling(monkeypatch):
    """--expert-profile without --expert-offload: an Inkling 2 layer with FP16 expert stacks (here GGUF float
    experts; also the MXFP8 experts of the checkpoint) that stay whole on the GPU gets a cache without slots that
    counts its picks (ExpertCache.counting, made by Inkling2MoE.__init__ after _to_gemm), not a cache built from offload
    banks that such stacks do not have. The stacks stay as they are, and a prompt step and a decode step count each
    pick once. Layers on the CPU (the reference path) make no counting cache, so the check needs the GPU."""
    import numpy as np

    from seventy import gguf
    from seventy.ops import _lib
    from test_gguf import random_blocks
    from test_inkling2_gguf_experts import EXPERTS as INK_EXPERTS
    from test_inkling2_gguf_experts import PREFIX as INK_PREFIX
    from test_inkling2_gguf_experts import TOP_K as INK_TOP_K
    from test_inkling2_gguf_experts import _Checkpoint as InkCheckpoint

    if not _lib.available():
        pytest.skip("needs the kernel library")
    monkeypatch.setattr(moe, "EXPERT_COUNT", True)
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.0)
    rng = np.random.default_rng(3)
    cfg = SimpleNamespace(experts_per_token=INK_TOP_K, num_experts=INK_EXPERTS, route_scale=8.0, gate_softcap=4.0,
                          up_softcap=25.0, moe_intermediate_size=WIDTH)
    experts = {}
    for i, (which, (k, n)) in enumerate((("gate_up", (HIDDEN, 2 * WIDTH)), ("down", (WIDTH, HIDDEN)))):
        data = random_blocks("F16", INK_EXPERTS * n * k, 30 + i).reshape(INK_EXPERTS * n, 2 * k)
        experts[which] = gguf.Tensor(name=which, dims=(k, n, INK_EXPERTS), type="F16", data=data)
    router = torch.from_numpy(rng.standard_normal((INK_EXPERTS, HIDDEN)).astype(np.float32)) * 0.1
    bias = torch.from_numpy(rng.standard_normal(INK_EXPERTS).astype(np.float32)) * 0.01
    m = moe.Inkling2MoE(cfg, InkCheckpoint(experts, router, bias), INK_PREFIX, torch.float16, "cuda", False)
    assert m.offloadable and not m.gguf
    assert m.cache is not None and m.cache.pool == 0
    assert m.cache.uses.tolist() == [0] * INK_EXPERTS and m.cache.slot_of.tolist() == [-2] * INK_EXPERTS
    for stack in (m.gate_up, m.down):
        assert stack.weight is not None and stack.weight.shape[0] == INK_EXPERTS
        assert getattr(stack, "bank", None) is None
    for t in (3, 150):
        m((torch.randn(t, HIDDEN, generator=torch.Generator().manual_seed(t)) * 0.02).half().cuda())
    torch.cuda.synchronize()
    assert int(m.cache.uses.sum()) == 153 * INK_TOP_K


@gpu
@pytest.mark.gpu
def test_an_inkling_layer_with_16_bit_stacks_stays_offloadable_after_the_move(monkeypatch):
    """After expert offload moved the FP16 stacks of an Inkling 2 layer into a GPU bank and host memory
    (ExpertStack.to_bank), the layer is still offloadable, as an NVFP4 layer is after to_gemm."""
    m = moe.Inkling2MoE.__new__(moe.Inkling2MoE)
    weights = (torch.randn(8, 2 * WIDTH, HIDDEN).half().cuda(), torch.randn(8, HIDDEN, WIDTH).half().cuda())
    m.gate_up, m.down = moe.ExpertStack(weight=weights[0]), moe.ExpertStack(weight=weights[1])
    m.gguf, m.cache, m.prefix, m.device, m.visits = {}, None, "layers.20.mlp", torch.device("cuda"), 1
    m.e0, m.e1 = 0, 8
    monkeypatch.setattr(moe, "EXPERT_OFFLOAD", 0.5)
    monkeypatch.setattr(moe, "EXPERT_POOL", 2)
    assert m.offloadable
    m._to_gemm(8)
    assert m.gate_up.host is not None and m.gate_up.weight is None and m.cache is not None
    assert m.offloadable


def test_offloaded_block_experts_of_a_nano_float_layer_are_read_through_the_tables(monkeypatch):
    """A Nano layer with one float projection (w1 F16) and one block projection (w2 Q8_0) offloads both
    (LatentMoE._offload_gguf in a gguf_float layer): its block experts are then a bank of the resident experts plus
    host copies. Prompt steps dequantize each expert from the bank row or the host copy (_expert_fp16), and decode
    steps read the blocks through the projection's pointer table (_gguf_moe), not by local expert id in the bank.
    CPU: the GPU kernels are replaced by the CPU dequantization and a recorder."""
    from seventy import gguf
    from seventy.model import latent_moe as lm
    from seventy.ops import kernels

    from test_gguf import random_blocks

    experts, rows, k = 4, 8, 64
    raw = torch.from_numpy(random_blocks("Q8_0", experts * rows * k // 32, 5).reshape(experts, rows, -1))
    fp16 = torch.randn(experts, rows, k).half()
    resident, hosted = [0, 2], [1, 3]
    bank_index, host_index = {e: i for i, e in enumerate(resident)}, {e: i for i, e in enumerate(hosted)}
    m = lm.LatentMoE.__new__(lm.LatentMoE)
    m.gguf = {"w1": (fp16[resident].clone(), "F16", k), "w2": (raw[resident].clone(), "Q8_0", k)}
    m.gate_up = SimpleNamespace(bank_index=bank_index, host_index=host_index,
                                host=(fp16[hosted].view(torch.uint8).clone(), None))
    m.down = SimpleNamespace(bank_index=bank_index, host_index=host_index, host=(raw[hosted].clone(), None))
    m.gguf_ptrs = {"w1": torch.arange(experts), "w2": torch.arange(experts) + 100}

    def dequant(blocks, kind, values):
        return torch.from_numpy(gguf.dequantize(blocks.numpy(), kind).reshape(blocks.shape[0], values)).half()

    monkeypatch.setattr(kernels, "gguf_dequant", dequant)
    for e in range(experts):
        assert torch.equal(m._expert_fp16("w1", e), fp16[e]), e
        assert torch.equal(m._expert_fp16("w2", e), dequant(raw[e], "Q8_0", k)), e
    calls = []
    monkeypatch.setattr(kernels, "gguf_moe", lambda *args, **kwargs: calls.append(kwargs.get("ptrs")))
    m._gguf_moe("w2", torch.zeros(2, rows).half(), 1, None, 2, torch.zeros(2, k))
    assert len(calls) == 1 and calls[0] is m.gguf_ptrs["w2"]


def test_staged_gguf_blocks_of_an_empty_bank():
    """--gguf-int8 with --expert-offload 1: every expert is in host memory and the GPU bank has no row
    ([0, rows, bytes]). A prompt step takes each expert's blocks from the PrefillStage bank (MoE._gguf_blocks with
    its arrays, experts in host order); the size of an expert comes from the bank's shape, not from a bank row."""
    rows, size, experts = 4, 18, 3
    blocks = torch.randint(0, 256, (experts, rows, size), dtype=torch.uint8)
    m = moe.MoE.__new__(moe.MoE)
    m.gguf = {name: (torch.empty(0, rows, size, dtype=torch.uint8), "Q4_0", 32) for name in ("gate", "up", "down")}
    m.gguf_ptrs = {name: torch.zeros(experts, dtype=torch.int64) for name in m.gguf}
    host_index = {e: e for e in range(experts)}
    m.gate_up = SimpleNamespace(bank_index={}, host_index=host_index)
    m.down = SimpleNamespace(bank_index={}, host_index=host_index)
    arrays = [(blocks + a).reshape(-1) for a in range(3)] + [torch.zeros(16, dtype=torch.uint8)]
    for e in range(experts):
        for a, name in enumerate(("gate", "up", "down")):
            assert torch.equal(m._gguf_blocks(name, e, arrays), blocks[e] + a), (name, e)
