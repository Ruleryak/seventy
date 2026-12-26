"""The parts of the MTP drafter that need no model on the GPU: NVFP4 rounding on the GPU, the NVFP4 copy of a packed
LM head, the block table margin and the one-row draft steps past a sequence's blocks, the acceptance counters per draft
position, the first drafts after a prefill, and the check for an MTP layer in a checkpoint."""

import types

import pytest
import torch

from seventy import nvfp4
from seventy.config import has_mtp
from seventy.engine.engine import Engine
from seventy.engine.runner import ModelRunner
from seventy.model import mtp


@pytest.mark.gpu
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_quantize_on_the_gpu_matches_the_cpu(seed):
    torch.manual_seed(seed)
    w = (torch.randn(1000, 512) * 0.03).half()
    a, b = nvfp4.quantize(w), nvfp4.quantize(w.cuda(), rows=128)
    assert torch.equal(a.scales, b.scales.cpu())
    assert torch.equal(a.packed, b.packed.cpu())
    assert a.global_scale == b.global_scale


@pytest.mark.gpu
def test_nvfp4_head_matches_the_rounded_head():
    from seventy.ops import kernels
    from seventy.ops.kernels import DenseWeight

    torch.manual_seed(1)
    w = (torch.randn(1000, 512) * 0.03).half()
    packed = DenseWeight(w.cuda())
    assert torch.equal(mtp._dense_rows(packed, 0, packed.n_padded)[:1000].cpu(), w)
    x = torch.randn(3, 512).half().cuda()
    ref = x.float() @ nvfp4.dequantize(nvfp4.quantize(w), torch.float16).cuda().float().T
    got = kernels.nvfp4_gemm(x, mtp._nvfp4_head(packed, rows=256)).float()
    assert got.shape == (3, 1000)
    torch.testing.assert_close(got, ref, rtol=0, atol=5e-3)


def test_draft_rows_past_the_blocks_use_the_scratch_block():
    cache = types.SimpleNamespace(block_size=16, scratch_block=99)
    tables = torch.tensor([[3, 4, 99], [7, 99, 99]], dtype=torch.int32)
    positions = torch.tensor([20, 17])
    step = mtp.MtpDrafter.one_row_step(tables, positions, torch.tensor([0, 5]), cache, torch.tensor([1, 2]))
    assert step.kv_slots_t.tolist() == [4 * 16 + 4, 99 * 16 + 1]
    assert step.context_lens_t.tolist() == [20, 17]
    assert step.positions[:, 1].tolist() == [22, 22, 22]
    far = mtp.MtpDrafter.one_row_step(tables, torch.tensor([60]), torch.tensor([0]), cache, torch.tensor([0]))
    assert far.kv_slots_t.tolist() == [99 * 16 + 12]


def test_draft_tables_have_scratch_columns_past_the_longest_table():
    drafter = types.SimpleNamespace(cfg=types.SimpleNamespace(block=5))
    drafter.table_margin = types.MethodType(mtp.MtpDrafter.table_margin, drafter)
    runner = ModelRunner.__new__(ModelRunner)
    runner.drafter, runner.device = drafter, torch.device("cpu")
    runner.cache = types.SimpleNamespace(block_size=16, scratch_block=99)
    t = runner._tables([[1, 2, 3], [4]])
    assert t.shape == (2, 3 + 2)
    assert t[0].tolist() == [1, 2, 3, 99, 99]
    assert t[1].tolist() == [4, 99, 99, 99, 99]


def test_accepted_drafts_are_counted_per_position():
    eng = types.SimpleNamespace(stats={"accepted_tokens": 0, "accepted_at": [0, 0, 0, 0]})
    for n in (0, 2, 4, 1):
        Engine._count_accepted(eng, n)
    assert eng.stats["accepted_tokens"] == 7
    assert eng.stats["accepted_at"] == [3, 2, 1, 1]


def test_the_first_draft_after_a_prompt_snapshot_takes_the_prefill_pass():
    """A prefill that stops one token before the end of the prompt (the prompt snapshot) has the prompt's last token
    at hand: its MTP pass writes the last prefill row with that token, and the first draft takes that pass's output.
    A one-row pass over the row again would write the row's MTP keys and values with the sums of another step size,
    and a later request that resumes from the snapshot would then not have the state of a prefill that went on past
    the row. A prefill that ends with the prompt (the sampled token comes after it) needs the one-row pass."""
    from seventy.engine.sampling import SamplingParams
    from seventy.engine.scheduler import Request, Status, Work

    passes = []

    def run(tokens, hidden, step, cache):
        passes.append(tokens.tolist())
        return hidden * 10 + tokens[:, None]

    drafter = mtp.MtpDrafter.__new__(mtp.MtpDrafter)
    drafter.run = run
    drafter.argmax = lambda h: h[:, 0].long()
    drafter.chain = lambda h, first, positions, tables, delta, slots, cache: first[:, None]
    drafter.table_margin = lambda block_size: 1
    runner = ModelRunner.__new__(ModelRunner)
    runner.drafter, runner.device, runner.peers, runner.mtp = drafter, torch.device("cpu"), [], True
    runner.cache = types.SimpleNamespace(block_size=16, scratch_block=99)
    runner._feats, runner._run_step = torch.arange(15.0)[:, None], None
    kept = []
    eng = types.SimpleNamespace(runner=runner, _mtp_ready={}, _keep_drafts=lambda rs, d: kept.append(d.tokens))
    held = Request("held", list(range(100, 110)), SamplingParams(max_tokens=4))
    ends = Request("ends", list(range(200, 206)), SamplingParams(max_tokens=4))
    for r in (held, ends):
        r.slot, r.blocks, r.status = 0, [1], Status.RUNNING
    work = [Work(held, 0, 9, "none"), Work(ends, 0, 6, "last")]
    Engine._prefill_context(eng, work)
    held.computed, ends.computed = 9, 6
    ends.output.append(42)
    Engine._draft_after_prefill(eng, work)
    assert passes == [list(range(101, 110)) + list(range(201, 206)) + [0], [42]]
    assert kept[0][:, 0].tolist() == [8 * 10 + 109, 14 * 10 + 42]


def test_the_test_model_has_an_mtp_layer(model_path):
    assert has_mtp(model_path)


def test_an_mtp_layer_is_found_in_a_single_file_checkpoint(tmp_path):
    from safetensors.torch import save_file

    names = ("mtp.fc.weight", "mtp.layers.0.mlp.down_proj.weight")
    save_file({n: torch.zeros(2) for n in names}, str(tmp_path / "model.safetensors"))
    assert has_mtp(tmp_path)
    save_file({names[0]: torch.zeros(2)}, str(tmp_path / "model.safetensors"))
    assert not has_mtp(tmp_path)
    assert not has_mtp(tmp_path / "missing")


def test_the_first_qwen4_mtp_layer_is_recognized(monkeypatch):
    """first_qwen4_mtp compares the sha256 of the FP32 values of mtp.pre_fc_norm_embedding.weight with
    QWEN4_FIRST_MTP, in any storage type of the checkpoint (BF16 here, as the FP32 values that a GGUF file keeps)."""
    import hashlib

    from seventy.model import mtp_exp

    first = torch.linspace(-0.5, 0.5, 2048).bfloat16()
    ckpt = types.SimpleNamespace(tensor=lambda name: first)
    monkeypatch.setattr(mtp_exp, "QWEN4_FIRST_MTP", hashlib.sha256(first.float().numpy().tobytes()).hexdigest())
    assert mtp_exp.first_qwen4_mtp(ckpt)
    ckpt.tensor = lambda name: first.float()
    assert mtp_exp.first_qwen4_mtp(ckpt)
    ckpt.tensor = lambda name: first.float() * 1.001
    assert not mtp_exp.first_qwen4_mtp(ckpt)


def test_a_router_with_more_rows_than_the_layer_s_experts_is_cut_to_them():
    """moe.MoE._load_router keeps the router rows of the num_experts experts that the layer loads: ggml-org's MTP file
    of Flash-Next has 512 experts, ISTA-DASLab's Coder build 256 (the MTP layer loads 256). Before, the MTP layer kept
    all 512 rows: it routed over the first 256 logits, and its decode steps read the shared expert's gate from column
    256 of the FP16 gates (moe.MoE._logits), the logit of the router's row 256."""
    from seventy.model import moe

    router, gate = torch.randn(512, 64), torch.randn(1, 64)
    ckpt = types.SimpleNamespace(tensor=lambda name: router if name.endswith(".gate.weight") else gate)
    layer = object.__new__(moe.MoE)
    layer.cfg = types.SimpleNamespace(num_experts=256)
    layer._load_router(ckpt, "mtp.layers.0.mlp", "cpu")
    assert torch.equal(layer.router, router[:256]) and torch.equal(layer.shared_gate, gate)
