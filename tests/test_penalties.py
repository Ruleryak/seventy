"""Sampling penalties on the GPU (seventy.engine.penalties, csrc/penalties.cu): the kernel matches the reference, the
reference matches the host path of the sampler (the definitions of vLLM and the OpenAI API), and the per-slot counts
follow rebuilds and the tokens that the graphs add."""

import numpy as np
import pytest
import torch

from seventy.engine.penalties import NO_FORCE, SlotPenalties, forced_token, leaving_tokens, reference_penalties
from seventy.engine.sampling import RowState, SamplingParams, _apply_penalties


def test_reference_matches_the_host_sampler():
    """One row per sequence, the whole vocabulary: the reference gives the logits of the host path."""
    torch.manual_seed(0)
    vocab = 300
    prompt, output = [3, 7, 7, 250, 11], [7, 9, 9, 9, 120, 3]
    for p, f, r in [(1.5, 0.0, 1.0), (0.0, 0.4, 1.0), (0.0, 0.0, 1.3), (2.0, -0.5, 0.8), (-1.0, 1.0, 1.1)]:
        logits = torch.randn(vocab) * 4
        params = SamplingParams(presence_penalty=p, frequency_penalty=f, repetition_penalty=r)
        host = _apply_penalties(logits.clone(), RowState(params, prompt, output, None))
        counts = torch.zeros(1, vocab + 1, dtype=torch.int32)
        for t in output:
            counts[0, t] += 1
        flags = torch.zeros(1, vocab + 1, dtype=torch.uint8)
        flags[0, prompt] = 1
        ref = reference_penalties(logits[None], counts, flags, torch.tensor([0]), None, 1, 0,
                                  torch.tensor([p]), torch.tensor([f]), torch.tensor([r]))
        torch.testing.assert_close(ref[0], host, rtol=0, atol=1e-6)


def test_penalty_window_counts_the_last_tokens_of_the_reply():
    """With a window, the host path and the reference count only the last tokens of the output (llama.cpp's
    penalty_last_n); a window longer than the output counts all of it."""
    torch.manual_seed(1)
    vocab = 300
    prompt, output = [3, 7, 250], [7, 9, 9, 9, 120, 3, 44, 9]
    for window in (3, 5, 100):
        logits = torch.randn(vocab) * 4
        params = SamplingParams(presence_penalty=1.5, frequency_penalty=0.3, repetition_penalty=1.2,
                                penalty_window=window)
        host = _apply_penalties(logits.clone(), RowState(params, prompt, output, None))
        last = output[-window:]
        whole = _apply_penalties(logits.clone(), RowState(SamplingParams(presence_penalty=1.5, frequency_penalty=0.3,
                                                                         repetition_penalty=1.2), prompt, last, None))
        torch.testing.assert_close(host, whole, rtol=0, atol=0)
    assert leaving_tokens(SamplingParams(penalty_window=3), [1, 2, 3, 4, 5], 4, 3) == [2, 3, 4]
    assert leaving_tokens(SamplingParams(penalty_window=6), [1, 2, 3, 4, 5], 4, 3) == [-1, -1, 1]
    assert leaving_tokens(SamplingParams(), [1, 2, 3], 2, 2) == [-1, -1]


def test_thinking_budget_forces_the_closing_tokens():
    """After thinking_budget output tokens without the end token, the next tokens are the closing tokens, one each,
    and only then; thinking that ended by itself before the budget takes none."""
    close = (40, 41, 99)
    params = SamplingParams(thinking_budget=4, thinking_close=close, think_end=99)
    params.check()
    assert forced_token(params, [1, 2, 3]) is None
    assert [forced_token(params, [1, 2, 3, 4] + list(close[:i])) for i in range(4)] == [40, 41, 99, None]
    assert forced_token(params, [1, 99, 3, 4]) is None
    assert forced_token(params, [1, 2, 3, 99]) is None
    logits = torch.randn(120)
    x = _apply_penalties(logits.clone(), RowState(params, [5], [1, 2, 3, 4, 40], None))
    assert int(x.argmax()) == 41 and torch.isinf(x).sum() == 119
    with pytest.raises(ValueError):
        SamplingParams(thinking_budget=4).check()
    with pytest.raises(ValueError):
        SamplingParams(thinking_budget=4, thinking_close=(40, 41), think_end=99).check()


@pytest.mark.gpu
@pytest.mark.parametrize("rows_per_seq", [1, 4, 16])
def test_kernel_matches_the_reference(rows_per_seq):
    """A vocabulary shard from lo, sequences with and without penalties, drafts before each position of a block
    (inside and outside the shard, repeated), and slots in any order."""
    torch.manual_seed(rows_per_seq)
    dev = torch.device("cuda")
    seqs, width, lo, slots_n = 5, 20000, 37000, 9
    counts = torch.randint(0, 3, (slots_n, width + 1), dtype=torch.int32) * (torch.rand(slots_n, width + 1) < 0.01)
    counts = counts.int()
    prompt = (torch.rand(slots_n, width + 1) < 0.02).to(torch.uint8)
    slots = torch.tensor([4, 0, 8, 2, 6], dtype=torch.int32)
    tokens = torch.randint(lo, lo + width, (seqs, rows_per_seq))
    tokens[0, 1:] = lo + 5
    tokens[1, -1] = lo - 3
    tokens[2, 0] = lo + width + 10
    presence = torch.tensor([1.5, 0.0, 2.0, 0.0, -0.5])
    frequency = torch.tensor([0.3, 0.0, 0.0, 0.0, 0.25])
    repetition = torch.tensor([1.2, 1.0, 1.0, 1.0, 0.9])
    logits = torch.randn(seqs * rows_per_seq, width) * 5
    ref = reference_penalties(logits, counts, prompt, slots, tokens, rows_per_seq, lo, presence, frequency,
                              repetition)
    from seventy.ops import kernels

    got = logits.to(dev)
    kernels.apply_penalties(got, counts.to(dev), prompt.to(dev), slots.to(dev), tokens.to(dev), rows_per_seq, lo,
                            presence.to(dev), frequency.to(dev), repetition.to(dev))
    torch.testing.assert_close(got.cpu(), ref, rtol=1e-6, atol=1e-5)
    untouched = [r for r in range(seqs * rows_per_seq) if r // rows_per_seq in (1, 3)]
    assert torch.equal(got.cpu()[untouched], logits[untouched])


@pytest.mark.gpu
@pytest.mark.parametrize("rows_per_seq", [1, 4, 16])
def test_kernel_window_and_forced_tokens_match_the_reference(rows_per_seq):
    """Tokens that leave a window before each row of a block (inside and outside the shard, none), and forced
    tokens: rows of a block before, inside and after the closing tokens, a closing token of another shard, and a
    draft that ends the thinking before the forced rows."""
    torch.manual_seed(10 + rows_per_seq)
    dev = torch.device("cuda")
    seqs, width, lo, slots_n, cmax = 6, 20000, 37000, 9, 32
    counts = torch.randint(0, 3, (slots_n, width + 1), dtype=torch.int32) * (torch.rand(slots_n, width + 1) < 0.01)
    counts = counts.int()
    prompt = (torch.rand(slots_n, width + 1) < 0.02).to(torch.uint8)
    slots = torch.tensor([4, 0, 8, 2, 6, 1], dtype=torch.int32)
    tokens = torch.randint(lo, lo + width, (seqs, rows_per_seq))
    leaving = torch.randint(lo - 50, lo + width + 50, (seqs, rows_per_seq))
    leaving[1] = -1
    leaving[3, ::2] = -1
    presence = torch.tensor([1.5, 0.5, 2.0, 1.0, 0.0, 0.0])
    frequency = torch.tensor([0.3, 0.0, 0.0, 0.2, 0.0, 0.0])
    repetition = torch.tensor([1.2, 1.0, 1.0, 1.1, 1.0, 1.0])
    end = lo + 77
    off = torch.tensor([NO_FORCE, -1, 0, 2, 1, 1], dtype=torch.int32)
    close = torch.full((seqs, cmax), -1, dtype=torch.long)
    close[:, :3] = torch.tensor([lo + 5, lo - 9, end])
    close_len = torch.tensor([0, 3, 3, 3, 3, 3], dtype=torch.int32)
    think_end = torch.full((seqs,), end, dtype=torch.long)
    if rows_per_seq > 1:
        tokens[5, 1] = end
    force = (off, close, close_len, think_end)
    logits = torch.randn(seqs * rows_per_seq, width) * 5
    ref = reference_penalties(logits, counts, prompt, slots, tokens, rows_per_seq, lo, presence, frequency,
                              repetition, leaving, force)
    from seventy.ops import kernels

    got = logits.to(dev)
    kernels.apply_penalties(got, counts.to(dev), prompt.to(dev), slots.to(dev), tokens.to(dev), rows_per_seq, lo,
                            presence.to(dev), frequency.to(dev), repetition.to(dev), leaving.to(dev),
                            tuple(t.to(dev) for t in force))
    torch.testing.assert_close(got.cpu(), ref, rtol=1e-6, atol=1e-5)
    row = 2 * rows_per_seq
    assert int(got[row].argmax()) == 5 and torch.isinf(got[row]).sum() == width - 1
    if rows_per_seq > 1:
        assert torch.isinf(got[row + 1]).all()
        assert not torch.isinf(got[5 * rows_per_seq + 1]).any()


@pytest.mark.gpu
def test_slot_counts_drop_the_tokens_that_leave_the_window():
    dev = torch.device("cuda")
    pen = SlotPenalties(4, (1000, 1100), dev)
    pen.rebuild(1, None, np.array([1001, 1002, 1003]))
    slots = torch.tensor([1], device=dev)
    pen.add(slots, torch.tensor([[1004, 1005, 1006]], device=dev), torch.tensor([2], device=dev),
            torch.tensor([[1001, 1002, 1003]], device=dev))
    assert pen.counts[1].cpu()[1:7].tolist() == [0, 0, 1, 1, 1, 0]
    pen.add(slots, torch.tensor([[1007]], device=dev), torch.tensor([1], device=dev), torch.tensor([[-1]], device=dev))
    assert int(pen.counts[1].sum()) == 4


@pytest.mark.gpu
def test_slot_counts_follow_rebuilds_and_added_tokens():
    dev = torch.device("cuda")
    pen = SlotPenalties(4, (1000, 1100), dev)
    pen.rebuild(2, np.array([1005, 1005, 50, 1099]), np.array([1001, 1001, 1002, 7]))
    c = pen.counts[2].cpu()
    assert c[1] == 2 and c[2] == 1 and c[100] == 1 and int(c.sum()) == 4
    assert pen.prompt[2].cpu()[[5, 99]].tolist() == [1, 1] and int(pen.prompt[2].cpu()[:100].sum()) == 2
    pen.rebuild(2, None, np.array([], dtype=np.int32))
    assert int(pen.counts[2].sum()) == 0 and int(pen.prompt[2].sum()) == 0
    slots = torch.tensor([1, 3], device=dev)
    tokens = torch.tensor([[1010, 1010, 1011, 1012], [999, 1050, 1050, 1050]], device=dev)
    pen.add(slots, tokens, torch.tensor([3, 2], device=dev))
    assert pen.counts[1].cpu()[[10, 11, 12]].tolist() == [2, 1, 0]
    assert pen.counts[3].cpu()[50] == 1 and pen.counts[3].cpu()[100] == 1


class _StubModel:
    """A model whose logits are zeros plus the penalties of the step (the way Qwen35TextModel.penalize applies them)."""

    vocab_span = (0, 50)
    penalty_ctx = None

    def forward(self, step, cache):
        from seventy.engine import penalties

        logits = torch.zeros(step.token_ids.shape[0], 50, device=step.token_ids.device)
        if self.penalty_ctx is not None:
            penalties.apply(logits, self.penalty_ctx)
        return logits, {}


class _StubCache:
    num_slots, scratch_block, scratch_slot, block_size = 4, 0, 4, 16

    def __init__(self):
        self._pen = SlotPenalties(5, (0, 50), torch.device("cuda"))

    def penalties(self, span):
        return self._pen


@pytest.mark.gpu
def test_decode_graph_adds_its_input_tokens_and_keeps_its_inputs_alive():
    """Each replay adds the input token to its slot's counts before the logits; the graph's static inputs (also the
    count of tokens each row adds) live as long as the graph: memory freed after the capture and filled with zeros
    must not change the result."""
    from seventy.engine.graphs import DecodeGraphs

    dev = torch.device("cuda")
    cache = _StubCache()
    graphs = DecodeGraphs(_StubModel(), cache, dev, 4, buckets=(1, 2))
    graphs.capture()
    junk = [torch.zeros(64, dtype=torch.long, device=dev) for _ in range(256)]
    slot = 1
    updates = graphs.table_updates([(slot, [0], ("r", 0))])
    graphs.run([(5, 0, slot, 0, 1.0, 0.0, 1.0)], updates, [(slot, None, np.array([], dtype=np.int32))])
    graphs.run([(7, 1, slot, 0, 1.0, 0.0, 1.0)], [])
    logits = graphs.run([(5, 2, slot, 0, 1.0, 0.5, 1.0)], [])
    torch.cuda.synchronize()
    assert cache._pen.counts[slot, :50].cpu()[[5, 7]].tolist() == [2, 1]
    assert logits[0].cpu()[[5, 7, 9]].tolist() == [-2.0, -1.5, 0.0]
    del junk


@pytest.mark.gpu
def test_decode_graph_window_and_forced_token():
    """A decode graph row with a window drops the token that leaves it as its input token joins; a row with a forced
    token gets logits that allow only that token; a later replay without them is back to plain penalties."""
    from seventy.engine.graphs import DecodeGraphs

    dev = torch.device("cuda")
    cache = _StubCache()
    graphs = DecodeGraphs(_StubModel(), cache, dev, 4, buckets=(1, 2))
    graphs.capture()
    slot = 2
    updates = graphs.table_updates([(slot, [0], ("r", 0))])
    graphs.run([(5, 0, slot, 0, 1.0, 0.0, 1.0)], updates, [(slot, None, np.array([3, 4], dtype=np.int32))])
    logits = graphs.run([(7, 1, slot, 0, 1.0, 0.0, 1.0, 3, NO_FORCE, (), -1)], [])
    torch.cuda.synchronize()
    assert cache._pen.counts[slot, :50].cpu()[[3, 4, 5, 7]].tolist() == [0, 1, 1, 1]
    assert logits[0].cpu()[[3, 4]].tolist() == [0.0, -1.0]
    logits = graphs.run([(8, 2, slot, 0, 1.0, 0.0, 1.0, -1, 0, (11, 12), 12)], [])
    torch.cuda.synchronize()
    assert int(logits[0].argmax()) == 11 and torch.isinf(logits[0]).sum() == 49
    logits = graphs.run([(9, 3, slot, 0, 1.0, 0.0, 1.0)], [])
    torch.cuda.synchronize()
    assert not torch.isinf(logits[0]).any() and logits[0, 9] == -1.0
