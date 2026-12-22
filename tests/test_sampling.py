"""The sampler: rows without penalties and with a top_k of 1 .. KMAX take sample_top on the device, all at once,
with the distribution of the host path (_filter); greedy rows take the argmax; the other rows keep the host path,
each in its own place of the batch; a seed gives the same tokens again."""

import torch

from seventy.engine.sampling import KMAX, RowState, SamplingParams, _filter, on_device, sample


def test_device_sampler_keeps_the_host_distribution():
    torch.manual_seed(3)
    v, trials = 300, 40000
    logits = torch.randn(v) * 3
    params = SamplingParams(temperature=0.7, top_k=20, top_p=0.9, min_p=0.05)
    gen = torch.Generator().manual_seed(9)
    rows = [RowState(params, [1], [], gen) for _ in range(trials)]
    assert on_device(rows[0])
    tokens, _ = sample(logits.expand(trials, v).contiguous(), rows)
    counts = torch.bincount(torch.tensor(tokens), minlength=v).float() / trials
    want = torch.softmax(_filter(logits / params.temperature, params), dim=-1)
    assert (counts - want).abs().max() < 0.01, (counts.topk(8), want.topk(8))


def test_rows_of_both_paths_keep_their_places_and_seeds_repeat():
    torch.manual_seed(4)
    v = 200
    logits = torch.randn(4, v) * 2
    plain = SamplingParams(temperature=0)
    sampled = SamplingParams(temperature=1.0, top_k=5, seed=7)
    penalised = SamplingParams(temperature=0, repetition_penalty=1.5)
    wide = SamplingParams(temperature=1.0, top_k=0, seed=8)
    assert on_device(RowState(sampled, [1], [], None)) and not on_device(RowState(penalised, [1], [], None))
    assert not on_device(RowState(wide, [1], [], None)) and KMAX == 64

    def run():
        rows = [RowState(plain, [1], [], None),
                RowState(sampled, [1], [], torch.Generator().manual_seed(sampled.seed)),
                RowState(penalised, [int(logits[2].argmax())], [], None),
                RowState(wide, [1], [], torch.Generator().manual_seed(wide.seed))]
        return sample(logits.clone(), rows)[0]

    first = run()
    assert first[0] == int(logits[0].argmax())
    assert first[1] in torch.topk(logits[1], 5).indices.tolist()
    penalised_logits = logits[2].clone()
    top = int(penalised_logits.argmax())
    penalised_logits[top] = penalised_logits[top] / 1.5 if penalised_logits[top] > 0 else penalised_logits[top] * 1.5
    assert first[2] == int(penalised_logits.argmax())
    assert run() == first


def test_draw_keeps_the_distribution_and_skips_masked_tokens():
    from seventy.engine.sampling import draw

    torch.manual_seed(5)
    v, trials = 50, 30000
    logits = torch.randn(v) * 2
    logits[::7] = float("-inf")
    gen = torch.Generator().manual_seed(11)
    tokens = torch.tensor([draw(logits, gen) for _ in range(trials)])
    counts = torch.bincount(tokens, minlength=v).float() / trials
    assert counts[::7].sum() == 0
    assert (counts - torch.softmax(logits, dim=-1)).abs().max() < 0.01


def test_a_uniform_number_at_the_top_picks_a_kept_token():
    """The cumulative sum of the kept probabilities can end below 1 in FP32; a uniform number above that end (u = 1,
    the bound of the uniform numbers) picks the last kept token, not a token after it (sample_top: a token outside
    top_k, or one that a grammar mask refuses)."""
    from seventy.engine.sampling import sample_top

    g = torch.Generator().manual_seed(6)
    b, v = 256, 500
    logits = torch.randn(b, v, generator=g) * 2
    logits[:, ::3] = float("-inf")
    top_k = torch.randint(2, 21, (b,), generator=g).float()
    settings = torch.stack([torch.full((b,), 0.8), top_k, torch.ones(b), torch.zeros(b), torch.ones(b)])
    tokens, _ = sample_top(logits, settings, whole_vocab=False)
    for i in range(b):
        kept = torch.topk(logits[i], int(top_k[i])).indices
        assert int(tokens[i]) in kept.tolist() and logits[i, tokens[i]] > float("-inf"), i


def test_draw_at_the_top_takes_the_last_token_with_probability(monkeypatch):
    """draw with u = 1 (the bound of the uniform numbers): the last token with probability, not a masked token after
    it."""
    from seventy.engine import sampling

    logits = torch.full((40,), float("-inf"))
    logits[[3, 9, 17]] = torch.tensor([0.5, 1.5, -0.25])
    monkeypatch.setattr(sampling.torch, "rand", lambda *a, **k: torch.tensor(1.0))
    assert sampling.draw(logits, None) == 17
