"""llama.cpp's sampler chain on the host (seventy.engine.chain) against a reference written here from llama.cpp's
src/llama-sampler.cpp (MIT License, the ggml authors): each sampler on a list of (token, logit) candidates as
llama.cpp keeps them, and the chain in the order of `samplers`. Also the vLLM token fields of the host path
(allowed_token_ids, bad_words, logprob_token_ids, repetition_detection) and that every such request leaves the
CUDA-graph paths."""

import math
import random

import pytest
import torch

from seventy.engine import chain
from seventy.engine.sampling import (RowState, SamplingParams, bad_word_bans, chain_target, host_only, on_device,
                                     prepare, repeats, sample)
from seventy.engine.spec import accept


def _softmax(cands):
    top = max(l for _, l in cands)
    if top == -math.inf:
        return [1.0 / len(cands)] * len(cands)
    e = [math.exp(l - top) for _, l in cands]
    s = sum(e)
    return [x / s for x in e]


def _sorted(cands):
    return sorted(cands, key=lambda c: (-c[1], c[0]))


def ref_top_k(cands, k):
    return cands if k <= 0 else _sorted(cands)[: min(k, len(cands))]


def ref_top_p(cands, p, min_keep):
    if p >= 1.0:
        return cands
    cands = _sorted(cands)
    probs, cum = _softmax(cands), 0.0
    for i, q in enumerate(probs):
        cum += q
        if cum >= p and i + 1 >= min_keep:
            return cands[: i + 1]
    return cands


def ref_min_p(cands, p, min_keep):
    if p <= 0.0 or not cands:
        return cands
    cands = _sorted(cands)
    floor = cands[0][1] + math.log(p)
    i = 1
    while i < len(cands) and not (cands[i][1] < floor and i >= min_keep):
        i += 1
    return cands[:i]


def ref_typical(cands, p, min_keep):
    if p >= 1.0:
        return cands
    cands = _sorted(cands)
    probs = _softmax(cands)
    entropy = -sum(q * math.log(q) for q in probs if q > 0)
    shifted = [abs(-math.log(q) - entropy) if q > 0 else math.inf for q in probs]
    order = sorted(range(len(cands)), key=lambda i: shifted[i])
    cum, last = 0.0, len(order)
    for i, idx in enumerate(order):
        cum += probs[idx]
        if cum > p and (min_keep == 0 or i >= min_keep - 1):
            last = i + 1
            break
    return [cands[i] for i in order[:last]]


def ref_temp(cands, t):
    if t <= 0:
        best = max(range(len(cands)), key=lambda i: (cands[i][1], -cands[i][0]))
        return [(tok, l if i == best else -math.inf) for i, (tok, l) in enumerate(cands)]
    return [(tok, l / t) for tok, l in cands]


def ref_temp_ext(cands, t, delta, exponent):
    if delta <= 0:
        return ref_temp(cands, t)
    if len(cands) <= 1:
        return cands
    lo, hi = max(0.0, t - delta), t + delta
    probs = _softmax(cands)
    entropy = -sum(q * math.log(q) for q in probs if q > 0)
    return ref_temp(cands, lo + (hi - lo) * (entropy / math.log(len(cands))) ** exponent)


def ref_xtc(cands, p, threshold, min_keep, chance):
    if p <= 0 or threshold > 0.5 or len(cands) < 2 or chance > p:
        return cands
    cands = _sorted(cands)
    probs = _softmax(cands)
    pos_last = 0
    for i, q in enumerate(probs):
        if q >= threshold:
            pos_last = i
        else:
            break
    if len(cands) - pos_last >= min_keep and pos_last > 0:
        return cands[pos_last:]
    return cands


def ref_top_n_sigma(cands, n):
    if n <= 0 or len(cands) <= 1:
        return cands
    valid = [l for _, l in cands if l != -math.inf]
    top, mean = max(valid), sum(valid) / len(valid)
    std = math.sqrt(sum((l - mean) ** 2 for l in valid) / len(valid))
    return [(t, -math.inf if l < top - n * std else l) for t, l in cands]


def ref_penalties(cands, context, last_n, repeat, freq, present):
    window = context[-last_n:]
    counts = {}
    for t in window:
        counts[t] = counts.get(t, 0) + 1
    out = []
    for t, l in cands:
        c = counts.get(t, 0)
        if c:
            l = l * repeat if l <= 0 else l / repeat
            l -= c * freq + present
        out.append((t, l))
    return out


def ref_dry(cands, context, mult, base, allowed, last_n, breakers):
    """DRY by its definition, without the Z-algorithm: for each position of the window, the longest run that ends
    there and also ends the window (at most the breaker limit); the next token extends it."""
    last = context[-last_n:] if last_n > 0 else list(context)
    n = len(last)
    if mult == 0 or base < 1 or last_n == 0 or n <= allowed:
        return cands
    heads = {}
    for h, tail in breakers:
        heads.setdefault(h, []).append(tail)
    rep_limit = n
    for i in range(n):
        tok = last[n - 1 - i]
        if tok not in heads:
            continue
        best = -1
        for tail in heads[tok]:
            if best < len(tail) <= i and all(tail[o] == last[n - 1 - (i - o - 1)] for o in range(len(tail))):
                best = len(tail)
        if best >= 0:
            rep_limit = i - best
            break
    if rep_limit < allowed:
        return cands
    longest = {}
    for j in range(n - 1):
        m = 0
        while m <= j and last[j - m] == last[n - 1 - m]:
            m += 1
        m = min(m, rep_limit)
        if m >= allowed:
            tok = last[j + 1]
            longest[tok] = max(longest.get(tok, -1), m)
    top = int(88.7228391 / math.log(base)) if base > 1.000001 else 0
    out = []
    for t, l in cands:
        if t in longest and () not in heads.get(t, []):
            e = longest[t] - allowed
            if top > 0 and e > top:
                e = top
            l -= mult * base ** e
        out.append((t, l))
    return out


def _dist(cands, vocab):
    """The final distribution of a candidate list over the vocabulary (llama.cpp's dist sampler)."""
    out = [0.0] * vocab
    for (t, _), q in zip(cands, _softmax(cands)):
        out[t] = q
    return torch.tensor(out)


def _row(seed=0, prompt=(), output=(), **kw):
    return RowState(SamplingParams(**kw), list(prompt), list(output), torch.Generator().manual_seed(seed), state={})


def _logits(seed, vocab=40, scale=3.0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(vocab, generator=g) * scale


def _chain_ref(x, row, chance=None):
    """The reference chain of a row (no mirostat), as llama.cpp's common_sampler_init builds it."""
    p = row.params
    cands = list(enumerate(x.tolist()))
    context = row.prompt + row.output
    for name in p.samplers or chain.DEFAULT_ORDER:
        if name == "penalties":
            if p.penalty_last_n:
                n = len(context) if p.penalty_last_n < 0 else p.penalty_last_n
                cands = ref_penalties(cands, context, n, p.repetition_penalty, p.frequency_penalty,
                                      p.presence_penalty)
        elif name == "dry":
            cands = ref_dry(cands, context, p.dry_multiplier, p.dry_base, p.dry_allowed_length, p.dry_penalty_last_n,
                            p.dry_breakers)
        elif name == "top_n_sigma":
            cands = ref_top_n_sigma(cands, p.top_n_sigma)
        elif name == "top_k":
            cands = ref_top_k(cands, p.top_k)
        elif name == "typ_p":
            cands = ref_typical(cands, p.typical_p, p.min_keep)
        elif name == "top_p":
            cands = ref_top_p(cands, p.top_p, p.min_keep)
        elif name == "min_p":
            cands = ref_min_p(cands, p.min_p, p.min_keep)
        elif name == "xtc":
            cands = ref_xtc(cands, p.xtc_probability, p.xtc_threshold, p.min_keep, chance)
        elif name == "temperature":
            cands = ref_temp_ext(cands, p.temperature, p.dynatemp_range, p.dynatemp_exponent)
    return _dist(cands, len(x))


SETTINGS = [
    dict(temperature=0.8, top_k=12, top_p=0.9, min_p=0.05, typical_p=0.7),
    dict(temperature=1.3, top_p=0.95, min_keep=5, typical_p=0.5),
    dict(temperature=0.7, top_n_sigma=1.0),
    dict(temperature=1.0, top_n_sigma=0.5, top_k=20, min_p=0.02),
    dict(temperature=1.0, dynatemp_range=0.5, dynatemp_exponent=1.5, min_p=0.01),
    dict(temperature=0.0, typical_p=0.9),
    dict(temperature=0.9, min_p=0.3, min_keep=4),
    dict(temperature=1.0, typical_p=0.2, samplers=("temperature", "typ_p", "top_k"), top_k=3),
    dict(temperature=0.5, top_p=0.5, samplers=("top_p",)),
]


@pytest.mark.parametrize("i", range(len(SETTINGS)))
def test_chain_matches_the_reference(i):
    for seed in range(20):
        x = _logits(seed)
        row = _row(**SETTINGS[i])
        got = chain.target(x.clone(), row, lambda v, r: v).probs
        want = _chain_ref(x, row)
        assert torch.allclose(got, want, atol=1e-5), (seed, got, want)


def test_xtc_matches_the_reference():
    """XTC draws its chance from the row's generator: the reference takes the same number."""
    for seed in range(30):
        x = _logits(seed, scale=1.0)
        kw = dict(temperature=1.0, xtc_probability=0.6, xtc_threshold=0.05, min_keep=2)
        row = _row(seed, **kw)
        chance = float(torch.rand((), generator=torch.Generator().manual_seed(seed)))
        got = chain.target(x.clone(), row, lambda v, r: v).probs
        assert torch.allclose(got, _chain_ref(x, _row(seed, **kw), chance), atol=1e-5), seed


def test_llama_penalties_count_the_prompt_and_the_window():
    """repeat_last_n: the penalties count the last n tokens of the prompt and the output (llama.cpp feeds the prompt
    to its sampler), not the output alone (vLLM)."""
    x = _logits(3)
    row = _row(prompt=[1, 2, 3, 3], output=[4, 3, 5], penalty_last_n=4, repetition_penalty=1.3,
               frequency_penalty=0.2, presence_penalty=0.1, temperature=1.0, samplers=("penalties",))
    got = chain.target(x.clone(), row, lambda v, r: __import__("seventy.engine.sampling", fromlist=["penalize"])
                       .penalize(v, r)).probs
    cands = ref_penalties(list(enumerate(x.tolist())), [1, 2, 3, 3, 4, 3, 5], 4, 1.3, 0.2, 0.1)
    assert torch.allclose(got, _dist(cands, len(x)), atol=1e-6)


def test_dry_matches_its_definition():
    rnd = random.Random(5)
    breakers = ((7, ()), (8, (9,)))
    for trial in range(200):
        context = [rnd.randrange(10) for _ in range(rnd.randrange(3, 60))]
        kw = dict(temperature=1.0, dry_multiplier=0.8, dry_base=1.75, dry_allowed_length=rnd.randrange(0, 4),
                  dry_penalty_last_n=rnd.choice([-1, 16, 40]), dry_breakers=breakers, samplers=("dry",))
        row = _row(prompt=context[:5], output=context[5:], **kw)
        x = _logits(trial, vocab=12)
        got = chain.target(x.clone(), row, lambda v, r: v).probs
        assert torch.allclose(got, _chain_ref(x, row), atol=1e-6), (trial, context)


def test_dry_breaker_tokens():
    """A token whose text holds a breaker is a head without a tail; a token that ends with the start of a breaker is
    a head with the tokens of the rest (llama.cpp's get_overlapping_token_sequences)."""
    words = ["a", "b\n", "x:", "c", "y", ":z"]
    encode = {"": [], ":": [2]}
    got = chain.dry_breakers([":", "\n"], words, lambda s: encode.get(s, [99]))
    assert set(got) == {(2, ()), (5, ()), (1, ())}
    got = chain.dry_breakers(["ab"], ["xa", "b", "ab", "zab"], lambda s: {"b": [1]}[s])
    assert set(got) == {(0, (1,)), (2, ()), (3, ())}


def test_mirostat_2_and_its_state():
    x = _logits(7)
    row = _row(temperature=1.0, mirostat=2, mirostat_tau=3.0, mirostat_eta=0.2)
    t = chain.target(x.clone(), row, lambda v, r: v)
    mu = 6.0
    cands = _sorted(list(enumerate(x.tolist())))
    probs = _softmax(cands)
    size = next((i for i, q in enumerate(probs) if -math.log2(q) > mu), len(cands))
    want = _dist(cands[: max(size, 1)], len(x))
    assert torch.allclose(t.probs, want, atol=1e-6)
    token = int(want.argmax())
    t.take(token)
    assert row.state["mu"] == pytest.approx(mu - 0.2 * (-math.log2(float(want[token])) - 3.0))
    t2 = chain.target(x.clone(), row, lambda v, r: v)
    size = next((i for i, q in enumerate(probs) if -math.log2(q) > row.state["mu"]), len(cands))
    assert torch.allclose(t2.probs, _dist(cands[: max(size, 1)], len(x)), atol=1e-6)


def test_mirostat_1_keeps_an_estimated_top_k():
    x = torch.log(torch.tensor([1.0 / (i + 1) ** 1.2 for i in range(200)]))
    row = _row(temperature=1.0, mirostat=1, mirostat_tau=5.0, mirostat_eta=0.1)
    t = chain.target(x.clone(), row, lambda v, r: v)
    probs = torch.softmax(x, -1).tolist()
    ti = [math.log((i + 2) / (i + 1)) for i in range(99)]
    bi = [math.log(probs[i] / probs[i + 1]) for i in range(99)]
    s_hat = sum(a * b for a, b in zip(ti, bi)) / sum(a * a for a in ti)
    eps = s_hat - 1
    k = int(((eps * 2 ** 10.0) / (1 - 200 ** (-eps))) ** (1 / s_hat))
    assert int((t.probs > 0).sum()) == max(1, min(k, 200))


def test_adaptive_p_state():
    x = _logits(11)
    row = _row(temperature=1.0, adaptive_target=0.3, adaptive_decay=0.5, samplers=("temperature", "adaptive_p"))
    t = chain.target(x.clone(), row, lambda v, r: v)
    original = torch.softmax(x, -1)
    adapted = 2 * 0.3 - (0.3 / 0.5) / (1 / 0.5)
    dist = ((original - adapted) / 0.3).abs()
    want = torch.softmax(5.0 - 10.0 * dist * dist / (1 + dist), -1)
    assert torch.allclose(t.probs, want, atol=1e-6)
    t.take(3)
    assert row.state["weighted"] == pytest.approx(float(original[3]) + 0.5 * 0.6)
    assert row.state["total"] == pytest.approx(1 + 0.5 * 2.0)


def test_sampler_names():
    assert chain.sampler_order(["top-k", "temp", "minp", "nucleus"]) == ("top_k", "temperature", "min_p", "top_p")
    assert chain.sampler_order("kyptx") == ("top_k", "typ_p", "top_p", "temperature", "xtc")
    for bad in (["infill"], "i", ["nope"], "q", [1]):
        with pytest.raises(ValueError):
            chain.sampler_order(bad)


def test_sample_draws_from_the_chain():
    """sample() draws a chain row's token from the chain's distribution (counts over many draws)."""
    x = _logits(2, vocab=8, scale=1.0)
    kw = dict(temperature=1.0, typical_p=0.8)
    want = chain.target(x.clone(), _row(**kw), lambda v, r: v).probs
    counts = torch.zeros(8)
    gen = torch.Generator().manual_seed(1)
    for _ in range(4000):
        row = RowState(SamplingParams(**kw), [], [], gen, state={})
        t, _ = sample(x[None].clone(), [row])
        counts[t[0]] += 1
    assert (want[counts > 0] > 0).all()
    assert torch.allclose(counts / counts.sum(), want, atol=0.03)


def test_spec_accept_takes_the_chain():
    """A greedy chain row (temperature 0) in the host verify path accepts the drafts that are the chain's argmax."""
    x = torch.stack([_logits(s, vocab=16) for s in range(3)])
    row = _row(temperature=0.0, typical_p=0.9)
    best = [int(chain_target(x[i], row, ()).probs.argmax()) for i in range(3)]
    q = torch.ones(2, 1)
    n, new = accept(x, best[:2], q, torch.tensor([[best[0]], [best[1]]]), row, ())
    assert n == 2 and new == best


def test_host_path_fields_leave_the_graphs():
    from seventy.engine.spec_graphs import eligible, not_eligible

    for kw in (dict(typical_p=0.9), dict(mirostat=2), dict(dry_multiplier=0.5), dict(samplers=("top_k",)),
               dict(penalty_last_n=64), dict(allowed_token_ids=(1, 2)), dict(bad_words=((3,),)),
               dict(logprob_token_ids=(1,), logprobs=1), dict(min_keep=2), dict(xtc_probability=0.5),
               dict(top_n_sigma=1.0), dict(dynatemp_range=0.3)):
        p = SamplingParams(temperature=0.0, **kw)
        assert host_only(p) is not None, kw
        assert not on_device(RowState(p, [], [], None)), kw
        assert not eligible(p) and not_eligible(p) == "host_only", kw
    assert host_only(SamplingParams(temperature=0.7, top_k=20, adaptive_target=0.5)) is None


def test_allowed_tokens_and_bad_words():
    x = torch.zeros(10)
    row = RowState(SamplingParams(allowed_token_ids=(2, 5)), [], [], None)
    assert torch.isfinite(prepare(x.clone(), row)).nonzero().flatten().tolist() == [2, 5]
    p = SamplingParams(bad_words=((4,), (1, 2, 3), (7, 8)))
    assert bad_word_bans(p, []) == [4]
    assert bad_word_bans(p, [0, 1, 2]) == [4, 3]
    assert bad_word_bans(p, [7]) == [4, 8]
    x = prepare(torch.zeros(10), RowState(p, [], [1, 2], None))
    assert x[3] == -math.inf and x[4] == -math.inf and x[8] == 0


def test_logprob_token_ids():
    x = _logits(4, vocab=10)
    row = RowState(SamplingParams(temperature=0.0, logprobs=0, logprob_token_ids=(3, 7)), [], [], None)
    _, lps = sample(x[None].clone(), [row])
    want = torch.log_softmax(x, -1)
    assert [t for t, _ in lps[0].top] == [3, 7]
    assert [v for _, v in lps[0].top] == pytest.approx([float(want[3]), float(want[7])])


def test_repetition_detection_as_vllm():
    assert repeats([1, 2, 1, 2, 1, 2], 2, 0, 3)
    assert not repeats([1, 2, 1, 2, 1, 2], 2, 0, 4)
    assert repeats([5, 5, 5], 3, 1, 3) and not repeats([5, 5], 3, 1, 3)
    assert not repeats([1, 2, 3, 1, 2, 4], 3, 1, 2)
    assert repeats([9, 1, 2, 3, 1, 2, 3], 3, 2, 2)
    assert not repeats([1, 1, 1, 1], 0, 0, 2) and not repeats([1, 1, 1], 2, 3, 2)
