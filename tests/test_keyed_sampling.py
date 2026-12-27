"""Keyed sampling (seventy.engine.noise): a sampled request with a seed gets the same tokens from steps without drafts
and from verify steps with any drafts, whatever random numbers its generator gave before, and keeps the target's
distribution."""

import pytest
import torch

from seventy.engine import noise, spec
from seventy.engine.sampling import RowState, SamplingParams, _filter, sample, sample_top
from seventy.engine.spec import accept


def test_uniform_numbers_are_in_the_open_interval_and_flat():
    key = torch.tensor(noise.key_of(-5))
    u = noise.uniform(key, torch.arange(4000)[:, None], torch.arange(50)[None, :])
    assert u.dtype == torch.float32 and float(u.min()) > 0 and float(u.max()) < 1
    assert abs(float(u.mean()) - 0.5) < 0.005
    hist = torch.histc(u, bins=10, min=0, max=1) / u.numel()
    assert (hist - 0.1).abs().max() < 0.005
    other = noise.uniform(torch.tensor(noise.key_of(6)), torch.arange(4000)[:, None], torch.arange(50)[None, :])
    assert float((u == other).float().mean()) < 0.001


def test_keys_take_the_seed_modulo_two_to_the_64():
    assert noise.key_of(7) == 7 and noise.key_of(2**64 + 7) == 7
    assert noise.key_of(2**64 - 1) == -1 and noise.key_of(-1) == -1
    a = noise.uniform(torch.tensor(noise.key_of(2**40 + 3)), torch.tensor(9), torch.arange(8))
    b = noise.uniform(torch.tensor(noise.key_of(3)), torch.tensor(9), torch.arange(8))
    assert not torch.equal(a, b)


def test_keyed_picks_keep_the_distribution_of_the_kept_tokens():
    torch.manual_seed(1)
    v, trials = 40, 60000
    scores = torch.randn(v) * 1.5
    kept = torch.ones(v, dtype=torch.bool)
    kept[::5] = False
    ids = torch.arange(v)
    got = noise.pick(scores.expand(trials, v), ids.expand(trials, v), kept.expand(trials, v),
                     torch.full((trials,), noise.key_of(11)), torch.arange(trials))
    counts = torch.bincount(got, minlength=v).float() / trials
    want = torch.softmax(scores.masked_fill(~kept, float("-inf")), -1)
    assert counts[::5].sum() == 0
    assert (counts - want).abs().max() < 0.008, (counts.topk(5), want.topk(5))


def _row(params, out, gen=None):
    return RowState(params, [1, 2, 3], list(out), gen)


def test_seeded_tokens_do_not_depend_on_earlier_draws():
    torch.manual_seed(2)
    v = 300
    logits = torch.randn(1, v) * 2
    for params in (SamplingParams(temperature=0.8, top_k=20, seed=5),
                   SamplingParams(temperature=1.0, top_k=0, seed=5),
                   SamplingParams(temperature=1.0, top_k=0, top_p=0.9, seed=5),
                   SamplingParams(temperature=0.7, top_k=0, repetition_penalty=1.2, seed=5)):
        first = sample(logits, [_row(params, [4], torch.Generator().manual_seed(5))])[0]
        gen = torch.Generator().manual_seed(5)
        torch.rand(13, generator=gen)
        assert sample(logits, [_row(params, [4], gen)])[0] == first
        later = [sample(logits, [_row(params, [4] * n, None)])[0][0] for n in range(1, 40)]
        assert len(set(later)) > 3


def test_device_and_host_paths_give_the_same_keyed_token():
    torch.manual_seed(3)
    v, n = 500, 400
    logits = torch.randn(n, v) * 3
    for params in (SamplingParams(temperature=0.9, top_k=30, top_p=0.95, min_p=0.02, seed=8),
                   SamplingParams(temperature=1.3, top_k=12, seed=8)):
        rows = [_row(params, [0] * i) for i in range(n)]
        device = sample(logits, rows)[0]
        host = [noise.pick_vocab(_filter(noise.scaled(logits[i], params.temperature), params), rows[i].key,
                                 rows[i].position) for i in range(n)]
        assert device == host


def test_sample_top_takes_keyed_rows_and_leaves_the_others():
    torch.manual_seed(4)
    v = 200
    logits = torch.randn(3, v)
    settings = torch.tensor([[1.0, 1.0, 1.0], [10, 10, 10], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    plain, _ = sample_top(logits, settings)
    keys = torch.tensor([[0, 1, 0], [0, noise.key_of(9), 0], [0, 17, 0]])
    keyed, _ = sample_top(logits, settings, keys=keys)
    assert keyed[0] == plain[0] and keyed[2] == plain[2]
    top = torch.topk(logits[1], 10)
    want = noise.pick(top.values, top.indices, torch.ones(10, dtype=torch.bool), keys[1, 1], keys[2, 1])
    assert int(keyed[1]) == int(want)


class _Toy:
    """A target whose logits depend on the whole sequence (a hash of it), and a drafter that proposes the target's
    keyed token, its argmax or a random token."""

    def __init__(self, v: int, params: SamplingParams):
        self.v, self.params = v, params

    def logits(self, seq: list[int]) -> torch.Tensor:
        g = torch.Generator().manual_seed(hash(tuple(seq)) % 2**31)
        return torch.randn(self.v, generator=g) * 2.5

    def plain(self, prompt: list[int], steps: int) -> list[int]:
        out: list[int] = []
        for _ in range(steps):
            row = RowState(self.params, prompt, out, torch.Generator().manual_seed(len(out)))
            out.append(sample(self.logits(prompt + out)[None], [row])[0][0])
        return out

    def speculative(self, prompt: list[int], steps: int, rng: torch.Generator) -> list[int]:
        out: list[int] = []
        while len(out) < steps:
            k = int(torch.randint(0, 6, (), generator=rng))
            seq, drafts = prompt + out, []
            for _ in range(k):
                pick = int(torch.randint(0, 3, (), generator=rng))
                guess = RowState(self.params, prompt, out + drafts, None)
                row_logits = self.logits(seq + drafts)
                if pick == 0:
                    drafts.append(sample(row_logits[None], [guess])[0][0])
                elif pick == 1:
                    drafts.append(int(row_logits.argmax()))
                else:
                    drafts.append(int(torch.randint(0, self.v, (), generator=rng)))
            rows = torch.stack([self.logits(seq + drafts[:i]) for i in range(k + 1)])
            q = torch.ones(k, 1)
            cand = torch.tensor(drafts, dtype=torch.long)[:, None] if k else torch.zeros(0, 1, dtype=torch.long)
            n, new = accept(rows, drafts, q, cand, RowState(self.params, prompt, out,
                                                          torch.Generator().manual_seed(len(out) + 99)), ())
            out += new
        return out[:steps]


def test_verify_steps_give_the_tokens_of_plain_steps_for_seeded_rows():
    for params in (SamplingParams(temperature=1.0, top_k=0, seed=21),
                   SamplingParams(temperature=0.7, top_k=8, top_p=0.9, seed=22),
                   SamplingParams(temperature=1.0, top_k=0, presence_penalty=0.5, seed=23)):
        toy = _Toy(64, params)
        want = toy.plain([5, 6], 60)
        for trial in range(3):
            got = toy.speculative([5, 6], 60, torch.Generator().manual_seed(trial))
            assert got == want, (params, trial)


@pytest.mark.gpu
def test_whole_vocabulary_keyed_rows_take_one_launch_with_the_host_tokens(monkeypatch):
    """Seeded rows with a temperature and no filter (whole_vocab_keyed) get the keyed token of the host path
    (noise.pick_vocab over every finite logit) from one kernel launch for all of them, beside greedy, top_k and
    unseeded rows and alone, with logits far below the top and -inf logits. The host path does not run for them."""
    from seventy.engine import sampling
    from seventy.ops import kernels_available

    if not torch.cuda.is_available() or not kernels_available():
        pytest.skip("needs CUDA and the kernel library")
    g = torch.Generator().manual_seed(11)
    v, n = 201024, 24
    logits = torch.randn(n, v, generator=g) * 4
    logits[:, ::997] -= 400.0
    logits[:, 5::1013] = float("-inf")
    logits = logits.cuda()
    kinds = [SamplingParams(temperature=1.0, seed=3), SamplingParams(temperature=0.7, seed=-9),
             SamplingParams(temperature=1.6, seed=2**63 + 5), SamplingParams(temperature=0.0),
             SamplingParams(temperature=1.0, top_k=20, seed=4), SamplingParams(temperature=1.0)]
    rows = [_row(kinds[i % 6], [7] * i, torch.Generator().manual_seed(i)) for i in range(n)]
    whole = [i for i in range(n) if i % 6 < 3]
    want = [spec.keyed_token(logits[i], rows[i], ()) for i in whole]
    calls = []
    real = sampling.pick_vocab
    monkeypatch.setattr(sampling, "pick_vocab", lambda *a: calls.append(1) or real(*a))
    tokens = sample(logits, rows)[0]
    assert [tokens[i] for i in whole] == want
    assert sample(logits[whole].contiguous(), [rows[i] for i in whole])[0] == want
    assert not calls
