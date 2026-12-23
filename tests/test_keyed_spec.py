"""Keyed sampling in the device acceptance of speculative steps (device_accept_top, the whole-vocabulary path of
full_vocab_step, and their kernels): a seeded sampled row gets the tokens of the host sampler at every position,
from steps without drafts and from verify steps with any drafts."""

import pytest
import torch

from seventy.engine import noise, spec
from seventy.engine.sampling import KMAX, RowState, SamplingParams, sample
from seventy.engine.spec import (FullVocab, cut_at_stops, device_accept_top, full_vocab_step, keyed_token,
                                 keyed_vocab_best, top_of)

V = 700


def _logits(seq: list[int], v: int = V) -> torch.Tensor:
    g = torch.Generator().manual_seed(hash(tuple(seq)) % 2**31)
    return torch.randn(v, generator=g) * 2.5


def _step(params: SamplingParams, rows: torch.Tensor, drafts: list[int], position: int, wide: bool,
          device: str = "cpu") -> tuple[int, list[int]]:
    """One speculative step of one keyed sequence on the device paths: rows [k + 1, vocab] of logits, drafts [k]."""
    k = len(drafts)
    logits = rows[None].to(device)
    pred, vals, idx = top_of(logits)
    d = torch.tensor([drafts], dtype=torch.long, device=device).view(1, k)
    q = torch.zeros(1, k, 1, device=device)
    cand = d[..., None].clone()
    temp = torch.tensor([params.temperature], device=device)
    top_k = torch.tensor([KMAX if wide else params.top_k], device=device)
    top_p = torch.tensor([params.top_p], device=device)
    min_p = torch.tensor([params.min_p], device=device)
    keys = torch.tensor([[1, noise.key_of(params.seed), position]], device=device)
    u_a, u_r = torch.zeros(1, k, device=device), torch.zeros(1, k + 1, device=device)
    stop, limit = torch.full((1, 8), -1, device=device), torch.tensor([k + 1], device=device)
    n, new = device_accept_top(pred, vals, idx, d, q, cand, temp, top_k, top_p, min_p, u_a, u_r, keys)
    n = cut_at_stops(n, new, stop, limit)
    if wide:
        local = logits.view(k + 1, -1).float()
        row_keys = torch.stack((keys[:, 0].repeat(k + 1), keys[:, 1].repeat(k + 1),
                                position + torch.arange(k + 1, device=device)), -1)
        fv = FullVocab(temp.repeat(k + 1), min_p.repeat(k + 1), torch.cat((d[0], d.new_full((1,), -1))),
                       keys=row_keys)
        fv.measure(local, (0, local.shape[1]), local.max(-1).values, None)
        n, new = full_vocab_step(fv, d, q, cand, u_a, u_r, stop, limit, temp, n, new, keys)
    n = int(n[0])
    return n, new[0, : n + 1].tolist()


CASES = [(SamplingParams(temperature=1.0, top_k=12, seed=31), False),
         (SamplingParams(temperature=0.8, top_k=40, top_p=0.9, seed=32), False),
         (SamplingParams(temperature=1.0, top_k=0, seed=33), True),
         (SamplingParams(temperature=1.2, top_k=0, min_p=0.02, seed=34), True)]


@pytest.mark.parametrize("params,wide", CASES)
def test_keyed_tokens_of_the_device_paths_are_the_host_tokens(params, wide):
    prompt = [3, 1, 4]
    for i in range(40):
        seq = prompt + list(range(i))
        rows = _logits(seq)[None]
        n, new = _step(params, rows, [], len(seq), wide)
        want = keyed_token(rows[0], RowState(params, prompt, list(range(i)), None), ())
        assert (n, new) == (0, [want]), (i, new, want)


def _plain(params: SamplingParams, prompt: list[int], steps: int) -> list[int]:
    out: list[int] = []
    for _ in range(steps):
        out.append(sample(_logits(prompt + out)[None], [RowState(params, prompt, out, None)])[0][0])
    return out


@pytest.mark.parametrize("params,wide", CASES)
def test_verify_steps_on_the_device_give_the_tokens_of_plain_steps(params, wide):
    prompt, steps = [2, 7], 50
    want = _plain(params, prompt, steps)
    for trial in range(3):
        rng = torch.Generator().manual_seed(100 + trial)
        out: list[int] = []
        while len(out) < steps:
            k = int(torch.randint(0, 6, (), generator=rng))
            seq = prompt + out
            drafts: list[int] = []
            for _ in range(k):
                guess = sample(_logits(seq + drafts)[None], [RowState(params, prompt, out + drafts, None)])[0][0]
                drafts.append(guess if torch.rand((), generator=rng) < 0.7 else
                              int(torch.randint(0, V, (), generator=rng)))
            rows = torch.stack([_logits(seq + drafts[:i]) for i in range(k + 1)])
            _, new = _step(params, rows, drafts, len(seq), wide)
            out += new
        assert out[:steps] == want, (params, trial)


def test_rows_without_a_key_keep_rejection_sampling():
    torch.manual_seed(5)
    b, k = 6, 3
    logits = torch.randn(b, k + 1, 200) * 2
    pred, vals, idx = top_of(logits)
    drafts = torch.randint(0, 200, (b, k))
    q, cand = torch.ones(b, k, 1), drafts[..., None].clone()
    temp, top_k = torch.ones(b), torch.full((b,), 20)
    top_p, min_p = torch.ones(b), torch.zeros(b)
    u_a, u_r = torch.rand(b, k), torch.rand(b, k + 1)
    plain = device_accept_top(pred, vals, idx, drafts, q, cand, temp, top_k, top_p, min_p, u_a, u_r)
    keys = torch.zeros(b, 3, dtype=torch.long)
    keys[::2] = torch.tensor([1, 77, 9])
    mixed = device_accept_top(pred, vals, idx, drafts, q, cand, temp, top_k, top_p, min_p, u_a, u_r, keys)
    assert torch.equal(mixed[0][1::2], plain[0][1::2]) and torch.equal(mixed[1][1::2], plain[1][1::2])


@pytest.mark.gpu
def test_keyed_kernels_match_the_torch_steps(monkeypatch):
    from seventy.ops import kernels, kernels_available

    if not torch.cuda.is_available() or not kernels_available():
        pytest.skip("needs CUDA and the kernel library")
    g = torch.Generator().manual_seed(6)
    b, k, v = 96, 4, 5000
    logits = (torch.randn(b, k + 1, v, generator=g) * 3).cuda()
    pred, vals, idx = top_of(logits)
    drafts = idx[:, :k, 0].clone()
    flip = torch.rand(b, k, generator=g) < 0.3
    drafts[flip.cuda()] = idx[:, :k, 3][flip.cuda()]
    q = torch.softmax(torch.randn(b, k, 8, generator=g), -1).cuda()
    cand = torch.randint(0, v, (b, k, 8), generator=g).cuda()
    cand[..., 0] = drafts
    temp = (torch.rand(b, generator=g) + 0.4).cuda()
    temp[::7] = 0
    top_k = torch.randint(1, KMAX + 1, (b,), generator=g).cuda()
    top_p = torch.where(torch.rand(b, generator=g) < 0.5, 1.0, 0.9).cuda()
    min_p = torch.where(torch.rand(b, generator=g) < 0.5, 0.0, 0.03).cuda()
    u_a, u_r = torch.rand(b, k, generator=g).cuda(), torch.rand(b, k + 1, generator=g).cuda()
    keys = torch.stack((torch.arange(b) % 3 != 0, torch.randint(-2**40, 2**40, (b,), generator=g),
                        torch.randint(0, 9000, (b,), generator=g)), -1).long().cuda()
    stop, limit = torch.full((b, 8), -1, device="cuda"), torch.full((b,), k + 1, device="cuda")
    want = device_accept_top(pred, vals, idx, drafts, q, cand, temp, top_k, top_p, min_p, u_a, u_r, keys)
    want_n = cut_at_stops(want[0], want[1], stop, limit)
    got = kernels.spec_accept(pred, vals, idx, drafts, q, cand, temp, top_k, top_p, min_p, u_a, u_r, stop, limit,
                              keys)
    keyed = (keys[:, 0] > 0) & (temp > 0)
    assert torch.equal(got[0][keyed], want_n[keyed])
    for i in torch.nonzero(keyed)[:, 0].tolist():
        n = int(want_n[i])
        assert got[1][i, : n + 1].tolist() == want[1][i, : n + 1].tolist()

    rows = b * (k + 1)
    local = logits.view(rows, v)
    row_keys = torch.stack((keys[:, 0].repeat_interleave(k + 1), keys[:, 1].repeat_interleave(k + 1),
                            (keys[:, 2:3] + torch.arange(k + 1, device="cuda")).view(-1)), -1)
    fv = FullVocab(temp.repeat_interleave(k + 1), min_p.repeat_interleave(k + 1),
                   torch.full((rows,), -1, device="cuda"), keys=row_keys)
    fv.measure(local, (0, v), local.max(-1).values, None)
    assert fv.on_kernels
    best, token = keyed_vocab_best(fv)
    monkeypatch.setattr(spec, "FULL_KERNELS", False)
    assert not fv.on_kernels
    ref_best, ref_token = keyed_vocab_best(fv)
    on = (fv.keys[:, 0] > 0) & (fv.temp > 0)
    assert int(on.sum()) > 100 and bool((token[~on] == noise.BIG_ID).all())
    assert torch.equal(token, ref_token)
    assert torch.equal(best, ref_best)


def test_speculative_rows_of_seeded_requests_draw_nothing_from_the_generator():
    """Engine._spec_rows: a seeded sampled request gets the same keys for a step without drafts and for a verify step,
    and its generator stays untouched (before, the option decided how many numbers it drew)."""
    from types import SimpleNamespace

    from seventy.engine.engine import Engine
    from seventy.engine.spec_graphs import PLAIN

    def rows_for(option: int, seed):
        gen = torch.Generator().manual_seed(5)
        params = SamplingParams(temperature=0.9, top_k=20, seed=seed, max_tokens=64)
        r = SimpleNamespace(params=params, prompt=[1, 2, 3], output=[4, 5], draft=[6, 7, 8], draft_conf=None,
                            draft_q=torch.ones(3, 2), draft_cand=torch.zeros(3, 2, dtype=torch.long), last_token=5,
                            rope_delta=0, slot=0, blocks=[0], id="r", blocks_epoch=0, generator=gen, pen_slot=None,
                            pen_len=-1, length=5, grammar=None)
        graphs = SimpleNamespace(bucket=lambda n: 1, choose=lambda n, confs, drafts: option, block=4, top=2)
        eng = Engine.__new__(Engine)
        eng.runner = SimpleNamespace(spec_graphs=graphs)
        eng.eos = (0,)
        eng.config = SimpleNamespace(max_model_len=4096)
        rows, chosen, _ = eng._spec_rows([SimpleNamespace(request=r, start=4)])
        return rows[0], chosen, torch.rand(1, generator=gen)

    plain, chosen, after_plain = rows_for(PLAIN, 9)
    verify, chosen_v, after_verify = rows_for(4, 9)
    assert (chosen, chosen_v) == (PLAIN, 4)
    assert plain["keys"] == verify["keys"] == (1, 9, 5)
    assert torch.equal(after_plain, after_verify) and torch.equal(after_plain, torch.rand(1, generator=torch.Generator(
        ).manual_seed(5)))
    assert all(plain.get(f) is None and verify.get(f) is None for f in ("u_accept", "u_residual", "u_gumbel"))
    unseeded, _, _ = rows_for(4, None)
    assert unseeded.get("keys") is None and unseeded["u_accept"].shape == (3,)


def _draft_noise_case(device: str):
    g = torch.Generator().manual_seed(8)
    b, n, c = 5, 7, 16
    ids = torch.randint(0, 150000, (b, n, c), generator=g).to(device)
    keys = torch.tensor([[1, 11, 40], [0, 0, 0], [1, -3, 7], [0, 5, 9], [1, 2**50, 100]]).to(device)
    accepted = torch.tensor([0, 2, 3, 1, 6]).to(device)
    u = torch.rand(b, n + 1, c, generator=g).to(device)
    return ids, keys, accepted, u


def test_draft_noise_keys_each_candidate_by_its_position_and_token():
    ids, keys, accepted, u = _draft_noise_case("cpu")
    got = noise.draft_noise(ids, keys, accepted, u)
    for row in range(ids.shape[0]):
        for j in range(ids.shape[1]):
            if keys[row, 0]:
                pos = int(keys[row, 2] + accepted[row]) + 1 + j
                want = noise.gumbel(keys[row, 1], torch.tensor(pos), ids[row, j])
            else:
                want = -torch.log(-torch.log(u[row, j]))
            assert torch.equal(got[row, j], want), (row, j)


@pytest.mark.gpu
def test_draft_noise_kernel_matches_the_reference(monkeypatch):
    from seventy.ops import kernels_available

    if not torch.cuda.is_available() or not kernels_available():
        pytest.skip("needs CUDA and the kernel library")
    ids, keys, accepted, u = _draft_noise_case("cuda")
    got = noise.draft_noise(ids, keys, accepted, u)
    monkeypatch.setattr("seventy.ops.kernels_available", lambda: False)
    want = noise.draft_noise(ids, keys, accepted, u)
    keyed = keys[:, 0] > 0
    assert torch.equal(got[keyed], want[keyed])
    assert torch.allclose(got[~keyed], want[~keyed], rtol=0, atol=0)


def test_a_seeded_row_of_the_sampler_chain_keeps_the_chain_in_verify_steps(monkeypatch):
    """A seeded row of llama.cpp's sampler chain (here mirostat 2) has no key: sample() takes the chain for it, so a
    verify step (spec.accept) does too, not the keyed token."""
    from seventy.engine import chain

    params = SamplingParams(temperature=0.8, seed=7, mirostat=2)
    assert chain.uses_chain(params)
    row = RowState(params, [1, 2, 3], [], torch.Generator().manual_seed(7), state={})
    assert row.key is None
    monkeypatch.setattr(spec, "keyed_token", lambda *a: pytest.fail("keyed token for a chain row"))
    taken = []
    real = spec._target
    monkeypatch.setattr(spec, "_target", lambda logits, r, eos: taken.append(r.params) or real(logits, r, eos))
    rows = torch.stack([_logits([1, 2, 3]), _logits([1, 2, 3, 4])])
    n, new = spec.accept(rows, [4], torch.ones(1, 1), torch.tensor([[4]]), row, ())
    assert taken and len(new) == n + 1


def test_the_noise_of_one_draft_is_its_part_of_the_block_noise():
    """The speculative graphs give a drafter its Gumbel noise as a function of the candidate ids and the first draft
    index (Inkling 2's Markov candidates are known one draft at a time): the noise of draft i alone, draft_noise with
    the accepted count + i and the uniform numbers from i on, equals draft i's part of the noise of the whole block,
    for keyed and plain rows."""
    g = torch.Generator().manual_seed(3)
    ids = torch.randint(0, 5000, (2, 4, 3), generator=g)
    keys = torch.tensor([[1, noise.key_of(11), 40], [0, 0, 0]])
    accepted = torch.tensor([2, 1])
    u = torch.rand(2, 5, 3, generator=g)
    whole = noise.draft_noise(ids, keys, accepted, u)
    for i in range(4):
        assert torch.equal(noise.draft_noise(ids[:, i : i + 1], keys, accepted + i, u[:, i:]), whole[:, i : i + 1])
