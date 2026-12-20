"""min_p without top_k (the sampling of Mistral 5 Nano's model card: temperature 1, top_p 1, min_p 0.005). Such a
row takes sample_top when the top KMAX logits hold every token that min_p keeps, else the host path; both keep the
distribution of _filter. On the CPU and, marked gpu, on a GPU."""

import math

import pytest
import torch

from seventy.engine.sampling import KMAX, RowState, SamplingParams, _filter, min_p_only, on_device, sample, sample_top


def _frequencies(logits: torch.Tensor, params: SamplingParams, trials: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(11)
    rows = [RowState(params, [1], [], gen) for _ in range(trials)]
    tokens, _ = sample(logits.expand(trials, logits.shape[-1]).contiguous(), rows)
    return torch.bincount(torch.tensor(tokens), minlength=logits.shape[-1]).float() / trials


def _logits(kind: str, vocab: int, device: str) -> torch.Tensor:
    g = torch.Generator().manual_seed(5)
    logits = torch.randn(vocab, generator=g) * (2.0 if kind == "peaked" else 0.3)
    if kind == "peaked":
        logits[:12] += 6.0
    return logits.to(device)


def _exact(logits: torch.Tensor, params: SamplingParams) -> bool:
    settings = torch.tensor([[params.temperature], [params.top_k], [params.top_p], [params.min_p], [0.5]],
                            dtype=torch.float32, device=logits.device)
    return bool(sample_top(logits[None], settings)[1][0])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("kind", ["peaked", "flat"])
def test_min_p_rows_keep_the_host_distribution(device, kind):
    vocab = 1024
    params = SamplingParams(temperature=1.0, top_p=1.0, min_p=0.005)
    logits = _logits(kind, vocab, device)
    assert min_p_only(params) and on_device(RowState(params, [1], [], None))
    kept = int((torch.softmax(logits, -1) >= params.min_p * torch.softmax(logits, -1).max()).sum())
    assert _exact(logits, params) == (kept < KMAX)
    assert (kind == "peaked") == (kept < KMAX)
    trials = 30000
    freq = _frequencies(logits, params, trials).to(device)
    want = torch.softmax(_filter(logits.clone(), params), dim=-1)
    assert (freq - want).abs().max() < 4 * math.sqrt(float(want.max()) / trials) + 1e-3


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_mixed_batch_keeps_rows_in_place(device):
    vocab = 2048
    peaked, flat = _logits("peaked", vocab, device), _logits("flat", vocab, device)
    min_p = SamplingParams(temperature=1.0, min_p=0.005, seed=3)
    greedy = SamplingParams(temperature=0)
    logits = torch.stack([peaked, flat, peaked, flat])

    def run():
        rows = [RowState(min_p, [1], [], torch.Generator().manual_seed(3)), RowState(greedy, [1], [], None),
                RowState(min_p, [1], [], torch.Generator().manual_seed(4)),
                RowState(min_p, [1], [], torch.Generator().manual_seed(5))]
        return sample(logits.clone(), rows)[0]

    first = run()
    assert first == run()
    assert first[1] == int(flat.argmax())
    keep = torch.softmax(flat, -1) >= 0.005 * torch.softmax(flat, -1).max()
    assert bool(keep[first[3]]) and first[0] in torch.topk(peaked, KMAX).indices.tolist()


def test_other_rows_keep_their_paths():
    assert not min_p_only(SamplingParams(temperature=1.0, min_p=0.005, top_p=0.9))
    assert not min_p_only(SamplingParams(temperature=0.0, min_p=0.005))
    assert not on_device(RowState(SamplingParams(temperature=1.0), [1], [], None))
    assert on_device(RowState(SamplingParams(temperature=1.0, top_k=20, min_p=0.005), [1], [], None))
