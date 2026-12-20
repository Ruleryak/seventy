"""top_p without top_k (the sampling of MiniCPM5's generation_config.json: temperature 1, top_p 0.95). Such a row
takes sample_top when its top KMAX tokens hold the whole nucleus (top_p measured over the whole vocabulary), else the
host path; both keep the distribution of _filter. On the CPU and, marked gpu, on a GPU."""

import math

import pytest
import torch

from seventy.engine.sampling import KMAX, RowState, SamplingParams, _filter, on_device, sample, sample_top, top_p_only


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
@pytest.mark.parametrize("min_p", [0.0, 0.01])
def test_top_p_rows_keep_the_host_distribution(device, kind, min_p):
    vocab = 1024
    params = SamplingParams(temperature=0.8, top_p=0.9, min_p=min_p)
    logits = _logits(kind, vocab, device)
    assert top_p_only(params) and on_device(RowState(params, [1], [], None))
    held = float(torch.softmax(logits / 0.8, -1).topk(KMAX).values.sum())
    assert _exact(logits, params) == (held > 0.9)
    assert (kind == "peaked") == (held > 0.9)
    trials = 30000
    gen = torch.Generator().manual_seed(11)
    rows = [RowState(params, [1], [], gen) for _ in range(trials)]
    tokens, _ = sample(logits.expand(trials, vocab).contiguous(), rows)
    freq = torch.bincount(torch.tensor(tokens), minlength=vocab).float().to(device) / trials
    want = torch.softmax(_filter(logits.clone() / 0.8, params), dim=-1)
    assert (freq - want).abs().max() < 4 * math.sqrt(float(want.max()) / trials) + 1e-3


def test_top_p_only_rule():
    assert top_p_only(SamplingParams(temperature=1.0, top_p=0.95))
    assert not top_p_only(SamplingParams(temperature=1.0, top_p=0.95, top_k=20))
    assert not top_p_only(SamplingParams(temperature=1.0, top_p=1.0))
    assert not top_p_only(SamplingParams(temperature=0.0, top_p=0.95))
