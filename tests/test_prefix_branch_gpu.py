"""Prefix-cache entries on real models: the state that an entry keeps (every state slot tensor, the drafter's ring rows
of its window, and the KV rows of its tokens) equals the state of a cold prefill of the same tokens, for a branch
entry, for the prompt snapshot of a request that resumed from a branch entry, and for one that resumed from a final
entry; and the first token of a request through a branch entry has the log probabilities of a cold request.

The engine runs in this process (tensor parallel ranks as worker processes); the checks read rank 0. Each model needs
its checkpoint in the Hugging Face cache and the GPUs of its tensor-parallel size (CUDA_VISIBLE_DEVICES). Select one
with -k, for example: wt.sh gpus 0,1,2,3 wt.sh test cachefix -q -s -m gpu tests/test_prefix_branch_gpu.py -k inkling
"""

import random

import pytest
import torch

pytestmark = [pytest.mark.gpu, pytest.mark.model, pytest.mark.slow]

MODELS = {
    "inkling-dflash2": ("thinkingmachines/Inkling-2-Mini", "incoai/Inkling-2-Mini-DFlash2", 1),
    "minicpm5-dspark": ("openbmb/MiniCPM5-15B-A2.5B", "openbmb/MiniCPM5-15B-A2.5B-DSpark", 2),
    "nano-mtp": ("mistralai/NemoChonk-Nano-95B-A7B-Preview", "mtp", 3),
    "qwen-dflash2": ("QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4", "incoai/Qwen3.8-27B-DFlash2", 1),
}
DOC = 3000
STATE_TOLERANCE = 0.02
"""Mean error of a resumed entry's tensors against the cold prefill, relative to the mean size of the cold tensor's
values: the prefill steps split the tokens at other points, which changes the order of sums (and in a MoE model can
change the experts of a token whose scores are near a tie). A state that misses rows is off by about 1."""
BRANCH_TOLERANCE = 1e-3
"""Largest relative error of a branch entry against the cold prefill of its tokens: both split the tokens at the
same points."""
LOGPROB_TOLERANCE = 0.15
NEAR_TIE = 1.0
"""The greedy token may differ from the uncached one when the uncached top two candidates are this close (log
probability)."""


def local(repo: str) -> str | None:
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(repo, local_files_only=True)
    except Exception:
        return None


@pytest.fixture(scope="module", params=sorted(MODELS))
def engine(request):
    from seventy.engine.engine import Engine, EngineConfig

    repo, draft, tp = MODELS[request.param]
    path = local(repo)
    draft_path = draft if draft == "mtp" else local(draft)
    if path is None or draft_path is None:
        pytest.skip(f"{repo} and {draft} are not in the Hugging Face cache")
    if torch.cuda.device_count() < tp:
        pytest.skip(f"{request.param} needs {tp} GPUs")
    eng = Engine(EngineConfig(model=path, draft_model=draft_path, tensor_parallel=tp, max_num_seqs=4,
                              max_model_len=16384, cache_entries=12, host_cache_gib=0.0, vision=False))
    yield eng
    eng.close()


def run(eng, prompt: list[int], tokens: int = 1, logprobs: int | None = None):
    from seventy.engine.sampling import SamplingParams

    rid = eng.add_request(prompt, SamplingParams(temperature=0, max_tokens=tokens, logprobs=logprobs,
                                                 ignore_eos=True))
    out, lps = [], []
    while eng.has_work():
        for o in eng.step():
            if o.id == rid:
                out += o.new_tokens
                lps += o.new_logprobs
    return out, lps


def cold(eng, prompt: list[int], tokens: int = 1, logprobs: int | None = None):
    """Run with no entry to match: the entries hide while it runs, and its own entries join them after."""
    cache = eng.scheduler.cache
    hidden, cache.entries = cache.entries, []
    try:
        return run(eng, prompt, tokens, logprobs)
    finally:
        cache.entries = hidden + cache.entries


def uncached(eng, prompt: list[int], tokens: int = 1, logprobs: int | None = None):
    """Run with the prefix cache off (no lookup, no snapshot, no entry), as an engine with --no-prefix-cache."""
    cache = eng.scheduler.cache
    keep, cache.max_entries = cache.max_entries, 0
    try:
        return run(eng, prompt, tokens, logprobs)
    finally:
        cache.max_entries = keep


def same_first_token(got, want) -> None:
    """The log probabilities of the first token's top candidates agree, and the greedy tokens are equal up to the end or
    up to a near tie of the uncached top two."""
    (got_tokens, got_lp), (want_tokens, want_lp) = got, want
    top = dict(want_lp[0].top)
    diffs = [abs(lp - top[t]) for t, lp in got_lp[0].top if t in top]
    assert diffs and max(diffs) <= LOGPROB_TOLERANCE, (got_lp[0].top[:5], want_lp[0].top[:5])
    n = next((i for i, (a, b) in enumerate(zip(got_tokens, want_tokens)) if a != b), None)
    if n is not None:
        gap = want_lp[n].top[0][1] - want_lp[n].top[1][1]
        assert gap < NEAR_TIE, (n, want_lp[n].top[:3], got_lp[n].top[:3])


def entry(eng, tokens: list[int]):
    """The newest GPU entry with these tokens."""
    return [e for e in eng.scheduler.cache.entries if e.tokens == tokens][-1]


def state(eng, e) -> dict[str, torch.Tensor]:
    """The tensors of an entry on rank 0: each slot tensor at its slot (a drafter ring: the rows of the window before
    the entry's end), and each block tensor's rows of the entry's tokens."""
    n = len(e.tokens)
    out = {}
    drafter = eng.drafter.slot_tensors() if eng.drafter is not None else []
    window = getattr(getattr(eng.drafter, "cfg", None), "window", 0)
    for i, (t, d) in enumerate(eng.cache.slot_tensors()):
        x = t.select(d, e.slot)
        if any(t is u for u, _ in drafter) and x.dim() >= 2:
            ring_dim = 1 if d == 1 else 0
            rows = x.shape[ring_dim]
            keep = [p % rows for p in range(max(0, n - min(window, rows) + 1), n)]
            x = x.index_select(ring_dim, torch.tensor(keep, device=x.device))
            out[f"drafter slot tensor {i}"] = x.float().clone()
        else:
            out[f"slot tensor {i}"] = x.float().clone()
    bs = eng.cache.block_size
    for i, (t, d) in enumerate(eng.cache.block_tensors()):
        parts = []
        for j in range(-(-n // bs)):
            x = t.select(d, e.blocks[j])
            rows = x.shape[d]
            used = rows if (j + 1) * bs <= n else (n - j * bs if rows == bs else 0)
            parts.append(x.narrow(d, 0, used).float().clone())
        out[f"block tensor {i}"] = torch.cat(parts, dim=d)
    return out


def errors(got: dict, want: dict, mean: bool = False) -> dict[str, float]:
    """Per tensor: the largest difference relative to the largest value, or (mean) the mean difference relative to
    the mean size of the values."""
    out = {}
    for k, w in want.items():
        d = (got[k] - w).abs()
        if mean:
            out[k] = d.mean().item() / (w.abs().mean().item() or 1.0)
        else:
            out[k] = d.max().item() / (w.abs().max().item() or 1.0)
    return out


def tokens(seed: int, n: int) -> list[int]:
    rnd = random.Random(seed)
    return [rnd.randrange(1000, 20000) for _ in range(n)]


def test_branch_entry_equals_the_cold_state(engine):
    doc = tokens(1, DOC)
    run(engine, doc + [30001] + tokens(2, 40))
    run(engine, doc + [30002] + tokens(3, 40))
    branches = [e for e in engine.scheduler.cache.entries if e.branch]
    assert [len(e.tokens) for e in branches] == [DOC - 1]
    cold(engine, doc)
    err = errors(state(engine, branches[0]), state(engine, entry(engine, doc[:-1])))
    assert max(err.values()) <= BRANCH_TOLERANCE, {k: v for k, v in err.items() if v}


@pytest.mark.parametrize("through", ["branch", "final"])
def test_a_resumed_prompt_snapshot_equals_the_cold_state(engine, through):
    doc = tokens(10 if through == "branch" else 11, DOC)
    prompt = doc + [30003] + tokens(4, 40)
    want = uncached(engine, prompt, 1, 20)
    cold(engine, prompt)
    want_state = state(engine, entry(engine, prompt[:-1]))
    engine.scheduler.cache.clear()
    if through == "branch":
        run(engine, doc + [30001] + tokens(5, 40))
        run(engine, doc + [30002] + tokens(6, 40))
        assert any(e.branch for e in engine.scheduler.cache.entries)
    else:
        run(engine, doc)
    before = engine.scheduler.cache.hit_tokens
    got = run(engine, prompt, 1, 20)
    assert engine.scheduler.cache.hit_tokens - before >= DOC - 1
    err = errors(state(engine, entry(engine, prompt[:-1])), want_state, mean=True)
    assert max(err.values()) <= STATE_TOLERANCE, err
    same_first_token(got, want)


def test_a_prompt_with_the_prefix_cache_on_gives_the_uncached_output(engine):
    """With the prefix cache on and nothing to match, prefill stops one token before the end of the prompt (the
    prompt snapshot), and the last prompt token runs in the next step (with the first drafts): the output must equal
    that of the engine without a prefix cache, which samples from the prefill's last row."""
    prompt = tokens(20, DOC) + [30004] + tokens(21, 40)
    want = uncached(engine, prompt, 8, 20)
    got = cold(engine, prompt, 8, 20)
    same_first_token(got, want)
