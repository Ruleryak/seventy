"""Prefix-cache entries on real models: the state that an entry keeps (every state slot tensor, the drafter's ring rows
of its window, and the KV rows of its tokens) equals the state of a cold prefill of the same tokens in the same steps,
for a branch entry, and for the prompt snapshot of a request that resumed from a branch entry or from a final entry;
the greedy tokens and log probabilities of a resumed request equal those of a cold request in the same steps; against
an engine without a prefix cache (other step sizes) the greedy tokens differ only after a near tie.

Against other step sizes the log probabilities are not compared: another step shape (other prefill chunks, the last
prompt token in a decode row instead of the prefill's last row) moves the first token's log probabilities by 0.1 to
1.2 on Qwen4-35B-A3B NVFP4 with or without the prefix cache, and 0.2 on MiniCPM5 with its DSpark drafter. A forward
pass in FP32 whose blocks only read and write FP16 values is already 1.06 from the FP32 pass on a 3,041-token code
prompt (Qwen4-35B-A3B), so no FP16 engine meets a tighter bound there on any layout. Such a bound measures the FP16
numerics of the step shape, not the cache; decode accuracy is measured against FP32 references instead.

The engine runs in this process (tensor parallel ranks as worker processes); the checks read rank 0. It starts with
REQUEST_STEPS, so that the decode steps of a request (plain or verify, and the verify rows) depend on the requests
alone and two runs of a request take the same steps. Each model needs
its checkpoint in the Hugging Face cache or a folder in the variable of FOLDERS
and the GPUs of its tensor-parallel size (CUDA_VISIBLE_DEVICES). Select one with -k, for example:
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m pytest -q -s -m gpu tests/test_prefix_branch_gpu.py -k inkling
"""

import contextlib
import os
import random

import pytest
import torch
from huggingface_hub.errors import LocalEntryNotFoundError

pytestmark = [pytest.mark.gpu, pytest.mark.model, pytest.mark.slow]

MODELS = {
    "inkling-dflash2": ("thinkingmachines/Inkling-2-Mini", "incoai/Inkling-2-Mini-DFlash2", 1),
    "minicpm5-dspark": ("openbmb/MiniCPM5-15B-A2.5B", "openbmb/MiniCPM5-15B-A2.5B-DSpark", 2),
    "nano-mtp": ("mistralai/NemoChonk-Nano-95B-A7B-Preview", "mtp", 3),
    "qwen-dflash2": ("QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4", "incoai/Qwen3.8-27B-DFlash2", 1),
    "qwen4-dflash2": ("RadixArk/Qwen4-35B-A3B-NVFP4", "RadixArk/Qwen4-35B-A3B-Dflash2", 2),
}
FOLDERS = {"RadixArk/Qwen4-35B-A3B-NVFP4": "SEVENTY_TEST_QWEN4_NVFP4",
           "RadixArk/Qwen4-35B-A3B-Dflash2": "SEVENTY_TEST_QWEN4_DFLASH2",
           "QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4": "SEVENTY_TEST_MODEL",
           "incoai/Qwen3.8-27B-DFlash2": "SEVENTY_TEST_DRAFTER",
           "thinkingmachines/Inkling-2-Mini": "SEVENTY_TEST_INKLING_MODEL",
           "incoai/Inkling-2-Mini-DFlash2": "SEVENTY_TEST_INKLING_DFLASH2",
           "openbmb/MiniCPM5-15B-A2.5B": "SEVENTY_TEST_MINICPM5_MODEL",
           "openbmb/MiniCPM5-15B-A2.5B-DSpark": "SEVENTY_TEST_DSPARK",
           "mistralai/NemoChonk-Nano-95B-A7B-Preview": "SEVENTY_TEST_NANO_MODEL"}
"""Environment variables that give the folder of a checkpoint instead of the Hugging Face cache (the names that the
other tests use for these checkpoints)."""
REQUEST_STEPS = {"SEVENTY_SPEC_PLAIN": "0", "SEVENTY_SPEC_ADAPTIVE": "0"}
"""The engine's settings while it starts: no plain steps and no adaptive verify rows, so the steps of a request depend
on the requests alone (seventy/engine/spec_graphs.py). By default the engine chooses each speculative step from the
measured times of earlier steps, so two runs of the same request can take other steps, which give a row other bits."""
DOC = 3000
SAME_STEPS_TOLERANCE = 0.0
"""Largest error of an entry's tensors against a cold prefill in the same steps: the same steps give the same sums, so
the tensors are equal bit for bit."""
OUT = 16
NEAR_TIE = 1.0
"""The greedy token may differ from the uncached one when the uncached top two candidates are this close (log
probability)."""


def local(repo: str) -> str | None:
    from huggingface_hub import snapshot_download

    folder = os.environ.get(FOLDERS.get(repo, ""))
    if folder:
        return folder
    try:
        return snapshot_download(repo, local_files_only=True)
    except LocalEntryNotFoundError:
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
    keep = {name: os.environ.get(name) for name in REQUEST_STEPS}
    os.environ.update(REQUEST_STEPS)
    eng = None
    try:
        eng = Engine(EngineConfig(model=path, draft_model=draft_path, tensor_parallel=tp, max_num_seqs=4,
                                  max_model_len=16384, cache_entries=12, host_cache_gib=0.0, vision=False))
        g = eng.runner.spec_graphs
        assert g is None or not (g.plain or g.adaptive), "the step options must depend on the requests alone"
        yield eng
    finally:
        if eng is not None:
            eng.close()
        for name, value in keep.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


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


@contextlib.contextmanager
def chunks_of(eng, tokens: int):
    """Prefill steps of at most this many tokens (the scheduler's prefill budget) while the block runs."""
    keep, eng.scheduler.prefill_budget = eng.scheduler.prefill_budget, tokens
    try:
        yield
    finally:
        eng.scheduler.prefill_budget = keep


def same_greedy_tokens(got, want) -> None:
    """The greedy tokens are equal up to the end or up to a near tie of the uncached top two (other step sizes: the log
    probabilities are not compared, see the module text)."""
    (got_tokens, got_lp), (want_tokens, want_lp) = got, want
    n = next((i for i, (a, b) in enumerate(zip(got_tokens, want_tokens)) if a != b), None)
    if n is not None:
        gap = want_lp[n].top[0][1] - want_lp[n].top[1][1]
        assert gap < NEAR_TIE, (n, want_lp[n].top[:3], got_lp[n].top[:3])


def entry(eng, tokens: list[int]):
    """The newest GPU entry with these tokens."""
    return [e for e in eng.scheduler.cache.entries if e.tokens == tuple(tokens)][-1]


def state(eng, e, upto: int | None = None) -> dict[str, torch.Tensor]:
    """The tensors of an entry on rank 0: each slot tensor at its slot (a drafter ring: the rows of the window before
    the entry's end), and the rows of the entry's tokens of each KV group (all layers; this rank's share of a split
    KV cache; complete pools of a pooled one) and per-token tensor. The DSA indexer keys ("index", uint8) keep
    16-byte pieces of a block's tokens apart (seventy.ops.dsa.index_keys). With upto: only the KV rows and per-token
    rows of the first upto tokens."""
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
    if upto is not None:
        out, n = {}, upto
    bs = eng.cache.block_size
    slots = [e.blocks[p // bs] * bs + p % bs for p in range(n)]
    specs = {spec.name: spec for spec in eng.cache.layout.token}
    specs.update({name: group.spec for name, group in eng.cache.kv_groups.items()})
    tensors = [(name, which, getattr(group, which)) for name, group in eng.cache.kv_groups.items()
               if not group.spec.window for which in ("k", "v", "k_scale", "v_scale")]
    tensors += [(name, "", t[None]) for name, t in eng.cache.token_data.items()]
    for name, which, t in tensors:
        if t is None:
            continue
        spec = specs[name]
        if name == "index" and t.dtype == torch.uint8:
            pieces = t.view(t.shape[0], t.shape[1], -1, bs, 16)
            at = torch.tensor(slots, device=t.device)
            out[f"{name}.{which}"] = pieces[:, at // bs, :, at % bs].float().clone()
            continue
        if spec.pool > 1:
            tokens_rows = [(p, s // spec.pool) for p, s in enumerate(slots) if p % spec.pool == spec.pool - 1]
        elif spec.split > 1:
            tokens_rows = [(p, s // spec.split) for p, s in enumerate(slots) if s % spec.split == eng.cache.kv_part]
        else:
            tokens_rows = list(enumerate(slots))
        flat = t.reshape((t.shape[0], -1) + tuple(t.shape[3:]))
        out[f"{name}.{which}"] = flat[:, torch.tensor([r for _, r in tokens_rows], device=t.device)].float().clone()
    return out


def errors(got: dict, want: dict) -> dict[str, float]:
    """Per tensor: the largest difference relative to the largest value of want."""
    return {k: (got[k] - w).abs().max().item() / (w.abs().max().item() or 1.0) for k, w in want.items()}


def tokens(seed: int, n: int) -> list[int]:
    rnd = random.Random(seed)
    return [rnd.randrange(1000, 20000) for _ in range(n)]


def test_branch_entry_equals_the_cold_state(engine):
    """doc + q1 and doc + q2 make a branch entry of len(doc) - 1 tokens; a cold doc (prompt snapshot at the same point,
    the same prefill steps) has the same state."""
    doc = tokens(1, DOC)
    run(engine, doc + [30001] + tokens(2, 40))
    run(engine, doc + [30002] + tokens(3, 40))
    branches = [e for e in engine.scheduler.cache.entries if e.branch]
    assert [len(e.tokens) for e in branches] == [DOC - 1]
    cold(engine, doc)
    err = errors(state(engine, branches[0]), state(engine, entry(engine, doc[:-1])))
    assert max(err.values()) <= SAME_STEPS_TOLERANCE, {k: v for k, v in err.items() if v}


@pytest.mark.parametrize("through", ["branch", "snapshot", "final"])
def test_a_resumed_request_equals_a_cold_one_in_the_same_steps(engine, through):
    """A request resumes from the branch entry of doc + q1 and doc + q2, from the prompt snapshot of doc alone (both
    len(doc) - 1 tokens), or from the final entry of doc alone (len(doc) tokens; its last token ran in a decode step).
    It prefills the rest of its prompt but the last token, takes its prompt snapshot, and runs the last token in a
    decode step. A cold request with prefill steps of len(doc) - 1 tokens runs the same steps as one that resumed at
    len(doc) - 1: the same prompt snapshot and the same greedy output, bit for bit (two cold runs in the same steps are
    equal too); after a final entry the KV rows before len(doc) - 1 are the same. An engine without a prefix cache
    (other steps) gives the same greedy tokens up to a near tie."""
    doc = tokens({"branch": 10, "snapshot": 11, "final": 12}[through], DOC)
    prompt = doc + [30003] + tokens(4, 40)
    upto = DOC - 1 if through == "final" else None
    want = uncached(engine, prompt, OUT, 20)
    with chunks_of(engine, DOC - 1):
        same_steps = cold(engine, prompt, OUT, 20)
        assert cold(engine, prompt, OUT, 20) == same_steps
    want_state = state(engine, entry(engine, prompt[:-1]), upto)
    engine.scheduler.cache.clear()
    if through == "branch":
        run(engine, doc + [30001] + tokens(5, 40))
        run(engine, doc + [30002] + tokens(6, 40))
        assert any(e.branch for e in engine.scheduler.cache.entries)
    else:
        run(engine, doc)
    cache = engine.scheduler.cache
    hidden = [e for e in cache.entries if through == "snapshot" and e.tokens == tuple(doc)]
    cache.entries = [e for e in cache.entries if not any(e is h for h in hidden)]
    before = cache.hit_tokens
    try:
        got = run(engine, prompt, OUT, 20)
    finally:
        cache.entries = hidden + cache.entries
    assert cache.hit_tokens - before == (DOC if through == "final" else DOC - 1)
    err = errors(state(engine, entry(engine, prompt[:-1]), upto), want_state)
    assert max(err.values()) <= SAME_STEPS_TOLERANCE, {k: v for k, v in err.items() if v}
    if through != "final":
        assert got == same_steps
    same_greedy_tokens(got, want)


def test_a_prompt_with_the_prefix_cache_on_gives_the_uncached_output(engine):
    """With the prefix cache on and nothing to match, prefill stops one token before the end of the prompt (the
    prompt snapshot), and the last prompt token runs in the next step (with the first drafts): the output must equal
    that of the engine without a prefix cache, which samples from the prefill's last row, up to a near tie."""
    prompt = tokens(20, DOC) + [30004] + tokens(21, 40)
    want = uncached(engine, prompt, 8, 20)
    got = cold(engine, prompt, 8, 20)
    same_greedy_tokens(got, want)
