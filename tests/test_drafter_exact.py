"""A drafter gives the tokens of decoding without a drafter, bit for bit.

One stream, at the default settings: start 1 runs the model without a drafter, start 2 with its drafter (the engine's
own choice of plain and verify steps, the prefix cache on). Each request runs alone: a short and a long chat prompt (the
long one, above the prompt-snapshot length, ends its prefill one token early, so its last prompt token runs as a
decode or verify row), each greedy, greedy with the log probability of each token, seeded at temperature 1, and greedy
with a presence penalty of 1.5 (the penalties of a verify row count the drafts before it). Every token and every log
probability must be equal in both starts. Models whose default attention splits the keys by the step (Qwen3.8-27B,
Inkling 2 Mini, MiniCPM5) run the start with a drafter with --exact-drafts (EngineConfig.exact_drafts), against a start
without a drafter at the default settings (their verify rows then get the bits of the default plain steps). The others
run both starts at the default.

Several streams, with --exact-drafts: a start with the drafter and the option runs the same requests alone and then
together (four at a time, the other four added while the first four decode, so that prompt steps, plain steps and
verify steps of several streams mix); every request must give the tokens and log probabilities of start 1 (the request
alone without a drafter). The models of the one-stream cases with the option share that start.

With SEVENTY_GGUF_INT8=1 (--gguf-int8, for GGUF cases) every start with the drafter runs with --exact-drafts: the
default verify steps take other int8 products than plain steps, and --exact-drafts gives every step those of a plain
step.

Cases (no defaults: a case without its model variable skips): SEVENTY_TEST_EXACT_<CASE>_MODEL (a folder or a
repository), SEVENTY_TEST_EXACT_<CASE>_DRAFT (a folder, a repository or "mtp"), SEVENTY_TEST_EXACT_<CASE>_GPUS (the
default below). CASE: QWEN27B (Qwen3.8-27B, DFlash2, 4 GPUs), QWEN4 (Qwen4-35B-A3B NVFP4, DFlash2, 1), QWEN4GGUF
(Qwen4-35B-A3B GGUF, MTP, 1), FLASHNEXT (Qwen3.8 Flash-Next, MTP, 4), NANO (Mistral 5 Nano, MTP, 3), INKLING
(Inkling 2 Mini, DFlash2, 1), MINICPM5 (MiniCPM5-15B-A2.5B, DSpark, 2), MINICPM5GGUF (its GGUF build, DSpark, 1)."""

import os
import signal
from queue import Empty

import pytest
import torch

from seventy.ops import kernels_available

pytestmark = [pytest.mark.gpu, pytest.mark.model, pytest.mark.slow,
              pytest.mark.skipif(not (torch.cuda.is_available() and kernels_available()),
                                 reason="needs a CUDA GPU and the kernel library")]

CASES = {"qwen27b": 4, "qwen4": 1, "qwen4gguf": 1, "flashnext": 4, "nano": 3, "inkling": 1, "minicpm5": 2,
         "minicpm5gguf": 1}
"""The cases and their default GPU counts (the README's commands)."""
EXACT_DRAFTS = {"qwen27b": False, "inkling": False, "minicpm5": False, "minicpm5gguf": False}
"""The cases whose start with a drafter runs with --exact-drafts (EngineConfig.exact_drafts), and whether their start
without a drafter runs with it too (none: the reference is the default settings)."""
TOKENS = 128
SEEDED = dict(temperature=1.0, top_k=0, seed=8191)
PENALTY = dict(temperature=0.0, presence_penalty=1.5)
SHORT = "Explain how a heat pump moves heat from a cold place to a warm one, step by step."
COLORS = ("red", "green", "blue", "yellow", "white", "black", "orange")


def long_prompt() -> str:
    """A question after a fixed text of about 1,000 tokens (above the prompt-snapshot length of 512 tokens)."""
    text = "\n".join(f"Box {i}: the {COLORS[i % 7]} box holds {i * 7 % 13} red balls and {i * 5 % 11} blue balls."
                     for i in range(60))
    return text + "\n\nWhich box holds the most red balls, and how many blue balls does it hold?"


KINDS = (("greedy", dict(temperature=0.0)), ("logprobs", dict(temperature=0.0, logprobs=1)), ("seeded", SEEDED),
         ("penalty", PENALTY))
"""The requests of each prompt, in the order of a start."""
LATER_STEP = 24
"""Engine steps after which the second half of the requests joins the first (several streams)."""


def engine_start(path: str, draft: str | None, gpus: int, exact: bool, queue) -> None:
    """One engine start at the default settings (draft: the drafter or None; exact: --exact-drafts, which sets the
    kernel settings here and in the tensor-parallel workers). Puts {"greedy": [tokens per prompt], "logprobs":
    [(tokens, log probabilities) per prompt], "seeded": [tokens per prompt], "penalty": [tokens per prompt]} or
    ("error", text) on the queue; each request runs alone. With exact and draft, also "together": the same dict for
    the requests run as several streams (the first half added at once, the second half after LATER_STEP steps)."""
    os.setpgrp()
    try:
        from pathlib import Path

        from seventy import families
        from seventy.config import load_config
        from seventy.engine.engine import Engine, EngineConfig
        from seventy.engine.sampling import SamplingParams

        cfg = load_config(Path(path))
        chat = families.of(cfg).chat(Path(path), cfg)
        prompts = [chat.prompt([{"role": "user", "content": text}], None, {}, False)[0]
                   for text in (SHORT, long_prompt())]
        eng = Engine(EngineConfig(model=str(path), max_num_seqs=4, max_model_len=4096, tensor_parallel=gpus,
                                  vision=False, draft_model=draft, exact_drafts=exact))
        try:
            def alone(ids, **params):
                rid = eng.add_request(list(ids), SamplingParams(max_tokens=TOKENS, ignore_eos=True, **params))
                tokens, lps = [], []
                while eng.has_work():
                    for out in eng.step():
                        if out.id == rid:
                            tokens += out.new_tokens
                            lps += [lp.logprob for lp in (out.new_logprobs or [])]
                return tokens, lps

            def together():
                jobs = [(kind, i, prompt, params) for kind, params in KINDS for i, prompt in enumerate(prompts)]
                got = {(kind, i): ([], []) for kind, i, _, _ in jobs}
                ids = {}

                def add(part):
                    for kind, i, prompt, params in part:
                        ids[eng.add_request(list(prompt), SamplingParams(max_tokens=TOKENS, ignore_eos=True,
                                                                         **params))] = (kind, i)

                add(jobs[::2])
                later, steps = jobs[1::2], 0
                while eng.has_work() or later:
                    if later and (steps >= LATER_STEP or not eng.has_work()):
                        add(later)
                        later = []
                    steps += 1
                    for out in eng.step():
                        tokens, lps = got[ids[out.id]]
                        tokens += out.new_tokens
                        lps += [lp.logprob for lp in (out.new_logprobs or [])]
                return {kind: [got[(kind, i)] if kind == "logprobs" else got[(kind, i)][0]
                               for i in range(len(prompts))] for kind, _ in KINDS}

            result = {kind: [alone(p, **params) if kind == "logprobs" else alone(p, **params)[0] for p in prompts]
                      for kind, params in KINDS}
            if exact and draft:
                result["together"] = together()
            queue.put(result)
        finally:
            eng.close()
    except Exception as e:
        queue.put(("error", f"{type(e).__name__}: {e}"))


def run_start(path: str, draft: str | None, gpus: int, exact: bool, timeout: float = 3600.0):
    """engine_start in a process group of its own (its tensor-parallel workers end with it)."""
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=engine_start, args=(path, draft, gpus, exact, queue))
    proc.start()
    try:
        result = queue.get(timeout=timeout)
    except Empty:
        result = ("error", f"no result within {timeout:.0f} s")
    proc.join(60)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.join(10)
    return result


def first_difference(a: list, b: list) -> int | None:
    """The first index where a and b differ (a shorter list differs at its end), or None."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


_STARTS: dict = {}
"""Results of the starts of this test session, by (case, with the drafter, --exact-drafts)."""


def case_start(case: str, drafted: bool, exact: bool):
    """The result of a start of case (run_start; one start per case and settings in a session)."""
    key = case.upper()
    path = os.environ.get(f"SEVENTY_TEST_EXACT_{key}_MODEL")
    draft = os.environ.get(f"SEVENTY_TEST_EXACT_{key}_DRAFT")
    if not path or not draft:
        pytest.skip(f"set SEVENTY_TEST_EXACT_{key}_MODEL and SEVENTY_TEST_EXACT_{key}_DRAFT")
    gpus = int(os.environ.get(f"SEVENTY_TEST_EXACT_{key}_GPUS", CASES[case]))
    if torch.cuda.device_count() < gpus:
        pytest.skip(f"needs {gpus} GPUs")
    if (case, drafted, exact) not in _STARTS:
        _STARTS[(case, drafted, exact)] = run_start(path, draft if drafted else None, gpus, exact)
    result = _STARTS[(case, drafted, exact)]
    assert not isinstance(result, tuple), result[1]
    return result


def differences(plain: dict, drafted: dict) -> list[str]:
    """Where the tokens or log probabilities of drafted differ from those of plain (the dicts of engine_start)."""
    report = []
    for kind in ("greedy", "seeded", "penalty"):
        for p, (a, b) in enumerate(zip(plain[kind], drafted[kind])):
            assert len(a) == TOKENS, (kind, p, len(a))
            at = first_difference(a, b)
            if at is not None:
                report.append(f"{kind} prompt {p}: tokens differ from token {at} on")
    for p, ((ta, la), (tb, lb)) in enumerate(zip(plain["logprobs"], drafted["logprobs"])):
        at = first_difference(ta, tb)
        if at is not None:
            report.append(f"logprobs prompt {p}: tokens differ from token {at} on")
            continue
        at = first_difference(la, lb)
        if at is not None:
            report.append(f"logprobs prompt {p}: log probability of token {at}: {la[at]!r} without the drafter, "
                          f"{lb[at]!r} with it")
    return report


def drafted_exact(case: str) -> bool:
    """Whether the one-stream start of case with the drafter runs with --exact-drafts: the cases of EXACT_DRAFTS, and
    every case with SEVENTY_GGUF_INT8=1."""
    return case in EXACT_DRAFTS or os.environ.get("SEVENTY_GGUF_INT8", "0") == "1"


@pytest.mark.parametrize("case", sorted(CASES))
def test_a_drafter_gives_the_tokens_of_decoding_without_it(case):
    plain = case_start(case, False, EXACT_DRAFTS.get(case, False))
    drafted = case_start(case, True, drafted_exact(case))
    report = differences(plain, drafted)
    assert not report, "; ".join(report)


@pytest.mark.parametrize("case", sorted(CASES))
def test_several_streams_with_exact_drafts_give_the_tokens_of_each_request_alone(case):
    """With the drafter and --exact-drafts, requests that run together (prompt, plain and verify steps of several
    streams) give the tokens and log probabilities of each request alone without a drafter (start 1)."""
    plain = case_start(case, False, EXACT_DRAFTS.get(case, False))
    drafted = case_start(case, True, True)
    assert "together" in drafted, "the start with the drafter and --exact-drafts ran no requests together"
    report = differences(plain, drafted["together"])
    assert not report, "; ".join(report)
