"""Sampling penalties in the CUDA graphs against the host sampler, on a whole engine over 2 GPUs (rank 0 and one
worker process): greedy replies with a penalty must be the same tokens on both paths. A request that asks for
logprobs keeps the host path (seventy.engine.runner.ModelRunner.run_decode, spec_graphs.eligible). Each engine runs in
a process of its own (two tensor-parallel engines in one process would share the all-reduce rendezvous keys)."""

import pytest
import torch
import torch.multiprocessing as mp

from seventy.config import has_mtp

pytestmark = [pytest.mark.model, pytest.mark.slow, pytest.mark.gpu]

PROMPT = [9707, 11, 1052, 374, 264, 1273, 315, 279, 5662, 13, 576, 3974, 13876, 38835, 34208, 916]
CLOSE = (11, 13, 248069)
PENALTIES = ({"presence_penalty": 1.5}, {"frequency_penalty": 0.5}, {"repetition_penalty": 1.2},
             {"presence_penalty": 1.5, "frequency_penalty": 0.3, "penalty_window": 24},
             {"thinking_budget": 20, "thinking_close": CLOSE, "think_end": CLOSE[-1]},
             {"thinking_budget": 30, "thinking_close": CLOSE, "think_end": CLOSE[-1], "presence_penalty": 1.0,
              "penalty_window": 16})
"""Penalties, a penalty window, and thinking budgets (closing tokens: two plain tokens and the model's </think>)."""


def replies(path, draft, queue):
    """(graph tokens, host tokens, tokens without a penalty) for each of PENALTIES, from one engine."""
    from seventy.engine.engine import Engine, EngineConfig
    from seventy.engine.sampling import SamplingParams

    eng = Engine(EngineConfig(model=path, tensor_parallel=2, max_num_seqs=2, max_model_len=16384, vision=False,
                              draft_model=draft, gpu_memory_utilization=0.9))
    try:
        out = []
        for kw in PENALTIES:
            graph = eng.generate([PROMPT], SamplingParams(max_tokens=96, temperature=0.0, **kw))[0]
            host = eng.generate([PROMPT], SamplingParams(max_tokens=96, temperature=0.0, logprobs=0, **kw))[0]
            plain = eng.generate([PROMPT], SamplingParams(max_tokens=96, temperature=0.0))[0]
            out.append((graph, host, plain))
        queue.put(out)
    finally:
        eng.close()


@pytest.mark.parametrize("draft", [None, "mtp"])
def test_graph_penalties_match_the_host_path(model_path, draft):
    if torch.cuda.device_count() < 2:
        pytest.skip("needs 2 GPUs")
    if draft == "mtp" and not has_mtp(model_path):
        pytest.skip("the model has no MTP layer")
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=replies, args=(str(model_path), draft, queue))
    proc.start()
    try:
        results = queue.get(timeout=900)
    finally:
        proc.join(timeout=120)
    for kw, (graph, host, plain) in zip(PENALTIES, results):
        assert graph == host, kw
        assert graph != plain, kw
        if "thinking_budget" in kw:
            n = kw["thinking_budget"]
            assert graph[n : n + len(CLOSE)] == list(CLOSE), kw
