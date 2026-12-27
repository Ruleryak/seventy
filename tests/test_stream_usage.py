"""Usage counts in every chunk of a streamed chat reply (stream_options include_usage and continuous_usage_stats, as in
vLLM): bench/sweep.py counts the tokens of each stream from them. A stand-in engine sends a recorded reply in steps of
known sizes; a stub tokenizer decodes one character per token. No model files, no GPU."""

import json
import types

import pytest

from seventy.engine.engine import EngineConfig, RequestOutput
from seventy.families import ChatSetup

PARTIAL = 9
"""A token whose text is an incomplete UTF-8 sequence: the step that makes it gives no text."""


class _Tokenizer:
    """Token i is the character chr(ord('a') + i); PARTIAL decodes to the replacement character."""

    def decode(self, ids, skip_special_tokens=True):
        return "".join("�" if i == PARTIAL else chr(ord("a") + i) for i in ids)

    def encode(self, text):
        return types.SimpleNamespace(ids=[ord(c) - ord("a") for c in text])


@pytest.fixture
def app_and_steps(tmp_path, monkeypatch):
    from seventy.api import parsing, server

    tok = _Tokenizer()
    setup = ChatSetup(tokenizer=tok, prompt=lambda messages, tools, options, media: ([1, 2, 3], False),
                      parser=lambda reasoning, tools: parsing.OutputParser(reasoning, tools), closing=((), -1))
    family = types.SimpleNamespace(chat=lambda path, cfg: setup, sampling_defaults={})
    cfg = types.SimpleNamespace(image_token_id=None, video_token_id=None, vision_start_token_id=None,
                                vision_end_token_id=None, text=types.SimpleNamespace(vocab_size=64))
    monkeypatch.setattr(server, "load_config", lambda path, yarn_factor=None: cfg)
    monkeypatch.setattr(server.families, "of", lambda c: family)
    monkeypatch.setattr(server, "model_sampling", lambda path: {})
    steps: list[list[int]] = []

    class StandIn:
        def __init__(self, config):
            self.info, self.stats, self.dead = {"vision": False}, {}, None

        async def start(self):
            pass

        async def shutdown(self):
            pass

        async def abort(self, rid):
            pass

        async def generate(self, prompt, params, rid, images=None, arrival=None):
            done = 0
            for i, step in enumerate(steps):
                done += len(step)
                last = i == len(steps) - 1
                yield RequestOutput(rid, list(step), last, "length" if last else None, prompt_tokens=len(prompt),
                                   output_tokens=done)

    monkeypatch.setattr(server, "EngineClient", StandIn)
    config = server.ServerConfig(engine=EngineConfig(model=str(tmp_path), max_model_len=4096),
                                 served_model_name="stub")
    from fastapi.testclient import TestClient

    with TestClient(server.create_app(config)) as client:
        yield client, steps


def _chunks(client, stream_options: dict) -> list[dict]:
    body = {"model": "stub", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64, "stream": True,
            "stream_options": stream_options}
    out = []
    with client.stream("POST", "/v1/chat/completions", json=body) as r:
        assert r.status_code == 200
        for line in r.iter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                out.append(json.loads(line[6:]))
    return out


def test_every_chunk_has_the_token_count_and_every_step_sends_a_chunk(app_and_steps):
    client, steps = app_and_steps
    steps[:] = [[0], [1, 2, 3], [PARTIAL], [4, 5], [6]]
    chunks = _chunks(client, {"include_usage": True, "continuous_usage_stats": True})
    with_choices = [c for c in chunks if c["choices"]]
    assert all("usage" in c for c in with_choices)
    counts = [c["usage"]["completion_tokens"] for c in with_choices]
    assert counts == sorted(counts)
    assert sorted(set(counts)) == [0, 1, 4, 5, 7, 8]
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["completion_tokens"] == 8
    assert all(c["usage"]["prompt_tokens"] == 3 for c in chunks)


def test_without_continuous_usage_the_stream_is_unchanged(app_and_steps):
    client, steps = app_and_steps
    steps[:] = [[0], [1, 2, 3], [PARTIAL], [4, 5], [6]]
    plain = _chunks(client, {"include_usage": True})
    assert all("usage" not in c for c in plain if c["choices"])
    assert plain[-1]["usage"]["completion_tokens"] == 8
    deltas = [c["choices"][0]["delta"] for c in plain if c["choices"]]
    assert {} not in deltas[:-1]
    only_flag = _chunks(client, {"continuous_usage_stats": True})
    assert all("usage" not in c for c in only_flag)


def test_the_sweep_counts_the_tokens_of_this_server_exactly(app_and_steps):
    import importlib.util
    import socket
    import sys
    import threading
    import time
    from pathlib import Path

    import uvicorn

    client, steps = app_and_steps
    steps[:] = [[0], [1, 2, 3], [PARTIAL], [4, 5], [6]]
    bench = Path(__file__).resolve().parents[1] / "bench"
    spec = importlib.util.spec_from_file_location("sweep_server_under_test", bench / "sweep.py")
    sweep = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(bench))
    try:
        spec.loader.exec_module(sweep)
    finally:
        sys.path.remove(str(bench))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(client.app, host="127.0.0.1", port=port, log_level="warning",
                                          lifespan="off"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(200):
            if server.started:
                break
            time.sleep(0.05)
        r = sweep.request(f"http://127.0.0.1:{port}", None, "stub", [{"role": "user", "content": "hi"}], 8, False)
    finally:
        server.should_exit = True
        thread.join(10)
    assert r["out"] == 8 and r["prompt"] == 3
    assert [n for _, n in r["events"]] == [1, 4, 5, 7, 8]


def test_completion_streams_have_the_token_count_in_every_chunk(app_and_steps):
    """/v1/completions with include_usage and continuous_usage_stats: every chunk has the counts at that moment and
    every step sends a chunk (the step of PARTIAL with empty text); without continuous_usage_stats the chunks have no
    usage and a step without text sends no chunk."""
    client, steps = app_and_steps
    steps[:] = [[0], [1, 2, 3], [PARTIAL], [4, 5], [6]]

    def chunks(options: dict) -> list[dict]:
        body = {"model": "stub", "prompt": [1, 2, 3], "max_tokens": 64, "stream": True, "stream_options": options}
        with client.stream("POST", "/v1/completions", json=body) as r:
            assert r.status_code == 200, r.read()
            return [json.loads(line[6:]) for line in r.iter_lines()
                    if line.startswith("data: ") and line != "data: [DONE]"]

    every = chunks({"include_usage": True, "continuous_usage_stats": True})
    with_choices = [c for c in every if c["choices"]]
    assert [c["usage"]["completion_tokens"] for c in with_choices] == [1, 4, 5, 7, 8]
    assert [c["choices"][0]["text"] for c in with_choices] == ["a", "bcd", "", "�ef", "g"]
    assert every[-1]["choices"] == [] and every[-1]["usage"]["completion_tokens"] == 8
    assert all(c["usage"]["prompt_tokens"] == 3 for c in every)
    plain = chunks({"include_usage": True})
    assert all("usage" not in c for c in plain if c["choices"]) and plain[-1]["usage"]["completion_tokens"] == 8
    assert "" not in [c["choices"][0]["text"] for c in plain if c["choices"]]
