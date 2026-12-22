"""The HTTP API with the Mistral chat handling (seventy.api.mistral_chat.chat_setup) and a stand-in engine that sends
a recorded reply: the prompt ids that reach the engine, the sampling defaults, and the reasoning, content and tool
calls of streamed and whole responses. Needs the tekken.json of mistralai/NemoChonk-Nano-95B-A7B-Preview."""

import json
import os
import types
from pathlib import Path

import pytest

from seventy.engine.engine import EngineConfig, RequestOutput

NANO_REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city.",
                                           "parameters": {"type": "object", "properties": {
                                               "city": {"type": "string"}, "days": {"type": "integer"}}}}}]


@pytest.fixture
def app_and_engine(tmp_path, monkeypatch):
    from huggingface_hub import try_to_load_from_cache

    from seventy.api import mistral_chat, server

    tekken = os.environ.get("SEVENTY_TEST_TEKKEN") or try_to_load_from_cache(NANO_REPO, "tekken.json")
    if not isinstance(tekken, str):
        pytest.skip(f"tekken.json not found (set SEVENTY_TEST_TEKKEN or download {NANO_REPO})")
    (tmp_path / "tekken.json").symlink_to(Path(tekken))
    family = types.SimpleNamespace(chat=mistral_chat.chat_setup,
                                   sampling_defaults={"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})
    cfg = types.SimpleNamespace(image_token_id=None, video_token_id=None, vision_start_token_id=None,
                                vision_end_token_id=None, text=types.SimpleNamespace(vocab_size=262144))
    monkeypatch.setattr(server, "load_config", lambda path, yarn_factor=None: cfg)
    monkeypatch.setattr(server.families, "of", lambda c: family)
    monkeypatch.setattr(server, "model_sampling", lambda path: dict(family.sampling_defaults))
    engine = types.SimpleNamespace(prompts=[], params=[], reply=[])

    class StandIn:
        def __init__(self, config):
            self.info, self.stats, self.dead = {"vision": False}, {}, None
            self.ttft = self.latency = types.SimpleNamespace(lines=lambda name, text: [])

        async def start(self):
            pass

        async def shutdown(self):
            pass

        async def abort(self, rid):
            pass

        async def generate(self, prompt, params, rid, images=None, arrival=None):
            engine.prompts.append(prompt)
            engine.params.append(params)
            done = 0
            for i in range(0, len(engine.reply), 3):
                step = engine.reply[i : i + 3]
                done += len(step)
                last = done == len(engine.reply)
                yield RequestOutput(rid, step, last, "stop" if last else None, prompt_tokens=len(prompt),
                                   output_tokens=done)

    monkeypatch.setattr(server, "EngineClient", StandIn)
    config = server.ServerConfig(engine=EngineConfig(model=str(tmp_path), max_model_len=32768),
                                 served_model_name="nano")
    from fastapi.testclient import TestClient

    with TestClient(server.create_app(config)) as client:
        yield client, engine, mistral_chat.Encoder(mistral_chat.Tekken(tmp_path / "tekken.json"))


def _reply(encoder, *parts) -> list[int]:
    out = []
    for p in parts:
        out += [p] if isinstance(p, int) else encoder.tok.ids(p)
    return out + [encoder.eos]


def test_chat_with_tools_whole_and_streamed(app_and_engine):
    client, engine, enc = app_and_engine
    engine.reply = _reply(enc, enc.think, "The user wants Paris weather. ", enc.think_end, "Let me check.",
                          enc.calls, "get_weather", enc.args, '{"city": "Paris", "days": "2"}')
    body = {"model": "nano", "messages": [{"role": "user", "content": "Weather in Paris?"}], "tools": TOOLS,
            "reasoning_effort": "max", "response_format": {"type": "json_object"}}
    r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == 200, r.text
    msg = r.json()["choices"][0]
    assert msg["finish_reason"] == "tool_calls"
    assert msg["message"]["reasoning_content"] == msg["message"]["reasoning"] == "The user wants Paris weather."
    assert msg["message"]["content"] == "Let me check."
    call = msg["message"]["tool_calls"][0]
    assert call["function"]["name"] == "get_weather" and json.loads(call["function"]["arguments"]) == {
        "city": "Paris", "days": 2}
    want = enc.encode(body["messages"], TOOLS, reasoning_effort="max", response_format={"type": "json_object"})
    assert engine.prompts[-1] == want
    p = engine.params[-1]
    assert (p.temperature, p.top_p, p.top_k, p.min_p) == (1.0, 1.0, 0, 0.005)

    r = client.post("/v1/chat/completions", json={**body, "stream": True, "temperature": 0.7})
    chunks = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: {")]
    deltas = [c["choices"][0]["delta"] for c in chunks if c.get("choices")]
    assert "".join(d.get("reasoning_content", "") for d in deltas) == "The user wants Paris weather."
    assert all(d.get("reasoning") == d.get("reasoning_content") for d in deltas)
    assert "".join(d.get("content") or "" for d in deltas) == "Let me check."
    calls = [t for d in deltas for t in d.get("tool_calls", [])]
    assert [c["function"]["name"] for c in calls] == ["get_weather"]
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
    assert engine.params[-1].temperature == 0.7


def test_history_tool_results_and_tokenize(app_and_engine):
    client, engine, enc = app_and_engine
    engine.reply = _reply(enc, enc.think, "Done.", enc.think_end, "It is 22 C in Paris.")
    msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": None, "reasoning_content": "Check it.",
             "tool_calls": [{"id": "k3XyZ0q1w", "type": "function",
                             "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
            {"role": "tool", "tool_call_id": "k3XyZ0q1w", "content": "22 C"}]
    r = client.post("/v1/chat/completions", json={"messages": msgs, "tools": TOOLS})
    assert r.status_code == 200, r.text
    assert r.json()["choices"][0]["message"]["content"] == "It is 22 C in Paris."
    assert engine.prompts[-1] == enc.encode(msgs, TOOLS)
    r = client.post("/tokenize", json={"messages": msgs, "tools": TOOLS})
    assert r.json()["tokens"] == enc.encode(msgs, TOOLS)
    r = client.post("/v1/chat/completions", json={"messages": msgs, "reasoning_effort": "extreme"})
    assert r.status_code == 400 and "low, high, max" in r.json()["error"]["message"]
    r = client.post("/detokenize", json={"tokens": [1, 34, *enc.tok.ids("hi"), 35]})
    assert r.json()["prompt"] == "<s>[THINK]hi[/THINK]"


def test_text_prompts_start_with_bos(app_and_engine):
    client, engine, enc = app_and_engine
    engine.reply = _reply(enc, "4")
    r = client.post("/v1/completions", json={"prompt": "2+2=", "max_tokens": 4})
    assert r.status_code == 200, r.text
    assert engine.prompts[-1] == [enc.bos, *enc.tok.ids("2+2=")] and r.json()["choices"][0]["text"] == "4"
    assert client.post("/tokenize", json={"prompt": "2+2="}).json()["tokens"] == engine.prompts[-1]
    client.post("/v1/completions", json={"prompt": [5, 6, 7], "max_tokens": 4})
    assert engine.prompts[-1] == [5, 6, 7]


def test_server_sends_the_error_and_counts_it(app_and_engine):
    client, engine, enc = app_and_engine
    engine.reply = _reply(enc, enc.calls, "get_weather", enc.args, '{"city": "Paris", "days": "two"}')
    body = {"messages": [{"role": "user", "content": "Weather in Paris?"}], "tools": TOOLS}
    r = client.post("/v1/chat/completions", json=body)
    call = r.json()["choices"][0]["message"]["tool_calls"][0]
    assert "days" in call["error"]
    r = client.post("/v1/chat/completions", json={**body, "stream": True})
    calls = [t for line in r.text.splitlines() if line.startswith("data: {")
             for c in json.loads(line[6:]).get("choices", []) for t in c["delta"].get("tool_calls", [])]
    assert "days" in calls[0]["error"]
    metrics = client.get("/metrics").text
    assert "seventy:invalid_tool_calls_total 2" in metrics


def test_valid_calls_have_no_error_field(app_and_engine):
    client, engine, enc = app_and_engine
    engine.reply = _reply(enc, enc.calls, "get_weather", enc.args, '{"city": "Paris", "days": 2}')
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "Weather?"}],
                                                   "tools": TOOLS})
    assert "error" not in r.json()["choices"][0]["message"]["tool_calls"][0]
