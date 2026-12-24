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
                                vision_end_token_id=None,
                                text=types.SimpleNamespace(vocab_size=262144, eos_token_ids=(2,)))
    monkeypatch.setattr(server, "load_config", lambda path, yarn_factor=None: cfg)
    monkeypatch.setattr(server.families, "of", lambda c: family)
    monkeypatch.setattr(server, "model_sampling", lambda path: dict(family.sampling_defaults))
    engine = types.SimpleNamespace(prompts=[], params=[], reply=[], finish="stop", aborted=[])

    class StandIn:
        def __init__(self, config):
            self.info, self.stats, self.dead = {"vision": False}, {}, None
            self.ttft = self.latency = types.SimpleNamespace(lines=lambda name, text: [])

        async def start(self):
            pass

        async def shutdown(self):
            pass

        async def abort(self, rid):
            engine.aborted.append(rid)

        async def generate(self, prompt, params, rid, images=None, arrival=None):
            engine.prompts.append(prompt)
            engine.params.append(params)
            done = 0
            for i in range(0, len(engine.reply), 3):
                step = engine.reply[i : i + 3]
                done += len(step)
                last = done == len(engine.reply)
                yield RequestOutput(rid, step, last, engine.finish if last else None, prompt_tokens=len(prompt),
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


def _chat(client, body, stream=False):
    """(status, reply message or the stream's error, finish reason) of a chat request."""
    r = client.post("/v1/chat/completions", json={**body, "stream": stream})
    if not stream:
        if r.status_code != 200:
            return r.status_code, r.json()["error"]["message"], None
        choice = r.json()["choices"][0]
        return 200, choice["message"], choice["finish_reason"]
    chunks = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: {")]
    errors = [c["error"]["message"] for c in chunks if "error" in c]
    if errors:
        return 500, errors[0], None
    deltas = [c["choices"][0]["delta"] for c in chunks if c.get("choices")]
    calls = [t for d in deltas for t in d.get("tool_calls", [])]
    msg = {"content": "".join(d.get("content") or "" for d in deltas), "tool_calls": calls}
    return 200, msg, chunks[-1]["choices"][0]["finish_reason"]


@pytest.mark.parametrize("stream", [False, True])
def test_tool_choice_required_and_named_are_enforced(app_and_engine, stream):
    client, engine, enc = app_and_engine
    tools = TOOLS + [{"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}]
    body = {"model": "nano", "messages": [{"role": "user", "content": "Weather in Paris?"}], "tools": tools}
    engine.reply = _reply(enc, "It is sunny.")
    status, got, _ = _chat(client, {**body, "tool_choice": "required"}, stream)
    assert status == 500 and "without calling a function" in got
    named = {"type": "function", "function": {"name": "get_weather"}}
    status, got, _ = _chat(client, {**body, "tool_choice": named}, stream)
    assert status == 500 and "without calling the function 'get_weather'" in got
    assert engine.prompts[-1] == enc.encode(body["messages"], TOOLS)
    engine.reply = _reply(enc, enc.calls, "get_weather", enc.args, '{"city": "Paris"}')
    status, got, reason = _chat(client, {**body, "tool_choice": named}, stream)
    assert status == 200 and reason == "tool_calls" and got["tool_calls"][0]["function"]["name"] == "get_weather"
    r = client.post("/v1/chat/completions", json={**body, "tool_choice": {"type": "function",
                                                                          "function": {"name": "nope"}}})
    assert r.status_code == 400 and "not in tools" in r.json()["error"]["message"]
    r = client.post("/v1/chat/completions", json={**body, "tools": None, "tool_choice": "required"})
    assert r.status_code == 400


def test_a_stream_never_sends_a_call_that_breaks_a_named_tool_choice(app_and_engine):
    """tool_choice names get_weather and the model calls get_time first (the prompt offers only get_weather, the
    model calls the other anyway): the stream ends with the error and holds no delta of that call, and the engine
    stops the request when the call shows before the reply ends."""
    client, engine, enc = app_and_engine
    tools = TOOLS + [{"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}]
    body = {"model": "nano", "messages": [{"role": "user", "content": "Weather in Paris?"}], "tools": tools,
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}}, "stream": True}
    engine.reply = _reply(enc, enc.calls, "get_time", enc.args, '{"zone": "CET"}', enc.calls, "get_weather",
                          enc.args, '{"city": "Paris"}')
    r = client.post("/v1/chat/completions", json=body)
    chunks = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: {")]
    calls = [t for c in chunks if c.get("choices") for t in c["choices"][0]["delta"].get("tool_calls", [])]
    errors = [c["error"]["message"] for c in chunks if "error" in c]
    assert calls == [] and errors and "called 'get_time'" in errors[0]
    assert engine.aborted


@pytest.mark.parametrize("stream", [False, True])
def test_parallel_tool_calls_false_keeps_one_call(app_and_engine, stream):
    client, engine, enc = app_and_engine
    engine.reply = _reply(enc, enc.calls, "get_weather", enc.args, '{"city": "Paris"}', enc.calls, "get_weather",
                          enc.args, '{"city": "Rome"}')
    body = {"model": "nano", "messages": [{"role": "user", "content": "Paris and Rome?"}], "tools": TOOLS}
    status, got, reason = _chat(client, body, stream)
    assert status == 200 and len(got["tool_calls"]) == 2
    status, got, reason = _chat(client, {**body, "parallel_tool_calls": False}, stream)
    assert status == 200 and reason == "tool_calls" and len(got["tool_calls"]) == 1
    assert json.loads(got["tool_calls"][0]["function"]["arguments"]) == {"city": "Paris"}


@pytest.mark.parametrize("stream", [False, True])
def test_response_format_json_is_enforced(app_and_engine, stream):
    client, engine, enc = app_and_engine
    schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"],
              "additionalProperties": False}
    body = {"model": "nano", "messages": [{"role": "user", "content": "City?"}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "c", "schema": schema}}}
    engine.reply = _reply(enc, '{"city": "Paris"}')
    status, got, reason = _chat(client, body, stream)
    assert status == 200 and json.loads(got["content"]) == {"city": "Paris"} and reason == "stop"
    engine.reply = _reply(enc, '{"town": "Paris"}')
    status, got, _ = _chat(client, body, stream)
    assert status == 500 and "has no property 'city'" in got
    engine.reply = _reply(enc, "Paris")
    status, got, _ = _chat(client, {**body, "response_format": {"type": "json_object"}}, stream)
    assert status == 500 and "not valid JSON" in got
    bad = {"type": "json_schema", "json_schema": {"schema": {"type": "string", "contentEncoding": "base64"}}}
    r = client.post("/v1/chat/completions", json={**body, "response_format": bad})
    assert r.status_code == 400 and "contentEncoding" in r.json()["error"]["message"]


@pytest.mark.parametrize("stream", [False, True])
def test_tags_written_with_ordinary_tokens_stay_text(app_and_engine, stream):
    client, engine, enc = app_and_engine
    text = "Write [THINK] then [/THINK], or [TOOL_CALLS]get_weather[ARGS]{} as text."
    assert not set(enc.tok.ids(text)) & set(enc.tok.tag_ids)
    engine.reply = _reply(enc, enc.think, "Plan [/THINK] in the reasoning.", enc.think_end, text)
    body = {"model": "nano", "messages": [{"role": "user", "content": "Tags?"}], "tools": TOOLS}
    r = client.post("/v1/chat/completions", json={**body, "stream": stream})
    if stream:
        deltas = [json.loads(line[6:])["choices"][0]["delta"] for line in r.text.splitlines()
                  if line.startswith("data: {") and "choices" in line]
        reasoning = "".join(d.get("reasoning_content", "") for d in deltas)
        content = "".join(d.get("content") or "" for d in deltas)
        calls = [t for d in deltas for t in d.get("tool_calls", [])]
    else:
        msg = r.json()["choices"][0]["message"]
        reasoning, content, calls = msg["reasoning_content"], msg["content"], msg.get("tool_calls", [])
    assert reasoning == "Plan [/THINK] in the reasoning."
    assert content == text and not calls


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


def test_requests_carry_the_grammar_of_their_fields(app_and_engine):
    """The server sends the grammar of response_format and tool_choice with the sampling parameters (the engine
    enforces it while sampling): JSON and forced calls from the start of the reply, tool_choice auto from the
    [TOOL_CALLS] token; a request without these fields and with tool_choice none carries none. With the grammar, a
    stream sends the content as it comes (it is not held back)."""
    pytest.importorskip("llguidance", reason="constrained decoding needs the llguidance package")
    client, engine, enc = app_and_engine
    msgs = [{"role": "user", "content": "Weather in Paris?"}]
    schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    engine.reply = _reply(enc, '{"city": "Paris"}')
    for body, triggers in (({"response_format": {"type": "json_object"}}, ()),
                           ({"response_format": {"type": "json_schema", "json_schema": {"schema": schema}}}, ()),
                           ({"tools": TOOLS, "tool_choice": "required"}, ()),
                           ({"tools": TOOLS}, (enc.calls,))):
        r = client.post("/v1/chat/completions", json={"model": "nano", "messages": msgs, **body})
        assert r.status_code in (200, 500), r.text
        c = engine.params[-1].constraint
        assert c is not None and c.triggers == triggers and "%json" in c.grammar
    for body in ({}, {"tools": TOOLS, "tool_choice": "none"}, {"tools": TOOLS, "min_tokens": 2}):
        client.post("/v1/chat/completions", json={"model": "nano", "messages": msgs, **body})
        assert engine.params[-1].constraint is None
    r = client.post("/v1/chat/completions", json={"model": "nano", "messages": msgs, "min_tokens": 2,
                                                  "response_format": {"type": "json_object"}})
    assert r.status_code == 400 and "min_tokens" in r.json()["error"]["message"]
    r = client.post("/v1/chat/completions", json={"model": "nano", "messages": msgs, "stream": True,
                                                  "response_format": {"type": "json_schema",
                                                                      "json_schema": {"schema": schema}}})
    contents = [json.loads(line[6:])["choices"][0]["delta"].get("content") for line in r.text.splitlines()
                if line.startswith("data: {")]
    assert len([c for c in contents if c]) > 1 and "".join(c or "" for c in contents) == '{"city": "Paris"}'


def test_without_llguidance_the_reply_is_checked_only(tmp_path, monkeypatch):
    """A server without the llguidance package sends no grammar and holds a constrained stream's content until the
    reply ends (the check of the finished reply is then the only one)."""
    from seventy.engine import constrain

    monkeypatch.setattr(constrain, "available", lambda: False)
    gen = app_and_engine.__wrapped__(tmp_path, monkeypatch)
    client, engine, enc = next(gen)
    try:
        engine.reply = _reply(enc, '{"city": "Paris"}')
        body = {"model": "nano", "messages": [{"role": "user", "content": "City?"}], "stream": True,
                "response_format": {"type": "json_object"}}
        r = client.post("/v1/chat/completions", json=body)
        contents = [json.loads(line[6:])["choices"][0]["delta"].get("content") for line in r.text.splitlines()
                    if line.startswith("data: {")]
        assert engine.params[-1].constraint is None
        assert [c for c in contents if c] == ['{"city": "Paris"}']
    finally:
        gen.close()


def test_unparsed_replies_refuse_the_reply_rules_and_keep_the_tags_as_text(app_and_engine):
    """reasoning_format none returns the reply text as it is: the tags as their text (not the parser's marks), and
    the fields that need the parsed reply (response_format, tool_choice required or named, parallel_tool_calls false)
    get HTTP 400."""
    client, engine, enc = app_and_engine
    body = {"model": "nano", "messages": [{"role": "user", "content": "Hi?"}], "reasoning_format": "none"}
    engine.reply = _reply(enc, enc.think, "Plan.", enc.think_end, "Answer.")
    for stream in (False, True):
        status, got, _ = _chat(client, body, stream)
        assert status == 200 and got["content"] == "[THINK]Plan.[/THINK]Answer."
    for extra in ({"response_format": {"type": "json_object"}}, {"tools": TOOLS, "tool_choice": "required"},
                  {"tools": TOOLS, "parallel_tool_calls": False}):
        r = client.post("/v1/chat/completions", json={**body, **extra})
        assert r.status_code == 400 and "reasoning_format none" in r.json()["error"]["message"]


@pytest.mark.parametrize("stream", [False, True])
def test_each_choice_keeps_its_own_call_with_parallel_tool_calls_false(app_and_engine, stream):
    """With n choices, the reply rules count the calls of each choice on their own: every choice keeps its first
    call."""
    client, engine, enc = app_and_engine
    engine.reply = _reply(enc, enc.calls, "get_weather", enc.args, '{"city": "Paris"}', enc.calls, "get_weather",
                          enc.args, '{"city": "Rome"}')
    body = {"model": "nano", "messages": [{"role": "user", "content": "Paris and Rome?"}], "tools": TOOLS,
            "parallel_tool_calls": False, "n": 2}
    r = client.post("/v1/chat/completions", json={**body, "stream": stream})
    assert r.status_code == 200
    if stream:
        chunks = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: {")]
        calls = {}
        for c in chunks:
            for ch in c.get("choices", []):
                calls.setdefault(ch["index"], []).extend(ch["delta"].get("tool_calls", []))
    else:
        calls = {ch["index"]: ch["message"].get("tool_calls") or [] for ch in r.json()["choices"]}
    assert sorted(calls) == [0, 1]
    for kept in calls.values():
        assert len(kept) == 1 and json.loads(kept[0]["function"]["arguments"]) == {"city": "Paris"}


@pytest.mark.parametrize("stream", [False, True])
def test_a_json_reply_that_the_request_cut_is_returned_as_it_is(app_and_engine, stream):
    """response_format JSON: a reply that the request's own stop string or stop token, or repetition_detection,
    ended is returned cut, with its finish reason (as vLLM does); a reply that the model itself ended must still be
    the whole JSON (HTTP 500 or a stream error)."""
    client, engine, enc = app_and_engine
    body = {"model": "nano", "messages": [{"role": "user", "content": "City?"}],
            "response_format": {"type": "json_object"}}
    engine.reply = _reply(enc, '{"city": "Paris", "days": 3}')
    status, got, reason = _chat(client, {**body, "stop": [","]}, stream)
    assert status == 200 and got["content"] == '{"city": "Paris"' and reason == "stop"
    close = enc.tok.ids("}")[-1]
    engine.reply = enc.tok.ids('{"city": "Paris"') + [close]
    status, got, reason = _chat(client, {**body, "stop_token_ids": [close]}, stream)
    assert status == 200 and got["content"] == '{"city": "Paris"' and reason == "stop"
    engine.reply, engine.finish = _reply(enc, '{"city": "Paris", "city": "Paris", "city"'), "repetition"
    status, got, reason = _chat(client, body, stream)
    assert status == 200 and got["content"].startswith('{"city": "Paris"') and reason == "repetition"
    engine.reply, engine.finish = _reply(enc, '{"city": "Paris"'), "stop"
    status, got, _ = _chat(client, body, stream)
    assert status == 500 and "not valid JSON" in got


def test_prompt_fields_of_vllm_clients(app_and_engine):
    """add_generation_prompt does not change the prompt (the encoding ends after the last message and the model opens
    its reply, as mistral_common's): false passes, alone or with continue_final_message (vLLM clients send both);
    true with continue_final_message is refused. The continued message is the prefix of its turn (no </s>)."""
    client, engine, enc = app_and_engine
    engine.reply = _reply(enc, " 4.")
    user = [{"role": "user", "content": "What is 2+2?"}]
    _chat(client, {"messages": user})
    plain = engine.prompts[-1]
    assert _chat(client, {"messages": user, "add_generation_prompt": False})[0] == 200
    assert engine.prompts[-1] == plain == enc.encode(user)
    msgs = user + [{"role": "assistant", "content": "It is"}]
    for extra in ({}, {"add_generation_prompt": False}):
        status, msg, _ = _chat(client, {"messages": msgs, "continue_final_message": True, **extra})
        assert status == 200 and msg["content"] == " 4."
        assert engine.prompts[-1] == enc.encode(msgs, continue_final_message=True) == plain + enc.tok.ids("It is")
    status, why, _ = _chat(client, {"messages": msgs, "continue_final_message": True, "add_generation_prompt": True})
    assert status == 400 and "continue_final_message" in why
    r = client.post("/tokenize", json={"messages": msgs, "continue_final_message": True,
                                       "add_generation_prompt": False})
    assert r.status_code == 200 and r.json()["tokens"] == engine.prompts[-1]


@pytest.mark.parametrize("stream", [False, True])
def test_a_continued_open_thinking_part_is_continued_as_reasoning(app_and_engine, stream):
    """A final assistant message that ends with an open thinking part (mistral_common's ThinkChunk with closed false)
    leaves the prompt inside the reasoning: the reply is reasoning until [/THINK], then content. A closed part and
    reasoning_content close the reasoning: the reply is content."""
    client, engine, enc = app_and_engine
    user = [{"role": "user", "content": "What is 2+2?"}]
    cont = {"model": "nano", "continue_final_message": True, "add_generation_prompt": False}
    engine.reply = _reply(enc, " so it is 4.", enc.think_end, "4")
    part = {"type": "thinking", "thinking": "Two plus two", "closed": False}
    body = {**cont, "messages": user + [{"role": "assistant", "content": [part]}], "stream": stream}
    r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == 200, r.text
    assert engine.prompts[-1] == enc.encode(user) + [enc.think, *enc.tok.ids("Two plus two")]
    if stream:
        deltas = [json.loads(line[6:])["choices"] for line in r.text.splitlines() if line.startswith("data: {")]
        deltas = [c[0]["delta"] for c in deltas if c]
        got = {k: "".join(d.get(k) or "" for d in deltas) for k in ("reasoning_content", "content")}
    else:
        got = r.json()["choices"][0]["message"]
    assert got["reasoning_content"] == " so it is 4." and got["content"] == "4"
    engine.reply = _reply(enc, " 4.")
    for last in ({"role": "assistant", "content": [{**part, "closed": True}, {"type": "text", "text": "It is"}]},
                 {"role": "assistant", "content": "It is", "reasoning_content": "Two plus two"}):
        status, msg, _ = _chat(client, {**cont, "messages": user + [last]}, stream)
        assert status == 200 and msg["content"] == " 4." and not msg.get("reasoning_content")
        assert engine.prompts[-1] == enc.encode(user) + [enc.think, *enc.tok.ids("Two plus two"), enc.think_end,
                                                         *enc.tok.ids("It is")]
