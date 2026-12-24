"""The request fields of the chat and completion endpoints (seventy.api.fields): every field of the OpenAI-compatible
servers of vLLM and llama.cpp is applied, or refused with HTTP 400 and the reason when it has a value that changes the
reply; neutral values pass; unknown fields are reported once."""

import json

import pytest

from fields_app import EOS, WORDS, ids, make_app
from seventy.api import fields

CHAT = {"messages": [{"role": "user", "content": "hi"}]}
CMPL = {"prompt": "a b"}


@pytest.fixture
def app(tmp_path, monkeypatch):
    client, engine = make_app(tmp_path, monkeypatch)
    with client:
        engine.reply = ids("c d") + [EOS]
        yield client, engine


def test_groups_do_not_overlap():
    for endpoint in (fields.CHAT, fields.COMPLETIONS):
        assert not fields.taken(endpoint) & set(fields.refused(endpoint))


@pytest.mark.parametrize("name,value,reason", [
    ("use_beam_search", True, "beam search"),
    ("lora", [{"id": 0, "scale": 0.5}], "LoRA"),
    ("n_keep", 12, "context"),
    ("id_slot", 2, "slots"),
    ("kv_transfer_params", {"do_remote_decode": True}, "disaggregated"),
])
def test_refused_fields_give_400_with_the_reason(app, name, value, reason):
    client, engine = app
    for path, body in (("/v1/chat/completions", CHAT), ("/v1/completions", CMPL)):
        r = client.post(path, json={**body, name: value})
        assert r.status_code == 400, (path, name)
        message = r.json()["error"]["message"]
        assert message.startswith(f"{name}: ") and reason in message
    assert engine.prompts == []


@pytest.mark.parametrize("name,value", [
    ("use_beam_search", False), ("length_penalty", 1.0), ("priority", 0), ("n_keep", -1), ("n_keep", 0),
    ("id_slot", -1), ("lora", []), ("grammar", ""), ("mirostat_tau", 5.0), ("dry_base", 1.75),
    ("xtc_threshold", 0.1), ("typical_p", 1.0), ("mirostat", 0), ("best_of", 1), ("return_mm_kwargs", True),
])
def test_neutral_values_pass(app, name, value):
    client, engine = app
    for path, body in (("/v1/chat/completions", CHAT), ("/v1/completions", CMPL)):
        r = client.post(path, json={**body, name: value})
        assert r.status_code == 200, (path, name, r.text)


def test_true_and_false_are_not_numbers(app):
    """best_of true is not the neutral 1; length_penalty false is not 1."""
    client, _ = app
    assert client.post("/v1/completions", json={**CMPL, "best_of": True}).status_code == 400
    assert client.post("/v1/completions", json={**CMPL, "length_penalty": True}).status_code == 400


def test_completion_requests_take_the_format_fields(app):
    """/v1/completions takes response_format, llama.cpp's json_schema and grammar, vLLM's structured_outputs and the
    lazy grammars: the engine gets the grammar of the reply text (from its start, or from the trigger on), as vLLM and
    llama.cpp apply them to completions."""
    client, engine = app
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
    lazy = {"grammar": 'root ::= "x" [0-9]+', "grammar_lazy": True,
            "grammar_triggers": [{"type": 1, "value": "x y"}, {"type": 2, "value": "z+(x)"}]}
    for extra, part in (({"response_format": {"type": "json_object"}}, "%json"), ({"json_schema": schema}, "integer"),
                        ({"grammar": 'root ::= "a" | "b"'}, '"a"'),
                        ({"structured_outputs": {"regex": "[ab]+"}}, "[ab]"),
                        ({"structured_outputs": {"choice": ["a", "b"]}}, '"b"'), (lazy, '"x"')):
        r = client.post("/v1/completions", json={**CMPL, **extra})
        assert r.status_code == 200, (extra, r.text)
        cons = engine.params[-1].constraint
        assert cons is not None and part in cons.grammar, extra
        assert bool(cons.patterns) == (extra is lazy), extra
    assert engine.params[-1].constraint.patterns == (("x\\ y", False), ("z+(x)", False))
    r = client.post("/v1/completions", json={**CMPL, "grammar": 'root ::= "a"', "min_tokens": 3})
    assert r.status_code == 400 and "min_tokens" in r.json()["error"]["message"]


def test_preserved_tokens_show_in_completion_text(app):
    """llama.cpp's preserved_tokens: a special token named there keeps its text in the completion text (the other
    special tokens give none, as with skip_special_tokens)."""
    client, engine = app
    engine.reply = ids("a <s> b") + [EOS]
    assert client.post("/v1/completions", json=CMPL).json()["choices"][0]["text"] == "a b"
    r = client.post("/v1/completions", json={**CMPL, "preserved_tokens": ["<s>"]})
    assert r.json()["choices"][0]["text"] == "a <s> b"


def test_stream_options_fields(app):
    """stream_options continuous_usage_stats: chat and completion streams give the usage in every chunk."""
    import json

    client, _ = app
    options = {"include_usage": True, "continuous_usage_stats": True}
    for path, body in (("/v1/chat/completions", CHAT), ("/v1/completions", CMPL)):
        r = client.post(path, json={**body, "stream": True, "stream_options": options})
        assert r.status_code == 200, path
        chunks = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: {")]
        assert chunks and all("usage" in c for c in chunks), path


def test_unknown_fields_are_reported_once(app, capsys):
    client, _ = app
    for _ in range(2):
        assert client.post("/v1/chat/completions", json={**CHAT, "my_field": 1}).status_code == 200
    out = capsys.readouterr().out
    assert out.count("'my_field' is not known") == 1
    assert client.post("/v1/completions", json={**CMPL, "my_field": 1}).status_code == 200
    assert capsys.readouterr().out.count("'my_field' is not known") == 1


def test_the_body_must_be_an_object(app):
    client, _ = app
    assert client.post("/v1/chat/completions", json=[1, 2]).status_code == 400


def _events(r) -> list:
    """The JSON events of a server-sent event stream (without [DONE])."""
    import json

    out = []
    for line in r.text.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            out.append(json.loads(line[6:]))
    assert r.text.rstrip().endswith("data: [DONE]")
    return out


def test_completions_stream(app):
    """A completion request with stream true gets server-sent events of text pieces (as vLLM and llama.cpp), the
    finish reason in the last piece and the usage when stream_options asks for it."""
    client, engine = app
    engine.reply = ids("a b c d a b c") + [EOS]
    whole = client.post("/v1/completions", json=CMPL).json()
    r = client.post("/v1/completions", json={**CMPL, "stream": True, "stream_options": {"include_usage": True}})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = _events(r)
    pieces = [e["choices"][0] for e in events if e["choices"]]
    assert all(e["object"] == "text_completion" and e["id"] == events[0]["id"] for e in events)
    assert "".join(p["text"] for p in pieces) == whole["choices"][0]["text"]
    assert [p["finish_reason"] for p in pieces][-1] == "stop" and all(p["finish_reason"] is None for p in pieces[:-1])
    assert events[-1]["choices"] == [] and events[-1]["usage"] == whole["usage"]


def test_completions_stream_stop_string_echo_and_logprobs(app):
    client, engine = app
    engine.reply = ids("a b STOP c d") + [EOS]
    body = {**CMPL, "stream": True, "stop": ["STOP"], "echo": True, "logprobs": 1}
    pieces = [e["choices"][0] for e in _events(client.post("/v1/completions", json=body))]
    text = "".join(p["text"] for p in pieces)
    whole = client.post("/v1/completions", json={**body, "stream": False}).json()["choices"][0]
    assert text == whole["text"] and text.startswith("a b") and "STOP" not in text[3:]
    assert pieces[-1]["finish_reason"] == "stop"
    tokens = [t for p in pieces for t in p["logprobs"]["tokens"]]
    offsets = [o for p in pieces for o in p["logprobs"]["text_offset"]]
    assert tokens[:4] == ["a", "b", "a", "b"] and offsets == whole["logprobs"]["text_offset"][: len(offsets)]
    assert offsets[:3] == [0, 1, 2] and pieces[0]["logprobs"]["tokens"] == ["a", "b"]
    assert engine.aborted


@pytest.mark.parametrize("path,body", [("/v1/chat/completions", CHAT), ("/v1/completions", CMPL)])
def test_n_choices(app, path, body):
    """n choices: n engine requests (a seed s gives s, s + 1, ...), one choice each with its index; the usage counts
    the prompt once and the tokens of every choice."""
    client, engine = app
    one = client.post(path, json=body).json()
    engine.params.clear()
    r = client.post(path, json={**body, "n": 3, "seed": 7}).json()
    assert [c["index"] for c in r["choices"]] == [0, 1, 2]
    assert [p.seed for p in engine.params] == [7, 8, 9]
    assert r["usage"]["prompt_tokens"] == one["usage"]["prompt_tokens"]
    assert r["usage"]["completion_tokens"] == 3 * one["usage"]["completion_tokens"]
    key = "message" if "messages" in body else "text"
    assert all(c[key] == one["choices"][0][key] for c in r["choices"])
    assert len(set(engine.rids[-3:])) == 3
    s = _events(client.post(path, json={**body, "n": 2, "stream": True}))
    ends = [c for e in s for c in e["choices"] if c["finish_reason"]]
    assert sorted(c["index"] for c in ends) == [0, 1]


@pytest.mark.parametrize("n", [0, 129, 1.5, True])
def test_n_out_of_range(app, n):
    client, _ = app
    for path, body in (("/v1/chat/completions", CHAT), ("/v1/completions", CMPL)):
        r = client.post(path, json={**body, "n": n})
        assert r.status_code == 400 and "n must be" in r.json()["error"]["message"]


def test_llama_cpp_names(app):
    """n_predict, n_cmpl, repeat_penalty and n_probs are llama.cpp's names of max_tokens, n, repetition_penalty and
    logprobs."""
    client, engine = app
    assert client.post("/v1/completions", json={**CMPL, "n_predict": 2, "repeat_penalty": 1.2,
                                                "n_probs": 1}).status_code == 200
    p = engine.params[-1]
    assert p.max_tokens == 2 and p.repetition_penalty == 1.2 and p.logprobs == 1
    r = client.post("/v1/chat/completions", json={**CHAT, "n_cmpl": 2, "n_probs": 2}).json()
    assert len(r["choices"]) == 2 and len(r["choices"][0]["logprobs"]["content"][0]["top_logprobs"]) == 2
    client.post("/v1/completions", json={**CMPL, "n_predict": -1})
    assert engine.params[-1].max_tokens == 256 - 2
    for bad in ({"n_predict": 0}, {"n_predict": 5, "max_tokens": 6}, {"repeat_penalty": 1.1,
                                                                      "repetition_penalty": 1.2},
                {"n_probs": -1}, {"n_probs": 2, "logprobs": 1}):
        r = client.post("/v1/completions", json={**CMPL, **bad})
        assert r.status_code == 400, bad


def test_stop_strings_and_stop_tokens_in_the_text(app):
    """The text ends before a stop string and before a stop token (vLLM); include_stop_str_in_output keeps both."""
    client, engine = app
    engine.reply = ids("a b STOP c")
    r = client.post("/v1/completions", json={**CMPL, "stop": "STOP"}).json()["choices"][0]
    keep = client.post("/v1/completions", json={**CMPL, "stop": "STOP",
                                                "include_stop_str_in_output": True}).json()["choices"][0]
    assert r["text"].split() == ["a", "b"] and keep["text"].split() == ["a", "b", "STOP"]
    engine.reply = ids("a b x")
    stop = ids("x")[0]
    r = client.post("/v1/completions", json={**CMPL, "stop_token_ids": [stop]}).json()["choices"][0]
    keep = client.post("/v1/completions", json={**CMPL, "stop_token_ids": [stop],
                                                "include_stop_str_in_output": True}).json()["choices"][0]
    assert r["text"].split() == ["a", "b"] and keep["text"].split() == ["a", "b", "x"]
    for stream in (False, True):
        body = {**CHAT, "stop_token_ids": [stop], "stream": stream}
        if stream:
            text = "".join(c["delta"].get("content", "") for e in _events(client.post("/v1/chat/completions",
                                                                                     json=body))
                           for c in e["choices"])
        else:
            text = client.post("/v1/chat/completions", json=body).json()["choices"][0]["message"]["content"]
        assert text.split() == ["a", "b"]


def test_special_tokens(app):
    """skip_special_tokens false gives the text of special tokens; the end token that stops the reply stays out
    unless include_stop_str_in_output (vLLM). spaces_between_special_tokens false is refused."""
    client, engine = app
    engine.reply = ids("a <s> b") + [EOS]
    plain = client.post("/v1/completions", json=CMPL).json()["choices"][0]["text"]
    raw = client.post("/v1/completions", json={**CMPL, "skip_special_tokens": False}).json()["choices"][0]["text"]
    both = client.post("/v1/completions", json={**CMPL, "skip_special_tokens": False,
                                                "include_stop_str_in_output": True}).json()["choices"][0]["text"]
    assert "<s>" not in plain and "<s>" in raw and "<eos>" not in raw and both.endswith("<eos>")
    r = client.post("/v1/completions", json={**CMPL, "spaces_between_special_tokens": False})
    assert r.status_code == 400 and "special tokens" in r.json()["error"]["message"]


def test_token_ids_prompt_text_and_ids_in_logprobs(app):
    client, engine = app
    reply = ids("c d") + [EOS]
    engine.reply = reply
    r = client.post("/v1/chat/completions", json={**CHAT, "return_token_ids": True, "return_prompt_text": True,
                                                  "logprobs": True, "return_tokens_as_token_ids": True}).json()
    assert r["prompt_token_ids"] == engine.prompts[-1] and r["choices"][0]["token_ids"] == reply
    assert r["prompt_text"].split() == ["user", "hi", "assistant"]
    assert r["choices"][0]["logprobs"]["content"][0]["token"] == f"token_id:{reply[0]}"
    s = _events(client.post("/v1/chat/completions", json={**CHAT, "return_token_ids": True, "stream": True}))
    assert s[0]["prompt_token_ids"] == engine.prompts[-1]
    assert [t for e in s for c in e["choices"] for t in c.get("token_ids", [])] == reply
    r = client.post("/v1/completions", json={**CMPL, "return_tokens": True, "logprobs": 1,
                                             "return_tokens_as_token_ids": True}).json()["choices"][0]
    assert r["prompt_token_ids"] == ids("a b") and r["token_ids"] == reply
    assert r["logprobs"]["tokens"][0] == f"token_id:{reply[0]}"
    assert list(r["logprobs"]["top_logprobs"][0]) == [f"token_id:{reply[0]}"]
    s = _events(client.post("/v1/completions", json={**CMPL, "return_token_ids": True, "stream": True}))
    assert s[0]["choices"][0]["prompt_token_ids"] == ids("a b")
    assert [t for e in s for t in e["choices"][0]["token_ids"]] == reply


def test_prompt_logprobs_of_chat_requests(app):
    from seventy.engine.sampling import TokenLogprobs

    client, engine = app
    engine.prompt_logprobs = [None, TokenLogprobs(9, -1.0, 2, [(10, -0.5)]), TokenLogprobs(8, -0.1, 1, [(8, -0.1)])]
    r = client.post("/v1/chat/completions", json={**CHAT, "prompt_logprobs": 1}).json()
    assert r["prompt_logprobs"][0] is None and r["prompt_logprobs"][1]["9"]["rank"] == 2
    assert r["prompt_logprobs"][1]["10"]["logprob"] == -0.5 and list(r["prompt_logprobs"][2]) == ["8"]
    s = _events(client.post("/v1/chat/completions", json={**CHAT, "prompt_logprobs": 1, "stream": True}))
    assert [e["prompt_logprobs"] for e in s if "prompt_logprobs" in e] == [r["prompt_logprobs"]]


def test_request_id(app):
    client, engine = app
    r = client.post("/v1/chat/completions", json={**CHAT, "request_id": "abc", "session_id": "s1"}).json()
    assert r["id"] == "chatcmpl-abc" and engine.rids[-1] == "chatcmpl-abc"
    r = client.post("/v1/completions", json={**CMPL, "n": 2}, headers={"X-Request-Id": "h1"}).json()
    assert r["id"] == "cmpl-h1" and engine.rids[-2:] == ["cmpl-h1-0", "cmpl-h1-1"]
    assert client.post("/v1/completions", json={**CMPL, "request_id": 5}).status_code == 400


def test_include_reasoning(tmp_path, monkeypatch):
    client, engine = make_app(tmp_path, monkeypatch, thinking=True)
    with client:
        engine.reply = ids("a b </think> c d") + [EOS]
        m = client.post("/v1/chat/completions", json=CHAT).json()["choices"][0]["message"]
        assert m["reasoning_content"].split() == ["a", "b"] and m["content"].split() == ["c", "d"]
        m = client.post("/v1/chat/completions", json={**CHAT, "include_reasoning": False}).json()
        m = m["choices"][0]["message"]
        assert "reasoning_content" not in m and "reasoning" not in m and m["content"].split() == ["c", "d"]
        s = _events(client.post("/v1/chat/completions", json={**CHAT, "include_reasoning": False, "stream": True}))
        assert not any("reasoning" in c["delta"] for e in s for c in e["choices"])


THINK = {"messages": [{"role": "user", "content": "hi"}]}


@pytest.fixture
def thinking_app(tmp_path, monkeypatch):
    client, engine = make_app(tmp_path, monkeypatch, thinking=True, sampling={"thinking_budget": 100})
    with client:
        engine.reply = ids("a b </think> c d") + [EOS]
        yield client, engine


def test_thinking_budget_fields(thinking_app):
    """vLLM's thinking_token_budget (-1: none) and llama.cpp's reasoning_budget_tokens / thinking_budget_tokens
    (-1: the server's budget) give the budget of the request; 0 closes the thinking at once (the closing tokens end
    the prompt and the reply is content)."""
    client, engine = thinking_app
    end, z = ids("</think>")[0], ids("z")[0]
    cases = [({}, 100), ({"thinking_token_budget": 7}, 7), ({"thinking_token_budget": -1}, 0),
             ({"reasoning_budget_tokens": -1}, 100), ({"thinking_budget_tokens": 9}, 9),
             ({"reasoning_budget_tokens": 9, "thinking_budget": 9}, 9), ({"thinking_budget": 0}, 0)]
    for extra, budget in cases:
        assert client.post("/v1/chat/completions", json={**THINK, **extra}).status_code == 200, extra
        assert engine.params[-1].thinking_budget == budget, extra
        assert engine.prompts[-1][-1] == ids("<think>")[0]
    assert engine.params[-1].thinking_close == () and engine.params[-2].thinking_close == (z, end)
    engine.reply = ids("c d") + [EOS]
    for name in ("thinking_token_budget", "reasoning_budget_tokens"):
        m = client.post("/v1/chat/completions", json={**THINK, name: 0}).json()["choices"][0]["message"]
        assert engine.prompts[-1][-3:] == [ids("<think>")[0], z, end] and engine.params[-1].thinking_budget == 0
        assert m["content"].split() == ["c", "d"] and m["reasoning_content"] == ""
    for bad in ({"thinking_token_budget": 5, "reasoning_budget_tokens": 6}, {"thinking_token_budget": -2},
                {"thinking_budget": 3, "thinking_token_budget": 4}, {"reasoning_budget_tokens": 1.5}):
        assert client.post("/v1/chat/completions", json={**THINK, **bad}).status_code == 400, bad


def test_reasoning_budget_message(thinking_app):
    client, engine = thinking_app
    end = ids("</think>")[0]
    client.post("/v1/chat/completions", json={**THINK, "reasoning_budget_message": "x y"})
    assert engine.params[-1].thinking_close == (*ids("x y"), end) and engine.params[-1].thinking_budget == 100
    client.post("/v1/chat/completions", json={**THINK, "reasoning_budget_message": "x", "thinking_token_budget": 0})
    assert engine.prompts[-1][-2:] == [*ids("x"), end]


def test_thinking_budget_refusals(tmp_path, monkeypatch):
    """A budget for a model without an end of thinking, a message for a model whose budget closes with its end token
    only, and a budget in a completion request are refused."""
    client, _ = make_app(tmp_path, monkeypatch, thinking=True, closing=False)
    with client:
        r = client.post("/v1/chat/completions", json={**THINK, "thinking_token_budget": 5})
        assert r.status_code == 400 and "no end of thinking" in r.json()["error"]["message"]
        assert client.post("/v1/chat/completions", json=THINK).status_code == 200
    client, _ = make_app(tmp_path, monkeypatch, thinking=True, close_with=False)
    with client:
        r = client.post("/v1/chat/completions", json={**THINK, "reasoning_budget_message": "x"})
        assert r.status_code == 400 and "end token only" in r.json()["error"]["message"]
        for name, value in (("thinking_budget", 5), ("thinking_token_budget", 0), ("reasoning_budget_message", "x")):
            r = client.post("/v1/completions", json={**CMPL, name: value})
            assert r.status_code == 400 and "chat requests" in r.json()["error"]["message"]
        assert client.post("/v1/completions", json={**CMPL, "thinking_token_budget": -1}).status_code == 200


def test_reasoning_format(thinking_app):
    """llama.cpp's reasoning_format: none leaves the reply's text in the content; deepseek-legacy streams the
    reasoning in the content between thinking tags and gives reasoning_content in a whole response."""
    client, engine = thinking_app
    m = client.post("/v1/chat/completions", json={**THINK, "reasoning_format": "none"}).json()["choices"][0]
    assert m["message"]["content"].split() == ["a", "b", "</think>", "c", "d"]
    assert "reasoning_content" not in m["message"]
    engine.reply = ids("<think> a </think> <tool_call> x </tool_call>") + [EOS]
    m = client.post("/v1/chat/completions", json={**THINK, "reasoning_format": "none"}).json()["choices"][0]
    assert m["message"]["content"].split() == ["<think>", "a", "</think>", "<tool_call>", "x", "</tool_call>"]
    assert "tool_calls" not in m["message"]
    engine.reply = ids("a b </think> c d") + [EOS]
    whole = client.post("/v1/chat/completions", json={**THINK, "reasoning_format": "deepseek-legacy"}).json()
    assert whole["choices"][0]["message"]["reasoning_content"].split() == ["a", "b"]
    s = _events(client.post("/v1/chat/completions", json={**THINK, "reasoning_format": "deepseek-legacy",
                                                          "stream": True}))
    text = "".join(c["delta"].get("content", "") for e in s for c in e["choices"])
    assert not any("reasoning_content" in c["delta"] for e in s for c in e["choices"])
    assert text.startswith("<think>") and text.index("</think>") < text.index("c")
    assert text.replace("<think>", " ").replace("</think>", " ").split() == ["a", "b", "c", "d"]
    assert client.post("/v1/chat/completions", json={**THINK, "reasoning_format": "x"}).status_code == 400


def test_logit_bias_forms(app):
    """The OpenAI object of token ids; llama.cpp's list of pairs, texts in place of ids and false (never)."""
    client, engine = app
    a, b = ids("a b")
    cases = [({str(a): 2}, ((a, 2.0),)), ([[a, -1.5]], ((a, -1.5),)), ({"a b": 3}, ((a, 3.0), (b, 3.0))),
             ([[a, False]], ((a, float("-inf")),)), ([["b", 1]], ((b, 1.0),))]
    for bias, want in cases:
        assert client.post("/v1/completions", json={**CMPL, "logit_bias": bias}).status_code == 200, bias
        assert engine.params[-1].logit_bias == want
    for bad in ({str(a): True}, [[a]], {"9999": 1}, {str(a): 101}, "x"):
        assert client.post("/v1/completions", json={**CMPL, "logit_bias": bad}).status_code == 400, bad


def test_truncate_prompt_tokens(tmp_path, monkeypatch):
    client, engine = make_app(tmp_path, monkeypatch, bos=True, max_model_len=8)
    with client:
        engine.reply = ids("c")
        body = {"prompt": "a b c d"}
        bos = 1
        client.post("/v1/completions", json={**body, "truncate_prompt_tokens": 3})
        assert engine.prompts[-1] == [bos, *ids("c d")]
        client.post("/v1/completions", json={**body, "truncate_prompt_tokens": 3, "truncation_side": "right"})
        assert engine.prompts[-1] == [bos, *ids("a b")]
        client.post("/v1/completions", json={**body, "truncate_prompt_tokens": 3, "add_special_tokens": False})
        assert engine.prompts[-1] == ids("b c d")
        client.post("/v1/completions", json={"prompt": "a b c d a b c d", "truncate_prompt_tokens": -1})
        assert len(engine.prompts[-1]) == 7 and engine.prompts[-1][0] == bos
        client.post("/v1/chat/completions", json={**CHAT, "truncate_prompt_tokens": 2})
        assert engine.prompts[-1] == ids("hi assistant")
        for bad in ({"truncate_prompt_tokens": 0}, {"truncate_prompt_tokens": -2}, {"truncation_side": "middle"}):
            assert client.post("/v1/completions", json={**body, **bad}).status_code == 400, bad


def test_add_special_tokens(tmp_path, monkeypatch):
    """Completions put the tokenizer's special tokens around a text prompt unless add_special_tokens is false; chat
    requests only with add_special_tokens true (vLLM's defaults)."""
    client, engine = make_app(tmp_path, monkeypatch, bos=True)
    with client:
        engine.reply = ids("c")
        client.post("/v1/completions", json=CMPL)
        assert engine.prompts[-1] == [1, *ids("a b")]
        client.post("/v1/completions", json={**CMPL, "add_special_tokens": False})
        assert engine.prompts[-1] == ids("a b")
        client.post("/v1/completions", json={"prompt": ids("a b")})
        assert engine.prompts[-1] == ids("a b")
        client.post("/v1/chat/completions", json=CHAT)
        assert engine.prompts[-1] == ids("user hi assistant")
        client.post("/v1/chat/completions", json={**CHAT, "add_special_tokens": True})
        assert engine.prompts[-1] == [1, *ids("user hi assistant")]


def test_stream_interval(app):
    client, engine = app
    engine.reply, engine.step = ids("a b c d a b c d a") + [EOS], 1

    def pieces(extra):
        s = _events(client.post("/v1/completions", json={**CMPL, "stream": True, "return_token_ids": True, **extra}))
        return [c["token_ids"] for e in s for c in e["choices"]]

    assert [len(p) for p in pieces({})] == [1] * 10
    got = pieces({"stream_interval": 4})
    assert [len(p) for p in got] == [1, 4, 4, 1] and sum(got, []) == engine.reply
    s = _events(client.post("/v1/chat/completions", json={**CHAT, "stream": True, "stream_interval": 4}))
    text = [c["delta"]["content"] for e in s for c in e["choices"] if c["delta"].get("content")]
    assert len(text) == 3 and "".join(text).split() == "a b c d a b c d a".split()
    assert client.post("/v1/completions", json={**CMPL, "stream_interval": 0}).status_code == 400


def test_sse_pings(app):
    client, engine = app
    engine.reply, engine.step, engine.delay = ids("a b") + [EOS], 1, 0.15
    r = client.post("/v1/completions", json={**CMPL, "stream": True, "sse_ping_interval": 0.05})
    assert sum(e == ":" for e in r.text.split("\n\n")) >= 3
    assert "".join(e["choices"][0]["text"] for e in _events(r)).split() == ["a", "b"]
    r = client.post("/v1/completions", json={**CMPL, "stream": True, "sse_ping_interval": -1})
    assert sum(e == ":" for e in r.text.split("\n\n")) == 0


def test_time_limit_stops_at_a_line_break(app):
    client, engine = app
    nl = WORDS.index("\n")
    engine.reply, engine.step, engine.delay = [*ids("a"), nl, *ids("b c"), nl, *ids("d"), nl, *ids("x")], 1, 0.05
    r = client.post("/v1/completions", json={**CMPL, "t_max_predict_ms": 120}).json()["choices"][0]
    assert r["finish_reason"] == "length" and r["text"].split() == ["a", "b", "c"]
    assert r["text"].endswith("\n") and engine.aborted
    r = client.post("/v1/completions", json={**CMPL, "t_max_predict_ms": 0}).json()["choices"][0]
    assert r["finish_reason"] == "stop" and r["text"].split() == ["a", "b", "c", "d", "x"]


def test_indentation_limit(app):
    """llama.cpp's n_indent: the reply stops before the first line (after the first) with less indentation."""
    from seventy.api.server import IndentLimit

    lim = IndentLimit(2)
    assert lim.feed("def f():\n  a\n ") == "def f():\n  a\n" and lim.feed(" b\n") == "  b\n"
    assert lim.feed("  ") == "" and lim.feed("c") == "  c" and not lim.hit
    assert lim.feed("\nx") == "\n" and lim.hit and lim.feed("y") == ""
    lim = IndentLimit(2)
    assert lim.feed("x\n\ny") == "x\n" and lim.hit
    client, engine = app
    engine.reply = [*ids("a"), WORDS.index("\n"), *ids("b c")]
    r = client.post("/v1/completions", json={**CMPL, "n_indent": 2}).json()["choices"][0]
    assert r["text"] == "a \n " and r["finish_reason"] == "length"
    r = client.post("/v1/completions", json={**CMPL, "n_indent": 1}).json()["choices"][0]
    assert r["text"].split() == ["a", "b", "c"]


def test_special_tokens_follow_the_tokenizer_config(tmp_path):
    """add_bos_token false in tokenizer_config.json leaves the post-processor's start token out (MiniCPM5)."""
    import json

    from fields_app import tokenizer
    from seventy.api.server import special_tokens

    assert special_tokens(tokenizer(True), tmp_path) == ([1], [])
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"add_bos_token": False}))
    assert special_tokens(tokenizer(True), tmp_path) == ([], [])
    assert special_tokens(tokenizer(False), None) == ([], [])


def test_engine_sampler_fields_reach_the_engine(app):
    """vLLM's token fields and llama.cpp's sampler fields become the SamplingParams of the engine's host path."""
    client, engine = app
    a, b, c = ids("a b c")
    body = {**CMPL, "allowed_token_ids": [a, b], "bad_words": ["c", "a b"], "logprobs": 1, "logprob_token_ids": [c],
            "repetition_detection": {"max_pattern_size": 4, "min_count": 3}, "repeat_last_n": 32,
            "typical_p": 0.9, "top_n_sigma": 1.5, "xtc_probability": 0.3, "xtc_threshold": 0.2,
            "dynatemp_range": 0.4, "dynatemp_exponent": 2, "min_keep": 3, "mirostat": 2, "mirostat_tau": 4,
            "mirostat_eta": 0.2, "adaptive_target": 0.4, "adaptive_decay": 0.8, "samplers": "kpt"}
    assert client.post("/v1/completions", json=body).status_code == 200
    p = engine.params[-1]
    assert p.allowed_token_ids == (a, b) and p.bad_words == ((c,), (a, b)) and p.logprob_token_ids == (c,)
    assert p.repetition_detection == (4, 0, 3) and p.penalty_last_n == 32
    assert (p.typical_p, p.top_n_sigma, p.xtc_probability, p.xtc_threshold) == (0.9, 1.5, 0.3, 0.2)
    assert (p.dynatemp_range, p.dynatemp_exponent, p.min_keep) == (0.4, 2.0, 3)
    assert (p.mirostat, p.mirostat_tau, p.mirostat_eta, p.adaptive_target, p.adaptive_decay) == (2, 4.0, 0.2, 0.4, 0.8)
    assert p.samplers == ("top_k", "top_p", "temperature")
    client.post("/v1/completions", json={**CMPL, "repeat_last_n": 0, "presence_penalty": 1.0,
                                         "repetition_penalty": 1.3})
    p = engine.params[-1]
    assert (p.presence_penalty, p.repetition_penalty) == (0.0, 1.0)


def test_dry_breakers_from_the_tokenizer(app):
    """dry_sequence_breakers (default: line break, colon, quote, star) become the head and tail tokens of the
    vocabulary's texts; dry_base below 1 takes llama.cpp's default."""
    from fields_app import WORDS

    client, engine = app
    client.post("/v1/completions", json={**CMPL, "dry_multiplier": 0.8, "dry_base": 0.5})
    p = engine.params[-1]
    assert p.dry_base == 1.75 and p.dry_multiplier == 0.8 and (WORDS.index("\n"), ()) in p.dry_breakers
    client.post("/v1/completions", json={**CMPL, "dry_multiplier": 0.8, "dry_sequence_breakers": ["STOP"]})
    assert engine.params[-1].dry_breakers == ((WORDS.index("STOP"), ()),)
    for bad in ({"dry_sequence_breakers": []}, {"dry_sequence_breakers": [str(i) for i in range(65)]}):
        r = client.post("/v1/completions", json={**CMPL, "dry_multiplier": 0.8, **bad})
        assert r.status_code == 400, bad


@pytest.mark.parametrize("bad", [
    {"allowed_token_ids": [9999]}, {"allowed_token_ids": "a"}, {"bad_words": "a"}, {"logprob_token_ids": [1]},
    {"repetition_detection": {"max_pattern_size": 3, "min_count": 1}}, {"repetition_detection": {"x": 1}},
    {"mirostat": 3}, {"xtc_probability": 1.5}, {"adaptive_decay": 1.0}, {"min_keep": -1}, {"samplers": ["infill"]},
    {"samplers": "kz"}, {"repeat_last_n": -2}, {"typical_p": 0}, {"dynatemp_range": -1}, {"adaptive_target": 1.5},
])
def test_engine_sampler_fields_out_of_range(app, bad):
    client, _ = app
    assert client.post("/v1/completions", json={**CMPL, **bad}).status_code == 400


def test_repetition_finish_reason_passes(app):
    client, engine = app
    engine.finish = "repetition"
    r = client.post("/v1/completions", json={**CMPL, "repetition_detection": {"max_pattern_size": 2,
                                                                             "min_count": 3}}).json()
    assert r["choices"][0]["finish_reason"] == "repetition"


def test_service_tier_and_priority_set_the_order_and_the_tier_comes_back(app):
    """OpenAI's service_tier (auto and default are normal; the reply gives the tier that served the request, auto as
    default) and vLLM's integer priority go to the scheduler (SamplingParams.tier and priority)."""
    client, engine = app
    for path, body in (("/v1/chat/completions", CHAT), ("/v1/completions", CMPL)):
        for tier, value, echo in (("priority", -1, "priority"), ("flex", 1, "flex"), ("auto", 0, "default"),
                                  ("default", 0, "default")):
            r = client.post(path, json={**body, "service_tier": tier, "priority": -3})
            assert r.status_code == 200 and r.json()["service_tier"] == echo, (path, tier)
            assert (engine.params[-1].tier, engine.params[-1].priority) == (value, -3)
            events = _events(client.post(path, json={**body, "service_tier": tier, "stream": True,
                                                     "stream_options": {"include_usage": True}}))
            assert events and all(e["service_tier"] == echo for e in events), (path, tier)
        for bad in ({"service_tier": "scale"}, {"service_tier": 5}, {"service_tier": ["flex"]}, {"priority": 1.5},
                    {"priority": "high"}, {"priority": True}):
            assert client.post(path, json={**body, **bad}).status_code == 400, (path, bad)


def test_requests_without_the_fields_are_as_before(app):
    """No service_tier and no priority: the default order (tier 0, priority 0) and no service_tier in the reply."""
    client, engine = app
    for path, body in (("/v1/chat/completions", CHAT), ("/v1/completions", CMPL)):
        for extra in ({}, {"priority": 0}, {"service_tier": None}):
            r = client.post(path, json={**body, **extra})
            assert r.status_code == 200 and "service_tier" not in r.json(), (path, extra)
            assert (engine.params[-1].tier, engine.params[-1].priority) == (0, 0)
        events = _events(client.post(path, json={**body, "stream": True, "stream_options": {"include_usage": True}}))
        assert events and not any("service_tier" in e for e in events)


def test_cache_fields(app):
    client, engine = app
    client.post("/v1/chat/completions", json={**CHAT, "cache_salt": "k" * 43, "cache_prompt": False})
    p = engine.params[-1]
    assert p.cache_salt == "k" * 43 and p.cache_prompt is False
    client.post("/v1/completions", json=CMPL)
    assert engine.params[-1].cache_salt == "" and engine.params[-1].cache_prompt is True
    for bad in ({"cache_salt": ""}, {"cache_salt": "x" * 1025}, {"cache_salt": 5}, {"cache_prompt": "no"}):
        assert client.post("/v1/completions", json={**CMPL, **bad}).status_code == 400, bad


TEMPLATE = ("{% for d in documents or [] %}x {{ d.text }} {% endfor %}"
            "{% for m in messages %}{{ m.role }} {{ m.content }} STOP {% endfor %}"
            "{% if add_generation_prompt %}assistant{% endif %}")


def test_prompt_options(tmp_path, monkeypatch):
    """add_generation_prompt, continue_final_message (the prompt ends inside the final message, as transformers
    cuts it) and documents reach the chat template; echo puts the continued text before the reply (vLLM)."""
    client, engine = make_app(tmp_path, monkeypatch, template=TEMPLATE)
    with client:
        engine.reply = ids("c d") + [EOS]
        client.post("/v1/chat/completions", json=CHAT)
        assert engine.prompts[-1] == ids("user hi STOP assistant")
        client.post("/v1/chat/completions", json={**CHAT, "add_generation_prompt": False})
        assert engine.prompts[-1] == ids("user hi STOP")
        cont = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "a b"}],
                "continue_final_message": True}
        r = client.post("/v1/chat/completions", json=cont).json()
        assert engine.prompts[-1] == ids("user hi STOP assistant a b")
        plain = r["choices"][0]["message"]["content"]
        assert plain.split() == ["c", "d"]
        r = client.post("/v1/chat/completions", json={**cont, "echo": True}).json()
        assert r["choices"][0]["message"]["content"] == "a b" + plain
        s = _events(client.post("/v1/chat/completions", json={**cont, "echo": True, "stream": True}))
        assert "".join(c["delta"].get("content", "") for e in s for c in e["choices"]) == "a b" + plain
        client.post("/v1/chat/completions", json={**CHAT, "documents": [{"title": "t", "text": "z"}]})
        assert engine.prompts[-1] == ids("x z user hi STOP assistant")
        both = {**cont, "add_generation_prompt": True}
        assert client.post("/v1/chat/completions", json=both).status_code == 400
        gone = {"messages": [{"role": "assistant", "content": "y y"}], "continue_final_message": True,
                "chat_template_kwargs": {"x": 1}}
        assert client.post("/v1/chat/completions", json=gone).status_code == 200


def test_prompt_options_the_model_cannot_take(app):
    """A chat encoding without these options refuses them (the stand-in without a template); neutral values pass."""
    client, _ = app
    for bad in ({"add_generation_prompt": False}, {"continue_final_message": True},
                {"documents": [{"text": "z"}]}, {"chat_template_kwargs": {"add_generation_prompt": False}}):
        r = client.post("/v1/chat/completions", json={**CHAT, **bad})
        assert r.status_code == 400 and "cannot apply" in r.json()["error"]["message"], bad
    for ok in ({"add_generation_prompt": True}, {"continue_final_message": False}, {"documents": []}):
        assert client.post("/v1/chat/completions", json={**CHAT, **ok}).status_code == 200


def test_documents_need_a_template_that_reads_them(tmp_path, monkeypatch):
    client, _ = make_app(tmp_path, monkeypatch, template=TEMPLATE.replace("documents or []", "[]"))
    with client:
        r = client.post("/v1/chat/completions", json={**CHAT, "documents": [{"text": "z"}]})
        assert r.status_code == 400 and "documents" in r.json()["error"]["message"]


def test_continued_text_as_transformers():
    from seventy.api.chat import TemplateError, continued

    msgs = [{"role": "assistant", "content": "Hello "}]
    assert continued("<a>Hello</a>\n", msgs) == "<a>Hello"
    assert continued("<a>Hello </a>", msgs) == "<a>Hello "
    assert continued("<a>x</a>", [{"role": "assistant", "content": [{"type": "text", "text": "x"}]}]) == "<a>x"
    with pytest.raises(TemplateError):
        continued("<a>other</a>", msgs)


VLLM_CHAT = """messages model frequency_penalty logit_bias logprobs top_logprobs max_tokens max_completion_tokens n
presence_penalty response_format seed stop stream stream_options temperature top_p tools tool_choice reasoning_effort
thinking_token_budget include_reasoning parallel_tool_calls user use_beam_search top_k min_p repetition_penalty
watermarking length_penalty stop_token_ids include_stop_str_in_output ignore_eos min_tokens skip_special_tokens
spaces_between_special_tokens truncate_prompt_tokens truncation_side prompt_logprobs logprob_token_ids
allowed_token_ids bad_words echo add_generation_prompt continue_final_message add_special_tokens documents
chat_template chat_template_kwargs media_io_kwargs mm_processor_kwargs structured_outputs priority request_id
session_id return_tokens_as_token_ids return_token_ids return_weight_versions routed_experts_prompt_start
return_token_offsets return_prompt_text mm_payload return_mm_kwargs cache_salt kv_transfer_params ec_transfer_params
vllm_xargs repetition_detection stream_interval""".split()
"""vLLM's ChatCompletionRequest fields (vllm/entrypoints/openai/chat_completion/protocol.py, upstream 12-23)."""
VLLM_COMPLETIONS = """model prompt echo frequency_penalty logit_bias logprobs max_tokens n presence_penalty seed stop
stream stream_options suffix temperature top_p user use_beam_search top_k min_p repetition_penalty watermarking
length_penalty stop_token_ids include_stop_str_in_output ignore_eos min_tokens skip_special_tokens
spaces_between_special_tokens truncate_prompt_tokens truncation_side allowed_token_ids prompt_logprobs
logprob_token_ids bad_words prompt_embeds add_special_tokens response_format structured_outputs priority request_id
session_id return_tokens_as_token_ids return_token_ids return_weight_versions routed_experts_prompt_start
return_token_offsets mm_payload return_mm_kwargs cache_salt kv_transfer_params ec_transfer_params vllm_xargs
repetition_detection thinking_token_budget stream_interval""".split()
"""vLLM's CompletionRequest fields (vllm/entrypoints/openai/completion/protocol.py, upstream 12-23)."""
LLAMA = """adaptive_decay adaptive_target backend_sampling cache_prompt continue_final_message dry_allowed_length
dry_base dry_multiplier dry_penalty_last_n dry_sequence_breakers dynatemp_exponent dynatemp_range echo
frequency_penalty grammar_lazy grammar_triggers ignore_eos json_schema logit_bias lora min_keep min_p mirostat
mirostat_eta mirostat_tau n_cache_reuse n_cmpl n_discard n_indent n_keep n_predict n_probs post_sampling_probs
presence_penalty preserved_tokens reasoning_budget_end_tags reasoning_budget_message reasoning_budget_start_tag
reasoning_budget_tokens reasoning_control reasoning_format repeat_last_n repeat_penalty response_fields
return_progress return_tokens samplers seed sse_ping_interval stop stream stream_options t_max_predict_ms
temperature timings_per_token top_k top_n_sigma top_p typical_p verbose xtc_probability xtc_threshold grammar
logprobs max_completion_tokens max_tokens n reasoning_budget_end_tag repetition_penalty id_slot""".split()
"""llama.cpp's completion fields and their other names (tools/server/server-schema.cpp, upstream 12-23)."""
LLAMA_CHAT = """add_generation_prompt chat_template_kwargs continue_final_message echo grammar json_schema logprobs
messages parallel_tool_calls prompt_hints reasoning_budget_message reasoning_budget_tokens reasoning_control
reasoning_effort reasoning_format response_format stop stream thinking_budget_tokens tool_choice tools
top_logprobs""".split()
"""The fields that llama.cpp's /v1/chat/completions reads itself (tools/server/server-common.cpp)."""


@pytest.mark.parametrize("endpoint,names", [
    (fields.CHAT, VLLM_CHAT), (fields.CHAT, LLAMA), (fields.CHAT, LLAMA_CHAT),
    (fields.COMPLETIONS, VLLM_COMPLETIONS), (fields.COMPLETIONS, LLAMA),
])
def test_every_reference_field_is_taken_or_refused(endpoint, names):
    known = fields.taken(endpoint) | set(fields.refused(endpoint))
    assert sorted(set(names) - known) == []


@pytest.mark.parametrize("name,value", [("functions", [{"name": "f"}]), ("function_call", "auto"),
                                        ("modalities", ["text", "audio"]), ("audio", {"voice": "x"}),
                                        ("web_search_options", {}), ("reasoning_budget_start_tag", "<think>")])
def test_openai_fields_that_change_the_reply(app, name, value):
    client, _ = app
    if value == {}:
        value = {"search_context_size": "low"}
    assert client.post("/v1/chat/completions", json={**CHAT, name: value}).status_code == 400
    assert client.post("/v1/chat/completions", json={**CHAT, "modalities": ["text"]}).status_code == 200


def test_a_request_id_in_use_is_refused_by_the_client():
    """Two requests with one id (vLLM's request_id) at the same time: the second is refused before it can take the
    first one's output queue."""
    import asyncio

    from seventy.api.core import EngineClient

    client = object.__new__(EngineClient)
    client.dead, client.queues = None, {"chatcmpl-x": asyncio.Queue}

    async def go():
        with pytest.raises(ValueError, match="in use"):
            async for _ in client.generate([1], None, "chatcmpl-x"):
                pass

    asyncio.run(go())


def test_echo_with_logprobs_as_vllm(app):
    """A completion with echo and logprobs gives the logprobs of the prompt tokens first (the first one None), then
    those of the reply, with running text offsets; the stream sends the prompt part with the echoed text."""
    client, engine = app
    engine.reply = ids("c d") + [EOS]
    body = {**CMPL, "echo": True, "logprobs": 1, "max_tokens": 3}
    r = client.post("/v1/completions", json=body).json()["choices"][0]
    lp = r["logprobs"]
    assert lp["tokens"][:2] == ["a", "b"] and lp["token_logprobs"][:2] == [None, -1.0]
    assert lp["top_logprobs"][0] is None and lp["top_logprobs"][1] == {"b": -1.0}
    assert lp["token_logprobs"][2:] == [-0.5, -0.5, -0.5] and lp["text_offset"] == [0, 1, 2, 3, 4]
    assert "prompt_logprobs" not in r
    s = _events(client.post("/v1/completions", json={**body, "stream": True}))
    first = s[0]["choices"][0]
    assert first["text"] == r["text"][: len(first["text"])] and first["logprobs"]["tokens"] == ["a", "b"]
    assert [t for e in s for t in e["choices"][0]["logprobs"]["tokens"]] == lp["tokens"]


def test_top_logprobs_needs_logprobs(app):
    """A chat top_logprobs without logprobs true is refused (vLLM and llama.cpp); before, it had no effect."""
    client, _ = app
    assert client.post("/v1/chat/completions", json={**CHAT, "top_logprobs": 2}).status_code == 400
    assert client.post("/v1/chat/completions", json={**CHAT, "top_logprobs": 0}).status_code == 200
    r = client.post("/v1/chat/completions", json={**CHAT, "top_logprobs": 2, "logprobs": True}).json()
    assert len(r["choices"][0]["logprobs"]["content"][0]["top_logprobs"]) == 2


def test_concurrent_first_dry_requests_get_the_breakers_of_the_whole_vocabulary(tmp_path, monkeypatch):
    """The text of every token is read once (slow on a real vocabulary): two DRY requests at the same time right
    after a start both get the breakers of the whole vocabulary, and so do later ones (no breaker table from half of
    the texts is kept)."""
    import threading
    import time

    import fields_app
    from seventy.api.prefix_tokens import encode_text
    from seventy.engine.chain import dry_breakers

    real = fields_app.tokenizer

    class SlowTexts:
        """The stand-in tokenizer, with a token text read that takes 10 ms (the vocabulary read takes a while)."""

        def __init__(self, tok):
            self._tok = tok

        def __getattr__(self, name):
            return getattr(self._tok, name)

        def decode(self, ids, **kw):
            if len(ids) == 1:
                time.sleep(0.01)
            return self._tok.decode(ids, **kw)

    monkeypatch.setattr(fields_app, "tokenizer", lambda bos=False: SlowTexts(real(bos)))
    tok = real()
    texts = [tok.decode([i], skip_special_tokens=False) for i in range(min(tok.get_vocab_size(), fields_app.VOCAB))]
    want = dry_breakers(["\n", ":", '"', "*"], texts, lambda text: encode_text(tok, text))
    assert (WORDS.index("\n"), ()) in want
    client, engine = make_app(tmp_path, monkeypatch)
    with client:
        engine.reply = ids("c d") + [EOS]
        body = {**CHAT, "dry_multiplier": 0.8}
        codes = []
        runs = [threading.Thread(target=lambda: codes.append(client.post("/v1/chat/completions", json=body)
                                                             .status_code)) for _ in range(2)]
        for t in runs:
            t.start()
        for t in runs:
            t.join(60)
        assert codes == [200, 200]
        assert client.post("/v1/chat/completions", json=body).status_code == 200
    assert [p.dry_breakers for p in engine.params] == [want] * 3


def test_a_second_request_with_an_id_in_use_is_refused_and_the_first_goes_on(app):
    """Two requests with one X-Request-Id at the same time, the first still building its prompt: the second is
    refused (HTTP 400, "in use") and the first one's reply comes in full; no engine request is aborted."""
    import threading
    import time

    client, engine = app
    engine.prompt_delays = {"x": 0.5}
    got = {}

    def first():
        got["first"] = client.post("/v1/chat/completions", headers={"X-Request-Id": "dup"},
                                   json={"messages": [{"role": "user", "content": "x"}]})

    t = threading.Thread(target=first)
    t.start()
    time.sleep(0.15)
    second = client.post("/v1/chat/completions", headers={"X-Request-Id": "dup"}, json=CHAT)
    t.join(30)
    assert second.status_code == 400 and "in use" in second.json()["error"]["message"]
    assert got["first"].status_code == 200 and got["first"].json()["choices"][0]["message"]["content"] == "c d"
    assert engine.aborted == []
    again = client.post("/v1/chat/completions", headers={"X-Request-Id": "dup"}, json=CHAT)
    assert again.status_code == 200
    for _ in range(2):
        streamed = client.post("/v1/chat/completions", headers={"X-Request-Id": "dup"}, json={**CHAT, "stream": True})
        assert streamed.status_code == 200 and streamed.text.endswith("data: [DONE]\n\n")


def test_the_format_fields_of_llama_cpp_and_vllm_map_onto_constrained_decoding():
    """llama.cpp's json_schema and vLLM's structured_outputs json (object or JSON text) and json_object become
    response_format, vLLM's structural_tag a response_format of that type; llama.cpp's grammar (GBNF or Lark) and
    vLLM's structured_outputs grammar, regex and choice become the reply grammar (Lark text). More than one format
    field: response_format replaces the format of its kind (vLLM's structured_outputs, llama.cpp's json_schema; a
    json_object without a schema keeps json_schema, as llama.cpp); vLLM's structural_tag in both forms (structures
    and triggers; XGrammar's format); different formats, an empty or unknown kind, a format that is not valid and
    wrong types are refused. Chat and completion requests take them all."""
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
    norm = lambda **kw: fields.normalize({"messages": [], **kw}, fields.CHAT)
    want = {"type": "json_schema", "json_schema": {"name": "json_schema", "schema": schema}}
    assert norm(json_schema=schema)["response_format"] == want and "json_schema" not in norm(json_schema=schema)
    assert norm(structured_outputs={"json": json.dumps(schema)})["response_format"]["json_schema"]["schema"] == schema
    assert norm(structured_outputs={"json_object": True})["response_format"] == {"type": "json_object"}
    assert norm(grammar='root ::= "a"')["grammar"] == 'root ::= "a"'
    assert norm(structured_outputs={"regex": "a/b+"})["grammar"] == "start: /a\\/b+/"
    assert norm(structured_outputs={"choice": ["x", 'y"z']})["grammar"] == 'start: "x" | "y\\"z"'
    assert norm(structured_outputs={"grammar": 'root ::= "a"', "disable_fallback": True})["grammar"] == 'root ::= "a"'
    assert "grammar" not in norm(grammar="") and "response_format" not in norm(json_schema={})
    other = {"type": "object", "properties": {"b": {"type": "string"}}}
    rf = {"type": "json_schema", "json_schema": {"name": "r", "schema": schema}}
    assert norm(response_format=rf, json_schema=other)["response_format"] == rf
    assert norm(response_format=rf, structured_outputs={"json": other})["response_format"] == rf
    assert norm(response_format={"type": "json_object"}, json_schema=other)["response_format"]["json_schema"][
        "schema"] == other
    assert norm(response_format={"type": "json_object", "schema": other})["response_format"]["json_schema"][
        "schema"] == other
    assert norm(json_schema=schema, structured_outputs={"json": schema})["response_format"] == want
    tag = {"structures": [{"begin": "<f=a>", "schema": schema, "end": "</f>"}], "triggers": ["<f="]}
    assert norm(structured_outputs={"structural_tag": json.dumps(tag)})["response_format"] == {
        "type": "structural_tag", **tag}
    assert norm(response_format={"type": "structural_tag", **tag})["response_format"] == {"type": "structural_tag",
                                                                                          **tag}
    fmt = {"type": "triggered_tags", "triggers": ["<f="], "tags": [
        {"begin": "<f=a>", "content": {"type": "json_schema", "json_schema": schema}, "end": "</f>"}]}
    xgr = {"type": "structural_tag", "format": fmt}
    assert norm(structured_outputs={"structural_tag": json.dumps(xgr)})["response_format"] == xgr
    assert norm(response_format=xgr)["response_format"] == xgr
    for bad, words in ((dict(json_schema=schema, grammar='root ::= "a"'), "give one of them"),
                       (dict(response_format={"type": "json_object"}, structured_outputs={"regex": "a"}), "give one"),
                       (dict(response_format=rf, structured_outputs={"json_object": True}), "give one"),
                       (dict(structured_outputs={"regex": "a", "choice": ["b"]}), "exactly one"),
                       (dict(structured_outputs={"structural_tag": {"type": "structural_tag", "format": {}}}),
                        "format type"),
                       (dict(response_format={"type": "structural_tag",
                                              "format": {"type": "tag", "begin": "<a>", "end": "</a>"}}), "content"),
                       (dict(structured_outputs={"structural_tag": {"structures": [], "triggers": []}}), "non-empty"),
                       (dict(response_format={"type": "structural_tag", "structures": [
                           {"begin": "<g>", "schema": {}, "end": ""}], "triggers": ["<f"]}), "none of the triggers"),
                       (dict(structured_outputs={"choice": "a"}), "list of strings"),
                       (dict(json_schema="{}"), "object"), (dict(grammar=["a"]), "grammar text")):
        with pytest.raises(ValueError, match=words):
            norm(**bad)
    for name in ("response_format", "json_schema", "grammar", "structured_outputs", "grammar_lazy",
                 "grammar_triggers", "preserved_tokens"):
        assert name in fields.taken(fields.CHAT) and name in fields.taken(fields.COMPLETIONS)
