"""The request fields of the chat and completion endpoints (seventy.api.fields): every field of the OpenAI-compatible
servers of vLLM and llama.cpp is applied, or refused with HTTP 400 and the reason when it has a value that changes the
reply; neutral values pass; unknown fields are reported once."""

import pytest

from fields_app import EOS, ids, make_app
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
    assert not set(fields.REFUSED) & set(fields.PENDING)


@pytest.mark.parametrize("name,value,reason", [
    ("use_beam_search", True, "beam search"),
    ("priority", 3, "order they arrive"),
    ("lora", [{"id": 0, "scale": 0.5}], "LoRA"),
    ("n_keep", 12, "context"),
    ("id_slot", 2, "slots"),
    ("grammar", "root ::= \"a\"", "constrained decoding"),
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


def test_completions_refuse_response_format(app):
    client, _ = app
    r = client.post("/v1/completions", json={**CMPL, "response_format": {"type": "json_object"}})
    assert r.status_code == 400 and "chat requests" in r.json()["error"]["message"]


def test_stream_options_fields(app):
    client, _ = app
    r = client.post("/v1/chat/completions", json={**CHAT, "stream": True,
                                                  "stream_options": {"include_usage": True,
                                                                     "continuous_usage_stats": True}})
    assert r.status_code == 400 and "continuous_usage_stats" in r.json()["error"]["message"]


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
