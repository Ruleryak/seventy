"""Tool calls that are not valid reach the client with the reason: arguments that are not JSON, or a value that its
schema's type does not allow, give the call an "error" field (and count in /metrics invalid_tool_calls_total); the
Mistral chat encoding rejects the requests that mistral_common's serving validation rejects; Tekken refuses token ids
outside its vocabulary instead of dropping them."""

import json
import os

import pytest

from seventy.api.mistral_parsing import MistralParser
from seventy.api.parsing import OutputParser

NANO_REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"

SCHEMA = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "days": {"type": "integer"}}}}}]


def qwen_call(days: str):
    p = OutputParser(reasoning=False, tools=SCHEMA)
    d = p.feed(f"<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n"
               f"{days}\n</parameter>\n</function>\n</tool_call>", final=True)
    assert len(d.tool_calls) == 1
    return d.tool_calls[0]


def test_qwen_call_with_a_value_of_the_wrong_type_says_so():
    call = qwen_call("two")
    assert json.loads(call.arguments) == {"city": "Paris", "days": "two"}
    assert "days" in call.error and "integer" in call.error
    ok = qwen_call("2")
    assert json.loads(ok.arguments) == {"city": "Paris", "days": 2} and ok.error == ""


def mistral_call(args: str):
    p = MistralParser(tools=SCHEMA)
    d = p.feed(f"[TOOL_CALLS]get_weather[ARGS]{args}", final=True)
    calls = d.tool_calls + p.feed("", final=True).tool_calls
    assert len(calls) == 1
    return calls[0]


def test_mistral_call_with_arguments_that_are_not_json_says_so():
    call = mistral_call("city=Paris")
    assert "not JSON" in call.error


def test_mistral_call_with_a_value_of_the_wrong_type_says_so():
    call = mistral_call('{"city": "Paris", "days": "two"}')
    assert json.loads(call.arguments)["days"] == "two" and "days" in call.error
    ok = mistral_call('{"city": "Paris", "days": "2"}')
    assert json.loads(ok.arguments) == {"city": "Paris", "days": 2} and ok.error == ""


@pytest.fixture
def tekken_encoder():
    """The chat encoding of Nano's tekken.json (SEVENTY_TEST_TEKKEN, else the Hugging Face cache)."""
    from huggingface_hub import try_to_load_from_cache

    from seventy.api.mistral_chat import Encoder
    from seventy.api.tekken import Tekken

    tekken = os.environ.get("SEVENTY_TEST_TEKKEN") or try_to_load_from_cache(NANO_REPO, "tekken.json")
    if not isinstance(tekken, str):
        pytest.skip(f"tekken.json not found (set SEVENTY_TEST_TEKKEN or download {NANO_REPO})")
    return Encoder(Tekken(tekken))


CALL = {"id": "a1b2c3d4e", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}


@pytest.mark.parametrize("case", ["final assistant", "empty assistant", "unknown result id", "unanswered call",
                                  "answered twice", "id form", "prefix not last"])
def test_mistral_encoding_rejects_what_the_reference_rejects(tekken_encoder, case):
    """mistral_common's serving validation (V13) rejects these requests; so does the encoding, with the reason."""
    user = {"role": "user", "content": "Weather in Paris?"}
    call = {"role": "assistant", "content": None, "tool_calls": [CALL]}
    result = {"role": "tool", "tool_call_id": "a1b2c3d4e", "content": "22 C"}
    msgs = {"final assistant": [user, {"role": "assistant", "content": "It is"}],
            "empty assistant": [user, {"role": "assistant", "content": ""}, user],
            "unknown result id": [user, call, dict(result, tool_call_id="zzzzzzzzz")],
            "unanswered call": [user, call, user],
            "answered twice": [user, call, result, result],
            "id form": [user, dict(call, tool_calls=[dict(CALL, id="call_0123456789")]),
                        dict(result, tool_call_id="call_0123456789")],
            "prefix not last": [user, {"role": "assistant", "content": "Hi", "prefix": True}, user]}[case]
    with pytest.raises(ValueError):
        tekken_encoder.encode(msgs, SCHEMA)


def test_mistral_encoding_continues_a_final_assistant_message_on_request(tekken_encoder):
    msgs = [{"role": "user", "content": "Weather in Paris?"}, {"role": "assistant", "content": "It is"}]
    ids = tekken_encoder.encode(msgs, continue_final_message=True)
    assert ids[-len(tekken_encoder.tok.ids("It is")):] == tekken_encoder.tok.ids("It is")
    prefixed = [msgs[0], dict(msgs[1], prefix=True)]
    assert tekken_encoder.encode(prefixed) == ids
    with pytest.raises(ValueError):
        tekken_encoder.encode([msgs[0]], continue_final_message=True)


def test_mistral_encoding_takes_answered_calls(tekken_encoder):
    msgs = [{"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": None, "tool_calls": [CALL]},
            {"role": "tool", "tool_call_id": "a1b2c3d4e", "content": "22 C"}]
    assert tekken_encoder.encode(msgs, SCHEMA)


def test_tekken_refuses_ids_outside_its_vocabulary(tekken_encoder):
    tok = tekken_encoder.tok
    assert tok.decode(tok.ids("hi")) == "hi"
    with pytest.raises(ValueError, match="outside the vocabulary"):
        tok.decode([*tok.ids("hi"), tok.vocab_size])


def test_inkling_call_with_a_value_of_the_wrong_type_says_so():
    from seventy.api.inkling2_chat import Inkling2Parser

    def call(args: dict):
        p = Inkling2Parser(tools=SCHEMA)
        d = p.feed("<|message_model|>get_weather<|content_invoke_tool_json|>"
                   + json.dumps({"name": "get_weather", "args": args}) + "<|end_message|>", final=True)
        return d.tool_calls[0]

    assert "days" in call({"city": "Paris", "days": "two"}).error
    assert call({"city": "Paris", "days": 2}).error == ""
