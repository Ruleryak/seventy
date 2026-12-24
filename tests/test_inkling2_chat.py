"""Chat handling of Inkling 2 models (seventy/api/inkling2_chat.py): the reply parser on synthetic replies, and the
prompt tokens against transformers' apply_chat_template with the checkpoint's tokenizer (when
thinkingmachines/Inkling-2-Mini is in the Hugging Face cache, or SEVENTY_TEST_INKLING_MODEL)."""

import json
import os
from pathlib import Path

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from seventy.api.inkling2_chat import Inkling2Parser, template_options

THINK = "<|message_model|><|content_thinking|>The user asks 2 + 2.<|end_message|>"
TEXT = "<|message_model|><|content_text|>It is 4.<|end_message|>"
CALL = ('<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Paris",'
        '"days":2}}<|end_message|>')


def feed_all(text: str, step: int):
    p = Inkling2Parser()
    reasoning, content, calls = "", "", []
    for i in range(0, len(text), step):
        chunk = text[i : i + step]
        d = p.feed(chunk, final=i + step >= len(text))
        reasoning, content, calls = reasoning + d.reasoning, content + d.content, calls + d.tool_calls
    return reasoning, content, calls


@pytest.mark.parametrize("step", [1, 3, 7, 1000])
def test_thinking_and_text(step):
    reasoning, content, calls = feed_all(THINK + TEXT, step)
    assert (reasoning, content, calls) == ("The user asks 2 + 2.", "It is 4.", [])


@pytest.mark.parametrize("step", [1, 5, 1000])
def test_tool_call(step):
    reasoning, content, calls = feed_all(THINK + CALL, step)
    assert reasoning == "The user asks 2 + 2." and content == ""
    assert [(c.name, json.loads(c.arguments)) for c in calls] == [("get_weather", {"city": "Paris", "days": 2})]


def test_unfinished_and_broken():
    assert feed_all("<|message_model|><|content_text|>cut off", 4)[1] == "cut off"
    reasoning, content, calls = feed_all("<|message_model|>f<|content_invoke_tool_json|>{not json<|end_message|>", 2)
    assert calls == [] and content == "{not json"
    assert feed_all("plain text", 3)[1] == "plain text"


def test_template_options():
    assert template_options({"enable_thinking": False}) == {"reasoning_effort": "none"}
    assert template_options({"reasoning_effort": "high"}) == {"reasoning_effort": "high"}
    with pytest.raises(ValueError):
        template_options({"reasoning_effort": "huge"})


@pytest.fixture(scope="module")
def inkling_folder():
    override = os.environ.get("SEVENTY_TEST_INKLING_MODEL")
    if override:
        return Path(override)
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download("thinkingmachines/Inkling-2-Mini", local_files_only=True,
                                      allow_patterns=["*.json", "*.jinja"]))
    except LocalEntryNotFoundError:
        pytest.skip("thinkingmachines/Inkling-2-Mini is not in the Hugging Face cache")


@pytest.mark.parametrize("effort", [None, "none", "high", 0.5])
def test_prompt_tokens_match_transformers(inkling_folder, effort):
    transformers = pytest.importorskip("transformers")
    from seventy.api.inkling2_chat import prompt_encoder

    tok = transformers.PreTrainedTokenizerFast(tokenizer_file=str(inkling_folder / "tokenizer.json"))
    tok.chat_template = (inkling_folder / "chat_template.jinja").read_text()
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city",
                                               "parameters": {"type": "object",
                                                              "properties": {"city": {"type": "string"}}}}}]
    messages = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather in Paris?"},
                {"role": "assistant", "reasoning_content": "Use the tool.",
                 "tool_calls": [{"id": "c1", "type": "function",
                                 "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "Sunny, 21 C"}]
    kwargs = {} if effort is None else {"reasoning_effort": effort}
    hf_messages = json.loads(json.dumps(messages))
    hf_messages[2]["tool_calls"][0]["function"]["arguments"] = {"city": "Paris"}
    expected = tok.apply_chat_template(hf_messages, tools=tools, tokenize=True, **kwargs)
    expected = list(expected["input_ids"]) if hasattr(expected, "keys") else list(expected)
    _, prompt, _ = prompt_encoder(inkling_folder)
    ids, thinking = prompt(messages, tools, kwargs, False)
    assert ids == expected and thinking
