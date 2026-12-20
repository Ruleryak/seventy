"""MiniCPM5's reply parser (reasoning, content, tool calls with CDATA values), and the chat template of the checkpoint
when it is in the Hugging Face cache (openbmb/MiniCPM5-15B-A2.5B, or the folder in SEVENTY_TEST_MINICPM5_MODEL)."""

import json
import os
from pathlib import Path

import pytest

from seventy.api.minicpm5_chat import MiniCPM5OutputParser

TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "days": {"type": "integer"}, "options": {"type": "object"}}}}},
         {"type": "function", "function": {"name": "run", "parameters": {"properties": {"code": {"type": "string"}}}}}]


def feed_all(parser, text: str, step: int):
    """Reasoning, content and tool calls of text fed in pieces of step characters."""
    reasoning, content, calls = "", "", []
    for i in range(0, len(text), step):
        d = parser.feed(text[i : i + step])
        reasoning, content, calls = reasoning + d.reasoning, content + d.content, calls + d.tool_calls
    d = parser.feed("", final=True)
    return reasoning + d.reasoning, content + d.content, calls + d.tool_calls


@pytest.mark.parametrize("step", [1, 3, 7, 1000])
def test_reasoning_content_and_calls_in_any_pieces(step):
    text = ("Check the city.\n</think>\n\nI will look.\n"
            '<function name="get_weather"><param name="city">Paris</param><param name="days">3</param>'
            '<param name="options"><![CDATA[{"unit": "C",\n "wind": true}]]></param></function>\n'
            '<function name="run"><param name="code"><![CDATA[if a < b:\n    print("</function>")]]></param>'
            "</function>")
    reasoning, content, calls = feed_all(MiniCPM5OutputParser(True, TOOLS), text, step)
    assert reasoning == "Check the city.\n"
    assert content.rstrip("\n") == "I will look."
    assert [c.name for c in calls] == ["get_weather", "run"]
    assert json.loads(calls[0].arguments) == {"city": "Paris", "days": 3, "options": {"unit": "C", "wind": True}}
    assert json.loads(calls[1].arguments) == {"code": 'if a < b:\n    print("</function>")'}


def test_without_tools_the_markup_stays_content():
    reasoning, content, calls = feed_all(MiniCPM5OutputParser(False, None),
                                         '<function name="f"><param name="a">1</param></function>', 5)
    assert reasoning == "" and calls == [] and content.startswith("<function")


def test_a_broken_call_stays_content():
    _, content, calls = feed_all(MiniCPM5OutputParser(False, TOOLS), '<function oops</function>', 4)
    assert calls == [] and content == "<function oops</function>"


@pytest.fixture(scope="module")
def minicpm5_path():
    given = os.environ.get("SEVENTY_TEST_MINICPM5_MODEL")
    if given:
        return Path(given)
    from huggingface_hub import snapshot_download

    try:
        path = Path(snapshot_download("openbmb/MiniCPM5-15B-A2.5B", local_files_only=True,
                                      allow_patterns=["*.json", "*.jinja"]))
    except Exception:
        pytest.skip("openbmb/MiniCPM5-15B-A2.5B is not in the Hugging Face cache")
    if not (path / "tokenizer.json").is_file():
        pytest.skip("the MiniCPM5 checkpoint has no tokenizer.json in the cache yet")
    return path


def test_prompt_renders_the_template_with_the_bos_token(minicpm5_path):
    from seventy import families
    from seventy.config import load_config

    cfg = load_config(minicpm5_path)
    setup = families.of(cfg).chat(minicpm5_path, cfg)
    messages = [{"role": "user", "content": "Hello"}]
    ids, thinking = setup.prompt(messages, None, {}, False)
    text = setup.tokenizer.decode(ids, skip_special_tokens=False)
    assert thinking and text.endswith("<|im_start|>assistant\n<think>\n") and ids[0] == 0
    ids, thinking = setup.prompt(messages, None, {"enable_thinking": False}, False)
    assert not thinking
    assert setup.tokenizer.decode(ids, skip_special_tokens=False).endswith("<think>\n\n</think>\n\n")
    history = messages + [{"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "sunny"}]
    ids, _ = setup.prompt(history, TOOLS, {}, False)
    text = setup.tokenizer.decode(ids, skip_special_tokens=False)
    assert '<function name="get_weather"><param name="city">Paris</param></function>' in text
    assert "<tool_response>\nsunny\n</tool_response>" in text
    assert setup.closing[1] == setup.tokenizer.token_to_id("</think>")


def test_replies_keep_the_tool_call_tags(minicpm5_path):
    """The tool-call tags are special tokens in MiniCPM5's tokenizer; the chat setup decodes them as text, so the
    parser finds the call."""
    from seventy import families
    from seventy.config import load_config

    cfg = load_config(minicpm5_path)
    setup = families.of(cfg).chat(minicpm5_path, cfg)
    text = '<function name="get_weather"><param name="city">Paris</param></function>'
    ids = setup.tokenizer.encode(text, add_special_tokens=False).ids
    assert setup.tokenizer.decode(ids, skip_special_tokens=True) == text
    d = setup.parser(False, TOOLS).feed(setup.tokenizer.decode(ids, skip_special_tokens=True), final=True)
    assert d.tool_calls and json.loads(d.tool_calls[0].arguments) == {"city": "Paris"}
