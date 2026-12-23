"""MiniCPM5's reply parser (reasoning, content, tool calls with CDATA values), and the chat template of the checkpoint
when it is in the Hugging Face cache (openbmb/MiniCPM5-15B-A2.5B, or the folder in SEVENTY_TEST_MINICPM5_MODEL)."""

import json
import os
from pathlib import Path

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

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
    except LocalEntryNotFoundError:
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


def test_the_reasoning_that_the_model_opens_itself_is_in_the_reply(minicpm5_path, tmp_path, monkeypatch):
    """The templates of MiniCPM5-2B and -1B end the prompt without <think> when the request does not set
    enable_thinking; the model then writes <think> itself. The whole reply and the stream give that text as
    reasoning_content and the rest as content (the whole reply had no reasoning field before). /tokenize gives the
    tokens of a plain-text prompt (MiniCPM5 has no start token, so only an empty text gives a count of 0) and of
    messages."""
    import shutil
    import types

    from fastapi.testclient import TestClient

    from seventy.api import minicpm5_chat, server
    from seventy.engine.engine import EngineConfig, RequestOutput

    for name in ("tokenizer.json", "tokenizer_config.json", "config.json"):
        shutil.copy(minicpm5_path / name, tmp_path / name)
    (tmp_path / "chat_template.jinja").write_text(
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    family = types.SimpleNamespace(chat=lambda path, cfg: minicpm5_chat.chat_setup(path), sampling_defaults={})
    end = minicpm5_chat.decoding_tokenizer(tmp_path / "tokenizer.json").token_to_id("<|im_end|>")
    cfg = types.SimpleNamespace(image_token_id=None, video_token_id=None, vision_start_token_id=None,
                                vision_end_token_id=None, text=types.SimpleNamespace(vocab_size=200000,
                                                                                    eos_token_ids=(end,)))
    monkeypatch.setattr(server, "load_config", lambda path, yarn_factor=None: cfg)
    monkeypatch.setattr(server.families, "of", lambda c: family)
    monkeypatch.setattr(server, "model_sampling", lambda path: {})
    tok = minicpm5_chat.decoding_tokenizer(tmp_path / "tokenizer.json")
    reply = tok.encode("<think>\nThe user asks for the capital.\n</think>\n\nParis.", add_special_tokens=False).ids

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
            for i in range(0, len(reply), 2):
                last = i + 2 >= len(reply)
                yield RequestOutput(rid, reply[i : i + 2], last, "stop" if last else None,
                                    prompt_tokens=len(prompt), output_tokens=min(i + 2, len(reply)))

    monkeypatch.setattr(server, "EngineClient", StandIn)
    config = server.ServerConfig(engine=EngineConfig(model=str(tmp_path), max_model_len=4096), served_model_name="m")
    body = {"model": "m", "messages": [{"role": "user", "content": "Capital of France?"}]}
    with TestClient(server.create_app(config)) as client:
        msg = client.post("/v1/chat/completions", json=body).json()["choices"][0]["message"]
        assert msg["reasoning_content"] == "The user asks for the capital.\n" and msg["content"] == "Paris."
        r = client.post("/v1/chat/completions", json={**body, "stream": True})
        deltas = [json.loads(line[6:])["choices"][0]["delta"] for line in r.text.splitlines()
                  if line.startswith("data: {")]
        assert "".join(d.get("reasoning_content", "") for d in deltas) == "The user asks for the capital.\n"
        assert "".join(d.get("content") or "" for d in deltas) == "Paris."
        text = "The quick brown fox jumps over the lazy dog. " * 120
        got = client.post("/tokenize", json={"model": "m", "prompt": text}).json()
        assert got["count"] == len(tok.encode(text, add_special_tokens=False).ids) > 1000
        assert client.post("/tokenize", json={"model": "m", "prompt": ""}).json()["count"] == 0
        assert client.post("/tokenize", json={"model": "m", "messages": body["messages"]}).json()["count"] > 5


def test_the_bos_token_is_found_or_the_start_stops(tmp_path):
    """bos_text: tokenizer_config.json's bos_token, else config.json's bos_token_id; a file that cannot be read
    raises its error; none of them stops the start when the template uses bos_token (a prompt without the model's BOS
    token), and gives "" when it does not."""
    from seventy.api.minicpm5_chat import bos_text

    tokenizer = type("T", (), {"id_to_token": lambda self, i: {0: "<s>"}.get(i)})()
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"bos_token": {"content": "<s>"}}))
    assert bos_text(tmp_path, tokenizer) == "<s>"
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({}))
    (tmp_path / "config.json").write_text(json.dumps({"bos_token_id": 0}))
    assert bos_text(tmp_path, tokenizer) == "<s>"
    (tmp_path / "config.json").write_text(json.dumps({}))
    with pytest.raises(ValueError, match="names no BOS token"):
        bos_text(tmp_path, tokenizer)
    assert bos_text(tmp_path, tokenizer, needed=False) == ""
    (tmp_path / "tokenizer_config.json").write_text("{not json")
    with pytest.raises(ValueError):
        bos_text(tmp_path, tokenizer, needed=False)
