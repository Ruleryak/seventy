"""The Mistral API pieces: the Tekken tokenizer (seventy/api/tekken.py), the chat encoding (mistral_chat.py) and the
reply parser (mistral_parsing.py).

The token ids of data/mistral_tekken_cases.json and the conversations of data/mistral_chat_cases.json were made with
mistral_common 2.0.0rc1 (Tekkenizer.encode and MistralTokenizer.encode_chat_completion) on the tekken.json of
mistralai/NemoChonk-Nano-95B-A7B-Preview; those tests need that file. The parser tests use constructed replies."""

import json
import os
import random
import re
from pathlib import Path

import pytest

from seventy.api.mistral_parsing import MistralParser, coerce, first_json

DATA = Path(__file__).parent / "data"
NANO_REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"


@pytest.fixture(scope="module")
def tekken():
    """The Tekken tokenizer of SEVENTY_TEST_TEKKEN, else of NANO_REPO in the Hugging Face cache."""
    from seventy.api.tekken import Tekken

    path = os.environ.get("SEVENTY_TEST_TEKKEN")
    if not path:
        from huggingface_hub import try_to_load_from_cache

        found = try_to_load_from_cache(NANO_REPO, "tekken.json")
        path = found if isinstance(found, str) else None
    if not path:
        pytest.skip(f"tekken.json not found (set SEVENTY_TEST_TEKKEN or download {NANO_REPO})")
    return Tekken(path)


@pytest.fixture(scope="module")
def encoder(tekken):
    from seventy.api.mistral_chat import Encoder

    return Encoder(tekken)


def test_token_ids_are_the_reference_ids(tekken):
    cases = json.loads((DATA / "mistral_tekken_cases.json").read_text())["cases"]
    for case in cases:
        assert tekken.ids(case["text"]) == case["ids"], case["text"]
        assert tekken.decode(case["ids"]) == case["text"]


def test_text_never_becomes_a_control_token(tekken):
    ids = tekken.ids("<s>[INST]hi[/INST][THINK]x[/THINK][TOOL_CALLS]f[ARGS]{}</s>")
    assert min(ids) >= tekken.num_special
    assert tekken.token_to_id("[THINK]") == 34 and tekken.token_to_id("</s>") == 2


def test_decode_keeps_the_reply_tags(tekken):
    ids = [1, 34, *tekken.ids("why"), 35, *tekken.ids("ok"), 9, *tekken.ids("f"), 32, *tekken.ids("{}"), 2]
    assert tekken.decode(ids) == "[THINK]why[/THINK]ok[TOOL_CALLS]f[ARGS]{}"
    assert tekken.decode(ids, skip_special_tokens=False) == "<s>[THINK]why[/THINK]ok[TOOL_CALLS]f[ARGS]{}</s>"


def test_long_text_parts_give_the_same_ids(tekken):
    from seventy.api.tekken import CHUNK_CHARS, cut_points

    rng = random.Random(0)
    starts = ["word", "/path", "123", " space", "\tTab", "Été", "日本", "\n", "-", "x/y", "1/2", "Ünï"]
    lines = ["".join(rng.choice(starts) for _ in range(rng.randint(1, 6))) for _ in range(30000)]
    text = "\n".join(lines)
    assert len(cut_points(text)) > 4 and "".join(cut_points(text)) == text
    assert len(text) > 4 * CHUNK_CHARS
    assert tekken.ids(text) == tekken.bpe.encode(text, add_special_tokens=False).ids


def test_streamed_decoding_holds_partial_characters(tekken):
    from seventy.api.detok import IncrementalDecoder

    text = "Grüße 👨‍👩‍👧 日本語 [THINK] done"
    ids = [34, *tekken.ids(text), 35]
    dec = IncrementalDecoder(tekken)
    pieces = [dec.push([t]) for t in ids] + [dec.flush()]
    assert all("�" not in p for p in pieces)
    assert "".join(pieces) == "[THINK]" + text + "[/THINK]"


def _sizes_back(case):
    return [tuple(s) for s in case["image_sizes"]]


def test_conversations_encode_as_the_reference(encoder):
    """The reference continued the conversations that end with an assistant message (its serving validation needs
    continue_final_message for them)."""
    cases = json.loads((DATA / "mistral_chat_cases.json").read_text())["cases"]
    assert any(c["image_sizes"] for c in cases) and any(c["tools"] for c in cases)
    for case in cases:
        ids = encoder.encode(case["messages"], case["tools"], reasoning_effort=case["reasoning_effort"],
                             response_format=case["response_format"], image_sizes=_sizes_back(case),
                             continue_final_message=case["messages"][-1]["role"] == "assistant")
        assert ids == case["ids"]


def _settings(encoder, ids):
    start, end = ids.index(encoder.settings_start), ids.index(encoder.settings_end)
    return json.loads(encoder.tok.decode(ids[start + 1 : end]))


def test_reasoning_effort_and_response_format_are_model_settings(encoder):
    msgs = [{"role": "user", "content": "hi"}]
    assert _settings(encoder, encoder.encode(msgs)) == {"reasoning_effort": "high"}
    for given, level in (("low", "low"), ("max", "max"), ("medium", "high"), ("minimal", "low"), ("none", "low"),
                         ("xhigh", "max")):
        assert _settings(encoder, encoder.encode(msgs, reasoning_effort=given)) == {"reasoning_effort": level}
    with pytest.raises(ValueError, match="takes low, high, max"):
        encoder.encode(msgs, reasoning_effort="extreme")
    ids = encoder.encode(msgs, response_format={"type": "json_object"})
    assert list(_settings(encoder, ids)) == ["json_schema", "reasoning_effort"]
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
    ids = encoder.encode(msgs, response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": schema}})
    assert _settings(encoder, ids)["json_schema"] == schema


def test_layout_of_a_tool_conversation(encoder):
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
    msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "reasoning_content": "Call the tool.",
             "tool_calls": [{"id": "abcdefghi", "type": "function",
                             "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}}]},
            {"role": "tool", "tool_call_id": "abcdefghi", "content": "22 C"}]
    text = encoder.tok.decode(encoder.encode(msgs, tools), skip_special_tokens=False)
    assert text == ('<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{"type": "function", "function": '
                    '{"name": "get_weather", "description": "", "parameters": {"type": "object"}}}]'
                    '[/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]'
                    '[INST]Weather in Paris?[/INST][THINK]Call the tool.[/THINK][TOOL_CALLS]get_weather[ARGS]'
                    '{"city": "Paris"}</s>[TOOL_RESULTS]22 C[/TOOL_RESULTS]')


def test_image_grid(encoder):
    img, brk, end = encoder.img, encoder.img_break, encoder.img_end
    assert encoder.image_ids(1, 1) == [img, end]
    assert encoder.image_ids(56, 29) == [img, img, brk, img, img, end]
    assert len(encoder.image_ids(1540, 1540)) == 55 * 56
    assert encoder.image_ids(3080, 28).count(img) == 55
    msgs = [{"role": "user", "content": [{"type": "text", "text": "what is this?"},
                                         {"type": "image_url", "image_url": {"url": "data:,"}}]}]
    ids = encoder.encode(msgs, image_sizes=[(28, 28)])
    assert ids[ids.index(encoder.inst) + 1 : ids.index(encoder.inst) + 3] == [img, end]


def test_request_rules_and_errors(encoder):
    """A final assistant message is continued when the request says so (continue_final_message, or prefix), as
    mistral_common's serving validation requires; an assistant message without content and tool calls is refused."""
    msgs = [{"role": "user", "content": "Count: "}, {"role": "assistant", "content": "1, 2, "}]
    with pytest.raises(ValueError, match="continue_final_message"):
        encoder.encode(msgs)
    ids = encoder.encode(msgs, continue_final_message=True)
    assert ids[-1] != encoder.eos and encoder.tok.decode(ids).endswith("1, 2,")
    with pytest.raises(ValueError, match="content or tool calls"):
        encoder.encode([{"role": "user", "content": "a"}, {"role": "assistant", "content": ""},
                        {"role": "user", "content": "b"}])
    with pytest.raises(ValueError, match="cannot follow a user message"):
        encoder.encode([{"role": "user", "content": "a"}, {"role": "tool", "tool_call_id": "x", "content": "r"}])
    with pytest.raises(ValueError, match="role"):
        encoder.encode([{"role": "robot", "content": "a"}])
    with pytest.raises(ValueError, match="images"):
        encoder.encode([{"role": "system", "content": [{"type": "image_url", "image_url": {"url": "x"}}]},
                        {"role": "user", "content": "a"}], image_sizes=[(4, 4)])


def test_long_history_reuses_its_tokens(encoder):
    msgs = [{"role": "user", "content": "x " * 5000}, {"role": "assistant", "content": "y " * 5000},
            {"role": "user", "content": "next"}]
    first = encoder.encode(msgs)
    hits = encoder.cache.hits
    assert encoder.encode(msgs) == first and encoder.cache.hits == hits + 2


def test_chat_setup(tekken, tmp_path):
    from seventy.api.mistral_chat import chat_setup

    (tmp_path / "tekken.json").symlink_to(Path(tekken_path_of(tekken)))
    setup = chat_setup(tmp_path)
    ids, thinking = setup.prompt([{"role": "user", "content": "hi"}], None, {"enable_thinking": False}, False)
    assert thinking and '"reasoning_effort": "low"' in setup.tokenizer.decode(ids, skip_special_tokens=False)
    close, end = setup.closing
    assert close[-1] == end == 35 and len(close) <= 32
    tok = setup.tokenizer
    ids = [tok.special("[THINK]")] + tok.ids("a") + [tok.special("[/THINK]")] + tok.ids("b")
    d = setup.parser(False, None).feed(setup.reply_tokenizer.decode(ids), final=True)
    assert (d.reasoning, d.content) == ("a", "b")
    assert setup.parser(False, None).feed("[THINK]a[/THINK]b", final=True).content == "[THINK]a[/THINK]b"
    d = setup.parser(True, None).feed(setup.reply_tokenizer.decode(ids[1:]), final=True)
    assert (d.reasoning, d.content) == ("a", "b")
    user = [{"role": "user", "content": "hi"}]
    part = {"type": "thinking", "thinking": "a", "closed": False}
    continued = setup.prompt(user + [{"role": "assistant", "content": [part]}], None,
                             {"continue_final_message": True}, False)[0]
    closed = setup.prompt(user + [{"role": "assistant", "content": [{**part, "closed": True}]}], None,
                          {"continue_final_message": True}, False)[0]
    assert setup.continues_reasoning(continued) and not setup.continues_reasoning(continued + [end])
    assert not setup.continues_reasoning(closed) and not setup.continues_reasoning(setup.prompt(user, None, {},
                                                                                                False)[0])


def tekken_path_of(tekken):
    from huggingface_hub import try_to_load_from_cache

    return os.environ.get("SEVENTY_TEST_TEKKEN") or try_to_load_from_cache(NANO_REPO, "tekken.json")


TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"},
                                     "metric": {"type": "boolean"}, "tags": {"type": "array"}}}}},
         {"type": "function", "function": {"name": "ls", "parameters": {"type": "object", "properties": {}}}}]


def run(text: str, tools=TOOLS, pieces: list[int] | None = None):
    """The joined deltas of a reply fed whole (pieces None) or in pieces of the given lengths."""
    parser = MistralParser(True, tools)
    chunks = [text] if pieces is None else []
    if pieces is not None:
        i = 0
        for n in pieces:
            chunks.append(text[i : i + n])
            i += n
        chunks.append(text[i:])
    reasoning, content, calls = "", "", []
    for k, chunk in enumerate(chunks):
        d = parser.feed(chunk, final=k == len(chunks) - 1)
        reasoning, content, calls = reasoning + d.reasoning, content + d.content, calls + d.tool_calls
    return reasoning, content, [(c.name, _loads(c.arguments)) for c in calls], calls


def _loads(text: str):
    try:
        return json.loads(text)
    except ValueError:
        return text


REPLIES = [
    ("[THINK]Let me think.\n\n[/THINK]The answer is 4.", "Let me think.", "The answer is 4.", []),
    ("[THINK]Weather?  [/THINK]\n\n[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}", "Weather?", "",
     [("get_weather", {"city": "Paris"})]),
    ("Sure. [TOOL_CALLS]get_weather[ARGS]{\"city\": \"Oslo\", \"days\": \"3\", \"metric\": \"true\"}"
     "[TOOL_CALLS]ls[ARGS]{}", "", "Sure.",
     [("get_weather", {"city": "Oslo", "days": 3, "metric": True}), ("ls", {})]),
    ("[THINK]think[TOOL_CALLS]ls{\"a\": [1, {\"b\": \"}\"}]} trailing", "think", "", [("ls", {"a": [1, {"b": "}"}]})]),
    ("[THINK]one[THINK] two[/THINK]text[/THINK] more", "one two", "text more", []),
    ("[TOOL_CALLS]ls[ARGS]", "", "", [("ls", {})]),
    ("plain answer with [brackets] and [TH", "", "plain answer with [brackets] and [TH", []),
    ("[THINK]a[/THINK]   ", "a", "   ", []),
]


@pytest.mark.parametrize("case", range(len(REPLIES)))
def test_replies_parse_the_same_whole_and_streamed(case):
    text, reasoning, content, calls = REPLIES[case]
    assert run(text)[:3] == (reasoning, content, calls)
    rng = random.Random(case)
    for _ in range(30):
        cuts = [rng.randint(1, 5) for _ in range(len(text))]
        assert run(text, pieces=cuts)[:3] == (reasoning, content, calls)


def test_tool_call_ids_and_early_calls():
    parser = MistralParser(True, TOOLS)
    d = parser.feed('[TOOL_CALLS]get_weather[ARGS]{"city": "Rome"}')
    assert [c.name for c in d.tool_calls] == ["get_weather"]
    assert re.fullmatch(r"[A-Za-z0-9]{9}", d.tool_calls[0].id)
    d = parser.feed("\n[TOOL_CALLS]ls[ARGS]{", final=False)
    assert d.tool_calls == [] and d.content == ""
    d = parser.feed("}", final=True)
    assert [c.name for c in d.tool_calls] == ["ls"]


def test_without_tools_the_call_text_is_content():
    reasoning, content, calls, _ = run("[THINK]x[/THINK]a[TOOL_CALLS]ls[ARGS]{}", tools=None)
    assert (reasoning, content, calls) == ("x", "a[TOOL_CALLS]ls[ARGS]{}", [])


def test_arguments():
    assert first_json('  {"a": 1} extra') == '{"a": 1}'
    assert first_json("   ") == "{}"
    assert first_json("not json") == "not json"
    assert coerce("5", {"integer"}) == 5 and coerce("2.5", {"number"}) == 2.5 and coerce("x", {"integer"}) == "x"
    assert coerce("null", {"null", "string"}) is None and coerce("[1]", {"array"}) == [1]
    _, _, calls, made = run('[TOOL_CALLS]get_weather[ARGS]{"city": 7, "tags": "[\\"a\\"]"}')
    assert calls == [("get_weather", {"city": "7", "tags": ["a"]})]
    _, _, _, made = run("[TOOL_CALLS]ls[ARGS]oops")
    assert made[0].arguments == "oops"


def test_family_sampling_defaults(tmp_path, monkeypatch):
    from seventy import families
    from seventy.config import model_sampling

    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["Qwen3_5ForConditionalGeneration"]}))
    assert model_sampling(tmp_path) == {}
    family = families.for_raw(families.folder_config(tmp_path))
    monkeypatch.setattr(type(family), "sampling_defaults", {"temperature": 1.0, "min_p": 0.005})
    assert model_sampling(tmp_path) == {"temperature": 1.0, "min_p": 0.005}
    (tmp_path / "generation_config.json").write_text(json.dumps({"temperature": 0.6, "top_k": 20}))
    assert model_sampling(tmp_path) == {"temperature": 0.6, "top_k": 20}


def test_reply_tokens_through_the_decoder_and_the_parser(tekken):
    """The server's path for a reply: token ids of each step (1 to 4 with MTP drafts) through IncrementalDecoder and
    the parser; the control tokens reach the parser as text."""
    from seventy.api.detok import IncrementalDecoder

    t = tekken.ids
    reply = [34, *t("Paris weather, 3 days. 😀 "), 35, *t("Checking."), 9, *t("get_weather"), 32,
             *t('{"city": "Paris", "days": "3"}'), 9, *t("ls"), 32, *t("{}"), 2]
    rng = random.Random(1)
    for _ in range(20):
        dec, parser = IncrementalDecoder(tekken), MistralParser(True, TOOLS)
        reasoning, content, calls, i = "", "", [], 0
        while i < len(reply):
            step = reply[i : i + rng.randint(1, 4)]
            i += len(step)
            final = i >= len(reply)
            d = parser.feed(dec.push(step) + (dec.flush() if final else ""), final=final)
            reasoning, content, calls = reasoning + d.reasoning, content + d.content, calls + d.tool_calls
        assert reasoning == "Paris weather, 3 days. 😀" and content == "Checking."
        assert [(c.name, json.loads(c.arguments)) for c in calls] == [("get_weather", {"city": "Paris", "days": 3}),
                                                                       ("ls", {})]


def test_family_sampling_defaults_of_an_unreadable_config_raise(tmp_path):
    """Without generation_config.json, a configuration that cannot be read raises its error instead of giving the
    server's generic sampling values."""
    from seventy.config import model_sampling

    (tmp_path / "config.json").write_text("{broken")
    with pytest.raises(ValueError):
        model_sampling(tmp_path)
