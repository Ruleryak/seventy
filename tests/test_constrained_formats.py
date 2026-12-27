"""The reply grammars of each family (seventy.api.grammars) on the families' real tokenizers: replies written as the
chat templates write them pass the grammar and end with the end token; replies that break the format or the schema
are refused at the first wrong token. Needs the tokenizer files (environment variables, else the Hugging Face cache);
the Mistral case includes the malformed tool call of the Concise IQ1_M build (get_weather({city: "Lyon"}))."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("llguidance", reason="constrained decoding needs the llguidance package")

from seventy.api.grammars import ReplyFormat, constraint  # noqa: E402
from seventy.engine import constrain  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"},
                                     "unit": {"enum": ["c", "f"]}}, "required": ["city", "days"]}}},
         {"type": "function", "function": {"name": "search", "parameters": {
             "type": "object", "properties": {"q": {"type": "string"}}}}}]
SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}, "n": {"type": "integer"}},
          "required": ["answer", "n"], "additionalProperties": False}
FORCED = dict(forced=True, single=False, json_schema=None, tools=TOOLS[:1], thinking=True)
JSON = dict(forced=False, single=False, json_schema=SCHEMA, tools=None, thinking=True)
AUTO = dict(forced=False, single=False, json_schema=None, tools=TOOLS, thinking=True)


def _file(env: str, repos: tuple[str, ...], name: str) -> Path:
    path = os.environ.get(env)
    if path:
        return Path(path)
    from huggingface_hub import try_to_load_from_cache

    for repo in repos:
        found = try_to_load_from_cache(repo, name)
        if isinstance(found, str):
            return Path(found)
    pytest.skip(f"{name} not found (set {env} or download {repos[0]})")


def _width(folder: Path, default: int) -> int:
    """The model's logits per row (config.json's vocab_size, or params.json's)."""
    for name in ("config.json", "params.json"):
        try:
            raw = json.loads((folder / name).read_text())
        except OSError:
            continue
        raw = raw.get("text_config", raw)
        if raw.get("vocab_size"):
            return int(raw["vocab_size"])
    return default


def _eos(folder: Path, tok, fallback: tuple[str, ...]) -> tuple[int, ...]:
    ids = set()
    for name in ("generation_config.json", "config.json"):
        try:
            raw = json.loads((folder / name).read_text())
        except OSError:
            continue
        e = raw.get("eos_token_id", raw.get("text_config", {}).get("eos_token_id"))
        ids |= set(e if isinstance(e, list) else [e] if e is not None else [])
    return tuple(sorted(ids)) or tuple(tok.token_to_id(t) for t in fallback)


def _check(vocab, fmt, kw, parts, encode, ok: bool) -> None:
    """Feed a reply (text parts and @tag names) through the grammar of kw: ok, it passes and the end token may follow;
    not ok, a token is refused."""
    cons = constraint(fmt, **kw)
    c = constrain.Constrained(cons, vocab.matcher(cons.grammar), vocab.eos)
    ids = []
    for p in parts:
        ids += [fmt.ids[p[1:]]] if p.startswith("@") else encode(p)
    bits = np.empty((1, vocab.words), dtype=np.int32)
    for i, t in enumerate(ids):
        if c.masks([], bits)[0] and not constrain.allowed(bits[0], t):
            assert not ok, f"refused token {i} of {parts}"
            return
        c.advance([t])
    assert ok, f"passed: {parts}"
    assert c.failed is None and c.masks([], bits)[0] and constrain.allowed(bits[0], fmt.eos[0])


def _vocab(tokenizer_file: Path, width: int, eos: tuple[int, ...]):
    return constrain.Vocabulary(tokenizer_file.parent, tokenizer_file, width, eos)


QWEN_CALL = ["@call", "\n<function=get_weather>\n<parameter=city>\nLyon\n</parameter>\n<parameter=days>\n3\n"
                      "</parameter>\n</function>\n", "@call_end"]


def test_qwen_xml_calls_and_json():
    from tokenizers import Tokenizer

    path = _file("SEVENTY_TEST_QWEN_TOKENIZER", ("QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4",), "tokenizer.json")
    tok = Tokenizer.from_file(str(path))
    eos = _eos(path.parent, tok, ("<|im_end|>",))
    vocab = _vocab(path, _width(path.parent, tok.get_vocab_size()), eos)
    fmt = ReplyFormat.of("qwen", tok, eos)
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    _check(vocab, fmt, FORCED, ["I call it.\n", "@think_end", "\n\n"] + QWEN_CALL, enc, True)
    _check(vocab, fmt, FORCED, ["x", "@think_end", "\n\n", "@call",
                                "\n<function=get_weather>\n<parameter=days>\n3\n</parameter>\n<parameter=city>\nLyon\n"
                                "</parameter>\n<parameter=unit>\nc\n</parameter>\n</function>\n", "@call_end"],
           enc, True)
    _check(vocab, fmt, FORCED, ["x", "@think_end", "\n\n", "@call", "\n<function=get_weather>\n<parameter=city>\n"
                                "Lyon\n</parameter>\n<parameter=days>\nthree"], enc, False)
    _check(vocab, fmt, FORCED, ["x", "@think_end", "\n\n", "@call", "\n<function=get_weather>\n<parameter=city>\n"
                                "Lyon\n</parameter>\n</function>"], enc, False)
    _check(vocab, fmt, FORCED, ["x", "@think_end", "\n\nThe weather is"], enc, False)
    _check(vocab, fmt, JSON, ["hmm", "@think_end", "\n\n", '{"answer": "yes", "n": 2}'], enc, True)
    _check(vocab, fmt, JSON, ["hmm", "@think_end", "\n\n", '{"answer": "yes", "n": 2, "x": 1}'], enc, False)
    _check(vocab, fmt, AUTO, ["I may write <tool_call> here", "@think_end", "\n\nSure.\n\n"] + QWEN_CALL, enc, True)
    _check(vocab, fmt, AUTO, ["x", "@think_end", "\n\n", "@call", "\n<function=get_wether>"], enc, False)


def test_qwen4_xml_calls(qwen4_path):
    from seventy.api import qwen4_chat

    path = qwen4_chat.tokenizer_path(qwen4_path)
    tok = qwen4_chat.decoding_tokenizer(path)
    eos = _eos(qwen4_path, tok, ("<|im_end|>",))
    vocab = _vocab(path, _width(qwen4_path, tok.get_vocab_size()), eos)
    fmt = ReplyFormat.of("qwen", tok, eos)
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    _check(vocab, fmt, FORCED, ["I call it.", "@think_end"] + QWEN_CALL, enc, True)
    _check(vocab, fmt, dict(JSON, thinking=False), ["@think", "@think_end", '{"answer": "a", "n": 1}'], enc, True)


def test_minicpm5_function_calls():
    from seventy.api.minicpm5_chat import decoding_tokenizer

    path = _file("SEVENTY_TEST_MINICPM5_TOKENIZER", ("openbmb/MiniCPM5-15B-A2.5B", "openbmb/MiniCPM5-1B"),
                 "tokenizer.json")
    tok = decoding_tokenizer(path)
    eos = _eos(path.parent, tok, ("<|im_end|>",))
    vocab = _vocab(path, _width(path.parent, tok.get_vocab_size()), eos)
    fmt = ReplyFormat.of("minicpm5", tok, eos)
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    call = ["@function", ' name="get_weather">', "@param", ' name="city">', "<![CDATA[A & B\nC]]>", "@param_end",
            "@param", ' name="days">', "3", "@param_end", "@function_end"]
    _check(vocab, fmt, FORCED, ["ok", "@think_end", "\n\n"] + call, enc, True)
    _check(vocab, fmt, FORCED, ["ok", "@think_end", "\n\n", "@function", ' name="get_weather">', "@param",
                                ' name="days">', "x"], enc, False)
    _check(vocab, fmt, JSON, ["ok", "@think_end", "\n\n", '{"answer": "a", "n": 1}'], enc, True)
    _check(vocab, fmt, AUTO, ["ok", "@think_end", "\n\nLet me call.\n"] + call, enc, True)


def test_inkling_tool_messages():
    from seventy.api.inkling2_chat import decoding_tokenizer

    path = _file("SEVENTY_TEST_INKLING_TOKENIZER", ("thinkingmachines/Inkling-2-Mini",), "tokenizer.json")
    tok = decoding_tokenizer(path)
    eos = _eos(path.parent, tok, ("<|content_model_end_sampling|>",))
    vocab = _vocab(path, _width(path.parent, tok.get_vocab_size()), eos)
    fmt = ReplyFormat.of("inkling", tok, eos)
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    think = ["@message", "@thinking", "Need the weather.", "@end"]
    call = ["@message", "get_weather", "@tool", '{"name":"get_weather","args":{"city":"Lyon","days":3}}', "@end"]
    _check(vocab, fmt, FORCED, think + call, enc, True)
    _check(vocab, fmt, FORCED, think + ["@message", "@text"], enc, False)
    _check(vocab, fmt, JSON, think + ["@message", "@text", '{"answer":"a","n":1}', "@end"], enc, True)
    _check(vocab, fmt, AUTO, think + call, enc, True)
    _check(vocab, fmt, AUTO, think + ["@message", "get_weather", "@tool", '{"name":"get_weather","args":{"city":3'],
           enc, False)


def test_mistral_calls_and_the_concise_iq1m_call():
    """Mistral replies: [THINK]..[/THINK] optional, [TOOL_CALLS]NAME[ARGS]{json}. The Concise IQ1_M build wrote
    [TOOL_CALLS]get_weather({city: "Lyon"}) without a grammar (llama.cpp's own unconstrained greedy too): every
    grammar refuses its "(" after the name."""
    from seventy.api.tekken import Tekken

    path = _file("SEVENTY_TEST_TEKKEN", ("mistralai/NemoChonk-Nano-95B-A7B-Preview",), "tekken.json")
    tok = Tekken(path)
    eos = (tok.special_ids["</s>"],)
    vocab = _vocab(path, tok.vocab_size, eos)
    fmt = ReplyFormat.of("mistral", tok, eos)
    call = ["@calls", "get_weather", "@args", '{"city": "Lyon", "days": 3}']
    forced, js, auto = (dict(kw, thinking=False) for kw in (FORCED, JSON, AUTO))
    _check(vocab, fmt, forced, ["@think", "Weather needed.", "@think_end"] + call, tok.ids, True)
    _check(vocab, fmt, forced, call, tok.ids, True)
    _check(vocab, fmt, js, ['{"answer": "a", "n": 1}'], tok.ids, True)
    _check(vocab, fmt, auto, ["Let me check."] + call, tok.ids, True)
    for kw in (forced, auto):
        _check(vocab, fmt, kw, ["@calls", "get_weather", '({city: "Lyon"})'], tok.ids, False)
    _check(vocab, fmt, js, ["Weather needed.", "@think_end", '{"answer": "a", "n": 1}'], tok.ids, False)


def test_mistral_reply_inside_a_continued_thinking_part():
    """A prompt that continues an open thinking part (thinking true): the reply continues the reasoning without
    [THINK] and ends it with [/THINK] (or [TOOL_CALLS] when the reply is calls) before the JSON or the calls."""
    from seventy.api.tekken import Tekken

    path = _file("SEVENTY_TEST_TEKKEN", ("mistralai/NemoChonk-Nano-95B-A7B-Preview",), "tekken.json")
    tok = Tekken(path)
    eos = (tok.special_ids["</s>"],)
    vocab = _vocab(path, tok.vocab_size, eos)
    fmt = ReplyFormat.of("mistral", tok, eos)
    call = ["@calls", "get_weather", "@args", '{"city": "Lyon", "days": 3}']
    _check(vocab, fmt, JSON, [" so it is Lyon.", "@think_end", '{"answer": "a", "n": 1}'], tok.ids, True)
    _check(vocab, fmt, JSON, [" so it is Lyon.", "@think_end", "Hello"], tok.ids, False)
    _check(vocab, fmt, FORCED, [" so it is Lyon.", "@think_end"] + call, tok.ids, True)
    _check(vocab, fmt, FORCED, [" so it is Lyon."] + call, tok.ids, True)
