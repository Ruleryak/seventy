"""XGrammar's structural tags (the form with "format") on llguidance (seventy.api.structural_tags): what the grammars
take, checked with llguidance matchers over a small tokenizer. No model files and no GPU.

data/xgrammar_structural_tags.json holds 46 formats (vLLM's documented examples: the structural tag of its xgrammar
test and of its gpt-oss reasoning parser; the examples of XGrammar's format docstrings; every format type) with
outputs and XGrammar's verdict on each: the outputs were made by hand and by random walks over the masks of both
grammars, and judged with xgrammar 0.2.3 (Grammar.from_structural_tag, testing._is_grammar_accept_string) on a
vocabulary of single bytes. Each output must get the same verdict here."""

import json
import re
from pathlib import Path

import pytest

pytest.importorskip("llguidance", reason="constrained decoding needs the llguidance package")

from seventy.api import fields  # noqa: E402
from seventy.api.grammars import ReplyFormat  # noqa: E402
from seventy.api.reply_rules import ReplyRules, special_tokens  # noqa: E402
from seventy.api.structural_tags import to_lark  # noqa: E402
from test_constrained import WIDTH, tiny_tokenizer  # noqa: E402

DATA = Path(__file__).parent / "data" / "xgrammar_structural_tags.json"
CASES = json.loads(DATA.read_text())["cases"]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """The tiny tokenizer of test_constrained (Qwen's tags as added tokens), its llguidance tokenizer and its control
    tokens by text."""
    import llguidance

    folder = tmp_path_factory.mktemp("tags")
    tok = tiny_tokenizer(folder)
    eos = tok.token_to_id("<|im_end|>")
    lltok = llguidance.LLTokenizer((folder / "tokenizer.json").read_text(), n_vocab=WIDTH, eos_token=[eos])
    return tok, lltok, special_tokens(tok)


def _takes(lltok, grammar: str, data) -> bool:
    """Whether a matcher of grammar takes all the tokens (a list of ids, or the tokens of a text) and can end there."""
    import llguidance

    m = llguidance.LLMatcher(lltok, grammar, log_level=0)
    assert not m.is_error(), m.get_error()
    tokens = data if isinstance(data, list) else lltok.tokenize_bytes(data.encode())
    if m.validate_tokens(tokens) < len(tokens):
        return False
    m.consume_tokens(tokens)
    return m.is_accepting()


def _grammar(tiny, fmt) -> str:
    """The grammar of a format for the tiny tokenizer."""
    tok, _, specials = tiny
    return to_lark(fmt, specials, tok.token_to_id)


LONE = re.compile(r"\\u[dD][89abAB][0-9a-fA-F]{2}(?!\\u[dD][c-fC-F])")
"""A \\u escape of a high surrogate without its low surrogate."""


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_the_outputs_get_the_verdicts_of_xgrammar(tiny, case):
    """Each output of a format is taken exactly when XGrammar takes it (module docstring), except in two escapes of
    JSON strings that llguidance's JSON grammar does not take: \\/ (the output with / is taken) and a \\u escape of
    a surrogate without its pair (not a character)."""
    grammar = _grammar(tiny, case["format"])
    wrong = [t for t in case["refused"] if _takes(tiny[1], grammar, t)]
    for t in case["accepted"]:
        if _takes(tiny[1], grammar, t) or LONE.search(t):
            continue
        if "\\/" not in t or not _takes(tiny[1], grammar, t.replace("\\/", "/")):
            wrong.append(t)
    assert not wrong, f"{len(wrong)} outputs differ from XGrammar: {wrong[:5]}"


def test_free_text_ends_at_the_first_string_that_follows_it_before_more_structure(tiny):
    """Free text outside a tag that a string and then more structure follow ends at the first such string (the lazy
    lexemes of llguidance); XGrammar's parser would also take the string inside the text. Where the string ends the
    output, both take it inside the text."""
    fmt = {"type": "sequence", "elements": [{"type": "any_text"}, {"type": "const_string", "value": "END"},
                                            {"type": "json_schema", "json_schema": {"type": "integer"}}]}
    grammar = _grammar(tiny, fmt)
    assert _takes(tiny[1], grammar, "abcEND12") and not _takes(tiny[1], grammar, "aENDbEND12")
    end = _grammar(tiny, {"type": "sequence", "elements": fmt["elements"][:2]})
    assert _takes(tiny[1], end, "aENDbEND")


def test_strings_take_control_tokens_and_free_text_takes_none(tiny):
    """A string with the text of a control token takes that token (as XGrammar, which matches the decoded text of
    each token) and the text written with other tokens; a trigger that is a control token starts its tag. Free text
    takes no control tokens: only those that a string of the format names."""
    tok, lltok, _ = tiny
    call, end, think = (tok.token_to_id(t) for t in ("<tool_call>", "</tool_call>", "<think>"))
    fmt = {"type": "triggered_tags", "triggers": ["<tool_call>"], "tags": [
        {"begin": "<tool_call>", "content": {"type": "json_schema", "json_schema": {"type": "integer"}},
         "end": "</tool_call>"}]}
    grammar = _grammar(tiny, fmt)
    text = tok.encode("ok ").ids
    assert _takes(lltok, grammar, text + [call] + tok.encode("12").ids + [end] + text)
    assert not _takes(lltok, grammar, text + [call] + tok.encode("x").ids)
    assert not _takes(lltok, grammar, text + [think])
    const = _grammar(tiny, {"type": "const_string", "value": "a<think>b"})
    assert _takes(lltok, const, tok.encode("a").ids + [think] + tok.encode("b").ids)


def test_token_formats_take_token_ids(tiny):
    """token (an id or the text of one token), exclude_token, any_tokens before a token, token_triggered_tags and
    token_dispatch work on token ids; a token text that is not one token is refused."""
    tok, lltok, _ = tiny
    call, end, think = (tok.token_to_id(t) for t in ("<tool_call>", "</tool_call>", "<think>"))
    a, b = tok.token_to_id("a"), tok.token_to_id("b")
    seq = {"type": "sequence", "elements": [
        {"type": "token", "token": "<think>"}, {"type": "exclude_token", "exclude_tokens": [a]},
        {"type": "any_tokens", "exclude_tokens": [a]}, {"type": "token", "token": end}]}
    grammar = _grammar(tiny, seq)
    assert _takes(lltok, grammar, [think, b, b, b, end]) and _takes(lltok, grammar, [think, b, end])
    assert not _takes(lltok, grammar, [think, a, end]) and not _takes(lltok, grammar, [think, b, a, end])
    tags = {"type": "token_triggered_tags", "trigger_tokens": ["<tool_call>"], "tags": [
        {"begin": {"type": "token", "token": "<tool_call>"}, "content": {"type": "const_string", "value": "x"},
         "end": {"type": "token", "token": "</tool_call>"}}]}
    grammar = _grammar(tiny, tags)
    assert _takes(lltok, grammar, [a, call, tok.token_to_id("x"), end, b, b])
    assert not _takes(lltok, grammar, [a, call, b])
    once = {"type": "token_dispatch", "loop": False, "rules": [[call, {"type": "const_string", "value": "x"}]]}
    grammar = _grammar(tiny, once)
    assert _takes(lltok, grammar, [a, call, tok.token_to_id("x")])
    assert not _takes(lltok, grammar, [a, call, tok.token_to_id("x"), a])
    with pytest.raises(ValueError, match="not one token"):
        _grammar(tiny, {"type": "token", "token": "not one token"})


def test_formats_that_the_grammar_cannot_express_are_refused(tiny):
    """Free text before a format that does not start with a string, free tokens before a string, an XML string
    format, a tag that no trigger starts and an unknown type get ValueError with the place in the format."""
    bad = [({"type": "sequence", "elements": [{"type": "any_text"}, {"type": "json_schema", "json_schema": {}}]},
            "free text must be followed"),
           ({"type": "sequence", "elements": [{"type": "any_tokens"}, {"type": "const_string", "value": "x"}]},
            "free tokens must be followed"),
           ({"type": "json_schema", "style": "qwen_xml", "json_schema": {"type": "object", "properties": {
               "d": {"type": "string", "format": "date"}}}}, "string format"),
           ({"type": "triggered_tags", "triggers": ["<f="], "tags": [
               {"begin": "<g>", "content": {"type": "any_text"}, "end": "</g>"}]}, r"format\.tags\[0\]"),
           ({"type": "sequence", "elements": [{"type": "nope"}]}, r"format\.elements\[0\].*nope")]
    for fmt, words in bad:
        with pytest.raises(ValueError, match=words):
            _grammar(tiny, fmt)


def test_a_grammar_format_is_a_sub_grammar_of_chat_and_completion_replies(tiny):
    """A grammar format (XGrammar's EBNF) becomes a sub-grammar of a grammar list; chat replies take the list as
    their content grammar (after the reasoning), completion replies as their whole text."""
    tok, lltok, _ = tiny
    fmt = {"type": "sequence", "elements": [{"type": "const_string", "value": "n="},
                                            {"type": "grammar", "grammar": 'root ::= [0-9]+ "!"'}]}
    body = fields.normalize({"prompt": "x", "structured_outputs": {"structural_tag": {
        "type": "structural_tag", "format": fmt}}}, fields.COMPLETIONS)
    text = ReplyRules(body).text_constraint(tok)
    assert text.grammar.startswith("{") and _takes(lltok, text.grammar, "n=12!")
    assert not _takes(lltok, text.grammar, "n=x!")
    eos = (tok.token_to_id("<|im_end|>"),)
    chat = ReplyRules({"response_format": {"type": "structural_tag", "format": fmt}}).constraint(
        ReplyFormat.of("qwen", tok, eos), None, False, tokenizer=tok)
    assert _takes(lltok, chat.grammar, tok.encode("n=7!").ids + list(eos))
    assert not _takes(lltok, chat.grammar, tok.encode("n=!").ids + list(eos))
