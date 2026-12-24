"""llama.cpp's lazy grammars (grammar_lazy, grammar_triggers, preserved_tokens), its GBNF literals of control-token
texts and vLLM's structural_tag on llguidance (seventy.api.reply_rules, seventy.api.grammars): the triggers and
patterns that the engine gets, and what the grammars take, checked with llguidance matchers over a small tokenizer.
No model files and no GPU."""

import json

import pytest

pytest.importorskip("llguidance", reason="constrained decoding needs the llguidance package")

from fields_app import tokenizer  # noqa: E402
from seventy.api.grammars import ReplyFormat, structural_tag  # noqa: E402
from seventy.api.reply_rules import ReplyRules, special_tokens, user_grammar  # noqa: E402
from test_constrained import TAGS, WIDTH, tiny_tokenizer  # noqa: E402


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """The tiny tokenizer of test_constrained (Qwen's tags as added tokens) and its llguidance tokenizer."""
    import llguidance

    folder = tmp_path_factory.mktemp("lazy")
    tok = tiny_tokenizer(folder)
    eos = tok.token_to_id("<|im_end|>")
    return tok, llguidance.LLTokenizer((folder / "tokenizer.json").read_text(), n_vocab=WIDTH, eos_token=[eos])


def _accepts(lltok, grammar: str, data) -> bool:
    """Whether a matcher of grammar takes all the tokens (a list of ids, or the tokens of bytes)."""
    import llguidance

    m = llguidance.LLMatcher(lltok, grammar, log_level=0)
    assert not m.is_error(), m.get_error()
    tokens = data if isinstance(data, list) else lltok.tokenize_bytes(data)
    return m.validate_tokens(tokens) == len(tokens)


def test_trigger_types_as_llama_cpp():
    """Type 0 (token) gives its token id; type 1 (word): a word of one token gives that token when it is in
    preserved_tokens and is refused otherwise, a longer word a literal pattern; type 2 (pattern) a pattern searched
    anywhere, or over all the text when it starts with ^ and ends with $; type 3 (full pattern) one over all the
    text. grammar_lazy without triggers, a broken pattern and wrong types are refused."""
    tok = tokenizer()
    call = tok.token_to_id("<tool_call>")
    body = {"grammar": 'root ::= "x"', "grammar_lazy": True, "preserved_tokens": ["<tool_call>", "a b", "z"],
            "grammar_triggers": [{"type": 0, "value": "<s>", "token": 1}, {"type": 1, "value": "<tool_call>"},
                                 {"type": 1, "value": "a b"}, {"type": 2, "value": "x+(y)"},
                                 {"type": 2, "value": "^x.*$"}, {"type": 3, "value": "[\\s\\S]*?(z)"}]}
    lazy = ReplyRules(body).lazy_triggers(tok)
    assert lazy.tokens == (1, call)
    assert lazy.patterns == (("a\\ b", False), ("x+(y)", False), ("^x.*$", True), ("[\\s\\S]*?(z)", True))
    assert ReplyRules({**body, "grammar_lazy": False}).lazy_triggers(tok) is None
    assert ReplyRules(body).preserved_ids(tok) == frozenset({call, tok.token_to_id("z")})
    with pytest.raises(ValueError, match="preserved_tokens"):
        ReplyRules({**body, "preserved_tokens": []}).lazy_triggers(tok)
    for bad, words in (({"grammar_lazy": True}, "needs grammar_triggers"),
                       ({"grammar_triggers": [{"type": 2, "value": "("}]}, "cannot be used"),
                       ({"grammar_triggers": [{"type": 0, "value": "x"}]}, "token id"),
                       ({"grammar_triggers": [{"type": 4, "value": "x"}]}, "type"),
                       ({"grammar_lazy": "yes"}, "true or false"), ({"preserved_tokens": "x"}, "list of strings")):
        with pytest.raises(ValueError, match=words):
            ReplyRules({"grammar": 'root ::= "x"', **bad})


def test_gbnf_literals_take_the_control_token_of_their_text(tiny):
    """A GBNF literal with the text of a control token (llama.cpp matches a control token by its text) takes that
    token and the same text in plain tokens; Lark grammars keep llguidance's rule (a token reference only)."""
    tok, lltok = tiny
    specials = special_tokens(tok)
    assert {t: specials[t] for t in TAGS} == {t: tok.token_to_id(t) for t in TAGS}
    call, end = tok.token_to_id("<tool_call>"), tok.token_to_id("</tool_call>")
    gbnf = user_grammar('root ::= "<tool_call>" [0-9]+ "\\n</tool_call>"', specials)
    plain = list(tok.encode("<").ids) + list(tok.encode("tool_call>").ids)
    for tokens in ([call] + tok.encode("12\n").ids + [end], plain + tok.encode("7\n").ids + [end]):
        assert _accepts(lltok, gbnf, tokens), tokens
    assert not _accepts(lltok, user_grammar('root ::= "<tool_call>" [0-9]+', {}), [call])
    lark = 'start: "<tool_call>" /[0-9]+/'
    assert user_grammar(lark, specials) == lark


def test_a_structural_tag_checks_the_schema_of_its_structures(tiny):
    """vLLM's structural_tag (structures and triggers): text is free up to a trigger, then the structure's begin, a
    JSON value of its schema and its end. vLLM's llguidance backend wraps the schema in a grammar of it, which
    StructTag's %json does not check ({"a": "x"} passes there); here the schema refuses it."""
    _, lltok = tiny
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"],
              "additionalProperties": False}
    grammar = structural_tag({"structures": [{"begin": "<function=f>", "schema": schema, "end": "</function>"}],
                              "triggers": ["<function="]}, {})
    assert _accepts(lltok, grammar, b'hi <function=f>{"a": 1}</function> ok')
    assert not _accepts(lltok, grammar, b'hi <function=f>{"a": "x"}</function>')
    text = structural_tag({"structures": [{"begin": "<f>", "schema": json.dumps(schema), "end": ""}],
                           "triggers": ["<f>"]}, {})
    assert '"<f>"' in text and _accepts(lltok, text, b'x <f>{"a": 2}')


def test_a_lazy_chat_grammar_starts_after_the_reasoning(tiny):
    """Chat: a lazy grammar covers the content from its trigger on (the triggers count after the end of the reasoning
    when the prompt ends inside it); with tools of tool_choice auto it is refused (two lazy grammars)."""
    tok, _ = tiny
    eos = (tok.token_to_id("<|im_end|>"),)
    fmt = ReplyFormat.of("qwen", tok, eos)
    body = {"grammar": 'root ::= "<tool_call>" [0-9]+', "grammar_lazy": True, "preserved_tokens": ["<tool_call>"],
            "grammar_triggers": [{"type": 1, "value": "<tool_call>"}, {"type": 2, "value": "go(:)"}]}
    cons = ReplyRules(body).constraint(fmt, None, True, tokenizer=tok)
    assert cons.triggers == (fmt.ids["call"],) and cons.after == (fmt.ids["think_end"],)
    assert cons.patterns == (("go(:)", False),) and "@user" in cons.grammar
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    with pytest.raises(ValueError, match="tool_choice auto"):
        ReplyRules(body).constraint(fmt, tools, True, tokenizer=tok)
