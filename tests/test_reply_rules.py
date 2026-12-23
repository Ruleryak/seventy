"""The reply rules of the OpenAI chat fields tool_choice, parallel_tool_calls and response_format
(seventy.api.reply_rules): request validation, the tools offered, the call limit and the check of the finished reply,
including the JSON schema keywords."""
import pytest

from seventy.api.parsing import ToolCall
from seventy.api.reply_rules import ReplyError, ReplyRules, mismatch

TOOLS = [{"type": "function", "function": {"name": "a"}}, {"type": "function", "function": {"name": "b"}}]


def test_tool_choice_values():
    assert ReplyRules({"tools": TOOLS, "tool_choice": "none"}).tools(TOOLS) is None
    assert ReplyRules({"tools": TOOLS}).tools(TOOLS) == TOOLS
    named = ReplyRules({"tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "b"}}})
    assert named.tools(TOOLS) == [TOOLS[1]] and named.hold
    for bad in ("any", {"type": "function"}, {"type": "function", "function": {"name": "c"}}):
        with pytest.raises(ValueError):
            ReplyRules({"tools": TOOLS, "tool_choice": bad})
    with pytest.raises(ValueError, match="no tools"):
        ReplyRules({"tool_choice": "required"})
    with pytest.raises(ValueError):
        ReplyRules({"parallel_tool_calls": "no"})


def test_required_and_named_checks():
    rules = ReplyRules({"tools": TOOLS, "tool_choice": "required"})
    with pytest.raises(ReplyError, match="without calling a function"):
        rules.check("hello", [], "stop")
    rules.check("", [ToolCall(name="b", arguments="{}")], "stop")
    rules.check("cut", [], "length")
    named = ReplyRules({"tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "a"}}})
    with pytest.raises(ReplyError, match="called 'b'"):
        named.check("", [ToolCall(name="b", arguments="{}")], "stop")


def test_a_call_to_another_function_is_refused_before_it_is_returned():
    """With a named tool_choice, keep refuses a call to another function at once, so that a stream never sends it;
    a call to the named function passes."""
    named = ReplyRules({"tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "a"}}})
    good = ToolCall(name="a", arguments="{}")
    assert named.keep([good]) == ([good], False)
    with pytest.raises(ReplyError, match="called 'b'"):
        named.keep([ToolCall(name="b", arguments="{}")])


def test_single_call_stops_after_the_first():
    rules = ReplyRules({"tools": TOOLS, "parallel_tool_calls": False})
    one, two = ToolCall(name="a", arguments="{}"), ToolCall(name="b", arguments="{}")
    assert rules.keep([]) == ([], False)
    assert rules.keep([one, two]) == ([one], True)
    assert rules.keep([two]) == ([], True)
    free = ReplyRules({"tools": TOOLS})
    assert free.keep([one, two]) == ([one, two], False)


def test_json_formats():
    obj = ReplyRules({"response_format": {"type": "json_object"}})
    obj.check('{"a": 1}', [], "stop")
    obj.check("[1]", [], "stop")
    for bad in ("Paris", '"x"', '{"a": '):
        with pytest.raises(ReplyError):
            obj.check(bad, [], "stop")
    assert not ReplyRules({"response_format": {"type": "text"}}).hold
    with pytest.raises(ValueError):
        ReplyRules({"response_format": {"type": "xml"}})
    with pytest.raises(ValueError, match="'if'"):
        ReplyRules({"response_format": {"type": "json_schema", "json_schema": {"schema": {"if": {}}}}})
    with pytest.raises(ValueError, match="local"):
        ReplyRules({"response_format": {"type": "json_schema", "json_schema": {"schema": {"$ref": "http://x"}}}})


def test_schema_keywords():
    s = {"type": "object", "$defs": {"n": {"type": "integer", "minimum": 1, "maximum": 3}},
         "properties": {"n": {"$ref": "#/$defs/n"}, "tags": {"type": "array", "items": {"enum": ["x", "y"]},
                                                              "maxItems": 2, "uniqueItems": True},
                        "name": {"type": "string", "pattern": "^[A-Z]", "minLength": 2},
                        "v": {"anyOf": [{"type": "null"}, {"type": "number", "exclusiveMinimum": 0}]}},
         "required": ["n"], "additionalProperties": False}
    assert mismatch({"n": 2, "tags": ["x"], "name": "Ab", "v": None}, s) is None
    assert mismatch({"n": 2.0}, s) is None
    for bad in ({}, {"n": 0}, {"n": True}, {"n": 1, "tags": ["z"]}, {"n": 1, "tags": ["x", "x"]},
                {"n": 1, "name": "ab"}, {"n": 1, "name": "A"}, {"n": 1, "v": 0}, {"n": 1, "extra": 1}, []):
        assert mismatch(bad, s) is not None, bad
    assert mismatch(True, {"type": "integer"}) is not None
    assert mismatch(1, {"oneOf": [{"type": "integer"}, {"type": "number"}]}) is not None
    assert mismatch([1, "a"], {"prefixItems": [{"type": "integer"}], "items": {"type": "string"}}) is None
