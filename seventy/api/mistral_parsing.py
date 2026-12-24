"""Splits the reply of a Mistral model (Tekken tokenizer v13 and later) into reasoning, content and tool calls, as it
streams.

The reply format:

    [THINK]reasoning[/THINK]content[TOOL_CALLS]name[ARGS]{"arg": 1}[TOOL_CALLS]name2[ARGS]{...}</s>

The reply text holds the four tags as text (seventy.api.tekken.TEXT_TAGS), or, with marks, as the characters of
seventy.api.tekken.TAG_MARKS: then the parser finds the tags by token, and a tag that the model writes with ordinary
tokens is text, as in the reference, which matches the tags by token id. The rules are those of the reference's
reasoning and tool-call parser (`--reasoning-parser mistral`, `--tool-call-parser mistral`: vllm/parser/mistral.py and
the parser engine of Mistral's vLLM fork, Apache-2.0, Copyright the vLLM project):

- The reply starts as content (as reasoning when the prompt continues an open thinking part, which the reference
  does not do). [THINK] starts reasoning; [/THINK] ends it. A second [THINK] inside reasoning and a
  [/THINK] outside it are dropped. [TOOL_CALLS] also ends reasoning.
- [TOOL_CALLS] starts a tool call. The text up to [ARGS] (or up to a "{") is the name; the text after it holds the
  arguments: the first complete JSON value of it, or the text itself when it is not JSON, or {} when it is empty.
  The next [TOOL_CALLS] starts the next call.
- The reasoning loses its trailing white space. Content that is only white space before a tool call is dropped, and
  content with tool calls loses its leading and trailing white space (a streamed reply cannot take back what it has
  sent: there, only white space that has not been sent yet is dropped).
- Argument values that do not have the type of the tool's JSON schema are converted to it (coerce_to_schema_type of
  vllm/tool_parsers/utils.py).
- Without tools, the tool-call text stays in the content.
"""

from __future__ import annotations

import json
import math
import random
import string
from dataclasses import dataclass, field

from .parsing import Delta, ToolCall
from .tekken import TAG_MARKS

THINK, THINK_END, CALLS, ARGS = "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"
TAGS = (THINK, THINK_END, CALLS, ARGS)
ID_CHARS = string.ascii_letters + string.digits
TYPE_ALIASES = {"str": "string", "text": "string", "varchar": "string", "char": "string", "enum": "string",
                "int": "integer", "int32": "integer", "int64": "integer", "uint": "integer", "uint32": "integer",
                "uint64": "integer", "long": "integer", "short": "integer", "unsigned": "integer",
                "float": "number", "float32": "number", "float64": "number", "double": "number", "bool": "boolean",
                "dict": "object", "arr": "array", "list": "array", "sequence": "array"}
TYPE_ORDER = ("null", "integer", "number", "boolean", "object", "array", "string")


def call_id() -> str:
    """A tool call id of 9 letters and digits (the ids that Mistral's request validation takes)."""
    return "".join(random.choices(ID_CHARS, k=9))


def schema_types(schema) -> set[str]:
    """The JSON types that a JSON schema allows: its type, the types of its enum values, and those of anyOf, oneOf
    and allOf; {"string"} when it tells none."""
    if not isinstance(schema, dict):
        return {"string"}
    types: set[str] = set()
    kind = schema.get("type")
    if isinstance(kind, str):
        types.add(kind)
    elif isinstance(kind, list):
        types.update(k for k in kind if isinstance(k, str))
    for value in schema.get("enum") or [] if isinstance(schema.get("enum"), list) else []:
        types.add("null" if value is None else "boolean" if isinstance(value, bool) else
                  "integer" if isinstance(value, int) else "number" if isinstance(value, float) else
                  "string" if isinstance(value, str) else "array" if isinstance(value, list) else "object")
    for key in ("anyOf", "oneOf", "allOf"):
        if isinstance(schema.get(key), list):
            for choice in schema[key]:
                types |= schema_types(choice)
    return types or {"string"}


def _finite(value) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(_finite(v) for v in value)
    if isinstance(value, dict):
        return all(_finite(v) for v in value.values())
    return True


def coerce(value: str, types: set[str]):
    """A text value as the first JSON type of null, integer, number, boolean, object, array and string that the
    schema allows and that the text can be; else the text as JSON, else the text."""
    allowed = {TYPE_ALIASES.get(t.strip().lower(), t.strip().lower()) for t in types}
    for kind in TYPE_ORDER:
        if kind not in allowed:
            continue
        if kind == "null" and value.lower() == "null":
            return None
        if kind == "string":
            return value
        if kind == "integer":
            try:
                return int(value)
            except ValueError:
                continue
        if kind == "number":
            try:
                return int(value)
            except ValueError:
                pass
            try:
                number = float(value)
            except ValueError:
                continue
            if math.isfinite(number):
                return int(number) if number == int(number) else number
        if kind == "boolean":
            if value.lower().strip() in ("true", "1"):
                return True
            if value.lower().strip() in ("false", "0"):
                return False
        if kind in ("object", "array"):
            try:
                parsed = json.loads(value)
            except ValueError:
                continue
            if _finite(parsed):
                return parsed
    try:
        parsed = json.loads(value)
    except ValueError:
        return value
    return parsed if _finite(parsed) else value


def _coerce_value(value, schema: dict):
    """(the value converted to its schema, whether it changed)."""
    if isinstance(value, str):
        fixed = coerce(value, schema_types(schema))
        return fixed, fixed is not value
    if isinstance(value, dict):
        if isinstance(schema.get("properties"), dict):
            return value, _coerce_object(value, schema["properties"])
        return value, False
    if isinstance(value, list):
        changed = False
        if isinstance(schema.get("items"), dict):
            for i, item in enumerate(value):
                fixed, item_changed = _coerce_value(item, schema["items"])
                if item_changed:
                    value[i], changed = fixed, True
        return value, changed
    fixed = coerce(json.dumps(value, ensure_ascii=False), schema_types(schema))
    return fixed, type(fixed) is not type(value) or fixed != value


def _coerce_object(args: dict, properties: dict) -> bool:
    changed = False
    for key, value in args.items():
        if isinstance(properties.get(key), dict):
            fixed, value_changed = _coerce_value(value, properties[key])
            if value_changed:
                args[key], changed = fixed, True
    return changed


def first_json(text: str) -> str:
    """The arguments of a tool call: the first complete JSON value of the text, else the stripped text, or {} for
    an empty text."""
    stripped = text.strip()
    if not stripped:
        return "{}"
    try:
        _, end = json.JSONDecoder().raw_decode(stripped)
    except json.JSONDecodeError:
        return stripped
    return stripped[:end]


def tool_properties(tools: list[dict] | None) -> dict[str, dict]:
    """The JSON schema properties of each tool, by tool name."""
    out = {}
    for tool in tools or []:
        fn = tool.get("function", tool) if isinstance(tool, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            params = fn.get("parameters")
            out[fn["name"]] = (params.get("properties") if isinstance(params, dict) else None) or {}
    return out


def argument_problems(arguments: str, properties: dict) -> str:
    """Why the arguments of a tool call are not valid ("" when they are): text that is not a JSON object, or a
    value whose schema does not allow strings but that stayed text (fix_arguments could not convert it)."""
    try:
        args = json.loads(arguments)
    except ValueError:
        return f"the arguments are not JSON: {arguments[:200]!r}"
    if not isinstance(args, dict):
        return "the arguments are not a JSON object"
    problems = []
    for key, value in args.items():
        schema = properties.get(key)
        if not isinstance(value, str) or not isinstance(schema, dict):
            continue
        types = {TYPE_ALIASES.get(t.strip().lower(), t.strip().lower()) for t in schema_types(schema)}
        if types and "string" not in types:
            problems.append(f"parameter {key}: {value!r} is not of type {'/'.join(sorted(types))}")
    return "; ".join(problems)


def fix_arguments(arguments: str, properties: dict) -> str:
    """The arguments with each value in the type of its schema property (unchanged text when nothing changes)."""
    if not properties:
        return arguments
    try:
        args = json.loads(arguments)
    except ValueError:
        return arguments
    if not isinstance(args, dict) or not _coerce_object(args, properties):
        return arguments
    return json.dumps(args, ensure_ascii=False)


def complete_object(text: str) -> bool:
    """Whether the text starts with a complete JSON object or array (no later text can change that value)."""
    stripped = text.lstrip()
    if not stripped or stripped[0] not in "{[":
        return False
    try:
        json.JSONDecoder().raw_decode(stripped)
    except json.JSONDecodeError:
        return False
    return True


@dataclass
class _Call:
    """A tool call that is being read. depth, in_string and escape follow the JSON structure of the arguments, so
    the parser knows when an argument object closes without parsing it again for each new piece of text."""

    name: str = ""
    args: str = ""
    in_args: bool = False
    depth: int = 0
    opened: bool = False
    in_string: bool = False
    escape: bool = False
    id: str = field(default_factory=call_id)

    def add_args(self, text: str) -> bool:
        """Appends argument text; True when it closes the top-level JSON object or array."""
        start = len(self.args)
        self.args += text
        for i, c in enumerate(text):
            if self.escape:
                self.escape = False
            elif self.in_string:
                self.escape = c == "\\"
                self.in_string = c != '"'
            elif c == '"':
                self.in_string = True
            elif c in "{[":
                self.depth += 1
                if not self.opened and self.args[:start + i].strip():
                    return False
                self.opened = True
            elif c in "}]":
                self.depth -= 1
                if self.opened and self.depth == 0:
                    return complete_object(self.args)
        return False


class MistralParser:
    """The reply parser of a Mistral model: feed(text, final) -> Delta (module docstring). reasoning: not used (a
    Mistral reply opens its own reasoning with [THINK]); tools: the request's tools (None: tool calls stay text);
    inside: the reply starts inside the reasoning (the prompt continues an open thinking part), else as content.

    The same deltas serve streamed and whole replies: trailing white space of the reasoning and of the content is
    held back until more text shows whether it is inside the text (then it is sent) or at its end (then the
    reasoning drops it, and the content drops it when a tool call follows)."""

    def __init__(self, reasoning: bool = True, tools: list[dict] | None = None, marks: bool = False,
                 inside: bool = False):
        self.tags = {TAG_MARKS[t]: t for t in TAGS} if marks else {t: t for t in TAGS}
        self.tools_enabled = bool(tools)
        self.properties = tool_properties(tools)
        self.state = "reasoning" if inside else "content"
        self.buffer = ""
        self.held_reasoning = ""
        self.held_content = ""
        self.call: _Call | None = None
        self.calls: list[ToolCall] = []

    def _hold(self, text: str) -> int:
        """Length of the end of `text` that could be the start of a tag (held back until it is known)."""
        for n in range(min(max(len(t) for t in self.tags) - 1, len(text)), 0, -1):
            tail = text[-n:]
            if any(t.startswith(tail) for t in self.tags):
                return n
        return 0

    def _reasoning(self, text: str, out: Delta) -> None:
        text = self.held_reasoning + text
        kept = text.rstrip()
        self.held_reasoning = text[len(kept):]
        out.reasoning += kept

    def _content(self, text: str, out: Delta) -> None:
        text = self.held_content + text
        kept = text.rstrip()
        self.held_content = text[len(kept):]
        out.content += kept

    def _finish_call(self, out: Delta) -> None:
        call, self.call = self.call, None
        name = call.name.strip()
        props = self.properties.get(name, {})
        arguments = fix_arguments(first_json(call.args), props)
        made = ToolCall(name=name, arguments=arguments, id=call.id, error=argument_problems(arguments, props))
        out.tool_calls.append(made)
        self.calls.append(made)
        self.state = "after_call"

    def _text(self, text: str, out: Delta) -> None:
        if not text:
            return
        if self.state == "reasoning":
            self._reasoning(text, out)
        elif self.state == "content":
            self._content(text, out)
        elif self.state == "call":
            call = self.call
            if not call.in_args and "{" in text:
                brace = text.index("{")
                call.name, call.in_args, text = call.name + text[:brace], True, text[brace:]
            if call.in_args:
                if call.add_args(text):
                    self._finish_call(out)
            else:
                call.name += text

    def _tag(self, tag: str, out: Delta) -> None:
        if tag == CALLS and self.tools_enabled:
            if self.call is not None:
                self._finish_call(out)
            self.held_reasoning = self.held_content = ""
            self.state, self.call = "call", _Call()
        elif self.state == "call" and tag == ARGS and not self.call.in_args:
            self.call.in_args = True
        elif self.state == "content" and tag == THINK:
            self.state = "reasoning"
        elif self.state == "reasoning" and tag == THINK_END:
            self.held_reasoning = ""
            self.state = "content"
        elif (self.state, tag) not in (("reasoning", THINK), ("content", THINK_END)):
            self._text(tag, out)

    def feed(self, text: str, final: bool = False) -> Delta:
        """The reasoning, content and finished tool calls that the new text completes."""
        out = Delta()
        self.buffer += text
        while self.buffer:
            found = min(((self.buffer.find(t), t) for t in self.tags if t in self.buffer), default=None)
            if found is not None:
                i, tag = found
                self._text(self.buffer[:i], out)
                self.buffer = self.buffer[i + len(tag):]
                self._tag(self.tags[tag], out)
                continue
            keep = 0 if final else self._hold(self.buffer)
            self._text(self.buffer[: len(self.buffer) - keep], out)
            self.buffer = self.buffer[len(self.buffer) - keep:]
            break
        if final:
            if self.call is not None:
                self._finish_call(out)
            if not self.calls:
                out.content += self.held_content
            self.held_reasoning = self.held_content = ""
        return out
