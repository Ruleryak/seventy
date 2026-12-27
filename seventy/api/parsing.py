"""Splits the model's output text into reasoning, content and tool calls, as it streams.

Reasoning: with thinking on, the prompt ends with "<think>\\n", so everything until "</think>" is reasoning. A reply
that itself starts with "<think>" (the templates of MiniCPM5-2B and -1B leave it to the model when the request does
not set enable_thinking) is reasoning until "</think>" too.
Tool calls (the format in the model's chat template):

    <tool_call>
    <function=NAME>
    <parameter=ARG>
    VALUE
    </parameter>
    </function>
    </tool_call>

Values of string parameters stay text; others are parsed as JSON when the tool's schema says they are not
strings (or when no schema is known and the value is valid JSON).
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field

THINK_START = "<think>"
THINK_END = "</think>"
CALL_START = "<tool_call>"
CALL_END = "</tool_call>"
_FUNCTION = re.compile(r"<function=([^>\n]+)>\s*(.*?)\s*(?:</function>|$)", re.S)
_PARAM = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


@dataclass
class ToolCall:
    """A tool call of a reply. error: why the call is not valid (arguments that are not JSON, a value that is not of
    its schema's type), "" when it is; the server sends it to the client with the call."""

    name: str
    arguments: str
    id: str = field(default_factory=lambda: f"call_{uuid.uuid4().hex[:24]}")
    error: str = ""


@dataclass
class Delta:
    reasoning: str = ""
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


def _schemas(tools: list[dict] | None) -> dict[str, dict]:
    out = {}
    for t in tools or []:
        fn = t.get("function", t)
        if isinstance(fn, dict) and fn.get("name"):
            out[fn["name"]] = (fn.get("parameters") or {}).get("properties") or {}
    return out


def convert(value: str, schema: dict | None) -> tuple[object, str]:
    """(a parameter's text as the type of its schema, "" or why it is not of that type). A string parameter stays
    text; another is parsed as JSON; a parameter without a known type is JSON when it parses, else text. Text that
    a typed, non-string parameter cannot parse stays text, and the reason names the type."""
    kind = (schema or {}).get("type")
    kinds = set(kind) if isinstance(kind, list) else {kind} if kind else set()
    if "string" in kinds and len(kinds) == 1:
        return value, ""
    try:
        return json.loads(value), ""
    except (json.JSONDecodeError, ValueError):
        if not kinds or "string" in kinds:
            return value, ""
        return value, f"{value!r} is not JSON of type {'/'.join(sorted(kinds))}"


def _convert(value: str, schema: dict | None):
    return convert(value, schema)[0]


def parse_tool_call(block: str, schemas: dict[str, dict]) -> ToolCall | None:
    m = _FUNCTION.search(block)
    if not m:
        return None
    name = m.group(1).strip()
    props = schemas.get(name, {})
    args, problems = {}, []
    for p, v in _PARAM.findall(m.group(2)):
        args[p.strip()], problem = convert(v, props.get(p.strip()))
        if problem:
            problems.append(f"parameter {p.strip()}: {problem}")
    return ToolCall(name=name, arguments=json.dumps(args, ensure_ascii=False), error="; ".join(problems))


class OutputParser:
    """The reply parser of the Qwen formats (module docstring). Other formats subclass it: call_start and call_end
    mark a tool call, call_end_index finds the end of one, parse_call reads one."""

    call_start = CALL_START
    call_end = CALL_END

    def __init__(self, reasoning: bool, tools: list[dict] | None):
        self.in_reasoning = reasoning
        self.tools_enabled = bool(tools)
        self.schemas = _schemas(tools)
        self.buffer = ""
        self.in_call = False
        self.strip_newlines = False
        self.calls: list[ToolCall] = []
        self.at_start = not reasoning
        self.reasoning_lead = False

    def _hold(self, text: str, marker: str) -> int:
        """Length of the end of `text` that could be the start of `marker` (held back until it is known)."""
        for n in range(min(len(marker) - 1, len(text)), 0, -1):
            if marker.startswith(text[-n:]):
                return n
        return 0

    def call_end_index(self, text: str) -> int:
        """The index of the end marker of the tool call that text starts (after call_start), or -1."""
        return text.find(self.call_end)

    def parse_call(self, block: str) -> ToolCall | None:
        """The tool call of the text between call_start and call_end, or None when it is not one."""
        return parse_tool_call(block, self.schemas)

    def feed(self, text: str, final: bool = False) -> Delta:
        self.buffer += text
        d = Delta()
        while self.buffer:
            if self.at_start:
                head = self.buffer.lstrip()
                if head.startswith(THINK_START):
                    self.buffer = head[len(THINK_START) :]
                    self.in_reasoning = self.reasoning_lead = True
                elif THINK_START.startswith(head) and not final:
                    break
                self.at_start = False
                continue
            if self.in_reasoning:
                if self.reasoning_lead:
                    self.buffer = self.buffer.lstrip("\n")
                    if not self.buffer:
                        break
                    self.reasoning_lead = False
                i = self.buffer.find(THINK_END)
                if i >= 0:
                    d.reasoning += self.buffer[:i]
                    self.buffer = self.buffer[i + len(THINK_END) :]
                    self.in_reasoning = False
                    self.strip_newlines = True
                    continue
                keep = 0 if final else self._hold(self.buffer, THINK_END)
                d.reasoning += self.buffer[: len(self.buffer) - keep]
                self.buffer = self.buffer[len(self.buffer) - keep :]
                break
            if self.strip_newlines:
                self.buffer = self.buffer.lstrip("\n")
                if not self.buffer:
                    break
                self.strip_newlines = False
            if self.in_call:
                i = self.call_end_index(self.buffer)
                if i < 0 and not final:
                    break
                block = self.buffer[: i if i >= 0 else len(self.buffer)]
                call = self.parse_call(block)
                if call is not None:
                    d.tool_calls.append(call)
                    self.calls.append(call)
                else:
                    d.content += self.call_start + block + (self.call_end if i >= 0 else "")
                self.buffer = self.buffer[i + len(self.call_end) :] if i >= 0 else ""
                self.in_call = False
                continue
            if self.tools_enabled:
                i = self.buffer.find(self.call_start)
                if i >= 0:
                    d.content += self.buffer[:i]
                    self.buffer = self.buffer[i + len(self.call_start) :]
                    self.in_call = True
                    continue
                keep = 0 if final else self._hold(self.buffer, self.call_start)
            else:
                keep = 0
            d.content += self.buffer[: len(self.buffer) - keep]
            self.buffer = self.buffer[len(self.buffer) - keep :]
            break
        if self.calls and d.content.strip() == "":
            d.content = ""
        return d
