"""The OpenAI chat request fields that constrain the reply: tool_choice, parallel_tool_calls and response_format.

The engine has no constrained decoding, so the server enforces these fields on the reply: a reply that breaks them
is never returned as a success.

- tool_choice "none": the prompt has no tools. "auto" (the default): the model decides. "required": the reply must
  call a function. {"type": "function", "function": {"name": N}}: the prompt offers only N and the reply must call N.
  A reply without the required call ends with an error.
- parallel_tool_calls false: the reply has at most one call; generation stops after the first call.
- response_format {"type": "json_object"}: the content must be one JSON object or array. {"type": "json_schema"}:
  the content must be JSON that matches the schema. A schema keyword that this check cannot apply is refused (400). A
  reply that does not match ends with an error.

The engine enforces these fields while it samples (constrained decoding: seventy.api.grammars and
seventy.engine.constrain), so a reply matches them by construction; the check of the finished reply stays as the last
guard. For a model without a reply format (ChatSetup.reply_format None) the check is the only one: the server then
holds the content back until the reply ends; the reasoning streams as usual. A reply cut at max_tokens (finish reason
"length"), by repetition_detection or by the request's own stop strings or stop tokens is returned as it is, as the
OpenAI API and vLLM do.
"""
from __future__ import annotations

import json
import re

ANNOTATIONS = {"title", "description", "default", "examples", "$schema", "$id", "$comment", "deprecated", "readOnly",
               "writeOnly", "format", "strict", "name"}
KEYWORDS = {"type", "properties", "required", "additionalProperties", "items", "enum", "const", "anyOf", "oneOf",
            "allOf", "not", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "minLength",
            "maxLength", "pattern", "minItems", "maxItems", "uniqueItems", "minProperties", "maxProperties", "$ref",
            "$defs", "definitions", "prefixItems"} | ANNOTATIONS
TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}


class ReplyError(Exception):
    """The reply breaks a rule of the request (tool_choice or response_format)."""


def _check_schema(schema, where: str = "schema") -> None:
    """Refuse (ValueError) a schema that has a keyword this module cannot check."""
    if isinstance(schema, bool):
        return
    if not isinstance(schema, dict):
        raise ValueError(f"response_format json_schema: {where} must be an object")
    for key, value in schema.items():
        if key not in KEYWORDS:
            raise ValueError(f"response_format json_schema: the keyword {key!r} at {where} is not supported")
        if key in ("properties", "$defs", "definitions"):
            if not isinstance(value, dict):
                raise ValueError(f"response_format json_schema: {where}.{key} must be an object")
            for name, sub in value.items():
                _check_schema(sub, f"{where}.{key}.{name}")
        elif key in ("items", "additionalProperties", "not"):
            if not isinstance(value, bool):
                _check_schema(value, f"{where}.{key}")
        elif key in ("anyOf", "oneOf", "allOf", "prefixItems"):
            if not isinstance(value, list) or not value:
                raise ValueError(f"response_format json_schema: {where}.{key} must be a non-empty list")
            for i, sub in enumerate(value):
                _check_schema(sub, f"{where}.{key}[{i}]")
        elif key == "$ref" and not (isinstance(value, str) and re.fullmatch(r"#/(\$defs|definitions)/[^/]+", value)):
            raise ValueError(f"response_format json_schema: only local $ref (#/$defs/NAME) is supported at {where}")


def _is_type(value, kind: str) -> bool:
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool) or (isinstance(value, float)
                                                                          and value.is_integer())
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind not in TYPES:
        raise ValueError(f"response_format json_schema: unknown type {kind!r}")
    return isinstance(value, TYPES[kind]) and not (kind != "boolean" and isinstance(value, bool))


def mismatch(value, schema, root=None, where: str = "$") -> str | None:
    """Why value does not match the JSON schema (the keywords of KEYWORDS), or None when it matches."""
    root = schema if root is None else root
    if schema is True or schema == {}:
        return None
    if schema is False:
        return f"{where} is not allowed"
    if "$ref" in schema:
        _, group, name = schema["$ref"].split("/", 2)
        target = (root.get(group) or {}).get(name)
        if target is None:
            return f"{where}: $ref {schema['$ref']} does not exist"
        problem = mismatch(value, target, root, where)
        if problem:
            return problem
    kinds = schema.get("type")
    if kinds is not None:
        kinds = [kinds] if isinstance(kinds, str) else kinds
        if not any(_is_type(value, k) for k in kinds):
            return f"{where} is not of type {' or '.join(kinds)}"
    if "const" in schema and value != schema["const"]:
        return f"{where} is not {schema['const']!r}"
    if "enum" in schema and value not in schema["enum"]:
        return f"{where} is not one of {schema['enum']!r}"
    for key in ("allOf", "anyOf", "oneOf"):
        if key in schema:
            fits = [mismatch(value, s, root, where) is None for s in schema[key]]
            ok = {"allOf": all(fits), "anyOf": any(fits), "oneOf": sum(fits) == 1}[key]
            if not ok:
                return f"{where} does not match {key}"
    if "not" in schema and mismatch(value, schema["not"], root, where) is None:
        return f"{where} matches the schema under not"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"] or "maximum" in schema and value > schema["maximum"]:
            return f"{where} is outside its range"
        if ("exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]
                or "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]):
            return f"{where} is outside its range"
        if "multipleOf" in schema and (value / schema["multipleOf"]) % 1:
            return f"{where} is not a multiple of {schema['multipleOf']}"
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0) or len(value) > schema.get("maxLength", len(value)):
            return f"{where} has a length outside its range"
        if "pattern" in schema and re.search(schema["pattern"], value) is None:
            return f"{where} does not match the pattern {schema['pattern']!r}"
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", len(value)):
            return f"{where} has a number of items outside its range"
        if schema.get("uniqueItems") and len({json.dumps(v, sort_keys=True) for v in value}) != len(value):
            return f"{where} has items that are not unique"
        prefix = schema.get("prefixItems", [])
        for i, item in enumerate(value):
            sub = prefix[i] if i < len(prefix) else schema.get("items", True)
            problem = mismatch(item, sub, root, f"{where}[{i}]")
            if problem:
                return problem
    if isinstance(value, dict):
        if len(value) < schema.get("minProperties", 0) or len(value) > schema.get("maxProperties", len(value)):
            return f"{where} has a number of properties outside its range"
        for name in schema.get("required", []):
            if name not in value:
                return f"{where} has no property {name!r}"
        props = schema.get("properties", {})
        extra = schema.get("additionalProperties", True)
        for name, item in value.items():
            problem = mismatch(item, props[name] if name in props else extra, root, f"{where}.{name}")
            if problem:
                return problem
    return None


def user_grammar(text) -> str:
    """The Lark text of a request's reply grammar (grammar: llama.cpp's GBNF or Lark text; vLLM's structured_outputs
    grammar, regex and choice, which seventy.api.fields gives as Lark text), converted by llguidance
    (gbnf_to_lark.any_to_lark) and checked. ValueError when it is not a grammar or llguidance is not installed."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("grammar must be a grammar text (GBNF or Lark)")
    try:
        from llguidance.gbnf_to_lark import any_to_lark
    except ImportError:
        raise ValueError("a reply grammar needs the llguidance package (constrained decoding)") from None
    try:
        return any_to_lark(text)
    except Exception as e:
        raise ValueError(f"the grammar cannot be read ({e})") from None


class ReplyRules:
    """tool_choice, parallel_tool_calls, response_format and the reply grammar (grammar: user_grammar) of one chat
    request (ValueError for invalid values)."""

    def __init__(self, body: dict):
        tools = body.get("tools")
        choice = body.get("tool_choice")
        self.no_tools = choice == "none"
        self.forced: str | None = None
        self.name: str | None = None
        if choice in (None, "auto", "none"):
            pass
        elif choice == "required":
            self.forced = "required"
        elif isinstance(choice, dict) and choice.get("type") == "function":
            name = (choice.get("function") or {}).get("name")
            if not isinstance(name, str) or not name:
                raise ValueError("tool_choice function needs a name")
            self.forced, self.name = "named", name
        else:
            raise ValueError(f"tool_choice {choice!r} is not supported (none, auto, required or "
                             '{"type": "function", "function": {"name": ...}})')
        if self.forced and not tools:
            raise ValueError("tool_choice requires a function call, but the request has no tools")
        if self.name is not None and not any((t.get("function") or {}).get("name") == self.name
                                             for t in tools if isinstance(t, dict)):
            raise ValueError(f"tool_choice names the function {self.name!r}, which is not in tools")
        parallel = body.get("parallel_tool_calls", True)
        if not isinstance(parallel, bool):
            raise ValueError("parallel_tool_calls must be true or false")
        self.single = not parallel
        self.json: str | None = None
        self.schema = None
        fmt = body.get("response_format")
        if fmt is not None:
            if not isinstance(fmt, dict):
                raise ValueError("response_format must be an object")
            kind = fmt.get("type", "text")
            if kind == "json_object":
                self.json = "object"
            elif kind == "json_schema":
                spec = fmt.get("json_schema")
                schema = spec.get("schema") if isinstance(spec, dict) else None
                if not isinstance(schema, dict):
                    raise ValueError("response_format json_schema needs a schema")
                _check_schema(schema)
                self.json, self.schema = "schema", schema
            elif kind != "text":
                raise ValueError(f"response_format type {kind!r} is not supported (text, json_object, json_schema)")
        self.grammar: str | None = None
        text = body.get("grammar")
        if text is not None:
            self.grammar = user_grammar(text)
        self.calls = 0
        self.enforced = False

    def constraint(self, fmt, tools: list | None, thinking: bool, lazy: bool = True):
        """The grammar that the engine enforces for the reply (seventy.api.grammars.constraint), or None. fmt: the
        model's ReplyFormat (None: no grammar); tools: the tools of the prompt; thinking: the prompt ends inside the
        reasoning; lazy: also the grammar of the calls of tool_choice "auto"."""
        from .grammars import constraint

        if self.grammar is not None and fmt is None:
            raise ValueError("a reply grammar (grammar, structured_outputs) needs constrained decoding, which this "
                             "server does not have for this model")
        schema = {"type": ["object", "array"]} if self.json == "object" else self.schema
        out = constraint(fmt, forced=self.forced is not None, single=self.single, json_schema=schema, tools=tools,
                         thinking=thinking, lazy=lazy, grammar=self.grammar)
        self.enforced = out is not None
        return out

    def tools(self, tools: list | None) -> list | None:
        """The tools the prompt offers: none for tool_choice "none", only the named function for a named choice."""
        if self.no_tools or not tools:
            return None
        if self.name is not None:
            return [t for t in tools if isinstance(t, dict) and (t.get("function") or {}).get("name") == self.name]
        return tools

    @property
    def hold(self) -> bool:
        """True when the content must be held back until the reply ends (it is checked then): a required call or a
        JSON format that the engine does not enforce."""
        return (self.forced is not None or self.json is not None) and not self.enforced

    def _check_names(self, calls: list) -> None:
        """Raise ReplyError when a call names another function than the one that tool_choice names."""
        other = [c.name for c in calls if self.name is not None and c.name != self.name]
        if other:
            raise ReplyError(f"the model called {other[0]!r}, but tool_choice requires {self.name!r}")

    def keep(self, calls: list) -> tuple[list, bool]:
        """(the calls of calls to return, True when generation must stop): with parallel_tool_calls false, the first
        call only, and stop after it. Raises ReplyError for a call to another function than the one that tool_choice
        names, before the call is returned (so a stream never sends it)."""
        self._check_names(calls)
        if not self.single:
            self.calls += len(calls)
            return calls, False
        kept = calls[: max(0, 1 - self.calls)]
        self.calls += len(kept)
        return kept, self.calls >= 1

    def check(self, content: str, calls: list, reason: str | None, cut: bool = False) -> None:
        """Raise ReplyError when the finished reply breaks tool_choice or response_format. A reply that did not end by
        itself is returned as it is, as vLLM does: cut at max_tokens (finish reason "length"), by repetition_detection
        ("repetition"), or by the request's own stop strings or stop tokens (cut)."""
        if reason in ("length", "repetition") or cut:
            return
        if self.forced is not None:
            if not calls:
                want = f"the function {self.name!r}" if self.name else "a function"
                raise ReplyError(f"the model replied without calling {want}, which tool_choice requires "
                                 f"(finish reason {reason})")
            self._check_names(calls)
        if self.json is None or calls:
            return
        try:
            value = json.loads(content)
        except ValueError as e:
            raise ReplyError(f"the reply is not valid JSON, which response_format requires (finish reason {reason}): "
                             f"{e}") from None
        if self.json == "object" and not isinstance(value, (dict, list)):
            raise ReplyError("the reply is not a JSON object or array, which response_format json_object requires")
        if self.schema is not None:
            problem = mismatch(value, self.schema)
            if problem:
                raise ReplyError(f"the reply does not match the response_format schema: {problem}")
