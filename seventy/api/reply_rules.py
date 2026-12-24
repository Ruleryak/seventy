"""The OpenAI chat request fields that constrain the reply: tool_choice, parallel_tool_calls and response_format.

The engine has no constrained decoding, so the server enforces these fields on the reply: a reply that breaks them
is never returned as a success.

- tool_choice "none": the prompt has no tools. "auto" (the default): the model decides. "required": the reply must
  call a function. {"type": "function", "function": {"name": N}}: the prompt offers only N and the reply must call N.
  A reply without the required call ends with an error.
- parallel_tool_calls false: the reply has at most one call; generation stops after the first call.
- response_format {"type": "json_object"}: the content must be one JSON object or array. {"type": "json_schema"}:
  the content must be JSON that matches the schema. A schema keyword that this check cannot apply is refused (400). A
  reply that does not match ends with an error. {"type": "structural_tag"} (vLLM): structures that start at their
  triggers in the content (seventy.api.grammars.structural_tag).
- grammar (llama.cpp's GBNF or Lark text): the content follows it. With grammar_lazy, grammar_triggers and
  preserved_tokens (llama.cpp's lazy grammars): the content is free up to the first trigger; a trigger word that is
  one token must be in preserved_tokens, and in completion text the preserved tokens show as text.

Completion requests take response_format, the grammar and the lazy grammars for the reply text (text_constraint).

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


TRIGGER_TOKEN, TRIGGER_WORD, TRIGGER_PATTERN, TRIGGER_FULL = range(4)
"""llama.cpp's grammar trigger types (common_grammar_trigger_type, common/common.h)."""


def user_grammar(text, specials: dict[str, int] | None = None) -> str:
    """The Lark text of a request's reply grammar (grammar: llama.cpp's GBNF or Lark text; vLLM's structured_outputs
    grammar, regex and choice, which seventy.api.fields gives as Lark text), converted by llguidance
    (gbnf_to_lark.any_to_lark) and checked. specials: the control tokens of the tokenizer by text; in a GBNF grammar a
    string literal then also takes the control tokens of its text (token_literals). ValueError when it is not a
    grammar or llguidance is not installed."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("grammar must be a grammar text (GBNF or Lark)")
    try:
        from llguidance.gbnf_to_lark import any_to_lark, is_lark_syntax
    except ImportError:
        raise ValueError("a reply grammar needs the llguidance package (constrained decoding)") from None
    try:
        lark = any_to_lark(text)
    except Exception as e:
        raise ValueError(f"the grammar cannot be read ({e})") from None
    return token_literals(lark, specials) if specials and not is_lark_syntax(text) else lark


def token_literals(lark: str, specials: dict[str, int]) -> str:
    """Lark text from llguidance's conversion of a GBNF grammar in which each string literal that holds the text of a
    control token also takes that token there: llama.cpp's grammars match a control token by its text, llguidance's
    only by a token reference (<[id]>). The literal's text stays allowed as plain text too. Regular expressions
    (/.../) stay as they are."""
    names = sorted((t for t in specials if t), key=len, reverse=True)
    out, i, n = [], 0, len(lark)
    while i < n:
        c = lark[i]
        if c in "/\"":
            j = i + 1
            while j < n and lark[j] != c:
                j += 2 if lark[j] == "\\" else 1
            body = lark[i + 1 : j]
            out.append(_split_literal(body, names, specials) if c == '"' else lark[i : j + 1])
            i = j + 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _split_literal(body: str, names: list[str], specials: dict[str, int]) -> str:
    """A Lark string literal (body: its text between the quotes, escapes kept) whose control-token texts become
    (<[id]> | "text")."""
    if not any(t in body for t in names):
        return f'"{body}"'
    parts, plain, k = [], [], 0
    while k < len(body):
        if body[k] == "\\":
            plain.append(body[k : k + 2])
            k += 2
            continue
        hit = next((t for t in names if body.startswith(t, k)), None)
        if hit is None:
            plain.append(body[k])
            k += 1
            continue
        if plain:
            parts.append('"' + "".join(plain) + '"')
            plain = []
        parts.append(f"(<[{specials[hit]}]> | {json.dumps(hit, ensure_ascii=False)})")
        k += len(hit)
    if plain:
        parts.append('"' + "".join(plain) + '"')
    return "(" + " ".join(parts) + ")"


def special_tokens(tokenizer) -> dict[str, int]:
    """The control tokens of a tokenizer by text: the added tokens of a tokenizers.Tokenizer, the control tokens of
    Tekken (seventy.api.tekken); empty for other tokenizers."""
    if hasattr(tokenizer, "get_added_tokens_decoder"):
        return {t.content: int(i) for i, t in tokenizer.get_added_tokens_decoder().items()}
    texts = getattr(tokenizer, "special_texts", None)
    if texts is not None:
        return {t: i for i, t in enumerate(texts[: tokenizer.num_special])}
    return {}


def one_token(tokenizer, text: str) -> int | None:
    """The token id of a text that is one token (a control token's text included), else None."""
    t = tokenizer.token_to_id(text)
    if t is not None:
        return int(t)
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    return int(ids[0]) if len(ids) == 1 else None


def _triggers(value) -> list[dict]:
    """llama.cpp's grammar_triggers, checked: [{"type": 0 .. 3, "value": text, "token": id for type 0}]."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("grammar_triggers must be a list")
    for t in value:
        kind = t.get("type") if isinstance(t, dict) else None
        if (isinstance(kind, bool) or not isinstance(kind, int) or not TRIGGER_TOKEN <= kind <= TRIGGER_FULL
                or not isinstance(t.get("value"), str)):
            raise ValueError('each grammar trigger needs a type (0 token, 1 word, 2 pattern, 3 full pattern) and a '
                             'value (text)')
        if kind == TRIGGER_TOKEN and (isinstance(t.get("token"), bool) or not isinstance(t.get("token"), int)):
            raise ValueError("a grammar trigger of type 0 (token) needs its token id")
        if kind in (TRIGGER_PATTERN, TRIGGER_FULL):
            try:
                re.compile(t["value"].encode("utf-8"))
            except re.error as e:
                raise ValueError(f"the grammar trigger pattern {t['value']!r} cannot be used: {e}") from None
    return value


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
            elif kind not in ("text", "structural_tag"):
                raise ValueError(f"response_format type {kind!r} is not supported (text, json_object, json_schema, "
                                 "structural_tag)")
        self.grammar: str | None = None
        self.grammar_text = body.get("grammar")
        if self.grammar_text is not None:
            self.grammar = user_grammar(self.grammar_text)
        self.structural = fmt if isinstance(fmt, dict) and fmt.get("type") == "structural_tag" else None
        if self.structural is not None:
            self.grammar = self._structural({})
        self.lazy = body.get("grammar_lazy") or False
        if not isinstance(self.lazy, bool):
            raise ValueError("grammar_lazy must be true or false")
        self.triggers = _triggers(body.get("grammar_triggers"))
        self.preserved = body.get("preserved_tokens") or []
        if not isinstance(self.preserved, list) or not all(isinstance(t, str) for t in self.preserved):
            raise ValueError("preserved_tokens must be a list of strings")
        if self.lazy and not self.triggers:
            raise ValueError("grammar_lazy needs grammar_triggers (no trigger starts the grammar)")
        self.calls = 0
        self.enforced = False

    def _structural(self, specials: dict[str, int], tokenizer=None) -> str:
        """The grammar of the structural_tag format (seventy.api.grammars.structural_tag); tokenizer: the token ids
        of token formats (None: the format is only checked)."""
        from .grammars import structural_tag

        token = None if tokenizer is None else (lambda text: one_token(tokenizer, text))
        try:
            return structural_tag(self.structural, specials, token)
        except ImportError:
            raise ValueError("structural_tag needs the llguidance package (constrained decoding)") from None

    def _grammar(self, tokenizer) -> str | None:
        """The request's own grammar (Lark text) for a tokenizer: the grammar with its GBNF literals of control-token
        texts (user_grammar), or the structural_tag grammar."""
        specials = special_tokens(tokenizer) if tokenizer is not None else {}
        if self.structural is not None:
            return self._structural(specials, tokenizer)
        if self.grammar_text is not None:
            return user_grammar(self.grammar_text, specials)
        return None

    def preserved_ids(self, tokenizer) -> frozenset[int]:
        """The token ids of preserved_tokens (each text that is one token; others count for nothing, as in
        llama.cpp)."""
        return frozenset(t for t in (one_token(tokenizer, x) for x in self.preserved) if t is not None)

    def lazy_triggers(self, tokenizer):
        """The triggers of the lazy grammar (seventy.api.grammars.Lazy), or None when the grammar is not lazy. A
        trigger word that is one token becomes a token trigger and must be in preserved_tokens (ValueError
        otherwise), as llama.cpp; a full pattern must match all the text from the start."""
        from .grammars import Lazy

        if not self.lazy:
            return None
        preserved = self.preserved_ids(tokenizer)
        tokens, patterns = [], []
        for t in self.triggers:
            kind, value = t["type"], t["value"]
            if kind == TRIGGER_TOKEN:
                tokens.append(int(t["token"]))
            elif kind == TRIGGER_WORD:
                one = one_token(tokenizer, value)
                if one is None:
                    patterns.append((re.escape(value), False))
                elif one in preserved:
                    tokens.append(one)
                else:
                    raise ValueError(f"the grammar trigger word {value!r} is one token: name it in preserved_tokens "
                                     "(as llama.cpp requires)")
            else:
                full = kind == TRIGGER_FULL or (value.startswith("^") and value.endswith("$"))
                patterns.append((value, full))
        return Lazy(tuple(tokens), tuple(patterns))

    def constraint(self, fmt, tools: list | None, thinking: bool, lazy: bool = True, tokenizer=None):
        """The grammar that the engine enforces for the reply (seventy.api.grammars.constraint), or None. fmt: the
        model's ReplyFormat (None: no grammar); tools: the tools of the prompt; thinking: the prompt ends inside the
        reasoning; lazy: also the grammar of the calls of tool_choice "auto"; tokenizer: the model's tokenizer (the
        control tokens of GBNF literals, the triggers of a lazy grammar)."""
        from .grammars import constraint

        if (self.grammar is not None or self.lazy) and fmt is None:
            raise ValueError("a reply grammar (grammar, structured_outputs, structural_tag, grammar_lazy) needs "
                             "constrained decoding, which this server does not have for this model")
        schema = {"type": ["object", "array"]} if self.json == "object" else self.schema
        out = constraint(fmt, forced=self.forced is not None, single=self.single, json_schema=schema, tools=tools,
                         thinking=thinking, lazy=lazy, grammar=self._grammar(tokenizer),
                         triggers=self.lazy_triggers(tokenizer) if tokenizer is not None else None)
        self.enforced = out is not None
        return out

    def text_constraint(self, tokenizer):
        """The grammar of a completion request's reply text (seventy.api.grammars.text_constraint), or None without a
        format."""
        from .grammars import text_constraint

        schema = {"type": ["object", "array"]} if self.json == "object" else self.schema
        out = text_constraint(json_schema=schema, grammar=self._grammar(tokenizer),
                              triggers=self.lazy_triggers(tokenizer))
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
