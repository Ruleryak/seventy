"""The grammars of constrained decoding for the chat API: response_format and tool calls as llguidance Lark text
(seventy.engine.constrain applies them while the engine samples).

A grammar covers the reply as the model's family writes it (ReplyFormat): the reasoning (any tokens up to its end tag,
not the end tokens), then the content or the tool calls. Control tokens appear by id (<[id]>), so that only the
token itself matches a tag. JSON values follow their JSON schema (%json, the JSON schema compiler of llguidance).

- response_format json_object / json_schema: the content is one JSON value of the schema (json_object: an object or
  an array), then the end token. With tools and tool_choice "auto", the reply is that JSON value or tool calls.
- tool_choice "required" or a named function (the server offers only that function): the reply is one or more tool
  calls (one with parallel_tool_calls false), then the end token; the arguments follow the tool's parameters schema.
- tool_choice "auto" with tools: the grammar starts at the first tool-call token (a trigger, as the lazy grammars of
  llama.cpp), after the reasoning; the tokens before it are free.
- The request's own grammar (grammar, structured_outputs, structural_tag): the content follows it. With llama.cpp's
  lazy grammar (grammar_lazy, grammar_triggers), the content is free up to the first trigger, and the grammar covers
  the content from the trigger on (Lazy).
- Completion requests (text_constraint): the reply text is the JSON value, or follows the grammar, from its start or
  from the first trigger of a lazy grammar.

The call formats are those of the families' chat templates and reply parsers (seventy.api.parsing for Qwen,
mistral_parsing, inkling2_chat, minicpm5_chat), as llama.cpp's grammars of them (common/parsers/qwen3-coder.cpp,
ministral3.cpp, inkling.cpp, minicpm5.cpp, MIT, Copyright the ggml authors): the XML calls of Qwen take the
required parameters in any order (in schema order above MAX_ORDERS orders), then the optional ones; a string
parameter is free text.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
from dataclasses import dataclass

from ..engine.constrain import Constraint, check_grammar


@dataclass(frozen=True)
class Lazy:
    """The triggers of a lazy grammar (llama.cpp's grammar_lazy): token ids that start the grammar with themselves,
    and text patterns (seventy.engine.constrain.Constraint.patterns)."""

    tokens: tuple[int, ...]
    patterns: tuple[tuple[str, bool], ...]

TAGS = {
    "qwen": {"think": "<think>", "think_end": "</think>", "call": "<tool_call>", "call_end": "</tool_call>"},
    "minicpm5": {"think": "<think>", "think_end": "</think>", "function": "<function", "function_end": "</function>",
                 "param": "<param", "param_end": "</param>"},
    "mistral": {"think": "[THINK]", "think_end": "[/THINK]", "calls": "[TOOL_CALLS]", "args": "[ARGS]"},
    "inkling": {"message": "<|message_model|>", "thinking": "<|content_thinking|>", "text": "<|content_text|>",
                "tool": "<|content_invoke_tool_json|>", "end": "<|end_message|>"},
}
"""The control tokens of each reply format (all must be single tokens of the tokenizer)."""

MAX_ORDERS = 6
"""Most orders of the required parameters of an XML call (3 parameters) that the grammar lists."""

WS = 'WS: /[ \\t\\r\\n]+/'
PARAM_CLOSE = "\n</parameter>\n"
"""The end of a parameter of the Qwen XML calls (the line break before it ends the value)."""


@dataclass(frozen=True)
class ReplyFormat:
    """The reply format of a model family: kind (a key of TAGS), the token id of each tag, and the end tokens."""

    kind: str
    ids: dict
    eos: tuple[int, ...]

    @staticmethod
    def of(kind: str, tokenizer, eos) -> "ReplyFormat":
        """The format of kind with the tag ids of a tokenizer (token_to_id; ValueError when a tag is not one
        token)."""
        ids = {}
        for name, text in TAGS[kind].items():
            t = tokenizer.token_to_id(text)
            if t is None:
                raise ValueError(f"the tokenizer has no token {text!r} for the {kind} reply format")
            ids[name] = int(t)
        return ReplyFormat(kind, ids, tuple(int(e) for e in eos))

    def tag(self, name: str) -> str:
        """The grammar item of a tag token."""
        return f"<[{self.ids[name]}]>"

    def free(self, *stops: str) -> str:
        """The grammar item of any tokens but the named tags and the end tokens (reasoning text)."""
        refused = sorted({self.ids[s] for s in stops} | set(self.eos))
        return f"<[^{','.join(str(t) for t in refused)}]>*"


def lit(text: str) -> str:
    """A grammar string literal."""
    return json.dumps(text, ensure_ascii=False)


def schema_text(schema) -> str:
    """A JSON schema as the body of %json."""
    return json.dumps(schema if isinstance(schema, (dict, bool)) else {}, ensure_ascii=False)


def tools_of(tools: list | None) -> list[tuple[str, dict]]:
    """(name, parameters schema) of each function of an OpenAI tools list."""
    out = []
    for t in tools or []:
        fn = t.get("function", t) if isinstance(t, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"]:
            params = fn.get("parameters")
            out.append((fn["name"], params if isinstance(params, dict) else {"type": "object"}))
    return out


def _types(schema) -> set[str]:
    """The JSON types that a property schema allows ("string" for a schema that tells none)."""
    from .mistral_parsing import schema_types

    return schema_types(schema)


def _with_defs(sub, root: dict):
    """A property schema with the $defs and definitions of its root (its $ref point there)."""
    if not isinstance(sub, dict):
        return sub
    extra = {k: root[k] for k in ("$defs", "definitions") if k in root and k not in sub}
    return {**sub, **extra} if extra else sub


class Builder:
    """Collects the rules of one grammar."""

    def __init__(self, fmt: ReplyFormat):
        self.fmt = fmt
        self.rules: list[str] = []
        self.count = itertools.count()
        self.texts: dict[str, list[str]] = {}
        """The free-text string parameters of each function (XML calls of the Qwen format)."""

    def rule(self, body: str, name: str = "r") -> str:
        """A new rule of body; returns its name."""
        n = f"{name}{next(self.count)}"
        self.rules.append(f"{n}: {body}")
        return n

    def json(self, schema) -> str:
        """A rule of one JSON value of schema."""
        return self.rule(f"%json {schema_text(schema)}", "j")

    def text(self, start: str) -> str:
        """The grammar of start and the collected rules."""
        return "\n".join([f"start: {start}", *self.rules, WS]) + "\n"

    def string_value(self, schema, lead: str, close: str) -> str:
        """A rule of the text of a string parameter of an XML call, close included: lead and one of its enum or const
        strings, else any text up to the first close (lead included). The reply parser ends the value at the first
        end tag (close without its line breaks), also where no line break comes before it: the text holds no other
        end tag."""
        values = fixed_strings(schema)
        if values:
            return self.rule(f"{lit(lead)} ({' | '.join(lit(v) for v in values)}) {lit(close)}", "e")
        name = f"s{next(self.count)}"
        tag = _regex(close.strip("\n"))
        self.rules.append(f"{name}[lazy]: /(?s:.*){_regex(close)}/ & ~/(?s:.*){tag}(?s:.*){tag}(?s:.*)/")
        return name


def fixed_strings(schema) -> list[str]:
    """The enum or const strings of a string parameter's schema (empty: the parameter is free text)."""
    values = schema.get("enum") if isinstance(schema, dict) else None
    if isinstance(schema, dict) and "const" in schema:
        values = [schema["const"]]
    if isinstance(values, list) and values and all(isinstance(v, str) for v in values):
        return values
    return []


def _regex(text: str) -> str:
    """text as a regular expression that matches it literally (inside /.../ of a grammar)."""
    out = []
    for ch in text:
        if ch == "\n":
            out.append("\\n")
        elif ch in "\\.+*?()|[]{}^$#&-~/":
            out.append("\\" + ch)
        else:
            out.append(ch)
    return "".join(out)


def _orders(items: list[str]) -> list[list[str]]:
    """The orders in which the required parameters may come: all of them up to MAX_ORDERS, else the given one."""
    perms = list(itertools.permutations(items)) if len(items) <= 3 else [tuple(items)]
    return [list(p) for p in perms[:MAX_ORDERS]]


def _xml_params(g: Builder, schema: dict, param) -> str:
    """The parameters of an XML call: the required ones (in any order up to MAX_ORDERS orders), then any optional
    ones. param(name, property schema) gives the rule of one parameter."""
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    required = [k for k in schema.get("required", []) if k in props] if isinstance(schema.get("required"), list) else []
    rules = {k: param(k, _with_defs(v, schema)) for k, v in props.items()}
    optional = [rules[k] for k in props if k not in required]
    parts = []
    if required:
        parts.append("(" + " | ".join(" ".join(rules[k] for k in order) for order in _orders(required)) + ")")
    if optional:
        parts.append(f"({' | '.join(optional)})*")
    return " ".join(parts) if parts else '""'


def _qwen_call(g: Builder, name: str, schema: dict) -> str:
    """One XML call of the Qwen format (seventy.api.parsing): <tool_call> <function=NAME> parameters </function>
    </tool_call>."""
    f = g.fmt

    def param(key: str, sub) -> str:
        head = lit(f"<parameter={key}>")
        if "string" in _types(sub):
            if not fixed_strings(sub) and key not in g.texts.setdefault(name, []):
                g.texts[name].append(key)
            return g.rule(f"{head} {g.string_value(sub, chr(10), PARAM_CLOSE)}", "p")
        return g.rule(f"{head} \"\\n\" {g.json(sub)} \"\\n</parameter>\\n\"", "p")

    body = _xml_params(g, schema, param)
    return g.rule(f"{f.tag('call')} \"\\n\" {lit(f'<function={name}>')} \"\\n\" {body} \"</function>\" \"\\n\"? "
                  f"{f.tag('call_end')}", "c")


def _minicpm5_call(g: Builder, name: str, schema: dict) -> str:
    """One call of the MiniCPM5 format (seventy.api.minicpm5_chat): <function name="NAME"><param name="ARG">VALUE
    </param>...</function>; a string VALUE is a CDATA block or text without "<"."""
    f = g.fmt

    def param(key: str, sub) -> str:
        head = f"{f.tag('param')} {lit(f' name={json.dumps(key)}>')}"
        if "string" in _types(sub):
            values = sub.get("enum") if isinstance(sub, dict) else None
            if isinstance(values, list) and values and all(isinstance(v, str) and "<" not in v for v in values):
                value = "(" + " | ".join(lit(v) for v in values) + ")"
            else:
                cdata = f"c{next(g.count)}"
                g.rules.append(f"{cdata}[lazy]: /<!\\[CDATA\\[(?s:.*)\\]\\]>/")
                value = f"({cdata} | /[^<]*/)"
            return g.rule(f"{head} {value} {f.tag('param_end')}", "p")
        return g.rule(f"{head} {g.json(sub)} {f.tag('param_end')}", "p")

    body = _xml_params(g, schema, param)
    return g.rule(f"{f.tag('function')} {lit(f' name={json.dumps(name)}>')} {body} WS? {f.tag('function_end')}",
                  "c")


def _mistral_call(g: Builder, name: str, schema: dict) -> str:
    """One call of the Mistral format (seventy.api.mistral_parsing): [TOOL_CALLS]NAME[ARGS]{arguments}."""
    f = g.fmt
    return g.rule(f"{f.tag('calls')} {lit(name)} {f.tag('args')} {g.json(schema)}", "c")


def _inkling_body(g: Builder, name: str, schema: dict) -> str:
    """The tool message body of Inkling 2 after <|content_invoke_tool_json|>: {"name": NAME, "args": {...}} and
    <|end_message|> (seventy.api.inkling2_chat)."""
    f = g.fmt
    return g.rule(f"\"{{\" WS? \"\\\"name\\\"\" WS? \":\" WS? {lit(json.dumps(name))} WS? \",\" WS? \"\\\"args\\\"\" "
                  f"WS? \":\" WS? {g.json(schema)} WS? \"}}\" {f.tag('end')}", "b")


def _calls(g: Builder, tools: list[tuple[str, dict]], single: bool, lazy: bool) -> str:
    """The grammar item of the tool calls: one or more (one when single). lazy: the first call starts at its trigger
    token (Inkling: the tool message's kind token; the header before it was free text)."""
    f = g.fmt
    if f.kind == "inkling":
        bodies = g.rule(" | ".join(_inkling_body(g, n, s) for n, s in tools), "a")
        names = " | ".join(lit(n) for n, _ in tools)
        call = g.rule(f"{f.tag('message')} ({names})? {f.tag('tool')} {bodies}", "c")
        first = g.rule(f"{f.tag('tool')} {bodies}", "c") if lazy else call
        return first if single else f"{first} {call}*"
    make = {"qwen": _qwen_call, "minicpm5": _minicpm5_call, "mistral": _mistral_call}[f.kind]
    call = g.rule(" | ".join(make(g, n, s) for n, s in tools), "t")
    if single:
        return call
    gap = "" if f.kind == "mistral" else "WS? "
    return f"{call} ({gap}{call})*"


def _content_json(g: Builder, schema) -> str:
    """The grammar item of content that is one JSON value of schema."""
    f = g.fmt
    if f.kind == "inkling":
        return f"{f.tag('message')} {f.tag('text')} WS? {g.json(schema)} WS? {f.tag('end')}"
    return f"WS? {g.json(schema)}"


def _reasoning(g: Builder, thinking: bool, calls_only: bool) -> str:
    """The grammar item of the reasoning before the content or the calls. thinking: the prompt ends inside the
    reasoning (Qwen, MiniCPM5; Mistral when the prompt continues an open thinking part). Mistral may open it with
    [THINK] and end it with [/THINK] (or with [TOOL_CALLS] when the reply is calls); Inkling writes it as thinking
    messages."""
    f = g.fmt
    if f.kind == "inkling":
        text = g.rule(f.free("end"), "f")
        return g.rule(f"{f.tag('message')} {f.tag('thinking')} {text} {f.tag('end')}", "h") + "*"
    open_tag, close_tag = f.tag("think"), f.tag("think_end")
    if f.kind == "mistral":
        text = g.rule(f.free("think_end", "calls"), "f")
        close = f"{close_tag}?" if calls_only else close_tag
        if thinking:
            return f"{text} {close}"
        return g.rule(f"{open_tag} {text} {close}", "h") + "?"
    text = g.rule(f.free("think_end"), "f")
    if thinking:
        return f"{text} {close_tag}"
    return g.rule(f"{open_tag} {text} {close_tag}", "h") + "?"


def reasoning_gate(fmt: ReplyFormat, thinking: bool, calls: bool) -> dict:
    """The fields of Constraint (after, pause, resume, pause_lead) that keep the triggers of a lazy grammar out of
    the reasoning, as the family's reply parser finds the reasoning. thinking: the prompt ends inside the reasoning
    (after: its end tag). The reply opens reasoning itself: Qwen and MiniCPM5 with <think> as the first token that is
    not white space, up to </think> (seventy.api.parsing); Mistral with [THINK] anywhere in the content, up to
    [/THINK] (mistral_parsing); Inkling with a thinking message, up to <|end_message|> (inkling2_chat). calls: the
    trigger is the start of a tool call (tool_choice auto); Mistral's [TOOL_CALLS] also ends the reasoning (a call
    there is a call), so its calls take no gate."""
    ids = fmt.ids
    if fmt.kind == "inkling":
        return {"after": (ids["end"],) if thinking else (), "pause": (ids["thinking"],), "resume": (ids["end"],)}
    if fmt.kind == "mistral" and calls:
        return {}
    gate = {"after": (ids["think_end"],) if thinking else (), "pause": (ids["think"],), "resume": (ids["think_end"],)}
    return gate if fmt.kind == "mistral" else {**gate, "pause_lead": True}


def _content_grammar(g: Builder) -> str:
    """The grammar item of content that the request's own grammar (the sub-grammar @user) gives."""
    f = g.fmt
    if f.kind == "inkling":
        return f"{f.tag('message')} {f.tag('text')} @user {f.tag('end')}"
    return "@user"


def _with_user(text: str, grammar: str | None) -> str:
    """The grammar text, with the request's own grammar as the sub-grammar @user of an llguidance grammar list (a
    grammar that is itself a grammar list as JSON text gives its first grammar as @user and keeps the others)."""
    if grammar is None:
        return text
    sides = []
    if grammar.lstrip().startswith("{"):
        sides = json.loads(grammar)["grammars"]
        grammar, sides = sides[0]["lark_grammar"], sides[1:]
    return json.dumps({"grammars": [{"lark_grammar": text}, {"name": "user", "lark_grammar": grammar}, *sides]},
                      ensure_ascii=False)


def constraint(fmt: ReplyFormat | None, *, forced: bool, single: bool, json_schema, tools: list | None,
               thinking: bool, lazy: bool = True, grammar: str | None = None,
               triggers: Lazy | None = None) -> Constraint | None:
    """The Constraint of a chat request (module docstring), or None when the reply is free. forced: tool_choice
    "required" or a named function (tools: the offered tools); single: parallel_tool_calls false; json_schema: the
    schema of response_format (None: no JSON format); grammar: the request's own grammar of the content (Lark text:
    seventy.api.reply_rules.user_grammar), which the reply grammar takes as the sub-grammar @user of an llguidance
    grammar list; thinking: the prompt ends inside the reasoning; lazy: build the grammar of tool calls for
    tool_choice "auto" (False: leave such replies free); triggers: the request's grammar (or JSON format) is lazy
    and starts at these triggers in the content. ValueError when the grammar cannot be used."""
    if fmt is None:
        return None
    funcs = tools_of(tools)
    if not (forced and funcs) and json_schema is None and grammar is None and not (lazy and funcs):
        return None
    g = Builder(fmt)
    if triggers is not None and not forced and (json_schema is not None or grammar is not None):
        if funcs and lazy:
            raise ValueError("a lazy grammar (grammar_lazy) and the grammar of the tool calls of tool_choice auto "
                             "cannot apply together: leave out grammar_lazy or the tools")
        body = f"WS? {g.json(json_schema)}" if json_schema is not None else "@user"
        if fmt.kind == "inkling":
            body = f"{body} {fmt.tag('end')}"
        out = Constraint(_with_user(g.text(body), grammar), triggers=triggers.tokens, patterns=triggers.patterns,
                         **reasoning_gate(fmt, thinking, calls=False))
        check_grammar(out.grammar)
        return out
    if forced and funcs:
        start = f"{_reasoning(g, thinking, True)} WS? {_calls(g, funcs, single, False)}"
        out = Constraint(g.text(start))
    elif json_schema is not None or grammar is not None:
        body = _content_json(g, json_schema) if json_schema is not None else _content_grammar(g)
        if funcs:
            body = f"({body} | WS? {_calls(g, funcs, single, False)})"
        out = Constraint(_with_user(g.text(f"{_reasoning(g, thinking, False)} {body}"), grammar))
    else:
        trigger = {"qwen": "call", "minicpm5": "function", "mistral": "calls", "inkling": "tool"}[fmt.kind]
        out = Constraint(g.text(_calls(g, funcs, single, True)), triggers=(fmt.ids[trigger],),
                         **reasoning_gate(fmt, thinking, calls=True))
    texts = tuple((name, tuple(params)) for name, params in g.texts.items() if params)
    if texts and fmt.kind == "qwen":
        out = dataclasses.replace(out, texts=(fmt.ids["call"], fmt.ids["call_end"], texts))
    check_grammar(out.grammar)
    return out


def text_constraint(*, json_schema, grammar: str | None, triggers: Lazy | None = None) -> Constraint | None:
    """The Constraint of a completion request: the reply text is one JSON value of json_schema, or follows grammar
    (Lark text), from the start of the reply or, with triggers, from the first trigger on (llama.cpp's lazy
    grammars); None without a format. ValueError when the grammar cannot be used."""
    if json_schema is None and grammar is None:
        return None
    text = f"start: WS? %json {schema_text(json_schema)}\n{WS}\n" if json_schema is not None else grammar
    out = Constraint(text) if triggers is None else Constraint(text, triggers=triggers.tokens,
                                                               patterns=triggers.patterns)
    check_grammar(out.grammar)
    return out


def structural_tag(spec: dict, specials: dict[str, int], token=None) -> str:
    """The grammar (llguidance Lark text, or a grammar list as JSON text) of vLLM's structural_tag (seventy.api.
    fields). XGrammar's form with format: seventy.api.structural_tags (token: the id of a token text, None without a
    tokenizer). The form with structures and triggers: free text in which each structure starts at its trigger, its
    begin text, a JSON value of its schema and its end text (llguidance.StructTag, as vLLM's llguidance backend). The
    schema goes to the grammar as it is: vLLM's backend wraps it in a grammar of the schema first, which the %json of
    StructTag does not check. specials: the control tokens of the tokenizer by text; triggers of the form <...> stay
    control tokens when every such trigger is one."""
    if "format" in spec:
        from .structural_tags import to_lark

        return to_lark(spec["format"], specials, token)
    import llguidance

    tags = []
    for s in spec["structures"]:
        schema = s["schema"]
        if isinstance(schema, str):
            schema = json.loads(schema)
        trigger = next(t for t in spec["triggers"] if s["begin"].startswith(t))
        tags.append(llguidance.StructTag(trigger=trigger, begin=s["begin"], grammar=schema if isinstance(schema, dict)
                                         else {}, end=s["end"]))
    angled = [t for t in spec["triggers"] if t.startswith("<") and t.endswith(">")]
    return llguidance.StructTag.to_grammar(tags, assume_special=all(t in specials for t in angled))
