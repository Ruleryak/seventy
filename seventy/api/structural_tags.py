"""XGrammar's structural tags (the form {"type": "structural_tag", "format": {...}} that vLLM's xgrammar backend takes)
as llguidance Lark grammars.

The formats are those of XGrammar's structural tag specification (xgrammar.structural_tag, Apache-2.0, the XGrammar
authors): const_string, json_schema (styles json, qwen_xml, minimax_xml, deepseek_xml, glm_xml; any_order), any_text,
grammar (EBNF), regex, token, exclude_token, any_tokens, sequence, or, tag, triggered_tags, token_triggered_tags,
tags_with_separator, optional, plus, star, repeat, dispatch, token_dispatch and qwen_xml_parameter. The translation
keeps XGrammar's rules:

- A string matches its text; the text of a control token also matches that token (XGrammar matches the decoded text
  of each token).
- Free text (any_text, the text between the tags of triggered_tags and dispatch) holds no string of its excludes.
  Inside a tag, free text also holds no end string of that tag: it ends at the first end string.
- triggered_tags: at the first trigger, one of the tags whose begin starts with that trigger follows. at_least_one:
  the output starts with a tag. stop_after_first: the format ends after the first tag. Both: exactly one tag.
- JSON values follow their schema in strict mode: an object with properties takes no other properties unless its
  additionalProperties allows them, and the properties come in the order of the schema (any_order: in any order).

The llguidance grammar lexes free text as one lexeme, so free text ends at the first string that follows it (the
lazy lexemes of llguidance): a tag end, the next string or tag, a trigger. Free text that ends where the reply ends
takes any text. XGrammar's parser also lets free text that is not inside a tag hold the string that follows it; here
the first such string ends it. Free text holds no control tokens other than those of triggers, begin and end strings
(as vLLM's llguidance backend). Free text before a format that does not start with a string or a token (a JSON value,
a regular expression, a grammar, a repetition) and free tokens before a string get ValueError.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

TYPES = ("const_string", "json_schema", "any_text", "grammar", "regex", "token", "exclude_token", "any_tokens",
         "sequence", "or", "tag", "triggered_tags", "token_triggered_tags", "tags_with_separator", "optional", "plus",
         "star", "repeat", "dispatch", "token_dispatch", "qwen_xml_parameter")
"""The format types of XGrammar's structural tags."""
STYLES = ("json", "qwen_xml", "minimax_xml", "deepseek_xml", "glm_xml")
"""The styles of a json_schema format."""
DSML = "\uff5cDSML\uff5c"
"""The marker of DeepSeek's XML tags (deepseek_xml)."""
WS = "/[ \\t\\n]+/"
"""The whitespace that XGrammar's JSON and XML grammars allow between their parts."""

Piece = tuple
"""One part of a literal: ("t", text), ("c", token id, text) for the text of a control token, ("k", token id) for a
token format."""


@dataclass(frozen=True)
class Literal:
    """A fixed sequence of text and tokens."""

    pieces: tuple[Piece, ...]

    def text(self) -> str | None:
        """The text of a literal without token formats, else None."""
        if any(p[0] == "k" for p in self.pieces):
            return None
        return "".join(p[-1] for p in self.pieces)


@dataclass
class Frag:
    """A compiled part of the grammar: its Lark expression (a rule name, or "" for the empty string), whether it
    matches the empty string (empty), whether the output can end where it starts (end), and the alternatives that
    start with a literal (first): (literal, the fragment after it); first gives None when an alternative starts with
    something else."""

    expr: str
    empty: bool
    end: bool = False
    first: Callable[[], list | None] = field(default=lambda: None)


EMPTY = Frag("", True, True, lambda: [])
"""The end of the output."""
UNKNOWN = Frag("", True, False, lambda: None)
"""A continuation that the compiler does not look into (after the end string of a tag in a repetition)."""


def _check(cond: bool, where: str, message: str) -> None:
    """Raise ValueError(where: message) unless cond."""
    if not cond:
        raise ValueError(f"structural_tag {where}: {message}")


def _rx(text: str) -> str:
    """text as a regular expression that matches it literally (inside /.../ of a grammar)."""
    out = []
    for ch in text:
        if ch in "\\.+*?()|[]{}^$#&-~/":
            out.append("\\" + ch)
        elif ord(ch) < 32 or ord(ch) == 127:
            out.append(f"\\x{ord(ch):02x}")
        else:
            out.append(ch)
    return "".join(out)


def strict(schema):
    """A JSON schema in XGrammar's strict mode: each object schema with properties and without additionalProperties
    (or unevaluatedProperties) takes additionalProperties false, in every subschema."""
    if not isinstance(schema, dict):
        return schema
    out = dict(schema)
    if isinstance(out.get("properties"), dict) and "additionalProperties" not in out \
            and "unevaluatedProperties" not in out:
        out["additionalProperties"] = False
    for key in ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas"):
        if isinstance(out.get(key), dict):
            out[key] = {k: strict(v) for k, v in out[key].items()}
    for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
        if isinstance(out.get(key), list):
            out[key] = [strict(v) for v in out[key]]
    for key in ("items", "additionalProperties", "not", "if", "then", "else", "contains", "propertyNames",
                "unevaluatedItems", "additionalItems"):
        if isinstance(out.get(key), dict):
            out[key] = strict(out[key])
    return out


class Compiler:
    """Compiles one structural tag format into llguidance Lark text. specials: the control tokens of the tokenizer by
    text; token: the id of a token string (None: not one token), or None without a tokenizer (the ids are then
    stand-ins: a check of the format only)."""

    def __init__(self, specials: dict[str, int], token: Callable[[str], int | None] | None):
        self.specials = specials
        self.names = sorted((t for t in specials if t), key=len, reverse=True)
        self.token = token
        self.rules: list[str] = []
        self.texts: dict[tuple, str] = {}
        self.sides: list[dict] = []
        self.count = 0

    def rule(self, body: str, attrs: str = "") -> str:
        """A new rule of body (attrs: llguidance rule attributes, for example [lazy]); returns its name."""
        self.count += 1
        name = f"s{self.count}"
        self.rules.append(f"{name}{attrs}: {body}")
        return name

    def named(self, body: str) -> str:
        """body as a rule name ("" stays "")."""
        body = body.strip()
        return self.rule(body) if body else ""

    def free(self, excludes: tuple[str, ...]) -> str:
        """The terminal of free text that holds none of excludes."""
        key = tuple(sorted(set(e for e in excludes if e)))
        if key not in self.texts:
            name = f"T{len(self.texts)}"
            body = "/(?s:.*)/"
            if key:
                body += " & ~/(?s:.*(" + "|".join(_rx(e) for e in key) + ").*)/"
            self.rules.append(f"{name}: {body}")
            self.texts[key] = name
        return self.texts[key]

    def literal(self, text: str) -> Literal:
        """A string as a literal: its control-token texts become control pieces."""
        pieces, plain, k = [], [], 0
        while k < len(text):
            hit = next((t for t in self.names if text.startswith(t, k)), None)
            if hit is None:
                plain.append(text[k])
                k += 1
                continue
            if plain:
                pieces.append(("t", "".join(plain)))
                plain = []
            pieces.append(("c", self.specials[hit], hit))
            k += len(hit)
        if plain:
            pieces.append(("t", "".join(plain)))
        return Literal(tuple(pieces))

    def token_id(self, value, where: str) -> int:
        """The id of a token format's token (an id, or the text of one token)."""
        if isinstance(value, bool) or not isinstance(value, (int, str)):
            raise ValueError(f"structural_tag {where}: a token is a token id or the text of one token")
        if isinstance(value, int):
            _check(value >= 0, where, "a token id is not negative")
            return value
        if self.token is None:
            return 0
        found = self.specials.get(value)
        if found is None:
            found = self.token(value)
        _check(found is not None, where, f"{value!r} is not one token of the tokenizer")
        return int(found)

    @staticmethod
    def render(lit: Literal) -> str:
        """The Lark expression of a literal."""
        parts = []
        for p in lit.pieces:
            if p[0] == "t":
                parts.append(json.dumps(p[1], ensure_ascii=False))
            elif p[0] == "c":
                parts.append(f"(<[{p[1]}]> | {json.dumps(p[2], ensure_ascii=False)})")
            else:
                parts.append(f"<[{p[1]}]>")
        return " ".join(parts)

    def lit(self, lit: Literal, then: Frag) -> Frag:
        """lit followed by then."""
        if not lit.pieces:
            return then
        return Frag(self.named(f"{self.render(lit)} {then.expr}"), False, False, lambda: [(lit, then)])

    def seq(self, a: Frag, b: Frag) -> Frag:
        """a followed by b (a compiled without a continuation: free text inside a is not at its end)."""
        if not a.expr:
            return b

        def first():
            """The literal alternatives of a, each followed by b; then those of b where a can be empty."""
            items = a.first()
            if items is None:
                return None
            out = [(lit, self.seq(rest, b)) for lit, rest in items]
            if a.empty:
                more = b.first()
                if more is None:
                    return None
                out += more
            return out

        return Frag(self.named(f"{a.expr} {b.expr}"), a.empty and b.empty, a.empty and b.end, first)

    def alt(self, frags: list[Frag]) -> Frag:
        """One of frags."""
        exprs = [f.expr for f in frags if f.expr]
        empty, end = any(f.empty for f in frags), any(f.end for f in frags)
        if not exprs:
            return Frag("", empty, end, lambda: [])
        body = " | ".join(dict.fromkeys(exprs))
        if any(not f.expr for f in frags):
            body = f"({body})?"

        def first():
            """The literal alternatives of all frags."""
            out = []
            for f in frags:
                items = f.first()
                if items is None:
                    return None
                out += items
            return out

        return Frag(self.named(body), empty, end, first)

    def text_then(self, excludes: tuple[str, ...], then: Frag, where: str, triggers: list | None = None,
                  loop: bool = False) -> Frag:
        """Free text that holds none of excludes, then then: the text ends at the first literal that then starts
        with, or takes the rest of the output where then can end it. triggers: (literal, fragment) alternatives that
        the text can also end at (each a lazy lexeme, as the free text of XGrammar's TagDispatch); loop: free text
        and a trigger alternative any number of times before the end."""
        items = then.first()
        _check(items is not None, where, "free text must be followed by a string, a token, a tag or the end of the "
               "output (the text ends at the first such string)")
        trig = [self.ending(lit, rest, excludes, True) for lit, rest in triggers or []]
        ends = [self.ending(lit, rest, excludes) for lit, rest in items]
        if then.end:
            ends.append(self.free(excludes))
        return Frag(self.named(self.join(trig, ends, loop)), False, then.end)

    @staticmethod
    def join(trig: list[str], ends: list[str], loop: bool) -> str:
        """The Lark expression of trigger alternatives and end alternatives: one of them, or (loop) the triggers any
        number of times, then an end."""
        ends = list(dict.fromkeys(ends))
        if loop and trig:
            return f"({' | '.join(dict.fromkeys(trig))})* ({' | '.join(ends)})"
        return " | ".join(dict.fromkeys(trig + ends))

    def fixed(self, frag: Frag, depth: int = 0) -> str | None:
        """The text of a fragment that is one fixed text (no tokens) up to the end of the output, else None."""
        if not frag.expr:
            return "" if frag.end else None
        if frag.empty or depth > 64:
            return None
        items = frag.first()
        if items is None or len(items) != 1:
            return None
        lit, rest = items[0]
        head, tail = _plain(lit), self.fixed(rest, depth + 1)
        return None if head is None or tail is None else head + tail

    def ending(self, lit: Literal, rest: Frag, excludes: tuple[str, ...], first: bool = False) -> str:
        """Free text up to the first lit, then rest (an expression). Where lit and rest are one fixed text up to the
        end of the output, the text may also hold that text: one greedy lexeme of the text and the fixed text, as
        XGrammar's parser takes it. first: the text always ends at the first lit (a trigger of TagDispatch)."""
        text = self.free(excludes)
        whole = _plain(lit)
        suffix = self.fixed(rest) if whole is not None and not first else None
        if suffix is not None:
            self.count += 1
            name = f"TE{self.count}"
            self.rules.append(f"{name}: {text} {json.dumps(whole + suffix, ensure_ascii=False)}")
            return name
        head, tail = lit.pieces[0], Literal(lit.pieces[1:])
        after = self.render(tail) if tail.pieces else ""
        if head[0] == "t":
            lead = self.rule(f"{text} {json.dumps(head[1], ensure_ascii=False)}", "[lazy]")
        elif head[0] == "c":
            lazy = self.rule(f"{text} {json.dumps(head[2], ensure_ascii=False)}", "[lazy]")
            lead = f"({lazy} | {text} <[{head[1]}]>)"
        else:
            lead = f"{text} <[{head[1]}]>"
        return f"{lead} {after} {rest.expr}".strip()

    def tokens_then(self, excluded: list[int], then: Frag, where: str, triggers: list | None = None,
                    loop: bool = False) -> Frag:
        """Free tokens (none of excluded), then then, which must start with a token or end the output. triggers:
        (token id, fragment) alternatives that end the free tokens too; loop: as text_then."""
        items = then.first()
        _check(items is not None, where, "free tokens must be followed by a token or the end of the output")
        heads = []
        for lit, rest in items:
            _check(lit.pieces[0][0] in "ck", where, "free tokens must be followed by a token or the end of the "
                   "output")
            heads.append((lit.pieces[0][1], Literal(lit.pieces[1:]), rest))
        stops = sorted(set(excluded) | {t for t, _, _ in heads} | {t for t, _ in triggers or []})
        free = f"<[^{','.join(map(str, stops))}]>*" if stops else "<[*]>*"
        trig = [f"{free} <[{t}]> {rest.expr}".strip() for t, rest in triggers or []]
        ends = [f"{free} <[{t}]> {self.render(tail)} {rest.expr}".strip() for t, tail, rest in heads]
        if then.end:
            ends.append(free)
        return Frag(self.named(self.join(trig, ends, loop)), False, then.end)

    def compile(self, fmt, then: Frag, ends: tuple[str, ...], where: str = "format") -> Frag:
        """fmt followed by then. ends: the end strings of the tag that holds fmt (free text holds none of them)."""
        _check(isinstance(fmt, dict), where, "a format must be an object")
        kind = fmt.get("type")
        _check(kind in TYPES, where, f"the format type {kind!r} is not one of {', '.join(TYPES)}")
        return getattr(self, "f_" + kind)(fmt, then, ends, where)

    def f_const_string(self, fmt, then, ends, where):
        """A fixed string."""
        value = fmt.get("value")
        _check(isinstance(value, str), where, "const_string needs value (a string)")
        return self.lit(self.literal(value), then)

    def f_any_text(self, fmt, then, ends, where):
        """Any text without the excluded strings."""
        return self.text_then(_strings(fmt.get("excludes", []), f"{where}.excludes") + ends, then, where)

    def f_json_schema(self, fmt, then, ends, where):
        """A JSON value of a schema, or (styles *_xml) the parameters of an XML function call."""
        schema = fmt.get("json_schema")
        _check(isinstance(schema, (dict, bool)), where, "json_schema needs json_schema (a JSON schema)")
        style = fmt.get("style", "json")
        _check(style in STYLES, where, f"the style {style!r} is not one of {', '.join(STYLES)}")
        any_order = fmt.get("any_order", False)
        _check(isinstance(any_order, bool), where, "any_order must be true or false")
        _check_schema(schema, where)
        schema = strict(schema)
        if style == "json":
            body = self.json_any_order(schema, schema) if any_order else f"%json {_dump(schema)}"
        else:
            body = XmlStyle(self, style, schema).object(schema, any_order)
        return self.seq(Frag(self.named(body), False), then)

    def f_qwen_xml_parameter(self, fmt, then, ends, where):
        """The parameters of a Qwen XML call (json_schema with style qwen_xml)."""
        return self.f_json_schema({**fmt, "style": "qwen_xml"}, then, ends, where)

    def f_grammar(self, fmt, then, ends, where):
        """A grammar (XGrammar's EBNF, or Lark) as a sub-grammar."""
        from .reply_rules import user_grammar

        text = fmt.get("grammar")
        _check(isinstance(text, str) and text.strip(), where, "grammar needs grammar (a grammar text)")
        try:
            lark = user_grammar(text, self.specials)
        except ValueError as e:
            raise ValueError(f"structural_tag {where}: {e}") from None
        name = f"g{len(self.sides)}"
        self.sides.append({"name": name, "lark_grammar": lark})
        return self.seq(Frag(f"@{name}", False), then)

    def f_regex(self, fmt, then, ends, where):
        """A regular expression."""
        pattern = fmt.get("pattern")
        _check(isinstance(pattern, str), where, "regex needs pattern (a string)")
        body = pattern.replace("/", "\\/")
        return self.seq(Frag(self.rule(f"/{body}/"), False), then)

    def f_token(self, fmt, then, ends, where):
        """One token."""
        return self.lit(Literal((("k", self.token_id(fmt.get("token"), where)),)), then)

    def f_exclude_token(self, fmt, then, ends, where):
        """One token that is none of the excluded tokens."""
        ids = self.token_ids(fmt.get("exclude_tokens", []), f"{where}.exclude_tokens")
        body = f"<[^{','.join(map(str, ids))}]>" if ids else "<[*]>"
        return self.seq(Frag(self.rule(body), False), then)

    def f_any_tokens(self, fmt, then, ends, where):
        """Any tokens that are none of the excluded tokens."""
        return self.tokens_then(self.token_ids(fmt.get("exclude_tokens", []), f"{where}.exclude_tokens"), then, where)

    def token_ids(self, values, where: str) -> list[int]:
        """The ids of a list of token formats' tokens."""
        _check(isinstance(values, list), where, "must be a list of tokens")
        return [self.token_id(v, f"{where}[{i}]") for i, v in enumerate(values)]

    def f_sequence(self, fmt, then, ends, where):
        """The elements one after the other."""
        elements = fmt.get("elements")
        _check(isinstance(elements, list), where, "sequence needs elements (a list of formats)")
        for i in reversed(range(len(elements))):
            then = self.compile(elements[i], then, ends, f"{where}.elements[{i}]")
        return then

    def f_or(self, fmt, then, ends, where):
        """One of the elements."""
        elements = fmt.get("elements")
        _check(isinstance(elements, list) and elements, where, "or needs elements (a non-empty list of formats)")
        return self.alt([self.compile(e, then, ends, f"{where}.elements[{i}]") for i, e in enumerate(elements)])

    def f_optional(self, fmt, then, ends, where):
        """The content or nothing."""
        return self.alt([self.compile(_content(fmt, where), then, ends, f"{where}.content"), then])

    def f_star(self, fmt, then, ends, where):
        """The content 0 or more times."""
        return self.repeat(fmt, 0, -1, then, ends, where)

    def f_plus(self, fmt, then, ends, where):
        """The content 1 or more times."""
        return self.repeat(fmt, 1, -1, then, ends, where)

    def f_repeat(self, fmt, then, ends, where):
        """The content min to max times (max -1: no limit)."""
        lo, hi = fmt.get("min"), fmt.get("max")
        _check(isinstance(lo, int) and isinstance(hi, int) and lo >= 0 and (hi == -1 or hi >= lo), where,
               "repeat needs min >= 0 and max >= min (or -1)")
        return self.repeat(fmt, lo, hi, then, ends, where)

    def repeat(self, fmt, lo: int, hi: int, then: Frag, ends, where: str) -> Frag:
        """The content lo to hi times, then then."""
        one = self.compile(_content(fmt, where), UNKNOWN, ends, f"{where}.content")
        if hi == 0 or not one.expr:
            return then
        body = _counted(one.expr, "", lo, None if hi == -1 else hi)
        return self.seq(Frag(self.rule(body), lo == 0 or one.empty), then)

    def tag(self, fmt, then: Frag, where: str, strip: str = "") -> Frag:
        """A tag: begin (without its first strip characters), content, end."""
        _check(isinstance(fmt, dict), where, "a tag must be an object")
        begin, end = fmt.get("begin"), fmt.get("end")
        if isinstance(begin, dict) and begin.get("type") == "token":
            head = Literal((("k", self.token_id(begin.get("token"), f"{where}.begin")),))
        else:
            _check(isinstance(begin, str), where, "a tag needs begin (a string or a token format)")
            head = self.literal(begin[len(strip):])
        if isinstance(end, dict) and end.get("type") == "token":
            closes = [Literal((("k", self.token_id(end.get("token"), f"{where}.end")),))]
            texts = ()
        else:
            texts = (end,) if isinstance(end, str) else end
            _check(isinstance(texts, (list, tuple)) and texts and all(isinstance(e, str) for e in texts), where,
                   "a tag needs end (a string, a list of strings or a token format)")
            texts = tuple(texts)
            closes = [self.literal(e) for e in texts]
        after = self.alt([self.lit(c, then) for c in closes])
        body = self.compile(_content(fmt, where), after, tuple(e for e in texts if e), f"{where}.content")
        return self.lit(head, body)

    def f_tag(self, fmt, then, ends, where):
        """begin, content, end."""
        return self.tag(fmt, then, where)

    def f_tags_with_separator(self, fmt, then, ends, where):
        """Tags with the separator between them and no other text (at_least_one: one or more; stop_after_first: at
        most one)."""
        tags = _tags(fmt, where)
        sep = fmt.get("separator")
        _check(isinstance(sep, str), where, "tags_with_separator needs separator (a string)")
        one = self.alt([self.tag(t, UNKNOWN, f"{where}.tags[{i}]") for i, t in enumerate(tags)])
        least, first_only = _flag(fmt, "at_least_one", where), _flag(fmt, "stop_after_first", where)
        some = one
        if not first_only:
            some = self.seq(one, Frag(self.rule(f"({self.render(self.literal(sep))} {one.expr})*"), True))
        return self.seq(some, then) if least else self.alt([self.seq(some, then), then])

    def dispatch(self, groups: list[tuple[Literal, list[Callable[[Frag], Frag]]]], loop: bool, least: list | None,
                 excludes: tuple[str, ...], then: Frag, where: str) -> Frag:
        """XGrammar's TagDispatch: free text without excludes; at the first trigger (a literal), one of its group's
        formats follows (each a function of its continuation); with loop, free text again after it. least: formats
        of which one starts the output, then the loop (at_least_one), or None."""
        after = UNKNOWN if loop else then
        trig = [(lit, self.alt([g(after) for g in gs])) for lit, gs in groups]
        out = self.text_then(excludes, then, where, trig, loop)
        return out if least is None else self.alt([f(out) for f in least])

    def f_triggered_tags(self, fmt, then, ends, where):
        """Free text in which each trigger starts one of its tags (class docstring)."""
        tags, triggers = _tags(fmt, where), _strings(fmt.get("triggers"), f"{where}.triggers")
        _check(bool(triggers), where, "triggered_tags needs triggers (a non-empty list of strings)")
        excludes = _strings(fmt.get("excludes", []), f"{where}.excludes") + ends
        least, first_only = _flag(fmt, "at_least_one", where), _flag(fmt, "stop_after_first", where)
        groups = {t: [] for t in triggers}
        for i, t in enumerate(tags):
            begin = t.get("begin") if isinstance(t, dict) else None
            _check(isinstance(begin, str), f"{where}.tags[{i}]", "the tags of triggered_tags have string begins")
            hits = [g for g in triggers if begin.startswith(g)]
            _check(len(hits) == 1, f"{where}.tags[{i}]", f"the begin {begin!r} must start with exactly one trigger")
            groups[hits[0]].append((i, t))
        full = [lambda k, t=t, i=i: self.tag(t, k, f"{where}.tags[{i}]") for i, t in enumerate(tags)]
        if least and first_only:
            return self.alt([f(then) for f in full])
        pairs = [(self.literal(trig), [lambda k, t=t, i=i, trig=trig: self.tag(t, k, f"{where}.tags[{i}]", trig)
                                       for i, t in items]) for trig, items in groups.items() if items]
        return self.dispatch(pairs, not first_only, full if least else None, excludes, then, where)

    def f_dispatch(self, fmt, then, ends, where):
        """Free text in which each pattern starts its format."""
        rules = fmt.get("rules")
        _check(isinstance(rules, list) and rules, where, "dispatch needs rules (a non-empty list of [pattern, format])")
        pairs = []
        for i, r in enumerate(rules):
            ok = isinstance(r, (list, tuple)) and len(r) == 2 and isinstance(r[0], str) and bool(r[0])
            _check(ok, f"{where}.rules[{i}]", "each rule is [pattern (a non-empty string), format]")
            pairs.append((self.literal(r[0]), [lambda k, r=r, i=i: self.compile(r[1], k, ends, f"{where}.rules[{i}]")]))
        loop = _flag(fmt, "loop", where, True)
        excludes = _strings(fmt.get("excludes", []), f"{where}.excludes") + ends
        return self.dispatch(pairs, loop, None, excludes, then, where)

    def token_dispatch(self, pairs: list[tuple[int, list]], loop: bool, least: list | None, excluded: list[int],
                       then: Frag, where: str) -> Frag:
        """TagDispatch over tokens: free tokens (none of excluded); a trigger token starts one of its formats."""
        after = UNKNOWN if loop else then
        trig = [(t, self.alt([g(after) for g in gs])) for t, gs in pairs]
        out = self.tokens_then(excluded, then, where, trig, loop)
        return out if least is None else self.alt([f(out) for f in least])

    def f_token_triggered_tags(self, fmt, then, ends, where):
        """Free tokens in which each trigger token starts one of its tags (tags begin with token formats)."""
        tags = _tags(fmt, where)
        triggers = self.token_ids(fmt.get("trigger_tokens"), f"{where}.trigger_tokens")
        _check(bool(triggers), where, "token_triggered_tags needs trigger_tokens (a non-empty list)")
        excluded = self.token_ids(fmt.get("exclude_tokens", []), f"{where}.exclude_tokens")
        least, first_only = _flag(fmt, "at_least_one", where), _flag(fmt, "stop_after_first", where)
        groups = {t: [] for t in triggers}
        for i, t in enumerate(tags):
            begin = t.get("begin") if isinstance(t, dict) else None
            _check(isinstance(begin, dict) and begin.get("type") == "token", f"{where}.tags[{i}]",
                   "the tags of token_triggered_tags begin with token formats")
            tid = self.token_id(begin.get("token"), f"{where}.tags[{i}].begin")
            _check(tid in groups, f"{where}.tags[{i}]", "the begin token must be one of trigger_tokens")
            groups[tid].append((i, t))
        full = [lambda k, t=t, i=i: self.tag(t, k, f"{where}.tags[{i}]") for i, t in enumerate(tags)]
        if least and first_only:
            return self.alt([f(then) for f in full])
        pairs = [(tid, [lambda k, t=t, i=i: self.tag({**t, "begin": ""}, k, f"{where}.tags[{i}]") for i, t in items])
                 for tid, items in groups.items() if items]
        return self.token_dispatch(pairs, not first_only, full if least else None, excluded, then, where)

    def f_token_dispatch(self, fmt, then, ends, where):
        """Free tokens in which each pattern token starts its format."""
        rules = fmt.get("rules")
        _check(isinstance(rules, list) and rules, where, "token_dispatch needs rules (a non-empty list of [token, "
               "format])")
        pairs = []
        for i, r in enumerate(rules):
            _check(isinstance(r, (list, tuple)) and len(r) == 2, f"{where}.rules[{i}]", "each rule is [token, format]")
            tid = self.token_id(r[0], f"{where}.rules[{i}]")
            pairs.append((tid, [lambda k, r=r, i=i: self.compile(r[1], k, ends, f"{where}.rules[{i}]")]))
        excluded = self.token_ids(fmt.get("exclude_tokens", []), f"{where}.exclude_tokens")
        return self.token_dispatch(pairs, _flag(fmt, "loop", where, True), None, excluded, then, where)

    def json_any_order(self, schema, root) -> str:
        """A JSON value of schema whose object properties may come in any order (XGrammar's any_order): each object
        with properties takes max(minProperties, required) to maxProperties entries of its keys, values by their
        schemas; key presence and repeats are not checked."""
        if not (isinstance(schema, dict) and isinstance(schema.get("properties"), dict)):
            return f"%json {_dump(_with_defs(schema, root))}"
        props = schema["properties"]
        items = [f"{json.dumps(json.dumps(k, ensure_ascii=False), ensure_ascii=False)} WS? \":\" WS? "
                 f"{self.named(self.json_any_order(v, root))}" for k, v in props.items()]
        extra = schema.get("additionalProperties", False)
        if extra is not False:
            value = self.named(self.json_any_order(extra if isinstance(extra, dict) else {}, root))
            items.append(f'%json {{"type": "string"}} WS? ":" WS? {value}')
        item = self.rule(" | ".join(items))
        required = schema.get("required") if isinstance(schema.get("required"), list) else []
        lo = max(int(schema.get("minProperties", 0) or 0), len([k for k in required if k in props]))
        entries = _counted(item, 'WS? "," WS?', lo, schema.get("maxProperties"))
        return f'"{{" WS? {entries} WS? "}}"'


def _counted(item: str, sep: str, lo: int, hi) -> str:
    """The Lark expression of lo to hi items (hi None: no limit) with sep (a Lark expression, may be empty) between
    them."""
    if hi is not None and int(hi) <= 0:
        return ""
    rest = f"({sep} {item})" if sep else item
    if hi is None:
        more = f"{rest}*" if lo <= 1 else f"{rest}{{{lo - 1}}} {rest}*"
    else:
        more = f"{rest}{{{max(lo - 1, 0)},{int(hi) - 1}}}" if int(hi) > 1 else ""
    body = f"{item} {more}".strip()
    return body if lo >= 1 else f"({body})?"


class XmlStyle:
    """The XML parameter grammars of XGrammar's json_schema styles: qwen_xml <parameter=K>V</parameter>, minimax_xml
    <parameter name="K">V</parameter>, deepseek_xml <｜DSML｜parameter name="K" string="true|false">V</｜DSML｜parameter>,
    glm_xml <arg_key>K</arg_key><arg_value>V</arg_value>. A string value is the parameter's text (its enum or const
    strings, or its pattern, when the schema has one); other values are JSON. Whitespace may come between the
    parts."""

    NAME = "/[a-zA-Z_][a-zA-Z0-9_]*/"

    def __init__(self, c: Compiler, style: str, root):
        self.c = c
        self.style = style
        self.root = root
        self.close = {"qwen_xml": "</parameter>", "minimax_xml": "</parameter>",
                      "deepseek_xml": f"</{DSML}parameter>", "glm_xml": "</arg_value>"}[style]

    def head(self, key: str | None) -> str:
        """The Lark expression of a parameter's start (key None: any parameter name)."""
        c = self.c
        name = self.NAME if key is None else None

        def text(s):
            """The Lark expression of a string."""
            return c.render(c.literal(s))

        if self.style == "qwen_xml":
            return f"{text('<parameter=')} {name} {text('>')}" if name else text(f"<parameter={key}>")
        if self.style == "minimax_xml":
            return f"{text('<parameter name=\"')} {name} {text('\">')}" if name else text(f'<parameter name="{key}">')
        if self.style == "deepseek_xml":
            start = f"{text(f'<{DSML}parameter name=\"')} {name} {text('\"')}" if name else \
                text(f'<{DSML}parameter name="{key}"')
            return f'{start} {text(" string=")} ("\\"true\\"" | "\\"false\\"") {text(">")}'
        return (f"{text('<arg_key>')} {name} {text('</arg_key>')}" if name else text(f"<arg_key>{key}</arg_key>")) \
            + f" WS? {text('<arg_value>')}"

    def value(self, schema) -> str:
        """The Lark expression of a parameter's value and its close."""
        c = self.c
        close = c.literal(self.close)
        sub = _with_defs(schema, self.root) if isinstance(schema, dict) else schema
        if isinstance(sub, dict) and _is_string(sub):
            values = sub.get("enum") if isinstance(sub.get("enum"), list) else None
            if "const" in sub:
                values = [sub["const"]]
            if values and all(isinstance(v, str) for v in values):
                return f"WS? ({' | '.join(c.render(c.literal(v)) for v in values)}) WS? {c.render(close)}"
            if isinstance(sub.get("pattern"), str):
                pattern = sub["pattern"].removeprefix("^").removesuffix("$").replace("/", "\\/")
                return f"WS? /{pattern}/ WS? {c.render(close)}"
            if "format" in sub:
                raise ValueError(f"structural_tag: the string format {sub['format']!r} of an XML parameter is not "
                                 "supported (give a pattern)")
            lo, hi = sub.get("minLength"), sub.get("maxLength")
            if lo is not None or hi is not None:
                text = f"/(?s:.{{{int(lo or 0)},{'' if hi is None else int(hi)}}})/"
                if close.pieces[0][0] != "t":
                    return f"{text} WS? {c.render(close)}"
                return c.rule(f"{text} /[ \\t\\n]*/ {json.dumps(self.close, ensure_ascii=False)}", "[lazy]")
            return c.ending(close, UNKNOWN, ())
        if sub is True or sub == {}:
            return c.ending(close, UNKNOWN, ())
        return f"WS? %json {_dump(sub)} WS? {c.render(close)}"

    def param(self, key: str | None, schema, extra=False) -> str:
        """One parameter: start, value, close. extra: the schema of other parameters (False: none), whose values a
        named parameter also takes (XGrammar's grammar of other parameters takes every name)."""
        value = self.value(schema)
        if extra is not False:
            value = f"{value} | {self.value(extra)}"
        return self.c.rule(f"{self.head(key)} ({value})")

    def object(self, schema, any_order: bool) -> str:
        """The parameters of an object schema (schema true or {}: any parameters; an object schema without
        properties: none unless its additionalProperties allows them)."""
        if schema is True or schema == {}:
            return f"(WS? {self.param(None, True)})* WS?"
        props = schema.get("properties") if isinstance(schema, dict) else None
        extra = schema.get("additionalProperties", False) if isinstance(schema, dict) else False
        extra = True if extra == {} else extra
        if not isinstance(props, dict):
            if extra is False:
                return "WS?"
            return f"(WS? {self.param(None, extra)})* WS?"
        required = schema.get("required") if isinstance(schema.get("required"), list) else []
        rules = {k: self.param(k, v, extra) for k, v in props.items()}
        more = None if extra is False else self.param(None, extra)
        if any_order:
            item = self.c.rule(" | ".join(list(rules.values()) + ([more] if more else [])))
            lo = max(int(schema.get("minProperties", 0) or 0), len([k for k in required if k in props]))
            return f"WS? {_counted(item, 'WS?', lo, schema.get('maxProperties'))} WS?"
        parts = [f"WS? {r}" if k in required else f"(WS? {r})?" for k, r in rules.items()]
        if more:
            parts.append(f"(WS? {more})*")
        return " ".join(parts) + " WS?"


def _plain(lit: Literal) -> str | None:
    """The text of a literal of text pieces only (no tokens), else None."""
    return lit.text() if all(p[0] == "t" for p in lit.pieces) else None


def _is_string(schema: dict) -> bool:
    """Whether a property schema is a string (its type, or enum/const strings without a type)."""
    kind = schema.get("type")
    if kind == "string":
        return True
    if kind is None:
        values = schema.get("enum") if isinstance(schema.get("enum"), list) else None
        if "const" in schema:
            values = [schema["const"]]
        return bool(values) and all(isinstance(v, str) for v in values)
    return False


def _with_defs(sub, root):
    """A subschema with the $defs and definitions of its root (its $ref point there)."""
    if not isinstance(sub, dict) or not isinstance(root, dict):
        return sub
    extra = {k: root[k] for k in ("$defs", "definitions") if k in root and k not in sub}
    return {**sub, **extra} if extra else sub


JSON_OPTIONS = {"json_allow_general_unicode_escapes": True, "whitespace_pattern": "[ \\n\\t]+"}
"""llguidance's JSON options of XGrammar's JSON grammar: \\u escapes of any character, whitespace without \\r.
llguidance has no \\/ escape (XGrammar takes it); the same strings with / remain."""


def _dump(schema) -> str:
    """A JSON schema as the body of %json, with the JSON options of XGrammar (JSON_OPTIONS)."""
    if schema is True:
        schema = {}
    if isinstance(schema, dict):
        schema = {**schema, "x-guidance": {**JSON_OPTIONS, **schema.get("x-guidance", {})}}
    return json.dumps(schema, ensure_ascii=False)


def _check_schema(schema, where: str) -> None:
    """Refuse a schema with a keyword that the JSON grammar cannot apply (seventy.api.reply_rules)."""
    from .reply_rules import _check_schema as check

    try:
        check(schema)
    except ValueError as e:
        raise ValueError(f"structural_tag {where}: {str(e).removeprefix('response_format json_schema: ')}") from None


def _content(fmt: dict, where: str):
    """The content format of a format."""
    content = fmt.get("content")
    _check(isinstance(content, dict), where, f"{fmt.get('type')} needs content (a format)")
    return content


def _tags(fmt: dict, where: str) -> list:
    """The tags of a format."""
    tags = fmt.get("tags")
    _check(isinstance(tags, list) and tags and all(isinstance(t, dict) for t in tags), where,
           f"{fmt.get('type')} needs tags (a non-empty list of tags)")
    return tags


def _strings(values, where: str) -> tuple[str, ...]:
    """A list of strings, checked."""
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise ValueError(f"structural_tag {where}: must be a list of strings")
    return tuple(values)


def _flag(fmt: dict, name: str, where: str, default: bool = False) -> bool:
    """A true/false field of a format."""
    value = fmt.get(name, default)
    _check(isinstance(value, bool), where, f"{name} must be true or false")
    return value


def to_lark(fmt, specials: dict[str, int] | None = None, token: Callable[[str], int | None] | None = None) -> str:
    """The llguidance grammar of a structural tag's format: Lark text, or an llguidance grammar list (JSON text)
    when the format holds grammar formats (each a sub-grammar). specials: the control tokens of the tokenizer by text;
    token: the id of a token text (None: one-token check skipped, the format is only checked). ValueError for a
    format that is not valid or that the grammar cannot express (module docstring)."""
    c = Compiler(specials or {}, token)
    frag = c.compile(fmt, EMPTY, ())
    start = frag.expr or '""'
    lark = "\n".join(["%llguidance {}", f"start: {start}", *c.rules, f"WS: {WS}"]) + "\n"
    if not c.sides:
        return lark
    return json.dumps({"grammars": [{"lark_grammar": lark}, *c.sides]}, ensure_ascii=False)
