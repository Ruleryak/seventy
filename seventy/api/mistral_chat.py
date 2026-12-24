"""The Mistral chat encoding: an OpenAI chat request as the token ids that Mistral models of Tekken tokenizer versions
v13 and v15 (Mistral 5 Nano) were trained on, without a template.

A port of the request encoding of mistral_common 2.0.0rc1 (Apache-2.0, Copyright Mistral AI): the OpenAI conversion
(protocol/instruct/messages.py, request.py, tool_calls.py), the normalizer (protocol/instruct/normalize.py,
InstructRequestNormalizerV13 and V15), the image token grid (tokens/tokenizers/image.py) and the instruct tokenizer
(tokens/tokenizers/instruct.py, InstructTokenizerV13 and V15). Message text is always tokenized as plain text, so
text never becomes a control token.

The encoding:

    <s>[SYSTEM_PROMPT]system[/SYSTEM_PROMPT]
    [AVAILABLE_TOOLS][{"type": "function", "function": {...}}][/AVAILABLE_TOOLS]
    [MODEL_SETTINGS]{"json_schema": ..., "reasoning_effort": "high"}[/MODEL_SETTINGS][INST]user[/INST]
    [THINK]reasoning[/THINK]reply[TOOL_CALLS]name[ARGS]{"arg": 1}</s>[TOOL_RESULTS]result[/TOOL_RESULTS] ...

The tools and the model settings (v15) come before the first user message. A system message stays where it is.
Consecutive user messages (and assistant messages) become one, their texts joined by a blank line. Tool results
follow the order of the calls of the assistant turns before them. The prompt ends after the last message: the model
opens its reply itself.

The request rules of mistral_common's serving validation apply: the last message is a user or tool message, or an
assistant message that the request continues (continue_final_message, or the message's prefix); every assistant
message has content or tool calls; each tool call has an id of 9 letters and digits (the ids that the reply parser
gives), and the tool results that follow an assistant message answer its calls, each once. One difference,
documented in the README: the OpenAI reasoning_effort values that the model does not take select the nearest
level it takes (EFFORT_ALIASES).
"""

from __future__ import annotations

import json
import re
import threading
from collections import OrderedDict

from .prefix_tokens import LONG_TEXT
from .tekken import Tekken, cut_points

EFFORT_ALIASES = {"none": "low", "minimal": "low", "medium": "high", "xhigh": "max"}
"""OpenAI reasoning_effort values and the model's level that each takes when the model does not have it."""
CALL_ID = re.compile(r"[a-zA-Z0-9]{9}")
"""The form of a tool call id that mistral_common's serving validation takes (and that the reply parser gives)."""
OBJECT_OR_ARRAY = {"anyOf": [{"type": "object"}, {"type": "array"}]}
"""The JSON schema of the json_object response format (mistral_common's _JSON_OBJECT_OR_ARRAY_SCHEMA)."""
CACHE_MIN_CHARS = 2048
CACHE_MAX_CHARS = 64 << 20


class SegmentCache:
    """The token ids of recent long texts (a conversation sends its earlier messages again with every turn). Keeps up
    to CACHE_MAX_CHARS characters of texts of CACHE_MIN_CHARS or more. Safe to call from several threads."""

    def __init__(self, tok: Tekken, max_chars: int = CACHE_MAX_CHARS):
        self.tok = tok
        self.max_chars = max_chars
        self.chars = 0
        self.entries: OrderedDict[str, list[int]] = OrderedDict()
        self.lock = threading.Lock()
        self.hits = 0

    def ids(self, text: str) -> list[int]:
        """tok.ids(text), from the cache when the text came before."""
        return self.many([text])[0]

    def many(self, texts: list[str]) -> list[list[int]]:
        """The token ids of each text. The texts that the cache does not hold encode together: their parts (long
        texts cut at tekken.SAFE_CUT points) go through one encode_batch, which runs in parallel and releases the
        GIL."""
        out: list[list[int] | None] = [None] * len(texts)
        with self.lock:
            for i, text in enumerate(texts):
                found = self.entries.get(text) if len(text) >= CACHE_MIN_CHARS else None
                if found is not None:
                    self.entries.move_to_end(text)
                    self.hits += 1
                    out[i] = found
        missing = [i for i, ids in enumerate(out) if ids is None]
        if sum(len(texts[i]) for i in missing) < LONG_TEXT:
            for i in missing:
                out[i] = self.tok.ids(texts[i])
        else:
            pieces = [(i, part) for i in missing for part in cut_points(texts[i])]
            encoded = self.tok.bpe.encode_batch([part for _, part in pieces], add_special_tokens=False)
            for i in missing:
                out[i] = []
            for (i, _), enc in zip(pieces, encoded, strict=True):
                out[i].extend(enc.ids)
        with self.lock:
            for i in missing:
                text = texts[i]
                if len(text) >= CACHE_MIN_CHARS and text not in self.entries:
                    self.entries[text] = out[i]
                    self.chars += len(text)
            while self.chars > self.max_chars and self.entries:
                old, _ = self.entries.popitem(last=False)
                self.chars -= len(old)
        return out


def _parts(content, role: str) -> str | list[tuple] | None:
    """The content of an OpenAI message as a string or a list of parts: ("text", text), ("image", url) and
    ("think", text, closed)."""
    if content is None or isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ValueError(f"{role} message content must be a string or a list of parts")
    out = []
    for part in content:
        if not isinstance(part, dict) or "type" not in part:
            raise ValueError(f"a {role} content part must be an object with a type")
        kind = part["type"]
        if kind == "text":
            if not isinstance(part.get("text"), str):
                raise ValueError("a text part needs its text")
            out.append(("text", part["text"]))
        elif kind in ("image_url", "image"):
            url = part.get("image_url")
            out.append(("image", url.get("url") if isinstance(url, dict) else url))
        elif kind == "thinking":
            out.append(("think", str(part.get("thinking", "")), bool(part.get("closed", True))))
        else:
            raise ValueError(f"content parts of type {kind!r} are not supported")
    return out


def _check_parts(content, role: str, allowed: tuple[str, ...]) -> None:
    for part in content if isinstance(content, list) else ():
        if part[0] not in allowed:
            what = {"image": "images", "think": "thinking parts"}.get(part[0], part[0])
            raise ValueError(f"{role} messages cannot hold {what}")


def aggregate(contents: list, msg_join: str = "\n\n", chunk_join: str = "") -> str | list[tuple]:
    """Contents of several messages as one: text parts join (chunk_join within a message, msg_join between
    messages); a string when only text remains (mistral_common _aggregate_content_chunks_impl)."""
    out: list[tuple] = []
    texts: list[str] = []

    def flush():
        if texts:
            out.append(("text", "".join(texts)))
            texts.clear()

    for content in contents:
        new_message = bool(texts)
        if not content:
            continue
        if isinstance(content, str):
            texts.append((msg_join if new_message else "") + content)
            continue
        for part in content:
            if part[0] != "text":
                flush()
                out.append(part)
                continue
            if not part[1]:
                continue
            texts.append(("" if not texts else msg_join if new_message else chunk_join) + part[1])
            new_message = False
    if not out:
        return "".join(texts)
    flush()
    return out


def _json_text(value: str | None) -> str:
    """Tool-call arguments as mistral_common normalizes them: JSON text in the form of json.dumps, {} when empty,
    else unchanged."""
    if not value:
        return "{}"
    try:
        return json.dumps(json.loads(value), ensure_ascii=False)
    except (ValueError, RecursionError):
        return value


def _call(call) -> dict:
    if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
        raise ValueError("a tool call must be an object with a function")
    fn = call["function"]
    if not isinstance(fn.get("name"), str):
        raise ValueError("a tool call needs a function name")
    args = fn.get("arguments")
    if isinstance(args, dict):
        args = json.dumps(args)
    elif args is not None and not isinstance(args, str):
        raise ValueError(f"tool call {fn['name']!r}: the arguments must be JSON text or an object")
    return {"id": str(call.get("id") or "null"), "name": fn["name"], "arguments": _json_text(args)}


def openai_tools(tools) -> list[dict]:
    """OpenAI tools as mistral_common dumps them: {"type": "function", "function": {"name", "description",
    "parameters"}}, with "" and {} for a missing description and parameters."""
    out = []
    for tool in tools or []:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            raise ValueError("a tool must be an object with a function that has a name")
        if tool.get("type", "function") != "function":
            raise ValueError(f"tools of type {tool.get('type')!r} are not supported")
        params = fn.get("parameters")
        if params is not None and not isinstance(params, dict):
            raise ValueError(f"tool {fn['name']!r}: parameters must be a JSON schema object")
        out.append({"type": "function", "function": {"name": fn["name"], "description": fn.get("description") or "",
                                                     "parameters": params or {}}})
    return out


class Encoder:
    """OpenAI chat requests as token ids for one Tekken tokenizer (module docstring)."""

    def __init__(self, tok: Tekken):
        if tok.version not in ("v13", "v15"):
            raise ValueError(f"Mistral tokenizer version {tok.version!r} is not supported (v13 and v15 are)")
        self.tok = tok
        self.cache = SegmentCache(tok)
        sp = tok.special
        self.bos, self.eos = sp("<s>"), sp("</s>")
        self.inst, self.inst_end = sp("[INST]"), sp("[/INST]")
        self.tools_start, self.tools_end = sp("[AVAILABLE_TOOLS]"), sp("[/AVAILABLE_TOOLS]")
        self.results, self.results_end = sp("[TOOL_RESULTS]"), sp("[/TOOL_RESULTS]")
        self.calls, self.args = sp("[TOOL_CALLS]"), sp("[ARGS]")
        self.system, self.system_end = sp("[SYSTEM_PROMPT]"), sp("[/SYSTEM_PROMPT]")
        self.think, self.think_end = sp("[THINK]"), sp("[/THINK]")
        self.img, self.img_break, self.img_end = sp("[IMG]"), sp("[IMG_BREAK]"), sp("[IMG_END]")
        settings = (tok.model_settings or {}) if tok.version == "v15" else {}
        if tok.version == "v15":
            self.settings_start, self.settings_end = sp("[MODEL_SETTINGS]"), sp("[/MODEL_SETTINGS]")
        effort = settings.get("reasoning_effort") or {}
        self.efforts: tuple[str, ...] = tuple(effort.get("values") or ())
        self.default_effort: str | None = effort.get("default")
        self.json_schema = settings.get("json_schema") is not None
        image = tok.image or {}
        self.patch = int(image.get("image_patch_size", 0)) * int(image.get("spatial_merge_size", 1))
        self.max_image = int(image.get("max_image_size", 0))

    def effort(self, value: str | None) -> str | None:
        """The reasoning effort that a request's reasoning_effort selects (None: the model has no levels)."""
        if not self.efforts:
            if value is not None:
                raise ValueError("this model does not take reasoning_effort")
            return None
        if value is None:
            return self.default_effort
        if not isinstance(value, str):
            raise ValueError(f"reasoning_effort must be one of {', '.join(self.efforts)}")
        level = value if value in self.efforts else EFFORT_ALIASES.get(value)
        if level not in self.efforts:
            raise ValueError(f"reasoning_effort {value!r} is not supported; this model takes "
                             f"{', '.join(self.efforts)}")
        return level

    def schema(self, response_format) -> dict | None:
        """The JSON schema that a response_format puts in the model settings (None for text)."""
        if response_format is None:
            return None
        if not isinstance(response_format, dict):
            raise ValueError("response_format must be an object")
        kind = response_format.get("type", "text")
        if kind == "text":
            return None
        if kind == "json_object":
            return OBJECT_OR_ARRAY
        if kind == "json_schema":
            spec = response_format.get("json_schema")
            schema = spec.get("schema") if isinstance(spec, dict) else None
            if not isinstance(schema, dict):
                raise ValueError("response_format json_schema needs a schema")
            return schema
        raise ValueError(f"response_format type {kind!r} is not supported")

    def image_ids(self, width: int, height: int) -> list[int]:
        """The tokens of an image of width x height pixels: rows of [IMG] tokens (one per patch block of the image
        scaled into max_image_size), each row ended by [IMG_BREAK], the last by [IMG_END]."""
        if not self.patch:
            raise ValueError("this tokenizer has no image settings")
        ratio = max(height / self.max_image, width / self.max_image)
        if ratio > 1:
            width, height = max(round(width / ratio), 1), max(round(height / ratio), 1)
        cols, rows = (width - 1) // self.patch + 1, (height - 1) // self.patch + 1
        ids = ([self.img] * cols + [self.img_break]) * rows
        ids[-1] = self.img_end
        return ids

    def _convert(self, messages: list[dict], image_sizes: list[tuple[int, int]] | None = None) -> list[dict]:
        """OpenAI messages as role, content (string or parts), calls, call_id and prefix. Each image part takes the
        next of image_sizes: ("image", (width, height)), or ("image", None) without sizes."""
        if not isinstance(messages, list):
            raise ValueError("messages must be a list")
        sizes = list(image_sizes or [])
        out = []
        for m in messages:
            if not isinstance(m, dict):
                raise ValueError("a message must be an object")
            role = m.get("role")
            if role == "developer":
                role = "system"
            if role not in ("system", "user", "assistant", "tool"):
                raise ValueError(f"unsupported message role {role!r}; supported: system, user, assistant, tool")
            if role != "assistant" and "content" not in m:
                raise ValueError(f"{role} messages need content")
            content = _parts(m.get("content"), role)
            if isinstance(content, list):
                content = [("image", sizes.pop(0) if sizes else None) if p[0] == "image" else p for p in content]
            msg = {"role": role, "content": content}
            if role == "assistant":
                thinking = m.get("reasoning_content")
                if m.get("reasoning") is not None:
                    if thinking is not None and thinking != m["reasoning"]:
                        raise ValueError("reasoning_content and reasoning must be equal")
                    thinking = m["reasoning"]
                if thinking:
                    if not isinstance(thinking, str):
                        raise ValueError("the reasoning of an assistant message must be a string")
                    if isinstance(content, list) and any(p[0] == "think" for p in content):
                        raise ValueError("an assistant message cannot have both thinking parts and reasoning")
                    head = ("think", thinking, True)
                    content = [head] if content is None else [head, ("text", content)] \
                        if isinstance(content, str) else [head, *content]
                    msg["content"] = content
                calls = m.get("tool_calls")
                if calls is not None and not isinstance(calls, list):
                    raise ValueError("tool_calls must be a list")
                msg["calls"] = [_call(c) for c in calls] if calls else []
                msg["prefix"] = bool(m.get("prefix"))
                _check_parts(content, role, ("text", "think"))
            elif role == "tool":
                msg["call_id"] = str(m.get("tool_call_id") or "null")
                _check_parts(content, role, ("text", "image") if self.tok.version == "v15" else ("text",))
            elif role == "system":
                _check_parts(content, role, ("text",))
            else:
                _check_parts(content, role, ("text", "image"))
            out.append(msg)
        if sizes:
            raise ValueError("more image sizes than images")
        return out

    def normalize(self, messages: list[dict]) -> list[dict]:
        """Consecutive messages of one role as mistral_common's normalizer joins them, tool results in the order of
        their calls."""
        out: list[dict] = []
        latest_calls: list[str] = []
        i = 0
        while i < len(messages):
            j = i
            while j < len(messages) and messages[j]["role"] == messages[i]["role"]:
                j += 1
            group, role = messages[i:j], messages[i]["role"]
            if role == "user":
                out.append({"role": "user", "content": aggregate([m["content"] for m in group])})
            elif role == "assistant":
                calls = [c for m in group for c in m["calls"]]
                out.append({"role": "assistant", "content": aggregate([m["content"] for m in group]),
                            "calls": calls, "prefix": False})
                latest_calls.extend(c["id"] for c in calls)
            elif role == "system":
                out.extend({"role": "system", "content": aggregate([m["content"]])} for m in group)
            else:
                join = "" if self.tok.version == "v15" else "\n\n"
                results = [{"role": "tool", "content": aggregate([m["content"]], chunk_join=join),
                            "call_id": m["call_id"]} for m in group]
                order = {cid: k for k, cid in enumerate(latest_calls)}
                last = {r["call_id"]: k for k, r in enumerate(results)}
                results.sort(key=lambda r: (order.get(r["call_id"], float("inf")), last[r["call_id"]]))
                out.extend(results)
                latest_calls.clear()
            i = j
        return out

    @staticmethod
    def check_calls(messages: list[dict], continue_final: bool) -> None:
        """The rules of mistral_common's serving validation (MistralRequestValidatorV13) on the converted messages:
        assistant messages have content or tool calls; tool calls have ids of 9 letters and digits (CALL_ID),
        distinct within a message; the tool results after an assistant message answer its calls, each once and all of
        them; only the last message may be an assistant message with prefix, and the last message is a user or tool
        message unless the request continues it (continue_final_message, or prefix)."""
        expected: set[str] = set()
        observed: set[str] = set()
        for k, m in enumerate(messages):
            if m["role"] == "assistant":
                if not m["content"] and not m["calls"]:
                    raise ValueError("an assistant message needs content or tool calls")
                if m["prefix"] and k != len(messages) - 1:
                    raise ValueError("only the last message can be an assistant message with prefix")
                if len(observed) != len(expected):
                    raise ValueError("the tool results do not answer every tool call of the assistant message "
                                     "before them")
                expected, observed = set(), set()
                for call in m["calls"]:
                    if not CALL_ID.fullmatch(call["id"]):
                        raise ValueError(f"tool call {call['name']!r}: the id {call['id']!r} is not 9 letters and "
                                         f"digits")
                    if call["id"] in expected:
                        raise ValueError(f"tool call id {call['id']!r} is used twice in one assistant message")
                    expected.add(call["id"])
            elif m["role"] == "tool":
                if m["call_id"] in observed:
                    raise ValueError(f"tool call id {m['call_id']!r} has two tool results")
                if m["call_id"] not in expected:
                    raise ValueError(f"tool result for call id {m['call_id']!r}: the assistant message before it made "
                                     f"no call with that id")
                observed.add(m["call_id"])
        if len(observed) != len(expected):
            raise ValueError("the tool results do not answer every tool call of the assistant message before them")
        last = messages[-1] if messages else None
        if last is not None and last["role"] == "assistant" and not (continue_final or last["prefix"]):
            raise ValueError("the last message is an assistant message: set continue_final_message (or the "
                             "message's prefix) to continue it")
        if continue_final and (last is None or last["role"] != "assistant" or last["prefix"]):
            raise ValueError("continue_final_message needs a last assistant message without prefix")

    @staticmethod
    def validate(messages: list[dict]) -> None:
        """The structure rules of mistral_common's request validation (message order, first and last roles)."""
        if not messages:
            raise ValueError("messages must be a non-empty list")
        if messages[0]["role"] == "tool" or (len(messages) == 1 and messages[0]["role"] == "assistant"):
            raise ValueError("the conversation must start with a user message or a system message")
        follow = {"system": ("user", "assistant", "system"), "user": ("assistant", "system", "user"),
                  "assistant": ("assistant", "user", "tool"), "tool": ("assistant", "tool", "user")}
        for a, b in zip(messages, messages[1:], strict=False):
            if b["role"] not in follow[a["role"]]:
                raise ValueError(f"a {b['role']} message cannot follow a {a['role']} message"
                                 + (": tool results come right after the assistant message that made the calls"
                                    if b["role"] == "tool" else ""))

    @staticmethod
    def _ids(text: str) -> list:
        """A text's place in a token list; encode() puts its token ids there (all texts of a request at once)."""
        return [text] if text else []

    def _resolve(self, items: list) -> list[int]:
        """The token list with the ids of each text in its place."""
        texts = [x for x in items if isinstance(x, str)]
        encoded = iter(self.cache.many(texts))
        out: list[int] = []
        for x in items:
            if isinstance(x, str):
                out.extend(next(encoded))
            else:
                out.append(x)
        return out

    def _content(self, content, image_first: bool = True) -> list:
        if not content:
            return []
        if isinstance(content, str):
            return self._ids(content)
        parts = list(content)
        if image_first and len(parts) >= 2 and parts[-1][0] == "image" and all(p[0] == "text" for p in parts[:-1]):
            parts = [parts[-1], *parts[:-1]]
        out: list[int] = []
        for part in parts:
            if part[0] == "text":
                out += self._ids(part[1])
            elif part[0] == "think":
                out += [self.think, *self._ids(part[1])] + ([self.think_end] if part[2] else [])
            else:
                if part[1] is None:
                    raise ValueError("the image sizes are not known")
                out += self.image_ids(*part[1])
        return out

    def encode(self, messages: list[dict], tools=None, *, reasoning_effort: str | None = None,
               response_format=None, image_sizes: list[tuple[int, int]] | None = None,
               continue_final_message: bool = False) -> list[int]:
        """The token ids of a chat request. image_sizes: (width, height) of each image of the messages, in order.
        A final assistant message, which the request must continue (continue_final_message or prefix, check_calls),
        is continued (no </s>, its trailing spaces removed)."""
        converted = self._convert(messages, image_sizes)
        msgs = self.normalize(converted)
        self.validate(msgs)
        self.check_calls(converted, bool(continue_final_message))
        if msgs[-1]["role"] == "assistant":
            msgs[-1]["prefix"] = True
        tool_list = openai_tools(tools)
        settings = {}
        if self.tok.version == "v15":
            schema = self.schema(response_format) if self.json_schema else None
            effort = self.effort(reasoning_effort)
            if schema is not None:
                settings["json_schema"] = schema
            if effort is not None:
                settings["reasoning_effort"] = effort
        elif reasoning_effort is not None:
            raise ValueError("this model does not take reasoning_effort")
        first_user = next((k for k, m in enumerate(msgs) if m["role"] == "user"), -1)
        ids = [self.bos]
        for k, m in enumerate(msgs):
            role, content = m["role"], m["content"]
            if role == "system":
                ids += [self.system, *self._content(content), self.system_end]
            elif role == "user":
                if k == first_user:
                    if tool_list:
                        ids += [self.tools_start, *self._ids(json.dumps(tool_list, ensure_ascii=False)),
                                self.tools_end]
                    if settings:
                        ids += [self.settings_start, *self._ids(json.dumps(settings, ensure_ascii=False)),
                                self.settings_end]
                ids += [self.inst, *self._content(content), self.inst_end]
            elif role == "tool":
                ids += [self.results, *self._content(content), self.results_end]
            else:
                if isinstance(content, str) and content:
                    ids += self._ids(content.rstrip(" ") if m["prefix"] else content)
                else:
                    ids += self._content(content)
                for call in m["calls"]:
                    try:
                        args = json.loads(call["arguments"])
                    except (ValueError, RecursionError):
                        args = call["arguments"]
                    ids += [self.calls, *self._ids(call["name"]), self.args,
                            *self._ids(json.dumps(args, ensure_ascii=False))]
                if not m["prefix"]:
                    ids.append(self.eos)
        return self._resolve(ids)


def effort_option(options: dict) -> str | None:
    """The reasoning_effort of a request's chat options; enable_thinking false selects "none" (a model without it takes
    its lowest level, EFFORT_ALIASES)."""
    if options.get("reasoning_effort") is not None:
        return options["reasoning_effort"]
    return "none" if options.get("enable_thinking") is False else None


def continued(options: dict) -> bool:
    """continue_final_message of a request's chat options. add_generation_prompt does not change the prompt (the
    encoding ends after the last message and the model opens its reply, as mistral_common's transformers tokenizer);
    true with continue_final_message is refused (ValueError)."""
    from .chat import take_prompt_options

    return take_prompt_options(dict(options))[1]


def chat_setup(model_path, cfg=None):
    """The API process's chat handling of a Mistral checkpoint folder (families.ChatSetup): the Tekken tokenizer of
    its tekken.json, this encoding, the reply parser of seventy.api.mistral_parsing, and the thinking budget's
    closing tokens (THINKING_CLOSE, then [/THINK]). The reply continues the reasoning when the last [THINK] or
    [/THINK] of the prompt after its last user message or tool results is [THINK] (a continued open thinking part).
    A model with more token rows than tekken.json has tokens is refused: the ids past the vocabulary would have no
    text."""
    from pathlib import Path

    from ..families import ChatSetup
    from .mistral_parsing import MistralParser
    from .server import THINKING_CLOSE

    tok = Tekken(Path(model_path) / "tekken.json")
    rows = getattr(getattr(cfg, "text", None), "vocab_size", None)
    if rows is not None and rows > tok.vocab_size:
        raise ValueError(f"the model has {rows} token rows and its tekken.json {tok.vocab_size} tokens: the ids past "
                         f"the vocabulary have no text")
    encoder = Encoder(tok)

    vision = getattr(cfg, "vision", None)

    def prompt(messages, tools, options, has_media):
        if has_media:
            raise ValueError("this model does not take images")
        return encoder.encode(messages, tools, reasoning_effort=effort_option(options),
                              response_format=options.get("response_format"),
                              continue_final_message=continued(options)), True

    def images(messages, tools, options, urls, max_pixels):
        from .. import multimodal

        settings = multimodal.PixtralSettings(vision.patch_size, vision.spatial_merge_size, vision.max_image_size,
                                              max_pixels)
        loaded = [multimodal.prepare_pixtral_image(multimodal.decode_image(multimodal.fetch(url)), settings)
                  for url in urls]
        sizes = [(img.pixels.shape[1], img.pixels.shape[0]) for img in loaded]
        ids = encoder.encode(messages, tools, reasoning_effort=effort_option(options),
                             response_format=options.get("response_format"), image_sizes=sizes,
                             continue_final_message=continued(options))
        return ids, True, multimodal.pixtral_spans(ids, loaded, encoder.img, encoder.img_break,
                                                   vision.spatial_merge_size)

    def close_with(text: str) -> tuple[tuple[int, ...], int]:
        return tuple(tok.ids(text)) + (encoder.think_end,), encoder.think_end

    def continues_reasoning(ids: list[int]) -> bool:
        for t in reversed(ids):
            if t in (encoder.think, encoder.think_end, encoder.inst_end, encoder.results_end):
                return t == encoder.think
        return False

    return ChatSetup(tokenizer=tok, prompt=prompt,
                     parser=lambda inside, tools: MistralParser(tools=tools, marks=True, inside=inside),
                     closing=close_with(THINKING_CLOSE), close_with=close_with,
                     images=images if vision is not None and encoder.patch else None,
                     reply_tokenizer=tok.marked(), reply_format="mistral",
                     prompt_options=frozenset({"add_generation_prompt", "continue_final_message"}),
                     continues_reasoning=continues_reasoning)
