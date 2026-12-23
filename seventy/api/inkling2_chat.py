"""Chat handling of Inkling 2 models (thinkingmachines/Inkling-2-Mini) for the API process.

The checkpoint's chat_template.jinja ends the prompt after the last message and a system message with the thinking
effort ("Thinking effort level: 0.9" by default; the template takes reasoning_effort: none, minimal, low, medium,
high, xhigh, max or a number up to 0.99). It has no generation prompt: the model writes its own messages, each
`<|message_model|>` HEADER `<|content_KIND|>` BODY `<|end_message|>`, then `<|content_model_end_sampling|>` (the
end-of-sequence token):

- KIND thinking: the reasoning; text: the reply;
- KIND invoke_tool_json with the function name as HEADER: a tool call, BODY {"name": NAME, "args": {...}}.

The markers are special tokens of the tokenizer; decoding keeps them (decoding_tokenizer), so the parser sees them.
Setting the effort to none does not always stop the thinking, so the replies always have a reasoning field.
"""

from __future__ import annotations

import json
from pathlib import Path

from .mistral_parsing import argument_problems, tool_properties
from .parsing import Delta, ToolCall

MESSAGE_MODEL = "<|message_model|>"
END_MESSAGE = "<|end_message|>"
KINDS = {"<|content_thinking|>": "thinking", "<|content_text|>": "text", "<|content_invoke_tool_json|>": "tool",
         "<|content_invoke_tool_text|>": "tool_text", "<|content_xml|>": "xml"}
MARKERS = ("<|message_user|>", "<|message_model|>", "<|message_system|>", "<|message_tool|>", "<|content_text|>",
           "<|content_image|>", "<|content_thinking|>", "<|end_message|>", "<|content_tool_error|>", "<|content_xml|>",
           "<|content_invoke_tool_json|>", "<|content_invoke_tool_text|>")
"""Special tokens of the tokenizer that the reply parser must see: plain added tokens for decoding."""
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
HEADER_CHARS = 256
"""Most characters of a message header (a function name) before the parser gives the text up as plain content."""


def decoding_tokenizer(tokenizer_file: str | Path):
    """The tokenizer for decoding replies: MARKERS are plain added tokens, so decoding without special tokens keeps
    them; the end-of-sequence token and the unused tokens stay special."""
    from tokenizers import Tokenizer

    raw = json.loads(Path(tokenizer_file).read_text())
    for token in raw.get("added_tokens", []):
        if token.get("content") in MARKERS:
            token["special"] = False
    return Tokenizer.from_str(json.dumps(raw))


def template_options(kwargs: dict) -> dict:
    """The chat template options of a request: reasoning_effort as given (the template checks it); with
    enable_thinking false and no reasoning_effort, the effort "none"."""
    out = {k: v for k, v in kwargs.items() if k != "enable_thinking"}
    if kwargs.get("enable_thinking") is False and out.get("reasoning_effort") is None:
        out["reasoning_effort"] = "none"
    effort = out.get("reasoning_effort")
    if isinstance(effort, str) and effort.strip() not in EFFORTS:
        raise ValueError(f"reasoning_effort {effort!r} is not supported by this model; it takes {', '.join(EFFORTS)} "
                         f"or a number from 0 to 0.99")
    return out


def _hold(text: str, markers) -> int:
    """Length of the end of text that could be the start of one of the markers (held back until it is known)."""
    best = 0
    for marker in markers:
        for n in range(min(len(marker) - 1, len(text)), best, -1):
            if marker.startswith(text[-n:]):
                best = n
                break
    return best


def parse_call(name: str, body: str) -> ToolCall | None:
    """The tool call of a tool message ({"name": ..., "args": {...}}), or None when the body is not one."""
    try:
        value = json.loads(body)
    except json.JSONDecodeError:
        return None
    if not isinstance(value, dict) or not isinstance(value.get("args", {}), dict):
        return None
    called = value.get("name") or name.strip()
    if not isinstance(called, str) or not called:
        return None
    return ToolCall(name=called, arguments=json.dumps(value.get("args", {}), ensure_ascii=False))


class Inkling2Parser:
    """Splits a streaming reply into reasoning, content and tool calls (module docstring); the interface of
    seventy.api.parsing.OutputParser. Text outside the model's messages is content."""

    def __init__(self, reasoning: bool = True, tools: list[dict] | None = None):
        self.buffer = ""
        self.state = "outside"
        self.kind = ""
        self.header = ""
        self.calls: list[ToolCall] = []
        self.properties = tool_properties(tools)

    def _end_message(self, d: Delta, body: str) -> None:
        if self.kind == "tool":
            call = parse_call(self.header, body)
            if call is not None:
                call.error = argument_problems(call.arguments, self.properties.get(call.name, {}))
                d.tool_calls.append(call)
                self.calls.append(call)
                return
        if self.kind in ("tool", "tool_text"):
            d.content += body
        self.state = "outside"

    def feed(self, text: str, final: bool = False) -> Delta:
        """The reasoning, content and tool calls of the new text (final: the reply ended)."""
        self.buffer += text
        d = Delta()
        while self.buffer:
            if self.state == "outside":
                i = self.buffer.find(MESSAGE_MODEL)
                if i < 0:
                    keep = 0 if final else _hold(self.buffer, (MESSAGE_MODEL,))
                    d.content += self.buffer[: len(self.buffer) - keep]
                    self.buffer = self.buffer[len(self.buffer) - keep :]
                    break
                d.content += self.buffer[:i]
                self.buffer = self.buffer[i + len(MESSAGE_MODEL) :]
                self.state, self.header = "header", ""
            elif self.state == "header":
                found = [(self.buffer.find(m), m) for m in KINDS if self.buffer.find(m) >= 0]
                if not found:
                    if final or len(self.buffer) > HEADER_CHARS:
                        d.content += self.buffer
                        self.buffer, self.state = "", "outside"
                    break
                i, marker = min(found)
                self.header, self.kind = self.buffer[:i], KINDS[marker]
                self.buffer = self.buffer[i + len(marker) :]
                self.state = "body"
            else:
                i = self.buffer.find(END_MESSAGE)
                streaming = self.kind in ("thinking", "text", "xml")
                if i < 0:
                    if streaming:
                        keep = 0 if final else _hold(self.buffer, (END_MESSAGE,))
                        self._stream(d, self.buffer[: len(self.buffer) - keep])
                        self.buffer = self.buffer[len(self.buffer) - keep :]
                    elif final:
                        self._end_message(d, self.buffer)
                        self.buffer = ""
                    break
                body = self.buffer[:i]
                self.buffer = self.buffer[i + len(END_MESSAGE) :]
                if streaming:
                    self._stream(d, body)
                else:
                    self._end_message(d, body)
                self.state = "outside"
        return d

    def _stream(self, d: Delta, text: str) -> None:
        if self.kind == "thinking":
            d.reasoning += text
        else:
            d.content += text


def prompt_encoder(model_path: Path, vision=None, image_token: int | None = None):
    """(the decoding tokenizer, prompt, images) of a checkpoint folder: the chat template, tokenized with the
    checkpoint's tokenizer.

    prompt(messages, tools, kwargs, has_media) -> (ids, thinking) for text. images(messages, tools, kwargs, urls,
    max_pixels) -> (ids, thinking, seventy.multimodal.PromptImages) for a request with images, or None without
    vision (config.VisionConfig) and image_token: the images are fetched and decoded (transparency over the
    checkerboard), scaled down only above the limits (seventy.multimodal.InklingSettings: the longest side
    vision.max_image_size, max_pixels), and the template's image token of each image becomes one token per
    40 x 40 pixel tile."""
    from tokenizers import Tokenizer

    from .. import multimodal
    from .chat import ChatTemplate, take_prompt_options
    from .prefix_tokens import PrefixTokenizer

    tokenizer_file = Path(model_path) / "tokenizer.json"
    encoding = Tokenizer.from_file(str(tokenizer_file))
    template = ChatTemplate(model_path)
    prompt_tokens = PrefixTokenizer(encoding, marker=END_MESSAGE)

    def prompt(messages, tools, kwargs, has_media):
        if has_media:
            raise ValueError("this model does not take images")
        gen, cont = take_prompt_options(kwargs)
        text = template.render(messages, tools=tools, add_generation_prompt=gen, continue_final_message=cont,
                               **template_options(kwargs))
        return prompt_tokens.encode(text), True

    def images(messages, tools, kwargs, urls, max_pixels):
        merge = vision.spatial_merge_size
        settings = multimodal.InklingSettings(vision.patch_size * merge, vision.max_image_size, max_pixels)
        loaded = [multimodal.prepare_inkling_image(multimodal.decode_image(multimodal.fetch(url), "checkerboard"),
                                                   settings, merge) for url in urls]
        gen, cont = take_prompt_options(kwargs)
        text = template.render(messages, tools=tools, add_generation_prompt=gen, continue_final_message=cont,
                               **template_options(kwargs))
        ids, info = multimodal.expand_plain(prompt_tokens.encode(text), loaded, image_token, merge)
        return ids, True, info

    with_images = images if vision is not None and image_token is not None else None
    return decoding_tokenizer(tokenizer_file), prompt, with_images
