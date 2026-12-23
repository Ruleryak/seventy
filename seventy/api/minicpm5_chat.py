"""The chat handling of MiniCPM5 models: the chat template of the checkpoint (it starts with the bos_token), the Qwen3
reasoning rule (a prompt that ends with "<think>\\n" has thinking on, and the reply's reasoning ends at "</think>"),
and MiniCPM5's tool calls (for a template that writes them; else the format of seventy.api.parsing):

    <function name="NAME"><param name="ARG">VALUE</param>...</function>

A value that holds "<", "&" or a line break is in a CDATA block (<![CDATA[...]]>). Values of string parameters stay
text; others are parsed as JSON when the tool's schema says they are not strings (or when no schema is known and the
value is valid JSON). Calls follow each other, with a line break between them.

The format is the one of the model's chat template and of llama.cpp's parser (MIT), common/parsers/minicpm5.cpp."""

from __future__ import annotations

import json
import re
from pathlib import Path

from .parsing import OutputParser, ToolCall, convert

THINK_OPEN = "<think>\n"
"""The end of a prompt whose reply starts with reasoning (thinking on)."""
CDATA_OPEN = "<![CDATA["
CDATA_CLOSE = "]]>"
_NAME = re.compile(r'\s*name="([^"]*)"\s*>', re.S)
_PARAM_OPEN = re.compile(r'<param name="([^"]*)">')


class MiniCPM5OutputParser(OutputParser):
    """The reply parser of MiniCPM5 (module docstring)."""

    call_start = "<function"
    call_end = "</function>"

    def call_end_index(self, text: str) -> int:
        """The index of the first "</function>" outside CDATA blocks, or -1 (also while a CDATA block is open)."""
        pos = 0
        while True:
            end = text.find(self.call_end, pos)
            cdata = text.find(CDATA_OPEN, pos)
            if cdata < 0 or (0 <= end < cdata):
                return end
            close = text.find(CDATA_CLOSE, cdata + len(CDATA_OPEN))
            if close < 0:
                return -1
            pos = close + len(CDATA_CLOSE)

    def parse_call(self, block: str) -> ToolCall | None:
        """The call of the text after "<function" and before "</function>": its name and its parameters."""
        m = _NAME.match(block)
        if not m:
            return None
        name = m.group(1).strip()
        props = self.schemas.get(name, {})
        args, pos, problems = {}, m.end(), []
        while True:
            p = _PARAM_OPEN.search(block, pos)
            if not p:
                break
            key, start = p.group(1).strip(), p.end()
            if block.startswith(CDATA_OPEN, start):
                close = block.find(CDATA_CLOSE, start + len(CDATA_OPEN))
                if close < 0:
                    return None
                value = block[start + len(CDATA_OPEN) : close]
                end = block.find("</param>", close + len(CDATA_CLOSE))
                if end < 0:
                    return None
            else:
                end = block.find("</param>", start)
                if end < 0:
                    return None
                value = block[start:end]
            args[key], problem = convert(value, props.get(key))
            if problem:
                problems.append(f"parameter {key}: {problem}")
            pos = end + len("</param>")
        return ToolCall(name=name, arguments=json.dumps(args, ensure_ascii=False), error="; ".join(problems))


TEXT_TAGS = ("<function", "</function>", "<param", "</param>", "<think>", "</think>")
"""Tokens that a reply shows as text: the reply parser finds tool calls and reasoning by them. MiniCPM5's tokenizer
marks the tool-call tags special, so a decode without special tokens would drop them."""


def decoding_tokenizer(tokenizer_file: Path):
    """The checkpoint's tokenizer with TEXT_TAGS as plain added tokens (not special), for prompts and replies."""
    from tokenizers import Tokenizer

    raw = json.loads(Path(tokenizer_file).read_text())
    for token in raw.get("added_tokens", []):
        if token.get("content") in TEXT_TAGS:
            token["special"] = False
    return Tokenizer.from_str(json.dumps(raw))


def bos_text(model_path: Path, tokenizer, needed: bool = True) -> str:
    """The bos_token of the checkpoint's tokenizer_config.json (its text), else the token of config.json's
    bos_token_id. A file that is there but cannot be read raises ValueError with the reason. Without either, "" when
    the chat template does not use bos_token (needed False), else ValueError: the prompts would start without the
    model's BOS token."""
    path = Path(model_path)
    bos = None
    tok_config = path / "tokenizer_config.json"
    if tok_config.is_file():
        try:
            bos = json.loads(tok_config.read_text()).get("bos_token")
        except (OSError, ValueError) as e:
            raise ValueError(f"{tok_config} cannot be read: {e}") from None
    if isinstance(bos, dict):
        bos = bos.get("content")
    if isinstance(bos, str) and bos:
        return bos
    token = bos_id = None
    config = path / "config.json"
    if config.is_file():
        try:
            bos_id = json.loads(config.read_text()).get("bos_token_id")
        except (OSError, ValueError) as e:
            raise ValueError(f"{config} cannot be read: {e}") from None
        if isinstance(bos_id, int) and not isinstance(bos_id, bool):
            token = tokenizer.id_to_token(bos_id)
    if token:
        return token
    if needed:
        found = (f"config.json's bos_token_id {bos_id!r} is not a token of tokenizer.json" if bos_id is not None
                 else "no tokenizer_config.json bos_token and no config.json bos_token_id")
        raise ValueError(f"{path} names no BOS token ({found}) and its chat template starts the prompt with "
                         f"bos_token")
    return ""


def chat_setup(model_path: Path):
    """The families.ChatSetup of a MiniCPM5 checkpoint folder."""
    from ..families import ChatSetup
    from .chat import ChatTemplate, take_prompt_options
    from .prefix_tokens import PrefixTokenizer
    from .server import closing_tokens

    tokenizer = decoding_tokenizer(Path(model_path) / "tokenizer.json")
    template = ChatTemplate(model_path)
    prompt_tokens = PrefixTokenizer(tokenizer)
    bos = bos_text(model_path, tokenizer, needed="bos_token" in template.source)

    def prompt(messages, tools, kwargs, has_media):
        if has_media:
            raise ValueError("this model does not take images or videos")
        gen, cont = take_prompt_options(kwargs)
        text = template.render(messages, tools=tools, add_generation_prompt=gen, continue_final_message=cont,
                               **{"bos_token": bos, **kwargs})
        return prompt_tokens.encode(text), gen and text.endswith(THINK_OPEN)

    parser = MiniCPM5OutputParser if '<function name="' in template.source else OutputParser
    return ChatSetup(tokenizer=tokenizer, prompt=prompt,
                     parser=lambda reasoning, tools: parser(reasoning=reasoning, tools=tools),
                     closing=closing_tokens(None, tokenizer),
                     reply_format="minicpm5" if parser is MiniCPM5OutputParser else "qwen",
                     prompt_options=template.prompt_options(),
                     close_with=lambda text: closing_tokens(None, tokenizer, text))
