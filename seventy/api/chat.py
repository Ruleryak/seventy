"""The model's chat template (chat_template.jinja in the checkpoint), rendered the way the model was trained."""

from __future__ import annotations

import json
from pathlib import Path

import jinja2
import jinja2.ext


class TemplateError(ValueError):
    pass


class GenerationBlocks(jinja2.ext.Extension):
    """{% generation %} ... {% endgeneration %} (transformers marks the assistant's tokens for training masks with
    it): rendered as its content."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return jinja2.nodes.Scope(body, lineno=lineno)


def _raise(message: str):
    raise TemplateError(message)


def _tojson(value, indent=None, separators=None, sort_keys=False, ensure_ascii=False):
    return json.dumps(value, indent=indent, separators=separators, sort_keys=sort_keys, ensure_ascii=ensure_ascii)


def template_messages(messages: list[dict]) -> list[dict]:
    """Messages as the chat template takes them. OpenAI clients send the arguments of earlier tool calls as JSON
    text; the template iterates over them as a mapping, so they are parsed (an empty value becomes {}). The reasoning
    of an earlier reply may come as reasoning (vLLM's name) or reasoning_content (the name the templates read). The
    request's own objects are not changed."""
    out = []
    for m in messages:
        if isinstance(m, dict) and m.get("reasoning") is not None and m.get("reasoning_content") is None:
            m = {**m, "reasoning_content": m["reasoning"]}
        calls = m.get("tool_calls") if isinstance(m, dict) else None
        if not isinstance(calls, list) or not calls:
            out.append(m)
            continue
        fixed = []
        for call in calls:
            fn = call.get("function") if isinstance(call, dict) else None
            if not isinstance(fn, dict):
                fixed.append(call)
                continue
            args = fn.get("arguments")
            if isinstance(args, str):
                if args.strip():
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError as e:
                        raise TemplateError(f"tool call {fn.get('name')!r}: the arguments are not valid JSON ({e})")
                else:
                    args = {}
            elif args is None:
                args = {}
            if not isinstance(args, dict):
                raise TemplateError(f"tool call {fn.get('name')!r}: the arguments must be a JSON object")
            fixed.append({**call, "function": {**fn, "arguments": args}})
        out.append({**m, "tool_calls": fixed})
    return out


PROMPT_OPTIONS = ("add_generation_prompt", "continue_final_message", "documents")
"""The request fields that change how a chat prompt ends or what it holds (vLLM and llama.cpp): a ChatSetup lists
those that its model's prompt takes (ChatSetup.prompt_options)."""


def take_prompt_options(kwargs: dict) -> tuple[bool, bool]:
    """(add_generation_prompt, continue_final_message) of a request's template options, taken out of them.
    Both true is refused (TemplateError), as in vLLM."""
    gen = kwargs.pop("add_generation_prompt", None)
    cont = bool(kwargs.pop("continue_final_message", False))
    if cont and gen:
        raise TemplateError("continue_final_message and add_generation_prompt cannot both be true")
    return (not cont) if gen is None else bool(gen), cont


def continued(text: str, messages: list[dict]) -> str:
    """The rendered chat cut after the text of its final message, so that the model continues that message
    (continue_final_message, as transformers' apply_chat_template does: Apache-2.0, Hugging Face)."""
    final = messages[-1].get("content") if messages and isinstance(messages[-1], dict) else None
    if isinstance(final, (list, tuple)):
        texts = [b.get("text") for b in final if isinstance(b, dict) and isinstance(b.get("text"), str)]
        if not texts:
            raise TemplateError("continue_final_message: the final message has no text to continue")
        final = texts[-1]
    if not isinstance(final, str) or not final.strip():
        raise TemplateError("continue_final_message: the final message has no text to continue")
    at = text.rfind(final.strip())
    if at < 0:
        raise TemplateError("continue_final_message: the final message is not in the rendered chat (the chat "
                            "template changes it)")
    if text[at : at + len(final.lstrip())] == final:
        return text[: at + len(final.lstrip())]
    return text[: at + len(final.strip())]


class ChatTemplate:
    def __init__(self, model_path: str | Path):
        path = Path(model_path)
        source = None
        if (path / "chat_template.jinja").is_file():
            source = (path / "chat_template.jinja").read_text()
        elif (path / "tokenizer_config.json").is_file():
            source = json.loads((path / "tokenizer_config.json").read_text()).get("chat_template")
        if not source:
            raise FileNotFoundError(f"no chat template in {path}")
        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True,
                                 extensions=["jinja2.ext.loopcontrols", GenerationBlocks])
        env.filters["tojson"] = _tojson
        env.globals["raise_exception"] = _raise
        self.source = source
        self.template = env.from_string(source)

    @property
    def takes_documents(self) -> bool:
        """Whether the template reads the request's documents (vLLM's documents field, for retrieval)."""
        return "documents" in self.source

    def prompt_options(self) -> frozenset[str]:
        """The PROMPT_OPTIONS that a prompt from this template takes."""
        return frozenset(PROMPT_OPTIONS if self.takes_documents else PROMPT_OPTIONS[:2])

    def render(self, messages: list[dict], tools: list[dict] | None = None, add_generation_prompt: bool = True,
               continue_final_message: bool = False, **kwargs) -> str:
        """The chat text; continue_final_message: cut after the text of the final message (continued)."""
        try:
            text = self.template.render(messages=template_messages(messages), tools=tools or None,
                                        add_generation_prompt=add_generation_prompt, **kwargs)
        except TemplateError:
            raise
        except jinja2.TemplateError as e:
            raise TemplateError(f"the chat template failed: {e}") from e
        return continued(text, messages) if continue_final_message else text
