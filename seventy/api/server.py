"""OpenAI-compatible HTTP API over the engine process."""

from __future__ import annotations

import asyncio
import contextvars
import copy
import functools
import json
import math
import os
import secrets
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from starlette.background import BackgroundTask

from .. import __version__, families, multimodal
from ..config import ENGINE_SAMPLING_KEYS, SAMPLING_KEYS, load_config, model_sampling
from ..engine import constrain
from ..engine.engine import EngineConfig
from ..engine.sampling import SamplingParams
from . import fields, qwen4_chat
from .chat import PROMPT_OPTIONS, TemplateError
from .core import EngineClient
from .detok import IncrementalDecoder, KeptTokens
from .parsing import THINK_END, THINK_START, Delta
from .prefix_tokens import encode_text
from .grammars import ReplyFormat
from .reply_rules import ReplyError, ReplyRules


@dataclass
class ServerConfig:
    engine: EngineConfig
    served_model_name: str
    api_key: str | None = None
    default_chat_template_kwargs: dict = field(default_factory=dict)
    max_tokens_default: int | None = None
    max_image_pixels: int | None = None
    max_images_per_request: int = 20
    max_videos_per_request: int = 1
    sampling: dict = field(default_factory=dict)
    generation_config: str = "auto"


def sampling_settings(model_path: Path, given: dict, source: str = "auto") -> dict:
    """The server's sampling settings: those of a generation_config.json, then the values given at start (None: not
    given). source (vLLM's --generation-config): "auto", the model's file; "vllm", none; else a folder with one."""
    found = {} if source == "vllm" else model_sampling(model_path if source == "auto" else Path(source))
    return {**found, **{k: v for k, v in given.items() if v is not None}}


def lora_request(body: dict, adapters: list[str | None]) -> tuple[tuple[tuple[str, float], ...], str | None]:
    """(the request's LoRA stack ((adapter name, scale), ...), the adapter that its model field names or None) for the
    loaded adapters (adapters[i]: the adapter of id i, in load order: --lora-modules, then POST /v1/load_lora_adapter;
    None for an id whose adapter was unloaded). vLLM's form: a model field that names an adapter applies it at scale 1.
    llama.cpp's form: the lora field, a list of {"id" or "name", "scale"} (a missing scale is 0, as in llama.cpp; [] is
    the default stack, which is empty). An unknown id or name, a name given twice, more than LORA_STACK adapters, or
    both forms in one request are refused (ValueError) with the reason."""
    from ..lora_mix import LORA_STACK

    model = body.get("model")
    named = model if isinstance(model, str) and model in adapters else None
    given = body.get("lora")
    if given is None:
        return (((named, 1.0),) if named else ()), named
    if given and not any(adapters):
        raise ValueError("lora: this server has no LoRA adapters (load one with POST /v1/load_lora_adapter, or start "
                         "it with --lora-modules)")
    if named:
        raise ValueError(f"lora: the model field names the adapter {named} already; send the adapter in one of "
                         "the two fields")
    if not isinstance(given, list) or not all(isinstance(x, dict) for x in given):
        raise ValueError("lora must be a list of objects with an id or a name and a scale")
    loaded = ", ".join(f"{i} = {n}" for i, n in enumerate(adapters) if n is not None) or "none"
    stack: dict[str, float] = {}
    for item in given:
        i, name, scale = item.get("id"), item.get("name"), item.get("scale", 0.0)
        if i is not None and (isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(adapters)
                              or adapters[i] is None):
            raise ValueError(f"lora: no adapter has the id {i!r} (loaded: {loaded})")
        if name is not None and name not in adapters:
            raise ValueError(f"lora: no adapter has the name {name!r} (loaded: {loaded})")
        if i is None and name is None:
            raise ValueError("lora: each item needs an id or a name")
        if i is not None and name is not None and adapters[i] != name:
            raise ValueError(f"lora: the id {i} is the adapter {adapters[i]}, not {name}")
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale):
            raise ValueError("lora: scale must be a number")
        key = adapters[i] if i is not None else name
        if key in stack:
            raise ValueError(f"lora: the adapter {key} is in the list twice")
        stack[key] = float(scale)
    out = tuple((n, w) for n, w in stack.items() if w != 0.0)
    if len(out) > LORA_STACK:
        raise ValueError(f"lora: a request applies at most {LORA_STACK} adapters")
    return out, None


def logit_bias(raw, vocab: int, encode=None) -> tuple[tuple[int, float], ...]:
    """The logit_bias field as (token id, value) pairs. The OpenAI form: an object of token ids (as text or numbers)
    and values from -100 to 100. llama.cpp's forms too (encode: text -> token ids): a list of [token, value] pairs, a
    text in place of a token id (each token of the text takes the value), and false in place of the value (the token
    never comes: -inf)."""
    if not raw:
        return ()
    if isinstance(raw, dict):
        items = list(raw.items())
    elif isinstance(raw, list) and all(isinstance(x, list) and len(x) == 2 for x in raw):
        items = [tuple(x) for x in raw]
    else:
        raise ValueError("logit_bias must be an object of token ids and values, or a list of [token, value] pairs")
    out = []
    for k, v in items:
        if v is False:
            b = float("-inf")
        elif isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"logit_bias: {k!r}: {v!r} is not a number or false")
        else:
            b = float(v)
        if isinstance(k, int) and not isinstance(k, bool):
            tokens = [k]
        elif isinstance(k, str) and k.strip().lstrip("-").isdigit():
            tokens = [int(k)]
        elif isinstance(k, str) and k and encode is not None:
            tokens = encode(k)
        else:
            raise ValueError(f"logit_bias: {k!r} is not a token id")
        for t in tokens:
            if not 0 <= t < vocab:
                raise ValueError(f"logit_bias: token id {t} is not in the vocabulary (0 to {vocab - 1})")
            out.append((t, b))
    return tuple(out)


class IndentLimit:
    """llama.cpp's n_indent: each line after the first line of the text must start with at least n spaces or tabs.
    The text stops before the first other character of the first line that has fewer (an empty line too); text that
    could still be such a line start is held back."""

    def __init__(self, n: int):
        self.n = n
        self.check = False
        self.held = ""
        self.hit = False

    def feed(self, text: str, final: bool = False) -> str:
        if self.hit:
            return ""
        if self.n <= 0:
            return text
        out, self.held = "", self.held + text
        while self.held:
            if not self.check:
                i = self.held.find("\n")
                if i < 0:
                    out, self.held = out + self.held, ""
                    break
                out, self.held, self.check = out + self.held[: i + 1], self.held[i + 1 :], True
                continue
            j = len(self.held) - len(self.held.lstrip(" \t"))
            if j == len(self.held):
                break
            if j < self.n:
                out, self.held, self.hit = out + self.held[:j], "", True
                return out
            self.check = False
        if final:
            out, self.held = out + self.held, ""
        return out


def special_tokens(tokenizer, model_path: Path | None = None) -> tuple[list[int], list[int]]:
    """(the special tokens before, after) a text that the tokenizer adds with add_special_tokens: the start token of
    a tokenizer with bos_id (tekken), else those of the tokenizer's post-processor (encode with and without them),
    without the start (end) tokens when the folder's tokenizer_config.json sets add_bos_token (add_eos_token) false,
    as llama.cpp's converter reads it (MiniCPM5 sets add_bos_token false)."""
    bos = getattr(tokenizer, "bos_id", None)
    if bos is not None:
        return [bos], []
    try:
        plain = tokenizer.encode("a", add_special_tokens=False).ids
        full = tokenizer.encode("a", add_special_tokens=True).ids
    except (AttributeError, TypeError):
        return [], []
    flags = {}
    if model_path is not None and (Path(model_path) / "tokenizer_config.json").is_file():
        try:
            flags = json.loads((Path(model_path) / "tokenizer_config.json").read_text())
        except ValueError:
            flags = {}
    for i in range(len(full) - len(plain) + 1):
        if full[i : i + len(plain)] == plain:
            before, after = full[:i], full[i + len(plain) :]
            return ([] if flags.get("add_bos_token") is False else before,
                    [] if flags.get("add_eos_token") is False else after)
    return [], []


def request_sampling(settings: dict, body: dict) -> dict:
    """The sampling settings of one request: the server's, then the request's own fields."""
    return {**settings, **{k: body[k] for k in SAMPLING_KEYS + ENGINE_SAMPLING_KEYS if body.get(k) is not None}}


THINKING_CLOSE = os.environ.get(
    "SEVENTY_THINKING_CLOSE",
    "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.")
"""The text that the thinking budget puts before the end of the thinking (the stop-thinking text of the Qwen3
technical report, section 4.3)."""


def closing_tokens(encoder, tokenizer, text: str = THINKING_CLOSE) -> tuple[tuple[int, ...], int]:
    """(the tokens that close a reply's thinking: text and the end tag, the end tag's token), or ((), -1) when the
    tokenizer has no end tag token. Qwen4 models end their thinking right after the text (<think>...</think>);
    Qwen3.x models put a line break before the tag."""
    if encoder is not None:
        end = encoder.tok.token_to_id(THINK_END)
        if end is None:
            return (), -1
        ids = encoder.ids([qwen4_chat.Segment(text, False)]) if text else []
        return tuple(ids) + (end,), end
    end = tokenizer.token_to_id(THINK_END)
    if end is None:
        return (), -1
    return tuple(encode_text(tokenizer, text + "\n")) + (end,), end


class SettingsError(ValueError):
    """Sampling settings of the server (the model's generation_config.json and the values given at start) that no
    request can use."""


def settings_params(g: dict, closing: tuple[tuple[int, ...], int], thinking: bool, **own) -> SamplingParams:
    """The SamplingParams of a request with the sampling settings g (request_sampling) and its own fields. closing:
    ChatSetup.closing of the model; thinking: the prompt ends in an open thinking block, so a thinking budget applies
    (with the model's closing tokens; a model without a thinking end token has no thinking to end)."""
    p = SamplingParams(
        temperature=float(g.get("temperature", 1.0)), top_p=float(g.get("top_p", 1.0)),
        top_k=int(g.get("top_k") or 0), min_p=float(g.get("min_p") or 0.0),
        presence_penalty=float(g.get("presence_penalty") or 0.0),
        frequency_penalty=float(g.get("frequency_penalty") or 0.0),
        repetition_penalty=float(g.get("repetition_penalty") or 1.0),
        penalty_window=int(g.get("penalty_window") or 0), **own)
    budget = int(g.get("thinking_budget") or 0)
    if budget < 0:
        raise ValueError("thinking_budget must not be negative")
    close, think_end = closing
    if budget and thinking and close:
        p.thinking_budget, p.thinking_close, p.think_end = budget, close, think_end
    return p


def check_settings(settings: dict, closing: tuple[tuple[int, ...], int]) -> None:
    """Raises SettingsError when the server's sampling settings are not valid: checks the SamplingParams of a chat
    request with thinking on and no sampling fields of its own, with the closing tokens of the model (a thinking
    budget needs 1 to CLOSE_MAX of them)."""
    try:
        settings_params(settings, closing, True).check()
    except (TypeError, ValueError) as e:
        raise SettingsError(str(e)) from e


def template_kwargs(defaults: dict, body: dict) -> dict:
    """The chat template options of a request: the server defaults, then the request's own chat_template_kwargs key by
    key, then the OpenAI fields reasoning_effort and response_format when the request's chat_template_kwargs do not
    set them (a chat encoding may put them in the prompt, as Mistral's model settings do)."""
    own = body.get("chat_template_kwargs") or {}
    kwargs = {**defaults, **own}
    for key in ("reasoning_effort", "response_format"):
        if body.get(key) and key not in own:
            kwargs[key] = body[key]
    for key in PROMPT_OPTIONS:
        if body.get(key) is not None and key not in own:
            kwargs[key] = body[key]
    return kwargs


def call_entry(call) -> dict:
    """The OpenAI form of a tool call of a reply (id, type, function), with an "error" field that says why the call
    is not valid when the reply parser found it so (arguments that are not JSON, a value not of its schema's type)."""
    out = {"id": call.id, "type": "function", "function": {"name": call.name, "arguments": call.arguments}}
    if call.error:
        out["error"] = call.error
    return out


def check_prompt_options(kwargs: dict, takes: frozenset) -> None:
    """Refuse (ValueError) a prompt option of PROMPT_OPTIONS with a value that changes the prompt when the model's
    chat handling does not take it (ChatSetup.prompt_options)."""
    neutral = {"add_generation_prompt": True, "continue_final_message": False, "documents": None}
    for key in PROMPT_OPTIONS:
        value = kwargs.get(key)
        if key in takes or value is None or value == neutral[key] or (key == "documents" and value == []):
            continue
        why = "its chat template does not read documents" if key == "documents" else \
            "its chat encoding does not take this option"
        raise ValueError(f"{key}: this model's prompt cannot apply it ({why})")


def echoed(body: dict) -> str:
    """vLLM's echo of a chat request: the text of the last message when it is an assistant message (the reply
    continues it), else nothing."""
    if not body.get("echo"):
        return ""
    messages = body.get("messages") or []
    last = messages[-1] if messages and isinstance(messages[-1], dict) else {}
    if last.get("role") != "assistant":
        return ""
    content = last.get("content") or ""
    if isinstance(content, list):
        content = "\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    return content if isinstance(content, str) else ""


def choice_ids(rid: str, n: int) -> list[str]:
    """The engine request ids of a request's n choices: the request id for one choice, else the id and the index."""
    return [rid] if n == 1 else [f"{rid}-{i}" for i in range(n)]


def choice_params(params: SamplingParams, i: int) -> SamplingParams:
    """The sampling of choice i: with a seed, the seed plus i (as vLLM's parallel sampling), so that the choices
    differ and each one repeats."""
    import dataclasses

    return params if params.seed is None or i == 0 else dataclasses.replace(params, seed=params.seed + i)


_END = object()


async def merge(gens: list):
    """The items of several async generators in the order they come (one generator: its items)."""
    if len(gens) == 1:
        async for item in gens[0]:
            yield item
        return
    queue: asyncio.Queue = asyncio.Queue()

    async def pump(gen):
        try:
            async for item in gen:
                await queue.put((item, None))
        except Exception as e:
            await queue.put((None, e))
        await queue.put((_END, None))

    tasks = [asyncio.create_task(pump(g)) for g in gens]
    try:
        left = len(gens)
        while left:
            item, problem = await queue.get()
            if problem is not None:
                raise problem
            if item is _END:
                left -= 1
                continue
            yield item
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@dataclass
class Limits:
    """The stream and stop settings of a request: stream_interval (vLLM: tokens per streamed piece), sse_ping_interval
    (llama.cpp: seconds between SSE pings, 0 none), t_max_predict_ms (llama.cpp: after this many milliseconds from the
    first token, the reply stops at its next line break; 0 none) and n_indent (llama.cpp: IndentLimit)."""

    interval: int = 1
    ping: float = 0.0
    time_ms: float = 0.0
    indent: int = 0

    @staticmethod
    def of(body: dict) -> Limits:
        """The settings of a request; values out of range are refused (ValueError)."""
        def number(name, low, default, whole=False):
            v = body.get(name)
            if v is None:
                return default
            if isinstance(v, bool) or not isinstance(v, int if whole else (int, float)) or v < low:
                raise ValueError(f"{name} must be a number of at least {low}")
            return v

        ping = number("sse_ping_interval", -1, 0)
        return Limits(interval=number("stream_interval", 1, 1, True), ping=float(max(ping, 0)),
                      time_ms=float(number("t_max_predict_ms", 0, 0)), indent=number("n_indent", 0, 0, True))

    def clock(self) -> TimeLimit:
        return TimeLimit(self.time_ms)


class TimeLimit:
    """llama.cpp's t_max_predict_ms: over(text) is true when text has a line break and more than limit_ms passed since
    the first call."""

    def __init__(self, limit_ms: float):
        self.limit = limit_ms / 1000.0
        self.start = None

    def over(self, text: str) -> bool:
        if self.limit <= 0:
            return False
        now = time.monotonic()
        if self.start is None:
            self.start = now
        return "\n" in text and now - self.start > self.limit


async def batched(gen, interval: int, join, done_at: int, count_at: int):
    """The items of gen with those of each interval of tokens joined (join(a, b)); item[done_at]: the last item,
    item[count_at]: the output tokens so far. The first and the last items go at once (vLLM's stream_interval)."""
    held, sent = None, None
    async for item in gen:
        held = item if held is None else join(held, item)
        if sent is None or held[done_at] or held[count_at] - sent >= interval:
            sent = held[count_at]
            out, held = held, None
            yield out
    if held is not None:
        yield held


def _stop_list(stop) -> list[str]:
    if stop is None:
        return []
    return [stop] if isinstance(stop, str) else [s for s in stop if s]


class StopFilter:
    """Holds back text that could be the start of a stop string; reports when a stop string appears. keep: the text
    keeps the stop string (vLLM's include_stop_str_in_output)."""

    def __init__(self, stops: list[str], keep: bool = False):
        self.stops = stops
        self.keep = keep
        self.held = ""
        self.hit = False

    def feed(self, text: str, final: bool = False) -> str:
        if not self.stops:
            return text
        self.held += text
        for s in self.stops:
            i = self.held.find(s)
            if i >= 0:
                out, self.held, self.hit = self.held[: i + len(s) if self.keep else i], "", True
                return out
        keep = 0 if final else max(len(s) - 1 for s in self.stops)
        keep = min(keep, len(self.held))
        out, self.held = self.held[: len(self.held) - keep], self.held[len(self.held) - keep :]
        return out


def create_app(config: ServerConfig) -> FastAPI:
    model_path = Path(config.engine.model)
    model_cfg = load_config(model_path, yarn_factor=config.engine.yarn_factor)
    chat_setup = families.of(model_cfg).chat(model_path, model_cfg)
    tokenizer = chat_setup.tokenizer
    reply_format = None
    if chat_setup.reply_format is not None:
        try:
            if not constrain.available():
                raise ValueError("the llguidance package is not installed")
            reply_format = ReplyFormat.of(chat_setup.reply_format, tokenizer, model_cfg.text.eos_token_ids)
        except ValueError as e:
            print(f"seventy: no constrained decoding ({e}); response_format and tool_choice are checked on the "
                  "finished reply", flush=True)
    defaults = sampling_settings(model_path, config.sampling, config.generation_config)
    check_settings(defaults, chat_setup.closing)
    client = EngineClient(config.engine)
    invalid_calls = [0]
    max_len = config.engine.max_model_len
    adapters: list[str | None] = [name for name, _ in config.engine.lora_modules or ()]
    adapter_paths: list[str | None] = [path for _, path in config.engine.lora_modules or ()]
    lora_lock = asyncio.Lock()
    images_cfg = multimodal.ImageSettings.from_model(model_path)
    videos_cfg = multimodal.VideoSettings.from_model(model_path)
    media_tokens = multimodal.MediaTokens(model_cfg.image_token_id, model_cfg.video_token_id,
                                          model_cfg.vision_start_token_id, model_cfg.vision_end_token_id) \
        if model_cfg.image_token_id is not None else None
    if config.max_image_pixels:
        import dataclasses

        images_cfg = dataclasses.replace(images_cfg, max_pixels=max(config.max_image_pixels, images_cfg.factor ** 2),
                                         min_pixels=min(images_cfg.min_pixels, config.max_image_pixels))

    @asynccontextmanager
    async def lifespan(app):
        await client.start()
        address = getattr(app.state, "address", None)
        print("seventy-stage: server the engine is ready; the API server starts"
              + (f" on {address}" if address else ""), flush=True)
        yield
        await client.shutdown()

    app = FastAPI(lifespan=lifespan, title="seventy")
    app.state.client = client

    def check_key(request: Request) -> None:
        if config.api_key and not secrets.compare_digest(request.headers.get("authorization", "").encode(),
                                                         f"Bearer {config.api_key}".encode()):
            raise HTTPException(status_code=401, detail="invalid API key")

    def error(status: int, message: str, kind: str = "invalid_request_error") -> JSONResponse:
        return JSONResponse(status_code=status, content={"error": {"message": message, "type": kind, "code": status}})

    unknown_fields = fields.UnknownFields()

    def check_fields(body, endpoint: str) -> dict:
        """The request with llama.cpp's field names replaced (fields.normalize). Refuses (ValueError) a request
        field that does not apply (seventy.api.fields); reports unknown fields."""
        unknown_fields.report(fields.check(body, endpoint), endpoint)
        return fields.normalize(body, endpoint)

    ids_in_use: set[str] = set()
    held_ids: contextvars.ContextVar[list[str]] = contextvars.ContextVar("held_ids")

    def owning_ids(handler):
        """An endpoint that reserves engine request ids (request_ids): they stay reserved while it runs, and for a
        stream until the stream has ended (also when the client goes away); then they are free again."""
        @functools.wraps(handler)
        async def run(request: Request):
            mine: list[str] = []
            token = held_ids.set(mine)
            try:
                out = await handler(request)
            except BaseException:
                ids_in_use.difference_update(mine)
                raise
            finally:
                held_ids.reset(token)
            if isinstance(out, StreamingResponse):
                out.background = BackgroundTask(ids_in_use.difference_update, mine)
            else:
                ids_in_use.difference_update(mine)
            return out

        return run

    async def abort_all(rids: list[str]) -> None:
        for rid in rids:
            await client.abort(rid)

    async def guarded(request: Request, events, rids: list[str], ping: float = 0.0):
        """A stream's events until the client goes away; then the engine requests of the stream end. ping > 0: an
        SSE comment (":") after each `ping` seconds without an event (llama.cpp's sse_ping_interval)."""
        it, nxt = events.__aiter__(), None
        try:
            while True:
                if ping > 0:
                    if nxt is None:
                        nxt = asyncio.ensure_future(it.__anext__())
                    if not (await asyncio.wait({nxt}, timeout=ping))[0]:
                        yield ":\n\n"
                        continue
                try:
                    e = await (nxt if nxt is not None else it.__anext__())
                except StopAsyncIteration:
                    return
                nxt = None
                if await request.is_disconnected():
                    await abort_all(rids)
                    return
                yield e
        except asyncio.CancelledError:
            await abort_all(rids)
            raise
        finally:
            if nxt is not None and not nxt.done():
                nxt.cancel()

    close, think_end = chat_setup.closing
    eos_ids = set(getattr(model_cfg.text, "eos_token_ids", ()) or ())
    special_before, special_after = special_tokens(tokenizer, model_path)

    def text_prompt(text: str, add_special_tokens: bool = True) -> list[int]:
        """The token ids of a plain-text prompt; with add_special_tokens (vLLM's default for completions), the special
        tokens that the tokenizer puts around a text (Mistral's <s>, MiniCPM5's <s>, which vLLM adds too)."""
        ids = encode_text(tokenizer, text)
        return [*special_before, *ids, *special_after] if add_special_tokens else ids

    def truncated(prompt: list[int], body: dict, images=None) -> list[int]:
        """The prompt after vLLM's truncate_prompt_tokens (keep k tokens; -1: the context length less one) from
        truncation_side ("left", the default, cuts the start; "right" cuts the end). The special tokens that the
        tokenizer puts around a text stay when the prompt has them and k is larger. A cut through images or videos is
        refused (ValueError)."""
        k, side = body.get("truncate_prompt_tokens"), body.get("truncation_side") or "left"
        if side not in ("left", "right"):
            raise ValueError("truncation_side must be left or right")
        if k is None:
            return prompt
        if isinstance(k, bool) or not isinstance(k, int) or not (k == -1 or k >= 1):
            raise ValueError("truncate_prompt_tokens must be -1 or at least 1")
        k = max_len - 1 if k == -1 else k
        if len(prompt) <= k:
            return prompt
        if images is not None:
            raise ValueError("truncate_prompt_tokens: the prompt has images or videos, which a cut would break")
        lead = len(special_before) if prompt[: len(special_before)] == special_before else 0
        tail = len(special_after) if special_after and prompt[-len(special_after):] == special_after else 0
        if lead + tail >= k:
            lead = tail = 0
        if side == "left":
            return prompt[:lead] + prompt[len(prompt) - (k - lead):]
        return prompt[: k - tail] + prompt[len(prompt) - tail:]

    def sampling(body: dict, prompt_len: int, thinking: bool = False) -> SamplingParams:
        """thinking: the prompt ends in an open thinking block (a chat request with thinking on), so a thinking budget
        applies."""
        limit = body.get("max_completion_tokens") or body.get("max_tokens") or config.max_tokens_default
        room = max_len - prompt_len
        max_tokens = min(int(limit), room) if limit else room
        n_lp = None
        if body.get("logprobs") is True:
            n_lp = int(body.get("top_logprobs") or 0)
        elif isinstance(body.get("logprobs"), int) and not isinstance(body.get("logprobs"), bool):
            n_lp = int(body["logprobs"])
        g = request_sampling(defaults, body)
        own, _ = fields.thinking_budget(body)
        if own is not None:
            g = {**g, "thinking_budget": own}
        p = settings_params(
            g, closing(body), thinking,
            max_tokens=max(1, max_tokens), seed=body.get("seed"),
            stop_token_ids=tuple(body.get("stop_token_ids") or ()), ignore_eos=bool(body.get("ignore_eos", False)),
            logprobs=n_lp, prompt_logprobs=body.get("prompt_logprobs"), min_tokens=int(body.get("min_tokens") or 0),
            logit_bias=logit_bias(body.get("logit_bias"), model_cfg.text.vocab_size,
                                  lambda text: encode_text(tokenizer, text)),
            lora=lora_request(body, adapters)[0], **engine_fields(body))
        if body.get("repeat_last_n") == 0:
            p.presence_penalty, p.frequency_penalty, p.repetition_penalty = 0.0, 0.0, 1.0
        p.check()
        return p

    vocab = model_cfg.text.vocab_size

    def token_list(body: dict, name: str) -> tuple[int, ...]:
        value = body.get(name)
        if value is None:
            return ()
        if not isinstance(value, list) or not all(isinstance(t, int) and not isinstance(t, bool) for t in value):
            raise ValueError(f"{name} must be a list of token ids")
        if any(not 0 <= t < vocab for t in value):
            raise ValueError(f"{name}: a token id is not in the vocabulary (0 to {vocab - 1})")
        return tuple(value)

    def bad_word_ids(words) -> tuple[tuple[int, ...], ...]:
        """vLLM's bad_words as token sequences: each word as it is and after a space (when that gives other
        tokens of the same count)."""
        if words is None:
            return ()
        if not isinstance(words, list) or not all(isinstance(w, str) for w in words):
            raise ValueError("bad_words must be a list of texts")
        out: list[tuple[int, ...]] = []
        for word in words:
            for space in (False, True):
                ids = tuple(encode_text(tokenizer, (" " if space else "") + word.lstrip()))
                if not ids:
                    if not space:
                        raise ValueError("bad_words entries must give at least one token")
                    continue
                if not space or (ids[0] != out[-1][0] and len(ids) == len(out[-1])):
                    out.append(ids)
        return tuple(out)

    vocab_words: list[list[str]] = []
    vocab_lock = threading.Lock()

    def token_texts() -> list[str]:
        """The text of every token, read once (about a second for 250,000 tokens) under a lock into a new list that
        is published only when it is whole: a second thread waits for it and never reads a part."""
        with vocab_lock:
            if not vocab_words:
                n = tokenizer.get_vocab_size() if hasattr(tokenizer, "get_vocab_size") else vocab
                vocab_words.append([tokenizer.decode([i], skip_special_tokens=False) for i in range(min(n, vocab))])
            return vocab_words[0]

    @functools.lru_cache(maxsize=16)
    def dry_ids(words: tuple[str, ...]) -> tuple:
        """The DRY sequence breakers of a request as token sequences (seventy.engine.chain.dry_breakers) over the
        texts of the whole vocabulary (token_texts): call it in a thread first."""
        from ..engine.chain import dry_breakers

        return dry_breakers(list(words), token_texts(), lambda text: encode_text(tokenizer, text))

    def breakers_of(body: dict) -> tuple[str, ...]:
        """llama.cpp's dry_sequence_breakers (default: line break, colon, quote, star); at most 64 distinct."""
        from ..engine.chain import DRY_MAX_BREAKERS

        words = body.get("dry_sequence_breakers")
        if words is None:
            return ("\n", ":", '"', "*")
        if not isinstance(words, list) or not words or not all(isinstance(w, str) for w in words):
            raise ValueError("dry_sequence_breakers must be a non-empty list of texts")
        words = tuple(dict.fromkeys(words))
        if len(words) > DRY_MAX_BREAKERS:
            raise ValueError(f"dry_sequence_breakers must have at most {DRY_MAX_BREAKERS} distinct texts")
        return words

    def engine_fields(body: dict) -> dict:
        """The SamplingParams fields of vLLM's token fields (allowed_token_ids, bad_words, logprob_token_ids,
        repetition_detection), llama.cpp's sampler fields (seventy.engine.chain), the prefix-cache fields
        (cache_salt, cache_prompt) and the order fields (service_tier, priority); values out of range are refused
        (ValueError)."""
        from ..engine.chain import sampler_order

        def number(name, default, low=None, high=None, whole=False):
            v = body.get(name)
            if v is None:
                return default
            if isinstance(v, bool) or not isinstance(v, int if whole else (int, float)) or not math.isfinite(v):
                raise ValueError(f"{name} must be a{' whole' if whole else ''} number")
            if (low is not None and v < low) or (high is not None and v > high):
                raise ValueError(f"{name} must be in [{low}, {high}]")
            return v

        out = {"allowed_token_ids": token_list(body, "allowed_token_ids"),
               "logprob_token_ids": token_list(body, "logprob_token_ids"),
               "bad_words": bad_word_ids(body.get("bad_words")),
               "penalty_last_n": number("repeat_last_n", 0, -1, None, True),
               "typical_p": float(number("typical_p", 1.0)), "top_n_sigma": float(number("top_n_sigma", -1.0)),
               "xtc_probability": float(number("xtc_probability", 0.0, 0.0, 1.0)),
               "xtc_threshold": float(number("xtc_threshold", 0.1)),
               "dynatemp_range": float(number("dynatemp_range", 0.0, 0.0)),
               "dynatemp_exponent": float(number("dynatemp_exponent", 1.0)),
               "min_keep": number("min_keep", 0, 0, None, True),
               "dry_multiplier": float(number("dry_multiplier", 0.0, 0.0)),
               "dry_base": float(number("dry_base", 1.75)),
               "dry_allowed_length": number("dry_allowed_length", 2, 0, None, True),
               "dry_penalty_last_n": number("dry_penalty_last_n", 64, -1, None, True),
               "mirostat": number("mirostat", 0, 0, 2, True),
               "mirostat_tau": float(number("mirostat_tau", 5.0)), "mirostat_eta": float(number("mirostat_eta", 0.1)),
               "adaptive_target": float(number("adaptive_target", -1.0, None, 1.0)),
               "adaptive_decay": float(number("adaptive_decay", 0.9, 0.0, 0.99)),
               "samplers": sampler_order(body["samplers"]) if body.get("samplers") is not None else ()}
        salt = body.get("cache_salt")
        if salt is not None and (not isinstance(salt, str) or not 1 <= len(salt) <= 1024):
            raise ValueError("cache_salt must be a text of 1 to 1024 characters")
        cache = body.get("cache_prompt")
        if cache is not None and not isinstance(cache, bool):
            raise ValueError("cache_prompt must be true or false")
        out["cache_salt"], out["cache_prompt"] = salt or "", cache is not False
        out["tier"], out["priority"] = fields.service_tier(body)[1], number("priority", 0, whole=True)
        if out["dry_base"] < 1.0:
            out["dry_base"] = 1.75
        if out["dry_multiplier"] > 0 and out["dry_penalty_last_n"] != 0:
            out["dry_breakers"] = dry_ids(breakers_of(body))
        found = body.get("repetition_detection")
        if found is not None:
            if not isinstance(found, dict) or set(found) - {"max_pattern_size", "min_pattern_size", "min_count"}:
                raise ValueError("repetition_detection must be an object of max_pattern_size, min_pattern_size and "
                                 "min_count")
            values = [found.get(k, 0) for k in ("max_pattern_size", "min_pattern_size", "min_count")]
            if any(isinstance(v, bool) or not isinstance(v, int) for v in values):
                raise ValueError("repetition_detection values must be whole numbers")
            out["repetition_detection"] = tuple(values)
        return out

    async def warm(body: dict) -> None:
        """Read the token texts for DRY in a thread (dry_ids), so that sampling does not stop the event loop."""
        if body.get("dry_multiplier"):
            await asyncio.to_thread(dry_ids, breakers_of(body))

    def closing(body: dict) -> tuple[tuple[int, ...], int]:
        """The closing tokens of a chat request's thinking budget and the end token: the model's, or those of the
        request's reasoning_budget_message (llama.cpp). A budget for a model without an end of thinking, and a
        message for a model whose budget closes with its end token only, are refused (ValueError)."""
        own, now = fields.thinking_budget(body)
        if (own or now) and not close:
            raise ValueError("this model has no end of thinking: a thinking budget does not apply")
        message = body.get("reasoning_budget_message")
        if message is None:
            return close, think_end
        if not isinstance(message, str):
            raise ValueError("reasoning_budget_message must be a text")
        if chat_setup.close_with is None:
            raise ValueError("reasoning_budget_message: the thinking budget of this model closes with its end token "
                             "only")
        return chat_setup.close_with(message)

    def chat_prompt(body: dict) -> tuple[list[int], bool, list | None, multimodal.PromptImages | None]:
        """Token ids of a chat request (image tokens expanded), whether thinking is on, the tools, the images.
        Fetches, decodes and resizes images: run it in a thread."""
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")
        urls = multimodal.media_urls(messages)
        if urls and client.info.get("vision_off"):
            raise ValueError("the vision tower is off (the engine runs with --no-vision): this server takes text only")
        if urls and (not client.info.get("vision") or media_tokens is None):
            raise ValueError("this model does not take images or videos")
        n_img = sum(kind == "image" for kind, _ in urls)
        n_vid = len(urls) - n_img
        if n_img > config.max_images_per_request:
            raise ValueError(f"the request has {n_img} images; the limit is {config.max_images_per_request}")
        if n_vid > config.max_videos_per_request:
            raise ValueError(f"the request has {n_vid} videos; the limit is {config.max_videos_per_request}")
        kwargs = template_kwargs(config.default_chat_template_kwargs, body)
        check_prompt_options(kwargs, chat_setup.prompt_options)
        tools = ReplyRules(body).tools(body.get("tools"))
        if urls and chat_setup.images is not None:
            if n_vid:
                raise ValueError("this model does not take videos")
            ids, thinking, info = chat_setup.images(messages, tools, kwargs, [u for _, u in urls],
                                                    config.max_image_pixels)
            return ids, thinking, tools, info
        ids, thinking = chat_setup.prompt(messages, tools, kwargs, bool(urls))
        if not urls:
            return ids, thinking, tools, None
        media = [multimodal.Media("image", [multimodal.load_image(u, images_cfg)]) if kind == "image"
                 else multimodal.load_video(u, videos_cfg) for kind, u in urls]
        ids, info = multimodal.expand(ids, media, media_tokens, images_cfg.merge_size,
                                      lambda text: encode_text(tokenizer, text))
        return ids, thinking, tools, info

    def usage(prompt: int, completion: int) -> dict:
        return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}

    @app.get("/health")
    async def health():
        if client.dead:
            return error(503, client.dead, "server_error")
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models(request: Request):
        check_key(request)
        cards = [{"id": name, "object": "model", "created": 0, "owned_by": "seventy", "root": path,
                  "parent": config.served_model_name, "max_model_len": max_len}
                 for name, path in zip(adapters, adapter_paths) if name is not None]
        return {"object": "list", "data": [{"id": config.served_model_name, "object": "model", "created": 0,
                                            "owned_by": "seventy", "max_model_len": max_len}, *cards]}

    @app.get("/lora-adapters")
    async def lora_adapters(request: Request):
        check_key(request)
        return [{"id": i, "name": name, "path": path, "scale": 0.0, "task_name": "", "prompt_prefix": ""}
                for i, (name, path) in enumerate(zip(adapters, adapter_paths)) if name is not None]

    @app.post("/v1/load_lora_adapter")
    async def load_lora_adapter(request: Request):
        """vLLM's runtime load: {"lora_name", "lora_path", "load_inplace"}; the adapter gets the next id."""
        check_key(request)
        body = await request.json()
        name, path = body.get("lora_name"), body.get("lora_path")
        if not name or not path or not isinstance(name, str) or not isinstance(path, str):
            return error(400, "Both 'lora_name' and 'lora_path' must be provided.")
        async with lora_lock:
            if name in adapters and not body.get("load_inplace"):
                return error(400, f"The lora adapter '{name}' has already been loaded. If you want to load the "
                                  "adapter in place, set 'load_inplace' to True.")
            if name == config.served_model_name:
                return error(400, f"the adapter name {name} is the served model's name")
            try:
                resolved = await asyncio.to_thread(lora_file, path)
            except ValueError as e:
                return error(400, f"adapter {name}: {e}")
            if name in adapters:
                reason = await client.lora("lora_unload", name)
                if reason is not None:
                    return error(400, reason)
                i = adapters.index(name)
                adapters[i] = adapter_paths[i] = None
            reason = await client.lora("lora_load", name, resolved)
            if reason is not None:
                return error(400, reason)
            adapters.append(name)
            adapter_paths.append(resolved)
        return PlainTextResponse(f"Success: LoRA adapter '{name}' added successfully.")

    @app.post("/v1/unload_lora_adapter")
    async def unload_lora_adapter(request: Request):
        """vLLM's runtime unload: {"lora_name"}; the requests that use the adapter finish first, new ones that name
        it are refused."""
        check_key(request)
        body = await request.json()
        name = body.get("lora_name")
        if not name or not isinstance(name, str):
            return error(400, "'lora_name' needs to be provided to unload a LoRA adapter.")
        async with lora_lock:
            if name not in adapters:
                return error(404, f"The lora adapter '{name}' cannot be found.", "NotFoundError")
            reason = await client.lora("lora_unload", name)
            if reason is not None:
                return error(400, reason)
            i = adapters.index(name)
            adapters[i] = adapter_paths[i] = None
        return PlainTextResponse(f"Success: LoRA adapter '{name}' removed successfully.")

    def lora_file(spec: str) -> str:
        """The local path of an adapter that POST /v1/load_lora_adapter names (a PEFT folder, a GGUF LoRA file, or
        a model ID: hub.resolve_lora, as --lora-modules), checked against the model from its header (lora.plan).
        ValueError with the reason."""
        from .. import lora
        from ..hub import ModelNotFound, resolve_lora

        try:
            path = resolve_lora(spec)
            raw = families.folder_config(model_path) or {}
            lora.plan(path, families.for_raw(raw), raw)
        except (ModelNotFound, lora.AdapterRefused, OSError) as e:
            raise ValueError(str(e)) from e
        return str(path)

    @app.post("/lora-adapters")
    async def lora_scales(request: Request):
        check_key(request)
        return error(400, "seventy has no global adapter scales: a request applies adapters with its lora field or "
                          "names one in its model field")

    def reply_model(body: dict) -> str:
        """The model field of a reply: the adapter that the request's model field names, else the served name."""
        model = body.get("model")
        return model if isinstance(model, str) and model in adapters else config.served_model_name

    @app.post("/tokenize")
    async def tokenize(request: Request):
        check_key(request)
        body = await request.json()
        try:
            if "messages" in body:
                ids, _, _, _ = await asyncio.to_thread(chat_prompt, body)
            else:
                ids = await asyncio.to_thread(text_prompt, body.get("prompt", ""))
        except (ValueError, TemplateError) as e:
            return error(400, str(e))
        return {"tokens": ids, "count": len(ids), "max_model_len": max_len}

    @app.post("/detokenize")
    async def detokenize(request: Request):
        check_key(request)
        body = await request.json()
        return {"prompt": tokenizer.decode(body.get("tokens", []), skip_special_tokens=False)}

    def request_ids(request: Request, body: dict, kind: str, n: int) -> tuple[str, list[str]]:
        """(the response id, the engine request id of each choice). vLLM's request_id field, else the X-Request-Id
        header, gives the id after the kind ("chatcmpl-", "cmpl-"); a random id otherwise. An id in use is refused
        (ValueError). The ids are reserved at once, before the handler awaits anything (owning_ids releases them), so
        that a second request with an id in use is refused before it can start or abort anything."""
        own = request.headers.get("x-request-id") or body.get("request_id")
        if own is not None and (not isinstance(own, str) or not own or len(own) > 256):
            raise ValueError("request_id must be a text of 1 to 256 characters")
        rid = f"{kind}-{own or uuid.uuid4().hex}"
        rids = choice_ids(rid, n)
        if any(r in ids_in_use or r in getattr(client, "queues", {}) for r in rids):
            raise ValueError(f"the request id {own or rid!r} is in use")
        ids_in_use.update(rids)
        held_ids.get().extend(rids)
        return rid, rids

    def output_tokens(out, keep_stop: bool, stop_ids: set[int]) -> list[int]:
        """The new tokens of an engine output that give text: without the last token when it ended the reply as a
        stop token (eos or stop_token_ids) and the request does not keep it (include_stop_str_in_output), as vLLM."""
        tokens = out.new_tokens
        if (out.finished and out.finish_reason == "stop" and tokens and tokens[-1] in stop_ids
                and not keep_stop):
            return tokens[:-1]
        return tokens

    def stop_ids_of(params: SamplingParams) -> set[int]:
        return set(params.stop_token_ids) | (set() if params.ignore_eos else eos_ids)

    def token_text(token: int, as_ids: bool) -> str:
        """The text of a token in logprobs: "token_id:N" with return_tokens_as_token_ids (vLLM)."""
        return f"token_id:{token}" if as_ids else tokenizer.decode([token], skip_special_tokens=False)

    def prompt_entries(prompt_lps: list) -> list:
        """vLLM's prompt_logprobs: None for the first token, then {token id: logprob, rank, decoded_token} of each
        prompt token and its top tokens."""
        entries = [None]
        for x in prompt_lps[1:]:
            if x is None:
                entries.append(None)
                continue
            e = {str(x.token): {"logprob": x.logprob, "rank": x.rank,
                                "decoded_token": tokenizer.decode([x.token], skip_special_tokens=False)}}
            for r, (t, v) in enumerate(x.top, start=1):
                e.setdefault(str(t), {"logprob": v, "rank": r,
                                      "decoded_token": tokenizer.decode([t], skip_special_tokens=False)})
            entries.append(e)
        return entries

    def want_tokens(body: dict) -> bool:
        """vLLM's return_token_ids, or llama.cpp's return_tokens."""
        return bool(body.get("return_token_ids") or body.get("return_tokens"))

    @app.post("/v1/chat/completions")
    @owning_ids
    async def chat(request: Request):
        arrival = time.time()
        check_key(request)
        body = await request.json()
        try:
            body = check_fields(body, fields.CHAT)
            n = int(body.get("n") or 1)
            rid, rids = request_ids(request, body, "chatcmpl", n)
            form = body.get("reasoning_format") or "auto"
            if form not in fields.REASONING_FORMATS:
                raise ValueError(f"reasoning_format must be one of {', '.join(fields.REASONING_FORMATS)}")
            rules = ReplyRules(body)
            if form == "none" and (rules.forced or rules.json or rules.single or rules.grammar):
                raise ValueError("reasoning_format none returns the reply unparsed, so tool_choice required or named, "
                                 "parallel_tool_calls false, response_format and a reply grammar cannot apply to it")
            prompt, thinking, tools, images = await asyncio.to_thread(chat_prompt, body)
            if body.get("add_special_tokens"):
                if images is not None and (special_before or special_after):
                    raise ValueError("add_special_tokens: the prompt has images or videos")
                prompt = [*special_before, *prompt, *special_after]
            prompt = truncated(prompt, body, images)
            limits = Limits.of(body)
            open_thinking = thinking
            if thinking and fields.thinking_budget(body)[1]:
                prompt, open_thinking = prompt + list(closing(body)[0]), False
            inside = open_thinking if chat_setup.continues_reasoning is None else \
                chat_setup.continues_reasoning(prompt)
            await warm(body)
            params = sampling(body, len(prompt), open_thinking)
            params.constraint = await asyncio.to_thread(rules.constraint, reply_format, tools, inside,
                                                        not (params.min_tokens or params.ignore_eos), tokenizer)
            params.check()
        except (ValueError, TemplateError) as e:
            return error(400, str(e))
        if len(prompt) >= max_len:
            return error(400, f"the prompt has {len(prompt)} tokens; the limit is {max_len - 1}")
        created = int(time.time())
        tier = fields.tier_reply(body)
        raw_reply = form == "none"
        inline = form == "deepseek-legacy"
        stop_list = _stop_list(body.get("stop"))
        want_lp = params.logprobs is not None
        keep_stop = bool(body.get("include_stop_str_in_output"))
        skip_special = body.get("skip_special_tokens") is not False
        stop_ids = stop_ids_of(params)
        reasoning_on = body.get("include_reasoning") is not False and not raw_reply
        echo = echoed(body)
        as_ids = bool(body.get("return_tokens_as_token_ids"))
        ids_on = want_tokens(body)
        extra = {}
        if ids_on:
            extra["prompt_token_ids"] = prompt
        if body.get("return_prompt_text"):
            extra["prompt_text"] = tokenizer.decode(prompt, skip_special_tokens=False)

        def logprob_entry(lp) -> dict:
            tok = token_text(lp.token, as_ids)
            return {"token": tok, "logprob": lp.logprob, "bytes": list(tok.encode()),
                    "top_logprobs": [{"token": token_text(t, as_ids), "logprob": v,
                                      "bytes": list(token_text(t, as_ids).encode())} for t, v in lp.top]}

        async def run(i: int):
            sub = rids[i]
            own_rules = copy.copy(rules)
            stops = StopFilter(stop_list, keep_stop)
            reply_tokenizer = tokenizer if raw_reply else chat_setup.reply_tokenizer or tokenizer
            dec = IncrementalDecoder(reply_tokenizer, skip_special_tokens=skip_special)
            parser = chat_setup.parser(inside, tools)
            indent, clock = IndentLimit(limits.indent), limits.clock()
            out_tokens, held, made = 0, "", []
            async for out in client.generate(prompt, choice_params(params, i), sub, images=images, arrival=arrival):
                out_tokens = out.output_tokens
                text = dec.push(output_tokens(out, keep_stop, stop_ids))
                if out.finished:
                    text += dec.flush()
                d = Delta(content=text) if raw_reply else parser.feed(text, final=out.finished)
                content = indent.feed(stops.feed(d.content, final=out.finished), final=out.finished)
                try:
                    calls, enough = own_rules.keep(d.tool_calls)
                except ReplyError:
                    if not out.finished:
                        await client.abort(sub)
                    raise
                made += calls
                reason = out.finish_reason
                if (stops.hit or enough) and not out.finished:
                    await client.abort(sub)
                    reason, out.finished = "stop", True
                elif (indent.hit or clock.over(text)) and not out.finished:
                    await client.abort(sub)
                    reason, out.finished = "length", True
                held += content
                if own_rules.hold:
                    content = held if out.finished else ""
                if out.finished:
                    cut = stops.hit or (reason == "stop" and bool(out.new_tokens)
                                        and out.new_tokens[-1] in params.stop_token_ids)
                    own_rules.check(held, made, reason, cut)
                yield (i, d.reasoning if reasoning_on else "", content, calls, out.new_logprobs,
                       out.finished, reason, out.prompt_tokens, out_tokens, out.new_tokens, out.prompt_logprobs)
                if out.finished:
                    return

        def join(a, b):
            return (a[0], a[1] + b[1], a[2] + b[2], a[3] + b[3], a[4] + b[4], *b[5:9], a[9] + b[9], b[10] or a[10])

        def runs():
            if body.get("stream") and limits.interval > 1:
                return merge([batched(run(i), limits.interval, join, 5, 8) for i in range(n)])
            return merge([run(i) for i in range(n)])

        if not body.get("stream"):
            got = [{"reasoning": "", "content": "", "calls": [], "lps": [], "reason": None, "tokens": 0, "ids": []}
                   for _ in range(n)]
            ptok, prompt_lps = len(prompt), None
            try:
                async for i, r, c, tc, lp, done, why, pt, ct, toks, plp in runs():
                    g = got[i]
                    g["reasoning"] += r
                    g["content"] += c
                    g["calls"] += tc
                    g["lps"] += lp
                    g["ids"] += toks
                    g["reason"], g["tokens"], ptok = why, ct, pt or ptok
                    prompt_lps = plp or prompt_lps
            except ReplyError as e:
                await abort_all(rids)
                return error(500, str(e), "server_error")
            except ValueError as e:
                await abort_all(rids)
                return error(400, str(e))
            choices = []
            for i, g in enumerate(got):
                calls, reason = g["calls"], g["reason"]
                if calls and reason == "stop":
                    reason = "tool_calls"
                text = echo + g["content"]
                message = {"role": "assistant", "content": text if (text or not calls) else None}
                if reasoning_on and (thinking or g["reasoning"]):
                    message["reasoning_content"] = message["reasoning"] = g["reasoning"]
                if calls:
                    message["tool_calls"] = [call_entry(c) for c in calls]
                    invalid_calls[0] += sum(1 for c in calls if c.error)
                choice = {"index": i, "message": message, "finish_reason": reason,
                          "logprobs": {"content": [logprob_entry(x) for x in g["lps"]]} if want_lp else None}
                if ids_on:
                    choice["token_ids"] = g["ids"]
                choices.append(choice)
            result = {"id": rid, "object": "chat.completion", "created": created, "model": reply_model(body),
                      "choices": choices, "usage": usage(ptok, sum(g["tokens"] for g in got)), **tier, **extra}
            if params.prompt_logprobs is not None and prompt_lps:
                result["prompt_logprobs"] = prompt_entries(prompt_lps)
            return result

        stream_options = body.get("stream_options") or {}
        include_usage = bool(stream_options.get("include_usage"))
        every_event = include_usage and bool(stream_options.get("continuous_usage_stats"))

        async def events():
            """The stream. With stream_options include_usage and continuous_usage_stats (the names that vLLM uses),
            every chunk has the usage counts at that moment, and each engine step sends at least one chunk (with an
            empty delta when the step gave no text), so a client can count the tokens of every step exactly."""
            n_calls, ptok, ctok, in_think = [0] * n, len(prompt), [0] * n, [False] * n

            def chunk(i: int, delta: dict, reason=None, lp=None, toks=None, top: dict | None = None):
                ch = {"index": i, "delta": delta, "finish_reason": reason}
                if want_lp:
                    ch["logprobs"] = {"content": [logprob_entry(x) for x in (lp or [])]}
                if ids_on:
                    ch["token_ids"] = toks or []
                data = {"id": rid, "object": "chat.completion.chunk", "created": created,
                        "model": reply_model(body), **tier, "choices": [ch], **(top or {})}
                if every_event:
                    data["usage"] = usage(ptok, sum(ctok))
                return "data: " + json.dumps(data, ensure_ascii=False) + "\n\n"

            for i in range(n):
                yield chunk(i, {"role": "assistant", "content": ""}, top=extra if i == 0 else None)
                if echo:
                    yield chunk(i, {"content": echo})
            try:
                async for i, r, c, tc, lp, done, why, pt, ct, toks, plp in runs():
                    ptok, ctok[i] = pt or ptok, ct
                    if inline:
                        if r:
                            r, in_think[i] = ("" if in_think[i] else THINK_START) + r, True
                        if in_think[i] and (c or tc or done):
                            r, in_think[i] = r + THINK_END, False
                        c, r = r + c, ""
                    if every_event and not (r or c or tc or done):
                        yield chunk(i, {}, lp=lp, toks=toks)
                        lp = toks = None
                    if r:
                        yield chunk(i, {"reasoning_content": r, "reasoning": r}, lp=lp, toks=toks)
                        lp = toks = None
                    if c:
                        yield chunk(i, {"content": c}, lp=lp, toks=toks)
                        lp = toks = None
                    for call in tc:
                        yield chunk(i, {"tool_calls": [{"index": n_calls[i], **call_entry(call)}]}, toks=toks)
                        invalid_calls[0] += 1 if call.error else 0
                        toks = None
                        n_calls[i] += 1
                    top = {"prompt_logprobs": prompt_entries(plp)} \
                        if params.prompt_logprobs is not None and plp else None
                    if done:
                        reason = "tool_calls" if (n_calls[i] and why == "stop") else why
                        yield chunk(i, {}, reason=reason, lp=lp, toks=toks, top=top)
                    elif (want_lp and lp) or (ids_on and toks) or top:
                        yield chunk(i, {}, lp=lp, toks=toks, top=top)
            except (ValueError, RuntimeError, ReplyError) as e:
                await abort_all(rids)
                yield "data: " + json.dumps({"error": {"message": str(e), "type": "server_error"}}) + "\n\n"
            if include_usage:
                yield "data: " + json.dumps({"id": rid, "object": "chat.completion.chunk", "created": created,
                                             "model": reply_model(body), **tier, "choices": [],
                                             "usage": usage(ptok, sum(ctok))}) + "\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(guarded(request, events(), rids, limits.ping), media_type="text/event-stream")

    @app.post("/v1/completions")
    @owning_ids
    async def completions(request: Request):
        arrival = time.time()
        check_key(request)
        body = await request.json()
        try:
            body = check_fields(body, fields.COMPLETIONS)
            n = int(body.get("n") or 1)
            rid, rids = request_ids(request, body, "cmpl", n)
        except ValueError as e:
            return error(400, str(e))
        raw = body.get("prompt", "")
        special = body.get("add_special_tokens") is not False
        if isinstance(raw, list) and raw and isinstance(raw[0], int):
            prompt = list(raw)
        elif isinstance(raw, list):
            if len(raw) != 1:
                return error(400, "only one prompt per request is supported")
            prompt = await asyncio.to_thread(text_prompt, raw[0], special)
        else:
            prompt = await asyncio.to_thread(text_prompt, raw, special)
        try:
            prompt = truncated(prompt, body)
            limits = Limits.of(body)
            await warm(body)
            params = sampling(body, len(prompt))
            rules = ReplyRules(body)
            if rules.json or rules.grammar or rules.lazy:
                if not constrain.available():
                    raise ValueError("a reply format (response_format, json_schema, grammar, structured_outputs) "
                                     "needs constrained decoding (the llguidance package), which this server does "
                                     "not have")
                params.constraint = await asyncio.to_thread(rules.text_constraint, tokenizer)
                params.check()
            keep = rules.preserved_ids(tokenizer)
        except ValueError as e:
            return error(400, str(e))
        if not prompt or len(prompt) >= max_len:
            return error(400, f"the prompt must have 1 to {max_len - 1} tokens")
        created = int(time.time())
        tier = fields.tier_reply(body)
        stop_list = _stop_list(body.get("stop"))
        echo = tokenizer.decode(prompt, skip_special_tokens=False) if body.get("echo") else ""
        keep_stop = bool(body.get("include_stop_str_in_output"))
        skip_special = body.get("skip_special_tokens") is not False
        stop_ids = stop_ids_of(params)
        as_ids = bool(body.get("return_tokens_as_token_ids"))
        ids_on = want_tokens(body)
        own_prompt_lp = params.prompt_logprobs is not None
        echo_lp = bool(echo) and params.logprobs is not None
        if echo_lp and not own_prompt_lp:
            params.prompt_logprobs = params.logprobs

        text_tokenizer = KeptTokens(tokenizer, keep) if keep and skip_special else tokenizer

        async def run(i: int):
            sub = rids[i]
            stops = StopFilter(stop_list, keep_stop)
            dec = IncrementalDecoder(text_tokenizer, skip_special_tokens=skip_special)
            indent, clock = IndentLimit(limits.indent), limits.clock()
            async for out in client.generate(prompt, choice_params(params, i), sub, arrival=arrival):
                tokens = output_tokens(out, keep_stop, stop_ids)
                piece = dec.push(tokens) + (dec.flush() if out.finished else "")
                text = indent.feed(stops.feed(piece, final=out.finished), final=out.finished)
                reason, done = out.finish_reason, out.finished
                if stops.hit and not done:
                    await client.abort(sub)
                    reason, done = "stop", True
                elif (indent.hit or clock.over(piece)) and not done:
                    await client.abort(sub)
                    reason, done = "length", True
                yield (i, text, out.new_logprobs, done, reason, out.output_tokens, out.prompt_logprobs,
                       out.new_tokens)
                if done:
                    return

        def token_logprobs(lps: list, offset: int) -> tuple[dict, int]:
            """The OpenAI completion logprobs of lps, with text offsets from offset; and the offset after them."""
            toks = [token_text(x.token, as_ids) for x in lps]
            offsets = []
            for t in toks:
                offsets.append(offset)
                offset += len(t)
            return {"tokens": toks, "token_logprobs": [x.logprob for x in lps],
                    "top_logprobs": [{token_text(t, as_ids): v for t, v in x.top} for x in lps],
                    "text_offset": offsets}, offset

        def echo_logprobs(prompt_lps: list | None) -> tuple[dict, int]:
            """vLLM's logprobs of an echoed prompt: each prompt token, its log probability (None for the first) and
            its top tokens with itself; and the text offset after them."""
            toks = [token_text(t, as_ids) for t in prompt]
            lps = list(prompt_lps or [])[: len(prompt)]
            lps += [None] * (len(prompt) - len(lps))
            offsets, offset = [], 0
            for t in toks:
                offsets.append(offset)
                offset += len(t)
            top = [None if x is None else {token_text(x.token, as_ids): x.logprob,
                                           **{token_text(t, as_ids): v for t, v in x.top[: params.logprobs]}}
                   for x in lps]
            return {"tokens": toks, "token_logprobs": [None if x is None else x.logprob for x in lps],
                    "top_logprobs": top, "text_offset": offsets}, offset

        def joined(a: dict, b: tuple[dict, int]) -> dict:
            return {k: a[k] + b[0][k] for k in a}

        def join(a, b):
            return (a[0], a[1] + b[1], a[2] + b[2], *b[3:6], b[6] or a[6], a[7] + b[7])

        def runs():
            if body.get("stream") and limits.interval > 1:
                return merge([batched(run(i), limits.interval, join, 3, 5) for i in range(n)])
            return merge([run(i) for i in range(n)])

        if not body.get("stream"):
            got = [{"text": echo, "lps": [], "reason": None, "tokens": 0, "prompt": None, "ids": []}
                   for _ in range(n)]
            try:
                async for i, text, lp, done, why, ct, plp, toks in runs():
                    g = got[i]
                    g["text"] += text
                    g["lps"] += lp
                    g["ids"] += toks
                    g["reason"], g["tokens"] = why, ct
                    if plp:
                        g["prompt"] = plp
            except ValueError as e:
                await abort_all(rids)
                return error(400, str(e))
            choices = []
            for i, g in enumerate(got):
                choice = {"index": i, "text": g["text"], "finish_reason": g["reason"], "logprobs": None}
                if echo_lp:
                    head, offset = echo_logprobs(g["prompt"])
                    choice["logprobs"] = joined(head, token_logprobs(g["lps"], offset))
                elif params.logprobs is not None:
                    choice["logprobs"] = token_logprobs(g["lps"], len(echo))[0]
                if own_prompt_lp and g["prompt"]:
                    choice["prompt_logprobs"] = prompt_entries(g["prompt"])
                if ids_on:
                    choice["prompt_token_ids"], choice["token_ids"] = prompt, g["ids"]
                choices.append(choice)
            return {"id": rid, "object": "text_completion", "created": created,
                    "model": reply_model(body), **tier, "choices": choices,
                    "usage": usage(len(prompt), sum(g["tokens"] for g in got))}

        stream_options = body.get("stream_options") or {}
        include_usage = bool(stream_options.get("include_usage"))
        every_event = include_usage and bool(stream_options.get("continuous_usage_stats"))

        async def events():
            """The stream. With stream_options include_usage and continuous_usage_stats, every chunk has the usage
            counts at that moment, and each engine step sends at least one chunk (with empty text when the step gave
            no text), as in chat replies."""

            def chunk(i: int, text: str, reason=None, lp=None, plp=None, toks=None):
                ch = {"index": i, "text": text, "logprobs": lp, "finish_reason": reason}
                if plp is not None:
                    ch["prompt_logprobs"] = plp
                if ids_on:
                    if not started[i]:
                        ch["prompt_token_ids"] = prompt
                    ch["token_ids"] = toks or []
                started[i] = True
                data = {"id": rid, "object": "text_completion", "created": created,
                        "model": reply_model(body), **tier, "choices": [ch]}
                if every_event:
                    data["usage"] = usage(len(prompt), sum(ctok))
                return "data: " + json.dumps(data, ensure_ascii=False) + "\n\n"

            offsets, ctok, started, echoed = [len(echo)] * n, [0] * n, [False] * n, [not echo_lp] * n
            if echo and not echo_lp:
                for i in range(n):
                    yield chunk(i, echo)
            try:
                async for i, text, lp, done, why, ct, plp, toks in runs():
                    ctok[i] = ct
                    if not echoed[i]:
                        head, offsets[i] = echo_logprobs(plp)
                        yield chunk(i, echo, lp=head)
                        echoed[i] = True
                    block = None
                    if params.logprobs is not None:
                        block, offsets[i] = token_logprobs(lp, offsets[i])
                    prompt_lp = prompt_entries(plp) if own_prompt_lp and plp else None
                    if text or done or lp or (ids_on and toks) or every_event:
                        yield chunk(i, text, why if done else None, block, prompt_lp, toks)
            except (ValueError, RuntimeError) as e:
                await abort_all(rids)
                yield "data: " + json.dumps({"error": {"message": str(e), "type": "server_error"}}) + "\n\n"
            if include_usage:
                yield "data: " + json.dumps({"id": rid, "object": "text_completion", "created": created,
                                             "model": reply_model(body), **tier, "choices": [],
                                             "usage": usage(len(prompt), sum(ctok))}) + "\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(guarded(request, events(), rids, limits.ping), media_type="text/event-stream")

    @app.get("/metrics")
    async def metrics():
        s = client.stats or {}
        used = s.get("kv_blocks_total", 0) - s.get("kv_blocks_free", 0)
        lines = []

        def m(name, kind, value, help_text):
            lines.extend([f"# HELP seventy:{name} {help_text}", f"# TYPE seventy:{name} {kind}",
                          f"seventy:{name} {value}"])

        m("num_requests_running", "gauge", s.get("running", 0), "Sequences in the running batch.")
        m("num_requests_waiting", "gauge", s.get("waiting", 0), "Requests waiting for a slot.")
        m("kv_cache_usage", "gauge", (used / s["kv_blocks_total"]) if s.get("kv_blocks_total") else 0,
          "Fraction of KV cache blocks in use.")
        m("kv_cache_tokens", "gauge", s.get("kv_blocks_total", 0) * s.get("block_size", 0), "KV cache capacity.")
        m("prompt_tokens_total", "counter", s.get("prompt_tokens", 0), "Prompt tokens computed.")
        m("generation_tokens_total", "counter", s.get("generated_tokens", 0), "Tokens generated.")
        m("requests_total", "counter", s.get("requests", 0), "Requests accepted.")
        m("requests_finished_total", "counter", s.get("finished", 0), "Requests finished.")
        m("requests_aborted_total", "counter", s.get("aborted", 0), "Requests aborted.")
        m("preemptions_total", "counter", s.get("preemptions", 0), "Sequences preempted.")
        m("engine_steps_total", "counter", s.get("steps", 0), "Engine iterations.")
        m("invalid_tool_calls_total", "counter", invalid_calls[0],
          "Tool calls of replies sent with an error field (arguments not JSON or not of the schema's types).")
        m("step_time_ms", "gauge", round(s.get("step_ms", 0.0), 3), "Smoothed engine iteration time.")
        m("prefix_cache_hits_total", "counter", s.get("cache_hits", 0), "Requests that reused a prefix-cache entry.")
        m("prefix_cache_hit_tokens_total", "counter", s.get("cache_hit_tokens", 0),
          "Prompt tokens reused from the prefix cache (not computed).")
        m("host_cache_stored_total", "counter", s.get("host_stored", 0),
          "Prefix-cache entries moved to host memory instead of being dropped.")
        m("host_cache_hits_total", "counter", s.get("host_hits", 0),
          "Requests that reused a prefix-cache entry from host memory (also in prefix_cache_hits_total).")
        m("host_cache_hit_tokens_total", "counter", s.get("host_hit_tokens", 0),
          "Prompt tokens copied back from host memory (also in prefix_cache_hit_tokens_total).")
        m("spec_verify_steps_total", "counter", s.get("verify_steps", 0), "Speculative verify rows (one per sequence).")
        m("spec_draft_tokens_total", "counter", s.get("drafted_tokens", 0), "Draft tokens proposed for verification.")
        m("spec_accepted_tokens_total", "counter", s.get("accepted_tokens", 0), "Draft tokens accepted.")
        m("spec_graph_verify_rows_total", "counter", s.get("verify_rows", 0),
          "Verify rows of the speculative steps in CUDA graphs (steps on the host path do not count).")
        m("spec_plain_steps_total", "counter", s.get("plain_steps", 0),
          "Decode rows without drafts (one per sequence), where plain decode gave more tokens per second.")
        at = s.get("accepted_at") or []
        if at:
            lines.extend(["# HELP seventy:spec_accepted_tokens_per_pos_total Verify rows that accepted the draft at "
                          "each position (0 is the first draft).",
                          "# TYPE seventy:spec_accepted_tokens_per_pos_total counter"]
                         + [f'seventy:spec_accepted_tokens_per_pos_total{{position="{j}"}} {v}'
                            for j, v in enumerate(at)])
        host = s.get("host_steps") or {}
        if host:
            lines.extend(["# HELP seventy:spec_host_steps_total Speculative decode steps outside the CUDA graphs (the "
                          "whole batch on the host path), by the reason of the first sequence that needs it.",
                          "# TYPE seventy:spec_host_steps_total counter"]
                         + [f'seventy:spec_host_steps_total{{reason="{k}"}} {v}' for k, v in sorted(host.items())])
        if "expert_disk_reads" in s:
            m("expert_disk_hits_total", "counter", s["expert_disk_hits"],
              "Offloaded experts that a step needed and the host cache of the expert disk tier had (first GPU).")
            m("expert_disk_reads_total", "counter", s["expert_disk_reads"],
              "Offloaded experts read from the model files by the expert disk tier (first GPU).")
            m("expert_disk_read_bytes_total", "counter", s["expert_disk_read_bytes"],
              "Bytes read from the model files by the expert disk tier (first GPU).")
            m("expert_disk_read_seconds_total", "counter", s["expert_disk_read_s"],
              "Seconds spent in those reads, summed over the read threads (first GPU).")
        m("vision_encodes_total", "counter", s.get("images", 0), "Images and video frame pairs encoded.")
        m("gpu_alloc_retries_total", "counter", s.get("alloc_retries", 0),
          "Allocations on all GPUs of the engine that the PyTorch allocator retried after it freed its cached "
          "memory (memory full or in pieces too small); the activation reserve counts the memory that the steps "
          "map, so a retry means a step needed more.")
        m("gpu_alloc_ooms_total", "counter", s.get("alloc_ooms", 0),
          "Allocations on the first GPU that failed: out of memory.")
        m("gpu_activation_peak_bytes", "gauge", s.get("activation_peak", 0),
          "The most memory that the steps allocated on the first GPU beyond the memory allocated at ready (the "
          "activation reserve's measured activations hold it).")
        m("gpu_outside_pool_growth_bytes", "gauge", s.get("outside_growth", 0),
          "The most growth since ready of the memory in use on the first GPU outside PyTorch's pool (kernel code "
          "that CUDA loads at a kernel's first run, library buffers, other programs): the pool keeps memory free "
          "for it (/info memory.outside_keep).")
        m("uptime_seconds", "gauge", round(s.get("uptime_s", 0.0), 1), "Seconds since the engine started.")
        lines.extend(client.ttft.lines("seventy:time_to_first_token_seconds",
                                       "Time from the HTTP request to its first token."))
        lines.extend(client.latency.lines("seventy:request_latency_seconds",
                                          "Time from the HTTP request to its last token."))
        return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")

    @app.get("/info")
    async def info(request: Request):
        check_key(request)
        return {"served_model_name": config.served_model_name, "model": str(model_path), "version": __version__,
                "sampling": defaults, **client.info}

    return app


def run(config: ServerConfig, host: str, port: int) -> None:
    """Serve the API of config on host:port. The start of the app gives the "server" stage line with this address
    when the engine is ready (uvicorn prints no start line at the "warning" log level)."""
    import uvicorn

    app = create_app(config)
    app.state.address = f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"
    uvicorn.run(app, host=host, port=port, log_level="warning", timeout_graceful_shutdown=10)
