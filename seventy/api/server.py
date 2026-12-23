"""OpenAI-compatible HTTP API over the engine process."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from .. import __version__, families, multimodal
from ..config import ENGINE_SAMPLING_KEYS, SAMPLING_KEYS, load_config, model_sampling
from ..engine import constrain
from ..engine.engine import EngineConfig
from ..engine.sampling import SamplingParams
from . import qwen4_chat
from .chat import TemplateError
from .core import EngineClient
from .detok import IncrementalDecoder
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


def logit_bias(raw, vocab: int) -> tuple[tuple[int, float], ...]:
    """The OpenAI logit_bias field (token id, as a string or a number, to a value from -100 to 100) as pairs."""
    if not raw:
        return ()
    if not isinstance(raw, dict):
        raise ValueError("logit_bias must be an object of token ids and values")
    out = []
    for k, v in raw.items():
        try:
            t, b = int(k), float(v)
        except (TypeError, ValueError):
            raise ValueError(f"logit_bias: {k!r}: {v!r} is not a token id and a number") from None
        if not 0 <= t < vocab:
            raise ValueError(f"logit_bias: token id {t} is not in the vocabulary (0 to {vocab - 1})")
        out.append((t, b))
    return tuple(out)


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
    from .parsing import THINK_END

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
    for key in ("reasoning_effort", "response_format", "continue_final_message"):
        if body.get(key) and key not in own:
            kwargs[key] = body[key]
    return kwargs


def call_entry(call) -> dict:
    """The OpenAI form of a tool call of a reply (id, type, function), with an "error" field that says why the call
    is not valid when the reply parser found it so (arguments that are not JSON, a value not of its schema's type)."""
    out = {"id": call.id, "type": "function", "function": {"name": call.name, "arguments": call.arguments}}
    if call.error:
        out["error"] = call.error
    return out


def _stop_list(stop) -> list[str]:
    if stop is None:
        return []
    return [stop] if isinstance(stop, str) else [s for s in stop if s]


class StopFilter:
    """Holds back text that could be the start of a stop string; reports when a stop string appears."""

    def __init__(self, stops: list[str]):
        self.stops = stops
        self.held = ""
        self.hit = False

    def feed(self, text: str, final: bool = False) -> str:
        if not self.stops:
            return text
        self.held += text
        for s in self.stops:
            i = self.held.find(s)
            if i >= 0:
                out, self.held, self.hit = self.held[:i], "", True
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

    bos = getattr(tokenizer, "bos_id", None)

    def text_prompt(text: str) -> list[int]:
        """The token ids of a plain-text prompt: with the tokenizer's start token first when it has one (Mistral's
        <s>, which vLLM adds too)."""
        ids = encode_text(tokenizer, text)
        return [bos, *ids] if bos is not None else ids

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
        p = settings_params(
            request_sampling(defaults, body), chat_setup.closing, thinking,
            max_tokens=max(1, max_tokens), seed=body.get("seed"),
            stop_token_ids=tuple(body.get("stop_token_ids") or ()), ignore_eos=bool(body.get("ignore_eos", False)),
            logprobs=n_lp, prompt_logprobs=body.get("prompt_logprobs"), min_tokens=int(body.get("min_tokens") or 0),
            logit_bias=logit_bias(body.get("logit_bias"), model_cfg.text.vocab_size))
        p.check()
        return p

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

    def logprob_entry(lp) -> dict:
        tok = tokenizer.decode([lp.token], skip_special_tokens=False)
        return {"token": tok, "logprob": lp.logprob, "bytes": list(tok.encode()),
                "top_logprobs": [{"token": tokenizer.decode([t], skip_special_tokens=False), "logprob": v,
                                  "bytes": list(tokenizer.decode([t], skip_special_tokens=False).encode())}
                                 for t, v in lp.top]}

    @app.get("/health")
    async def health():
        if client.dead:
            return error(503, client.dead, "server_error")
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models(request: Request):
        check_key(request)
        return {"object": "list", "data": [{"id": config.served_model_name, "object": "model", "created": 0,
                                            "owned_by": "seventy", "max_model_len": max_len}]}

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

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        arrival = time.time()
        check_key(request)
        body = await request.json()
        if int(body.get("n") or 1) != 1:
            return error(400, "only n = 1 is supported")
        try:
            rules = ReplyRules(body)
            prompt, thinking, tools, images = await asyncio.to_thread(chat_prompt, body)
            params = sampling(body, len(prompt), thinking)
            params.constraint = await asyncio.to_thread(rules.constraint, reply_format, tools, thinking,
                                                        not (params.min_tokens or params.ignore_eos))
            params.check()
        except (ValueError, TemplateError) as e:
            return error(400, str(e))
        if len(prompt) >= max_len:
            return error(400, f"the prompt has {len(prompt)} tokens; the limit is {max_len - 1}")
        rid = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        stops = StopFilter(_stop_list(body.get("stop")))
        want_lp = params.logprobs is not None

        async def run():
            dec = IncrementalDecoder(chat_setup.reply_tokenizer or tokenizer)
            parser = chat_setup.parser(thinking, tools)
            out_tokens, held, made = 0, "", []
            async for out in client.generate(prompt, params, rid, images=images, arrival=arrival):
                out_tokens = out.output_tokens
                text = dec.push(out.new_tokens)
                if out.finished:
                    text += dec.flush()
                d = parser.feed(text, final=out.finished)
                content = stops.feed(d.content, final=out.finished)
                calls, enough = rules.keep(d.tool_calls)
                made += calls
                reason = out.finish_reason
                if (stops.hit or enough) and not out.finished:
                    await client.abort(rid)
                    reason, out.finished = "stop", True
                held += content
                if rules.hold:
                    content = held if out.finished else ""
                if out.finished:
                    rules.check(held, made, reason)
                yield (d.reasoning, content, calls, out.new_logprobs, out.finished, reason, out.prompt_tokens,
                       out_tokens)
                if out.finished:
                    return

        if not body.get("stream"):
            reasoning, content, calls, lps, reason, ptok, ctok = "", "", [], [], None, len(prompt), 0
            try:
                async for r, c, tc, lp, done, why, pt, ct in run():
                    reasoning, content, calls, lps = reasoning + r, content + c, calls + tc, lps + lp
                    reason, ptok, ctok = why, pt or ptok, ct
            except ReplyError as e:
                return error(500, str(e), "server_error")
            except ValueError as e:
                return error(400, str(e))
            if calls and reason == "stop":
                reason = "tool_calls"
            message = {"role": "assistant", "content": content if (content or not calls) else None}
            if thinking or reasoning:
                message["reasoning_content"] = message["reasoning"] = reasoning
            if calls:
                message["tool_calls"] = [call_entry(c) for c in calls]
                invalid_calls[0] += sum(1 for c in calls if c.error)
            choice = {"index": 0, "message": message, "finish_reason": reason,
                      "logprobs": {"content": [logprob_entry(x) for x in lps]} if want_lp else None}
            return {"id": rid, "object": "chat.completion", "created": created, "model": config.served_model_name,
                    "choices": [choice], "usage": usage(ptok, ctok)}

        stream_options = body.get("stream_options") or {}
        include_usage = bool(stream_options.get("include_usage"))
        every_event = include_usage and bool(stream_options.get("continuous_usage_stats"))

        async def events():
            """The stream. With stream_options include_usage and continuous_usage_stats (the names that vLLM uses),
            every chunk has the usage counts at that moment, and each engine step sends at least one chunk (with an
            empty delta when the step gave no text), so a client can count the tokens of every step exactly."""
            n_calls, ptok, ctok = 0, len(prompt), 0

            def chunk(delta: dict, reason=None, lp=None):
                ch = {"index": 0, "delta": delta, "finish_reason": reason}
                if want_lp:
                    ch["logprobs"] = {"content": [logprob_entry(x) for x in (lp or [])]}
                data = {"id": rid, "object": "chat.completion.chunk", "created": created,
                        "model": config.served_model_name, "choices": [ch]}
                if every_event:
                    data["usage"] = usage(ptok, ctok)
                return "data: " + json.dumps(data, ensure_ascii=False) + "\n\n"

            yield chunk({"role": "assistant", "content": ""})
            try:
                async for r, c, tc, lp, done, why, pt, ct in run():
                    ptok, ctok = pt or ptok, ct
                    if every_event and not (r or c or tc or done):
                        yield chunk({}, lp=lp)
                        lp = None
                    if r:
                        yield chunk({"reasoning_content": r, "reasoning": r}, lp=lp)
                        lp = None
                    if c:
                        yield chunk({"content": c}, lp=lp)
                        lp = None
                    for call in tc:
                        yield chunk({"tool_calls": [{"index": n_calls, **call_entry(call)}]})
                        invalid_calls[0] += 1 if call.error else 0
                        n_calls += 1
                    if done:
                        reason = "tool_calls" if (n_calls and why == "stop") else why
                        yield chunk({}, reason=reason)
            except (ValueError, RuntimeError, ReplyError) as e:
                yield "data: " + json.dumps({"error": {"message": str(e), "type": "server_error"}}) + "\n\n"
            if include_usage:
                yield "data: " + json.dumps({"id": rid, "object": "chat.completion.chunk", "created": created,
                                             "model": config.served_model_name, "choices": [],
                                             "usage": usage(ptok, ctok)}) + "\n\n"
            yield "data: [DONE]\n\n"

        async def guarded():
            try:
                async for e in events():
                    if await request.is_disconnected():
                        await client.abort(rid)
                        return
                    yield e
            except asyncio.CancelledError:
                await client.abort(rid)
                raise

        return StreamingResponse(guarded(), media_type="text/event-stream")

    @app.post("/v1/completions")
    async def completions(request: Request):
        arrival = time.time()
        check_key(request)
        body = await request.json()
        raw = body.get("prompt", "")
        if isinstance(raw, list) and raw and isinstance(raw[0], int):
            prompt = list(raw)
        elif isinstance(raw, list):
            if len(raw) != 1:
                return error(400, "only one prompt per request is supported")
            prompt = await asyncio.to_thread(text_prompt, raw[0])
        else:
            prompt = await asyncio.to_thread(text_prompt, raw)
        try:
            params = sampling(body, len(prompt))
        except ValueError as e:
            return error(400, str(e))
        if not prompt or len(prompt) >= max_len:
            return error(400, f"the prompt must have 1 to {max_len - 1} tokens")
        rid = f"cmpl-{uuid.uuid4().hex}"
        stops = StopFilter(_stop_list(body.get("stop")))
        dec = IncrementalDecoder(tokenizer)
        text, tokens, lps, reason, prompt_lps, ctok = "", [], [], None, None, 0
        try:
            async for out in client.generate(prompt, params, rid, arrival=arrival):
                piece = dec.push(out.new_tokens) + (dec.flush() if out.finished else "")
                text += stops.feed(piece, final=out.finished)
                tokens += out.new_tokens
                lps += out.new_logprobs
                reason, ctok = out.finish_reason, out.output_tokens
                if out.finished:
                    prompt_lps = out.prompt_logprobs
                if stops.hit and not out.finished:
                    await client.abort(rid)
                    reason = "stop"
                    break
        except ValueError as e:
            return error(400, str(e))
        if body.get("echo"):
            text = tokenizer.decode(prompt, skip_special_tokens=False) + text
        choice = {"index": 0, "text": text, "finish_reason": reason, "logprobs": None}
        if params.logprobs is not None:
            toks = [tokenizer.decode([x.token], skip_special_tokens=False) for x in lps]
            offsets, pos = [], 0
            for t in toks:
                offsets.append(pos)
                pos += len(t)
            choice["logprobs"] = {"tokens": toks, "token_logprobs": [x.logprob for x in lps],
                                  "top_logprobs": [{tokenizer.decode([t], skip_special_tokens=False): v
                                                    for t, v in x.top} for x in lps], "text_offset": offsets}
        if params.prompt_logprobs is not None and prompt_lps:
            entries = [None]
            for i, x in enumerate(prompt_lps[1:], start=1):
                if x is None:
                    entries.append(None)
                    continue
                e = {str(x.token): {"logprob": x.logprob, "rank": x.rank,
                                    "decoded_token": tokenizer.decode([x.token], skip_special_tokens=False)}}
                for r, (t, v) in enumerate(x.top, start=1):
                    e.setdefault(str(t), {"logprob": v, "rank": r,
                                          "decoded_token": tokenizer.decode([t], skip_special_tokens=False)})
                entries.append(e)
            choice["prompt_logprobs"] = entries
        return {"id": rid, "object": "text_completion", "created": int(time.time()),
                "model": config.served_model_name, "choices": [choice], "usage": usage(len(prompt), ctok)}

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
        m("vision_encodes_total", "counter", s.get("images", 0), "Images and video frame pairs encoded.")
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
    import uvicorn

    uvicorn.run(create_app(config), host=host, port=port, log_level="warning", timeout_graceful_shutdown=10)
