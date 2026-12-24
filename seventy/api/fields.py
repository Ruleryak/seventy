"""The request fields of the chat and completion endpoints.

The fields come from the OpenAI API and from the OpenAI-compatible servers of vLLM (ChatCompletionRequest,
CompletionRequest, SamplingParams) and llama.cpp (tools/server: /completion options, which its /v1 endpoints take
too). Each field is in one of three groups:

- TAKEN: the server applies the field (seventy.api.server).
- REFUSED: the field does not apply to this engine. A request that gives such a field with a value other than its
  neutral value (the value that changes nothing) gets HTTP 400 with the reason. The neutral value is accepted, so a
  client that sends every field with its default value still works.
- unknown (in no group): the server prints the field name once and continues, as vLLM does.
"""

from __future__ import annotations

from collections.abc import Callable

CHAT = "chat"
COMPLETIONS = "completions"


def _off(value) -> bool:
    """None, false, zero, an empty string, list or object."""
    return value is None or value is False or (not isinstance(value, bool) and value in (0, "", [], {}))


def _one_of(*values) -> Callable[[object], bool]:
    """None or one of values (true and false match only themselves, not 1 and 0)."""
    def neutral(value) -> bool:
        if value is None:
            return True
        for v in values:
            if value is v if isinstance(v, bool) or isinstance(value, bool) else value == v:
                return True
        return False

    return neutral


TAKEN_BOTH = {
    "model", "stream", "stream_options", "max_tokens", "max_completion_tokens", "n", "temperature", "top_p", "top_k", "min_p",
    "presence_penalty", "frequency_penalty", "repetition_penalty", "seed", "stop", "stop_token_ids", "ignore_eos",
    "min_tokens", "logit_bias", "logprobs", "prompt_logprobs", "penalty_window", "user",
    "session_id", "request_id", "include_stop_str_in_output", "skip_special_tokens", "return_token_ids",
    "return_tokens", "return_tokens_as_token_ids", "truncate_prompt_tokens", "truncation_side", "add_special_tokens",
    "stream_interval", "sse_ping_interval", "t_max_predict_ms", "n_indent", "allowed_token_ids", "bad_words",
    "logprob_token_ids", "repetition_detection", "repeat_last_n", "typical_p", "top_n_sigma", "xtc_probability",
    "xtc_threshold", "dynatemp_range", "dynatemp_exponent", "min_keep", "dry_multiplier", "dry_base",
    "dry_allowed_length", "dry_penalty_last_n", "dry_sequence_breakers", "mirostat", "mirostat_tau", "mirostat_eta",
    "adaptive_target", "adaptive_decay", "samplers", "cache_salt", "cache_prompt", "service_tier", "priority",
}
"""Fields that both endpoints apply. user, session_id: ids for the client's own records, which vLLM takes without
effect on the reply. return_tokens: llama.cpp's field, which gives the ids as vLLM's return_token_ids. service_tier
(OpenAI) and priority (vLLM): the order in which waiting requests start (SERVICE_TIERS)."""
TAKEN_CHAT = {
    "messages", "top_logprobs", "tools", "tool_choice", "parallel_tool_calls",
    "response_format", "reasoning_effort", "chat_template_kwargs", "include_reasoning", "return_prompt_text",
    "thinking_budget", "thinking_token_budget", "reasoning_budget_tokens", "thinking_budget_tokens",
    "reasoning_budget_message", "reasoning_format", "add_generation_prompt", "continue_final_message", "documents",
    "echo", "json_schema", "grammar", "structured_outputs",
}
TAKEN_COMPLETIONS = {"prompt", "echo"}

REFUSED: dict[str, tuple[Callable[[object], bool], str]] = {
    # vLLM, both endpoints
    "use_beam_search": (_off, "seventy has no beam search"),
    "spaces_between_special_tokens": (_one_of(True), "the tokenizers of seventy decode special tokens without added "
                                                     "spaces (as vLLM's fast tokenizers do)"),
    "length_penalty": (_one_of(1, 1.0), "length_penalty applies to beam search, which seventy does not have"),
    "watermarking": (_off, "seventy has no watermark"),
    "kv_transfer_params": (_off, "seventy has no disaggregated serving (KV transfer between servers)"),
    "ec_transfer_params": (_off, "seventy has no disaggregated serving (encoder cache transfer between servers)"),
    "vllm_xargs": (_off, "seventy has no vLLM extensions"),
    "return_weight_versions": (_off, "seventy does not change the weights while it serves"),
    "routed_experts_prompt_start": (_off, "seventy does not return the routed experts"),
    "return_token_offsets": (_off, "return_token_offsets applies to vLLM's render endpoints only"),
    "mm_payload": (_one_of("tensors"), "mm_payload applies to vLLM's render endpoints only"),
    "return_mm_kwargs": (_one_of(True), "return_mm_kwargs applies to vLLM's render endpoints only"),
    "media_io_kwargs": (_off, "seventy reads images and videos with the server's settings (--max-image-pixels)"),
    "mm_processor_kwargs": (_off, "seventy prepares images and videos with the server's settings "
                                  "(--max-image-pixels)"),
    "chat_template": (_off, "seventy uses the model's own chat template (a template from a request is not run)"),
    "prompt_embeds": (_off, "seventy takes prompts as text or token ids, not as embeddings"),
    "suffix": (_off, "seventy has no fill-in-the-middle completion"),
    "best_of": (_one_of(1), "seventy has no best_of (vLLM and llama.cpp refuse it too)"),
    # llama.cpp
    "n_keep": (_one_of(0, -1), "seventy never shifts the context (llama.cpp's --context-shift); a prompt longer "
                               "than the context is refused"),
    "n_discard": (_off, "seventy never shifts the context (llama.cpp's --context-shift)"),
    "n_cache_reuse": (_off, "the prefix cache of seventy reuses whole prefixes only (no KV shifting)"),
    "id_slot": (_one_of(-1), "seventy has no slots that a request can select"),
    "lora": (_off, "seventy has no LoRA adapters"),
    "backend_sampling": (_off, "seventy selects the sampling device itself"),
    "grammar_lazy": (_off, "llama.cpp's lazy grammars are not supported (grammar, json_schema, response_format and "
                    "tool_choice are)"),
    "grammar_triggers": (_off, "llama.cpp's lazy grammars are not supported (grammar, json_schema, response_format and "
                    "tool_choice are)"),
    "preserved_tokens": (_off, "llama.cpp's lazy grammars are not supported (grammar, json_schema, response_format and "
                    "tool_choice are)"),
    "response_fields": (_off, "the responses of seventy have the OpenAI form"),
    "return_progress": (_off, "the responses of seventy have the OpenAI form (no prompt progress)"),
    "timings_per_token": (_off, "the responses of seventy have the OpenAI form (timings are in /metrics)"),
    "post_sampling_probs": (_off, "the logprobs of seventy are those of the raw model distribution"),
    "verbose": (_off, "the responses of seventy have the OpenAI form"),
    "prompt_hints": (_off, "seventy does not change the messages of a request"),
    "reasoning_control": (_off, "seventy has no endpoint that ends the thinking of a running request"),
    "reasoning_budget_start_tag": (_off, "the thinking tags of a budget come from the model's chat encoding"),
    "reasoning_budget_end_tags": (_off, "the thinking tags of a budget come from the model's chat encoding"),
    "reasoning_budget_end_tag": (_off, "the thinking tags of a budget come from the model's chat encoding"),
    # OpenAI API fields that change the reply
    "functions": (_off, "use tools (the functions field of the OpenAI API is replaced by tools)"),
    "function_call": (_off, "use tool_choice (the function_call field of the OpenAI API is replaced by tool_choice)"),
    "modalities": (lambda v: v is None or v == ["text"], "seventy replies with text only"),
    "audio": (_off, "seventy replies with text only"),
    "web_search_options": (_off, "seventy has no web search"),
}
"""Fields that do not apply to this engine: name -> (neutral value test, reason)."""

REFUSED_CHAT: dict[str, tuple[Callable[[object], bool], str]] = {}
THINKING_CHAT_ONLY = "a thinking budget applies to chat requests (the chat prompt tells where the thinking starts)"
REFUSED_COMPLETIONS = {
    "response_format": (_off, "constrained decoding applies to chat requests"),
    "json_schema": (_off, "constrained decoding applies to chat requests"),
    "grammar": (_off, "constrained decoding applies to chat requests"),
    "structured_outputs": (_off, "constrained decoding applies to chat requests"),
    "thinking_budget": (_off, THINKING_CHAT_ONLY),
    "thinking_token_budget": (_one_of(-1), THINKING_CHAT_ONLY),
    "reasoning_budget_tokens": (_one_of(-1), THINKING_CHAT_ONLY),
    "thinking_budget_tokens": (_one_of(-1), THINKING_CHAT_ONLY),
    "reasoning_budget_message": (_off, THINKING_CHAT_ONLY),
    "continue_final_message": (_off, "continue_final_message applies to chat requests"),
    "reasoning_format": (_one_of("none", "auto"), "a completion reply is plain text (no reasoning field)"),
}

SERVICE_TIERS = {"auto": ("default", 0), "default": ("default", 0), "priority": ("priority", -1), "flex": ("flex", 1)}
"""OpenAI's service_tier values -> (the tier in the reply, SamplingParams.tier). auto is the normal tier, which the
reply gives as default, as the OpenAI API does."""


def service_tier(body: dict) -> tuple[str | None, int]:
    """The request's service_tier as (the value for the reply, or None when the request has no service_tier; the
    scheduler tier). Raises ValueError for other values."""
    value = body.get("service_tier")
    if value is None:
        return None, 0
    if not isinstance(value, str) or value not in SERVICE_TIERS:
        raise ValueError("service_tier must be auto, default, flex or priority")
    return SERVICE_TIERS[value]


def tier_reply(body: dict) -> dict:
    """The service_tier entry of a reply and of each stream chunk: empty when the request has no service_tier."""
    value = service_tier(body)[0]
    return {} if value is None else {"service_tier": value}


NOT_YET = "seventy does not apply this field yet"

STREAM_TAKEN = {"include_usage", "continuous_usage_stats"}
"""The stream_options fields that the server applies (continuous_usage_stats in chat replies only)."""
STREAM_REFUSED = {COMPLETIONS: {"continuous_usage_stats": NOT_YET}}
"""The stream_options fields of vLLM that the server refuses when they are on, by endpoint: name -> reason."""


ALIASES = {"n_cmpl": "n", "n_predict": "max_tokens", "repeat_penalty": "repetition_penalty"}
"""llama.cpp's names of fields that vLLM and the OpenAI API name otherwise: llama.cpp name -> name. repeat_penalty
counts the tokens that repetition_penalty counts (the prompt and the output)."""
N_MAX = 128
"""Most choices (n) of one request."""


STRUCTURED_KINDS = ("json", "json_object", "regex", "choice", "grammar")
"""The kinds of vLLM's structured_outputs that constrained decoding takes (one per request)."""
STRUCTURED_OPTIONS = ("disable_fallback", "disable_any_whitespace", "disable_additional_properties",
                      "whitespace_pattern")
"""Options of vLLM's structured_outputs that change nothing here (llguidance has no fallback backend; the JSON
grammar allows the whitespace that the JSON schema allows)."""


def _formats(body: dict) -> dict:
    """A chat request with its reply format in the fields that constrained decoding reads: llama.cpp's json_schema
    and vLLM's structured_outputs json and json_object as response_format (so that a chat template that names the
    schema shows it), vLLM's regex and choice as a Lark grammar and its grammar as text in grammar, llama.cpp's
    grammar (GBNF or Lark text) as it is (seventy.api.reply_rules.ReplyRules). ValueError for more than one format,
    a structured_outputs with no kind, another kind (structural_tag) or more than one, and values of the wrong
    type."""
    import json

    def given(name: str) -> bool:
        value = body.get(name)
        if name == "response_format":
            return isinstance(value, dict) and value.get("type", "text") != "text" or not (
                value is None or isinstance(value, dict))
        return not _off(value)

    formats = [n for n in ("response_format", "json_schema", "grammar", "structured_outputs") if given(n)]
    if len(formats) > 1:
        raise ValueError(f"the request gives the reply format in {' and '.join(formats)}: give one of them")
    out = {k: v for k, v in body.items() if k not in ("json_schema", "grammar", "structured_outputs")}
    if not formats or formats[0] == "response_format":
        return out
    value = body[formats[0]]
    if formats[0] == "json_schema":
        if not isinstance(value, dict):
            raise ValueError("json_schema must be a JSON schema (an object)")
        out["response_format"] = {"type": "json_schema", "json_schema": {"name": "json_schema", "schema": value}}
        return out
    if formats[0] == "grammar":
        if not isinstance(value, str):
            raise ValueError("grammar must be a grammar text (GBNF or Lark)")
        out["grammar"] = value
        return out
    if not isinstance(value, dict):
        raise ValueError("structured_outputs must be an object")
    other = [k for k in value if k not in STRUCTURED_KINDS + STRUCTURED_OPTIONS and not _off(value[k])]
    if other:
        raise ValueError(f"structured_outputs {other[0]} is not supported (one of {', '.join(STRUCTURED_KINDS)})")
    kinds = [k for k in STRUCTURED_KINDS if not _off(value.get(k))]
    if len(kinds) != 1:
        raise ValueError(f"structured_outputs needs exactly one of {', '.join(STRUCTURED_KINDS)}")
    kind, spec = kinds[0], value[kinds[0]]
    if kind == "json":
        schema = json.loads(spec) if isinstance(spec, str) else spec
        if not isinstance(schema, dict):
            raise ValueError("structured_outputs json must be a JSON schema (an object, or its JSON text)")
        out["response_format"] = {"type": "json_schema", "json_schema": {"name": "json", "schema": schema}}
    elif kind == "json_object":
        out["response_format"] = {"type": "json_object"}
    elif kind == "regex":
        if not isinstance(spec, str):
            raise ValueError("structured_outputs regex must be a string")
        out["grammar"] = "start: /" + spec.replace("/", "\\/") + "/"
    elif kind == "choice":
        if not isinstance(spec, list) or not spec or not all(isinstance(c, str) for c in spec):
            raise ValueError("structured_outputs choice must be a list of strings")
        out["grammar"] = "start: " + " | ".join(json.dumps(c, ensure_ascii=False) for c in spec)
    else:
        if not isinstance(spec, str):
            raise ValueError("structured_outputs grammar must be a grammar text")
        out["grammar"] = spec
    return out


def normalize(body: dict, endpoint: str) -> dict:
    """The request with llama.cpp's names (ALIASES, n_probs) replaced by the names that the server reads, and in a
    chat request the reply format of json_schema, grammar and structured_outputs in response_format or grammar
    (_formats). An alias
    and its name with different values, n_predict 0 (llama.cpp: read the prompt only), an n out of range and a chat
    top_logprobs without logprobs true are refused (ValueError). n_predict -1 (llama.cpp: no limit) is the same as no
    max_tokens."""
    out = dict(body)
    for alias, name in ALIASES.items():
        if alias not in out:
            continue
        value = out.pop(alias)
        if value is None or (alias == "n_predict" and value == -1 and not isinstance(value, bool)):
            continue
        if alias == "n_predict" and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
            raise ValueError("n_predict must be -1 (no limit) or at least 1 (0, which reads the prompt only, is not "
                             "supported)")
        if out.get(name) is not None and out[name] != value:
            raise ValueError(f"{alias} and {name} have different values: give one of them")
        out[name] = value
    probs = out.pop("n_probs", None)
    if probs is not None:
        if isinstance(probs, bool) or not isinstance(probs, int) or probs < 0:
            raise ValueError("n_probs must be a number of at least 0")
        if probs and endpoint == CHAT:
            if out.get("logprobs") is False or out.get("top_logprobs") not in (None, probs):
                raise ValueError("n_probs and logprobs / top_logprobs have different values: give one of them")
            out["logprobs"], out["top_logprobs"] = True, probs
        elif probs:
            if out.get("logprobs") not in (None, probs):
                raise ValueError("n_probs and logprobs have different values: give one of them")
            out["logprobs"] = probs
    if endpoint == CHAT:
        out = _formats(out)
    n = out.get("n")
    if n is not None and (isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= N_MAX):
        raise ValueError(f"n must be 1 to {N_MAX}")
    top = out.get("top_logprobs")
    if endpoint == CHAT and top not in (None, 0) and out.get("logprobs") is not True:
        raise ValueError("top_logprobs needs logprobs true (as vLLM and llama.cpp)")
    return out


BUDGET_FIELDS = ("thinking_token_budget", "reasoning_budget_tokens", "thinking_budget_tokens")
"""The thinking budget fields of vLLM (thinking_token_budget) and llama.cpp (reasoning_budget_tokens, and its other
name thinking_budget_tokens)."""
REASONING_FORMATS = ("auto", "deepseek", "deepseek-legacy", "none")
"""llama.cpp's reasoning_format values: auto and deepseek give the reasoning in reasoning_content; deepseek-legacy
streams it in the content between the thinking tags; none gives the reply's text as it is in the content (no
reasoning and no tool calls taken out of it: llama.cpp's "raw generated text")."""


def thinking_budget(body: dict) -> tuple[int | None, bool]:
    """(the thinking budget that a chat request's own fields give, None when they give none; whether the thinking
    closes at once). seventy's thinking_budget: N tokens, 0 none. vLLM's thinking_token_budget: N tokens, 0 close at
    once, -1 none. llama.cpp's reasoning_budget_tokens: N tokens, 0 close at once, -1 the server's budget. Fields
    with different values are refused (ValueError)."""
    got = set()
    own = body.get("thinking_budget")
    if own is not None:
        if isinstance(own, bool) or not isinstance(own, int) or own < 0:
            raise ValueError("thinking_budget must be a number of at least 0")
        got.add((own, False))
    for name in BUDGET_FIELDS:
        value = body.get(name)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < -1:
            raise ValueError(f"{name} must be -1 or a number of at least 0")
        if value == -1:
            if name == "thinking_token_budget":
                got.add((0, False))
            continue
        got.add((value, False) if value else (0, True))
    if len(got) > 1:
        raise ValueError("the thinking budget fields of the request have different values: give one of them")
    return got.pop() if got else (None, False)


def taken(endpoint: str) -> set[str]:
    """The fields that an endpoint applies."""
    return TAKEN_BOTH | set(ALIASES) | {"n_probs"} | (TAKEN_CHAT if endpoint == CHAT else TAKEN_COMPLETIONS)


def refused(endpoint: str) -> dict[str, tuple[Callable[[object], bool], str]]:
    """The fields that an endpoint refuses when they are not neutral: name -> (neutral value test, reason)."""
    own = REFUSED_CHAT if endpoint == CHAT else REFUSED_COMPLETIONS
    out = {**REFUSED, **own}
    for name in taken(endpoint):
        out.pop(name, None)
    return out


def check(body: dict, endpoint: str) -> list[str]:
    """Raise ValueError for the first refused field of a request that has a value other than its neutral value; else
    return the names of the request's unknown fields (in no group)."""
    if not isinstance(body, dict):
        raise ValueError("the request body must be a JSON object")
    no = refused(endpoint)
    known = taken(endpoint)
    unknown = []
    for name, value in body.items():
        if name in no:
            neutral, reason = no[name]
            if not neutral(value):
                raise ValueError(f"{name}: {reason}")
        elif name not in known:
            unknown.append(name)
    options = body.get("stream_options")
    if isinstance(options, dict):
        stream_refused = STREAM_REFUSED.get(endpoint, {})
        for name, value in options.items():
            if name in stream_refused:
                if not _off(value):
                    raise ValueError(f"stream_options.{name}: {stream_refused[name]}")
            elif name not in STREAM_TAKEN:
                unknown.append(f"stream_options.{name}")
    return unknown


class UnknownFields:
    """Prints each unknown request field once (the server log), as vLLM's warning about ignored fields."""

    def __init__(self, out: Callable[[str], None] = lambda s: print(s, flush=True)):
        self.seen: set[str] = set()
        self.out = out

    def report(self, names: list[str], endpoint: str) -> None:
        for name in names:
            if (endpoint, name) not in self.seen:
                self.seen.add((endpoint, name))
                self.out(f"seventy: the {endpoint} request field {name!r} is not known; it has no effect")
