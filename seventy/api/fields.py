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


def _at_most(limit: float) -> Callable[[object], bool]:
    def neutral(value) -> bool:
        return value is None or (isinstance(value, (int, float)) and not isinstance(value, bool) and value <= limit)

    return neutral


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


def _any(value) -> bool:
    """Every value: a setting of a sampler that changes nothing while the sampler is off."""
    return True


TAKEN_BOTH = {
    "model", "stream", "stream_options", "max_tokens", "n", "temperature", "top_p", "top_k", "min_p",
    "presence_penalty", "frequency_penalty", "repetition_penalty", "seed", "stop", "stop_token_ids", "ignore_eos",
    "min_tokens", "logit_bias", "logprobs", "prompt_logprobs", "penalty_window", "user",
    "session_id", "request_id", "include_stop_str_in_output", "skip_special_tokens", "return_token_ids",
    "return_tokens", "return_tokens_as_token_ids",
}
"""Fields that both endpoints apply. user, session_id: ids for the client's own records, which vLLM takes without
effect on the reply. return_tokens: llama.cpp's field, which gives the ids as vLLM's return_token_ids."""
TAKEN_CHAT = {
    "messages", "max_completion_tokens", "top_logprobs", "tools", "tool_choice", "parallel_tool_calls",
    "response_format", "reasoning_effort", "chat_template_kwargs", "include_reasoning", "return_prompt_text",
    "thinking_budget", "thinking_token_budget", "reasoning_budget_tokens", "thinking_budget_tokens",
    "reasoning_budget_message", "reasoning_format",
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
    "priority": (_off, "seventy serves requests in the order they arrive (no priority scheduling)"),
    "prompt_embeds": (_off, "seventy takes prompts as text or token ids, not as embeddings"),
    "suffix": (_off, "seventy has no fill-in-the-middle completion"),
    "best_of": (_one_of(1), "seventy has no best_of (vLLM and llama.cpp refuse it too)"),
    "structured_outputs": (_off, "constrained decoding takes response_format and tool_choice"),
    # llama.cpp
    "n_keep": (_one_of(0, -1), "seventy never shifts the context (llama.cpp's --context-shift); a prompt longer "
                               "than the context is refused"),
    "n_discard": (_off, "seventy never shifts the context (llama.cpp's --context-shift)"),
    "n_cache_reuse": (_off, "the prefix cache of seventy reuses whole prefixes only (no KV shifting)"),
    "id_slot": (_one_of(-1), "seventy has no slots that a request can select"),
    "lora": (_off, "seventy has no LoRA adapters"),
    "backend_sampling": (_off, "seventy selects the sampling device itself"),
    "grammar": (_off, "constrained decoding takes response_format and tool_choice"),
    "json_schema": (_off, "constrained decoding takes response_format (json_schema)"),
    "grammar_lazy": (_off, "constrained decoding takes response_format and tool_choice"),
    "grammar_triggers": (_off, "constrained decoding takes response_format and tool_choice"),
    "preserved_tokens": (_off, "constrained decoding takes response_format and tool_choice"),
    "response_fields": (_off, "the responses of seventy have the OpenAI form"),
    "return_progress": (_off, "the responses of seventy have the OpenAI form (no prompt progress)"),
    "timings_per_token": (_off, "the responses of seventy have the OpenAI form (timings are in /metrics)"),
    "post_sampling_probs": (_off, "the logprobs of seventy are those of the raw model distribution"),
    "verbose": (_off, "the responses of seventy have the OpenAI form"),
    "prompt_hints": (_off, "seventy does not change the messages of a request"),
    "reasoning_control": (_off, "seventy has no endpoint that ends the thinking of a running request"),
}
"""Fields that do not apply to this engine: name -> (neutral value test, reason)."""

REFUSED_CHAT: dict[str, tuple[Callable[[object], bool], str]] = {}
THINKING_CHAT_ONLY = "a thinking budget applies to chat requests (the chat prompt tells where the thinking starts)"
REFUSED_COMPLETIONS = {
    "response_format": (_off, "constrained decoding applies to chat requests"),
    "thinking_budget": (_off, THINKING_CHAT_ONLY),
    "thinking_token_budget": (_one_of(-1), THINKING_CHAT_ONLY),
    "reasoning_budget_tokens": (_one_of(-1), THINKING_CHAT_ONLY),
    "thinking_budget_tokens": (_one_of(-1), THINKING_CHAT_ONLY),
    "reasoning_budget_message": (_off, THINKING_CHAT_ONLY),
}

PENDING: dict[str, tuple[Callable[[object], bool], str]] = {
    "truncate_prompt_tokens": (_one_of(-1), ""),
    "truncation_side": (_off, ""),
    "logprob_token_ids": (_off, ""),
    "allowed_token_ids": (_off, ""),
    "bad_words": (_off, ""),
    "add_generation_prompt": (_one_of(True), ""),
    "continue_final_message": (_off, ""),
    "add_special_tokens": (_one_of(False), ""),
    "documents": (_off, ""),
    "cache_salt": (_off, ""),
    "repetition_detection": (_off, ""),
    "stream_interval": (_one_of(1), ""),
    "n_indent": (_off, ""),
    "t_max_predict_ms": (_off, ""),
    "cache_prompt": (_one_of(True), ""),
    "sse_ping_interval": (_one_of(-1, 0), ""),
    "top_n_sigma": (_at_most(0), ""),
    "xtc_probability": (_off, ""),
    "xtc_threshold": (_any, ""),
    "typical_p": (_one_of(1), ""),
    "dynatemp_range": (_at_most(0), ""),
    "dynatemp_exponent": (_any, ""),
    "repeat_last_n": (_off, ""),
    "dry_multiplier": (_off, ""),
    "dry_base": (_any, ""),
    "dry_allowed_length": (_any, ""),
    "dry_penalty_last_n": (_any, ""),
    "dry_sequence_breakers": (_any, ""),
    "mirostat": (_off, ""),
    "mirostat_tau": (_any, ""),
    "mirostat_eta": (_any, ""),
    "adaptive_target": (lambda v: v is None or (isinstance(v, (int, float)) and v < 0), ""),
    "adaptive_decay": (_any, ""),
    "min_keep": (_off, ""),
    "samplers": (_off, ""),
    "echo": (_off, ""),
}
"""Fields of the reference servers that this branch does not apply yet: refused when not neutral, with the reason
NOT_YET. Each change that applies one moves it to a TAKEN set."""
NOT_YET = "seventy does not apply this field yet"

STREAM_TAKEN = {"include_usage"}
"""The stream_options fields that the server applies."""
STREAM_REFUSED = {"continuous_usage_stats": NOT_YET}
"""The stream_options fields of vLLM that the server refuses when they are on: name -> reason."""


ALIASES = {"n_cmpl": "n", "n_predict": "max_tokens", "repeat_penalty": "repetition_penalty"}
"""llama.cpp's names of fields that vLLM and the OpenAI API name otherwise: llama.cpp name -> name. repeat_penalty
counts the tokens that repetition_penalty counts (the prompt and the output)."""
N_MAX = 128
"""Most choices (n) of one request."""


def normalize(body: dict, endpoint: str) -> dict:
    """The request with llama.cpp's names (ALIASES, n_probs) replaced by the names that the server reads. An alias
    and its name with different values, n_predict 0 (llama.cpp: read the prompt only) and an n out of range are
    refused (ValueError). n_predict -1 (llama.cpp: no limit) is the same as no max_tokens."""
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
    n = out.get("n")
    if n is not None and (isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= N_MAX):
        raise ValueError(f"n must be 1 to {N_MAX}")
    return out


BUDGET_FIELDS = ("thinking_token_budget", "reasoning_budget_tokens", "thinking_budget_tokens")
"""The thinking budget fields of vLLM (thinking_token_budget) and llama.cpp (reasoning_budget_tokens, and its other
name thinking_budget_tokens)."""
REASONING_FORMATS = ("auto", "deepseek", "deepseek-legacy", "none")
"""llama.cpp's reasoning_format values: auto and deepseek give the reasoning in reasoning_content; deepseek-legacy
streams it in the content between the thinking tags; none leaves the reply's text as it is, in the content."""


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
    out = {**REFUSED, **{k: (test, NOT_YET) for k, (test, _) in PENDING.items()}, **own}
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
        for name, value in options.items():
            if name in STREAM_REFUSED:
                if not _off(value):
                    raise ValueError(f"stream_options.{name}: {STREAM_REFUSED[name]}")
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
