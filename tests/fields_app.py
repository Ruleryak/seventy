"""A stand-in server for the request-field tests: the real HTTP API (seventy.api.server.create_app) over a word-level
tokenizer, a plain chat prompt and a stand-in engine that sends a set reply. No model files and no GPU."""

from __future__ import annotations

import asyncio
import types

from seventy.engine.engine import EngineConfig, RequestOutput
from seventy.engine.sampling import TokenLogprobs

WORDS = ["[UNK]", "<s>", "<eos>", "<think>", "</think>", "<tool_call>", "</tool_call>", "user", "assistant", "hi",
         "a", "b", "c", "d", "STOP", "x", "y", "z", "\n"]
SPECIAL = ["<s>", "<eos>"]
EOS = WORDS.index("<eos>")
VOCAB = 64


def tokenizer(bos: bool = False):
    """A word-level tokenizer of WORDS (ids in list order) that splits at spaces; <s> and <eos> are special. bos: its
    post-processor puts <s> before a text (as MiniCPM5's)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors

    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.decoder = decoders.WordPiece(prefix="##", cleanup=False)
    tok.add_special_tokens(SPECIAL)
    tok.add_tokens(["<think>", "</think>", "<tool_call>", "</tool_call>"])
    if bos:
        tok.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 1)])
    return tok


def ids(text: str) -> list[int]:
    """The ids of the space-separated words of text."""
    return [WORDS.index(w) for w in text.split()]


class Engine:
    """What the stand-in engine got (prompts, params, request ids, aborts) and the reply it sends (reply: token ids,
    in steps of `step` tokens, `delay` seconds apart; finish: the last step's finish reason; logprobs: -0.5 for each
    token, -2.0 for token 0). prompt_delays: seconds that the chat prompt of a last message (by its text) takes;
    running: the request ids whose replies run (a second one with the same id is refused, as by the engine client).
    lora_calls: the LoRA messages that the engine got (EngineClient.lora); lora_reasons: the refusal of each kind."""

    def __init__(self):
        self.prompts, self.params, self.rids, self.aborted = [], [], [], []
        self.reply: list[int] = []
        self.step = 3
        self.delay = 0.0
        self.finish = "stop"
        self.prompt_logprobs = None
        self.prompt_delays: dict[str, float] = {}
        self.running: set[str] = set()
        self.lora_calls: list[tuple] = []
        self.lora_reasons: dict[str, str] = {}


def make_app(tmp_path, monkeypatch, thinking: bool = False, max_model_len: int = 256, closing: bool = True,
             close_with: bool = True, bos: bool = False, template: str | None = None, lora_modules=None,
             **server_options):
    """(TestClient context manager, Engine) of a server over the stand-in model; thinking: the chat prompt ends with
    an open thinking block; closing: the model has an end of thinking (</think>, closing tokens "z </think>");
    close_with: a thinking budget can close with another text (ChatSetup.close_with); bos: the tokenizer puts <s>
    before a text; template: a chat template (Jinja) for the prompt, with the prompt options it takes; lora_modules:
    the engine's LoRA adapters ((name, path), ...)."""
    from fastapi.testclient import TestClient

    from seventy.api import server
    from seventy.api.parsing import OutputParser
    from seventy.families import ChatSetup

    tok = tokenizer(bos)
    engine = Engine()

    def prompt(messages, tools, kwargs, has_media):
        import time

        time.sleep(engine.prompt_delays.get(str(messages[-1].get("content")), 0.0))
        words = []
        for m in messages:
            words += [m["role"], *str(m.get("content") or "").split()]
        words.append("assistant")
        on = thinking and kwargs.get("enable_thinking", True) is not False
        if on:
            words.append("<think>")
        return [WORDS.index(w) for w in words], on

    if template is not None:
        from seventy.api.chat import ChatTemplate, take_prompt_options

        (tmp_path / "chat_template.jinja").write_text(template)
        jinja = ChatTemplate(tmp_path)

        def prompt(messages, tools, kwargs, has_media):
            gen, cont = take_prompt_options(kwargs)
            text = jinja.render(messages, tools=tools, add_generation_prompt=gen, continue_final_message=cont,
                                **kwargs)
            return [WORDS.index(w) for w in text.split()], False

    def chat(model_path, cfg):
        end = WORDS.index("</think>")
        return ChatSetup(tokenizer=tok, prompt=prompt,
                         prompt_options=jinja.prompt_options() if template is not None else frozenset(),
                         parser=lambda reasoning, tools: OutputParser(reasoning=reasoning, tools=tools),
                         closing=((WORDS.index("z"), end), end) if closing else ((), -1),
                         close_with=(lambda text: (tuple(ids(text)) + (end,), end)) if close_with else None)

    family = types.SimpleNamespace(chat=chat, sampling_defaults={})
    text = types.SimpleNamespace(vocab_size=VOCAB, eos_token_ids=(EOS,))
    cfg = types.SimpleNamespace(image_token_id=None, video_token_id=None, vision_start_token_id=None,
                                vision_end_token_id=None, text=text)
    monkeypatch.setattr(server, "load_config", lambda path, yarn_factor=None: cfg)
    monkeypatch.setattr(server.families, "of", lambda c: family)
    monkeypatch.setattr(server, "model_sampling", lambda path: {})

    class StandIn:
        def __init__(self, config):
            self.info, self.stats, self.dead = {"vision": False}, {}, None

        async def start(self):
            pass

        async def shutdown(self):
            pass

        async def abort(self, rid):
            engine.aborted.append(rid)

        async def lora(self, *msg):
            engine.lora_calls.append(msg)
            return engine.lora_reasons.get(msg[0])

        async def generate(self, prompt, params, rid, images=None, arrival=None):
            if rid in engine.running:
                raise ValueError(f"the request id {rid!r} is in use")
            engine.running.add(rid)
            try:
                async for out in self._generate(prompt, params, rid):
                    yield out
            finally:
                engine.running.discard(rid)

        async def _generate(self, prompt, params, rid):
            engine.prompts.append(list(prompt))
            engine.params.append(params)
            engine.rids.append(rid)
            done = 0
            reply = engine.reply[: params.max_tokens]
            if not reply:
                yield RequestOutput(rid, [], True, engine.finish, prompt_tokens=len(prompt), output_tokens=0)
                return
            for i in range(0, len(reply), engine.step):
                if engine.delay:
                    await asyncio.sleep(engine.delay)
                step = reply[i : i + engine.step]
                done += len(step)
                last = done == len(reply)
                reason = (engine.finish if len(reply) == len(engine.reply) else "length") if last else None
                out = RequestOutput(rid, step, last, reason, prompt_tokens=len(prompt), output_tokens=done)
                if i == 0 and params.prompt_logprobs is not None:
                    out.prompt_logprobs = engine.prompt_logprobs or [None] + [
                        TokenLogprobs(t, -1.0, 1, [(t, -1.0)]) for t in prompt[1:]]
                if params.logprobs is not None:
                    out.new_logprobs = [TokenLogprobs(t, -0.5, 1, [(t, -0.5), (0, -2.0)][: params.logprobs])
                                        for t in step]
                yield out

    monkeypatch.setattr(server, "EngineClient", StandIn)
    config = server.ServerConfig(engine=EngineConfig(model=str(tmp_path), max_model_len=max_model_len,
                                                     lora_modules=lora_modules),
                                 served_model_name="m", **server_options)
    return TestClient(server.create_app(config)), engine
