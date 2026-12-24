"""llama.cpp's lazy grammars (grammar_lazy, grammar_triggers) through the HTTP API for the families whose replies open
their own reasoning: a trigger that the reasoning writes does not start the grammar, the trigger in the content does.
The server builds the constraint of a chat request; a stand-in engine records it and sends a set reply; the engine's
matcher of that constraint (seventy.engine.constrain, as the engine process gets it) then takes the reply token by
token with the mask of each step, as the engine samples it. Needs the tokenizer files of Mistral 5 Nano (tekken.json)
and Inkling 2 Mini (environment variables, else the Hugging Face cache)."""

import dataclasses
import json
import os
import types
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("llguidance", reason="constrained decoding needs the llguidance package")

from seventy.engine import constrain  # noqa: E402
from seventy.engine.engine import EngineConfig, RequestOutput  # noqa: E402
from test_constrained_formats import _file, _vocab  # noqa: E402

LAZY = {"grammar": 'root ::= "FINAL ANSWER: " [0-9]+', "grammar_lazy": True,
        "grammar_triggers": [{"type": 2, "value": "FINAL ANSWER"}]}
REASONING = "The user wants a number. I will end with FINAL ANSWER: 42 as asked, after a short line."
CONTENT = "Here it is. FINAL ANSWER: 42"


def serve(folder: Path, family, eos: tuple[int, ...], width: int, monkeypatch):
    """(TestClient context manager, engine record) of the HTTP API over a family's chat setup and a stand-in engine
    that sends engine.reply."""
    from fastapi.testclient import TestClient

    from seventy.api import server

    cfg = types.SimpleNamespace(image_token_id=None, video_token_id=None, vision_start_token_id=None,
                                vision_end_token_id=None, text=types.SimpleNamespace(vocab_size=width,
                                                                                     eos_token_ids=eos))
    monkeypatch.setattr(server, "load_config", lambda path, yarn_factor=None: cfg)
    monkeypatch.setattr(server.families, "of", lambda c: family)
    monkeypatch.setattr(server, "model_sampling", lambda path: {})
    engine = types.SimpleNamespace(params=[], reply=[])

    class StandIn:
        def __init__(self, config):
            self.info, self.stats, self.dead = {"vision": False}, {}, None
            self.ttft = self.latency = types.SimpleNamespace(lines=lambda name, text: [])

        async def start(self):
            pass

        async def shutdown(self):
            pass

        async def abort(self, rid):
            pass

        async def generate(self, prompt, params, rid, images=None, arrival=None):
            engine.params.append(params)
            yield RequestOutput(rid, list(engine.reply), True, "stop", prompt_tokens=len(prompt),
                                output_tokens=len(engine.reply))

    monkeypatch.setattr(server, "EngineClient", StandIn)
    config = server.ServerConfig(engine=EngineConfig(model=str(folder), max_model_len=32768), served_model_name="m")
    return TestClient(server.create_app(config)), engine


def engine_steps(vocab, params, reply: list[int], token_text, tokenize) -> list[str]:
    """The matcher state after each token of the reply, as the engine runs it: the constraint as the engine process
    gets it (the sampling parameters as a dict), each token taken only when the step's mask allows it."""
    cons = constrain.Constraint.of(dataclasses.asdict(params)["constraint"])
    c = constrain.Constrained(cons, vocab.matcher(cons.grammar), vocab.eos, token_text=token_text, tokenize=tokenize)
    bits = np.empty((1, vocab.words), dtype=np.int32)
    states = []
    for i, t in enumerate(reply):
        if c.masks([], bits)[0]:
            assert constrain.allowed(bits[0], t), f"the mask refuses token {i} ({t}) in state {c.state}"
        c.advance([t])
        assert c.failed is None, c.failed
        states.append(c.state)
    return states


def check(client, engine, reply: list[int], vocab, token_text, tokenize, first_content: int):
    """The chat reply parses into REASONING and CONTENT, and the grammar starts at the trigger in the content (state
    GRAMMAR first after the token that completes it, which comes at or after first_content)."""
    engine.reply = reply
    with client:
        r = client.post("/v1/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": "hi"}],
                                                      **LAZY})
    assert r.status_code == 200, r.text
    message = r.json()["choices"][0]["message"]
    assert message["content"] == CONTENT and "FINAL ANSWER: 42" in message["reasoning_content"]
    states = engine_steps(vocab, engine.params[0], reply, token_text, tokenize)
    start = states.index(constrain.GRAMMAR)
    assert start >= first_content, (start, first_content)
    assert all(s == constrain.GRAMMAR for s in states[start:])


def test_mistral_trigger_inside_the_reasoning_waits_for_the_content(tmp_path, monkeypatch):
    """Mistral 5 Nano: [THINK] reasoning that writes the trigger [/THINK] content with the trigger."""
    from seventy.api import mistral_chat
    from seventy.api.tekken import Tekken

    tekken = _file("SEVENTY_TEST_TEKKEN", ("mistralai/NemoChonk-Nano-95B-A7B-Preview",), "tekken.json")
    (tmp_path / "tekken.json").symlink_to(tekken)
    tok = Tekken(tekken)
    eos = (tok.special_ids["</s>"],)
    vocab = _vocab(tekken, tok.vocab_size, eos)
    family = types.SimpleNamespace(chat=mistral_chat.chat_setup, sampling_defaults={})
    client, engine = serve(tmp_path, family, eos, tok.vocab_size, monkeypatch)
    enc = mistral_chat.Encoder(tok)
    head = [enc.think, *tok.ids(REASONING), enc.think_end]
    reply = head + tok.ids(CONTENT) + [enc.eos]
    llg = vocab.tok
    check(client, engine, reply, vocab, lambda t: llg.decode_bytes([int(t)]),
          lambda data: list(llg.tokenize_bytes(bytes(data))), len(head))


def test_inkling_trigger_inside_a_thinking_message_waits_for_the_text_message(monkeypatch):
    """Inkling 2 Mini: a thinking message that writes the trigger, then a text message with the trigger."""
    from seventy.api.inkling2_chat import decoding_tokenizer
    from seventy.families.inkling2 import Inkling2Family

    folder = os.environ.get("SEVENTY_TEST_INKLING_MODEL")
    path = Path(folder) / "tokenizer.json" if folder else _file("SEVENTY_TEST_INKLING_TOKENIZER",
                                                                ("thinkingmachines/Inkling-2-Mini",), "tokenizer.json")
    if not (path.parent / "chat_template.jinja").exists():
        pytest.skip(f"chat_template.jinja is not next to {path}")
    tok = decoding_tokenizer(path)
    eos = (tok.token_to_id("<|content_model_end_sampling|>"),)
    width = int(json.loads((path.parent / "config.json").read_text()).get("text_config", {}).get("vocab_size"))
    vocab = _vocab(path, width, eos)
    client, engine = serve(path.parent, Inkling2Family(), eos, width, monkeypatch)
    mark = tok.token_to_id
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    head = [mark("<|message_model|>"), mark("<|content_thinking|>"), *enc(REASONING), mark("<|end_message|>"),
            mark("<|message_model|>"), mark("<|content_text|>")]
    reply = head + enc(CONTENT) + [mark("<|end_message|>"), *eos]
    llg = vocab.tok
    check(client, engine, reply, vocab, lambda t: llg.decode_bytes([int(t)]),
          lambda data: list(llg.tokenize_bytes(bytes(data))), len(head))
