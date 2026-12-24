"""The HTTP API with Qwen4's own chat encoding (seventy.api.qwen4_chat) and a stand-in engine that sends a set reply:
the prompt fields add_generation_prompt and continue_final_message (vLLM's chat request fields) give the prompt ids
of the encoding, and the reply of a continued message is reasoning or content as the prompt leaves it. Needs the
tokenizer files of a Qwen4 checkpoint (conftest.qwen4_path); no weights, no GPU."""

import types
from pathlib import Path

import pytest

from seventy.engine.engine import EngineConfig, RequestOutput

USER = {"role": "user", "content": "What is 2+2?"}
OFF = {"chat_template_kwargs": {"enable_thinking": False}}


@pytest.fixture
def app_and_engine(qwen4_path, tmp_path, monkeypatch):
    from seventy.api import qwen4_chat, server
    from seventy.families.qwen import QwenFamily

    (tmp_path / "tokenizer-compat").mkdir()
    (tmp_path / "tokenizer-compat" / "tokenizer.json").symlink_to(qwen4_chat.tokenizer_path(qwen4_path))
    (tmp_path / "encoding_qwen4.py").write_text("")
    encoder = qwen4_chat.Encoder.from_file(qwen4_chat.tokenizer_path(qwen4_path))
    eos = encoder.tok.token_to_id(qwen4_chat.IM_END)
    family = types.SimpleNamespace(chat=QwenFamily().chat, sampling_defaults={"temperature": 1.0})
    cfg = types.SimpleNamespace(image_token_id=None, video_token_id=None, vision_start_token_id=None,
                                vision_end_token_id=None,
                                text=types.SimpleNamespace(vocab_size=encoder.tok.get_vocab_size(), eos_token_ids=(eos,)))
    monkeypatch.setattr(server, "load_config", lambda path, yarn_factor=None: cfg)
    monkeypatch.setattr(server.families, "of", lambda c: family)
    monkeypatch.setattr(server, "model_sampling", lambda path: dict(family.sampling_defaults))
    engine = types.SimpleNamespace(prompts=[], reply=[])

    class StandIn:
        def __init__(self, config):
            self.info, self.stats, self.dead = {"vision": False}, {}, None

        async def start(self):
            pass

        async def shutdown(self):
            pass

        async def abort(self, rid):
            pass

        async def generate(self, prompt, params, rid, images=None, arrival=None):
            engine.prompts.append(list(prompt))
            yield RequestOutput(rid, engine.reply, True, "stop", prompt_tokens=len(prompt),
                                output_tokens=len(engine.reply))

    monkeypatch.setattr(server, "EngineClient", StandIn)
    config = server.ServerConfig(engine=EngineConfig(model=str(tmp_path), max_model_len=32768),
                                 served_model_name="qwen4")
    from fastapi.testclient import TestClient

    with TestClient(server.create_app(config)) as client:
        yield client, engine, encoder, eos


def _ids(encoder, *parts) -> list[int]:
    """Token ids of control tags (special) and text (data), in order."""
    from seventy.api import qwen4_chat

    tags = (qwen4_chat.THINK_O, qwen4_chat.THINK_C, qwen4_chat.IM_END, qwen4_chat.IM_END + "\n", "\n")
    return encoder.ids([qwen4_chat.Segment(p, p in tags) for p in parts])


def _chat(client, body):
    r = client.post("/v1/chat/completions", json={"model": "qwen4", **body})
    assert r.status_code == 200, r.text
    return r.json()["choices"][0]["message"]


def test_continued_answer_is_the_earlier_turn_form_without_its_end(app_and_engine):
    """Thinking off: the prompt is the thinking-off generation prompt and the message text, as the encoding writes an
    earlier assistant turn (<think></think>text<|im_end|>) without the end of the turn; the reply is content. The
    same ids come with add_generation_prompt false (vLLM clients send it) and from /tokenize."""
    client, engine, enc, eos = app_and_engine
    engine.reply = _ids(enc, " C") + [eos]
    msgs = [USER, {"role": "assistant", "content": "Answer:"}]
    gen = enc.ids(enc.encode([USER], enable_thinking=False))
    turn = enc.ids(enc.encode(msgs, add_generation_prompt=False, enable_thinking=False))
    want = gen + _ids(enc, "Answer:")
    assert turn[: len(want)] == want and turn[len(want):] == _ids(enc, "<|im_end|>", "\n")
    for extra in ({}, {"add_generation_prompt": False}):
        msg = _chat(client, {"messages": msgs, "continue_final_message": True, **OFF, **extra})
        assert engine.prompts[-1] == want
        assert msg["content"] == " C" and not msg.get("reasoning_content")
    r = client.post("/tokenize", json={"messages": msgs, "continue_final_message": True, **OFF})
    assert r.status_code == 200 and r.json()["tokens"] == want


def test_continued_reasoning_stays_open_with_thinking_on(app_and_engine):
    """Thinking on, a final assistant message with reasoning and no content: the prompt ends inside the reasoning
    (<think>reasoning, no </think>) and the reply is reasoning until </think>. With content after the reasoning, the
    reasoning is closed and the reply is content. Thinking off closes the reasoning of the message."""
    client, engine, enc, eos = app_and_engine
    gen = enc.ids(enc.encode([USER]))
    head = gen[:-1]
    cont = {"continue_final_message": True, "add_generation_prompt": False}
    engine.reply = _ids(enc, " so it is 4.", "</think>", "4") + [eos]
    msg = _chat(client, {"messages": [USER, {"role": "assistant", "content": "", "reasoning_content": "Two plus two"}],
                         **cont})
    assert engine.prompts[-1] == head + _ids(enc, "<think>", "Two plus two")
    assert msg["reasoning_content"] == " so it is 4." and msg["content"] == "4"
    engine.reply = _ids(enc, " 4.") + [eos]
    msg = _chat(client, {"messages": [USER, {"role": "assistant", "content": "It is", "reasoning": "Easy."}], **cont})
    assert engine.prompts[-1] == head + _ids(enc, "<think>", "Easy.", "</think>", "It is")
    assert msg["content"] == " 4." and not msg.get("reasoning_content")
    _chat(client, {"messages": [USER, {"role": "assistant", "reasoning_content": "Easy."}], **cont, **OFF})
    off_head = enc.ids(enc.encode([USER], enable_thinking=False))[:-2]
    assert engine.prompts[-1] == off_head + _ids(enc, "<think>", "Easy.", "</think>")


def test_continued_user_message_and_refusals(app_and_engine):
    """A final user message is continued inside its turn; the encoding refuses both fields true, a final message
    without text, and a final tool or system message."""
    client, engine, enc, eos = app_and_engine
    engine.reply = _ids(enc, "?") + [eos]
    _chat(client, {"messages": [{"role": "user", "content": "What is"}], "continue_final_message": True})
    full = enc.ids(enc.encode([{"role": "user", "content": "What is"}], add_generation_prompt=False))
    end = _ids(enc, "<|im_end|>\n")
    assert engine.prompts[-1] == full[: -len(end)] and full[-len(end):] == end
    bad = [{"messages": [USER, {"role": "assistant", "content": "x"}], "continue_final_message": True,
            "add_generation_prompt": True},
           {"messages": [USER, {"role": "assistant", "content": " "}], "continue_final_message": True},
           {"messages": [USER, {"role": "system", "content": "x"}], "continue_final_message": True}]
    for body in bad:
        r = client.post("/v1/chat/completions", json=body)
        assert r.status_code == 400 and "continue_final_message" in r.json()["error"]["message"], body
    assert len(engine.prompts) == 1
    _chat(client, {"messages": [USER], "add_generation_prompt": False})
    assert engine.prompts[-1] == enc.ids(enc.encode([USER], add_generation_prompt=False))
