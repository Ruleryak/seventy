"""The sampling settings of the engine: the model's generation_config.json first, then the values given at start
(the command line, which the panel fills), then a request's own fields. The same order and the same field names as
vLLM and SGLang."""

import json

import pytest
import torch

from seventy.api.server import logit_bias, request_sampling, sampling_settings
from seventy.config import generation_sampling
from seventy.engine.sampling import RowState, SamplingParams, _apply_penalties, on_device


def test_generation_config_gives_only_sampling_settings():
    gen = {"do_sample": True, "temperature": 0.7, "top_k": 20, "presence_penalty": 1.5, "frequency_penalty": None,
           "eos_token_id": 7, "max_new_tokens": 100}
    assert generation_sampling(gen) == {"temperature": 0.7, "top_k": 20, "presence_penalty": 1.5}
    assert generation_sampling(None) == {}


def test_values_given_at_start_replace_the_model_values(tmp_path):
    (tmp_path / "generation_config.json").write_text(json.dumps({"temperature": 1.0, "top_p": 0.95, "top_k": 20}))
    s = sampling_settings(tmp_path, {"top_p": 0.8, "presence_penalty": 2.0, "repetition_penalty": None})
    assert s == {"temperature": 1.0, "top_p": 0.8, "top_k": 20, "presence_penalty": 2.0}
    assert sampling_settings(tmp_path / "none", {"temperature": 0.6}) == {"temperature": 0.6}


def test_a_request_replaces_the_engine_values_for_itself():
    engine = {"temperature": 1.0, "top_k": 20, "presence_penalty": 2.0}
    body = {"temperature": 0.2, "presence_penalty": 0, "top_k": None, "messages": []}
    assert request_sampling(engine, body) == {"temperature": 0.2, "top_k": 20, "presence_penalty": 0}
    assert request_sampling(engine, {}) == engine


@pytest.mark.parametrize("name", ["presence_penalty", "frequency_penalty"])
def test_penalties_keep_the_openai_range(name):
    SamplingParams(**{name: 2.0}).check()
    SamplingParams(**{name: -2.0}).check()
    with pytest.raises(ValueError, match=name):
        SamplingParams(**{name: 2.5}).check()


def test_generation_config_source_as_in_vllm(tmp_path):
    """--generation-config: auto (the model's file), vllm (none), or another folder's file."""
    (tmp_path / "generation_config.json").write_text(json.dumps({"temperature": 1.0, "top_k": 20}))
    other = tmp_path / "other"
    other.mkdir()
    (other / "generation_config.json").write_text(json.dumps({"temperature": 0.6, "presence_penalty": 1.5}))
    assert sampling_settings(tmp_path, {}, "auto") == {"temperature": 1.0, "top_k": 20}
    assert sampling_settings(tmp_path, {"top_p": 0.9}, "vllm") == {"top_p": 0.9}
    assert sampling_settings(tmp_path, {}, str(other)) == {"temperature": 0.6, "presence_penalty": 1.5}


def test_logit_bias_as_in_the_openai_api():
    assert logit_bias({"5": 10, 7: -100.0}, 100) == ((5, 10.0), (7, -100.0))
    assert logit_bias(None, 100) == ()
    with pytest.raises(ValueError, match="vocabulary"):
        logit_bias({"100": 1}, 100)
    with pytest.raises(ValueError, match="token id"):
        logit_bias({"x": 1}, 100)
    with pytest.raises(ValueError, match="logit_bias"):
        SamplingParams(logit_bias=((1, 101.0),)).check()
    params = SamplingParams(logit_bias=((3, 5.0),), presence_penalty=1.0)
    row = RowState(params, [1], [3], None)
    x = _apply_penalties(torch.zeros(6), row)
    assert x.tolist() == [0.0, 0.0, 0.0, 4.0, 0.0, 0.0]
    assert not on_device(RowState(SamplingParams(temperature=0, logit_bias=((1, 1.0),)), [], [], None))


def test_thinking_budget_and_penalty_window_reach_chat_requests(tmp_path):
    """The server's closing tokens end with the model's end tag; a chat request with thinking on gets the budget and
    the window (the server's value, or the request's own), one with thinking off gets no budget."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    from seventy.api.server import closing_tokens, request_sampling

    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "a": 1, "b": 2, "</think>": 3, "\n": 4}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens(["</think>"])
    close, end = closing_tokens(None, tok, "a b")
    assert end == 3 and close[-1] == 3 and close[:2] == (1, 2)
    assert closing_tokens(None, Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")), "a") == ((), -1)
    g = request_sampling({"thinking_budget": 8192, "penalty_window": 64}, {"thinking_budget": 4096})
    assert g["thinking_budget"] == 4096 and g["penalty_window"] == 64


def _model_folder(path, words: int = 2) -> None:
    """A Qwen model folder for the API process: config, a word tokenizer with the thinking end tag, a template."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    from test_panel import hub_config

    (path / "config.json").write_text(json.dumps(hub_config()))
    vocab = {"[UNK]": 0, "</think>": 1, "\n": 2, **{f"w{i}": 3 + i for i in range(words)}}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens(["</think>"])
    tok.save(str(path / "tokenizer.json"))
    (path / "chat_template.jinja").write_text("{{ messages[0]['content'] }}")


def test_engine_command_checks_a_thinking_budget_with_the_closing_tokens(tmp_path, monkeypatch, capsys):
    """`seventy engine --thinking-budget N --penalty-window M` starts and passes both on as sampling settings. The
    start check has the closing tokens of the model, as each chat request with thinking on: a negative budget, and a
    budget whose closing text has more tokens than the engine can force, stop the command before the engine starts."""
    import uvicorn

    import seventy.__main__ as cli
    from seventy.api import server
    from seventy.engine.penalties import CLOSE_MAX

    _model_folder(tmp_path, words=CLOSE_MAX + 8)
    monkeypatch.setattr(cli, "_gpu_problems", lambda tp: [])
    got = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: got.setdefault("app", app))
    monkeypatch.setattr(server.closing_tokens, "__defaults__", ("w0 w1",))
    args = ["engine", "--model", str(tmp_path), "--generation-config", "vllm"]
    assert cli.main(args + ["--thinking-budget", "16384", "--penalty-window", "64"]) == 0
    assert got["app"] is not None
    assert cli.main(args + ["--thinking-budget", "-1"]) == 1
    assert "thinking_budget must not be negative" in capsys.readouterr().err
    assert cli.main(args + ["--penalty-window", "-5"]) == 1
    assert "penalty_window must not be negative" in capsys.readouterr().err
    long_close = " ".join(f"w{i}" for i in range(CLOSE_MAX + 4))
    monkeypatch.setattr(server.closing_tokens, "__defaults__", (long_close,))
    assert cli.main(args + ["--penalty-window", "64"]) == 0
    assert cli.main(args + ["--thinking-budget", "16384"]) == 1
    assert f"a thinking budget needs 1 to {CLOSE_MAX} closing tokens" in capsys.readouterr().err


def test_start_check_and_requests_build_the_same_settings():
    """check_settings checks what a chat request with thinking on gets (settings_params): the model's closing tokens
    with a budget; a model without a thinking end token has no thinking to end, so its budget stays off; the values
    of a generation_config.json are checked at start too."""
    from seventy.api.server import SettingsError, check_settings, settings_params

    closing = ((5, 6, 9), 9)
    p = settings_params({"thinking_budget": 100, "top_k": 20}, closing, True, max_tokens=7)
    assert (p.thinking_budget, p.thinking_close, p.think_end, p.top_k, p.max_tokens) == (100, (5, 6, 9), 9, 20, 7)
    assert settings_params({"thinking_budget": 100}, closing, False).thinking_budget == 0
    assert settings_params({"thinking_budget": 100}, ((), -1), True).thinking_budget == 0
    check_settings({"thinking_budget": 100, "presence_penalty": 1.5}, closing)
    check_settings({"thinking_budget": 100}, ((), -1))
    with pytest.raises(SettingsError, match="closing tokens that end with think_end"):
        check_settings({"thinking_budget": 100}, ((5, 6), 9))
    with pytest.raises(SettingsError, match="top_p"):
        check_settings({"top_p": 0.0}, closing)
    with pytest.raises(SettingsError, match="negative"):
        check_settings({"thinking_budget": -1}, ((), -1))


def test_engine_command_refuses_mtp_tokens_out_of_range(tmp_path, monkeypatch, capsys):
    """--mtp-tokens takes 1 to 7 (as the panel): 0 or 8 stops the command with a message, before the engine starts
    (the Inkling DSpark drafter cut 8 to 7 without one)."""
    import seventy.__main__ as cli
    from seventy.api import server
    from test_panel import hub_config

    (tmp_path / "config.json").write_text(json.dumps(hub_config()))
    monkeypatch.setattr(cli, "_gpu_problems", lambda tp: [])
    monkeypatch.setattr(server, "run", lambda cfg, host, port: None)
    args = ["engine", "--model", str(tmp_path), "--generation-config", "vllm", "--mtp-tokens"]
    assert cli.main(args + ["8"]) == 1 and "1 to 7 tokens per step, not 8" in capsys.readouterr().err
    assert cli.main(args + ["0"]) == 1
    assert cli.main(args + ["7"]) == 0
