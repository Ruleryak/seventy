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
