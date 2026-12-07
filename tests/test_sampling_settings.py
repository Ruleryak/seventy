"""The sampling settings of the engine: the model's generation_config.json first, then the values given at start
(the command line, which the panel fills), then a request's own fields. The same order and the same field names as
vLLM and SGLang."""

import json

import pytest

from seventy.api.server import request_sampling, sampling_settings
from seventy.config import generation_sampling
from seventy.engine.sampling import SamplingParams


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
