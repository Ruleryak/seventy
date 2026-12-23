"""A file that cannot be read never changes what runs without a message: the model card's sampling defaults, the BOS
token of MiniCPM5 prompts, the GGUF metadata of a folder, the packed-integer check, the MTP layer, GGUF drafter
files, tekken.json's model settings and the DSpark check raise (or refuse) with the file and the reason. Files that
are not there keep their meaning ("absent")."""

import json

import pytest

from seventy.config import UnsupportedModel, folder_packed_integer_reason, has_mtp, load_config, model_sampling
from test_config import small_config

TRUNCATED_GGUF = b"GGUF\x03\x00\x00\x00\x01\x00"
"""The first bytes of a GGUF file: a partly written or damaged file."""


def qwen_folder(tmp_path, name="m"):
    folder = tmp_path / name
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(small_config()))
    return folder


def test_sampling_defaults_of_a_damaged_folder_are_an_error(tmp_path):
    """Without generation_config.json the defaults come from the folder's family; a config that cannot be read is
    an error that names the folder, not "no defaults"."""
    folder = tmp_path / "m"
    folder.mkdir()
    (folder / "config.json").write_text("{damaged")
    with pytest.raises(ValueError, match="sampling defaults"):
        model_sampling(folder)


def test_sampling_defaults_of_a_readable_folder(tmp_path):
    folder = qwen_folder(tmp_path)
    assert model_sampling(folder) == {}
    (folder / "generation_config.json").write_text(json.dumps({"temperature": 0.6, "top_p": 0.95}))
    assert model_sampling(folder) == {"temperature": 0.6, "top_p": 0.95}


class Vocab:
    """A stand-in tokenizer: token text by id."""

    def id_to_token(self, i):
        return {0: "<s>", 1: "</s>"}.get(i)


def test_minicpm5_bos_comes_from_its_files(tmp_path):
    from seventy.api.minicpm5_chat import bos_text

    (tmp_path / "config.json").write_text(json.dumps({"bos_token_id": 0}))
    assert bos_text(tmp_path, Vocab()) == "<s>"
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"bos_token": {"content": "<s>"}}))
    assert bos_text(tmp_path, Vocab()) == "<s>"


@pytest.mark.parametrize("case", ["no bos anywhere", "damaged tokenizer_config", "unknown bos id", "no config"])
def test_minicpm5_prompt_without_its_bos_is_refused(tmp_path, case):
    """The prompt never goes without the BOS token: the chat setup refuses with the reason."""
    from seventy.api.minicpm5_chat import bos_text

    config = {"no bos anywhere": {}, "damaged tokenizer_config": {"bos_token_id": 0},
              "unknown bos id": {"bos_token_id": 7}, "no config": None}[case]
    if config is not None:
        (tmp_path / "config.json").write_text(json.dumps(config))
    if case == "damaged tokenizer_config":
        (tmp_path / "tokenizer_config.json").write_text("{damaged")
    with pytest.raises(ValueError):
        bos_text(tmp_path, Vocab())


def test_gguf_folder_with_an_unreadable_model_file_is_refused(tmp_path):
    """The GGUF metadata sets the expert counts over the base config.json and must hold an architecture that the
    family reads: a model file that cannot be read is a refusal with the reason."""
    folder = qwen_folder(tmp_path)
    (folder / "model-Q4_K_M.gguf").write_bytes(TRUNCATED_GGUF)
    with pytest.raises(UnsupportedModel, match="cannot be read"):
        load_config(folder)


def test_unreadable_safetensors_index_is_a_refusal_reason(tmp_path):
    folder = qwen_folder(tmp_path)
    assert folder_packed_integer_reason(folder) is None
    (folder / "model.safetensors.index.json").write_text("{damaged")
    reason = folder_packed_integer_reason(folder)
    assert reason is not None and "cannot be read" in reason
    with pytest.raises(UnsupportedModel, match="cannot be read"):
        load_config(folder)


def test_mtp_check_of_an_unreadable_index_is_an_error(tmp_path):
    folder = qwen_folder(tmp_path)
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"mtp.fc.weight": "a"}}))
    assert has_mtp(folder) is False
    (folder / "model.safetensors.index.json").write_text("{damaged")
    with pytest.raises(ValueError, match="cannot be read"):
        has_mtp(folder)


def test_mtp_check_of_an_unreadable_gguf_file_is_an_error(tmp_path):
    folder = qwen_folder(tmp_path)
    (folder / "model.gguf").write_bytes(TRUNCATED_GGUF)
    with pytest.raises(ValueError, match="model.gguf"):
        has_mtp(folder)


@pytest.mark.parametrize("function", ["drafter_file", "drafters_only", "markov_context_file"])
def test_gguf_drafter_scan_names_an_unreadable_file(tmp_path, function):
    from seventy import gguf_drafter

    (tmp_path / "dflash-drafter.gguf").write_bytes(TRUNCATED_GGUF)
    with pytest.raises(ValueError, match="dflash-drafter.gguf"):
        getattr(gguf_drafter, function)(tmp_path)


def test_gguf_drafter_scan_of_a_folder_without_gguf_files(tmp_path):
    from seventy import gguf_drafter

    assert gguf_drafter.drafter_file(tmp_path) is None and gguf_drafter.drafters_only(tmp_path) is False
    assert gguf_drafter.markov_context_file(tmp_path) is None


def test_tekken_settings_of_a_damaged_file_are_an_error(tmp_path):
    from seventy.families.nemochonk import tekken_settings

    assert tekken_settings(tmp_path) == {}
    (tmp_path / "tekken.json").write_text(json.dumps({"vocab": [], "model_settings_builder": {"a": 1}}))
    assert tekken_settings(tmp_path) == {"a": 1}
    (tmp_path / "tekken.json").write_text("{\"vocab\": [damaged")
    with pytest.raises(ValueError, match="tekken.json"):
        tekken_settings(tmp_path)


def test_dspark_check_of_an_unreadable_drafter_is_an_error(tmp_path):
    from seventy.model.dspark import is_dspark

    (tmp_path / "config.json").write_text("{damaged")
    with pytest.raises(ValueError, match="cannot be read"):
        is_dspark(tmp_path)
