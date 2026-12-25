"""--mtp-experts q2_0: the engine takes it only where it changes the MTP layer (CPU)."""

import argparse
from types import SimpleNamespace

from seventy import config, families
from seventy import __main__ as cli


def test_the_engine_refuses_2_bit_mtp_experts_where_the_mtp_layer_loads_them_as_stored(tmp_path, monkeypatch):
    """moe.MoE requantizes the routed experts of the MTP layer of a Qwen GGUF build to Q2_0 (panel.models.
    MTP_Q2_FAMILIES). Mistral 5 Nano's MTP layer is a latent MoE that loads its experts as stored: a 2.1.0 start of
    unsloth's UD-IQ2_XXS on one V100 with --mtp-experts q2_0 had the KV cache (596,672 tokens) and the speed of the
    start without it. The engine now refuses the option there, for a safetensors MTP layer and without the MTP
    drafter, as the Start page does; model (the default) always passes."""
    monkeypatch.setattr(families, "of", lambda cfg: cfg.family)
    monkeypatch.setattr(config, "is_gguf_folder", lambda path: path.name == "gguf")
    qwen = SimpleNamespace(family=SimpleNamespace(name="qwen", display_name="Qwen"), text=SimpleNamespace(is_moe=True))
    nano = SimpleNamespace(family=SimpleNamespace(name="nemochonk", display_name="Mistral 5 Nano"),
                           text=SimpleNamespace(is_moe=True))
    q2 = argparse.Namespace(mtp_experts="q2_0")
    assert cli._mtp_experts_problem(q2, qwen, tmp_path / "gguf", "mtp") is None
    assert cli._mtp_experts_problem(argparse.Namespace(mtp_experts="model"), nano, tmp_path / "gguf", None) is None
    assert "Mistral 5 Nano" in cli._mtp_experts_problem(q2, nano, tmp_path / "gguf", "mtp")
    assert "GGUF" in cli._mtp_experts_problem(q2, qwen, tmp_path / "checkpoint", "mtp")
    assert "--draft-model mtp" in cli._mtp_experts_problem(q2, qwen, tmp_path / "gguf", None)
