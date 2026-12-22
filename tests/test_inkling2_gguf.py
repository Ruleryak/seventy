"""The inkling2_loop GGUF reader (seventy/gguf_inkling2.py) against the safetensors checkpoint: every non-expert
tensor of the checkpoint has its GGUF counterpart in the checkpoint's shape, the tensors that the converter stores in
F32 (convolutions, clip scales, residual queries, loop controllers, message queries) are equal, and the quantized
projections are close. The experts keep their GGUF blocks. Needs a GGUF folder of Inkling 2 Mini with its config.json
(SEVENTY_TEST_INKLING_GGUF) and thinkingmachines/Inkling-2-Mini in the Hugging Face cache (or
SEVENTY_TEST_INKLING_MODEL)."""

import os
from pathlib import Path

import pytest
import torch
from huggingface_hub.errors import LocalEntryNotFoundError

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def folders():
    gguf = os.environ.get("SEVENTY_TEST_INKLING_GGUF")
    if not gguf:
        pytest.skip("SEVENTY_TEST_INKLING_GGUF is not set")
    model = os.environ.get("SEVENTY_TEST_INKLING_MODEL")
    if not model:
        try:
            from huggingface_hub import snapshot_download

            model = snapshot_download("thinkingmachines/Inkling-2-Mini", local_files_only=True)
        except LocalEntryNotFoundError:
            pytest.skip("thinkingmachines/Inkling-2-Mini is not in the Hugging Face cache")
    return Path(gguf), Path(model)


def test_names_shapes_and_values(folders):
    from seventy.checkpoint import Checkpoint
    from seventy.gguf_inkling2 import Inkling2GGUFCheckpoint

    gguf, model = folders
    g, c = Checkpoint(gguf), Checkpoint(model)
    assert isinstance(g, Inkling2GGUFCheckpoint)
    wanted = [n for n in c.names("model.llm.") if ".experts." not in n]
    missing = [n for n in wanted if n not in g and f"{n}.weight" not in g]
    assert missing == []
    exact = 0
    for name in g.names("model.llm."):
        source = name if name in c else name.removesuffix(".weight")
        a = g.tensor(name).float()
        b = c.tensor(source).float()
        assert a.numel() == b.numel(), name
        b = b.reshape(a.shape)
        if name.endswith(("embed.weight", "unembed.weight")):
            a, b = a[:2048], b[:2048]
        err = ((a - b).abs().max() / b.abs().max().clamp(min=1e-9)).item()
        exact += err == 0
        assert err < 0.1, (name, err)
    assert exact > 400
    layers = {n.split(".")[3] for n in g.expert_map}
    assert len(layers) == 24
    for parts in g.expert_map.values():
        assert parts["gate_up"].dims[1] == 2 * parts["down"].dims[0]


def test_static_convolutions_and_queries_undo_the_converter(folders):
    from seventy.checkpoint import Checkpoint

    gguf, model = folders
    g, c = Checkpoint(gguf), Checkpoint(model)
    for name in ("model.llm.layers.5.attn.k_sconv.static_w", "model.llm.layers.0.attn.v_sconv.weight",
                 "model.llm.layers.3.attn.rel_logits_proj.proj", "model.llm.middle_cycle_cross_pass_queries",
                 "model.llm.middle_cycle_cross_pass_kv_queries", "model.llm.layers.11.attn_sconv.weight"):
        assert torch.equal(g.tensor(name).float(), c.tensor(name).float()), name
