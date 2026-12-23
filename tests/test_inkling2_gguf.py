"""The inkling2_loop GGUF reader (seventy/gguf_inkling2.py) against the safetensors checkpoint: every non-expert
tensor of the checkpoint has its GGUF counterpart in the checkpoint's shape, and the tensors that the converter stores
in F32 (convolutions, clip scales, residual queries, loop controllers, message queries) are equal. The experts keep
their GGUF blocks. How far the file's quantized values are from the checkpoint is the file's property (its quantizer
can clip outliers), not the reader's: test_weight_report records it and does not fail on it. The exactness of the
block decoder is checked by tests/test_gguf_reference.py. Needs a GGUF folder of Inkling 2 Mini with its config.json
(SEVENTY_TEST_INKLING_GGUF) and thinkingmachines/Inkling-2-Mini in the Hugging Face cache (or
SEVENTY_TEST_INKLING_MODEL); SEVENTY_TEST_GGUF_REPORT names a JSON file for the report (else it is printed only)."""

import json
import os
from pathlib import Path

import pytest
import torch
from huggingface_hub.errors import LocalEntryNotFoundError

pytestmark = pytest.mark.model
CLIP = 0.05
"""A checkpoint value counts as clipped when its magnitude exceeds the largest decoded magnitude of its row by more
than this share (test_weight_report)."""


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


def _pairs(g, c):
    """(name, GGUF tensor, checkpoint tensor in the GGUF tensor's shape) of each non-expert tensor of the GGUF folder
    (the embedding and output head: their first 2048 rows)."""
    for name in g.names("model.llm."):
        source = name if name in c else name.removesuffix(".weight")
        a = g.tensor(name).float()
        b = c.tensor(source).float()
        assert a.numel() == b.numel(), name
        b = b.reshape(a.shape)
        if name.endswith(("embed.weight", "unembed.weight")):
            a, b = a[:2048], b[:2048]
        yield name, a, b


def test_names_and_shapes(folders):
    """Every non-expert tensor of the checkpoint has a GGUF counterpart with as many values; the experts of all 24
    layers keep their GGUF blocks, gate and up together."""
    from seventy.checkpoint import Checkpoint
    from seventy.gguf_inkling2 import Inkling2GGUFCheckpoint

    gguf, model = folders
    g, c = Checkpoint(gguf), Checkpoint(model)
    assert isinstance(g, Inkling2GGUFCheckpoint)
    wanted = [n for n in c.names("model.llm.") if ".experts." not in n]
    missing = [n for n in wanted if n not in g and f"{n}.weight" not in g]
    assert missing == []
    for name in g.names("model.llm."):
        source = name if name in c else name.removesuffix(".weight")
        assert g.tensor(name).numel() == c.tensor(source).numel(), name
    layers = {n.split(".")[3] for n in g.expert_map}
    assert len(layers) == 24
    for parts in g.expert_map.values():
        assert parts["gate_up"].dims[1] == 2 * parts["down"].dims[0]


def test_weight_report(folders):
    """A report, not a check: per tensor the GGUF types, the largest deviation from the checkpoint (relative to the
    tensor's largest value) with its position and both values, and the clipped weights (checkpoint values whose
    magnitude exceeds the largest decoded magnitude of their row by more than CLIP: the file cannot hold them, the
    quantizer clipped them or rounded its top level down); for the file the largest deviation, the tensors that are
    exact and those with clipped weights. Example: unsloth's UD-Q3_K_XL file has layers.20.attn.wo_ud (Q6_K) at 0.118
    of its largest value (-0.1773 for -0.2119), median 8e-4."""
    from seventy.checkpoint import Checkpoint

    gguf, model = folders
    g, c = Checkpoint(gguf), Checkpoint(model)
    raw, names = getattr(g, "raw", {}), getattr(g, "names_map", {})
    rows = []
    for name, a, b in _pairs(g, c):
        diff = (a - b).abs()
        scale = b.abs().max().clamp(min=1e-9)
        worst = int(diff.argmax())
        mags = a.abs().reshape(-1, a.shape[-1]) if a.dim() else a.abs().reshape(1, 1)
        clipped = int((b.abs().reshape(mags.shape) > mags.amax(dim=1, keepdim=True) * (1 + CLIP)).sum())
        rows.append({"name": name, "types": sorted({raw[r].type for r in names.get(name, ()) if r in raw}),
                     "max_dev": (diff.max() / scale).item(), "median_dev": (diff.median() / scale).item(),
                     "at": worst, "gguf": a.reshape(-1)[worst].item(), "checkpoint": b.reshape(-1)[worst].item(),
                     "clipped": clipped})
    assert rows
    top = max(rows, key=lambda r: r["max_dev"])
    report = {"gguf": gguf.name, "tensors": len(rows), "exact": sum(r["max_dev"] == 0 for r in rows),
              "largest": top, "with_clipped": [r["name"] for r in rows if r["clipped"]],
              "clipped_weights": sum(r["clipped"] for r in rows), "per_tensor": rows}
    print(json.dumps({k: v for k, v in report.items() if k != "per_tensor"}, indent=1))
    if os.environ.get("SEVENTY_TEST_GGUF_REPORT"):
        Path(os.environ["SEVENTY_TEST_GGUF_REPORT"]).write_text(json.dumps(report, indent=1))


def test_static_convolutions_and_queries_undo_the_converter(folders):
    from seventy.checkpoint import Checkpoint

    gguf, model = folders
    g, c = Checkpoint(gguf), Checkpoint(model)
    for name in ("model.llm.layers.5.attn.k_sconv.static_w", "model.llm.layers.0.attn.v_sconv.weight",
                 "model.llm.layers.3.attn.rel_logits_proj.proj", "model.llm.middle_cycle_cross_pass_queries",
                 "model.llm.middle_cycle_cross_pass_kv_queries", "model.llm.layers.11.attn_sconv.weight"):
        assert torch.equal(g.tensor(name).float(), c.tensor(name).float()), name
