"""The inkling2_loop GGUF reader (seventy/gguf_inkling2.py) against the safetensors checkpoint: every non-expert
tensor of the checkpoint has its GGUF counterpart in the checkpoint's shape, and the tensors that the converter stores
in F32 (convolutions, clip scales, residual queries, loop controllers, message queries) are equal. The experts keep
their GGUF blocks. How far the file's quantized values are from the checkpoint is the file's property (its quantizer
can clip outliers), not the reader's: test_weight_report records it and does not fail on it. The reader's layout of
the quantized values is checked by their correlation with the checkpoint (test_the_values_keep_the_checkpoint_layout),
which clipping hardly moves and a scrambled layout breaks. The exactness of the block decoder is checked by
tests/test_gguf_reference.py. Needs a GGUF folder of Inkling 2 Mini with its config.json (SEVENTY_TEST_INKLING_GGUF)
and thinkingmachines/Inkling-2-Mini in the Hugging Face cache (or SEVENTY_TEST_INKLING_MODEL);
SEVENTY_TEST_GGUF_REPORT names a JSON file for the report (else it is printed only)."""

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
LAYOUT_R = 0.9
"""The lowest correlation of a quantized tensor with the checkpoint (test_the_values_keep_the_checkpoint_layout).
Measured with the files' own clipping: the lowest per tensor is 0.9961 in lmstudio-community's Q4_K_M file (Q4_K)
and 0.9821 in unsloth's UD-IQ2_XXS file (IQ3_XXS attention projections), and the tensor that unsloth's UD-Q3_K_XL
file clips most (layers.20.attn.wo_ud, a deviation of 0.118 of its largest value) is at 0.99982, so clipping moves
the correlation by less than 0.001. A scrambled layout falls far below: on both files, the halves of the rows swapped
(gate and up, two head groups) give at most 0.575, blocks of 64 rows in reverse order (head order) 0.188, and rows in
random order 0.624 (layers.17.attn.attn_sink_proj, whose 24 rows are alike)."""


def _r(a: torch.Tensor, b: torch.Tensor) -> float:
    """The Pearson correlation of two tensors' values (FP64)."""
    x, y = a.reshape(-1).double(), b.reshape(-1).double()
    x, y = x - x.mean(), y - y.mean()
    d = (x.norm() * y.norm()).item()
    return (x @ y).item() / d if d > 0 else float("nan")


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


@pytest.fixture(scope="module")
def rows(folders):
    """Per non-expert tensor: the GGUF types, the largest deviation from the checkpoint (relative to the tensor's
    largest value) with its position and both values, the median deviation, the clipped weights (CLIP), whether it is
    exact, its correlation r with the checkpoint, and r_swapped: the correlation of the checkpoint with the GGUF values
    whose two halves of rows are swapped (what a reader that swaps them would give)."""
    from seventy.checkpoint import Checkpoint

    gguf, model = folders
    g, c = Checkpoint(gguf), Checkpoint(model)
    raw, names = getattr(g, "raw", {}), getattr(g, "names_map", {})
    out = []
    for name, a, b in _pairs(g, c):
        diff = (a - b).abs()
        scale = b.abs().max().clamp(min=1e-9)
        worst = int(diff.argmax())
        mags = a.abs().reshape(-1, a.shape[-1]) if a.dim() else a.abs().reshape(1, 1)
        clipped = int((b.abs().reshape(mags.shape) > mags.amax(dim=1, keepdim=True) * (1 + CLIP)).sum())
        swapped = _r(torch.roll(a, a.shape[0] // 2, 0), b) if a.dim() >= 2 and a.shape[0] >= 2 else None
        out.append({"name": name, "types": sorted({raw[r].type for r in names.get(name, ()) if r in raw}),
                    "max_dev": (diff.max() / scale).item(), "median_dev": (diff.median() / scale).item(),
                    "at": worst, "gguf": a.reshape(-1)[worst].item(), "checkpoint": b.reshape(-1)[worst].item(),
                    "clipped": clipped, "exact": bool(torch.equal(a, b)), "r": _r(a, b), "r_swapped": swapped})
    assert out
    return out


def test_weight_report(folders, rows):
    """A report, not a check: per tensor the GGUF types, the largest deviation from the checkpoint (relative to the
    tensor's largest value) with its position and both values, and the clipped weights (checkpoint values whose
    magnitude exceeds the largest decoded magnitude of their row by more than CLIP: the file cannot hold them, the
    quantizer clipped them or rounded its top level down); for the file the largest deviation, the tensors that are
    exact and those with clipped weights. Example: unsloth's UD-Q3_K_XL file has layers.20.attn.wo_ud (Q6_K) at 0.118
    of its largest value (-0.1773 for -0.2119), median 8e-4."""
    gguf, _ = folders
    top = max(rows, key=lambda r: r["max_dev"])
    report = {"gguf": gguf.name, "tensors": len(rows), "exact": sum(r["max_dev"] == 0 for r in rows),
              "largest": top, "with_clipped": [r["name"] for r in rows if r["clipped"]],
              "clipped_weights": sum(r["clipped"] for r in rows), "lowest_r": min(r["r"] for r in rows),
              "per_tensor": rows}
    print(json.dumps({k: v for k, v in report.items() if k != "per_tensor"}, indent=1))
    if os.environ.get("SEVENTY_TEST_GGUF_REPORT"):
        Path(os.environ["SEVENTY_TEST_GGUF_REPORT"]).write_text(json.dumps(report, indent=1))


def test_the_values_keep_the_checkpoint_layout(rows):
    """The guard that clipping cannot fail: every tensor that the file stores in F32 equals the checkpoint, and every
    quantized tensor correlates with the checkpoint at LAYOUT_R or more, so a reader that puts the values in another
    order (head order, gate and up halves) fails. The guard has that power on this file: each quantized tensor with
    the halves of its rows swapped is below LAYOUT_R."""
    stored = [r for r in rows if r["types"] == ["F32"]]
    quantized = [r for r in rows if r not in stored]
    assert stored and quantized
    assert [r["name"] for r in stored if not r["exact"]] == []
    assert [(r["name"], round(r["r"], 4)) for r in quantized if not r["r"] >= LAYOUT_R] == []
    assert [(r["name"], round(r["r_swapped"], 4)) for r in quantized
            if r["r_swapped"] is not None and not r["r_swapped"] < LAYOUT_R] == []


def test_static_convolutions_and_queries_undo_the_converter(folders):
    from seventy.checkpoint import Checkpoint

    gguf, model = folders
    g, c = Checkpoint(gguf), Checkpoint(model)
    for name in ("model.llm.layers.5.attn.k_sconv.static_w", "model.llm.layers.0.attn.v_sconv.weight",
                 "model.llm.layers.3.attn.rel_logits_proj.proj", "model.llm.middle_cycle_cross_pass_queries",
                 "model.llm.middle_cycle_cross_pass_kv_queries", "model.llm.layers.11.attn_sconv.weight"):
        assert torch.equal(g.tensor(name).float(), c.tensor(name).float()), name
