"""LoRA terms on the vision tower (seventy.model.vision.VisionTower with lora, seventy.lora_runtime.vision_terms): a
small tower from a synthetic checkpoint gives with an adapter's terms what the same tower gives with the merged
weights W + s B A, and without terms the bits of the plain tower; the runtime keeps each rank's rows and columns of a
term and scales them by the mix weight; the Qwen name map places the tower's projections."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from seventy import lora
from seventy.config import VisionConfig

pytestmark = pytest.mark.gpu
CFG = VisionConfig(depth=2, hidden_size=64, intermediate_size=128, num_heads=4, in_channels=3, patch_size=8,
                   temporal_patch_size=2, spatial_merge_size=2, out_hidden_size=32, num_position_embeddings=16,
                   hidden_act="gelu_pytorch_tanh")
MODULES = {"blocks.0.attn.qkv": (192, 64), "blocks.1.attn.proj": (64, 64), "blocks.0.mlp.linear_fc1": (128, 64),
           "blocks.1.mlp.linear_fc2": (64, 128), "merger.linear_fc1": (256, 256), "merger.linear_fc2": (32, 256)}


def _tensors(g: torch.Generator) -> dict[str, torch.Tensor]:
    def r(*shape, s=0.1):
        return (torch.randn(*shape, generator=g) * s).to(torch.bfloat16)

    out = {"model.visual.patch_embed.proj.weight": r(64, 3, 2, 8, 8, s=0.02), "model.visual.patch_embed.proj.bias": r(64),
           "model.visual.pos_embed.weight": r(16, 64), "model.visual.merger.norm.weight": 1 + r(64),
           "model.visual.merger.norm.bias": r(64)}
    for i in range(2):
        p = f"model.visual.blocks.{i}"
        out |= {f"{p}.norm1.weight": 1 + r(64), f"{p}.norm1.bias": r(64), f"{p}.norm2.weight": 1 + r(64),
                f"{p}.norm2.bias": r(64)}
    for name, (n, k) in {**MODULES, "blocks.1.attn.qkv": (192, 64), "blocks.0.attn.proj": (64, 64),
                         "blocks.1.mlp.linear_fc1": (128, 64), "blocks.0.mlp.linear_fc2": (64, 128)}.items():
        out[f"model.visual.{name}.weight"] = r(n, k, s=1 / k ** 0.5)
        out[f"model.visual.{name}.bias"] = r(n)
    return out


def _tower(folder: Path, tensors: dict[str, torch.Tensor]):
    from seventy.checkpoint import Checkpoint
    from seventy.model.vision import VisionTower

    folder.mkdir()
    save_file(tensors, str(folder / "model.safetensors"))
    return VisionTower(CFG, Checkpoint(folder), "cuda")


def test_vision_terms_give_the_merged_weights(tmp_path):
    g = torch.Generator().manual_seed(3)
    base = _tensors(g)
    terms = {f"visual.{m}": (torch.randn(4, k, generator=g) * 0.3, torch.randn(n, 4, generator=g) * 0.3, 0.5)
             for m, (n, k) in MODULES.items()}
    merged = dict(base)
    for name, (a, b, s) in terms.items():
        key = f"model.{name}.weight"
        merged[key] = (base[key].float() + s * 0.75 * (b.half().float() @ a.half().float())).to(torch.bfloat16)
    plain, ref = _tower(tmp_path / "base", base), _tower(tmp_path / "merged", merged)
    image = torch.randint(0, 256, (32, 48, 3), generator=g, dtype=torch.uint8)
    lora_terms = {k: [(a.half().cuda(), b.half().cuda(), s * 0.75)] for k, (a, b, s) in terms.items()}
    assert set(plain.lora_modules()) >= set(lora_terms)
    got, want = plain.encode(image, lora=lora_terms), ref.encode(image)
    base_out = plain.encode(image)
    assert torch.equal(plain.encode(image, lora=None), base_out)
    change = (want.float() - base_out.float()).abs().max().item()
    err = (got.float() - want.float()).abs().max().item()
    assert change > 0.05 and err < 0.02 * change, (err, change)


def test_runtime_keeps_each_rank_part_of_vision_terms():
    """The runtime cuts A's columns and B's rows of a vision term to the rank's shard (lora_modules), counts its
    bytes, scales the terms by the mix weight in vision_terms, refuses a term on a projection that the tower does not
    have, and leaves the vision terms out on a start without the vision tower (no images)."""
    from seventy import lora_runtime

    node = type("Node", (), {"__module__": "seventy.model.test"})
    model = node()
    rows = torch.tensor([2, 3, 6, 7])
    model.vision = SimpleNamespace(lora_modules=lambda: {"visual.blocks.0.attn.qkv": (rows, None),
                                                         "visual.blocks.0.attn.proj": (None, (4, 8))})
    rt = lora_runtime.LoraRuntime(model, "model.", 16, "cuda")
    qa, qb, pa, pb = torch.randn(2, 8), torch.randn(12, 2), torch.randn(2, 8), torch.randn(8, 2)
    rt.add(lora.Adapter("v", Path("v"), "peft", "", [lora.Term("visual.blocks.0.attn.qkv", "vision", "", qa, qb, 2.0),
                                                     lora.Term("visual.blocks.0.attn.proj", "vision", "", pa, pb, 1.0)],
                        "0"))
    got = rt.vision_terms((("v", 0.5),))
    (a, b, s), = got["visual.blocks.0.attn.qkv"]
    assert torch.equal(a.cpu(), qa.half()) and torch.equal(b.cpu(), qb[rows].half()) and s == 1.0
    (a, b, s), = got["visual.blocks.0.attn.proj"]
    assert torch.equal(a.cpu(), pa[:, 4:8].half()) and torch.equal(b.cpu(), pb.half()) and s == 0.5
    assert rt.adapters["v"].nbytes == 2 * (2 * 8 + 4 * 2 + 2 * 4 + 8 * 2) and rt.vision_terms(()) is None
    with pytest.raises(lora.AdapterRefused, match="visual.blocks.0.mlp.linear_fc1 of the vision tower, which"):
        rt.add(lora.Adapter("w", Path("w"), "peft", "", [lora.Term("visual.blocks.0.mlp.linear_fc1", "vision", "",
                                                                   pa, pb, 1.0)], "1"))
    bare = lora_runtime.LoraRuntime(node(), "model.", 16, "cuda")
    bare.add(lora.Adapter("v", Path("v"), "peft", "", [lora.Term("visual.blocks.0.attn.qkv", "vision", "", qa, qb,
                                                                 1.0)], "0"))
    assert bare.vision_terms((("v", 1.0),)) is None and bare.adapters["v"].nbytes == 0


def test_qwen_names_place_the_vision_projections():
    from seventy import families
    from test_lora import QWEN

    nm = families.named("qwen").lora_names(QWEN)
    header = {f"base_model.model.model.visual.{m}.lora_{w}.weight": {"dtype": "F32", "shape": [4, k] if w == "A"
                                                                      else [n, 4]}
              for m, (n, k) in MODULES.items() for w in "AB"}
    plan = lora.plan_peft({"r": 4, "lora_alpha": 8}, header, nm)
    assert sorted((p.module, p.kind) for i in plan.items for p in i.places) == sorted(
        (f"visual.{m}", "vision") for m in MODULES)
