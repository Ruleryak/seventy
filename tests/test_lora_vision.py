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
from seventy.model.vision import LoraShard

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
    lora_terms = {k: [(a.half().cuda(), b.half().cuda(), s * 0.75, 0)] for k, (a, b, s) in terms.items()}
    assert set(plain.lora_modules()) >= set(lora_terms)
    got, want = plain.encode(image, lora=lora_terms), ref.encode(image)
    base_out = plain.encode(image)
    assert torch.equal(plain.encode(image, lora=None), base_out)
    change = (want.float() - base_out.float()).abs().max().item()
    err = (got.float() - want.float()).abs().max().item()
    assert change > 0.05 and err < 0.02 * change, (err, change)


def test_runtime_keeps_each_rank_part_of_vision_terms():
    """The runtime cuts A's columns and B's rows of a vision term to the rank's shard (lora_modules: rows, columns,
    the product, its first column, a folded row scale), counts its bytes, scales the terms by the mix weight in
    vision_terms, refuses a term on a projection that the tower does not
    have, and leaves the vision terms out on a start without the vision tower (no images)."""
    from seventy import lora_runtime

    node = type("Node", (), {"__module__": "seventy.model.test"})
    model = node()
    rows = torch.tensor([2, 3, 6, 7])
    model.vision = SimpleNamespace(lora_modules=lambda: {
        "visual.blocks.0.attn.qkv": LoraShard(rows, None, "qkv0", 4, torch.arange(1.0, 5.0)),
        "visual.blocks.0.attn.proj": LoraShard(None, (4, 8), "proj0")})
    rt = lora_runtime.LoraRuntime(model, "model.", 16, "cuda")
    qa, qb, pa, pb = torch.randn(2, 8), torch.randn(12, 2), torch.randn(2, 8), torch.randn(8, 2)
    rt.add(lora.Adapter("v", Path("v"), "peft", "", [lora.Term("visual.blocks.0.attn.qkv", "vision", "", qa, qb, 2.0),
                                                     lora.Term("visual.blocks.0.attn.proj", "vision", "", pa, pb, 1.0)],
                        "0"))
    got = rt.vision_terms((("v", 0.5),))
    (a, b, s, at), = got["qkv0"]
    assert torch.equal(a.cpu(), qa.half()) and torch.equal(b.cpu(), (qb[rows] * torch.arange(1.0, 5.0)[:, None]).half())
    assert (s, at) == (1.0, 4)
    (a, b, s, at), = got["proj0"]
    assert torch.equal(a.cpu(), pa[:, 4:8].half()) and torch.equal(b.cpu(), pb.half()) and (s, at) == (0.5, 0)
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


def _merged_check(tower_of, base: dict, terms: dict, image: torch.Tensor, rank_rows: bool = True):
    """terms {checkpoint module: (A, B, scale)}: the tower with the runtime's terms of an adapter of those Terms (its
    LoRA modules and names, mix weight 0.75) against the tower of the merged checkpoint weights W + 0.75 s B A."""
    from seventy import lora_runtime

    merged = dict(base)
    for name, (a, b, s) in terms.items():
        key = f"{name}.weight"
        merged[key] = (base[key].float() + 0.75 * s * (b.half().float() @ a.half().float())).to(base[key].dtype)
    plain, ref = tower_of("base", base), tower_of("merged", merged)
    node = type("Node", (), {"__module__": "seventy.model.test"})
    model = node()
    model.vision = plain
    rt = lora_runtime.LoraRuntime(model, "model.", 16, "cuda")
    names = plain.lora_modules()
    adapter = [lora.Term(name.removeprefix("model."), "vision", "", a, b, s) for name, (a, b, s) in terms.items()]
    assert all(t.module in names for t in adapter)
    rt.add(lora.Adapter("v", Path("v"), "peft", "", adapter, "0"))
    got = plain.encode(image, lora=rt.vision_terms((("v", 0.75),)))
    want, base_out = ref.encode(image), plain.encode(image)
    change = (want.float() - base_out.float()).abs().max().item()
    err = (got.float() - want.float()).abs().max().item()
    assert change > 0.05 and err < 0.03 * change, (err, change)


@pytest.mark.parametrize("fp32", [False, True])
@pytest.mark.parametrize("fused", [True, False])
def test_pixtral_tower_terms_give_the_merged_weights(tmp_path, monkeypatch, fp32, fused):
    """The Mistral 5 Nano (Pixtral) tower: terms on q, k, v (query and key rows reordered by the loader), o, w1, w3
    (one SwiGLU product), w2 (of the FP32 SwiGLU before its scaling), the patch merger (columns reordered) and the
    adapter's w_in and w_out, in the FP16 tower (with and without the fused rotary kernel) and the FP32 tower."""
    from seventy.model import pixtral

    if not fused:
        monkeypatch.setattr(pixtral.vit_fused, "enabled", lambda x: False)
    from seventy.checkpoint import Checkpoint
    from seventy.model.pixtral import PixtralTower

    cfg = VisionConfig(depth=2, hidden_size=64, intermediate_size=128, num_heads=4, in_channels=3, patch_size=8,
                       temporal_patch_size=1, spatial_merge_size=2, out_hidden_size=32, num_position_embeddings=0,
                       hidden_act="silu", rope_theta=10000.0, norm_eps=1e-5)
    g = torch.Generator().manual_seed(5)

    def r(*shape, s=None):
        return (torch.randn(*shape, generator=g) * (s if s is not None else 1 / shape[-1] ** 0.5)).to(torch.bfloat16)

    base = {"vision_encoder.patch_conv.weight": r(64, 3, 8, 8, s=0.02),
            "vision_encoder.ln_pre.weight": 1 + r(64, s=0.1),
            "pre_mm_projector_norm.weight": 1 + r(64, s=0.1), "patch_merger.merging_layer.weight": r(64, 256),
            "vision_language_adapter.w_in.weight": r(48, 64), "vision_language_adapter.w_out.weight": r(32, 48)}
    for i in range(2):
        p = f"vision_encoder.transformer.layers.{i}"
        base |= {f"{p}.attention.{w}.weight": r(64, 64) for w in ("wq", "wk", "wv", "wo")}
        base |= {f"{p}.feed_forward.w1.weight": r(128, 64), f"{p}.feed_forward.w3.weight": r(128, 64),
                 f"{p}.feed_forward.w2.weight": r(64, 128), f"{p}.attention_norm.weight": 1 + r(64, s=0.1),
                 f"{p}.ffn_norm.weight": 1 + r(64, s=0.1)}
    shapes = {"vision_encoder.transformer.layers.0.attention.wq": (64, 64),
              "vision_encoder.transformer.layers.0.attention.wk": (64, 64),
              "vision_encoder.transformer.layers.1.attention.wv": (64, 64),
              "vision_encoder.transformer.layers.1.attention.wo": (64, 64),
              "vision_encoder.transformer.layers.0.feed_forward.w1": (128, 64),
              "vision_encoder.transformer.layers.0.feed_forward.w3": (128, 64),
              "vision_encoder.transformer.layers.1.feed_forward.w2": (64, 128),
              "patch_merger.merging_layer": (64, 256), "vision_language_adapter.w_in": (48, 64),
              "vision_language_adapter.w_out": (32, 48)}
    terms = {m: (torch.randn(4, k, generator=g) * 0.3, torch.randn(n, 4, generator=g) * 0.3, 0.5)
             for m, (n, k) in shapes.items()}

    def tower_of(name, tensors):
        (tmp_path / name).mkdir()
        save_file(tensors, str(tmp_path / name / "model.safetensors"))
        return PixtralTower(cfg, Checkpoint(tmp_path / name), "cuda", fp32=fp32)

    image = torch.randint(0, 256, (32, 48, 3), generator=g, dtype=torch.uint8)
    _merged_check(tower_of, base, terms, image)


@pytest.mark.parametrize("fused", [True, False])
def test_inkling_tower_terms_give_the_merged_weights(tmp_path, monkeypatch, fused):
    """The Inkling 2 tower: terms on q, k, v (query and key rows reordered by the loader), out_proj and c_proj (the
    layer scales folded in by the loader), c_fc, proj_in and proj_out, on the fused and the plain block paths."""
    from seventy.model import inkling_vision

    assert inkling_vision.vit_fused.enabled(torch.zeros(1, device="cuda"))
    if not fused:
        monkeypatch.setattr(inkling_vision.vit_fused, "enabled", lambda x: False)
    from seventy.checkpoint import Checkpoint
    from seventy.model.inkling_vision import InklingVisionTower

    cfg = VisionConfig(depth=2, hidden_size=64, intermediate_size=128, num_heads=4, in_channels=3, patch_size=8,
                       temporal_patch_size=1, spatial_merge_size=2, out_hidden_size=32, num_position_embeddings=16,
                       hidden_act="gelu", rope_theta=10000.0, norm_eps=1e-5)
    g = torch.Generator().manual_seed(7)

    def r(*shape, s=None):
        return (torch.randn(*shape, generator=g) * (s if s is not None else 1 / shape[-1] ** 0.5)).to(torch.bfloat16)

    b = "model.visual.backbone."
    base = {f"{b}embeddings.patch_embedding.weight": r(64, 192, s=0.05), f"{b}embeddings.position_embedding": r(16, 64),
            f"{b}embeddings.class_embedding": r(64, s=0.1), f"{b}embeddings.cls_position_embedding": r(64, s=0.1),
            f"{b}ln_pre.weight": 1 + r(64, s=0.1), f"{b}ln_pre.bias": r(64, s=0.1),
            "model.visual.proj_in.weight": r(96, 256), "model.visual.proj_out.weight": r(32, 96)}
    for i in range(2):
        p = f"{b}layers.{i}"
        for w in ("q_proj", "k_proj", "v_proj", "out_proj"):
            base |= {f"{p}.self_attn.{w}.weight": r(64, 64), f"{p}.self_attn.{w}.bias": r(64, s=0.1)}
        base |= {f"{p}.mlp.c_fc.weight": r(128, 64), f"{p}.mlp.c_fc.bias": r(128, s=0.1),
                 f"{p}.mlp.c_proj.weight": r(64, 128), f"{p}.mlp.c_proj.bias": r(64, s=0.1),
                 f"{p}.ls_1.gamma": 0.5 + r(64, s=0.2), f"{p}.ls_2.gamma": 0.5 + r(64, s=0.2),
                 f"{p}.ln_1.weight": 1 + r(64, s=0.1), f"{p}.ln_1.bias": r(64, s=0.1),
                 f"{p}.ln_2.weight": 1 + r(64, s=0.1), f"{p}.ln_2.bias": r(64, s=0.1)}
    shapes = {f"{b}layers.0.self_attn.q_proj": (64, 64), f"{b}layers.0.self_attn.k_proj": (64, 64),
              f"{b}layers.1.self_attn.v_proj": (64, 64), f"{b}layers.1.self_attn.out_proj": (64, 64),
              f"{b}layers.0.mlp.c_fc": (128, 64), f"{b}layers.1.mlp.c_proj": (64, 128),
              "model.visual.proj_in": (96, 256), "model.visual.proj_out": (32, 96)}
    terms = {m: (torch.randn(4, k, generator=g) * 0.3, torch.randn(n, 4, generator=g) * 0.3, 0.5)
             for m, (n, k) in shapes.items()}

    def tower_of(name, tensors):
        (tmp_path / name).mkdir()
        save_file(tensors, str(tmp_path / name / "model.safetensors"))
        return InklingVisionTower(cfg, Checkpoint(tmp_path / name), "cuda")

    image = torch.randint(0, 256, (40, 56, 3), generator=g, dtype=torch.uint8)
    _merged_check(tower_of, base, terms, image)


def test_inkling_and_nano_names_place_the_vision_projections():
    """The Inkling 2 name map places its tower's projections as they are; the Nano map takes transformers' names
    (vision_tower, multi_modal_projector) and Mistral's, and gives the tower's Mistral-format names."""
    from seventy import families
    from test_lora import INKLING, NANO

    def placed(family, raw, names):
        nm = families.named(family).lora_names(raw)
        header = {f"base_model.model.{m}.lora_{w}.weight": {"dtype": "F32", "shape": [4, 8] if w == "A" else [8, 4]}
                  for m in names for w in "AB"}
        return sorted((p.module, p.kind) for i in lora.plan_peft({"r": 4, "lora_alpha": 8}, header, nm).items
                      for p in i.places)

    assert placed("inkling2", INKLING, ["model.visual.backbone.layers.3.self_attn.out_proj", "model.visual.proj_in"]) \
        == [("visual.backbone.layers.3.self_attn.out_proj", "vision"), ("visual.proj_in", "vision")]
    assert placed("nemochonk", NANO, ["model.vision_tower.transformer.layers.2.attention.q_proj",
                                      "model.vision_tower.transformer.layers.2.feed_forward.up_proj",
                                      "model.multi_modal_projector.linear_2",
                                      "patch_merger.merging_layer"]) == [
        ("patch_merger.merging_layer", "vision"), ("vision_encoder.transformer.layers.2.attention.wq", "vision"),
        ("vision_encoder.transformer.layers.2.feed_forward.w3", "vision"),
        ("vision_language_adapter.w_out", "vision")]
