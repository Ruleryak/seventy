"""The LoRA adapter reader (seventy.lora) and the family name maps: PEFT and GGUF copies of one adapter give the same
Terms, PEFT's fused expert layout, the refusals with their messages, the scales and the CPU reference. The GGUF copies
are made here with the row and column orders of llama.cpp's converters (convert_lora_to_gguf with conversion/qwen.py,
minicpm.py, llama.py, nemochonk.py), so the reader's inverse orders are checked against the converters' forward
orders, not against themselves.

SEVENTY_TEST_LORA_PAIRS (optional): a folder of adapter folders, each with adapter_config.json,
adapter_model.safetensors, one GGUF LoRA file of the same adapter and the base model's config.json (or params.json):
the PEFT and GGUF copies must give the same Terms (equal values after rounding to the GGUF file's type; a pair that a
converter merged: the same product on random rows, as the merged file's rank changes its scale)."""

from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from seventy import families, lora

QWEN = {"architectures": ["Qwen4ExpForConditionalGeneration"],
        "text_config": {"model_type": "qwen4_exp_text", "num_hidden_layers": 4, "num_experts": 4, "hidden_size": 16,
                        "moe_intermediate_size": 8, "linear_num_key_heads": 2, "linear_num_value_heads": 6,
                        "linear_key_head_dim": 4, "linear_value_head_dim": 3, "hc_lowrank": 6}}
MINICPM5 = {"architectures": ["MiniCPM5MoEForCausalLM"], "model_type": "minicpm5_moe", "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 4, "hidden_size": 16, "n_routed_experts": 4,
            "moe_intermediate_size": 8}
LLAMA = {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "num_attention_heads": 4,
         "num_key_value_heads": 2, "head_dim": 4, "hidden_size": 16}
NANO = {"params": {"hybrid_layer_pattern": "M-*EM-", "gdp": {"n_qk_heads": 2, "num_householder": 3,
                                                               "qk_head_dim": 4, "n_v_heads": 2, "v_head_dim": 2},
                   "moe": {"num_experts": 4}}}
INKLING = {"architectures": ["Inkling2LoopForConditionalGeneration"],
           "text_config": {"model_type": "inkling2_loop_text", "hidden_size": 16, "n_routed_experts": 4,
                           "intermediate_size": 8}}
GGUF_IDS = {"F32": 0, "F16": 1, "BF16": 30, "Q8_0": 8, "Q4_K": 12}


def names(family: str, raw: dict) -> lora.NameMap:
    return families.named(family).lora_names(raw)


def rnd(*shape: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed + 7 * len(shape) + sum(shape)))


def peft_plan(config: dict, pairs: dict[str, tuple[torch.Tensor, torch.Tensor]], nm: lora.NameMap):
    """The plan and Terms of a PEFT adapter given as {module: (A, B)} (embedding modules: lora_embedding_A/B)."""
    header, data = {}, {}
    for module, (a, b) in pairs.items():
        emb = module.endswith("embed_tokens")
        ka = f"{lora.PEFT_ROOT}{module}.{'lora_embedding_A' if emb else 'lora_A.weight'}"
        kb = f"{lora.PEFT_ROOT}{module}.{'lora_embedding_B' if emb else 'lora_B.weight'}"
        header[ka], header[kb] = {"dtype": "F32", "shape": list(a.shape)}, {"dtype": "F32", "shape": list(b.shape)}
        data[ka], data[kb] = a, b
    plan = lora.plan_peft(config, header, nm)
    return plan, {(t.module, t.part): t for t in lora.load(plan, data.__getitem__, nm)}


def gguf_plan(arch: str, alpha: float, pairs: dict[str, tuple[torch.Tensor, torch.Tensor]], nm: lora.NameMap,
              family: str):
    """The plan and Terms of a GGUF adapter given as {base tensor name: (lora_a, lora_b)} in PyTorch order."""
    meta = {"general.type": "adapter", "adapter.type": "lora", "general.architecture": arch,
            "adapter.lora.alpha": alpha}
    tensors, data = {}, {}
    for name, (a, b) in pairs.items():
        tensors[name + ".lora_a"], tensors[name + ".lora_b"] = (tuple(a.shape), "F32"), (tuple(b.shape), "F32")
        data[name + ".lora_a"], data[name + ".lora_b"] = a, b
    plan = lora.plan_gguf(meta, tensors, nm, families.named(family).gguf_architectures)
    return plan, {(t.module, t.part): t for t in lora.load(plan, data.__getitem__, nm)}


def same(x: dict, y: dict) -> None:
    assert set(x) == set(y)
    for k in x:
        assert torch.equal(x[k].a, y[k].a), k
        assert torch.equal(x[k].b, y[k].b), k
        assert x[k].scale == y[k].scale, k
        assert x[k].kind == y[k].kind, k


def tile(n: int, kh: int, vpk: int, hd: int) -> torch.Tensor:
    """llama.cpp conversion/qwen.py _reorder_v_heads: grouped value heads to tile-major."""
    return torch.arange(n).reshape(kh, vpk, hd).permute(1, 0, 2).reshape(n)


def test_scale_rules():
    s = lora.read_settings({"r": 16, "lora_alpha": 32})
    assert s.scale("model.layers.0.self_attn.q_proj") == 2.0
    s = lora.read_settings({"r": 16, "lora_alpha": 32, "use_rslora": True})
    assert s.scale("x") == pytest.approx(32 / 4)
    s = lora.read_settings({"r": 16, "lora_alpha": 32, "rank_pattern": {"q_proj": 8, "proj": 4},
                            "alpha_pattern": {"layers.1.self_attn.q_proj": 4}})
    assert s.rank("model.layers.0.self_attn.q_proj") == 8
    assert s.rank("model.layers.0.self_attn.k_proj") == 16
    assert s.scale("model.layers.1.self_attn.q_proj") == 0.5
    assert s.scale("model.layers.11.self_attn.q_proj") == 4.0


@pytest.mark.parametrize("field, value, words", [
    ("peft_type", "LOHA", "LOHA"), ("use_dora", True, "DoRA"),
    ("fan_in_fan_out", True, "Conv1D"),
    ("init_lora_weights", "pissa", "pissa"), ("layer_replication", [[0, 2]], "layer_replication"),
    ("use_bdlora", {"x": 1}, "BD-LoRA"), ("use_qalora", True, "QALoRA"), ("kasa_config", {"x": 1}, "KaSA"),
    ("arrow_config", {"x": 1}, "Arrow"), ("r", 4096, "ranks 1 to 2048"), ("rank_pattern", {"q_proj": 0}, "q_proj"),
])
def test_config_refusals(field, value, words):
    with pytest.raises(lora.AdapterRefused, match=words.replace("(", r"\(")):
        lora.read_settings({"r": 8, "lora_alpha": 16, field: value})


def test_ranks_above_one_part_are_read():
    """Ranks up to 2048 (the u columns of one mix on a projection) are read; the runtime splits them into parts."""
    assert lora.read_settings({"r": 512, "lora_alpha": 16, "rank_pattern": {"q_proj": 2048}}).rank("q_proj") == 2048


def test_expert_terms_above_one_part_split_by_rank():
    """lora_runtime.expert_parts makes parts of at most lora_mix.PART_RANK ranks of an expert term of rank 300: A
    rows and B columns of each part in order, for the experts of the rank."""
    from seventy import lora_runtime

    moe = SimpleNamespace(e0=1, e1=3)
    site = SimpleNamespace(moe=moe, module="layers.0.mlp.experts", geometry=[("down", 8, 0, 16)])
    a, b = rnd(4, 300, 8), rnd(4, 16, 300)
    parts = lora_runtime.expert_parts(site, {("layers.0.mlp.experts", "down"):
                                             lora.Term("layers.0.mlp.experts", "experts", "down", a, b, 0.5)}, "cpu")
    assert [(p.rank, tuple(p.a.shape), tuple(p.b_rows.shape)) for p in parts] == [(256, (2, 256, 8), (2, 16, 256)),
                                                                                (44, (2, 44, 8), (2, 16, 44))]
    assert torch.equal(parts[1].a.float(), a[1:3, 256:].half().float())
    assert torch.equal(parts[1].b_rows[1].float(), b[2, :, 256:].half().float())


def test_config_accepts_safe_inits():
    for init in (True, False, "gaussian", "eva", "orthogonal"):
        assert lora.read_settings({"r": 8, "lora_alpha": 16, "init_lora_weights": init}).r == 8


def _saved_header(entries: dict[str, list[int]]) -> dict:
    return {f"{lora.PEFT_ROOT}{k}": {"dtype": "BF16", "shape": v} for k, v in entries.items()}


def test_modules_to_save_and_base_layer_copies_have_places():
    """A PEFT file with whole module copies: the weights (and a bias) of the modules that end with a modules_to_save
    entry, as PEFT matches them, and the base_layer copy of an embedding layer that PEFT saves with
    save_embedding_layers, each with its place in the base model; the LoRA pairs stay pairs."""
    nm = names("qwen", QWEN)
    header = _saved_header({"model.layers.0.self_attn.q_proj.lora_A.weight": [2, 16],
                            "model.layers.0.self_attn.q_proj.lora_B.weight": [48, 2],
                            "model.embed_tokens.lora_embedding_A": [2, 40],
                            "model.embed_tokens.lora_embedding_B": [16, 2],
                            "model.embed_tokens.base_layer.weight": [40, 16],
                            "lm_head.weight": [40, 16],
                            "model.layers.1.mlp.gate.weight": [4, 16],
                            "model.layers.1.mlp.shared_expert.down_proj.weight": [16, 8],
                            "model.layers.1.mlp.shared_expert.down_proj.bias": [16]})
    plan = lora.plan_peft({"r": 2, "lora_alpha": 2, "modules_to_save": ["lm_head", "mlp.gate", "down_proj"]},
                          header, nm)
    assert sorted(i.pair.name for i in plan.items) == ["model.embed_tokens", "model.layers.0.self_attn.q_proj"]
    got = {p.saved.name: (p.place.module, p.place.kind, p.saved.base_layer, bool(p.saved.bias)) for p in plan.saved}
    assert got == {"model.embed_tokens": ("embed_tokens", "embedding", True, False),
                   "lm_head": ("lm_head", "head", False, False),
                   "model.layers.1.mlp.gate": ("layers.1.mlp.gate", "router", False, False),
                   "model.layers.1.mlp.shared_expert.down_proj": ("layers.1.mlp.shared_expert.down_proj", "linear",
                                                                  False, True)}
    assert lora.saved_bytes(next(p for p in plan.saved if p.place.kind == "router")) == 4 * 4 * 16
    assert lora.saved_bytes(next(p for p in plan.saved if p.place.kind == "head")) == 2 * 40 * 16


def test_qwen_family_knows_the_norms_whose_copies_take_no_table():
    """The planner's rule for the copies that take no norm table (Family.lora_output_norm, lora.saved_bytes) gives the
    norms of Qwen35TextModel.lora_output_norms, and not the q/k norms or the Gated DeltaNet norm (norm tables)."""
    from seventy.model.qwen3_5 import AttentionLayer, GatedDeltaNetLayer, Qwen35TextModel

    m = object.__new__(Qwen35TextModel)
    m.layers = [SimpleNamespace(input_norm=torch.ones(4), post_norm=torch.ones(4), mixer=object.__new__(kind))
                for kind in (AttentionLayer, GatedDeltaNetLayer)]
    m.layers[0].mixer.q_norm = m.layers[0].mixer.k_norm = torch.ones(4)
    m.layers[1].mixer.norm = torch.ones(4)
    m.final_norm = torch.ones(4)
    family = families.named("qwen")
    outputs = set(m.lora_output_norms())
    assert len(outputs) == 5 and outputs < set(m.lora_norms())
    assert all(family.lora_output_norm(n) == (n in outputs) for n in m.lora_norms())
    assert not families.named("inkling2").lora_output_norm("norm")

def test_modules_to_save_refusals():
    """A copy of a module that the model does not have names the module; a copy of the embedding or the head with
    another number of tokens than the model's vocabulary gives both sizes; a weight key of a module outside
    modules_to_save stays a key that seventy does not read."""
    nm = names("qwen", QWEN)
    with pytest.raises(lora.AdapterRefused, match="the model has no module score"):
        lora.plan_peft({"r": 2, "lora_alpha": 2, "modules_to_save": ["score"]},
                       _saved_header({"score.weight": [3, 16]}), nm)
    plan = lora.plan_peft({"r": 2, "lora_alpha": 2, "modules_to_save": ["input_layernorm", "norm"]},
                          _saved_header({"model.layers.0.input_layernorm.weight": [16], "model.norm.weight": [16]}), nm)
    assert sorted((p.place.module, p.place.kind) for p in plan.saved) == [("layers.0.input_layernorm", "norm"),
                                                                          ("norm", "norm")]
    assert [lora.saved_bytes(p) for p in plan.saved] == [4 * (1 + lora.NORM_TABLE_ROWS) * 16] * 2
    assert [lora.saved_bytes(p, True) for p in plan.saved] == [4 * 16] * 2
    with pytest.raises(lora.AdapterRefused, match="lm_head.weight is not a LoRA tensor"):
        lora.plan_peft({"r": 2, "lora_alpha": 2}, _saved_header({"lm_head.weight": [40, 16]}), nm)
    plan = lora.plan_peft({"r": 2, "lora_alpha": 2, "modules_to_save": ["embed_tokens"]},
                          _saved_header({"model.embed_tokens.weight": [44, 16]}), nm)
    raw = {**QWEN, "text_config": {**QWEN["text_config"], "vocab_size": 40}}
    assert lora.vocab_problem(plan, QWEN) is None
    with pytest.raises(lora.AdapterRefused, match="has 44 tokens, but the model's vocabulary has 40"):
        problem = lora.vocab_problem(plan, raw)
        raise lora.AdapterRefused(problem)


def test_trainable_tokens_are_token_row_copies():
    """PEFT trainable tokens (trainable_token_indices as a list or {module: list}) are copies of those token rows of
    the embedding; a model that ties its head to the embedding gets them on the head too; rows without their
    indices, another count and a token outside the vocabulary are refused."""
    nm = names("qwen", QWEN)
    key = "model.embed_tokens.token_adapter.trainable_tokens_delta"
    header = _saved_header({key: [3, 16]})
    for indices in ([5, 9, 39], {"embed_tokens": [5, 9, 39]}):
        plan = lora.plan_peft({"r": 2, "lora_alpha": 2, "trainable_token_indices": indices}, dict(header), nm)
        assert [(p.saved.tokens, p.place.kind) for p in plan.saved] == [((5, 9, 39), "embedding")]
    tied = {**QWEN, "text_config": {**QWEN["text_config"], "tie_word_embeddings": True, "vocab_size": 40}}
    lora.tied_head(plan, tied, nm)
    assert [(p.place.module, p.place.kind) for p in plan.saved] == [("embed_tokens", "embedding"), ("lm_head", "head")]
    assert lora.vocab_problem(plan, tied) is None
    small = {**QWEN, "text_config": {**QWEN["text_config"], "vocab_size": 32}}
    assert "trains token 39 of model.embed_tokens" in lora.vocab_problem(plan, small)
    with pytest.raises(lora.AdapterRefused, match="without their token indices"):
        lora.plan_peft({"r": 2, "lora_alpha": 2}, dict(header), nm)
    with pytest.raises(lora.AdapterRefused, match="3 trainable token rows of model.embed_tokens for 2 token"):
        lora.plan_peft({"r": 2, "lora_alpha": 2, "trainable_token_indices": [1, 2]}, dict(header), nm)


def test_lora_bias_and_trained_biases_are_read(tmp_path):
    """PEFT lora_bias (a bias of lora_B) becomes the Term's bias; with bias "all" a module's .bias key is its trained
    bias (a SavedWeight without a weight); without that setting such a key is not a tensor that seventy reads."""
    nm = names("qwen", QWEN)
    family = families.named("qwen")
    q_a, q_b, q_bias, o_bias = rnd(4, 16), rnd(48, 4), rnd(48), rnd(16)
    peft = tmp_path / "peft"
    peft.mkdir()
    (peft / lora.CONFIG).write_text(json.dumps({"r": 4, "lora_alpha": 8, "lora_bias": True, "bias": "all"}))
    keys = {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": q_a,
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": q_b,
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.bias": q_bias,
            "base_model.model.model.layers.0.self_attn.o_proj.bias": o_bias}
    save_file(keys, str(peft / lora.WEIGHTS))
    x = lora.read(peft, family, QWEN)
    assert torch.equal(x.terms[0].bias, q_bias) and x.terms[0].scale == 2.0
    assert [(c.module, c.weight, c.key) for c in x.saved] == [
        ("layers.0.self_attn.o_proj", None, "base_model.model.model.layers.0.self_attn.o_proj.bias")]
    assert torch.equal(x.saved[0].bias, o_bias)
    header = {k: {"dtype": "F32", "shape": list(v.shape)} for k, v in keys.items()}
    with pytest.raises(lora.AdapterRefused, match="o_proj.bias is not a LoRA tensor"):
        lora.plan_peft({"r": 4, "lora_alpha": 8, "lora_bias": True}, header, nm)


def test_biases_of_row_parallel_products_go_on_the_first_shard():
    """An added bias (lora_B's or a trained one) and the bias of a whole copy of a row-parallel projection (an input
    shard per rank, an all-reduce of the shards after it) go on the rank of the first input columns only."""
    from seventy import lora_runtime
    from seventy.model.layers import LoraSite

    got = []
    for cols in ((0, 8), (8, 16)):
        node = type("Node", (), {"__module__": "seventy.model.test"})
        model, site = node(), LoraSite()
        site.row_map, site.module_rows, site.cols = [("model.layers.0.self_attn.o_proj", 0, 16, 0)], {}, cols
        model.layers = [site]
        rt = lora_runtime.LoraRuntime(model, "model.", 16, "cpu")
        copy = lora.SavedWeight("layers.0.self_attn.o_proj", "linear", rnd(16, 16), rnd(16), "w")
        rt.add(lora.Adapter("c", Path("c"), "peft", "", [], "0", [copy]))
        term = lora.Term("layers.0.self_attn.o_proj", "linear", "", rnd(2, 16), rnd(16, 2), 2.0, bias=rnd(16))
        rt.add(lora.Adapter("b", Path("b"), "peft", "", [term], "1"))
        c, b = rt.adapters["c"].copies[0], rt.adapters["b"].copies.get(0)
        got.append((torch.equal(c.bias, copy.bias), b is not None and torch.equal(b.add, 2.0 * term.bias)))
        assert tuple(c.values.shape) == (16, 8) and torch.equal(c.values.float(), copy.weight[:, cols[0]:cols[1]].half()
                                                                .float())
    assert got == [(True, True), (False, False)]


def test_expert_copies_are_read():
    """Whole copies of routed experts: the fused parameters gate_up_proj and down_proj of a module under an entry of
    modules_to_save ([experts, out, in]), and the per-expert projections of a wrapped ModuleList, each placed on the
    experts of its layer with the part and the expert."""
    nm = names("qwen", QWEN)
    header = _saved_header({"model.layers.1.mlp.experts.gate_up_proj": [4, 16, 16],
                            "model.layers.1.mlp.experts.down_proj": [4, 16, 8],
                            "model.layers.2.mlp.experts.3.up_proj.weight": [8, 16]})
    plan = lora.plan_peft({"r": 2, "lora_alpha": 2, "modules_to_save": ["experts"]}, header, nm)
    got = sorted((p.place.module, p.place.kind, p.place.part, p.place.expert) for p in plan.saved)
    assert got == [("layers.1.mlp.experts", "experts", "down", None),
                   ("layers.1.mlp.experts", "experts", "gate_up", None), ("layers.2.mlp.experts", "experts", "up", 3)]


def test_activated_lora_takes_tokens_from_its_invocation():
    """Activated LoRA (alora_invocation_tokens): the adapter takes a request's tokens from the start of the last
    occurrence of the invocation sequence in the prompt (PEFT calculate_alora_offsets), none without it; a plain
    adapter takes every token; lora_runtime.mix_at gives each position's stack."""
    from seventy import lora_runtime

    assert lora.invocation_start([5, 1, 2, 9, 1, 2, 7], (1, 2)) == 4
    assert lora.invocation_start([5, 9, 7], (1, 2)) == -1 and lora.invocation_start([5], ()) == 0
    params = SimpleNamespace(lora=(("a", 1.0), ("b", 0.5)), lora_starts=(4, 0))
    assert lora_runtime.mix_at(params, 3) == (("b", 0.5),)
    assert lora_runtime.mix_at(params, 4) == (("a", 1.0), ("b", 0.5))
    assert lora_runtime.mix_at(SimpleNamespace(lora=(("a", 1.0),), lora_starts=(-1,)), 99) == ()
    assert lora_runtime.mix_at(SimpleNamespace(lora=(("a", 1.0),), lora_starts=()), 0) == (("a", 1.0),)


def test_unmapped_key_names_the_key():
    nm = names("qwen", QWEN)
    pairs = {"model.layers.0.self_attn.q_proj": (rnd(2, 16), rnd(48, 2)),
             "model.layers.0.input_layernorm": (rnd(2, 16), rnd(16, 2))}
    with pytest.raises(lora.AdapterRefused, match=r"input_layernorm.*lora_A\.weight"):
        peft_plan({"r": 2, "lora_alpha": 2}, pairs, nm)


def test_peft_key_and_pair_refusals():
    nm = names("qwen", QWEN)
    a = {"dtype": "F32", "shape": [2, 16]}
    with pytest.raises(lora.AdapterRefused, match="lora_A.default.weight"):
        lora.plan_peft({"r": 2, "lora_alpha": 2}, {"base_model.model.model.layers.0.mlp.up_proj.lora_A.default.weight":
                                                   a}, nm)
    with pytest.raises(lora.AdapterRefused, match="only one tensor"):
        lora.plan_peft({"r": 2, "lora_alpha": 2}, {"base_model.model.model.layers.0.mlp.up_proj.lora_A.weight": a}, nm)
    header = {"base_model.model.model.layers.0.mlp.up_proj.lora_A.weight": {"dtype": "I8", "shape": [2, 16]},
              "base_model.model.model.layers.0.mlp.up_proj.lora_B.weight": {"dtype": "F32", "shape": [8, 2]}}
    with pytest.raises(lora.AdapterRefused, match="type I8"):
        lora.plan_peft({"r": 2, "lora_alpha": 2}, header, nm)
    with pytest.raises(lora.AdapterRefused, match="config.json gives 4"):
        peft_plan({"r": 4, "lora_alpha": 2}, {"model.layers.0.mlp.up_proj": (rnd(2, 16), rnd(8, 2))}, nm)


def test_peft_fused_experts_follow_peft_layout():
    """PEFT ParamWrapper.get_delta_weight for a (E, out, in) parameter: einsum("o r e, e r i -> e o i") of B viewed
    (out, r, E) and A viewed (E, r, in)."""
    nm = names("qwen", QWEN)
    e, r, hidden, inter = 4, 3, 16, 8
    a_down, b_down = rnd(e * r, inter, seed=1), rnd(hidden, r * e, seed=2)
    a_gu, b_gu = rnd(e * r, hidden, seed=3), rnd(2 * inter, r * e, seed=4)
    config = {"r": r, "lora_alpha": 6, "alpha_pattern": {"experts.down_proj": 3},
              "target_parameters": ["mlp.experts.down_proj", "mlp.experts.gate_up_proj"]}
    plan, terms = peft_plan(config, {"model.language_model.layers.1.mlp.experts": (a_down, b_down),
                                     "model.language_model.layers.1.mlp.experts.base_layer": (a_gu, b_gu)}, nm)
    assert plan.max_rank() == r
    peft = {
        "down": torch.einsum("o r e, e r i -> e o i", b_down.reshape(hidden, r, e), a_down.reshape(e, r, inter)),
        "gate_up": torch.einsum("o r e, e r i -> e o i", b_gu.reshape(2 * inter, r, e), a_gu.reshape(e, r, hidden)),
    }
    down = terms[("layers.1.mlp.experts", "down")]
    assert down.scale == 1.0
    assert torch.allclose(down.delta(), peft["down"], atol=1e-5)
    gate, up = terms[("layers.1.mlp.experts", "gate")], terms[("layers.1.mlp.experts", "up")]
    assert gate.scale == up.scale == 2.0
    assert torch.allclose(torch.cat([gate.delta(), up.delta()], dim=1), 2.0 * peft["gate_up"], atol=1e-5)


def test_qwen_gguf_copy_gives_peft_terms():
    """A GGUF copy made with llama.cpp's Qwen converter orders (value heads tile-major in B rows of in_proj_qkv's
    value part, in_proj_z, in_proj_a, in_proj_b and in A columns of out_proj; token_embd.lora_a transposed;
    experts stacked) gives the PEFT Terms."""
    nm = names("qwen", QWEN)
    kh, vh, kd, vd, r = 2, 6, 4, 3, 2
    qk, v = 2 * kh * kd, vh * vd
    p = "model.language_model.layers.0."
    peft = {p + "linear_attn.in_proj_qkv": (rnd(r, 16), rnd(qk + v, r)), p + "linear_attn.in_proj_z": (rnd(r, 16, seed=1),
            rnd(v, r)), p + "linear_attn.in_proj_a": (rnd(r, 16, seed=2), rnd(vh, r)),
            p + "linear_attn.in_proj_b": (rnd(r, 16, seed=3), rnd(vh, r, seed=3)),
            p + "linear_attn.out_proj": (rnd(r, v), rnd(16, r, seed=4)), p + "self_attn.q_proj": (rnd(r, 16, seed=5),
            rnd(24, r)), p + "mlp.shared_expert_gate": (rnd(r, 16, seed=6), rnd(1, r)),
            "model.language_model.embed_tokens": (rnd(r, 50), rnd(16, r, seed=7)), "lm_head": (rnd(r, 16, seed=8),
            rnd(50, r)), "mtp.layers.0.self_attn.o_proj": (rnd(r, 24), rnd(16, r, seed=9))}
    experts = {k: (rnd(r, 16 if k != "down" else 8, seed=10 + i), rnd(16 if k == "down" else 8, r, seed=20 + i))
               for i, k in enumerate(("gate", "up", "down"))}
    for e in range(4):
        for k, (a, b) in experts.items():
            peft[f"{p}mlp.experts.{e}.{k}_proj"] = (a * (e + 1), b)
    _, want = peft_plan({"r": r, "lora_alpha": 4}, peft, nm)
    g = {}
    for name, (a, b) in peft.items():
        if "experts." in name:
            continue
        a, b = a.clone(), b.clone()
        if "in_proj_qkv" in name:
            b[qk:] = b[qk:][tile(v, kh, vh // kh, vd)]
        elif "in_proj_z" in name:
            b = b[tile(v, kh, vh // kh, vd)]
        elif "in_proj_a" in name or "in_proj_b" in name:
            b = b[tile(vh, kh, vh // kh, 1)]
        elif "out_proj" in name:
            a = a[:, tile(v, kh, vh // kh, vd)]
        gname = {p + "linear_attn.in_proj_qkv": "blk.0.attn_qkv", p + "linear_attn.in_proj_z": "blk.0.attn_gate",
                 p + "linear_attn.in_proj_a": "blk.0.ssm_alpha", p + "linear_attn.in_proj_b": "blk.0.ssm_beta",
                 p + "linear_attn.out_proj": "blk.0.ssm_out", p + "self_attn.q_proj": "blk.0.attn_q",
                 p + "mlp.shared_expert_gate": "blk.0.ffn_gate_inp_shexp", "lm_head": "output",
                 "model.language_model.embed_tokens": "token_embd", "mtp.layers.0.self_attn.o_proj": "blk.4.attn_output",
                 }[name]
        g[gname + ".weight"] = (a.T.contiguous() if gname == "token_embd" else a, b)
    for k, (a, b) in experts.items():
        g[f"blk.0.ffn_{k}_exps.weight"] = (torch.stack([a * (e + 1) for e in range(4)]), torch.stack([b] * 4))
    plan, got = gguf_plan("qwen4exp", 4.0, g, nm, "qwen")
    same(want, got)
    assert want[("embed_tokens", "")].kind == "embedding" and want[("lm_head", "")].kind == "head"
    assert want[("layers.0.mlp.shared_expert_gate", "")].kind == "router"
    assert ("mtp.layers.0.self_attn.o_proj", "") in want


def test_qwen_merged_gguf_tensors_split():
    """attn_qkv_gate (block-diagonal: rank 2 + 2), ssm_beta_alpha (one A) and the indexer's q_proj and k_proj (one
    module) give the modules of the checkpoint with the converter's scale (alpha / file rank)."""
    nm = names("qwen", QWEN)
    kh, vh, kd, vd = 2, 6, 4, 3
    qkv, v = 2 * kh * kd + vh * vd, vh * vd
    a1, a2, b1, b2 = rnd(2, 16), rnd(2, 16, seed=1), rnd(qkv, 2), rnd(v, 2)
    b = torch.zeros(qkv + v, 4)
    b[:qkv, :2], b[qkv:, 2:] = b1, b2
    a_ba, b_ba = rnd(2, 16, seed=2), rnd(2 * vh, 2)
    g = {"blk.1.attn_qkv_gate.weight": (torch.cat([a1, a2]), b), "blk.1.ssm_beta_alpha.weight": (a_ba, b_ba),
         "blk.3.indexer.q_proj.weight": (a1, rnd(8, 2, seed=3)), "blk.3.indexer.k_proj.weight": (a1, rnd(4, 2))}
    _, t = gguf_plan("qwen4exp", 4.0, g, nm, "qwen")
    qkv_t, z_t = t[("layers.1.linear_attn.in_proj_qkv", "")], t[("layers.1.linear_attn.in_proj_z", "")]
    assert qkv_t.rank == 2 and z_t.rank == 2 and qkv_t.scale == 1.0
    want = b1.clone()
    want[2 * kh * kd:] = want[2 * kh * kd:][torch.as_tensor(lora.head_order(kh, vd, vh // kh))]
    assert torch.equal(qkv_t.a, a1) and torch.equal(qkv_t.b, want)
    assert torch.equal(z_t.a, a2)
    beta, alpha = t[("layers.1.linear_attn.in_proj_b", "")], t[("layers.1.linear_attn.in_proj_a", "")]
    order = torch.as_tensor(lora.head_order(kh, 1, vh // kh))
    assert torch.equal(beta.b, b_ba[:vh][order]) and torch.equal(alpha.b, b_ba[vh:][order])
    idx = t[("layers.3.self_attn.indexer.index_qk_proj", "")]
    assert idx.rank == 2 and idx.b.shape == (12, 2) and torch.equal(idx.a, a1)


def test_minicpm5_gguf_copy_gives_peft_terms():
    """minicpm5_moe: the converter stores the query and gate rows of each head of q_proj as attn_q and attn_gate;
    llama: the converter permutes the rows of q_proj and k_proj (LlamaModel.permute)."""
    d, heads, kv, r = 4, 4, 2, 2
    q_a, q_b, k_a, k_b = rnd(r, 16), rnd(2 * heads * d, r), rnd(r, 16, seed=1), rnd(kv * d, r)
    nm = names("minicpm5", MINICPM5)
    _, want = peft_plan({"r": r, "lora_alpha": 2}, {"model.layers.2.self_attn.q_proj": (q_a, q_b),
                                                    "model.layers.2.self_attn.k_proj": (k_a, k_b)}, nm)
    per_head = q_b.reshape(heads, 2, d, r)
    g = {"blk.2.attn_q.weight": (q_a, per_head[:, 0].reshape(-1, r)),
         "blk.2.attn_gate.weight": (q_a, per_head[:, 1].reshape(-1, r)), "blk.2.attn_k.weight": (k_a, k_b)}
    _, got = gguf_plan("minicpm5_moe", 2.0, g, nm, "minicpm5")
    same(want, got)

    def permute(w: torch.Tensor, n: int) -> torch.Tensor:
        return w.reshape(n, 2, w.shape[0] // n // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)

    nm = names("llama", LLAMA)
    q_b = rnd(heads * d, r)
    _, want = peft_plan({"r": r, "lora_alpha": 2}, {"model.layers.0.self_attn.q_proj": (q_a, q_b),
                                                    "model.layers.0.self_attn.k_proj": (k_a, k_b)}, nm)
    g = {"blk.0.attn_q.weight": (q_a, permute(q_b, heads)), "blk.0.attn_k.weight": (k_a, permute(k_b, kv))}
    _, got = gguf_plan("llama", 2.0, g, nm, "llama")
    same(want, got)


def test_nano_names():
    """Mistral 5 Nano: the Hugging Face port's block names and the GGUF blocks reach the consolidated checkpoint's
    sublayers (pattern M-*EM-: blocks [M-] [*E] [M-], sublayers 0 1 | 2 3 | 4 5); the converter's update-major rows
    of wk, wv and w_beta of the "M" mixers are put back; in_proj_qkv holds wq, wk and wv."""
    nm = names("nemochonk", NANO)
    heads, updates, dq, dv, r = 2, 3, 4, 2, 2
    q, k, v = heads * dq, heads * updates * dq, heads * updates * dv
    qkv_a, qkv_b = rnd(r, 16), rnd(q + k + v, r)
    port = {"model.language_model.layers.2.self_attn.in_proj_qkv": (qkv_a, qkv_b),
            "model.language_model.layers.2.mlp.up_proj": (rnd(r, 16, seed=1), rnd(32, r)),
            "model.language_model.layers.1.mlp.fc1_latent_proj": (rnd(r, 16, seed=2), rnd(8, r)),
            "model.language_model.layers.1.self_attn.q_proj": (rnd(r, 16, seed=3), rnd(16, r, seed=3))}
    _, want = peft_plan({"r": r, "lora_alpha": 2}, port, nm)
    assert set(want) == {("layers.4.attention.wq", ""), ("layers.4.attention.wk", ""), ("layers.4.attention.wv", ""),
                         ("layers.5.ffn.ffn.w1", ""), ("layers.2.routed_expert_down_proj", ""),
                         ("layers.2.attention.wq", "")}
    native = {"layers.4.attention.wq": (qkv_a, qkv_b[:q]), "layers.4.attention.wk": (qkv_a, qkv_b[q:q + k]),
              "layers.4.attention.wv": (qkv_a, qkv_b[q + k:]), "layers.5.ffn.ffn.w1": port[
                  "model.language_model.layers.2.mlp.up_proj"], "layers.2.routed_expert_down_proj": port[
                  "model.language_model.layers.1.mlp.fc1_latent_proj"], "layers.2.attention.wq": port[
                  "model.language_model.layers.1.self_attn.q_proj"]}
    _, by_native = peft_plan({"r": r, "lora_alpha": 2}, native, nm)
    same(want, by_native)

    def updates_first(w: torch.Tensor) -> torch.Tensor:
        return w.reshape(heads, updates, -1, w.shape[1]).transpose(0, 1).reshape(w.shape)

    g = {"blk.2.attn_q.weight": (qkv_a, qkv_b[:q]), "blk.2.attn_k.weight": (qkv_a, updates_first(qkv_b[q:q + k])),
         "blk.2.attn_v.weight": (qkv_a, updates_first(qkv_b[q + k:])), "blk.2.ffn_up.weight": native[
             "layers.5.ffn.ffn.w1"], "blk.1.ffn_latent_down.weight": native["layers.2.routed_expert_down_proj"],
         "blk.1.attn_q.weight": native["layers.2.attention.wq"]}
    _, got = gguf_plan("nemochonk", 2.0, g, nm, "nemochonk")
    same(want, got)


def test_inkling_names():
    nm = names("inkling2", INKLING)
    r, e = 2, 4
    a_gu, b_gu = rnd(e * r, 16), rnd(16, r * e)
    port = {"model.language_model.layers.3.self_attn.q_proj.linear": (rnd(r, 16), rnd(24, r)),
            "model.language_model.layers.3.self_attn.o_proj.gate_proj": (rnd(r, 16, seed=1), rnd(24, r, seed=1)),
            "model.language_model.layers.3.mlp.experts.base_layer": (a_gu, b_gu)}
    _, want = peft_plan({"r": r, "lora_alpha": 2}, port, nm)
    assert set(want) == {("layers.3.attn.wq_du", ""), ("layers.3.attn.gate_attn", ""), ("layers.3.mlp.experts", "gate"),
                         ("layers.3.mlp.experts", "up")}
    a3 = a_gu.reshape(e, r, 16)
    b3 = b_gu.reshape(16, r, e).permute(2, 0, 1)
    g = {"blk.3.attn_q.weight": port["model.language_model.layers.3.self_attn.q_proj.linear"],
         "blk.3.attn_gate.weight": port["model.language_model.layers.3.self_attn.o_proj.gate_proj"],
         "blk.3.ffn_gate_up_exps.weight": (a3, b3)}
    _, got = gguf_plan("inkling2_loop", 2.0, g, nm, "inkling2")
    same(want, got)


def test_gguf_refusals():
    nm = names("qwen", QWEN)
    ok = {"blk.0.attn_q.weight.lora_a": ((2, 16), "F16"), "blk.0.attn_q.weight.lora_b": ((24, 2), "F16")}
    meta = {"general.type": "adapter", "adapter.type": "lora", "general.architecture": "qwen35"}
    archs = families.named("qwen").gguf_architectures
    assert lora.plan_gguf(meta, ok, nm, archs).items[0].scale == 1.0
    cases = [({**meta, "general.type": "model"}, ok, "not an adapter"),
             ({**meta, "adapter.type": "ia3"}, ok, "'ia3'"),
             ({**meta, "general.architecture": "llama"}, ok, "'llama'"),
             (meta, {**ok, "blk.0.attn_norm.weight": ((16,), "F32")}, "attn_norm.weight is not a LoRA tensor"),
             (meta, {"blk.0.attn_q.weight.lora_a": ((2, 16), "F16")}, "only one tensor"),
             (meta, {k: (s, "Q4_K") for k, (s, _) in ok.items()}, "type Q4_K"),
             (meta, {"blk.0.attn_q.weight.lora_a": ((2, 16), "F16"), "blk.0.attn_q.weight.lora_b": ((24, 3), "F16")},
              "do not make a LoRA pair"),
             (meta, {"blk.0.attn_q_norm.weight.lora_a": ((2, 16), "F16"),
                     "blk.0.attn_q_norm.weight.lora_b": ((4, 2), "F16")}, "blk.0.attn_q_norm.weight.lora_a")]
    for m, tensors, words in cases:
        with pytest.raises(lora.AdapterRefused, match=words):
            lora.plan_gguf(m, tensors, nm, archs)


def test_gguf_rank_one_lora_a_padded_to_four_dims():
    pairs = lora.gguf_pairs({"blk.0.attn_q.weight.lora_a": ((16,), "F16"), "blk.0.attn_q.weight.lora_b": ((24, 1),
                                                                                                          "F16")})
    assert pairs[0].a_shape == (1, 16)


def gguf_value(v):
    if isinstance(v, str):
        b = v.encode()
        return struct.pack("<IQ", 8, len(b)) + b
    if isinstance(v, float):
        return struct.pack("<If", 6, v)
    return struct.pack("<II", 4, v)


def write_gguf(path: Path, meta: dict, tensors: dict[str, np.ndarray]) -> None:
    """A GGUF v3 file of F32 tensors (PyTorch shapes; dims written fastest first)."""
    def s(x: str) -> bytes:
        return struct.pack("<Q", len(x.encode())) + x.encode()

    head = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(meta))
    for k, v in meta.items():
        head += s(k) + gguf_value(v)
    offset, body = 0, b""
    for name, arr in tensors.items():
        dims = tuple(reversed(arr.shape))
        head += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        head += struct.pack("<IQ", GGUF_IDS["F32"], offset)
        raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        body += raw + b"\0" * (-len(raw) % 32)
        offset += -(-len(raw) // 32) * 32
    head += b"\0" * (-len(head) % 32)
    path.write_bytes(head + body)


def test_read_files(tmp_path):
    """read() on a PEFT folder and on a GGUF file of the same adapter; a folder with only adapter_model.bin is
    refused."""
    family = families.named("qwen")
    q_a, q_b, o_a, o_b = rnd(4, 16), rnd(24, 4), rnd(4, 24), rnd(16, 4)
    peft = tmp_path / "peft"
    peft.mkdir()
    (peft / lora.CONFIG).write_text(json.dumps({"r": 4, "lora_alpha": 8, "peft_type": "LORA",
                                                "base_model_name_or_path": "org/base"}))
    save_file({"base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight": q_a,
               "base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight": q_b,
               "base_model.model.model.layers.3.self_attn.o_proj.lora_A.weight": o_a,
               "base_model.model.model.layers.3.self_attn.o_proj.lora_B.weight": o_b}, str(peft / lora.WEIGHTS))
    g = tmp_path / "copy.gguf"
    write_gguf(g, {"general.architecture": "qwen4exp", "general.type": "adapter", "adapter.type": "lora",
                   "adapter.lora.alpha": 8.0},
               {"blk.3.attn_q.weight.lora_a": q_a.numpy(), "blk.3.attn_q.weight.lora_b": q_b.numpy(),
                "blk.3.attn_output.weight.lora_a": o_a.numpy(), "blk.3.attn_output.weight.lora_b": o_b.numpy()})
    x, y = lora.read(peft, family, QWEN, name="tone"), lora.read(g, family, QWEN)
    assert (x.name, x.format, x.base, y.name, y.format) == ("tone", "peft", "org/base", "copy", "gguf")
    same({(t.module, t.part): t for t in x.terms}, {(t.module, t.part): t for t in y.terms})
    assert len(x.sha256) == 64 and x.nbytes() == 2 * (4 * 16 + 24 * 4 + 4 * 24 + 16 * 4)
    pickled = tmp_path / "old"
    pickled.mkdir()
    (pickled / lora.CONFIG).write_text("{}")
    (pickled / lora.PICKLE).write_bytes(b"\x80")
    with pytest.raises(lora.AdapterRefused, match="pickle"):
        lora.read(pickled, family, QWEN)
    (peft / lora.CONFIG).write_text(json.dumps({"r": 4, "lora_alpha": 8, "alora_invocation_tokens": [7, 8]}))
    assert lora.read(peft, family, QWEN).invocation == (7, 8)
    with pytest.raises(lora.AdapterRefused, match="do not run with"):
        lora.read(peft, type("NoLora", (families.Family,), {"name": "none", "title": ""})(), LLAMA)


def test_read_whole_module_copies_and_the_base_rows(tmp_path):
    """read() of a PEFT folder with modules_to_save gives the copies' FP32 values; gpu_bytes counts them whole;
    lora_runtime.base_reader reads the rows of a dense base weight (by its name or under the text prefix) and gives
    None for a module that the checkpoint does not hold."""
    from seventy import lora_runtime

    family = families.named("qwen")
    head, q_a, q_b = rnd(40, 16), rnd(4, 16), rnd(24, 4)
    peft = tmp_path / "peft"
    peft.mkdir()
    (peft / lora.CONFIG).write_text(json.dumps({"r": 4, "lora_alpha": 8, "modules_to_save": ["lm_head"]}))
    save_file({"base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight": q_a,
               "base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight": q_b,
               "base_model.model.lm_head.weight": head.bfloat16()}, str(peft / lora.WEIGHTS))
    x = lora.read(peft, family, QWEN)
    assert [(c.module, c.kind, c.bias) for c in x.saved] == [("lm_head", "head", None)]
    assert torch.equal(x.saved[0].weight, head.bfloat16())
    assert lora.gpu_bytes(peft, family, QWEN) == 2 * (4 * 16 + 24 * 4) + 2 * 40 * 16
    model = tmp_path / "model"
    model.mkdir()
    emb = rnd(40, 16).bfloat16()
    save_file({"model.embed_tokens.weight": emb, "lm_head.weight": head.bfloat16()}, str(model / "model.safetensors"))
    read = lora_runtime.base_reader(str(model), "model.")
    assert torch.equal(read("embed_tokens", 2, 5), emb[2:5].float())
    assert torch.equal(read("lm_head", 0, 40), head.bfloat16().float())
    assert read("model.layers.0.self_attn.q_proj", 0, 4) is None
    assert lora_runtime.base_reader(str(tmp_path / "none"), "model.") is None
    tok = tmp_path / "tok"
    tok.mkdir()
    (tok / lora.CONFIG).write_text(json.dumps({"r": 4, "lora_alpha": 8, "trainable_token_indices": [3, 7]}))
    rows = rnd(2, 16)
    save_file({"base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight": q_a,
               "base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight": q_b,
               "base_model.model.model.embed_tokens.token_adapter.trainable_tokens_delta": rows},
              str(tok / lora.WEIGHTS))
    y = lora.read(tok, family, {**QWEN, "text_config": {**QWEN["text_config"], "tie_word_embeddings": True}})
    assert [(c.module, c.kind, c.rows.tolist()) for c in y.saved] == [("embed_tokens", "embedding", [3, 7]),
                                                                       ("lm_head", "head", [3, 7])]
    assert torch.equal(y.saved[0].weight, rows)


def _runtime_bytes(adapter: lora.Adapter) -> int:
    """The GPU bytes that LoraRuntime.add counts for adapter on one GPU whose Linears hold each module of its linear
    Terms whole."""
    from seventy import lora_host, lora_runtime

    rt = object.__new__(lora_runtime.LoraRuntime)
    sites = [SimpleNamespace(index=i, linear=SimpleNamespace(row_map=[(t.module, 0, t.b.shape[0], 0)],
                                                             module_rows={t.module: t.b.shape[0]}))
             for i, t in enumerate(adapter.terms)]
    rt.layout = SimpleNamespace(sites=sites, fit=lambda parts: False)
    rt.prefix, rt.device, rt.adapters, rt.site_groups = "", torch.device("cpu"), {}, {}
    rt.copy_names, rt.expert_tables, rt._unions = [], {}, {}
    rt.host = lora_host.HostExperts(rt)
    return rt.add(adapter).nbytes


def test_planner_bytes_follow_the_runtime_layout(tmp_path):
    """lora.gpu_bytes (the planner) gives the bytes that the runtime places for every layout of a module: one pair,
    two pairs of one module with one A (a converted adapter: one A in GPU memory) or with two A (block-diagonal B),
    and a merged pair that the reader splits (the zero ranks of each part dropped)."""
    meta = {"general.type": "adapter", "adapter.type": "lora", "adapter.lora.alpha": 4.0}
    d, heads, r = 4, 4, 4
    q_a, g_a, k_a, k_b = rnd(r, 16), rnd(r, 16, seed=1), rnd(r, 16, seed=2), rnd(2 * d, r)
    q_b, g_b = rnd(heads * d, r, seed=3), rnd(heads * d, r, seed=4)
    for a_gate in (q_a, g_a):
        f = tmp_path / f"cpm5-{len(list(tmp_path.iterdir()))}.gguf"
        write_gguf(f, meta | {"general.architecture": "minicpm5_moe"},
                   {"blk.2.attn_q.weight.lora_a": q_a.numpy(), "blk.2.attn_q.weight.lora_b": q_b.numpy(),
                    "blk.2.attn_gate.weight.lora_a": a_gate.numpy(), "blk.2.attn_gate.weight.lora_b": g_b.numpy(),
                    "blk.2.attn_k.weight.lora_a": k_a.numpy(), "blk.2.attn_k.weight.lora_b": k_b.numpy()})
        family = families.named("minicpm5")
        assert lora.gpu_bytes(f, family, MINICPM5) == _runtime_bytes(lora.read(f, family, MINICPM5)), a_gate is q_a
    kh, vh, kd, vd = 2, 6, 4, 3
    qkv, v = 2 * kh * kd + vh * vd, vh * vd
    b = torch.zeros(qkv + v, 4)
    b[:qkv, :2], b[qkv:, 2:] = rnd(qkv, 2), rnd(v, 2)
    f = tmp_path / "qwen.gguf"
    write_gguf(f, meta | {"general.architecture": "qwen4exp"},
               {"blk.1.attn_qkv_gate.weight.lora_a": torch.cat([q_a[:2], g_a[:2]]).numpy(),
                "blk.1.attn_qkv_gate.weight.lora_b": b.numpy(),
                "blk.1.ssm_beta_alpha.weight.lora_a": k_a[:2].numpy(),
                "blk.1.ssm_beta_alpha.weight.lora_b": rnd(2 * vh, 2).numpy()})
    family = families.named("qwen")
    assert lora.gpu_bytes(f, family, QWEN) == _runtime_bytes(lora.read(f, family, QWEN))


def test_reference_forward_and_shapes():
    w = rnd(24, 16)
    t1 = lora.Term("layers.0.self_attn.q_proj", "linear", "", rnd(4, 16), rnd(24, 4), 2.0)
    t2 = lora.Term("layers.0.self_attn.q_proj", "linear", "", rnd(2, 16, seed=1), rnd(24, 2, seed=1), 0.5)
    x = rnd(5, 16, seed=2)
    y = lora.reference_forward(x, w, [t1, t2], [1.0, 0.25])
    assert torch.allclose(y, x @ lora.merged_weight(w, [t1, t2], [1.0, 0.25]).T, atol=1e-4)
    emb = lora.Term("embed_tokens", "embedding", "", rnd(3, 50), rnd(16, 3), 1.5)
    assert emb.delta().shape == (50, 16)
    lora.check_shapes([t1, emb], {"layers.0.self_attn.q_proj": (24, 16), "embed_tokens": (50, 16)}.get)
    with pytest.raises(lora.AdapterRefused, match="another model"):
        lora.check_shapes([t1], {"layers.0.self_attn.q_proj": (24, 32)}.get)
    with pytest.raises(lora.AdapterRefused, match="does not have"):
        lora.check_shapes([t1], {}.get)


PAIRS = os.environ.get("SEVENTY_TEST_LORA_PAIRS")


@pytest.mark.skipif(not PAIRS, reason="SEVENTY_TEST_LORA_PAIRS is not set (folders of real PEFT + GGUF adapter pairs)")
def test_real_peft_and_gguf_copies_match():
    from seventy.gguf import GGUFFile

    folders = sorted(p for p in Path(PAIRS).iterdir() if (p / lora.CONFIG).is_file())
    assert folders
    for folder in folders:
        cfg = folder / "config.json"
        raw = json.loads(cfg.read_text()) if cfg.is_file() else {"params": json.loads(
            (folder / "params.json").read_text())}
        family = families.for_raw(raw) if cfg.is_file() else families.named("nemochonk")
        x = lora.read(folder, family, raw)
        gguf_file = next(folder.glob("*.gguf"))
        y = lora.read(gguf_file, family, raw)
        kinds = {t.type for t in GGUFFile(gguf_file, tokenizer=False).tensors.values()}
        rounding = {"F16": torch.float16, "BF16": torch.bfloat16}.get(next(iter(kinds)), torch.float32)
        tx, ty = {(t.module, t.part): t for t in x.terms}, {(t.module, t.part): t for t in y.terms}
        assert set(tx) == set(ty), folder.name
        for key, t in tx.items():
            u = ty[key]
            if t.a.shape == u.a.shape and math.isclose(t.scale, u.scale):
                assert torch.equal(t.a.to(rounding).float(), u.a), (folder.name, key)
                assert torch.equal(t.b.to(rounding).float(), u.b), (folder.name, key)
            else:
                x = torch.randn(*t.a.shape[:-2], 4, t.a.shape[-1], generator=torch.Generator().manual_seed(0),
                                dtype=torch.float64)
                want = (x @ t.a.double().transpose(-1, -2)) @ t.b.double().transpose(-1, -2) * t.scale
                got = (x @ u.a.double().transpose(-1, -2)) @ u.b.double().transpose(-1, -2) * u.scale
                assert float((want - got).norm() / want.norm()) < 1e-2, (folder.name, key)


def test_kernel_tables_follow_the_header():
    """The LoRA part record of the kernels (seventy.ops.kernels LORA_PART_DTYPE) has the fields of the C typedef
    SeventyLoraPart of csrc/seventy.h in their order, at C's offsets (8-byte pointers, 4-byte numbers): 40 bytes."""
    import re

    from seventy.ops import kernels

    header = (Path(__file__).resolve().parents[1] / "csrc" / "seventy.h").read_text()
    body = re.search(r"typedef struct SeventyLoraPart {(.*?)}", header, re.S).group(1)
    decls = re.findall(r"([^;{}]+?)(\w+);", body)
    assert [name for _, name in decls] == list(kernels.LORA_PART_DTYPE.names)
    offset = 0
    for ctype, name in decls:
        assert kernels.LORA_PART_DTYPE.fields[name][1] == offset, name
        offset += 8 if "*" in ctype else 4
    assert offset == kernels.LORA_PART_DTYPE.itemsize == 40


def test_gemm_lora_table_follows_the_header():
    """kernels.LoraGemm has the fields of the C typedef SeventyLoraGemm of csrc/seventy.h in their order: 14 pointers
    and 8-byte numbers, then 4 int32 (128 bytes)."""
    import ctypes
    import re

    from seventy.ops import kernels

    header = (Path(__file__).resolve().parents[1] / "csrc" / "seventy.h").read_text()
    body = re.search(r"typedef struct SeventyLoraGemm {(.*?)}", header, re.S).group(1)
    assert re.findall(r"(\w+);", body) == [f[0] for f in kernels.LoraGemm._fields_]
    assert ctypes.sizeof(kernels.LoraGemm) == 128
    assert kernels.LoraGemm.n_steps.offset == 112


def test_gemm_launches_take_lora_terms_where_the_kernels_do(monkeypatch):
    """nvfp4_lora_fits: up to 64 rows and k of at least 512 (the kernels of nvfp4_gemm for those rows), also in the
    row-invariant mode with PROMPT_DEFAULT (--exact-drafts), whose products with k below 512 take the default kernels
    in launches of 8 rows; in the row-invariant mode without it (--repeatable) any k (nvfp4_gemm_rows)."""
    from seventy.ops import kernels

    w512, w448 = SimpleNamespace(k=512), SimpleNamespace(k=448)
    for invariant, prompt_default in ((False, False), (True, True), (True, False)):
        monkeypatch.setattr(kernels, "ROW_INVARIANT", invariant)
        monkeypatch.setattr(kernels, "PROMPT_DEFAULT", prompt_default)
        assert kernels.nvfp4_lora_fits(w512, 1) and kernels.nvfp4_lora_fits(w512, 64)
        assert not kernels.nvfp4_lora_fits(w512, 65) and not kernels.nvfp4_lora_fits(w512, 0)
        assert kernels.nvfp4_lora_fits(w448, 8) == (invariant and not prompt_default)


def test_slot_blocks_and_step_tables_follow_mixes_and_sources():
    """Two Linears (a fused q/k/v and an o_proj) and two adapters: a slot block gives each Linear's region the parts of
    each adapter in stack order, then source order, with consecutive u columns and the weighted scales, and heads
    (parts, rank groups); the FP64 model of the tables (lora_mix.reference) adds each row's own mix's terms at each
    source's columns. The step table holds the rows of each slot in row order, slots in order."""
    from seventy import lora_mix

    qkv = [("model.layers.0.self_attn.q_proj", 0, 24, 0), ("model.layers.0.self_attn.k_proj", 0, 8, 24),
           ("model.layers.0.self_attn.v_proj", 0, 8, 32)]
    o = [("model.layers.0.self_attn.o_proj", 0, 16, 0)]

    def term(module, r, n, k, seed):
        return lora.Term(f"layers.0.self_attn.{module}", "linear", "", rnd(r, k, seed=seed), rnd(n, r, seed=seed + 1),
                         0.5 * seed)

    adapters = {"A": {t.module: t for t in (term("q_proj", 4, 24, 16, 1), term("v_proj", 3, 8, 16, 3),
                                            term("o_proj", 2, 16, 12, 7))},
                "B": {t.module: t for t in (term("k_proj", 5, 8, 16, 5),)}}
    layout = lora_mix.SlotLayout([SimpleNamespace(row_map=qkv), SimpleNamespace(row_map=o)])
    assert [(s.index, s.offset, s.capacity) for s in layout.sites] == [(0, 0, 24), (1, 24, 8)] and layout.stride == 32
    by_site = {k: {s.index: lora_mix.linear_parts(s.linear, v, "model.", "cpu") for s in layout.sites}
               for k, v in adapters.items()}
    mixes = {0: [("A", 1.0)], 1: [("A", 0.5), ("B", 2.0)], 2: [("B", 1.0)]}
    blocks = {s: layout.block([(by_site[k], w) for k, w in m]) for s, m in mixes.items()}
    parts, heads, widest = blocks[1]
    assert widest == 12 and heads.tolist() == [[3, 3], [1, 1]]
    assert parts["u_col"][:3].tolist() == [0, 4, 7] and parts["u_col"][24] == 0
    assert parts["scale"][:3].tolist() == [0.25, 0.75, 5.0] and parts["scale"][24] == 1.75
    assert parts["y_col"][:3].tolist() == [0, 32, 24] and parts["rank"][3:24].tolist() == [0] * 21
    all_parts = np.concatenate([blocks[s][0] for s in range(3)])
    all_heads = np.concatenate([blocks[s][1] for s in range(3)])
    row_slots = [1, -1, 0, 1, 2, 0, -1]
    entries, rows = lora_mix.step_entries(row_slots, 4)
    assert entries.tolist() == [[0, 0, 2, 0], [1, 2, 4, 0], [2, 4, 5, 0], [0, 0, 0, 0]]
    assert rows[:5].tolist() == [2, 5, 0, 3, 4]
    x1, x2 = rnd(7, 16, seed=9).half(), rnd(7, 12, seed=11).half()
    y1, y2 = rnd(7, 40, seed=10).half(), rnd(7, 16, seed=12)
    tensors = {}
    for ps_by in by_site.values():
        for ps in ps_by.values():
            for p in ps:
                tensors[p.a.data_ptr()], tensors[p.b_rows.data_ptr()] = p.a, p.b_rows
    got1 = lora_mix.reference(x1, y1, all_parts, all_heads, layout.sites[0], 2, 32, entries, rows, tensors)
    got2 = lora_mix.reference(x2, y2, all_parts, all_heads, layout.sites[1], 2, 32, entries, rows, tensors)
    offsets = {"q_proj": 0, "k_proj": 24, "v_proj": 32, "o_proj": 0}
    for r, m in enumerate(row_slots):
        want1, want2 = y1[r].double().clone(), y2[r].double().clone()
        for key, w in mixes.get(m, []):
            for name, tm in adapters[key].items():
                short = name.rsplit(".", 1)[1]
                x, want = (x2, want2) if short == "o_proj" else (x1, want1)
                o0 = offsets[short]
                a16, b16 = tm.a.half().double(), tm.b.half().double()
                want[o0:o0 + tm.b.shape[0]] += w * tm.scale * ((x[r].double() @ a16.T) @ b16.T)
        assert torch.allclose(got1[r], want1, atol=1e-9), r
        assert torch.allclose(got2[r], want2, atol=1e-9), r
    with pytest.raises(ValueError, match="at most 8 adapters"):
        layout.block([(by_site["A"], 1.0)] * 9)
    with pytest.raises(ValueError, match="at most 2 fit"):
        lora_mix.step_entries([0, 1, 2], 2)


def test_linear_parts_follow_tensor_parallel_shards():
    """Column-parallel shards take the B rows of their row ranges; row-parallel shards take A's input columns, and
    their partial products add up to the whole product (the all-reduce of the base output sums them)."""
    from seventy import lora_mix

    t = lora.Term("layers.1.mlp.down_proj", "linear", "", rnd(4, 32), rnd(16, 4, seed=1), 2.0)
    terms = {t.module: t}
    rows = lora_mix.linear_parts(SimpleNamespace(row_map=[("layers.1.mlp.down_proj", 8, 16, 0)]), terms, "",
                                 "cpu")[0]
    assert torch.equal(rows.b_rows[:, :4].float(), t.b[8:16].half().float()) and rows.n == 8
    x = rnd(3, 32, seed=2)
    whole = (x.double() @ t.a.half().double().T) @ t.b.half().double().T
    halves = 0
    for c0, c1 in ((0, 16), (16, 32)):
        lin = SimpleNamespace(row_map=[("layers.1.mlp.down_proj", 0, 16, 0)], cols=(c0, c1))
        p = lora_mix.linear_parts(lin, terms, "", "cpu")[0]
        halves = halves + (x[:, c0:c1].double() @ p.a.double().T) @ p.b_rows[:, :4].double().T
    assert torch.allclose(halves, whole, atol=1e-9)


def test_linear_parts_refuse_an_adapter_for_another_model():
    """B rows other than the module's whole weight (Linear.module_rows), also on a shard, or an A narrower than the
    Linear's input columns refuse the adapter (no kernel reads past its tensors)."""
    from seventy import lora_mix

    t = lora.Term("layers.1.mlp.down_proj", "linear", "", rnd(4, 32), rnd(16, 4, seed=1), 2.0)
    terms = {t.module: t}
    fits = SimpleNamespace(row_map=[("layers.1.mlp.down_proj", 8, 16, 0)], module_rows={"layers.1.mlp.down_proj": 16})
    assert lora_mix.linear_parts(fits, terms, "", "cpu")[0].n == 8
    for lin in (SimpleNamespace(row_map=[("layers.1.mlp.down_proj", 0, 12, 0)],
                                module_rows={"layers.1.mlp.down_proj": 24}),
                SimpleNamespace(row_map=[("layers.1.mlp.down_proj", 16, 24, 0)]),
                SimpleNamespace(row_map=[("layers.1.mlp.down_proj", 0, 16, 0)], cols=(32, 64))):
        with pytest.raises(lora.AdapterRefused, match="for another model"):
            lora_mix.linear_parts(lin, terms, "", "cpu")


def test_linears_that_split_a_module_share_its_a():
    """Two Linears that take rows of one module hold one A (the adapter's GPU bytes are the planner's), each with its
    own B rows."""
    from seventy import lora_mix

    t = lora.Term("layers.1.self_attn.q_proj", "linear", "", rnd(4, 16), rnd(24, 4, seed=1), 1.0)
    shared = {}
    halves = [lora_mix.linear_parts(SimpleNamespace(row_map=[(t.module, r0, r1, 0)], module_rows={t.module: 24}),
                                    {t.module: t}, "", "cpu", shared)[0] for r0, r1 in ((0, 12), (12, 24))]
    assert halves[0].a is halves[1].a and len(shared) == 1
    assert torch.equal(halves[1].b_rows[:, :4].float(), t.b[12:24].half().float())


def test_prefix_cache_key_folds_the_adapter_stack():
    """Requests without adapters keep their keys; an adapter stack changes the first key token; the same stack gives
    the same key, another order or weight another key."""
    from seventy import lora_mix
    from seventy.engine.sampling import SamplingParams
    from seventy.engine.scheduler import Request, salt_tag

    def key(salt="", stack=()):
        r = Request("r", [11, 12, 13], SamplingParams(cache_salt=salt, lora_key=lora_mix.stack_key(list(stack))))
        return r.key_tokens

    assert key() == [11, 12, 13]
    assert key("s") == [salt_tag("s", 11), 12, 13]
    one = key(stack=[("aa", 1.0)])
    assert one[0] < 0 and one[1:] == [12, 13] and one == key(stack=[("aa", 1.0)])
    assert len({key(stack=[("aa", 1.0), ("bb", 0.5)])[0], key(stack=[("bb", 0.5), ("aa", 1.0)])[0],
                key(stack=[("aa", 1.0), ("bb", 0.25)])[0], one[0], key("s", [("aa", 1.0)])[0]}) == 5
    assert lora_mix.stack_key([]) == ""


def test_prompt_snapshots_keep_the_adapter_stack_in_their_keys():
    """The prompt snapshot of a request with adapters (its key from Request.key_range) holds states that the adapters
    made: a request without them, or with other adapters, computes the prompt again, and the same stack computes one
    token."""
    from seventy.engine.sampling import SamplingParams
    from seventy.engine.scheduler import Request, Scheduler
    from test_scheduler import run_to_end

    s = Scheduler(num_blocks=800, block_size=16, num_slots=10, max_model_len=8192, prefill_budget=4096,
                  cache_entries=8)
    prompt = list(range(1000, 1900))

    def computed(rid: str, lora_key: str) -> int:
        r = Request(rid, list(prompt), SamplingParams(max_tokens=1, lora_key=lora_key))
        s.add(r)
        s.schedule()
        hit = r.computed
        run_to_end(s, r)
        return hit

    assert computed("a", "x:1.0") == 0
    assert computed("base", "") == 0
    assert computed("other", "y:1.0") == 0
    assert computed("again", "x:1.0") == 899


def test_linear_parts_follow_tiled_columns_and_find_linears():
    """A GGUF Gated DeltaNet output projection with tile-major input columns (Linear.tiled) takes A's columns in that
    order, as the loop adapters do; find_linears reaches Linears through attributes and lists once each."""
    from seventy import lora_mix
    from seventy.model.layers import Linear
    from seventy.model.loop import tiled_columns

    t = lora.Term("layers.0.linear_attn.out_proj", "linear", "", rnd(2, 24), rnd(8, 2, seed=1), 1.0)
    lin = SimpleNamespace(row_map=[("layers.0.linear_attn.out_proj", 0, 8, 0)], tiled=(3, 2, 4))
    p = lora_mix.linear_parts(lin, {t.module: t}, "", "cpu")[0]
    assert torch.equal(p.a.float(), t.a[:, tiled_columns(3, 2, 4)].half().float())
    a, b = object.__new__(Linear), object.__new__(Linear)
    node = type("Node", (), {"__module__": "seventy.model.test"})
    holder, layer, mixer = node(), node(), node()
    mixer.in_proj, mixer.again, mixer.scale = a, a, rnd(3)
    layer.mixer = mixer
    holder.layers = [layer, {"mlp": b}]
    assert lora_mix.find_linears(holder) == [a, b]


def test_lora_sites_outside_linear_are_found_and_take_terms():
    """A product that does not run through Linear (layers.LoraSite: Mistral 5 Nano's projections and latent MoE) has
    Linear's row_map, module_rows and cols; find_linears takes it, and walks into one without rows (a Projection in
    its Linear form) to the Linear inside. The runtime launches nothing on a site that no loaded adapter has terms on,
    and refuses routed-expert terms that no expert site takes, naming the term."""
    from seventy import lora_mix, lora_runtime
    from seventy.model.layers import Linear, LoraSite, Source

    ckpt = SimpleNamespace(out_rows={"layers.0.attention.wq": 8, "layers.0.attention.wk": 4}.__getitem__)
    site = LoraSite(ckpt, [Source("layers.0.attention.wq", ((2, 6),)), Source("layers.0.attention.wk")], cols=(0, 16))
    assert site.row_map == [("layers.0.attention.wq", 2, 6, 0), ("layers.0.attention.wk", 0, 4, 4)]
    assert site.module_rows == {"layers.0.attention.wq": 8, "layers.0.attention.wk": 4} and site.cols == (0, 16)
    t = lora.Term("layers.0.attention.wk", "linear", "", rnd(2, 32), rnd(4, 2, seed=1), 1.0)
    (part,) = lora_mix.linear_parts(site, {t.module: t}, "", "cpu")
    assert (part.y_col, part.n) == (4, 4) and torch.equal(part.a.float(), t.a[:, :16].half().float())
    inner, empty = object.__new__(Linear), LoraSite()
    empty.linear = inner
    node = type("Node", (), {"__module__": "seventy.model.test"})
    holder = node()
    holder.layers = [{"mixer": site}, empty]
    assert lora_mix.find_linears(holder) == [site, inner]
    rt = object.__new__(lora_runtime.LoraRuntime)
    rt.layout, rt.site_groups, rt.step, rt.prefix, rt.adapters = lora_mix.SlotLayout([site]), {}, None, "", {}
    rt.expert_sites, rt.device = {}, torch.device("cpu")
    assert not rt.takes(site) and not rt.takes(empty)
    rt.site_groups[0] = 1
    assert rt.takes(site)
    expert = lora.Term("layers.0.experts", "experts", "w1", rnd(4, 2, 16), rnd(4, 8, 2, seed=2), 1.0)
    adapter = lora.Adapter("zh", Path("zh"), "peft", "", [expert], "0")
    with pytest.raises(lora.AdapterRefused, match="layers.0.experts.w1: no projection of this model takes"):
        rt.add(adapter)


class _Experts:
    """A MoE layer as the LoRA runtime sees it (lora_experts and the rank's experts e0 .. e1 - 1), whatever format its
    experts have; cpu: the CPU store of --expert-compute cpu."""

    def __init__(self, prefix: str, e0: int, e1: int, gate: bool = True, cpu=None):
        self.prefix, self.e0, self.e1, self.top_k, self.cpu = prefix, e0, e1, 2, cpu
        self.gate = gate

    def lora_experts(self):
        if self.gate:
            return {"module": f"{self.prefix}.experts", "gate_up": [("gate", 16, 0, 8), ("up", 16, 8, 8)],
                    "down": [("down", 8, 0, 16)]}
        return {"module": f"{self.prefix}.experts", "gate_up": [("w1", 16, 0, 8)], "down": [("w2", 8, 0, 16)]}


def test_expert_sites_follow_the_layer_geometry():
    """Every MoE layer class gives its routed experts' geometry (lora_experts), so the runtime places expert terms of
    any format: find_moes finds the layers below the model, gate and up go on the two halves of the gate/up product
    (a layer without a gate has its one part there), the rank's experts e0 .. e1 - 1 take their slices of A and B,
    and B rows are padded to a multiple of 4 ranks. Terms of another shape are refused with both shapes; a layer whose
    CPU computes the experts takes them too (seventy.lora_host keeps host copies for its CPU store)."""
    from seventy import lora_runtime

    node = type("Node", (), {"__module__": "seventy.model.test"})
    holder = node()
    qwen, nano = _Experts("model.layers.0.mlp", 1, 3), _Experts("model.layers.1", 0, 4, gate=False)
    holder.layers = [{"mlp": qwen}, {"mlp": nano}]
    assert lora_runtime.find_moes(holder) == [qwen, nano]
    gate_up, down = lora_runtime.expert_sites(qwen, "model.")
    assert gate_up.module == "layers.0.mlp.experts" and gate_up.row_map == [(gate_up.module, "gate"),
                                                                              (gate_up.module, "up")]
    terms = {(gate_up.module, p): lora.Term(gate_up.module, "experts", p, rnd(4, 3, k, seed=i), rnd(4, n, 3, seed=i),
                                            0.5)
             for i, (p, k, n) in enumerate((("gate", 16, 8), ("up", 16, 8), ("down", 8, 16)))}
    gate, up = lora_runtime.expert_parts(gate_up, terms, "cpu")
    assert (gate.y_col, gate.n, up.y_col, up.n, gate.rank) == (0, 8, 8, 8, 3)
    assert torch.equal(gate.a.float(), terms[(gate_up.module, "gate")].a[1:3].half().float())
    assert gate.b_rows.shape == (2, 8, 4) and torch.equal(gate.b_rows[:, :, 3], torch.zeros(2, 8, dtype=torch.half))
    assert torch.equal(up.b_rows[1, :, :3].float(), terms[(gate_up.module, "up")].b[2].half().float())
    (d,) = lora_runtime.expert_parts(down, terms, "cpu")
    assert (d.y_col, d.n) == (0, 16)
    (w1,) = [s.row_map for s in lora_runtime.expert_sites(nano, "model.")][:1]
    assert w1 == [("layers.1.experts", "w1")]
    bad = {(gate_up.module, "gate"): lora.Term(gate_up.module, "experts", "gate", rnd(4, 3, 12), rnd(4, 8, 3), 1.0)}
    with pytest.raises(lora.AdapterRefused, match=r"layers.0.mlp.experts.gate: expert terms of shape \(4, 3, 12\)"):
        lora_runtime.expert_parts(gate_up, bad, "cpu")
    hosted = lora_runtime.expert_sites(_Experts("model.layers.0.mlp", 0, 4, cpu=object()), "model.")[0]
    assert [p.y_col for p in lora_runtime.expert_parts(hosted, terms, "cpu")] == [0, 8]


def test_runtime_places_expert_terms_and_reports_them_per_layer():
    """The runtime holds an expert site per product of each layer, places an adapter's expert terms there, and
    expert_terms(layer) holds only while a step runs and only for layers with terms (the paths that split a fused
    launch decide on it, also in a CUDA graph capture); expert_addend gives no addend where no term is (the plain
    launch runs)."""
    from seventy import lora_runtime

    node = type("Node", (), {"__module__": "seventy.model.test"})
    holder = node()
    with_terms, without = _Experts("layers.0.mlp", 0, 4), _Experts("layers.1.mlp", 0, 4)
    holder.layers = [with_terms, without]
    rt = lora_runtime.LoraRuntime(holder, "", 64, "cpu")
    module = "layers.0.mlp.experts"
    terms = [lora.Term(module, "experts", p, rnd(4, 2, k, seed=i), rnd(4, n, 2, seed=i), 1.0)
             for i, (p, k, n) in enumerate((("gate", 16, 8), ("up", 16, 8), ("down", 8, 16)))]
    res = rt.add(lora.Adapter("x", Path("x"), "peft", "", terms, "0"))
    assert sorted(len(p) for p in res.parts.values()) == [1, 2]
    assert rt.expert_site(with_terms, "gate_up").module == module and rt.expert_site(object(), "down") is None
    x, ids = torch.zeros(2, 16, dtype=torch.half), torch.zeros(4, dtype=torch.int32)
    assert not rt.expert_terms(with_terms) and rt.expert_addend(with_terms, x, ids) is None
    rt.step = object()
    assert rt.expert_terms(with_terms) and not rt.expert_terms(without)
    assert rt.expert_addend(without, x, ids) is None
    rt.step = None
    late = lora.Term("layers.2.mlp.experts", "experts", "down", rnd(4, 2, 8), rnd(4, 16, 2), 1.0)
    with pytest.raises(lora.AdapterRefused, match="layers.2.mlp.experts.down: no projection"):
        rt.add(lora.Adapter("y", Path("y"), "peft", "", [late], "1"))


class _CpuStore:
    """A CPU expert store as lora_host.HostExperts drives it: the LoRA parts of each mix slot."""

    def __init__(self):
        self.slots: dict[int, list] = {}

    def set_lora_slot(self, slot: int, parts: list) -> None:
        self.slots[slot] = list(parts)


def test_cpu_expert_layers_get_host_copies_and_slot_tables():
    """A layer whose CPU computes the experts gets host copies of each adapter's expert parts (A, and B transposed
    without the rank padding) and, when a mix takes a slot, the parts of the stack in its slot table: per product in
    stack order with the GPU table's factor (scale times weight) and consecutive u columns; a dropped slot is cleared.
    The CPU step gets the step's buffers only in a step and only for a layer with terms."""
    from seventy import lora_runtime

    node = type("Node", (), {"__module__": "seventy.model.test"})
    holder = node()
    store = _CpuStore()
    hosted, plain = _Experts("layers.0.mlp", 0, 4, cpu=store), _Experts("layers.1.mlp", 0, 4)
    holder.layers = [hosted, plain]
    rt = lora_runtime.LoraRuntime(holder, "", 64, "cpu")
    module = "layers.0.mlp.experts"

    def adapter(name, rank, seed):
        terms = [lora.Term(module, "experts", p, rnd(4, rank, k, seed=seed + i), rnd(4, n, rank, seed=seed + i),
                           0.5 + i) for i, (p, k, n) in enumerate((("gate", 16, 8), ("up", 16, 8), ("down", 8, 16)))]
        return rt.add(lora.Adapter(name, Path(name), "peft", "", terms, name))

    x, y = adapter("x", 3, 0), adapter("y", 2, 10)
    gate_up = rt.layout.by_id[id(rt.expert_site(hosted, "gate_up"))].index
    copies = rt.host.copies["x"][gate_up]
    gpu = x.parts[gate_up]
    assert torch.equal(copies[0][0], gpu[0].a) and copies[1][1].shape == (4, 3, 8)
    assert torch.equal(copies[1][1].transpose(1, 2), gpu[1].b_rows[:, :, :3])
    rt.write(5, (("x", 1.0), ("y", 0.25)))
    parts = store.slots[5]
    assert [(p.down, p.col, p.n, p.rank, p.u_col) for p in parts] == [
        (0, 0, 8, 3, 0), (0, 8, 8, 3, 3), (1, 0, 16, 3, 0), (0, 0, 8, 2, 6), (0, 8, 8, 2, 8), (1, 0, 16, 2, 3)]
    assert parts[3].scale == pytest.approx(0.5 * 0.25) and parts[3].a == rt.host.copies["y"][gate_up][0][0].data_ptr()
    assert rt.host.step_buffers(hosted) is None
    rt._drop_slots("y")
    assert store.slots[5] == []
    assert y.name == "y" and not rt.host.copies.get("missing")



def test_cpu_expert_layers_take_whole_copies_of_experts():
    """A whole copy of routed experts on a layer whose CPU computes the experts: the runtime keeps D (the copy less the
    layer's weight) per local expert, the host side a host copy of it and a table of its addresses, and a mix slot
    gets one part of rank 0 per adapter with a copy, after the LoRA parts, with the adapter's weight; the CPU step
    then gets the step's buffers also without LoRA terms on the layer."""
    from seventy import lora_runtime

    class Dense(_Experts):
        def lora_dense(self, proj, e):
            return torch.full((16, 16) if proj == "gate_up" else (16, 8), float(e), dtype=torch.float32)

    node = type("Node", (), {"__module__": "seventy.model.test"})
    holder = node()
    store = _CpuStore()
    hosted = Dense("layers.0.mlp", 0, 4, cpu=store)
    holder.layers = [hosted]
    rt = lora_runtime.LoraRuntime(holder, "", 64, "cpu")
    module = "layers.0.mlp.experts"
    copy = torch.stack([torch.full((16, 16), float(e) + (0.5 if e in (1, 3) else 0.0)) for e in range(4)])
    res = rt.add(lora.Adapter("c", Path("c"), "peft", "", [], "c",
                              saved=[lora.SavedWeight(module, "experts", copy, None, "gu", part="gate_up")]))
    gate_up = rt.layout.by_id[id(rt.expert_site(hosted, "gate_up"))].index
    assert sorted(res.experts[gate_up]) == [1, 3]
    table, host, n = rt.host.dense["c"][gate_up]
    assert n == 16 and list(table[[0, 2]]) == [0, 0] and table[1] == host[1].data_ptr()
    assert torch.equal(host[3].float(), torch.full((16, 16), 0.5))
    rt.write(2, (("c", 0.75),))
    (part,) = store.slots[2]
    assert (part.down, part.col, part.n, part.rank, part.a, part.bt) == (0, 0, 16, 0, table.ctypes.data, None)
    assert part.scale == pytest.approx(0.75)
    rt.step = SimpleNamespace(slots=[2])
    rt.host.buffers = SimpleNamespace(src=())
    assert rt.host.step_buffers(hosted) is rt.host.buffers
    rt.step = None

def _runtime(budget, sizes):
    """A LoraRuntime without a GPU (slot and memory bookkeeping only): adapters of the given byte sizes, on the GPU."""
    from seventy import lora_runtime

    rt = object.__new__(lora_runtime.LoraRuntime)
    rt.budget = budget
    rt.adapters = {n: lora_runtime.Resident(n, n, {}, size) for n, size in sizes.items()}
    rt.slot_mix = [None] * lora_runtime.SLOTS
    rt.slot_of, rt.slot_cols, rt.slot_age, rt.clock = {}, [0] * lora_runtime.SLOTS, [0] * lora_runtime.SLOTS, 0
    return rt


def test_slots_follow_mixes_and_evictions_follow_the_budget():
    """A mix keeps its slot across steps and rows without adapters get -1; a new mix takes a free slot and is written
    once; when the step's adapters do not fit the budget, idle adapters leave, least recently used first, never one
    of the step; a step beyond the budget or beyond SLOTS mixes is refused, and fits() tells the scheduler."""
    a, b, c = (("a", 1.0),), (("b", 1.0), ("a", 0.5)), (("c", 1.0),)
    rt = _runtime(30, {"a": 10, "b": 10, "c": 15})
    rt.adapters["c"].on_gpu = False
    slots, ops = rt.slots_for([a, (), b, a])
    assert slots[1] == -1 and slots[0] == slots[3] != slots[2] and ops == [("write", slots[0], a),
                                                                            ("write", slots[2], b)]
    assert rt.slots_for([b, a]) == ([slots[2], slots[0]], [])
    rt.slots_for([a])
    slots2, ops2 = rt.slots_for([c, a])
    assert ops2[0] == ("evict", "b") and ops2[1] == ("write", slots2[0], c) and slots2[1] == slots[0]
    assert rt.fits([a, c]) and not rt.fits([a, b, c])
    with pytest.raises(ValueError, match="budget"):
        rt.slots_for([a, b, c])
    many = [((f"x{i}", 1.0),) for i in range(65)]
    rt2 = _runtime(None, {f"x{i}": 1 for i in range(65)})
    assert not rt2.fits(many) and rt2.fits(many[:64])
    with pytest.raises(ValueError, match="at most 64"):
        rt2.slots_for(many)


def test_requests_whose_adapters_do_not_fit_wait_in_place():
    """With an admission rule (the engine's LoRA budget), a waiting request that may not start stays first in the
    queue while the request behind it starts; it starts once the running request ends."""
    from seventy.engine.sampling import SamplingParams
    from seventy.engine.scheduler import Request, Scheduler

    s = Scheduler(num_blocks=64, block_size=16, num_slots=4, max_model_len=4096, prefill_budget=1000)
    s.admit = lambda running, r: not (r.params.lora and any(x.params.lora for x in running))
    first = Request("a", list(range(20)), SamplingParams(max_tokens=2, lora=(("x", 1.0),)))
    blocked = Request("b", list(range(20)), SamplingParams(max_tokens=2, lora=(("y", 1.0),)))
    plain = Request("c", list(range(20)), SamplingParams(max_tokens=2))
    for r in (first, blocked, plain):
        s.add(r)
    plan = s.schedule()
    assert [w.request.id for w in plan.prefill] == ["a", "c"] and [r.id for r in s.waiting] == ["b"]
    s.running.remove(first)
    plan = s.schedule()
    assert "b" in [w.request.id for w in plan.prefill]


def test_short_requests_beside_a_long_prefill_keep_the_admission_rule():
    """While a long prompt is prefilled in chunks, short waiting requests start first (Scheduler._admit_short). The
    admission rule (the engine's LoRA budget) applies there too: a short request whose adapters do not fit stays
    first in the queue, and the short request behind it starts."""
    from seventy.engine.sampling import SamplingParams
    from seventy.engine.scheduler import Request, Scheduler
    from test_scheduler import run_step

    s = Scheduler(num_blocks=256, block_size=16, num_slots=4, max_model_len=4096, prefill_budget=256)
    s.admit = lambda running, r: not (r.params.lora and any(x.params.lora for x in running))
    long = Request("a", list(range(2000)), SamplingParams(max_tokens=2, lora=(("x", 1.0),)))
    s.add(long)
    run_step(s, s.schedule())
    assert long.computed < long.length - 1
    blocked = Request("b", list(range(20)), SamplingParams(max_tokens=2, lora=(("y", 1.0),)))
    plain = Request("c", list(range(20)), SamplingParams(max_tokens=2))
    for r in (blocked, plain):
        s.add(r)
    plan = s.schedule()
    started = [w.request.id for w in plan.prefill]
    assert "c" in started and "b" not in started and [r.id for r in s.waiting] == ["b"]


def test_planner_reads_safetensors_values_as_the_reader_does(tmp_path):
    """The planner's tensor reads without torch (lora._np_fetch) give the values that the reader takes from
    safetensors for F32, F16 and BF16 tensors."""
    x = rnd(3, 5)
    f = tmp_path / lora.WEIGHTS
    save_file({"f32": x, "f16": x.half(), "bf16": x.bfloat16()}, str(f))
    fetch = lora._np_fetch(f, lora.Plan("peft", []), None)
    for key, t in (("f32", x), ("f16", x.half()), ("bf16", x.bfloat16())):
        assert np.array_equal(fetch(key), t.float().numpy()), key


def test_side_workspaces_serve_products_on_a_side_stream():
    """Products that run on a side stream beside other hooked products (LoraSite side, the latent MoE of Mistral 5
    Nano) get their own u, split workspace and tickets in LoraRuntime.side(), sized for the widest side input; graph
    steps and eager steps of up to 64 rows carry them, larger eager steps do not (their products with terms run on
    one stream). A runtime without side sites keeps none."""
    from seventy import lora_runtime
    from seventy.model.layers import LoraSite, Source
    from seventy.ops import kernels

    rows = {"layers.0.attention.wq": 8, "layers.0.mlp.down": 4, "layers.0.mlp.w2": 16}
    ckpt = SimpleNamespace(out_rows=rows.__getitem__)
    main = LoraSite(ckpt, [Source("layers.0.attention.wq")])
    down = LoraSite(ckpt, [Source("layers.0.mlp.down")], side=True)
    w2 = LoraSite(ckpt, [Source("layers.0.mlp.w2")], cols=(0, 2560), side=True)
    node = type("Node", (), {"__module__": "seventy.model.test"})
    holder = node()
    holder.layers = [{"mixer": main, "down": down, "w2": w2}]
    rt = lora_runtime.LoraRuntime(holder, "", 1024, "cpu")
    assert rt.side_chunks == -(-2560 // kernels.LORA_CHUNK) == 3
    assert rt.side_ws.shape[0] == 3 and rt.side_u.shape == rt.u.shape
    plain = lora_runtime.LoraRuntime(type("Node", (), {"__module__": "seventy.model.test"})(), "", 1024, "cpu")
    assert plain.side_u is None and plain.side_ws is None
    extra = sum(t.numel() * t.element_size() for t in (rt.side_u, rt.side_ws, rt.side_tickets))
    assert rt.nbytes() == extra + sum(t.numel() * t.element_size() for t in (rt.parts, rt.heads, rt.u, rt.ws,
                                                                               rt.tickets))
    entries = torch.zeros(4, 4, dtype=torch.int32)
    st = rt.graph_step(entries, torch.zeros(8, dtype=torch.int32), 4, 8)
    assert st.side_u is rt.side_u and plain.graph_step(entries, torch.zeros(8, dtype=torch.int32), 4, 8).side_u is None
    rt.step = st
    assert rt.side_ready() and rt._work(st)[0] is rt.u
    with rt.side():
        u, ws, tickets = rt._work(st)
        assert u is rt.side_u and ws is rt.side_ws and tickets is rt.side_tickets
    assert not rt.on_side and rt._work(st)[1] is rt.ws
    rt.slot_cols[0] = 16
    big = rt.eager_step([0] * (kernels.LORA_TILE_ROWS + 1))
    assert not big.split and big.side_u is None
    rt.step = big
    assert not rt.side_ready()
    with rt.side(), pytest.raises(RuntimeError, match="side workspaces"):
        rt._work(big)
    assert rt.eager_step([0, -1, 0]).side_u is rt.side_u


def test_engine_loads_and_unloads_adapters_while_it_runs(monkeypatch):
    """Engine.load_lora places an adapter on every rank (runner.lora_load) and captures the adapter graphs again only
    when the loaded adapters need launches that they lack (LoraRuntime.graphs_cover); a refusal is a ValueError with
    the reason, also the family's KV rule and a name that is loaded; an engine without a LoRA runtime says how to
    start one. An adapter whose work needs more than the reserve's room for adapters loaded later loads too: every
    rank gets the names of the adapters loaded while the engine runs with that room and the most rows of an eager and
    of a graph step (runner.lora_room, LoraRuntime.plan_room), before the graphs are captured again, also after an
    unload. unload_lora refuses new requests that name the adapter at once (_lora_mix), and lora_unloads unloads it
    on every rank only once no request uses it."""
    from seventy import lora_runtime
    from seventy.engine import engine as engine_mod

    calls = []
    rt = SimpleNamespace(adapters={"a": None}, key=("t", frozenset({1}), (), frozenset(), False),
                         graphs_cover=lora_runtime.LoraRuntime.graphs_cover)
    rt.graph_key = lambda: rt.key

    def load(name, path, model):
        if name == "big":
            raise lora.AdapterRefused("the adapter needs 900.0 MiB of GPU memory on each GPU")
        calls.append(("load", name, path))
        rt.adapters[name] = None
        rt.key = ("t", rt.key[1] | {2} if name == "b" else rt.key[1], rt.key[2], rt.key[3], rt.key[4])

    def unload(name):
        calls.append(("unload", name))
        rt.adapters.pop(name)

    runner = SimpleNamespace(lora_load=load, lora_unload=unload, capture_lora=lambda: calls.append("capture"),
                             lora_room=lambda *a: calls.append(("room", *a)),
                             graphs=SimpleNamespace(buckets=(1, 128)), spec_graphs=None)
    eng = object.__new__(engine_mod.Engine)
    eng.lora, eng.runner, eng.requests, eng._leaving, eng._loaded_later = rt, runner, {}, set(), set()
    eng._lora_key = rt.graph_key()
    eng.config = SimpleNamespace(model="/path/to/model", kv_dtype="int8", prefill_budget=64)
    eng.model_config, eng.memory = object(), {"lora_later": 4096}
    kv = {"problem": None}
    monkeypatch.setattr(engine_mod.families, "of", lambda cfg: SimpleNamespace(
        start_kv_problem=lambda c, dtype, with_lora: kv["problem"]))
    eng.load_lora("c", "/path/to/c")
    assert calls == [("load", "c", "/path/to/c"), ("room", ("c",), 4096, 128, 128)]
    eng.load_lora("b", "/path/to/b")
    assert calls[-3:] == [("load", "b", "/path/to/b"), ("room", ("b", "c"), 4096, 128, 128), "capture"]
    assert eng._lora_key == rt.key
    with pytest.raises(ValueError, match="adapter big: the adapter needs 900.0 MiB"):
        eng.load_lora("big", "/path/to/big")
    eng.load_lora("huge", "/path/to/huge")
    assert "huge" in rt.adapters and calls[-1] == ("room", ("b", "c", "huge"), 4096, 128, 128)
    assert eng._loaded_later == {"b", "c", "huge"}
    with pytest.raises(ValueError, match="The lora adapter 'b' has already been loaded"):
        eng.load_lora("b", "/path/to/b")
    kv["problem"] = "with LoRA adapters this Llama model takes only the KV cache format fp16"
    with pytest.raises(ValueError, match="only the KV cache format fp16"):
        eng.load_lora("d", "/path/to/d")
    eng.requests = {"r1": SimpleNamespace(params=SimpleNamespace(lora=(("b", 1.0),))),
                    "r2": SimpleNamespace(params=SimpleNamespace(lora=()))}
    eng.unload_lora("b")
    with pytest.raises(ValueError, match="LoRA adapter 'b' is not loaded"):
        eng._lora_mix((("b", 1.0),))
    with pytest.raises(ValueError, match="The lora adapter 'b' cannot be found"):
        eng.unload_lora("b")
    assert eng.lora_unloads() == [] and "b" in rt.adapters
    del eng.requests["r1"]
    assert eng.lora_unloads() == ["b"] and "b" not in rt.adapters
    assert calls[-2:] == [("unload", "b"), ("room", ("c", "huge"), 4096, 128, 128)]
    eng.lora = None
    with pytest.raises(ValueError, match="start it with --lora-memory GIB"):
        eng.load_lora("e", "/path/to/e")


def test_spec_graphs_capture_the_adapter_variants_again(monkeypatch):
    """SpecGraphs.capture_lora: the LoRA and copy variants of every graph are captured again with the inputs of the
    plain graph of their key, in the start's pool, and the copy set only while a loaded adapter holds copies (then
    the runtime learns that the spec copy graphs take its adapters); the plain set stays."""
    from seventy.engine import spec_graphs

    g = object.__new__(spec_graphs.SpecGraphs)
    marks = []
    g.lora = SimpleNamespace(has_copies=lambda: True, mark_copy_graphs=marks.append, lane_counts=lambda seqs: [])
    g.pool, g.device = "pool", torch.device("cpu")
    g.keys = lambda: [(1, 2), (2, 2)]
    plain = {(1, 2): ("g1", {"x": 1}, "o1"), (2, 2): ("g2", {"x": 2}, "o2")}
    g.graphs, g.wide_graphs, g.lp_graphs = dict(plain), {}, {}
    g.lora_graphs, g.lora_wide, g.lora_lp = {(1, 2): "old"}, {}, {}
    g.copy_graphs, g.copy_wide, g.copy_lp = {(1, 2): "old"}, {}, {}
    got = []

    def variant(key, x, kind, narrow, wide, lp, pool, side):
        got.append((key, x["x"], kind, pool))
        narrow[key] = kind

    g._capture_variant = variant
    monkeypatch.setattr(spec_graphs.torch.cuda, "Stream", lambda device: None)
    monkeypatch.setattr(spec_graphs.torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(spec_graphs.torch.cuda, "empty_cache", lambda: None)
    g.capture_lora()
    assert got == [((2, 2), 2, "lora", "pool"), ((2, 2), 2, "copies", "pool"), ((1, 2), 1, "lora", "pool"),
                   ((1, 2), 1, "copies", "pool")]
    assert g.lora_graphs == {(1, 2): "lora", (2, 2): "lora"} and g.copy_graphs == {(1, 2): "copies", (2, 2): "copies"}
    assert g.graphs == plain and marks == ["spec"] and g.copies
    g.lora.has_copies = lambda: False
    got.clear()
    g.capture_lora()
    assert [k for _, _, k, _ in got] == ["lora", "lora"] and not g.copy_graphs and not g.copies


def test_spec_graphs_capture_and_pick_the_norm_lane_variants(monkeypatch):
    """SpecGraphs with adapters that hold copies of norms that layers apply per mix: capture_lora captures, after the
    copy variant of each key, a copy variant per lane count of its bucket (LoraRuntime.lane_counts) into lane_sets;
    pack writes the step's lane count and lane slots (LoraRuntime.lanes_for, from the slot of each verify row), and
    the step replays the sets of that lane count (the copy sets without lanes at count 0)."""
    from seventy import lora_runtime
    from seventy.engine import spec_graphs

    g = object.__new__(spec_graphs.SpecGraphs)
    rt = object.__new__(lora_runtime.LoraRuntime)
    rt.slot_lane = [s in (3, 5, 6) for s in range(lora_runtime.SLOTS)]
    rt.has_copies, rt.mark_copy_graphs = (lambda: True), (lambda graphs: None)
    rt.lane_counts = lambda seqs: [1, 2] if seqs >= 2 else [1]
    rt.copy_slots = lambda: {3, 4, 5, 6}
    g.lora, g.pool, g.device = rt, "pool", torch.device("cpu")
    g.keys = lambda: [(1, 2), (2, 2)]
    g.graphs, g.wide_graphs, g.lp_graphs = {(1, 2): ("g1", {"x": 1}, "o1"), (2, 2): ("g2", {"x": 2}, "o2")}, {}, {}
    g.lora_graphs, g.lora_wide, g.lora_lp = {}, {}, {}
    g.copy_graphs, g.copy_wide, g.copy_lp = {}, {}, {}
    got = []

    def variant(key, x, kind, narrow, wide, lp, pool, side):
        got.append((key, kind))
        narrow[key] = kind

    g._capture_variant = variant
    monkeypatch.setattr(spec_graphs.torch.cuda, "Stream", lambda device: None)
    monkeypatch.setattr(spec_graphs.torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(spec_graphs.torch.cuda, "empty_cache", lambda: None)
    g.capture_lora()
    assert got == [((2, 2), "lora"), ((2, 2), "copies"), ((2, 2), 1), ((2, 2), 2), ((1, 2), "lora"),
                   ((1, 2), "copies"), ((1, 2), 1)]
    assert g.lane_counts(2) == [1, 2] and g.lane_counts(1) == [1]
    assert g.lane_sets[2][0] == {(2, 2): 2} and g.lane_sets[1][0] == {(1, 2): 1, (2, 2): 1}

    def views(row_slots, lanes):
        return {"lora_slot": np.array(row_slots, dtype=np.int32), "lora_lane_count": np.array([lanes], np.int32),
                "lora_entries": np.zeros((2, 4), dtype=np.int32)}

    assert rt.lanes_for([6, 6, 3, 3], [1, 2, 4]) == (2, [6, 3])
    assert rt.lanes_for([5, 3, 6], [1, 2, 4]) == (4, [5, 3, 6, 5])
    for row_slots, want in (([3, 3, 5, 5], (2, [3, 5])), ([4, 4, 6, 6], (1, [6])), ([4, 4, -1, -1], (0, []))):
        assert rt.lanes_for(row_slots, g.lane_counts(2)) == want
        narrow = g._step_sets(views(row_slots, want[0]))[0]
        assert narrow is (g.lane_sets[want[0]][0] if want[0] else g.copy_graphs)


def test_runner_loads_an_adapter_on_every_rank_or_on_none(monkeypatch):
    """ModelRunner.lora_load: every rank loads the adapter (rank 0 and the workers' lora_load messages); when one rank
    refuses, every rank unloads it again and the first reason comes back; lora_unload and capture_lora reach every
    rank."""
    import pickle

    from seventy import lora_runtime
    from seventy.engine import runner as runner_mod

    class Peer:
        def __init__(self):
            self.sent, self.replies = [], []

        def send_bytes(self, data):
            self.sent.append(pickle.loads(data))

        def poll(self, timeout):
            return True

        def recv(self):
            return self.replies.pop(0)

    peer, loaded, removed = Peer(), [], []
    r = object.__new__(runner_mod.ModelRunner)
    r.peers, r.lora, r.graphs, r.spec_graphs = [peer], SimpleNamespace(remove=removed.append), None, None
    monkeypatch.setattr(lora_runtime, "load", lambda rt, model, name, path: loaded.append(name))
    peer.replies = [("lora_loaded", None)]
    r.lora_load("a", "/path/to/a", "/path/to/model")
    assert peer.sent == [("lora_load", "a", "/path/to/a", "/path/to/model")] and loaded == ["a"] and not removed
    peer.replies = [("lora_refused", "the adapter needs 900.0 MiB of GPU memory on each GPU")]
    with pytest.raises(lora.AdapterRefused, match="needs 900.0 MiB"):
        r.lora_load("b", "/path/to/b", "/path/to/model")
    assert peer.sent[-1] == ("lora_unload", "b") and removed == ["b"]
    peer.replies = [("captured", None)]
    r.capture_lora()
    assert peer.sent[-1] == ("capture_lora",)
