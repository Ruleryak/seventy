"""LoRA adapters on the MiniCPM5 and Llama families (CPU): the engine applies them (lora.RUNTIME_FAMILIES), PEFT
adapters made with transformers (query module self_attn.q_gate_proj) reach the query rows whatever the checkpoint
calls that module, and a start with adapters keeps the KV cache in FP16 (Family.lora_kv): the engine's default, the
panel's plan, its model details and its checks; the other families keep their formats."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from seventy import __main__ as cli
from seventy import families, lora
from seventy.checkpoint import Checkpoint
from seventy.config import load_config, parse_config
from seventy.lora_mix import linear_parts
from seventy.model.minicpm5 import GatedAttention
from seventy.panel import guided, models, planner
from seventy.panel.supervisor import Settings
from seventy.parallel import Parallel
from test_families import qwen_dense

CPM5 = {"architectures": ["MiniCPM5MoEForCausalLM"], "model_type": "minicpm5_moe", "vocab_size": 256,
        "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 3, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 128, "n_routed_experts": 8, "num_experts_per_tok": 2,
        "moe_intermediate_size": 64, "n_shared_experts": 1, "routed_scaling_factor": 2.5,
        "max_position_embeddings": 4096, "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "first_k_dense_replace": 1,
        "n_group": 1, "topk_group": 1, "norm_topk_prob": True, "hidden_act": "silu", "use_gated_attention": True,
        "eos_token_id": [1, 2], "torch_dtype": "bfloat16"}
LLAMA = {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "vocab_size": 256, "hidden_size": 512,
         "intermediate_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
         "head_dim": 128, "max_position_embeddings": 4096, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
         "eos_token_id": 2, "torch_dtype": "bfloat16"}


def rnd(*shape: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def peft_terms(module: str, a: torch.Tensor, b: torch.Tensor, raw: dict, family: str) -> dict:
    """The Terms of a PEFT adapter with one pair on module (r 2, alpha 4), as the reader gives them."""
    nm = families.named(family).lora_names(raw)
    ka, kb = f"{lora.PEFT_ROOT}{module}.lora_A.weight", f"{lora.PEFT_ROOT}{module}.lora_B.weight"
    header = {ka: {"dtype": "F32", "shape": list(a.shape)}, kb: {"dtype": "F32", "shape": list(b.shape)}}
    plan = lora.plan_peft({"r": 2, "lora_alpha": 4}, header, nm)
    return {t.module: t for t in lora.load(plan, {ka: a, kb: b}.__getitem__, nm)}


def test_minicpm5_and_llama_models_take_adapters():
    for raw in (CPM5, LLAMA):
        family = families.for_raw(raw)
        assert family.name in lora.RUNTIME_FAMILIES and lora.runtime_problem(family) is None
        assert family.lora_names(raw) is not None
    assert "do not run with" in lora.runtime_problem(None)


def test_a_transformers_query_name_reaches_the_query_rows():
    """transformers names MiniCPM5's query projection self_attn.q_gate_proj (the checkpoint: q_proj); a PEFT pair on
    either name gives the same Term on q_proj. Llama models have no q_gate_proj: a pair there has no target."""
    heads, d = CPM5["num_attention_heads"], CPM5["head_dim"]
    a, b = rnd(2, CPM5["hidden_size"]), rnd(2 * heads * d, 2, seed=1)
    hf = peft_terms("model.layers.2.self_attn.q_gate_proj", a, b, CPM5, "minicpm5")
    ckpt = peft_terms("model.layers.2.self_attn.q_proj", a, b, CPM5, "minicpm5")
    assert set(hf) == set(ckpt) == {"layers.2.self_attn.q_proj"}
    x, y = hf["layers.2.self_attn.q_proj"], ckpt["layers.2.self_attn.q_proj"]
    assert torch.equal(x.a, y.a) and torch.equal(x.b, y.b) and x.scale == y.scale == 2.0 and x.kind == "linear"
    with pytest.raises(lora.AdapterRefused, match="q_gate_proj"):
        peft_terms("model.layers.0.self_attn.q_gate_proj", rnd(2, 512), rnd(512, 2), LLAMA, "llama")


@pytest.mark.parametrize("query", ["q_proj", "q_gate_proj"])
def test_the_query_rows_take_q_proj_terms_whatever_the_checkpoint_calls_them(tmp_path, query):
    """GatedAttention reads the query rows from q_gate_proj or q_proj (the name that the checkpoint has) and names
    them q_proj for adapters (layers.Source.name), so one adapter fits both checkpoints: its query part covers the
    query and gate rows of every head, then k_proj's rows follow at their offset."""
    raw = {**CPM5, "head_dim": 8}
    heads, kv, d, hidden = raw["num_attention_heads"], raw["num_key_value_heads"], raw["head_dim"], raw["hidden_size"]
    p = "model.layers.0.self_attn"
    save_file({f"{p}.{query}.weight": rnd(2 * heads * d, hidden), f"{p}.k_proj.weight": rnd(kv * d, hidden, seed=1),
               f"{p}.v_proj.weight": rnd(kv * d, hidden, seed=2), f"{p}.o_proj.weight": rnd(hidden, heads * d, seed=3)},
              str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps(raw))
    cfg = load_config(tmp_path)
    with Checkpoint(tmp_path) as ck:
        att = GatedAttention(cfg.text, ck, p, Parallel(), torch.float32, "cpu", keep_dense=True)
    assert [m for m, *_ in att.qkv.row_map] == [f"{p}.q_proj", f"{p}.k_proj", f"{p}.v_proj"]
    assert att.qkv.module_rows[f"{p}.q_proj"] == 2 * heads * d
    terms = peft_terms("model.layers.0.self_attn.q_gate_proj", rnd(2, hidden, seed=4), rnd(2 * heads * d, 2, seed=5),
                       raw, "minicpm5")
    terms |= peft_terms("model.layers.0.self_attn.k_proj", rnd(2, hidden, seed=6), rnd(kv * d, 2, seed=7), raw,
                        "minicpm5")
    parts = linear_parts(att.qkv, terms, "model.", "cpu")
    assert [(part.y_col, part.n) for part in parts] == [(0, 2 * heads * d), (2 * heads * d, kv * d)]


def test_a_start_with_adapters_keeps_the_kv_cache_in_fp16():
    """MiniCPM5 and Llama: INT8 by default, FP16 (only) with adapters; an INT8 choice with adapters names the reason.
    A Qwen model keeps its formats with adapters."""
    for raw in (CPM5, LLAMA):
        cfg = parse_config(raw)
        family = families.of(cfg)
        assert family.lora_kv == "fp16"
        assert family.start_kv_default(cfg) == family.kv_dtype_default(cfg) == "int8"
        assert family.start_kv_formats(cfg) == family.kv_formats(cfg) == ("int8", "fp16")
        assert family.start_kv_default(cfg, lora=True) == "fp16"
        assert family.start_kv_formats(cfg, lora=True) == ("fp16",)
        assert family.start_kv_problem(cfg, "fp16", lora=True) is None
        assert family.start_kv_problem(cfg, "int8", lora=False) is None
        assert family.start_kv_problem(cfg, "int8", lora=True) == (
            f"with LoRA adapters this {family.display_name} model takes only the KV cache format fp16")
    qwen = parse_config(qwen_dense())
    family = families.of(qwen)
    assert family.lora_kv is None
    assert family.start_kv_default(qwen, lora=True) == family.kv_dtype_default(qwen) == "int8"
    assert family.start_kv_formats(qwen, lora=True) == family.kv_formats(qwen)
    assert family.start_kv_problem(qwen, "int8", lora=True) is None
    assert family.start_kv_problem(qwen, "int8g32", lora=True) == (
        "this Qwen model takes only the KV cache format int8, fp16")


def test_the_panel_plans_and_shows_the_fp16_kv_cache_of_a_start_with_adapters(tmp_path):
    """The plan's format (planner.with_kv) follows the adapters; an explicit choice stays (the plan's checks then name
    the reason); the model details carry lora_kv for the Start page (it shows FP16 and blocks INT8 while adapters are
    picked)."""
    folder = tmp_path / "cpm5"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(CPM5))
    cfg = load_config(folder)
    plain = Settings(model=str(folder), gpus=[0])
    adapted = Settings(model=str(folder), gpus=[0], lora_modules=["/path/to/adapter"])
    assert planner.with_kv(plain, cfg).kv_cache_dtype == "int8"
    assert planner.with_kv(adapted, cfg).kv_cache_dtype == "fp16"
    chosen = Settings(model=str(folder), gpus=[0], kv_cache_dtype="int8", lora_modules=["/path/to/adapter"])
    assert planner.with_kv(chosen, cfg).kv_cache_dtype == "int8"
    d = models.classify(CPM5, "local", str(folder), 1 << 30, True, path=folder).details
    assert d["lora_kv"] == "fp16" and d["kv_default"] == "int8" and d["kv_dtypes"] == ["int8", "fp16"]
    qwen = tmp_path / "qwen"
    qwen.mkdir()
    (qwen / "config.json").write_text(json.dumps(qwen_dense()))
    assert models.classify(qwen_dense(), "local", str(qwen), 1 << 30, True, path=qwen).details["lora_kv"] is None


def test_the_command_line_stops_an_int8_kv_cache_with_adapters_before_the_start():
    """seventy engine checks --kv-cache-dtype against the model and the adapters before the engine starts: INT8 with
    adapters on a MiniCPM5 or Llama model names the reason; no choice (the default) and FP16 pass."""
    for raw in (CPM5, LLAMA):
        cfg = parse_config(raw)
        assert cli._kv_problem(None, cfg, True) is None and cli._kv_problem("fp16", cfg, True) is None
        assert cli._kv_problem("int8", cfg, False) is None
        assert "with LoRA adapters" in cli._kv_problem("int8", cfg, True)
        assert "int8, fp16" in cli._kv_problem("int8g32", cfg, False)


def test_a_llama_config_without_head_dim_or_kv_heads_gets_the_parsers_values():
    """Llama configs may leave out head_dim and num_key_value_heads (parse_llama: hidden_size over the heads, one KV
    head per head); the name map takes the same values, so the GGUF rotary order of attn_k has the config's rows."""
    raw = {k: v for k, v in LLAMA.items() if k not in ("head_dim", "num_key_value_heads")}
    cfg = parse_config(raw)
    nm = families.named("llama").lora_names(raw)
    assert (cfg.text.head_dim, cfg.text.num_kv_heads) == (128, 4)
    order, _ = nm.order(lora.Place("layers.0.self_attn.k_proj", order="rope_k"))
    assert sorted(order.tolist()) == list(range(cfg.text.num_kv_heads * cfg.text.head_dim))


def test_the_start_page_takes_the_adapter_kv_format_while_adapters_are_picked():
    """start.js: loraKv gives details.lora_kv while the settings pick an adapter of the model (pickedAdapters), else
    null; the KV pill shows it and blocks the others, and the start body sends it (body: kv_cache_dtype)."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("no node to run the page's rule")
    js = (Path(planner.__file__).parent / "webui" / "start.js").read_text()
    rule = re.search(r"\nfunction loraKv\(s, d\) \{.*?\}\n", js).group(0)
    stub = "function pickedAdapters(s) { return s.lora_modules || []; }\n"
    cases = [({"lora_modules": ["/a"]}, {"lora_kv": "fp16"}), ({"lora_modules": []}, {"lora_kv": "fp16"}),
             ({"lora_modules": ["/a"]}, {"lora_kv": None}), ({"lora_modules": ["/a"]}, {})]
    calls = "".join(f"out.push(loraKv({json.dumps(s)}, {json.dumps(d)}));\n" for s, d in cases)
    script = stub + rule + "const out = [];\n" + calls + "console.log(JSON.stringify(out));\n"
    got = json.loads(subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout)
    assert got == ["fp16", None, None, None]
    pill = re.search(r'\{ id: "kv_cache_dtype".*?\n  \} \},', js, re.S).group(0)
    assert "const lk = loraKv(s, d), ok = lk ? [lk] : d.kv_dtypes" in pill and "lk || s.kv_cache_dtype" in pill
    assert "if (loraKv(out, d)) out.kv_cache_dtype = d.lora_kv;" in js


def test_guided_plans_every_choice_with_the_picked_adapters_and_their_kv_format(monkeypatch):
    """The Start page sends the picked adapters with the Guided profile (lora, not a slot): normalize keeps the paths,
    derive takes the model's KV format for adapters (details.lora_kv) and every plan of every choice counts the
    adapters, so the choices show the tokens that the start will have. Without adapters nothing changes."""
    seen = []

    def fake_plan(s, inv, profiles=None, probes=None):
        seen.append((list(s.lora_modules), s.kv_cache_dtype))
        return {"ok": True, "errors": [], "kv_tokens": 1 << 20, "max_model_len": 4096}

    monkeypatch.setattr(guided, "plan", fake_plan)
    monkeypatch.setattr(guided, "offload_share", lambda s, *a, **k: (0.0, fake_plan(s, None)))
    monkeypatch.setattr(guided, "count_gpus", lambda inv, n: list(range(n)))
    inv = type("Inv", (), {"gpus": [0, 1]})()
    details = {"gpu_counts": [1, 2], "kv_dtypes": ["int8", "fp16"], "kv_default": "int8", "lora_kv": "fp16",
               "max_context": 4096}
    base = {"model": "/path/to/model", "gpus": 1, "use": "chat", "priority": "balanced", "think": "normal"}
    assert guided.normalize({**base, "lora": ["/a", 3]}, details, inv)["lora"] == ["/a"]
    assert guided.normalize(base, details, inv)["lora"] == []
    out = guided.choices({**base, "lora": ["/a"]}, details, inv)
    assert out["derived"]["kv_cache_dtype"] == "fp16" and "lora_modules" not in out["derived"]
    assert all(r["derived"]["kv_cache_dtype"] == "fp16" for rows in out["slots"].values() for r in rows
               if r.get("derived"))
    assert seen and all(entry == (["/a"], "fp16") for entry in seen)
    seen.clear()
    plain = guided.choices({**base, "lora": []}, details, inv)
    assert plain["derived"]["kv_cache_dtype"] == "int8" and all(entry[0] == [] for entry in seen)
    assert guided.kv_format("exact", details) == "fp16" and guided.kv_format("balanced", details, True) == "fp16"
    assert guided.kv_format("balanced", {**details, "lora_kv": None}, True) == "int8"
