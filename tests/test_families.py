"""The model family registry (seventy.families): recognition, the cache layout hook, and for the qwen family the same
memory model and cache tensors as before the registry (the formulas of seventy 1.10)."""

import copy
import dataclasses

import pytest
import torch

from seventy import families, memory
from seventy.config import UnsupportedModel, load_config, parse_config
from seventy.engine.cache import ModelCache
from seventy.families import CacheLayout, KVSpec, LayerCache, StateSpec, WINDOW_SLACK
from seventy.families.qwen import IDX_RING
from seventy.parallel import Parallel
from seventy.split import head_split, max_head_split
from test_config import small_config


def qwen_dense() -> dict:
    raw = small_config()
    raw["text_config"].update(vocab_size=128, num_attention_heads=8, num_key_value_heads=2,
                              layer_types=["linear_attention"] * 3 + ["full_attention"] * 2 + ["linear_attention"],
                              num_hidden_layers=6)
    return raw


def qwen_exp() -> dict:
    """A small Qwen4-Exp text config: hyper-connections, PLE at layers 1 and 4, the QSA indexer."""
    t = copy.deepcopy(qwen_dense()["text_config"])
    t.update(model_type="qwen4_exp_text", hc_count=4, hc_lowrank=8, ple_layer_ids=[2, 5], ple_embed_dim=32,
             ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=20_000_000,
             make_ngram_vocab_size_divisible_by=128, indexer_n_heads=4, indexer_kv_heads=1,
             indexer_head_dim=64, indexer_budget=64, indexer_compress_ratio=4, output_gate_type="sigmoid",
             layer_types=["linear_attention", "indexed_attention", "linear_attention", "full_attention",
                          "linear_attention", "indexed_attention"])
    return {"architectures": ["Qwen4ExpForCausalLM"], "dtype": "bfloat16", "text_config": t}


def old_kv_bytes_per_block(cfg, block_size, kv_dtype, tp=1, extra_layers=0, split=1) -> int:
    """memory.kv_bytes_per_block of seventy 1.10."""
    t = cfg.text
    per_vec = t.head_dim + 4 if kv_dtype == "int8" else 2 * t.head_dim
    kv_heads = max_head_split(t.num_heads, t.num_kv_heads, tp)[0]
    layers = len(t.attention_layers) + len(t.loop_attention_visits) + extra_layers
    kv = layers * 2 * (block_size // split) * kv_heads * per_vec
    if t.exp is not None:
        e = t.exp
        kv += block_size * 3 * 4 + layers * e.indexer_head_dim * 2 * (block_size // e.indexer_compress)
    return kv


def old_state_bytes_per_slot(cfg, tp=1, extra_layers=0) -> int:
    """memory.state_bytes_per_slot of seventy 1.10."""
    t = cfg.text
    hk, hv = max_head_split(t.gdn_v_heads, t.gdn_k_heads, tp)
    conv = 2 * hk * t.gdn_k_dim + hv * t.gdn_v_dim
    state = (len(t.linear_layers) + len(t.loop_linear_visits)) * (hv * t.gdn_k_dim * t.gdn_v_dim * 4
                                                                   + conv * (t.conv_kernel - 1) * 2)
    if t.exp is not None:
        e = t.exp
        state += (e.ngram_size - 1) * 8
        state += len(e.ple_layers) * (e.ple_conv_kernel - 1) * e.ngram_size * e.hc_count * t.hidden_size * 4
        state += (len(t.attention_layers) + len(t.loop_attention_visits) + extra_layers) * IDX_RING * (
            e.indexer_head_dim * 2)
    return state + memory.penalty_bytes_per_slot(cfg, tp)


def test_registry_finds_the_qwen_family():
    assert families.for_raw(qwen_dense()).name == "qwen"
    assert families.for_architecture("Qwen4MoeForConditionalGeneration").name == "qwen"
    assert parse_config(qwen_exp()).family == "qwen"
    assert set(families.gguf_architectures()) >= {"qwen35", "qwen35moe", "qwen4exp"}
    assert "Qwen3_5ForConditionalGeneration" in families.all_architectures()


def test_unknown_model_names_every_supported_architecture():
    raw = {"architectures": ["GPT2LMHeadModel"], "model_type": "gpt2"}
    with pytest.raises(UnsupportedModel) as info:
        parse_config(raw)
    assert any("Qwen3_5ForConditionalGeneration" in r for r in info.value.reasons)


@pytest.mark.parametrize("make", [qwen_dense, qwen_exp])
@pytest.mark.parametrize("tp", [1, 2, 3, 4])
@pytest.mark.parametrize("kv_dtype", ["int8", "fp16"])
@pytest.mark.parametrize("extra", [0, 1])
def test_qwen_memory_model_is_unchanged(make, tp, kv_dtype, extra):
    cfg = parse_config(make())
    split = 2 if tp == 4 and cfg.text.exp is not None else 1
    assert memory.kv_bytes_per_block(cfg, 16, kv_dtype, tp, extra, split) == \
        old_kv_bytes_per_block(cfg, 16, kv_dtype, tp, extra, split)
    assert memory.state_bytes_per_slot(cfg, tp, extra) == old_state_bytes_per_slot(cfg, tp, extra)


def test_qwen_memory_model_of_a_looped_model_is_unchanged():
    from seventy.config import LoopSpec

    cfg = parse_config(qwen_dense())
    cfg = dataclasses.replace(cfg, text=dataclasses.replace(cfg.text, loop=LoopSpec(1, 5, 3, "adapter")))
    assert cfg.text.loop_attention_visits and cfg.text.loop_linear_visits
    for tp in (1, 2):
        assert memory.kv_bytes_per_block(cfg, 16, "int8", tp, 1) == old_kv_bytes_per_block(cfg, 16, "int8", tp, 1)
        assert memory.state_bytes_per_slot(cfg, tp, 1) == old_state_bytes_per_slot(cfg, tp, 1)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("rank, tp", [(0, 1), (1, 3)])
def test_qwen_exp_cache_tensors_are_unchanged(device, rank, tp):
    """The tensors of ModelCache for a Qwen4-Exp model: the shapes and data types of seventy 1.10."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no GPU")
    cfg = parse_config(qwen_exp())
    t, e = cfg.text, cfg.text.exp
    nb, bs, ns = 5, 16, 3
    c = ModelCache(t, nb, bs, ns, torch.float32, device, par=Parallel(rank, tp), extra_attention_layers=(6,))
    kv_heads = head_split(t.num_heads, t.num_kv_heads, rank, tp).num_kv
    gdn = head_split(t.gdn_v_heads, t.gdn_k_heads, rank, tp)
    conv_dim = 2 * gdn.num_kv * t.gdn_k_dim + gdn.num_heads * t.gdn_v_dim
    na, nl = len(t.attention_layers) + 1, len(t.linear_layers)
    cuda = device == "cuda"
    kdt = torch.float16 if cuda else torch.float32
    assert c.k_all.shape == (na, nb + 1, bs, kv_heads, t.head_dim)
    assert c.k_all.dtype == (torch.int8 if cuda else torch.float32)
    assert (c.k_scale_all is not None) == cuda
    assert c.conv_all.shape == (nl, ns + 1, conv_dim, t.conv_kernel - 1) and c.conv_all.dtype == torch.float32
    assert c.state_all.shape == (nl, ns + 1, gdn.num_heads, t.gdn_k_dim, t.gdn_v_dim)
    assert c.pooled_all.shape == (na, nb + 1, bs // e.indexer_compress, e.indexer_head_dim)
    assert c.pooled_all.dtype == kdt
    assert c.positions.shape == (nb + 1, bs, 3) and c.positions.dtype == torch.int32
    assert c.ple_tokens.shape == (ns + 1, e.ngram_size - 1) and c.ple_tokens.dtype == torch.int64
    history = (e.ple_conv_kernel - 1) * e.ngram_size
    assert c.ple_conv.shape == (len(e.ple_layers), ns + 1, history, e.hc_count * t.hidden_size)
    if cuda:
        assert c.idx_ring_all.shape == (na, ns + 1, IDX_RING, e.indexer_head_dim) and c.idx_all is None
    else:
        assert c.idx_all.shape == (na, nb + 1, bs, e.indexer_head_dim) and c.idx_ring_all is None
    assert sorted(c.k) == sorted(t.attention_layers + (6,)) and sorted(c.conv) == list(t.linear_layers)
    assert c.k[6].data_ptr() == c.k_all[na - 1].data_ptr()
    c.state_all[:, 1].fill_(3.0)
    c.copy_slot(1, 2)
    assert bool((c.state_all[:, 2] == 3.0).all())
    c.pooled_all[:, 0].fill_(1.0)
    c.copy_block(0, 4)
    assert bool((c.pooled_all[:, 4] == 1.0).all())


def test_layout_groups_shared_and_windowed_caches():
    """A layout with a windowed KV cache (a ring per slot), a key cache that a second layer shares, and a recurrent
    state: the groups, the bytes per block and per slot, and the cache tensors and views."""
    win = KVSpec("local", 2, 8, window=32)
    idx = KVSpec("index", 0, 16, values=False, dtype="float16")
    layout = CacheLayout((
        LayerCache(0, kv=(win,), states=(StateSpec("rec", (2, 4, 4), "float32"),)),
        LayerCache(1, kv=(KVSpec("global", 1, 8), idx)),
        LayerCache(2, kv=(KVSpec("global", 1, 8), dataclasses.replace(idx, owner=1))),
    ), slot=(StateSpec("tokens", (2,), "int64", "window"),))
    groups = {s.name: (owners, readers) for s, owners, readers in layout.kv_groups()}
    assert groups == {"local": ((0,), {}), "global": ((1, 2), {}), "index": ((1,), {2: 1})}
    assert layout.bytes_per_block(16, "int8") == 2 * 16 * 2 * (8 + 4) + 16 * 16 * 2
    assert layout.bytes_per_slot("fp16") == 2 * 4 * 4 * 4 + 2 * 8 + (32 + WINDOW_SLACK) * 2 * 2 * 8 * 2
    assert layout.needs_commit

    class Toy(families.Family):
        name = "toy"

        def cache_layout(self, text, tp=1, rank=None, extra_attention_layers=(), kv_split=1, device_type="cuda"):
            return layout

    families.families()
    families._FAMILIES.append(Toy())
    try:
        text = dataclasses.replace(parse_config(qwen_dense()).text, family="toy")
        c = ModelCache(text, 4, 16, 2, torch.float16, "cpu", kv_dtype=torch.int8)
        assert c.kv_groups["local"].k.shape == (1, 3, 32 + WINDOW_SLACK, 2, 8)
        assert c.kv_groups["local"].k_scale.shape == (1, 3, 32 + WINDOW_SLACK, 2)
        assert c.kv_groups["global"].k.shape == (2, 5, 16, 1, 8)
        assert c.kv_groups["index"].v is None and c.kv_groups["index"].k.dtype == torch.float16
        views = c.kv_groups["index"].views()
        assert views[2].data_ptr() == views[1].data_ptr()
        assert c.state_groups["rec"].data.shape == (1, 3, 2, 4, 4)
        assert c.slot_data["tokens"].shape == (3, 2)
        c.kv_groups["local"].k[0, 1].fill_(5)
        c.slot_data["tokens"][1].fill_(7)
        c.copy_slot(1, 0)
        assert bool((c.kv_groups["local"].k[0, 0] == 5).all()) and bool((c.slot_data["tokens"][0] == 7).all())
        assert c.nbytes() == sum(t.numel() * t.element_size() for t, _ in c.block_tensors() + c.slot_tensors())
    finally:
        families._FAMILIES.pop()


def test_folder_config_of_a_family_without_config_json(tmp_path):
    """A family that reads its own files (as Mistral's params.json): load_config takes its raw configuration."""
    import json

    class Params(families.Family):
        name = "params"

        def folder_config(self, path):
            f = path / "params.json"
            return json.loads(f.read_text()) | {"architectures": ["ParamsModel"]} if f.is_file() else None

        def recognizes(self, raw):
            return "ParamsModel" in (raw.get("architectures") or [])

        def parse(self, raw, path, generation, yarn_factor):
            return dataclasses.replace(parse_config(qwen_dense()), path=path, architecture="ParamsModel")

    (tmp_path / "params.json").write_text(json.dumps({"dim": 64}))
    families.families()
    families._FAMILIES.append(Params())
    try:
        assert load_config(tmp_path).architecture == "ParamsModel"
    finally:
        families._FAMILIES.pop()


QWEN_TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
                 "{% if add_generation_prompt %}<|im_start|>assistant\n"
                 "{% if (enable_thinking if enable_thinking is defined else DEFAULT) %}<think>\n"
                 "{% else %}<think>\n\n</think>\n\n{% endif %}{% endif %}")
"""A Qwen chat template whose thinking default is DEFAULT (true or false) when the request does not set
enable_thinking; thinking off closes the thinking block in the prompt."""


def qwen_folder(tmp_path, default: str):
    """A qwen3_5 folder (config.json, a small tokenizer, QWEN_TEMPLATE with thinking default `default`) and its chat
    setup."""
    import json

    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=300, special_tokens=["<|im_start|>", "<|im_end|>", "<think>", "</think>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(["hello world, the user asks and the assistant answers"] * 20, trainer)
    tok.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "chat_template.jinja").write_text(QWEN_TEMPLATE.replace("DEFAULT", default))
    (tmp_path / "config.json").write_text(json.dumps(qwen_dense()))
    cfg = load_config(tmp_path)
    return families.of(cfg).chat(tmp_path, cfg)


def test_a_qwen_template_that_defaults_to_thinking_off_gives_the_reply_as_content(tmp_path):
    """Thinking is on when the rendered prompt ends in an open thinking block, not by the request's options alone: a
    template whose default is thinking off (some fine-tunes, for example a 2B distill of Qwen3.8) closes the block when
    the request does not set enable_thinking, so the reply is content; enable_thinking true opens it."""
    setup = qwen_folder(tmp_path, "false")
    hello = [{"role": "user", "content": "hello"}]
    ids, thinking = setup.prompt(hello, None, {}, False)
    assert not thinking
    assert setup.tokenizer.decode(ids, skip_special_tokens=False).endswith("<think>\n\n</think>\n\n")
    assert setup.prompt(hello, None, {"enable_thinking": True}, False)[1]
    assert not setup.prompt(hello, None, {"enable_thinking": False}, False)[1]
    d = setup.parser(False, None).feed("391", final=True)
    assert d.content == "391" and not d.reasoning


def test_qwen_chat_setup_renders_the_template_and_parses_replies(tmp_path):
    """The qwen family's chat handling for a folder with a chat template: the prompt ids are the tokens of the
    rendered template, thinking follows enable_thinking, and the parser splits reasoning, content and tool calls."""
    import json

    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=300, special_tokens=["<|im_start|>", "<|im_end|>", "<think>", "</think>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(["hello world, the user asks and the assistant answers"] * 20, trainer)
    tok.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "chat_template.jinja").write_text(QWEN_TEMPLATE.replace("DEFAULT", "true"))
    (tmp_path / "config.json").write_text(json.dumps(qwen_dense()))
    cfg = load_config(tmp_path)
    setup = families.of(cfg).chat(tmp_path, cfg)
    ids, thinking = setup.prompt([{"role": "user", "content": "hello"}], None, {}, False)
    assert thinking
    assert setup.tokenizer.decode(ids, skip_special_tokens=False) == \
        "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n"
    assert not setup.prompt([{"role": "user", "content": "hello"}], None, {"enable_thinking": False}, False)[1]
    parser = setup.parser(True, [{"type": "function", "function": {"name": "f", "parameters": {}}}])
    d = parser.feed("why</think>\n\nso <tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n"
                    "</tool_call>", final=True)
    assert d.reasoning == "why" and d.content.strip() == "so" and d.tool_calls[0].name == "f"
    assert setup.closing[1] == tok.token_to_id("</think>")
