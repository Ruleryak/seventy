"""The control panel's Models page: the catalog by family tab, the plan of each GPU count, the default drafter, the
Hub search and the check of a folder before it is added.

The checkpoint folders are skeletons of the checkpoints in the Hugging Face cache (test_panel_families.skeleton). A
test skips when its checkpoint is not in the cache. The Hub is a stand-in: no request leaves the machine."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from test_panel_families import (DSPARK, INKLING, MINICPM5, NANO, V100_16_CUDA, V100_CUDA, fake_inventory,
                                 skeleton)

from seventy import families
from seventy.panel import hardware, models, planner

LOCAL = "http://127.0.0.1:8270"
"""The base URL of the panel test clients: the panel without a token answers requests to this machine only."""


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """An empty Hugging Face cache for the scan."""
    root = tmp_path / "hub"
    root.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(root))
    return root


def hub_config(**text) -> dict:
    """A config.json of a small qwen3_5 checkpoint as the Hub serves it."""
    t = {"model_type": "qwen3_5_text", "attn_output_gate": True, "head_dim": 256, "hidden_act": "silu",
         "hidden_size": 1024, "intermediate_size": 4096, "layer_types": ["linear_attention"] * 3 + ["full_attention"],
         "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 4,
         "linear_num_value_heads": 8, "linear_value_head_dim": 128, "max_position_embeddings": 262144,
         "num_attention_heads": 8, "num_hidden_layers": 4, "num_key_value_heads": 4, "rms_norm_eps": 1e-6,
         "rope_parameters": {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25,
                             "mrope_section": [11, 11, 10], "mrope_interleaved": True},
         "vocab_size": 4096, "dtype": "bfloat16"}
    t.update(text)
    return {"architectures": ["Qwen3_5ForCausalLM"], "text_config": t}


def test_the_token_estimate_of_each_gpu_count_gives_the_counts_that_fit():
    """fit_tokens has one estimate per GPU count of the machine; fits lists the counts with at least 1024 tokens."""
    small = models.classify(hub_config(), "r", "r", 10 << 30, True, gpu_bytes=V100_CUDA, gpu_count=4)
    big = models.classify(hub_config(), "r", "r", 52 << 30, True, gpu_bytes=V100_CUDA, gpu_count=4)
    assert sorted(small.details["fit_tokens"]) == ["1", "2", "3", "4"]
    assert big.details["fit_tokens"]["1"] < 1024 <= big.details["fit_tokens"]["2"]
    assert big.details["fits"] == [2, 3, 4]
    assert small.details["fit_tokens"]["4"] >= small.details["fit_tokens"]["1"] > 0
    assert models.classify(hub_config(), "r", "r", 10 << 30, True).details["fit_tokens"] is None


def test_every_catalog_entry_has_a_tab_a_model_and_a_label():
    """Each recommended build, drafter and loop adapter names a tab of CATALOG_TABS, its model and a label; each tab
    has builds; within a model, the official checkpoint comes before its GGUF builds; keys are unique."""
    tabs = [t["tab"] for t in models.CATALOG_TABS]
    every = models.RECOMMENDED + models.RECOMMENDED_DRAFTERS + models.RECOMMENDED_ADAPTERS
    assert all(r["tab"] in tabs and r["model"] and r["label"] for r in every)
    assert len({r["key"] for r in every}) == len(every)
    assert {r["tab"] for r in models.RECOMMENDED} == set(tabs)
    for model in {r["model"] for r in models.RECOMMENDED}:
        builds = [r for r in models.RECOMMENDED if r["model"] == model]
        firsts = [i for i, r in enumerate(builds) if not r["variant"]]
        assert not firsts or firsts[0] == 0, model
    assert {r["model"] for r in models.RECOMMENDED_DRAFTERS} <= {r["model"] for r in models.RECOMMENDED}


def test_every_recommended_build_has_shipped_facts():
    """Every recommended build has GPU columns before a download (the facts of catalog_facts.json, made by
    make_catalog_facts.py; MiniCPM5-2B and Flash-Next had none and showed "not known before a
    check"). On four 32 GB GPUs each GGUF build of Inkling 2 Mini and MiniCPM5 fits one GPU (tight: less than the
    full context), Flash-Next NVFP4 needs 3, or 1 or 2 with a share of its experts in host memory (its routed_size
    from the local copy), and its Coder GGUF fits one GPU."""
    for r in models.RECOMMENDED:
        rows = models.catalog_rows(r, V100_CUDA, 4)
        assert rows is not None, r["key"]
        if r["tab"] in ("inkling", "minicpm5") and r["variant"]:
            assert rows[0]["state"] in ("yes", "tight"), (r["key"], rows[0])
    by_key = {r["key"]: models.catalog_rows(r, V100_CUDA, 4) for r in models.RECOMMENDED}
    assert [x["state"] for x in by_key["flash-next"]][:2] == ["ram", "ram"] and by_key["flash-next"][2]["state"] != "no"
    assert by_key["flash-next-coder"][0]["state"] in ("yes", "tight", "ram")


def test_a_gguf_repository_without_a_base_model_takes_the_base_of_its_catalog_entry(monkeypatch, tmp_path):
    """openbmb's MiniCPM5-2B GGUF card names no base model: the check reads the configuration of the base model
    that its catalog entry names."""
    import huggingface_hub

    entry = next(r for r in models.RECOMMENDED if r.get("base"))
    asked = []

    class Api:
        def __init__(self, **kw):
            pass

        def model_info(self, repo, revision=None, files_metadata=False):
            asked.append(repo)
            names = {entry["repo"]: [f"x-{entry['variant']}.gguf"], entry["base"]: ["config.json"]}[repo]
            return type("I", (), {"siblings": [type("S", (), {"rfilename": n, "size": 10})() for n in names],
                                  "card_data": None})()

    class Fs:
        def __init__(self, **kw):
            pass

        def read_text(self, path):
            if path == f"{entry['base']}/config.json":
                return json.dumps(hub_config())
            raise FileNotFoundError(path)

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", Fs)
    monkeypatch.setattr(models, "_remote_headers", lambda fs, paths, tell: {p: ValueError("x") for p in paths})
    info = models.check_remote(entry["repo"], only=entry["variant"])
    assert info.details["base_model"] == entry["base"]
    assert not any("base model" in r for r in info.reasons)


def test_a_gguf_repository_of_a_dspark_drafter_is_checked_as_a_drafter(monkeypatch):
    """openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF holds one DSpark drafter file and no model variant: the check reads the
    header of that file only and gives a DSpark drafter (gguf_drafter.config_from); a drafter that seventy does not
    read (Inkling's, with a Markov context) is not ok, with the reason."""
    import huggingface_hub

    class Api:
        def __init__(self, **kw):
            pass

        def model_info(self, repo, revision=None, files_metadata=False):
            names = ["MiniCPM5-15B-A2.5B-DSpark.gguf", "README.md"]
            return type("I", (), {"siblings": [type("S", (), {"rfilename": n, "size": 10})() for n in names],
                                  "card_data": None})()

    class Fs:
        def __init__(self, **kw):
            pass

        def read_text(self, path):
            raise FileNotFoundError(path)

    a = "dflash."
    meta = {"general.architecture": "dflash", a + "block_count": 5, a + "embedding_length": 2048,
            a + "feed_forward_length": 8192, a + "attention.head_count": 32, a + "attention.head_count_kv": 2,
            a + "attention.key_length": 128, a + "rope.freq_base": 5000000.0,
            a + "attention.layer_norm_rms_epsilon": 1e-06, a + "block_size": 7, a + "target_layers": [2, 8, 14, 20, 26],
            a + "has_confidence_head": True, "tokenizer.ggml.mask_token_id": 5}
    tensors = [("markov_w1.weight", (256, 130560), "BF16"), ("conf_proj.weight", (2304, 1), "BF16")]
    read = []

    def headers(fs, paths, tell):
        read.extend(paths)
        return {p: (meta, tensors) for p in paths}

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", Fs)
    monkeypatch.setattr(models, "_remote_headers", headers)
    info = models.check_remote("openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF")
    assert read == ["openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF/MiniCPM5-15B-A2.5B-DSpark.gguf"]
    assert info.ok and info.kind == "drafter" and info.details["method"] == "DSpark"
    assert info.details["drafts"] == 7 and info.details["target_layers"] == [1, 7, 13, 19, 25]
    meta[a + "has_markov_context"] = True
    other = models.check_remote("openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF")
    assert not other.ok and any("mtp" in r for r in other.reasons)


def test_the_default_drafter_follows_the_family_order_and_the_paired_models():
    """MTP first for a family that lists it first; a DSpark drafter that fits a MiniCPM5 model; a drafter with
    default_with is the default only for the models that it names; no drafter: None."""
    def target(path, name, family_order, mtp=False):
        return models.ModelInfo(path, name, "target", True, 1, [], {"drafter_order": family_order, "mtp": mtp})

    def drafter(path, method, targets, default_with=None):
        return models.ModelInfo(path, path, "drafter", True, 1, [],
                                {"method": method, "targets": targets, "default_with": default_with})

    nano = target("/n", "mistralai/Nano", ["MTP", "DFlash2", "DSpark"], mtp=True)
    cpm = target("/c", "openbmb/MiniCPM5", ["DSpark", "DFlash2", "MTP"])
    qwen = target("/q", "other/Qwen4", ["DFlash2", "DSpark", "MTP"], mtp=True)
    paired = drafter("/d", "DFlash2", ["/q"], default_with=("RadixArk/Qwen4-35B-A3B-NVFP4",))
    found = [nano, cpm, qwen, drafter("/s", "DSpark", ["/c"]), paired]
    assert models.default_drafter(nano, found) == "mtp"
    assert models.default_drafter(cpm, found) == "/s"
    assert models.default_drafter(qwen, found) == "mtp"
    assert models.default_drafter(target("/x", "x", ["DSpark"]), found) is None


def test_the_plan_of_each_gpu_count(cache, tmp_path, monkeypatch):
    """MiniCPM5 BF16: one GPU holds less than one full request, two hold several; Inkling splits over 1 to 4 GPUs
    (on 3 its 8 KV heads split 3, 3 and 2), with more KV tokens on more GPUs; Nano fits one GPU only with more than
    half of its experts in host memory (the engine ran Mistral's checkpoint on one GPU with 0.8), does not fit one
    8 GB GPU at all, and without that choice (experts that cannot stay in host memory) it is "no"; the rows go up to
    the machine's GPU count."""
    cpm, inkling, nano = skeleton(MINICPM5, cache), skeleton(INKLING, cache), skeleton(NANO, cache)
    inv = fake_inventory()
    rows = planner.count_plans(str(cpm), None, inv)
    assert [r["gpus"] for r in rows] == [1, 2, 3, 4]
    assert rows[0]["state"] == "tight" and rows[0]["tokens"] < rows[0]["max_len"]
    assert rows[1]["state"] == "yes" and rows[1]["tokens"] > rows[1]["max_len"] and rows[1]["source"] == "estimate"
    assert rows[3]["tokens"] > rows[1]["tokens"]
    split = planner.count_plans(str(inkling), None, inv)
    assert [r["state"] for r in split][1:] == ["yes"] * 3
    assert split[1]["tokens"] < split[2]["tokens"] < split[3]["tokens"]
    ram = planner.count_plans(str(nano), "mtp", fake_inventory(2))
    assert len(ram) == 2 and ram[0]["state"] == "ram" and ram[0]["offload"] > 0.5
    small = planner.count_plans(str(nano), "mtp", fake_inventory(2, 8 << 30))
    assert small[0]["state"] == "no" and "no room" in small[0]["note"]
    monkeypatch.setattr(planner.memory, "can_offload", lambda cfg, path: False)
    no = planner.count_plans(str(nano), "mtp", fake_inventory(2))
    assert len(no) == 2 and no[0]["state"] == "no" and "no room" in no[0]["note"]
    assert planner.count_plans(str(tmp_path / "none"), None, inv)[0]["state"] == "no"
    assert "host" not in no[0] and all(r["host"] == sum(r["host_parts"].values()) > 0 for r in split[1:])
    assert all(r["host_parts"]["experts"] == 0 and r["host_parts"]["tables"] == 0 for r in split[1:])


def test_the_host_memory_column():
    """planner.host_fit: the least and the most host memory of the counts that run a build, and the state of the
    least against the free host memory: at most half of it fits, more is tight, more than the free memory less
    HOST_SPARE is no; no count that runs the build gives None."""
    gib = 2**30
    rows = [{"gpus": 1, "state": "no"},
            {"gpus": 2, "state": "ram", "host": 30 * gib, "host_parts": {"experts": 29 * gib}},
            {"gpus": 4, "state": "yes", "host": 2 * gib, "host_parts": {"prefix_cache": 2 * gib}}]
    h = planner.host_fit(rows, 100 * gib)
    assert (h["least"], h["most"], h["state"]) == (2 * gib, 30 * gib, "yes")
    assert [r["gpus"] for r in h["rows"]] == [2, 4]
    assert planner.host_fit(rows[1:2], 50 * gib)["state"] == "tight"
    assert planner.host_fit(rows[1:2], 32 * gib)["state"] == "no"
    assert planner.host_fit(rows[:1], 100 * gib) is None and planner.host_fit(rows[2:], 0)["state"] is None


def test_catalog_rows_count_host_memory():
    """The catalog rows of Qwen4 builds count their n-gram tables in host memory (catalog fact host_table), every
    row that runs a build counts the smallest prefix cache in host memory, and a share of experts in host memory that
    the free host memory does not hold leaves the count "no" with that reason."""
    gpu16, gpu32, gib = V100_16_CUDA, V100_CUDA, 2**30
    radix = next(r for r in models.RECOMMENDED if r["key"] == "qwen4-35b-a3b-nvfp4")
    rows = models.catalog_rows(radix, gpu32, 4, 100 * gib)
    assert all(r["host_parts"]["tables"] == 20480458752 and r["host_parts"]["prefix_cache"] > 0
               for r in rows if r["state"] != "no")
    entry = next(e for e in models.recommended([], None, gpu32, 4, 100 * gib) if e.get("key") == "qwen4-35b-a3b-nvfp4")
    assert entry["host"]["state"] == "yes" and entry["host"]["least"] > 19 * gib
    assert models.recommended([], None, gpu32, 4, 30 * gib)[0] is not None
    nano = next(r for r in models.RECOMMENDED if r["repo"] == NANO)
    roomy = models.catalog_rows(nano, gpu16, 4, 100 * gib)
    assert roomy[3]["state"] == "ram" and roomy[3]["host_parts"]["experts"] > 10 * gib
    short = models.catalog_rows(nano, gpu16, 4, 12 * gib)
    assert short[3]["state"] == "no" and "more than is free" in short[3]["note"]


def test_a_model_whose_experts_can_stay_in_host_memory_shows_the_share_that_fits(monkeypatch, cache):
    """A count whose GPUs do not hold the model, but hold it with a share of the experts in host memory, is "ram"
    with the smallest share of planner.OFFLOAD_SHARES that does (here every share: 5 %)."""
    cpm = skeleton(MINICPM5, cache)
    real = planner.plan

    def plan(s, *a, **k):
        p = real(s, *a, **k)
        if not s.expert_offload:
            p = {**p, "ok": False, "errors": ["the GPUs have no room left for a KV cache with these settings"]}
        return p

    monkeypatch.setattr(planner, "plan", plan)
    monkeypatch.setattr(planner.memory, "can_offload", lambda cfg, path: True)
    rows = planner.count_plans(str(cpm), None, fake_inventory(1))
    assert rows[0]["state"] == "ram" and rows[0]["offload"] == planner.OFFLOAD_SHARES[0] == 0.05
    assert "5%" in rows[0]["note"]


def test_a_tiny_kv_cache_shows_a_share_of_experts_in_host_memory(monkeypatch, cache):
    """A count that holds the model with a tiny KV cache (Mistral 5 Nano GGUF with MTP on two 32 GB GPUs: the engine
    started with 14,784 tokens) is "ram" with the smallest share that gives at least planner.TINY_KV_TOKENS, and its
    note gives the tokens without offload; a share that gives no more keeps the plain row."""
    cpm = skeleton(MINICPM5, cache)
    real = planner.plan

    def plan(s, *a, **k):
        p = real(s, *a, **k)
        return {**p, "kv_tokens": 14_784 if not s.expert_offload else (40_000 if s.expert_offload < 0.5 else 900_000)}

    monkeypatch.setattr(planner, "plan", plan)
    monkeypatch.setattr(planner.memory, "can_offload", lambda cfg, path: True)
    row = planner.count_plans(str(cpm), None, fake_inventory(1))[0]
    assert row["state"] == "ram" and row["offload"] == 0.5 and row["tokens"] == 900_000
    assert "without them the KV cache holds 14,784 tokens" in row["note"]
    monkeypatch.setattr(planner, "plan", lambda s, *a, **k: {**real(s, *a, **k), "kv_tokens": 14_784})
    assert planner.count_plans(str(cpm), None, fake_inventory(1))[0]["offload"] == 0.0
    gguf = next(r for r in models.RECOMMENDED if r.get("key") == "nano-mxfp4")
    rows = models.catalog_rows(gguf, V100_CUDA, 4)
    assert rows[1]["state"] == "ram" and "without them the KV cache holds" in rows[1]["note"]
    smallest_share_of(gguf, V100_CUDA, 2, rows[1])


def smallest_share_of(build: dict, gpu_bytes: int, gpus: int, row: dict, drafted: bool = True) -> None:
    """row's share of experts in host memory is the smallest of planner.OFFLOAD_SHARES that gives the catalog estimate
    of build planner.TINY_KV_TOKENS on the row's GPU count (of gpus), and row has the tokens of that share; drafted
    False: the estimate without the build's drafter (a row with drafter_left_out)."""
    share, n = row["offload"], row["gpus"]
    tokens = models._catalog_parts(build)[3]
    at = lambda x: tokens(gpu_bytes, gpus, x, drafted)[n]
    assert share in planner.OFFLOAD_SHARES and row["tokens"] == at(share) >= planner.TINY_KV_TOKENS, row
    assert share == planner.OFFLOAD_SHARES[0] or at(round(share - 0.05, 2)) < planner.TINY_KV_TOKENS, row


def test_the_catalog_estimate_takes_the_planner_rules_with_the_facts():
    """models.fit_tokens takes the rules of the plan (planner.kv_plan, memory.offload_terms), not copies of them: the
    experts in host memory move in whole experts per GPU (round(experts per GPU x share), as moe.MoE counts them),
    so two shares that give the same count on 2 GPUs (Mistral 5 Nano UD-Q3_K_XL: 512 experts, 256 per GPU; 0.300 and
    0.301 both move 77) give the same tokens and 0.32 (82) more; an MTP drafter in a file of its own counts its
    context rings per state slot and its captured features (rings), and a drafter that every GPU holds whole
    (mtp_whole) its bytes on each GPU; a family with prefill banks needs the bank_arrays fact for an estimate with
    experts in host memory (no average layer)."""
    facts = models.catalog_facts()
    nano = facts["entries"]["nano-ud-q3"]
    cfg = models.parse_config(facts["configs"][nano["config"]])
    at = lambda share: models.fit_tokens(cfg, nano["gpu_size"], V100_CUDA, 2, nano["routed_size"], share, True)[2]
    assert at(0.300) == at(0.301) < at(0.32)
    ink = facts["entries"]["inkling-2-mini-q4km"]
    icfg = models.parse_config(facts["configs"][ink["config"]])
    base = dict(gguf=True, mtp=500 << 20)
    plain = models.fit_tokens(icfg, ink["gpu_size"], V100_CUDA, 2, **base)
    ringed = models.fit_tokens(icfg, ink["gpu_size"], V100_CUDA, 2, **base, rings=4 << 20)
    whole = models.fit_tokens(icfg, ink["gpu_size"], V100_CUDA, 2, **base, mtp_whole=True)
    assert ringed[1] < plain[1] and ringed[2] < plain[2] and whole[2] < plain[2] and whole[1] == plain[1]
    with pytest.raises(ValueError, match="bank_arrays"):
        models.fit_tokens(icfg, ink["gpu_size"], V100_CUDA, 2, ink["routed_size"], 0.5, True)
    assert models.fit_tokens(icfg, ink["gpu_size"], V100_CUDA, 2, ink["routed_size"], 0.5, True,
                             bank_arrays=ink["bank_arrays"])[2] > plain[2]


def test_the_rows_find_the_share_of_experts_in_host_memory_that_the_needs_texts_name():
    """The rows search the shares of experts in host memory from 5 % to 95 % in steps of 5 %, as the Start page's
    slider: Mistral 5 Nano's checkpoint on one 32 GB GPU (its needs text: 1 GPU with --expert-offload 0.75) and
    unsloth's UD-Q3_K_XL on one (1 GPU with --expert-offload 0.55) run with a share above 0.5, and the row says so
    with the smallest share that gives a KV cache of planner.TINY_KV_TOKENS."""
    gpu32 = V100_CUDA
    for key in ("nano", "nano-ud-q3"):
        build = next(r for r in models.RECOMMENDED if r.get("key") == key)
        row = models.catalog_rows(build, gpu32, 4)[0]
        assert row["state"] == "ram" and row["offload"] > 0.5, (key, row)
        smallest_share_of(build, gpu32, 1, row)


BANK_STARTS = {("minicpm5-15b-q4", 0.5): 391_977_984, ("minicpm5-15b-q4", 0.9): 648_995_840,
               ("minicpm5-15b-q8", 0.5): 642_063_360, ("minicpm5-15b-q8", 0.9): 1_063_199_744}
"""The prefill banks of engine starts on one GPU (Engine load group load:prefill_banks) by (catalog key, share of the
experts in host memory): starts of openbmb's GGUF Q4_K_M and Q8_0 builds on a V100 of 2026-12-21."""


def test_catalog_banks_and_host_buffers_come_from_the_catalog_facts():
    """The catalog sizes the prefill banks of a build with experts in host memory from the largest layer of each bank
    array (catalog fact bank_arrays, memory.catalog_bank_bytes), as the plan and the engine do (memory.
    prefill_bank_bytes): within 32 KiB of engine starts (BANK_STARTS), where the average layer gave 3.6 % (Q8_0) and
    10 % (Q4_K_M) less. Each build with routed_size whose family keeps prefill banks has the fact, each GGUF build of a
    family that keeps its embedding table in host memory has host_embed, and the rows count that table and the logits
    buffer as the engine's buffers (memory.host_memory)."""
    from seventy import families, memory

    facts = models.catalog_facts()
    for entry in models.RECOMMENDED:
        own = facts["entries"].get(entry["key"]) or {}
        cfg = models.parse_config(facts["configs"][own["config"]])
        if own.get("routed_size") and families.of(cfg).prefill_banks:
            assert own.get("bank_arrays"), entry["key"]
        if entry.get("variant") and not families.of(cfg).gguf_tables_on_gpu:
            assert own.get("host_embed", 0) > 0, entry["key"]
    for (key, share), engine in BANK_STARTS.items():
        own = facts["entries"][key]
        cfg = models.parse_config(facts["configs"][own["config"]])
        assert 0 <= memory.catalog_bank_bytes(own["bank_arrays"], cfg, 1, share) - engine < 32 << 10, (key, share)
        average = 2 * int(own["routed_size"] * memory.expert_host_share(cfg, 1, share)) // cfg.text.num_layers
        assert average < 0.97 * engine, (key, share)
    cpm = next(r for r in models.RECOMMENDED if r["key"] == "minicpm5-15b-q4")
    own = facts["entries"]["minicpm5-15b-q4"]
    cfg = models.parse_config(facts["configs"][own["config"]])
    logits = memory.host_logits_bytes(cfg)
    assert 0.24 * 2**30 < logits < 0.26 * 2**30 and own["host_embed"] == 150_405_120
    rows = models.catalog_rows(cpm, V100_CUDA, 4, 100 * 2**30)
    assert all(r["host_parts"]["buffers"] == logits + own["host_embed"] for r in rows if r["state"] != "no")


def test_catalog_rows_count_the_default_drafter():
    """The catalog rows count the drafter that the Start page picks once the build and the recommended drafters of its
    model are on the machine (models.catalog_drafter): DFlash2 for Inkling 2 Mini and for the Qwen builds without a
    default_with that leaves them out, RadixArk's DFlash2 only with its NVFP4 build (unsloth's Qwen4 GGUF build takes
    its MTP file), the MTP layer of Flash-Next and Mistral 5 Nano, DSpark for MiniCPM5, none for MiniCPM5-1B. The
    drafter's bytes and context rings leave fewer KV tokens than the estimate without it."""
    names = {r["key"]: models.catalog_rows(r, V100_CUDA, 4)[3]["drafter"] for r in models.RECOMMENDED}
    assert names["inkling-2-mini"] == names["inkling-2-mini-q4km"] == "incoai/Inkling-2-Mini-DFlash2"
    assert names["qwen4-35b-a3b-nvfp4"] == "RadixArk/Qwen4-35B-A3B-Dflash2" and names["qwen4-35b-a3b"] == "MTP"
    assert names["27b"] == "incoai/Qwen3.8-27B-DFlash2"
    assert names["flash-next"] == names["flash-next-coder"] == names["nano"] == "MTP"
    assert names["minicpm5-15b-q8"] == "openbmb/MiniCPM5-15B-A2.5B-DSpark" and names["minicpm5-1b-q8"] is None
    entry = next(r for r in models.RECOMMENDED if r["key"] == "inkling-2-mini-q4")
    facts = models.catalog_facts()
    cfg = models.parse_config(facts["configs"][facts["entries"][entry["key"]]["config"]])
    plain = models.fit_tokens(cfg, facts["entries"][entry["key"]]["gpu_size"], V100_CUDA, 4, gguf=True)
    rows = models.catalog_rows(entry, V100_CUDA, 4)
    assert all(row["tokens"] < plain[row["gpus"]] for row in rows)


DRAFTER_STARTS = {
    ("inkling-2-mini", 1): 1_170_937_856, ("inkling-2-mini", 2): 695_704_064, ("qwen4-35b-a3b-nvfp4", 1): 1_058_972_160,
    ("minicpm5-15b-q4", 1): 543_435_776, ("minicpm5-2b-q8", 1): 438_455_296,
}
"""The drafter bytes on GPU 0 of engine starts with the default drafter (Engine.memory "drafter"), by (catalog key of
the target build, GPUs): starts of 2026-12-21 (incoai's Inkling DFlash2 with the official build on one and two GPUs,
RadixArk's Qwen4 DFlash2 with its NVFP4 build: both with the FP8 copy of the target's FP16 head; openbmb's DSpark
drafters with GGUF builds, whose heads stay in their GGUF blocks)."""


def test_the_drafter_takes_the_bytes_that_engine_starts_measured():
    """The catalog counts a DFlash2 or DSpark drafter at memory.drafter_gpu_bytes of its config for each GPU count
    (models.catalog_drafter per_gpu): within 0.01 % of the drafter bytes of engine starts (DRAFTER_STARTS), where the
    files count 0.99 GB for 1.17 GB (Inkling DFlash2), 0.79 GB for 1.06 GB (Qwen4 DFlash2) and 0.86 and 0.65 GB for
    0.54 and 0.44 GB (DSpark). On more GPUs each GPU keeps the whole codebooks or Markov head and its share of the
    rest, so the bytes per GPU fall more slowly than one over the GPU count. A build whose head is FP16 adds the FP8
    copy of it (MiniCPM5's BF16 build: 130,560 x 2,048 bytes and the row scales more than its GGUF build)."""
    facts = models.catalog_facts()
    entry = lambda key: next(r for r in models.RECOMMENDED if r["key"] == key)
    config = lambda key: models.parse_config(facts["configs"][facts["entries"][key]["config"]])
    for (key, n), measured in DRAFTER_STARTS.items():
        chosen = models.catalog_drafter(entry(key), config(key))
        assert abs(chosen["per_gpu"][n] - measured) < 1e-4 * measured, (key, chosen["per_gpu"][n], measured)
        assert chosen["bytes"] == chosen["per_gpu"][1]
        assert measured / 4 < chosen["per_gpu"][4] < chosen["per_gpu"][2] < chosen["per_gpu"][1]
    official = models.catalog_drafter(entry("minicpm5-15b"), config("minicpm5-15b"))
    gguf = models.catalog_drafter(entry("minicpm5-15b-q4"), config("minicpm5-15b-q4"))
    assert official["per_gpu"][1] - gguf["per_gpu"][1] == 130_560 * 2048 + 130_560 * 4


CATALOG_STARTS = {
    ("inkling-2-mini", 1, 0.0, 32): (91_760, 0),
    ("inkling-2-mini", 2, 0.0, 32): (1_603_088, 0),
    ("inkling-2-mini", 3, 0.0, 32): (2_682_880, 0),
    ("inkling-2-mini", 4, 0.0, 32): (4_683_824, 0),
    ("inkling-2-mini-nvfp4", 1, 0.0, 32): (318_208, 0),
    ("inkling-2-mini-nvfp4", 2, 0.0, 32): (1_832_672, 0),
    ("inkling-2-mini-q4", 1, 0.0, 32): (319_136, 0),
    ("inkling-2-mini-q4", 2, 0.0, 32): (1_824_736, 0),
    ("inkling-2-mini-q4", 3, 0.0, 32): (2_904_864, 0),
    ("inkling-2-mini-q4", 4, 0.0, 32): (4_938_016, 0),
    ("inkling-2-mini-q4km", 1, 0.0, 32): (304_176, 0),
    ("minicpm5-15b", 1, 0.0, 32): (33_712, 0),
    ("minicpm5-15b", 2, 0.0, 32): (2_053_200, 0),
    ("minicpm5-15b", 3, 0.0, 32): (2_724_640, 0),
    ("minicpm5-15b", 4, 0.0, 32): (3_082_976, 0),
    ("minicpm5-15b-q4", 1, 0.0, 32): (1_347_552, 0),
    ("minicpm5-15b-q8", 1, 0.0, 32): (901_280, 0),
    ("minicpm5-1b-q8", 1, 0.0, 32): (2_496_704, 0),
    ("minicpm5-2b-q8", 1, 0.0, 32): (1_260_000, 0),
    ("nano", 1, 0.75, 32): (291_248, 0),
    ("nano", 2, 0.25, 32): (592_944, 0),
    ("nano", 3, 0.0, 32): (1_367_856, 0),
    ("nano", 4, 0.0, 32): (2_296_400, 0),
    ("nano-mxfp4", 2, 0.25, 32): (1_049_840, 0),
    ("nano-mxfp4", 3, 0.0, 32): (1_680_208, 0),
    ("nano-mxfp4", 4, 0.0, 32): (2_538_704, 0),
    ("nano-ud-iq2", 1, 0.25, 32): (554_432, 0),
    ("nano-ud-iq2", 2, 0.0, 32): (2_276_240, 0),
    ("nano-ud-iq2", 3, 0.0, 32): (3_148_368, 0),
    ("nano-ud-iq2", 4, 0.0, 32): (3_636_656, 0),
    ("nano-ud-q3", 2, 0.3, 32): (1_452_176, 0),
    ("nano-ud-q3", 3, 0.0, 32): (1_822_848, 0),
    ("nano-ud-q3", 4, 0.0, 32): (2_657_056, 0),
    ("qwen4-35b-a3b-nvfp4", 1, 0.0, 32): (282_528, 0),
    ("qwen4-35b-a3b-nvfp4", 2, 0.0, 32): (2_495_488, 0),
    ("qwen4-35b-a3b-nvfp4", 4, 0.0, 32): (6_504_704, 0),
    ("qwen4-35b-a3b", 1, 0.0, 32): (331_696, 0),
    ("qwen4-35b-a3b", 2, 0.0, 32): (2_406_512, 0),
    ("qwen4-35b-a3b", 4, 0.0, 32): (6_157_408, 0),
    ("27b", 1, 0.0, 32): (103_344, 0),
    ("27b", 2, 0.0, 32): (941_008, 0),
    ("27b", 3, 0.0, 32): (1_161_792, 0),
    ("27b", 4, 0.0, 32): (2_708_768, 0),
}
"""KV tokens per GPU of engine starts with the catalog's settings (the default drafter, 8 streams, the model's
context) and the memory that another program held on one of their GPUs (bytes), by (catalog key, GPUs, share of
experts in host memory, GPU memory GiB), on V100-SXM2 32 GB: the 2026-12-26 starts of the 2.1.0 engine of every
recommended build of Inkling 2 Mini and MiniCPM5 and of Mistral's Nano checkpoint (1 to 4 GPUs) and its MXFP4 build
on 4 GPUs, the dense weights of Nano as FP16 copies of their masters (the default); the 2026-12-22 starts of the other
Nano builds (the dense weights in FP8 blocks); the 2026-12-25 starts of Qwen4-35B-A3B NVFP4 with RadixArk's DFlash2,
UD-Q4_K_XL with its MTP file and Qwen3.8 27B QUASAR NVFP4 with incoai's DFlash2 (FIRST_PLAN_STARTS of
test_panel_families). The rows whose engine keeps state slots for the checkpoints of long prompts
(memory.checkpoint_slots: a KV cache past one request at the full context) are starts of 2026-12-28 with those slots,
all builds at the catalog's default settings; the other rows keep no such slot, so their starts stand. The one-GPU
rows of unsloth's Qwen4-35B-A3B UD-Q4_K_XL with its MTP file, unsloth's Inkling 2 Mini UD-Q4_K_XL and
MiniCPM5-15B-A2.5B Q8_0 with the catalog's drafters are 2026-12-31 starts of the code whose MoE layers keep the pair
stages in one buffer (moe.prompt_rows), with the allocator margin of this code (memory.fragmentation_term)."""

RESERVE_SLACK = {"inkling2": (0.26, 0.07), "minicpm5": (0.04, 0.04), "nemochonk": (0.2, 0.2), "qwen": (0.1, 0.1)}
"""The most that the reserve estimate may exceed the measured reserve (GiB, on one GPU and on more), as the tests of
test_panel_families hold it per family (MiniCPM5-2B: 0.11, its CUDA graphs are smaller than the 15B model's)."""


def catalog_gap(build: dict, gpus: int, offload: float, gpu_bytes: int, tokens: int, held: int,
                monkeypatch) -> tuple[float, float]:
    """(MiB per GPU that the catalog estimate of build keeps beyond the engine start's KV cache (tokens, and the held
    memory as KV tokens), the most it may keep): the start overhead table's spread for the build's family, GPU count
    and drafter class (memory.start_overhead: the estimate takes the most of the measured starts), the reserve
    estimate's slack (RESERVE_SLACK) and 64 MiB for the weights and state estimates (within 50 and 28 MiB of these
    starts)."""
    from seventy import memory

    seen = {}
    real = planner.kv_plan

    def spy(s, cfg, tp, *a):
        out = real(s, cfg, tp, *a)
        seen[tp] = (cfg, out[0])
        return out

    monkeypatch.setattr(planner, "kv_plan", spy)
    estimate = models.catalog_tokens(build, gpu_bytes, 4, offload)[gpus]
    monkeypatch.setattr(planner, "kv_plan", real)
    cfg, plan = seen[gpus]
    per_token = plan.kv_per_block / 16
    gap = (tokens + held / per_token - estimate) * per_token / 2**20
    chosen = models.catalog_drafter(build, cfg)
    kind = "mtp" if chosen.get("method") == "MTP" else "draft" if chosen else "none"
    family = families.of(cfg)
    spread = memory.start_overhead(family.name, gpus, kind)
    slack = RESERVE_SLACK.get(family.name, RESERVE_SLACK["minicpm5"])[gpus > 1]
    if family.name in ("minicpm5", "llama") and not cfg.text.is_moe and cfg.text.hidden_size >= 2048:
        slack = 0.11
    return gap, (spread.most - spread.least) / 2**20 + slack * 1024 + 64


@pytest.mark.parametrize("start", list(CATALOG_STARTS))
def test_the_catalog_holds_every_measured_start(start, monkeypatch):
    """The catalog estimate of every recommended build (models.catalog_tokens with its default drafter) never gives more
    KV cache than the engine start of the same build, GPU count, share of experts in host memory and GPU size
    (CATALOG_STARTS, with the memory that another program held), and keeps at most the spread of the measured start
    overheads, the reserve estimate's slack and 64 MiB more (catalog_gap): 33 starts on 1 to 4 GPUs of 32 GB, 6 of Qwen4
    and 4 of Qwen3.8 27B, each start a case of its own. The rows of 16 GB GPUs are estimates without a measured start.
    Before, the band was 10 % below to 5 % above (25 % below and 6 % above on a tight row), and MiniCPM5-15B-A2.5B with
    BF16 experts on 2 GPUs was 0.26 % above its start."""
    key, gpus, offload, gib = start
    tokens, held = CATALOG_STARTS[start]
    build = next(r for r in models.RECOMMENDED if r.get("key") == key)
    gap, most = catalog_gap(build, gpus, offload, V100_CUDA if gib == 32 else V100_16_CUDA, tokens, held,
                            monkeypatch)
    assert 0 <= gap <= most, (key, gpus, offload, gib, round(gap), round(most))


def test_the_catalog_of_the_flash_next_coder_counts_its_experts_and_its_mtp_drafter(monkeypatch):
    """The catalog estimate of ISTA-DASLab's Flash-Next Coder GGUF IQ1_M (256 of each layer's 512 experts: the fact
    config_overrides) with its MTP drafter (ggml-org's MTP file: the engine loads 256 of its 512 experts with
    --expert-offload, the fact mtp_size, and all 512 without, mtp_size_all and mtp_experts) counts the weights and the
    drafter that its starts on V100s of 32 GB measured (GET /info) and at most 0.3 % more: one GPU with a quarter of
    the experts in host memory (2026-12-25: 24,636,949,504 and 1,472,569,856 bytes, the drafter with the whole router
    of the MTP file; the cut router takes 2,621,440 bytes less) and 2 GPUs (2026-12-26, all 512 experts: 16,078,889,984
    and 1,443,498,496 bytes). Before, it took the base model's 512 experts and the drafter of all 512 of the MTP file
    with offload: the weights 1,042 MiB below and the drafter 1,240 MiB above the 1-GPU start."""
    seen = {}
    real = planner.kv_plan

    def spy(s, cfg, tp, gpu_bytes, used, *a):
        seen[tp] = (cfg, used)
        return real(s, cfg, tp, gpu_bytes, used, *a)

    monkeypatch.setattr(planner, "kv_plan", spy)
    build = next(r for r in models.RECOMMENDED if r.get("key") == "flash-next-coder")
    for gpus, share, measured in ((1, 0.25, 24_636_949_504 + 1_472_569_856 - 2_621_440),
                                  (2, 0.0, 16_078_889_984 + 1_443_498_496)):
        seen.clear()
        models.catalog_tokens(build, V100_CUDA, gpus, share)
        cfg, used = seen[gpus]
        assert cfg.text.num_experts == 256
        estimate = used - planner.overhead_guess(cfg, gpus, "mtp", cfg.text.max_context).most
        assert measured <= estimate <= measured * 1.003, (gpus, (estimate - measured) / 2**20)


def test_catalog_rows_offer_expert_offload_on_16_gb_gpus():
    """A recommended build with routed_size that 16 GB V100s do not hold without offload is "ram" with the smallest
    share that gives planner.TINY_KV_TOKENS, counting the MTP drafter (the default drafter of Mistral 5 Nano). A build
    without routed_size stays "no". The
    MTP drafter stays out when no share fits with it (GGUF MXFP4 on one GPU: its MTP layer holds experts of its own on
    the GPU): the row then has the smallest share without it."""
    gpu16, gpu32 = V100_16_CUDA, V100_CUDA
    nano = next(r for r in models.RECOMMENDED if r["repo"] == NANO and not r.get("variant"))
    rows = models.catalog_rows(nano, gpu16, 4)
    assert [r["state"] for r in rows] == ["no", "ram", "ram", "ram"]
    for n in (2, 3, 4):
        smallest_share_of(nano, gpu16, 4, rows[n - 1])
    assert rows[1]["drafter"] == "MTP"
    assert f"{rows[3]['offload']:.0%} of the experts in host memory" in rows[3]["note"]
    assert rows[3]["source"] == "catalog"
    gguf = next(r for r in models.RECOMMENDED if r["repo"] == NANO + "-GGUF" or r.get("key") == "nano-mxfp4")
    small = models.catalog_rows(gguf, gpu16, 4)
    assert [r["state"] for r in small] == ["ram", "ram", "ram", "ram"]
    assert small[0]["drafter"] is None and small[0]["drafter_left_out"] and planner.NO_DRAFTER_NOTE in small[0]["note"]
    smallest_share_of(gguf, gpu16, 4, small[0], drafted=False)
    assert small[1]["drafter"] == "MTP"
    smallest_share_of(gguf, gpu16, 4, small[3])
    big = models.catalog_rows(nano, gpu32, 4)
    assert [r["state"] for r in big] == ["ram", "ram", "yes", "yes"]
    smallest_share_of(nano, gpu32, 4, big[0])
    bf16 = next(r for r in models.RECOMMENDED if r["repo"] == MINICPM5 and not r.get("variant"))
    assert models.catalog_rows(bf16, gpu16, 2)[1]["state"] == "no"


class SizedHub:
    """HfApi and HfFileSystem stand-ins for check_remote: file sizes (name -> bytes) and the text of the small files
    (name -> str); nothing is written anywhere."""

    def __init__(self, sizes: dict, texts: dict):
        self.sizes, self.texts = sizes, texts

    def api(self, **kw):
        sizes = self.sizes

        class Api:
            def model_info(self, repo, revision=None, files_metadata=False):
                sib = [type("S", (), {"rfilename": k, "size": v})() for k, v in sizes.items()]
                return type("I", (), {"siblings": sib, "card_data": None, "sha": "a" * 40})()
        return Api()

    def fs(self, **kw):
        texts = self.texts

        class Fs:
            def read_text(self, path):
                return texts[path.split("/", 2)[2]]
        return Fs()


def hub_repo(monkeypatch, config: dict, names: dict, shards: int, shard_bytes: int, extra: dict = ()) -> None:
    """A Hub repository of config with an index of names (tensor -> file) over shards files of shard_bytes each,
    tokenizer.json and extra files (name -> bytes)."""
    import huggingface_hub

    sizes = {f"model-{i:05d}.safetensors": shard_bytes for i in range(1, shards + 1)}
    sizes.update({"config.json": 10, "tokenizer.json": 10, "model.safetensors.index.json": 10, **dict(extra)})
    hub = SizedHub(sizes, {"config.json": json.dumps(config), "tokenizer.json": "{}",
                           "model.safetensors.index.json": json.dumps({"weight_map": names})})
    monkeypatch.setattr(huggingface_hub, "HfApi", hub.api)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", hub.fs)


def test_a_hub_check_counts_the_drafter_that_start_picks(monkeypatch, tmp_path):
    """The GPU columns of a Hub check count the drafter that the Start page picks once the repository is on this
    machine (models.remote_drafter, the rule of default_drafter): a recommended build gives its catalog rows (openbmb's
    MiniCPM5-15B-A2.5B with its DSpark drafter); a repository with an MTP layer in its weights counts the MTP drafter
    (its attention layer in the KV cache, the overhead of a start with a drafter); one without counts a DFlash2
    drafter of this machine that fits it (its bytes on each GPU and its context ring per state slot). Each takes fewer
    KV tokens than the estimate without a drafter."""
    facts = models.catalog_facts()
    config = lambda key: facts["configs"][facts["entries"][key]["config"]]
    entry = next(r for r in models.RECOMMENDED if r["key"] == "minicpm5-15b")
    hub_repo(monkeypatch, config("minicpm5-15b"), {"model.layers.0.mlp.gate_proj.weight": "model-00001.safetensors"},
             2, facts["entries"]["minicpm5-15b"]["gpu_size"] // 2)
    known = models.check_remote(entry["repo"], gpu_bytes=V100_CUDA, gpu_count=4)
    rows = models.catalog_rows(entry, V100_CUDA, 4)
    assert [r["tokens"] for r in known.details["rows"]] == [r["tokens"] for r in rows]
    assert known.details["drafter"] == "openbmb/MiniCPM5-15B-A2.5B-DSpark"
    qwen = config("qwen4-35b-a3b")
    cfg = models.parse_config(qwen)
    size = 2 * (17 << 30)
    plain = models.fit_tokens(cfg, size, V100_CUDA, 4)
    names = {"model.language_model.layers.0.mlp.gate.weight": "model-00001.safetensors",
             "model.language_model.layers.1.mlp.gate.weight": "model-00002.safetensors",
             "mtp.fc.weight": "model-00002.safetensors", "mtp.layers.0.mlp.down_proj.weight": "model-00002.safetensors"}
    hub_repo(monkeypatch, qwen, names, 2, 17 << 30)
    with_mtp = models.check_remote("o/qwen-mtp", gpu_bytes=V100_CUDA, gpu_count=4).details
    assert with_mtp["drafter"] == "MTP" and with_mtp["rows"][1]["tokens"] < plain[2]
    assert with_mtp["rows"][1]["tokens"] == models.fit_tokens(cfg, size, V100_CUDA, 4, mtp_layer=True)[2]
    draft = tmp_path / "dflash2"
    draft.mkdir()
    (draft / "config.json").write_text(json.dumps(facts["configs"]["RadixArk/Qwen4-35B-A3B-Dflash2"]))
    found = [models.ModelInfo(str(draft), "dflash2", "drafter", True, 1, [], {"method": "DFlash2", "drafts": 15})]
    names = {k: v for k, v in names.items() if not k.startswith("mtp.")}
    hub_repo(monkeypatch, qwen, names, 2, 17 << 30)
    drafted = models.check_remote("o/qwen", gpu_bytes=V100_CUDA, gpu_count=4, drafters=found).details
    assert drafted["drafter"] == str(draft) and drafted["rows"][1]["tokens"] < plain[2]
    assert models.check_remote("o/qwen", gpu_bytes=V100_CUDA, gpu_count=4).details["rows"][1]["tokens"] == plain[2]
    ink = config("inkling-2-mini")
    own = 700 << 20
    hub_repo(monkeypatch, ink, {"model.language_model.layers.0.mlp.gate.weight": "model-00001.safetensors"}, 1,
             23 << 30, {"mtp.safetensors": own})
    mtp = models.check_remote("o/inkling", gpu_bytes=V100_CUDA, gpu_count=4).details
    icfg = models.parse_config(ink)
    folder = tmp_path / "ink"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(ink))
    (folder / "mtp.safetensors").touch()
    family = families.of(icfg)
    want = models.fit_tokens(icfg, 23 << 30, V100_CUDA, 4, mtp=own + family.own_drafter_growth(icfg, folder),
                             rings=family.mtp_ring_bytes(folder), mtp_whole=True)
    assert mtp["drafter"] == "MTP" and family.mtp_ring_bytes(folder) > 0
    assert [r["tokens"] for r in mtp["rows"][1:]] == [want[n] for n in (2, 3, 4)]


def test_the_page_shows_the_rows_that_the_server_gives():
    """The rows of every GPU column come from the server (models.count_rows, planner.count_plans): the Models page's
    script has no row rule of its own (no 1024-token threshold, no notes of the states), and an installed
    recommended build that seventy cannot serve gets rows that say why (models.recommended)."""
    js = (Path(models.__file__).with_name("webui") / "models.js").read_text()
    assert "1024" not in js and "leave no room" not in js and "less than one request" not in js
    broken = models.ModelInfo("/c/models--openbmb--MiniCPM5-15B-A2.5B/snapshots/a", "openbmb/MiniCPM5-15B-A2.5B",
                              "target", False, 1, ["3 weight files of the index are missing"], {})
    got = next(e for e in models.recommended([broken], None, V100_CUDA, 2) if e.get("key") == "minicpm5-15b")
    assert got["installed"] and [(r["state"], r["note"]) for r in got["rows"]] == [
        ("no", "3 weight files of the index are missing")] * 2


def test_remote_rows_say_why_a_count_does_not_fit():
    """remote_counts: a GGUF variant's estimate per GPU count; a missing variant and a failed check say why."""
    info = models.ModelInfo("o/g", "o/g", "gguf", True, 1, [], {
        "max_context": 100_000, "gpu_counts": [1, 2, 4],
        "variants": [{"name": "Q8_0", "reasons": [], "fit_tokens": {"1": 50_000, "2": 900_000, "4": 2_000_000}}]})
    rows = models.remote_counts(info, "Q8_0", 4)
    assert [r["state"] for r in rows] == ["tight", "yes", "split", "yes"]
    assert rows[1]["tokens"] == 900_000 and rows[2]["note"] == "the model does not split over 3 GPUs"
    assert models.remote_counts(info, "Q2_K", 2)[0]["note"] == "the repository has no variant Q2_K"
    bad = models.ModelInfo("o/m", "o/m", "target", False, 1, ["architecture X is not supported"], {})
    assert models.remote_counts(bad, None, 1)[0] == {"gpus": 1, "tokens": None, "max_len": None,
                                                     "source": "estimate", "offload": 0.0, "state": "no",
                                                     "note": "architecture X is not supported"}


def test_search_hints_tell_the_family_and_the_format():
    """GGUF of an architecture that seventy reads: likely; MLX: not likely; an unknown architecture: not likely;
    no facts: the check decides."""
    gguf = models.search_hint(["gguf"], None, "minicpm5_moe")
    assert gguf == {"format": "gguf", "family": "MiniCPM5", "likely": True}
    mlx = models.search_hint(["mlx", "safetensors"], "Inkling2LoopForConditionalGeneration", None)
    assert mlx["format"] == "MLX" and mlx["likely"] is False and mlx["family"] == "Inkling 2"
    assert models.search_hint(["safetensors"], "BertModel", None)["likely"] is False
    assert models.search_hint(["safetensors"], "MiniCPM5MoEForCausalLM", None)["likely"] is True
    assert models.search_hint([], None, None) == {"format": None, "family": None, "likely": None}
    assert models.search_hint(["gguf"], None, "gpt2")["likely"] is False
    assert models.search_hint(["safetensors"], "MiniCPM5MoEForCausalLM", None, "mlx")["format"] == "MLX"
    assert models.search_hint(["safetensors"], "Qwen3DSparkModel", None) == {"format": "safetensors",
                                                                             "family": "DSpark drafter", "likely": True}


class SearchApi:
    """HfApi.list_models of a stand-in Hub; it keeps the endpoint and the arguments of each call."""

    calls: list = []

    def __init__(self, endpoint=None, token=None):
        self.endpoint = endpoint

    def list_models(self, **kw):
        SearchApi.calls.append((self.endpoint, kw))

        def model(repo, pipeline, config=None, gguf=None, tags=()):
            return type("M", (), {"id": repo, "downloads": 5, "likes": 1, "pipeline_tag": pipeline,
                                  "last_modified": datetime(2026, 12, 1, tzinfo=timezone.utc), "config": config,
                                  "gguf": gguf, "safetensors": None, "tags": list(tags)})()

        return [model("o/a-GGUF", "text-generation", gguf={"architecture": "minicpm5_moe"}, tags=["gguf"]),
                model("o/embed", "feature-extraction"),
                model("o/b", "text-generation", config={"architectures": ["MiniCPM5MoEForCausalLM"]},
                      tags=["safetensors"])]


def test_hub_search_goes_through_the_download_endpoint(tmp_path, monkeypatch):
    """The search uses the panel's download endpoint, leaves out models that do not make text, and refuses a
    query of one character."""
    import huggingface_hub
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel

    monkeypatch.setattr(huggingface_hub, "HfApi", SearchApi)
    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    SearchApi.calls.clear()
    with TestClient(panel.create_app("127.0.0.1", tmp_path / "home"), base_url=LOCAL) as c:
        c.post("/api/prefs", json={"hf_endpoint": "http://mirror.invalid"})
        r = c.get("/api/hub/search", params={"q": "MiniCPM5"})
        assert r.status_code == 200 and r.json()["endpoint"] == "http://mirror.invalid"
        assert [x["repo"] for x in r.json()["results"]] == ["o/a-GGUF", "o/b"]
        assert r.json()["results"][0]["likely"] is True and r.json()["results"][0]["modified"].startswith("2026-12")
        assert SearchApi.calls[-1][0] == "http://mirror.invalid"
        assert SearchApi.calls[-1][1]["search"] == "MiniCPM5" and SearchApi.calls[-1][1]["sort"] == "downloads"
        assert c.get("/api/hub/search", params={"q": "M"}).status_code == 400
        assert c.get("/api/hub/search", params={"q": "MiniCPM5", "sort": "size"}).status_code == 400


def test_a_folder_is_checked_before_it_is_added(cache, tmp_path, monkeypatch):
    """The check names the models of a checkpoint folder or of its subfolders, a folder already on the page, an
    empty folder, a folder of GGUF files without a configuration, a file and a path that does not exist."""
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel

    cpm = skeleton(MINICPM5, cache)
    spark = skeleton(DSPARK, cache)
    shelf = tmp_path / "shelf"
    shelf.mkdir()
    (shelf / "cpm").symlink_to(cpm, target_is_directory=True)
    (shelf / "spark").symlink_to(spark, target_is_directory=True)
    (shelf / "notes").mkdir()
    one = models.check_folder(str(shelf), V100_CUDA, 4)
    assert one["state"] == "ok" and [m["kind"] for m in one["models"]] == ["target", "drafter"]
    assert one["models"][1]["details"]["targets"] == [str(shelf / "cpm")]
    assert models.check_folder(str(shelf / "cpm"), V100_CUDA, 4)["models"][0]["name"] == "cpm"
    assert models.check_folder(str(shelf), 0, 0, [str(shelf)])["state"] == "added"
    assert models.check_folder(str(shelf / "cpm"), 0, 0, [str(shelf)])["state"] == "added"
    assert models.check_folder(str(cache), 0, 0)["state"] == "added"
    assert models.check_folder(str(shelf / "notes"))["state"] == "empty"
    ggufs = tmp_path / "ggufs"
    (ggufs / "q4").mkdir(parents=True)
    (ggufs / "q4" / "m-Q4_K_M.gguf").write_bytes(b"GGUF")
    empty = models.check_folder(str(ggufs))
    assert empty["state"] == "empty" and "GGUF files" in empty["reasons"][0]
    assert models.check_folder(str(ggufs / "q4" / "m-Q4_K_M.gguf"))["state"] == "file"
    assert models.check_folder(str(tmp_path / "gone"))["state"] == "missing"
    assert "full path" in models.check_folder("relative/path")["reasons"][0]
    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    with TestClient(panel.create_app("127.0.0.1", tmp_path / "home"), base_url=LOCAL) as c:
        r = c.post("/api/models/check-folder", json={"path": str(shelf)}).json()
        assert r["state"] == "ok" and 2 in r["models"][0]["details"]["fits"]
        c.post("/api/prefs", json={"model_dirs": [str(shelf)]})
        assert c.post("/api/models/check-folder", json={"path": str(shelf)}).json()["state"] == "added"


def test_a_folder_check_shows_the_rows_that_the_installed_tab_shows(cache, tmp_path, monkeypatch):
    """The check of a folder before Add gives each model that seventy can serve the drafter that the Start page picks
    (models.default_drafter among the folder's drafters and this machine's: here the folder's DSpark drafter) and
    the GPU columns of planner.count_plans with it: after Add, POST /api/models/plans gives the same rows."""
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel

    store = tmp_path / "store"
    shelf = tmp_path / "shelf"
    shelf.mkdir()
    (shelf / "cpm").symlink_to(skeleton(MINICPM5, store), target_is_directory=True)
    (shelf / "spark").symlink_to(skeleton(DSPARK, store), target_is_directory=True)
    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    with TestClient(panel.create_app("127.0.0.1", tmp_path / "home"), base_url=LOCAL) as c:
        checked = c.post("/api/models/check-folder", json={"path": str(shelf)}).json()["models"][0]["details"]
        assert checked["default_drafter"] == str(shelf / "spark")
        c.post("/api/prefs", json={"model_dirs": [str(shelf)]})
        plans = c.post("/api/models/plans", json={"paths": [str(shelf / "cpm")]}).json()[str(shelf / "cpm")]
        assert plans["draft_model"] == checked["default_drafter"] and plans["rows"] == checked["rows"]
        assert [r["state"] for r in checked["rows"]] != [] and checked["rows"][0]["source"] != "catalog"


def test_the_models_page_api_gives_the_catalog_and_the_plans(cache, tmp_path, monkeypatch):
    """GET /api/catalog: the tabs, the entries with what this machine has, and for a build that is not on the
    machine its GPU columns from the shipped facts (none for a build without facts); POST /api/models/plans: the
    rows of each installed model with its default drafter."""
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel

    skeleton(MINICPM5, cache)
    skeleton(DSPARK, cache)
    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    with TestClient(panel.create_app("127.0.0.1", tmp_path / "home"), base_url=LOCAL) as c:
        cat = c.get("/api/catalog").json()
        assert [t["tab"] for t in cat["tabs"]] == ["qwen", "nano", "inkling", "minicpm5"]
        by_key = {e["key"]: e for e in cat["entries"]}
        mine = by_key["minicpm5-15b"]
        assert mine["installed"] and mine["tab"] == "minicpm5" and mine["label"] and mine["rows"] is None
        q4 = by_key["minicpm5-15b-q4"]
        assert not q4["installed"] and [r["state"] for r in q4["rows"]] == ["yes"] * 4
        assert q4["rows"][0]["source"] == "catalog" and q4["rows"][0]["tokens"] > 1_000_000
        nano = by_key["nano"]
        assert nano["rows"][0]["state"] == "ram" and nano["rows"][0]["offload"] > 0.5
        assert nano["rows"][3]["state"] == "yes"
        assert by_key["qwen4-35b-a3b-nvfp4"]["rows"][0]["source"] == "catalog"
        path = next(m["path"] for m in c.get("/api/models").json() if m["name"] == MINICPM5)
        plans = c.post("/api/models/plans", json={"paths": [path, "/elsewhere"]}).json()
        assert plans[path]["draft_model"].endswith("abc") and "DSpark" in plans[path]["draft_model"]
        rows = plans[path]["rows"]
        assert [r["state"] for r in rows][:2] == ["ram", "yes"] and rows[0]["offload"] > 0
        assert "error" in plans["/elsewhere"]


def test_the_recommended_and_installed_tabs_make_no_network_request(cache, tmp_path, monkeypatch):
    """Everything that the Models and Start pages ask for on their own (the catalog, the models, the plans, the
    inventory, the downloads, the settings, the Guided choices) works with every network request refused and no
    Hugging Face client made; the page scripts ask the Hub only from what a user clicks (Check, Search, Download,
    Check for updates, Update)."""
    import re
    import socket

    import huggingface_hub
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel

    skeleton(MINICPM5, cache)
    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])

    def refuse(*a, **k):
        raise AssertionError("a network request while the page renders")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    for name in ("HfApi", "HfFileSystem", "hf_hub_download", "snapshot_download"):
        monkeypatch.setattr(huggingface_hub, name, refuse)
    with TestClient(panel.create_app("127.0.0.1", tmp_path / "home"), base_url=LOCAL) as c:
        listed = c.get("/api/models").json()
        path = next(m["path"] for m in listed if m["name"] == MINICPM5)
        for r in (c.get("/api/catalog"), c.get("/api/inventory"), c.get("/api/downloads"), c.get("/api/prefs"),
                  c.post("/api/models/plans", json={"paths": [path]}),
                  c.post("/api/guided", json={"profile": {"model": path}})):
            assert r.status_code == 200
        assert any(e["rows"] for e in c.get("/api/catalog").json()["entries"])
    web = Path(models.__file__).parent / "webui"
    js = "\n".join(f.read_text() for f in web.glob("*.js"))
    assert "fit-remote" not in js
    hub = re.findall(r'api\(`?"?(/api/(?:models/check-remote|hub/search))', js)
    assert len(hub) == 2
    updates = re.findall(r'api\("(/api/models/(?:check-updates|update))"', js)
    assert sorted(updates) == ["/api/models/check-updates", "/api/models/update"]
    for fn in ("runCheck", "runSearch", "startDownload", "checkUpdates", "runUpdate"):
        callers = re.findall(rf"[^\n]*\b{fn}\(", js)
        assert all("function" in line or "onclick" in line or "onkeydown" in line or "=>" in line for line in callers)


class BrokenSearchApi(SearchApi):
    """A download source whose search answers with something that is not JSON (a mirror without search)."""

    def list_models(self, **kw):
        SearchApi.calls.append((self.endpoint, kw))
        raise json.JSONDecodeError("Expecting value", "<html>", 0)


def test_a_source_without_search_gets_a_message_and_the_public_hub_fallback(tmp_path, monkeypatch):
    """A search answer that is not JSON gives "this download source does not support search" (no exception, one
    request); public=true searches huggingface.co (by its address, so HF_ENDPOINT does not send it to the mirror); a
    short query is still refused."""
    import huggingface_hub
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel

    monkeypatch.setattr(huggingface_hub, "HfApi", BrokenSearchApi)
    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    SearchApi.calls.clear()
    with TestClient(panel.create_app("127.0.0.1", tmp_path / "home"), base_url=LOCAL) as c:
        c.post("/api/prefs", json={"hf_endpoint": "http://mirror.invalid"})
        r = c.get("/api/hub/search", params={"q": "MiniCPM5"})
        assert r.status_code == 200 and r.json()["unsupported"] and r.json()["results"] == []
        assert r.json()["error"] == "this download source does not support search" and not r.json()["public"]
        assert len(SearchApi.calls) == 1
        monkeypatch.setattr(huggingface_hub, "HfApi", SearchApi)
        r = c.get("/api/hub/search", params={"q": "MiniCPM5", "public": "true"})
        assert r.json()["public"] and SearchApi.calls[-1][0] == panel.HUB_URL and r.json()["results"]


def test_hub_errors_read_as_plain_words():
    """A status, an answer that is not JSON and a connection error each give a short message."""
    class Response:
        status_code, reason_phrase = 503, "Service Unavailable"

    class HubError(Exception):
        response = Response()

    assert models.hub_error(HubError()) == "the download source answered 503 Service Unavailable"
    assert "not JSON" in models.hub_error(json.JSONDecodeError("x", "y", 0))
    assert models.hub_error(ConnectionRefusedError()) == "the download source cannot be reached"
    assert models.search_unsupported(json.JSONDecodeError("x", "y", 0))
    Response.status_code = 404
    assert models.search_unsupported(HubError()) and not models.search_unsupported(RuntimeError())


def test_hub_errors_need_only_the_pinned_hub_stack(monkeypatch):
    """hub_errors() works in an environment that has no httpx module (huggingface-hub 2.4 uses httpx2): it catches
    the HTTP status errors of huggingface_hub and the transport errors of the client that huggingface_hub uses, and
    it does not catch program errors."""
    import sys

    import httpx2
    from huggingface_hub.errors import RepositoryNotFoundError

    monkeypatch.setitem(sys.modules, "httpx", None)
    errors = models.hub_errors()
    missing = httpx2.Response(404, request=httpx2.Request("GET", "https://hub.example/api/models/owner/model"))
    assert isinstance(RepositoryNotFoundError("owner/model", response=missing), errors)
    for transport in (httpx2.ConnectError("refused"), httpx2.ReadTimeout("slow"), httpx2.RemoteProtocolError("cut")):
        assert isinstance(transport, errors)
    assert isinstance(ConnectionRefusedError(), errors)
    assert not isinstance(RuntimeError(), errors) and not isinstance(KeyError("x"), errors)


def test_a_gguf_check_reads_no_header_until_one_variant_is_chosen(monkeypatch):
    """A check of a GGUF repository with no variant chosen lists the variants from the file names and sizes and
    reads no file header (a caching mirror turns each range read into a full download); with one variant chosen it
    reads the headers of that variant's shards only. A variant that is not a recommended build has GPU columns
    "unknown" until Download reads its headers: its file size is not its size on the GPUs."""
    import huggingface_hub

    names = {"m-Q4_K_M.gguf": 400, "Q8_0/m-Q8_0-00001-of-00002.gguf": 500, "Q8_0/m-Q8_0-00002-of-00002.gguf": 500,
             "mmproj-F16.gguf": 50}
    read = []

    class Api:
        def __init__(self, **kw):
            pass

        def model_info(self, repo, revision=None, files_metadata=False):
            if repo == "o/base":
                return type("I", (), {"siblings": [type("S", (), {"rfilename": "config.json", "size": 2})()],
                                      "card_data": None})()
            siblings = [type("S", (), {"rfilename": n, "size": z})() for n, z in names.items()]
            card = type("C", (), {"base_model": "o/base"})()
            return type("I", (), {"siblings": siblings, "card_data": card, "gguf": {"architecture": "minicpm5_moe"},
                                  "sha": "f" * 40})()

    class Fs:
        def __init__(self, **kw):
            pass

        def read_text(self, path):
            if path == "o/base/config.json":
                return json.dumps(hub_config())
            raise FileNotFoundError(path)

    def headers(fs, paths, tell):
        read.extend(paths)
        return {p: ValueError("no header in this test") for p in paths}

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", Fs)
    monkeypatch.setattr(models, "_remote_headers", headers)
    listed = models.check_remote("o/m-GGUF", gpu_bytes=V100_CUDA, gpu_count=4)
    assert read == [] and {v["name"] for v in listed.details["variants"]} == {"Q4_K_M", "Q8_0"}
    q8 = next(v for v in listed.details["variants"] if v["name"] == "Q8_0")
    assert q8["size"] == 1000 and not q8["reasons"] and listed.details["revision"] == "f" * 40
    assert [r["state"] for r in q8["rows"]] == ["unknown"] * 4 and "1000" not in q8["rows"][0]["note"]
    assert "not known before Download reads the headers" in q8["rows"][0]["note"] and "fits" not in q8
    models.check_remote("o/m-GGUF", only="Q8_0")
    assert sorted(read) == ["o/m-GGUF/Q8_0/m-Q8_0-00001-of-00002.gguf", "o/m-GGUF/Q8_0/m-Q8_0-00002-of-00002.gguf"]


MIXED = {"config.json": 2, "tokenizer.json": 2, "chat_template.jinja": 2, "model.safetensors.index.json": 2,
         "model-00001-of-00002.safetensors": 600, "model-00002-of-00002.safetensors": 400, "adapter/README.md": 2,
         "mmproj-Inkling-2-Mini-BF16.gguf": 50, "gguf/m-Q4_K_M.gguf": 300, "gguf/m-Q8_0.gguf": 500, "gguf/Q8_0.json": 2}
"""The files of a mixed repository: an Inkling 2 Mini fine-tune in safetensors with GGUF builds and the vision
projector beside it."""


def mixed_hub(monkeypatch, read: list) -> None:
    """A Hub without network that holds the mixed repository o/mixed (MIXED, Inkling 2 Mini's config.json); a header
    read is recorded in read and gives no header."""
    import huggingface_hub
    from test_config_keys import inkling_raw

    class Api:
        def __init__(self, **kw):
            pass

        def model_info(self, repo, revision=None, files_metadata=False):
            siblings = [type("S", (), {"rfilename": n, "size": z})() for n, z in MIXED.items()]
            return type("I", (), {"siblings": siblings, "card_data": None, "gguf": None, "sha": "e" * 40})()

    class Fs:
        def __init__(self, **kw):
            pass

        def read_text(self, path):
            if path == "o/mixed/config.json":
                return json.dumps(inkling_raw())
            if path == "o/mixed/model.safetensors.index.json":
                return json.dumps({"weight_map": {"model.a": "model-00001-of-00002.safetensors",
                                                  "model.b": "model-00002-of-00002.safetensors"}})
            raise FileNotFoundError(path)

    def headers(fs, paths, tell):
        read.extend(paths)
        return {p: ValueError("no header in this test") for p in paths}

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", Fs)
    monkeypatch.setattr(models, "_remote_headers", headers)


def test_a_mixed_repository_checks_its_safetensors_model_and_lists_its_gguf_builds(monkeypatch):
    """A repository with a safetensors model (config.json at its top) and GGUF files beside it: the check of its model
    ID is the check of the safetensors model, which reads no GGUF file (the families' folder rules would read the
    header of an empty stand-in), and details["gguf"] lists the GGUF variants (the Models page offers each as a build
    of its own); the check of a named GGUF variant is the check of that GGUF build (its headers only)."""
    read = []
    mixed_hub(monkeypatch, read)
    variants = set(models.gguf_variants(list(MIXED)))
    assert models.is_mixed_files(MIXED) and len(variants) == 2
    whole = models.check_remote("o/mixed", gpu_bytes=V100_CUDA, gpu_count=4)
    assert whole.kind != "gguf" and whole.size == 1000 and read == []
    assert {v["name"] for v in whole.details["gguf"]["variants"]} == variants
    assert whole.details["gguf"]["base_model"] == "o/mixed"
    q4 = next(v for v in variants if "Q4_K_M" in v)
    one = models.check_remote("o/mixed", only=q4)
    assert one.kind == "gguf" and read == ["o/mixed/gguf/m-Q4_K_M.gguf"]
    assert not models.is_mixed_files({"config.json": 2, "One-Q4_K_M.gguf": 300})
    assert not models.is_mixed_files({"config.json": 2, "model.safetensors": 600})


def test_a_download_of_a_mixed_repository_leaves_out_its_gguf_files(tmp_path, monkeypatch):
    """Download of the model ID of a mixed repository (no variant) fetches the safetensors model and the other files,
    not the GGUF files (Download of a GGUF variant fetches that build); its total counts the same files."""
    import huggingface_hub

    mixed_hub(monkeypatch, [])
    got = []

    def snapshot_download(repo, allow_patterns=None, **kw):
        got.append(allow_patterns)
        return str(tmp_path / "snap")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    dl = models.Downloads(tmp_path)
    d = dl.start("o/mixed")
    dl.ended[d.id].wait(10)
    assert d.state == "done", d.error
    assert sorted(got[0]) == sorted(f for f in MIXED if not f.endswith(".gguf"))
    assert d.total == sum(z for f, z in MIXED.items() if not f.endswith(".gguf"))


def test_a_plan_with_the_ladder_starts_no_probe_and_is_kept(cache, tmp_path, monkeypatch):
    """POST /api/plan with "probe": false starts no probe; with "ladder" it gives the KV cache tokens of each stream
    count; the same request again gets the kept answer (no new plan of the requests). POST /api/probe (a user's
    click) starts the probe, also after a failed one."""
    import threading

    from fastapi.testclient import TestClient

    from seventy.panel import app as panel

    skeleton(MINICPM5, cache)
    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    monkeypatch.setattr(hardware, "busy_gpus", lambda: set())
    runs, plans = [], []
    monkeypatch.setattr(planner.Probes, "run", lambda self, *a, **k: runs.append((a, k)))
    real = planner.plan
    monkeypatch.setattr(planner, "plan", lambda *a, **k: (threading.current_thread().name != "plan-warm"
                                                          and plans.append(1)) or real(*a, **k))
    with TestClient(panel.create_app("127.0.0.1", tmp_path / "home"), base_url=LOCAL) as c:
        path = next(m["path"] for m in c.get("/api/models").json() if m["name"] == MINICPM5)
        body = {"model": path, "gpus": [0, 1], "probe": False, "ladder": [1, 2, 8]}
        p = c.post("/api/plan", json=body).json()
        assert runs == [] and set(p["ladder"]) == {"1", "2", "8"} and all(v > 0 for v in p["ladder"].values())
        count = len(plans)
        assert c.post("/api/plan", json=body).json()["kv_tokens"] == p["kv_tokens"] and len(plans) == count
        assert c.post("/api/probe", json={"model": path, "gpus": [0, 1]}).json()["probe"] == "running"
        assert runs and runs[-1][1] == {"retry": True}


def test_an_inkling_gguf_repository_adds_its_dspark_drafter_file_to_the_download(monkeypatch):
    """unsloth/Inkling-2-Mini-GGUF keeps the DSpark drafter beside the model files (the current Q8_0 file at the top,
    an older layout as _Old, a BF16 file in dspark/, the mainline copies as .gguf_file): the Hub check, from the
    listing alone, names the top Q8_0 file as the drafter file that the download adds (seventy reads it beside the
    model with --draft-model mtp); a repository of another architecture gets none."""
    import huggingface_hub

    class Fs:
        def __init__(self, **kw):
            pass

        def read_text(self, path):
            raise FileNotFoundError(path)

    monkeypatch.setattr(huggingface_hub, "HfFileSystem", Fs)
    files = {"Inkling-2-Mini-UD-Q4_K_XL.gguf": 17_600_000_000, "Inkling-2-Mini-UD-IQ1_S.gguf": 7_700_000_000,
             "dspark-Inkling-2-Mini-Q8_0_Old.gguf": 402_000_000, "dspark-Inkling-2-Mini-Q8_0.gguf": 504_000_000,
             "dspark/dspark-Inkling-2-Mini-BF16.gguf": 648_000_000, "mmproj-BF16.gguf": 642_000_000,
             "Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file": 504_000_000}
    for arch, want in (("inkling2_loop", "dspark-Inkling-2-Mini-Q8_0.gguf"), ("qwen4exp", None)):
        info = type("I", (), {"card_data": None, "gguf": {"architecture": arch}})()
        got = models.check_gguf_remote("o/m", info, files, None, None, None).details["mtp_file"]
        assert (got and got["file"]) == want
        assert want is None or got["kind"] == "DSpark drafter"
    assert {v["name"] for v in models.check_gguf_remote("o/m", info, files, None, None, None).details["variants"]} \
        == {"Q4_K_XL", "IQ1_S"}


ISTA = {"M-GSQ-RCO-Q4_K_S-00001-of-00002.gguf": 20_924_383_520, "M-GSQ-RCO-IQ2_S-00001-of-00002.gguf": 13_386_391_840,
        "ngram/M-ngram-BF16.gguf": 40_960_917_696, "ngram/M-ngram-Q8_0.gguf": 21_760_487_616,
        "mmproj-M-BF16.gguf": 902_822_048, "README.md": 23_514}
"""The file list of ISTA-DASLab's Qwen4-35B-A3B-GSQ-RCO-GGUF (names shortened): each build is file 1 of 2 of its
split model; file 2 (the n-gram table, the same for every build) is in ngram/ at BF16 and at Q8_0."""


def _ista_check(monkeypatch, files, only=None, tensors_count=912):
    """check_gguf_remote of the ISTA listing with headers of split keys (the tables are file 2 of a split of
    tensors_count tensors)."""
    import huggingface_hub

    class Fs:
        def __init__(self, **kw):
            pass

        def read_text(self, path):
            raise FileNotFoundError(path)

    def headers(fs, paths, tell):
        out = {}
        for p in paths:
            if "ngram" in p:
                out[p] = ({"split.no": 1, "split.count": 2, "split.tensors.count": tensors_count},
                          [("per_layer_token_embd.weight", (128, 1000), "Q8_0")])
            else:
                out[p] = ({"general.architecture": "qwen4exp", "split.no": 0, "split.count": 2,
                           "split.tensors.count": 912}, [("blk.0.attn_q.weight", (256, 256), "Q8_0")])
        return out

    monkeypatch.setattr(huggingface_hub, "HfFileSystem", Fs)
    monkeypatch.setattr(models, "remote_base_config", lambda fs, b, e, t: {"architectures": ["x"]})
    monkeypatch.setattr(models, "_remote_headers", headers)
    info = type("I", (), {"card_data": None, "gguf": {"architecture": "qwen4exp"}})()
    return models.check_gguf_remote("ISTA-DASLab/M-GGUF", info, files, None, None, None, only=only).details


def test_a_shared_ngram_table_is_the_last_file_of_each_build_not_a_variant(monkeypatch):
    """ISTA-DASLab's layout: the ngram/ files are no model variants; each build takes them as the missing last file of
    its split model (gguf_variant_tables: linked as NAME-00002-of-00002.gguf, as their README says), the largest
    (BF16, the exact table) first and counted in the variant's size. The Download check of a build reads the tables'
    headers: a table whose split keys do not fit is no choice, and a build with no fitting table, or one whose
    repository has no table for its missing file, is refused (not a ready build)."""
    assert set(models.gguf_variants(ISTA, ISTA)) == {"Q4_K_S", "IQ2_S"}
    d = _ista_check(monkeypatch, ISTA)
    v = {x["name"]: x for x in d["variants"]}
    assert set(v) == {"Q4_K_S", "IQ2_S"} and not v["Q4_K_S"]["reasons"]
    assert v["Q4_K_S"]["tables"] == [
        {"file": "ngram/M-ngram-BF16.gguf", "size": 40_960_917_696, "as": "M-GSQ-RCO-Q4_K_S-00002-of-00002.gguf"},
        {"file": "ngram/M-ngram-Q8_0.gguf", "size": 21_760_487_616, "as": "M-GSQ-RCO-Q4_K_S-00002-of-00002.gguf"}]
    assert v["Q4_K_S"]["table"] == "ngram/M-ngram-BF16.gguf"
    assert v["Q4_K_S"]["size"] == 20_924_383_520 + 40_960_917_696
    assert v["IQ2_S"]["tables"][0]["as"] == "M-GSQ-RCO-IQ2_S-00002-of-00002.gguf"
    one = {x["name"]: x for x in _ista_check(monkeypatch, ISTA, only="Q4_K_S")["variants"]}["Q4_K_S"]
    assert one["reasons"] == [] and [t["file"] for t in one["tables"]] == ["ngram/M-ngram-BF16.gguf",
                                                                         "ngram/M-ngram-Q8_0.gguf"]
    bad = {x["name"]: x for x in _ista_check(monkeypatch, ISTA, only="Q4_K_S", tensors_count=900)["variants"]}
    assert "tables" not in bad["Q4_K_S"] and bad["Q4_K_S"]["size"] == 20_924_383_520
    assert any("no n-gram table" in r for r in bad["Q4_K_S"]["reasons"])
    lone = {k: n for k, n in ISTA.items() if not k.startswith("ngram/")}
    gone = {x["name"]: x for x in _ista_check(monkeypatch, lone)["variants"]}["Q4_K_S"]
    assert gone["reasons"] == ["the repository lacks M-GSQ-RCO-Q4_K_S-00002-of-00002.gguf of this variant (files of "
                               "its split model)"] and "tables" not in gone


def test_gguf_variants_of_files_with_the_same_last_part_stay_apart():
    """antirez/mistral-5-nano-gguf names its files by the types of the experts (...-Q8_0-IQ2_XXS-Q2_K.gguf,
    ...-Q8_0-MXFP4-Q2_K.gguf, ...-Q8_0-Q2_K.gguf): each is a variant of its own, named after the part that all of them
    share; shards of one model stay one variant."""
    p = "NemoChonk-Nano-95B-A7B-Preview-Q8_0-"
    files = {p + "IQ2_XXS-Q2_K.gguf": 36, p + "MXFP4-Q2_K.gguf": 49, p + "Q2_K.gguf": 40, p + "MXFP4.gguf": 59,
             "Q4_K_M/M-Q4_K_M-00001-of-00002.gguf": 30, "Q4_K_M/M-Q4_K_M-00002-of-00002.gguf": 20}
    assert models.gguf_variants(files, files) == {
        "IQ2_XXS-Q2_K": [p + "IQ2_XXS-Q2_K.gguf"], "MXFP4-Q2_K": [p + "MXFP4-Q2_K.gguf"], "Q2_K": [p + "Q2_K.gguf"],
        "MXFP4": [p + "MXFP4.gguf"], "Q4_K_M": ["Q4_K_M/M-Q4_K_M-00001-of-00002.gguf",
                                              "Q4_K_M/M-Q4_K_M-00002-of-00002.gguf"]}


def test_a_nano_gguf_build_without_an_mtp_layer_takes_ggml_orgs_mtp_file(monkeypatch):
    """AtomicChat's Nano GGUF builds have no MTP layer: the check of a variant names the MTP file of ggml-org's GGUF
    repository of the base model, which the download adds."""
    import huggingface_hub

    class Api:
        def __init__(self, **kw):
            pass

        def model_info(self, repo, revision=None, files_metadata=False):
            names = {"ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF": ["mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]}
            return type("I", (), {"siblings": [type("S", (), {"rfilename": n})() for n in names.get(repo, [])],
                                  "card_data": None})()

    class Fs:
        def __init__(self, **kw):
            pass

        def read_text(self, path):
            raise FileNotFoundError(path)

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", Fs)
    monkeypatch.setattr(models, "remote_base_config", lambda fs, b, e, t: {"architectures": ["x"]})
    monkeypatch.setattr(models, "_remote_headers",
                        lambda fs, paths, tell: {p: ({"general.architecture": "nemochonk"}, []) for p in paths})
    files = {"M-Q3_K_M/M-Q3_K_M.gguf": 47_000_000_000}
    card = type("C", (), {"base_model": "mistralai/NemoChonk-Nano-95B-A7B-Preview"})()
    info = type("I", (), {"card_data": card})()
    got = models.check_gguf_remote("AtomicChat/m", info, files, None, None, None, only="M-Q3_K_M").details
    assert got["mtp_file"] == {"repo": "ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF",
                               "file": "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"}


def test_a_second_variant_of_a_gguf_repository_waits_for_the_first_and_then_runs(tmp_path, monkeypatch):
    """A download of another variant of a repository that downloads now is queued (state "queued", after: the running
    one) instead of dropped, and runs when the first ends (also when it fails); the same variant again is the same
    download; another repository runs at once."""
    import threading

    gate, ran = threading.Event(), []

    def run(self, d, token):
        d.state = "running"
        ran.append(d.gguf["variant"])
        if d.gguf["variant"] == "Q3":
            gate.wait(10)
            d.state, d.error = "failed", "stopped"
            return
        d.state = "done"

    monkeypatch.setattr(models.Downloads, "_run_gguf", run)
    dl = models.Downloads(tmp_path)
    first = dl.start("o/m-GGUF", gguf={"variant": "Q3"})
    for _ in range(100):
        if first.state == "running":
            break
        threading.Event().wait(0.02)
    second = dl.start("o/m-GGUF", gguf={"variant": "Q2"})
    assert second.id != first.id and second.state == "queued" and second.after == first.id
    assert dl.start("o/m-GGUF", gguf={"variant": "Q2"}).id == second.id
    assert dl.start("o/m-GGUF", gguf={"variant": "Q3"}).id == first.id
    other = dl.start("o/other-GGUF", gguf={"variant": "Q4"})
    dl.ended[other.id].wait(5)
    assert other.state == "done" and second.state == "queued" and ran == ["Q3", "Q4"]
    assert {d["id"]: d["after"] for d in dl.list()}[second.id] == first.id
    gate.set()
    dl.ended[second.id].wait(5)
    assert first.state == "failed" and second.state == "done" and ran == ["Q3", "Q4", "Q2"]


def test_gguf_downloads_take_only_the_base_files_that_seventy_reads():
    """vocab.json and merges.txt are not downloaded with a GGUF variant; no code of seventy reads them (the engine
    reads tokenizer.json or tekken.json)."""
    root = Path(models.__file__).parents[1]
    assert "vocab.json" not in models.GGUF_BASE_FILES and "merges.txt" not in models.GGUF_BASE_FILES
    assert {"tokenizer.json", "tokenizer_config.json", "tekken.json"} <= set(models.GGUF_BASE_FILES)
    for f in root.rglob("*.py"):
        text = f.read_text()
        assert '"vocab.json"' not in text and '"merges.txt"' not in text and "'merges.txt'" not in text, f


def test_a_program_error_of_the_folder_check_is_not_called_a_damaged_file(monkeypatch, tmp_path, capsys):
    """_check: a reader's error (OSError, ValueError, ...) means a folder that cannot be read; any other exception is
    a defect of the check, said so in the reason, with the traceback in the panel's log."""
    def damaged(p, *a):
        raise OSError(5, "Input/output error")

    def defect(p, *a):
        raise AttributeError("'NoneType' object has no attribute 'shape'")

    monkeypatch.setattr(models, "_check_folder", damaged)
    info, cfg = models._check(tmp_path)
    assert cfg is None and not info.ok
    assert info.reasons == ["the folder cannot be read (OSError: [Errno 5] Input/output error)"]
    monkeypatch.setattr(models, "_check_folder", defect)
    info, cfg = models._check(tmp_path)
    assert cfg is None and not info.ok
    assert info.reasons == ["seventy failed to check this folder (AttributeError: 'NoneType' object has no attribute "
                            "'shape'); this is a defect of seventy (the panel log has the details), not of the files"]
    assert "AttributeError" in capsys.readouterr().err


def test_no_probe_starts_when_nvml_cannot_tell_which_gpu_is_free(cache, tmp_path, monkeypatch):
    """busy_gpus gives the reason when NVML cannot list the GPUs' processes (it gave "no GPU is busy"): no probe
    starts, and the plan says why (a probe on a GPU that another program uses could find "does not fit")."""
    import pynvml
    from fastapi.testclient import TestClient

    from seventy.panel import app as panel

    def no_list(*a):
        raise pynvml.NVMLError(pynvml.NVML_ERROR_NO_PERMISSION)

    monkeypatch.setattr(hardware, "_nvml", lambda: type("Nv", (), {"nvmlDeviceGetCount": no_list})())
    why = hardware.busy_gpus()
    assert isinstance(why, str) and why.startswith("NVML cannot list the GPUs' processes")
    skeleton(MINICPM5, cache)
    monkeypatch.setattr(hardware, "inventory", lambda *a, **k: fake_inventory())
    monkeypatch.setattr(hardware, "sample", lambda: [])
    runs = []
    monkeypatch.setattr(planner.Probes, "run", lambda self, *a: runs.append(a))
    with TestClient(panel.create_app("127.0.0.1", tmp_path / "home"), base_url=LOCAL) as c:
        path = next(m["path"] for m in c.get("/api/models").json() if m["name"] == MINICPM5)
        got = c.post("/api/probe", json={"model": path, "gpus": [0, 1]}).json()["probe"]
        assert got == f"failed: {why}, so it cannot tell which GPU is free" and not runs
        p = c.post("/api/plan", json={"model": path, "gpus": [0, 1]}).json()
        assert p["probe"] == got and not runs


def test_read_errors_of_a_folder_check_are_reasons_not_silent_defaults(cache, tmp_path, monkeypatch):
    """The folder check names what it cannot read instead of a quiet default: a configuration that load_config cannot
    read (the model is then not ready, with the reason), the YaRN check (its error, not "YaRN works"), a damaged
    safetensors index (not "no missing files"), a damaged header of a weight file (the file named) and a damaged
    catalog facts file (a packaging defect). A defect of seventy's own check code is not called a damaged file."""
    from seventy import memory

    folder = skeleton(MINICPM5, cache)
    assert models.check(folder).ok
    real = models.load_config
    monkeypatch.setattr(models, "load_config", lambda p, **k: (_ for _ in ()).throw(KeyError("rope_theta")))
    info = models.check(folder)
    assert not info.ok and "the configuration cannot be read (KeyError: 'rope_theta')" in info.reasons
    monkeypatch.setattr(models, "load_config", real)
    monkeypatch.setattr(models, "parse_config", lambda *a, **k: (_ for _ in ()).throw(ValueError("bad rope")))
    assert models.yarn_problem({}, folder, None) == "the configuration with YaRN cannot be read (ValueError: bad rope)"
    monkeypatch.undo()
    index = next(folder / n for n in memory.INDEX_FILES if (folder / n).is_file())
    good = index.read_text()
    index.write_text(good[: len(good) // 2])
    with pytest.raises(memory.UnreadableFile, match=f"the index {index.name} cannot be read"):
        models.missing_files(folder)
    assert not models.check(folder).ok
    index.write_text(good)
    shard = sorted(folder.glob("*.safetensors"))[0]
    with open(shard, "r+b") as f:
        f.seek(8)
        f.write(b"{{{{")
    info = models.check(folder)
    assert not info.ok and str(shard) in info.reasons[0] and "cannot be read" in info.reasons[0]

    def broken(p, gpu_bytes=0, gpu_count=0):
        raise AttributeError("'NoneType' object has no attribute 'text'")

    monkeypatch.setattr(models, "_check_folder", broken)
    info = models.check(folder)
    assert "defect of seventy" in info.reasons[0] and "cannot be read" not in info.reasons[0]
    monkeypatch.undo()
    facts = tmp_path / "facts.json"
    facts.write_text('{"configs": {')
    monkeypatch.setattr(models, "CATALOG_FACTS", facts)
    models.catalog_facts.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="catalog facts that ship with seventy"):
            models.catalog_facts()
    finally:
        monkeypatch.undo()
        models.catalog_facts.cache_clear()


def test_a_gguf_check_names_the_errors_of_its_base_model_search(monkeypatch):
    """When no base model of a GGUF repository can be read, the reason lists what each try gave (here the mirror is
    down), not only "names no base model"."""
    import huggingface_hub

    entry = next(r for r in models.RECOMMENDED if r.get("base"))

    class Api:
        def __init__(self, **kw):
            pass

        def model_info(self, repo, revision=None, files_metadata=False):
            if repo != entry["repo"]:
                raise ConnectionError("the mirror does not answer")
            sibling = type("S", (), {"rfilename": f"x-{entry['variant']}.gguf", "size": 10})()
            return type("I", (), {"siblings": [sibling], "card_data": None})()

    class Fs:
        def __init__(self, **kw):
            pass

        def read_text(self, path):
            raise ConnectionError("the mirror does not answer")

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", Fs)
    monkeypatch.setattr(models, "_remote_headers", lambda fs, paths, tell: {p: ValueError("x") for p in paths})
    info = models.check_remote(entry["repo"], only=entry["variant"])
    why = next(r for r in info.reasons if "names no base model" in r)
    assert f"tried {entry['base']}: ConnectionError: the mirror does not answer" in why


def test_every_build_has_the_facts_of_its_rows_and_the_head_rule_of_the_engine():
    """Every recommended build has gpu_size (the 27B: its local copy's files less the MTP layer, before its file
    size), every build whose routed experts can stay in host memory has routed_size and, when its family keeps
    prefill banks, bank_arrays (Flash-Next, Qwen4 and Inkling 2 Mini: counted from local copies; their rows offered no
    share of experts in host memory before), every Mistral 5 Nano build has whole_size (the tensors that each GPU
    keeps whole: NemoChonkFamily.whole_bytes; unsloth's UD-Q3_K_XL and UD-IQ2_XXS had none, so their rows on 3 and 4
    GPUs counted 0.1 GB less than the engine keeps), and a build counted from a local copy has head_fp16, the engine's
    rule (memory.head_in_fp16): RadixArk's Qwen4 NVFP4 keeps an FP16 head, so its DFlash2 drafter counts an FP8 copy
    of it; unsloth's Qwen4 GGUF keeps a quantized head, so the same drafter with it (README's GGUF row) has none."""
    from seventy.memory import drafter_gpu_bytes

    facts = models.catalog_facts()
    for r in models.RECOMMENDED:
        own = facts["entries"][r["key"]]
        cfg = models.parse_config(facts["configs"][own["config"]])
        assert own.get("gpu_size"), r["key"]
        if r["key"] in ("flash-next", "qwen4-35b-a3b", "qwen4-35b-a3b-nvfp4") or r["tab"] == "inkling":
            assert own.get("routed_size") and own.get("bank_arrays"), r["key"]
        if r["tab"] == "nano":
            assert own.get("whole_size"), r["key"]
    raw = facts["configs"][facts["entries"]["dflash2-qwen4-35b-a3b"]["config"]]
    assert facts["entries"]["qwen4-35b-a3b-nvfp4"]["head_fp16"] is True
    entry = next(r for r in models.RECOMMENDED if r["key"] == "qwen4-35b-a3b-nvfp4")
    cfg = models.parse_config(facts["configs"][facts["entries"]["qwen4-35b-a3b-nvfp4"]["config"]])
    chosen = models.catalog_drafter(entry, cfg)
    assert chosen["method"] == "DFlash2" and chosen["per_gpu"][1] == drafter_gpu_bytes(raw, cfg, 1, True)
    assert facts["entries"]["qwen4-35b-a3b"]["head_fp16"] is False
    gguf = models.parse_config(facts["configs"][facts["entries"]["qwen4-35b-a3b"]["config"]])
    assert drafter_gpu_bytes(raw, gguf, 1, False) < drafter_gpu_bytes(raw, gguf, 1, True)
