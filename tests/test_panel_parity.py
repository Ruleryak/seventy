"""Every option of `seventy engine` has an equivalent in the control panel: a setting that the panel's start command
passes (supervisor.Settings.command), with a control on a page of the panel; and the panel's checks of the options
that only some models take (FP8 copies of Mistral 5 Nano's 16-bit weights, MXFP8 rows, the repeatable mode)."""

import argparse
import json
import re
import struct
import subprocess
import time
from pathlib import Path

import seventy
from seventy import families, memory
from seventy.__main__ import build_parser
from seventy.config import parse_config
from seventy.panel import planner
from seventy.panel.supervisor import Settings

WEBUI = Path(seventy.__file__).parent / "panel" / "webui"

EQUIVALENTS = {
    "--api-key": "the API key of the Access section, which the engine gets as SEVENTY_API_KEY (not on its command line)",
    "--tensor-parallel": "the GPUs of the start: the engine splits the model over all of them",
    "--generation-config": "Sampling values: the model's values, or every value set by hand with the sliders",
}
"""The engine options that the panel gives in another form, with that form."""


def engine_options() -> set[str]:
    """The long options of `seventy engine` (without --help)."""
    parser = build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return {s for a in sub.choices["engine"]._actions for s in a.option_strings if s.startswith("--")} - {"--help"}


def panel_options() -> set[str]:
    """The options that the panel's start commands pass, over settings that turn on every setting at least once."""
    every = Settings(
        model="/m", gpus=[0, 1], draft_model="mtp", mtp_tokens=3, mtp_experts="q2_0", gguf_int8=True, dense_q8=True,
        nano_fp8=True, mxfp8_rows=True, repeatable=True, exact_drafts=True, ngram_table="mapped", max_model_len=4096,
        max_num_seqs=4,
        gpu_memory_utilization=0.9, gpu_memory=12.0, prefill_budget=4096, kv_cache_dtype="fp16", host="0.0.0.0",
        port=8001, served_model_name="m", thinking=False, max_image_pixels=1 << 20, max_images_per_request=2,
        max_videos_per_request=0, cuda_graphs=False, vision_precision="fp32", expert_offload=0.5, expert_profile="/p",
        expert_compute="cpu", expert_cache="on", expert_cache_copy="single", expert_disk=0.5, expert_prefetch=2,
        yarn_factor=2.0,
        activation_reserve=1.0, cache_entries=4, host_cache_gib=8.0, max_tokens_default=100, temperature=0.7,
        top_p=0.9, top_k=20, min_p=0.05, presence_penalty=1.5, frequency_penalty=0.5, repetition_penalty=1.1,
        penalty_window=256, thinking_budget=1024, loop_adapter="/a", loop_passes=2, lora_modules=["/l"],
        lora_memory=0.5)
    others = [Settings(model="/m", gpus=[0], draft_model="/d", prefix_cache=False, vision=False)]
    return {part for s in [every, *others] for part in s.command() if part.startswith("--")}


def test_every_engine_option_has_a_panel_setting():
    """Each engine option is in a start command of the panel, or in EQUIVALENTS with its form in the panel (the API
    key goes to the engine's environment)."""
    missing = engine_options() - panel_options()
    assert missing == set(EQUIVALENTS), sorted(missing ^ set(EQUIVALENTS))
    assert Settings(model="/m", gpus=[0], api_key="k").environment()["SEVENTY_API_KEY"] == "k"


def test_every_setting_has_a_control_on_a_page():
    """Each start setting is a control of the Start page (start.js names it); the engine's GPU memory size is the GPU
    size of the Settings page (app.js), which the panel passes to every start."""
    start = (WEBUI / "start.js").read_text()
    page = (WEBUI / "app.js").read_text()
    for name in Settings.__dataclass_fields__:
        if name == "gpu_memory":
            assert re.search(r"\bgpu_size\b", page)
            continue
        assert re.search(rf"\b{name}\b", start), name
    for key in ("nano_fp8", "mxfp8_rows", "repeatable", "exact_drafts"):
        assert f'id: "{key}"' in start and f'"data-key": "{key}"' in start, key


def test_the_four_switches_pass_their_options_only_when_on():
    """Nano's 16-bit weights in FP8, MXFP8 weights with one scale per row, Repeatable replies and Exact replies with a
    drafter are off by default, and each passes its engine option when on."""
    plain = Settings(model="/m", gpus=[0], draft_model="mtp").command()
    assert not {"--nano-fp8", "--mxfp8-rows", "--repeatable", "--exact-drafts"} & set(plain)
    for key, option in (("nano_fp8", "--nano-fp8"), ("mxfp8_rows", "--mxfp8-rows"), ("repeatable", "--repeatable"),
                        ("exact_drafts", "--exact-drafts")):
        assert option in Settings(model="/m", gpus=[0], draft_model="mtp", **{key: True}).command()


def write_header(folder: Path, tensors: dict[str, tuple[str, list[int]]]) -> None:
    """A safetensors file in folder with the header of tensors (name: (dtype, shape)) and zero bytes as data."""
    size = {"F8_E4M3": 1, "U8": 1, "BF16": 2, "F32": 4}
    header, offset = {}, 0
    for name, (dtype, shape) in tensors.items():
        n = size[dtype]
        for d in shape:
            n *= d
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + n]}
        offset += n
    raw = json.dumps(header).encode()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(offset))


def test_header_checks_find_fp8_masters_and_mxfp8_values(tmp_path):
    """has_fp8_masters: BF16 weights with a qscale_weight tensor (Mistral's format). has_mxfp8_values: FP8 E4M3
    weights with a U8 scale per 32 columns. FP8 weights with an FP32 scale are neither; nano_fp8_change is the
    saving of FP8 masters (negative)."""
    masters, mxfp8, fp8 = tmp_path / "masters", tmp_path / "mxfp8", tmp_path / "fp8"
    write_header(masters, {"a.weight": ("BF16", [64, 128]), "a.qscale_weight": ("F32", [64, 4])})
    write_header(mxfp8, {"a.weight": ("F8_E4M3", [64, 128]), "a.weight_scale": ("U8", [64, 4])})
    write_header(fp8, {"a.weight": ("F8_E4M3", [64, 128]), "a.weight_scale": ("F32", [64])})
    assert memory.has_fp8_masters(masters) and not memory.has_mxfp8_values(masters)
    assert memory.has_mxfp8_values(mxfp8) and not memory.has_fp8_masters(mxfp8)
    assert not memory.has_fp8_masters(fp8) and not memory.has_mxfp8_values(fp8)
    assert memory.nano_fp8_change(masters) < 0 and memory.nano_fp8_change(mxfp8) == 0


def qwen_config():
    """A ModelConfig of a small Qwen3.5-family checkpoint (8 query heads, 4 KV heads)."""
    t = {"model_type": "qwen3_5_text", "attn_output_gate": True, "head_dim": 256, "hidden_act": "silu",
         "hidden_size": 1024, "intermediate_size": 4096, "layer_types": ["linear_attention"] * 3 + ["full_attention"],
         "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 4,
         "linear_num_value_heads": 8, "linear_value_head_dim": 128, "max_position_embeddings": 262144,
         "num_attention_heads": 8, "num_hidden_layers": 4, "num_key_value_heads": 4, "rms_norm_eps": 1e-6,
         "rope_parameters": {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25,
                             "mrope_section": [11, 11, 10], "mrope_interleaved": True},
         "vocab_size": 4096, "dtype": "bfloat16"}
    return parse_config({"architectures": ["Qwen3_5ForCausalLM"], "text_config": t})


def test_repeatable_problems_follow_the_engine_checks(tmp_path, monkeypatch):
    """The plan refuses Repeatable replies as the engine start does: a model whose family has a gap for the KV cache
    format (Family.row_invariant_gap; a stand-in gap for FP16 here, as the Qwen families cover both caches), and a
    drafter whose verify rows per stream (its drafts and one) pass the 64 // 2 = 32 rows that the attention covers for
    2 query heads per KV head: a DFlash2 block of 40 rows, not 7 MTP drafts (8 rows). Any number of streams is covered
    (decode steps of more than 64 rows run in parts)."""
    cfg = qwen_config()
    wide = tmp_path / "dflash2"
    wide.mkdir()
    (wide / "config.json").write_text(json.dumps({"architectures": ["DFlash2DraftModel"],
                                                  "dflash_config": {"block_size": 40}}))
    s = Settings(model="/m", gpus=[0], repeatable=True)
    assert planner.repeatable_problems(s, cfg) == []
    assert planner.repeatable_problems(Settings(model="/m", gpus=[0], repeatable=True, kv_cache_dtype="fp16"),
                                       cfg) == []
    fam = type(families.of(cfg))
    monkeypatch.setattr(fam, "row_invariant_gap",
                        lambda self, c, kv: "its row-invariant attention takes INT8" if kv == "fp16" else None)
    fp16 = planner.repeatable_problems(Settings(model="/m", gpus=[0], repeatable=True, kv_cache_dtype="fp16"), cfg)
    assert len(fp16) == 1 and "FP16 KV cache" in fp16[0] and "INT8" in fp16[0]
    monkeypatch.undo()
    assert planner.repeatable_problems(Settings(model="/m", gpus=[0], repeatable=True, max_num_seqs=256), cfg) == []
    assert planner.repeatable_problems(Settings(model="/m", gpus=[0], repeatable=True, draft_model="mtp",
                                                mtp_tokens=7), cfg) == []
    block = planner.repeatable_problems(Settings(model="/m", gpus=[0], repeatable=True, draft_model=str(wide)), cfg)
    assert len(block) == 1 and "up to 40 tokens" in block[0] and "covers 32" in block[0]


def test_exact_drafts_problems_and_mode_follow_the_engine(tmp_path, monkeypatch):
    """Exact replies with a drafter set the row-invariant mode on a model that it covers (planner.invariant_mode, as
    engine.exact_drafts_mode), so the plan takes the mode's memory and refuses a drafter whose verify rows per stream
    pass the rows that the attention covers (a DFlash2 block of 40 rows here); not on a model with a gap, without a
    drafter, or with Repeatable replies (their own check)."""
    cfg = qwen_config()
    wide = tmp_path / "dflash2"
    wide.mkdir()
    (wide / "config.json").write_text(json.dumps({"architectures": ["DFlash2DraftModel"],
                                                  "dflash_config": {"block_size": 40}}))
    assert not planner.invariant_mode(Settings(model="/m", gpus=[0]), cfg)
    assert planner.invariant_mode(Settings(model="/m", gpus=[0], exact_drafts=True), cfg)
    assert planner.exact_drafts_problems(Settings(model="/m", gpus=[0], exact_drafts=True, draft_model="mtp",
                                                  mtp_tokens=7), cfg) == []
    assert planner.exact_drafts_problems(Settings(model="/m", gpus=[0], exact_drafts=True), cfg) == []
    block = planner.exact_drafts_problems(Settings(model="/m", gpus=[0], exact_drafts=True, draft_model=str(wide)),
                                          cfg)
    assert len(block) == 1 and "Exact replies" in block[0] and "covers 32" in block[0]
    assert planner.exact_drafts_problems(Settings(model="/m", gpus=[0], exact_drafts=True, repeatable=True,
                                                  draft_model=str(wide)), cfg) == []
    fam = type(families.of(cfg))
    monkeypatch.setattr(fam, "row_invariant_gap", lambda self, c, kv: "no row-invariant kernels")
    assert not planner.invariant_mode(Settings(model="/m", gpus=[0], exact_drafts=True), cfg)
    assert planner.exact_drafts_problems(Settings(model="/m", gpus=[0], exact_drafts=True, draft_model=str(wide)),
                                         cfg) == []


def test_weight_options_key_the_probes_and_their_environment(tmp_path, monkeypatch):
    """A probe runs with the variables of the weight options of its settings (SEVENTY_DENSE_Q8, SEVENTY_NANO_FP8,
    SEVENTY_MXFP8_ROWS) and is kept under a key of its own; the key of a probe without options, and with dense q8
    alone, is the key of 2.0.1. A measured start keeps a profile per option, also for Repeatable replies."""
    envs = []

    def fake_run(cmd, env, **kw):
        envs.append({k: env[k] for k in ("SEVENTY_DENSE_Q8", "SEVENTY_NANO_FP8", "SEVENTY_MXFP8_ROWS")})
        result = {"version": memory.PROBE_VERSION, "seventy": seventy.__version__}
        return subprocess.CompletedProcess(cmd, 0, json.dumps(result) + "\n", "")

    monkeypatch.setattr(planner.subprocess, "run", fake_run)
    monkeypatch.setenv("SEVENTY_NANO_FP8", "1")
    probes = planner.Probes(tmp_path)
    fp8 = planner.weight_options(Settings(model="/m", gpus=[0], nano_fp8=True))
    for options in ((), fp8):
        probes.run("/m", 1, 0, options)
        for _ in range(100):
            if not probes.running:
                break
            time.sleep(0.05)
    assert envs == [{"SEVENTY_DENSE_Q8": "0", "SEVENTY_NANO_FP8": "0", "SEVENTY_MXFP8_ROWS": "0"},
                    {"SEVENTY_DENSE_Q8": "0", "SEVENTY_NANO_FP8": "1", "SEVENTY_MXFP8_ROWS": "0"}]
    assert probes.status("/m", 1) == probes.status("/m", 1, fp8) == "measured"
    assert planner.Probes.key("/m", 1) == json.dumps([str(Path("/m").resolve()), 1])
    assert planner.Probes.key("/m", 1, ("dense q8",)) == json.dumps([str(Path("/m").resolve()), 1, "dense q8"])
    keys = {planner.profile_key(Settings(model="/m", gpus=[0], **{k: True}), 1)
            for k in ("nano_fp8", "mxfp8_rows", "repeatable", "dense_q8")}
    assert len(keys) == 4 and planner.profile_key(Settings(model="/m", gpus=[0]), 1) not in keys


def test_the_streams_slider_reaches_the_most_streams_that_the_engine_starts():
    """--max-num-seqs takes any count whose start fits; the panel's Concurrent streams slider ends at plan.streams_max
    (planner.most_streams): the most streams whose state slots and prefix-cache entries leave the engine's smallest
    KV cache (64 blocks, or max_model_len), which Engine.__init__ refuses below. Per stream and per block bytes of a
    MiniCPM5-like state (0.6 MiB, a large maximum), a Qwen-like one (63 MiB) and a tiny budget (one stream fits, two
    do not); with and without the prefix cache. The slider steps through every count up to 16, then four steps per
    doubling, and ends at the maximum (streamSteps; its box takes any count between)."""
    import shutil

    import pytest

    cases = [(20 << 30, 650_000, 236_000, 262144), (20 << 30, 66_000_000, 177_000, 262144),
             (66_000_000 + 64 * 177_000 + 66_000_000, 66_000_000, 177_000, 262144), (1 << 30, 650_000, 236_000, 512)]
    for room, per_slot, per_block, max_len in cases:
        for prefix in (False, True):
            s = Settings(model="/m", gpus=[0], prefix_cache=prefix)
            least = min(-(-max_len // 16), 64)

            def fits(n, s=s, room=room, per_slot=per_slot, per_block=per_block, max_len=max_len):
                return memory.kv_blocks(room, n, per_slot, per_block, max_len, 16, s.prefix_cache, s.cache_entries,
                                        s.host_cache_gib != 0)[0] >= least

            most = planner.most_streams(s, room, per_slot, per_block, max_len)
            assert most >= 1 and fits(most) and not fits(most + 1), (room, per_slot, prefix, most)
            assert all(fits(n) for n in range(1, min(most, 300) + 1))
    assert planner.most_streams(Settings(model="/m", gpus=[0]), 1 << 20, 66_000_000, 177_000, 262144) == 0
    js = (WEBUI / "start.js").read_text()
    block = re.search(r'\{ id: "max_num_seqs".*?\n  \} \},', js, re.S).group(0)
    assert "START.plan.streams_max" in block and "values: streamSteps(most)" in block and "max: 64" not in block
    node = shutil.which("node")
    if node is None:
        pytest.skip("no node to run the page's rule")
    steps = re.search(r"function streamSteps\(most\) \{.*?\n\}\n", js, re.S).group(0)
    near = re.search(r"function nearestIndex\(values, v\) \{.*?\n\}\n", js, re.S).group(0)
    script = steps + near + "console.log(JSON.stringify([streamSteps(1), streamSteps(16), streamSteps(100), " \
        "streamSteps(4000).length, nearestIndex(streamSteps(100), 100), nearestIndex(streamSteps(100), 90)]));"
    got = json.loads(subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout)
    assert got[0] == [1] and got[1] == list(range(1, 17))
    assert got[2] == list(range(1, 17)) + [20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 100]
    assert got[3] < 60 and got[4] == len(got[2]) - 1 and got[2][got[5]] == 96
