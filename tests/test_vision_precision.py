"""The precision of the vision tower (--vision-precision fp16|fp32; the panel's pills FP16 / FP32): the engine option
and its refusals, the family's tower, the memory that the FP32 tower adds (activations and weights) in the plan, and
the Start page's field.

The plan tests use a skeleton of Mistral 5 Nano's checkpoint (test_panel_families.skeleton: no weights are read) and
skip when the checkpoint is not in the Hugging Face cache."""

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from seventy import families, memory
from seventy.config import load_config
from seventy.panel import models, planner
from seventy.panel.supervisor import Settings
from test_gguf import write_gguf
from test_panel import fake_inventory
from test_panel_families import MINICPM5, NANO, skeleton

GIB = 2**30


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """An empty Hugging Face cache for the skeletons."""
    root = tmp_path / "hub"
    root.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(root))
    return root


def test_the_option_defaults_to_fp16_and_takes_fp16_or_fp32(monkeypatch):
    """--vision-precision: fp16 by default, fp32 on request; other values stop the argument parser."""
    from seventy import __main__ as cli

    seen = {}
    monkeypatch.setattr(cli, "cmd_engine", lambda args: seen.setdefault("args", args) and 0)
    cli.main(["engine", "--model", "/path/to/model"])
    assert seen.pop("args").vision_precision == "fp16"
    cli.main(["engine", "--model", "/path/to/model", "--vision-precision", "fp32"])
    assert seen.pop("args").vision_precision == "fp32"
    with pytest.raises(SystemExit):
        cli.main(["engine", "--model", "/path/to/model", "--vision-precision", "bf16"])


def test_the_engine_refuses_fp32_where_it_cannot_apply(tmp_path, monkeypatch):
    """seventy/__main__.py refuses --vision-precision fp32 for a family without an FP32 tower, with --no-vision, and
    for a folder without vision tensors (a GGUF build without its projector file); fp16 always passes."""
    from seventy import __main__ as cli

    nano = SimpleNamespace(vision_precisions=("fp16", "fp32"), display_name="Mistral 5 Nano", vision_prefixes=("v.",),
                           vision=object())
    other = SimpleNamespace(vision_precisions=("fp16",), display_name="Inkling 2", vision_prefixes=("v.",),
                            vision=object())
    monkeypatch.setattr(families, "of", lambda cfg: cfg)
    monkeypatch.setattr(memory, "vision_bytes", lambda path, prefixes: 0 if Path(path).name == "text" else 1 << 30)
    fp32 = argparse.Namespace(vision_precision="fp32", no_vision=False)
    assert cli._vision_precision_problem(fp32, nano, tmp_path / "model") is None
    assert cli._vision_precision_problem(argparse.Namespace(vision_precision="fp16", no_vision=True), other,
                                         tmp_path / "model") is None
    assert cli._vision_precision_problem(fp32, other, tmp_path / "model") == (
        "is not available for Inkling 2 (Mistral 5 Nano has it)")
    assert "--no-vision" in cli._vision_precision_problem(argparse.Namespace(vision_precision="fp32", no_vision=True),
                                                          nano, tmp_path / "model")
    assert "vision projector file" in cli._vision_precision_problem(fp32, nano, tmp_path / "text")
    assert "has none" in cli._vision_precision_problem(fp32, SimpleNamespace(**{**vars(nano), "vision": None}),
                                                       tmp_path / "model")


def test_the_engine_command_passes_the_precision_to_the_engine(cache, monkeypatch, capsys):
    """seventy engine --vision-precision fp32 with Mistral 5 Nano's checkpoint: the engine configuration has it; with
    --no-vision the command stops with the reason, before the engine starts."""
    from seventy import __main__ as cli
    from seventy.api import server

    nano = skeleton(NANO, cache)
    started = []
    monkeypatch.setattr(cli, "_gpu_problems", lambda tp: [])
    monkeypatch.setattr(server, "run", lambda config, host, port: started.append(config))
    assert cli.main(["engine", "--model", str(nano), "--gpus", "0,1,2", "--vision-precision", "fp32"]) == 0
    assert started.pop().engine.vision_precision == "fp32"
    assert cli.main(["engine", "--model", str(nano), "--gpus", "0,1,2"]) == 0
    assert started.pop().engine.vision_precision == "fp16"
    assert cli.main(["engine", "--model", str(nano), "--gpus", "0,1,2", "--vision-precision", "fp32",
                     "--no-vision"]) == 1
    assert not started and "--no-vision" in capsys.readouterr().err


def test_the_engine_configuration_checks_the_family(cache):
    """An EngineConfig with a precision that the family's tower does not have stops the engine before it loads
    anything (for programs that build the engine without the command line)."""
    from seventy.engine.engine import Engine, EngineConfig

    nano = skeleton(NANO, cache)
    with pytest.raises(ValueError, match="runs in fp16 or fp32, not bf16"):
        Engine(EngineConfig(model=str(nano), device="cpu", vision_precision="bf16"))
    cpm = skeleton(MINICPM5, cache)
    with pytest.raises(ValueError, match="runs in fp16, not fp32"):
        Engine(EngineConfig(model=str(cpm), device="cpu", vision_precision="fp32"))


def test_the_nano_family_builds_the_fp32_tower_on_request(monkeypatch):
    """Mistral 5 Nano's family gives the Pixtral tower fp32=True for precision fp32 and fp32=False by default; the
    families without an FP32 tower list fp16 only."""
    from seventy.families.nemochonk import NemoChonkFamily
    from seventy.model import pixtral

    made = []
    monkeypatch.setattr(pixtral, "PixtralTower", lambda *a, **k: made.append(k) or k)
    ckpt = SimpleNamespace(names=lambda prefix: [prefix + "w"], tensor=lambda name: torch.zeros(4),
                           rows=lambda name, a, b: torch.zeros(b - a, 4))
    cfg = SimpleNamespace(vision=SimpleNamespace(break_token_id=12))
    family = NemoChonkFamily()
    assert family.vision_tower(cfg, ckpt, "cpu", None, "fp32")["fp32"] is True
    assert family.vision_tower(cfg, ckpt, "cpu", None)["fp32"] is False
    assert family.vision_precisions == ("fp16", "fp32")
    assert all(f.vision_precisions == ("fp16",) for f in families.families() if f.name != "nemochonk")


def test_the_fp32_activation_count_covers_the_measured_peaks(cache):
    """Family.vision_fp32_activation of Mistral 5 Nano for the largest image (1540 x 1540, 12,100 patches) is at least
    the measured growth of the peak and at most 0.02 GiB above it: 0.3273, 0.1558, 0.0954 and 0.0701 GiB on 1 to 4
    GPUs, and on one GPU 0.2004 and 0.3147 GiB for 1,656 and 8,800 patches (2026-12-23: the tower code on random
    weights of the real shapes on the engine's allocator, measured as Engine._vision_peak measures it; with this
    method the code that kept the last q, k, v chunk gave the growth of engine starts, 0.372, 0.18, 0.12 and 0.08 GiB,
    and 0.219 and 0.322 GiB)."""
    cfg = load_config(skeleton(NANO, cache))
    count = families.of(cfg).vision_fp32_activation
    for pixels, tp, measured in ((1540**2, 1, 0.3273), (1540**2, 2, 0.1558), (1540**2, 3, 0.0954),
                                 (1540**2, 4, 0.0701), (1656 * 196, 1, 0.2004), (8800 * 196, 1, 0.3147)):
        assert measured <= count(cfg, pixels, tp) / GIB <= measured + 0.02, (pixels, tp)


def test_the_plan_counts_the_fp32_tower(cache, monkeypatch):
    """The plan of Mistral 5 Nano with the FP32 tower: its own memory profile, the engine option in the command, the
    same weights for Mistral's BF16 checkpoint (vision_fp32_growth 0), and the activation reserve of
    memory.activation_estimate with the FP32 tower: the same as FP16 where the prompt step sets it (the default 8192
    tokens; on 3 GPUs the engine measured the same reserve, 2.23 GiB, with both towers), larger with a small prompt
    step (512 tokens on 3 GPUs), and larger by all of Family.vision_fp32_activation where the FP16 tower's image
    already sets it (one GPU, 512 tokens)."""
    nano = skeleton(NANO, cache)
    cfg = load_config(nano)
    inv = fake_inventory()
    base = dict(model=str(nano), gpus=[0, 1, 2])
    fp16, fp32 = Settings(**base), Settings(**base, vision_precision="fp32")
    assert "--vision-precision" not in fp16.command()
    cmd = fp32.command()
    assert cmd[cmd.index("--vision-precision") + 1] == "fp32"
    assert "--vision-precision" not in Settings(**base, vision=False, vision_precision="fp32").command()
    assert planner.profile_key(fp16, 1) == json.dumps([str(nano.resolve()), None, 3, "int8", 1])
    assert planner.profile_key(fp32, 1) != planner.profile_key(fp16, 1)
    assert memory.vision_fp32_growth(nano, families.of(cfg).vision_prefixes) == 0
    a, b = planner.plan(fp16, inv), planner.plan(fp32, inv)
    assert a["errors"] == b["errors"] == [] and a["weights"] == b["weights"]
    assert a["reserve"] == b["reserve"] and a["kv_tokens"] == b["kv_tokens"]
    small = dict(model=str(nano), gpus=[0, 1, 2], prefill_budget=512)
    a = planner.plan(Settings(**small), inv)
    b = planner.plan(Settings(**small, vision_precision="fp32"), inv)
    assert b["reserve"] == memory.activation_estimate(cfg, 3, 512, vision_fp32=True)
    assert b["reserve"] > a["reserve"] == memory.activation_estimate(cfg, 3, 512)
    assert b["kv_tokens"] < a["kv_tokens"]
    extra = families.of(cfg).vision_fp32_activation(cfg, 1540**2, 1)
    assert (memory.activation_estimate(cfg, 1, 512, vision_fp32=True) - memory.activation_estimate(cfg, 1, 512)
            == extra)
    seen = []
    monkeypatch.setattr(memory, "vision_fp32_growth",
                        lambda path, prefixes, tp=1, whole=(): seen.append((tp, whole)) or 3 << 30)
    a, b = planner.plan(fp16, inv), planner.plan(fp32, inv)
    assert b["weights"] - a["weights"] == (3 << 30) // 3
    assert set(seen) == {(3, families.of(cfg).vision_whole)}
    off = planner.plan(Settings(**base, vision=False, vision_precision="fp32"), inv)
    assert off["errors"] == [] and off["weights"] < a["weights"]


def test_the_plan_refuses_fp32_for_a_tower_without_it(cache):
    """A family whose vision tower has no FP32 path (MiniCPM5 here) gets an error with FP32 chosen; an unknown value
    gets one too. The model check lists the precisions of each family's tower for the Start page."""
    nano, cpm = skeleton(NANO, cache), skeleton(MINICPM5, cache)
    inv = fake_inventory()
    p = planner.plan(Settings(model=str(cpm), gpus=[0], vision_precision="fp32"), inv)
    assert any("has no FP32 path" in e for e in p["errors"])
    p = planner.plan(Settings(model=str(nano), gpus=[0, 1, 2], vision_precision="int8"), inv)
    assert "the vision tower precision is FP16 or FP32" in p["errors"]
    assert models.check(nano).details["vision_precisions"] == ["fp16", "fp32"]
    assert models.check(cpm).details["vision_precisions"] == ["fp16"]


def test_fp32_growth_counts_the_values_not_held_in_16_bits(tmp_path):
    """memory.vision_fp32_growth: a GGUF projector file's values of types other than F16 and BF16 take 2 bytes more
    (the plan counts the projector at 2 bytes a value); safetensors vision tensors of a type below 4 bytes that is not
    16-bit take 4 bytes less their size; 16-bit and FP32 tensors add nothing."""
    from safetensors.torch import save_file

    gguf_dir = tmp_path / "gguf"
    gguf_dir.mkdir()
    write_gguf(gguf_dir / "model.gguf", {"general.architecture": "nemochonk"}, [("x", (32,), "F16", bytes(64))])
    write_gguf(gguf_dir / "mmproj-test.gguf", {"general.architecture": "clip"},
               [("v.blk.0.attn_q.weight", (64, 2), "Q8_0", bytes(4 * 34)),
                ("v.patch_embd.weight", (16,), "F32", bytes(64)),
                ("v.blk.0.ffn_up.weight", (32, 2), "BF16", bytes(128)),
                ("v.blk.0.ln1.weight", (8,), "F16", bytes(16))])
    assert memory.vision_fp32_growth(gguf_dir) == 2 * (128 + 16)
    bare = tmp_path / "bare"
    bare.mkdir()
    write_gguf(bare / "model.gguf", {"general.architecture": "nemochonk"}, [("x", (32,), "F16", bytes(64))])
    assert memory.vision_fp32_growth(bare) == 0
    st = tmp_path / "st"
    st.mkdir()
    save_file({"vision_encoder.a": torch.zeros(10, 4, dtype=torch.bfloat16),
               "vision_encoder.b": torch.zeros(10, 4, dtype=torch.float32),
               "vision_encoder.c": torch.zeros(10, 4, dtype=torch.float8_e4m3fn),
               "layers.0.c": torch.zeros(10, 4, dtype=torch.float8_e4m3fn)}, str(st / "model.safetensors"))
    assert memory.vision_fp32_growth(st, ("vision_encoder.",)) == 40 * 3


def test_fp32_growth_counts_the_parts_that_every_gpu_holds_on_each_gpu(tmp_path):
    """The FP32 tower's patch convolution, merger, adapter and norms are not split over the GPUs
    (model.pixtral.PixtralTower), so with a projector of types other than 16-bit they count on each of tp GPUs; the
    encoder blocks split. Mistral 5 Nano's vision_whole names them in the checkpoint and in the projector file."""
    from seventy.families.nemochonk import NemoChonkFamily

    whole = NemoChonkFamily.vision_whole
    gguf_dir = tmp_path / "gguf"
    gguf_dir.mkdir()
    write_gguf(gguf_dir / "model.gguf", {"general.architecture": "nemochonk"}, [("x", (32,), "F16", bytes(64))])
    write_gguf(gguf_dir / "mmproj-test.gguf", {"general.architecture": "clip"},
               [("v.blk.0.attn_q.weight", (64, 2), "Q8_0", bytes(4 * 34)),
                ("v.patch_embd.weight", (16,), "F32", bytes(64)),
                ("mm.patch_merger.weight", (32, 2), "Q8_0", bytes(2 * 34)),
                ("mm.1.weight", (64, 2), "Q8_0", bytes(4 * 34)),
                ("mm.2.weight", (32,), "F32", bytes(128)),
                ("v.blk.0.ln1.weight", (8,), "F16", bytes(16))])
    split, each = 2 * 128, 2 * (16 + 64 + 128 + 32)
    assert memory.vision_fp32_growth(gguf_dir, NemoChonkFamily.vision_prefixes, 1, whole) == split + each
    assert memory.vision_fp32_growth(gguf_dir, NemoChonkFamily.vision_prefixes, 4, whole) == split + 4 * each
    st = tmp_path / "st"
    st.mkdir()
    from safetensors.torch import save_file

    save_file({"vision_encoder.transformer.layers.0.attention.wq.weight": torch.zeros(10, 4, dtype=torch.float8_e4m3fn),
               "vision_language_adapter.w_in.weight": torch.zeros(5, 4, dtype=torch.float8_e4m3fn)},
              str(st / "model.safetensors"))
    assert memory.vision_fp32_growth(st, NemoChonkFamily.vision_prefixes, 3, whole) == 40 * 3 + 3 * 20 * 3


def test_the_start_page_has_the_precision_pills():
    """The Start page's field "Vision tower precision" follows the Vision tower switch: two pills, FP16 and FP32, always
    shown; FP32 is blocked with the reason for a model whose tower has no FP32 path, without a vision tower, or with
    the tower off, and the blocked choice is not sent. Its notes keep their room (no layout shift) and its tooltip
    gives the measured facts."""
    js = (Path(planner.__file__).parent / "webui" / "start.js").read_text()
    fields = re.findall(r'\{ id: "(\w+)", g: "vision"', js)
    assert fields.index("vision_precision") == fields.index("vision") + 1
    block = re.search(r'\{ id: "vision_precision".*?\n  \} \},', js, re.S).group(0)
    assert 'pillsEl([["fp16", "FP16"], ["fp32", "FP32", why]]' in block and "na: !!why" in block and "alts:" in block
    assert "hidden" not in block
    assert 'vision_precision: "fp16"' in js
    assert 'if (visionPrecisionBlock(out, d)) out.vision_precision = "fp16";' in js
    tip = re.search(r'TIPS\.visionprec = \[(.*?)\];\n', js, re.S).group(1)
    for fact in ("1.7 to 3.2 %", "7.2 to 8.1 %", "0.02 %", "3 to 5 times", "3.0 s instead of 0.9 s", "0.4 GiB",
                 "6.6 GB", "0.6 to 2.4 %"):
        assert fact in tip, fact
    node = shutil.which("node")
    if node is None:
        pytest.skip("no node to run the page's rule")
    rule = re.search(r"function visionPrecisionBlock\(s, d\) \{.*?\n\}", js, re.S).group(0)
    nano = {"vision": True, "vision_precisions": ["fp16", "fp32"]}
    cases = [(nano, {"vision": True}, None), (nano, {"vision": False}, "On with the vision tower (above)."),
             ({"vision": True, "vision_precisions": ["fp16"]}, {"vision": True},
              "Only Mistral 5 Nano's vision tower has an FP32 path."),
             ({"vision": False}, {"vision": True}, "This model reads text only."),
             ({"vision": True}, {"vision": True}, "Only Mistral 5 Nano's vision tower has an FP32 path.")]
    script = rule + "\nconst cases = " + json.dumps([[d, s] for d, s, _ in cases]) + ";\n" + \
        "console.log(JSON.stringify(cases.map(([d, s]) => visionPrecisionBlock(s, d))));"
    out = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == [want for _, _, want in cases]
