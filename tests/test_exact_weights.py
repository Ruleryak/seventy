"""Weights load exactly by default; the forms that round them are options (--nano-fp8, --mxfp8-rows). Mistral's
format stores its FP8 layers as BF16 masters with a power-of-two scale per 32 inputs: the engine keeps the masters
(FP16), and only --nano-fp8 rounds them to the FP8 values that Mistral's reference serves. MXFP8 checkpoints keep
their scale per 32 values (the block GEMM, tests/test_fp8_linear.py on the GPU); --mxfp8-rows is the per-row form."""

import json
import os
import subprocess
import sys

import torch
from safetensors.torch import save_file

from seventy.checkpoint import Checkpoint
from seventy.memory import qscale_growth_of
from seventy.model.layers import Linear, Source


def masters_folder(tmp_path):
    """A module m of Mistral's format: BF16 masters [64, 128] and an FP32 power-of-two scale per 32 inputs (as
    Mistral's checkpoints store their FP8 layers), with values that the FP8 serving form rounds."""
    g = torch.Generator().manual_seed(5)
    w = (torch.randn(64, 128, generator=g) * 0.02).to(torch.bfloat16)
    amax = w.float().view(64, 4, 32).abs().amax(-1)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    save_file({"m.weight": w, "m.qscale_weight": scale}, str(tmp_path / "model.safetensors"))
    return w


def test_defaults_are_the_exact_forms():
    """Without the options, MXFP8 keeps its block scales and Nano's masters stay 16-bit (a fresh interpreter, so that
    the module constants come from an environment without SEVENTY_MXFP8_ROWS and SEVENTY_NANO_FP8)."""
    env = {k: v for k, v in os.environ.items() if k not in ("SEVENTY_MXFP8_ROWS", "SEVENTY_NANO_FP8")}
    code = ("import json; from seventy.model import layers, latent_moe, nemochonk; "
            "print(json.dumps([layers.MXFP8_ROWS, nemochonk.FP8_MASTERS, latent_moe.FP8_SHARED]))")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert json.loads(out.stdout.strip().splitlines()[-1]) == [False, False, False]


def test_masters_are_read_as_stored(tmp_path):
    w = masters_folder(tmp_path)
    with Checkpoint(tmp_path) as ckpt:
        assert ckpt.kind("m") == "mxfp8" and ckpt.has_masters("m")
        assert torch.equal(ckpt.linear_part("m").float(), w.float())
        codes, exps = ckpt.mxfp8_blocks("m")
        served = codes.view(torch.float8_e4m3fn).float().view(64, 4, 32) * torch.exp2(exps.float() - 127)[..., None]
    moved = (served.view(64, 128) != w.float()).float().mean().item()
    assert moved > 0.5, moved


def test_linear_of_masters_keeps_them(tmp_path):
    """A Linear of a module with masters (the CPU path; on the GPU the same unless --nano-fp8) holds the masters."""
    w = masters_folder(tmp_path)
    with Checkpoint(tmp_path) as ckpt:
        lin = Linear(ckpt, [Source("m")], torch.float32, "cpu")
    assert torch.equal(lin.weight(), w.float())
    x = torch.randn(3, 128)
    assert torch.allclose(lin(x), x @ w.float().T, rtol=0, atol=1e-6)


def test_memory_counts_the_masters_unless_rounded():
    """The GPU bytes of a master weight with its FP32 scales: the masters at two bytes a value without the scales;
    with --nano-fp8 one byte a value, an exponent byte per 32 values and an FP32 factor per row."""
    meta = {"m.weight": ("BF16", (64, 128), 64 * 128 * 2), "m.qscale_weight": ("F32", (64, 4), 64 * 4 * 4)}
    assert qscale_growth_of(meta) == -64 * 4 * 4
    assert qscale_growth_of(meta, fp8=True) == 64 * 128 + 64 * 4 + 4 * 64 - 64 * 128 * 2 - 64 * 4 * 4
