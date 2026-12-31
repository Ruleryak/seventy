"""--exact-drafts (EngineConfig.exact_drafts, the panel's Exact replies with a drafter): decode and verify steps take
the row-invariant attention (kernels.EXACT_ATTENTION) on the models whose default attention splits the keys by the
step, for steps of one sequence. The setting comes only from the option (no environment variable), and the panel
offers it where it changes the attention."""

import os
import subprocess
import sys
from types import SimpleNamespace

from seventy import __main__ as cli
from seventy import families
from seventy.engine.engine import EngineConfig
from seventy.panel import planner
from seventy.panel.supervisor import Settings


def test_the_option_is_off_by_default_and_reaches_the_engine_config(monkeypatch):
    """EngineConfig and the command line default to off; --exact-drafts sets EngineConfig.exact_drafts, with or
    without a drafter (a start without one gives the replies that a start with one gives)."""
    assert EngineConfig(model="/path/to/model").exact_drafts is False
    got = []
    monkeypatch.setattr(cli, "cmd_engine", lambda args: got.append(args) or 0)
    assert cli.main(["engine", "--model", "/path/to/model", "--exact-drafts"]) == 0
    assert got[0].exact_drafts is True


def test_one_sequence_takes_the_exact_attention_and_several_keep_the_default(monkeypatch):
    """kernels.invariant_attention: EXACT_ATTENTION holds for steps of one sequence only; the row-invariant mode for
    every step."""
    from seventy.ops import kernels

    monkeypatch.setattr(kernels, "ROW_INVARIANT", False)
    monkeypatch.setattr(kernels, "EXACT_ATTENTION", True)
    assert kernels.invariant_attention(1) and not kernels.invariant_attention(2)
    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    assert kernels.invariant_attention(8)


def test_no_environment_variable_turns_on_the_exact_attention():
    """kernels.EXACT_ATTENTION starts off whatever the environment holds: only the engine sets it (from
    EngineConfig.exact_drafts, in every rank)."""
    env = dict(os.environ, SEVENTY_EXACT_ATTENTION="1", CUDA_VISIBLE_DEVICES="")
    out = subprocess.run([sys.executable, "-c", "from seventy.ops import kernels; print(kernels.EXACT_ATTENTION)"],
                         env=env, capture_output=True, text=True, check=True).stdout.split()
    assert out[-1] == "False"


def test_the_families_that_the_option_changes():
    """The Qwen3.5 family's full attention, heads of 128 (MiniCPM5, Llama) and Inkling 2 split the keys by the step;
    Qwen4-Exp (sparse attention) and Mistral 5 Nano keep a row's bits at the default."""
    by_name = {f.name: f for f in families._FAMILIES}
    qwen35 = SimpleNamespace(text=SimpleNamespace(exp=None))
    qwen4 = SimpleNamespace(text=SimpleNamespace(exp=object()))
    assert by_name["qwen"].exact_drafts_changes(qwen35) and not by_name["qwen"].exact_drafts_changes(qwen4)
    changed = {name for name, f in by_name.items() if name != "qwen" and f.exact_drafts_changes(qwen35)}
    assert changed == {"minicpm5", "llama", "inkling2"}


def test_a_start_with_the_option_is_measured_apart():
    """The option changes the attention's workspace, so the panel's profile key holds it."""
    base = dict(model="/path/to/model", gpus=[0], kv_cache_dtype="int8", draft_model="mtp")
    plain = planner.profile_key(Settings(**base), 1 << 34)
    exact = planner.profile_key(Settings(**base, exact_drafts=True), 1 << 34)
    assert plain != exact and "exact drafts" in exact
