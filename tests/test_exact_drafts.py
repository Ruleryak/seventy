"""--exact-drafts (EngineConfig.exact_drafts, the panel's Exact replies with a drafter): decode and verify steps take
the row-invariant attention (kernels.EXACT_ATTENTION) on the models whose default attention splits the keys by the
step, for steps of one sequence; on the models that the row-invariant mode covers, the decode and verify steps of
several streams take the row-invariant launches (kernels.ROW_INVARIANT) and the prompt steps the default ones
(kernels.PROMPT_DEFAULT). The setting comes only from the option (no environment variable), and the panel offers it
where it changes the steps."""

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


def test_the_option_turns_on_the_row_invariant_mode_with_default_prompts(monkeypatch):
    """engine.exact_drafts_mode: with the option on a covered model, ROW_INVARIANT and PROMPT_DEFAULT; on a model
    without row-invariant kernels only EXACT_ATTENTION, with a notice; without the option nothing, and an earlier
    engine's settings are cleared; SEVENTY_ROW_INVARIANT=1 keeps its own mode (no PROMPT_DEFAULT)."""
    from seventy.engine.engine import exact_drafts_mode
    from seventy.ops import kernels

    for name in ("ROW_INVARIANT", "PROMPT_DEFAULT", "EXACT_ATTENTION"):
        monkeypatch.setattr(kernels, name, False)
    assert exact_drafts_mode(True, lambda: None) is None
    assert kernels.ROW_INVARIANT and kernels.PROMPT_DEFAULT and kernels.EXACT_ATTENTION
    assert exact_drafts_mode(False, lambda: None) is None
    assert not (kernels.ROW_INVARIANT or kernels.PROMPT_DEFAULT or kernels.EXACT_ATTENTION)
    notice = exact_drafts_mode(True, lambda: "no row-invariant kernels")
    assert "one stream" in notice and "no row-invariant kernels" in notice
    assert kernels.EXACT_ATTENTION and not (kernels.ROW_INVARIANT or kernels.PROMPT_DEFAULT)
    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    assert exact_drafts_mode(True, lambda: None) is None
    assert kernels.ROW_INVARIANT and not kernels.PROMPT_DEFAULT


def test_prompt_steps_take_the_default_launches(monkeypatch):
    """kernels.prompt_launches: with PROMPT_DEFAULT, ROW_INVARIANT and EXACT_ATTENTION are off inside and back after;
    without it (--repeatable) the mode stays on. ModelRunner.run(prompt=True) sends the flag to the workers and runs
    the forward pass inside it; decode work keeps the mode."""
    from seventy.engine import runner as runner_mod
    from seventy.ops import kernels

    monkeypatch.setattr(kernels, "ROW_INVARIANT", True)
    monkeypatch.setattr(kernels, "EXACT_ATTENTION", True)
    monkeypatch.setattr(kernels, "PROMPT_DEFAULT", True)
    with kernels.prompt_launches():
        assert not kernels.ROW_INVARIANT and not kernels.EXACT_ATTENTION
    assert kernels.ROW_INVARIANT and kernels.EXACT_ATTENTION
    monkeypatch.setattr(kernels, "PROMPT_DEFAULT", False)
    with kernels.prompt_launches():
        assert kernels.ROW_INVARIANT
    monkeypatch.setattr(kernels, "PROMPT_DEFAULT", True)
    seen, sent = [], []

    def forward(step, cache, capture=()):
        seen.append(kernels.ROW_INVARIANT)
        return "logits", {}

    model = SimpleNamespace(forward=forward)
    r = runner_mod.ModelRunner.__new__(runner_mod.ModelRunner)
    r.model, r.cache, r.device, r.images, r.layers, r.lora = model, SimpleNamespace(block_size=16), "cpu", {}, (), None
    r._send = sent.append
    monkeypatch.setattr(r, "payload", lambda work: [])
    monkeypatch.setattr(runner_mod, "build_step", lambda payload, block, device, images=None: SimpleNamespace(
        num_seqs=1, num_tokens=100))
    assert r.run([], prompt=True) == "logits" and r.run([]) == "logits"
    assert seen == [False, True]
    assert [m[0] for m in sent] == ["step", "step"] and [m[-1] for m in sent] == [True, False]
    r.run_payload([], False, None, True)
    r.run_payload([], False, None)
    assert seen[2:] == [False, True]


def test_the_panel_offers_the_option_where_it_changes_a_step():
    """The panel's details: the option is offered where it changes the attention of one stream
    (Family.exact_drafts_changes) or the steps of several streams (a KV format that the row-invariant mode covers)."""
    from seventy.panel import models as panel_models

    def fam(changes, gaps):
        return SimpleNamespace(exact_drafts_changes=lambda cfg: changes, row_invariant_gap=lambda cfg, kv: gaps[kv],
                               kv_formats=lambda cfg: tuple(gaps))

    assert panel_models.exact_drafts_offered(fam(True, {"int8": "x"}), None)
    assert panel_models.exact_drafts_offered(fam(False, {"int8": None, "fp16": "x"}), None)
    assert not panel_models.exact_drafts_offered(fam(False, {"int8": "x"}), None)
