"""Maximum context per request on the Start page: three pills that stay in place (Model limit, 1M with YaRN, Set by
hand) above a slider that is always shown and is disabled unless Set by hand is selected. Model limit is the model's
own context without YaRN: 1,048,576 tokens for Qwen4-35B-A3B (native, no YaRN), 262,144 for Flash-Next. 1M with YaRN
sets the YaRN factor that takes the model's own limit to 1,048,576 tokens (4 for Flash-Next); it is blocked, with the
reason, for a model that reads 1M with its own limit, a family without YaRN, a configuration that has YaRN already
and a factor above the YaRN slider's 8. Each pill that can be chosen has a tooltip with its numbers. The model
details tell the page whether the configuration has YaRN."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from seventy.panel import models, planner

WEB = Path(planner.__file__).parent / "webui"


def _rule(*cases) -> list:
    node = shutil.which("node")
    if node is None:
        pytest.skip("no node to run the page's rule")
    js = (WEB / "start.js").read_text()
    app = (WEB / "app.js").read_text()
    fmt = re.search(r"const fmt = \{.*?\n\};", app, re.S).group(0)
    rule = re.search(r"const MILLION_CONTEXT = .*?\nfunction contextChoice\(s, d\) \{.*?\n\}\n", js, re.S).group(0)
    cap = 'const cap = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : "");\n'
    calls = "".join(f"out.push(contextChoice({json.dumps(s)}, {json.dumps(d)}));\n" for s, d in cases)
    script = fmt + "\n" + cap + rule + "const out = [];\n" + calls + "console.log(JSON.stringify(out));\n"
    return json.loads(subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout)


QWEN4 = {"max_context": 1048576}
FLASH_NEXT = {"max_context": 262144}


def test_qwen4_has_its_native_1m_as_model_limit():
    (c,) = _rule(({}, QWEN4))
    assert c["value"] == "limit" and c["top"] == 1048576
    limit, million, hand = c["pills"]
    assert limit[:3] == ["limit", "Model limit (1M)", None]
    assert limit[3] == "1,048,576 tokens, the model's native context, without YaRN."
    assert million[1] == "1M with YaRN" and million[2] == "The model reads 1,048,576 tokens with Model limit."
    assert hand[:3] == ["hand", "Set by hand", None] and "1,048,576" in hand[3]


def test_flash_next_reaches_1m_with_yarn_4():
    plain, yarn4, yarn2, short = _rule(({}, FLASH_NEXT), ({"yarn_factor": 4}, FLASH_NEXT),
                                       ({"yarn_factor": 2}, FLASH_NEXT), ({"max_model_len": 131072}, FLASH_NEXT))
    assert (plain["value"], plain["top"], plain["factor"]) == ("limit", 262144, 4)
    assert plain["pills"][0][1] == "Model limit (256K)" and plain["pills"][1][2] is None
    assert plain["pills"][1][3].startswith("1,048,576 tokens: YaRN 4 times the model's 262,144.")
    assert (yarn4["value"], yarn4["top"]) == ("1m", 1048576)
    assert (yarn2["value"], yarn2["top"]) == ("hand", 524288)
    assert (short["value"], short["top"]) == ("hand", 262144)


def test_the_1m_pill_says_why_it_does_not_apply():
    no_rope, configured, short = _rule(
        ({}, {"max_context": 262144, "yarn_problem": "YaRN does not apply: the model has no rotary positions"}),
        ({}, {"max_context": 524288, "max_context_yarn": True}), ({}, {"max_context": 32768}))
    assert no_rope["pills"][1][2] == "YaRN does not apply: the model has no rotary positions."
    assert configured["pills"][1][2].startswith("The model's configuration has YaRN already")
    assert "with the YaRN of the model's configuration" in configured["pills"][0][3]
    assert short["pills"][1][2] == "YaRN goes up to 8 times the model's 32,768 tokens, in steps of 0.25; 1M needs 32 " \
                                   "times."
    assert all(c["value"] == "limit" for c in (no_rope, configured, short))


def test_the_context_field_keeps_its_pills_and_slider_in_place():
    js = (WEB / "start.js").read_text()
    block = re.search(r'\{ id: "max_model_len".*?\n  \} \},', js, re.S).group(0)
    assert "contextChoice(s, d)" in block and "pillsEl(" in block and "sliderEl(" in block
    assert 'disabled: c.value !== "hand"' in block and "hidden" not in block
    assert 'el("div", { class: "stack tight" }, ctl, extra)' in block
    assert "ctl.children[i].title = tip" in block
    assert "yarn_factor: c.factor" in block and "{ max_model_len: null, yarn_factor: null }" in block
    assert "`The model's limit is ${fmt.int(c.top)} tokens.`" in block


def _configs() -> tuple[dict, dict]:
    """A small qwen3_5 text configuration of 262,144 positions without YaRN, and the same with YaRN factor 2 over
    262,144 tokens."""
    base = {"architectures": ["Qwen3_5ForCausalLM"], "model_type": "qwen3_5_text", "num_hidden_layers": 4,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"], "hidden_size": 2560,
            "intermediate_size": 9216, "vocab_size": 1000, "rms_norm_eps": 1e-6, "num_attention_heads": 24,
            "num_key_value_heads": 2, "head_dim": 256, "attn_output_gate": True, "linear_num_key_heads": 16,
            "linear_num_value_heads": 48, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4, "max_position_embeddings": 262144, "eos_token_id": 2, "dtype": "bfloat16",
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
                                "mrope_section": [11, 11, 10], "mrope_interleaved": True}}
    yarn = json.loads(json.dumps(base))
    yarn["rope_parameters"].update(rope_type="yarn", factor=2.0, original_max_position_embeddings=262144)
    return base, yarn


def test_model_details_say_whether_the_configuration_has_yarn():
    base, yarn = _configs()
    plain = models.classify(base, "local", "plain", 1, True)
    stretched = models.classify(yarn, "local", "yarn", 1, True)
    assert (plain.details["max_context"], plain.details["max_context_yarn"]) == (262144, False)
    assert (stretched.details["max_context"], stretched.details["max_context_yarn"]) == (524288, True)
    assert (stretched.details["yarn_original"], stretched.details["max_positions"]) == (262144, 262144)


def test_set_by_hand_stops_at_the_context_that_the_engine_allows_with_the_yarn_factor():
    """Set by hand goes up to the longest context of the engine's configuration at the YaRN slider's factor
    (config.parse_config with yarn_factor): the factor multiplies the own limit of a configuration without YaRN, and
    replaces the factor of a configuration that has YaRN (2 over 262,144 tokens: 1,048,576 at factor 4, not
    2,097,152)."""
    from seventy.config import parse_config

    for raw in _configs():
        d = models.classify(raw, "local", "m", 1, True).details
        factors = (None, 1.5, 2, 4, 8)
        for f, c in zip(factors, _rule(*(({"yarn_factor": f} if f else {}, d) for f in factors))):
            want = parse_config(raw, yarn_factor=f).text.max_context
            assert c["top"] == want, (raw["rope_parameters"]["rope_type"], f, c["top"], want)
            assert f"up to {want:,}" in c["pills"][2][3], (f, c["pills"][2][3])
