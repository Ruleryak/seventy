"""Text and style rules of the panel pages: no struck-through text (a choice that does not apply is disabled and stays
readable), and each help text is one paragraph of at most two short sentences, without ';'-joined clauses."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from seventy.panel import planner

WEB = Path(planner.__file__).parent / "webui"
PAGES = ("app.js", "start.js", "models.js")
MOST_CHARS = 200


def _tips(web: Path) -> dict:
    """The static help texts of the pages (TIPS), as node evaluates them."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("no node to read the help texts of the pages")
    blocks = []
    for name in PAGES:
        js = (web / name).read_text()
        blocks += re.findall(r"^Object\.assign\(TIPS, \{\n.*?^\}\);$", js, re.S | re.M)
        blocks += re.findall(r"^TIPS\.\w+ = .*?;$", js, re.S | re.M)
    script = "const TIPS = {};\n" + "\n".join(blocks) + "\nconsole.log(JSON.stringify(TIPS));\n"
    return json.loads(subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout)


def rule_breaks(web: Path) -> list[str]:
    """Each break of the rules in the page files of web."""
    out = [f"{f.name}: line-through" for f in sorted(web.iterdir()) if "line-through" in f.read_text()]
    for key, tip in _tips(web).items():
        if tip is None:
            continue
        if len(tip) != 2:
            out.append(f"{key}: {len(tip) - 1} paragraphs")
        text = " ".join(tip[1:])
        if len(re.findall(r"[.!?](?:\s|$)", text)) > 2 or len(text) > MOST_CHARS or ";" in text:
            out.append(f"{key}: {text[:60]}")
    return out


def test_the_pages_follow_the_text_and_style_rules():
    """No page file strikes text through, and every help text is one paragraph of at most two sentences and at most
    200 characters, without ';'."""
    assert rule_breaks(WEB) == []


TITLE_CASES = {
    "Maximum context per request": "Maximum Context per Request",
    "KV cache format": "KV Cache Format",
    "Dense weights in 8-bit blocks": "Dense Weights in 8-bit Blocks",
    "Qwen3.8-27B-QUASAR-NVFP4, 20.6 GB": "Qwen3.8-27B-QUASAR-NVFP4, 20.6 GB",
    "A quarter of free RAM (29 GiB)": "A Quarter of Free RAM (29 GiB)",
    "1 at a time": "1 at a Time",
    "with its model": "With Its Model",
    "draft tokens per step": "Draft Tokens per Step",
    "1.5 tok/s": "1.5 tok/s",
    "reading the headers (2 of 8)… 3 s": "Reading the Headers (2 of 8)… 3 s",
    "Start with this": "Start with This",
}


def test_labels_show_in_title_case():
    """Every label of the pages (titles, section heads, field labels, pills, buttons, tabs, table heads, badges,
    legend labels) shows in Title Case: one rule converts the label elements when they enter the page. Small words stay
    lower case inside a label, and units, formats and model names (words with a capital letter, a digit or a symbol)
    stay as written. Help texts and messages are not label elements."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("no node to run the page's rule")
    js = (WEB / "app.js").read_text()
    rule = re.search(r"const SMALL_WORDS = .*?\nfunction titleCase\(text\) \{.*?\n\}\n", js, re.S).group(0)
    script = rule + f"console.log(JSON.stringify({json.dumps(list(TITLE_CASES))}.map(titleCase)));"
    got = json.loads(subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout)
    assert dict(zip(TITLE_CASES, got)) == TITLE_CASES
    labels = re.search(r"const LABEL_SELECTOR = \[(.*?)\]", js, re.S).group(1)
    for sel in ("h1", "h2", "th", ".field-label", ".pill", ".btn", ".tabs-page button", ".badge", ".legend-fit"):
        assert f'"{sel}"' in labels, sel
    for sentence in (".field-note", ".msg", ".tip-pop p", ".iabout"):
        assert f'"{sentence}"' not in labels, sentence
    assert "new MutationObserver" in js and "titleLabels(document.body)" in js
