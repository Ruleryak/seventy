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
