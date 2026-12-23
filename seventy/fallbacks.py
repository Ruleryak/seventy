"""Slower paths that the engine takes at start, each with its reason: NCCL without peer-to-peer transfers, weight
copies from pageable host memory, layers on PyTorch operations instead of the kernels, weights kept in FP16 instead
of their FP8 block form. The output stays the same; the speed or the GPU memory changes. Each reason is printed once
("seventy: ...") and kept. The engine collects the reasons of every rank when it is ready (Engine.fallbacks); the
API gives them in /info ("fallbacks") and the control panel shows them on its dashboard."""

from __future__ import annotations

_reasons: dict[str, list[str]] = {}

SHOWN_ITEMS = 4
"""Items (for example module names) that a reason names before "and N more"."""


def report(text: str, item: str | None = None) -> None:
    """Print text once and keep it for taken(); item: what the reason applies to (each kept once, listed after the
    text; the first is printed with it)."""
    items = _reasons.get(text)
    if items is None:
        _reasons[text] = items = []
        print(f"seventy: {text}" + (f": {item}" if item else ""), flush=True)
    if item and item not in items:
        items.append(item)


def _line(text: str, items: list[str]) -> str:
    """text with its first SHOWN_ITEMS items."""
    if not items:
        return text
    more = len(items) - SHOWN_ITEMS
    return f"{text}: {', '.join(items[:SHOWN_ITEMS])}" + (f" and {more} more" if more > 0 else "")


def taken() -> list[str]:
    """The reasons reported since the last call, in order, each with its items; the list then starts empty again."""
    out = [_line(text, items) for text, items in _reasons.items()]
    _reasons.clear()
    return out


def merged(*lists: list[str]) -> list[str]:
    """The reasons of several ranks in order, each once."""
    out: list[str] = []
    for reasons in lists:
        out.extend(r for r in reasons if r not in out)
    return out
