"""Slower paths that the engine takes at start, each with its reason: NCCL without peer-to-peer transfers, weight
copies from pageable host memory, layers on PyTorch operations instead of the kernels, weights kept in FP16 instead
of their FP8 block form. The output stays the same; the speed or the GPU memory changes. Each reason is printed once
("seventy: ...") and kept. The engine collects the reasons of every rank when it is ready (Engine.fallbacks); the
API gives them in /info ("fallbacks") and the control panel shows them on its dashboard."""

from __future__ import annotations

_reasons: list[str] = []


def report(text: str) -> None:
    """Print text once and keep it for taken()."""
    if text in _reasons:
        return
    _reasons.append(text)
    print(f"seventy: {text}", flush=True)


def taken() -> list[str]:
    """The reasons reported since the last call, in order; the list then starts empty again."""
    out = list(_reasons)
    _reasons.clear()
    return out


def merged(*lists: list[str]) -> list[str]:
    """The reasons of several ranks in order, each once."""
    out: list[str] = []
    for reasons in lists:
        out.extend(r for r in reasons if r not in out)
    return out
