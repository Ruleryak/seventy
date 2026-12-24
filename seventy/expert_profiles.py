"""Expert profiles (--expert-profile): files of expert use counts per MoE layer, and the built-in ones in
seventy/profiles. With experts in host memory the most used experts stay on the GPU; a model without a profile keeps
them in expert number order (the lowest numbers on the GPU). No PyTorch, so the panel reads them too.

A given profile file is checked before the engine loads the model (profile_problem): a file of another model or
version, or a file that is not a profile, stops the start with the reason (the engine would otherwise not use it and
replace it with this model's counts when it stops)."""

from __future__ import annotations

import functools
import json
from pathlib import Path

PROFILE_VERSION = 1
BUILTIN = Path(__file__).resolve().parent / "profiles"
"""The folder of the built-in profiles."""


def profile_key(cfg) -> dict:
    """What an expert profile must match: the model family and the shape of its experts and router (quantizations of
    one model match). cfg: a TextConfig."""
    family = getattr(cfg, "family", "qwen")
    if family == "qwen":
        family = "qwen4_exp" if cfg.exp is not None else "qwen3_5_moe"
    return {"family": family, "layers": cfg.num_layers,
            "experts": cfg.num_experts, "top_k": cfg.experts_per_token, "hidden": cfg.hidden_size}


def load_profile(path, cfg) -> dict[str, list[int]] | None:
    """The expert ranking of a profile file (moe.save_profile, or a built-in file) for cfg: per MoE layer prefix, the
    expert ids by count, most used first. None when the file is missing or is for another model."""
    p = Path(path)
    if not p.is_file():
        return None
    data = json.loads(p.read_text())
    if data.get("version") != PROFILE_VERSION or data.get("key") != profile_key(cfg):
        return None
    if "ranking" in data:
        return {k: list(v) for k, v in data["ranking"].items()}
    return {k: sorted(range(len(v)), key=lambda e: (-v[e], e)) for k, v in data["counts"].items()}


def builtin_profile(cfg) -> dict[str, list[int]] | None:
    """The built-in expert profile for cfg's model (seventy/profiles/*.json), if one matches."""
    for f in sorted(BUILTIN.glob("*.json")):
        found = load_profile(f, cfg)
        if found is not None:
            return found
    return None


@functools.lru_cache(maxsize=1)
def _builtin_keys() -> frozenset[str]:
    """The keys (profile_key, as sorted JSON) of the built-in profiles of this version."""
    return frozenset(json.dumps(json.loads(f.read_text()).get("key"), sort_keys=True)
                     for f in BUILTIN.glob("*.json"))


def has_builtin_profile(cfg) -> bool:
    """Whether a built-in profile matches cfg's model (as builtin_profile, without reading the rankings)."""
    return json.dumps(profile_key(cfg), sort_keys=True) in _builtin_keys()


def profile_problem(path, cfg) -> str | None:
    """Why the file path cannot be the expert profile of cfg's model, or None: a file that is not there (the engine
    makes it when it stops) and a profile of this model are fine; a folder, a file that is not a profile, a profile of
    another version or of another model are not."""
    p = Path(path)
    if p.is_dir():
        return "it is a folder; give the path of a file"
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text())
    except (OSError, ValueError) as e:
        return f"it is not an expert profile ({type(e).__name__}: {e})"
    if not isinstance(data, dict) or data.get("version") != PROFILE_VERSION:
        return "it is not an expert profile of this version of seventy"
    if data.get("key") != profile_key(cfg):
        return (f"it is the profile of another model ({data.get('key')}; this model: {profile_key(cfg)}), which the "
                f"engine would replace with this model's counts")
    return None
