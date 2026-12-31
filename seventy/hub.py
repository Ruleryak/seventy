"""Model names on the command line: a checkpoint folder, a Hugging Face model ID or a GGUF variant of one. No PyTorch.

A name that is a folder on this machine is used as it is. A name of the form owner/name is a model ID:
huggingface_hub.snapshot_download gets it into the Hugging Face cache and gives its folder there. A GGUF model on the
Hub is named as owner/name:VARIANT, owner/name/SUBFOLDER or owner/name/FILE.gguf (resolve_gguf): the engine gets the
files of that variant, the configuration and tokenizer files of the base model and the vision projector file, and
links them into a model folder in default_home()/models, the same folder that the panel's Download makes. A model ID
of a GGUF repository with one model variant gets that variant in the same way; one with several variants is refused
before any download, with the names to give (gguf_repo_problem). It uses the settings of huggingface_hub (HF_HOME,
HF_HUB_CACHE, HF_ENDPOINT, HF_TOKEN, HF_HUB_OFFLINE) and does not download again the files that are already in the
cache, the same as `hf download`. Without the Hub, a GGUF model folder made before is used.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

_PART = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SPLIT = re.compile(r"-\d{5}-of-\d{5}$")


def hub_cache() -> Path:
    """The Hugging Face cache folder of huggingface_hub's settings: HF_HUB_CACHE, else HF_HOME/hub, else
    ~/.cache/huggingface/hub."""
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    home = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    return home / "hub"


class ModelNotFound(Exception):
    """The name is not a folder, or the Hub (or the cache) cannot give the model ID."""


def default_home() -> Path:
    """The panel home: $SEVENTY_HOME, else $XDG_STATE_HOME/seventy, else ~/.local/state/seventy."""
    if os.environ.get("SEVENTY_HOME"):
        return Path(os.environ["SEVENTY_HOME"])
    state = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(state) / "seventy"


def models_dir() -> Path:
    """The folder of the GGUF model folders that resolve_gguf and the panel's Download make: default_home()/models."""
    return default_home() / "models"


def is_model_id(name: str) -> bool:
    """True when name has the form owner/name of a Hugging Face model ID."""
    parts = name.split("/")
    return (len(parts) == 2 and all(_PART.match(p) and ".." not in p and "--" not in p for p in parts)
            and len(name) <= 96)


def gguf_name(name: str) -> tuple[str, str] | None:
    """(model ID, variant) of the name of a GGUF model on the Hub: owner/name:VARIANT, or owner/name/PATH with PATH
    a subfolder or a GGUF file of the repository (pick_variant). None for another name."""
    if ":" in name:
        repo, part = name.split(":", 1)
    else:
        parts = name.split("/")
        if len(parts) < 3:
            return None
        repo, part = "/".join(parts[:2]), "/".join(parts[2:])
    part = part.rstrip("/")
    if (not is_model_id(repo) or not part or any(c.isspace() for c in part)
            or any(p in ("", ".", "..") for p in part.split("/"))):
        return None
    return repo, part


def resolve(name: str, what: str = "model", draft_mtp: bool = False, vision: bool = True) -> str:
    """The checkpoint folder for name: the folder itself, the cache folder of the model ID (downloaded first; of a
    mixed repository, panel.models.is_mixed_files, its safetensors model without the GGUF files), or the model folder
    of a GGUF variant (resolve_gguf; draft_mtp and vision as there; also a variant of a mixed repository)."""
    folder = Path(name).expanduser()
    if folder.is_dir():
        return str(folder)
    pick = gguf_name(name)
    if pick is not None:
        try:
            return resolve_gguf(*pick, what=what, draft_mtp=draft_mtp, vision=vision)
        except ModelNotFound as e:
            if ":" in name:
                raise
            raise ModelNotFound(f"the {what} {name!r} is not a folder; as a GGUF model on the Hub: {e}") from e
    if not is_model_id(name):
        raise ModelNotFound(f"the {what} {name!r} is not a folder, and it is not a model ID of the form owner/name or "
                            f"a GGUF model of the form owner/name:VARIANT")
    from huggingface_hub import HfApi, snapshot_download

    try:
        files = HfApi().list_repo_files(name)
    except Exception as e:
        made = made_folder(name, None)
        if made is not None:
            return str(made)
        try:
            return snapshot_download(name, local_files_only=True)
        except Exception as cached:
            raise ModelNotFound(f"cannot get the {what} {name} from the Hugging Face Hub (its file list: "
                                f"{type(e).__name__}: {e}; the cache: {type(cached).__name__}: {cached})") from e
    why = gguf_repo_problem(name, files)
    if why:
        raise ModelNotFound(why)
    if gguf_repo_variants(files):
        return resolve_gguf(name, None, what=what, draft_mtp=draft_mtp, vision=vision)
    from .panel.models import is_mixed_files

    try:
        return snapshot_download(name, ignore_patterns=["*.gguf"] if is_mixed_files(files) else None)
    except Exception as e:
        raise ModelNotFound(f"cannot get the {what} {name} from the Hugging Face Hub: {type(e).__name__}: {e}") from e


def gguf_repo_variants(files) -> list[str]:
    """The GGUF model variants (panel.models.gguf_variants) of a repository with these files that a download of the
    whole repository cannot give as one checkpoint folder: [] for a repository without GGUF files, with safetensors
    files, with drafter files only, or with one variant beside the base model's config.json."""
    files = list(files)
    if not any(f.endswith(".gguf") for f in files) or any(f.endswith(".safetensors") for f in files):
        return []
    from .panel.models import gguf_variants

    variants = sorted(gguf_variants(files))
    return [] if len(variants) == 1 and "config.json" in files else variants


def gguf_repo_problem(name: str, files=None) -> str | None:
    """Why the model ID name of a GGUF repository needs a variant, or None: more than one model variant
    (gguf_repo_variants; a download of the whole repository would fetch all of them). files: the Hub's file list
    (read when None; no file is read). Raises the Hub's error when the list cannot be read."""
    if files is None:
        from huggingface_hub import HfApi

        files = HfApi().list_repo_files(name)
    variants = gguf_repo_variants(files)
    if len(variants) < 2:
        return None
    return (f"{name} holds {len(variants)} GGUF models ({', '.join(variants)}); a download of the whole repository "
            f"would fetch all of them, and seventy reads one model per folder: give one of them as {name}:VARIANT, "
            f"for example --model {name}:{variants[0]}")


def pick_variant(repo: str, variants: list[dict], part: str | None) -> dict:
    """The variant ({"name", "files", "reasons"}, as check_gguf_remote gives them) that part names: its name (any
    case); else one of its files (repository path or file name); else its subfolder, or the end of its file names
    after a dash (UD-Q4_K_XL for Model-UD-Q4_K_XL.gguf, without the split suffix). None: the only variant. Raises
    ModelNotFound for no variant, for more than one, and for a variant that seventy cannot read (its reasons)."""
    usable = sorted(v["name"] for v in variants if not v["reasons"])
    names = f"its variants: {', '.join(usable)}" if usable else "seventy reads none of its variants"
    if part is None:
        if len(variants) != 1:
            raise ModelNotFound(f"{repo} holds {len(variants)} GGUF models: give one as {repo}:VARIANT ({names})")
        found = variants
    else:
        p = part.lower()

        def ends(v: dict) -> bool:
            stems = [_SPLIT.sub("", Path(f).stem).lower() for f in v["files"]]
            folders = [str(Path(f).parent).lower() for f in v["files"]]
            return p in folders or any(s == p or s.endswith("-" + p) for s in stems)

        tiers = ([v for v in variants if v["name"].lower() == p],
                 [v for v in variants if any(f.lower() == p or Path(f).name.lower() == p for f in v["files"])],
                 [v for v in variants if ends(v)])
        found = next((t for t in tiers if t), [])
        if not found:
            raise ModelNotFound(f"{repo} has no GGUF model {part!r} ({names})")
        if len(found) > 1:
            raise ModelNotFound(f"{part!r} names {len(found)} GGUF models of {repo} "
                                f"({', '.join(v['name'] for v in found)}): give one of these names")
    v = found[0]
    if v["reasons"]:
        raise ModelNotFound(f"seventy cannot serve {repo}:{v['name']}: " + "; ".join(v["reasons"]))
    return v


def made_folder(repo: str, part: str | None) -> Path | None:
    """The GGUF model folder in models_dir() that the panel or resolve_gguf made for repo's variant that part names
    (pick_variant on the folders' variants and model files), or None."""
    from .panel.models import gguf_source, gguf_variants

    found = []
    root = models_dir()
    for folder in sorted(root.iterdir()) if root.is_dir() else ():
        source = gguf_source(folder)
        if source is not None and source[0] == repo:
            files = [f for v in gguf_variants([p.name for p in folder.glob("*.gguf")]).values() for f in v]
            found.append({"name": source[1], "files": files, "reasons": [], "folder": folder})
    try:
        return pick_variant(repo, found, part)["folder"] if found else None
    except ModelNotFound:
        return None


def resolve_gguf(repo: str, part: str | None, what: str = "model", draft_mtp: bool = False,
                 vision: bool = True) -> str:
    """The model folder of the GGUF variant of repo that part names (pick_variant; None: the only one), made in
    models_dir() as the panel's Download makes it (panel.models.gguf_fetch and gguf_link): the variant's files, the
    configuration and tokenizer files of the base model (panel.models.check_gguf_remote finds it from the Hub's file
    lists and model cards; no model file is read before its download), the n-gram table that is the last file of the
    variant's split model when the repository keeps it apart (panel.models.gguf_variant_tables: the largest one) and,
    with vision, the vision projector file of the repository. With draft_mtp, when the downloaded model has no MTP
    layer (config.has_mtp): the repository's MTP file (or the Inkling 2 DSpark drafter file), else for the
    architectures of panel.models.MTP_FROM_GGML_ORG the MTP file of ggml-org's GGUF repository of the base model.
    Without the Hub, the folder made before (made_folder)."""
    from huggingface_hub import HfApi, hf_hub_download

    from .panel import models as pm

    label = f"{repo}:{part}" if part else repo
    try:
        info = HfApi().model_info(repo, files_metadata=True)
    except Exception as e:
        made = made_folder(repo, part)
        if made is not None:
            return str(made)
        raise ModelNotFound(f"cannot get the {what} {label} from the Hugging Face Hub ({type(e).__name__}: {e}), and "
                            f"{models_dir()} has no model folder of it") from e
    files = {s.rfilename: s.size or 0 for s in info.siblings or []}
    if not any(f.endswith(".gguf") for f in files):
        raise ModelNotFound(f"{repo} has no GGUF files: give the model ID {repo} without {part!r}")
    if not pm.gguf_variants(files, files) and pm.gguf_drafter_files(files):
        raise ModelNotFound(f"{repo} holds a GGUF drafter, not a model: give it as --draft-model {repo}")
    check = pm.check_gguf_remote(repo, info, files, None, None, None)
    if check.kind != "gguf":
        raise ModelNotFound(f"{repo} holds a GGUF drafter, not a model: give it as --draft-model {repo}")
    v = pick_variant(repo, check.details["variants"], part)
    if not check.ok:
        raise ModelNotFound(f"seventy cannot serve {repo}:{v['name']}: " + "; ".join(check.reasons))
    d = check.details
    table = next((t for t in v.get("tables", []) if t["file"] == v.get("table")), None)
    g = {"variant": v["name"], "files": v["files"], "base": d["base_model"], "mtp": None,
         "mmproj": d.get("mmproj_file") if vision else None,
         "table": {"file": table["file"], "as": table["as"]} if table else None}
    from .config import has_mtp
    from .gguf import model_architecture

    try:
        folder = pm.gguf_link(models_dir(), repo, v["name"], pm.gguf_fetch(repo, g))
        if draft_mtp and not has_mtp(folder):
            mtp = d.get("mtp_file")
            if mtp is None and model_architecture(folder) in pm.MTP_FROM_GGML_ORG:
                mtp = pm.ggml_org_mtp(d["base_model"])
            if mtp is not None:
                pm.gguf_link(models_dir(), repo, v["name"],
                             {Path(mtp["file"]).name: Path(hf_hub_download(mtp["repo"], mtp["file"]))})
    except Exception as e:
        raise ModelNotFound(f"cannot get the {what} {repo}:{v['name']} from the Hugging Face Hub: "
                            f"{type(e).__name__}: {e}") from e
    return str(folder)
def resolve_loop_adapter(name: str) -> str:
    """The loop adapter file for name (config.loop_adapter_file): a file or folder as it is; of a model ID, the first
    of config.LOOP_ADAPTER_FILES that the Hugging Face cache holds with its companion files
    (config.loop_adapter_companions), else the first that the repository has (config.loop_adapter_choice), downloaded
    with its companion files and nothing else."""
    from .config import LOOP_ADAPTER_FILES, loop_adapter_choice, loop_adapter_companions, loop_adapter_file

    path = Path(name).expanduser()
    if not path.exists():
        if not is_model_id(name):
            raise ModelNotFound(f"the loop adapter {name!r} is not a file or folder, and it is not a model ID")
        from huggingface_hub import HfApi, hf_hub_download, try_to_load_from_cache

        for f in LOOP_ADAPTER_FILES:
            found = [try_to_load_from_cache(name, x) for x in (f, *loop_adapter_companions(f))]
            if all(isinstance(x, str) for x in found):
                return found[0]
        try:
            choice = loop_adapter_choice(HfApi().list_repo_files(name))
            if choice is None:
                raise ModelNotFound(f"{name} has no loop adapter (one of {', '.join(LOOP_ADAPTER_FILES)} with its "
                                    f"companion files)")
            for f in choice[1:]:
                hf_hub_download(name, f)
            return hf_hub_download(name, choice[0])
        except ModelNotFound:
            raise
        except Exception as e:
            raise ModelNotFound(f"cannot get the loop adapter {name} from the Hugging Face Hub: "
                                f"{type(e).__name__}: {e}") from e
    try:
        return str(loop_adapter_file(path))
    except FileNotFoundError as e:
        raise ModelNotFound(str(e)) from e


LORA_FILES = ("adapter_config.json", "adapter_model.safetensors")
"""The files of a PEFT LoRA adapter (seventy.lora.CONFIG and WEIGHTS)."""


def resolve_lora(name: str) -> str:
    """The LoRA adapter for name (seventy.lora.adapter_file): a file or folder as it is; of a model ID, its snapshot
    folder in the Hugging Face cache when that holds adapter_config.json and adapter_model.safetensors, else these two
    files downloaded and nothing else (an adapter repository can also hold large merged models); of a repository of
    GGUF LoRA files (lora_gguf_files), its one GGUF LoRA file, or with owner/name:FILE the file FILE (from the
    cache, else downloaded alone)."""
    path = Path(name).expanduser()
    if path.exists():
        return str(path)
    named = gguf_name(name) if ":" in name else None
    if not is_model_id(name) and named is None:
        raise ModelNotFound(f"the LoRA adapter {name!r} is not a file or folder, and it is not a model ID")
    from huggingface_hub import HfApi, hf_hub_download, try_to_load_from_cache

    if named is not None:
        return _lora_file(*named)
    found = [try_to_load_from_cache(name, f) for f in LORA_FILES]
    if all(isinstance(f, str) for f in found):
        return str(Path(found[0]).parent)
    try:
        files = HfApi().list_repo_files(name)
    except Exception as e:
        raise ModelNotFound(f"cannot get the LoRA adapter {name} from the Hugging Face Hub: "
                            f"{type(e).__name__}: {e}") from e
    ggufs = lora_gguf_files(files)
    if not all(f in files for f in LORA_FILES) and ggufs:
        if len(ggufs) > 1:
            raise ModelNotFound(f"{name} holds {len(ggufs)} GGUF LoRA files ({', '.join(ggufs)}); give one as "
                                f"{name}:FILE")
        return _lora_file(name, ggufs[0])
    try:
        hf_hub_download(name, LORA_FILES[0])
        return str(Path(hf_hub_download(name, LORA_FILES[1])).parent)
    except Exception as e:
        raise ModelNotFound(f"cannot get the LoRA adapter {name} from the Hugging Face Hub "
                            f"({' and '.join(LORA_FILES)}): {type(e).__name__}: {e}") from e


def lora_gguf_files(files) -> list[str]:
    """The GGUF files of a repository that are LoRA adapters by name ("lora" in the path, as llama.cpp's
    convert_lora_to_gguf names them; not vision projectors), in name order."""
    from .gguf import is_projector_name

    return sorted(f for f in files if f.endswith(".gguf") and "lora" in f.lower() and not is_projector_name(f))


def _lora_file(repo: str, file: str) -> str:
    """The path of the GGUF LoRA file file of the repository repo: from the Hugging Face cache, else downloaded
    alone."""
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    cached = try_to_load_from_cache(repo, file)
    if isinstance(cached, str):
        return cached
    try:
        return hf_hub_download(repo, file)
    except Exception as e:
        raise ModelNotFound(f"cannot get the LoRA adapter file {file} of {repo} from the Hugging Face Hub: "
                            f"{type(e).__name__}: {e}") from e


def adapter_name(name: str, path: str) -> str:
    """The name of a LoRA adapter given without NAME= (--lora-modules): the stem of a file, else served_name (the
    repository name of a model ID or of a Hugging Face cache folder, else the folder name)."""
    return Path(path).stem if Path(path).is_file() else served_name(name, path)


def served_name(name: str, folder: str) -> str:
    """The model name that the API shows: the name part of a model ID, else the folder name.

    A folder in the Hugging Face cache (models--owner--name/snapshots/<commit>) also gives the name part of its
    model ID, not the commit.
    """
    parts = Path(os.path.abspath(folder)).parts
    for i, part in enumerate(parts[:-1]):
        if part.startswith("models--") and parts[i + 1] == "snapshots" and "--" in part[len("models--"):]:
            return part[len("models--"):].split("--", 1)[1]
    if is_model_id(name) and not Path(name).expanduser().is_dir():
        return name.split("/", 1)[1]
    return os.path.basename(os.path.normpath(folder))
