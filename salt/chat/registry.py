# -*- coding: utf-8 -*-
"""Model registry for saltChat.

Each registered chat model lives under ``salt/models/<alias>/``:

    config.json   loading + generation settings for the model
    weights       symlink to the resolved snapshot in the user's HF cache,
                  or to a model folder of the user's own

Weights are never copied: ``register_model`` downloads through
``huggingface_hub.snapshot_download`` (which reuses the normal HF cache, so a
model already on disk registers instantly) and symlinks the snapshot
directory. Weights are fetched in one form, and an entry is written only once
they are all there. Removing a registry entry never touches the cache. There
is no index file - the directory scan IS the registry, so it cannot fall out
of sync.
"""

import json
import os
import re
import shlex
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

from salt.chat.support import read_config

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

VALID_DTYPES = ("bfloat16", "float16", "float32")
# what a registered model may generate for one chat reply. It is a
# length for an answer to a person, so a call that also has to write its
# working sizes itself from the endpoint's window instead of taking this
CHAT_REPLY_TOKENS = 512
_ALIAS_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# forms of the weights that no backend reads
UNUSED_WEIGHTS = ("*/*.safetensors", "*/*.bin", "*/*.pt", "*.pth", "*.gguf",
                  "*.onnx*", "*.h5", "*.msgpack", "*.ot", "*.tflite",
                  "*.nemo")
# read only where a repo has no other .safetensors files
SPARE_WEIGHTS = ("*.bin", "*.pt", "consolidated*")
_WEIGHTS_RE = re.compile(r"(?!adapter|training_args|optimizer|scheduler|"
                         r"scaler|rng_state).+\.(safetensors|bin|pt)")
_PART_RE = re.compile(r"-\d+-of-(\d+)\.")
STOPPED = ("Stopped before the download was whole. The same command goes on "
           "where it stopped.")


class RegistryError(Exception):
    """User-facing registry failure (bad name, collision, missing entry)."""


def default_alias(hf_id):
    return hf_id.split("/")[-1].lower()


def add_command(hf_id, alias):
    return f"saltChat --add {shlex.quote(hf_id)} --alias {alias} --force"


def missing_weights(cfg):
    """What to tell the user of an entry whose weights are not there."""
    hf_id, alias = cfg["hf_id"], cfg["alias"]
    said = f"Weights for {alias!r} are missing or not complete."
    folder = (hf_id if os.path.isabs(hf_id)
              else _placed_by_hand(_entry_dir(alias)))
    if folder:
        return f"{said} They belong in the folder {folder}"
    return f"{said} Fetch them with: {add_command(hf_id, alias)}"


def _entry_dir(alias):
    return MODELS_DIR / alias


def _weight_files(folder):
    """How many weight files a model folder holds, and how many it needs."""
    try:
        names = os.listdir(folder)
    except OSError:
        names = []
    parts = Counter()
    for name in names:
        if (_WEIGHTS_RE.fullmatch(name)
                and os.path.isfile(os.path.join(folder, name))):
            part = _PART_RE.search(name)
            if part is None:
                return 1, 1
            parts[name[:part.start()], int(part[1])] += 1
    return max(((n, of) for (_, of), n in parts.items()),
               key=lambda p: p[0] >= p[1], default=(0, 1))


def _placed_by_hand(entry):
    """The folder of an entry that --add did not make, None for a link."""
    link = entry / "weights"
    if link.is_dir() and not link.is_symlink():
        return link
    return entry if _weight_files(entry)[0] else None


def _read_entry(alias):
    """(an entry's config.json, or None and what is wrong with it)."""
    try:
        cfg = json.loads((_entry_dir(alias) / "config.json").read_text())
    except FileNotFoundError:
        return None, None
    except (OSError, ValueError) as exc:
        return None, getattr(exc, "strerror", None) or str(exc)
    if not isinstance(cfg, dict) or not isinstance(cfg.get("hf_id"), str):
        return None, "it names no hf_id"
    return cfg, None


def _load_entry(alias):
    cfg = _read_entry(alias)[0]
    if cfg is None:
        return None
    link = _entry_dir(alias) / "weights"
    held, needed = _weight_files(link)
    return {**cfg, "alias": alias, "path": str(link),
            "downloaded": held >= needed}


def _download_error(hf_id, exc):
    from huggingface_hub.errors import RepositoryNotFoundError
    msg = f"Download failed for {hf_id!r} ({type(exc).__name__}: {exc})"
    if type(exc) is RepositoryNotFoundError:    # a gated one is known
        return msg + ("\nHuggingFace knows no repository of that name, or "
                      "it is private. Check the name first.")
    low = str(exc).lower()
    if "gated" in low or "401" in low or "403" in low or "restricted" in low:
        msg += ("\nThis repo is gated: request access on huggingface.co, "
                "then run `hf auth login` or `export HF_TOKEN=hf_...`.")
    return msg


def local_folder(name):
    """The model folder a name points at, None for a HuggingFace id."""
    path = os.path.realpath(os.path.expanduser(name))
    if name and os.path.isfile(os.path.join(path, "config.json")):
        return path
    if name.startswith(("/", "~", "./", "../")):
        raise RegistryError(f"There is no model folder {path}. It would "
                            f"hold a config.json and the weights.")
    return None


def fetch_config(hf_id):
    """The repo's own config.json, or None when it has none."""
    from huggingface_hub import constants, hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError
    try:
        path = hf_hub_download(hf_id, "config.json",
                               local_files_only=constants.HF_HUB_OFFLINE)
    except EntryNotFoundError:
        return None
    except KeyboardInterrupt:
        raise RegistryError(STOPPED) from None
    except Exception as exc:
        raise RegistryError(_download_error(hf_id, exc)) from exc
    try:
        config = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return config if isinstance(config, dict) else None


def _fetch(hf_id, skip):
    """The cached snapshot of a repo, with every file but the skipped."""
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(repo_id=hf_id, ignore_patterns=list(skip))
    except KeyboardInterrupt:
        raise RegistryError(STOPPED) from None
    except Exception as exc:
        # offline, a copy that only lacks its README is still a model
        path = getattr(exc, "snapshot_path", None)
        if path is None:
            raise RegistryError(_download_error(hf_id, exc)) from exc
        return path


def _fetch_weights(hf_id):
    """The snapshot of a repo with its weights in one form."""
    path = _fetch(hf_id, UNUSED_WEIGHTS + SPARE_WEIGHTS)
    if not _weight_files(path)[0]:
        path = _fetch(hf_id, UNUSED_WEIGHTS)
    return path


def _check_weights(name, folder):
    """Refuse a folder that no backend could load a model from."""
    held, needed = _weight_files(folder)
    local = os.path.isabs(name)
    if not held:
        raise RegistryError(
            f"{name!r} has no weights that can be loaded here. That "
            f"takes the .safetensors or .bin files of a whole model, not "
            f"GGUF files or an adapter alone."
            + ("" if local else " If the network was off, run the same "
               "command again with a connection."))
    if held < needed:
        raise RegistryError(
            f"Only {held} of the {needed} weight files of {name!r} are "
            + ("in that folder." if local else "on this machine. Run the "
               "same command again with a network connection, it goes on "
               "where it stopped."))
    files = (list(Path(folder).glob("*.safetensors"))
             or Path(folder).glob("*.bin"))
    if local and any(f.is_file() and f.stat().st_size < 200 for f in files):
        raise RegistryError(
            f"The weights in {name} are pointers, not the files themselves. "
            f"Run `git lfs pull` in that folder first.")


def register_model(hf_id, alias=None, *, dtype=None,
                   attn_implementation=None,
                   max_new_tokens=CHAT_REPLY_TOKENS,
                   temperature=0.7, force=False, on_config=None):
    """Download ``hf_id`` (into the normal HF cache) and register it.

    ``hf_id`` may also be the path of a model folder, which is used where it
    is. Creates ``salt/models/<alias>/`` with a ``weights`` symlink to the
    model's files plus a ``config.json``. Returns the entry dict (with
    ``path``). ``force`` on the model the alias already holds keeps the
    settings in its config.json, all but a dtype or attention named here.
    ``on_config`` is handed the model's own config.json before the download.
    """
    hf_id = (hf_id or "").strip()
    alias = alias or default_alias(os.path.abspath(hf_id))
    folder = local_folder(hf_id)
    hf_id = folder or hf_id
    if "/" not in hf_id:
        raise RegistryError(
            f"{hf_id!r} is not a full HuggingFace id (expected 'org/name', "
            f"e.g. meta-llama/Llama-3.1-8B-Instruct) or a model folder.")
    if dtype and dtype not in VALID_DTYPES:
        raise RegistryError(f"dtype must be one of {VALID_DTYPES}, got {dtype!r}")
    if not _ALIAS_RE.fullmatch(alias):
        raise RegistryError(
            f"alias {alias!r} may only contain letters, digits, '.', '_', "
            f"'-'. Pick one with --alias.")
    entry = _entry_dir(alias)
    if entry.exists() and not entry.is_dir():
        raise RegistryError(
            f"Alias {alias!r} collides with the file {entry}; pick another alias.")
    placed = _placed_by_hand(entry)
    if placed:
        raise RegistryError(
            f"{placed} was put there by hand, and --add leaves it as it is. "
            f"Move it away first, or pick another name with --alias.")
    old = _read_entry(alias)[0] or {}
    if (entry / "config.json").exists() and not force:
        raise RegistryError(
            f"Alias {alias!r} already registered (holds "
            f"{old.get('hf_id', 'an unreadable entry')}). Pick another "
            f"alias, or replace it with: {add_command(hf_id, alias)}")

    if on_config is not None:
        on_config(read_config(folder) if folder else fetch_config(hf_id))
    source = folder or _fetch_weights(hf_id)
    _check_weights(hf_id, source)

    if old.get("hf_id", "").lower() != hf_id.lower():
        old = {}
    cfg = {
        "alias": alias,
        "hf_id": hf_id,
        "dtype": "bfloat16",
        "attn_implementation": "sdpa",
        "gen": {"max_new_tokens": int(max_new_tokens),
                "temperature": float(temperature),
                "do_sample": temperature > 0,
                "top_p": 0.9},
        **old,
        "registered_at": datetime.now().isoformat(timespec="seconds"),
    }
    cfg.update(alias=alias, hf_id=hf_id)
    if dtype:
        cfg["dtype"] = dtype
    if attn_implementation:
        cfg["attn_implementation"] = attn_implementation

    entry.mkdir(parents=True, exist_ok=True)
    draft = entry / f".draft-{os.getpid()}"
    try:
        os.symlink(source, draft)
        os.replace(draft, entry / "weights")
        draft.write_text(json.dumps(cfg, indent=2))
        os.replace(draft, entry / "config.json")
    finally:
        draft.unlink(missing_ok=True)
    return {**cfg, "path": str(entry / "weights"), "downloaded": True}


def _aliases():
    if not MODELS_DIR.exists():
        return []
    return [d.name for d in sorted(MODELS_DIR.iterdir()) if d.is_dir()]


def list_models():
    """All registered models, sorted by alias."""
    return [cfg for cfg in map(_load_entry, _aliases()) if cfg is not None]


def broken_entries():
    """(alias, what is wrong) for every config.json that cannot be read."""
    return [(alias, fault) for alias in _aliases()
            if (fault := _read_entry(alias)[1])]


def resolve_model(name):
    """Resolve an alias or a full HF id to a registry entry."""
    if _ALIAS_RE.fullmatch(name or ""):
        fault = _read_entry(name)[1]
        if fault:
            raise RegistryError(f"{_entry_dir(name) / 'config.json'} cannot "
                                f"be read: {fault}")
        cfg = _load_entry(name)
        if cfg is not None:
            return cfg
    for entry in list_models():
        if entry["hf_id"].lower() == (name or "").lower():
            return entry
    known = ", ".join(m["alias"] for m in list_models()) or "none registered"
    raise RegistryError(
        f"No registered model matches {name!r} (known: {known}). "
        f"Register it with: saltChat --add <hf_id>")


def remove_model(name):
    """Delete a registry entry, never the weights. Returns its alias and
    the folder that holds them, None when there is none."""
    names = [name] if name in _aliases() else [
        m["alias"] for m in list_models()
        if m["hf_id"].lower() == (name or "").lower()]
    if not names:
        known = ", ".join(_aliases()) or "none registered"
        raise RegistryError(f"No registered model matches {name!r} "
                            f"(known: {known}).")
    if len(names) > 1:
        raise RegistryError(f"{name!r} is registered as {', '.join(names)}. "
                            f"Name the one to remove.")
    entry = _entry_dir(names[0])
    if _placed_by_hand(entry) == entry:
        raise RegistryError(f"{entry} is a model folder that was put there "
                            f"by hand, so it is left as it is.")
    weights = Path(os.path.realpath(entry / "weights"))
    if weights.parent.parent.name.startswith("models--"):
        weights = weights.parent.parent     # the repo's HF cache folder
    for part in (entry / "weights", entry / "config.json"):
        if part.is_symlink() or part.is_file():
            part.unlink()
    shutil.rmtree(entry / "tokenizer", ignore_errors=True)
    try:
        entry.rmdir()
    except OSError:
        pass    # what else is in there was put there by hand
    return names[0], weights if weights.exists() else None
