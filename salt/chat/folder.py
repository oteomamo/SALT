# -*- coding: utf-8 -*-
"""Where conversations live, and what can be known of them unopened.

Nothing here loads a model library, so a program can answer from this
module before it has an encoder.
"""

import json
import os
import re
from datetime import datetime
from pathlib import Path

SESSIONS_DIR = Path(__file__).resolve().parent / "sessions"
BGE_MODEL = "BAAI/bge-small-en-v1.5"

# conversation ids become directory names under SESSIONS_DIR, and those
# end at 255 letters
SESSION_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,254}")


def valid_session_id(cid):
    return bool(SESSION_ID_RE.fullmatch(cid or ""))


def fresh_conversation_id():
    """The time, and two chats started in the same second still differ."""
    return (datetime.now().strftime("chat-%Y%m%d-%H%M%S-")
            + os.urandom(2).hex())


def list_sessions(root):
    """Every conversation on disk, most recently written first.

    Each entry is what can be known without opening a session: its id,
    the turn and sentence counts its config recorded, and when it was
    last written. A session that never got as far as saving, or one
    whose config is lost, is listed with what is knowable rather than
    hidden.
    """
    root = Path(root)
    if not root.is_dir():
        return []
    out = []
    for d in root.iterdir():
        if not d.is_dir() or not valid_session_id(d.name):
            continue
        cfg = {}
        try:
            cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        cfg = cfg if isinstance(cfg, dict) else {}
        try:
            saved = (d / "state.pkl").is_file()
        except OSError:
            saved = True                # closed to this account
        out.append({"conversation_id": cfg.get("conversation_id", d.name),
                    "n_turns": cfg.get("n_turns"),
                    "n_sentences": cfg.get("n_sentences"),
                    "saved": saved,
                    "modified": d.stat().st_mtime,
                    "path": str(d)})
    out.sort(key=lambda s: s["modified"], reverse=True)
    return out


def parse_memory_cap(val):
    """'off', 'auto', 'window', or a positive token count; None when
    unparseable."""
    v = str(val or "").strip().lower()
    if v in ("off", "auto", "window"):
        return v
    try:
        n = int(v)
    except ValueError:
        return None
    return n if n > 0 else None
