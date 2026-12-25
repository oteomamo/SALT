# -*- coding: utf-8 -*-
"""Files that salt-mcp reads itself, for a client that has only a path.

A question about a file is answered with the sentences SALT keeps of a text
for a question. The file is encoded once and stays ready, so the next
question about it takes a fraction of a second.
"""

import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from salt.mcp.errors import ToolError
from salt.mcp.memory import (Book, closeness, count_tokens, says_all,
                             shared_words, terms_of)
from salt.mcp.text import asked_for, coded, heads, holding, pick

# how many files stay ready, and how long one question reads on in a file.
# The parts that share words with it go first, and the next question goes
# on where this one stopped
KEPT_FILES = 4
ENCODE_S = 20
BATCH = 32
# a file whose sentences are all further from the question than this may
# not answer it
FAR = 0.56
GAP = "\n... "


def read_file(path, max_chars, doc_root):
    """The text of a file, its path, how many pages it has and what of it
    could not be read.

    A server started with --doc-root reads paths only from under that
    folder, where a relative one starts. The check runs on the resolved
    path, so a symlink pointing out of the root is outside it, and it
    runs before the file is looked for, so a refusal never reports
    whether a file beyond the root exists.
    """
    from salt.chat.pdfio import (PLAIN_SUFFIXES, ExtractionError,
                                 read_document)
    target = Path(doc_root or "", Path(str(path)).expanduser()).resolve()
    if doc_root is not None and not target.is_relative_to(doc_root):
        raise ToolError("invalid_argument",
                        f"this server reads documents only from under "
                        f"{doc_root} (--doc-root), and that path is "
                        f"outside it")
    if not target.is_file():
        raise ToolError("not_found", f"no such file: {target}")
    size = target.stat().st_size
    if (max_chars and size > 4 * max_chars
            and target.suffix.lower() in PLAIN_SUFFIXES):
        # no character takes more than four bytes, so nobody has to
        # read this one to know
        raise ToolError("too_large",
                        f"{target.name} is {size} bytes of text and "
                        f"this server accepts {max_chars} characters "
                        f"(--max-ingest-chars)")
    warnings = []
    try:
        body, n_pages = read_document(target, warnings.append)
    except (ExtractionError, OSError) as exc:
        raise ToolError("invalid_argument", exc) from exc
    if max_chars and len(body) > max_chars:
        # the same bound the text form meets, applied to what the
        # file turned out to hold - a path is just a text this
        # server read itself
        raise ToolError("too_large",
                        f"{target.name} is {len(body)} characters of "
                        f"text and this server accepts {max_chars} "
                        f"(--max-ingest-chars)")
    return body, target, n_pages, warnings


class File(Book):
    """A file as a lookup reads it."""

    def __init__(self, engine, body, target, n_pages, warnings):
        from salt.chat.pdfio import split_document_sentences
        from salt.engine.session_trie import _chunk_by_tokens
        units = []
        for unit in split_document_sentences(body):
            units += _chunk_by_tokens(" ".join(unit.split()),
                                      engine.tokenizer)
        texts = [unit for unit in units if any(map(str.isalnum, unit))]
        n = len(texts)
        if not n:
            raise ToolError("invalid_argument",
                            f"there is no text in {target.name}")
        super().__init__(SimpleNamespace(
            conversation_id=target.name, texts=texts, roles=["doc"] * n,
            turns=[0] * n, sources=[target.name] * n, origins=[None] * n,
            timestamps=[None] * n, n_words=[len(t.split()) for t in texts],
            alive=[True] * n, embeddings=np.zeros(
                (n, engine.model.config.hidden_size), np.float32)))
        self.n_pages, self.n_raw = n_pages, len(units)
        columns = {" ".join(row.split()) for row in heads(body.splitlines())}
        self.heads = {i for i, text in enumerate(texts) if text in columns}
        self.read = {}          # what the encoder found in a row
        self.warnings = warnings

    def encode(self, engine, question, named=frozenset()):
        """Read on for ENCODE_S seconds, first where the `named` rows are."""
        from salt.engine.compressor import build_prose_sent_data
        shared, _ = shared_words([self], terms_of(question))
        parts = [range(a, min(a + BATCH, len(self.texts)))
                 for a in range(0, len(self.texts), BATCH)]
        end = time.monotonic() + ENCODE_S
        for part in sorted((p for p in parts if p[0] not in self.read),
                           key=lambda p: (named.isdisjoint(p),
                                          self.heads.isdisjoint(p),
                                          -shared[p].max())):
            found, *_ = build_prose_sent_data(
                [self.texts[i] for i in part], engine.tokenizer,
                engine.model, engine.device, engine.args.max_keywords_ratio,
                engine.args.theme_percentile)
            for i, row in zip(part, found):
                self.read[i] = {**row, "sent_idx": i}
                self.vectors[i] = row["embedding_l2"]
            if time.monotonic() > end:
                break


def opened(engine, path, max_chars, doc_root):
    """The file, as it was read for the question before when it has not
    changed since."""
    target = Path(doc_root or "", Path(str(path)).expanduser()).resolve()
    try:
        at = target.stat()
        key = target, at.st_mtime_ns, at.st_size
    except OSError:
        key = None
    book = engine.files.pop(key, None)
    if book is None:
        book = File(engine, *read_file(path, max_chars, doc_root))
    engine.files[key] = book
    if len(engine.files) > KEPT_FILES:
        engine.files.pop(next(iter(engine.files)))
    return book


def ask(engine, path, question, budget, max_chars, doc_root, least, most):
    """The sentences of a file that answer a question, in their order: a
    `budget` share of its words, from `least` to `most` of them."""
    engine.ready()
    book = opened(engine, path, max_chars, doc_root)
    total = sum(book.n_words)
    room = max(int(total * budget), least)
    room = room if most is None else min(room, most)
    rows, note, coverage = book.rows, "", 1.0
    if total > room:
        codes = coded(question)
        named = set().union(*holding(dict(enumerate(book.texts)), codes))
        with engine.lock:
            book.encode(engine, question, named)
            asked = asked_for(engine, question, codes)
        ready = [book.read[i] for i in sorted(book.read)]
        left = len(book.texts) - len(ready)
        if left:
            note = (f"{left} of {len(book.texts)} sentences were not read "
                    f"yet, asking again goes on with them")
        elif (not named and not says_all([book], terms_of(question))
              and closeness([book], asked["query_embedding"]).max() < FAR):
            note = ("no sentence of this file is close to the question, so "
                    "the answer may not be in it")
        rows, room, coverage = pick(engine, ready, asked, room, codes,
                                    book.heads)
    parts = []
    for n, i in enumerate(rows):
        if n and rows[n - 1] == i - 1:
            parts[-1] += " " + book.texts[i]
        else:
            parts.append(book.texts[i])
    text = GAP.join(parts)
    kept = sum(book.n_words[i] for i in rows)
    out = {"compressed": text,
           "stats": {"orig_words": total, "kept_words": kept,
                     "n_sentences": len(book.texts),
                     "n_sentences_raw": book.n_raw,
                     "n_selected": len(rows), "word_budget": room,
                     "actual_tokens": count_tokens(engine, text),
                     "theme_coverage_pct": coverage,
                     "compression_ratio": round(kept / max(total, 1), 4),
                     "budget_pct": budget, "queried": True},
           "source": book.name, "pages": book.n_pages}
    if note:
        out["note"] = note
    if book.warnings:
        out["warnings"] = book.warnings
    return out
