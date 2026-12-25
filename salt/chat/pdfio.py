# -*- coding: utf-8 -*-
"""Document-to-text extraction and sentence segmentation for saltChat
attachments.

PDFs are read whole with pypdf (text only — embedded images are ignored),
by a program of its own that can be stopped (pdfpages.py), then cleaned
line-by-line before reflow:

  * extraction artifacts are normalized per line: ligatures (ﬁ → fi),
    (cid:NN) glyph failures, soft hyphens, exotic Unicode spaces, and
    spaces pypdf inserts before punctuation ("FastKV ," → "FastKV,")
  * running headers/footers: lines from the top/bottom zone of a page whose
    digit-normalized form repeats on at least half the pages are dropped
    everywhere (catches "SALT preprint", "Page 3 of 12", dates, ...)
  * standalone page-number lines are dropped
  * margin line-number rails (ACL/NeurIPS-style draft numbering, which
    pypdf glues onto line ends: "process in-002") are stripped when a
    monotonic 1,2,3,... sequence is detected — real trailing numbers
    survive because they don't continue the sequence
  * words hyphenated across line breaks are re-joined
  * wrapped lines are reflowed into paragraph blocks; blank lines,
    headings, captions, bullets and table rows keep real newlines, so the
    extracted text preserves document structure instead of one flat line

`split_document_sentences` turns that structured text into clean sentence
units for trie ingestion (the salt@ / /doc path): citation-safe boundaries
(no splits at semicolons or inside balanced parentheses, extended
abbreviation protection, initials), reference-list entries dropped,
headings kept as their own units, bullet markers stripped and the items
sentence-split. Number-dominated table rows are grouped into per-table
units carrying their "Table N:" caption (which pypdf usually glues to the
column header), so table data stays indexed AND interpretable — a bare row
has no column meaning on its own; stray single numeric rows are still
dropped.

Plain-text files (.txt/.md and friends) skip extraction and the rules
for papers but share the reflow + sentence stage. A web page (.html) goes
in without its tags.
"""

import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

from salt.engine.chat_text import (LIST_ROW_WORDS, is_short_unit, is_when,
                                   join_short_units, keep_chat_unit,
                                   too_short)
from salt.engine.embedder import ABBREVIATIONS as _BASE_ABBREVIATIONS

# lines this close to a page's top/bottom are header/footer candidates
_ZONE = 3
# a normalized zone line repeating on this fraction of pages is furniture
_REPEAT_FRAC = 0.5
_PAGE_NO_RE = re.compile(r"^[\s\-–—.]*\d{1,4}[\s\-–—.]*$")
_MIN_TEXT_CHARS = 200
# how long a page may take, in seconds of work, and then the whole file
PAGE_SECONDS, FILE_SECONDS = 30, 300

PLAIN_SUFFIXES = {".txt", ".md", ".rst", ".text"}
PAGE_SUFFIXES = {".html", ".htm"}
FILE_SUFFIXES = {".pdf"} | PAGE_SUFFIXES | PLAIN_SUFFIXES


class ExtractionError(Exception):
    """User-facing extraction failure (unreadable, encrypted, image-only)."""


class PaperText(str):
    """The text of a PDF. Only there do the rules written for papers act:
    a figure in the middle of a sentence, footnotes, the steps of an
    algorithm, equations and the list of references."""


# ── per-line artifact scrub ─────────────────────────────────────────────────

_LIG_TABLE = str.maketrans({
    "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl",
    "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "ft", "ﬆ": "st",
})
_CID_RE = re.compile(r"\(cid:\d+\)")
# the last of these are halves of a character, which no text may hold
_CTRL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f\u200b\u200c\u200d\ufeff"
                      r"\ud800-\udfff]")
# the junk filter takes time by the square of a number's length
_LONG_NUMBER_RE = re.compile(r"(\d{40})\d{960,}")
_ODD_SPACE_RE = re.compile(r"[\u00a0\u2000-\u200a\u202f\u205f\u3000]")
_PUNCT_GAP_RE = re.compile(r"\s+([,;:.!?)\]])")


def _scrub_line(line):
    line = line.translate(_LIG_TABLE)
    line = _CID_RE.sub(" ", line)
    line = line.replace("\u00ad", "")  # soft hyphen
    line = _ODD_SPACE_RE.sub(" ", line)
    line = re.sub(r"\s+", " ", _CTRL_RE.sub(" ", line))
    return _PUNCT_GAP_RE.sub(r"\1", line).strip()


# ── repeated header/footer furniture ────────────────────────────────────────

def _normalize_furniture(line):
    """Digit-insensitive fingerprint so 'Page 3' and 'Page 11' match."""
    return re.sub(r"\d+", "#", line.strip().lower())


def _zone_size(n_lines):
    """Header/footer zone shrinks on short pages (slide decks often extract
    3-5 lines/page) so real content keeps a protected middle."""
    return min(_ZONE, max(1, n_lines // 3))


def _drop_repeated_furniture(pages):
    counts = Counter()
    for lines in pages:
        z = _zone_size(len(lines))
        zone = lines[:z] + lines[-z:]
        for fp in {_normalize_furniture(l) for l in zone if l.strip()}:
            counts[fp] += 1
    threshold = max(3, int(len(pages) * _REPEAT_FRAC))
    furniture = {fp for fp, c in counts.items() if c >= threshold}

    cleaned = []
    for lines in pages:
        z = _zone_size(len(lines))
        kept = []
        for j, line in enumerate(lines):
            in_zone = j < z or j >= len(lines) - z
            if in_zone and (_normalize_furniture(line) in furniture
                            or _PAGE_NO_RE.match(line)):
                continue
            kept.append(line)
        cleaned.append(kept)
    return cleaned


# ── margin line-number rail ─────────────────────────────────────────────────
# ACL/NeurIPS draft templates number every typeset line in the margin; pypdf
# glues the number onto the end (sometimes the start) of each text line.
# Detection requires a long 1,2,3,... sequence, and stripping only removes a
# number that continues the sequence, so years, table values and counts in
# prose ("972 turns") are left alone.

_RAIL_MIN_RUN_PAIRS = 20
_RAIL_GAP_TOLERANCE = 3   # small gaps stripped unconditionally
_RAIL_MAX_JUMP = 300      # larger jumps need the next candidate to confirm
_RAIL_MAX_MISSES = 8      # consecutive non-continuing candidates ending a chain


def _trailing_rail(line):
    m = re.search(r"(\d{1,4})\s*$", line)
    if not m:
        return None
    before = line[:m.start(1)]
    if before[-1:].isdigit() or re.search(r"\d[.,]$", before):
        return None  # part of a larger or decimal number ("16.70")
    return int(m.group(1)), m.start(1), len(line)


def _leading_rail(line):
    m = re.match(r"(\d{1,4})\s+", line)
    if not m:
        return None
    return int(m.group(1)), 0, m.end()


def _strip_number_rail(pages):
    """Chains are anchored only at a candidate that itself starts a +1,+2 run
    (a prose number ahead of the real rail cannot steal the lock), tolerate
    small gaps, accept long forward jumps only when the next candidate
    confirms the resync, and re-anchor after a dead chain so per-page
    restarting rails and post-gap remainders are still stripped. Trailing and
    leading rails are handled independently (some layouts mix both)."""
    for extract in (_trailing_rail, _leading_rail):
        cands = []  # (page_i, line_i, value)
        for pi, page in enumerate(pages):
            for li, line in enumerate(page):
                r = extract(line)
                if r:
                    cands.append((pi, li, r[0]))
        vals = [v for _, _, v in cands]
        if sum(1 for a, b in zip(vals, vals[1:]) if b == a + 1) < _RAIL_MIN_RUN_PAIRS:
            continue

        strip, n, i = set(), len(cands), 0
        while i < n - 2:
            if not (vals[i + 1] == vals[i] + 1 and vals[i + 2] == vals[i] + 2):
                i += 1
                continue
            expected, j, misses, last_hit = vals[i], i, 0, i
            while j < n and misses <= _RAIL_MAX_MISSES:
                v = vals[j]
                confirmed_jump = (
                    expected + _RAIL_GAP_TOLERANCE < v <= expected + _RAIL_MAX_JUMP
                    and j + 1 < n and vals[j + 1] == v + 1)
                if expected <= v <= expected + _RAIL_GAP_TOLERANCE or confirmed_jump:
                    strip.add(j)
                    expected, misses, last_hit = v + 1, 0, j
                else:
                    misses += 1
                j += 1
            i = max(last_hit + 1, i + 1)

        for k in strip:
            pi, li, _ = cands[k]
            line = pages[pi][li]
            _, start, end = extract(line)
            pages[pi][li] = (line[:start].rstrip() if extract is _trailing_rail
                             else line[end:].lstrip())
    return pages


# ── reflow: physical lines -> logical blocks ────────────────────────────────

_MD_HEAD_RE = re.compile(r"^#{1,6}\s")
_NUM_HEAD_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?|[A-Z]\.\d+(?:\.\d+)*\.?|[A-Z]\.?|[IVXLC]+\.?"
    r"|Appendix\s+[A-Z]\d*\.?)\s+\S")
_CAPTION_RE = re.compile(r"^(?:Figure|Table|Algorithm|Listing|Chart)\s+\d+\s*[:.]")
_SUBCAP_RE = re.compile(r"^\([a-z]\)\s")
_BULLET_RE = re.compile(
    r"^(?:[-–—•*·▪◦‣]|\(?\d{1,2}[.)]|\(?[ivx]{1,4}\)|\(?[a-hj-z]\))\s+")
_KNOWN_HEADS = {
    "abstract", "references", "bibliography", "acknowledgments",
    "acknowledgements", "appendix", "introduction", "conclusion",
    "conclusions", "related work", "limitations", "ethics statement",
    "contents", "index", "glossary",
}
_MINOR_WORDS = {"a", "an", "the", "of", "in", "on", "for", "and", "or", "to",
                "with", "at", "by", "from", "via", "as", "is", "are"}
_NUMERIC_TOKEN_RE = re.compile(
    r"^[±+-]?\d+(?:[.,]\d+)*[%kKMBx×]?$|^(?:OOM|N/A|NaN|[-–—✓✗×])$")


def _title_ratio(words):
    major = [w for w in words if w.lower() not in _MINOR_WORDS]
    if not major:
        return 0.0
    return sum(1 for w in major
               if w[:1].isupper() or w[:1].isdigit()
               or (w[:1] == "(" and w[1:2].isupper())) / len(major)


def _is_heading(line):
    words = line.split()
    if not words or len(words) > 10:
        return False
    if _MD_HEAD_RE.match(line):
        return True
    if line.rstrip(":").lower() in _KNOWN_HEADS:
        return True
    if line[-1] in ".!?,;:":
        return False
    # assignments and pseudocode steps are never headings: a lone math
    # operator glyph ("X" for Σ), "MAX_RETRIES = 5", "9 B ←Active(...)"
    if "=" in line or "←" in line or "→" in line:
        return False
    if not any(sum(1 for c in w if c.isalpha()) >= 2 for w in words):
        return False
    if len(words) <= 8 and line.isupper() and any(c.isalpha() for c in line):
        return True
    if _NUM_HEAD_RE.match(line):
        # section numbers are small; a leading year ("2022 Conference of...",
        # a wrapped citation line) must not read as a numbered heading
        first = words[0].rstrip(".")
        if first[:1].isdigit() and any(
                not p.isdigit() or int(p) >= 100 for p in first.split(".")):
            return False
        rest = words[2:] if line.startswith("Appendix") else words[1:]
        return _title_ratio(rest) >= 0.6
    return False


def _is_table_line(line):
    toks = line.split()
    if len(toks) < 6:
        return False
    numish = sum(1 for t in toks if _NUMERIC_TOKEN_RE.match(t))
    return numish / len(toks) >= 0.5


_FOOTNOTE_RE = re.compile(r"^\d{1,2}[A-Z][a-z]")
_ALGO_STEP_RE = re.compile(
    r"^\d{1,2}\s+(?:return\b|(?:\S+,\s+)*\S+\s*←|(?:if|for|while|else|end)\b)")


def _next_nonblank(lines, i):
    for k in range(i + 1, len(lines)):
        s = lines[k].strip()
        if s:
            return s
    return ""


def _ends_sentence(text):
    return text.rstrip("\"'”’)]")[-1:] in {".", "!", "?"}


def _ends_in_hyphen(text):
    return bool(re.search(r"[A-Za-z]-$", text[-2:]))


def _reflow_blocks(lines, paper=True):
    """Group physical lines into logical (kind, text) blocks. Wrapped lines
    join (re-joining end-of-line hyphenation); blank lines, headings,
    captions, bullets, footnotes and table rows start new blocks.

    Floats (captions, tables, footnotes) land mid-paragraph in pypdf reading
    order. A body paragraph interrupted mid-sentence is HELD while the float
    passes and resumed at its continuation below, so float splices stop
    severing sentences; a caption/footnote buffer closes at its first
    sentence end once a lowercase line follows (that line is the resuming
    paragraph, not more caption)."""
    blocks = []
    kind, buf = None, ""
    held = ""

    def flush():
        nonlocal kind, buf
        if buf:
            blocks.append((kind or "body", buf))
        kind, buf = None, ""

    def hold_or_flush():
        # a float starter interrupts: park an unterminated body paragraph so
        # its continuation below the float can re-join it. Fragments under 4
        # words are header/label shrapnel, not paragraphs — never park them
        # (they would steal a later paragraph's resume). A fresher qualifying
        # paragraph evicts a stale held one, which is emitted as-is.
        nonlocal held, kind, buf
        if (paper and buf and (kind or "body") == "body"
                and len(buf.split(None, 3)) >= 4
                and not _ends_sentence(buf)):
            release_held()
            held, kind, buf = buf, None, ""
        else:
            flush()

    def release_held():
        # the continuation never arrived: emit the fragment as it was
        nonlocal held
        if held:
            blocks.append(("body", held))
            held = ""

    def join(line):
        nonlocal buf
        if _ends_in_hyphen(buf) and line[:1].isalpha():
            # wrapped at a hyphen: lowercase continuation is a broken word
            # (re-join), capitalized is a hyphenated compound (keep hyphen)
            buf = (buf[:-1] + line) if line[:1].islower() else (buf + line)
        else:
            buf += " " + line

    for i, raw in enumerate(lines):
        line = raw.strip()
        if not line:
            flush()
            continue
        # table check first: an all-caps row like "EXIT 31.50 23.77 ..."
        # would otherwise pass the ALL-CAPS heading test. An ISOLATED
        # number-dense line (no table line adjacent) is a prose fragment —
        # "4096 × 4096 × 32 tensor per layer, which" — not a table row
        if _is_table_line(line):
            if ((blocks and blocks[-1][0] == "table")
                    or _is_table_line(_next_nonblank(lines, i))):
                hold_or_flush()
                blocks.append(("table", line))
                continue
        if paper and _ALGO_STEP_RE.match(line):
            hold_or_flush()
            blocks.append(("algo", line))
            continue
        if _is_heading(line):
            flush()
            release_held()
            blocks.append(("heading", line))
            continue
        if _CAPTION_RE.match(line) or _SUBCAP_RE.match(line) or _BULLET_RE.match(line):
            # subcaption test first: "(a) 32k context length." is a figure
            # panel label whose marker must survive, not a bullet to strip
            if _CAPTION_RE.match(line) or _SUBCAP_RE.match(line):
                hold_or_flush()
                kind = "caption"
            else:
                flush()     # a list stands below its introduction
                kind = "bullet"
            buf = line
            continue
        if (paper and _FOOTNOTE_RE.match(line)
                and (kind or "body") == "body"):
            hold_or_flush()
            kind = "footnote"
            buf = line
            continue
        # pypdf can glue a table's interior label onto the END of a body
        # line broken mid-word ("...evaluation met-KV Cache Methods (20%)"):
        # split the label off so the hyphenated word can re-join later, and
        # emit it after the body part so it rides the table run it labels.
        # Only with a table row directly below — on ordinary text the same
        # shape is a hyphenated wrap ("...Long-Context Compression") and
        # splitting it scrambles titles and headings
        m = paper and re.match(
            r"^(.*[a-z]-)((?:[A-Z(][\w()%.-]{0,40}(?:\s+|$)){2,6})$", line)
        if (m and (kind or "body") == "body"
                and _is_table_line(_next_nonblank(lines, i))):
            label = m.group(2).strip()
            line = m.group(1)
            if not buf:
                buf = line
            else:
                join(line)
            hold_or_flush()
            blocks.append(("body", label))
            continue
        if (kind in ("caption", "footnote") and buf
                and _ends_sentence(buf) and line[:1].islower()):
            flush()  # float text is complete; this line resumes a paragraph
        if not buf and held:
            # a bare title-case label line (a table section header pypdf
            # emits on its own) is float content, not the parked
            # paragraph's continuation: let it pass and keep holding
            if re.fullmatch(r"(?:[A-Z(][\w().%-]*(?:\s+|$)){1,6}", line):
                blocks.append(("body", line))
                continue
            if (line[:1].islower() or held[-1:] in ",;:"
                    or _ends_in_hyphen(held)):
                # pypdf sometimes glues a short title-case label (a table
                # section header) onto the line resuming BELOW table rows;
                # split it off so the hyphen-broken word underneath can
                # re-join. Only right after a table row — elsewhere the
                # title-case prefix is real sentence content
                if (_ends_in_hyphen(held) and not line[:1].islower()
                        and blocks and blocks[-1][0] == "table"):
                    m = re.match(r"((?:[A-Z(][\w().%-]*\s+){1,6})([a-z].*)$",
                                 line)
                    if m:
                        blocks.append(("body", m.group(1).strip()))
                        line = m.group(2)
                buf = held
                held = ""
            else:
                release_held()
        if not buf:
            buf = line
        else:
            join(line)
    flush()
    release_held()
    return blocks


# ── sentence segmentation (trie-ingestion path) ─────────────────────────────

_EXTRA_ABBREVIATIONS = [
    "e.g.", "i.e.", "et al.", "cf.", "ca.", "resp.", "viz.",
    "Sec.", "Secs.", "Eq.", "Eqs.", "Fig.", "Figs.", "Tab.", "Alg.", "App.",
    "Thm.", "Prop.", "Lem.", "Def.", "Cor.", "Rem.",
    "sec.", "eq.", "fig.", "tab.", "no.", "nos.", "vol.", "pt.",
    "Ph.D.", "M.Sc.", "B.Sc.", "a.m.", "p.m.", "St.", "Mt.", "Univ.",
    "ed.", "eds.", "trans.", "n.d.", "w.r.t.", "i.i.d.", "s.t.",
    "acc.", "avg.", "std.", "max.", "min.",
]
_ALL_ABBREVIATIONS = sorted(set(_BASE_ABBREVIATIONS) | set(_EXTRA_ABBREVIATIONS),
                            key=len, reverse=True)
# unlike the engine splitter, anchor on a non-letter so "trip." is never
# mistaken for the abbreviation "p."
_ABBR_RE = re.compile(
    r"(?<![A-Za-z])(?:" + "|".join(re.escape(a) for a in _ALL_ABBREVIATIONS) + r")")
# initials, and the short forms of a Russian address or date
_INITIAL_RE = re.compile(r"\b([A-ZÀ-ÖØ-ÞΑ-ΩА-ЯЁ]|[гдклмпрстч]"
                         r"|ул|кв|пл|пр|стр|тел|им|см|руб)\.(?=\s)")
_PH = "\x00"  # placeholder for protected periods; never appears in text
_BOUND_RE = re.compile(
    r"(?<![.!?…؟])([.!?…؟]+[\"'”’»)\]]*)\s+(?=[\"'“‘«¿¡(\[*_`]*(\w))")
# pypdf writes a spurious space inside decimals ("16. 70 GB"); suppress the
# false sentence boundary (years like "2019. 40 people" stay boundaries)
_SPLIT_DECIMAL_RE = re.compile(r"(?<=\d)(?<!19\d\d)(?<!20\d\d)\.(?=\s+\d)")
# an equation's "(N)" tag orphaned onto the following sentence
_EQTAG_RE = re.compile(r"^\((\d{1,2})\)\s+(.*)$", re.S)

# pypdf renders big operators as Latin look-alikes; restore the safe cases
# inside equation-shaped units (Σ extracted as X or P, ∪ as [)
_SIGMA_X_RE = re.compile(r"\bX\s+(?=\S*∈)")
_SIGMA_P_RE = re.compile(r"\bP(?=\S{0,4}\s+\S{1,4}=)")
_UNION_BRACKET_RE = re.compile(r"(?<![\w])\[\s+(?=\S*∈)")


def _restore_math_glyphs(text):
    if "=" not in text or not any(c in _MATH_CHARS for c in text):
        return text
    text = _SIGMA_X_RE.sub("Σ ", text)
    text = _SIGMA_P_RE.sub("Σ", text)
    text = _UNION_BRACKET_RE.sub("∪ ", text)
    return text


def _split_block_sentences(text, tags=True):
    """Sentence-split one reflowed block. Boundaries need terminal .!? and
    no small letter after it; abbreviations and single-letter initials are
    protected; when the block's brackets are balanced, boundaries inside
    parentheses/brackets (citation lists, asides) are skipped. Without
    `tags` a "(3)" numbers the step after it, not the equation before."""
    prot = _ABBR_RE.sub(lambda m: m.group(0).replace(".", _PH), text)
    prot = _INITIAL_RE.sub(lambda m: m.group(1) + _PH, prot)
    prot = _SPLIT_DECIMAL_RE.sub(_PH, prot)

    # gate only on properly nested brackets: equal counts with a stray ")"
    # before "(" would otherwise leave depth stuck > 0 for the block's tail
    gated, depth, d = True, [], 0
    for ch in prot:
        depth.append(d)
        if ch in "([":
            d += 1
        elif ch in ")]":
            d -= 1
            if d < 0:
                gated = False
                break
    if d != 0:
        gated = False

    sents, prev = [], 0
    for m in _BOUND_RE.finditer(prot):
        if m.group(2).islower() or (gated and depth[m.start()] > 0):
            continue
        sents.append(prot[prev:m.end(1)])
        prev = m.end()
    sents.append(prot[prev:])
    out = [s.replace(_PH, ".").strip() for s in sents if s.strip()]
    if not tags:
        return out
    # an equation's "(N)" tag belongs to the sentence it closes, not the
    # one that happens to follow it
    fixed = []
    for s in out:
        m = _EQTAG_RE.match(s)
        if m and fixed:
            fixed[-1] += f" ({m.group(1)})"
            s = m.group(2).strip()
            if not s:
                continue
        fixed.append(s)
    return fixed


_REFS_HEAD_RE = re.compile(
    r"^(?:(?:\d+(?:\.\d+)*|[IVXLC]+|[A-Z])[.)]?\s+)?"
    r"(?:references|bibliography|works cited)\s*(?::\s*)?$", re.IGNORECASE)
_CITATION_HINT_RE = re.compile(
    r"arXiv|In Proceedings|pages? \d+[-–]\d+|doi:|vol\.\s*\d+|[A-Z][a-z]+, [A-Z]\.")
# unambiguous section/appendix numbering: exits the refs zone regardless of
# what the following text mentions ("A"/"I" stay ambiguous — citation titles
# start with them — and keep the citation-hint lookahead)
_STRUCT_HEAD_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?|[B-HJ-Z]\.?|[A-Z]\.\d+(?:\.\d+)*\.?"
    r"|Appendix\s+[A-Z]\d*\.?)\s+\S")

_TABLE_CAPTION_RE = re.compile(r"^Table\s+\d+\s*[:.]")
TABLE_CHUNK_ROWS = 6        # rows per unit: 6 rows + caption stay well under
                            # the 400-token per-unit cap applied at ingest
_TABLE_LABEL_MAX_WORDS = 8  # interior section labels like "KV Cache Methods"


def _table_runs(blocks):
    """Maximal runs of consecutive table rows. Short non-table blocks join a
    run when more rows follow (interior section labels). Each run is
    (start, end, indices, caption_index): the nearest preceding "Table N:"
    caption, else the one right after the run. Runs with fewer than two real
    rows are not returned — a lone numeric line is noise, not a table."""
    runs, i = [], 0
    while i < len(blocks):
        if blocks[i][0] != "table":
            i += 1
            continue
        idx, j = [i], i + 1
        while j < len(blocks):
            kind, btext = blocks[j]
            if kind == "table":
                idx.append(j)
            elif (len(btext.split()) <= _TABLE_LABEL_MAX_WORDS
                  and j + 1 < len(blocks) and blocks[j + 1][0] == "table"):
                idx.append(j)
            else:
                break
            j += 1
        if sum(1 for k in idx if blocks[k][0] == "table") >= 2:
            cap = next((k for k in range(i - 1, max(i - 4, -1), -1)
                        if blocks[k][0] == "caption"
                        and _TABLE_CAPTION_RE.match(blocks[k][1])), None)
            if cap is None:
                cap = next((k for k in (j, j + 1) if k < len(blocks)
                            and blocks[k][0] == "caption"
                            and _TABLE_CAPTION_RE.match(blocks[k][1])), None)
            runs.append((i, j, idx, cap))
        i = j
    return runs


def _table_units(caption, rows, fallback="[table]"):
    """Chunk a table (or algorithm) into ingestible units, each re-carrying
    the caption so every chunk stays interpretable (and retrievable) alone."""
    prefix = (caption or fallback) + " | "
    return [prefix + " | ".join(rows[k:k + TABLE_CHUNK_ROWS])
            for k in range(0, len(rows), TABLE_CHUNK_ROWS)]


_MATH_CHARS = set("=∈∪∩⊂⊆≤≥×÷Σ∆√Γ∑∏∀∃⌊⌋−±")


def _is_structural(text):
    """Headings, grouped table/algorithm units, figure panel labels, and
    equation-shaped lines."""
    t = text.strip()
    if not t:
        return False
    if " | " in t and t.split(" | ", 1)[0].startswith(
            ("Table", "Algorithm", "[table]", "[algorithm]")):
        return True
    if _is_heading(t) or _SUBCAP_RE.match(t):
        return True
    if len(t.split()) < 12 and any(c in _MATH_CHARS for c in t):
        return True
    return False


def is_protected_unit(text):
    """Units document ingestion must keep even when short - structural ones
    and lines like "Door code: 4471" - which the junk filter's length gates
    would otherwise silently kill. Passed as filter_texts' keep= predicate
    by the chat doc-ingestion path."""
    return _is_structural(text) or is_short_unit(text)


def keep_rule(text):
    """The keep= predicate for the units of a document. In a text file a
    person wrote every line, so all that a message keeps stays there."""
    return is_protected_unit if isinstance(text, PaperText) else keep_chat_unit


_ALGO_CAPTION_RE = re.compile(r"^Algorithm\s+\d+\s*[:.]")


def _algo_runs(blocks):
    """Maximal runs of pseudocode step lines, paired with the nearest
    preceding "Algorithm N:" caption; kept when a caption is found or the
    run has at least two steps (a lone numbered line is noise)."""
    runs, i = [], 0
    while i < len(blocks):
        if blocks[i][0] != "algo":
            i += 1
            continue
        idx, j = [i], i + 1
        while j < len(blocks) and blocks[j][0] == "algo":
            idx.append(j)
            j += 1
        cap = next((k for k in range(i - 1, max(i - 5, -1), -1)
                    if blocks[k][0] == "caption"
                    and _ALGO_CAPTION_RE.match(blocks[k][1])), None)
        if cap is not None or len(idx) >= 2:
            runs.append((i, j, idx, cap))
        i = j
    return runs


_NARROWEST_WRAP = 45    # characters; no text is wrapped narrower than this
_WIDEST_WRAP = 200      # nor wider, a longer line is a whole paragraph
_CARD_WORDS = 30        # a name with a few details below it is one unit
_ENTRY_WORDS = 60       # so is an entry of an address book, or a small table
_LONG_LIST = 2000       # units; past this many the lines of a list share rows
_RULE_RE = re.compile(r"([-=*_~])\1{2,}$")


def _is_list(para):
    """True when the lines of a paragraph were ended on purpose. A wrapped
    line is full, the next word did not fit on it. A line of one long word,
    such as a link, tells nothing about the width, and lines that all hold
    a number, below a heading or not, are a list whatever their width."""
    named = [": " in p for p in para]
    if (sum(len(p.split()) for p in para) <= _CARD_WORDS
            and 2 * sum(named) < len(para)
            and not all(re.search(r"\d", p) for p in para)):
        return False
    goes_on = sum(p[0].islower() and not n for p, n in zip(para, named))
    if 3 * goes_on >= len(para):
        return False
    if len(para) > 3 and all(re.search(r"\d", p) for p in para[1:]):
        return True
    width = 0.9 * max([_NARROWEST_WRAP] + [
        len(re.sub(r"\S{40,}", "", p)) for p in para
        if " " in p and len(p) <= _WIDEST_WRAP])
    room = sum(len(a) + 1 + len(b.split()[0]) <= width
               for a, b in zip(para, para[1:]))
    return 2 * room >= len(para)


def _n_words(para):
    return sum(any(map(str.isalnum, w)) for p in para for w in p.split())


def _openings(para):
    """What the lines of a paragraph begin with, its first line aside: a
    label such as "Phone:", or else the first word. Numbers are alike."""
    lines = [_BULLET_RE.sub("", p) for p in para[1:]]
    return {re.sub(r"\d+", "#", p.split(": " if ": " in p else None, 1)[0])
            .lower() for p in lines
            if ": " in p or re.search(r"\d", p) or len(p.split()[0]) > 3}


def _label(line):
    """The label a line begins with, "phone" of "- **Phone:** 0561 33"."""
    m = re.match(r"\W*(\w[^:=(){}<>|`\"']{0,24}?)[\"'*_ ]*:(?!:)", line)
    return re.sub(r"\d+", "#", m.group(1)).lower() if m else ""


def _entries(para):
    """A paragraph of entries with no blank line between them, cut where
    each begins: at a label that comes again, or the name above it, or at
    a name when names and numbers take turns. A short one is one line."""
    labels, n = [_label(p) for p in para], len(para)
    count = Counter(filter(None, labels))
    first = next(filter(None, labels), None)
    at = [i for i, l in enumerate(labels) if l and l == first]
    named = bool(at) and all(i and not labels[i - 1] for i in at)
    cuts = [i - named for i in at]
    if (len(cuts) < 2 or min(b - a for a, b in zip(cuts, cuts[1:])) < 2
            or sum(c > 1 for c in count.values()) < 2 - named):
        cuts = []
    if not cuts and n > 5 and max(map(len, para)) < _NARROWEST_WRAP:
        number = [any(map(str.isdigit, p)) for p in para]
        for k, skip in ((k, skip) for k in range(2, 7) for skip in (0, 1)):
            turn = number[skip:]
            if (not turn[0] and any(turn[:k]) and len(turn) >= 3 * k
                    and len(turn) % k == 0
                    and turn == turn[:k] * (len(turn) // k)):
                cuts = list(range(skip, n, k))
                break
        else:                       # one has two numbers or none
            names = [i for i in range(n - 1)
                     if not number[i] and number[i + 1]]
            if len(names) > 2 and 4 * (sum(number) + len(names)) >= 3 * n:
                cuts = sorted({*names, *(i for i in range(1, n)
                                         if number[i - 1] and not number[i])})
    if not cuts:
        return [para]
    out = [para[:cuts[0]]] if cuts[0] else []
    for a, b in zip(cuts, cuts[1:] + [n]):
        one = [para[a]] + [_BULLET_RE.sub("", p) for p in para[a + 1:b]]
        out.append([" ".join(one)] if _n_words(one) <= _ENTRY_WORDS
                   else para[a:b])
    return out


def _join_entries(paras):
    """The paragraphs of a text, with the lines of an entry run together.
    The entries of an address book look alike: their lines begin with the
    same labels or words in one after the other. Apart, a number would
    not say whose it is. A heading above an entry belongs to it."""
    paras = [([""] if _BULLET_RE.match(p[0]) else []) + p for p in paras]
    many = [p for p in paras if len(p) > 1]
    alike = Counter(o for p in many for o in _openings(p))
    out = []
    for p in paras:
        bare = [l for l in p if l]
        if (len(p) > 1 and _n_words(p) <= _ENTRY_WORDS and any(
                alike[o] > 1 and 3 * alike[o] >= len(many)
                for o in _openings(p))
                # "5 Rose Lane" below a name is no heading
                or _n_words(p) <= _CARD_WORDS and not _is_list(bare)
                and not is_when(bare[0]) and not _is_heading(bare[0])
                and any(map(_is_heading, bare[1:]))):
            if not p[0] and out and len(out[-1]) == 1 and _is_heading(
                    out[-1][0]):
                bare = out.pop() + bare
            bare = [" ".join([bare[0]] + [_BULLET_RE.sub("", l)
                                          for l in bare[1:]])]
        out.append(bare)
    return out


def _part_lines(lines):
    """Set the lines of a list apart with blank lines, so the reflow does
    not run them together. A line stays with the one before it when the
    sentence visibly goes on or when the file has said the line before,
    and so do the lines of one entry and the rows of a small Markdown
    table. Below a date the lines up to the next one stay together."""
    out, para, paras, seen, code = [], [], [], set(), False

    def starts(a, b):
        if is_when(para[0]):
            return is_when(b) and not is_when(a)
        if a[0] == b[0] == "|":
            return b not in seen and long
        return (apart and b not in seen and a[-1] not in ",-"
                and (": " in b or not b[0].islower())
                and b[0] not in "(,;:.)|")

    for line in [*lines, ""]:
        raw, line = line, line.strip()
        code ^= line.startswith("```")
        if (para and not code and re.match(r"#{1,6}\s", line)
                and para[-1][0] != "#"):    # needs no blank line above it
            paras += _entries(para)
            para = []
        if line and not _RULE_RE.match(line):
            if (raw[0].isspace() and para and _BULLET_RE.match(para[-1])
                    and not _BULLET_RE.match(line)):
                para[-1] += f" {line}"
            else:
                para.append(line)
        elif para:
            paras += _entries(para)
            para = []
    for para in _join_entries(paras):
        apart, long = _is_list(para), _n_words(para) > _ENTRY_WORDS
        for a, b in zip([""] + para, para):
            if a and starts(a, b):
                out.append("")
            out.append(b)
            seen.add(b)
        out.append("")
    return out


def split_document_sentences(text):
    """Structured document text -> clean sentence units for trie ingestion.

    Reference-list entries of a PDF (between a References/Bibliography
    heading, numbered or not, and the next real heading) are dropped;
    headings stay whole units, bullet markers are stripped, but not the
    numbers in a text file, and the items sentence-split. Short lines keep
    a unit each, with what they need to be read (see _part_lines and
    join_short_units). Table rows are grouped per
    table and emitted caption-first (see _table_runs/_table_units); their
    caption block is consumed by the table units instead of being emitted
    twice. Stray single numeric rows, and tables inside the reference zone,
    are still dropped."""
    paper = isinstance(text, PaperText)
    lines = _LONG_NUMBER_RE.sub(r"\1…", _CTRL_RE.sub(" ", text)).splitlines()
    # a PDF comes reflowed, a paragraph to a line and no blank ones
    if not (paper and any(len(l) > _WIDEST_WRAP for l in lines)):
        lines = _part_lines(lines)
    blocks = _reflow_blocks(lines, paper)
    runs = {start: (idx, cap, "[table]")
            for start, _, idx, cap in _table_runs(blocks)}
    for start, _, idx, cap in _algo_runs(blocks):
        runs[start] = (idx, cap, "[algorithm]")
    consumed = set()
    for start, (idx, cap, _fb) in runs.items():
        consumed.update(idx)
        if cap is not None:
            consumed.add(cap)
    out = []
    in_refs = False
    for bi, (kind, btext) in enumerate(blocks):
        if kind == "heading":
            if paper and _REFS_HEAD_RE.match(btext):
                in_refs = True
                continue
            if in_refs:
                if (_STRUCT_HEAD_RE.match(btext)
                        or btext.rstrip(":").lower() in _KNOWN_HEADS):
                    in_refs = False
                else:
                    # a wrapped citation-title line can look like a heading;
                    # only leave when neither it nor what follows reads as
                    # a citation
                    nxt = next((b for k2, b in blocks[bi + 1:bi + 3]
                                if k2 != "table"), "")
                    if (_CITATION_HINT_RE.search(btext)
                            or _CITATION_HINT_RE.search(nxt[:400])):
                        continue
                    in_refs = False
            out.append(btext)
            continue
        if bi in runs and not in_refs:
            idx, cap, fallback = runs[bi]
            out.extend(_table_units(
                blocks[cap][1] if cap is not None else "",
                [blocks[k][1] for k in idx], fallback))
            continue
        if bi in consumed or in_refs or kind in ("table", "algo"):
            continue
        number = ""
        if kind == "bullet":
            item = _BULLET_RE.sub("", btext, count=1)
            # a short item keeps its number or minus, it may say little alone
            if not (too_short(item) and re.match(r"\(?\w|-\s*\d", btext)):
                if not paper and re.match(r"\(?\w", btext):
                    number = btext[:-len(item)]
                btext = item
        units = _split_block_sentences(btext, tags=paper)
        out.extend([number + u for u in units[:1]] + units[1:])
    # a short math fragment after a unit ending "=" is that equation's
    # severed right-hand side — re-join rather than emit a dangling stub
    merged = []
    for u in out:
        if (merged and merged[-1].rstrip().endswith("=")
                and (len(u) < 30 or len(u.split()) < 5)):
            merged[-1] += " " + u
            continue
        merged.append(u)
    return join_short_units(
        [_restore_math_glyphs(u) if paper else u for u in merged],
        _is_structural,
        # "17 Euro" is not about the line below it
        heads=lambda u: _is_heading(u) and (
            is_when(u) or not re.match(r"\d+\s", u)),
        max_words=LIST_ROW_WORDS if len(merged) > _LONG_LIST else 0)


# ── PDF extraction ──────────────────────────────────────────────────────────

def clean_pdf_pages(page_texts):
    """Apply the cleanup protocol to raw per-page text; returns structured
    text with real newlines at paragraph/heading/bullet/table boundaries."""
    pages = [[_scrub_line(l) for l in t.splitlines()] for t in page_texts]
    pages = _drop_repeated_furniture(pages)
    pages = _strip_number_rail(pages)
    # no separator between pages: paragraphs (and hyphenated words) continue
    # across page breaks and are re-joined by the reflow
    lines = [l for page in pages for l in page]
    blocks = _reflow_blocks(lines)
    return PaperText("\n".join(btext for _, btext in blocks))


def _read_pages(path):
    """The text of each page of a PDF, None for one that could not be read,
    and the reason for the first of those."""
    reason = "pypdf stopped on it, the file may be damaged"
    try:
        out = subprocess.run(
            [sys.executable, str(Path(__file__).with_name("pdfpages.py")),
             str(path), str(PAGE_SECONDS)], stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=FILE_SECONDS).stdout
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or b""
        reason = f"it takes longer than {FILE_SECONDS} seconds"
    except OSError as exc:
        raise ExtractionError(f"Could not read {path}: {exc}") from exc
    said = [json.loads(line) for line in out.split(b"\n")[:-1]]
    reason = next((s["error"] for s in said if isinstance(s, dict)), reason)
    if not said or isinstance(said[0], dict):
        raise ExtractionError(f"Could not read {path}: {reason}")
    n_pages, *pages = said
    pages += [None] * (n_pages - len(pages))
    return [p if isinstance(p, str) else None for p in pages], reason


def extract_pdf_text(path, say=print):
    """Whole-document text of a PDF, cleaned. Raises ExtractionError."""
    pages, reason = _read_pages(path)
    lost = pages.count(None)
    # an empty line where a page is missing keeps its neighbours apart
    text = clean_pdf_pages(["\n" if p is None else p for p in pages])
    if len(text) < _MIN_TEXT_CHARS:
        if lost:
            raise ExtractionError(f"Could not read {path}: {reason}")
        raise ExtractionError(
            f"{path}: only {len(text)} characters of text could be read and "
            f"{_MIN_TEXT_CHARS} are needed - it may be a scanned/image-only "
            f"PDF, which is not supported yet.")
    if lost:
        say(f"note: {path.name} goes in without {lost} of its {len(pages)} "
            f"pages, which could not be read.")
    return text, len(pages)


# the charsets old web pages name, and what browsers read under five of them
_CHARSET_RE = re.compile(
    rb"(?:charset|encoding)\s*=\s*[\"']?(windows-125[0-8]"
    rb"|iso-8859-(?:1[013-6]|[1-9])|koi8-[ru]|(?:shift_|x-s)jis"
    rb"|euc-(?:jp|kr)|gb(?:2312|k|18030)|big5)\b", re.IGNORECASE)
_READ_AS = {"iso-8859-1": "cp1252", "shift_jis": "cp932",
            "x-sjis": "cp932", "gb2312": "gb18030", "gbk": "gb18030"}


def _read_text(path, say):
    """The text of a file in the coding its first bytes show, else UTF-8.
    Where that fits few of its letters, the one a web page names, or the
    one of older Windows programs."""
    raw = path.read_bytes()

    def read(coding):
        # a file may have been saved with "\ufffd" for a letter lost before
        text = raw.decode(coding, "replace")
        saved = raw.decode(coding, "ignore").count("\ufffd")
        return text, text.count("\ufffd") - saved

    # a log cut while it was written may open with zeros
    coding = "utf-8" if raw[:2] == b"\0\0" else json.detect_encoding(raw)
    text, lost = read(coding)
    foreign = len(text) - len(text.encode("ascii", "ignore"))
    if coding == "utf-8" and b"\0" not in raw and 2 * lost > foreign:
        named = (path.suffix.lower() in PAGE_SUFFIXES
                 and _CHARSET_RE.search(raw[:4096]))
        name = named[1].decode().lower() if named else "cp1252"
        text, lost = read(_READ_AS.get(name, name))
        if not named:
            say(f"note: {path.name} is not saved as UTF-8 and was read as "
                f"Western European text. If its letters look wrong, save it "
                f"as UTF-8 first.")
    if lost:
        say(f"note: {lost:,} characters of {path.name} could not be read.")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def read_document(path, say=print):
    """Dispatch by suffix: (text, n_pages|None). Raises ExtractionError.
    `say` is told what had to be left out."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".pdf":
        return extract_pdf_text(p, say)
    if suffix not in FILE_SUFFIXES:
        raise ExtractionError(
            f"{p}: unsupported file type {suffix or '(no suffix)'!r} - attach "
            f".pdf, .html or plain text "
            f"({', '.join(sorted(PLAIN_SUFFIXES))}).")
    try:
        text = _read_text(p, say)
    except OSError as exc:
        raise ExtractionError(f"Could not read {p}: {exc}") from exc
    if suffix in PAGE_SUFFIXES:
        from salt.mcp.text import page_text
        text = page_text(f"<html>{text}")   # also when it is a piece of one
    if not text.strip():
        raise ExtractionError(f"{p}: there is no text in it.")
    return text, None
