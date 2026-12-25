# -*- coding: utf-8 -*-
"""Scoring a scripted run against the reference answers its items carry.

Conservative on purpose: a free-form answer is graded by three rules
in order, and the row says which one fired, so a reader can discount
the loosest. An answer that says "Answer:" or "the answer is" is held
to what follows. The raw answer is always kept beside the verdict.
"""

import re
from collections import Counter

GOLD_KEYS = ("gold", "answer", "solution", "expected")
MATCHES = ("exact", "final", "contains")
# what a row says in place of a verdict when its item got no answer
NOT_JUDGED = {"correct": None, "match": None, "f1": None}

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_MARKUP = re.compile(r"[*_`#>]+")
_LABEL = re.compile(r"^(?:final\s+answer|the\s+answer\s+is|answer\s+is|"
                    r"answer)\s*(?::|-(?!\d))?\s*", re.I)
# "the answer is B", "Answer: B" or \boxed{B}, but not "the answer is correct",
# "the answer is based on" or "B is the answer: it"
_STATED = re.compile(r"\banswer\s+is\b(?!\s+(?:\w+ly\s+)?(?:not|given|found|"
                     r"clear|unclear|correct|incorrect|right|wrong|final|"
                     r"accurate|helpful|in\s+(?:the|this)|"
                     r"(?-i:(?!indeed)[a-z]{3,}ed))\b)|"
                     r"(?:^|[.!?]\s)[^\w\n]{0,9}(?:\w+\s+){0,2}answer\s*:|"
                     r"\\boxed\b", re.I | re.M)
# "B", "(B) Paris", "Option B." or "Yes, it", but not "A dog" or "A and B"
_OPTION = re.compile(r"\W*(?:(?:option|choice|text)\W+)*"
                     r"([a-z]|yes|no|true|false)\b"
                     r"(?!\s*(?:,\s*)?(?:(?:and|or)\s+)?(?-i:[A-HJ-Z])\b)"
                     r"(?=\s*(?:$|[^\w\s'\u2019])|\s+(?:is|because)\b)",
                     re.I | re.M)
_KINDS = (set("abcdefghijklmnopqrstuvwxyz"), {"yes", "no"}, {"true", "false"})
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")
_DECIMAL = re.compile(r"(?<=\d)\.(?=\d)")
_MINUS = re.compile(r"(?<![\w.)\]])[-\u2212\u2013](?=\d)")
# Thai, Lao, Burmese, Khmer, Japanese, Chinese, Korean: no space, or an
# ending, follows a word
_UNSPACED = re.compile(r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff"
                       r"\u3040-\u30ff\u3400-\u9fff\uac00-\ud7a3]")


def normalize(text):
    """Case, markup, punctuation and articles removed, spaces collapsed.
    A decimal point between digits stays, so 3.14 is not 314, a minus
    sign stays, so -5 is not 5, and a thousands comma goes, so 1,000 is
    1000. A text that is only an article, such as the choice "A", stays."""
    text = _MARKUP.sub("", str(text).casefold())
    text = _DECIMAL.sub("\x00", _THOUSANDS.sub("", text))
    text = _MINUS.sub("\x01", text)
    text = "".join(ch if ch.isalnum() or ch.isspace() or ch in "\x00\x01"
                   else " " for ch in text)
    text = text.replace("\x00", ".").replace("\x01", "-")
    return " ".join((_ARTICLES.sub(" ", text).strip() or text).split())


def final_line(text):
    """The last non-empty line of an answer with a leading label such as
    "Answer:" removed: where a model that reasons puts what it settled
    on."""
    lines = [l.strip() for l in str(text).splitlines() if l.strip()]
    if not lines:
        return ""
    return _LABEL.sub("", _MARKUP.sub("", lines[-1]).strip())


def stated(text):
    """What follows the last "Answer:", "the answer is" or \\boxed of a text,
    or None where it has none of them."""
    parts = _STATED.split(_MARKUP.sub("", str(text)))
    return next((p for p in reversed(parts[1:]) if normalize(p)), None)


def option(text):
    """The choice a text opens with, one letter or yes, no, true or false,
    or None."""
    m = _OPTION.match(_MARKUP.sub("", str(text)))
    return m and m.group(1).casefold()


def references(gold):
    """The acceptable answers an item's gold names, as strings: one, or
    any of a list."""
    values = gold if isinstance(gold, (list, tuple)) else [gold]
    return [str(v).strip() for v in values
            if v is not None and str(v).strip()]


def token_f1(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def _contains(text, ref):
    if _UNSPACED.search(ref):
        return ref.replace(" ", "") in text.replace(" ", "")
    toks, ref_toks = text.split(), ref.split()
    n = len(ref_toks)
    return n > 0 and any(toks[i:i + n] == ref_toks
                         for i in range(len(toks) - n + 1))


def verdict(answer, gold):
    """How an answer fares against its reference: `correct`, the `match`
    rule that decided it (exact, final, contains, or None) and the token
    `f1` against the closest reference. A missing answer scores
    nothing."""
    refs = references(gold)
    if answer is None or not refs:
        return {"correct": False, "match": None, "f1": 0.0}
    whole, last = normalize(answer), normalize(final_line(answer))
    said = stated(answer)
    picks = ([option(said)] if said
             else [option(answer), option(final_line(answer))])
    text = normalize(said or answer)
    match = None
    for rule in MATCHES:
        for ref in refs:
            norm = normalize(ref)
            if not norm:
                continue
            if ((rule == "exact" and whole == norm)
                    or (rule == "final" and norm in (last, *picks))
                    or (rule == "contains" and _contains(text, norm)
                        and not any({norm, picks[0]} <= k for k in _KINDS))):
                match = rule
                break
        if match:
            break
    f1 = max(token_f1(answer, ref) for ref in refs)
    return {"correct": match is not None, "match": match, "f1": round(f1, 4)}


def answered(row):
    """Whether a row holds an answer: some text, and nothing that says the
    turn failed or was stopped."""
    return (bool(str(row.get("answer") or "").strip())
            and not row.get("error") and row.get("status", "ok") == "ok")


def repeated_ids(turns):
    """The ids that more than one item of a run carries."""
    ids = Counter(str(t.id) for t in turns if t.id is not None)
    return {name for name, n in ids.items() if n > 1}


def item_key(row, repeated=()):
    """What tells an item of a run from the others: its id, the id and its
    place in the file where items share one, or the place alone."""
    if row.get("id") is None:
        return "turn", row.get("turn")
    name = str(row["id"])
    return ("id", name, row.get("turn")) if name in repeated else ("id", name)


def summary(rows, repeated=()):
    """Counts over the rows of items with a reference, the latest row of
    each item counting once: scored, correct, mean f1, correct against
    scored per category where the item names one, and apart from those
    the items that got no answer."""
    latest = {item_key(r, repeated): r for r in rows if "gold" in r}
    scored = [r for r in latest.values() if answered(r)]
    cats = {}
    for r in scored:
        cat = (r.get("item") or {}).get("category")
        if cat is not None:
            c = cats.setdefault(str(cat), [0, 0])
            c[0] += bool(r["correct"])
            c[1] += 1
    n = len(scored)
    return {"scored": n,
            "correct": sum(bool(r["correct"]) for r in scored),
            "f1": (round(sum(float(r.get("f1") or 0.0) for r in scored) / n, 4)
                   if n else 0.0),
            "unanswered": len(latest) - n, "categories": cats}


def summary_line(score):
    """The one line a scored run ends with, or None when no item carried a
    reference."""
    if not (score["scored"] or score["unanswered"]):
        return None
    parts = [f"scored {score['correct']}/{score['scored']} correct, "
             f"mean F1 {score['f1']:.3f}" if score["scored"]
             else "scored nothing"]
    if score["categories"]:
        parts.append("by category " + ", ".join(
            f"{k} {c}/{n}" for k, (c, n) in sorted(score["categories"].items())))
    if score["unanswered"]:
        parts.append(f"{score['unanswered']} without an answer")
    return "[" + ", ".join(parts) + "]"
