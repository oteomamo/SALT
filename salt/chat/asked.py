# -*- coding: utf-8 -*-
"""What a message asks, apart from the text pasted around it.

One vector stands for the whole message when memory is searched by
meaning, so a log or an article beside a question drowns it, and a date
in that log is not the time the question is about.
"""

import re

from salt.engine.trie_core import is_content_word

# a message of one line up to this long is its author's own words, and so
# is a line of a longer one up to the second length
LONG_WORDS = 250
LINE_WORDS = 60
# how many lines, or sentences of a longer line, are read at either end
ENDS = 3
# fewer words than this beside a question belong to it
BESIDE = 40
# what the text still counts beside the question's one when memory is
# searched by meaning
TEXT_SHARE = 0.5

_SENTENCE_RE = re.compile(r"(?<=[!?？؟])\s+|(?<=[^\W\d_]{5}\.)\s+")
_QUESTION_RE = re.compile(r"[?？؟](?=[^\w\s=&/:]*(?:\s|$))")
# code and addresses end in a question mark too, but do not ask
_CODE_RE = re.compile(r"[={};<>|\\]|://|\w\((?!e?s\))|^[a-z].*\s\?$",
                      re.DOTALL)
_ASKING_RE = re.compile(
    r"\b(?:what|where|when|who|whose|why|how|which)\s+\w+\s+\w+"
    r"|\b(?:did|do|does|is|are|was|were|can|could|will|would|should|have"
    r"|has)\s+(?:i|we|you|he|she|it|they|my|our|the)\s", re.IGNORECASE)
# "Summarize what I told you in May." asks without the mark
_OWN_RE = re.compile(r"\b(?:I|i(?=\s\w)|[Mm]e|[Mm]y|[Ww]e|us|[Oo]ur)\b")
# a question typed right before or after the pasted text shares its line
_GLUED_RE = re.compile(
    r"(?<=[^\W\d_][?？؟])[ \t]*(?=[A-Z0-9\[](?![^\n]*[?？؟]\s*$))"
    r"|(?<=\S)[ \t]*(?=(?:What|Where|When|Who|Whose|Why|How|Which|Did|Do"
    r"|Does|Is|Are|Was|Were|Can|Could|Will|Would|Should|Have|Has)"
    r"\s[^.?!\n]{,300}[?？؟]\s*$)", re.MULTILINE)
_WORD_RE = re.compile(r"[^\W\d_]+")
# "why does this fail?" says nothing without the text it points at, and
# "what do you think?" says nothing at all
_POINTING = frozenset(
    "this these it its above below here following".split())
_SMALL_TALK = frozenset("""
    a advice advise agree all am an any anything are as ask at be been best
    better can could did do does else ever fine for forget forgot get give
    go going good got great had has have hello help here hey hi how i idea
    ideas if in is just know last let like look looks make makes may me
    mean might mind minute miss missed morning much must my need no not now
    of ok okay on one opinion or our please problem problems question
    questions recommend right say see sense shall should so some something
    sound sounds sure tell thank thanks that the then there they thing
    think thinking thoughts time to today up us want was we well were what
    when where which who why will wish with would write wrong yes you your
    """.split())


def is_question(text):
    """Whether a message asks something, with the mark or without it."""
    return bool(_QUESTION_RE.search(text) or _ASKING_RE.search(text))


def _apart(text):
    """The lines of a message, or the sentences when it is one line."""
    lines = [l.strip() for l in _GLUED_RE.sub("\n", text).splitlines()]
    lines = [l for l in lines if l]
    if len(lines) > 1:
        return lines
    return [s for s in map(str.strip, _SENTENCE_RE.split(text)) if s]


def _asks(part):
    """The part itself when it is or holds a question of its author's: a
    longer one is text, and only its own question sentences count."""
    if not _QUESTION_RE.search(part) or (
            _CODE_RE.search(part) and not _ASKING_RE.search(part)):
        return ""
    if len(part.split()) <= LINE_WORDS:
        return part
    near = [s for s in _SENTENCE_RE.split(part) if s]
    near = near[:ENDS] + near[ENDS:][-ENDS:]
    return " ".join(s for s in near if _QUESTION_RE.search(s))


def _parted(text):
    """(questions at either end, with the lines there that speak of their
    author, whether a text stands beside the questions)"""
    if "\n" not in text and len(text.split()) <= LONG_WORDS:
        return "", "", False
    parts = _apart(text)
    near = parts[:ENDS] + parts[ENDS:][-ENDS:]
    asked = " ".join(q for q in map(_asks, near) if q)
    own = " ".join(p for p in near if _asks(p) or (
        len(p.split()) <= LINE_WORDS and _OWN_RE.search(p)))
    beside = sum(len(p.split()) for p in parts if not _asks(p))
    return asked, own, beside >= BESIDE


def asked_part(text):
    """The questions at the start and the end of a message that has a text
    beside them, and all of it when it has none or asks nothing there."""
    text = text.strip()
    asked, _, beside = _parted(text)
    return asked if asked and beside else text


def dated_part(text):
    """What of a message may name the time it is about: the dates of a text
    are not its author's, whether or not a question stands beside it."""
    text = text.strip()
    _, own, beside = _parted(text)
    return own if beside else text


def search_part(text):
    """The question of a message with a text beside it, None when there is
    none or when it does not say what it is about."""
    asked = asked_part(text)
    if asked == text.strip():
        return None
    words = {w for w in _WORD_RE.findall(asked.lower())
             if is_content_word(w)} - _SMALL_TALK
    about = words - _POINTING
    if not about or (len(about) < 5 and words & _POINTING):
        return None
    return asked
