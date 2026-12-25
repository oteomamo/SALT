"""
Chat-side text handling: conversation ingest stores what was typed.
Whitespace is normalized and URLs become <url>; markup, code, tables and
px values pass through untouched. Deliberate loss versus the eval
cleaner: pasted MediaWiki source keeps its templates and links in chat.
"""

import re

from salt.engine.sentence_filter import (_URL_PATTERN, JUNK_CONTAINS,
                                         JUNK_PATTERNS, MIN_CHAR_LENGTH,
                                         MIN_WORD_COUNT, _url_placeholder,
                                         contains_url, is_aggressive_junk,
                                         is_url_dominated)

_MULTISPACE_RE = re.compile(r'[ \t]{2,}')
_MULTINEWLINE_RE = re.compile(r'\n{3,}')

_CODEISH_RE = re.compile(
    r'</?[A-Za-z][^>]{0,2000}>|::|=>|->|\)\s*\{'
    r'|\b(?:def|function|class|fn|impl)\s+\w+\s*[(<]|^\s{4,}\S')

# the short lines of a list in a reply share rows of up to this many
# words, since one item on its own rarely says what it is an item of
LIST_ROW_WORDS = 30

_FENCE_RE = re.compile(r'(?:```|~~~)\S*$')
_MARKER_RE = re.compile(r'\(?(?:\d{1,3}(?:\.\d{1,3})*|[A-Za-z])[.)]$')
_LABEL_RE = re.compile(
    r'(?:.*:[*_]*|#{1,6}\s.*|(?:[-*+]\s+)?(\*\*|__)[^*_]+\1)$')
_BARE_RE = re.compile(r'[\[(]?\d[\d.,:/%-]*[\]).]?$|\([^)]*\)$')
# no word is this long: a picture written as text, or data without spaces
_BLOB_RE = re.compile(r'[!-~]{200}')

_DATE_RE = re.compile(
    r'(?<![\w.])(?:(?:mon|tues?|wed(?:nes)?|thu(?:rs)?|fri|sat(?:ur)?|sun)'
    r'(?:day)?|jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?'
    r'|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?'
    r'|dec(?:ember)?|\d{4}-\d\d-\d\d(?:T[\d:.]+Z?)?|\d{1,2}/\d{1,2}/\d{2,4}'
    r'|\d{1,2}\.\d{1,2}\.(?:\d{2,4})?|\d{1,2}:\d\d(?::\d\d)?(?:[.,]\d+)?)'
    r'(?!\w|\.\d)', re.IGNORECASE)
_DATE_REST_RE = re.compile(
    r'\b(?:\d{1,2}(?:st|nd|rd|th)?|\d{4}|[ap]\.?m|at|of|the)\b', re.IGNORECASE)

_SMALL_TALK_RE = re.compile(
    r"\b(?:absolutely|agree|amazing|anything else|awesome|certainly|cheers"
    r"|course|definitely|enjoy|exactly|excellent|excit\w+|fantastic"
    r"|fascinating|fun|glad|good|got (?:it|this)|great|happy|hello|help\w*"
    r"|hope|let me know|luck|no problem|perfect|sounds?|sure|take care"
    r"|thank\w*|think|thrilled|travels|understand|welcome|wonderful|yes)\b",
    re.IGNORECASE)

# short forms the splitter of a line does not know. The first end no
# sentence, the others may
_NAME_STOP_RE = re.compile(
    r'(?<!\w)(?!I\.)(?:St|Mt|[^\W\d_a-zß-öø-ÿ])\.(?=\s+\w)')
_SHORT_STOP_RE = re.compile(
    r'(?<![^\W\d_])(?:a\.m|p\.m|e\.g|i\.e|Ph\.D|[BM]\.Sc|incl|excl|ca|cf|resp'
    r'|al|est|min|max|avg|[Tt]el|[Aa]pt|Ave|Blvd|Rd|Pl|no|nos|vol|pt|ed)'
    r'\.(?=\s+[(\[\d]|\s+[^\W\d_A-ZÀ-ÖØ-Þ])')

# scripts that put no spaces between their words
_DENSE_RE = re.compile('[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff'
                       '\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]')


def clean_chat_text(text):
    return _MULTINEWLINE_RE.sub('\n\n', _MULTISPACE_RE.sub(' ', text)).strip()


def keep_stops(line):
    """A line with "\\0" for each full stop that ends no sentence, which is
    how the splitter marks those it knows itself."""
    for short in (_NAME_STOP_RE, _SHORT_STOP_RE):
        line = short.sub(lambda m: m.group(0).replace(".", "\0"), line)
    return line


def resolve_chat_urls(units, words=False):
    """The units with <url> for each link. One that is mostly a link drops.
    With `words` it stays, and only one without a word beside the link is
    left as it is, for the filter to drop and to count."""
    out = []
    for u in units:
        named = _URL_PATTERN.sub(_url_placeholder, u)
        if not is_url_dominated(u):
            out.append(named)
        elif words:
            said = any(map(str.isalnum, named.replace("<url>", "")))
            out.append(named if said else u)
    return out


def as_stored(text):
    """A message with its links and code fences the way its rows have
    them, to look a row up in it."""
    lines = [l for l in text.splitlines() if not _FENCE_RE.match(l.strip())]
    return _URL_PATTERN.sub(_url_placeholder, "\n".join(lines))


def is_protected_chat_unit(text):
    t = text.strip()
    if not t:
        return False
    if t.count('|') >= 2:
        return True
    if '<url>' in t and len(t.split()) >= 3:
        return True
    return len(t) >= 10 and bool(_CODEISH_RE.search(t))


def too_short(text):
    return len(text) < MIN_CHAR_LENGTH or len(text.split()) < MIN_WORD_COUNT


def _has_letters(text):
    return any(c.isalpha() for c in text)


def is_when(text):
    """True for a line that is all a date or a time, such as "Friday, 26
    May" or "10:30"."""
    rest, dates = _DATE_RE.subn(' ', text)
    return bool(dates) and not any(
        c.isalnum() for c in _DATE_REST_RE.sub(' ', rest))


def count_words(text):
    """The words of a text. Eight signs of Chinese, Japanese or Thai,
    which put no spaces between them, count as five."""
    return len(text.split()) + len(_DENSE_RE.findall(text)) * 5 // 8


def _junk_ignoring_length(text):
    """The junk tests without the length gates of is_junk. For a
    sub-threshold unit the JUNK_CONTAINS branch of is_junk always drops it
    (clean_wiki_markup never grows text past MIN_CHAR_LENGTH), so a plain
    True is faithful; the lenient gate needs 8+ words and cannot fire."""
    text = " ".join(text.split())
    return (bool(_BLOB_RE.search(text))
            or contains_url(text) or is_aggressive_junk(text)
            or bool(_FENCE_RE.match(text))
            or any(re.match(p, text, re.IGNORECASE) for p in JUNK_PATTERNS)
            or any(re.search(p, text, re.IGNORECASE) for p in JUNK_CONTAINS))


def is_short_unit(text):
    """keep= predicate: True only for a unit with letters in it that the
    LENGTH rule alone would kill. keep= exempts a unit from every junk
    test, so the other tests re-apply here."""
    t = text.strip()
    return (too_short(t) and _has_letters(t)
            and not _junk_ignoring_length(t))


def without_small_talk(rows):
    """The rows of a reply but for a "Great question!" that opens it and a
    "Good luck!" that closes it, unless it says nothing else."""
    return [r for i, r in enumerate(rows)
            if i not in (0, len(rows) - 1) or r[-1] not in "!?"
            or not is_short_unit(r) or not _SMALL_TALK_RE.search(r)
            or ":" in r or any(map(str.isdigit, r))] or rows


def keep_chat_unit(text):
    """keep= predicate for conversation text: all that has a letter or a
    digit in it, but for a link, a picture and a fence. The junk filter
    was written for reports and encyclopedia pages."""
    t = text.strip()
    return is_protected_chat_unit(t) or (
        any(c.isalnum() for c in t)
        and not (_BLOB_RE.search(t) or contains_url(t) or _FENCE_RE.match(t)))


def _joins(text):
    return (too_short(text) and any(c.isalnum() for c in text)
            and (bool(_BARE_RE.match(text)) or not _junk_ignoring_length(text)))


def _is_title(*lines):
    """True when the last of the lines before a sentence reads as the title
    above it, and not as one more line of a list."""
    *above, line = lines
    return (line[0].isalpha() and not line[0].islower()
            and line[-1].isalnum() and ":" not in line
            and (not above or above[0][-1] in ".!?"))


def join_short_units(units, stands, heads=None, max_words=0):
    """Give the units too short to be stored what they need to be read.

    A list number joins the unit after it, and so does a label: a line
    that ends in a colon, a markdown heading or a line in bold. A date or
    a time joins what stands below it, any other value without letters
    what stands before it, and a title the sentence it stands above. A
    short unit that is all a heading (`heads`) has below it joins the
    heading. The short units of a list then share rows of up to
    `max_words` words, or keep a row each at 0. Units `stands` accepts are
    left alone and nothing joins across them."""
    units = [u for u in map(str.strip, units) if u]
    dates = [is_when(u) for u in units]
    # dates that close a text stand below what they date
    above = any(dates) and (dates[0] or not dates[-1])
    out, run = [], []
    last, opened, values = "", "", 0

    def settle(after=None):
        nonlocal opened
        lines, row = run[:], ""
        run.clear()
        if lines and after and (opened or _is_title(*lines[-2:])):
            after = f"{lines.pop()} {after}"
        opened = ""
        if last == "heading" and len(lines) == 1 and not after:
            out[-1] += f" {lines.pop()}"
        for line in lines:
            if (row and row[-1] not in ".!?"
                    and len(f"{row} {line}".split()) <= max_words):
                row += f" {line}"
                continue
            if row:
                out.append(row)
            row = line
        if row:
            out.append(row)
        return after

    for u, when in zip(units, dates):
        before, values = values, 0
        if stands(u):
            settle()
            out.append(u)
            last = "heading" if heads is not None and heads(u) else ""
        elif _FENCE_RE.match(u) and (opened == "label" or not run and out
                                     and out[-1][-1] == ":"):
            continue                # the value stands in a code block
        elif _joins(u):
            number, label = _MARKER_RE.match(u), _LABEL_RE.match(u)
            # the only date of a text may be what the line before asks for
            date = (when and above and opened in ("", "date")
                    and not (sum(dates) == 1 and last == "text" and not run
                             and out[-1][-1] == ":"))
            value = not number and not date and (when or not _has_letters(u))
            # a column of numbers makes rows too
            values = before + 1 if value or date else 0
            full = values and values % LIST_ROW_WORDS == 0
            # neither a label nor a numbered one is about the next label,
            # a numbered one is not about the next number, and nothing
            # waits for the next date but a date
            if run and not full and (
                    opened == "date" if date else
                    value or opened in ("number", "date")
                    or (opened and not label
                        and not (number and opened == "item"))):
                run[-1] += f" {u}"
                item = opened == "number"
            elif (value and last and not full
                  and not (u.isdigit() and out[-1][-1] in ".!?")):
                out[-1] += f" {u}"
                last = "text"
                continue
            else:
                run.append(u)
                item = False
            opened = ("date" if date else "number" if number
                      else "" if not label else "item" if item else "label")
        elif too_short(u):
            settle()
            out.append(u)
            last = ""
        else:
            out.append(settle(u))
            last = "text"
    settle()
    return out


# words that make another statement of a sentence when they change, beside
# its numbers and names
_FACT_WORDS = frozenset(
    "monday tuesday wednesday thursday friday saturday sunday january "
    "february march april may june july august september october november "
    "december today tomorrow yesterday one two three four five six seven "
    "eight nine ten eleven twelve twenty thirty forty fifty sixty seventy "
    "eighty ninety hundred thousand million yes no not never none nobody "
    "nothing without cannot".split())
# a capital letter at the start of a sentence makes no name of these
_NO_NAMES = frozenset(
    "the a an this that these those it its i we you he she they my our your "
    "his her their us me and but or so if as in on at to for of by with from "
    "is are was were do does did has have had will would can could should "
    "what which who when where why how also then now please remember ok "
    "okay".split())
_FACT_TOKEN_RE = re.compile(r"\d[\d.,:/]*\d|\w+")


def _facts(text):
    text = re.sub(r"n['’]t\b", " not", text)
    words = _FACT_TOKEN_RE.findall(text)
    low = {w.lower() for w in words}
    return (low, {w for w in low if w in _FACT_WORDS
                  or any(c.isdigit() for c in w)},
            {w.lower() for w in words if w[:1].isupper()} - _NO_NAMES)


def restates(new, old):
    """Whether a sentence close in meaning to an earlier one also says the
    same. With another number, day, name, or a yes for a no it does not:
    that is a correction."""
    words, facts, names = _facts(new)
    old_words, old_facts, old_names = _facts(old)
    return facts == old_facts and not (names - old_words
                                       and old_names - words)
