# -*- coding: utf-8 -*-
"""What salt_compress does to a text before anything is selected from it.

The text is split the way a chat message is, by line and by sentence, in
the order it was written, and a short line such as "Door code: 4471" is a
unit of its own. What stands between angle brackets is text ("< 2 mg/l",
an address, a placeholder), unless the whole thing is a web page.
"""

import calendar
import html
import json
import re
from collections import Counter
from itertools import groupby

# a page is told by how it opens, and nothing between angle brackets in it
# is text. A piece of one is told by its closing tags, and only the names
# HTML has are taken for tags there
_PAGE_RE = re.compile(r"[\s\ufeff]*(?:<\?xml[^>]*>\s*"
                      r"|<!--[^-]*(?:-(?!->)[^-]*)*-->\s*)*"
                      r"<(?:!doctype\s+html|html|head|body)\b",
                      re.IGNORECASE)
_OPENS_RE = re.compile(r"^[ \t\ufeff]*<(?:!doctype\s+html|html)\b",
                       re.IGNORECASE | re.MULTILINE)
_HIDDEN_RE = re.compile(r"<(script|style|svg|template|noscript)\b|<!--",
                        re.IGNORECASE)
_INLINE = ("a|abbr|b|bdi|big|cite|code|del|dfn|em|font|i|img|ins|kbd|label|"
           "mark|q|s|samp|small|span|strike|strong|sub|sup|time|tt|u|var|wbr")
_BLOCK = ("address|article|aside|blockquote|body|br|button|caption|center|"
          "dd|details|div|dl|dt|figcaption|figure|footer|form|h[1-6]|head|"
          "header|hr|html|iframe|input|li|link|main|meta|nav|ol|option|p|"
          "picture|pre|section|select|source|summary|table|tbody|textarea|"
          "tfoot|thead|title|tr|ul|video")
_ROW_RE = re.compile(r"</?(?:tr|table)\b[^<>]*>", re.IGNORECASE)
_CELL_RE = re.compile(r"<t[dh]\b[^<>]*>", re.IGNORECASE)
_TAG_RE = re.compile(
    rf"</?(?:(?P<inline>{_INLINE}|t[dh])|{_BLOCK})(?:\s[^<>]*)?/?>",
    re.IGNORECASE)
_ANY_TAG_RE = re.compile(
    rf"</?(?:(?P<inline>(?:{_INLINE}|t[dh])\b)|[a-z!?])[^<>]*>", re.IGNORECASE)
_CLOSING_RE = re.compile(rf"</(?:{_INLINE}|{_BLOCK}|t[dh])\s*>", re.IGNORECASE)
# no sign has a number this long, and unescape fails on a very long one
_CODE_RE = re.compile(r"&#\d{8,};?")
# this many closing tags make a text a piece of a page rather than a text
# about tags
PAGE_TAGS = 5
# a JSON value of up to this many bytes stays on one line, and so do the
# short values of a longer record. Each line of that one begins with what
# it is told by, and holds so much of a long text
RECORD_WIDTH, VALUE_WIDTH, NAME_WIDTH, PART_WIDTH = 600, 120, 120, 300
_OPEN_RE = re.compile(
    r"^(?:[ \t]*```\w*[ \t\r]*\n)?[ \t\ufeff]*(?=[{\[])", re.MULTILINE)
_NEXT_RE = re.compile(r"[ \t,]*(?=[{\[])")
_SHUT_RE = re.compile(r"[ \t\r,]*(?:\n[ \t]*```[ \t\r]*)?(?:\n|\Z)")
_PART = (r".{1,%d}?(?:(?<=[.!?])\s+|(?<=[。！？])\s*|\n\s*|\Z)"
         r"|.{1,%d}(?:\s+|\Z)|.{1,%d}")
# the keys that say whose a record is, and those of a code
_WHO_RE = re.compile(r"(?:name|title|subject|from|sender|author|user|login|"
                     r"owner|^sha)$", re.IGNORECASE)
_ID_RE = re.compile(r"(?:id|key|tag|hash)$", re.IGNORECASE)
# a line of JSON that stands in no record: a count, a time zone, the units
# of a table or the names of its columns
HEAD = "head"
# a link of more characters is no address that anybody would write
LINK_WIDTH = 200
# a sign that a web page spells out
_SPELLED_RE = re.compile(r"&#?\w+;")

# a link ends where a value, an attribute or a sentence goes on
_LINK_RE = re.compile(
    r"(?<=\()(?:https?://|www\.)(?:[^\s\"'<>,|\\()，。、；）]|\([^\s()]*\))+"
    r"|(?:https?://|www\.)[^\s\"'<>,|\\，。、；）]+", re.IGNORECASE)
# a file written into the text, such as a picture in a markdown page
_DATA_RE = re.compile(r"data:[\w.+/;=-]*;base64,[\w+/=%-]+")
# notes typed without capitals end their sentences all the same
_END_RE = re.compile(r"(?<=[.!?])\s+")
# writing that needs neither a capital nor a space after a full stop
_STOP_RE = re.compile(r"[。！？।۔][」』”’）)]*")
# where a word of a question ends, also in writing without spaces
_WRITTEN_RE = re.compile(r"[\s\u3000-\u9fff\uac00-\ud7af\uff00-\uffef]+")
# between two items of a list
_ITEM_RE = re.compile(r"(?<=[,;،؛]) ")
# no word is this long: data without spaces
_RUN_RE = re.compile(r"[!-~]{200,}")
# a word of code or data: a digit in it, or a sign between its letters
_ODD_RE = re.compile(r"[\d_]|\w[!-&(-,./:-@\[-`{-~]+\w")


def _page_at(text):
    """Where the web page begins and ends that a text is, or that most of
    it is, under a line about it or in a fence. None without one."""
    if _PAGE_RE.match(text):
        return 0, len(text)
    opens = _OPENS_RE.search(text)
    if opens is None:
        return None
    close = text.lower().rfind("</html>")
    end = close + 7 if close > opens.start() else len(text)
    return ((opens.start(), end) if 2 * (end - opens.start()) > len(text)
            else None)


def _shown(text):
    """A page without its scripts, styles, drawings and comments. One that
    is never closed stays, and is looked for once."""
    out, at, endless = [], 0, set()
    for m in _HIDDEN_RE.finditer(text):
        name = (m[1] or "").lower()
        if m.start() < at or name in endless:
            continue
        end = re.compile(rf"</{name}\s*>" if name else "-->",
                         re.IGNORECASE).search(text, m.end())
        if end is None:
            endless.add(name)
            continue
        out += [text[at:m.start()], " "]
        at = end.end()
    return "".join(out) + text[at:]


def _row(text):
    """The cells of a row on one line, unless they hold whole paragraphs."""
    cells = text.split("\x1f")
    row = " | ".join(" ".join(cell.split()) for cell in cells)
    if len(cells) < 3 or len(row) > 500:
        row = " | ".join(map(str.strip, cells))
    return row.removeprefix(" | ")


def page_text(text, piece=False):
    """A web page without its tags, and any other text as it is, unless it
    is known to be a piece of one. A row of a table is one line."""
    at = _page_at(text)
    if at and at != (0, len(text)):
        return (text[:at[0]] + page_text(text[at[0]:at[1]]) + "\n"
                + text[at[1]:])
    if at:
        text, tags = _shown(text), _ANY_TAG_RE
    elif piece or len(_CLOSING_RE.findall(text)) >= PAGE_TAGS:
        tags = _TAG_RE
    else:
        return text
    text = _CELL_RE.sub("\x1f", _ROW_RE.sub("\x1e", _CODE_RE.sub("", text)))
    text = tags.sub(lambda m: "" if m.group("inline") else "\n", text)
    return "\n\n".join(map(_row, html.unescape(text).split("\x1e")))


class _Uncounted(str):
    """A text whose lines json does not count for each thing in it that is
    no JSON, which takes minutes in a long log."""

    def count(self, *_):
        return 0


def _within(value):
    """A JSON value in which JSON that was written into a text is read."""
    if isinstance(value, dict):
        return {k: _within(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_within(v) for v in value]
    if not isinstance(value, str) or len(value) <= VALUE_WIDTH:
        return value
    parts = [part for i, part in enumerate(_documents(value))
             if i % 2 or part.strip()]
    return parts if len(parts) > 1 else parts[0] if parts else value


def _documents(text):
    """A text as the JSON documents in it and what stands before, between
    and behind them. Some servers send a list as one document for every
    item, some put a sentence above it, and some cut it off. A web page and
    a text that is mostly something else stay whole."""
    if _page_at(text):
        return [text]
    read, out, at, size = json.JSONDecoder().raw_decode, [], 0, 0
    whole = _Uncounted(text)
    for m in _OPEN_RE.finditer(text):
        if m.start() < at:
            continue
        found, more = [], m
        try:
            while more:
                value, end = read(whole, more.end())
                found += ["" if found else text[at:m.start()], _within(value)]
                more = _NEXT_RE.match(text, end)
        except ValueError:
            continue
        except RecursionError:
            return [text]
        shut = _SHUT_RE.match(text, end)
        if shut and any(found[1::2]):
            out += found
            at, size = shut.end(), size + end - m.end()
    return [*out, text[at:]] if 2 * size > len(text) else [text]


def _said(value):
    return json.dumps(value, ensure_ascii=False)


def _width(text):
    """The length of a text in bytes. A letter that is not Latin has more
    than one, and the encoder reads it as a token or two."""
    return len(text.encode("utf-8", "replace"))


def _told(text):
    """A text with each JSON document in it on one line, and the texts in
    those without their line ends, which is how its words are counted."""
    parts = _documents(text)
    try:
        return "\n".join(
            re.sub(r"\\[nrt]", " ", _said(part)) if i % 2 else part
            for i, part in enumerate(parts))
    except RecursionError:
        return text


def words_in(text):
    """The words of a text, however its server lays out the JSON in it."""
    from salt.engine.chat_text import count_words
    return count_words(_told(text))


def _plain(value, piece):
    """A JSON value as a person would read it: a file in it leaves <data>,
    and a web page or a `piece` of one loses its tags."""
    if isinstance(value, dict):
        return {k: _plain(v, piece) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v, piece) for v in value]
    if not isinstance(value, str):
        return value
    value = _RUN_RE.sub(lambda m: m[0] if "://" in m[0] else _open_run(m),
                        _DATA_RE.sub("<data>", value))
    if "</" in value or piece and _SPELLED_RE.search(value):
        parts = re.split(r"\n\s*\n", page_text(value, piece))
        value = "\n\n".join(filter(None, map(str.strip, parts)))
    return value


class Day:
    """Finds a day in a text, in the usual English ways to write it, but
    not where it stands with another year."""

    def __init__(self, year, month, day):
        self.day, self.year = str(day), f"{year:04}" if year else ""
        d, m = f"0?{day}", f"0?{month}"
        y = rf"(?:(?:19|20)\d\d|{self.year or 2000})"
        name = (rf"(?:{calendar.month_name[month]}|"
                rf"{calendar.month_abbr[month]}t?)\b\.?").lower()
        self.written = re.compile(
            rf"(?<!\d)({y})[-/]{m}[-/]{d}(?!\d)|(?<!\d)(?<!\d[-/])"
            rf"(?:{m}[-/]{d}|{d}[-/]{m})(?:[-/]({y}|\d\d))?(?!\d)"
            rf"|(?<![\d.]){d}\.{m}\.({y}|\d\d)?(?!\d)"
            rf"|(?<!\d)({y}){month:02}{day:02}(?!\d)"
            rf"|\b{name} {d}(?:st|nd|rd|th)?\b(?:,? ({y}))?"
            rf"|(?<!\d){d}(?:st|nd|rd|th|\.)?(?: of)?[ -]{name}"
            rf"(?:,?[ -]({y}))?")

    def every(self, text):
        for found in self.written.finditer(text) if self.day in text else ():
            year = next(filter(None, found.groups()), "")
            if not (year and self.year) or self.year.endswith(year):
                yield found.group().strip(" .")

    def search(self, text):
        return next(self.every(text), None)


def _asked(question):
    """The question in small letters. A long message asks at its beginning
    or at its end."""
    said = (question or "").lower().split()
    return " ".join(said if len(said) < 200 else said[:100] + said[-100:])


def coded(question):
    """What a question names that is no word, each with what finds it in a
    line: a number, a version, a file, and a day in any writing of it."""
    from salt.chat.when import days
    said, found = _asked(question), {}
    for word in _WRITTEN_RE.split(said):
        code = re.sub(r"^\W+|(?:['\u2019]s)?\W*$", "", word[:300])
        if len(code) > 1 and _ODD_RE.search(code):
            # no part of a longer number or word, but 12:00 may be told as
            # T12:00:00 and 3.0.1 as v3.0.1
            before = (r"(?<!\d)" if code[0].isdigit() and not code.isdigit()
                      else r"(?<![^\W_])") + r"(?<!\d[.:])"
            after = (r"(?!\d|\.\d)" + r"(?!:\d)" * (":" not in code)
                     if code[-1].isdigit() else r"(?![^\W_])")
            found[code] = re.compile(
                before + re.escape(code).replace(",", ",?") + after)
    named, alone = days(said)
    for _, *day in named:
        # what is asked about "before 3 May" stands on other days
        found[f"{'day' if alone else 'edge'} {day}".lower()] = Day(*day)
    return found


def day_note(question, text):
    """How a text writes the days that a question names, told to a model:
    a small one does not see that 2026-11-26 is the 26 November it was
    asked about. Empty where none of them is written in numbers."""
    from salt.chat.when import days
    said, text, notes = _asked(question), text.lower(), []
    for words, *day in days(said)[0]:
        # 1/2 can be a half, and 5/4/2026 is in April or in May
        written = " and ".join(list(dict.fromkeys(
            found for found in Day(*day).every(text)
            if words and found not in said and not re.search("[a-z]", found)
            and re.search(r"\d{4}|[-/.]\d+[-/.]", found)
            and not (day[2] < 13 and re.match(r"\d\d?[-/]", found))))[:3])
        if written:
            notes.append(f"{written} is {words}." if words[:2] == "a " else
                         f"{words[0].upper()}{words[1:]} is written "
                         f"{written} here.")
    return " ".join(notes[:3])


def _names(record, most=None, codes={}):
    """The short values that a record is told by: what a question names it
    by, then who and what it is about before other words, and those before
    numbers and codes. A record inside it gives the first of its own, as a
    user their name, unless there is little but records in it, as in a list
    of users by their numbers."""
    kinds = Counter(map(type, record.values()))
    many = most is None and kinds[dict] > 8 * (kinds[int] + kinds[str])
    short, names = {}, {}
    for k, v in record.items():
        if isinstance(v, dict):
            v = {} if many else _names(v, 1, codes)
        if (type(v) in (int, str, dict) and v not in ("", "<data>", {})
                and len(str(v)) < NAME_WIDTH and "://" not in str(v)):
            short[k] = v

    def rank(k):
        said = str(short[k])
        if any(code.search(said.lower()) for code in codes.values()):
            return -1
        return 0 if _WHO_RE.search(k) else 1 + bool(
            _ID_RE.search(k) or 4 * sum(map(str.isdigit, said)) >= len(said)
            or max(map(len, said.split()), default=0) > 30)

    for k in sorted(short, key=rank):
        if (len(names) != most and short[k] not in names.values()
                and len(_said({**names, k: short[k]})) <= NAME_WIDTH):
            names[k] = short[k]
    return {k: v for k, v in short.items() if k in names}


def _parts(text):
    """A long text in parts, cut where a line or a sentence ends."""
    width = PART_WIDTH // max(1, round(_width(text) / len(text)))
    out = []
    for part in re.findall(_PART % (width, width, width), text, re.DOTALL):
        if out and len(out[-1]) + len(part) <= width:
            out[-1] += part
        else:
            out.append(part)
    return [part.strip() for part in out if part.strip()]


def _rows(values):
    """A long list without a text in it, in rows."""
    row, size = [], 0
    for v in values:
        n = len(_said(v)) + 2
        if row and size + n > PART_WIDTH:
            yield row
            row, size = [], 0
        row.append(v)
        size += n
    yield row


def _columns(record):
    """Lists of one length beside each other, of texts and of numbers, are
    the columns of a table, as hours and their temperatures. Returns its
    rows and the rest of the record."""
    texts = {}
    for k, v in record.items():
        types = set(map(type, v)) if isinstance(v, list) else {dict}
        if types == {str} or types <= {int, float, bool, type(None)}:
            texts[k] = str in types
    sizes = Counter(len(record[k]) for k in texts)
    n = max(sizes, key=sizes.get, default=0)
    table = {k: record[k] for k in texts if len(record[k]) == n}
    if n < 5 or len({texts[k] for k in table}) < 2:
        return [], record
    return ([dict(zip(table, cells)) for cells in zip(*table.values())],
            {k: v for k, v in record.items() if k not in table})


def _titled(rows):
    """Whether the first of some rows says what stands in the others: names
    alone, where most of those hold a number."""
    first, rest = rows[0], rows[1:]
    return (len(rest) > 3 and isinstance(first, list) and len(first) > 1
            and all(isinstance(cell, str) and cell.strip()
                    and not re.search(r"\d", cell) for cell in first)
            and len(set(first)) == len(first)
            and 2 * sum(isinstance(row, list) and bool(
                re.search(r"\d", str(row))) for row in rest) > len(rest))


def heads(lines):
    """The lines of a text that say what the columns below them are."""
    lines = [line for line in lines if re.search(r"\w", line)]
    # the output of a command names its columns in capitals
    found = {line for line in lines[:1] if line.isupper() and len(
        line.split()) > 2 and len(lines) > 4 and not any(
        map(str.isupper, lines[1:5]))}
    for sign in "\t|,;":
        for n, rows in groupby(lines, lambda line: line.count(sign)):
            rows = list(rows) if n else [""]
            if _titled([row.strip("| ").split(sign) for row in rows]):
                found.add(rows[0])
    return found


def _pieces(text, width=RECORD_WIDTH, codes={}):
    """A text in its order, each piece with whether it is a line of JSON, or
    HEAD for one in no record, and None for a text that stood in some. Every
    record of a JSON document is a line, so that what is picked keeps a
    value beside its name. One that is too long has several, and each says
    whose it is."""
    out = []

    def put(value, path, kind=True):
        for names, name in reversed(path):
            value = {**names, name: value}
        out.append((kind, _said(value)))

    def walk(value, path=(), record=False):
        said = _said(value)
        if _width(said) <= width or not isinstance(value, (str, list, dict)):
            put(value, path, record or HEAD)
        elif isinstance(value, str):
            if record or any(names for names, _ in path):
                for part in _parts(value) or [""]:
                    put(part, path)
            else:   # the only long text keeps its lines and sentences
                name = ".".join(name for _, name in path)
                out.append((None, f'"{name}":\n{value}' if name else value))
        elif isinstance(value, list) and not re.search('["{]', said):
            for row in _rows(value):
                if len(row) == 1 and isinstance(row[0], list):
                    walk(row[0], path, record)
                else:
                    put(row, path)
        elif isinstance(value, list) and (not record or any(
                isinstance(v, (list, dict)) for v in value)):
            titled = _titled(value)
            for i, v in enumerate(value):
                if titled and i == 0:
                    put(v, path, HEAD)
                else:
                    walk(v, path, not isinstance(v, str))
        else:
            if isinstance(value, list):     # a row, told by its columns
                value = {str(i): v for i, v in enumerate(value)}
            names = _names(value, codes=codes) if record else {}
            rows, value = _columns(value)
            near, far, place = [], {}, {k: i for i, k in enumerate(value)}
            for k, v in value.items():
                if not record or _width(_said(v)) > VALUE_WIDTH:
                    far[k] = v
                elif near and _width(_said({**near[-1], k: v})) <= width:
                    near[-1][k] = v
                else:
                    near.append({**names, k: v})
            for row in near:
                if not far or any(names.get(k) != row[k] for k in row):
                    put({k: row[k] for k in sorted(row, key=place.get)}, path)
            kinds = Counter(type(v) for v in far.values() if not
                            isinstance(v, list) and _width(_said(v)) > width)
            for k, v in far.items():
                walk(v, path + ((names, k),), record or kinds[type(v)] > 1)
            for row in rows:
                walk({**names, **row}, path, True)

    parts = _documents(text)
    try:
        # whether the texts are pieces of web pages is asked of all of them
        piece = sum(len(_CLOSING_RE.findall(_said(part)))
                    for part in parts[1::2]) >= PAGE_TAGS
        for i, part in enumerate(parts):
            if i % 2:
                walk(_plain(part, piece), record=len(parts) > 3)
            elif part.strip() or len(parts) == 1:
                out.append((False, part))
    except RecursionError:
        return [(False, text)]
    # half a character, which a server leaves where it cut a text, is no text
    return [(record, part.encode("utf-8", "replace").decode())
            for record, part in out]


def by_record(text, split):
    """The units of a text: a line of JSON as it is, whatever its texts say,
    and all else the way `split` cuts it."""
    return [unit for record, part in _pieces(text)
            for unit in ([part] if record else split(part))]


def unfolded(text):
    """The JSON in a text with every record on a line of its own, and any
    other text as it is."""
    pieces = _pieces(text)
    return ("\n".join(part.strip("\n") for _, part in pieces)
            if len(pieces) > 1 else pieces[0][1])


def _odd(words):
    return sum(bool(_ODD_RE.search(w)) for w in words) / len(words)


def _unwrap(lines):
    """The lines of a text, with a paragraph that was wrapped at a column
    put back into one. Its lines are full, the next word did not fit, its
    sentences run on from line to line and are made of words, which no
    list, log or table is."""
    out, block, known = [], [], 0
    for line in [*map(str.strip, lines), ""]:
        if line:
            block.append(line)
            continue
        width = max(map(len, block)) if len(block) > 2 else known
        pairs = list(zip(block, block[1:]))
        full = sum(len(a) + 1 + len(b.split()[0]) > width for a, b in pairs)
        runs = sum(b[0].isalpha() and not b[0].isupper() for _, b in pairs)
        words = " ".join(block).split()
        if (pairs and 40 <= width <= 120 and full >= 0.8 * len(pairs)
                and 4 * runs >= len(pairs)
                and _odd(words) <= 0.4
                and _odd([line.split()[0] for line in block]) <= 0.4):
            block, known = [" ".join(block)], width
        out += block
        block = []
    return out


def _open_run(match):
    """Data without spaces, one record or field a line. What has nowhere to
    be cut is a picture or a key, and leaves <data> in its place."""
    run = re.sub(r"[}\]]+[,;]?|(?:</[^<>]*>|/>)+", r"\g<0>\n", match.group())
    return _RUN_RE.sub("<data>", re.sub(r"[,;](?!\n)", r"\g<0> ", run))


def cut_long(sentence, tokenizer, size=250):
    """A sentence that is too long for the encoder, in pieces. One that
    lists things is cut between two of them into pieces of about `size`
    characters, so that a small budget has room for some of the list and
    for what it is a list of. A table and code are cut between two words."""
    from salt.engine.session_trie import _chunk_by_tokens

    whole = _chunk_by_tokens(sentence, tokenizer)
    if (len(whole) == 1 or sentence.count("|") > 1
            or sentence.startswith("```")):
        return whole
    pieces, depth = [], 0
    for item in _ITEM_RE.split(sentence):
        room = 3 * size if depth else size   # a bracket stays in one piece
        if pieces and len(pieces[-1]) + len(item) < room:
            pieces[-1] += f" {item}"
        else:
            pieces.append(item)
        depth = max(0, depth + sum((c in "({") - (c in ")}") for c in item))
    return [part for piece in pieces
            for part in _chunk_by_tokens(piece, tokenizer)]


def _beside(line):
    """The words beside the link in a line that is little more than one,
    None for any other line."""
    bare, links = _LINK_RE.subn("", line)
    return (re.sub(r"\d", "", bare).split()
            if links and len(bare.split()) < 3 else None)


def _headed(text):
    """An address that opens a paragraph is about the lines below it, and
    goes to the first of them. So do those of the same paragraph that are
    written like it."""
    lines, first, opens = text.split("\n"), None, True
    for i, line in enumerate(lines[:-1]):
        if not any(map(str.isalnum, line)):
            opens = True
            continue
        beside = _beside(line)
        if opens:
            first, opens = beside, False
        below = lines[i + 1]
        if (beside is not None and beside == first and _beside(below) is None
                and any(map(str.isalnum, below))):
            lines[i], lines[i + 1] = None, f"{line.rstrip()} {below.lstrip()}"
    return "\n".join(line for line in lines if line is not None)


def _with_links(units):
    """A line that is little more than a link goes to the line before it,
    which says what it leads to."""
    out = []
    for u in units:
        if (out and _beside(u) is not None
                and len(out[-1]) + len(u) < 2 * LINK_WIDTH):
            out[-1] += f" {u}"
        else:
            out.append(u)
    return out


def prepare_text(text, tokenizer, links=False, codes={}):
    """The units a selection picks from, in their order: every line and
    sentence with a letter or a digit in it, and every record of a JSON
    document. A link becomes <url> and leaves the sentence around it, unless
    `links` are wanted. Each line of a long record says which of the
    `codes` of a question it is told by.

    Returns (units, the number of words that came in, those of the units
    that stand beside the records of a JSON document or name the columns of
    a table).
    """
    from salt.chat.pdfio import _split_block_sentences
    from salt.engine.chat_text import (clean_chat_text, is_protected_chat_unit,
                                       join_short_units)
    from salt.engine.sentence_filter import _url_placeholder

    units, words, beside = [], 0, set()
    pieces = _pieces(text, codes=codes)
    read = any(record is not False for record, _ in pieces)
    for record, part in pieces:
        part = _LINK_RE.sub(
            lambda m: (m[0] if links and len(m[0]) < LINK_WIDTH
                       else _url_placeholder(m)),
            clean_chat_text(page_text(part) if record is False else part))
        part = _RUN_RE.sub(_open_run, _DATA_RE.sub("<data>", part))
        part = _headed(part) if links and not record else part
        words += len(part.split())
        lines = [] if record else _unwrap(part.splitlines())
        found = [part.replace("\n", " ")] if record else [
            unit for line in lines
            for sentence in _split_block_sentences(line, tags=False)
            for piece in _STOP_RE.sub(r"\g<0>\n", sentence).splitlines()
            for unit in (_END_RE.split(piece)
                         if len(piece.split()) > 40 else [piece.strip()])]
        found = [bit for unit in found
                 if any(c.isalnum() for c in unit.replace("<url>", ""))
                 for bit in cut_long(unit, tokenizer)]
        if not record:
            found = join_short_units(found, lambda u: is_protected_chat_unit(
                u) or u.startswith("```"))
            found = _with_links(found) if links else found
        units += found
        beside.update(found if record == HEAD or read and record is False
                      else heads(lines))
    if read:    # a name that stands on many lines came in once
        return units, max(len(_told(text).split()), len(units)), beside
    # a paragraph without spaces has as many words as sentences
    return units, max(words, sum(len(u.split()) for u in units)), beside


def asked_for(engine, question, codes={}):
    """What the selection looks for, from a question or from none. The
    `codes` of the question are words to look for like its others."""
    from salt.engine.compressor import enrich_query
    from salt.engine.trie_core import clean_text_words, expand_with_stems
    keywords, vector, nouns, _ = enrich_query(
        question, engine.tokenizer, engine.model, engine.device,
        engine.args.extended_stopwords, engine.args.bge_prefix)
    asked = {"query_keywords": keywords, "query_embedding": vector,
             "query_proper_nouns": nouns}
    if codes:
        asked["query_proper_nouns"] = {*nouns, *codes}
        asked["token_fn"] = lambda line: expand_with_stems(
            clean_text_words(line)) | {code for code, held in codes.items()
                                       if held.search(line.lower())}
    return asked


def holding(texts, codes):
    """The places of the texts, a dict, that hold what a question names:
    those with a number, a version or a file, and those with a day. Two
    digits, a year or an "e.g." tell too little apart."""
    texts = {i: text.lower() for i, text in texts.items()}
    numbered, dated = set(), set()
    for name, code in codes.items():
        if name.startswith("day "):
            found = dated
        elif not re.fullmatch(r"edge .*|..?|\D{3}|(?:19|20)\d\d", name):
            found = numbered
        else:
            continue
        found.update(i for i, text in texts.items() if code.search(text))
    return numbered, dated


def pick(engine, rows, asked, word_budget, codes={}, beside=()):
    """The sentences of a text that serve a question best, or that cover
    the text best without one. Those with a number that the question names
    come first, up to half of the budget, then those of its days, up to
    three quarters. Those at the places `beside` the others, such as the
    units of a table and the names of its columns, come along where they
    are short.

    A budget too small for any whole sentence is raised to one, so a short
    text comes back as its best sentence rather than as nothing.

    Returns (their places in the text, the word budget, the share of the
    text's themes they cover).
    """
    from salt.engine.celf import coverage_select
    from salt.engine.chat_text import is_short_unit
    from salt.engine.trie_core import profile_themes
    sizes = {row["sent_idx"]: row["n_words"] for row in rows}
    if sum(sizes.values()) <= word_budget:
        return sorted(sizes), word_budget, 1.0

    def words(places):
        return sum(sizes[i] for i in places)

    held = {i for i in sizes if i in beside}
    held = held if 10 * words(held) <= word_budget else set()
    word_budget -= words(held)
    rows = [row for row in rows if row["sent_idx"] not in held]
    args = engine.args
    kw_df, themes = profile_themes(rows, args.theme_percentile)

    def select(rows, words):
        return coverage_select(rows, kw_df, themes, words, lam=args.lam,
                               query_mass_ratio=args.query_mass, **asked)

    def best(places, room):
        if words(places) > room:
            places = {sr.sent_idx for sr in select([
                row for row in rows if row["sent_idx"] in places], room)[0]}
        return places

    numbered, dated = holding(
        {row["sent_idx"]: row["text"] for row in rows}, codes)
    first = best(numbered, word_budget // 2)
    first |= best(dated - first, 3 * word_budget // 4 - words(first))
    if first:
        first |= best({row["sent_idx"] for row in rows} - first,
                      word_budget - words(first))
        covered = themes & {word for row in rows if row["sent_idx"] in first
                            for word in row["keyword_weights"]}
        return (sorted(held | first), word_budget + words(held),
                round(len(covered) / max(len(themes), 1), 4))

    whole = [row["n_words"] for row in rows if not is_short_unit(row["text"])
             ] or [row["n_words"] for row in rows]
    wanted, tight = word_budget, word_budget < min(whole)
    if tight:
        word_budget = max(whole)
    selected, stats = select(rows, word_budget)
    while tight and len(selected) > 1:
        left = {sr.sent_idx for sr in selected}
        word_budget = stats["words_used"] - 1
        selected, stats = select(
            [row for row in rows if row["sent_idx"] in left], word_budget)
    if tight and stats["words_used"] <= wanted:
        # a short line serves best, and others fit beside it
        word_budget = wanted
        selected, stats = select(rows, word_budget)
    return (sorted(held | {sr.sent_idx for sr in selected}),
            word_budget + words(held), stats.get("theme_coverage_pct", 0))
