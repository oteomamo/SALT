# -*- coding: utf-8 -*-
"""When a turn searches: the rows of the conversation filed inside the
time the question names.

A question about "what we talked about on 8 May" is answered from the
whole history unless something holds the other days out. The rule here
reads a time off the user's line, a day, a month, a year or a span
relative to the moment of asking, and hands every conversation row
filed outside it to the compressor as out of candidacy for that turn.
Attached files are never held out: their rows are filed when they are
attached, and a date on the line says nothing about them. A window
that holds no conversation rows is not applied.

The time in a question is as often when something happens as when it
was said: "when does my flight leave on Friday" needs a booking told
weeks ago. So when the question's own words are found better outside the
window than inside it, the few rows from outside that are closest to the
question stay in, unless it asks for a summary of that time or for
nothing but the time ("what happened last week").
"""

import calendar
import re
import time
from datetime import datetime, timedelta

import numpy as np

from salt.engine.trie_core import (extract_proper_nouns_in_query,
                                   extract_query_keywords)

MODES = ("off", "auto")
# the third mode, reachable only by /when: a window pinned by hand
PINNED = "pinned"
# how much more of the question's wording the rows outside must hold, as
# a share of it, and how many of them then stay in, in what room the
# rows of the time leave them and at least this share of the block
MARGIN = 0.1
NEAREST = 20
ROOM = 0.25
# what a turn records about its window, in this order
RECORD_KEYS = ("mode", "label", "start", "end", "rows_in", "rows_out",
               "rows_near", "note")
# the census of a session's time windows, one counter per outcome
CENSUS_KEYS = ("asked", "windowed", "pinned", "plain", "empty")
EMPTY = "no conversation rows in that window"
IN_VIEW = "its rows are all among the recent messages"

_MONTHS = {n.lower(): i for i, n in enumerate(calendar.month_name) if n}
_MONTHS.update({n.lower(): i for i, n in enumerate(calendar.month_abbr) if n})
_MONTHS["sept"] = 9
_WEEKDAYS = {n.lower(): i for i, n in enumerate(calendar.day_name)}
_WEEKDAYS.update({n.lower(): i for i, n in enumerate(calendar.day_abbr)})
_NUMBERS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4,
            "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
            "ten": 10, "couple": 2, "couple of": 2, "few": 3}
_M = "|".join(sorted(_MONTHS, key=len, reverse=True))
_W = "|".join(sorted(_WEEKDAYS, key=len, reverse=True))
_N = r"\d{1,4}|" + "|".join(sorted(_NUMBERS, key=len, reverse=True))
_BEFORE = r"(?:in|on|during|of|since|from|until|till|through|early|late|mid|last|this|for|around|about)"
# "since May" runs on from May and "until May" up to it, May included
_EDGE = re.compile(r"\b(since|after|until|(?<!the )till|up to|as of|before)"
                   r"\s+(?:the\s+)?(?:((?:beginning|start|middle|end"
                   r"|(?:first|last)\s+(?:days?|week|weekend|half))\s+of"
                   r"|early|mid|late)\s+(?:the\s+)?)?$")
# "before the end of May" and "before last week's exam" name days in it
_WITHIN = {"before": ("middle", "mid", "end", "late", "last"),
           "after": ("beginning", "start", "early", "first", "middle", "mid")}
_ITS_OWN = re.compile(r"(?:(?:last|this|past)\s+)?\w+(?:['\u2019]s\b|\s+(?:is|ends)\b)")
# "the last week of May" is a time in May, not the week before this one
_ALONE = rf"(?!\s+(?:of|in\s+(?:{_M}))\b)"
# "from Monday to Wednesday" is one time. A bare month, weekday or year
# needs a word in front of it to be a time at all
_TH = r"(?:st|nd|rd|th)?"
_TIME = (rf"\d{{1,2}}{_TH}\s+(?:of\s+)?(?:{_M})(?:\s+\d{{4}})?"
         rf"|(?:{_M})(?:\s+\d{{1,2}}{_TH})?(?:\s+\d{{4}})?"
         rf"|\d{{4}}(?:-\d{{1,2}}-\d{{1,2}})?|(?:last\s+|this\s+)?(?:{_W})"
         rf"|(?:last|this)\s+(?:week|month|year){_ALONE}|today"
         rf"|(?:{_N})\s+(?:day|week|month)s?\s+ago"
         rf"|(?:day\s+before\s+)?yesterday")
_JOIN = (r"\s*(?:[-\u2013\u2014]"
         r"|\b(?:and|or|(?:up\s+)?to|until|till|through)\b)\s*")
_PART = (r"(?:(?:in|on|the|early|mid|late|(?:beginning|start|middle|end"
         r"|(?:first|last)\s+week)\s+of)\s+)*")
_BARE = re.compile(rf"{_M}|{_W}|\d{{4}}")
_TWO = re.compile(
    rf"\b(?:(between|from|in|on|during|of|early|mid|late)\s+)?(?:the\s+)?"
    rf"({_TIME})({_JOIN}){_PART}({_TIME})\b")
# "3 to 10 May" and "May 3 to 10" name the month once
_DAYS = ((re.compile(
    rf"\b(\d{{1,2}}){_TH}(?={_JOIN}(?:the\s+)?\d{{1,2}}{_TH}"
    rf"\s+(?:of\s+)?({_M})\b)"), r"\1 \2"), (re.compile(
        rf"\b(({_M})\s+\d{{1,2}}{_TH}{_JOIN})(?:the\s+)?"
        rf"(?=\d{{1,2}}{_TH}\b(?!\s+(?:of\s+)?(?:{_M})\b))"), r"\1\2 "))
# "since Friday is a holiday" gives a reason and names no time
_REASON = r"(?!\s+(?:is|was|are|were|will|would|can|has|had|does|works|suits)\b)"
# "the 8 may be too many": a day before the month "may" with no year is
# read as a date only when the next word does not carry the modal on
_MODAL_NEXT = {"be", "have", "not", "also", "still", "never", "well", "need",
               "want", "get", "come", "go", "take", "make", "seem", "only",
               "just", "even", "already", "as", "or", "and"}

# a day told from today, with how far it is
_NEAR = {"day before yesterday": -2, "last night": -1, "yesterday": -1,
         "this morning": 0, "this afternoon": 0, "this evening": 0,
         "today": 0, "tonight": 0, "tomorrow": 1, "day after tomorrow": 2}
_NEARBY = re.compile(
    rf"\b(?:(?P<near>{'|'.join(sorted(_NEAR, key=len, reverse=True))})"
    rf"|in\s+(?P<ahead>{_N})\s+days?|(?P<ago>{_N})\s+days?\s+ago"
    rf"|(?P<which>last|this|next)\s+(?P<week>weekend|week){_ALONE}"
    rf"|(?:(?P<word>last|this|next|on)\s+)?(?P<name>{_W}))\b")


_PAST = re.compile(r"\b(?:did|was|were|been|had|came|went|kept|happened"
                   r"|said|told)\b")
# a question is about its other words: these name the time, the two who
# talk, or nothing in particular
_NOT_ASKED = {*_MONTHS, *_WEEKDAYS, *_NUMBERS, *"""
    today yesterday tomorrow tonight date time last past ago day days week
    weeks weekend month months year years since until till before after up
    through morning night early late me my you your we us our they them any
    anything everything anyone about out again still much many new list make
    give write talk talked discuss discussed tell told mention mentioned
    remind please go going get got doing went done busy kept weekly monthly
    report describe timeline chat gist highlight highlights problem problems
    achieve achieved
    """.split()}
# "what did I work on" names nothing, "when do I work" asks about work
_WORKED = {"work", "worked", "working"}
# words after which it can matter what day it is, but only to a question: to
# "she is 4 years old" a small model replies with the date. "May" is mostly
# a verb
_CALENDAR = re.compile(
    r"\b(?:today|tonight|tomorrow|yesterday|ago|until|(?:19|20)\d\d"
    r"|(?:date|day|week|weekend|month|year)s?|"
    + "|".join(n for n in (*calendar.day_name, *calendar.month_name[1:])
               if n != "May") + r")\b", re.IGNORECASE)
_ASKS = re.compile(r"\?|\b(?:what|which|how|date)\b"
                   r"|^(?:is|are|do|does|did|will|can)\b", re.IGNORECASE)
_ASKS_WHEN = re.compile(
    r"\b(?:how old|when(?:['\u2019]s"
    r"|\s+(?:is|are|was|were|do|does|did|will)))\b", re.IGNORECASE)


def _num(text):
    return int(text) if text.isdigit() else _NUMBERS[text]


def _modal(text, m):
    """Whether a day-month match reads as the modal "may" instead."""
    if _MONTHS[m.group(2)] != 5 or m.group(3):
        return False
    after = text[m.end():].split()
    return bool(after) and after[0] in _MODAL_NEXT


def _day(dt):
    return datetime(dt.year, dt.month, dt.day)


def _week(dt):
    start = _day(dt) - timedelta(days=dt.weekday())
    return start, start + timedelta(days=7)


def _month(year, month):
    start = datetime(year, month, 1)
    end = datetime(year + 1, 1, 1) if month == 12 else datetime(year, month + 1, 1)
    return start, end


def _label(start, end):
    last = end - timedelta(days=1)
    if last.date() == start.date():
        return start.strftime("%-d %B %Y")
    if (start.day, last.day) == (1, calendar.monthrange(last.year, last.month)[1]):
        if start.month == last.month and start.year == last.year:
            return start.strftime("%B %Y")
        if (start.month, start.day, last.month) == (1, 1, 12) and start.year == last.year:
            return str(start.year)
    if start.year == last.year and start.month == last.month:
        return f"{start.day} to {last.strftime('%-d %B %Y')}"
    if start.year == last.year:
        return f"{start.strftime('%-d %B')} to {last.strftime('%-d %B %Y')}"
    return f"{start.strftime('%-d %B %Y')} to {last.strftime('%-d %B %Y')}"


def parse(line, anchor=None):
    """The time a line names, as a spec, or None when it names none.
    A spec is {"kind": day|month|year|span|two, ...}: a day or a month
    without a year carries year None and takes one when resolved, and
    "two" runs from its "first" spec to its "last". An "edge" of "since",
    "after", "until" or "before" leaves the other end open. A relative
    term is read against `anchor` (epoch seconds, the moment of asking;
    None means now), and before a date, unless that one has its year and
    stands beside it."""
    text = " ".join((line or "").lower().replace(",", " ").split())
    if not text:
        return None
    now = datetime.fromtimestamp(time.time() if anchor is None else anchor)
    both, rest = _two(text, now)
    if both and not (_relative(rest, now) or _dated(rest, True)
                     or _dated(rest, False)):
        return both
    full, told = _dated(text, True), _relative(text, now)
    if full and told:
        between = text[min(full[1], told[1]):max(full[1], told[1])]
        if (not re.fullmatch(r"(?:[\w/-]+\s+){0,3}", between)
                or re.search(r"\b(?:about|for)\b", between)):
            full = None             # the date of something else
    found = full or told or _dated(text, False)
    if found is None:
        return None
    spec, at = found
    edge = _EDGE.search(text[:at])
    # "what was I up to last week" is about that week alone
    if edge and not (edge.group(1) == "up to" and spec["kind"] == "span"):
        word, part = edge.group(1), (edge.group(2) or " ").split(" ")[0]
        word = word if word in ("since", "after", "before") else "until"
        if word not in _WITHIN or not (part in _WITHIN[word]
                                       or _ITS_OWN.match(text[at:])):
            spec["edge"] = word
    return spec


def _two(text, now):
    """The spec of two times with a word between them and the line without
    them, or (None, line)."""
    for days, twice in _DAYS:
        text = days.sub(twice, text)
    for m in _TWO.finditer(text):
        word, one, join, two = m.groups()
        first, last = _alone(one, now), _alone(two, now)
        if (not (first and last) or _EDGE.search(text[:m.start()])
                or not word and _BARE.fullmatch(one)
                and not re.search(r" \d{4}$", two)
                or two.endswith(" may")
                and _MODAL_NEXT & set(text[m.end():].split()[:1])):
            continue
        # "on Tuesday or Monday" lists them in any order
        listed = (word not in ("between", "from")
                  and join.strip() in ("and", "or"))
        year = last.get("year") or first.get("year")
        if last["kind"] == "span":
            year = year or datetime.fromtimestamp(last["end"] - 1).year
            if not listed and re.search(rf"\b(?:{_W})$", one):
                # the Monday before that Wednesday
                first = _alone(one, datetime.fromtimestamp(last["start"]))
        spec = {"kind": "two", "first": first, "last": last, "year": year,
                "listed": listed}
        return spec, f"{text[:m.start()]} {text[m.end():]}"
    return None, text


def _alone(words, now):
    """The spec of words that are a time from first to last, or None."""
    found = (_relative(f"on {words}", now) or _dated(f"in {words}", True)
             or _dated(f"in {words}", False))
    return found and found[0]


def _dated(text, with_year):
    """(spec, where it starts) for a date written out, or None."""
    m = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", text)
    if m:
        y, mo, d = (int(x) for x in m.groups())
        if 1 <= mo <= 12 and 1 <= d <= calendar.monthrange(y, mo)[1]:
            return {"kind": "day", "day": d, "month": mo, "year": y}, m.start()
    year = r"\s+(\d{4})\b" if with_year else r"()"
    m = re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_M})\b{year}", text)
    if m and 1 <= int(m.group(1)) <= 31 and not _modal(text, m):
        return ({"kind": "day", "day": int(m.group(1)),
                 "month": _MONTHS[m.group(2)],
                 "year": int(m.group(3)) if m.group(3) else None}, m.start())
    m = re.search(rf"\b({_M})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b{year}", text)
    if m and 1 <= int(m.group(2)) <= 31:
        return ({"kind": "day", "day": int(m.group(2)),
                 "month": _MONTHS[m.group(1)],
                 "year": int(m.group(3)) if m.group(3) else None}, m.start())
    if with_year:
        m = re.search(rf"\b({_M})\s+(\d{{4}})\b", text)
    else:
        # "after April left" may be about a person
        m = (re.search(rf"\b{_BEFORE}\s+({_M})\b()", text)
             or re.search(rf"\b(?:after|before|(?:first|last)\s+\w+\s+of)"
                          rf"\s+({_M})\b()(?=\W*$|\s+(?:about|for|on|wh\w+|how)\b)",
                          text))
    if m:
        return ({"kind": "month", "month": _MONTHS[m.group(1)],
                 "year": int(m.group(2)) if m.group(2) else None}, m.start(1))
    m = re.search(r"\b(?:in|during|of|since|from|through|until|till|before|after)"
                  r"\s+(\d{4})\b", text)
    if m and not with_year and 1900 <= int(m.group(1)) <= 2100:
        return {"kind": "year", "year": int(m.group(1))}, m.start(1)
    return None


def _relative(text, now):
    """(spec, where it starts) for a span told from the moment of asking,
    or None."""
    today = _day(now)

    def span(m, start, end):
        return ({"kind": "span", "start": start.timestamp(),
                 "end": end.timestamp()}, m.start())

    def months_back(n):
        y, mo = now.year, now.month - n
        while mo < 1:
            mo += 12
            y -= 1
        return y, mo

    m = re.search(r"\bday before yesterday\b", text)
    if m:
        return span(m, today - timedelta(days=2), today - timedelta(days=1))
    m = re.search(r"\byesterday\b", text)
    if m:
        return span(m, today - timedelta(days=1), today)
    m = re.search(r"\b(?:today|this morning)\b", text)
    if m:
        return span(m, today, today + timedelta(days=1))
    m = re.search(rf"\blast night\b{_ALONE}", text)
    if m:                           # with what was said past midnight
        return span(m, today - timedelta(days=1), today + timedelta(hours=5))
    m = re.search(rf"\blast weekend\b{_ALONE}", text)
    if m:
        monday = _week(today)[0]
        return span(m, monday - timedelta(days=2), monday)
    m = re.search(rf"\b({_N})\s+(day|week|month)s?\s+ago\b", text)
    if m:
        n, unit = _num(m.group(1)), m.group(2)
        if unit == "day":
            d = today - timedelta(days=n)
            return span(m, d, d + timedelta(days=1))
        if unit == "week":
            return span(m, *_week(today - timedelta(days=7 * n)))
        return span(m, *_month(*months_back(n)))
    m = (re.search(rf"\b(?:last|past)\s+({_N})\s+(day|week|month)s?\b{_ALONE}", text)
         or re.search(rf"\b(?:the\s+(?:last|past)|past)()\s+(week|month|year)\b{_ALONE}", text))
    if m:
        n, unit = _num(m.group(1) or "one"), m.group(2)
        end = today + timedelta(days=1)
        if unit == "day":
            return span(m, today - timedelta(days=n - 1), end)
        if unit == "week":
            return span(m, today - timedelta(days=7 * n), end)
        return span(m, datetime(*months_back(12 if unit == "year" else n), 1), end)
    m = re.search(rf"\b(last|this)\s+(week|month|year)\b{_ALONE}", text)
    if m:
        last = m.group(1) == "last"
        if m.group(2) == "week":
            return span(m, *_week(today - timedelta(days=7 * last)))
        if m.group(2) == "month":
            return span(m, *_month(*months_back(int(last))))
        y = now.year - last
        return span(m, datetime(y, 1, 1), datetime(y + 1, 1, 1))
    m = re.search(rf"\b(?:(last|on|this)\s+({_W})|since\s+({_W}){_REASON})\b", text)
    if m:
        back = (today.weekday() - _WEEKDAYS[m.group(2) or m.group(3)]) % 7
        if m.group(1) in ("last", None) and back == 0:
            back = 7
        d = today - timedelta(days=back)
        spec, at = span(m, d, d + timedelta(days=1))
        return spec, at if m.group(1) else m.start(3)
    return None


def window(spec, year=None):
    """(start, end, label) for a spec, epoch seconds, end exclusive, an
    open end None. `year` fills a day or a month that named none. None
    when the day does not exist in that year."""
    y = spec.get("year") or year
    if spec["kind"] == "two":
        first, last = spec["first"], spec["last"]
        a, b = window(first, y), window(last, y)
        if a and b and a[0] > b[0] and not spec["listed"]:
            # "from November to February" runs into the next year
            if first.get("year", y) is None:
                a = window(first, y - 1)
            elif last.get("year", y) is None:
                b = window(last, y + 1)
        if not (a and b):
            return None
        s, e = min(a[0], b[0]), max(a[1], b[1])
        return s, e, _label(*map(datetime.fromtimestamp, (s, e)))
    if spec["kind"] == "span":
        s, e = (datetime.fromtimestamp(spec[k]) for k in ("start", "end"))
    elif y is None:
        return None
    elif spec["kind"] == "year":
        s, e = datetime(y, 1, 1), datetime(y + 1, 1, 1)
    elif spec["kind"] == "month":
        s, e = _month(y, spec["month"])
    else:
        if spec["day"] > calendar.monthrange(y, spec["month"])[1]:
            return None
        s = datetime(y, spec["month"], spec["day"])
        e = s + timedelta(days=1)
    edge, day = spec.get("edge"), timedelta(days=1)
    if e - s > day:                 # "before May" leaves May out
        if edge == "after":
            edge, s = "since", e
        elif edge == "before":
            edge, e = "until", s
    if edge in ("since", "after"):
        return s.timestamp(), None, f"since {_label(s, s + day)}"
    if edge in ("until", "before"):
        return None, e.timestamp(), f"until {_label(e - day, e)}"
    return s.timestamp(), e.timestamp(), _label(s, e)


def days(line, anchor=None):
    """The days a line names, gone by or to come, for a text that writes
    them in its own way: [(what to call it, year or None, month, day)], and
    whether it asks about these alone. A time of up to a month is all its
    days, which have no name each. A weekday is the last one and the next,
    unless the line says which."""
    now = datetime.fromtimestamp(time.time() if anchor is None else anchor)
    today, spec, found = _day(now), parse(line, anchor) or {}, {}
    try:
        start, end, _ = spec and window(spec, now.year) or (None, None, "")
    except (OverflowError, ValueError):     # no day after 9999-12-31
        start = end = None
    if start and not end:           # "since Monday" is up to today
        end = (today + timedelta(days=1)).timestamp()
    short = bool(start and end and end - start < 32 * 24 * 3600)
    alone = short or bool(spec.get("listed")) or (
        spec.get("kind") == "day" and "edge" not in spec)
    if short and not spec.get("listed"):
        known = spec["kind"] == "span" or spec.get("year")
        day, last = map(datetime.fromtimestamp, (start, end))
        while day < last:
            found[day.year if known else None, day.month, day.day] = ""
            day += timedelta(days=1)
    for one in (spec, spec.get("first", {}), spec.get("last", {})):
        if one.get("kind") == "day":
            found[one["year"], one["month"], one["day"]] = (
                f"{one['day']} {calendar.month_name[one['month']]}")

    def name(words, offset):
        day = today + timedelta(days=offset)
        found[day.year, day.month, day.day] = words

    text = " ".join((line or "").lower().replace(",", " ").split())
    for m in _NEARBY.finditer(text):
        if m["near"]:
            name(m["near"], _NEAR[m["near"]])
        elif m["ahead"]:
            name(m[0], _num(m["ahead"]))
        elif m["ago"]:
            name(m[0], -_num(m["ago"]))
        elif m["week"]:
            monday = {"last": -7, "this": 0, "next": 7}[
                m["which"]] - today.weekday()
            for i in range(5 if m["week"] == "weekend" else 0, 7):
                name("", monday + i)
        elif m["word"] or len(m["name"]) > 3:
            which = _WEEKDAYS[m["name"]]
            ahead = (which - today.weekday()) % 7
            for offset in {"last": {ahead - 7}, "this": {ahead - 7, ahead},
                           "next": {ahead or 7, ahead + 7}}.get(
                               m["word"], {ahead - 7, ahead, ahead or 7}):
                name(f"a {calendar.day_name[which]}", offset)
        else:
            continue
        alone = spec.get("edge") is None and not re.search(
            r"\b(?:until|till|before|by|after) (?:the )?$", text[:m.start()])
    return [(words, *day) for day, words in found.items()], alone


def rows_outside(trie, start, end):
    """(held out, rows in): the living conversation rows filed outside
    [start, end), and how many are inside. None leaves that end open. A
    row without a time is never held out and never counted in; a file
    row is never touched."""
    out, n_in = set(), 0
    for i in range(len(trie.texts)):
        if not trie.alive[i] or trie.sources[i] is not None:
            continue
        ts = trie.timestamps[i]
        if ts is None:
            continue
        if (start is None or start <= ts) and (end is None or ts < end):
            n_in += 1
        else:
            out.add(i)
    return out, n_in


def years_of(trie):
    """The years the conversation has rows in, latest first."""
    years = set()
    for i in range(len(trie.texts)):
        if trie.alive[i] and trie.sources[i] is None and trie.timestamps[i] is not None:
            years.add(datetime.fromtimestamp(trie.timestamps[i]).year)
    return sorted(years, reverse=True)


def _told_outside(trie, line, out, kept, hidden, vector, over):
    """Whether the rows held out carry more of the question's own words
    than the conversation rows left in, past those already `hidden`."""
    plain = _NOT_ASKED | (_WORKED if _PAST.search(line.lower()) else set())
    words = [found - plain for found in (
        extract_query_keywords(line), extract_proper_nouns_in_query(line))]
    if not any(words):              # "what happened" or "what is on"
        return not over
    if len(kept) < NEAREST:
        return True                 # few rows say little either way
    without, within = (trie.evidence(rows, vector, *words)["match"]
                       for rows in (out.difference(hidden), kept))
    return without - within > MARGIN or not (without or within)


def _closest(trie, rows, vector, room):
    """The rows closest to the question, as many as `room` words hold."""
    rows, near = sorted(rows), set()
    order = np.argsort(-(trie.embeddings[rows] @ vector), kind="stable")
    for i in (rows[k] for k in order[:NEAREST]):
        if trie.n_words[i] <= room:
            near.add(i)
            room -= trie.n_words[i]
    return near


def decide(mode, line, trie, anchor=None, pinned=None, vector=None,
           hidden=(), budget=float("inf")):
    """The window for one turn as (held out, record): held out is None
    when the turn is not windowed; the record says what was decided, or
    None when there was nothing to decide. The words of a pinned time win
    over the mode and are read again each turn, so "today" moves on;
    under `auto` the line decides; under `off` nothing else does.
    A day or a month without a year tries the conversation's own years,
    latest first, and the anchor's year last. With `vector`, the encoded
    question, up to NEAREST rows from outside stay in when the question's
    words are found better there, chosen among those not already `hidden`
    from the turn. The rows of the time have the first call on the
    `budget`, the words of the block. A time whose rows are all hidden
    holds nothing out. A pinned window is always strict. Never raises
    into a turn."""
    try:
        spec = (parse(pinned, anchor) if pinned is not None
                else parse(line, anchor) if mode == "auto" else None)
        if spec is None:
            return None, None
        how = PINNED if pinned is not None else mode
        now = time.time() if anchor is None else anchor
        years = [spec["year"]] if spec.get("year") else years_of(trie) + [
            datetime.fromtimestamp(now).year]
        seen, first = set(), None
        for y in years:
            if y in seen:
                continue
            seen.add(y)
            w = window(spec, y)
            if w is None:
                continue
            start, end, label = w
            if (pinned is None and start is None and not spec.get("year")
                    and spec["kind"] != "span" and end <= now
                    and y >= datetime.fromtimestamp(now).year - 1
                    and not _PAST.search(line.lower())):
                # "to pay before 10 January" is said of the next one
                return None, None
            out, n_in = rows_outside(trie, start, end)
            if first is None:
                first = (start, end, label)
            if n_in:
                near, note = set(), None
                if pinned is None and vector is not None:
                    kept = [i for i in range(len(trie.texts))
                            if trie.alive[i] and trie.sources[i] is None
                            and i not in out and i not in hidden]
                    if not kept:
                        out, note = set(), IN_VIEW
                    elif _told_outside(trie, line, out, kept, hidden, vector,
                                       end is None or end <= now
                                       or _PAST.search(line.lower())):
                        room = budget - sum(trie.n_words[i] for i in kept)
                        near = _closest(trie, out.difference(hidden), vector,
                                        max(room, ROOM * budget))
                out -= near
                return (None if note else out), {
                    "mode": how, "label": label, "start": start, "end": end,
                    "rows_in": n_in, "rows_out": len(out),
                    "rows_near": len(near), "note": note}
        start, end, label = first if first else (None, None, "")
        return None, {"mode": how, "label": label, "start": start, "end": end,
                      "rows_in": 0, "rows_out": 0, "rows_near": 0,
                      "note": EMPTY}
    except Exception as exc:
        return None, {"mode": mode, "label": "", "start": None, "end": None,
                      "rows_in": 0, "rows_out": 0, "rows_near": 0,
                      "note": f"{type(exc).__name__}: {exc}"}


def names_day(line):
    """Whether what day it is may matter to the answer to a line."""
    return bool(_ASKS_WHEN.search(line)
                or _ASKS.search(line) and _CALENDAR.search(line))


def census():
    """A fresh census: turns looked at, windows applied by the rule and
    by hand, turns naming no time, and times that held no rows.
    Session-lifetime, never persisted."""
    return {"asked": 0, "windowed": 0, "pinned": 0, "plain": 0, "empty": 0}


def count(census, rec):
    """One more turn looked at: `rec` is that turn's record, None when
    the line named no time."""
    census["asked"] += 1
    if rec is None:
        census["plain"] += 1
    elif rec["note"]:
        census["empty"] += 1
    else:
        census["pinned" if rec["mode"] == PINNED else "windowed"] += 1


def census_lines(census):
    """The /stats lines for a session's census; nothing when the session
    does not look."""
    if census is None:
        return []
    assert tuple(census) == CENSUS_KEYS
    return [f"time census: {census['asked']} turns looked at, "
            f"{census['windowed']} windowed by the rule, {census['pinned']} "
            f"pinned by hand, {census['plain']} naming no time, "
            f"{census['empty']} with no rows to search in the time named"]


def lines(rec):
    """The /stats lines for one turn's window; nothing on a turn without
    one."""
    if rec is None:
        return []
    assert tuple(rec) == RECORD_KEYS
    if rec["note"]:
        named = f" {rec['label']!r}" if rec["label"] else ""
        return [f"time window ({rec['mode']}): not applied{named}, {rec['note']}"]
    near = (f", the {rec['rows_near']} closest from outside kept"
            if rec["rows_near"] else "")
    return [f"time window ({rec['mode']}): {rec['label']}, {rec['rows_in']} "
            f"conversation rows in, {rec['rows_out']} held out{near}"]
