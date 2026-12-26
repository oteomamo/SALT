# -*- coding: utf-8 -*-
"""Regression harness for the time a turn searches.

Pins what a line can name as a time, the window each resolves to, and
the conversation rows a window holds out. Groups:

  A. THE PARSER - against a fixed moment of asking: a day written as
     day-month, month-day or ISO, with or without a year; a month with
     a year or after a preposition; a year after a preposition; and
     the relative spans (today, yesterday, the day before, N days or
     weeks or months ago, the last N days, last or this week, month
     and year, the last week up to now, last or on a weekday). "since"
     and "until" leave the other end open, "after" and "before" a month
     or a year leave it out, a date with its year is read before a
     relative term beside it, and the last week of a month is that
     month. Two times with a word between them are one span, from the
     start of the first to the end of the second, unless the line names
     another time beside them. A modal "may", a bare month that is a
     verb, a "since" that gives a reason, and an ordinary question name
     nothing. A question with a word of the calendar in it is told from
     any other line. For a text with dates in it, a line names its days,
     those to come too.
  B. THE ROWS - on a hand-built session with timestamps (no encoder):
     a day window holds out the other days' conversation rows and
     never a file row or a row without a time; a day without a year
     takes the conversation's own year; a time with no rows is
     reported as not applied; the mode and a pinned window are
     honored; given the question's vector, the closest rows from
     outside stay in when the question's words are found better there or
     nowhere, or the time has few rows, past those already hidden from
     the turn and in the room the time leaves them, and none does when
     the words are found inside or the question is about nothing but a
     time gone by; a time whose rows are all in view holds nothing out;
     the record and the census carry the asserted keys and print as
     promised.
  C. THE FLAG - real sessions through the chat turn against a fake
     runner: --when auto against off on an undated line is
     byte-identical (prompts, stats, no record, no ledger fields); a
     summary of one day under auto holds the other days out so the
     block holds that day's rows and the attached file's, records the
     window and carries it into the ledger; a question that names a day
     also reaches the closest rows of the other days, and "today" finds
     what was said weeks earlier; a summary of today keeps to today
     while all of it is on the screen; a time with no rows selects as
     off does and says so; under off a dated line selects as before.
  D. THE COMMAND AND THE CENSUS - /when shows, sets and pins; a pinned
     window holds out under off and clears on a mode; a pinned "today"
     is the day of each turn; a time that does not read, or that no
     calendar reaches, is refused; the census counts every turn looked
     at; and /stats prints the window and the census, with the rows a
     window held out apart from those of the recent messages.
  E. THE TURN'S OWN TIME - a scripted run whose items carry timestamps
     tells the model how long ago a row was said counted from the
     item's time and not from the day the run is made. The label of a
     row from another day carries its date. The block opens with the day
     of the turn and, when a window held rows out, the time searched,
     and neither is written anywhere else in the prompt.

Groups A and B need no encoder; the others need the BGE encoder
(downloaded to the HF cache on first use). CPU is the default device;
the run takes about a minute.

Usage:
    python scripts/chat_when_regression.py [--device cpu]
"""

import argparse
import io
import json
import re
import sys
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from salt.chat import when as W
from salt.engine.session_trie import SessionTrie

if not __debug__:
    sys.exit("run without -O: this harness is assert-based")

ASK = datetime(2026, 9, 10, 15, 0)          # a Thursday
ANCHOR = ASK.timestamp()


def day(y, m, d):
    s = datetime(y, m, d)
    return s.timestamp(), (s + timedelta(days=1)).timestamp()


def resolved(line, year=None):
    spec = W.parse(line, ANCHOR)
    if spec is None:
        return None
    w = W.window(spec, year)
    return None if w is None else (w[0], w[1], w[2])


def check_parser():
    cases = {
        "Summarize what Caroline and Melanie talked about on 8 May 2023, in about 100 words.":
            (*day(2023, 5, 8), "8 May 2023"),
        "What did we decide on May 8, 2023?": (*day(2023, 5, 8), "8 May 2023"),
        "Notes from 2023-05-08 please": (*day(2023, 5, 8), "8 May 2023"),
        "the 8th of May 2023": (*day(2023, 5, 8), "8 May 2023"),
        "what happened in May 2023": (datetime(2023, 5, 1).timestamp(),
                                      datetime(2023, 6, 1).timestamp(), "May 2023"),
        "what did we cover during 2023": (datetime(2023, 1, 1).timestamp(),
                                          datetime(2024, 1, 1).timestamp(), "2023"),
        "what did I tell you yesterday?": (*day(2026, 9, 9), "9 September 2026"),
        "and the day before yesterday": (*day(2026, 9, 8), "8 September 2026"),
        "recap today": (*day(2026, 9, 10), "10 September 2026"),
        "three days ago we spoke about it": (*day(2026, 9, 7), "7 September 2026"),
        "what came up last week": (datetime(2026, 8, 31).timestamp(),
                                   datetime(2026, 9, 7).timestamp(), "31 August to 6 September 2026"),
        "everything this week": (datetime(2026, 9, 7).timestamp(),
                                 datetime(2026, 9, 14).timestamp(), "7 to 13 September 2026"),
        "the last 3 days": (datetime(2026, 9, 8).timestamp(),
                            datetime(2026, 9, 11).timestamp(), "8 to 10 September 2026"),
        "over the past two weeks": (datetime(2026, 8, 27).timestamp(),
                                    datetime(2026, 9, 11).timestamp(), "27 August to 10 September 2026"),
        "what did we do last month": (datetime(2026, 8, 1).timestamp(),
                                      datetime(2026, 9, 1).timestamp(), "August 2026"),
        "two weeks ago": (datetime(2026, 8, 24).timestamp(),
                          datetime(2026, 8, 31).timestamp(), "24 to 30 August 2026"),
        "what did we say last monday": (*day(2026, 9, 7), "7 September 2026"),
        "on friday you mentioned a gasket": (*day(2026, 9, 4), "4 September 2026"),
        "last year's plans": (datetime(2025, 1, 1).timestamp(),
                              datetime(2026, 1, 1).timestamp(), "2025"),
        "what came up in the last week": (datetime(2026, 9, 3).timestamp(),
                                          datetime(2026, 9, 11).timestamp(),
                                          "3 to 10 September 2026"),
        "my spending over the past month": (datetime(2026, 8, 1).timestamp(),
                                            datetime(2026, 9, 11).timestamp(),
                                            "1 August to 10 September 2026"),
        "last Friday, on 4 May 2023, she called": (*day(2023, 5, 4), "4 May 2023"),
        "the last two weeks of May 2023": (datetime(2023, 5, 1).timestamp(),
                                           datetime(2023, 6, 1).timestamp(), "May 2023"),
        "what changed since last week": (datetime(2026, 8, 31).timestamp(), None,
                                         "since 31 August 2026"),
        "everything since Thursday": (datetime(2026, 9, 3).timestamp(), None,
                                      "since 3 September 2026"),
        "after the 8 May 2023 meeting": (day(2023, 5, 8)[0], None, "since 8 May 2023"),
        "what had we decided until yesterday": (None, day(2026, 9, 9)[1],
                                                "until 9 September 2026"),
        "the plan as of May 2023": (None, datetime(2023, 6, 1).timestamp(),
                                    "until 31 May 2023"),
        "before 2023": (None, datetime(2023, 1, 1).timestamp(), "until 31 December 2022"),
        "after May 2023": (datetime(2023, 6, 1).timestamp(), None, "since 1 June 2023"),
        "since the beginning of May 2023": (datetime(2023, 5, 1).timestamp(), None,
                                            "since 1 May 2023"),
        "until the end of May 2023": (None, datetime(2023, 6, 1).timestamp(),
                                      "until 31 May 2023"),
        "before the end of May 2023": (datetime(2023, 5, 1).timestamp(),
                                       datetime(2023, 6, 1).timestamp(), "May 2023"),
        "since the last week of May 2023": (datetime(2023, 5, 1).timestamp(), None,
                                            "since 1 May 2023"),
        "before last week's exam": (datetime(2026, 8, 31).timestamp(),
                                    datetime(2026, 9, 7).timestamp(),
                                    "31 August to 6 September 2026"),
        "after last week\u2019s meeting": (datetime(2026, 8, 31).timestamp(),
                                       datetime(2026, 9, 7).timestamp(),
                                       "31 August to 6 September 2026"),
        "to do before this week is over": (datetime(2026, 9, 7).timestamp(),
                                           datetime(2026, 9, 14).timestamp(),
                                           "7 to 13 September 2026"),
        "after the end of May 2023": (datetime(2023, 6, 1).timestamp(), None,
                                      "since 1 June 2023"),
        "before the beginning of May 2023": (None, datetime(2023, 5, 1).timestamp(),
                                             "until 30 April 2023"),
        "what did I say last month about 12 June 2026": (
            datetime(2026, 8, 1).timestamp(), datetime(2026, 9, 1).timestamp(),
            "August 2026"),
        "the last week in May 2023": (datetime(2023, 5, 1).timestamp(),
                                      datetime(2023, 6, 1).timestamp(), "May 2023"),
        "what was I up to last week": (datetime(2026, 8, 31).timestamp(),
                                       datetime(2026, 9, 7).timestamp(),
                                       "31 August to 6 September 2026"),
        "The contract of 4 May 2023, what did I say about it last week?": (
            datetime(2026, 8, 31).timestamp(), datetime(2026, 9, 7).timestamp(),
            "31 August to 6 September 2026"),
        "what did I say this morning?": (*day(2026, 9, 10),
                                         "10 September 2026"),
        "what did we talk about last night": (
            day(2026, 9, 9)[0], datetime(2026, 9, 10, 5).timestamp(),
            "9 September 2026"),
        "what did I do last weekend": (
            day(2026, 9, 5)[0], day(2026, 9, 6)[1], "5 to 6 September 2026"),
    }
    for line, want in cases.items():
        got = resolved(line)
        assert got == want, (line, got, want)
    for line, first, last in (
            ("What did we decide between May and July 2023?",
             (2023, 5, 1), (2023, 7, 31)),
            ("What did I spend from May 2022 until March 2023?",
             (2022, 5, 1), (2023, 3, 31)),
            ("from 8 May to 3 June 2023", (2023, 5, 8), (2023, 6, 3)),
            ("the 3rd to the 10th of May 2023", (2023, 5, 3), (2023, 5, 10)),
            ("May 3-10, 2023", (2023, 5, 3), (2023, 5, 10)),
            ("2023-05-08 to 2023-06-03", (2023, 5, 8), (2023, 6, 3)),
            ("between 2021 and 2023", (2021, 1, 1), (2023, 12, 31)),
            ("from November to February 2023", (2022, 11, 1), (2023, 2, 28)),
            ("from November 2022 to February", (2022, 11, 1), (2023, 2, 28)),
            ("in May or March 2023", (2023, 3, 1), (2023, 5, 31)),
            ("What did we do from Monday to Wednesday?",
             (2026, 9, 7), (2026, 9, 9)),
            ("between Thursday and Tuesday", (2026, 9, 3), (2026, 9, 8)),
            ("on Wednesday or Monday", (2026, 9, 7), (2026, 9, 9)),
            ("from last week until yesterday", (2026, 8, 31), (2026, 9, 9)),
            ("from the end of May until today", (2026, 5, 1), (2026, 9, 10)),
            ("from November until today", (2025, 11, 1), (2026, 9, 10))):
        got = resolved(line)
        assert got and got[:2] == (day(*first)[0], day(*last)[1]), (line, got)
    for line, want in (
            ("last week, about the trip from 3 to 10 May",
             "31 August to 6 September 2026"),
            ("on 4 May 2023 about the shop open from Monday to Friday",
             "4 May 2023"),
            ("the 8 May 2023 call and the one on 25 June", "8 May 2023"),
            ("the last weekend of May 2023", "May 2023")):
        assert resolved(line)[2] == want, (line, resolved(line))
    # a day or a month without a year waits for one
    spec = W.parse("what did we discuss on 8 May?", ANCHOR)
    assert spec == {"kind": "day", "day": 8, "month": 5, "year": None}, spec
    assert W.window(spec, None) is None
    assert W.window(spec, 2023)[2] == "8 May 2023"
    assert W.parse("what happened in may", ANCHOR) == {"kind": "month", "month": 5, "year": None}
    assert W.parse("the last week of May", ANCHOR) == {"kind": "month", "month": 5, "year": None}
    assert W.parse("since May", ANCHOR) == {"kind": "month", "month": 5, "year": None,
                                            "edge": "since"}
    for line, edge in (("What did we decide after May?", "after"),
                       ("before May, what was planned?", "before")):
        assert W.parse(line, ANCHOR) == {"kind": "month", "month": 5,
                                         "year": None, "edge": edge}, line
    assert W.window({"kind": "day", "day": 31, "month": 2, "year": None}, 2024) is None
    months = W.parse("What did we decide between May and July?", ANCHOR)
    assert W.window(months, None) is None
    assert W.window(months, 2023)[2] == "1 May to 31 July 2023"
    for line in ("we may have discussed it already", "can you summarize?",
                 "what did I do after April left?",
                 "the day after may be too late",
                 "since Friday is a holiday, who feeds the cat?",
                 "march the troops home", "the 8 may be too many",
                 "8 to 10 may be too many", "I may or may not come",
                 "I walk from 9 to 5", "between you and me",
                 "on the last night of our stay",
                 "what is 2023 minus 5", "nothing dated here", ""):
        assert W.parse(line, ANCHOR) is None, line
    for line in ("What's the date?", "How many days until Christmas?",
                 "is next FRIDAY a holiday", "a note with today's date",
                 "When did I tell you that?", "and when's my flight",
                 "How old is Tom?"):
        assert W.names_day(line), line
    for line in ("May I ask you something?", "Is this the update?",
                 "Is the code 4471?", "How is the daylight?",
                 "Tell me when it is done", "She is 4 years old.",
                 "We pay 900 euros a month.", "born in March 1990", ""):
        assert not W.names_day(line), line
    print("A. parser: days, months, years and relative spans resolve to the "
          "asserted windows against a fixed moment, two times with a word "
          "between them are one span, since and until leave one end open, a "
          "day or month without a year waits for one, modal or bare words "
          "name nothing, and questions about a day are found")


def hand_built(tmp):
    trie = SessionTrie("when_hand", cache_dir=tmp)
    may8 = datetime(2023, 5, 8, 13, 56).timestamp()
    may25 = datetime(2023, 5, 25, 13, 14).timestamp()
    rows = [
        ("Caroline: I went to the support group.", None, may8),
        ("Melanie: That sounds like it helped.", None, may8 + 30),
        ("Caroline: I want to study counseling.", None, may8 + 60),
        ("Caroline: The camping trip is booked.", None, may25),
        ("Melanie: Bring the good tent.", None, may25 + 30),
        ("The orchard holds forty apple trees.", "orchard.txt", may8 + 5),
        ("An old row with no time on it.", None, None),
    ]
    for text, source, ts in rows:
        trie.texts.append(text)
        trie.roles.append("user")
        trie.turns.append(0)
        trie.sources.append(source)
        trie.origins.append(None)
        trie.timestamps.append(ts)
        trie.n_words.append(len(text.split()))
        trie.keyword_weights.append({})
        trie.alive.append(True)
    return trie


def check_rows(tmp):
    trie = hand_built(tmp)
    start, end = day(2023, 5, 8)
    out, n_in = W.rows_outside(trie, start, end)
    assert out == {3, 4} and n_in == 3, (out, n_in)
    assert W.years_of(trie) == [2023]
    held, rec = W.decide("auto", "What did we talk about on 8 May 2023?", trie, ANCHOR)
    assert held == {3, 4} and tuple(rec) == W.RECORD_KEYS, rec
    assert rec["mode"] == "auto" and rec["label"] == "8 May 2023", rec
    assert (rec["rows_in"], rec["rows_out"], rec["note"]) == (3, 2, None), rec
    held, rec = W.decide("auto", "What did we talk about on 8 May?", trie, ANCHOR)
    assert held == {3, 4} and rec["label"] == "8 May 2023", rec
    held, rec = W.decide("auto", "and on the 25th of May?", trie, ANCHOR)
    assert held == {0, 1, 2} and rec["rows_in"] == 2, rec
    held, rec = W.decide("auto", "and between 3 and 10 May?", trie, ANCHOR)
    assert held == {3, 4} and rec["label"] == "3 to 10 May 2023", rec
    held, rec = W.decide("auto", "What came up since 9 May?", trie, ANCHOR)
    assert held == {0, 1, 2} and rec["label"] == "since 9 May 2023", rec
    assert (rec["end"], rec["rows_in"]) == (None, 2), rec
    held, rec = W.decide("auto", "What was planned until 9 May?", trie, ANCHOR)
    assert held == {3, 4} and rec["label"] == "until 9 May 2023", rec
    assert W.decide("auto", "What must I pay before 10 January?", trie,
                    ANCHOR) == (None, None), "said of the January to come"
    here = SimpleNamespace(texts=["a", "b"], alive=[True, True],
                           sources=[None, None],
                           timestamps=[day(2026, 3, 2)[0], day(2026, 6, 2)[0]])
    held, rec = W.decide("auto", "What did we decide until April?", here, ANCHOR)
    assert held == {1} and rec["label"] == "until 30 April 2026", rec
    assert W.decide("auto", "What must I pay until April?", here,
                    ANCHOR) == (None, None), "said of the April to come"
    assert W.decide("auto", "What must I pay before 10 January?", here,
                    datetime(2027, 1, 2).timestamp()) == (None, None), (
        "said of this January before anything else was, that year")
    held, rec = W.decide("auto", "What about 9 May 2023?", trie, ANCHOR)
    assert held is None and rec["note"] == W.EMPTY and rec["rows_in"] == 0, rec
    assert rec["label"] == "9 May 2023", rec
    held, rec = W.decide("auto", "What did we talk about yesterday?", trie, ANCHOR)
    assert held is None and rec["note"] == W.EMPTY, rec
    assert W.decide("auto", "Anything else?", trie, ANCHOR) == (None, None)
    assert W.decide("off", "What did we talk about on 8 May 2023?", trie, ANCHOR) == (None, None)
    held, rec = W.decide("off", "Anything else?", trie, ANCHOR,
                         pinned="25 May 2023")
    assert held == {0, 1, 2} and rec["mode"] == W.PINNED, rec
    trie.alive[3] = False
    held, rec = W.decide("auto", "on 8 May 2023", trie, ANCHOR)
    assert held == {4}, held
    trie.alive[3] = True
    # rows 3 and 4 are outside 8 May; the vector is closer to row 4
    trie.embeddings = np.eye(len(trie.texts), dtype=np.float32)
    vec = np.array([0, 0, 0, .5, .9, 1, 1], dtype=np.float32)
    line, many = "What about the tent on 8 May 2023?", W.NEAREST
    held, near = W.decide("auto", line, trie, ANCHOR, vector=vec)
    assert held == set() and near["rows_near"] == 2, (held, near)
    held, near = W.decide("auto", "What did we talk about on 8 May 2023?",
                          trie, ANCHOR, vector=vec)
    assert held == {3, 4} and near["rows_near"] == 0, (held, near)
    noon = datetime(2023, 5, 8, 12).timestamp()
    for asked, n in (("What is on today?", 2), ("What did I say today?", 0),
                     ("What happened this month?", 0),
                     ("What did I work on today?", 0),
                     ("What kept me busy today?", 0),
                     ("When do I work today?", 2)):
        held, near = W.decide("auto", asked, trie, noon, vector=vec)
        assert near["rows_near"] == n, (asked, held, near)
    # the time's own rows, 27 words with the undated one, come first in
    # the block, and rows from outside get a quarter of it in any case
    assert [trie.n_words[i] for i in (0, 1, 2, 6, 3, 4)] == [7, 6, 6, 8, 6, 5]
    for budget, want in ((38, set()), (32, {3}), (20, {3}), (12, {3, 4})):
        held, _ = W.decide("auto", line, trie, ANCHOR, vector=vec,
                           budget=budget)
        assert held == want, (budget, held)
    held, near = W.decide("auto", line, trie, ANCHOR, vector=vec,
                          hidden={0, 1, 2, 6})
    assert held is None and near["note"] == W.IN_VIEW, (held, near)
    assert (near["rows_in"], near["rows_out"]) == (3, 0), near
    assert W.lines(near) == ["time window (auto): not applied '8 May 2023', "
                             "its rows are all among the recent messages"]
    try:
        W.NEAREST = 1
        held, near = W.decide("auto", line, trie, ANCHOR, vector=vec)
        assert held == {3} and (near["rows_out"], near["rows_near"]) == (1, 1), near
        assert W.lines(near) == ["time window (auto): 8 May 2023, 3 conversation "
                                 "rows in, 1 held out, the 1 closest from outside "
                                 "kept"], W.lines(near)
        both = "Do I bring the good tent to the support group on 8 May 2023?"
        held, _ = W.decide("auto", both, trie, ANCHOR, vector=vec)
        assert held == {3}, held
        held, _ = W.decide("auto", both, trie, ANCHOR, vector=vec, hidden={4})
        assert held == {3, 4}, ("the words of a hidden row let others in", held)
        held, _ = W.decide("auto", "Is the camping trip with the tent on 8 May 2023?",
                           trie, ANCHOR, vector=vec, hidden={4})
        assert held == {4}, ("a hidden row took the place of one the turn can read", held)
        for asked in ("Who went to the support group on 8 May 2023?",
                      "What did we talk about on 8 May 2023?"):
            held, near = W.decide("auto", asked, trie, ANCHOR, vector=vec)
            assert held == {3, 4} and near["rows_near"] == 0, (asked, held, near)
        held, near = W.decide("auto", "Who has the saxophone on 8 May 2023?",
                              trie, ANCHOR, vector=vec)
        assert near["rows_near"] == 1, ("a word found nowhere", held, near)
        held, near = W.decide("auto", line, trie, ANCHOR, vector=vec,
                              pinned="8 May 2023")
        assert held == {3, 4} and near["rows_near"] == 0, (held, near)
    finally:
        W.NEAREST = many
    trie.alive[3] = False
    c = W.census()
    assert tuple(c) == W.CENSUS_KEYS
    for r in (rec, None, {**rec, "note": W.EMPTY}, {**rec, "mode": W.PINNED}):
        W.count(c, r)
    assert c == {"asked": 4, "windowed": 1, "pinned": 1, "plain": 1, "empty": 1}, c
    text = W.census_lines(c)[0]
    assert text.startswith("time census: 4 turns looked at, 1 windowed by the rule, "
                           "1 pinned by hand, 1 naming no time, 1 with no rows to search"), text
    assert W.lines(rec) == ["time window (auto): 8 May 2023, 3 conversation rows in, "
                            "1 held out"], W.lines(rec)
    assert W.lines({**rec, "note": W.EMPTY}) == [
        "time window (auto): not applied '8 May 2023', no conversation rows in that window"]
    assert W.lines(None) == []
    print("B. rows: a day window holds out the other days' conversation rows "
          "and never a file row or an undated row, a year is taken from the "
          "conversation, an empty time is reported and not applied, the mode "
          "and a pinned window are honored, the closest rows from outside "
          "stay in only when the question's words are found better there and "
          "only in the room left for them, a time still in view holds "
          "nothing out, and the record and census print as promised")


BGE_MODEL = "BAAI/bge-small-en-v1.5"
MAY8 = datetime(2023, 5, 8, 13, 56).timestamp()
MAY25 = datetime(2023, 5, 25, 13, 14).timestamp()
DAY_ONE = [
    ("Caroline: I went to the LGBTQ support group for the first time.",
     "Melanie: That sounds like the group helped you feel accepted."),
    ("Caroline: I want to study counseling and work in mental health.",
     "Melanie: Counseling suits your empathy and your patience."),
    ("Caroline: The transgender stories at the group were inspiring.",
     "Melanie: Hearing those stories takes real courage."),
]
DAY_TWO = [
    ("Caroline: The camping trip to the lake is booked for July.",
     "Melanie: Bring the good tent and the camp stove."),
    ("Caroline: The kayak rental at the lake costs forty dollars.",
     "Melanie: Forty dollars for a kayak day is fair."),
    ("Caroline: We should pack the bear canister for the lake.",
     "Melanie: The bear canister goes in the tent vestibule."),
]
DOC_NAME = "orchard.txt"
DOC_TEXT = ("The orchard holds forty apple trees and twelve pear trees on "
            "the south slope. Apple trees are pruned in late winter before "
            "the buds swell. Pear trees tolerate wetter ground than apple "
            "trees do. The orchard's drip line runs from the pond pump.")
UNDATED = "Which tent did Melanie recommend?"
DATED = "Summarize what Caroline and Melanie talked about on 8 May 2023."
ASKED = "Which tent did Melanie recommend on 8 May 2023?"


class _FakeRunner:
    kind = "fake"

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.alias = "fake"
        self.cfg = {"alias": "fake", "hf_id": "test/fake", "path": "-"}
        self.max_input_len = 4096
        self.last_prompt_tokens = None
        self.last_engine_stats = None
        self.prompts = []

    def input_budget(self, max_new_tokens=None):
        return self.max_input_len

    def stream_chat(self, messages, **overrides):
        self.prompts.append(json.loads(json.dumps(messages)))
        yield "Noted, and here is what I make of it."


def chat_session(root, tok, mdl, device, flags):
    from salt.chat import cli
    # a budget that spans the whole session, so what a window holds out
    # is the only reason a row is missing from the block
    args = cli.build_parser().parse_args(
        ["--device", device, "--sync-ingest", "--budget-pct", "0.9", *flags])
    trie = SessionTrie("when_flag", cache_dir=root, model_name=BGE_MODEL,
                       budget_pct_default=args.budget_pct)
    for pairs, t0 in ((DAY_ONE, MAY8), (DAY_TWO, MAY25)):
        for i, (user, assistant) in enumerate(pairs):
            trie.add_turn(user, "user", tokenizer=tok, model=mdl, device=device,
                          save=False, filed_at=t0 + 60 * i)
            trie.add_turn(assistant, "assistant", tokenizer=tok, model=mdl,
                          device=device, save=False, filed_at=t0 + 60 * i + 30)
    trie.add_turn(DOC_TEXT, "user", tokenizer=tok, model=mdl, device=device,
                  source=DOC_NAME, save=False)
    return cli.ChatState(args, tok, mdl, _FakeRunner(tok), trie)


def turn(state, line):
    from salt.chat import cli
    with redirect_stdout(io.StringIO()):
        cli.chat_turn(state, line)
    stats = {k: v for k, v in (state.last_stats or {}).items()
             if not any(t in k for t in ("time", "elapsed", "seconds"))}
    return state.runner.prompts[-1], stats


def block_of(prompt):
    return prompt[-1]["content"]


def ledger_keys(state):
    from salt.chat import cli
    return set(cli.build_stats(state)["kv"]["last_event"] or {})


def stats_text(state):
    from salt.chat import cli
    buf = io.StringIO()
    with redirect_stdout(buf):
        cli.print_stats(state)
    return buf.getvalue().splitlines()


def check_flag(tmp, tok, mdl, device):
    from salt.chat import cli
    off = chat_session(tmp / "c_off", tok, mdl, device, ["--when", "off"])
    on = chat_session(tmp / "c_on", tok, mdl, device, ["--when", "auto"])
    p_off, s_off = turn(off, UNDATED)
    p_on, s_on = turn(on, UNDATED)
    assert p_off == p_on and s_off == s_on
    assert on.last_when is None and off.last_when is None
    assert not any(k.startswith("when_") for k in ledger_keys(on))
    p_off, s_off = turn(off, DATED)
    assert off.last_when is None
    assert "tent" in block_of(p_off) and "support group" in block_of(p_off), (
        "under off the block should span both days")
    n_before = on.trie.n_sentences
    p_on, s_on = turn(on, DATED)
    rec = on.last_when
    assert rec is not None and tuple(rec) == W.RECORD_KEYS, rec
    assert (rec["mode"], rec["label"], rec["note"]) == ("auto", "8 May 2023", None), rec
    # day two's six rows plus whatever the session's own earlier turns
    # filed, all of it outside 8 May 2023
    assert rec["rows_in"] == 6 and rec["rows_out"] == 6 + (n_before - 16), rec
    block = block_of(p_on)
    assert "support group" in block and "counseling" in block, block
    assert "tent" not in block and "kayak" not in block and "bear" not in block, block
    assert "orchard" in block, "the file's rows were held out"
    assert s_on["excluded_sent"] >= 6, s_on
    assert ledger_keys(on) >= {"when_label", "when_rows_out"}, ledger_keys(on)
    many = W.NEAREST
    try:
        W.NEAREST = 1
        p_on, _ = turn(on, ASKED)
    finally:
        W.NEAREST = many
    rec, block = on.last_when, block_of(p_on)
    assert rec["rows_near"] == 1 and rec["rows_out"] > 6, rec
    assert "good tent" in block and "support group" in block, block
    assert "kayak" not in block and "bear" not in block, block
    p_empty, s_empty = turn(on, "What did they talk about on 9 May 2023?")
    assert on.last_when["note"] == W.EMPTY and on.last_when["label"] == "9 May 2023"
    p_same, _ = turn(off, "What did they talk about on 9 May 2023?")
    assert block_of(p_empty) == block_of(p_same), "an empty window changed the block"
    assert not any(k.startswith("when_") for k in ledger_keys(on))
    assert cli.build_parser().parse_args([]).when == "auto"
    check_today(tmp, tok, mdl, device)
    print("C. flag: --when auto is byte-identical to off on an undated line, "
          "a summary of one day under auto holds the other day out and keeps "
          "the file, records the window and ledgers it, a question that names "
          "a day also reaches the closest row of the other, today finds what "
          "was said weeks earlier, a summary of today keeps to today while "
          "all of it is on the screen, a time with no rows selects as off and "
          "says so, and under off a dated line selects as before")


def check_today(tmp, tok, mdl, device):
    """A fact told weeks ago, thirty rows about other things, and a
    question that says today, asked on a day with rows of its own."""
    from salt.chat import cli
    args = cli.build_parser().parse_args(["--device", device, "--sync-ingest"])
    trie = SessionTrie("when_today", cache_dir=tmp / "today",
                       model_name=BGE_MODEL, budget_pct_default=args.budget_pct)
    old = (ASK - timedelta(days=30)).timestamp()
    told = ["I take 5 mg of amlodipine for my blood pressure every morning."] + [
        f"The {w} meeting moved to room {n} on the second floor again."
        for n, w in enumerate(("budget", "design", "hiring", "review", "sales",
                               "safety", "travel", "press", "legal", "audit") * 3)]
    for i, text in enumerate(told):
        trie.add_turn(text, "user", tokenizer=tok, model=mdl, device=device,
                      save=False, filed_at=old + 60 * i)
    trie.add_turn("I slept badly, so let us keep things light this morning.",
                  "user", tokenizer=tok, model=mdl, device=device, save=False,
                  filed_at=ANCHOR - 3600)
    st = cli.ChatState(args, tok, mdl, _FakeRunner(tok), trie)
    with redirect_stdout(io.StringIO()):
        cli.chat_turn(st, "Which tablet do I need to take today?", filed_at=ANCHOR)
    rec = st.last_when
    assert rec["label"] == "10 September 2026" and rec["rows_in"] == 1, rec
    assert 1 < rec["rows_near"] < W.NEAREST, "more rows than the block has room for"
    assert rec["rows_out"] == len(told) - rec["rows_near"], rec
    assert "5 mg of amlodipine" in block_of(st.runner.prompts[-1])
    # all of today is still on the screen, and the older rows are not today
    st.tail = [{"role": "user", "content": trie.texts[len(told)]},
               st.tail[1]] + st.tail
    with redirect_stdout(io.StringIO()):
        cli.chat_turn(st, "Summarize what I told you today.", filed_at=ANCHOR)
    assert st.last_when["rows_out"] == len(told), st.last_when
    block = block_of(st.runner.prompts[-1])
    assert "slept badly" in block and "meeting moved" not in block, block


def check_command_census(tmp, tok, mdl, device):
    from salt.chat import cli
    st = chat_session(tmp / "d", tok, mdl, device, ["--when", "off"])
    assert cli.when_command(st, []) == "time window: off"
    assert cli.build_stats(st)["when_census"] is None
    for words in (["nonsense", "words"], ["99999999", "days", "ago"],
                  ["99999", "months", "ago"], ["December", "9999"]):
        assert cli.when_command(st, words).startswith("Could not read a time")
        assert st.when_pinned is None, words
    assert cli.when_command(st, ["25", "May", "2023"]) == (
        "time window: pinned, 25 May 2023 until the next /when")
    assert cli.when_command(st, []) == "time window: pinned, 25 May 2023"
    p, _ = turn(st, UNDATED)
    assert st.last_when["mode"] == W.PINNED and st.last_when["rows_out"] == 6
    assert "tent" in block_of(p) and "support group" not in block_of(p), block_of(p)
    assert cli.when_command(st, ["auto"]) == "time window: auto"
    assert st.when_pinned is None
    turn(st, UNDATED)
    assert st.last_when is None
    turn(st, DATED)
    turn(st, "and on 9 May 2023?")
    c = st.when_stats
    assert tuple(c) == W.CENSUS_KEYS and c == {"asked": 4, "windowed": 1,
                                               "pinned": 1, "plain": 1,
                                               "empty": 1}, c
    assert cli.build_stats(st)["when_census"] == c
    n_before = sum(st.trie.alive)
    turn(st, DATED)
    text = stats_text(st)
    held = st.last_when["rows_out"]
    assert held == 6 + (n_before - 16), (held, n_before)
    assert any(ln.startswith(f"time window (auto): 8 May 2023, 6 conversation rows "
                             f"in, {held} held out") for ln in text), text
    assert any(ln.startswith("time census: 5 turns looked at, 2 windowed by the rule, "
                             "1 pinned by hand, 1 naming no time, 1 with no rows")
               for ln in text), text
    seen = n_before - 16
    assert (f"tail exclusion: on - {seen} tail-resident sentences left "
            f"out last turn") in text, text
    assert cli.when_command(st, ["off"]) == "time window: off"
    turn(st, DATED)
    assert st.last_when is None and st.when_stats["asked"] == 5
    assert cli.build_stats(st)["when_census"] == st.when_stats
    assert "/when" in cli.COMMANDS and "/when" in cli.HELP
    for words, label in ((["2023"], "in 2023 (2023)"), (["May"], "in May ("),
                         (["2022", "to", "2023"], "in 2022 to 2023 (")):
        assert cli.when_command(st, words).startswith(
            f"time window: pinned, {label}"), words
    now = datetime.now()
    assert cli.when_command(st, ["today"]) == (
        f"time window: pinned, today ({now.day} {now:%B %Y}) until the next "
        f"/when")
    for at, label in ((MAY8, "8 May 2023"), (MAY25, "25 May 2023")):
        with redirect_stdout(io.StringIO()):
            cli.chat_turn(st, UNDATED, filed_at=at + 3600)
        assert st.last_when["label"] == label, st.last_when
    print("D. command and census: /when shows, sets and pins, a pinned window "
          "holds out under off and clears on a mode, a pinned today is the "
          "day of each turn, a year alone is read and an unreadable time "
          "refused, the census counts "
          "what was looked at, and /stats prints the window and the census "
          "and counts the rows of the recent messages apart")


def said_of(prompt):
    """What the labels of a block say about when: {turn: words}."""
    return {int(t): when for t, when in re.findall(
        r"^\[from the earlier conversation — turn (\d+), \w+, (.*)\]$",
        block_of(prompt), re.M)}


def opening_of(prompt):
    return block_of(prompt).split("\n---\n")[1].splitlines()[0]


def check_own_time(tmp, tok, mdl, device):
    from salt.chat import cli
    st = chat_session(tmp / "e", tok, mdl, device, [])
    path = tmp / "turns.json"
    path.write_text(json.dumps([
        {"question": UNDATED, "timestamp": "2023-05-25T15:20"},
        {"question": DATED, "timestamp": "2023-05-26T00:30"},
        {"question": ASKED, "timestamp": "2023-05-26T09:00"}]))
    many = W.NEAREST
    try:
        W.NEAREST = 1
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            cli.run_turns(st, cli.load_turns(str(path)))
    finally:
        W.NEAREST = many
    first, day_one, near = prompts = st.runner.prompts
    said = said_of(first)
    assert {said[t] for t in said if t < 6} == {"8 May 2023"}, said
    assert {said[t] for t in said if t >= 6} == {"2h ago"}, said
    assert opening_of(first) == "Today is Thursday 25 May 2023.", first[-1]
    assert opening_of(day_one) == (
        "Today is Friday 26 May 2023. Only messages of this time were "
        "searched: 8 May 2023."), opening_of(day_one)
    assert opening_of(near) == (
        "Today is Friday 26 May 2023. Messages of this time were searched "
        "first: 8 May 2023. Others are the closest from outside it."), (
        opening_of(near))
    # past midnight a row of the evening before is one of another day
    assert cli.format_said(MAY25, MAY25 + 11 * 3600) == "25 May 2023"
    # milliseconds are no time: a row stored with them keeps an age and an
    # item that carries them is refused
    assert cli.format_said(MAY25 * 1000, MAY25) == "just now"
    try:
        cli._turn_ts({"timestamp": MAY25 * 1000}, 1)
    except ValueError as exc:
        assert "epoch seconds" in str(exc), exc
    else:
        raise AssertionError("a timestamp in milliseconds was taken")
    # a new day changes the block alone: the rest keeps its bytes
    for one, two in zip(prompts, prompts[1:]):
        assert one[0] == two[0] and two[1:len(one) - 1] == one[1:-1]
    assert "Today is" not in json.dumps([p[:-1] for p in prompts])
    print("E. own time: a scripted item with a timestamp counts the age of "
          "every row from that time, a row of another day carries its date, "
          "and the block opens with the day and the time that was searched")


def check_days():
    named = {
        "What is on 26 November?": {"26 November": (None, 11, 26)},
        "And on November 26, 2025?": {"26 November": (2025, 11, 26)},
        "What is on tomorrow?": {"tomorrow": (2026, 9, 11)},
        "and the day after tomorrow": {"day after tomorrow": (2026, 9, 12)},
        "What came yesterday and today?": {"yesterday": (2026, 9, 9),
                                           "today": (2026, 9, 10)},
        "Will it rain in 21 days?": {"in 21 days": (2026, 10, 1)},
        "What broke two days ago?": {"two days ago": (2026, 9, 8)},
        "What is on Monday?": {"a Monday": (2026, 9, 14)},
        "What did I do last Monday?": {"a Monday": (2026, 9, 7)},
        "Who comes next Thursday?": {"a Thursday": (2026, 9, 17)},
        "Which end on 9999-12-31?": {"31 December": (9999, 12, 31)},
        "Which began on 0001-01-01?": {"1 January": (1, 1, 1)},
        "on 29 February": {"29 February": (None, 2, 29)}}
    for line, want in named.items():
        found, alone = W.days(line, ANCHOR)
        assert {words: tuple(day) for words, *day in found} == want and (
            alone), (line, found)
    assert {day for *_, day in W.days("on Thursday", ANCHOR)[0]} == {3, 10, 17}
    for line, first, last, n in (
            ("this week", (2026, 9, 7), (2026, 9, 13), 7),
            ("next weekend", (2026, 9, 19), (2026, 9, 20), 2),
            ("from 28 September to 2 October", (None, 9, 28), (None, 10, 2),
             5), ("since 3 September", (None, 9, 3), (None, 9, 10), 8),
            ("What was sold in February 2024?", (2024, 2, 1),
                  (2024, 2, 29), 29), ("in August", (None, 8, 1),
                                       (None, 8, 31), 31)):
        found, alone = W.days(line, ANCHOR)
        found = sorted(tuple(day) for _, *day in found)
        assert (found[0], found[-1], len(found), alone) == (
            first, last, n, True), found
    # a day that something else is told from is not what is asked about
    for line in ("What did we say before 3 May?", "What is due by tomorrow?",
                 "And until the day before yesterday?", "since 3 May",
                 "What was sold from 3 May to 17 August?"):
        found, alone = W.days(line, ANCHOR)
        assert found and not alone, (line, found)
    for line in ("What did we do this year?", "in 2025", "he sat in the sun",
                 "What broke 999999 days ago?", "in 80000 days",
                 "Which end in December 9999?",
                 "What is new?", "", None):
        assert W.days(line, ANCHOR) == ([], False), line
    print("A. days: a line names the days gone by and to come, each with what "
          "to call it, and a time of up to a month is all its days")


def main():
    import shutil
    import tempfile
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="salt_when_"))
    try:
        check_parser()
        check_days()
        check_rows(tmp)
        from salt.engine.compressor import load_bge
        print(f"Loading BGE encoder {BGE_MODEL} on {args.device} ...")
        tok, mdl = load_bge(BGE_MODEL, args.device)
        check_flag(tmp, tok, mdl, args.device)
        check_command_census(tmp, tok, mdl, args.device)
        check_own_time(tmp, tok, mdl, args.device)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS")


if __name__ == "__main__":
    main()
