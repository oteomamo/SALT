# -*- coding: utf-8 -*-
"""Regression harness for chat-side text handling (salt/engine/chat_text.py).

Pure functions only - no encoder, runs in under a second. Asserts:

  1. clean_chat_text is identity modulo whitespace on the probes the
     eval cleaner is known to mangle: generics, JSX, markdown tables,
     shell pipelines, px values, bare "frame"/"thumb", angle-bracket
     comparisons, wiki-shaped braces and brackets.
  2. clean_text_for_embedding still mangles those probes exactly as
     before, pinning the eval path against accidental drift.
  3. A link stays as it was typed, one of 200 characters or more
     becomes <url> with the punctuation after it, or stays whole for
     the filter to drop when it says nothing else, and in a file the
     address of a Markdown link becomes <url> too. A link alone on its
     line joins the line before it. The encoder gets it without its
     https.
  4. is_protected_chat_unit protects table rows, pipelines, lines
     with a link and code-shaped lines, and nothing else. It and
     keep_chat_unit answer at once on long lines too. The latter keeps
     what was said: a number alone may be an answer, and a sentence that
     reads like a cross reference or a citation says something too.
  5. join_short_units puts a list number or a label with the unit after
     it, a value with what stands before it, a title with its sentence
     and a lone short unit with its heading. A date goes with what stands
     below it, or with what it closes in a text that ends on one. The
     lines of a list and a column of numbers share rows up to the word
     limit, a short sentence keeps its own, and nothing joins across a
     unit that stands by itself.
  6. is_when knows a line that is all a date or a time, at once on long
     lines too, and count_words counts scripts without spaces, and
     links by their length.
  7. keep_stops marks the full stop of a short form or an initial, so the
     sentence around it stays in one piece, and no stop that ends one.

Usage:
    python scripts/chat_textclean_regression.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if not __debug__:
    sys.exit("this harness is assert-based - run it without python -O")

from salt.engine.chat_text import (as_encoded, as_stored, clean_chat_text,
                                   count_words, is_protected_chat_unit,
                                   is_when, join_links,
                                   join_short_units, keep_chat_unit,
                                   keep_stops, resolve_chat_urls,
                                   without_small_talk)
from salt.engine.embedder import split_sentences
from salt.engine.sentence_filter import clean_text_for_embedding


def main():
    # group 1: chat cleaning never rewrites content
    probes = [
        "std::vector<std::string> parse(const Map<Key, Value>& in)",
        "HashMap<String, Vec<u8>>",
        "| Model | Score | Latency |",
        "cat access.log | grep ERROR | sort | uniq -c",
        "<ProviderContext value={cfg}>",
        "padding to 16px",
        "The frame rate dropped",
        "the thumb drive",
        "Compare A < B and B > C",
        "{{a, b}} is a set with two members",
        "[[wiki link]] syntax survives in chat",
        "if (a && b || c) { return; }",
        "SELECT * FROM users WHERE id = 3;",
        "template <typename T> struct Node",
        "const f = (x) => x * 2",
        "impl Display for Token",
        "x -> y -> z is a chain",
        "a 300px banner next to a 16px icon",
        "run `make -j8` and then `make install`",
        "The quick brown fox jumps over the lazy dog.",
    ]
    for p in probes:
        assert clean_chat_text(p) == p, (
            f"clean_chat_text rewrote content: {p!r} -> {clean_chat_text(p)!r}")
    assert clean_chat_text("a  b\t\tc") == "a b c"
    assert clean_chat_text("l1\n\n\n\n\nl2") == "l1\n\nl2"
    assert clean_chat_text("  padded  ") == "padded"
    print("clean_chat_text: identity modulo whitespace on "
          f"{len(probes)} probes")

    # group 2: the eval cleaner still mangles them the same way
    evalpin = {
        "Compare A < B and B > C": "Compare A C",
        "std::vector<std::string> parse(const Map<Key, Value>& in)":
            "std::vector parse(const Map& in)",
        "| Model | Score | Latency |": "Model Score Latency",
        "padding to 16px": "padding to",
        "The frame rate dropped": "The rate dropped",
        "the thumb drive": "the drive",
        "{{a, b}} is a set with two members": "is a set with two members",
        "[[wiki link]] syntax survives in chat":
            "wiki link syntax survives in chat",
    }
    for src, want in evalpin.items():
        got = clean_text_for_embedding(src)
        assert got == want, (
            f"eval cleaner drifted: {src!r} -> {got!r}, pinned {want!r}")
    print(f"clean_text_for_embedding: eval mangling pinned on "
          f"{len(evalpin)} probes")

    # group 3: URL resolution before any junk gate
    signed = "https://files.example/plan?key=" + "a1B2" * 50
    lines = ["The docs are at https://x.io/docs, read them first.",
             "Wiki: www.harbour.example/start", "https://x.io/README.md",
             "No links in this sentence at all."]
    out = resolve_chat_urls(
        [*lines, f"The export is at {signed}. Get it today.", signed])
    assert out == [
        *lines, "The export is at <url>. Get it today.", signed], out
    assert all(map(keep_chat_unit, out[:-1])) and not keep_chat_unit(signed)
    guide = "Read the [guide](https://x.io/a_b) at https://x.io/c now."
    assert resolve_chat_urls([guide]) == [guide]
    assert resolve_chat_urls([guide], file=True) == [
        "Read the [guide](<url>) at https://x.io/c now."]
    out = join_links([lines[2], "Two pages:", lines[2], "www.x.io/b",
                      lines[0], *[lines[2]] * 40])
    assert out[:2] == [lines[2], f"Two pages: {lines[2]} www.x.io/b"], out
    assert out[2].startswith(f"{lines[0]} {lines[2]}") and len(out) > 3 \
        and max(map(len, out)) < 400, out
    assert as_stored(f"{lines[1]}\n```\n{signed}\n```") == \
        f"{lines[1]}\n<url>"
    assert [as_encoded(s) for s in lines[:2]] == [
        "The docs are at x.io/docs, read them first.",
        "Wiki: harbour.example/start"]
    print("links: kept as typed and beside the line they belong to, one of "
          "200 characters or more is <url>")

    # group 4: the protection predicate stays narrow
    protected = [
        "| Model | Score | Latency |",
        "cat access.log | grep ERROR | sort | uniq -c",
        "See <url> for details.",
        "Wiki: https://x.io/start",
        "std::vector<std::string> parse(const Map<Key, Value>& in)",
        "HashMap<String, Vec<u8>>",
        "const f = (x) => x * 2",
        "fn main() { println!(); }",
        "def build(self, deep=True):",
        "<ProviderContext value={cfg}>",
    ]
    for t in protected:
        assert is_protected_chat_unit(t), f"not protected: {t!r}"
    unprotected = [
        "ok",
        "(2003)",
        "thumb 250px",
        "a | b",
        "<url>",
        "go with option B",
        "The quick brown fox jumps over the lazy dog.",
        "We agreed to ship the feature on Tuesday.",
        "Latency dropped by ten percent last week.",
        "Please summarize the meeting notes.",
        "That restaurant was far too loud.",
        "The deploy finished without errors.",
        "Rain is expected tomorrow afternoon.",
        "My favorite editor is configured already.",
        "She presented the roadmap to the team.",
        "This paragraph is ordinary prose.",
    ]
    for t in unprotected:
        assert not is_protected_chat_unit(t), f"over-protected: {t!r}"
    start = time.perf_counter()
    for t in ("<a" * 20000, "<" + "a" * 40000, "7" * 40000 + "x"):
        assert not keep_chat_unit(t), f"kept: {t[:20]!r}..."
    assert keep_chat_unit("References" + " " * 40000 + "x")
    assert time.perf_counter() - start < 2, "slow on a long line"
    print(f"is_protected_chat_unit: {len(protected)} protected, "
          f"{len(unprotected)} plain units untouched")

    # group 5: short units are put together, not dropped
    long = "Never leave the pot alone on the stove while it boils."
    code = "HashMap<String, Vec<u8>>"
    joined = {
        ("1.", long, "2.", "Salt"): [f"1. {long}", "2. Salt"],
        ("Note:", long, "Landlord:", "Anna Keller"):
            [f"Note: {long}", "Landlord: Anna Keller"],
        ("Meter:", "88213", "The total is:", "42"):
            ["Meter: 88213", "The total is: 42"],
        (long, "(2003)", "Sure!", "42"): [f"{long} (2003)", "Sure! 42"],
        ("# Rent", "740 euro", "# Phone", "0151 998877", "# Keys", "Marina",
         "Tom"): ["# Rent 740 euro", "# Phone 0151 998877", "# Keys",
                  "Marina", "Tom"],
        ("# Rent", "740 euro", long): ["# Rent", "740 euro", long],
        ("Keys", long, "14", "Heat", "Tea: 2", long, "small pots", long):
            [f"Keys {long}", "14", "Heat", "Tea: 2", long, "small pots",
             long],
        ("26.05.2026", long, "Friday, 29 May", "9:30", "Ben called."):
            [f"26.05.2026 {long}", "Friday, 29 May 9:30 Ben called."],
        ("Lunch", "12:00", long, "15:30"): ["Lunch 12:00", f"{long} 15:30"],
        ("**Tips:**", "1.", long, "2.", "**Lids**", "3.", "**Heat**", long,
         "**Oven**", "**Hob**"):
            [f"**Tips:** 1. {long}", "2. **Lids**", f"3. **Heat** {long}",
             "**Oven**", "**Hob**"],
        ("Rent:", code, "Tea", "---", "Rice"):
            ["Rent:", code, "Tea", "---", "Rice"],
    }
    def head(unit):
        return unit.startswith("#")

    for units, want in joined.items():
        got = join_short_units(
            units, lambda u: head(u) or is_protected_chat_unit(u), heads=head)
        assert got == want, f"{units} -> {got}"
    items = [f"- item {i} of nine" for i in range(9)]
    got = join_short_units(["Hello!"] + items, is_protected_chat_unit,
                           max_words=12)
    assert got == ["Hello!"] + [" ".join(items[i:i + 2])
                                for i in range(0, 9, 2)], got
    got = join_short_units(["Depth"] + [str(i) for i in range(100, 195)],
                           is_protected_chat_unit)
    assert [len(r.split()) for r in got] == [30, 30, 30, 6], got
    picture = "data:image/png;base64," + "iVBOR" * 60
    assert join_short_units(["Logo:", picture], is_protected_chat_unit) == [
        "Logo:", picture]
    for t in ("Door code: 4471", "2. Salt", "Marina", code, "42", "1.",
              "(2003)", "10/12/2025", "$1,500", "+355 69 123 4567",
              "1200 1350 1400", "[10:30]", "٤٢", long,
              "For more information call Ana on 0151 998877.",
              "Google (2019 - 2023), engineer", "17.5 for the big room",
              "https://example.com/a",
              "(The spare key is under the mat by the back door.)"):
        assert keep_chat_unit(t), f"dropped: {t!r}"
    for t in ("?!", "---", "```python", picture):
        assert not keep_chat_unit(t), f"kept: {t!r}"
    assert without_small_talk(["Great question!", "Rent: 740!", long]) == [
        "Rent: 740!", long]
    assert without_small_talk(["Paris!"]) == ["Paris!"]
    assert without_small_talk([long, "Enjoy your trip!"]) == [long]
    asks = ["Who wrote Hamlet?", "Never use bleach!", long, "Sure is sure!",
            "Wear gloves!"]
    assert without_small_talk(asks) == asks, "a question or a warning was lost"
    assert join_short_units(["The total is:", "```", "1,234.50", "```", long],
                            is_protected_chat_unit)[0] == (
        "The total is: 1,234.50"), "a value left the label over its code block"
    print(f"join_short_units: {len(joined)} shapes joined as they should "
          "be, list rows stop at the word limit, a number alone stays, "
          "fences and pictures drop")

    # group 6: dates, and words without spaces
    for t in ("26.05.2026", "Friday, 26 May", "[10:30]", "2026-05-26 10:30",
              "Sat 3rd of October 2026, 9:15 pm", "14:00 - 15:30"):
        assert is_when(t), f"no date: {t!r}"
    for t in ("740", "2026", "26 May, dentist", "3.10", "Mayor", "Room 10",
              "10:30 Ben", ""):
        assert not is_when(t), f"a date: {t!r}"
    start = time.perf_counter()
    for t in ("1 " * 15000, "at the " * 5000, "10:30 " * 5000 + "x",
              "-" * 30000):
        is_when(t)
    assert time.perf_counter() - start < 2, "is_when is slow on a long line"
    assert count_words(long) == len(long.split()) == 11
    assert count_words("港口图书馆于九十年代开放") == 1 + 12 * 5 // 8
    assert count_words("Wiki: https://x.io/a/b") == 2 + 16 // 3
    print("is_when: dates and times on lines of their own; count_words: "
          "words, signs where there are no spaces, and the length of links")

    # group 7: full stops that end no sentence
    lines = {
        "I need it by 5 p.m. on Friday.|Ask Dr. K. Lindqvist, e.g. by mail.",
        "Meet J. R. Smith at No. 5 Baker St. at 9 a.m. tomorrow.",
        "The Ph.D. thesis is due.|Rent is 1,200 EUR incl. heating.",
        "It starts at 5 p.m.|Bring water.|So did I.|Then no.|I like tea.",
        "i got a dog.|he is old.|my flat is no. 7.|call me",
        "I run a 10K.|My bag is the 40L.|It fits at 5p.m. too.",
    }
    for line in lines:
        whole = line.replace("|", " ")
        got = [s for s, _, _ in split_sentences(keep_stops(whole),
                                                len(whole) + 1)]
        assert got == line.split("|"), got
    start = time.perf_counter()
    for t in ("a. " * 10000, "A. " * 10000, "p.m. a" * 5000, "A" * 30000):
        keep_stops(t)
    assert time.perf_counter() - start < 2, "keep_stops is slow on a long line"
    print(f"keep_stops: {len(lines)} lines cut where their sentences end and "
          f"not at a short form or an initial")

    print("PASS")


if __name__ == "__main__":
    main()
