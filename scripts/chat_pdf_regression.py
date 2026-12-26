# -*- coding: utf-8 -*-
"""Regression harness for PDF ingestion (salt/chat/pdfio.py + the filter).

Asserts, against both synthetic snippets and the staged SALT.pdf, that the
following invariants hold:

  reflow    paragraphs held across float interruptions (captions, tables,
            footnotes) and resumed below, incl. hyphen re-joins and pypdf's
            glued interior table labels; footnotes isolated as units
  classify  lone operator glyphs and pseudocode steps are not headings;
            ALL-CAPS assignments are not headings; C.1 appendix headings
            recognized; (a)/(b) panel labels keep markers; an isolated
            numeric prose line does not sever its paragraph; Algorithm
            floats group caption-first like tables
  filter    chat-mode ingest keeps headings/equations/table units (keep
            predicate), keeps URL sentences with <url>, length-gates the
            citation-start and decimal-for junk patterns; the eval-mode
            call signature (no keep/lenient/strip_urls) keeps the default
            drop behavior
  math      Σ/∪ restored from pypdf look-alikes inside equations, spaced
            decimals don't split sentences, (N) equation tags reattach,
            dangling "=" units absorb their severed right-hand side
  refs      structural/appendix headings exit the references zone even
            when followed by citation-scented text; citation-title lines
            keep it latched; references never leak
  lines     short lines are kept: the lines of a list get a row each, with
            or without bullets, a value stays with its heading or label, a
            name and its details and an entry of an address book stay one
            row, an entry stays with its date; a line the file says twice
            is not lost; a list stays below its introduction; wrapped
            prose and small Markdown tables are not cut up, a long one is
            by its rows; a picture still drops. No rule written for papers
            acts on it: the number of an item, one on its own, what follows
            "References" and "15 end users" stay, and a very long line
            changes nothing for the others
  pages     a web page, or a piece of one, is read without its tags,
            scripts and comments: a row of a table is a line, a link
            keeps its words, and a text file keeps every sign
  codings   a text file or a web page is read in the coding it was saved
            in, a note says where that is a guess and how much could not be
            read, and a file without text is refused
  typed     /doc, salt@ and attach@ find a file under its name as it is, in
            quotes and with its spaces escaped, also with two spaces or a
            quote in it, and a line is printed before a long one is indexed
  time      a line of any length and a file of any number of lines take
            time by their length: values with no space between them, long
            runs of dots, dashes, spaces or digits, a paragraph and a
            table of thousands of lines
  damaged   a PDF that keeps the library busy for good is given up with a
            sentence that says so, a page that does or cannot be read is
            left out and named, and nothing is left running, also when
            the program that asked is stopped; a page with a drawing of
            two million parts is not taken for a damaged one, and half a
            character, as some fonts name it, is left out

CPU-only (no models); the trie-level path is covered by
scripts/chat_theme_regression.py. SALT.pdf checks run twice: pypdf line
extraction is nondeterministic and the assertions must hold on every
variant.
"""

import contextlib
import io
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from salt.chat import cli, pdfio
from salt.chat.pdfio import (ExtractionError, PaperText,
                             _restore_math_glyphs, clean_pdf_pages,
                             is_protected_unit, keep_rule, read_document,
                             split_document_sentences)
from salt.engine.sentence_filter import filter_texts
from salt.mcp.text import page_text

REPO = Path(__file__).resolve().parents[1]
PDF = REPO / "salt" / "files" / "SALT.pdf"

# its table of contents ends early, and pypdf 6.14.2 never stops reading it
LOOP = (b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n"
        b"startxref\n130\n%%EOF\nxref\n0 9\n000")


def dense_pdf():
    """One page with a sentence below a drawing of two million parts."""
    page = zlib.compress(b"h " * 2050000 + b"BT /F 12 Tf 40 700 Td (" + b"The "
                         b"boiler in the cellar was made in Leeds. " * 5
                         + b") Tj ET")
    parts = [b"<< /Type /Catalog /Pages 2 0 R >>",
             b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
             b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents "
             b"4 0 R /Resources << /Font << /F 5 0 R >> >> >>",
             b"<< /Length %d /Filter /FlateDecode >>\nstream\n%b\nendstream"
             % (len(page), page),
             b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, at = b"%PDF-1.4\n", []
    for i, part in enumerate(parts, 1):
        at.append(b"%010d 00000 n \n" % len(out))
        out += b"%d 0 obj\n%b\nendobj\n" % (i, part)
    return (b"%bxref\n0 6\n0000000000 65535 f \n%btrailer\n<< /Size 6 /Root 1 "
            b"0 R >>\nstartxref\n%d\n%%%%EOF\n"
            % (out, b"".join(at), len(out)))


# takes the place of pypdf: every line of the file is a page
STAND_IN = """
import os
import time


class Page:
    def __init__(self, line):
        self.line = line

    def extract_text(self):
        if self.line == "broken":
            raise ValueError("no such font")
        if self.line == "crash":
            os._exit(3)
        if self.line == "halves":
            return "Let \\ud835 be the weight of \\ud835\\udc65 in the sum."
        while self.line == "endless":
            try:
                time.sleep(0)
            except Exception:
                pass
        return self.line


class PdfReader:
    is_encrypted = False

    def __init__(self, path):
        with open(path + ".pid", "w") as f:
            f.write(str(os.getpid()))
        with open(path) as f:
            self.pages = [Page(line) for line in f.read().splitlines()]
        while self.pages[0].line == "damaged":
            pass
"""

n_checks = 0


def check(name, ok):
    global n_checks
    n_checks += 1
    if not ok:
        print(f"FAIL  {name}")
        sys.exit(1)
    print(f"ok    {name}")


def paper_units(text):
    return split_document_sentences(PaperText(text))


def synthetic_checks():
    units = paper_units(
        "Serving traffic is latency-bound and batch sizes stay small, while\n"
        "offline inference for scoring or distillation emphasizes high\n"
        "1Code at https://github.com/example/repo under Apache 2.0.\n"
        "throughput and low cost per token across the fleet.\n")
    check("footnote splice: host paragraph re-joined",
          any("high throughput and low cost" in u for u in units))
    check("footnote splice: footnote isolated",
          any("Code at" in u for u in units))

    units = paper_units(
        "The attention map at full context materializes as a\n"
        "4096 × 4096 × 32 tensor per layer, which\n"
        "exceeds device memory on commodity accelerators today.\n")
    check("isolated numeric line stays in its paragraph",
          any("4096" in u and "exceeds device memory" in u for u in units))

    units = paper_units(
        "Results are shown below.\n"
        "Table 3: Accuracy by method and budget on the dev set today.\n"
        "SALT 40.05 41.42 26.95 62.21 53.37 37.06 43.51\n"
        "EXIT 31.50 23.77 24.94 58.89 13.50 37.45 31.68\n"
        "Prose continues after the table normally.\n")
    check("adjacent numeric rows still group under their caption",
          any("Table 3" in u and "SALT 40.05" in u and "|" in u
              for u in units))

    units = paper_units(
        "5 Conclusion\nWe conclude the method works well across benchmarks.\n\n"
        "References\nAshish Vaswani and others. 2017. Attention is all you\n"
        "need. In Proceedings of NeurIPS, pages 5998-6008.\n\n"
        "C Accuracy\n"
        "All models are the arXiv-released checkpoints served with vLLM and\n"
        "we set temperature to zero for the entire evaluation run today.\n")
    joined = "\n".join(units)
    check("appendix after References survives despite citation hints",
          "arXiv-released checkpoints" in joined and "C Accuracy" in units)
    check("references never leak", "In Proceedings" not in joined)

    units = paper_units(
        "References\nJacob Devlin and others. 2019. BERT pre-training. In\n"
        "Proceedings of NAACL, pages 4171-4186.\n\n"
        "A Survey Of Compression Methods For Long Context\n"
        "Alec Radford and others. 2019. Language models. In Proceedings of\n"
        "ICML, pages 1-12.\n")
    check("citation-title 'A ...' heading keeps the refs zone latched",
          not any("Radford" in u for u in units))

    check("Σ restored from lone X in equations",
          _restore_math_glyphs("Uv(R) = X w∈Γ(v) cSF(w).")
          == "Uv(R) = Σ w∈Γ(v) cSF(w).")
    check("Σ restored from glued P before a bound",
          "Σe−1 k=s" in _restore_math_glyphs("a(si) j = aj Pe−1 k=s ak"))
    check("∪ restored from lone [ in equations",
          "∪ si∈D(v)" in _restore_math_glyphs("Γ(v) = [ si∈D(v) Ti"))
    check("no glyph restoration outside equations",
          _restore_math_glyphs("X marks the spot on the map.")
          == "X marks the spot on the map.")

    units = paper_units(
        "SALT reduces peak memory to 16. 70 GB at 32k tokens while EXIT\n"
        "needs 23. 70 GB.\n")
    check("spaced decimal does not split the sentence", len(units) == 1)

    signed = ["Договор подписал А. С. Петров в г. Казани при свидетелях.",
              "Он живёт на ул. Мира, д. 2, кв. 11 со своей семьёй.",
              "Le contrat a été signé par É. Dupont à la mairie de Lyon."]
    check("initials and the short forms of an address end no sentence",
          paper_units(" ".join(signed)) == signed)

    units = paper_units(
        "The uncovered mass is Uv(R) = X w∈Γ(v) cSF(w). (3) Thus, a branch\n"
        "can be represented compactly today.\n")
    check("(N) equation tag reattaches to its equation",
          any(u.rstrip().endswith("(3)") and "cSF" in u for u in units)
          and any(u.startswith("Thus, a branch") for u in units))

    sample = [
        "Short frag.",
        "Wang (2024) proposed a novel approach to context compression for "
        "long documents.",
        "We evaluate on LongBench (https://github.com/THUDM/LongBench) "
        "using the official splits.",
        "E = mc2", "3 Method",
        "A perfectly normal prose sentence that should survive every "
        "filter today.",
    ]
    old, *_ = filter_texts(sample, aggressive=True, remove_urls=True,
                           deduplicate=True)
    check("eval-mode filter call keeps the default drop behavior",
          old == ["A perfectly normal prose sentence that should survive "
                  "every filter today."])
    kept, *_ = filter_texts(sample, aggressive=True, remove_urls=True,
                            deduplicate=True, strip_urls=True, lenient=True,
                            keep=is_protected_unit)
    check("chat-mode filter keeps citation sentence, <url> sentence, "
          "equation, heading, short line",
          "Wang (2024) proposed a novel approach to context compression "
          "for long documents." in kept
          and "We evaluate on LongBench (<url>) using the official "
              "splits." in kept
          and {"E = mc2", "3 Method", "Short frag."} <= set(kept))
    dominated, _, n_url, _, _ = filter_texts(
        ["see https://a.io/x/y/z-long-path?token=abcdef0123456789 for the "
         "raw dump"], strip_urls=True)
    check("URL-dominated line still drops wholesale",
          not dominated and n_url == 1)


def stored(text):
    kept, *_ = filter_texts(split_document_sentences(text), aggressive=True,
                            remove_urls=True, deduplicate=False,
                            strip_urls=True, lenient=True,
                            keep=keep_rule(text))
    return kept


def line_checks():
    facts = ["Door code: 4471", "Wifi password: salt-and-pepper",
             "Bin day: Thursday", "Spare key: Marina, 2nd floor",
             "The boiler is reset with the button under the left cover.",
             "Rent: 740 euro"]
    check("a list without bullets gives every line a row",
          stored("\n".join(facts)) == facts)
    check("bullets and blank lines give the same rows",
          stored("\n".join(f"- {f}" for f in facts)) == facts
          and stored("\n\n".join(facts)) == facts)
    check("a value stays with its heading or its label",
          stored("# Rent\n\n740 euro\n\n# Meter\n\n88213\n\n"
                 "Alarm code:\n\n9920\n")
          == ["# Rent 740 euro", "# Meter 88213", "Alarm code: 9920"])
    check("a name and its details stay one row",
          stored("Dr Weiss\nDentist\nHafenstrasse 12\n60311 Frankfurt\n\n"
                 "Anna Keller\nPlumber\nMill Street 4\n")
          == ["Dr Weiss Dentist Hafenstrasse 12 60311 Frankfurt",
              "Anna Keller Plumber Mill Street 4"])

    people = [("Anna Weiss", "Dentist", "0151 998877", "Hafenstrasse 12"),
              ("Ben Osei", "Plumber, only after six", "0160 112233",
               "Mill Street 4"),
              ("Chloe Martin", "Piano teacher", "0171 445566", "Rosenweg 9")]
    for form in ("{0}\n{1}\nPhone {2}\n{3}",
                 "Name: {0}\nJob: {1}\nPhone: {2}\nStreet: {3}",
                 "{0}\n- {1}\n- Phone {2}\n- {3}",
                 "## {0}\n\n- {1}\n- Phone {2}\n- {3}"):
        for gap in ("\n\n", "\n"):
            rows = stored(gap.join(form.format(*p) for p in people))
            check("an entry of an address book is one row",
                  len(rows) == 3
                  and all(p[0] in r and p[2] in r and p[3] in r
                          for p, r in zip(people, rows)))
    names = ["Anna Weiss", "Ben Osei", "Chloe Martin", "Emma Rossi"]
    for below in (["1 May 2026", "2 June 2026", "13 July 2026", "5 May 2026"],
                  ["5 Rose Lane", "2 Mill Street", "8 Quay Road", "11 Dock Row"],
                  ["17 Euro", "22 Euro", "9 Euro", "120 Euro"]):
        for gap in ("\n\n", "\n"):
            check("a date, a street or an amount belongs to the name above it",
                  stored(gap.join(map("\n".join, zip(names, below))))
                  == list(map(" ".join, zip(names, below))))
    check("settings are not taken for entries",
          len(stored("Door code: 4471\nWifi: harbour\nAlarm: 0815\n"
                     "Gate: north\nLamp: blue\nBin day: 3\n")) == 6)
    check("a phone list has a row for each name",
          stored("\n".join(f"{p[0]} {p[2]}" for p in people) + "\n")
          == [f"{p[0]} {p[2]}" for p in people])
    long_table = ("| Name | Job | Phone |\n|---|---|---|\n" + "".join(
        f"| {p[0]} {i} | {p[1]} | {p[2]} |\n"
        for i in range(8) for p in people))
    rows = stored(long_table)
    check("a long table gives every person a row",
          len(rows) > 24 and any("Ben Osei 3 " in r and "0160" in r
                                 and "Anna" not in r for r in rows))
    duty = "| Hour | Room | Who |\n|---|---|---|\n" + "".join(
        f"| {h}:00 | Hall {h % 3} | {people[h % 3][0]} |\n"
        for h in range(8, 20))
    rows = " ".join(stored(f"# Monday\n\n{duty}\n# Tuesday\n\n{duty}"))
    check("a row that stands in two tables is kept in both",
          rows.count("| 9:00 | Hall 0 | Anna Weiss |") == 2)

    lost = "Lost my wallet in the bus on the way back from the harbour."
    for gap in ("\n", "\n\n"):
        check("an entry stays with its date",
              stored(gap.join(["26.05.2026", lost, "Friday, 29 May",
                               "Ben called."]))
              == [f"26.05.2026 {lost}", "Friday, 29 May Ben called."])
    check("a line said twice stays where it belongs",
          stored("Monday\nRest\nTuesday\nRun 5 km\nWednesday\nRest\n")
          == ["Monday Rest", "Tuesday Run 5 km", "Wednesday Rest"]
          and stored("Quiz, answer key\n\n1. B\n2. A\n3. B\n4. A\n")
          == ["Quiz, answer key", "1. B", "2. A", "3. B", "4. A"])
    rules = ("You may bring these things into the hall\n- water bottles\n"
             "- small bags\nYou may not bring these things into the hall\n"
             "- glass of any kind\n- 2 kg of ice, or\n  anything wet\n")
    check("a list stays below its introduction",
          stored(rules) == ["You may bring these things into the hall",
                            "water bottles", "small bags",
                            "You may not bring these things into the hall",
                            "glass of any kind",
                            "- 2 kg of ice, or anything wet"])
    steps = ["1. Heat the oven to 180 degrees and butter a round tin.",
             "2) Cut the peeled apples into thin slices for the pie.",
             "Put them on the dough.",
             "5. Januar 2024 war der erste Tag nach den Ferien."]
    text = "\n".join(steps).replace("pie.\nPut", "pie. Put")
    check("an item keeps its number in a text file and loses it in a PDF",
          stored(text) == steps and stored(PaperText(text)) == [
              re.sub(r"^\d[.)] ", "", s) for s in steps])
    check("a picture stored as text leaves nothing behind",
          stored("# Notes\n\n![plan](data:image/png;base64,"
                 + "iVBOR" * 200 + f")\n\n{lost}\n") == ["# Notes", lost])

    prose = ("The harbour library opened in the spring of 1987 after two "
             "years of work. Its reading room looks over the fishing quay "
             "and seats forty people. The first librarian, Ines Moura, "
             "catalogued the maritime charts by hand. A Portuguese sailmaker "
             "dried them on the floor of his loft after the storm of 1994.")
    whole = stored(prose)
    check("wrapped prose is not cut up at any width",
          len(whole) == 4 and all(stored(textwrap.fill(prose, w)) == whole
                                  for w in range(46, 110)))
    check("lines that begin with small letters are read as wrapped prose",
          len(stored("the boat needs a new coat of paint\nbefore the "
                     "summer because the rain\ngot in under the deck\nlast "
                     "winter and the wood is\nsoft near the engine\nand the "
                     "bow\n")) == 1)
    link = "([guide](https://example.com/" + "long/" * 12 + "guide.md))"
    check("one long link among wrapped lines does not cut them up",
          len(stored(f"The reading guide of the library is kept in the\n"
                     f"{link}\nfolder, and the staff at the desk of the\n"
                     f"Harbour branch read it to every new volunteer.\n"))
          == 1)
    table = ("| Day | From | To |\n|-----|------|----|\n"
             "| Monday | 8 | 17 |\n| Tuesday | 8 | 12 |\n")
    check("a Markdown table keeps its rows under the header",
          stored(table) == [" ".join(table.split())])
    check("a number on its own stays in a text file and drops in a PDF",
          stored("4471\n") == ["4471"] and stored("[3]\n") == ["[3]"]
          and stored(PaperText("4471\n")) == [])

    notes = ["Marina Keller", "References",
             "Mr Abels at Harbour Systems, on request.",
             "Google (2019 - 2023), engineer",
             "15 end users try the new build on Monday.",
             "Set P a=4 and b≥2 before the pump starts.",
             "Close the valve first.", "(2) Then open the tap.",
             "For more information call Ana on 0151 998877."]
    text = "\n\n".join(notes).replace("first.\n\n(2)", "first. (2)")
    rows = stored(text)
    check("no rule for papers acts on a text file",
          " ".join(rows) == " ".join(notes) and notes[-1] in rows
          and notes[-2] in rows)
    check("each of them acts on a PDF",
          stored(PaperText(text)) == ["Marina Keller"])
    said = ["Ana: When does the ferry leave?", "Ben: At seven.",
            f"Ben: {prose}", "Ana: ok", "Ana: the door code is 4471"]
    check("a very long message does not run a chat export together",
          stored("\n".join(said)) == said[:2] + stored(said[2]) + said[3:])


def page_checks():
    page = ("<!DOCTYPE html>\n<html><head><title>Harbour pool</title><style>"
            "p > b {color: red}</style><script>if (a < b) { shut(); }</script>"
            "</head>\n<body><!-- old hours -->\n<table><tr><td>Adult</td>\n"
            "<td>4 euro</td></tr>\n<tr><td><p>Child</p></td>\n"
            "<td><p>2 euro</p></td></tr>\n<tr><td>Dog<td>free"
            "</table>\n<p>The pool opens at <b>seven</b> &amp; closes at nine."
            " The key is with Mr&nbsp;Abels, see <a href=\"https://pool.example"
            "/keys?id=4471\">the list</a> of keys.</p></body></html>\n")

    def read(name, text):
        path = Path(tmp) / name
        path.write_text(text, encoding="utf-8")
        return stored(read_document(path)[0])

    with tempfile.TemporaryDirectory() as tmp:
        check("a web page is read without its tags and scripts",
              read("pool.html", page) == [
                  "Harbour pool", "Adult | 4 euro", "Child | 2 euro",
                  "Dog | free",
                  "The pool opens at seven & closes at nine.",
                  "The key is with Mr\xa0Abels, see the list of keys."])
        check("so is a piece of one", read("NOTE.HTM", "<p>Door code: <b>4471"
                                           "</b></p>") == ["Door code: 4471"])
        check("a text file keeps what stands in angle brackets",
              read("page.txt", "Close it with </div> and never with </span> "
                   "here.") == ["Close it with </div> and never with </span> "
                                "here."])


def coding_checks():
    note = "The café opens at seven.\r\nMüller keeps the key, it costs 40 €."
    rows = note.split("\r\n")

    def read(name, raw):
        said = []
        (Path(tmp) / name).write_bytes(raw)
        try:
            text = read_document(Path(tmp) / name, said.append)[0]
        except ExtractionError as exc:
            return str(exc)
        return stored(text), said

    with tempfile.TemporaryDirectory() as tmp:
        check("UTF-8, UTF-16 and UTF-32 are read, with a mark or without",
              all(read("note.txt", note.encode(coding)) == (rows, [])
                  for coding in ("utf-8", "utf-8-sig", "utf-16", "utf-16-le",
                                 "utf-16-be", "utf-32")))
        got, said = read("note.txt", note.encode("cp1252"))
        check("so are the accents of older Windows programs, with a note",
              got == rows and len(said) == 1 and "not saved as UTF-8" in
              said[0] and "note.txt" in said[0])
        old = (("windows-1251", "cp1251", "Гавань открывается в семь."),
               ("ISO-8859-1", "cp1252", "The café’s key costs 40 €."),
               ("Shift_JIS", "cp932", "港は七時に開きます①"),
               ("x-sjis", "cp932", "鍵は受付にあります"),
               ("gb2312", "gb18030", "港口早上七點開放"))
        check("a web page is read in the charset it names",
              all(read("old.html", f'<meta content="text/html; charset={name}"'
                       f"><p>{text}</p>".encode(coding)) == ([text], [])
                  for name, coding, text in old))
        got, said = read("cut.txt", (note + "\n").encode() * 3
                         + b"The rest \xff\xfe is gone.")
        check("damage in a UTF-8 file is counted and the rest stays",
              rows[0] in got and rows[1] in got and said ==
              ["note: 2 characters of cut.txt could not be read."])
        lost = "The caf\ufffd opens at seven, M\ufffdller has a key for Jörg."
        check("a letter that was lost before the file was saved is no damage",
              read("note.txt", lost.encode()) == ([lost], []))
        check("a log that opens with zeros is read",
              read("log.txt", b"\0" * 64 + b"10:30 the pump starts\n")[0]
              == ["10:30 the pump starts"])
        check("a file without text is refused",
              all("there is no text in it" in read(name, raw)
                  for name, raw in (("a.txt", b""), ("a.md", b" \r\n\n"),
                                    ("a.html", b"<body><script>go()</script>"
                                               b"</body>"))))


def typed_checks():
    names = ("plain.txt", "my  notes.txt", "Anna's list.txt", 'a "b" c.txt')
    got, out = [], io.StringIO()

    def take(state, text, role, source=None, **_):
        got.append(source)
        told.append(out.getvalue())
        return {"source": source, "added": 1, "gone": 0, "kept": 0,
                "filtered": 0, "n_total": 1}

    told = []
    state = SimpleNamespace(
        trie=SimpleNamespace(name_file=lambda name, *_: name, paths={},
                             attached_sources=[]),
        full_attachments={},
        save_full_attachment=lambda name, text: got.append(name),
        count_tokens=len)
    with tempfile.TemporaryDirectory() as tmp, mock.patch.multiple(
            cli, FILES_DIR=Path(tmp), add_to_trie=take,
            warn_prompt_budget=lambda state: None):
        def find(line):
            got.clear()
            with contextlib.redirect_stdout(out):
                cli.handle_input(state, line)
            return got == [name]

        ways = (str, shlex.quote, lambda s: re.sub(r"([ '\"])", r"\\\1", s))
        ok = []
        for name in names:
            (Path(tmp) / name).write_text("Door code: 4471\n")
            ok += [find(f"{at}{way(name)}") for way in ways
                   for at in ("salt@", "attach@")]
            ok += [find(f"/doc {way(f'{tmp}/{name}')}") for way in ways]
        check("a file is found as it is, in quotes and with escaped spaces",
              all(ok))
        out.truncate(0)
        name = "nowhere.txt"
        check("a missing one is said to be missing",
              not find('/doc "no where.txt"') and not find("salt@'")
              and out.getvalue().count("No such file") == 2)
        name = "long.txt"
        (Path(tmp) / name).write_text("\n".join(
            f"The key of room {i} is with Ben." for i in range(40)))
        check("a line is printed before a long file is indexed",
              "Indexing" not in "".join(told) and find(f"salt@{name}")
              and "Indexing 40 sentences of long.txt" in told[-1])


def late(*_):
    raise TimeoutError("this should have come to an end")


def time_checks():
    """Each takes a second at most, and minutes or days in a reader that
    goes over what it has read again for every sign or line it adds."""
    line = ("the quick brown fox number {} jumps over the lazy dog and runs "
            "on and on in it")
    many = "\n".join(map(line.format, range(9000)))
    row = "| Ann {} | 0151 {} | Hall three, the door on the left side |"
    signal.signal(signal.SIGALRM, late)
    for name, reader, text in (
            ("values without spaces", stored, "7 " + "12.5," * 4000),
            ("dots", stored, "Contents" + "." * 200000 + "7"),
            ("dashes between words", stored, "a-B" * 70000 + " x"),
            ("spaces", stored, "REFERENCES" + " " * 200000 + "X"),
            ("spaces of a page", clean_pdf_pages, ["a" + " " * 300000 + "b"]),
            ("digits", stored, "The first digits of the number pi are 3."
             + "1415926535" * 12000),
            ("lines of one paragraph", stored, many),
            ("lines of a page", clean_pdf_pages, [many * 2]),
            ("rows of a table", stored, "| Name | Phone | Room |\n|---|---|"
             "---|\n" + "\n".join(row.format(i, i) for i in range(5000))),
            ("numbers between lines of text", stored,
             "\n".join(f"{i} 2 3 4 5 6 7\n{line.format(i)}"
                       for i in range(9000))),
            ("comments above a text", page_text, "<!-- a -->\n" * 60 + many),
            ("comments that never end", page_text,
             "<html>" + "<!-- a " * 60000),
            ("scripts that never end", page_text,
             "<html>" + "<script> " * 60000),
            ("a sign with a long number", page_text,
             "<html>&#" + "1" * 200000 + ";")):
        signal.alarm(20)
        try:
            in_time = reader(text) is not None
        except TimeoutError:
            in_time = False
        finally:
            signal.alarm(0)
        check(f"read in time: {name}", in_time)


def damaged_checks():
    one = "The harbour library opened in the spring before the storm. " * 4
    two = "The boiler in its cellar was made in Leeds, number 4471. " * 4
    before = pdfio.PAGE_SECONDS, pdfio.FILE_SECONDS, dict(os.environ)

    def read(*lines):
        pdf.write_text("\n".join(lines))
        try:
            return read_document(pdf, said.append)[0]
        except ExtractionError as exc:
            said.append(str(exc))
            return ""

    def nobody_left():
        """No child is running, a stopped one gets a moment to go."""
        for _ in range(100):
            try:
                os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                return True
            time.sleep(0.05)
        return False

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGALRM, late)
    signal.alarm(300)
    with tempfile.TemporaryDirectory() as tmp:
        pdf, said = Path(tmp) / "report.pdf", []
        pdf.write_bytes(dense_pdf())
        check("a page with a dense drawing is read",
              "made in Leeds" in read_document(pdf, said.append)[0]
              and not said)
        pdfio.PAGE_SECONDS = 1
        pdf.write_bytes(LOOP)
        try:
            refused = not read_document(pdf)
        except ExtractionError as exc:
            refused = f"Could not read {pdf}: " in str(exc)
        check("a file the library never finishes is refused",
              refused and nobody_left())

        from pypdf import PdfWriter
        locked = PdfWriter()
        locked.add_blank_page(200, 200)
        locked.encrypt("secret", algorithm="RC4-128")
        locked.write(str(pdf))
        try:
            refused = not read_document(pdf)
        except ExtractionError as exc:
            refused = "protected by a password" in str(exc)
        check("a file with a password is refused and says so", refused)

        (Path(tmp) / "pypdf.py").write_text(STAND_IN)
        os.environ["PYTHONPATH"] = f"{tmp}{os.pathsep}{REPO}"
        check("a file that keeps the library busy is given up",
              read("damaged", one) == "" and nobody_left()
              and "report.pdf: still busy with it after 1 seconds" in said[-1])
        text = read(one, "endless", "broken", two)
        check("a page like that and one it cannot read are left out",
              "before the storm" in text and "4471" in text and said[-1]
              == "note: report.pdf goes in without 2 of its 4 pages, which "
                 "could not be read." and nobody_left())
        check("a sentence is not joined over a missing page",
              "cellar\nis" in read(one + " It keeps the cellar", "broken",
                                   "is not a sentence with that. " + two))
        check("the pages before a crash are kept",
              "before the storm" in read(one, "crash", two)
              and "without 2 of its 3 pages" in said[-1])
        check("nothing is kept of a file that crashes at once",
              read("crash", two) == "" and "stopped on it" in said[-1])
        text = read(one, "halves", two)
        check("half a character is left out, two that fit are joined",
              "Let be the weight of \U0001d465 in the sum." in text
              and text.encode())
        said.clear()
        check("nothing is said about a whole file",
              "4471" in read(one, two) and not said)
        python, sys.executable = sys.executable, f"{tmp}/python"
        check("a reader that cannot be started is no crash",
              read(one) == "" and "No such file" in said[-1])
        sys.executable = python
        pdfio.PAGE_SECONDS, pdfio.FILE_SECONDS = 60, 3
        text = read(one, "endless", two)
        check("a whole file has a limit too", nobody_left() and (
            "before the storm" in text and "2 of its 3 pages" in said[-1]
            or "longer than 3 seconds" in said[-1]))
        signal.signal(signal.SIGALRM, interrupt)
        signal.setitimer(signal.ITIMER_REAL, 0.5)
        try:
            stopped = read("damaged") is None
        except KeyboardInterrupt:
            stopped = True
        check("Ctrl-C stops the reader too", stopped and nobody_left())

        told = Path(f"{pdf}.pid")
        told.unlink(missing_ok=True)
        program = subprocess.Popen(
            [sys.executable, "-c", "import sys\nfrom salt.chat.pdfio import "
             "read_document\nread_document(sys.argv[1])", str(pdf)],
            cwd=str(REPO))
        while not (told.is_file() and told.read_text()):
            time.sleep(0.05)
        program.kill()
        program.wait()
        gone = False
        for _ in range(600):
            try:
                os.kill(int(told.read_text()), 0)
            except ProcessLookupError:
                gone = True
                break
            time.sleep(0.05)
        check("the reader does not outlive the program", gone)
    pdfio.PAGE_SECONDS, pdfio.FILE_SECONDS = before[:2]
    os.environ.clear()
    os.environ.update(before[2])


def real_pdf_checks():
    if not PDF.is_file():
        print(f"skip  real-PDF checks ({PDF} not staged)")
        return
    for attempt in (1, 2):  # pypdf extraction varies run to run
        text, _ = read_document(PDF)
        sents = split_document_sentences(text)
        joined = "\n".join(sents)
        check(f"[{attempt}] unit count sane", 300 <= len(sents) <= 400)
        check(f"[{attempt}] float-severed sentence re-joined",
              "at much higher accuracy" in joined)
        check(f"[{attempt}] hyphen re-join across table splice",
              "evaluation metrics following" in joined)
        check(f"[{attempt}] caption not fused with paragraph continuation",
              not any("Overview of the SALT pipeline" in s
                      and "where ni" in s for s in sents))
        check(f"[{attempt}] LongBench table unit intact (43.51 + caption)",
              any("43.51" in s and "Table 1" in s for s in sents))
        check(f"[{attempt}] all tables grouped",
              sum(1 for s in sents
                  if s.startswith(("Table", "[table]")) and "|" in s) >= 10)
        check(f"[{attempt}] Algorithm grouped incl. steps 3, 9 and 12",
              any("Algorithm 1" in s and "ActiveBranches" in s
                  for s in sents)
              and any("GlobalFill" in s and "|" in s for s in sents)
              and any("QueryIndex" in s and "|" in s for s in sents))
        check(f"[{attempt}] title intact, not shredded by the label split",
              any("Salience-Aware Lexical Trie for Long-Context "
                  "Compression" in s for s in sents)
              and "Longsubmission" not in joined)
        check(f"[{attempt}] acronym heading survives (4.5 NIAH)",
              any("Needle-in-a-Haystack (NIAH)" in s for s in sents)
              and "Needle-in-aevaluate" not in joined)
        check(f"[{attempt}] hyphenated wraps never split as labels",
              "Fewing" not in joined)
        check(f"[{attempt}] Eq. (3) whole with restored Σ",
              any("Uv(R) = Σ" in s for s in sents))
        check(f"[{attempt}] panel labels keep their markers",
              any(s.startswith("(a) ") for s in sents))
        check(f"[{attempt}] references dropped",
              "In Proceedings" not in joined)
        kept, *_ = filter_texts(sents, aggressive=True, remove_urls=True,
                                deduplicate=True, strip_urls=True,
                                lenient=True, keep=is_protected_unit)
        heads = [u for u in kept if u in ("Abstract", "1 Introduction",
                                          "3 Method", "5 Conclusion",
                                          "Limitations")]
        check(f"[{attempt}] section headings survive the chat filter",
              len(heads) >= 4)


def main():
    synthetic_checks()
    line_checks()
    page_checks()
    coding_checks()
    typed_checks()
    time_checks()
    damaged_checks()
    real_pdf_checks()
    print(f"PASS ({n_checks} checks)")


if __name__ == "__main__":
    main()
