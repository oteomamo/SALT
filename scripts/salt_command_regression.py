# -*- coding: utf-8 -*-
"""Regression harness for the `salt` command (salt/compress.py and the
runner it builds on, salt/engine/compressor.py).

Asserts:

  1. The statistics file sits beside the output and is never the output:
     a .jsonl name keeps the pair it always had, any other name and a
     folder with .jsonl in its own name get one too, and a device such
     as /dev/null takes both.
  2. A run keeps its compressed text and its statistics whatever the
     output is called.
  3. The short lines of a document reach the output: with room for all of
     it, every line of a page of notes is there.

Needs the BGE encoder (downloaded to the HF cache on first use). CPU is
the default device.

Usage:
    python scripts/salt_command_regression.py [--device cpu]
"""

import argparse
import contextlib
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if not __debug__:
    sys.exit("this harness is assert-based - run it without python -O")

from salt.compress import main as salt
from salt.engine.compressor import metadata_path

STORY = (
    "The harbour library opened in the spring of 1987 after two years of "
    "work. Its reading room looks over the fishing quay and seats forty "
    "people. The first librarian, Ines Moura, catalogued the maritime "
    "charts by hand. A storm in 1994 flooded the basement and ruined the "
    "newspaper archive. Volunteers dried the surviving volumes on the "
    "sailmaker's floor for six weeks. The council paid for a new roof and "
    "a dry store above the reading room. Today the charts are scanned and "
    "the collection is searchable from any branch.")


NOTES = ("Door code: 4471", "Wifi password: salt-and-pepper",
         "Bin day: Thursday", "Spare key: Marina, 2nd floor",
         "The boiler is reset with the button under the left cover.",
         "Rent: 740 euro", "Due on the 1st")


def run(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = salt(list(argv))
    assert not code, out.getvalue()
    return out.getvalue()


def rows(path):
    return [json.loads(line) for line in
            Path(path).read_text(encoding="utf-8").splitlines()]


def check_names(tmp):
    plain = tmp / "names"
    odd = tmp / "set.jsonl"
    plain.mkdir()
    odd.mkdir()
    pairs = {plain / "a.jsonl": plain / "a_metadata.jsonl",
             plain / "a.b.jsonl": plain / "a.b_metadata.jsonl",
             plain / "result.json": plain / "result_metadata.jsonl",
             plain / "result": plain / "result_metadata.jsonl",
             odd / "a.jsonl": odd / "a_metadata.jsonl"}
    for out, want in pairs.items():
        got = metadata_path(str(out))
        assert got == str(want), (str(out), got)
        out.write_text("x")
        assert metadata_path(str(out)) == str(want), str(out)
    for device in ("/dev/null", "/dev/stdout", "/dev/fd/1"):
        assert metadata_path(device) == device
    print(f"1. statistics beside the output for {len(pairs)} names, and in "
          f"the same place for a device")


def check_run(tmp, device):
    data = tmp / "story.jsonl"
    data.write_text(json.dumps({"context": STORY, "input": "", "_id": "s"})
                    + "\n", encoding="utf-8")
    texts = []
    for name in ("one.jsonl", "two.json"):
        out = tmp / name
        run("--data", str(data), "--output", str(out), "--device", device,
            "--token-budget-pct", "0.5")
        rec, = rows(out)
        meta, = rows(metadata_path(str(out)))
        assert rec["context"] and rec["context"] != STORY, name
        assert "context" not in meta, name
        assert meta["kept_words"] == rec["compression_stats"]["kept_words"]
        texts.append(rec["context"])
    assert texts[0] == texts[1]
    print(f"2. a run keeps its text and its statistics under any name "
          f"({len(texts[0].split())} of {len(STORY.split())} words)")


def check_lines(tmp, device):
    doc, out = tmp / "notes.txt", tmp / "notes.jsonl"
    for sep in ("\n", "\n\n", "\n- "):
        doc.write_text(sep.join(("Flat on Mill Street",) + NOTES),
                       encoding="utf-8")
        run("--doc", str(doc), "--output", str(out), "--device", device,
            "--token-budget-pct", "1.0")
        rec, = rows(out)
        lost = [line for line in NOTES if line not in rec["context"]]
        assert not lost, (sep, lost, rec["context"])
    print(f"3. every one of {len(NOTES)} short lines is in the output of a "
          f"run with room for them")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="salt_command_"))
    try:
        check_names(tmp)
        check_run(tmp, args.device)
        check_lines(tmp, args.device)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS")


if __name__ == "__main__":
    main()
