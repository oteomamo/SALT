# -*- coding: utf-8 -*-
"""Regression harness for the text `salt --data` selects, the path behind
the published numbers (salt/compress.py and the modules of salt/engine/ it
uses).

Seven small records go through both selectors with no flag beyond the mode
of their data set, and each compressed text has to be the stored one:

  prose with a question and without, an exemplar list by the built-in rule
  and under --fewshot, enumerated paragraphs with a question and without,
  and a source file, which only the coverage selector takes.

A change that adds an option leaves every text as it is. The stored values
are of the text alone, since the statistics beside it may move in the last
digit from one numeric library to the next.

Needs the BGE encoder (downloaded to the HF cache on first use). CPU only.

Usage:
    python scripts/selection_regression.py
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if not __debug__:
    sys.exit("this harness is assert-based - run it without python -O")

REPO = Path(__file__).resolve().parents[1]

PEOPLE = ("Ines Varga", "Tomas Reyl", "Oda Lindqvist", "Karim Boateng",
          "Mei Fujita", "Pavel Hruska", "Ruth Adeyemi")
PLACES = ("the ferry terminal", "the salt works", "the glass foundry",
          "the seed bank", "the rail depot", "the tide mill")
ACTS = ("approved the second boiler", "refused the northern lease",
        "rewired the signal cabin", "counted the grain sacks",
        "sold the old crane", "moved the archive to Bergen",
        "closed the west gate", "hired a diver for the inspection")
WHY = ("because the insurer had asked for it",
       "after a storm damaged the quay",
       "while the council was still voting",
       "to save on fuel for the winter",
       "since the lender had frozen the account")
NOTES = ("The boiler at the salt works burned peat until the winter of 1948.",
         "A crane lifted eleven tonnes from the ferry terminal every hour.",
         "Seeds of barley and flax were kept in tin drawers below ground.",
         "Nobody at the glass foundry could say who had closed the furnace.",
         "The tide mill ground flour for three villages and one bakery.",
         "Signals from the cabin reached the rail depot by a copper wire.",
         "The council voted twice on the lease and lost the minutes.")
KINDS = ("City", "Country", "Other location")
METHOD = """    def step_{0}(self, name, count={0}):
        path = os.path.join(self.root, '{1}', name)
        self.log.append((name, count))
        return json.load(open(path))
"""
QUESTION = ("Which lease did the council refuse after the storm, and who "
            "asked about the boiler at the salt works?")


def prose(n):
    """Paragraphs of three sentences, one of them now and then a note."""
    lines = []
    for i in range(n):
        lines.append(
            f"In {1931 + i % 90}, {PEOPLE[i * 5 % 7]} {ACTS[i * i % 8]} at "
            f"{PLACES[(i * 7 + i // 6) % 6]} {WHY[(i * 3 + i // 8) % 5]}.")
        if i % 12 == 5:
            lines.append(NOTES[i // 12 % 7])
    return [" ".join(lines[i:i + 3]) for i in range(0, len(lines) - 2, 3)]


def records():
    """name: (dataset, context, question, flags)."""
    paragraphs = prose(84)
    exemplars = "\n".join(
        f"Question: Where did {PEOPLE[i % 7]} meet {PEOPLE[i * 3 % 7]} in "
        f"{1900 + i} ?\nType: {KINDS[i * i % 3]}" for i in range(40))
    source = "import json\nimport os\n\n\nclass Depot:\n" + "\n".join(
        METHOD.format(i, PLACES[i % 6].split()[-1]) for i in range(18)
    ) + "\ndepot = Depot('/srv')\nresult = depot."
    ask = "Question: Where is the tide mill ?\nType:"
    return {
        "question": ("hotpotqa", "\n".join(prose(180)), QUESTION, []),
        "report": ("gov_report", "\n\n".join(paragraphs), "", []),
        "exemplars": ("trec", exemplars, ask, []),
        "exemplars chosen": ("trec", exemplars, ask, ["--fewshot"]),
        "counting": ("passage_count", "\n\n".join(
            f"Paragraph {i + 1}: {p}" for i, p in
            enumerate(paragraphs + paragraphs[:5])), "", ["--synthetic"]),
        "retrieval": ("passage_retrieval_en", "\n\n".join(
            f"Paragraph {i + 1}: {p}" for i, p in enumerate(paragraphs)),
            "The abstract tells who sold a crane at a foundry.",
            ["--synthetic"]),
        "source": ("lcc", source, "", ["--code"]),
    }


STORED = {      # words of the text, and the first digits of its SHA-256
    ("question", "coverage"): "687 06dff2180ae6",
    ("question", "legacy"): "679 5dd73bd55de9",
    ("report", "coverage"): "324 e20dd193deb2",
    ("report", "legacy"): "316 5c951092c59e",
    ("exemplars", "coverage"): "104 248d39940486",
    ("exemplars", "legacy"): "104 248d39940486",
    ("exemplars chosen", "coverage"): "104 afd277ab2af8",
    ("exemplars chosen", "legacy"): "104 f019205ec862",
    ("counting", "coverage"): "385 7d612ca07a54",
    ("counting", "legacy"): "385 7d612ca07a54",
    ("retrieval", "coverage"): "450 4632de36e646",
    ("retrieval", "legacy"): "450 4632de36e646",
    ("source", "coverage"): "49 e5efddb22375",
}

RUN = """import json, sys
from salt.compress import main
for argv in json.load(sys.stdin):
    assert not main(argv), argv
"""


def compress(tmp):
    runs = {}
    for name, (dataset, context, question, flags) in records().items():
        data = tmp / f"{name}.jsonl"
        data.write_text(json.dumps(
            {"_id": name, "dataset": dataset, "context": context,
             "input": question, "answers": [], "all_classes": None,
             "length": len(context)}) + "\n", encoding="utf-8")
        for selector in ("coverage", "legacy"):
            if (selector, "--code") == ("legacy", *flags):
                continue
            out = tmp / f"{name} {selector}.jsonl"
            runs[name, selector] = out, [
                "--data", str(data), "--output", str(out), "--device", "cpu",
                "--selector", selector, *flags]
    # the legacy selector follows the order of a set, so the seed is fixed
    env = dict(os.environ, PYTHONHASHSEED="0", CUDA_VISIBLE_DEVICES="",
               PYTHONPATH=str(REPO))
    done = subprocess.run(
        [sys.executable, "-c", RUN], input=json.dumps(
            [argv for _, argv in runs.values()]), env=env, cwd=tmp,
        capture_output=True, text=True)
    assert not done.returncode, (done.stdout + done.stderr)[-2000:]
    return {key: json.loads(out.read_text(encoding="utf-8"))["context"]
            for key, (out, _) in runs.items()}


def main():
    tmp = Path(tempfile.mkdtemp(prefix="selection_"))
    try:
        texts = compress(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    got = {key: f"{len(text.split())} {hashlib.sha256(text.encode()).hexdigest()[:12]}"
           for key, text in texts.items()}
    moved = {key: (STORED.get(key), new) for key, new in got.items()
             if STORED.get(key) != new}
    assert got.keys() == STORED.keys() and not moved, (
        "the compressed text of these records changed (stored, now): "
        f"{moved}")
    print(f"the compressed text of {len(got)} runs, "
          f"{sum(len(t.split()) for t in texts.values())} words in all, "
          f"is the stored one")
    print("PASS")


if __name__ == "__main__":
    main()
