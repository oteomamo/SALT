# -*- coding: utf-8 -*-
"""Regression harness for the `salt` command (salt/compress.py and the
runner it builds on, salt/engine/compressor.py) and for eval.py, which
scores what it writes.

Asserts:

  1. The statistics file sits beside the output and is never the output:
     a .jsonl name keeps the pair it always had, any other name and a
     folder with .jsonl in its own name get one too, and a device such
     as /dev/null takes both. A run that would write either over the file
     it reads is refused.
  2. A run keeps its compressed text and its statistics whatever the
     output is called.
  3. The short lines of a document reach the output: with room for all of
     it, every line of a page of notes is there.
  4. The batch script runs with what is there: the conda environment or
     the python on the PATH, the CPU without a GPU, the HF backend without
     vLLM. What it cannot do it says before compressing, and a dataset
     that fails is named where it stops.
  5. Without a GPU the command runs on the CPU and says so in a line. A
     device that was named is the one that is used.
  6. Every sentence of a document reaches the output in every alphabet,
     and so does one in brackets or with a long link in it. A picture
     written into the text leaves only a mark. Under a
     budget each paragraph is cut between two of its sentences.
  7. A run over a dataset says on the error stream how much the cleaning
     left out and which records came out empty, and why. It says nothing
     when all of the text was read.
  8. With --whole-text a record is read as a document is. Its short lines,
     its < and > and its alphabet stay, the tags of a web page do not, and
     a text that looks like a list of examples is read like any other.
  9. A text that mentions a "Paragraph" often is no list of examples, and
     its question is looked at. Lines numbered "Paragraph 12:" are one.
 10. A line that holds no record, or a record that fails, is named and
     left out, and the exit status is 1. The others come out as if they
     were alone, and an _id may be a number or have letters the terminal
     lacks. Half a character, as a broken font in a PDF leaves it, becomes
     a question mark. A run that is stopped leaves its finished records in
     <output>.partial. An earlier output stays when a file holds no record
     at all or when every record fails.
 11. eval.py writes the scores of a task when it has them. A task that
     fails, or whose score needs a package that is not installed, is named
     and costs no other, and the exit status is 1. A folder it cannot
     write to is refused before a model is loaded.
 12. Scores belong to the model that made them. A second model is scored
     itself, the first one's file stays under its name, an earlier score
     stays until its task is scored again, --skip-existing
     finds both again and scores what is missing, and a file of an
     earlier version is read as it always was.
 13. Records that name no dataset are "custom" and are asked their own
     question. A name eval.py has no prompt for is refused before a model
     is loaded, and a file that is not there is named.
 14. eval.py says how many answers came back empty and how many records
     have none to compare with, gives no score to a file without a record,
     and reads its files as UTF-8 on a system that has another encoding.
 15. A download that broke off is not taken for a whole one, and --force
     replaces the half of one that is already there.
 16. --token-budget-pct 20 is 20 percent, and what cannot be a share of
     the text is refused. --max-samples reads no further than it has to.
     Run as a module the command ends with the status of its run.
 17. salt --doc without --output prints the compressed text and nothing
     else on the standard output, and a file gets it in UTF-8 on every
     system. It has a line for every sentence, heading or
     item of a list, and minds no reader that stops early. --data asks
     for --output.
 18. A sentence with a very long list is cut between two items, and not
     in a bracket. A small budget keeps what the list is about and some
     of its items, all of them whole.
 19. verify.sh runs every area it is given, each suite once, and nothing
     when a name is unknown. Its last line names what failed and what was
     skipped, and it ends with 77 when nothing could be tested.

Needs the BGE encoder (downloaded to the HF cache on first use). CPU is
the default device.

Usage:
    python scripts/salt_command_regression.py [--device cpu]
"""

import argparse
import contextlib
import importlib.util
import io
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if not __debug__:
    sys.exit("this harness is assert-based - run it without python -O")

import torch

from salt.compress import main as salt
from salt.datasets import download_quality
from salt.engine import compressor
from salt.engine.compressor import metadata_path
from salt.engine.fewshot import detect
from salt.mcp.text import prepare_text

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


# two sentences differ in a sign alone, and an answer comes twice
LANGUAGES = {
    "Russian": ("Аренда составляет 740 евро в месяц.",
                "Залог возвращается в течение двух недель после выезда.",
                "Ключ от подвала лежит у соседки на втором этаже."),
    "Greek": ("Το ενοίκιο είναι 740 ευρώ τον μήνα.",
              "Η εγγύηση επιστρέφεται μέσα σε δύο εβδομάδες.",
              "Το κλειδί του υπογείου το έχει η γειτόνισσα."),
    "Arabic": ("الإيجار الشهري هو 740 يورو.",
               "يعاد التأمين خلال أسبوعين من تاريخ المغادرة.",
               "مفتاح القبو موجود عند الجارة في الطابق الثاني."),
    "Korean": ("월세는 한 달에 740유로입니다.",
               "보증금은 이사 후 두 주 안에 돌려받습니다.",
               "지하실 열쇠는 이층에 사는 이웃이 가지고 있습니다."),
    "Hindi": ("मासिक किराया 740 यूरो है।", "जमा राशि दो सप्ताह में लौटाई जाती है।",
              "तहखाने की चाबी दूसरी मंज़िल पर पड़ोसी के पास है।"),
    "Chinese": ("每月租金是740欧元。", "押金在搬出后两周内退还。",
                "地下室的钥匙在二楼的邻居那里。"),
    "Japanese": ("家賃は月に740ユーロです。", "敷金は退去後二週間以内に返金されます。",
                 "地下室の鍵は二階の隣人が持っています。"),
    "English": ("(The deposit comes back within two weeks of moving out.)",
                "For more information about the refund, call the office.",
                "Write to [the landlord](https://example.org/tenants/forms) "
                "about it.",
                "The heating starts when the water is < 45 degrees.",
                "The heating starts when the water is > 45 degrees."),
    "a list": ("Is the gate locked at night?", "Yes, at ten.",
               "Is the cellar locked at night?", "Yes, at ten.")}


def run(*argv, status=0):
    """The command, with the exit status it has to end with: what it said
    on each stream."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = salt(list(argv)) or 0
        except SystemExit as exc:
            code = exc.code
    assert code == status, (code, out.getvalue() + err.getvalue())
    return out.getvalue(), err.getvalue()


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
    read, link = tmp / "kept_metadata.jsonl", tmp / "link.txt"
    read.write_text(STORY, encoding="utf-8")
    link.symlink_to(read)
    for flag, out in (("--doc", read), ("--doc", link), ("--data", read),
                      ("--doc", tmp / "kept.jsonl")):
        said = run(flag, str(read), "--output", str(out), status=2)[1]
        assert "would replace" in said and read.read_text() == STORY, said
    print(f"1. statistics beside the output for {len(pairs)} names, and in "
          f"the same place for a device, and the file read is never written")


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


STUB_PYTHON = """#!/bin/sh
case "$*" in
  *is_available*) exit "$NO_CARD" ;;
  *"import vllm") exit "$BAD_VLLM" ;;
  *find_spec*vllm) exit "$NO_VLLM" ;;
  *find_spec*) case "$0" in $NO_TORCH) exit 1 ;; esac; exit 0 ;;
esac
echo "$0 $*" >> "$CALLS"
case "$*" in
  *eval.py*) exit "$NO_MODEL" ;;
  *salt.compress*) exit "$BAD_DATA" ;;
esac
"""
STUB_CONDA = '#!/bin/sh\necho "$CONDA_BASE"\n'


def check_batch_script(tmp):
    """The script with programs of our own on the PATH: what it calls, and
    with which arguments, for each kind of machine."""
    script = Path(__file__).resolve().parent / "run_datasets.sh"
    base, data, calls = tmp / "base", tmp / "batch", tmp / "calls"
    pythons = {name: base / name / "python" for name in
               ("path", "venv", "envs/salt/bin", "envs/next/bin", "own")}
    for path in pythons.values():
        path.parent.mkdir(parents=True)
        path.write_text(STUB_PYTHON)
        path.chmod(0o755)
    conda = base / "conda" / "conda"
    conda.parent.mkdir()
    conda.write_text(STUB_CONDA)
    conda.chmod(0o755)
    data.mkdir()
    (data / "hotpotqa.jsonl").write_text("")

    def batch(code=0, conda=False, venv=False, **env):
        calls.write_text("")
        path = ([str(base / "conda")] if conda else []) + (
            [str(pythons["venv"].parent)] if venv else []) + [
            str(pythons["path"].parent), "/usr/bin", "/bin"]
        env = {"PATH": ":".join(path), "HOME": str(tmp), "CALLS": str(calls),
               "CONDA_BASE": str(base), "DATA_DIR": str(data),
               "OUT_DIR": str(tmp / "batch_out"), "NO_CARD": "0",
               "NO_VLLM": "0", "BAD_VLLM": "0", "NO_TORCH": "none",
               "NO_MODEL": "0", "BAD_DATA": "0", **env}
        done = subprocess.run(["bash", str(script)], env=env, text=True,
                              capture_output=True, timeout=60)
        said = done.stdout + done.stderr
        assert done.returncode == code, (done.returncode, said)
        return said, calls.read_text().splitlines()

    for name, kind in (("path", {}), ("venv", {"venv": True}),
                       ("envs/salt/bin", {"conda": True}),
                       ("envs/salt/bin", {"conda": True, "venv": True}),
                       ("venv", {"conda": True, "venv": True,
                                 "NO_TORCH": "*/envs/*"}),
                       ("envs/next/bin", {"conda": True, "venv": True,
                                          "SALT_ENV": "next"}),
                       ("own", {"conda": True,
                                "SALT_PY": str(pythons["own"])})):
        said, ran = batch(**kind)
        assert len(ran) == 3 and all(
            line.startswith(f"{pythons[name]} ") for line in ran), (name, ran)
        assert f"python: {pythons[name]}\n" in said, said
        assert "--device cuda " in ran[0], ran[0]
        assert "eval.py --backend vllm " in ran[1], ran[1]
        assert "--device" not in ran[1], ran[1]
    said, ran = batch(NO_TORCH="*", code=1)
    assert not ran and "SALT_PY=" in said, said
    said, ran = batch(SALT_PY=str(tmp / "typo"), code=1)
    assert not ran and "python not found" in said, said
    for kind in ({"conda": True, "SALT_ENV": "typo"}, {"SALT_ENV": "typo"},
                 {"conda": True, "SALT_ENV": "next", "NO_TORCH": "*/next/*"}):
        said, ran = batch(venv=True, code=1, **kind)
        assert not ran and "SALT_PY=" in said, (kind, said)

    said, ran = batch(NO_CARD="1")
    assert len(ran) == 1 and "--device cpu " in ran[0], ran
    assert "no CUDA GPU found" in said and "scoring needs a GPU" in said
    assert "eval.py --backend vllm " in said, said
    assert "--device cpu" not in said, said
    said, ran = batch(NO_CARD="1", GPU="7", code=1)
    assert not ran and "no CUDA GPU 7 found" in said, (ran, said)
    said, ran = batch(NO_CARD="1", RUN_EVAL="1")
    assert "eval.py --backend hf " in ran[1] and "--device cpu" in ran[1], ran
    said, ran = batch(NO_CARD="1", RUN_EVAL="1", EVAL_BACKEND="vllm", code=1)
    assert not ran and "needs a CUDA GPU" in said, (ran, said)
    said, ran = batch(SALT_DEVICE="cpu", DEVICE="gpu")
    assert len(ran) == 1 and "--device cpu " in ran[0], ran

    said, ran = batch(NO_VLLM="1", BAD_VLLM="1")
    assert "eval.py --backend hf " in ran[1] and "cpu" not in ran[1], ran
    assert said.index("scoring with the HF backend") < said.index("== hot")
    said, ran = batch(BAD_VLLM="1", EVAL_BACKEND="vllm", code=1)
    assert not ran and "EVAL_BACKEND=hf" in said, (ran, said)
    said, ran = batch(NO_VLLM="1", BAD_VLLM="1", RUN_EVAL="0")
    assert len(ran) == 1 and "eval.py --backend hf " in said, (ran, said)
    said, ran = batch(NO_MODEL="1", code=1)
    assert len(ran) == 2 and "are kept" in said, (ran, said)
    assert f"eval.py --backend vllm --data-dir {tmp / 'batch_out'} " in said
    assert "--skip-existing\n" in said and "--skip-existing" not in ran[1]
    said, ran = batch(BAD_DATA="1", code=1)
    assert len(ran) == 1 and "stopped at hotpotqa" in said, (ran, said)
    print("4. the batch script finds its python in the conda environment or "
          "on the PATH, compresses without a GPU, scores without vLLM, and "
          "refuses what it cannot do before it starts")


class Loading(Exception):
    """Raised where the encoder would load, with the device it goes to."""


def check_no_gpu(tmp):
    doc = tmp / "one.txt"
    doc.write_text(STORY, encoding="utf-8")

    def load(name, device):
        raise Loading(device)

    def start(card, *argv):
        out = io.StringIO()
        with mock.patch.object(torch.cuda, "is_available", lambda: card), \
                mock.patch.object(torch.cuda, "device_count", lambda: 2), \
                mock.patch.object(compressor, "load_bge", load), \
                contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(out):
            try:
                salt(["--doc", str(doc), "--output", str(tmp / "one.jsonl"),
                      *argv])
            except Loading as exc:
                return exc.args[0], out.getvalue()
            except SystemExit as exc:
                return exc.code, out.getvalue().splitlines()[-1]

    where, said = start(False)
    assert where == "cpu" and "No CUDA GPU found" in said, (where, said)
    for card, argv, want in ((True, (), "cuda"),
                             (True, ("--device", "cuda:1"), "cuda:1"),
                             (False, ("--device", "cpu"), "cpu")):
        where, said = start(card, *argv)
        assert where == want and "No CUDA GPU" not in said, (argv, where)
    for card, name, why in ((False, "cuda", "has no CUDA GPU"),
                            (True, "cuda:2", "has 2 CUDA GPUs"),
                            (True, "gpu", "takes cuda, cuda:1 or cpu")):
        code, said = start(card, "--device", name)
        assert code == 2 and f"--device {name}: " in said and why in said, said
    print("5. without a GPU the command runs on the CPU and says so, and a "
          "named device is kept or refused in a sentence")


def check_languages(tmp, device):
    doc, out = tmp / "lease.txt", tmp / "lease.jsonl"
    doc.write_text("\n\n".join(
        ("" if name in ("Chinese", "Japanese") else " ").join(said)
        for name, said in LANGUAGES.items()), encoding="utf-8")
    texts = {}
    for pct in ("1.0", "0.5"):
        run("--doc", str(doc), "--output", str(out), "--device", device,
            "--token-budget-pct", pct)
        texts[pct] = " ".join(rows(out)[0]["context"].split())
    said = [(name, s.replace("https://example.org/tenants/forms", "<url>"))
            for name, sentences in LANGUAGES.items() for s in sentences]
    lost = [pair for pair in said if pair[1] not in texts["1.0"]]
    assert not lost, lost
    kept = [s for s in dict.fromkeys(s for _, s in said) if s in texts["0.5"]]
    assert 0 < len(kept) < len(said), texts["0.5"]
    assert texts["1.0"] == " ".join(s for _, s in said), texts["1.0"]
    assert texts["0.5"] == " ".join(kept), texts["0.5"]
    doc.write_text(f"{STORY}\n\n![boiler](data:image/png;base64,"
                   f"{'iVBORw0K' * 99}=)\n", encoding="utf-8")
    run("--doc", str(doc), "--output", str(out), "--device", device,
        "--token-budget-pct", "1.0")
    assert rows(out)[0]["context"].endswith("![boiler](<data>)")
    print(f"6. all {len(said)} sentences of a document in eight languages are "
          f"in its output, {len(kept)} whole ones at half the budget")


def write_records(path, **contexts):
    path.write_text("".join(
        json.dumps({"_id": name, "input": "", "context": text},
                   ensure_ascii=False) + "\n"
        for name, text in contexts.items()), encoding="utf-8")


def check_left_out(tmp, device):
    data, out = tmp / "own.jsonl", tmp / "own_out.jsonl"
    argv = ("--data", str(data), "--output", str(out), "--device", device)
    write_records(data, story=STORY)
    said = run(*argv, "--token-budget-pct", "1.0")[1]
    assert "left out" not in said and "No text" not in said, said

    write_records(data, story=STORY, notes="\n".join(NOTES),
                  lease="".join(LANGUAGES["Chinese"]),
                  survey=f"The values were low (< 2 mg/l). {STORY} After the "
                         f"storm they were high (> 9 mg/l).")
    shown, said = run(*argv, "--token-budget-pct", "1.0")
    kept = sum(len(r["context"].split()) for r in rows(out))
    assert kept == 227 - 120, kept
    assert ("left out 15 of 24 different sentences and 120 of 227 words"
            in said), said
    assert "1 of 4 records, nothing was left to select from: lease\n" in said
    assert "nan" not in shown, shown

    write_records(data, **{f"tiny{i}": "The boiler was replaced in May."
                           for i in range(7)})
    said = run(*argv)[1]
    assert ("7 of 7 records, the budget is too small for a whole sentence or "
            "example: tiny0, tiny1, tiny2, tiny3, tiny4 and 2 more\n") in said
    write_records(data, twice=f"{STORY} {STORY}")
    said = run(*argv)[1]
    assert "left out 0 of 7 different sentences and 89 of 178 words" in said
    print("7. a run says that 120 of 227 words were cleaned away and names "
          "the records that came out empty")


def check_whole_text(tmp, device):
    data, out = tmp / "whole.jsonl", tmp / "whole_out.jsonl"
    doc, doc_out = tmp / "whole.txt", tmp / "whole_doc.jsonl"
    asked = "\n".join(f"Question: Who has key {i}?\nType: Person\n"
                      for i in range(6))
    lease = "\n\n".join("".join(LANGUAGES[k]) if k == "Chinese" else
                        " ".join(LANGUAGES[k]) for k in ("Chinese", "Russian"))
    texts = {"notes": "\n".join(NOTES), "lease": lease, "asked": asked,
             "survey": "The values were low (< 2 mg/l). After the storm they "
                       "were high (> 9 mg/l).",
             "page": "<html><body><h1>Lease</h1><p>The rent is 740 euro.</p>"
                     "</body></html>"}
    write_records(data, **texts)
    said = run("--data", str(data), "--output", str(out), "--device", device,
               "--token-budget-pct", "1.0", "--whole-text")[1]
    assert "left out" not in said and "No text" not in said, said
    got = {r["_id"]: r for r in rows(out)}
    for name, text in texts.items():
        stats = got[name]["compression_stats"]
        assert stats["whole_text"] and stats["method"] == "trie_coverage_celf"
        if name != "page":
            assert " ".join(got[name]["context"].split()) == " ".join(
                text.replace("。", "。 ").split()), got[name]["context"]
    assert got["page"]["context"] == "Lease\nThe rent is 740 euro."

    doc.write_text(STORY + "\n\n" + lease, encoding="utf-8")
    write_records(data, story=doc.read_text(encoding="utf-8"))
    for argv, path in ((("--data", str(data), "--whole-text"), out),
                       (("--doc", str(doc)), doc_out)):
        run(*argv, "--output", str(path), "--device", device,
            "--token-budget-pct", "0.4")
    assert rows(out)[0]["context"] == rows(doc_out)[0]["context"]
    for mode in ("--code", "--synthetic", "--fewshot"):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            try:
                salt(["--data", str(data), "--output", str(out),
                      "--whole-text", mode])
            except SystemExit as exc:
                assert exc.code == 2
        assert "--whole-text is plain-prose only" in err.getvalue()
    print(f"8. with --whole-text nothing of {len(texts)} records is lost, and "
          f"a record comes out as the same document does")


def check_paragraphs(tmp, device):
    data, out = tmp / "answer.jsonl", tmp / "answer_out.jsonl"
    topics = ("the date", "the speed of the van", "the road", "the lights",
              "the trailer", "the weather", "the skid marks", "the brakes",
              "the call to the police", "the report", "the tow truck")
    answer = ("The defendant offers to settle the whole matter for 18,500 "
              "dollars. This offer stays open until the first hearing. "
              + " ".join(f"Answering Paragraph {i} of the complaint, the "
                         f"defendant denies the statement about {topic}."
                         for i, topic in enumerate(topics, 1)))
    data.write_text(json.dumps({
        "_id": "a", "context": answer,
        "input": "For what amount does the defendant offer to settle?"}))
    run("--data", str(data), "--output", str(out), "--device", device)
    rec, = rows(out)
    assert "18,500 dollars" in rec["context"], rec["context"]
    assert rec["compression_stats"]["method"] == "trie_coverage_celf"
    for text in (answer, answer.replace(". ", ".\n"),
                 answer.replace("Answering Paragraph", "\nParagraph")):
        assert not detect(text).detected, text
    listed = "\n\n".join(f"Paragraph {i}: It tells of {topic}."
                         for i, topic in enumerate(topics, 1))
    found = detect(listed)
    assert found.pattern_name == "numbered_paragraphs", found
    assert len(found.blocks) == len(topics), found
    print(f"9. a text with {len(topics)} mentions of a paragraph keeps the "
          f"answer to its question, and {len(topics)} numbered ones are a list")


def check_failures(tmp, device):
    data, out = tmp / "mixed.jsonl", tmp / "mixed_out.jsonl"
    partial = Path(f"{out}.partial")
    argv = ("--data", str(data), "--output", str(out), "--device", device)
    good = [{"_id": 17, "context": STORY, "input": "Who dried the volumes?"},
            {"_id": "no question", "context": STORY, "input": None},
            {"_id": None, "context": STORY + " Half a sign: \ud83d",
             "answers": ["\ud83d"]},
            {"_id": "last", "context": STORY, "input": "What came in 1994?"}]
    good = [json.dumps(r) for r in good]
    data.write_text("\n".join(good), encoding="utf-8")
    assert "records failed" not in run(*argv)[1]
    want = out.read_bytes()
    assert [r["_id"] for r in rows(out)] == [17, "no question", "sample_2",
                                             "last"]
    assert not partial.exists()

    bad = (good[3][:90], '{"context": ["one", "two"]}', "[1, 2]", "\udcff")
    lines = [good[0], bad[0], good[1], "", *bad[1:], *good[2:]]
    data.write_text("\ufeff" + "\n".join(lines), encoding="utf-8",
                    errors="surrogateescape")
    said = run(*argv, status=1)[1]
    assert rows(out) == [
        {**r, "_id": "sample_6"} if r["_id"] == "sample_2" else r
        for r in map(json.loads, want.decode("utf-8").splitlines())]
    for line in ("[2/8] line 2 is left out: not JSON (Unterminated string",
                 '[4/8] line 5 is left out: a record whose "context" is not',
                 "[5/8] line 6 is left out: not a JSON object",
                 "[6/8] line 7 is left out: not UTF-8 text",
                 "4 of 8 records failed and are not in the output: line 2, "
                 "line 5, line 6, line 7\n"):
        assert line in said, said

    data.write_text("\n".join(good), encoding="utf-8")
    out.unlink()
    embed, calls = compressor.build_prose_sent_data, []
    for error, status, line in (
            (RuntimeError("no room\nfor it"), 1,
             "[2/4] line 2 is left out: RuntimeError (no room)\n"),
            (KeyboardInterrupt(), 130,
             f"Stopped.\nThe finished records, 1 of 4, are in {partial}\n")):
        def fail(*args):
            calls.append(args)
            if len(calls) == 2:
                raise error
            return embed(*args)

        calls.clear()
        with mock.patch.object(compressor, "build_prose_sent_data", fail):
            said = run(*argv, status=status)[1]
        assert line in said, said
        if status == 1:
            assert [r["_id"] for r in rows(out)] == [17, "sample_2", "last"]
            assert not partial.exists()
            out.unlink()
    assert not out.exists() and rows(partial)[0]["_id"] == 17

    out.write_bytes(want)
    with mock.patch.object(compressor, "build_prose_sent_data",
                           side_effect=RuntimeError("no room " * 99)):
        said = run(*argv, status=1)[1]
    assert "4 of 4 records failed and nothing is written: line 1" in said, said
    assert max(map(len, said.splitlines())) < 250, said
    assert out.read_bytes() == want and not partial.exists()

    for text in ("name,context\nstation,open\n", json.dumps([1]), "\ufeff{"):
        data.write_text(text, encoding="utf-8")
        said = run(*argv, status=1)[1]
        assert f"No record in {data}: line 1 is not " in said, said
        assert out.read_bytes() == want
    assert "No such file" in run("--data", str(tmp / "none.jsonl"),
                                 "--output", str(out), status=1)[1]
    data.write_text(good[0], encoding="utf-8")
    for place in (tmp, data / "out.jsonl"):   # a folder, and in a file
        assert "Cannot write" in run("--data", str(data), "--output",
                                     str(place), "--device", device,
                                     status=1)[1]
    data.write_text(json.dumps({"_id": "Straße", "context": STORY}),
                    encoding="utf-8")
    with contextlib.redirect_stdout(
            io.TextIOWrapper(io.BytesIO(), encoding="ascii")):
        assert salt(list(argv)) == 0
    assert [r["_id"] for r in rows(out)] == ["Straße"]
    with mock.patch("salt.chat.pdfio.read_document",
                    return_value=(STORY + " Half a sign: \ud835", 1)):
        run("--doc", "caf\udce9.txt", "--query", "\udce9?", "--output",
            str(out), "--device", device)
    assert [(r["_id"], r["input"]) for r in rows(out)] == [("caf?.txt", "??")]
    print(f"10. {len(bad)} bad lines of 8 are named and cost none of the "
          f"other {len(good)} records, and a run that stops keeps the finished")


def score(argv, answer="Rome", watch=None):
    """eval.py with a model that says `answer` to everything: its exit
    status, what it said and the {task: first prompt} it was asked. `watch`
    is called with each task before the answers."""
    root, asked = Path(__file__).resolve().parents[1], {}
    spec = importlib.util.spec_from_file_location("ev", root / "eval.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)

    class Model:
        def __init__(self, args):
            pass

        def generate(self, prompts, task):
            asked[task] = prompts[0]
            if watch:
                watch(task)
            return [answer] * len(prompts)

    ev.make_backend = Model
    out, status = io.StringIO(), 0
    with mock.patch.object(sys, "argv", ["eval.py", *map(str, argv)]), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            ev.main()
        except SystemExit as exc:
            status = exc.code
    return status, out.getvalue(), asked


def write_tasks(folder, *tasks, **record):
    folder.mkdir()
    for task in tasks:
        (folder / f"{task}.jsonl").write_text(json.dumps({
            "_id": 17, "context": "Rome is old.", "input": "Which city?",
            "answers": ["Rome"], **record}, ensure_ascii=False),
            encoding="utf-8")


def check_scores_saved(tmp):
    folder = tmp / "scores"
    write_tasks(folder, "2wikimqa", "hotpotqa", "musique", "qasper")
    (folder / "2wikimqa_metadata.jsonl").write_text("{}")
    broken = json.loads((folder / "musique.jsonl").read_text())
    broken["_id"] = "half a sign: \ud83d"
    (folder / "musique.jsonl").write_text(json.dumps(broken))
    written = folder / "eval_all.json"
    before = {}

    def watch(task):
        before[task] = (list(json.loads(written.read_text())["results"])
                        if written.exists() else [])
        if task == "hotpotqa":
            raise RuntimeError("no room")

    status, said, asked = score(["--data-dir", folder, "--verbose"],
                                watch=watch)
    assert status == 1, said
    assert before == {"2wikimqa": [], "hotpotqa": ["2wikimqa"],
                      "musique": ["2wikimqa"],
                      "qasper": ["2wikimqa", "musique"]}, before
    got = json.loads(written.read_text())["results"]
    assert {t: r["score"] for t, r in got.items()} == {
        "2wikimqa": 100, "musique": 100, "qasper": 100}, got
    assert "hotpotqa is not scored, RuntimeError: no room\n" in said, said
    assert f"Not scored: hotpotqa in {folder}\n" in said, said
    assert sorted(p.name for p in folder.glob("*.json*")) == [
        "2wikimqa.jsonl", "2wikimqa_metadata.jsonl", "eval_all.json",
        "hotpotqa.jsonl", "musique.jsonl", "qasper.jsonl"]
    with mock.patch("os.access", return_value=False):
        status, said, asked = score(["--data-dir", folder])
    assert (status, asked) == (1, {}), said
    assert f"Cannot write the scores to {folder}\n" in said, said
    write_tasks(tmp / "plain", "hotpotqa", "lcc", "samsum")
    with mock.patch.dict(sys.modules, rouge=None, fuzzywuzzy=None):
        status, said, asked = score(["--data-dir", tmp / "plain"])
    assert status == 1 and list(asked) == ["hotpotqa"], said
    for task in ("lcc", "samsum"):
        assert f"{task} is not scored, RuntimeError: its score needs a " \
            "package that is not installed. Get it with: pip install -e " \
            "'.[eval]'\n" in said, said
    print(f"11. eval.py wrote the scores of {len(got)} tasks one by one, "
          f"with one in the middle that failed")


def check_scores_by_model(tmp):
    folder, written = tmp / "models", tmp / "models" / "eval_all.json"
    write_tasks(folder, "hotpotqa", "musique")
    argv = ("--data-dir", folder, "--skip-existing", "--model")
    old = {"model": "lab/first", "backend": "vllm", "target": str(folder),
           "kind": "folder", "results": {"hotpotqa": {
               "metric": "qa_f1", "score": 55.5, "n_samples": 1, "n_zero": 0,
               "time_seconds": 1.0, "per_sample": []}}}
    written.write_text(json.dumps(old, indent=2), encoding="utf-8")

    def model_and_scores(path):
        data = json.loads(path.read_text(encoding="utf-8"))
        return data["model"], {t: r["score"]
                               for t, r in data["results"].items()}

    status, said, asked = score([*argv, "lab/first"])
    assert (status, list(asked)) == (0, ["musique"]), said
    assert "Scored already: hotpotqa\n" in said and " 55.50 " in said, said
    first = ("lab/first", {"hotpotqa": 55.5, "musique": 100})
    assert model_and_scores(written) == first

    status, said, asked = score([*argv, "/models/second"], answer="Oslo")
    assert (status, list(asked)) == (0, ["hotpotqa", "musique"]), said
    second = ("/models/second", {"hotpotqa": 0, "musique": 0})
    assert model_and_scores(written) == second
    aside = folder / "eval_all.lab-first.json"
    assert f"The scores of lab/first are now in {aside}\n" in said, said
    assert model_and_scores(aside) == first
    for model, score_shown in (("lab/first", " 55.50 "),
                               ("/models/second", " 0.00 ")):
        status, said, asked = score([*argv, model])
        assert (status, asked) == (0, {}) and score_shown in said, said
        assert "SKIP (exists)" in said, said

    status, said, asked = score(["--data-dir", folder, "--datasets",
                                 "musique", "--model", "lab/first"], "Rome, I")
    assert list(asked) == ["musique"] and "hotpotqa" not in said, said
    assert model_and_scores(written)[1] == {"hotpotqa": 55.5, "musique": 66.67}
    assert model_and_scores(folder / "eval_all.-models-second.json") == second
    assert not aside.exists()   # its scores are in the main file again

    def fail(task):
        if task == "musique":
            raise RuntimeError("no room")

    status, said, asked = score(["--data-dir", folder, "--model",
                                 "lab/first"], watch=fail)
    assert status == 1 and " 66.67 " not in said, said
    assert model_and_scores(written)[1] == {"hotpotqa": 100, "musique": 66.67}
    far = "/a/long/way" * 30
    for model, n in ((far, 2), ("next", 2), (far, 0)):
        assert len(score([*argv, model])[2]) == n, model
    print("12. two models scored one folder, each keeps its own scores, and "
          "only what was missing was scored again")


def check_own_data(tmp, device):
    data, out = tmp / "tickets.jsonl", tmp / "tickets_out.jsonl"
    data.write_text(json.dumps({
        "context": STORY, "input": "When was the storm?", "answers": 1994}))
    run("--data", str(data), "--output", str(out), "--device", device,
        "--token-budget-pct", "0.9")
    rec, = rows(out)
    assert rec["dataset"] == "custom", rec["dataset"]
    status, said, asked = score(["--compressed", out], answer="In 1994")
    assert status == 0 and " 66.67 " in said, said
    prompt = asked["custom"]
    assert rec["context"] in prompt and prompt.endswith(
        "Question: When was the storm?\nAnswer:"), prompt
    saved = json.loads((tmp / "tickets_out_eval.json").read_text())["results"]
    assert list(saved) == ["custom"], saved

    data.write_text(json.dumps({
        "_id": None, "context": STORY, "input": None, "answers": 0}))
    status, said, asked = score(["--compressed", data, "--verbose"], "0")
    assert status == 0 and " 100.00 " in said, said
    assert asked["custom"].endswith("Question: \nAnswer:"), asked

    asked = score(["--compressed", out, "--dataset", "NARRATIVEQA"])[2]
    assert "You are given a story" in asked["narrativeqa"]
    data.write_text(json.dumps({**rec, "dataset": "squad"}))
    status, said, asked = score(["--compressed", data])
    assert (status, asked) == (1, {}) and "with --dataset, such as custom" \
        in said.replace("\n", " "), said
    folder = tmp / "named"
    write_tasks(folder, "hotpotqa")
    for argv, wanted in (
            (["--compressed", out, "--dataset", "vcsum"], "'vcsum'"),
            (["--data-dir", folder, "--datasets", "hotpotqa,hotpot"],
             "'hotpot'")):
        status, said, asked = score(argv)
        assert (status, asked) == (2, {}), said
        said = " ".join(said.split())
        assert f"unknown dataset {wanted}, it can be narrativeqa," in said
        assert "Chinese tasks of LongBench are not supported" in said, said
    status, said, asked = score(["--data-dir", folder, tmp / "nowhere",
                                 "--datasets", "hotpotqa,trec"])
    assert status == 1 and list(asked) == ["hotpotqa"], said
    for path in (folder / "trec.jsonl", tmp / "nowhere" / "trec.jsonl"):
        assert f"No such file: {path}\n" in said, said
    status, said, asked = score(["--compressed", tmp / "typo.jsonl"])
    assert status == 1 and f"No such file: {tmp / 'typo.jsonl'}\n" in said
    assert score(["--data-dir", folder, "--datasets", "hotpotqa, "])[0] == 0
    shutil.copy(out, folder)
    status, said, asked = score(["--data-dir", folder, tmp / "nowhere"])
    assert status == 1 and list(asked) == ["hotpotqa"], said
    assert f"Not named after a dataset: {out.name}. " in said, said
    assert f"No file to score in {tmp / 'nowhere'}\n" in said, said
    print(f"13. a record of no dataset is asked its question, and "
          f"{len(saved)} score of it is kept as 'custom'")


def check_empty_answers(tmp):
    folder = tmp / "quiet"
    write_tasks(folder, "hotpotqa", _id="Köln",
                input="Which city, Köln or Genève?")
    said = score(["--data-dir", folder])[1]
    assert "empty" not in said and "compare" not in said, said
    status, said, asked = score(["--data-dir", folder], answer="\n")
    assert status == 0 and "1 of 1 answers came back empty. The model may " \
        "need another tokenizer" in said, said
    write_tasks(tmp / "bare", "hotpotqa", answers=[])
    said = score(["--data-dir", tmp / "bare"])[1]
    assert "1 of 1 records have no answers to compare with" in said, said
    (tmp / "bare" / "musique.jsonl").write_text("\n")
    status, said, asked = score(["--data-dir", tmp / "bare"])
    assert status == 1 and list(asked) == ["hotpotqa"], said
    assert "musique is not scored, ValueError: no record in the file" in said
    code = ("import locale, runpy, sys, types\n"
            "main = runpy.run_path(sys.argv.pop(1))['main']\n"
            "main.__globals__['make_backend'] = lambda args: "
            "types.SimpleNamespace(generate=lambda *a: ['Rome'])\n"
            "main()\n"
            "print(locale.getpreferredencoding(False))")
    path = Path(__file__).resolve().parents[1] / "eval.py"
    env = {**os.environ, "LC_ALL": "C", "PYTHONUTF8": "0",
           "PYTHONCOERCECLOCALE": "0"}
    done = subprocess.run(
        [sys.executable, "-c", code, str(path), "--verbose", "--data-dir",
         str(folder)], capture_output=True, text=True, env=env)
    assert done.returncode == 0, done.stderr
    assert "hotpotqa: 100.00" in done.stdout, done.stdout
    table = subprocess.run(
        [sys.executable, str(path.parent / "scripts/longbench_categories.py"),
         str(folder)], capture_output=True, text=True, env=env)
    assert " 100.00 " in table.stdout, table.stderr
    print(f"14. empty answers are counted, and a file with other letters is "
          f"read under {done.stdout.split()[-1]}")


def check_download(tmp):
    folder = tmp / "quality"
    text = "\n".join(json.dumps({
        "article_id": i, "article": STORY, "questions": [
            {"question": "When was the storm?", "options": ["1987", "1994"],
             "gold_label": 2}]}) for i in range(3)).encode("utf-8")

    class Answer:
        def __init__(self, breaks):
            self.breaks = breaks

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size):
            yield text[:len(text) // 2]
            if self.breaks:
                raise ConnectionError("the line went dead")
            yield text[len(text) // 2:]

    def fetch(breaks, **kw):
        with mock.patch.dict(sys.modules, requests=mock.Mock(
                get=lambda *a, **k: Answer(breaks))), \
                contextlib.redirect_stdout(io.StringIO()):
            return download_quality.prepare("quality", 2, folder, **kw)

    raw = folder / "quality_raw_dev.jsonl"
    try:
        fetch(breaks=True)
        raise AssertionError("the broken download went through")
    except ConnectionError:
        assert not raw.exists()
    assert len(json.loads(fetch(breaks=False).read_text())) == 2
    assert raw.read_bytes() == text

    (folder / "quality_subset_2.json").unlink()
    for end in ("", "é"):   # cut in a record, and within a letter of it
        raw.write_bytes(text[:len(text) // 2] + end.encode()[:1])
        try:
            fetch(breaks=False)
            raise AssertionError("half a download went through")
        except SystemExit as exc:
            assert "Pass --force to fetch it again" in str(exc), exc
    assert len(json.loads(fetch(breaks=False, force=True).read_text())) == 2
    print(f"15. a download that broke off after {len(text) // 2} of "
          f"{len(text)} bytes is fetched again")


def check_budget(tmp, device):
    data, out = tmp / "budget.jsonl", tmp / "budget_out.jsonl"
    data.write_text("\n".join(json.dumps({"_id": str(i), "context": STORY})
                              for i in range(5)), encoding="utf-8")
    argv = ("--data", str(data), "--output", str(out), "--device", device,
            "--token-budget-pct")
    want = None
    for share in ("0.2", "20", "2e1"):
        run(*argv, share, "--max-samples", "1")
        rec, = rows(out)
        assert rec["compression_stats"]["token_budget_pct"] == 0.2, share
        want = want or rec
        assert rec == want, share
    for share in ("0", "-1", "101", "nan", "a fifth"):
        said = run(*argv, share, status=2)[1]
        assert f"{share!r} is not a share of the text, use 0.2 or 20 for " \
            "20%\n" in said, said

    parse, seen = compressor._parse_record, []
    with mock.patch.object(compressor, "_parse_record",
                           lambda line: seen.append(line) or parse(line)):
        assert len(compressor.load_samples(str(data), 2)) == 2
        assert len(seen) == 2, seen
        for every in (None, 0, -1, 9):
            assert len(compressor.load_samples(str(data), every)) == 5, every

    with mock.patch.object(sys, "argv", ["salt", "--doc", str(tmp / "none.md"),
                                         "--output", str(out)]), \
            contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()):
        try:
            runpy.run_module("salt.compress", run_name="__main__")
        except SystemExit as exc:
            assert exc.code == 1, exc.code
        else:
            raise AssertionError("a missing document ended well")
    print("16. 0.2 and 20 are the same budget, five others are refused, and "
          "two records are read for --max-samples 2")


def check_text(tmp, device):
    doc, out = tmp / "print.txt", tmp / "print_out.jsonl"
    doc.write_text(STORY + "\n\n" + "\n".join(NOTES), encoding="utf-8")
    argv = ("--doc", str(doc), "--query", "Who dried the volumes?",
            "--device", device)
    before = sorted(tmp.iterdir())
    text, said = run(*argv)
    assert sorted(tmp.iterdir()) == before, "a run without --output wrote one"
    assert "COMPRESSION SUMMARY" in said and "Saved" not in said, said
    summary = run(*argv, "--output", str(out))[0]
    rec, = rows(out)
    assert text == rec["context"] + "\n", (text, rec["context"])
    units = set(STORY.replace(". ", ".\n").splitlines()) | set(NOTES)
    assert set(text.splitlines()) <= units and "dried" in text, text
    assert "COMPRESSION SUMMARY" in summary and str(out) in summary
    text, said = run("--doc", str(tmp / "none.txt"), status=1)
    assert text == "" and "none.txt" in said, said
    gone, pipe = os.pipe()
    os.close(gone)
    with open(pipe, "w") as out_of_reach, \
            contextlib.redirect_stderr(io.StringIO()), \
            mock.patch.object(sys, "stdout", out_of_reach):
        assert salt(argv) == 0
    doc.write_text("Die Straße ist gesperrt.", encoding="utf-8")
    kept = io.BytesIO()
    with contextlib.redirect_stderr(io.StringIO()), \
            contextlib.redirect_stdout(io.TextIOWrapper(kept, "ascii")):
        assert salt([*argv, "--token-budget-pct", "1"]) == 0
        assert "Straße" in kept.getvalue().decode(), kept.getvalue()
    said = run("--data", str(out), status=2)[1]
    assert "--data needs --output" in said, said
    assert "one of --data or --doc is required" in run(status=2)[1]
    print(f"17. a document comes out as {len(rec['context'].split())} words of "
          f"text on the standard output")


def check_long_list(tmp, device):
    doc, out = tmp / "members.txt", tmp / "members.jsonl"
    about = "These members are exempt from the yearly fee:"
    names = [f"{first} {last}" for last in (
        "Anders Berg Costa Duarte Engel Farkas Grimm Holm Ivanov Jansen "
        "Kovac Lind").split() for first in (
        "Alba Bruno Clara Dario Elsa Fabio Greta Hugo Irma Jonas Klara Leon "
        "Mara Nils Olga").split()]
    doc.write_text(f"{about} {', '.join(names)}. All other members pay the "
                   f"fee by the end of March. The invoices are sent in "
                   f"January. The next meeting is in October.",
                   encoding="utf-8")
    for pct, least in (("1.0", len(names)), ("0.4", 40)):
        run("--doc", str(doc), "--output", str(out), "--device", device,
            "--query", "Is Olga Lind exempt from the yearly fee?",
            "--token-budget-pct", pct)
        text = rows(out)[0]["context"]
        kept = [name for line in text.splitlines() if "," in line
                for name in line.replace(about, "").strip(" ,.").split(", ")]
        assert about in text and len(kept) >= least, (pct, len(kept), text)
        assert set(kept) <= set(names), set(kept) - set(names)
    for text in ("; ".join(f"{name} (10 mg, before meals, twice a day)"
                           for name in names),
                 json.dumps([{"name": name, "boat": "Mara", "fee": 0}
                             for name in names])):
        units = prepare_text(text, None)[0]
        assert len(units) > 10 and all(
            u.count("(") == u.count(")") and u.count("{") == u.count("}")
            for u in units), units
    print(f"18. {len(kept)} of {len(names)} names in one sentence are left at "
          f"40 percent, under what they are a list of")


STUB_SUITES = """#!/bin/sh
echo "$1" >> "$CALLS"
case "$1" in $SKIP) exit 77 ;; $FAIL) exit 3 ;; esac
"""


def check_verify(tmp):
    """verify.sh with a python of our own in place of the suites."""
    script = Path(__file__).resolve().parent / "verify.sh"
    stub, calls = tmp / "suites" / "python", tmp / "suites" / "calls"
    stub.parent.mkdir()
    for program in (stub, stub.with_name("mkdocs")):
        program.write_text(STUB_SUITES)
        program.chmod(0o755)

    def verify(*areas, code=0, **env):
        calls.write_text("")
        done = subprocess.run(
            ["bash", str(script), *areas], text=True, capture_output=True,
            timeout=60, env={"PATH": "/usr/bin:/bin", "HOME": str(tmp),
                             "SALT_PY": str(stub), "CALLS": str(calls),
                             "DATA_DIR": str(stub.parent), "SKIP": "none",
                             "FAIL": "none", **env})
        assert done.returncode == code, (areas, done.returncode, done.stdout)
        ran = [Path(line).stem.removesuffix("_regression")
               for line in calls.read_text().splitlines()]
        return done.stdout + done.stderr, ran

    said, ran = verify("dedup", "keys")
    assert ran == ["chat_dedup", "chat_keystab"], ran
    assert said.endswith("verify: all green\n"), said
    said, ran = verify("gate", "chat", "gate")
    assert ran[0] == "chat_gate" and ran.count("chat_gate") == 1, ran
    assert "chat_ingest" in ran, ran
    for names in (("dedup", "typo"), ("dedup keys",)):
        said, ran = verify(*names, code=2)
        assert not ran and f"unknown area: {names[-1]}." in said, (ran, said)
    said, ran = verify("mcp", "dedup", SKIP="*mcp*")
    assert len(ran) == 2, ran
    assert said.endswith("verify: green, skipped: mcp server\n"), said
    said, _ = verify("mcp", "keys", SKIP="*mcp*", FAIL="*keystab*", code=1)
    assert said.endswith(
        "verify: FAILED - coverage keys (skipped: mcp server)\n"), said
    said, _ = verify("mcp", SKIP="*mcp*", code=77)
    assert "nothing was tested" in said, said
    said, ran = verify("smoke", code=77)
    assert not ran and "download_longbench.py" in said, (ran, said)
    said, ran = verify("docs")
    assert ran == ["build", "options"], ran
    only = tmp / "elsewhere" / "py"     # the module, and no program beside it
    only.parent.mkdir()
    shutil.copy(stub, only)
    said, ran = verify("docs", SALT_PY=str(only))
    assert ran == ["-m", "-m", "options"], (ran, said)
    print("19. verify.sh runs every area it is given and each suite once, "
          "stops at an unknown name, and says what failed and what was "
          "skipped")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="salt_command_"))
    try:
        check_names(tmp)
        check_run(tmp, args.device)
        check_lines(tmp, args.device)
        check_batch_script(tmp)
        check_no_gpu(tmp)
        check_languages(tmp, args.device)
        check_left_out(tmp, args.device)
        check_whole_text(tmp, args.device)
        check_paragraphs(tmp, args.device)
        check_failures(tmp, args.device)
        check_scores_saved(tmp)
        check_scores_by_model(tmp)
        check_own_data(tmp, args.device)
        check_empty_answers(tmp)
        check_download(tmp)
        check_budget(tmp, args.device)
        check_text(tmp, args.device)
        check_long_list(tmp, args.device)
        check_verify(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS")


if __name__ == "__main__":
    main()
