# -*- coding: utf-8 -*-
"""Regression harness for what is typed or pasted into saltChat.

Pins which part of a message memory is searched with, and how a pasted
text reaches the session. Groups:

  A. THE QUESTION - of a message with at least 40 words of text beside
     it, the questions at its start and its end; all of a message that
     has no such text or asks nothing there. A line of code or an
     address that ends in a question mark asks nothing, and a full stop
     inside a question does not cut it. Memory is searched with the
     question only when it says what it is about, which "why does this
     fail?" and "what do you think?" do not, and the dates of a text
     nobody asks about name no time.
  B. THE SEARCH - real sessions through the chat turn against a fake
     runner: a fact asked for in other words is found with a log above
     or below the question, as it is without the log; what a plan finds
     it still finds with an everyday question beside it; a date in the
     log sets no time window and a date in the question does; a word in
     the log asks for no summary; a message of one line is searched with
     exactly as it stands.
  C. THE INPUTS - of one Enter: a text of several lines is one message
     after the commands and attachments on its first lines; a command
     that takes no text is one only when it stands by itself; @NAME,
     /agent and /offload take all that follows, line breaks kept; a
     message can start with a file path, and a mistyped command or
     worker is still reported; pasted code keeps the indent of its first
     line.
  D. THE PASTE - the real prompt on a pseudo terminal: it asks the
     terminal to mark a paste, a pasted text arrives as one message with
     its line breaks and tabs, also when it is pasted while an answer is
     being written, the next line is a message of its own, an attachment
     that fails costs no question, and /exit leaves with the marks off.
     Skipped where Python has no GNU readline.

Only group B needs the BGE encoder (downloaded to the HF cache on first
use). CPU is the default device; the run takes about half a minute.

Usage:
    python scripts/chat_prompt_regression.py [--device cpu]
"""

import argparse
import io
import json
import os
import re
import select
import shutil
import signal
import sys
import tempfile
import time
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

if not __debug__:
    sys.exit("this harness is assert-based - run it without python -O")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np

from salt.agents.roster import RosterEntry
from salt.chat.asked import (LONG_WORDS, asked_part, dated_part,
                             search_part)
from salt.engine.session_trie import SessionTrie

BGE_MODEL = "BAAI/bge-small-en-v1.5"
FACT = "My uncle Petrit keeps the boat papers in the drawer of the green dresser."
ASKED = "In which piece of furniture are the documents for our vessel?"
LOG = """2026-09-08 10:00:01 pump 3 started and the inlet pressure is normal
2026-09-08 10:04:12 pump 3 reports a high temperature at the outlet
2026-09-08 10:05:40 overview: valve 7 closed, valve 8 closed, valve 9 open
2026-09-08 10:06:03 https://plant.example/status?pump=3 answered with 503
2026-09-08 10:07:55 pump 3 stopped by the protection relay of hall 2"""
CODE = """function charge(client, bills) {
  for (const bill of bills) {
    const ok = client.charge(bill) ?
      true : retry(client, bill);
    log(`bill ${bill.id} of ${bill.date} came back with ${ok}`);
    if (!ok) { failed.push({ id: bill.id, at: "2026-09-08", tries: 1 }); }
  }
  // one request after the other, the next one starts when this one ends
  return failed.length === 0 ?
    null : failed;
}"""


def check_question():
    for line in ("Where are the boat papers?",
                 "We sail on Sunday. Where are the papers?",
                 "word " * (LONG_WORDS - 2) + "or not?",
                 "List what I said in May.\nCan you use bullet points?"):
        assert asked_part(line) == dated_part(line) == line.strip(), line[:60]
        assert search_part(line) is None, line[:60]
    for asked in (ASKED, "What must he take at 8 p.m. according to Dr. Rama?",
                  "Did I tell you on 9 Dec. about the couch?"):
        for text in (f"{LOG}\n\n{asked}", f"{asked}\n{LOG}",
                     f"{asked}\r\n{LOG}", f"{asked}{LOG}",
                     f"{LOG}.\n{asked}"):
            assert asked_part(text) == dated_part(text) == asked, (
                asked_part(text))
            assert search_part(text) == asked, search_part(text)
    typed_on = f"{LOG} Where are the boat papers?"
    assert asked_part(typed_on) == "Where are the boat papers?"
    news = "The city council voted for the new bridge on 8 May. " * 9
    for text in (LOG, news, f"[{LOG}"):
        assert asked_part(f"{ASKED} {text}\n{news}") == ASKED, text[:20]
    for odd in ("Before I call run(): where are the papers?",
                "Which key(s) open the boat house?", "where are the papers ?",
                "Where are the boat papers? \U0001F600",
                "Is it on https://boat.example/papers or did we lose it?"):
        assert asked_part(f"{odd}\n{LOG}") == odd, odd
    long_line = f"{'The survey covers the canal network. ' * 50}{ASKED}"
    assert search_part(long_line) == ASKED, search_part(long_line)
    two = f"Which valve is open?\n{LOG}\nAnd who \"closed the others?\""
    assert asked_part(two) == ('Which valve is open? And who "closed the '
                               'others?"'), asked_part(two)
    middle = f"{LOG}\nWhere is the key?\n{LOG}"
    for text in (middle, CODE, LOG):
        assert asked_part(text) == text and search_part(text) is None, (
            f"a question that is not the user's was taken for it: {text}")
        assert dated_part(text) == "", dated_part(text)
    wish = "Please summarize what I told you in November."
    for text in (f"{wish}\n{LOG}", f"{news}\n{wish}"):
        assert asked_part(text) == text and dated_part(text) == wish, (
            dated_part(text))
    assert dated_part(f"{wish}\n{LOG}\nCan you do that?") == (
        f"{wish} Can you do that?")
    for vague in ("Why does this fail?", "What is it?", "What is wrong here?",
                  "Can you shorten the text above?", "Why?", "Any ideas?",
                  "What do you think?", "Hi, how are you?",
                  "Did I forget something?"):
        text = f"{vague}\n{LOG}"
        assert asked_part(text) == vague and search_part(text) is None, vague
    print("A. question: a text of 40 words or more is parted from the "
          "question above or below it, with or without a space between them, "
          "code and dates in it are not the user's, a line that speaks of the "
          "user may name the time without asking, and a question that says "
          "nothing by itself is searched together with it")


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
        yield "Noted."


def session(root, name, tok, mdl, device, filed_at=None):
    from salt.chat import cli
    args = cli.build_parser().parse_args(["--device", device, "--sync-ingest"])
    trie = SessionTrie(name, cache_dir=root, model_name=BGE_MODEL,
                       budget_pct_default=args.budget_pct)
    rows = [FACT] + [
        f"The {part} of the pump in hall {hall} was {done} by the {who}."
        for hall, who in enumerate(("night crew", "vendor", "new trainee",
                                    "shift leader", "plant doctor"), 1)
        for part, done in (("inlet valve", "closed twice"),
                           ("relay", "tested again"),
                           ("pressure gauge", "swapped"),
                           ("outlet", "cleaned of sand"),
                           ("temperature sensor", "calibrated"),
                           ("motor", "greased and turned"))]
    for i, text in enumerate(rows):
        trie.add_turn(text, "user", tokenizer=tok, model=mdl, device=device,
                      save=False, filed_at=filed_at and filed_at + i)
    return cli.ChatState(args, tok, mdl, _FakeRunner(tok), trie)


def block_after(state, line, **kw):
    from salt.chat import cli
    n = state.trie.n_sentences
    with redirect_stdout(io.StringIO()):
        cli.chat_turn(state, line, **kw)
    content = state.runner.prompts[-1][-1]["content"]
    assert content.endswith(line) and n, "the message itself was changed"
    return content[:-len(line)]


def check_search(tmp, tok, mdl, device):
    from datetime import datetime

    from salt.chat import cli
    from salt.engine.trie_core import embed_query

    below, above = f"{LOG}\n\n{ASKED}", f"{ASKED}\n{LOG}"
    for name, line in (("alone", ASKED), ("below", below), ("above", above)):
        st = session(tmp, f"find_{name}", tok, mdl, device)
        block = block_after(st, line)
        assert FACT in block, (name, block)
    st = session(tmp, "whole", tok, mdl, device)
    drowned = st.trie.compress(
        below, tokenizer=tok, model=mdl, device=device, defer_commit=True,
        query_embedding=embed_query(below, tok, mdl, device))
    assert FACT not in drowned["context"], (
        "the log no longer drowns the question, so this session proves nothing")
    plan = ("Tomorrow we sail out with the vessel and have lunch on the "
            "island.\nThe officer at the lock wants to see the vessel's "
            "documents.\nSo I first go to my relative's house and take them "
            "out of the cupboard there.\nThen we meet at the pier at nine "
            "and Lena brings the blankets.")
    st = session(tmp, "vague", tok, mdl, device)
    for line in (plan, f"{plan}\nWhat do you think?",
                 f"Hi, how are you?\n{plan}"):
        block = block_after(st, line)
        assert FACT in block, (line[-30:], block)

    for line in (ASKED, "We sail on Sunday. Where are the boat papers?"):
        _, vec = cli.branch_query(st, line, cli.turn_switches(st)[0])
        assert np.array_equal(vec, embed_query(line, tok, mdl, device)), line

    at = datetime(2026, 9, 8, 9, 0).timestamp()
    now = datetime(2026, 9, 10, 15, 0).timestamp()
    st = session(tmp, "dates", tok, mdl, device, filed_at=at)
    for line in (f"Which crew worked on the relay?\n{LOG}",
                 f"Tell me which crew worked on the relay.\n{LOG}"):
        block_after(st, line, filed_at=now)
        assert st.last_when is None, ("a date in the log set the time",
                                      st.last_when)
    block_after(st, f"{LOG}\nWho tested the relay on 8 September 2026?", filed_at=now)
    assert st.last_when and st.last_when["label"] == "8 September 2026", st.last_when
    st.summary_mode = "auto"
    block_after(st, above, filed_at=now)
    assert not st.last_summary, ("a word in the log asked for a summary", st.last_summary)
    for line in (f"Can you give me an overview of the repairs?\n{LOG}",
                 f"Summarize the log below.\n{LOG}",
                 f"Summarize what I told you.\n{LOG}\nCan you do that?"):
        block_after(st, line, filed_at=now)
        assert st.last_summary, ("a request for a summary was missed", line[:40])
    print("B. search: a fact asked for in other words is found with a log above "
          "or below the question, a plan finds what it found with a greeting or "
          "\"what do you think?\" beside it, dates and words in the log set no "
          "time and ask for no summary, and a line is searched with as it "
          "stands")


def check_inputs():
    from salt.chat import cli
    got = []

    def files(*key):
        return lambda state, *a, **kw: got.append((*key, *a))

    state = SimpleNamespace(
        agent_mode=False, personas=None, roster=SimpleNamespace(
            entries=[SimpleNamespace(name="coder"),
                     SimpleNamespace(name="planner")]))
    code = "def f(x):\n\treturn x\n\nprint(f(2))"

    def sent(text):
        got.clear()
        out = io.StringIO()
        with redirect_stdout(out):
            stays = all(cli.handle_input(state, p) for p in cli.typed_parts(text))
        return list(got), stays, out.getvalue()

    with mock.patch.multiple(
            cli, handle_salt_at=files("file"), handle_attach_at=files("whole"),
            worker_turn=files("worker"), chat_turn=files("chat"),
            run_agent_turn=files("plan"), run_offload=files("offload"),
            print_stats=files("stats")):
        for text, want in (
                ("one line", [("chat", "one line")]),
                (f"What does this print?\n{code}",
                 [("chat", f"What does this print?\n{code}")]),
                ("salt@a.txt\nattach@b.txt\n\nWhat do they say?\nBriefly.",
                 [("file", "salt@a.txt"), ("whole", "attach@b.txt"),
                  ("chat", "What do they say?\nBriefly.")]),
                ("salt@a.txt\nsalt@b.txt",
                 [("file", "salt@a.txt"), ("file", "salt@b.txt")]),
                ("/stats\nhello", [("stats",), ("chat", "hello")]),
                ("/clear the cache first\nthen restart it",
                 [("chat", "/clear the cache first\nthen restart it")]),
                ("Rewrite this:\n/exit is what I typed\n/clear",
                 [("chat", "Rewrite this:\n/exit is what I typed\n/clear")]),
                ("/etc/hosts\n/etc/passwd\nwhat are these?",
                 [("chat", "/etc/hosts\n/etc/passwd\nwhat are these?")]),
                ("/etc/hosts what is this for?",
                 [("chat", "/etc/hosts what is this for?")]),
                ("/etc is full, why?", [("chat", "/etc is full, why?")]),
                ("/clear the cache first, is that right?",
                 [("chat", "/clear the cache first, is that right?")]),
                ("salt@a.txt\n/exit closed my session, why?",
                 [("file", "salt@a.txt"),
                  ("chat", "/exit closed my session, why?")]),
                ("\n\tif x:\n\t\tprint(x)\n",
                 [("chat", "\tif x:\n\t\tprint(x)")]),
                ("  one line ", [("chat", "one line")]),
                (f"@coder fix it\n{code}", [("worker", f"@coder fix it\n{code}")]),
                (f"@planner why?\n{code}",
                 [("worker", f"@planner why?\n{code}")]),
                ("@property only", [("worker", "@property only")]),
                (f"/agent compare\n{code}", [("plan", f"compare\n{code}")]),
                (f"/offload @coder fix it\n{code}",
                 [("offload", f"fix it\n{code}", "coder")]),
                (f"/offload fix it\n{code}", [("offload", f"fix it\n{code}", None)])):
            assert sent(text) == (want, True, ""), (text, sent(text))
        assert sent("salt@a.txt\n/exit\nnever sent") == (
            [("file", "salt@a.txt")], False, "")
        decorated = f"@property\n{code}"
        seen, _, said = sent(decorated)
        assert seen == [("chat", decorated)] and "'property'" in said, said
        state.roster = None
        assert sent(decorated) == ([("chat", decorated)], True, "")
        for text in ("/sclear", "/sclear now", "/etc/hosts"):
            seen, stays, said = sent(text)
            assert (seen, stays) == ([], True) and "Unknown command" in said, (text, said)

    def handle(state, name):
        got.append(name)
        return SimpleNamespace(
            name=name, cfg={}, opened=lambda: SimpleNamespace(),
            entry=RosterEntry(name=name, alias="coder", role="worker"))

    with mock.patch.multiple(cli, offload_handle=handle, chat_turn=files()):
        for line, want in (("@coder fix\nthis", ["coder", ("fix\nthis",)]),
                           ("@ go on", ["", ("go on",)])):
            got.clear()
            cli.worker_turn(state, line)
            assert got == want, got
    print("C. inputs: several lines are one message after the commands and "
          "attachments on the first of them, a task keeps its line breaks, a "
          "message can start with a file path or a command that takes no "
          "text, and a mistyped command or worker is reported")


CHILD = """
import json, sys, time
sys.path.insert(0, sys.argv[1])
from types import SimpleNamespace
from salt.chat import cli
def turn(state, text):
    print("GOT " + json.dumps(text) + " END", flush=True)
    time.sleep(2 * (text == "slow"))
def locked(state, text):
    raise PermissionError("no entry")
cli.settle = lambda state: None
cli.chat_turn, cli.handle_attach_at = turn, locked
cli.repl(SimpleNamespace(agent_mode=False, personas=None, roster=None))
print("LEFT")
"""


def check_paste():
    try:
        import pty
        import readline
        import termios
    except ImportError:
        print("D. paste: SKIPPED, no pseudo terminal or no readline here")
        return
    if "libedit" in (readline.__doc__ or ""):
        print("D. paste: SKIPPED, this Python has libedit in place of GNU readline")
        return
    from salt.chat import cli
    with mock.patch.dict(os.environ, TERM="dumb"), \
            mock.patch.object(readline, "parse_and_bind") as bind:
        cli._setup_completion()
        assert not any("paste" in str(c) for c in bind.mock_calls), (
            "a terminal that knows no marks was asked for them")
    env = dict(os.environ, TERM="xterm-256color", INPUTRC=os.devnull)
    pid, fd = pty.fork()
    if pid == 0:
        os.execve(sys.executable,
                  [sys.executable, "-c", CHILD, str(REPO)], env)
    raw, at = b"", 0

    def wait(needle, seconds=90):
        nonlocal raw, at
        end = time.monotonic() + seconds
        while raw.find(needle, at) < 0:
            assert time.monotonic() < end, (needle, raw[at:][-2000:])
            if select.select([fd], [], [], 0.2)[0]:
                try:
                    raw += os.read(fd, 65536)
                except OSError:
                    break
        assert raw.find(needle, at) >= 0, (needle, raw[at:][-2000:])
        at = raw.find(needle, at) + len(needle)

    def message():
        start = at
        wait(b" END")
        sent = raw[start:at]
        return json.loads(re.sub(rb"[\r\n]", b"", sent[sent.rindex(b"GOT ") + 4:-4]))

    try:
        wait(b"you> ")
        assert b"\x1b[?2004h" in raw, "the prompt never asked the terminal to mark a paste"
        text = "Why does this fail?\n  File \"app.py\", line 3\n\timport yaml\n/exit\ndone"
        os.write(fd, b"\x1b[200~" + text.replace("\n", "\r").encode() + b"\x1b[201~")
        os.write(fd, b"\r")
        assert message() == text
        wait(b"you> ")
        os.write(fd, b"and now?\r")
        assert message() == "and now?"
        wait(b"you> ")
        os.write(fd, b"slow\r")
        assert message() == "slow"
        os.write(fd, b"\x1b[200~" + text.encode() + b"\x1b[201~\r")
        assert message() == text, "a paste during an answer came in lines"
        wait(b"you> ")
        os.write(fd, b"slow\r")
        assert message() == "slow"
        article = "The harbour library opened in the spring of 1987. " * 130
        os.write(fd, b"\x1b[200~" + article.encode() + b"\x1b[201~\r")
        assert message().strip() == article.strip(), (
            "a long line pasted during an answer was cut")
        wait(b"you> ")
        os.write(fd, b"\x1b[200~attach@a.txt\rWhat does it say?\x1b[201~\r")
        wait(b"PermissionError")
        assert message() == "What does it say?"
        wait(b"you> ")
        os.write(fd, b"/exit\r")
        wait(b"LEFT")
        assert raw.rindex(b"\x1b[?2004l") > raw.rindex(b"\x1b[?2004h"), (
            "the terminal was left marking pastes")
        assert termios.tcgetattr(fd)[3] & termios.ICANON, (
            "the terminal was left reading single keys")
    finally:
        os.kill(pid, signal.SIGKILL)
        os.close(fd)
        os.waitpid(pid, 0)
    print("D. paste: the prompt asks the terminal to mark a paste, a pasted "
          "text arrives as one message with its line breaks and tabs, also "
          "while an answer is written and with a line of 6,500 characters, "
          "what is typed next is a message of its own, and an attachment "
          "that fails costs no question")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    check_question()

    from salt.engine.compressor import load_bge
    print(f"Loading BGE encoder {BGE_MODEL} on {args.device} ...")
    tok, mdl = load_bge(BGE_MODEL, args.device)
    tmp = Path(tempfile.mkdtemp(prefix="salt_prompt_regression_"))
    try:
        check_search(tmp, tok, mdl, args.device)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    check_inputs()
    check_paste()
    print("PASS")


if __name__ == "__main__":
    main()
