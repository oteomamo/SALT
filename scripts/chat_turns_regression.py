# -*- coding: utf-8 -*-
"""Regression harness for scripted runs (--turns).

Drives a small scripted file through the real chat path against a fake
runner that answers from a script and keeps every prompt, with the
sessions kept under a temporary directory. Groups:

  A. PARSING - --turns-mode is off the parser with its two values and
     its default, and an item id is made safe and unique as a session
     name.
  B. CONVERSATION MODE - the default: every item enters the one launch
     session, the memory builds across them (a later turn's prompt
     carries an earlier item's words), and the rows carry the shipped
     keys, the session among them.
  C. INDEPENDENT MODE - every item runs in a fresh session named after
     the launch id and its own, no later prompt carries an earlier
     item's words, every row names its session, a document is attached
     to the session of the item after it and to no other, a repeated id
     or a run repeated under the same id never resumes an earlier
     memory, and each session persists on disk under its own id. On
     --turns-resume an item that is asked again gets a fresh session
     and the document of an answered one is not attached again.
  D. LONG RUNS - every turn prints its time and an ETA on the error
     stream and never in the transcript, a failing turn
     writes its row with the error and the run goes on, the line that
     says so counts from 1 like the header, --turns-resume
     keeps the file, skips the items it already answers, retries a
     failed one and never skips a document, a launch that names no
     session goes on in the one the rows name, says so when the memory
     of the skipped items is missing and stops when they name several,
     and --turns-timeout sets the served client's stall timeout or says
     it does not apply.
  E. RICHER ROWS - every row carries the turn's seconds, the prompt
     tokens and the engine stats as the runner left them for that turn
     and never a previous one, a thinking model's reasoning lands under
     `think` while the answer holds only what it said and memory holds
     the answer alone, the ledger counts that reasoning beside its usage
     keys, which stay as they were, on a folder an earlier version wrote
     as well, and loses no turn behind a line that a crash cut, and an
     item's other fields ride along under `item` while a bare string item
     carries none.
  F. SCORING - the comparison ignores case, markup, punctuation and
     articles and keeps a decimal point and a minus sign, the three
     rules fire in order and the row names the one that did, an answer
     that labels what it settled on is judged by that alone, the choice
     A is no article, a wrong answer that names the right letter stays
     wrong while one that explains itself after a right one stays
     right, a reference in a script without spaces between words is
     found inside a sentence, a list of references accepts any, an item
     with a reference gains gold and a verdict while one without gains
     nothing, the reference never repeats under `item`, an explicit
     field wins over a common key, a failed turn is not judged but
     counted apart until its retry replaces it, and the run ends with
     the count overall and per category on the error stream, without an
     output file as well.
  G. TEMPLATING - a template's fields are read in order of first use
     and one that does not parse or names no field is refused, a chat
     item's message is composed from its fields with \\n as a line
     break while a bare string, a document, an offload and an agent
     line stay as they are, a field the template used never repeats
     under `item` and is never the reference, an item lacking a field
     the template names, or whose field its format does not fit, stops
     the load, the composed message is what the model sees and what the
     row says, and the launch refuses the template beside
     --turns-field.
  H. TEMPLATE-OPENED THINKING - a `<think>` in a user line or a memory
     excerpt never cuts a plain template's answer, a template that opens
     the block itself has a capped reply with no closer kept out of
     memory and the tail with one hint line, the reasoning under `think`
     either way, the check follows the entry's template settings and is
     asked once per tokenizer and settings.
  I. HOW A REPLY ENDED - one that filled its token limit is kept and
     gets one line naming the limit and the flag that raises it, or the
     roster entry when a worker gave it, the ledger marks it, and one
     that ended by itself or was interrupted gets no such line.
  J. CONTROL CODES - what a model says reaches the terminal with its line
     breaks and tabs and with nothing else a terminal would obey, be it a
     reply, a worker's answer or a line of a planned turn, and a reply is
     kept that way.
  K. BACKGROUND WRITER - with the default writer a run of separate items
     changes its session only once the last one is written, every session
     on disk holds its question and its reply, and one that could not be
     stored is reported.
  L. CTRL-C - it ends the run with the turn it cuts, whether a reply was
     being written, a planned turn waited for its helpers or the run was
     between two turns, that turn's row keeps what was written and says
     it was interrupted, and --turns-resume asks it again.
  M. ITEMS WITHOUT AN ANSWER - a row says when its reply was cut, one cut
     at the token limit stays an answer, one that ended inside its
     reasoning, came back empty or was handed to a worker that failed
     carries the reason and no verdict, resume asks exactly those again,
     items that share an id stay apart by their place, and a file an
     earlier version wrote resumes the same way.
  N. DOCUMENTS AND THE EXIT STATUS - --doc reaches the session of every
     independent item and is encoded once, a document line that cannot be
     attached says why in its row and an independent item is not asked
     without its document, a --doc file that cannot be attached stops the
     run before the first question and a missing one before the model
     loads, and the run ends with status 1 and a line counting what was
     not done, or with 0 and no such line.
  O. THE OUTPUT FILE - its folder is made, and before the model loads a
     run stops at a file that already holds something, naming both ways
     on, at a path it cannot write and at --turns-resume on a file that
     is no run of its own, which all stay as they were. Two runs that
     write to one file lose no row of each other. A question and an answer
     may hold a U+2028 and a field half an emoji, and a row that a crash
     cut is asked again without taking the next one with it.

Needs the BGE encoder (downloaded to the HF cache on first use). CPU is
the default device; the run takes about a minute.

Usage:
    python scripts/chat_turns_regression.py [--device cpu]
"""

import argparse
import io
import json
import shutil
import sys
import tempfile
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from salt.engine.session_trie import SessionTrie

if not __debug__:
    sys.exit("run without -O: this harness is assert-based")

BGE_MODEL = "BAAI/bge-small-en-v1.5"
BASE = "turns_base"
ROW_KEYS = {"id", "turn", "question", "answer", "seconds", "prompt_tokens",
            "engine", "conversation"}
ITEMS = [
    {"id": "zeppelin", "puzzle": "The zeppelin mooring mast in Lakehurst "
                                  "needs a new hydrogen manifold gasket. "
                                  "Which material suits it?"},
    {"id": "sourdough/loaf 2", "puzzle": "My sourdough starter doubled in "
                                          "six hours. Is it ready to bake?"},
    {"id": "zeppelin", "puzzle": "How long does a nitrile gasket last on "
                                  "a mooring mast?"},
]
DOC_TEXT = ("The garden irrigation system uses a drip line on each "
            "vegetable bed. A timer valve opens the drip line for twenty "
            "minutes at dawn. Rain sensors pause the schedule after heavy "
            "rainfall. The pump pressure stays near two bar.")
CHATML = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}"
          "<|im_end|>\n{% endfor %}{% if add_generation_prompt %}"
          "<|im_start|>assistant\n")
PLAIN_TEMPLATE = CHATML + "{% endif %}"
ALWAYS_TEMPLATE = CHATML + "<think>\n{% endif %}"
TOGGLE_TEMPLATE = CHATML + ("{% if enable_thinking is defined and "
                            "enable_thinking is false %}<think>\n\n</think>"
                            "\n\n{% else %}<think>\n{% endif %}{% endif %}")
SELF_TEMPLATE = CHATML + ("{% if enable_thinking is defined and "
                          "enable_thinking is false %}<think>\n\n</think>"
                          "\n\n{% endif %}{% endif %}")


class _FakeRunner:
    kind = "fake"

    def __init__(self, tokenizer, fail_on=None, replies=None):
        self.tokenizer = tokenizer
        self.alias = "fake"
        self.cfg = {"alias": "fake", "hf_id": "test/fake", "path": "-"}
        self.max_input_len = 4096
        self.last_prompt_tokens = None
        self.last_engine_stats = None
        self.prompts = []
        self.fail_on = fail_on
        self.replies = replies
        self.interrupt_on = self.on_ask = None
        self.finish_reason, self.reply_limit = None, 512

    def input_budget(self, max_new_tokens=None):
        return self.max_input_len

    def stream_chat(self, messages, **overrides):
        self.prompts.append(json.loads(json.dumps(messages)))
        if self.on_ask:
            self.on_ask(len(self.prompts))
        if self.fail_on == len(self.prompts):
            raise RuntimeError("the server went quiet")
        if self.interrupt_on == len(self.prompts):
            yield "The first half"
            raise KeyboardInterrupt
        self.last_prompt_tokens = 7 * len(self.prompts)
        self.last_engine_stats = {"engine_backend": "fake"}
        if self.replies:
            reply = self.replies[(len(self.prompts) - 1) % len(self.replies)]
            if isinstance(reply, tuple):
                reply, self.finish_reason = reply
            yield reply
            return
        yield f"noted point {len(self.prompts)}."

    def unload(self):
        pass


def make_state(tmp, tok, mdl, device, flags=(), fail_on=None, replies=None,
               sync=True):
    from salt.chat import cli
    args = cli.build_parser().parse_args(
        ["--device", device, "--conversation-id", BASE,
         *(["--sync-ingest"] if sync else []), *flags])
    trie = SessionTrie(BASE, cache_dir=tmp, model_name=BGE_MODEL,
                       budget_pct_default=args.budget_pct)
    return cli.ChatState(args, tok, mdl, _FakeRunner(tok, fail_on, replies),
                         trie)


def write_items(tmp, items, name="turns.json"):
    p = tmp / name
    p.write_text(json.dumps(items), encoding="utf-8")
    return p


def read_rows(path):
    return [json.loads(l) for l in
            path.read_text(encoding="utf-8").splitlines()]


def launch(root, tok, mdl, *argv, **runner):
    """One whole launch with only the models stood in for: its exit
    status, both streams, and the runner, None when none was loaded."""
    from salt.chat import cli
    made = []

    def make_runner(*args, **kwargs):
        made.append(_FakeRunner(tok, **runner))
        return made[0]

    entry = {"alias": "fake", "hf_id": "test/fake", "path": "-",
             "downloaded": True, "gen": {}}
    out, err = io.StringIO(), io.StringIO()
    with mock.patch.multiple(
            cli, SESSIONS_DIR=root, LEAVE_SIGNALS=[],
            leave_on_signals=lambda: None, load_bge=lambda *a: (tok, mdl),
            list_models=lambda: [entry], make_runner=make_runner), \
            redirect_stdout(out), redirect_stderr(err):
        code = cli.main(["--device", "cpu", *map(str, argv)])
    return code, out.getvalue(), err.getvalue(), made[0] if made else None


def prompt_text(messages):
    return "\n".join(m["content"] for m in messages)


def check_parsing():
    from salt.chat import cli
    assert cli.TURNS_MODES == ("conversation", "independent")
    p = cli.build_parser()
    assert p.parse_args([]).turns_mode == "conversation"
    assert p.parse_args(["--turns-mode", "independent"]).turns_mode == "independent"
    sessions = cli.SESSIONS_DIR
    with tempfile.TemporaryDirectory() as root:
        cli.SESSIONS_DIR = Path(root)
        try:
            names = [cli.item_session_id("run", label) for label in (
                "zeppelin", "sourdough/loaf 2", "zeppelin", 7, "...",
                "\u6771\u4eac", "\u5927\u962a", "x" * 300)]
        finally:
            cli.SESSIONS_DIR = sessions
    assert names == ["run-zeppelin", "run-sourdough_loaf_2", "run-zeppelin-2",
                     "run-7", "run-item", "run-item-2", "run-item-3",
                     "run-" + "x" * 80], names
    for cid in names:
        assert cli.valid_session_id(cid), cid
    with tempfile.TemporaryDirectory() as root:
        marked = Path(root) / "turns.jsonl"      # as Windows programs save it
        marked.write_text('{"id": "a", "question": "One?"}\n', "utf-8-sig")
        assert [t.text for t in cli.load_turns(marked)] == ["One?"]
    print("A. parsing: the mode and its default are on the parser, and an "
          "item id becomes a safe, unique session name")


def run(tmp, tok, mdl, device, items, mode="conversation", label="run",
        resume=False, fail_on=None):
    from salt.chat import cli
    root = tmp / label
    root.mkdir(exist_ok=True)
    sessions, cli.SESSIONS_DIR = cli.SESSIONS_DIR, root
    try:
        state = make_state(root, tok, mdl, device, ["--turns-mode", mode],
                           fail_on=fail_on)
        out = root / "out.jsonl"
        if not resume:
            out.unlink(missing_ok=True)
        with redirect_stdout(io.StringIO()):
            cli.run_turns(state, cli.load_turns(write_items(root, items)),
                          str(out), mode=mode, resume=resume)
        rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
        return state, rows, root
    finally:
        cli.SESSIONS_DIR = sessions


def check_conversation(tmp, tok, mdl, device):
    state, rows, root = run(tmp, tok, mdl, device, ITEMS, label="conv")
    assert [set(r) for r in rows] == [ROW_KEYS] * 3, rows
    assert state.trie.conversation_id == BASE
    assert state.trie.n_turns == 6, state.trie.n_turns
    third = prompt_text(state.runner.prompts[2])
    assert "hydrogen manifold gasket" in third, (
        "the third turn's prompt carries no memory of the first item")
    assert "SALT memory" not in third, "a block repeats the latest messages"
    assert sorted(p.name for p in root.iterdir() if p.is_dir()) == [BASE], (
        sorted(p.name for p in root.iterdir()))
    print("B. conversation mode: one session, memory builds across the "
          "items, rows carry the shipped keys and name the session")


def check_independent(tmp, tok, mdl, device):
    state, rows, root = run(tmp, tok, mdl, device, ITEMS, "independent",
                            label="indep")
    assert [r["conversation"] for r in rows] == [
        f"{BASE}-zeppelin", f"{BASE}-sourdough_loaf_2", f"{BASE}-zeppelin-2"], rows
    assert all(set(r) == ROW_KEYS for r in rows), rows
    for msgs in state.runner.prompts[1:]:
        text = prompt_text(msgs)
        assert "hydrogen manifold gasket" not in text, (
            "a later item's prompt carried the first item's words")
    assert state.trie.conversation_id == f"{BASE}-zeppelin-2"
    assert state.trie.n_turns == 2, state.trie.n_turns
    dirs = sorted(p.name for p in root.iterdir() if p.is_dir())
    for cid in (f"{BASE}-zeppelin", f"{BASE}-sourdough_loaf_2",
                f"{BASE}-zeppelin-2"):
        assert cid in dirs, dirs
        assert not (root / cid).stat().st_mode & 0o077, "open to other accounts"
    # the same run once more opens none of the sessions the first one left
    state, rows, root = run(tmp, tok, mdl, device, ITEMS, "independent",
                            label="indep")
    assert [r["conversation"] for r in rows] == [
        f"{BASE}-zeppelin-3", f"{BASE}-sourdough_loaf_2-2",
        f"{BASE}-zeppelin-4"], rows
    assert not any("noted point" in prompt_text(m)
                   for m in state.runner.prompts), (
        "a repeated run was shown the answers of the first one")
    # a document rides into the item after it and no further
    doc = root / "notes.txt"
    doc.write_text(DOC_TEXT, encoding="utf-8")
    items = [{"id": "a", "doc": str(doc)},
             {"id": "b", "puzzle": "When does the timer valve open the drip line?"},
             {"id": "c", "puzzle": "What is a good hydration for a first dough?"}]
    state, rows, root = run(tmp, tok, mdl, device, items, "independent",
                            label="indep_doc")
    assert [r.get("kind", "chat") for r in rows] == ["doc", "chat", "chat"], rows
    assert rows[0]["conversation"] == rows[1]["conversation"] == f"{BASE}-a", rows
    assert rows[2]["conversation"] == f"{BASE}-c", rows
    first, second = state.runner.prompts
    assert "drip line" in prompt_text(first), "the document did not reach the item after it"
    assert "drip line" not in prompt_text(second), "the document leaked into the next item"
    # resumed, an answered item's document stays where it is, and an item
    # asked again starts from nothing again
    _, rows, _ = run(tmp, tok, mdl, device, items, "independent",
                     label="indep_doc", fail_on=2)
    assert "error" in rows[2] and rows[2]["conversation"] == f"{BASE}-c-2", rows
    state, rows, root = run(tmp, tok, mdl, device, items, "independent",
                            label="indep_doc", resume=True)
    assert len(state.runner.prompts) == 1 and len(rows) == 4, rows
    assert rows[3]["id"] == "c" and rows[3]["conversation"] == f"{BASE}-c-3", rows
    assert not (root / f"{BASE}-a-3").exists(), "a document was attached for nothing"
    print("C. independent mode: a fresh session per item named after the "
          "launch and item ids, no memory across items, rows name their "
          "session, a document rides into the item after it only, neither "
          "a repeated id, a repeated run nor a resumed one opens an "
          "earlier item's memory, sessions persist")


def check_long_runs(tmp, tok, mdl, device):
    from salt.chat import cli
    root = tmp / "long"
    root.mkdir()
    sessions, cli.SESSIONS_DIR = cli.SESSIONS_DIR, root
    try:
        out = root / "out.jsonl"
        turns = cli.load_turns(write_items(root, ITEMS))
        # a failing second turn: its row carries the error, the run goes on
        state = make_state(root, tok, mdl, device, fail_on=2)
        buf, err = io.StringIO(), io.StringIO()
        with redirect_stdout(buf), redirect_stderr(err):
            cli.run_turns(state, turns, str(out))
        rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
        assert [r["answer"] is None for r in rows] == [False, True, False], rows
        assert rows[1]["error"].startswith("RuntimeError: the server went quiet"), rows[1]
        assert "error" not in rows[0] and "error" not in rows[2], rows
        text = err.getvalue()
        assert text.count("ETA") == 3 and "elapsed" in text, text
        assert "ETA" not in buf.getvalue(), "progress leaked into the transcript"
        state.trie.save()
        # resume: the answered items are skipped, the failed one runs again
        state = make_state(root, tok, mdl, device)
        with redirect_stdout(io.StringIO()) as buf:
            cli.run_turns(state, turns, str(out), resume=True)
        rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 4 and len(state.runner.prompts) == 1, (rows, state.runner.prompts)
        assert rows[3]["id"] == "sourdough/loaf 2" and rows[3]["answer"], rows[3]
        assert buf.getvalue().count("skipped, answered in an earlier run") == 2
        assert cli.answered_turns(str(out), {"zeppelin"}) == {
            ("id", "zeppelin", 0), ("id", "zeppelin", 2),
            ("id", "sourdough/loaf 2")}
        # without --turns-resume every item runs, and no row goes for it
        state = make_state(root, tok, mdl, device)
        with redirect_stdout(io.StringIO()):
            cli.run_turns(state, turns, str(out))
        rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 7 and len(state.runner.prompts) == 3
        # a document is never skipped on resume
        doc = root / "notes.txt"
        doc.write_text(DOC_TEXT, encoding="utf-8")
        items = [{"id": "a", "doc": str(doc)}, {"id": "b", "puzzle": "When does the timer valve open?"}]
        out2 = root / "out2.jsonl"
        state = make_state(root, tok, mdl, device)
        with redirect_stdout(io.StringIO()):
            cli.run_turns(state, cli.load_turns(write_items(root, items, "t2.json")), str(out2))
        state = make_state(root, tok, mdl, device)
        with redirect_stdout(io.StringIO()) as buf:
            cli.run_turns(state, cli.load_turns(write_items(root, items, "t2.json")), str(out2), resume=True)
        assert "attach>" in buf.getvalue() and buf.getvalue().count("skipped") == 1
        # a launch that names no session goes on in the one the rows name
        script, out3 = write_items(root, ITEMS, "t3.json"), root / "out3.jsonl"
        again = ("--turns", script, "--turns-out", out3, "--turns-resume")
        launch(root, tok, mdl, *again[:4], fail_on=2)
        _, said, err, runner = launch(root, tok, mdl, *again)
        rows = read_rows(out3)
        assert len(rows) == 4 and len({r["conversation"] for r in rows}) == 1, rows
        assert "Resumed session" in said and "note" not in err, (said, err)
        assert "hydrogen manifold gasket" in prompt_text(runner.prompts[0]), (
            "the resumed run had forgotten the items it skipped")
        # rows of an earlier version name none, rows of several sessions stop
        for row, cid in zip(rows, ("one", "one", "two", "one")):
            row["conversation"] = cid
        out3.write_text("".join(json.dumps(r) + "\n" for r in rows))
        code, _, err, runner = launch(root, tok, mdl, *again)
        assert code == 1 and runner is None and "name 2 sessions" in err, err
        for row in rows:
            del row["conversation"]
        out3.write_text("".join(json.dumps(r) + "\n" for r in rows[:2]))
        _, _, err, runner = launch(root, tok, mdl, *again)
        assert len(runner.prompts) == 2 and "asked without them" in err, err
        # an item without an id is named by the number the header gives it
        state = make_state(root, tok, mdl, device, fail_on=2)
        with redirect_stdout(io.StringIO()) as buf:
            cli.run_turns(state, cli.load_turns(write_items(root, ["One?", "Two?"], "t4.json")))
        assert "=== turn 2/2 [2] ===" in buf.getvalue(), buf.getvalue()
        assert "[turn 2 failed: the server went quiet]" in buf.getvalue(), buf.getvalue()
        # the stall timeout reaches a served client and is declined elsewhere
        state = make_state(root, tok, mdl, device)
        state.runner.read_timeout = None
        with redirect_stdout(io.StringIO()):
            cli.run_turns(state, turns[:1], None, timeout=7.5)
        assert state.runner.read_timeout == 7.5
        state = make_state(root, tok, mdl, device)
        with redirect_stdout(io.StringIO()) as buf:
            cli.run_turns(state, turns[:1], None, timeout=7.5)
        assert "does not apply" in buf.getvalue(), buf.getvalue()
        assert cli.clock(59) == "59s" and cli.clock(61) == "1m 01s" and cli.clock(3725) == "1h 02m"
        p = cli.build_parser()
        assert p.parse_args([]).turns_timeout is None and not p.parse_args([]).turns_resume
        assert p.parse_args(["--turns-timeout", "30", "--turns-resume"]).turns_resume
        assert cli.main(["--turns-timeout", "-1"]) == 1
        assert cli.main(["--turns-resume"]) == 1
    finally:
        cli.SESSIONS_DIR = sessions
    print("D. long runs: every turn reports time and ETA, a failing turn "
          "keeps its row with the error, is named by the number in its "
          "header and the run goes on, resume skips "
          "answered items and retries the failed one and never a document, "
          "and goes on in the session the rows name, "
          "the stall timeout reaches a served client and is declined "
          "elsewhere, and the launch checks refuse a bad timeout or a "
          "resume without an output file")


def check_richer_rows(tmp, tok, mdl, device):
    from salt.agents import protocol
    from salt.chat import cli
    assert protocol.think_text("<think>\nplan a\n</think>\nfinal") == "plan a"
    assert protocol.think_text("no reasoning here") == ""
    assert protocol.think_text("<think>a<think>b</think>c</think>d") == "abc"
    assert protocol.think_text("<think>ran out of room") == "ran out of room"
    assert protocol.reply_text("<think>\nplan a\n</think>\nfinal") == "final"
    root = tmp / "rich"
    root.mkdir()
    sessions, cli.SESSIONS_DIR = cli.SESSIONS_DIR, root
    try:
        items = [{"id": "p1", "category": 256, "split": "dev",
                  "puzzle": "Which gasket suits a hydrogen manifold?"},
                 "A bare question about sourdough hydration."]
        replies = ["<think>\nnitrile resists hydrogen embrittlement better than "
                   "the other elastomers on the list\n</think>\nA nitrile gasket "
                   "suits a hydrogen manifold on a mooring mast.",
                   "Seventy percent hydration suits a sourdough loaf like that."]
        state = make_state(root, tok, mdl, device, replies=replies)
        out = root / "out.jsonl"
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            cli.run_turns(state, cli.load_turns(write_items(root, items)), str(out))
        rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
        first, second = rows
        assert set(first) == ROW_KEYS | {"think", "item"}, first
        assert set(second) == ROW_KEYS, second
        assert first["answer"] == ("A nitrile gasket suits a hydrogen manifold "
                                   "on a mooring mast."), first
        assert first["think"] == ("nitrile resists hydrogen embrittlement better "
                                  "than the other elastomers on the list"), first
        assert first["item"] == {"category": 256, "split": "dev"}, first
        assert first["prompt_tokens"] == 7 and second["prompt_tokens"] == 14, rows
        assert first["engine"] == {"engine_backend": "fake"} and first["seconds"] >= 0, first
        assert "embrittlement" not in " ".join(state.trie.texts), (
            "the reasoning reached memory")
        assert any("A nitrile gasket suits" in t for t in state.trie.texts), state.trie.texts
        assert all("nitrile resists" not in m["content"] for m in state.tail), state.tail
        kv = state.trie.cache_dir / "kvtrace"
        events = read_rows(kv / "events.jsonl")
        n = [len(tok(rows[0][k], add_special_tokens=False).input_ids) for k in ("answer", "think")]
        assert set(events[0]["usage"]) == {"input", "input_cached_tokens", "output", "total"}, events
        assert [events[0]["usage"]["output"], events[0]["reasoning_tokens"]] == n, (events[0], n)
        assert "reasoning_tokens" not in events[1], events[1]
        assert "reasoning_tokens" in json.loads((kv / "manifest.json").read_text())
        old = '{"format_version": 1, "usage_semantics": {"output": "generated reply tokens"}}'
        (kv / "manifest.json").write_text(old)
        said = io.StringIO()
        with redirect_stdout(said):
            again = make_state(root, tok, mdl, device, replies=[replies[0]])
            cli.print_stats(again)
            cli.chat_turn(again, "Which gasket suits a mooring mast?")
            cli.print_stats(again)
        line = "reasoning before the answer: {} tok | session total {}, not part of output"
        for told in (line.format(0, n[1]), line.format(n[1], 2 * n[1])):
            assert told in said.getvalue(), (told, said.getvalue())
        assert (kv / "manifest.json").read_text() == old and len(read_rows(kv / "events.jsonl")) == 3
        # a crash cut the last line: that turn is lost, the next one is not
        (kv / "events.jsonl").write_bytes((kv / "events.jsonl").read_bytes()[:-20])
        with redirect_stdout(io.StringIO()):
            cli.chat_turn(make_state(root, tok, mdl, device), "Which gasket suits a cold mast?")
        assert make_state(root, tok, mdl, device).kvtrace.turn == 3, (
            "a turn was lost with the torn line before it")
        # a document row reports no reply stats from an earlier turn
        doc = root / "notes.txt"
        doc.write_text(DOC_TEXT, encoding="utf-8")
        items = [{"id": "q", "puzzle": "What opens the drip line?"}, {"id": "d", "doc": str(doc)}]
        state = make_state(root, tok, mdl, device)
        out2 = root / "out2.jsonl"
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            cli.run_turns(state, cli.load_turns(write_items(root, items, "t2.json")), str(out2))
        rows = [json.loads(l) for l in out2.read_text(encoding="utf-8").splitlines()]
        assert rows[0]["prompt_tokens"] == 7 and rows[1]["prompt_tokens"] is None, rows
        assert rows[1]["engine"] is None and "think" not in rows[1], rows[1]
    finally:
        cli.SESSIONS_DIR = sessions
    print("E. richer rows: seconds, prompt tokens and engine stats per turn "
          "and never a previous turn's, reasoning under think with the "
          "answer and memory holding only what was said, its tokens "
          "counted beside the ledger's usage keys and in /stats, a torn line "
          "of the ledger costs its own turn only, and an item's other fields "
          "under item")


def check_scoring(tmp, tok, mdl, device):
    from salt.chat import cli, scoring
    v = scoring.verdict
    assert scoring.normalize("**The Answer:** 3.14, Please!") == "answer 3.14 please"
    assert scoring.normalize("About 1,000 km") == "about 1000 km"
    assert scoring.final_line("some thought\n\n**Answer:** Nitrile") == "Nitrile"
    assert v("Nitrile", "nitrile") == {"correct": True, "match": "exact", "f1": 1.0}
    assert v("I weighed the options.\nFinal answer: 42", "42")["match"] == "final"
    assert v("The gasket should be nitrile rubber, not silicone.",
             "nitrile rubber")["match"] == "contains"
    assert v("Silicone.", "nitrile") == {"correct": False, "match": None, "f1": 0.0}
    assert v("Seventy percent.", ["70%", "seventy percent"])["match"] == "exact"
    assert v("It is 7.", 7)["match"] == "contains"
    assert v(None, "42") == {"correct": False, "match": None, "f1": 0.0}
    assert v("nitrile rubber gasket", "nitrile gasket") == {
        "correct": False, "match": None, "f1": 0.8}
    assert v("42", "")["correct"] is False
    for said, gold, match in (
            ("A", "A", "exact"), ("A) Paris", "A", "final"),
            ("I weighed them all.\n\n**A. Biotin**", "A", "final"),
            ("The correct answer is **A**, since B is a mineral.", "A", "final"),
            ("$$\n\\boxed{\\text{A}}\n$$\nB is a mineral.", "A", "final"),
            ("A dog barked.", "A", None), ("Final answer: A, B and D", "A", None),
            ("The answer is C. Option B is wrong, it ignores friction.", "B", None),
            ("**B. Shiite** is the branch, not C.", "B", "final"),
            ("So B is the best answer: C ignores friction.", "B", "contains"),
            ("Paris. This answer is based on the text.", "Paris", "contains"),
            ("Paris. I am sure this answer is correct.", "Paris", "contains"),
            ("Paris. The answer is clearly stated in the text.", "Paris", "contains"),
            ("B is wrong. The answer is indeed C.", "B", None),
            ("I first took it for Paris.\nAnswer: Lyon", "Paris", None),
            ("5 were left and 3 went, so 2 remain. The answer is 2.", "5", None),
            ("### Final Answer:\n$$\n\\boxed{8}\n$$\nHe spent 8 hours.", "8", "contains"),
            ("The answer is -5.", "-5", "final"), ("The answer is -5.", "5", None),
            ("It fell to \u22125 degrees.", "-5", "contains"), ("5", "-5", None),
            ("That is 10-5 apples.", "5", "contains"),
            ("Yes. There is no reason to doubt it.", "no", None),
            ("Yes. There is no reason to doubt it.", "yes", "final"),
            ("I would say no.", "no", "contains"),
            ("\u4e2d\u56fd\u7684\u9996\u90fd\u662f\u5317\u4eac\u3002", "\u5317\u4eac", "contains"),
            ("\uc218\ub3c4\ub294 \uc11c\uc6b8\uc785\ub2c8\ub2e4.", "\uc11c\uc6b8", "contains"),
            ("\u4e2d\u56fd\u7684\u9996\u90fd\u662f\u5317\u4eac\u3002", "\u4e0a\u6d77", None)):
        got = v(said, gold)
        assert (got["match"], got["correct"]) == (match, match is not None), (said, gold, got)
    assert scoring.summary_line(scoring.summary([])) is None
    root = tmp / "score"
    root.mkdir()
    sessions, cli.SESSIONS_DIR = cli.SESSIONS_DIR, root
    try:
        items = [{"id": "p1", "category": "128", "answer": "nitrile",
                  "puzzle": "Which gasket suits a hydrogen manifold?"},
                 {"id": "p2", "category": "128",
                  "solution": ["70%", "seventy percent"],
                  "puzzle": "What hydration suits this loaf?"},
                 {"id": "p3", "category": "256", "answer": "two bar",
                  "puzzle": "Name the pump pressure."},
                 {"id": "p4", "puzzle": "A question with no reference."}]
        replies = ["<think>\nnitrile resists hydrogen embrittlement better than "
                   "the other elastomers on the list\n</think>\nA nitrile gasket "
                   "suits a hydrogen manifold on a mooring mast.",
                   "Seventy percent.",
                   "The pump pressure stays near three bar on that line.",
                   "There is no reference answer for this one, and that is fine."]
        state = make_state(root, tok, mdl, device, replies=replies)
        out, err = root / "out.jsonl", io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            score = cli.run_turns(state, cli.load_turns(write_items(root, items)),
                                  str(out))
        rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
        assert [r.get("match") for r in rows] == ["contains", "exact", None, None], rows
        assert [r.get("correct") for r in rows] == [True, True, False, None], rows
        assert rows[0]["gold"] == "nitrile" and rows[1]["gold"] == ["70%", "seventy percent"], rows
        assert rows[0]["item"] == {"category": "128"}, rows[0]
        assert set(rows[3]) == ROW_KEYS, rows[3]
        assert 0 < rows[2]["f1"] < 1 and rows[2]["gold"] == "two bar", rows[2]
        mean = round(sum(r["f1"] for r in rows[:3]) / 3, 4)
        assert score == {"scored": 3, "correct": 2, "f1": mean,
                         "unanswered": 0, "failed": 0,
                         "categories": {"128": [2, 2], "256": [0, 1]}}, score
        assert (f"[scored 2/3 correct, mean F1 {mean:.3f}, by category "
                f"128 2/2, 256 0/1]") in err.getvalue(), err.getvalue()
        # an explicit field wins, a failed turn is counted apart, its retry
        # replaces it in the count
        items = [{"id": "a", "puzzle": "First?", "ref": "alpha"},
                 {"id": "b", "puzzle": "Second?", "ref": "beta", "answer": "decoy"}]
        script = write_items(root, items, "t2.json")
        out2 = root / "out2.jsonl"
        state = make_state(root, tok, mdl, device, replies=["Alpha.", "Beta."],
                           fail_on=2)
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            score = cli.run_turns(state, cli.load_turns(script, gold_field="ref"),
                                  str(out2))
        rows = [json.loads(l) for l in out2.read_text(encoding="utf-8").splitlines()]
        assert [r["correct"] for r in rows] == [True, None] and "error" in rows[1], rows
        assert rows[1]["item"] == {"answer": "decoy"} and rows[1]["gold"] == "beta", rows[1]
        assert (score["scored"], score["correct"], score["unanswered"]) == (1, 1, 1), score
        assert "1/1 correct, mean F1 1.000, 1 without an answer]" in err.getvalue(), (
            err.getvalue())
        state = make_state(root, tok, mdl, device, replies=["Beta."])
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            score = cli.run_turns(state, cli.load_turns(script, gold_field="ref"),
                                  str(out2), resume=True)
        rows = [json.loads(l) for l in out2.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 3 and rows[2]["id"] == "b" and rows[2]["correct"] is True, rows
        assert score["scored"] == 2 and score["correct"] == 2, score
        assert "[scored 2/2 correct, mean F1 1.000]" in err.getvalue(), err.getvalue()
        # without an output file the count is the same
        state = make_state(root, tok, mdl, device, replies=["Alpha.", "Gamma."])
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            score = cli.run_turns(state, cli.load_turns(script, gold_field="ref"))
        assert (score["scored"], score["correct"]) == (2, 1), score
        assert "[scored 1/2 correct" in err.getvalue(), err.getvalue()
        # a run without references ends without a count
        state = make_state(root, tok, mdl, device)
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            score = cli.run_turns(state, cli.load_turns(write_items(root, ITEMS)))
        assert score["scored"] == 0 and "scored" not in err.getvalue(), err.getvalue()
    finally:
        cli.SESSIONS_DIR = sessions
    print("F. scoring: the three rules fire in order and the row names the "
          "one that did, a labelled answer is judged by what follows the "
          "label, the choice A and a minus sign survive the comparison, a "
          "reference under a common or an explicit field "
          "grades the row and never repeats under item, a failed turn is "
          "counted apart until its retry, and the run ends with its count "
          "overall and per category on the error stream, with or without an "
          "output file")


def check_templating(tmp, tok, mdl, device):
    from salt.chat import cli
    assert cli.template_fields("Solve: {puzzle}\nAnswer:") == ["puzzle"]
    assert cli.template_fields("{a} and {b} and {a}") == ["a", "b"]
    for bad in ("no field here", "{}", "{unclosed"):
        try:
            cli.template_fields(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"template {bad!r} was accepted")
    root = tmp / "template"
    root.mkdir()
    doc = root / "notes.txt"
    doc.write_text(DOC_TEXT, encoding="utf-8")
    items = [{"id": "p1", "puzzle": "Which gasket suits hydrogen?",
              "category": "128", "answer": "nitrile"},
             "Plain words stay as they are.",
             {"id": "d", "doc": str(doc)},
             {"id": "o", "offload": "size the bank"},
             {"id": "g", "agent": "plan the bank"}]
    template = "Solve: {puzzle}\\nAnswer:"
    turns = cli.load_turns(write_items(root, items), template=template)
    assert turns[0].text == "Solve: Which gasket suits hydrogen?\nAnswer:", turns[0]
    assert turns[0].fields == {"category": "128"} and turns[0].gold == "nitrile", turns[0]
    assert turns[1].text == "Plain words stay as they are." and turns[1].kind == "chat"
    assert [t.kind for t in turns[2:]] == ["doc", "offload", "agent"], turns[2:]
    assert turns[2].text == str(doc) and turns[3].text == "size the bank", turns[2:]
    assert turns[4].text == "plan the bank" and all(t.fields is None for t in turns[1:])
    turns = cli.load_turns(write_items(root, items[:1], "t2.json"),
                           template="{puzzle} ({answer})")
    assert turns[0].gold is None and turns[0].fields == {"category": "128"}, turns[0]
    try:
        cli.load_turns(write_items(root, items[:1], "t3.json"), template="{riddle}")
    except ValueError as exc:
        assert "riddle" in str(exc) and str(exc).startswith("turn 1: "), exc
    else:
        raise AssertionError("a template naming a missing field loaded")
    for odd in ("{puzzle:.2f}", "{puzzle[text]}"):
        try:
            cli.load_turns(write_items(root, items[:1], "t4.json"), template=odd)
        except ValueError as exc:
            assert str(exc).startswith("turn 1: the template does not fit"), exc
        else:
            raise AssertionError(f"template {odd!r} took a text")
    assert cli.build_parser().parse_args([]).turns_template is None
    assert cli.main(["--turns", str(root / "turns.json"), "--turns-template",
                     template, "--turns-field", "puzzle"]) == 1
    sessions, cli.SESSIONS_DIR = cli.SESSIONS_DIR, root
    try:
        state = make_state(root, tok, mdl, device)
        out = root / "out.jsonl"
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            cli.run_turns(state, cli.load_turns(write_items(root, items[:2], "t4.json"),
                                                template=template), str(out))
        rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
        assert rows[0]["question"] == "Solve: Which gasket suits hydrogen?\nAnswer:", rows[0]
        assert rows[0]["item"] == {"category": "128"} and rows[0]["gold"] == "nitrile", rows[0]
        assert rows[1]["question"] == "Plain words stay as they are.", rows[1]
        assert state.runner.prompts[0][-1]["content"] == (
            "Solve: Which gasket suits hydrogen?\nAnswer:"), state.runner.prompts[0][-1]
    finally:
        cli.SESSIONS_DIR = sessions
    print("G. templating: a template's fields are read in order and a bad one "
          "is refused, a chat item's message is composed from its fields "
          "while strings, documents, offloads and agent lines stay as they "
          "are, a used field never repeats under item and is never the "
          "reference, a missing field stops the load, the composed message "
          "reaches the model and the row, and the launch refuses the "
          "template beside --turns-field")


def templated(template):
    from transformers import AutoTokenizer
    t = AutoTokenizer.from_pretrained(BGE_MODEL)
    t.chat_template = template
    renders, render = [], t.apply_chat_template

    def counted(*a, **k):
        renders.append(k)
        return render(*a, **k)
    t.apply_chat_template = counted
    return t, renders


def opened_run(root, tok, mdl, device, template, items, replies, name,
               gen=None, state=None, flags=()):
    from salt.chat import cli
    root = root / name
    root.mkdir()
    renders = None
    if state is None:
        state = make_state(root, tok, mdl, device, flags, replies=replies)
        state.runner.tokenizer, renders = templated(template)
    if gen is not None:
        state.runner.cfg["gen"] = gen
    out, said = root / "out.jsonl", io.StringIO()
    with redirect_stdout(said), redirect_stderr(io.StringIO()):
        cli.run_turns(state, cli.load_turns(write_items(root, items)),
                      str(out))
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    return state, rows, said.getvalue(), renders


def check_template_thinking(tmp, tok, mdl, device):
    from salt.agents import thinking
    from salt.chat import cli
    from salt.chat.runner import render_prompt
    assert thinking.reopened("a</think>b") == "<think>\na</think>b"
    assert thinking.reopened(" <think>a</think>b") == " <think>a</think>b"
    root = tmp / "opened"
    root.mkdir()
    sessions, cli.SESSIONS_DIR = cli.SESSIONS_DIR, root
    try:
        answer = "It marks where the hidden reasoning of a model starts."
        ask = "What does a <think> tag mark in a model reply?"
        state, rows, said, _ = opened_run(root, tok, mdl, device,
                                          PLAIN_TEMPLATE, [ask], [answer],
                                          "user")
        live = render_prompt(state.runner.tokenizer, state.runner.prompts[0])[0]
        assert thinking.opens_thinking(live), "the live prompt opens no block"
        assert rows[0]["answer"] == answer and "think" not in rows[0], rows[0]
        assert state.tail == [{"role": "user", "content": ask},
                              {"role": "assistant", "content": answer}], state.tail
        assert "inside its reasoning" not in said, said

        doc = root / "parser.txt"
        doc.write_text("The reply parser treats a <think> tag as the start of "
                       "hidden reasoning. " + DOC_TEXT, encoding="utf-8")
        ask = "Which tag starts the hidden reasoning for the reply parser?"
        state, rows, said, _ = opened_run(
            root, tok, mdl, device, PLAIN_TEMPLATE,
            [{"id": "d", "doc": str(doc)}, ask], [answer], "memory",
            flags=["--budget-pct", "1.0"])
        sent = state.runner.prompts[0][-1]["content"]
        assert "<think>" in sent.split(ask)[0] and "<think>" not in ask, sent
        assert rows[1]["answer"] == answer and "think" not in rows[1], rows[1]
        assert state.tail[-1]["content"] == answer, state.tail
        assert any(answer in t for t in state.trie.texts), state.trie.texts

        capped = ("Okay, the user wants a gasket for a hydrogen manifold. "
                  "Let me weigh nitrile against")
        closed = "Nitrile holds up.</think>A nitrile gasket suits it."
        first = "Which gasket suits a hydrogen manifold?"
        second = "And which one lasts longer on a mooring mast?"
        state, rows, said, renders = opened_run(
            root, tok, mdl, device, ALWAYS_TEMPLATE, [first, second],
            [capped, closed], "always")
        assert rows[0]["answer"] == "" and rows[0]["think"] == capped, rows[0]
        assert rows[1]["answer"] == "A nitrile gasket suits it.", rows[1]
        assert rows[1]["think"] == "Nitrile holds up.", rows[1]
        assert state.tail == [{"role": "user", "content": first},
                              {"role": "assistant", "content": cli.NO_REPLY},
                              {"role": "user", "content": second},
                              {"role": "assistant",
                               "content": "A nitrile gasket suits it."}], state.tail
        assert any(first in t for t in state.trie.texts), state.trie.texts
        assert not any("Let me weigh" in t for t in state.trie.texts)
        always = cli.THINK_HINT.format(knob=cli.limit_knob(), toggle="")
        assert said.count(always) == 1 and "--max-new-tokens" in always, said
        assert "enable_thinking" not in said, said
        assert [r.get("enable_thinking") for r in renders] == [None, False], (
            renders)
        hint = cli.THINK_HINT.format(
            knob=cli.limit_knob(),
            toggle=cli.THINK_TOGGLE.format(alias="fake"))
        assert '"enable_thinking": false' in hint, hint

        state, rows, said, renders = opened_run(
            root, tok, mdl, device, TOGGLE_TEMPLATE, [first], [capped],
            "toggle_off", gen={"chat_template_kwargs": {"enable_thinking": False}})
        assert rows[0]["answer"] == capped and "think" not in rows[0], rows[0]
        assert state.tail[-1]["content"] == capped and hint not in said, said
        state.runner.replies = [capped]
        _, rows, said, _ = opened_run(root, tok, mdl, device, None, [second],
                                      None, "toggle_on", gen={}, state=state)
        assert rows[0]["answer"] == "" and rows[0]["think"] == capped, rows[0]
        assert said.count(hint) == 1, said
        _, rows, _, _ = opened_run(
            root, tok, mdl, device, None, [first], None, "toggle_off_again",
            gen={"chat_template_kwargs": {"enable_thinking": False}},
            state=state)
        assert rows[0]["answer"] == capped, rows[0]
        assert [r.get("enable_thinking") for r in renders] == [False, None], renders
        assert state.tail[-1]["content"] == capped, state.tail

        state, rows, said, renders = opened_run(
            root, tok, mdl, device, SELF_TEMPLATE, [first],
            ["<think>" + capped], "self_opened")
        assert rows[0]["answer"] == "" and rows[0]["think"] == capped, rows[0]
        assert said.count(hint) == 1, said
        assert [r.get("enable_thinking") for r in renders] == [None, False], (
            renders)
        _, rows, said, _ = opened_run(
            root, tok, mdl, device, PLAIN_TEMPLATE, [first],
            ["<think>" + capped], "self_opened_plain")
        assert rows[0]["answer"] == "" and said.count(always) == 1, said
    finally:
        cli.SESSIONS_DIR = sessions
    print("H. template-opened thinking: a <think> in a user line or a memory "
          "excerpt leaves a plain template's answer whole, a template that "
          "opens the block keeps a capped reply out of memory and the tail "
          "with one hint and its reasoning under think, a reply that opened "
          "the block itself gets the same hint, and the check follows "
          "the entry's template settings, asked once per tokenizer and "
          "settings")


def check_reply_end(tmp, tok, mdl, device):
    from salt.chat import cli
    root = tmp / "ended"
    root.mkdir()
    sessions, cli.SESSIONS_DIR = cli.SESSIONS_DIR, root
    try:
        state = make_state(root, tok, mdl, device)
        runner = state.runner

        def turn(line, **kw):
            said = io.StringIO()
            with redirect_stdout(said):
                cli.chat_turn(state, line, **kw)
            return said.getvalue(), state.kvtrace.last_event

        def worker(state, messages, memory_block):
            yield "a worker does"

        def stopped(state, messages, memory_block):
            yield "The first half"
            raise KeyboardInterrupt

        note = "stopped at its limit of 512 tokens"
        runner.finish_reason = "length"
        said, event = turn("Write a long report about the mooring mast.")
        assert said.count(note) == 1 and "raise --max-new-tokens" in said, said
        assert state.last_end == event["reply_end"] == "length", event
        assert state.tail[-1]["content"] == "noted point 1.", state.tail
        runner.finish_reason = "stop"
        said, event = turn("Is it finished now?")
        assert note not in said and "reply_end" not in event, (said, event)
        assert state.last_end == "stop", state.last_end
        runner.finish_reason = "length"
        said, event = turn("And who answers this one?", reply_fn=worker,
                           reply_label="w", reply_runner=runner)
        assert "max_tokens of 'w' in the roster" in said, said
        assert "--max-new-tokens" not in said, said
        said, event = turn("Write it out again.", reply_fn=stopped,
                           reply_label="w", reply_runner=runner)
        assert note not in said and "[interrupted]" in said, said
        assert state.last_end == event["reply_end"] == "interrupted", event
    finally:
        cli.SESSIONS_DIR = sessions
    print("I. how a reply ended: one that filled its limit is kept and says "
          "so once, naming the flag or the worker's roster entry, the ledger "
          "marks it, and a finished or interrupted one gets no such line")


def check_control_codes(tmp, tok, mdl, device):
    from salt.agents.delegate import DelegationResult
    from salt.agents.orchestrator import VERIFY_MIN_WORDS, Verdict
    from salt.chat import cli
    root = tmp / "codes"
    root.mkdir()
    codes = ("At nine:\r\n\t\x1b]52;c;ZXZpbA==\x07open\x9b2J\x00\x08\x7f, "
             "più tardi.")
    clean = "At nine:\n\t]52;c;ZXZpbA==open2J, più tardi."
    worker = SimpleNamespace(name="w", opened=lambda: None,
                             entry=SimpleNamespace(alias="w", timeout_s=9))
    said = io.StringIO()

    def delegate(state, req, context, on_piece):
        on_piece(codes)
        return DelegationResult(1, "w", req.task, "error", codes, codes)

    with mock.patch.multiple(
            cli, SESSIONS_DIR=root, offload_handle=lambda *a: worker,
            delegate=delegate, round_context=lambda *a: ((), "", "")), \
            mock.patch.multiple(
                cli.orchestrator, verifier=lambda state: worker,
                verify=lambda *a: Verdict("revise", [
                    {"kind": "unsupported", "claim": codes}], checker="w")), \
            redirect_stdout(said):
        state = make_state(root, tok, mdl, device, replies=[codes])
        cli.chat_turn(state, "When does the museum open?")
        cli.run_offload(state, "find the opening hours")
        planned = cli.AgentRound("find the opening hours")
        planned.note(DelegationResult(0, codes, "", "refused", error=codes))
        planned.check(state, "word " * VERIFY_MIN_WORDS, "")
    said = said.getvalue()
    assert said.startswith(f"fake> {clean}\n\n"), said
    assert state.tail[-1]["content"] == clean, state.tail
    # the reply, the answer and its error, the piece's helper and error,
    # and the checker's remark
    assert said.count(clean) == 6, said
    assert not set(cli.CONTROL_CODES) & set(map(ord, said)), said
    print("J. control codes: a reply, a worker's answer and the lines of a "
          "planned turn are printed with their line breaks and tabs and "
          "without what a terminal obeys, and the reply is kept the same "
          "way")


def check_background_writer(tmp, tok, mdl, device):
    from salt.chat import cli
    root = tmp / "writer"
    root.mkdir()
    sessions, cli.SESSIONS_DIR = cli.SESSIONS_DIR, root
    add, unwritten = SessionTrie.add_turn, []

    def slow_add(trie, text, **k):
        time.sleep(0.05)
        if "loses its reply" in text:
            raise RuntimeError("the encoder went away")
        return add(trie, text, **k)

    SessionTrie.add_turn = slow_add
    try:
        replies = ["A nitrile gasket suits that mooring mast.",
                   "This loaf is the one that loses its reply.",
                   "Two years on a mast is a fair guess for nitrile."]
        state = make_state(root, tok, mdl, device, replies=replies, sync=False)
        switch = state.new_trie

        def new_trie(cid):
            unwritten.append(state.ingest.pending)
            return switch(cid)

        state.new_trie = new_trie
        out, said = root / "out.jsonl", io.StringIO()
        with redirect_stdout(said), redirect_stderr(io.StringIO()):
            cli.run_turns(state, cli.load_turns(write_items(root, ITEMS)),
                          str(out), mode="independent")
            assert cli.close_ingest(state)
        assert unwritten == [0, 0, 0], unwritten
        said = said.getvalue()
        assert said.count("[ingest]") == 1 and "encoder went away" in said, said
        for row, reply, stored in zip(read_rows(out), replies,
                                      (True, False, True)):
            saved = SessionTrie(row["conversation"], cache_dir=root,
                                model_name=BGE_MODEL)
            assert row["question"].split(".")[0] in saved.texts[0], saved.texts
            assert (reply in saved.texts) == stored, saved.texts
    finally:
        SessionTrie.add_turn = add
        cli.SESSIONS_DIR = sessions
    print("K. background writer: a run of separate items changes its session "
          "once the last one is written, every session on disk holds its "
          "question and its reply, and one that was not stored is reported")


def check_interrupt(tmp, tok, mdl, device):
    from salt.chat import cli
    root = tmp / "stopped"
    root.mkdir()
    sessions, cli.SESSIONS_DIR = cli.SESSIONS_DIR, root
    settle, plan = cli.settle, cli.run_agent_turn
    items = [{"id": f"i{n}", "puzzle": f"Name lighthouse number {n}."}
             for n in range(1, 5)]
    try:
        def go(name, interrupt_on=None, resume=False, items=items):
            state = make_state(root, tok, mdl, device)
            state.runner.interrupt_on = interrupt_on
            out, said = root / f"{name}.jsonl", io.StringIO()
            with redirect_stdout(said), redirect_stderr(io.StringIO()):
                cli.run_turns(state, cli.load_turns(write_items(root, items)),
                              str(out), resume=resume)
            return state, read_rows(out), said.getvalue()

        stop = "[interrupted - stopping the run]"
        state, rows, said = go("reply", interrupt_on=2)
        assert len(state.runner.prompts) == 2 and said.count(stop) == 1, said
        assert [(r["id"], r["answer"], r.get("error")) for r in rows] == [
            ("i1", "noted point 1.", None),
            ("i2", "The first half", "interrupted")], rows
        state, rows, said = go("reply", resume=True)
        assert len(state.runner.prompts) == 3 and stop not in said, said
        assert said.count("skipped") == 1 and len(rows) == 5, rows
        assert rows[2]["id"] == "i2" and "error" not in rows[2], rows[2]

        # between two turns, while the last one is still being stored
        waits = []

        def waiting(state):
            waits.append(1)
            if len(waits) == 3:
                raise KeyboardInterrupt
            return settle(state)

        cli.settle = waiting
        state, rows, said = go("between")
        cli.settle = settle
        assert len(state.runner.prompts) == 1 and stop in said, said
        assert [(r["id"], r["answer"], r.get("error")) for r in rows] == [
            ("i1", "noted point 1.", None), ("i2", None, "interrupted")], rows

        # helpers of a planned turn stopped, and its reply written anyway
        def planned(state, task):
            state.last_round = SimpleNamespace(results=[
                SimpleNamespace(status="ok"), SimpleNamespace(status="aborted")])
            return "What the first helper said."

        cli.run_agent_turn = planned
        state, rows, said = go("planned", items=[
            {"id": "g", "agent": "plan the bank"}, *items])
        assert not state.runner.prompts and stop in said, said
        assert [(r["id"], r["error"]) for r in rows] == [("g", "interrupted")], rows
    finally:
        cli.settle, cli.run_agent_turn = settle, plan
        cli.SESSIONS_DIR = sessions
    print("L. Ctrl-C: it ends the run with the turn it cuts, in a reply, in "
          "a planned turn and between two turns, the row keeps what was "
          "written and says it was interrupted, and resume asks it again")


def check_unanswered(tmp, tok, mdl, device):
    from salt.agents.delegate import DelegationResult
    from salt.chat import cli
    root = tmp / "unanswered"
    root.mkdir()
    sessions, cli.SESSIONS_DIR = cli.SESSIONS_DIR, root
    offload = cli.run_offload
    out = root / "out.jsonl"

    def go(items, replies, resume=False):
        state = make_state(root, tok, mdl, device, replies=replies)
        state.workers["w"] = SimpleNamespace(
            runner=SimpleNamespace(finish_reason="length"))
        if not resume:
            out.unlink(missing_ok=True)
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            score = cli.run_turns(state, cli.load_turns(write_items(root, items)),
                                  str(out), resume=resume)
        return len(state.runner.prompts), read_rows(out), score, err.getvalue()

    def say(rows, *keys):
        return [tuple(r.get(k) for k in keys) for r in rows]

    try:
        items = [{"id": n, "puzzle": f"Name lighthouse {n}.", "gold": "Fastnet"}
                 for n in ("whole", "long", "thinking", "silent")]
        inside = "the reply ended inside its reasoning"
        asked, rows, score, err = go(items, [
            ("Fastnet.", "stop"), ("Bell Rock, and then", "length"),
            ("<think>Fastnet, or perhaps", "length"), ("", "stop")])
        assert say(rows, "answer", "correct", "reply_end", "error") == [
            ("Fastnet.", True, None, None),
            ("Bell Rock, and then", False, "length", None),
            ("", None, "length", inside),
            ("", None, None, "the reply was empty")], rows
        assert rows[2]["think"] == "Fastnet, or perhaps", rows[2]
        assert (score["scored"], score["correct"], score["unanswered"]) == (2, 1, 2), score
        assert "scored 1/2 correct" in err and "2 without an answer]" in err, err
        asked, rows, score, err = go(items, [("Fastnet.", "stop")], resume=True)
        assert asked == 2 and say(rows[4:], "id", "correct") == [
            ("thinking", True), ("silent", True)], rows
        assert (score["scored"], score["correct"], score["unanswered"]) == (4, 3, 0), score

        # a worker that failed, one that was cut and one that only thought
        came = iter([("dead", "", "connection refused"),
                     ("ok", "<think>why</think>Fastnet, in", ""),
                     ("ok", "<think>Fastnet, I", "")])
        cli.run_offload = lambda state, task, target, ingest: DelegationResult(
            1, "w", task, *next(came))
        tasks = [{"id": f"t{n}", "offload": "Name one.", "gold": "Fastnet"}
                 for n in range(3)]
        _, rows, score, err = go(tasks, None)
        assert say(rows, "answer", "status", "correct", "reply_end", "error") == [
            ("", "dead", None, None, "connection refused"),
            ("Fastnet, in", "ok", True, "length", None),
            ("", "ok", None, "length", inside)], rows
        assert rows[1]["think"] == "why" and score["unanswered"] == 2, rows[1]

        # two items with one id, and rows as an earlier version left them
        items = [{"id": "x", "puzzle": "First?", "gold": "one"},
                 {"id": "x", "puzzle": "Second?", "gold": "two"},
                 {"puzzle": "Third?", "gold": "three"},
                 {"id": "w", "offload": "Fourth?"}]
        earlier = [{"id": "x", "turn": 0, "answer": "one", "gold": "one",
                    "correct": True, "match": "exact", "f1": 1.0},
                   {"id": "x", "turn": 1, "answer": "", "gold": "two",
                    "correct": False, "match": None, "f1": 0.0},
                   {"id": None, "turn": 2, "answer": "three", "gold": "three",
                    "correct": True, "match": "exact", "f1": 1.0},
                   {"id": "w", "turn": 3, "answer": "", "status": "timeout"}]
        out.write_text("".join(json.dumps(r) + "\n" for r in earlier),
                       encoding="utf-8")
        came = iter([("ok", "A fourth answer.", "")])
        asked, rows, score, err = go(items, [("Two.", "stop")], resume=True)
        assert asked == 1 and say(rows[4:], "id", "turn", "answer") == [
            ("x", 1, "Two."), ("w", 3, "A fourth answer.")], rows
        assert (score["scored"], score["correct"], score["unanswered"]) == (3, 3, 0), score
    finally:
        cli.run_offload = offload
        cli.SESSIONS_DIR = sessions
    print("M. items without an answer: a row says when its reply was cut, "
          "one that ended inside its reasoning, came back empty or went to "
          "a worker that failed says why and is counted apart from a wrong "
          "one, resume asks exactly those again, items that share an id "
          "stay apart, and rows of an earlier version resume the same way")


def check_documents(tmp, tok, mdl, device):
    from salt.chat import cli
    root = tmp / "documents"
    root.mkdir()
    notes, empty = root / "notes.txt", root / "empty.txt"
    notes.write_text(DOC_TEXT, encoding="utf-8")
    empty.write_text("", encoding="utf-8")
    items = [{"id": "a", "puzzle": "When does the timer valve open?"},
             {"id": "b", "puzzle": "What pauses the watering schedule?"}]
    n = [0]

    def go(items, *flags, resume=False, **runner):
        n[0] += not resume
        out = root / f"out{n[0]}.jsonl"
        code, said, err, runner = launch(
            root / "s", tok, mdl, "--turns", write_items(root, items),
            "--turns-out", out, *flags, *(["--turns-resume"] if resume else []),
            **runner)
        return code, said, err, runner, read_rows(out) if out.exists() else []

    # --doc reaches every item's session, which holds nothing else
    alone = ("--turns-mode", "independent", "--conversation-id", "run")
    added, add = [], cli.add_to_trie
    with mock.patch.object(cli, "add_to_trie", lambda state, text, role, **kw: (
            added.append(role), add(state, text, role, **kw))[1]):
        code, said, err, runner, rows = go(items, *alone, "--doc", notes)
    assert code == 0 and "without an answer" not in err, err
    assert [r["conversation"] for r in rows] == ["run-a", "run-b"], rows
    first, second = map(prompt_text, runner.prompts)
    assert "opens the drip line" in first and "Rain sensors" in second, (
        "an independent item never saw the --doc file")
    assert "timer valve open?" not in second, second
    assert added.count("doc") == 1, added
    for cid in ("run-a", "run-b"):
        saved = SessionTrie(cid, cache_dir=root / "s", model_name=BGE_MODEL)
        assert saved.attached_sources == ["notes.txt"], cid
        assert saved.config["conversation_id"] == cid, saved.config

    # a line whose document has nothing to attach
    script = [{"id": "d", "doc": str(empty)}, *items]
    code, _, err, runner, rows = go(script)
    assert code == 1 and "[documents not attached: 1 of 1]" in err, err
    assert rows[0]["error"], rows[0]
    assert len(runner.prompts) == 2 and "error" not in rows[1], rows
    code, said, err, runner, rows = go(script, *alone)
    assert code == 1 and "answer: 1 of 2, documents not attached: 1 of 1]" in err, err
    assert rows[1]["error"] == f"not asked, {empty} was not attached", rows
    assert len(runner.prompts) == 1 and "error" not in rows[2], rows
    empty.write_text(DOC_TEXT, encoding="utf-8")
    code, _, err, runner, rows = go(script, *alone, resume=True)
    assert code == 0 and len(runner.prompts) == 1 and len(rows) == 5, rows
    assert "drip line" in prompt_text(runner.prompts[0]), "the retry lacks its document"

    # a --doc file that cannot be read, and one that is not there
    raw = root / "notes.bin"
    raw.write_text(DOC_TEXT, encoding="utf-8")
    for flags in ((), alone):
        code, said, err, runner, rows = go(items, *flags, "--doc", raw)
        assert code == 1 and not runner.prompts and not rows, rows
        assert "stopping the run" in said and "answer: 2 of 2, documents" in err, err
    for flags, script in ((("--doc", root / "gone.txt"), items),
                          ((), [{"doc": str(root / "gone.txt")}, *items])):
        code, _, err, runner, rows = go(script, *flags)
        assert code == 1 and runner is None and "no such file to attach" in err, err
    # a turn that failed is counted too
    code, _, err, _, _ = go(items, fail_on=1)
    assert code == 1 and "[turns without an answer: 1 of 2]" in err, err
    code, _, err, _, _ = go(items, resume=True)
    assert code == 0 and "without an answer" not in err, err
    # one that fails at a typed chat costs its own text alone
    seen = []
    with mock.patch.object(cli, "repl", seen.append), mock.patch.object(
            cli, "add_to_trie", side_effect=RuntimeError("no room")):
        code, said, _, _ = launch(root / "s", tok, mdl, "--doc", notes)
        assert code == 0 and seen and "RuntimeError: no room" in said, said
        code, said, err, runner, _ = go(items, "--doc", notes)
    assert code == 1 and not runner.prompts and "RuntimeError: no room" in said, said
    print("N. documents and the exit status: --doc reaches every independent "
          "item and is encoded once, a document that is not attached says "
          "why in its row, keeps an independent item from being asked and "
          "stops the run when it came with --doc, a missing file is named "
          "before the model loads, and the status is 1 with one line "
          "counting what was not done")


def check_output_file(tmp, tok, mdl, device):
    from salt.chat import cli
    root = tmp / "output"
    root.mkdir()
    questions = root / "questions.jsonl"
    questions.write_text('{"id": "q", "question": "One?", "answer": "1"}\n',
                         encoding="utf-8")

    def go(out, *flags, **runner):
        return launch(root / "s", tok, mdl, "--turns", questions,
                      "--turns-out", out, *flags, **runner)

    out = root / "new" / "folder" / "out.jsonl"
    code, _, err, _ = go(out)
    assert code == 0 and len(read_rows(out)) == 1, err
    for path, flags, said in ((out, (), "--turns-resume"),
                              (questions, ("--turns-resume",), "no rows of a run"),
                              (root, (), "directory")):
        kept = path.read_bytes() if path.is_file() else None
        code, _, err, runner = go(path, *flags)
        assert code == 1 and runner is None and said in err, (path, err)
        assert kept is None or path.read_bytes() == kept, f"{path} changed"
    code, said, err, runner = go(out, "--turns-resume")
    assert code == 0 and "skipped" in said and len(read_rows(out)) == 1, err
    shared, turns = root / "shared.jsonl", cli.load_turns(write_items(root, ITEMS[:2]))
    one, two = (make_state(root / name, tok, mdl, "cpu") for name in "12")
    one.runner.on_ask = lambda n: n == 2 and cli.run_turns(two, turns, str(shared))
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        cli.run_turns(one, turns, str(shared))
    assert [r["turn"] for r in read_rows(shared)] == [0, 0, 1, 1], "a run lost the other's rows"

    questions.write_text("".join(
        f'{{"id": "{x}", "question": "Which\u2028{x} \\ud83d?", "gold": "one", "half": "\\ud83d"}}\n'
        for x in "abc"), encoding="utf-8")
    out, one = root / "torn.jsonl", {"replies": ["One\u2028of them."]}
    _, said, err, runner = go(out, **one)
    assert len(runner.prompts) == 3 and "scored 3/3 correct" in err, err
    assert "failed" not in said, said
    first = out.read_text(encoding="utf-8").split("\n")[0]
    out.write_text(f"{first}\n{first[:40]}", encoding="utf-8")
    _, _, err, runner = go(out, "--turns-resume", **one)
    assert len(runner.prompts) == 2 and "scored 3/3 correct" in err, err
    rows = cli.output_rows(out)
    assert [(r["id"], r["item"]["half"]) for r in rows] == [(x, "\ud83d") for x in "abc"]
    print("O. the output file: its folder is made, a file that holds "
          "something, a path that cannot be written and a file that is no "
          "run's stop the launch before the model loads, unchanged, two runs "
          "into one file keep each other's rows, a line separator inside a "
          "text ends no row, and a torn row is asked again and costs no other")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    check_parsing()
    from salt.engine.compressor import load_bge
    print(f"Loading BGE encoder {BGE_MODEL} on {args.device} ...")
    tok, mdl = load_bge(BGE_MODEL, args.device)
    tmp = Path(tempfile.mkdtemp(prefix="salt_turns_regression_"))
    try:
        check_conversation(tmp, tok, mdl, args.device)
        check_independent(tmp, tok, mdl, args.device)
        check_long_runs(tmp, tok, mdl, args.device)
        check_richer_rows(tmp, tok, mdl, args.device)
        check_scoring(tmp, tok, mdl, args.device)
        check_templating(tmp, tok, mdl, args.device)
        check_template_thinking(tmp, tok, mdl, args.device)
        check_reply_end(tmp, tok, mdl, args.device)
        check_control_codes(tmp, tok, mdl, args.device)
        check_background_writer(tmp, tok, mdl, args.device)
        check_interrupt(tmp, tok, mdl, args.device)
        check_unanswered(tmp, tok, mdl, args.device)
        check_documents(tmp, tok, mdl, args.device)
        check_output_file(tmp, tok, mdl, args.device)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS")


if __name__ == "__main__":
    main()
