# -*- coding: utf-8 -*-
"""Regression harness for saltChat's background ingestion (IngestWorker).

Replays a scripted transcript through SessionTrie three ways - direct
calls, an inline synchronous worker (--sync-ingest), and a background
worker mirroring chat_turn's order - and asserts:

  1. submit() returns while a job runs, drain() blocks, strict FIFO.
  2. All three runs end identical: corpus, embeddings, coverage, drift
     EMA, selections, near-dup decisions. Pre-turn rows never move
     while a job is in flight (record_turn's index-stability).
  3. A failing job is reported at the next drain(), the worker survives.
  4. Failures are journaled verbatim in ingest_failures.jsonl and the
     `journaled` flag tells the truth even when the write fails.
  5. Sync mode runs inline, journals, and re-raises at the submit site.
     KeyboardInterrupt passes through unlogged.
  6. close() finishes queued work, reports, is idempotent, rejects
     later submits.
  7. A leaked pending counter self-heals at the next drain().
  8. stats counts jobs, failures, and busy_s exactly.
  9. atexit drains the queue on exits that bypass close() (subprocess).
 10. A turn whose generation fails still has the user line in the trie.
 11. Background mode saves once per turn and reloads identical to the
     per-call-saved direct run. An error turn stays dirty until the
     boundary save persists it.
 12. The stored corpus is faithful to what was typed: generics, table
     rows and links appear in trie.texts verbatim, and so does a
     message or a reply that is only a number. A link alone on its
     line stands behind the line before it, and two notes that differ
     in their link alone are both kept.
 13. A torn save (embeddings.npy vs state.pkl length mismatch) is
     repaired on load: orphan rows drop byte-exact, a sentence without a
     vector stays and gets it back, a message stored in part goes with
     its hash withdrawn, the turn clock never rewinds, and a clean
     session reloads as a strict no-op.
 14. compress(max_words=None) is byte-identical to omitting the arg;
     with a cap the selected word count never exceeds it and the budget
     plateaus, while the uncapped budget keeps growing with the corpus.
 15. compress(defer_commit=True) leaves coverage, stamps, the drift EMA
     and the compress counter untouched in memory and on disk until the
     returned commit callable runs; dropping it discards the turn.
 16. A deferred-then-committed turn ends identical to the default
     commit-in-the-call path, and a second commit() call is a no-op.
 17. A message, a reply and a file keep every sentence in Russian, Greek,
     Arabic and Korean, and a sentence said twice is stored once.
 18. A reply keeps its short lines, the items of a list on shared rows,
     a line said twice in both its places, and every row reads word for
     word as in the reply, so a row still among the recent messages is
     recognized there. A line too long to encode is cut between words,
     never inside a number, and "Sure!" is not worth a row.
 19. Two programs on one conversation keep each other's rows: in turns,
     when both add before either saves, when one only reads, and when
     several save at once. Every row stays beside its own vector, a
     sentence both add is stored once, and a conversation wiped by one is
     not written back by the other, which drops its recent messages and
     whole files too. What each has shown is kept, a save that fails is
     no reason to stop, and rows an older version saved over come back.
     saltChat says what came in.
 20. A line that stands in two attached files is in the branch of each,
     also when two programs attach one file each. The same file attached
     again adds nothing, nor does a reply that repeats a file's line.
 21. A sentence said again by the same speaker is kept where it was said
     last, one living row of it, through a save, a size limit and a second
     program. The user's own words are stored when a reply said them
     first, a reply that repeats the user adds nothing, and without the
     option neither does anybody.
 22. A full disk and a folder that cannot be deleted are told as they are:
     the end of a session counts the sentences that were not saved, and
     /clear says "wiped" only when the files are gone.
 23. A state.pkl that names anything to be run is refused in one line that
     names the file, and nothing it names runs, whatever way it is
     written down. saltChat ends with that line. A link in the folder is
     refused too and nothing is written through it. A session saved with
     every switch on, also one given as a numpy number, opens again as it
     was saved, and so does one with the nine fields of the first version.
 21. A new conversation folder, and a sessions folder made for it, are
     open to this account alone, also when a fitted roster comes first.
     Folders that are there already keep the rights they have.
 22. A session with a lost, empty, cut or broken config.json or
     embeddings.npy, or both, opens with every sentence, reads the same
     context as before and is whole again after its next save. A save cut
     after any of its files leaves the one before it, and the first one
     leaves nothing or everything. A damaged state.pkl ends saltChat in
     one line, and a session that is open writes it anew.

Needs the BGE encoder (fetched to the HF cache on first use). The CPU
run takes under a minute. Refuses to run under `python -O`.

Usage:
    python scripts/chat_ingest_regression.py [--device cpu]
"""

import argparse
import contextlib
import io
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

if not __debug__:
    sys.exit("this harness is assert-based - run it without python -O")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from salt.chat.ingest import IngestWorker
from salt.engine.chat_text import keep_chat_unit
from salt.engine.compressor import load_bge
from salt.engine.session_trie import SessionTrie

BGE_MODEL = "BAAI/bge-small-en-v1.5"
DEDUP_COS = 0.92

ALPHABETS = {
    "Russian": (
        "Склад на Речной улице открывается в восемь часов утра.",
        "Код от задней двери меняют каждый понедельник вечером.",
        "Аренда составляет семьсот сорок евро в месяц.",
        "Ключ от подвала хранится у нашей соседки Марины."),
    "Greek": (
        "Η αποθήκη στην οδό Ποταμού ανοίγει στις οκτώ το πρωί.",
        "Ο κωδικός της πίσω πόρτας αλλάζει κάθε Δευτέρα βράδυ.",
        "Το ενοίκιο είναι εφτακόσια σαράντα ευρώ τον μήνα.",
        "Το κλειδί του υπογείου το κρατά η γειτόνισσα Μαρίνα."),
    "Arabic": (
        "يفتح المخزن في شارع النهر عند الساعة الثامنة صباحا.",
        "يتغير رمز الباب الخلفي مساء كل يوم اثنين.",
        "تبلغ قيمة الإيجار سبعمئة وأربعين يورو في الشهر.",
        "تحتفظ الجارة مارينا بمفتاح القبو في بيتها دائما."),
    "Korean": (
        "강변로에 있는 우리 창고는 매일 아침 여덟 시에 문을 엽니다.",
        "뒷문의 비밀번호는 매주 월요일마다 새로운 번호로 바뀝니다.",
        "월세는 한 달에 칠백사십 유로이고 매달 첫날에 보내야 합니다.",
        "지하실 열쇠는 옆집에 사는 이웃 마리나가 항상 보관하고 있습니다."),
}

R_ORIG = ("The reservoir holds four million liters and feeds the eastern "
          "irrigation district through the whole dry season.")
R_RESTATE = ("Remember, the reservoir holds four million liters and feeds "
             "the eastern irrigation district through the whole dry season.")

LONG_PASTE = " ".join(
    f"Paragraph {i} of the survey report covers the {w} network in detail, "
    f"including its maintenance backlog, seasonal load profile, and the "
    f"interconnects with the neighboring districts."
    for i, w in enumerate(
        "canal pumping filtration telemetry drainage storage".split()))

TRANSCRIPT = [
    ("How is the eastern irrigation district supplied through the summer?",
     R_ORIG + " Gravity feed covers the upper terraces without pumping."),
    (LONG_PASTE,
     "Noted - the survey flags the pumping and drainage networks as the "
     "two with the largest maintenance backlog."),
    ("Which network had the largest seasonal load swing in that survey?",
     R_RESTATE + " The pumping network shows the widest seasonal swing."),
    ("What would reduce the pumping network's summer load?",
     "Night irrigation windows and lining the upper canal would cut summer "
     "pumping load by roughly a quarter."),
]


def check_shared(tmp, tok, mdl, device):
    from salt.chat.cli import ChatState, fresh_conversation_id, settle
    from salt.engine import session_trie
    kw = dict(tokenizer=tok, model=mdl, device=device)
    said = ("The ladder is stored behind the red shelf in the garage.",
            "Our plumber is called Agron and he works on Saturdays.",
            "The spare fuses are in the tin box on the windowsill.",
            "The garden gate sticks when it rains for several days.",
            "The neighbour borrowed our long hose until next week.",
            "The cellar light needs a new bulb of sixty watts soon.")

    def opened(cid="shared"):
        return SessionTrie(cid, cache_dir=tmp, model_name=BGE_MODEL)

    def aligned(trie):
        own = session_trie.get_bge_sentence_embeddings(trie.texts, tok, mdl,
                                                       device)
        return (len(own) == len(trie.embeddings)
                and float((np.asarray(own) * trie.embeddings).sum(1).min())
                > 0.999)

    # in turns
    one, two = opened(), opened()
    one.add_turn(said[0], "user", **kw)
    assert two.refresh() and two.texts == [said[0]], two.texts
    assert not two.refresh(), "nothing was saved and yet it read again"
    two.add_turn(said[1], "user", **kw)
    assert one.refresh() and one.texts == list(said[:2]), one.texts

    # both add before either saves, one sentence twice
    one.add_turn(said[2], "user", save=False, **kw)
    two.add_turn(said[3], "user", **kw)
    two.add_turn(said[2], "assistant", **kw)
    one.add_turn(said[4], "assistant", save=False, **kw)
    one.save()
    whole = opened()
    assert whole.texts == [said[i] for i in (0, 1, 3, 2, 4)], whole.texts
    assert whole.turns == [0, 1, 2, 3, 5] and whole.n_turns == 6, whole.turns
    assert whole.load_repair is None and aligned(whole)
    # a second save before the next look adds nothing twice
    one.add_turn(said[5], "user", **kw)
    whole = opened()
    assert whole.texts[5:] == [said[5]] and aligned(whole), whole.texts
    assert one.refresh() and two.refresh()
    assert one.texts == two.texts == whole.texts and one.turns == whole.turns
    assert one.n_turns == two.n_turns == whole.n_turns == 7, (
        "looking again moved the turn numbers on")

    # one only reads, which saves what it showed
    late = "The attic window has to be painted before the winter."
    one.add_turn(late, "user", save=False, **kw)
    two.compress("Where is the ladder kept?", 0.5, **kw)
    one.save()
    whole = opened()
    assert whole.texts[-1] == late and whole.coverage, whole.texts
    # and shows more while the other one saves
    two.refresh()
    before = sum(two.coverage.values())
    one.refresh()
    one.add_turn("The boiler room key hangs behind the kitchen door.",
                 "user", **kw)
    two.compress("Who is our plumber and when does he work?", 0.5, **kw)
    assert sum(opened().coverage.values()) >= sum(
        two.coverage.values()) > before

    # a joined save keeps what the switches of a session remember too
    one.refresh()
    two.refresh()
    two.add_turn("The chimney was swept on the first Monday of May.",
                 "user", **kw)
    one.compress("Where is the ladder kept?", 0.5, stable_keys=True,
                 shift_damping=0.5, **kw)
    whole = opened()
    assert one.kw_order and one.drift_ema is not None
    assert (whole.kw_order, whole.drift_ema, whole.theme_admitted) == (
        one.kw_order, one.drift_ema, one.theme_admitted)

    # a save that fails leaves this one with its own copy
    one.refresh()
    one.add_turn("The bicycle pump was lent to the neighbour's son.", "user",
                 save=False, **kw)
    two.refresh()
    two.add_turn("The rain barrel leaks at the lower tap.", "user", **kw)

    def full():
        raise OSError("no space left")

    one.save = full
    n = one.n_sentences
    assert not one.refresh() and one.n_sentences == n and one.dirty
    del one.save
    assert one.refresh() and one.n_sentences == n + 1
    two.refresh()

    # an older version writes its own copy over the rest
    old = opened("older")
    old.add_turn(said[0], "user", **kw)
    new = opened("older")
    for line in said[1:4]:
        new.add_turn(line, "user", **kw)
    old.add_turn(said[4], "user", save=False, **kw)
    old._write()
    assert opened("older").texts == [said[0], said[4]]
    assert new.refresh(save=False) and new.texts == [said[0], said[4]]
    new = opened("older")
    new.add_turn(said[1], "user", **kw)
    new.add_turn(said[2], "user", **kw)
    old._write()
    assert new.refresh() and new.texts == [said[i] for i in (0, 4, 1, 2)]
    assert opened("older").texts == new.texts and aligned(new)

    # what the prompt says about it
    state = object.__new__(ChatState)
    state.trie, state.tail_max, state.full_attachments = two, 20, {}
    state.ingest = IngestWorker(synchronous=True)
    state.tail = [{"role": "user", "content": said[0]},
                  {"role": "assistant", "content": said[1]}]
    state.save_full_attachment("plan.txt", said[2])
    one.add_turn("The parcel for the upper flat stands behind the front door.",
                 "user", **kw)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        settle(state)
        settle(state)
    assert out.getvalue() == ("note: another program added 1 sentence(s) to "
                              "this conversation.\n"), out.getvalue()
    # both start one conversation, and this one is saved second
    for cid, wiped, line in (("fresh_a", False, said[1]),
                             ("fresh_b", False, said[0]),
                             ("fresh_c", True, said[1])):
        state.trie, other = opened(cid), opened(cid)
        state.trie.add_turn(said[0], "user", save=False, **kw)
        other.add_turn(line, "user", **kw)
        state.trie.save()
        if wiped:
            shutil.rmtree(other.cache_dir)
            other.cache_dir.mkdir()
        else:
            state.save_tail()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            settle(state)
        assert ("wiped" in out.getvalue()) == wiped, out.getvalue()
        assert bool(state.tail) != wiped, "the recent messages"
        if not wiped:
            news = line != said[0]
            assert state.trie.texts == [line, said[0]][not news:]
            assert ("added 1 sentence(s)" in out.getvalue()) == news
    state.trie = two
    state.tail = [{"role": "user", "content": said[0]},
                  {"role": "assistant", "content": said[1]}]
    for go_on in (False, True):     # wiped, and wiped and gone on with
        shutil.rmtree(one.cache_dir)
        one.cache_dir.mkdir()
        if go_on:
            one = opened()
            for line in said:
                one.add_turn(line, "user", **kw)
        state.save_tail()           # the answer was still being written
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            settle(state)
        assert "wiped" in out.getvalue(), out.getvalue()
        assert not state.tail and not state.full_attachments
        state.load_tail()
        assert not state.tail, "wiped messages are recent after a restart"
        assert two.n_sentences == (len(said) if go_on else 0)
        if go_on:
            break
        assert two.n_turns == 0 and not two.coverage
        anew = "The new boiler was put in by the same plumber in June."
        one.add_turn(anew, "user", **kw)
        assert opened().texts == [anew], "a wiped conversation came back"
        settle(state)
        state.tail = [{"role": "user", "content": anew},
                      {"role": "assistant", "content": said[1]}]
    assert fresh_conversation_id() != fresh_conversation_id()

    # several at once, on made-up vectors so the race is all that runs
    def vectors(texts, *a, **k):
        out = np.zeros((len(texts), 8), dtype=np.float32)
        for i, text in enumerate(texts):
            who, n = text.split()[1], int(text.split()[5])
            out[i, "ABCD".index(who)], out[i, 4 + n % 4] = n + 1, 1
        return out

    def attention(texts, *a, **k):
        return [{"word_labels": t.split(), "word_attns": [1.0] * 12,
                 "important_words": {"shared"}} for t in texts]

    def talk(who):
        trie = opened("race")
        for n in range(20):
            trie.refresh()
            trie.add_turn(f"Person {who} says thing number {n} about the "
                          f"long shared list.", "user", **kw)

    real = (session_trie.run_dense_attention,
            session_trie.get_bge_sentence_embeddings)
    session_trie.run_dense_attention = attention
    session_trie.get_bge_sentence_embeddings = vectors
    try:
        talkers = [threading.Thread(target=talk, args=(w,)) for w in "ABCD"]
        for t in talkers:
            t.start()
        for t in talkers:
            t.join()
        race = opened("race")
        assert race.n_sentences == len(set(race.texts)) == 80, (
            f"{race.n_sentences} of 80 rows survived four at once")
        assert race.load_repair is None and race.turns == list(range(80))
        assert np.array_equal(race.embeddings, vectors(race.texts)), (
            "a row sits beside another row's vector")
    finally:
        (session_trie.run_dense_attention,
         session_trie.get_bge_sentence_embeddings) = real
    print("two programs: rows added in turns, before a save, beside a read "
          "and by four at once all survive, each with its own vector")


def check_same_lines(tmp, tok, mdl, device):
    kw = dict(tokenizer=tok, model=mdl, device=device)
    clauses = ["Either party may end this agreement with thirty days of "
               "written notice.",
               "Payment is due within fourteen days after the invoice was "
               "received."]
    files = {"alder.txt": ["This contract is between Alder Bakery and the "
                           "Northgate Mill."] + clauses,
             "birch.txt": ["This contract is between Birch Hotel and the "
                           "Riverside Laundry."] + clauses}

    def attach(trie, name, **more):
        return trie.add_turn("", "doc", source=name, sentences=files[name],
                             **kw, **more)["added"]

    def held(trie):
        return {name: [t for t, s in zip(trie.texts, trie.sources)
                       if s == name] for name in files}

    trie = SessionTrie("same-lines", cache_dir=tmp, model_name=BGE_MODEL)
    trie.add_turn(clauses[0], "user", **kw)
    for name in files:
        assert attach(trie, name) == 3 and attach(trie, name) == 0, name
    assert held(trie) == files, held(trie)
    assert trie.add_turn(clauses[1], "assistant", **kw)["added"] == 0

    one, two = (SessionTrie("same-lines-shared", cache_dir=tmp,
                            model_name=BGE_MODEL) for _ in range(2))
    attach(one, "alder.txt", save=False)
    attach(two, "birch.txt")
    one.save()
    whole = SessionTrie("same-lines-shared", cache_dir=tmp,
                        model_name=BGE_MODEL)
    assert held(whole) == files, held(whole)
    print("same lines: two files that share clauses hold all of theirs, "
          "attached by one program or by two")


def check_said_again(tmp, tok, mdl, device):
    from salt.engine import session_trie
    kw = dict(tokenizer=tok, model=mdl, device=device)
    monday, thursday, other = (
        "We ship the new version on Monday morning.",
        "We ship the new version on Thursday evening.",
        "The release notes are written by the support team.")

    def opened(cid):
        return SessionTrie(cid, cache_dir=tmp, model_name=BGE_MODEL)

    def alive(trie):
        assert trie._live_kw_df() == Counter(
            k for kw, on in zip(trie.keyword_weights, trie.alive) if on
            for k in kw), "the keyword counts lost their rows"
        return [t for t, on in zip(trie.texts, trie.alive) if on]

    for cid, more, want in (
            ("again-off", {}, [monday, thursday]),
            ("again-gate", {"renew": True, "dedup_cos": 0.999},
             [monday, thursday]),
            ("again", {"renew": True}, [thursday, monday])):
        trie = opened(cid)
        for line in (monday, thursday, monday):
            trie.add_turn(line, "user", **kw, **more)
        assert alive(trie) == want, (cid, trie.texts, trie.alive)
        assert alive(opened(cid)) == want, cid
    assert trie.turns == [0, 1, 2] and trie.n_renewed == 1
    assert trie.add_turn(monday.upper(), "assistant", renew=True,
                         **kw)["added"] == 0, "an echo took the user's place"
    trie.add_turn(other, "assistant", renew=True, **kw)
    assert trie.add_turn(other, "user", renew=True, **kw)["added"] == 1
    assert alive(trie) == [thursday, monday, other, other]
    # the older of the two goes first, and the text is still known
    trie.add_turn("The build takes forty minutes on the old machine.", "user",
                  renew=True, max_sentences=2, **kw)
    assert alive(trie)[0] == other and trie.n_alive == 2, alive(trie)
    assert trie.add_turn(other, "assistant", renew=True, **kw)["added"] == 0

    # a reply that gives a long text again costs what is new in it
    met, encode = [], session_trie.get_bge_sentence_embeddings
    trie, rope = opened("again-long"), "The tug needs a new rope."
    trie.add_turn(f"{monday} {thursday}", "assistant", **kw)
    with mock.patch.object(session_trie, "get_bge_sentence_embeddings",
                           lambda new, *args: met.extend(new) or encode(
                               new, *args)):
        for more in (rope, ""):
            trie.add_turn(f"{monday} {thursday} {more}", "assistant",
                          renew=True, **kw)
    assert met == [rope], met
    assert alive(trie) == [rope, monday, thursday], alive(trie)
    first, last = trie.texts.index(monday), len(trie.texts) - 2
    assert (trie.embeddings[first] == trie.embeddings[last]).all()
    assert trie.keyword_weights[first] == trie.keyword_weights[last] != {}

    one, two = opened("again-shared"), opened("again-shared")
    one.add_turn(monday, "user", **kw)
    two.refresh()
    one.add_turn(thursday, "user", renew=True, save=False, **kw)
    one.add_turn(monday, "user", renew=True, save=False, **kw)
    two.add_turn(other, "assistant", renew=True, **kw)
    two.add_turn(monday, "user", renew=True, **kw)
    one.save()
    assert alive(opened("again-shared")) == [other, thursday, monday], (
        opened("again-shared").texts)
    print("said again: a repeated sentence stands where it was said last, "
          "one row of it, also between two programs")


def check_told(tmp, tok, mdl, device):
    from salt.chat import cli
    kw = dict(tokenizer=tok, model=mdl, device=device)
    said = ("The plumber replaced the kitchen valve on the second of May.",
            "Anna keeps the spare keys in the blue box by the door.",
            "The heating bill for the winter came to nine hundred euros.")
    state = object.__new__(cli.ChatState)
    trie = state.trie = SessionTrie("told", cache_dir=tmp / "told",
                                    model_name=BGE_MODEL)
    trie.add_turn(said[0], "user", **kw)
    assert cli.saved_line(trie, True).startswith("Session saved"), trie.dirty
    assert "last exchange may not" in cli.saved_line(trie, False)

    def full():
        raise OSError(28, "No space left on device")
    trie._write = full
    for line in said[1:]:
        try:
            trie.add_turn(line, "user", **kw)
        except OSError:
            pass
    told = cli.saved_line(trie, True)
    assert told.startswith("warning: 2 sentences of this"), told
    del trie._write
    trie.save()
    assert cli.saved_line(trie, True).startswith("Session saved")

    opened = []
    state.new_trie = lambda cid, save_old: opened.append((cid, save_old))
    delete, root = shutil.rmtree, cli.SESSIONS_DIR
    cli.SESSIONS_DIR = tmp / "told"
    for works in (False, True):
        out = io.StringIO()
        shutil.rmtree = delete if works else (lambda *a, **k: None)
        try:
            with contextlib.redirect_stdout(out):
                cli.handle_command("/clear", state)
        finally:
            shutil.rmtree = delete
        assert out.getvalue().startswith(
            "Session 'told' wiped." if works
            else "Session 'told' was not wiped: 3 file(s) in "), out.getvalue()
        assert trie.cache_dir.exists() != works
    cli.SESSIONS_DIR = root
    assert opened == [("told", False)] * 2
    print("told as it is: a full disk is counted in sentences at the end, "
          "/clear says wiped only when the files are gone")


def start_chat(sessions, cid, tok, mdl):
    """saltChat started on one session, with no chat model behind it: its
    exit code, what it said and its error lines."""
    from salt.chat import cli

    def make_runner(*args, **kwargs):
        raise RuntimeError("no model here")

    out, err = io.StringIO(), io.StringIO()
    with mock.patch.multiple(
            cli, SESSIONS_DIR=sessions, make_runner=make_runner,
            load_bge=lambda *a: (tok, mdl),
            resolve_model=lambda name: {"alias": name, "downloaded": True}), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(["--model", "m", "--device", "cpu",
                         "--conversation-id", cid])
    return code, out.getvalue(), err.getvalue().splitlines()


FIRST_FIELDS = ("texts", "roles", "turns", "n_words", "keyword_weights",
                "coverage", "seen_hashes", "next_sentence_index",
                "next_turn_index")


def check_plain(tmp, tok, mdl, device):
    from salt.agents import provision
    kw = dict(tokenizer=tok, model=mdl, device=device)
    marker = tmp / "planted"

    class Plant:
        def __reduce__(self):
            return os.mkdir, (str(marker),)

    kept = SessionTrie("plain", cache_dir=tmp, model_name=BGE_MODEL)
    for i, part in enumerate("pump valve filter gasket meter panel".split()):
        kept.add_turn(f"The {part} of line {i} was serviced by the night "
                      f"crew on Monday.", ("user", "worker")[i % 2],
                      source="log.txt" if i == 5 else None,
                      origin="qwen05" if i % 2 else None,
                      filed_at=np.float64(1.7e9 + 9000 * i), **kw)
    for i, on in enumerate(({"stable_keys": True}, {"row_coverage": True},
                            {"shift_damping": np.float64(0.3)})):
        kept.compress("Which line had its filter serviced?", np.float64(0.5),
                      coverage_half_life=np.float64(2.0), episode_gap=1.0,
                      assistant_weight=0.5, shift_margin=-1.0, **on, **kw)
    sp = kept.cache_dir / "state.pkl"
    good = sp.read_bytes()
    again = SessionTrie("plain", cache_dir=tmp, model_name=BGE_MODEL)
    assert again.load_repair is None and again.row_shown and again.kw_order
    for name in ("texts", "origins", "timestamps", "coverage", "row_shown",
                 "row_turn", "kw_order", "theme_admitted", "drift_ema"):
        assert getattr(again, name) == getattr(kept, name), name

    by_name = f"cposix\nmkdir\n(V{marker}\ntR.".encode()
    for planted in (pickle.dumps(Plant()), pickle.dumps(Plant(), 0), by_name,
                    f"(V{marker}\niposix\nmkdir\n.".encode(),
                    pickle.dumps({"texts": [Plant()]}),
                    pickle.dumps(SimpleNamespace(texts=[]))):
        sp.write_bytes(planted)
        try:
            SessionTrie("plain", cache_dir=tmp, model_name=BGE_MODEL)
            raise AssertionError(f"{planted[:40]} was opened")
        except ValueError as exc:
            assert str(sp) in str(exc) and "\n" not in str(exc), exc
        code, _, err = start_chat(tmp, "plain", tok, mdl)
        assert code == 1 and len(err) == 1 and str(sp) in err[0], err
        assert not marker.exists(), f"{planted[:40]} ran"

    sp.write_bytes(good)
    outside = tmp / "outside"
    for name in ("load_repairs.jsonl", "state.pkl.tmp", "kvtrace/events"):
        link = kept.cache_dir / name
        link.parent.mkdir(exist_ok=True)
        link.symlink_to(outside)
        code, _, err = start_chat(tmp, "plain", tok, mdl)
        assert code == 1 and len(err) == 1 and str(link) in err[0], err
        link.unlink()
    (kept.cache_dir / provision.ROSTER_FILENAME).symlink_to(outside)
    provision.write_roster(SimpleNamespace(ok=True, text=lambda: "{}"),
                           kept.cache_dir)
    assert not outside.exists(), "a file outside was written"

    state = pickle.loads(good)
    sp.write_bytes(pickle.dumps({k: state[k] for k in FIRST_FIELDS}))
    first = SessionTrie("plain", cache_dir=tmp, model_name=BGE_MODEL)
    assert first.texts == kept.texts and all(first.alive), first.texts
    print("opening: a state file that names anything to run is refused in "
          "one line and nothing runs, a folder with a link in it as well, "
          "and one with every switch on or with the first version's fields "
          "opens as saved")


def check_private(tmp):
    from salt.agents import provision
    from salt.chat.folder import list_sessions

    def rights(path):
        return oct(path.stat().st_mode & 0o777)

    fit = SimpleNamespace(ok=True, text=lambda: "{}")
    before = os.umask(0o002)
    try:
        root = tmp / "private" / "sessions"
        first = SessionTrie("first", cache_dir=root, model_name=BGE_MODEL)
        assert rights(root) == rights(first.cache_dir) == "0o700", (
            rights(root), rights(first.cache_dir))
        other = tmp / "fitted" / "sessions" / "auto"
        provision.write_roster(fit, other)
        assert rights(other) == rights(other.parent) == "0o700"

        # nobody asked for the folders that are there to be closed
        root.chmod(0o755)
        first.cache_dir.chmod(0o775)
        again = SessionTrie("first", cache_dir=root, model_name=BGE_MODEL)
        again.save()
        assert rights(root) == "0o755"
        assert rights(again.cache_dir) == "0o775"
        new = SessionTrie("second", cache_dir=root, model_name=BGE_MODEL)
        assert rights(new.cache_dir) == "0o700"
        # one that is closed to this account is listed, not in the way
        new.cache_dir.chmod(0)
        listed = {s["conversation_id"] for s in list_sessions(root)}
        new.cache_dir.chmod(0o700)
        assert listed == {"first", "second"}, listed
    finally:
        os.umask(before)
    print("rights: a new conversation is closed to other accounts, and a "
          "folder that was there is left as it was")


def check_damage(tmp, tok, mdl, device):
    from salt.agents import ledger, trace
    from salt.chat.kvtrace import KVTrace
    kw = dict(tokenizer=tok, model=mdl, device=device)
    root = tmp / "damage"
    said = [f"The {part} of line {i} was checked by {who} on Monday."
            for i, (part, who) in enumerate((
                ("gasket", "Mira"), ("filter", "Jonas"), ("valve", "Ada"),
                ("meter at https://meter.example/2", "Boris"),
                ("panel", "Lena")))]
    asked = "Who checked the gasket?"

    def opened(cid="good", where=root):
        return SessionTrie(cid, cache_dir=where, model_name=BGE_MODEL)

    def reads(trie):
        return trie.compress(asked, 0.4, defer_commit=True, **kw)["context"]

    def settings(folder):
        return json.loads((folder / "config.json").read_text())

    def copied():
        shutil.rmtree(root / "copy", ignore_errors=True)
        return Path(shutil.copytree(root / "good", root / "copy"))

    good = opened()
    for line in said:
        good.add_turn(line, "user", **kw)
    good.compress(asked, 0.3, **kw)
    context = reads(good)
    assert "Mira" in context, context
    harms = {"lost": Path.unlink, "empty": lambda p: p.write_bytes(b""),
             "cut": lambda p: p.write_bytes(p.read_bytes()[:-200]),
             "zeros": lambda p: p.write_bytes(bytes(p.stat().st_size)),
             "broken": lambda p: p.write_bytes(bytes(range(128, 256)))}

    for names in (["config.json"], ["embeddings.npy"],
                  ["config.json", "embeddings.npy"]):
        for kind, harm in harms.items():
            folder = copied()
            for name in names:
                harm(folder / name)
            got = opened("copy")
            lost = len(said) if "embeddings.npy" in names else 0
            assert got.texts == said and got.coverage == good.coverage, kind
            assert (got.load_repair or {}).get("lost_vectors", 0) == lost
            if len(names) == 2:     # nothing to rank by yet
                assert got.closest_words(good.embeddings[0]) == 0
            assert reads(got) == context, (names, kind)
            assert np.allclose(got.embeddings, good.embeddings, atol=1e-5)
            assert got.dirty
            got.save()
            again = opened("copy")
            assert again.load_repair is None and not again.dirty, kind
            assert settings(folder) == dict(settings(good.cache_dir),
                                            conversation_id="copy"), kind
    folder = copied()
    (folder / "embeddings.npy").unlink()
    got = opened("copy")
    got.add_turn("The spare fuse is in the drawer of the porter.", "user",
                 **kw)
    assert np.allclose(opened("copy").embeddings[:-1], good.embeddings,
                       atol=1e-5), "a message joined sentences without vectors"

    # the state file holds what was said, and nothing stands in for it
    for kind in ("empty", "cut", "zeros", "broken", b"\x80\x04]\x94.",
                 pickle.dumps({"texts": said}),
                 pickle.dumps(dict.fromkeys(FIRST_FIELDS, 7))):
        folder = copied()
        if isinstance(kind, bytes):
            (folder / "state.pkl").write_bytes(kind)
        else:
            harms[kind](folder / "state.pkl")
        code, _, err = start_chat(root, "copy", tok, mdl)
        assert code == 1 and len(err) == 1, (kind, err)
        assert str(folder / "state.pkl") in err[0] and "damaged" in err[0], err
    folder = copied()
    live = opened("copy")
    live.add_turn("The spare key hangs in the porter's lodge.", "user",
                  save=False, **kw)
    (folder / "state.pkl").write_bytes(b"")
    assert not live.refresh() and live.dirty and live.n_sentences == 6
    live.save()
    assert opened("copy").texts == live.texts

    # a save that stops after any number of its files
    class Stop(BaseException):
        pass

    def save_cut(trie, after):
        real, done = trie._atomic_write, []

        def write(*args, **kwargs):
            if len(done) == after:
                raise Stop
            done.append(real(*args, **kwargs))
        trie._atomic_write = write
        try:
            trie.save()
            raise AssertionError("the save was not cut")
        except Stop:
            pass

    for after in range(3):
        cid = f"cut{after}"
        for n in (1, 2, 3):         # the first save, and two later ones
            trie = opened(cid)
            assert trie.texts == said[:n - 1] and trie.n_turns == n - 1
            trie.add_turn(said[n - 1], "user", save=False, **kw)
            save_cut(trie, after)
            again = opened(cid)
            assert again.texts == said[:n - 1], (after, n, again.texts)
            again.add_turn(said[n - 1], "user", **kw)
            again = opened(cid)
            assert again.texts == said[:n] and again.load_repair is None
            assert np.allclose(again.embeddings, good.embeddings[:n],
                               atol=1e-5), (after, n)

    # the other files of a session, torn inside a letter
    folder = copied()
    (folder / "kvtrace").mkdir()
    torn = b'{"turn": 4, "token_rows": [0, 0]}\n{"text": "caf\xc3'
    for path in (folder / "kvtrace" / "events.jsonl",
                 ledger.ledger_path(folder), trace.trace_path(folder)):
        path.write_bytes(torn)
    assert KVTrace(folder).turn == 5
    assert ledger.read(folder).warnings and trace.read(folder).warnings
    (folder / "embeddings.npy").unlink()
    code, out, _ = start_chat(root, "copy", tok, mdl)
    assert "computing the lost vectors of 5 sentences again" in out, out
    print("damage: a session with lost or broken vectors or settings reads "
          "as before, a cut save leaves the one before it, and a damaged "
          "state file ends the start in one line")


def run_transcript(mode, cache_dir, tok, mdl, device, budget):
    """One full session in the given mode, mirroring chat_turn's order.
    Returns (trie, per-turn log, worker-or-None)."""
    trie = SessionTrie(f"ingest-{mode}", cache_dir=cache_dir,
                       model_name=BGE_MODEL)
    kw = dict(tokenizer=tok, model=mdl, device=device, dedup_cos=DEDUP_COS)
    worker = None
    if mode != "direct":
        worker = IngestWorker(
            journal_path=trie.cache_dir / "ingest_failures.jsonl",
            synchronous=(mode == "sync"))
    per_turn = []
    for user, assistant in TRANSCRIPT:
        if worker is not None:
            fails = worker.drain()          # the dispatch/chat_turn barrier
            assert not fails, f"{mode}: unexpected ingest failures {fails}"
        sel = []
        if trie.n_sentences:
            comp = trie.compress(query=user, budget_pct=budget,
                                 tokenizer=tok, model=mdl, device=device)
            sel = list(comp["selected_sent_idx"])
        if mode == "background":
            # chat_turn's order: the user line encodes during generation
            # while the main thread re-reads pre-turn rows, exactly like
            # kvtrace.record_turn
            n_pre = trie.n_sentences
            pre_rows = [(trie.texts[i], trie.n_words[i])
                        for i in range(n_pre)]
            worker.submit(lambda u=user: trie.add_turn(u, "user",
                                                       save=False, **kw),
                          label="user-message ingest", payload=user)
            while True:
                busy = worker.pending > 0
                for i in range(n_pre):
                    assert (trie.texts[i], trie.n_words[i]) == pre_rows[i], (
                        "a pre-turn row changed while the user-line job "
                        "was in flight - record_turn's index-stability "
                        "assumption is broken")
                if not busy:            # one full settled pass, then stop
                    break
            worker.submit(lambda a=assistant: trie.add_turn(a, "assistant",
                                                            save=False,
                                                            **kw),
                          label="assistant-message ingest", payload=assistant)
            worker.submit(lambda: trie.save() if trie.dirty else None,
                          label="session save")
        elif mode == "sync":
            worker.submit(lambda u=user: trie.add_turn(u, "user", **kw),
                          label="user-message ingest", payload=user)
            worker.submit(lambda a=assistant: trie.add_turn(a, "assistant",
                                                            **kw),
                          label="assistant-message ingest", payload=assistant)
        else:
            trie.add_turn(user, "user", **kw)
            trie.add_turn(assistant, "assistant", **kw)
        per_turn.append({"sel": sel})
    if worker is not None:
        assert worker.drain() == [], f"{mode}: failures at final drain"
    return trie, per_turn, worker


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--budget", type=float, default=0.35)
    ap.add_argument("--keep", action="store_true",
                    help="keep the temp session dirs for inspection")
    args = ap.parse_args()

    # assert 1: overlap + FIFO, no encoder needed
    w = IngestWorker()
    gate, started, order = threading.Event(), threading.Event(), []
    w.submit(lambda: (started.set(), gate.wait(), order.append(-1)),
             label="gated")
    assert started.wait(5) and not order, (
        "submit did not return while the job was pending - the prompt-"
        "return property is broken")
    assert w.pending == 1
    for i in range(100):
        w.submit(lambda i=i: order.append(i))
    threading.Timer(0.2, gate.set).start()
    t0 = time.monotonic()
    assert w.drain() == []
    assert time.monotonic() - t0 >= 0.15, "drain returned before the gated job"
    assert order == [-1] + list(range(100)), (
        "queued jobs did not run strictly FIFO - the single-mutator "
        "ordering is broken")
    w.close()
    print("overlap + FIFO: submit non-blocking, drain exact, 101 jobs in order")

    # --turns file parsing (pure, no encoder): json array, jsonl, bare
    # strings, field auto-detect + override, and the ambiguous-item refusal
    from salt.chat.cli import load_turns, _turn_text
    def chat_items(path):
        loaded = load_turns(path)
        assert all(t.offload is None for t in loaded), (
            f"a plain item was read as a delegation: {loaded}")
        return [(t.id, t.text) for t in loaded]
    with tempfile.TemporaryDirectory() as td:
        arr = Path(td) / "a.json"
        arr.write_text(json.dumps([{"id": "test-0", "puzzle": "solve me"},
                                   {"id": "test-1", "puzzle": "and me"}]))
        assert chat_items(str(arr)) == [("test-0", "solve me"),
                                        ("test-1", "and me")]
        jl = Path(td) / "b.jsonl"
        jl.write_text('{"id":"a","question":"Q1"}\n'
                      '{"id":"b","question":"Q2"}\n')
        assert chat_items(str(jl)) == [("a", "Q1"), ("b", "Q2")]
        strs = Path(td) / "c.json"
        strs.write_text(json.dumps(["hi", "there"]))
        assert chat_items(str(strs)) == [(None, "hi"), (None, "there")]
    assert _turn_text({"id": "x", "body": "B"}, "body", 0) == "B"
    assert _turn_text({"prompt": "P", "text": "T"}, None, 0) == "P"
    try:
        _turn_text({"a": "1", "b": "2"}, None, 0)
        raise AssertionError("ambiguous turn item did not raise")
    except ValueError:
        pass
    print("--turns parsing: json array, jsonl, bare strings, field "
          "auto-detect and override, ambiguous item rejected")

    # short-turn predicate (pure, no encoder): the four W9 utterances pass,
    # junk still drops, and the filter without keep= still drops them all
    from salt.engine.chat_text import is_short_unit
    from salt.engine.sentence_filter import filter_texts
    for t in ("yes", "Go with option B.", "the second one",
              "no, use PostgreSQL"):
        assert is_short_unit(t), f"short decisive turn rejected: {t!r}"
    for t in ("https://example.com/decision", "?!.,",
              "This ordinary sentence is long enough to pass the junk "
              "filter's length gates entirely on its own."):
        assert not is_short_unit(t), f"non-target unit kept: {t!r}"
    kept, *_ = filter_texts(["yes", "no, use PostgreSQL"], aggressive=True,
                            remove_urls=True, deduplicate=True,
                            strip_urls=True, lenient=True)
    assert kept == [], (
        "chat-ingest filter defaults now keep short turns WITHOUT keep= - "
        "sentence_filter's frozen behavior changed")
    print("short turns: predicate keeps the four W9 utterances, drops "
          "junk, filter still drops them without keep=")

    # fuse helpers (pure): acks are classified, the fused unit carries
    # both the utterance and the question it answers
    from salt.chat.shortturn import acknowledgement_only, fuse_with_question
    for t in ("yes", "ok sure", "the second one"):
        assert acknowledgement_only(t), f"ack not classified: {t!r}"
    for t in ("no, use PostgreSQL", "go with option B"):
        assert not acknowledgement_only(t), f"non-ack classified: {t!r}"
    fused = fuse_with_question("the second one",
                               "Two choices.\nRed option, or the blue one?")
    assert "the second one" in fused and "blue one?" in fused, fused
    assert "Two choices" not in fused, (
        "fuse quoted more than the last sentence of the reply")
    print("short turns: fuse quotes the answered question, acks classified")

    # memory cap plumbing (pure, no encoder): parse, off, auto with a
    # stub runner, explicit int conversion, and the floor
    import types as _types
    from salt.chat.cli import (MEMORY_CAP_FLOOR_WORDS, memory_word_cap,
                               parse_memory_cap, prompt_fixed_tokens,
                               MEMORY_CAP_AUTO_TOKENS)
    assert parse_memory_cap("off") == "off"
    assert parse_memory_cap("auto") == "auto"
    assert parse_memory_cap("window") == "window"
    assert parse_memory_cap("4000") == 4000
    assert parse_memory_cap("-3") is None and parse_memory_cap("x") is None

    class _StubRunner:
        alias = "stub"
        def __init__(self, budget):
            self._b = budget
        def input_budget(self):
            return self._b

    stub = _types.SimpleNamespace(
        runner=_StubRunner(100000), full_attachments={"a.txt": "alpha beta"},
        tail=[{"role": "user", "content": "one two"},
              {"role": "assistant", "content": "three four five"}],
        trie=_types.SimpleNamespace(attached_sources=[], n_sentences=0),
        count_tokens=lambda text: len(text.split()),
        _fixed_tokens_cache=None, memory_cap="off", tokens_per_word=1.6)
    assert memory_word_cap(stub) is None, "off must disable the cap"
    fixed = prompt_fixed_tokens(stub)
    assert fixed and fixed > 5, "fixed cost missed the prompt components"
    stub.full_attachments = {"a.txt": "alpha beta gamma"}
    assert prompt_fixed_tokens(stub) == fixed + 1, (
        "a file replaced under its own name kept its old size")
    stub.full_attachments = {"a.txt": "alpha beta"}
    stub.memory_cap = "window"
    wide = memory_word_cap(stub, "the user line")
    assert wide and wide > MEMORY_CAP_FLOOR_WORDS, wide
    stub.memory_cap = "auto"
    ceiling = int(MEMORY_CAP_AUTO_TOKENS / 1.6)
    assert memory_word_cap(stub, "the user line") == ceiling, (
        "auto on a wide window must stop at the ceiling")
    assert wide > ceiling, "the window fit must sit above the ceiling here"
    stub.runner = _StubRunner(fixed + 100)
    stub._fixed_tokens_cache = None
    tight = memory_word_cap(stub, "the user line")
    assert tight == MEMORY_CAP_FLOOR_WORDS, (
        f"a tight window must land on the floor, got {tight}")
    stub.memory_cap = "window"
    assert memory_word_cap(stub, "the user line") == MEMORY_CAP_FLOOR_WORDS
    stub.runner = None
    assert memory_word_cap(stub) is None, "window needs a runner"
    stub.memory_cap = "auto"
    assert memory_word_cap(stub) == ceiling, (
        "auto without a runner must still apply the ceiling")
    stub.memory_cap = 320
    assert memory_word_cap(stub) == int(320 / 1.6)
    print("memory cap: off/auto/window/int parse and convert, auto fits "
          "the window under the ceiling, window fits alone, floor holds "
          "when the window is tight, a file attached again is counted anew")

    print(f"Loading BGE encoder {BGE_MODEL} on {args.device} ...")
    tok, mdl = load_bge(BGE_MODEL, args.device)
    tmp = Path(tempfile.mkdtemp(prefix="salt_ingest_regression_"))
    try:
        # assert 2: three-way identity - direct vs sync worker vs background
        runs = {m: run_transcript(m, tmp, tok, mdl, args.device, args.budget)
                for m in ("direct", "sync", "background")}
        base, base_turns, _ = runs["direct"]
        assert base.n_near_dups >= 1, (
            "the engineered restatement did not fire the near-dup gate - "
            "the gate-through-the-worker check is void (encoder change?)")
        for mode in ("sync", "background"):
            t, turns, _ = runs[mode]
            for attr in ("texts", "roles", "turns", "sources", "n_words",
                         "keyword_weights", "coverage", "drift_ema",
                         "n_near_dups", "_seen_hashes"):
                assert getattr(t, attr) == getattr(base, attr), (
                    f"{mode}: trie.{attr} diverged from the direct run - "
                    f"backgrounding is visible in selection state")
            assert np.array_equal(t.embeddings, base.embeddings), (
                f"{mode}: embeddings diverged from the direct run")
            assert [x["sel"] for x in turns] == [x["sel"] for x in base_turns], (
                f"{mode}: per-turn selections diverged from the direct run")
            log_a = (base.cache_dir / "near_dups.jsonl").read_text()
            log_b = (t.cache_dir / "near_dups.jsonl").read_text()
            assert log_a == log_b, (
                f"{mode}: near-dup log records differ from the direct run")
        print(f"identity: direct == sync == background over "
              f"{len(TRANSCRIPT)} turns ({base.n_sentences} sentences, "
              f"{base.n_near_dups} near-dup suppressed, embeddings "
              f"byte-identical)")

        # assert 11 (persistence half)
        disk_direct = SessionTrie("ingest-direct", cache_dir=tmp,
                                  model_name=BGE_MODEL)
        for mode in ("sync", "background"):
            rl = SessionTrie(f"ingest-{mode}", cache_dir=tmp,
                             model_name=BGE_MODEL)
            assert rl.is_loaded, f"{mode}: session did not reload"
            for attr in ("texts", "roles", "turns", "sources", "n_words",
                         "keyword_weights", "coverage", "drift_ema",
                         "n_near_dups", "n_turns", "_seen_hashes"):
                assert getattr(rl, attr) == getattr(disk_direct, attr), (
                    f"{mode}: reloaded {attr} differs from the direct "
                    f"run's - coalesced saving lost state")
            assert np.array_equal(rl.embeddings, disk_direct.embeddings), (
                f"{mode}: reloaded embeddings differ from the direct run's")
        print("persistence: coalesced background disk state reloads "
              "identical to per-call-saved direct")

        # short turns through the real ingest path: keep= admits the unit,
        # default ingest still drops it
        st = SessionTrie("shortturn", cache_dir=tmp, model_name=BGE_MODEL)
        info = st.add_turn("no, use PostgreSQL", role="user", tokenizer=tok,
                           model=mdl, device=args.device)
        assert info["added"] == 0, (
            "a short user turn entered the trie with keep=None - the "
            "default-off contract is broken")
        info = st.add_turn("no, use PostgreSQL", role="user", tokenizer=tok,
                           model=mdl, device=args.device,
                           keep=is_short_unit)
        assert info["added"] == 1 and st.roles[-1] == "user", (
            "keep=is_short_unit did not ingest the short user turn")
        print("short turns: add_turn keeps the decision under keep=, "
              "drops it by default")

        # an answer that is only a number, from either side
        import types
        from salt.chat.cli import add_to_trie
        answers = SessionTrie("answers", cache_dir=tmp, model_name=BGE_MODEL)
        ns = types.SimpleNamespace(trie=answers, bge_tok=tok, bge_model=mdl,
                                   bge_device=args.device, dedup_cos=None,
                                   max_sentences=None, short_turns="keep")
        said = [("user", "42"), ("user", "$1,500"), ("assistant", "740"),
                ("user", "+355 69 123 4567")]
        for role, text in said:
            add_to_trie(ns, text, role, save=False)
        add_to_trie(ns, "No, it is 41\n10/12/2025\n12 14 19", "user",
                    save=False)
        assert list(zip(answers.roles, answers.texts)) == said + [
            ("user", t) for t in ("No, it is 41", "10/12/2025", "12 14 19")
        ], answers.texts
        call = "For more information call Mr Abels on 0151 998877."
        assert add_to_trie(ns, call, "assistant", save=False)["added"]
        assert add_to_trie(ns, f"({call})", "user", save=False)["added"]
        ns.short_turns = "off"
        assert not add_to_trie(ns, "43", "user", save=False)["added"], (
            "--short-turns off keeps a number")
        print("short turns: a number, a date, an amount and a phone number "
              "are kept as they were said, and so is a sentence that reads "
              "like a cross reference")

        # fuse through the real add_to_trie wiring: an ack is stored fused
        # with its question, a non-ack short turn stays verbatim
        ns = types.SimpleNamespace(trie=st, bge_tok=tok, bge_model=mdl,
                                   bge_device=args.device, dedup_cos=None,
                                   max_sentences=None, short_turns="fuse")
        info = add_to_trie(ns, "the second one", "user", save=False,
                           context="Do you want the red option, or the "
                                   "blue option?")
        assert info["added"] == 1, "fused ack did not enter the trie"
        assert ("the second one" in st.texts[-1]
                and "blue option?" in st.texts[-1]), st.texts[-1]
        info = add_to_trie(ns, "no, use MariaDB", "user", save=False,
                           context="SQLite then?")
        assert info["added"] == 1 and st.texts[-1] == "no, use MariaDB", (
            "a content-bearing short turn was not stored verbatim in "
            "fuse mode")
        print("short turns: fuse stores ack+question, content-bearing "
              "short turns stay verbatim")

        # a fused reversal must survive --dedup-cos: fusion pads both acks
        # with the SAME quoted question, so "yes [Q]" and "no [Q]" score
        # above the gate (~0.96 on a real encoder). The gate must not see
        # fused acks, or memory keeps the OPPOSITE decision. The general
        # keep-path reversal stays a documented cosine-gate limit, not fixed.
        gated = SessionTrie("fuse_dedup", cache_dir=tmp, model_name=BGE_MODEL)
        gns = types.SimpleNamespace(trie=gated, bge_tok=tok, bge_model=mdl,
                                    bge_device=args.device, dedup_cos=0.92,
                                    max_sentences=None, short_turns="fuse")
        q = "Should we migrate the store to PostgreSQL?"
        y = add_to_trie(gns, "yes", "user", save=False, context=q)
        n = add_to_trie(gns, "no", "user", save=False, context=q)
        assert y["added"] == 1 and n["added"] == 1 and n["near_dups"] == 0, (
            "a fused reversal was dropped by --dedup-cos - memory would keep "
            f"the opposite decision (yes={y}, no={n})")
        assert gated.n_sentences == 2, (
            f"both fused acks must be stored, got {gated.n_sentences}")
        cos = float(np.dot(gated.embeddings[-2], gated.embeddings[-1]))
        assert cos >= 0.92, (
            f"fixture: fused reversal cosine {cos:.4f} is below the gate, so "
            "the assertion would hold even without the exemption")
        print(f"short turns: a fused reversal survives --dedup-cos "
              f"(cosine {cos:.4f} >= gate, gate exempts fused acks)")

        # assert 12: the CORPUS (not merely the embedding input) keeps
        # code, tables and link sentences as typed
        tf = SessionTrie("faithful", cache_dir=tmp, model_name=BGE_MODEL)
        tf.add_turn("The cache is a HashMap<String, Vec<u8>> guarded by "
                    "one mutex per shard.\n"
                    "| Model | Score | Latency |\n"
                    "| tiny | 61.2 | 12ms |\n"
                    "The eviction notes live at https://ex.io/cache so "
                    "read them before tomorrow.",
                    role="user", tokenizer=tok, model=mdl,
                    device=args.device)
        wiki = [f"Our wiki: https://wiki.example/{p}" for p in "ab"]
        for role in ("user", "assistant"):
            tw = SessionTrie(f"links-{role}", cache_dir=tmp,
                             model_name=BGE_MODEL)
            for line in (*wiki, wiki[0].replace(": ", ":\n"),
                         "https://ex.io/plan", "https://ex.io/" + "x" * 200):
                tw.add_turn(line, role, tokenizer=tok, model=mdl,
                            device=args.device,
                            keep=keep_chat_unit if role == "user" else None)
            assert tw.texts == [*wiki, "https://ex.io/plan"], tw.texts
            assert not any("http" in w or w == "url"
                           for kw in tw.keyword_weights for w in kw)
        assert any("HashMap<String, Vec<u8>>" in x for x in tf.texts), (
            "generics were mangled on the way into the corpus")
        assert "| Model | Score | Latency |" in tf.texts, (
            "the table header row did not reach the corpus verbatim")
        assert any(x.startswith("The eviction notes live at https://ex.io/")
                   for x in tf.texts), (
            "the link sentence did not survive with its prose")
        from salt.chat.pdfio import (is_protected_unit, keep_rule,
                                     split_document_sentences)
        note = ("Call with Ana on Friday at 10:30\n"
                "https://zoom.example/j/98237498237?pwd=abcdef0123456789\n\n"
                "For more information see www.harbour.example, code 4471.\n\n"
                "https://photos.example/album/8812\n")
        tf.add_turn(note, "doc", tokenizer=tok, model=mdl, device=args.device,
                    source="note.txt", keep=keep_rule(note),
                    sentences=split_document_sentences(note))
        assert [t for t, s in zip(tf.texts, tf.sources) if s] == [
            " ".join(note.split("\n")[:2]),
            "For more information see www.harbour.example, code 4471. "
            "https://photos.example/album/8812"], tf.texts
        print("faithful corpus: generics, table rows and links stored as "
              "typed, a link beside the words that say what it is")

        # assert 17: every alphabet, in all three ways in
        for name, said in ALPHABETS.items():
            ways = {"message": dict(text=" ".join(said + said[:1]),
                                    role="user"),
                    "reply": dict(text=" ".join(said), role="assistant"),
                    "file": dict(
                        text="", role="doc", source="notes.txt",
                        sentences=split_document_sentences(" ".join(said)),
                        keep=is_protected_unit)}
            for way, call in ways.items():
                ta = SessionTrie(f"alphabet-{name}-{way}", cache_dir=tmp,
                                 model_name=BGE_MODEL)
                ta.add_turn(**call, tokenizer=tok, model=mdl,
                            device=args.device)
                assert ta.texts == list(said), (
                    f"a {way} in {name} lost sentences: {ta.texts}")
        print(f"alphabets: a message, a reply and a file keep every "
              f"sentence in {', '.join(ALPHABETS)}, repeats stored once")

        # assert 18: the short lines of a reply
        from salt.chat.cli import tail_resident_sent_idx
        reply = ("Sure! Here are my notes on the flat on Mill Street:\n\n"
                 "- Door code: 4471\n- Bin day: Thursday\n"
                 "- Spare key: Marina\n\n"
                 "1. Wait for the green light beside the door to come on.\n"
                 "2. Ring twice.\n\n"
                 "https://example.com/a/very/long/link/to/the/listing\n\n"
                 "Rent:\n740 euro\n\n```text\nCall the landlord\n```\n\n"
                 "Anna:\nYes\nBen:\nNo\nMarina:\nYes\n\n"
                 "The rent was " + ", ".join(f"{1000 + 137 * i:,} euro"
                                             for i in range(120)) + ".")
        want = ["Here are my notes on the flat on Mill Street:",
                "- Door code: 4471 - Bin day: Thursday - Spare key: Marina",
                "1. Wait for the green light beside the door to come on.",
                "2. Ring twice. https://example.com/a/very/long/link/to/the/"
                "listing", "Rent: 740 euro", "Call the landlord",
                "Anna: Yes Ben: No Marina: Yes"]
        for role in ("assistant", "worker"):
            tr = SessionTrie(f"short-lines-{role}", cache_dir=tmp,
                             model_name=BGE_MODEL)
            tr.add_turn("What did we write down about the new flat?", "user",
                        tokenizer=tok, model=mdl, device=args.device)
            tr.add_turn(reply, role, tokenizer=tok, model=mdl,
                        device=args.device)
            got, long_line = tr.texts[1:8], tr.texts[8:]
            assert got == want, got
            assert (len(long_line) > 1 and " ".join(long_line)
                    == reply.splitlines()[-1]), long_line
            seen = tail_resident_sent_idx(
                tr, [{"role": "assistant", "content": reply}])
            assert seen == set(range(1, len(tr.texts))), seen
        print("short lines: a reply stores its list items, labels and short "
              "sentences, each row word for word as written")

        # assert 10: failed-generation survival (background order)
        line = ("Please remember that the maintenance window moves to "
                "Sunday night for the pumping stations.")
        tg = SessionTrie("genfail", cache_dir=tmp, model_name=BGE_MODEL)
        wg = IngestWorker(journal_path=tg.cache_dir / "f.jsonl")
        kw = dict(tokenizer=tok, model=mdl, device=args.device,
                  dedup_cos=DEDUP_COS)
        try:
            assert wg.drain() == []
            wg.submit(lambda: tg.add_turn(line, "user", save=False, **kw),
                      label="user-message ingest", payload=line)
            raise RuntimeError("simulated generation failure")
        except RuntimeError:
            pass
        assert wg.drain() == []
        assert any("maintenance window" in t for t in tg.texts), (
            "the user line was lost on a failed generation - the "
            "rides-the-generation-window fix does not hold")
        # assert 11 (error-turn half): dirty until the boundary save
        assert tg.dirty, "an unsaved error turn did not mark the trie dirty"
        ghost = SessionTrie("genfail", cache_dir=tmp, model_name=BGE_MODEL)
        assert not ghost.is_loaded, (
            "an unsaved error turn already reached disk - the save=False "
            "path is writing")
        tg.save()                       # what exit and /new run when dirty
        assert not tg.dirty
        recovered = SessionTrie("genfail", cache_dir=tmp,
                                model_name=BGE_MODEL)
        assert recovered.is_loaded and any(
            "maintenance window" in t for t in recovered.texts), (
            "the boundary save did not persist the error turn's ingest")
        wg.close()
        print("failed generation: the user line survives the abort, "
              "dirty until the boundary save persists it")

        # assert 13: torn-save reconciliation (embeddings vs state)
        tt = SessionTrie("tornsave", cache_dir=tmp, model_name=BGE_MODEL)
        for s in ("The turbine hall inspection is booked for Thursday "
                  "morning with the vendor.",
                  "Grid frequency stayed inside the band for the whole "
                  "afternoon test window.",
                  "The relay firmware rollback finished without any "
                  "alarms raised overnight."):
            tt.add_turn(s, "user", tokenizer=tok, model=mdl,
                        device=args.device)
        assert tt.load_repair is None and not tt.dirty
        clean_emb = np.array(tt.embeddings, copy=True)
        n_clean = tt.n_sentences
        turn_clock = tt._next_turn_index
        ep = tt.cache_dir / "embeddings.npy"

        c0 = SessionTrie("tornsave", cache_dir=tmp, model_name=BGE_MODEL)
        assert c0.load_repair is None and not c0.dirty, (
            "a healthy session was repaired - the no-op contract broke")
        assert c0.texts == tt.texts and np.array_equal(c0.embeddings,
                                                       clean_emb)

        with open(ep, "wb") as fh:
            np.save(fh, np.vstack([clean_emb,
                                   np.zeros((2, clean_emb.shape[1]),
                                            dtype=clean_emb.dtype)]))
        ta = SessionTrie("tornsave", cache_dir=tmp, model_name=BGE_MODEL)
        assert ta.load_repair == {"kept": n_clean, "orphan_rows": 2,
                                  "dropped_sentences": 0,
                                  "lost_vectors": 0}, ta.load_repair
        assert ta.dirty, "a repaired session must be dirty until saved"
        assert len(ta.texts) == ta.embeddings.shape[0] == n_clean
        assert np.array_equal(ta.embeddings, clean_emb), (
            "surviving rows changed - the repair must be byte-exact")
        ta.save()
        t2 = SessionTrie("tornsave", cache_dir=tmp, model_name=BGE_MODEL)
        assert t2.load_repair is None, (
            "a persisted repair was repaired again - not idempotent")

        with open(ep, "wb") as fh:
            np.save(fh, clean_emb[:-2])
        tb = SessionTrie("tornsave", cache_dir=tmp, model_name=BGE_MODEL)
        assert tb.load_repair == {"kept": n_clean, "orphan_rows": 0,
                                  "dropped_sentences": 0,
                                  "lost_vectors": 2}, tb.load_repair
        assert tb.texts == tt.texts and not tb.dirty, tb.texts
        assert tb.restore_vectors(tok, mdl, args.device) == 2 and tb.dirty
        assert tb.restore_vectors(tok, mdl, args.device) == 0
        assert np.array_equal(tb.embeddings[:-2], clean_emb[:-2])
        assert np.allclose(tb.embeddings, clean_emb, atol=1e-5), (
            "the vectors computed again are not the ones that were lost")
        tb.save()

        # a message that was being stored as the session was saved
        sp = tt.cache_dir / "state.pkl"
        state = pickle.loads(sp.read_bytes())
        part = "The substation door was left open."
        state["texts"].append(part)
        state["seen_hashes"].add(tt._norm_hash(part))
        sp.write_bytes(pickle.dumps(state))
        tb = SessionTrie("tornsave", cache_dir=tmp, model_name=BGE_MODEL)
        assert tb.load_repair == {"kept": n_clean, "orphan_rows": 0,
                                  "dropped_sentences": 1,
                                  "lost_vectors": 0}, tb.load_repair
        assert (len(tb.texts) == len(tb.roles) == len(tb.turns)
                == len(tb.sources) == len(tb.timestamps)
                == len(tb.n_words) == len(tb.keyword_weights)
                == tb.embeddings.shape[0] == n_clean), (
            "the seven corpus lists and the matrix disagree after repair")
        assert tt._norm_hash(part) not in tb._seen_hashes, (
            "a dropped sentence's hash was not withdrawn")
        assert part in (tt.cache_dir / "load_repairs.jsonl").read_text(), (
            "a dropped sentence left no trace")
        assert tb._next_turn_index == turn_clock, (
            "a repair rewound the turn clock")
        print("torn save: orphan rows dropped byte-exact, lost vectors "
              "computed again, a sentence stored in part dropped with its "
              "hash withdrawn, repair persists and is idempotent")

        # assert 19: one conversation, several programs
        check_shared(tmp, tok, mdl, args.device)

        # assert 20: a line that stands in two files
        check_same_lines(tmp, tok, mdl, args.device)

        # assert 21: a sentence said again
        check_said_again(tmp, tok, mdl, args.device)
        check_told(tmp, tok, mdl, args.device)
        # assert 23: nothing in a saved file is run
        check_plain(tmp, tok, mdl, args.device)

        # assert 21: who may look into a conversation
        check_private(tmp)

        # assert 22: files that were lost or damaged
        check_damage(tmp, tok, mdl, args.device)

        # assert 14: the word-budget cap (W20)
        ckw = dict(tokenizer=tok, model=mdl, device=args.device)
        ta14 = SessionTrie("cap-a", cache_dir=tmp, model_name=BGE_MODEL)
        tb14 = SessionTrie("cap-b", cache_dir=tmp, model_name=BGE_MODEL)
        for t14 in (ta14, tb14):
            for i in range(5):
                t14.add_turn(f"Seed sentence {i} covers the intake filter "
                             f"swap and the flow calibration for line {i}.",
                             "user", **ckw)
        ca = ta14.compress(query="what covers the filters?", budget_pct=0.3,
                           **ckw)
        cb = tb14.compress(query="what covers the filters?", budget_pct=0.3,
                           max_words=None, **ckw)
        assert ca["context"] == cb["context"] and (
            ca["stats"]["word_budget"] == cb["stats"]["word_budget"]), (
            "max_words=None diverged from omitting the argument")
        assert ca["stats"]["word_budget_capped"] is False

        CAP = 40
        tu = SessionTrie("cap-grow-u", cache_dir=tmp, model_name=BGE_MODEL)
        tc = SessionTrie("cap-grow-c", cache_dir=tmp, model_name=BGE_MODEL)
        budgets_u, budgets_c, capped_seen = [], [], False
        for i in range(30):
            s14 = (f"Maintenance item {i} covers the pump gasket swap and "
                   f"the pressure flow test for line {i}.")
            tu.add_turn(s14, "user", save=False, **ckw)
            tc.add_turn(s14, "user", save=False, **ckw)
            cu = tu.compress(query="pump maintenance status?",
                             budget_pct=0.2, **ckw)
            cc = tc.compress(query="pump maintenance status?",
                             budget_pct=0.2, max_words=CAP, **ckw)
            budgets_u.append(cu["stats"]["word_budget"])
            budgets_c.append(cc["stats"]["word_budget"])
            sel_words = sum(tc.n_words[j] for j in cc["selected_sent_idx"])
            assert sel_words <= CAP, (
                f"turn {i}: capped selection used {sel_words} words > {CAP}")
            capped_seen = capped_seen or cc["stats"]["word_budget_capped"]
        assert budgets_u == sorted(budgets_u) and budgets_u[-1] > budgets_u[0], (
            "the uncapped budget stopped growing with the corpus - the "
            "growth premise of this check is broken")
        assert capped_seen and budgets_c[-1] == CAP == max(budgets_c), (
            "the capped budget never plateaued at the cap")
        assert budgets_u[-1] > CAP, (
            "the uncapped run never outgrew the cap, so the comparison "
            "is vacuous")
        print(f"word cap: None identical to omitted, capped run plateaus "
              f"at {CAP} words (uncapped reached {budgets_u[-1]})")

        # asserts 15+16: deferred commit (defer_commit=True)
        SEED15 = ("The chiller loop pressure test is scheduled for "
                  "Monday morning with the site engineer.",
                  "The backup generator fuel delivery slipped to "
                  "Thursday afternoon.",
                  "The rooftop sensor calibration finished and the "
                  "readings look stable.",
                  "The vendor confirmed the relay firmware rollback "
                  "for next week.",
                  "Grid frequency stayed inside the band for the whole "
                  "afternoon test window.",
                  "The turbine hall inspection is booked for Thursday "
                  "with the vendor crew.")
        Q15 = "when is the pressure test scheduled?"
        t15a = SessionTrie("defer-a", cache_dir=tmp, model_name=BGE_MODEL)
        t15b = SessionTrie("defer-b", cache_dir=tmp, model_name=BGE_MODEL)
        t15c = SessionTrie("defer-c", cache_dir=tmp, model_name=BGE_MODEL)
        for s15 in SEED15:
            for t15 in (t15a, t15b, t15c):
                t15.add_turn(s15, "user", **ckw)
        # assert 15: a dropped commit leaves memory and disk untouched
        pre15 = (dict(t15a.coverage), dict(t15a.coverage_turn),
                 t15a.drift_ema, t15a._n_compress)
        c15 = t15a.compress(query=Q15, budget_pct=0.3, defer_commit=True,
                            **ckw)
        assert callable(c15["commit"]), "defer_commit returned no callable"
        assert (dict(t15a.coverage), dict(t15a.coverage_turn),
                t15a.drift_ema, t15a._n_compress) == pre15, (
            "a failed generation still committed the turn's coverage")
        r15 = SessionTrie("defer-a", cache_dir=tmp, model_name=BGE_MODEL)
        assert (dict(r15.coverage), dict(r15.coverage_turn),
                r15.drift_ema, r15._n_compress) == pre15, (
            "the dropped commit still reached state.pkl")
        # assert 16: deferred+committed == the default path, twice safe
        c16 = t15b.compress(query=Q15, budget_pct=0.3, defer_commit=True,
                            **ckw)
        c16["commit"]()
        c16["commit"]()
        t15c.compress(query=Q15, budget_pct=0.3, **ckw)
        assert t15b.drift_ema is not None, (
            "the EMA path went unexercised - the seed corpus is too small")
        assert (t15b.coverage == t15c.coverage
                and t15b.coverage_turn == t15c.coverage_turn
                and t15b.drift_ema == t15c.drift_ema
                and t15b._n_compress == t15c._n_compress), (
            "deferred+committed state diverged from the default path")
        print("deferred commit: dropped callable leaves memory and disk "
              "untouched, committed run matches the default path, "
              "double commit is a no-op")

        # asserts 3+4: deferred failure report + journal recovery
        jdir = tmp / "failsession"
        jdir.mkdir()
        wf = IngestWorker(journal_path=jdir / "ingest_failures.jsonl")
        ran = []
        wf.submit(lambda: ran.append("before"), label="pre")

        def boom():
            raise RuntimeError("simulated encode failure")

        wf.submit(boom, label="user-message ingest",
                  payload="the pasted message that failed to encode")
        wf.submit(lambda: ran.append("after"), label="post")
        fails = wf.drain()
        assert ran == ["before", "after"], (
            "jobs after a failure did not run - the worker died")
        assert len(fails) == 1 and fails[0]["label"] == "user-message ingest" \
            and "simulated encode failure" in fails[0]["error"], (
            f"failure not reported at drain: {fails}")
        assert wf.drain() == [], "a failure was delivered twice"
        assert fails[0]["journaled"] is True, (
            "a journaled failure was not marked journaled - the REPL "
            "report would under-claim preservation")
        rec = json.loads(
            (jdir / "ingest_failures.jsonl").read_text().strip())
        assert rec["payload"] == "the pasted message that failed to encode", (
            "the journal did not preserve the failed payload verbatim")
        assert "journaled" not in rec, (
            "the self-referential journaled flag leaked into the file")
        wf.close()
        wu = IngestWorker(journal_path=tmp / "no_dir" / "unwritable.jsonl")
        wu.submit(boom, label="journal-less", payload="still reported")
        fails = wu.drain()
        assert len(fails) == 1 and fails[0]["payload"] == "still reported", (
            "an unwritable journal cost the drain report - delivery must "
            "not depend on the journal write")
        assert fails[0]["journaled"] is False, (
            "a failed journal write was reported as preserved - the REPL "
            "report would lie about recovery")
        wu.close()
        print("failure path: deferred report, worker survives, journal "
              "verbatim, report independent of journal")

        # assert 5: sync-mode contract - inline, journaled, re-raised
        js = jdir / "sync_failures.jsonl"
        ws = IngestWorker(journal_path=js, synchronous=True)
        seen = []
        ws.submit(lambda: seen.append(1), label="inline")
        assert seen == [1] and ws._thread is None and ws.pending == 0, (
            "sync mode did not run the job inline")
        try:
            ws.submit(boom, label="sync-fail", payload="sync payload")
        except RuntimeError:
            seen.append("raised")
        assert seen == [1, "raised"], (
            "a sync-mode failure did not re-raise at the submit site - "
            "--sync-ingest would no longer abort the turn like today")
        assert json.loads(js.read_text().strip())["payload"] == "sync payload"
        assert ws.drain() == [], (
            "a re-raised sync failure was also queued for drain - one "
            "failure would be reported twice")
        try:
            ws.submit(lambda: (_ for _ in ()).throw(KeyboardInterrupt()),
                      label="ctrl-c")
            raise AssertionError("KeyboardInterrupt did not propagate")
        except KeyboardInterrupt:
            pass
        assert ws.stats["failures"] == 1 and len(
            js.read_text().strip().splitlines()) == 1, (
            "a KeyboardInterrupt was logged as an ingest failure")
        ws.close()
        print("sync mode: inline, journal + re-raise at the submit site, "
              "Ctrl-C passes through unlogged")

        # assert 6: close semantics
        wc = IngestWorker()
        slow = []
        wc.submit(lambda: (time.sleep(0.2), slow.append(1)), label="slow")
        wc.submit(boom, label="fail-at-close")
        fails = wc.close()
        assert slow == [1], "close did not finish queued work first"
        assert len(fails) == 1, "close did not return undelivered failures"
        assert wc.close() == [], "close is not idempotent"
        try:
            wc.submit(lambda: None)
            raise AssertionError("submit after close did not raise")
        except RuntimeError:
            pass
        print("close: drains first, reports, idempotent, rejects submits")

        # assert 7: pending self-heal (the interrupted-submit leak)
        wp = IngestWorker()
        with wp._lock:
            wp._pending += 1            # what a Ctrl-C mid-submit leaves
        assert wp.pending == 1 and wp.drain() == [] and wp.pending == 0, (
            "drain did not reset a leaked pending counter")
        wp.close()

        # assert 8: bookkeeping (background queues a third job per turn)
        for mode, per_turn in (("sync", 2), ("background", 3)):
            wk = runs[mode][2]
            assert wk.stats["jobs"] == per_turn * len(TRANSCRIPT) \
                and wk.stats["failures"] == 0, (
                f"{mode}: stats disagree with the transcript "
                f"({wk.stats['jobs']} jobs)")
            assert wk.stats["busy_s"] > 0, f"{mode}: busy_s never accumulated"
            wk.close()
        print("bookkeeping: pending self-heals; jobs/failures/busy_s exact")

        # assert 9: atexit safety net, proven in a subprocess
        marker = tmp / "atexit_marker.txt"
        code = (
            "import sys, time\n"
            f"sys.path.insert(0, {str(REPO)!r})\n"
            "from salt.chat.ingest import IngestWorker\n"
            "w = IngestWorker()\n"
            "w.submit(lambda: (time.sleep(0.3), "
            f"open({str(marker)!r}, 'w').write('drained')))\n"
            "sys.exit(0)  # no close(): the atexit hook must drain\n")
        subprocess.run([sys.executable, "-c", code], check=True, timeout=60)
        assert marker.exists() and marker.read_text() == "drained", (
            "an exit that bypassed close() hard-killed the worker mid-job "
            "- the atexit safety net is not draining")
        print("atexit: a close()-less exit still drained the queue")
        print("PASS")
    finally:
        if args.keep:
            print(f"session dirs kept under {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
