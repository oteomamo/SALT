# -*- coding: utf-8 -*-
"""Regression harness for the chat-mode near-duplicate ingest gate
(--dedup-cos), and for what repeats mean in attached files.

Replays two scripted transcripts through SessionTrie with the gate off
(dedup_cos=None) and on (0.92, the saltChat suggestion): a CLEAN transcript
of distinct exchanges, and a RESTATE transcript engineered with the shapes
the gate exists for — an assistant restating one sentence of an earlier
reply, a user re-asking their own question with one word changed, a
near-copy that crosses roles, a batch-internal repeat inside one message,
and a whole message that is one big near-duplicate. compress() runs before
every exchange, mirroring saltChat's chat_turn ordering (the CLI flag
plumbing lives in salt/chat/cli.py, outside this harness). Asserts:

  1. Pair sanity: every engineered duplicate pair really embeds at or above
     the threshold and every engineered keep pair below it, so a future
     encoder change fails HERE with the cosines printed, not downstream as
     a mystery.
  2. Off-path identity on the CLEAN transcript: the FULL corpus state
     (texts, roles, turns, word counts, keyword weights, embeddings),
     selections, and persisted coverage are IDENTICAL between the
     gate-off and gate-on runs, and the gated run suppresses nothing —
     no false positives at the suggested threshold on an ordinary
     conversation, and no state perturbation on the keep path.
  3. Restatement suppression on the RESTATE transcript: the assistant's
     restated sentence and the user's re-asked question are absent from
     the gated corpus (present in the ungated one); the rest of each
     message survives. Keyword mass for the restated content is strictly
     lower in the gated run — the df-inflation motivation, measured.
  4. Role scoping: a user sentence that near-duplicates an ASSISTANT
     sentence is kept, and the harness proves the pair was over-threshold,
     so only same-role similarity can suppress.
  5. Batch keep-first: of two near-identical sentences inside one message,
     exactly the first survives.
  6. All-suppressed turn: added == 0 with the turn index still advancing
     and the embedding matrix untouched; the next compress works.
  7. Doc exemption: a document containing a NEAR-copy (not an exact copy,
     which the hash dedupe would eat before the gate) of a conversation
     sentence, plus an internal near-repeat, ingests with zero
     suppressions in full.
  8. Re-sends are re-judged, never hash-poisoned: re-sending the exact
     text of a suppressed sentence while the gate is on suppresses it
     AGAIN (counted and logged — the event stays visible), and the same
     text ingests normally on a later call with the gate off — the
     escape hatch for a deliberately repeated correction.
  9. Bookkeeping: n_near_dups equals the per-call sum and survives a
     save/load round trip; a pre-feature state.pkl backfills 0; every
     suppression is one parseable near_dups.jsonl record whose cosine is
     at or above the threshold and whose turn, role, and matched text
     point at the real kept sentence of the same role.
 10. Parallel-array integrity after partial suppression: embeddings stay
     row-aligned with the corpus (len == n_sentences, also after reload),
     and every KEPT sentence's keyword weights and embedding are
     bit-identical to the ungated run's rows for the same text — the
     "gate runs AFTER the model passes" invariant and all three
     keep_rows reindex slices are asserted, not assumed.
 11. A file keeps every sentence of its own, also one that was said in
     the conversation or stands in another file, and each only once.
 12. A file attached again from the same path holds its new text and
     nothing else: what is gone is masked and not deleted, what stayed
     keeps its row, what comes back is stored again. The counts say so,
     the memory block reads in the order of the new text, it and the
     file list count living rows only, and a sentence the person has
     said too is still known to have been said.
 13. Two files of one name from two folders stay two files, and the
     longer name is found again by its path. A file that was moved keeps
     its name while most of its text is the same.
 14. In a session saved without paths, a file with half the sentences of
     the one of its name or more takes its place, any other one stays
     beside it and nothing is masked. A link that was stored as <url>
     counts as the same, another link does not. Two files that share a
     name there are told apart once one of them is attached again,
     whichever it is, in the trie or whole, and whoever saved the session
     meanwhile. The other one is known again too, and what is in neither
     stays. A text that this version stored without a path is one file.
 15. Two programs on one conversation: a file updated in one stays
     updated when the other has saved meanwhile, a version both read is
     stored once, it reads in its order, and two files of one name
     attached at the same time are told apart.
 16. The chat says what came, went and stayed, and a whole file (attach@)
     does not push another one of its name out. A file whose name holds a
     byte that is no text is listed and attached with a question mark.
 17. A correction is no restatement: a sentence with another number, day,
     name or link, or a no for a yes, is stored however close it is, and
     so is the one that goes back to the first, unless it was said in
     those words.

Needs the BGE encoder (downloaded to the HF cache on first use). CPU is
the default device; the run takes well under a minute. The checks are
assert statements: the harness refuses to run under `python -O`.

Usage:
    python scripts/chat_dedup_regression.py [--device cpu] [--threshold 0.92]
"""

import argparse
import contextlib
import io
import itertools
import json
import pickle
import shutil
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np

if not __debug__:
    sys.exit("this harness is assert-based - run it without python -O")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from salt.chat import cli
from salt.engine.chat_text import keep_chat_unit, without_links
from salt.engine.compressor import load_bge
from salt.engine.session_trie import SessionTrie
from salt.engine.trie_core import get_bge_sentence_embeddings

BGE_MODEL = "BAAI/bge-small-en-v1.5"

CLEAN = [  # distinct exchanges: the gate must not fire once
    ("How should I plan the vegetable beds for a small garden this spring?",
     "Group the beds by watering needs and keep the tall crops on the north "
     "side so they never shade the low ones."),
    ("What soil mix works best for raised beds?",
     "A third compost, a third topsoil, and a third coarse sand drains well "
     "and feeds the plants through the season."),
    ("When do tomato seedlings go outside?",
     "Move tomatoes out two weeks after the last frost date, once night "
     "temperatures stay above ten degrees."),
    ("How often should the drip irrigation run in summer?",
     "Twenty minutes at dawn every second day is plenty for mulched beds; "
     "sandy soil may need a daily cycle."),
]

# The RESTATE transcript's engineered sentences, named so the pair-sanity
# check and the assertions reference the same strings.
A_ORIG = ("The launch window opens at dawn on Tuesday and lasts about "
          "ninety minutes for the crew capsule.")
A_RESTATE = ("Remember, the launch window opens at dawn on Tuesday and "
             "lasts roughly ninety minutes for the crew capsule.")
U_ASK = "When does the crew capsule take off this week?"
U_REASK = "When does the crew capsule take off again this week?"
U_CROSSROLE = ("You mentioned the launch window opens at dawn on Tuesday "
               "and lasts about ninety minutes for the crew capsule.")
B_FIRST = ("The booster uses nine engines for ascent and relights three "
           "of them for the landing burn.")
B_SECOND = ("The booster uses nine engines for ascent and then relights "
            "three of them for its landing burn.")
B_OTHER = "Also, tell me how the heat shield tiles are attached."

# NEAR-copy of conversation content arriving doc-side: an exact copy would
# be eaten by the hash dedupe before the gate and test nothing
DOC_NEARCOPY = ("The launch window opens at dawn on Tuesday and lasts "
                "almost ninety minutes for the crew capsule.")
DOC_NAME = "mission-notes.txt"
DOC_TEXT = (DOC_NEARCOPY + " "
            "The recovery ship holds position two hundred miles downrange "
            "of the pad. "
            "The recovery ship keeps position two hundred miles downrange "
            "of the pad. "  # doc-internal near-repeat
            "Suit checks finish before the access arm retracts.")

# (dup pair, keep pair) sanity sets: (text_a, text_b, must_reach_threshold)
PAIRS = [
    (A_ORIG, A_RESTATE, True),
    (U_ASK, U_REASK, True),
    (A_ORIG, U_CROSSROLE, True),   # over threshold — only role scoping keeps it
    (B_FIRST, B_SECOND, True),
    (U_ASK, U_CROSSROLE, False),   # the cross-role probe's same-role neighbor
    (A_ORIG, A_ORIG.replace("lasts about", "runs for about"), True),
    (A_ORIG, DOC_NEARCOPY, True),  # over threshold — only the doc exemption keeps it
]


# (said first, its correction, a restatement of the first)
CORRECTIONS = [
    ("The dentist moved my appointment to Monday at nine in the morning.",
     "The dentist moved my appointment to Tuesday at nine in the morning.",
     "So the dentist moved my appointment to Monday at nine in the morning."),
    ("Set the request timeout of the import job to 30 seconds.",
     "Set the request timeout of the import job to 60 seconds.",
     "Please set the request timeout of the import job to 30 seconds."),
    ("Anna Keller will sign the contract for the new warehouse in Leipzig "
     "before the end of the month.",
     "Paul Keller will sign the contract for the new warehouse in Leipzig "
     "before the end of the month.",
     "Then Anna Keller will sign the contract for the new warehouse in "
     "Leipzig before the end of the month."),
    ("We should keep the old database running after the migration.",
     "We should not keep the old database running after the migration.",
     "And we should keep the old database running after the migration."),
    ("The minutes of the last meeting are at https://notes.example/roof.",
     "The minutes of the last meeting are at https://notes.example/cellar.",
     "So the minutes of the last meeting are at https://notes.example/roof"),
]


def check_corrections(cache_dir, threshold, tok, mdl, device):
    kw = dict(tokenizer=tok, model=mdl, device=device, dedup_cos=threshold)
    trie = SessionTrie("corrections", cache_dir=cache_dir,
                       model_name=BGE_MODEL)
    lowest = 1.0
    for first, other, again in CORRECTIONS:
        vecs = np.asarray(get_bge_sentence_embeddings(
            [first, other, again], tok, mdl, device))
        lowest = min(lowest, *map(float, vecs[1:] @ vecs[0]))
        assert trie.add_turn(first, "user", **kw)["added"] == 1, first
        got = trie.add_turn(other, "user", **kw)
        assert got["added"] == 1 and not got["near_dups"], other
        got = trie.add_turn(again, "user", **kw)
        assert got["near_dups"] == 1 and not got["added"], again
    assert lowest >= threshold, (
        f"a pair sits below the threshold and tests nothing: {lowest:.4f}")
    logged = [json.loads(line)["matched"] for line in
              (trie.cache_dir / "near_dups.jsonl").read_text().splitlines()]
    assert logged == [first for first, _, _ in CORRECTIONS], logged
    print(f"corrections: {len(CORRECTIONS)} sentences at cos {lowest:.3f} or "
          f"more of an earlier one are stored for one changed word, the "
          f"restatement beside each is not")


def run_clean(cache_dir, cid, dedup_cos, tok, mdl, device, budget):
    trie = SessionTrie(cid, cache_dir=cache_dir, model_name=BGE_MODEL)
    per_turn = []
    for user, assistant in CLEAN:
        comp = trie.compress(query=user, budget_pct=budget, tokenizer=tok,
                             model=mdl, device=device)
        iu = trie.add_turn(user, role="user", tokenizer=tok, model=mdl,
                           device=device, dedup_cos=dedup_cos)
        ia = trie.add_turn(assistant, role="assistant", tokenizer=tok,
                           model=mdl, device=device, dedup_cos=dedup_cos)
        per_turn.append({"sel": list(comp["selected_sent_idx"]),
                         "cov": dict(trie.coverage),
                         "near_dups": iu["near_dups"] + ia["near_dups"]})
    return trie, per_turn


MARTA = "The project lead is Marta."
PLAN = ["The launch date is the fourth of March.",
        "The budget is ninety thousand dollars.", MARTA,
        "The venue is the old brewery on Canal Street."]
PLAN_2 = ["The launch date is the ninth of June.", *PLAN[2:],
          "The budget is forty thousand dollars."]
MUSEUM = ["The museum closes at six in the evening.",
          "Tickets for the harbour tour are sold at the gate.", MARTA]


def check_files(tmp, tok, mdl, device):
    kw = dict(tokenizer=tok, model=mdl, device=device)
    say = dict(kw, keep=keep_chat_unit)

    def file(*parts):
        path = Path(tmp, "disk", *parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("here")
        return path

    def session(name):
        return SessionTrie(name, cache_dir=tmp, model_name=BGE_MODEL)

    def attach(trie, rows, path):
        info = trie.add_turn("", "doc", source=path.name, sentences=rows,
                             path=str(path), **say)
        return tuple(info[k] for k in ("source", "added", "gone", "kept"))

    def held(trie, source):
        return sorted(t for t, s, alive in zip(trie.texts, trie.sources,
                                               trie.alive)
                      if alive and s == source)

    def block(trie, *rows):
        text = cli.format_memory_block(
            trie, [i for i, alive in enumerate(trie.alive) if alive])
        at = [text.index(row) for row in rows]
        assert at == sorted(at), f"not in the order of the file: {text}"
        return text

    # assert 11: repeats count per file
    a, b = file("a", "plan.txt"), file("b", "plan.txt")
    trie = session("files")
    assert trie.add_turn(MARTA, "user", **say)["added"] == 1
    assert attach(trie, PLAN + PLAN[:1], a) == ("plan.txt", 4, 0, 0)
    assert held(trie, "plan.txt") == sorted(PLAN)
    assert trie.add_turn(PLAN[3], "assistant", **say)["added"] == 0

    # assert 12: a new version takes the place of the old one
    texts, saved = list(trie.texts), trie.n_sentences
    assert attach(trie, PLAN, a) == ("plan.txt", 0, 0, 4)
    assert attach(trie, PLAN_2, a) == ("plan.txt", 2, 2, 2)
    assert trie.texts[:saved] == texts and trie.n_sentences == saved + 2
    for t in (trie, session("files")):
        assert held(t, "plan.txt") == sorted(PLAN_2) and t.n_masked == 2
        text = block(t, *PLAN_2)
        assert "4 of 4 indexed" in text and PLAN[0] not in text, text
        assert "SALT (4 sentences)" in cli.attachment_inventory(t, {})
    out = trie.compress(query="When is the launch date?", budget_pct=1.0,
                        **kw)
    assert PLAN_2[0] in out["context"] and PLAN[0] not in out["context"]
    assert attach(trie, PLAN_2[:1], a)[2:] == (3, 1)
    assert trie.add_turn(MARTA, "user", **say)["added"] == 0    # said before
    assert trie.add_turn(PLAN[3], "user", **say)["added"] == 1
    assert attach(trie, PLAN, a) == ("plan.txt", 4, 1, 0)
    for rows in (PLAN[::-1], PLAN):     # lines that only changed places
        assert attach(trie, rows, a) == ("plan.txt", 0, 0, 4)
        block(session("files"), *rows)
    assert attach(trie, ["https://plan.example/" + "x" * 200], a)[1:3] == (
        0, 0)
    assert held(trie, "plan.txt") == sorted(PLAN)
    print("attached files: a new version takes the place of the old one, "
          "which is masked and not deleted")

    # assert 13: one name, several files
    assert attach(trie, MUSEUM, b) == ("b/plan.txt", 3, 0, 0)
    assert attach(trie, MUSEUM[1:], b) == ("b/plan.txt", 0, 1, 2)
    assert held(trie, "plan.txt") == sorted(PLAN)
    c = file("c", "b", "plan.txt")
    assert attach(trie, MUSEUM, c)[0] == "c/b/plan.txt"
    a.unlink()
    moved, other = file("moved", "plan.txt"), file("other", "plan.txt")
    assert attach(trie, MUSEUM, other)[0] == "other/plan.txt"
    assert attach(trie, PLAN[1:], moved) == ("plan.txt", 0, 1, 3)
    b.unlink()
    assert attach(trie, MUSEUM, file("d", "plan.txt"))[0] == "b/plan.txt"
    for k in ("ada", "bob"):            # the same words with other links
        at = file(k, "links.txt")
        assert attach(trie, [f"The {w} list is at https://{k}.example/{w}."
                             for w in ("pump", "valve")], at)[1:] == (2, 0, 0)
        at.unlink()
    a, b = file("a", "plan.txt"), file("b", "plan.txt")
    assert attach(trie, PLAN, a) == ("a/plan.txt", 4, 0, 0)
    assert trie.name_file("plan.txt", "/x/caf\udce9\nbar/plan.txt",
                          "") == "caf? bar/plan.txt"
    assert trie.name_file("caf\udce9.txt", "/caf\udce9.txt", "") == "caf?.txt"

    # assert 14: a session that knows no paths
    trie = session("old")
    attach(trie, PLAN, a)
    linked = [f"The {k} list is at https://plan.example/{k} since May."
              for k in ("pump", "valve")]
    for name, rows in (("shared.txt", PLAN), ("shared.txt", MUSEUM),
                       ("links.txt", [without_links(r) for r in linked]),
                       ("whole.txt", linked)):
        trie.add_turn("", "doc", source=name, sentences=rows, **say)
    sp = trie.cache_dir / "state.pkl"
    state = pickle.loads(sp.read_bytes())
    del state["paths"]
    sp.write_bytes(pickle.dumps(state))
    trie = session("old")
    assert attach(trie, MUSEUM, b) == ("b/plan.txt", 3, 0, 0)
    assert held(trie, "plan.txt") == sorted(PLAN)
    assert attach(trie, PLAN_2, a) == ("plan.txt", 2, 2, 2)
    assert attach(trie, linked, file("links.txt")) == ("links.txt", 2, 2, 0)
    assert held(trie, "links.txt") == sorted(linked)
    assert attach(trie, [r.replace("plan.", "bob.") for r in linked],
                  file("bob", "whole.txt")) == ("bob/whole.txt", 2, 0, 0)
    assert attach(trie, linked, file("whole.txt")) == ("whole.txt", 0, 0, 2)
    for rows in (MUSEUM[:1], PLAN[:2]):     # as a program may give them
        trie.add_turn("", "doc", source="told.txt", sentences=rows, **say)
    assert attach(trie, MUSEUM, file("b", "told.txt"))[0] == "b/told.txt"
    # two files that were put together
    one, two = file("a", "shared.txt"), file("b", "shared.txt")
    for whole, (first, rows, other, others) in itertools.product(
            (False, True), ((one, PLAN[1:], two, MUSEUM),
                            (two, MUSEUM, one, PLAN))):
        shutil.copytree(trie.cache_dir, tmp / "both ways")
        both, beside = session("both ways"), session("both ways")
        beside.add_turn("The caterer comes by at noon.", "user", **say)
        if whole:       # attach@ gives it its name and stores nothing
            name = both.name_file(first.name, str(first), " ".join(rows))
            both.paths[name] = str(first)
            both.save()
        for _ in range(2):
            both = session("both ways") if whole else both
            assert attach(both, rows, first) == ("shared.txt", 0, 0, 3)
            whole = True
        both = session("both ways")
        assert held(both, "shared.txt") == sorted(rows)
        assert attach(both, others, other)[0] == "earlier/shared.txt"
        assert held(both, "earlier/shared.txt") == sorted(others)
        assert {*PLAN, *MUSEUM} <= {
            t for t, alive in zip(both.texts, both.alive) if alive}
        shutil.rmtree(both.cache_dir)
    print("attached files: two of one name stay apart, by the place they "
          "were read from")

    # assert 15: two programs at once
    attach(session("both"), PLAN, a)
    one, two = session("both"), session("both")
    two.add_turn("The caterer needs a number by Friday.", "user", **say)
    attach(one, PLAN_2, a)
    both = session("both")
    assert held(both, "plan.txt") == sorted(PLAN_2) and both.n_masked == 2
    assert held(both, None) == ["The caterer needs a number by Friday."]
    block(both, *PLAN_2)
    one.refresh(), two.refresh()
    for trie in (one, two):
        attach(trie, PLAN, a)
    assert held(session("both"), "plan.txt") == sorted(PLAN)
    one.refresh(), two.refresh()
    attach(two, PLAN_2, a)
    assert attach(one, PLAN[1:], a) == ("plan.txt", 0, 1, 3)
    assert held(session("both"), "plan.txt") == sorted(PLAN[1:])
    one.refresh(), two.refresh()
    attach(one, MUSEUM[:1], file("a", "notes.txt"))
    attach(two, MUSEUM[1:2], file("b", "notes.txt"))
    both = session("both")
    assert held(both, "notes.txt") == MUSEUM[:1]
    assert held(both, "b/notes.txt") == MUSEUM[1:2]
    print("attached files: two programs neither bring an old version back "
          "nor mix two files")

    # assert 16: the chat
    def chat():
        args = cli.build_parser().parse_args(["--sync-ingest",
                                              "--device", device])
        return cli.ChatState(args, tok, mdl, None, session("chat"))

    def typed(line):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.handle_input(state, line)
        return out.getvalue()

    state, b = chat(), file("old plans", "plan.txt")
    a.write_text(" ".join(PLAN))
    b.write_text(" ".join(MUSEUM))
    assert "Attached plan.txt: 4 sentences" in typed(f"/doc {a}")
    assert "nothing has changed" in typed(f"/doc {a}")
    a.write_text(" ".join(PLAN_2))
    assert "Updated plan.txt: 2 sentences came, 2 went and 2 stayed." \
        in typed(f"/doc {a}")
    said = typed(f"/doc {b}")
    assert "Attached old plans/plan.txt: 3 sentences" in said and \
        "called 'old plans/plan.txt'" in said, said
    typed(f"attach@{a}"), typed(f"attach@{b}")
    assert "replaced" in typed(f"attach@{a}")
    assert "session cap" not in typed("/stats")
    typed("/scope old plans/plan.txt")
    assert state.scope_names == {"old plans/plan.txt"}
    # one name for two texts, as an earlier version stored them
    for rows in (PLAN[:2], MUSEUM[:2]):
        state.trie.add_turn("", "doc", source="one.txt", sentences=rows, **say)
    del state.trie.paths["one.txt"]
    one = file("one.txt")
    one.write_text(" ".join(PLAN[:2]))
    for line, note in ((f"attach@{one}", True), (f"/doc {one}", False)):
        assert ("what else was stored as 'one.txt' is called "
                "'earlier/one.txt' now" in typed(line)) == note, line
    assert held(state.trie, "earlier/one.txt") == sorted(MUSEUM[:2])
    bad = Path(tmp, "staged", "caf\udce9.txt")
    bad.parent.mkdir()
    with contextlib.suppress(OSError):  # not every system takes the name
        bad.write_text(PLAN[0])
    if bad.is_file():
        with mock.patch.object(cli, "FILES_DIR", bad.parent):
            assert "    caf?.txt" in typed("salt@")
            assert "Attached caf?.txt" in typed("salt@caf?.txt")
            assert " *  caf?.txt" in typed("salt@")
    state.trie.save()
    whole = chat().full_attachments
    assert whole == {"plan.txt": " ".join(PLAN_2),
                     "one.txt": " ".join(PLAN[:2]),
                     "old plans/plan.txt": " ".join(MUSEUM)}, whole
    print("attached files: the chat says what came, went and stayed, and "
          "keeps both whole files of one name")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threshold", type=float, default=0.92,
                    help="gate threshold for the on runs (the value the "
                         "saltChat --dedup-cos help suggests)")
    ap.add_argument("--budget", type=float, default=0.35)
    ap.add_argument("--keep", action="store_true",
                    help="keep the temp session dirs for inspection")
    args = ap.parse_args()

    print(f"Loading BGE encoder {BGE_MODEL} on {args.device} ...")
    tok, mdl = load_bge(BGE_MODEL, args.device)

    # assert 1: pair sanity — the engineered relationships must hold in the
    # encoder actually installed, with the readings printed either way
    texts = sorted({t for a, b, _ in PAIRS for t in (a, b)})
    emb = {t: np.asarray(e) for t, e in zip(
        texts, get_bge_sentence_embeddings(texts, tok, mdl, args.device))}
    print("engineered pair cosines (threshold "
          f"{args.threshold:g}; > must reach it, < must stay under):")
    for a, b, is_dup in PAIRS:
        c = float(np.dot(emb[a], emb[b]))
        print(f"  {'>' if is_dup else '<'} cos {c:.4f}  "
              f"{a[:44]!r} / {b[:44]!r}")
        if is_dup:
            assert c >= args.threshold, (
                f"engineered duplicate pair embeds at {c:.4f} < "
                f"{args.threshold} - retune the transcript or threshold")
        else:
            assert c < args.threshold, (
                f"engineered keep pair embeds at {c:.4f} >= "
                f"{args.threshold} - the false-positive check is void")

    tmp = Path(tempfile.mkdtemp(prefix="salt_dedup_regression_"))
    try:
        # assert 2: off-path identity + no false positives on CLEAN
        off_trie, off_turns = run_clean(tmp, "clean-off", None, tok, mdl,
                                        args.device, args.budget)
        on_trie, on_turns = run_clean(tmp, "clean-on", args.threshold, tok,
                                      mdl, args.device, args.budget)
        assert on_trie.n_near_dups == 0 and all(
            t["near_dups"] == 0 for t in on_turns), (
            "the gate suppressed sentences of an ordinary conversation - "
            "false positives at the suggested threshold")
        assert off_trie.texts == on_trie.texts
        assert off_trie.roles == on_trie.roles
        assert off_trie.turns == on_trie.turns
        assert off_trie.n_words == on_trie.n_words
        assert off_trie.keyword_weights == on_trie.keyword_weights, (
            "CLEAN: keyword weights diverged with zero suppressions - the "
            "keep path is perturbing state")
        assert np.array_equal(off_trie.embeddings, on_trie.embeddings), (
            "CLEAN: embeddings diverged with zero suppressions - the keep "
            "path is perturbing state")
        for i, (a, b) in enumerate(zip(off_turns, on_turns)):
            assert a["sel"] == b["sel"] and a["cov"] == b["cov"], (
                f"CLEAN exchange {i + 1}: gate-on run diverged from gate-off "
                f"without any suppression")
        print(f"CLEAN: {on_trie.n_sentences} sentences, 0 suppressed, "
              f"gate-on identical to gate-off")

        # ── RESTATE transcript, gated and ungated ─────────────────────────
        A_VARIANT = A_ORIG.replace("lasts about", "runs for about")
        expected = []   # (label, role, info, expected near_dups), gated run
        for label, cid, cos in (("ungated", "restate-off", None),
                                ("gated", "restate-on", args.threshold)):
            trie = SessionTrie(cid, cache_dir=tmp, model_name=BGE_MODEL)
            kw = dict(tokenizer=tok, model=mdl, device=args.device,
                      dedup_cos=cos)
            calls = []
            trie.compress(query=U_ASK, budget_pct=args.budget, tokenizer=tok,
                          model=mdl, device=args.device)
            calls.append(("e1 user ask", "user",
                          trie.add_turn(U_ASK, "user", **kw), 0))
            calls.append(("e1 assistant", "assistant",
                          trie.add_turn(A_ORIG, "assistant", **kw), 0))
            # e2: restatement rides inside a longer, otherwise-new reply
            calls.append(("e2 user", "user", trie.add_turn(
                "And what happens if the weather turns bad before liftoff?",
                "user", **kw), 0))
            calls.append(("e2 assistant restate", "assistant", trie.add_turn(
                "If the weather turns bad the launch scrubs and moves to the "
                "backup window on Thursday morning. " + A_RESTATE,
                "assistant", **kw), 1))
            # e3: the user re-asks their own question
            calls.append(("e3 user re-ask", "user",
                          trie.add_turn(U_REASK, "user", **kw), 1))
            calls.append(("e3 assistant", "assistant", trie.add_turn(
                "Correct - and the crew boards the capsule two hours before "
                "that window begins.", "assistant", **kw), 0))
            # e4: near-copy of an ASSISTANT sentence arriving as USER text
            calls.append(("e4 user cross-role", "user", trie.add_turn(
                U_CROSSROLE, "user", **kw), 0))
            # e5: batch-internal repeat inside one message
            calls.append(("e5 user batch", "user", trie.add_turn(
                f"{B_FIRST} {B_SECOND} {B_OTHER}", "user", **kw), 1))
            # e6: a whole message that is one near-duplicate sentence
            n_before = trie.n_sentences
            rows_before = 0 if trie.embeddings is None else len(trie.embeddings)
            turn_before = trie.n_turns
            calls.append(("e6 all-suppressed", "assistant",
                          trie.add_turn(A_VARIANT, "assistant", **kw), 1))
            if cos is not None:
                info = calls[-1][2]
                assert info["added"] == 0 and trie.n_sentences == n_before \
                    and len(trie.embeddings) == rows_before, (
                    "the all-suppressed turn changed the corpus")
                assert trie.n_turns == turn_before + 1, (
                    "the all-suppressed turn did not advance the turn index")
            # e7: exact re-send of e6's suppressed text - must be RE-JUDGED
            # (suppressed again, visibly), never silently hash-dropped
            calls.append(("e7 exact re-send", "assistant",
                          trie.add_turn(A_VARIANT, "assistant", **kw), 1))
            if cos is not None:
                info = calls[-1][2]
                assert info["added"] == 0 and info["near_dups"] == 1, (
                    "an exact re-send of a suppressed sentence was not "
                    "re-judged - suppressed hashes are poisoning the dedupe")
                # e8: the escape hatch - with the gate off (per-call kwarg,
                # exactly as a later flag-less launch runs), the repeated
                # correction ingests normally
                off_kw = dict(kw); off_kw["dedup_cos"] = None
                rec = trie.add_turn(A_VARIANT, "assistant", **off_kw)
                assert rec["added"] >= 1, (
                    "a suppressed sentence stayed uningestible after the "
                    "gate was turned off - no recovery path")
            # doc exemption: near-copies ingest untouched
            calls.append(("doc", "doc", trie.add_turn(
                DOC_TEXT, "doc", source=DOC_NAME, **kw), 0))
            comp = trie.compress(query="When does the capsule take off?",
                                 budget_pct=args.budget, tokenizer=tok,
                                 model=mdl, device=args.device)
            assert comp["selected_sent_idx"], "post-gate compress selected nothing"
            if cos is None:
                ungated = trie
            else:
                gated, expected = trie, calls

        # assert 3/4/5/7/9: per-call counts, suppressed content, scoping
        total = 0
        for label, role, info, want in expected:
            assert info["near_dups"] == want, (
                f"{label}: suppressed {info['near_dups']}, expected {want}")
            total += want
        assert gated.n_near_dups == total, (
            f"n_near_dups {gated.n_near_dups} != per-call sum {total}")
        conv_gated = [t for t, s in zip(gated.texts, gated.sources)
                      if s is None]
        conv_ungated = [t for t, s in zip(ungated.texts, ungated.sources)
                        if s is None]
        for t in (A_RESTATE, U_REASK, B_SECOND):
            assert t not in conv_gated, f"suppressed text in gated corpus: {t!r}"
            assert t in conv_ungated, f"{t!r} missing from the UNGATED corpus"
        for t in (U_CROSSROLE, B_FIRST, B_OTHER, U_ASK, A_ORIG):
            assert t in conv_gated, f"kept text missing from gated corpus: {t!r}"
        doc_gated = [t for t, s in zip(gated.texts, gated.sources) if s]
        doc_ungated = [t for t, s in zip(ungated.texts, ungated.sources) if s]
        assert doc_gated == doc_ungated and len(doc_gated) >= 4, (
            "doc ingest differed between runs - attachments are being gated")
        assert DOC_NEARCOPY in doc_gated, (
            "the doc-side near-copy of a conversation sentence was not "
            "ingested - the doc exemption is not holding against "
            "conversation priors")
        print(f"RESTATE: {gated.n_near_dups} suppressed "
              f"({ungated.n_sentences} sentences ungated -> "
              f"{gated.n_sentences} gated), doc branch identical")

        # assert 10: parallel arrays stay row-aligned after partial
        # suppression, and every KEPT row is bit-identical to the ungated
        # run's row for the same text — the reindex slices and the
        # gate-after-the-model-passes invariant, asserted directly
        for name, t in (("gated", gated), ("ungated", ungated)):
            assert len(t.embeddings) == t.n_sentences, (
                f"{name}: {len(t.embeddings)} embedding rows for "
                f"{t.n_sentences} sentences - parallel arrays desynced")
        row_un = {t: i for i, t in enumerate(ungated.texts)
                  if ungated.sources[i] is None}
        for i, t in enumerate(gated.texts):
            if gated.sources[i] is not None:
                continue
            j = row_un[t]
            assert gated.roles[i] == ungated.roles[j]
            assert gated.keyword_weights[i] == ungated.keyword_weights[j], (
                f"a kept sentence's keywords differ from the ungated run's "
                f"- the gate is changing surviving rows: {t!r}")
            assert np.array_equal(gated.embeddings[i],
                                  ungated.embeddings[j]), (
                f"a kept sentence's embedding differs from the ungated "
                f"run's - rows are misassigned after suppression: {t!r}")
        print(f"kept-row fidelity: {len(conv_gated)} gated conversation "
              f"rows bit-identical to their ungated counterparts")

        # assert 3 (df motivation): keyword mass for the restated content
        # is strictly lower once its duplicates are gone
        marks = ("launch", "window", "capsule")
        n_un = sum(1 for kw in ungated.keyword_weights
                   if any(m in kw for m in marks))
        n_ga = sum(1 for kw in gated.keyword_weights
                   if any(m in kw for m in marks))
        assert n_ga < n_un, (
            f"restated-content keyword rows did not drop ({n_un} -> {n_ga})")
        print(f"keyword rows carrying the restated content: {n_un} ungated "
              f"-> {n_ga} gated")

        # assert 9: log records match the suppressions one-to-one, each
        # pointing at the real kept same-role sentence it matched, stamped
        # with the suppressing call's turn — the log is the threshold-tuning
        # artifact, so record fidelity is part of the contract
        log = [json.loads(l) for l in
               (gated.cache_dir / "near_dups.jsonl").read_text().splitlines()]
        assert len(log) == gated.n_near_dups
        sup_calls = [(info["turn"], role) for label, role, info, want
                     in expected if want]
        assert len(log) == len(sup_calls)
        conv_role = {t: r for t, r, s in zip(gated.texts, gated.roles,
                                             gated.sources) if s is None}
        for rec, (turn, role) in zip(log, sup_calls):
            assert rec["cos"] >= args.threshold and rec["text"]
            assert rec["turn"] == turn and rec["role"] == role, (
                f"log record stamped ({rec['turn']}, {rec['role']}), "
                f"suppression happened at ({turn}, {role})")
            assert conv_role.get(rec["matched"]) == rec["role"], (
                f"log 'matched' is not a kept conversation sentence of the "
                f"same role - the record points at the wrong sentence: "
                f"{rec['matched']!r}")
        assert not (ungated.cache_dir / "near_dups.jsonl").exists(), (
            "the ungated run wrote a near-dup log")
        print("suppression log: " + "; ".join(
            f"t{r['turn']} cos {r['cos']:.3f} [{r['role']}]" for r in log))

        # assert 9: persistence round trip + pre-feature backfill
        reloaded = SessionTrie("restate-on", cache_dir=tmp,
                               model_name=BGE_MODEL)
        assert reloaded.is_loaded and reloaded.n_near_dups == total, (
            "n_near_dups did not survive a save/load round trip")
        assert len(reloaded.embeddings) == reloaded.n_sentences, (
            "reloaded session has misaligned embeddings on disk")
        sp = gated.cache_dir / "state.pkl"
        state = pickle.loads(sp.read_bytes())
        state.pop("n_near_dups")
        sp.write_bytes(pickle.dumps(state))
        legacy = SessionTrie("restate-on", cache_dir=tmp,
                             model_name=BGE_MODEL)
        assert legacy.is_loaded and legacy.n_near_dups == 0, (
            "a pre-feature state.pkl did not backfill n_near_dups = 0")
        print("counter round trip + pre-feature backfill OK")
        check_corrections(tmp, args.threshold, tok, mdl, args.device)
        check_files(tmp, tok, mdl, args.device)
        print("PASS")
    finally:
        if args.keep:
            print(f"session dirs kept under {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
