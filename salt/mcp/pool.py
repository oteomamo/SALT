# -*- coding: utf-8 -*-
"""Open conversations for the MCP server, and the cap on how many.

One SessionTrie and one ingest worker per open conversation, built on
first use and kept warm after, because a client that adds a turn is
about to ask for memory. Past the cap the least recently used session is
closed, and closing means: drain its ingest, save it if it is dirty,
then drop it. That ordering is the same one saltChat follows when it
switches conversations, generalized to a pool that holds several.

Other programs may hold the same conversation, saltChat above all. An
open session reads its files again when somebody else saved them, and
its own saves keep what they added.
"""

import sys
import threading
import time
from pathlib import Path

from salt.chat.ingest import PendingFile, failure_note, left_behind
from salt.mcp.errors import alone

# how many conversations stay open at once. Each one costs its trie and
# its embeddings in memory, so this is a memory bound, not a policy
DEFAULT_CAPACITY = 8
# what a hook handed in is stored when no more came for so many seconds
QUIET_S = 3.0


class SessionError(Exception):
    """A session request that cannot be honoured (bad id, unknown id)."""


class OpenSession:
    """One open conversation: its trie, its ingest worker, its warnings."""

    def __init__(self, trie, ingest, warnings=(), read_only=False):
        self.trie = trie
        self.ingest = ingest
        self.waiting = PendingFile(trie.cache_dir)
        # what the client should be told about this conversation that is
        # not a refusal: a repair its files needed, for as long as it is
        # open, and a message that could not be stored, once
        self.warnings = list(warnings)
        self.failed = []
        self.unsaved = None     # what the last save failed on
        self.read_only = read_only
        self.touched = time.monotonic()
        # what the last read of this conversation measured, kept so the
        # signals a compression produces can be reported without running
        # one to find them
        self.last_stats = None

    @property
    def conversation_id(self):
        return self.trie.conversation_id

    def refresh(self):
        """What another program saved in this conversation, read in."""
        if (self.trie.refresh(save=not self.read_only)
                and self.trie.load_repair):
            self.warnings.append(repair_note(self.trie))

    def drain(self):
        """Every submitted job finished, so a read sees every write. A
        job that failed is told to the client, which may have been
        answered long before it ran."""
        failures = self.ingest.drain()
        self.failed += map(failure_note, failures)
        self.refresh()
        return failures

    def submit(self, engine, rows, renew):
        """Queue messages, each a (time, role, text), and the save after
        them. With `renew` a repeat moves to where it was said last. Until
        then they are in a file as well, so a server that is stopped loses
        none it has answered for. The list returned fills with the number
        of new sentences of each one."""
        from salt.engine.chat_text import keep_chat_unit
        stored = []

        def store(ts, role, text):
            try:
                with engine.lock:
                    info = self.trie.add_turn(
                        text, role=role, tokenizer=engine.tokenizer,
                        model=engine.model, device=engine.device, save=False,
                        keep=keep_chat_unit if role == "user" else None,
                        filed_at=ts, renew=renew)
                stored.append(info["added"])
            finally:
                self.waiting.done += 1

        try:
            self.trie.make_folder()
            self.waiting.add(rows, renew)
        except OSError as exc:
            self.unsaved = exc
        for row in rows:
            self.ingest.submit(lambda row=row: store(*row),
                               label=f"{row[1]}-message ingest",
                               payload=row[2])
        self.ingest.submit(self.save, label="session save")
        return stored

    def save(self):
        """Write what changed. What kept it from the disk is told with
        every reply until a later save works."""
        try:
            if self.trie.dirty:
                self.trie.save()
            self.waiting.saved()
            self.unsaved = None
        except Exception as exc:
            self.unsaved = exc.with_traceback(None)

    def finish(self):
        """Store and save all it has taken on. False when that could not
        be written, which leaves this session the only one to know it."""
        self.failed += map(failure_note, self.ingest.drain())
        if not self.read_only:
            self.save()
        return self.unsaved is None

    def take_in(self, engine):
        """Store what a stopped server had answered for and not saved. It
        stays in its file when the encoder does not load, or when there is
        no room to write it down again."""
        try:
            with left_behind(self.trie) as rows:
                if rows:
                    engine.ready()
                for *row, renew in rows:
                    # each with a save of its own, so that a server which
                    # is stopped again soon gets somewhere all the same
                    self.submit(engine, [row], renew)
                    if self.unsaved:
                        raise self.unsaved
        except Exception as exc:
            self.failed.append(
                f"messages that a stopped server had taken on wait in this "
                f"conversation's folder and could not be stored now "
                f"({type(exc).__name__}: {exc})")

    def told(self):
        """The warnings of one reply."""
        notes, self.failed = self.warnings + self.failed, []
        if self.unsaved:
            why = f"{type(self.unsaved).__name__}: {self.unsaved}"
            notes.append(
                f"this conversation could not be saved ({why}). What is not "
                f"on disk yet is kept in memory, and the next call about it "
                f"tries again")
        return notes

    def close(self):
        """Drain, save what changed, then let go. A read-only server
        saves nothing at all: its whole promise is that opening a
        conversation leaves it exactly as it was found.

        The drain comes first and its failure cannot skip the save: a
        session being closed under a queue still holding jobs is exactly
        when the rows are worth the most, and dropping them because the
        last one failed would lose the ones that did not. What failed and
        was not told yet is returned.
        """
        try:
            failed = self.failed + list(map(failure_note,
                                            self.ingest.close()))
        finally:
            try:
                if not self.read_only:
                    self.save()
            finally:
                self.waiting.close()
        if self.unsaved:
            raise self.unsaved
        return failed


def repair_note(trie):
    """What opening this conversation had to put right. A session whose
    files disagreed after a crash is rolled back to its last complete
    state as it loads, and the client is told rather than left to notice
    that a sentence is gone."""
    repair = getattr(trie, "load_repair", None)
    if not repair:
        return ""
    done = []
    if repair["dropped_sentences"] or repair["orphan_rows"]:
        done.append(f"{repair['dropped_sentences']} sentence(s) and "
                    f"{repair['orphan_rows']} embedding row(s) were dropped "
                    f"as incomplete, leaving {repair['kept']}")
    if repair["lost_vectors"]:
        done.append(f"the lost vectors of {repair['lost_vectors']} "
                    f"sentence(s) are computed again from their text")
    return (f"this conversation was repaired as it opened: "
            f"{', and '.join(done)}."
            + ("" if trie.read_only else " The full record is in "
               "load_repairs.jsonl beside the conversation."))


class Turn:
    """Which messages of a chat are being answered, by the time they were
    sent. More may be sent while one is, and a turn that is stopped ends
    without an answer."""

    def __init__(self):
        self.open = []          # they have no answer yet
        self.before = []        # nor have these, and newer ones came
        self.last = []          # the one that was answered last
        self.over = False       # an answer came since the newest one
        self.unsaid = False     # the next answer is not kept
        self.outdated = set()   # the lines salt_remember found to be so

    def asked(self, at):
        if self.over:
            self.before, self.open, self.unsaid = self.open, [], False
        # a client may never send the answers, so only so many wait for one
        self.open, self.over = self.open[-7:] + [at], False
        self.outdated = set()

    def answered(self):
        """Take note of an answer. Returns whether to keep it."""
        keep, self.over = not self.unsaid, True
        waiting = self.before or self.open
        if waiting:
            self.last = [waiting.pop(0)]
            self.unsaid = self.unsaid and not self.before + self.open
        return keep


class SessionPool:
    """The open sessions, newest use first, bounded by `capacity`."""

    def __init__(self, cache_dir, capacity=DEFAULT_CAPACITY,
                 budget_pct=0.20, synchronous=False, read_only=False):
        self.cache_dir = Path(cache_dir).expanduser()
        self.capacity = max(1, int(capacity))
        self.budget_pct = budget_pct
        self.synchronous = synchronous
        self.read_only = read_only
        self.engine = None  # set by the server, whose encoder it is
        self.open = {}
        self.untold = {}    # by conversation, what a closed session kept
        self.evictions = 0
        self.chat = None    # the one a hook sent a message of last
        self.turns = {None: Turn()}     # by conversation
        self.handed_in = set()
        self._timer, self._timing = None, threading.Lock()

    # ── opening ──────────────────────────────────────────────────────
    def _build(self, conversation_id):
        from salt.chat.folder import BGE_MODEL
        from salt.chat.ingest import IngestWorker
        from salt.engine.session_trie import SessionTrie
        from salt.mcp.errors import ToolError
        # both halves are built before anything is published, so a failed
        # constructor leaves the pool exactly as it was
        try:
            trie = SessionTrie(conversation_id, cache_dir=self.cache_dir,
                               model_name=BGE_MODEL,
                               budget_pct_default=self.budget_pct,
                               read_only=self.read_only)
        except ValueError as exc:
            # its files were refused, and the reason names them
            raise ToolError(
                "failed",
                f"conversation {conversation_id!r} could not be opened: "
                f"{exc}") from exc
        except Exception as exc:
            # a session whose files cannot be read at all. The reason and
            # the folder are what a person needs; the traceback is not
            raise ToolError(
                "failed",
                f"conversation {conversation_id!r} could not be opened "
                f"({type(exc).__name__}: {exc}). Its files are under "
                f"{self.cache_dir / conversation_id}") from exc
        ingest = IngestWorker(
            journal_path=trie.cache_dir / "ingest_failures.jsonl",
            synchronous=self.synchronous)
        note = repair_note(trie)
        session = OpenSession(trie, ingest, warnings=[note] if note else [],
                              read_only=self.read_only)
        session.failed = self.untold.pop(conversation_id, [])
        return session

    def get(self, conversation_id):
        """The open session for this id, opening it if needed."""
        validate_id(conversation_id)
        session = self.open.get(conversation_id)
        if session is None:
            session = self._build(conversation_id)
            self.open[conversation_id] = session
            self._evict_down()
        elif not session.ingest.pending:
            session.refresh()
        if not (self.read_only or session.ingest.pending):
            if session.unsaved:
                session.save()
            if self.engine is not None and not session.unsaved:
                session.take_in(self.engine)
        session.touched = time.monotonic()
        return session

    def exists(self, conversation_id):
        """Whether this conversation is on disk, saved by anyone."""
        folder = self.cache_dir / validate_id(conversation_id)
        return self.waits(conversation_id) or any(
            (folder / name).is_file() for name in ("state.pkl", "config.json"))

    def waits(self, conversation_id):
        """Whether messages lie in its folder that are not stored yet."""
        return any((self.cache_dir / conversation_id).glob("pending-*.jsonl"))

    # ── messages a client's hook sends ───────────────────────────────
    def hand_in(self, conversation_id, rows):
        """Take messages, each a (time, role, text), without waiting for
        anything: a hook holds up the chat until it is answered. They lie
        in the conversation's folder until the chat is quiet for a moment
        or a lookup asks for them. One without a text only says that the
        chat went on."""
        folder = self.cache_dir / validate_id(conversation_id)
        turn = self.turns.setdefault(conversation_id, Turn())
        if rows[-1][1] == "user":
            turn.asked(rows[-1][0])
            self.chat = conversation_id
        elif not turn.answered():
            return
        rows = [row for row in rows if row[2].strip()]
        if not rows:
            return
        folder.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        folder.mkdir(mode=0o700, exist_ok=True)
        waiting = PendingFile(folder)
        try:
            waiting.go_on()
            waiting.add(rows, True)
        finally:
            waiting.close()
        self._later(conversation_id)

    @property
    def turn(self):
        """The turn of the chat that a message came from last."""
        return self.turns[self.chat]

    def _later(self, conversation_id):
        with self._timing:
            self.handed_in.add(conversation_id)
            self._no_timer()
            self._timer = threading.Timer(QUIET_S, self.store_handed_in)
            self._timer.daemon = True
            self._timer.start()

    def _no_timer(self):
        if self._timer is not None:
            self._timer.cancel()

    def store_handed_in(self):
        with self._timing:
            names, self.handed_in = self.handed_in, set()
        for name in names:
            try:
                with alone():
                    if self.get(name).ingest.pending and self.waits(name):
                        self._later(name)
            except Exception as exc:
                print(f"salt-mcp: what a hook sent for {name!r} is not "
                      f"stored yet ({exc})", file=sys.stderr)

    # ── closing ──────────────────────────────────────────────────────
    def _evict_down(self):
        """Close what is past the cap, the ones used longest ago first.
        One that cannot be saved stays open."""
        by_use = sorted(self.open.values(), key=lambda s: s.touched)
        for session in by_use[:-self.capacity]:
            if session.finish():
                self.close(session.conversation_id)
                self.evictions += 1

    def close(self, conversation_id):
        session = self.open.pop(conversation_id, None)
        if session is None:
            return False
        failed = session.close()
        if failed:
            self.untold[conversation_id] = failed
        return True

    def close_all(self):
        """Every open session closed, each on its own account: one
        session's disk trouble must not cost the others their saves."""
        with self._timing:
            self._no_timer()
        first = None
        for cid in list(self.open):
            try:
                self.close(cid)
            except Exception as exc:
                if first is None:
                    first = exc
                print(f"salt-mcp: closing {cid!r} failed "
                      f"({type(exc).__name__}: {exc})", file=sys.stderr)
        if first is not None:
            raise first


def validate_id(conversation_id):
    """The REPL's rule, so a conversation named at the prompt and one
    named over the protocol are the same conversation."""
    from salt.chat.folder import valid_session_id
    if not isinstance(conversation_id, str) or not valid_session_id(
            conversation_id):
        shown = str(conversation_id)
        raise SessionError(
            f"a session id is at most 255 letters, digits, '.', '_' and '-' "
            f"and starts with a letter or a digit, got {shown[:40]!r} "
            f"({len(shown)} characters)")
    return conversation_id
