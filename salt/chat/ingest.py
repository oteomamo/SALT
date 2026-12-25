# -*- coding: utf-8 -*-
"""Background ingest worker: saltChat's per-turn keyword/embedding passes
run on one FIFO thread so the prompt returns immediately. drain() is the
barrier before any main-thread trie access. The worker never prints:
failures are journaled with their message text and reported at the next
drain(). synchronous=True runs each job inline, re-raising at the submit
site.

PendingFile and left_behind() are for a program that answers before its
queue is done: what it had taken on outlives it."""

import atexit
import json
import os
import queue
import threading
import time
import traceback
from contextlib import contextmanager, suppress
from datetime import datetime
from pathlib import Path

try:
    import fcntl
except ImportError:                     # not on this platform
    fcntl = None


def failure_note(failure):
    """A failed job in one line: what it was, why, and where its text is."""
    if failure.get("payload") is None:
        where = ("traceback in ingest_failures.jsonl"
                 if failure.get("journaled") else "journal write also failed")
    elif failure.get("journaled"):
        where = "message text kept in ingest_failures.jsonl"
    else:
        where = "the journal write ALSO failed, text not preserved"
    return f"{failure['label']} failed: {failure['error']} - {where}"


class IngestWorker:
    """One FIFO background thread for trie-ingest jobs, with a drain
    barrier. `stats` counts lifetime jobs, failures, and busy_s seconds
    spent inside jobs."""

    def __init__(self, journal_path=None, synchronous=False):
        self.journal_path = journal_path
        self.synchronous = synchronous
        self.stats = {"jobs": 0, "failures": 0, "busy_s": 0.0}
        self._failures = []             # records since the last drain
        self._lock = threading.Lock()
        self._pending = 0
        self._closed = False
        self._q = None
        self._thread = None
        if not synchronous:
            self._q = queue.Queue()
            self._thread = threading.Thread(target=self._run,
                                            name="salt-ingest", daemon=True)
            self._thread.start()
            # daemon thread: atexit drains exit paths that bypass close()
            atexit.register(self.close)

    @property
    def pending(self):
        """Jobs submitted but not yet finished (always 0 in sync mode)."""
        with self._lock:
            return self._pending

    def submit(self, fn, label="ingest", payload=None):
        """Queue `fn` (inline in sync mode, where a failure raises here).
        `payload` is the text the failure journal preserves. Raises
        RuntimeError after close()."""
        if self._closed:
            raise RuntimeError("IngestWorker is closed")
        if self.synchronous:
            self._execute(fn, label, payload)
            return
        with self._lock:
            self._pending += 1
        try:
            self._q.put((fn, label, payload))
        except BaseException:
            with self._lock:
                self._pending -= 1
            raise

    def drain(self):
        """Block until every submitted job has finished, then return the
        failure records accumulated since the last drain."""
        if self._q is not None:
            self._q.join()
        with self._lock:
            failures, self._failures = self._failures, []
            self._pending = 0           # heal any Ctrl-C mid-submit drift
        return failures

    def close(self):
        """Finish the queue, stop the thread, reject later submits.
        Idempotent. Returns undelivered failure records, like drain()."""
        with self._lock:
            was_closed = self._closed
            self._closed = True
        if not was_closed and self._q is not None:
            self._q.put(None)
        if self._thread is not None and self._thread.is_alive():
            self._thread.join()
        atexit.unregister(self.close)
        with self._lock:
            failures, self._failures = self._failures, []
        return failures

    # ── worker side ───────────────────────────────────────────────────────
    def _run(self):
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                return
            fn, label, payload = item
            try:
                self._execute(fn, label, payload)
            finally:
                with self._lock:
                    self._pending -= 1
                self._q.task_done()

    def _execute(self, fn, label, payload):
        t0 = time.monotonic()
        try:
            fn()
            with self._lock:
                self.stats["jobs"] += 1
        except BaseException as exc:
            if self.synchronous:
                if isinstance(exc, Exception):
                    self._record_failure(label, payload, exc, deliver=False)
                raise
            # nothing may escape on the worker thread: a dead worker
            # would hang every future drain
            try:
                self._record_failure(label, payload, exc)
            except BaseException:
                with self._lock:
                    self.stats["failures"] += 1
                    self._failures.append(
                        {"ts": "", "label": label, "payload": payload,
                         "error": "failure recording itself failed",
                         "traceback": "", "journaled": False})
        finally:
            with self._lock:
                self.stats["busy_s"] += time.monotonic() - t0

    def _record_failure(self, label, payload, exc, deliver=True):
        try:
            err = f"{type(exc).__name__}: {exc}"
        except BaseException:
            err = type(exc).__name__
        try:
            tb = traceback.format_exc()
        except BaseException:
            tb = ""
        rec = {"ts": datetime.now().isoformat(timespec="seconds"),
               "label": label, "error": err, "traceback": tb,
               "payload": payload}
        # deliver before the fallible journal write
        with self._lock:
            self.stats["failures"] += 1
            if deliver:
                self._failures.append(rec)
        rec["journaled"] = self._journal(rec)

    def _journal(self, rec):
        # best-effort: journaling must never take down the worker
        if self.journal_path is None:
            return False
        try:
            with open(self.journal_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return True
        except Exception:
            return False


def _hold(fh):
    """Lock a pending file. False when another program has it, or had it
    and deleted it since it was opened here."""
    if fcntl is not None:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        except OSError:
            pass                        # a file system without locks
    return os.path.exists(fh.name)


class PendingFile:
    """The messages a program has taken on for a conversation and not
    saved yet, one to a line, in a file of the conversation's folder. It
    is locked while its writer runs and stays when that one is stopped."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.written = self.done = 0    # messages, counted by both sides
        self._fh = None
        self._lock = threading.Lock()

    def go_on(self):
        """Write into the newest file there, unless somebody has it or no
        lock can tell. A program may only open so many files at once."""
        for path in sorted(self.folder.glob("pending-*.jsonl"))[-1:]:
            with suppress(OSError, AttributeError):
                fh = open(path, "r+", encoding="utf-8")
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fh.seek(0, os.SEEK_END)
                fh.write("\n")          # its last line may be cut off
                self._fh = fh

    def add(self, rows, renew):
        """Write down messages, each a (time, role, text), and whether a
        repeat among them moves to where it was said last."""
        with self._lock:
            self.written += len(rows)
            while self._fh is None or not _hold(self._fh):
                self._fh = open(
                    self.folder / f"pending-{time.time_ns()}.jsonl", "x",
                    encoding="utf-8")
            for ts, role, text in rows:
                self._fh.write(json.dumps({"ts": ts, "role": role,
                                           "text": text, "renew": renew})
                               + "\n")
            self._fh.flush()

    def saved(self):
        """Delete the file unless messages in it still wait."""
        with self._lock:
            if self._fh is not None and self.done == self.written:
                with suppress(OSError):
                    os.unlink(self._fh.name)
                self._close()

    def close(self):
        """Leave what is still in the file to whoever comes next."""
        with self._lock:
            self._close()

    def _close(self):
        if self._fh is not None:
            with suppress(OSError):
                self._fh.close()
            self._fh = None


@contextmanager
def left_behind(trie):
    """The messages stopped programs had taken on for this conversation
    and not saved, each a (time, role, text, renew), in the order they were
    said. Their files are deleted after the block, unless it fails. A file
    whose writer still runs is left alone."""
    files, rows = [], {}
    try:
        for path in sorted(trie.cache_dir.glob("pending-*.jsonl")):
            with suppress(OSError):
                fh = open(path, "r+", encoding="utf-8", errors="replace")
                files.append(fh)
                if not _hold(fh):
                    files.pop().close()
        for fh in files:
            for line in fh:
                with suppress(ValueError, KeyError, TypeError):
                    row = json.loads(line)
                    rows[float(row["ts"])] = (row["role"], row["text"],
                                              row.get("renew", True))
        if rows:
            # stopped after a save and before its file was deleted, a
            # program leaves messages that are stored under their time
            trie.refresh()
        yield [(ts, *rows[ts]) for ts in sorted(rows.keys()
                                                - set(trie.timestamps))]
        for fh in files:
            with suppress(OSError):
                os.unlink(fh.name)
    finally:
        for fh in files:
            fh.close()
