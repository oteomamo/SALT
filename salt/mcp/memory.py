# -*- coding: utf-8 -*-
"""One memory over every conversation on disk.

This is what salt_recall, salt_remember and salt_forget work on, the tools
that take no conversation id. What was said in one chat is asked for in
another, so a lookup reads all of them, and every note goes to the same
conversation, whatever chat it comes from. The replies are plain text: a
model reads them, and the same lines in JSON cost it a third more.
"""

import re
import sys
import time
from collections import Counter
from datetime import datetime, timedelta
from functools import cached_property
from itertools import groupby
from pathlib import Path

import numpy as np

from salt.chat import when
from salt.chat.asked import _SMALL_TALK
from salt.chat.cli import map_speaker
from salt.chat.folder import BGE_MODEL, list_sessions
from salt.engine.chat_text import restates
from salt.engine.session_trie import SessionTrie
from salt.engine.trie_core import (QUERY_STOPWORDS, clean_text_words,
                                   embed_query, extract_proper_nouns_in_query,
                                   get_bge_sentence_embeddings,
                                   is_content_word, soft_stem)
from salt.mcp.errors import (ToolError, need_text, need_tokens,
                             refuse_write)

# the conversation every note is kept in, and what marks one there
NOTES = "notes"
NOTE = "note"
# the most a lookup returns, in tokens. Past the first ENOUGH_TOKENS only
# lines come along that bear on the question nearly as much as the best one,
# and when even the closest is not close, which is how a question looks that
# nobody ever talked about, it is WEAK_TOKENS in all
RECALL_TOKENS = 1500
ENOUGH_TOKENS = 900
BEHIND = 0.2
WEAK_TOKENS = 300
CLOSE = 0.6
# each of the first lines comes with this many lines on each side of its own
# message, and a message this short with the one before and the one after it,
# since "yes, that one" says nothing alone. What follows comes line by line
FIRST = 3
BESIDE = 2
SHORT_WORDS = 80
# the words of a message count for each of its lines, and the lines of a
# long one are read in parts of this many
PART = 6
# two rankings are joined by the sum of 1 / (RANK_K + place)
RANK_K = 60
# the tokens of a speaker's name, and of a day with a mark for a gap. After
# so many passages in a row that do not fit any more, the reply is full
LABEL_TOKENS = 5
DAY_TOKENS = 12
FULL_AFTER = 30
# a line that many chats begin with is shown from this many of them
COPIES = 2
# a line this close to a new note is probably about the same thing, and one
# this close to a forgotten line says it in other words
ALIKE = 0.74
SAME = 0.86
TITLE_WORDS = 12
GAP = "[...]"
# a name that stands in more than this share of so many lines, as the name of
# somebody who speaks there may, does not tell one line from another
NAME_SHARE = 0.1
NAME_LINES = 200
# how long salt_forget waits for another server that is storing the message
# which asks for it, in seconds
STORED_IN_S = 10


def stems(text):
    return {soft_stem(w) for w in clean_text_words(text)}


class Book:
    """One conversation as a lookup reads it: the lines that are not hidden,
    the parts they make, and which parts hold a word."""

    def __init__(self, trie, before=None, asked=()):
        self.name = trie.conversation_id
        self.texts, self.roles, self.turns = trie.texts, trie.roles, trie.turns
        self.sources, self.origins = trie.sources, trie.origins
        self.times = trie.timestamps
        self.n_words = trie.n_words
        # the message that is being answered is no answer to itself
        alive = [i for i, on in enumerate(trie.alive) if on]
        self.asked = [i for i in alive if self.times[i] in asked]
        self.rows = [i for i in alive if self.times[i] not in asked]
        self.vectors = trie.embeddings
        n = 0 if before is None else len(before.words)
        same = n and before.texts[:n] == self.texts[:n]
        self.words = (before.words if same else []) + [
            tuple(map(sys.intern, stems(t)))
            for t in self.texts[n if same else 0:]]
        self.part_of, self.sizes, self.holds = {}, [], {}
        key, lines = None, 0
        for i in self.rows:
            now = self.sources[i], self.turns[i]
            if now != key or lines == PART:
                key, lines = now, 0
                self.sizes.append(0)
            lines += 1
            self.part_of[i] = part = len(self.sizes) - 1
            for w in self.words[i]:
                held = self.holds.setdefault(w, [])
                if not held or held[-1] != part:
                    held.append(part)
                    self.sizes[-1] += 1

    @cached_property
    def title(self):
        """The first words the user said in it, or the first file in it."""
        talk = [i for i in self.rows if self.sources[i] is None]
        words = []
        for i in [i for i in talk if self.speaker(i) == "user"] or talk:
            words += self.texts[i].split()
            if len(words) > TITLE_WORDS:
                return " ".join(words[:TITLE_WORDS]).rstrip(".,;:") + "..."
        return " ".join(words) or f"file {self.sources[self.rows[0]]}"

    def speaker(self, i):
        """Whose words a row is: a file, a role, or None for a note."""
        if self.sources[i] is not None:
            return self.sources[i]
        if self.origins[i] == NOTE:
            return None
        return map_speaker(self.roles[i], self.origins[i])

    def message(self, i, reach=None):
        """The rows of the message or file that row i is in, all of them or
        those within `reach`."""
        out = [i]
        for step in (-1, 1):
            j = i + step
            while (0 <= j < len(self.texts)
                   and (reach is None or abs(j - i) <= reach)
                   and self.turns[j] == self.turns[i]
                   and self.sources[j] == self.sources[i]):
                out.append(j)
                j += step
        return [j for j in sorted(out) if j in self.part_of]

    def around(self, i):
        """What row i is read with, as groups of rows, its own first."""
        yield self.message(i, BESIDE)
        if self.sources[i] is not None or self.origins[i] == NOTE:
            return
        mine = self.message(i)
        if sum(self.n_words[j] for j in mine) > SHORT_WORDS:
            return
        for j in (mine[0] - 1, mine[-1] + 1):
            if j in self.part_of and self.sources[j] is None:
                other = self.message(j)
                if sum(self.n_words[k] for k in other) <= SHORT_WORDS:
                    yield other


class Library:
    """Every conversation on disk, each read again when it changed."""

    def __init__(self, pool):
        self.pool = pool
        self.books = {}
        self.unread = []

    def all(self, only=""):
        self.unread = []
        names = [Path(s["path"]).name for s in list_sessions(
            self.pool.cache_dir)
            if s["saved"] or self.pool.waits(Path(s["path"]).name)]
        names += [n for n in self.pool.open if n not in names]
        if only and only not in names:
            raise ToolError("not_found", f"no conversation named {only!r}")
        out = [self.book(name) for name in names if not only or name == only]
        self.books = {n: b for n, b in self.books.items() if n in names}
        return [b for b in out if b is not None and b.rows]

    def settled(self):
        """All of them, once no other server has the message that is being
        answered: it stands in no book while that one stores it."""
        books, until = self.all(), time.monotonic() + STORED_IN_S
        while (self.pool.chat and self.pool.waits(self.pool.chat)
               and time.monotonic() < until):
            time.sleep(0.05)
            books = self.all()
        return books

    def book(self, name):
        pool, session = self.pool, self.pool.open.get(name)
        if not pool.read_only and pool.waits(name):
            # a hook or a stopped server left messages in it
            try:
                session = pool.get(name)
                if session.ingest.pending:
                    session.drain()
                    session = pool.get(name)
            except ToolError:
                self.unread.append(name)
                return None
        if session is not None:
            session.drain()
            if session.unsaved:
                session.save()
            trie = session.trie
            stamp = trie._disk, trie.n_sentences, trie.n_alive
        else:
            trie, stamp = None, self.stamp(name)
        asked = tuple(pool.turn.open) if name == pool.chat else ()
        before, stamp = self.books.get(name), (stamp, asked)
        if before is not None and before.stamp == stamp:
            return before
        if trie is None:
            try:
                trie = SessionTrie(name, cache_dir=pool.cache_dir,
                                   model_name=BGE_MODEL, read_only=True)
            except Exception:
                self.unread.append(name)
                return None
        if trie._lost and self.pool.engine is not None:
            engine = self.pool.engine.ready()
            with engine.lock:
                trie.restore_vectors(engine.tokenizer, engine.model,
                                     engine.device)
        if trie.n_sentences and trie.embeddings is None:
            trie.embeddings = np.zeros((trie.n_sentences, 1), np.float32)
        book = self.books[name] = Book(trie, before, asked)
        book.stamp = stamp
        return book

    def stamp(self, name):
        try:
            at = (self.pool.cache_dir / name / "state.pkl").stat()
        except OSError:
            return None
        return at.st_mtime_ns, at.st_size, at.st_ino

    def asking(self, text):
        """The lines of the message that is being answered, if they have all
        the words and numbers of a text between them."""
        book, core = self.books.get(self.pool.chat), carrying(text)
        said = {i: core & carrying(book.texts[i])
                for i in (book.asked if book else ())}
        if core != set().union(*said.values()):
            return []
        return [(book, i) for i in said if said[i]]

    def unsay(self, text):
        """The lines of the message that is being answered, which asks to
        forget a text and so holds it once more. The answer may too, and is
        not kept. Of several messages those go that have a word of the text,
        and all of them when none has."""
        turn, book = self.pool.turn, self.books.get(self.pool.chat)
        turn.unsaid, turn.over = True, False    # its answer is to come
        if book is None:
            return []
        core, lines = carrying(text), book.asked + book.rows
        for sent in (turn.open, turn.before) if turn.open else (turn.last,):
            said = {book.times[i] for i in lines if book.times[i] in sent
                    and core.intersection(book.words[i])}
            if said:
                return [(book, i) for i in lines if book.times[i] in said]
        return [(book, i) for i in book.asked]


def closeness(books, vector):
    """How close every row is to a vector, book after book."""
    return np.concatenate([
        (b.vectors @ vector)[b.rows] if b.vectors.shape[1] == len(vector)
        else np.zeros(len(b.rows)) for b in books])


def shared_words(books, terms):
    """How much of the rare words of a question the part of every row holds:
    as a score that counts the same for less in a long part (BM25 with each
    word counted once), and as a share of all of them."""
    sizes = np.concatenate([b.sizes for b in books]).astype(float)
    held, n, whole = np.zeros(len(sizes)), len(sizes), 0.0
    starts = np.cumsum([0] + [len(b.sizes) for b in books])
    for w in terms:
        at = [k + s for b, s in zip(books, starts) for k in b.holds.get(w, ())]
        rare = np.log(1 + (n - len(at) + 0.5) / (len(at) + 0.5))
        held[at] += rare
        whole += rare
    part = [b.part_of[i] + s for b, s in zip(books, starts) for i in b.rows]
    weight = 2.2 / (1 + 1.2 * (0.25 + 0.75 * sizes / sizes.mean()))
    return (held * weight)[part], held[part] / (whole or 1.0)


def by_place(score, times):
    """1 / (RANK_K + place) for every row, the newer of two equals first,
    and nothing for a row that scores nothing."""
    order = np.lexsort((-times, -score))
    out = np.empty(len(score))
    out[order] = 1.0 / (RANK_K + 1 + np.arange(len(score)))
    return np.where(score > 0, out, 0.0)


def terms_of(question):
    return stems(question) - {soft_stem(w) for w in QUERY_STOPWORDS}


def says_all(books, terms):
    """Whether one part of a conversation holds every word of a question.
    A code or a name is found that way, however far its line is from the
    sentence that asks for it."""
    return bool(terms) and any(
        set.intersection(*(set(b.holds.get(w, ())) for w in terms))
        for b in books)


def without_names(books, question):
    """A question without the names that stand nearly everywhere: the lines
    closest to a speaker's name are the greetings."""
    n, out = sum(len(b.rows) for b in books), question
    for name in extract_proper_nouns_in_query(question):
        word = soft_stem(name)
        if n >= NAME_LINES and sum(word in b.words[i] for b in books
                                   for i in b.rows) > NAME_SHARE * n:
            out = re.sub(rf"\b{re.escape(name)}(?:['\u2019]s)?\b", " ", out,
                         flags=re.IGNORECASE)
    return " ".join(out.split()) if terms_of(out) else question


def ranked(books, question, vector, span=None):
    """Every row of the books as (book, row, whether it bears on the question
    nearly as much as the best one), the best first, and how close the
    closest is."""
    close = closeness(books, vector)
    times = np.array([b.times[i] or 0.0 for b in books for i in b.rows])
    words, share = shared_words(books, terms_of(question))
    score = by_place(close, times) + by_place(words, times)
    bears = close + share
    if span:
        inside = (times >= (span[0] or 0)) & (times < (span[1] or np.inf))
        score += inside / (RANK_K + 1)
        bears += BEHIND * inside
    good = bears >= bears.max() - BEHIND
    at = [(b, i) for b in books for i in b.rows]
    return [(*at[k], good[k]) for k in np.argsort(-score, kind="stable")
            ], close.max()


def count_tokens(engine, text):
    """Tokens as the encoder counts them, a few percent off what a chat
    model counts. A word it does not know is one token to it, however long.
    Thai is written in such words, so each counts by its letters."""
    unknown = engine.tokenizer.unk_token_id
    out = engine.tokenizer(text, add_special_tokens=False, truncation=False,
                           verbose=False, return_offsets_mapping=True)
    return sum((end - start + 1) // 2 if i == unknown else 1
               for i, (start, end) in zip(out["input_ids"],
                                          out["offset_mapping"]))


def gathered(engine, order, room, enough=float("inf")):
    """The rows in this order, the first ones with what stands around them,
    until the room is spent. Past `enough` tokens only the good ones.
    {book: rows}"""
    out, messages, used, missed, said = {}, set(), 0, 0, Counter()
    first = FIRST
    for book, i, good in order:
        if i in out.get(book, ()) or (used >= enough and not good):
            continue
        line = book.speaker(i), book.texts[i]
        if book.sources[i] is None and said[line] == COPIES:
            continue
        said[line] += 1
        first -= 1
        for n, group in enumerate(book.around(i) if first >= 0 else [[i]]):
            new = [j for j in group if j not in out.get(book, ())]
            fresh = {(book, book.turns[j]) for j in new} - messages
            days = {day(book.times[j]) for j in new} - {
                day(book.times[j]) for j in out.get(book, ())}
            cost = (sum(count_tokens(engine, book.texts[j]) for j in new)
                    + LABEL_TOKENS * len(fresh) + DAY_TOKENS * len(days))
            if book not in out:
                cost += count_tokens(engine, heading(book))
            if n == 0 and used + cost > room and len(new) > 1:
                # what is around a line gives way before the line does
                cost -= sum(count_tokens(engine, book.texts[j])
                            for j in new if j != i)
                new = [i]
            if new and used + cost > room and out:
                missed += 1
            elif new:
                out.setdefault(book, set()).update(new)
                messages |= fresh
                used, missed = used + cost, 0
        if missed > FULL_AFTER or used > 0.95 * room:
            break
    return {book: sorted(rows) for book, rows in out.items()}


def day(stamp):
    return (datetime.fromtimestamp(stamp).strftime("%Y-%m-%d") if stamp
            else "undated")


def written(book, rows, gaps=True):
    """Rows of one conversation: the day, who said them, and a mark where
    something between two of them was left out."""
    out, at, who, last = [], None, None, None
    for i in rows:
        if gaps and last is not None and any(
                j in book.part_of for j in range(last + 1, i)):
            out.append(GAP)
            who = None
        if day(book.times[i]) != at:
            at, who = day(book.times[i]), None
            out.append(f"({at})")
        said = book.speaker(i), book.turns[i]
        if said == who:
            out[-1] += " " + book.texts[i]
        else:
            out.append((f"{said[0]}: " if said[0] else "- ") + book.texts[i])
        who, last = said, i
    return "\n".join(out)


def heading(book, again=False):
    return "## Notes" if book.name == NOTES else (
        f"## [{book.name}]" if again else f'## "{book.title}" [{book.name}]')


_FROM_DAY = re.compile(rf"\b(?:from|of) (?=(?:{when._W})\b"
                       r"(?! (?:to|till|until|through|on)\b))")


def named_time(question, books, now):
    """(start, end, label) of the time a question names, or None. A date
    without a year is the latest one that something was said on."""
    question = _FROM_DAY.sub("on ", question.lower())
    this = datetime.fromtimestamp(now).year
    stamps = sorted({b.times[i] for b in books for i in b.rows if b.times[i]})
    years = {datetime.fromtimestamp(t).year for t in stamps} | {this}
    try:
        spec = when.parse(question, now)
        if spec is None:
            return None
        spans = [when.window(spec, y) for y in
                 ([spec["year"]] if spec.get("year") else sorted(years)[::-1])]
    except (OverflowError, ValueError):     # 9999-12-31 is no time to look in
        return None
    spans = [s for s in spans if s]
    return next((s for s in spans if any(
        (s[0] or 0) <= t < (s[1] or float("inf")) for t in stamps)),
        spans[0] if spans else None)


# words of a question put to a memory that name nothing to look for
_NO_TOPIC = _SMALL_TALK | frozenset("""
    about agreed anybody background chat chats contents conversation
    conversations current day days decide decided detail details discuss
    discussed discussion earlier everybody everything facts far general
    history important info information known list memories memory mentioned
    month months myself new note notes overview past personal preference
    preferences previous previously profile recall recent recently related
    relevant remember remembered said save saved share shared show speak
    spoke spoken store stored summarise summarize summary talk talked
    talking telling told topic topics user users week weeks went year years
    yesterday
    """.split())
# and those that name nothing beside a time. "Who is Jan?" names a person
_TIMES = {*when._MONTHS, *when._WEEKDAYS, *when._NUMBERS, *"""
    after afternoon ago before beginning between busy doing done during early
    end evening happened late middle next night over since start through till
    tomorrow tonight until went
    """.split()}
# what was said in a time is asked for looking back. "What do I have on
# January 10?" asks what somebody said about that day
_LOOKS_BACK = re.compile(when._PAST.pattern + r"""|\b(?:ago|agreed|decided
    |discussed|from|last|mentioned|past|saved|since|spoke|summar\w+|talked
    |yesterday)\b""", re.VERBOSE)


def names_nothing(question, timed=False):
    """'What do you know about me?' asks for all there is."""
    words = re.findall(r"[^\W_]{2,}", question)
    left = {w.lower() for w in words} - QUERY_STOPWORDS - _NO_TOPIC
    left |= {w.lower() for w in words[1:] if w in ("Will", "May")}
    left = {w for w in left if not w.isdigit()}
    if timed:
        left -= _TIMES
        if when._PAST.search(question.lower()):
            left -= when._WORKED
    return not left


def days_meant(question, now):
    """The days that "today", "on Friday" or "next week" mean in a question
    that looks ahead, the way a line names them."""
    today, asked = datetime.fromtimestamp(now), question.lower()
    k = today.weekday()
    spans = {"today|tonight": (0, 1), "tomorrow": (1, 2),
             "this week": (0, 7 - k), "next week": (7 - k, 14 - k)}
    spans.update({name: ((n - k) % 7, (n - k) % 7 + 1)
                  for name, n in when._WEEKDAYS.items()})
    days = [today + timedelta(days=n) for words, span in spans.items()
            if re.search(rf"\b(?:{words})\b", asked) for n in range(*span)]
    return " ".join(f"{d.day} {d:%B}" for d in days)


# what people say about themselves is close to one of these
_ABOUT_SELF = ("My name is Anna and I work as a nurse.",
               "I live in Berlin and moved here last year.",
               "I like tea, I prefer mornings, I love hiking.",
               "I hate meetings and never want to be called.",
               "My wife, my husband, our son, our daughter, my family.",
               "I am allergic to nuts and take medicine for my health.",
               "I always want you to answer briefly.",
               "My hobby is running and I train for a race.")
_SELF_RE = re.compile(r"\b(?:i|me|my|our|the user)\b", re.IGNORECASE)


def about_user(engine, books, limit=8):
    """The lines and the notes that speak of the user."""
    own = [(b, i) for b in books for i in b.rows
           if b.speaker(i) in ("user", None) and b.n_words[i] >= 4
           and "?" not in b.texts[i] and _SELF_RE.search(b.texts[i])]
    if not own:
        return []
    with engine.lock:
        likes = np.asarray(get_bge_sentence_embeddings(
            list(_ABOUT_SELF), engine.tokenizer, engine.model, engine.device))
    close = [float((likes @ b.vectors[i]).max())
             if b.vectors.shape[1] == likes.shape[1] else 0.0
             for b, i in own]
    out = {}
    for k in np.argsort(-np.array(close), kind="stable"):
        out.setdefault(own[k][0].texts[own[k][1]], own[k])
    return list(out.values())[:limit]


def brought_up(engine, books, room, span):
    """What the user said and noted in a time, spread over all of it when
    there is not room for everything. {book: rows}, None when there is no
    room for a few lines of each conversation."""
    start, end = span[0] or 0, span[1] or float("inf")
    lines = {b: [i for i in b.rows if (b.origins[i] == NOTE or b.speaker(i)
                 == "user" and b.n_words[i] >= 4)
                 and start <= (b.times[i] or 0) < end]
             for b in books}
    lines = {b: rows for b, rows in lines.items() if rows}
    heads = {b: count_tokens(engine, heading(b)) + DAY_TOKENS for b in lines}
    share = (room - sum(heads.values())) / max(len(lines), 1)
    if share < 3 * DAY_TOKENS:
        return None
    for b, rows in lines.items():
        cost = sum(count_tokens(engine, b.texts[i]) + LABEL_TOKENS
                   for i in rows)
        n = min(len(rows), max(1, int(len(rows) * share / cost)))
        lines[b] = [rows[k * len(rows) // n] for k in range(n)]
    return lines


def fitted(engine, pick, room, gaps=True):
    """The rows that `pick` finds for this room, as text. Conversations that
    take turns get a heading each time, which cannot be counted before, so
    what is too long with them is picked again for less."""
    left, text = room, ""
    for _ in range(5):
        found = pick(left)
        if not found:
            break
        text = "\n\n".join(blocks(found, gaps))
        over = count_tokens(engine, text) - room
        if over <= 0:
            break
        left -= over
    return text


def overview(engine, books, room, span):
    """What there is to ask for: the notes, what the user said about the
    user, and what each conversation was about, the newest first. Of a time
    that is named, what the user brought up in it."""
    start, end = (span[0] or 0, span[1] or float("inf")) if span else (
        0, float("inf"))
    rows = [(b, i) for b in books for i in b.rows
            if start <= (b.times[i] or 0) < end]
    if not rows:
        return ""
    said = span and fitted(
        engine, lambda left: brought_up(engine, books, left, span), room,
        gaps=False)
    if said:
        return (f"What the user said in that time ({span[2]}), the oldest "
                f"first. Today is {day(time.time())}.\n\n{said}")

    def newest(name, lines, room):
        out, used = [f"{name}, newest first:"], 0
        lines = sorted(lines, key=lambda x: x[0], reverse=True)
        for n, (stamp, line) in enumerate(lines):
            used += count_tokens(engine, line) + 8
            if n and used > room:
                out.append(f"- and {len(lines) - n} older")
                break
            out.append(f"- {day(stamp)} {line}")
        return "\n".join(out)

    about = [] if span else about_user(engine, books)
    own = [(b.times[i] or 0, b.texts[i]) for b, i in about]
    notes = [(b.times[i] or 0, b.texts[i]) for b, i in rows
             if b.origins[i] == NOTE and (b, i) not in about]
    last = {b: b.times[i] or 0 for b, i in rows if b.name != NOTES}
    talks = [(stamp, f"{b.title} [{b.name}]") for b, stamp in last.items()]
    parts = [part for part in (
        ("Notes", notes), ("What the user said about the user", own),
        ("Conversations", talks)) if part[1]]
    head = f"What there is from that time ({span[2]}). " if span else ""
    return "\n\n".join(
        [f"{head}Today is {day(time.time())}."]
        + [newest(*part, room / len(parts) - 2 * DAY_TOKENS)
           for part in parts]
        + ["Call salt_recall with a question to read more of one of these."])


def blocks(found, gaps=True):
    """{book: rows} as text, in the order it was said. A conversation that
    went on after a line of another one stands there in two parts."""
    rows = sorted(((b.times[i] or 0, b.name, i), b)
                  for b in found for i in found[b])
    out, shown = [], set()
    for b, part in groupby(rows, key=lambda row: row[1]):
        lines = written(b, [at[2] for at, _ in part], gaps)
        out.append(f"{heading(b, b in shown)}\n{lines}")
        shown.add(b)
    return out


def not_read(library):
    return ("These conversations could not be read: "
            + ", ".join(library.unread)) if library.unread else ""


def not_saved(library):
    return "; ".join(
        f"What is new in {name} could not be saved "
        f"({type(s.unsaved).__name__}: {s.unsaved}) and is kept in memory "
        f"until a later call can" for name, s in library.pool.open.items()
        if s.unsaved)


def recall(engine, library, question="", conversation_id="",
           max_tokens=RECALL_TOKENS, most=None):
    """What any conversation says about a question, in at most `most`
    tokens."""
    max_tokens = min(need_tokens(max_tokens), most or float("inf"))
    books = library.all(conversation_id)
    left_out = "".join(f"\n\n{note}" for note in (
        not_read(library), not_saved(library)) if note)
    if not books:
        return "Memory is empty." + left_out
    question = (question or "").strip()
    now = time.time()
    span = named_time(question, books, now)
    engine.ready()
    back = _LOOKS_BACK.search(question.lower())
    if not back and names_nothing(question, True):
        question = f"{question} {days_meant(question, now)}".strip()
    # "What is 4471?" names a number that memory holds and nothing else
    number = not span and names_nothing(question) and any(
        n in b.holds for n in re.findall(r"\d{3,}", question) for b in books)
    none, timed = "", names_nothing(question, bool(span)) and not number
    if timed and (not span or back):
        said = overview(engine, books, max_tokens, span)
        if said:
            return said + left_out
        none = f"Nothing in memory is from that time ({span[2]}). "
    asked = without_names(books, question)
    with engine.lock:
        vectors = [embed_query(q, engine.tokenizer, engine.model,
                               engine.device)
                   for q in dict.fromkeys((asked, question))]
    order, best = ranked(books, asked, vectors[0], span)
    best = max(best, closeness(books, vectors[-1]).max())
    if best < CLOSE and not (
            number or says_all(books, terms_of(question))):
        said = timed and not none and (span[0] or 0) <= now and overview(
            engine, books, max_tokens, span)
        if said:
            return said + left_out
        head = ("Nothing in memory is clearly about this. The closest lines "
                "are:")
        max_tokens = min(max_tokens, WEAK_TOKENS)
    else:
        head = (f"From memory, the oldest first. Today is {day(now)}. Where "
                f"two lines disagree, the later one holds.")
    enough = ENOUGH_TOKENS * max(1, max_tokens / RECALL_TOKENS)
    said = fitted(engine, lambda left: gathered(engine, order, left, enough),
                  max_tokens)
    return f"{none}{head}\n\n{said}{left_out}"


def plain(text):
    """A line without its case and its marks."""
    return " ".join(re.findall(r"\w+", text.lower()))


def carrying(text):
    """The words and numbers that make a line what it is."""
    return {soft_stem(w) for w in plain(text).split()
            if w.isdigit() or is_content_word(w)} - {
                "remember", "note", "pleas", "sav"}


# what a reply writes before a line: a dash, its day and who said it
_SHOWN_RE = re.compile(r"^\W*(?:\d{4}-\d\d-\d\d\W+)?"
                       r"(?:(?:user|assistant):)?\W*")


def holding(books, text, form):
    """The rows of every message that say all of a text between them, or of
    several messages when no single one does."""
    want, out, every = form(text), [], []
    for book in books:
        parts = {}
        for i in book.rows:
            have = form(book.texts[i])
            if have and f" {have} " in f" {want} ":
                parts.setdefault((book.sources[i], book.turns[i]), []).append(
                    (i, len(have.split())))
        for rows in parts.values():
            every += [(book, i) for i, n in rows if n > 2]
            if sum(n for _, n in rows) >= len(want.split()):
                out += [(book, i) for i, _ in rows]
    said = {form(b.texts[i]) for b, i in every}
    return out or (every if sum(len(s.split()) for s in said)
                   >= len(want.split()) > 0 else [])


def in_order(text, words):
    return [w for w in map(soft_stem, plain(text).split()) if w in words]


def lines_like(books, text):
    """The rows that are this line. Only when nobody said it word for word
    those that are a part of it, most of it, or the same said with the same
    words. One with another number, day or name, or a no for a yes, is
    another line."""
    for text in dict.fromkeys((text, _SHOWN_RE.sub("", text))):
        found = (holding(books, text, lambda s: " ".join(s.lower().split()))
                 or holding(books, text, plain))
        if found:
            return found
    want, core, out = plain(text), carrying(text), []
    n = len(want.split())
    for book in books:
        for i in book.rows:
            have = plain(book.texts[i])
            m = len(have.split())
            if ((m > 2 and f" {have} " in f" {want} ")
                    or (n > 2 and 2 * n >= m and f" {want} " in f" {have} ")):
                if restates(text, book.texts[i]):
                    out.append((book, i))
                continue
            if len(core.intersection(book.words[i])) < 3:
                continue
            other = carrying(book.texts[i])
            both = core & other
            if ((core <= other or other <= core)
                    and len(both) >= 0.75 * len(core | other)
                    and in_order(text, both) == in_order(book.texts[i], both)
                    and restates(text, book.texts[i])):
                out.append((book, i))
    return out


def closest(engine, books, text, least, limit=3, words=False):
    """What was said that is closest to a line, each line once. With
    `words`, one that only shares a word with it counts as close enough."""
    if not books:
        return []
    with engine.lock:
        vector = np.asarray(get_bge_sentence_embeddings(
            [text], engine.tokenizer, engine.model, engine.device))[0]
    close = closeness(books, vector)
    at = [(b, i) for b in books for i in b.rows]
    if words:
        core = carrying(text)
        close = np.where([bool(core.intersection(b.words[i])) for b, i in at],
                         np.maximum(close, least + close / 1000), close)
    out, said = [], set()
    for k in np.argsort(-close, kind="stable"):
        if close[k] < least or len(out) == limit:
            break
        book, i = at[k]
        if book.sources[i] is None and plain(book.texts[i]) not in said:
            said.add(plain(book.texts[i]))
            out.append((book, i))
    return out


def quoted(lines):
    said = {}
    for b, i in lines:
        said.setdefault(b.texts[i], []).append(day(b.times[i]))
    return "; ".join(
        f'"{text}" ({max(days)}'
        + (f", in {len(days)} places)" if len(days) > 1 else ")")
        for text, days in said.items())


def hide(library, found):
    """Take rows out of memory, for every program that reads the files.
    Returns what a client has to be told about it."""
    by, told = {}, []
    for book, i in found:
        by.setdefault(book.name, set()).add((book.texts[i], book.times[i]))
    for name, lines in by.items():
        session = library.pool.get(name)
        session.drain()
        trie = session.trie
        trie.mask_rows([i for i, line in enumerate(
            zip(trie.texts, trie.timestamps)) if line in lines])
        # known still, so that a history sent again does not bring it back.
        # The user saying it again does
        trie._seen_hashes.update(trie._norm_hash(text) for text, _ in lines)
        session.save()
        told += session.told()
    return told


def remember(engine, library, text, replaces="", max_chars=0):
    """One line for every later chat, and out with the one it corrects."""
    if library.pool.read_only:
        refuse_write("salt_remember", "add to memory")
    text = need_text("text", text, max_chars)
    replaces = (replaces or "").strip()
    engine.ready()
    books = library.all()
    old = lines_like(books, replaces) if replaces else []
    near = [(b, i) for b, i in closest(engine, books, text, ALIKE)
            if (b, i) not in old and plain(b.texts[i]) != plain(text)]
    session = library.pool.get(NOTES)
    session.drain()
    with engine.lock:
        info = session.trie.add_turn(
            text, role="user", origin=NOTE, tokenizer=engine.tokenizer,
            model=engine.model, device=engine.device, save=False,
            sentences=[text], keep=lambda s: any(map(str.isalnum, s)),
            renew=True)
    if not info["added"]:
        raise ToolError("invalid_argument",
                        "text holds nothing that a later chat could use, "
                        "write one complete sentence")
    session.save()
    out = ["Remembered."] + session.told()
    if old:
        out += ["Forgotten: " + quoted(old)] + hide(library, old)
    elif replaces:
        out += ["Nothing was forgotten, no line reads like the one in "
                "replaces."] + [not_read(library)] * bool(library.unread)
        near = near or closest(engine, books, replaces, CLOSE, 1)
    if near:
        library.pool.turn.outdated.update(plain(b.texts[i]) for b, i in near)
        out.append(f"Already in memory about the same: {quoted(near)}. If "
                   f"one is out of date, call salt_forget with it.")
    return "\n".join(out)


def forget(engine, library, text, max_chars=0):
    """One line out of memory, wherever it was said."""
    if library.pool.read_only:
        refuse_write("salt_forget", "take a line out of memory")
    text = need_text("text", text, max_chars)
    engine.ready()
    books = library.settled()
    # said and taken back at once, it is only in the message being answered
    found, here, told = lines_like(books, text), library.asking(text), []
    # a line that salt_remember found out of date is corrected, as with
    # replaces, unless the message says it once more
    fixed = found and library.pool.turn.outdated.issuperset(
        plain(b.texts[i]) for b, i in found) and not any(
            carrying(text) <= carrying(b.texts[i]) for b, i in here)
    if found or here:
        told = hide(library, found + ([] if fixed else library.unsay(text)))
    if not found:
        near = closest(engine, books, text, CLOSE, words=True)
        more = "\n" * bool(library.unread) + not_read(library)
        if near:
            return "\n".join([
                ("The message you are answering is not kept. Nothing else was "
                 "forgotten yet." if here else "Nothing was forgotten yet.")
                + " These lines are the closest. To take one out, call "
                  "salt_forget again with the whole line:",
                *(f"- {b.texts[i]}" for b, i in near), *told]) + more
        if not here:
            return ("Nothing was forgotten: no line in memory is about that."
                    + more)
    out = [f"Forgotten: {quoted(found or here)}. No later lookup shows it. "
           f"Its text stays in the files on this machine."] + told
    out += [not_read(library)] * bool(library.unread)
    near = closest(engine, library.all(), text, SAME)
    if near:
        out.append(f"Still in memory: {quoted(near)}. If one says the same, "
                   f"call salt_forget with it too.")
    return "\n".join(out)
