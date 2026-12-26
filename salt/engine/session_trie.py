# -*- coding: utf-8 -*-
"""
SessionTrie: a persistent, continuously-growing keyword-trie cache for
multi-turn chat, built on SALT's default `coverage` selector.

The one-shot connector (`salt/compress.py`) rebuilds the trie from scratch for every
request and throws all state away. A chat tool instead wants ONE trie per
conversation that is (1) reused every turn, (2) grown every turn as new content
arrives (user messages, attached docs, assistant replies), and (3) stored in a
reusable on-disk cache. SessionTrie provides exactly that, reusing the shared
primitives in `salt.engine.trie_core` so selection behavior is identical to the
batch compressor.

Design:
  * `add_turn(text, role)` runs the two expensive model passes (dense-attention
    keywords + BGE [CLS] embeddings) ONLY on the new sentences, then appends them
    to an append-only corpus. Old sentences are never re-embedded.
  * `compress(query, budget_pct)` rebuilds the cheap trie over ALL sentences,
    SEEDS the prior-turn per-node coverage so already-surfaced material is
    discounted, runs `coverage_select`, and persists the merged coverage. Each
    turn therefore favors still-uncovered content (cross-turn submodular memory).
    Per-turn work that only the newest sentences can change — each sentence's
    expanded lexical token set, and the keyword document frequencies the theme
    profile reads — is derived at ingest and carried forward; the trie itself
    is still rebuilt every turn.
  * Cross-turn coverage is keyed by the canonical frozenset of each trie node's
    root->node keyword path, so it survives the trie being rebuilt (and grown)
    every turn — see `coverage_select(seed_coverage=...)` in salt.engine.celf.

Persistence mirrors `GroupStore`: a per-conversation `cache_dir/<id>/` holding
`embeddings.npy` + `state.pkl` + `config.json`, written atomically. Several
programs may hold one conversation: `refresh` reads what another one saved, and
`save` puts its own new rows after them.

Usage:
    from salt.engine.compressor import load_bge
    tok, mdl = load_bge("BAAI/bge-small-en-v1.5", "cpu")
    st = SessionTrie("conv1", cache_dir="/tmp/salt_sessions")
    st.add_turn(long_document, role="doc", tokenizer=tok, model=mdl)
    out = st.compress("What were the main findings?", 0.2, tokenizer=tok, model=mdl)
    print(out["context"])
"""

import copy
import hashlib
import io
import json
import os
import pickle
import re
import time
from contextlib import contextmanager, suppress
from pathlib import Path

import numpy as np

try:
    import fcntl
except ImportError:
    fcntl = None

from salt.engine.chat_text import (LIST_ROW_WORDS, as_encoded,
                                   clean_chat_text, count_words,
                                   is_protected_chat_unit, join_links,
                                   join_short_units, keep_chat_unit,
                                   keep_stops, resolve_chat_urls,
                                   restates, without_links,
                                   without_small_talk)
from salt.engine.embedder import split_sentences as embed_split_sentences
from salt.engine.sentence_filter import filter_texts
from salt.engine.trie_core import (
    run_dense_attention, get_bge_sentence_embeddings, embed_query,
    profile_themes, is_content_word, clean_text_words, expand_with_stems,
    extract_query_keywords, extract_proper_nouns_in_query,
    clean_query_word, build_trie_paths, soft_stem,
)
from salt.engine.celf import coverage_select

VALID_ROLES = ("user", "assistant", "doc", "worker")
# Roles that are somebody speaking in this session rather than a file
# attached to it. They share the near-dup gate, the eviction mask and the
# conversation branch of the trie; 'doc' shares none of the three.
CONVERSATION_ROLES = ("user", "assistant", "worker")
# Model-authored roles, the ones assistant_weight scales in the theme
# profile; user and doc rows always count in full.
DOWN_WEIGHT_ROLES = ("assistant", "worker")
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"

# Synthetic root keyword for per-file trie branches. Sentences ingested with a
# `source` get this token injected at compress time with a document frequency
# above every real keyword, so path SF-ordering places it first and the whole
# file hangs off the shared root as ONE branch (its own sub-trie). CELF's
# branch discounting then spreads budget across files + conversation themes
# instead of letting one large attachment flood selection. The section sign
# cannot appear in tokenized text keywords, so collisions are impossible.
FILE_TOKEN_PREFIX = "§file:"
# what the path of an attachment begins with when a tool returned it. The
# call stands behind it
TOOL_RESULT = "tool:"

# Coverage-decay floor: entries whose decayed count falls below this are
# dropped from the persisted dict entirely. Content is never deleted — only
# a node's residual suppression. The floor bounds the dict ONLY under its
# conditions: --coverage-half-life must be on (off by default), attachment
# branches are exempt unless --coverage-decay-docs, and keys orphaned by
# trie churn never decay-match anything — those need --coverage-gc, and an
# unconditional bound needs --coverage-max-keys.
COVERAGE_DECAY_FLOOR = 0.05

# Per-source theme profiling (opt-in): each source's df values are rescaled
# onto this common scale before the max-merge, so a 400-sentence attachment
# and a 12-sentence conversation meet as equals. Buckets smaller than
# MIN_SOURCE_SENTENCES fold into the conversation bucket — a 2-sentence
# attachment has every keyword at df 1 and would mint them all as themes.
DF_SCALE = 1000
MIN_SOURCE_SENTENCES = 3

# the least a scoped turn may read: a fraction of a short branch is
# smaller than any one of its sentences, and a few hundred words cost
# inference nothing
SCOPE_FLOOR_WORDS = 400

# what `evidence` reports about a set of rows and one query, in order
EVIDENCE_KEYS = ("rows", "terms", "top3", "match")
# a call's rows hold nothing for its query when the three closest
# average under EVIDENCE_TOP3 and under EVIDENCE_MATCH of the query's
# term information is found in them. Judged only where the call may
# select from HOLD_MIN_WORDS or more: a small memory is found empty too
# easily, and a fraction of it is a short block already
EVIDENCE_TOP3 = 0.54
EVIDENCE_MATCH = 0.5
HOLD_MIN_WORDS = 5000

# a name in more than this share of the lines says nothing about where an
# answer is, once there are this many lines
NAME_SHARE = 0.1
NAME_LINES = 200

# what one row of the corpus is, list by list
ROW_LISTS = ("texts", "roles", "turns", "sources", "origins", "timestamps",
             "n_words", "keyword_weights", "alive")
# what every version has saved of a session, and what each part is
SAVED = {"texts": list, "roles": list, "turns": list, "n_words": list,
         "keyword_weights": list, "coverage": dict, "seen_hashes": set,
         "next_sentence_index": int, "next_turn_index": int}
# how long a program waits for another one to finish with the files
LOCK_WAIT_S = 5.0

# Orphan-GC grace (compress calls): an orphaned coverage key is inert
# while orphaned, so the only cost of dropping one is that a later
# reordering could resurrect the same prefix and find its suppression
# gone. The grace window keeps recently-touched keys around long enough
# for that to be rare.
COVERAGE_GC_GRACE = 8

# Topic-shift drift detection. Each query's BGE cosine against the mean of
# the last DRIFT_WINDOW conversation-sentence embeddings is compared to the
# session's own EMA baseline — BGE cosines have a high, corpus-shaped floor,
# so an absolute threshold would be fragile across models and domains.
# Detection runs whenever the turn has a query and the conversation holds at
# least DRIFT_MIN_SENTENCES sentences (below that the baseline is noise);
# it only ACTS (seed damping + query boost) behind `shift_damping`.
DRIFT_WINDOW = 12
DRIFT_MIN_SENTENCES = 6
DRIFT_EMA_ALPHA = 0.3

# On a shift turn only STALE suppression is damped: coverage keys that were
# incremented within the last SHIFT_FRESH_WINDOW compress calls keep their
# full counts. Scaling the whole seed uniformly would hand the freed
# budget straight back to the topic being pivoted AWAY from — its
# suppression is the largest and freshest, so lifting it too cancels the
# very discount that was keeping it out. Freshness, not source, is the
# discriminator: a stale attachment branch is damped like a stale
# conversation theme, so a pivot back to a document also resurfaces it.
#
# Known granularity limits of the freshness proxy:
# staleness is per trie NODE, not per topic — a long single-topic phase
# leaves its own early, already-covered nodes stale, so the pivot-away turn
# also briefly relaxes them; and the damped turn's own selections re-stamp
# the returned topic fresh, so the trie-side relief lasts one turn per
# return (a sustained return rides the query channels and the tail until
# its keys go stale again). With coverage decay (A) also active, decayed
# conversation keys shrink toward the floor while doc branches stay exempt,
# so most remaining stale MASS sits in attachments — damping then mostly
# re-opens documents on pivot turns.
SHIFT_FRESH_WINDOW = 3


def file_token(source):
    return FILE_TOKEN_PREFIX + source


EP_TOKEN_PREFIX = "§ep:"

# one row per branch of the trie, as branch_scores() reports them
BRANCH_KEYS = ("name", "rows", "words", "centroid", "peak", "terms", "names")


def ep_token(episode_id):
    return f"{EP_TOKEN_PREFIX}{episode_id:04d}"


def assign_episodes(timestamps, sources, gap_hours):
    """Episode id per conversation row: a wall-clock ingest gap over
    gap_hours opens a new episode. Attachment rows get None (they keep
    their §file: branch). Forward-only scan, so appended rows never
    re-key old boundaries."""
    gap = gap_hours * 3600.0
    ids, cur, prev_ts = [], 0, None
    for ts, src in zip(timestamps, sources):
        if src:
            ids.append(None)
            continue
        if ts is not None and prev_ts is not None and ts - prev_ts > gap:
            cur += 1
        if ts is not None:
            prev_ts = ts
        ids.append(cur)
    return ids


def extract_query_identifiers(query_text):
    """Identifier-shaped query tokens the alpha-gated extractor drops:
    dates, versions, numbers, code-like names. Normalized with
    clean_query_word so they compare equal to the sentence side's
    clean_text_words tokens."""
    out = set()
    for w in query_text.split():
        c = clean_query_word(w)
        if len(c) >= 2 and not c.isalpha() and any(ch.isalnum() for ch in c):
            out.add(c)
    return out


def without_common_names(question, lines):
    """A question without the names that stand nearly everywhere: the lines
    closest to a speaker's name are the greetings. `lines` holds the words
    of every line."""
    if len(lines) < NAME_LINES:
        return question
    for name in extract_proper_nouns_in_query(question):
        word = soft_stem(name)
        if sum(word in words for words in lines) > NAME_SHARE * len(lines):
            question = re.sub(rf"\b{re.escape(name)}(?:['\u2019]s)?\b ?", "",
                              question, flags=re.IGNORECASE)
    return question.strip()


def split_lines(text, tokenizer):
    """The sentences of every line, word for word and in their order. A
    line said twice is there twice, and one too long to encode is cut
    between two words."""
    return [piece for line in text.splitlines()
            for sent, _, _ in embed_split_sentences(keep_stops(line),
                                                    len(line) + 1)
            for piece in _chunk_by_tokens(sent, tokenizer)]


def _chunk_by_tokens(sent, tokenizer, max_tokens=400, _depth=0):
    """Word-boundary bisection for over-long pre-split sentences (BGE
    truncates past ~512 tokens, so an over-budget unit would lose its tail).
    Bisects recursively because token density is uneven — a proportional
    word split cannot guarantee the cap when some words tokenize heavily."""
    try:
        n = len(tokenizer.encode(sent, add_special_tokens=False))
    except Exception:
        n = len(sent) // 4
    words = sent.split()
    if n <= max_tokens or len(words) < 2 or _depth >= 8:
        return [sent]
    mid = len(words) // 2
    return (_chunk_by_tokens(" ".join(words[:mid]), tokenizer, max_tokens, _depth + 1)
            + _chunk_by_tokens(" ".join(words[mid:]), tokenizer, max_tokens, _depth + 1))


class RefusedState(ValueError):
    """Why a saved session is not opened."""


class PlainUnpickler(pickle.Unpickler):
    """Reads numbers, text and the lists, dicts and sets of them, all a
    saved session is made of. A pickle that names a function or a class
    would run it, so one that names any is refused."""

    def find_class(self, module, name):
        raise RefusedState(
            f"it asks for {f'{module}.{name}'[:80]!r} to be run and a "
            f"conversation saved by SALT holds only text and numbers")


class SessionTrie:
    """Persistent, growing per-conversation trie for multi-turn compression."""

    def __init__(self, conversation_id, cache_dir=None,
                 model_name=DEFAULT_MODEL, theme_percentile=0.9,
                 lam=0.5, query_mass_ratio=1.0, max_keywords_ratio=0.4,
                 budget_pct_default=0.20, max_sentences=None,
                 read_only=False):
        base = Path(cache_dir) if cache_dir else (Path(__file__).parent / "session_cache")
        self.conversation_id = conversation_id
        self.cache_dir = base / conversation_id
        self.read_only = read_only      # opening it leaves no trace
        if not read_only:
            self.make_folder()
        self.config = {
            "conversation_id": conversation_id,
            "model_name": model_name,
            "dim": None,
            "theme_percentile": theme_percentile,
            "lam": lam,
            "query_mass_ratio": query_mass_ratio,
            "max_keywords_ratio": max_keywords_ratio,
            "budget_pct_default": budget_pct_default,
            "max_sentences": max_sentences,
        }
        self._blank()
        self._refuse_links()
        self._loaded = self.load()

    def make_folder(self):
        """The folder of its files. It holds what was said, so other
        accounts are kept out of it."""
        self.cache_dir.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.cache_dir.mkdir(mode=0o700, exist_ok=True)

    def _refuse_links(self):
        """SALT makes no links in here. What it writes about a session
        would go through one into a file outside, a shell's start-up file
        for example."""
        for path in self.cache_dir.rglob("*"):
            if path.is_symlink():
                raise ValueError(f"{path} is a link to another place, and a "
                                 f"conversation holds only files of its own")

    def _blank(self):
        """Everything the files hold, as a session nobody wrote has it."""
        # --- append-only corpus (one entry per kept sentence) ---
        self.texts = []                 # list[str]
        self.roles = []                 # list[str] in VALID_ROLES
        self.turns = []                 # list[int] turn index the sentence entered on
        self.sources = []               # list[str|None]: None = conversation,
                                        #   else attachment id -> per-file branch
        self.paths = {}                 # dict[str, str]: attachment id -> the
                                        #   file it was read from, "" for a
                                        #   text without one, and nothing for
                                        #   what an earlier version stored
        self.places = {}                # dict[int, int]: where a row stands in
                                        #   its file, if not at its number
        self._attached = set()          # those attached since `_synced`
        # who produced the text when it was not this session's own two
        # speakers: the worker's roster name on a delegated answer, None
        # everywhere else (and on every row saved before 2.10.22)
        self.origins = []               # list[str|None]
        # wall-clock ingest time, one stamp per add_turn call shared by that
        # message's sentences: this is when the text was FILED, not when it
        # was authored, and a message is filed once
        self.timestamps = []            # list[float|None] (None = pre-2.9.20)
        self.n_words = []               # list[int]
        self.keyword_weights = []       # list[dict[str, float]]  (cached attention keywords)
        # A bounded session masks rows dead rather than deleting them. Row
        # indices are permanent — kvtrace references sent_idx for the whole
        # life of the session and coverage keys are df-rank-sensitive, so a
        # removal would renumber both — and a masked row keeps its text,
        # its vector and its place.
        self.alive = []                 # list[bool] (False = masked out)
        self.embeddings = None          # np.ndarray (n, dim) float32  (cached BGE [CLS])
        self._lost = []                 # rows whose vector is still missing

        # --- derived caches: reconstructible, never persisted, never
        # authoritative. See _lex_tokens for why a miss is only ever slow.
        self._lex = {}                  # text -> expanded lexical token set
        self._kw_df = None              # dict[str, int] over LIVING rows
        self._kw_df_rows = None         # (n_rows, n_alive) the counts describe

        # --- cross-turn state ---
        self.coverage = {}              # dict[frozenset[str], float]  accumulated per-node coverage
        self._seen_hashes = set()       # cross-turn sentence dedupe
        self.drift_ema = None           # EMA of query-vs-recent-conversation cosine
        self.coverage_turn = {}         # dict[key -> compress call of last increment]
        self.row_shown = {}             # dict[int, float]  row-keyed coverage (row_coverage)
        self.row_turn = {}              # dict[row -> compress call of last selection]
        self.kw_order = []              # frozen keyword order (stable_keys, append-only)
        self.theme_admitted = set()     # sticky theme membership (stable_keys)
        self._n_compress = 0            # completed compress() calls (freshness clock)
        self.n_near_dups = 0            # sentences suppressed by the near-dup gate
        self.dirty = False              # unsaved add_turn(save=False) mutations
        self.load_repair = None         # last load's reconcile record (None = clean)
        self._disk = None               # the write of the files last read or made here
        self._synced = 0, 0             # rows and turns that write already holds
        self._renewed = set()           # rows since then that were said before

        # --- counters ---
        self.dim = None
        self._next_sentence_index = 0
        self._next_turn_index = 0

    # ── properties ────────────────────────────────────────────────────────
    @property
    def first_row(self):
        """What this trie holds first and when that was said, None when it
        is empty."""
        return next(zip(self.texts, self.timestamps), None)

    @property
    def joined(self):
        """Whether the last save put these rows after another program's,
        where a sentence both have stands under the other one's time."""
        return self._disk is False

    @property
    def is_loaded(self):
        return self._loaded

    @property
    def n_sentences(self):
        return len(self.texts)

    @property
    def n_alive(self):
        return sum(1 for a in self.alive if a)

    @property
    def n_unsaved(self):
        return self.n_sentences - self._synced[0]

    @property
    def n_masked(self):
        return len(self.alive) - self.n_alive

    @property
    def n_renewed(self):
        """How many masked rows were said again later by the same speaker."""
        if all(self.alive):
            return 0
        said = self._said_at()
        return sum(self._said(i) in said for i in range(self.n_sentences)
                   if not (self.alive[i] or self.sources[i]))

    @property
    def n_capped(self):
        """The masked rows of the conversation. Those of an attachment were
        in an older version of it."""
        return sum(not a and not s for a, s in zip(self.alive, self.sources))

    @property
    def live_words(self):
        """The selection budget's base. One definition on purpose: the CLI
        sizes its prompt warning from the same number compress() divides,
        and a second copy of the filter is how the two drift apart."""
        return sum(w for w, a in zip(self.n_words, self.alive) if a)

    @property
    def n_turns(self):
        return self._next_turn_index

    @property
    def attached_sources(self):
        return sorted({s for s in self.sources if s})

    # ── derived caches ────────────────────────────────────────────────────
    def _lex_tokens(self, text):
        """One sentence's expanded lexical tokens, derived once and reused.

        `coverage_select` scores the query's lexical channel against this set
        for every living sentence on every turn, and re-derives it from the
        text each time. The answer cannot change:
        `expand_with_stems(clean_text_words(...))` is pure and a stored
        sentence is immutable, so the whole per-turn pass is recomputation.

        Ingest fills the cache while the two model passes are already
        running, which is why the cost disappears rather than moves. Text
        that arrives another way — a session resumed from disk, a corpus
        assembled field by field — fills on its first miss with the value
        the selector would have built itself. The cache is therefore never
        authoritative and a miss costs time, not accuracy. It is not
        persisted: refilling is cheaper than a state format change."""
        toks = self._lex.get(text)
        if toks is None:
            toks = expand_with_stems(clean_text_words(text))
            self._lex[text] = toks
        return toks

    def _live_kw_df(self):
        """Keyword document frequency over the living corpus, carried
        forward instead of recounted.

        `profile_themes` derives df[kw] = how many living rows carry kw by
        walking every row's keyword dict on every turn, but the living set
        moves by exactly the rows one turn appends or masks. This count is
        maintained at those two sites and REBUILT whenever the rows it
        describes stop matching the corpus, so a resumed session, a
        crash-repaired one, or a corpus assembled field by field falls back
        to a full count instead of trusting stale numbers. Each maintenance
        site updates the row pair last, so an interrupt between a row and
        its count leaves a mismatch that rebuilds rather than a skew that
        survives."""
        rows = (len(self.texts), self.n_alive)
        if self._kw_df is None or self._kw_df_rows != rows:
            df = {}
            for kw, alive in zip(self.keyword_weights, self.alive):
                if alive:
                    for k in kw:
                        df[k] = df.get(k, 0) + 1
            self._kw_df, self._kw_df_rows = df, rows
        return self._kw_df

    def _kw_df_add(self, kw):
        if self._kw_df is None:
            return
        for k in kw:
            self._kw_df[k] = self._kw_df.get(k, 0) + 1
        self._kw_df_rows = (self._kw_df_rows[0] + 1, self._kw_df_rows[1] + 1)

    def _kw_df_drop(self, kw):
        # Delete at zero: profile_themes never mints a key for a row that
        # is not there, and its theme threshold is an index into the count
        # of keys, so a zero left behind would move the cutoff.
        if self._kw_df is None:
            return
        for k in kw:
            n = self._kw_df.get(k, 0) - 1
            if n > 0:
                self._kw_df[k] = n
            else:
                self._kw_df.pop(k, None)
        self._kw_df_rows = (self._kw_df_rows[0], self._kw_df_rows[1] - 1)

    def _themes_from_df(self, df, theme_percentile=None):
        """(kw_df, theme_keywords) from a maintained count, mirroring
        `profile_themes` line for line: the same percentile index into the
        sorted df values, the same `>=` membership, the same answer for a
        corpus that mints no keywords at all (a living corpus can be all
        table rows, whose words are no content words). The dict handed back
        is a copy on purpose — compress() injects the §file: tokens into
        what it gets — so the maintained count is never the thing a caller
        mutates."""
        if not df:
            return {}, set()
        if theme_percentile is None:
            theme_percentile = self.config["theme_percentile"]
        values = sorted(df.values())
        idx = int(len(values) * theme_percentile)
        threshold = values[min(idx, len(values) - 1)]
        return dict(df), {k for k, v in df.items() if v >= threshold}

    # ── ingest ────────────────────────────────────────────────────────────
    @staticmethod
    def _norm_hash(text):
        return hashlib.sha1(" ".join(text.lower().split()).encode("utf-8")).hexdigest()

    def _said(self, row):
        """Who said a row, and what."""
        return (self.roles[row], self.origins[row],
                self._norm_hash(self.texts[row]))

    def _said_at(self):
        """The living rows of the conversation by who said what."""
        rows = {}
        for i in range(self.n_sentences):
            if self.alive[i] and self.sources[i] is None:
                rows.setdefault(self._said(i), []).append(i)
        return rows

    def _retire(self, row):
        """Mask one row. What is derived from it goes with it: two rows can
        hold the same text, which costs the living one a re-derivation and
        never a wrong answer."""
        self.alive[row] = False
        self._kw_df_drop(self.keyword_weights[row])
        self._lex.pop(self.texts[row], None)

    def mask_rows(self, rows):
        """Take rows out of memory for good and say how many there were.
        The verbatim-dedupe hash of one goes with it unless a living row
        still says the same, so that saying it again stores it again."""
        rows = [i for i in rows if self.alive[i]]
        for i in rows:
            self._retire(i)
        if rows:
            self._seen_hashes -= (
                {self._norm_hash(self.texts[i]) for i in rows}
                - {self._norm_hash(t) for t, on in zip(self.texts, self.alive)
                   if on})
            self.dirty = True
        return len(rows)

    def _rows_of(self, source):
        """The living rows of an attachment, by the hash of their text."""
        return {self._norm_hash(self.texts[i]): i
                for i in range(self.n_sentences)
                if self.sources[i] == source and self.alive[i]}

    def _parts(self, source):
        """The living rows of an attachment. An earlier version, which
        noted no path, put all texts of one name together, and those come
        apart here by the turn they were stored in."""
        parts = {}
        for row in self._rows_of(source).values():
            parts.setdefault(source in self.paths or self.turns[row],
                             []).append(row)
        return [*parts.values()] or [[]]

    def name_file(self, name, path, text):
        """What the file at `path` is called in this conversation: the name
        it has here already, else `name`, with as much of its folder before
        it as tells it from another file of that name. Where that one is
        not known to be somewhere else (a session of an earlier version, a
        file that was moved), half of its sentences in `text` make it the
        same file. Of several texts that an earlier version put together
        under that name, all that is not in `text` is called `earlier/` and
        the name from then on. What a tool returned is no file that can be
        moved, and a number tells two results of one name apart."""
        for known, there in self.paths.items():
            if there == path:
                return known
        # no prompt takes the bytes in a name that are no text
        name, path = (t.encode("utf-8", "replace").decode()
                      for t in (name, path))
        taken = {*self.attached_sources, *self.paths}
        folders = [" ".join(f.split()) or "_" for f in Path(path).parts[1:-1]]
        base = name.rsplit("/", 1)[-1]
        if path.startswith(TOOL_RESULT):
            base, folders = name, []
        # an earlier version stored <url> for every link
        held = f"{text}\n{without_links(text)}".lower()

        def missing(rows):
            """Those that are not in the text. Most are, one after the
            other, so each is looked for where the last one was found."""
            out, at = [], 0
            for i in rows:
                said = self.texts[i].lower()
                found = held.find(said, at)
                if found < 0:
                    found = held.find(said, 0, at + len(said))
                if found < 0:
                    out.append(i)
                else:
                    at = found
            return out

        for other in sorted(taken):
            there = self.paths.get(other, "")
            if (other.rsplit("/", 1)[-1] != base
                    or there.startswith(TOOL_RESULT)
                    or os.path.isfile(there)):
                continue
            parts, same, rest = self._parts(other), False, []
            for part in parts:
                few = part[::len(part) // 200 + 1]
                gone = missing(few)
                near = 2 * len(gone) <= len(few)
                if len(few) < len(part) and len(parts) > 1:
                    gone = missing(part) if near else part
                same, rest = same or near, rest + gone
            if not same:
                continue
            if len(parts) > 1:
                apart = f"earlier/{other}"
                while apart in taken:
                    apart = f"earlier/{apart}"
                for i in rest:
                    self.sources[i] = apart
            return other
        longer = ["/".join((*folders[i:], base))
                  for i in range(len(folders) - 1, -1, -1)]
        counted = [f"{base} ({i})" for i in range(2, len(taken) + 3)]
        return next(n for n in (name, *longer, *counted) if n not in taken)

    def add_turn(self, text, role="user", *, tokenizer, model, device="cpu",
                 source=None, origin=None, sentences=None, keep=None,
                 dedup_cos=None, max_sentences=None, save=True,
                 filed_at=None, path=None, renew=False):
        """Split/filter/encode NEW text and append it to the growing corpus.

        Runs the dense-attention keyword pass and the BGE [CLS] embedding pass on
        the new sentences only (old sentences are never re-encoded). `role` is
        stored for provenance; it does not affect weighting (user/assistant/doc
        text is ingested identically). `source` (e.g. an attached file's name)
        groups the sentences into their own trie branch at compress time —
        see FILE_TOKEN_PREFIX; None means the main conversation trie. A
        sentence that an attachment has already is not stored for it again,
        whoever else has said it.

        `path` (opt-in) is the file an attachment was read from. The text
        then takes the place of what the same file held before: sentences
        that are gone are masked like those past `max_sentences`, new ones
        are added and the others stay. `name_file` says what the file is
        called. For an attachment the result has that name as `source`, and
        how many of its sentences stayed (`kept`) and went (`gone`).

        `origin` records WHO produced the text when it was not one of this
        session's own two speakers — the roster name of the worker that
        answered a delegation, alongside role='worker'. It is provenance
        only: like `role` it does not affect weighting, and a worker's
        sentences are conversation sentences in every other respect.

        `sentences`, when given, is an already-segmented unit list (e.g. from
        `salt.chat.pdfio.split_document_sentences`) used INSTEAD of the
        built-in clean+split pass; the junk filter, cross-turn dedupe and the
        per-unit token cap still apply. `keep` (a text predicate, e.g.
        `pdfio.is_protected_unit`) exempts structural units — headings,
        grouped tables, equations — from the junk filter. Raw conversation
        ingest with no predicate defaults to `is_protected_chat_unit`, so
        table rows, pipelines, rescued link sentences and code-shaped lines
        survive the junk filter's length gates. The short lines of any role
        but the user survive them too, put together by `join_short_units`.

        Chat text is stored verbatim apart from whitespace normalization
        and the <url> put for a link of 200 characters or more: code,
        tables, pipes and markup survive as typed, and the URL decision
        runs before any junk gate. The eval compressor path
        (salt/engine/compressor.py) keeps its own cleaner and filter
        defaults and is unaffected.

        `dedup_cos` (opt-in, None = off) is a near-duplicate gate for
        conversation ingest: a new sentence in a CONVERSATION_ROLES role
        whose BGE cosine against an earlier sentence of the SAME role reaches
        the threshold is not appended, unless a number, a day, a name or a
        yes or no differs, which makes it a correction. Restatements and re-asked questions
        otherwise inflate keyword document frequency — the statistic that
        mints themes and orders the trie — so boilerplate phrasing can
        become a theme branch and steal selection budget. Same-role-only
        means an assistant restatement can never suppress the user's own
        words; doc-role and attachment (`source` set) ingest is exempt.
        A suppressed sentence's hash is withdrawn from the cross-turn
        dedupe — the text lives in the corpus nowhere, so an exact re-send
        is judged afresh (re-gated and logged while the gate is on,
        ingestible again once it is off or the threshold raised). The turn
        still advances; each suppression is appended to `near_dups.jsonl`
        in the session dir (with its cosine, so the threshold can be tuned
        against real data) and counted in the persisted `n_near_dups`.

        `max_sentences` (opt-in, None = off) caps the living conversation
        corpus: once this ingest pushes it past the cap, the oldest living
        conversation rows are masked out of memory until it meets the cap
        again. It leaves attachments alone. Nothing is deleted, so the
        text, the vector and above all the row index of a masked sentence
        stay valid forever — see `_evict_if_needed`, which also explains
        why a bounded session wants one of the coverage bounds on too.
        The returned `masked` count says how many rows this call retired.
        A masked sentence's verbatim-dedupe hash is withdrawn with it, so
        re-sending it word for word stores it again rather than reading as
        a duplicate of a row no longer in memory.

        `save=False` skips the end-of-call `save()` and marks the trie
        `dirty` instead. The caller owns persisting the batch: `dirty`
        clears on the next `save()`.

        `filed_at` (opt-in, epoch seconds): the wall-clock time stored
        on this call's rows. Default None stamps the moment of ingest,
        as always; a replay of an old conversation can pass the time
        the exchange really happened so the stored gaps stay true.

        `renew` (opt-in) keeps a sentence of the conversation where its
        speaker said it last: said again, it is stored anew and the earlier
        row is masked, so of A, B and A again the last one stands. What the
        user says is stored too when somebody else said it before. By
        default, and under `dedup_cos`, a repeat adds nothing.
        """
        if role not in VALID_ROLES:
            raise ValueError(f"role must be one of {VALID_ROLES}, got {role!r}")
        text = (text or "").strip()
        if sentences is None and not text:
            return {"added": 0, "filtered": 0, "near_dups": 0, "masked": 0,
                    "n_total": self.n_sentences,
                    "turn": self._next_turn_index}

        if sentences is not None:
            if keep is keep_chat_unit:      # a text file keeps its links
                sentences = resolve_chat_urls(join_links(sentences), file=True)
            all_texts = []
            for s in sentences:
                s = " ".join((s or "").split())
                if s:
                    all_texts.extend(_chunk_by_tokens(s, tokenizer))
        else:
            units = split_lines(clean_chat_text(text), tokenizer)
            if keep is None:
                keep = is_protected_chat_unit
                if role != "user":
                    units = without_small_talk(join_short_units(
                        units, keep, max_words=LIST_ROW_WORDS))
                    keep = keep_chat_unit
            all_texts = resolve_chat_urls(join_links(units))
        # repeats drop by hash below: the filter's own check reads only a-z
        # and 0-9, so two sentences in any other alphabet look the same to it
        sentences, *_ = filter_texts(all_texts, aggressive=True,
                                     remove_urls=True, deduplicate=False,
                                     strip_urls=True, lenient=True, keep=keep)
        # cross-turn dedupe: drop sentences already present in the corpus.
        # The new ones count as present once their rows are, below: noted
        # here, a message whose encoding fails could never be sent again
        hashes = [self._norm_hash(s) for s in sentences]
        seen, gone, about = self._seen_hashes, [], {}
        if source is not None:
            if path is not None:
                source = self.name_file(source, path, " ".join(sentences))
            seen = self._rows_of(source)
            if path is not None and hashes:
                here = set(hashes)
                gone = [i for h, i in seen.items() if h not in here]
            about = {"source": source, "gone": len(gone),
                     "kept": len(seen) - len(gone) if hashes else 0}
        renew = (renew and source is None and dedup_cos is None
                 and not seen.isdisjoint(hashes))
        said_at = self._said_at() if renew else {}
        fresh, noted, earlier = [], set(), {}
        for s, h in zip(sentences, hashes):
            if h in noted:
                continue
            if h in seen:
                rows = said_at.get((role, origin, h), [])
                if not rows and not (renew and role == "user"):
                    continue
                earlier[h] = rows
            noted.add(h)
            fresh.append(s)
        n_filtered = len(all_texts) - len(fresh)
        if not fresh:
            turn = self._next_turn_index
            self._next_turn_index += 1
            if path is not None and sentences and (
                    self._set_places(source, hashes) or gone
                    or self.paths.get(source) != path):
                self._attach(source, path, gone)
                if save:
                    self.save()
                else:
                    self.dirty = True
            return {"added": 0, "filtered": n_filtered, "near_dups": 0,
                    "masked": 0, "n_total": self.n_sentences, "turn": turn,
                    **about}

        # --- the two expensive model passes, on NEW sentences only ---
        self.restore_vectors(tokenizer, model, device)
        # one said before has its vector and keywords from its earlier row
        had = [(earlier.get(self._norm_hash(s)) or [None])[-1] for s in fresh]
        new = [s for s, row in zip(fresh, had) if row is None]
        read = [as_encoded(s) for s in new]
        attn = iter(run_dense_attention(
            read, tokenizer, model,
            max_keywords_ratio=self.config["max_keywords_ratio"],
            overlap_sents=2) if new else ())
        bge = iter(np.asarray(
            get_bge_sentence_embeddings(read, tokenizer, model, device),
            dtype=np.float32) if new else ())
        attn = [next(attn) if row is None else None for row in had]
        bge = np.stack([next(bge) if row is None else self.embeddings[row]
                        for row in had])

        if self.dim is None:
            self.dim = int(bge.shape[1])
            self.config["dim"] = self.dim
        elif bge.shape[1] != self.dim:
            raise ValueError(
                f"Embedding dim {bge.shape[1]} != session dim {self.dim}. "
                f"Clear the cache dir if changing the embedding model.")

        # Near-duplicate gate — deliberately AFTER the model passes (the
        # kept sentences' attention contexts must not change with the gate
        # on) and BEFORE the appends. Conversation roles only: documents
        # are legitimately repetitive, and gating them would silently
        # thin the very content attachments exist to preserve.
        n_near_dups = 0
        if (dedup_cos is not None and source is None
                and role in CONVERSATION_ROLES):
            keep_rows, records = self._near_dup_gate(fresh, bge, role,
                                                     dedup_cos)
            n_near_dups = len(records)
            if n_near_dups:
                self.n_near_dups += n_near_dups
                self._log_near_dups(records)
                # A suppressed sentence lives in the corpus NOWHERE, so its
                # hash must stay out of the cross-turn dedupe: an exact
                # re-send is then judged afresh — re-gated (and logged, and
                # counted) while the gate is on, ingestible again once it
                # is off or the threshold raised. Keeping the hash would
                # drop re-sends silently forever, even across launches with
                # the gate disabled.
                for r in records:
                    noted.discard(self._norm_hash(r["text"]))
                fresh = [fresh[i] for i in keep_rows]
                attn = [attn[i] for i in keep_rows]
                bge = bge[keep_rows]
        if not fresh:
            # all near-duplicates: the turn still advances, counter changed
            turn = self._next_turn_index
            self._next_turn_index += 1
            if save:
                self.save()
            else:
                self.dirty = True
            return {"added": 0, "filtered": n_filtered,
                    "near_dups": n_near_dups, "masked": 0,
                    "n_total": self.n_sentences, "turn": turn}

        turn = self._next_turn_index
        filed_at = time.time() if filed_at is None else float(filed_at)
        self._seen_hashes |= noted
        for i, sent in enumerate(fresh):
            ar = attn[i]
            kw = {} if ar else dict(self.keyword_weights[had[i]])
            for j, w in enumerate(ar["word_labels"] if ar else ()):
                if w in ar["important_words"] and is_content_word(w):
                    if j < len(ar["word_attns"]):
                        kw[w] = max(kw.get(w, 0.0), float(ar["word_attns"][j]))
            self.texts.append(sent)
            self._lex_tokens(sent)      # while the model passes already cost
            self.roles.append(role)
            self.turns.append(turn)
            self.sources.append(source)
            self.origins.append(origin)
            self.timestamps.append(filed_at)
            self.n_words.append(count_words(sent))
            self.keyword_weights.append(kw)
            self.alive.append(True)
            self._kw_df_add(kw)
            self._next_sentence_index += 1
            rows = earlier.get(self._norm_hash(sent))
            if rows is not None:
                self._renewed.add(self.n_sentences - 1)
                for row in rows:
                    self._retire(row)

        self.embeddings = (bge if self.embeddings is None
                           else np.vstack([self.embeddings, bge]))
        self._next_turn_index += 1
        if path is not None:
            self._set_places(source, hashes)
            self._attach(source, path, gone)
        elif source is not None and not seen:
            self.paths.setdefault(source, "")
        n_masked = self._evict_if_needed(max_sentences)
        if save:
            self.save()
        else:
            self.dirty = True
        return {"added": len(fresh), "filtered": n_filtered,
                "near_dups": n_near_dups, "masked": n_masked,
                "n_total": self.n_sentences, "turn": turn, **about}

    def place(self, row):
        """What the rows of one file are sorted by to read as it does."""
        return self.places.get(row, row)

    def _set_places(self, source, hashes):
        """Note where the rows of a file stand in its new text. Returns
        whether that is not where they stood."""
        rows = self._rows_of(source)
        order = [rows[h] for h in dict.fromkeys(hashes) if h in rows]
        if order == sorted(order, key=self.place):
            return False
        self.places.update((row, at) for at, row in enumerate(order))
        return True

    def _attach(self, source, path, gone):
        self.paths[source] = path
        self._attached.add(source)
        self.mask_rows(gone)

    def _near_dup_gate(self, fresh, bge, role, threshold):
        """Rows of `fresh` to keep, plus one log record per suppressed
        sentence. A sentence is suppressed when its max BGE cosine against
        prior conversation sentences of the SAME role — or an earlier kept
        sentence of this same batch — reaches `threshold` and it says the
        same, which a changed number, day or name rules out. Keep-first inside
        the batch mirrors the cross-turn direction: the first phrasing wins,
        the restatement is the duplicate. Embeddings are L2-normalized, so
        cosine is a plain dot product."""
        # living rows only: a masked sentence is out of memory, so a later
        # restatement of it is the only copy left and must be ingestible
        prior_idx = [j for j in range(self.n_sentences)
                     if self.alive[j] and self.sources[j] is None
                     and self.roles[j] == role]
        prior = self.embeddings[prior_idx] if prior_idx else None
        keep_rows, records = [], []
        for i, v in enumerate(bge):
            close = [(float(np.dot(bge[r], v)), fresh[r]) for r in keep_rows]
            if prior is not None:
                sims = prior @ v
                close += [(float(sims[j]), self.texts[prior_idx[j]])
                          for j in np.flatnonzero(sims >= threshold)]
            best, matched = max(
                (c for c in close
                 if c[0] >= threshold and restates(fresh[i], c[1])),
                default=(None, None), key=lambda c: c[0])
            if matched is not None:
                records.append({"turn": self._next_turn_index, "role": role,
                                "cos": round(best, 4), "text": fresh[i],
                                "matched": matched})
            else:
                keep_rows.append(i)
        return keep_rows, records

    def _log_near_dups(self, records):
        # Append-only diagnostic, one JSON line per suppressed sentence,
        # so the threshold can be tuned against real suppressions before
        # it is trusted. Best-effort: a logging failure must never take
        # down ingest.
        try:
            with open(self._p("near_dups.jsonl"), "a", encoding="utf-8") as fh:
                for r in records:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def _evict_if_needed(self, cap=None):
        """Mask the oldest living CONVERSATION rows once they outnumber
        `cap`, so a long session stops growing without bound. Nothing is
        deleted — a masked row keeps its text, its vector and its index
        (see `alive`) — and attachment rows are never masked and never
        counted: a document is a bounded cost the user chose, while the
        conversation is the part that grows forever. Returns how many rows
        this call retired. `cap` of None falls back to the persisted
        `max_sentences`; anything <= 0 is off, matching `coverage_max_keys`.
        Masking also withdraws the row's verbatim-dedupe hash, so
        re-sending a masked sentence word for word stores it again instead
        of dropping it against a row no longer in memory.

        What this does NOT bound is the coverage dict. Retiring a theme's
        last living rows leaves its keys in the persisted dict, inert but
        copied into every seed and every save. A conversation key decays
        away once `coverage_half_life` is on, since nothing re-increments
        it; a `§file:` key is exempt unless `coverage_decay_docs`. With
        decay off neither is collected, so a bounded session wants
        `coverage_gc`, `coverage_max_keys` or the `stable_keys` reconcile
        on as well."""
        cap = self.config.get("max_sentences") if cap is None else cap
        if cap is None or int(cap) <= 0:
            return 0
        live_conv = [i for i in range(self.n_sentences)
                     if self.alive[i] and self.sources[i] is None]
        n_evict = len(live_conv) - int(cap)
        if n_evict <= 0:
            return 0
        return self.mask_rows(live_conv[:n_evict])

    # ── compression ───────────────────────────────────────────────────────
    def _sent_data(self):
        """The living corpus, as CELF's record dicts. `sent_idx` stays the
        row's own index, so a masked row leaves a GAP rather than shifting
        the rows after it — kvtrace and the persisted coverage keys both
        read those indices. CELF orders records positionally and touches
        sent_idx only for the final document-order sort, which monotonic
        gaps leave correct."""
        return [{"sent_idx": i, "text": self.texts[i], "n_words": self.n_words[i],
                 "keyword_weights": self.keyword_weights[i],
                 "embedding_l2": self.embeddings[i]}
                for i in range(self.n_sentences) if self.alive[i]]

    def _weighted_df(self, bucket, role_weight):
        """Role-weighted document frequency: an assistant or worker row
        contributes role_weight to each of its keywords, a user or doc
        row a full count. Float df; the percentile math and the trie
        arithmetic downstream take it unchanged."""
        df = {}
        for sd in bucket:
            w = (role_weight
                 if self.roles[sd["sent_idx"]] in DOWN_WEIGHT_ROLES
                 else 1.0)
            for k in sd["keyword_weights"]:
                df[k] = df.get(k, 0.0) + w
        return df

    def _profile(self, sent_data, per_source=False, role_weight=None,
                 theme_percentile=None):
        """One (kw_df, theme_keywords) pair for CELF. Global mode is the
        frozen path: a single pooled profile_themes call. Per-source mode
        profiles each attachment and the conversation separately with the
        SAME untouched profile_themes, rescales every bucket's df onto
        DF_SCALE, and max-merges — so a large attachment can no longer set
        the percentile cutoff that evicts the conversation's own themes.
        Deliberate compromise: kw_rank downstream still orders paths from
        the one merged dict, so a keyword shared across sources takes its
        max-merged df in both. With `role_weight` set, df comes from
        _weighted_df through the same percentile mirror instead of
        profile_themes, in both modes."""
        if theme_percentile is None:
            theme_percentile = self.config["theme_percentile"]
        if not per_source:
            self._profile_diag = {"sources": 1, "keywords_conv": None}
            if role_weight is not None:
                return self._themes_from_df(
                    self._weighted_df(sent_data, role_weight),
                    theme_percentile)
            # The maintained count describes the LIVING corpus and nothing
            # else, so a caller handing over some other list of records
            # gets the full recount it asked for.
            if len(sent_data) == self.n_alive:
                return self._themes_from_df(self._live_kw_df(),
                                            theme_percentile)
            return profile_themes(sent_data, theme_percentile=theme_percentile)
        buckets = {}
        for sd in sent_data:
            buckets.setdefault(self.sources[sd["sent_idx"]], []).append(sd)
        conv = buckets.pop(None, [])
        for src in [s for s, b in buckets.items()
                    if len(b) < MIN_SOURCE_SENTENCES]:
            conv.extend(buckets.pop(src))
        grouped = ([conv] if conv else []) + list(buckets.values())
        merged_df, merged_themes = {}, set()
        keywords_conv = 0
        for bucket in grouped:
            if role_weight is not None:
                df, themes = self._themes_from_df(
                    self._weighted_df(bucket, role_weight), theme_percentile)
            else:
                df, themes = profile_themes(
                    bucket, theme_percentile=theme_percentile)
            top = max(df.values(), default=1)
            for k, v in df.items():
                s = max(1, int(round(DF_SCALE * v / top)))
                if s > merged_df.get(k, 0):
                    merged_df[k] = s
            merged_themes |= themes
            if bucket is conv:
                keywords_conv = len(themes)
        self._profile_diag = {"sources": len(grouped),
                              "keywords_conv": keywords_conv}
        return merged_df, merged_themes

    def _plan_commit(self, cov, seed, seed_passed, damped, drift_cos,
                     drift_baseline, stable_keys, coverage_gc,
                     coverage_max_keys, node_universe=None):
        """Compute the turn's coverage/EMA commit without touching any
        session state. Returns (new_coverage, new_coverage_turn,
        new_drift_ema, diag); _apply_commit() makes it real.
        `node_universe` is the key universe the bookkeeping classifies
        live-vs-orphan against; None reads this turn's trie keys."""
        if damped:
            # Increments-only merge — the one real trap of seed scaling:
            # CELF's returned coverage is seed-AS-PASSED + this turn's
            # increments, so persisting it wholesale here would persist the
            # scaled counts too — a permanent forgetting event on every
            # shift turn. Rebuild from the unscaled base instead; untouched
            # keys subtract to exactly 0.0 (the dict is copied, never
            # re-derived), so the guard only filters float noise.
            new_coverage = dict(seed)
            for k, v in cov["coverage"].items():
                d = v - seed_passed.get(k, 0.0)
                if d > 1e-12:
                    new_coverage[k] = new_coverage.get(k, 0.0) + d
        else:
            # same object, not a copy: the non-damped path has always
            # adopted CELF's returned dict wholesale
            new_coverage = cov["coverage"]
        new_coverage_turn = dict(self.coverage_turn)
        # Reconcile (stable_keys only): with the order frozen and
        # membership sticky over an append-only corpus, a persisted key
        # absent from this turn's node set can only be pre-flag history
        # or eviction residue - no node exists for it to discount this
        # turn or any later one, so carrying it forever is pure bloat.
        universe_now = (node_universe if node_universe is not None
                        else cov.get("node_keys") or set())
        n_orphans_dropped = 0
        if stable_keys:
            before_n = len(new_coverage)
            new_coverage = {k: v for k, v in new_coverage.items()
                            if k in universe_now}
            n_orphans_dropped = before_n - len(new_coverage)
            if n_orphans_dropped:
                new_coverage_turn = {k: t for k, t
                                     in new_coverage_turn.items()
                                     if k in new_coverage}
        # Persisted-dict liveness measurement (free: the live set is this
        # turn's node keys, already built by coverage_select). Orphans are
        # keys no current trie node can match - inert for selection but
        # copied forward and saved every turn.
        persisted_orphans = [k for k in new_coverage
                             if k not in universe_now]
        n_orphan_doc = sum(1 for k in persisted_orphans
                           if any(t.startswith(FILE_TOKEN_PREFIX)
                                  for t in k))
        persisted_orphan_mass = sum(new_coverage[k]
                                    for k in persisted_orphans)
        # Freshness clock for stale-only damping: stamp every key CELF
        # actually incremented this call (returned vs seed-as-passed is the
        # true in/out diff on both paths), then drop stamps for keys the
        # decay floor garbage-collected so the dict stays bounded with the
        # coverage itself. Stamps carry the PRE-increment compress counter.
        for k, v in cov["coverage"].items():
            if v > seed_passed.get(k, 0.0) + 1e-12:
                new_coverage_turn[k] = self._n_compress
        if len(new_coverage_turn) > len(new_coverage):
            new_coverage_turn = {k: t for k, t in new_coverage_turn.items()
                                 if k in new_coverage}
        # Orphan GC (opt-in): a key absent from the live node set cannot
        # discount anything this turn either way; the grace window only
        # hedges a later reordering resurrecting the same prefix. Doc keys
        # get no immortality here - the decay exemption protects
        # progressive coverage of a LIVE document branch, never orphans.
        n_gc_dropped = 0
        if coverage_gc:
            cutoff = self._n_compress - COVERAGE_GC_GRACE
            drop = [k for k in new_coverage
                    if k not in universe_now
                    and (new_coverage_turn.get(k) is None
                         or new_coverage_turn[k] < cutoff)]
            for k in drop:
                del new_coverage[k]
                new_coverage_turn.pop(k, None)
            n_gc_dropped = len(drop)
        # Hard cap (opt-in): the only unconditional bound with decay off.
        # Orphans go first regardless of grace, then live keys stalest
        # and weakest first.
        n_cap_dropped = 0
        if coverage_max_keys is not None and int(coverage_max_keys) > 0:
            cap = int(coverage_max_keys)
            if len(new_coverage) > cap:
                victims = sorted(
                    new_coverage,
                    key=lambda k: (k in universe_now,
                                   new_coverage_turn.get(k, -1),
                                   new_coverage[k]))
                for k in victims[:len(new_coverage) - cap]:
                    del new_coverage[k]
                    new_coverage_turn.pop(k, None)
                    n_cap_dropped += 1
        new_drift_ema = None
        if drift_cos is not None:
            new_drift_ema = (drift_cos if drift_baseline is None
                             else DRIFT_EMA_ALPHA * drift_cos
                             + (1.0 - DRIFT_EMA_ALPHA) * drift_baseline)
        diag = {"orphans_dropped": n_orphans_dropped,
                "persisted_orphans": len(persisted_orphans),
                "orphan_doc_keys": n_orphan_doc,
                "persisted_orphan_mass": persisted_orphan_mass,
                "gc_dropped": n_gc_dropped,
                "cap_dropped": n_cap_dropped}
        return new_coverage, new_coverage_turn, new_drift_ema, diag

    def _apply_commit(self, new_coverage, new_coverage_turn, new_drift_ema,
                      drift_cos, new_theme_admitted=None, new_kw_order=None,
                      save=True, new_row_shown=None, new_row_turn=None):
        """Make a planned commit real: coverage, freshness stamps, the
        compress counter, the drift EMA, under stable_keys the frozen
        keyword order and sticky theme set, and under row_coverage the
        row counts and row stamps, then persist (save=False marks the
        state dirty for the caller's own save path)."""
        self.coverage = new_coverage
        self.coverage_turn = new_coverage_turn
        if new_row_shown is not None:
            self.row_shown = new_row_shown
            self.row_turn = new_row_turn
        self._n_compress += 1
        if drift_cos is not None:
            self.drift_ema = new_drift_ema
        # stable_keys only: both are computed during selection to build
        # kw_rank, but applied HERE so a discarded defer_commit turn cannot
        # widen the append-only order or the sticky set (both persisted).
        if new_theme_admitted is not None:
            self.theme_admitted = new_theme_admitted
        if new_kw_order is not None:
            self.kw_order = new_kw_order
        if save:
            self.save()
        else:
            self.dirty = True

    def closest_words(self, vector, attached=False):
        """How many words the living row closest to a query's vector has, 0
        without one, which a budget must reach to hold it. `attached`
        looks at the rows of attached files alone."""
        rows = [i for i in range(self.n_sentences)
                if self.alive[i] and (self.sources[i] or not attached)]
        if not rows or self.embeddings is None:
            return 0
        return self.n_words[rows[int(np.argmax(self.embeddings[rows]
                                               @ vector))]]

    def branch_scores(self, query_embedding, query_keywords=None,
                      query_proper_nouns=None):
        """How each branch of the trie relates to one query. One row per
        attached source and one for the conversation: the cosine of the
        query against the branch's mean vector (is the branch about
        this), against its best single row (does the branch mention
        this), and how many of the query's keywords and proper nouns
        hit a row of the branch, by the same test the lexical channel
        applies. A source with fewer living rows than
        MIN_SOURCE_SENTENCES folds into the conversation, as the theme
        profile folds it. Masked rows are not read. Pure: nothing on the
        session changes. The conversation row comes first with name
        None, then the sources by name; every row carries BRANCH_KEYS.
        Empty when the session holds no living row."""
        if self.embeddings is None:
            return []
        buckets = {}
        for i in range(self.n_sentences):
            if self.alive[i]:
                buckets.setdefault(self.sources[i], []).append(i)
        if not buckets:
            return []
        conv = buckets.pop(None, [])
        for src in [s for s, b in buckets.items()
                    if len(b) < MIN_SOURCE_SENTENCES]:
            conv.extend(buckets.pop(src))
        q = np.asarray(query_embedding, dtype=np.float32)
        terms = {w for w in (query_keywords or ()) if len(w) >= 2}
        names = {p.lower() for p in (query_proper_nouns or ())}
        branches = ([(None, conv)] if conv else []) + sorted(buckets.items())
        out = []
        for name, idxs in branches:
            idxs = sorted(idxs)
            vecs = self.embeddings[idxs]
            centroid = vecs.mean(axis=0)
            norm = float(np.linalg.norm(centroid))
            about = float(centroid @ q) / norm if norm > 1e-9 else 0.0
            peak = float((vecs @ q).max())
            hit_terms = hit_names = 0
            if terms or names:
                toks = set()
                for i in idxs:
                    toks.update(self._lex_tokens(self.texts[i]))
                hit_terms = sum(1 for w in terms
                                if w in toks or soft_stem(w) in toks)
                hit_names = sum(1 for p in names
                                if p in toks or soft_stem(p) in toks)
            row = {"name": name, "rows": len(idxs),
                   "words": sum(self.n_words[i] for i in idxs),
                   "centroid": round(max(about, 0.0), 4),
                   "peak": round(max(peak, 0.0), 4),
                   "terms": hit_terms, "names": hit_names}
            assert tuple(row) == BRANCH_KEYS
            out.append(row)
        return out

    def evidence(self, rows, query_embedding, query_keywords=None,
                 query_proper_nouns=None):
        """How much a set of rows bears on one query.

        `top3` is the mean cosine of the three rows closest to the
        query, or of all of them when there are fewer. `match` is the
        share of the query's term information found in the rows, each
        term weighted by its surprisal over those rows exactly as the
        lexical channel weights its own mass, so a term every row
        carries counts for little and a term no row carries counts for
        nothing. `terms` counts the query's keywords and proper nouns.
        `top3` is None when there is no row or no query vector. Pure:
        nothing on the session changes. Carries EVIDENCE_KEYS."""
        rows = list(rows)
        top3 = None
        if (rows and query_embedding is not None
                and self.embeddings is not None):
            cos = self.embeddings[rows] @ np.asarray(query_embedding,
                                                     dtype=np.float32)
            k = min(3, len(rows))
            top3 = round(float(np.partition(cos, -k)[-k:].mean()), 4)
        terms = {w for w in (query_keywords or ()) if len(w) >= 2}
        terms |= {p.lower() for p in (query_proper_nouns or ())}
        match = 0.0
        if rows and terms:
            n = len(rows)
            toks = [self._lex_tokens(self.texts[i]) for i in rows]
            found = 0.0
            for w in terms:
                stem = soft_stem(w)
                df = sum(1 for t in toks if w in t or stem in t)
                if df:
                    found += max(float(np.log((n + 1.0) / (df + 1.0))), 1e-6)
            whole = max(len(terms) * float(np.log((n + 1.0) / 2.0)), 1e-9)
            match = round(min(1.0, found / whole), 4)
        out = {"rows": len(rows), "terms": len(terms), "top3": top3,
               "match": match}
        assert tuple(out) == EVIDENCE_KEYS
        return out

    def plain_query(self, query):
        """The query without the names that stand nearly everywhere in this
        session, or as it is when they are all it asks about."""
        plain = without_common_names(query, [
            self._lex_tokens(t) for t, on in zip(self.texts, self.alive)
            if on])
        return plain if extract_query_keywords(plain) else query

    def compress(self, query="", budget_pct=None, *, tokenizer, model,
                 device="cpu", delimiter=" ",
                 coverage_half_life=None, coverage_decay_docs=False,
                 shift_damping=None, shift_margin=0.12,
                 shift_query_boost=1.5, per_source_themes=False,
                 max_words=None, stable_keys=False, coverage_gc=False,
                 coverage_max_keys=None, defer_commit=False,
                 exclude_sent_idx=None, query_identifiers=False,
                 episode_gap=None, assistant_weight=None,
                 row_coverage=False, query_embedding=None,
                 scope_sources=None, theme_percentile=None, lam=None,
                 memory_floor=None, memory_hold=None, hold_ok=True,
                 query_mass=None):
        """Compress the accumulated corpus for `query`, reusing the persisted
        trie + cross-turn coverage.

        `theme_percentile` and `lam` override the session's own values for
        THIS call only: a lower percentile admits more keywords as themes
        (more branches for the budget to spread across), a lower `lam`
        makes a filling branch lose value faster (fewer sentences per
        branch). Neither touches the persisted config. None keeps the
        session's values exactly. Every result reports the values used
        as `theme_percentile_used` and `lam_used`.

        `query_mass` (opt-in) is how much the query weighs against all the
        themes together, for this call. The names that stand nearly
        everywhere are left out of such a query, see plain_query(). None
        keeps the session's own value, an even split, and the query as it
        is. Stats report `query_mass_used`.

        Returns {context, stats, selected_sent_idx, n_total_sentences, n_turns}.
        When `query` is empty, selection is document-coverage only (no query
        nodes). Coverage from this turn is merged into the persisted state.

        `coverage_half_life` (in compress calls, i.e. chat turns) enables
        Ebbinghaus-style forgetting of the persisted coverage before it seeds
        selection: a theme's accumulated suppression halves every
        `coverage_half_life` turns it goes unselected, so topics the
        conversation left behind resurface gradually instead of staying
        discounted forever. Entries decayed below COVERAGE_DECAY_FLOOR are
        dropped, which bounds the decaying part of the dict (exempt
        attachment branches and orphaned keys are outside that bound —
        see `coverage_gc` and `coverage_max_keys`). Attachment branches (§file:)
        are exempt unless `coverage_decay_docs` is set — decaying them makes
        selection oscillate back to a document's head themes instead of
        progressively covering the file. Default None keeps the original
        accumulate-forever behavior exactly.

        Topic-shift damping (`shift_damping`): drift detection always runs
        on query turns (surfaced in stats as drift_cos/drift_ema/topic_shift
        so the margin can be tuned before trusting it); when a shift is
        detected AND `shift_damping` is set, the STALE part of the coverage
        seed handed to CELF is scaled by that factor FOR THIS TURN ONLY —
        keys incremented within the last SHIFT_FRESH_WINDOW compress calls
        keep their counts, so the topic being pivoted away from stays
        suppressed while a long-quiet topic's discount is lifted — and the
        query-mass ratio is multiplied by `shift_query_boost`. The persisted
        coverage is then reconstructed increments-only: the scaled seed
        never reaches disk. Relief is per shift turn: the damped turn's own
        selections re-stamp the returned topic fresh, so its second turn is
        carried by the query channels and the verbatim tail, not by a
        lifted discount. Default None keeps selection and persisted
        coverage bit-identical to the flag-off behavior.

        `max_words` (opt-in): absolute ceiling on the selection word
        budget. The budget is normally a fraction of the ever-growing
        corpus, so the memory block grows without bound; a positive
        `max_words` clamps it (word_budget = min(fraction, max_words)) so
        the block stops growing once the corpus outruns the cap. Stats
        report word_budget and word_budget_capped. Default None reproduces
        today's selection exactly.

        `memory_floor` (opt-in, words): the least a call reads. The
        budget is a fraction of the living corpus, and a fraction of a
        young session is a few lines; a positive `memory_floor` raises
        the budget to that many words, or to everything the call may
        select from when that is less. `max_words` still clamps the
        result. Stats report `word_budget_raised`. Default None
        reproduces today's selection exactly.

        `memory_hold` (opt-in, words): the most a call reads when its
        rows hold nothing for the query. The budget is a fraction of
        the corpus whether or not any of it bears on the query; a
        positive `memory_hold` cuts the budget to that many words when
        the three rows closest to the query average under
        EVIDENCE_TOP3 and under EVIDENCE_MATCH of the query's term
        information is found in the rows the call may select from (see
        `evidence`). It is judged only where those rows hold
        HOLD_MIN_WORDS or more, never for a query that names nothing,
        and it never cuts under `memory_floor`. `hold_ok=False` keeps
        the cut off for a call the caller knows is about the memory
        itself. Stats report `word_budget_held`, and `evidence_top3`
        and `evidence_match` on a call that was judged. Default None
        reproduces today's selection exactly.

        `stable_keys` (opt-in): freezes the session's keyword order so
        cross-turn coverage keys survive trie rebuilds. New theme keywords
        append to the tail of a persisted global order and paths are built
        with that order, so existing path prefixes (the coverage keys)
        never re-key when document frequencies move. Default False keeps
        the per-turn df ordering exactly.

        `defer_commit` (opt-in): when true, nothing of this turn is
        committed inside the call — coverage, the freshness stamps, the
        drift EMA, the compress counter and, under stable_keys, the frozen
        keyword order and sticky theme set stay untouched — and the
        returned dict carries a one-shot `commit` callable that applies
        and persists the turn (`commit(save=False)` only marks the state
        dirty, for callers that own the save). Never calling it discards
        the turn's accumulation, as if the compress never ran; a second
        call is a no-op. The empty-session early exit returns
        `commit: None`. Stats always describe the planned commit.
        Default False commits inside the call exactly as before.

        `exclude_sent_idx` (opt-in): row indices removed from selection
        CANDIDACY for this call, meant for sentences the model is already
        reading verbatim in the chat tail. Exclusion narrows what can be
        picked and nothing else: the theme profile, the trie ordering and
        every piece of coverage bookkeeping (the stable-keys reconcile,
        orphan GC, the hard cap and the orphan diagnostics) still see the
        full living corpus, so an excluded row's accumulated discount is
        carried, never collected, and its themes cannot be stamped by a
        turn that could not select them. An exclusion that would empty
        the candidate set is ignored outright — the caller asked to avoid
        duplication, not to blank memory (and an empty selection under
        `stable_keys` would reconcile the whole coverage dict away).
        Stats report `excluded_sent`, the candidacy rows actually
        removed. Default None reproduces today's selection exactly.

        `query_embedding` (opt-in): the query's vector, already
        computed by the caller, used in place of the encoder call this
        method would otherwise make for a non-empty query. A caller
        that scores the branches with branch_scores() and then selects
        pays the encoder once. Default None encodes the query here,
        exactly as before.

        `scope_sources` (opt-in): the branches this call may select
        from, as a set of source names with None standing for the
        conversation. Rows outside it leave CANDIDACY the way tail rows
        do, and their node keys join the same commit universe, so the
        profile, the trie ordering and every piece of coverage
        bookkeeping still see the full living corpus. The budget's base
        becomes the living words inside the scope, so the fraction is
        taken of what may be read, floored at SCOPE_FLOOR_WORDS or the
        whole scope when it is shorter, and never above the budget the
        same call would have had without a scope. A scope that would
        empty the candidate set is ignored like an emptying exclusion. Stats
        report `scope_branches`, `scope_words` (the living words in
        scope, None when no scope applied) and `scope_excluded`.
        Default None reproduces today's selection exactly.

        `query_identifiers` (opt-in): also hand the lexical query
        channel the query's identifier-shaped tokens — dates, versions,
        numbers, code-like names — which the alpha-gated keyword
        extractor drops. The sentence index already keeps such tokens,
        so the widening only adds query terms; sentences, themes and
        coverage are untouched. Stats report `query_identifiers`, the
        terms added this turn. Default False leaves the query keywords
        exactly as before.

        `episode_gap` (opt-in, hours): derive an episode id per
        conversation row — a wall-clock ingest gap over `episode_gap`
        hours opens a new episode — and root each episode under its own
        `§ep:` branch exactly as attachments are rooted under `§file:`,
        so branch discounting spreads the budget across time and
        coverage keys gain epoch context. Attachment rows keep their
        file branches. With fewer than two episodes (sessions without
        timestamps included) nothing is injected and the turn is
        bit-identical to off. Episode keys are never decay-exempt.
        Stats report `episodes`, the episodes detected. Default None
        changes nothing.

        `assistant_weight` (opt-in, strictly between 0 and 1): weight
        the theme profile by author. An assistant or worker row
        contributes this fraction of a count to each of its keywords'
        document frequency (user and document rows a full count), so
        themes and node weights stop being majority-authored by model
        prose. Selection-side only — nothing persisted changes and the
        stored keyword weights are untouched. Stats report
        `down_weighted_rows`. Default None profiles exactly as before.

        `row_coverage` (opt-in): key the cross-turn coverage by ROW
        instead of by node prefix. Each selected row's count is
        persisted against its immutable row index and re-projected onto
        the current trie every turn (a node's seed is the sum of the
        counts of the rows whose current path runs through it — exactly
        the accounting CELF itself performs), so the "already shown"
        discount follows a row through df churn instead of dying with a
        re-keyed prefix. Orphans are impossible by construction, decay
        applies to row counts (attachment rows exempt unless
        `coverage_decay_docs`), damping scales stale ROWS for the turn
        only, and commits are increments-only. The node-keyed dict is
        left untouched while this is on, so switching back resumes it;
        `stable_keys` reconcile, `coverage_gc` and `coverage_max_keys`
        have nothing to do in row mode. Stats report `coverage_rows`.
        Default False keeps the node-keyed path exactly.
        """
        budget_pct = self.config["budget_pct_default"] if budget_pct is None else budget_pct
        if self.n_alive == 0:
            out = {"context": "", "stats": {}, "selected_sent_idx": [],
                   "n_total_sentences": self.n_sentences,
                   "n_turns": self.n_turns}
            if defer_commit:
                out["commit"] = None
            return out
        self.restore_vectors(tokenizer, model, device)

        # Decay BEFORE seeding; compress() runs once per chat turn, so one
        # multiplicative step per call is per-turn decay (no last-touched
        # bookkeeping). The decayed dict stays LOCAL until the commit after
        # selection: the REPL survives a mid-compress Ctrl-C/error and would
        # otherwise persist an extra decay step for a turn that never
        # selected anything.
        seed = self.coverage
        row_mode = bool(row_coverage)
        row_base = None
        if row_mode:
            # The node dict goes dormant: an empty seed makes the decay
            # block below a no-op and keeps the commit machinery from
            # touching it. Row counts decay HERE, symmetrically, and the
            # decayed dict stays local until the commit after selection.
            seed = {}
            row_base = self.row_shown
            if coverage_half_life and coverage_half_life > 0 and row_base:
                factor = 0.5 ** (1.0 / coverage_half_life)
                kept_rows = {}
                for r, v in row_base.items():
                    if not coverage_decay_docs and self.sources[r]:
                        kept_rows[r] = v
                        continue
                    v *= factor
                    if v >= COVERAGE_DECAY_FLOOR:
                        kept_rows[r] = v
                row_base = kept_rows
        if coverage_half_life and coverage_half_life > 0 and seed:
            factor = 0.5 ** (1.0 / coverage_half_life)
            kept = {}
            for k, v in seed.items():
                if not coverage_decay_docs and any(
                        t.startswith(FILE_TOKEN_PREFIX) for t in k):
                    kept[k] = v                   # doc branches exempt
                    continue
                v *= factor
                if v >= COVERAGE_DECAY_FLOOR:
                    kept[k] = v
            seed = kept

        sent_data = self._sent_data()
        role_w = (assistant_weight
                  if assistant_weight and 0 < assistant_weight < 1
                  else None)
        n_down_weighted = 0
        if role_w is not None:
            n_down_weighted = sum(
                1 for sd in sent_data
                if self.roles[sd["sent_idx"]] in DOWN_WEIGHT_ROLES)
        if theme_percentile is not None and not (
                0.0 <= theme_percentile < 1.0):
            raise ValueError(f"theme_percentile must be in [0, 1), got "
                             f"{theme_percentile}")
        if lam is not None and not (0.0 < lam < 1.0):
            raise ValueError(f"lam must be in (0, 1), got {lam}")
        own = self.config["theme_percentile"]
        if theme_percentile is None:
            theme_percentile = own
        if lam is None:
            lam = self.config["lam"]
        kw_df, theme_keywords = self._profile(sent_data, per_source_themes,
                                              role_weight=role_w,
                                              theme_percentile=theme_percentile)

        # Sticky theme membership (stable_keys only): a keyword that
        # already earned a place in the tree keeps it while its remembered
        # counts are alive, so branches cannot vanish from under their
        # discounts when the percentile cutoff moves. Bounded by coverage
        # mass: once the decay floor GCs a keyword's last key, it stops
        # being sticky. Runs BEFORE the file-token injection, which
        # re-copies theme_keywords.
        n_sticky = 0
        new_theme_admitted = None
        if stable_keys:
            alive = set().union(*self.coverage) if self.coverage else set()
            sticky = {k for k in self.theme_admitted
                      if k in alive and k not in theme_keywords}
            n_sticky = len(sticky)
            theme_keywords = set(theme_keywords) | sticky
            # applied at commit. A wider cutoff counts for its own turn only
            if theme_percentile >= own:
                new_theme_admitted = set(theme_keywords)

        # Per-file branches: inject each attachment's synthetic root keyword
        # AFTER theme profiling (so the percentile threshold sees only real
        # keywords) with df just above the real maximum — high enough that
        # SF-ordering roots every one of the file's paths at its token, low
        # enough that real node weights (df/max_df) barely shift.
        attached = sorted({s for s in self.sources if s})
        if attached:
            kw_df = dict(kw_df)
            top_df = max(kw_df.values(), default=1) + 1
            theme_keywords = set(theme_keywords)
            for s in attached:
                kw_df[file_token(s)] = top_df
                theme_keywords.add(file_token(s))
            for sd in sent_data:
                src = self.sources[sd["sent_idx"]]
                if src:
                    kw = dict(sd["keyword_weights"])
                    kw[file_token(src)] = max(kw.values(), default=1.0)
                    sd["keyword_weights"] = kw

        # Per-episode branches: same mechanism as §file:, on the
        # conversation rows (attachments keep their file branch); skipped
        # entirely when fewer than two episodes exist.
        n_episodes = 0
        if episode_gap:
            ep_ids = assign_episodes(self.timestamps, self.sources,
                                     episode_gap)
            eps = {e for e in ep_ids if e is not None}
            n_episodes = len(eps)
            if n_episodes >= 2:
                kw_df = dict(kw_df)
                top_df = max(kw_df.values(), default=1) + 1
                theme_keywords = set(theme_keywords)
                for e in sorted(eps):
                    kw_df[ep_token(e)] = top_df
                    theme_keywords.add(ep_token(e))
                for sd in sent_data:
                    e = ep_ids[sd["sent_idx"]]
                    if e is not None:
                        kw = dict(sd["keyword_weights"])
                        kw[ep_token(e)] = max(kw.values(), default=1.0)
                        sd["keyword_weights"] = kw

        full_sent_data = sent_data      # pre-exclusion view, for row_coverage
        kw_rank = None
        new_kw_order = None
        if stable_keys:
            fresh_kws = sorted(set(theme_keywords) - set(self.kw_order),
                               key=lambda k: (-kw_df.get(k, 0), k))
            new_kw_order = self.kw_order + fresh_kws   # applied at commit
            kw_rank = {kw: r for r, kw in enumerate(new_kw_order)}

        def node_keys_of(rows):
            # The rows' own node keys, unioned into the commit universe
            # below: a coverage key whose only carriers cannot be
            # selected this turn is temporarily unselectable, not
            # orphaned, and must survive the stable-keys reconcile, the
            # GC and the cap's victim ordering. Path prefixes are
            # per-record under the shared keyword ordering, so this
            # union equals the full corpus's keys.
            rpaths, _, _, rnode_kw = build_trie_paths(
                [set(sd["keyword_weights"]) & set(theme_keywords)
                 for sd in rows],
                kw_df, theme_keywords, kw_rank=kw_rank)
            keys = set()
            for pid in rpaths:
                acc = []
                for v in pid:
                    acc.append(rnode_kw[v])
                    keys.add(frozenset(acc))
            return keys

        # Scope: the branches this call may select from, applied before
        # tail exclusion so each keeps its own count. Rows outside the
        # scope leave candidacy exactly as tail rows do, and the budget's
        # base becomes the words that stayed.
        n_scope_excluded = 0
        n_scope_branches = None
        scope_words = None
        excluded_node_keys = None
        if scope_sources is not None:
            allowed = set(scope_sources)
            n_scope_branches = len(allowed)
            kept = [sd for sd in sent_data
                    if self.sources[sd["sent_idx"]] in allowed]
            if kept:
                scope_words = sum(sd["n_words"] for sd in kept)
            if kept and len(kept) < len(sent_data):
                outside = [sd for sd in sent_data
                           if self.sources[sd["sent_idx"]] not in allowed]
                n_scope_excluded = len(outside)
                sent_data = kept
                excluded_node_keys = node_keys_of(outside)

        # Tail exclusion: drop the caller's rows from CANDIDACY only. The
        # profile above and the bookkeeping below keep seeing the full
        # living corpus, so the trie shape and the coverage keys stay
        # exactly what the flag-off turn would build — an excluded row
        # simply cannot be selected while the model already reads it.
        n_excluded = 0
        if exclude_sent_idx:
            # normalize first: the two scans below would consume a one-shot
            # iterable, and set membership keeps them O(1) either way
            exclude_sent_idx = set(exclude_sent_idx)
            kept = [sd for sd in sent_data
                    if sd["sent_idx"] not in exclude_sent_idx]
            if kept and len(kept) < len(sent_data):
                excluded = [sd for sd in sent_data
                            if sd["sent_idx"] in exclude_sent_idx]
                n_excluded = len(excluded)
                sent_data = kept
                tail_keys = node_keys_of(excluded)
                excluded_node_keys = (tail_keys if excluded_node_keys is None
                                      else excluded_node_keys | tail_keys)

        orig_words = self.live_words
        word_budget = int(orig_words * budget_pct)
        if scope_words is not None:
            word_budget = min(max(int(scope_words * budget_pct),
                                  min(scope_words, SCOPE_FLOOR_WORDS)),
                              word_budget)
        word_budget_capped = False
        if max_words is not None and int(max_words) > 0:
            word_budget_capped = word_budget > int(max_words)
            word_budget = min(word_budget, int(max_words))
        word_budget_raised = False
        if memory_floor is not None and int(memory_floor) > 0:
            reach = min(sum(sd["n_words"] for sd in sent_data),
                        int(memory_floor))
            if max_words is not None and int(max_words) > 0:
                reach = min(reach, int(max_words))
            if word_budget < reach:
                word_budget, word_budget_raised = reach, True

        query = (query or "").strip()
        if query and query_mass is not None:
            query = self.plain_query(query)
        q_kws = q_pns = q_emb = None
        n_query_identifiers = 0
        if query:
            q_kws = extract_query_keywords(query)
            if query_identifiers:
                q_ids = extract_query_identifiers(query)
                n_query_identifiers = len(q_ids)
                q_kws |= q_ids
            q_pns = extract_proper_nouns_in_query(query)
            q_emb = (query_embedding if query_embedding is not None
                     else embed_query(query, tokenizer, model, device))

        word_budget_held, ev = False, None
        if memory_hold is not None and int(memory_hold) > 0 and (
                q_emb is not None):
            hold = int(memory_hold)
            if memory_floor is not None:
                hold = max(hold, int(memory_floor))
            if hold < word_budget and sum(
                    sd["n_words"] for sd in sent_data) >= HOLD_MIN_WORDS:
                ev = self.evidence([sd["sent_idx"] for sd in sent_data],
                                   q_emb, q_kws, q_pns)
                if (hold_ok and ev["terms"] and ev["top3"] is not None
                        and ev["top3"] < EVIDENCE_TOP3
                        and ev["match"] < EVIDENCE_MATCH):
                    word_budget, word_budget_held = hold, True

        # Topic-shift detection: query cosine vs the mean of recent
        # conversation embeddings (attachments excluded — a stable document
        # must not anchor the "what we were just talking about" baseline),
        # compared against the session's own EMA. Like the decay above, the
        # EMA update is computed here but committed only after selection, so
        # an interrupted turn perturbs neither coverage nor the baseline.
        drift_cos, drift_baseline, shifted = None, self.drift_ema, False
        if q_emb is not None:
            conv_idx = [i for i in range(self.n_sentences)
                        if self.alive[i] and self.sources[i] is None]
            if len(conv_idx) >= DRIFT_MIN_SENTENCES:
                recent = self.embeddings[conv_idx[-DRIFT_WINDOW:]]
                drift_cos = float(np.dot(recent.mean(axis=0), q_emb))
                if drift_baseline is not None:
                    shifted = drift_cos < drift_baseline - shift_margin

        # On a shift turn (and only behind the opt-in), hand CELF a seed
        # with STALE suppression scaled down and boost the query channels,
        # for this turn only: a pivot back to an old topic must not find
        # precisely that topic the most-discounted content in the trie.
        # Fresh keys (incremented within SHIFT_FRESH_WINDOW compress calls)
        # keep their counts — the topic being pivoted away from must stay
        # suppressed, or it wins the freed budget right back.
        seed_passed = seed
        query_mass_ratio = (self.config["query_mass_ratio"]
                            if query_mass is None else float(query_mass))
        damped = bool(shifted and shift_damping)
        n_damped_keys = 0
        if row_mode:
            # Project the decayed row counts onto THIS turn's trie: a
            # node's seed is the sum over rows whose current path runs
            # through it, so the discount follows each row through churn.
            # Full living corpus on purpose — a tail-excluded row's
            # accumulated discount must keep discounting. Damping scales
            # STALE ROWS for this turn only; the commit below is
            # increments-only by construction, so nothing projected or
            # damped is ever persisted.
            fresh_after = self._n_compress - SHIFT_FRESH_WINDOW
            seed_passed = {}
            if row_base:
                rpaths, _, _, rnode_kw = build_trie_paths(
                    [set(sd["keyword_weights"]) & set(theme_keywords)
                     for sd in full_sent_data],
                    kw_df, theme_keywords, kw_rank=kw_rank)
                for sd, pid in zip(full_sent_data, rpaths):
                    v = row_base.get(sd["sent_idx"])
                    if not v:
                        continue
                    if damped:
                        stamp = self.row_turn.get(sd["sent_idx"])
                        if stamp is None or stamp < fresh_after:
                            v *= shift_damping
                            n_damped_keys += 1
                    acc = []
                    for node in pid:
                        acc.append(rnode_kw[node])
                        k = frozenset(acc)
                        seed_passed[k] = seed_passed.get(k, 0.0) + v
            if damped:
                query_mass_ratio *= shift_query_boost
        elif damped:
            fresh_after = self._n_compress - SHIFT_FRESH_WINDOW
            seed_passed = {}
            for k, v in seed.items():
                # A missing stamp reads STALE: only pre-feature resumes lack
                # stamps (every key this code persists was stamped when it
                # was incremented), and coverage of unknown age must damp.
                # A numeric default would classify those keys fresh exactly
                # while fresh_after < 0 — the first shifts after a resume.
                stamp = self.coverage_turn.get(k)
                if stamp is not None and stamp >= fresh_after:
                    seed_passed[k] = v
                else:
                    seed_passed[k] = v * shift_damping
                    n_damped_keys += 1
            query_mass_ratio *= shift_query_boost

        selected, stats, cov = coverage_select(
            sent_data, dict(kw_df), theme_keywords, word_budget,
            query_keywords=q_kws, query_embedding=q_emb, query_proper_nouns=q_pns,
            lam=lam, query_mass_ratio=query_mass_ratio,
            token_fn=self._lex_tokens,
            seed_coverage=seed_passed, return_coverage=True,
            kw_rank=kw_rank)

        universe = cov.get("node_keys") or set()
        if excluded_node_keys:
            universe = universe | excluded_node_keys
        new_row_shown = new_row_turn = None
        if row_mode:
            # Increments-only by construction: the decayed row counts plus
            # one per row actually shown, exactly the accounting CELF runs
            # per node. The projected (and possibly damped) seed never
            # persists, and the node dict is carried through untouched.
            new_row_shown = dict(row_base) if row_base else {}
            for sr in selected:
                new_row_shown[sr.sent_idx] = (
                    new_row_shown.get(sr.sent_idx, 0.0) + 1.0)
            new_row_turn = {r: t for r, t in self.row_turn.items()
                            if r in new_row_shown}
            for sr in selected:
                new_row_turn[sr.sent_idx] = self._n_compress
            new_coverage = self.coverage
            new_coverage_turn = self.coverage_turn
            new_drift_ema = None
            if drift_cos is not None:
                new_drift_ema = (drift_cos if drift_baseline is None
                                 else DRIFT_EMA_ALPHA * drift_cos
                                 + (1.0 - DRIFT_EMA_ALPHA) * drift_baseline)
            commit_diag = {"orphans_dropped": 0, "persisted_orphans": 0,
                           "orphan_doc_keys": 0,
                           "persisted_orphan_mass": 0.0,
                           "gc_dropped": 0, "cap_dropped": 0}
        else:
            (new_coverage, new_coverage_turn, new_drift_ema,
             commit_diag) = self._plan_commit(
                 cov, seed, seed_passed, damped, drift_cos, drift_baseline,
                 stable_keys, coverage_gc, coverage_max_keys,
                 node_universe=universe)
        commit_cb = None
        if defer_commit:
            committed = []

            def commit_cb(save=True):
                # one-shot: a second call must not re-tick the counter
                if committed:
                    return
                committed.append(True)
                self._apply_commit(new_coverage, new_coverage_turn,
                                   new_drift_ema, drift_cos,
                                   new_theme_admitted, new_kw_order,
                                   save=save,
                                   new_row_shown=new_row_shown,
                                   new_row_turn=new_row_turn)
        else:
            self._apply_commit(new_coverage, new_coverage_turn,
                               new_drift_ema, drift_cos,
                               new_theme_admitted, new_kw_order,
                               new_row_shown=new_row_shown,
                               new_row_turn=new_row_turn)

        stats["coverage_keys"] = len(new_coverage)
        stats["coverage_half_life"] = coverage_half_life
        stats["drift_cos"] = drift_cos
        stats["drift_ema"] = drift_baseline
        stats["topic_shift"] = shifted
        stats["shift_damped"] = damped
        stats["shift_damped_keys"] = n_damped_keys
        stats["theme_scope"] = "source" if per_source_themes else "global"
        stats["theme_sources"] = self._profile_diag["sources"]
        stats["theme_keywords_conv"] = self._profile_diag["keywords_conv"]
        stats["theme_keywords_sticky"] = n_sticky
        stats["word_budget"] = word_budget
        stats["word_budget_capped"] = word_budget_capped
        stats["word_budget_raised"] = word_budget_raised
        stats["word_budget_held"] = word_budget_held
        stats["evidence_top3"] = ev["top3"] if ev else None
        stats["evidence_match"] = ev["match"] if ev else None
        stats["excluded_sent"] = n_excluded
        stats["scope_branches"] = n_scope_branches
        stats["scope_words"] = scope_words
        stats["scope_excluded"] = n_scope_excluded
        stats["theme_percentile_used"] = theme_percentile
        stats["lam_used"] = lam
        stats["query_mass_used"] = query_mass_ratio
        stats["query_identifiers"] = n_query_identifiers
        stats["episodes"] = n_episodes
        stats["down_weighted_rows"] = n_down_weighted
        seed_matched = sum(1 for k in seed_passed if k in universe)
        stats["coverage_seed_keys"] = len(seed_passed)
        stats["coverage_seed_matched"] = seed_matched
        stats["coverage_orphan_keys"] = len(seed_passed) - seed_matched
        stats["coverage_orphan_mass"] = round(
            sum(v for k, v in seed_passed.items() if k not in universe), 4)
        stats["coverage_orphans_dropped"] = commit_diag["orphans_dropped"]
        stats["coverage_persisted_live"] = (len(new_coverage)
                                            - commit_diag["persisted_orphans"])
        stats["coverage_persisted_orphans"] = commit_diag["persisted_orphans"]
        stats["coverage_orphan_doc_keys"] = commit_diag["orphan_doc_keys"]
        stats["coverage_persisted_orphan_mass"] = round(
            commit_diag["persisted_orphan_mass"], 4)
        stats["coverage_gc_dropped"] = commit_diag["gc_dropped"]
        stats["coverage_capped_dropped"] = commit_diag["cap_dropped"]
        stats["coverage_rows"] = (len(new_row_shown) if row_mode else None)

        sel_idx = [sr.sent_idx for sr in selected]
        context = delimiter.join(sr.text for sr in selected)
        out = {"context": context, "stats": stats, "selected_sent_idx": sel_idx,
               "n_total_sentences": self.n_sentences, "n_turns": self.n_turns}
        if defer_commit:
            out["commit"] = commit_cb
        return out

    # ── persistence ───────────────────────────────────────────────────────
    def _p(self, name):
        return self.cache_dir / name

    def _atomic_write(self, path, write_fn, flush=False):
        tmp = path.with_suffix(path.suffix + ".tmp")
        write_fn(tmp)
        if flush:
            with suppress(OSError), open(tmp, "rb+") as fh:
                os.fsync(fh.fileno())
        os.replace(tmp, path)

    @contextmanager
    def _locked(self):
        """One program at a time at the files. Best effort: a folder that
        cannot be locked, or one whose holder was stopped, is used anyway."""
        fd = None
        try:
            fd = os.open(self.cache_dir, os.O_RDONLY)
            until = time.monotonic() + LOCK_WAIT_S
            while fcntl is not None and time.monotonic() < until:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(0.02)
        except OSError:
            pass
        try:
            yield
        finally:
            if fd is not None:
                os.close(fd)

    def _stamp(self):
        """Which write the files are at, None when there is none."""
        try:
            st = self._p("state.pkl").stat()
        except OSError:
            return None
        return st.st_mtime_ns, st.st_size, st.st_ino

    def _on_disk(self):
        """This session as its files hold it now."""
        other = copy.copy(self)
        other.config = dict(self.config)
        other._blank()
        other._loaded = other.load()
        return other

    def _in_common(self, other):
        """How many rows both begin with, 0 once one of them was wiped."""
        rows = zip(zip(self.texts, self.timestamps),
                   zip(other.texts, other.timestamps))
        return next((i for i, (mine, theirs) in enumerate(rows)
                     if mine != theirs),
                    min(self.n_sentences, other.n_sentences))

    def _joined(self):
        """The session on disk with the rows added here since `_synced`
        put after its own, and with what both have shown so far."""
        try:
            whole = self._on_disk()
        except RefusedState:
            # a file nobody can read any more is written over
            self._disk = self._stamp()
            return self
        n, turn = self._synced
        same = self._in_common(whole)
        # what either side took out of memory stays out
        whole.mask_rows([i for i in range(min(n, same)) if not self.alive[i]])
        if same:
            if self._n_compress > whole._n_compress:
                whole.drift_ema = self.drift_ema
            have = set(whole.kw_order)
            whole.kw_order += [k for k in self.kw_order if k not in have]
            whole.theme_admitted |= self.theme_admitted
            whole._n_compress = max(whole._n_compress, self._n_compress)
            for name in ("coverage", "coverage_turn", "row_shown", "row_turn"):
                shown = getattr(whole, name)
                for key, value in getattr(self, name).items():
                    # a row added here gets another number below
                    if not (name.startswith("row_") and key >= n):
                        shown[key] = max(value, shown.get(key, value))
        there = set(whole.texts)
        # an attachment goes by the name it has there, and holds there what
        # it holds here. The longer names were made for want of the shorter
        seen, names = {None: whole._seen_hashes}, {}
        for mine, path in sorted(self.paths.items(),
                                 key=lambda named: len(named[0])):
            new = mine in self._attached
            if not new and (not same or mine in whole.paths):
                continue
            held, theirs = self._rows_of(mine), mine
            if path and (new or held):
                theirs = whole.name_file(
                    mine, path, " ".join(self.texts[i] for i in held.values()))
            if new:
                names[mine] = theirs
                whole._attach(theirs, path,
                              [i for h, i in whole._rows_of(theirs).items()
                               if h not in held])
            elif path or not whole._rows_of(theirs):
                whole.paths.setdefault(theirs, path)
        sources = [names.get(s, s) for s in self.sources]
        for s in {*sources[n:], *names.values()} - {None}:
            seen[s] = whole._rows_of(s)
        before = whole.n_sentences
        new = [i for i in range(self.n_sentences)
               if (i >= n or self.alive[i] and self.sources[i] in names)
               and (i in self._renewed or self._norm_hash(self.texts[i])
                    not in seen[sources[i]])
               and (self.alive[i] or self.texts[i] not in there)]
        again = self._renewed.intersection(new)
        said_at = whole._said_at() if again else {}
        for i in again:
            for row in said_at.get(self._said(i), []):
                whole._retire(row)
        for name in ROW_LISTS:
            getattr(whole, name).extend(getattr(self, name)[i] for i in new)
        if new:
            whole.sources[-len(new):] = [sources[i] for i in new]
            later = whole._next_turn_index - turn
            whole.turns[-len(new):] = [max(self.turns[i], turn) + later
                                       for i in new]
            rows = self.embeddings[new]
            if whole.embeddings is None:
                whole.embeddings = np.zeros((before, self.dim), rows.dtype)
            whole.embeddings = np.vstack([whole.embeddings, rows])
            whole.dim = self.dim
        whole._seen_hashes.update(self._norm_hash(self.texts[i])
                                  for i in new if self.alive[i])
        for mine, theirs in names.items():
            rows = whole._rows_of(theirs)
            whole.places.update((rows[h], self.places[i])
                                for h, i in self._rows_of(mine).items()
                                if i in self.places and h in rows)
        whole._next_sentence_index += len(new)
        whole._next_turn_index += self._next_turn_index - turn
        return whole

    def refresh(self, save=True):
        """Read the session again when another program saved it since the
        last look, and say whether one did. For a moment when nothing else
        is using the trie: rows not saved yet are saved first, which gives
        them their final place. With `save` off nothing is written."""
        if self._stamp() == self._disk:
            return False
        try:
            disk = self._on_disk()
        except RefusedState:
            self.dirty = True       # held here only, until the next save
            return False
        kept = self._in_common(disk)
        mine = self.texts[kept:self._synced[0]]
        if save and kept and not set(disk.texts).issuperset(mine):
            # a program that knows of no other one saved over these rows
            self._synced = kept, self.turns[kept]
        if save and (self.dirty or self.n_sentences > self._synced[0]):
            try:
                self.save()
            except OSError:
                return False
            disk = self._on_disk()
        self.__dict__.update(disk.__dict__)
        return True

    def save(self):
        """Write the session. Rows another program saved meanwhile keep
        their place and the new ones here go after them, which this trie
        itself only sees at the next `refresh`."""
        self.dirty = True           # until the files hold it
        self.make_folder()          # somebody may have deleted it
        whole = self
        while True:
            with self._locked():
                if self._stamp() == whole._disk:
                    whole._write()
                    break
            whole = self._joined()
        if whole is not self:
            self._disk = False      # no write is the one held here
        self._synced = self.n_sentences, self._next_turn_index
        self._renewed, self._attached = set(), set()
        self.dirty = False

    def _write(self):
        self.config["dim"] = self.dim
        self.config["n_sentences"] = self.n_sentences
        self.config["n_alive"] = self.n_alive
        self.config["n_turns"] = self.n_turns
        # state.pkl last on purpose, as it holds all that cannot be made
        # again: a crash before it leaves the save before this one, with
        # orphan matrix rows load() can drop.
        if self.embeddings is not None:
            # np.save appends ".npy" to a path arg; write via a handle so the
            # atomic ".tmp" name is preserved.
            def _save_npy(p):
                with open(p, "wb") as fh:
                    np.save(fh, self.embeddings)
            self._atomic_write(self._p("embeddings.npy"), _save_npy)

        # a switch given as a numpy number makes the counts numpy numbers,
        # which the file would name a function for
        def plain(counts):
            return {k: float(v) for k, v in counts.items()}
        state = {
            "texts": self.texts, "roles": self.roles, "turns": self.turns,
            "sources": self.sources, "origins": self.origins,
            "paths": self.paths, "places": self.places,
            "timestamps": self.timestamps,
            "n_words": self.n_words, "keyword_weights": self.keyword_weights,
            "alive": self.alive,
            "coverage": plain(self.coverage),
            "seen_hashes": self._seen_hashes,
            "drift_ema": self.drift_ema,
            "coverage_turn": self.coverage_turn,
            "row_shown": plain(self.row_shown),
            "row_turn": self.row_turn,
            "n_compress": self._n_compress,
            "n_near_dups": self.n_near_dups,
            "kw_order": self.kw_order,
            "theme_admitted": self.theme_admitted,
            "next_sentence_index": self._next_sentence_index,
            "next_turn_index": self._next_turn_index,
        }
        self._atomic_write(self._p("config.json"),
                           lambda p: p.write_text(json.dumps(self.config, indent=2)))
        self._atomic_write(self._p("state.pkl"),
                           lambda p: p.write_bytes(pickle.dumps(state)),
                           flush=True)
        self._disk = self._stamp()

    def load(self):
        with self._locked():
            return self._load()

    def _read_state(self):
        """What state.pkl holds. Nothing can stand in for it, so one that
        cannot be used is refused, in a line that names the file."""
        sp = self._p("state.pkl")
        data = sp.read_bytes()
        try:
            state = PlainUnpickler(io.BytesIO(data)).load()
            for part, kind in SAVED.items():
                if not isinstance(state[part], kind):
                    raise TypeError(f"{part!r} is not a {kind.__name__}")
            return state
        except RefusedState as exc:
            why = exc
        except Exception as exc:
            why = f"it is damaged ({type(exc).__name__}: {exc})"
        raise RefusedState(f"{sp} was not loaded, because {why}")

    def _read_config(self):
        """What config.json holds, nothing when it is lost or damaged: this
        process's own values stand in for it."""
        try:
            cfg = json.loads(self._p("config.json").read_text())
        except (FileNotFoundError, ValueError):
            return {}
        return cfg if isinstance(cfg, dict) else {}

    def _read_vectors(self):
        """The vectors on disk, None when they are lost or damaged."""
        try:
            rows = np.load(self._p("embeddings.npy"))
            if rows.ndim == 2:
                return rows
        except Exception:
            pass
        return None

    def _load(self):
        disk = self._stamp()
        if not self._p("state.pkl").exists():
            return False
        cfg = self._read_config()
        # consistency guard (mirrors GroupStore's dim/model check)
        model_name = cfg.get("model_name", self.config["model_name"])
        if model_name != self.config["model_name"]:
            raise ValueError(
                f"Cache model {model_name!r} != requested "
                f"{self.config['model_name']!r}. Clear {self.cache_dir} to switch models.")
        state = self._read_state()
        self.texts = state["texts"]; self.roles = state["roles"]
        self.turns = state["turns"]; self.n_words = state["n_words"]
        # sessions saved before per-file branches existed have no sources,
        # and those saved before ingest time was recorded have no timestamps
        self.sources = state.get("sources", [None] * len(self.texts))
        self.paths = state.get("paths", {})
        self.places = state.get("places", {})
        self.timestamps = state.get("timestamps", [None] * len(self.texts))
        # sessions saved before delegated answers could be remembered have
        # no origins, and every row of them was this session's own doing
        self.origins = state.get("origins", [None] * len(self.texts))
        # sessions saved before bounded eviction carry no mask: all alive
        self.alive = state.get("alive", [True] * len(self.texts))
        self.keyword_weights = state["keyword_weights"]
        self.coverage = state["coverage"]; self._seen_hashes = state["seen_hashes"]
        # sessions saved before topic-shift detection have no drift baseline
        # and no freshness clock (every key then counts as stale, which is
        # the right reading for coverage of unknown age)
        self.drift_ema = state.get("drift_ema")
        self.coverage_turn = state.get("coverage_turn", {})
        # sessions saved before row-keyed coverage carry no row counts
        self.row_shown = state.get("row_shown", {})
        self.row_turn = state.get("row_turn", {})
        self._n_compress = state.get("n_compress", 0)
        # sessions saved before the near-dup gate have no counter
        self.n_near_dups = state.get("n_near_dups", 0)
        # sessions saved before stable coverage keys have no frozen order
        self.kw_order = state.get("kw_order", [])
        self.theme_admitted = state.get("theme_admitted", set())
        self._next_sentence_index = state["next_sentence_index"]
        self._next_turn_index = state["next_turn_index"]
        self.dim = cfg.get("dim")
        # the saved settings win over the ones of this process
        for k in ("theme_percentile", "lam", "query_mass_ratio",
                  "max_keywords_ratio", "budget_pct_default", "max_sentences"):
            if k in cfg:
                self.config[k] = cfg[k]
        self.embeddings = self._read_vectors()
        if self.embeddings is not None:
            self.dim = self.embeddings.shape[1]
        self.config["dim"] = self.dim
        self.dirty = not cfg
        self.load_repair = self._reconcile_after_load()
        # A whole new corpus arrived: drop what the old one derived rather
        # than derive into it, and do it AFTER the repair above, which can
        # shorten the rows. A stale token entry would be unreachable
        # rather than wrong, but it would also never be freed.
        self._lex = {}
        self._kw_df = self._kw_df_rows = None
        self._disk = disk
        self._synced = self.n_sentences, self._next_turn_index
        return True

    def _reconcile_after_load(self):
        """Make the sentences and their vectors agree (the same safety net
        KVTrace runs for tokens.npy vs events.jsonl). The save set is
        per-file atomic with no cross-file barrier, so a crash between two
        writes leaves a matrix of another length; unrepaired, every later
        sentence scores against another sentence's vector for the rest of
        the session's life. state.pkl is the authority: a vector without a
        sentence goes, and a sentence without a vector gets an all-zero one
        until `restore_vectors` has the encoder. Healthy sessions return
        None with nothing mutated. Turn ids never rewind: a repair may
        leave a gap, same as the all-near-dups path."""
        sizes = [len(getattr(self, name)) for name in ROW_LISTS]
        n, rows = min(sizes), self.embeddings
        n_rows = 0 if rows is None else len(rows)
        dropped = self.texts[n:]
        if max(sizes) > n:
            for name in ROW_LISTS:
                setattr(self, name, getattr(self, name)[:n])
            self.row_shown = {r: v for r, v in self.row_shown.items()
                              if r < n}
            self.row_turn = {r: t for r, t in self.row_turn.items()
                             if r < n}
            self.places = {r: p for r, p in self.places.items() if r < n}
            for t in dropped:
                self._seen_hashes.discard(self._norm_hash(t))
        if max(sizes) > n or n_rows > n:
            self._next_sentence_index = n
            self.dirty = True
        if n_rows > n:
            self.embeddings = rows[:n]
        elif n_rows < n and self.dim:
            blank = np.zeros((n - n_rows, self.dim), np.float32)
            self.embeddings = (blank if rows is None
                               else np.vstack([rows, blank]))
        self._lost = (list(range(n)) if self.embeddings is None else
                      np.flatnonzero(~self.embeddings.any(axis=1)).tolist())
        if n_rows == max(sizes) == n and not self._lost:
            return None
        repair = {"kept": n, "orphan_rows": max(0, n_rows - n),
                  "dropped_sentences": max(sizes) - n,
                  "lost_vectors": len(self._lost)}
        self._log_load_repair(dict(repair, dropped_texts=dropped)
                              if dropped else repair)
        return repair

    def restore_vectors(self, tokenizer, model, device="cpu"):
        """Compute the vectors again that were lost with their file, from
        the sentences they belong to. Returns how many there were."""
        n = len(self._lost)
        if n:
            texts = [as_encoded(self.texts[i]) for i in self._lost]
            vectors = np.asarray(
                get_bge_sentence_embeddings(texts, tokenizer, model, device),
                dtype=np.float32)
            if n == self.n_sentences:
                self.embeddings, self.dim = vectors, int(vectors.shape[1])
            else:
                self.embeddings[self._lost] = vectors
            self._lost = []
            self.dirty = True
        return n

    def _log_load_repair(self, record):
        # Append-only diagnostic, one JSON line per repair, carrying the
        # dropped sentence texts so external damage never destroys
        # transcript text with no trace. Best-effort: a logging failure
        # must never block opening the session.
        if self.read_only:
            return
        try:
            with open(self._p("load_repairs.jsonl"), "a",
                      encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            pass
