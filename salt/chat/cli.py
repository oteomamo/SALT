# -*- coding: utf-8 -*-
"""saltChat: interactive multi-turn chat backed by SALT's persistent trie.

The session keeps three things for its whole lifetime: the BGE encoder, the
chat LLM, and one ``SessionTrie`` in process RAM (autosaved to
``salt/chat/sessions/<conversation-id>/``). The last ``--tail`` exchanges ride
along verbatim, and every turn the trie compresses what they no longer hold
(and any ``/doc`` ingested files) into a query-biased memory block under the
token budget. Both sides of each exchange then grow the trie, so older
material keeps flowing through the compressed block instead of falling out of
a context window.

Usage:
    saltChat --add Qwen/Qwen2.5-0.5B-Instruct
    saltChat --model qwen2.5-0.5b-instruct
    saltChat --model qwen2.5-0.5b-instruct --conversation-id demo1 --doc notes.txt

Inside the REPL, ``/help`` lists the slash commands (``/model`` switches
among registered models without touching the session).
"""

import argparse
import dataclasses
import gc
import json
import math
import os
import re
import shlex
import shutil
import signal
import string
import sys
import threading
import time
import weakref
from collections import Counter, namedtuple
from datetime import datetime
from itertools import chain, groupby
from pathlib import Path

import torch

from salt.agents import (ledger, orchestrator, policy, protocol, provision,
                         route, route_rules, rules, thinking, trace)
from salt.agents import snapshot as snapshot_module
from salt.agents.snapshot import snapshot
from salt.agents.delegate import (DelegationRequest, build_context,
                                  call_overrides, close_quietly,
                                  count_tokens, delegate)
from salt.agents.roster import (SCHEMA_CAPABLE, UNPROBED, RosterError,
                                check_placement, entry_cards,
                                gpu_free_fractions, load_roster)
from salt.agents.personas import (CHAT_WORKER, PersonaError, bind,
                                  load_personas, sample_dir)
from salt.agents.worker import (BUSY, ChatHandle, DEAD, PersonaHandle,
                                WorkerError, WorkerHandle, capability_line,
                                check_records, has_starter,
                                is_connection_error, schema_smoke)
from salt.chat.folder import (BGE_MODEL, SESSIONS_DIR, fresh_conversation_id,
                              parse_memory_cap, valid_session_id)
from salt.chat.ingest import IngestWorker, failure_note, left_behind
from salt.chat.kvtrace import KVTrace, torn_line
from salt.chat.pdfio import (FILE_SUFFIXES, ExtractionError, keep_rule,
                             read_document, split_document_sentences)
from salt.chat.registry import (RegistryError, broken_entries, list_models,
                                missing_weights, register_model,
                                remove_model, resolve_model)
from salt.chat.runner import TEMPLATE_KEY, make_runner, render_prompt
from salt.chat import scope as scope_module
from salt.chat import summary as summary_module
from salt.chat import gate as gate_module
from salt.chat import hold as hold_module
from salt.chat import when as when_module
from salt.chat import scoring
from salt.chat import support
from salt.chat.serve import (check_gpus, default_gpu_mem_util,
                             parse_gpu_list)
from salt.chat.asked import (LONG_WORDS, TEXT_SHARE, asked_part, dated_part,
                             search_part)
from salt.chat.shortturn import acknowledgement_only, fuse_with_question
from salt.engine.chat_text import as_stored, count_words, keep_chat_unit
from salt.engine.compressor import load_bge, spare_the_cpu
from salt.engine.session_trie import (BRANCH_KEYS, HOLD_MIN_WORDS,
                                      VALID_ROLES, SessionTrie,
                                      extract_query_identifiers)
from salt.engine.trie_core import (embed_query, extract_proper_nouns_in_query,
                                   extract_query_keywords)

FILES_DIR = Path(__file__).resolve().parents[1] / "files"

# seam: system-prompt wording is a later tuning knob
SYSTEM_PROMPT = "You are a helpful assistant."

# --memory-cap auto: the ceiling the block never exceeds, tokens held
# back for the reply framing, and the floor that keeps the block from
# collapsing when the window is tight. The tokens-per-word seed is
# refined per session by an EMA of the real measured ratio, so the cap
# self-corrects for the active tokenizer.
MEMORY_CAP_AUTO_TOKENS = 4096
MEMORY_CAP_RESERVE = 256
MEMORY_CAP_FLOOR_WORDS = 64
MEMORY_FLOOR_WORDS = 400
QUERY_MASS = 16.0
TOKENS_PER_WORD_SEED = 1.6
TPW_EMA_ALPHA = 0.3
MEMORY_BLOCK = (
    "SALT memory — compressed excerpts auto-selected for this message "
    "(partial, not full text; each section keeps original order):"
    "\n---\n{body}\n---")
# The first line of the body. The block is the one part of a prompt that is
# new every turn, so what day it is belongs here and nowhere else.
BLOCK_DATE = "Today is {today}."
BLOCK_TIME = "Only messages of this time were searched: {label}."
BLOCK_TIME_FIRST = ("Messages of this time were searched first: {label}. "
                    "Others are the closest from outside it.")
# Conversation section headers. The reading guide in instructions.md says
# in words what each part of a header means and never quotes one, since a
# small model shown a header writes one itself. The unlabeled form is what
# --no-turn-labels restores, byte for byte.
CONVERSATION_LABEL = "[from the earlier conversation]"
CONVERSATION_LABEL_TURN = "[from the earlier conversation — turn {turn}, {role}]"
CONVERSATION_LABEL_AGE = (
    "[from the earlier conversation — turn {turn}, {role}, {age}]")
# Delegated work gets a header of its own rather than a speaker slot in
# the conversation's: the words are a worker model's, and the origin says
# which worker, since 'worker' alone would not.
WORKER_LABEL = "[from delegated work — turn {turn}, {origin}]"
WORKER_LABEL_AGE = "[from delegated work — turn {turn}, {origin}, {age}]"
CONVERSATION_MAP_LABEL = "[map of the conversation so far]"
CONVERSATION_MAP_LABEL_RECENT = (
    "[map of the conversation — most recent {n} of {total} turns]")

# The universal instruction block that teaches the chat model how to read
# SALT's context (memory sections, attachment inventory, citing rules).
# Kept as an editable file so the wording can be tuned without code changes;
# re-read every turn, so edits apply live to a running session.
INSTRUCTIONS_PATH = Path(__file__).resolve().parent / "instructions.md"
FALLBACK_INSTRUCTIONS = (
    "Some user messages begin with a passage that SALT, the memory of this "
    "chat, picked from earlier turns and attached files. It is a selection, "
    "not full text, and only SALT writes it, never you. Name the file you "
    "draw on, and if the passage does not cover a question about a file or "
    "an earlier turn, say so rather than inventing content.")


def load_instructions():
    # ValueError covers UnicodeDecodeError from a re-saved non-UTF-8 file;
    # a broken instructions file must never take down the chat turn
    try:
        text = INSTRUCTIONS_PATH.read_text(encoding="utf-8").strip()
        return text or FALLBACK_INSTRUCTIONS
    except (OSError, ValueError):
        return FALLBACK_INSTRUCTIONS

HELP = """\
salt@              list attachable files staged in salt/files/
salt@<file>        attach via SALT (.pdf/.html/.txt/.md): whole text ingested
                   under its own trie branch; compressed into the prompt per turn
attach@<file>      attach IN FULL: the whole text rides in every prompt,
                   uncompressed (the full-context counterpart of salt@)
/help              show this help
/model             list registered models (* = active)
/model <name>      switch chat model (unloads current, loads new; session kept)
/add <hf_id or folder> [alias]  register a model of HuggingFace, which is
                   downloaded, or one from a folder
/roster [probe]    list the worker models --roster names and the roles
                   --personas loaded (probe contacts each worker and
                   reports what it is serving)
/roster probe --deep NAME  ask one worker whether it will answer in a
                   given shape, and remember the answer
/worker            show each worker's connection, calls and mean latency
/worker probe <name>  reconnect one worker and report what it is serving
/worker start <name>  launch a spawn entry's server and wait for it
                   (start --all does every spawn entry in the roster)
/worker stop <name>  stop a server this session started, or one an
                   earlier run of it left up
/offload <task>    hand one task to a worker with this conversation's
                   memory as its context (/offload @NAME <task> picks one)
/offload! @NAME    put the last delegated task to another worker too
@NAME <question>   let that worker answer this turn instead of the chat
                   model, with the turn kept as any other
/agent <task>      answer this turn by planning it out first: the chat model
                   splits the task, workers take the pieces, it writes the reply
/doc <path>        ingest a PDF, web page or text file into the trie (role=doc)
/budget <pct>      set memory token budget (0.3 or 30 for 30%)
/scope             which attached files a turn searches: /scope auto lets
                   the rule choose, /scope off searches every file, and
                   /scope <file>[,<file>] names them until the next /scope
/summary           whether a turn that asks for a summary selects as one:
                   /summary auto reads the wording, /summary off never
                   does, /summary next marks the next turn by hand
/when              which time a turn searches: /when auto reads a day,
                   month, year or span off the question, /when off
                   searches every row, /when <time> pins a window
/gate              whether a turn searches memory at all: /gate auto asks
                   the chat model first and skips the search on a request
                   it can answer alone, /gate off always searches
/mcp               the MCP servers of --mcp, their tools and the tokens
                   they add to a turn (* runs without a question): /mcp off
                   answers without tools, /mcp on offers them again, and
                   /mcp restart NAME reads the entry of one server again and
                   starts it anew
/stats             session, attachments, compression, and GPU memory stats
/new [id]          start (or resume) another conversation
/clear             wipe and restart the current conversation
/exit              leave (also Ctrl-D, or Ctrl-C twice)"""

# what TAB offers: every command HELP lists, so the two cannot drift
COMMANDS = ["/help", "/model", "/add", "/roster", "/worker", "/offload",
            "/offload!", "/agent", "/doc", "/budget", "/scope", "/summary",
            "/when", "/gate", "/mcp", "/stats", "/new",
            "/clear", "/exit"]
# the ones whose text is a task, which may run over several lines
TASK_COMMANDS = ("/agent", "/offload")
# and the ones that take no text, so a pasted line such as "/clear the
# cache first" is not one of them
BARE_COMMANDS = ("/help", "/stats", "/clear", "/exit", "/quit", "/q")


def cuda_index(device):
    """The card a torch device string names, or None when it names no
    card. Bare 'cuda' is card 0, the one torch picks."""
    if not isinstance(device, str) or not device.startswith("cuda"):
        return None
    if device == "cuda":
        return 0
    try:
        return int(device.split(":", 1)[1])
    except (IndexError, ValueError):
        return None


def resolve_gpu_devices(gpus, device, bge_device, gpu_mem_util):
    """Turn a parsed --gpu list into concrete placements. The chat model
    anchors on the first card and the BGE encoder on the last, and PCI bus
    order is pinned for the WHOLE process (returned as the fourth value) so
    an index names the card nvidia-smi calls N - the same numbering the vllm
    worker and saltServe use, so the parent-side BGE and the model never
    disagree on which physical card an index means. Explicit --device /
    --bge-device / --gpu-mem-util win. The caller must export the returned
    CUDA_DEVICE_ORDER before any CUDA init (None = leave it unset)."""
    if device is None:
        device = f"cuda:{gpus[0]}" if gpus else "cuda"
    if bge_device is None and gpus:
        bge_device = f"cuda:{gpus[-1]}"
    if gpu_mem_util is None:
        gpu_mem_util = default_gpu_mem_util(gpus, single=0.85)
    order = "PCI_BUS_ID" if gpus else None
    return device, bge_device, gpu_mem_util, order


def backend_opts(args):
    """Per-backend knobs the shared CLI surface funnels to make_runner."""
    if args.backend == "vllm":
        return {"gpu_memory_utilization": args.gpu_mem_util,
                "max_model_len": args.max_model_len,
                "gpus": parse_gpu_list(args.gpu),
                "trust_remote_code": args.trust_remote_code}
    if args.backend == "vllm-serve":
        return {"server_url": args.server_url,
                "trust_remote_code": args.trust_remote_code}
    # hf: a --gpu list shards the model across the cards (device_map),
    # capped per card by the same utilization
    return {"gpus": parse_gpu_list(args.gpu),
            "gpu_memory_utilization": args.gpu_mem_util,
            "trust_remote_code": args.trust_remote_code}


def resume_delegations(session_dir):
    """What this session has already delegated: the id its next one takes
    and the totals /stats reports. A session that has never delegated
    starts at 0 with nothing to report, and one that has picks both up
    where the ledger left them."""
    found = ledger.read(session_dir)
    for note in found.warnings:
        print(note)
    return found.last_id, ledger.summarize(found.records)


def resume_rounds(session_dir):
    """What this session has already planned out, as /stats reports it."""
    found = trace.read(session_dir)
    for note in found.warnings:
        print(note)
    return trace.summarize(found.rounds)


def resume_workers(state):
    """Take stock of what an earlier run of this session left behind.

    Nothing is restarted here on purpose. A worker is a server holding a
    GPU, and bringing one back is a decision worth making out loud with
    /worker start, or at launch with --workers-autostart. What resuming
    does owe you is the truth about the records on disk: which servers
    are still up, and which claims outlived the process that made them.
    """
    if state.roster is None:
        return
    live, archived = check_records(state.workers_dir())
    for rec in archived:
        print(f"worker {rec['name']!r} from an earlier run is gone "
              f"(pid {rec.get('pid')}), so its record was archived.")
    # /new comes through here too, with this run's own workers up
    mine = {h.process.pid for h in state.worker_handles() if h.process}
    startable = [e.name for e in state.roster.entries if not e.attach]
    for rec in live:
        name = rec["name"]
        if rec["pid"] in mine:
            continue
        whose, way = "an earlier run", f"/worker probe {name} to use it"
        if name not in startable:
            way = (f"this roster does not start it, so ending process "
                   f"{rec['pid']} is up to you")
        elif has_starter(rec):
            whose = "another saltChat"
        else:
            way += f", /worker stop {name} to stop it"
        print(f"worker {name!r} from {whose} is still up on "
              f"{rec.get('url')} - {way}.")


class ChatState:
    """Everything a live session pins: models on GPU, trie in RAM."""

    def __init__(self, args, bge_tok, bge_model, runner, trie, roster=None,
                 personas=None):
        self.device = args.device
        self.bge_device = args.bge_device or args.device
        self.backend = args.backend
        self.backend_opts = backend_opts(args)
        self.max_new_tokens = args.max_new_tokens
        # which physical cards this session already occupies, so a worker
        # can be placed around them. Under vllm-serve the chat model lives
        # in a server of its own and this process holds only the encoder,
        # so it claims no card here.
        chat_cards = [int(c) for c in (parse_gpu_list(args.gpu) or ())]
        if not chat_cards:
            chat_cards = [i for i in (cuda_index(self.device),)
                          if i is not None]
        self.chat_gpus = [] if args.backend == "vllm-serve" else chat_cards
        self.chat_mem_util = args.gpu_mem_util
        self.bge_gpu = cuda_index(self.bge_device)
        self.bge_tok = bge_tok
        self.bge_model = bge_model
        self.runner = runner
        self.trie = trie
        # None = the agent layer is absent for this session, everywhere
        self.roster = roster
        # name -> Persona, already bound against the roster. Loading any
        # is also what makes `chat` resolve to the session's own model
        self.personas = dict(personas or {})
        # name -> WorkerHandle, built on first use and the session's only
        # record of what each worker is doing. A handle costs nothing until
        # it opens a client, so an unused roster entry stays unopened
        self.workers = {}
        # delegation ids are per session and monotonic, so a result can be
        # named ("#3 came back") and the ledger can be resumed by its max
        self.delegation_seq, self.delegation_stats = resume_delegations(
            self.trie.cache_dir)
        # delegations that have run since the last recorded turn, emptied
        # into that turn's kvtrace entry: /offload happens between turns,
        # so the next turn is the first place they can be attributed
        self.pending_delegations = []
        # the last task handed over, so it can be put to another worker
        # without typing it twice
        self.last_task = None
        # the last agent turn this session took, whole, and the one the
        # turn being recorded now belongs to
        self.last_round = None
        self.pending_round = None
        # the turn count when the last round landed, so a route rule can
        # ask how long it has been rather than only what it cost. A
        # signal about a round stops moving the moment routing turns
        # rounds off, and this one keeps moving
        self.last_round_turn = None
        # who decides whether a turn is planned at all, and what the
        # last such decision was. Nobody, until something says
        self.last_route = None
        self.pending_route = None
        # who decides how a turn selects. Nobody, until something says
        # otherwise: the default is not asked and changes nothing
        self.switch_policy = build_switch_policy(args).bind(self)
        self.route_policy = build_route_policy(args).bind(self)
        self.last_overrides = {}
        self.last_audit = ()
        self.agent_stats = resume_rounds(self.trie.cache_dir)
        self.offload_ingest = args.offload_ingest
        self.offload_ingest_cap = args.offload_ingest_cap
        self.agent_keep_think = args.agent_keep_think
        self.agent_rounds = args.agent_rounds
        self.agent_think = args.agent_think
        self.agent_mode = args.agent
        self.log_signals = args.log_signals
        self.agent_quiet = args.agent_quiet
        self.agent_max_delegations = args.agent_max_delegations
        self.agent_max_wall = args.agent_max_wall
        self.offload_context_cap = args.offload_context_cap
        self.offload_timeout = args.offload_timeout
        self.offload_budget_pct = args.offload_budget_pct
        self.budget = args.budget_pct
        self.memory_cap = parse_memory_cap(args.memory_cap)
        self.memory_floor = args.memory_floor
        self.memory_hold = args.memory_hold
        self.query_mass = args.query_mass
        self.branch_stats = args.branch_stats
        self.scope_mode = self.scope_launch_mode = args.scope
        self.scope_names = None
        self.scope_margin = args.scope_margin
        self.scope_peak_margin = args.scope_peak_margin
        self.summary_mode = self.summary_launch_mode = args.summary
        self.summary_themes = args.summary_themes
        self.summary_lam = args.summary_lam
        self.summary_next = False
        self.when_mode = self.when_launch_mode = args.when
        self.when_pinned = None
        self.gate_mode = self.gate_launch_mode = args.gate
        self.gate_warned = set()
        self.tokens_per_word = TOKENS_PER_WORD_SEED
        # coverage-decay, shift-damping + near-dup knobs live here and
        # travel as per-call kwargs to compress()/add_turn(): SessionTrie
        # .load() overwrites config values from the persisted config.json,
        # so trie config can't carry launch flags
        self.coverage_half_life = args.coverage_half_life
        self.coverage_decay_docs = args.coverage_decay_docs
        self.shift_damping = args.shift_damping
        self.shift_margin = args.shift_margin
        self.shift_query_boost = args.shift_query_boost
        self.per_source_themes = args.per_source_themes
        self.query_identifiers = args.query_identifiers
        self.episode_gap = args.episode_gap
        self.assistant_weight = args.assistant_weight
        self.row_coverage = args.row_coverage
        self.stable_coverage_keys = args.stable_coverage_keys
        self.coverage_gc = args.coverage_gc
        self.coverage_max_keys = args.coverage_max_keys
        self.dedup_cos = args.dedup_cos
        self.max_sentences = args.max_sentences
        self.short_turns = args.short_turns
        self.turn_labels = not args.no_turn_labels
        self.conversation_map = args.conversation_map
        self.tail_exclude = not args.no_tail_exclude
        self.sync_ingest = args.sync_ingest
        # tail policy: grow append-only to tail_max exchanges, then compact
        # to tail_min in ONE stroke. A rolling window (deque) would drop the
        # oldest exchange every turn and break the prompt prefix each time;
        # block compaction keeps the prefix byte-stable between compactions,
        # which is what future KV-cache reuse (vLLM APC) needs.
        self.tail = []
        self.tail_min = args.tail
        self.tail_max = 2 * args.tail
        self.last_stats = None
        self.last_branch_scores = None
        self.last_scope = None
        self.last_summary = None
        self.last_when = None
        self.last_gate = None
        self.last_hold = None
        self.last_reply_raw = None
        # how the last reply ended: 'stop', 'length' at its token limit,
        # 'interrupted', or None when nothing said
        self.last_end = None
        self.think_opened = weakref.WeakKeyDictionary()
        self.scope_stats = scope_module.census()
        self.summary_stats = summary_module.census()
        self.when_stats = when_module.census()
        self.gate_stats = gate_module.census()
        self.hold_stats = hold_module.census()
        self._fixed_tokens_cache = None
        # the tools of --mcp, None in a session without them, and the calls
        # of the turn now being recorded
        self.tools = None
        self.pending_tools = None
        self.full_attachments = {}      # name -> whole text (attach@)
        self.load_full_attachments()
        self.load_tail()
        self.kvtrace = KVTrace(self.trie.cache_dir,
                               self.trie.conversation_id)
        # drained at every dispatch: no reader sees ingest in flight
        self.ingest = IngestWorker(
            journal_path=self.trie.cache_dir / "ingest_failures.jsonl",
            synchronous=args.sync_ingest)
        resume_workers(self)

    def worker(self, name):
        """The handle a name resolves to, built on first use: a persona
        (riding its worker's handle, or the chat model's), the chat
        model itself where personas have made it a worker, or a roster
        entry. Personas are the opt-in for the chat model: with none
        loaded, every name means what it always meant."""
        if name in self.workers:
            return self.workers[name]
        personas = getattr(self, "personas", None) or {}
        if personas and name == CHAT_WORKER:
            handle = ChatHandle(self)
        elif name in personas:
            handle = PersonaHandle(personas[name],
                                   self.worker(personas[name].worker))
        elif self.roster is None:
            raise RosterError("No roster loaded - start saltChat with "
                              "--roster FILE.")
        else:
            handle = WorkerHandle(
                self.roster.get(name),
                trust_remote_code=self.backend_opts["trust_remote_code"])
        self.workers[name] = handle
        return handle

    def worker_handles(self):
        """Every roster entry's handle, in file order."""
        if self.roster is None:
            return []
        return [self.worker(e.name) for e in self.roster.entries]

    def workers_dir(self):
        """Where a spawned worker's log and pid record live. Per session,
        beside the trie, so two sessions never overwrite each other's."""
        return self.trie.cache_dir / "workers"

    def running_workers(self, skip=None):
        """(name, cards, gpu_mem_util) for every worker this session has
        up, which is what a new one has to be placed around."""
        out = []
        for h in self.worker_handles():
            if h is skip or h.process is None or h.process.poll() is not None:
                continue
            out.append((h.name, entry_cards(h.entry),
                        (h.entry.spawn or {}).get("gpu_mem_util")))
        return out

    def compact_tail(self):
        """Cut the tail back to tail_min exchanges once it exceeds tail_max.
        Compaction only bounds the verbatim window: sentences entered the
        trie the moment they were spoken (with --short-turns keep that
        includes terse user turns), though an utterance repeated verbatim
        is stored once per session by the cross-turn dedupe."""
        if len(self.tail) > 2 * self.tail_max:
            del self.tail[: len(self.tail) - 2 * self.tail_min]

    def load_tail(self):
        self.tail = []
        try:
            tail = json.loads((self.trie.cache_dir / "tail.json").read_text())
        except (OSError, ValueError):
            return
        if not (isinstance(tail, list) and len(tail) % 2 == 0):
            return
        roles = ("user", "assistant")
        for i, m in enumerate(tail):
            if not (isinstance(m, dict) and m.get("role") == roles[i % 2]
                    and isinstance(m.get("content"), str)):
                return
        self.tail = tail
        self.compact_tail()

    def save_tail(self, tail=None):
        # mirrored to disk every turn so a resumed session renders the
        # same prompt bytes the server's cache already holds
        tmp = self.trie.cache_dir / "tail.json.tmp"
        tmp.write_text(json.dumps(self.tail if tail is None else tail))
        os.replace(tmp, self.trie.cache_dir / "tail.json")

    def new_trie(self, conversation_id, save_old=True):
        # save first: the ctor below loads this session's own state.pkl
        # when /new is given the same id. /clear passes save_old=False
        # (same id - saving would resurrect the wiped session).
        if save_old and self.trie.dirty:
            try:
                self.trie.save()
            except Exception as exc:
                raise RuntimeError(
                    f"could not save the current session "
                    f"{self.trie.conversation_id!r} before switching: "
                    f"{exc}") from exc
        # build both replacements before touching the live pair, so a
        # failed ctor leaves the current session fully usable
        trie = SessionTrie(conversation_id, cache_dir=SESSIONS_DIR,
                           model_name=BGE_MODEL,
                           budget_pct_default=self.budget)
        worker = IngestWorker(
            journal_path=trie.cache_dir / "ingest_failures.jsonl",
            synchronous=self.sync_ingest)
        self.ingest.close()
        self.trie = trie
        self.ingest = worker
        self.tokens_per_word = TOKENS_PER_WORD_SEED
        self.last_stats = None
        self.last_branch_scores = None
        self.last_scope = None
        self.last_summary = None
        self.last_reply_raw = None
        self.scope_stats = scope_module.census()
        self.scope_mode, self.scope_names = self.scope_launch_mode, None
        self.summary_stats = summary_module.census()
        self.summary_mode, self.summary_next = self.summary_launch_mode, False
        self.last_when = None
        self.last_in_view = False
        self.when_stats = when_module.census()
        self.when_mode, self.when_pinned = self.when_launch_mode, None
        self.last_gate = None
        self.gate_stats = gate_module.census()
        self.gate_mode = self.gate_launch_mode
        self.last_hold = None
        self.hold_stats = hold_module.census()
        if self.tools is not None:
            self.tools.forget()
        self.pending_tools = None
        # ids and totals belong to the session, not to the process: a new
        # one starts from its own ledger or from nothing
        self.delegation_seq, self.delegation_stats = resume_delegations(
            self.trie.cache_dir)
        self.pending_delegations = []
        self.last_task = None
        self.last_round = self.pending_round = None
        self.last_round_turn = None
        self.last_route = None
        self.pending_route = None
        self.turn_switches = None
        self.agent_stats = resume_rounds(self.trie.cache_dir)
        resume_workers(self)
        self.load_full_attachments()
        self.load_tail()
        self.kvtrace = KVTrace(self.trie.cache_dir,
                               self.trie.conversation_id)
        return self.trie

    # ── attach@ full-context attachments (persisted per session) ─────────
    def attachments_dir(self):
        return self.trie.cache_dir / "attachments"

    def load_full_attachments(self):
        self.full_attachments = {}
        d = self.attachments_dir()
        if not d.is_dir():
            return
        files = {f.relative_to(d).as_posix()[:-4]: f
                 for f in d.rglob("*.txt")}
        # persisted attach order first: the system message must render the
        # same bytes across a restart or a warm server cache misses on it
        for name in self._attach_order():
            f = files.pop(name, None)
            if f is not None:
                self.full_attachments[name] = f.read_text(
                    encoding="utf-8", errors="replace")
        for name in sorted(files):
            self.full_attachments[name] = files[name].read_text(
                encoding="utf-8", errors="replace")

    def _attach_order(self):
        try:
            order = json.loads(
                (self.attachments_dir() / "order.json").read_text())
        except (OSError, ValueError):
            return []
        return [n for n in order if isinstance(n, str)]

    def save_full_attachment(self, name, text):
        # pypdf can emit lone surrogates from broken font CMaps; make the
        # text strictly encodable before it reaches disk or a prompt, and
        # only expose the attachment once the write has succeeded
        text = text.encode("utf-8", errors="replace").decode("utf-8")
        d = self.attachments_dir()
        f = d / (name + ".txt")
        d.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text, encoding="utf-8")
        self.full_attachments[name] = text
        # the live dict is the order the prompt renders, so it is the
        # order that must persist - order.json alone can lag it (sessions
        # that predate it, or a torn earlier write)
        tmp = d / "order.json.tmp"
        tmp.write_text(json.dumps(list(self.full_attachments)))
        os.replace(tmp, d / "order.json")

    def count_tokens(self, text):
        if self.runner is None:
            return None
        try:
            return len(self.runner.tokenizer(
                text, add_special_tokens=False).input_ids)
        except Exception:
            return None


def wipe_session(folder):
    """Delete a session's folder and return the files that would not
    go. A server that is still running keeps its record and its log,
    which are all that is known about it."""
    workers = folder / "workers"
    running, _ = check_records(workers)
    keep = {workers / f"{rec['name']}.{end}" for rec in running
            for end in ("json", "log")}
    if not keep:
        shutil.rmtree(folder, ignore_errors=True)
    else:
        for path in [*folder.iterdir(), *workers.iterdir()]:
            if path.is_dir() and path != workers:
                shutil.rmtree(path, ignore_errors=True)
            elif path.is_file() and path not in keep:
                try:
                    path.unlink()
                except OSError:
                    pass
    return [p for p in folder.rglob("*")
            if not p.is_dir() and p not in keep]


def drop_empty_session(folder):
    (folder / provision.ROSTER_FILENAME).unlink(missing_ok=True)
    try:
        folder.rmdir()
    except OSError:
        pass


def normalize_budget(val):
    """Accept 0.3 or 30 for 30%; None if out of range."""
    if val > 1:
        val /= 100.0
    return val if 0 < val <= 1 else None


def parse_memory_floor(val):
    """The least a turn reads, in words: None for 'off', MEMORY_FLOOR_WORDS
    for 'auto', else a whole number of words above zero."""
    v = str(val).strip().lower()
    if v == "off":
        return None
    if v == "auto":
        return MEMORY_FLOOR_WORDS
    n = int(v)
    if n <= 0:
        raise ValueError(f"not a number of words above 0: {val!r}")
    return n


def parse_query_mass(val):
    """How much the question weighs against all the themes together, None
    for 'off', the even split."""
    v = str(val).strip().lower()
    if v == "off":
        return None
    try:
        weight = float(v)
    except ValueError:
        weight = 0
    if not 0 < weight < math.inf:
        raise argparse.ArgumentTypeError(
            f"takes 'off' or a weight above 0, not {val!r}")
    return weight


def conversation_sections(trie, idxs, turn_labels=True, now=None):
    """The conversation excerpts, cut into one section per contiguous
    (turn, role, origin) run so the model can tell who said what and when
    instead of reading one anonymous block. Origin joins the key so two
    workers answering on the same turn cannot be merged under one name.
    Selection comes back ascending by
    sentence index and a message's sentences are appended together, so a
    run is exactly one speaker's turn, and higher turn numbers are later.
    A run whose role is unreadable (a session resumed from a build that
    stored something else) keeps the unlabeled header rather than
    inventing provenance. ``now`` is when the turn asks, this moment when
    it does not say."""
    if not turn_labels:
        return [CONVERSATION_LABEL + "\n"
                + " ".join(trie.texts[i] for i in idxs)]
    now = time.time() if now is None else now
    sections = []
    for (turn, role, origin), run in groupby(
            idxs, key=lambda i: (trie.turns[i], trie.roles[i],
                                 trie.origins[i])):
        run = list(run)
        # sessions from before ingest time was recorded carry no stamp, so
        # those labels simply drop the age instead of guessing one
        filed_at = trie.timestamps[run[0]]
        age = format_said(filed_at, now) if filed_at is not None else None
        if role == "worker" and origin and turn is not None:
            head = (WORKER_LABEL_AGE.format(turn=turn, origin=origin, age=age)
                    if age is not None
                    else WORKER_LABEL.format(turn=turn, origin=origin))
        elif role in VALID_ROLES and turn is not None:
            head = (CONVERSATION_LABEL_AGE.format(turn=turn, role=role,
                                                  age=age)
                    if age is not None
                    else CONVERSATION_LABEL_TURN.format(turn=turn, role=role))
        else:
            head = CONVERSATION_LABEL
        sections.append(head + "\n"
                        + " ".join(trie.texts[i] for i in run))
    return sections


def format_age(seconds):
    """How long ago, coarsely: a label only has to place a statement in
    time, not measure it. A clock that went backwards reads as 'just now'
    rather than as a negative age."""
    minutes = seconds / 60.0
    if minutes < 1:
        return "just now"
    if minutes < 60:
        return f"{int(minutes)}m ago"
    hours = minutes / 60.0
    if hours < 24:
        return f"{int(hours)}h ago"
    return f"{int(hours / 24)}d ago"


def format_day(moment):
    day = datetime.fromtimestamp(moment)
    return f"{day.day} {day:%B %Y}"


def format_said(filed_at, now):
    """When a row was said: how long ago, or on what date when that is
    not today, which the first line of the block names."""
    today = format_day(now)
    try:
        day = format_day(filed_at)
    except (OverflowError, OSError, ValueError):    # filed in milliseconds
        day = today
    return format_age(now - filed_at) if day == today else day


def block_opening(now, when=None):
    """The first line of a block: the day the turn asks on and, given the
    record of a time window that held rows out, the time it searched."""
    line = BLOCK_DATE.format(
        today=f"{datetime.fromtimestamp(now):%A} {format_day(now)}")
    if when is None:
        return line
    searched = BLOCK_TIME_FIRST if when["rows_near"] else BLOCK_TIME
    return f"{line} {searched.format(label=when['label'])}"


def map_speaker(role, origin):
    """Who a map line credits. A delegated turn carries the worker's name
    with it, because 'worker' alone leaves a session with several of them
    pointing at nobody in particular."""
    return f"{role}({origin})" if role == "worker" and origin else role


def conversation_map(trie, n_turns=20, char_cap=600, top_k=3):
    """A compact index of what was discussed when: one line per recent
    conversation turn, `t12 user: retrieval, decay, budget`. Returns those
    lines and how many turns could have produced one, so every caller can
    say plainly when the map shows only the recent part of a longer
    conversation instead of implying it covers everything. Built purely
    from the attention keywords already cached at ingest, so it costs no
    model pass. Attachments are left out - they are inventoried elsewhere
    and one file would otherwise flood the map. Rows a session cap has
    masked are left out too: the map points at material selection can
    still reach, and a line for a retired turn is a pointer to nothing.
    When the character cap bites the OLDEST lines go, since the recent
    end is what orients a reader.

    Cached weights are renormalized per sentence upstream (they sum to 1
    across the words of their own sentence), so a raw weight means "share
    of this sentence's attention" and shrinks as the sentence grows.
    Ranking a turn's sentences against each other therefore needs a
    rescale, or a short aside outranks the long sentence carrying the
    turn's actual topic. The sqrt factor is an empirical flattener rather
    than a derivation: measured over the stored sessions it cuts the
    short-sentence advantage from 5.2x to 1.4x, where the full word count
    overshoots to 2.4x the other way."""
    by_turn = {}
    for i in range(trie.n_sentences):
        if trie.sources[i] is not None or not trie.alive[i]:
            continue
        role, origin, kws = by_turn.setdefault(
            trie.turns[i], (trie.roles[i], trie.origins[i], {}))
        scale = math.sqrt(max(trie.n_words[i], 1))
        for word, weight in trie.keyword_weights[i].items():
            kws[word] = max(kws.get(word, 0.0), weight * scale)
    entries = []
    for turn in sorted(by_turn):
        role, origin, kws = by_turn[turn]
        top = sorted(kws, key=lambda w: (-kws[w], w))[:top_k]
        if top:
            entries.append(f"t{turn} {map_speaker(role, origin)}: "
                           f"{', '.join(top)}")
    lines = entries[-n_turns:]
    while lines and sum(len(l) + 1 for l in lines) > char_cap:
        lines.pop(0)
    return lines, len(entries)


def format_memory_block(trie, sel_idx, turn_labels=True, conv_map=False,
                        now=None, when=None):
    """The selected sentences as a labeled memory block: grouped by origin
    (attached files first, then conversation), each section headed with its
    source and per-file selected/total counts so the model knows both where
    an excerpt came from and how partial the selection is. Conversation
    excerpts additionally carry the turn and speaker they came from. The
    reading guide in instructions.md explains the labels.

    `conv_map` puts the conversation map before the sections: an index
    of what was discussed when, so the model can see a topic exists even
    on a turn none of its sentences were selected. It adds pointers only -
    selection is untouched, so the map is a signal and never a gate. The
    memory block is the only correct home for it, since it changes every
    turn and the system prompt has to stay a byte-stable KV prefix. ``now``
    is when the turn asks, which the first line names and the ages in the
    labels run up to. ``when`` is the record of a time window that held
    rows out, so the model can tell what was not searched."""
    if not sel_idx:
        return ""
    now = time.time() if now is None else now
    by_src = {}
    for i in sel_idx:
        by_src.setdefault(trie.sources[i], []).append(i)
    totals = Counter(s for s, alive in zip(trie.sources, trie.alive)
                     if s and alive)
    sections = [block_opening(now, when)]
    if conv_map:
        lines, total = conversation_map(trie)
        if lines:
            # the header states its own coverage: a map that silently drops
            # older turns would read as proof a topic never came up
            head = (CONVERSATION_MAP_LABEL if len(lines) == total
                    else CONVERSATION_MAP_LABEL_RECENT.format(
                        n=len(lines), total=total))
            sections.append(head + "\n" + "\n".join(lines))
    for src in sorted(k for k in by_src if k):
        idxs = sorted(by_src[src], key=trie.place)
        # explicit quotes, not !r: repr flips to double quotes on names with
        # apostrophes
        sections.append(f"[from attached file '{src}' — {len(idxs)} of "
                        f"{totals[src]} indexed sentences]\n"
                        + " ".join(trie.texts[i] for i in idxs))
    if None in by_src:
        sections.extend(conversation_sections(trie, by_src[None], turn_labels,
                                              now))
    return MEMORY_BLOCK.format(body="\n\n".join(sections))


def tail_resident_sent_idx(trie, tail):
    """Row indices whose text the model is already reading verbatim in
    the tail, for compress(exclude_sent_idx=...). Conversation rows only:
    an attached document is never excluded on coincidental overlap.
    Matching is normalized space-bounded substring: a stored sentence is
    a whitespace-normalized piece cut from its message at word
    boundaries, so the exact run reappears space-delimited in the
    normalized message, while the padding keeps a short sentence from
    matching inside a longer word ("yes" in "yesterday"). Where ingest
    altered the text this under-matches, which fails safe to selecting
    as before. Messages join on newline, which normalized text cannot
    contain, so a needle never matches across two messages."""
    if not tail:
        return set()
    said = [m.get("content") or "" for m in tail]
    # a bare "yes" is stored with the question it answers
    said += [fuse_with_question(text, before)
             for before, text in zip(said, said[1:])
             if acknowledgement_only(text)]
    hay = "\n".join(f" {' '.join(as_stored(text).lower().split())} "
                    for text in said)
    idx = set()
    for i in range(trie.n_sentences):
        if not trie.alive[i] or trie.sources[i] is not None:
            continue
        needle = " ".join(trie.texts[i].lower().split())
        if needle and f" {needle} " in hay:
            idx.add(i)
    return idx


def rows_left(trie, excl, sources):
    """Whether a turn that searches these sources, or every one at None,
    has a row to select once these are held out."""
    return any(trie.alive[i] and i not in excl
               and (sources is None or trie.sources[i] in sources)
               for i in range(trie.n_sentences))


def recent_is_all(state, line, asked_at, runner=None):
    """Whether the recent messages, once they hold every row, leave a
    memory block nothing to add. They do not when they are longer than
    the window of a model that reads them, since their start is cut off
    then, and not when some of them are outside of a time the question
    names, or from another day and that may matter to it, since only a
    label in a block says when a row was said."""
    room = [window_fit_tokens(state, line),
            window_fit_tokens(state, line, runner)]
    asked = dated_part(line)
    held, _ = when_module.decide(state.when_mode, asked, state.trie,
                                 anchor=asked_at, pinned=state.when_pinned)
    if state.turn_labels and when_module.names_day(asked):
        today = when_module.window(when_module.parse("today", asked_at))
        held = held or when_module.rows_outside(state.trie, *today[:2])[0]
    return not held and all(n is None or n > 0 for n in room)


def attachment_inventory(trie, full_attachments):
    """One system-prompt line per attached file, so the model knows a file
    exists even on turns when none of its sentences were selected."""
    entries = {}
    for src in trie.attached_sources:
        n = sum(a for a, s in zip(trie.alive, trie.sources) if s == src)
        if n:                           # some of its lines are not forgotten
            entries[src] = (f"indexed by SALT ({n} "
                            f"sentences); sentences from it appear in the "
                            f"passage before a question")
    for name in full_attachments:
        prev = entries.get(name)
        entries[name] = (prev + "; also provided in full below" if prev
                         else "provided in full below")
    if not entries:
        return ""
    return ("Files attached to this conversation:\n"
            + "\n".join(f"- '{n}': {d}" for n, d in sorted(entries.items())))


def attached_text(attachments):
    """The files given in full, the way every prompt carries them."""
    return "".join(f"\n\nAttached document '{name}' (full text):"
                   f"\n---\n{text}\n---"
                   for name, text in (attachments or {}).items())


def build_messages(memory_block, tail, user_msg, attachments=None,
                   inventory="", instructions=""):
    """Cache-shaped prompt: the system message carries only STABLE content
    (instructions, inventory, attach@ full texts), the verbatim tail follows
    append-only, and the per-turn SALT memory rides at the top of the newest
    user message. Everything ahead of the memory block is therefore a
    reusable prefix for KV caching; the volatile 20% selection and the
    question are the only per-turn prefill. The tail stores the clean user
    line, so injected memory never enters history."""
    system = SYSTEM_PROMPT
    if instructions:
        system += "\n\n" + instructions
    if inventory:
        system += "\n\n" + inventory
    system += attached_text(attachments)
    user = (memory_block + "\n\n" + user_msg) if memory_block else user_msg
    return ([{"role": "system", "content": system}]
            + list(tail)
            + [{"role": "user", "content": user}])


def print_models(active=None):
    models, broken = list_models(), broken_entries()
    if not models and not broken:
        print("  (none registered - add one with: saltChat --add <hf_id>)")
        return
    width = max(len(name) for name in [m["alias"] for m in models]
                + [name for name, _ in broken])
    for m in models:
        mark = "*" if m["alias"] == active else " "
        state = "ready" if m["downloaded"] else "missing weights"
        print(f" {mark} {m['alias']:<{width}}  {m['hf_id']}  "
              f"[{m.get('dtype', 'bfloat16')}, {state}]")
    for name, fault in broken:
        print(f"   {name:<{width}}  [config.json cannot be read: {fault}]")


def print_table(head, rows, notes=()):
    width = [max(len(r[i]) for r in (head,) + tuple(rows))
             for i in range(len(head))]

    def render(row):
        return "  ".join(f"{c:<{w}}" for c, w in zip(row, width)).rstrip()

    print(f"  {render(head)}")
    for row, note in zip(rows, notes or [""] * len(rows)):
        print(f"  {render(row)}")
        if note:
            print(f"      {note}")


def print_roster(roster, probes=None, personas=None):
    if roster is None and not personas:
        print("  (no roster loaded - start saltChat with --roster FILE, "
              "e.g. salt/agents/roster_sample.json, or --personas DIR)")
        return
    if roster is not None:
        probes = probes or {}
        print_table(
            ("NAME", "ROLE", "ALIAS", "MODE", "ENDPOINT", "STATE"),
            [(e.name, e.role, e.alias, "attach" if e.attach else "spawn",
              e.server_url if e.attach else f"port {e.spawn['port']}",
              probes.get(e.name, UNPROBED).state) for e in roster.entries],
            [probes.get(e.name, UNPROBED).note for e in roster.entries])
        print(f"  from {roster.path}")
    if personas:
        rows = [(p.name, p.role,
                 "the chat model" if p.rides_chat else p.worker)
                for p in personas.values()]
        print_table(("PERSONA", "ROLE", "RIDES"), rows,
                    [p.notes for p in personas.values()])


CAPS_FILE = "worker_caps.json"


def read_caps(state):
    """What this session has already learned about its workers."""
    try:
        found = json.loads((state.trie.cache_dir / CAPS_FILE).read_text(
            encoding="utf-8"))
        return found if isinstance(found, dict) else {}
    except (OSError, ValueError):
        return {}


def write_caps(state, name, record):
    """Remember one worker's capability beside the session. Best effort:
    a probe is cheap to repeat and losing the note must not end a
    session."""
    caps = read_caps(state)
    caps[name] = record
    try:
        (state.trie.cache_dir / CAPS_FILE).write_text(
            json.dumps(caps, indent=2), encoding="utf-8")
    except OSError as exc:
        print(f"  (the note could not be saved: {exc})")
    return caps


def server_behind(state, name):
    """The roster entry whose server answers under this name, None where
    the session's own chat model does."""
    base = orchestrator.underlying(state, name)
    personas = getattr(state, "personas", None)
    return None if personas and base == CHAT_WORKER else base


def without_server(state, args):
    """Whether the one name given is a persona or the chat model, which
    have no server of their own to probe, start or stop. Says so."""
    personas = getattr(state, "personas", None)
    if not personas or len(args) != 1 or (args[0] not in personas
                                          and args[0] != CHAT_WORKER):
        return False
    name, base = args[0], server_behind(state, args[0])
    if base is None:
        print(f"  {name}: answers from the session's own chat model, so there "
              f"is nothing here to probe, start or stop")
    else:
        print(f"  {name}: answers from worker {base!r}, so use that name here")
    return True


def deep_probe_command(state, rest):
    """`/roster probe --deep NAME` - what this worker can actually be
    asked to do, rather than what its version string implies."""
    if without_server(state, rest):
        return
    if state.roster is None:
        print_roster(None)
        return
    if len(rest) != 1:
        print("Usage: /roster probe --deep NAME   (one worker at a time, "
              "since this sends it real requests)")
        return
    try:
        handle = state.worker(rest[0])
    except RosterError as exc:
        print(exc)
        return
    print(f"Probing {handle.name} ({handle.entry.alias}) ...")
    handle.probe()
    if handle.state == DEAD:
        print(f"  {handle.name}: {handle.last_error}")
        return
    guided = handle.probe_capabilities()
    passes, total, notes = schema_smoke(handle)
    line = capability_line(guided, passes, total)
    print(f"  {handle.name}: {line} "
          f"({'accepts a schema' if guided in SCHEMA_CAPABLE else guided}, "
          f"{passes}/{total} shapes returned exactly)")
    for note in notes:
        print(f"      {note}")
    write_caps(state, handle.name,
               {"capability": line, "guided": guided, "passes": passes,
                "of": total, "alias": handle.entry.alias,
                "served_model": handle.probe_result.served_model,
                "at": time.time()})


def print_workers(handles):
    if not handles:
        print("  (no roster loaded - start saltChat with --roster FILE, "
              "e.g. salt/agents/roster_sample.json)")
        return
    head = ("NAME", "ROLE", "STATE", "CALLS", "MEAN", "ENDPOINT")
    rows = [(h.name, h.role, h.state, str(h.calls),
             f"{h.mean_latency:.1f}s" if h.calls else "-", h.endpoint)
            for h in handles]
    width = [max(len(r[i]) for r in (head,) + tuple(rows))
             for i in range(len(head))]

    def render(row):
        return "  ".join(f"{c:<{w}}" for c, w in zip(row, width)).rstrip()

    print(f"  {render(head)}")
    for handle, row in zip(handles, rows):
        print(f"  {render(row)}")
        if handle.note:
            print(f"      {handle.note}")


def start_worker(state, handle):
    """Spawn one worker and wait for its server to answer. Returns True
    when it is up. Every failure is printed, never raised: one worker
    refusing to start must not end the session."""
    if handle.entry.attach:
        print(f"  {handle.name}: attached to {handle.entry.server_url}, "
              f"so there is nothing for this session to start")
        return False
    if handle.process is not None and handle.process.poll() is None:
        print(f"  {handle.name}: already running at {handle.endpoint}")
        return True
    refusal, notes = check_placement(
        handle.entry, chat_gpus=state.chat_gpus,
        chat_mem_util=state.chat_mem_util, bge_gpu=state.bge_gpu,
        running=state.running_workers(skip=handle),
        free_fractions=gpu_free_fractions())
    for note in notes:
        print(f"  {handle.name}: note: {note}")
    if refusal:
        print(f"  {handle.name}: {refusal}")
        return False
    try:
        handle.start(state.workers_dir())
    except WorkerError as exc:
        print(f"  {handle.name}: {exc}")
        return False
    print(f"  {handle.name}: starting {handle.entry.alias} at "
          f"{handle.endpoint}, up to {handle.ready_timeout:g}s ", end="",
          flush=True)
    marked = [0.0]

    def tick(elapsed):
        # a cold vLLM start is minutes of silence otherwise
        if elapsed - marked[0] >= 2:
            marked[0] = elapsed
            print(".", end="", flush=True)

    try:
        result = handle.wait_ready(on_wait=tick)
    except WorkerError as exc:
        print(f"\n  {handle.name}: {exc}")
        return False
    except KeyboardInterrupt:
        handle.stop()
        print(f"\n  {handle.name}: stopped before it was ready")
        raise
    print(f"\n  {handle.name}: ready, {result.note}")
    return True


def stop_worker(state, handle):
    """Stop one spawned worker. Returns True when something was stopped."""
    if handle.entry.attach:
        print(f"  {handle.name}: attached to {handle.entry.server_url}, "
              f"so this session must not stop it")
        return False
    if handle.state == BUSY:
        print(f"  {handle.name}: is answering a call right now. Let it "
              f"finish, or Ctrl-C the call first.")
        return False
    refusal = handle.adopt(state.workers_dir())
    if handle.process is None:
        print(f"  {handle.name}: "
              f"{refusal or 'nothing running for this session'}")
        return False
    code = handle.stop()
    print(f"  {handle.name}: stopped"
          + ("" if code is None else f", exit code {code}"))
    return True


def start_all_workers(state):
    """Every spawn entry, in file order. Returns how many came up."""
    handles = [h for h in state.worker_handles() if not h.entry.attach]
    if not handles:
        print("  no spawn entries in the roster - every worker attaches to "
              "a server that is already running")
        return 0
    print(f"Starting {len(handles)} of the roster's workers ...")
    up = sum(1 for h in handles if start_worker(state, h))
    print(f"  {up} of {len(handles)} ready")
    return up


def worker_command(state, rest):
    if not rest:
        print_workers(state.worker_handles())
        return
    if without_server(state, rest[1:]):
        return
    if state.roster is None:
        print_workers([])
        return
    verb, args = rest[0].lower(), rest[1:]
    if verb == "start" and args == ["--all"]:
        start_all_workers(state)
        print_workers(state.worker_handles())
        return
    # a roster name never starts with '-', so an option here is a typo for
    # a verb that takes one, not a name to look up
    if (verb not in ("probe", "start", "stop") or len(args) != 1
            or args[0].startswith("-")):
        print("Usage: /worker [probe <name> | start <name> | start --all "
              "| stop <name>]")
        return
    try:
        handle = state.worker(args[0])
    except RosterError as exc:
        print(exc)
        return
    if verb == "probe":
        handle.adopt(state.workers_dir())
        print(f"Probing worker {handle.name!r} at {handle.endpoint} ...")
        handle.probe()
    elif verb == "start":
        start_worker(state, handle)
    else:
        stop_worker(state, handle)
    print_workers(state.worker_handles())


OFFLOAD_RECIPE = """\
To delegate, run a second model as a server and name it in a roster file:

  saltServe qwen05 --port 8081

  {"version": "salt-roster/1",
   "models": [{"name": "qwen05", "alias": "qwen05", "role": "worker",
               "server_url": "http://127.0.0.1:8081"}]}

then start the session with --model NAME --roster FILE and hand it a task
with /offload @qwen05 <task>. salt/agents/roster_sample.json ships ready to
copy, with that entry and one more."""


def helper_names(state):
    """The names a task can go to: the roster's workers, the target
    personas, and the chat model once personas have made it a worker."""
    roster = getattr(state, "roster", None)
    personas = getattr(state, "personas", None) or {}
    return ([e.name for e in roster.workers] if roster else [],
            [p.name for p in personas.values() if p.is_target],
            [CHAT_WORKER] if personas else [])


def offload_handle(state, name=None):
    """The worker a task goes to. With one worker in the roster, or one
    persona and no roster, it needs no naming, and with several the
    caller has to say which."""
    groups = helper_names(state)
    names = sum(groups, [])
    if state.roster is None and not names:
        raise RosterError(f"No roster loaded - this session reaches no "
                          f"worker.\n{OFFLOAD_RECIPE}")
    if name and not known_worker(state, name):
        raise RosterError(f"No worker is named {name!r} (known: "
                          f"{', '.join(names) or 'none'}).")
    if name:
        return state.worker(name)
    first = next(filter(None, groups), [])
    if len(first) == 1:
        return state.worker(first[0])
    if not names:
        raise RosterError(f"{state.roster.path} names no worker to "
                          f"delegate to.\n{OFFLOAD_RECIPE}")
    raise RosterError(f"This session has {len(names)} workers, so name "
                      f"one: /offload @NAME <task>. Known: "
                      f"{', '.join(names)}")


def session_timeout(state, handle):
    """The session's delegation timeout, where the roster does not have
    an opinion. A per-worker timeout is a fact about that model, so a
    launch flag stands in for the ones nothing was said about rather
    than overruling the ones something was."""
    if handle.entry.timeout_s is not None:
        return None
    return state.offload_timeout


def run_offload(state, task, target=None, ingest=None):
    """Hand one task to a worker, print what came back and file it.

    The single path behind both the prompt and a scripted run, so a
    delegation costs the session the same thing either way. Returns the
    result; a worker that could not be found raises RosterError, which
    is a question about the roster rather than about this task.
    """
    handle = offload_handle(state, target)
    state.last_task = task
    req = DelegationRequest(task=task, target=handle.name,
                            ingest=state.offload_ingest if ingest is None
                            else bool(ingest),
                            budget_pct=state.offload_budget_pct,
                            timeout_s=session_timeout(state, handle))
    context = build_context(state, req)
    n = context.n_selected
    print(f"  delegating to {handle.name} ({handle.entry.alias}), "
          f"{n} sentence{'' if n == 1 else 's'} of context "
          f"[{context.words_used} words] ...")
    result = delegate(state, req, context=context,
                      on_piece=lambda piece: print(printable(piece), end="",
                                                   flush=True))
    if result.text:
        print()
    print(printable(offload_status_line(result)))
    remembered = False
    try:
        remembered = ingest_result(state, req, result)
    finally:
        # filed even if a second Ctrl-C lands during the cleanup: the
        # delegation happened, and losing its record is the one outcome
        # an interrupt must not produce
        record_delegation(state, result, remembered)
    return result


def offload_command(state, rest, again=False):
    """Hand one task to a worker and print what came back.

    With ``again`` the task is the last one this session delegated, put
    to another worker: comparing two models on one question is the thing
    a roster makes easy, and retyping the question is what stops people
    doing it.
    """
    target = None
    if rest and rest[0].startswith("@"):
        target, rest = rest[0][1:], rest[1:]
    task = " ".join(rest).strip()
    if again:
        if not target:
            print("Usage: /offload! @NAME   (which worker gets the task "
                  "again)")
            return
        if task:
            print("/offload! repeats the last task, so it takes no text of "
                  "its own.")
            return
        if not state.last_task:
            print("Nothing has been delegated since this conversation was "
                  "opened, so there is no task to repeat.")
            return
        task = state.last_task
        print(f"  again: {task}")
    if not task:
        print("Usage: /offload <task>   or   /offload @NAME <task>")
        return
    try:
        run_offload(state, task, target)
    except RosterError as exc:
        print(exc)


def worker_stream(handle, over):
    """A reply_fn that answers this turn from a worker, under the
    settings in ``over``.

    The prompt is the turn's own, assembled for the chat model and sent
    unchanged, because what makes this a turn rather than a delegation
    is that the session did not rearrange itself for the answerer.
    """
    def reply(state, messages, memory_block):
        for piece in handle.call(messages, **over):
            yield piece
    return reply


def worker_turn(state, line):
    """`@NAME question` - the same turn, answered by a worker.

    Everything the turn does with the answer is unchanged: it enters the
    verbatim tail as the assistant side of the pair, it is remembered,
    and the session commits it. Only who generated it differs, and the
    turn is stamped with that model so the record says who spoke. This
    is how a session changes model mid-conversation without losing the
    conversation, including under a backend where /model cannot.
    """
    name, question = re.match(r"(\S*)\s*(.*)", line[1:], re.DOTALL).groups()
    if not question:
        print("Usage: @NAME <question>   (that worker answers this turn)")
        return
    try:
        handle = offload_handle(state, name)
    except RosterError as exc:
        print(exc)
        return
    runner = handle.opened() or handle.runner
    if runner is None and state.runner is not None:
        print(f"worker {handle.name!r} is not reachable: "
              f"{handle.last_error or 'nothing is serving it yet'}")
        return
    over = call_overrides(handle.entry, DelegationRequest(task=question))
    return chat_turn(state, question, reply_fn=worker_stream(handle, over),
                     reply_model_id=(handle.entry.model or {}).get("hf_id"),
                     reply_tokenizer=getattr(runner, "tokenizer", None),
                     reply_label=handle.name, reply_runner=runner,
                     reply_gen=over)


def ingest_result(state, req, result):
    """Remember a worker's answer as a turn of this session, when the
    request asked for that."""
    return keep_answer(state, result, req.ingest)


INGEST_MARKER = "[the rest of this answer was not kept]"
# a sentence ender, with any closing quote or bracket after it, followed
# by whitespace. Not a bare full stop: a decimal point is not the end of
# anything
_SENTENCE_END = re.compile(r"[.!?][\"\')\]]*(?=\s)")


def capped_answer(text, cap):
    """A worker's answer cut to what this session agreed to remember.

    A helper asked for a summary can return an essay, and every word of
    it competes with the conversation for the same word budget forever
    after. The cut lands on a sentence boundary inside the cap, so what
    is kept still reads, and a marker says plainly that there was more.
    """
    if not cap or len(text) <= cap:
        return text
    window = text[:cap]
    ends = list(_SENTENCE_END.finditer(window))
    cut = ends[-1].end() if ends else window.rfind(" ")
    kept = (window[:cut] if cut > 0 else window).rstrip()
    # the marker rides INSIDE the last sentence kept, ahead of its full
    # stop, so it is never a sentence of its own. A row saying only that
    # something was cut is a row a later turn could select instead of an
    # answer, and it has nothing in it to be an answer with
    end = kept[-1] if kept[-1:] in (".", "!", "?") else ""
    body = kept[:-1].rstrip() if end else kept
    return f"{body} {INGEST_MARKER}{end or '.'}"


def keep_answer(state, result, ingest):
    """Remember a worker's answer as a turn of this session, when the
    session was launched asking for that. Only an answer is remembered:
    a failure has nothing to say, and the tail is never touched, so a
    delegated answer is memory the next turn can select but never part
    of the verbatim exchange the model is shown.

    A reasoning model's working is cut first. It was printed, so nobody
    loses it, and what a model considered and rejected is not something
    the conversation should be able to recall as though it were said.
    """
    if not (ingest and result.ok and result.text.strip()):
        return False
    text = (result.text if state.agent_keep_think
            else protocol.reply_text(result.text))
    text = capped_answer(text.strip(), state.offload_ingest_cap)
    if not text.strip():
        return False
    submit_ingest(state, text, "worker", origin=result.target)
    submit_session_save(state)
    return True


def record_delegation(state, result, ingest=False):
    """File one delegation in the session's ledger and count it. Writing
    is best effort by design: the answer is already on screen, and
    failing to write the history of it must not take the answer down
    with it. Counting is not conditional on the write, because the
    delegation happened either way."""
    rec = ledger.record(result, ingest)
    ledger.tally(state.delegation_stats, rec)
    state.pending_delegations.append(rec)
    try:
        ledger.append(state.trie.cache_dir, rec)
    except OSError as exc:
        print(f"[delegations] recording #{result.id} failed: {exc}")


AGENT_LABEL = "agent"
AGENT_USAGE = ("Usage: /agent <task>   (plan the turn out, hand the pieces "
               "to workers, and answer from what comes back)")


def file_round(state, results):
    """Keep and file what a round's helpers said, one delegation at a
    time. Only the pieces that reached a worker: a subtask nobody was
    asked is not a delegation, and a ledger that carried it would say
    this session did something it did not do. A piece that was run again
    is two of them."""
    for result in orchestrator.attempts(results):
        remembered = keep_answer(state, result, state.offload_ingest)
        record_delegation(state, result, remembered)


def memory_sections(block):
    """The sections of a memory block, or None when the text is not one.

    Read back through the same template that wrote it, so a block whose
    shape is not recognized is handled as not a block at all rather than
    cut at a guessed offset.
    """
    prefix, _, suffix = MEMORY_BLOCK.partition("{body}")
    if not (block.startswith(prefix) and block.endswith(suffix)):
        return None
    return block[len(prefix):len(block) - len(suffix)].split("\n\n")


def fit_memory_block(block, words):
    """The same block under a word ceiling, whole sections at a time.

    Sections rather than lines or words: every section is a header and
    the excerpts it labels, and half a section is an excerpt whose
    source the model can no longer name. A ceiling nothing fits under
    leaves no block, which is the state the call was in before it
    carried one.
    """
    sections = memory_sections(block)
    if sections is None:
        return ""
    kept, spent = [], 0
    for section in sections:
        n = len(section.split())
        if spent + n > words:
            break
        kept.append(section)
        spent += n
    # the line with the date alone is no memory
    return (MEMORY_BLOCK.format(body="\n\n".join(kept))
            if any(s.startswith("[") for s in kept) else "")


def fit_results(runner, reply_tokens, results, build):
    """The pieces as one call is shown them: whole, or with their answers
    cut to one length when the call has no room for all of them.

    ``build`` makes the call from the pieces and nothing else. What is cut
    is only what this call reads, and a window nobody knows cuts nothing.
    """
    room = (runner.input_budget(reply_tokens)
            if hasattr(runner, "input_budget") else None)

    def fits(shown):
        n = count_tokens(runner, "\n\n".join(m["content"]
                                             for m in build(shown)))
        return n is None or n + MEMORY_CAP_RESERVE <= room

    if not room or fits(results):
        return results
    said = [protocol.reply_text(r.text).strip() for r in results]

    def cut(cap):
        return [dataclasses.replace(r, text=capped_answer(text, cap))
                for r, text in zip(results, said)]

    low, high = 1, max(map(len, said), default=1)
    while high - low > 40:
        cap = (low + high) // 2
        low, high = (cap, high) if fits(cut(cap)) else (low, cap)
    return cut(low)


def round_context(state, runner, reply_tokens, base, recent=(),
                  memory_block=""):
    """What one call of a round carries of the conversation: the latest
    messages, the files given in full and this turn's memory block, cut
    to what that call has room for.

    The ordinary prompt was sized for a different call: another model's
    window perhaps, a shorter reply, and no pieces from helpers. So the
    room is measured against ``base``, the call without any of this, by
    the model that answers it. The files and the newest messages come
    first and the memory takes what they leave, as in an ordinary turn.
    A window nobody knows cuts nothing.
    """
    recent, attached = list(recent), attached_text(state.full_attachments)
    room = (runner.input_budget(reply_tokens)
            if hasattr(runner, "input_budget") else None)

    def size(*texts):
        return count_tokens(runner, "\n\n".join(texts))

    spent = size(*(m["content"] for m in base))
    if not room or spent is None:
        return recent, attached, memory_block
    room -= spent + MEMORY_CAP_RESERVE
    files, left_out = dict(state.full_attachments), []
    while files and size(attached) > room:
        left_out.append(max(files, key=lambda name: len(files[name])))
        del files[left_out[-1]]
        attached = attached_text(files)
    if left_out:
        print(f"  note: this call has no room for {', '.join(left_out)}")
    room -= size(attached)
    kept = []
    while len(recent) > 1:
        need = size(recent[-2]["content"], recent[-1]["content"])
        if need > room:
            break
        room -= need
        kept = recent[-2:] + kept
        recent = recent[:-2]
    day = "" if memory_sections(memory_block) else memory_block
    if recent and state.last_in_view and memory_block == day:
        # the turn has no block because these messages were to be read whole
        memory_block = MEMORY_BLOCK.format(body="\n\n".join(filter(None, [
            day, *(f"{CONVERSATION_LABEL}\n{m['role']}: "
                   f"{' '.join(m['content'].split())}" for m in recent)])))
    # its rows may be dense in numbers, so what is left is counted again
    head = len(MEMORY_BLOCK.format(body="").split())
    while memory_block and (have := size(memory_block)) > room:
        words = len(memory_block.split())
        memory_block = fit_memory_block(memory_block, min(
            int(max(room, 0) * words / have), words - head - 1))
    return kept, attached, memory_block or day


def reply_ended(runner):
    """Why this model's last reply stopped, and at how many tokens it
    would have."""
    return (getattr(runner, "finish_reason", None),
            getattr(runner, "reply_limit", None))


def round_cost(endpoint, kept=()):
    """What a round's own calls to one model cost.

    A roster endpoint keeps every call's numbers as it makes them,
    because the next call queued on the same handle overwrites what its
    client reports. The session's own model has nowhere to leave them
    but its runner, where the round's next call overwrites them too, so
    what was taken off it at the time is what there is. An in process
    backend has no request body for a server to count and reports
    nothing at all, which reads here as nothing rather than as free.
    """
    calls = []
    for fn in (getattr(endpoint, "send", None),
               getattr(endpoint, "stream", None)):
        calls.extend(getattr(fn, "usage", None) or ())
    return trace.call_cost(calls or [c for c in kept if c])


class AgentRound:
    """One turn answered by planning it out first.

    An object rather than a function because the turn needs both halves
    of it. The answer streams out through the reply seam like any other
    reply, and the record of what it took to get lands here, where the
    turn that asked for it can file it afterwards.

    The steps print as they happen. A round is several calls long and
    the person is waiting through all of them, so what is being waited
    on is said out loud rather than left to a silent prompt.
    """

    def __init__(self, task, limits=None, endpoint=None, quiet=False,
                 allowed=None):
        self.task = task
        self.limits = orchestrator.AgentLimits() if limits is None else limits
        self.endpoint = endpoint
        # the helpers this turn's plan may name, or None for the whole
        # roster. A route decision narrows it for one turn and the
        # session's own roster is unchanged
        self.allowed = allowed
        # in persistent mode every turn is a round, so the running
        # commentary that helps once is noise every time: the turn says
        # one line about itself afterwards instead
        self.quiet = quiet
        self.results = []
        self.record = None
        self.done = 0
        # whether the round gave up on its helpers and answered the turn
        # itself, which the trace records and /stats counts
        self.fell_through = False
        # which model wrote the round up and what that cost, and what the
        # questions put to the planner cost. Kept as they are asked: the
        # session's own model reports its last call only, so the numbers
        # of a later call would stand where these are
        self.writer = None
        self.written = {}
        # whose words the reply is, which the turn is stamped with. None
        # is the session's own model
        self.author = None
        # why the reply stopped and at how many tokens it would have,
        # taken before the checker is asked, which may be the same model
        self.ended = (None, None)
        self.calls = []
        self.planning = {}
        # how many rounds of delegating this turn took, and what asking
        # for the second one cost in refused replies
        self.rounds = 1
        self.extra_failures = 0
        # what the checker said about the write-up, empty on a round
        # nobody checked
        self.checked = {}
        # the latest messages, which every call of the round is given
        self.recent = []

    @property
    def worker(self):
        """The roster entry that wrote the reply, None where the
        session's own model did."""
        writer = None if self.fell_through else self.writer
        return None if writer is None or writer.main else writer.label

    def say(self, text):
        if not self.quiet:
            print(printable(text), flush=True)

    def note(self, result):
        if self.quiet:
            return
        self.done += 1
        said = orchestrator.OUTCOMES.get(result.status, result.status)
        if result.ok:
            n = len(protocol.reply_text(result.text).split())
            said = f"{said}, {n} word{'' if n == 1 else 's'}"
        elif result.error:
            said = f"{said}: {result.error}"
        print(printable(f"  {self.done}. {result.target}: {said}"))

    def note_cost(self, state, endpoint):
        """Keep what the call just made cost, when the model that made
        it was this session's own. A roster endpoint has already written
        its own numbers down and they are read from it at the end."""
        if endpoint is not None and endpoint.main:
            self.calls.append(getattr(state.runner, "last_engine_stats", None))

    def context(self, state, endpoint, base, memory_block=""):
        """What a call to this endpoint carries of the conversation."""
        return round_context(state, endpoint.runner, endpoint.reply_tokens,
                             base, self.recent, memory_block)

    def ask(self, state, call):
        """What ``call`` gets from the model that plans this turn. One
        from the roster that fails is given up on for the rest of the
        turn, and the session's own model is asked the same."""
        answered = tuple(getattr(self.endpoint.send, "usage", ()))
        try:
            return call(self.endpoint)
        except Exception as exc:
            lost = self.endpoint
            if lost.main:
                raise
            self.calls.extend(answered)
            self.endpoint = orchestrator.main_endpoint(state)
            why = "" if is_connection_error(exc) else f" ({exc})"
            print(printable(f"  note: {lost.label} gave no answer{why}, so "
                            f"{self.endpoint.label} goes on with this turn"))
            return call(self.endpoint)

    def check(self, state, draft, material):
        """One verification call after the write-up, when this session
        loaded a checker persona and there is enough draft to check.

        The verdict is said and kept, never acted on: the reply has
        already streamed, so what the checker buys is the reader
        knowing whether to trust it, not a different reply. It is said
        on lines of its own in persistent mode too, where loading a
        checker is what asked for it. A draft
        under the minimum is its own summary and is not checked, and a
        round that answered directly never had material to check
        against.
        """
        draft = protocol.reply_text(draft)
        if (self.fell_through
                or len(draft.split()) < orchestrator.VERIFY_MIN_WORDS):
            return
        handle = orchestrator.verifier(state)
        if handle is None:
            return

        def asked(pieces):
            return getattr(handle, "dressed", list)(
                orchestrator.verify_messages(draft, pieces))
        shown = fit_results(handle.opened(), orchestrator.VERIFY_TOKENS,
                            self.results, asked)
        recent, attached, material = round_context(
            state, handle.opened(), orchestrator.VERIFY_TOKENS,
            asked(shown), self.recent, material)
        got = orchestrator.verify(state, draft, shown, material,
                                  recent, attached)
        self.checked = orchestrator.verdict_record(got)
        if got.ran:
            n = len(got.issues)
            said = got.verdict + (f", {n} issue{'' if n == 1 else 's'}"
                                  if n else "")
            if shown is not self.results:
                said += ", on answers cut to fit its window"
        else:
            said = f"skipped ({got.note})"
        lines = [f"  checker {got.checker}: {said} ({got.seconds:.1f}s)"]
        lines += [f"      {issue['kind']}: {issue['claim']}"
                  for issue in got.issues]
        print(printable("\n" + "\n".join(lines)), end="", flush=True)

    def take_another(self, state, started):
        """One more round, if the turn is allowed one and the
        orchestrator wants it.

        Asked after the first round's pieces are in, and asked once. A
        model that says nothing more is needed ends the turn here, and
        one that names more pieces gets them under what is left of the
        turn's allowance rather than a fresh one.
        """
        if self.limits.depth < 2 or not self.results:
            return
        if any(r.status == "aborted" for r in self.results):
            # the person asking ended the round. Asking the orchestrator
            # for more pieces now would delegate new work AFTER the
            # interrupt, which is the one thing an interrupt must stop
            return
        limit = self.limits.max_delegations_per_turn
        if orchestrator.charged(self.results) >= limit:
            return

        def follow_up(endpoint):
            def asked(pieces):
                return orchestrator.follow_up_messages(
                    self.task, pieces, endpoint.capability,
                    orchestrator.targets_for(state, self.allowed),
                    limit=limit)
            shown = fit_results(endpoint.runner, endpoint.reply_tokens,
                                self.results, asked)
            recent, attached, _ = self.context(state, endpoint, asked(shown))
            return orchestrator.follow_up(state, self.task, shown, endpoint,
                                          allowed=self.allowed,
                                          recent=recent, attached=attached,
                                          limit=limit)

        more = self.ask(state, follow_up)
        self.note_cost(state, self.endpoint)
        self.extra_failures = more.failures
        if not more.directive.delegates:
            return
        n = len(more.directive.subtasks)
        self.say(f"  {n} more piece{'' if n == 1 else 's'} to hand out")
        extra = orchestrator.execute(
            state, more.directive,
            orchestrator.remaining(self.limits, self.results, started),
            self.note, switches=turn_switch_values(state),
            allowed=self.allowed)
        file_round(state, extra)
        self.results = list(self.results) + list(extra)
        self.rounds = 2

    def answer_directly(self, state, messages, pieces, why):
        """The turn answered the way it would have been if nobody had
        planned it, which is the whole fail-closed rule: the session
        loses the delegation, never the reply."""
        self.fell_through = True
        self.say(f"  {why}, so this turn is being answered directly")
        stream = state.runner.stream_chat(messages)
        try:
            for piece in stream:
                pieces.append(piece)
                yield piece
        finally:
            close_quietly(stream)
            self.ended = reply_ended(state.runner)

    def __call__(self, state, messages, memory_block):
        started = time.time()
        if self.endpoint is None:
            self.endpoint = orchestrator.orchestrator_endpoint(state)
        # named out loud: with a roster orchestrator down, the round
        # falls back to the session's own model, and which model made
        # the plan is the first thing anybody reading this wants
        self.say(f"planning with {self.endpoint.label} ...")
        self.recent = messages[1:-1]

        def plan(endpoint):
            recent, attached, block = self.context(
                state, endpoint, orchestrator.planning_messages(
                    endpoint.capability, self.task,
                    targets=orchestrator.targets_for(state, self.allowed)),
                memory_block)
            return orchestrator.plan(
                state, self.task, block, endpoint=endpoint,
                allowed=self.allowed, recent=recent, attached=attached,
                limit=self.limits.max_delegations_per_turn)

        outcome = self.ask(state, plan)
        self.note_cost(state, self.endpoint)
        directive = outcome.directive
        pieces = []
        try:
            if not directive.subtasks:
                said = protocol.reply_text(directive.answer or "")
                if said:
                    self.author = self.endpoint
                    pieces.append(said)
                    yield said
                else:
                    yield from self.answer_directly(
                        state, messages, pieces, "no plan could be read")
                return
            n = len(directive.subtasks)
            self.say(f"  {n} piece{'' if n == 1 else 's'} to hand out")
            self.results = orchestrator.execute(
                state, directive, self.limits, self.note,
                switches=turn_switch_values(state), allowed=self.allowed)
            file_round(state, self.results)
            self.take_another(state, started)
            if any(r.status == "aborted" for r in self.results):
                raise KeyboardInterrupt  # it ends the turn, not one piece
            if not orchestrator.usable(self.results):
                yield from self.answer_directly(state, messages, pieces,
                                                "nothing came back")
                return
            self.say("  writing it up ...")

            def write(planner):
                writer = self.writer = self.author = (
                    orchestrator.writing_endpoint(state, own=planner.main))
                shown = fit_results(
                    writer.runner, writer.reply_tokens, self.results,
                    lambda pieces: orchestrator.synthesis_messages(self.task,
                                                                   pieces))
                if shown is not self.results:
                    print("  note: the helpers' answers do not fit the "
                          "write-up whole, so the longest were cut")
                recent, attached, material = self.context(
                    state, writer,
                    orchestrator.synthesis_messages(self.task, shown),
                    memory_block)
                stream = orchestrator.synthesis_stream(
                    state, self.task, shown, material, endpoint=writer,
                    recent=recent, attached=attached)
                return next(stream, ""), stream, material

            first, stream, material = self.ask(state, write)
            try:
                for piece in chain((first,), stream):
                    pieces.append(piece)
                    yield piece
            finally:
                close_quietly(stream)
                self.ended = reply_ended(self.writer.runner)
                # what it cost is on whichever endpoint made it: a roster
                # one holds its own numbers, and the session's own model
                # leaves them on the runner it streamed through
                self.written = round_cost(
                    self.writer,
                    [getattr(state.runner, "last_engine_stats", None)]
                    if self.writer.main else ())
            # the reply is out; an interrupt above skips this whole call
            self.check(state, "".join(pieces), material)
        finally:
            # built even when the round was cut short: an interrupted
            # turn is still a turn this session took, and the record of
            # it is what says how far it got
            # the same cut the turn itself makes, so the record says
            # what this turn kept rather than what streamed past. A
            # reasoning orchestrator's working is most of the stream and
            # none of the reply
            self.planning = round_cost(self.endpoint, self.calls)
            self.record = orchestrator.round_record(
                self.task, directive, self.results,
                protocol.reply_text("".join(pieces)),
                outcome, started,
                synthesis=self.written,
                answered_directly=self.fell_through, rounds=self.rounds,
                protocol_failures=outcome.failures + self.extra_failures,
                verify=self.checked)
            state.last_round = state.pending_round = self.record
            state.last_round_turn = state.kvtrace.turn


def agent_limits(state, decision=None):
    """What this session lets one round cost. The token budget has no
    flag of its own yet: it is a ceiling on runaway helpers rather than
    something a person sizes per session, and the two that are worth
    sizing are how many pieces and how long.

    A route decision can only narrow these, and has already been clamped
    against them by the time it arrives, so reading it here is reading a
    number that is known to be reachable.
    """
    limits = orchestrator.AgentLimits(
        max_delegations_per_turn=state.agent_max_delegations,
        max_wall_s=state.agent_max_wall,
        depth=state.agent_rounds)
    if decision is None:
        return limits
    named = {"max_delegations_per_turn": decision.max_pieces,
             "max_wall_s": decision.max_wall_s,
             "depth": decision.rounds}
    return dataclasses.replace(
        limits, **{k: v for k, v in named.items() if v is not None})


def turn_route(state, ask):
    """Whether to plan this turn out, and what the plan may spend.

    Cheapest first, and every step of it is a step nothing pays for
    unless the one before it passed. A session with nobody to help has
    nothing to decide and never builds the signals. A session with no
    route policy is not asked. Only past both does anything read the
    conversation, which is what keeps `--agent` alone exactly as cheap
    as it was.
    """
    ready = workers_ready(state)
    chooser = getattr(state, "route_policy", None)
    if chooser is None or not chooser.decides:
        return route.RouteDecision(plan=ready), ()
    signals = route.route_signals(state, ask)
    try:
        proposed = route.check(chooser.decide(signals))
    except route.RouteError as exc:
        # a policy having a bad turn costs the turn nothing, the same
        # way a round having one does
        return route.RouteDecision(plan=ready), (
            {"id": "refused", "when": str(exc), "then": {}},)
    why = []
    decided = route.guard(proposed, route.ceiling(state), why)
    if decided.plan is None:
        decided = dataclasses.replace(decided, plan=ready)
    return decided, tuple(chooser.explain()) + tuple(
        {"id": "guard", "when": note, "then": {}} for note in why)


AGENT_NOTICE = "[agent: {n} delegation{s}{unanswered}]"


def workers_ready(state):
    """Whether this session has a helper to hand anything to.

    Asked before a turn is planned in persistent mode, because planning
    a turn nobody can help with costs a whole extra call to say so. A
    handle that opens is enough: whether that worker then answers is the
    round's business, and a round is worth starting for. A target
    persona counts the same way - one riding the chat model opens
    whenever the session has a model at all, which is what makes
    --agent plan on a session with no roster.
    """
    roster = getattr(state, "roster", None)
    if roster is not None and any(
            state.worker(entry.name).opened() is not None
            for entry in roster.workers):
        return True
    personas = getattr(state, "personas", None) or {}
    return any(state.worker(p.name).opened() is not None
               for p in personas.values() if p.is_target)


def agent_notice(state, round_):
    """One line saying this turn went through the agent.

    In persistent mode a reply looks like any other reply, and a person
    is owed the difference. Suppressible for a session that would rather
    read the conversation than the machinery.
    """
    if state.agent_quiet or round_.record is None:
        return
    n = len(round_.record.delegated)
    lost = n - len(round_.record.answered)
    print(AGENT_NOTICE.format(
        n=n, s="" if n == 1 else "s",
        unanswered=f", {lost} unanswered" if lost else ""))


def agent_line(state, line):
    """One plain chat line under `--agent`: planned out, unless there is
    nobody to plan for or nothing worth planning. With no worker ready
    this is an ordinary turn and costs exactly what an ordinary turn
    costs, and so is a turn a route policy decided against."""
    decision, why = turn_route(state, line)
    state.last_route = (decision, why)
    # filed before the turn runs, so a turn routed AWAY from planning
    # still records that something decided it. A router that quietly
    # turns everything off has to be visible in the same place a router
    # that plans everything is
    state.pending_route = route_record(state)
    if not decision.plan:
        return chat_turn(state, line)
    return run_agent_turn(state, line, quiet=True, decision=decision)


def run_agent_turn(state, task, quiet=False, decision=None):
    """One turn answered by planning it out first."""
    endpoint = orchestrator.orchestrator_endpoint(state)
    round_ = AgentRound(task, agent_limits(state, decision), endpoint,
                        quiet=quiet,
                        allowed=None if decision is None else decision.targets)
    routed = route_record(state) if decision is not None else {}
    reply = chat_turn(state, task, reply_fn=round_, reply_label=AGENT_LABEL)
    file_trace(state, round_.record, routed, round_.planning)
    if (reply == "" and state.last_end != "interrupted"
            and thinking.opens_thinking(state.last_reply_raw)):
        print(THINK_HINT.format(toggle="", knob=limit_knob(round_.worker)))
    if quiet:
        agent_notice(state, round_)
    return reply


def agent_turn(state, rest):
    """`/agent TASK` - the same turn, planned out before it is answered.

    Nothing about the turn changes. The same memory is selected for it,
    the same pair enters the tail, the same record is kept, and the
    reply is written by this session's own model. What differs is that
    the model writes it from what its helpers came back with rather than
    from the conversation alone.
    """
    task = " ".join(rest).strip()
    if not task:
        print(AGENT_USAGE)
        return
    return run_agent_turn(state, task)


def route_record(state):
    """What decided this turn was worth planning, as a record. Empty
    when nobody decided, which is every session with no route policy."""
    last = getattr(state, "last_route", None)
    chooser = getattr(state, "route_policy", None)
    if last is None or chooser is None or not chooser.decides:
        return {}
    decision, why = last
    return {"policy": chooser.name,
            "plan": bool(decision.plan),
            "max_pieces": decision.max_pieces,
            "max_wall_s": decision.max_wall_s,
            "rounds": decision.rounds,
            "targets": list(decision.targets or ()),
            "rules": [row["id"] for row in why]}


def route_extra(state):
    """This turn's routing, as kvtrace keys.

    Empty on a turn nobody routed, so the event keeps exactly the shape
    it has always had. Taken and cleared for the same reason the round
    is: it belongs to the turn being recorded now.
    """
    record, state.pending_route = getattr(state, "pending_route", None), None
    if not record:
        return {}
    return {"route_planned": bool(record["plan"]),
            "route_rules_fired": list(record["rules"])}


def file_trace(state, record, route=None, planning=None):
    """File one round in the session's trace and count it. Written after
    the reply is on screen and best effort like the delegation ledger:
    losing the history of a turn must not take the turn with it. The
    counting is not conditional on the write, because the round
    happened either way."""
    if record is None:
        return
    rec = trace.record(record, route, planning)
    trace.tally(state.agent_stats, rec)
    try:
        trace.append(state.trie.cache_dir, rec)
    except OSError as exc:
        print(f"[agent] recording this round failed: {exc}")


def agent_extra(state):
    """The round this turn was, as kvtrace keys.

    Empty on an ordinary turn, so the event keeps exactly the shape it
    has always had. The pending round is cleared here for the same
    reason the delegations are: it belongs to the turn being recorded
    now, and holding it back would file it against a later one.
    """
    record, state.pending_round = state.pending_round, None
    if record is None:
        return {}
    return {"agent_turn": True,
            "agent_protocol_failures": int(record.protocol_failures)}


def delegation_extra(state):
    """The delegations that ran since the last turn, as kvtrace keys.

    Empty on a turn that ran none, so the event keeps exactly the shape
    it has always had and only a turn with agent work carries agent
    fields. The pending list is emptied here: these delegations belong
    to the turn being recorded now, and holding them back for a retry
    would file them against a later one.
    """
    pending, state.pending_delegations = state.pending_delegations, []
    if not pending:
        return {}
    names = list(dict.fromkeys(r["target"] for r in pending))
    usage = [r.get("usage") or {} for r in pending]
    return {"agent_delegations": len(pending),
            "agent_delegated_tokens": {
                "input": sum(int(u.get("prompt_tokens") or 0) for u in usage),
                "output": sum(int(u.get("output_tokens") or 0)
                              for u in usage)},
            "agent_workers": names}


def print_delegation_stats(state, stats=None):
    """What this session has handed out, per worker. Silent until it has
    handed out something: a session with a roster it never used has
    nothing to report that /roster does not already say."""
    stats = state.delegation_stats if stats is None else stats
    if not stats["n"]:
        return
    workers = stats["workers"]
    print(f"delegations: {stats['n']} to {len(workers)} "
          f"{'worker' if len(workers) == 1 else 'workers'} "
          f"(delegations.jsonl has each one)")
    for name in sorted(workers):
        w = workers[name]
        mean = w["seconds"] / w["calls"] if w["calls"] else 0.0
        print(f"  {name}: {w['calls']} "
              f"{'call' if w['calls'] == 1 else 'calls'}, {w['ok']} ok, "
              f"{w['prompt_tokens']} in / {w['output_tokens']} out tokens, "
              f"{mean:.1f}s mean, last {w['last_status']}")


def switch_extra(state):
    """What a decision changed about this turn, as kvtrace keys. Empty
    on a turn nothing decided about, so the event keeps the shape it has
    always had."""
    if not state.last_overrides:
        return {}
    return {"switch_overrides": dict(state.last_overrides),
            "switch_rules_fired": [row["id"] for row in state.last_audit]}


def switch_report(state):
    """The switch policy's own state: what it changed on the last turn,
    and how often each of its rules has fired across the session."""
    chooser = state.switch_policy
    census = (chooser.census() if getattr(chooser, "decides", False)
              and hasattr(chooser, "census") else ())
    return {"policy": chooser.name,
            "path": getattr(chooser, "path", ""),
            "overrides": dict(state.last_overrides),
            "audit": list(state.last_audit),
            "rules": [dict(row) for row in census]}


def print_rule_census(rows, indent="  "):
    """Every rule, how often it fired, and what its author expected.

    Printed whole rather than only for the rules that fired, because a
    rule that has never fired is the finding. Both switch-layer
    embarrassments would have shown up in one session with this: an
    example keyed on a scale that did not exist fired on 98.9 percent
    of turns, and nothing counted.
    """
    for row in rows:
        asked = row["asked"]
        share = f"{row['fired']}/{asked}" if asked else "not asked yet"
        note = f" - {row['expected']}" if row.get("expected") else ""
        mark = " [example]" if row.get("example") else ""
        print(f"{indent}{row['id']}{mark}: fired {share}{note}")


def print_switch_audit(state, decided=None):
    """Why the last turn selected the way it did, and what this
    session's rules have been doing. Silent from a session nobody is
    deciding for."""
    decided = switch_report(state) if decided is None else decided
    rows = decided.get("rules") or ()
    if not decided["overrides"] and not rows:
        return
    where = f" ({decided['path']})" if decided["path"] else ""
    if decided["overrides"]:
        n = len(decided["overrides"])
        print(f"switch agent: {decided['policy']}{where} changed {n} "
              f"switch{'' if n == 1 else 'es'} for the last turn only")
        for row in decided["audit"]:
            changed = ", ".join(f"{k}={v}"
                                for k, v in sorted(row["then"].items()))
            print(f"  {row['id']} ({row['when']}): {changed}")
    else:
        print(f"switch agent: {decided['policy']}{where} changed nothing "
              f"on the last turn")
    if rows:
        print_rule_census(rows)


def route_report(state):
    """What the route policy has decided, and how often each rule has
    actually fired. Nothing at all from a session nobody is routing."""
    chooser = getattr(state, "route_policy", None)
    if chooser is None or not chooser.decides:
        return {}
    census = chooser.census() if hasattr(chooser, "census") else ()
    return {"policy": chooser.name,
            "path": getattr(chooser, "path", ""),
            "rules": [dict(row) for row in census]}


def print_route_audit(state, routed=None):
    """Every rule, how often it fired, and what its author expected.

    Printed whole rather than only when something fired, because a rule
    that has never fired is the finding: a threshold nobody watched is
    the way a decision layer quietly does nothing, and one session's
    counts are enough to see it.
    """
    routed = route_report(state) if routed is None else routed
    if not routed:
        return
    where = f" ({routed['path']})" if routed["path"] else ""
    print(f"route agent: {routed['policy']}{where}")
    print_rule_census(routed["rules"])
    for row in routed["rules"]:
        if row["feedback"]:
            print(f"    reads {', '.join(row['feedback'])}, which routing "
                  f"itself moves, without saying how stale a number it "
                  f"will act on")


def print_agent_stats(state, stats=None):
    """What this session has planned out rather than answered. Silent
    until it has planned something: a session that never ran a round has
    nothing to report that /roster does not already say."""
    stats = state.agent_stats if stats is None else stats
    if not stats["turns"]:
        return
    mean = stats["seconds"] / stats["turns"]
    unanswered = (f", {stats['failed']} unanswered" if stats["failed"]
                  else "")
    repairs = (f", {stats['protocol_failures']} plan repairs"
               if stats["protocol_failures"] else "")
    direct = (f", {stats['direct']} answered without helpers"
              if stats["direct"] else "")
    print(f"agent turns: {stats['turns']}, {stats['delegated']} of "
          f"{stats['pieces']} pieces handed out{unanswered}, "
          f"{mean:.1f}s mean{repairs}{direct} (agent_trace.jsonl has each "
          f"turn)")
    if stats["verdicts"]:
        print("  replies checked: " + ", ".join(
            f"{n} {verdict}" for verdict, n in stats["verdicts"].items()))


def build_stats(state):
    """Everything /stats knows, as data rather than as lines.

    The printer below renders it and nothing else assembles it, so a
    caller that is not a terminal reads exactly what the REPL shows.
    Values are raw here: the formatting, and the decision to leave a
    section out, both belong to the printer.
    """
    t = state.trie
    s = state.last_stats or {}
    kv = state.kvtrace
    ing = state.ingest.stats
    full = []
    for name, text in state.full_attachments.items():
        full.append({"name": name, "tokens": state.count_tokens(text)})
    cmap, cmap_total = conversation_map(t)
    limit = state.runner.input_budget() if state.runner else None
    return {
        "session": {"conversation_id": t.conversation_id,
                    "n_sentences": t.n_sentences, "n_alive": t.n_alive,
                    "n_masked": t.n_masked, "n_turns": t.n_turns,
                    "budget": state.budget,
                    "model": state.runner.alias if state.runner else None},
        "attachments": {"trie": list(t.attached_sources), "full": full},
        "conversation_map": {"lines": cmap, "total": cmap_total},
        "compression": s,
        "prompt": {"fixed_tokens": prompt_fixed_tokens(state),
                   "input_budget": limit},
        "switches": {"memory_floor": state.memory_floor,
                     "memory_hold": state.memory_hold,
                     "query_mass": state.query_mass,
                     "coverage_half_life": state.coverage_half_life,
                     "coverage_decay_docs": state.coverage_decay_docs,
                     "tail_exclude": state.tail_exclude,
                     "shift_damping": state.shift_damping,
                     "shift_query_boost": state.shift_query_boost,
                     "shift_margin": state.shift_margin,
                     "per_source_themes": state.per_source_themes,
                     "query_identifiers": state.query_identifiers,
                     "episode_gap": state.episode_gap,
                     "assistant_weight": state.assistant_weight,
                     "row_coverage": state.row_coverage,
                     "dedup_cos": state.dedup_cos,
                     "max_sentences": state.max_sentences,
                     "coverage_bounded": bool(
                         state.coverage_gc or state.coverage_max_keys
                         or state.coverage_half_life
                         or state.stable_coverage_keys)},
        "memory": {"n_near_dups": t.n_near_dups, "n_masked": t.n_capped,
                   "n_renewed": t.n_renewed},
        "delegations": state.delegation_stats,
        "rounds": state.agent_stats,
        "signals": signals_report(state),
        "routed": route_report(state),
        "decided": switch_report(state),
        "branches": state.last_branch_scores,
        "scoped": state.last_scope,
        "scope_census": (state.scope_stats if state.scope_mode != "off"
                         else None),
        "summary": state.last_summary,
        "summary_census": (state.summary_stats
                           if state.summary_mode != "off"
                           or state.summary_stats["summary"] else None),
        "in_view": getattr(state, "last_in_view", False),
        "when": state.last_when,
        "when_census": (state.when_stats if state.when_mode != "off"
                        or state.when_stats["asked"] else None),
        "gate": state.last_gate,
        "gate_census": (state.gate_stats if state.gate_mode != "off"
                        or state.gate_stats["asked"] else None),
        "hold": state.last_hold,
        "hold_census": (state.hold_stats if state.memory_hold is not None
                        or state.hold_stats["asked"] else None),
        "ingest": {"jobs": ing["jobs"], "busy_s": ing["busy_s"],
                   "failures": ing["failures"],
                   "pending": state.ingest.pending,
                   "sync": state.sync_ingest},
        "kv": {"last_event": kv.last_event, "totals": kv.totals,
               "reasoning_tokens": kv.reasoning_tokens},
        "workers": [{"name": h.name, "state": h.state, "calls": h.calls,
                     "mean_latency": h.mean_latency}
                    for h in state.worker_handles()]
        if state.roster is not None else None,
        "device": str(state.device),
    }


def print_stats(state, payload=None):
    """The /stats block, rendered from build_stats."""
    d = payload or build_stats(state)
    sess = d["session"]
    counted = (f"{sess['n_sentences']} sentences" if not sess["n_masked"]
               else f"{sess['n_alive']} of {sess['n_sentences']} "
                    f"sentences live")
    print(f"session {sess['conversation_id']!r}: {counted} over "
          f"{sess['n_turns']} turns, budget {sess['budget']:.0%}, "
          f"model {sess['model'] or 'none'}")
    files = d["attachments"]["trie"]
    if files:
        print(f"trie attachments ({len(files)}): {', '.join(files)}")
    if d["attachments"]["full"]:
        parts = [f"{a['name']} (~{a['tokens']} tok)" if a["tokens"]
                 else a["name"] for a in d["attachments"]["full"]]
        print(f"full-context attachments ({len(parts)}): {', '.join(parts)}")
    cmap = d["conversation_map"]["lines"]
    cmap_total = d["conversation_map"]["total"]
    if cmap:
        span = (f"all {cmap_total}" if len(cmap) == cmap_total
                else f"most recent {len(cmap)} of {cmap_total}")
        print(f"conversation map ({span} turns):")
        for line in cmap:
            print(f"  {line}")
    s = d["compression"]
    if s:
        trie_info = s.get("trie", {})
        print(f"last compression: theme coverage "
              f"{s.get('theme_coverage_pct', 0):.1%}, "
              f"{trie_info.get('n_nodes', '?')} nodes / "
              f"{trie_info.get('n_branches', '?')} branches")
    fixed = d["prompt"]["fixed_tokens"]
    if fixed is not None:
        limit = d["prompt"]["input_budget"]
        of = f" of {int(limit)} usable input tokens" if limit else ""
        print(f"prompt fixed cost: ~{fixed} tokens ahead of the "
              f"memory block{of}")
    sw = d["switches"]
    # reported from the switches, not last_stats: the setting is visible
    # even before the first compress of a session
    if sw["memory_floor"]:
        print(f"memory floor: {sw['memory_floor']} words"
              + (" - the last block was raised to it"
                 if s.get("word_budget_raised") else ""))
    # the last turn's own hold where it had one: a decision can set it
    # for a turn of a session launched without
    held_to = (d.get("hold") or {}).get("words") or sw["memory_hold"]
    for ln in hold_module.lines(held_to, d.get("hold")):
        print(ln)
    if sw["coverage_half_life"]:
        keys = s.get("coverage_keys")
        print(f"coverage decay: half-life "
              f"{sw['coverage_half_life']:g} turns"
              + (", attached files included" if sw["coverage_decay_docs"]
                 else "")
              + (f", {keys} theme keys tracked" if keys is not None
                 else ""))
    if sw["tail_exclude"]:
        n = s.get("tail_sent")
        print("tail exclusion: on"
              + (" - the last turn had no memory block, the recent messages "
                 "still hold every sentence" if d.get("in_view") else
                 f" - {n} tail-resident sentences left out last turn"
                 if n is not None else ""))
    else:
        print("tail exclusion: off this launch (--no-tail-exclude)")
    if sw["shift_damping"]:
        print(f"shift damping: x{sw['shift_damping']:g} stale-seed "
              f"scale on shift turns, query boost "
              f"x{sw['shift_query_boost']:g}")
    if s.get("coverage_seed_keys") is not None:
        print(f"coverage seed: {s['coverage_seed_matched']} of "
              f"{s['coverage_seed_keys']} carried-over keys matched "
              f"this turn's memory tree, {s['coverage_orphan_keys']} "
              f"orphaned (mass {s['coverage_orphan_mass']:g})")
    if s.get("coverage_persisted_orphans") is not None:
        print(f"coverage dict: {s['coverage_persisted_live']} live "
              f"keys, {s['coverage_persisted_orphans']} orphaned "
              f"({s['coverage_orphan_doc_keys']} from attachments, "
              f"mass {s['coverage_persisted_orphan_mass']:g})")
    if sw["per_source_themes"]:
        note = ""
        if s.get("theme_scope") == "source":
            note = (f" - last turn profiled {s.get('theme_sources')} "
                    f"sources, {s.get('theme_keywords_conv')} "
                    f"conversation theme keywords")
        print(f"theme scope: per-source (--per-source-themes){note}")
    if sw["query_mass"]:
        print(f"query mass: the question weighs {sw['query_mass']:g} times "
              "as much as all the themes together")
    if sw["query_identifiers"]:
        n = s.get("query_identifiers")
        print("query identifiers: on"
              + (f" - {n} identifier terms matched into the query "
                 "last turn" if n is not None else ""))
    if sw["episode_gap"]:
        n = s.get("episodes")
        print(f"episode gap: {sw['episode_gap']:g}h"
              + (f" - {n} episodes in memory last turn"
                 if n is not None else ""))
    if sw["assistant_weight"]:
        n = s.get("down_weighted_rows")
        print(f"assistant weight: x{sw['assistant_weight']:g} in the "
              f"theme profile"
              + (f" - {n} model-authored rows down-weighted last turn"
                 if n is not None else ""))
    if sw["row_coverage"]:
        n = s.get("coverage_rows")
        print("row-keyed coverage: on"
              + (f" - {n} rows carrying discount"
                 if n is not None else ""))
    # count read from the trie, not last_stats: suppression happens at
    # ingest, and a resumed session carries its count even when the
    # gate is off this launch
    n_near_dups = d["memory"]["n_near_dups"]
    if sw["dedup_cos"]:
        print(f"near-dup gate: skip conversation sentences at cos >= "
              f"{sw['dedup_cos']:g}; {n_near_dups} suppressed so far "
              f"(near_dups.jsonl has each one)")
    elif n_near_dups:
        print(f"near-dup gate: off this launch; {n_near_dups} "
              f"sentences suppressed earlier in this session")
    # same reason as the near-dup counter: masking happens at ingest,
    # so a resumed session reports its state even with the flag off
    n_renewed = d["memory"]["n_renewed"]
    n_masked = d["memory"]["n_masked"] - n_renewed
    if n_renewed:
        print(f"said again: {n_renewed} sentences moved to where they were "
              f"said last")
    if sw["max_sentences"]:
        note = ("" if sw["coverage_bounded"] else
                " - no coverage bound is on, so the theme keys those "
                "sentences left behind stay in the dictionary")
        print(f"session cap: {sw['max_sentences']} conversation "
              f"sentences kept, {n_masked} masked out of memory so "
              f"far{note}")
    elif n_masked:
        print(f"session cap: off this launch; {n_masked} sentences "
              f"masked earlier in this session")
    print_delegation_stats(state, d["delegations"])
    print_agent_stats(state, d["rounds"])
    print_switch_audit(state, d["decided"])
    print_route_audit(state, d.get("routed"))
    for ln in branch_lines(d.get("branches")):
        print(ln)
    for ln in scope_module.lines(d.get("scoped")):
        print(ln)
    for ln in scope_module.census_lines(d.get("scope_census")):
        print(ln)
    for ln in summary_module.lines(d.get("summary")):
        print(ln)
    for ln in summary_module.census_lines(d.get("summary_census")):
        print(ln)
    for ln in when_module.lines(d.get("when")):
        print(ln)
    for ln in when_module.census_lines(d.get("when_census")):
        print(ln)
    for ln in gate_module.lines(d.get("gate")):
        print(ln)
    for ln in gate_module.census_lines(d.get("gate_census")):
        print(ln)
    for ln in hold_module.census_lines(d.get("hold_census")):
        print(ln)
    if d["signals"]:
        print(f"signals: {d['signals']['lines']} turns recorded "
              f"({SIGNALS_NAME})")
    ing = d["ingest"]
    fail_note = (f", {ing['failures']} failed (ingest_failures.jsonl)"
                 if ing["failures"] else "")
    if ing["sync"]:
        print(f"ingest: synchronous (--sync-ingest) - {ing['jobs']} "
              f"jobs, {ing['busy_s']:.1f}s inline{fail_note}")
    else:
        print(f"ingest: background - {ing['jobs']} jobs, "
              f"{ing['busy_s']:.1f}s of encode kept off the prompt "
              f"path{fail_note}"
              + (f", {ing['pending']} in flight" if ing["pending"] else ""))
    if s.get("drift_cos") is not None:
        base = s.get("drift_ema")
        base_str = (f"{base:.3f}" if base is not None
                    else "n/a (first measure)")
        mark = ""
        if s.get("topic_shift"):
            mark = " - TOPIC SHIFT"
            if s.get("shift_damped"):
                mark += (f" ({s.get('shift_damped_keys', 0)} stale keys "
                         f"damped)")
        # margin always shown: detection runs even with damping off,
        # precisely so the margin can be tuned before trusting it
        print(f"topic drift: cos {s['drift_cos']:.3f} vs ema {base_str} "
              f"(margin {sw['shift_margin']:g}){mark}")
    last, totals = d["kv"]["last_event"], d["kv"]["totals"]
    if last:
        u, tot = last["usage"], totals
        print(f"kv ledger: turn {last['turn']} - "
              f"read {u['input_cached_tokens']}, write {u['input']}, "
              f"output {u['output']} tok | session totals "
              f"read {tot['input_cached_tokens']}, write {tot['input']}, "
              f"output {tot['output']}")
        if d["kv"]["reasoning_tokens"]:
            print(f"reasoning before the answer: "
                  f"{last.get('reasoning_tokens', 0)} tok | session total "
                  f"{d['kv']['reasoning_tokens']}, not part of output")
    apc = (last or {}).get("apc_cached_tokens")
    if apc is not None:
        n = (last or {}).get("apc_prompt_tokens") or 0
        print(f"APC: {apc}/{n} prompt tokens served from the engine's "
              f"prefix cache" + (f" ({apc / n:.0%})" if n else ""))
    elif (last or {}).get("engine_backend") == "vllm-serve":
        print("APC: the server reported no cache stats this turn - if "
              "this persists, start it with "
              "--enable-prompt-tokens-details (saltServe passes it)")
    if d["workers"] is not None:
        # reports what is already known: /roster probe and /worker probe
        # are what contact an endpoint, never /stats
        told = [f"{w['name']} {w['state']}"
                + (f" ({w['calls']} calls, {w['mean_latency']:.1f}s mean)"
                   if w["calls"] else "")
                for w in d["workers"]]
        print(f"workers: {len(told)} in the roster - {', '.join(told)}")
    if torch.cuda.is_available():
        dev = d["device"] if d["device"].startswith("cuda") else None
        print(f"GPU memory allocated ({d['device']}): "
              f"{torch.cuda.memory_allocated(dev) / 2**30:.2f} GiB")


def offload_status_line(result):
    usage = result.usage or {}
    counts = (f"{usage.get('prompt_tokens') or 0} in, "
              f"{usage.get('output_tokens') or 0} out")
    cached = usage.get("cached_tokens")
    if cached:
        counts += f" ({cached} cached)"
    head = f"  [{result.target}] {result.status}, {counts}, " \
           f"{result.seconds:.1f}s"
    return head if result.ok else f"{head}\n  {result.error}"


def warn_load_repair(trie, tokenizer, model, device):
    """Say what was put right as this session was read, and finish it."""
    r = getattr(trie, "load_repair", None)
    if not r:
        return
    parts = []
    if r["orphan_rows"]:
        parts.append(f"dropped {r['orphan_rows']} orphan embedding rows")
    if r["dropped_sentences"]:
        parts.append(f"removed {r['dropped_sentences']} sentences that were "
                     f"not saved whole")
    if r["lost_vectors"]:
        parts.append(f"computing the lost vectors of {r['lost_vectors']} "
                     f"sentences again")
    print(f"Session repaired on load: {' and '.join(parts)} "
          f"(details kept in load_repairs.jsonl).")
    trie.restore_vectors(tokenizer, model, device)


def take_in(trie, tokenizer, model, device):
    """Store what salt-mcp had taken on for this conversation when it was
    stopped, and leave it where it is when that fails."""
    try:
        with left_behind(trie) as rows:
            for ts, role, text, renew in rows:
                trie.add_turn(text, role=role, tokenizer=tokenizer,
                              model=model, device=device, filed_at=ts,
                              keep=keep_chat_unit if role == "user" else None,
                              renew=renew)
    except Exception as exc:
        print(f"note: messages another program had taken on for this "
              f"conversation wait in its folder and could not be stored now "
              f"({type(exc).__name__}: {exc}).")
        return
    if rows:
        print(f"note: stored {len(rows)} message(s) another program had "
              f"taken on for this conversation and not saved.")


def add_to_trie(state, text, role, source=None, origin=None, sentences=None,
                keep=None, save=True, context=None, filed_at=None, path=None):
    dedup_cos = state.dedup_cos
    if keep is None and role == "user" and state.short_turns != "off":
        keep = keep_chat_unit
        if (state.short_turns == "fuse" and context
                and context != NO_REPLY and acknowledgement_only(text)):
            text = fuse_with_question(text, context)
            # A fused ack quotes the SAME question on both sides, so "yes
            # [in reply to: Q]" and "no [in reply to: Q]" score near
            # identical. The near-dup gate would drop the reversal and keep
            # the opposite decision, so fused acks skip it.
            dedup_cos = None
    return state.trie.add_turn(text, role=role, tokenizer=state.bge_tok,
                               model=state.bge_model, device=state.bge_device,
                               source=source, origin=origin,
                               sentences=sentences, keep=keep,
                               dedup_cos=dedup_cos,
                               max_sentences=state.max_sentences, save=save,
                               filed_at=filed_at, path=path, renew=True)


def submit_ingest(state, text, role, save=True, context=None, origin=None,
                  filed_at=None):
    """Queue one side of an exchange for background ingest (inline under
    --sync-ingest, where a failure raises here)."""
    state.ingest.submit(lambda: add_to_trie(state, text, role, save=save,
                                            context=context, origin=origin,
                                            filed_at=filed_at),
                        label=f"{role}-message ingest", payload=text)


def submit_session_save(state):
    """One coalesced save per turn, queued FIFO behind the turn's
    encodes. A no-op when the trie is not dirty."""
    state.ingest.submit(
        lambda: state.trie.save() if state.trie.dirty else None,
        label="session save")


def submit_tail_save(state):
    """Queued FIFO behind the exchange's ingests, so tail.json can never
    hold a pair the trie has not absorbed."""
    snapshot = list(state.tail)
    state.ingest.submit(lambda: state.save_tail(snapshot),
                        label="tail save")


def report_ingest_failures(failures):
    # the worker never prints - failures surface here, at the next barrier
    for f in failures:
        print(f"[ingest] {failure_note(f)}")


def settle(state):
    """The barrier in front of every use of the trie: queued ingest done,
    and what another program saved in this conversation read in."""
    report_ingest_failures(state.ingest.drain())
    trie = state.trie
    known, first, joined = trie.n_sentences, trie.first_row, trie.joined
    if not trie.refresh():
        return
    if trie.load_repair:
        warn_load_repair(trie, state.bge_tok, state.bge_model,
                         state.bge_device)
    added = trie.n_sentences - known
    # rows of another program may stand before it, a wipe takes it away
    if known and (first[0] not in trie.texts if joined else
                  first not in zip(trie.texts, trie.timestamps)):
        mine = state.tail
        state.load_tail()
        if mine and state.tail == mine:     # written after the wipe
            state.save_tail([])
        state.tail = []
        state.load_full_attachments()
        print("note: another program wiped this conversation.")
    elif added > 0:
        print(f"note: another program added {added} sentence(s) to this "
              f"conversation.")


# a closed terminal, a plain kill, the quit key
LEAVE_SIGNALS = [getattr(signal, name) for name in
                 ("SIGHUP", "SIGTERM", "SIGQUIT") if hasattr(signal, name)]


def leave_on_signals():
    """End the ordinary way when the terminal is closed or the program is
    told to stop: the session is saved, and the servers it started stop
    with it. A signal somebody chose to ignore stays ignored, which is
    how a run under nohup outlives its terminal."""
    left = threading.Event()

    def leave(signum, frame):
        left.set()
        sys.exit(128 + signum)

    for sig in LEAVE_SIGNALS:
        if signal.getsignal(sig) is signal.SIG_DFL:
            signal.signal(sig, leave)

    # a signal that another thread takes, or that comes just before the
    # prompt waits for a key, is seen at that key only: it is sent again
    heard, told = os.pipe()
    os.set_blocking(told, False)
    prompt = threading.main_thread().ident

    def again():
        while (signum := os.read(heard, 1)[0]) not in LEAVE_SIGNALS:
            pass
        if not left.wait(0.2):
            signal.pthread_kill(prompt, signum)

    threading.Thread(target=again, daemon=True).start()
    signal.set_wakeup_fd(told, warn_on_full_buffer=False)


def close_ingest(state):
    """Drain and stop the worker at exit. Returns True when the queue
    finished cleanly, so the caller may trust `trie.dirty`."""
    try:
        settle(state)
        # boundary save: an error turn never queued its coalesced save
        submit_session_save(state)
    except RuntimeError:
        pass                            # already closed (repeat call)
    except KeyboardInterrupt:
        print("\n[ingest] interrupted before the final save was queued")
        return False
    try:
        report_ingest_failures(state.ingest.close())
        return True
    except KeyboardInterrupt:
        print(f"\n[ingest] interrupted - {state.ingest.pending} queued "
              f"job(s) still finishing on exit")
        return False


def saved_line(trie, closed):
    """The last line of a session: "saved" only when all of it is."""
    if closed and not trie.dirty:
        return f"Session saved under {trie.cache_dir}"
    n = trie.n_unsaved
    what = ("the last exchange may not have reached disk" if not n else
            f"{n} sentence{'s' * (n > 1)} of this conversation did not "
            f"reach disk")
    return f"warning: {what} under {trie.cache_dir} (see messages above)"


def ingest_doc(state, path):
    """Attach one file to the session. Returns why it could not be, None
    when its text is in memory."""
    p = Path(path).expanduser()
    if not p.is_file():
        print(f"No such file: {p}")
        return "no such file"
    try:
        text, n_pages = read_document(p)
    except ExtractionError as exc:
        print(exc)
        return str(exc)
    units = split_document_sentences(text)
    if len(units) >= 25:   # half a minute on a busy CPU
        print(f"Indexing {len(units)} sentences of {shown(p)} ...")
    had = state.trie.attached_sources
    info = add_to_trie(state, text, "doc", source=p.name, sentences=units,
                       keep=keep_rule(text), path=str(p.resolve()))
    name, added, gone = info["source"], info["added"], info["gone"]
    note_apart(state, had, name)
    if not added + gone:
        if info["kept"]:
            print(f"{name}: nothing has changed since it was attached.")
            return None
        print(f"{name}: no ingestible sentences - all "
              f"{info['filtered']} extracted units were filtered "
              f"(references/fragments).")
        return "no ingestible sentences"
    pages = f"{n_pages} pages, " if n_pages else ""
    if gone + info["kept"]:
        print(f"Updated {name}: {pages}{added} sentence{'s' * (added != 1)} "
              f"came, {gone} went and {info['kept']} stayed.")
    else:
        print(f"Attached {name}: {pages}{added} sentences "
              f"({info['filtered']} filtered) under its own branch; "
              f"{info['n_total']} total in session.")
        note_name(name, p)
    warn_prompt_budget(state)


def shown(path):
    """A file's name as text. An older system can leave bytes in it that
    are none, and neither a terminal nor a model takes those."""
    return path.name.encode("utf-8", "replace").decode()


def note_name(name, path):
    if name.endswith(f"/{shown(path)}"):
        print(f"note: another file named {shown(path)!r} is attached, so "
              f"this one is called {name!r}.")


def note_apart(state, had, name):
    """What an earlier version stored under a name with something else has
    a name of its own once one of the two is attached again."""
    apart = f"earlier/{name}"
    if apart not in had and apart in state.trie.attached_sources:
        print(f"note: what else was stored as {name!r} is called {apart!r} "
              f"now.")


def staged_files():
    if not FILES_DIR.is_dir():
        return []
    return sorted(p for p in FILES_DIR.iterdir()
                  if p.is_file() and p.suffix.lower() in FILE_SUFFIXES
                  and p.name != "README.md")


def unquoted(name):
    """A file name without the quotes or backslashes that a terminal puts
    around the spaces in it."""
    try:
        words = shlex.split(name)
    except ValueError:   # a quote in the name itself
        return name
    return words[0] if len(words) == 1 else name


def resolve_staged(name):
    """Bare names resolve ONLY in the staging dir (matching what the listing
    and TAB completion show); explicit paths must look like paths."""
    if "/" in name or name.startswith("~"):
        candidate = Path(name).expanduser()
    else:
        candidate = next((f for f in staged_files() if shown(f) == name),
                         FILES_DIR / name)
        if not candidate.is_file() and "." not in name:
            alt = FILES_DIR / (name + ".pdf")
            if alt.is_file():
                candidate = alt
    if candidate.is_file():
        return candidate
    plain = unquoted(name)
    return resolve_staged(plain) if plain != name else None


def list_staged(state):
    files = staged_files()
    if not files:
        print(f"No attachable files - drop .pdf/.html/.txt/.md into "
              f"{FILES_DIR}")
        return
    in_trie = set(state.trie.attached_sources)
    in_full = set(state.full_attachments)
    paths = state.trie.paths
    names = {path: name for name, path in paths.items()}
    for f in files:
        # a name without a path is from an earlier version
        name = names.get(str(f.resolve()), "" if f.name in paths else f.name)
        marks = (("*" if name in in_trie else " ")
                 + ("+" if name in in_full else " "))
        print(f" {marks} {shown(f)}  ({f.stat().st_size / 1024:.0f} KB)")
    print("   (* = in trie via salt@, + = full context via attach@)")


def handle_salt_at(state, line):
    """`salt@` lists the staging dir; `salt@<name>` ingests into the trie."""
    name = line[len("salt@"):].strip()
    if not name:
        list_staged(state)
        return
    candidate = resolve_staged(name)
    if candidate is None:
        print(f"No such file {name!r} - `salt@` lists what's in {FILES_DIR}")
        return
    ingest_doc(state, candidate)


def handle_attach_at(state, line):
    """`attach@<name>` keeps a file's WHOLE text in every prompt - the
    uncompressed, full-context counterpart of salt@."""
    name = line[len("attach@"):].strip()
    if not name:
        list_staged(state)
        return
    candidate = resolve_staged(name)
    if candidate is None:
        print(f"No such file {name!r} - `attach@` lists what's in {FILES_DIR}")
        return
    try:
        text, n_pages = read_document(candidate)
    except ExtractionError as exc:
        print(exc)
        return
    path, had = str(candidate.resolve()), state.trie.attached_sources
    name = state.trie.name_file(candidate.name, path, " ".join(text.split()))
    note_apart(state, had, name)
    replacing = name in state.full_attachments
    state.save_full_attachment(name, text)
    state.trie.paths[name], state.trie.dirty = path, True
    n_tok = state.count_tokens(text)
    pages = f"{n_pages} pages, " if n_pages else ""
    toks = f"~{n_tok} tokens" if n_tok is not None else f"{len(text)} chars"
    print(f"Attached {name} in full: {pages}{toks} - "
          f"included in every prompt from now on.")
    if replacing:
        print(f"note: replaced the previous full-context attachment named "
              f"{name!r}.")
    else:
        note_name(name, candidate)
    warn_prompt_budget(state)


def prompt_fixed_tokens(state):
    """Tokens the prompt spends before the memory block: the system
    message build_messages assembles (base prompt, instructions,
    inventory, attach@ full texts) plus the verbatim tail. The system
    part is tokenized once per model/attachment/instructions change and
    cached on state; the tail is small and recounted each call. None
    when no runner is loaded or tokenization fails."""
    if state.runner is None:
        return None
    instructions = load_instructions()
    inventory = attachment_inventory(state.trie, state.full_attachments)
    system = SYSTEM_PROMPT
    if instructions:
        system += "\n\n" + instructions
    if inventory:
        system += "\n\n" + inventory
    for name, text in state.full_attachments.items():
        system += (f"\n\nAttached document '{name}' (full text):"
                   f"\n---\n{text}\n---")
    key = (tuple(state.full_attachments.items()), instructions, inventory,
           state.runner.alias)
    if state._fixed_tokens_cache is None or \
            state._fixed_tokens_cache[0] != key:
        n = state.count_tokens(system)
        if n is None:
            return None
        state._fixed_tokens_cache = (key, n)
    fixed = state._fixed_tokens_cache[1]
    if getattr(state, "tools", None) is not None:
        fixed += state.tools.reserve(state.runner, state.tail)
    if not state.tail:
        return fixed
    tail_n = state.count_tokens("\n".join(m["content"] for m in state.tail))
    return None if tail_n is None else fixed + tail_n


def window_fit_tokens(state, user_line="", runner=None):
    """Tokens the window has left for the memory block after the fixed
    prompt, the user line and a reply reserve; None when no runner is
    loaded or the fixed cost is unknowable. ``runner`` is the model that
    answers when that is not the chat model."""
    if state.runner is None:
        return None
    limit = (runner or state.runner).input_budget()
    fixed = prompt_fixed_tokens(state)
    if not limit or fixed is None:
        return None
    line_tokens = state.count_tokens(user_line) or 0
    return int(limit) - fixed - MEMORY_CAP_RESERVE - line_tokens


def memory_word_cap(state, user_line=""):
    """Word ceiling for the memory block, or None when the cap is off or
    the inputs are unknowable. 'auto' fits the block to what the window
    has left and never exceeds MEMORY_CAP_AUTO_TOKENS, which also holds
    when no window is known; 'window' is the window fit alone; an
    integer cap converts that many tokens directly. Either way the
    token count becomes words via the session's measured tokens-per-word
    ratio, floored so the block never collapses to nothing."""
    cap = state.memory_cap
    if cap in (None, "off"):
        return None
    if cap == "auto":
        fit = window_fit_tokens(state, user_line)
        tokens = (MEMORY_CAP_AUTO_TOKENS if fit is None
                  else min(fit, MEMORY_CAP_AUTO_TOKENS))
    elif cap == "window":
        tokens = window_fit_tokens(state, user_line)
        if tokens is None:
            return None
    else:
        tokens = int(cap)
    words = int(tokens / max(state.tokens_per_word, 0.1))
    return max(words, MEMORY_CAP_FLOOR_WORDS)


def block_room(state, line, runner=None):
    """Tokens the memory block may take with its labels, or None where
    nothing bounds it. ``runner`` is the model that reads it when that
    is not the chat model."""
    cap = state.memory_cap
    if cap in (None, "off"):
        return None
    if cap not in ("auto", "window"):
        return int(cap)
    room = window_fit_tokens(state, line, runner)
    if cap == "auto":
        room = min(MEMORY_CAP_AUTO_TOKENS if room is None else room,
                   MEMORY_CAP_AUTO_TOKENS)
    return None if room is None else max(room, 1)


def fitted_block(state, kwargs, room, asked_at, searched=None):
    """A turn's selection, the block written from it and its tokens. The
    ceiling of a selection counts the words of its rows, and the labels
    of many short messages can take more room than those. A block over
    `room` tokens is selected again with fewer words, twice at most."""
    trie = state.trie
    for again in (True, True, False):
        comp = trie.compress(**kwargs)
        block = format_memory_block(trie, comp["selected_sent_idx"],
                                    state.turn_labels, state.conversation_map,
                                    asked_at, searched)
        tokens = state.count_tokens(block)
        words = sum(trie.n_words[i] for i in comp["selected_sent_idx"])
        if (not again or not room or not tokens or tokens <= room
                or words <= MEMORY_CAP_FLOOR_WORDS):
            return comp, block, tokens
        kwargs = dict(kwargs, max_words=max(
            int(0.95 * words * room / tokens), MEMORY_CAP_FLOOR_WORDS))


def block_words(state, line, sources):
    """How many words this turn's memory block may hold, when it searches
    the conversation and these files, or every file at None."""
    trie = state.trie
    words = sum(n for n, alive, source in zip(trie.n_words, trie.alive,
                                              trie.sources)
                if alive and (source is None or sources is None
                              or source in sources))
    cap = memory_word_cap(state, line)
    return min(int(words * state.budget), words if cap is None else cap)


def warn_prompt_budget(state):
    """Warn when the whole prompt - the fixed head plus the expected
    memory block - is headed past the model's usable input ceiling (the
    runner tail-truncates, and the head holds the instructions the
    memory-block labels depend on)."""
    if state.runner is None:
        return
    limit = int(state.runner.input_budget() or 0)
    if not limit:
        return
    fixed = prompt_fixed_tokens(state)
    if fixed is None:
        return
    if getattr(state, "tools", None) is not None:
        fixed -= state.tools.spare(state.runner, state.tail)
    cap_words = memory_word_cap(state)
    if cap_words is not None:
        mem_tokens = int(cap_words * state.tokens_per_word)
    else:
        mem_tokens = int(state.trie.live_words * state.budget
                         * state.tokens_per_word)
    total = fixed + mem_tokens
    if total <= limit:
        return
    dominant = ("the fixed prompt (attachments, instructions, tail)"
                if fixed >= mem_tokens else "the compressed memory block")
    print(f"warning: the prompt is headed for ~{total} tokens ({fixed} "
          f"fixed + ~{mem_tokens} memory block), over the model's usable "
          f"input ceiling ({limit} = context window minus reply headroom); "
          f"{dominant} dominates. Prompts will be tail-truncated and the "
          f"earliest content dropped - consider --memory-cap auto, salt@ "
          f"instead of attach@ for large files, or a longer-context model.")


def report_full_attachments(state):
    """Name the files a resumed session puts in every prompt again."""
    if state.full_attachments:
        print(f"Restored {len(state.full_attachments)} full-context "
              f"attachment(s): {', '.join(state.full_attachments)}")
        warn_prompt_budget(state)


def switch_model(state, name):
    try:
        cfg = with_reply_limit(resolve_model(name), state.max_new_tokens)
    except RegistryError as exc:
        print(exc)
        return
    if (state.runner is not None and cfg["alias"] == state.runner.alias
            and not getattr(state.runner, "dead", False)):
        print(f"{cfg['alias']} is already active.")
        return
    if state.backend == "vllm-serve":
        print(f"The vllm-serve backend connects to one server per launch. "
              f"Start saltServe {cfg['alias']} on another port and relaunch "
              f"saltChat with --server-url pointing at it.")
        return
    if not cfg.get("downloaded", True):
        print(missing_weights(cfg))
        return
    prev_cfg = state.runner.cfg if state.runner is not None else None
    if state.runner is not None:
        state.runner.unload()  # free before load: never two LLMs on the GPU
    state.runner = None
    try:
        state.runner = make_runner(cfg, device=state.device,
                                   backend=state.backend,
                                   **state.backend_opts)
        state.tokens_per_word = TOKENS_PER_WORD_SEED
        warn_prompt_budget(state)  # new model may have a smaller window
        tool_notice(state)
        return
    except (Exception, KeyboardInterrupt) as exc:
        support.report_failure(cfg, exc, state.backend)
        if state.runner is not None:    # a key pressed right after it loaded
            state.runner.unload()
            state.runner = None
    # out here the error is gone, and with it what the failed load held
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if prev_cfg is None or prev_cfg["alias"] == cfg["alias"]:
        print("No model loaded - use /model <name> when ready.")
        return
    print(f"Reloading previous model {prev_cfg['alias']} ...")
    try:
        state.runner = make_runner(prev_cfg, device=state.device,
                                   backend=state.backend,
                                   **state.backend_opts)
    except (Exception, KeyboardInterrupt) as exc:
        print(support.failure_line(prev_cfg["alias"], exc))
        print("No model loaded - use /model <name> when ready.")


def warn_unloadable(config, backend):
    hint = support.load_hint(config, backend)
    if hint:
        print(f"warning: {hint} Registering it anyway.")


def scope_command(state, rest):
    """`/scope` shows the setting. `/scope auto` hands the choice to the
    rule, `/scope off` searches every file, and `/scope <file>[,<file>]`
    names the attached files to search until the next /scope. An
    unknown name lists what is attached and changes nothing."""
    attached = state.trie.attached_sources
    if not rest:
        if state.scope_mode == scope_module.NAMED:
            names = ", ".join(repr(n) for n in sorted(state.scope_names))
            return f"scope: named by hand, {names}"
        return f"scope: {state.scope_mode}"
    arg = " ".join(rest)
    if arg.lower() in scope_module.MODES:
        state.scope_mode, state.scope_names = arg.lower(), None
        return f"scope: {state.scope_mode}"
    whole = arg if arg in attached else unquoted(arg)
    parts = arg.split(",") if "," in arg else arg.split()
    names = ({whole} if whole in attached else
             {unquoted(p.strip()) for p in parts if p.strip()})
    unknown = sorted(names - set(attached))
    if unknown:
        listing = ", ".join(repr(a) for a in attached) or "nothing"
        return (f"No attached file named "
                f"{', '.join(repr(u) for u in unknown)}. Attached: "
                f"{listing}. Scope unchanged.")
    state.scope_mode, state.scope_names = scope_module.NAMED, names
    return (f"scope: named by hand, "
            f"{', '.join(repr(n) for n in sorted(names))}")


def summary_command(state, rest):
    """`/summary` shows the setting. `/summary auto` reads the wording,
    `/summary off` never does, and `/summary next` marks the next turn
    that selects from memory as a summary ask whatever it says."""
    if not rest:
        marked = ", the next turn is marked" if state.summary_next else ""
        return f"summary: {state.summary_mode}{marked}"
    arg = rest[0].lower()
    if arg in summary_module.MODES:
        state.summary_mode = arg
        return f"summary: {arg}"
    if arg == "next":
        state.summary_next = True
        return "summary: the next turn selects as a summary ask"
    return "Usage: /summary [auto|off|next]"


def gate_command(state, rest):
    """`/gate` shows the setting. `/gate auto` asks the chat model before
    each turn whether the request needs memory, and `/gate off` always
    searches."""
    if not rest:
        return f"search gate: {state.gate_mode}"
    arg = " ".join(rest).lower()
    if arg not in gate_module.MODES:
        return f"search gate: {arg!r} is not one of {', '.join(gate_module.MODES)}"
    state.gate_mode = arg
    return f"search gate: {state.gate_mode}"


def gate_notes(state):
    """What a session asking the gate question should know about its
    chat model, said once per model."""
    cfg = state.runner.cfg
    alias = state.runner.alias
    if getattr(state.runner, "gate_probe", None) is None:
        note = ("search gate: this backend cannot score the answer, so every "
                "turn searches (--backend vllm-serve can)")
    elif not gate_module.calibrated(cfg):
        note = (f"search gate: the threshold was set on "
                f"{gate_module.CALIBRATED}, not on {alias}")
    else:
        return
    if (alias, note) not in state.gate_warned:
        state.gate_warned.add((alias, note))
        print(note)


def when_command(state, rest):
    """`/when` shows the setting. `/when auto` reads the time off each
    question, `/when off` searches every row, and `/when <time>` pins a
    window, a day, a month, a year or a span such as "last week", for
    every turn until the next /when."""
    if not rest:
        if state.when_pinned is not None:
            return (f"time window: pinned, "
                    f"{pinned_label(state, state.when_pinned)}")
        return f"time window: {state.when_mode}"
    arg = " ".join(rest)
    if arg.lower() in when_module.MODES:
        state.when_mode, state.when_pinned = arg.lower(), None
        return f"time window: {state.when_mode}"
    # "2024" and "March to May" are times here, though not in a sentence
    for words in (arg, f"in {arg}"):
        try:
            label = when_module.parse(words) and pinned_label(state, words)
        except (OverflowError, ValueError):     # "99999999 days ago"
            label = None
        if label:
            state.when_pinned = words
            return f"time window: pinned, {label} until the next /when"
    return (f"Could not read a time in {arg!r}: say a day, a month, a "
            f"year, or a span such as 'last week'. Time window unchanged.")


def pinned_label(state, words):
    """A time to pin as it was typed, and what it is right now."""
    years = when_module.years_of(state.trie) or [time.localtime().tm_year]
    w = when_module.window(when_module.parse(words), years[0])
    label = w[2] if w else "a day that year lacks"
    return label if label.lower() == words.lower() else f"{words} ({label})"


def handle_command(line, state):
    """Dispatch a slash command. Returns False to exit the REPL."""
    parts = line.split()
    cmd, rest = parts[0].lower(), parts[1:]
    if cmd in TASK_COMMANDS:
        # a task keeps its line breaks
        rest = line.split(None, 1)[1:]
        if cmd == "/offload" and rest and rest[0].startswith("@"):
            rest = rest[0].split(None, 1)

    if cmd in ("/exit", "/quit", "/q"):
        return False
    if cmd == "/help":
        print(HELP)
    elif cmd == "/model":
        if not rest:
            print_models(active=state.runner.alias if state.runner else None)
        else:
            switch_model(state, rest[0])
    elif cmd == "/add":
        try:    # a folder can have spaces, and a refusal names --alias
            rest = [w for w in shlex.split(line)[1:] if w != "--alias"]
        except ValueError:      # a quote in the name itself
            pass
        if not rest:
            print("Usage: /add <hf_id or folder> [alias]")
        else:
            try:
                cfg = register_model(
                    rest[0], alias=rest[1] if len(rest) > 1 else None,
                    on_config=lambda c: warn_unloadable(c, state.backend))
                print(f"Registered {cfg['hf_id']} as {cfg['alias']!r}.")
            except RegistryError as exc:
                print(exc)
    elif cmd == "/roster":
        if rest[1:2] == ["--deep"] or (rest[:1] == ["probe"]
                                       and "--deep" in rest):
            deep_probe_command(state, [a for a in rest[2:] if a != "--deep"])
        elif rest and rest[0].lower() != "probe":
            print("Usage: /roster [probe [--deep NAME]]")
        elif rest and state.roster is None:
            print_roster(None, personas=state.personas)
        else:
            handles = state.worker_handles()
            if rest:
                print(f"Probing {len(handles)} roster "
                      f"entr{'y' if len(handles) == 1 else 'ies'} ...")
                for handle in handles:
                    handle.probe()
            print_roster(state.roster,
                         {h.name: h.probe_result for h in handles},
                         state.personas)
    elif cmd == "/worker":
        worker_command(state, rest)
    elif cmd in ("/offload", "/offload!"):
        offload_command(state, rest, again=cmd.endswith("!"))
    elif cmd == "/agent":
        agent_turn(state, rest)
    elif cmd == "/mcp":
        mcp_command(state, rest)
    elif cmd == "/doc":
        if not rest:
            print("Usage: /doc <path>")
        else:
            path = line.split(None, 1)[1].strip()
            if not Path(path).expanduser().is_file():
                path = unquoted(path)
            ingest_doc(state, path)
    elif cmd == "/budget":
        try:
            val = normalize_budget(float(rest[0]))
        except (IndexError, ValueError):
            val = None
        if val is None:
            print("Usage: /budget <pct>   e.g. /budget 0.3 or /budget 30")
            return True
        state.budget = val
        print(f"Memory budget set to {val:.0%}.")
    elif cmd == "/scope":
        print(scope_command(state, rest))
    elif cmd == "/summary":
        print(summary_command(state, rest))
    elif cmd == "/when":
        print(when_command(state, rest))
    elif cmd == "/gate":
        print(gate_command(state, rest))
    elif cmd == "/stats":
        print_stats(state)
    elif cmd == "/new":
        cid = " ".join(rest) or fresh_conversation_id()
        if not valid_session_id(cid):
            print("A session id is at most 255 letters, digits, '.', '_' "
                  "and '-', and starts with a letter or a digit.")
            return True
        try:
            trie = state.new_trie(cid)
        except Exception as exc:
            print(f"Could not open session {cid!r}: {exc}")
            return True
        print(f"{'Resumed' if trie.is_loaded else 'Started'} session {cid!r}.")
        warn_load_repair(trie, state.bge_tok, state.bge_model,
                         state.bge_device)
        take_in(trie, state.bge_tok, state.bge_model, state.bge_device)
        report_full_attachments(state)
    elif cmd == "/clear":
        cid = state.trie.conversation_id
        target = state.trie.cache_dir.resolve()
        if SESSIONS_DIR.resolve() not in target.parents:
            print(f"Refusing to wipe {target}: not under {SESSIONS_DIR}.")
            return True
        left = wipe_session(target)
        state.new_trie(cid, save_old=False)
        print(f"Session {cid!r} wiped." if not left else
              f"Session {cid!r} was not wiped: {len(left)} file(s) in "
              f"{target} could not be deleted.")
    else:
        print(f"Unknown command {cmd!r} - /help lists commands.")
    return True


def build_switch_policy(args):
    """Who decides this session's switches, from what it was launched
    with. Nobody unless both halves are there: the switch turns the
    layer on and the file is what it would decide by, and one without
    the other decides nothing rather than guessing."""
    if not getattr(args, "switch_agent", False):
        if getattr(args, "switch_rules", None):
            print("--switch-rules is only read with --switch-agent, so its "
                  "rules decide nothing in this session.")
        return policy.NullPolicy()
    if getattr(args, "switch_policy", "rule") == "model":
        return orchestrator.ModelPolicy()
    path = getattr(args, "switch_rules", None)
    if not path:
        print("--switch-agent needs --switch-rules FILE to decide by, so "
              "this session selects under its own settings.")
        return policy.NullPolicy()
    examples = getattr(args, "switch_rules_allow_examples", False)
    loaded = rules.load(path, allow_examples=examples)
    n = sum(1 for rule in loaded if rule.example)
    if n:
        print(f"--switch-rules-allow-examples: {n} unproven "
              f"{'rule' if n == 1 else 'rules'} from {path} will decide "
              f"this session's switches.")
    if not loaded:
        print(f"{path} has no rules in it, so this session selects under "
              f"its own settings.")
    return rules.RulePolicy(loaded, path)


def build_route_policy(args):
    """Who decides which turns are planned, from what this session was
    launched with. Nobody unless every half is there: something that
    plans turns, the switch that decides which of them, and something to
    decide by. A missing half says so and leaves the session as it
    was, the way the switch policy handles its own."""
    if not getattr(args, "route_agent", False):
        if getattr(args, "route_rules", None):
            print("--route-rules is only read with --agent --route-agent, "
                  "so its rules decide nothing in this session.")
        return route.NullRoute()
    if not getattr(args, "agent", False):
        print("--route-agent decides which of --agent's turns are worth "
              "planning, and this session was not launched with --agent, so "
              "nothing is routed. The whole recipe is: saltChat --agent "
              "--route-agent --route-rules FILE")
        return route.NullRoute()
    if getattr(args, "route_policy", "rule") == "model":
        return route.ModelRoute()
    path = getattr(args, "route_rules", None)
    if not path:
        print("--route-agent needs --route-rules FILE to decide by, so "
              "this session plans every turn a worker is ready for.")
        return route.NullRoute()
    examples = getattr(args, "route_rules_allow_examples", False)
    loaded = route_rules.load(path, allow_examples=examples)
    n = sum(1 for rule in loaded if rule.example)
    if n:
        print(f"--route-rules-allow-examples: {n} unproven "
              f"{'rule' if n == 1 else 'rules'} from {path} will decide "
              f"which of this session's turns are planned.")
    if not loaded:
        print(f"{path} has no rules in it, so this session plans every "
              f"turn a worker is ready for.")
    return route_rules.RouteRulePolicy(loaded, path)


def turn_switches(state):
    """What this turn selects under, what a policy changed about it, and
    why.

    The session's own settings are read fresh every turn, so nothing a
    policy decided last turn survives into this one. A session with the
    default policy is not asked at all and does not pay for the
    snapshot.
    """
    values = {name: getattr(state, name) for name in policy.KWARGS}
    chooser = getattr(state, "switch_policy", None)
    if chooser is None or not chooser.decides:
        return values, {}, ()
    overrides = policy.check(chooser.decide(snapshot(state)))
    if overrides:
        # the conflict pairs are refused where they would actually
        # combine: a rule set and a proposal are each checked alone, but
        # only the merge with the session's own settings says whether
        # this turn would run two switches known to cancel. A decision
        # that creates such a pair is dropped whole and the session's
        # settings stand; a session already launched with both is its
        # owner's call and not the policy's to repair
        merged_why = _conflicted({**values, **overrides})
        if merged_why and not _conflicted(values):
            return values, {}, ({"id": "conflict-guard",
                                 "when": merged_why, "then": {}},)
    values.update(overrides)
    return values, overrides, chooser.explain()


def _conflicted(switch_values):
    """The reason these switches cannot run together, or None."""
    try:
        rules.guard_overrides(dict(switch_values))
        return None
    except rules.RuleError as exc:
        return str(exc)


SIGNALS_NAME = "signals.jsonl"


def record_signals(state):
    """One line of what this session now reports about itself.

    The same closed set a decision is allowed to read, written after the
    turn it describes, so a conversation can be studied afterwards
    without a driver standing in for the session. Off unless asked for:
    a signal nobody reads is a file that grows every turn.
    """
    if not getattr(state, "log_signals", False):
        return
    row = {"schema": snapshot_module.SCHEMA, "turn": state.trie.n_turns}
    row.update(snapshot(state))
    try:
        with open(Path(state.trie.cache_dir) / SIGNALS_NAME, "a",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
    except OSError as exc:
        # a record nobody can write is worth one line, never the turn
        print(f"[signals] this turn was not recorded: {exc}")


def signals_report(state):
    """How much of itself this session has written down, or nothing when
    it was never asked to."""
    if not getattr(state, "log_signals", False):
        return None
    path = Path(state.trie.cache_dir) / SIGNALS_NAME
    try:
        lines = sum(1 for line in path.read_text(
            encoding="utf-8").splitlines() if line.strip())
    except OSError:
        lines = 0
    return {"lines": lines, "file": str(path)}


def turn_switch_values(state):
    """What the turn now running decided its memory switches should be,
    or None outside a turn.

    A round's pieces are selected inside the turn that planned them, so
    they read this and select the way that turn selected. A delegation
    that belongs to no turn, which is every `/offload` typed at the
    prompt, finds None and selects under the session's own settings, as
    every delegation did before a turn could decide anything.
    """
    return getattr(state, "turn_switches", None)


def branch_query(state, line, switches):
    """This turn's branch scores, None when the session was not asked for
    them, and the question's vector, None when the line holds no query.
    The vector goes on to the time window and the compressor, so a turn
    pays the encoder once. The words of the whole message count, and with
    a text beside the question the vector leans to the question."""
    query = line.strip()
    if not query:
        return None, None
    if switches["query_mass"]:
        query = state.trie.plain_query(query)
    vec = embed_query(query, state.bge_tok, state.bge_model,
                      state.bge_device)
    asked = search_part(query)
    if asked is not None:
        vec = TEXT_SHARE * vec + embed_query(
            asked, state.bge_tok, state.bge_model, state.bge_device)
        vec = vec / math.sqrt(vec @ vec)
    if not (state.branch_stats or state.scope_mode != "off"):
        return None, vec
    keywords = extract_query_keywords(query)
    if switches["query_identifiers"]:
        keywords |= extract_query_identifiers(query)
    rows = state.trie.branch_scores(vec, keywords,
                                    extract_proper_nouns_in_query(query))
    return rows, vec


def branch_lines(rows):
    """The /stats lines for one turn's branch scores; nothing when the
    session does not report them."""
    if rows is None:
        return []
    lines = ["branches (the last query against each branch of the trie):"]
    for r in rows:
        assert tuple(r) == BRANCH_KEYS
        name = "conversation" if r["name"] is None else f"file {r['name']!r}"
        lines.append(f"  {name}: {r['rows']} rows, {r['words']} words, "
                     f"centroid {r['centroid']:.3f}, peak {r['peak']:.3f}, "
                     f"terms {r['terms']}, names {r['names']}")
    if len(lines) == 1:
        lines.append("  (no living rows at the last query)")
    return lines


def scope_extra(state):
    """This turn's scope, as kvtrace keys. Empty on a turn that was not
    scoped, so the event keeps exactly the shape it has always had."""
    rec = state.last_scope
    if not rec or rec["note"]:
        return {}
    return {"scope_kept": list(rec["kept"]), "scope_out": len(rec["out"]),
            "scope_words": rec["words"]}


def summary_extra(state):
    """The two values a summary turn selected under, for the ledger;
    nothing on an ordinary turn, so the event keeps its shape."""
    rec = state.last_summary
    if not rec:
        return {}
    return {"summary_themes": rec["themes"], "summary_lam": rec["lam"]}


def when_extra(state):
    """The window a turn searched, for the ledger; nothing on a turn
    without one, so the event keeps its shape."""
    rec = state.last_when
    if not rec or rec["note"]:
        return {}
    return {"when_label": rec["label"], "when_rows_out": rec["rows_out"]}


def gate_extra(state):
    """The search decision a turn made, for the ledger; nothing on a turn
    that asked nothing, so the event keeps its shape."""
    rec = state.last_gate
    if not rec:
        return {}
    return {"gate_mode": rec["mode"], "gate_fired": rec["fired"],
            "gate_p_skip": rec["p_skip"], "gate_seconds": rec["seconds"],
            "gate_error": rec["error"]}


def hold_extra(state):
    """What a held turn was held to and on what evidence, for the ledger;
    nothing on a turn that was not held, so the event keeps its shape."""
    rec = state.last_hold
    if not rec or not rec["held"]:
        return {}
    return {"hold_words": rec["words"], "hold_top3": rec["top3"],
            "hold_match": rec["match"]}


def compress_kwargs(state, line, excl, switches, query_embedding=None,
                    scope_sources=None, theme_percentile=None, lam=None,
                    hold_ok=True):
    """Everything this turn asks the compressor for. Assembled in one
    place so what a turn selects under is a thing that can be read,
    decided about and pinned, rather than a call site. A fraction of a
    short file holds none of its lines, so a turn has room for the one
    closest to the question."""
    selection = policy.selection_kwargs(switches.__getitem__)
    if query_embedding is not None:
        selection["memory_floor"] = max(
            selection["memory_floor"] or 0,
            state.trie.closest_words(query_embedding, attached=True)) or None
    return {"query": line,
            "budget_pct": state.budget,
            "tokenizer": state.bge_tok,
            "model": state.bge_model,
            "device": state.bge_device,
            **selection,
            "max_words": memory_word_cap(state, line),
            "hold_ok": hold_ok,
            "query_embedding": query_embedding,
            "scope_sources": scope_sources,
            "theme_percentile": theme_percentile,
            "lam": lam,
            "defer_commit": True,
            "exclude_sent_idx": excl}


# what stands among the recent messages for a reply that came to nothing
NO_REPLY = "(The reply was cut off before it began.)"
THINK_HINT = ("note: the reply ended inside its reasoning, so it was not "
              "kept - raise {knob}{toggle}")
THINK_TOGGLE = (" or set gen.chat_template_kwargs {{\"enable_thinking\": "
                "false}} in the {alias} registry entry")
WORKER_THINK_TOGGLE = ' or say "think": false there'
LIMIT_HINT = ("note: the reply stopped at its limit of {limit} tokens - ask "
              "for the rest, or raise {knob}")


def limit_knob(worker=None):
    """What raises the limit of a reply: the flag for the chat model, the
    roster entry for a worker."""
    return ("--max-new-tokens" if worker is None
            else f"max_tokens of {worker!r} in the roster")


def with_reply_limit(cfg, limit):
    """A registry entry whose replies may run to ``limit`` tokens."""
    if limit is None:
        return cfg
    return {**cfg, "gen": {**(cfg.get("gen") or {}), "max_new_tokens": limit}}


def template_render(state, runner, off=False, gen=None):
    """The fixed probe as this runner's template renders it, with
    thinking asked off when ``off``. ``gen`` is what the call itself
    asked for. Rendered once per tokenizer and settings."""
    tok = getattr(runner, "tokenizer", None)
    if tok is None:
        return None
    kwargs = {**((getattr(runner, "cfg", None) or {}).get("gen") or {}),
              **(gen or {})}.get(TEMPLATE_KEY)
    if off:
        kwargs = dict(kwargs or {}, **{thinking.KEY: False})
    try:
        seen = state.think_opened.setdefault(tok, {})
    except TypeError:
        seen = {}
    key = json.dumps(kwargs, sort_keys=True, default=str)
    if key not in seen:
        seen[key] = render_prompt(tok, list(thinking.PROBE), kwargs)[0]
    return seen[key]


def template_opened(state, runner, gen=None):
    """Whether this runner's template opens a think block in front of
    the reply."""
    text = template_render(state, runner, gen=gen)
    return text is not None and thinking.opens_thinking(text)


# what a terminal obeys rather than shows, apart from line breaks and tabs
CONTROL_CODES = dict.fromkeys([*range(9), *range(11, 32), *range(127, 160)])


def printable(text):
    """A model's words without control codes, which can clear the screen
    or write to the clipboard of the person reading."""
    return text.translate(CONTROL_CODES)


def chat_turn(state, line, reply_fn=None, reply_model_id=None,
              reply_tokenizer=None, reply_label=None, filed_at=None,
              reply_runner=None, reply_gen=None):
    """One turn of the conversation, from the question to what is kept.

    ``reply_fn(state, messages, memory_block)`` yields the answer's text
    pieces in place of the chat model, and the other three say who to
    stamp the turn with. All four None is the ordinary turn, unchanged
    down to the bytes of the prompt: the seam exists so another model
    can answer inside this session without the session becoming a
    different thing for that turn. ``filed_at`` (epoch seconds) is
    stamped on both sides of the exchange in memory in place of the
    ingest moment, for replays of conversations that really happened
    at another time, and is the turn's own time for the window it
    searches and the ages it is shown. ``reply_runner`` is the runner
    behind ``reply_fn``, whose template decides, under the call's own
    settings in ``reply_gen``, whether the reply began inside a think
    block.
    """
    if state.runner is None:
        print("No chat model loaded - /model <name> to load one.")
        return
    # barrier: this turn's trie reads need the previous turn's ingest done
    settle(state)
    ts_start = datetime.now().isoformat(timespec="seconds")
    asked_at = time.time() if filed_at is None else filed_at
    # trie holds turns 1..N-1 here (this message is added after generation):
    # the verbatim tail covers recent turns, the trie covers older ones
    # (selection honors that division while a sentence still rides in
    # the tail, unless --no-tail-exclude)
    memory_block, selected_idx, drift_extra, commit = "", [], None, None
    # cleared per turn: a decision belongs to the turn it was made for,
    # and a turn with nothing to select makes none
    state.last_overrides, state.last_audit = {}, ()
    state.turn_switches = None
    state.last_branch_scores = state.last_scope = state.last_summary = None
    state.last_when = state.last_gate = state.last_hold = None
    state.last_end = None
    state.last_in_view = False
    skipped = False
    if state.trie.n_sentences > 0:
        switches, state.last_overrides, state.last_audit = turn_switches(state)
        # what anything this turn does inside itself selects under. A
        # round's pieces read it; a delegation belonging to no turn
        # finds None here and selects under the session's own settings
        state.turn_switches = switches
        excl = (tail_resident_sent_idx(state.trie, state.tail)
                if switches["tail_exclude"] else None)
        if excl and not rows_left(state.trie, excl, None):
            excl = set()
            if recent_is_all(state, line, asked_at, reply_runner):
                skipped = state.last_in_view = True
                state.summary_next = False
        own = reply_fn in (None, getattr(state, "pending_tools", None))
        if state.gate_mode != "off" and own and not skipped:
            gate_notes(state)
            try:
                skipped, state.last_gate = gate_module.decide(
                    state.gate_mode, line, state.runner)
            except KeyboardInterrupt:
                state.turn_switches = state.pending_route = None
                raise
            gate_module.count(state.gate_stats, state.last_gate)
        if skipped:
            state.last_stats = None
            state.last_overrides, state.last_audit = {}, ()
    if state.trie.n_sentences > 0 and not skipped:
        rows, q_vec = branch_query(state, line, switches)
        asked = f"{asked_part(line)} {dated_part(line)}"
        scope_sources, scope_note = scope_module.decide(
            state.scope_mode, rows, state.scope_margin,
            state.scope_peak_margin, state.scope_names,
            state.trie.attached_sources)
        # a summary of a time wants that time alone
        strict = state.summary_next or summary_module.is_summary_ask(asked)
        held, when_rec = when_module.decide(
            state.when_mode, dated_part(line), state.trie, anchor=asked_at,
            pinned=state.when_pinned, vector=None if strict else q_vec,
            hidden=excl or (), budget=block_words(state, line, scope_sources))
        if held and excl and not rows_left(state.trie, excl | held,
                                           scope_sources):
            excl = set()    # a time all on the screen is still the one asked
        n_tail = None if excl is None else len(excl)
        if held:
            excl = set(excl or ()) | held
        state.last_when = when_rec
        if state.when_mode != "off" or state.when_pinned is not None:
            when_module.count(state.when_stats, when_rec)
        state.last_branch_scores = rows if state.branch_stats else None
        summary_on, summary_why = summary_module.decide(
            state.summary_mode, asked, state.summary_next)
        state.summary_next = False
        knobs = ((state.summary_themes, state.summary_lam) if summary_on
                 else (None, None))
        hold_ok, hold_why = hold_module.may_hold(
            line, summary=summary_on,
            windowed=bool(held or (when_rec and when_rec["rows_near"])),
            named=state.scope_mode == scope_module.NAMED)
        comp, memory_block, n_blk = fitted_block(
            state, compress_kwargs(state, line, excl, switches, q_vec,
                                   scope_sources, *knobs, hold_ok=hold_ok),
            block_room(state, line, reply_runner), asked_at,
            when_rec if held else None)
        selected_idx = comp["selected_sent_idx"]
        commit = comp.get("commit")
        state.last_stats = dict(comp["stats"], tail_sent=n_tail)
        state.last_hold = hold_module.record(switches["memory_hold"],
                                             comp["stats"], hold_why)
        hold_module.count(state.hold_stats, state.last_hold)
        state.last_scope = scope_module.record(
            state.scope_mode, rows, scope_sources, scope_note, comp["stats"],
            state.trie.attached_sources)
        if state.scope_mode != "off" and rows is not None:
            scope_module.count(state.scope_stats, state.last_scope)
        state.last_summary = summary_module.record(summary_on, summary_why,
                                                   comp["stats"])
        if state.summary_mode != "off" or summary_on:
            summary_module.count(state.summary_stats, state.last_summary)
        if n_blk:
            tpw = n_blk / max(1, count_words(memory_block))
            state.tokens_per_word = (TPW_EMA_ALPHA * tpw
                                     + (1 - TPW_EMA_ALPHA)
                                     * state.tokens_per_word)
        # additive ledger fields; only on turns where detection actually ran
        if comp["stats"].get("drift_cos") is not None:
            drift_extra = {"drift_cos": comp["stats"]["drift_cos"],
                           "topic_shift": bool(comp["stats"].get("topic_shift"))}
    if not memory_block and when_module.names_day(dated_part(line)):
        memory_block = f"({block_opening(asked_at)})"

    inventory = attachment_inventory(state.trie, state.full_attachments)
    # unconditional: gating this on memory/attachments flips the system
    # prompt after turn 1 and invalidates the whole KV prefix
    instructions = load_instructions()
    # this turn's trie reads are done, so the user line encodes while
    # the model generates (sync mode keeps the post-reply position below)
    if not state.sync_ingest:
        submit_ingest(state, line, "user", save=False,
                      context=state.tail[-1]["content"] if state.tail
                      else None, filed_at=filed_at)
    messages = build_messages(memory_block, state.tail, line,
                              state.full_attachments, inventory, instructions)
    # cleared per turn so an interrupt before tokenization can't record the
    # previous turn's prompt size for this one
    state.runner.last_prompt_tokens = None
    state.runner.last_engine_stats = None
    print(f"{reply_label or state.runner.alias}> ", end="", flush=True)
    pieces = []
    interrupted = False
    gen_ok = False
    stream = (reply_fn(state, messages, memory_block) if reply_fn is not None
              else state.runner.stream_chat(messages))
    try:
        for piece in map(printable, stream):
            print(piece, end="", flush=True)
            pieces.append(piece)
        gen_ok = True
    except KeyboardInterrupt:
        # an interrupt produced real partial output that is ingested
        # below, so its bookkeeping commits like a finished turn
        interrupted = True
        gen_ok = True
    except BaseException:
        # a turn that dies mid-round never reaches its ledger entry, so
        # the agent records it filed must not sit waiting and attach to
        # the NEXT turn's entry as though that turn had delegated. The
        # delegations.jsonl lines it wrote stand: the work happened,
        # only the turn that claimed it is gone
        state.pending_delegations = []
        state.pending_round = None
        state.pending_route = None
        state.pending_tools = None
        raise
    finally:
        # a borrowed answerer holds a connection, and closing the
        # generator is what tells it to stop. The chat model's own
        # stream is left exactly as it always was
        if reply_fn is not None:
            stream.close()
    print("\n" if not interrupted else "  [interrupted]\n")
    # the turn's coverage/EMA bookkeeping lands only now that the model
    # actually answered - a runner error skips this, so the retry sees
    # the same memory this attempt did. save=False: the coalesced
    # session save below persists it FIFO behind this turn's encodes.
    if commit is not None and gen_ok:
        commit(save=False)

    # what the model said, not what it thought. The working was printed
    # as it arrived, so nobody loses it, and a conversation must not be
    # able to recall something a model considered and dropped. The same
    # cut a delegated answer gets, made here because a reasoning model
    # can answer a turn directly: through @NAME, or as the orchestrator
    # writing an /agent turn up
    raw = getattr(reply_fn, "kept", None)
    source = state.runner if reply_fn is None else reply_runner
    # a turn with tools keeps the tag its runner wrote, or an answer alone
    opened = raw is None and template_opened(state, source, reply_gen)
    if raw is None:
        raw = "".join(pieces)
    state.last_reply_raw = thinking.reopened(raw) if opened else raw
    reply = protocol.reply_text(state.last_reply_raw)
    if isinstance(reply_fn, AgentRound):
        (ended, limit), worker = reply_fn.ended, reply_fn.worker
    else:
        ended, limit = reply_ended(source)
        worker = (None if reply_fn is None
                  else server_behind(state, reply_label))
    state.last_end = "interrupted" if interrupted else ended
    knob = limit_knob(worker)
    if (source is not None and not reply and raw.strip()
            and not interrupted
            and thinking.opens_thinking(state.last_reply_raw)):
        switch = (template_render(state, source, gen=reply_gen)
                  != template_render(state, source, off=True, gen=reply_gen))
        toggle = (THINK_TOGGLE.format(alias=source.alias)
                  if worker is None else WORKER_THINK_TOGGLE)
        print(THINK_HINT.format(knob=knob, toggle=toggle if switch else ""))
    elif state.last_end == "length":
        print(LIMIT_HINT.format(limit=limit, knob=knob))
    # no drain here (it would put a big paste's leftover encode back on
    # the prompt path): record_turn reads only pre-turn rows, and
    # appends never move them
    extra = dict(drift_extra or {})
    extra.update(getattr(state.runner, "last_engine_stats", None) or {})
    extra.update(delegation_extra(state))
    extra.update(agent_extra(state))
    extra.update(route_extra(state))
    extra.update(switch_extra(state))
    extra.update(scope_extra(state))
    extra.update(summary_extra(state))
    extra.update(when_extra(state))
    extra.update(gate_extra(state))
    extra.update(hold_extra(state))
    extra.update(tool_extra(state))
    if state.last_end in ("length", "interrupted"):
        extra["reply_end"] = state.last_end
    author = getattr(reply_fn, "author", None)
    if author is not None:
        reply_model_id, reply_tokenizer = author.model_id, author.tokenizer
    try:
        state.kvtrace.record_turn(
            tokenizer=reply_tokenizer or state.runner.tokenizer,
            trie=state.trie,
            selected_idx=selected_idx, reply_text=reply,
            model_id=reply_model_id or state.runner.cfg["hf_id"],
            ts_start=ts_start,
            ts_end=datetime.now().isoformat(timespec="seconds"),
            prompt_tokens=getattr(state.runner, "last_prompt_tokens", None),
            reasoning=protocol.think_text(state.last_reply_raw),
            extra=extra or None)
    except Exception as exc:
        print(f"[kvtrace] recording failed for this turn: {exc}")
    record_signals(state)
    # sync mode ingests both sides here, post-reply, as before the worker
    if state.sync_ingest:
        submit_ingest(state, line, "user",
                      context=state.tail[-1]["content"] if state.tail
                      else None, filed_at=filed_at)
    if reply:
        submit_ingest(state, reply, "assistant", save=state.sync_ingest,
                      filed_at=filed_at)  # seam: --no-assistant-memory
    # tail only grows in pairs so strict chat templates always see
    # alternating roles, and out of view the line of a replyless turn
    # would come back as a memory block of its own. A long text that was
    # stopped would fill every prompt, so it is only remembered
    if reply or not interrupted or count_words(line) <= LONG_WORDS:
        state.tail.append({"role": "user", "content": line})
        state.tail.append({"role": "assistant", "content": reply or NO_REPLY})
        state.compact_tail()
        submit_tail_save(state)
    if not state.sync_ingest:
        submit_session_save(state)
    return reply


def answer_line(state, line, **filed):
    """An ordinary line of the conversation: a turn with tools at hand
    where the session has some to offer, else the plain turn."""
    desk = getattr(state, "tools", None)
    if desk is None or not desk.offered(state.runner):
        return chat_turn(state, line, **filed)
    from salt.chat import toolturn
    round_ = toolturn.ToolRound(desk, line, settle=lambda: settle(state))
    state.pending_tools = round_
    reply = chat_turn(state, line, reply_fn=round_,
                      reply_runner=state.runner, **filed)
    desk.note(line, reply, [m for made in round_.trace for m in made])
    if reply:
        for source, call, text in round_.kept_results:
            keep_result(state, source, call, text, desk.words(state.runner))
    return reply


def keep_result(state, source, call, text, words):
    """File what a tool returned the way an attached file is filed, so a
    later question about it needs no call. The same call again takes the
    place of what it returned before. Only for the tools the server file
    says to remember. The control `words` of the model are broken up."""
    from salt.chat.tools import harmless
    from salt.mcp.text import by_record

    def file():
        # where a result has become empty, the one before it would stay
        again = call in state.trie.paths.values()
        for said in (text, "The last call returned nothing.")[:1 + again]:
            units = [harmless(unit, words) for unit in
                     by_record(said, split_document_sentences)]
            kept = add_to_trie(state, said, "doc", source=source,
                               sentences=units, keep=keep_rule(said),
                               path=call)
            if kept["added"] or kept["kept"]:
                break

    state.ingest.submit(file, label=f"{source} ingest")
    submit_session_save(state)
    if any(map(str.isalnum, text)):
        print(f"[tool] {source}: kept in memory like an attached file")


def tool_extra(state):
    """The calls a turn made and what they cost, as kvtrace keys. Empty on
    a turn without one, so the event keeps the shape it has always had."""
    round_ = getattr(state, "pending_tools", None)
    if round_ is None:
        return {}
    state.pending_tools = None
    state.last_tools = round_
    if not round_.calls:
        return {}
    return {"tool_calls": [{"tool": f"{c['server']}/{c['tool']}",
                            "status": c["status"]} for c in round_.calls],
            "tool_generations": list(round_.generations)}


def corrected(typed):
    """Typed characters after the Backspace, Ctrl-W and Ctrl-U among them,
    which no line editor has read yet."""
    lines = [[]]
    for ch in typed:
        line = lines[-1]
        if ch == "\n":
            lines.append([])
        elif ch in "\x7f\b":
            del line[-1:]
        elif ch == "\x15":
            line.clear()
        elif ch == "\x17":
            while line and line[-1].isspace():
                line.pop()
            while line and not line[-1].isspace():
                line.pop()
        elif ch == "\t" or ch >= " ":
            line.append(ch)
    return "\n".join("".join(line) for line in lines)


def typed_ahead():
    """What was typed while the model was writing. It answers no question
    asked afterwards: it is taken out of the way and stands on the next
    prompt again."""
    import select
    import termios
    out, tty = b"", termios.tcgetattr(sys.stdin)
    # a terminal that hands on whole lines keeps back the one just begun
    termios.tcsetattr(sys.stdin, termios.TCSANOW,
                      tty[:3] + [tty[3] & ~termios.ICANON] + tty[4:])
    try:
        while select.select([sys.stdin], [], [], 0)[0]:
            chunk = os.read(sys.stdin.fileno(), 4096)
            if not chunk:
                break
            out += chunk
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSANOW, tty)
    text = out.decode("utf-8", errors="replace")
    return corrected(re.sub(r"\x1b\[[0-9;?]*[ -/]*[@-~]", "", text))


TOOL_ANSWERS = {"y": "once", "yes": "once", "a": "always", "always": "always",
                "n": "no", "no": "no", "": "no"}


def ask_to_run(state, tool, arguments):
    """The question before a tool runs: once, always or no. Enter alone is
    a no, and so is a session with nobody at the keyboard."""
    from salt.chat import tools
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return "no"
    state.typed_ahead = (getattr(state, "typed_ahead", "")
                         + typed_ahead())
    print(tools.visible(f"[tool] {tool.server} / {tool.tool} wants to run "
                        f"with:"))
    for key, value in arguments.items():
        text = value if isinstance(value, str) else json.dumps(
            value, ensure_ascii=False)
        lines = text.split("\n") if isinstance(value, str) else [text]
        shown = [tools.visible(ln) for ln in lines]
        print(f"    {tools.visible(key)}: {shown[0]}")
        for ln in shown[1:]:
            print(f"      {ln}")
    if not arguments:
        print("    (no arguments)")
    if tool.hint:
        print(f"  Its server says that it {tool.hint}.")
    try:
        while True:
            said = input(f"  run {tools.visible(tool.tool)}? [y]es once, "
                         f"[a]lways in this session, [n]o: ").strip().lower()
            if said in TOOL_ANSWERS:
                return TOOL_ANSWERS[said]
    except EOFError:
        print()
        return "no"
    finally:
        forget_answer()
        mark_pastes(True)


def forget_answer():
    """An answer to the question is no message to reach with the arrow
    keys."""
    readline = sys.modules.get("readline")
    n = readline.get_current_history_length() if readline else 0
    if n and readline.get_history_item(n).strip().lower() in TOOL_ANSWERS:
        readline.remove_history_item(n - 1)


def say_slow(names):
    from salt.chat.tools import visible
    print(visible(f"  waiting for {', '.join(names)}, which a first start "
                  f"may have to download ..."), flush=True)


def open_tools(state, specs, args, scripted=False):
    """Start the servers of --mcp and say what came of it."""
    from salt.chat import toolturn
    from salt.chat.tools import visible
    from salt.mcp.client import REMOVES, Servers, can_do
    servers = Servers(specs, state.trie.cache_dir / "mcp", path=args.mcp)
    state.tools = toolturn.ToolDesk(
        servers, toolturn.Limits(args.mcp_result_words, args.mcp_max_calls,
                                 args.mcp_timeout),
        may_run=lambda tool, arguments: ask_to_run(state, tool, arguments),
        scripted=scripted or not (sys.stdin.isatty()
                                  and sys.stdout.isatty()),
        ask=args.mcp_pick)
    print(f"Starting {len(specs)} MCP server"
          f"{'' if len(specs) == 1 else 's'} ...")
    servers.start(slow=say_slow)
    state.tools.refresh()
    for s in servers.servers:
        if s.state == "ready":
            n = len(s.tools)
            print(visible(f"  {s.name}: {n} tool{'' if n == 1 else 's'}"))
        else:
            print(visible(f"  {s.name}: {s.state} - {s.why}"))
        unknown = [n for n in s.spec.allow
                   if s.state == "ready" and n not in
                   {t.name for t in s.tools}]
        if unknown:
            print(f"    note: it has no tool named {', '.join(unknown)}, "
                  f"which its allow list names")
        for t in s.tools if s.state == "ready" else ():
            if t.name in s.spec.allow and can_do(t) == REMOVES:
                print(visible(f"    note: {t.name} {REMOVES}, and its allow "
                              f"list lets it run without a question"))
    tool_notice(state)


def tool_notice(state):
    """What stands between this session's model and the tools, if anything
    does."""
    desk = getattr(state, "tools", None)
    if desk is None or state.runner is None or not desk.listed:
        return
    form, why = desk.form(state.runner)
    if state.agent_mode:
        print("note: --agent plans every turn, and a planned turn uses no "
              "tools.")
    elif form is None:
        print(f"note: {state.runner.alias} is offered no tools: {why}.")
    elif desk.scripted and not desk.offered(state.runner):
        print("note: there is nobody to ask here, so only tools an allow "
              "list names are offered, and none is.")
    else:
        ask, listed = desk.costs(state.runner)
        cost, room = max(ask, listed), state.runner.input_budget()
        if room and cost > room / 4:
            what = "the tool list" if listed else "naming the tools"
            when = ("once a tool was called" if ask and listed
                    else "on every turn")
            print(f"note: {what} takes ~{cost:,} of the {room:,} tokens a "
                  f"prompt of {state.runner.alias} may have, {when}. Fewer "
                  f"servers leave more room.")


MCP_USAGE = "Usage: /mcp [on | off | restart NAME]"


def mcp_command(state, rest):
    from salt.chat.tools import visible
    from salt.mcp.client import ConfigError
    desk = state.tools
    if desk is None:
        print("No MCP servers - start saltChat with --mcp FILE.")
        return
    word = rest[0].lower() if rest else ""
    if word in ("on", "off") and len(rest) == 1:
        desk.on = word == "on"
        print("The chat model is offered the tools again." if desk.on else
              "The chat model answers without tools until /mcp on.")
        return
    if word == "restart" and len(rest) > 1:
        name = " ".join(rest[1:]).strip("'\"")
        if name not in [s.name for s in desk.servers.servers]:
            print(f"No server is named {name!r}.")
            return
        desk.servers.stop(name)
        try:
            desk.servers.renew(name)
        except ConfigError as exc:
            print(f"{exc}. Its entry stays as it was.")
        desk.servers.start(only=name, slow=say_slow)
    elif rest:
        print(MCP_USAGE)
        return
    else:
        desk.servers.look()
    desk.refresh()
    rows = []
    for s in desk.servers.servers:
        allow = {*s.spec.allow, *(t for at, t in desk.always if at == s.name)}
        names = ", ".join(t.name + ("*" if t.name in allow else "")
                          for t in s.tools) if s.state == "ready" else ""
        rows.append((visible(s.name), s.state, visible(names or s.why)))
    print_table(("server", "state", "tools (* runs without a question)"),
                rows)
    if state.runner is not None:
        ask, listed = desk.costs(state.runner)
        said = f"{len(desk.offered(state.runner))} offered to " \
               f"{state.runner.alias}"
        if ask:
            said += f", ~{ask:,} tokens to ask which one a turn needs"
        if listed:
            said += f", ~{listed:,} " + ("more once one was called" if ask
                                         else "tokens on every turn")
        print(f"  {said}" + ("" if desk.on else " (off)"))
    tool_notice(state)
    calls = {k: v for k, v in desk.stats.items() if k != "seconds"}
    if calls:
        print("  calls: " + ", ".join(f"{v} {k}" for k, v in calls.items())
              + f", {desk.stats['seconds']:.1f}s (tool_calls.jsonl has each "
                f"one)")


_TURN_TEXT_KEYS = ("prompt", "question", "puzzle", "text", "content",
                   "message", "user", "turn")
_OFFLOAD_KEYS = ("task", "target", "ingest")
# a scripted item is one of two things: a message for the chat model, or a
# task for a worker. offload is None for the first and the spec for the second
# what one line of a scripted run is. `kind` says which of the four,
# because a run is read long after it was written and "it has an offload
# key" is not something a reader should have to work out
ScriptedTurn = namedtuple("ScriptedTurn",
                          "id text offload kind ts fields gold",
                          defaults=(None, None, None))
TURN_KINDS = ("chat", "offload", "agent", "doc")


# what each kind of scripted line prints as it runs, so a transcript
# says which of them answered
TURN_PROMPTS = {"chat": "you>", "offload": "offload>", "agent": "agent ask>",
                "doc": "attach>"}


def _parse_turns_file(raw):
    """A --turns file is a JSON array of items, or JSONL (one JSON value per
    non-blank line). Returns the list of items."""
    raw = raw.strip()
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # not splitlines(): a text may hold a U+2028, which ends no line here
        return [json.loads(l) for l in raw.split("\n") if l.strip()]
    return data if isinstance(data, list) else [data]


def _turn_text(item, field, i):
    """The user message for one turn item: a bare string, or a field of an
    object (explicit --turns-field, else a common key, else its lone string
    field)."""
    if isinstance(item, str):
        return item
    if not isinstance(item, dict):
        raise ValueError(f"turn {i} is neither a string nor an object")
    if field is not None and field not in item:
        raise ValueError(f"turn {i} has no field {field!r}")
    key = _turn_text_key(item, field)
    if key is None:
        raise ValueError(
            f"turn {i}: no obvious message text - pass --turns-field with "
            f"the key that holds it")
    return str(item[key])


def _turn_text_key(item, field):
    """The key of an object item that holds its message: the explicit
    field, else the first common key, else its lone string field."""
    if field is not None:
        return field
    for k in _TURN_TEXT_KEYS:
        if isinstance(item.get(k), str):
            return k
    strings = [k for k, v in item.items() if isinstance(v, str) and k != "id"]
    return strings[0] if len(strings) == 1 else None


def _turn_offload(item, i):
    """The delegation an item asks for, None when it is an ordinary turn.

    Named keys only: a scripted run is read long after it was written, so
    a misspelled key has to be refused rather than quietly ignored, the
    same way the roster refuses one.
    """
    if not isinstance(item, dict) or "offload" not in item:
        return None
    spec = item["offload"]
    if isinstance(spec, str):
        spec = {"task": spec}
    if not isinstance(spec, dict):
        raise ValueError(f"turn {i}: offload is neither a task string nor "
                         f"an object")
    unknown = [k for k in spec if k not in _OFFLOAD_KEYS]
    if unknown:
        raise ValueError(f"turn {i}: offload has unknown keys "
                         f"{sorted(unknown)} - known: "
                         f"{', '.join(_OFFLOAD_KEYS)}")
    if not str(spec.get("task", "")).strip():
        raise ValueError(f"turn {i}: offload names no task")
    return spec


def _turn_ts(item, i):
    """The wall-clock time an item claims for its exchange, or None. A
    number is epoch seconds, a string must be ISO 8601. Refused when it
    is neither, since a scripted run must not quietly file a turn at
    the wrong time."""
    if not isinstance(item, dict) or "timestamp" not in item:
        return None
    ts = item["timestamp"]
    try:
        if isinstance(ts, (int, float)) and not isinstance(ts, bool):
            datetime.fromtimestamp(ts)      # milliseconds reach no year
            return float(ts)
        if isinstance(ts, str):
            return datetime.fromisoformat(ts).timestamp()
    except (OverflowError, OSError, ValueError):
        pass
    raise ValueError(f"turn {i}: timestamp is neither epoch seconds nor "
                     f"an ISO 8601 string")


def _turn_gold(item, gold_field):
    """The reference answer an item carries and the key it sits under:
    the explicit field, else the first common key holding a value."""
    if not isinstance(item, dict):
        return None, None
    keys = (gold_field,) if gold_field is not None else scoring.GOLD_KEYS
    for k in keys:
        if k in item and scoring.references(item[k]):
            return k, item[k]
    return None, None


def template_fields(template):
    """The item keys a --turns-template names, in order of first use.
    Refused when the template does not parse or names none."""
    try:
        parsed = list(string.Formatter().parse(template))
    except ValueError as exc:
        raise ValueError(f"template does not parse: {exc}")
    names = []
    for _, field, _, _ in parsed:
        if field is None:
            continue
        key = re.split(r"[.\[]", field, 1)[0]
        if not key:
            raise ValueError("template has an unnamed {} slot; name the "
                             "item's field")
        if key not in names:
            names.append(key)
    if not names:
        raise ValueError("template names no item field")
    return names


def render_turn(template, item, i):
    """The message a template composes from an object item's fields."""
    try:
        return template.format_map(item)
    except (KeyError, IndexError, AttributeError) as exc:
        raise ValueError(f"turn {i}: the template needs {exc} and the item "
                         f"lacks it")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"turn {i}: the template does not fit the item: "
                         f"{exc}")


def _turn_named(item, key, i):
    """The text an item's named key carries, or None when it has no such
    key. Refused when the key is there and holds nothing usable, since a
    scripted run must not quietly skip a line somebody wrote."""
    if not isinstance(item, dict) or key not in item:
        return None
    text = item[key]
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"turn {i}: {key} is not text")
    return text.strip()


def load_turns(path, field=None, gold_field=None, template=None):
    """Read a --turns file into an ordered list of scripted items.

    Four kinds of line, and a run mixes them freely: a turn for the chat
    model, a task for one worker, a turn the orchestrator plans out, and
    a document to attach before any of it. The last two are what make a
    whole session scriptable rather than only its conversation. With a
    template, a chat line's message is composed from the item's fields.
    """
    items = _parse_turns_file(Path(path).read_text(encoding="utf-8-sig"))
    composed = None
    if template is not None:
        template = template.replace("\\n", "\n").replace("\\t", "\t")
        composed = template_fields(template)
    turns = []
    for i, item in enumerate(items, 1):
        turn_id = item.get("id") if isinstance(item, dict) else None
        spec = _turn_offload(item, i)
        agent = _turn_named(item, "agent", i)
        doc = _turn_named(item, "doc", i)
        if sum(x is not None for x in (spec, agent, doc)) > 1:
            raise ValueError(f"turn {i}: a line does one thing, and this "
                             f"one asks for several")
        if spec:
            text, kind = str(spec["task"]), "offload"
        elif agent is not None:
            text, kind = agent, "agent"
        elif doc is not None:
            text, kind = doc, "doc"
        elif template is not None and isinstance(item, dict):
            text, kind = render_turn(template, item, i), "chat"
        else:
            text, kind = _turn_text(item, field, i), "chat"
        if kind != "doc":   # no tokenizer takes half an emoji
            text = text.encode("utf-8", "replace").decode()
        ts = _turn_ts(item, i)
        if ts is not None and kind != "chat":
            raise ValueError(f"turn {i}: timestamp belongs on a plain "
                             f"chat turn, not a {kind} line")
        fields = gold = None
        if isinstance(item, dict):
            if kind != "chat":
                on_text = {kind}
            elif composed is not None:
                on_text = set(composed)
            else:
                on_text = {_turn_text_key(item, field)}
            gold_key, gold = ((None, None) if kind == "doc"
                              else _turn_gold(item, gold_field))
            if gold_key in on_text:
                gold_key = gold = None
            spent = {"id", "timestamp", gold_key} | on_text
            fields = {k: v for k, v in item.items() if k not in spent} or None
        turns.append(ScriptedTurn(turn_id, text, spec, kind, ts, fields,
                                  gold))
    return turns


TURNS_MODES = ("conversation", "independent")


def item_session_id(base, label):
    """The session an independent item runs in: the launch id plus the
    item's own, made safe for a directory name, and numbered when there
    is a session of that name, so no item ever resumes a memory. Its
    folder is made here, which keeps the name from another run, and is
    open to this account alone."""
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", str(label)).strip("._-") or "item"
    name = cid = f"{base}-{safe[:80]}"
    n = 1
    while True:
        try:
            (SESSIONS_DIR / cid).mkdir(mode=0o700, parents=True)
            return cid
        except FileExistsError:
            n += 1
            cid = f"{name}-{n}"


def output_rows(out_path):
    """The rows of a run's output file, in order; a line that is not a
    row is skipped."""
    rows = []
    p = Path(out_path)
    if not p.is_file():
        return rows
    for line in p.read_text(encoding="utf-8", errors="replace").split("\n"):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get("turn"), int):
            rows.append(row)
    return rows


def ready_output(out_path, resume=False):
    """The file a run writes its rows to, with its folder made. Refused
    when it cannot be written, or when it holds something already and is
    not a run to go on with."""
    p = Path(out_path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.is_file() or p.is_dir() or not p.exists():     # else a pipe
        open(p, "a").close()
    if p.is_file() and p.stat().st_size:
        if not resume:
            raise ValueError(f"--turns-out: {p} already holds something. Add "
                             f"--turns-resume to go on with that run, or "
                             f"name another file.")
        if not output_rows(p):
            raise ValueError(f"--turns-resume: {p} holds no rows of a run. "
                             f"Name another file with --turns-out.")
    return str(p)


def answered_turns(out_path, repeated=()):
    """The items an earlier run already answered, read from its output
    file, so an item that failed, was interrupted or got no answer runs
    again."""
    return {scoring.item_key(row, repeated) for row in output_rows(out_path)
            if scoring.answered(row)}


def resumed_session(out_path):
    """The session the rows of an output file were written in, None when
    they name none. Refused when they name several."""
    named = {str(row.get("conversation")) for row in output_rows(out_path)
             if valid_session_id(str(row.get("conversation") or ""))}
    if len(named) > 1:
        raise ValueError(f"--turns-resume: the rows of {out_path} name "
                         f"{len(named)} sessions. Add --turns-mode "
                         f"independent if that is how it was run, or name "
                         f"the session to go on in with --conversation-id.")
    return named.pop() if named else None


def answered_items(turns, done, mode, repeated=()):
    """The places in the script a resumed run skips: the items it already
    answered and, where every item has a session of its own, the
    documents that went into theirs."""
    skip, answered = set(), False
    for i, item in reversed(list(enumerate(turns))):
        if item.kind != "doc":
            answered = scoring.item_key({"id": item.id, "turn": i},
                                        repeated) in done
        if answered and (item.kind != "doc" or mode == "independent"):
            skip.add(i)
    return skip


def scripted_offload(state, item):
    """Hand one line to its worker and note the reply the way a chat turn
    does: the text as it came, and how it ended."""
    result = run_offload(state, item.text, item.offload.get("target"),
                         item.offload.get("ingest"))
    runner = state.worker(result.target).runner
    state.last_reply_raw = result.text
    # delegate() answers an interrupt with a status rather than an
    # exception, so the run has to read it as the stop it was
    state.last_end = ("interrupted" if result.status == "aborted" else
                      getattr(runner, "finish_reason", None) if result.ok
                      else None)
    return result


def unanswered(state, answer, result=None):
    """Why a turn that ran left no answer, None when it left one."""
    if result is not None and not result.ok:
        return result.error or result.status
    if (answer or "").strip():
        return None
    if thinking.opens_thinking(state.last_reply_raw or ""):
        return "the reply ended inside its reasoning"
    return "the reply was empty"


def attach_docs(state, docs):
    """Attach the files of --doc, and return those that are not in memory
    afterwards. One that fails costs its own text alone."""
    lost = list(docs)
    for doc in docs:
        try:
            if ingest_doc(state, doc) is None:
                lost.remove(doc)
        except KeyboardInterrupt:
            print("\n[interrupted]")
            break
        except Exception as exc:
            print(f"[error] {doc}: {type(exc).__name__}: {exc}")
    return lost


def shortfall_line(unanswered, items, lost, docs):
    """What a scripted run did not get done, None when it did it all."""
    parts = [f"{what}: {n} of {total}" for what, n, total in (
        ("turns without an answer", unanswered, items),
        ("documents not attached", lost, docs)) if n]
    return "[" + ", ".join(parts) + "]" if parts else None


def clock(seconds):
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m {seconds % 60:02d}s"
    return f"{seconds // 3600}h {seconds % 3600 // 60:02d}m"


def turn_interrupted(state, before):
    """Whether Ctrl-C cut the turn just taken: its reply, or a piece that
    its round had handed out. ``before`` is the round of an earlier turn."""
    round_ = state.last_round
    return state.last_end == "interrupted" or (
        round_ is not None and round_ is not before
        and any(r.status == "aborted" for r in round_.results))


def run_turns(state, turns, out_path=None, mode="conversation",
              timeout=None, resume=False, docs=()):
    """Feed a scripted list of user turns through the chat path one after
    another. Under `conversation` (the default) they enter the same
    session, so SALT's memory builds across them exactly as in a live
    session. Under `independent` every item that is not a document runs
    in a fresh session of its own, named after the launch id and the
    item's id, and a document is attached to the session the item after
    it runs in, so unrelated items never see each other's memory. The
    files in ``docs`` go into the session, or into every item's own.
    Every backend works, including --backend vllm-serve. With out_path,
    each answer is appended to a JSONL file. An item that carries a
    reference answer is scored, and the run ends with the count, which is
    also what this returns, beside how much of the run ``failed``."""
    if mode not in TURNS_MODES:
        raise ValueError(f"unknown --turns-mode {mode!r}")
    if timeout is not None:
        if hasattr(state.runner, "read_timeout"):
            state.runner.read_timeout = timeout
        else:
            print("note: --turns-timeout abandons a turn whose server has "
                  "sent nothing for that long, which needs --backend "
                  "vllm-serve; this backend generates in process and the "
                  "timeout does not apply.")
    repeated = scoring.repeated_ids(turns)
    done = answered_turns(out_path, repeated) if resume and out_path else set()
    skip = answered_items(turns, done, mode, repeated)
    if done and mode == "conversation" and not state.trie.n_sentences:
        print("note: this session holds none of the answers that are skipped, "
              "so the items left are asked without them. --conversation-id "
              "names the session they were given in.", file=sys.stderr)
    torn = out_path and torn_line(out_path)
    # half an emoji, which some datasets hold, is written as its escape
    out = (open(out_path, "a", encoding="utf-8", errors="backslashreplace")
           if out_path else None)
    if torn:
        out.write("\n")
    base = state.trie.conversation_id
    fresh_needed, seed, missing = True, None, None
    started, ran, scored = time.monotonic(), 0, []
    items = sum(item.kind != "doc" for item in turns)
    got = sum(turns[i].kind != "doc" for i in skip)
    if len(skip) == len(turns):
        docs = ()
    if docs and mode == "independent":
        # encoded once: every item's session starts as a copy of this one
        seed = item_session_id(base, "docs")
        state.new_trie(seed)
        print(f"\n[session {seed}]")
    try:
        lost = attach_docs(state, docs)
        if lost:
            print(f"[stopping the run: {', '.join(lost)} not attached]")
        for i, item in enumerate(() if lost else turns):
            label = item.id if item.id is not None else i + 1
            if i in skip:
                print(f"\n=== turn {i + 1}/{len(turns)} [{label}] skipped, "
                      f"answered in an earlier run ===")
                if mode == "independent":
                    fresh_needed = True
                continue
            t0 = time.monotonic()
            state.last_reply_raw = state.last_end = None
            state.last_tools = None
            for attr in ("last_prompt_tokens", "last_engine_stats"):
                if hasattr(state.runner, attr):
                    setattr(state.runner, attr, None)
            answer, result, stop, error = None, None, False, None
            before = state.last_round
            try:
                settle(state)
                if mode == "independent" and fresh_needed:
                    cid = item_session_id(base, label)
                    if seed:
                        shutil.copytree(SESSIONS_DIR / seed,
                                        SESSIONS_DIR / cid, dirs_exist_ok=True)
                    state.new_trie(cid)
                    before = state.last_round
                    print(f"\n[session {cid}]")
                    fresh_needed, missing = False, None
                print(f"\n=== turn {i + 1}/{len(turns)} [{label}] ===")
                print(f"{TURN_PROMPTS[item.kind]} {item.text}")
                if item.kind == "doc":
                    error = ingest_doc(state, item.text)
                elif missing:
                    error = f"not asked, {missing} was not attached"
                    print(f"[{error}]")
                elif item.kind == "agent":
                    answer = run_agent_turn(state, item.text)
                elif item.offload:
                    result = scripted_offload(state, item)
                    answer = protocol.reply_text(state.last_reply_raw)
                elif state.agent_mode:
                    if item.ts is not None:
                        raise ValueError("timestamp requires a plain chat "
                                         "turn, and --agent plans this one")
                    answer = agent_line(state, item.text)
                else:
                    answer = answer_line(state, item.text,
                                         filed_at=item.ts)
            except KeyboardInterrupt:
                stop = True
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                print(f"[turn {label} failed: {exc}]")
            if stop or turn_interrupted(state, before):
                stop, error = True, "interrupted"
            elif error is None and item.kind != "doc":
                error = unanswered(state, answer, result)
            if item.kind != "doc":
                got += error is None
            elif error is not None:
                lost.append(item.text)
                missing = item.text if mode == "independent" else None
            fresh_needed = fresh_needed or item.kind != "doc"
            ran += 1
            took, elapsed = time.monotonic() - t0, time.monotonic() - started
            eta = elapsed / ran * (len(turns) - i - 1)
            # bookkeeping goes to the error stream, so a captured transcript
            # of the run reads exactly as it did before and stays comparable
            print(f"[turn {i + 1}/{len(turns)} took {clock(took)}, elapsed "
                  f"{clock(elapsed)}, ETA {clock(eta)}]", file=sys.stderr)
            if out is not None or item.gold is not None:
                row = {"id": item.id, "turn": i, "question": item.text,
                       "answer": answer, "seconds": round(took, 3),
                       "prompt_tokens": getattr(state.runner,
                                                "last_prompt_tokens", None),
                       "engine": getattr(state.runner, "last_engine_stats",
                                         None)}
                thought = protocol.think_text(state.last_reply_raw or "")
                if thought:
                    row["think"] = thought
                if getattr(state, "last_tools", None) is not None:
                    row["tools"] = state.last_tools.calls
                    row["generations"] = state.last_tools.generations
                if item.fields:
                    row["item"] = item.fields
                if item.gold is not None:
                    row["gold"] = item.gold
                    row.update(scoring.verdict(answer, item.gold)
                               if error is None else scoring.NOT_JUDGED)
                    scored.append(row)
                if state.last_end in ("length", "interrupted"):
                    row["reply_end"] = state.last_end
                if error is not None:
                    row["error"] = error
                row["conversation"] = state.trie.conversation_id
                if item.kind != "chat":
                    row["kind"] = item.kind
                # a plain line under --agent may or may not have been
                # planned: with no worker ready it is an ordinary turn,
                # and the row says which one it was rather than leaving a
                # reader to infer it from the trace file
                if item.kind == "chat" and state.agent_mode:
                    row["planned"] = state.last_round is not before
                if item.offload:
                    row["status"] = result.status if result else "error"
                    row["worker"] = (result.target if result
                                     else item.offload.get("target"))
            if out is not None:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
            if stop:
                print("\n[interrupted - stopping the run]")
                break
        if resume and out is not None:
            scored = output_rows(out_path) or scored
        score = scoring.summary(scored, repeated)
        score["failed"] = items - got + len(lost)
        for line in (scoring.summary_line(score), shortfall_line(
                items - got, items, len(lost),
                len(docs) + len(turns) - items)):
            if line:
                print(line, file=sys.stderr)
        return score
    finally:
        if out is not None:
            out.close()


def worker_completions(state, text):
    """The @NAME options this session offers for the word being typed:
    roster workers, then target personas, then the chat model itself
    once personas have made it a worker."""
    return [f"@{n}" for n in sum(helper_names(state), [])
            if f"@{n}".startswith(text)]


def _setup_completion(state=None):
    """TAB completes /commands, @worker and salt@<staged file> where
    readline exists."""
    try:
        import readline
    except ImportError:
        return
    def complete(text, i):
        if text.startswith("salt@") or text.startswith("attach@"):
            at = text.index("@") + 1
            prefix = text[at:]
            opts = [text[:at] + shown(f) for f in staged_files()
                    if shown(f).startswith(prefix)]
        elif text.startswith("@"):
            opts = worker_completions(state, text)
        elif text.startswith("/"):
            opts = [c for c in COMMANDS if c.startswith(text)]
        else:
            opts = []
        return opts[i] if i < len(opts) else None

    readline.set_completer_delims(" \t\n")
    readline.set_completer(complete)
    readline.parse_and_bind("tab: complete")
    # Python leaves this off, and every line of a paste is then an Enter
    if os.environ.get("TERM") != "dumb":
        readline.parse_and_bind("set enable-bracketed-paste on")


def mark_pastes(on):
    """Ask the terminal to mark a paste made while an answer is written,
    and to pass on what is typed as it comes: line by line it drops what
    a line holds past 4095 bytes, the mark at its end too. The prompt
    does both for itself, and takes them back at every Enter."""
    lib = getattr(sys.modules.get("readline"), "__doc__", None)
    if (lib and "libedit" not in lib and os.environ.get("TERM") != "dumb"
            and sys.stdin.isatty() and sys.stdout.isatty()):
        import termios
        tty = termios.tcgetattr(sys.stdin)
        tty[3] = (tty[3] & ~termios.ICANON if on else tty[3] | termios.ICANON)
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, tty)
        print(f"\x1b[?2004{'h' if on else 'l'}", end="", flush=True)


def stands_alone(line):
    """Whether a line of a pasted text is a command or an attachment of
    its own."""
    words = line.split()
    if words[0].startswith(("salt@", "attach@")):
        return True
    cmd = words[0].lower()
    if cmd in BARE_COMMANDS:
        return len(words) == 1
    return cmd in COMMANDS and cmd not in TASK_COMMANDS


def typed_parts(text):
    """What one Enter sent, as the inputs it holds: a text of several
    lines is one message, after the commands and attachments that stand
    on its first lines. The first line of pasted code keeps its indent."""
    parts, lines = [], text.rstrip().split("\n")
    while len(lines) > 1 and (not lines[0].strip() or stands_alone(lines[0])):
        parts.append(lines.pop(0).strip())
    rest = "\n".join(lines)
    if len(lines) == 1 or rest.lstrip().startswith(("/", "@")):
        rest = rest.strip()
    return [p for p in parts if p] + [rest]


def is_command(text):
    """Whether a text that starts with '/' is a command. A message can
    start with a file path or with the name of a command that takes no
    text, and only a task runs over several lines."""
    word = text.split(None, 1)[0]
    cmd = word.lower()
    if "\n" in text:
        return cmd in TASK_COMMANDS
    if word == text or cmd in BARE_COMMANDS:
        return word == text
    return cmd in COMMANDS or ("/" not in word[1:]
                               and not os.path.exists(word))


def known_worker(state, name):
    """Whether @NAME is a persona, a roster entry, or the chat model
    where personas have made it a worker."""
    personas = state.personas or {}
    entries = state.roster.entries if state.roster else []
    return (name in personas or bool(personas) and name == CHAT_WORKER
            or any(e.name == name for e in entries))


def handle_input(state, text):
    """Act on one input of the prompt. Returns False to leave."""
    word, one_line = text.split(None, 1)[0], "\n" not in text
    to_worker = word.startswith("@") and (one_line or
                                          known_worker(state, word[1:]))
    if word.startswith("@") and not to_worker and (state.roster or
                                                   state.personas):
        print(f"No worker is named {word[1:]!r}, so the chat model gets "
              f"this text.")
    if text.startswith("salt@") and one_line:
        handle_salt_at(state, text)
    elif text.startswith("attach@") and one_line:
        handle_attach_at(state, text)
    elif to_worker:
        worker_turn(state, text)
    elif text.startswith("/") and is_command(text):
        return handle_command(text, state)
    elif state.agent_mode:
        agent_line(state, text)
    else:
        answer_line(state, text)
    return True


def repl(state):
    _setup_completion(state)
    print("saltChat ready - /help lists commands, salt@ lists attachable "
          "files, /exit leaves.\n")
    try:
        prompt_loop(state)
    finally:
        mark_pastes(False)


def line_typed():
    """What the prompt's line holds, as far as readline can say."""
    lib = sys.modules.get("readline")
    return lib.get_line_buffer().strip() if lib else ""


def input_line(state):
    """The next input of the prompt. What was typed before a question about
    a tool stands on it again, to be sent or changed."""
    kept, state.typed_ahead = getattr(state, "typed_ahead", ""), ""
    readline = sys.modules.get("readline")
    if not kept.strip() or readline is None:
        return input("you> ")
    readline.set_startup_hook(
        lambda: readline.insert_text(kept.rstrip("\r\n")))
    try:
        return input("you> ")
    finally:
        readline.set_startup_hook()


def prompt_loop(state):
    if hasattr(sys.stdin, "reconfigure"):   # one bad line costs no other
        sys.stdin.reconfigure(errors="surrogateescape")
    dropped = False             # nothing was sent since the last Ctrl-C
    while True:
        try:
            if dropped:
                print("\n(Ctrl-C again, Ctrl-D or /exit leaves)")
            text = input_line(state)
            text.encode()
        except KeyboardInterrupt:
            if dropped and not line_typed() or not sys.stdin.isatty():
                print()
                break
            dropped = True
            continue
        except EOFError:
            print()
            break
        except UnicodeError as exc:
            print(f"[not sent: the line is not {exc.encoding} text]")
            text = ""
        dropped = False
        mark_pastes(True)
        if not text.strip():
            continue
        for part in typed_parts(text):
            try:
                # barrier: no dispatch sees a trie with ingest in flight
                settle(state)
                if not handle_input(state, part):
                    return
            except KeyboardInterrupt:
                print("\n[interrupted]")
                break
            except Exception as exc:
                # the REPL must survive any command/turn failure
                print(f"[error] {type(exc).__name__}: {exc}")


def build_parser():
    p = argparse.ArgumentParser(
        prog="saltChat",
        description="Chat with a registered model; SALT's persistent trie "
                    "remembers the conversation and compresses its older "
                    "part into the prompt.")
    p.add_argument("--model",
                   help="registered alias or HF id to chat with (default: "
                        "the single registered model, if there is one)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--add", metavar="HF_ID",
                   help="download + register a model by HuggingFace id, or "
                        "register the one in a local folder by its path, "
                        "then exit")
    p.add_argument("--alias", help="short name for --add (default: repo name, lowercased)")
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"],
                   help="dtype recorded by --add (default: bfloat16)")
    p.add_argument("--force", action="store_true",
                   help="overwrite an existing registry entry on --add. The "
                        "same model keeps the settings in its config.json")
    g.add_argument("--remove", metavar="NAME",
                   help="take a model out of the registry, then exit. The "
                        "files of the model stay on disk")
    p.add_argument("--list", action="store_true",
                   help="list registered models, then exit")
    p.add_argument("--conversation-id",
                   help="session id; reuse one to resume its trie "
                        "(default: a fresh timestamped id)")
    p.add_argument("--device", default=None,
                   help="device for the chat model (default: cuda, or "
                        "cuda:<gpu> when --gpu is set, or cpu on a machine "
                        "without a CUDA GPU)")
    p.add_argument("--gpu", default=None, metavar="LIST",
                   help="CUDA GPU index or comma list in PCI order: --gpu 0 "
                        "or --gpu 0,1. Several cards split the chat model's "
                        "weights across them (tensor-parallel on vllm, "
                        "device_map on hf); the BGE encoder rides the LAST "
                        "card, inside the headroom the memory cap leaves "
                        "free. Default: current CUDA device.")
    p.add_argument("--bge-device", default=None,
                   help="device for the BGE encoder (default: --device)")
    p.add_argument("--backend", default="hf",
                   choices=["hf", "vllm", "vllm-serve"],
                   help="inference backend for the chat model (default: hf; "
                        "vllm reuses the stable prompt prefix from the GPU "
                        "KV cache across turns - needs the optional vLLM "
                        "install, README step 5; vllm-serve connects to a "
                        "persistent server started with saltServe, so the "
                        "cache survives restarts)")
    p.add_argument("--server-url", default="http://127.0.0.1:8000",
                   metavar="URL",
                   help="vLLM server address for --backend vllm-serve "
                        "(default: http://127.0.0.1:8000)")
    p.add_argument("--gpu-mem-util", type=float, default=None,
                   help="fraction of each card's memory SALT may use for the "
                        "model (the vllm backend, and the hf backend when "
                        "--gpu lists several cards; default: 0.80 across "
                        "several cards, else 0.85, leaving room for the BGE "
                        "encoder)")
    p.add_argument("--max-model-len", type=int, default=0, metavar="N",
                   help="cap the vllm backend's context window to N tokens "
                        "(default: 0 = the model's own window; set this "
                        "when the full window's KV cache does not fit GPU "
                        "memory)")
    p.add_argument("--trust-remote-code", action="store_true",
                   help="run the Python code that some model repositories "
                        "bring along, with your account's rights (default: "
                        "off, and a model that needs it does not load)")
    p.add_argument("--max-new-tokens", type=int, default=None, metavar="N",
                   help="longest reply of the chat model, in tokens; a "
                        "reply that stops there says so (default: the "
                        "registry entry's, 512 unless it was changed)")
    p.add_argument("--budget-pct", type=float, default=0.20,
                   help="token budget for the compressed memory block")
    p.add_argument("--memory-cap", default="auto",
                   metavar="N|auto|window|off",
                   help="absolute ceiling on the compressed memory block "
                        "with its labels, in tokens. 'auto' fits it to "
                        "the space the model's window has left after the "
                        "fixed prompt and a reply reserve and never "
                        f"exceeds {MEMORY_CAP_AUTO_TOKENS} tokens, 'window' is the "
                        "window fit alone, a number caps it at that many "
                        "tokens, 'off' restores the old unbounded "
                        "percentage sizing (default: auto)")
    p.add_argument("--memory-floor", type=parse_memory_floor, default=None,
                   metavar="N|auto|off",
                   help="the least a memory block holds, in words: it is "
                        "raised to that size, or to everything it may "
                        "select from when that is less, so a young "
                        "session is not read through a few lines. 'auto' "
                        f"is {MEMORY_FLOOR_WORDS} words, 'off' sizes the "
                        "block by the budget alone (default: off)")
    p.add_argument("--memory-hold", type=hold_module.parse, default=None,
                   metavar="N|auto|off",
                   help="the most a turn reads when memory holds nothing "
                        "for it, in words: a turn the remembered rows do "
                        "not bear on reads a block of that size in place "
                        "of the full one. It acts on a memory of "
                        f"{HOLD_MIN_WORDS} words or more and never on a "
                        "turn about the memory itself. 'auto' is "
                        f"{hold_module.HOLD_WORDS} words, 'off' reads the "
                        "full block (default: off)")
    p.add_argument("--branch-stats", action="store_true",
                   help="score every branch of the memory trie, each "
                        "attached file and the conversation, against each "
                        "query and show the scores in /stats; prompts and "
                        "selection do not change (default: off)")
    p.add_argument("--scope", default="auto", choices=list(scope_module.MODES),
                   help="which branches of the memory trie a turn searches: "
                        "'auto' keeps the attached files the question is "
                        "about, plus the conversation and any file of one or "
                        "two sentences, and sizes the block from the words "
                        "in that scope; 'off' searches every branch "
                        "(default: auto)")
    p.add_argument("--scope-margin", type=float,
                   default=scope_module.SCOPE_CENTROID_MARGIN,
                   help="under --scope auto, how far below the best file's "
                        "whole-file similarity to the question a file may "
                        "sit and stay in scope (default: %(default)s)")
    p.add_argument("--summary", default="off",
                   choices=list(summary_module.MODES),
                   help="whether a turn that asks for a summary selects as "
                        "one: 'auto' profiles more themes and spreads the "
                        "budget across them on such turns (see "
                        "--summary-themes and --summary-lam), 'off' selects "
                        "every turn the same way (default: off)")
    p.add_argument("--summary-themes", type=float,
                   default=summary_module.SUMMARY_THEMES,
                   help="under --summary auto, the keyword-frequency "
                        "percentile a summary turn profiles themes at; lower "
                        "admits more themes (default: %(default)s)")
    p.add_argument("--summary-lam", type=float,
                   default=summary_module.SUMMARY_LAM,
                   help="under --summary auto, the coverage discount a "
                        "summary turn selects with; lower spreads the budget "
                        "across more branches (default: %(default)s)")
    p.add_argument("--gate", default="off", choices=list(gate_module.MODES),
                   help="whether a turn searches memory at all: 'auto' asks "
                        "the chat model first, with the request alone, and "
                        "skips the search on a turn it can answer without "
                        "memory (served backend only), 'off' always searches "
                        "(default: off)")
    p.add_argument("--when", default="auto", choices=list(when_module.MODES),
                   help="which time a turn searches: 'auto' reads a day, "
                        "month, year or span off the question and searches "
                        "the conversation rows filed inside it, with the "
                        "few closest from outside when the question's words "
                        "are found better there, 'off' searches every row "
                        "(default: auto)")
    p.add_argument("--scope-peak-margin", type=float,
                   default=scope_module.SCOPE_PEAK_MARGIN,
                   help="under --scope auto, how far below the best file's "
                        "best-sentence similarity to the question a file "
                        "may sit and stay in scope (default: %(default)s)")
    p.add_argument("--doc", action="append", default=[], metavar="PATH",
                   help="PDF, web page or text file to ingest at startup "
                        "(repeatable)")
    p.add_argument("--tail", type=int, default=4,
                   help="exchanges kept verbatim after tail compaction (the "
                        "window grows append-only to 2x this, then compacts "
                        "back in one stroke)")
    p.add_argument("--coverage-half-life", type=float, default=None,
                   metavar="TURNS",
                   help="halve each theme's cross-turn suppression every "
                        "this-many turns of silence, so topics the "
                        "conversation returns to can resurface (default: "
                        "off - coverage accumulates for the whole session)")
    p.add_argument("--coverage-decay-docs", action="store_true",
                   help="apply --coverage-half-life to attached-file "
                        "branches too (default: files are exempt, so "
                        "selection keeps advancing through a document)")
    p.add_argument("--shift-damping", type=float, default=None,
                   metavar="SCALE",
                   help="on a detected topic shift, scale the STALE part of "
                        "the cross-turn coverage seed by this factor for "
                        "that turn only (e.g. 0.25) and boost the query "
                        "channels, so a pivot back to a long-quiet topic is "
                        "not fought by its accumulated suppression while "
                        "the topic being left stays suppressed (default: "
                        "off; drift detection still runs and /stats "
                        "reports it)")
    p.add_argument("--shift-margin", type=float, default=0.12, metavar="COS",
                   help="cosine drop below the session's own drift baseline "
                        "(EMA) that counts as a topic shift (default: 0.12)")
    p.add_argument("--shift-query-boost", type=float, default=1.5,
                   metavar="X",
                   help="multiplier (>= 1) on the query-mass ratio during a "
                        "shift turn while --shift-damping is active "
                        "(default: 1.5)")
    p.add_argument("--coverage-gc", action="store_true",
                   help="garbage-collect remembered theme keys that no "
                        "longer match any branch of the memory tree, "
                        "after a grace window, so long sessions stop "
                        "carrying dead suppression in every save "
                        "(default: off; /stats counts live vs orphaned "
                        "keys either way)")
    p.add_argument("--coverage-max-keys", type=int, default=None,
                   metavar="N",
                   help="hard cap on remembered theme keys: past N, "
                        "orphaned keys drop first, then the stalest and "
                        "weakest live ones. The only unconditional bound "
                        "when decay is off (default: off)")
    p.add_argument("--max-sentences", type=int, default=None, metavar="N",
                   help="cap the conversation sentences kept in memory: "
                        "past N the oldest are masked out of selection "
                        "rather than deleted, so their text and their "
                        "numbering survive while a long session stops "
                        "growing. Attached files are never masked "
                        "(default: off; pair it with --coverage-gc or "
                        "--coverage-max-keys, which bound the theme keys "
                        "masked sentences leave behind)")
    p.add_argument("--stable-coverage-keys", action="store_true",
                   help="freeze the session's keyword order so cross-turn "
                        "memory discounts survive as the conversation "
                        "grows. New keywords join at the tail instead of "
                        "reshuffling the memory tree, so a theme already "
                        "shown keeps its discount (default: off; /stats "
                        "reports matched and orphaned keys either way)")
    p.add_argument("--per-source-themes", action="store_true",
                   help="profile conversation themes separately from each "
                        "attached file, so a large attachment cannot push "
                        "the conversation's own keywords below the theme "
                        "cutoff (default: off; /stats shows how many "
                        "conversation themes the split recovers)")
    p.add_argument("--query-mass", type=parse_query_mass, default=QUERY_MASS,
                   metavar="N|off",
                   help="how much the question weighs against all the "
                        "themes of the memory together when a block is "
                        "chosen. A name that stands in more than a tenth "
                        "of the lines, as a speaker's does in a group "
                        "chat, is left out of the search. 'off' is an "
                        "even split, which leaves much of the block to "
                        f"the themes (default: {QUERY_MASS:g})")
    p.add_argument("--query-identifiers", action="store_true",
                   help="let the question's identifier-shaped tokens - "
                        "dates, versions, numbers, code-like names - "
                        "match memory directly instead of being dropped "
                        "by the letters-only keyword gate (default: off; "
                        "/stats counts the terms added)")
    p.add_argument("--episode-gap", type=float, default=None,
                   metavar="HOURS",
                   help="group conversation memory into episodes: a gap "
                        "of more than this many hours between exchanges "
                        "starts a new one, and each episode gets its own "
                        "branch of the memory tree so selection spreads "
                        "across time (default: off; /stats counts the "
                        "episodes)")
    p.add_argument("--assistant-weight", type=float, default=None,
                   metavar="A",
                   help="count assistant and worker rows as this fraction "
                        "of a row (strictly between 0 and 1) in the theme "
                        "profile, so themes track what the user talked "
                        "about instead of the model's longer restatements "
                        "(default: off; /stats counts the rows "
                        "down-weighted)")
    p.add_argument("--row-coverage", action="store_true",
                   help="remember what was already shown per sentence "
                        "instead of per memory-tree branch, so the "
                        "already-shown discount follows a sentence when "
                        "the tree reorganizes as the session grows "
                        "(default: off; /stats counts the rows carrying "
                        "discount)")
    p.add_argument("--dedup-cos", type=float, default=None, metavar="COS",
                   help="skip a new user/assistant sentence whose embedding "
                        "cosine against an earlier conversation sentence of "
                        "the same role reaches this threshold (e.g. 0.92), "
                        "so restatements and re-asked questions stop "
                        "inflating theme statistics (default: off; attached "
                        "files and fused --short-turns acks are never gated; "
                        "/stats counts suppressions)")
    p.add_argument("--short-turns", choices=("off", "keep", "fuse"),
                   default="keep",
                   help="keep short user messages ('go with option B') in "
                        "conversation memory instead of letting the junk "
                        "filter's length gates drop them. Lines without a "
                        "letter or a digit still drop. 'fuse' additionally "
                        "stores a bare acknowledgement ('yes', 'the second "
                        "one') together with the question it answers, "
                        "quoted from the previous reply (default: keep; "
                        "'off' restores the old dropping behavior)")
    p.add_argument("--no-turn-labels", action="store_true",
                   help="head each conversation excerpt with the plain "
                        "'[from the earlier conversation]' label instead of "
                        "naming the turn and speaker it came from (default: "
                        "labels carry the turn number and the speaker, so "
                        "the model can tell who said what and which "
                        "statement came later)")
    p.add_argument("--conversation-map", action="store_true",
                   help="open the memory block with a map of the "
                        "conversation: one line per earlier turn listing "
                        "that turn's main keywords, so the model can see a "
                        "topic was discussed even on a turn none of its "
                        "sentences were selected. A long conversation "
                        "shows its recent turns and the header says so "
                        "(default: off; the map is always in /stats)")
    p.add_argument("--tail-exclude", action="store_true",
                   help="accepted for compatibility: tail exclusion is "
                        "the default")
    p.add_argument("--no-tail-exclude", action="store_true",
                   help="let the memory block select sentences that are "
                        "still shown verbatim in the recent messages "
                        "(default: they are excluded, so the budget buys "
                        "older context instead of repeating what is on "
                        "screen; a sentence's themes start counting as "
                        "shown once it leaves the tail)")
    p.add_argument("--sync-ingest", action="store_true",
                   help="run the per-turn keyword/embedding ingest on the "
                        "REPL thread as before, instead of in the "
                        "background: the prompt then waits for it and an "
                        "ingest error raises at the call site (default: "
                        "ingest runs on a background worker and long "
                        "pasted messages never delay the next prompt)")
    p.add_argument("--roster", metavar="FILE",
                   help="load a model roster: the JSON file naming the "
                        "worker models this session may hand work to, and "
                        "at most one orchestrator. An entry either attaches "
                        "to a running saltServe endpoint or describes how "
                        "to spawn one. Loading validates the file only, so "
                        "nothing is contacted or started. See "
                        "salt/agents/roster_sample.json, and /roster in the "
                        "REPL for what was loaded. Pass 'auto' instead of a "
                        "path to fit one from the registered models and the "
                        "memory free on each card right now, written to the "
                        "session folder as roster.auto.json. A fit that does "
                        "not leave room for two workers prints the roster it "
                        "would have written and stops. Fitting still starts "
                        "nothing: --workers-autostart is what starts a spawn "
                        "entry.")
    p.add_argument("--personas", metavar="PATH", action="append",
                   help="load persona files: a directory of *.md role "
                        "files, one file, or the word samples for the set "
                        "that ships with salt. Repeatable. A persona is a "
                        "role riding a roster worker or the session's own "
                        "chat model, so a machine with one GPU, or none, "
                        "can plan turns across roles with no roster at "
                        "all (default: none)")
    p.add_argument("--workers-autostart", action="store_true",
                   help="start every spawn entry in --roster once the chat "
                        "model is loaded, instead of waiting for /worker "
                        "start. Each one is a saltServe of its own, so the "
                        "roster's GPU placement has to leave room for them "
                        "(default: nothing is started, and the session "
                        "reaches only the workers already running)")
    p.add_argument("--offload-timeout", type=float, default=None,
                   metavar="SECONDS",
                   help="how long to wait on a quiet worker during a "
                        "delegation. A roster entry that names its own "
                        "timeout keeps it, since that is a fact about "
                        "that model (default: the standard call timeout)")
    p.add_argument("--offload-budget-pct", type=float, default=None,
                   help="memory budget for a delegation's context, as a "
                        "fraction or a percentage like --budget-pct, 0 "
                        "for none (default: whatever the session's own "
                        "budget is)")
    p.add_argument("--offload-context-cap", type=int, default=None,
                   metavar="N",
                   help="cap the memory handed to a worker at N words, on "
                        "top of the memory budget that already sizes it. "
                        "Use it to keep a small worker's prompt short "
                        "without shrinking what the chat model gets "
                        "(default: only the memory budget applies)")
    p.add_argument("--offload-ingest", action="store_true",
                   help="remember what a worker answered: an /offload "
                        "result is ingested into this session's memory as "
                        "a turn of its own, labeled with the worker it came "
                        "from (default: the answer is printed and recorded "
                        "in delegations.jsonl, and the conversation's "
                        "memory is left as it was)")
    p.add_argument("--offload-ingest-cap", type=int, default=2000,
                   metavar="CHARS",
                   help="how much of a worker's answer is remembered when "
                        "--offload-ingest is on. The cut lands on a "
                        "sentence boundary and what is kept says there was "
                        "more (default: 2000 characters, 0 for all of it)")
    p.add_argument("--agent-keep-think", action="store_true",
                   help="keep a worker's reasoning when its answer is "
                        "remembered (default: text between <think> tags is "
                        "cut before ingest, so a model that reasons out "
                        "loud does not fill this session's memory with "
                        "its own working)")
    p.add_argument("--agent", action="store_true",
                   help="plan every turn out instead of answering it "
                        "directly: the orchestrator decides whether the "
                        "turn needs helpers and which pieces go to whom. A "
                        "turn with no worker ready is an ordinary turn and "
                        "costs no extra call (default: off, and /agent "
                        "plans one turn at a time)")
    p.add_argument("--agent-quiet", action="store_true",
                   help="leave out the one-line notice an agent-routed "
                        "reply carries under --agent (default: off, so a "
                        "reply that went through helpers says so)")
    p.add_argument("--agent-max-delegations", type=int,
                   default=orchestrator.AgentLimits.max_delegations_per_turn,
                   metavar="N",
                   help="how many pieces one /agent turn may hand out. The "
                        "pieces past the limit are reported as not "
                        "attempted and the turn is answered from what did "
                        "come back (default: "
                        f"{orchestrator.AgentLimits.max_delegations_per_turn})")
    p.add_argument("--agent-rounds", type=int,
                   default=orchestrator.AgentLimits.depth,
                   metavar="N",
                   help="how many rounds of delegating one turn may take. "
                        "Two lets the orchestrator look at what came back "
                        "and ask for one more thing before the turn is "
                        "written up, under what is left of the turn's own "
                        f"limits (default: "
                        f"{orchestrator.AgentLimits.depth}, at most "
                        f"{orchestrator.MAX_DEPTH})")
    p.add_argument("--agent-think", choices=thinking.MODES,
                   default=thinking.MODE_TEMPLATE, metavar="MODE",
                   help="which parts of a round reason out loud, on the "
                        "models that offer the choice. template says "
                        "nothing and leaves each model as it is, plan asks "
                        "for reasoning when the turn is planned and not "
                        "when the pieces are answered or the reply is "
                        "written, on and off ask for all three or none. A "
                        "roster entry's own think setting still wins "
                        f"(default: {thinking.MODE_TEMPLATE})")
    p.add_argument("--agent-max-wall", type=float,
                   default=orchestrator.AgentLimits.max_wall_s,
                   metavar="SECONDS",
                   help="how long one /agent turn may spend handing pieces "
                        "out before it stops and answers with what it has "
                        f"(default: "
                        f"{orchestrator.AgentLimits.max_wall_s:.0f})")
    p.add_argument("--log-signals", action="store_true",
                   help="write one line per turn to signals.jsonl in the "
                        "session folder, holding the numbers this session "
                        "reports about itself - the same closed set a "
                        "switch or routing decision is allowed to read")
    p.add_argument("--switch-agent", action="store_true",
                   help="let a policy decide this session's memory "
                        "switches per turn instead of leaving them at what "
                        "the flags set. Needs --switch-rules to decide by "
                        "(default: off, and every turn selects under the "
                        "session's own settings)")
    p.add_argument("--switch-rules", metavar="FILE",
                   help="the rules --switch-agent decides by: a JSON file "
                        "of sentences about the session and the switch each "
                        "one changes while it is true. A sample ships as "
                        "salt/agents/switch_rules_sample.json")
    p.add_argument("--switch-policy", choices=("rule", "model"),
                   default="rule",
                   help="what decides the switches under --switch-agent: "
                        "the rules file, or the chat model itself. EXPERIMENTAL: "
                        "a model's proposal meets the same refusals a written "
                        "rule does, and is dropped rather than applied when it "
                        "asks for something that cannot be done (default: rule)")
    p.add_argument("--switch-rules-allow-examples", action="store_true",
                   help="load the rules a file marks as examples too. They "
                        "are written down to be read rather than run, and "
                        "an example that has not been measured on your own "
                        "conversations is a guess (default: examples are "
                        "skipped and the rest of the file still loads)")
    p.add_argument("--route-agent", action="store_true",
                   help="let a policy decide which turns are planned out "
                        "over the helpers instead of planning every one of "
                        "them. Needs --route-rules to decide by, and only "
                        "does anything under --agent (default: off, and "
                        "every turn with a worker ready is planned)")
    p.add_argument("--route-rules", metavar="FILE",
                   help="the rules --route-agent decides by: a JSON file of "
                        "sentences about the session, the ask and the last "
                        "round, and what each one changes about planning "
                        "the turn while it is true. A sample ships as "
                        "salt/agents/route_rules_sample.json")
    p.add_argument("--route-policy", choices=("rule", "model"),
                   default="rule",
                   help="what decides which turns are planned under "
                        "--route-agent: the rules file, or the model itself. "
                        "EXPERIMENTAL: the model is asked once per turn, and "
                        "what it proposes is clamped against this session's "
                        "own limits exactly as a written rule is (default: "
                        "rule)")
    p.add_argument("--route-rules-allow-examples", action="store_true",
                   help="load the route rules a file marks as examples too. "
                        "They are written down to be read rather than run, "
                        "and none of them has been measured on your own "
                        "conversations (default: examples are skipped and "
                        "the rest of the file still loads)")
    p.add_argument("--mcp", metavar="FILE", default=None,
                   help="offer the chat model the tools of the MCP servers "
                        "this file names, in the JSON other clients read: "
                        "{\"mcpServers\": {\"NAME\": {\"command\": ..., "
                        "\"args\": [...], \"env\": {...}, \"allow\": "
                        "[...]}}}. A tool runs after a yes at the prompt, "
                        "and one named under allow without a question. A "
                        "scripted run offers the allowed ones alone "
                        "(default: no servers and no tools)")
    p.add_argument("--mcp-pick", choices=("auto", "step", "first", "off"),
                   default="auto",
                   help="who sees to it that a tool is used. A small model "
                        "forgets its tools, above all after a talk that "
                        "needed none. step: it is asked before a turn, with "
                        "the message alone in front of it, which tool could "
                        "help, and again after every result. The call is "
                        "begun for it, and when it says none the turn is "
                        "answered without tools in sight. first: only the "
                        "first call of a turn is asked for. auto: first for "
                        "a Llama model and step for the others. off: the "
                        "model calls tools by itself, for one that does so "
                        "reliably (default: %(default)s)")
    p.add_argument("--mcp-result-words", type=int, default=1500, metavar="N",
                   help="the most words of one tool result a prompt carries: "
                        "a longer one goes through SALT with the question "
                        "and the model reads the excerpt (default: "
                        "%(default)s)")
    p.add_argument("--mcp-max-calls", type=int, default=6, metavar="N",
                   help="the most tool calls one turn may make (default: "
                        "%(default)s)")
    p.add_argument("--mcp-timeout", type=float, default=60.0,
                   metavar="SECONDS",
                   help="give up on a tool that has not answered for this "
                        "long (default: %(default)g)")
    p.add_argument("--turns", metavar="FILE",
                   help="run a scripted conversation from a JSON array or "
                        "JSONL file instead of the interactive REPL. Each "
                        "item is one user turn, fed in order into the same "
                        "session so SALT's memory builds across them. A "
                        "string item is the message; an object item takes "
                        "its message from --turns-field (default: a common "
                        "key such as question/puzzle/prompt). An item "
                        "{\"offload\": {\"task\": ..., \"target\": ..., "
                        "\"ingest\": ...}} goes to a worker instead of the "
                        "chat model. Works with every backend, including "
                        "--backend vllm-serve.")
    p.add_argument("--turns-field", metavar="KEY", default=None,
                   help="for object items in --turns, the key holding the "
                        "user message (default: auto-detect)")
    p.add_argument("--turns-out", metavar="FILE", default=None,
                   help="write each --turns answer to this JSONL file as "
                        "{id, turn, question, answer, seconds, "
                        "prompt_tokens, engine, conversation}, the last "
                        "naming the session, plus {think} when the "
                        "model reasoned first, {item} for the item's other "
                        "fields, {gold, correct, match, f1} when the item "
                        "carries a reference answer, {reply_end} when the "
                        "reply was cut short, {tools, generations} on a "
                        "turn with the tools of --mcp, {error} on a turn "
                        "that got no answer, and {kind, status, "
                        "worker} on a delegated one")
    p.add_argument("--turns-mode", default="conversation",
                   choices=list(TURNS_MODES),
                   help="how --turns items relate: 'conversation' feeds "
                        "them into one session so memory builds across "
                        "them, 'independent' runs each item in a fresh "
                        "session of its own (a document is attached to the "
                        "item after it, and --doc files to every one) so "
                        "unrelated items never see each other's memory "
                        "(default: conversation)")
    p.add_argument("--turns-timeout", type=float, default=None,
                   metavar="SECONDS",
                   help="under --turns, give up on a turn whose server "
                        "has sent nothing for this long and go on to the "
                        "next item (needs --backend vllm-serve; the row "
                        "records the error)")
    p.add_argument("--turns-resume", action="store_true",
                   help="under --turns with --turns-out, keep the file and "
                        "skip every item it already holds an answer for, "
                        "so a stopped run continues where it left off, in "
                        "the session its rows name")
    p.add_argument("--turns-gold-field", metavar="KEY", default=None,
                   help="which key holds the reference answer in --turns "
                        "items (default: gold, answer, solution or expected "
                        "when one is there); a row is then scored and the "
                        "run ends with its count on the error stream")
    p.add_argument("--turns-template", metavar="TEXT", default=None,
                   help="compose each --turns message from an item's "
                        "fields, as in 'Solve: {puzzle}\\nAnswer:' (\\n is "
                        "a line break); a bare string item is used as it "
                        "is, and this and --turns-field exclude each other")
    return p


def overlap_warnings(roster, personas):
    """Plan targets the planner cannot tell apart, as warning lines.

    Roster workers and target personas together, because the planner is
    shown them together. A warning and never a refusal: --roster auto
    refuses this shape before writing a file, but a file a person wrote
    may know something the rule does not - the note just says what the
    planner will do about it, which is nothing.
    """
    pairs = []
    if roster is not None:
        pairs.extend((e.name, e.notes) for e in roster.workers)
    pairs.extend((p.name, p.notes) for p in (personas or {}).values()
                 if p.is_target)
    return [f"note: {first!r} and {second!r} are both described with "
            f"{', '.join(shared)} - the planner has no reason to send "
            f"one piece here and the other there"
            for first, second, shared in provision.note_overlaps(pairs)]


PERSONAS_FALLBACK = (
    "--personas is on, so this session keeps its agent layer without "
    "the roster: the loaded roles ride the chat model, pieces run one "
    "at a time on it, and nothing else is started.")


def auto_roster(args):
    """Resolve --roster auto for this launch.

    Returns (path, None) with the fitted roster written and reported,
    (None, None) when the fit refused but --personas keeps the agent
    layer on the session's own chat model, or (None, error) when the
    launch must stop. The refusal arithmetic is printed either way: as
    information when the session falls back, as the error when it
    cannot. A machine too small to hold a second model is exactly the
    machine the personas fallback exists for, so a refusal there is a
    tier change, not a failure.
    """
    chat_cards = [int(c) for c in (parse_gpu_list(args.gpu) or ())]
    if not chat_cards:
        chat_cards = [i for i in (cuda_index(args.device),)
                      if i is not None]
    try:
        fit = provision.fit_session(
            list_models(),
            provision.chat_alias_for(list_models(), args.model),
            backend=args.backend,
            chat_gpus=[] if args.backend == "vllm-serve" else chat_cards,
            chat_mem_util=args.gpu_mem_util,
            bge_gpu=cuda_index(args.bge_device or args.device))
    except provision.ProvisionError as exc:
        if args.personas:
            print(f"--roster auto: {exc}")
            print(PERSONAS_FALLBACK)
            return None, None
        return None, f"--roster auto: {exc}"
    if not fit.ok:
        if args.personas:
            print(fit.report())
            print(PERSONAS_FALLBACK)
            return None, None
        return None, fit.report()
    path = provision.write_roster(fit, SESSIONS_DIR / args.conversation_id)
    print(fit.with_path(path).report())
    return str(path), None


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):   # a sign it lacks ends no turn
        sys.stdout.reconfigure(errors="replace")
    args = build_parser().parse_args(argv)

    if parse_memory_cap(args.memory_cap) is None:
        print("--memory-cap must be 'off', 'auto', 'window', or a "
              "positive token count", file=sys.stderr)
        return 1
    if args.turns_timeout is not None and not (
            math.isfinite(args.turns_timeout) and args.turns_timeout > 0):
        print("--turns-timeout must be a positive number of seconds",
              file=sys.stderr)
        return 1
    if args.turns_resume and not args.turns_out:
        print("--turns-resume needs --turns-out, the file it continues",
              file=sys.stderr)
        return 1
    if not all(math.isfinite(m) and m >= 0
               for m in (args.scope_margin, args.scope_peak_margin)):
        print("--scope-margin and --scope-peak-margin must be zero or "
              "more", file=sys.stderr)
        return 1
    if args.tail < 0:
        print("--tail must be 0 or more", file=sys.stderr)
        return 1
    if args.offload_timeout is not None and not (
            math.isfinite(args.offload_timeout) and args.offload_timeout > 0):
        print("--offload-timeout must be a positive number of seconds",
              file=sys.stderr)
        return 1
    if not (math.isfinite(args.summary_themes)
            and 0 <= args.summary_themes < 1):
        print("--summary-themes must be a percentile from 0 up to, not "
              "including, 1", file=sys.stderr)
        return 1
    if not (math.isfinite(args.summary_lam) and 0 < args.summary_lam < 1):
        print("--summary-lam must be strictly between 0 and 1",
              file=sys.stderr)
        return 1

    if args.mcp_result_words < 1 or args.mcp_max_calls < 1 or not (
            math.isfinite(args.mcp_timeout) and args.mcp_timeout > 0):
        print("--mcp-result-words, --mcp-max-calls and --mcp-timeout must be "
              "more than zero", file=sys.stderr)
        return 1
    mcp_specs = None
    if args.mcp:
        from salt.mcp.client import ConfigError, installed, load_config
        if not installed():
            print('--mcp needs the optional MCP install: pip install -e '
                  '".[mcp]"', file=sys.stderr)
            return 1
        try:
            mcp_specs = load_config(args.mcp)
        except ConfigError as exc:
            print(f"--mcp: {exc}", file=sys.stderr)
            return 1

    try:
        gpus = parse_gpu_list(args.gpu)
        check_gpus(gpus)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    device_named = args.device
    args.device, args.bge_device, args.gpu_mem_util, cuda_order = \
        resolve_gpu_devices(gpus, args.device, args.bge_device,
                            args.gpu_mem_util)
    if cuda_order:
        # export before load_bge (the first CUDA init) so the parent process
        # (BGE) and the vllm worker enumerate cards the same way - otherwise
        # an index could name different physical cards for BGE and the model
        os.environ["CUDA_DEVICE_ORDER"] = cuda_order

    if args.add is not None:
        try:
            cfg = register_model(
                args.add, alias=args.alias, dtype=args.dtype, force=args.force,
                on_config=lambda c: warn_unloadable(c, args.backend))
        except (RegistryError, OSError) as exc:
            print(exc, file=sys.stderr)
            return 1
        print(f"Registered {cfg['hf_id']} as {cfg['alias']!r} -> {cfg['path']}")
        return 0
    if args.alias or args.dtype or args.force:
        print("note: --alias, --dtype and --force only matter with --add.")
    if args.remove is not None:
        try:
            alias, folder = remove_model(args.remove)
        except (RegistryError, OSError) as exc:
            print(exc, file=sys.stderr)
            return 1
        print(f"Removed {alias!r} from the registry.")
        if folder:
            print(f"The files of the model stay in {folder}\n"
                  f"Delete that folder yourself if nothing else needs it.")
        return 0
    if args.list:
        print_models()
        return 0

    if args.backend == "vllm":
        # answered by the driver alone, so vllm can still fork its engine
        os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
    if not device_named and not torch.cuda.is_available():
        if args.backend == "vllm":
            print("--backend vllm needs a CUDA GPU and none was found. The "
                  "default backend runs on the CPU.", file=sys.stderr)
            return 1
        if gpus:
            print("--gpu names a CUDA GPU and none was found. Without it the "
                  "chat runs on the CPU.", file=sys.stderr)
            return 1
        args.device = "cpu"
        print("No CUDA GPU found: running on the CPU, which is slower.")

    if args.conversation_id and not valid_session_id(args.conversation_id):
        print("--conversation-id takes at most 255 letters, digits, '.', "
              "'_' and '-', and starts with a letter or a digit.",
              file=sys.stderr)
        return 1
    budget = normalize_budget(args.budget_pct)
    if budget is None:
        print("--budget-pct must be in (0, 1], or 0-100 as a percentage.",
              file=sys.stderr)
        return 1
    args.budget_pct = budget
    if args.offload_budget_pct:
        args.offload_budget_pct = normalize_budget(args.offload_budget_pct)
        if args.offload_budget_pct is None:
            print("--offload-budget-pct must be from 0 to 1, or 0-100 as a "
                  "percentage.", file=sys.stderr)
            return 1
    # isfinite: argparse's type=float happily parses "nan" and "inf"; nan
    # even passes a <= 0 check and would then show up as enabled in /stats
    if args.coverage_half_life is not None and not (
            math.isfinite(args.coverage_half_life)
            and args.coverage_half_life > 0):
        print("--coverage-half-life must be a positive, finite number of "
              "turns.", file=sys.stderr)
        return 1
    if args.episode_gap is not None and not (
            math.isfinite(args.episode_gap) and args.episode_gap > 0):
        print("--episode-gap must be a positive, finite number of hours.",
              file=sys.stderr)
        return 1
    # strictly inside (0, 1): 1.0 means "no down-weighting" (use no flag
    # instead) and 0.0 would erase model rows from the profile outright
    if args.assistant_weight is not None and not (
            math.isfinite(args.assistant_weight)
            and 0 < args.assistant_weight < 1):
        print("--assistant-weight must be strictly between 0 and 1.",
              file=sys.stderr)
        return 1
    # strictly inside (0, 1): 1.0 means "no damping" (use no flag instead)
    # and 0.0 is a falsy total-amnesia trap the enable-check would skip
    if args.shift_damping is not None and not (
            math.isfinite(args.shift_damping)
            and 0 < args.shift_damping < 1):
        print("--shift-damping must be a scale strictly between 0 and 1 "
              "(e.g. 0.25).", file=sys.stderr)
        return 1
    if not (math.isfinite(args.shift_margin) and args.shift_margin >= 0):
        print("--shift-margin must be a non-negative, finite cosine drop.",
              file=sys.stderr)
        return 1
    if not (math.isfinite(args.shift_query_boost)
            and args.shift_query_boost >= 1):
        print("--shift-query-boost must be a finite multiplier >= 1 "
              "(1 leaves the query mass unchanged).", file=sys.stderr)
        return 1
    # strictly inside (0, 1): 1.0 can never fire on distinct sentences
    # (exact repeats are already hash-deduped) and BGE cosines run hot, so
    # a threshold at or below 0 would suppress every conversation sentence
    if args.dedup_cos is not None and not (
            math.isfinite(args.dedup_cos) and 0 < args.dedup_cos < 1):
        print("--dedup-cos must be a cosine threshold strictly between 0 "
              "and 1 (e.g. 0.92).", file=sys.stderr)
        return 1
    # the round refuses any other depth when it runs, and a refusal that
    # waits for the first planned turn has arrived too late to be useful
    if args.agent_rounds not in range(1, orchestrator.MAX_DEPTH + 1):
        print(f"--agent-rounds must be 1 or {orchestrator.MAX_DEPTH} "
              f"({orchestrator.MAX_DEPTH} lets the orchestrator ask for "
              f"one more thing, and there is no third round).",
              file=sys.stderr)
        return 1
    for flag, limit in (
            ("--agent-max-delegations", args.agent_max_delegations),
            ("--offload-context-cap", args.offload_context_cap),
            ("--offload-ingest-cap", args.offload_ingest_cap)):
        if (limit or 0) < 0:
            print(f"{flag} must be 0 or more.", file=sys.stderr)
            return 1
    if not (math.isfinite(args.agent_max_wall) and args.agent_max_wall >= 0):
        print("--agent-max-wall must be a finite number of seconds, 0 or "
              "more.", file=sys.stderr)
        return 1
    if not (math.isfinite(args.gpu_mem_util) and 0 < args.gpu_mem_util <= 1):
        print("--gpu-mem-util must be a fraction in (0, 1].", file=sys.stderr)
        return 1
    if args.max_model_len < 0:
        print("--max-model-len must be >= 0 (0 = the model's own window).",
              file=sys.stderr)
        return 1
    if args.max_model_len and args.backend != "vllm":
        print(f"note: --backend {args.backend} ignores --max-model-len. It "
              f"is for --backend vllm and for saltServe.")
    if args.max_new_tokens is not None and args.max_new_tokens < 1:
        print("--max-new-tokens must be 1 or more.", file=sys.stderr)
        return 1
    if args.server_url and "://" not in args.server_url:
        args.server_url = f"http://{args.server_url}"
    if not args.server_url.lower().startswith(("http://", "https://")):
        print("--server-url must start with http:// or https://",
              file=sys.stderr)
        return 1

    # load a scripted-turns file up front so a bad path or format fails
    # before the model is loaded
    turns = None
    if args.turns:
        if args.turns_template and args.turns_field:
            print("--turns-template composes the message from an item's "
                  "fields and --turns-field names the field that holds "
                  "it: pass one of them", file=sys.stderr)
            return 1
        try:
            turns = load_turns(args.turns, args.turns_field,
                               args.turns_gold_field, args.turns_template)
            gone = [d for d in (*args.doc, *(t.text for t in turns
                                             if t.kind == "doc"))
                    if not Path(d).expanduser().is_file()]
            if gone and not args.turns_resume:
                raise ValueError(
                    f"no such file to attach: {', '.join(gone)}")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"--turns: {exc}", file=sys.stderr)
            return 1
        if not turns:
            print(f"--turns: {args.turns} has no turns", file=sys.stderr)
            return 1
        try:
            if args.turns_out:
                args.turns_out = ready_output(args.turns_out,
                                              args.turns_resume)
            if (args.turns_resume and args.turns_mode == "conversation"
                    and not args.conversation_id):
                args.conversation_id = resumed_session(args.turns_out)
        except (OSError, ValueError) as exc:
            print(exc, file=sys.stderr)
            return 1

    # same reason for the roster: a bad entry, or a worker whose weights
    # are missing, must fail before the chat model is loaded
    roster = None
    fresh = not (args.conversation_id
                 and (SESSIONS_DIR / args.conversation_id).exists())
    if args.roster == provision.AUTO:
        # the fitted file is named after the session it was fitted for,
        # so the id is settled here and the launch below reuses it
        args.conversation_id = args.conversation_id or fresh_conversation_id()
        if not valid_session_id(args.conversation_id):
            print(f"--conversation-id: {args.conversation_id!r} is not a "
                  f"valid session name.", file=sys.stderr)
            return 1
        args.roster, error = auto_roster(args)
        if error:
            print(error, file=sys.stderr)
            return 1
    if args.roster:
        try:
            roster = load_roster(args.roster)
        except RosterError as exc:
            print(f"--roster: {exc}", file=sys.stderr)
            return 1

    # personas fail here too: a role file that will not load, or one
    # riding a worker this session does not have, must say so before
    # the chat model is loaded
    personas = {}
    if args.personas:
        paths = [sample_dir() if p == "samples" else p
                 for p in args.personas]
        try:
            personas = bind(load_personas(paths), roster)
        except PersonaError as exc:
            print(f"--personas: {exc}", file=sys.stderr)
            return 1
    for line in overlap_warnings(roster, personas):
        print(line)

    # and the same reason again: a rules file that will not load must
    # say so before a conversation starts selecting under it
    if args.switch_agent and args.switch_rules and args.switch_policy != "model":
        try:
            rules.load(args.switch_rules,
                       allow_examples=args.switch_rules_allow_examples)
        except (OSError, rules.RuleError) as exc:
            print(f"--switch-rules: {exc}", file=sys.stderr)
            return 1

    if (args.route_agent and args.route_rules and args.agent
            and args.route_policy != "model"):
        try:
            route_rules.load(args.route_rules,
                             allow_examples=args.route_rules_allow_examples)
        except (OSError, rules.RuleError) as exc:
            print(f"--route-rules: {exc}", file=sys.stderr)
            return 1

    models = list_models()
    if args.model:
        try:
            cfg = resolve_model(args.model)
        except RegistryError as exc:
            print(exc, file=sys.stderr)
            return 1
    elif len(models) == 1:
        cfg = models[0]
    else:
        if models or broken_entries():
            print("Pick a model with --model. Registered models:")
            print_models()
        else:
            print("No models registered yet. Add one with: saltChat --add <hf_id>")
        return 1
    # a server holds the weights itself, the tokenizer is all it takes here
    if not cfg["downloaded"] and not (args.backend == "vllm-serve"
                                      and os.path.isdir(cfg["path"])):
        print(missing_weights(cfg), file=sys.stderr)
        return 1

    cfg = with_reply_limit(cfg, args.max_new_tokens)

    # pinning order: BGE encoder first (tiny), then the session trie
    # (CPU/RAM, resumes from disk), then the chat LLM - all stay resident
    bge_device = args.bge_device or args.device
    print(f"Loading BGE encoder {BGE_MODEL} on {bge_device}")
    if bge_device == "cpu" and (args.device != "cpu"
                                or args.backend == "vllm-serve"):
        spare_the_cpu()
    bge_tok, bge_model = load_bge(BGE_MODEL, bge_device)

    conversation_id = args.conversation_id or fresh_conversation_id()
    try:
        trie = SessionTrie(conversation_id, cache_dir=SESSIONS_DIR,
                           model_name=BGE_MODEL,
                           budget_pct_default=args.budget_pct)
    except Exception as exc:
        print(f"Could not open session {conversation_id!r}: {exc}",
              file=sys.stderr)
        return 1
    if trie.is_loaded:
        print(f"Resumed session {conversation_id!r}: {trie.n_sentences} "
              f"sentences over {trie.n_turns} turns.")
        warn_load_repair(trie, bge_tok, bge_model, bge_device)
    else:
        print(f"New session {conversation_id!r}.")
    take_in(trie, bge_tok, bge_model, bge_device)

    try:
        runner = make_runner(cfg, device=args.device, backend=args.backend,
                             **backend_opts(args))
    except (Exception, KeyboardInterrupt) as exc:
        support.report_failure(cfg, exc, args.backend, file=sys.stderr)
        if fresh and not trie.is_loaded:
            drop_empty_session(SESSIONS_DIR / conversation_id)
        return 1
    state = ChatState(args, bge_tok, bge_model, runner, trie, roster,
                      personas)
    report_full_attachments(state)

    leave_on_signals()
    if args.workers_autostart and state.roster is not None:
        start_all_workers(state)
    elif args.workers_autostart:
        print("--workers-autostart starts the workers of a --roster FILE, "
              "and this session has none.")

    code = 0
    try:
        if mcp_specs is not None:
            open_tools(state, mcp_specs, args, scripted=turns is not None)
        if turns is not None:
            score = run_turns(state, turns, args.turns_out, args.turns_mode,
                              args.turns_timeout, args.turns_resume, args.doc)
            code = 1 if score["failed"] else 0
        else:
            attach_docs(state, args.doc)
            repl(state)
    finally:
        # leaving already: the hangup that follows the end of input must
        # not cut the save or the stop of a server. Python reports one it
        # finds ignored by then as an error, so it goes to nobody instead
        for sig in LEAVE_SIGNALS:
            signal.signal(sig, lambda signum, frame: None)
        if state.tools is not None:
            held = signal.signal(signal.SIGINT, lambda signum, frame: None)
            state.tools.servers.close(slow=lambda: print(
                "Stopping the MCP servers ...", flush=True))
            signal.signal(signal.SIGINT, held)
        print(saved_line(state.trie, close_ingest(state)))
        if state.runner is not None:
            try:
                state.runner.unload()
            except KeyboardInterrupt:
                pass
    return code


if __name__ == "__main__":
    sys.exit(main())
