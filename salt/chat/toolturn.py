# -*- coding: utf-8 -*-
"""A turn answered with tools at hand.

The chat model is offered the tools, each call it writes is put to the
person, run and answered with what came back, and the turn ends with the
first reply that holds no call. The conversation keeps the question and
that reply, as on any other turn. The calls and all they returned go to a
file in the session's folder.
"""

import json
import time
from collections import Counter
from dataclasses import dataclass, replace

from salt.agents import protocol, thinking
from salt.chat import tools
from salt.chat.asked import is_question
from salt.chat.runner import (BEGIN_KEY, render_prompt, SPECIAL_KEY,
                              TEMPLATE_KEY)
from salt.engine.chat_text import count_words
from salt.engine.session_trie import TOOL_RESULT
from salt.mcp.client import can_do
from salt.mcp.text import day_note, unfolded, words_in

RESULT_WORDS = 1500
MAX_CALLS = 6
CALL_SECONDS = 60.0
# tokens kept free behind the results for the messages around them, and
# the tokens one word may cost before the text is cut by tokens instead
ROOM_RESERVE = 256
TOKENS_PER_WORD = 4
# a result this short is always read, and a turn with less room than this
# makes no more calls
LEAST_ROOM = 64
NO_ROOM = ("(The tool ran, but the conversation leaves no room for what it "
           "returned. Say that you could not read it.)")
LEFT_OUT = ("\n\n({} not run, and no more can be made in this turn. Say "
            "so.)")
# the most tokens that memory and the calls of old turns leave to a call
# and its result
MEMORY_LEAVES = 1024
ONCE, ALWAYS, NO = "once", "always", "no"
AUTO, NEVER, FIRST, STEP = "auto", "off", "first", "step"
PICK_TOKENS = 16
# what the next prompts still show of the calls of the latest turns
SEEN_TURNS, SEEN_CALLS, SEEN_WORDS = 3, 2, 40


@dataclass(frozen=True)
class Limits:
    result_words: int = RESULT_WORDS
    calls: int = MAX_CALLS
    seconds: float = CALL_SECONDS


class ToolDesk:
    """The session's tools: the servers behind them, what may run without
    a question, and which of them the chat model can be offered."""

    def __init__(self, servers, limits=None, may_run=None, scripted=False,
                 ask=AUTO):
        self.servers = servers
        self.limits = Limits() if limits is None else limits
        # may_run(tool, arguments) -> once, always or no. A scripted run
        # has nobody to ask, so it offers the allowed tools alone
        self.may_run = may_run
        self.scripted = scripted
        self.on = True
        # ask the model for the name of the tool it needs, if any, offer it
        # that tool alone and begin the call for it: never, before the turn,
        # before every step of it, or whichever of the two suits the model
        self.ask = ask
        # the calls of the latest turns stay in the prompts that show those
        # turns: a history of answers without one teaches a model to do
        # without, and to say that things are done
        self.trace = True
        self.seen = []
        # the number of this turn, and the last turn each call was made in
        self.turn, self.latest = 0, {}
        self.always = set()
        self.stats = Counter()
        self.listed = {}
        self._forms = {}
        self._openings = {}
        self._words = {}
        self._cost = None
        self.refresh()

    def refresh(self):
        """Read the tools of the servers that are up, after a start or an
        end of one."""
        rows = [(s.name, t.name, t.description, t.input_schema,
                 t.name in s.spec.allow, can_do(t))
                for s in self.servers.servers if s.state == "ready"
                for t in s.tools]
        self.listed, self._cost = tools.named(rows), None

    def forget(self):
        """A new conversation: nothing is allowed in it yet and nothing was
        called."""
        self.always.clear()
        self.latest.clear()
        self.stats.clear()
        self.seen = []

    def note(self, question, reply, made):
        """Keep a turn's calls for the prompts that will show the turn. One
        without calls counts where an earlier one has the same words."""
        if self.trace and reply and (made or any(
                turn[:2] == (question, reply) for turn in self.seen)):
            self.seen = (self.seen + [(question, reply, made)])[-SEEN_TURNS:]

    def traced(self, messages, turns=SEEN_TURNS):
        """The messages of a prompt with the calls of the latest turns in it
        put back between the question and the reply, the newest first: two
        turns may have the same words."""
        out, seen = list(messages), self.seen[-turns:] if turns else []
        for i in range(len(out) - 1, 0, -1):
            said = out[i - 1]["content"], out[i]["content"]
            at = [k for k, turn in enumerate(seen) if turn[:2] == said]
            if at and out[i]["role"] == "assistant":
                out[i:i], seen = seen[at[-1]][2], seen[:at[-1]]
        return out

    def asks(self, runner):
        """When this runner's model is asked for a name. Never when its
        template has it think in front of every reply. A Llama model answers
        after a first result in place of naming a second tool, and calls one
        by itself when it has them in sight, so it is asked once."""
        if self.ask == NEVER or thinking.template_opens(
                runner.tokenizer, silent(runner)):
            return NEVER
        if self.ask != AUTO:
            return self.ask
        return FIRST if self.form(runner)[0] == tools.LLAMA else STEP

    def repeats(self, key):
        """Whether one of the latest turns made this very call too."""
        before, self.latest[key] = self.latest.get(key), self.turn
        return before is not None and self.turn - before <= SEEN_TURNS

    def form(self, runner):
        """(form, why not) of the calls this runner's model writes."""
        if runner.alias not in self._forms:
            self._forms[runner.alias] = tools.form_of(runner.tokenizer,
                                                      template_kwargs(runner))
        return self._forms[runner.alias]

    def opening(self, runner, name):
        """The text a call of this tool begins with."""
        if runner.alias not in self._openings:
            self._openings[runner.alias] = tools.opening_of(
                runner.tokenizer, self.form(runner)[0],
                template_kwargs(runner))
        return self._openings[runner.alias].replace(tools.PROBE, name)

    def words(self, runner):
        """The control words of this runner's model."""
        if runner.alias not in self._words:
            self._words[runner.alias] = tools.control_words(runner.tokenizer)
        return self._words[runner.alias]

    def offered(self, runner):
        """The tools a turn of this runner's model is given."""
        if not self.on or runner is None or self.form(runner)[0] is None:
            return {}
        return {name: t for name, t in self.listed.items()
                if t.allowed or not self.scripted}

    def settings(self, runner, offer, begun=""):
        """What a call to the runner carries beside the messages."""
        form = self.form(runner)[0]
        out = {}
        if offer:
            out[TEMPLATE_KEY] = {**template_kwargs(runner),
                                 **tools.template_settings(
                                     form, offer, self.words(runner))}
        if begun:
            out[TEMPLATE_KEY].update({thinking.KEY: False, BEGIN_KEY: begun})
        if form == tools.MISTRAL:
            out[SPECIAL_KEY] = False
        return out

    def costs(self, runner):
        """The tokens of the question which tool a turn needs, and those of
        the whole list and its guide in a prompt that offers it. Either is
        0 where this runner's model is given none."""
        offer, when = self.offered(runner), self.asks(runner)
        if not offer:
            return 0, 0
        key = (runner.alias, when, tuple(offer))
        if self._cost is None or self._cost[0] != key:
            ask = 0 if when == NEVER else len(runner.tokenizer(
                tools.pick_question(offer), add_special_tokens=False
                ).input_ids)
            probe = [{"role": "system", "content": "x"},
                     {"role": "user", "content": "x"}]
            with_tools = [{"role": "system", "content": guided("x")},
                          probe[1]]
            listed = 0 if when == STEP else (
                size(runner, with_tools,
                     self.settings(runner, offer)[TEMPLATE_KEY])
                - size(runner, probe, template_kwargs(runner)))
            self._cost = (key, ask, listed)
        return self._cost[1:]

    def reserve(self, runner, tail):
        """The tokens that memory leaves to a turn with tools: for the list
        where every prompt carries it, for the calls of old turns, and for
        a call and its result."""
        ask, listed = self.costs(runner)
        return (0 if ask else listed) + self.spare(runner, tail)

    def spare(self, runner, tail):
        """The part of that which a turn without a call does not use."""
        if not any(self.costs(runner)):
            return 0
        told, room = self.traced(tail), leaves(runner)
        if len(told) > len(tail):
            room += min(size(runner, told) - size(runner, tail), room)
        return room


def leaves(runner):
    """The part of a window that is kept for a call and its result."""
    return min((runner.input_budget() or 0) // 8, MEMORY_LEAVES)


def guided(system):
    """The system message of a turn with tools at hand."""
    for rule, reworded in tools.REWORDED:
        system = system.replace(rule, reworded)
    return f"{system}\n\n{tools.GUIDE}"


def template_kwargs(runner):
    return dict(((getattr(runner, "cfg", None) or {}).get("gen") or {}).get(
        TEMPLATE_KEY) or {})


def silent(runner):
    """The same with thinking asked off, where a template knows of it."""
    return {**template_kwargs(runner), thinking.KEY: False}


def size(runner, messages, kwargs=None):
    """The tokens of a prompt as the runner renders it."""
    text, chat = render_prompt(runner.tokenizer, messages, kwargs)
    return len(runner.tokenizer(text, add_special_tokens=not chat).input_ids)


class Selector:
    """The session's encoder under the one-shot compressor's settings."""

    def __init__(self, state):
        from salt.compress import build_parser
        from salt.engine import dataset_modes
        self.args = build_parser().parse_args(["--output", "-"])
        dataset_modes.resolve_mode_defaults(self.args)
        self.args.device = self.device = state.bge_device
        self.tokenizer, self.model = state.bge_tok, state.bge_model

    def ready(self):
        return self


def excerpt(state, text, question, words):
    """The `words` words of a text that answer the question best, each
    sentence on a line of its own, in the text's order."""
    from salt.mcp.server import compress_text
    return compress_text(Selector(state), text, 1.0, question,
                         max_chars=None, most=words, delim="\n",
                         links=True)["compressed"]


def shortened(text, words=SEEN_WORDS):
    """The beginning of a result, for a prompt that shows an old turn. A
    text without spaces is one word, however long it is."""
    kept = text.split(None, words)
    if len(kept) <= words and len(text) <= 8 * words:
        return text
    return " ".join(kept[:words])[:8 * words] + (
        " ... [shortened. Call the tool again to read the rest.]")


def first_tokens(runner, text, n):
    ids = runner.tokenizer(text, add_special_tokens=False).input_ids
    return text if len(ids) <= n else runner.tokenizer.decode(ids[:n])


class ToolRound:
    """One turn's calls and its reply.

    Yields what the screen shows, the way a reply streams. `kept` is what
    the turn is remembered by: the reply that ended it, and nothing of
    the calls before."""

    def __init__(self, desk, question, settle=None):
        self.desk = desk
        self.question = question
        # the encoder is the ingest worker's too, one at a time
        self.settle = settle or (lambda: None)
        self.kept = ""
        self.calls = []
        self.generations = []
        self.made = {}
        # the model asked for the same thing twice: it goes on in circles,
        # and answers better with the tools out of its sight
        self.stuck = False
        self.full = False
        self.picks = []
        self.trace = []
        # the tools that ran into the time limit
        self.late = set()
        # (name, call, text) of the results the server file says to remember
        self.kept_results = []
        self.fresh_line = True

    # ── what the screen shows ────────────────────────────────────────────
    def _show(self, text):
        if text:
            self.fresh_line = text.endswith("\n")
        return text

    def _line(self, text):
        lead = "" if self.fresh_line else "\n"
        self.fresh_line = True
        return f"{lead}{text}\n"

    # ── one generation ───────────────────────────────────────────────────
    def _generate(self, runner, form, messages, offer, begun=""):
        screen = tools.Screen(form)
        pieces, t0 = [begun], time.monotonic()
        screen.feed(begun)
        stream = runner.stream_chat(messages, **self.desk.settings(
            runner, offer, begun))
        try:
            for piece in stream:
                pieces.append(self._clean(runner, form, piece))
                shown = screen.feed(pieces[-1])
                if shown:
                    yield self._show(shown)
        finally:
            if hasattr(stream, "close"):
                stream.close()
            raw = "".join(pieces)
            # an interrupt leaves behind what stood on the screen
            self.kept = screen.text[:screen.shown]
            stats = getattr(runner, "last_engine_stats", None) or {}
            self.generations.append({
                "prompt_tokens": getattr(runner, "last_prompt_tokens", None),
                "cached_tokens": stats.get("apc_cached_tokens"),
                "reply_tokens": len(runner.tokenizer(
                    raw, add_special_tokens=False).input_ids),
                "end": getattr(runner, "finish_reason", None),
                "seconds": round(time.monotonic() - t0, 3)})
        return raw, screen

    @staticmethod
    def _clean(runner, form, piece):
        """Without the closing token that comes along where control tokens
        are asked for."""
        end = getattr(runner.tokenizer, "eos_token", None)
        return (piece.removesuffix(end) if form == tools.MISTRAL and end
                else piece)

    # ── one call ─────────────────────────────────────────────────────────
    def _run(self, state, call, offer, messages):
        """What the model reads as the result of one call, after the lines
        that tell the person about it."""
        desk, tool = self.desk, offer.get(call.name)
        record = {"turn": state.trie.n_turns, "question": self.question,
                  "server": tool.server if tool else "",
                  "tool": tool.tool if tool else call.name,
                  "arguments": call.arguments}
        why = call.error or (
            "" if tool else f"the server of {call.name} failed before")
        if why:
            key = tools.CUT if why == tools.CUT else call.raw
            self.stuck |= key in self.made
            self.made[key] = why
            yield self._line(f"[tool] a call that cannot be run: "
                             f"{tools.visible(why)}")
            names = ", ".join(offer) or "none"
            return self._file(state, record, "broken", call.raw,
                              f"Error: the call was not run, because {why}. "
                              f"The tools are: {names}.")
        name = tools.visible(tool.tool)
        label = f"{tools.visible(tool.server)} / {name}"
        key = (call.name, json.dumps(call.arguments, sort_keys=True))
        if key in self.made:
            self.stuck = True
            yield self._line(f"[tool] {label}: the same call again, not run")
            return self._file(state, record, "repeated", "", self.made[key])
        said = tools.shown_arguments(call.arguments, 300)
        again = desk.repeats(key) and not tool.allowed
        if tool.allowed:
            answer = "allowed"
        elif (tool.server, tool.tool) in desk.always and not again:
            answer = ALWAYS
        else:
            if again:
                yield self._line(f"[tool] {label}: the same call as in a "
                                 f"turn before")
            if not self.fresh_line:
                yield self._show("\n")
            answer = (desk.may_run(tool, call.arguments) if desk.may_run
                      else NO)
            if answer == ALWAYS:
                desk.always.add((tool.server, tool.tool))
        record["asked"] = answer
        if answer == NO:
            self.made[key] = tools.REFUSED
            yield self._line(f"[tool] {label}: not run")
            return self._file(state, record, "refused", "", tools.REFUSED)
        if answer in ("allowed", ALWAYS):
            yield self._line(f"[tool] {label} {said}")
        try:
            out = desk.servers.call(tool.server, tool.tool, call.arguments,
                                    desk.limits.seconds)
        except KeyboardInterrupt:
            self._file(state, record, "interrupted", "", "")
            raise
        self.made[key] = tools.AGAIN
        record["seconds"] = round(out.seconds, 3)
        if out.status == "died":
            desk.refresh()
        if out.status in ("died", "timeout", "denied"):
            self.late.add(call.name)
            yield self._line(f"[tool] {name}: {tools.visible(out.text)}")
            why = tools.harmless(out.text, desk.words(state.runner))
            return self._file(state, record, out.status, "",
                              f"Error: {why}. Answer without this tool.")
        # the size stands there while a long result is being read through
        words = words_in(out.text)
        yield self._show(
            f"{'' if self.fresh_line else chr(10)}[tool] {name}: "
            f"{'an error, ' if out.status == 'error' else ''}{words:,} "
            f"word{'' if words == 1 else 's'} in {out.seconds:.1f}s")
        try:
            given, note = self._given(state, out.text, words, messages, offer)
        except BaseException:
            self._file(state, record, "interrupted", out.text, "")
            raise
        if (out.status == "ok"
                and tool.tool in desk.servers[tool.server].spec.remember):
            self.kept_results.append((
                tools.source_name(tool.name, call.arguments),
                f"{TOOL_RESULT}{tool.server}/{tool.tool} {key[1]}", out.text))
        record.update(words=words,
                      given=count_words(given) if note else words)
        yield self._show(f"{note}\n")
        if out.status == "error" and not given.lower().startswith("error"):
            given = f"Error: {given}"
        return self._file(state, record, out.status, out.text,
                          given or "(the tool returned nothing)")

    def _left(self, runner, messages, offer, begun=""):
        """The tokens a prompt of these messages and tools leaves free, None
        where the window is not known."""
        budget = runner.input_budget()
        return budget and budget - size(
            runner, messages, self.desk.settings(runner, offer, begun).get(
                TEMPLATE_KEY))

    def _shorter(self):
        """The oldest exchange makes room. Memory still has it."""
        messages = self.prompts[0]
        end = next((i for i in range(2, self.turn + 1)
                    if messages[i]["role"] == "user"), 0)
        for rows in self.prompts:
            del rows[1:end]
        self.turn -= max(0, end - 1)
        return end

    def _fits(self, runner, made):
        """Whether the window has room for a call and for a short result.
        Old exchanges make room only where that is enough."""
        rows = self.prompts[0]
        left = self._left(runner, rows[:1] + rows[self.turn:] + made, {})
        if left is None or left < LEAST_ROOM:
            return left is None
        while (self._left(runner, rows + made, {}) < LEAST_ROOM
               and self._shorter()):
            pass
        return True

    def _free(self, runner, messages, offer, alone):
        """The tokens that the prompts after a result leave to it. Before
        every step the model names one tool, and so it does where the list
        would take the room away. The question for that name shows this turn
        alone."""
        when = self.desk.asks(runner)
        left = 0 if when == STEP else self._left(runner, messages, offer)
        if when == STEP or (when == FIRST
                            and left < runner.input_budget() // 4):
            name = max(offer, key=lambda n: len(json.dumps(offer[n].spec)))
            left = min(self._left(runner, messages, {name: offer[name]}),
                       runner.input_budget(PICK_TOKENS)
                       - self.desk.costs(runner)[0]
                       - size(runner, alone, silent(runner)))
        return left

    def _room(self, runner, messages, offer, need):
        """The tokens for a result that has `need` of them."""
        if not runner.input_budget():
            return None
        alone = messages[:1] + messages[self.turn:]
        self.full = (self._free(runner, alone, offer, alone)
                     < ROOM_RESERVE + LEAST_ROOM)
        # after the last call the tools stay out of the next prompt
        last = self.full or len(self.calls) + 1 >= self.desk.limits.calls
        need = ROOM_RESERVE + min(max(need, LEAST_ROOM), leaves(runner))
        while True:
            left = (self._left(runner, messages, {}) if last else
                    self._free(runner, messages, offer, alone))
            if left >= need or not self._shorter():
                return left - ROOM_RESERVE

    def _given(self, state, text, words, messages, offer):
        """What of a result the prompt carries: all of it when it is short
        and fits, else the part that answers the question."""
        if not words:
            return "", ""
        runner, desk = state.runner, self.desk
        text = tools.harmless(text, desk.words(runner))
        limit = desk.limits.result_words
        room = limit * TOKENS_PER_WORD
        have = state.count_tokens(text) or 0
        left = self._room(runner, messages, offer, have)
        if left is not None:
            room = min(room, left)
        if words <= limit and have <= max(room, LEAST_ROOM):
            day = day_note(self.question, text)
            return f"[{day}]\n{text}" if day else text, ""
        if left is not None and left < LEAST_ROOM:
            return NO_ROOM, ", no room for it"
        self.settle()
        laid = unfolded(text)
        have = state.count_tokens(laid) or 1
        want = max(1, min(limit, int(0.9 * room * count_words(laid) / have)))
        # a text with no sentence to choose between is cut where it stands.
        # JSON can spell a control word so that it shows once it is read
        picked = first_tokens(runner, tools.harmless(
            excerpt(state, text, self.question, want) or laid,
            desk.words(runner)), room)
        given = min(words, count_words(picked))
        day = day_note(self.question, picked)
        return (tools.EXCERPT.format(full=words, given=given, day=day and
                                     f" {day}") + picked,
                f", {given:,} of them given to the model")

    def _file(self, state, record, status, result, given):
        """Write one call down and count it. Losing the record of a call
        must not lose the turn."""
        self.desk.stats[status] += 1
        self.desk.stats["seconds"] += record.get("seconds", 0)
        self.calls.append({k: v for k, v in record.items()
                           if k not in ("turn", "question")}
                          | {"status": status})
        try:
            tools.file_call(state.trie.cache_dir,
                            {**record, "status": status, "result": result,
                             "given_text": given})
        except (OSError, ValueError) as exc:
            print(f"[tool] recording this call failed: {exc}")
        return given

    # ── is a tool needed at all ──────────────────────────────────────────
    def _picked(self, state, messages, offer):
        """The tool the model wants to use next, empty when it wants none,
        and None when it thinks aloud in place of saying. Before the first
        call it reads the message alone: with a talk that needed no tool in
        front of it, a small model says none to everything, and with the
        last call in front of it, it names that tool again or none. So a
        message that goes on from a turn with a call is asked about twice.
        After a call it reads the turn so far."""
        system = messages[0]
        if self.calls:
            return self._choice(state.runner, [system] + messages[self.turn:],
                                offer, tools.PICK_NEXT)
        before = messages[:-1][-3:]
        reply = before[-1]["content"] if len(messages) > 2 else ""
        offered = tools.offered(self.question, reply)
        asks = [(offered, tools.PICK if offered or is_question(self.question)
                 else tools.PICK_TOLD)]
        if before[0].get("tool_calls"):
            done = before[0]["tool_calls"][0]["function"]
            asks.append((tools.PICK_AFTER.format(
                name=done["name"], arguments=tools.shown_arguments(
                    done["arguments"], 200)), tools.PICK_ON))
        held = [*state.trie.attached_sources, *state.full_attachments]
        for front, text in asks:
            front = tools.harmless(front, self.desk.words(state.runner))
            name = self._choice(state.runner, [system, {
                "role": "user", "content":
                front + tools.brief(self.question)}], offer, text, held)
            if name != "":
                break
        return name

    def _choice(self, runner, ask, offer, text, held=()):
        t0 = time.monotonic()
        said = tools.harmless(tools.pick_question(offer, text, held),
                              self.desk.words(runner))
        ask[-1] = dict(ask[-1], content=f"{ask[-1]['content']}\n\n{said}")
        reply = "".join(runner.stream_chat(
            ask, max_new_tokens=PICK_TOKENS, do_sample=False,
            **{TEMPLATE_KEY: silent(runner)}))
        name = (None if "<think>" in reply and "</think>" not in reply
                else tools.picked(reply, offer))
        self.picks.append({
            "reply": reply, "tool": name, "seconds":
            round(time.monotonic() - t0, 3), "prompt_tokens":
            getattr(runner, "last_prompt_tokens", None)})
        return name

    # ── the turn ─────────────────────────────────────────────────────────
    def _plain(self, runner, messages):
        """The reply a session without tools gets, prompt and all."""
        for piece in runner.stream_chat(messages):
            self.kept += piece
            yield piece

    def __call__(self, state, messages, memory_block=""):
        desk, runner, untouched = self.desk, state.runner, messages
        desk.turn += 1
        form, every = desk.form(runner)[0], desk.offered(runner)
        ask, turns = desk.asks(runner), len(desk.seen)
        told = plain = desk.traced(messages)
        while len(plain) > len(untouched):
            left = self._left(runner, plain, every if ask == NEVER else {})
            if left is None or left >= leaves(runner):
                break
            # the calls of old turns make room for those of this one
            turns -= 1
            plain = desk.traced(untouched, turns)
        messages = [dict(plain[0], content=guided(plain[0]["content"]))
                    ] + plain[1:]
        self.prompts, self.turn = (messages, plain), len(plain) - 1
        while True:
            more = (every and not self.stuck and not self.full
                    and len(self.calls) < desk.limits.calls)
            offer, begun = (every if more else {}), ""
            if (ask == FIRST and self.calls
                    and (self._left(runner, messages, offer) or 0) < 0):
                ask = STEP
            if more and (ask == STEP or ask == FIRST and not self.calls):
                name = self._picked(state, plain if self.calls else told,
                                    every)
                if name == "" and not self.calls:
                    yield from self._plain(runner, list(untouched))
                    return
                if name:
                    offer = {name: every[name]}
                    begun = desk.opening(runner, name)
                elif name == "":
                    offer = {}
            while ((self._left(runner, messages, offer, begun) or 0) < 0
                   and self._shorter()):
                pass
            raw, screen = yield from self._generate(runner, form, messages,
                                                    offer, begun)
            cut = self.generations[-1]["end"] == "length"
            said, calls = tools.read_calls(raw, form, every, begun, cut)
            if cut:
                calls = tools.finished(calls, form)
            if not calls:
                self.kept = raw
                yield self._show(screen.rest())
                return
            if not more:
                self.kept = said
                seen = protocol.reply_text(screen.text[:screen.shown]).strip()
                yield self._show(said.removeprefix(seen))
                yield self._line(
                    "[tool] the model asked for "
                    + ("a tool, and none is left" if not every
                       else "another tool, and the window is full"
                       if self.full
                       else "another tool in place of an answer" if self.stuck
                       else f"more than the {desk.limits.calls} calls a turn "
                            f"may make")
                    + ("" if said else ", so there is no answer"))
                return
            for i, call in enumerate(calls):
                raw = (call.raw if not call.error else
                       first_tokens(runner, call.raw,
                                    leaves(runner) or len(call.raw)))
                made = tools.call_messages(
                    replace(call, raw=raw), len(self.calls) + 1, "", said,
                    form)
                stop = self.full or len(self.calls) >= desk.limits.calls
                if (i and not stop and call.error == tools.CUT
                        and form == tools.LLAMA):
                    # the model writes it again by itself
                    break
                if self.calls and not stop:
                    self.full = stop = not self._fits(runner, made)
                if stop:
                    rest = len(calls) - i
                    yield self._line(
                        f"[tool] {rest} more call{'s' * (rest > 1)} not run: "
                        + ("the window is full" if self.full else
                           f"a turn may make {desk.limits.calls}"))
                    messages[-1]["content"] += LEFT_OUT.format(
                        "The last call was" if rest == 1 else
                        f"The last {rest} calls were")
                    break
                messages += made
                plain += made
                given = tools.harmless((yield from self._run(
                    state, call, every, messages)), desk.words(runner))
                made[-1]["content"], said = given, ""
                if self.calls[-1]["status"] not in ("broken", "repeated"):
                    self.trace = (self.trace + [tools.call_messages(
                        call, len(self.calls), shortened(given))]
                        )[-SEEN_CALLS:]
                every = {name: tool for name, tool in every.items()
                         if name not in self.late
                         and desk.servers[tool.server].state == "ready"}
