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
from dataclasses import dataclass

from salt.agents import protocol
from salt.chat import tools
from salt.chat.runner import SPECIAL_KEY, TEMPLATE_KEY, render_prompt
from salt.engine.chat_text import count_words
from salt.engine.session_trie import TOOL_RESULT
from salt.mcp.client import can_do
from salt.mcp.text import unfolded, words_in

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
ONCE, ALWAYS, NO = "once", "always", "no"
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

    def __init__(self, servers, limits=None, may_run=None, scripted=False):
        self.servers = servers
        self.limits = Limits() if limits is None else limits
        # may_run(tool, arguments) -> once, always or no. A scripted run
        # has nobody to ask, so it offers the allowed tools alone
        self.may_run = may_run
        self.scripted = scripted
        self.on = True
        # the calls of the latest turns stay in the prompts that show those
        # turns: a history of answers without one teaches a model to do
        # without, and to say that things are done
        self.trace = True
        self.seen = []
        self.always = set()
        self.stats = Counter()
        self.listed = {}
        self._forms = {}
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
        self.stats.clear()
        self.seen = []

    def note(self, question, reply, made):
        """Keep a turn's calls for the prompts that will show the turn. One
        without calls counts where an earlier one has the same words."""
        if self.trace and reply and (made or any(
                turn[:2] == (question, reply) for turn in self.seen)):
            self.seen = (self.seen + [(question, reply, made)])[-SEEN_TURNS:]

    def traced(self, messages):
        """The messages of a prompt with the calls of the turns in it put
        back between the question and the reply."""
        out = []
        for m in messages:
            if m["role"] == "assistant" and out:
                out += next((made for question, reply, made in self.seen
                             if (out[-1]["content"], m["content"])
                             == (question, reply)), [])
            out.append(m)
        return out

    def form(self, runner):
        """(form, why not) of the calls this runner's model writes."""
        if runner.alias not in self._forms:
            self._forms[runner.alias] = tools.form_of(runner.tokenizer,
                                                      template_kwargs(runner))
        return self._forms[runner.alias]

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

    def settings(self, runner, offer):
        """What a call to the runner carries beside the messages."""
        form = self.form(runner)[0]
        out = {}
        if offer:
            out[TEMPLATE_KEY] = {**template_kwargs(runner),
                                 **tools.template_settings(
                                     form, offer, self.words(runner))}
        if form == tools.MISTRAL:
            out[SPECIAL_KEY] = False
        return out

    def cost(self, runner):
        """The tokens the tool list and its guide add to every prompt."""
        offer = self.offered(runner)
        if not offer:
            return 0
        key = (runner.alias, tuple(offer))
        if self._cost is None or self._cost[0] != key:
            probe = [{"role": "system", "content": "x"},
                     {"role": "user", "content": "x"}]
            with_tools = [{"role": "system", "content": guided("x")},
                          probe[1]]
            own = template_kwargs(runner)
            n = (size(runner, with_tools,
                      self.settings(runner, offer)[TEMPLATE_KEY])
                 - size(runner, probe, own))
            self._cost = (key, n)
        return self._cost[1]


def guided(system):
    """The system message of a turn with tools at hand."""
    for rule, reworded in tools.REWORDED:
        system = system.replace(rule, reworded)
    return f"{system}\n\n{tools.GUIDE}"


def template_kwargs(runner):
    return dict(((getattr(runner, "cfg", None) or {}).get("gen") or {}).get(
        TEMPLATE_KEY) or {})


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
        self.trace = []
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
    def _generate(self, runner, form, messages, offer):
        screen = tools.Screen(form)
        pieces, t0 = [], time.monotonic()
        stream = runner.stream_chat(messages,
                                    **self.desk.settings(runner, offer))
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
            "" if tool else f"the server of {call.name} gave no answer before")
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
        if tool.allowed:
            answer = "allowed"
        elif (tool.server, tool.tool) in desk.always:
            answer = ALWAYS
        else:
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
        if out.status in ("died", "timeout"):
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
            given, note = self._given(
                state, out.text, words, messages + tools.call_messages(
                    call, len(self.calls), ""), offer)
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

    def _given(self, state, text, words, messages, offer):
        """What of a result the prompt carries: all of it when it is short
        and fits, else the part that answers the question."""
        if not words:
            return "", ""
        runner, desk = state.runner, self.desk
        text = tools.harmless(text, desk.words(runner))
        limit = desk.limits.result_words
        room = limit * TOKENS_PER_WORD
        budget = runner.input_budget()
        if budget:
            kwargs = desk.settings(runner, offer).get(TEMPLATE_KEY)
            left = budget - ROOM_RESERVE - size(runner, messages, kwargs)
            room, self.full = min(room, left), left < LEAST_ROOM
        have = state.count_tokens(text) or 0
        if words <= limit and have <= max(room, LEAST_ROOM):
            return text, ""
        if self.full:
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
        return (tools.EXCERPT.format(full=words, given=given) + picked,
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

    # ── the turn ─────────────────────────────────────────────────────────
    def __call__(self, state, messages, memory_block=""):
        desk, runner, untouched = self.desk, state.runner, messages
        form, every = desk.form(runner)[0], desk.offered(runner)
        plain = desk.traced(messages)
        budget = runner.input_budget()
        if budget and len(plain) > len(untouched) and size(
                runner, plain, desk.settings(runner, every).get(TEMPLATE_KEY)
                ) > budget - ROOM_RESERVE:
            plain = list(untouched)
        messages = [dict(plain[0], content=guided(plain[0]["content"]))
                    ] + plain[1:]
        while True:
            more = (every and not self.stuck and not self.full
                    and len(self.calls) < desk.limits.calls)
            offer = every if more else {}
            raw, screen = yield from self._generate(runner, form, messages,
                                                    offer)
            said, calls = tools.read_calls(raw, form, every)
            if self.generations[-1]["end"] == "length":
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
            for call in calls:
                if self.full or len(self.calls) >= desk.limits.calls:
                    break
                given = yield from self._run(state, call, every, messages)
                made = tools.call_messages(call, len(self.calls), given, said,
                                           form)
                if self.calls[-1]["status"] not in ("broken", "repeated"):
                    self.trace = (self.trace + [tools.call_messages(
                        call, len(self.calls), shortened(given))]
                        )[-SEEN_CALLS:]
                messages, plain, said = messages + made, plain + made, ""
                every = desk.offered(runner)
