# -*- coding: utf-8 -*-
"""What a model does with its own reasoning, measured rather than assumed.

Some models let a caller ask for the working or ask for it to be left
out, and they do it through the chat template rather than through
sampling. Others always reason and offer no way not to. Others never
reason at all. Which of the three a given model is decides whether
asking it to stop thinking is a setting or a lie, and the only honest
way to find out is to render a prompt both ways and look.

Reading the template's text would be the obvious shortcut and it is
wrong: a template can mention the setting and act on none of it, and
then a session would report a choice it does not have. Rendering
survives that, because a template that ignores the setting produces the
same bytes either way, which is exactly what "no choice" looks like.

Nothing here loads a model. A tokenizer already in hand is the whole
input, and the answer is worth caching beside the session rather than
asking twice.
"""

import functools
import re
from types import SimpleNamespace

# the word each answer goes by. `unset` is deliberately not called
# "never thinks": a model can write its own opening tag without its
# template mentioning one, and a guarantee taken from a template that
# says nothing is a guarantee nobody checked
TOGGLE = "toggle"
ALWAYS = "always"
UNSET = "unset"
ANSWERS = (TOGGLE, ALWAYS, UNSET)

# the setting the models that have one all spell the same way
KEY = "enable_thinking"

# short and fixed: the answer is about the template, so what the
# conversation says has to be the same every time it is asked
PROBE = ({"role": "user", "content": "Say ok."},)

_OPEN = re.compile(r"<think\b[^>]*>", re.I)
_CLOSE = re.compile(r"</think\s*>", re.I)


def opens_thinking(text):
    """Whether a rendered prompt hands the model an open think block.

    A template that writes the opening tag itself is the shape a
    reply arrives in with only the closing one, which is worth knowing
    before somebody reads raw output and wonders where the tag went.
    """
    last_open = None
    for match in _OPEN.finditer(text):
        last_open = match.end()
    if last_open is None:
        return False
    return not _CLOSE.search(text, last_open)


def template_opens(tokenizer, template_kwargs=None):
    """Whether this template, under these settings, opens a think block
    in front of the reply. Asked of PROBE, never of a live prompt."""
    from salt.chat.runner import render_prompt
    return opens_thinking(
        render_prompt(tokenizer, list(PROBE), template_kwargs)[0])


def reopened(text):
    """A reply from a template that opened the block, with the tag back."""
    return text if _OPEN.match(text.lstrip()) else "<think>\n" + text


def _reopened(pieces):
    """The same for a reply that is still coming."""
    held = ""
    for piece in pieces:
        if held is not None:
            held += piece
            if "<think>".startswith(held.strip()):
                continue  # nothing yet, or a tag the model wrote itself
            piece, held = reopened(held), None
        yield piece
    if (held or "").strip():
        yield reopened(held)


# models with marks of their own around a thought, by the special token
# that tells them apart: what opens it, what closes it, and what stands
# in front of an answer that came without one
MARKS = {
    # Gemma 4
    "<|channel>": ("<|channel>thought\n", "<channel|>", None),
    # the reasoning models of Mistral
    "[THINK]": ("[THINK]", "[/THINK]", None),
    # gpt-oss
    "<|channel|>": ("<|channel|>analysis<|message|>",
                    "<|end|><|start|>assistant<|channel|>final<|message|>",
                    "<|channel|>final<|message|>")}
# vLLM leaves special tokens out of a reply unless it is asked for them
KEEP_MARKS = {"skip_special_tokens": False,
              "spaces_between_special_tokens": False}


def _special_tokens(tokenizer):
    """A tokenizer's special tokens, id by text."""
    try:
        return {token.content: i for i, token in
                tokenizer.added_tokens_decoder.items() if token.special}
    except (AttributeError, NotImplementedError):
        # the class mistral_common brings keeps no such list
        return dict(zip(getattr(tokenizer, "all_special_tokens", ()),
                        getattr(tokenizer, "all_special_ids", ())))


def marks_of(tokenizer):
    """The marks this model puts around a thought, None for one that
    writes think tags."""
    special = _special_tokens(tokenizer)
    return next((MARKS[name] for name in MARKS if name in special), None)


def keeping_marks(tokenizer):
    """What a streamer decodes with, so that the marks stay in a text
    that every other special token is left out of."""
    marks = marks_of(tokenizer)
    if marks is None:
        return tokenizer
    skipped = {i for token, i in _special_tokens(tokenizer).items()
               if not any(token in mark for mark in marks if mark)}

    def decode(ids, skip_special_tokens=False, **kwargs):
        if skip_special_tokens:
            ids = [i for i in ids if i not in skipped]
        return tokenizer.decode(ids, skip_special_tokens=False, **kwargs)

    return SimpleNamespace(decode=decode)


def _retagged(pieces, marks):
    """The pieces of a reply with the marks around its thought written as
    think tags. They count at the front alone: what an answer says about
    them is text. A piece waits only while it may be part of a mark."""
    opener, closer, plain = marks
    held, at = "", "front"
    for piece in pieces:
        held += piece
        if at == "front":
            front = held.lstrip()
            if front.startswith(opener):
                yield "<think>\n"
                held, at = front[len(opener):], "thought"
            elif plain and front.startswith(plain):
                held, at = front[len(plain):], "answer"
            elif opener.startswith(front) or (plain or "").startswith(front):
                continue
            else:
                at = "answer"
        if at == "thought":
            thought, closed, rest = held.partition(closer)
            if closed:
                yield thought + "\n</think>\n\n"
                held, at = rest, "answer"
            else:
                n = next(n for n in range(len(closer) - 1, -1, -1)
                         if held.endswith(closer[:n]))
                yield held[:len(held) - n]
                held = held[len(held) - n:]
        if at == "answer":
            yield held
            held = ""
    yield held


def tagged(stream_chat):
    """A runner's ``stream_chat`` with the reasoning of every model
    between think tags. A template that writes the opening one leaves
    the model to send only the closing one, and a reply that ended
    before it got there would read as an answer."""
    @functools.wraps(stream_chat)
    def stream(self, messages, **overrides):
        from salt.chat.runner import TEMPLATE_KEY
        gen = dict(self.cfg.get("gen") or {})
        own, asked = gen.get(TEMPLATE_KEY), overrides.get(TEMPLATE_KEY)
        if asked and isinstance(own, dict):
            # a call that asks for one of them keeps the model's others
            overrides[TEMPLATE_KEY] = {**own, **asked}
        gen.update(overrides)
        marks = marks_of(self.tokenizer)
        pieces = stream_chat(self, messages, **overrides)
        try:
            yield from (_retagged(pieces, marks) if marks
                        else _reopened(pieces) if template_opens(
                            self.tokenizer, gen.get(TEMPLATE_KEY))
                        else pieces)
        finally:
            pieces.close()

    return stream


def template_thinking(tokenizer, key=KEY):
    """One of `toggle`, `always` or `unset` for this tokenizer.

    `toggle` when asking changes the prompt, so the setting is real.
    `always` when asking changes nothing and the prompt already opens a
    think block, so the model reasons and cannot be asked not to.
    `unset` when asking changes nothing and no block is opened.
    """
    from salt.chat.runner import render_prompt
    plain, used = render_prompt(tokenizer, list(PROBE))
    if not used:
        # no template at all, so no template setting either
        return UNSET
    asked, still_used = render_prompt(tokenizer, list(PROBE), {key: False})
    # a template that refuses the setting is rendered again without it,
    # so it answers here as the same bytes, which is what having no
    # choice looks like and is exactly what it is
    if still_used and asked != plain:
        return TOGGLE
    return ALWAYS if opens_thinking(plain) else UNSET


# the three positions of a round, which are asked for different things
# and are worth different amounts of reasoning
PLAN = "plan"
PIECE = "piece"
WRITEUP = "writeup"

# what a session can say about all three at once. `template` says
# nothing and is the default, so a session that names no mode sends the
# prompt it always sent
MODE_TEMPLATE = "template"
MODE_PLAN = "plan"
MODE_ON = "on"
MODE_OFF = "off"
MODES = (MODE_TEMPLATE, MODE_PLAN, MODE_ON, MODE_OFF)


def wanted(kind, mode=MODE_TEMPLATE):
    """Whether this position should reason, or None to say nothing.

    `plan` is the mode worth having and the reason the others exist to
    be compared against it: the plan is where a round decides what it
    will do, and the pieces and the write-up are where its time goes. A
    round that reasons once at the front and nowhere else is the only
    shape in which thinking can cost less than it buys.
    """
    if mode == MODE_ON:
        return True
    if mode == MODE_OFF:
        return False
    if mode == MODE_PLAN:
        return kind == PLAN
    return None


def gen_kwargs(want):
    """`want` as generation settings. Nothing at all when it is None,
    which is what keeps a call byte-identical to the one it always was.
    """
    from salt.chat.runner import TEMPLATE_KEY
    return {} if want is None else {TEMPLATE_KEY: {KEY: bool(want)}}


def settle(want, entry_want):
    """The entry's answer where it gave one, the session's otherwise.

    The entry wins for the reason `entry_gen` already gives about
    temperature: a model written down with a setting has that setting
    for a reason, and a session-wide mode is an opinion about rounds,
    not about any particular model.
    """
    return want if entry_want is None else entry_want


# how much of a call's own reply allowance may go on the working before
# the call is given up on. Three quarters, because a model that has said
# nothing at all by then is not about to: the failure this guards is a
# model repeating itself inside a block it never closes, which was
# observed as 2000 nested tags and cost the whole round its time
THINK_SHARE = 0.75
# a generated token is about four characters. The exact count needs a
# tokenizer pass, and this is a runaway guard rather than accounting
CHARS_PER_TOKEN = 4.0


class ThinkGuard:
    """Ends a call that has spent most of its room and said nothing yet.

    A model looping inside its own reasoning generates to its cap and
    reaches the round as a reply that was never an answer. The cap
    already stops it; this stops it sooner, and the difference is the
    round's time rather than the round's outcome.

    The question is asked once, when the share is crossed, and joining
    and stripping the reply is a whole pass over it that is worth
    exactly one. A call that had said something by then is left alone
    for the rest of its length: a model that talks and then loops is
    bounded by its cap like any other, and paying a pass per piece to
    catch it would cost every well behaved call more than it saves.
    """

    def __init__(self, cap, share=THINK_SHARE):
        self.cap = int(cap or 0)
        self.limit = int(self.cap * share)
        self.tripped = False
        self.settled = not self.limit
        self._chars = 0
        self._pieces = []

    @property
    def why(self):
        return (f"the model spent {self.limit} of its {self.cap} tokens "
                f"reasoning without answering, so the call was ended")

    def add(self, piece):
        """Whether this piece is the one the call should stop on."""
        if self.settled:
            return False
        self._pieces.append(piece)
        self._chars += len(piece)
        if self._chars / CHARS_PER_TOKEN < self.limit:
            return False
        from salt.agents.protocol import object_text
        self.tripped = not object_text("".join(self._pieces))
        # asked and answered: either it stops here, or it has said
        # something and is not the shape this guards against
        self.settled = True
        self._pieces = []
        return self.tripped


def describe(answer):
    """The one line a person is owed about it."""
    return {
        TOGGLE: "thinking can be switched off for a call",
        ALWAYS: "always reasons, and its template opens the block itself",
        UNSET: "its template says nothing about thinking",
    }.get(answer, "unknown")
