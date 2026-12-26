# 🤖 Chatbot mode

`saltChat` is an interactive chat REPL where SALT is the conversation memory:
one persistent trie per conversation grows with every exchange (and any
attached documents). The model reads the recent messages word for word. Once
they no longer hold the whole conversation, or a document is attached, each
turn compresses the rest into a query-biased context block under the token
budget. The BGE encoder and the chat model stay loaded for the whole
session. The trie lives in process memory and autosaves to disk, so any
conversation can be resumed later by its id, recent exchanges included.

## Starting a session

Register a model by its HuggingFace name - weights are symlinked from your HF
cache into `salt/models/`, never copied (see
[`salt/models/README.md`](https://github.com/oteomamo/SALT/blob/main/salt/models/README.md)):

```bash
saltChat --add Qwen/Qwen2.5-0.5B-Instruct --alias qwen05
```

`--add` and `/add` read the model's own `config.json` first and print a
warning when this environment cannot load that model, then download it
anyway. They fetch the weights in one form, however many a repository
holds, and register the model once all of them are there. The path of a
model folder on this machine works in place of the name, and
`--remove NAME` takes a model off the list again without deleting its
files.

Chat, optionally seeding the trie with a document:

```bash
saltChat --model qwen05 --conversation-id demo1 --doc report.txt
```

The default backend runs the model through HF transformers and works
on any machine, on the CPU when it finds no GPU, for any model type the
installed transformers knows.
`--backend vllm` serves the same registered weights through an
in-process vLLM engine with automatic prefix caching, so the stable prompt
head and tail are reused from the GPU KV cache instead of being re-prefilled
every turn (install vLLM first, see
[Installation step 5](installation.md)):

```bash
saltChat --model qwen05 --backend vllm
```

Ctrl-C stops a reply and the model stays loaded, on every backend. It
also stops a `/model` that is still loading and brings the model you had
back. If the vLLM engine itself ever stops, `/model` with the same name
loads it again.

A model too big for one card splits across several with a `--gpu` list,
on either backend, with the encoder riding the last card. Memory
shares, window caps and device flags are on the [Options](options.md)
page.

Every turn is written in the model's own chat format. A model whose
format has no place for a system message, like Gemma 2, gets that text at
the top of the first user message. A model without a chat format, such as
a base model, gets plain `user: ... assistant: ...` text. A line at the
start says so, and a reply ends where the model begins to write the next
speaker itself.

vLLM keeps room for one conversation as long as the model's whole
context window, and a long one may not fit on the card. `--max-model-len`
sets a shorter window. Llama 3.1 8B starts on a 24 GB card with
`--max-model-len 24576`, for example. When the window is the reason that
`--backend vllm` did not start, the last line names a length that should
fit.

When a model cannot load, the start ends with one line naming the
error, plus a hint line when the model's config shows the cause, and
leaves no empty session behind. When `/model` cannot load the new model,
the one you had comes back.

Some model repositories bring Python code of their own, which would run
with your account's rights. `saltChat` leaves that code alone, and a
model that cannot do without it loads only when you start the chat with
`--trust-remote-code`.

## Persistent serving

The backends above load the model inside the saltChat process, so the
model and its cache disappear on exit. `saltServe` keeps them alive as
a separate long-lived server that chats connect to and resume warm. It
has its own page: [Serving](serving.md).

## Other models beside this one

A chat talks to one model, and switching with `/model` unloads the one
it has. A roster names other models a session can reach without giving
up its own, each one a server of its own that stays loaded. `--roster`
declares them and the `/roster` and `/worker` commands below inspect
them. It has its own page: [Agents](agents.md).

## Conversations without the REPL

These conversations are files, and the prompt is not the only way to
reach them. `salt-mcp` serves the same folder over the Model Context
Protocol, so an editor or an agent runtime can look something up in all
of them at once, add turns to one, and read what it remembers, and a
session started there can be resumed here. Both may have the same
conversation open at once. What the other one adds is read in before your
next message, with a note saying how many sentences came, and the memory
keeps what both sides add. The recent messages shown word for word are
those of the one that wrote last. A `/clear` in one empties the
conversation for both. The [MCP server](mcp.md) page has the setup.

## REPL commands

| Command | Effect |
|---|---|
| `/help` | list the commands |
| `salt@` | list attachable files staged in `salt/files/` |
| `salt@<file>` | attach a `.pdf`/`.html`/`.txt`/`.md`: whole text, own trie branch |
| `attach@<file>` | attach in full: uncompressed text rides in every prompt |
| `/model` | list registered models, `/model <name>` switches (session kept) |
| `/add <hf_id or folder> [alias]` | register another model, downloaded or from a folder |
| `/doc <path>` | ingest a file from any folder into the trie, its path may stand in quotes |
| `/budget <pct>` | set the memory budget (`0.3` or `30`) |
| `/scope` | which attached files a turn searches: `auto` lets the rule choose, `off` searches every file, `<file>[,<file>]` names them |
| `/summary` | whether a turn that asks for a summary selects as one: `auto` reads the wording, `off` never does, `next` marks the next turn by hand |
| `/when` | which time a turn searches: `auto` reads a day, month, year or span off the question, `off` searches every row, `<time>` pins a window until the next `/when` |
| `/gate` | whether a turn searches memory at all: `auto` asks the chat model first and skips the search on a request it can answer alone, `off` always searches |
| `/mcp` | the servers of `--mcp`, their tools and the tokens they add to a turn: `off` answers without tools, `on` offers them again, `restart NAME` reads the entry of one server again and starts it anew |
| `/stats` | session, attachments, compression, and GPU-memory stats |
| `/roster` | list the models `--roster` names, `/roster probe` contacts them, `/roster probe --deep NAME` reports what one serves |
| `/worker` | show each worker's connection, calls and mean latency |
| `/worker probe <name>` | reconnect one worker and report what it serves |
| `/worker start <name>` | launch a spawn entry's server, `start --all` does them all |
| `/worker stop <name>` | stop a server this session started, or one an earlier run of it left up |
| `/offload <task>` | hand a task to a worker, `/offload @NAME <task>` picks one |
| `/offload! @NAME` | put the last delegated task to another worker as well |
| `@NAME <question>` | let that worker answer this turn instead |
| `/agent <task>` | answer this turn by planning it out and handing the pieces to workers (see [agents](agents.md#a-turn-planned-out)) |
| `/new [id]`, `/clear` | start another conversation, wipe this one |
| `/exit` | leave (also `/quit`, `/q`, Ctrl-D), the session is saved and resumable by id |

A reply is printed as it arrives, without control codes. Those could
clear the screen, rename the window or fill your clipboard. Line breaks
and tabs stay.

TAB completes `/commands`, `@worker` names, `salt@<file>`, and
`attach@<file>` names (see
[`salt/files/README.md`](https://github.com/oteomamo/SALT/blob/main/salt/files/README.md)).

Ctrl-C stops the answer that is being written. At the prompt it drops the
line you were typing, and a second one at an empty prompt leaves.

## Pasting text

A paste of several lines arrives as one message, with its line breaks
and tabs kept. Enter sends it, so a question can be typed above the text
or below it. `@NAME`, `/agent` and `/offload` take the whole text that
follows them.

Commands and attachments on the first lines of a paste still run one by
one. Pasting `salt@notes.txt` with a question on the next line attaches
the file and then asks. Further down a line such as `/exit` is part of
the message. A message can also start with a file path, as in
`/etc/hosts what is this for?`, or with the name of a command that takes
no text, as in `/clear the cache first, is that right?`.

The terminal has to mark a paste for this, which the common ones do. In
one that does not, every line is still sent on its own.

## Letting another model answer

A line that starts with `@NAME` gives this one turn to a worker from the
[roster](agents.md), or to a
[persona](agents.md#personas-roles-without-a-second-gpu), whose own
prompt then comes first. The prompt is the turn's own, memory and recent
messages and question together, so the worker answers exactly what the
chat model would have been asked. What comes back is this session's
reply: it joins the recent messages, it is remembered, and the next turn
goes back to the chat model as though nothing had changed hands. The
record of the turn names the model that actually spoke.

```
you> @qwen05 which of those two options is cheaper to install?
qwen05> The second one, because it reuses the existing inverter ...
```

That makes it possible to change model in the middle of a conversation
without ending it, including with `--backend vllm-serve`, where the
server holds one model and `/model` cannot switch it.

## Scripted turns

Instead of typing, `--turns FILE` runs a whole conversation from a file,
one turn after the next, into the same session so the memory builds across
them exactly as it would live. The file is a JSON array or a JSONL file
(one JSON value per line). A string item is a user message. An object item
takes its message from a common key it finds (`question`, `puzzle`,
`prompt`, and a few others), or from `--turns-field KEY` when you name the
key yourself.

```bash
saltChat --model qwq-32b --backend vllm-serve --turns puzzles.json
```

Every backend works, so the same file can drive a persistent server. Each
turn prints its id and the model's reply. Add `--turns-out results.jsonl`
to also write one row per turn, so the run can be reviewed or scored
afterward. A file that already holds something is never overwritten: the
run stops before the model loads, and you name another file or go on with
the earlier run through `--turns-resume`. A row carries the id, the turn
counted from 0, the question and the answer, the seconds the turn took, the
prompt tokens the model saw, the session it ran in and, on a served
backend, the engine's prefix-cache counts. When a thinking model reasoned
first, its reasoning lands under `think` and the answer holds only what it
said, which is also all that memory keeps. A reply that was cut short is
marked: `reply_end` is `length` when it stopped at its token limit and
`interrupted` after a Ctrl-C. With `--mcp`, `tools` lists the calls a turn
made and `generations` what each reply on the way to the answer cost. An
item's other fields, a dataset's category or split for instance, ride along
under `item`.

`--turns-mode` says how the items relate. The default, `conversation`,
feeds them into one session so the memory builds across them. For a file of
unrelated items, such as a set of puzzles, `--turns-mode independent` runs
each item in a fresh session named after the launch id and the item's id,
so no item sees another's memory. A name that is taken gets a number, so
running the same file again never opens the sessions of the first run. A
document item is attached to the session of the item that follows it, and
the `--doc` files to the session of every item. Every session stays on disk
and can be resumed by its id.

A long run reports itself and survives interruptions. After every turn a
line on the error stream gives that turn's time, the elapsed time and an
estimate of what is left, so a captured transcript of the run stays
clean. `--turns-timeout SECONDS` gives up on a turn whose server has sent
nothing for that long and goes on to the next item, with the row noting
the error, which needs `--backend vllm-serve` since an in-process backend
cannot be given up on mid-generation. Ctrl-C ends the run with the turn it
interrupts, whose row keeps what was written.

The exit status is 0 when every turn got an answer and every document was
attached. Otherwise it is 1, and a last line on the error stream counts
what is missing. A document that does not exist stops the run before the
model loads. One that holds nothing to read says so in its row under
`error`, and an independent item is not asked without its document. A
`--doc` file like that stops the run, since every question would go without
it.

`--turns-resume` keeps an existing `--turns-out` file and skips every item
it already holds an answer for, so a run that was stopped continues where
it left off. Without `--conversation-id` it goes on in the session the file
names, so the remaining questions still see the earlier answers. A file
written before the rows named their session needs the id. An item without
an answer runs again, and its row says why under `error`: the turn failed
or was interrupted, the reply came back empty or ended inside its
reasoning, or the worker it went to did not answer. Raise
`--max-new-tokens` before resuming a run whose replies ended in their
reasoning. Items are matched by id, and those that share an id by their
place in the file as well.

A run scores itself when its items carry a reference answer, with or
without `--turns-out`. An item's `gold`, `answer`, `solution` or `expected`
field is the reference, or name the field with `--turns-gold-field KEY`.
The row then carries `gold`, a `correct` verdict, the `match` rule that
decided it and the token `f1` against the reference. The rules are
conservative and run in order: `exact` when the whole answer equals the
reference, `final` when the answer's last line equals it once a label like
`Answer:` is removed, and `contains` when the reference appears whole
inside the answer. The comparison ignores case, punctuation, markup and
articles but not a minus sign, and a list of references accepts any of
them.

An answer that says `Answer:` or "the answer is", or puts its result in a
LaTeX `\boxed{}`, is judged by what follows the last of these, so a
reference that turns up only in the reasoning before it does not count. A
reference that is one letter, yes, no, true or false is compared with the
choice given there. "The answer is C. Option B is wrong" does not match
`B`, and "Answer: B. Paris" does. In an answer without such a label the
choice it opens with decides.

When the run ends, a line on the error stream gives the count correct
overall and per `category` when the items name one, counting the latest row
of every item, so a retried item counts once. An item without an answer is
not judged, so its `correct` is null and the line counts it apart from the
wrong ones.

A raw dataset runs without a preprocessing pass. `--turns-template`
composes each message from an item's fields, so
`--turns-template 'Solve: {puzzle}\nAnswer:'` wraps every puzzle the same
way, with `\n` standing for a line break. The fields are the item's keys,
a bare string item is used as it is, and an item that lacks a field the
template names stops the run before the model loads. The row's `question`
is the message as composed, a field the template used never repeats under
`item` and is never the reference, and the template and `--turns-field`
exclude each other.

An object item can also carry a `timestamp`, either epoch seconds or an
ISO 8601 string like `2026-03-14T09:30`. The exchange is then filed in
memory at that time instead of the moment of the replay, so a
conversation that really happened across days keeps its true gaps even
when the file replays in minutes, and the model reads how long ago
something was said as of that turn. A timestamp belongs on plain chat
turns only.

Launched with `--agent`, a scripted run plans every plain line out over
the roster's helpers, the way it would in the REPL, and each row gains a
`planned` field saying whether that turn went through a round. See
[agents](agents.md#planning-every-turn).

An item can also hand its work to a worker instead of the chat model, which
puts a delegation in the middle of a scripted conversation:

```json
[
  "What did we decide about the inverter?",
  {"offload": {"task": "Size the battery bank from that decision",
               "target": "qwen05", "ingest": true}}
]
```

A line can also attach a document before anything else runs, or hand a
turn to the orchestrator to plan out:

```json
[
  {"doc": "salt/files/SALT.pdf"},
  {"agent": "What does that paper claim, and does our sizing agree?"}
]
```

`doc` ingests a file exactly as `/doc` does, and `agent` runs the turn
exactly as `/agent` does, so a whole session is scriptable rather than
only its conversation. Each line does one thing, and a line asking for
several is refused when the file loads.

The task goes to that worker with this session's memory as its context, the
same way `/offload` does at the prompt. `target` picks the worker and can be
left out when the roster has only one, and `ingest` decides whether the
answer is remembered, defaulting to whatever the session was launched with.
Rows in `--turns-out` carry `kind` whenever the line was not an ordinary
turn, and a delegated row carries `status` and `worker` too, so a run can
be told apart from the turns the chat model answered. The
[Agents](agents.md) page covers what a delegation is and what it leaves
behind.

## Attachments

A `salt@` file becomes **its own branch** of the session trie, hanging off the
conversation's root - so multiple attachments never crowd each other out, and
the per-turn budget (default 20%) is taken of the files a question is about
plus the conversation (see "Where a turn searches" below), with a floor so
a short file is still read. The block is bounded further: `--memory-cap
auto` (the default) sizes it to the space left after the fixed prompt and
never lets it pass 4096 tokens, so a huge document cannot fill the window
with memory.
`--memory-cap window` keeps only the window fit, and `--memory-cap off`
restores the old unbounded sizing. A line that stands in two files belongs
to both, so two contracts made from one template are each searched in full.
An `attach@` file skips the trie entirely: its full text rides uncompressed
in every prompt.

A file is remembered with the place it was read from. Attach it again
after a change, or start again with the same `--doc`, and the new text
takes the place of the old: sentences that are gone no longer turn up, new
ones are added, and a line says how many came, went and stayed. A file of
the same name from another folder stays a file of its own and is called by
its folder too, such as `2024/report.txt`. A sentence that stands in two
files is remembered for both.

Conversations saved by earlier versions do not know where a file came
from, and no conversation knows where you have moved a file to. There a
file counts as the one of that name when it still has at least half of its
sentences, and is kept apart from it otherwise. Earlier versions also put
together all that was attached under one name, be it another file or a
newer state of the same one. Attach one of them again, and what it does
not hold stays in memory under a name of its own, such as
`earlier/report.txt`. A file attached in full takes the place of the one
of its name there.

What a file says stays inside your message. The words that open and close
a message in the model's own chat format, such as `<|im_end|>`, are
broken up with a space wherever a file, a paste or a tool brings them.

`--branch-stats` shows how each branch relates to the question. After
every query turn, `/stats` lists the conversation and each attached file
of at least three indexed sentences (a shorter one counts with the
conversation) with two similarities to the question, the branch as a whole and its
best single sentence, plus how many of the question's keywords and names
appear in it. Prompts and selection do not change.

## Where a turn searches

With several files attached, a question about one of them used to draw
its memory block from all of them, and the block grew with every file
added. By default (`--scope auto`) a turn keeps the attached files whose
content as a whole is about the question or holds a strong match for it,
or that carry the most of the question's names, at least one, plus the
conversation, which is always searched. A file of one or two sentences
is too short to be judged as a whole, so it is always searched too. The
other files stay out of that turn's selection, and the block is sized
from the words inside the scope rather than the whole session. It always
has room for the line of the files that is closest to the question, so a
file of one line is read too. Nothing about the files changes: the next
question is routed again from scratch. Two margins set how close to the
best file a file must be to stay in, `--scope-margin` for the whole-file
similarity and `--scope-peak-margin` for the best-sentence one, and
`/stats` prints which files the last turn searched, which it kept out,
the words in scope and the budget. It also keeps a census of the
session: how many turns were routed, how many had nothing to route, how
many files each routed turn kept and how often each file was kept, so a
rule that has stopped keeping anything out is visible rather than
silent. The files can also be named by hand: `/scope
notes.pdf,report.pdf` searches those two until the next `/scope`,
`/scope auto` returns the choice to the rule and `/scope off` searches
every file, as `--scope off` does for the whole session. An unknown name
lists what is attached and changes nothing. A session without
attachments is not routed and selects exactly as before.

## Summary turns

A question that asks for a summary wants breadth. The memory trie's
themes are the keywords above a frequency cutoff, and coverage spreads
the budget across those themes, so a minor topic that never crossed the
cutoff has no branch to be covered by. `--summary auto` treats a turn
that asks for a summary differently: that turn profiles themes at a
lower cutoff, set by `--summary-themes`, and selects with a stronger
discount, set by `--summary-lam`, so more topics get a branch and each
branch gives up its sentences sooner. Every other turn selects exactly
as before, and the session's own settings never change.

The turn is recognized by its wording, `summarize`, `recap`, `what did
we discuss`, `catch me up` and the like, or marked by hand. `/summary
next` treats the next turn that selects from memory as a summary ask
whatever it says, and `/summary auto` and `/summary off` set the mode
for the session. `/stats` shows what a summary turn selected under and
a census of how many turns were treated that way. The two knobs'
defaults are a starting point rather than a measured optimum.

## When a turn searches

A question about what was said on a given day is answered from the whole
history unless something holds the other days out. Every turn reads the
time off the question, a day (`on 8 May 2023`, `May 8`, `2023-05-08`), a
month (`in May`, `May 2023`), a year (`during 2023`) or a span relative
to the moment of asking (`yesterday`, `last night`, `three days ago`,
`last week`, `the last two weeks`, `last month`, `last Monday`), and
searches the conversation rows filed inside that window. Two times with
a word between them are one window, from the start of the first to the
end of the second (`between May and July`, `from Monday to Wednesday`,
`3 to 10 May`). `since` and `until` leave the other end open, and `after
May` or `before 2023` leaves that month or year out, while `before the
end of May` is about May. The time in a question is often when something
happens and not when it was said. `When does my flight leave on Friday?`
needs the booking you mentioned weeks ago. So when the question's own
words are found better outside the window than inside it, or the window
holds only a few rows, the closest rows from outside stay in as well, up
to twenty of them and as many as the block has room for beside the rows
of that time. A request for a summary of that time gets the window
alone, and so does a question about nothing but a time gone by, such as
`what happened yesterday?`, and every turn under a window you pin by
hand. A day or a month without a year takes the conversation's own
years, latest first. Attached files are never held out, since their rows
are filed when they are attached and a date on the line says nothing
about them. A window that holds no conversation rows is not applied, and
neither is one whose rows are all still among the recent messages,
unless you ask for a summary of that time or pinned it by hand: that
turn is given those messages again and no others. The budget is not
resized, so a day that fits inside it is handed over whole. `--when off`
searches every row as before.

`/when auto` and `/when off` set the mode for the session, and `/when
<time>` pins a window, `/when last week` for instance, for every turn
until the next `/when`. The words are read again on every turn, so
`/when today` moves on with the days. `/stats` shows the window a turn
searched, how many rows it held in and out, and a census of how the
session's turns came out. The ledger carries the window's label and the
rows held out on such turns. A scripted turn's `timestamp` is the moment
of asking for its relative spans.

## A question beside a long text

A message can hold a question and a text that has little to do with it,
an article or a log. Memory is then searched by meaning with both, and
the question counts twice as much as the whole. It is known by its
question mark, among the first or the last three lines of the message,
and needs 40 words of other text beside it. A single line is parted from
250 words on, by its sentences. A question that says nothing without the
text, such as `Why does this fail?` or `What do you think?`, is searched
together with it like any shorter message. The keywords of the whole
message count either way.

The time a turn searches is read off the question too, and off a line
there that speaks of you, such as `Summarize what I told you in May.`,
so a date in a log sets no window.

## Whether a turn searches

Some turns carry everything they need: a passage to summarize, a sum
to work, a fact anyone knows. With `--gate auto` the chat model is
asked once before the search, with the request alone and none of the
recent messages, whether it can be answered without the memory of
earlier conversations. Only a Yes with a probability of at least 0.999
skips the search: that turn carries no memory block, nothing takes its
place, and it commits no coverage, while the conversation, the recent messages and the ingest
go on as usual. A `/summary next` mark waits for the next turn that
searches. Anything that goes wrong searches as usual: an error, a
timeout, or an answer that is neither Yes nor No. Off by default.

The question needs the probabilities of the model's first answer
token, which only the served backend (`--backend vllm-serve`) returns.
Other backends say so once and search every turn. The threshold was
set on Llama-3.1-8B-Instruct, and a session on another chat model says
so once.
Turns that another model answers, `@NAME` and planned turns, always
search.

`/gate auto` and `/gate off` set the mode for the session. `/stats`
shows the turn's decision with its probability and a census of the
session's decisions, and the ledger carries the decision on every turn
that asked. While the recent messages hold the whole conversation there
is nothing to search, so the model is not asked.

## How much a turn reads

The memory block is a fifth of what the turn may select from, and a
ceiling stops it growing. `--memory-cap auto`, on by default, never
lets the block pass 4096 tokens. That is about 2500 to 3000 words of a
file, depending on the model. In a chat of short messages it is less
than half as many, because the label of every message counts too. From
there the block keeps the same size and covers a smaller share as the
session grows: at most 6% of a 50000-word session and under 2% of a
200000-word one. Those words are the ones the selector judged closest
to the question, so a long session leans on it to choose well.

Two numbers, both off by default, size the block where a fraction
does badly.

`--memory-floor auto` is the least a turn reads. A fifth of a young
session, or of one short attached file, is a few lines, so the block is
raised to 400 words, or to everything the turn may select from while
that is less. It asks nothing of the question, and it stops mattering
once 2000 words are remembered. A turn that has no block, because the
recent messages hold the whole conversation, gets none from it. A number
in place of `auto` sets another floor.

`--memory-hold auto` is the most a turn reads when memory holds
nothing for it. A request that stands on its own in a long session, a
sum to work or a passage to rewrite, reads 400 words in place of the
full block. Those are still the closest sentences the session has, so
the block is never empty. The session decides by how close its three
closest sentences sit to the question and how much of the question's
wording they contain. It judges only once it holds 5000 words, and it
never holds a turn about the memory itself: a summary, a time window,
files named by hand, or a short line in the first person or about what
was said before.

`/stats` says when the last block was raised or held, shows the two
measures a turn was judged on, and counts how the session's turns
divided. The ledger carries the hold on the turns it cut. Both numbers
are switches a rule or the model policy can set for one turn, covered
on the [Agents](agents.md) page, and the
[Architecture](architecture.md#how-much-a-turn-reads) page has what
each was worth when measured.

## How PDFs are cleaned

Attached PDFs are read whole and cleaned into proper sentences before
they reach the trie: headers, footers and reference lists go, broken
lines and hyphenation are repaired, and paragraphs interrupted by a
figure or footnote are re-joined. Tables and pseudocode are kept as
rows grouped under their captions, and headings, panel labels and
equations survive even though they are short. A sentence mentioning a
URL keeps its prose with the link stored as `<url>`.

A damaged PDF cannot hold up the chat. A page that cannot be read, or that
takes more than 30 seconds of work, is left out, and a note says how many
pages are missing. A file that takes longer than 5 minutes in all goes in
with the pages read by then. When there is no page to read, SALT says why
and attaches nothing.

A web page (`.html`) goes in without its tags, scripts and comments. A
row of a table in it is one line, and a link keeps its words.

Text and Markdown files have their wrapped lines and hyphenation
repaired too, and keep every line with a word or a number in it: what
stands below "References" in a CV, a link and a number on its own are
kept. A Markdown link such as `[guide](https://...)` keeps its words and
becomes `[guide](<url>)`. A picture written into the text is left out.
The lines of a list with bullets, numbers or labels are
remembered one by one, so "Door code: 4471" can be found on its own. A
very short list, or one with none of these and no capital letters, stays
one entry. A value stays with the heading or label above it and an entry
with its date. The lines of an entry in an address book stay in one
piece, with or without a blank line between the entries, and so do the
rows of a small table.

A text file does not have to be UTF-8. UTF-16 is recognized, an old web
page is read in the charset it names, and any other file is read as
Western European text, which a note says. A second note says how many
characters could not be read. A file without any text is refused.

## What conversation text keeps

Messages are stored the way you typed them. Code keeps its generics,
tables and pipelines keep their pipes, and short decisive turns like "go
with option B" are kept rather than filtered as fragments. So is an answer
that is only a number, a date, an amount or a phone number. The short
lines of a reply are kept too: a few items of a list share one entry,
and a list number or a label such as "Rent:" stays with the text after
it. Only whitespace is normalized. A link stays as you sent it, and one
that stands alone goes behind the line before it. One of 200 characters
or more is stored as `<url>`. Lines without a letter or a digit drop, as
does a "Great question!" that opens a reply or a "Good luck!" that
closes it. Sessions from before this behavior keep their previously
stored text as is.

## What the model sees

The system prompt carries a reading guide
([`salt/chat/instructions.md`](https://github.com/oteomamo/SALT/blob/main/salt/chat/instructions.md))
plus an inventory of attached files, and the compressed memory arrives
at the top of the newest user message, grouped by origin: `[from
attached file 'paper.pdf' - 42 of 358 indexed sentences]` versus `[from
the earlier conversation - turn 12, user, 2h ago]`. The newest user
message carries the question alone on a turn `--gate auto` skips, and
while the [recent messages](#memory-knobs) hold the whole conversation
and no file is attached. The guide describes these headers in words and
never quotes one, because a small model that is shown a header writes one
itself, with made-up contents under it.

The first line of the memory says what day it is, `Today is Thursday 10
September 2026.`, and names the time that was searched when a [time
window](#when-a-turn-searches) held other days back. On a turn without
memory the line stands alone, in parentheses, and only in front of a
question with a word of the calendar in it, such as `today`, `weeks` or
`March`, or one that asks when something is or how old somebody is. The
date is written there and nowhere else, because everything ahead of the
newest message has to stay the same from turn to turn for the
[prompt cache](#the-prompt-layout).

Conversation excerpts carry their **provenance**: the turn, the
speaker, and how long ago it was said, or the date when that was another
day, as in `turn 12, user, 8 May 2026`. The model can tell your words
from its own, see which of two conflicting statements came later, and
answer "what did I decide this morning" or "on which day did I book the
flight". A sentence said again is kept where it was said last, so a
decision you return to reads as the newest one. With `--dedup-cos` a
repeat is skipped and stays where it was said first. `--no-turn-labels`
restores the plain anonymous header.

A worker's answer kept with `--offload-ingest` is headed `[from
delegated work - turn 14, qwen05, 2h ago]` instead, naming the worker in
place of a speaker. The model is told to quote it as that worker's
report rather than as something said in this conversation, and the
conversation map credits the same turn to `worker(qwen05)`.

`/stats` prints a **conversation map**, one line per recent turn with
that turn's strongest keywords:

```
conversation map (all 4 turns):
  t10 user: eviction, indices, mask
  t11 assistant: contract, kvtrace, ledger
  t12 user: budget, decay, retrieval
  t13 assistant: coverage, half-life, themes
```

`--conversation-map` puts the map into the prompt as the first section
of the memory block, so the model can see a topic came up even on a
turn none of its sentences were selected. The map is a signal, never a
gate: it changes nothing about which sentences are picked. A turn
without a memory block has no map.

## The prompt layout

The prompt is **KV-cache shaped**: everything stable comes first
(system prompt, `attach@` texts, the verbatim tail, compacting in
blocks so it stays byte-identical between compactions), and the only
per-turn content, the memory selection and the question, comes last.
Attachment order and the tail are saved with the session, so a resumed
conversation rebuilds the same prompt bytes and a warm cache still
matches. On the vllm backends the engine serves that stable prefix
straight from the GPU KV cache, and `/stats` shows the measured reuse.

The memory block is new on every turn, so the share of a prompt that
the cache serves falls as the block grows. With a served Qwen3-0.6B and
every default, over three conversations of sixty messages each, it was
82% of the prompt tokens from the second message to the ninth, where
there is no block yet, 62% up to the twentieth, 47% up to the fortieth
and 36% after that. From the tenth message on, one turn in five reuses
the system prompt and nothing else, because it comes right after the
recent messages were cut back from sixteen to eight. An `attach@` text
raises the share, and so does a smaller `--memory-cap`, with less of the
past in the block.

## Memory knobs

Cross-turn memory has a set of switches. Each is reported in `/stats`
so it can be judged on a real session, and the [Options](options.md)
page lists them all with when to reach for each. In concept:

- **Forgetting.** A surfaced theme stays discounted for the whole
  session by default. `--coverage-half-life` lets that discount fade
  over turns of silence, so returning topics resurface.
- **Pivots.** `--shift-damping` lifts stale discounts for a detected
  topic pivot, that turn only, so coming back to an old topic is not
  fought by its own accumulated suppression.
- **Repetition.** `--dedup-cos` skips near restatements at ingest, so
  rephrasing does not inflate what counts as a theme. A sentence with
  another number, day or name than the earlier one, or a no for a yes,
  is a correction and is kept however close the two are. One that
  changes any other word can still read as a restatement and be skipped.
  Fused acknowledgements (`--short-turns fuse`) are exempt, and the
  near-duplicate check stays off by default.
- **Recent messages.** The last exchanges ride in the prompt verbatim,
  and selection skips those same sentences while they are visible, so
  the budget buys older context instead of repeating what is on screen.
  A message whose reply came to nothing, stopped before its first word
  or ended inside its reasoning, stays among them, and in place of the
  reply the model reads that it was cut off. Only a message of more than
  250 words is left to the memory block when you stop its reply, so that
  it does not fill every prompt after it. While the recent messages hold
  the whole conversation, as through your first nine messages, a turn
  has no memory block, or one drawn from the attached files alone. Only
  when some of them are from another day does a question that asks when,
  or has a word of the calendar in it, still get one, since a block says
  when each message was said. Their themes start counting as shown once
  they leave the recent window. `--no-tail-exclude` restores the old
  overlapping selection.
- **Key stability.** Remembered discounts are keyed to branches of a
  tree that is rebuilt every turn. `--stable-coverage-keys` freezes the
  session's keyword order so those keys keep matching as it grows.
- **Bookkeeping bounds.** `--coverage-gc` collects remembered keys that
  match nothing anymore, and `--coverage-max-keys` puts a hard limit
  on the remembered dictionary.
- **Where a turn searches.** With several files attached, a turn
  searches only the files the question is about plus the conversation
  and any file of one or two sentences, and sizes the block from the
  words in that scope, never past a ceiling of 4096 tokens.
  `--scope off` searches every file, `/scope` names files by hand. See
  [Where a turn searches](#where-a-turn-searches).
- **When a turn searches.** A question that names a day, a month, a
  year or a span such as last week searches the conversation rows filed
  inside it, and a few from outside when the question's words are found
  better there. `--when off` searches every row, `/when` pins a window
  by hand. See [When a turn searches](#when-a-turn-searches).
- **Summary turns.** `--summary auto` profiles more themes and spreads
  the budget wider on a turn that asks for a summary. Off by default.
  See [Summary turns](#summary-turns).
- **Whether a turn searches.** `--gate auto` asks the chat model
  whether a request needs memory at all and skips the search when it
  is sure it does not. Off by default, served backend only. See
  [Whether a turn searches](#whether-a-turn-searches).
- **Session bounds.** `--max-sentences` caps how many conversation
  sentences stay in memory. Past the cap the oldest are masked out of
  selection rather than deleted, so their text and their numbering
  survive while a long session stops growing. Attached files are never
  masked. Reach for one of the bookkeeping bounds above alongside it,
  which collect the theme keys the masked sentences leave behind.
- **Theme scope.** `--per-source-themes` profiles the conversation and
  each attached file separately, so one large file cannot crowd the
  conversation out of memory.
- **Question identifiers.** `--query-identifiers` lets the question's
  identifier shaped tokens, like dates, versions and numbers, match
  memory directly. The letters only keyword gate drops them by
  default, even though memory indexes them, so a question that hinges
  on a version number can miss the turn that named it.
- **Question weight.** The memory block is chosen for what the question
  is about and for the main themes of the conversation, and the question
  counts sixteen times as much as all the themes together. The name of
  somebody who speaks all the time, as in a group chat, is left out of
  the search, because the lines closest to a name are greetings.
  `--query-mass` sets another weight, and `--query-mass off` lets the
  question count as much as the themes do.
- **Episodes.** `--episode-gap 6` splits conversation memory where
  exchanges sit more than six hours apart and gives each episode its
  own branch of the memory tree, so selection spreads across time the
  way it already spreads across attached files. A session that spans
  days otherwise blurs its epochs into one theme profile. Replayed
  conversations get real gaps from the `timestamp` field of a
  `--turns` file.
- **Author weight.** `--assistant-weight 0.5` counts assistant and
  worker rows as half a row in the theme profile. The model usually
  writes several times more text than the user, so its restatements
  can author most of the themes. Down-weighted, the themes track what
  the user talked about while every sentence stays in memory and
  stays selectable.
- **Row coverage.** `--row-coverage` remembers what was already shown
  per sentence instead of per branch of the memory tree. The tree
  reorganizes as a session grows, and a discount tied to a branch
  that no longer exists silently disappears, so long sessions repeat
  material. Tied to the sentence itself, the discount follows it
  wherever the tree puts it next.
- **Ceiling.** `--memory-cap auto` (the default) fits the memory block
  to the space the model's window actually has left and stops at 4096
  tokens with its labels, instead of a percentage that grows without
  bound.
- **Floor.** A fifth of a young session is only a few lines. With
  `--memory-floor auto` a memory block has at least 400 words, or all
  of memory while the session holds less, and `/stats` says when the
  last block was raised. See
  [How much a turn reads](#how-much-a-turn-reads).
- **Hold.** A fifth of a long session is thousands of words, read
  whether or not any of them bear on the question. With
  `--memory-hold auto` a turn that memory holds nothing for reads at
  most 400 words, the best of what is there. It acts once the session
  holds 5000 words, and never on a turn about the memory itself: a
  summary, a time window, files named by hand, or a short line in the
  first person or about what was said before. `/stats` says when the
  last block was held and how the session's turns divided. See
  [How much a turn reads](#how-much-a-turn-reads).
- **Short turns.** Terse decisions like "go with option B" stay in
  memory by default, and `--short-turns fuse` stores a bare "yes"
  together with the question it answers, so the decision is findable
  by the question's own words.

## Background ingestion

Indexing what was said (the keyword and embedding passes) runs on a
worker thread: your message is indexed while the model writes its
reply, so the next prompt appears immediately however long the paste
was. Answers do not change, because the REPL waits for the worker
before reading memory. A failed indexing keeps the message text in
`ingest_failures.jsonl` and reports at the next prompt, so nothing is
lost silently. `--sync-ingest` restores the old inline behavior.

Memory bookkeeping is failure safe in the other direction too. The
per-turn theme discounts, freshness stamps and topic baseline are
applied only once the model has actually answered. A turn that fails
partway leaves them exactly as they were, so a retry works from the
same memory the failed attempt saw instead of a worse one.

## Interrupted saves

A session's memory is saved as separate files, and a crash or kill can
land between them. The file with the text, `state.pkl`, is written last
and in one step, so a save that was cut short leaves the session as the
save before it did. The other files can be made again. A session whose
sentence vectors or settings are lost or damaged opens with every
sentence. Vectors are computed again from the text, and then a one line
notice says so and a record is appended to `load_repairs.jsonl` in the
session folder.

A damaged `state.pkl` is the one thing that cannot be put right. saltChat
then ends with a line that names the file and leaves the folder as it is.

A `salt-mcp` server that is stopped can leave messages it had answered
for and not stored yet in the session folder. saltChat stores them when
it opens the session and says how many there were.

## Who can read a conversation

A conversation holds what was said, the text of the files attached to it
and all that the [tools](tools.md) of `--mcp` returned, so its folder under
`salt/chat/sessions/` is created for your account alone. Folders made by an
earlier version keep the rights they have, and
on many machines those let every other account read them. One command
closes all of them:

```bash
chmod 700 salt/chat/sessions
```

## The kv ledger

Every turn is recorded in a per-conversation KV ledger under
`salt/chat/sessions/<id>/kvtrace/`: an append-only `events.jsonl` whose
usage keys follow the cached-token convention (`input` = freshly prefilled
sentences, `input_cached_tokens` = context re-selected from the previous
turn, `output` = the tokens of the answer) plus a per-token `tokens.npy`
matrix. What a model reasoned before its answer is in none of these. A turn
that had such reasoning carries its token count as `reasoning_tokens`, next
to the usage keys and never inside them. `/stats` shows the running totals
of both. On `--backend vllm` and `vllm-serve` every event also records the
engine's measured prefix-cache reuse (`apc_cached_tokens` /
`apc_prompt_tokens`) - the positional ground truth next to the ledger's
content-overlap split.

A turn that follows one or more delegations also carries
`agent_delegations`, `agent_delegated_tokens` and `agent_workers`. Those
sit beside the usage keys and never inside them, so anything already
reading the ledger's token accounting sees exactly what it saw before.
