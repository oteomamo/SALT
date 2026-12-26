# 🧩 Architecture

**How saltChat remembers a conversation.**

![saltChat building one conversation memory across seven sources, selecting sentences per turn, and feeding three models](assets/saltchat.webp)

**Why SALT exists.** When a prompt is too long, most compressors give
each sentence one relevance score and keep the top scorers until the
budget runs out. Under a tight budget the document's main topic
swallows everything, a failure called *theme collapse*: in a multi-hop
question, the passages about the main entity survive while the one
sentence linking it to the second entity is dropped. SALT's answer is
to map the document's themes first and make every pick cheaper for a
theme the selection has already served, so minor themes keep their
share.

Two phases. **Indexing** reads the document once and builds a keyword trie - a
reusable map of its recurring themes. **Selection** then picks a sentence subset
under a token budget, returned in original document order, query-biased or not.

```text
 INDEXING  ── once per document, reused across turns and budgets
   document → split + junk filter
           → per-sentence keywords   (BGE-small [CLS] attention + knee cutoff)
           → theme salience          (SF = #sentences keeping a word, top quantile)
           → keyword trie            (each sentence's themes, SF-ordered, form a
                                      root-to-leaf path, leaves hold sentence ids)

 SELECTION ── per budget, with or without a query
   maximize theme coverage with CELF lazy-greedy: a pick's value shrinks as its
   theme branches fill, so budget spreads across themes instead of collapsing
   onto the dominant one. A query re-weights the trie (lexical + BGE-semantic)
   without rebuilding it. → compressed prompt, original order, ≤ budget
```

The whole system as a blueprint - this map is kept current as SALT grows,
so it is the fastest way to find where a change belongs:

```text
┌──────────────────────────────────────────────────────────────────────────┐
│                                   SALT                                   │
├──────────────────────────────────────────────────────────────────────────┤
│ 1 INGEST         documents and turns become clean sentences              │
│   documents      pypdf extract · furniture scrub · tables and            │
│                  pseudocode under captions · references dropped          │
│   turns          every exchange, exact repeats dropped                   │
│   background     ingest runs off the reply path                          │
├──────────────────────────────────────────────────────────────────────────┤
│ 2 INDEX          once per sentence, reused by every turn                 │
│   keywords       BGE-small [CLS] attention · knee cutoff                 │
│   keyword trie   SF-ordered paths · theme branches · branch scores       │
│   session trie   one per conversation, in DRAM, grows every turn         │
│                  a §file branch per salt@ file + the conversation        │
├──────────────────────────────────────────────────────────────────────────┤
│ 3 SELECT         once per turn, five questions in order                  │
│   whether        not while the tail holds everything said                │
│                  a gate may skip memory                         opt-in   │
│   where          branch scores pick the files, chat always in            │
│   when           a date on the line puts its own days first              │
│   how much       20% of that, under a 4k-token ceiling                   │
│                  the floor and the hold                         opt-in   │
│   which          coverage (CELF) across turns · branch discounts         │
│                  multi-anchor query · tail-aware                         │
│                  summary mode                                   opt-in   │
├──────────────────────────────────────────────────────────────────────────┤
│ 4 ASSEMBLE       a prompt shaped for the KV cache                        │
│   system         instructions · file inventory · attach@ text   reused   │
│   tail           recent exchanges, append-only, compacted       reused   │
│   newest         SALT memory block + the question               fresh    │
├──────────────────────────────────────────────────────────────────────────┤
│ 5 ANSWER         the model replies, every token accounted                │
│   runners        HF streaming · vLLM + APC · vllm-serve client           │
│   models         model registry · GPU-pinned models                      │
│   kvtrace        per-turn ledger: cached read · fresh write ·            │
│                  output · engine-measured prefix-cache reuse             │
├──────────────────────────────────────────────────────────────────────────┤
│ AGENTS           saltChat asking other models                            │
│   roster         worker + orchestrator endpoints · personas              │
│   delegation     /offload · @NAME · /agent, each piece gets the          │
│                  trie selected for it and commits nothing                │
│   switch agent   rules over the session's numbers set the switches       │
├──────────────────────────────────────────────────────────────────────────┤
│ ENTRY POINTS                                                             │
│   one-shot       salt --data / --doc · eval.py                           │
│   chat           saltChat · saltServe · salt@ and attach@ files          │
│   commands       /doc /model /budget /scope /when /gate /stats           │
│   mcp            salt-mcp, SALT memory for an editor or a runtime        │
└──────────────────────────────────────────────────────────────────────────┘
```

## Persistent serving

How to run it is on the [Serving](serving.md) page. The design: the
chat model can run as its own long-lived server instead of inside
saltChat. `saltServe` resolves a registered model and starts a
`vllm serve` process that owns the GPU, and `saltChat --backend
vllm-serve` connects to it as a thin client. The client renders and
tokenizes every prompt itself with the same shared helpers as the
in-process backends and sends token ids over the wire, so the text the
server caches is byte-identical to the text the kv ledger counts.

The design leans on the KV-cache-shaped prompt layout above. The stable
head (instructions, file inventory, `attach@` full texts) and the
verbatim tail are cached by the server's automatic prefix caching, and
both persist with the session: attachments reload in attach order and
the tail reloads verbatim, so a resumed conversation renders the same
prompt bytes the server already holds. Exiting saltChat costs neither
the cache nor the model load. The server reports its measured reuse per
turn through the additive apc fields in the ledger, and the client needs
no vLLM install of its own, so the server can run whichever vLLM release
fits the GPU, even from a separate environment.

## Multi-GPU

A model too big for one card, or a box whose first card also drives the
display, can spread across several cards with a `--gpu` list. `--gpu 0,1`
splits the chat model's weights over GPUs 0 and 1: the vllm backends
(in-process and `saltServe`) tensor-parallel it, and the hf backend loads
it with a balanced `device_map`. The BGE encoder that scores salience
rides the last card in the list, inside the memory the per-card cap leaves
free.

Each card in the group is capped at a fraction of its memory (`0.80` by
default across several cards, `0.85` for a lone card under `saltChat` and
`0.90` for a lone `saltServe` card), which leaves
headroom for activations, the KV cache, and the encoder. The list also
pins PCI bus order, so a `--gpu` index names the card `nvidia-smi` shows,
and the model and the encoder always agree on which physical card an index
means. One card, or no `--gpu`, keeps the original single-card path
unchanged.

## Provenance-aware memory

Compressed conversation memory used to arrive anonymous. Every excerpt sat
under one shared header, so the model could not tell the user's words from
its own, could not tell an early statement from the later one that revised
it, and had no idea whether something was said a minute ago or last week.
The excerpts were accurate and unattributable at the same time.

Each excerpt now carries its origin. The conversation part of the memory
block is cut into one section per turn, headed with that turn's number, who
was speaking, and how long ago it was said, and the reading guide the model
receives tells it that higher turn numbers are later. The turn and the
speaker were already in the session store and simply went unused. The time
is new: every ingest records when it happened, one stamp per message, saved
alongside the sentences. Sessions written before that carry no stamp, and
their labels leave the age out rather than inventing one. `--no-turn-labels`
returns to the single anonymous header.

An age alone names no day. "58d ago" answers how long, and a model asked on
which day, or how many days are left, had to count back from a today it was
never told. So the block opens with the day the turn asks on, a message
from another day is labeled with its date in place of its age, and a block
that a [time window](#when-a-turn-searches) narrowed says which time it
covers, so that a model reads silence about another day as not searched
rather than as never said. The block is the only part of the prompt that is
new every turn, and so the only place for any of this.

Sections cost a header of roughly a dozen tokens per turn that wins budget,
which is why they are grouped by turn rather than attached per sentence.
Because selection returns sentences in the order they were spoken, and a
message's sentences enter the store together, a section is always exactly
one speaker's turn and the sections read in chronological order.

Alongside the excerpts sits a map of the conversation: one line per earlier
turn giving that turn's strongest keywords. It is built from the keywords
SALT already extracted at ingest, so it adds no model work at all. `/stats`
always prints it, and `--conversation-map` places it at the top of the
memory block. There it answers a question the excerpts cannot: whether a
topic came up at all. A subject discussed on turn 5 is invisible on any
turn where none of turn 5's sentences win budget, and the map makes it
visible as a pointer the model can ask about.

The map is a signal and never a gate. It changes nothing about which
sentences are selected, and the reading guide tells the model to treat it
as an index rather than as something anyone said. A long conversation
shows only its recent turns, and the header states that coverage, because
a map that quietly dropped older turns would read as proof a topic never
came up.

## Stable coverage keys

The cross-turn memory remembers what it has already shown as counts on
branches of the keyword tree, keyed by each branch's keywords. That
tree is rebuilt from document frequencies every turn, so as a
conversation grows a branch can come back under a different keyword
order, and the remembered counts stop matching anything. The
suppression quietly stops applying, and the same material can be
selected again as if it were never shown.

`--stable-coverage-keys` freezes the keyword order per session. A new
keyword joins at the tail of a persisted order rather than at its
current frequency rank, so every existing branch keeps its identity and
the remembered counts keep applying. Append-only ordering is the whole
mechanism: a keyword added at the tail of the order lands at the tail
of every branch that contains it, so every existing branch prefix, and
with it every remembered count, survives untouched.

Two companions complete it. Theme membership is sticky under the flag,
because a keyword falling below the theme cutoff would otherwise remove
its branches wholesale no matter how the order is frozen. A keyword
keeps its place while its remembered counts are alive and lets go once
forgetting clears them. And keys with no matching branch left, from
before the flag was on, are dropped once and counted, instead of being
carried forever.

The cost is ordering quality: a topic that becomes dominant late sits
deeper in the tree than frequency ordering would place it. The flag is
off by default, and `/stats` reports how many remembered keys matched
or orphaned each turn so the trade can be judged on real sessions.

## Bounded long sessions

A conversation that never ends used to grow in the one place that
costs something every turn. Selection read the whole session store,
and the memory block's size is a share of the words stored, so the
per-turn work and the memory block both swelled with the full history.
`--max-sentences` caps that: past the cap, the oldest conversation
sentences are masked out of selection, oldest first, and `/stats`
reports how many are still live.

Masked is not deleted. A masked sentence keeps its text, its embedding
and its row number, so the saved session stays complete, the kv
ledger's earlier references still resolve, and a resumed session sees
the store it saved. The cap leaves attached files alone and does not
count them. An attachment is a bounded cost the user chose, while
conversation is the part that grows without asking. What an updated file
no longer has is masked in the same way when the file is attached again,
so two versions of it never mix in an answer. Masking a sentence
also forgets its verbatim-dedupe hash, so re-sending it word for word
stores it again rather than dropping it against a row no longer in
memory. The near-duplicate gate likewise compares against living
sentences only, so restating what the cap masked away stores the
restatement instead of suppressing the only living copy, and the
conversation map draws from living turns only, because a line pointing
at a masked turn would point at nothing.

The cap bounds each turn, not the record. Selection reads at most a
cap's worth of conversation plus the attachments, and the memory
block's base stops climbing with age. The stored session itself still
grows with everything ever said, about 1.7 KB per sentence kept,
because keeping everything is what makes the record and its references
permanent. Bookkeeping follows the content: remembered coverage counts
whose sentences are all masked stop matching any branch, so a capped
session usually wants a coverage bound as well, and `/stats` says so
when nothing is set to collect them. Under `--stable-coverage-keys`
the frozen keyword order also keeps absorbing new theme keywords,
measured in kilobytes even at a hundred thousand sentences, and left
append-only on purpose: reordering it is the one thing the stable keys
above cannot survive.

## Incremental compression

Selection reads the whole living session every turn, and much of what
it read it had already worked out before. Every stored sentence was
cleaned and stemmed again to score the question's words against it,
and the keyword counts that decide which themes exist were tallied
again across every sentence. Neither answer can change once a sentence
is stored, so a long conversation kept paying for the same derivation.

Both are now worked out once and carried forward. A sentence's lexical
tokens are derived as it is ingested, where the keyword and embedding
passes already run, so the cost lands in the turn that added the text
rather than in every turn after it. The keyword counts are kept
current as sentences arrive and as the session cap masks old ones out,
which is the same arithmetic a full recount performs.

What is carried is derived state, never the record. None of it is
saved to disk, and anything the session cannot account for is worked
out again rather than trusted. A session reopened from disk, one
repaired after an interrupted save, or a corpus assembled some other
way all fall back to the full derivation and reach the identical
answer. That is what makes it safe to carry anything at all: a miss
costs time and nothing else, so what memory returns is exactly what it
returned before.

What still runs every turn is the part that depends on the question.
The trie is rebuilt and the selection pass runs across the living
sentences each time, because both move with the question asked and
with what memory has already surfaced. Per-file theme profiling
(`--per-source-themes`) and role weighting (`--assistant-weight`) keep
their own full recount, since their counts shift with what is masked and
with who said what.

## MCP server

Conversation memory was reachable two ways, at the prompt and from a
script, and both of them meant running SALT's own chat. Anything else
holding a conversation, an editor or an agent runtime, had no way in.

`salt-mcp` puts the memory behind the Model Context Protocol. A client
starts it, speaks JSON-RPC over stdio, and discovers the tools at
runtime. Some of them open one conversation, add turns to it, read what
it remembers about a question and put a document into it. They are the
same conversations the REPL keeps, in the same folder, so one started in
an editor can be resumed at the prompt and the other way round. Both may
hold one open at the same time. Rows are only ever added, so a program
that finds the files newer than its own copy reads them again, and one
that has rows of its own to save puts them after the rows already there.

A chat has no conversation to name, so four tools need none.
`salt_recall` looks through every conversation at once. It ranks each
line twice, by how close its vector is to the question and by the rare
words its message shares with it, joins the two rankings by place, and
fills its answer from the top, the best lines with the ones around them.
The theme selection a memory block is built with is made to cover a
conversation, and this one is made to find a sentence. `salt_remember`
keeps every note in one conversation, and `salt_forget` hides a row the
way the sentence cap does, for every program that opens the files.
`salt_compress` answers a question about a file with the selection of a
memory block, from the vectors and keywords it keeps for the last few files.

The process is the design. The encoder is loaded once, on the first
call that needs it, and stays resident, because a client that connects
and asks nothing should pay nothing and a client that asks twice should
pay once. Conversations open on demand and stay warm behind a cap, and
the one used longest ago is closed when the cap is reached: closing
finishes what it was still encoding, writes it if it changed, then lets
go. Every way of ending, a client hanging up, a Ctrl-C, a kill, runs
that same close. Where it is cut short, what the server had answered for
is still in a small file beside the conversation, and the next program
to open that conversation stores it from there.

Reading is a turn. The memory block a tool call returns is labeled like
the one a chat turn is given, and the selection is committed the same
way, so what a conversation has already surfaced shapes what it
surfaces next no matter which side asked. A server
started `--read-only` drops that commit and refuses every write, which
is what an automated client can safely be pointed at.

Two more tools belong to the agent layer rather than to memory:
`roster_list` and `salt_delegate` reach the helper models a roster
names, handing one task over with the conversation's memory selected
for it and committing nothing. `session_stats` also carries a flat
snapshot of the signals a decision about memory would be made on, and
`salt_switches` lists the switches those signals correspond to. The
switches are read-only from outside: a client can see how memory is
being selected and measure the result, and the decision to change it
stays where the session is run.

The surface is meant to outlive its clients. Tool names are forever and
schemas grow additively, the tool list is declared in the server so a
rename fails at startup, and `salt_contract` reports which version of
the contract a client has reached.

## Agents

saltChat talks to one model and remembers a conversation. A roster lets
it reach others without giving either of those up. This is not a layer
beside the chat: it is the same session, the same trie and the same
turn, with the question of who answers opened up.

Six things arrived in order, and each one is the previous one asked a
harder question.

**The roster** names models a session may reach, one server each, and
nothing is contacted until something asks. A worker is a model tasks can
be handed to. An orchestrator is a model that decides what the tasks
are. Entries either attach to a server already running or are started by
the session itself, and two servers sharing a card have to say in
writing how much of it each takes.

**Delegation** hands one task to one worker together with this
conversation's memory, selected for that task the way a chat turn
selects for its question. The selection commits nothing: no coverage
moves, the verbatim tail is untouched, and the session is the same after
a delegation as before it. That property is what makes the rest
possible. A round can select memory five times for five different pieces
of work without any of them changing what the next one sees.

**The orchestrator** turns one question into several. It is shown the
latest messages, the files attached in full, the conversation's memory
and the question, and answers with either the answer or a list of pieces
and the helper each piece goes to. Every piece then goes out with the
memory selected for it alone, so a helper never sees the plan or the
other pieces and each task has to stand on its own. What comes back goes
to the orchestrator once more, with the same material and the original
question under it, and what it writes is the reply. Pieces for different
helpers run at the same time. The thread that owns the session does
every trie read and every write, and the threads do HTTP only.

The answer becomes an ordinary turn. Same memory selected for it, same
pair in the verbatim tail, same record kept. That is the whole design
constraint: an agent turn has to be indistinguishable from a chat turn
everywhere downstream, or every reader of a conversation would need to
know which kind it was looking at.

**The switch agent** turns the question inward. Every memory switch
already travels as a keyword on the call that uses it rather than being
baked into the session, so something can vary one for a single selection
and leave the session untouched. A policy is asked once per turn, given
a closed set of signals the session reports about itself, and answers
with the switches to change for that call. Rules are written down as
sentences about the session, read by a parser that only compares and
never runs anything. A model can propose instead, and meets exactly the
refusals a written rule meets.

**Personas** ask what a helper actually is. A persona is a role written
as a file: a description the planner chooses it by, and a system prompt
the piece is answered under. It names the model it rides, which is
either a roster worker or the session's own chat model. That is what
puts a planned turn on a machine with one card, or with none. Handing
pieces to several servers at once is a latency optimization and nothing
more. Breaking a question into pieces, selecting memory for each piece
alone, framing each piece in a role and checking what comes back are the
reasons to plan a turn at all, and every one of them survives running
the pieces one at a time on the same weights. So a session fits a roster
to the cards when they allow it and keeps the same agent layer with the
roles riding the chat model when they do not, and it prints which of the
two it did and the arithmetic it did it on.

**The checker** reads a reply back against what it was written from. A
persona whose role is to verify is never handed a piece of work. It is
shown the messages, files and memory the reply was written from, what
the helpers answered and the draft itself, and it answers with a verdict
on whether the draft is supported, plus the issues it can pin to an
excerpt. It never edits the reply and it never answers the question.
Loading such a role is the whole of turning it on, and a check that
cannot be completed is recorded as skipped and costs the turn nothing.

Every step of this is off until asked for. A session that asks for none
of it consults nobody, describes itself to nobody and costs one call a
turn, byte for byte what it cost before any of this existed.

## Tail-aware memory selection

The prompt already carries the last exchanges verbatim, and selection
used to treat those same sentences as fair candidates. They match the
current question better than anything older, so the memory block kept
spending part of its budget re-showing text sitting a few messages
below, and on a real stored session that duplication reached about a
quarter of the budget. Each re-show also counted as coverage, so a
sentence's themes were most discounted at exactly the moment the tail
stopped carrying it and memory became its only home.

Selection now skips sentences that are still visible word for word in
the recent messages. The skip narrows candidacy and nothing else: the
theme map, the keyword order and every remembered discount still
describe the full living session, so the memory tree keeps the exact
shape it would have without the skip, and a skipped sentence's themes
start counting as shown only once it leaves the recent window. The
freed budget goes to older material instead, and `/stats` reports how
many sentences were left out each turn.

Matching asks for the whole sentence between word boundaries, so a short
reply never matches inside a longer word. The messages are compared in
the form their sentences were stored in, with a placeholder for a link of
200 characters or more, and a sentence altered at ingest in any other way
simply stays selectable. `--no-tail-exclude` restores the old overlapping
selection.

Through the first nine messages everything said is still on screen, and
such a turn has no memory block. The skip used to stand down there and
hand the whole conversation over a second time, and a small model took
the copy for the subject of the question. Of 48 simple questions about
the world, each asked right after a long reply, Qwen3-0.6B answered 29
right with the block and 43 without it. Qwen3-4B and
Llama-3.1-8B-Instruct answered as well either way, and so did all three
on 122 questions about the conversation itself. With files attached the
block is drawn from the files alone. Two kinds of turn still get the
conversation's own sentences: one whose recent messages are longer than
the model's window, which cuts off their start, and one that asks about
a day or a time while some of them are from another day, since a block is
what says when a message was said.

## Where a turn searches

Every attached file is its own branch of the memory trie, so a session
with several files holds several branches beside the conversation.
Selection used to treat them as one corpus: a question about one file
drew its block from every file, and the block grew with each file
added, until a huge document or a long session pushed it against the
model's window. Two things changed.

The block has a ceiling. The default memory cap fits the block to the
space the window has left and never lets it pass 4096 tokens, whatever
the session's size. Measured over chat histories of 70 to 100 thousand
words, a window-sized block bought no accuracy over the ceiling for
four times the seconds per turn, and on the largest histories it
answered worse: it held the evidence more often and used it less well.
`--memory-cap window` keeps the old window-only fit.

A turn searches only the branches it is about. Before selecting, the
session scores every branch against the question: the similarity of the
question to the branch as a whole and to its best single sentence, and
how many of the question's keywords and names the branch contains, all
from the embeddings and keywords the session already holds, at one
encoder call per turn. A file stays in scope when it sits within a small
margin of the best file on either similarity, or carries the most of the
question's names, at least one, and the conversation is always in, with
every file too short to be scored on its own. The other files leave that
turn's candidacy the way sentences already visible in the recent
messages do, and the budget fraction is taken of the words inside the
scope, with room for at least the file row closest to the question, so a
file of one line is still read. The theme map, the keyword order and the
remembered discounts still describe the whole session, so the trie keeps
its shape, and nothing about the decision persists: the next question is
routed again.

What it is worth. Measured at a fixed block size on ten conversations
attached as files, drawing the block from the right branch is worth
six to eight F1 points on the conversation benchmark when the branch
is named by hand, and the rule earns about half of that on its own,
with recall up, seconds down and the right branch kept on every
question. On sets of same-domain papers the rule keeps nearly every
file and answers as before: the signals separate distinct topics, not
documents that share one. `/scope` names the files by hand,
`--scope off` searches everything, `--branch-stats` shows the scores,
and `/stats` prints which files the last turn searched and keeps a
census of the session's routing.

## When a turn searches

A question about what was said on a given day was answered from the
whole history. Every row of the conversation carries the time it was
filed, the moment it was said in a live session or the `timestamp` a
scripted turn names, and nothing read the day off the question. Two
things changed.

A turn searches a window in time. By default the session reads a day, a
month, a year or a span relative to the moment of asking off the
question, `on 8 May 2023`, `in May`, `during 2023`, `yesterday`, `last
week`, `the last two weeks`, `last Monday`, `between May and July`, and
holds the conversation rows filed outside that window out of the turn's
candidacy, the way sentences still visible in the recent messages are
held out. The time in a question is as often when something happens as
when it was said, and `when does my flight leave on Friday` needs a
booking told weeks ago. So the share of the question's own words found
in the rows held out is compared with the share found in the rows left
in. When it is larger by more than a tenth, when neither side holds any
of it, or when the window holds fewer than twenty rows, the rows from
outside that are closest to the question stay in, up to twenty of them,
in the room the rows of the window leave in the block and in a quarter
of it at least. A request for a summary of the time, a question about
nothing but a time gone by, or a window pinned by hand, gets the window
alone. A day or a month without a year takes the conversation's own
years, latest first. Attached files are never held out, since their rows
are filed when they are attached and a date on the line says nothing
about them. A window that holds no conversation rows is not applied, and
neither is one whose rows are all still visible in the recent messages,
unless a summary of that time is asked for or the window was pinned by
hand: that turn is given those messages again and no others. The budget
is not resized, so a day that fits inside it is handed over whole.
Nothing about the decision persists: the next question is read again.
`--when off` searches every row as before. `/when <time>` pins a window
by hand, `/when auto` and `/when off` set the mode, and `/stats` and the
ledger report the window a turn searched.

What it is worth. Measured on eight conversations and 234 session
summaries, each asked for as a summary of one day with the whole
conversation in memory, the window is worth nine ROUGE-L points and
raises the share of the day's events the answer carries from four
percent to thirty, on every conversation, at a fifth of the prompt
tokens and forty percent of the time. That is exactly what handing the
day's own turns over by hand is worth: on a question that names its day,
the rule leaves nothing on the table. Without the window the block held
a quarter of the day's rows and three percent of the block belonged to
that day, whatever else was tuned. On the 233 questions of the LoCoMo
set that name a time, none of them a request for a summary, the window
alone reaches 92 percent of the messages the answer rests on. Letting
rows in from outside by this rule reaches 94 percent, at three percent
more words and with no question worse off.

A turn that asks for a summary can profile more themes. The trie's
themes are the keywords above a frequency cutoff, and coverage spreads
the budget across those themes, so a minor topic that never crossed
the cutoff has no branch to be covered by. `--summary auto` recognizes
a turn that asks for a summary by its wording, `summarize`, `recap`,
`what did we discuss`, `catch me up`, or by `/summary next`, and
selects that turn at a lower theme cutoff and a stronger discount, set
by `--summary-themes` and `--summary-lam`, for that call only. Every
other turn selects exactly as before. Measured on the same summaries,
the knobs changed nothing, with the block drawn from the wrong day or
from the right one, so the switch stays opt-in: what decided the
answer was where the block was drawn from, not how it was spread, the
third time that shape has appeared in this record.

## Whether a turn searches

Every turn searched memory, even a request that carries everything it
needs. `--gate auto` asks the chat model first, in one scored token,
whether the request can be answered without the memory of earlier
conversations, and a Yes at 0.999 or more skips the search for that
turn. The question is asked with the request alone. Shown the recent
messages too, the model grew unsure about almost every request and
the skips all but vanished.

A skipped turn builds no memory block and commits no coverage. The
conversation, the recent messages and the ingest go on as usual, and
anything that goes wrong searches. The question needs the
probabilities of the first answer token, so only the served backend
can ask it.

What it is worth. Measured on Llama-3.1-8B-Instruct over a labeled
set of requests, a third of the turns that need no memory skipped the
search, and no turn that needed memory skipped it. The threshold was
set on that model, so the switch stays opt-in, and `/stats` counts
the decisions.

## How much a turn reads

A turn's memory block was a fifth of what the session remembers, under
the ceiling, for every session and every turn. A fraction sizes the
long middle of a conversation well and its two ends badly, and each end
got a number of its own.

The young end has a floor. A fifth of a few hundred words is a few
lines, so a conversation in its first sessions answered from less than
it remembered. `--memory-floor auto` raises the block to 400 words, or
to everything the turn may select from while that is less. It asks
nothing of the question. The fraction passes 400 words once 2000 are
remembered, and from there the floor does nothing.

The other end has a hold. A request that stands on its own in the
middle of a long conversation, a sum to work or a passage to rewrite,
was handed the same thousands of words as a question about the
conversation. `--memory-hold auto` measures how much the rows a turn
may select from bear on it: how close the three closest rows sit to
the question, and what share of the question's terms the rows contain,
a rare term counting for more than a common one. A turn under both
lines reads at most 400 words. Those are still the best words the
selector has, so a wrong call costs a smaller block and never an empty
one. The hold judges a memory of 5000 words or more, since a smaller
one is found empty too easily, and it never holds a turn about the
memory itself: a summary, a time window, files named by hand, or a
short line in the first person or about what was said before.

Both numbers travel with each selection the way every switch does. A
switch rule or the model policy can set either for one turn, and the
pieces of a planned turn select under them too.

What it is worth. Measured on Llama-3.1-8B-Instruct over ten
conversations. Asked after each of its first three sessions about what
had already been said, a conversation read through the floor answers
three F1 points better over 262 questions, nothing after one session,
close to five points after two and three and a half after three, for
two to four hundred more prompt tokens a turn. With standalone
requests mixed into the same conversations at full length, the hold
cut 138 of 300 of them to the short block, and such a turn read a
third of the prompt tokens in under half the time. The requests scored
right or wrong, sums and text operations, came out right more often,
36.5 percent against 32.0, and the questions about the conversation
scored the same: of 1508 the hold cut one. An operation that quotes
the conversation is not held, since its words are in memory. Asked of
an attached document the two change nothing: over 750 questions from
four LongBench sets the hold cut none, and the floor raised the 60
documents under 2000 words and left the score where it was. Both
numbers stay opt-in, and `/stats` says when a block was raised or held
and counts the hold's decisions.

Where each stage lives:

| Stage | Code |
|---|---|
| Split + junk filter | `salt/engine/embedder.py`, `salt/engine/sentence_filter.py` |
| Keywords, BGE embedding, theme profiling | `salt/engine/trie_core.py` |
| Coverage selection (default) | `salt/engine/celf.py` |
| Prose pipeline runner | `salt/engine/compressor.py` |
| Few-shot bypass (`trec`, `triviaqa`, `samsum`) | `salt/engine/fewshot.py` |
| Dataset adapters (`--synthetic`, `--code`) | `salt/engine/dataset_modes.py` |
| Multi-turn session store | `salt/engine/session_trie.py` |
| Chat text handling (verbatim storage, short turns, the question beside a pasted text) | `salt/engine/chat_text.py`, `salt/chat/shortturn.py`, `salt/chat/asked.py` |
| Where conversations live, and the list of them | `salt/chat/folder.py` |
| Background ingest worker (chat) | `salt/chat/ingest.py` |
| Document ingest (PDF/text cleanup, `salt@`, `--doc`) | `salt/chat/pdfio.py`, `salt/chat/pdfpages.py` |
| Scoped search (branch scores, the rule, `/scope`) | `salt/chat/scope.py`, `salt/engine/session_trie.py` |
| Time windows (the parser, `/when`) | `salt/chat/when.py` |
| Summary turns (the lexicon, `/summary`) | `salt/chat/summary.py`, `salt/engine/session_trie.py` |
| Search gate (the question, `/gate`) | `salt/chat/gate.py` |
| Floor and hold (the least and the most a turn reads) | `salt/chat/hold.py`, `salt/engine/session_trie.py` |
| Chat REPL + model registry | `salt/chat/`, `salt/models/` |
| Persistent serving (`saltServe`, serve client) | `salt/chat/serve.py`, `salt/chat/runner_serve.py` |
| MCP server (`salt-mcp`) | `salt/mcp/server.py`, `salt/mcp/memory.py`, `salt/mcp/files.py`, `salt/mcp/text.py`, `salt/mcp/pool.py`, `salt/mcp/agents.py` |
| Agents (roster, personas, delegation, orchestrator, switch policy) | `salt/agents/` |
| Tools in the chat (`--mcp`, `/mcp`, reading a model's calls) | `salt/mcp/client.py`, `salt/chat/tools.py`, `salt/chat/toolturn.py` |
| Multi-GPU placement (`--gpu` list) | `salt/chat/runner.py`, `salt/chat/serve.py` |
| CLI entry points | `salt` (`salt/compress.py`), `eval.py`, `saltChat`, `saltServe`, `salt-mcp` |
