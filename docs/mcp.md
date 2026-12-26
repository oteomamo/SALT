# 🔌 MCP server

`salt-mcp` gives any program that speaks the Model Context Protocol a
memory that lasts longer than one chat. What is saved in one chat is found
from every other, whatever program saved it, and a question about a long
file is answered without the file ever entering the chat. The server speaks
JSON-RPC over stdio and is started by the client, not by you.

## Install

The server ships with the optional extra. Install it from the cloned
`SALT` folder:

```bash
pip install -e ".[mcp]"
```

Check it:

```bash
salt-mcp --version
```

## Point a client at it

One line in a terminal is enough for these:

| Client | Command |
|---|---|
| Claude Code | `claude mcp add --scope user salt -- salt-mcp --tools memory` |
| Codex CLI | `codex mcp add salt -- salt-mcp --tools memory` |
| Gemini CLI | `gemini mcp add -s user salt salt-mcp -- --tools memory` |
| VS Code | `code --add-mcp '{"name":"salt","type":"stdio","command":"salt-mcp","args":["--tools","memory"]}'` |

Most other clients read a JSON file naming the servers they may start.
The entry for SALT is the command and its flags:

```json
{
  "mcpServers": {
    "salt": {
      "command": "salt-mcp",
      "args": ["--tools", "memory"]
    }
  }
}
```

**Claude Desktop** reads `claude_desktop_config.json`. Open its
settings, edit the config, and put the block above in it. The app
starts the server when it starts and stops it when it quits.

**Cursor** reads `~/.cursor/mcp.json` for every project, or
`.cursor/mcp.json` inside one project. **LM Studio** reads
`~/.lmstudio/mcp.json`. Same block every time. **Zed** keeps the entry
under `context_servers` in its settings.

**Codex** asks a server for its tools when a chat begins and waits one
second for them. On a busy machine, give it more time with the line
`mcp_optional_startup_grace_ms = 10000` at the top of
`~/.codex/config.toml`.

Anything else that speaks MCP works the same way: it needs a command to
run, and `salt-mcp` is on the path once the extra is installed. Use the
full path that `which salt-mcp` prints if the client does not find it.

Then try it. Tell the client "remember that the dentist is on March 3",
open a new chat, and ask when the dentist is.

`--tools memory` offers the four tools a chat needs on an ordinary day.
Leave it out when the client is a program of yours that keeps
conversations itself, and it offers all of them.

## How the server runs

One process, started by the client and living as long as it does. It
answers a client within a second, and it stays small, about 70 MB, until
a call reads or stores something. That call takes a few seconds longer
than the ones after it, because it loads the encoder, which then stays
in memory. On a new machine it downloads the encoder first, about 130 MB
from Hugging Face.

Conversations are opened on demand and kept warm, because a client that
adds a turn is usually about to read memory. Past
`--max-open-sessions` the one used longest ago is closed, and closing
means finishing what it was still encoding, writing it if it changed,
and then letting go.

One client per server. The folder of conversations can be shared, so
`saltChat` at the prompt and a server in an editor may both have the
same conversation open, and two servers may too. Before each use a
conversation is read again when another program has saved it, and a save
puts its own new turns after the ones already on disk. After an update,
restart the ones that are still running, since a version from before
3.0.65 saves over the others.

A new conversation can be read by your account alone, and so can the
whole sessions folder when the server creates it. Folders that are
already there keep the rights they have. `chmod 700` on the sessions
folder closes everything in it to the other accounts of the machine.

No GPU is required. On a machine without one the encoder runs on the
CPU, which is slower per call and needs nothing installed beyond the
package. It takes four threads there, because more of them only wait for
each other beside an editor and a build. `OMP_NUM_THREADS` in the
server's environment sets another number. `--gpu`, `--device` and
`--bge-device` put the encoder on a card when there is one. Reading a long
document takes up to two gigabytes there, which are given back after it.

When a client stops a call, the work on it ends at once. Only a document
that is being stored is stored to its end, and the calls after it wait
for that.

## Server flags

| Flag | Effect |
|---|---|
| `--version` | print the SALT version this server carries and exit |
| `--device` | device for the encoder (default: `cuda` when there is one with room for it, else `cpu`) |
| `--gpu` | CUDA index or comma list, with the encoder on the last card |
| `--bge-device` | device for the encoder, winning over `--device` |
| `--tools` | which tools to offer: `all`, or `memory` for `salt_recall`, `salt_remember`, `salt_forget` and `salt_compress` alone (default: `all`) |
| `--sessions-dir` | where conversations live (default: the folder saltChat uses) |
| `--max-open-sessions` | how many conversations stay open at once (default: 8) |
| `--max-ingest-chars` | longest text one call may carry (default: 400000) |
| `--doc-root` | read documents by path only from under this folder (default: any PDF, web page or text file the server can read) |
| `--memory-cap` | ceiling on what a memory read, a lookup or a question about a file returns, in tokens (default: `auto`, which is 4096) |
| `--roster` | roster of helper models this server may delegate to |
| `--read-only` | answer reads and refuse every write |

## Tools

| Tool | What it does |
|---|---|
| `salt_recall` | look something up in every conversation at once |
| `salt_remember` | keep one sentence for every later chat |
| `salt_forget` | take one line out of memory |
| `salt_compress` | read a long file and return what answers a question, or make a text shorter |
| `session_create` | start a conversation whose memory this server keeps |
| `session_resume` | open one that already exists, with the memory it had |
| `session_list` | every conversation on disk, most recently written first |
| `session_stats` | what one conversation holds |
| `session_add_turn` | remember a message, or a whole exchange at once |
| `session_memory` | what the conversation remembers about a question |
| `salt_ingest_document` | read a document into a conversation's memory |
| `salt_contract` | which version of this tool contract the server speaks |
| `roster_list` | the helper models this server can reach |
| `salt_switches` | the memory switches and what each one is set to |
| `salt_delegate` | hand one task to a helper model |

Every argument carries its meaning in the tool list, so a client reads
there what to send. One sent as `null` counts as left out. One that the
tool does not have is ignored, and the reply names it, in `warnings`, at
the end of a reply in plain text, or in the reason when the call is
refused. A tool without arguments says nothing about one, because some
clients always send it something.

`salt_contract` answers the question a client asks first: which surface
am I talking to. It returns the contract number, the SALT version, and
every tool this server offers, in order.

The surface grows one way only. Tool names are forever, a renamed tool
being a break every client feels silently, and schemas grow additively:
a new argument is optional with a default, a new response field is
added beside the others, and an existing field is never repurposed. The
contract number moves only if that promise is ever broken, so a client
that reads a `1` knows every tool it learned still means what it meant.
The version in the handshake is the SALT version, so a client log
records which build it spoke to.

## One memory for every chat

Three tools work on every conversation in the sessions folder at once, so
a client never has to name one. They answer in plain text, for the model to
read. What you say in a chat gets there when its model saves it with
`salt_remember`, or without its help when you let the client
[save every message](#save-every-message). saltChat keeps all of it by
itself.

The server tells the model of the client when to use them: to look things
up before it answers about you, your work or an earlier chat, and to save
what will still matter later. How well that works depends on the model.
When it does not do it on its own, ask it to check its memory or to
remember something.

### Save every message

A model saves what looks important to it, and it misses a lot. Claude Code
and Codex can send every message to this server on their own, with two
hooks. Each chat then becomes a conversation, and `salt_recall` finds what
was said in it from every other chat.

For Claude Code, put this into `~/.claude/settings.json`. When the file
has settings already, add the `hooks` part to them:

```json
{
  "hooks": {
    "UserPromptSubmit": [{"hooks": [{
      "type": "mcp_tool", "server": "salt", "tool": "session_add_turn",
      "input": {"conversation_id": "${session_id}", "role": "user",
                "text": "${prompt}", "hook": true},
      "timeout": 10
    }]}],
    "Stop": [{"hooks": [{
      "type": "mcp_tool", "server": "salt", "tool": "session_add_turn",
      "input": {"conversation_id": "${session_id}", "role": "assistant",
                "text": "${last_assistant_message}", "hook": true},
      "timeout": 10
    }]}]
  }
}
```

For Codex, the same block goes into `~/.codex/hooks.json`. At its next
start Codex says that hooks need review. Trust them there, because it runs
none of them before that. In both, `salt` is the name you gave the server.

What you type and paste is saved, a password too, and so is the last answer
of every turn, but not the steps in between. Codex also sends the tasks that
it gives to helper agents, as if you had typed them. The files stay on this
machine, and a lookup gives what it finds in them to the model you are
talking to.

When you ask for something to be forgotten, that message is not kept
either, nor is the answer to it. The same holds for something that you say
and take back in one message.

Each open chat takes about 800 MB of memory after your first message in
it, because its server loads the encoder to store what was said.

To stop, take the block out. To erase a chat, delete the folder of its
conversation. The folder has the id as its name that a lookup shows in
brackets, and it is in `salt/chat/sessions` in the `SALT` folder unless
`--sessions-dir` names another place.

Claude Code asks before a tool runs for the first time. To allow the tools
of SALT once and for all, add `"permissions": {"allow": ["mcp__salt"]}` to
the same file.

### salt_recall

| Argument | Meaning |
|---|---|
| `question` | what to look up, as a whole question. Left out, the answer is an overview |
| `conversation_id` | only to search one conversation |
| `max_tokens` | the most the answer may take, `1500` by default. A clear answer takes less |

A lookup reads every conversation in the folder: the notes, what was said
in saltChat and through other clients, and the files that were put into
them. A line is found by its meaning and by the words it shares with the
question, so a name or a part number alone is enough. It comes back with
who said it, which conversation it is from and the day, so that of two
lines that disagree the later one holds. The best ones come with the lines
around them. Lookups work best in English. In a language that the built-in
encoder does not know, such as Thai, they find little.

A question that names a time, such as "what did we talk about last week",
is answered from that time. "What do I have on January 10" looks for what
was said about that day. Without a question, or with one like "what do you
know about me", the answer is an overview: the notes, what you said about
yourself, and what each conversation was about. When nothing in memory is
clearly about the question, the answer says so and holds only the closest
lines.

A lookup changes nothing. To give a client a memory of its own, apart from
your saltChat conversations, start its server with another
`--sessions-dir`. In Claude Code a project can have one, when you run this
in its folder and keep `.salt-memory` out of its repository:

```bash
claude mcp add --scope project salt -- salt-mcp --tools memory \
  --sessions-dir '${CLAUDE_PROJECT_DIR:-.}/.salt-memory'
```

### salt_remember

| Argument | Meaning |
|---|---|
| `text` | one complete sentence that can be understood alone (required) |
| `replaces` | the old line it corrects, optional |

A note is kept word for word. All of them go to one conversation named
`notes`, whichever client they come from. `saltChat --conversation-id notes`
opens it like any other.

With `replaces` the old line is forgotten in the same call. The reply also
names lines that are already in memory about the same thing, so that a
model can correct what is out of date.

### salt_forget

| Argument | Meaning |
|---|---|
| `text` | the line to forget, as `salt_recall` showed it (required) |

The line is taken out wherever it was said, in a note, a chat or a file. One
that only looks like it stays, and a few vague words forget nothing. The
reply then lists the closest lines, for a second call with the whole line.

A forgotten line is hidden, not erased. No lookup and no memory block
shows it again, not in saltChat either, but its text stays in the
conversation's files on this machine, and the last messages that saltChat
keeps word for word can still hold it. Saying it again brings it back, and
so does putting the file that holds it in again. An old list of messages
that a client sends once more does not. To erase a conversation, delete its
folder.

## salt_compress

| Argument | Meaning |
|---|---|
| `path` | the file for the server to read, a `.pdf`, `.html`, `.txt`, `.md`, `.rst` or `.text` one |
| `query` | what you want to know, optional |
| `text` | a text to make shorter, in place of `path` |
| `budget_pct` | the share of the words to keep, optional |

**A question about a file.** Give it a `path` and a `query`, and the server
reads the file itself and returns the sentences that answer the question, in
their order, with `...` where something between two of them was left out.
They are chosen the way a saltChat turn chooses from its memory, and are a
fifth of the file unless `budget_pct` says otherwise. The model of the client
never reads the rest, which is what saves its window. A `note` says when no
sentence of the file is close to the question, so that the answer may not be
in it.

The last four files stay ready, so the next question about one of them is
answered in a fraction of a second. The first one takes longer, since every
sentence of the file is encoded once. A call spends at most 20 seconds on
that and begins with the parts that share words with the question. When that
is not enough for a very long file, the `note` says how many sentences were
not read yet, and the next question goes on from there.

**A file or a text made shorter.** Without a `query` the result keeps what
covers the whole, in a fifth of the words. With a `text`, a query biases the
selection toward the sentences that answer it, the same as for a file.

A reply about a file has at least 400 words, unless `budget_pct` asks for
fewer, and at most what `--memory-cap` allows.

Which files a `path` may name is set with `--doc-root`, described under
[Documents in a conversation](#documents-in-a-conversation).

The reply holds the text and the numbers behind it: how many words went in
and came back, how many sentences were found and kept, the word budget, the
token count of the result, and the share of the text's themes the result
still covers. For a file it also names the `source` and the number of
`pages` of a PDF.

The text is split by line and by sentence, the way a chat message is,
and selected with the defaults of the `salt` command. Headings, table
rows and short lines such as "Door code: 4471" stay, and so does what
stands between `<` and `>`.

A JSON document is read one record a line, so a value that is kept keeps
its name. A long record takes several lines, and each of them says which
record it is from. Columns that come as lists beside each other are read
as the rows of a table. What stands beside the records, such as a total,
the units of a table or the names of its columns, comes along when it is
short.

Only a web page loses its tags, and a text with five or more closing
tags is read as one. A link comes back as `<url>`, and a picture written
into the text as `<data>`. In the answer to a question about a file a
link stays as it is.

A number, a version, a file or a day that a question names is looked
for, and the sentences that hold it come first. A day is found in the
usual English ways to write it, and the question may say `tomorrow` or
`last Friday`.

A budget too small for any whole sentence is raised to one, so a short
text comes back as its best sentence. The `word_budget` of the reply is
the budget that was used. A text without a word or a number in it comes
back empty with a `note` that says so.

## Conversations

The tools above are for a chat. A program that keeps conversations of its
own, an agent runtime for example, works on them one by one instead.
`session_create` starts one, `session_resume` opens one again later, and
what the conversation has accumulated is memory the server keeps between
calls.

`session_list` shows what is on disk, newest first, with the turn and
sentence counts each one recorded. `session_stats` opens one and reports
what it holds now: turns, sentences, how many are still live after any
cap, attached files and the budget it compresses under.

These are the same conversations `saltChat` keeps, in the same folder
and under the same naming rule, so a session started here can be
resumed at the prompt and the other way round. What the prompt does
with them is on the [Chatbot mode](chatbot.md) page.

### Remembering and reading

`session_add_turn` puts something said into the conversation's memory.
It takes one `text` with a `role` of `user` or `assistant`, or an
`exchange` list of both sides in one call, which is the usual shape and
saves a round trip. Each entry of the list has a `role` and a `text`,
and `content` is understood as `text` too. A call with both a `text` and
an `exchange` is refused. The work happens on the session's own worker,
in the order it arrived. A client that sends its next call before it has
the answer to this one can see the two change places. Pass `sync` to
wait for the work, which is worth doing when the next thing you do is
read.

A short message such as "Door code: 4471" is remembered like any other.
In the reply `added` counts the messages the call took in, and
`new_sentences` the sentences of theirs that are stored so far, which is
the final number when `sync` was set. It is 0 for a message that has no
word or number in it.

A sentence its speaker says again moves to where it was said last, so
after "we deploy on Monday", "on Thursday" and "on Monday" again, Monday
is the newest word on it. In an `exchange` of more than two messages a
repeat adds nothing instead, since a long list is often a history that was
sent before.

`session_memory` is the read. Give it a query and it returns a labeled
memory block like the one a chat turn is given: today's date, then
excerpts grouped by where they came from, each conversation excerpt marked
with the turn, the speaker and when it was said. `budget_pct` sets how much
of the conversation the block may spend. Left out, it is the session's
own budget and at least 400 words, so a short conversation comes back
whole. A small fraction of it can be less than one sentence, so a read
always has room for the one closest to the query.

The block stops at the ceiling a chat turn has, however long the
conversation is and whatever `budget_pct` asks for: 4096 tokens with
its labels. The server counts them with the encoder, a few percent off
what a chat model counts. `--memory-cap` sets another ceiling or turns
it off. The reply's `word_budget` says how many words the block could
spend, and `word_budget_capped` says whether the ceiling cut it.

A read is a turn. The selection is committed the way a chat turn
commits it, so what the conversation has already surfaced shapes what
the next read surfaces. Anything submitted but not yet encoded is
finished first, so a turn added a moment earlier is never missed.

For one question about a long conversation, `salt_recall` with its
`conversation_id` is the shorter way. It answers within `max_tokens` and
changes nothing.

Open sessions are held warm, up to `--max-open-sessions` of them. Past
that the one used longest ago is closed, and closing writes it first,
so a conversation is never dropped with unsaved turns in it. One that
cannot be written stays open.

Anything a client should know about a conversation that is not a refusal
comes back in a `warnings` list on the reply, such as a message that
could not be stored or a repair its files needed. A message that failed
is named once, by the reply that waited for it or else by the next one,
and can be sent again. A conversation whose files disagree after a crash
opens as its last complete save left it. Sentence vectors that were lost
are computed again from the text, and the reply says what was repaired.
Only a damaged `state.pkl`, the file with the text, is refused, with a
reason that names it.

A conversation that cannot be saved, on a full disk for example, goes on
in memory. Until a save works, every reply about it that comes after the
failure says so and gives the reason, `session_stats` included, and
every further call tries again.

`session_add_turn` answers before its messages are stored, and a server
that is stopped after the answer does not lose them. When a client hangs
up, and at a Ctrl-C or an ordinary kill, the server first stores what is
queued and writes every open conversation that changed. A Ctrl-C or kill
that arrives while that write is running waits for it, and a second one
stops the server at once. Many clients do not wait so long and end the
server for good after a few seconds. What was not stored by then is
still in a small file in the conversation's folder, `pending-` and a
number, and the next program to open the conversation, a server or
saltChat, stores it. Every message is stored once, also when several
programs open the conversation at the same moment. A read-only server
leaves the file where it is, and its answers do not know what is in it.

## Documents in a conversation

`salt_ingest_document` puts a file into a session's memory. Give it a
`path` and it reads the file itself, PDF, web page or text, or give it
`text` you already have. Either way it is filed under a source name and
becomes its own branch of the session, so a long document and the
conversation around it never crowd each other out of the memory block.

`source_name` is what excerpts are labeled with. Only the last part of
whatever is passed is kept, and on one line, so a name can never point
somewhere on disk or pass for a heading of the memory block. A file read
again from the same `path` takes the place of its older version, the way
attaching it again does at the prompt, and `removed` in the reply says how
many sentences went. Another file of the same name gets its folder in
front, so the name to use from then on is the `source` of the reply. A
`text` under a name that is there already is added to it. When a page of a
PDF or some characters of a text file could not be read, the reply has a
`warnings` list that says so.

A document past `--max-ingest-chars` is refused. A plain text file that
is far past it is refused by its size, before any of it is read.

By default a `path` may name any `.pdf`, `.html`, `.txt`, `.md`, `.rst`
or `.text` file the server process can read. Other kinds are refused.
`--doc-root DIR` narrows that to one folder, which is worth setting when
the client driving the server is a model rather than a person. A path
that is not a full one is looked up in that folder. A path outside it is
refused with a reason beginning `invalid argument:`, and the check reads
the path after links are followed, so a link inside the folder pointing
out of it is outside it. The `text` form
is untouched, since text the client already holds was never read from
disk. `salt_contract` reports the folder in its `doc_root` field, so a
client can see the limit before it calls rather than after.

## Reading a conversation as numbers

`session_stats` carries a `snapshot` block: a flat set of signals
describing the conversation as it stands. How many sentences it holds,
how many are still selectable and what share of them that is, how many
turns, how many words are live, how many files are attached and how
much of the memory they account for, how old the conversation is, what
budget it selects under, and what its last read measured, including how
far the question drifted from the recent conversation and how much of
the coverage table no longer matches anything live.

Proportions are signals of their own rather than something a reader
works out, because the rules a session can be given later compare
values and do not calculate them.

Every value is a number, a boolean or nothing at all, and nothing at
all means this conversation cannot say rather than zero. A conversation
held here has no chat model and no verbatim tail, so the signals about
those come back empty.

`salt_switches` is the other half. It lists the memory switches, what
this server has each one set to, what it ships as, and which number in
the snapshot or in a compression's own statistics reports whether it
did anything. The switches are read-only over MCP: a client can see how
memory is being selected and measure the result, and the decision to
change it stays where the session is run.

Together they are a loop an agent can close on its own: read the
numbers, see which switch addresses them, and measure whether it
helped.

## Helper models

Start the server with `--roster FILE` and it can hand work to the
smaller models that file names. The roster is the same one `saltChat`
takes, described on the [agents](agents.md) page, and the models in it
are servers of their own that are already running.

`roster_list` returns what is in the roster: each model's name, role,
alias, whether it is attached or spawned, where it lives and how many
calls it has taken. Pass `probe` and each endpoint is contacted for the
model it is actually serving, which is the only way to find out that a
declared helper is not there.

`salt_delegate` hands one task over and waits for the whole answer.

| Argument | Meaning |
|---|---|
| `task` | what the helper is asked to do (required) |
| `conversation_id` | whose memory to send with it, optional |
| `target` | which helper, needed only when the roster names several |
| `context_query` | what to select the memory for, when the task itself is a poor search line |
| `budget_pct` | how much of the conversation the context may spend |
| `ingest` | keep the answer as a turn of the conversation |

With a `conversation_id` the task travels with that conversation's
memory, selected for the task the way a chat turn selects it, and with
at least the sentence closest to it. Selecting it changes nothing: the
conversation is the same after a delegation as before it, which is what
makes it safe to ask several helpers the same question. Without one it
is a task on its own, and the helper gets no context at all.

The server takes one call at a time, so a call made while a helper is
still answering waits for that answer.

The answer comes back with what it cost and how much context it went
out with. Every delegation under a conversation is also filed in
`delegations.jsonl` beside that conversation, so what was asked, of
whom, and how it ended is a record rather than something only the
client saw.

`ingest` is the exception to changing nothing. With it, an answer is
remembered as a turn of its own, headed with the helper it came from
rather than as something the conversation said. It is off by default:
a helper's prose in memory is a decision, not a side effect.

A reasoning model's working is cut before that. Text between `<think>`
tags is what the model considered, and a conversation should not be
able to recall it as though it had been said. The reply always comes
back in full, so nothing is hidden from the client.

## When a call is refused

A refusal reads `Error executing tool`, the name of the tool, a colon and
the reason. The reason opens with a fixed phrase saying what kind it is, so
a client can branch on the kind and a person can still read the sentence.

| Kind | The reason begins | When |
|---|---|---|
| invalid argument | `invalid argument:` | an argument is missing, empty, out of range or of the wrong type |
| invalid session id | `invalid session id:` | the id is not one a conversation may be called: at most 255 letters, digits, `.`, `_` and `-`, starting with a letter or a digit |
| not found | `no such conversation:` | the conversation, or a file, is not there |
| too large | `too large:` | a text is past `--max-ingest-chars` |
| read only | `read-only server:` | the call would write and the server may not |
| no roster | `no roster:` | a helper was asked for and none is loaded |
| worker failed | `worker failed:` | the delegation could not be sent at all |
| failed | `the call failed:` | anything else, with the fault named |

A helper that answers badly is not a refusal. A delegation that timed
out or reached a model that is not there comes back as a normal result
with its status saying so, because the call itself was fine.

Nothing else reaches the client. An unexpected fault is reported as the
last kind with its type named, never as a traceback.

## A server that only reads

`--read-only` starts a server that answers questions about
conversations and changes none of them. Reads all work: `salt_recall`,
`salt_compress`, `session_list`, `session_resume`, `session_stats`,
`session_memory`, `roster_list` and `salt_delegate` itself. Writes
refuse: `salt_remember`, `salt_forget`, `session_create`,
`session_add_turn`, `salt_ingest_document` and a delegation asking for
`ingest` come back as a refusal whose reason begins `read-only server:`,
naming the tool and saying why, so a client can tell a server that will
not from a call that was wrong.

The tool list is the same either way. A read-only server offers every
tool and refuses the writing ones when called, rather than hiding them,
so what a client discovers does not depend on how the server was
started. A delegation still runs, since asking a helper a question
reads the conversation without moving it, but nothing about it is
written down.

A memory read normally counts as a turn: the selection is committed, so
what has already surfaced shapes what surfaces next. Read-only drops
that commit, and says so in the reply with `committed: false`. Nothing
in the session folder is written at all. A conversation whose files need
a repair is repaired in memory only.

This is what to point a shared or automated client at when it should
be able to look at conversations without being able to change them.

A useful pair: run your own work through `saltChat` or a normal server,
and give anything automated a read-only one over the same folder.

```json
{
  "mcpServers": {
    "salt-readonly": {
      "command": "salt-mcp",
      "args": ["--read-only", "--sessions-dir", "/path/to/conversations"]
    }
  }
}
```

It can list the conversations, read what any of them remembers about a
question, report their numbers and ask a helper model something, and it
cannot add a turn, ingest a document or leave a mark on the folder.

## What is not here

Some things are deliberately left out of this first version. A
conversation's turns are not written to the kv ledger the REPL keeps,
so an MCP client's traffic does not appear in a session's turn records.
There is no full-context attachment either: a document joins the memory
and is compressed with everything else, the way `salt@` works at the
prompt, rather than riding whole in every prompt like `attach@`. The
searches a saltChat turn narrows itself to, the attached files a
question is about and the time it names, are the REPL's own reading of
the user's line and do not apply to `session_memory`: a conversation's
memory is selected from everything it holds. `salt_recall` does read the
time a question names.
