# 🧰 Tools in the chat

`saltChat --mcp FILE` gives the chat model the tools of MCP servers:
read a file, look up a note, run a calculation. The model asks for a
tool, you say whether it may run, and the reply is written with what
came back. Without the flag nothing of this is loaded, and no prompt
mentions a tool.

The other direction, SALT's memory offered to other programs, is the
[MCP server](mcp.md).

## Start

Install the optional extra once:

```bash
pip install -e ".[mcp]"
```

Write a file naming the servers. It is the JSON other clients read, so
most existing files work as they are:

```json
{
  "mcpServers": {
    "files": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/home/ada/notes"],
      "allow": ["read_text_file", "list_directory"]
    },
    "time": {
      "command": "uvx",
      "args": ["mcp-server-time"],
      "allow": ["get_current_time"]
    }
  }
}
```

```bash
saltChat --model qwen3-4b --mcp servers.json
```

saltChat starts every program of the file with your rights, and `npx` and
`uvx` download what they run. Name only servers you trust, and read a file
somebody else wrote before you use it.

`allow` is saltChat's own key. The tools it names run without a
question, so it is the place for tools that only read.

A server is given only the basic variables of your shell, such as `HOME`
and `PATH`. Name what else it needs under `env`, where `${API_KEY}`
stands for the variable of that name.

A server that runs already, on this machine or elsewhere, is named by
its address, with the key it asks for:

```json
"issues": {
  "url": "https://example.org/mcp",
  "headers": {"Authorization": "Bearer ${ISSUES_TOKEN}"}
}
```

An older server that answers with an event stream needs `"type": "sse"` in
its entry too, unless its address ends in `/sse`. What the model writes
into a call leaves your machine when the server is elsewhere. saltChat
sends it to the server in the file and asks no other one, but what that
server does with it is out of sight. When it answers that another server
is to be asked, the call ends and a line names that server. If it is the
right one, put its address into the file. A call that is to go from
`https` to `http` ends too. A slash too many at the end of the address is
often the cause. A server that wants you to log in through a browser does
not work here.

A long tool list costs tokens and makes the choice harder, so offer only
what you need. `"includeTools": [...]` names the tools a server may
offer, and `"excludeTools": [...]` names the ones to leave out.

`/mcp` lists the servers, their tools and the tokens they add to a turn.
`/mcp off` answers without tools until `/mcp on`. A server that does not
start says why, and the others go on without it. It has 30 seconds, and
Ctrl-C ends the wait earlier. When a first download takes longer, run the
command of that server once in a shell. `/mcp restart NAME` then reads its
entry from the file again and starts it anew. A server whose entry is gone
stays off.

## Who picks the tool

A small model forgets its tools, above all after a talk that needed
none. So before a turn saltChat asks it which of the tools could help,
with your message alone in front of it. When it names one, that tool is
put in front of it, the call is begun and the model fills in the
arguments. It is asked again after every result. When it says none, it
writes the reply. A turn that needs no tool has the prompt it would have
without them, as long as the window is not nearly full.

A short answer such as "yes, please" is shown with the question it
answers. A message after a turn that used a tool is asked about once
more with that call named, so "and the second one?" finds its tool.
The files attached with `salt@` or `attach@` are named too, so that no
tool opens them again.

`--mcp-pick first` asks for the first call of a turn alone, and a Llama
model gets that by default. With the tools in sight it goes on by itself
and does better at tasks of several steps, for a longer prompt.
`--mcp-pick off` leaves it all to the model, for one that calls its
tools reliably. Then the whole tool list rides in every prompt. So it does
with a model that reasons before every reply, which is never asked.

## The question before a tool runs

```
[tool] notes / delete_note wants to run with:
    id: 3
  Its server says that it can delete or overwrite.
  run delete_note? [y]es once, [a]lways in this session, [n]o:
```

`y` runs this one call, `a` runs this tool without a question until the
conversation ends, and `n` or Enter alone runs nothing and tells the
model so. After an `a` too, a call that repeats one of the last turns word
for word is put to you again. A tool on an `allow` list never is. What you
typed while the model was still writing answers no question. It stands on
the next prompt again.

The third line appears when a server describes its tool as one that only
reads or as one that can delete. It is the word of that server, and nobody
has checked it. At the start a note names every tool of an `allow` list
that can delete by its server's own word.

A scripted run (`--turns`) has nobody to ask. It offers the model the
tools of the `allow` lists and no others.

What a tool returns is text from outside, and it can hold orders meant
for the model. It never starts a tool by itself, and a call the model
makes after reading it is put to you, unless that tool is on an `allow`
list or you answered `a` for it. So keep a tool that sends, writes or
opens any address off the list when another one reads what others wrote.
Read the arguments before saying yes, above all for tools that send, write
or delete.

## Long results

A file or a page is often longer than what a local model reads well. A
result of more than `--mcp-result-words` words (1,500 by default) goes
through SALT with your question first, and the model reads the excerpt
together with a note that it is one. The whole result stays on disk, up
to a million characters.

A result in JSON is read record by record, so a value that is picked
keeps its name. A long record, such as a mail, is read in parts, and
each of them says which mail it is from. The hours of a forecast and
their temperatures, which come as two lists, are read as the rows of one
table. What stands beside the records, such as a total, the units of
that table or the names of its columns, comes along when it is short.
Addresses stay in the excerpt.

A number, a version, a file or a day that your question names is looked
for, and the lines that hold it come first. A day is found in the usual
English ways to write it, your question may say `tomorrow` or `last
Friday`, and the model is told how the result writes it.

## What is remembered

The conversation keeps your line and the final reply, the way it does on
every turn. The calls and what they returned are not remembered as if
somebody had said them. They go to `tool_calls.jsonl` in the
conversation's folder: the arguments, who allowed the call, what came
back and the part of it the model read. When a later turn uses a tool too,
its prompt shows the last calls of the three turns before it and how their
results began, because a model that sees only its answers soon answers
without looking. That ends when you leave.

`"remember": [...]` in a server's entry names tools whose results do stay
in memory, the way an attached file does. The next question about the
same file or page can then be answered from memory, without another call.
When the same call is made again, what it returns takes the place of the
old text. Name only tools that read what you trust, since the text comes
back in later turns.

## Limits

One turn makes at most six calls (`--mcp-max-calls`), fewer when they fill
the window of the model, and a tool that has not answered after 60 seconds
is given up on (`--mcp-timeout`). Calls beyond that are not run, and the
screen and the model are told how many. A call too long for one reply
(`--max-new-tokens`) is not run either, not even in part.

Ctrl-C ends the turn. It asks the server to stop the tool, and so does the
time limit, after which the model answers without that tool. Many tools
finish what they have begun all the same, so look before you ask for the
same thing again.

A server that has ended takes its tools with it, and the next call or
`/mcp` says so. What a server writes while it runs goes to a log in the
folder `mcp/` of the conversation, which often says more than the reason
on the screen. saltChat closes its servers when it leaves.

`/agent`, `/offload` and `@NAME` turns use no tools.

## Which models

The model sees the tools through its own chat template, in the format it
was trained on. saltChat reads the calls of the Qwen, Llama 3.1 and
Mistral families. A model whose template has no place for tools, or
whose calls are written in another form, is told apart at the start and
answers without them.

How well it goes is a matter of size. Of 48 small tasks over three small
servers and the two memory tools below, ten of which need no tool, Qwen3
4B did 18 without tools and 46 with them. Llama 3.1 8B went from 16 to 34,
and it asks for a tool on some ordinary questions too. Ministral 8B
(2410), with the three servers alone, went from 15 to 37. Qwen3 0.6B went
from 13 to 17, which is too little to be of use.

Three or four small servers with a few tools each work best. With more
tools a small model reaches for one when nobody asked.

## Other conversations

saltChat remembers the conversation you are in. Two tools of
[SALT's own server](mcp.md) let the model look into the others:

```json
"memory": {
  "command": "salt-mcp",
  "args": ["--tools", "memory", "--device", "cpu"],
  "includeTools": ["salt_recall", "salt_remember"],
  "allow": ["salt_recall"]
}
```

"What did we decide about the offsite?" is then looked up in every
conversation kept on this machine, and "Remember that Jonas has the spare
key" is known in the next one. `salt_remember` asks first, because it
writes: a text the model has read could leave a line in every later chat.
`--device cpu` leaves the card to the chat model.

The model does not look every time. Of 24 questions about earlier
conversations Qwen3 4B answered 14 and Llama 3.1 8B 16, and neither one
any without the two tools.
