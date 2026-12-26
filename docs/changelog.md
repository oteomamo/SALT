# 📄 Changelog

What each version added. The milestone versions, the `x.y.0` headings,
match the git tags on the
[repository](https://github.com/oteomamo/SALT). The patch versions
listed under them are not tagged.

## 3.0.0 - 3.0.208

The agents release. saltChat plans a turn out over helper models, or
over personas riding its own chat model when there is one GPU or none,
grades the reply it wrote against the material it was written from,
re-targets a piece whose helper vanished, and lets a rules file decide
which turns are worth planning at all. Its memory now searches where
the question points: the attached files it is about, the time it
names, and never past a ceiling of 4096 tokens, each of those
decisions measured against handing the right material over by hand. A
scripted run drives a whole dataset through the same path, with a
fresh session per item, scoring, templating and resumption. Everything
in the 2.11 line is here unchanged. The [agents](agents.md),
[chatbot](chatbot.md) and [architecture](architecture.md) pages cover
the details, and the 2.11 section below lists each step.

- **3.0.8** Switch values are range-checked. A rules file or a model
  proposal sets a switch only to a value its flag accepts, so `null`
  for the shift margin or `true` for the key limit is refused when the
  file loads, and dropped with the reason kept when the model proposes
  it, instead of failing or erasing memory partway through a turn.
- **3.0.9** A handed-out piece selects under every memory switch. The
  pieces of a planned turn and an `/offload` now carry
  `--query-identifiers`, `--episode-gap`, `--assistant-weight` and
  `--row-coverage` the way the turn itself does, instead of selecting
  without them.
- **3.0.10** An install that skips the requirements file stays on
  releases SALT runs with. pypdf stops below 6.16, with which the PDF
  reader no longer keeps a numbered algorithm together. The MCP extra
  asks for mcp 2.0, the first release with the server class `salt-mcp`
  builds on, and stops below 2.1, which reports every refused tool call
  as a bare error.
- **3.0.13** `saltServe --vllm-bin` finds the tools of the environment
  it points at. That environment's bin directory now comes first on the
  server's PATH, so a vLLM release that builds kernels as it starts finds
  its own `ninja` instead of failing to launch. Without `--vllm-bin` the
  server's PATH is unchanged.
- **3.0.14** `saltServe` asks vLLM for prefix caching on every launch.
  Some vLLM releases leave it off for hybrid attention models such as
  Qwen3.5, which cost a served chat all of its reuse from one turn to
  the next. Ending the command with `-- --no-enable-prefix-caching`
  still turns it off.
- **3.0.16** A helper's server is trusted to hold replies to a schema
  only when it shows it. Newer vLLM releases answer a request in the
  old `guided_json` spelling and ignore the schema, so schema-bound
  agent calls went out unchecked. The probe now asks for a schema that
  allows one reply, first as `guided_json` and then as
  `structured_outputs`, and keeps the spelling whose reply comes back
  held to it.
- **3.0.17** saltChat loads the tokenizer a model was trained with.
  When the installed transformers cannot read a tokenizer saved by a
  newer release, or builds one that splits text differently from the
  model's own tokenizer.json, as transformers 5 does for some models,
  every backend falls back to that tokenizer.json. Tokenizers that
  already load faithfully are untouched.
- **3.0.18** A reply that runs out of room while still reasoning is no
  longer remembered as the answer. Some chat templates, Qwen3.5-9B's
  among them, open the reasoning block in the prompt, so a reply cut
  off before it closed had no tag at all and was stored whole. Such a
  reply now stays out of memory and the tail, and one line names the
  setting to change. Models whose template leaves the block to the
  model are unchanged.
- **3.0.19** A chat model that cannot load ends the start with one line
  naming the error instead of a traceback, and leaves no empty session
  behind. When the model's config shows why, a second line says so: a
  model type the installed transformers does not know, a checkpoint
  only the vLLM backend can run, or a vLLM release that cannot run next
  to the installed transformers. `/model` keeps working after a switch
  where neither model loads.
- **3.0.20** `--add` and `/add` read the model's own `config.json`
  before the download and warn when this environment cannot load that
  model, then register it anyway, so a multi-gigabyte download no longer
  ends in a model that fails only at its first start.
- **3.0.21** `eval.py --backend vllm` starts on a cold vLLM model cache
  when numpy is built on Intel MKL, as in the Anaconda defaults channel.
  vLLM's model check runs in a child process that aborted on an MKL
  threading clash there, so the first evaluation of a model on a fresh
  machine failed. A value the user sets for `MKL_THREADING_LAYER` still
  wins.
- **3.0.22** Replies on the HF backend stop at the chat's end-of-turn
  token. A model whose generation settings name only its end-of-text
  token, Qwen3.5 among them, ran past the end of its turn and left a
  trailing newline on every reply. Models whose settings already name
  that token are unchanged.
- **3.0.23** The HF backend names the weights' precision the way the
  installed transformers expects, so transformers 4.56 and later no
  longer print a deprecation notice on every model load.
- **3.0.24** `salt-mcp` keeps request log lines from the Hugging Face
  client off its stderr. Newer `huggingface_hub` releases log every file
  check at startup, which buried the server's own messages. Warnings
  still show.
- **3.0.25** The vLLM backends show a reply the way the model wrote it.
  When saltChat's tokenizer loader has to replace the tokenizer the
  installed transformers builds, the in-process engine and `saltServe`
  now get the corrected one too, so a model such as
  DeepSeek-R1-Distill-Llama-8B no longer answers with `Ġ` in place of
  every space under transformers 5. Models whose tokenizer loads
  faithfully start with the same engine settings as before.
- **3.0.26** SALT installs next to transformers 4.55.2 through 5.5, so
  an environment can load model families newer than the 4.55 line, such
  as Qwen3.5, on the HF backend. The vLLM extra keeps vLLM 0.11.0 on
  transformers 4.55.2, since that vLLM release cannot run with
  transformers 5.
- **3.0.27** The supported stack moves to vLLM 0.19.1, torch 2.10 and
  transformers 5.5.3, which load model families such as Qwen3.5 on every
  backend. It needs CUDA 12.8 and an NVIDIA driver 570 or newer, and it
  still runs on Volta cards. The vLLM backend now installs through the
  package's extra, `pip install -e ".[vllm]"`. The published results
  page names the previous stack, which produced its numbers.
- **3.0.29** The note about a reply that ended inside its reasoning also
  prints when the model opened the reasoning block itself, as the Qwen3
  family does, instead of the answer vanishing without a word. It
  suggests turning thinking off only when the model's template has that
  switch.
- **3.0.33** `salt-mcp` finishes writing its conversations when a
  Ctrl-C or kill arrives while it is already writing them on the way
  out, as a client that waits a moment and then sends one can do,
  instead of stopping partway through. A second one still stops the
  server at once.
- **3.0.35 - 3.0.37** `--gate auto` lets a turn skip the memory search.
  The chat model is asked once, with the request alone, whether the
  turn needs the memory of earlier conversations, and a Yes at a
  probability of 0.999 or more skips the search for that turn. Off by
  default, served backend only, `/gate` sets it per session and
  `/stats` counts the decisions.
- **3.0.41** A script in the results folder reproduces the legacy
  selector's LongBench table for Llama or Ministral, one model per run,
  and the folder's page shows the table. `eval.py --tokenizer-mode`
  picks the tokenizer the vLLM backend loads. Newer vLLM loads Ministral
  with Mistral's own tokenizer, which reads the chat template's markers
  as plain text and leaves many answers empty, and `hf` keeps it on its
  Hugging Face tokenizer. The default `auto` leaves the backend as it
  was.
- **3.0.43 - 3.0.44** A memory floor. `--memory-floor auto` makes a
  turn read at least 400 words of memory, or all of it while the
  session holds less. The block is a fifth of what is remembered, and a
  fifth of a young session was a few lines. The default `off` sizes the
  block as before.
- **3.0.45** A memory read over MCP has a ceiling. `session_memory`
  stops at the 4096 tokens a chat turn stops at, counted as 2560 words,
  where it returned a fifth of the conversation however long that was.
  `salt-mcp --memory-cap` moves the ceiling or turns it off, and the
  reply says when a block was cut to it.
- **3.0.46 - 3.0.48** A memory hold. `--memory-hold auto` reads at most
  400 words on a turn the session's memory holds nothing for, such as a
  standalone request in the middle of a long conversation, where the
  block was a fifth of everything remembered whatever the question. It
  acts on a memory of 5000 words or more and never on a turn about the
  memory itself. The default `off` reads the full block as before.
- **3.0.49** The floor and the hold are switches a turn decides. A
  switch rule or the model policy sets `memory_floor` or `memory_hold`
  for the turns it applies to, held to a whole number of words above
  zero. The pieces of a planned turn and an `/offload` select under
  the same two numbers, where they selected without them.
- **3.0.58** Attaching a document needs far less GPU memory. The
  sentence encoder kept the attention maps of all its layers on every
  call, though only the keyword pass reads them, so one attached file
  could take 3.8 GB of a card a `saltServe` server had already filled.
  The same file now takes 0.8 GB, and what is selected does not change.
- **3.0.59** `salt --output` keeps the compressed text whatever the file
  is called. Under a name that did not end in `.jsonl` the run's
  statistics replaced the text. They now always go beside it, to
  `result_metadata.jsonl` for `--output result.json`.
- **3.0.60** Conversations and attached files are remembered in Russian,
  Greek, Arabic, Korean and other alphabets that put spaces between
  words. The check for repeated sentences read only the letters a to z,
  so a message in one of them kept its first sentence and lost nearly
  everything after it.
- **3.0.61** A short attached file is read. The memory block is a fifth
  of what is searched, which for a file of three lines is less than one
  line, so a small file attached on its own was never quoted. Beside a
  longer file one of one or two sentences was not even searched. Every
  turn now has room for the line of the files that is closest to the
  question, and a file too short to be compared with the others is
  searched on every turn, as `/stats` shows.
- **3.0.62** Short lines are remembered. A line under 30 characters or
  five words, such as "Door code: 4471", was dropped from an attached
  file, from a saved reply and from what `salt --doc` writes. The lines
  of a list with bullets, numbers or labels are now kept one by one, and
  in a reply a few list items share one entry. A value stays with its
  heading or label, an entry with its date and an address with its name,
  and a line said twice is kept in both places. Text in Chinese,
  Japanese or Thai, which puts no spaces between words, was dropped the
  same way and is kept too.
- **3.0.63** A question that says `today`, `on Friday` or `this month`
  also reaches what was said before. Such a question searched only the
  conversation rows filed inside that time, so `When does my flight
  leave on Friday?` never saw a booking mentioned weeks earlier. When
  the question's own words are found better outside that time than
  inside it, or that time holds only a few rows, the closest rows from
  outside now stay in, up to twenty of them and as many as there is room
  for. A request for a summary of a time, a question about nothing but a
  time gone by, and a window pinned with `/when` still get that time
  alone.
- **3.0.64** Times are read the way they are said. `Since May` searched
  May alone and `until last week` that week alone, and both now leave
  the other end open. `Before 2023` ends with 2022, and `before the end
  of May` is about May. `The last week of August` is about August and
  not about the week before the question, `in the last week` runs up to
  now, and a date written with its year is read before a `last Friday`
  beside it.
- **3.0.65** Several programs can have one conversation open. With
  `saltChat` and `salt-mcp` on the same conversation, or two servers,
  every save erased what the other one had added. A conversation is now
  read again before it is used when another program has saved it, a save
  puts its new turns after the ones already on disk, and `saltChat` says
  how many sentences came in. Two chats started in the same second get
  names of their own. Restart servers and chats that ran before the
  update, an older version still saves over the others.
- **3.0.66** `salt-mcp` keeps a short message such as "Door code: 4471",
  which it reported as added and then dropped. `new_sentences` counts
  what the call's own messages stored. A message that fails to store is
  named once in the `warnings` of a reply and can be sent again, where a
  second try used to count as a repeat. Two conversations that stored at
  the same moment could lose a message, and now take turns. A read of a
  short conversation has room for at least the sentence closest to the
  query.
- **3.0.67** `salt_compress` keeps what a text says between `<` and `>`,
  its short lines, its table rows and its sentences in any alphabet,
  which it dropped before it selected anything. A web page still loses
  its tags, and a text too short for its budget comes back as at least
  one whole sentence rather than as nothing. A text that names a control
  token such as `<|endoftext|>` no longer stops it or `salt` with an
  error.
- **3.0.68** `salt_delegate` reaches its helper. Every call had ended in
  a status of `error` before the helper was asked, because the server
  runs a tool on a thread of its own and the helper's handle refused
  that thread. A task also takes along at least the sentence closest to
  it, where a short conversation sent nothing.
- **3.0.69** A question with a long text beside it finds what you said
  before. One vector stood for the whole message, so an article or a log
  drowned the question, and a fact asked for in other words was not
  found. With 40 words or more beside it, the question at the start or
  the end of a message now counts twice as much as the whole. A date in
  such a text no longer limits the turn to that day.
- **3.0.70** A text of several lines pasted into `saltChat` is one
  message, also when it is pasted while an answer is being written.
  Every line of it used to be sent as a question of its own, with its
  tabs gone, and a line that began with `/exit` ended the session.
  Commands and attachments on the first lines of a paste still run one
  by one. A message can now start with a file path, and `/clear the
  cache first` is a message and no longer clears the conversation.
- **3.0.71** Ctrl-C stops a reply and no longer the worker servers
  `saltChat` started, which every Ctrl-C at the prompt used to end. A
  server that died and was started again is called at its new address,
  where the session kept calling the old one. Closing the terminal or a
  plain `kill` saves the conversation and stops the servers, which a
  `kill` used to leave on the card, and Ctrl-C during `/worker start`
  stops the server it was waiting for.
- **3.0.72** The quick start runs in every install the README offers.
  `scripts/run_datasets.sh` stopped at once without conda, asked for a
  GPU that was not there, and compressed all the data before it said
  that vLLM was missing. It now runs in the conda environment `salt` or
  in your active venv, compresses on the CPU without a GPU, and scores
  with the Hugging Face backend without vLLM.
- **3.0.73** `saltChat` starts on a machine without a GPU. It asked for
  a card in any case and ended in a traceback unless `--device cpu` was
  given. It now runs on the CPU there and says so in one line. A card
  named with `--gpu` or `--device` is still the one it uses.
- **3.0.75** A planned turn sees the last messages. `/agent` planned and
  wrote its reply from the memory block alone, so "shorten your last
  answer", or a name given one message earlier, had nothing to go on.
  The plan, the follow-up, the write-up and the checker now read the
  latest messages and the files attached with `attach@` too, cut to what
  fits the model that answers. A file that does not fit is named on the
  screen.
- **3.0.76** A small model no longer opens its reply with a memory block
  of its own. The guide in the system prompt quoted the headers of the
  block, and Llama 3.1 8B began most new chats by writing such a block,
  with made-up sentences under it. The guide now says in words what a
  header means, and that only SALT writes one. It also tells the model
  to answer from what it knows when the memory has nothing to do with
  the question.
- **3.0.77** A reply that stops at its token limit says so, and
  `--max-new-tokens` sets the limit for a session. Every reply ended at
  512 tokens before, without a word about it.
- **3.0.78** A line that stands in two attached files is remembered for
  both. The second of two contracts made from one template kept only the
  lines that differ, and a question about the rest of it found nothing.
- **3.0.79** A statement said again counts as said now. After "we ship
  on Monday", "on Thursday" and "on Monday" again, memory ended on
  Thursday. What you say is kept also when a reply said it first.
- **3.0.80** With `--stable-coverage-keys` a summary widens the themes
  for its own turn only.
- **3.0.81** The last line of a session counts the sentences that did
  not reach the disk, and `/clear` says how many files it could not
  remove and where they are.
- **3.0.82** `--dedup-cos` no longer takes a correction for a repeat.
  Another number, day or name, or a no for a yes, keeps the sentence.
- **3.0.83** Opening a conversation folder runs nothing that somebody
  put in it. Its files can hold text and numbers only, and a link in the
  folder is refused.
- **3.0.84** New conversations can be read by your account alone.
  Folders that are already there keep their rights, and `chmod 700
  salt/chat/sessions` closes them.
- **3.0.85** A conversation with a lost, empty or damaged file opens
  again. Only a damaged text file is refused, in one line that names it.
- **3.0.86** `salt-mcp` keeps every message it answered for. A client
  that ended the server a few seconds later, as many do, lost the
  message before.
- **3.0.87** Every argument of the `salt-mcp` tools says what it takes.
  Null and `content` are understood, and a name that a tool does not
  have comes back in `warnings`.
- **3.0.88** `salt-mcp` checks the size of a file before it reads it,
  takes a path inside its `--doc-root`, and keeps the name of a source
  to one line. A `~` in `--sessions-dir` is your home folder now. It
  made a folder named `~` before, and conversations in one have to be
  moved by hand.
- **3.0.89** `saltChat` prints replies without the control codes a
  terminal obeys, which could clear the screen or fill the clipboard.
- **3.0.90** When a conversation cannot be saved, `salt-mcp` says why in
  every reply about it, keeps what was said and goes on with the others.
- **3.0.92** The encoder takes four threads on a CPU, and `salt-mcp`
  gives back the memory a long text needed. On a machine that other
  programs keep busy, storing a message took 2 seconds instead of 0.05.
  `OMP_NUM_THREADS` sets another number.
- **3.0.93** `salt-mcp` shows its tools in less than a second instead of
  four, and holds about 70 MB until the first call that needs the
  encoder.
- **3.0.94** Once the encoder is on this machine, SALT starts without
  asking the network about it. On a network that lets nothing through,
  every start ended in an error after minutes.
- **3.0.96** `salt_recall` is a new tool of `salt-mcp`. One question
  searches every conversation on disk and comes back with the lines that
  answer it, their day and their conversation.
- **3.0.97** `salt_remember` keeps a note for every later chat and takes
  the place of the line it corrects. `salt_forget` hides a line wherever
  it was said.
- **3.0.98** `salt-mcp` tells the model of a client when to look
  something up and when to save it. `--tools memory` offers the four
  tools a chat needs. Without the flag a client gets all of them, as
  before.
- **3.0.99** `salt_compress` takes the path of a file, with a question
  or without one. The file stays ready, so the next question about it
  takes a fraction of a second.
- **3.0.100** `salt-mcp` loads its encoder on the CPU when the card has
  no room for it.
- **3.0.101** `session_memory` returns a short conversation whole. A
  read has room for at least 400 words unless `budget_pct` says
  otherwise.
- **3.0.102** `salt-mcp` stops working on a call when its client gives
  up on it. The next call waited behind it before, for a minute with a
  long file.
- **3.0.103** Every message of a chat can be saved. A model saves what
  looks important to it and misses a lot, so Claude Code and Codex can
  now send each message to `salt-mcp` on their own, with two hooks that
  the MCP page gives. `session_add_turn` has a new `hook` argument for
  them.
- **3.0.106** `salt` runs on the CPU where there is no GPU and says so,
  instead of ending in an error. A device you name that the machine does
  not have is refused in a sentence.
- **3.0.107** `salt --doc` keeps every sentence of a document in any
  alphabet, and sentences in brackets or with a long link.
- **3.0.108** `salt --data` says at the end how many sentences and words
  its cleaning left out, and which records came out empty and why. The
  new `--whole-text` reads a record the way `--doc` reads a file. Use it
  for notes, lists, chat logs, tables and text in other languages.
- **3.0.109** A text that mentions a "Paragraph" many times, such as a
  court filing, is compressed for its question again. Only lines
  numbered `Paragraph 12:` are taken for a list of examples.
- **3.0.110** One bad record no longer costs a whole `salt --data` run:
  it is named with its line, the others are written and the exit status
  is 1. A run that is stopped leaves its finished records in
  `<output>.partial`.
- **3.0.111** `eval.py` saves the scores of a task as soon as it has
  them and keeps those of different models apart. A task that fails no
  longer costs the others, and `--skip-existing` scores only what a
  model has no scores of yet.
- **3.0.112** Records that name no dataset are `custom`, and `eval.py`
  asks them their own question instead of a summary of a government
  report. Unknown dataset names are refused. A model whose answers came
  back empty is reported, where it only scored 0.
- **3.0.113** A QuALITY or LooGLE download that broke off is fetched
  again instead of ending in a JSON error, and `--force` fetches the
  source again too.
- **3.0.114** `--token-budget-pct 20` means 20 percent, as in
  `saltChat`, and a number that cannot be a share is refused.
  `--max-samples` no longer reads the whole file.
- **3.0.115** `salt --doc FILE` without `--output` prints the compressed
  text itself, ready to paste into another chatbot, with a sentence,
  heading or list item on each line.
- **3.0.116** A sentence with a very long list is cut between two items,
  so a small budget keeps what the list is about and some of its items.
  This holds for `salt --doc`, `--whole-text` and `salt_compress`.
- **3.0.118** The four packages that only the scoring script needs come
  with `pip install -e ".[eval]"` or the requirements file now. A plain
  install no longer brings two of them that are under the GPL.
- **3.0.123** A file with a long row of values and no spaces between
  them, such as a sensor log, no longer makes `/doc`, `salt@`, `salt
  --doc` or the MCP server hang. Large text files without blank lines
  and long Markdown tables are read in under a second where they took a
  minute or more.
- **3.0.124** A damaged PDF no longer makes `/doc`, `salt@`, `attach@`,
  `salt --doc` or the MCP server hang. A page that cannot be read or
  takes more than 30 seconds of work is left out and a note says how
  many are missing, and a file gets 5 minutes in all. A PDF whose font
  names half a character can be attached too.
- **3.0.125** pypdf moves from 6.14.2 to 6.21.4, which is no longer held
  up by many crafted PDFs. Install the requirements again to get it.
- **3.0.126** An answer that is only a number, a date, an amount or a
  phone number is remembered now, and so is a sentence that reads like a
  cross reference, such as "For more information call Mr Abels on 0151
  998877".
- **3.0.127** `salt@`, `/doc`, `attach@`, `--doc`, `salt --doc` and the
  MCP server take web pages (`.html`) and read them without tags,
  scripts and comments.
- **3.0.128** Attached text and Markdown files are read as text. Rules
  written for papers no longer drop what stands below "References" in a
  CV or a line such as "15 end users", and one very long message no
  longer runs a chat export together.
- **3.0.129** Text files that are not saved as UTF-8 are read right:
  UTF-16 as Windows Notepad writes it, old web pages in the charset they
  name, and other files as Western European text with a note. A file
  without any text is refused in a clear sentence.
- **3.0.130** `/doc`, `salt@` and `attach@` take a path in quotes, with
  backslashes before its spaces, or with two spaces in a row.
- **3.0.131** A line says how many sentences are being indexed while a
  longer file is attached.
- **3.0.132, 3.0.206** Attach a changed file again and its new text takes
  the place of the old one. A line says how many sentences came, went and
  stayed. Two files of the same name from different folders stay apart,
  and a sentence that stands in two files is remembered for both. In a
  conversation of an earlier version a file is known by its text, and what
  else was stored under its name is called `earlier/` and the name.
- **3.0.133** A file whose name holds bytes that are not UTF-8, as older
  systems leave them, no longer breaks the `salt@` list and can be
  attached. Such a byte is shown as a question mark.
- **3.0.134** `--add` downloads the weights of a model in one form, so a
  repository that holds them two or three times no longer fills the
  disk, and it refuses a model whose weights did not arrive whole. The
  command shown for missing weights repairs that entry and keeps the
  settings you edited. A weights folder you put in place yourself is
  never deleted.
- **3.0.135** `saltChat --add /path/to/folder` registers a model that is
  already on this machine, without a copy or a network.
- **3.0.136** `saltChat --remove NAME` takes a model off the list. It
  deletes the entry only and says where the weights stay.
- **3.0.137** Models whose chat format has no system role, such as Gemma
  2, are talked to in their own format again. A model without a chat
  template is named when it loads, and its reply ends where it starts to
  write the next speaker itself.
- **3.0.139** Generation settings in a model entry that saltChat does
  not use are named in one line when the model loads.
- **3.0.140** Replies of Llama 3.1 on the default backend keep the
  spaces the model wrote, so a command such as `pip install -e .` can be
  copied as shown.
- **3.0.141** On `--backend vllm` Ctrl-C stops the reply and no longer
  the model. It also ends a load that is still going, `/model` with the
  active name loads an engine that stopped, and `/exit` leaves without a
  crash report.
- **3.0.142** Python code that a model brings along no longer runs on
  its own. A model that cannot do without it is refused with a sentence
  that names the new `--trust-remote-code`, in `saltChat` and in
  `eval.py`.
- **3.0.143** When `/model` cannot load a model because the card is too
  small, the one you had comes back.
- **3.0.144** When a model's context window is too long for the card,
  `saltChat --backend vllm` and `saltServe` name a `--max-model-len`
  that should fit. A card that something else has filled is named too.
- **3.0.145** `saltServe` no longer lets every website open in a browser
  use the server. Pass `-- --allowed-origins` with the address of a web
  interface to let it in.
- **3.0.146** `saltServe` says when its port is taken. A `--gpu` the
  machine does not have, a server that went away and a `--max-model-len`
  that is ignored each get a plain sentence, and `--server-url` also
  takes an address without `http://` or with `/v1` at its end.
- **3.0.147** In a scripted run whose items carry timestamps, how long
  ago something was said is now counted from the turn's own time instead
  of the day the run is made.
- **3.0.148** A question about two times, such as 'between May and July'
  or 'from Monday to Wednesday', now searches the whole span between
  them. 'This morning', 'last night' and 'last weekend' are read as
  times too, and 'bring me up to date on last week' is taken as a
  request for a summary.
- **3.0.149** A time pinned with `/when` is read again on every turn, so
  `/when today` no longer keeps pointing at the day it was typed on. A
  time no calendar reaches is refused instead of ending the command with
  an error. A year or a month alone, as in `/when 2024`, is taken too.
- **3.0.150** /stats counts only the sentences of the recent messages as
  left out for being on screen, not those of other days a time window
  held out. A new conversation or chat model no longer starts with the
  old one's measure of tokens per word.
- **3.0.151** A summary of today, or a time you pinned with /when, no
  longer brings in older days while everything from that time is still
  among the recent messages.
- **3.0.152** The memory a turn reads now opens with today's date and,
  when only one time was searched, says which. Messages from another day
  are labeled with the date they were said instead of how many days ago.
  A scripted item whose timestamp is no date, such as one in
  milliseconds, is refused when the file is read.
- **3.0.153** While the recent messages still hold the whole
  conversation, through your first nine messages, a turn no longer
  repeats them in a memory block. With files attached the block comes
  from the files alone, and --no-tail-exclude brings the old block back.
  A question that names a day, a week or a month is told today's date
  all the same.
- **3.0.154** Ctrl-C and the time limit of a planned turn now work while
  a helper is silent, and `--agent-max-wall` also ends a piece that runs
  by itself. The prompt is back within about a second instead of after
  up to five minutes. An answer nobody capped may use a quarter of the
  model's window instead of half.
- **3.0.155** When the planning model breaks its plan twice, the chat
  model now answers the turn the ordinary way. Before, the broken JSON
  was shown and remembered as the reply.
- **3.0.156** An answer that mentions a `<think>` tag, in a sentence or
  in a code block, is now remembered whole.
- **3.0.157** A reply that runs out of room inside its reasoning is no
  longer taken for an answer when the model's chat template opens the
  `<think>` block. A helper's is reported as failed, and a planned turn
  that ends that way is not remembered and says which setting gives it
  more room.
- **3.0.158** The reasoning of Gemma 4, gpt-oss and Mistral's reasoning
  models is now shown between `<think>` tags and kept out of the
  conversation, like that of any other model.
- **3.0.159** A loaded checker now says its verdict on lines of its own
  under the reply, with `--agent` as well as after `/agent`, and
  `/stats` counts the verdicts. Models that can switch their reasoning
  off are asked to while they check, so they get as far as a verdict.
- **3.0.160** A planned turn now keeps to the session's settings: a
  piece that is run again on another worker counts in
  `--agent-max-delegations` and is in the history,
  `--offload-budget-pct` applies to planned pieces, and the planning
  model is told how many pieces it may ask for. Turns of a session whose
  only helpers are personas can be routed to planning.
- **3.0.161** The line under a turn planned with `--agent` now also says
  how many pieces came back without an answer. Long answers are cut to
  what the write-up has room for, with a note, so its instructions are
  no longer lost. For route rules, `turns_since_round` counts turns, and
  `last_round_answered` is empty after a turn the planner answered by
  itself.
- **3.0.162** `--roster auto` counts a model's weights once when its
  repository ships them twice, as Mistral models do, so those models are
  fitted instead of refused. Each candidate's tokenizer is also read
  only once, so the fit is quicker.
- **3.0.163** A line that starts with `@NAME` now sends the worker's own
  `think` setting, as `/offload` and planned pieces do, so a worker told
  not to reason answers instead of spending its reply on reasoning.
- **3.0.164** The persona names that TAB offers, such as `@explainer`,
  `@coder` and `@chat`, now work when typed, with or without a roster.
  They answer a turn or take an `/offload` task, and `/worker` says
  whose weights they run on. An entry of a roster can no longer be called
  `chat` next to `--personas`.
- **3.0.165** In a planned turn, a piece given to a worker that was
  never started or never answered is re-run on another worker instead of
  being lost. When the model a roster names to plan the turns stops, the
  session's own model takes over in the same turn and says so.
- **3.0.166** When a worker's server fails to start, the reason from its
  log comes first, for example that the card has no memory left, and the
  end of the log follows once.
- **3.0.167** A worker's server that a killed session left running can
  be used again with `/worker probe NAME` and stopped with `/worker stop
  NAME`, as the message about it says. A server that another running
  saltChat or another account started can be used but not stopped.
- **3.0.168** The examples on the agents page work when copied: the
  persona loads, the commands name a model, and the demo says what it
  needs.
- **3.0.169** `/offload` prints the reply as it arrives. `/new` no
  longer keeps the last delegated task, and `/clear` leaves the record
  and log of a worker that is still running. `--offload-budget-pct 30`
  is read as 30 percent, negative limits are refused, `--switch-rules`,
  `--route-rules` and `--workers-autostart` say which flag they need,
  and a roster, persona or rules file saved with a byte order mark is
  read.
- **3.0.170** A scripted run of separate items waits until each session
  is stored before it starts the next one, so a saved session never
  lacks its reply.
- **3.0.171** Ctrl-C now ends a scripted run. An item it cut, or whose
  reply ended inside its reasoning, came back empty or went to a worker
  that failed, says why in its row, is counted apart from the wrong
  answers and runs again with `--turns-resume`. A row also says when its
  reply was cut short.
- **3.0.172** Every item of an independent scripted run gets a session
  that did not exist before, so a file run twice under one session id no
  longer shows the model its earlier answers. `--turns-resume` goes on
  in the session the output file names, and every row names its session.
- **3.0.173** `--doc` now reaches every item of an independent scripted
  run. A run that is missing an answer or a document ends with a line
  that counts them and exit status 1, and a missing file is named before
  the model loads.
- **3.0.174** Typing a `--turns` command a second time no longer empties
  the answers of the first run. The launch stops before the model loads
  and names `--turns-resume` and another file as the ways on, and it
  creates a missing output folder.
- **3.0.175** Scoring of a scripted run goes by what an answer settles
  on. After `Answer:`, "the answer is" or `\boxed{}` only what follows
  counts, so naming the right letter in passing no longer makes a wrong
  choice right. A reference `A` can now match, and -5 is no longer 5.
- **3.0.176** The kv ledger counts what a reasoning model wrote before
  its answer as `reasoning_tokens` next to the usage keys, which stay as
  they were, and `/stats` shows it.
- **3.0.177** Ctrl-C at the prompt no longer ends the chat. It drops the
  line you were typing, and a second one at an empty prompt, Ctrl-D or
  `/exit` leaves. A line that is not text in the terminal's encoding is
  refused instead of ending the chat.
- **3.0.178** A scripted run with reference answers prints its score
  without `--turns-out` too, and a `--turns` file with a byte order mark
  is read. `/scope` takes a file name with spaces, `/new` names the
  files that session sends whole, and `--tail`, `--scope-margin` and
  `--offload-timeout` refuse a value that makes no sense. A line that a
  crash cut in the ledger or in the output file no longer takes the next
  one with it.
- **3.0.179** A sentence with a short form such as p.m., St. or J. Smith
  is remembered in one piece. It was cut after the full stop before, and
  a question could bring back one half without the other.
- **3.0.181** A message whose reply was stopped before its first word,
  or ended inside its reasoning, stays among the recent messages, so a
  follow-up such as 'answer that in one sentence' is understood.
- **3.0.182, 3.0.190** A memory block stays within its limit, 4096
  tokens or the room a small window has, with its labels counted. In a
  chat of short messages the labels take more room than the words, so a
  block took more than twice as much of the prompt, and in a window of
  4,096 tokens the model read a prompt without its beginning.
- **3.0.183, 3.0.189** The question now weighs sixteen times as much as
  all the themes of a conversation together when the memory of a turn is
  selected, in `session_memory` of `salt-mcp` too. Much of a block went
  to the main themes before, whatever was asked. `--query-mass` sets
  another weight, and `off` brings the even split back.
- **3.0.184** `salt` refuses to write its output over the file it reads.
- **3.0.185** Two chats that start one new conversation with the same
  `--doc` no longer say that another program wiped it.
- **3.0.186** The links in a conversation or a text file are remembered
  as they were sent, up to 200 characters. A message with little more
  than a link was not stored before, and in a longer one the address
  became `<url>`.
- **3.0.187** `/offload` and planned pieces hand over at least 400 words
  of the conversation, or all of a shorter one. In a young chat a helper
  got nothing before.
- **3.0.188** `scripts/run_datasets.sh` takes the first card that
  `CUDA_VISIBLE_DEVICES` allows. `GPU=1` in front of the command still
  picks one by hand.
- **3.0.193, 3.0.196, 3.0.197, 3.0.199, 3.0.203, 3.0.205**
  `saltChat --mcp FILE` gives the chat model the tools of MCP servers,
  from the same JSON file that other clients read. A tool runs after your
  yes, or without a question when the file's `allow` list names it. A long
  result is read as an excerpt chosen for your question, and the whole of
  it stays on disk. Before each turn the model is asked which tool could
  help, and `--mcp-pick` changes who picks. The results of the tools that
  a server's `remember` list names stay in memory like an attached file. A
  server that runs already is named by its `url`, and saltChat asks no
  other one. An odd description of a tool ends neither the start nor a
  turn.
- **3.0.194** JSON given to `salt_compress` or returned by a tool of the
  chat is read record by record, so a value that is picked keeps its
  name, and each part of a long record says which one it is from.
- **3.0.198** A file or a paste that holds the words a chat format uses
  between messages can no longer open a message of its own.
- **3.0.200, 3.0.201, 3.0.204** `salt_compress` and the excerpts of a
  chat's tool results give the lines that hold a number, a version, a
  file or a day of the question first. A day is found in the usual
  English ways to write it, and the question may say `tomorrow`, `last
  Friday` or `9999-12-31`. The names of a table's columns come along with
  the rows that are picked from it.

## 2.11.0 - 2.11.123

The MCP milestone. SALT is a working memory layer for any MCP client:
`salt-mcp` serves compression, conversations and delegation over the
Model Context Protocol, and behind it saltChat can plan a turn with a
reasoning model, fan the pieces out to helper models in parallel, and
remember what a helper answered under that helper's own name. Every
agent behavior ships off by default and is bounded and recorded when
switched on. The [MCP server](mcp.md) and [agents](agents.md) pages
cover the tools, the roster and the limits.

- **2.11.1 - 2.11.3** `orphan_share`. The conversation snapshot reports
  orphaned suppression as a share of the whole coverage table beside
  the raw mass, so a rule about stale coverage means the same thing in
  a short conversation and a long one, and the sample rules file's
  orphan example now reads that share.
- **2.11.5 - 2.11.6** `--doc-root`. The MCP server can be started with
  one folder it reads documents from, and `salt_ingest_document` refuses
  a path outside it. Off by default, so a server started as before still
  reads any file it can. Worth setting when the client driving the
  server is a model rather than a person.
- **2.11.8** `--agent-rounds` is checked at launch. A number of rounds
  no turn can run is refused before the model loads, rather than ending
  the first planned turn that reaches it.
- **2.11.9** `--agent` reaches a scripted run. A plain line of a
  `--turns` file is planned out over the roster's helpers the way a
  typed line is, and its `--turns-out` row says whether that turn went
  through a round or was answered plainly because no worker was ready.
- **2.11.10** A turn's memory decision reaches the pieces it hands
  out. Under `--switch-agent`, the subtasks of a planned turn select
  their context the way that turn selected its own, instead of under
  the settings the session was launched with. A delegation that
  belongs to no turn is unchanged.
- **2.11.11** A planning call gets room to reason. A model that thinks
  out loud used to plan under a chat reply's length, spend it on the
  working and be cut off before the answer, which reached the round as
  a reply that was not a plan at all. The allowance is bounded by a
  quarter of the model's window, and a roster entry that names its own
  reply length still keeps it.
- **2.11.12** A round's record says what writing it up cost, or says
  nothing. The figure used to be read off the session's own model
  whatever had happened, so it was empty on every round that worked
  and filled in only on the ones that gave up on their helpers and
  answered directly.
- **2.11.13** `--log-signals`. A session can write down the numbers it
  reports about itself, one line per turn in `signals.jsonl`, which is
  the same closed set a memory decision is allowed to read. Off by
  default. Worth turning on for a session or two before trusting a
  rule whose threshold you have not watched fire.
- **2.11.14** Chat template settings can be set. A few models expose a
  choice through their chat template rather than through sampling, and
  `chat_template_kwargs` now reaches the template on every backend. It
  is rendered locally, so it never reaches the server as a request
  field, and setting nothing renders the prompt it always did.
- **2.11.16** A roster entry can ask a model to reason, or not to, with
  `"think": true` or `"think": false`. Leaving the key out is the
  default and sends no thinking setting at all. The key is a request
  rather than a promise: a model whose template has no such setting is
  unaffected, and one that always reasons keeps reasoning.
- **2.11.18** `--agent-think`. A round is three kinds of call, and this
  says which of them should reason out loud on the models that offer the
  choice. `plan` asks for reasoning where the turn is decided and for
  none where its time goes, `on` and `off` ask for all three or none,
  and the default asks for nothing. A roster entry's own `think` setting
  still wins.
- **2.11.19** A model that never stops reasoning ends its own call. One
  that has spent three quarters of its reply length on the working
  without answering is given up on there, keeping what arrived and
  leaving the worker usable, rather than generating to its cap and
  reaching the round as a reply that was never an answer.
- **2.11.20** The session's own model can be held to the plan's shape.
  Under `--backend vllm-serve` the chat model is reached over HTTP like
  any helper, so its server is asked once whether it will hold a model
  to a schema and is handed one when it will, which is the difference
  between a plan that parses first time and one that needs a repair. A
  model loaded in the session itself is unchanged: it has no request
  body for a schema to ride on and is shown the worked example.
- **2.11.21 - 2.11.25** `--route-agent`. Under `--agent` every line was
  planned out over the helpers, so a turn that said thanks cost the
  same three model calls a turn that needed the work did. A rules file
  can now decide, turn by turn, whether to plan at all and what the
  plan may spend, written in the same language the switch rules are
  over a wider set of signals: the conversation, the ask, who is ready
  to help, and what the last round did. A decision may only spend less
  than the flags already allow. `/stats` prints how often each rule
  actually fired beside what its author expected, since a threshold
  that never fires is the way a decision layer quietly does nothing.
  Off by default, and every rule in the shipped sample is an example.
- **2.11.27** `/stats` counts a switch rule over the whole session, not
  only the last turn. Every rule is listed with how many of the turns it
  was asked about it fired on and the note its author left, so a rule
  that never fires and one that fires on nearly every turn are both
  visible after one conversation.
- **2.11.29** Room to reason. A helper that writes its working before
  its answer used to plan under a chat reply's length and spend all of
  it on the working, so the round got a reply that was never an answer.
  A roster call that names no length is now sized from the window its
  endpoint actually serves, and an entry that asks for the working with
  a reply shorter than 2048 is refused when the roster loads, with the
  fix in the message.
- **2.11.30** The write-up reads the turn's memory. The model that
  writes a planned turn's reply was sent the helpers' pieces alone, so
  it answered without the memory the plan itself was shown. That block
  now travels with the write-up, cut to whole sections when the pieces
  leave less room than it needs.
- **2.11.31** A planned turn records what its own calls cost. The trace
  line said what every piece cost and nothing about the plan, the
  follow-up and the write-up, and its write-up field was filled in only
  on turns that gave up and answered directly. Both now land on that
  line as `planning` and `synthesis`.
- **2.11.32** A route rule that would freeze does not load. A rule that
  reads what routing itself decides, without saying how stale a number
  it will act on, fires once and then answers every later turn from that
  one reading, because the number only moves when a round runs. Such a
  rule is refused when the file loads, naming the signals and the fix.
- **2.11.33** `--route-policy model`. The question of whether a turn is
  worth planning can go to the model instead of a rules file, which is
  what a session with no rules to give needed. It is shown the
  conversation as numbers, what the session allows and who is ready, and
  what it asks for is clamped against the same flags a rule is. Off by
  default and experimental.
- **2.11.34** `--route-agent` without `--agent` prints the recipe. Such
  a session built the policy, read the rules file and routed nothing,
  saying so nowhere. It now says what the whole recipe is and carries on
  with routing off, rather than refusing to start.
- **2.11.35 - 2.11.36** `--roster auto`. A roster can be fitted instead
  of written: SALT reads the models you have registered and the memory
  free on each card, sizes a helper for each job it knows about, and
  writes the file to the session folder. A share covers weights, KV
  cache and a flat reserve with room on top, because a share sized to
  exactly what a model needs is one vLLM refuses to start on. Each
  fitted helper is described in words the other one does not use, since
  a planner shown two identical descriptions has no reason to send one
  piece here and the other there. When two helpers do not fit it prints
  the roster it would have written, with the arithmetic for each entry
  that missed, and writes nothing. Fitting starts nothing on its own.
- **2.11.44 - 2.11.46** EMNLP 2026. SALT: Salience-Aware Lexical Trie
  for Long-Context Compression is accepted to the 2026 Conference on
  Empirical Methods in Natural Language Processing as a Main Conference
  paper, held in Budapest. The new [Paper](paper.md) page carries the
  abstract, the entry to cite, and how the selector the paper describes
  relates to the coverage selector releases default to today.
- **2.11.54 - 2.11.55** `--query-identifiers`. New off by default
  switch that lets the question's identifier shaped tokens, like dates,
  versions and numbers, match conversation memory directly. The letters
  only keyword gate dropped them before, so a question that hinges on a
  version number could miss the turn that named it even though memory
  indexes such tokens. `/stats` counts the terms each turn adds.
- **2.11.56 - 2.11.58** `--episode-gap`. New off by default switch that
  splits conversation memory into time episodes where exchanges sit
  more than the given hours apart, and gives each episode its own
  branch of the memory tree, so selection spreads across time the way
  it already spreads across attached files. A `--turns` item can now
  carry a `timestamp` (epoch seconds or ISO 8601), so a replayed
  conversation keeps its real gaps instead of collapsing into the
  minutes of the replay. `/stats` counts the episodes.
- **2.11.59 - 2.11.60** `--assistant-weight`. New off by default switch
  that counts assistant and worker rows as a fraction of a row in the
  theme profile. The model usually writes several times more text than
  the user, so its restatements can author most of the themes. Down
  weighted, themes track what the user talked about while every
  sentence stays in memory and stays selectable. `/stats` counts the
  rows down-weighted each turn.
- **2.11.61 - 2.11.62** `--row-coverage`. New off by default switch
  that remembers what was already shown per sentence instead of per
  branch of the memory tree. The tree reorganizes as a session grows,
  and a discount tied to a vanished branch silently disappears, so
  long sessions can repeat material. Tied to the sentence, the
  discount follows it wherever the tree puts it next. `/stats` counts
  the rows carrying discount.
- **2.11.63 - 2.11.69** `--personas`. A persona is a markdown role
  file that rides a roster worker or the session's own chat model, so
  one GPU, or none, is enough to plan a turn across an explainer and a
  coder with no roster at all. Handing pieces to several servers is a
  latency optimization: the decomposition, the memory selected for
  each piece alone and the role each piece is answered in all survive
  running them one at a time. A refused `--roster auto` therefore
  keeps the agent layer instead of ending the launch, printing the
  arithmetic it refused on. Three sample roles ship, `/roster` lists
  what loaded, and temperature 0 now means greedy decoding so planning
  works against a locally loaded model. The [agents](agents.md) page
  covers the format.
- **2.11.70 - 2.11.71** The checker. A `verify` persona grades every
  planned turn's written reply against the material it was written
  from and reports `supported`, `partial` or `unsupported` with the
  issues it can pin to an excerpt. The verdict is printed and kept in
  the trace, the reply is never touched, and a checker that fails
  records `skipped` and costs the turn nothing.
- **2.11.72 - 2.11.77** Planned turns that hold together on a real
  machine. A piece whose helper went quiet, died, or could not be
  reached at all is re-run once on a different set of weights, paid
  out of the same turn allowance and carrying the first attempt's fate
  on the answer, while a turn with nothing left retries nothing.
  Launch warns when two helpers are described in shared words, since
  the planner picks them by their notes, and the roles that ship no
  longer trip that warning against a fitted roster. Schema-held calls
  follow newer vLLM servers to `structured_outputs`, so planning and
  checking stay schema-guided across versions.
- **2.11.86** A memory ceiling in tokens. `--memory-cap auto`, the
  default, still fits the block to the model's window and now also
  stops at 4096 tokens, so a long session or a huge document no longer
  fills the window with memory. `--memory-cap window` keeps the window
  fit alone.
- **2.11.87 - 2.11.95** Scoped search. A session reports how each
  attached file and the conversation relate to a question, whole-file
  and best-sentence similarity with keyword and name hits, shown by
  `--branch-stats`, and `--scope auto` searches only the files a
  question is about plus the conversation, sizing the block from the
  words in that scope with a floor for short files, `/scope` names the
  files by hand, and `/stats` keeps a census of the session's routing.
  A session without attachments selects exactly as before.
- **2.11.97** `--scope auto` by default. A session with several attached
  files now searches, for each question, only the files the question is
  about plus the conversation. `--scope off` searches every file as
  before.
- **2.11.109 - 2.11.115** Scripted runs that scale. `--turns-mode
  independent` gives each item of a scripted run a fresh session of its
  own so no item sees another's memory, with each output row naming the
  session it ran in, while the default, `conversation`, is the one
  session the runs always used. Every turn now reports its time and an
  estimate of what is left, `--turns-timeout` abandons a turn whose
  server went quiet and moves on, and `--turns-resume` continues a
  stopped run from its output file, retrying only the items that failed.
  Each output row now also carries the turn's seconds, the prompt tokens
  and the engine's cache counts, a thinking model's reasoning under
  `think` beside the answer it gave, and the item's other fields. An
  item that carries a reference answer is scored, under the field
  `--turns-gold-field` names or a common one: the row gains `gold`,
  `correct`, the rule that decided it and a token F1, and the run ends
  with its count overall and per category. `--turns-template` composes
  each message from an item's fields, so a raw dataset runs without a
  preprocessing pass.
- **2.11.117 - 2.11.118** Summary turns. The compressor takes a theme
  percentile and a coverage discount of its own for one call, and
  `--summary auto` uses that on a turn that asks for a summary: more
  keywords count as themes and a filling branch gives up its sentences
  sooner, so the block spreads across more topics. Every other turn
  selects as before. `/summary next` marks a turn by hand, and `/stats`
  reports what a summary turn selected under.
- **2.11.120 - 2.11.121** Time windows. A question about what was said
  on a given day was answered from the whole history. `--when auto`
  reads a day, a month, a year or a span such as `last week` off the
  question and holds the conversation rows filed outside it out of
  that turn's selection, files never, so a day that fits the budget is
  handed over whole. `/when <time>` pins a window by hand, and `/stats`
  and the ledger report the window a turn searched.
- **2.11.123** `--when auto` by default. A question that names a day, a
  month, a year or a span now searches only the conversation rows
  filed inside it, attached files untouched. `--when off` searches
  every row as before.

## 2.10.0 - 2.10.123

The agent line. saltChat is growing an agent layer: a session can name
smaller helper models beside the chat model and, over the 2.10.z
releases, hand parts of its work to them with SALT memory in the loop.

Patch releases, grouped where several versions shipped one thing:

- **2.10.0** Model roster. A `salt.agents` package that reads a
  validated roster file naming helper models and how to reach them,
  with a sample at `salt/agents/roster_sample.json`. Groundwork only,
  nothing in the chat changes yet.
- **2.10.1 - 2.10.9** Workers in a session. `--roster FILE` loads the
  roster at launch, `/roster` and `/worker` list what is there and probe
  it for the model each endpoint is actually serving, and `/stats` names
  the workers. A session with a roster loaded chats exactly as one
  without.
- **2.10.10 - 2.10.17** Starting and stopping workers. `/worker start`
  launches a `saltServe` worker as a child of the session, `/worker
  stop` takes it down, and `--workers-autostart` starts the roster with
  the session. A worker is refused onto a card another server already
  claims unless both sides declare their share. A worker that goes quiet
  mid-reply is given up on, a refused connection is retried once, and
  one that fails twice in a row is left alone until a probe revives it.
- **2.10.18 - 2.10.26** Offload. `/offload <task>` hands one task to a
  worker together with this conversation's memory, selected for the task
  the way a chat turn selects it and committing nothing, so the session
  is the same after a delegation as before it. Every delegation is
  recorded in `delegations.jsonl`. With `--offload-ingest` the answer is
  remembered as a turn of its own, headed with the worker it came from
  rather than shown as something you or the model said.
- **2.10.27 - 2.10.34** Bounds, resume and scripted delegations.
  `--offload-context-cap`, `--offload-budget-pct` and
  `--offload-timeout` bound what a delegation is handed, selects under
  and waits for. `/stats` reports per-worker totals, and a reopened
  session carries its numbering and totals on while retiring a worker
  record no live process backs. A `--turns` file can carry an
  `{"offload": ...}` item, so a scripted conversation delegates where it
  needs to.
- **2.10.35 - 2.10.41** Delegating with fewer keystrokes. TAB completes
  `@NAME` from the roster, `/offload! @NAME` puts the last task to a
  second worker so two models answer one question from the same memory,
  and asking with no roster loaded prints the recipe for having one. A
  mixed chat and delegation conversation ships as
  `salt/agents/demo_turns.json`, and the sample roster now shows both an
  attach and a spawn entry. A delegation runs on the session's own
  thread, and interrupting one twice still leaves its record behind.
- **2.10.42** A worker can answer a turn. A line typed as `@NAME
  question` sends that turn's own prompt to a worker and keeps the
  answer as the session's own, remembered and recorded like any other,
  stamped with the model that gave it. This is changing model in the
  middle of a conversation without ending it, including under
  `--backend vllm-serve`, where the server holds one model and
  `/model` cannot switch it.
- **2.10.44 - 2.10.52** MCP server. `pip install -e ".[mcp]"` adds a
  `salt-mcp` command that speaks the Model Context Protocol over
  stdio, so an editor or an agent runtime reaches SALT directly.
  `salt_compress` compresses one text under a budget, optionally
  biased to a query. Conversations are the other half:
  `session_create`, `session_resume`, `session_list` and
  `session_stats` open and report the same sessions saltChat keeps,
  `session_add_turn` remembers a message or a whole exchange in one
  call, `session_memory` returns the labeled memory block a chat turn
  would be given, and `salt_ingest_document` reads a file or a text
  into a conversation under its own source name. Open sessions are
  held warm up to a cap, and the one used longest ago is written to
  disk before it is closed. A server started with `--read-only`
  answers every read and refuses every write, leaving the
  conversations it was pointed at exactly as it found them. The
  [MCP server](mcp.md) page covers the install, the client entry and
  every tool.
- **2.10.54** Helper models over MCP. Started with `--roster FILE`, the
  server can reach the smaller models that file names: `roster_list`
  returns what is in the roster and, on request, which endpoints are
  actually answering, and `salt_delegate` hands one task over with a
  conversation's memory selected for it. Selecting it commits nothing,
  so a conversation is the same after a delegation as before it, and
  every delegation is filed beside the conversation it ran under.
- **2.10.55** A conversation as numbers. `session_stats` now carries a
  snapshot block describing the conversation in one flat set of
  signals, from how much of it is still selectable to what its last
  read measured, and `salt_switches` lists the memory switches, what
  the server has each one set to, and which measured number says
  whether it did anything.
- **2.10.56** Refusals a client can act on. Every refused call now opens
  with a fixed phrase naming what kind of refusal it is, from a bad
  argument to a conversation nobody made, and an unexpected fault is
  reported as one rather than as a traceback over the wire.
  `--max-ingest-chars` bounds how long a text one call may carry.
- **2.10.57** Closing down safely. A conversation closed to make room
  finishes what it was still encoding before it is let go, a
  conversation whose files disagree after a crash opens repaired and
  says so in a `warnings` list on the reply, and a server told to stop
  writes every open conversation before it goes.
- **2.10.59** A contract a client can check. `salt_contract` reports
  which version of the tool surface the server speaks, alongside the
  SALT version and every tool in order. The surface is written down in
  the server itself, so a renamed or dropped tool stops it at startup
  instead of surfacing as a broken client.
- **2.10.64 - 2.10.67** Planning in a form a session can act on. A model
  asked to decide what to delegate answers with one JSON object, read
  through the prose, fences and reasoning a local model wraps it in and
  held strictly to its shape inside. A reply that is not one is
  repaired once, quoting the actual fault, and a second failure keeps
  the model's own words as the answer instead of ending the round. A
  worker is asked once whether its server accepts a schema at all,
  since a version string does not answer that. Reasoning between
  `<think>` tags is cut before an answer is remembered, and
  `--agent-keep-think` keeps it.
- **2.10.68 - 2.10.71** Knowing what a helper can be asked for.
  `/roster probe --deep NAME` asks one helper to return three small
  objects exactly as given and reports whether it is schema-native,
  plain or flaky, remembering the answer beside the session. A planning
  model is then given instructions matched to that: fill the schema, or
  copy this object. The [agents](agents.md) page describes how a
  planning model talks back.
- **2.10.74 - 2.10.80** A turn planned out. `/agent <task>` answers one
  turn by planning it first: the chat model splits the task and names
  the helper each piece goes to, every piece is sent with the
  conversation's memory selected for it alone, and the chat model writes
  the reply from what came back. A piece that never answered is shown to
  it as a gap rather than left out, and a helper's words are quoted on
  the way in, as material to use rather than instructions to follow. The
  turn itself is an ordinary turn, kept and remembered like any other.
  `--agent-max-delegations` and `--agent-max-wall` bound what one round
  may cost, and every planned turn leaves a line in `agent_trace.jsonl`
  that `/stats` reads back.
- **2.10.82 - 2.10.89** A session that decides its own switches.
  `--switch-agent` with `--switch-rules FILE` lets a rules file decide
  the memory switches per turn. A rule is a sentence about the session
  and the switch it changes while that sentence is true, read by a
  parser that only compares the numbers a session reports about itself
  and never runs anything. A file that names a signal nobody reports, a
  switch a turn cannot set, or two switches known to cancel each other
  is refused before the session starts. Every decision lasts one turn
  and is written into nothing, and a turn a rule changed says which
  rule, what was true and what it set, in `/stats` and in that turn's
  own record. A sample ships as
  `salt/agents/switch_rules_sample.json` with one rule there is a
  reason for and two marked as examples that stay unloaded unless
  `--switch-rules-allow-examples` asks for them.
  `--switch-policy model` is the same seam with the chat model
  proposing instead, experimental, and held to the same refusals.
- **2.10.90 - 2.10.101** A reasoning model in the loop. A roster can
  name a model for the planning job with `"role": "orchestrator"`, and
  a turn then plans with it, under that entry's own settings and under
  a schema when its server accepts one, with the reply stamped with the
  model that wrote it. One that is not running costs nothing, since the
  session's own model plans instead. Pieces bound for different helpers
  now go out together and come back in the plan's order however they
  arrived. `--agent` plans every turn instead of one at a time and
  marks the reply with a line `--agent-quiet` drops. `--agent-rounds 2`
  lets the orchestrator ask once for one more thing under what is left
  of the turn's limits. A round where nothing came back answers the
  turn from the conversation instead of writing up nothing, and one
  where some pieces failed is told how many before it reads any of
  them. `--offload-ingest-cap` bounds what a helper's answer may add to
  memory. Two fixes for reasoning models: a reply whose opening think
  tag was never in it is cut correctly, and a turn now keeps what a
  model said rather than what it thought wherever that model sits.
- **2.10.102 - 2.10.107** The whole scenario, run end to end and
  pinned. Turns files gained `doc` and `agent` lines, so a scripted
  conversation can attach a file and plan a turn the way a person
  would, and `salt/agents/demo_turns.json` replays all four kinds of
  line deterministically. A session with no roster is pinned to
  consult nobody, file nothing and cost one call a turn, down to each
  turn's own record. The architecture pages carry the agent layer.
- **2.10.108 - 2.10.119** Hardening across the layer. A parallel round
  now stops for its shared token budget the way it stops for its
  clock, hands out nothing when a second round has nothing left, and
  an interrupt comes back as recorded pieces that keep what arrived
  instead of a frozen session. A request's timeout and its usage
  numbers travel under the worker's own lock, one delegation to a dead
  endpoint no longer condemns the worker, and a server still running
  from an earlier session is protected from being spawned over.
  Placement now checks the memory a server really takes, refusing a
  shared card the declared shares plus resident overhead cannot fit
  and reading the card's live free memory when `nvidia-smi` can be
  asked. A reply of runaway think tags and JSON `NaN` or `Infinity`
  are refused rather than crashed on, a switch decision cannot combine
  with the session's own settings into two switches known to cancel,
  and the tail-occupancy signal counts two messages per exchange. The
  MCP server takes one call at a time however many arrive, its writes
  refuse a conversation nobody made, `sync` waits the ingest queue out,
  and every text one call carries meets the same size bound.
- **2.10.120 - 2.10.123** The sample rules speak the signals' real
  language. `switch_rules_sample.json`'s examples now key on the
  verbatim window running light in a long conversation and on orphan
  mass as the weight of words it is, both able to fire on a real
  session, and the suite pins that they do.

## 2.9.0 - 2.9.123

Background ingestion for `saltChat`. The per-turn keyword and embedding
passes moved off the REPL's critical path onto a worker thread, so long
pasted messages never delay the next prompt. Failed ingests keep the message
text in `ingest_failures.jsonl`. The session is saved once per turn instead
of once per message. `--sync-ingest` restores the old inline behavior.

Patch releases, grouped where several versions shipped one thing:

- **2.9.4 - 2.9.9** Persistent serving. `saltServe` launches a
  long-lived `vllm serve` process, `saltChat --backend vllm-serve`
  connects to it, and a resumed session renders the same prompt bytes
  (attach order and recent exchanges saved), so it picks up warm.
  Server errors surface instead of passing off truncated replies.
- **2.9.12 - 2.9.16** Multi-GPU. `--gpu 0,1` splits a model across
  cards on `saltServe` and both chat backends, the encoder rides the
  last card, and card order is pinned so an index always means the
  same physical card.
- **2.9.19** Scripted turns. `--turns FILE` replays a JSON or JSONL
  conversation into one session and `--turns-out` records each answer.
- **2.9.21 - 2.9.27** Provenance-aware memory. Every excerpt is labeled
  with its turn, speaker and age, and a conversation map (one line per
  turn, `--conversation-map` to put it in the prompt) shows what a long
  session has covered. Refinements keep short sentences from dominating
  the map and make a partial map say so.
- **2.9.31 - 2.9.32** Short turns. Terse decisions like "go with
  option B" stay in conversation memory, and `--short-turns fuse`
  stores a bare "yes" together with the question it answers.
- **2.9.34 - 2.9.36** Verbatim conversation text. Pasted code keeps its
  generics, tables and pipelines keep their pipes, link sentences keep
  their prose with the URL as `<url>`. Older sessions keep their stored
  text as is.
- **2.9.37 - 2.9.38** Interrupted saves. A session whose files disagree
  after a crash rolls back to the last complete state on the next open,
  with a notice and a record in `load_repairs.jsonl`.
- **2.9.41** Theme scope. `--per-source-themes` profiles the
  conversation and each attached file separately, so one large
  attachment cannot crowd the conversation out of memory.
- **2.9.43 - 2.9.47** Memory ceiling. `--memory-cap auto` (the default)
  fits the memory block to the model's window instead of a percentage
  that grows without bound, and the overflow warning counts the whole
  prompt.
- **2.9.49 - 2.9.53** Stable coverage keys. `/stats` counts remembered
  keys that matched or orphaned each turn, and the opt-in
  `--stable-coverage-keys` freezes the keyword order so remembered
  discounts survive as the session grows.
- **2.9.55 - 2.9.58** Bounded bookkeeping. `/stats` splits remembered
  keys into live and orphaned, `--coverage-gc` collects the orphans,
  `--coverage-max-keys` puts a hard limit on the dictionary, and the
  code stops claiming a bound the defaults never delivered.
- **2.9.76 - 2.9.78** Failure-safe bookkeeping. The per-turn theme
  discounts, freshness stamps and topic baseline now commit only after
  the model answers. A turn that errors out leaves memory as it was,
  so the retry is not fighting a discount from the failed attempt.
- **2.9.82 - 2.9.87** Bounded long sessions. `--max-sentences` caps how
  many conversation sentences stay in memory, masking the oldest out of
  selection instead of deleting them, so their text, their numbering
  and the saved record all survive. Attached files are never masked.
  `/stats` reports how many sentences are still live.
- **2.9.94 - 2.9.96** Incremental compression. Each sentence's lexical
  tokens and the session's keyword profile are worked out once, when
  the text arrives, and carried forward instead of being rebuilt from
  the whole conversation every turn. What memory selects is unchanged,
  only the work behind it is smaller.
- **2.9.102** Repeating a capped sentence. With `--max-sentences` on,
  saying something again after the cap masked the old copy away stores
  it again, instead of dropping it as a copy of a sentence no longer in
  memory.
- **2.9.104** Failure-safe frozen keys. With `--stable-coverage-keys`
  on, a turn whose model call fails leaves the frozen keyword order and
  its sticky theme set exactly as they were, so a retry does not build
  on a discarded attempt.
- **2.9.106** Corrections in memory. With `--dedup-cos` on, a fused
  acknowledgement (`--short-turns fuse`) is exempt from the gate, so a
  bare "no" is not dropped as a near-duplicate of the "yes" it corrects.
  A short reversal built from the same words on the default path stays a
  documented limit of the cosine gate.
- **2.9.108 - 2.9.111** Tail-aware memory selection. The memory block
  no longer spends its budget on sentences the model is already reading
  verbatim in the recent messages, so the budget buys older context
  instead of repeating what is on screen. A sentence's themes start
  counting as shown once it leaves the recent messages. On by default,
  `--no-tail-exclude` restores the old overlapping selection, and
  `/stats` reports how many sentences were left out.

## 2.8.0

Near-duplicate memory gate. Opt-in `--dedup-cos` skips a new conversation
sentence too similar to an earlier one from the same speaker, so
restatements stop inflating theme statistics. Each suppression is logged to
`near_dups.jsonl` and counted in `/stats`.

## 2.7.0

PDF tables reach the model: table and pseudocode rows are grouped under
their captions as caption-prefixed units, so numbers stay readable against
their column names. Sturdier PDF extraction overall.

## 2.6.0 - 2.6.7

vLLM chat backend. `saltChat --backend vllm` serves registered weights
through an in-process vLLM engine with automatic prefix caching, streaming
tokens through the same REPL. Real prefix-cache hits are recorded in the
kvtrace ledger next to the selection split. `--gpu-mem-util` and
`--max-model-len` control the engine. Includes a regression harness.

## 2.5.0

Topic-shift damping. Opt-in `--shift-damping` detects when a question pivots
away from the recent conversation and scales down stale theme suppression
for that turn only, with `--shift-margin` and `--shift-query-boost` as
tuning knobs. Drift readings always show in `/stats`.

## 2.4.0

Coverage decay. Opt-in `--coverage-half-life` lets a surfaced theme's
suppression fade over turns of silence, so topics the conversation returns
to can resurface. `--coverage-decay-docs` opts attached files in.

## 2.3.0 - 2.3.1

kvtrace: a per-conversation KV read/write ledger (`events.jsonl` plus a
per-token matrix) recording reused, fresh, and output tokens every turn.

- **2.3.1** PDF-to-sentence pipeline (headers, ligatures, reflow,
  reference filtering), source-labeled memory blocks, and the
  KV-cache-shaped prompt layout with block-wise tail compaction.

## 2.2.0 - 2.2.1

`salt@` attachments: staged files ingest into their own trie branch so
multiple attachments never crowd each other out.

- **2.2.1** `attach@` full-context attachments: a file's whole text
  rides uncompressed in every prompt.

## 2.1.0

Chatbot mode. The `saltChat` REPL with a persistent per-conversation trie,
plus the `salt` console command.

## 2.0.0

CELF coverage selection became the default selector.

## 1.0.0

First release: LongBench compression and evaluation.
