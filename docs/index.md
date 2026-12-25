---
hide:
  - navigation
  - toc
---

# SALT

<div class="salt-hero" markdown>
![SALT flow animation](assets/flow.webp)
</div>

**SALT keeps long context small.** It compresses documents and whole
conversations down to the sentences that carry the most information,
spreading the budget across a document's themes instead of ranking
everything by one score, so the minor points that answer real questions
survive. Any model, plain text out, less compute in.

<div class="salt-buttons" markdown>
[Get started](installation.md){ .md-button .md-button--primary }
[How it works](architecture.md){ .md-button }
</div>

<div class="grid cards" markdown>

- 🧂 **salt**

    ---

    Compress a document or dataset in one shot. The engine itself, and
    the surface the evaluation runs on.

    [Usage](usage.md)

- 🤖 **saltChat**

    ---

    A chat REPL where SALT is the conversation memory, so long chats
    and attached files stay recallable at a fixed prompt size. Each
    turn searches the files and the time the question names.

    [Chatbot mode](chatbot.md)

- 🔌 **saltServe**

    ---

    A persistent model server chats connect to and resume against with
    their cache still warm.

    [Serving](serving.md)

- 🤝 **Agents**

    ---

    Name smaller models beside the chat model and hand them work, with
    this conversation's memory selected for the task and nothing
    committed. One can answer a turn outright.

    [Agents](agents.md)

- 🧰 **Tools**

    ---

    `saltChat --mcp` gives a local chat model the tools of MCP servers,
    such as reading a file or looking up a note. A tool runs after your
    yes, and a long result is cut down to what answers the question.

    [Tools](tools.md)

- 🔌 **MCP server**

    ---

    `salt-mcp` gives any chat program one memory over all of its chats
    and answers questions about long files, over the Model Context
    Protocol. Agent runtimes reach single conversations and the helper
    models through it too.

    [MCP server](mcp.md)

- 🎛 **Options**

    ---

    The flags of the four commands in one line each, including the
    off by default switches that make long sessions better.

    [Options](options.md)

- 🧩 **Architecture**

    ---

    The ideas behind the features: the keyword trie, coverage
    selection, the memory contract, and where each stage lives.

    [Architecture](architecture.md)

- 📈 **Results**

    ---

    A 44.60 LongBench average with Llama 3.1 8B at a 20% token budget,
    per dataset.

    [Results](results.md)

- 📝 **Paper**

    ---

    The EMNLP 2026 Main Conference paper behind all of it, with the
    abstract, the citation, and what changed in the repository since.

    [Paper](paper.md)

</div>

## 🧭 New here

1. [Install](installation.md) the environment and the four commands.
2. [Compress](usage.md) one document and read what SALT kept.
3. [Chat](chatbot.md) with two files attached and watch the memory
   block choose which one to read, and what to remember from it.
4. [Read why](architecture.md) selection spreads the budget across
   themes instead of ranking sentences.

## 📜 What each version changed

The [Changelog](changelog.md) explains what every version changed in
plain language.

## 📝 Paper

SALT is described in a Main Conference paper at EMNLP 2026, held in
Budapest, and available in
the [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1723/) and as
[arXiv:2607.17486](https://arxiv.org/abs/2607.17486). The
[Paper](paper.md) page carries the abstract and the citation, and
explains how the selector the paper describes, tagged
[v1.0.0](https://github.com/oteomamo/SALT/releases/tag/v1.0.0), relates
to the coverage selector current releases default to.
