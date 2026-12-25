# 🧰 scripts

Development helper scripts for working on SALT. None of these are part of
the installed `saltChat` runtime, which lives entirely under `salt/`.
Nothing here is imported or run when you use SALT. They exist for
contributors verifying a change and for reproducing the evaluation.

## 🧪 Regression tests

Fast, self-contained checks. Run the one that matches the area you touched
before opening a pull request (CONTRIBUTING.md maps each area to its
script). One that cannot run for want of an optional package, a model or
the data ends with status 77, and `verify.sh` names it as skipped.

- `chat_ingest_regression.py` covers per-turn ingestion, the session
  trie, and the chat CLI.
- `chat_theme_regression.py` covers the theme-coverage selection engine.
- `salt_command_regression.py` covers `eval.py`, `salt` and the files
  it writes.
- `selection_regression.py` covers the text `salt --data` selects: seven
  small records through each selector that takes them, every text
  compared with a stored one.
- `options_regression.py` covers the options page: every flag of the
  four commands, and the default beside it.
- `chat_dedup_regression.py` covers the near-duplicate memory gate
  (`--dedup-cos`).
- `chat_pdf_regression.py` covers PDF and text ingestion.
- `chat_textclean_regression.py` covers chat-side text handling (what
  conversation memory stores verbatim).
- `chat_prompt_regression.py` covers a message with a text pasted into
  it: how it reaches the session from the prompt, on a pseudo terminal,
  and which part of it memory is searched with.
- `chat_keystab_regression.py` covers cross-turn coverage-key stability.
- `chat_evict_regression.py` covers the bounded-session mask
  (`--max-sentences`).
- `chat_incremental_regression.py` covers the per-turn work the session
  trie carries forward instead of redoing.
- `chat_tail_regression.py` covers tail-aware selection
  (`--no-tail-exclude`).
- `chat_turns_regression.py` covers scripted runs: `--turns-mode`
  conversation against independent, the sessions each item runs in, and
  the rows `--turns-out` writes.
- `chat_scope_regression.py` covers the branch scores the session trie
  reports for a query, the `--branch-stats` view of them, the
  query-embedding pass-through of its compressor, the scope its
  compressor can be held to, and the `--scope auto` rule that sets it.
- `chat_summary_regression.py` covers the per-call theme percentile and
  discount overrides of the session trie's compressor: their identity
  when unset, what each one changes, and how the result reports them.
- `chat_when_regression.py` covers the time a turn searches: the times a
  line can name, the window each resolves to, and the conversation rows
  a window holds out.
- `chat_gate_regression.py` covers whether a turn searches memory at all:
  the question the chat model is asked, how its answer becomes a skip
  probability, the fixed threshold, and what every failure does.
- `chat_floor_regression.py` covers how much a selection reads: the
  floor a young session is raised to, what a session reports about how
  much its rows bear on a query, the hold a selection is cut to when
  they bear on nothing, the ceiling over both, the two flags and
  switches that set them, and how much the question weighs.
- `chat_tools_regression.py` covers the tools of `--mcp`: the form each
  model family writes a call in, what is and is not read as a call, the
  question before a tool runs, long results, the servers and their ends,
  and that a session without the flag is unchanged.
- `chat_models_regression.py` covers chat model loading: the one
  tokenizer loader every backend uses, checked on small tokenizers it
  builds itself and on every registered model. It also checks the stop
  tokens and the dtype keyword the HF backend hands to transformers,
  what `--add` downloads, keeps and refuses, what `--remove` deletes, how
  a model without a chat template or a system role is talked to, and that
  a start with everything on this machine asks no other one.
- `chat_vllm_regression.py` covers the in-process `--backend vllm`.
- `chat_serve_regression.py` covers persistent serving (`saltServe` and
  `--backend vllm-serve`), including its multi-GPU command construction.
  Both suites test the smallest registered chat model that has weights.
  Without one, a free GPU or vLLM they cannot run, and end with one line
  and exit code 77 instead of 0. `_gpu_model.py` makes that choice for
  them.
- `chat_agents_regression.py` covers the agent layer end to end:
  `--roster`, the worker lifecycle, `/offload` and `@NAME`, the
  directive protocol, `/agent` and `--agent`, the switch agent
  (`--switch-agent`, `--switch-rules`), the delegation ledger and the
  round trace, the shipped acceptance scenario, and the fact that a
  session with no roster is byte-identical to one built before any of
  it existed. It needs no GPU: a cpu encoder and stub HTTP workers.
- `chat_mcp_regression.py` covers the MCP server (`salt-mcp`), driving
  it over a stdio pipe the way a client does. It skips when the `mcp`
  extra is not installed.
- `_agent_stub.py` is not a test of its own. It is the fake worker the
  agent checks run against, in process or as a small server of its own,
  so the whole worker lifecycle runs on CPU with no GPU and no model. It
  lives here rather than in the package on purpose, since a stand-in for
  a model server is a testing tool and never part of an install.
- `_agent_fixtures.py` is not a test of its own either. It is the corpus
  of model replies the directive checks read: the shapes a real model
  wraps a correct answer in, the malformed ones that must be refused,
  and the well formed ones that must never be acted on. It lives apart
  from the harness so it can grow without the checks moving.

## 📦 Utilities

- `verify.sh` runs the regression suites for one or more areas in one
  command (`bash scripts/verify.sh chat docs`, or `all`). Start here. `SALT_ENV`
  (a conda environment) or `SALT_PY` (an interpreter) runs them in
  another environment.
- The shipped demo conversation replays a mixed chat and delegation
  session against a running worker (`saltServe qwen05 --port 8081`):
  `saltChat --model NAME --roster salt/agents/roster_sample.json --turns
  salt/agents/demo_turns.json --conversation-id demo`.
- `setup_env.sh` creates the `salt` conda environment and installs the
  dependencies.
- `run_datasets.sh` compresses the LongBench datasets and can then
  evaluate the compressed outputs. It works in a venv or a conda
  environment, and without a GPU or vLLM.
- `smoke_compare.py` checks an eval smoke run against a reference run,
  byte for byte or across environments (`verify.sh smoke` calls it when
  `SMOKE_BASE` is set).
- `longbench_categories.py` folds a LongBench result file into the
  standard per-category summary row.
