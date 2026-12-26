# 💬 Usage

## Compress a dataset

Compress a document collection with the `salt` command (installed with the
package):

```bash
salt \
  --data salt/datasets/longbench/data/hotpotqa.jsonl \
  --output out/hotpotqa.jsonl \
  --verbose
```

Defaults: 20% token budget (`--token-budget-pct`), GPU compression, or
the CPU where there is no GPU (`--device` picks one),
`BAAI/bge-small-en-v1.5` as the compression model (`--model`).

Each line of the output is one JSON record, with the compressed text in
its `context` field. The statistics of the run go beside it, here in
`out/hotpotqa_metadata.jsonl`.

Before it selects, the command cleans each record the way the published
results were made. The cleaning is meant for English prose. It drops short
lines, lists and tables, sentences with a link, repeated sentences and
whatever stands between a `<` and the next `>`, most sentences in other
alphabets, and all of a Chinese or Japanese text. The run says at the end,
on the error stream, how much that was and which records came out empty.

`--whole-text` skips that cleaning and reads each record the way `--doc`
reads a file. Use it for data of your own, such as notes, chat logs, tables
or text in another language:

```bash
salt --data tickets.jsonl --output out/tickets.jsonl --whole-text
```

A record that cannot be read or compressed is named with its line, the others
are written, and the exit status is 1. When every record fails, nothing is
written and an earlier output stays as it was. While a run is going, the
finished records are also in `<output>.partial`. A run that is stopped leaves
that file behind, and one that ends removes it. The next run with the same
output starts over and replaces it, so move the file first to keep it.

## Compress a single file

`--doc` compresses one PDF, web page or text file instead of a dataset. The file
goes through the same PDF pipeline the chatbot uses (tables and pseudocode
grouped under their captions, sentences re-joined across figure interruptions,
headings, equations and short lines preserved), then through the same selector.
Every sentence takes part, whatever its alphabet, and Chinese, Japanese, Hindi
and Urdu are cut at their own full stops. A sentence with a very long list is cut
between two items, so a small budget still has room for some of them. Only the
reference list of a paper is left out, and a page of a PDF that cannot be read,
which a note then says. `--query` biases the selection:

```bash
salt --doc paper.pdf --query "average accuracy on LongBench?"
```

This prints the compressed text itself, a sentence, heading or list item on each
line, ready to paste into another chatbot or to keep with `> paper.txt`. What the
command says about its run goes to the error stream. With
`--output out/paper.jsonl` it writes the JSON record and the statistics that
`--data` writes for a dataset.

When a sample carries a query, its keywords and proper nouns are matched against
the document as surprisal-weighted lexical terms (rare, discriminative terms get
more mass) alongside a semantic term scored by BGE query-sentence cosine. Both
re-weight the keyword trie, and the coverage selector picks the sentences that
best cover it under the budget.

## Special dataset modes

`--synthetic` treats `Paragraph N:` units as the selection records so every
paragraph label survives compression. `--code` treats physical lines as records
with identifier keywords and file/function structure, keeping the completion-site
tail. Both modes are chosen automatically by `scripts/run_datasets.sh`.

A record that is a list of examples, such as pairs of `Question:` and `Type:`
or lines numbered `Paragraph 12:`, is recognized without a flag. Whole examples
are kept, evenly spread over the list.

## Batch runs

Compress all LongBench tasks present at the data path and evaluate the outputs
in one command:

```bash
bash scripts/run_datasets.sh
```

Smoke test (5 samples per task, compression only):

```bash
MAX_SAMPLES=5 RUN_EVAL=0 bash scripts/run_datasets.sh
```

The script routes each dataset to the right mode automatically
(`--synthetic` for `passage_count`/`passage_retrieval_en`, `--code` for
`lcc`/`repobench-p`, few-shot bypass for `trec`/`triviaqa`/`samsum`,
standard prose for the rest), then scores the results. Knobs via env
vars: `BUDGET` (default `0.20`), `GPU` (default: the first card of
`CUDA_VISIBLE_DEVICES`, else `0`), `SALT_DEVICE` (`cuda`|`cpu`),
`DATA_DIR`, `OUT_DIR`, `RUN_EVAL` (`1`|`0`), `EVAL_BACKEND`
(`vllm`|`hf`), `MAX_INPUT_LEN`, `SALT_ENV` (a conda environment),
`SALT_PY` (a Python interpreter). Outputs land in
`runs/run_<timestamp>/`, scores in `eval_all.json`.

It runs in the conda environment `salt`, or without one under the
`python` on the path, such as the one of your active venv, and prints
which one it took. Without a GPU it compresses on the CPU and leaves the
scoring out. Without vLLM it scores with the Hugging Face backend, which
takes longer.

## Evaluate

vLLM by default (install it per
[Installation step 5](installation.md)). Pass `--backend hf` for a portable
HF-transformers run that needs no vLLM install:

```bash
python eval.py \
  --data-dir out \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --gpu 0 --max-input-len 14000
```

The scores go to `eval_all.json` in the folder, or beside a single file given
with `--compressed`, and are written after each task. A run that is stopped
keeps those it has. A task that fails is named, the others go on, and the exit
status is 1. The run also says how many answers came back empty, which points to
a model that was not loaded right.

A score file holds the scores of one model. When another model is scored, the
first one's move to a file with its name in it, such as
`eval_all.meta-llama-Llama-3.1-8B-Instruct.json`. `--skip-existing` scores only
the tasks that `--model` has no scores of yet, so it also goes on with a run
that was stopped. Without it every task is scored again, and an earlier score
stays until then.

Records of your own that name no dataset are called `custom`. Each is asked its
own question, from its `input`, and the answer is compared with its `answers` by
the words they share. `--dataset` picks the prompt and the measure of a LongBench
task instead, such as `gov_report` for a one-page summary:

```bash
python eval.py --compressed out/tickets.jsonl --dataset gov_report
```

The folder given with `--data-dir` holds one file per LongBench task, named after
it. The five Chinese tasks have no prompt here and are refused.

Under vLLM 0.19, score Ministral with `--tokenizer-mode hf`. The default
`auto` loads Mistral's own tokenizer there, which leaves many answers empty.
A model that cannot do without Python code of its own is refused until
you add `--trust-remote-code`.
