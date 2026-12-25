# Model registry

Chat models registered for `saltChat` live here, one directory per model:

```text
salt/models/<alias>/
  config.json   loading + generation settings
  weights       symlink to the snapshot in your HuggingFace cache,
                or to a model folder of your own
  tokenizer     only when needed, see below
```

Weights are never copied: registering downloads through
`huggingface_hub.snapshot_download` (reusing `~/.cache/huggingface/hub`) and
symlinks the snapshot, so a model already on disk registers instantly, also
without a network, and deleting an entry here never touches the cache. The
directory scan is the registry - there is no index file.

Register a model:

```bash
saltChat --add meta-llama/Llama-3.1-8B-Instruct
saltChat --add Qwen/Qwen2.5-0.5B-Instruct --alias qwen05
saltChat --add ~/models/my-model --alias mine
saltChat --list
saltChat --remove qwen05
```

`--add` takes a HuggingFace name or the path of a folder that holds a
model, its `config.json`, weights and tokenizer. `--remove` deletes the
entry only. The download cache and your own folders stay, and it prints
where the files are.

Before the download, `--add` fetches the model's own `config.json` and
prints a warning when this environment cannot load that model, then
registers it anyway.

Many repositories hold their weights two or three times. `--add` fetches
one form of them, the `.safetensors` files, or the `.bin` files where there
are no others, and leaves out the copies for other programs, such as
`original/`, `onnx/` and GGUF files. When no usable weights arrive, or only
some of them, it says so and registers nothing. The same command then goes
on where it stopped.

A model whose weights are gone shows as `missing weights` in `--list`, and
starting it prints the command that fetches them again. That command ends
in `--force`, which on the same model keeps the settings in its
`config.json`, your own edits included, all but a `--dtype` you name.
Another model under the same alias starts from the defaults. A `weights`
folder you put into an entry yourself counts as well, and `--add` never
replaces it.

When the installed transformers builds a model's tokenizer differently
from the model's own `tokenizer.json`, saltChat writes a `tokenizer`
folder into the entry that hands vLLM that file instead. Removing the
entry removes the folder too.

`config.json` schema:

```json
{
  "alias": "llama-3.1-8b-instruct",
  "hf_id": "meta-llama/Llama-3.1-8B-Instruct",
  "dtype": "bfloat16",
  "attn_implementation": "sdpa",
  "gen": {"max_new_tokens": 512, "temperature": 0.7, "do_sample": true, "top_p": 0.9},
  "registered_at": "2026-07-03T12:00:00"
}
```

`max_new_tokens` is the longest reply. `saltChat --max-new-tokens N`
raises it for one session, and a reply that stops at the limit says so.
Beside the four settings above, `gen` may hold `chat_template_kwargs`, a
map of options for the model's chat template. Any other setting there
changes nothing, and a line names it when the model loads.

The input length is not configurable here: `saltChat` reads the model's own
context window from its config and truncates only past that ceiling (minus
reply headroom).

Everything in this directory except this README is gitignored.
