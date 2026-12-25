# 🔌 Serving

The in-process backends load the chat model inside the `saltChat`
process, so the model and its cache vanish on exit. `saltServe` runs
the model as its own long-lived server instead: the model stays loaded,
the prefix cache stays warm, and chats connect, disconnect and resume
freely.

## Start a server

```bash
saltServe qwen05
```

`qwen05` is a model you have registered with `saltChat --add`, as on the
[Chatbot mode](chatbot.md) page. The command uses the same registry, prints
the exact `vllm serve` invocation it runs, and serves an OpenAI
compatible API on `http://127.0.0.1:8000`. Ctrl-C stops it. One server
serves one model. Anything after `--` passes to `vllm serve` unchanged,
and `--vllm-bin` can point at another environment's vllm, so the server
runs whichever vLLM release fits the hardware while the SALT install
stays put. A model that cannot do without Python code of its own needs
the command to end with `-- --trust-remote-code`, which lets that code
run.

`saltServe` always asks vLLM for prefix caching, the reuse that keeps
a long conversation fast. Some vLLM releases leave it off by default
for hybrid attention models such as Qwen3.5. To turn it off, for
example while chasing a server error, end the command with
`-- --no-enable-prefix-caching`.

The server answers programs on this machine, but not web pages. Left
alone, vLLM lets any website you have open in a browser send it prompts
and read the replies, so `saltServe` only lets in pages of
`http://localhost`. `saltChat` is no web page and is not affected. To use
a web interface with the server, name its address:

```bash
saltServe qwen05 -- --allowed-origins '["http://localhost:3000"]'
```

## Connect a chat

```bash
saltChat --model qwen05 --backend vllm-serve
```

The prompt is rendered and tokenized in `saltChat` itself, so the text
the server caches is exactly the text the kv ledger counts. Exit, come
back later, resume the conversation by its id: the model is still
loaded and the stable prompt head is still cached, so the first turn
only prefills what changed. `/stats` shows the measured cache reuse
every turn. `--server-url` reaches a server on another port or machine.
When the server stops, the chat says so with the command that starts one,
and goes on with your next message once the server is back.

## Several cards

```bash
saltServe llama-3.1-8b-instruct --gpu 0,1
```

A model too big for one card tensor parallels across the list, each
card capped at `0.80` of its memory by default so the machine keeps
headroom. Give the connecting `saltChat` the same list: it pins the
same card order and puts its encoder on the last card, inside that
headroom. Cards older than Ampere are served in `float16`, which they
require.

## Long context windows

vLLM keeps room for one conversation as long as the model's whole
context window. The window of Llama 3.1 8B is 131072 tokens, which takes
16 GiB on top of 15 GiB of weights, so a 24 GB card needs a shorter one:

```bash
saltServe llama-3.1-8b-instruct --max-model-len 24576
```

When the whole window looks too long for the card, `saltServe` prints a
note with a length that should fit. A card that something else has filled
gets a note too. These are estimates, and the server is started either
way.

Every flag for both sides is on the [Options](options.md) page.
