# 📦 Installation

Requires Python 3.10 and a CUDA GPU with an NVIDIA driver 570 or newer,
since the pinned torch is built for CUDA 12.8. Everything but vLLM also
runs without one, just slower: `salt`, `saltChat` and the quick start
switch to the CPU on their own, and `eval.py --backend hf` takes
`--device cpu`.

**1. Clone the repository**

```bash
git clone https://github.com/oteomamo/SALT.git
cd SALT
```

**2. Create the environment**

With conda:

```bash
conda env create -f environment.yml
conda activate salt
```

Or with venv:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**3. Install SALT in editable mode**

```bash
pip install -e .
```

This also installs the four console commands: `salt` (one-shot compression,
see [Usage](usage.md)), `saltChat` (interactive chat, see
[Chatbot mode](chatbot.md)), `saltServe` (persistent serving, see
[Serving](serving.md)) and `salt-mcp` (the MCP server, see
[MCP server](mcp.md)).

The first use of `salt`, `saltChat` or `salt-mcp` downloads the encoder,
about 130 MB. After that it is read from this machine, and all three work
without the internet.

The scoring script `eval.py` and one of the dataset downloads use four
more packages, two of them under the GPL. They come with
`requirements.txt`, and none of the four commands needs them. An install
that left that file out gets them with `pip install -e ".[eval]"`.

**4. Authenticate with Hugging Face** - the eval model
(`meta-llama/Llama-3.1-8B-Instruct`) is gated:

```bash
hf auth login
```

Or skip the CLI and export the token directly: `export HF_TOKEN=hf_...`.

**5. (Optional) vLLM backend.** `eval.py` defaults to vLLM,
`saltChat --backend vllm` uses it for prefix caching, and `saltServe`
launches a persistent model server with it. Install it into the `salt`
env through the package's extra, which pins vLLM 0.19.1 to the
transformers release it was tested with:

```bash
pip install -e ".[vllm]"
```

The extra also installs a small server package at a version that keeps
the routes healthy next to newer fastapi releases. Skip this and run `eval.py --backend hf` for a portable run
that needs no vLLM. `saltChat` already defaults to its HF backend.
`saltServe` can also run a vLLM installed in a separate environment
through `--vllm-bin`.

**6. (Optional) MCP server.** `salt-mcp` puts SALT behind the Model
Context Protocol, so a chat program or an editor remembers across chats
and can ask a long file a question. Install the extra:

```bash
pip install -e ".[mcp]"
```

Then point a client at the `salt-mcp` command, see
[MCP server](mcp.md). It needs no GPU. The same extra lets `saltChat` use
the tools of MCP servers, see [Tools](tools.md).

> `bash scripts/setup_env.sh` does steps 2–3 in one shot (add `WITH_VLLM=1` to
> include vLLM).
