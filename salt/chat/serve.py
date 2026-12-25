# -*- coding: utf-8 -*-
"""saltServe: launch a persistent vllm serve process for saltChat.

Resolves a registered model and execs ``vllm serve`` so the server owns the
model and its prefix cache outlives every saltChat run. The server is a
foreground process in its own terminal - saltChat never manages its
lifecycle, it only connects. ``--vllm-bin`` points at another environment's
vllm binary, so the server can run whichever vLLM release fits the GPU
while the SALT environment stays pinned. ``--gpu 0,1`` spreads one model's
weights across several cards (tensor parallel), for a model too big for one
card or a box whose first card also drives the display.
"""

import argparse
import errno
import math
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
from urllib.parse import urlsplit

from salt.chat.registry import (RegistryError, list_models,
                                missing_weights, resolve_model)
from salt.chat.support import read_config


def compute_capability(gpu_index):
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap",
             "--format=csv,noheader", "-i", str(gpu_index)],
            capture_output=True, text=True, timeout=10)
        return float(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


def card_gib(gpu_index):
    """(all, free) memory of a card, the driver's own part left out."""
    out = subprocess.run(
        ["nvidia-smi", "--format=csv,noheader,nounits", "-i", str(gpu_index),
         "--query-gpu=memory.total,memory.reserved,memory.free"],
        capture_output=True, text=True, timeout=10)
    total, reserved, free = map(float, out.stdout.split(","))
    return (total - reserved) / 1024, free / 1024


def resolve_dtype(dtype, cap):
    # bfloat16 is hard-unsupported below compute capability 8.0 on every
    # vLLM release; the server would refuse to start
    if dtype == "bfloat16" and cap is not None and cap < 8.0:
        return "float16"
    return dtype


def parse_gpu_list(spec):
    """--gpu is one index or a comma list: '0' or '0,1'. Returns the indices
    in order (strings, ready for CUDA_VISIBLE_DEVICES), or None when unset.
    Raises ValueError on a non-index token so a typo fails loudly instead of
    quietly hiding a card."""
    if spec is None:
        return None
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        return None
    for p in parts:
        if not p.isdigit():
            raise ValueError(
                f"--gpu takes GPU indices like 0 or 0,1, not {p!r}")
    if len(set(parts)) != len(parts):
        # a repeat would set tensor-parallel size above the real card count
        # and point two ranks at one card
        raise ValueError(f"--gpu repeats a GPU index: {spec!r}")
    return parts


def installed_gpus():
    """The indices nvidia-smi lists, or None when it cannot be asked."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=True)
        return [int(i) for i in out.stdout.split()]
    except Exception:
        return None


def check_gpus(gpus):
    """Raises ValueError for a --gpu index this machine does not have."""
    have = installed_gpus() if gpus else None
    gone = [g for g in gpus or [] if have and int(g) not in have]
    if gone:
        raise ValueError(f"--gpu {','.join(gpus)}: this machine has no GPU "
                         f"{gone[0]}. The ones it has: "
                         f"{', '.join(map(str, have))}")


def port_in_use(host, port):
    """Whether something listens there. Asked before the launch, because
    two vLLM servers would share the port and split the requests."""
    try:
        with socket.socket(socket.AF_INET6 if ":" in host
                           else socket.AF_INET) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((host, port))
    except OSError as exc:
        return exc.errno == errno.EADDRINUSE
    return False


def server_root(url):
    return url.rstrip("/").removesuffix("/v1")


def server_session(url):
    """An HTTP session for a model server. A proxy for the web cannot
    reach this machine's own one, so it is left out there."""
    import requests
    http, at = requests.Session(), urlsplit(url)
    http.trust_env = at.scheme != "http" or at.hostname not in (
        "127.0.0.1", "0.0.0.0", "localhost", "::1")
    return http


def model_cards(answer):
    """The models a server lists under /v1/models, none in other JSON."""
    rows = answer.get("data") if isinstance(answer, dict) else None
    return ([c for c in rows if isinstance(c, dict)]
            if isinstance(rows, list) else [])


def default_gpu_mem_util(gpus, single=0.90):
    """vLLM applies one utilization to every card in a tensor-parallel group.
    With several cards, cap at 0.80 so each keeps room for the machine's own
    use and (on the last card) saltChat's BGE encoder; a lone card keeps the
    launcher's usual headroom."""
    return 0.80 if (gpus and len(gpus) > 1) else single


def probe_gpu(gpus):
    """The card whose compute capability decides the served dtype: the first
    listed one, else whatever CUDA_VISIBLE_DEVICES points at, else card 0."""
    if gpus:
        return int(gpus[0])
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    first = vis.split(",")[0].strip()
    if first:
        # nvidia-smi -i accepts GPU-<uuid> and MIG ids directly
        return int(first) if first.isdigit() else first
    return 0 if not vis else None


def caches_every_token(config):
    """Whether each layer keeps each token at full size, as the sum in
    memory_hint takes for granted."""
    kinds = config.get("layer_types") or ["full_attention"]
    sliding = (config.get("use_sliding_window", True)
               and config.get("sliding_window"))
    return ("num_key_value_heads" in config and not sliding
            and set(kinds) == {"full_attention"}
            and not re.search("mamba|kv_lora", " ".join(config)))


def memory_hint(cfg, gpus, gpu_mem_util, max_model_len=0):
    """One line on why vLLM may not find the memory it needs, else None.
    Either something else holds it, or the window is too long, because
    vLLM keeps room for one conversation of that length. Then the line
    names a --max-model-len that fits, where the config allows a guess."""
    try:
        return _memory_hint(cfg, gpus, gpu_mem_util, max_model_len)
    except Exception:
        return None


def _memory_hint(cfg, gpus, gpu_mem_util, max_model_len):
    from salt.agents.provision import GIB, RESERVE_GIB, model_facts
    memory = {gpu: card_gib(gpu) for gpu in gpus or [probe_gpu(None)]}
    for gpu, (total, free) in memory.items():
        if free < gpu_mem_util * total:
            return (f"{cfg['alias']} asks for {gpu_mem_util * total:.1f} GiB "
                    f"of GPU {gpu}, which has {free:.1f} GiB free. Stop what "
                    f"else uses it, pick another card with --gpu, or ask for "
                    f"less with --gpu-mem-util")
    config, facts = read_config(cfg["path"]), model_facts(cfg)
    if not facts or not caches_every_token(config) or (
            config.get("dtype") or config.get("torch_dtype")) == "float32":
        return None
    cards = len(memory)
    room = cards * gpu_mem_util * min(total for total, _ in memory.values())
    fixed = facts.weights_gib + cards * RESERVE_GIB
    window = max_model_len or facts.max_position
    need = fixed + facts.kv_gib(window)
    if need <= room:
        return None
    fits = int((room - fixed) * GIB / facts.kv_bytes_per_token) // 1024 * 1024
    if fits <= 0:
        return (f"{cfg['alias']} needs about {fixed:.1f} GiB of GPU memory "
                f"just to load, and it may use {room:.1f} GiB.")
    return (f"{cfg['alias']} needs about {need:.1f} GiB of GPU memory to "
            f"hold a conversation of {window} tokens, and it may use "
            f"{room:.1f} GiB. A length that should fit: "
            f"--max-model-len {min(fits, facts.max_position)}")


def build_cmd(vllm_bin, cfg, host, port, dtype, gpu_mem_util, gpus,
              max_model_len, extra, tokenizer=None):
    """The ``vllm serve`` argv. Several cards add --tensor-parallel-size so
    vLLM shards the weights across them; one card adds nothing (the flag
    defaults to 1). A tokenizer directory adds --tokenizer. Left alone,
    vLLM lets every website a browser has open call the server, so only
    this machine's own pages are named. Everything in ``extra`` is appended
    unchanged and last, so a passed --no-enable-prefix-caching, --tokenizer
    or --allowed-origins wins."""
    cmd = [vllm_bin, "serve", cfg["path"],
           "--served-model-name", cfg["alias"],
           "--enable-prompt-tokens-details",
           "--host", host,
           "--port", str(port),
           "--dtype", dtype,
           "--gpu-memory-utilization", str(gpu_mem_util)]
    if gpus and len(gpus) > 1:
        cmd += ["--tensor-parallel-size", str(len(gpus))]
    if max_model_len:
        cmd += ["--max-model-len", str(max_model_len)]
    if tokenizer:
        cmd += ["--tokenizer", tokenizer]
    return cmd + ["--allowed-origins", '["http://localhost"]',
                  "--enable-prefix-caching"] + list(extra)


def build_env(base_env, gpus, vllm_bin=None):
    """A copy of base_env with the card selection pinned. PCI order makes
    --gpu N mean the card nvidia-smi (and the capability probe) call N.
    A vllm_bin puts its directory, and its symlink target's, first on
    PATH, so the tools of the environment it comes from are found."""
    env = dict(base_env)
    if gpus:
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = ",".join(gpus)
    if vllm_bin:
        head = [os.path.dirname(os.path.abspath(vllm_bin)),
                os.path.dirname(os.path.realpath(vllm_bin))]
        rest = env.get("PATH", os.defpath).split(os.pathsep)
        env["PATH"] = os.pathsep.join(dict.fromkeys(head + rest))
    return env


def build_parser():
    ap = argparse.ArgumentParser(
        prog="saltServe",
        description="Launch a persistent vllm serve process for a "
                    "registered saltChat model. Everything after -- is "
                    "passed to vllm serve unchanged.")
    ap.add_argument("model", nargs="?", default=None,
                    help="registered alias or HF id (default: the single "
                         "registered model)")
    ap.add_argument("--host", default="127.0.0.1",
                    help="bind address (default 127.0.0.1, this machine only)")
    ap.add_argument("--port", type=int, default=8000,
                    help="listen port (default 8000)")
    ap.add_argument("--gpu", default=None,
                    help="GPU index or comma list in PCI bus order (the same "
                         "numbering nvidia-smi shows): --gpu 0 or --gpu 0,1. "
                         "Several cards tensor-parallel the model's weights "
                         "across them.")
    ap.add_argument("--gpu-mem-util", type=float, default=None,
                    help="fraction of EACH card's memory the server claims "
                         "(default 0.80 with several GPUs, else 0.90; the "
                         "same value applies to every card in the group)")
    ap.add_argument("--max-model-len", type=int, default=0,
                    help="cap the context window (0 = the model's own)")
    ap.add_argument("--vllm-bin", default=None,
                    help="vllm executable to run (default: the vllm next "
                         "to saltServe, then PATH); point it at another "
                         "environment's vllm to serve with a different "
                         "vLLM release")
    return ap


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1:]
    args = build_parser().parse_args(argv)

    if not 1 <= args.port <= 65535:
        sys.exit("--port must be in 1..65535")
    try:
        gpus = parse_gpu_list(args.gpu)
        check_gpus(gpus)
    except ValueError as exc:
        sys.exit(str(exc))
    gpu_mem_util = (args.gpu_mem_util if args.gpu_mem_util is not None
                    else default_gpu_mem_util(gpus))
    if not (math.isfinite(gpu_mem_util) and 0 < gpu_mem_util <= 1):
        sys.exit("--gpu-mem-util must be in (0, 1]")
    if args.max_model_len < 0:
        sys.exit("--max-model-len must be >= 0 (0 = the model's own window)")

    try:
        if args.model:
            cfg = resolve_model(args.model)
        else:
            models = list_models()
            if len(models) != 1:
                known = (", ".join(m["alias"] for m in models)
                         or "none registered")
                sys.exit(f"Pick a model to serve (registered: {known}), "
                         f"e.g. saltServe <alias>")
            cfg = models[0]
    except RegistryError as exc:
        sys.exit(str(exc))
    if not cfg.get("downloaded"):
        sys.exit(missing_weights(cfg))

    if args.vllm_bin:
        vllm_bin = os.path.expanduser(args.vllm_bin)
        if not (os.path.isfile(vllm_bin) and os.access(vllm_bin, os.X_OK)):
            sys.exit(f"{vllm_bin} is not an executable vllm binary")
    else:
        # prefer the env saltServe itself runs from, so an unactivated env
        # still finds its own vllm; PATH is the fallback
        sibling = os.path.join(os.path.dirname(sys.executable), "vllm")
        if os.path.isfile(sibling) and os.access(sibling, os.X_OK):
            vllm_bin = sibling
        else:
            vllm_bin = shutil.which("vllm")
        if vllm_bin is None:
            sys.exit("no vllm found next to saltServe or on PATH - install "
                     "the optional vLLM backend (Installation step 5), or "
                     "point --vllm-bin at another environment's vllm")
    if not re.search("--(port|host|uds)", " ".join(extra)) and port_in_use(
            args.host, args.port):
        sys.exit(f"port {args.port} is taken, something already listens "
                 f"there. Stop it, or pick another port with --port")

    dtype = cfg.get("dtype", "bfloat16")
    cap = compute_capability(probe_gpu(gpus))
    served_dtype = resolve_dtype(dtype, cap)
    if served_dtype != dtype:
        print(f"note: this GPU predates bfloat16 support - serving "
              f"{cfg['alias']} in float16")
    elif dtype == "bfloat16" and cap is None:
        print("note: could not detect the GPU's compute capability - if "
              "the server rejects bfloat16, add: -- --dtype float16")
    # an engine option after -- may change any number in that sum
    if not re.search("model.len|memory|parallel|quantiz", " ".join(extra)):
        hint = memory_hint(cfg, gpus, gpu_mem_util, args.max_model_len)
        if hint:
            print(f"note: {hint}")

    from salt.chat.tokload import engine_tokenizer
    cmd = build_cmd(vllm_bin, cfg, args.host, args.port, served_dtype,
                    gpu_mem_util, gpus, args.max_model_len, extra,
                    engine_tokenizer(cfg["path"]))
    env = build_env(os.environ.copy(), gpus,
                    vllm_bin if args.vllm_bin else None)

    at = f"[{args.host}]" if ":" in args.host else args.host
    print(f"Serving {cfg['alias']} ({cfg['hf_id']}) at "
          f"http://{at}:{args.port} - Ctrl-C stops the server")
    if gpus and len(gpus) > 1:
        print(f"Sharding the weights across GPUs {','.join(gpus)} "
              f"(tensor parallel), {gpu_mem_util:g} of each card")
    print(" ".join(shlex.quote(c) for c in cmd))
    sys.stdout.flush()
    os.execvpe(cmd[0], cmd, env)


if __name__ == "__main__":
    main()
