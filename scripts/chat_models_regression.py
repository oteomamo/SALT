# -*- coding: utf-8 -*-
"""Regression harness for chat model loading.

CPU only, no model weights. Asserts:

  1. The tokenizer loader keeps what AutoTokenizer gives when it encodes
     a chat-rendered probe exactly as tokenizer.json does, and otherwise
     loads tokenizer.json itself, on tokenizers built here: a plain config,
     extra special tokens written as a list, the TokenizersBackend class,
     and a Llama label over a byte-level tokenizer. A tokenizer it
     substitutes hands the model input ids and an attention mask only.
  2. The vLLM engine's tokenizer, on the same fixtures: none for a
     tokenizer the loader keeps or cannot make faithful, or one that
     ships its own code, otherwise a directory outside the snapshot whose
     config names PreTrainedTokenizerFast and which encodes and decodes
     as tokenizer.json does. It lives in the registry entry for a
     registered model, is kept while current and rebuilt when stale.
  3. Every registered model's tokenizer stays faithful to its
     tokenizer.json, with any fallback named, and the vLLM engine gets a
     corrected tokenizer exactly when the loader fell back (SKIP when none
     has weights here). The models it could not test are named.
  4. The HF runner also stops at the tokenizer's end token: generate gets
     the union of the model's stop ids and the tokenizer's only when the
     tokenizer's id is missing, and nothing extra when they agree. The
     reply keeps the spaces the model wrote, also under a tokenizer that
     asks for the one in front of a full stop to be removed.
  5. The HF runner names the dtype the way the installed transformers
     reads it: torch_dtype before 4.56, dtype from 4.56 on.
  6. Without a GPU the chat starts on the CPU and says so, the in-process
     vLLM engine is refused with the reason, and a device named on the
     command line is still the one it asks for. A --gpu that is not there
     ends in a sentence.
  7. A reply that fills its limit without an end token is told from one
     that ended by itself, on the HF runner and on a served one, and
     --max-new-tokens reaches the model at launch and after a switch,
     which also starts a new measure of its tokens per word.
  8. An encoder whose files are all on this machine is read without one
     request, and a copy with a file missing is completed online. The
     table of the token counter waits for the first count, and its
     download has a time limit.
  9. --add fetches the weights of a repo in one form, .safetensors files
     before .bin files, and none of the copies for other programs. Weights
     that did not arrive, or only in part, are refused with the reason and
     register nothing, a cached copy that lacks its README registers
     offline, and a model that lost a part is not called ready. A name
     the hub does not know is not called gated.
 10. The command printed for missing weights, by saltChat, /model,
     saltServe and a roster, brings them back under the same alias and
     keeps the settings edited in the entry, all but a named dtype. A
     weights folder placed by hand is ready and --add leaves it alone, and
     an entry that cannot be read is named with the reason.
 11. --add takes the path of a model folder, links to it without a
     download, and names what a folder it refuses lacks.
 12. --remove deletes the entry of a model and says where its files stay.
     It deletes no download and no folder placed by hand.
 13. A chat template that refuses a system message gets its text at the top
     of the first user message, and any other renders as it always did. A
     model without a template is named once, and its plain format reply
     ends where the model opens the next turn, on all three backends.
 14. The two suites on a GPU test the smallest registered chat model that
     has weights, in the window the card has room for, and exit with code
     77 and one line when there is none.
 15. A generation setting in an entry that the backend does not read is
     named in one line when the model loads, and nothing is said of those
     it does read.
 16. A Ctrl-C reaches saltChat and never the in-process vLLM engine it
     started, and one that comes while the engine loads ends the load and
     its process. /model with the active name loads a stopped engine
     again, unloading leaves no process, thread or crash report, and
     leaving the chat unloads its model.
 17. Python code that a model brings along does not run, and nothing asks
     about it, on either backend and in eval.py. The refusal names
     --trust-remote-code, which lets it run and reaches every loader.
 18. What a failed load had put on the card is gone before the previous
     model is loaded again, and unloading a model also drops the error of
     its last turn, whose traceback holds it, and waits for a reply that a
     second Ctrl-C left behind.
 19. When the in-process vLLM engine does not start because the model's
     window is too long for the card, the last line names a
     --max-model-len that fits. A card that was full already is named
     instead.
 20. A server is found by its address with or without http:// or /v1 and
     past a proxy set for the web. One that is not there, goes away
     between two replies or in the middle of one is reported in a sentence
     that names the command, and stays the kind of error a retry looks
     for. --max-model-len says so where it does nothing.

Usage:
    python scripts/chat_models_regression.py
"""

import asyncio
import contextlib
import importlib.util
import io
import json
import multiprocessing
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from http.server import (BaseHTTPRequestHandler, HTTPServer,
                         ThreadingHTTPServer)
from multiprocessing import resource_tracker
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if not __debug__:
    sys.exit("this harness is assert-based - run it without python -O")

import huggingface_hub
import requests
import torch
import transformers
from huggingface_hub.errors import (GatedRepoError, LocalEntryNotFoundError,
                                    RepositoryNotFoundError)
from huggingface_hub.utils import filter_repo_objects
from tokenizers import (Tokenizer, decoders, models, pre_tokenizers,
                        trainers)
from transformers import (AutoTokenizer, PreTrainedTokenizerFast,
                          dynamic_module_utils)

import _gpu_model
from salt.chat import runner as runner_mod
from salt.agents import provision
from salt.agents.roster import (RosterEntry, RosterError, load_roster, probe,
                                probe_guided)
from salt.agents.worker import is_connection_error, is_read_timeout
from salt.chat import (cli, registry, runner_serve, runner_vllm, serve,
                       support, tokload)
from salt.chat.registry import fetch_config, list_models
from salt.chat.runner import (NEXT_SPEAKER, ChatRunner, dtype_keyword,
                              eos_union, render_prompt, until_next_speaker)
from salt.chat.runner_serve import VLLMServeChatRunner
from salt.chat.runner_vllm import VLLMChatRunner
from salt.chat.tokload import (PROBE, engine_tokenizer, faithful,
                               load_tokenizer, resolve_tokenizer)
from salt.engine import compressor

transformers.logging.set_verbosity_error()
transformers.logging.disable_progress_bar()

SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
CHATML = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n"
          "{{ m['content'] }}<|im_end|>\n{% endfor %}"
          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
BASE = {"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>",
        "bos_token": None, "unk_token": None, "model_max_length": 4096}
FIXTURES = {
    "plain": {"tokenizer_class": "PreTrainedTokenizerFast",
              "chat_template": CHATML},
    "listed": {"tokenizer_class": "PreTrainedTokenizerFast",
               "chat_template": CHATML,
               "extra_special_tokens": ["<|im_start|>", "<|im_end|>"]},
    "backend": {"tokenizer_class": "TokenizersBackend"},
    "llama": {"tokenizer_class": "LlamaTokenizerFast",
              "chat_template": CHATML, "bos_token": "<|endoftext|>",
              "add_bos_token": True},
}
WARNING = "does not reproduce its tokenizer.json"
AUTO_MAP = {"AutoTokenizer": [None, "tokenization_custom.CustomTokenizerFast"]}
CUSTOM = ("from transformers import PreTrainedTokenizerFast\n\n\n"
          "class CustomTokenizerFast(PreTrainedTokenizerFast):\n    pass\n")


def byte_level_bpe():
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=600, special_tokens=SPECIALS, show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    corpus = [m["content"] for m in PROBE] * 20 + [
        "the quick brown fox jumps over the lazy dog",
        "system user assistant"]
    tok.train_from_iterator(corpus, trainer)
    return tok


def build(root, name, spec):
    path = root / name
    path.mkdir()
    spec.save(str(path / "tokenizer.json"))
    cfg = {**BASE, **FIXTURES[name]}
    (path / "tokenizer_config.json").write_text(json.dumps(cfg))
    if "chat_template" not in cfg:
        (path / "chat_template.jinja").write_text(CHATML)
    return str(path)


def plain_outcome(path, spec):
    try:
        tok = AutoTokenizer.from_pretrained(path)
    except Exception as exc:
        return None, f"raised {type(exc).__name__}"
    return tok, "faithful" if faithful(tok, spec) else "unfaithful"


def check_fixture(path, name, spec):
    plain, how = plain_outcome(path, spec)
    tok, reason = resolve_tokenizer(path)
    assert faithful(tok, spec), f"{name}: loader result is unfaithful"
    assert tok.eos_token == "<|im_end|>", (name, tok.eos_token)
    if reason:
        assert sorted(tok("hello there")) == ["attention_mask", "input_ids"], (
            name, sorted(tok("hello there")))
    text = tok.apply_chat_template(PROBE, tokenize=False,
                                   add_generation_prompt=True)
    assert text.endswith("<|im_start|>assistant\n"), (name, text[-40:])
    if plain is None:
        assert reason and reason.startswith("AutoTokenizer failed"), (
            name, reason)
    elif how == "unfaithful":
        want = f"{type(plain).__name__} ids differ from tokenizer.json"
        assert reason == want, (name, reason)
    else:
        assert reason is None and type(tok) is type(plain), (
            name, reason, type(tok), type(plain))
        assert (tok(text, add_special_tokens=False).input_ids
                == plain(text, add_special_tokens=False).input_ids)
    print(f"  {name}: AutoTokenizer {how}, loader gives "
          f"{type(tok).__name__}" + (f" ({reason})" if reason else ""))


def check_warns_once(path):
    kept = tokload.faithful
    tokload.faithful = lambda tok, spec: False
    try:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            tok, reason = resolve_tokenizer(path)
            load_tokenizer(path)
            load_tokenizer(path)
    finally:
        tokload.faithful = kept
    assert reason == "unfaithful", reason
    assert out.getvalue().count(WARNING) == 1, out.getvalue()


def snapshot(path):
    return {n: Path(path, n).read_bytes() for n in sorted(os.listdir(path))}


def check_engine_dir(out, spec):
    config = json.loads(Path(out, "tokenizer_config.json").read_text())
    assert config["tokenizer_class"] == "PreTrainedTokenizerFast", config
    assert not isinstance(config.get("extra_special_tokens"), list), config
    tok = AutoTokenizer.from_pretrained(out)
    assert faithful(tok, spec), f"{out}: the engine tokenizer is unfaithful"
    ids = spec.encode(PROBE[2]["content"], add_special_tokens=False).ids
    assert (tok.decode(ids, clean_up_tokenization_spaces=False)
            == spec.decode(ids)), tok.decode(ids)


def own_code(root, source):
    for name, where in (("code", "tokenizer_config.json"),
                        ("code-config", "config.json")):
        path = root / name
        shutil.copytree(source, path)
        (path / "tokenization_custom.py").write_text(CUSTOM)
        config = {"auto_map": AUTO_MAP}
        if where == "tokenizer_config.json":
            config = {**json.loads((path / where).read_text()), **config,
                      "tokenizer_class": "CustomTokenizerFast"}
        (path / where).write_text(json.dumps(config))
        yield str(path)


def check_engine(root, spec):
    kept = (tokload.CACHE_DIR, registry.MODELS_DIR, tokload.faithful,
            tokload.resolve_tokenizer)
    tokload.CACHE_DIR = str(root / "cache")
    registry.MODELS_DIR = root / "models"
    needed = []
    try:
        for name in FIXTURES:
            path = str(root / name)
            before = snapshot(path)
            out = engine_tokenizer(path)
            assert snapshot(path) == before, f"{name}: the snapshot changed"
            if resolve_tokenizer(path)[1] is None:
                assert out is None, (name, out)
                continue
            needed.append(name)
            assert out.startswith(tokload.CACHE_DIR + os.sep), out
            check_engine_dir(out, spec)
            inode = os.stat(out).st_ino
            assert engine_tokenizer(path) == out
            assert os.stat(out).st_ino == inode, (
                f"{name}: rebuilt while current")
            Path(out, "tokenizer_config.json").write_text("{}")
            assert engine_tokenizer(path) == out
            check_engine_dir(out, spec)
        assert needed, "no fixture needed an engine tokenizer"
        source = root / needed[0]
        before = snapshot(source)
        entry = root / "models" / "zz"
        entry.mkdir(parents=True)
        os.symlink(source, entry / "weights")
        out = engine_tokenizer(str(entry / "weights"))
        assert out == str(entry / "tokenizer"), out
        check_engine_dir(out, spec)
        assert snapshot(source) == before
        assert engine_tokenizer(str(root / "missing")) is None
        calls = []
        tokload.resolve_tokenizer = lambda path: (
            calls.append(path) or (None, "AutoTokenizer failed (stub)"))
        cached = sorted(os.listdir(tokload.CACHE_DIR))
        for path in own_code(root, source):
            assert engine_tokenizer(path) is None, path
        assert not calls and sorted(os.listdir(tokload.CACHE_DIR)) == cached
        assert engine_tokenizer(str(source)) and calls == [str(source)]
        tokload.resolve_tokenizer = kept[3]
        tokload.faithful = lambda tok, spec: False
        assert engine_tokenizer(str(source)) is None
    finally:
        (tokload.CACHE_DIR, registry.MODELS_DIR, tokload.faithful,
         tokload.resolve_tokenizer) = kept
    return needed


def check_fixtures():
    spec = byte_level_bpe()
    with tempfile.TemporaryDirectory() as tmp:
        for name in FIXTURES:
            check_fixture(build(Path(tmp), name, spec), name, spec)
        check_warns_once(str(Path(tmp) / "plain"))
        needed = check_engine(Path(tmp), spec)
    print(f"1. fixtures: {len(FIXTURES)} tokenizers faithful under "
          f"transformers {transformers.__version__}, an unfaithful one "
          f"warns once")
    print(f"2. engine tokenizer: none for a kept or unfaithful tokenizer or "
          f"one that ships its own code, a corrected directory for "
          f"{', '.join(needed)}, in the registry entry when registered, the "
          f"snapshot untouched, rebuilt when stale")


def check_registered():
    entries = [m for m in list_models() if m.get("downloaded")]
    untested = [f"{m['alias']} (no weights)" for m in list_models()
                if m not in entries]
    untested += [f"{alias} (cannot be read)"
                 for alias, _ in registry.broken_entries()]
    if untested:
        print(f"  not tested: {', '.join(untested)}")
    if not entries:
        print("3. registered models: SKIP (none has weights here)")
        return
    bad, engines = [], 0
    for m in entries:
        path = Path(m["path"])
        try:
            tok, reason = resolve_tokenizer(str(path))
        except Exception as exc:
            raise AssertionError(f"{m['alias']}: the tokenizer does not "
                                 f"load: {type(exc).__name__}: {exc}")
        engine = engine_tokenizer(str(path))
        assert (engine is None) == (reason in (None, "unfaithful")), (
            m["alias"], reason, engine)
        if not (path / "tokenizer.json").is_file():
            print(f"  {m['alias']}: {type(tok).__name__}, no tokenizer.json")
            continue
        spec = Tokenizer.from_file(str(path / "tokenizer.json"))
        ok = faithful(tok, spec)
        if not ok:
            bad.append(m["alias"])
        if engine:
            check_engine_dir(engine, spec)
            engines += 1
        print(f"  {m['alias']}: {type(tok).__name__}"
              + (f", fallback: {reason}" if reason else "")
              + ("" if ok else ", UNFAITHFUL")
              + (f", vLLM gets {engine}" if engine else ""))
    assert not bad, f"tokenizers unfaithful to tokenizer.json: {bad}"
    print(f"3. registered models: {len(entries)} tokenizers faithful, "
          f"{engines} handed to vLLM corrected")


class StubModel:
    def __init__(self, eos, reply=(3,)):
        self.generation_config = SimpleNamespace(eos_token_id=eos)
        self.seen = None
        self.reply = list(reply)

    def generate(self, **kwargs):
        self.seen = kwargs
        new = torch.tensor([self.reply[:kwargs["max_new_tokens"]]])
        for ids in (kwargs["input_ids"], *new.split(1, dim=-1)):
            kwargs["streamer"].put(ids)
        kwargs["streamer"].end()
        return torch.cat([kwargs["input_ids"], new], dim=-1)


def stub_runner(tokenizer, eos, reply=(3,), limit=4):
    runner = ChatRunner.__new__(ChatRunner)
    runner.cfg = {"alias": "stub", "gen": {"max_new_tokens": limit,
                                           "temperature": 0}}
    runner.tokenizer = tokenizer
    runner.model = StubModel(eos, reply)
    runner.input_device = "cpu"
    runner.max_input_len = None
    runner.said = "".join(runner.stream_chat(PROBE[:2]))
    return runner


def generate_kwargs(tokenizer, eos):
    return stub_runner(tokenizer, eos).model.seen


def check_eos():
    assert eos_union(5, 7) == [5, 7]
    assert eos_union([5, 6], 7) == [5, 6, 7]
    assert eos_union((5,), 7) == [5, 7]
    assert eos_union(None, 7) == [7]
    for same in ((5, 5), ([5, 6], 6), ([6, 5], 6), (5, None),
                 (None, None), ([5, 6], None)):
        assert eos_union(*same) is None, same

    tok = PreTrainedTokenizerFast(tokenizer_object=byte_level_bpe(),
                                  eos_token="<|im_end|>",
                                  pad_token="<|endoftext|>")
    tok.chat_template = CHATML
    end = tok.eos_token_id
    other = tok.convert_tokens_to_ids("<|endoftext|>")
    assert generate_kwargs(tok, other).get("eos_token_id") == [other, end]
    assert generate_kwargs(tok, None).get("eos_token_id") == [end]
    for own in ([end, other], end, [other, end]):
        assert "eos_token_id" not in generate_kwargs(tok, own), own

    tok.clean_up_tokenization_spaces = True
    wrote = "git add . && cd ..\npython ./run.py"
    said = stub_runner(tok, None, tok(wrote).input_ids, limit=99).said
    assert said == wrote, said
    print("4. stop ids: the tokenizer's end token joins the model's own "
          "only when missing, and a model that has it passes nothing new, "
          "with the spaces of a reply left as written")


class StubLoader:
    seen = None

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        cls.seen = kwargs
        return SimpleNamespace(eval=lambda: None, config=None,
                               get_input_embeddings=None, device="cpu")


def check_dtype():
    for version, want in (("4.55.2", "torch_dtype"), ("4.55.0", "torch_dtype"),
                          ("3.9.0", "torch_dtype"), ("4.56.0", "dtype"),
                          ("4.56.0.dev0", "dtype"), ("4.57.6", "dtype"),
                          ("5.0.0rc1", "dtype"), ("5.5.3", "dtype"),
                          ("5.17.0", "dtype")):
        assert dtype_keyword(version) == want, (version, want)

    kept = runner_mod.AutoModelForCausalLM, runner_mod.load_tokenizer
    runner_mod.AutoModelForCausalLM = StubLoader
    runner_mod.load_tokenizer = lambda path, trust: SimpleNamespace(
        pad_token="<pad>", eos_token="<eos>", model_max_length=None)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            ChatRunner({"alias": "stub", "hf_id": "stub/stub",
                        "path": "/nonexistent", "dtype": "float16"},
                       device="cpu")
    finally:
        runner_mod.AutoModelForCausalLM, runner_mod.load_tokenizer = kept
    want = dtype_keyword(transformers.__version__)
    other = {"dtype": "torch_dtype", "torch_dtype": "dtype"}[want]
    assert StubLoader.seen.get(want) is torch.float16, StubLoader.seen
    assert other not in StubLoader.seen, StubLoader.seen
    print(f"5. dtype: torch_dtype below transformers 4.56, dtype from it, "
          f"and this {transformers.__version__} load passes {want}")


class Loading(Exception):
    """Raised where the encoder would load, with the device it goes to."""


def check_no_gpu():
    def load(name, device):
        raise Loading(device)

    asked = []

    def start(card, *argv, cards=(0, 1)):
        def available():
            asked.append(os.environ.get("PYTORCH_NVML_BASED_CUDA_CHECK"))
            return card

        out = io.StringIO()
        with mock.patch.object(torch.cuda, "is_available", available), \
                mock.patch.object(serve, "installed_gpus", lambda: cards), \
                mock.patch.object(cli, "load_bge", load), \
                mock.patch.object(cli, "list_models", lambda: []), \
                mock.patch.object(cli, "resolve_model", lambda name: {
                    "alias": name, "downloaded": True}), \
                mock.patch.dict(os.environ), \
                contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(out):
            try:
                return cli.main(["--model", "m", *argv]), out.getvalue()
            except Loading as exc:
                return exc.args[0], out.getvalue()

    for backend in ("hf", "vllm-serve"):
        where, said = start(False, "--backend", backend)
        assert where == "cpu" and "No CUDA GPU found" in said, (where, said)
    code, said = start(False, "--backend", "vllm")
    assert code == 1 and "needs a CUDA GPU" in said, (code, said)
    assert asked[-1] == "1", "vLLM cannot fork its engine after this question"
    for argv, want in ((("--device", "cuda"), "cuda"),
                       (("--device", "cpu"), "cpu")):
        where, said = start(False, *argv)
        assert where == want and "No CUDA GPU" not in said, (argv, where)
    code, said = start(False, "--gpu", "1", cards=None)
    assert code == 1 and "--gpu names a CUDA GPU and none" in said, said
    code, said = start(False, "--gpu", "1", "--backend", "vllm", cards=None)
    assert code == 1 and "default backend runs on the CPU" in said, said
    for backend in ("hf", "vllm"):
        code, said = start(True, "--gpu", "0,5", "--backend", backend)
        assert code == 1 and "no GPU 5" in said and "0, 1" in said, said
    for cards in ((0, 1), None):
        where, said = start(True, "--gpu", "1", cards=cards)
        assert where == "cuda:1", (cards, where, said)
    where, said = start(True)
    assert where == "cuda" and "No CUDA GPU" not in said, (where, said)
    print("6. without a GPU: the chat starts on the CPU and says so, the "
          "in-process vLLM engine is refused, a named device is kept, and a "
          "--gpu that is not there is named")


class Lines:
    """An HTTP answer holding the stream of one served reply."""
    status_code = 200

    def __init__(self, reason):
        self.reason = reason

    def iter_lines(self):
        for piece, reason in (("half an", None), (" answer", self.reason)):
            yield b"data: " + json.dumps({"choices": [
                {"text": piece, "finish_reason": reason}]}).encode()
        yield b"data: [DONE]"

    def close(self):
        pass


def check_limit():
    ends = runner_mod.finish_reason
    assert ends([4, 5, 6], 3, [9]) == "length"
    assert ends([4, 5, 9], 3, [9]) == "stop"
    assert ends([4, 5], 3, [9]) == ends([], 3, []) == "stop"

    tok = PreTrainedTokenizerFast(tokenizer_object=byte_level_bpe(),
                                  eos_token="<|im_end|>",
                                  pad_token="<|endoftext|>")
    tok.chat_template = CHATML
    end = tok.eos_token_id
    for own in (None, end, [end]):
        for reply, want in (((5, 6, 7, 8, 5), "length"),
                            ((5, 6, 7, end), "stop"), ((5, end), "stop")):
            runner = stub_runner(tok, own, reply)
            assert (runner.finish_reason, runner.reply_limit) == (want, 4), (
                own, reply, runner.finish_reason)

    served = VLLMServeChatRunner.__new__(VLLMServeChatRunner)
    served.cfg, served.alias = {"alias": "stub", "gen": {}}, "stub"
    served.tokenizer, served.server_url = tok, "http://127.0.0.1:1"
    served.served_model, served.read_timeout = "stub", None
    for window, limit in ((None, 512), (100, 50)):
        served.max_input_len = window
        for reason in ("length", "stop"):
            served.http = SimpleNamespace(
                post=lambda *a, **kw: Lines(reason))
            asked = [{"role": "user", "content": "ab " * 200}]
            with contextlib.redirect_stdout(io.StringIO()):
                assert "".join(served.stream_chat(asked)) == "half an answer"
            assert (served.finish_reason, served.reply_limit) == (
                reason, limit), (served.finish_reason, served.reply_limit)

    entry = {"alias": "m", "gen": {"max_new_tokens": 512, "top_p": 0.9}}
    assert cli.with_reply_limit(entry, None) is entry
    assert cli.with_reply_limit(entry, 2048)["gen"] == {
        "max_new_tokens": 2048, "top_p": 0.9}
    assert entry["gen"]["max_new_tokens"] == 512
    assert cli.with_reply_limit({"alias": "m"}, 9)["gen"] == {
        "max_new_tokens": 9}
    seen = []

    def make(cfg, **opts):
        seen.append(cfg["gen"]["max_new_tokens"])
        return SimpleNamespace(alias=cfg["alias"], cfg=cfg,
                               unload=lambda: None)

    state = SimpleNamespace(runner=None, max_new_tokens=2048, device="cpu",
                            backend="hf", backend_opts={},
                            tokens_per_word=9.0)
    with mock.patch.object(cli, "make_runner", make), \
            mock.patch.object(cli, "warn_prompt_budget", lambda state: None), \
            mock.patch.object(cli, "resolve_model",
                              lambda name: dict(entry, alias=name)):
        cli.switch_model(state, "a")
        state.max_new_tokens = None
        cli.switch_model(state, "b")
    assert seen == [2048, 512], seen
    assert state.tokens_per_word == cli.TOKENS_PER_WORD_SEED
    said = io.StringIO()
    with contextlib.redirect_stderr(said):
        assert cli.main(["--model", "m", "--max-new-tokens", "0"]) == 1
    assert "--max-new-tokens" in said.getvalue(), said.getvalue()
    print("7. reply limit: a reply that fills it is told from one that ended "
          "by itself on both runners, and --max-new-tokens reaches the model "
          "at launch and after a switch")


class Unreachable(BaseHTTPRequestHandler):
    """Stands for every other machine, and notes who was called."""
    called = []

    def do_GET(self):
        self.called.append(self.path)
        self.send_error(404)

    do_HEAD = do_CONNECT = do_GET

    def log_message(self, *args):
        pass


START = """
import sys
from salt.engine import compressor
tok, model = compressor.load_bge("org/tiny", "cpu")
assert "tiktoken" not in sys.modules
assert len(set(tok("the lazy dog").input_ids)) >= 3
assert compressor.count_tokens("the lazy dog") is None
"""


def check_start():
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp, "models--org--tiny")
        copy = repo / "snapshots" / "1"
        (repo / "refs").mkdir(parents=True)
        (repo / "refs" / "main").write_text("1")
        PreTrainedTokenizerFast(
            tokenizer_object=byte_level_bpe()).save_pretrained(copy)
        (copy / "special_tokens_map.json").write_text("{}")
        transformers.BertModel(transformers.BertConfig(
            vocab_size=600, hidden_size=8, num_hidden_layers=1,
            num_attention_heads=1, intermediate_size=8)).save_pretrained(copy)

        nobody = HTTPServer(("127.0.0.1", 0), Unreachable)
        threading.Thread(target=nobody.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{nobody.server_port}"
        env = {k: v for k, v in os.environ.items()
               if not k.lower().endswith(("_offline", "_proxy"))}
        env.update(HF_ENDPOINT=url, HTTPS_PROXY=url, HF_HUB_CACHE=tmp,
                   HF_HUB_DISABLE_IMPLICIT_TOKEN="1", TIKTOKEN_CACHE_DIR=tmp,
                   PYTHONPATH=str(Path(__file__).resolve().parents[1]))
        ran = subprocess.run([sys.executable, "-c", START], env=env,
                             capture_output=True, text=True)
        nobody.shutdown()
        nobody.server_close()
        assert ran.returncode == 0, (Unreachable.called, ran.stderr[-2000:])
        assert all("openaipublic" in path for path in Unreachable.called), (
            Unreachable.called)

        asked, lost = [], []

        def read(name, local_files_only=False, **kw):
            asked.append(local_files_only)
            if lost and local_files_only:
                raise OSError("no file named model.safetensors")
            return mock.MagicMock()

        stub = SimpleNamespace(from_pretrained=read)
        with mock.patch.object(huggingface_hub.constants, "HF_HUB_CACHE",
                               tmp), \
                mock.patch.multiple(compressor, AutoTokenizer=stub,
                                    AutoModel=stub):
            for name in ("config.json", "tokenizer.json",
                         "tokenizer_config.json", "special_tokens_map.json"):
                (copy / name).rename(copy / "aside")
                compressor.load_bge("org/tiny", "cpu")
                (copy / "aside").rename(copy / name)
                assert asked == [False, False], (name, asked)
                asked.clear()
            compressor.load_bge("org/tiny", "cpu")
            lost.append("model.safetensors")
            compressor.load_bge("org/tiny", "cpu")
            assert asked == [True, True, True, False, False], asked

        with mock.patch.dict(os.environ, TIKTOKEN_CACHE_DIR=tmp), \
                mock.patch("requests.get", side_effect=OSError) as get:
            assert compressor._tiktoken.__wrapped__() is None
        assert max(get.call_args.kwargs["timeout"]) <= 60, get.call_args
    print("8. start: an encoder that is all here is read without a request, "
          "a copy with a hole is completed online, and the token table is "
          "fetched at the first count, with a time limit")


SPLIT = ["model.safetensors.index.json", "model-00001-of-00002.safetensors",
         "model-00002-of-00002.safetensors"]
BIN = ["pytorch_model.bin.index.json", "pytorch_model-00001-of-00002.bin",
       "pytorch_model-00002-of-00002.bin"]
# what each repo holds beside its config and README, and what --add fetches
REPOS = {
    "org/split": (SPLIT + ["original/consolidated.00.pth", "metal/model.bin",
                           "original/model.safetensors"], SPLIT),
    "org/single": (["model.safetensors", "pytorch_model.bin", "tf_model.h5",
                    "onnx/model.onnx", "onnx/model.onnx_data", "model.gguf"],
                   ["model.safetensors"]),
    "org/mistral": (SPLIT + ["consolidated.safetensors", "tekken.json"],
                    SPLIT + ["tekken.json"]),
    "org/native": (["consolidated.safetensors", "params.json"],
                   ["consolidated.safetensors", "params.json"]),
    "org/bin": (BIN + ["flax_model.msgpack", "rust_model.ot"], BIN),
    "org/gguf": (["model-Q4_K_M.gguf", "model-f16.gguf"], None),
    "org/adapter": (["adapter_model.safetensors", "training_args.bin"], None),
}


class Incomplete(LocalEntryNotFoundError):
    """What newer hub versions raise for a cached copy with a hole."""

    def __init__(self, path):
        super().__init__("the cached snapshot is incomplete: README.md")
        self.snapshot_path = path


@contextlib.contextmanager
def scratch_registry(root, download):
    """saltChat with its registry in a scratch folder, as run(*argv)."""
    def run(*argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = cli.main(list(argv))
        return code, out.getvalue()

    with mock.patch.object(huggingface_hub, "snapshot_download", download), \
            mock.patch.object(registry, "fetch_config", lambda hf_id: None), \
            mock.patch.object(registry, "MODELS_DIR", root / "models"):
        yield run


def check_add():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        fetched, gone, state = [], [], {}

        def snapshot(repo_id, ignore_patterns=None, **kw):
            folder = root / "hub" / repo_id
            names = ["config.json", "README.md"] + REPOS[repo_id][0]
            for name in filter_repo_objects(names,
                                            ignore_patterns=ignore_patterns):
                if name not in gone:
                    fetched.append(name)
                    (folder / name).parent.mkdir(parents=True, exist_ok=True)
                    (folder / name).write_text("x")
            if state.get("raise") is KeyboardInterrupt:
                raise KeyboardInterrupt
            if state.get("raise"):
                raise state["raise"](str(folder))
            return str(folder)

        with scratch_registry(root, snapshot) as run:
            for repo, (_, want) in REPOS.items():
                fetched.clear()
                code, said = run("--add", repo)
                got = sorted(set(fetched) - {"config.json", "README.md"})
                if want is None:
                    assert code == 1 and "no weights" in said, (
                        repo, code, said)
                    continue
                assert code == 0 and got == sorted(want), (repo, got, said)
            aliases = [m["alias"] for m in list_models()]
            assert aliases == ["bin", "mistral", "native", "single",
                               "split"], aliases
            assert all(m["downloaded"] for m in list_models())

            # the network went away after config.json, or half way through
            for lost, words in ((SPLIT, "no weights"),
                                (SPLIT[2:], "1 of the 2 weight files")):
                gone[:] = lost
                shutil.rmtree(root / "hub" / "org" / "split")
                code, said = run("--add", "org/split", "--alias", "again")
                assert code == 1 and words in said, (code, said)
                assert not (root / "models" / "again").exists()
            said = run("--list")[1]
            assert "org/split  [bfloat16, missing weights]" in said, said
            assert said.count("ready") == 4, said

            state["raise"] = Incomplete
            code, said = run("--add", "org/split", "--alias", "again")
            assert code == 1 and "1 of the 2 weight files" in said, said
            gone[:] = ["README.md"]
            assert run("--add", "org/split", "--alias", "again")[0] == 0
            assert registry.resolve_model("again")["downloaded"]
            state["raise"] = LocalEntryNotFoundError
            code, said = run("--add", "org/single", "--alias", "off")
            assert code == 1 and "Download failed" in said, said
            for error, words in ((RepositoryNotFoundError, "Check the name"),
                                 (GatedRepoError, "This repo is gated")):
                state["raise"] = lambda path: error(
                    "401 Client Error", response=mock.MagicMock())
                code, said = run("--add", "org/single", "--alias", "off")
                assert code == 1 and words in said, said
                assert said.count("Check the name") + said.count("gated") == 1
            state["raise"] = KeyboardInterrupt
            code, said = run("--add", "org/single", "--alias", "off")
            assert code == 1 and "goes on where it stopped" in said, said
            with mock.patch.object(registry, "fetch_config", fetch_config), \
                    mock.patch.object(huggingface_hub, "hf_hub_download",
                                      side_effect=KeyboardInterrupt):
                assert run("--add", "org/single", "--alias", "off") == (
                    code, said)
            assert not (root / "models" / "off").exists()
    print("9. --add: one form of the weights is fetched, whatever else a repo "
          "holds, missing or partial weights are refused and register "
          "nothing, and a cached copy without its README registers offline")


def model_folder(folder, *names, size=200):
    """A folder that looks like a model on disk."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_text("x" * size)
    (folder / "config.json").write_text(json.dumps({"model_type": "llama"}))
    return folder


@contextlib.contextmanager
def scratch_hub():
    """A scratch registry and download cache, as (their folder, run)."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(os.path.realpath(tmp))

        def snapshot(repo_id, **kw):
            return str(model_folder(cached(root, repo_id),
                                    "model.safetensors"))

        with scratch_registry(root, snapshot) as run:
            yield root, run


def cached(root, repo_id):
    return (root / "hub" / f"models--{repo_id.replace('/', '--')}"
            / "snapshots" / "main")


def said_by(call, *args):
    """What a call prints or ends the program with."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            call(*args)
        except (SystemExit, RosterError) as exc:
            print(exc)
    return out.getvalue()


def check_entries():
    with scratch_hub() as (root, run):
        entries = root / "models"
        command = "saltChat --add org/one --alias mine --force"
        unloaded = []
        state = SimpleNamespace(
            max_new_tokens=None, backend="hf", runner=SimpleNamespace(
                alias="other", unload=lambda: unloaded.append(1)))

        def settings(alias, **changes):
            path = entries / alias / "config.json"
            cfg = {**json.loads(path.read_text()), **changes}
            path.write_text(json.dumps(cfg))
            assert cfg.pop("registered_at") and cfg.pop("alias") == alias
            return cfg

        def roster(**where):
            path = root / "roster.json"
            path.write_text(json.dumps({"version": "salt-roster/1", "models": [
                {"name": "w", "alias": "mine", "role": "worker", **where}]}))
            return said_by(load_roster, str(path))

        spawn = {"spawn": {"gpu": "0"}}
        attach = {"server_url": "http://localhost:1"}
        assert run("--add", "org/one", "--alias", "mine")[0] == 0
        edited = settings("mine", dtype="float16", enforce_eager=True,
                          attn_implementation="eager",
                          gen={"temperature": 0, "chat_template_kwargs": {
                              "enable_thinking": False}})
        shutil.rmtree(root / "hub")
        for said in (run("--model", "mine")[1], said_by(serve.main, ["mine"]),
                     said_by(cli.switch_model, state, "mine"),
                     roster(**spawn), roster(**attach)):
            assert command in said, said
        assert not unloaded
        code, said = run(*shlex.split(command)[1:])
        assert code == 0 and settings("mine") == edited, said
        assert run("--list")[1].count("ready") == 1
        code, said = run("--add", "org/one", "--alias", "mine")
        assert code == 1 and command in said, said
        assert run(*shlex.split(command)[1:], "--dtype", "float32")[0] == 0
        assert settings("mine") == {**edited, "dtype": "float32"}
        assert run("--add", "org/two", "--alias", "mine", "--force")[0] == 0
        fresh = settings("mine")
        assert fresh["dtype"] == "bfloat16" and "enforce_eager" not in fresh
        assert fresh["gen"]["top_p"] == 0.9, fresh

        # a server that runs elsewhere needs no weights on this machine
        shutil.rmtree(root / "hub")
        model_folder(cached(root, "org/two"))
        assert "missing weights" in run("--list")[1]
        assert "--force" in roster(**spawn) and not roster(**attach)
        with mock.patch.object(cli, "load_bge", side_effect=Loading):
            started = False
            try:
                run("--model", "mine", "--backend", "vllm-serve")
            except Loading:
                started = True
        assert started, "a chat with a server asked for local weights"

        # weights in the entry itself, and a model in place of an entry
        placed = model_folder(entries / "hand" / "weights",
                              "model.safetensors")
        (entries / "hand" / "config.json").write_text(
            json.dumps({"hf_id": "org/one"}))
        whole = model_folder(entries / "whole", "model.safetensors")
        said = run("--list")[1]
        assert re.search(r"hand +org/one  \[bfloat16, ready\]", said), said
        assert re.search(r"whole +\[config.json .* no hf_id\]", said), said
        before = {p: p.read_bytes() for folder in (placed, whole)
                  for p in folder.iterdir()}
        for alias in ("hand", "whole"):
            code, said = run("--add", "org/one", "--alias", alias, "--force")
            assert code == 1 and "put there by hand" in said, said
        assert before == {p: p.read_bytes() for p in before}
        (placed / "model.safetensors").rename(placed / SPLIT[1])
        assert f"in the folder {placed}" in run("--model", "hand")[1]

        # an entry nobody can read is named, and can be written anew
        for text, reason in (("{oops", "Expecting property name"),
                             ("[]", "it names no hf_id")):
            (entries / "mine" / "config.json").write_text(text)
            said = run("--list")[1]
            assert f"mine   [config.json cannot be read: {reason}" in said, (
                said)
            code, said = run("--model", "mine")
            assert code == 1 and reason in said and "mine/" in said, said
        assert run(*shlex.split(command)[1:])[0] == 0
        assert run("--list")[1].count("ready") == 1
    print("10. registry entries: the printed command brings the weights back "
          "and keeps the settings, folders placed by hand count and are left "
          "alone, and an entry that cannot be read is named")


def check_local():
    with scratch_hub() as (root, run), mock.patch.object(
            huggingface_hub, "snapshot_download", side_effect=AssertionError):
        mine = model_folder(root / "My Model", "model.safetensors")
        code, said = run("--add", str(mine))
        assert code == 1 and "--alias" in said, said
        assert run("--add", os.path.relpath(mine) + "/",
                   "--alias", "own")[0] == 0
        own = registry.resolve_model("own")
        assert own["downloaded"] and own["hf_id"] == str(mine), own
        assert os.readlink(own["path"]) == str(mine)
        assert registry.resolve_model(str(mine)) == own
        assert run("--add", own["path"], "--alias", "own", "--force")[0] == 0
        assert os.readlink(own["path"]) == str(mine)
        said = said_by(cli.handle_command, f'/add "{mine}" --alias typed',
                       SimpleNamespace(backend="hf"))
        assert f"{mine} as 'typed'" in said, said
        for folder, words in (
                (root / "nothing", "no model folder"),
                (model_folder(root / "empty"), "no weights"),
                (model_folder(root / "part", SPLIT[2]),
                 "1 of the 2 weight files"),
                (model_folder(root / "lfs", "model.safetensors", size=130),
                 "git lfs pull"),
                (model_folder(root / "lfsbin", *BIN, size=130),
                 "git lfs pull")):
            code, said = run("--add", str(folder))
            assert code == 1 and words in said, said
        shutil.rmtree(mine)
        said = run("--model", "own")[1]
        assert f"in the folder {mine}" in said, said
        assert [m["alias"] for m in list_models()] == ["own", "typed"]
    print("11. a model in a local folder: --add takes its path, links to it "
          "without a download, and names what an unusable folder lacks")


def check_remove():
    with scratch_hub() as (root, run):
        entries = root / "models"
        for alias in ("one", "twin"):
            assert run("--add", "org/one", "--alias", alias)[0] == 0
        code, said = run("--remove", "org/one")
        assert code == 1 and "one, twin" in said, said
        denied = PermissionError(13, "Permission denied")
        with mock.patch.object(Path, "unlink", side_effect=denied), \
                mock.patch.object(os, "symlink", side_effect=denied):
            for argv in (("--remove", "one"),
                         ("--add", "org/one", "--alias", "new")):
                code, said = run(*argv)
                assert code == 1 and "Permission denied" in said, said
        (entries / "new").rmdir()
        for wrong in ("", "nobody", "..", "../models/twin"):
            assert run("--remove", wrong)[0] == 1, wrong
        assert said_by(run, "--remove", "one", "--add", "org/two") == "2\n"
        (entries / "twin" / "tokenizer").mkdir()
        (entries / "twin" / "config.json").write_text("{oops")
        code, said = run("--remove", "twin")
        assert code == 0 and f"{root}/hub/models--org--one\n" in said, said
        assert run("--remove", "Org/One")[0] == 0
        assert not list(entries.iterdir())
        assert (cached(root, "org/one") / "model.safetensors").exists()
        for _ in range(2):      # an editor's file does not hold the name
            assert run("--add", "org/one", "--alias", "one")[0] == 0
            (entries / "one" / "config.json~").write_text("")
            assert run("--remove", "one")[0] == 0

        placed = model_folder(entries / "hand" / "weights",
                              "model.safetensors")
        (entries / "hand" / "config.json").write_text(
            json.dumps({"hf_id": "org/one"}))
        whole = model_folder(entries / "whole", "model.safetensors")
        code, said = run("--remove", "hand")
        assert code == 0 and str(placed) in said, said
        assert run("--remove", "whole")[0] == 1
        assert [m["alias"] for m in list_models()] == []
        assert len(list(placed.iterdir())) == len(list(whole.iterdir())) == 2
    print("12. --remove takes an entry out by its name and says where the "
          "files stay, and deletes no weights, no download and no folder "
          "placed by hand")


REFUSES = ("{% if messages[0]['role'] == 'system' %}"
           "{{ raise_exception('System role not supported') }}{% endif %}"
           + CHATML)


class Rambler(StubModel):
    """Answers, then goes on as the next speaker until it is stopped."""

    def generate(self, **kwargs):
        kwargs["streamer"].put(kwargs["input_ids"])
        for token in self.reply * 500:
            if kwargs["stopping_criteria"][0].stop:
                break
            kwargs["streamer"].put(torch.tensor([token]))
        return super().generate(**kwargs)


class Engine:
    """The vLLM engine as far as one short reply needs it."""

    async def generate(self, prompt, params, request_id):
        self.params = params
        yield SimpleNamespace(
            outputs=[SimpleNamespace(text="hi", finish_reason="stop")],
            prompt_token_ids=prompt["prompt_token_ids"], num_cached_tokens=0)


def stops_sent(tok, chat):
    """The stop texts each vLLM backend asks for."""
    entry = {"alias": "stub", "gen": {}}
    sent = []
    served = VLLMServeChatRunner.__new__(VLLMServeChatRunner)
    served.cfg, served.tokenizer, served.server_url = entry, tok, "http://"
    served.served_model, served.read_timeout = "stub", None
    served.max_input_len = None
    served.http = SimpleNamespace(
        post=lambda *a, **kw: sent.append(kw["json"]) or Lines("stop"))
    list(served.stream_chat(chat))

    runner = VLLMChatRunner.__new__(VLLMChatRunner)
    runner.cfg, runner.alias, runner.tokenizer = entry, "stub", tok
    runner.max_input_len, runner._request_no = None, 0
    runner.engine, runner._loop = Engine(), asyncio.new_event_loop()
    thread = threading.Thread(target=runner._loop.run_forever)
    thread.start()
    with mock.patch.dict(sys.modules, {
            "vllm": SimpleNamespace(SamplingParams=dict),
            "vllm.inputs": SimpleNamespace(TokensPrompt=dict)}):
        assert list(runner.stream_chat(chat)) == ["hi"]
    runner._loop.call_soon_threadsafe(runner._loop.stop)
    thread.join()
    runner._loop.close()
    return sent[0].get("stop"), runner.engine.params["stop"]


def check_format():
    tok = PreTrainedTokenizerFast(tokenizer_object=byte_level_bpe(),
                                  eos_token="<|im_end|>",
                                  pad_token="<|endoftext|>")

    def rendered(chat):
        return tok.apply_chat_template(chat, tokenize=False,
                                       add_generation_prompt=True)

    rules, asked, said, again = PROBE
    top = {"role": "user", "content": rules["content"] + "\n\n"
           + asked["content"]}
    tok.chat_template = CHATML
    assert render_prompt(tok, PROBE) == (rendered(PROBE), True)
    assert stops_sent(tok, PROBE) == (None, None)
    tok.chat_template = REFUSES
    for kwargs in (None, {"enable_thinking": False}):
        assert render_prompt(tok, PROBE, kwargs) == (
            rendered([top, said, again]), True)
    assert render_prompt(tok, [rules, said, again]) == (
        rendered([{**top, "content": rules["content"]}, said, again]), True)
    assert render_prompt(tok, PROBE[1:]) == (rendered(PROBE[1:]), True)

    with tempfile.TemporaryDirectory() as tmp:
        for name, template, notes in (("own", CHATML, 0), ("none", None, 1),
                                      ("refuses", REFUSES, 0)):
            tok.chat_template = template
            tok.save_pretrained(Path(tmp, name))
            heard = "".join(said_by(load_tokenizer, str(Path(tmp, name)))
                            for _ in range(2))
            assert heard.count("no chat template") == notes, heard
            assert not notes or f"{name} has" in heard, heard
        try:
            made_up = load_tokenizer(str(model_folder(Path(tmp, "bare"))))
        except (TypeError, ValueError):
            made_up = None
        assert made_up is None, "a model without its tokenizer was loaded"

    tok.chat_template = None
    plain, used = render_prompt(tok, PROBE)
    assert not used and plain.startswith("system: "), plain
    assert stops_sent(tok, PROBE) == (list(NEXT_SPEAKER),) * 2
    for text, want in ((" Paris.\n\nuser: and Rome?", " Paris."),
                       ("a\n\nusers: b\nuser: c\n\nus", None),
                       ("\n\nsystem: x\n\nuser:", "")):
        for pieces in ([text], list(text), re.findall(".{1,4}", text, re.S)):
            assert "".join(until_next_speaker(pieces)) == (
                text if want is None else want), pieces
    runner = stub_runner(tok, None)
    runner.model = Rambler(None, tok(" Paris.\n\nuser: and Rome?\n\n"
                                     "assistant: Rome.\n\n").input_ids)
    assert "".join(runner.stream_chat(PROBE)) == " Paris."
    assert runner.finish_reason == "stop"
    print("13. chat format: a template without a system role gets that text "
          "in the first user message, and a model without a template is named "
          "once and stops at the next speaker on all three backends")


def check_pick():
    tok = PreTrainedTokenizerFast(tokenizer_object=byte_level_bpe(),
                                  eos_token="<|im_end|>")
    with scratch_hub() as (root, _), \
            mock.patch.object(support, "importable", return_value=True), \
            mock.patch.object(provision, "gpu_totals_gib",
                              return_value={0: 24.0}), \
            mock.patch("salt.agents.roster.gpu_free_fractions",
                       return_value={0: 0.98}) as free:

        def register(alias, gib, template=CHATML, window=4096):
            tok.chat_template = template
            weights = root / "models" / alias / "weights"
            tok.save_pretrained(weights)
            (weights / "config.json").write_text(json.dumps({
                "model_type": "llama", "num_hidden_layers": 2,
                "num_attention_heads": 2, "hidden_size": 8,
                "max_position_embeddings": window}))
            with open(weights / "model.safetensors", "wb") as f:
                f.truncate(int(gib * provision.GIB))    # takes no space
            (weights.parent / "config.json").write_text(
                json.dumps({"hf_id": f"org/{alias}"}))

        def pick(cuda=True):
            out, got = io.StringIO(), None
            with mock.patch("torch.cuda.is_available", return_value=cuda), \
                    contextlib.redirect_stdout(out):
                try:
                    cfg, cap, share = _gpu_model.pick_model(0)
                    got = cfg["alias"], cap, share
                except SystemExit as exc:
                    got = exc.code
            return got, out.getvalue()

        got, said = pick()
        assert got == 77 and "SKIP: no registered" in said, (got, said)
        register("vast", 40)
        got, said = pick()
        assert got == 77 and "SKIP: vast" in said, (got, said)
        register("wide", 15, window=10 ** 9)
        assert pick()[0] == ("wide", 8192, 0.72), pick()
        register("small", 2)
        register("base", 1, template=None)
        assert pick() == (("small", 0, 0.45),
                          "testing with small, window 4096\n"), pick()
        register("odd", 1)
        for name in ("tokenizer.json", "tokenizer_config.json"):
            (root / "models/odd/weights" / name).write_text("{")
        got, said = pick()
        assert got[0] == "small" and "left out: " in said, (got, said)
        assert "models/odd/weights" in said, said
        free.return_value = {0: 0.5}
        got, said = pick()
        assert got == 77 and "SKIP: card 0 is in use, 50% of it" in said, said
        got, said = pick(cuda=False)
        assert got == 77 and said == "SKIP: no CUDA device\n", (got, said)
    print("14. GPU suites: the smallest registered chat model with weights "
          "is tested, in a window the card holds, and without one they exit "
          "with code 77")


def check_settings():
    read = {"max_new_tokens": 9, "temperature": 0, "do_sample": False,
            "top_p": 0.5, "chat_template_kwargs": {}}
    with mock.patch.object(runner_mod, "ChatRunner"), \
            mock.patch.object(runner_vllm, "VLLMChatRunner"), \
            mock.patch.object(runner_serve, "VLLMServeChatRunner"):
        def said(backend, gen):
            return said_by(runner_mod.make_runner,
                           {"alias": "mine", "gen": gen}, "cpu", backend)

        for backend in ("hf", "vllm", "vllm-serve"):
            for gen in (read, {}, None):
                assert said(backend, gen) == "", (backend, gen)
            unread = "top_k, seed"
            if backend != "vllm-serve":
                unread = "response_format, " + unread
            note = said(backend, {**read, "response_format": {}, "top_k": 3,
                                  "seed": 1})
            assert note.count("\n") == 1 and f"'mine': {unread}. " in note, (
                backend, note)
    print("15. settings: what an entry sets and its backend does not read is "
          "named in one line when the model loads")


def engine_process(up, loads):
    worker = subprocess.Popen(["sleep", "60"]).pid if loads else 0
    os.write(up, worker.to_bytes(4, "big"))
    time.sleep(60)


class StubLLM:
    """vLLM's engine as far as its process goes: a child started by the
    thread that builds it, watched by a task that reports its end. While
    it waits for the child, vLLM drops a Ctrl-C and goes on, and the child
    has a worker that reads weights."""
    stuck, last, reports = False, None, []
    child = output_handler = None
    model_config = SimpleNamespace(max_model_len=4096)

    @classmethod
    def from_engine_args(cls, args):
        self = cls.last = cls()
        resource_tracker.ensure_running()
        ready, up = os.pipe()
        child = multiprocessing.get_context("fork").Process(
            target=engine_process, args=(up, cls.stuck))
        child.start()
        self.worker = int.from_bytes(os.read(ready, 4), "big")
        os.close(ready), os.close(up)
        self.child = child
        if cls.stuck:
            with contextlib.suppress(KeyboardInterrupt):
                child.join()
                raise RuntimeError("Engine core initialization failed.")
        with contextlib.suppress(RuntimeError):
            asyncio.get_running_loop()
            self.listen()
        return self

    def listen(self):
        if self.output_handler is None:
            self.output_handler = asyncio.ensure_future(self.watch())

    async def watch(self):
        while not self.errored:
            await asyncio.sleep(0.01)
        self.reports.append("EngineCore died unexpectedly")

    @property
    def errored(self):
        return not self.child.is_alive()

    async def generate(self, prompt, params, request_id):
        self.listen()
        if self.errored:
            raise ValueError("EngineCore encountered an issue.")
        yield SimpleNamespace(prompt_token_ids=[1], num_cached_tokens=0,
                              outputs=[SimpleNamespace(text="still here",
                                                       finish_reason="stop")])

    def shutdown(self):
        self.child.terminate()
        self.child.join()
        time.sleep(0.1)


def check_ctrl_c(tmp):
    tok = PreTrainedTokenizerFast(tokenizer_object=byte_level_bpe(),
                                  eos_token="<|im_end|>")
    tok.chat_template = CHATML
    entry = {"alias": "stub", "hf_id": "stub/stub", "path": "/nonexistent",
             "downloaded": True}
    state = SimpleNamespace(runner=None, max_new_tokens=None, device="cpu",
                            backend="vllm", backend_opts={})
    fake = {"vllm": SimpleNamespace(AsyncEngineArgs=SimpleNamespace,
                                    SamplingParams=SimpleNamespace),
            "vllm.inputs": SimpleNamespace(TokensPrompt=dict),
            "vllm.v1.engine.async_llm": SimpleNamespace(AsyncLLM=StubLLM)}

    def switch():
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.switch_model(state, "stub")
        return out.getvalue()

    def reply():
        return "".join(state.runner.stream_chat(
            [{"role": "user", "content": "x"}]))

    def ctrl_c(*pids):
        for pid in pids:
            os.kill(pid, signal.SIGINT)

    heard = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with mock.patch.dict(sys.modules, fake), \
                mock.patch.object(runner_vllm, "load_tokenizer",
                                  lambda path, trust: tok), \
                mock.patch.object(runner_vllm, "engine_tokenizer",
                                  lambda path: None), \
                mock.patch.object(cli, "warn_prompt_budget",
                                  lambda state: None), \
                mock.patch.object(cli, "resolve_model", lambda name: entry):
            switch()
            child = StubLLM.last.child
            ctrl_c(child.pid)
            child.join(1)
            assert child.is_alive() and reply() == "still here", (
                "the engine took the Ctrl-C")
            assert signal.SIGINT not in signal.pthread_sigmask(
                signal.SIG_BLOCK, ()), "saltChat no longer hears Ctrl-C"
            assert "already active" in switch()

            child.kill()
            child.join()
            try:
                raise AssertionError(reply())
            except RuntimeError as exc:
                assert "/model stub loads it again" in str(exc), exc
            assert "already active" not in switch()
            assert reply() == "still here"

            StubLLM.reports.clear()
            runner, child = state.runner, StubLLM.last.child
            runner.unload()
            assert not child.is_alive() and runner.dead
            assert runner._loop.is_closed(), "the event loop was left open"
            assert StubLLM.reports == [], StubLLM.reports
            runner.unload()

            StubLLM.stuck, state.runner = True, None
            before, old = threading.active_count(), StubLLM.last

            def press():
                while StubLLM.last is old or not StubLLM.last.child:
                    time.sleep(0.01)
                ctrl_c(StubLLM.last.child.pid, os.getpid())

            threading.Thread(target=press).start()
            since = time.monotonic()
            said = switch()
            assert time.monotonic() - since < 30, "the load went on"
            assert "stub did not load: KeyboardInterrupt" in said, said
            assert state.runner is None and "Reloading" not in said, said
            assert not StubLLM.last.child.is_alive()
            with contextlib.suppress(ProcessLookupError):
                for _ in range(50):
                    os.kill(StubLLM.last.worker, 0)
                    time.sleep(0.1)
                raise AssertionError("the engine's worker went on loading")
            assert threading.active_count() == before, threading.enumerate()

            state.device = "cuda:1"
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "7"}), \
                    mock.patch.object(runner_vllm, "memory_hint",
                                      side_effect=KeyboardInterrupt) as asked:
                assert "KeyboardInterrupt" in switch()
                assert os.environ["CUDA_VISIBLE_DEVICES"] == "7"
                assert asked.call_args[0][1] == ["1"], asked.call_args
            assert threading.active_count() == before, threading.enumerate()
    finally:
        signal.signal(signal.SIGINT, heard)

    for leaves in (None, SystemExit(143)):
        done = []
        runner = SimpleNamespace(alias="stub", max_input_len=None,
                                 unload=lambda: done.append("unloaded"))
        with mock.patch.object(cli, "make_runner", lambda *a, **kw: runner), \
                mock.patch.object(cli, "load_bge", lambda *a: (None, None)), \
                mock.patch.object(cli, "list_models", lambda: []), \
                mock.patch.object(cli, "resolve_model", lambda name: entry), \
                mock.patch.object(cli, "SESSIONS_DIR", Path(tmp) / "s"), \
                mock.patch.object(cli, "LEAVE_SIGNALS", ()), \
                mock.patch.object(cli, "leave_on_signals", lambda: None), \
                mock.patch.object(cli, "repl", mock.Mock(
                    side_effect=[leaves])), \
                contextlib.redirect_stdout(io.StringIO()) as said:
            try:
                cli.main(["--model", "stub", "--device", "cpu"])
            except SystemExit as exc:
                assert exc is leaves
        assert done == ["unloaded"], (leaves, done)
        assert "Session saved under" in said.getvalue(), said.getvalue()
    print("16. in-process vLLM: a Ctrl-C reaches the chat and not the engine, "
          "ends a load that is still going, a stopped engine is loaded again "
          "by its name, and leaving unloads it without a crash report")


def load_eval():
    spec = importlib.util.spec_from_file_location(
        "salt_eval", Path(cli.__file__).parents[2] / "eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_own_code(root):
    ran = root / "ran"
    note = f"open({str(ran)!r}, 'a').close()\n"
    config = Path(build(root, "plain", byte_level_bpe()))
    (config / "config.json").write_text(json.dumps({
        "model_type": "salt_own_arch",
        "auto_map": {"AutoConfig": "configuration_own.OwnConfig"}}))
    (config / "configuration_own.py").write_text(
        f"from transformers import PretrainedConfig\n{note}\n\n"
        f"class OwnConfig(PretrainedConfig):\n"
        f"    model_type = 'salt_own_arch'\n")
    tokenizer = root / "tokenizer"
    tokenizer.mkdir()
    (tokenizer / "config.json").write_text('{"model_type": "qwen2"}')
    (tokenizer / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "OwnTokenizer",
        "auto_map": {"AutoTokenizer": ["tokenization_own.OwnTokenizer",
                                       None]}}))
    (tokenizer / "tokenization_own.py").write_text(
        f"from transformers import PreTrainedTokenizer\n{note}\n\n"
        f"class OwnTokenizer(PreTrainedTokenizer):\n    pass\n")

    def load(path, backend, **opts):
        cfg = {"alias": "own", "hf_id": "some/own", "path": str(path)}
        out = io.StringIO()
        with contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(io.StringIO()), \
                mock.patch.object(sys, "stdin", io.StringIO("y\n" * 9)):
            try:
                runner_mod.make_runner(cfg, "cpu", backend, **opts)
            except Exception as exc:
                support.report_failure(cfg, exc, backend)
            left = len(sys.stdin.read())
        assert left == 18, f"it asked at the terminal: {out.getvalue()}"
        code = ran.exists()
        ran.unlink(missing_ok=True)
        return code, out.getvalue()

    asked = []

    def engine(args):
        asked.append(args.trust_remote_code)
        raise ValueError("Model architectures ['Own'] are not supported for "
                         "now. Supported architectures: ...")

    fake = {"vllm": SimpleNamespace(AsyncEngineArgs=SimpleNamespace),
            "vllm.v1.engine.async_llm": SimpleNamespace(
                AsyncLLM=SimpleNamespace(from_engine_args=engine))}
    flag = "--trust-remote-code"
    with mock.patch.object(dynamic_module_utils, "HF_MODULES_CACHE",
                           str(root / "modules")), \
            mock.patch.object(sys, "path", list(sys.path)), \
            mock.patch.dict(sys.modules, fake):
        for path in (config, tokenizer):
            code, said = load(path, "hf")
            assert not code and flag in said, (path.name, said)
            code, said = load(path, "hf", trust_remote_code=True)
            assert code and flag not in said, (path.name, said)
        assert flag in load(tokenizer, "vllm")[1]
        assert flag in load(config, "vllm")[1]
        assert flag not in load(config, "vllm", trust_remote_code=True)[1]
        assert asked == [False, True], asked

    parser = cli.build_parser()
    for backend in ("hf", "vllm", "vllm-serve"):
        for argv, want in (([], False), ([flag], True)):
            opts = cli.backend_opts(parser.parse_args(
                ["--backend", backend, *argv]))
            assert opts["trust_remote_code"] is want, (backend, argv, opts)
            helper = SimpleNamespace(name="w", server_url="http://x",
                                     model={"path": "x"}, timeout_s=1)
            state = SimpleNamespace(workers={}, backend_opts=opts, roster=(
                SimpleNamespace(get=lambda name: helper)))
            with mock.patch.object(runner_serve, "VLLMServeChatRunner") as at:
                cli.ChatState.worker(state, "w").ready()
            got = at.call_args[1].get("trust_remote_code")
            assert got is want, ("a worker's client", argv, got)

    ev = load_eval()

    def tok(model, **kwargs):
        seen.append(kwargs["trust_remote_code"])
        return SimpleNamespace(pad_token="")

    def llm(model, **kwargs):
        tok(model, **kwargs)
        raise ValueError("pass the argument `trust_remote_code=True`")

    for backend, module, stub in (
            ("vllm", "vllm", dict(LLM=llm, SamplingParams=None)),
            ("hf", "transformers", dict(
                AutoTokenizer=SimpleNamespace(from_pretrained=tok),
                AutoModelForCausalLM=SimpleNamespace(from_pretrained=llm)))):
        args = SimpleNamespace(
            backend=backend, model="some/own", gpu=0, max_input_len=0,
            gpu_mem_util=0.9, tensor_parallel_size=1, device="cpu",
            dtype="float32", attn_impl="eager")
        for trust in (False, True):
            seen = []
            if trust:
                args.trust_remote_code = True
            with mock.patch.dict(sys.modules, {
                    module: SimpleNamespace(**stub)}), \
                    mock.patch.dict(os.environ), \
                    contextlib.redirect_stdout(io.StringIO()):
                try:
                    raise AssertionError(ev.make_backend(args))
                except SystemExit as exc:
                    assert flag in str(exc), exc
            assert set(seen) == {trust}, (backend, trust, seen)
            assert len(seen) == (2 if backend == "hf" else 1), seen
    for args.model, args.trust_remote_code, ends in (
            (str(config), False, SystemExit), (str(config), True, KeyError),
            (str(tokenizer), False, SystemExit), (str(root), False, KeyError)):
        with mock.patch.object(ev, "HFBackend", side_effect=KeyError("x")), \
                contextlib.redirect_stderr(io.StringIO()):
            try:
                raise AssertionError(ev.make_backend(args))
            except ends as exc:
                assert (flag in str(exc)) is (ends is SystemExit), exc
    print("17. a model's own Python code: refused without a question on both "
          "backends and in eval.py, with --trust-remote-code named, and the "
          "flag reaches every loader")


class Weights:
    """What a load keeps on the card."""


def check_let_go():
    held = []

    def fail():
        weights = Weights()
        held.append(weakref.ref(weights))
        raise RuntimeError("CUDA out of memory")

    def make(cfg, **opts):
        assert not [ref for ref in held if ref()], "the card is still full"
        if cfg["alias"] == "big":
            fail()
        return SimpleNamespace(alias=cfg["alias"], cfg=cfg,
                               unload=lambda: None)

    state = SimpleNamespace(runner=make({"alias": "small"}),
                            max_new_tokens=None, device="cpu", backend="hf",
                            backend_opts={})
    out = io.StringIO()
    with mock.patch.object(cli, "make_runner", make), \
            mock.patch.object(cli, "resolve_model",
                              lambda name: {"alias": name}), \
            contextlib.redirect_stdout(out):
        cli.switch_model(state, "big")
    assert "Reloading previous model small" in out.getvalue(), out.getvalue()
    assert state.runner and state.runner.alias == "small", out.getvalue()

    loaded = ["small"]

    def one_at_a_time(cfg, **opts):
        assert not loaded, f"{cfg['alias']} beside {loaded}"
        loaded.append(cfg["alias"])
        return SimpleNamespace(alias=cfg["alias"], cfg=cfg,
                               unload=loaded.clear)

    state.runner.unload = loaded.clear
    with mock.patch.object(cli, "make_runner", one_at_a_time), \
            mock.patch.object(cli, "resolve_model",
                              lambda name: {"alias": name}), \
            mock.patch.object(cli, "warn_prompt_budget",
                              side_effect=KeyboardInterrupt), \
            contextlib.redirect_stdout(out):
        cli.switch_model(state, "other")
    assert loaded == [state.runner.alias] == ["small"], loaded

    runner = ChatRunner.__new__(ChatRunner)
    try:
        fail()
    except RuntimeError as exc:
        runner._gen_error = exc
    assert held[-1]()
    runner.unload()
    assert not held[-1](), "the failed turn kept its model"

    runner = stub_runner(PreTrainedTokenizerFast(
        tokenizer_object=byte_level_bpe(), eos_token="<|im_end|>"), None)
    generate, ended = runner.model.generate, []

    def slow(**kwargs):
        out = generate(**kwargs)
        time.sleep(0.3)
        ended.append(1)
        return out

    runner.model.generate = slow
    with mock.patch.object(threading.Thread, "join",
                           side_effect=KeyboardInterrupt), \
            contextlib.suppress(KeyboardInterrupt):
        list(runner.stream_chat(PROBE[:2]))
    assert not ended
    runner.unload()
    assert ended, "the end did not wait for a reply that was still written"
    print("18. letting go: a model that failed to load is off the card before "
          "the previous one returns, and so is one whose last turn failed, "
          "and the end waits for a reply that a second Ctrl-C left behind")


def check_window_named(root):
    (root / "config.json").write_text(json.dumps({
        "num_hidden_layers": 32, "num_attention_heads": 32,
        "num_key_value_heads": 8, "hidden_size": 4096,
        "max_position_embeddings": 131072}))
    with open(root / "model.safetensors", "wb") as f:
        f.truncate(15 * 2 ** 30)                # sparse, it takes no space

    def engine(args):
        raise RuntimeError("Engine core initialization failed.")

    fake = {"vllm": SimpleNamespace(AsyncEngineArgs=SimpleNamespace),
            "vllm.v1.engine.async_llm": SimpleNamespace(
                AsyncLLM=SimpleNamespace(from_engine_args=engine))}
    state = SimpleNamespace(runner=None, max_new_tokens=None, device="cpu",
                            backend="vllm")

    free = [23]

    def last_line(**opts):
        state.backend_opts = opts
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.switch_model(state, "m")
        assert "m did not load: RuntimeError: Engine core" in out.getvalue()
        return out.getvalue().splitlines()[-2]

    with mock.patch.dict(sys.modules, fake), \
            mock.patch.object(serve, "card_gib", lambda gpu: (24, *free)), \
            mock.patch.object(runner_vllm, "load_tokenizer",
                              lambda path, trust: None), \
            mock.patch.object(runner_vllm, "engine_tokenizer",
                              lambda path: None), \
            mock.patch.object(cli, "resolve_model", lambda name: {
                "alias": "m", "hf_id": "o/m", "path": str(root)}):
        said = last_line()
        assert "131072 tokens" in said and "--max-model-len " in said, said
        fits = int(said.rsplit(" ", 1)[1])
        assert 20000 < fits < 34000, said
        assert "--max-model-len" not in last_line(max_model_len=fits)
        free[0] = 6.5
        said = last_line()
        assert "6.5 GiB free" in said and "--max-model-len" not in said, said
    print("19. a window too long for the card: the line after the engine's "
          "failure names a --max-model-len that fits, or the card when it "
          "was full already")


class OneModel(BaseHTTPRequestHandler):
    """A server as far as the chat asks before its first message."""

    def log_message(self, *args):
        pass

    def do_GET(self):
        found = self.path == "/v1/models"
        self.send_response(200 if found else 404)
        self.end_headers()
        if found:
            self.wfile.write(json.dumps({"data": [
                {"id": "m", "max_model_len": 4096}]}).encode())

    def do_POST(self):
        """Hangs up, as a server does that dies over a prompt."""
        self.rfile.read(int(self.headers["Content-Length"]))
        self.close_connection = True


def check_server_named():
    web = ThreadingHTTPServer(("127.0.0.1", 0), OneModel)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    at = f"127.0.0.1:{web.server_address[1]}"
    cfg = {"alias": "m", "hf_id": "o/m", "path": "/nonexistent",
           "downloaded": True}
    seen = {}

    def ready(cfg, **opts):
        seen.update(opts)
        raise Loading()

    def start(backend, *argv):
        out = io.StringIO()
        with mock.patch.object(cli, "make_runner", ready), \
                mock.patch.object(cli, "load_bge", lambda *a: (None, None)), \
                mock.patch.object(cli, "SessionTrie", lambda *a, **kw:
                                  SimpleNamespace(is_loaded=False)), \
                mock.patch.object(cli, "drop_empty_session", lambda p: None), \
                mock.patch.object(torch.cuda, "is_available", lambda: True), \
                mock.patch.object(cli, "list_models", lambda: [cfg]), \
                contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(out):
            assert cli.main(["--backend", backend, *argv]) == 1
        return out.getvalue()

    def attach(url):
        return VLLMServeChatRunner(cfg, server_url=url)

    tok = PreTrainedTokenizerFast(tokenizer_object=byte_level_bpe(),
                                  eos_token="<|im_end|>")
    tok.chat_template = CHATML
    asked = [{"role": "user", "content": "x"}]
    dead = {"http_proxy": "http://127.0.0.1:9", "no_proxy": ""}
    with mock.patch.dict(os.environ, dead), \
            mock.patch.object(runner_serve, "load_tokenizer",
                              lambda path, trust: tok), \
            contextlib.redirect_stdout(io.StringIO()):
        for url in (at, f"http://{at}", f"http://{at}/", f"http://{at}/v1",
                    f"HTTP://{at}/v1/"):
            start("vllm-serve", "--server-url", url)
            runner = attach(seen["server_url"])
            assert runner.max_input_len == 4096, url
            helper = RosterEntry("w", "m", "worker", seen["server_url"])
            assert probe(helper).max_model_len == 4096, probe(helper)
            assert "aborted" in probe_guided(helper)[1], probe_guided(helper)
        for url, environment in ((f"http://{at}", False),
                                 ("http://0.0.0.0:8000", False),
                                 (f"https://{at}", True),
                                 ("http://gpu-box:8000", True),
                                 ("http://[::1", None)):
            http = mock.Mock(trust_env=None)
            http.get.side_effect = requests.ConnectionError("no")
            with mock.patch.object(requests, "Session", lambda: http):
                try:
                    attach(url)
                except RuntimeError:
                    assert http.trust_env is environment, url
        assert probe_guided(RosterEntry("w", "m", "worker",
                                        "http://[::1"))[0] == "unknown"
        http.get.side_effect = None
        with mock.patch.object(requests, "Session", lambda: http):
            for odd in (None, [], ["m"], "m", {"data": None}, {"data": "m"}):
                http.get.return_value.json.return_value = odd
                try:
                    raise AssertionError(attach(at))
                except RuntimeError as exc:
                    assert "serves nothing, not 'm'" in str(exc), exc
        named = f"saltServe m --port {at.rpartition(':')[2]}"
        try:
            raise AssertionError(list(runner.stream_chat(asked)))
        except requests.ConnectionError as exc:
            assert named in str(exc) and "aborted. Remote end closed" in (
                str(exc)), exc
        web.shutdown()
        web.server_close()
        for call in (lambda: attach(f"http://{at}"),
                     lambda: list(runner.stream_chat(asked))):
            try:
                raise AssertionError(call())
            except (RuntimeError, requests.ConnectionError) as exc:
                assert named in str(exc) and "refused)" in str(exc), exc
                assert "HTTPConnection" not in str(exc), exc
                last = exc
        assert is_connection_error(last) and not is_read_timeout(last), last

        def broken():
            yield b'data: {"choices": [{"text": "half"}]}'
            raise requests.exceptions.ChunkedEncodingError("ended early")

        runner.http = SimpleNamespace(post=lambda *a, **kw: SimpleNamespace(
            status_code=200, iter_lines=broken, close=lambda: None))
        stream = runner.stream_chat(asked)
        assert next(stream) == "half"
        try:
            raise AssertionError(next(stream))
        except requests.exceptions.ChunkedEncodingError as exc:
            assert "in the middle of the reply" in str(exc), exc

    assert "must start with http" in start("hf", "--server-url", "ftp://x")
    for backend, said in (("hf", True), ("vllm-serve", True),
                          ("vllm", False)):
        out = start(backend, "--max-model-len", "4096")
        assert ("ignores --max-model-len" in out) is said, (backend, out)
        assert "ignores" not in start(backend), backend
    print("20. a server by its address: found with or without http:// and "
          "/v1 and past a proxy, named with its command when it is not "
          "there or goes away, and --max-model-len says where it does "
          "nothing")


def main():
    check_fixtures()
    check_registered()
    check_eos()
    check_dtype()
    check_no_gpu()
    check_limit()
    check_start()
    check_add()
    check_entries()
    check_local()
    check_remove()
    check_format()
    check_pick()
    check_settings()
    with tempfile.TemporaryDirectory() as tmp:
        check_ctrl_c(tmp)
        check_own_code(Path(tmp))
    check_let_go()
    with tempfile.TemporaryDirectory() as tmp:
        check_window_named(Path(tmp))
    check_server_named()
    print("PASS")


if __name__ == "__main__":
    main()
