# -*- coding: utf-8 -*-
"""The stub worker the regression harnesses drive instead of a real one.

Two shapes of the same fake. `Stub` is an in-process HTTP endpoint
speaking the two routes a saltServe worker answers on, scripted down to
the pieces it streams and the ways it can misbehave. `stub_server()`
writes the same thing as a standalone script, for the checks that need a
worker in a process of its own.

A test helper, not a tool: nothing here is installed, and it deliberately
lives outside the package so a fake OpenAI endpoint never ships beside
the real client. Import it from a script in this directory.
"""

import hashlib
import json
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from salt.agents.worker import HOST                              # noqa: E402

SPELLINGS = ("guided_json", "guided_choice", "guided_regex", "guided_grammar",
             "structured_outputs")
HONOR, IGNORE, REFUSE = "honor", "ignore", "refuse"


def _mode(value):
    mode = {True: IGNORE, False: REFUSE}.get(value, value)
    if mode not in (HONOR, IGNORE, REFUSE):
        raise ValueError(f"unknown stub mode {value!r}")
    return mode


def _held(spelling, value):
    """The one reply a spelling allows, or None when it allows more."""
    if spelling == "structured_outputs":
        value = value if isinstance(value, dict) else {}
        if "json" in value:
            return _held("guided_json", value["json"])
        return _held("guided_choice", value.get("choice"))
    if spelling == "guided_json" and isinstance(value, dict):
        one = value.get("enum")
        if isinstance(one, list) and len(one) == 1:
            return json.dumps(one[0])
    if spelling == "guided_choice" and isinstance(value, list) \
            and len(value) == 1:
        return str(value[0])
    return None


class CannedReplies:
    """Scripted answers handed out by which prompt asked for them.

    A queue with a memory. A prompt nobody has sent takes the next answer
    off the front; a prompt that has been sent before gets back the same
    answer it got the first time rather than eating the next one. A round
    that repairs, retries or replays is deterministic that way, and a
    check can say which answer went to which ask instead of counting
    calls and hoping the order held.

    Keyed on a hash of the prompt, so it does not care whether a prompt
    is a message list or the token ids a serve client sends.
    """

    def __init__(self, answers=(), default=""):
        self.queue = list(answers)
        self.default = default
        self.given = {}
        self.asked = []

    @staticmethod
    def key(prompt):
        return hashlib.sha1(json.dumps(prompt, sort_keys=True,
                                       default=str).encode()).hexdigest()

    def answer(self, prompt):
        key = self.key(prompt)
        self.asked.append(key)
        if key not in self.given:
            self.given[key] = self.queue.pop(0) if self.queue else self.default
        return self.given[key]

    @property
    def n_asked(self):
        return len(self.asked)

    @property
    def n_distinct(self):
        return len(self.given)


class _StubHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.server.raw is not None:
            body = self.server.raw
        else:
            body = json.dumps({"data": list(self.server.cards)}).encode()
        try:
            if self.server.delay:
                time.sleep(self.server.delay)
            self.send_response(self.server.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            self.server.aborted.set()

    def _frame(self, text):
        self.wfile.write(b"data: " + json.dumps(
            {"choices": [{"text": text}]}).encode() + b"\n\n")
        self.wfile.flush()

    def _usage_frame(self, prompt, kept, pieces):
        """What a server with a prefix cache reports about the prompt it
        was just sent: how long it was, and how much of it it already
        had. Exact here rather than block-aligned, so a check can name a
        number instead of a range."""
        self.wfile.write(b"data: " + json.dumps(
            {"choices": [], "usage": {
                "prompt_tokens": len(prompt),
                "completion_tokens": len(pieces),
                "prompt_tokens_details": {"cached_tokens": kept}}}).encode()
            + b"\n\n")
        self.wfile.flush()

    def _pieces(self):
        """What this request gets back: the one reply an honored spelling
        allows, the scripted stream, or the one answer this exact prompt
        was canned to receive."""
        payload = self.server.last_payload
        for spelling in SPELLINGS:
            if spelling in payload and self.server.modes[spelling] == HONOR:
                held = _held(spelling, payload[spelling])
                if held is not None:
                    return [held]
        canned = getattr(self.server, "canned", None)
        if canned is None:
            return list(self.server.pieces or ())
        return [canned.answer(self.server.last_payload.get("prompt"))]

    def _completion(self, pieces):
        """The whole reply as one body, for a request that asked for no
        stream."""
        if self.server.delay:
            time.sleep(self.server.delay * len(pieces))
        reply = {"object": "text_completion",
                 "model": self.server.last_payload.get("model"),
                 "choices": [{"index": 0, "text": "".join(pieces),
                              "finish_reason": "stop"}]}
        if self.server.usage:
            prompt = self.server.last_payload.get("prompt") or []
            reply["usage"] = {
                "prompt_tokens": len(prompt),
                "completion_tokens": len(pieces),
                "prompt_tokens_details": {
                    "cached_tokens": self._reuse(prompt)}}
        body = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _chat(self):
        """A one-token chat completion carrying the scripted first
        position's log probabilities, when the stub has any."""
        top = [{"token": t, "logprob": lp} for t, lp in self.server.logprobs or ()]
        choice = {"index": 0, "finish_reason": "length",
                  "message": {"role": "assistant",
                              "content": top[0]["token"] if top else ""}}
        if top:
            choice["logprobs"] = {"content": [dict(top[0], top_logprobs=top)]}
        body = json.dumps({"object": "chat.completion",
                           "choices": [choice]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _reuse(self, prompt):
        """How much of this prompt the previous one already covered."""
        prior, self.server.last_prompt = self.server.last_prompt, list(prompt)
        kept = 0
        for a, b in zip(prior or [], prompt):
            if a != b:
                break
            kept += 1
        return kept

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        self.server.last_payload = json.loads(self.rfile.read(n) or b"{}")
        with self.server.gauge:
            self.server.inflight += 1
            self.server.peak = max(self.server.peak, self.server.inflight)
            self.server.posts += 1
        try:
            served = {c.get("id") for c in self.server.cards}
            if (self.server.unknown_model
                    and self.server.last_payload.get("model") not in served):
                # a real server answers 404 for a model it does not have,
                # whatever else the request asked for
                body = json.dumps({"error": {
                    "message": f"The model "
                               f"`{self.server.last_payload.get('model')}` "
                               f"does not exist.",
                    "type": "NotFoundError"}}).encode()
                self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            # what a server that dropped (or never had) a spelling says:
            # the parameter itself is the complaint
            refused = next((s for s in SPELLINGS
                            if s in self.server.last_payload
                            and self.server.modes[s] == REFUSE), None)
            if refused:
                body = json.dumps({"error": {
                    "message": f"unknown parameter: {refused}",
                    "type": "BadRequestError"}}).encode()
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.server.post_status != 200:
                body = b"no model is loaded on this server"
                self.send_response(self.server.post_status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.endswith("/chat/completions"):
                self._chat()
                return
            pieces = self._pieces()
            if self.server.last_payload.get("stream") is False:
                self._completion(pieces)
                return
            if self.server.mute:
                time.sleep(self.server.mute)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for piece in pieces:
                self._frame(piece)
                if self.server.delay:
                    time.sleep(self.server.delay)
            if self.server.drop:
                self.close_connection = True
                self.connection.close()
                return
            if self.server.usage:
                prompt = self.server.last_payload.get("prompt") or []
                self._usage_frame(prompt, self._reuse(prompt), pieces)
            if self.server.stall:
                # quiet mid-reply without hanging up, then talking again:
                # the second write is where a client that walked away
                # surfaces as a broken pipe
                self.server.stalled.set()
                time.sleep(self.server.stall)
                for i in range(400):
                    self._frame(f"late{i} ")
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.server.aborted.set()
        finally:
            with self.server.gauge:
                self.server.inflight -= 1


class Stub:
    """One /v1/models plus /v1/completions endpoint with a scripted answer,
    and a /v1/chat/completions one whose first position offers the
    scripted `logprobs` pairs of (token, log probability).

    Port 0 by default so a real server on the sample roster's port never
    collides with, or silently satisfies, one of these checks. A fixed
    port is for the checks that stop the server and bring it back with a
    session's client still pointing at it.

    Each schema spelling is honored, ignored or refused. `guided` and
    `structured` set guided_json and structured_outputs (True ignores,
    False refuses, or a mode by name) and `spellings` sets any of them.

    `mute` seconds pass before a stream is answered at all, headers
    included, and `stall` seconds once its pieces are out.
    """

    def __init__(self, cards=(), pieces=("he", "llo"), delay=0.0,
                 status=200, raw=None, port=0, stall=0.0, drop=False,
                 serving=True, post_status=200, usage=False, guided=True,
                 canned=None, unknown_model=False, structured=False,
                 spellings=None, logprobs=None, mute=0.0):
        modes = dict.fromkeys(SPELLINGS, IGNORE)
        modes.update(guided_json=_mode(guided),
                     structured_outputs=_mode(structured))
        for spelling, mode in (spellings or {}).items():
            if spelling not in SPELLINGS:
                raise ValueError(f"unknown schema spelling {spelling!r}")
            modes[spelling] = _mode(mode)
        self.cfg = dict(cards=list(cards), pieces=list(pieces), delay=delay,
                        status=status, raw=raw, stall=stall, drop=drop,
                        post_status=post_status, usage=usage, modes=modes,
                        canned=canned, unknown_model=unknown_model,
                        logprobs=logprobs, mute=mute)
        self.port = port
        self.httpd = None
        self.aborted = threading.Event()
        self.stalled = threading.Event()
        self.url = f"http://127.0.0.1:{port}"
        if serving:
            self.start()

    def start(self):
        self.httpd = ThreadingHTTPServer((HOST, self.port), _StubHandler)
        for key, value in self.cfg.items():
            setattr(self.httpd, key, value)
        self.httpd.last_payload = None
        self.httpd.last_prompt = None
        self.httpd.aborted, self.httpd.stalled = self.aborted, self.stalled
        self.httpd.inflight, self.httpd.peak, self.httpd.posts = 0, 0, 0
        self.httpd.gauge = threading.Lock()
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def stop(self):
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None

    @property
    def posts(self):
        return 0 if self.httpd is None else self.httpd.posts

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()


def closed_port():
    """A port nothing is listening on, taken and released."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


STUB_SERVER = '''
import argparse, json, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int)
ap.add_argument("--gpu")
ap.add_argument("--gpu-mem-util")
ap.add_argument("--max-model-len")
ap.add_argument("--delay", type=float, default=0.0)
ap.add_argument("--die", type=float, default=None)
ap.add_argument("--ignore-term", action="store_true")
ap.add_argument("--silent", type=float, default=0.0)
a, rest = ap.parse_known_args()
if a.ignore_term:
    import signal
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
print("loading weights, gpu", a.gpu, "extra", rest, flush=True)
if a.die is not None:
    time.sleep(a.die)
    print("CUDA out of memory: tried to allocate 24.00 GiB", flush=True)
    print("engine failed to start", flush=True)
    sys.exit(7)
time.sleep(a.delay)

class H(BaseHTTPRequestHandler):
    def log_message(self, *x):
        pass

    def do_GET(self):
        b = json.dumps({"data": [{"id": "some/model",
                                  "max_model_len": 4096}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        time.sleep(a.silent)
        b = ("data: " + json.dumps({"choices": [{"text": "here"}]})
             + "\\n\\ndata: [DONE]\\n\\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

print("serving on", a.port, flush=True)
HTTPServer(("127.0.0.1", a.port), H).serve_forever()
'''


def stub_server(tmp):
    """The script that stands in for saltServe, written once per run."""
    path = Path(tmp) / "stub_server.py"
    if not path.exists():
        path.write_text(STUB_SERVER)
    return str(path)
