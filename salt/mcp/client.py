# -*- coding: utf-8 -*-
"""The MCP servers a chat session uses, seen from the client's side.

The file that names them is the one other clients read:

    {"mcpServers": {"notes": {"command": "notes-server",
                              "args": ["--db", "notes.db"],
                              "env": {"LANG": "C.UTF-8"},
                              "allow": ["find_notes"]}}}

`allow` is saltChat's own key: the tools named there run without a
question. `remember` is the other: what these tools return is kept in the
conversation's memory like an attached file. includeTools and excludeTools
choose which tools of a server are offered at all, and ${NAME} stands for
a variable of the shell. A server that runs already has a `url`, and may
have `headers`, in place of the command. Everything else in an entry that
is not known here is left alone, so one file serves several clients, and
what another client was told to run without a question is asked about here.

The SDK is asynchronous and the prompt is not, so one background thread
owns an event loop and every server lives in one task of it, from its
start to its end. A server that does not start, or stops, costs its own
tools and a line that says why, never the session.
"""

import asyncio
import concurrent.futures
import contextlib
import json
import logging
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

STARTING, READY, FAILED, STOPPED, OFF = ("starting", "ready", "failed",
                                         "stopped", "off")
START_SECONDS = 30.0
# a server that takes longer is named while it is waited for
SLOW_SECONDS = 3.0
READS, REMOVES = "only reads", "can delete or overwrite"
CLOSE_SECONDS = 8.0
GIVEN_UP = "given up on with Ctrl-C"
# what the SDK says of a connection that is gone. The code beside it is one
# that servers give their own errors too
CLOSED, TIMEOUT_CODES = "Connection closed", (408, -32001)
# ${NAME}, ${NAME:-what else}, and ${env:NAME} as some editors write it
_VARIABLE = re.compile(r"\$\{(?:env:)?(\w+)(?::-([^}]*))?\}")
_ADDRESS = re.compile(r"(\w+://)(?:[^\s/'\"]*@)?([^\s/?#'\"]+)([^\s'\"]*)")


class ConfigError(ValueError):
    """A server file that cannot be used, said in one line."""


def installed():
    """Whether the SDK is here, in a version that can do what this does."""
    try:
        from mcp import Client
    except ImportError:
        return False
    return Client is not None


@dataclass(frozen=True)
class ServerSpec:
    name: str
    command: str = ""
    args: tuple = ()
    env: dict = field(default_factory=dict)
    cwd: str = None
    allow: tuple = ()
    off: str = ""
    only: tuple = None
    without: tuple = ()
    remember: tuple = ()
    url: str = ""
    headers: dict = field(default_factory=dict)
    sse: bool = False

    def offers(self, tool):
        return ((self.only is None or tool in self.only)
                and tool not in self.without)


@dataclass(frozen=True)
class Outcome:
    """What a call came to: ok, error, denied, timeout or died, and its
    text."""

    status: str
    text: str
    seconds: float = 0.0


def _texts(entry, key, name):
    value = entry.get(key)
    if value is None:
        return ()
    if not isinstance(value, list) or not all(
            isinstance(v, str) for v in value):
        raise ConfigError(f"server {name!r}: {key!r} has to be a list of "
                          f"texts")
    return tuple(value)


def _filled(value, missing):
    """An entry with the shell's variables in its texts. What stands there
    for something nobody here can fill in goes to `missing`."""
    if isinstance(value, dict):
        return {k: _filled(v, missing) for k, v in value.items()}
    if isinstance(value, list):
        return [_filled(v, missing) for v in value]
    if not isinstance(value, str):
        return value

    def one(match):
        found = os.environ.get(match[1], match[2])
        if found is None:
            missing.append(f"the variable {match[1]} is not set in this shell")
        return found or ""
    if "${input:" in value:
        missing.append("a ${input:...} in its entry is not asked for here")
    return _VARIABLE.sub(one, value)


def _pairs(entry, key, name):
    value = entry.get(key) or {}
    if not isinstance(value, dict):
        raise ConfigError(f"server {name!r}: {key!r} has to be an object")
    return {str(k): v if isinstance(v, str) else json.dumps(v)
            for k, v in value.items() if v is not None}


class NoServers(ConfigError):
    """A file that can be read and names none."""


def load_config(path):
    """The servers a file names, in its order."""
    try:
        data = json.loads(
            Path(path).expanduser().read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc.strerror}") from exc
    except ValueError as exc:
        raise ConfigError(f"{path} is not valid JSON: {exc}") from exc
    servers = data.get("mcpServers", data.get("servers")) \
        if isinstance(data, dict) else None
    if not isinstance(servers, dict) or not servers:
        raise NoServers(f'{path} names no servers - it needs '
                        f'{{"mcpServers": {{"NAME": {{"command": ...}}}}}}')
    out = []
    for name, entry in servers.items():
        if not isinstance(entry, dict):
            raise ConfigError(f"server {name!r} is not an object")
        missing = []
        entry = _filled(entry, missing)
        command = entry.get("command") or ""
        url = "" if command else (entry.get("url") or entry.get("httpUrl")
                                  or entry.get("serverUrl") or "")
        if not (isinstance(command, str) and command.strip()
                or isinstance(url, str) and url.strip()):
            command, url = "", ""
            missing.append("it has no command and no url in the file")
        if entry.get("disabled"):
            missing.insert(0, "disabled in the file")
        cwd = entry.get("cwd") or None
        out.append(ServerSpec(
            str(name), command, _texts(entry, "args", name),
            _pairs(entry, "env", name), cwd and os.path.expanduser(str(cwd)),
            _texts(entry, "allow", name), "".join(missing[:1]),
            None if entry.get("includeTools") is None
            else _texts(entry, "includeTools", name),
            _texts(entry, "excludeTools", name),
            _texts(entry, "remember", name), url,
            {k: v.strip() for k, v in _pairs(entry, "headers", name).items()},
            entry.get("type", "sse" if re.split("[?#]", url)[0].endswith(
                "/sse") else "") == "sse"))
    return out


class Server:
    """One configured server and what is known about it now."""

    def __init__(self, spec, log_path):
        self.spec = spec
        self.name = spec.name
        self.log_path = Path(log_path)
        self.state = OFF if spec.off else STARTING
        self.why = spec.off
        self.tools = []
        self.client = None
        self.task = None
        self.leave = None
        self.status = None
        self.away = ""
        self.forgot = False
        self.log_at = 0
        self.settled = threading.Event()

    def last_words(self):
        """The last line that this run of the server wrote to its log, which
        is where a program says why it stopped. Node, Java, npm and docker
        say it further up, and uv in a sentence of several lines."""
        try:
            said = self.log_path.read_bytes()[self.log_at:]
        except OSError:
            return ""
        lines = [ln.rstrip() for ln in said.decode("utf-8", "replace")
                 .splitlines() if ln.strip()] or [""]
        if re.match(r"npm (ERR!|error) ", lines[-1]):
            lines = [ln for ln in lines if ln.startswith(lines[-1][:8])
                     and len(ln.split()) > 6][:1] or lines
        elif re.match(r"(Run|See) 'docker .*--help'", lines[-1]):
            lines = [ln for ln in lines
                     if ln.startswith("docker: ")] or lines[:1]
        elif re.match(r"Node\.js v\d|\}$|\s+at ", lines[-1]):
            lines = [ln for ln in lines if re.match(
                r"(?=\S).*?(Error|Exception)\b.*: ", ln)] or lines
        while len(lines) > 1 and lines[-1].startswith("    "):
            lines[-2:] = [f"{lines[-2]} {lines[-1].strip()}"]
        return lines[-1].strip()[:200]


def _keyless(text):
    """A text whose addresses lost what may hold a key: the user in them,
    and all that stands behind the host."""
    return _ADDRESS.sub(lambda m: m[1] + m[2] + (
        "/..." if m[3].strip("/") else m[3]), text)


def _stays(home, there):
    """Whether a redirect keeps to the server of an entry, or only goes
    from http to https there."""
    usual = {"http": 80, "https": 443}
    at, to = ((u.scheme, u.port or usual.get(u.scheme))
              for u in (home, there))
    return there.host == home.host and (
        to == at or (at, to) == (("http", 80), ("https", 443)))


def _elsewhere(response, home):
    """Why a redirect leaves the server of an entry, "" for any other
    answer."""
    if not response.has_redirect_location:
        return ""
    name = "one that cannot be read"
    try:
        there = type(home)(response.headers["location"])
        if there.host or not there.scheme:
            there = response.url.join(there)
            if _stays(home, there):
                return ""
            if (home.scheme, there.scheme, there.host) == (
                    "https", "http", home.host):
                return ("it points to the same host without https, which is "
                        "not asked. A slash too many or too few at the end "
                        "of its \"url\" can cause that")
            name = str(there.copy_with(username="", password="", path="/...",
                                       query=None, fragment=None))[:200]
    except Exception:
        pass
    return (f"it points to another server, {name}, and only the one in the "
            f"file is asked")


async def _unchecked(name, result):
    """In place of the SDK's check of a result by the schema of its tool.
    A result is read as text here, and before 2.2 the SDK asks any address
    that such a schema names."""


def _root(exc):
    while getattr(exc, "exceptions", None):
        exc = exc.exceptions[0]
    return exc


def result_text(result):
    """What a tool's result says to a model that reads text."""
    parts = []
    for block in result.content or ():
        kind = getattr(block, "type", "")
        if kind == "text":
            parts.append(block.text)
        elif kind == "resource_link":
            parts.append(f"{block.name}: {block.uri}")
        elif kind == "resource" and getattr(block.resource, "text", None):
            parts.append(block.resource.text)
        else:
            parts.append(f"[{kind or 'content'} left out: only text is read "
                         f"here]")
    if not parts and result.structured_content is not None:
        parts.append(json.dumps(result.structured_content,
                                ensure_ascii=False))
    return "\n".join(parts)


def can_do(tool):
    """What its server says a tool can do, "" where it says nothing."""
    notes = getattr(tool, "annotations", None)
    if notes is None:
        return ""
    if notes.read_only_hint:
        return READS
    return REMOVES if notes.destructive_hint else ""


def _log_folder(path):
    """Make the folder of the logs, inside its owner's session alone. A
    wipe of the conversation takes it away while the servers run."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.mkdir(exist_ok=True)


class _LogFile(logging.FileHandler):
    def _open(self):
        _log_folder(Path(self.baseFilename).parent)
        return super()._open()


class Servers:
    """The session's servers, started together and closed together."""

    def __init__(self, specs, log_dir, start_seconds=START_SECONDS,
                 path=None):
        self.path = path
        self.start_seconds = start_seconds
        self.log_dir = Path(log_dir)
        self.servers = [Server(s, self.log_dir / f"{i}_{_file_name(s.name)}"
                                                 f".log")
                        for i, s in enumerate(specs, 1)]
        self.loop = None
        self.thread = None

    def __getitem__(self, name):
        return next(s for s in self.servers if s.name == name)

    # ── the loop's side ──────────────────────────────────────────────────
    @staticmethod
    @contextlib.asynccontextmanager
    async def _lines(server, log):
        """What is written to a server and read from it."""
        spec = server.spec
        if not spec.url:
            from mcp import StdioServerParameters
            from mcp.client.stdio import stdio_client
            async with stdio_client(StdioServerParameters(
                    command=spec.command, args=list(spec.args),
                    env=dict(spec.env), cwd=spec.cwd,
                    encoding_error_handler="replace"), errlog=log) as lines:
                yield lines
            return
        from mcp.client.sse import sse_client
        from mcp.client.streamable_http import (create_mcp_http_client,
                                                streamable_http_client)

        async def note(response):
            asked, status = response.request, response.status_code
            if "posted" not in asked.extensions:
                # a redirect can make a GET of it, and its text is gone then
                asked.extensions["posted"] = (
                    asked.content if asked.method == "POST" else b"")
            posted = asked.extensions["posted"]
            away = _elsewhere(response, type(asked.url)(spec.url))
            if away:
                # before 2.2 the SDK would follow with all that was asked
                del response.headers["location"]
                response.status_code = 502
            # what a tool asks while it runs is answered in the session too
            calls = b'"method":"tools/' in posted
            if calls or server.state == STARTING:
                server.status = status
                if away and (posted or spec.sse):
                    server.away = away
            if posted and spec.sse and response.status_code >= 400:
                # the SDK would wait on for an answer
                server.why = Servers._reason(server, "", status, away)
                server.leave.set()
                if server.state == STARTING:
                    server.task.cancel()
            if (calls and status in (400, 404)
                    and "mcp-session-id" in asked.headers):
                server.forgot = True

        def web(*args, **kwargs):
            http = create_mcp_http_client(*args, **kwargs)
            http.event_hooks = {"response": [note]}
            # quiet for long is no reason to end: a start and a call have
            # their own limits
            http.timeout = type(http.timeout)(START_SECONDS, read=None)
            return http

        if spec.sse:
            async with sse_client(spec.url, headers=dict(spec.headers),
                                  httpx_client_factory=web) as lines:
                yield lines
        else:
            async with web(headers=dict(spec.headers)) as http:
                async with streamable_http_client(
                        spec.url, http_client=http) as lines:
                    yield lines

    async def _live(self, server):
        spec = server.spec
        server.leave = asyncio.Event()
        try:
            from mcp import Client
            _log_folder(self.log_dir)
            with open(server.log_path, "a", encoding="utf-8") as log:
                server.log_at = os.fstat(log.fileno()).st_size
                async with Client(self._lines(server, log)) as client:
                    client.session.validate_tool_result = _unchecked
                    tools, cursor = [], None
                    while True:
                        page = await client.list_tools(cursor=cursor)
                        tools += page.tools
                        cursor = page.next_cursor
                        if not cursor:
                            break
                    server.tools = [t for t in tools if spec.offers(t.name)]
                    server.client = client
                    server.state, server.why = READY, ""
                    server.settled.set()
                    await server.leave.wait()
        except asyncio.CancelledError:
            pass
        except BaseException as exc:
            root = _root(exc)
            if server.state == STARTING:
                server.why = self._reason(server, root)
        finally:
            server.client = None
            if server.state == STARTING:
                server.state = FAILED
            elif server.state == READY:
                server.state = STOPPED
            server.settled.set()

    @staticmethod
    def _reason(server, exc, status=0, away=""):
        spec, status = server.spec, status or server.status or 0
        said = " ".join(_keyless(str(exc)).split())[:200]
        if " for url '" in said:        # it holds the status and the address
            said = ""
        if spec.url:
            if away or server.away:
                return away or server.away
            if status in (401, 403):
                return (f"it asks for a login (HTTP {status}): a key for it "
                        f"goes into its \"headers\"")
            if status >= 300:
                return f"HTTP {status}" + f": {said}" * bool(said) + (
                    '. An older server needs "type": "sse" in its entry'
                    if status in (404, 405) and not spec.sse else "")
            if "header value" in said or isinstance(exc, UnicodeEncodeError):
                return "a value in its \"headers\" cannot be sent"
            host = re.match(r"(\w+://)?(?:[^/?#]*@)?([^/?#]*)", spec.url)
            return f"no MCP server at {host[1] or ''}{host[2]}: {said}"
        if isinstance(exc, FileNotFoundError):
            if spec.cwd and not os.path.isdir(spec.cwd):
                return f"there is no folder {spec.cwd!r}"
            if shutil.which(spec.command, path=spec.env.get("PATH")):
                return (f"{spec.command!r} cannot be started: the program "
                        f"that its first line names is not there")
            return f"no program named {spec.command!r}"
        if isinstance(exc, OSError):
            return f"{spec.command!r} cannot be started: " \
                   f"{exc.strerror or exc}"
        if str(exc) == CLOSED:
            last = server.last_words()
            return "it ended at once" + (f": {last}" if last else "")
        return f"{type(exc).__name__}: {said}"

    # ── the prompt's side ────────────────────────────────────────────────
    def start(self, only=None, slow=None):
        """Start every server that is not running, all at once, and wait
        until each one answered or gave up. `slow` is told the names of
        those that take their time."""
        if self.loop is None:
            self._quiet_sdk()
            self.loop = asyncio.new_event_loop()
            self.thread = threading.Thread(target=self.loop.run_forever,
                                           name="mcp-servers", daemon=True)
            self.thread.start()
        fresh = [s for s in self.servers
                 if s.state != OFF and s.state != READY
                 and (only is None or s.name == only)]
        for s in fresh:
            s.state, s.why, s.tools = STARTING, "", []
            s.status, s.away = None, ""
            s.settled.clear()
            s.task = asyncio.run_coroutine_threadsafe(self._live(s),
                                                      self.loop)
        begun = time.monotonic()
        why = f"no answer within {self.start_seconds:g} seconds"
        try:
            for s in fresh:
                s.settled.wait(max(0.0,
                                   begun + SLOW_SECONDS - time.monotonic()))
            late = [s.name for s in fresh if not s.settled.is_set()]
            if late and slow is not None:
                slow(late)
            for s in fresh:
                s.settled.wait(max(0.0, begun + self.start_seconds
                                   - time.monotonic()))
        except KeyboardInterrupt:
            why = GIVEN_UP
        for s in fresh:
            if not s.settled.is_set():
                s.why, s.state = why, FAILED
                s.task.cancel()
        return fresh

    def renew(self, name):
        """Give a server that was stopped its entry as the file has it now."""
        try:
            named = load_config(self.path)
        except NoServers:
            named = []
        spec = next((s for s in named if s.name == name), None)
        server = self[name]
        if spec is None:
            server.why = "the file does not name it any more"
        else:
            server.spec, server.why = spec, spec.off
        server.state = OFF if server.why else STOPPED

    def look(self):
        """Notice the servers that ended while nobody used them."""
        asked = [(s, asyncio.run_coroutine_threadsafe(
                      client.list_tools(cache_mode="bypass"), self.loop))
                 for s in self.servers if (client := s.client) is not None]
        concurrent.futures.wait([f for _, f in asked], 1)
        for s, future in asked:
            if not future.done():
                future.cancel()
            elif str(future.exception()) == CLOSED:
                self._ended(s)

    def _quiet_sdk(self):
        log = logging.getLogger("mcp")
        if not log.handlers:
            log.addHandler(_LogFile(self.log_dir / "client.log", delay=True))
            log.propagate = False

    def call(self, name, tool, arguments, seconds):
        """Run one tool and wait for it. A server at an address that was
        started anew does not know this session and refuses the call before
        it runs, so it is asked once more in a new one. A tool's own error
        can look the same, but then the server still lists its tools."""
        server = self[name]
        out = self._call(server, tool, arguments, seconds)
        if server.forgot and out.status == "error":
            server.forgot = False
            self.look()
            if not server.forgot:
                return out
            self.stop(name)
            self.start(only=name)
            if server.why == GIVEN_UP:
                raise KeyboardInterrupt
            if server.state == READY:
                out = self._call(server, tool, arguments, seconds)
        return out

    def _call(self, server, tool, arguments, seconds):
        """Ctrl-C cancels the call on the server's side too and goes on to
        the caller."""
        t0, server.status, server.forgot = time.monotonic(), None, False
        server.away = ""
        if server.state != READY or server.client is None:
            return Outcome("died", self._gone(server))
        future = asyncio.run_coroutine_threadsafe(
            server.client.call_tool(tool, arguments,
                                    read_timeout_seconds=seconds), self.loop)
        try:
            result = future.result(seconds + 5)
        except KeyboardInterrupt:
            future.cancel()
            raise
        except (Exception, concurrent.futures.CancelledError) as exc:
            future.cancel()
            took = time.monotonic() - t0
            if (isinstance(exc, concurrent.futures.TimeoutError)
                    or getattr(exc, "code", None) in TIMEOUT_CODES
                    and took >= seconds):
                return Outcome("timeout", f"no answer within {seconds:g} "
                                          f"seconds", took)
            if (str(exc) == CLOSED or server.state != READY
                    or isinstance(exc, concurrent.futures.CancelledError)):
                self._ended(server)
                return Outcome("died", self._gone(server), took)
            if server.spec.url and (server.away
                                    or server.status in (401, 403)):
                return Outcome("denied", f"the server {server.name!r} did not "
                                         f"take the call: "
                                         f"{self._reason(server, exc)}", took)
            return Outcome("error", str(exc)[:1000], took)
        return Outcome("error" if result.is_error else "ok",
                       result_text(result), time.monotonic() - t0)

    def _ended(self, server):
        server.state = STOPPED
        self.loop.call_soon_threadsafe(server.leave.set)
        time.sleep(0.1)
        said = server.last_words()
        server.why = server.why or (
            "it ended" + (f": {said}" if said else ""))

    @staticmethod
    def _gone(server):
        return f"the server {server.name!r} is not running" + (
            f" ({server.why})" if server.why else "")

    def _let_go(self, server):
        """Tell a server to end. One that is still starting looks at nothing
        else yet, so its start is broken off."""
        if server.state == STARTING:
            server.task.cancel()
        elif server.leave is not None:
            self.loop.call_soon_threadsafe(server.leave.set)

    def stop(self, name):
        """End a server and wait until it is gone. What is left of a slow
        one is broken off, or its end would be taken for that of the next."""
        server = self[name]
        if server.task is not None:
            self._let_go(server)
            if concurrent.futures.wait([server.task],
                                       CLOSE_SECONDS).not_done:
                server.task.cancel()
                concurrent.futures.wait([server.task], 1)

    def close(self, slow=None):
        """Stop every server this session started. Bounded: a server that
        will not go is killed by the SDK, and leaving never hangs on one.
        `slow` is called when it takes a moment, and may find its terminal
        closed."""
        if self.loop is None:
            return
        tasks = [s.task for s in self.servers if s.task is not None]
        for s in self.servers:
            if s.task is not None:
                self._let_go(s)
        late = concurrent.futures.wait(tasks, 1).not_done
        if late and slow is not None:
            with contextlib.suppress(OSError):
                slow()
        concurrent.futures.wait(late, CLOSE_SECONDS)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(2)
        self.loop = None


def _file_name(name):
    return "".join(ch if ch.isalnum() or ch in "-_" else "_"
                   for ch in name)[:40]
