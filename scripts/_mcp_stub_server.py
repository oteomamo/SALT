# -*- coding: utf-8 -*-
"""A small MCP server for the tool suite: one tool that answers, one that
fails, one that refuses, one that waits, one that ends the server, and one
that returns the text of a file. `refuse` as the first argument makes it end
at once, and `streamable-http PORT` or `sse PORT` lets it answer at an
address.

A test helper, not a tool: nothing here is installed.
"""

import os
import sys
import time

if sys.argv[1:2] == ["refuse"]:
    print("the licence file is missing", file=sys.stderr)
    sys.exit(3)

from mcp import MCPError                                      # noqa: E402
from mcp.server import MCPServer                              # noqa: E402
from mcp.types import ToolAnnotations                         # noqa: E402

server = MCPServer(name="stub", version="1.0")
denied = []


@server.tool(description="Look up a word.",
             annotations=ToolAnnotations(read_only_hint=True))
def look_up(word: str, limit: int = 3) -> str:
    return f"{word} means thing number {limit}"


@server.tool(description="Always fails.")
def fail(reason: str) -> str:
    raise ValueError(reason)


@server.tool(description="Refuses, with an error of the protocol.")
def deny(reason: str, code: int = -32000) -> str:
    denied.append(reason)
    raise MCPError(code=code, message=f"{reason} ({len(denied)})")


@server.tool(description="Wait, then answer.")
def wait(seconds: float) -> str:
    time.sleep(seconds)
    return "waited"


@server.tool(description="End the server.",
             annotations=ToolAnnotations(destructive_hint=True))
def end() -> str:
    print("the disk is full", file=sys.stderr, flush=True)
    os._exit(9)


@server.tool(description="The text of one file.")
def read_text(path: str) -> str:
    with open(path, encoding="utf-8") as fh:
        return fh.read()


if sys.argv[1:]:
    server.run(sys.argv[1], port=int(sys.argv[2]))
else:
    server.run("stdio")
