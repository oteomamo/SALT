# -*- coding: utf-8 -*-
"""Regression harness for docs/options.md against the four commands.

Asserts:

  1. Every flag on the page exists, with the choices it lists, and every
     flag of saltChat, saltServe and salt-mcp is on the page. Of the salt
     flags the page leaves the tuning knobs out, and says so.
  2. The default beside a flag is the one a plain run uses, so neither
     side can change alone. A default the program works out later, such as
     the single registered model, is written in words, and the parser
     holds none for it.

Loads no model and needs no GPU.

Usage:
    python scripts/options_regression.py
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if not __debug__:
    sys.exit("this harness is assert-based - run it without python -O")

from salt import compress
from salt.chat import cli, serve
from salt.engine.dataset_modes import resolve_mode_defaults
from salt.mcp import server

PAGE = Path(__file__).resolve().parents[1] / "docs" / "options.md"
PARSERS = {"saltChat": cli.build_parser(), "saltServe": serve.build_parser(),
           "salt": compress.build_parser(), "salt-mcp": server.build_parser()}
# what a table writes for a flag that is not set
UNSET = {"off", "none", "empty", "required", "all", "auto", "derived"}


def read_page():
    """The page as {command: (its text, [(flag, value, default)])}. The
    default is None in the table of switches, which are all off."""
    page = {}
    for part in re.split(r"^## ", PAGE.read_text(encoding="utf-8"),
                         flags=re.M)[1:]:
        text, rows = page.get(part.split()[0], ("", []))
        head = None
        for line in part.splitlines():
            if not line.startswith("|"):
                head = None
                continue
            cells = [cell.strip().replace("\\|", "|") for cell in
                     re.split(r"(?<!\\)\|", line.strip("|"))]
            if head is None:
                head = cells
            elif not set(line) <= set("|- "):
                flag, _, value = re.match(r"`([^` ]+)( ?)([^`]*)`",
                                          cells[0]).groups()
                rows.append((flag, value, cells[1] if head[1] == "Default"
                             else None))
        page[part.split()[0]] = text + part, rows
    assert set(page) == set(PARSERS), set(page)
    return page


def actions(command):
    return {name: a for a in PARSERS[command]._actions
            for name in a.option_strings or [a.dest.upper()]}


def defaults(command):
    parser = PARSERS[command]
    if command != "salt":
        return vars(parser.parse_args([]))
    args = parser.parse_args(["--output", "x"])
    resolve_mode_defaults(args)
    return dict(vars(args), output=None)


def check_flags(page):
    for command, (text, rows) in page.items():
        known = actions(command)
        for flag, value, _ in rows:
            assert flag in known, f"{command} has no {flag}"
            choices = known[flag].choices
            if choices and "|" in value:
                assert set(value.split("|")) == set(choices), (
                    command, flag, value, choices)
        missing = {flag for flag in known if flag.startswith("--")
                   } - set(re.findall(r"--[a-z][a-z-]*", text)) - {"--help"}
        assert not missing or command == "salt", (command, missing)
    print(f"1. {sum(len(rows) for _, rows in page.values())} rows name flags "
          f"that exist, and none of the other three commands' is left out")


def same(cell, default):
    if default in (None, False, "", 0) or default == []:
        return cell.strip("`") in UNSET or " " in cell
    word = cell.split(",")[0].strip("`")
    try:
        return float(word) == float(default)
    except ValueError:
        return word == str(default)


def check_defaults(page):
    n = 0
    for command, (_, rows) in page.items():
        known, held = actions(command), defaults(command)
        told = {flag for flag, _, cell in rows if cell is not None}
        for flag, _, cell in rows:
            default = held[known[flag].dest]
            if cell is None:
                assert flag in told or default in (None, False), (
                    f"{command} {flag} is among the switches that are off, "
                    f"and a plain run has {default!r}")
                continue
            assert same(cell, default), (
                f"{command} {flag}: the page says {cell}, a plain run has "
                f"{default!r}")
            n += 1
    print(f"2. {n} defaults on the page are the ones a plain run has")


def main():
    page = read_page()
    check_flags(page)
    check_defaults(page)
    print("PASS")


if __name__ == "__main__":
    main()
