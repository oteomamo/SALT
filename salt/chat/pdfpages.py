# -*- coding: utf-8 -*-
"""The pages of a PDF on standard output, one JSON value a line: how many
there are, then the text of each, or an object that says why it has none.

pdfio runs this file as a program of its own. A damaged PDF can keep pypdf
busy for good, and a program can be stopped. It imports little because it
starts for every PDF."""

import json
import os
import signal
import sys
import time

PARENT = os.getppid()
deadline = float("inf")


class TooLong(BaseException):
    """Not an Exception, pypdf catches those."""


def tick(*_):
    """Runs once for each second of work."""
    if os.getppid() != PARENT:
        os._exit(1)
    if time.process_time() > deadline:
        raise TooLong


def attempt(work, seconds):
    global deadline
    try:
        deadline = time.process_time() + seconds
        return work()
    except TooLong:
        return {"error": f"still busy with it after {seconds:g} seconds, the "
                         f"file may be damaged"}
    except Exception as exc:
        return {"error": str(exc) or type(exc).__name__}
    finally:
        deadline = float("inf")


def pages_of(path):
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ValueError("PDF support needs pypdf - install it with: "
                         "pip install pypdf") from None
    try:
        # an ordinary page with a dense plot has more parts than it allows
        from pypdf import overwrite_configuration
        overwrite_configuration(stream_parsing_work_maximum_count=10**7)
    except (ImportError, TypeError):
        pass
    reader = PdfReader(path)
    if reader.is_encrypted and not reader.decrypt(""):
        raise ValueError("it is protected by a password")
    return list(reader.pages)


def tell(value):
    print(json.dumps(value), flush=True)


def main(path, seconds):
    if hasattr(signal, "setitimer"):
        signal.signal(signal.SIGPROF, tick)
        signal.setitimer(signal.ITIMER_PROF, 1, 1)
    pages = attempt(lambda: pages_of(path), seconds)
    if isinstance(pages, dict):
        return tell(pages)
    tell(len(pages))
    for page in pages:
        tell(attempt(lambda: page.extract_text() or "", seconds))


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]))
