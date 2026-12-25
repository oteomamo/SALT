# -*- coding: utf-8 -*-
"""What salt_compress does to a text before anything is selected from it.

The text is split the way a chat message is, by line and by sentence, in
the order it was written, and a short line such as "Door code: 4471" is a
unit of its own. What stands between angle brackets is text ("< 2 mg/l",
an address, a placeholder), unless the whole thing is a web page.
"""

import html
import re

# a page is told by how it opens, and nothing between angle brackets in it
# is text. A piece of one is told by its closing tags, and only the names
# HTML has are taken for tags there
_PAGE_RE = re.compile(r"[\s\ufeff]*(?:<\?xml[^>]*>\s*"
                      r"|<!--[^-]*(?:-(?!->)[^-]*)*-->\s*)*"
                      r"<(?:!doctype\s+html|html|head|body)\b",
                      re.IGNORECASE)
_OPENS_RE = re.compile(r"^[ \t\ufeff]*<(?:!doctype\s+html|html)\b",
                       re.IGNORECASE | re.MULTILINE)
_HIDDEN_RE = re.compile(r"<(script|style|svg|template|noscript)\b|<!--",
                        re.IGNORECASE)
_INLINE = ("a|abbr|b|bdi|big|cite|code|del|dfn|em|font|i|img|ins|kbd|label|"
           "mark|q|s|samp|small|span|strike|strong|sub|sup|time|tt|u|var|wbr")
_BLOCK = ("address|article|aside|blockquote|body|br|button|caption|center|"
          "dd|details|div|dl|dt|figcaption|figure|footer|form|h[1-6]|head|"
          "header|hr|html|iframe|input|li|link|main|meta|nav|ol|option|p|"
          "picture|pre|section|select|source|summary|table|tbody|textarea|"
          "tfoot|thead|title|tr|ul|video")
_ROW_RE = re.compile(r"</?(?:tr|table)\b[^<>]*>", re.IGNORECASE)
_CELL_RE = re.compile(r"<t[dh]\b[^<>]*>", re.IGNORECASE)
_TAG_RE = re.compile(
    rf"</?(?:(?P<inline>{_INLINE}|t[dh])|{_BLOCK})(?:\s[^<>]*)?/?>",
    re.IGNORECASE)
_ANY_TAG_RE = re.compile(
    rf"</?(?:(?P<inline>(?:{_INLINE}|t[dh])\b)|[a-z!?])[^<>]*>", re.IGNORECASE)
_CLOSING_RE = re.compile(rf"</(?:{_INLINE}|{_BLOCK}|t[dh])\s*>", re.IGNORECASE)
# no sign has a number this long, and unescape fails on a very long one
_CODE_RE = re.compile(r"&#\d{8,};?")
# this many closing tags make a text a piece of a page rather than a text
# about tags
PAGE_TAGS = 5

# a link ends where a value, an attribute or a sentence goes on
_LINK_RE = re.compile(
    r"(?<=\()(?:https?://|www\.)(?:[^\s\"'<>,|\\()，。、；）]|\([^\s()]*\))+"
    r"|(?:https?://|www\.)[^\s\"'<>,|\\，。、；）]+", re.IGNORECASE)
# a file written into the text, such as a picture in a markdown page
_DATA_RE = re.compile(r"data:[\w.+/;=-]*;base64,[\w+/=%-]+")
# notes typed without capitals end their sentences all the same
_END_RE = re.compile(r"(?<=[.!?])\s+")
# writing that needs neither a capital nor a space after a full stop
_STOP_RE = re.compile(r"[。！？।۔][」』”’）)]*")
# between two items of a list
_ITEM_RE = re.compile(r"(?<=[,;،؛]) ")
# no word is this long: data without spaces
_RUN_RE = re.compile(r"[!-~]{200,}")
# a word of code or data: a digit in it, or a sign between its letters
_ODD_RE = re.compile(r"[\d_]|\w[!-&(-,./:-@\[-`{-~]+\w")


def _page_at(text):
    """Where the web page begins and ends that a text is, or that most of
    it is, under a line about it or in a fence. None without one."""
    if _PAGE_RE.match(text):
        return 0, len(text)
    opens = _OPENS_RE.search(text)
    if opens is None:
        return None
    close = text.lower().rfind("</html>")
    end = close + 7 if close > opens.start() else len(text)
    return ((opens.start(), end) if 2 * (end - opens.start()) > len(text)
            else None)


def _shown(text):
    """A page without its scripts, styles, drawings and comments. One that
    is never closed stays, and is looked for once."""
    out, at, endless = [], 0, set()
    for m in _HIDDEN_RE.finditer(text):
        name = (m[1] or "").lower()
        if m.start() < at or name in endless:
            continue
        end = re.compile(rf"</{name}\s*>" if name else "-->",
                         re.IGNORECASE).search(text, m.end())
        if end is None:
            endless.add(name)
            continue
        out += [text[at:m.start()], " "]
        at = end.end()
    return "".join(out) + text[at:]


def _row(text):
    """The cells of a row on one line, unless they hold whole paragraphs."""
    cells = text.split("\x1f")
    row = " | ".join(" ".join(cell.split()) for cell in cells)
    if len(cells) < 3 or len(row) > 500:
        row = " | ".join(map(str.strip, cells))
    return row.removeprefix(" | ")


def page_text(text):
    """A web page without its tags, and any other text as it is. A row of
    a table is one line."""
    at = _page_at(text)
    if at and at != (0, len(text)):
        return (text[:at[0]] + page_text(text[at[0]:at[1]]) + "\n"
                + text[at[1]:])
    if at:
        text, tags = _shown(text), _ANY_TAG_RE
    elif len(_CLOSING_RE.findall(text)) >= PAGE_TAGS:
        tags = _TAG_RE
    else:
        return text
    text = _CELL_RE.sub("\x1f", _ROW_RE.sub("\x1e", _CODE_RE.sub("", text)))
    text = tags.sub(lambda m: "" if m.group("inline") else "\n", text)
    return "\n\n".join(map(_row, html.unescape(text).split("\x1e")))


def _odd(words):
    return sum(bool(_ODD_RE.search(w)) for w in words) / len(words)


def _unwrap(lines):
    """The lines of a text, with a paragraph that was wrapped at a column
    put back into one. Its lines are full, the next word did not fit, its
    sentences run on from line to line and are made of words, which no
    list, log or table is."""
    out, block, known = [], [], 0
    for line in [*map(str.strip, lines), ""]:
        if line:
            block.append(line)
            continue
        width = max(map(len, block)) if len(block) > 2 else known
        pairs = list(zip(block, block[1:]))
        full = sum(len(a) + 1 + len(b.split()[0]) > width for a, b in pairs)
        runs = sum(b[0].isalpha() and not b[0].isupper() for _, b in pairs)
        words = " ".join(block).split()
        if (pairs and 40 <= width <= 120 and full >= 0.8 * len(pairs)
                and 4 * runs >= len(pairs)
                and _odd(words) <= 0.4
                and _odd([line.split()[0] for line in block]) <= 0.4):
            block, known = [" ".join(block)], width
        out += block
        block = []
    return out


def _open_run(match):
    """Data without spaces, one record or field a line. What has nowhere to
    be cut is a picture or a key, and leaves <data> in its place."""
    run = re.sub(r"[}\]]+[,;]?|(?:</[^<>]*>|/>)+", r"\g<0>\n", match.group())
    return _RUN_RE.sub("<data>", re.sub(r"[,;](?!\n)", r"\g<0> ", run))


def cut_long(sentence, tokenizer, size=250):
    """A sentence that is too long for the encoder, in pieces. One that
    lists things is cut between two of them into pieces of about `size`
    characters, so that a small budget has room for some of the list and
    for what it is a list of. A table and code are cut between two words."""
    from salt.engine.session_trie import _chunk_by_tokens

    whole = _chunk_by_tokens(sentence, tokenizer)
    if (len(whole) == 1 or sentence.count("|") > 1
            or sentence.startswith("```")):
        return whole
    pieces, depth = [], 0
    for item in _ITEM_RE.split(sentence):
        room = 3 * size if depth else size   # a bracket stays in one piece
        if pieces and len(pieces[-1]) + len(item) < room:
            pieces[-1] += f" {item}"
        else:
            pieces.append(item)
        depth = max(0, depth + sum((c in "({") - (c in ")}") for c in item))
    return [part for piece in pieces
            for part in _chunk_by_tokens(piece, tokenizer)]


def prepare_text(text, tokenizer):
    """The units a selection picks from, in their order: every line and
    sentence with a letter or a digit in it. A link becomes <url> and
    leaves the sentence around it.

    Returns (units, the number of words that came in).
    """
    from salt.chat.pdfio import _split_block_sentences
    from salt.engine.chat_text import (clean_chat_text, is_protected_chat_unit,
                                       join_short_units)
    from salt.engine.sentence_filter import _url_placeholder

    text = _LINK_RE.sub(_url_placeholder, clean_chat_text(page_text(text)))
    text = _RUN_RE.sub(_open_run, _DATA_RE.sub("<data>", text))
    units = []
    for line in _unwrap(text.splitlines()):
        for sentence in _split_block_sentences(line, tags=False):
            for part in _STOP_RE.sub(r"\g<0>\n", sentence).splitlines():
                for unit in (_END_RE.split(part)
                             if len(part.split()) > 40 else [part.strip()]):
                    if any(c.isalnum() for c in unit.replace("<url>", "")):
                        units += cut_long(unit, tokenizer)
    units = join_short_units(
        units, lambda u: is_protected_chat_unit(u) or u.startswith("```"))
    # a paragraph without spaces has as many words as sentences
    return units, max(len(text.split()), sum(len(u.split()) for u in units))


def asked_for(engine, question):
    """What the selection looks for, from a question or from none."""
    from salt.engine.compressor import enrich_query
    keywords, vector, nouns, _ = enrich_query(
        question, engine.tokenizer, engine.model, engine.device,
        engine.args.extended_stopwords, engine.args.bge_prefix)
    return {"query_keywords": keywords, "query_embedding": vector,
            "query_proper_nouns": nouns}


def pick(engine, rows, asked, word_budget):
    """The sentences of a text that serve a question best, or that cover
    the text best without one.

    A budget too small for any whole sentence is raised to one, so a short
    text comes back as its best sentence rather than as nothing.

    Returns (their places in the text, the word budget, the share of the
    text's themes they cover).
    """
    from salt.engine.celf import coverage_select
    from salt.engine.chat_text import is_short_unit
    from salt.engine.trie_core import profile_themes
    sizes = [row["n_words"] for row in rows]
    if sum(sizes) <= word_budget:
        return [row["sent_idx"] for row in rows], word_budget, 1.0
    args = engine.args
    kw_df, themes = profile_themes(rows, args.theme_percentile)

    def select(rows, words):
        return coverage_select(rows, kw_df, themes, words, lam=args.lam,
                               query_mass_ratio=args.query_mass, **asked)

    whole = [n for n, row in zip(sizes, rows)
             if not is_short_unit(row["text"])] or sizes
    wanted, tight = word_budget, word_budget < min(whole)
    if tight:
        word_budget = max(whole)
    selected, stats = select(rows, word_budget)
    while tight and len(selected) > 1:
        left = {sr.sent_idx for sr in selected}
        word_budget = stats["words_used"] - 1
        selected, stats = select(
            [row for row in rows if row["sent_idx"] in left], word_budget)
    if tight and stats["words_used"] <= wanted:
        # a short line serves best, and others fit beside it
        word_budget = wanted
        selected, stats = select(rows, word_budget)
    return (sorted(sr.sent_idx for sr in selected), word_budget,
            stats.get("theme_coverage_pct", 0))
