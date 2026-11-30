"""Minimal reader for the entries of an HFST lexc file (Apertium-kaz).

An entry line is `upper:lower CONT ;`, `upper CONT ;` or `CONT ;`. `%` escapes the next
character, `!` starts a comment, and `LEXICON Name` starts a sub-lexicon.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

LEXICON_RE = re.compile(r"^\s*LEXICON\s+(\S+)")


@dataclass(frozen=True)
class Entry:
    lexicon: str
    upper: str | None      # unescaped upper side (the lemma for stem entries)
    lower: str | None      # raw lower side (stem with archiphonemes)
    cont: str              # continuation class
    line: int


def _strip_comment(line: str) -> str:
    out, i = [], 0
    while i < len(line):
        ch = line[i]
        if ch == "%" and i + 1 < len(line):
            out.append(line[i:i + 2]); i += 2; continue
        if ch == "!":
            break
        out.append(ch); i += 1
    return "".join(out)


def _split_unescaped(s: str, sep) -> list[str]:
    """Split on unescaped separators (sep is a predicate over a character)."""
    parts, cur, i = [], [], 0
    while i < len(s):
        ch = s[i]
        if ch == "%" and i + 1 < len(s):
            cur.append(s[i:i + 2]); i += 2; continue
        if sep(ch):
            parts.append("".join(cur)); cur = []
        else:
            cur.append(ch)
        i += 1
    parts.append("".join(cur))
    return parts


def unescape(s: str) -> str:
    return re.sub(r"%(.)", r"\1", s)


def entries(text: str):
    lexicon = None
    for n, raw in enumerate(text.splitlines(), 1):
        m = LEXICON_RE.match(raw)
        if m:
            lexicon = m.group(1)
            continue
        line = _strip_comment(raw).strip()
        if not line.endswith(";") or lexicon is None:
            continue
        tokens = [t for t in _split_unescaped(line[:-1].strip(), str.isspace) if t]
        tokens = [t for t in tokens if not t.startswith('"')]          # drop weights / glosses
        if len(tokens) == 1:
            yield Entry(lexicon, None, None, tokens[0], n)
        elif len(tokens) == 2:
            sides = _split_unescaped(tokens[0], lambda c: c == ":")
            upper = unescape(sides[0])
            lower = sides[1] if len(sides) > 1 else sides[0]
            yield Entry(lexicon, upper, lower, tokens[1], n)
