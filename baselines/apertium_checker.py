"""Apertium Kazakh analyser as a binary validity checker.

A word is valid if the analyser (kaz.automorf.hfst from the official apertium-kaz package)
returns at least one analysis without an <err...> tag. Apertium-kaz also analyses common
misspellings and marks them with tags such as <err_orth>; those analyses do not count.

The analyser is read with pyhfst (pure Python HFST optimized-lookup reader).
"""
from __future__ import annotations

import io
import tarfile
from functools import lru_cache
from pathlib import Path

import pyhfst

# Official Apertium nightly package; its build commit 95c6dd0d is also the head of
# https://github.com/apertium/apertium-kaz (branch main) as of 30 November 2026.
APERTIUM_DEB_URL = ("https://apertium.projectjj.com/apt/nightly/pool/main/a/apertium-kaz/"
                    "apertium-kaz_0.1.0+g2602~95c6dd0d-1~sid1_all.deb")
APERTIUM_DEB_SHA256 = "9dc2d0e7b315237692a7103f15c731b397717c05032cbe48029c6f97d9f752ae"
APERTIUM_VERSION = "apertium-kaz 0.1.0+g2602~95c6dd0d (nightly .deb)"
WANTED = {"kaz.automorf.hfst", "apertium-kaz.kaz.lexc", "copyright"}


def extract_deb(deb: Path, dest: Path, wanted=WANTED) -> dict[str, Path]:
    """Extract the wanted files from a .deb (ar archive with data.tar.xz)."""
    data = Path(deb).read_bytes()
    if data[:8] != b"!<arch>\n":
        raise ValueError(f"{deb} is not a .deb (ar) archive")
    pos, members = 8, {}
    while pos + 60 <= len(data):
        hdr = data[pos:pos + 60]
        name = hdr[:16].decode().strip().rstrip("/")
        size = int(hdr[48:58].decode().strip())
        members[name] = data[pos + 60:pos + 60 + size]
        pos += 60 + size + (size % 2)
    key = next(k for k in members if k.startswith("data.tar"))
    out = {}
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(members[key])) as tf:
        for m in tf.getmembers():
            base = m.name.rsplit("/", 1)[-1]
            if m.isfile() and base in wanted:
                target = dest / base
                target.write_bytes(tf.extractfile(m).read())
                out[base] = target
    return out


class ApertiumChecker:
    def __init__(self, hfst_path: Path):
        self.path = Path(hfst_path)
        self._t = pyhfst.HfstInputStream(str(self.path)).read()

    @lru_cache(maxsize=None)
    def analyses(self, word: str) -> tuple[str, ...]:
        return tuple(a[0] for a in self._t.lookup(word))

    def is_valid(self, word: str) -> bool:
        return any("<err" not in a for a in self.analyses(word))
