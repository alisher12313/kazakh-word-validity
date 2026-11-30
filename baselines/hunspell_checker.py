"""Kazakh Hunspell dictionary (hunspell-kk, kk_KZ) as a binary validity checker.

A word is valid if Hunspell accepts it. The dictionary comes from the official Debian
package hunspell-kk 1.1.2-2 (upstream https://github.com/kergalym/myspell-kk,
GPL-2+ or LGPL-2.1+ or MPL-1.1+). Lookup uses spylls, a pure-Python port of Hunspell;
scripts/hunspell_crosscheck.sh compares its decisions with the real hunspell binary.
"""
from __future__ import annotations

from pathlib import Path

from spylls.hunspell import Dictionary

HUNSPELL_DEB_URL = "https://deb.debian.org/debian/pool/main/h/hunspell-kk/hunspell-kk_1.1.2-2_all.deb"
HUNSPELL_DEB_SHA256 = "35e70d03f47eb13bf3d5ca7c9996f0d4bbc8e8dcbf0df72710bcb1259c0227d8"
HUNSPELL_VERSION = "hunspell-kk 1.1.2-2 (Debian), dictionary kk_KZ"
WANTED = {"kk_KZ.aff", "kk_KZ.dic", "copyright"}


class HunspellChecker:
    def __init__(self, aff_path: Path):
        self.prefix = str(Path(aff_path).with_suffix(""))
        self._d = Dictionary.from_files(self.prefix)

    def is_valid(self, word: str) -> bool:
        return bool(self._d.lookup(word))
