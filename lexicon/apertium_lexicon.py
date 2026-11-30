"""Stem lists from the Apertium Kazakh lexicon (apertium-kaz.kaz.lexc).

Common nouns: entries of LEXICON Common whose continuation class is a noun class
(N1, N1-ABBR, N1-ADR, N1-NAT, N1-PL, N1-VN, N1-Ә, N3, N5, N6, N-COMPOUND-PX,
N-COMPOUND-PX-COMMON, N-COMPOUND-PX-PL, N-INFL-NKI), i.e. classes that start with "N"
followed by a digit or a hyphen. Numeral classes (NUM*) also start with "N" but are not
nouns; they are reported separately.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pilot"))

from kazakh_fsa import KAZAKH_LETTERS, normalize  # noqa: E402
from lexc import entries  # noqa: E402

NOUN_CLASS = re.compile(r"^N(\d|-)")


def usable(lemma: str) -> bool:
    """Same filter as the UniMorph preprocessing: one word, Kazakh letters only."""
    w = normalize(lemma)
    return bool(w) and set(w) <= KAZAKH_LETTERS


def lexicon_sets(lexc_path: Path) -> dict:
    E = [e for e in entries(Path(lexc_path).read_text(encoding="utf-8")) if e.upper is not None]
    common = [e for e in E if e.lexicon == "Common"]
    noun_entries = [e for e in common if NOUN_CLASS.match(e.cont)]
    nstar_entries = [e for e in common if e.cont.startswith("N")]
    return dict(
        common_noun_entries=len(noun_entries),
        common_noun_lemmas_raw=len({e.upper for e in noun_entries}),
        noun_classes=sorted({e.cont for e in noun_entries}),
        nstar_lemmas_raw=len({e.upper for e in nstar_entries}),
        # normalized (NFC, lower case) sets used for lookups
        common_nouns={normalize(e.upper) for e in noun_entries},
        common_nouns_usable={normalize(e.upper) for e in noun_entries if usable(e.upper)},
        nstar_usable={normalize(e.upper) for e in nstar_entries if usable(e.upper)},
        any_entry={normalize(e.upper) for e in E},
    )
