"""
Finite-state grammar of Kazakh nominal inflection (pilot version).

Slot order:  STEM (+PL) (+POSS) (+CASE)
  PL   : plural
  POSS : P1S, P2S (informal), P2SF (formal), P3, P1P
         (2PL / 3PL possessives are string-identical to 2SG / 3)
  CASE : GEN, ACC, DAT, LOC, ABL, INS   (NOM = no suffix)

Allomorphy implemented:
  * vowel harmony (back / front), taken from the last unambiguous vowel;
  * consonant assimilation of the suffix-initial consonant
    (l/d/t, n/d/t, g/k, m/b/p ...), driven by the final sound of the base;
  * stem-final voicing p->b, k->g, q->gh before vowel-initial possessives;
  * pronominal "n" after 3rd-person possessives and -a/-e dative after P1S/P2S.

Because every form is a finite concatenation of finitely many allomorphs, the
set of forms of all lexicon stems is a regular (finite) language. We compile it
into a trie, i.e. an acyclic deterministic finite automaton (DFA), which also
answers the prefix question needed during decoding ("can this partial word
still become a valid word?").
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field

BACK = set("аоұыяё")      # я = йа, ё = йо
FRONT = set("әөүіеэ")
AMBIG = set("иую")         # и = ый/ій, у = ұу/үу/w, ю = йу/йұ
FINAL_VOWEL = set("аәеёоөұүыіэя")
KAZAKH_LETTERS = set("аәбвгғдеёжзийкқлмнңоөпрстуұүфхһцчшщъыіьэюя")

POSS = ("P1S", "P2S", "P2SF", "P3", "P1P")
CASES = ("GEN", "ACC", "DAT", "LOC", "ABL", "INS")
VOICE = {"п": "б", "к": "г", "қ": "ғ"}
DEVOICE = {v: k for k, v in VOICE.items()}


def normalize(word: str) -> str:
    return unicodedata.normalize("NFC", word.strip().lower())


def harmony_classes(s: str) -> tuple[str, ...]:
    """'b' (back) or 'f' (front) from the last vowel.

    A final-syllable и is ambiguous in loanwords (алгоритм-дер but мұхит-тар),
    so both classes are kept; у / ю defer to the preceding vowel (автобус-тар,
    шіркеу-лер). If no vowel decides, both classes are kept (non-determinism).
    """
    for ch in reversed(s):
        if ch == "и":
            return ("b", "f")
        if ch in BACK:
            return ("b",)
        if ch in FRONT:
            return ("f",)
    return ("b", "f")


def is_harmonic(s: str) -> bool:
    has_b = any(ch in BACK for ch in s)
    has_f = any(ch in FRONT for ch in s)
    return not (has_b and has_f)


def final_class(s: str) -> str:
    """Class of the final sound that selects the suffix-initial consonant."""
    t = s.rstrip("ьъ")
    if not t:
        return "V"
    c = t[-1]
    if c in FINAL_VOWEL:
        return "V"            # vowel
    if c in "рйуию":
        return "R"            # sonorants r, j, w
    if c == "л":
        return "L"
    if c in "мнң":
        return "N"            # nasals
    if c in "зж":
        return "Z"            # voiced fricatives
    return "T"                # voiceless consonants and b, v, g, d


def _v(h: str, back: str, front: str) -> str:
    return back if h == "b" else front


def realize(m: str, h: str, fc: str, prev: str | None = None) -> str:
    """Surface form of morpheme m after a base with harmony h and final class fc."""
    if m == "PL":
        c = {"V": "л", "R": "л", "L": "д", "N": "д", "Z": "д", "T": "т"}[fc]
        return c + _v(h, "ар", "ер")
    if m in POSS:
        if fc == "V":
            return {"P1S": "м", "P2S": "ң", "P2SF": _v(h, "ңыз", "ңіз"),
                    "P3": _v(h, "сы", "сі"), "P1P": _v(h, "мыз", "міз")}[m]
        return {"P1S": _v(h, "ым", "ім"), "P2S": _v(h, "ың", "ің"),
                "P2SF": _v(h, "ыңыз", "іңіз"), "P3": _v(h, "ы", "і"),
                "P1P": _v(h, "ымыз", "іміз")}[m]
    # ---- cases ----
    if prev == "P3":  # pronominal n after 3rd-person possessive
        return {"GEN": _v(h, "ның", "нің"), "ACC": "н", "DAT": _v(h, "на", "не"),
                "LOC": _v(h, "нда", "нде"), "ABL": _v(h, "нан", "нен"),
                "INS": "мен"}[m]
    if m == "DAT" and prev in ("P1S", "P2S"):
        return _v(h, "а", "е")
    if m == "GEN":
        c = {"V": "н", "N": "н", "R": "д", "L": "д", "Z": "д", "T": "т"}[fc]
        return c + _v(h, "ың", "ің")
    if m == "ACC":
        c = {"V": "н", "R": "д", "L": "д", "N": "д", "Z": "д", "T": "т"}[fc]
        return c + _v(h, "ы", "і")
    if m == "DAT":
        c = _v(h, "қ", "к") if fc == "T" else _v(h, "ғ", "г")
        return c + _v(h, "а", "е")
    if m == "LOC":
        return ("т" if fc == "T" else "д") + _v(h, "а", "е")
    if m == "ABL":
        c = {"V": "д", "R": "д", "L": "д", "Z": "д", "N": "н", "T": "т"}[fc]
        return c + _v(h, "ан", "ен")
    if m == "INS":
        c = {"V": "м", "R": "м", "L": "м", "N": "м", "Z": "б", "T": "п"}[fc]
        return c + "ен"       # no vowel harmony in the instrumental
    raise ValueError(m)


@dataclass(frozen=True)
class Analysis:
    form: str
    stem: str                       # surface stem (after voicing, e.g. кітаб)
    morphs: tuple[tuple[str, str], ...] = field(default_factory=tuple)  # (tag, string)
    harmony: str = "b"

    @property
    def chain(self) -> tuple[str, ...]:
        return tuple(t for t, _ in self.morphs)

    def boundaries(self) -> list[int]:
        """Character offsets of morpheme boundaries inside the word."""
        out, pos = [], len(self.stem)
        for _, s in self.morphs:
            out.append(pos)
            pos += len(s)
        return out


ALL_CHAINS: list[tuple[str, ...]] = []
for _pl in (False, True):
    for _p in (None,) + POSS:
        for _c in (None,) + CASES:
            ALL_CHAINS.append(tuple(x for x in (("PL" if _pl else None), _p, _c) if x))


def generate(lemma: str, chain: tuple[str, ...]) -> list[Analysis]:
    """All analyses of lemma + chain (several only if the harmony class is unknown)."""
    out = []
    for h in harmony_classes(lemma):
        stem, morphs, prev = lemma, [], None
        for m in chain:
            base = stem + "".join(s for _, s in morphs)
            s = realize(m, h, final_class(base), prev)
            if not morphs and s[0] in "ыі" and stem[-1] in VOICE:
                stem = stem[:-1] + VOICE[stem[-1]]   # p->b, k->g, q->gh
            morphs.append((m, s))
            prev = m
        form = stem + "".join(s for _, s in morphs)
        out.append(Analysis(form, stem, tuple(morphs), h))
    return out


def paradigm(lemma: str) -> dict[str, list[Analysis]]:
    """form -> analyses, for every chain of the grammar (84 chains)."""
    res: dict[str, list[Analysis]] = {}
    for ch in ALL_CHAINS:
        for a in generate(lemma, ch):
            res.setdefault(a.form, []).append(a)
    return res


class LexiconDFA:
    """Trie over the UTF-8 bytes of all forms of all lexicon stems.

    Working on bytes (not characters) matters for byte-level BPE vocabularies:
    a Kazakh Cyrillic letter takes two bytes, and a token may end between them.
    The trie is an acyclic DFA; ``minimized_size`` reports the equivalent
    minimal DFA (same language, merged equivalent states).
    """

    def __init__(self, lemmas):
        self.delta: dict[int, int] = {}      # (state << 8 | byte) -> state
        self.children: list[list[tuple[int, int]]] = [[]]
        self.final: list[bool] = [False]
        self.n_forms = 0
        for lemma in lemmas:
            for form in paradigm(lemma):
                self._add(form.encode("utf-8"))

    def _add(self, w: bytes):
        q = 0
        for b in w:
            key = (q << 8) | b
            nxt = self.delta.get(key)
            if nxt is None:
                nxt = len(self.final)
                self.delta[key] = nxt
                self.children[q].append((b, nxt))
                self.children.append([])
                self.final.append(False)
            q = nxt
        if not self.final[q]:
            self.final[q] = True
            self.n_forms += 1

    @property
    def n_states(self) -> int:
        return len(self.final)

    def minimized_size(self) -> int:
        """Number of states of the minimal DFA (bottom-up signature merging)."""
        cls = [0] * self.n_states
        register: dict[tuple, int] = {}
        for q in range(self.n_states - 1, -1, -1):     # children have larger ids
            sig = (self.final[q], tuple(sorted((b, cls[c]) for b, c in self.children[q])))
            cls[q] = register.setdefault(sig, len(register))
        return len(register)

    def step(self, q, b: int):
        return None if q is None else self.delta.get((q << 8) | b)

    def run(self, w) -> int | None:
        if isinstance(w, str):
            w = w.encode("utf-8")
        q = 0
        for b in w:
            q = self.delta.get((q << 8) | b)
            if q is None:
                return None
        return q

    def accepts(self, w) -> bool:
        q = self.run(w)
        return q is not None and self.final[q]

    def viable_prefix(self, w) -> bool:
        """True if w can still be completed to a valid word (the hard-mask test)."""
        return self.run(w) is not None


# ---------------------------------------------------------------------------
# Lexicon-free fallback (unknown stems): harmonic stem + valid suffix chain
# ---------------------------------------------------------------------------
_REP_STEM = {("b", "V"): "ба", ("b", "R"): "бар", ("b", "L"): "бал", ("b", "N"): "бам",
             ("b", "Z"): "баз", ("b", "T"): "бат", ("f", "V"): "бе", ("f", "R"): "бер",
             ("f", "L"): "бел", ("f", "N"): "бем", ("f", "Z"): "без", ("f", "T"): "бет"}
SUFFIXES: dict[tuple[str, str], set[str]] = {}
for (_h, _fc), _rep in _REP_STEM.items():
    SUFFIXES[(_h, _fc)] = {a.form[len(_rep):] for ch in ALL_CHAINS for a in generate(_rep, ch)}


def accepts_lexicon_free(w: str, min_stem: int = 2) -> bool:
    """Accept w if some split w = stem + rest has a harmonic stem (min_stem+ letters,
    at least one vowel) and rest is a valid suffix chain for that stem's class.
    Stem-final voicing is enforced: п/к/қ may not precede a vowel-initial possessive."""
    for i in range(min_stem, len(w) + 1):
        s, rest = w[:i], w[i:]
        if not any(ch in BACK or ch in FRONT or ch in AMBIG for ch in s):
            continue
        if not is_harmonic(s):
            continue
        if rest == "":
            return True
        if rest[0] in "ыі" and s[-1] in VOICE:
            continue
        fc = final_class(s)
        if any(rest in SUFFIXES[(h, fc)] for h in harmony_classes(s)):
            return True
    return False
