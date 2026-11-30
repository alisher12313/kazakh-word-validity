#!/usr/bin/env python3
"""Compare spylls with the real hunspell binary on the same words.

  # 1. word list ("^" + word per line) and hunspell pipe output from Debian (see scripts/hunspell_crosscheck.sh)
  python baselines/hunspell_crosscheck.py --words W/words.txt --pipe W/hunspell_pipe.txt --aff DATA/hunspell-kk/kk_KZ.aff

Hunspell's -a (ispell pipe) mode prints one result line per word followed by an empty line:
"*", "+ root" or "-" = accepted; "&", "?" or "#" = rejected.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
from hunspell_checker import HunspellChecker  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", type=Path, required=True)
    ap.add_argument("--pipe", type=Path, required=True)
    ap.add_argument("--aff", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    words = [l[1:] for l in args.words.read_text(encoding="utf-8").splitlines() if l.startswith("^")]
    lines = args.pipe.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("@(#)"), lines[0]
    results = [l for l in lines[1:] if l.strip()]
    assert len(results) == len(words), (len(results), len(words))
    real = [r[0] in "*+-" for r in results]
    chk = HunspellChecker(args.aff)
    spy = [chk.is_valid(w) for w in words]
    disagree = [(w, r, s) for w, r, s in zip(words, real, spy) if r != s]
    out = dict(words=len(words), hunspell_accepts=sum(real), spylls_accepts=sum(spy),
               agreement=1 - len(disagree) / len(words), disagreements=len(disagree), examples=disagree[:20],
               hunspell_banner=lines[0])
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if args.out:
        args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
