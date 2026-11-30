#!/usr/bin/env python3
"""Score Pilot 3: exact match and invalid-form rate (IFR) of every model.

  python audit/score_audit.py --out audit/outputs

For each response, the first Kazakh word (first maximal run of Kazakh Cyrillic letters,
lower-cased, NFC) is extracted. Exact match: word == grammar target. Words that begin with
the requested stem (or with its voiced variant, e.g. кітаб- for кітап) have a known stem
and are judged by the FSA + lexicon checker of Table IV (all 1,631 UniMorph stems);
IFR = share of these words that the checker rejects. Other words are counted separately.
95% CIs: cluster bootstrap over stems (2,000 resamples, seed 42), as for Table IV.
Writes <out>/audit_metrics.json and <out>/generations_scored.csv.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.stdout.reconfigure(encoding="utf-8")
import pilot_data as pdx  # noqa: E402
from kazakh_fsa import VOICE  # noqa: E402

LETTERS = "".join(sorted(pdx.KAZAKH_LETTERS))
WORD_RE = re.compile("[" + LETTERS + LETTERS.upper() + "]+")
N_BOOT = 2000


def first_word(text: str):
    m = WORD_RE.search(unicodedata.normalize("NFC", text))
    return pdx.normalize(m.group(0)) if m else None


def known_stem(word: str, stem: str) -> bool:
    if word.startswith(stem):
        return True
    return stem[-1] in VOICE and word.startswith(stem[:-1] + VOICE[stem[-1]])


def ratio_ci(rows, num_key, den_key, seed=pdx.SEED):
    """Rate sum(num)/sum(den) with a 95% cluster-bootstrap CI over stems."""
    by = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        by[r["stem"]][0] += int(r[num_key])
        by[r["stem"]][1] += int(r[den_key])
    stems = sorted(by)
    M = np.array([by[s] for s in stems], dtype=float)
    num, den = M.sum(0)
    if den == 0:
        return dict(num=0, den=0, rate=None, ci95=None)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(N_BOOT):
        s = M[rng.integers(0, len(stems), len(stems))].sum(0)
        if s[1] > 0:
            boot.append(s[0] / s[1])
    return dict(num=int(num), den=int(den), rate=float(num / den),
                ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=HERE.parent / "data")
    ap.add_argument("--out", type=Path, default=HERE / "outputs")
    args = ap.parse_args()
    prompts = {p["prompt_id"]: p for p in map(json.loads, open(args.out / "prompts.jsonl", encoding="utf-8"))}
    gens = [json.loads(l) for l in open(args.out / "generations.jsonl", encoding="utf-8")]
    D = pdx.load(pdx.unimorph_path(args.data_dir))
    dfa = pdx.LexiconDFA(D["lemmas"])          # = Table IV "FSA + lexicon"

    rows = []
    for g in gens:
        p = prompts[g["prompt_id"]]
        w = first_word(g["response"])
        ks = bool(w) and known_stem(w, p["stem"])
        acc = bool(w) and dfa.accepts(w)
        rows.append(dict(model=g["model"], seed=g["seed"], prompt_id=g["prompt_id"], stem=p["stem"],
                         chain=p["chain"], chain_len=p["chain_len"], target=p["target"], response=g["response"],
                         word=w or "", has_word=int(bool(w)), exact=int(w == p["target"]),
                         known_stem=int(ks), other_word=int(bool(w) and not ks),
                         checker_accepts=int(acc), rejected_known=int(ks and not acc),
                         accepted_known=int(ks and acc), valid_not_exact=int(ks and acc and w != p["target"]),
                         n_kazakh_words=len(WORD_RE.findall(unicodedata.normalize("NFC", g["response"]))),
                         one=1))
    out = dict(n_boot=N_BOOT, seed=pdx.SEED, checker="FSA + lexicon (1,631 UniMorph stems)", models={})
    for model in sorted({r["model"] for r in rows}):
        R = [r for r in rows if r["model"] == model]
        m = dict(generations=len(R), seeds=sorted({r["seed"] for r in R}),
                 no_kazakh_word=sum(1 - r["has_word"] for r in R),
                 single_word_responses=sum(1 for r in R if r["n_kazakh_words"] == 1),
                 known_stem_words=sum(r["known_stem"] for r in R), other_words=sum(r["other_word"] for r in R),
                 exact_match=ratio_ci(R, "exact", "one"),
                 ifr=ratio_ci(R, "rejected_known", "known_stem"),
                 valid_but_not_exact=ratio_ci(R, "valid_not_exact", "known_stem"),
                 exact_matches_rejected_by_checker=sum(1 for r in R if r["exact"] and not r["checker_accepts"]),
                 by_chain_length={}, by_chain={}, by_seed={})
        for L in sorted({r["chain_len"] for r in R}):
            S = [r for r in R if r["chain_len"] == L]
            m["by_chain_length"][L] = dict(exact_match=ratio_ci(S, "exact", "one"),
                                           ifr=ratio_ci(S, "rejected_known", "known_stem"))
        for c in sorted({r["chain"] for r in R}):
            S = [r for r in R if r["chain"] == c]
            m["by_chain"][c] = dict(exact_match=ratio_ci(S, "exact", "one"),
                                    ifr=ratio_ci(S, "rejected_known", "known_stem"))
        for s in sorted({r["seed"] for r in R}):
            S = [r for r in R if r["seed"] == s]
            m["by_seed"][s] = dict(exact_match=sum(r["exact"] for r in S) / len(S),
                                   ifr=(sum(r["rejected_known"] for r in S) / sum(r["known_stem"] for r in S))
                                   if sum(r["known_stem"] for r in S) else None)
        m["rejected_examples"] = collections.Counter(
            (r["word"], r["target"]) for r in R if r["rejected_known"]).most_common(25)
        out["models"][model] = m
    (args.out / "audit_metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    cols = ["model", "seed", "prompt_id", "stem", "chain", "chain_len", "target", "word", "exact", "known_stem",
            "other_word", "checker_accepts", "n_kazakh_words", "response"]
    with open(args.out / "generations_scored.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    for model, m in out["models"].items():
        em, ifr = m["exact_match"], m["ifr"]
        print(f"{model}: EM {em['num']}/{em['den']} = {100 * em['rate']:.1f}% {[round(100 * x, 1) for x in em['ci95']]}; "
              f"IFR {ifr['num']}/{ifr['den']} = {100 * ifr['rate']:.1f}% {[round(100 * x, 1) for x in ifr['ci95']]}; "
              f"other words {m['other_words']}, no word {m['no_kazakh_word']}, single-word responses {m['single_word_responses']}")
        for L, v in m["by_chain_length"].items():
            print(f"   chain length {L}: EM {100 * v['exact_match']['rate']:.1f}%  IFR "
                  f"{v['ifr']['num']}/{v['ifr']['den']} = {100 * v['ifr']['rate']:.1f}%")


if __name__ == "__main__":
    main()
