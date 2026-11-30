#!/usr/bin/env python3
"""Pilot 3 prompt set: 60 noun stems from the test lemmas x 5 suffix chains = 300 prompts.

  python audit/make_prompts.py --out audit/outputs

Stems: a seeded random sample (seed 42) of the 327 test lemmas for which (a) the grammar
reproduces every UniMorph row of the lemma and (b) the grammar gives exactly one form for
each of the five chains (so the target form is unambiguous). Target = grammar form.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.stdout.reconfigure(encoding="utf-8")
import pilot_data as pdx  # noqa: E402

N_STEMS = 60
CHAINS = {  # chain -> grammatical meaning given in the prompt
    ("GEN",): "singular, genitive case",
    ("PL", "DAT"): "plural, dative case",
    ("P2S", "INS"): "singular, 2nd person singular possessive ('your', informal), instrumental case",
    ("PL", "P1S", "INS"): "plural, 1st person singular possessive ('my'), instrumental case",
    ("PL", "P3", "LOC"): "plural, 3rd person possessive ('his/her/their'), locative case",
}
TEMPLATE = ("Write the Kazakh noun «{stem}» in this grammatical form: {meaning}. "
            "Answer with the inflected Kazakh word only.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=HERE.parent / "data")
    ap.add_argument("--out", type=Path, default=HERE / "outputs")
    args = ap.parse_args()
    D = pdx.load(pdx.unimorph_path(args.data_dir))
    missed = {lemma for _, lemma, _, _ in D["misses"]}
    eligible = []
    for lemma in sorted(D["test"]):
        if lemma in missed:
            continue
        forms = {ch: {a.form for a in pdx.generate(lemma, ch)} for ch in CHAINS}
        if all(len(f) == 1 for f in forms.values()):
            eligible.append(lemma)
    stems = sorted(random.Random(pdx.SEED).sample(eligible, N_STEMS))
    prompts = []
    for stem in stems:
        for ch, meaning in CHAINS.items():
            (target,) = {a.form for a in pdx.generate(stem, ch)}
            prompts.append(dict(prompt_id=f"{stem}|{'+'.join(ch)}", stem=stem, chain="+".join(ch),
                                chain_len=len(ch), meaning=meaning, target=target,
                                prompt=TEMPLATE.format(stem=stem, meaning=meaning)))
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "prompts.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for p in prompts:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    meta = dict(seed=pdx.SEED, test_lemmas=len(D["test"]), lemmas_with_coverage_misses=len(missed & D["test"]),
                eligible_stems=len(eligible), stems=stems, chains=["+".join(c) for c in CHAINS],
                template=TEMPLATE, prompts=len(prompts))
    (args.out / "prompts_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "stems"}, ensure_ascii=False, indent=1))
    print("example:", prompts[3]["prompt"], "->", prompts[3]["target"])


if __name__ == "__main__":
    main()
