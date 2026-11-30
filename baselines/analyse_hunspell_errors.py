#!/usr/bin/env python3
"""Why does Hunspell (kk_KZ) reject valid UniMorph forms? Splits its false rejections by
whether the lemma is a stem in kk_KZ.dic. Writes <out>/hunspell_error_analysis.json.

  python baselines/analyse_hunspell_errors.py --data-dir DATA --out RUN_DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")

import pilot_data as pdx  # noqa: E402
from hunspell_checker import HunspellChecker  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=HERE.parent / "data")
    ap.add_argument("--out", type=Path, default=HERE.parent / "results" / "existing_tools")
    args = ap.parse_args()
    te = pdx.load(pdx.unimorph_path(args.data_dir))["te"]
    dic = args.data_dir / "hunspell-kk" / "kk_KZ.dic"
    stems = {pdx.normalize(l.split("/", 1)[0]) for l in dic.read_text(encoding="utf-8-sig").splitlines()[1:] if l.strip()}
    chk = HunspellChecker(dic.with_suffix(".aff"))
    out, examples = {"dic_stems": len(stems)}, {}
    for label, name in ((0, "valid"), (1, "invalid")):
        sel = [it for it in te if it.label == label]
        g = {}
        for grp, pred in (("lemma_in_dic", lambda l: l in stems), ("lemma_not_in_dic", lambda l: l not in stems)):
            s = [it for it in sel if pred(it.lemma)]
            r = [it for it in s if not chk.is_valid(it.form)]
            g[grp] = dict(lemmas=len({it.lemma for it in s}), items=len(s), rejected=len(r),
                          rejection_rate=len(r) / len(s) if s else None)
            examples[f"{name}/{grp}"] = [(it.lemma, it.form) for it in r[:12]]
        out[name] = g
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "hunspell_error_analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    (args.out / "per_item").mkdir(parents=True, exist_ok=True)   # examples contain UniMorph forms
    (args.out / "per_item" / "hunspell_error_examples.json").write_text(
        json.dumps(examples, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
