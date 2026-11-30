#!/usr/bin/env python3
"""Why does the Apertium analyser reject valid UniMorph forms? (Section IV-A paragraph)

  python baselines/analyse_apertium_errors.py --data-dir DATA --out RUN_DIR

Splits the Apertium false rejections (valid test forms it rejects) into forms with no
analysis at all and forms whose only analyses carry an <err...> tag, and by whether the
lemma is listed in the Apertium lexicon (common-noun stems or any entry). Writes
<out>/apertium_error_analysis.json.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE.parent / "lexicon"))
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")

import pilot_data as pdx  # noqa: E402
from apertium_checker import ApertiumChecker  # noqa: E402
from apertium_lexicon import lexicon_sets  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=HERE.parent / "data")
    ap.add_argument("--out", type=Path, default=HERE.parent / "results" / "existing_tools")
    args = ap.parse_args()
    D = pdx.load(pdx.unimorph_path(args.data_dir))
    te = D["te"]
    chk = ApertiumChecker(args.data_dir / "apertium-kaz" / "kaz.automorf.hfst")
    sets = lexicon_sets(args.data_dir / "apertium-kaz" / "apertium-kaz.kaz.lexc")
    nouns, anyl = sets["common_nouns"], sets["any_entry"]

    out, examples = {}, {}
    for label, name in ((0, "valid"), (1, "invalid")):
        sel = [it for it in te if it.label == label]
        rej = [it for it in sel if not chk.is_valid(it.form)]
        no_analysis = [it for it in rej if not chk.analyses(it.form)]
        err_only = [it for it in rej if chk.analyses(it.form)]
        err_tags = collections.Counter(t for it in err_only for a in chk.analyses(it.form)
                                       for t in re.findall(r"<err[^>]*>", a))
        groups = {}
        for g, pred in (("lemma_in_common_nouns", lambda l: l in nouns),
                        ("lemma_in_any_entry_only", lambda l: l in anyl and l not in nouns),
                        ("lemma_not_in_lexicon", lambda l: l not in anyl)):
            s = [it for it in sel if pred(it.lemma)]
            r = [it for it in s if not chk.is_valid(it.form)]
            groups[g] = dict(lemmas=len({it.lemma for it in s}), items=len(s), rejected=len(r),
                             rejection_rate=len(r) / len(s) if s else None,
                             rejected_no_analysis=sum(1 for it in r if not chk.analyses(it.form)),
                             rejected_err_only=sum(1 for it in r if chk.analyses(it.form)))
        out[name] = dict(items=len(sel), rejected=len(rej), no_analysis=len(no_analysis),
                         only_err_analyses=len(err_only), err_tags=dict(err_tags), by_lemma_group=groups)
        examples[name] = dict(err_only=[(it.lemma, it.form, list(chk.analyses(it.form))[:2]) for it in err_only[:15]],
                              no_analysis=[(it.lemma, it.form) for it in no_analysis[:15]])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "apertium_error_analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    (args.out / "per_item").mkdir(parents=True, exist_ok=True)   # examples contain UniMorph forms
    (args.out / "per_item" / "apertium_error_examples.json").write_text(
        json.dumps(examples, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
