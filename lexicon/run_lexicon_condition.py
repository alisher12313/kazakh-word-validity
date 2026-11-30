#!/usr/bin/env python3
"""Lexicon condition (Table IV rows "FSA + Apertium lexicon" and "FSA, no lexicon (fallback)").

  python lexicon/run_lexicon_condition.py --out results/lexicon_condition

The stem lexicon of the automaton is built from the common-noun lemmas of the Apertium
Kazakh lexicon (apertium-kaz.kaz.lexc, LEXICON Common, noun continuation classes) instead of
the UniMorph lemmas. On the pilot test set (seed 42), forms of test lemmas that the Apertium
lexicon lists ("covered") are judged by this automaton; forms of the other test lemmas fall
back to the automaton without a lexicon. Both subsets are scored exactly like Table IV.
Writes <out>/metrics.json and <out>/per_item/lexicon_condition_test_items.csv.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE.parent / "baselines"))
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")

import pilot_data as pdx  # noqa: E402
from apertium_checker import APERTIUM_DEB_SHA256, APERTIUM_DEB_URL, APERTIUM_VERSION, extract_deb  # noqa: E402
from apertium_lexicon import lexicon_sets  # noqa: E402


def pct(a, b):
    return dict(n=a, of=b, share=a / b if b else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=HERE.parent / "data")
    ap.add_argument("--unimorph", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=HERE.parent / "results" / "lexicon_condition")
    ap.add_argument("--no-minimize", action="store_true", help="skip the minimal-DFA size (slow)")
    args = ap.parse_args()
    t0 = time.time()

    D = pdx.load(pdx.unimorph_path(args.data_dir, args.unimorph))
    te, lemmas, test = D["te"], D["lemmas"], sorted(D["test"])
    deb = pdx.fetch(APERTIUM_DEB_URL, args.data_dir / "apertium-kaz.deb", APERTIUM_DEB_SHA256)
    lexc = extract_deb(deb, args.data_dir / "apertium-kaz")["apertium-kaz.kaz.lexc"]
    S = lexicon_sets(lexc)
    nouns = S["common_nouns_usable"]

    t = time.time()
    dfa = pdx.LexiconDFA(sorted(nouns))
    build_s = time.time() - t
    dfa_info = dict(lexicon_stems=len(nouns), forms=dfa.n_forms, trie_states=dfa.n_states, build_seconds=build_s)
    if not args.no_minimize:
        t = time.time()
        dfa_info["minimal_dfa_states"] = dfa.minimized_size()
        dfa_info["minimize_seconds"] = time.time() - t

    covered = [it for it in te if it.lemma in nouns]
    uncovered = [it for it in te if it.lemma not in nouns]
    p_cov = [int(not dfa.accepts(it.form)) for it in covered]
    p_unc = [int(not pdx.accepts_lexicon_free(it.form)) for it in uncovered]
    hybrid = [int(not dfa.accepts(it.form)) if it.lemma in nouns else int(not pdx.accepts_lexicon_free(it.form))
              for it in te]
    # references on the same subsets (UniMorph-lexicon automaton = Table IV "FSA + lexicon")
    dfa_um = pdx.LexiconDFA(lemmas)
    ref_cov_um = [int(not dfa_um.accepts(it.form)) for it in covered]
    ref_unc_um = [int(not dfa_um.accepts(it.form)) for it in uncovered]

    out = dict(
        seed=pdx.SEED,
        source=dict(apertium=APERTIUM_VERSION, url=APERTIUM_DEB_URL, lexc_sha256=pdx.sha256(lexc),
                    github="https://github.com/apertium/apertium-kaz (main = 95c6dd0d, identical lexc)"),
        lexicon=dict(common_noun_entries=S["common_noun_entries"], common_noun_lemmas=S["common_noun_lemmas_raw"],
                     noun_classes=S["noun_classes"], usable_common_noun_lemmas=len(nouns),
                     nstar_lemmas_including_numerals=S["nstar_lemmas_raw"],
                     nstar_usable_including_numerals=len(S["nstar_usable"])),
        coverage=dict(
            all_lemmas_common_noun=pct(sum(l in S["common_nouns"] for l in lemmas), len(lemmas)),
            all_lemmas_any_entry=pct(sum(l in S["any_entry"] for l in lemmas), len(lemmas)),
            test_lemmas_common_noun=pct(sum(l in nouns for l in test), len(test)),
            test_lemmas_any_entry=pct(sum(l in S["any_entry"] for l in test), len(test)),
            test_lemmas_nstar_incl_numerals=pct(sum(l in S["nstar_usable"] for l in test), len(test)),
            test_items_covered=pct(len(covered), len(te)),
            test_valid_covered=pct(sum(1 for it in covered if it.label == 0), sum(1 for it in te if it.label == 0)),
            test_invalid_covered=pct(sum(1 for it in covered if it.label == 1), sum(1 for it in te if it.label == 1)),
        ),
        apertium_lexicon_dfa=dfa_info,
        evaluation={
            "FSA + Apertium lexicon (covered lemmas)": pdx.evaluate(covered, p_cov),
            "FSA, no lexicon (uncovered lemmas)": pdx.evaluate(uncovered, p_unc),
            "Combined: Apertium lexicon, fallback for uncovered (all test lemmas)": pdx.evaluate(te, hybrid),
        },
        reference_same_subsets={
            "FSA + UniMorph lexicon on covered lemmas": pdx.evaluate(covered, ref_cov_um),
            "FSA + UniMorph lexicon on uncovered lemmas": pdx.evaluate(uncovered, ref_unc_um),
        },
        probe_words={w: dict(gold="invalid" if lab else "valid",
                             fsa_apertium_lexicon="valid" if dfa.accepts(w) else "invalid")
                     for w, lab in pdx.PROBE.items()},
        versions=dict(python=platform.python_version()),
        runtime_seconds=time.time() - t0,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    cov = {it.lemma for it in covered}
    (args.out / "per_item").mkdir(parents=True, exist_ok=True)   # UniMorph lemmas: not in the public repo
    (args.out / "per_item" / "uncovered_test_lemmas.json").write_text(
        json.dumps(sorted({it.lemma for it in uncovered}), ensure_ascii=False, indent=1), encoding="utf-8")
    pdx.write_predictions(args.out / "per_item" / "lexicon_condition_test_items.csv", te,
                          {"covered": [int(it.lemma in cov) for it in te], "pred_invalid": hybrid})
    print(json.dumps({k: out[k] for k in ("lexicon", "coverage", "apertium_lexicon_dfa")}, ensure_ascii=False, indent=1))
    for name, ev in {**out["evaluation"], **out["reference_same_subsets"]}.items():
        r, ci = ev["results"], ev["ci95"]
        print(f"{name:<70} lemmas={ev['n_lemmas']} items={ev['n_items']} (v={ev['n_valid']}, i={ev['n_invalid']}) "
              f"acc={r['accuracy']:.4f} P={r['precision']:.4f} R={r['recall']:.4f} F1={r['f1']:.4f} "
              f"[{ci['f1'][0]:.4f}, {ci['f1'][1]:.4f}] FRR={100 * r['false_block_rate']:.2f}% "
              f"[{100 * ci['false_block_rate'][0]:.2f}, {100 * ci['false_block_rate'][1]:.2f}] {ev['confusion']}")
    print("runtime %.1fs" % out["runtime_seconds"])


if __name__ == "__main__":
    main()
