#!/usr/bin/env python3
"""Existing-tool baselines on the pilot test set (Table IV rows "Apertium analyser" and "Hunspell").

  python baselines/run_existing_tools.py --out results/existing_tools

Downloads (once, into --data-dir, checked by SHA-256): UniMorph kaz.noun.tsv, the official
apertium-kaz package and the Debian hunspell-kk package. Rebuilds the pilot test set
(seed 42) and scores both tools exactly like the pilot classifiers. Writes
<out>/metrics.json (aggregate numbers only) and <out>/per_item/*.csv (per-item decisions;
these contain UniMorph forms and are not part of the public repository).
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")

import pilot_data as pdx  # noqa: E402
from apertium_checker import (APERTIUM_DEB_SHA256, APERTIUM_DEB_URL, APERTIUM_VERSION,  # noqa: E402
                              ApertiumChecker, extract_deb)
from hunspell_checker import (HUNSPELL_DEB_SHA256, HUNSPELL_DEB_URL, HUNSPELL_VERSION,  # noqa: E402
                              WANTED as HUNSPELL_FILES, HunspellChecker)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=HERE.parent / "data")
    ap.add_argument("--unimorph", type=Path, default=None, help="local kaz.noun.tsv (default: download)")
    ap.add_argument("--out", type=Path, default=HERE.parent / "results" / "existing_tools")
    ap.add_argument("--reference-items", type=Path, default=None,
                    help="pilot test_items_predictions.csv; if given, the rebuilt test set must match it")
    args = ap.parse_args()
    t0 = time.time()

    unimorph = pdx.unimorph_path(args.data_dir, args.unimorph)
    D = pdx.load(unimorph)
    te = D["te"]
    same = pdx.check_items(te, args.reference_items) if args.reference_items else None
    if same is False:
        raise SystemExit("rebuilt test items differ from the reference file")

    # ---- Apertium
    deb = pdx.fetch(APERTIUM_DEB_URL, args.data_dir / "apertium-kaz.deb", APERTIUM_DEB_SHA256)
    files = extract_deb(deb, args.data_dir / "apertium-kaz")
    ap_checker = ApertiumChecker(files["kaz.automorf.hfst"])
    t = time.time()
    ap_valid = [ap_checker.is_valid(it.form) for it in te]
    ap_seconds = time.time() - t
    n_err_only = sum(1 for it in te if ap_checker.analyses(it.form) and not ap_checker.is_valid(it.form))

    # ---- Hunspell
    hdeb = pdx.fetch(HUNSPELL_DEB_URL, args.data_dir / "hunspell-kk.deb", HUNSPELL_DEB_SHA256)
    hfiles = extract_deb(hdeb, args.data_dir / "hunspell-kk", wanted=HUNSPELL_FILES)
    hs_checker = HunspellChecker(hfiles["kk_KZ.aff"])
    t = time.time()
    hs_valid = [hs_checker.is_valid(it.form) for it in te]
    hs_seconds = time.time() - t

    preds = {"Apertium analyser": [int(not v) for v in ap_valid],
             "Hunspell (kk_KZ)": [int(not v) for v in hs_valid]}
    out = dict(
        seed=pdx.SEED,
        test_set=dict(items=len(te), lemmas=len({it.lemma for it in te}),
                      valid=sum(1 for it in te if it.label == 0), invalid=sum(1 for it in te if it.label == 1),
                      matches_reference_items=same),
        tools={
            "Apertium analyser": dict(version=APERTIUM_VERSION, url=APERTIUM_DEB_URL, deb_sha256=APERTIUM_DEB_SHA256,
                                      analyser_sha256=pdx.sha256(files["kaz.automorf.hfst"]),
                                      rule="valid iff at least one analysis without an <err...> tag",
                                      items_with_only_err_analyses=n_err_only, lookup_seconds=ap_seconds),
            "Hunspell (kk_KZ)": dict(version=HUNSPELL_VERSION, url=HUNSPELL_DEB_URL, deb_sha256=HUNSPELL_DEB_SHA256,
                                     aff_sha256=pdx.sha256(hfiles["kk_KZ.aff"]),
                                     dic_sha256=pdx.sha256(hfiles["kk_KZ.dic"]),
                                     rule="valid iff Hunspell (spylls) accepts the word", lookup_seconds=hs_seconds),
        },
        evaluation={name: pdx.evaluate(te, p) for name, p in preds.items()},
        probe_words={w: dict(gold="invalid" if lab else "valid",
                             apertium="valid" if ap_checker.is_valid(w) else "invalid",
                             apertium_analyses=list(ap_checker.analyses(w)),
                             hunspell="valid" if hs_checker.is_valid(w) else "invalid")
                     for w, lab in pdx.PROBE.items()},
        versions=dict(python=platform.python_version(), pyhfst=version("pyhfst"), spylls=version("spylls"),
                      numpy=version("numpy")),
        unimorph_sha256=pdx.sha256(unimorph),
        runtime_seconds=time.time() - t0,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    pdx.write_predictions(args.out / "per_item" / "existing_tools_test_items.csv", te,
                          {"apertium_pred_invalid": preds["Apertium analyser"],
                           "hunspell_pred_invalid": preds["Hunspell (kk_KZ)"]})
    for name, ev in out["evaluation"].items():
        r, ci = ev["results"], ev["ci95"]
        print(f"{name:<18} acc={r['accuracy']:.4f} P={r['precision']:.4f} R={r['recall']:.4f} "
              f"F1={r['f1']:.4f} [{ci['f1'][0]:.4f}, {ci['f1'][1]:.4f}] "
              f"FRR={100 * r['false_block_rate']:.2f}% [{100 * ci['false_block_rate'][0]:.2f}, "
              f"{100 * ci['false_block_rate'][1]:.2f}]  {ev['confusion']}")
    print("test items match reference:", same, "| runtime %.1fs" % out["runtime_seconds"])


if __name__ == "__main__":
    main()
