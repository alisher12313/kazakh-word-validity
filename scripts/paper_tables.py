#!/usr/bin/env python3
"""Print the LaTeX rows of the paper's tables from the JSON outputs (no hand-copied numbers).

  python scripts/paper_tables.py --existing results/existing_tools/metrics.json \
      --lexicon results/lexicon_condition/metrics.json --audit audit/outputs/audit_metrics.json

Formats as in Table IV: Acc/P/R/F1 with 3 decimals; FRR in % with 2 decimals below 1 %,
otherwise 1 decimal; 95% cluster-bootstrap intervals in brackets.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")


def frr(x: float, lo: float, hi: float) -> str:
    v = 100 * x
    d = 2 if v < 1 else 1
    return r"\makecell{%.*f\\{\scriptsize[%.*f, %.*f]}}" % (d, v, d, 100 * lo, d, 100 * hi)


def row(label: str, ev: dict) -> str:
    r, ci = ev["results"], ev["ci95"]
    return (f"{label} & {r['accuracy']:.3f} & {r['precision']:.3f} & {r['recall']:.3f} & "
            r"\makecell{%.3f\\{\scriptsize[%.3f, %.3f]}}" % (r["f1"], ci["f1"][0], ci["f1"][1])
            + " & " + frr(r["false_block_rate"], *ci["false_block_rate"]) + r" \\")


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--existing", type=Path)
    ap.add_argument("--lexicon", type=Path)
    ap.add_argument("--audit", type=Path)
    args = ap.parse_args()
    if args.existing:
        m = json.loads(args.existing.read_text("utf-8"))
        print("% Table IV, existing tools (" + str(args.existing) + ")")
        print(row("Apertium analyser", m["evaluation"]["Apertium analyser"]))
        print(row("Hunspell (kk\\_KZ)", m["evaluation"]["Hunspell (kk_KZ)"]))
    if args.lexicon:
        m = json.loads(args.lexicon.read_text("utf-8"))
        ev = m["evaluation"]
        print("% Table IV, lexicon condition (" + str(args.lexicon) + ")")
        print(row("FSA + Apertium lex.$^{a}$", ev["FSA + Apertium lexicon (covered lemmas)"]))
        print(row("FSA, no lexicon$^{b}$", ev["FSA, no lexicon (uncovered lemmas)"]))
        c = ev["Combined: Apertium lexicon, fallback for uncovered (all test lemmas)"]
        print("% combined:", row("combined", c))
        for k, v in m["coverage"].items():
            print(f"% coverage {k}: {v['n']}/{v['of']} = {pct(v['share'])}%")
        for k in ("FSA + Apertium lexicon (covered lemmas)", "FSA, no lexicon (uncovered lemmas)"):
            e = ev[k]
            print(f"% {k}: lemmas={e['n_lemmas']} items={e['n_items']} valid={e['n_valid']} invalid={e['n_invalid']}")
    if args.audit:
        m = json.loads(args.audit.read_text("utf-8"))
        print("% Pilot 3 (" + str(args.audit) + ")")
        M = [m["models"][k] for k in ("qwen2.5:1.5b", "qwen2.5:7b")]

        def cell(v):
            return r"\makecell{%s\\{\scriptsize[%s, %s]}}" % (pct(v["rate"]), pct(v["ci95"][0]), pct(v["ci95"][1]))

        print(r"Exact match (\%) & " + " & ".join(cell(v["exact_match"]) for v in M) + r" \\")
        print(r"Words with the requested stem & " + " & ".join(f"{v['known_stem_words']:,}" for v in M) + r" \\")
        print(r"\quad other first words / none & " + " & ".join(f"{v['other_words']:,} / {v['no_kazakh_word']}" for v in M) + r" \\")
        print(r"IFR, all chains (\%) & " + " & ".join(cell(v["ifr"]) for v in M) + r" \\")
        for L in ("1", "2", "3"):
            print(f"IFR, chain length {L} (\\%) & " + " & ".join(pct(v["by_chain_length"][L]["ifr"]["rate"]) for v in M) + r" \\")
        print(r"Valid, not the target (\%) & " + " & ".join(pct(v["valid_but_not_exact"]["rate"]) for v in M) + r" \\")
        for k, v in zip(("qwen2.5:1.5b", "qwen2.5:7b"), M):
            print(f"% {k}: other words + rejected = {v['other_words'] + v['ifr']['num']} of {v['generations']}")
            print(f"%    EM by chain: " + ", ".join(f"{c} {pct(b['exact_match']['rate'])}" for c, b in v["by_chain"].items()))
        for model, v in m["models"].items():
            em, ifr = v["exact_match"], v["ifr"]
            print(f"% {model}: EM {em['num']}/{em['den']} = {pct(em['rate'])} [{pct(em['ci95'][0])}, {pct(em['ci95'][1])}]"
                  f"  IFR {ifr['num']}/{ifr['den']} = {pct(ifr['rate'])} [{pct(ifr['ci95'][0])}, {pct(ifr['ci95'][1])}]"
                  f"  stem words {v['known_stem_words']}  other {v['other_words']}  no word {v['no_kazakh_word']}")
            for L, b in v["by_chain_length"].items():
                print(f"%    length {L}: EM {pct(b['exact_match']['rate'])}  IFR {b['ifr']['num']}/{b['ifr']['den']} = "
                      f"{pct(b['ifr']['rate'])} [{pct(b['ifr']['ci95'][0])}, {pct(b['ifr']['ci95'][1])}]")


if __name__ == "__main__":
    main()
