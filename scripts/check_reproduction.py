#!/usr/bin/env python3
"""Check that a rerun of pilot/run_pilot.py reproduces the reference run and the paper.

  python scripts/check_reproduction.py --new RUN_DIR --ref pilot/results [--tex main.tex]

1. metrics.json of the rerun vs. the reference: every value must be identical
   (only the wall-clock fields runtime_seconds and lexicon_dfa.build_seconds may differ).
2. The per-item CSV files must be byte-identical.
3. With --tex: every number in Tables IV (tab:pilot) and V (tab:tokenizers) of the paper
   must equal the number formatted from the rerun.
Exit code 0 if everything matches, 1 otherwise.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
WALL_CLOCK = {("runtime_seconds",), ("lexicon_dfa", "build_seconds")}
CSV_FILES = ["test_items_predictions.csv", "coverage_misses.csv", "fsa_false_blocks_test.csv"]
PILOT_ROWS = ["FSA + lexicon", "FSA, no lexicon", "Char-LR", "Char-LM"]
NUM = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


def diff(a, b, path=()):
    if path in WALL_CLOCK:
        return []
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append(f"{'.'.join(map(str, path + (k,)))}: only in {'new' if k in a else 'ref'}")
            else:
                out += diff(a[k], b[k], path + (k,))
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{'.'.join(map(str, path))}: list length {len(a)} vs {len(b)}"]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += diff(x, y, path + (i,))
        return out
    return [] if a == b else [f"{'.'.join(map(str, path))}: new={a!r} ref={b!r}"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pct(x: float) -> tuple[str, int]:
    """Percent with the paper's rounding: 2 decimals below 1 %, otherwise 1."""
    v = 100 * x
    d = 2 if v < 1 else 1
    return f"{v:.{d}f}", d


def table_block(tex: str, label: str) -> list[str]:
    start = tex.index(r"\label{%s}" % label)
    end = tex.index(r"\end{tabular}", start)
    return tex[start:end].splitlines()


def pilot_expected(m: dict) -> dict[str, list[str]]:
    out = {}
    for name in PILOT_ROWS:
        r, ci = m["results"][name], m["ci95"][name]
        frr, d = pct(r["false_block_rate"])
        lo, hi = ci["false_block_rate"]
        out[name] = [f"{r['accuracy']:.3f}", f"{r['precision']:.3f}", f"{r['recall']:.3f}",
                     f"{r['f1']:.3f}", f"{ci['f1'][0]:.3f}", f"{ci['f1'][1]:.3f}",
                     frr, f"{100 * lo:.{d}f}", f"{100 * hi:.{d}f}"]
    return out


def tokenizer_expected(m: dict) -> dict[str, list[str]]:
    q, l = m["tokenizers"]
    assert q["tokenizer"] == "qwen2" and l["tokenizer"] == "llama-bpe"

    def both(key):
        return [pct(q[key])[0], pct(l[key])[0]]

    return {
        "Tokens per word": [f"{q['morphemes_per_word']:.2f}", f"{q['tokens_per_word']:.2f}",
                            f"{l['tokens_per_word']:.2f}"],
        "Words whose every morpheme boundary": both("morph_aligned_words"),
        "Word-internal token boundaries inside a morpheme": both("inner_boundaries_not_at_morph_boundary"),
        "Word-internal token boundaries inside a letter": both("inner_boundaries_inside_a_letter"),
        "Words with at least one split letter": both("words_with_split_letter"),
        "Tokens beginning with a non-ASCII byte": [f"{q['continuation_tokens']:,}", f"{l['continuation_tokens']:,}"],
        "of which not valid UTF-8": [f"{q['partial_utf8_continuation_tokens']:,}",
                                     f"{l['partial_utf8_continuation_tokens']:,}"],
        "Viable tokens after a known stem": [
            f"{q['viable_after_stem_mean']:.1f}", f"{q['viable_after_stem_median']:.0f}", f"{q['viable_after_stem_max']}",
            f"{l['viable_after_stem_mean']:.1f}", f"{l['viable_after_stem_median']:.0f}", f"{l['viable_after_stem_max']}"],
        "caption: words": [f"{q['words']:,}", f"{l['words']:,}"],
    }


def check_tex(tex: str, m: dict) -> list[str]:
    problems, report = [], []
    lines = table_block(tex, "tab:pilot")
    for name, exp in pilot_expected(m).items():
        row = next((ln for ln in lines if ln.strip().startswith(name + " ") and "&" in ln), None)
        got = NUM.findall(row.split("&", 1)[1]) if row else None
        report.append(f"Table IV  {name:<16} paper={got}  rerun={exp}")
        if got != exp:
            problems.append(f"Table IV row {name!r}: paper {got} vs rerun {exp}")
    lines = table_block(tex, "tab:tokenizers")
    caption = tex[tex.rindex(r"\caption", 0, tex.index(r"\label{tab:tokenizers}")):tex.index(r"\label{tab:tokenizers}")]
    for key, exp in tokenizer_expected(m).items():
        if key.startswith("caption"):
            got = NUM.findall(caption)[:1] * 2
        else:
            row = next((ln for ln in lines if key in ln and "&" in ln), None)
            if row is None:
                got = None
            else:
                label, values = row.split("&", 1)
                got = (NUM.findall(label) if key == "Tokens per word" else []) + NUM.findall(values)
        report.append(f"Table V   {key[:40]:<40} paper={got}  rerun={exp}")
        if got != exp:
            problems.append(f"Table V row {key!r}: paper {got} vs rerun {exp}")
    print("\n".join(report))
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", type=Path, required=True, help="folder of the rerun")
    ap.add_argument("--ref", type=Path, required=True, help="folder of the reference run")
    ap.add_argument("--tex", type=Path, default=None)
    args = ap.parse_args()

    new = json.loads((args.new / "metrics.json").read_text("utf-8"))
    ref = json.loads((args.ref / "metrics.json").read_text("utf-8"))
    problems = diff(new, ref)
    print(f"metrics.json: {len(problems)} differences (wall-clock fields ignored)")
    for p in problems:
        print("  ", p)
    for name in CSV_FILES:
        a, b = args.new / name, args.ref / name
        if not b.exists():      # the public repository ships only metrics.json (CSVs contain UniMorph rows)
            print(f"{name}: skipped (no reference copy)")
            continue
        same = a.exists() and sha(a) == sha(b)
        print(f"{name}: {'identical' if same else 'DIFFERENT'} ({sha(a)[:16] if a.exists() else 'missing'})")
        if not same:
            problems.append(f"{name} differs")
    if args.tex:
        problems += check_tex(args.tex.read_text("utf-8"), new)
    print("RESULT:", "all identical" if not problems else f"{len(problems)} problems")
    for p in problems:
        print("  ", p)
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
