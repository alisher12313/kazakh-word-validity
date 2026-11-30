#!/usr/bin/env python3
"""Checker vs. labels on the 100 exported words.

  python audit/score_labels.py                                   # native-speaker labels (audit_labels.csv)
  python audit/score_labels.py --labels other.csv --name second  # e.g. a second annotator

Reads a label file (columns id, label = valid / invalid) and audit_labels_key.csv.
Positive class = invalid. P, R and F1 refer to this stratified sample (half accepted, half
rejected by the checker per model), not to all generated words. --exclude lists ids whose
checker decision the labeller had seen; scores are then also given without them.
Writes <out>/label_agreement[_<name>].json.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8")


def scores(pairs):
    TP = sum(1 for lab, rej in pairs if lab and rej)
    FP = sum(1 for lab, rej in pairs if not lab and rej)
    FN = sum(1 for lab, rej in pairs if lab and not rej)
    TN = sum(1 for lab, rej in pairs if not lab and not rej)
    P = TP / (TP + FP) if TP + FP else None
    R = TP / (TP + FN) if TP + FN else None
    F1 = 2 * P * R / (P + R) if P and R else None
    return dict(n=len(pairs), TP=TP, FP=FP, FN=FN, TN=TN, precision=P, recall=R, f1=F1,
                accuracy=(TP + TN) / len(pairs) if pairs else None,
                labelled_invalid=TP + FN, labelled_valid=FP + TN)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "outputs")
    ap.add_argument("--labels", type=Path, default=None, help="default: <out>/audit_labels.csv")
    ap.add_argument("--name", default="", help="suffix of the output file")
    ap.add_argument("--exclude", default="", help="comma-separated ids to leave out in a second score")
    args = ap.parse_args()
    path = args.labels or args.out / "audit_labels.csv"
    labels = {r["id"]: r["label"].strip().lower() for r in csv.DictReader(open(path, encoding="utf-8"))}
    bad = {k: v for k, v in labels.items() if v not in ("valid", "invalid")}
    if bad:
        raise SystemExit(f"{len(bad)} rows without a valid/invalid label, e.g. {list(bad.items())[:5]}")
    key = list(csv.DictReader(open(args.out / "audit_labels_key.csv", encoding="utf-8")))
    excl = {x.strip() for x in args.exclude.split(",") if x.strip()}

    def run(rows):
        pairs = {}
        for r in rows:
            pairs.setdefault(r["model"], []).append((labels[r["id"]] == "invalid", r["checker_decision"] == "rejected"))
        return dict(all=scores([p for v in pairs.values() for p in v]),
                    by_model={m: scores(v) for m, v in sorted(pairs.items())})

    out = dict(labels=str(path.name), all_words=run(key))
    if excl:
        out["excluded_ids"] = sorted(excl)
        out["without_excluded"] = run([r for r in key if r["id"] not in excl])
    name = f"label_agreement_{args.name}.json" if args.name else "label_agreement.json"
    (args.out / name).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
