#!/usr/bin/env python3
"""Export 100 generated words for native-speaker labelling (blind to model and checker).

  python audit/export_labels.py --out audit/outputs

Sample: distinct words with a known stem; per model 25 that the checker accepts and 25 that
it rejects (seed 42; a stratum that is too small is topped up from the other stratum of the
same model; a word is used once). Rows are shuffled. audit_labels.csv has the columns
id, word, label (empty: write "valid" or "invalid"); audit_labels_key.csv maps each id to the
model, the checker decision and the prompts that produced the word.
"""
from __future__ import annotations

import argparse
import collections
import csv
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
PER_MODEL = 50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "outputs")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    with open(args.out / "generations_scored.csv", encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["known_stem"] == "1"]
    info = collections.defaultdict(lambda: dict(prompts=set(), n=0))
    pools = collections.defaultdict(dict)                 # model -> {word: accepted}
    for r in rows:
        k = (r["model"], r["word"])
        info[k]["prompts"].add(r["prompt_id"])
        info[k]["n"] += 1
        pools[r["model"]][r["word"]] = r["checker_accepts"] == "1"
    rng = random.Random(args.seed)
    chosen, used = [], set()
    for model in sorted(pools):
        acc = sorted(w for w, a in pools[model].items() if a and w not in used)
        rej = sorted(w for w, a in pools[model].items() if not a and w not in used)
        rng.shuffle(acc)
        rng.shuffle(rej)
        n_rej = min(len(rej), PER_MODEL // 2)
        n_acc = min(len(acc), PER_MODEL - n_rej)
        n_rej = min(len(rej), PER_MODEL - n_acc)
        for w in rej[:n_rej] + acc[:n_acc]:
            chosen.append((model, w))
            used.add(w)
    rng.shuffle(chosen)
    with open(args.out / "audit_labels.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "word", "label"])
        for i, (_, word) in enumerate(chosen, 1):
            w.writerow([f"L{i:03d}", word, ""])
    with open(args.out / "audit_labels_key.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "word", "model", "checker_decision", "n_generations", "prompts"])
        for i, (model, word) in enumerate(chosen, 1):
            k = (model, word)
            w.writerow([f"L{i:03d}", word, model, "accepted" if pools[model][word] else "rejected",
                        info[k]["n"], "; ".join(sorted(info[k]["prompts"]))])
    c = collections.Counter((m, pools[m][w]) for m, w in chosen)
    print(f"{len(chosen)} words:", {f"{m} {'accepted' if a else 'rejected'}": n for (m, a), n in sorted(c.items())})


if __name__ == "__main__":
    main()
