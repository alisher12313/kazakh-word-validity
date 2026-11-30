"""Rebuild the pilot's data split and test items exactly as pilot/run_pilot.py does,
and score any classifier with the pilot's own metric functions.

Every new classifier is evaluated on the same 10,832 test items (327 lemmas, seed 42),
with the same confusion matrix, scores and lemma-cluster bootstrap (2,000 resamples, seed 42)
as the four classifiers in the paper's Table IV.
"""
from __future__ import annotations

import csv
import hashlib
import sys
import urllib.request
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pilot"))

import run_pilot as rp  # noqa: E402  (the unchanged pilot script)
from kazakh_fsa import (KAZAKH_LETTERS, LexiconDFA, accepts_lexicon_free,  # noqa: E402,F401
                        generate, normalize)

SEED = rp.SEED
ERROR_TYPES = rp.ERROR_TYPES
UNIMORPH_URL = rp.UNIMORPH_URL
UNIMORPH_SHA256 = "6ba352297a03423fdd21b3a1875d230c0f3c4153d5e33d1e5dcd37980efc0579"
# The probe forms of the paper: two invalid forms from qwen2.5:7b and their valid targets.
PROBE = {"достиңмен": 1, "достамдымен": 1, "досыңмен": 0, "достарыммен": 0}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fetch(url: str, dest: Path, expected_sha256: str | None = None) -> Path:
    """Download url to dest (once) and check its SHA-256 if one is given."""
    dest = Path(dest)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "kazakh-word-validity"})
        with urllib.request.urlopen(req, timeout=300) as r:
            dest.write_bytes(r.read())
    if expected_sha256 and sha256(dest) != expected_sha256:
        raise RuntimeError(f"{dest}: SHA-256 {sha256(dest)} != expected {expected_sha256}")
    return dest


def unimorph_path(data_dir: Path, given: Path | None = None) -> Path:
    if given:
        return Path(given)
    return fetch(UNIMORPH_URL, Path(data_dir) / "kaz.noun.tsv", UNIMORPH_SHA256)


def load(unimorph: Path) -> dict:
    """The same steps as run_pilot.main(): preprocessing, lemma split, items."""
    rows, prep, split_pool = rp.preprocess(rp.load_rows(unimorph))
    lemmas = sorted({r[0] for r in rows})
    train, test = rp.split_lemmas(split_pool)
    train, test = train & set(lemmas), test & set(lemmas)
    items, coverage, misses = rp.build_items(rows, train, test)
    te = [it for it in items if it.split == "test"]
    tr = [it for it in items if it.split == "train"]
    return dict(rows=rows, prep=prep, lemmas=lemmas, train=train, test=test, items=items,
                tr=tr, te=te, coverage=coverage, misses=misses)


def check_items(te, reference_csv: Path) -> bool:
    """True if te matches the pilot's test_items_predictions.csv (lemma, form, label, order)."""
    with open(reference_csv, encoding="utf-8", newline="") as fh:
        ref = [(r["lemma"], r["form"], int(r["label"])) for r in csv.DictReader(fh)]
    return ref == [(it.lemma, it.form, it.label) for it in te]


def evaluate(items, preds) -> dict:
    """Metrics exactly as for the rows of Table IV (positive class = invalid)."""
    preds = [int(p) for p in preds]
    y = [it.label for it in items]
    conf = rp.confusion(y, preds)
    per_type = {}
    for t in ERROR_TYPES:
        sel = [p for it, p in zip(items, preds) if it.etype == t]
        per_type[t] = float(np.mean(sel)) if sel else None
    per_len = {}
    for L in (0, 1, 2):
        v = [p for it, p in zip(items, preds) if it.label == 0 and it.chain_len == L]
        iv = [p for it, p in zip(items, preds) if it.label == 1 and it.chain_len == L]
        per_len[L] = dict(false_block_rate=float(np.mean(v)) if v else None, n_valid=len(v),
                          recall=float(np.mean(iv)) if iv else None, n_invalid=len(iv))
    return dict(n_items=len(items), n_lemmas=len({it.lemma for it in items}),
                n_valid=sum(1 for v in y if v == 0), n_invalid=sum(y),
                confusion=conf, results=rp.scores_from(conf),
                ci95=rp.cluster_bootstrap(items, preds),
                recall_by_error_type=per_type, by_chain_length=per_len)


def write_predictions(path: Path, items, columns: dict[str, list]):
    """Per-item predictions (contains UniMorph forms: keep outside the public repository)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["lemma", "form", "label", "error_type", "chain_len", *columns])
        for k, it in enumerate(items):
            w.writerow([it.lemma, it.form, it.label, it.etype, it.chain_len, *(columns[c][k] for c in columns)])
