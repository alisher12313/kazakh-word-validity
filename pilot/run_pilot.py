#!/usr/bin/env python3
"""
Pilot experiment for the paper (Section IV-A, "Path A").

Questions
  (1) Can a compact finite-state grammar of Kazakh nominal inflection separate
      valid from invalid word forms reliably enough to act as a hard mask?
  (2) How do real LLM tokenizers (Qwen2.5; Llama-3 as reference) segment the
      same words, and how sparse is the byte-level hard mask over a real vocabulary?

Data: UniMorph Kazakh noun declension (kaz.noun.tsv, Polish Wiktionary, CC BY-SA 3.0).

Usage (local or Google Colab):
    pip install scikit-learn matplotlib gguf regex
    python run_pilot.py
By default kaz.noun.tsv (UniMorph) and the Qwen2 / Llama-3 vocabulary files
(llama.cpp repository) are downloaded into results/. Options: --unimorph PATH,
--tokenizers GGUF [GGUF ...], --no-tokenizers, --out DIR, --fig PDF.
Everything is seeded (seed 42), so re-running reproduces the paper's numbers.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import random
import sys
import time
import urllib.request
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from kazakh_fsa import (ALL_CHAINS, KAZAKH_LETTERS, VOICE, LexiconDFA,  # noqa: E402
                        accepts_lexicon_free, final_class, generate, normalize,
                        paradigm, realize)

UNIMORPH_URL = "https://raw.githubusercontent.com/unimorph/kaz/master/kaz.noun.tsv"
LLAMACPP_VOCAB = "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/models/ggml-vocab-{}.gguf"
SEED = 42
PRONOUNS = {"мен", "сен", "сіз", "ол", "біз", "олар", "бұл", "кім", "не"}
ERROR_TYPES = ("harmony", "allomorph", "order", "alternation")
CASE_TAGS = {"GEN": "GEN", "ACC": "ACC", "DAT": "DAT", "LOC": "LOC",
             "ABL": "ABL", "INST": "INS"}


# --------------------------------------------------------------------------- data
def tag2chain(tag: str) -> tuple[str, ...]:
    f = tag.split(";")
    poss = None
    if "PSS1S" in f:
        poss = "P1S"
    elif "PSS1P" in f:
        poss = "P1P"
    elif "PSS3S" in f:
        poss = "P3"
    elif "PSS2S" in f:
        poss = "P2SF" if "LSSPEC2" in f else "P2S"
    case = next((CASE_TAGS[c] for c in CASE_TAGS if c in f), None)
    return tuple(x for x in (("PL" if "PL" in f else None), poss, case) if x)


def load_rows(path: Path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) == 3:
                rows.append((normalize(p[0]), normalize(p[1]), p[2].strip()))
    return rows


def preprocess(rows):
    stats = collections.Counter(raw_rows=len(rows))
    stats["raw_lemmas"] = len({r[0] for r in rows})
    kept = []
    for lemma, form, tag in rows:
        if any(c in lemma + form for c in " -"):
            stats["drop_multiword"] += 1
            continue
        if not set(lemma + form) <= KAZAKH_LETTERS:
            stats["drop_non_kazakh_letter"] += 1
            continue
        kept.append((lemma, form, tag))
    split_pool = sorted({r[0] for r in kept})    # lemma pool used for the split
    kept2 = []
    for lemma, form, tag in kept:
        if lemma in PRONOUNS:                    # irregular pronoun declension
            stats["drop_pronoun"] += 1
            continue
        kept2.append((lemma, form, tag))
    kept = kept2
    seen, out = set(), []
    for r in kept:
        if r in seen:
            stats["drop_exact_duplicate"] += 1
            continue
        seen.add(r)
        out.append(r)
    stats["kept_rows"] = len(out)
    stats["kept_lemmas"] = len({r[0] for r in out})
    return out, dict(stats), split_pool


def split_lemmas(lemmas, seed=SEED, train_frac=0.8):
    """Lemma-disjoint split: no stem occurs in both train and test."""
    lemmas = sorted(lemmas)
    random.Random(seed).shuffle(lemmas)
    n_train = int(train_frac * len(lemmas))
    return set(lemmas[:n_train]), set(lemmas[n_train:])


# ------------------------------------------------------------------- corruptions
def corruption_candidates(a, lemma):
    """Invalid variants of a gold analysis, grouped by error type."""
    out = collections.defaultdict(set)
    morphs = list(a.morphs)
    tags = [t for t, _ in morphs]

    def rebuild(i, s_new):
        ms = [s for _, s in morphs]
        ms[i] = s_new
        return a.stem + "".join(ms)

    for i, (t, s) in enumerate(morphs):
        prev = tags[i - 1] if i else None
        fc = final_class(a.stem + "".join(x for _, x in morphs[:i]))
        other_h = "f" if a.harmony == "b" else "b"
        s_h = realize(t, other_h, fc, prev)
        if s_h != s:                                   # vowel-harmony violation
            out["harmony"].add(rebuild(i, s_h))
        for fc2 in ("V", "R", "L", "N", "Z", "T"):      # wrong allomorph for the sound
            if fc2 != fc:
                s_a = realize(t, a.harmony, fc2, prev)
                if s_a != s:
                    out["allomorph"].add(rebuild(i, s_a))
    for i in range(len(morphs) - 1):                    # suffix-order violation
        ms = [s for _, s in morphs]
        ms[i], ms[i + 1] = ms[i + 1], ms[i]
        out["order"].add(a.stem + "".join(ms))
    tail = "".join(s for _, s in morphs)
    if a.stem != lemma:                                 # missing stem-final voicing
        out["alternation"].add(lemma + tail)
    elif lemma[-1] in VOICE:                            # spurious voicing
        out["alternation"].add(lemma[:-1] + VOICE[lemma[-1]] + tail)
    return out


@dataclass
class Item:
    lemma: str
    form: str
    label: int            # 1 = invalid (positive class), 0 = valid
    split: str
    etype: str            # error type for invalid items, "" for valid
    chain_len: int
    tag: str
    source: str           # gold form the corruption was made from


def build_items(rows, train, test, seed=SEED):
    gold_all = {f for _, f, _ in rows}
    rng = random.Random(seed)
    parses, coverage = {}, collections.Counter()
    misses = []
    for lemma, form, tag in rows:
        sp = "test" if lemma in test else "train"
        chain = tag2chain(tag)
        exact = [a for a in generate(lemma, chain) if a.form == form]
        coverage[f"{sp}_rows"] += 1
        if exact:
            coverage[f"{sp}_tag_exact"] += 1
            parses[(lemma, form, tag)] = exact[0]
        if form in paradigm(lemma):
            coverage[f"{sp}_string"] += 1
        else:
            misses.append((sp, lemma, form, tag))
    items, seen = [], set()
    for lemma, form, tag in rows:
        sp = "test" if lemma in test else "train"
        clen = len(tag2chain(tag))
        if (lemma, form, 0) not in seen:
            seen.add((lemma, form, 0))
            items.append(Item(lemma, form, 0, sp, "", clen, tag, form))
        a = parses.get((lemma, form, tag))
        if a is None or not a.morphs:
            continue
        cands = corruption_candidates(a, lemma)
        types = [t for t in ERROR_TYPES if cands.get(t)]
        rng.shuffle(types)
        for t in types:
            opts = sorted(c for c in cands[t] if c != form and c not in gold_all)
            if opts:
                bad = rng.choice(opts)
                if (lemma, bad, 1) not in seen:
                    seen.add((lemma, bad, 1))
                    items.append(Item(lemma, bad, 1, sp, t, clen, tag, form))
                break
    return items, dict(coverage), misses


# -------------------------------------------------------------- classifiers
class CharLM:
    """Interpolated Witten-Bell character n-gram language model."""

    def __init__(self, order=5):
        self.n = order

    def fit(self, words):
        self.counts = [collections.defaultdict(collections.Counter) for _ in range(self.n)]
        vocab = set()
        for w in words:
            seq = ["^"] * (self.n - 1) + list(w) + ["$"]
            for i in range(self.n - 1, len(seq)):
                vocab.add(seq[i])
                for k in range(self.n):
                    self.counts[k][tuple(seq[i - k:i])][seq[i]] += 1
        self.V = len(vocab) + 1
        self.tot = [{h: sum(c.values()) for h, c in ck.items()} for ck in self.counts]
        self.typ = [{h: len(c) for h, c in ck.items()} for ck in self.counts]
        return self

    def logprob(self, w):
        seq = ["^"] * (self.n - 1) + list(w) + ["$"]
        lp = 0.0
        for i in range(self.n - 1, len(seq)):
            p = 1.0 / self.V
            for k in range(self.n):
                h = tuple(seq[i - k:i])
                c = self.counts[k].get(h)
                if c is None:
                    continue
                T, N = self.typ[k][h], self.tot[k][h]
                p = (c.get(seq[i], 0) + T * p) / (N + T)
            lp += math.log2(p)
        return lp

    def score(self, w):              # bits per symbol (higher = more probable)
        return self.logprob(w) / (len(w) + 1)


def best_threshold(scores, labels):
    """Threshold t: predict invalid if score < t; maximises F1 (positive = invalid)."""
    order = np.argsort(scores)
    s, y = np.asarray(scores)[order], np.asarray(labels)[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    P = y.sum()
    best, best_t = -1, s[0]
    for i in range(len(s)):
        if i + 1 < len(s) and s[i + 1] == s[i]:
            continue
        prec = tp[i] / (tp[i] + fp[i])
        rec = tp[i] / P
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
        if f1 > best:
            best = f1
            best_t = (s[i] + s[i + 1]) / 2 if i + 1 < len(s) else s[i] + 1e-9
    return float(best_t)


def train_logreg(train_items, seed=SEED):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    X = [it.form for it in train_items]
    y = [it.label for it in train_items]
    g = [it.lemma for it in train_items]
    grid = {}
    for C in (0.3, 1.0, 3.0, 10.0):
        pipe = make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 5), sublinear_tf=True, min_df=2),
            LogisticRegression(C=C, max_iter=5000, class_weight="balanced", random_state=seed))
        grid[C] = float(np.mean(cross_val_score(pipe, X, y, groups=g, cv=GroupKFold(5), scoring="f1")))
    C = max(grid, key=grid.get)
    pipe = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 5), sublinear_tf=True, min_df=2),
        LogisticRegression(C=C, max_iter=5000, class_weight="balanced", random_state=seed))
    pipe.fit(X, y)
    return pipe, C, grid


# ------------------------------------------------------------------ metrics
def confusion(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return dict(TP=int(((y == 1) & (p == 1)).sum()), FP=int(((y == 0) & (p == 1)).sum()),
                FN=int(((y == 1) & (p == 0)).sum()), TN=int(((y == 0) & (p == 0)).sum()))


def scores_from(c):
    TP, FP, FN, TN = c["TP"], c["FP"], c["FN"], c["TN"]
    prec = TP / (TP + FP) if TP + FP else 0.0
    rec = TP / (TP + FN) if TP + FN else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(precision=prec, recall=rec, f1=f1,
                accuracy=(TP + TN) / (TP + FP + FN + TN),
                false_block_rate=FP / (FP + TN) if FP + TN else 0.0)


def cluster_bootstrap(items, preds, n_boot=2000, seed=SEED):
    """95% CIs, resampling lemmas (items of one lemma are not independent)."""
    lem = sorted({it.lemma for it in items})
    idx = {l: i for i, l in enumerate(lem)}
    M = np.zeros((len(lem), 4))
    for it, p in zip(items, preds):
        k = (0 if it.label and p else 1 if (not it.label and p) else
             2 if (it.label and not p) else 3)
        M[idx[it.lemma], k] += 1
    rng = np.random.default_rng(seed)
    out = collections.defaultdict(list)
    for _ in range(n_boot):
        s = M[rng.integers(0, len(lem), len(lem))].sum(0)
        r = scores_from(dict(TP=s[0], FP=s[1], FN=s[2], TN=s[3]))
        for k, v in r.items():
            out[k].append(v)
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}


# ------------------------------------------------------------- tokenizers
def tokenizer_analysis(gguf_path, analyses, dfa, stem_lemmas):
    from bpe_gguf import B2U, GGUFBPE
    U2B = {v: k for k, v in B2U.items()}
    tok = GGUFBPE(gguf_path)
    n = ntok = nmorph = aligned = tb = tb_cross = tb_mid = words_mid = 0
    for a in analyses:
        text = " " + a.form
        toks = tok.tokenize(text)
        offs, pos = [], 0
        for t in toks[:-1]:
            pos += len(t)
            offs.append(pos)
        inner = [o for o in offs if o > 1]          # boundaries strictly inside the word
        char_starts = {len(text[:i].encode("utf-8")) for i in range(len(text) + 1)}
        morph_b = {1 + len(a.form[:i].encode("utf-8")) for i in a.boundaries()}
        n += 1
        ntok += len(toks)
        nmorph += 1 + len(a.morphs)
        aligned += int(morph_b <= set(inner))
        tb += len(inner)
        tb_cross += sum(o not in morph_b for o in inner)
        mid = sum(o not in char_starts for o in inner)
        tb_mid += mid
        words_mid += int(mid > 0)
    res = dict(tokenizer=tok.pre, vocab_size=len(tok.tokens), words=n,
               tokens_per_word=ntok / n, morphemes_per_word=nmorph / n,
               morph_aligned_words=aligned / n,
               inner_boundaries_not_at_morph_boundary=tb_cross / tb if tb else 0.0,
               inner_boundaries_inside_a_letter=tb_mid / tb if tb else 0.0,
               words_with_split_letter=words_mid / n)
    # ---- hard-mask sparsity over the real vocabulary (byte-level, after a known stem)
    raw = [bytes(U2B[c] for c in t) for t in tok.tokens]
    cont = [i for i, b in enumerate(raw) if b and b[0] >= 0x80]     # can continue a Cyrillic word
    partial = 0
    root = {}
    for i in cont:
        try:
            raw[i].decode("utf-8")
        except UnicodeDecodeError:
            partial += 1
        node = root
        for b in raw[i]:
            node = node.setdefault(b, {})
        node.setdefault(-1, []).append(i)
    viable_counts = []
    for lemma in stem_lemmas:
        q0 = dfa.run(lemma)
        cnt, stack = 0, [(root, q0)]
        while stack:
            node, q = stack.pop()
            for b, child in node.items():
                if b == -1:
                    continue
                q2 = dfa.step(q, b)
                if q2 is None:
                    continue
                cnt += len(child.get(-1, ()))
                stack.append((child, q2))
        viable_counts.append(cnt)
    res.update(continuation_tokens=len(cont), partial_utf8_continuation_tokens=partial,
               viable_after_stem_mean=float(np.mean(viable_counts)),
               viable_after_stem_median=float(np.median(viable_counts)),
               viable_after_stem_max=int(np.max(viable_counts)),
               viable_after_stem_share=float(np.mean(viable_counts)) / len(cont))
    return res


# ------------------------------------------------------------------ figure
def make_figure(per_type, conf, names, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    ink, ink2, grid_c, base_c = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
    series = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]      # validated categorical order
    blues = LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#cde2fb", "#6da7ec", "#256abf", "#0d366b"])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": base_c,
                         "axes.labelcolor": ink2, "xtick.color": ink2, "ytick.color": ink2,
                         "axes.linewidth": 0.6, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(7.16, 2.5))
    outer = fig.add_gridspec(1, 2, width_ratios=[4.1, 2.45], wspace=0.30,
                             left=0.088, right=0.972, top=0.76, bottom=0.17)
    mats = []
    left = outer[0].subgridspec(1, 4, wspace=0.10)
    for j, name in enumerate(names):
        ax = fig.add_subplot(left[0, j])
        mats.append(ax)
        c = conf[name]
        m = np.array([[c["TN"], c["FP"]], [c["FN"], c["TP"]]], dtype=float)
        rown = m / m.sum(1, keepdims=True)
        ax.imshow(rown, cmap=blues, vmin=0, vmax=1)
        for (r, k), v in np.ndenumerate(m):
            ax.text(k, r, f"{int(v):,}", ha="center", va="center", fontsize=7,
                    color="#ffffff" if rown[r, k] > 0.55 else ink)
        ax.set_xticks([0, 1], ["valid", "invalid"])
        ax.set_yticks([0, 1], ["valid", "invalid"] if j == 0 else ["", ""])
        if j == 0:
            ax.set_ylabel("Gold label", labelpad=2)
        ax.set_title(name, fontsize=7.5, color=ink, pad=4)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.canvas.draw()                                  # resolve equal-aspect positions
    p0, p3 = mats[0].get_position(), mats[-1].get_position()
    fig.text((p0.x0 + p3.x1) / 2, p0.y0 - 0.125, "Predicted label", ha="center", color=ink2)
    fig.text(0.01, 0.95, "(a) Confusion matrices on held-out stems (positive class = invalid)",
             fontsize=8, color=ink, ha="left")
    ax = fig.add_subplot(outer[1])
    types = list(ERROR_TYPES)
    y = np.arange(len(types))
    h = 0.19
    for j, name in enumerate(names):
        vals = [per_type[name][t] * 100 for t in types]
        ax.barh(y + (j - 1.5) * (h + 0.012), vals, height=h, color=series[j], label=name,
                linewidth=0)
    ax.set_yticks(y, ["Harmony", "Allomorph", "Order", "Alternation"])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Recall of invalid forms (%)")
    ax.grid(axis="x", color=grid_c, linewidth=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, frameon=False,
              fontsize=6.8, handlelength=1.0, columnspacing=1.0, borderaxespad=0.2)
    fig.text(outer[1].get_position(fig).x0 - 0.075, 0.95, "(b) Recall by error type",
             fontsize=8, color=ink, ha="left")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.savefig(str(path).rsplit(".", 1)[0] + ".png", dpi=200)


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unimorph", type=Path, default=None)
    ap.add_argument("--tokenizers", nargs="*", default=None,
                    help="llama.cpp vocab GGUF files; default: download qwen2 + llama-bpe")
    ap.add_argument("--no-tokenizers", action="store_true", help="skip the tokenizer analysis")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--fig", type=Path, default=HERE.parent / "figures" / "pilot_results.pdf")
    args = ap.parse_args()
    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.unimorph is None:
        args.unimorph = args.out / "kaz.noun.tsv"
        if not args.unimorph.exists():
            urllib.request.urlretrieve(UNIMORPH_URL, args.unimorph)
    if args.no_tokenizers:
        args.tokenizers = []
    elif args.tokenizers is None:
        args.tokenizers = []
        for name in ("qwen2", "llama-bpe"):
            dest = args.out / f"ggml-vocab-{name}.gguf"
            if not dest.exists():
                urllib.request.urlretrieve(LLAMACPP_VOCAB.format(name), dest)
            args.tokenizers.append(str(dest))

    rows, prep, split_pool = preprocess(load_rows(args.unimorph))
    lemmas = sorted({r[0] for r in rows})
    train, test = split_lemmas(split_pool)
    train, test = train & set(lemmas), test & set(lemmas)
    items, coverage, misses = build_items(rows, train, test)
    tr = [it for it in items if it.split == "train"]
    te = [it for it in items if it.split == "test"]

    def count(xs):
        return dict(lemmas=len({x.lemma for x in xs}), valid=sum(x.label == 0 for x in xs),
                    invalid=sum(x.label == 1 for x in xs), total=len(xs),
                    invalid_by_type={t: sum(x.etype == t for x in xs) for t in ERROR_TYPES})
    data = dict(preprocessing=prep, coverage=coverage, train=count(tr), test=count(te))

    # ---- (1) FSA with stem lexicon (all stems known), byte-level trie
    t = time.time()
    dfa = LexiconDFA(lemmas)
    dfa_info = dict(lexicon_stems=len(lemmas), forms=dfa.n_forms, trie_states=dfa.n_states,
                    minimal_dfa_states=dfa.minimized_size(), build_seconds=time.time() - t)
    preds = {"FSA + lexicon": [int(not dfa.accepts(it.form)) for it in te]}
    # ---- (2) FSA without lexicon (unknown-stem fallback)
    preds["FSA, no lexicon"] = [int(not accepts_lexicon_free(it.form)) for it in te]
    # ---- (3) char n-gram logistic regression (supervised discriminator)
    lr, C, grid = train_logreg(tr)
    p_valid_lr = lr.predict_proba([it.form for it in te])[:, 0]
    preds["Char-LR"] = [int(p < 0.5) for p in p_valid_lr]
    # ---- (4) char 5-gram LM trained on valid forms only (likelihood baseline)
    tr_lem = sorted({it.lemma for it in tr})
    random.Random(SEED).shuffle(tr_lem)
    dev_lem = set(tr_lem[: round(0.2 * len(tr_lem))])
    lm = CharLM(5).fit([it.form for it in tr if it.label == 0 and it.lemma not in dev_lem])
    dev = [it for it in tr if it.lemma in dev_lem]
    thr = best_threshold([lm.score(it.form) for it in dev], [it.label for it in dev])
    s_te = [lm.score(it.form) for it in te]
    preds["Char-LM"] = [int(s < thr) for s in s_te]

    names = ["FSA + lexicon", "FSA, no lexicon", "Char-LR", "Char-LM"]
    y = [it.label for it in te]
    results, conf, per_type, per_len, ci = {}, {}, {}, {}, {}
    for n in names:
        conf[n] = confusion(y, preds[n])
        results[n] = scores_from(conf[n])
        ci[n] = cluster_bootstrap(te, preds[n])
        per_type[n] = {}
        for t_ in ERROR_TYPES:
            sel = [p for it, p in zip(te, preds[n]) if it.etype == t_]
            per_type[n][t_] = float(np.mean(sel)) if sel else float("nan")
        per_len[n] = {}
        for L in (0, 1, 2):
            v = [p for it, p in zip(te, preds[n]) if it.label == 0 and it.chain_len == L]
            iv = [p for it, p in zip(te, preds[n]) if it.label == 1 and it.chain_len == L]
            per_len[n][L] = dict(false_block_rate=float(np.mean(v)) if v else None, n_valid=len(v),
                                 recall=float(np.mean(iv)) if iv else None, n_invalid=len(iv))

    # minimal-pair (forced-choice) accuracy vs. absolute decisions
    by_form = {(it.lemma, it.form): k for k, it in enumerate(te) if it.label == 0}
    lp = [lm.logprob(it.form) for it in te]
    pairs_lm = pairs_lr = npairs = 0
    for k, it in enumerate(te):
        if it.label == 1 and (it.lemma, it.source) in by_form:
            g = by_form[(it.lemma, it.source)]
            npairs += 1
            pairs_lm += int(lp[g] > lp[k])
            pairs_lr += int(p_valid_lr[g] > p_valid_lr[k])
    pairs = dict(pairs=npairs, char_lm_correct=pairs_lm, char_lr_correct=pairs_lr,
                 char_lm=pairs_lm / npairs, char_lr=pairs_lr / npairs)

    # the two invalid forms produced by qwen2.5:7b in the Ollama pilot (+ valid targets)
    probe = {"достиңмен": 1, "достамдымен": 1, "досыңмен": 0, "достарыммен": 0}
    probe_res = {}
    for w, lab in probe.items():
        probe_res[w] = dict(gold=("invalid" if lab else "valid"),
                            fsa_lexicon=("invalid" if not dfa.accepts(w) else "valid"),
                            fsa_no_lexicon=("invalid" if not accepts_lexicon_free(w) else "valid"),
                            char_lr=("invalid" if lr.predict_proba([w])[0, 0] < 0.5 else "valid"),
                            char_lm=("invalid" if lm.score(w) < thr else "valid"))

    # false blocks of the lexicon FSA (valid gold forms it rejects)
    fb = [it for it, p in zip(te, preds["FSA + lexicon"]) if it.label == 0 and p == 1]
    with open(args.out / "fsa_false_blocks_test.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["lemma", "form", "unimorph_tag"])
        for it in fb:
            w.writerow([it.lemma, it.form, it.tag])
    with open(args.out / "coverage_misses.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "lemma", "form", "unimorph_tag"])
        w.writerows(misses)
    with open(args.out / "test_items_predictions.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(list(asdict(te[0]).keys()) + names)
        for k, it in enumerate(te):
            w.writerow(list(asdict(it).values()) + [preds[n][k] for n in names])

    # ---- (5) tokenizers
    tok_res = []
    if args.tokenizers:
        uniq = {}
        for lemma, form, tag in rows:
            for a in generate(lemma, tag2chain(tag)):
                if a.form == form:
                    uniq.setdefault(form, a)
                    break
        analyses = [uniq[f] for f in sorted(uniq) if uniq[f].morphs]   # suffixed forms only
        test_lemmas = sorted(test)
        for path in args.tokenizers:
            tok_res.append(tokenizer_analysis(path, analyses, dfa, test_lemmas))

    out = dict(seed=SEED, data=data, lexicon_dfa=dfa_info,
               char_lr=dict(C=C, cv_f1=grid), char_lm=dict(order=5, threshold_bits=thr),
               results=results, ci95=ci, confusion=conf, recall_by_error_type=per_type,
               by_chain_length=per_len, minimal_pairs=pairs, pilot_llm_forms=probe_res,
               fsa_false_blocks_test=len(fb), tokenizers=tok_res,
               runtime_seconds=time.time() - t0)
    (args.out / "metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), "utf-8")
    make_figure(per_type, conf, names, args.fig)
    print(json.dumps({k: out[k] for k in ("data", "lexicon_dfa", "results", "minimal_pairs",
                                          "fsa_false_blocks_test")}, ensure_ascii=False, indent=1))
    print("runtime %.1fs" % out["runtime_seconds"])


if __name__ == "__main__":
    main()
