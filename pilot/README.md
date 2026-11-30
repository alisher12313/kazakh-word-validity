# Pilot experiment (paper Section IV-A and IV-B)

Reproduces every number in Tables IV-V and Fig. 2 of `paper.tex`.

## Run it (Google Colab or any Python 3.10+)

```bash
pip install scikit-learn matplotlib gguf regex
python run_pilot.py            # ~1 minute on a CPU, no GPU needed
```

The script downloads its inputs automatically:

* `kaz.noun.tsv` - UniMorph 4.0 Kazakh noun declension (Polish Wiktionary, CC BY-SA 3.0),
  https://github.com/unimorph/kaz
* `ggml-vocab-qwen2.gguf`, `ggml-vocab-llama-bpe.gguf` - Qwen2/Qwen2.5 and Llama-3
  tokenizer vocabularies from https://github.com/ggml-org/llama.cpp/tree/master/models

Everything is seeded (seed 42); a fresh run gives exactly the numbers in the paper.

## Files

| File | What it is |
|---|---|
| `kazakh_fsa.py` | Grammar of Kazakh nominal inflection (84 suffix chains; harmony, assimilation, voicing), byte-level lexicon DFA, lexicon-free fallback |
| `bpe_gguf.py` | Byte-level BPE tokenizer read from llama.cpp vocab files (passes all 46 llama.cpp reference tests for both tokenizers) |
| `run_pilot.py` | Data preprocessing, lemma-disjoint split, corruption generation, 4 classifiers, metrics with cluster-bootstrap CIs, tokenizer analysis, Fig. 2 |
| `results/metrics.json` | All numbers reported in the paper |
| `results/test_items_predictions.csv` | Every test item with its label, error type and the prediction of each classifier |
| `results/fsa_false_blocks_test_annotated.csv` | The 11 valid forms the lexicon automaton rejected, with a manual category |
| `results/coverage_misses.csv` | Gold forms the grammar does not generate (development and test) |
