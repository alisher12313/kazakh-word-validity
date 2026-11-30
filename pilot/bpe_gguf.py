"""
Minimal byte-level BPE tokenizer that reads a llama.cpp vocab-only GGUF file
(e.g. models/ggml-vocab-qwen2.gguf from the llama.cpp GitHub repository).
It is used only to measure how real LLM tokenizers split Kazakh word forms.
Validated against llama.cpp's reference test cases (*.gguf.inp / *.gguf.out).
"""
from __future__ import annotations

import functools
import regex
from gguf import GGUFReader

PRETOKENIZE = {
    # llama.cpp pre-tokenizer patterns (llama-vocab.cpp)
    "qwen2": r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    "llama-bpe": r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
}


def _bytes_to_unicode() -> dict[int, str]:
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


B2U = _bytes_to_unicode()


class GGUFBPE:
    def __init__(self, path: str):
        r = GGUFReader(path)

        def strings(name):
            f = r.fields[name]
            return [bytes(f.parts[i]).decode("utf-8") for i in f.data]

        def scalar_str(name):
            f = r.fields[name]
            return bytes(f.parts[f.data[0]]).decode("utf-8")

        self.pre = scalar_str("tokenizer.ggml.pre")
        self.tokens = strings("tokenizer.ggml.tokens")
        self.vocab = {t: i for i, t in enumerate(self.tokens)}
        self.ranks = {}
        for i, m in enumerate(strings("tokenizer.ggml.merges")):
            a, b = m.split(" ", 1)
            self.ranks[(a, b)] = i
        self.pattern = regex.compile(PRETOKENIZE[self.pre])
        # Llama-3 tokenizers use whole-chunk lookup before merging ("ignore_merges")
        self.ignore_merges = self.pre == "llama-bpe"

    @functools.lru_cache(maxsize=200_000)
    def _bpe(self, chunk: str) -> tuple[str, ...]:
        parts = [B2U[b] for b in chunk.encode("utf-8")]
        if self.ignore_merges and "".join(parts) in self.vocab:
            return ("".join(parts),)
        while len(parts) > 1:
            best, best_rank = None, None
            for i in range(len(parts) - 1):
                rk = self.ranks.get((parts[i], parts[i + 1]))
                if rk is not None and (best_rank is None or rk < best_rank):
                    best, best_rank = i, rk
            if best is None:
                break
            parts[best:best + 2] = [parts[best] + parts[best + 1]]
        return tuple(parts)

    def tokenize(self, text: str) -> list[str]:
        out: list[str] = []
        for chunk in self.pattern.findall(text):
            out.extend(self._bpe(chunk))
        return out

    def encode(self, text: str) -> list[int]:
        return [self.vocab[t] for t in self.tokenize(text)]

    @staticmethod
    def token_nbytes(tok: str) -> int:
        """Number of raw bytes a byte-level token stands for."""
        return len(tok)   # one unicode symbol per byte in the byte-level alphabet


def self_test(gguf_path: str, inp_path: str, out_path: str) -> tuple[int, int]:
    """Compare with llama.cpp reference tokenizations. Returns (passed, total)."""
    tok = GGUFBPE(gguf_path)
    raw = open(inp_path, encoding="utf-8", newline="").read()
    inputs = raw.split("\n__ggml_vocab_test__\n")
    if inputs and inputs[-1] == "":
        inputs = inputs[:-1]
    expected = open(out_path, encoding="utf-8").read().split("\n")
    passed = total = 0
    for text, exp in zip(inputs, expected):
        exp_ids = [int(x) for x in exp.split()]
        total += 1
        passed += int(tok.encode(text) == exp_ids)
    return passed, total
