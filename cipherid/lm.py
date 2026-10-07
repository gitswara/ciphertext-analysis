"""
Quadgram language model over A-Z, vectorised for scoring many candidate
decryptions at once.

Counts come from cipherid/data/english_quadgrams.txt (an external
English corpus, independent of the Gutenberg books used for plaintexts).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
QUADGRAM_FILE = Path(__file__).resolve().parent / "data" / "english_quadgrams.txt"
_W = np.array([26 ** 3, 26 ** 2, 26, 1], dtype=np.int64)


@lru_cache(maxsize=1)
def quadgram_table() -> np.ndarray:
    """log10 P(quadgram) as a flat array of size 26^4, floored for unseen quadgrams."""
    counts = np.zeros(26 ** 4, dtype=np.float64)
    for line in QUADGRAM_FILE.read_text().splitlines():
        gram, n = line.split()
        idx = sum((ord(ch) - 65) * w for ch, w in zip(gram, _W))
        counts[idx] = float(n)
    total = counts.sum()
    table = np.full(26 ** 4, np.log10(0.01 / total))
    seen = counts > 0
    table[seen] = np.log10(counts[seen] / total)
    return table


def quadgram_indices(texts: np.ndarray) -> np.ndarray:
    """texts: (..., L) int array -> (..., L-3) flat quadgram indices."""
    t = texts.astype(np.int64)
    return t[..., :-3] * _W[0] + t[..., 1:-2] * _W[1] + t[..., 2:-1] * _W[2] + t[..., 3:]


def score(texts: np.ndarray) -> np.ndarray:
    """Total log10 quadgram likelihood. texts: (L,) or (K, L) -> scalar or (K,)."""
    return quadgram_table()[quadgram_indices(np.asarray(texts))].sum(axis=-1)
