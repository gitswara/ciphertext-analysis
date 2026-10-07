"""
Plaintext corpus from Project Gutenberg novels (data/corpus/pg*.txt).

Books are split at the book level so that test plaintexts never share a
source text with training plaintexts.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from cipherid.ciphers import to_codes

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "data" / "corpus"

TEST_BOOKS = {"pg84", "pg1661", "pg74"}      # Frankenstein, Sherlock Holmes, Tom Sawyer

_START = re.compile(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", re.S)
_END = re.compile(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG", re.S)


def _strip_boilerplate(raw: str) -> str:
    m = _START.search(raw)
    if m:
        raw = raw[m.end():]
    m = _END.search(raw)
    if m:
        raw = raw[: m.start()]
    return raw


@lru_cache(maxsize=None)
def load_split(split: str) -> np.ndarray:
    """Concatenated letters-only plaintext (int codes) for 'train' or 'test' books."""
    parts = []
    for path in sorted(CORPUS_DIR.glob("pg*.txt")):
        if (path.stem in TEST_BOOKS) != (split == "test"):
            continue
        parts.append(to_codes(_strip_boilerplate(path.read_text(encoding="utf-8"))))
    if not parts:
        raise FileNotFoundError(f"No corpus books for split={split!r} in {CORPUS_DIR}")
    return np.concatenate(parts)


def sample_window(text: np.ndarray, length: int, rng: np.random.Generator) -> np.ndarray:
    start = int(rng.integers(0, len(text) - length))
    return text[start: start + length]
