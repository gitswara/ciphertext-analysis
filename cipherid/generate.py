"""
Benchmark generator.

Every ciphertext has exactly the target length L for every family (all L
are even), so neither length nor parity can leak the label. For Playfair,
the plaintext prefix is chosen so that the prepared (padded) text has
length exactly L.

Output: data/{split}.csv.gz with columns
    family, length, ciphertext, plaintext, key, seed_index

Usage:
    python -m cipherid.generate                      # all splits, default sizes
    python -m cipherid.generate --n-train 500        # smaller run
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from cipherid.ciphers import CIPHERS, CLOSED_SET, OPEN_SET, playfair_prepare, to_text
from cipherid.corpus import load_split, sample_window

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data"
LENGTHS = [10, 16, 20, 24, 30, 40, 60, 100, 200]


def _key_repr(key) -> str:
    if isinstance(key, np.ndarray):
        return " ".join(map(str, key.reshape(-1).tolist()))
    if isinstance(key, np.random.Generator):
        return ""
    return str(key)


def _playfair_plaintext(text, length, rng):
    """Plaintext window whose Playfair-prepared form has exactly `length` letters."""
    while True:
        window = sample_window(text, length, rng)
        for p in range(length, length // 2, -1):
            if len(playfair_prepare(window[:p])) == length:
                return window[:p]


def make_sample(family: str, length: int, text: np.ndarray, rng: np.random.Generator):
    cipher = CIPHERS[family]
    pt = _playfair_plaintext(text, length, rng) if family == "playfair" else sample_window(text, length, rng)
    key = cipher.random_key(rng)
    ct = cipher.encrypt(pt, key)
    assert len(ct) == length, (family, len(ct), length)
    return to_text(ct), to_text(pt), _key_repr(key)


def generate(split: str, families: list[str], n_per: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    text = load_split("test" if split.startswith("test") else "train")
    rows = []
    for length in tqdm(LENGTHS, desc=split):
        for family in families:
            for i in range(n_per):
                ct, pt, key = make_sample(family, length, text, rng)
                rows.append((family, length, ct, pt, key, i))
    return pd.DataFrame(rows, columns=["family", "length", "ciphertext", "plaintext", "key", "seed_index"])


SPLITS = {
    # name: (families, default n per (family, length), seed)
    "train":     (CLOSED_SET, 3000, 1),
    "val":       (CLOSED_SET,  500, 2),
    "test":      (CLOSED_SET,  500, 3),
    "test_open": (OPEN_SET,    300, 4),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=None)
    ap.add_argument("--splits", nargs="*", default=list(SPLITS))
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in args.splits:
        families, n, seed = SPLITS[name]
        if args.n_train and name == "train":
            n = args.n_train
        df = generate(name, families, n, seed)
        df.to_csv(OUT_DIR / f"{name}.csv.gz", index=False)
        print(f"{name}: {len(df)} rows -> {OUT_DIR / f'{name}.csv.gz'}")


if __name__ == "__main__":
    main()
