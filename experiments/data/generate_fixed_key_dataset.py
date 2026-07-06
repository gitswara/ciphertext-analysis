"""
experiments/data/generate_fixed_key_dataset.py

Fixed-key dataset for controlled quantum vs classical comparison.

Uses identical cipher implementations to generate_dataset.py.

Fixed keys:
    MONO: Caesar shift = 13 (ROT13)
    POLY: Vigenere key = "KEY" (length 3)
    DIG:  Playfair keyword = "CIPHER"

Usage
-----
    python experiments/data/generate_fixed_key_dataset.py
    python experiments/data/generate_fixed_key_dataset.py --n-per-class 600
"""

from __future__ import annotations

import argparse
import random
import string
import sys
from pathlib import Path

import pandas as pd
import yaml
from tqdm import tqdm
from wordfreq import top_n_list, zipf_frequency
from pycipher import Vigenere

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ROOT = Path(__file__).resolve().parents[2]

from core.features.extractor import CryptoFeatureExtractor, FEATURE_NAMES
from core.features.bigram_table import N_LETTERS

FIXED_MONO_SHIFT  = 13
FIXED_POLY_KEY    = "KEY"
FIXED_DIG_KEYWORD = "CIPHER"

# Top features by ablation drop — imported by hgb_fixed_key.py and q5_fixed_key.py
TOP_FEATURES: dict[int, list[str]] = {
    8: [
        "loglik_best_caesar_trigram",
        "double_letter_digram_count",
        "loglik_quadgram",
        "acf_argmax",
        "chi2_best_caesar",
        "loglik_2nd_best_caesar",
        "length",
        "ic_even",
    ],
    10: [
        "loglik_best_caesar_trigram",
        "double_letter_digram_count",
        "loglik_quadgram",
        "acf_argmax",
        "chi2_best_caesar",
        "loglik_2nd_best_caesar",
        "length",
        "ic_even",
        "chi2_best_period_col",
        "ic",
    ],
    12: [
        "loglik_best_caesar_trigram",
        "double_letter_digram_count",
        "loglik_quadgram",
        "acf_argmax",
        "chi2_best_caesar",
        "loglik_2nd_best_caesar",
        "length",
        "ic_even",
        "chi2_best_period_col",
        "ic",
        "bigram_entropy",
        "chi2_uniform",
    ],
}


# ---------------------------------------------------------------------------
# Cipher implementations — copied directly from generate_dataset.py
# ---------------------------------------------------------------------------

def caesar_encrypt(plaintext: str, shift: int) -> str:
    return "".join(
        chr((ord(c) - ord('A') + shift) % N_LETTERS + ord('A'))
        for c in plaintext.upper()
        if c.isalpha()
    )


def vigenere_encrypt(plaintext: str, key: str) -> str:
    clean = "".join(c for c in plaintext.upper() if c.isalpha())
    return Vigenere(key.upper()).encipher(clean)


def _build_playfair_grid(keyword: str) -> list[str]:
    seen: set[str] = set()
    grid: list[str] = []
    for c in (keyword.upper() + "ABCDEFGHIKLMNOPQRSTUVWXYZ"):
        c = 'I' if c == 'J' else c
        if c.isalpha() and c not in seen:
            seen.add(c)
            grid.append(c)
    return grid


def playfair_encrypt(plaintext: str, keyword: str) -> str:
    # Filter to clean ASCII alpha only — same as generate_dataset.py
    clean = []
    for c in plaintext.upper():
        if c.isascii() and c.isalpha():
            clean.append('I' if c == 'J' else c)

    if len(clean) < 2:
        return ""

    prepared: list[str] = []
    i = 0
    while i < len(clean):
        prepared.append(clean[i])
        if i + 1 < len(clean) and clean[i] == clean[i + 1]:
            prepared.append('X')
        i += 1
    if len(prepared) % 2 != 0:
        prepared.append('X')

    grid = _build_playfair_grid(keyword)

    def pos(letter: str) -> tuple[int, int]:
        idx = grid.index(letter)
        return idx // 5, idx % 5

    result = []
    for i in range(0, len(prepared), 2):
        a, b   = prepared[i], prepared[i + 1]
        ra, ca = pos(a)
        rb, cb = pos(b)
        if ra == rb:
            result.append(grid[ra * 5 + (ca + 1) % 5])
            result.append(grid[rb * 5 + (cb + 1) % 5])
        elif ca == cb:
            result.append(grid[((ra + 1) % 5) * 5 + ca])
            result.append(grid[((rb + 1) % 5) * 5 + cb])
        else:
            result.append(grid[ra * 5 + cb])
            result.append(grid[rb * 5 + ca])

    return "".join(result)


# ---------------------------------------------------------------------------
# Phrase pool — same logic as generate_dataset.py
# ---------------------------------------------------------------------------

def build_phrase_pool(
    zipf_min: float = 3.0,
    word_min_len: int = 3,
    word_max_len: int = 8,
) -> list[str]:
    candidates = top_n_list("en", 500_000)
    pool: list[str] = []
    for w in candidates:
        if not w.isascii() or not w.isalpha():
            continue
        if not (word_min_len <= len(w) <= word_max_len):
            continue
        if zipf_frequency(w, "en") < zipf_min:
            break
        pool.append(w.upper())
        if len(pool) >= 50_000:
            break
    print(f"  Word pool: {len(pool):,} words")
    return pool


def build_phrases(
    pool: list[str],
    n_target: int,
    min_len: int = 20,
    max_len: int = 30,
    seed: int = 42,
) -> list[str]:
    rng     = random.Random(seed)
    seen:    set[str]  = set()
    phrases: list[str] = []
    attempts = 0

    while len(phrases) < n_target and attempts < n_target * 50:
        attempts += 1
        target_len = rng.randint(min_len, max_len)
        phrase = ""
        while len(phrase) < target_len:
            phrase += rng.choice(pool)
        phrase = phrase[:target_len]

        # Extra safety: ASCII alpha only
        if not phrase.isascii() or not phrase.isalpha():
            continue
        if phrase in seen:
            continue
        seen.add(phrase)
        phrases.append(phrase)

    print(f"  Built {len(phrases):,} phrases, "
          f"lengths {min(len(p) for p in phrases)}–{max(len(p) for p in phrases)}")
    return phrases


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(n_per_class: int = 600, seed: int = 42) -> None:
    print("=" * 60)
    print("Fixed-Key Dataset Generation")
    print("=" * 60)
    print(f"  MONO: Caesar shift = {FIXED_MONO_SHIFT} (ROT13)")
    print(f"  POLY: Vigenere key = '{FIXED_POLY_KEY}' (length {len(FIXED_POLY_KEY)})")
    print(f"  DIG:  Playfair keyword = '{FIXED_DIG_KEYWORD}'")
    print(f"  n_per_class = {n_per_class}  total = {n_per_class * 3:,}")

    pool    = build_phrase_pool()
    phrases = build_phrases(pool, n_target=n_per_class, seed=seed)

    extractor = CryptoFeatureExtractor()
    rows: list[dict] = []

    for phrase in tqdm(phrases, desc="Encrypting"):
        ct_mono = caesar_encrypt(phrase, FIXED_MONO_SHIFT)
        ct_poly = vigenere_encrypt(phrase, FIXED_POLY_KEY)
        ct_dig  = playfair_encrypt(phrase, FIXED_DIG_KEYWORD)

        # Skip any phrase where a cipher produces empty output
        if not ct_mono or not ct_poly or not ct_dig:
            continue

        for label, ciphertext, key_info in [
            ("MONO", ct_mono, f"shift={FIXED_MONO_SHIFT}"),
            ("POLY", ct_poly, f"key={FIXED_POLY_KEY}"),
            ("DIG",  ct_dig,  f"keyword={FIXED_DIG_KEYWORD}"),
        ]:
            feats = extractor.extract(ciphertext)
            rows.append({
                "plaintext":  phrase,
                "ciphertext": ciphertext,
                "label":      label,
                "key_info":   key_info,
                "length":     len(ciphertext),
                **feats,
            })

    df = pd.DataFrame(rows)

    # Balance classes
    min_count = df["label"].value_counts().min()
    df = (
        df.groupby("label", group_keys=False)
          .apply(lambda g: g.sample(min_count, random_state=seed))
          .reset_index(drop=True)
    )

    out = ROOT / "data" / "fixed_key_dataset.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(f"\nSaved {len(df):,} rows → {out}")
    print(f"Class counts:\n{df['label'].value_counts().to_string()}")
    print(f"Ciphertext length: {df['length'].min()}–{df['length'].max()}")
    print(f"\nNext steps:")
    print(f"  python experiments/classical/hgb_fixed_key.py")
    print(f"  python experiments/quantum/q5_fixed_key.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-per-class", type=int, default=600)
    parser.add_argument("--seed",        type=int, default=42)
    args = parser.parse_args()
    main(n_per_class=args.n_per_class, seed=args.seed)