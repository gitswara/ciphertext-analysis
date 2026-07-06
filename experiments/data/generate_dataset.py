"""
experiments/data/generate_dataset.py

Generates the balanced synthetic cipher dataset.

Plaintext: English phrases of 15-25 characters (concatenated words).
Per phrase, generates three ciphertexts:
  - MONO: Caesar cipher with a random shift (1-25)
  - POLY: Vigenere cipher with a random key (length 2-5)
  - DIG:  Playfair cipher with a random keyword

Dataset properties:
  - 20,000 samples per class (60,000 total)
  - Perfectly balanced
  - One plaintext -> three ciphertexts (controls lexical confound)
  - Phrase lengths 15-25 characters — enough signal for statistical
    features to separate families, short enough that classical
    algorithms (Kasiski, Friedman) remain unreliable

Output: data/cipher_dataset.csv
Columns: plaintext, ciphertext, label, key_info, length, <21 feature columns>

Usage
-----
python experiments/data/generate_dataset.py
python experiments/data/generate_dataset.py --config config.yaml --out data/cipher_dataset.csv
"""

from __future__ import annotations

import argparse
import random
import string
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from wordfreq import top_n_list, zipf_frequency
from pycipher import Vigenere

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import yaml

from core.features.extractor import CryptoFeatureExtractor, FEATURE_NAMES
from core.features.bigram_table import N_LETTERS


# ---------------------------------------------------------------------------
# Cipher implementations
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
    clean = []
    for c in plaintext.upper():
        if c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ':
            clean.append('I' if c == 'J' else c)

    if len(clean) < 2:
        return ""

    # Insert X between repeated letters in a pair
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
        a, b = prepared[i], prepared[i + 1]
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
# Key generators
# ---------------------------------------------------------------------------

def random_caesar_shift(rng: random.Random, min_shift: int, max_shift: int) -> int:
    return rng.randint(min_shift, max_shift)


def random_vigenere_key(rng: random.Random, min_len: int, max_len: int) -> str:
    length = rng.randint(min_len, max_len)
    return "".join(rng.choices(string.ascii_uppercase, k=length))


def random_playfair_keyword(rng: random.Random) -> str:
    length = rng.randint(3, 8)
    keyword = "".join(rng.choices(string.ascii_uppercase, k=length))
    while len(set(keyword)) < 2:
        keyword = "".join(rng.choices(string.ascii_uppercase, k=length))
    return keyword


# ---------------------------------------------------------------------------
# Phrase builder
# ---------------------------------------------------------------------------

def build_phrase_pool(
    zipf_min: float,
    word_min_len: int,
    word_max_len: int,
    lang: str = "en",
) -> list[str]:
    """
    Build a pool of common English words used to construct phrases.
    Words are 3-8 characters, Zipf >= zipf_min, ASCII alpha only.
    """
    candidates = top_n_list(lang, 500_000)
    pool: list[str] = []
    for w in candidates:
        if not w.isascii() or not w.isalpha():
            continue
        if not (word_min_len <= len(w) <= word_max_len):
            continue
        if zipf_frequency(w, lang) < zipf_min:
            break
        pool.append(w.upper())
        if len(pool) >= 50_000:
            break
    print(f"  Word pool: {len(pool)} words, "
          f"lengths {min(len(w) for w in pool)}-{max(len(w) for w in pool)}")
    return pool


def build_phrases(
    pool:      list[str],
    n_target:  int,
    min_len:   int,
    max_len:   int,
    rng:       random.Random,
) -> list[str]:
    """
    Build n_target unique phrases by concatenating random words,
    trimmed to a random length in [min_len, max_len].
    """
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

        if not phrase.isalpha():
            continue
        if phrase in seen:
            continue
        seen.add(phrase)
        phrases.append(phrase)

    if len(phrases) < n_target:
        raise RuntimeError(
            f"Only built {len(phrases)} unique phrases (need {n_target}). "
            "Increase word pool or relax constraints."
        )

    print(f"  Built {len(phrases)} phrases, "
          f"lengths {min(len(p) for p in phrases)}-{max(len(p) for p in phrases)}")
    return phrases


# ---------------------------------------------------------------------------
# Dataset generator
# ---------------------------------------------------------------------------

def generate_dataset(config: dict, out_path: Path, seed: int = 42) -> None:
    rng = random.Random(seed)

    d             = config["data"]
    n_per_class   = d["n_samples_per_class"]
    min_len       = d["word_length_min"]       # phrase min length (15)
    max_len       = d["word_length_max"]       # phrase max length (25)
    zipf_min      = d["zipf_min"]
    vig_min_key   = d["vigenere_key_length_min"]
    vig_max_key   = d["vigenere_key_length_max"]
    caesar_min    = d["caesar_shift_min"]
    caesar_max    = d["caesar_shift_max"]
    pw_min        = d.get("phrase_word_min_len", 3)
    pw_max        = d.get("phrase_word_max_len", 8)

    extractor = CryptoFeatureExtractor()

    print(f"Building phrase pool (phrase len {min_len}-{max_len}, Zipf>={zipf_min})...")
    pool = build_phrase_pool(zipf_min, pw_min, pw_max)

    print(f"Building {n_per_class} unique phrases...")
    phrases = build_phrases(pool, n_per_class, min_len, max_len, rng)

    rows: list[dict] = []

    for phrase in tqdm(phrases, desc="Encrypting"):

        # ---- MONO: Caesar ------------------------------------------------
        shift   = random_caesar_shift(rng, caesar_min, caesar_max)
        ct_mono = caesar_encrypt(phrase, shift)
        if ct_mono:
            feats = extractor.extract(ct_mono)
            rows.append({
                "plaintext":  phrase,
                "ciphertext": ct_mono,
                "label":      "MONO",
                "key_info":   f"shift={shift}",
                "length":     len(ct_mono),
                **feats,
            })

        # ---- POLY: Vigenere ----------------------------------------------
        vig_key = random_vigenere_key(rng, vig_min_key, vig_max_key)
        ct_poly = vigenere_encrypt(phrase, vig_key)
        if ct_poly:
            feats = extractor.extract(ct_poly)
            rows.append({
                "plaintext":  phrase,
                "ciphertext": ct_poly,
                "label":      "POLY",
                "key_info":   f"key={vig_key}",
                "length":     len(ct_poly),
                **feats,
            })

        # ---- DIG: Playfair -----------------------------------------------
        pf_key = random_playfair_keyword(rng)
        ct_dig  = playfair_encrypt(phrase, pf_key)
        if ct_dig:
            feats = extractor.extract(ct_dig)
            rows.append({
                "plaintext":  phrase,
                "ciphertext": ct_dig,
                "label":      "DIG",
                "key_info":   f"keyword={pf_key}",
                "length":     len(ct_dig),
                **feats,
            })

    df = pd.DataFrame(rows)

    print(f"\nRows before balancing: {len(df)}")
    print(df["label"].value_counts().to_string())

    # Trim to exact balance
    min_count = df["label"].value_counts().min()
    df = (
        df.groupby("label", group_keys=False)
          .apply(lambda g: g.sample(min_count, random_state=seed))
          .reset_index(drop=True)
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(f"\nDataset saved to {out_path}")
    print(f"Total rows:  {len(df)}")
    print(f"Class counts:\n{df['label'].value_counts().to_string()}")
    print(f"Plaintext length: {df['plaintext'].str.len().min()}-{df['plaintext'].str.len().max()}")
    print(f"Ciphertext length: {df['length'].min()}-{df['length'].max()}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate cipher dataset")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--out",    default=None)
    parser.add_argument("--seed",   type=int, default=42)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    out_path = Path(args.out) if args.out else Path(config["paths"]["dataset"])
    generate_dataset(config, out_path, seed=args.seed)


if __name__ == "__main__":
    main()