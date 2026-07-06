"""
demo_pipeline.py

RISE 2026 demo script — end-to-end pipeline with fixed keys.

Shows the classifier correctly identifying all three cipher families
and decrypting each one:

  MONO  — Caesar shift 3
  POLY  — Vigenere key "KEY"
  DIG   — Playfair keyword "CIPHER"

The classifier was trained on RANDOM keys — these fixed-key examples
are held-out demo inputs that test generalisation.

Usage
-----
    python demo_pipeline.py
    python demo_pipeline.py --phrase "INTELLIGENCEOPERATIONS"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from core.pipeline import PipelineFactory
from core.features.bigram_table import ALPHABET, N_LETTERS


# ---------------------------------------------------------------------------
# Shared padding helper
# ---------------------------------------------------------------------------

def remove_playfair_padding(text: str) -> str:
    """Remove X padding inserted by Playfair encoding rules."""
    # Remove trailing X (odd-length padding)
    if text.endswith('X'):
        text = text[:-1]
    # Remove X inserted between identical surrounding chars: HELXLO -> HELLO
    result = list(text)
    i = 1
    while i < len(result) - 1:
        if result[i] == 'X' and result[i - 1] == result[i + 1]:
            result.pop(i)
        else:
            i += 1
    return "".join(result)


# ---------------------------------------------------------------------------
# Fixed-key cipher helpers
# ---------------------------------------------------------------------------

def caesar_encrypt(plaintext: str, shift: int) -> str:
    ct = "".join(c for c in plaintext.upper() if c.isalpha())
    return "".join(
        chr((ord(c) - ord('A') + shift) % N_LETTERS + ord('A'))
        for c in ct
    )


def caesar_decrypt(ciphertext: str, shift: int) -> str:
    ct = "".join(c for c in ciphertext.upper() if c.isalpha())
    return "".join(
        chr((ord(c) - ord('A') - shift) % N_LETTERS + ord('A'))
        for c in ct
    )


def vigenere_encrypt(plaintext: str, key: str) -> str:
    ct  = "".join(c for c in plaintext.upper() if c.isalpha())
    key = key.upper()
    k   = len(key)
    return "".join(
        chr((ord(c) - ord('A') + ord(key[i % k]) - ord('A')) % N_LETTERS + ord('A'))
        for i, c in enumerate(ct)
    )


def vigenere_decrypt(ciphertext: str, key: str) -> str:
    ct  = "".join(c for c in ciphertext.upper() if c.isalpha())
    key = key.upper()
    k   = len(key)
    return "".join(
        chr((ord(c) - ord(key[i % k]) + N_LETTERS) % N_LETTERS + ord('A'))
        for i, c in enumerate(ct)
    )


def playfair_encrypt(plaintext: str, keyword: str) -> str:
    def build_grid(kw: str) -> list[str]:
        seen, grid = set(), []
        for c in (kw.upper() + ALPHABET):
            c = 'I' if c == 'J' else c
            if c.isalpha() and c not in seen:
                seen.add(c)
                grid.append(c)
        return grid

    def pos(grid: list[str], letter: str) -> tuple[int, int]:
        idx = grid.index(letter)
        return idx // 5, idx % 5

    # Prepare plaintext: uppercase, letters only, J→I
    clean = []
    for c in plaintext.upper():
        if c.isalpha():
            clean.append('I' if c == 'J' else c)

    # Insert X between repeated pairs
    prepared: list[str] = []
    i = 0
    while i < len(clean):
        prepared.append(clean[i])
        if i + 1 < len(clean) and clean[i] == clean[i + 1]:
            prepared.append('X')
        i += 1
    if len(prepared) % 2 != 0:
        prepared.append('X')

    grid   = build_grid(keyword)
    result = []
    for i in range(0, len(prepared), 2):
        a, b    = prepared[i], prepared[i + 1]
        ra, ca  = pos(grid, a)
        rb, cb  = pos(grid, b)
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


def playfair_decrypt(ciphertext: str, keyword: str) -> str:
    def build_grid(kw: str) -> list[str]:
        seen, grid = set(), []
        for c in (kw.upper() + ALPHABET):
            c = 'I' if c == 'J' else c
            if c.isalpha() and c not in seen:
                seen.add(c)
                grid.append(c)
        return grid

    def pos(grid: list[str], letter: str) -> tuple[int, int]:
        idx = grid.index(letter)
        return idx // 5, idx % 5

    ct     = "".join(c for c in ciphertext.upper() if c.isalpha())
    grid   = build_grid(keyword)
    result = []
    for i in range(0, len(ct) - 1, 2):
        a, b    = ct[i], ct[i + 1]
        ra, ca  = pos(grid, a)
        rb, cb  = pos(grid, b)
        if ra == rb:
            result.append(grid[ra * 5 + (ca - 1) % 5])
            result.append(grid[rb * 5 + (cb - 1) % 5])
        elif ca == cb:
            result.append(grid[((ra - 1) % 5) * 5 + ca])
            result.append(grid[((rb - 1) % 5) * 5 + cb])
        else:
            result.append(grid[ra * 5 + cb])
            result.append(grid[rb * 5 + ca])

    return remove_playfair_padding("".join(result))


# ---------------------------------------------------------------------------
# Demo cases — one per family, fixed keys, same phrase
# ---------------------------------------------------------------------------

def make_demo_cases(phrase: str) -> list[dict]:
    return [
        {
            "family":   "MONO",
            "encrypt":  lambda p: caesar_encrypt(p, 3),
            "decrypt":  lambda c: caesar_decrypt(c, 3),
            "key_desc": "Caesar shift=3",
        },
        {
            "family":   "POLY",
            "encrypt":  lambda p: vigenere_encrypt(p, "KEY"),
            "decrypt":  lambda c: vigenere_decrypt(c, "KEY"),
            "key_desc": "Vigenere key='KEY'",
        },
        {
            "family":   "DIG",
            "encrypt":  lambda p: playfair_encrypt(p, "CIPHER"),
            "decrypt":  lambda c: playfair_decrypt(c, "CIPHER"),
            "key_desc": "Playfair keyword='CIPHER'",
        },
    ]


# ---------------------------------------------------------------------------
# Main demo
# ---------------------------------------------------------------------------

def run_demo(phrase: str) -> None:
    print("Loading pipeline...")
    pipeline = PipelineFactory.build("classical")
    print("Pipeline ready.\n")

    print("=" * 65)
    print("  CIPHER FAMILY CLASSIFICATION + DECRYPTION DEMO")
    print(f"  Plaintext : {phrase}  ({len(phrase)} chars)")
    print("=" * 65)

    all_correct = True

    for case in make_demo_cases(phrase):
        family     = case["family"]
        ciphertext = case["encrypt"](phrase)
        decrypted  = case["decrypt"](ciphertext)
        key_desc   = case["key_desc"]

        # ML classifier — no key knowledge
        result = pipeline.run(ciphertext)

        classification_correct = result.predicted_label.value == family
        decryption_correct     = decrypted == phrase

        print(f"\n  [{family}]  {key_desc}")
        print(f"  Plaintext  : {phrase}")
        print(f"  Ciphertext : {ciphertext}")
        print(f"  {'─' * 53}")

        status   = "✓" if classification_correct else "✗"
        conf_bar = "█" * int(result.confidence * 20)
        print(f"  Classified : {result.predicted_label.value} {status}  "
              f"conf={result.confidence:.3f}  [{conf_bar:<20}]")

        for label in ["MONO", "POLY", "DIG"]:
            p   = result.all_probabilities.get(label, 0.0)
            bar = "█" * int(p * 20)
            tag = " ← predicted" if label == result.predicted_label.value else ""
            print(f"               {label}: {p:.3f}  [{bar:<20}]{tag}")

        d_status = "✓" if decryption_correct else "✗"
        print(f"  Decrypted  : {decrypted} {d_status}")
        print(f"  Timing     : {result.timing.total_ms:.1f}ms  "
              f"(feat={result.timing.feature_extraction_ms:.1f}ms  "
              f"clf={result.timing.classification_ms:.1f}ms)")

        if not classification_correct:
            all_correct = False
            print(f"  !! Misclassified as {result.predicted_label.value} "
                  f"(expected {family})")

    print("\n" + "=" * 65)
    if all_correct:
        print("  All three families correctly identified. ✓")
    else:
        print("  Some misclassifications — check phrase length (use 15-25 chars).")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline demo with fixed keys")
    parser.add_argument(
        "--phrase",
        default="INTELLIGENCEOPERATIONS",
        help="Plaintext (letters only, 15-25 chars recommended)",
    )
    args   = parser.parse_args()
    phrase = "".join(c for c in args.phrase.upper() if c.isalpha())

    if len(phrase) < 15:
        print(f"WARNING: phrase is {len(phrase)} chars — use 15-25 for best results")

    run_demo(phrase)