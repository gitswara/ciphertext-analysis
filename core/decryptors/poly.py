"""
core/decryptors/poly.py

PolyDecryptor — decrypts Vigenere ciphers with unknown key.

Strategy
--------
1. Estimate key length (1-5) using Friedman's Index of Coincidence method:
   for each candidate period k, extract every k-th character into k columns,
   compute IC of each column, take the average. The period whose average IC
   is closest to English IC (0.067) is the most likely key length.

2. For each column (a Caesar cipher with one key letter), find the best
   shift by chi-square against English unigram frequencies.

3. Assemble the key and decrypt.

4. Score all candidate key lengths by the resulting plaintext's log-likelihood
   and return the highest-scoring result.

At 5-10 characters this method is noisy — quality is marked LOW accordingly.
The pipeline fallback handles cases where the decode fails the dictionary check.

References
----------
Friedman (1922) — IC-based key length estimation
Sinkov (1966)   — chi-square column frequency analysis
"""

from __future__ import annotations

import math
from collections import Counter

from core.features.bigram_table import (
    ALPHABET,
    ENGLISH_UNIGRAM_FREQ,
    N_LETTERS,
)
from core.result import CipherFamily, DecryptionQuality

# English IC — target value for correctly-split Vigenere columns
ENGLISH_IC: float = 0.0667


class PolyDecryptor:
    """
    Implements CipherDecryptor for CipherFamily.POLY.

    Parameters
    ----------
    max_key_length : int
        Maximum key length to try (default 5, matching dataset generation).
    """

    def __init__(self, max_key_length: int = 5) -> None:
        self._max_key_length = max_key_length

    @property
    def cipher_family(self) -> CipherFamily:
        return CipherFamily.POLY

    def decrypt(self, ciphertext: str) -> tuple[str, DecryptionQuality]:
        """
        Returns
        -------
        plaintext : str
            Best Vigenere decode across all tried key lengths.
        quality : DecryptionQuality
            LOW  — short texts make key length estimation unreliable.
            HIGH — only if text is long enough for reliable IC (>= 20 chars).
            FAILED — empty or non-alphabetic input.
        """
        ct = "".join(c.upper() for c in ciphertext if c.isalpha())

        if not ct:
            return "", DecryptionQuality.FAILED

        # Try all key lengths, pick the best by plaintext log-likelihood
        best_plain   = ""
        best_score   = float("-inf")

        for key_len in range(1, self._max_key_length + 1):
            key   = self._recover_key(ct, key_len)
            plain = self._apply_key(ct, key)
            score = self._loglik(plain)
            if score > best_score:
                best_score  = score
                best_plain  = plain

        quality = (
            DecryptionQuality.HIGH if len(ct) >= 20
            else DecryptionQuality.LOW
        )

        return best_plain, quality

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _column_ic(self, text: str, period: int) -> float:
        """Average IC across all k columns when text is split by period k."""
        if period == 0 or len(text) < period:
            return 0.0
        ics = []
        for start in range(period):
            col = text[start::period]
            ics.append(self._ic(col))
        return sum(ics) / len(ics)

    def _ic(self, text: str) -> float:
        n = len(text)
        if n < 2:
            return 0.0
        c = Counter(text)
        return sum(v * (v - 1) for v in c.values()) / (n * (n - 1))

    def _best_shift_for_column(self, column: str) -> int:
        """Chi-square best Caesar shift for a single Vigenere column."""
        best_shift = 0
        best_chi2  = float("inf")
        n = len(column)
        if n == 0:
            return 0
        counts = Counter(column)
        for shift in range(N_LETTERS):
            chi2 = 0.0
            for i, letter in enumerate(ALPHABET):
                # letter at position i decodes to (i - shift) mod 26
                src = chr((i - shift) % N_LETTERS + ord('A'))
                observed = counts.get(src, 0)
                expected = ENGLISH_UNIGRAM_FREQ[letter] * n
                chi2 += (observed - expected) ** 2 / (expected + 1e-10)
            if chi2 < best_chi2:
                best_chi2  = chi2
                best_shift = shift
        return best_shift

    def _recover_key(self, text: str, key_len: int) -> str:
        """Recover Vigenere key of given length by column frequency analysis."""
        key = ""
        for start in range(key_len):
            col   = text[start::key_len]
            shift = self._best_shift_for_column(col)
            key  += chr(shift + ord('A'))
        return key

    def _apply_key(self, text: str, key: str) -> str:
        """Decrypt text using the given Vigenere key."""
        if not key:
            return text
        k = len(key)
        return "".join(
            chr((ord(c) - ord('A') - ord(key[i % k]) + N_LETTERS) % N_LETTERS + ord('A'))
            for i, c in enumerate(text)
        )

    def _loglik(self, text: str) -> float:
        """Average unigram log-likelihood under English model."""
        n = len(text)
        if n == 0:
            return float("-inf")
        counts = Counter(text)
        return sum(
            counts.get(letter, 0) * math.log(ENGLISH_UNIGRAM_FREQ.get(letter, 1e-10))
            for letter in ALPHABET
        ) / n