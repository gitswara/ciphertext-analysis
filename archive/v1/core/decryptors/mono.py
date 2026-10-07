"""
core/decryptors/mono.py

MonoDecryptor — decrypts monoalphabetic substitution ciphers
(Caesar family, any shift 0-25).

Strategy
--------
Try all 26 possible Caesar shifts. Score each candidate plaintext
using chi-square goodness-of-fit against English unigram frequencies.
Return the shift that minimises chi-square (closest to English).

This is the classical brute-force approach. It works at any text
length, but confidence degrades below ~8 characters.
"""

from __future__ import annotations

from core.features.bigram_table import (
    ALPHABET,
    ENGLISH_UNIGRAM_FREQ,
    N_LETTERS,
)
from core.result import CipherFamily, DecryptionQuality


class MonoDecryptor:
    """
    Implements CipherDecryptor for CipherFamily.MONO.

    Tries all 26 Caesar shifts, picks the best by chi-square fit
    to English unigram frequencies, and returns the decoded string.
    """

    @property
    def cipher_family(self) -> CipherFamily:
        return CipherFamily.MONO

    def decrypt(self, ciphertext: str) -> tuple[str, DecryptionQuality]:
        """
        Parameters
        ----------
        ciphertext : str
            Raw ciphertext (case-insensitive, letters only).

        Returns
        -------
        plaintext : str
            Best Caesar-decoded string (uppercase).
        quality : DecryptionQuality
            HIGH if text is long enough to be confident (>= 5 chars).
            LOW  if text is very short (< 5 chars) — result may be wrong.
            FAILED if input is empty or non-alphabetic.
        """
        ct = "".join(c.upper() for c in ciphertext if c.isalpha())

        if not ct:
            return "", DecryptionQuality.FAILED

        best_shift = self._best_shift(ct)
        plaintext  = self._apply_shift(ct, best_shift)

        quality = (
            DecryptionQuality.HIGH if len(ct) >= 5
            else DecryptionQuality.LOW
        )

        return plaintext, quality

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _apply_shift(self, text: str, shift: int) -> str:
        """Reverse a Caesar shift of `shift` positions."""
        return "".join(
            chr((ord(c) - ord('A') - shift) % N_LETTERS + ord('A'))
            for c in text
        )

    def _chi2_english(self, text: str) -> float:
        """Chi-square of text letter frequencies vs English."""
        n = len(text)
        if n == 0:
            return float("inf")
        from collections import Counter
        counts = Counter(text)
        total = 0.0
        for letter in ALPHABET:
            observed = counts.get(letter, 0)
            expected = ENGLISH_UNIGRAM_FREQ[letter] * n
            total += (observed - expected) ** 2 / (expected + 1e-10)
        return total

    def _best_shift(self, text: str) -> int:
        """Return the Caesar shift (0-25) that minimises chi-square."""
        best_shift = 0
        best_score = float("inf")
        for shift in range(N_LETTERS):
            decoded = self._apply_shift(text, shift)
            score   = self._chi2_english(decoded)
            if score < best_score:
                best_score = score
                best_shift = shift
        return best_shift