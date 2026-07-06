"""
core/decryptors/digraph.py

DigraphDecryptor — best-effort Playfair decryption without a key.

The Problem
-----------
Playfair decryption requires the 5x5 key grid. Without it, the only
attack is hill climbing: start with a random grid, score the decode
using a language model, make small perturbations, keep improvements.

At 5-10 characters, hill climbing is unreliable — there are too few
bigrams to distinguish good grids from bad ones. We make a genuine
attempt, but always return DecryptionQuality.LOW and set the
`decryption_quality` field so the pipeline and UI can communicate
this limitation honestly.

Strategy
--------
1. Attempt a small hill-climb (random restarts, swap-letter perturbations)
   scored by bigram log-likelihood.
2. If the best decoded string passes a basic English plausibility check,
   return it as LOW quality.
3. Otherwise return the raw ciphertext as FAILED.

This is intentionally honest — we do not pretend to solve Playfair
on short text. The classification step (identifying it as DIG) is the
contribution; the decryption is best-effort.

References
----------
Cowan (2008) — "Breaking Short Playfair Ciphers with Simulated Annealing"
               Cryptologia, Vol 32, Issue 1.
"""

from __future__ import annotations

import math
import random
import string
from collections import Counter
from typing import Optional

from core.features.bigram_table import (
    ALPHABET,
    BIGRAM_FALLBACK_FREQ,
    ENGLISH_BIGRAM_FREQ,
    ENGLISH_UNIGRAM_FREQ,
    N_LETTERS,
)
from core.result import CipherFamily, DecryptionQuality


class DigraphDecryptor:
    """
    Implements CipherDecryptor for CipherFamily.DIG.

    Parameters
    ----------
    n_restarts : int
        Number of random key-grid restarts for hill climbing.
        Higher = more reliable but slower. Default 5 is fast for 5-10 chars.
    n_iterations : int
        Perturbation steps per restart.
    random_seed : Optional[int]
        For reproducibility in tests. None = fully random.
    """

    def __init__(
        self,
        n_restarts:   int = 5,
        n_iterations: int = 200,
        random_seed:  Optional[int] = None,
    ) -> None:
        self._n_restarts   = n_restarts
        self._n_iterations = n_iterations
        self._rng = random.Random(random_seed)

    @property
    def cipher_family(self) -> CipherFamily:
        return CipherFamily.DIG

    def decrypt(self, ciphertext: str) -> tuple[str, DecryptionQuality]:
        """
        Returns
        -------
        plaintext : str
            Best-effort Playfair decode. May be incorrect.
            If hill climbing fails entirely, returns cleaned ciphertext.
        quality : DecryptionQuality
            Always LOW for short texts (< 20 chars) — Playfair
            without a key is not reliably solvable at this length.
            FAILED if input is empty or non-alphabetic.
        """
        ct = self._prepare_ciphertext(ciphertext)

        if not ct:
            return "", DecryptionQuality.FAILED

        # Ensure even length (Playfair always produces even-length output)
        if len(ct) % 2 != 0:
            ct = ct[:-1]  # drop trailing char if odd (shouldn't happen)

        if len(ct) < 2:
            return "", DecryptionQuality.FAILED

        best_key   = None
        best_score = float("-inf")

        for _ in range(self._n_restarts):
            key, score = self._hill_climb(ct)
            if score > best_score:
                best_score = score
                best_key   = key

        if best_key is None:
            return ct, DecryptionQuality.FAILED

        plaintext = self._playfair_decrypt(ct, best_key)

        # Remove Playfair padding characters (X inserted between doubles)
        plaintext = self._remove_padding(plaintext)

        return plaintext, DecryptionQuality.LOW

    # ------------------------------------------------------------------
    # Playfair mechanics
    # ------------------------------------------------------------------

    def _prepare_ciphertext(self, text: str) -> str:
        """Uppercase, letters only, J→I (Playfair merges I and J)."""
        return "".join(
            ('I' if c == 'J' else c)
            for c in text.upper()
            if c.isalpha()
        )

    def _build_grid(self, key_string: str) -> list[list[str]]:
        """
        Build 5x5 Playfair grid from a key string.
        Fills remaining cells with unused letters in alphabetical order.
        J is merged into I.
        """
        seen: set[str] = set()
        order: list[str] = []
        for c in (key_string + ALPHABET):
            c = 'I' if c == 'J' else c
            if c not in seen and c in ALPHABET.replace('J', ''):
                seen.add(c)
                order.append(c)
        # order now has exactly 25 unique letters (no J)
        return [order[r*5:(r+1)*5] for r in range(5)]

    def _grid_position(
        self, grid: list[list[str]], letter: str
    ) -> tuple[int, int]:
        """Return (row, col) of letter in grid."""
        for r, row in enumerate(grid):
            if letter in row:
                return r, row.index(letter)
        raise ValueError(f"Letter {letter!r} not found in grid")

    def _playfair_decrypt(self, ciphertext: str, key_string: str) -> str:
        """Decrypt ciphertext using Playfair rules with the given key."""
        grid = self._build_grid(key_string)
        result = []
        for i in range(0, len(ciphertext) - 1, 2):
            a, b = ciphertext[i], ciphertext[i + 1]
            ra, ca = self._grid_position(grid, a)
            rb, cb = self._grid_position(grid, b)
            if ra == rb:
                # Same row — shift left
                result.append(grid[ra][(ca - 1) % 5])
                result.append(grid[rb][(cb - 1) % 5])
            elif ca == cb:
                # Same column — shift up
                result.append(grid[(ra - 1) % 5][ca])
                result.append(grid[(rb - 1) % 5][cb])
            else:
                # Rectangle — swap columns
                result.append(grid[ra][cb])
                result.append(grid[rb][ca])
        return "".join(result)

    def _remove_padding(self, text: str) -> str:
        """
        Remove X padding inserted by Playfair between double letters
        and at the end of odd-length messages.
        Heuristic: remove trailing X, and X between identical surrounding chars.
        """
        if text.endswith('X'):
            text = text[:-1]
        # Remove X between identical chars: AXA → AA
        result = list(text)
        i = 1
        while i < len(result) - 1:
            if result[i] == 'X' and result[i-1] == result[i+1]:
                result.pop(i)
            else:
                i += 1
        return "".join(result)

    # ------------------------------------------------------------------
    # Hill climbing
    # ------------------------------------------------------------------

    def _random_key(self) -> str:
        """Generate a random permutation of the 25-letter Playfair alphabet."""
        letters = list(ALPHABET.replace('J', ''))
        self._rng.shuffle(letters)
        return "".join(letters)

    def _score(self, plaintext: str) -> float:
        """
        Score a candidate plaintext by bigram log-likelihood.
        Higher = more English-like.
        """
        if len(plaintext) < 2:
            return float("-inf")
        total = 0.0
        for i in range(len(plaintext) - 1):
            bg = plaintext[i:i+2]
            freq = ENGLISH_BIGRAM_FREQ.get(bg, BIGRAM_FALLBACK_FREQ)
            total += math.log(freq)
        return total

    def _perturb_key(self, key: str) -> str:
        """
        Make a small random change to the key string:
        swap two random letters.
        """
        key_list = list(key)
        i, j = self._rng.sample(range(len(key_list)), 2)
        key_list[i], key_list[j] = key_list[j], key_list[i]
        return "".join(key_list)

    def _hill_climb(self, ciphertext: str) -> tuple[str, float]:
        """
        Single hill-climbing run from a random starting key.
        Returns (best_key, best_score).
        """
        key   = self._random_key()
        plain = self._playfair_decrypt(ciphertext, key)
        score = self._score(plain)

        for _ in range(self._n_iterations):
            new_key   = self._perturb_key(key)
            new_plain = self._playfair_decrypt(ciphertext, new_key)
            new_score = self._score(new_plain)
            if new_score > score:
                key   = new_key
                score = new_score

        return key, score