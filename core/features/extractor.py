"""
core/features/extractor.py

Implements CryptoFeatureExtractor — computes all 35 statistical features
from a raw ciphertext string.

Feature groups
--------------
F01–F04   Unigram distribution     (ic, entropy, chi2_uniform, max_unigram_freq)
F05–F08   Decode hypothesis        (chi2_best_caesar, loglik_best_caesar,
                                    chi2_best_caesar_2nd, chi2_english_direct)
F09–F12   Bigram statistics        (bigram_ic, bigram_entropy,
                                    top_bigram_freq, bigram_chi2_english)
F13–F16   Periodicity / ACF        (ic_even, ic_odd, acf_max, acf_argmax)
F17–F18   Length                   (length, length_is_even)
F19–F21   Vigenere-targeted        (ic_even_odd_delta, best_period_ic,
                                    chi2_best_period_col)
F22–F24   Two-shift contrast       (loglik_2nd_best_caesar, loglik_shift_gap,
                                    loglik_top2_mean)
F25–F27   Trigram / quadgram fit   (loglik_trigram, loglik_quadgram,
                                    loglik_best_caesar_trigram)
F28–F30   Playfair structural      (double_letter_digram_count,
                                    reversed_pair_ratio, distinct_letter_count)
F31–F33   IC period profile        (ic_period_variance,
                                    ic_period_profile_max_gap,
                                    n_repeating_trigrams)
F34–F35   Chi2 shift distribution  (chi2_shift_variance, chi2_shift_norm_gap)

Design notes
------------
Groups 7-10 address specific weaknesses from the 73% baseline:
  Group 7  (two-shift):    MONO/POLY discriminator via log-likelihood gap
  Group 8  (n-gram fit):   DIG-targeted; quadgram score is the standard Playfair
                           fitness measure in practical cryptanalysis literature
  Group 9  (Playfair):     Hard structural invariants — DIG never has double-letter
                           digrams, reversed pairs are symmetric, J absent
  Group 10 (period/chi2):  POLY recall; IC variance across periods encodes the
                           "one dominant period" signal Vigenere produces

All features return finite floats. Empty or single-character inputs
return a zero vector.

References
----------
Friedman (1922)                    — IC and roughness measures
Shannon (1951)                     — entropy baseline
Sinkov (1966)                      — chi-square Caesar identification
practicalcryptography.com          — quadgram fitness, period IC scanning
Wikipedia: Playfair cipher         — double-letter digram invariant,
                                     reversed-pair property
"""

from __future__ import annotations

import math
from collections import Counter
from typing import TYPE_CHECKING

import numpy as np

from core.features.bigram_table import (
    ALPHABET,
    BIGRAM_FALLBACK_FREQ,
    ENGLISH_BIGRAM_FREQ,
    ENGLISH_UNIGRAM_FREQ,
    N_LETTERS,
)
from core.features.trigram_table import trigram_logprob
from core.features.quadgram_table import quadgram_logprob

if TYPE_CHECKING:
    pass


# ---------------------------------------------------------------------------
# Feature name order — must match config.yaml
# ---------------------------------------------------------------------------

FEATURE_NAMES: list[str] = [
    # Group 1: unigram distribution
    "ic",
    "entropy",
    "chi2_uniform",
    "max_unigram_freq",
    # Group 2: decode hypothesis testing
    "chi2_best_caesar",
    "loglik_best_caesar",
    "chi2_best_caesar_2nd",
    "chi2_english_direct",
    # Group 3: bigram statistics
    "bigram_ic",
    "bigram_entropy",
    "top_bigram_freq",
    "bigram_chi2_english",
    # Group 4: periodicity / autocorrelation
    "ic_even",
    "ic_odd",
    "acf_max",
    "acf_argmax",
    # Group 5: length features
    "length",
    "length_is_even",
    # Group 6: Vigenere-targeted short-text features
    "ic_even_odd_delta",
    "best_period_ic",
    "chi2_best_period_col",
    # Group 7: two-shift contrast (MONO vs POLY discriminator)
    "loglik_2nd_best_caesar",
    "loglik_shift_gap",
    "loglik_top2_mean",
    # Group 8: trigram / quadgram fitness (DIG-targeted)
    "loglik_trigram",
    "loglik_quadgram",
    "loglik_best_caesar_trigram",
    # Group 9: Playfair structural invariants (DIG-targeted)
    "double_letter_digram_count",
    "reversed_pair_ratio",
    "distinct_letter_count",
    # Group 10: IC period profile + chi2 distribution shape (POLY recall)
    "ic_period_variance",
    "ic_period_profile_max_gap",
    "n_repeating_trigrams",
    "chi2_shift_variance",
    "chi2_shift_norm_gap",
]

N_FEATURES: int = len(FEATURE_NAMES)


# ---------------------------------------------------------------------------
# Low-level statistical primitives
# ---------------------------------------------------------------------------

def _clean(ciphertext: str) -> str:
    """Uppercase, letters only."""
    return "".join(c.upper() for c in ciphertext if c.isalpha())


def _counts(text: str) -> dict[str, int]:
    return Counter(text)


def _ic(text: str) -> float:
    """Index of Coincidence. Returns 0.0 for text shorter than 2 chars."""
    n = len(text)
    if n < 2:
        return 0.0
    c = _counts(text)
    return sum(v * (v - 1) for v in c.values()) / (n * (n - 1))


def _entropy(text: str) -> float:
    """Shannon unigram entropy in bits."""
    n = len(text)
    if n == 0:
        return 0.0
    c = _counts(text)
    return -sum((v / n) * math.log2(v / n) for v in c.values() if v > 0)


def _chi2_vs_english(text: str) -> float:
    """Chi-square of observed letter frequencies vs English."""
    n = len(text)
    if n == 0:
        return 0.0
    c = _counts(text)
    total = 0.0
    for letter in ALPHABET:
        observed = c.get(letter, 0)
        expected = ENGLISH_UNIGRAM_FREQ[letter] * n
        total += (observed - expected) ** 2 / (expected + 1e-10)
    return total


def _chi2_vs_uniform(text: str) -> float:
    """Chi-square of observed frequencies vs uniform distribution."""
    n = len(text)
    if n == 0:
        return 0.0
    expected_each = n / N_LETTERS
    c = _counts(text)
    return sum(
        (c.get(letter, 0) - expected_each) ** 2 / (expected_each + 1e-10)
        for letter in ALPHABET
    )


def _loglik_vs_english(text: str) -> float:
    """Average unigram log-likelihood under English language model."""
    n = len(text)
    if n == 0:
        return 0.0
    c = _counts(text)
    return sum(
        c.get(letter, 0) * math.log(ENGLISH_UNIGRAM_FREQ.get(letter, 1e-10))
        for letter in ALPHABET
    ) / n


def _trigram_loglik(text: str) -> float:
    """
    Mean log10 trigram probability over all trigrams in text.
    Higher = more English-like at the 3-gram level.
    Returns 0.0 for text shorter than 3 chars.
    """
    if len(text) < 3:
        return 0.0
    n_tri = len(text) - 2
    return sum(trigram_logprob(text[i:i+3]) for i in range(n_tri)) / n_tri


def _quadgram_loglik(text: str) -> float:
    """
    Mean log10 quadgram probability over all quadgrams in text.
    Higher = more English-like at the 4-gram level.
    Returns 0.0 for text shorter than 4 chars.
    """
    if len(text) < 4:
        return 0.0
    n_quad = len(text) - 3
    return sum(quadgram_logprob(text[i:i+4]) for i in range(n_quad)) / n_quad


def _caesar_decode(text: str, shift: int) -> str:
    """Decode text by reversing a Caesar shift."""
    return "".join(
        chr((ord(c) - ord('A') - shift) % N_LETTERS + ord('A'))
        for c in text
    )


# ---------------------------------------------------------------------------
# CryptoFeatureExtractor
# ---------------------------------------------------------------------------

class CryptoFeatureExtractor:
    """
    Computes all 35 cryptanalytic statistical features for cipher family
    classification (MONO / POLY / DIG).

    Parameters
    ----------
    acf_max_lag : int
        Maximum lag for autocorrelation (default 5, covers key lengths 1-5).
    """

    def __init__(self, acf_max_lag: int = 5) -> None:
        self._acf_max_lag = acf_max_lag

    @property
    def feature_names(self) -> list[str]:
        return FEATURE_NAMES

    def extract(self, ciphertext: str) -> dict[str, float]:
        """
        Compute all 35 features for a single ciphertext.
        Returns a dict keyed by FEATURE_NAMES. All values are finite floats.
        Degenerate inputs (empty, single char) return a zero dict.
        """
        ct = _clean(ciphertext)
        if len(ct) < 2:
            return {name: 0.0 for name in FEATURE_NAMES}

        feats: dict[str, float] = {}
        n = len(ct)

        # ---- Group 1: Unigram distribution --------------------------------
        counts = _counts(ct)
        freqs  = {c: counts.get(c, 0) / n for c in ALPHABET}

        feats["ic"]               = _ic(ct)
        feats["entropy"]          = _entropy(ct)
        feats["chi2_uniform"]     = _chi2_vs_uniform(ct)
        feats["max_unigram_freq"] = max(freqs.values())

        # ---- Group 2: Decode hypothesis testing ---------------------------
        # Compute all 26 Caesar shifts once. Results are reused in Groups 7 & 10.
        shift_results: list[tuple[float, float]] = []  # (loglik, chi2) per shift
        for shift in range(N_LETTERS):
            decoded = _caesar_decode(ct, shift)
            shift_results.append((
                _loglik_vs_english(decoded),
                _chi2_vs_english(decoded),
            ))

        chi2_all    = [r[1] for r in shift_results]
        loglik_all  = [r[0] for r in shift_results]
        chi2_sorted = sorted(chi2_all)
        loglik_sorted = sorted(loglik_all, reverse=True)

        feats["chi2_best_caesar"]     = chi2_sorted[0]
        feats["chi2_best_caesar_2nd"] = chi2_sorted[1]
        feats["loglik_best_caesar"]   = loglik_sorted[0]
        feats["chi2_english_direct"]  = _chi2_vs_english(ct)

        # ---- Group 3: Bigram statistics -----------------------------------
        bigrams   = [ct[i:i+2] for i in range(n - 1)]
        n_bigrams = len(bigrams)

        if n_bigrams == 0:
            feats["bigram_ic"]           = 0.0
            feats["bigram_entropy"]      = 0.0
            feats["top_bigram_freq"]     = 0.0
            feats["bigram_chi2_english"] = 0.0
        else:
            bigram_counts = Counter(bigrams)
            n_bg = sum(bigram_counts.values())

            feats["bigram_ic"] = (
                sum(v * (v - 1) for v in bigram_counts.values()) / (n_bg * (n_bg - 1))
                if n_bg > 1 else 0.0
            )
            bg_probs = [v / n_bigrams for v in bigram_counts.values()]
            feats["bigram_entropy"]  = -sum(p * math.log2(p) for p in bg_probs if p > 0)
            feats["top_bigram_freq"] = max(bigram_counts.values()) / n_bigrams

            chi2_bg = 0.0
            for bg, obs in bigram_counts.items():
                exp_freq  = ENGLISH_BIGRAM_FREQ.get(bg, BIGRAM_FALLBACK_FREQ)
                exp_count = exp_freq * n_bigrams
                chi2_bg  += (obs - exp_count) ** 2 / (exp_count + 1e-10)
            feats["bigram_chi2_english"] = chi2_bg

        # ---- Group 4: Periodicity / autocorrelation -----------------------
        feats["ic_even"] = _ic(ct[0::2]) if len(ct[0::2]) >= 2 else 0.0
        feats["ic_odd"]  = _ic(ct[1::2]) if len(ct[1::2]) >= 2 else 0.0

        acf_values: dict[int, int] = {}
        for lag in range(1, self._acf_max_lag + 1):
            acf_values[lag] = sum(1 for i in range(n - lag) if ct[i] == ct[i + lag])
        feats["acf_max"]    = float(max(acf_values.values()))
        feats["acf_argmax"] = float(max(acf_values, key=acf_values.get))

        # ---- Group 5: Length features -------------------------------------
        feats["length"]         = float(n)
        feats["length_is_even"] = float(n % 2 == 0)

        # ---- Group 6: Vigenere-targeted short-text features ---------------
        feats["ic_even_odd_delta"] = abs(feats["ic_even"] - feats["ic_odd"])

        ENGLISH_IC = 0.0667
        best_period_ic   = 0.0
        best_period_chi2 = float("inf")
        period_col_ics: dict[int, float] = {}   # saved for Group 10

        for period in range(2, min(6, n)):
            cols    = [ct[start::period] for start in range(period)]
            col_ics = [_ic(col) for col in cols if len(col) >= 2]
            if not col_ics:
                continue
            avg_col_ic = sum(col_ics) / len(col_ics)
            period_col_ics[period] = avg_col_ic

            if abs(avg_col_ic - ENGLISH_IC) < abs(best_period_ic - ENGLISH_IC):
                best_period_ic = avg_col_ic

            for col in cols:
                if len(col) < 2:
                    continue
                col_chi2 = min(
                    _chi2_vs_english(_caesar_decode(col, s))
                    for s in range(N_LETTERS)
                )
                if col_chi2 < best_period_chi2:
                    best_period_chi2 = col_chi2

        feats["best_period_ic"]       = best_period_ic
        feats["chi2_best_period_col"] = best_period_chi2

        # ---- Group 7: Two-shift contrast ----------------------------------
        loglik_best = loglik_sorted[0]
        loglik_2nd  = loglik_sorted[1]

        feats["loglik_2nd_best_caesar"] = loglik_2nd
        feats["loglik_shift_gap"]       = loglik_best - loglik_2nd
        feats["loglik_top2_mean"]       = (loglik_best + loglik_2nd) / 2.0

        # ---- Group 8: Trigram / quadgram fitness --------------------------
        # Raw ciphertext n-gram score (no decode) — captures family-level
        # structural differences independent of shift
        feats["loglik_trigram"]  = _trigram_loglik(ct)
        feats["loglik_quadgram"] = _quadgram_loglik(ct)

        # Best trigram log-likelihood after optimal Caesar decode.
        # MONO: correct shift → English trigrams → high score
        # POLY: no shift → English-like trigrams → intermediate
        # DIG:  digraphic transform breaks trigram structure → low score
        feats["loglik_best_caesar_trigram"] = max(
            _trigram_loglik(_caesar_decode(ct, shift))
            for shift in range(N_LETTERS)
        )

        # ---- Group 9: Playfair structural invariants ----------------------
        # 9a. Double-letter consecutive pair rate (normalised)
        # Playfair's padding rule guarantees ZERO same-letter consecutive pairs
        # (e.g. EE never appears in Playfair ciphertext).
        # MONO and POLY inherit such pairs from plaintext ~1/26 of the time.
        double_count = sum(1 for i in range(n - 1) if ct[i] == ct[i + 1])
        feats["double_letter_digram_count"] = double_count / max(n - 1, 1)

        # 9b. Reversed-pair symmetry ratio
        # Playfair is self-inverse: AB→CD implies BA→DC.
        # This makes forward/reverse bigram frequencies more symmetric.
        # Metric: mean of min(f_xy, f_yx) / max(f_xy, f_yx) over distinct pairs.
        # 1.0 = perfect symmetry (DIG signal), 0.0 = all asymmetric.
        if n_bigrams > 0:
            bg_counts = Counter(ct[i:i+2] for i in range(n - 1))
            ratios: list[float] = []
            seen: set[str] = set()
            for bg, cnt in bg_counts.items():
                rev = bg[1] + bg[0]
                if bg == rev or bg in seen:
                    continue
                seen.add(bg)
                seen.add(rev)
                rev_cnt = bg_counts.get(rev, 0)
                if cnt + rev_cnt > 0:
                    ratios.append(min(cnt, rev_cnt) / max(cnt, rev_cnt))
            feats["reversed_pair_ratio"] = sum(ratios) / len(ratios) if ratios else 0.0
        else:
            feats["reversed_pair_ratio"] = 0.0

        # 9c. Distinct letter count
        # Playfair output never contains J (I/J merged, J eliminated from alphabet).
        # On short texts this is noisy, but combined with the above it adds signal.
        feats["distinct_letter_count"] = float(len(set(ct)))

        # ---- Group 10: IC period profile + chi2 distribution shape -------
        # 10a. Variance of average column IC across candidate periods 2-5
        # POLY: one period dominates → one high IC value, others lower → high variance
        # MONO: all periods give column IC ≈ global IC → near-zero variance
        if len(period_col_ics) >= 2:
            ic_vals = list(period_col_ics.values())
            mean_ic = sum(ic_vals) / len(ic_vals)
            feats["ic_period_variance"] = sum((v - mean_ic) ** 2 for v in ic_vals) / len(ic_vals)
            sorted_ics = sorted(ic_vals, reverse=True)
            feats["ic_period_profile_max_gap"] = sorted_ics[0] - sorted_ics[1]
        else:
            feats["ic_period_variance"]        = 0.0
            feats["ic_period_profile_max_gap"] = 0.0

        # 10b. Normalised count of repeated trigrams
        # Vigenere with short key on 15-25 chars occasionally produces repeat
        # trigrams at key-length multiples; monoalphabetic rarely does.
        if n >= 3:
            tri_counts = Counter(ct[i:i+3] for i in range(n - 2))
            n_repeating = sum(1 for v in tri_counts.values() if v > 1)
            feats["n_repeating_trigrams"] = n_repeating / max(n - 2, 1)
        else:
            feats["n_repeating_trigrams"] = 0.0

        # 10c. Variance of chi2 scores across all 26 shifts
        # MONO: one shift is a clear outlier (very low chi2) → high variance
        # POLY: all shifts cluster similarly → low variance
        chi2_mean = sum(chi2_all) / N_LETTERS
        feats["chi2_shift_variance"] = sum((v - chi2_mean) ** 2 for v in chi2_all) / N_LETTERS

        # 10d. Normalised chi2 gap (scale-invariant)
        feats["chi2_shift_norm_gap"] = (chi2_sorted[1] - chi2_sorted[0]) / (chi2_sorted[0] + 1e-10)

        return feats

    def extract_batch(self, ciphertexts: list[str]) -> np.ndarray:
        """
        Extract features for a list of ciphertexts.
        Returns np.ndarray of shape (n_samples, N_FEATURES).
        Column order matches FEATURE_NAMES.
        """
        rows = [self.extract(ct) for ct in ciphertexts]
        return np.array(
            [[row[name] for name in FEATURE_NAMES] for row in rows],
            dtype=np.float64,
        )

    def extract_to_vector(self, ciphertext: str) -> np.ndarray:
        """
        Extract a single ciphertext to a 1D numpy array of shape (N_FEATURES,).
        Column order matches FEATURE_NAMES.
        """
        feats = self.extract(ciphertext)
        return np.array([feats[name] for name in FEATURE_NAMES], dtype=np.float64)