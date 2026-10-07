"""
Statistical feature vector for cipher-family identification.

All features are defined for any ciphertext length >= 4. Groups:
    unigram     IC, entropy, chi2 vs English, sorted-profile distance
                (invariant to any substitution key), max freq, distinct letters
    periodic    mean column IC for periods 1-8, lag-d coincidence rate d=1-8
    decode      best Caesar / affine quadgram score per char, gap to runner-up,
                raw (undecoded) quadgram score per char
    playfair    has J, doubled letter inside an aligned pair, doubled letter anywhere
    bigram      bigram IC, distinct-bigram fraction, reversed-pair rate
    length      length
"""

from __future__ import annotations

from multiprocessing import Pool

import numpy as np

from cipherid.ciphers import INV, J, UNITS, to_codes
from cipherid.lm import quadgram_indices, quadgram_table

# English letter frequencies A..Z
ENGLISH_UNIGRAM = np.array([
    8.167, 1.492, 2.782, 4.253, 12.702, 2.228, 2.015, 6.094, 6.966, 0.153, 0.772, 4.025, 2.406,
    6.749, 7.507, 1.929, 0.095, 5.987, 6.327, 9.056, 2.758, 0.978, 2.360, 0.150, 1.974, 0.074,
]) / 100.0
ENGLISH_SORTED = np.sort(ENGLISH_UNIGRAM)[::-1]
PERIODS = range(1, 9)

_AFF = [(a, b) for a in UNITS for b in range(26)]                 # includes a=1 (Caesar)
_AFF_AINV = np.array([INV[a] for a, _ in _AFF])[:, None]
_AFF_B = np.array([b for _, b in _AFF])[:, None]


def _ic(x: np.ndarray) -> float:
    n = len(x)
    if n < 2:
        return 0.0
    c = np.bincount(x, minlength=26)
    return float((c * (c - 1)).sum() / (n * (n - 1)))


def feature_names() -> list[str]:
    names = ["ic", "entropy", "chi2_english", "sorted_profile_l1", "max_freq", "distinct_letters"]
    names += [f"col_ic_p{p}" for p in PERIODS]
    names += [f"coinc_lag{d}" for d in PERIODS]
    names += ["best_col_ic", "best_col_ic_period"]
    names += ["caesar_best_q", "caesar_gap_q", "affine_best_q", "affine_gap_q", "raw_q"]
    names += ["has_j", "aligned_double", "any_double"]
    names += ["bigram_ic", "distinct_bigram_frac", "reversed_pair_rate"]
    names += ["length"]
    return names


def extract(ciphertext: str) -> np.ndarray:
    ct = to_codes(ciphertext)
    n = len(ct)
    counts = np.bincount(ct, minlength=26)
    freq = counts / n
    nz = freq[freq > 0]
    f = [
        _ic(ct),
        float(-(nz * np.log2(nz)).sum()),
        float((((counts - ENGLISH_UNIGRAM * n) ** 2) / (ENGLISH_UNIGRAM * n)).sum()),
        float(np.abs(np.sort(freq)[::-1] - ENGLISH_SORTED).sum()),
        float(freq.max()),
        float((counts > 0).sum()),
    ]
    col_ics = [np.mean([_ic(ct[s::p]) for s in range(p)]) for p in PERIODS]
    f += col_ics
    f += [float(np.mean(ct[d:] == ct[:-d])) if n > d else 0.0 for d in PERIODS]
    best_p = int(np.argmax(col_ics[1:])) + 2                       # best period >= 2
    f += [float(col_ics[best_p - 1]), float(best_p)]

    # decode-hypothesis scores (affine family includes the 26 Caesar keys at a=1)
    q = quadgram_table()
    dec = (_AFF_AINV * (ct[None, :].astype(np.int64) - _AFF_B)) % 26
    s = q[quadgram_indices(dec)].sum(axis=1) / max(n - 3, 1)
    caesar = np.sort(s[:26])[::-1]
    aff = np.sort(s)[::-1]
    f += [float(caesar[0]), float(caesar[0] - caesar[1]), float(aff[0]), float(aff[0] - aff[1])]
    f += [float(q[quadgram_indices(ct)].sum() / max(n - 3, 1))]

    pairs = ct[: n // 2 * 2]
    f += [float(J in ct), float(np.any(pairs[0::2] == pairs[1::2])), float(np.any(ct[1:] == ct[:-1]))]

    bg = ct[:-1].astype(np.int64) * 26 + ct[1:]
    bc = np.bincount(bg, minlength=676)
    nb = len(bg)
    rev = (ct[1:].astype(np.int64) * 26 + ct[:-1])
    present = bc > 0
    f += [
        float((bc * (bc - 1)).sum() / (nb * (nb - 1))) if nb > 1 else 0.0,
        float(present.sum() / nb),
        float(np.mean(present[rev] & (rev != bg))),
    ]
    f += [float(n)]
    return np.array(f, dtype=np.float64)


def extract_many(ciphertexts, workers: int = 8) -> np.ndarray:
    with Pool(workers) as pool:
        return np.vstack(pool.map(extract, list(ciphertexts), chunksize=256))
