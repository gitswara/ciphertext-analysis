"""
Classical ciphers over integer-coded text (A=0 ... Z=25, np.uint8 arrays).

Every cipher exposes:
    random_key(rng)          -> key
    encrypt(pt, key)         -> ct
    decrypt(ct, key)         -> pt

Closed-set families (used for training):
    caesar, affine, substitution, vigenere, playfair, columnar
Open-set families (held out, never trained on):
    beaufort, autokey, hill2, random

Key spaces are kept disjoint where families nest: affine excludes a=1
(that is Caesar) and Vigenere excludes single-letter keys (also Caesar).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

A = 26
UNITS = [a for a in range(1, A) if math.gcd(a, A) == 1]          # 12 units mod 26
INV = {a: pow(a, -1, A) for a in UNITS}


def to_codes(text: str) -> np.ndarray:
    return np.frombuffer(
        "".join(c for c in text.upper() if "A" <= c <= "Z").encode(), dtype=np.uint8
    ) - 65


def to_text(codes: np.ndarray) -> str:
    return (np.asarray(codes, dtype=np.uint8) + 65).tobytes().decode()


# ---------------------------------------------------------------------------
# Monoalphabetic
# ---------------------------------------------------------------------------

def caesar_key(rng):            return int(rng.integers(1, A))
def caesar_enc(pt, k):          return ((pt.astype(np.int16) + k) % A).astype(np.uint8)
def caesar_dec(ct, k):          return ((ct.astype(np.int16) - k) % A).astype(np.uint8)


def affine_key(rng):
    a = int(rng.choice([u for u in UNITS if u != 1]))
    return a, int(rng.integers(0, A))
def affine_enc(pt, k):          return ((k[0] * pt.astype(np.int16) + k[1]) % A).astype(np.uint8)
def affine_dec(ct, k):          return ((INV[k[0]] * (ct.astype(np.int16) - k[1])) % A).astype(np.uint8)


def subst_key(rng):             return rng.permutation(A).astype(np.uint8)
def subst_enc(pt, k):           return k[pt]
def subst_dec(ct, k):           return np.argsort(k).astype(np.uint8)[ct]


# ---------------------------------------------------------------------------
# Polyalphabetic
# ---------------------------------------------------------------------------

def vigenere_key(rng, lo=2, hi=5):
    while True:
        k = rng.integers(0, A, size=int(rng.integers(lo, hi + 1))).astype(np.uint8)
        if len(set(k.tolist())) > 1:
            return k
def vigenere_enc(pt, k):        return ((pt.astype(np.int16) + np.resize(k, len(pt))) % A).astype(np.uint8)
def vigenere_dec(ct, k):        return ((ct.astype(np.int16) - np.resize(k, len(ct))) % A).astype(np.uint8)


def beaufort_enc(pt, k):        return ((np.resize(k, len(pt)).astype(np.int16) - pt) % A).astype(np.uint8)
beaufort_dec = beaufort_enc     # Beaufort is an involution


def autokey_enc(pt, k):
    ks = np.concatenate([k, pt])[: len(pt)].astype(np.int16)
    return ((pt.astype(np.int16) + ks) % A).astype(np.uint8)
def autokey_dec(ct, k):
    out = np.empty(len(ct), dtype=np.uint8)
    ks = list(k.tolist())
    for i, c in enumerate(ct.tolist()):
        p = (c - ks[i]) % A
        out[i] = p
        ks.append(p)
    return out


# ---------------------------------------------------------------------------
# Playfair (standard rules, 5x5 grid, I/J merged)
# ---------------------------------------------------------------------------

J, I, X, Q = 9, 8, 23, 16
PF_ALPHA = np.array([c for c in range(A) if c != J], dtype=np.uint8)   # 25 letters


def playfair_key(rng):
    return rng.permutation(PF_ALPHA).astype(np.uint8)   # random grid (row-major)


def playfair_prepare(pt: np.ndarray) -> np.ndarray:
    """J->I, split into digraphs, insert X (or Q after X) inside doubled pairs, pad."""
    p = np.where(pt == J, I, pt).tolist()
    out: list[int] = []
    i = 0
    while i < len(p):
        a = p[i]
        b = p[i + 1] if i + 1 < len(p) else None
        if b is None:
            out += [a, Q if a == X else X]
            i += 1
        elif a == b:
            out += [a, Q if a == X else X]
            i += 1
        else:
            out += [a, b]
            i += 2
    return np.array(out, dtype=np.uint8)


def _pf_apply(text: np.ndarray, grid: np.ndarray, step: int) -> np.ndarray:
    pos = np.zeros(A, dtype=np.int16)
    pos[grid] = np.arange(25)
    r, c = pos[text] // 5, pos[text] % 5
    ra, ca, rb, cb = r[0::2], c[0::2], r[1::2], c[1::2]
    same_r, same_c = ra == rb, ca == cb
    na_r = np.where(same_c, (ra + step) % 5, ra)
    nb_r = np.where(same_c, (rb + step) % 5, rb)
    na_c = np.where(same_r, (ca + step) % 5, np.where(same_c, ca, cb))
    nb_c = np.where(same_r, (cb + step) % 5, np.where(same_c, cb, ca))
    out = np.empty(len(text), dtype=np.uint8)
    out[0::2] = grid[na_r * 5 + na_c]
    out[1::2] = grid[nb_r * 5 + nb_c]
    return out


def playfair_enc(pt, grid):     return _pf_apply(playfair_prepare(pt), grid, +1)
def playfair_dec(ct, grid):     return _pf_apply(ct, grid, -1)


# ---------------------------------------------------------------------------
# Transposition
# ---------------------------------------------------------------------------

def columnar_key(rng, lo=3, hi=8):
    return rng.permutation(int(rng.integers(lo, hi + 1))).astype(np.int64)


def _columnar_perm(n: int, order: np.ndarray) -> np.ndarray:
    w = len(order)
    idx = np.arange(n)
    return np.concatenate([idx[idx % w == col] for col in order])


def columnar_enc(pt, k):        return pt[_columnar_perm(len(pt), k)]
def columnar_dec(ct, k):
    out = np.empty_like(ct)
    out[_columnar_perm(len(ct), k)] = ct
    return out


# ---------------------------------------------------------------------------
# Hill 2x2 and random
# ---------------------------------------------------------------------------

def hill2_key(rng):
    while True:
        m = rng.integers(0, A, size=(2, 2))
        if math.gcd(int(round(np.linalg.det(m))) % A, A) == 1:
            return m.astype(np.int64)


def hill2_enc(pt, m):
    return ((m @ pt.astype(np.int64).reshape(-1, 2).T) % A).T.reshape(-1).astype(np.uint8)


def hill2_dec(ct, m):
    det = int(round(np.linalg.det(m))) % A
    adj = np.array([[m[1, 1], -m[0, 1]], [-m[1, 0], m[0, 0]]])
    return hill2_enc(ct, (pow(det, -1, A) * adj) % A)


def random_key(rng):            return rng
def random_enc(pt, rng):        return rng.integers(0, A, size=len(pt)).astype(np.uint8)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Cipher:
    name: str
    random_key: Callable[[np.random.Generator], Any]
    encrypt: Callable[[np.ndarray, Any], np.ndarray]
    decrypt: Callable[[np.ndarray, Any], np.ndarray] | None
    needs_even: bool = False


CIPHERS: dict[str, Cipher] = {c.name: c for c in [
    Cipher("caesar",       caesar_key,   caesar_enc,   caesar_dec),
    Cipher("affine",       affine_key,   affine_enc,   affine_dec),
    Cipher("substitution", subst_key,    subst_enc,    subst_dec),
    Cipher("vigenere",     vigenere_key, vigenere_enc, vigenere_dec),
    Cipher("playfair",     playfair_key, playfair_enc, playfair_dec, needs_even=True),
    Cipher("columnar",     columnar_key, columnar_enc, columnar_dec),
    Cipher("beaufort",     vigenere_key, beaufort_enc, beaufort_dec),
    Cipher("autokey",      vigenere_key, autokey_enc,  autokey_dec),
    Cipher("hill2",        hill2_key,    hill2_enc,    hill2_dec, needs_even=True),
    Cipher("random",       random_key,   random_enc,   None),
]}

CLOSED_SET = ["caesar", "affine", "substitution", "vigenere", "playfair", "columnar"]
OPEN_SET = ["beaufort", "autokey", "hill2", "random"]
