"""
Exact Bayes-optimal cipher-family identification ("exact world").

Plaintexts are generated from a smoothed order-3 Markov model of English
(conditional quadgram probabilities + trigram start distribution). The SAME
model is used to compute the posterior, so for every family whose key space is
enumerated the posterior below is exactly the Bayes posterior:

    P(c | f) = sum_k P(k | f) * P_LM(D_k(c))          (D_k bijective on length-L strings)
    P(f | c) = P(f) P(c | f) / sum_f' P(f') P(c | f')

Families and key priors (all uniform within the stated sets):
    caesar     shift 1..25
    affine     a in units mod 26 except 1, b in 0..25          (286 keys)
    vigenere   period 2 or 3 (equal prob), key with >= 2 distinct letters
    beaufort   period 2 or 3 (equal prob), key with >= 2 distinct letters
    columnar   width 3..8 (equal prob), column order uniform
    random     uniform letters (no key)

Outputs per ciphertext: log10 P(c|f) for each family -> posterior, MAP
prediction, and the Bayes error estimate 1 - max_f P(f|c).

Usage:
    python -m cipherid.bayes --per 1000
"""

from __future__ import annotations

import argparse
import itertools
import math
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from cipherid.ciphers import CIPHERS, INV, UNITS, _columnar_perm, to_text
from cipherid.lm import QUADGRAM_FILE

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
EXACT_FAMILIES = ["caesar", "affine", "vigenere", "beaufort", "columnar", "random"]
EXACT_LENGTHS = [4, 6, 8, 10, 12, 16, 20, 24, 30, 40]
SMOOTH = 0.5                      # add-k smoothing on conditional quadgram counts
LN10 = math.log(10)


# ---------------------------------------------------------------------------
# Markov language model (order 3), shared by sampler and posterior
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def markov_tables() -> tuple[np.ndarray, np.ndarray]:
    """(log10 start P(abc) shape 26^3, log10 cond P(d|abc) shape 26^3 x 26)."""
    counts = np.zeros((26 ** 3, 26))
    for line in QUADGRAM_FILE.read_text().splitlines():
        g, n = line.split()
        a, b, c, d = (ord(ch) - 65 for ch in g)
        counts[(a * 26 + b) * 26 + c, d] = float(n)
    cond = counts + SMOOTH
    cond /= cond.sum(1, keepdims=True)
    start = counts.sum(1) + SMOOTH * 26
    start /= start.sum()
    return np.log10(start), np.log10(cond)


def loglik(texts: np.ndarray) -> np.ndarray:
    """Exact log10 P_LM(text) for (K, L) int arrays (L >= 3)."""
    ls, lc = markov_tables()
    t = texts.astype(np.int64)
    state = (t[:, :-3] * 26 + t[:, 1:-2]) * 26 + t[:, 2:-1]
    out = ls[(t[:, 0] * 26 + t[:, 1]) * 26 + t[:, 2]]
    if t.shape[1] > 3:
        out = out + lc[state, t[:, 3:]].sum(1)
    return out


def sample_plaintexts(n: int, L: int, rng: np.random.Generator) -> np.ndarray:
    ls, lc = markov_tables()
    start_cdf = np.cumsum(10 ** ls)
    cond_cdf = np.cumsum(10 ** lc, axis=1)
    out = np.empty((n, L), dtype=np.uint8)
    s = np.searchsorted(start_cdf, rng.random(n) * start_cdf[-1])
    s = np.minimum(s, 26 ** 3 - 1)
    out[:, 0], out[:, 1], out[:, 2] = s // 676, (s // 26) % 26, s % 26
    for i in range(3, L):
        cdf = cond_cdf[s]
        d = (cdf < rng.random(n)[:, None] * cdf[:, -1:]).sum(1)
        out[:, i] = np.minimum(d, 25)
        s = (s % 676) * 26 + out[:, i]
    return out


# ---------------------------------------------------------------------------
# Exact per-family marginal likelihoods
# ---------------------------------------------------------------------------

def _lse10(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + math.log10(float(np.sum(10.0 ** (x - m))))


@lru_cache(maxsize=None)
def _poly_keys(p: int) -> np.ndarray:
    k = np.array(list(itertools.product(range(26), repeat=p)), dtype=np.int16)
    return k[np.array([len(set(r)) > 1 for r in k.tolist()])]


@lru_cache(maxsize=None)
def _columnar_inv(L: int) -> dict[int, np.ndarray]:
    return {w: np.array([np.argsort(_columnar_perm(L, np.array(o))) for o in itertools.permutations(range(w))],
                        dtype=np.int16) for w in range(3, 9)}


_AFF = [(a, b) for a in UNITS if a != 1 for b in range(26)]
_AINV = np.array([INV[a] for a, _ in _AFF])[:, None]
_AB = np.array([b for _, b in _AFF])[:, None]


def log_marginals(ct: np.ndarray) -> dict[str, float]:
    """log10 P(c | f) for every exact family."""
    c = ct.astype(np.int64)[None, :]
    L = ct.shape[0]
    out = {}
    s = loglik((c - np.arange(1, 26)[:, None]) % 26)
    out["caesar"] = _lse10(s) - math.log10(25)
    s = loglik((_AINV * (c - _AB)) % 26)
    out["affine"] = _lse10(s) - math.log10(len(_AFF))
    for fam, sign in [("vigenere", 1), ("beaufort", -1)]:
        per_p = []
        for p in (2, 3):
            keys = _poly_keys(p).astype(np.int64)
            ks = np.tile(keys, (1, L // p + 1))[:, :L]
            dec = (c - ks) % 26 if sign == 1 else (ks - c) % 26
            per_p.append(_lse10(loglik(dec)) - math.log10(len(keys)))
        out[fam] = _lse10(np.array(per_p)) - math.log10(2)
    per_w = []
    for w, inv in _columnar_inv(L).items():
        per_w.append(_lse10(loglik(ct[inv])) - math.log10(len(inv)))
    out["columnar"] = _lse10(np.array(per_w)) - math.log10(6)
    out["random"] = -L * math.log10(26)
    return out


# ---------------------------------------------------------------------------
# Exact-world dataset + posteriors
# ---------------------------------------------------------------------------

def _encrypt(family: str, pt: np.ndarray, rng) -> np.ndarray:
    if family == "random":
        return rng.integers(0, 26, size=len(pt)).astype(np.uint8)
    if family in ("vigenere", "beaufort"):
        p = int(rng.integers(2, 4))
        keys = _poly_keys(p)
        key = keys[rng.integers(len(keys))].astype(np.uint8)
        return CIPHERS[family].encrypt(pt, key)
    if family == "columnar":
        w = int(rng.integers(3, 9))
        return CIPHERS["columnar"].encrypt(pt, rng.permutation(w))
    return CIPHERS[family].encrypt(pt, CIPHERS[family].random_key(rng))


def make_exact_dataset(per: int, lengths=EXACT_LENGTHS, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for L in lengths:
        for fam in EXACT_FAMILIES:
            pts = sample_plaintexts(per, L, rng)
            for i, pt in enumerate(pts):
                rows.append((fam, L, to_text(_encrypt(fam, pt, rng)), to_text(pt), i))
    return pd.DataFrame(rows, columns=["family", "length", "ciphertext", "plaintext", "seed_index"])


def _job(ciphertext: str) -> dict[str, float]:
    from cipherid.ciphers import to_codes
    return log_marginals(to_codes(ciphertext))


def posteriors(df: pd.DataFrame, workers: int = 8) -> pd.DataFrame:
    with Pool(workers) as pool:
        lm = pd.DataFrame(pool.map(_job, df.ciphertext.tolist(), chunksize=16))
    M = lm[EXACT_FAMILIES].values * LN10
    M -= M.max(1, keepdims=True)
    P = np.exp(M)
    P /= P.sum(1, keepdims=True)                        # uniform family prior
    post = pd.DataFrame(P, columns=[f"post_{f}" for f in EXACT_FAMILIES])
    out = pd.concat([df.reset_index(drop=True), lm.add_prefix("log10_"), post], axis=1)
    out["map"] = np.array(EXACT_FAMILIES)[P.argmax(1)]
    out["bayes_err"] = 1 - P.max(1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=1000, help="test samples per (family, length)")
    ap.add_argument("--train-per", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    data = ROOT / "data"
    make_exact_dataset(a.train_per, seed=100).to_csv(data / "exact_train.csv.gz", index=False)
    test = make_exact_dataset(a.per, seed=200)
    test.to_csv(data / "exact_test.csv.gz", index=False)
    res = posteriors(test, a.workers)
    res.to_csv(OUT / "bayes_exact_test.csv.gz", index=False)
    summary = res.groupby("length").agg(bayes_err=("bayes_err", "mean"),
                                        map_acc=("map", lambda s: (s == res.loc[s.index, "family"]).mean()))
    summary.to_csv(OUT / "bayes_exact_summary.csv")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
