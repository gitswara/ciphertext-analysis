"""
Classical cryptanalytic reference: identify the cipher family by *attacking*
the ciphertext under every family hypothesis and scoring the best decryption
with an English quadgram model.

For each family f this records
    max_f : best log10 quadgram likelihood found over keys of f
    lme_f : log10 of the mean likelihood over ALL keys (exact Bayesian
            marginal under the LM) -- only where the key space is enumerated

Search per family
    caesar        exhaustive (25 keys)                      -> exact lme
    affine        exhaustive (286 keys, a != 1)             -> exact lme
    vigenere      period 2-3 exhaustive, 4-5 coordinate ascent
    columnar      widths 3-8 exhaustive (46,200 keys)       -> exact lme
    substitution  steepest-ascent swap hill climb, restarts
    playfair      hard invariants (no J, no doubled aligned pair) then
                  steepest-ascent grid-swap hill climb, restarts

Usage:
    python -m cipherid.reference --split test --per 200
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

from cipherid.ciphers import INV, J, UNITS, PF_ALPHA, _columnar_perm, to_codes
from cipherid.lm import quadgram_indices, quadgram_table

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results"
FAMILIES = ["caesar", "affine", "substitution", "vigenere", "playfair", "columnar"]
LOG10_KEYSPACE = {
    "caesar": math.log10(25),
    "affine": math.log10(11 * 26),
    "substitution": math.lgamma(27) / math.log(10),
    "vigenere": math.log10(sum(26 ** p for p in range(2, 6))),
    "playfair": math.lgamma(26) / math.log(10) - math.log10(25),   # 25! grids / 25 equivalent shifts
    "columnar": math.log10(sum(math.factorial(w) for w in range(3, 9))),
}
ENGLISH_FREQ_ORDER = to_codes("ETAOINSHRDLCUMWFGYPBVKJXQZ")


def _score(texts: np.ndarray) -> np.ndarray:
    return quadgram_table()[quadgram_indices(texts)].sum(axis=-1)


def _lme10(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + math.log10(float(np.mean(10.0 ** (x - m))))


# ---------------------------------------------------------------------------
# Exhaustive families
# ---------------------------------------------------------------------------

def attack_caesar(ct):
    s = _score((ct[None, :].astype(np.int16) - np.arange(1, 26)[:, None]) % 26)
    return float(s.max()), _lme10(s)


@lru_cache(maxsize=1)
def _affine_keys():
    return [(a, b) for a in UNITS if a != 1 for b in range(26)]


def attack_affine(ct):
    keys = _affine_keys()
    ainv = np.array([INV[a] for a, _ in keys])[:, None]
    b = np.array([b for _, b in keys])[:, None]
    s = _score((ainv * (ct[None, :].astype(np.int64) - b)) % 26)
    return float(s.max()), _lme10(s)


@lru_cache(maxsize=None)
def _columnar_inverse_perms(n: int) -> np.ndarray:
    rows = []
    for w in range(3, 9):
        for order in itertools.permutations(range(w)):
            rows.append(np.argsort(_columnar_perm(n, np.array(order))))
    return np.array(rows, dtype=np.int16)


def attack_columnar(ct):
    inv = _columnar_inverse_perms(len(ct))
    s = np.concatenate([_score(ct[inv[i:i + 8192]]) for i in range(0, len(inv), 8192)])
    return float(s.max()), _lme10(s)


# ---------------------------------------------------------------------------
# Vigenere
# ---------------------------------------------------------------------------

def _vig_decode_batch(ct, keys):                      # keys: (B, p)
    p = keys.shape[1]
    ks = np.tile(keys, (1, len(ct) // p + 1))[:, : len(ct)]
    return (ct[None, :].astype(np.int16) - ks) % 26


def _chi2_shift(col):
    freq = np.bincount(col, minlength=26)
    from cipherid.features import ENGLISH_UNIGRAM
    exp = ENGLISH_UNIGRAM * len(col)
    chis = [(((np.roll(freq, -s) - exp) ** 2) / exp).sum() for s in range(26)]
    return int(np.argmin(chis))


def attack_vigenere(ct, rng):
    best = -np.inf
    lmes = []
    for p in (2, 3):
        keys = np.array(list(itertools.product(range(26), repeat=p)), dtype=np.int16)
        s = np.concatenate([_score(_vig_decode_batch(ct, keys[i:i + 4096])) for i in range(0, len(keys), 4096)])
        best = max(best, float(s.max()))
        lmes.append(_lme10(s) + math.log10(26 ** p))   # sum (not mean) over keys of period p
    for p in (4, 5):
        if len(ct) < p:
            continue
        starts = [np.array([_chi2_shift(ct[j::p]) for j in range(p)], dtype=np.int16)]
        starts += [rng.integers(0, 26, size=p).astype(np.int16) for _ in range(3)]
        for key in starts:
            cur = float(_score(_vig_decode_batch(ct, key[None, :]))[0])
            for _ in range(6):
                improved = False
                for j in range(p):
                    cand = np.repeat(key[None, :], 26, axis=0)
                    cand[:, j] = np.arange(26)
                    s = _score(_vig_decode_batch(ct, cand))
                    k = int(np.argmax(s))
                    if s[k] > cur + 1e-9:
                        cur, key, improved = float(s[k]), cand[k].copy(), True
                if not improved:
                    break
            best = max(best, cur)
    # lme over the exhaustively enumerated periods only, normalised by the full key space
    lme = _lme10(np.array(lmes)) + math.log10(len(lmes)) - LOG10_KEYSPACE["vigenere"]
    return best, lme


# ---------------------------------------------------------------------------
# Substitution
# ---------------------------------------------------------------------------

_SWAPS = np.array(list(itertools.combinations(range(26), 2)))


def _steepest_ascent(ct, dkey):
    cur = float(_score(dkey[ct]))
    r = np.arange(len(_SWAPS))
    while True:
        cand = np.repeat(dkey[None, :], len(_SWAPS), axis=0)
        cand[r, _SWAPS[:, 0]], cand[r, _SWAPS[:, 1]] = dkey[_SWAPS[:, 1]], dkey[_SWAPS[:, 0]]
        s = _score(cand[:, ct])
        k = int(np.argmax(s))
        if s[k] <= cur + 1e-9:
            return cur, dkey
        cur, dkey = float(s[k]), cand[k]


def attack_substitution(ct, rng, chains=32, iters=4000):
    """Vectorised simulated annealing over decryption keys, then steepest-ascent polish."""
    order = np.argsort(-np.bincount(ct, minlength=26), kind="stable")
    init = np.empty(26, dtype=np.int16)
    init[order] = ENGLISH_FREQ_ORDER          # most frequent ct letter -> E, ...
    B, ar = chains, np.arange(chains)
    keys = np.stack([init] + [rng.permutation(26).astype(np.int16) for _ in range(B - 1)])
    cur = _score(keys[:, ct])
    T0 = 0.1 * len(ct)
    for t in range(iters):
        T = T0 * (1.0 - t / iters) + 1e-3
        i, j = rng.integers(0, 26, size=(2, B))
        cand = keys.copy()
        cand[ar, i], cand[ar, j] = keys[ar, j], keys[ar, i]
        s = _score(cand[:, ct])
        accept = (s > cur) | (rng.random(B) < np.exp(np.minimum(s - cur, 0) / T))
        keys[accept], cur[accept] = cand[accept], s[accept]
    best = -np.inf
    for k in np.argsort(-cur)[:4]:
        best = max(best, _steepest_ascent(ct, keys[k].copy())[0])
    return best


# ---------------------------------------------------------------------------
# Playfair
# ---------------------------------------------------------------------------

def playfair_possible(ct) -> bool:
    return len(ct) % 2 == 0 and J not in ct and not np.any(ct[0::2] == ct[1::2])


_PF_SWAPS = np.array(list(itertools.combinations(range(25), 2)))


def _pf_decode_batch(ct, grids):                    # grids: (B, 25)
    B = grids.shape[0]
    pos = np.zeros((B, 26), dtype=np.int16)
    pos[np.arange(B)[:, None], grids] = np.arange(25)
    pa, pb = pos[:, ct[0::2]], pos[:, ct[1::2]]
    ra, ca, rb, cb = pa // 5, pa % 5, pb // 5, pb % 5
    sr, sc = ra == rb, ca == cb
    na = np.where(sc, (ra - 1) % 5, ra) * 5 + np.where(sr, (ca - 1) % 5, np.where(sc, ca, cb))
    nb = np.where(sc, (rb - 1) % 5, rb) * 5 + np.where(sr, (cb - 1) % 5, np.where(sc, cb, ca))
    out = np.empty((B, len(ct)), dtype=np.int16)
    out[:, 0::2] = np.take_along_axis(grids, na, axis=1)
    out[:, 1::2] = np.take_along_axis(grids, nb, axis=1)
    return out


def attack_playfair(ct, rng, chains=16, iters=12000):
    """Simulated annealing over 5x5 grids, `chains` independent chains vectorised together.

    Moves: swap two cells (90%), swap two rows (5%), swap two columns (5%).
    Temperature (log10 units) decreases linearly from 0.1 * len(ct) to ~0.
    """
    if not playfair_possible(ct):
        return -np.inf
    B = chains
    ar = np.arange(B)
    grids = np.stack([rng.permutation(PF_ALPHA) for _ in range(B)]).astype(np.int16)
    cur = _score(_pf_decode_batch(ct, grids))
    best = float(cur.max())
    T0 = 0.1 * len(ct)
    cells = np.arange(25).reshape(5, 5)
    for t in range(iters):
        T = T0 * (1.0 - t / iters) + 1e-3
        cand = grids.copy()
        move = rng.random()
        if move < 0.9:
            i, j = rng.integers(0, 25, size=(2, B))
            cand[ar, i], cand[ar, j] = grids[ar, j], grids[ar, i]
        else:
            a, b = rng.choice(5, size=2, replace=False)
            lines = cells if move < 0.95 else cells.T          # rows or columns
            cand[:, lines[a]], cand[:, lines[b]] = grids[:, lines[b]], grids[:, lines[a]]
        s = _score(_pf_decode_batch(ct, cand))
        accept = (s > cur) | (rng.random(B) < np.exp(np.minimum(s - cur, 0) / T))
        grids[accept], cur[accept] = cand[accept], s[accept]
        best = max(best, float(cur.max()))
    return best


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def analyse(args) -> dict:
    idx, ciphertext, seed = args
    rng = np.random.default_rng(seed)
    ct = to_codes(ciphertext)
    out = {"row": idx}
    out["max_caesar"], out["lme_caesar"] = attack_caesar(ct)
    out["max_affine"], out["lme_affine"] = attack_affine(ct)
    out["max_vigenere"], out["lme_vigenere"] = attack_vigenere(ct, rng)
    out["max_columnar"], out["lme_columnar"] = attack_columnar(ct)
    out["max_substitution"] = attack_substitution(ct, rng)
    out["max_playfair"] = attack_playfair(ct, rng, iters=12000 if len(ct) < 60 else 25000)
    return out


def run(split: str, per: int, workers: int) -> Path:
    df = pd.read_csv(ROOT / "data" / f"{split}.csv.gz")
    df = df[df.seed_index < per].reset_index(drop=True)
    jobs = [(i, ct, 10_000 + i) for i, ct in enumerate(df.ciphertext)]
    with Pool(workers) as pool:
        rows = []
        for k, r in enumerate(pool.imap_unordered(analyse, jobs, chunksize=8)):
            rows.append(r)
            if k % 500 == 0:
                print(f"  {k}/{len(jobs)}", flush=True)
    res = pd.DataFrame(rows).sort_values("row").drop(columns="row").reset_index(drop=True)
    out = pd.concat([df, res], axis=1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"reference_{split}.csv.gz"
    out.to_csv(path, index=False)
    print(f"saved {len(out)} rows -> {path}")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--per", type=int, default=200, help="samples per (family, length)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    run(a.split, a.per, a.workers)


if __name__ == "__main__":
    main()
