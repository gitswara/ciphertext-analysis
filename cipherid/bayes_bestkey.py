"""
Exact world: does best-key scoring (what practical tools do) match the full
Bayesian sum over keys?

For each family f compares two decision rules on the same ciphertexts:
    bayes     argmax_f  log sum_k P(k|f) P_LM(D_k c)                (optimal)
    best_key  argmax_f  max_k log P_LM(D_k c) + log P(k*|f)        (MAP key, key-space penalty)

Usage:
    python -m cipherid.bayes_bestkey --per 300
"""

from __future__ import annotations

import argparse
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from cipherid.bayes import (_AB, _AINV, _AFF, EXACT_FAMILIES, _columnar_inv, _poly_keys, loglik)
from cipherid.ciphers import to_codes

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def log_best_key(ct: np.ndarray) -> dict[str, float]:
    """max over keys of log10 [P(k|f) P_LM(D_k c)] for every exact family."""
    c = ct.astype(np.int64)[None, :]
    L = ct.shape[0]
    out = {"caesar": float(loglik((c - np.arange(1, 26)[:, None]) % 26).max()) - math.log10(25),
           "affine": float(loglik((_AINV * (c - _AB)) % 26).max()) - math.log10(len(_AFF))}
    for fam, sign in [("vigenere", 1), ("beaufort", -1)]:
        best = -np.inf
        for p in (2, 3):
            keys = _poly_keys(p).astype(np.int64)
            ks = np.tile(keys, (1, L // p + 1))[:, :L]
            dec = (c - ks) % 26 if sign == 1 else (ks - c) % 26
            best = max(best, float(loglik(dec).max()) - math.log10(len(keys)) - math.log10(2))
        out[fam] = best
    out["columnar"] = max(float(loglik(ct[inv]).max()) - math.log10(len(inv)) - math.log10(6)
                          for inv in _columnar_inv(L).values())
    out["random"] = -L * math.log10(26)
    return out


def _job(s: str):
    return log_best_key(to_codes(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    test = pd.read_csv(RES / "bayes_exact_test.csv.gz")
    test = test[test.seed_index < a.per].reset_index(drop=True)
    with Pool(a.workers) as pool:
        bk = pd.DataFrame(pool.map(_job, test.ciphertext.tolist(), chunksize=16))
    test["bestkey_pred"] = np.array(EXACT_FAMILIES)[bk[EXACT_FAMILIES].values.argmax(1)]
    g = test.assign(bayes_ok=test["map"] == test.family, best_ok=test.bestkey_pred == test.family).groupby("length")
    res = pd.DataFrame({"bayes_acc": g.bayes_ok.mean(), "bestkey_acc": g.best_ok.mean()})
    res.to_csv(RES / "exact_bestkey_vs_bayes.csv")
    print(res.round(4).to_string())


if __name__ == "__main__":
    main()
