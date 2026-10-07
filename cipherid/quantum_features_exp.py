"""
Second quantum experiment: the same circuit on GOOD inputs.

Input: 8 principal components of the standardised statistical features,
scaled by a bandwidth b (angles = b * z). Compares, on identical inputs and with
identical tuning grids (chosen on validation data):
    qfeat_ent    circuit with entanglement
    qfeat_noent  circuit without two-qubit gates
    rbf          classical RBF-SVM on the same 8 components
    feat_hgb     gradient boosting on all 36 features (reference)

Usage:
    python -m cipherid.quantum_features_exp
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from cipherid.ciphers import CLOSED_SET
from cipherid.quantum import geometric_difference, offdiag_variance, states_from_phases
from cipherid.quantum_exp import C_GRID, N_PER_CLASS, POOL_PER, SEEDS, TEST_PER, VAL_PER, _subset
from cipherid.train_ml import load_features

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
BANDWIDTHS = [0.1, 0.25, 0.5, 1.0]
GAMMAS = [0.01, 0.03, 0.1, 0.3, 1.0]
N_COMP = 8


def qkernel(Za, Zb, b, entangle):
    Sa = states_from_phases(b * Za, entangle=entangle)
    Sb = states_from_phases(b * Zb, entangle=entangle)
    return np.abs(Sa @ Sb.conj().T) ** 2


def rbf(Za, Zb, g):
    d = (Za ** 2).sum(1)[:, None] + (Zb ** 2).sum(1)[None, :] - 2 * Za @ Zb.T
    return np.exp(-g * d)


def _fit_eval(Ktr, ytr, Kval, yval, Kte, yte):
    best_C = max(C_GRID, key=lambda C: (SVC(kernel="precomputed", C=C).fit(Ktr, ytr).predict(Kval) == yval).mean())
    val_acc = (SVC(kernel="precomputed", C=best_C).fit(Ktr, ytr).predict(Kval) == yval).mean()
    te_acc = (SVC(kernel="precomputed", C=best_C).fit(Ktr, ytr).predict(Kte) == yte).mean()
    return val_acc, te_acc


def main():
    tr, Xtr = load_features("train")
    va, Xva = load_features("val")
    te, Xte = load_features("test")
    rows, diags = [], []
    for L in (24, 60):
        pool, Xp = _subset(tr, Xtr, L, POOL_PER)
        val, Xv = _subset(va, Xva, L, VAL_PER)
        test, Xt = _subset(te, Xte, L, TEST_PER)
        yp, yv, yt = pool.family.values, val.family.values, test.family.values
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            for n in N_PER_CLASS:
                sel = np.concatenate([rng.choice(np.where(yp == c)[0], n, replace=False) for c in CLOSED_SET])
                sc = StandardScaler().fit(Xp[sel])
                pca = PCA(N_COMP, random_state=seed).fit(sc.transform(Xp[sel]))
                Z = lambda X: pca.transform(sc.transform(X)) / np.sqrt(pca.explained_variance_[0])
                Ztr, Zv, Zt = Z(Xp[sel]), Z(Xv), Z(Xt)
                ytr = yp[sel]
                res = {}
                for name, ent in [("qfeat_ent", True), ("qfeat_noent", False)]:
                    best = max(((*_fit_eval(qkernel(Ztr, Ztr, b, ent), ytr, qkernel(Zv, Ztr, b, ent), yv,
                                            qkernel(Zt, Ztr, b, ent), yt), b) for b in BANDWIDTHS),
                               key=lambda t: t[0])
                    res[name] = best[1]
                best = max(((*_fit_eval(rbf(Ztr, Ztr, g), ytr, rbf(Zv, Ztr, g), yv, rbf(Zt, Ztr, g), yt), g)
                            for g in GAMMAS), key=lambda t: t[0])
                res["rbf"] = best[1]
                res["feat_hgb"] = (HistGradientBoostingClassifier(random_state=seed).fit(Xp[sel], ytr)
                                   .predict(Xt) == yt).mean()
                for k, v in res.items():
                    rows.append({"length": L, "n_per_class": n, "seed": seed, "model": k, "acc": v})
                if seed == 0 and n == 200:                         # diagnostics on the test block
                    for b in BANDWIDTHS:
                        Kq = qkernel(Zt, Zt, b, True)
                        diags.append({"length": L, "bandwidth": b, "offdiag_var": offdiag_variance(Kq),
                                      **{f"g_rbf{g}_vs_q": geometric_difference(rbf(Zt, Zt, g), Kq) for g in GAMMAS},
                                      "sqrtN": float(np.sqrt(len(Zt)))})
        print(f"L={L} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "quantum_features_lowdata.csv", index=False)
    pd.DataFrame(diags).to_csv(OUT / "quantum_features_diagnostics.csv", index=False)
    print(df.groupby(["length", "n_per_class", "model"]).acc.mean().unstack().round(3).to_string())
    print(pd.DataFrame(diags).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
