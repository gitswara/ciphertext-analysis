"""
Low-data comparison: Z26 quantum kernel vs controls on identical inputs, plus
statistical-feature baselines. Also computes kernel diagnostics.

For each length L:
    pool     first POOL_PER per class from train (seeds draw n_per_class from it)
    val      VAL_PER per class from val   (hyperparameter selection, equal grids)
    test     TEST_PER per class from test (book-disjoint plaintexts)

Models (SVM with precomputed kernel unless noted):
    q_ent        Z26 circuit, entangled
    q_noent      same circuit without two-qubit gates (product state)
    vonmises     cyclic RBF on the same windows, gamma tuned
    feat_logreg  logistic regression on 36 statistical features
    feat_hgb     gradient boosting on 36 statistical features
    feat_svm     RBF-SVM on standardised statistical features

Usage:
    python -m cipherid.quantum_exp
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from cipherid.ciphers import CLOSED_SET
from cipherid.quantum import (geometric_difference, offdiag_variance, quantum_kernel,
                              von_mises_kernel, windows_for, circuit_states)
from cipherid.train_ml import load_features

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
N_QUBITS = 8
LENGTHS = {24: 12, 60: 16}             # L -> windows per ciphertext
POOL_PER, VAL_PER, TEST_PER = 400, 30, 100
N_PER_CLASS = [10, 25, 50, 100, 200]
SEEDS = range(5)
C_GRID = [0.1, 1, 10, 100]
GAMMAS = [0.1, 0.3, 1.0, 3.0]


def _subset(df, X, L, per):
    idx = df.index[(df.length == L) & (df.seed_index < per)]
    return df.loc[idx].reset_index(drop=True), X[idx]


def _svm_select(Ktr, ytr, Kval, yval):
    best = (-1, None)
    for C in C_GRID:
        acc = (SVC(kernel="precomputed", C=C).fit(Ktr, ytr).predict(Kval) == yval).mean()
        if acc > best[0]:
            best = (acc, C)
    return best[1]


def run_length(L: int, m: int) -> tuple[list[dict], dict]:
    tr, Xtr = load_features("train")
    va, Xva = load_features("val")
    te, Xte = load_features("test")
    pool, Xp = _subset(tr, Xtr, L, POOL_PER)
    val, Xv = _subset(va, Xva, L, VAL_PER)
    test, Xt = _subset(te, Xte, L, TEST_PER)
    allct = pd.concat([pool.ciphertext, val.ciphertext, test.ciphertext]).tolist()
    W = windows_for(allct, N_QUBITS, m)
    ip = np.arange(len(pool))
    iv = len(pool) + np.arange(len(val))
    it = len(pool) + len(val) + np.arange(len(test))

    kernels = {}
    t = time.time()
    kernels["q_ent"] = quantum_kernel(W, W, entangle=True)
    kernels["q_noent"] = quantum_kernel(W, W, entangle=False)
    for g in GAMMAS:
        kernels[f"vonmises_g{g}"] = von_mises_kernel(W, W, gamma=g)
    print(f"L={L}: kernels on {len(W)} ciphertexts x {m} windows in {time.time() - t:.0f}s")

    y_pool, y_val, y_test = pool.family.values, val.family.values, test.family.values
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for n in N_PER_CLASS:
            sel = np.concatenate([rng.choice(np.where(y_pool == c)[0], n, replace=False) for c in CLOSED_SET])
            ytr = y_pool[sel]
            tri = ip[sel]

            def kern_eval(name, K):
                C = _svm_select(K[np.ix_(tri, tri)], ytr, K[np.ix_(iv, tri)], y_val)
                clf = SVC(kernel="precomputed", C=C).fit(K[np.ix_(tri, tri)], ytr)
                return (clf.predict(K[np.ix_(it, tri)]) == y_test).mean()

            res = {"q_ent": kern_eval("q_ent", kernels["q_ent"]),
                   "q_noent": kern_eval("q_noent", kernels["q_noent"])}
            # von Mises: pick gamma (and C) on val
            best_g = max(GAMMAS, key=lambda g: (SVC(kernel="precomputed", C=1).fit(
                kernels[f"vonmises_g{g}"][np.ix_(tri, tri)], ytr).predict(
                kernels[f"vonmises_g{g}"][np.ix_(iv, tri)]) == y_val).mean())
            res["vonmises"] = kern_eval("vonmises", kernels[f"vonmises_g{best_g}"])

            sc = StandardScaler().fit(Xp[sel])
            Xs, Xvs, Xts = sc.transform(Xp[sel]), sc.transform(Xv), sc.transform(Xt)
            res["feat_logreg"] = (LogisticRegression(max_iter=3000).fit(Xs, ytr).predict(Xts) == y_test).mean()
            res["feat_hgb"] = (HistGradientBoostingClassifier(random_state=seed).fit(Xp[sel], ytr)
                               .predict(Xt) == y_test).mean()
            bestC = max(C_GRID, key=lambda C: (SVC(C=C).fit(Xs, ytr).predict(Xvs) == y_val).mean())
            res["feat_svm"] = (SVC(C=bestC).fit(Xs, ytr).predict(Xts) == y_test).mean()
            for model, acc in res.items():
                rows.append({"length": L, "n_per_class": n, "seed": seed, "model": model, "acc": acc})
        print(f"  seed {seed} done")

    # ---- diagnostics on the test block ----
    Kt = {k: v[np.ix_(it, it)] for k, v in kernels.items()}
    diag = {"length": L}
    for g in GAMMAS:
        diag[f"g_vonmises{g}_vs_qent"] = geometric_difference(Kt[f"vonmises_g{g}"], Kt["q_ent"])
    diag["g_qnoent_vs_qent"] = geometric_difference(Kt["q_noent"], Kt["q_ent"])
    diag["sqrtN"] = float(np.sqrt(len(it)))
    for k, v in Kt.items():
        diag[f"var_{k}"] = offdiag_variance(v)
    return rows, diag


def concentration_curve(L: int = 60, n_windows: int = 600) -> pd.DataFrame:
    """Off-diagonal variance of the window-level kernel vs qubit count, on real windows."""
    te, _ = load_features("test")
    cts = te[(te.length == L) & (te.seed_index < 100)].ciphertext.tolist()
    rows = []
    for n in [2, 4, 6, 8, 10, 12]:
        W = windows_for(cts, n, 1).reshape(-1, n)[:n_windows]
        for ent in [True, False]:
            S = circuit_states(W, entangle=ent)
            K = np.abs(S @ S.conj().T) ** 2
            rows.append({"n_qubits": n, "entangle": ent, "offdiag_var": offdiag_variance(K),
                         "offdiag_mean": float(K[np.triu_indices(len(K), 1)].mean())})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows, diags = [], []
    for L, m in LENGTHS.items():
        rows, diag = run_length(L, m)
        all_rows += rows
        diags.append(diag)
        pd.DataFrame(all_rows).to_csv(OUT / "quantum_lowdata.csv", index=False)
    pd.DataFrame(diags).to_csv(OUT / "quantum_diagnostics.csv", index=False)
    conc = concentration_curve()
    conc.to_csv(OUT / "quantum_concentration.csv", index=False)

    df = pd.DataFrame(all_rows)
    summary = df.groupby(["length", "n_per_class", "model"]).acc.agg(["mean", "std"]).unstack("model")
    print(summary["mean"].round(3).to_string())
    print(pd.DataFrame(diags).round(3).T.to_string())
    print(conc.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
