"""
Exact-world analysis: ML and quantum kernels measured against the Bayes limit,
plus pairwise identification distances.

Inputs:  data/exact_{train,test}.csv.gz, results/bayes_exact_test.csv.gz
Outputs: results/exact_*.csv

Usage:
    python -m cipherid.bayes_analysis
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from cipherid.bayes import EXACT_FAMILIES, LN10
from cipherid.features import extract_many
from cipherid.quantum import quantum_kernel, von_mises_kernel, windows_for

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RES = ROOT / "results"


def _features(name: str, df: pd.DataFrame) -> np.ndarray:
    path = DATA / "features" / f"{name}.npy"
    if path.exists():
        return np.load(path)
    X = extract_many(df.ciphertext, workers=4)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, X)
    return X


def ml_vs_bayes(train, Xtr, test, Xte) -> pd.DataFrame:
    models = {
        "hgb": HistGradientBoostingClassifier(max_iter=500, early_stopping=True, random_state=0),
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
    }
    out = pd.DataFrame({"length": test.length, "family": test.family,
                        "bayes_correct": test["map"] == test.family, "bayes_err": test.bayes_err})
    for name, m in models.items():
        m.fit(Xtr, train.family)
        out[f"{name}_correct"] = m.predict(Xte) == test.family.values
    g = out.groupby("length")
    res = pd.DataFrame({
        "bayes_acc": 1 - g.bayes_err.mean(),           # expected accuracy of the Bayes classifier
        "bayes_map_acc": g.bayes_correct.mean(),        # observed accuracy of the MAP decision
        "hgb_acc": g.hgb_correct.mean(),
        "logreg_acc": g.logreg_correct.mean(),
    })
    res["hgb_pct_of_optimal"] = res.hgb_acc / res.bayes_acc
    res["logreg_pct_of_optimal"] = res.logreg_acc / res.bayes_acc
    per_fam = out.groupby(["length", "family"]).bayes_err.mean().unstack()
    per_fam.to_csv(RES / "exact_bayes_err_by_family.csv")
    return res


def pairwise_distances(test: pd.DataFrame, eps=(0.05, 0.01)) -> pd.DataFrame:
    """Binary Bayes error for each family pair vs length, decay rate, and identification distance."""
    lm = {f: test[f"log10_{f}"].values * LN10 for f in EXACT_FAMILIES}
    rows = []
    for a, b in itertools.combinations(EXACT_FAMILIES, 2):
        m = test.family.isin([a, b]).values
        d = lm[a][m] - lm[b][m]
        p_min = 1.0 / (1.0 + np.exp(np.abs(d)))           # min posterior under equal priors
        err = pd.Series(p_min).groupby(test.length.values[m]).mean()
        Ls, es = err.index.values.astype(float), np.clip(err.values, 1e-12, None)
        fit = es > 1e-6
        rate = -np.polyfit(Ls[fit], np.log(es[fit]), 1)[0] if fit.sum() >= 2 else np.nan
        row = {"pair": f"{a}-{b}", "a": a, "b": b, "decay_rate_per_letter": rate}
        for L, e in zip(Ls, es):
            row[f"err_L{int(L)}"] = e
        for e_t in eps:
            below = np.where(es <= e_t)[0]
            if len(below) == 0:
                row[f"id_distance_{e_t}"] = np.nan
            elif below[0] == 0:
                row[f"id_distance_{e_t}"] = Ls[0]
            else:                                         # log-linear interpolation
                i = below[0]
                x0, x1, y0, y1 = Ls[i - 1], Ls[i], np.log(es[i - 1]), np.log(es[i])
                row[f"id_distance_{e_t}"] = x0 + (np.log(e_t) - y0) * (x1 - x0) / (y1 - y0)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("id_distance_0.01", ascending=False)


def overall_distance(acc: pd.DataFrame, eps=(0.05, 0.01)) -> dict:
    err = 1 - acc.bayes_acc
    Ls = err.index.values.astype(float)
    out = {}
    for e_t in eps:
        i = int(np.argmax(err.values <= e_t))
        x0, x1 = Ls[i - 1], Ls[i]
        y0, y1 = np.log(err.values[i - 1]), np.log(err.values[i])
        out[f"id_distance_{e_t}"] = float(x0 + (np.log(e_t) - y0) * (x1 - x0) / (y1 - y0))
    return out


def quantum_vs_bayes(train, Xtr, test, Xte, lengths=(12, 16), n_per=(10, 25, 50, 100, 200),
                     test_per=100, seeds=range(3)) -> pd.DataFrame:
    rows = []
    for L in lengths:
        m = {12: 4, 16: 8}[L]
        trL = train[train.length == L].reset_index(drop=True)
        Xtr_L = Xtr[(train.length == L).values]
        sel_te = (test.length == L) & (test.seed_index < test_per)
        teL = test[sel_te].reset_index(drop=True)
        Xte_L = Xte[sel_te.values]
        Wtr = windows_for(trL.ciphertext.tolist(), 8, m)
        Wte = windows_for(teL.ciphertext.tolist(), 8, m)
        bayes_acc = float(1 - teL.bayes_err.mean())
        for seed in seeds:
            rng = np.random.default_rng(seed)
            for n in n_per:
                idx = np.concatenate([rng.choice(np.where(trL.family == f)[0], n, replace=False)
                                      for f in EXACT_FAMILIES])
                y = trL.family.values[idx]
                W = Wtr[idx]
                res = {}
                for name, kfn in [("q_ent", lambda A, B: quantum_kernel(A, B, entangle=True)),
                                  ("q_noent", lambda A, B: quantum_kernel(A, B, entangle=False)),
                                  ("vonmises", lambda A, B: von_mises_kernel(A, B, gamma=1.0))]:
                    Ktr, Kte = kfn(W, W), kfn(Wte, W)
                    res[name] = max((SVC(kernel="precomputed", C=C).fit(Ktr, y).predict(Kte) == teL.family).mean()
                                    for C in [1, 10, 100])      # oracle C: an upper bound for every kernel
                res["feat_hgb"] = (HistGradientBoostingClassifier(random_state=seed).fit(Xtr_L[idx], y)
                                   .predict(Xte_L) == teL.family).mean()
                for k, v in res.items():
                    rows.append({"length": L, "n_per_class": n, "seed": seed, "model": k,
                                 "acc": v, "bayes_acc": bayes_acc, "pct_of_optimal": v / bayes_acc})
            print(f"  exact quantum L={L} seed={seed} done", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    train = pd.read_csv(DATA / "exact_train.csv.gz")
    test = pd.read_csv(RES / "bayes_exact_test.csv.gz")
    Xtr = _features("exact_train", train)
    Xte = _features("exact_test", test)

    acc = ml_vs_bayes(train, Xtr, test, Xte)
    acc.to_csv(RES / "exact_ml_vs_bayes.csv")
    print(acc.round(4).to_string())

    pairs = pairwise_distances(test)
    pairs.to_csv(RES / "exact_pairwise.csv", index=False)
    print(pairs[["pair", "decay_rate_per_letter", "id_distance_0.05", "id_distance_0.01"]].round(2).to_string(index=False))

    od = overall_distance(acc)
    pd.Series(od).to_csv(RES / "exact_id_distance.csv")
    print(od)

    q = quantum_vs_bayes(train, Xtr, test, Xte)
    q.to_csv(RES / "exact_quantum.csv", index=False)
    print(q.groupby(["length", "n_per_class", "model"]).pct_of_optimal.mean().unstack().round(3).to_string())


if __name__ == "__main__":
    main()
