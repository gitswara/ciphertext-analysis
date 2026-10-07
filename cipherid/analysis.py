"""
Analysis of reference attacks, ML models, calibration, abstention and open-set.

Inputs (produced earlier):
    results/reference_{val,test,test_open}.csv.gz   (cipherid.reference)
    results/probs_hgb_{val,test,test_open}.csv.gz   (cipherid.train_ml)
    data/features/*.npy                              (cipherid.train_ml)

Outputs: results/analysis_*.csv

Usage:
    python -m cipherid.analysis
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cipherid.reference import FAMILIES, LOG10_KEYSPACE
from cipherid.train_ml import load_features

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
KEY = ["family", "length", "seed_index"]
CLASSES = sorted(FAMILIES)
NEG = -1e4                                    # stands in for -inf (impossible hypothesis)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_ref(split: str) -> pd.DataFrame:
    return pd.read_csv(RES / f"reference_{split}.csv.gz")


def ref_matrix(df: pd.DataFrame) -> np.ndarray:
    """Per-character reference scores + impossibility flag + length, for the learned combiner."""
    L = df.length.values[:, None].astype(float)
    cols = []
    for f in FAMILIES:
        m = df[f"max_{f}"].replace(-np.inf, np.nan).values[:, None]
        cols.append(np.nan_to_num(m / (L - 3), nan=NEG / 100))
    for f in ["caesar", "affine", "vigenere", "columnar"]:
        cols.append(df[f"lme_{f}"].values[:, None] / (L - 3))
    cols.append(np.isinf(df["max_playfair"].values)[:, None].astype(float))
    cols.append(L)
    return np.hstack(cols)


def ref_rule_predict(df: pd.DataFrame) -> np.ndarray:
    """Parameter-free rule: argmax_f  max_f - log10 |K_f|   (MAP key with key-space penalty)."""
    S = np.stack([df[f"max_{f}"].values - LOG10_KEYSPACE[f] for f in FAMILIES], axis=1)
    return np.array(FAMILIES)[S.argmax(1)]


def merged(split: str, ml: str = "hgb") -> tuple[pd.DataFrame, np.ndarray]:
    """Reference rows joined with ML probabilities and features (same samples)."""
    ref = load_ref(split)
    probs = pd.read_csv(RES / f"probs_{ml}_{split}.csv.gz")
    df, X = load_features(split)
    df = df.assign(_i=np.arange(len(df)))
    out = ref.merge(probs, on=KEY).merge(df[KEY + ["_i"]], on=KEY)
    return out, X[out._i.values]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def ece(P: np.ndarray, y_idx: np.ndarray, bins: int = 15) -> float:
    conf, pred = P.max(1), P.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y_idx[m]).mean() - conf[m].mean())
    return float(e)


def temperature_scale(P_val, y_val_idx):
    logP = np.log(np.clip(P_val, 1e-12, 1))

    def nll(T):
        z = logP / T
        z -= z.max(1, keepdims=True)
        p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        return -np.log(np.clip(p[np.arange(len(p)), y_val_idx], 1e-12, 1)).mean()

    return minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x


def apply_T(P, T):
    z = np.log(np.clip(P, 1e-12, 1)) / T
    z -= z.max(1, keepdims=True)
    return np.exp(z) / np.exp(z).sum(1, keepdims=True)


def risk_coverage(P, y_idx, coverages=(1.0, 0.9, 0.75, 0.5, 0.25)):
    conf = P.max(1)
    correct = P.argmax(1) == y_idx
    order = np.argsort(-conf)
    out = {}
    for c in coverages:
        k = max(1, int(round(c * len(order))))
        out[f"acc@cov{c}"] = float(correct[order[:k]].mean())
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    val, Xval = merged("val")
    test, Xtest = merged("test")
    yv = val.family.values
    yt = test.family.values
    yv_idx = np.searchsorted(CLASSES, yv)
    yt_idx = np.searchsorted(CLASSES, yt)
    pcols = [f"p_{c}" for c in CLASSES]

    # ---- identification accuracy vs length ----------------------------------
    preds = {"reference_rule": ref_rule_predict(test)}
    Rv, Rt = ref_matrix(val), ref_matrix(test)
    comb = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=10)).fit(Rv, yv)
    preds["reference_combiner"] = comb.predict(Rt)
    preds["hgb_features"] = np.array(CLASSES)[test[pcols].values.argmax(1)]
    hyb = HistGradientBoostingClassifier(random_state=0).fit(np.hstack([Xval, Rv]), yv)
    preds["hybrid_features+attacks"] = hyb.predict(np.hstack([Xtest, Rt]))
    feat_small = HistGradientBoostingClassifier(random_state=0).fit(Xval, yv)
    preds["hgb_features_valsize"] = feat_small.predict(Xtest)          # same training size as hybrid

    acc = pd.DataFrame({k: pd.Series(v == yt).groupby(test.length.values).mean() for k, v in preds.items()})
    acc.index.name = "length"
    acc.to_csv(RES / "analysis_accuracy_by_length.csv")
    print("Accuracy by length\n", acc.round(3).to_string())

    # per-family recall at each length for the best model
    best = preds["hybrid_features+attacks"]
    recall = (pd.DataFrame({"length": test.length, "family": yt, "ok": best == yt})
              .groupby(["length", "family"]).ok.mean().unstack())
    recall.to_csv(RES / "analysis_recall_hybrid.csv")
    print("\nHybrid per-family recall\n", recall.round(2).to_string())

    # ---- calibration and abstention (HGB features, all-train model) ---------
    Pv, Pt = val[pcols].values, test[pcols].values
    T = temperature_scale(Pv, yv_idx)
    Pt_T = apply_T(Pt, T)
    rows = []
    for L in sorted(test.length.unique()):
        m = test.length.values == L
        rows.append({"length": L, "ece_raw": ece(Pt[m], yt_idx[m]), "ece_temp": ece(Pt_T[m], yt_idx[m]),
                     **risk_coverage(Pt_T[m], yt_idx[m])})
    cal = pd.DataFrame(rows)
    cal.to_csv(RES / "analysis_calibration.csv", index=False)
    print(f"\nTemperature T={T:.2f}\n", cal.round(3).to_string(index=False))

    # ---- open-set detection ---------------------------------------------------
    op, Xop = merged("test_open")
    Ro = ref_matrix(op)
    scores_closed = {
        "hgb_maxprob": apply_T(test[pcols].values, T).max(1),
        "hybrid_maxprob": hyb.predict_proba(np.hstack([Xtest, Rt])).max(1),
        "attack_best_fit": Rt[:, :len(FAMILIES)].max(1),         # best per-char LL over hypotheses
    }
    scores_open = {
        "hgb_maxprob": apply_T(op[pcols].values, T).max(1),
        "hybrid_maxprob": hyb.predict_proba(np.hstack([Xop, Ro])).max(1),
        "attack_best_fit": Ro[:, :len(FAMILIES)].max(1),
    }
    rows = []
    for L in sorted(test.length.unique()):
        mc = test.length.values == L
        for fam in sorted(op.family.unique()):
            mo = (op.length.values == L) & (op.family.values == fam)
            for s in scores_closed:
                y = np.r_[np.ones(mc.sum()), np.zeros(mo.sum())]          # 1 = in-distribution
                sc = np.r_[scores_closed[s][mc], scores_open[s][mo]]
                rows.append({"length": L, "ood_family": fam, "score": s, "auroc": roc_auc_score(y, sc)})
    osr = pd.DataFrame(rows)
    osr.to_csv(RES / "analysis_openset.csv", index=False)
    print("\nOpen-set AUROC (in-dist vs each held-out family)\n",
          osr.pivot_table(index=["score", "ood_family"], columns="length", values="auroc").round(2).to_string())


if __name__ == "__main__":
    main()
