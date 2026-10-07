"""
Classical ML on statistical features: one model trained on all lengths,
evaluated per length. Saves per-sample predicted probabilities for later
calibration / abstention / open-set analysis.

Usage:
    python -m cipherid.train_ml
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cipherid.ciphers import CLOSED_SET
from cipherid.features import extract_many, feature_names

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results"
FEAT_CACHE = DATA / "features"


def load_features(split: str, workers: int = 4) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(DATA / f"{split}.csv.gz")
    cache = FEAT_CACHE / f"{split}.npy"
    if cache.exists():
        X = np.load(cache)
    else:
        FEAT_CACHE.mkdir(parents=True, exist_ok=True)
        X = extract_many(df.ciphertext, workers=workers)
        np.save(cache, X)
    return df, X


MODELS = {
    "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)),
    "hgb": lambda: HistGradientBoostingClassifier(max_iter=500, learning_rate=0.1, early_stopping=True,
                                                  validation_fraction=0.1, random_state=0),
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tr, Xtr = load_features("train")
    splits = {s: load_features(s) for s in ["val", "test", "test_open"]}
    print("features:", Xtr.shape, len(feature_names()))
    rows = []
    for name, make in MODELS.items():
        t = time.time()
        model = make().fit(Xtr, tr.family)
        assert list(model.classes_) == sorted(CLOSED_SET)
        print(f"{name}: trained in {time.time() - t:.0f}s")
        for split, (df, X) in splits.items():
            P = model.predict_proba(X)
            probs = pd.DataFrame(P, columns=[f"p_{c}" for c in model.classes_])
            out = pd.concat([df[["family", "length", "seed_index"]].reset_index(drop=True), probs], axis=1)
            out.to_csv(OUT / f"probs_{name}_{split}.csv.gz", index=False)
            if split == "test":
                pred = np.array(model.classes_)[P.argmax(1)]
                acc = pd.Series(pred == df.family.values).groupby(df.length.values).mean()
                rows.append({"model": name, **{f"L{L}": a for L, a in acc.items()}, "overall": float(acc.mean())})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "ml_accuracy_by_length.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
