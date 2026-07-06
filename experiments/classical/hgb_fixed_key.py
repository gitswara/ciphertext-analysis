"""
experiments/classical/hgb_fixed_key.py

HGB low-data experiment on fixed-key dataset.

Runs two sweeps:

Sweep 1 — Top-k features, low data (matches Q5 comparison):
    Features: 8, 10, 12 (top-k by ablation importance)
    Samples:  60, 100, 200 per class
    Purpose:  direct comparison with q5_fixed_key.py

Sweep 2 — All 33 features, low data (extrapolation baseline):
    Features: all 33
    Samples:  60, 100, 200 per class
    Purpose:  shows what HGB achieves with full feature set at low data.
              Used to argue: if Q5 beats HGB-topk at low n, and
              HGB-33 >> HGB-topk, then Q5 with more qubits (IBM Eagle)
              would plausibly beat HGB-33 at low n.

Results saved to: results/hgb_fixed_key_results.csv

Usage
-----
    python experiments/classical/hgb_fixed_key.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ROOT = Path(__file__).resolve().parents[2]

from experiments.data.generate_fixed_key_dataset import TOP_FEATURES
from core.features.extractor import FEATURE_NAMES


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(
    dataset_path: Path,
    feature_names: list[str],
    n_train: int,
    n_test: int = 300,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, LabelEncoder]:
    df  = pd.read_csv(dataset_path)
    rng = np.random.default_rng(seed)

    train_frames, test_frames = [], []
    for label, grp in df.groupby("label"):
        grp = grp.sample(frac=1, random_state=seed)
        if len(grp) < n_train + n_test:
            raise ValueError(
                f"Label {label}: need {n_train + n_test}, have {len(grp)}. "
                "Re-run generate_fixed_key_dataset.py with larger --n-per-class."
            )
        train_frames.append(grp.iloc[:n_train])
        test_frames.append(grp.iloc[n_train: n_train + n_test])

    train_df = pd.concat(train_frames).sample(frac=1, random_state=seed)
    test_df  = pd.concat(test_frames).sample(frac=1, random_state=seed)

    X_train = train_df[feature_names].values.astype(np.float64)
    X_test  = test_df[feature_names].values.astype(np.float64)

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    le      = LabelEncoder()
    y_train = le.fit_transform(train_df["label"].values)
    y_test  = le.transform(test_df["label"].values)

    return X_train, X_test, y_train, y_test, le


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    dataset_path = ROOT / "data" / "fixed_key_dataset.csv"
    if not dataset_path.exists():
        print(f"ERROR: {dataset_path} not found.")
        print("Run: python experiments/data/generate_fixed_key_dataset.py")
        sys.exit(1)

    with open(ROOT / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    seed = cfg["classical"]["random_seed"]

    sample_sizes  = [60, 100, 200]
    feature_sizes = [8, 10, 12]
    n_test        = 300

    results = []

    # ---- Sweep 1: Top-k features (matches Q5) ----------------------------
    print("=" * 60)
    print("Sweep 1 — Top-k features (Q5 comparison)")
    print("=" * 60)
    print(f"  {'n_features':>12}  {'n_per_class':>12}  {'n_total':>8}  {'accuracy':>10}")
    print("  " + "-" * 50)

    for n_feats in feature_sizes:
        feature_names = TOP_FEATURES[n_feats]
        for n in sample_sizes:
            X_tr, X_te, y_tr, y_te, le = load_data(
                dataset_path, feature_names, n_train=n, n_test=n_test, seed=seed
            )
            clf = HistGradientBoostingClassifier(random_state=seed)
            clf.fit(X_tr, y_tr)
            acc = accuracy_score(y_te, clf.predict(X_te))

            print(f"  {n_feats:>12}  {n:>12}  {n*3:>8}  {acc:>10.4f}")
            results.append({
                "model":        "HGB",
                "sweep":        "top_k_features",
                "n_features":   n_feats,
                "n_per_class":  n,
                "n_total":      n * 3,
                "accuracy":     acc,
                "feature_set":  f"top_{n_feats}_ablation",
            })

    # ---- Sweep 2: All 33 features (extrapolation baseline) ----------------
    print("\n" + "=" * 60)
    print("Sweep 2 — All 33 features (extrapolation baseline)")
    print("=" * 60)
    print(f"  {'n_features':>12}  {'n_per_class':>12}  {'n_total':>8}  {'accuracy':>10}")
    print("  " + "-" * 50)

    all_features = cfg["features"]["names"]
    for n in sample_sizes:
        X_tr, X_te, y_tr, y_te, le = load_data(
            dataset_path, all_features, n_train=n, n_test=n_test, seed=seed
        )
        clf = HistGradientBoostingClassifier(random_state=seed)
        clf.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, clf.predict(X_te))

        print(f"  {len(all_features):>12}  {n:>12}  {n*3:>8}  {acc:>10.4f}")
        results.append({
            "model":        "HGB",
            "sweep":        "all_features",
            "n_features":   len(all_features),
            "n_per_class":  n,
            "n_total":      n * 3,
            "accuracy":     acc,
            "feature_set":  "all_33",
        })

    # Save
    out = ROOT / cfg["paths"]["results_dir"] / "hgb_fixed_key_results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(out, index=False)
    print(f"\nSaved → {out}")

    print("\n" + "=" * 60)
    print("Extrapolation argument:")
    print("=" * 60)
    df = pd.DataFrame(results)
    topk = df[df["sweep"] == "top_k_features"].groupby("n_per_class")["accuracy"].mean()
    allf = df[df["sweep"] == "all_features"].set_index("n_per_class")["accuracy"]
    for n in sample_sizes:
        gap = allf[n] - topk[n]
        print(f"  n={n:>3}: HGB-top8={topk[n]:.4f}  "
              f"HGB-33feat={allf[n]:.4f}  "
              f"gap={gap:+.4f}")
    print(f"\n  If Q5 beats HGB-top8 at low n,")
    print(f"  and HGB-33 >> HGB-top8,")
    print(f"  then Q5 with 33 qubits (IBM Eagle) would plausibly")
    print(f"  beat HGB-33 at low n — Q5 result is a lower bound.")


if __name__ == "__main__":
    main()