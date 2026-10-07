"""
experiments/classical/ablation.py

Leave-one-out feature ablation study.

For each of the 35 features, removes it from the dataset and measures
the accuracy drop on the best classical model (C3_HGB). Features that
cause the largest drop when removed are the most important.

Also runs a group-level ablation removing entire feature groups at once
(Groups 1-10) to show which cryptanalytic signal sources matter most.

Output
------
results/ablation_results.csv   — per-feature accuracy when removed
results/ablation_groups.csv    — per-group accuracy when removed

Usage
-----
    python experiments/classical/ablation.py
    python experiments/classical/ablation.py --config config.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ROOT = Path(__file__).resolve().parents[2]

from core.features.extractor import FEATURE_NAMES


# ---------------------------------------------------------------------------
# Feature groups — mirrors extractor.py group structure
# ---------------------------------------------------------------------------

FEATURE_GROUPS: dict[str, list[str]] = {
    "G1_unigram":    ["ic", "entropy", "chi2_uniform", "max_unigram_freq"],
    "G2_decode":     ["chi2_best_caesar", "loglik_best_caesar",
                      "chi2_best_caesar_2nd", "chi2_english_direct"],
    "G3_bigram":     ["bigram_ic", "bigram_entropy",
                      "top_bigram_freq", "bigram_chi2_english"],
    "G4_periodicity":["ic_even", "ic_odd", "acf_max", "acf_argmax"],
    "G5_length":     ["length", "length_is_even"],
    "G6_vigenere":   ["ic_even_odd_delta", "best_period_ic",
                      "chi2_best_period_col"],
    "G7_twoshift":   ["loglik_2nd_best_caesar", "loglik_shift_gap",
                      "loglik_top2_mean"],
    "G8_ngram":      ["loglik_trigram", "loglik_quadgram",
                      "loglik_best_caesar_trigram"],
    "G9_playfair":   ["double_letter_digram_count", "reversed_pair_ratio",
                      "distinct_letter_count"],
    "G10_icprofile": ["ic_period_variance", "ic_period_profile_max_gap",
                      "n_repeating_trigrams", "chi2_shift_variance",
                      "chi2_shift_norm_gap"],
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(config: dict) -> tuple:
    dataset = ROOT / config["paths"]["dataset"]
    df      = pd.read_csv(dataset)

    feature_names = config["features"]["names"]
    clf_cfg       = config["classical"]

    X     = df[feature_names].values.astype(np.float64)
    y_str = df["label"].values
    le    = LabelEncoder()
    y     = le.fit_transform(y_str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=clf_cfg["test_size"],
        stratify=y,
        random_state=clf_cfg["random_seed"],
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, le, feature_names


# ---------------------------------------------------------------------------
# Model — fast HGB, no calibration for speed
# ---------------------------------------------------------------------------

def fit_and_score(
    X_train: np.ndarray,
    X_test:  np.ndarray,
    y_train: np.ndarray,
    y_test:  np.ndarray,
    seed:    int = 42,
) -> float:
    clf = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_depth=6,
        min_samples_leaf=20,
        l2_regularization=0.1,
        random_state=seed,
    )
    clf.fit(X_train, y_train)
    return accuracy_score(y_test, clf.predict(X_test))


# ---------------------------------------------------------------------------
# Ablation
# ---------------------------------------------------------------------------

def run_feature_ablation(
    X_train:       np.ndarray,
    X_test:        np.ndarray,
    y_train:       np.ndarray,
    y_test:        np.ndarray,
    feature_names: list[str],
    baseline_acc:  float,
    seed:          int = 42,
) -> pd.DataFrame:
    """Remove one feature at a time, measure accuracy drop."""
    results = []
    n_features = len(feature_names)

    print(f"\nRunning leave-one-out ablation ({n_features} features)...")
    for i, feat in enumerate(feature_names):
        # Remove column i
        cols   = [j for j in range(n_features) if j != i]
        X_tr_a = X_train[:, cols]
        X_te_a = X_test[:,  cols]

        acc  = fit_and_score(X_tr_a, X_te_a, y_train, y_test, seed)
        drop = baseline_acc - acc

        results.append({
            "feature":      feat,
            "accuracy":     round(acc, 6),
            "accuracy_drop": round(drop, 6),
            "pct_drop":     round(drop / baseline_acc * 100, 3),
        })

        print(f"  [{i+1:2d}/{n_features}] {feat:35s}  "
              f"acc={acc:.4f}  drop={drop:+.4f}", flush=True)

    df = pd.DataFrame(results).sort_values("accuracy_drop", ascending=False)
    return df


def run_group_ablation(
    X_train:       np.ndarray,
    X_test:        np.ndarray,
    y_train:       np.ndarray,
    y_test:        np.ndarray,
    feature_names: list[str],
    baseline_acc:  float,
    seed:          int = 42,
) -> pd.DataFrame:
    """Remove one entire feature group at a time, measure accuracy drop."""
    results = []
    feat_to_idx = {f: i for i, f in enumerate(feature_names)}

    print(f"\nRunning group ablation ({len(FEATURE_GROUPS)} groups)...")
    for group_name, group_feats in FEATURE_GROUPS.items():
        # Only remove features that exist in the current feature set
        remove_idx = [feat_to_idx[f] for f in group_feats if f in feat_to_idx]
        if not remove_idx:
            continue

        keep_cols = [j for j in range(len(feature_names)) if j not in remove_idx]
        X_tr_a    = X_train[:, keep_cols]
        X_te_a    = X_test[:,  keep_cols]

        acc  = fit_and_score(X_tr_a, X_te_a, y_train, y_test, seed)
        drop = baseline_acc - acc

        results.append({
            "group":         group_name,
            "n_features":    len(remove_idx),
            "accuracy":      round(acc, 6),
            "accuracy_drop": round(drop, 6),
            "pct_drop":      round(drop / baseline_acc * 100, 3),
        })

        print(f"  {group_name:20s}  ({len(remove_idx)} feats removed)  "
              f"acc={acc:.4f}  drop={drop:+.4f}")

    df = pd.DataFrame(results).sort_values("accuracy_drop", ascending=False)
    return df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(config_path: str = "config.yaml") -> None:
    cfg_path = ROOT / config_path
    with open(cfg_path) as f:
        config = yaml.safe_load(f)

    results_dir = ROOT / config["paths"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    seed = config["classical"]["random_seed"]

    print("Loading data...")
    X_train, X_test, y_train, y_test, le, feature_names = load_data(config)
    print(f"  Train: {X_train.shape}  Test: {X_test.shape}")
    print(f"  Features: {len(feature_names)}")

    # Baseline — all features
    print("\nFitting baseline model (all features)...")
    t0           = time.time()
    baseline_acc = fit_and_score(X_train, X_test, y_train, y_test, seed)
    print(f"  Baseline accuracy: {baseline_acc:.4f}  ({time.time()-t0:.1f}s)")

    # Per-feature ablation
    df_features = run_feature_ablation(
        X_train, X_test, y_train, y_test,
        feature_names, baseline_acc, seed,
    )
    feat_path = results_dir / "ablation_results.csv"
    df_features.to_csv(feat_path, index=False)
    print(f"\nFeature ablation saved -> {feat_path}")

    # Group ablation
    df_groups = run_group_ablation(
        X_train, X_test, y_train, y_test,
        feature_names, baseline_acc, seed,
    )
    group_path = results_dir / "ablation_groups.csv"
    df_groups.to_csv(group_path, index=False)
    print(f"Group ablation saved  -> {group_path}")

    # Print summary
    print(f"\n{'='*60}")
    print(f"  Baseline accuracy: {baseline_acc:.4f}")
    print(f"{'='*60}")

    print("\n  Top 10 most important features:")
    print(df_features.head(10).to_string(index=False))

    print("\n  Feature groups by importance:")
    print(df_groups.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    main(config_path=args.config)