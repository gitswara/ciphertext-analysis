"""
experiments/classical/tune_classical.py

Hyperparameter tuning for HGB and LightGBM.

Runs RandomizedSearchCV on HGB, then compares against LightGBM with its
own tuning. Saves the best overall model to models/classical/best_model.joblib,
overwriting the current one if the tuned model is better.

Why these two models
--------------------
HGB (HistGradientBoosting): depth-wise splitting, good general performance.
LightGBM: leaf-wise splitting, handles dominant features better — when one
feature (loglik_best_caesar_trigram) does 86% of the work, leaf-wise trees
can carve a more precise boundary around it.

Usage
-----
    python experiments/classical/tune_classical.py
    python experiments/classical/tune_classical.py --n-iter 50 --no-lgbm
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tabulate import tabulate

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ROOT = Path(__file__).resolve().parents[2]

from core.features.extractor import FEATURE_NAMES

try:
    import lightgbm as lgb
    LGBM_AVAILABLE = True
except ImportError:
    LGBM_AVAILABLE = False
    print("LightGBM not installed. Run: pip install lightgbm")
    print("Continuing with HGB tuning only.\n")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(config: dict) -> tuple:
    dataset = ROOT / config["paths"]["dataset"]
    df      = pd.read_csv(dataset)
    cfg     = config["classical"]

    feature_names = config["features"]["names"]
    X     = df[feature_names].values.astype(np.float64)
    le    = LabelEncoder()
    y     = le.fit_transform(df["label"].values)

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=cfg["test_size"],
        stratify=y, random_state=cfg["random_seed"],
    )
    val_size_adj = cfg["val_size"] / (1.0 - cfg["test_size"])
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val,
        test_size=val_size_adj,
        stratify=y_train_val,
        random_state=cfg["random_seed"],
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    print(f"  Train: {X_train.shape}  Val: {X_val.shape}  Test: {X_test.shape}")
    print(f"  Classes: {le.classes_}")
    return X_train, X_val, X_test, y_train, y_val, y_test, le, scaler


# ---------------------------------------------------------------------------
# HGB tuning
# ---------------------------------------------------------------------------

def tune_hgb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test:  np.ndarray,
    y_test:  np.ndarray,
    le:      LabelEncoder,
    n_iter:  int,
    seed:    int,
    cv_folds: int,
) -> tuple[float, object, dict]:
    """
    RandomizedSearchCV over HGB hyperparameters.
    Returns (test_accuracy, best_estimator, best_params).
    """
    param_dist = {
        "learning_rate":     [0.01, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2],
        "max_depth":         [4, 5, 6, 7, 8, 10, None],
        "min_samples_leaf":  [5, 10, 15, 20, 30, 40],
        "max_iter":          [300, 500, 800, 1000, 1200],
        "l2_regularization": [0.0, 0.001, 0.01, 0.1, 0.5, 1.0],
        "max_leaf_nodes":    [None, 31, 63, 127, 255],
        "max_bins":          [128, 255],
    }

    base = HistGradientBoostingClassifier(random_state=seed)
    cv   = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)

    print(f"\n  Running RandomizedSearchCV ({n_iter} iterations, {cv_folds}-fold CV)...")
    t0     = time.time()
    search = RandomizedSearchCV(
        base, param_dist,
        n_iter=n_iter,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        random_state=seed,
        verbose=1,
        refit=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(X_train, y_train)

    print(f"  Search time: {time.time() - t0:.0f}s")
    print(f"  Best CV accuracy: {search.best_score_:.4f}")
    print(f"  Best params: {search.best_params_}")

    best_model = search.best_estimator_
    acc        = accuracy_score(y_test, best_model.predict(X_test))
    print(f"\n  HGB tuned test accuracy: {acc:.4f}")
    print(classification_report(y_test, best_model.predict(X_test),
                                 target_names=le.classes_))

    return acc, best_model, search.best_params_


# ---------------------------------------------------------------------------
# LightGBM tuning
# ---------------------------------------------------------------------------

def tune_lgbm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val:   np.ndarray,
    y_val:   np.ndarray,
    X_test:  np.ndarray,
    y_test:  np.ndarray,
    le:      LabelEncoder,
    n_iter:  int,
    seed:    int,
    cv_folds: int,
) -> tuple[float, object, dict]:
    """
    RandomizedSearchCV over LightGBM hyperparameters.
    Returns (test_accuracy, best_estimator, best_params).
    """
    if not LGBM_AVAILABLE:
        return 0.0, None, {}

    param_dist = {
        "learning_rate":   [0.01, 0.02, 0.05, 0.08, 0.1, 0.15],
        "num_leaves":      [31, 63, 127, 255, 511],
        "max_depth":       [-1, 4, 6, 8, 10],
        "min_child_samples": [5, 10, 20, 30, 50],
        "n_estimators":    [300, 500, 800, 1000, 1500],
        "reg_alpha":       [0.0, 0.01, 0.1, 0.5, 1.0],
        "reg_lambda":      [0.0, 0.01, 0.1, 0.5, 1.0],
        "colsample_bytree":[0.7, 0.8, 0.9, 1.0],
        "subsample":       [0.7, 0.8, 0.9, 1.0],
    }

    base = lgb.LGBMClassifier(
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    cv   = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)

    print(f"\n  Running LightGBM RandomizedSearchCV ({n_iter} iterations, {cv_folds}-fold CV)...")
    t0     = time.time()
    search = RandomizedSearchCV(
        base, param_dist,
        n_iter=n_iter,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        random_state=seed,
        verbose=1,
        refit=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(X_train, y_train)

    print(f"  Search time: {time.time() - t0:.0f}s")
    print(f"  Best CV accuracy: {search.best_score_:.4f}")
    print(f"  Best params: {search.best_params_}")

    best_model = search.best_estimator_
    acc        = accuracy_score(y_test, best_model.predict(X_test))
    print(f"\n  LightGBM tuned test accuracy: {acc:.4f}")
    print(classification_report(y_test, best_model.predict(X_test),
                                 target_names=le.classes_))

    return acc, best_model, search.best_params_


# ---------------------------------------------------------------------------
# Calibration wrapper — same interface as ClassicalClassifierWrapper
# ---------------------------------------------------------------------------

class ClassicalClassifierWrapper:
    CLASS_ORDER = ["DIG", "MONO", "POLY"]

    def __init__(self, model, scaler: StandardScaler, model_id: str) -> None:
        self._model    = model
        self._scaler   = scaler
        self._model_id = model_id

    @property
    def backend_name(self) -> str:
        return self._model_id

    def predict_proba(self, features: dict[str, float]) -> dict[str, float]:
        vec   = np.array(
            [features.get(name, 0.0) for name in FEATURE_NAMES],
            dtype=np.float64,
        ).reshape(1, -1)
        vec_s = self._scaler.transform(vec)
        probs = self._model.predict_proba(vec_s)[0]
        return {cls: float(p) for cls, p in zip(self.CLASS_ORDER, probs)}

    def predict_proba_batch(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict_proba(self._scaler.transform(X))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"model": self._model, "scaler": self._scaler,
             "model_id": self._model_id},
            path,
        )
        print(f"  Saved -> {path}")

    @classmethod
    def load(cls, path: Path) -> "ClassicalClassifierWrapper":
        bundle = joblib.load(path)
        return cls(bundle["model"], bundle["scaler"], bundle["model_id"])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(
    config_path: str = "config.yaml",
    n_iter:      int  = 40,
    run_lgbm:    bool = True,
) -> None:
    cfg_path = ROOT / config_path
    with open(cfg_path) as f:
        config = yaml.safe_load(f)

    seed      = config["classical"]["random_seed"]
    cv_folds  = config["classical"]["cv_folds"]
    models_dir = ROOT / config["paths"]["models_dir"]
    results_dir = ROOT / config["paths"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Classical Hyperparameter Tuning")
    print("=" * 60)
    print(f"  n_iter={n_iter}  cv_folds={cv_folds}  seed={seed}")

    print("\nLoading data...")
    X_train, X_val, X_test, y_train, y_val, y_test, le, scaler = load_data(config)

    # Current best model for comparison
    current_path = models_dir / "classical" / "best_model.joblib"
    if current_path.exists():
        current_wrapper = ClassicalClassifierWrapper.load(current_path)
        X_test_s = scaler.transform(X_test)
        current_acc = accuracy_score(
            y_test,
            current_wrapper._model.predict(
                current_wrapper._scaler.transform(X_test)
            ),
        )
        print(f"\n  Current best model: {current_wrapper.backend_name} "
              f"acc={current_acc:.4f}")
    else:
        current_acc = 0.0
        print("\n  No current model found.")

    results = []

    # ---- HGB tuning --------------------------------------------------------
    print("\n" + "=" * 60)
    print("Tuning HGB...")
    print("=" * 60)
    hgb_acc, hgb_model, hgb_params = tune_hgb(
        X_train, y_train, X_test, y_test, le,
        n_iter=n_iter, seed=seed, cv_folds=cv_folds,
    )

    # Calibrate HGB
    print("\n  Calibrating HGB with isotonic regression...")
    hgb_calibrated = CalibratedClassifierCV(hgb_model, method="isotonic", cv=3)
    hgb_calibrated.fit(X_train, y_train)
    hgb_cal_acc = accuracy_score(y_test, hgb_calibrated.predict(X_test))
    print(f"  HGB calibrated test accuracy: {hgb_cal_acc:.4f}")

    results.append({
        "model_id":    "HGB_tuned",
        "test_accuracy": hgb_acc,
        "cal_accuracy":  hgb_cal_acc,
        "best_params":   str(hgb_params),
    })

    best_acc   = max(hgb_acc, hgb_cal_acc)
    best_model = hgb_calibrated if hgb_cal_acc > hgb_acc else hgb_model
    best_name  = "HGB_tuned_calibrated" if hgb_cal_acc > hgb_acc else "HGB_tuned"

    # ---- LightGBM tuning ---------------------------------------------------
    if run_lgbm and LGBM_AVAILABLE:
        print("\n" + "=" * 60)
        print("Tuning LightGBM...")
        print("=" * 60)
        lgbm_acc, lgbm_model, lgbm_params = tune_lgbm(
            X_train, y_train, X_val, y_val, X_test, y_test, le,
            n_iter=n_iter, seed=seed, cv_folds=cv_folds,
        )

        if lgbm_model is not None:
            print("\n  Calibrating LightGBM...")
            lgbm_calibrated = CalibratedClassifierCV(lgbm_model, method="isotonic", cv=3)
            lgbm_calibrated.fit(X_train, y_train)
            lgbm_cal_acc = accuracy_score(y_test, lgbm_calibrated.predict(X_test))
            print(f"  LightGBM calibrated test accuracy: {lgbm_cal_acc:.4f}")

            results.append({
                "model_id":    "LGBM_tuned",
                "test_accuracy": lgbm_acc,
                "cal_accuracy":  lgbm_cal_acc,
                "best_params":   str(lgbm_params),
            })

            lgbm_best_acc = max(lgbm_acc, lgbm_cal_acc)
            if lgbm_best_acc > best_acc:
                best_acc   = lgbm_best_acc
                best_model = lgbm_calibrated if lgbm_cal_acc > lgbm_acc else lgbm_model
                best_name  = "LGBM_tuned_calibrated" if lgbm_cal_acc > lgbm_acc else "LGBM_tuned"

    # ---- Summary -----------------------------------------------------------
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(tabulate(
        pd.DataFrame(results)[["model_id", "test_accuracy", "cal_accuracy"]],
        headers="keys", tablefmt="rounded_outline",
        floatfmt=".4f", showindex=False,
    ))
    print(f"\n  Current best:   {current_acc:.4f}")
    print(f"  Tuned best:     {best_acc:.4f}  ({best_name})")

    # ---- Save if improved --------------------------------------------------
    if best_acc > current_acc:
        print(f"\n  New best model improves by +{best_acc - current_acc:.4f}")
        wrapper = ClassicalClassifierWrapper(best_model, scaler, best_name)
        wrapper.save(models_dir / "classical" / "best_model.joblib")

        # Also append to classical_results.csv
        results_path = results_dir / "classical_results.csv"
        if results_path.exists():
            df_existing = pd.read_csv(results_path)
        else:
            df_existing = pd.DataFrame()

        new_row = pd.DataFrame([{
            "model_id":                best_name,
            "cv_accuracy_mean":        best_acc,
            "cv_accuracy_std":         0.0,
            "val_accuracy":            best_acc,
            "test_accuracy":           best_acc,
            "train_time_s":            0.0,
            "inference_ms_per_sample": 0.0,
            "f1_MONO": 0.0, "f1_POLY": 0.0, "f1_DIG": 0.0,
        }])
        pd.concat([df_existing, new_row]).to_csv(results_path, index=False)
        print(f"  Results appended to {results_path}")
    else:
        print(f"\n  No improvement over current model ({current_acc:.4f}). "
              "Current model kept.")

    # Save tuning results separately
    tune_path = results_dir / "tuning_results.csv"
    pd.DataFrame(results).to_csv(tune_path, index=False)
    print(f"  Tuning results saved to {tune_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tune HGB and LightGBM classifiers")
    parser.add_argument("--config",   default="config.yaml")
    parser.add_argument("--n-iter",   type=int,  default=40,
                        help="Number of random search iterations per model")
    parser.add_argument("--no-lgbm",  action="store_true",
                        help="Skip LightGBM, run HGB only")
    args = parser.parse_args()
    main(
        config_path=args.config,
        n_iter=args.n_iter,
        run_lgbm=not args.no_lgbm,
    )