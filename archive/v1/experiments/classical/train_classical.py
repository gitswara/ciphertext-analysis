"""
experiments/classical/train_classical.py

Trains all five classical models (C1-C5) on the cipher dataset.
Saves the best model to models/classical/best_model.joblib.
Writes per-model results to results/classical_results.csv.

Models
------
C1 — Logistic Regression      (linear baseline)
C2 — Random Forest            (ensemble + feature importance)
C3 — HistGradientBoosting     (primary classical model)
C4 — Stacking Ensemble        (C1 + C2 + C3 + LR meta)
C5 — MLP                      (neural baseline)

Usage
-----
python experiments/classical/train_classical.py
python experiments/classical/train_classical.py --config config.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tabulate import tabulate

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.features.extractor import FEATURE_NAMES
from core.registry import LABEL_TO_FAMILY


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(
    dataset_path: Path,
    feature_names: list[str],
    test_size: float,
    val_size: float,
    random_seed: int,
) -> tuple[np.ndarray, ...]:
    """
    Load dataset CSV and split into train / val / test.

    Returns
    -------
    X_train, X_val, X_test : np.ndarray  — feature matrices
    y_train, y_val, y_test : np.ndarray  — integer class labels
    label_encoder          : LabelEncoder
    """
    df = pd.read_csv(dataset_path)

    X = df[feature_names].values.astype(np.float64)
    y_str = df["label"].values

    le = LabelEncoder()
    y = le.fit_transform(y_str)

    # First split off test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_seed,
    )

    # Split remainder into train / val
    # val_size is relative to the full dataset, so adjust
    val_size_adj = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_size_adj,
        stratify=y_temp,
        random_state=random_seed,
    )

    print(f"Train: {len(X_train):,}  Val: {len(X_val):,}  Test: {len(X_test):,}")
    print(f"Classes: {le.classes_}")
    return X_train, X_val, X_test, y_train, y_val, y_test, le


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------

def build_models(random_seed: int) -> dict[str, object]:
    """
    Returns dict of model_id → unfitted sklearn estimator.
    All models output calibrated probabilities via predict_proba().
    """
    lr = LogisticRegression(
        C=1.0,
        max_iter=1000,
        solver="lbfgs",
        multi_class="multinomial",
        random_state=random_seed,
    )

    rf = CalibratedClassifierCV(
        RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=random_seed,
        ),
        method="isotonic",
        cv=3,
    )

    hgb = CalibratedClassifierCV(
        HistGradientBoostingClassifier(
            max_iter=500,
            learning_rate=0.05,
            max_depth=6,
            min_samples_leaf=20,
            l2_regularization=0.1,
            random_state=random_seed,
        ),
        method="isotonic",
        cv=3,
    )

    stacking = StackingClassifier(
        estimators=[
            ("lr",  LogisticRegression(C=1.0, max_iter=1000, random_state=random_seed)),
            ("rf",  RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=random_seed)),
            ("hgb", HistGradientBoostingClassifier(max_iter=300, random_state=random_seed)),
        ],
        final_estimator=LogisticRegression(C=1.0, max_iter=1000),
        cv=5,
        passthrough=False,
        n_jobs=-1,
    )

    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        max_iter=200,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=random_seed,
    )

    return {
        "C1_LogReg":   lr,
        "C2_RF":       rf,
        "C3_HGB":      hgb,
        "C4_Stacking": stacking,
        "C5_MLP":      mlp,
    }


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------

def train_and_evaluate(
    models:      dict[str, object],
    X_train:     np.ndarray,
    X_val:       np.ndarray,
    X_test:      np.ndarray,
    y_train:     np.ndarray,
    y_val:       np.ndarray,
    y_test:      np.ndarray,
    le:          LabelEncoder,
    cv_folds:    int,
    random_seed: int,
    feature_names: list[str],
) -> list[dict]:
    """
    Train each model, evaluate on val + test, measure inference time.
    Returns list of result dicts for CSV output.
    """
    # StandardScaler — fit on train only
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s   = scaler.transform(X_val)
    X_test_s  = scaler.transform(X_test)

    results = []
    best_test_acc = -1.0
    best_model_id = None
    best_model     = None
    best_scaler    = scaler

    for model_id, model in models.items():
        print(f"\n{'='*60}")
        print(f"Training {model_id}...")

        # --- Train ---
        t_train_start = time.perf_counter()
        model.fit(X_train_s, y_train)
        train_time_s = time.perf_counter() - t_train_start

        # --- CV score on train set ---
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_seed)
        cv_scores = cross_val_score(model, X_train_s, y_train, cv=cv, scoring="accuracy", n_jobs=-1)

        # --- Val accuracy ---
        val_acc = accuracy_score(y_val, model.predict(X_val_s))

        # --- Test accuracy ---
        test_acc = accuracy_score(y_test, model.predict(X_test_s))

        # --- Inference time (mean over 1000 samples) ---
        sample_idx = np.random.default_rng(random_seed).integers(0, len(X_test_s), 1000)
        X_timing   = X_test_s[sample_idx]
        t0 = time.perf_counter()
        for _ in range(10):
            model.predict(X_timing)
        inference_ms = (time.perf_counter() - t0) / 10 / len(X_timing) * 1000

        # --- Classification report ---
        report = classification_report(
            y_test,
            model.predict(X_test_s),
            target_names=le.classes_,
            output_dict=True,
        )

        print(f"  CV accuracy:    {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        print(f"  Val accuracy:   {val_acc:.4f}")
        print(f"  Test accuracy:  {test_acc:.4f}")
        print(f"  Train time:     {train_time_s:.1f}s")
        print(f"  Inference time: {inference_ms:.4f} ms/sample")
        print(classification_report(y_test, model.predict(X_test_s), target_names=le.classes_))

        row = {
            "model_id":         model_id,
            "cv_accuracy_mean": round(cv_scores.mean(), 6),
            "cv_accuracy_std":  round(cv_scores.std(), 6),
            "val_accuracy":     round(val_acc, 6),
            "test_accuracy":    round(test_acc, 6),
            "train_time_s":     round(train_time_s, 3),
            "inference_ms_per_sample": round(inference_ms, 6),
            "f1_MONO":          round(report["MONO"]["f1-score"], 6),
            "f1_POLY":          round(report["POLY"]["f1-score"], 6),
            "f1_DIG":           round(report["DIG"]["f1-score"], 6),
        }
        results.append(row)

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_model_id = model_id
            best_model     = model

    # --- Feature importance from RF ---
    rf_model = models.get("C2_RF")
    if rf_model is not None and hasattr(rf_model, "calibrated_classifiers_"):
        try:
            base_rf = rf_model.calibrated_classifiers_[0].estimator
            importances = base_rf.feature_importances_
            imp_df = pd.DataFrame({
                "feature":    feature_names,
                "importance": importances,
            }).sort_values("importance", ascending=False)
            print("\nFeature importances (Random Forest):")
            print(imp_df.to_string(index=False))
        except Exception:
            pass

    print(f"\n{'='*60}")
    print(f"Best model: {best_model_id} (test accuracy: {best_test_acc:.4f})")

    return results, best_model, best_scaler, best_model_id


# ---------------------------------------------------------------------------
# Classifier wrapper — makes any sklearn model satisfy CipherClassifier
# ---------------------------------------------------------------------------

class ClassicalClassifierWrapper:
    """
    Wraps a fitted sklearn model + scaler to satisfy the CipherClassifier
    protocol used by DecryptPipeline.

    Saved as a joblib bundle alongside the scaler.
    """

    CLASS_ORDER = ["DIG", "MONO", "POLY"]   # LabelEncoder alphabetical order

    def __init__(self, model, scaler: StandardScaler, model_id: str) -> None:
        self._model    = model
        self._scaler   = scaler
        self._model_id = model_id

    @property
    def backend_name(self) -> str:
        return self._model_id

    def predict_proba(self, features: dict[str, float]) -> dict[str, float]:
        vec = np.array(
            [features.get(name, 0.0) for name in FEATURE_NAMES],
            dtype=np.float64,
        ).reshape(1, -1)
        vec_s = self._scaler.transform(vec)
        probs = self._model.predict_proba(vec_s)[0]
        return {cls: float(p) for cls, p in zip(self.CLASS_ORDER, probs)}

    def predict_proba_batch(self, feature_matrix: np.ndarray) -> np.ndarray:
        return self._model.predict_proba(self._scaler.transform(feature_matrix))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self._model, "scaler": self._scaler,
                     "model_id": self._model_id}, path)
        print(f"Saved model to {path}")

    @classmethod
    def load(cls, path: Path) -> "ClassicalClassifierWrapper":
        bundle = joblib.load(path)
        return cls(bundle["model"], bundle["scaler"], bundle["model_id"])


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Train classical cipher classifiers")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    config_path = Path(args.config)
    with open(config_path) as f:
        config = yaml.safe_load(f)

    dataset_path = Path(config["paths"]["dataset"])
    models_dir   = Path(config["paths"]["models_dir"])
    results_dir  = Path(config["paths"]["results_dir"])
    clf_cfg      = config["classical"]

    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "classical").mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    X_train, X_val, X_test, y_train, y_val, y_test, le = load_data(
        dataset_path  = dataset_path,
        feature_names = FEATURE_NAMES,
        test_size     = clf_cfg["test_size"],
        val_size      = clf_cfg["val_size"],
        random_seed   = clf_cfg["random_seed"],
    )

    models = build_models(clf_cfg["random_seed"])

    results, best_model, best_scaler, best_model_id = train_and_evaluate(
        models        = models,
        X_train       = X_train,
        X_val         = X_val,
        X_test        = X_test,
        y_train       = y_train,
        y_val         = y_val,
        y_test        = y_test,
        le            = le,
        cv_folds      = clf_cfg["cv_folds"],
        random_seed   = clf_cfg["random_seed"],
        feature_names = FEATURE_NAMES,
    )

    # Save results CSV
    results_path = results_dir / "classical_results.csv"
    pd.DataFrame(results).to_csv(results_path, index=False)
    print(f"\nResults saved to {results_path}")

    # Print summary table
    print("\n" + tabulate(
        pd.DataFrame(results)[["model_id", "test_accuracy", "inference_ms_per_sample", "train_time_s"]],
        headers="keys", tablefmt="rounded_outline", floatfmt=".4f", showindex=False,
    ))

    # Save best model
    wrapper = ClassicalClassifierWrapper(best_model, best_scaler, best_model_id)
    wrapper.save(models_dir / "classical" / "best_model.joblib")


if __name__ == "__main__":
    main()