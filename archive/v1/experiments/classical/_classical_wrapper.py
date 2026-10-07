"""
experiments/classical/_classifier_wrapper.py

Thin adapter that makes a fitted sklearn model satisfy the
CipherClassifier protocol used by DecryptPipeline.

Imported by core/pipeline.py when backend="classical".
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

from core.features.extractor import FEATURE_NAMES


class ClassicalClassifierWrapper:
    """
    Wraps a fitted sklearn model + StandardScaler.

    The LabelEncoder used during training maps labels alphabetically:
      0 = DIG, 1 = MONO, 2 = POLY
    predict_proba() columns are in this order.
    """

    CLASS_ORDER = ["DIG", "MONO", "POLY"]

    def __init__(
        self,
        model,
        scaler:   StandardScaler,
        model_id: str,
    ) -> None:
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

    def predict_proba_batch(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict_proba(self._scaler.transform(X))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"model": self._model, "scaler": self._scaler, "model_id": self._model_id},
            path,
        )
        print(f"Saved model to {path}")

    @classmethod
    def load(cls, path: Path) -> "ClassicalClassifierWrapper":
        bundle = joblib.load(path)
        return cls(bundle["model"], bundle["scaler"], bundle["model_id"])