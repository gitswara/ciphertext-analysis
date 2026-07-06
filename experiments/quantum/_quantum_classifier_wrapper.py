"""
experiments/quantum/_quantum_classifier_wrapper.py

Thin adapter that makes a saved quantum model satisfy the
CipherClassifier protocol used by DecryptPipeline.

Imported by core/pipeline.py when backend="quantum".

Supports all five quantum model types (Q1-Q5). The saved bundle
stores everything needed for inference — the fitted SVC, the kernel
function, and any preprocessing (scaler, PCA, or Z26 encoder).

Usage
-----
    # Save after training (called inside each train_q*.py script)
    wrapper = QuantumClassifierWrapper.from_q1(clf, scaler, pca, kernel, n_qubits)
    wrapper.save(Path("models/quantum/best_model.pkl"))

    # Load in pipeline
    wrapper = QuantumClassifierWrapper.load(Path("models/quantum/best_model.pkl"))
    probs = wrapper.predict_proba(feature_dict)
"""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.preprocessing import StandardScaler

from core.features.extractor import FEATURE_NAMES


# ---------------------------------------------------------------------------
# Label order — matches LabelEncoder alphabetical fit on MONO/POLY/DIG
# ---------------------------------------------------------------------------

CLASS_ORDER = ["DIG", "MONO", "POLY"]   # alphabetical — sklearn default


# ---------------------------------------------------------------------------
# Wrapper
# ---------------------------------------------------------------------------

class QuantumClassifierWrapper:
    """
    Wraps a fitted quantum SVC + preprocessing for pipeline inference.

    Two input modes are supported:

    statistical (Q1, Q2):
        Input is the 35-feature dict → StandardScaler → PCA → kernel → SVC.

    raw_chars (Q5):
        Input is the raw ciphertext string → Z26 encoding → kernel → SVC.

    Parameters
    ----------
    model      : fitted sklearn SVC with precomputed kernel
    model_id   : human-readable name ("Q1_ZZKernel", "Q5_CipherMap", etc.)
    input_mode : "statistical" or "raw_chars"
    scaler     : StandardScaler (statistical mode only)
    pca        : fitted PCA (statistical mode only)
    X_train    : training data — needed to compute kernel at inference time
    kernel_fn  : callable(A, B) -> kernel matrix
    n_qubits   : number of qubits used
    n_chars    : number of character positions (raw_chars mode only)
    """

    def __init__(
        self,
        model,
        model_id:   str,
        input_mode: str,         # "statistical" | "raw_chars"
        X_train:    np.ndarray,  # shape (n_train, n_features)
        kernel_fn,               # callable
        n_qubits:   int,
        scaler:     StandardScaler | None = None,
        pca:        Any | None = None,
        n_chars:    int = 8,
    ) -> None:
        self._model      = model
        self._model_id   = model_id
        self._input_mode = input_mode
        self._X_train    = X_train
        self._kernel_fn  = kernel_fn
        self._n_qubits   = n_qubits
        self._scaler     = scaler
        self._pca        = pca
        self._n_chars    = n_chars

    # ------------------------------------------------------------------
    # CipherClassifier protocol
    # ------------------------------------------------------------------

    @property
    def backend_name(self) -> str:
        return self._model_id

    def predict_proba(self, features: dict[str, float]) -> dict[str, float]:
        """
        Parameters
        ----------
        features : dict[str, float]
            Named feature dict from CryptoFeatureExtractor.extract().
            For raw_chars mode the ciphertext must be stored under
            the key "__ciphertext__" in addition to normal features.

        Returns
        -------
        dict[str, float]  — {"DIG": p, "MONO": p, "POLY": p}
        """
        x = self._preprocess_single(features)       # (1, n_features)
        K = self._kernel_fn(x, self._X_train)       # (1, n_train)
        # SVC with precomputed kernel needs the full train kernel row
        probs = self._model.predict_proba(K)[0]     # (3,)
        return {cls: float(p) for cls, p in zip(CLASS_ORDER, probs)}

    def predict_proba_batch(self, feature_matrix: np.ndarray) -> np.ndarray:
        """feature_matrix : (n, n_input_features) — already preprocessed."""
        K = self._kernel_fn(feature_matrix, self._X_train)
        return self._model.predict_proba(K)

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------

    def _preprocess_single(self, features: dict[str, float]) -> np.ndarray:
        if self._input_mode == "statistical":
            return self._preprocess_statistical(features)
        elif self._input_mode == "raw_chars":
            ct = features.get("__ciphertext__", "")
            return self._preprocess_raw_chars(ct)
        else:
            raise ValueError(f"Unknown input_mode: {self._input_mode!r}")

    def _preprocess_statistical(self, features: dict[str, float]) -> np.ndarray:
        """35 features → scaler → PCA → (1, pca_components)."""
        vec = np.array(
            [features.get(name, 0.0) for name in FEATURE_NAMES],
            dtype=np.float64,
        ).reshape(1, -1)
        if self._scaler is not None:
            vec = self._scaler.transform(vec)
        if self._pca is not None:
            vec = self._pca.transform(vec)
        return vec

    def _preprocess_raw_chars(self, ciphertext: str) -> np.ndarray:
        """Raw ciphertext → Z26 normalised indices → (1, n_chars)."""
        clean   = [c for c in str(ciphertext).upper() if c.isalpha()][:self._n_chars]
        indices = [(ord(c) - ord('A')) / 26.0 for c in clean]
        indices += [0.5] * (self._n_chars - len(indices))
        return np.array([indices], dtype=np.float64)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def save(self, path: Path) -> None:
        """Save bundle to disk. kernel_fn is NOT serialised (not picklable)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "model":      self._model,
            "model_id":   self._model_id,
            "input_mode": self._input_mode,
            "X_train":    self._X_train,
            "n_qubits":   self._n_qubits,
            "scaler":     self._scaler,
            "pca":        self._pca,
            "n_chars":    self._n_chars,
            # kernel_fn intentionally excluded — must be rebuilt on load
        }
        with open(path, "wb") as f:
            pickle.dump(bundle, f)
        print(f"Saved quantum model bundle -> {path}")
        print("NOTE: kernel_fn must be rebuilt after loading. "
              "Use QuantumClassifierWrapper.load_with_kernel().")

    @classmethod
    def load_with_kernel(
        cls,
        path:      Path,
        kernel_fn,          # must be supplied — not serialised
    ) -> "QuantumClassifierWrapper":
        """Load bundle and attach a kernel function."""
        with open(path, "rb") as f:
            bundle = pickle.load(f)
        return cls(
            model      = bundle["model"],
            model_id   = bundle["model_id"],
            input_mode = bundle["input_mode"],
            X_train    = bundle["X_train"],
            kernel_fn  = kernel_fn,
            n_qubits   = bundle["n_qubits"],
            scaler     = bundle.get("scaler"),
            pca        = bundle.get("pca"),
            n_chars    = bundle.get("n_chars", 8),
        )

    # ------------------------------------------------------------------
    # Convenience constructors — one per model type
    # ------------------------------------------------------------------

    @classmethod
    def from_q1_q2(
        cls,
        model,
        model_id:  str,
        X_train:   np.ndarray,
        kernel_fn,
        scaler:    StandardScaler,
        pca,
        n_qubits:  int,
    ) -> "QuantumClassifierWrapper":
        """Constructor for Q1 (ZZKernel) and Q2 (PQK)."""
        return cls(
            model=model, model_id=model_id,
            input_mode="statistical",
            X_train=X_train, kernel_fn=kernel_fn,
            n_qubits=n_qubits, scaler=scaler, pca=pca,
        )

    @classmethod
    def from_q5(
        cls,
        model,
        X_train:   np.ndarray,
        kernel_fn,
        n_chars:   int = 8,
    ) -> "QuantumClassifierWrapper":
        """Constructor for Q5 (Z26 cipher map)."""
        return cls(
            model=model, model_id="Q5_CipherMap",
            input_mode="raw_chars",
            X_train=X_train, kernel_fn=kernel_fn,
            n_qubits=n_chars, n_chars=n_chars,
        )