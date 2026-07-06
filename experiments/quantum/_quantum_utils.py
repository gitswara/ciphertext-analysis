"""
experiments/quantum/_quantum_utils.py

Shared utilities for all quantum training scripts.

Provides
--------
- load_quantum_data()     : load dataset, subsample, PCA-reduce, split
- load_raw_data()         : load dataset, subsample, NO PCA (for Q5)
- nystrom_kernel_matrix() : Nyström approximation of a quantum kernel
- save_quantum_result()   : append one result row to results/quantum_results.csv
- QuantumResult           : typed dataclass for result rows

All quantum scripts import from here — keeps boilerplate out of each file.
"""

from __future__ import annotations

import csv
import sys
import time
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ROOT = Path(__file__).resolve().parents[2]

from core.features.extractor import FEATURE_NAMES


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class QuantumResult:
    model_id:                str
    test_accuracy:           float
    inference_ms_per_sample: float
    train_time_s:            float
    n_train:                 int
    n_qubits:                int
    notes:                   str = ""


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------

def _load_config(config_path: str = "config.yaml") -> dict:
    with open(ROOT / config_path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_quantum_data(
    config_path: str = "config.yaml",
    n_per_class: int | None = None,
    pca_components: int | None = None,
    random_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, LabelEncoder]:
    """
    Load dataset, subsample, standardise, PCA-reduce.

    Returns
    -------
    X_train, X_test : PCA-reduced feature matrices
    y_train, y_test : integer label arrays
    le              : LabelEncoder
    """
    cfg     = _load_config(config_path)
    dataset = ROOT / cfg["paths"]["dataset"]

    n_per_class    = n_per_class    or cfg["quantum"]["train_samples_per_class"]
    pca_components = pca_components or cfg["quantum"]["pca_components"]
    test_n         = cfg["quantum"]["test_samples_per_class"]

    df = pd.read_csv(dataset)

    train_frames, test_frames = [], []
    for label, grp in df.groupby("label"):
        grp = grp.sample(frac=1, random_state=random_seed)
        train_frames.append(grp.iloc[:n_per_class])
        test_frames.append(grp.iloc[n_per_class: n_per_class + test_n])

    train_df = pd.concat(train_frames).sample(frac=1, random_state=random_seed)
    test_df  = pd.concat(test_frames).sample(frac=1, random_state=random_seed)

    feature_names = cfg["features"]["names"]
    X_train = train_df[feature_names].values.astype(np.float64)
    X_test  = test_df[feature_names].values.astype(np.float64)

    le = LabelEncoder()
    y_train = le.fit_transform(train_df["label"].values)
    y_test  = le.transform(test_df["label"].values)

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    pca     = PCA(n_components=pca_components, random_state=random_seed)
    X_train = pca.fit_transform(X_train)
    X_test  = pca.transform(X_test)

    print(f"  Train: {X_train.shape}  Test: {X_test.shape}")
    print(f"  PCA explained variance: {pca.explained_variance_ratio_.sum():.3f}")

    return X_train, X_test, y_train, y_test, le


def load_raw_data(
    config_path: str = "config.yaml",
    n_per_class: int | None = None,
    n_chars: int = 8,
    random_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, LabelEncoder]:
    """
    Load dataset, subsample, encode raw ciphertext characters as Z26 values.
    Used by Q5 — bypasses statistical features entirely.

    Encoding strategy (full-ciphertext aggregation):
    Instead of truncating to the first n_chars letters, we extract
    8 features that summarise the FULL ciphertext using cipher-motivated
    aggregates:

      [0] mean of ALL char indices          — global Z26 centre
      [1] std  of ALL char indices          — global spread
      [2] mean of EVEN-position chars       — Vigenere stream 0
      [3] mean of ODD-position  chars       — Vigenere stream 1
      [4] even_mean - odd_mean              — Vigenere period signal
      [5] fraction of repeated bigrams      — Playfair invariant proxy
      [6] first char index / 26             — onset
      [7] last  char index / 26             — ending

    This gives the circuit information from the WHOLE ciphertext in 8
    dimensions rather than a random 8-char window, dramatically improving
    the signal available to the quantum kernel.

    Why these features map onto the circuit:
    - [0],[1] encode global Z26 group position -> RZ phase layers
    - [2],[3] encode the two Vigenere streams  -> CZ(skip-2) layer
    - [4]     encodes period signal            -> CZ(skip-2) layer
    - [5]     encodes Playfair bigram invariant-> CZ(adjacent) layer
    - [6],[7] encode positional anchors        -> RZ phase layers

    For n_chars != 8, falls back to the original first-n truncation.
    """
    cfg     = _load_config(config_path)
    dataset = ROOT / cfg["paths"]["dataset"]

    n_per_class = n_per_class or cfg["quantum"]["train_samples_per_class"]
    test_n      = cfg["quantum"]["test_samples_per_class"]

    df = pd.read_csv(dataset)

    train_frames, test_frames = [], []
    for label, grp in df.groupby("label"):
        grp = grp.sample(frac=1, random_state=random_seed)
        train_frames.append(grp.iloc[:n_per_class])
        test_frames.append(grp.iloc[n_per_class: n_per_class + test_n])

    train_df = pd.concat(train_frames).sample(frac=1, random_state=random_seed)
    test_df  = pd.concat(test_frames).sample(frac=1, random_state=random_seed)

    def encode(frame: pd.DataFrame) -> np.ndarray:
        rows = []
        for ct in frame["ciphertext"].values:
            clean = [c for c in str(ct).upper() if c.isalpha()]
            idxs  = np.array(
                [(ord(c) - ord('A')) / 26.0 for c in clean],
                dtype=np.float64,
            )

            if n_chars == 8 and len(idxs) >= 4:
                # Full-ciphertext aggregation into 8 cipher-motivated features
                even = idxs[0::2]
                odd  = idxs[1::2]

                mean_all   = float(np.mean(idxs))
                std_all    = float(np.std(idxs))
                mean_even  = float(np.mean(even))
                mean_odd   = float(np.mean(odd))
                period_sig = float(mean_even - mean_odd)

                # Repeated adjacent bigram fraction
                # Playfair never produces same-letter pairs (AA, BB etc.)
                n_bigrams   = max(1, len(clean) // 2)
                rep_bigrams = sum(
                    1 for i in range(0, len(clean) - 1, 2)
                    if clean[i] == clean[i + 1]
                )
                rep_frac = float(rep_bigrams / n_bigrams)

                first_char = float(idxs[0])
                last_char  = float(idxs[-1])

                row = [
                    mean_all,    # [0] global Z26 centre
                    std_all,     # [1] global spread
                    mean_even,   # [2] Vigenere stream 0
                    mean_odd,    # [3] Vigenere stream 1
                    period_sig,  # [4] Vigenere period signal
                    rep_frac,    # [5] Playfair bigram invariant
                    first_char,  # [6] onset
                    last_char,   # [7] ending
                ]

            else:
                # Fallback: original truncation for non-default n_chars
                truncated = idxs[:n_chars].tolist()
                truncated += [0.5] * (n_chars - len(truncated))
                row = truncated

            rows.append(row)
        return np.array(rows, dtype=np.float64)

    X_train = encode(train_df)
    X_test  = encode(test_df)

    le = LabelEncoder()
    y_train = le.fit_transform(train_df["label"].values)
    y_test  = le.transform(test_df["label"].values)

    print(f"  Train: {X_train.shape}  Test: {X_test.shape}")
    print(f"  Encoding: full-ciphertext aggregation (8 cipher-motivated features)")
    return X_train, X_test, y_train, y_test, le


# ---------------------------------------------------------------------------
# Nystrom kernel matrix approximation
# ---------------------------------------------------------------------------

def nystrom_kernel_matrix(
    kernel_fn,
    X_train: np.ndarray,
    X_test:  np.ndarray,
    n_landmarks: int = 300,
    random_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Nystrom approximation of a quantum kernel matrix.

    Avoids evaluating the full n^2 kernel matrix by selecting m landmark
    points and approximating K ~ K_nm @ K_mm^-1 @ K_mn.

    Parameters
    ----------
    kernel_fn   : callable(A, B) -> np.ndarray of shape (len(A), len(B))
    n_landmarks : Nystrom rank (number of landmark points)

    Returns
    -------
    K_train_approx : (n_train, n_train)
    K_test_approx  : (n_test,  n_train)
    """
    rng       = np.random.default_rng(random_seed)
    idx       = rng.choice(len(X_train), size=min(n_landmarks, len(X_train)), replace=False)
    landmarks = X_train[idx]

    print(f"  Computing Nystrom landmark kernel ({n_landmarks} landmarks)...")
    t0          = time.time()
    K_landmarks = kernel_fn(landmarks, landmarks)
    K_train     = kernel_fn(X_train, landmarks)
    K_test      = kernel_fn(X_test,  landmarks)
    print(f"  Kernel evaluation: {time.time() - t0:.1f}s")

    eigvals, eigvecs = np.linalg.eigh(K_landmarks)
    eigvals          = np.maximum(eigvals, 1e-10)
    K_landmarks_inv  = eigvecs @ np.diag(1.0 / eigvals) @ eigvecs.T

    K_train_approx = K_train @ K_landmarks_inv @ K_train.T
    K_test_approx  = K_test  @ K_landmarks_inv @ K_train.T

    return K_train_approx, K_test_approx


# ---------------------------------------------------------------------------
# Results saving
# ---------------------------------------------------------------------------

def save_quantum_result(result: QuantumResult, config_path: str = "config.yaml") -> None:
    """Append one result row to results/quantum_results.csv."""
    cfg = _load_config(config_path)
    out = ROOT / cfg["paths"]["results_dir"] / "quantum_results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    fieldnames   = [f.name for f in fields(QuantumResult)]
    write_header = not out.exists()

    with open(out, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({f.name: getattr(result, f.name) for f in fields(result)})

    print(f"  Result saved -> {out}")