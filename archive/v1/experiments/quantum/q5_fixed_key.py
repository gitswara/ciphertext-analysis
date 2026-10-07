"""
experiments/quantum/q5_fixed_key.py

Q5 Z26 cipher map on fixed-key dataset.

Circuit architecture:
    H → RZ(2π×x) → CZ(i,i+1) → RZ(2π×x) → CZ(i,i+2)
    Hadamard | Z26 phase | adjacent entanglement | re-upload | skip-2

Runs TWO sweeps:

Sweep 1 — Statistical features (same input as HGB):
    Input:   top-k statistical features (k = 8, 10, 12)
    Samples: 60, 100, 200 per class
    Purpose: pure architecture comparison — only variable is model

Sweep 2 — Raw characters (natural input for Z26 circuit):
    Input:   first 8 raw character indices, normalized to [0,1]
    Samples: 60, 100, 200 per class
    Purpose: tests whether the circuit works better on its
             intended input type (modular character indices)
             vs pre-aggregated statistical features

Combined with hgb_fixed_key.py, this builds the full picture:

    HGB-8feat  (statistical, classical)
    HGB-33feat (statistical, classical, extrapolation baseline)
    Q5-8feat   (statistical, quantum)
    Q5-8raw    (raw chars, quantum)

If Q5-8raw > Q5-8feat: confirms Z26 encoding works better on
raw characters — circuit is doing what it was designed to do.

If Q5-8raw > HGB-8feat at low n: quantum advantage with
appropriate input type.

Results saved to: results/q5_fixed_key_results.csv

Usage
-----
    python experiments/quantum/q5_fixed_key.py
    python experiments/quantum/q5_fixed_key.py --n-landmarks 100
    python experiments/quantum/q5_fixed_key.py --raw-only
    python experiments/quantum/q5_fixed_key.py --features-only
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ROOT = Path(__file__).resolve().parents[2]

from experiments.data.generate_fixed_key_dataset import TOP_FEATURES
from experiments.quantum._quantum_utils import nystrom_kernel_matrix

try:
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    from qiskit.primitives import Sampler
    from qiskit_algorithms.state_fidelities import ComputeUncompute
    from qiskit_machine_learning.kernels import FidelityQuantumKernel
    QISKIT_AVAILABLE = True
except ImportError:
    QISKIT_AVAILABLE = False
    print("ERROR: Qiskit not installed.")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Circuit
# ---------------------------------------------------------------------------

def build_cipher_feature_map(n_qubits: int) -> QuantumCircuit:
    """
    Z26 cipher-structured feature map.
    n_qubits = number of input dimensions (features or raw chars).
    """
    x  = ParameterVector('x', n_qubits)
    qc = QuantumCircuit(n_qubits)
    for i in range(n_qubits):
        qc.h(i)
    for i in range(n_qubits):
        qc.rz(2 * np.pi * x[i], i)
    for i in range(n_qubits - 1):
        qc.cz(i, i + 1)
    for i in range(n_qubits):
        qc.rz(2 * np.pi * x[i], i)
    for i in range(0, n_qubits - 2, 2):
        qc.cz(i, i + 2)
    return qc


# ---------------------------------------------------------------------------
# Input encoders
# ---------------------------------------------------------------------------

def load_statistical_features(
    dataset_path: Path,
    feature_names: list[str],
    n_train: int,
    n_test: int = 300,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, LabelEncoder]:
    """Top-k statistical features, MinMax scaled to [0,1]."""
    df = pd.read_csv(dataset_path)

    train_frames, test_frames = [], []
    for label, grp in df.groupby("label"):
        grp = grp.sample(frac=1, random_state=seed)
        if len(grp) < n_train + n_test:
            raise ValueError(f"Label {label}: need {n_train+n_test}, have {len(grp)}.")
        train_frames.append(grp.iloc[:n_train])
        test_frames.append(grp.iloc[n_train: n_train + n_test])

    train_df = pd.concat(train_frames).sample(frac=1, random_state=seed)
    test_df  = pd.concat(test_frames).sample(frac=1, random_state=seed)

    X_train = train_df[feature_names].values.astype(np.float64)
    X_test  = test_df[feature_names].values.astype(np.float64)

    # MinMaxScaler → [0,1] required for RZ(2π×x)
    scaler  = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    le      = LabelEncoder()
    y_train = le.fit_transform(train_df["label"].values)
    y_test  = le.transform(test_df["label"].values)

    return X_train, X_test, y_train, y_test, le


def load_raw_characters(
    dataset_path: Path,
    n_chars: int,
    n_train: int,
    n_test: int = 300,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, LabelEncoder]:
    """
    First n_chars raw character indices, normalized to [0,1].
    x[i] = (ord(char) - ord('A')) / 26.0

    This is the natural input for the Z26 phase encoding —
    each value directly represents a position on the 26-letter cycle.
    Shorter ciphertexts padded with 0.5 (midpoint of alphabet).
    """
    df = pd.read_csv(dataset_path)

    train_frames, test_frames = [], []
    for label, grp in df.groupby("label"):
        grp = grp.sample(frac=1, random_state=seed)
        if len(grp) < n_train + n_test:
            raise ValueError(f"Label {label}: need {n_train+n_test}, have {len(grp)}.")
        train_frames.append(grp.iloc[:n_train])
        test_frames.append(grp.iloc[n_train: n_train + n_test])

    train_df = pd.concat(train_frames).sample(frac=1, random_state=seed)
    test_df  = pd.concat(test_frames).sample(frac=1, random_state=seed)

    def encode(frame: pd.DataFrame) -> np.ndarray:
        rows = []
        for ct in frame["ciphertext"].values:
            clean   = [c for c in str(ct).upper() if c.isalpha()][:n_chars]
            indices = [(ord(c) - ord('A')) / 26.0 for c in clean]
            indices += [0.5] * (n_chars - len(indices))
            rows.append(indices)
        return np.array(rows, dtype=np.float64)

    X_train = encode(train_df)
    X_test  = encode(test_df)

    le      = LabelEncoder()
    y_train = le.fit_transform(train_df["label"].values)
    y_test  = le.transform(test_df["label"].values)

    return X_train, X_test, y_train, y_test, le


# ---------------------------------------------------------------------------
# Single experiment runner
# ---------------------------------------------------------------------------

def run_sweep(
    dataset_path: Path,
    kernel_fn,
    n_qubits: int,
    sample_sizes: list[int],
    input_label: str,
    load_fn,
    n_landmarks: int,
    n_test: int,
    seed: int,
) -> list[dict]:
    results = []
    print(f"\n  {'n_per_class':>12}  {'n_total':>8}  "
          f"{'accuracy':>10}  {'kernel_time':>12}")
    print("  " + "-" * 50)

    for n in sample_sizes:
        X_tr, X_te, y_tr, y_te, le = load_fn(
            dataset_path, n_train=n, n_test=n_test, seed=seed
        )
        lm = min(n_landmarks, len(X_tr))
        t0 = time.time()
        K_tr, K_te = nystrom_kernel_matrix(
            kernel_fn, X_tr, X_te, n_landmarks=lm, random_seed=seed,
        )
        kernel_time = time.time() - t0

        clf = SVC(kernel="precomputed", C=1.0)
        clf.fit(K_tr, y_tr)
        acc = accuracy_score(y_te, clf.predict(K_te))

        print(f"  {n:>12}  {n*3:>8}  {acc:>10.4f}  {kernel_time:>10.1f}s")

        results.append({
            "model":        "Q5_Z26",
            "input_type":   input_label,
            "n_qubits":     n_qubits,
            "n_per_class":  n,
            "n_total":      n * 3,
            "accuracy":     acc,
            "kernel_time_s": kernel_time,
            "n_landmarks":  lm,
        })

        # Detailed report at n=100
        if n == 100:
            print(f"\n  Report at n=100:")
            print(classification_report(
                y_te, clf.predict(K_te),
                target_names=le.classes_, indent=4,
            ))

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(
    n_landmarks: int = 50,
    run_features: bool = True,
    run_raw: bool = True,
) -> None:
    dataset_path = ROOT / "data" / "fixed_key_dataset.csv"
    if not dataset_path.exists():
        print(f"ERROR: {dataset_path} not found.")
        print("Run: python experiments/data/generate_fixed_key_dataset.py")
        sys.exit(1)

    with open(ROOT / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    seed = cfg["quantum"]["random_seed"]

    sample_sizes  = [60, 100, 200]
    n_test        = 300
    all_results   = []

    print("=" * 60)
    print("Q5 Z26 Fixed-Key Experiment")
    print("=" * 60)
    print(f"  Circuit: H → RZ(Z26) → CZ(adj) → RZ(Z26) → CZ(skip-2)")
    print(f"  Landmarks: {n_landmarks}")
    print(f"  Fixed keys: Caesar+13 | Vigenere KEY | Playfair CIPHER")

    # ---- Sweep 1: Statistical features -----------------------------------
    if run_features:
        for n_feats in [8, 10, 12]:
            feature_names = TOP_FEATURES[n_feats]
            n_qubits      = n_feats

            print(f"\n{'='*60}")
            print(f"  Sweep 1 — Statistical features (top-{n_feats})")
            print(f"  {n_qubits} qubits  |  {n_feats} features")
            print(f"{'='*60}")

            circuit = build_cipher_feature_map(n_qubits)
            print(f"  Depth: {circuit.depth()}  Gates: {circuit.size()}")

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                sampler  = Sampler()
                fidelity = ComputeUncompute(sampler=sampler)
            kernel = FidelityQuantumKernel(fidelity=fidelity, feature_map=circuit)

            def kernel_fn(A, B):
                return kernel.evaluate(x_vec=A, y_vec=B)

            def load_fn(dp, n_train, n_test, seed):
                return load_statistical_features(
                    dp, feature_names, n_train, n_test, seed
                )

            results = run_sweep(
                dataset_path, kernel_fn, n_qubits,
                sample_sizes, f"statistical_top{n_feats}",
                load_fn, n_landmarks, n_test, seed,
            )
            for r in results:
                r["feature_set"] = f"top_{n_feats}_ablation"
            all_results.extend(results)

    # ---- Sweep 2: Raw characters -----------------------------------------
    if run_raw:
        n_chars  = 8
        n_qubits = n_chars

        print(f"\n{'='*60}")
        print(f"  Sweep 2 — Raw characters (first {n_chars} chars)")
        print(f"  {n_qubits} qubits  |  natural Z26 input")
        print(f"  x[i] = (ord(char) - ord('A')) / 26.0")
        print(f"{'='*60}")

        circuit = build_cipher_feature_map(n_qubits)
        print(f"  Depth: {circuit.depth()}  Gates: {circuit.size()}")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            sampler  = Sampler()
            fidelity = ComputeUncompute(sampler=sampler)
        kernel = FidelityQuantumKernel(fidelity=fidelity, feature_map=circuit)

        def kernel_fn_raw(A, B):
            return kernel.evaluate(x_vec=A, y_vec=B)

        def load_fn_raw(dp, n_train, n_test, seed):
            return load_raw_characters(dp, n_chars, n_train, n_test, seed)

        results = run_sweep(
            dataset_path, kernel_fn_raw, n_qubits,
            sample_sizes, "raw_chars_8",
            load_fn_raw, n_landmarks, n_test, seed,
        )
        for r in results:
            r["feature_set"] = f"raw_{n_chars}_chars"
        all_results.extend(results)

    # Save
    out = ROOT / cfg["paths"]["results_dir"] / "q5_fixed_key_results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    # Append to existing results if any
    if out.exists():
        existing = pd.read_csv(out)
        pd.concat([existing, pd.DataFrame(all_results)]).to_csv(out, index=False)
    else:
        pd.DataFrame(all_results).to_csv(out, index=False)

    print(f"\nSaved → {out}")

    # Summary comparison
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    df = pd.DataFrame(all_results)
    for input_type in df["input_type"].unique():
        print(f"\n  {input_type}:")
        subset = df[df["input_type"] == input_type][
            ["n_per_class", "n_qubits", "accuracy"]
        ].to_string(index=False)
        print(f"  {subset}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-landmarks",   type=int,  default=50)
    parser.add_argument("--raw-only",      action="store_true",
                        help="Skip statistical features sweep")
    parser.add_argument("--features-only", action="store_true",
                        help="Skip raw characters sweep")
    args = parser.parse_args()
    main(
        n_landmarks=args.n_landmarks,
        run_features=not args.raw_only,
        run_raw=not args.features_only,
    )