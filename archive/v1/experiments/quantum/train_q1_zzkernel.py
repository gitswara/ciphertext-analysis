"""
experiments/quantum/train_q1_zzkernel.py

Q1: ZZFeatureMap Quantum Kernel SVC with Nystrom approximation.

Baseline quantum kernel model. ZZFeatureMap encodes features as rotation
angles with ZZ entanglement — no domain-specific structure assumed.

Expected: ~50-65% accuracy at reduced qubit/sample counts.

Usage
-----
    python experiments/quantum/train_q1_zzkernel.py
    python experiments/quantum/train_q1_zzkernel.py --n-train 200 --n-landmarks 50
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ROOT = Path(__file__).resolve().parents[2]

from experiments.quantum._quantum_utils import (
    QuantumResult,
    load_quantum_data,
    nystrom_kernel_matrix,
    save_quantum_result,
    _load_config,
)

try:
    from qiskit.circuit.library import ZZFeatureMap
    from qiskit_machine_learning.kernels import FidelityQuantumKernel
    from qiskit_algorithms.state_fidelities import ComputeUncompute
    import warnings
    from qiskit.primitives import Sampler    
    QISKIT_AVAILABLE = True
except ImportError:
    QISKIT_AVAILABLE = False


def main(
    config_path: str = "config.yaml",
    n_train: int | None = None,
    n_landmarks: int | None = None,
) -> None:
    if not QISKIT_AVAILABLE:
        print("ERROR: Qiskit not installed.")
        sys.exit(1)

    cfg = _load_config(config_path)
    q   = cfg["quantum"]

    n_train     = n_train     or q["train_samples_per_class"]
    n_landmarks = n_landmarks or q["nystrom_landmarks"]
    n_qubits    = q["n_qubits"]
    pca_comp    = q["pca_components"]
    seed        = q["random_seed"]

    print("=" * 60)
    print("Q1: ZZFeatureMap Quantum Kernel SVC")
    print("=" * 60)
    print(f"  n_train/class={n_train}  n_qubits={n_qubits}  landmarks={n_landmarks}")
    print(f"  Total kernel evals: ~{n_landmarks**2 + n_train*3*n_landmarks:,}")

    X_train, X_test, y_train, y_test, le = load_quantum_data(
        config_path=config_path,
        n_per_class=n_train,
        pca_components=pca_comp,
        random_seed=seed,
    )

    print("\nBuilding ZZFeatureMap kernel...")
    feature_map = ZZFeatureMap(feature_dimension=n_qubits, reps=2, entanglement="full")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        sampler  = Sampler()
        fidelity = ComputeUncompute(sampler=sampler)
    kernel = FidelityQuantumKernel(fidelity=fidelity, feature_map=feature_map)
    
    def kernel_fn(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        return kernel.evaluate(x_vec=A, y_vec=B)

    print("\nComputing Nystrom kernel matrices...")
    t0 = time.time()
    K_train, K_test = nystrom_kernel_matrix(
        kernel_fn, X_train, X_test,
        n_landmarks=n_landmarks, random_seed=seed,
    )
    kernel_time = time.time() - t0
    print(f"  Done in {kernel_time:.1f}s")

    print("\nFitting SVC...")
    t1  = time.time()
    clf = SVC(kernel="precomputed", C=1.0, random_state=seed)
    clf.fit(K_train, y_train)
    train_time = time.time() - t1 + kernel_time

    t2     = time.time()
    y_pred = clf.predict(K_test)
    inf_ms = (time.time() - t2) / len(X_test) * 1000

    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    save_quantum_result(QuantumResult(
        model_id="Q1_ZZKernel",
        test_accuracy=acc,
        inference_ms_per_sample=inf_ms,
        train_time_s=train_time,
        n_train=len(X_train),
        n_qubits=n_qubits,
        notes=f"ZZFeatureMap reps=2 full entanglement Nystrom={n_landmarks}",
    ), config_path)
    print(f"\nDone: Q1_ZZKernel  acc={acc:.4f}  time={train_time:.0f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",      default="config.yaml")
    parser.add_argument("--n-train",     type=int, default=None)
    parser.add_argument("--n-landmarks", type=int, default=None)
    args = parser.parse_args()
    main(
        config_path=args.config,
        n_train=args.n_train,
        n_landmarks=args.n_landmarks,
    )