"""
experiments/quantum/train_q2_pqk.py

Q2: Projected Quantum Kernel (PQK).

Projects quantum state onto local XYZ Pauli observables per qubit,
then applies a classical RBF kernel on the projections. Avoids
exponential concentration of standard quantum kernels.

Reference: Huang et al. (2021) "Power of data in quantum machine learning"

Expected: ~68-74%.

Usage
-----
    python experiments/quantum/train_q2_pqk.py
    python experiments/quantum/train_q2_pqk.py --n-train 200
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
    save_quantum_result,
    _load_config,
)

try:
    from qiskit.circuit.library import ZZFeatureMap
    from qiskit.quantum_info import Statevector
    QISKIT_AVAILABLE = True
except ImportError:
    QISKIT_AVAILABLE = False


def compute_projected_features(
    X: np.ndarray,
    feature_map,
    n_qubits: int,
) -> np.ndarray:
    """
    For each sample: bind parameters, get statevector, compute
    single-qubit reduced density matrices, measure <X>,<Y>,<Z> per qubit.
    Returns (n_samples, n_qubits * 3).
    """
    pauli_x = np.array([[0, 1],   [1,  0]], dtype=complex)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    pauli_z = np.array([[1, 0],   [0, -1]], dtype=complex)
    paulis  = [pauli_x, pauli_y, pauli_z]

    n_samples   = len(X)
    projections = np.zeros((n_samples, n_qubits * 3))

    for i, x in enumerate(X):
        if i % 50 == 0:
            print(f"    Projecting {i}/{n_samples}...", end="\r")
        param_dict = dict(zip(feature_map.parameters, x))
        bound      = feature_map.assign_parameters(param_dict)
        sv         = Statevector(bound).data
        sv_matrix  = sv.reshape([2] * n_qubits)

        for q in range(n_qubits):
            sv_q  = np.moveaxis(sv_matrix, q, 0).reshape(2, -1)
            rho_q = sv_q @ sv_q.conj().T
            for j, pauli in enumerate(paulis):
                projections[i, q * 3 + j] = np.real(np.trace(rho_q @ pauli))

    print(f"    Projected {n_samples} samples.              ")
    return projections


def rbf_kernel(X: np.ndarray, Y: np.ndarray, gamma: float) -> np.ndarray:
    sq = (
        np.sum(X ** 2, axis=1, keepdims=True)
        - 2 * X @ Y.T
        + np.sum(Y ** 2, axis=1)
    )
    return np.exp(-gamma * sq)


def main(config_path: str = "config.yaml", n_train: int | None = None) -> None:
    if not QISKIT_AVAILABLE:
        print("ERROR: Qiskit not installed.")
        sys.exit(1)

    cfg = _load_config(config_path)
    q   = cfg["quantum"]

    n_train  = n_train or q["train_samples_per_class"]
    n_qubits = q["n_qubits"]
    pca_comp = q["pca_components"]
    seed     = q["random_seed"]
    gamma    = 1.0 / (n_qubits * 3)

    print("=" * 60)
    print("Q2: Projected Quantum Kernel (PQK)")
    print("=" * 60)
    print(f"  n_train/class={n_train}  n_qubits={n_qubits}  gamma={gamma:.4f}")

    X_train, X_test, y_train, y_test, le = load_quantum_data(
        config_path=config_path,
        n_per_class=n_train,
        pca_components=pca_comp,
        random_seed=seed,
    )

    feature_map = ZZFeatureMap(feature_dimension=n_qubits, reps=2, entanglement="full")

    print("\nProjecting training samples to XYZ observables...")
    t0      = time.time()
    P_train = compute_projected_features(X_train, feature_map, n_qubits)
    print("Projecting test samples...")
    P_test    = compute_projected_features(X_test, feature_map, n_qubits)
    proj_time = time.time() - t0
    print(f"  Projection done in {proj_time:.1f}s  shape: {P_train.shape}")

    K_train = rbf_kernel(P_train, P_train, gamma=gamma)
    K_test  = rbf_kernel(P_test,  P_train, gamma=gamma)

    print("\nFitting SVC...")
    t1  = time.time()
    clf = SVC(kernel="precomputed", C=1.0, random_state=seed)
    clf.fit(K_train, y_train)
    train_time = time.time() - t1 + proj_time

    t2     = time.time()
    y_pred = clf.predict(K_test)
    inf_ms = (time.time() - t2) / len(X_test) * 1000

    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    save_quantum_result(QuantumResult(
        model_id="Q2_PQK",
        test_accuracy=acc,
        inference_ms_per_sample=inf_ms,
        train_time_s=train_time,
        n_train=len(X_train),
        n_qubits=n_qubits,
        notes=f"PQK ZZFeatureMap reps=2 RBF gamma={gamma:.4f} XYZ projections",
    ), config_path)
    print(f"\nDone: Q2_PQK  acc={acc:.4f}  time={train_time:.0f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",  default="config.yaml")
    parser.add_argument("--n-train", type=int, default=None)
    args = parser.parse_args()
    main(config_path=args.config, n_train=args.n_train)