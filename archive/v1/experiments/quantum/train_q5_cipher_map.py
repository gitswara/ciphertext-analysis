"""
experiments/quantum/train_q5_cipher_map.py

Q5: Cipher-Structured Z26 Quantum Feature Map (Novel Contribution).

Encodes raw ciphertext characters as phase rotations on Z26, exploiting
the algebraic structure of the cipher families directly in the circuit:

  Caesar   -> Z26 group rotation   -> detected by phase encoding
  Playfair -> bigram substitution  -> detected by CZ(i, i+1)
  Vigenere -> periodic Caesar      -> detected by CZ(i, i+2)

Unlike Q1-Q4, bypasses ALL statistical feature engineering.
Input is raw character indices normalised to [0,1], not PCA components.

Circuit: H -> RZ(2pi*x) -> CZ(adjacent) -> RZ(2pi*x) -> CZ(skip-2)

Usage
-----
    python experiments/quantum/train_q5_cipher_map.py
    python experiments/quantum/train_q5_cipher_map.py --low-data
    python experiments/quantum/train_q5_cipher_map.py --n-train 200 --n-landmarks 30
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ROOT = Path(__file__).resolve().parents[2]

from experiments.quantum._quantum_utils import (
    QuantumResult,
    load_raw_data,
    nystrom_kernel_matrix,
    save_quantum_result,
    _load_config,
)

try:
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    from qiskit_algorithms.state_fidelities import ComputeUncompute
    from qiskit_machine_learning.kernels import FidelityQuantumKernel
    from qiskit.primitives import Sampler   # V1 — required by ComputeUncompute
    QISKIT_AVAILABLE = True
except ImportError:
    QISKIT_AVAILABLE = False


# ---------------------------------------------------------------------------
# Circuit
# ---------------------------------------------------------------------------

def build_cipher_feature_map(n_chars: int = 8):
    """
    Z26 cipher-structured quantum feature map.

    Layer 1: H           — uniform superposition
    Layer 2: RZ(2pi*x)   — Z26 phase encoding (letter -> point on unit circle)
    Layer 3: CZ(i, i+1)  — bigram entanglement (Playfair pair structure)
    Layer 4: RZ(2pi*x)   — second Z26 encoding (re-uploading)
    Layer 5: CZ(i, i+2)  — skip-2 entanglement (Vigenere period-2 structure)
    """
    x  = ParameterVector('x', n_chars)
    qc = QuantumCircuit(n_chars)

    for i in range(n_chars):
        qc.h(i)
    for i in range(n_chars):
        qc.rz(2 * np.pi * x[i], i)
    for i in range(n_chars - 1):
        qc.cz(i, i + 1)
    for i in range(n_chars):
        qc.rz(2 * np.pi * x[i], i)
    for i in range(0, n_chars - 2, 2):
        qc.cz(i, i + 2)

    return qc, x


# ---------------------------------------------------------------------------
# Low-data experiment — key RISE result
# ---------------------------------------------------------------------------

def low_data_experiment(
    X_train, X_test, y_train, y_test,
    kernel_fn, config_path, n_qubits,
) -> None:
    """
    Train Q5 and HGB at progressively smaller sample sizes.
    The crossover point is the primary RISE finding.
    """
    sample_sizes = [s for s in [50, 100, 200, 500, 1000, 2000, 3000]
                    if s * 3 <= len(X_train)]

    print("\n" + "=" * 60)
    print("Low-data regime: Q5 vs HGB")
    print("=" * 60)
    print(f"  {'n_per_class':>12}  {'Q5_acc':>8}  {'HGB_acc':>8}  {'advantage':>10}")
    print("  " + "-" * 45)

    for n in sample_sizes:
        idx = np.concatenate([
            np.where(y_train == label)[0][:n]
            for label in np.unique(y_train)
        ])
        X_sub = X_train[idx]
        y_sub = y_train[idx]

        K_tr, K_te = nystrom_kernel_matrix(
            kernel_fn, X_sub, X_test,
            n_landmarks=min(30, len(X_sub)),
        )
        clf_q5 = SVC(kernel="precomputed", C=1.0)
        clf_q5.fit(K_tr, y_sub)
        acc_q5 = accuracy_score(y_test, clf_q5.predict(K_te))

        clf_hgb = HistGradientBoostingClassifier(random_state=42)
        clf_hgb.fit(X_sub, y_sub)
        acc_hgb = accuracy_score(y_test, clf_hgb.predict(X_test))

        adv = acc_q5 - acc_hgb
        print(f"  {n:>12}  {acc_q5:>8.4f}  {acc_hgb:>8.4f}  {adv:>+10.4f}")

        save_quantum_result(QuantumResult(
            model_id=f"Q5_LowData_n{n}",
            test_accuracy=acc_q5,
            inference_ms_per_sample=0.0,
            train_time_s=0.0,
            n_train=len(X_sub),
            n_qubits=n_qubits,
            notes=f"low-data n_per_class={n} HGB_acc={acc_hgb:.4f}",
        ), config_path)

    print("\n  Note: HGB uses Z26-encoded input (same as Q5), not statistical features.")
    print("  Cross-reference classical_results.csv for full comparison.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(
    config_path: str = "config.yaml",
    n_train: int | None = None,
    n_landmarks: int | None = None,
    n_chars: int = 8,
    run_low_data: bool = False,
    save_model: bool = True,
) -> None:
    if not QISKIT_AVAILABLE:
        print("ERROR: Qiskit not installed.")
        sys.exit(1)

    cfg = _load_config(config_path)
    q   = cfg["quantum"]

    n_train     = n_train     or q["train_samples_per_class"]
    n_landmarks = n_landmarks or q["nystrom_landmarks"]
    seed        = q["random_seed"]

    print("=" * 60)
    print("Q5: Cipher-Structured Z26 Quantum Feature Map")
    print("=" * 60)
    print(f"  n_train/class={n_train}  n_chars(qubits)={n_chars}  "
          f"landmarks={n_landmarks}")
    print(f"  Input: raw character indices (no PCA, no statistical features)")
    print(f"  Circuit: H -> RZ(Z26) -> CZ(adj) -> RZ(Z26) -> CZ(skip-2)")

    X_train, X_test, y_train, y_test, le = load_raw_data(
        config_path=config_path,
        n_per_class=n_train,
        n_chars=n_chars,
        random_seed=seed,
    )

    print("\nBuilding cipher-structured feature map...")
    circuit, x_params = build_cipher_feature_map(n_chars=n_chars)
    print(f"  Depth: {circuit.depth()}  Gates: {circuit.size()}")

    # Use V1 Sampler — ComputeUncompute requires BaseSamplerV1
    # StatevectorSampler (V2) is incompatible with qiskit_algorithms 0.3.1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        sampler  = Sampler()
        fidelity = ComputeUncompute(sampler=sampler)

    kernel = FidelityQuantumKernel(fidelity=fidelity, feature_map=circuit)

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
    clf = SVC(kernel="precomputed", C=1.0, random_state=seed, probability=True)
    clf.fit(K_train, y_train)
    train_time = time.time() - t1 + kernel_time

    t2     = time.time()
    y_pred = clf.predict(K_test)
    inf_ms = (time.time() - t2) / len(X_test) * 1000

    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    save_quantum_result(QuantumResult(
        model_id="Q5_CipherMap",
        test_accuracy=acc,
        inference_ms_per_sample=inf_ms,
        train_time_s=train_time,
        n_train=len(X_train),
        n_qubits=n_chars,
        notes=f"Z26 cipher map {n_chars} qubits raw char input Nystrom={n_landmarks}",
    ), config_path)
    print(f"\nDone: Q5_CipherMap  acc={acc:.4f}  time={train_time:.0f}s")

    # ---- Save model bundle for pipeline use --------------------------------
    if save_model:
        try:
            from experiments.quantum._quantum_classifier_wrapper import (
                QuantumClassifierWrapper,
            )
            model_path = ROOT / cfg["paths"]["models_dir"] / "quantum" / "best_model.pkl"
            wrapper    = QuantumClassifierWrapper.from_q5(
                model=clf,
                X_train=X_train,
                kernel_fn=kernel_fn,
                n_chars=n_chars,
            )
            wrapper.save(model_path)
            print(f"Quantum model saved -> {model_path}")
            print("Use PipelineFactory.build('quantum') to load.")
        except Exception as e:
            print(f"WARNING: Could not save quantum model bundle: {e}")

    # ---- Optional low-data regime experiment -------------------------------
    if run_low_data:
        low_data_experiment(
            X_train, X_test, y_train, y_test,
            kernel_fn, config_path, n_chars,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",       default="config.yaml")
    parser.add_argument("--n-train",      type=int,  default=None)
    parser.add_argument("--n-landmarks",  type=int,  default=None)
    parser.add_argument("--n-chars",      type=int,  default=8)
    parser.add_argument("--low-data",     action="store_true")
    parser.add_argument("--no-save",      action="store_true",
                        help="Skip saving model bundle")
    args = parser.parse_args()
    main(
        config_path=args.config,
        n_train=args.n_train,
        n_landmarks=args.n_landmarks,
        n_chars=args.n_chars,
        run_low_data=args.low_data,
        save_model=not args.no_save,
    )