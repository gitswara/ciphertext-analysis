"""
experiments/quantum/train_q4_efficientsu2.py

Q4: EfficientSU2 Variational Quantum Classifier + Barren Plateau Diagnostics.

ZZFeatureMap (data encoding) + EfficientSU2 (hardware-efficient ansatz).
Includes gradient variance measurement to diagnose barren plateaus.

Reference: McClean et al. (2018) "Barren plateaus in quantum neural network
training landscapes"

Usage
-----
    python experiments/quantum/train_q4_efficientsu2.py
    python experiments/quantum/train_q4_efficientsu2.py --diagnose-only
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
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
    from qiskit.circuit.library import ZZFeatureMap, EfficientSU2
    from qiskit.primitives import StatevectorSampler as Sampler
    from qiskit.primitives import StatevectorEstimator as Estimator
    from qiskit.quantum_info import SparsePauliOp
    from qiskit_machine_learning.neural_networks import SamplerQNN
    from qiskit_machine_learning.connectors import TorchConnector
    import torch
    import torch.nn as nn
    import torch.optim as optim
    QISKIT_AVAILABLE = True
except ImportError:
    try:
        from qiskit.circuit.library import ZZFeatureMap, EfficientSU2
        from qiskit.primitives import Sampler, Estimator
        from qiskit.quantum_info import SparsePauliOp
        from qiskit_machine_learning.neural_networks import SamplerQNN
        from qiskit_machine_learning.connectors import TorchConnector
        import torch
        import torch.nn as nn
        import torch.optim as optim
        QISKIT_AVAILABLE = True
    except ImportError:
        QISKIT_AVAILABLE = False


def build_vqc_circuit(n_qubits: int, reps: int = 2):
    feature_map = ZZFeatureMap(feature_dimension=n_qubits, reps=1)
    ansatz      = EfficientSU2(num_qubits=n_qubits, reps=reps, entanglement="linear")
    full        = feature_map.compose(ansatz)
    return full, feature_map.parameters, ansatz.parameters


def measure_gradient_variance(circuit, input_params, weight_params, X_sample, n_seeds=20):
    """Finite-difference gradient variance — barren plateau diagnostic."""
    try:
        from qiskit.primitives import StatevectorEstimator as Est
    except ImportError:
        from qiskit.primitives import Estimator as Est

    observable = SparsePauliOp("Z" * circuit.num_qubits)
    estimator  = Est()
    rng        = np.random.default_rng(42)
    grad_norms = []

    for _ in range(n_seeds):
        weights       = rng.uniform(-np.pi, np.pi, len(weight_params))
        weights_plus  = weights.copy(); weights_plus[0]  += 0.01
        weights_minus = weights.copy(); weights_minus[0] -= 0.01
        x_sample      = X_sample[0]

        def eval_circuit(w):
            param_dict = {p: float(v) for p, v in zip(input_params, x_sample)}
            param_dict.update({p: float(v) for p, v in zip(weight_params, w)})
            bound  = circuit.assign_parameters(param_dict)
            result = estimator.run([bound], [observable]).result()
            return result.values[0]

        try:
            grad = (eval_circuit(weights_plus) - eval_circuit(weights_minus)) / 0.02
            grad_norms.append(abs(grad))
        except Exception:
            grad_norms.append(0.0)

    return {
        "mean_grad": float(np.mean(grad_norms)),
        "std_grad":  float(np.std(grad_norms)),
        "var_grad":  float(np.var(grad_norms)),
    }


def main(
    config_path: str = "config.yaml",
    n_train: int | None = None,
    n_epochs: int = 25,
    diagnose_only: bool = False,
) -> None:
    if not QISKIT_AVAILABLE:
        print("ERROR: Qiskit / PyTorch not installed.")
        sys.exit(1)

    cfg = _load_config(config_path)
    q   = cfg["quantum"]

    n_train  = n_train or q["train_samples_per_class"]
    n_qubits = q["n_qubits"]
    pca_comp = q["pca_components"]
    seed     = q["random_seed"]

    torch.manual_seed(seed)
    np.random.seed(seed)

    print("=" * 60)
    print("Q4: EfficientSU2 VQC + Barren Plateau Diagnostics")
    print("=" * 60)

    X_train, X_test, y_train, y_test, le = load_quantum_data(
        config_path=config_path,
        n_per_class=n_train,
        pca_components=pca_comp,
        random_seed=seed,
    )
    n_classes = len(le.classes_)

    print("\nBuilding EfficientSU2 circuit...")
    circuit, input_params, weight_params = build_vqc_circuit(n_qubits=n_qubits, reps=2)
    print(f"  Depth: {circuit.depth()}  Trainable params: {len(weight_params)}")

    print("\nRunning barren plateau diagnostics (20 seeds)...")
    bp = measure_gradient_variance(circuit, input_params, weight_params, X_train[:5])
    print(f"  Gradient mean:     {bp['mean_grad']:.6f}")
    print(f"  Gradient variance: {bp['var_grad']:.6f}")
    if bp["var_grad"] < 1e-6:
        print("  WARNING: Barren plateau likely — training may not converge.")
    else:
        print("  Gradient variance healthy — circuit appears trainable.")

    if diagnose_only:
        print("\nDiagnose-only mode — skipping training.")
        return

    try:
        sampler = Sampler()
    except Exception:
        from qiskit.primitives import Sampler as FallbackSampler
        sampler = FallbackSampler()

    qnn = SamplerQNN(
        circuit=circuit,
        input_params=list(input_params),
        weight_params=list(weight_params),
        interpret=lambda x: x % n_classes,
        output_shape=n_classes,
        sampler=sampler,
    )

    model     = TorchConnector(qnn, initial_weights=torch.zeros(len(weight_params)))
    optimizer = optim.Adam([model.weight], lr=0.005)
    criterion = nn.CrossEntropyLoss()

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    X_test_t  = torch.tensor(X_test,  dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)

    print(f"\nTraining for {n_epochs} epochs...")
    t0         = time.time()
    batch_size = 16

    for epoch in range(n_epochs):
        model.train()
        perm       = torch.randperm(len(X_train_t))
        epoch_loss = 0.0
        n_batches  = 0

        for i in range(0, len(X_train_t), batch_size):
            idx = perm[i:i + batch_size]
            optimizer.zero_grad()
            loss = criterion(model(X_train_t[idx]), y_train_t[idx])
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches  += 1

        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1:3d}/{n_epochs}  "
                  f"loss={epoch_loss/n_batches:.4f}")

    train_time = time.time() - t0

    model.eval()
    t1 = time.time()
    with torch.no_grad():
        y_pred = model(X_test_t).argmax(dim=1).numpy()
    inf_ms = (time.time() - t1) / len(X_test) * 1000

    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    save_quantum_result(QuantumResult(
        model_id="Q4_EfficientSU2",
        test_accuracy=acc,
        inference_ms_per_sample=inf_ms,
        train_time_s=train_time,
        n_train=len(X_train),
        n_qubits=n_qubits,
        notes=(
            f"EfficientSU2 reps=2 epochs={n_epochs} "
            f"grad_var={bp['var_grad']:.2e} "
            f"barren={'YES' if bp['var_grad'] < 1e-6 else 'NO'}"
        ),
    ), config_path)
    print(f"\nDone: Q4_EfficientSU2  acc={acc:.4f}  time={train_time:.0f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",        default="config.yaml")
    parser.add_argument("--n-train",       type=int,  default=None)
    parser.add_argument("--epochs",        type=int,  default=25)
    parser.add_argument("--diagnose-only", action="store_true")
    args = parser.parse_args()
    main(config_path=args.config, n_train=args.n_train,
         n_epochs=args.epochs, diagnose_only=args.diagnose_only)