"""
experiments/quantum/train_q3_reuploading.py

Q3: Data Re-uploading Quantum Neural Network.

Interleaves data encoding with trainable rotations across L layers.
Uses TorchConnector for PyTorch autograd training.

Reference: Perez-Salinas et al. (2020) "Data re-uploading for a universal
quantum classifier"

Expected: ~62-70%.

Usage
-----
    python experiments/quantum/train_q3_reuploading.py
    python experiments/quantum/train_q3_reuploading.py --layers 3 --epochs 50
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
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    from qiskit.primitives import StatevectorEstimator as Estimator
    from qiskit.quantum_info import SparsePauliOp
    from qiskit_machine_learning.neural_networks import EstimatorQNN
    from qiskit_machine_learning.connectors import TorchConnector
    import torch
    import torch.nn as nn
    import torch.optim as optim
    QISKIT_AVAILABLE = True
except ImportError:
    try:
        from qiskit import QuantumCircuit
        from qiskit.circuit import ParameterVector
        from qiskit.primitives import Estimator
        from qiskit.quantum_info import SparsePauliOp
        from qiskit_machine_learning.neural_networks import EstimatorQNN
        from qiskit_machine_learning.connectors import TorchConnector
        import torch
        import torch.nn as nn
        import torch.optim as optim
        QISKIT_AVAILABLE = True
    except ImportError:
        QISKIT_AVAILABLE = False


def build_reuploading_circuit(n_qubits: int, n_layers: int, n_features: int):
    x       = ParameterVector('x', n_features)
    weights = ParameterVector('w', n_qubits * n_layers * 2)
    qc      = QuantumCircuit(n_qubits)

    for i in range(n_qubits):
        qc.h(i)

    w_idx = 0
    for layer in range(n_layers):
        for i in range(n_qubits):
            qc.ry(x[(layer * n_qubits + i) % n_features], i)
        for i in range(n_qubits):
            qc.rz(weights[w_idx],     i)
            qc.ry(weights[w_idx + 1], i)
            w_idx += 2
        for i in range(n_qubits - 1):
            qc.cx(i, i + 1)
        if n_qubits > 2:
            qc.cx(n_qubits - 1, 0)

    return qc, x, weights


class ReuploadingClassifier(nn.Module):
    def __init__(self, qnn, n_classes: int = 3):
        super().__init__()
        self.qnn    = TorchConnector(qnn)
        self.linear = nn.Linear(qnn.output_shape[0], n_classes)

    def forward(self, x):
        return self.linear(self.qnn(x))


def main(
    config_path: str = "config.yaml",
    n_train: int | None = None,
    n_layers: int = 3,
    n_epochs: int = 30,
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
    print("Q3: Data Re-uploading QNN")
    print("=" * 60)
    print(f"  n_train/class={n_train}  n_qubits={n_qubits}  "
          f"layers={n_layers}  epochs={n_epochs}")

    X_train, X_test, y_train, y_test, le = load_quantum_data(
        config_path=config_path,
        n_per_class=n_train,
        pca_components=pca_comp,
        random_seed=seed,
    )
    n_classes = len(le.classes_)

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    X_test_t  = torch.tensor(X_test,  dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)

    print("\nBuilding re-uploading circuit...")
    circuit, x_params, w_params = build_reuploading_circuit(n_qubits, n_layers, pca_comp)
    print(f"  Depth: {circuit.depth()}  Params: {len(w_params)}")

    observables = [
        SparsePauliOp("I" * (n_qubits - 1 - i) + "Z" + "I" * i)
        for i in range(n_qubits)
    ]

    try:
        estimator = Estimator()
    except Exception:
        from qiskit.primitives import Estimator as FallbackEstimator
        estimator = FallbackEstimator()

    qnn = EstimatorQNN(
        circuit=circuit,
        observables=observables,
        input_params=x_params.params,
        weight_params=w_params.params,
        estimator=estimator,
    )

    model     = ReuploadingClassifier(qnn, n_classes=n_classes)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    print(f"\nTraining for {n_epochs} epochs...")
    t0         = time.time()
    batch_size = 32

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
            model.eval()
            with torch.no_grad():
                tr_acc = accuracy_score(y_train, model(X_train_t).argmax(dim=1).numpy())
            print(f"  Epoch {epoch+1:3d}/{n_epochs}  "
                  f"loss={epoch_loss/n_batches:.4f}  train_acc={tr_acc:.4f}")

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
        model_id="Q3_Reuploading",
        test_accuracy=acc,
        inference_ms_per_sample=inf_ms,
        train_time_s=train_time,
        n_train=len(X_train),
        n_qubits=n_qubits,
        notes=f"Re-uploading layers={n_layers} epochs={n_epochs} lr=0.01",
    ), config_path)
    print(f"\nDone: Q3_Reuploading  acc={acc:.4f}  time={train_time:.0f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",  default="config.yaml")
    parser.add_argument("--n-train", type=int, default=None)
    parser.add_argument("--layers",  type=int, default=3)
    parser.add_argument("--epochs",  type=int, default=30)
    args = parser.parse_args()
    main(config_path=args.config, n_train=args.n_train,
         n_layers=args.layers, n_epochs=args.epochs)