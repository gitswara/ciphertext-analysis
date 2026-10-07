"""
The v1 "receipt": the RISE-version (archive/v1) Z26 quantum kernel is a classical product kernel.

All gates after the Hadamards are diagonal (RZ, CZ) and the CZs don't depend on
the input, so they cancel in <psi(x)|psi(y)>. This checks it numerically.

    PYTHONPATH=. .venv/bin/python demo/v1_quantum_check.py
"""

import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, "archive/v1")            # the archived RISE-version code
from experiments.quantum.train_q5_cipher_map import build_cipher_feature_map  # noqa: E402
from qiskit.quantum_info import Statevector  # noqa: E402

qc, params = build_cipher_feature_map(8)
rng = np.random.default_rng(0)


def state(x):
    return Statevector(qc.assign_parameters(dict(zip(params, x)))).data


worst = 0.0
for _ in range(50):
    x, y = rng.random(8), rng.random(8)
    quantum = abs(np.vdot(state(x), state(y))) ** 2
    classical = np.prod(np.cos(2 * np.pi * (x - y)) ** 2)      # no entanglement anywhere
    worst = max(worst, abs(quantum - classical))

print("v1 quantum kernel vs a one-line classical formula")
print(f"  largest difference over 50 random pairs: {worst:.1e}")
