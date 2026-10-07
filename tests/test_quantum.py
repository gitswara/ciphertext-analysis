import numpy as np
import pytest

from cipherid.quantum import circuit_states, qiskit_circuit, quantum_kernel, von_mises_kernel


def _fidelity_kernel(states):
    return np.abs(states @ states.conj().T) ** 2


@pytest.mark.parametrize("entangle", [True, False])
def test_matches_qiskit(entangle):
    from qiskit.quantum_info import Statevector
    rng = np.random.default_rng(0)
    for _ in range(5):
        w = rng.integers(0, 26, size=6)
        ours = circuit_states(w[None, :], entangle=entangle)[0]
        ref = Statevector(qiskit_circuit(w, entangle=entangle)).data
        assert abs(abs(np.vdot(ours, ref)) - 1) < 1e-9          # equal up to global phase


def test_z26_periodicity():
    rng = np.random.default_rng(1)
    w = rng.integers(0, 26, size=(4, 8))
    a = circuit_states(w)
    b = circuit_states(w + 26 * rng.integers(-3, 4, size=w.shape))
    assert np.allclose(np.abs(np.sum(a.conj() * b, axis=1)), 1)


def test_entangled_kernel_is_not_a_product_kernel():
    """Guard against the earlier failure: the entangled kernel must differ from
    the no-entanglement (product) kernel, and must not factorise over qubits."""
    rng = np.random.default_rng(2)
    W = rng.integers(0, 26, size=(60, 8))
    Kq = _fidelity_kernel(circuit_states(W, entangle=True))
    Kp = _fidelity_kernel(circuit_states(W, entangle=False))
    assert np.abs(Kq - Kp).max() > 0.1
    # a product kernel satisfies K(x,y) = prod_i k_i(x_i, y_i); test multiplicativity on
    # pairs that differ in disjoint coordinate sets: K(x,z)K(z,z) == K(x,z')K(z',z) fails generically
    x = rng.integers(0, 26, size=8)
    y = x.copy(); y[:4] = rng.integers(0, 26, size=4)          # differs on first half
    z = x.copy(); z[4:] = rng.integers(0, 26, size=4)          # differs on second half
    yz = y.copy(); yz[4:] = z[4:]                              # differs on both halves
    S = circuit_states(np.stack([x, y, z, yz]))
    K = _fidelity_kernel(S)
    Sp = circuit_states(np.stack([x, y, z, yz]), entangle=False)
    Kp = _fidelity_kernel(Sp)
    assert np.isclose(Kp[0, 3], Kp[0, 1] * Kp[0, 2])             # product kernel factorises
    assert not np.isclose(K[0, 3], K[0, 1] * K[0, 2], atol=1e-3)  # entangled kernel does not


def test_pooled_kernels_psd_and_shapes():
    rng = np.random.default_rng(3)
    Wa = rng.integers(0, 26, size=(10, 5, 6))
    for K in [quantum_kernel(Wa, Wa), von_mises_kernel(Wa, Wa, gamma=0.5)]:
        assert K.shape == (10, 10)
        assert np.allclose(K, K.T, atol=1e-5)
        assert np.linalg.eigvalsh(K).min() > -1e-5
