"""
Z26-structured quantum kernel over ciphertext windows, with classical controls.

Representation
    Lag-1 differences  D_i = (c_{i+1} - c_i) mod 26  -- exactly invariant to any
    Caesar shift. A ciphertext gives windows of n consecutive differences; each
    difference becomes a phase phi = 2*pi*D/26.

Circuit U(phi) on n qubits, repeated `reps` times:
    H on all qubits
    RZ(phi_i)                         on qubit i
    RZZ(phi_i + phi_{i+1})            nearest neighbours      (entangle=True)
    RZZ(phi_i + phi_{i+2})            skip-2                  (entangle=True)
Every angle is an integer combination of Z26 phases, so U is a genuine function
on Z26^n (shifting any D_i by 26 leaves U unchanged). The H layer between
repetitions makes consecutive diagonal layers non-commuting, so the
data-dependent two-qubit phases do NOT cancel in the fidelity (the failure mode
of the earlier design).

Kernel between two ciphertexts a, b (same length):
    K(a, b) = mean over window pairs |<psi(w)|psi(w')>|^2  =  Tr(rho_a rho_b)
where rho_a is the uniform mixture of a's window states.

Controls on the identical representation and pooling:
    quantum, entangle=False  -> product state -> classical product kernel
    von Mises (cyclic RBF)   -> prod_i exp(-2*gamma*(1 - cos(phi_i - phi'_i)))
"""

from __future__ import annotations

import numpy as np

from cipherid.ciphers import to_codes

TWO_PI_26 = 2 * np.pi / 26


# ---------------------------------------------------------------------------
# Representation
# ---------------------------------------------------------------------------

def diff_windows(ciphertext: str, n: int, m: int) -> np.ndarray:
    """(m, n) int array of lag-1 difference windows, m windows evenly spaced."""
    ct = to_codes(ciphertext).astype(np.int64)
    d = (ct[1:] - ct[:-1]) % 26
    starts = np.linspace(0, len(d) - n, m).round().astype(int)
    return np.stack([d[s: s + n] for s in starts])


def windows_for(ciphertexts, n: int, m: int) -> np.ndarray:
    """(N, m, n) windows for a list of equal-length ciphertexts."""
    return np.stack([diff_windows(c, n, m) for c in ciphertexts])


# ---------------------------------------------------------------------------
# Statevector simulation (numpy), validated against Qiskit in tests
# ---------------------------------------------------------------------------

def _z_signs(n: int) -> np.ndarray:
    """(2^n, n) array of Z eigenvalues (+1 for |0>, -1 for |1>), qubit 0 = least significant bit."""
    idx = np.arange(2 ** n)
    return 1 - 2 * ((idx[:, None] >> np.arange(n)[None, :]) & 1)


def _hadamard_all(states: np.ndarray, n: int) -> np.ndarray:
    """Apply H to every qubit of a batch of states (W, 2^n) via a fast Walsh-Hadamard transform."""
    W = states.shape[0]
    s = states.reshape((W,) + (2,) * n)
    for ax in range(1, n + 1):
        a = np.take(s, 0, axis=ax)
        b = np.take(s, 1, axis=ax)
        s = np.stack([a + b, a - b], axis=ax) / np.sqrt(2)
    return s.reshape(W, 2 ** n)


def _pairs(n: int, entangle: bool) -> list[tuple[int, int]]:
    if not entangle:
        return []
    return [(i, i + 1) for i in range(n - 1)] + [(i, i + 2) for i in range(n - 2)]


def circuit_states(windows: np.ndarray, reps: int = 2, entangle: bool = True) -> np.ndarray:
    """windows: (W, n) ints in Z26 -> statevectors (W, 2^n) complex128."""
    return states_from_phases(windows * TWO_PI_26, reps, entangle)


def states_from_phases(phi: np.ndarray, reps: int = 2, entangle: bool = True) -> np.ndarray:
    """Same circuit with arbitrary real angles phi: (W, n) -> statevectors (W, 2^n)."""
    W, n = phi.shape
    z = _z_signs(n)                                              # (2^n, n)
    # diagonal phase exponent: RZ(t) = exp(-i t Z / 2), RZZ(t) = exp(-i t ZZ / 2)
    expo = -0.5 * phi @ z.T                                      # (W, 2^n)
    for i, j in _pairs(n, entangle):
        expo += -0.5 * (phi[:, i] + phi[:, j])[:, None] * (z[:, i] * z[:, j])[None, :]
    diag = np.exp(1j * expo)
    state = np.zeros((W, 2 ** n), dtype=np.complex128)
    state[:, 0] = 1.0
    for _ in range(reps):
        state = _hadamard_all(state, n) * diag
    return state


def qiskit_circuit(window: np.ndarray, reps: int = 2, entangle: bool = True):
    """The same circuit in Qiskit (for validation only)."""
    from qiskit import QuantumCircuit
    n = len(window)
    phi = window * TWO_PI_26
    qc = QuantumCircuit(n)
    for _ in range(reps):
        qc.h(range(n))
        for i in range(n):
            qc.rz(phi[i], i)
        for i, j in _pairs(n, entangle):
            qc.rzz(phi[i] + phi[j], i, j)
    return qc


# ---------------------------------------------------------------------------
# Pooled kernels
# ---------------------------------------------------------------------------

def _pool(G: np.ndarray, Na: int, Nb: int, m: int) -> np.ndarray:
    return G.reshape(Na, m, Nb, m).mean(axis=(1, 3))


def quantum_kernel(Wa: np.ndarray, Wb: np.ndarray, reps: int = 2, entangle: bool = True,
                   block: int = 64) -> np.ndarray:
    """Wa: (Na, m, n), Wb: (Nb, m, n) -> (Na, Nb) pooled fidelity kernel."""
    Na, m, n = Wa.shape
    Nb = Wb.shape[0]
    Sb = circuit_states(Wb.reshape(-1, n), reps, entangle).astype(np.complex64)
    K = np.empty((Na, Nb))
    for s in range(0, Na, block):
        Sa = circuit_states(Wa[s: s + block].reshape(-1, n), reps, entangle).astype(np.complex64)
        G = np.abs(Sa @ Sb.conj().T) ** 2
        K[s: s + block] = _pool(G, len(Sa) // m, Nb, m)
    return K


def von_mises_kernel(Wa: np.ndarray, Wb: np.ndarray, gamma: float, block: int = 64) -> np.ndarray:
    """Cyclic RBF on Z26 windows, pooled identically: prod_i exp(-2g(1 - cos(phi_i - phi'_i)))."""
    Na, m, n = Wa.shape
    Nb = Wb.shape[0]

    def emb(W):
        p = W.reshape(-1, n) * TWO_PI_26
        return np.concatenate([np.cos(p), np.sin(p)], axis=1).astype(np.float32)

    Eb = emb(Wb)
    K = np.empty((Na, Nb))
    for s in range(0, Na, block):
        Ea = emb(Wa[s: s + block])
        G = np.exp(-2 * gamma * (n - Ea @ Eb.T))
        K[s: s + block] = _pool(G, len(Ea) // m, Nb, m)
    return K


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def geometric_difference(Kc: np.ndarray, Kq: np.ndarray, lam: float = 1e-3) -> float:
    """Huang et al. (2021) regularised geometric difference g(K^C || K^Q).

    Both kernels are normalised to trace N. Small g (~1) means the classical
    kernel can match the quantum kernel's predictions on any labelling.
    """
    N = len(Kc)
    Kc = Kc * N / np.trace(Kc)
    Kq = Kq * N / np.trace(Kq)

    def sqrtm_psd(K):
        w, V = np.linalg.eigh((K + K.T) / 2)
        return (V * np.sqrt(np.clip(w, 0, None))) @ V.T

    sq, sc = sqrtm_psd(Kq), sqrtm_psd(Kc)
    inv2 = np.linalg.inv(Kc + lam * np.eye(N))
    M = sq @ sc @ inv2 @ inv2 @ sc @ sq
    return float(np.sqrt(np.linalg.norm((M + M.T) / 2, 2)))


def offdiag_variance(K: np.ndarray) -> float:
    iu = np.triu_indices(len(K), 1)
    return float(np.var(K[iu]))
