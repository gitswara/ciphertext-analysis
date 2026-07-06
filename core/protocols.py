"""
core/protocols.py

Abstract interfaces for every swappable component in the pipeline.
Uses typing.Protocol (structural subtyping) so implementations
don't need to inherit from anything — they just need the right methods.

Nothing in this file imports from the rest of the project.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable
import numpy as np

from core.result import CipherFamily, DecryptionQuality


# ---------------------------------------------------------------------------
# FeatureExtractor
# ---------------------------------------------------------------------------

@runtime_checkable
class FeatureExtractor(Protocol):
    """
    Converts a raw ciphertext string into a named feature dict.

    The dict keys must match the feature names listed in config.yaml.
    Values must be finite floats — no NaN, no inf.

    Implementations
    ---------------
    core.features.extractor.CryptoFeatureExtractor
        Computes all 16 statistical features (F1–F16).
    """

    def extract(self, ciphertext: str) -> dict[str, float]:
        """
        Parameters
        ----------
        ciphertext : str
            Raw ciphertext. May be upper or lower case; implementation
            must normalise to uppercase letters only internally.

        Returns
        -------
        dict[str, float]
            Feature name → value. All 16 features must be present.
            Values must be finite floats.
        """
        ...

    def extract_batch(self, ciphertexts: list[str]) -> np.ndarray:
        """
        Extract features for a list of ciphertexts.

        Returns
        -------
        np.ndarray
            Shape (n_samples, n_features). Row order matches input order.
            Column order matches the feature name list in config.yaml.
        """
        ...

    @property
    def feature_names(self) -> list[str]:
        """Ordered list of feature names. Must match config.yaml."""
        ...


# ---------------------------------------------------------------------------
# CipherClassifier
# ---------------------------------------------------------------------------

@runtime_checkable
class CipherClassifier(Protocol):
    """
    Predicts cipher family probabilities from a feature vector.

    Implementations
    ---------------
    Classical: sklearn models wrapped in ClassicalClassifier
    Quantum:   Qiskit-based models wrapped in QuantumClassifier
    """

    def predict_proba(self, features: dict[str, float]) -> dict[str, float]:
        """
        Parameters
        ----------
        features : dict[str, float]
            Named feature dict as returned by FeatureExtractor.extract().

        Returns
        -------
        dict[str, float]
            CipherFamily value → calibrated probability, summing to 1.0.
            All three families must be present as keys.
            Example: {"MONO": 0.72, "POLY": 0.18, "DIG": 0.10}
        """
        ...

    def predict_proba_batch(self, feature_matrix: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        feature_matrix : np.ndarray
            Shape (n_samples, n_features).

        Returns
        -------
        np.ndarray
            Shape (n_samples, 3). Column order: [MONO, POLY, DIG].
        """
        ...

    @property
    def backend_name(self) -> str:
        """Human-readable name for the backend, e.g. 'HGB' or 'PQK'."""
        ...


# ---------------------------------------------------------------------------
# CipherDecryptor
# ---------------------------------------------------------------------------

@runtime_checkable
class CipherDecryptor(Protocol):
    """
    Decrypts a ciphertext given a predicted cipher family.

    One concrete implementation per cipher family:
      MonoDecryptor  — Caesar family (26-shift brute force + χ² scoring)
      PolyDecryptor  — Vigenere (Friedman key-length + column frequency)
      DigraphDecryptor — Playfair (hill climbing best-effort)

    The registry in core/registry.py maps CipherFamily → CipherDecryptor.
    """

    def decrypt(
        self,
        ciphertext: str,
    ) -> tuple[str, DecryptionQuality]:
        """
        Parameters
        ----------
        ciphertext : str
            Raw ciphertext string (uppercase letters).

        Returns
        -------
        plaintext : str
            Best-effort decrypted string. Empty string on failure.
        quality : DecryptionQuality
            HIGH if confident, LOW if best-effort, FAILED if unable.
        """
        ...

    @property
    def cipher_family(self) -> CipherFamily:
        """The family this decryptor handles."""
        ...


# ---------------------------------------------------------------------------
# DictionaryValidator
# ---------------------------------------------------------------------------

@runtime_checkable
class DictionaryValidator(Protocol):
    """
    Scores a decrypted string on how English-like it is.

    Used by the pipeline to decide whether to accept the top-1 decode
    or fall back to the second-ranked prediction.

    Implementations
    ---------------
    core.validators.wordfreq_validator.WordfreqValidator
        Uses wordfreq Zipf frequency score.
    """

    def score(self, word: str) -> float:
        """
        Parameters
        ----------
        word : str
            Candidate plaintext (single word, letters only).

        Returns
        -------
        float
            Plausibility score. Higher = more English-like.
            Zipf scale: 0.0 = unknown, ~3.0 = common word, ~6.0 = very common.
        """
        ...

    @property
    def threshold(self) -> float:
        """
        Minimum score to accept a decryption as valid.
        Set in config.yaml as pipeline.validator_zipf_threshold.
        """
        ...

    def is_valid(self, word: str) -> bool:
        """Convenience: True if score(word) >= threshold."""
        ...