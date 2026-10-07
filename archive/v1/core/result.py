"""
core/result.py

Dataclasses for pipeline outputs. All fields are JSON-serializable
primitives so a future web layer can call json.dumps() directly.

Nothing in this file imports from the rest of the project.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional
import json


# ---------------------------------------------------------------------------
# Cipher family enum
# ---------------------------------------------------------------------------

class CipherFamily(str, Enum):
    """
    The three cipher families the pipeline classifies.

    Inherits from str so values serialize naturally in JSON
    and can be compared directly to string labels in the dataset.
    """
    MONO = "MONO"   # monoalphabetic substitution — Caesar family
    POLY = "POLY"   # polyalphabetic substitution — Vigenere
    DIG  = "DIG"    # digraphic substitution — Playfair


class DecryptionQuality(str, Enum):
    """
    Confidence level of the decryption step.

    HIGH  — decryptor recovered a known-structure plaintext
    LOW   — decryptor made a best-effort attempt (Playfair without key)
    FAILED — decryption was not attempted or produced garbage
    """
    HIGH   = "high"
    LOW    = "low"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# Timing breakdown
# ---------------------------------------------------------------------------

@dataclass
class TimingBreakdown:
    """
    Wall-clock time in milliseconds for each pipeline stage.
    All values are floats so they survive JSON round-trips exactly.
    """
    feature_extraction_ms: float = 0.0
    classification_ms:     float = 0.0
    decryption_ms:         float = 0.0
    validation_ms:         float = 0.0

    @property
    def total_ms(self) -> float:
        return (
            self.feature_extraction_ms
            + self.classification_ms
            + self.decryption_ms
            + self.validation_ms
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["total_ms"] = self.total_ms
        return d


# ---------------------------------------------------------------------------
# Main result object
# ---------------------------------------------------------------------------

@dataclass
class PipelineResult:
    """
    The single output type of DecryptPipeline.run().

    Designed to be:
      - JSON-serializable (all fields are str, float, bool, dict, or None)
      - Informative enough for a UI to render without further computation
      - Self-describing (includes the input ciphertext)

    Fields
    ------
    ciphertext : str
        The raw input string passed to the pipeline.

    predicted_label : CipherFamily
        The classifier's top-1 prediction.

    confidence : float
        Calibrated probability of predicted_label, in [0, 1].

    all_probabilities : dict[str, float]
        Full softmax distribution over all three classes.
        Keys are CipherFamily string values ("MONO", "POLY", "DIG").

    plaintext : str
        Best decrypted candidate. Empty string if decryption failed.

    decryption_quality : DecryptionQuality
        How confident we are in the plaintext.

    validation_score : float
        Zipf frequency score of the plaintext from wordfreq.
        Higher = more English-like. 0.0 if plaintext is empty.

    fallback_used : bool
        True if the pipeline rejected the top-1 decode and fell back
        to the second-ranked class.

    fallback_label : Optional[CipherFamily]
        The label used for the fallback decode, if fallback_used is True.

    feature_vector : dict[str, float]
        The 16 named features extracted from the ciphertext.
        Included so a UI can display the cryptanalytic signature.

    timing : TimingBreakdown
        Per-stage wall-clock timings in milliseconds.

    backend : str
        Which classifier backend was used ("classical" or "quantum").
    """

    ciphertext:          str
    predicted_label:     CipherFamily
    confidence:          float
    all_probabilities:   dict[str, float]
    plaintext:           str
    decryption_quality:  DecryptionQuality
    validation_score:    float
    fallback_used:       bool
    fallback_label:      Optional[CipherFamily]
    feature_vector:      dict[str, float]
    timing:              TimingBreakdown
    backend:             str

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Return a fully JSON-serializable dict."""
        return {
            "ciphertext":        self.ciphertext,
            "predicted_label":   self.predicted_label.value,
            "confidence":        round(self.confidence, 6),
            "all_probabilities": {
                k: round(v, 6) for k, v in self.all_probabilities.items()
            },
            "plaintext":         self.plaintext,
            "decryption_quality": self.decryption_quality.value,
            "validation_score":  round(self.validation_score, 6),
            "fallback_used":     self.fallback_used,
            "fallback_label":    (
                self.fallback_label.value if self.fallback_label else None
            ),
            "feature_vector":    {
                k: round(v, 6) for k, v in self.feature_vector.items()
            },
            "timing":            self.timing.to_dict(),
            "backend":           self.backend,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def __str__(self) -> str:
        fb = f" (fallback from {self.fallback_label.value})" if self.fallback_used else ""
        return (
            f"[{self.backend}] '{self.ciphertext}' → "
            f"{self.predicted_label.value}{fb} "
            f"(conf={self.confidence:.3f}) "
            f"→ '{self.plaintext}' "
            f"[{self.decryption_quality.value}, zipf={self.validation_score:.2f}] "
            f"{self.timing.total_ms:.1f}ms"
        )


# ---------------------------------------------------------------------------
# Factory helper — builds a failed result without going through the pipeline
# Used when the pipeline errors or input is invalid
# ---------------------------------------------------------------------------

def make_failed_result(
    ciphertext: str,
    backend: str = "unknown",
    reason: str = "pipeline error",
) -> PipelineResult:
    """
    Returns a well-formed PipelineResult indicating total failure.
    Useful for error handling in the web layer.
    """
    return PipelineResult(
        ciphertext=ciphertext,
        predicted_label=CipherFamily.MONO,      # placeholder
        confidence=0.0,
        all_probabilities={f.value: 0.0 for f in CipherFamily},
        plaintext="",
        decryption_quality=DecryptionQuality.FAILED,
        validation_score=0.0,
        fallback_used=False,
        fallback_label=None,
        feature_vector={},
        timing=TimingBreakdown(),
        backend=backend,
    )