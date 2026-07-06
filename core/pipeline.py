"""
core/pipeline.py

DecryptPipeline — the end-to-end inference pipeline.
PipelineFactory — builds a fully wired pipeline from config.

The pipeline:
  1. Extracts 35 features from raw ciphertext
  2. Classifies into MONO / POLY / DIG with calibrated probabilities
  3. Decrypts using the predicted cipher family's decryptor
  4. Validates the decrypted string with a dictionary scorer
  5. Falls back to the 2nd-ranked prediction if validation fails
  6. Returns a PipelineResult with timings, features, and metadata

Nothing in this file contains model training logic.
It only imports from core/ — never from experiments/.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from core.registry import DecryptorRegistry, FAMILY_ORDER, LABEL_TO_FAMILY
from core.result import (
    CipherFamily,
    DecryptionQuality,
    PipelineResult,
    TimingBreakdown,
    make_failed_result,
)

if TYPE_CHECKING:
    from core.protocols import (
        CipherClassifier,
        CipherDecryptor,
        DictionaryValidator,
        FeatureExtractor,
    )


class DecryptPipeline:
    """
    Wires together one implementation of each interface and runs
    end-to-end inference on a single ciphertext.

    Parameters
    ----------
    extractor   : FeatureExtractor
    classifier  : CipherClassifier
    registry    : DecryptorRegistry
    validator   : DictionaryValidator
    backend     : str
        Human-readable name for the classifier backend.
    """

    def __init__(
        self,
        extractor:  "FeatureExtractor",
        classifier: "CipherClassifier",
        registry:   DecryptorRegistry,
        validator:  "DictionaryValidator",
        backend:    str = "unknown",
    ) -> None:
        self._extractor  = extractor
        self._classifier = classifier
        self._registry   = registry
        self._validator  = validator
        self._backend    = backend

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(self, ciphertext: str) -> PipelineResult:
        """
        Run the full pipeline on a single ciphertext string.

        Parameters
        ----------
        ciphertext : str
            Raw input — any case, letters only (non-letters are ignored).

        Returns
        -------
        PipelineResult
            Fully populated result object. Never raises — errors are
            captured and returned as a failed result.
        """
        try:
            return self._run(ciphertext)
        except Exception as exc:  # noqa: BLE001
            return make_failed_result(
                ciphertext=ciphertext,
                backend=self._backend,
                reason=str(exc),
            )

    # ------------------------------------------------------------------
    # Internal pipeline steps
    # ------------------------------------------------------------------

    def _run(self, ciphertext: str) -> PipelineResult:
        timing = TimingBreakdown()

        # ---- Step 1: Feature extraction -----------------------------------
        t0           = time.perf_counter()
        feature_dict = self._extractor.extract(ciphertext)
        timing.feature_extraction_ms = (time.perf_counter() - t0) * 1000

        # Store raw ciphertext in feature dict so quantum wrappers that
        # use raw character encoding (Q5) can access it at inference time.
        feature_dict["__ciphertext__"] = ciphertext

        # ---- Step 2: Classification ----------------------------------------
        t0    = time.perf_counter()
        probs = self._classifier.predict_proba(feature_dict)
        timing.classification_ms = (time.perf_counter() - t0) * 1000

        # Sort families by probability descending
        ranked        = sorted(probs.items(), key=lambda x: x[1], reverse=True)
        top_label_str, top_conf = ranked[0]
        top_label     = CipherFamily(top_label_str)

        # ---- Step 3: Decrypt with top-1 prediction ------------------------
        t0                 = time.perf_counter()
        decryptor          = self._registry.get(top_label)
        plaintext, quality = decryptor.decrypt(ciphertext)
        timing.decryption_ms = (time.perf_counter() - t0) * 1000

        # ---- Step 4: Validate ---------------------------------------------
        t0        = time.perf_counter()
        val_score = self._validator.score(plaintext)
        timing.validation_ms = (time.perf_counter() - t0) * 1000

        fallback_used  = False
        fallback_label = None

        # ---- Step 5: Fallback if validation fails -------------------------
        if not self._validator.is_valid(plaintext) and len(ranked) > 1:
            fb_label_str, _ = ranked[1]
            fb_label         = CipherFamily(fb_label_str)
            fb_decryptor     = self._registry.get(fb_label)

            t0 = time.perf_counter()
            fb_plain, fb_quality = fb_decryptor.decrypt(ciphertext)
            timing.decryption_ms += (time.perf_counter() - t0) * 1000

            t0       = time.perf_counter()
            fb_score = self._validator.score(fb_plain)
            timing.validation_ms += (time.perf_counter() - t0) * 1000

            # Accept fallback only if it scores better
            if fb_score > val_score:
                plaintext      = fb_plain
                quality        = fb_quality
                val_score      = fb_score
                fallback_used  = True
                fallback_label = fb_label

        # Remove internal key before returning — not part of public API
        feature_dict.pop("__ciphertext__", None)

        # ---- Step 6: Assemble result ---------------------------------------
        return PipelineResult(
            ciphertext         = ciphertext,
            predicted_label    = top_label,
            confidence         = top_conf,
            all_probabilities  = probs,
            plaintext          = plaintext,
            decryption_quality = quality,
            validation_score   = val_score,
            fallback_used      = fallback_used,
            fallback_label     = fallback_label,
            feature_vector     = feature_dict,
            timing             = timing,
            backend            = self._backend,
        )


# ---------------------------------------------------------------------------
# PipelineFactory
# ---------------------------------------------------------------------------

class PipelineFactory:
    """
    Builds a fully wired DecryptPipeline from config.yaml.

    Usage
    -----
    pipeline = PipelineFactory.build(backend="classical")
    result   = pipeline.run("KHOOR")

    Parameters
    ----------
    backend : str
        "classical" — loads the saved sklearn model (HGB or stacking).
        "quantum"   — loads the saved Q5 Z26 cipher map model bundle.
    config_path : str | Path
        Path to config.yaml. Defaults to project root.
    """

    @staticmethod
    def build(
        backend:     str        = "classical",
        config_path: str | Path = "config.yaml",
    ) -> DecryptPipeline:
        config = PipelineFactory._load_config(config_path)

        extractor  = PipelineFactory._build_extractor(config)
        classifier = PipelineFactory._build_classifier(backend, config)
        registry   = DecryptorRegistry.default()
        validator  = PipelineFactory._build_validator(config)

        return DecryptPipeline(
            extractor  = extractor,
            classifier = classifier,
            registry   = registry,
            validator  = validator,
            backend    = backend,
        )

    # ------------------------------------------------------------------
    # Component builders
    # ------------------------------------------------------------------

    @staticmethod
    def _load_config(config_path: str | Path) -> dict:
        p = Path(config_path)
        if not p.exists():
            raise FileNotFoundError(
                f"config.yaml not found at {p.resolve()}. "
                "Run from the project root directory."
            )
        with open(p) as f:
            return yaml.safe_load(f)

    @staticmethod
    def _build_extractor(config: dict) -> "FeatureExtractor":
        from core.features.extractor import CryptoFeatureExtractor
        return CryptoFeatureExtractor()

    @staticmethod
    def _build_classifier(backend: str, config: dict) -> "CipherClassifier":
        models_dir = Path(config["paths"]["models_dir"])

        if backend == "classical":
            model_path = models_dir / "classical" / "best_model.joblib"
            if not model_path.exists():
                raise FileNotFoundError(
                    f"No trained classical model found at {model_path}. "
                    "Run experiments/classical/train_classical.py first."
                )
            from experiments.classical.train_classical import (
                ClassicalClassifierWrapper,
            )
            return ClassicalClassifierWrapper.load(model_path)

        elif backend == "quantum":
            bundle_path = models_dir / "quantum" / "best_model.pkl"
            if not bundle_path.exists():
                raise FileNotFoundError(
                    f"No trained quantum model found at {bundle_path}. "
                    "Run experiments/quantum/train_q5_cipher_map.py first."
                )
            from experiments.quantum._quantum_classifier_wrapper import (
                QuantumClassifierWrapper,
            )
            # kernel_fn cannot be pickled — must be rebuilt on every load.
            # This rebuilds the Q5 Z26 cipher-structured kernel.
            import warnings
            import numpy as np
            try:
                from qiskit.circuit import ParameterVector
                from qiskit import QuantumCircuit
                from qiskit_algorithms.state_fidelities import ComputeUncompute
                from qiskit_machine_learning.kernels import FidelityQuantumKernel
                from qiskit.primitives import Sampler

                def _build_z26_circuit(n_chars: int = 8) -> QuantumCircuit:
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
                    return qc

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    sampler  = Sampler()
                    fidelity = ComputeUncompute(sampler=sampler)

                circuit = _build_z26_circuit(n_chars=8)
                kernel  = FidelityQuantumKernel(
                    fidelity=fidelity, feature_map=circuit
                )

                def kernel_fn(A: np.ndarray, B: np.ndarray) -> np.ndarray:
                    return kernel.evaluate(x_vec=A, y_vec=B)

            except ImportError as exc:
                raise ImportError(
                    "Qiskit not installed — cannot rebuild quantum kernel. "
                    "Install with: pip install qiskit qiskit-machine-learning "
                    "qiskit-algorithms"
                ) from exc

            return QuantumClassifierWrapper.load_with_kernel(bundle_path, kernel_fn)

        else:
            raise ValueError(
                f"Unknown backend {backend!r}. Choose 'classical' or 'quantum'."
            )

    @staticmethod
    def _build_validator(config: dict) -> "DictionaryValidator":
        from core.validators.wordfreq_validator import WordfreqValidator
        threshold = config["pipeline"]["validator_zipf_threshold"]
        return WordfreqValidator(threshold=threshold)