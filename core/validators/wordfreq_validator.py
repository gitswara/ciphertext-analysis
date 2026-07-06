"""
core/validators/wordfreq_validator.py

WordfreqValidator — scores a decrypted string using wordfreq Zipf frequency.

Zipf scale (Zipf & Franken, 1965):
    0.0  — word not found in English corpus
    1.0  — extremely rare
    3.0  — uncommon but valid English word
    4.0  — common English word
    6.0+ — very high frequency (the, and, is...)

The pipeline uses this to decide whether to accept the top-1 prediction
or fall back to the second-best. Threshold is set in config.yaml.
"""

from __future__ import annotations

from wordfreq import zipf_frequency

from core.result import CipherFamily


class WordfreqValidator:
    """
    Implements DictionaryValidator using wordfreq Zipf scores.

    Parameters
    ----------
    threshold : float
        Minimum Zipf score to accept a decryption as valid English.
        Read from config.yaml: pipeline.validator_zipf_threshold
        Default 1.5 — low enough to accept uncommon words,
        high enough to reject obvious garbage.
    language : str
        Language code for wordfreq. Default "en".
    """

    def __init__(
        self,
        threshold: float = 1.5,
        language:  str   = "en",
    ) -> None:
        self._threshold = threshold
        self._language  = language

    @property
    def threshold(self) -> float:
        return self._threshold

    def score(self, text: str) -> float:
        clean = "".join(c for c in text if c.isalpha()).lower()
        if not clean:
            return 0.0
    
        # Try scoring as single word first
        single = zipf_frequency(clean, self._language)
        if single > 0:
            return single
        
        # Try all substrings of length 4-10 and return the best score
        best = 0.0
        for length in range(4, min(11, len(clean) + 1)):
            for start in range(len(clean) - length + 1):
                sub = clean[start:start + length]
                s = zipf_frequency(sub, self._language)
                if s > best:
                    best = s
        return best

    def is_valid(self, word: str) -> bool:
        """True if score(word) >= threshold."""
        return self.score(word) >= self._threshold