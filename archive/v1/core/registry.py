"""
core/registry.py

Maps CipherFamily labels to their concrete CipherDecryptor instances.

Adding a new cipher family requires exactly two changes to this file:
  1. Add a value to CipherFamily in core/result.py
  2. Register the new decryptor below with register()

The pipeline never needs to change.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from core.result import CipherFamily

if TYPE_CHECKING:
    from core.protocols import CipherDecryptor


class DecryptorRegistry:
    """
    Holds the mapping: CipherFamily → CipherDecryptor instance.

    Usage
    -----
    registry = DecryptorRegistry.default()
    decryptor = registry.get(CipherFamily.MONO)
    plaintext, quality = decryptor.decrypt("KHOOR")
    """

    def __init__(self) -> None:
        self._registry: dict[CipherFamily, "CipherDecryptor"] = {}

    def register(
        self,
        family: CipherFamily,
        decryptor: "CipherDecryptor",
    ) -> None:
        """Register a decryptor for a cipher family."""
        self._registry[family] = decryptor

    def get(self, family: CipherFamily) -> "CipherDecryptor":
        """
        Returns the decryptor for the given family.

        Raises
        ------
        KeyError
            If no decryptor is registered for the family.
            This is a programming error — all families must be registered.
        """
        if family not in self._registry:
            raise KeyError(
                f"No decryptor registered for {family.value}. "
                f"Registered families: {[f.value for f in self._registry]}"
            )
        return self._registry[family]

    def families(self) -> list[CipherFamily]:
        """All registered families in enum definition order."""
        return [f for f in CipherFamily if f in self._registry]

    @classmethod
    def default(cls) -> "DecryptorRegistry":
        """
        Build the standard registry with all three concrete decryptors.

        Imports are deferred to here so that core/registry.py itself
        has no hard dependency on the decryptor implementations —
        this makes mocking in tests trivial.
        """
        from core.decryptors.mono    import MonoDecryptor
        from core.decryptors.poly    import PolyDecryptor
        from core.decryptors.digraph import DigraphDecryptor

        registry = cls()
        registry.register(CipherFamily.MONO, MonoDecryptor())
        registry.register(CipherFamily.POLY, PolyDecryptor())
        registry.register(CipherFamily.DIG,  DigraphDecryptor())
        return registry


# ---------------------------------------------------------------------------
# Module-level label utilities
# ---------------------------------------------------------------------------

# Maps the string labels used in the dataset CSV to CipherFamily enum values.
# Used by experiment scripts when loading training data.
LABEL_TO_FAMILY: dict[str, CipherFamily] = {
    "MONO": CipherFamily.MONO,
    "POLY": CipherFamily.POLY,
    "DIG":  CipherFamily.DIG,
}

FAMILY_TO_LABEL: dict[CipherFamily, str] = {
    v: k for k, v in LABEL_TO_FAMILY.items()
}

# Column order used in probability arrays returned by classifiers.
# np.ndarray column 0 = MONO, column 1 = POLY, column 2 = DIG.
FAMILY_ORDER: list[CipherFamily] = [
    CipherFamily.MONO,
    CipherFamily.POLY,
    CipherFamily.DIG,
]

FAMILY_INDEX: dict[CipherFamily, int] = {
    f: i for i, f in enumerate(FAMILY_ORDER)
}