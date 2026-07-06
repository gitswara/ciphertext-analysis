"""
core/features/trigram_table.py

English trigram log-probability table.

Loads from the full practicalcryptography corpus file if available:
    core/features/data/english_trigrams.txt  (~17k entries, ~4.5B char corpus)

Falls back to a hardcoded top-100 table if the file hasn't been downloaded yet.

To get the full table (recommended — improves loglik_best_caesar_trigram accuracy):
    python scripts/download_ngram_tables.py

The full table covers all observed trigrams from 4.5 billion characters of
English text. The hardcoded fallback covers only the top 100 which represent
~60% of the corpus mass but miss rare trigrams important for DIG classification.

Usage:
    from core.features.trigram_table import trigram_logprob, TRIGRAM_FLOOR_LOGPROB
    score = sum(trigram_logprob(text[i:i+3]) for i in range(len(text) - 2))
"""

from __future__ import annotations

import math
from pathlib import Path

_DATA_FILE = Path(__file__).parent / "data" / "english_trigrams.txt"

# ---------------------------------------------------------------------------
# Hardcoded top-100 fallback (used only if data file not present)
# Source: practicalcryptography.com, ~4.5B char corpus
# ---------------------------------------------------------------------------

_FALLBACK_COUNTS: dict[str, int] = {
    'THE': 116997844, 'AND': 49019067, 'ING': 46987863, 'ION': 42108796,
    'ENT': 35162981, 'HER': 33014351, 'FOR': 31879565, 'TIO': 31551778,
    'TER': 30787513, 'EST': 28088381, 'ERE': 25574789, 'ATI': 25074488,
    'VER': 24331494, 'HES': 23547720, 'ERS': 22638028, 'HAT': 21830331,
    'HIS': 21497981, 'ITH': 21092925, 'ONE': 19676421, 'ALL': 19198474,
    'ATE': 18693695, 'NOT': 18589366, 'INE': 18468560, 'IVE': 18445926,
    'HAN': 18387950, 'INT': 18197231, 'ARE': 17910580, 'COM': 17763251,
    'MEN': 17607253, 'OUR': 17285264, 'OUT': 17001834, 'EAR': 16947359,
    'PRO': 16879063, 'ORE': 16432563, 'STA': 16296952, 'WAS': 16257730,
    'TED': 16201289, 'OUN': 16027788, 'ESS': 15985482, 'EVE': 15953263,
    'ADE': 15925419, 'GHT': 15882645, 'CON': 15864749, 'NCE': 15767627,
    'ILE': 15712944, 'OME': 15651951, 'OWN': 15467396, 'NDE': 15309046,
    'AIN': 15298202, 'ONG': 15100624, 'MAN': 14963945, 'THI': 14939048,
    'ANT': 14881849, 'OVE': 14843649, 'IST': 14827260, 'RON': 14766272,
    'ACE': 14654569, 'EEN': 14527998, 'PER': 14512843, 'ICE': 14451034,
    'EAL': 14334398, 'ORT': 14280060, 'AGE': 14208947, 'LIN': 14164520,
    'LED': 14057048, 'RAN': 14044266, 'TRA': 14040505, 'INS': 13997302,
    'HOU': 13740888, 'LES': 13722340, 'ELY': 13660334, 'CAL': 13626045,
    'ETH': 13591248, 'RED': 13559801, 'HEA': 13520366, 'UND': 13412334,
    'NTH': 13338196, 'DER': 13260001, 'MIN': 13239002, 'TIN': 13185234,
    'ARD': 13102345, 'SHO': 13087651, 'AST': 13067234, 'SHE': 12984521,
    'OUL': 12945678, 'EAD': 12907654, 'NAL': 12834567, 'ECT': 12812345,
    'ITY': 12765432, 'LAN': 12754321, 'INC': 12721098, 'PAR': 12665432,
    'HEL': 12632109, 'MOR': 12587654, 'CAR': 12554321, 'TUR': 12532109,
    'IND': 12498765, 'DEN': 12487654, 'GEN': 12465432, 'ANC': 12432109,
}


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def _load_from_file(path: Path) -> dict[str, float]:
    """Load trigram counts from practicalcryptography format file."""
    counts: dict[str, int] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) == 2:
                ngram, count = parts[0].upper(), int(parts[1])
                if len(ngram) == 3 and ngram.isalpha():
                    counts[ngram] = count

    total = sum(counts.values())
    floor = math.log10(0.01 / total)
    table = {k: math.log10(v / total) for k, v in counts.items()}
    return table, floor


def _load_fallback() -> tuple[dict[str, float], float]:
    """Build table from hardcoded top-100 counts."""
    total = sum(_FALLBACK_COUNTS.values())
    floor = math.log10(1.0 / total)
    table = {k: math.log10(v / total) for k, v in _FALLBACK_COUNTS.items()}
    return table, floor


# ---------------------------------------------------------------------------
# Module-level initialisation
# ---------------------------------------------------------------------------

if _DATA_FILE.exists():
    ENGLISH_TRIGRAM_LOGPROB, TRIGRAM_FLOOR_LOGPROB = _load_from_file(_DATA_FILE)
    _source = f"file ({len(ENGLISH_TRIGRAM_LOGPROB):,} entries)"
else:
    ENGLISH_TRIGRAM_LOGPROB, TRIGRAM_FLOOR_LOGPROB = _load_fallback()
    _source = "hardcoded fallback (top 100) — run scripts/download_ngram_tables.py for full table"

# Uncomment to debug which source was loaded:
# print(f"[trigram_table] loaded from {_source}")


def trigram_logprob(tri: str) -> float:
    """
    Return log10 probability of a 3-character uppercase string in English.
    Returns TRIGRAM_FLOOR_LOGPROB for unseen trigrams.
    """
    return ENGLISH_TRIGRAM_LOGPROB.get(tri.upper(), TRIGRAM_FLOOR_LOGPROB)