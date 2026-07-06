"""
core/features/bigram_table.py

Precomputed English letter frequency tables used in feature extraction.

Sources
-------
Unigram frequencies:
    Lewand, R. (2000). Cryptological Mathematics.
    Standard reference in cryptanalysis literature.

Bigram frequencies:
    Practicalcryptography.com bigram statistics,
    derived from large English text corpora.
    http://practicalcryptography.com/cryptanalysis/letter-frequencies-various-languages/

Nothing in this file imports from the rest of the project.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# English unigram frequencies (probability of each letter in English text)
# Keys are uppercase single letters A-Z
# Values sum to approximately 1.0
# ---------------------------------------------------------------------------

ENGLISH_UNIGRAM_FREQ: dict[str, float] = {
    'A': 0.08167, 'B': 0.01492, 'C': 0.02782, 'D': 0.04253,
    'E': 0.12702, 'F': 0.02228, 'G': 0.02015, 'H': 0.06094,
    'I': 0.06966, 'J': 0.00153, 'K': 0.00772, 'L': 0.04025,
    'M': 0.02406, 'N': 0.06749, 'O': 0.07507, 'P': 0.01929,
    'Q': 0.00095, 'R': 0.05987, 'S': 0.06327, 'T': 0.09056,
    'U': 0.02758, 'V': 0.00978, 'W': 0.02360, 'X': 0.00150,
    'Y': 0.01974, 'Z': 0.00074,
}

# ---------------------------------------------------------------------------
# English bigram frequencies (probability of consecutive letter pairs)
# Keys are uppercase 2-character strings e.g. "TH"
# Only the most common bigrams are listed — all others treated as ~0
# Values are approximate probabilities from large English corpora
# ---------------------------------------------------------------------------

ENGLISH_BIGRAM_FREQ: dict[str, float] = {
    'TH': 0.03556, 'HE': 0.03071, 'IN': 0.02429, 'ER': 0.02050,
    'AN': 0.01992, 'RE': 0.01854, 'ON': 0.01758, 'EN': 0.01751,
    'AT': 0.01504, 'ES': 0.01449, 'ED': 0.01321, 'TE': 0.01316,
    'TI': 0.01305, 'OR': 0.01263, 'ST': 0.01250, 'AR': 0.01211,
    'ND': 0.01183, 'TO': 0.01175, 'NT': 0.01168, 'IS': 0.01140,
    'NG': 0.01133, 'IT': 0.01128, 'AL': 0.01068, 'AS': 0.0105,
    'HA': 0.01040, 'ET': 0.01023, 'SE': 0.01003, 'OU': 0.00985,
    'OF': 0.00977, 'LE': 0.00932, 'SA': 0.00901, 'IO': 0.00880,
    'VE': 0.00865, 'CO': 0.00849, 'ME': 0.00838, 'DE': 0.00825,
    'HI': 0.00816, 'RI': 0.00810, 'RO': 0.00798, 'IC': 0.00790,
    'LI': 0.00779, 'SI': 0.00769, 'TA': 0.00756, 'EC': 0.00738,
    'LA': 0.00730, 'RA': 0.00729, 'EL': 0.00725, 'WA': 0.00704,
    'NO': 0.00697, 'MA': 0.00695, 'GH': 0.00688, 'CE': 0.00680,
    'WI': 0.00660, 'US': 0.00650, 'AC': 0.00648, 'CA': 0.00641,
    'OT': 0.00638, 'LO': 0.00635, 'CH': 0.00630, 'SH': 0.00628,
    'TR': 0.00621, 'SS': 0.00618, 'EM': 0.00615, 'LL': 0.00614,
    'HO': 0.00598, 'EA': 0.00594, 'LY': 0.00590, 'UT': 0.00587,
    'ID': 0.00582, 'AB': 0.00574, 'SO': 0.00572, 'EE': 0.00566,
    'OM': 0.00563, 'DA': 0.00562, 'UN': 0.00558, 'FO': 0.00551,
    'BE': 0.00548, 'GE': 0.00544, 'IA': 0.00540, 'DO': 0.00537,
    'AD': 0.00534, 'EI': 0.00527, 'IL': 0.00525, 'FT': 0.00521,
    'OW': 0.00518, 'AM': 0.00514, 'EV': 0.00511, 'TU': 0.00508,
    'RD': 0.00505, 'IG': 0.00501, 'AY': 0.00498, 'PP': 0.00495,
    'OL': 0.00492, 'PE': 0.00489, 'PR': 0.00487, 'UT': 0.00484,
    'OO': 0.00481, 'OC': 0.00478, 'SP': 0.00475, 'IF': 0.00472,
    'OD': 0.00469, 'UR': 0.00466, 'TT': 0.00463, 'AG': 0.00460,
}

# Fallback frequency for bigrams not in the table
BIGRAM_FALLBACK_FREQ: float = 1e-6

# ---------------------------------------------------------------------------
# Convenience accessors
# ---------------------------------------------------------------------------

def unigram_freq(letter: str) -> float:
    """Return English unigram frequency for a single uppercase letter."""
    return ENGLISH_UNIGRAM_FREQ.get(letter.upper(), 1e-8)


def bigram_freq(pair: str) -> float:
    """Return English bigram frequency for a 2-char uppercase string."""
    return ENGLISH_BIGRAM_FREQ.get(pair.upper(), BIGRAM_FALLBACK_FREQ)


# Alphabet as an ordered string — used in feature extractor loops
ALPHABET: str = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
N_LETTERS: int = 26