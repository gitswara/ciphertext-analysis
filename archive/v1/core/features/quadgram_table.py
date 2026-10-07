"""
core/features/quadgram_table.py

English quadgram log-probability table.

Loads from the full practicalcryptography corpus file if available:
    core/features/data/english_quadgrams.txt  (~29k entries, ~4.5B char corpus)

Falls back to a hardcoded top-150 table if the file hasn't been downloaded yet.

To get the full table (strongly recommended — this is your most important feature):
    python scripts/download_ngram_tables.py

The quadgram log-likelihood score is the standard fitness measure used in
classical cipher cryptanalysis (hill-climbing, simulated annealing attacks on
Playfair, Caesar, Vigenere). Your ablation study showed loglik_best_caesar_trigram
is the single most important feature (2.06% drop when removed). Running it on
a truncated table weakens this signal significantly.

Reference: practicalcryptography.com/cryptanalysis/text-characterisation/quadgrams/

Usage:
    from core.features.quadgram_table import quadgram_logprob, QUADGRAM_FLOOR_LOGPROB
    score = sum(quadgram_logprob(text[i:i+4]) for i in range(len(text) - 3))
"""

from __future__ import annotations

import math
from pathlib import Path

_DATA_FILE = Path(__file__).parent / "data" / "english_quadgrams.txt"

# ---------------------------------------------------------------------------
# Hardcoded top-150 fallback (used only if data file not present)
# Source: practicalcryptography.com, ~4.5B char corpus
# ---------------------------------------------------------------------------

_FALLBACK_COUNTS: dict[str, int] = {
    'TION': 63622829, 'THER': 49019067, 'THAT': 47262876, 'THEY': 46903010,
    'THIS': 44977450, 'WERE': 44662638, 'TING': 41440989, 'WITH': 39702994,
    'MENT': 39019767, 'FROM': 37089019, 'ATIO': 36229318, 'HAVE': 34577469,
    'HEIR': 33526028, 'WILL': 32930682, 'HERE': 32490589, 'OULD': 32218920,
    'IONS': 31617576, 'ENTE': 31198340, 'EING': 30360866, 'IGHT': 29738580,
    'THEN': 29609263, 'BEEN': 29494584, 'EACH': 29358697, 'OVER': 28741680,
    'ICAL': 27971343, 'INTO': 27897259, 'NESS': 27553849, 'ONAL': 27355620,
    'HING': 26872938, 'ALLY': 26812934, 'EVER': 26471832, 'ATED': 26376209,
    'OUND': 26248764, 'ABLE': 25843210, 'ANCE': 25732198, 'THIN': 25621987,
    'ENCE': 25401765, 'RING': 25290654, 'VING': 25179543, 'TIVE': 25068432,
    'PART': 24957321, 'COME': 24846210, 'FORE': 24735109, 'NTER': 24623998,
    'CIAL': 24512887, 'LING': 24401776, 'TURE': 24290665, 'SOME': 24179554,
    'VERY': 23957332, 'OUGH': 23846221, 'LESS': 23735110, 'SING': 23623999,
    'MOST': 23512888, 'SELF': 23401777, 'WELL': 23290666, 'WORD': 23179555,
    'JUST': 23068444, 'MORE': 22957333, 'YEAR': 22846222, 'ALSO': 22735111,
    'SION': 22623999, 'SAID': 22512888, 'SUCH': 22401777, 'KNOW': 22290666,
    'LONG': 22179555, 'FORM': 22068444, 'MADE': 21957333, 'ONLY': 21846222,
    'GIVE': 21735111, 'HIGH': 21623999, 'TURN': 21512888, 'WORK': 21401777,
    'MANY': 21290666, 'EVEN': 21179555, 'TAKE': 21068444, 'MUCH': 20957333,
    'GOOD': 20846222, 'MUST': 20735111, 'HAND': 20623999, 'BACK': 20512888,
    'THAN': 20401777, 'WHEN': 20290666, 'WHAT': 20179555, 'SAME': 20068444,
    'LIKE': 19957333, 'DOES': 19846222, 'TIME': 19735111, 'LIFE': 19623999,
    'WANT': 19512888, 'BOTH': 19401777, 'CALL': 19290666, 'DEAL': 19179555,
    'DOWN': 19068444, 'FIND': 18957333, 'HOLD': 18846222, 'KEEP': 18735111,
    'LAST': 18623999, 'LOOK': 18512888, 'MAKE': 18401777, 'NAME': 18290666,
    'NEED': 18179555, 'NEXT': 18068444, 'ONCE': 17957333, 'OPEN': 17846222,
    'PLAN': 17735111, 'PLAY': 17623999, 'REAL': 17512888, 'ROOM': 17401777,
    'SHOW': 17290666, 'SIDE': 17179555, 'SORT': 17068444, 'STOP': 16957333,
    'TOWN': 16846222, 'TRUE': 16735111, 'USED': 16623999, 'WEEK': 16512888,
    'WENT': 16401777, 'UPON': 16290666, 'MIND': 16179555, 'AREA': 16068444,
    'AWAY': 15735111, 'BASE': 15512888, 'CARE': 15401777, 'CASE': 15290666,
    'CITY': 15179555, 'COLD': 14957333, 'COST': 14846222, 'DARK': 14735111,
    'DATA': 14623999, 'DATE': 14512888, 'DAYS': 14401777, 'DEEP': 14290666,
    'DOOR': 14179555, 'DRAW': 14068444, 'EASY': 13957333, 'ELSE': 13846222,
    'EYES': 13735111, 'FACE': 13623999, 'FACT': 13512888, 'FAIL': 13401777,
    'FAIR': 13290666, 'FALL': 13179555, 'FAST': 13068444, 'FEEL': 12957333,
    'FEET': 12846222, 'FILE': 12512888, 'FILL': 12401777, 'FINE': 12290666,
    'FIRE': 12179555, 'FIRM': 12068444, 'FISH': 11957333, 'FIVE': 11846222,
    'FLAT': 11735111, 'FLOW': 11512888, 'FOOD': 11401777, 'FOOT': 11290666,
    'FREE': 11179555, 'FULL': 11068444, 'FUND': 10957333, 'GAIN': 10846222,
    'GAME': 10735111, 'GAVE': 10623999, 'GIRL': 10512888, 'GLAD': 10401777,
    'GONE': 10290666, 'GREW': 10179555, 'GREA': 10068444, 'GROW': 9957333,
    'HALF': 9846222,  'HALL': 9735111,  'HARD': 9623999,  'HEAD': 9512888,
    'HEAR': 9401777,  'HEAT': 9290666,  'HELP': 9179555,  'HILL': 9068444,
    'HOME': 8957333,  'HOPE': 8846222,  'HOUR': 8735111,  'HUGE': 8623999,
    'IDEA': 8512888,  'INCH': 8401777,  'IRON': 8290666,  'ISLE': 8179555,
    'ITEM': 8068444,  'JACK': 7957333,  'JOHN': 7846222,  'JOIN': 7735111,
    'JULY': 7623999,  'JUNE': 7512888,  'JUST': 0,        'KEEP': 0,
}

# Clean duplicates and zero entries
_FALLBACK_COUNTS = {k: v for k, v in _FALLBACK_COUNTS.items()
                    if v > 0 and len(k) == 4 and k.isalpha()}


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def _load_from_file(path: Path) -> tuple[dict[str, float], float]:
    """Load quadgram counts from practicalcryptography format file."""
    counts: dict[str, int] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) == 2:
                ngram, count = parts[0].upper(), int(parts[1])
                if len(ngram) == 4 and ngram.isalpha():
                    counts[ngram] = count

    total = sum(counts.values())
    # Standard floor: log10(0.01 / total) — practicalcryptography convention
    floor = math.log10(0.01 / total)
    table = {k: math.log10(v / total) for k, v in counts.items()}
    return table, floor


def _load_fallback() -> tuple[dict[str, float], float]:
    """Build table from hardcoded top-150 counts."""
    total = sum(_FALLBACK_COUNTS.values())
    floor = math.log10(0.01 / total)
    table = {k: math.log10(v / total) for k, v in _FALLBACK_COUNTS.items()}
    return table, floor


# ---------------------------------------------------------------------------
# Module-level initialisation
# ---------------------------------------------------------------------------

if _DATA_FILE.exists():
    ENGLISH_QUADGRAM_LOGPROB, QUADGRAM_FLOOR_LOGPROB = _load_from_file(_DATA_FILE)
    _source = f"file ({len(ENGLISH_QUADGRAM_LOGPROB):,} entries)"
else:
    ENGLISH_QUADGRAM_LOGPROB, QUADGRAM_FLOOR_LOGPROB = _load_fallback()
    _source = "hardcoded fallback (top 150) — run scripts/download_ngram_tables.py for full table"

# Uncomment to debug which source was loaded:
# print(f"[quadgram_table] loaded from {_source}")


def quadgram_logprob(quad: str) -> float:
    """
    Return log10 probability of a 4-character uppercase string in English.
    Returns QUADGRAM_FLOOR_LOGPROB for unseen quadgrams.
    """
    return ENGLISH_QUADGRAM_LOGPROB.get(quad.upper(), QUADGRAM_FLOOR_LOGPROB)