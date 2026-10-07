#!/usr/bin/env python3
"""
scripts/download_ngram_tables.py

Downloads the full English trigram and quadgram frequency tables from
practicalcryptography.com and saves them to core/features/.

Run once before regenerating the dataset:
    python scripts/download_ngram_tables.py

Files downloaded:
    core/features/data/english_trigrams.txt   (~17k entries)
    core/features/data/english_quadgrams.txt  (~29k entries)

Format of each file (space-separated):
    THE 116997844
    AND 49019067
    ...
"""

import sys
import urllib.request
import zipfile
import io
from pathlib import Path

ROOT     = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "core" / "features" / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

URLS = {
    "english_quadgrams.txt": "http://practicalcryptography.com/media/cryptanalysis/files/english_quadgrams.txt.zip",
    "english_trigrams.txt":  "http://practicalcryptography.com/media/cryptanalysis/files/english_trigrams.txt.zip",
}

def download(name: str, url: str) -> None:
    out_path = DATA_DIR / name
    if out_path.exists():
        print(f"  Already exists: {out_path}  (delete to re-download)")
        return

    print(f"  Downloading {name} from {url} ...")
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            data = resp.read()
    except Exception as e:
        print(f"  ERROR: {e}")
        print(f"  Manual download: {url}")
        print(f"  Place extracted file at: {out_path}")
        return

    # Handle zip
    if url.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            inner = zf.namelist()[0]
            content = zf.read(inner).decode("utf-8")
    else:
        content = data.decode("utf-8")

    out_path.write_text(content)
    lines = content.strip().split("\n")
    print(f"  Saved {len(lines):,} entries -> {out_path}")


if __name__ == "__main__":
    print("Downloading ngram tables...")
    for name, url in URLS.items():
        download(name, url)
    print("\nDone. Now run:")
    print("  python experiments/data/generate_dataset.py")