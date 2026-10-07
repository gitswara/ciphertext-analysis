"""
Systematic evaluation of the cipherid tool's verdicts on held-out test texts.

For known families: how often is the verdict correct / wrong / abstain / "unknown"?
For unseen families: how often is the text flagged as unknown (or abstained on)?

Usage:
    python -m cipherid.tool_eval --per 20
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from cipherid.tool import identify, load

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
LENGTHS = [16, 24, 40, 60, 100]
_B = None


def _init():
    global _B
    _B = load()


def _job(args):
    family, L, ct = args
    r = identify(ct, _B, check_unknown=True, decrypt=False)
    return {"family": family, "length": L, "verdict": r["verdict"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    jobs = []
    for split in ("test", "test_open"):
        df = pd.read_csv(ROOT / "data" / f"{split}.csv.gz")
        df = df[df.length.isin(LENGTHS) & (df.seed_index < a.per)]
        jobs += list(zip(df.family, df.length, df.ciphertext))
    with Pool(a.workers, initializer=_init) as pool:
        out = pd.DataFrame(pool.map(_job, jobs, chunksize=4))
    known = out.family.isin(load().classes)

    def outcome(r, is_known):
        if r.verdict == "TOO SHORT TO TELL":
            return "abstain"
        if r.verdict == "NO KNOWN FAMILY FITS":
            return "flagged_unknown"
        return "correct" if (is_known and r.verdict == r.family) else "wrong"

    out["outcome"] = [outcome(r, k) for r, k in zip(out.itertuples(), known)]
    out["group"] = ["known" if k else "unseen" for k in known]
    out.to_csv(RES / "tool_eval_raw.csv", index=False)
    summary = (out.groupby(["group", "length"]).outcome.value_counts(normalize=True)
               .unstack(fill_value=0).round(3))
    summary.to_csv(RES / "tool_eval_summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
