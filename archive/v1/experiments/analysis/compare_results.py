"""
experiments/analysis/compare_results.py

Load all results CSVs and print a unified comparison table.

Usage
-----
    python experiments/analysis/compare_results.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ROOT = Path(__file__).resolve().parents[2]

from experiments.quantum._quantum_utils import _load_config


def print_table(df: pd.DataFrame, title: str) -> None:
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")
    print(df.to_string(index=False))


def main(config_path: str = "config.yaml") -> None:
    cfg = _load_config(config_path)
    res = ROOT / cfg["paths"]["results_dir"]

    classical_path = res / "classical_results.csv"
    quantum_path   = res / "quantum_results.csv"

    frames = []

    if classical_path.exists():
        df_c = pd.read_csv(classical_path)
        df_c["type"] = "classical"
        frames.append(df_c[["model_id", "test_accuracy", "train_time_s",
                              "inference_ms_per_sample", "type"]])
    else:
        print(f"WARNING: {classical_path} not found — run train_classical.py first")

    df_q_lowdata = pd.DataFrame()
    if quantum_path.exists():
        df_q = pd.read_csv(quantum_path)
        df_q["type"] = "quantum"
        low_mask     = df_q["model_id"].str.contains("LowData", na=False)
        df_q_lowdata = df_q[low_mask].copy()
        df_q_main    = df_q[~low_mask]
        frames.append(df_q_main[["model_id", "test_accuracy", "train_time_s",
                                   "inference_ms_per_sample", "type"]])
    else:
        print(f"WARNING: {quantum_path} not found — run quantum experiments first")

    if not frames:
        print("No results found.")
        return

    df_all = pd.concat(frames, ignore_index=True).sort_values("test_accuracy", ascending=False)
    df_fmt = df_all.copy()
    df_fmt["test_accuracy"]           = df_fmt["test_accuracy"].map("{:.4f}".format)
    df_fmt["train_time_s"]            = df_fmt["train_time_s"].map("{:.1f}s".format)
    df_fmt["inference_ms_per_sample"] = df_fmt["inference_ms_per_sample"].map("{:.4f}ms".format)
    print_table(df_fmt, "All Models — Ranked by Test Accuracy")

    # Best classical vs best quantum summary
    if "classical" in df_all["type"].values and "quantum" in df_all["type"].values:
        best_c = df_all[df_all["type"] == "classical"].nlargest(1, "test_accuracy").iloc[0]
        best_q = df_all[df_all["type"] == "quantum"].nlargest(1, "test_accuracy").iloc[0]
        delta  = best_q["test_accuracy"] - best_c["test_accuracy"]

        print(f"\n{'=' * 70}")
        print("  Summary")
        print(f"{'=' * 70}")
        print(f"  Best classical : {best_c['model_id']:25s}  {best_c['test_accuracy']:.4f}")
        print(f"  Best quantum   : {best_q['model_id']:25s}  {best_q['test_accuracy']:.4f}")
        print(f"  Delta          : {delta:+.4f}  ({'quantum leads' if delta > 0 else 'classical leads'})")

        q5 = df_all[df_all["model_id"] == "Q5_CipherMap"]
        if not q5.empty:
            q5_acc   = q5.iloc[0]["test_accuracy"]
            q5_delta = q5_acc - best_c["test_accuracy"]
            print(f"\n  Q5 (Z26 cipher map) : {q5_acc:.4f}  vs classical: {q5_delta:+.4f}")
            if q5_delta > 0:
                print("  *** Q5 OUTPERFORMS best classical ***")
            else:
                print("  Q5 does not outperform classical overall.")
                print("  -> Check low-data regime for regime-specific advantage.")

    # Low-data table
    if not df_q_lowdata.empty:
        df_q_lowdata["n_per_class"] = (
            df_q_lowdata["notes"].str.extract(r"n_per_class=(\d+)").astype(float)
        )
        df_q_lowdata["hgb_acc"] = (
            df_q_lowdata["notes"].str.extract(r"HGB_acc=([\d.]+)").astype(float)
        )
        df_ld = (
            df_q_lowdata[["n_per_class", "test_accuracy", "hgb_acc"]]
            .sort_values("n_per_class")
            .copy()
        )
        df_ld.columns    = ["n_per_class", "Q5_accuracy", "HGB_accuracy"]
        df_ld["Q5_adv"]  = (df_ld["Q5_accuracy"] - df_ld["HGB_accuracy"]).map("{:+.4f}".format)
        print_table(df_ld, "Low-Data Regime: Q5 vs HGB")

        crossover = df_ld[df_ld["Q5_accuracy"] > df_ld["HGB_accuracy"]]
        if not crossover.empty:
            print(f"\n  Quantum advantage at n_per_class <= {int(crossover['n_per_class'].min())}")
            print("  This is the headline RISE result.")
        else:
            print("\n  No crossover found at tested sample sizes.")

    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    main(config_path=args.config)