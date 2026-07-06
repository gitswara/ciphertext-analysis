"""
experiments/analysis/plot_results.py

Generates all figures for the RISE 2026 presentation.

Figures produced
----------------
1. model_accuracy_bar.png       — all models ranked by accuracy
2. class_recall_heatmap.png     — per-class recall for each model
3. low_data_regime.png          — Q5 vs HGB accuracy vs n (headline result)
4. feature_importance.png       — top 15 features by ablation drop
5. feature_group_importance.png — group-level ablation bar chart
6. confusion_matrix.png         — confusion matrix for best classical model

All figures saved to results/figures/.

Usage
-----
    python experiments/analysis/plot_results.py
    python experiments/analysis/plot_results.py --config config.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ROOT = Path(__file__).resolve().parents[2]

try:
    import matplotlib
    matplotlib.use("Agg")   # non-interactive backend — works without display
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    import seaborn as sns
    PLOT_AVAILABLE = True
except ImportError:
    PLOT_AVAILABLE = False


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

CLASSICAL_COLOR = "#4C72B0"
QUANTUM_COLOR   = "#DD8452"
Q5_COLOR        = "#55A868"
ACCENT          = "#C44E52"

def set_style() -> None:
    sns.set_theme(style="whitegrid", font_scale=1.1)
    plt.rcParams.update({
        "figure.dpi":       150,
        "savefig.dpi":      200,
        "savefig.bbox":     "tight",
        "font.family":      "sans-serif",
        "axes.spines.top":  False,
        "axes.spines.right":False,
    })


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_config(config_path: str) -> dict:
    with open(ROOT / config_path) as f:
        return yaml.safe_load(f)


def load_results(config: dict) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    res = ROOT / config["paths"]["results_dir"]

    classical_df = None
    quantum_df   = None

    c_path = res / "classical_results.csv"
    q_path = res / "quantum_results.csv"

    if c_path.exists():
        classical_df = pd.read_csv(c_path)
    else:
        print(f"  WARNING: {c_path} not found")

    if q_path.exists():
        quantum_df = pd.read_csv(q_path)
        # Separate low-data rows
        quantum_df = quantum_df[~quantum_df["model_id"].str.contains("LowData", na=False)]
    else:
        print(f"  WARNING: {q_path} not found")

    return classical_df, quantum_df


def ensure_figures_dir(config: dict) -> Path:
    fig_dir = ROOT / config["paths"]["results_dir"] / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    return fig_dir


# ---------------------------------------------------------------------------
# Figure 1: Model accuracy bar chart
# ---------------------------------------------------------------------------

def plot_model_accuracy(
    classical_df: pd.DataFrame | None,
    quantum_df:   pd.DataFrame | None,
    fig_dir:      Path,
) -> None:
    frames = []
    if classical_df is not None:
        df_c = classical_df[["model_id", "test_accuracy"]].copy()
        df_c["type"] = "Classical"
        frames.append(df_c)
    if quantum_df is not None:
        df_q = quantum_df[["model_id", "test_accuracy"]].copy()
        df_q["type"] = "Quantum"
        frames.append(df_q)

    if not frames:
        print("  Skipping accuracy bar chart — no data")
        return

    df = pd.concat(frames).sort_values("test_accuracy", ascending=True)

    colors = [QUANTUM_COLOR if t == "Quantum" else CLASSICAL_COLOR
              for t in df["type"]]
    # Highlight Q5
    colors = [Q5_COLOR if "CipherMap" in m else c
              for m, c in zip(df["model_id"], colors)]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(df["model_id"], df["test_accuracy"], color=colors, height=0.6)

    # Value labels
    for bar, val in zip(bars, df["test_accuracy"]):
        ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)

    # Chance line
    ax.axvline(1/3, color="gray", linestyle="--", linewidth=1, alpha=0.6,
               label="Chance (0.333)")

    ax.set_xlabel("Test Accuracy")
    ax.set_title("Cipher Family Classification — All Models", fontweight="bold", pad=12)
    ax.set_xlim(0, min(1.0, df["test_accuracy"].max() + 0.08))
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.legend(fontsize=9)

    # Legend patches
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=CLASSICAL_COLOR, label="Classical"),
        Patch(facecolor=QUANTUM_COLOR,   label="Quantum (generic)"),
        Patch(facecolor=Q5_COLOR,        label="Q5 Z₂₆ cipher map"),
        plt.Line2D([0], [0], color="gray", linestyle="--", label="Chance"),
    ]
    ax.legend(handles=legend_elements, fontsize=9, loc="lower right")

    plt.tight_layout()
    path = fig_dir / "model_accuracy_bar.png"
    plt.savefig(path)
    plt.close()
    print(f"  Saved: {path.name}")


# ---------------------------------------------------------------------------
# Figure 2: Per-class recall heatmap
# ---------------------------------------------------------------------------

def plot_class_recall_heatmap(
    classical_df: pd.DataFrame | None,
    fig_dir:      Path,
) -> None:
    if classical_df is None:
        print("  Skipping recall heatmap — no classical results")
        return

    needed = {"model_id", "f1_MONO", "f1_POLY", "f1_DIG"}
    if not needed.issubset(classical_df.columns):
        print("  Skipping recall heatmap — f1 columns not found in classical_results.csv")
        return

    df = classical_df[["model_id", "f1_MONO", "f1_POLY", "f1_DIG"]].copy()
    df = df.set_index("model_id")
    df.columns = ["MONO", "POLY", "DIG"]

    fig, ax = plt.subplots(figsize=(6, max(3, len(df) * 0.7)))
    sns.heatmap(
        df, annot=True, fmt=".3f", cmap="YlOrRd",
        vmin=0.3, vmax=1.0,
        linewidths=0.5, ax=ax,
        cbar_kws={"label": "F1 Score"},
    )
    ax.set_title("Per-Class F1 Score — Classical Models", fontweight="bold", pad=12)
    ax.set_xlabel("Cipher Family")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)

    plt.tight_layout()
    path = fig_dir / "class_recall_heatmap.png"
    plt.savefig(path)
    plt.close()
    print(f"  Saved: {path.name}")


# ---------------------------------------------------------------------------
# Figure 3: Low-data regime line plot
# ---------------------------------------------------------------------------

def plot_low_data_regime(config: dict, fig_dir: Path) -> None:
    res    = ROOT / config["paths"]["results_dir"]
    q_path = res / "quantum_results.csv"

    if not q_path.exists():
        print("  Skipping low-data plot — quantum_results.csv not found")
        return

    df_q = pd.read_csv(q_path)
    df_ld = df_q[df_q["model_id"].str.contains("LowData", na=False)].copy()

    if df_ld.empty:
        print("  Skipping low-data plot — no LowData rows in quantum_results.csv")
        return

    df_ld["n_per_class"] = df_ld["notes"].str.extract(r"n_per_class=(\d+)").astype(float)
    df_ld["hgb_acc"]     = df_ld["notes"].str.extract(r"HGB_acc=([\d.]+)").astype(float)
    df_ld = df_ld.sort_values("n_per_class")

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(df_ld["n_per_class"], df_ld["test_accuracy"],
            marker="o", linewidth=2, color=Q5_COLOR, label="Q5 Z₂₆ Cipher Map")
    ax.plot(df_ld["n_per_class"], df_ld["hgb_acc"],
            marker="s", linewidth=2, linestyle="--",
            color=CLASSICAL_COLOR, label="HGB (classical, Z₂₆ input)")

    # Shade advantage region
    q5  = df_ld["test_accuracy"].values
    hgb = df_ld["hgb_acc"].values
    n   = df_ld["n_per_class"].values
    ax.fill_between(n, q5, hgb,
                    where=(q5 > hgb), alpha=0.15, color=Q5_COLOR,
                    label="Quantum advantage region")

    ax.axhline(1/3, color="gray", linestyle=":", linewidth=1, alpha=0.5,
               label="Chance (0.333)")

    ax.set_xscale("log")
    ax.set_xlabel("Training samples per class", fontsize=11)
    ax.set_ylabel("Test Accuracy", fontsize=11)
    ax.set_title("Low-Data Regime: Q5 vs Classical\n"
                 "(quantum advantage = Q5 above dashed line)",
                 fontweight="bold", pad=12)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.legend(fontsize=9)
    ax.set_ylim(0.25, 1.0)

    plt.tight_layout()
    path = fig_dir / "low_data_regime.png"
    plt.savefig(path)
    plt.close()
    print(f"  Saved: {path.name}")


# ---------------------------------------------------------------------------
# Figure 4: Feature importance (ablation)
# ---------------------------------------------------------------------------

def plot_feature_importance(config: dict, fig_dir: Path) -> None:
    res       = ROOT / config["paths"]["results_dir"]
    abl_path  = res / "ablation_results.csv"

    if not abl_path.exists():
        print("  Skipping feature importance — ablation_results.csv not found")
        print("  Run: python experiments/classical/ablation.py")
        return

    df = pd.read_csv(abl_path).head(15)  # top 15

    # Color by feature group
    group_colors = {
        "G1": "#4C72B0", "G2": "#DD8452", "G3": "#55A868",
        "G4": "#C44E52", "G5": "#8172B2", "G6": "#937860",
        "G7": "#DA8BC3", "G8": "#8C8C8C", "G9": "#CCB974",
        "G10": "#64B5CD",
    }

    def get_color(feat: str) -> str:
        for g, feats in FEATURE_GROUPS.items() if "FEATURE_GROUPS" in dir() else []:
            if feat in feats:
                gid = g.split("_")[0]
                return group_colors.get(gid, "#999999")
        return "#999999"

    colors = [get_color(f) for f in df["feature"]]

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(df["feature"], df["accuracy_drop"], color=colors, height=0.65)

    for bar, val in zip(bars, df["accuracy_drop"]):
        ax.text(val + 0.0002, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=8.5)

    ax.set_xlabel("Accuracy Drop When Feature Removed")
    ax.set_title("Top 15 Features by Importance\n(larger drop = more important)",
                 fontweight="bold", pad=12)
    ax.invert_yaxis()

    plt.tight_layout()
    path = fig_dir / "feature_importance.png"
    plt.savefig(path)
    plt.close()
    print(f"  Saved: {path.name}")


def plot_group_importance(config: dict, fig_dir: Path) -> None:
    res       = ROOT / config["paths"]["results_dir"]
    grp_path  = res / "ablation_groups.csv"

    if not grp_path.exists():
        print("  Skipping group importance — ablation_groups.csv not found")
        return

    df = pd.read_csv(grp_path).sort_values("accuracy_drop", ascending=True)

    # Clean group names for display
    df["group_label"] = df["group"].str.replace("G\d+_", "", regex=True).str.upper()

    colors = [ACCENT if v > 0.01 else CLASSICAL_COLOR
              for v in df["accuracy_drop"]]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(df["group_label"], df["accuracy_drop"], color=colors, height=0.6)

    for bar, val, n in zip(bars, df["accuracy_drop"], df["n_features"]):
        ax.text(max(val + 0.0002, 0.0002),
                bar.get_y() + bar.get_height() / 2,
                f"{val:+.4f}  ({n} feats)", va="center", fontsize=9)

    ax.set_xlabel("Accuracy Drop When Group Removed")
    ax.set_title("Feature Group Importance\n(cryptanalytic signal source analysis)",
                 fontweight="bold", pad=12)
    ax.axvline(0, color="black", linewidth=0.8)

    plt.tight_layout()
    path = fig_dir / "feature_group_importance.png"
    plt.savefig(path)
    plt.close()
    print(f"  Saved: {path.name}")


# ---------------------------------------------------------------------------
# Figure 5: Confusion matrix for best classical model
# ---------------------------------------------------------------------------

def plot_confusion_matrix(config: dict, fig_dir: Path) -> None:
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder, StandardScaler

    dataset = ROOT / config["paths"]["dataset"]
    if not dataset.exists():
        print("  Skipping confusion matrix — dataset not found")
        return

    df      = pd.read_csv(dataset)
    clf_cfg = config["classical"]
    feat    = config["features"]["names"]

    X     = df[feat].values.astype(np.float64)
    le    = LabelEncoder()
    y     = le.fit_transform(df["label"].values)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=clf_cfg["test_size"],
        stratify=y, random_state=clf_cfg["random_seed"],
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    clf = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05,
        max_depth=6, random_state=clf_cfg["random_seed"],
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm_pct, annot=True, fmt=".2%", cmap="Blues",
        xticklabels=le.classes_, yticklabels=le.classes_,
        ax=ax, linewidths=0.5,
        cbar_kws={"label": "Fraction"},
    )
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("True", fontsize=11)
    ax.set_title("Confusion Matrix — HGB Classifier\n"
                 f"(test accuracy: {(y_pred == y_test).mean():.3f})",
                 fontweight="bold", pad=12)
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)

    plt.tight_layout()
    path = fig_dir / "confusion_matrix.png"
    plt.savefig(path)
    plt.close()
    print(f"  Saved: {path.name}")


# ---------------------------------------------------------------------------
# Import FEATURE_GROUPS for coloring
# ---------------------------------------------------------------------------

try:
    from experiments.classical.ablation import FEATURE_GROUPS
except ImportError:
    FEATURE_GROUPS = {}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(config_path: str = "config.yaml") -> None:
    if not PLOT_AVAILABLE:
        print("ERROR: matplotlib/seaborn not installed.")
        sys.exit(1)

    config  = load_config(config_path)
    fig_dir = ensure_figures_dir(config)
    set_style()

    print(f"Saving figures to: {fig_dir}")

    classical_df, quantum_df = load_results(config)

    print("\nGenerating figures...")
    plot_model_accuracy(classical_df, quantum_df, fig_dir)
    plot_class_recall_heatmap(classical_df, fig_dir)
    plot_low_data_regime(config, fig_dir)
    plot_feature_importance(config, fig_dir)
    plot_group_importance(config, fig_dir)
    plot_confusion_matrix(config, fig_dir)

    print(f"\nAll figures saved to {fig_dir}")
    print("Run compare_results.py for the text summary table.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    main(config_path=args.config)