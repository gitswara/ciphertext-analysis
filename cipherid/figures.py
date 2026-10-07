"""
Talk/paper figures from results/*.csv  ->  results/figures/*.png

Palette: validated categorical slots 1-4 (light mode). Slots 3-4 are below 3:1
contrast on the surface, so every series is direct-labelled at its line end.

Usage:
    python -m cipherid.figures
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 12,
    "axes.titlesize": 14, "axes.titleweight": "semibold", "legend.frameon": False,
})


def _line(ax, x, y, color, label, band=None, end_label=True):
    ax.plot(x, y, color=color, lw=2, marker="o", ms=5, mec=SURFACE, mew=1.5, label=label, zorder=3)
    if band is not None:
        ax.fill_between(x, y - band, y + band, color=color, alpha=0.12, lw=0, zorder=1)
    if end_label:
        ax.__dict__.setdefault("_end_labels", []).append((x[-1], y[-1], label))


def _place_end_labels(ax, fontsize=11):
    """Direct labels at line ends, nudged apart vertically so they never collide."""
    items = getattr(ax, "_end_labels", [])
    if not items:
        return
    fig = ax.figure
    fig.canvas.draw()
    to_px = ax.transData.transform
    min_gap_px = 1.15 * fontsize * fig.dpi / 72
    top = ax.transAxes.transform((0, 1))[1]
    pts = sorted(((to_px((x, y))[1], x, y, lab) for x, y, lab in items), key=lambda t: -t[0])
    placed = []
    for py, x, y, lab in pts:                      # stack downward from the top
        py = min(py, top)
        if placed and placed[-1][0] - py < min_gap_px:
            py = placed[-1][0] - min_gap_px
        placed.append((py, x, y, lab))
    for py, x, y, lab in placed:
        dy = py - to_px((x, y))[1]
        ax.annotate(lab, (x, y), xytext=(8, dy * 72 / fig.dpi), textcoords="offset points",
                    va="center", color=INK2, fontsize=fontsize, annotation_clip=False)


def _finish(fig, name):
    for ax in fig.axes:
        _place_end_labels(ax)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / f"{name}.png")


def accuracy_vs_length():
    acc = pd.read_csv(RES / "analysis_accuracy_by_length.csv", index_col="length")
    series = [("reference_rule", "Attack rule (no learning)"),
              ("reference_combiner", "Attack scores + calibrated LR"),
              ("hgb_features", "Statistical features + HGB"),
              ("hybrid_features+attacks", "Features + attacks (hybrid)")]
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    x = acc.index.values
    for (col, label), c in zip(series, SLOTS):
        _line(ax, x, acc[col].values, c, label)
    ax.axhline(1 / 6, color=MUTED, lw=1, ls="--")
    ax.annotate("chance (6 families)", (x[0], 1 / 6), xytext=(0, 6), textcoords="offset points", color=MUTED, fontsize=10)
    ax.set_xscale("log")
    ax.set_xticks(x, [str(v) for v in x])
    ax.minorticks_off()
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Ciphertext length (characters)")
    ax.set_ylabel("Identification accuracy")
    ax.set_title("Cipher-family identification vs ciphertext length", loc="left")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.12), fontsize=10)
    _finish(fig, "accuracy_vs_length")


def quantum_lowdata():
    df = pd.read_csv(RES / "quantum_lowdata.csv")
    feats = df[df.model.str.startswith("feat_")]
    best_feat = feats.groupby("model").acc.mean().idxmax()
    series = [("q_ent", "Z26 quantum kernel"), ("q_noent", "same, no entanglement"),
              ("vonmises", "classical cyclic RBF (same input)"), (best_feat, f"stat. features ({best_feat[5:]})")]
    lengths = sorted(df.length.unique())
    fig, axes = plt.subplots(1, len(lengths), figsize=(12, 4.8), sharey=True)
    for ax, L in zip(np.atleast_1d(axes), lengths):
        d = df[df.length == L]
        for (model, label), c in zip(series, SLOTS):
            g = d[d.model == model].groupby("n_per_class").acc
            x = g.mean().index.values
            _line(ax, x, g.mean().values, c, label, band=g.std().values, end_label=False)
        ax.axhline(1 / 6, color=MUTED, lw=1, ls="--")
        ax.set_xscale("log")
        ax.set_xticks(x, [str(v) for v in x])
        ax.minorticks_off()
        ax.set_title(f"L = {L} characters", loc="left")
        ax.set_xlabel("Training ciphertexts per family")
    np.atleast_1d(axes)[0].set_ylabel("Test accuracy (mean ± sd, 5 seeds)")
    np.atleast_1d(axes)[0].set_ylim(0, 1.02)
    np.atleast_1d(axes)[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=10)
    fig.suptitle("Low-data regime: quantum kernel vs matched classical controls", x=0.01, ha="left",
                 fontsize=14, fontweight="semibold")
    _finish(fig, "quantum_lowdata")


def quantum_features():
    df = pd.read_csv(RES / "quantum_features_lowdata.csv")
    series = [("qfeat_ent", "quantum kernel"), ("qfeat_noent", "same, no entanglement"),
              ("rbf", "classical RBF (same 8 inputs)"), ("feat_hgb", "HGB on all 36 features")]
    lengths = sorted(df.length.unique())
    fig, axes = plt.subplots(1, len(lengths), figsize=(12, 4.8), sharey=True)
    for ax, L in zip(np.atleast_1d(axes), lengths):
        d = df[df.length == L]
        for (model, label), c in zip(series, SLOTS):
            g = d[d.model == model].groupby("n_per_class").acc
            x = g.mean().index.values
            _line(ax, x, g.mean().values, c, label, band=g.std().values, end_label=False)
        ax.axhline(1 / 6, color=MUTED, lw=1, ls="--")
        ax.set_xscale("log")
        ax.set_xticks(x, [str(v) for v in x])
        ax.minorticks_off()
        ax.set_title(f"L = {L} characters", loc="left")
        ax.set_xlabel("Training ciphertexts per family")
    np.atleast_1d(axes)[0].set_ylabel("Test accuracy (mean ± sd, 5 seeds)")
    np.atleast_1d(axes)[0].set_ylim(0, 1.02)
    np.atleast_1d(axes)[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=10)
    fig.suptitle("Same circuit, good inputs: quantum = classical", x=0.01, ha="left",
                 fontsize=14, fontweight="semibold")
    _finish(fig, "quantum_features")


def concentration():
    df = pd.read_csv(RES / "quantum_concentration.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for (ent, label), c in zip([(True, "entangled"), (False, "no entanglement")], SLOTS):
        d = df[df.entangle == ent]
        _line(ax, d.n_qubits.values, d.offdiag_var.values, c, label)
    ax.set_yscale("log")
    ax.set_xlabel("Qubits (window size)")
    ax.set_ylabel("Variance of off-diagonal kernel values")
    ax.set_title("Kernel concentration on real ciphertext windows", loc="left")
    _finish(fig, "kernel_concentration")


def risk_coverage():
    cal = pd.read_csv(RES / "analysis_calibration.csv")
    fig, ax = plt.subplots(figsize=(9, 5))
    x = cal.length.values
    for (col, label), c in zip([("acc@cov1.0", "answer everything"), ("acc@cov0.75", "abstain on 25%"),
                                ("acc@cov0.5", "abstain on 50%")], SLOTS):
        _line(ax, x, cal[col].values, c, label)
    ax.set_xscale("log")
    ax.set_xticks(x, [str(v) for v in x])
    ax.minorticks_off()
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Ciphertext length (characters)")
    ax.set_ylabel("Accuracy on answered ciphertexts")
    ax.set_title("Knowing when to say 'too short to tell'", loc="left")
    _finish(fig, "risk_coverage")


def openset():
    osr = pd.read_csv(RES / "analysis_openset.csv")
    best = osr.groupby("score").auroc.mean().idxmax()
    d = osr[osr.score == best]
    fig, ax = plt.subplots(figsize=(9, 5))
    for fam, c in zip(sorted(d.ood_family.unique()), SLOTS):
        s = d[d.ood_family == fam].sort_values("length")
        _line(ax, s.length.values, s.auroc.values, c, fam)
    ax.axhline(0.5, color=MUTED, lw=1, ls="--")
    x = sorted(d.length.unique())
    ax.set_xscale("log")
    ax.set_xticks(x, [str(v) for v in x])
    ax.minorticks_off()
    ax.set_ylim(0.3, 1.02)
    ax.set_xlabel("Ciphertext length (characters)")
    ax.set_ylabel("AUROC (known vs unseen family)")
    ax.set_title("Detecting cipher families never seen in training", loc="left")
    _finish(fig, "openset_auroc")


def bayes_limit():
    acc = pd.read_csv(RES / "exact_ml_vs_bayes.csv", index_col="length")
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    x = acc.index.values
    for (col, label), c in zip([("bayes_acc", "Bayes-optimal (exact limit)"), ("hgb_acc", "Statistical features + HGB"),
                                ("logreg_acc", "Statistical features + LogReg")], SLOTS):
        _line(ax, x, acc[col].values, c, label)
    ax.axhline(1 / 6, color=MUTED, lw=1, ls="--")
    ax.annotate("chance (6 families)", (x[0], 1 / 6), xytext=(0, 6), textcoords="offset points", color=MUTED, fontsize=10)
    ax.set_xticks(x, [str(v) for v in x])
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Ciphertext length (characters)")
    ax.set_ylabel("Identification accuracy")
    ax.set_title("Exact world: no method can beat the blue line", loc="left")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.12), fontsize=10)
    _finish(fig, "bayes_limit")


def identification_distance():
    pairs = pd.read_csv(RES / "exact_pairwise.csv")
    hardest = pairs.sort_values("id_distance_0.01", ascending=False).head(4)
    errcols = [c for c in pairs.columns if c.startswith("err_L")]
    Ls = np.array([int(c[5:]) for c in errcols])
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for (_, r), c in zip(hardest.iterrows(), SLOTS):
        y = np.clip(r[errcols].values.astype(float), 1e-6, None)
        _line(ax, Ls, y, c, r["pair"].replace("-", " vs "), end_label=False)
    for e, lab in [(0.05, "5%"), (0.01, "1%")]:
        ax.axhline(e, color=MUTED, lw=1, ls="--")
        ax.annotate(lab, (Ls[0], e), xytext=(0, 4), textcoords="offset points", color=MUTED, fontsize=10)
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 0.6)
    ax.set_xlabel("Ciphertext length (characters)")
    ax.set_ylabel("Bayes error (two families)")
    ax.set_title("Hardest family pairs", loc="left")
    ax.legend(loc="lower left", fontsize=10)
    _finish(fig, "identification_distance")


def pct_of_optimal():
    q = pd.read_csv(RES / "exact_quantum.csv")
    series = [("q_ent", "Z26 quantum kernel"), ("q_noent", "same, no entanglement"),
              ("vonmises", "classical cyclic RBF (same input)"), ("feat_hgb", "stat. features (HGB)")]
    lengths = sorted(q.length.unique())
    fig, axes = plt.subplots(1, len(lengths), figsize=(12, 4.8), sharey=True)
    for ax, L in zip(np.atleast_1d(axes), lengths):
        d = q[q.length == L]
        for (model, label), c in zip(series, SLOTS):
            g = d[d.model == model].groupby("n_per_class").pct_of_optimal
            x = g.mean().index.values
            _line(ax, x, g.mean().values, c, label, band=g.std().values, end_label=False)
        ax.axhline(1.0, color=MUTED, lw=1, ls="--")
        ax.set_xscale("log")
        ax.set_xticks(x, [str(v) for v in x])
        ax.minorticks_off()
        ax.set_title(f"L = {L} characters (Bayes accuracy {d.bayes_acc.iloc[0]:.0%})", loc="left")
        ax.set_xlabel("Training ciphertexts per family")
    np.atleast_1d(axes)[0].set_ylabel("Accuracy as fraction of the optimum")
    np.atleast_1d(axes)[0].set_ylim(0, 1.05)
    np.atleast_1d(axes)[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=10)
    fig.suptitle("How much of the achievable accuracy does each model recover?", x=0.01, ha="left",
                 fontsize=14, fontweight="semibold")
    _finish(fig, "pct_of_optimal")


def main():
    for fn in [accuracy_vs_length, risk_coverage, openset, quantum_lowdata, concentration,
               bayes_limit, identification_distance, pct_of_optimal, quantum_features]:
        try:
            fn()
        except FileNotFoundError as e:
            print(f"skip {fn.__name__}: {e.filename} missing")


if __name__ == "__main__":
    main()
