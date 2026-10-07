"""
Visuals for the demo video -> demo/visuals/*.png (1920x1080-friendly).

    PYTHONPATH=. .venv/bin/python demo/visuals.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "demo" / "visuals"
OUT.mkdir(parents=True, exist_ok=True)

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "text.color": INK, "font.size": 16})


def pipeline():
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#eef4fc", ec=BLUE, fs=16, weight="normal"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    fc=fc, ec=ec, lw=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, weight=weight)

    def arrow(x0, y0, x1, y1, label=None, side="right"):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=2, color=INK2))
        if label:
            ax.text((x0 + x1) / 2 + (0.15 if side == "right" else -0.15), (y0 + y1) / 2, label,
                    ha="left" if side == "right" else "right", va="center", fontsize=14, color=INK2)

    ax.text(0.4, 8.4, "How cipherid decides", fontsize=26, weight="bold")
    box(0.4, 6.6, 3.2, 1.0, "ciphertext", fc="#f3f2ee", ec=MUTED, weight="bold")
    box(4.4, 6.6, 3.6, 1.0, "36 statistical features")
    box(8.8, 6.6, 3.4, 1.0, "boosted-tree classifier")
    box(12.9, 6.6, 2.7, 1.0, "Playfair rules\n(hard checks)", fs=14)
    arrow(3.6, 7.1, 4.4, 7.1)
    arrow(8.0, 7.1, 8.8, 7.1)
    arrow(12.2, 7.1, 12.9, 7.1)

    box(10.6, 4.4, 5.0, 1.1, "confident enough?", fc="#fff7e6", ec="#eda100")
    arrow(14.25, 6.6, 13.1, 5.5)
    box(10.6, 2.3, 5.0, 1.0, "TOO SHORT TO TELL\n+ how many letters it needs", fc="#fdeee7", ec=ORANGE, fs=14)
    arrow(13.1, 4.4, 13.1, 3.3, "no")

    box(4.4, 4.4, 5.2, 1.1, "attack that family:\nsearch keys, decrypt", fs=15)
    arrow(10.6, 4.95, 9.6, 4.95)
    ax.text(10.1, 5.2, "yes", ha="center", va="bottom", fontsize=14, color=INK2)
    box(0.4, 4.4, 3.2, 1.1, "score the result with\nan English language model", fs=13)
    arrow(4.4, 4.95, 3.6, 4.95)

    box(0.4, 2.3, 4.6, 1.0, "decrypts as well as\ngenuine texts do?", fc="#fff7e6", ec="#eda100", fs=15)
    arrow(2.0, 4.4, 2.0, 3.3)
    box(0.4, 0.4, 4.6, 1.0, "NO KNOWN FAMILY FITS", fc="#fdeee7", ec=ORANGE, weight="bold")
    arrow(2.0, 2.3, 2.0, 1.4, "no")
    box(5.8, 0.4, 5.0, 1.0, "verdict + key + plaintext", fc="#e8f7f1", ec=AQUA, weight="bold")
    arrow(5.0, 2.8, 6.8, 1.4, "yes")

    ax.text(15.6, 0.9, "key search: exhaustive where keys can be\nenumerated, simulated annealing where not",
            ha="right", va="center", fontsize=12, color=MUTED)
    fig.savefig(OUT / "pipeline.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def gap():
    acc = pd.read_csv(ROOT / "results" / "exact_ml_vs_bayes.csv", index_col="length")
    x = acc.index.values
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.plot(x, acc.bayes_acc, color=BLUE, lw=4, marker="o", ms=9, mec=SURFACE, mew=2)
    ax.plot(x, acc.hgb_acc, color=ORANGE, lw=4, marker="o", ms=9, mec=SURFACE, mew=2)
    ax.fill_between(x, acc.hgb_acc, acc.bayes_acc, color=BLUE, alpha=0.10, lw=0)
    ax.annotate("best possible\n(exact Bayes limit)", (x[-1], acc.bayes_acc.iloc[-1]), xytext=(14, 0),
                textcoords="offset points", va="center", fontsize=18, color=INK2)
    ax.annotate("statistical ML", (x[-1], acc.hgb_acc.iloc[-1]), xytext=(14, 0),
                textcoords="offset points", va="center", fontsize=18, color=INK2)
    ax.text(26, 0.86, "the missing information\nlives in attempted decryptions", fontsize=20,
            color=BLUE, ha="center", weight="semibold")
    ax.set_xticks(x, [str(v) for v in x])
    ax.set_ylim(0, 1.03)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("ciphertext length (letters)", color=INK2, fontsize=18)
    ax.set_ylabel("identification accuracy", color=INK2, fontsize=18)
    ax.set_title("At 20 letters: 99.7% is possible, statistics get 70%", loc="left", fontsize=26, weight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK2)
    ax.grid(True, color=GRID)
    ax.text(x[0], 0.04, "under a model of English I can solve exactly; 6 cipher families", fontsize=13, color=MUTED)
    fig.savefig(OUT / "gap.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def versions():
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.axis("off")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.text(0.5, 8.2, "How the project evolved", fontsize=28, weight="bold")
    cols = [
        ("v1  (RISE)", ["33 features, 5 ML models", "+ a 'quantum' classifier", "85.6% accuracy"], MUTED),
        ("what broke", ["a 3-feature rule: 94.4%", "(one Playfair rule,", "stated correctly)",
                        "quantum entanglement", "cancelled out"], ORANGE),
        ("v2  (now)", ["exact limit of what", "can be known", "ML measured against it",
                       "a tool that decrypts,", "abstains, flags unknowns"], BLUE),
    ]
    for i, (head, lines, c) in enumerate(cols):
        x = 0.5 + i * 5.3
        ax.add_patch(FancyBboxPatch((x, 1.0), 4.8, 6.4, boxstyle="round,pad=0.02,rounding_size=0.2",
                                    fc=SURFACE, ec=c, lw=3))
        ax.text(x + 0.35, 6.7, head, fontsize=22, weight="bold", color=c)
        for j, line in enumerate(lines):
            ax.text(x + 0.35, 5.7 - j * 0.85, line, fontsize=15, color=INK)
    for i in range(2):
        ax.annotate("", (0.5 + (i + 1) * 5.3 - 0.05, 4.2), (0.5 + i * 5.3 + 4.85, 4.2),
                    arrowprops=dict(arrowstyle="-|>", lw=3, color=INK2))
    fig.savefig(OUT / "versions.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    pipeline()
    gap()
    versions()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
