"""
Compute every number quoted on the slides from the result files and write
slides/results.tex (LaTeX macros). Missing inputs leave a visible placeholder.

Usage:
    python -m cipherid.slide_numbers
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cipherid.ciphers import playfair_prepare, to_codes
from cipherid.lm import score
from cipherid.reference import playfair_possible

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "slides" / "results.tex"
PENDING = r"\color{muted}[pending]"


def pct(x, d=0):
    return f"{100 * x:.{d}f}\\%"


def _read(name, **kw):
    p = RES / name
    return pd.read_csv(p, **kw) if p.exists() else None


def main():
    m: dict[str, str] = {}

    # ---- real-English accuracy -------------------------------------------
    acc = _read("analysis_accuracy_by_length.csv", index_col="length")
    if acc is not None:
        h = acc["hybrid_features+attacks"]
        f = acc["hgb_features"]
        m["resAccSummary"] = (f"Hybrid (features + attacks): {pct(h[10])} at 10 letters, {pct(h[30])} at 30, "
                              f"{pct(h[100], 1)} at 100. Features alone: {pct(f[30])} at 30.")
        for L, w in ((10, "Ten"), (20, "Twenty"), (30, "Thirty"), (100, "Hundred")):
            m[f"accHybrid{w}"] = pct(h[L])

    # ---- exact world --------------------------------------------------------
    ex = _read("exact_ml_vs_bayes.csv", index_col="length")
    idd = _read("exact_id_distance.csv", index_col=0)
    pairs = _read("exact_pairwise.csv")
    if ex is not None:
        m["resBayesSummary"] = (f"Bayes error: {pct(1 - ex.bayes_acc[4])} at 4 letters, {pct(1 - ex.bayes_acc[12], 1)} "
                                f"at 12, {pct(1 - ex.bayes_acc[20], 1)} at 20. Statistical ML plateaus at "
                                f"{pct(ex.hgb_acc[20])}--{pct(ex.hgb_acc[40])}: it recovers only "
                                f"{pct(ex.hgb_pct_of_optimal[20])} of the achievable accuracy at 20 letters.")
        m["exHgbTwenty"] = pct(ex.hgb_acc[20])
        m["exBayesTwenty"] = pct(ex.bayes_acc[20], 1)
    if idd is not None and pairs is not None:
        d5, d1 = idd.loc["id_distance_0.05"].iloc[0], idd.loc["id_distance_0.01"].iloc[0]
        hard = pairs.sort_values("id_distance_0.01", ascending=False).iloc[0]
        easy = pairs.sort_values("id_distance_0.01").iloc[0]
        m["resIdDistSummary"] = (f"All six families: \\textbf{{{d5:.0f} letters}} for 5\\% error, "
                                 f"\\textbf{{{d1:.0f}}} for 1\\%. Hardest pair: {hard.pair.replace('-', ' vs ')} "
                                 f"({hard['id_distance_0.01']:.0f} letters); easiest: {easy.pair.replace('-', ' vs ')} "
                                 f"({easy['id_distance_0.01']:.0f}).")
        m["idDistFive"] = f"{d5:.0f}"
        m["idDistOne"] = f"{d1:.0f}"

    bk = _read("exact_bestkey_vs_bayes.csv", index_col="length")
    if bk is not None:
        worst = (bk.bayes_acc - bk.bestkey_acc).idxmax()
        m["resBestKeySummary"] = (f"Largest gap at {worst} letters: best-key {pct(bk.bestkey_acc[worst], 1)} vs "
                                  f"full sum {pct(bk.bayes_acc[worst], 1)}.")
        rows = " \\\\\n".join(f"{L} & {pct(r.bayes_acc, 1)} & {pct(r.bestkey_acc, 1)}"
                               for L, r in bk.iterrows() if L in (4, 6, 8, 10, 12, 16, 20))
        m["bestKeyRows"] = rows

    q = _read("exact_quantum.csv")
    if q is not None:
        g = q[q.n_per_class == 200].groupby(["length", "model"]).pct_of_optimal.mean()
        m["resPctOptimalSummary"] = (f"At 200 training texts per family and 16 letters: features {pct(g[(16, 'feat_hgb')])} "
                                     f"of optimal; Z$_{{26}}$ quantum kernel {pct(g[(16, 'q_ent')])}; classical cyclic RBF "
                                     f"{pct(g[(16, 'vonmises')])} (chance $\\approx$ 17\\%).")

    # ---- calibration / abstention / open-set ------------------------------
    cal = _read("analysis_calibration.csv")
    if cal is not None:
        c = cal.set_index("length")
        m["resCalSummary"] = (f"ECE $\\le$ {c.ece_temp.max():.2f} at every length. At 24 letters: {pct(c.loc[24, 'acc@cov1.0'])} "
                              f"answering everything, {pct(c.loc[24, 'acc@cov0.5'], 1)} answering the most confident half.")
    osr = _read("analysis_openset.csv")
    if osr is not None:
        o = osr[osr.score == "hybrid_maxprob"].groupby("length").auroc.mean()
        m["resOpenSummary"] = f"Mean AUROC {o[24]:.2f} at 24 letters, {o[40]:.2f} at 40, {o[100]:.2f} at 100."
    te = _read("tool_eval_summary.csv")
    if te is not None:
        te = te.set_index(["group", "length"])
        k, u = te.loc["known"], te.loc["unseen"]
        get = lambda df, L, col: df.loc[L, col] if col in df.columns else 0.0
        m["resToolSummary"] = (f"On held-out texts at 60 letters: known families {pct(get(k, 60, 'correct'))} correct, "
                               f"{pct(get(k, 60, 'wrong'))} wrong; unseen families {pct(get(u, 60, 'flagged_unknown'))} flagged. "
                               f"At 24 letters it is harder: {pct(get(u, 24, 'wrong'))} of unseen texts still get a confident wrong label.")

    # ---- quantum -----------------------------------------------------------
    ql = _read("quantum_lowdata.csv")
    qf = _read("quantum_features_lowdata.csv")
    if ql is not None:
        g = ql[ql.n_per_class == 200].groupby(["length", "model"]).acc.mean()
        m["resQuantumSummary"] = (f"Z$_{{26}}$ windows (200/family, 60 letters): quantum {pct(g[(60, 'q_ent')])}, no-entanglement "
                                  f"{pct(g[(60, 'q_noent')])}, classical cyclic RBF {pct(g[(60, 'vonmises')])} --- all near chance. "
                                  f"Statistical features: {pct(g[(60, 'feat_logreg')])}.")
    if qf is not None:
        g = qf[qf.n_per_class == 200].groupby(["length", "model"]).acc.mean()
        m["resQuantumFeatSummary"] = (f"On 8 feature components (200/family, 60 letters): quantum {pct(g[(60, 'qfeat_ent')])}, "
                                      f"no-entanglement {pct(g[(60, 'qfeat_noent')])}, classical RBF {pct(g[(60, 'rbf')])}; "
                                      f"all 36 features + HGB {pct(g[(60, 'feat_hgb')])}.")
    conc = _read("quantum_concentration.csv")
    if conc is not None:
        e = conc[conc.entangle].set_index("n_qubits").offdiag_var
        n = conc[~conc.entangle].set_index("n_qubits").offdiag_var
        m["resConcSummary"] = (f"Entangled kernel variance falls from {e[2]:.0e} (2 qubits) to {e[12]:.0e} (12 qubits) --- "
                               f"exponential concentration; without entanglement only to {n[12]:.0e}.").replace("e-0", "e-")
    qd = _read("quantum_diagnostics.csv")
    if qd is not None:
        gcols = [c for c in qd.columns if c.startswith("g_vonmises")]
        gmin = qd[gcols].min(axis=1).max()
        m["resGeoSummary"] = (f"Geometric difference $g \\le$ {gmin:.1f} vs $\\sqrt{{N}} \\approx$ {qd.sqrtN.iloc[0]:.0f}: "
                              f"a classical kernel can match the quantum one on \\emph{{any}} labels.")

    # ---- search gap & Playfair rule-break rate -----------------------------
    ref = _read("reference_test.csv.gz")
    if ref is not None:
        rows = []
        for fam in ("substitution", "playfair"):
            sub = ref[ref.family == fam]
            for L in (20, 40, 100, 200):
                s = sub[sub.length == L]
                gaps = []
                for c, p in zip(s[f"max_{fam}"], s.plaintext):
                    pt = to_codes(p)
                    pt = playfair_prepare(pt) if fam == "playfair" else pt
                    gaps.append(c - score(pt))
                rows.append((fam, L, float(np.median(gaps))))
        g = {(f, L): v for f, L, v in rows}
        fmt = lambda v: f"\\alert{{$+{v:.0f}$}}" if v > 1 else (f"$\\approx 0$" if abs(v) <= 1 else f"${v:.0f}$")
        m["searchGapRows"] = " \\\\\n".join(f"{L} & {fmt(g[('substitution', L)])} & {fmt(g[('playfair', L)])}"
                                            for L in (20, 40, 100, 200))
        vig = ref[(ref.family == "vigenere") & (ref.length == 24)]
        rate = np.mean([not playfair_possible(to_codes(c)) for c in vig.ciphertext])
        m["vigBreaksPlayfair"] = pct(rate)

    defaults = ["resAccSummary", "resBayesSummary", "resIdDistSummary", "resPctOptimalSummary", "resCalSummary",
                "resOpenSummary", "resQuantumSummary", "resQuantumFeatSummary", "resConcSummary", "resGeoSummary",
                "resBestKeySummary", "resToolSummary", "bestKeyRows", "searchGapRows", "vigBreaksPlayfair",
                "idDistFive", "idDistOne", "exHgbTwenty", "exBayesTwenty",
                "accHybridTen", "accHybridTwenty", "accHybridThirty", "accHybridHundred"]
    lines = ["% Auto-generated by cipherid/slide_numbers.py -- do not edit by hand."]
    for k in defaults:
        lines.append(f"\\newcommand{{\\{k}}}{{{m.get(k, PENDING)}}}")
    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
