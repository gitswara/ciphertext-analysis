"""
cipherid -- a cipher-family identifier that knows its limits.

    python -m cipherid.tool build                         # train + calibrate (once, ~1 min)
    python -m cipherid.tool identify "LXFOPVEFRNHR..."    # identify one ciphertext
    python -m cipherid.tool grow "LXFOPVEFRNHR..."        # watch the verdict as letters are added
    python -m cipherid.tool encrypt vigenere "MEET ME AT NOON"   # random key, for live demos
    python -m cipherid.tool                               # interactive shell (same as `shell`)

Output for each ciphertext:
    * calibrated probabilities over the six known families
    * TOO SHORT TO TELL when calibrated confidence is below the abstention
      threshold (chosen on validation data for >= 95% accuracy on answered texts),
      plus how many letters the leading family typically needs
    * NO KNOWN FAMILY FITS when the leading family's attack decrypts the text far
      worse than it decrypts 97.5% of genuine ciphertexts of that family and length
    * a best-effort decryption for small-keyspace families
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from cipherid.analysis import apply_T, temperature_scale
from cipherid.ciphers import CIPHERS, INV, to_codes, to_text
from cipherid.features import extract
from cipherid.generate import LENGTHS
from cipherid.reference import (_affine_keys, _columnar_inverse_perms, _score, _vig_decode_batch,
                                attack_substitution, playfair_possible)
from cipherid.train_ml import load_features

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "models" / "tool.joblib"
TARGET_ACC = 0.95
MIN_LEN = min(LENGTHS)          # below the trained/calibrated range the tool abstains


# ---------------------------------------------------------------------------
# Best-effort decryption (small key spaces only)
# ---------------------------------------------------------------------------

def best_decryption(family: str, ct: np.ndarray) -> tuple[str, str] | None:
    """(plaintext, key description) for families whose keys we can search quickly."""
    if family == "caesar":
        dec = (ct[None, :].astype(np.int16) - np.arange(1, 26)[:, None]) % 26
        k = int(np.argmax(_score(dec)))
        return to_text(dec[k]), f"shift {k + 1}"
    if family == "affine":
        keys = _affine_keys()
        ainv = np.array([INV[a] for a, _ in keys])[:, None]
        b = np.array([b for _, b in keys])[:, None]
        dec = (ainv * (ct[None, :].astype(np.int64) - b)) % 26
        k = int(np.argmax(_score(dec)))
        return to_text(dec[k]), f"a={keys[k][0]}, b={keys[k][1]}"
    if family == "vigenere":
        best = (-np.inf, None)
        for p in (2, 3):                                  # exhaustive
            keys = np.array(np.meshgrid(*[np.arange(26)] * p, indexing="ij")).reshape(p, -1).T.astype(np.int16)
            s = _score(_vig_decode_batch(ct, keys))
            k = int(np.argmax(s))
            if s[k] > best[0]:
                best = (float(s[k]), keys[k])
        rng = np.random.default_rng(0)
        for p in (4, 5):                                  # coordinate ascent with restarts
            if len(ct) < 2 * p:
                continue
            for _ in range(6):
                key = rng.integers(0, 26, size=p).astype(np.int16)
                cur = float(_score(_vig_decode_batch(ct, key[None, :]))[0])
                for _sweep in range(8):
                    improved = False
                    for j in range(p):
                        cand = np.repeat(key[None, :], 26, axis=0)
                        cand[:, j] = np.arange(26)
                        s = _score(_vig_decode_batch(ct, cand))
                        k = int(np.argmax(s))
                        if s[k] > cur + 1e-9:
                            cur, key, improved = float(s[k]), cand[k].copy(), True
                    if not improved:
                        break
                if cur > best[0]:
                    best = (cur, key)
        key = best[1]
        return to_text(_vig_decode_batch(ct, key[None, :])[0]), "key " + to_text(key.astype(np.uint8))
    if family == "columnar":
        inv = _columnar_inverse_perms(len(ct))
        s = np.concatenate([_score(ct[inv[i:i + 8192]]) for i in range(0, len(inv), 8192)])
        k = int(np.argmax(s))
        return to_text(ct[inv[k]]), "best column order (widths 3-8 searched)"
    return None


FIT_FAMILIES = ("caesar", "affine", "vigenere", "columnar", "substitution")   # no fast Playfair attack


def family_fit(family: str, ct: np.ndarray, rng) -> float | None:
    """Per-letter English score of the best decryption under ONE family hypothesis.

    Genuine ciphertexts of that family decrypt to English; a text from an unknown
    cipher that merely *looks* like the family usually does not.
    """
    if family not in FIT_FAMILIES:
        return None
    if family == "substitution":
        s = attack_substitution(ct, rng, chains=16, iters=1500)
    else:
        s = float(_score(to_codes(best_decryption(family, ct)[0])))
    return s / max(len(ct) - 3, 1)


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

@dataclass
class Bundle:
    model: HistGradientBoostingClassifier
    T: float
    tau: float
    needed_len: dict           # family -> letters for >= TARGET_ACC recall (None if never)
    fit_floor: dict            # (family, length) -> low percentile of family_fit on genuine val texts
    classes: list


def build() -> Bundle:
    tr, Xtr = load_features("train")
    va, Xva = load_features("val")
    model = HistGradientBoostingClassifier(max_iter=500, early_stopping=True, random_state=0).fit(Xtr, tr.family)
    classes = list(model.classes_)
    yv = np.searchsorted(classes, va.family.values)
    Pv = model.predict_proba(Xva)
    T = float(temperature_scale(Pv, yv))
    Pv = apply_T(Pv, T)
    conf, correct = Pv.max(1), Pv.argmax(1) == yv

    # abstention threshold: smallest tau with >= TARGET_ACC accuracy on answered val texts
    tau = 1.0
    for t in np.linspace(0.3, 0.999, 300):
        m = conf >= t
        if m.mean() > 0.01 and correct[m].mean() >= TARGET_ACC:
            tau = float(t)
            break

    # letters needed per family: smallest length with recall >= TARGET_ACC
    rec = pd.DataFrame({"L": va.length, "f": va.family, "ok": correct}).groupby(["f", "L"]).ok.mean()
    needed = {}
    for f in classes:
        good = [L for L in LENGTHS if rec.get((f, L), 0) >= TARGET_ACC]
        needed[f] = min(good) if good else None

    # open-set floor: per (family, length), 2.5th percentile of family_fit on genuine val texts
    rng = np.random.default_rng(0)
    floor = {}
    for f in FIT_FAMILIES:
        for L in LENGTHS:
            sub = va[(va.family == f) & (va.length == L) & (va.seed_index < 60)]
            fits = [family_fit(f, to_codes(c), rng) for c in sub.ciphertext]
            floor[(f, L)] = float(np.percentile(fits, 2.5))
        print(f"  open-set floor {f}: " + " ".join(f"{floor[(f, L)]:.2f}" for L in LENGTHS), flush=True)

    b = Bundle(model, T, tau, needed, floor, classes)
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(b, BUNDLE)
    print(f"saved {BUNDLE}  (T={T:.2f}, tau={tau:.3f}, needed={needed})")
    return b


def load() -> Bundle:
    if not BUNDLE.exists():
        sys.exit("No model bundle yet -- run:  python -m cipherid.tool build")
    main_mod = sys.modules["__main__"]
    had = hasattr(main_mod, "Bundle")
    if not had:                      # bundles built via `python -m cipherid.tool` reference __main__.Bundle
        main_mod.Bundle = Bundle
    try:
        b = joblib.load(BUNDLE)
    finally:
        if not had:
            del main_mod.Bundle
    return Bundle(**vars(b)) if type(b) is not Bundle else b


# ---------------------------------------------------------------------------
# Identify
# ---------------------------------------------------------------------------

def _floor_for(b: Bundle, family: str, L: int) -> float | None:
    if (family, LENGTHS[0]) not in b.fit_floor:
        return None
    return float(np.interp(L, LENGTHS, [b.fit_floor[(family, x)] for x in LENGTHS]))


def identify(text: str, b: Bundle, check_unknown: bool = True, decrypt: bool = True) -> dict:
    ct = to_codes(text)
    L = len(ct)
    if L < MIN_LEN:
        return {"length": L, "verdict": "TOO SHORT TO TELL", "probs": {},
                "note": f"the model is trained and calibrated only for {MIN_LEN}+ letters"}
    P = apply_T(b.model.predict_proba(extract(to_text(ct))[None, :]), b.T)[0]
    if not playfair_possible(ct):                     # hard invariant: certainly not Playfair
        P[b.classes.index("playfair")] = 0.0
        P = P / P.sum()
    probs = dict(sorted(zip(b.classes, P), key=lambda kv: -kv[1]))
    top, conf = next(iter(probs.items()))
    out = {"length": L, "probs": probs, "top": top, "confidence": float(conf)}
    if check_unknown:
        fit = family_fit(top, ct, np.random.default_rng(0))
        floor = _floor_for(b, top, L)
        out["family_fit"], out["fit_floor"] = fit, floor
        if fit is not None and floor is not None and fit < floor and conf >= b.tau:
            out["verdict"] = "NO KNOWN FAMILY FITS"
            return out
    if conf < b.tau:
        out["verdict"] = "TOO SHORT TO TELL"
        need = b.needed_len.get(top)
        out["note"] = (f"{top} texts are usually identified reliably from ~{need} letters"
                       if need else f"{top} is not reliably identifiable at any tested length")
        return out
    out["verdict"] = top
    if decrypt:
        d = best_decryption(top, ct)
        if d:
            out["decryption"], out["key"] = d
    return out


def _fmt(r: dict) -> str:
    lines = [f"  length {r['length']}   verdict: {r['verdict']}"]
    if r.get("probs"):
        lines.append("  classifier: " + "  ".join(f"{k} {v:.2f}" for k, v in list(r["probs"].items())[:3]))
    if r["verdict"] == "NO KNOWN FAMILY FITS":
        lines.append(f"  ...but no {r['top']} key decrypts it to English "
                     f"(fit {r['family_fit']:.2f}/letter; genuine {r['top']} texts score above {r['fit_floor']:.2f})")
    if r.get("note"):
        lines.append(f"  {r['note']}")
    if r.get("decryption"):
        lines.append(f"  {r['key']}")
        lines.append(f"  plaintext: {r['decryption']}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(prog="cipherid")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    p = sub.add_parser("identify"); p.add_argument("text"); p.add_argument("--fast", action="store_true")
    p = sub.add_parser("grow"); p.add_argument("text"); p.add_argument("--step", type=int, default=4)
    p = sub.add_parser("encrypt"); p.add_argument("family", choices=sorted(CIPHERS)); p.add_argument("text")
    p.add_argument("--seed", type=int, default=None)
    sub.add_parser("shell", help="interactive session (also the default with no arguments)")
    a = ap.parse_args(sys.argv[1:] or ["shell"])

    if a.cmd == "shell":
        from cipherid.shell import main as shell_main
        shell_main()
        return

    if a.cmd == "build":
        build()
    elif a.cmd == "identify":
        print(_fmt(identify(a.text, load(), check_unknown=not a.fast)))
    elif a.cmd == "grow":
        b = load()
        ct = to_text(to_codes(a.text))
        for L in list(range(a.step, len(ct), a.step)) + [len(ct)]:
            r = identify(ct[:L], b, check_unknown=False, decrypt=False)
            probs = "  ".join(f"{k} {v:.2f}" for k, v in list(r.get("probs", {}).items())[:2])
            print(f"  {L:>4} letters  {r['verdict']:<20} {probs}")
    elif a.cmd == "encrypt":
        rng = np.random.default_rng(a.seed)
        c = CIPHERS[a.family]
        pt = to_codes(a.text)
        if c.needs_even and len(pt) % 2:
            pt = np.append(pt, 23)
        print(to_text(c.encrypt(pt, c.random_key(rng))))


if __name__ == "__main__":
    import cipherid.tool as _tool    # run via the importable module so pickled classes resolve
    _tool.main()
