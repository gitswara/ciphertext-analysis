# How short is too short? Identifying classical ciphers near the information limit

Cipher-family identification from short ciphertexts, measured against the
**exact Bayes-optimal limit**, with statistical ML, cryptanalytic attacks, a
Z26-structured quantum kernel, and a tool that abstains and flags unknown ciphers.

The code lives in `cipherid/`. The original RISE version (v1) is preserved in `archive/v1/`.

## Main findings

| | |
|---|---|
| Exact limit (exact world) | Bayes error 60% at 4 letters → 7.6% at 12 → 0.3% at 20. Family determined to 5% / 1% error by **13 / 17 letters**. |
| Statistical ML vs the limit | Gradient boosting on 36 statistical features recovers only **~70%** of the achievable accuracy at 20 letters: it cannot tell Vigenère, Beaufort and noise apart. |
| Best key vs all keys | Best-key scoring is within 0.5 points of optimal from 10 letters on: the gap is from *not decrypting*, not from approximating the sum. |
| Real English (Gutenberg) | Features + attack scores: 66% at 10 letters, 96% at 30, 99.8% at 100 (6 families, chance 17%). |
| Reliability | Calibration error ≤ 0.04 at every length; open-set AUROC 0.80 at 24 letters → 1.00 at 100. |
| Quantum | The Z26 kernel is genuinely non-classical (tested), but ties a same-input classical kernel, concentrates exponentially, and has geometric difference ≈ 1.8 ≪ √N. No advantage. |

## Quick start

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
bin/cipherid                       # interactive shell (the trained model ships in models/tool.joblib)
```

```
cipherid> QNXEPKTMDCGN
  length 12   verdict: TOO SHORT TO TELL
  classifier: affine 0.56  playfair 0.18  vigenere 0.16
  affine texts are usually identified reliably from ~16 letters
cipherid> encrypt caesar meet me by the old clock tower at nine tonight
  XPPEXPMJESPZWONWZNVEZHPCLEYTYPEZYTRSE
cipherid> id
  length 37   verdict: caesar
  classifier: caesar 1.00  vigenere 0.00  substitution 0.00
  shift 11
  plaintext: MEETMEBYTHEOLDCLOCKTOWERATNINETONIGHT
```

Shell commands: paste a ciphertext · `encrypt <family> <message>` · `id` · `fast` (skip the
unknown-cipher check) · `grow` · `families` · `help` · `quit`.
One-shot equivalents: `bin/cipherid identify "<text>"`, `bin/cipherid grow "<text>"`,
`bin/cipherid encrypt <family> "<message>"`.

## Layout

```
cipherid/        the code (pipeline modules + tool + shell); cipherid/data/ holds the quadgram table
tests/           22 tests: cipher correctness, Playfair invariants, LM/Bayes normalisation, quantum checks
bin/cipherid     CLI wrapper
demo/            demo-video script, plan, ciphertexts and visuals
slides/          colloquium deck (Beamer); slides/results.tex is generated
results/         summary tables and figures (large raw outputs are git-ignored)
models/          tool.joblib -- the trained, calibrated tool bundle
data/            generated benchmark + Gutenberg corpus (git-ignored; regenerate below)
archive/v1/      the original RISE version, kept for the record (see archive/README.md)
```

## Reproduce everything

```bash
# 1. plaintext corpus: 11 public-domain Project Gutenberg novels
mkdir -p data/corpus && for id in 1342 84 11 1661 2701 98 74 345 1260 76 1400; do
  curl -sfL -o data/corpus/pg$id.txt "https://www.gutenberg.org/cache/epub/$id/pg$id.txt"; done

# 2. pipeline
PYTHONPATH=. .venv/bin/python -m pytest tests/                    # cipher, LM, Bayes and quantum tests
PYTHONPATH=. .venv/bin/python -m cipherid.generate                # real-English benchmark  -> data/
PYTHONPATH=. .venv/bin/python -m cipherid.train_ml                # features + ML           -> results/
PYTHONPATH=. .venv/bin/python -m cipherid.reference --split val --per 100
PYTHONPATH=. .venv/bin/python -m cipherid.reference --split test --per 200
PYTHONPATH=. .venv/bin/python -m cipherid.reference --split test_open --per 100
PYTHONPATH=. .venv/bin/python -m cipherid.analysis                # accuracy, calibration, open-set
PYTHONPATH=. .venv/bin/python -m cipherid.bayes                   # exact world + exact posteriors
PYTHONPATH=. .venv/bin/python -m cipherid.bayes_analysis          # ML/quantum vs limit, id distance
PYTHONPATH=. .venv/bin/python -m cipherid.bayes_bestkey           # best key vs sum over keys
PYTHONPATH=. .venv/bin/python -m cipherid.quantum_exp             # Z26 kernel vs controls + diagnostics
PYTHONPATH=. .venv/bin/python -m cipherid.quantum_features_exp    # same circuit on feature inputs
bin/cipherid build                                                # retrain + calibrate the tool
PYTHONPATH=. .venv/bin/python -m cipherid.tool_eval               # tool verdicts on held-out texts
PYTHONPATH=. .venv/bin/python -m cipherid.figures                 # -> results/figures/
PYTHONPATH=. .venv/bin/python -m cipherid.slide_numbers           # -> slides/results.tex
cd slides && tectonic -X compile main.tex                         # -> slides/main.pdf
```

## Modules

| Module | Purpose |
|---|---|
| `ciphers.py` | 10 cipher families over integer-coded text |
| `corpus.py`, `generate.py` | Gutenberg plaintexts (book-level split); exact-length benchmark |
| `lm.py`, `features.py` | quadgram model; 36 statistical features |
| `reference.py` | attack every family hypothesis (exhaustive search / simulated annealing) |
| `bayes.py`, `bayes_analysis.py`, `bayes_bestkey.py` | exact world, exact posteriors, identification distance |
| `quantum.py`, `quantum_exp.py`, `quantum_features_exp.py` | Z26 kernel, controls, concentration, geometric difference |
| `analysis.py`, `figures.py`, `slide_numbers.py` | results tables, figures, slide macros |
| `tool.py`, `shell.py`, `tool_eval.py` | the `cipherid` tool, interactive shell, and evaluation |
