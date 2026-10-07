# Subconscious demo video — plan

Target length **3:15–3:40**. Story in one line: *I built a cipher identifier; the interesting part
turned out to be teaching it when there isn't enough information to answer — and I got there by
finding what was wrong with my own first version.*

Every number below was produced by the code in this repo.

---

## 0. Setup (do once, before recording)

```bash
cd ~/ciphertext_analysis
export PS1='%1~ $ '                       # short prompt: hides username and full path
clear
bin/cipherid identify QNXEPKTMDCGN         # warm-up run so the model is loaded and cached
cat demo/vigenere.txt demo/autokey.txt     # the two pre-made ciphertexts (seed 11)
```

- Terminal font **22–24 pt**, window 1920×1080, light theme (matches the visuals).
- Close notifications (Do Not Disturb). Quit apps that use CPU (each `identify` takes ~2 s when idle).
- Editor for the code shots: VS Code, font 18+, minimap off, one file per shot, scroll to the line first.
- Have `demo/visuals/` open in Preview for the full-screen cards.

The two ciphertexts were made with:

```bash
MSG="THE ENEMY WILL ATTACK THE NORTHERN BRIDGE AT DAWN TOMORROW MORNING SO PREPARE THE DEFENCES"
bin/cipherid encrypt vigenere "$MSG" --seed 11 > demo/vigenere.txt
bin/cipherid encrypt autokey  "$MSG" --seed 11 > demo/autokey.txt
```

---

## 1. Script and shot list

| Time | Screen | Say |
|---|---|---|
| **0:00–0:20** | Face cam (or terminal, cursor blinking) | "I spent the last few months building a tool that looks at an encrypted message and tells you what cipher made it. What I'm proudest of isn't that it makes predictions — it's that I taught it when *not* to." |
| **0:20–0:35** | Terminal: `bin/cipherid identify QNXEPKTMDCGN` | "Twelve letters." *(output appears)* "It says: too short to tell — and roughly how many letters it would need." |
| **0:35–1:00** | Terminal: `bin/cipherid identify "$(cat demo/vigenere.txt)"` | "Give it 76 letters and it says Vigenère — and it doesn't stop at a label. For the cipher it suspects, it actually searches for the key, decrypts, and checks the result reads like English. Here's the key and the original message." |
| **1:00–1:30** | Terminal: `bin/cipherid identify "$(cat demo/autokey.txt)"`. Zoom on the `classifier:` line, then the `...but no vigenere key` line | "This one is a cipher it was never trained on. The classifier is 100% sure it's Vigenère — and completely wrong. But no Vigenère key decrypts it to English, so the tool says: no known family fits. One of the biggest things I learned: confidence isn't correctness, so the system has to check itself." |
| **1:30–1:40** | Full-screen card: `demo/visuals/pipeline.png` | "Under the hood: statistical features into a boosted-tree classifier, hard rules that can rule a cipher out with certainty, then an actual attack on the leading hypothesis, scored with an English language model." |
| **1:40–2:20** | Card: `demo/visuals/versions.png` → terminal: `PYTHONPATH=. .venv/bin/python demo/v1_quantum_check.py` | "The first version was a lot worse. Thirty-three features, five models, a quantum classifier — 85.6%. Then I found two embarrassing things. Once I stated one Playfair rule correctly, a three-feature rule beat all my trained models. And my quantum circuit — the entanglement cancelled out. Here's the check:" *(output: 3.5e-16)* "the quantum kernel equals a one-line classical formula to fifteen decimal places. So instead of hiding that, I rebuilt the project around it." |
| **2:20–2:50** | Code shots, ~6 s each (see §2): `tool.py` → `reference.py` → `test_quantum.py` | "The rebuild: exhaustive key search where keys can be enumerated, simulated annealing where there are 26-factorial of them, calibrated abstention, an unknown-cipher check — and tests that make sure the new quantum circuit can't secretly be classical again." |
| **2:50–3:20** | Card: `demo/visuals/gap.png` (maybe animate the shaded gap in) | "Then I asked a better question: how much can a short ciphertext reveal *at all*? For ciphers where I can enumerate every key, I computed the exact best-possible classifier. At 20 letters, near-perfect identification is possible — 99.7%. Standard statistical ML gets 70%. The missing information lives in the attempted decryptions — which is exactly why the tool decrypts." |
| **3:20–3:40** | Face cam | "I'm proud of this because almost every interesting result came from finding something wrong with my own earlier work — and fixing it with controls that could have proven me wrong. Build it, interrogate it, rebuild it until I understand why it works. That's how I like to build." |

**Wording to keep exact** (technically defensible if they ask):
- "*Under a model of English I can solve exactly*, near-perfect identification is possible at 20 letters." (Don't say "provably" without that qualifier.)
- "I *measured* how trustworthy its confidence is and taught it to abstain." (The model was already well calibrated; the abstention threshold and the unknown check are what I added.)
- "a three-feature rule beat all my trained models" — 94.4% vs 85.6%.

---

## 2. Code to show (2–6 s each, highlight the lines)

| Shot | File : lines | What to highlight | Why it's on screen |
|---|---|---|---|
| A | `cipherid/tool.py:200-231` (`identify`) | L207 hard Playfair rule · L213-219 unknown-cipher check · L220 abstain | The whole decision in ~30 lines |
| B | `cipherid/reference.py:169` (`attack_substitution`) | the annealing loop | "simulated annealing over 26! keys" |
| C | `cipherid/bayes.py:122` (`log_marginals`) | `_lse10` sums over keys | optional, for the "exact limit" beat |
| D | `tests/test_quantum.py:30` (`test_entangled_kernel_is_not_a_product_kernel`) | the two `assert` lines at the end | the guard against the v1 mistake |
| E | `archive/v1/experiments/quantum/train_q5_cipher_map.py:64` (v1 circuit) | the `rz`/`cz` lines | optional: "every gate here commutes" |

Optional 2 s credibility shot: `PYTHONPATH=. .venv/bin/python -m pytest -q tests/` → `22 passed` (speed up ×4 in edit).

**Do not show**: `results/*.csv` dumps, long training logs, the LaTeX deck.

---

## 3. Recording

- Record terminal and code as separate clips (QuickTime → New Screen Recording, or OBS). Face cam
  separately (or OBS picture-in-picture, bottom-right, small).
- Type commands live (authentic) but keep a cheat sheet off-screen; paste the long `$(cat …)` parts.
- Record each terminal beat 2–3 times; keep the cleanest.
- Read the script aloud twice before recording; then talk naturally from the bullet points — don't read.

## 4. Editing (iMovie, CapCut, Descript or DaVinci Resolve)

- **Cut every wait.** Each `identify` takes ~2 s — trim to the moment the output lands.
- **Zoom/crop** onto the verdict line for each run (punch-in 150–200%), 1–2 s hold.
- **Captions** for the three verdicts: "TOO SHORT TO TELL", "vigenere → plaintext recovered",
  "classifier: 100% sure… and wrong". Burned-in subtitles for all speech help (Descript/CapCut auto-captions).
- Cards (`pipeline.png`, `versions.png`, `gap.png`) full screen, 4–8 s each, simple cross-dissolve.
- Optional: on `gap.png`, fade in the orange line after the blue one.
- Music: none, or very quiet. Voice clarity matters more.
- Export 1080p, check audio levels, watch once at 1× on a phone.

## 5. Likely follow-up questions (have one-sentence answers ready)

| Question | Answer |
|---|---|
| "What's the 'exact limit' exactly?" | For ciphers whose keys I can enumerate, I sum the plaintext likelihood over every key: that's the Bayes-optimal classifier under a Markov model of English. |
| "Why does ML fall short?" | Vigenère, Beaufort and random noise have the same summary statistics; only decrypting separates them. |
| "Did the quantum part work?" | It's genuinely quantum now (tested), but it ties a classical kernel on the same input. I report it as a careful negative result. |
| "What would you do next?" | Apply the same "measure against the optimum" idea to real crypto misuse — e.g. detecting keystream reuse in network traffic. |
| "How big is it?" | ~2,800 lines of Python in `cipherid/`, 22 tests, ~227k generated ciphertexts, figures and a 47-slide deck from the same pipeline. |
