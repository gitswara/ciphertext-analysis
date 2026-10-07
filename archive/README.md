# Archive

## `v1/` — the RISE version

The first version of this project: 33 statistical features, five classical models and
quantum kernels on Caesar / Vigenère / Playfair ciphertexts of 20–30 letters
(85.6% accuracy), as presented at RISE.

It is kept unchanged for the record. Its two important lessons motivated the current code
in `cipherid/`:

- once one Playfair invariant is stated correctly (no doubled letter *inside an aligned pair*),
  a 3-feature rule reaches 94.4%, beating all five trained models;
- the "cipher-structured" quantum kernel (`v1/experiments/quantum/train_q5_cipher_map.py`) uses only
  diagonal gates after the Hadamards, so its entanglement cancels and the kernel equals a
  classical product of cosines. `demo/v1_quantum_check.py` reproduces this.

Notes
- `v1/requirements.txt` lists v1's (heavier) dependencies.
- The English quadgram table v1 used now lives at `cipherid/data/english_quadgrams.txt`;
  v1 scripts that read `core/features/data/english_quadgrams.txt` will not run as-is.
