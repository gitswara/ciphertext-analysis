import itertools

import numpy as np

from cipherid import bayes
from cipherid.ciphers import to_codes


def test_lm_is_normalised():
    # sum of P over all strings of length 4 must be 1 (26^4 strings)
    allq = np.array(list(itertools.product(range(26), repeat=4)), dtype=np.int64)
    total = np.sum(10.0 ** bayes.loglik(allq))
    assert abs(total - 1) < 1e-9


def test_marginals_are_normalised_for_short_length():
    """Each family's P(c|f) must sum to 1 over all ciphertexts of length 4."""
    allc = np.array(list(itertools.product(range(26), repeat=4)), dtype=np.uint8)
    rng = np.random.default_rng(0)
    sub = allc[rng.choice(len(allc), 4000, replace=False)]
    # Monte-Carlo check of normalisation: mean P(c|f) * 26^4 ~= 1
    vals = {f: [] for f in bayes.EXACT_FAMILIES}
    for c in sub:
        for f, v in bayes.log_marginals(c).items():
            vals[f].append(10 ** v)
    for f, v in vals.items():
        est = np.mean(v) * 26 ** 4
        assert 0.85 < est < 1.15, (f, est)


def test_sampler_matches_model():
    rng = np.random.default_rng(1)
    pts = bayes.sample_plaintexts(20000, 4, rng)
    # empirical frequency of the most likely quadgram vs model probability
    ll = bayes.loglik(pts)
    top = pts[np.argmax(ll)]
    p_model = 10 ** bayes.loglik(top[None, :])[0]
    p_emp = np.mean(np.all(pts == top, axis=1))
    assert abs(p_emp - p_model) < 4 * np.sqrt(p_model / 20000) + 1e-4


def test_posterior_identifies_long_caesar():
    rng = np.random.default_rng(2)
    pt = bayes.sample_plaintexts(1, 40, rng)[0]
    ct = ((pt.astype(int) + 7) % 26).astype(np.uint8)
    lm = bayes.log_marginals(ct)
    assert max(lm, key=lm.get) == "caesar"
