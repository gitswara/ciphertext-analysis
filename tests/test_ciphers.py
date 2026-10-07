import numpy as np
import pytest

from cipherid.ciphers import CIPHERS, J, playfair_prepare, to_codes, to_text
from cipherid.generate import LENGTHS, make_sample
from cipherid.corpus import load_split
from cipherid import lm

PT = to_codes("THEQUICKBROWNFOXJUMPSOVERTHELAZYDOGANDSOMEMOREBALLOONS")


@pytest.mark.parametrize("name", [n for n, c in CIPHERS.items() if c.decrypt is not None])
def test_roundtrip(name):
    rng = np.random.default_rng(0)
    c = CIPHERS[name]
    for _ in range(50):
        key = c.random_key(rng)
        pt = PT[: len(PT) // 2 * 2] if c.needs_even else PT
        ct = c.encrypt(pt, key)
        dec = c.decrypt(ct, key)
        if name == "playfair":
            prepared = playfair_prepare(pt)
            assert np.array_equal(dec, prepared)
        else:
            assert np.array_equal(dec, pt)


def test_playfair_invariants():
    rng = np.random.default_rng(1)
    c = CIPHERS["playfair"]
    for _ in range(200):
        ct = c.encrypt(PT, c.random_key(rng))
        assert len(ct) % 2 == 0
        assert J not in ct
        assert not np.any(ct[0::2] == ct[1::2])        # no doubled letter inside an aligned pair


def test_known_vectors():
    assert to_text(CIPHERS["caesar"].encrypt(to_codes("ABCXYZ"), 3)) == "DEFABC"
    assert to_text(CIPHERS["vigenere"].encrypt(to_codes("ATTACKATDAWN"), to_codes("LEMON"))) == "LXFOPVEFRNHR"
    assert to_text(CIPHERS["affine"].encrypt(to_codes("AFFINECIPHER"), (5, 8))) == "IHHWVCSWFRCP"


def test_sample_lengths_exact():
    rng = np.random.default_rng(2)
    text = load_split("train")
    for family in CIPHERS:
        for L in LENGTHS:
            ct, _, _ = make_sample(family, L, text, rng)
            assert len(ct) == L


def test_lm_prefers_english():
    rng = np.random.default_rng(3)
    eng = to_codes("ITWASTHEBESTOFTIMESITWASTHEWORSTOFTIMES")
    rand = rng.integers(0, 26, size=len(eng))
    assert lm.score(eng) > lm.score(rand) + 20
    batch = np.stack([eng, rand])
    assert np.allclose(lm.score(batch), [lm.score(eng), lm.score(rand)])
