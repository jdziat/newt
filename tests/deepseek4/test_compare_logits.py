"""compare_logits.py: the bounded criterion must pass identical / noisy logits and fail a real change (each constant has a loosening-visible case)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_logits as cl  # noqa: E402

ROWS = [30] * 10
rng = np.random.default_rng(0)
REF = rng.normal(0, 3, (sum(ROWS), 500)).astype(np.float32)


def test_identical_and_tiny_noise_pass():
    assert cl.compare(ROWS, REF, REF)["pass"]
    assert cl.compare(ROWS, REF, REF + rng.normal(0, 1e-5, REF.shape).astype(np.float32))["pass"]


def test_large_noise_fails_the_gap():
    r = cl.compare(ROWS, REF, REF + rng.normal(0, 5, REF.shape).astype(np.float32))
    assert not r["pass"] and r["max_gap"] > 0.1


def test_near_tie_flip_passes():
    ref = REF.copy()
    ref[7, 0], ref[7, 1] = 12.00, 11.99                  # near tie (margin 0.01), 12 is the row's max by far
    t = ref.copy()
    t[7, 0], t[7, 1] = 11.99, 12.00                      # flip: the stream gap equals the margin, so margin < 2 x gap holds
    r = cl.compare(ROWS, ref, t)
    assert r["n_flips"] == 1 and r["pass"], r


def test_flip_rate_constant_binds():
    t = REF.copy()
    for r in range(0, 300, 20):                           # 15 flips in 300 rows = 5 percent > 2 percent (each flip is a near swap of the top two)
        o = np.argsort(REF[r])
        t[r, o[-1]], t[r, o[-2]] = REF[r, o[-2]], REF[r, o[-1]]
    assert cl.compare(ROWS, REF, t)["flip_rate"] > 0.02 and not cl.compare(ROWS, REF, t)["pass"]


def test_nonfinite_fails():
    t = REF.copy()
    t[3, 3] = np.nan
    assert not cl.compare(ROWS, REF, t)["pass"]


def test_tight_fraction_constant_binds():
    t = REF.copy()
    for s in range(3):   # 3 of 10 streams at gap ~5e-3 (above 1e-3, below 0.1): 70 percent tight < 80 percent
        t[s * 30:(s + 1) * 30] += rng.normal(0, 0.02, (30, 500)).astype(np.float32)
    r = cl.compare(ROWS, REF, t)
    assert r["frac_tight"] == 0.7 and not r["pass"]
