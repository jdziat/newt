#!/usr/bin/env python3
"""Activation quantizer (act_quant.py) against an independent numpy reference, and the straight-through gradient."""
import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import act_quant as aq  # noqa: E402


def ref_loop(x, bits):
    """Row-by-row reference written independently (plain python loops, Python floats)."""
    f = np.float32
    qm = (1 << (bits - 1)) - 1
    out = np.zeros_like(x, dtype=np.float32)
    for i in range(x.shape[0]):
        row = [f(v) for v in x[i]]
        m = max(abs(v) for v in row)
        s = f(m / f(qm)) if m > 0 else f(1.0)
        for j, v in enumerate(row):
            q = round(float(f(v / s)))  # Python round = half to even; v / s is the float32 quotient
            q = max(-qm, min(qm, q))
            out[i, j] = f(f(q) * s)
    return out


class Quantizer(unittest.TestCase):
    def test_matches_loop_reference_for_every_bits(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal((7, 33)).astype(np.float32) * 3
        for bits in (4, 6, 8):
            np.testing.assert_array_equal(aq.quantize_np(x, bits), ref_loop(x, bits), err_msg=str(bits))

    def test_levels_and_range(self):
        x = np.linspace(-2, 2, 101, dtype=np.float32)[None, :]
        for bits in (4, 8):
            y = aq.quantize_np(x, bits)
            s = 2.0 / aq.qmax_for(bits)
            levels = np.unique(np.round(y / s))
            self.assertTrue(set(levels) <= set(range(-aq.qmax_for(bits), aq.qmax_for(bits) + 1)))
            self.assertLessEqual(float(np.abs(y).max()), 2.0 + 1e-6)

    def test_per_token_scale(self):
        # a loud token must not change the quantization of a quiet one
        quiet = np.array([[0.01, -0.02, 0.03]], dtype=np.float32)
        loud = np.array([[100.0, -50.0, 3.0]], dtype=np.float32)
        both = np.concatenate([quiet, loud])
        np.testing.assert_array_equal(aq.quantize_np(both, 8)[0], aq.quantize_np(quiet, 8)[0])

    def test_zero_row_stays_zero_and_has_no_nan(self):
        x = np.zeros((2, 5), dtype=np.float32)
        x[1, 2] = 1.0
        y = aq.quantize_np(x, 4)
        self.assertTrue(np.all(np.isfinite(y)))
        np.testing.assert_array_equal(y[0], 0.0)
        self.assertAlmostEqual(float(y[1, 2]), 1.0, places=6)

    def test_extreme_value_is_exact_and_clamped(self):
        x = np.array([[-5.0, 0.0, 5.0]], dtype=np.float32)
        y = aq.quantize_np(x, 4)
        self.assertEqual(float(y[0, 2]), 5.0)  # the row max is representable: s = max / qmax, q = qmax
        self.assertEqual(float(y[0, 0]), -5.0)

    def test_16_is_identity(self):
        x = np.random.default_rng(1).standard_normal((3, 9)).astype(np.float32)
        np.testing.assert_array_equal(aq.quantize_np(x, 16), x)
        self.assertEqual(aq.quantize_torch(torch.from_numpy(x), 16).data_ptr(), torch.from_numpy(x).data_ptr())

    def test_torch_matches_numpy(self):
        x = np.random.default_rng(2).standard_normal((5, 17)).astype(np.float32) * 2
        for bits in (4, 6, 8):
            np.testing.assert_allclose(aq.quantize_torch(torch.from_numpy(x), bits).numpy(), aq.quantize_np(x, bits),
                                       rtol=0, atol=1e-6)

    def test_straight_through_gradient_is_identity(self):
        x = torch.randn(4, 8, requires_grad=True)
        w = torch.randn(8)
        (aq.quantize_torch(x, 4) * w).sum().backward()
        torch.testing.assert_close(x.grad, w.expand_as(x).clone())

    def test_rejects_unsupported_bits(self):
        with self.assertRaises(ValueError):
            aq.quantize_np(np.ones((1, 2)), 3)


if __name__ == "__main__":
    unittest.main()
