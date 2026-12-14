#!/usr/bin/env python3
"""Tests for LittleBit QAT (scripts/littlebit/qat.py).

Run: python3 scripts/littlebit/test_qat.py

1. SmoothSign: forward is the exact sign, backward is the derivative of tanh(kx), checked against
   autograd of tanh(kx) and against central finite differences of tanh(kx) (float64).
2. One training step on a tiny synthetic layer lowers the distillation loss, and every trainable
   tensor receives a nonzero gradient (a dead path would pass a loss-only check).
3. Export then load equals the in-training forward (through the GGUF writer and reader).
4. The whole-model path: hidden-state MSE + KL loss is zero for identical models.
"""
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import littlebit as lb  # noqa: E402
import qat  # noqa: E402


def _layer(d_out=24, d_in=40, rank=6, seed=0, residual=True):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(d_out, d_in, generator=g) / np.sqrt(d_in)
    return w, qat.LBLinear.from_dense(w, rank, residual=residual)


class TestSmoothSign(unittest.TestCase):
    def test_forward_is_exact_sign_with_zero_positive(self):
        x = torch.tensor([-2.0, -1e-9, 0.0, 1e-9, 3.0], dtype=torch.float64)
        y = qat.SmoothSign.apply(x, 100.0)
        self.assertEqual(y.tolist(), [-1.0, -1.0, 1.0, 1.0, 1.0])

    def test_backward_matches_tanh_derivative_autograd(self):
        k = 100.0
        x = (torch.randn(257, dtype=torch.float64) * 0.02).requires_grad_()
        w = torch.randn(257, dtype=torch.float64)
        (qat.SmoothSign.apply(x, k) * w).sum().backward()
        x2 = x.detach().clone().requires_grad_()
        (torch.tanh(k * x2) * w).sum().backward()
        torch.testing.assert_close(x.grad, x2.grad, rtol=1e-12, atol=1e-12)

    def test_backward_matches_finite_differences_of_the_surrogate(self):
        k = 100.0
        x = torch.randn(64, dtype=torch.float64) * 0.02
        w = torch.randn(64, dtype=torch.float64)
        xr = x.clone().requires_grad_()
        (qat.SmoothSign.apply(xr, k) * w).sum().backward()
        eps = 1e-7
        fd = (torch.tanh(k * (x + eps)) - torch.tanh(k * (x - eps))) / (2 * eps) * w
        torch.testing.assert_close(xr.grad, fd, rtol=1e-5, atol=1e-6)

    def test_gradient_is_not_a_plain_straight_through(self):
        # far from zero the surrogate gradient vanishes (tanh saturates); plain STE would give 1
        x = torch.tensor([1.0, -1.0, 0.0], dtype=torch.float64, requires_grad=True)
        qat.SmoothSign.apply(x, 100.0).sum().backward()
        self.assertLess(abs(float(x.grad[0])), 1e-30)
        self.assertAlmostEqual(float(x.grad[2]), 100.0, places=9)


class TestTrainStep(unittest.TestCase):
    def test_one_step_lowers_distillation_loss_and_all_tensors_get_gradient(self):
        torch.manual_seed(1)
        w, m = _layer()
        x = torch.randn(64, 40)
        target = x @ w.T
        loss0 = torch.mean((m(x) - target) ** 2)
        loss0.backward()
        names = [n for n, p in m.named_parameters()]
        # all ten tensors (latent U, V and h, g, l for both paths)
        self.assertEqual(len(names), 10, names)
        for n, p in m.named_parameters():
            self.assertIsNotNone(p.grad, n)
            self.assertGreater(float(p.grad.abs().max()), 0.0, f"{n} has an all-zero gradient")
        opt = torch.optim.Adam(m.parameters(), lr=2e-3)
        opt.step()
        with torch.no_grad():
            loss1 = torch.mean((m(x) - target) ** 2)
        self.assertLess(float(loss1), float(loss0))

    def test_some_steps_keep_improving(self):
        # a rank-3 target that the rank-6 binary factors cannot hit at init but can approach
        g = torch.Generator().manual_seed(2)
        w = (torch.randn(24, 3, generator=g) @ torch.randn(3, 40, generator=g)) / np.sqrt(40)
        m = qat.LBLinear.from_dense(w, 6)
        torch.manual_seed(2)
        x = torch.randn(128, 40)
        target = x @ w.T
        opt = torch.optim.Adam(m.parameters(), lr=5e-3)
        losses = []
        for _ in range(100):
            opt.zero_grad()
            loss = torch.mean((m(x) - target) ** 2)
            loss.backward()
            opt.step()
            losses.append(float(loss))
        # sign flips make single steps noisy: compare the mean of the last ten with the start
        self.assertLess(np.mean(losses[-10:]), 0.8 * losses[0])


class TestExportRoundTrip(unittest.TestCase):
    def _roundtrip(self, residual, rank):
        torch.manual_seed(3)
        w, m = _layer(rank=rank, residual=residual)
        # perturb so the trained state differs from the init (sign flips and scale changes)
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.3 * p.abs().mean() * torch.randn_like(p))
        f = m.export_factors()
        gguf = __import__("gguf")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.gguf")
            wr = gguf.GGUFWriter(path, "littlebit")
            lb.add_linear_to_writer(wr, "blk.0.ffn_up.weight", f, 24, 40)
            wr.write_header_to_file()
            wr.write_kv_data_to_file()
            wr.write_tensors_to_file()
            wr.close()
            rd = gguf.GGUFReader(path)
            by = {t.name: t for t in rd.tensors}

            def load(prefix):
                r = int(by[f"blk.0.ffn_up.weight.{prefix}.l"].data.shape[0])
                u = lb.unpack_signs(np.asarray(by[f"blk.0.ffn_up.weight.{prefix}.u_sign"].data).view(np.uint8), r)
                v = lb.unpack_signs(np.asarray(by[f"blk.0.ffn_up.weight.{prefix}.v_sign"].data).view(np.uint8), r)
                return {"u_sign": u, "v_sign": v,
                        "h": np.asarray(by[f"blk.0.ffn_up.weight.{prefix}.h"].data, dtype=np.float32),
                        "g": np.asarray(by[f"blk.0.ffn_up.weight.{prefix}.g"].data, dtype=np.float32),
                        "l": np.asarray(by[f"blk.0.ffn_up.weight.{prefix}.l"].data, dtype=np.float32)}

            loaded = load("lb")
            if residual:
                loaded["res"] = load("lb_res")
            else:
                self.assertNotIn("blk.0.ffn_up.weight.lb_res.l", by)
        x = torch.randn(16, 40)
        # the in-training forward, with the scales rounded to the F16 that the file stores
        ref = m.forward_f16_scales(x).detach().numpy()
        got = lb.forward_factored(loaded, x.numpy())
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5 * float(np.abs(ref).max()))

    def test_roundtrip_with_residual_odd_rank(self):
        self._roundtrip(True, 7)

    def test_roundtrip_without_residual_byte_rank(self):
        self._roundtrip(False, 8)

    def test_signs_come_from_the_latent_factors(self):
        w, m = _layer()
        f0 = m.export_factors()
        with torch.no_grad():
            m.pri_u[0, 0] = -m.pri_u[0, 0] - 1.0 if m.pri_u[0, 0] > 0 else -m.pri_u[0, 0] + 1.0
        f1 = m.export_factors()
        self.assertNotEqual(int(f0["u_sign"][0, 0]), int(f1["u_sign"][0, 0]))
        self.assertEqual(int((f0["u_sign"] != f1["u_sign"]).sum()), 1)


class TestInit(unittest.TestCase):
    def test_initial_forward_equals_the_converter_forward(self):
        # QAT starts exactly where the init-only converter starts
        torch.manual_seed(4)
        w, m = _layer(d_out=32, d_in=48, rank=9)
        f = lb.factorize(w.numpy(), 9, residual=True)
        x = torch.randn(8, 48)
        ref = lb.forward_factored(f, x.numpy())
        got = m.forward_f16_scales(x).detach().numpy()
        np.testing.assert_allclose(got, ref, rtol=2e-4, atol=2e-5 * float(np.abs(ref).max()))


class TestDistillLoss(unittest.TestCase):
    def test_zero_for_identical_and_positive_otherwise(self):
        torch.manual_seed(5)
        logits = torch.randn(2, 5, 11)
        hid = [torch.randn(2, 5, 7) for _ in range(3)]
        l0, parts0 = qat.distill_loss(logits, hid, logits.clone(), [h.clone() for h in hid], lam=10.0)
        self.assertAlmostEqual(float(l0), 0.0, places=6)
        l1, parts1 = qat.distill_loss(logits + 0.5 * torch.randn_like(logits), hid, logits, hid, lam=10.0)
        self.assertGreater(float(parts1["kl"]), 0.0)
        l2, parts2 = qat.distill_loss(logits, [h + 1.0 for h in hid], logits, hid, lam=10.0)
        self.assertAlmostEqual(float(parts2["mse"]), 1.0, places=5)
        self.assertAlmostEqual(float(l2), 10.0, places=4)


    def test_kl_direction_is_teacher_to_student(self):
        # teacher p = (0.9, 0.1), student q = (0.5, 0.5): KL(p||q) = 0.3680642, KL(q||p) = 0.5108256
        p = torch.log(torch.tensor([[[0.9, 0.1]]]))
        q = torch.log(torch.tensor([[[0.5, 0.5]]]))
        _, parts = qat.distill_loss(q, [torch.zeros(1)], p, [torch.zeros(1)], lam=0.0)
        self.assertAlmostEqual(float(parts["kl"]), 0.3680642, places=5)

    def test_relative_mse_is_scale_invariant(self):
        torch.manual_seed(9)
        logits = torch.randn(1, 4, 8)
        t0 = torch.randn(1, 4, 6)
        t1 = torch.randn(1, 4, 6) * 50.0
        _, parts = qat.distill_loss(logits, [t0 * 1.1, t1 * 1.1], logits, [t0, t1], lam=1.0, mse_mode="relative")
        self.assertAlmostEqual(float(parts["mse"]), 0.01, places=4)
        with self.assertRaises(ValueError):
            qat.distill_loss(logits, [t0], logits, [t0], lam=1.0, mse_mode="invalid")


if __name__ == "__main__":
    unittest.main()
