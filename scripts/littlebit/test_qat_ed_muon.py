#!/usr/bin/env python3
"""Tests for the latent-free error-diffusion rule (ED, arXiv 2610.34566) and the Muon family
(Muon, NorMuon arXiv 2510.05491, MeqMuon arXiv 2609.35701) of scripts/littlebit/qat_opt.py.

Run: python3 scripts/littlebit/test_qat_ed_muon.py

ED (sign bit + b-bit error buffer per weight, no latent real weight, no moments):
1. Algorithm 1 of the paper, line by line, against an independent numpy reference (flip rule,
   residual subtraction 2F sign(t), stochastic rounding onto the 2^b grid over [-C, C], cap).
2. Signs are never produced by thresholding a real value: the sign state only changes on a fire,
   and a fire flips the sign of exactly the elements whose accumulated drive crosses the threshold.
3. Stochastic rounding is what fires: deterministic rounding with the same inputs never flips
   (negative control, the paper reports training halts).
4. Threshold alignment: with C != 1 the top level is not at the threshold and the rule refuses.
5. State bytes: 1 bit sign + b bit buffer per element, measured equal to predict_state_bytes.
6. Checkpoint round trip and the next step equal the uninterrupted run.
7. Training: the sign factors of an LBLinear move (flips happen), the scale vectors stay AdamW.

Muon family (2-D hidden matrices; 3-D stacks per expert; scale vectors and non-matrices AdamW):
8. Newton-Schulz orthogonalization against an SVD polar factor (numpy).
9. Muon momentum semantics: B_t = beta B_{t-1} + G_t (no dampening) and the update equals
   -lr * scale * polar(B_t) against the paper pseudocode, Nesterov variant included.
10. NorMuon: per-row second moment of O_t, normalization, rescaling to 0.2*lr*sqrt(mn)/||.||_F;
    equals a numpy reference written from its Algorithm 1.
11. MeqMuon: row/column RMS equilibration (single pass each), no second moment, equals a numpy
    reference; state is one momentum per element (no v).
12. Per-expert: a 3-D stack gives exactly the per-expert 2-D result, and an expert with zero
    gradient stays put (no NaN from orthogonalizing zero).
13. Mutations (documented in the report): dropped error feedback, wrong sign handling in the
    fire, skipped orthogonalization.
14. State bytes measured equal predict_state_bytes; checkpoint round trip; FSDP refusal (CLI).
"""
import math
import os
import sys
import unittest

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qat  # noqa: E402
import qat_opt as qo  # noqa: E402


def _layer(seed=0, d_out=24, d_in=40, rank=6):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(d_out, d_in, generator=g) / math.sqrt(d_in)
    return w, qat.LBLinear.from_dense(w, rank, residual=True)


def _ed_numpy_step(w, e, g, s, eta, b, C=1.0, cap=0.25):
    """Algorithm 1 of arXiv 2610.34566, one step, float64, deterministic rounding removed:
    returns the new (w, e_unrounded_t_minus_flip, fired). The stochastic rounding is applied by the
    caller (it needs the uniform draws)."""
    u = -eta * g / s
    u = np.clip(u, -cap, cap)
    t = e + u
    F = ((np.sign(t) != w) & (np.abs(t) >= 1.0)).astype(np.float64)
    w_new = w * (1 - 2 * F)
    resid = np.clip(t - 2 * F * np.sign(t), -C, C)
    return w_new, resid, F


def _sr_grid(x, b, C, uniform):
    """Stochastic rounding onto the 2^b uniform levels over [-C, C] (the grid the paper uses)."""
    levels = 2 ** b
    step = 2 * C / (levels - 1)
    lo = np.floor((x + C) / step)
    frac = (x + C) / step - lo
    q = lo + (uniform < frac)
    return np.clip(q * step - C, -C, C)


class TestEDAgainstAlgorithm1(unittest.TestCase):
    def test_one_step_equals_algorithm_1_numpy(self):
        torch.manual_seed(0)
        shape = (5, 7)
        opt_p = torch.nn.Parameter(torch.where(torch.rand(shape) < 0.5, 1.0, -1.0))
        # the ED state: signs in opt_p, buffer hidden in the optimizer
        opt = qo.LBOpt([dict(params=[opt_p], rule="ed", lr=1.0, ed_bits=4, ed_C=1.0, ed_cap=0.25)])
        w0 = opt_p.detach().double().numpy().copy()
        # a buffer with a spread of levels so that fires happen on step one
        e_init = torch.empty(shape).uniform_(0.6, 1.0, generator=torch.Generator().manual_seed(7)) * torch.where(opt_p.detach() > 0, -1.0, 1.0)
        qo.ed_set_buffer(opt, opt_p, e_init)
        e0 = qo.ed_buffer(opt, opt_p).double().numpy()
        # buffer opposite to the weight sign, gradient pushes it further: many elements fire, a few do not
        g = -torch.sign(torch.tensor(e0)) * torch.rand(shape, generator=torch.Generator().manual_seed(1)).double() * 0.4
        eta, s = 1.0, 1.0
        opt_p.grad = g.float()
        w_ref, resid_ref, F_ref = _ed_numpy_step(w0, e0, g.numpy(), s, eta, 4)
        self.assertGreater(F_ref.sum(), 0)  # the reference fires: the flip rule is exercised, not vacuous
        opt.step()
        np.testing.assert_array_equal(opt_p.detach().double().numpy(), w_ref)
        # the buffer lands on the grid next to the unrounded residual
        e_now = qo.ed_buffer(opt, opt_p).double().numpy()
        grid = np.linspace(-1, 1, 16)
        self.assertTrue(np.all(np.min(np.abs(e_now[..., None] - grid), -1) < 1e-6))
        self.assertLessEqual(float(np.abs(e_now - resid_ref).max()), 2 / 15 + 1e-6)

    def test_flip_only_where_drive_crosses_threshold_with_matching_sign(self):
        p = torch.nn.Parameter(torch.tensor([[1.0, -1.0, 1.0, -1.0, 1.0]]))
        opt = qo.LBOpt([dict(params=[p], rule="ed", lr=1.0, ed_bits=8)])
        # buffer e and demanded movement u = -eta g (s = 1, capped at 0.25), t = e + u:
        #  0: w=+1, e=+0.9, u=-0.2  -> t=+0.7   same sign as w, |t| < 1                  : no flip
        #  1: w=-1, e=+0.9, u=+0.25 -> t=+1.15  opposite sign, |t| >= 1                   : FLIP to +1
        #  2: w=+1, e=-0.9, u=-0.25 -> t=-1.15  opposite sign, |t| >= 1                   : FLIP to -1
        #  3: w=-1, e= 0.0, u= 0    -> t= 0     nothing demanded                          : no flip
        #  4: w=+1, e=+0.95,u=+0.25 -> t=+1.2   |t| >= 1 but SAME sign as w (pushes deeper): no flip
        qo.ed_set_buffer(opt, p, torch.tensor([[0.9, 0.9, -0.9, 0.0, 0.95]]))
        p.grad = torch.tensor([[0.2, -0.9, 0.9, 0.0, -0.9]])
        opt.step()
        self.assertEqual(p.detach()[0].tolist(), [1.0, 1.0, -1.0, -1.0, 1.0])

    def test_fire_is_the_only_way_a_sign_changes(self):
        torch.manual_seed(2)
        p = torch.nn.Parameter(torch.where(torch.rand(64) < 0.5, 1.0, -1.0).reshape(8, 8))
        opt = qo.LBOpt([dict(params=[p], rule="ed", lr=1.0, ed_bits=4)])
        for t in range(30):
            before = p.detach().clone()
            p.grad = torch.randn(8, 8, generator=torch.Generator().manual_seed(t)) * 0.01
            opt.step()
            changed = p.detach() != before
            self.assertTrue(bool(((p.detach() == -before) | ~changed).all()))   # a change is always a flip
            self.assertTrue(bool(torch.isin(p.detach(), torch.tensor([-1.0, 1.0])).all()))

    def test_sign_state_never_leaves_plus_minus_one(self):
        p = torch.nn.Parameter(torch.where(torch.rand(128) < 0.5, 1.0, -1.0))
        opt = qo.LBOpt([dict(params=[p], rule="ed", lr=2.0, ed_bits=2)])
        for t in range(50):
            p.grad = torch.randn(128, generator=torch.Generator().manual_seed(t))
            opt.step()
        self.assertTrue(bool(torch.isin(p.detach(), torch.tensor([-1.0, 1.0])).all()))


class TestEDNegativeControls(unittest.TestCase):
    def _run(self, deterministic, steps=600, seed=0):
        # per-step drive |u| < 0.06, below half a grid step (1/15 = 0.0667) of the 4-bit buffer: nearest
        # rounding rounds every update away (the paper's "deterministic rounding halts training")
        torch.manual_seed(seed)
        p = torch.nn.Parameter(torch.where(torch.rand(256) < 0.5, 1.0, -1.0))
        opt = qo.LBOpt([dict(params=[p], rule="ed", lr=1.0, ed_bits=4, ed_deterministic=deterministic)])
        flips = 0
        for t in range(steps):
            before = p.detach().clone()
            p.grad = (torch.rand(256, generator=torch.Generator().manual_seed(t)) * 2 - 1) * 0.06
            opt.step()
            flips += int((p.detach() != before).sum())
        return flips

    def test_stochastic_rounding_fires_deterministic_does_not(self):
        self.assertGreater(self._run(deterministic=False), 20)
        self.assertEqual(self._run(deterministic=True), 0)

    def test_threshold_must_align_with_grid_top_level(self):
        p = torch.nn.Parameter(torch.ones(4))
        with self.assertRaisesRegex(ValueError, "threshold"):
            qo.LBOpt([dict(params=[p], rule="ed", lr=1.0, ed_bits=4, ed_C=1.5)])


class TestEDStateAndCheckpoint(unittest.TestCase):
    def test_state_bytes_are_one_bit_sign_plus_b_bit_buffer(self):
        p = torch.nn.Parameter(torch.ones(64, 96))
        for b in (2, 4, 8):
            opt = qo.LBOpt([dict(params=[p], rule="ed", lr=1.0, ed_bits=b)])
            p.grad = torch.ones_like(p) * 0.01
            opt.step()
            measured = qo.state_bytes(opt)
            self.assertEqual(measured, qo.predict_state_bytes("ed", p.shape, ed_bits=b))
            self.assertLessEqual(measured, (64 * 96 * b) // 8 + 64 * 96 // 8 + 64)

    def test_checkpoint_round_trip_and_next_step(self):
        def make(p):
            return qo.LBOpt([dict(params=[p], rule="ed", lr=1.0, ed_bits=4)])

        p1 = torch.nn.Parameter(torch.where(torch.rand(32) < 0.5, 1.0, -1.0))
        o1 = make(p1)
        for t in range(5):
            p1.grad = torch.randn(32, generator=torch.Generator().manual_seed(t))
            o1.step()
        flat = o1.state_flat({p1: "w"})
        p2 = torch.nn.Parameter(p1.detach().clone())
        o2 = make(p2)
        o2.load_state_flat(flat, {"w": p2})
        for t in range(5, 9):
            g = torch.randn(32, generator=torch.Generator().manual_seed(t))
            p1.grad, p2.grad = g.clone(), g.clone()
            o1.step()
            o2.step()
        torch.testing.assert_close(p1.detach(), p2.detach(), rtol=0, atol=0)


class TestEDTraining(unittest.TestCase):
    def test_lbllinear_sign_factors_flip_and_scales_stay_adamw(self):
        w, m = _layer(0)
        # ED on the sign factors: the stored values are +-1
        qo.init_ed_signs([p for n, p in m.named_parameters() if p.ndim >= 2 and not qo.is_scale(n)], dtype=torch.float32)
        groups = qo.split_groups_ed([(n, p) for n, p in m.named_parameters()], lr=1.0, ed_bits=4)
        for g in groups:
            if g["rule"] == "ed":
                g["lr"] = 20.0     # flip lr
            else:
                g["lr"] = 1e-2     # AdamW lr of the scales
        for mod in m.modules():
            if hasattr(mod, "k"):
                mod.k = 0.0       # identity STE on the +-1 sign parameters
        opt = qo.LBOpt(groups, lr=1.0)
        self.assertEqual({g["rule"] for g in opt.param_groups}, {"ed", "adamw"})
        ed_names = [n for n, p in m.named_parameters() if p.ndim >= 2 and not qo.is_scale(n)]
        self.assertTrue(ed_names)
        for n, p in m.named_parameters():
            if n in ed_names:
                self.assertTrue(bool(torch.isin(p.detach(), torch.tensor([-1.0, 1.0])).all()), n)
        x = torch.randn(32, 40, generator=torch.Generator().manual_seed(5))
        flips = 0
        for t in range(300):
            before = {n: p.detach().clone() for n, p in m.named_parameters() if n in ed_names}
            opt.zero_grad(set_to_none=True)
            loss = torch.mean((m(x) - x @ w.t()) ** 2)
            loss.backward()
            opt.step()
            for n in ed_names:
                flips += int((m.get_parameter(n).detach() != before[n]).sum())
        self.assertGreater(flips, 0)


# ------------------------------------------------------------------------------------------------
# Muon family


def _ns(x):
    """The library's Newton-Schulz on a numpy matrix (its own accuracy is tested against the SVD above); the
    update-rule references below use it so that they pin the algorithm AROUND the orthogonalizer exactly."""
    return qo.newton_schulz(torch.tensor(x, dtype=torch.float32), 5).double().numpy()


def _delta_close(test, p, p0, x_ref, rtol=2e-4):
    """The parameter CHANGE equals the reference change (comparing whole parameters would hide a wrong update
    behind the large initial value)."""
    got = p.detach().double().numpy() - p0
    want = x_ref - p0
    test.assertGreater(np.abs(want).max(), 0)
    test.assertLess(np.abs(got - want).max() / np.abs(want).max(), rtol)


def _polar_svd(x):
    u, _, vh = np.linalg.svd(x, full_matrices=False)
    return u @ vh


class TestNewtonSchulz(unittest.TestCase):
    def test_orthogonalization_close_to_svd_polar_factor(self):
        g = torch.Generator().manual_seed(0)
        for shape in ((24, 6), (6, 24), (16, 16)):
            x = torch.randn(*shape, generator=g, dtype=torch.float64)
            ours = qo.newton_schulz(x, steps=5).double().numpy()
            ref = _polar_svd(x.numpy())
            # 5 quintic steps approximate the polar factor (singular values land in ~[0.7, 1.2])
            self.assertLess(float(np.abs(ours - ref).max()), 0.35, shape)
            sv = np.linalg.svd(ours, compute_uv=False)
            self.assertTrue(np.all(sv > 0.5) and np.all(sv < 1.3), shape)

    def test_zero_matrix_stays_zero(self):
        out = qo.newton_schulz(torch.zeros(4, 3), steps=5)
        self.assertTrue(bool(torch.isfinite(out).all()))
        self.assertEqual(float(out.abs().max()), 0.0)

    def test_is_not_identity_so_skipping_it_is_detectable(self):
        x = torch.randn(10, 4, generator=torch.Generator().manual_seed(1))
        self.assertGreater(float((qo.newton_schulz(x, 5) - x).abs().max()), 0.1)


class TestMuonSemantics(unittest.TestCase):
    def test_muon_update_equals_numpy_momentum_then_polar(self):
        torch.manual_seed(0)
        p = torch.nn.Parameter(torch.randn(12, 20))
        lr, beta = 1e-2, 0.95
        opt = qo.LBOpt([dict(params=[p], rule="muon", lr=lr, betas=(beta, 0.0))])
        x = p.detach().double().numpy().copy()
        p0 = x.copy()
        B = np.zeros_like(x)
        for t in range(4):
            g = torch.randn(12, 20, generator=torch.Generator().manual_seed(10 + t)).double().numpy()
            B = beta * B + g                     # no dampening: the paper's pseudocode, B_t = mu B + G
            scale = max(1.0, 12 / 20) ** 0.5     # Muon's shape factor sqrt(max(1, m/n))
            x = x - lr * scale * _ns(B)
            p.grad = torch.tensor(g, dtype=torch.float32)
            opt.step()
        _delta_close(self, p, p0, x)
        # and the direction of the first-step update is the SVD polar factor of the gradient (NS5 is approximate)
        q = torch.nn.Parameter(torch.zeros(12, 20))
        o = qo.LBOpt([dict(params=[q], rule="muon", lr=1.0, betas=(beta, 0.0))])
        g0 = torch.randn(12, 20, generator=torch.Generator().manual_seed(10)).double().numpy()
        q.grad = torch.tensor(g0, dtype=torch.float32)
        o.step()
        ref = -math.sqrt(1.0) * _polar_svd(g0)
        got = q.detach().double().numpy()
        cos = float((got * ref).sum() / (np.linalg.norm(got) * np.linalg.norm(ref)))
        self.assertGreater(cos, 0.98)

    def test_nesterov_uses_the_lookahead_momentum(self):
        p = torch.nn.Parameter(torch.zeros(6, 9))
        beta = 0.9
        opt = qo.LBOpt([dict(params=[p], rule="muon", lr=1.0, betas=(beta, 0.0), nesterov=True)])
        B = np.zeros((6, 9))
        x = np.zeros((6, 9))
        for t in range(3):
            g = torch.randn(6, 9, generator=torch.Generator().manual_seed(30 + t)).double().numpy()
            B = beta * B + g
            x = x - max(1.0, 6 / 9) ** 0.5 * _ns(g + beta * B)   # update direction g + mu B_t
            p.grad = torch.tensor(g, dtype=torch.float32)
            opt.step()
        _delta_close(self, p, np.zeros((6, 9)), x)

    def test_zero_gradient_leaves_orthogonal_update_at_zero(self):
        for rule in ("muon", "normuon", "meqmuon"):
            p = torch.nn.Parameter(torch.randn(6, 9))
            p0 = p.detach().clone()
            opt = qo.LBOpt([dict(params=[p], rule=rule, lr=1e-2)])
            p.grad = torch.zeros_like(p)
            opt.step()
            self.assertTrue(bool(torch.isfinite(p.detach()).all()), rule)
            self.assertLess(float((p.detach() - p0).abs().max()), 1e-12, rule)

    def test_skipping_orthogonalization_is_detected(self):
        # mutant: no Newton-Schulz. The orthogonal update has all singular values ~1; the raw
        # momentum does not. The test pins the difference so the mutant fails.
        torch.manual_seed(3)
        p = torch.nn.Parameter(torch.zeros(8, 8))
        opt = qo.LBOpt([dict(params=[p], rule="muon", lr=1.0, betas=(0.0, 0.0))])
        g = torch.randn(8, 8, generator=torch.Generator().manual_seed(4)) * torch.linspace(0.1, 10, 8)
        p.grad = g.clone()
        opt.step()
        sv = np.linalg.svd(-p.detach().double().numpy(), compute_uv=False)
        self.assertTrue(np.all((sv > 0.5) & (sv < 1.3)), sv)


class TestNorMuon(unittest.TestCase):
    def test_equals_numpy_reference_of_algorithm_1(self):
        torch.manual_seed(0)
        m, n = 10, 16
        p = torch.nn.Parameter(torch.randn(m, n))
        lr, b1, b2, eps, wd = 1e-2, 0.95, 0.95, 1e-8, 0.0
        opt = qo.LBOpt([dict(params=[p], rule="normuon", lr=lr, betas=(b1, b2), eps=eps)])
        x = p.detach().double().numpy().copy()
        p0 = x.copy()
        M = np.zeros((m, n))
        v = np.zeros(m)
        for t in range(5):
            g = torch.randn(m, n, generator=torch.Generator().manual_seed(20 + t)).double().numpy()
            M = b1 * M + (1 - b1) * g
            O = _ns(M)
            v = b2 * v + (1 - b2) * (O * O).mean(1)
            Ohat = O / (np.sqrt(v)[:, None] + eps)
            eta_hat = 0.2 * lr * math.sqrt(m * n) / np.linalg.norm(Ohat)
            x = x - eta_hat * Ohat
            p.grad = torch.tensor(g, dtype=torch.float32)
            opt.step()
        _delta_close(self, p, p0, x)

    def test_state_is_momentum_plus_one_scalar_per_row(self):
        p = torch.nn.Parameter(torch.randn(10, 16))
        opt = qo.LBOpt([dict(params=[p], rule="normuon", lr=1e-2)])
        p.grad = torch.randn(10, 16)
        opt.step()
        self.assertEqual(qo.state_bytes(opt), 4 * 10 * 16 + 4 * 10)
        self.assertEqual(qo.predict_state_bytes("normuon", (10, 16)), 4 * 10 * 16 + 4 * 10)

    def test_dropping_the_neuron_second_moment_is_detected(self):
        # mutant: row normalization disabled. Rows with a large orthogonal component dominate; the
        # NorMuon update differs from the pure Muon update on a matrix whose rows differ in scale
        torch.manual_seed(7)
        g = torch.randn(12, 20, generator=torch.Generator().manual_seed(8))
        g[0] *= 50
        a = torch.nn.Parameter(torch.zeros(12, 20))
        b = torch.nn.Parameter(torch.zeros(12, 20))
        oa = qo.LBOpt([dict(params=[a], rule="normuon", lr=1.0, betas=(0.0, 0.0))])
        ob = qo.LBOpt([dict(params=[b], rule="muon", lr=1.0, betas=(0.0, 0.0))])
        a.grad, b.grad = g.clone(), g.clone()
        oa.step()
        ob.step()
        self.assertGreater(float((a - b).abs().max()), 1e-3)


class TestMeqMuon(unittest.TestCase):
    @staticmethod
    def _np_normalise(U):
        r = np.sqrt((U * U).mean(1))
        c = np.sqrt((U * U).mean(0))

        def cv(x):
            nz = x[x > 0]
            return nz.std() / nz.mean()

        if cv(r) >= cv(c):
            return U / np.where(r > 0, r, 1)[:, None], "row"
        return U / np.where(c > 0, c, 1)[None, :], "col"

    def test_equals_numpy_reference_of_algorithm_1_both_branches(self):
        seen = set()
        for (m, n) in ((16, 6), (6, 16), (10, 10)):   # tall: rows vary most; wide: columns vary most
            torch.manual_seed(0)
            p = torch.nn.Parameter(torch.randn(m, n))
            lr, mu, rho = 1e-2, 0.95, 0.2
            opt = qo.LBOpt([dict(params=[p], rule="meqmuon", lr=lr, betas=(mu, 0.0))])
            x = p.detach().double().numpy().copy()
            p0 = x.copy()
            B = np.zeros((m, n))
            for t in range(4):
                g = torch.randn(m, n, generator=torch.Generator().manual_seed(40 + t)).double().numpy()
                B = mu * B + g
                U, which = self._np_normalise(_ns(B))
                seen.add(which)
                x = x - lr * rho * U
                p.grad = torch.tensor(g, dtype=torch.float32)
                opt.step()
            _delta_close(self, p, p0, x, rtol=5e-4)
        self.assertEqual(seen, {"row", "col"})   # the test exercises the selection rule, not just one branch

    def test_state_is_one_momentum_per_element_no_second_moment(self):
        p = torch.nn.Parameter(torch.randn(10, 16))
        opt = qo.LBOpt([dict(params=[p], rule="meqmuon", lr=1e-2)])
        p.grad = torch.randn(10, 16)
        opt.step()
        self.assertEqual(qo.state_bytes(opt), 4 * 10 * 16)
        self.assertEqual(qo.predict_state_bytes("meqmuon", (10, 16)), 4 * 10 * 16)
        self.assertEqual(set(opt.state[p].keys()), {"momentum"})

    def test_the_update_is_orthogonalised_then_equilibrated(self):
        # an update that skipped Newton-Schulz would keep the momentum's spectrum; here the singular values
        # of the unit-RMS-normalised update stay in a narrow band around the orthogonal one
        torch.manual_seed(2)
        g = torch.randn(32, 8, generator=torch.Generator().manual_seed(3)) * torch.linspace(0.05, 20, 8)
        p = torch.nn.Parameter(torch.zeros(32, 8))
        opt = qo.LBOpt([dict(params=[p], rule="meqmuon", lr=1.0, betas=(0.0, 0.0))])
        p.grad = g.clone()
        opt.step()
        sv = np.linalg.svd(-p.detach().double().numpy() / 0.2, compute_uv=False)
        self.assertLess(sv.max() / sv.min(), 6.0, sv)  # raw: >100; row normalisation of an NS5 output leaves it near 3
        sg = np.linalg.svd(g.double().numpy(), compute_uv=False)
        self.assertGreater(sg.max() / sg.min(), 100)   # the raw gradient is badly conditioned: the control

    def test_mutations_always_row_or_always_col_are_detected(self):
        # tall U: the rows vary most -> N_r; wide U: columns -> N_c. A rule that always picks one of them
        # produces a different update on one of the two shapes.
        for shape, want in (((16, 6), "row"), ((6, 16), "col")):
            U = qo.newton_schulz(torch.randn(*shape, generator=torch.Generator().manual_seed(5)), 5)
            out = qo.meq_normalise(U)
            r = U.pow(2).mean(-1).sqrt()
            c = U.pow(2).mean(-2).sqrt()
            if want == "row":
                torch.testing.assert_close(out, U / r.unsqueeze(-1))
                self.assertGreater(float((out - U / c.unsqueeze(-2)).abs().max()), 1e-3)
            else:
                torch.testing.assert_close(out, U / c.unsqueeze(-2))
                self.assertGreater(float((out - U / r.unsqueeze(-1)).abs().max()), 1e-3)


class TestPerExpert(unittest.TestCase):
    def test_3d_stack_equals_each_expert_alone(self):
        for rule in ("muon", "normuon", "meqmuon"):
            torch.manual_seed(0)
            E, m, n = 4, 8, 12
            stack = torch.nn.Parameter(torch.randn(E, m, n))
            singles = [torch.nn.Parameter(stack.detach()[e].clone()) for e in range(E)]
            opt3 = qo.LBOpt([dict(params=[stack], rule=rule, lr=1e-2)])
            opts = [qo.LBOpt([dict(params=[s], rule=rule, lr=1e-2)]) for s in singles]
            for t in range(3):
                g = torch.randn(E, m, n, generator=torch.Generator().manual_seed(t))
                stack.grad = g.clone()
                opt3.step()
                for e in range(E):
                    singles[e].grad = g[e].clone()
                    opts[e].step()
            for e in range(E):
                torch.testing.assert_close(stack.detach()[e], singles[e].detach(), rtol=1e-5, atol=1e-6)

    def test_zero_expert_stays_put_and_finite(self):
        for rule in ("muon", "normuon", "meqmuon"):
            stack = torch.nn.Parameter(torch.randn(3, 6, 5))
            before = stack.detach()[1].clone()
            opt = qo.LBOpt([dict(params=[stack], rule=rule, lr=1e-2)])
            g = torch.randn(3, 6, 5)
            g[1] = 0
            stack.grad = g
            opt.step()
            self.assertTrue(bool(torch.isfinite(stack.detach()).all()), rule)
            torch.testing.assert_close(stack.detach()[1], before, rtol=0, atol=1e-7)


class TestMatrixLr(unittest.TestCase):
    def test_matrix_lr_applies_to_factors_only_scales_keep_lr(self):
        _, m = _layer()
        named = [(n, p) for n, p in m.named_parameters()]
        for rule in ("muon", "normuon", "meqmuon", "lion"):
            opt = qo.build_optimizer(rule, named, 1e-4, matrix_lr=7e-3)
            lrs = {g["rule"]: g["lr"] for g in opt.param_groups}
            self.assertEqual(lrs, {rule: 7e-3, "adamw": 1e-4}, rule)
        # unset: one lr for both, and adamw stays the plain torch optimizer
        opt = qo.build_optimizer("muon", named, 1e-4)
        self.assertEqual({g["lr"] for g in opt.param_groups}, {1e-4})
        self.assertIs(type(qo.build_optimizer("adamw", named, 1e-4)), torch.optim.Adam)

    def test_the_group_lr_scales_the_update_of_every_muon_rule(self):
        # the update must use the lr of its own group (a rule that read some other lr would not scale)
        for rule in ("muon", "normuon", "meqmuon"):
            deltas = []
            for lr in (1e-3, 2e-3):
                p = torch.nn.Parameter(torch.zeros(6, 9))
                opt = qo.LBOpt([dict(params=[p], rule=rule, lr=lr)], lr=123.0)   # the constructor default is a decoy
                p.grad = torch.randn(6, 9, generator=torch.Generator().manual_seed(1))
                opt.step()
                deltas.append(p.detach().abs().max())
            self.assertAlmostEqual(float(deltas[1] / deltas[0]), 2.0, places=4, msg=rule)

    def test_ed_flip_lr_and_scale_lr_are_separate_groups(self):
        _, m = _layer()
        named = [(n, p) for n, p in m.named_parameters()]
        opt = qo.build_optimizer("ed", named, 1e-4, ed_lr=60.0)
        self.assertEqual({g["rule"]: g["lr"] for g in opt.param_groups}, {"ed": 60.0, "adamw": 1e-4})


class TestMuonStateAndCheckpoint(unittest.TestCase):
    def test_muon_state_bytes_and_model(self):
        p = torch.nn.Parameter(torch.randn(10, 16))
        opt = qo.LBOpt([dict(params=[p], rule="muon", lr=1e-2)])
        p.grad = torch.randn(10, 16)
        opt.step()
        self.assertEqual(qo.state_bytes(opt), 4 * 10 * 16)
        self.assertEqual(qo.predict_state_bytes("muon", (10, 16)), 4 * 10 * 16)

    def test_checkpoint_round_trip_for_each_muon_rule(self):
        for rule in ("muon", "normuon", "meqmuon"):
            torch.manual_seed(0)
            p1 = torch.nn.Parameter(torch.randn(6, 9))
            o1 = qo.LBOpt([dict(params=[p1], rule=rule, lr=1e-2)])
            for t in range(3):
                p1.grad = torch.randn(6, 9, generator=torch.Generator().manual_seed(t))
                o1.step()
            flat = o1.state_flat({p1: "w"})
            p2 = torch.nn.Parameter(p1.detach().clone())
            o2 = qo.LBOpt([dict(params=[p2], rule=rule, lr=1e-2)])
            o2.load_state_flat(flat, {"w": p2})
            g = torch.randn(6, 9, generator=torch.Generator().manual_seed(99))
            p1.grad, p2.grad = g.clone(), g.clone()
            o1.step()
            o2.step()
            torch.testing.assert_close(p1.detach(), p2.detach(), rtol=0, atol=0)


class TestSTEForED(unittest.TestCase):
    def test_smoothsign_gradient_is_dead_on_pm1_but_identity_ste_is_not(self):
        x = torch.tensor([1.0, -1.0, 1.0], requires_grad=True)
        qat.SmoothSign.apply(x, 100.0).sum().backward()
        self.assertEqual(float(x.grad.abs().max()), 0.0)  # why ED needs its own proxy
        y = torch.tensor([1.0, -1.0, 1.0], requires_grad=True)
        qat.SmoothSign.apply(y, 0.0).sum().backward()
        self.assertEqual(y.grad.tolist(), [1.0, 1.0, 1.0])

    def test_bf16_sign_parameter_gets_a_bf16_gradient_and_f32_forward(self):
        x = torch.tensor([1.0, -1.0], dtype=torch.bfloat16, requires_grad=True)
        out = qat.SmoothSign.apply(x, 0.0)
        self.assertEqual(out.dtype, torch.float32)
        (out * torch.tensor([0.5, 2.0])).sum().backward()
        self.assertEqual(x.grad.dtype, torch.bfloat16)
        self.assertEqual(x.grad.float().tolist(), [0.5, 2.0])




try:
    import test_qat_dist as td  # noqa: E402
except Exception as e:  # pragma: no cover
    td = None
    print("test_qat_dist unavailable:", e)


@unittest.skipIf(td is None, "test_qat_dist helpers not importable")
class TestCli(unittest.TestCase):
    """qat.py train on a tiny random Qwen3 (CPU, fp32), helpers of test_qat_dist.py."""

    EXTRA = {"ed": ["--ed-lr", "40", "--lr", "3e-3", "--ed-bits", "4"], "muon": ["--lr", "3e-3"],
             "normuon": ["--lr", "3e-3"], "meqmuon": ["--lr", "3e-3"]}

    @classmethod
    def setUpClass(cls):
        cls.F = td.Fixture.get()

    def _run(self, name, opt, extra=(), **kw):
        return self.F.run(f"{name}_{opt}", extra=["--optimizer", opt, *self.EXTRA[opt], *extra], **kw)

    def _maxrel(self, a, b):
        worst = 0.0
        for g, sd in a["linears"].items():
            for k, v in sd.items():
                ref = b["linears"][g][k]
                worst = max(worst, float((v - ref).abs().max() / ref.abs().max().clamp_min(1e-12)))
        return worst

    def test_every_new_optimizer_trains_and_logs_state_bytes(self):
        init = td._factors(self.F.run("ni_init", extra=["--lr", "0"], steps=1))
        for opt in self.EXTRA:
            with self.subTest(opt=opt):
                out = self._run("tr", opt)
                log = td._log(out)
                rows = [r for r in log if "opt_state_bytes" in r]
                self.assertTrue(rows)
                self.assertTrue(all(math.isfinite(r["loss"]) for r in log if "loss" in r))
                self.assertGreater(self._maxrel(td._factors(out), init), 1e-4)
                self.assertEqual(td._state(out)["optimizer"], opt)

    def test_ed_signs_stay_pm1_in_the_checkpoint_and_flip(self):
        out = self._run("edsign", "ed", steps=12)
        init = td._factors(self.F.run("ni_init2", extra=["--lr", "0"], steps=1))
        fin = td._factors(out)
        flips, total = 0, 0
        for g, sd in fin["linears"].items():
            for k, v in sd.items():
                if k.endswith(("_u", "_v")):
                    self.assertTrue(bool(torch.isin(v.float(), torch.tensor([-1.0, 1.0])).all()), (g, k))
                    ref = torch.where(init["linears"][g][k] >= 0, 1.0, -1.0)
                    flips += int((v.float() != ref).sum())
                    total += v.numel()
        self.assertGreater(flips, 0, "no sign flipped: ED did not train")
        self.assertLess(flips / total, 0.5)

    def test_resume_equals_uninterrupted(self):
        for opt in self.EXTRA:
            with self.subTest(opt=opt):
                full = self._run("full", opt)
                half = self._run("half", opt, extra=["--stop-at", "3"])
                res = self._run("res", opt, extra=["--resume", os.path.join(half, "factors.pt")])
                self.assertLess(self._maxrel(td._factors(res), td._factors(full)), 1e-4, opt)

    def test_micro_batch_equals_one_pass(self):
        for opt in ("muon", "ed"):
            with self.subTest(opt=opt):
                a = self._run("mb1", opt)
                b = self._run("mb2", opt, extra=["--micro-batch", "1"])
                if opt == "ed":
                    # flips are discontinuous: a 1e-7 gradient difference can move one buffer level, so compare the
                    # fraction of sign entries that differ (the seeded rounding draws are identical in both runs)
                    fa, fb = td._factors(a), td._factors(b)
                    diff, total = 0, 0
                    for g, sd in fa["linears"].items():
                        for k, v in sd.items():
                            if k.endswith(("_u", "_v")):
                                diff += int((v.float() != fb["linears"][g][k].float()).sum())
                                total += v.numel()
                    self.assertLess(diff / total, 1e-3)
                else:
                    self.assertLess(self._maxrel(td._factors(a), td._factors(b)), 1e-4)

    def test_ddp_world_2_equals_plain_for_muon_family(self):
        for opt in ("muon", "normuon", "meqmuon"):
            with self.subTest(opt=opt):
                plain = self._run("pl2", opt)
                ddp = self._run("ddp2", opt, nproc=2)
                self.assertLess(self._maxrel(td._factors(ddp), td._factors(plain)), 1e-3, opt)

    def test_fsdp_refused_for_every_new_rule(self):
        import subprocess

        for opt in self.EXTRA:
            out = os.path.join(self.F.d, f"ref_fsdp_{opt}")
            cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2",
                   os.path.join(HERE, "qat.py"), "train", "--hf", self.F.hf, "--dense-gguf", os.path.join(self.F.d, "dense.gguf"),
                   "--text", os.path.join(self.F.d, "train.npy"), "--out", out, "--bpw", "2.0", "--seq", "16", "--batch", "4",
                   "--steps", "2", "--dtype", "fp32", "--device", "cpu", "--optimizer", opt, "--parallel", "fsdp"]
            r = subprocess.run(cmd, env=td._env(), capture_output=True, text=True, timeout=300)
            self.assertNotEqual(r.returncode, 0, opt)
            self.assertIn("not supported with --parallel fsdp", r.stdout + r.stderr, opt)


@unittest.skipIf(td is None, "test_qat_dist helpers not importable")
class TestMoeCli(unittest.TestCase):
    """3-D expert stacks through the CLI: Muon family orthogonalises per expert, ED flips signs per element."""

    @classmethod
    def setUpClass(cls):
        import test_qat_moe_dist as tmd

        cls.F = tmd.MoeFixture.get()

    def test_muon_family_and_ed_train_on_expert_stacks(self):
        init_out = self.F.run("nm_init", extra=["--lr", "0"], steps=1)
        init = torch.load(os.path.join(init_out, "factors_init.pt"), weights_only=True)
        for opt, extra in (("muon", ["--lr", "3e-3"]), ("normuon", ["--lr", "3e-3"]), ("meqmuon", ["--lr", "3e-3"]),
                           ("ed", ["--ed-lr", "40", "--lr", "3e-3"])):
            with self.subTest(opt=opt):
                out = self.F.run(f"nm_{opt}", extra=["--optimizer", opt, *extra])
                log = td._log(out)
                self.assertTrue(all(math.isfinite(r["loss"]) for r in log if "loss" in r))
                fin = td._factors(out)
                moved = max(float((fin["linears"][g]["pri_u"].float() - sd["pri_u"].float()).abs().max())
                            for g, sd in init["linears"].items() if "_exps." in g)
                self.assertGreater(moved, 1e-4)
                if opt != "ed":
                    st = td._state(out)["optim"]
                    moms = {k: tuple(v.shape) for k, v in st.items()
                            if k.endswith("/momentum") and "block_sparse_moe" in k and k.rpartition("/")[0][-2:] in ("_u", "_v")}
                    self.assertTrue(moms and all(len(sh) == 3 and sh[0] == 4 for sh in moms.values()), moms)


if __name__ == "__main__":
    unittest.main(verbosity=2)
