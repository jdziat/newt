#!/usr/bin/env python3
"""Tests for the memory-lean optimizers of LittleBit QAT (scripts/littlebit/qat_opt.py, --optimizer).

Run: python3 scripts/littlebit/test_qat_opt.py

Unit level (tiny synthetic LittleBit layer, CPU, fp32):
1. Each rule against an independent reference: adamw vs torch.optim.Adam, lion and adafactor vs
   numpy re-implementations written from the papers, adamw8bit vs the F32 rule (bounded drift).
2. Every optimizer reduces the loss of a distillation toy AND moves EVERY trainable tensor (U, V,
   h, g, l of both paths): a dead path would pass a loss-only check.
3. State accounting: the bytes measured on a real optimizer equal predict_state_bytes, and the
   claimed savings (8-bit < 0.3 x, lion 0.5 x, adafactor < 0.05 x of adamw on the factors).
4. Checkpoint: state_flat -> new optimizer -> load_state_flat reproduces every tensor with its dtype
   and the next update equals the uninterrupted one.
5. Fused update: equals the unfused run, and the gradient is None after backward (the memory claim).
CLI level (tiny random Qwen3, torchrun / plain, CPU, gloo; helpers of test_qat_dist.py):
6. train --optimizer X for X in lion, adafactor, adamw8bit: trains, logs the state bytes, resumes
   from a checkpoint to the same factors as the uninterrupted run, DDP world 2 equals plain.
7. Refusals: fused with world size > 1, factored / 8-bit states with --parallel fsdp, resuming
   with a different optimizer.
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

try:
    import test_qat_dist as td  # noqa: E402
except Exception as e:  # pragma: no cover
    td = None
    print("test_qat_dist unavailable:", e)


def _layer(seed=0, d_out=24, d_in=40, rank=6):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(d_out, d_in, generator=g) / math.sqrt(d_in)
    return w, qat.LBLinear.from_dense(w, rank, residual=True)


def _named(m):
    return [(n, p) for n, p in m.named_parameters()]


def _toy_loss(m, w, x):
    return torch.mean((m(x) - x @ w.t()) ** 2)


def _train(rule, lr, steps=200, fused=False, seed=0, **kw):
    """`rule` through LBOpt (also adamw: the default CLI path is torch Adam, see TestTraining)."""
    w, m = _layer(seed)
    x = torch.randn(32, 40, generator=torch.Generator().manual_seed(5))
    opt = qo.LBOpt(qo.split_groups(_named(m), rule, lr, **kw))
    if fused:
        opt.enable_fused()
    start = {n: p.detach().clone() for n, p in m.named_parameters()}
    first = float(_toy_loss(m, w, x))
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        _toy_loss(m, w, x).backward()
        opt.step()
    return m, opt, start, first, float(_toy_loss(m, w, x)), (w, x)


# ------------------------------------------------------------------------------------------------


class TestRulesAgainstReferences(unittest.TestCase):
    def _run_pair(self, make_ref, rule, steps=5, lr=1e-2, **kw):
        torch.manual_seed(0)
        p1 = torch.nn.Parameter(torch.randn(12, 20))
        p2 = torch.nn.Parameter(p1.detach().clone())
        opt = qo.LBOpt([dict(params=[p1], rule=rule, lr=lr, **kw)])
        ref = make_ref(p2, lr)
        for t in range(steps):
            g = torch.randn(12, 20, generator=torch.Generator().manual_seed(100 + t))
            p1.grad, p2.grad = g.clone(), g.clone()
            opt.step()
            ref(t + 1)
        return p1.detach(), p2.detach()

    def test_adamw_rule_equals_torch_adam(self):
        def make(p, lr):
            o = torch.optim.Adam([p], lr=lr, betas=(0.9, 0.999))
            return lambda t: o.step()

        a, b = self._run_pair(make, "adamw")
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)

    def test_lion_equals_numpy_reference(self):
        lr, b1, b2 = 1e-2, 0.9, 0.99

        def make(p, lr_):
            m = np.zeros(p.shape, np.float64)
            x = p.detach().double().numpy().copy()

            def step(t):
                nonlocal m, x
                g = p.grad.double().numpy()
                x = x - lr * np.sign(b1 * m + (1 - b1) * g)
                m = b2 * m + (1 - b2) * g
                p.data = torch.as_tensor(x, dtype=torch.float32)

            return step

        a, b = self._run_pair(make, "lion", lr=lr)
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)

    def test_adafactor_equals_numpy_reference(self):
        lr = 1e-2

        def make(p, lr_):
            R = np.zeros(p.shape[0])
            C = np.zeros(p.shape[1])
            x = p.detach().double().numpy().copy()

            def step(t):
                nonlocal R, C, x
                g = p.grad.double().numpy()
                beta = 1 - t ** -0.8
                g2 = g * g + 1e-30
                R = beta * R + (1 - beta) * g2.mean(1)
                C = beta * C + (1 - beta) * g2.mean(0)
                v = np.outer(R, C) / R.mean()
                u = g / np.sqrt(v)
                u = u / max(1.0, math.sqrt((u * u).mean()))
                x = x - lr * u
                p.data = torch.as_tensor(x, dtype=torch.float32)

            return step

        a, b = self._run_pair(make, "adafactor", lr=lr)
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)

    def test_adamw8bit_tracks_f32_adam(self):
        torch.manual_seed(0)
        p1 = torch.nn.Parameter(torch.randn(40, 64))
        p2 = torch.nn.Parameter(p1.detach().clone())
        o8 = qo.LBOpt([dict(params=[p1], rule="adamw8bit", lr=1e-3)])
        o32 = qo.LBOpt([dict(params=[p2], rule="adamw", lr=1e-3)])
        # gradient with a heavy-tailed scale per row, like real layers
        scale = torch.exp(torch.randn(40, 1, generator=torch.Generator().manual_seed(3)))
        for t in range(40):
            g = torch.randn(40, 64, generator=torch.Generator().manual_seed(t)) * scale
            p1.grad, p2.grad = g.clone(), g.clone()
            o8.step()
            o32.step()
        drift = (p1 - p2).abs().max() / p2.abs().max()
        self.assertLess(float(drift), 0.05)
        # and the 8-bit run is not simply the F32 run (the states really are quantised)
        self.assertGreater(float((p1 - p2).abs().max()), 0.0)

    def test_8bit_second_moment_never_rounds_to_a_zero_denominator(self):
        # one huge gradient element makes every other element of its block quantise to level 0:
        # without the floor those would divide m by eps alone and jump by lr * |m| / 1e-8
        p = torch.nn.Parameter(torch.zeros(1, 256))
        opt = qo.LBOpt([dict(params=[p], rule="adamw8bit", lr=1e-3)])
        g = torch.full((1, 256), 1e-3)
        g[0, 0] = 1e3
        for _ in range(3):
            p.grad = g.clone()
            opt.step()
        self.assertLess(float(p.detach()[0, 1:].abs().max()), 10 * 1e-3)

    def test_each_parameter_has_its_own_rounding_stream(self):
        ps = [torch.nn.Parameter(torch.zeros(4, 64)) for _ in range(3)]
        opt = qo.LBOpt([dict(params=ps, rule="adamw8bit", lr=1e-3)])
        seeds = {int(opt._generator(p, 1).initial_seed()) for p in ps}
        self.assertEqual(len(seeds), 3)
        self.assertNotEqual(opt._generator(ps[0], 1).initial_seed(), opt._generator(ps[0], 2).initial_seed())

    def test_quantize_roundtrip_error_is_bounded_and_unbiased(self):
        gen = torch.Generator().manual_seed(0)
        x = torch.randn(4096) * torch.exp(torch.randn(4096) * 2)
        errs = []
        for s in range(64):
            gen.manual_seed(s)
            q, a = qo.quantize(x, 256, True, gen)
            errs.append(qo.dequantize(q, a, x.numel(), 256, True))
        e = torch.stack(errs)
        amax = x.reshape(-1, 256).abs().amax(1).repeat_interleave(256)
        # every value is within one quantisation step of its block's range (step in value space
        # is at most 2 * amax / 127 near the maximum)
        self.assertLess(float(((e - x).abs() / amax).max()), 2.0 / 127 + 1e-6)
        # stochastic rounding: the mean over many roundings approaches the value
        self.assertLess(float(((e.mean(0) - x).abs() / amax).max()), 0.01)
        # and it is not nearest rounding (different seeds give different codes)
        self.assertGreater(float(e.std(0).max()), 0.0)


def _np_adafactor_2d(x, grads, lr):
    """Independent float64 numpy Adafactor (Shazeer and Stern, no momentum, clipping d = 1) of ONE matrix."""
    R = np.zeros(x.shape[0])
    C = np.zeros(x.shape[1])
    x = x.astype(np.float64).copy()
    for t, g in enumerate(grads, 1):
        g = g.astype(np.float64)
        beta = 1 - t ** -0.8
        g2 = g * g + 1e-30
        R = beta * R + (1 - beta) * g2.mean(1)
        C = beta * C + (1 - beta) * g2.mean(0)
        u = g / np.sqrt(np.outer(R, C) / R.mean())
        u = u / max(1.0, math.sqrt((u * u).mean()))
        x = x - lr * u
    return x


def _expert_grads(E, R, Cc, steps, seed=0):
    """Per-expert gradients with very different scales and row profiles (a shared statistic would show)."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(steps):
        scale = torch.exp(2 * torch.randn(E, 1, 1, generator=g))
        rows = torch.exp(torch.randn(E, R, 1, generator=g))
        out.append((torch.randn(E, R, Cc, generator=g) * scale * rows).numpy())
    return out


class TestAdafactorBatched(unittest.TestCase):
    E, R, C, STEPS = 5, 12, 20, 6

    def _run(self, shape, steps=None, lr=1e-2, rule="adafactor"):
        torch.manual_seed(1)
        p = torch.nn.Parameter(torch.randn(*shape))
        x0 = p.detach().numpy().copy()
        opt = qo.LBOpt([dict(params=[p], rule=rule, lr=lr)])
        grads = _expert_grads(self.E, self.R, self.C, steps or self.STEPS)
        for g in grads:
            p.grad = torch.as_tensor(g)
            opt.step()
        return p.detach().double().numpy(), x0, grads, opt, p

    def test_3d_equals_numpy_adafactor_of_each_expert_separately(self):
        got, x0, grads, opt, _ = self._run((self.E, self.R, self.C))
        for e in range(self.E):
            want = _np_adafactor_2d(x0[e], [g[e] for g in grads], 1e-2)
            np.testing.assert_allclose(got[e], want, rtol=1e-4, atol=1e-6, err_msg=f"expert {e}")

    def test_3d_equals_the_2d_rule_run_on_each_expert(self):
        got, x0, grads, _, _ = self._run((self.E, self.R, self.C))
        for e in range(self.E):
            q = torch.nn.Parameter(torch.as_tensor(x0[e]).clone())
            o = qo.LBOpt([dict(params=[q], rule="adafactor", lr=1e-2)])
            for g in grads:
                q.grad = torch.as_tensor(g[e])
                o.step()
            np.testing.assert_allclose(got[e], q.detach().double().numpy(), rtol=1e-5, atol=1e-7)

    def test_an_expert_with_zero_gradient_stays_put_and_finite(self):
        # an expert no token reached: g = 0, so row/col are ~1e-30 and their product underflows F32
        p = torch.nn.Parameter(torch.randn(3, 8, 10))
        x0 = p.detach().clone()
        opt = qo.LBOpt([dict(params=[p], rule="adafactor", lr=1e-2)])
        for k in range(3):
            g = torch.randn(3, 8, 10, generator=torch.Generator().manual_seed(k))
            g[1] = 0.0
            p.grad = g
            opt.step()
        self.assertTrue(bool(torch.isfinite(p).all()))
        torch.testing.assert_close(p[1], x0[1], rtol=0, atol=0)
        self.assertGreater(float((p[0] - x0[0]).abs().max()), 1e-4)

    def test_4d_is_a_batch_of_matrices(self):
        torch.manual_seed(2)
        p = torch.nn.Parameter(torch.randn(2, 3, 8, 10))
        x0 = p.detach().numpy().copy()
        opt = qo.LBOpt([dict(params=[p], rule="adafactor", lr=1e-2)])
        gs = [torch.randn(2, 3, 8, 10, generator=torch.Generator().manual_seed(k)) * torch.exp(torch.randn(2, 3, 1, 1)) for k in range(4)]
        for g in gs:
            p.grad = g.clone()
            opt.step()
        for a in range(2):
            for b in range(3):
                want = _np_adafactor_2d(x0[a, b], [g[a, b].numpy() for g in gs], 1e-2)
                np.testing.assert_allclose(p.detach().double().numpy()[a, b], want, rtol=1e-4, atol=1e-6)

    def test_state_shapes_are_per_expert_vectors(self):
        _, _, _, opt, p = self._run((self.E, self.R, self.C), steps=1)
        st = opt.state[p]
        self.assertEqual(tuple(st["row"].shape), (self.E, self.R))
        self.assertEqual(tuple(st["col"].shape), (self.E, self.C))

    def test_1d_is_unfactored_and_matches_numpy(self):
        torch.manual_seed(3)
        p = torch.nn.Parameter(torch.randn(17))
        x = p.detach().double().numpy().copy()
        opt = qo.LBOpt([dict(params=[p], rule="adafactor", lr=1e-2)])
        V = np.zeros(17)
        for t in range(1, 6):
            g = torch.randn(17, generator=torch.Generator().manual_seed(t))
            p.grad = g.clone()
            opt.step()
            gg = g.double().numpy()
            beta = 1 - t ** -0.8
            V = beta * V + (1 - beta) * (gg * gg + 1e-30)
            u = gg / np.sqrt(V)
            x = x - 1e-2 * u / max(1.0, math.sqrt((u * u).mean()))
        np.testing.assert_allclose(p.detach().double().numpy(), x, rtol=1e-4, atol=1e-6)
        self.assertEqual(tuple(opt.state[p]["v"].shape), (17,))

    def test_state_bytes_are_o_rows_plus_cols_per_expert(self):
        E, R, Cc = 8, 64, 96
        p = torch.nn.Parameter(torch.randn(E, R, Cc))
        opt = qo.LBOpt([dict(params=[p], rule="adafactor", lr=1e-3)])
        p.grad = torch.randn_like(p)
        opt.step()
        got = qo.state_bytes(opt)
        self.assertEqual(got, 4 * E * (R + Cc) + 4)
        self.assertEqual(got, qo.predict_state_bytes("adafactor", (E, R, Cc)))
        self.assertLess(got, 0.02 * qo.predict_state_bytes("adamw", (E, R, Cc)))

    def test_checkpoint_round_trip_3d_and_old_2d_state(self):
        _, _, grads, opt, p = self._run((self.E, self.R, self.C), steps=3)
        flat = opt.state_flat({p: "w"})
        q = torch.nn.Parameter(p.detach().clone())
        o2 = qo.LBOpt([dict(params=[q], rule="adafactor", lr=1e-2)])
        o2.load_state_flat(flat, {"w": q})
        g = torch.as_tensor(grads[0])
        p.grad, q.grad = g.clone(), g.clone()
        opt.step()
        o2.step()
        torch.testing.assert_close(p, q, rtol=0, atol=0)
        # a 2-D state written by the previous layout (row [rows], col [cols], step) loads unchanged
        p2 = torch.nn.Parameter(torch.randn(7, 9))
        old = {"w/step": torch.tensor(4.0), "w/row": torch.rand(7) + 0.1, "w/col": torch.rand(9) + 0.1}
        o3 = qo.LBOpt([dict(params=[p2], rule="adafactor", lr=1e-2)])
        o3.load_state_flat(old, {"w": p2})
        p2.grad = torch.randn(7, 9)
        o3.step()
        self.assertEqual(float(o3.state[p2]["step"]), 5.0)
        # a 2-D state into a 3-D parameter is refused with a message, not a broadcast error
        o4 = qo.LBOpt([dict(params=[q], rule="adafactor", lr=1e-2)])
        with self.assertRaisesRegex(ValueError, "does not fit"):
            o4.load_state_flat({"w/step": torch.tensor(1.0), "w/row": torch.ones(self.R), "w/col": torch.ones(self.C)}, {"w": q})

    def test_1d_state_of_the_wrong_layout_is_refused(self):
        p = torch.nn.Parameter(torch.zeros(6))
        o = qo.LBOpt([dict(params=[p], rule="adafactor", lr=1e-2)])
        for bad in ({"w/v": torch.ones(4)}, {"w/row": torch.ones(6), "w/col": torch.ones(1)}):
            with self.assertRaisesRegex(ValueError, "does not fit"):
                o.load_state_flat(dict(bad, **{"w/step": torch.tensor(1.0)}), {"w": p})

    def test_fused_equals_unfused_for_3d(self):
        outs = []
        for fused in (False, True):
            torch.manual_seed(4)
            p = torch.nn.Parameter(torch.randn(self.E, self.R, self.C))
            opt = qo.LBOpt([dict(params=[p], rule="adafactor", lr=1e-2)])
            if fused:
                opt.enable_fused()
            for g in _expert_grads(self.E, self.R, self.C, 3):
                opt.zero_grad(set_to_none=True)
                (p * torch.as_tensor(g)).sum().backward()
                opt.step()
            outs.append(p.detach().clone())
            if fused:
                self.assertIsNone(p.grad)
        torch.testing.assert_close(outs[0], outs[1], rtol=1e-6, atol=1e-7)

    def test_expert_scale_vectors_stay_on_adamw(self):
        named = [("blk.0.pri_u", torch.nn.Parameter(torch.zeros(4, 8, 2))), ("blk.0.pri_h", torch.nn.Parameter(torch.zeros(4, 8))),
                 ("blk.0.pri_l", torch.nn.Parameter(torch.zeros(4, 2))), ("blk.0.attn.pri_v", torch.nn.Parameter(torch.zeros(8, 2))),
                 ("blk.0.pri_g", torch.nn.Parameter(torch.zeros(8)))]
        groups = {g["rule"]: [id(p) for p in g["params"]] for g in qo.split_groups(named, "adafactor", 1e-3)}
        self.assertEqual(groups["adafactor"], [id(named[0][1]), id(named[3][1])])
        self.assertEqual(groups["adamw"], [id(named[1][1]), id(named[2][1]), id(named[4][1])])


class TestTraining(unittest.TestCase):
    LR = {"adamw": 3e-3, "adamw8bit": 3e-3, "adamw4bit": 3e-3, "lion": 3e-3, "lion8bit": 3e-3, "lion4bit": 3e-3, "adafactor": 3e-3, "muon": 3e-3, "normuon": 3e-3, "meqmuon": 3e-3, "resqadam": 3e-3}

    def test_every_optimizer_reduces_loss_and_moves_every_tensor(self):
        for rule in qo.LATENT_RULES:
            with self.subTest(rule=rule):
                m, _, start, first, last, _ = _train(rule, self.LR[rule])
                self.assertLess(last, 0.8 * first, f"{rule}: {first:.4g} -> {last:.4g}")
                for n, p in m.named_parameters():
                    self.assertGreater(float((p.detach() - start[n]).abs().max()), 0.0, f"{rule}: {n} did not move")

    def test_scale_vectors_always_use_adamw(self):
        w, m = _layer()
        opt = qo.build_optimizer("lion", _named(m), 1e-3)
        rules = {g["rule"]: [tuple(p.shape) for p in g["params"]] for g in opt.param_groups}
        self.assertEqual(set(rules), {"lion", "adamw"})
        self.assertTrue(all(len(s) == 2 for s in rules["lion"]))
        self.assertTrue(all(len(s) == 1 for s in rules["adamw"]))
        self.assertEqual(len(rules["lion"]) + len(rules["adamw"]), len(list(m.parameters())))

    def test_default_adamw_is_the_unchanged_torch_adam(self):
        _, m = _layer()
        self.assertIs(type(qo.build_optimizer("adamw", _named(m), 1e-3)), torch.optim.Adam)
        self.assertIs(type(qo.build_optimizer("adamw", _named(m), 1e-3, weight_decay=0.1)), torch.optim.AdamW)

    def test_weight_decay_shrinks_latents_not_scales(self):
        _, m = _layer()
        opt = qo.build_optimizer("lion", _named(m), 1e-2, weight_decay=0.5)
        for p in m.parameters():
            p.grad = torch.zeros_like(p)
        before = {n: p.detach().clone() for n, p in m.named_parameters()}
        opt.step()
        for n, p in m.named_parameters():
            if p.ndim == 2:
                torch.testing.assert_close(p.detach(), before[n] * (1 - 1e-2 * 0.5) - 0.0, rtol=1e-6, atol=1e-7)
            else:
                torch.testing.assert_close(p.detach(), before[n])


class TestStateAccounting(unittest.TestCase):
    def test_measured_bytes_equal_the_model(self):
        for rule in qo.LATENT_RULES:
            with self.subTest(rule=rule):
                m, opt, *_ = _train(rule, 1e-3, steps=2)
                want = 0
                for g in opt.param_groups:
                    for p in g["params"]:
                        want += qo.predict_state_bytes(g["rule"], tuple(p.shape))
                self.assertEqual(qo.state_bytes(opt), want)
                self.assertGreater(want, 0)

    def test_savings_against_adamw(self):
        shapes = [(3072, 700), (1024, 1500), (2048, 1024)]
        a = sum(qo.predict_state_bytes("adamw", s) for s in shapes)
        self.assertLess(sum(qo.predict_state_bytes("adamw8bit", s) for s in shapes) / a, 0.30)
        self.assertGreater(sum(qo.predict_state_bytes("adamw8bit", s) for s in shapes) / a, 0.24)
        self.assertAlmostEqual(sum(qo.predict_state_bytes("lion", s) for s in shapes) / a, 0.5, places=3)
        self.assertLess(sum(qo.predict_state_bytes("adafactor", s) for s in shapes) / a, 0.01)

    def test_real_optimizer_is_smaller_than_adamw(self):
        sizes = {}
        for rule in qo.LATENT_RULES:
            ps = [torch.nn.Parameter(torch.randn(256, 300)), torch.nn.Parameter(torch.randn(300, 256))]
            opt = qo.LBOpt([dict(params=ps, rule=rule, lr=1e-3)])
            for p in ps:
                p.grad = torch.randn_like(p)
            opt.step()
            sizes[rule] = qo.state_bytes(opt)
        self.assertLess(sizes["adamw8bit"], 0.4 * sizes["adamw"])
        self.assertLess(sizes["lion"], 0.6 * sizes["adamw"])
        self.assertLess(sizes["adafactor"], 0.2 * sizes["adamw"])


class TestCheckpoint(unittest.TestCase):
    def test_roundtrip_every_tensor_and_next_step_equal(self):
        for rule in qo.LATENT_RULES:
            with self.subTest(rule=rule):
                w, m = _layer()
                x = torch.randn(32, 40, generator=torch.Generator().manual_seed(5))
                names = dict(m.named_parameters())
                fqn_of = {p: n for n, p in names.items()}
                opt = qo.LBOpt(qo.split_groups(_named(m), rule, 1e-3))
                for _ in range(4):
                    opt.zero_grad()
                    _toy_loss(m, w, x).backward()
                    opt.step()
                flat = opt.state_flat(fqn_of)
                # a clone of the model at this point, with a fresh optimizer that loads the state
                m2 = qat.LBLinear.from_dense(w, 6, residual=True)
                m2.load_state_dict(m.state_dict())
                opt2 = qo.LBOpt(qo.split_groups(_named(m2), rule, 1e-3))
                opt2.load_state_flat(flat, dict(m2.named_parameters()))
                flat2 = opt2.state_flat({p: n for n, p in m2.named_parameters()})
                self.assertEqual(set(flat), set(flat2))
                for k in flat:
                    self.assertEqual(flat[k].dtype, flat2[k].dtype, k)
                    self.assertTrue(torch.equal(flat[k], flat2[k]), k)
                for mm, oo in ((m, opt), (m2, opt2)):
                    oo.zero_grad()
                    _toy_loss(mm, w, x).backward()
                    oo.step()
                for (n, a), (_, b) in zip(m.named_parameters(), m2.named_parameters()):
                    self.assertTrue(torch.equal(a, b), f"{rule}: {n} differs after the resumed step")

    def test_negative_control_without_state_differs(self):
        w, m = _layer()
        x = torch.randn(32, 40, generator=torch.Generator().manual_seed(5))
        opt = qo.build_optimizer("lion", _named(m), 1e-3)
        for _ in range(4):
            opt.zero_grad()
            _toy_loss(m, w, x).backward()
            opt.step()
        m2 = qat.LBLinear.from_dense(w, 6, residual=True)
        m2.load_state_dict(m.state_dict())
        opt2 = qo.build_optimizer("lion", _named(m2), 1e-3)  # no state loaded
        for mm, oo in ((m, opt), (m2, opt2)):
            oo.zero_grad()
            _toy_loss(mm, w, x).backward()
            oo.step()
        diffs = [float((a - b).abs().max()) for (_, a), (_, b) in zip(m.named_parameters(), m2.named_parameters())]
        self.assertGreater(max(diffs), 0.0)


class TestFused(unittest.TestCase):
    def test_fused_equals_unfused_and_frees_the_gradients(self):
        for rule in qo.LATENT_RULES:
            with self.subTest(rule=rule):
                mu = _train_lb(rule, False)[0]
                mf, of, (w, x) = _train_lb(rule, True)
                for (n, a), (_, b) in zip(mu.named_parameters(), mf.named_parameters()):
                    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-7, msg=n)
                of.zero_grad()
                _toy_loss(mf, w, x).backward()
                self.assertTrue(all(p.grad is None for p in mf.parameters()), "gradients are alive after a fused backward")

    def test_unfused_keeps_the_gradients(self):
        m, opt, _, _, _, (w, x) = _train("lion", 1e-3, steps=1)
        opt.zero_grad()
        _toy_loss(m, w, x).backward()
        self.assertTrue(all(p.grad is not None for p in m.parameters()))

    def test_fused_step_is_a_noop_and_cannot_double_update(self):
        m, opt, *_ = _train("lion", 1e-3, steps=1, fused=True)
        for p in m.parameters():  # a gradient that is alive (as if a hook had not run)
            p.grad = torch.ones_like(p)
        before = {n: p.detach().clone() for n, p in m.named_parameters()}
        opt.step()
        for n, p in m.named_parameters():
            self.assertTrue(torch.equal(p, before[n]))


def _train_lb(rule, fused, steps=5):
    """`rule` through LBOpt in both modes (build_optimizer returns torch Adam for unfused adamw)."""
    w, m = _layer()
    x = torch.randn(32, 40, generator=torch.Generator().manual_seed(5))
    opt = qo.LBOpt(qo.split_groups(_named(m), rule, 2e-3))
    if fused:
        opt.enable_fused()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        _toy_loss(m, w, x).backward()
        opt.step()
    return m, opt, (w, x)


# ------------------------------------------------------------------------------------------------


@unittest.skipIf(td is None, "test_qat_dist helpers not importable")
class TestCli(unittest.TestCase):
    OPTS = ("lion", "adafactor", "adamw8bit")
    LR = {"lion": "1e-3", "adafactor": "3e-3", "adamw8bit": "3e-3"}

    @classmethod
    def setUpClass(cls):
        cls.F = td.Fixture.get()

    def _run(self, name, opt, **kw):
        extra = ["--optimizer", opt, "--lr", self.LR[opt]] + list(kw.pop("extra", ()))
        return self.F.run(f"{name}_{opt}", extra=extra, **kw)

    def _maxrel(self, a, b):
        worst = 0.0
        for g, sd in a["linears"].items():
            for k, v in sd.items():
                ref = b["linears"][g][k]
                worst = max(worst, float((v - ref).abs().max() / ref.abs().max().clamp_min(1e-12)))
        return worst

    def test_train_logs_state_bytes_and_changes_the_factors(self):
        init = td._factors(self.F.run("init_only", extra=["--lr", "0"], steps=1))
        for opt in self.OPTS:
            with self.subTest(opt=opt):
                out = self._run("plain", opt)
                log = td._log(out)
                rows = [r for r in log if "opt_state_bytes" in r]
                self.assertTrue(rows, "no opt_state_bytes logged")
                st = td._state(out)
                self.assertEqual(st["optimizer"], opt)
                self.assertGreater(self._maxrel(td._factors(out), init), 1e-4)
                vals = [r["val_ppl"] for r in log if "val_ppl" in r]
                self.assertTrue(all(math.isfinite(v) for v in vals))

    def test_resume_equals_uninterrupted(self):
        for opt in self.OPTS:
            with self.subTest(opt=opt):
                full = self._run("full", opt)
                half = self._run("half", opt, extra=["--stop-at", "3"])
                res = self._run("res", opt, extra=["--resume", os.path.join(half, "factors.pt")])
                self.assertLess(self._maxrel(td._factors(res), td._factors(full)), 1e-4, opt)

    def test_resume_without_state_is_not_equal(self):
        half = self._run("half_ns", "lion", extra=["--stop-at", "3"])
        os.remove(os.path.join(half, "train_state.pt"))
        res = self._run("res_ns", "lion", extra=["--resume", os.path.join(half, "factors.pt")])
        full = self._run("full_ns", "lion")
        self.assertGreater(self._maxrel(td._factors(res), td._factors(full)), 1e-3)

    def test_ddp_world_2_equals_plain(self):
        for opt in self.OPTS:
            with self.subTest(opt=opt):
                plain = self._run("pl2", opt)
                ddp = self._run("ddp2", opt, nproc=2)
                tol = 1e-4 if opt != "adamw8bit" else 3e-2  # codes are discontinuous: a 1e-7 gradient difference can flip one
                self.assertLess(self._maxrel(td._factors(ddp), td._factors(plain)), tol, opt)

    def test_fused_matches_unfused_and_logs_smaller_memory(self):
        a = self._run("unf", "lion", extra=["--clip", "0"])
        b = self._run("fus", "lion", extra=["--clip", "0", "--fused-update"])
        self.assertLess(self._maxrel(td._factors(a), td._factors(b)), 1e-4)
        # the default --clip 1.0 is ignored under --fused-update (documented): same factors as --clip 0
        c = self._run("fus_defclip", "lion", extra=["--fused-update"])
        self.assertLess(self._maxrel(td._factors(b), td._factors(c)), 1e-6)
        out = os.path.join(self.F.d, "fus_defclip_lion")
        gn = [r["gnorm"] for r in td._log(out) if "gnorm" in r]
        self.assertTrue(gn and all(g == 0.0 for g in gn), "a gradient norm was computed under --fused-update")

    def test_refusals(self):
        import subprocess

        def attempt(name, extra, nproc):
            out = os.path.join(self.F.d, name)
            cmd = [os.path.join(HERE, "qat.py"), "train", "--hf", self.F.hf, "--dense-gguf", os.path.join(self.F.d, "dense.gguf"),
                   "--text", os.path.join(self.F.d, "train.npy"), "--out", out, "--bpw", "2.5", "--seq", "16",
                   "--batch", "4", "--steps", "2", "--dtype", "fp32", "--device", "cpu", *extra]
            if nproc:
                cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(nproc)] + cmd
            else:
                cmd = [sys.executable] + cmd
            return subprocess.run(cmd, env=td._env(), capture_output=True, text=True, timeout=300)

        r = attempt("ref_fused_ddp", ["--optimizer", "lion", "--fused-update"], 2)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--fused-update needs a single process", r.stdout + r.stderr)
        r = attempt("ref_fsdp", ["--optimizer", "adafactor", "--parallel", "fsdp"], 2)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("not supported with --parallel fsdp", r.stdout + r.stderr)
        half = self._run("half_x", "lion", extra=["--stop-at", "3"])
        r = attempt("ref_swap", ["--optimizer", "adafactor", "--resume", os.path.join(half, "factors.pt")], 0)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("checkpoint optimizer is lion", r.stdout + r.stderr)


@unittest.skipIf(td is None, "test_qat_dist helpers not importable")
class TestAdafactorMoeCli(unittest.TestCase):
    """qat.py train --optimizer adafactor on a tiny random Granite MoE (3-D expert factors), CPU, fp32."""

    @classmethod
    def setUpClass(cls):
        import test_qat_moe_dist as tmd

        cls.F = tmd.MoeFixture.get()
        cls.out = {}
        for opt in ("adafactor", "adamw"):
            cls.out[opt] = cls.F.run(f"af_{opt}", extra=["--optimizer", opt, "--lr", "3e-3"])

    def test_trains_finite_with_small_state(self):
        log = td._log(self.out["adafactor"])
        vals = [r["val_ppl"] for r in log if "val_ppl" in r]
        self.assertTrue(vals and all(math.isfinite(v) for v in vals))
        losses = [r["loss"] for r in log if "loss" in r]
        self.assertTrue(losses and all(math.isfinite(v) for v in losses))
        sb = {k: [r["opt_state_bytes"] for r in td._log(o) if "opt_state_bytes" in r][-1] for k, o in self.out.items()}
        self.assertLess(sb["adafactor"], 0.5 * sb["adamw"], sb)  # the tiny model's AdamW scale vectors dominate this total
        init = torch.load(os.path.join(self.out["adafactor"], "factors_init.pt"), weights_only=True)
        fin = td._factors(self.out["adafactor"])
        moved = max(float((fin["linears"][g]["pri_u"] - sd["pri_u"]).abs().max()) for g, sd in init["linears"].items() if "_exps." in g)
        self.assertGreater(moved, 1e-4)
        st = td._state(self.out["adafactor"])["optim"]
        rows = {k: tuple(v.shape) for k, v in st.items() if k.endswith("/row") and "block_sparse_moe" in k and k.rpartition("/")[0][-2:] in ("_u", "_v")}
        self.assertTrue(rows and all(len(s) == 2 and s[0] == 4 for s in rows.values()), rows)  # [n_expert, rows]
        # the expert factor state is exactly the model's prediction: 4 B x E x (rows + cols) per latent, no more
        want = sum(qo.predict_state_bytes("adafactor", tuple(sd[k].shape)) - 4 for g, sd in fin["linears"].items()
                   if "_exps." in g for k in sd if k.endswith(("_u", "_v")))
        got = sum(v.numel() * v.element_size() for k, v in st.items()
                  if "block_sparse_moe" in k and k.endswith(("_u/row", "_u/col", "_v/row", "_v/col")))
        self.assertEqual(got, want)

    def test_resume_round_trips(self):
        half = self.F.run("af_half", extra=["--optimizer", "adafactor", "--lr", "3e-3", "--stop-at", "3"])
        res = self.F.run("af_res", extra=["--optimizer", "adafactor", "--lr", "3e-3", "--resume", os.path.join(half, "factors.pt")])
        a, b = td._flat_factors(self.out["adafactor"]), td._flat_factors(res)
        self.assertLess(td._max_rel(a, b), 1e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
