"""Unit and integration tests for Tequila (ICLR 2026) Trapping-Free Ternary Quantization,
TQ1_58 5-trit/byte codec, ParetoQ Multi-Bit Unified QAT, and Hybrid Per-Layer Precision Policy.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_LB_DIR = str(Path(__file__).resolve().parent)
if _LB_DIR not in sys.path:
    sys.path.insert(0, _LB_DIR)

import tequila_paretoq as tp  # noqa: E402


class TestTQ158PackUnpack(unittest.TestCase):
    def test_exhaustive_243_combinations_bijection(self):
        seen_bytes: set[int] = set()
        for t0 in (-1, 0, 1):
            for t1 in (-1, 0, 1):
                for t2 in (-1, 0, 1):
                    for t3 in (-1, 0, 1):
                        for t4 in (-1, 0, 1):
                            trits = torch.tensor([t0, t1, t2, t3, t4], dtype=torch.int8)
                            packed = tp.pack_5trits(trits)
                            self.assertEqual(packed.dtype, torch.uint8)
                            self.assertEqual(packed.numel(), 1)
                            b = int(packed[0].item())
                            self.assertGreaterEqual(b, 0)
                            self.assertLess(b, 243)
                            seen_bytes.add(b)
                            unpacked = tp.unpack_5trits(packed, 5)
                            self.assertEqual(unpacked.dtype, torch.int8)
                            torch.testing.assert_close(unpacked, trits)
        self.assertEqual(len(seen_bytes), 243)

    def test_arbitrary_shapes_and_exact_160_bpw(self):
        gen = torch.Generator().manual_seed(1234)
        shapes = [
            (0,),
            (1,),
            (2,),
            (3,),
            (4,),
            (5,),
            (7,),
            (13,),
            (7, 11),
            (3, 5, 17),
            (64, 125),
        ]
        for shape in shapes:
            trits = torch.randint(-1, 2, shape, generator=gen, dtype=torch.int8)
            packed = tp.pack_5trits(trits)
            n = trits.numel()
            self.assertEqual(packed.numel(), (n + 4) // 5)
            if n > 0 and n % 5 == 0:
                bpw = 8.0 * packed.numel() / n
                self.assertAlmostEqual(bpw, 1.60, places=12)
            unpacked = tp.unpack_5trits(packed, shape)
            self.assertEqual(tuple(unpacked.shape), shape)
            torch.testing.assert_close(unpacked, trits)

    def test_corrupt_byte_raises(self):
        with self.assertRaises(ValueError):
            tp.unpack_5trits(torch.tensor([243], dtype=torch.uint8), 5)
        with self.assertRaises(ValueError):
            tp.unpack_5trits(torch.tensor([255], dtype=torch.uint8), 5)


class TestTequilaTernary(unittest.TestCase):
    def _make_trapped_linear_problem(self, seed: int = 2026):
        gen = torch.Generator().manual_seed(seed)
        d_in, d_out, n_tok = 16, 8, 32
        w_star = torch.where(torch.randn(d_out, d_in, generator=gen) >= 0.0, 1.0, -1.0)
        w_init = torch.empty(d_out, d_in)
        w_init[:, :4] = 2.0 * w_star[:, :4]
        for c in range(4, d_in):
            w_init[:, c] = 0.02 if (c % 2 == 0) else -0.02
        x = torch.randn(n_tok, d_in, generator=gen)
        y_tgt = x @ w_star.t()
        return w_init, x, y_tgt

    def test_deadzone_escape_linear_qat(self):
        w_init, x, y_tgt = self._make_trapped_linear_problem()

        def run_qat(tequila_lambda: float, steps: int = 100, lr: float = 0.15) -> tuple[float, float]:
            layer = tp.TequilaTernaryLinear(
                16, 8, bias=False,
                tequila_lambda=tequila_lambda,
                per_row_scale=True,
                bias_mode=False,
                use_ste=True,
                ste_in_deadzone=False,
            )
            with torch.no_grad():
                layer.weight.copy_(w_init)
            opt = torch.optim.SGD(layer.parameters(), lr=lr)
            last_loss = 0.0
            for _ in range(steps):
                opt.zero_grad()
                pred = layer(x)
                loss = (pred - y_tgt).pow(2).mean()
                loss.backward()
                opt.step()
                last_loss = float(loss.item())
            return last_loss, layer.deadzone_fraction()

        loss_std, dz_std = run_qat(0.0)
        loss_teq, dz_teq = run_qat(0.5)

        self.assertGreaterEqual(dz_std, 0.65)
        self.assertLess(dz_teq, 0.40)
        self.assertLess(dz_teq, 0.55 * dz_std)
        self.assertLess(loss_teq, loss_std * 0.35)

    def test_deadzone_escape_mlp_qat(self):
        gen = torch.Generator().manual_seed(77)
        d_in, d_hid, d_out, n_tok = 16, 16, 8, 48
        x = torch.randn(n_tok, d_in, generator=gen)
        w1_star = torch.where(torch.randn(d_hid, d_in, generator=gen) >= 0.0, 1.0, -1.0)
        w2_star = torch.where(torch.randn(d_out, d_hid, generator=gen) >= 0.0, 1.0, -1.0)
        y_tgt = torch.nn.functional.gelu(x @ w1_star.t()) @ w2_star.t()

        w1_init = torch.empty(d_hid, d_in)
        w1_init[:, :4] = 2.0 * w1_star[:, :4]
        w1_init[:, 4:] = 0.02 * torch.where(torch.arange(d_in - 4) % 2 == 0, 1.0, -1.0)
        w2_init = torch.empty(d_out, d_hid)
        w2_init[:, :4] = 2.0 * w2_star[:, :4]
        w2_init[:, 4:] = 0.02 * torch.where(torch.arange(d_hid - 4) % 2 == 0, 1.0, -1.0)

        def run_mlp(tequila_lambda: float) -> tuple[float, float]:
            l1 = tp.TequilaTernaryLinear(d_in, d_hid, tequila_lambda=tequila_lambda, ste_in_deadzone=False)
            l2 = tp.TequilaTernaryLinear(d_hid, d_out, tequila_lambda=tequila_lambda, ste_in_deadzone=False)
            with torch.no_grad():
                l1.weight.copy_(w1_init)
                l2.weight.copy_(w2_init)
            opt = torch.optim.SGD(list(l1.parameters()) + list(l2.parameters()), lr=0.08)
            last_loss = 0.0
            for _ in range(80):
                opt.zero_grad()
                pred = l2(torch.nn.functional.gelu(l1(x)))
                loss = (pred - y_tgt).pow(2).mean()
                loss.backward()
                opt.step()
                last_loss = float(loss.item())
            dz = 0.5 * (l1.deadzone_fraction() + l2.deadzone_fraction())
            return last_loss, dz

        loss_std, dz_std = run_mlp(0.0)
        loss_teq, dz_teq = run_mlp(0.5)
        self.assertLess(dz_teq, dz_std)
        self.assertLess(loss_teq, loss_std * 0.6)

    def test_dynamic_bias_mode_and_tq158_export_parity(self):
        torch.manual_seed(11)
        layer = tp.TequilaTernaryLinear(20, 12, bias=True, tequila_lambda=0.25, bias_mode=True)
        x = torch.randn(6, 20)
        y_train = layer(x)
        exported = layer.export_tq158()
        y_infer = tp.TequilaTernaryLinear.forward_exported(x, exported, include_dead_bias=True)
        torch.testing.assert_close(y_train, y_infer, rtol=1e-5, atol=1e-5)
        self.assertAlmostEqual(exported["effective_bpw"], 1.60, places=6)

        # Verify deadzone weights receive clean direct gradients in dynamic bias mode
        y_train.sum().backward()
        self.assertIsNotNone(layer.weight.grad)
        self.assertTrue(torch.isfinite(layer.weight.grad).all())

        # Verify include_dead_bias=False drops only the deadzone bias and preserves trained self.bias
        y_no_dead = tp.TequilaTernaryLinear.forward_exported(x, exported, include_dead_bias=False)
        torch.testing.assert_close(y_infer - y_no_dead, exported["b_dead_row"].view(1, -1).expand_as(y_infer), rtol=1e-5, atol=1e-5)

        # Verify matrix-mode (bias_mode=False) export matches forward(x) exactly
        layer_mat = tp.TequilaTernaryLinear(20, 12, bias=True, tequila_lambda=0.25, bias_mode=False)
        y_mat_train = layer_mat(x)
        exp_mat = layer_mat.export_tq158()
        y_mat_infer = tp.TequilaTernaryLinear.forward_exported(x, exp_mat, include_dead_bias=True)
        torch.testing.assert_close(y_mat_train, y_mat_infer, rtol=1e-5, atol=1e-5)

    def test_tequila_dual_svid_linear(self):
        torch.manual_seed(17)
        layer = tp.TequilaDualSVIDLinear(16, 8, rank=4, n_paths=2, tequila_lambda=0.1)
        x = torch.randn(10, 16)
        y_tgt = torch.randn(10, 8)
        opt = torch.optim.Adam(layer.parameters(), lr=0.05)
        l0 = float((layer(x) - y_tgt).pow(2).mean().item())
        for _ in range(30):
            opt.zero_grad()
            loss = (layer(x) - y_tgt).pow(2).mean()
            loss.backward()
            for p in layer.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())
            opt.step()
        l1 = float((layer(x) - y_tgt).pow(2).mean().item())
        self.assertLess(l1, l0)


class TestParetoQ(unittest.TestCase):
    def test_monotonic_mse_1_158_2_3_4bit(self):
        gen = torch.Generator().manual_seed(42)
        w = torch.randn(32, 64, generator=gen)
        modes = [1, 1.58, 2, 3, 4]
        mses = []
        for bits in modes:
            w_hat, codes, scales, zp, mse = tp.paretoq_quantize_tensor(w, bits=bits, asymmetric=False, als_iters=2)
            self.assertEqual(w_hat.shape, w.shape)
            self.assertEqual(codes.shape, w.shape)
            self.assertEqual(scales.shape, (32, 1))
            self.assertEqual(zp.shape, (32, 1))
            mses.append(mse)
        for i in range(len(mses) - 1):
            self.assertGreater(mses[i], mses[i + 1], f"MSE not decreasing: {modes[i]}={mses[i]} vs {modes[i+1]}={mses[i+1]}")

    def test_asymmetric_paretoq_beats_symmetric_on_shifted_weights(self):
        gen = torch.Generator().manual_seed(42)
        w_shift = torch.randn(32, 64, generator=gen) + 1.5
        _, _, _, _, mse_sym2 = tp.paretoq_quantize_tensor(w_shift, bits=2, asymmetric=False, als_iters=2)
        _, _, _, _, mse_a2 = tp.paretoq_quantize_tensor(w_shift, bits=2, asymmetric=True, als_iters=2)
        _, _, _, _, mse_a3 = tp.paretoq_quantize_tensor(w_shift, bits=3, asymmetric=True, als_iters=2)
        _, _, _, _, mse_a4 = tp.paretoq_quantize_tensor(w_shift, bits=4, asymmetric=True, als_iters=2)
        self.assertLess(mse_a2, mse_sym2)
        self.assertGreater(mse_a2, mse_a3)
        self.assertGreater(mse_a3, mse_a4)

    def test_paretoq_linear_forward_and_gradients_all_modes(self):
        torch.manual_seed(5)
        base = nn.Linear(32, 16, bias=False)
        x = torch.randn(8, 32)
        for bits, asym in [(1, False), (1.58, False), (2, False), (2, True), (3, False), (4, False)]:
            mod = tp.ParetoQLinear.from_linear(base, bits=bits, asymmetric=asym, tequila_lambda=0.05)
            y = mod(x)
            self.assertEqual(tuple(y.shape), (8, 16))
            y.pow(2).mean().backward()
            self.assertIsNotNone(mod.weight.grad)
            self.assertIsNotNone(mod.alpha.grad)
            self.assertTrue(torch.isfinite(mod.weight.grad).all())
            self.assertTrue(torch.isfinite(mod.alpha.grad).all())
            self.assertGreater(float(mod.weight.grad.abs().sum().item()), 1e-8)
            self.assertGreater(float(mod.alpha.grad.abs().sum().item()), 1e-8)
            if asym:
                self.assertIsNotNone(mod.zero_point.grad)
                self.assertTrue(torch.isfinite(mod.zero_point.grad).all())


class TestFiniteDifferenceParity(unittest.TestCase):
    def test_tequila_and_paretoq_finite_diff_grad_check(self):
        w0 = torch.tensor(
            [
                [1.20, -0.95, 1.10, 0.12, -0.15, 0.08],
                [-1.05, 1.30, -0.85, -0.11, 0.14, -0.09],
                [0.92, 1.15, -1.25, 0.13, -0.10, 0.12],
                [-1.18, -0.88, 1.02, -0.14, 0.09, -0.11],
            ],
            dtype=torch.float64,
        )
        gen = torch.Generator().manual_seed(99)
        x = torch.randn(5, 6, generator=gen, dtype=torch.float64)
        y_tgt = torch.randn(5, 4, generator=gen, dtype=torch.float64)
        h = 1e-5

        for bias_mode in (False, True):
            mod = tp.TequilaTernaryLinear(6, 4, tequila_lambda=0.25, bias_mode=bias_mode, use_ste=False).double()
            with torch.no_grad():
                mod.weight.copy_(w0)
            loss = (mod(x) - y_tgt).pow(2).mean()
            loss.backward()
            g_auto = mod.weight.grad.detach().clone()

            g_fd = torch.zeros_like(w0)
            for r in range(4):
                for c in range(6):
                    with torch.no_grad():
                        mod.weight.copy_(w0)
                        mod.weight[r, c] += h
                        lp = float((mod(x) - y_tgt).pow(2).mean().item())
                        mod.weight.copy_(w0)
                        mod.weight[r, c] -= h
                        lm = float((mod(x) - y_tgt).pow(2).mean().item())
                    g_fd[r, c] = (lp - lm) / (2.0 * h)
            torch.testing.assert_close(g_auto, g_fd, rtol=1e-4, atol=1e-5)

        # ParetoQ 2-bit learnable scale alpha FD check
        a0 = torch.tensor([[0.72], [0.81], [0.68], [0.77]], dtype=torch.float64)
        pq = tp.ParetoQLinear(6, 4, bits=2, use_ste=False).double()
        with torch.no_grad():
            pq.weight.copy_(w0)
            pq.alpha.copy_(a0)
        loss_pq = (pq(x) - y_tgt).pow(2).mean()
        loss_pq.backward()
        ga_auto = pq.alpha.grad.detach().clone()
        ga_fd = torch.zeros_like(a0)
        for r in range(4):
            with torch.no_grad():
                pq.alpha.copy_(a0)
                pq.alpha[r, 0] += h
                lp = float((pq(x) - y_tgt).pow(2).mean().item())
                pq.alpha.copy_(a0)
                pq.alpha[r, 0] -= h
                lm = float((pq(x) - y_tgt).pow(2).mean().item())
            ga_fd[r, 0] = (lp - lm) / (2.0 * h)
        torch.testing.assert_close(ga_auto, ga_fd, rtol=1e-4, atol=1e-5)


class TestHybridLayerPlan(unittest.TestCase):
    def test_exact_byte_budget_and_sensitive_edge_layers(self):
        L = 16
        sens = [10.0 if (i < 2 or i >= L - 2) else (1.0 + 0.01 * i) for i in range(L)]
        params = [1.0e8] * L
        plan = tp.solve_hybrid_layer_plan(sens, params, target_avg_bpw=2.0)

        self.assertLessEqual(plan["achieved_bytes"], plan["budget_bytes"] + 1e-6)
        self.assertGreaterEqual(plan["achieved_bytes"], plan["budget_bytes"] * 0.95)
        self.assertLessEqual(plan["achieved_avg_bpw"], 2.0 + 1e-6)

        for e in (0, 1, L - 2, L - 1):
            self.assertEqual(plan["tier_names"][e], "q4_k_nvfp4")
        for i in range(2, L - 2):
            self.assertLess(plan["layer_bpw"][i], plan["layer_bpw"][0])

    def test_model_c_total_gb_budget_and_infeasible(self):
        L = 32
        sens = [12.0 if (i < 2 or i >= L - 2) else (1.0 + 0.05 * (i % 5)) for i in range(L)]
        params = [2.5e9 if (i < 2 or i >= L - 2) else 3.0e9 for i in range(L)]
        plan = tp.solve_hybrid_layer_plan(sens, params, target_total_gb=24.0)

        self.assertLessEqual(plan["achieved_gb"], 24.0 + 1e-6)
        self.assertGreaterEqual(plan["achieved_gb"], 23.0)
        for e in (0, 1, L - 2, L - 1):
            self.assertEqual(plan["tier_names"][e], "q4_k_nvfp4")

        # Compare against uniform Tequila-1.58bit distortion (cheaper budget, higher distortion)
        uniform_158_dist = sum(s * 0.1900 for s in sens)
        self.assertLess(plan["total_distortion"], uniform_158_dist)

        with self.assertRaises(ValueError):
            tp.solve_hybrid_layer_plan(sens, params, target_avg_bpw=0.5)

        # Abundant budget assigns every layer to highest-fidelity tier
        full_plan = tp.solve_hybrid_layer_plan(sens, params, target_avg_bpw=5.0)
        self.assertTrue(all(name == "q4_k_nvfp4" for name in full_plan["tier_names"]))


class TestTQ158GGUFExport(unittest.TestCase):
    def test_2d_dense_export_divisible_and_non_divisible_d_in(self):
        torch.manual_seed(101)
        pow3 = (1, 3, 9, 27, 81)
        for d_in in (20, 17):
            d_out = 12
            packed_cols = (d_in + 4) // 5
            layer = tp.TequilaTernaryLinear(
                d_in, d_out, bias=False, tequila_lambda=0.25, bias_mode=True,
            )
            exported = layer.export_tq158()
            base = "blk.0.ffn_up.weight"
            bundle = tp.export_tq158_gguf_tensors(base, exported)

            tensors = bundle["tensors"]
            self.assertIn(f"{base}.tq158.packed", tensors)
            self.assertIn(f"{base}.tq158.scales", tensors)
            self.assertIn(f"{base}.tq158.bias", tensors)
            self.assertEqual(bundle["kv"], {f"tequila.{base}.d_in": d_in})
            self.assertEqual(bundle["d_in"], d_in)
            self.assertEqual(bundle["d_out"], d_out)
            self.assertEqual(bundle["packed_cols"], packed_cols)
            self.assertEqual(bundle["n_expert"], 0)

            packed = tensors[f"{base}.tq158.packed"]
            scales = tensors[f"{base}.tq158.scales"]
            bias = tensors[f"{base}.tq158.bias"]

            self.assertEqual(packed.dtype, np.uint8)
            self.assertEqual(scales.dtype, np.float16)
            self.assertEqual(bias.dtype, np.float32)
            self.assertEqual(packed.shape, (d_out, packed_cols))
            self.assertEqual(scales.shape, (d_out,))
            self.assertEqual(bias.shape, (d_out,))
            # ggml order reverses numpy order: [packed_cols, d_out] and [d_out]
            self.assertEqual(bundle["ggml_shapes"][f"{base}.tq158.packed"], (packed_cols, d_out))
            self.assertEqual(bundle["ggml_shapes"][f"{base}.tq158.scales"], (d_out,))
            self.assertEqual(bundle["ggml_shapes"][f"{base}.tq158.bias"], (d_out,))
            self.assertTrue(np.all(packed <= 242))

            # Exact LSB-first 5-trit encoding parity: byte = sum_{m=0..4} (trit[m] + 1) * 3^m
            trits_np = exported["trits"].cpu().numpy()
            for r in range(d_out):
                for c in range(packed_cols):
                    expected_byte = 0
                    for m in range(5):
                        col = c * 5 + m
                        t = int(trits_np[r, col]) if col < d_in else 0
                        expected_byte += (t + 1) * pow3[m]
                    self.assertEqual(int(packed[r, c]), expected_byte)

            unpacked = tp.unpack_5trits_rows(packed, d_in)
            np.testing.assert_array_equal(unpacked, trits_np)

        # Zero / absent deadzone bias must omit `<base>.tq158.bias`
        layer_no_bias = tp.TequilaTernaryLinear(
            17, 12, bias=False, tequila_lambda=0.0, bias_mode=True,
        )
        b_no_bias = tp.export_tq158_gguf_tensors("blk.1.attn_q.weight", layer_no_bias.export_tq158())
        self.assertNotIn("blk.1.attn_q.weight.tq158.bias", b_no_bias["tensors"])

        # Packed-only dict (no 'trits' key) still repacks row-wise cleanly for d_in % 5 != 0
        raw_exp = layer_no_bias.export_tq158()
        packed_only = {"packed": raw_exp["packed"], "shape": raw_exp["shape"], "scales": raw_exp["scales"]}
        b_po = tp.export_tq158_gguf_tensors("blk.1.attn_q.weight", packed_only)
        np.testing.assert_array_equal(
            b_po["tensors"]["blk.1.attn_q.weight.tq158.packed"],
            b_no_bias["tensors"]["blk.1.attn_q.weight.tq158.packed"],
        )

    def test_3d_moe_expert_stack_packing_and_parity(self):
        torch.manual_seed(202)
        n_expert, d_out, d_in = 4, 10, 17
        packed_cols = (d_in + 4) // 5
        experts = [
            tp.TequilaTernaryLinear(d_in, d_out, bias=False, tequila_lambda=0.2, bias_mode=True)
            for _ in range(n_expert)
        ]
        per_expert_exports = [e.export_tq158() for e in experts]
        w_stack = torch.stack([e.weight.detach() for e in experts], dim=0)
        exp_3d = tp.export_tq158_weights(w_stack, tequila_lambda=0.2, bias_mode=True)

        base = "blk.3.ffn_gate_exps.weight"
        bundle_seq = tp.export_tq158_gguf_tensors(base, per_expert_exports)
        bundle_3d = tp.export_tq158_gguf_tensors(base, exp_3d)

        for bundle in (bundle_seq, bundle_3d):
            self.assertEqual(bundle["n_expert"], n_expert)
            self.assertEqual(bundle["d_out"], d_out)
            self.assertEqual(bundle["d_in"], d_in)
            self.assertEqual(bundle["packed_cols"], packed_cols)
            self.assertEqual(bundle["kv"], {f"tequila.{base}.d_in": d_in})
            # numpy shapes [n_expert, d_out, packed_cols] / [n_expert, d_out]
            self.assertEqual(bundle["tensors"][f"{base}.tq158.packed"].shape, (n_expert, d_out, packed_cols))
            self.assertEqual(bundle["tensors"][f"{base}.tq158.scales"].shape, (n_expert, d_out))
            self.assertEqual(bundle["tensors"][f"{base}.tq158.bias"].shape, (n_expert, d_out))
            # ggml shapes [packed_cols, d_out, n_expert] / [d_out, n_expert]
            self.assertEqual(bundle["ggml_shapes"][f"{base}.tq158.packed"], (packed_cols, d_out, n_expert))
            self.assertEqual(bundle["ggml_shapes"][f"{base}.tq158.scales"], (d_out, n_expert))
            self.assertEqual(bundle["ggml_shapes"][f"{base}.tq158.bias"], (d_out, n_expert))

        np.testing.assert_array_equal(
            bundle_seq["tensors"][f"{base}.tq158.packed"],
            bundle_3d["tensors"][f"{base}.tq158.packed"],
        )
        np.testing.assert_array_equal(
            bundle_seq["tensors"][f"{base}.tq158.scales"],
            bundle_3d["tensors"][f"{base}.tq158.scales"],
        )
        np.testing.assert_allclose(
            bundle_seq["tensors"][f"{base}.tq158.bias"],
            bundle_3d["tensors"][f"{base}.tq158.bias"],
            rtol=1e-5,
            atol=1e-6,
        )

        # Unpack parity & numerical matvec parity for every expert
        unpacked = tp.unpack_5trits_rows(bundle_3d["tensors"][f"{base}.tq158.packed"], d_in)
        scales_f32 = bundle_3d["tensors"][f"{base}.tq158.scales"].astype(np.float32)
        bias_f32 = bundle_3d["tensors"][f"{base}.tq158.bias"]
        x = torch.randn(5, d_in)
        for e_idx, mod in enumerate(experts):
            y_ref = mod(x).detach().numpy()
            w_rec = unpacked[e_idx].astype(np.float32) * scales_f32[e_idx][:, None]
            y_rec = x.numpy() @ w_rec.T + bias_f32[e_idx][None, :]
            np.testing.assert_allclose(y_rec, y_ref, rtol=2e-3, atol=2e-3)

    def test_write_tq158_to_gguf_writer_contract(self):
        class _MockGGUFWriter:
            def __init__(self) -> None:
                self.tensors: dict[str, np.ndarray] = {}
                self.kv_u32: dict[str, int] = {}

            def add_tensor(self, name: str, arr: np.ndarray) -> None:
                self.tensors[name] = arr

            def add_uint32(self, key: str, val: int) -> None:
                self.kv_u32[key] = val

        torch.manual_seed(303)
        layer = tp.TequilaTernaryLinear(13, 8, bias=False, tequila_lambda=0.15, bias_mode=True)
        writer = _MockGGUFWriter()
        base = "blk.2.ffn_down.weight"
        bundle = tp.write_tq158_to_gguf(writer, base, layer)

        self.assertEqual(set(writer.tensors.keys()), {f"{base}.tq158.packed", f"{base}.tq158.scales", f"{base}.tq158.bias"})
        # gguf-py stores packed bytes as I8 with identical bit pattern as uint8 [0..242]
        packed_i8 = writer.tensors[f"{base}.tq158.packed"]
        self.assertEqual(packed_i8.dtype, np.int8)
        self.assertEqual(packed_i8.shape, (8, 3))
        np.testing.assert_array_equal(packed_i8.view(np.uint8), bundle["tensors"][f"{base}.tq158.packed"])
        self.assertEqual(writer.tensors[f"{base}.tq158.scales"].dtype, np.float16)
        self.assertEqual(writer.tensors[f"{base}.tq158.bias"].dtype, np.float32)
        self.assertEqual(writer.kv_u32, {f"tequila.{base}.d_in": 13})


class TestBITCOSPackUnpack(unittest.TestCase):
    def test_bitcos_exact_layout_and_tq158_parity(self):
        rng = np.random.default_rng(2026)
        for d_out, d_in in [(1, 1), (4, 7), (12, 32), (41, 73), (64, 256)]:
            u = rng.random((d_out, d_in))
            trits = np.where(u < 0.52, 0, np.where(u < 0.76, 1, -1)).astype(np.int8)
            if d_out > 2:
                trits[1, :] = 0  # all-zero row edge case

            packed = tp.bitcos_pack(trits)
            unpacked = tp.bitcos_unpack(
                packed["bitmap"], packed["signs"], packed["row_nz_off"], d_in,
            )
            np.testing.assert_array_equal(unpacked, trits)

            # Bit-exact parity against TQ1_58 row packing
            tq_packed = tp.pack_5trits_rows(trits)
            tq_unpacked = tp.unpack_5trits_rows(tq_packed, d_in)
            np.testing.assert_array_equal(unpacked, tq_unpacked)

        # Verify exact LSB-first bit layout against C++ `llama_bitcos_pack_row`
        row = np.array([[1, 0, -1, 0, 0, 1, -1, 0, 1]], dtype=np.int8)  # d_in=9
        p = tp.bitcos_pack(row)
        # Nonzero positions: 0 (+1), 2 (-1), 5 (+1), 6 (-1), 8 (+1)
        # bitmap byte 0: bits 0, 2, 5, 6 = 0b01100101 = 0x65; byte 1: bit 0 = 0x01
        self.assertEqual(p["bitmap"].tolist(), [[0x65, 0x01]])
        # signs bits (LSB-first): [1, 0, 1, 0, 1] = 0b00010101 = 0x15
        self.assertEqual(p["signs"].tolist(), [0x15])
        self.assertEqual(p["row_nz_off"].tolist(), [0, 5])

    def test_bitcos_sub_152_bpw_at_52_percent_zeros(self):
        rng = np.random.default_rng(777)
        d_out, d_in = 128, 2048
        u = rng.random((d_out, d_in))
        trits = np.where(u < 0.52, 0, np.where(u < 0.76, 1, -1)).astype(np.int8)

        packed = tp.bitcos_pack(trits)
        self.assertAlmostEqual(packed["zero_frac"], 0.52, delta=0.01)
        self.assertLess(packed["payload_bpw"], 1.50)
        self.assertLess(packed["effective_bpw"], 1.52)
        self.assertAlmostEqual(
            tp.bitcos_effective_bpw(
                packed["bitmap"], packed["signs"], packed["row_nz_off"], d_in, include_offsets=True,
            ),
            packed["effective_bpw"],
            places=12,
        )
        np.testing.assert_array_equal(
            tp.bitcos_unpack(packed["bitmap"], packed["signs"], packed["row_nz_off"], d_in),
            trits,
        )

    def test_bitcos_pack_unpack_stack_2d_and_3d_bit_exact(self):
        rng = np.random.default_rng(2027)
        for shape in [(1, 1), (7, 13), (32, 65), (4, 8, 17), (8, 16, 128), (3, 5, 9)]:
            u = rng.random(shape)
            trits = np.where(u < 0.52, 0, np.where(u < 0.76, 1, -1)).astype(np.int8)
            if len(shape) == 3:
                trits[1, 0, :] = 0  # all-zero row inside 3D stack
            packed = tp.bitcos_pack_stack(trits)
            d_in = shape[-1]
            bm_row_bytes = (d_in + 7) // 8
            self.assertEqual(packed["bitmap"].dtype, np.uint8)
            self.assertEqual(packed["signs"].dtype, np.uint8)
            self.assertEqual(packed["row_nz_off"].dtype, np.int32)
            self.assertEqual(packed["bitmap"].shape, shape[:-1] + (bm_row_bytes,))
            total_rows = int(np.prod(shape[:-1]))
            self.assertEqual(packed["row_nz_off"].shape, (total_rows + 1,))
            self.assertEqual(int(packed["row_nz_off"][0]), 0)
            self.assertEqual(int(packed["row_nz_off"][-1]), packed["total_nz"])
            self.assertTrue(np.all(np.diff(packed["row_nz_off"]) >= 0))
            self.assertEqual(packed["signs"].shape, (max(1, (packed["total_nz"] + 7) // 8),))

            unpacked = tp.bitcos_unpack_stack(
                packed["bitmap"], packed["signs"], packed["row_nz_off"], d_in,
            )
            self.assertEqual(unpacked.shape, shape)
            np.testing.assert_array_equal(unpacked, trits)

            # Verify int8 byte views (as returned by GGUFReader) unpack identically
            unpacked_i8 = tp.bitcos_unpack_stack(
                packed["bitmap"].view(np.int8),
                packed["signs"].view(np.int8),
                packed["row_nz_off"],
                d_in,
            )
            np.testing.assert_array_equal(unpacked_i8, trits)

        # All-zero 3D stack must still have non-empty 1-byte signs tensor for GGML
        zeros_3d = np.zeros((2, 4, 15), dtype=np.int8)
        pz = tp.bitcos_pack_stack(zeros_3d)
        self.assertEqual(pz["total_nz"], 0)
        self.assertEqual(pz["signs"].shape, (1,))
        self.assertEqual(pz["row_nz_off"].tolist(), [0] * 9)
        np.testing.assert_array_equal(
            tp.bitcos_unpack_stack(pz["bitmap"], pz["signs"], pz["row_nz_off"], 15),
            zeros_3d,
        )

    def test_bitcos_stack_3d_sub_150_bpw_at_52_percent_zeros(self):
        rng = np.random.default_rng(909)
        trits_3d = rng.random((8, 64, 512))
        trits_3d = np.where(trits_3d < 0.52, 0, np.where(trits_3d < 0.76, 1, -1)).astype(np.int8)
        packed = tp.bitcos_pack_stack(trits_3d)
        self.assertAlmostEqual(packed["zero_frac"], 0.52, delta=0.01)
        self.assertLess(packed["payload_bpw"], 1.50)
        self.assertLess(packed["effective_bpw"], 1.55)
        np.testing.assert_array_equal(
            tp.bitcos_unpack_stack(packed["bitmap"], packed["signs"], packed["row_nz_off"], 512),
            trits_3d,
        )

    def test_fold_tequila_and_kbvq_bias(self):
        self.assertIsNone(tp.fold_tequila_and_kbvq_bias(None, None))
        a = np.array([[0.25, -0.5], [1.0, 0.125]], dtype=np.float32)
        b = torch.tensor([[0.75, 0.25], [-0.5, 0.375]], dtype=torch.float16)

        only_a = tp.fold_tequila_and_kbvq_bias(a, None)
        self.assertEqual(only_a.dtype, np.float32)
        np.testing.assert_allclose(only_a, a)

        only_b = tp.fold_tequila_and_kbvq_bias(None, b)
        self.assertEqual(only_b.dtype, np.float32)
        np.testing.assert_allclose(only_b, b.float().numpy())

        folded = tp.fold_tequila_and_kbvq_bias(a, b)
        self.assertEqual(folded.dtype, np.float32)
        np.testing.assert_allclose(folded, a + b.float().numpy(), rtol=1e-6, atol=1e-6)

        with self.assertRaises(ValueError):
            tp.fold_tequila_and_kbvq_bias(np.zeros((2, 3)), np.zeros((2, 4)))

    def test_bitcos_gguf_roundtrip_2d_and_3d(self):
        import tempfile
        gguf_py = str(Path(__file__).resolve().parents[2] / "gguf-py")
        if gguf_py not in sys.path:
            sys.path.insert(0, gguf_py)
        import gguf

        rng = np.random.default_rng(4242)
        # 2D dense weight + 3D MoE expert stack
        w2 = rng.standard_normal((12, 37)).astype(np.float32)
        s2 = (np.mean(np.abs(w2), axis=-1) + 1e-6).astype(np.float16)
        t2 = ((w2 > 0.5 * s2[:, None]).astype(np.int8) - ((-w2) > 0.5 * s2[:, None]).astype(np.int8))
        b2_tq = rng.standard_normal((12,)).astype(np.float32) * 0.1
        b2_kb = rng.standard_normal((12,)).astype(np.float32) * 0.05

        n_exp, d_out, d_in = 4, 10, 53
        w3 = rng.standard_normal((n_exp, d_out, d_in)).astype(np.float32)
        s3 = (np.mean(np.abs(w3), axis=-1) + 1e-6).astype(np.float16)
        t3 = ((w3 > 0.5 * s3[:, :, None]).astype(np.int8) - ((-w3) > 0.5 * s3[:, :, None]).astype(np.int8))
        b3_tq = rng.standard_normal((n_exp, d_out)).astype(np.float32) * 0.1
        b3_kb = rng.standard_normal((n_exp, d_out)).astype(np.float32) * 0.05

        base2 = "blk.0.attn_q.weight"
        base3 = "blk.0.ffn_down_exps.weight"
        bundle2 = tp.export_bitcos_tensors(t2, s2, base2, bias=b2_tq, kbvq_bias=b2_kb)
        bundle3 = tp.export_bitcos_tensors(t3, s3, base3, bias=b3_tq, kbvq_bias=b3_kb)

        with tempfile.TemporaryDirectory() as td:
            gguf_path = Path(td) / "bitcos_roundtrip.gguf"
            writer = gguf.GGUFWriter(str(gguf_path), "qwen4exp")
            tp.write_bitcos_to_gguf_writer(writer, bundle2["tensors"], bundle2["d_in_map"])
            tp.write_bitcos_to_gguf_writer(writer, bundle3["tensors"], bundle3["d_in_map"])
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()

            reader = gguf.GGUFReader(str(gguf_path))
            tmap = {t.name: t for t in reader.tensors}

            self.assertTrue(bool(reader.get_field("bitcos.enabled").contents()))
            self.assertEqual(int(reader.get_field(f"bitcos.d_in.{base2}").contents()), 37)
            self.assertEqual(int(reader.get_field(f"tequila.d_in.{base2}").contents()), 37)
            self.assertEqual(int(reader.get_field(f"bitcos.d_in.{base3}").contents()), d_in)
            self.assertEqual(int(reader.get_field(f"tequila.d_in.{base3}").contents()), d_in)

            # Verify 2D GGUF shapes, types, folded bias, and bit-exact unpack
            self.assertEqual(tmap[f"{base2}.bitcos.bitmap"].tensor_type, gguf.GGMLQuantizationType.I8)
            self.assertEqual(tuple(int(x) for x in tmap[f"{base2}.bitcos.bitmap"].shape), ((37 + 7) // 8, 12))
            self.assertEqual(tmap[f"{base2}.bitcos.signs"].tensor_type, gguf.GGMLQuantizationType.I8)
            self.assertEqual(tmap[f"{base2}.bitcos.row_nz_off"].tensor_type, gguf.GGMLQuantizationType.I32)
            self.assertEqual(tuple(int(x) for x in tmap[f"{base2}.bitcos.row_nz_off"].shape), (13,))
            self.assertEqual(tmap[f"{base2}.bitcos.scales"].tensor_type, gguf.GGMLQuantizationType.F16)
            self.assertEqual(tmap[f"{base2}.bitcos.bias"].tensor_type, gguf.GGMLQuantizationType.F32)

            bm2_rt = np.asarray(tmap[f"{base2}.bitcos.bitmap"].data).reshape(12, (37 + 7) // 8)
            sg2_rt = np.asarray(tmap[f"{base2}.bitcos.signs"].data).reshape(-1)
            off2_rt = np.asarray(tmap[f"{base2}.bitcos.row_nz_off"].data).reshape(-1)
            np.testing.assert_array_equal(tp.bitcos_unpack_stack(bm2_rt, sg2_rt, off2_rt, 37), t2)
            np.testing.assert_allclose(
                np.asarray(tmap[f"{base2}.bitcos.bias"].data, dtype=np.float32),
                b2_tq + b2_kb,
                rtol=1e-6,
                atol=1e-6,
            )

            # Verify 3D MoE GGUF shapes, types, folded bias, and bit-exact unpack
            bm_cols3 = (d_in + 7) // 8
            self.assertEqual(tuple(int(x) for x in tmap[f"{base3}.bitcos.bitmap"].shape), (bm_cols3, d_out, n_exp))
            self.assertEqual(tuple(int(x) for x in tmap[f"{base3}.bitcos.row_nz_off"].shape), (n_exp * d_out + 1,))
            self.assertEqual(tuple(int(x) for x in tmap[f"{base3}.bitcos.scales"].shape), (d_out, n_exp))
            self.assertEqual(tuple(int(x) for x in tmap[f"{base3}.bitcos.bias"].shape), (d_out, n_exp))

            bm3_rt = np.asarray(tmap[f"{base3}.bitcos.bitmap"].data).reshape(n_exp, d_out, bm_cols3)
            sg3_rt = np.asarray(tmap[f"{base3}.bitcos.signs"].data).reshape(-1)
            off3_rt = np.asarray(tmap[f"{base3}.bitcos.row_nz_off"].data).reshape(-1)
            np.testing.assert_array_equal(tp.bitcos_unpack_stack(bm3_rt, sg3_rt, off3_rt, d_in), t3)
            np.testing.assert_allclose(
                np.asarray(tmap[f"{base3}.bitcos.bias"].data, dtype=np.float32).reshape(n_exp, d_out),
                b3_tq + b3_kb,
                rtol=1e-6,
                atol=1e-6,
            )

    def test_plan_hybrid_layers_with_bitcos_beats_tq158_only(self):
        L = 24
        sens = [10.0 if (i < 2 or i >= L - 2) else (1.0 + 0.02 * i) for i in range(L)]
        params = [1.0e8] * L
        plan_bitcos = tp.plan_hybrid_layers(sens, params, target_avg_bpw=2.0, include_bitcos=True)
        plan_tq = tp.plan_hybrid_layers(sens, params, target_avg_bpw=2.0, include_bitcos=False)
        self.assertIsInstance(plan_bitcos, tp.HybridLayerPlan)
        self.assertIn("bitcos_1.48bit", plan_bitcos.tier_names)
        self.assertLessEqual(plan_bitcos.total_distortion, plan_tq.total_distortion)
        self.assertLessEqual(plan_bitcos.achieved_bytes, plan_bitcos.budget_bytes + 1e-6)


if __name__ == "__main__":
    unittest.main()
