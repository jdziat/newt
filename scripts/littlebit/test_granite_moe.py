#!/usr/bin/env python3
"""Tests for LittleBit on Granite MoE expert stacks (scripts/littlebit/granite_moe.py).

Run: python3 scripts/littlebit/test_granite_moe.py

1. Budget: the per-expert rank of the real Granite 3.1 1B-A400M expert shape, exact bit counts, and the shared-input comparison.
2. factorize_experts: every expert of a stack equals littlebit.factorize of that expert alone (bit-exact), so no expert borrows
   another's factors; experts are really different; the residual path is per expert too.
3. GGUF writer + converter: tensor names, ggml shapes (trailing expert dimension), dtypes, bit layout read back with an
   independent unpacker, metadata, the router and norms copied unchanged, the dense reconstruction written by --dense-out.
"""
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import granite_moe as gm  # noqa: E402
import littlebit as lb  # noqa: E402
import make_moe_fixture as fx  # noqa: E402


def _unpack(packed, r):
    """Independent bit reader (not littlebit.unpack_signs): bit k of byte j = rank 8j+k, 1 = +1."""
    out = np.empty((packed.shape[0], r), dtype=np.int8)
    for j in range(r):
        out[:, j] = np.where((packed[:, j // 8] >> (j % 8)) & 1, 1, -1)
    return out


class TestBudget(unittest.TestCase):
    def test_real_granite_expert_shape(self):
        # granite-3.1-1b-a400m: hidden 1024, expert ffn 512, 32 experts. gate/up are 512x1024, down is 1024x512.
        b = gm.budget(512, 1024, 32, 1.0)
        self.assertEqual(b["per_expert"]["rank"], 153)
        # exact: 2 * (r (d_out + d_in) + 16 (d_out + d_in) + 16 r) per expert
        self.assertEqual(b["per_expert"]["bits"], 32 * 2 * (153 * 1536 + 16 * 1536 + 16 * 153))
        self.assertLessEqual(b["per_expert"]["bpw"], 1.0)
        self.assertGreater(b["per_expert"]["bpw"], 0.99)        # the floor of the rank costs under 1 %
        self.assertEqual(gm.budget(1024, 512, 32, 1.0)["per_expert"]["rank"], 153)  # down: transposed, same count

    def test_shared_input_design_has_a_larger_rank_at_equal_bits(self):
        b = gm.budget(512, 1024, 32, 1.0)
        self.assertLessEqual(b["shared_in"]["bpw"], 1.0)
        self.assertGreater(b["shared_in"]["rank"], 2 * b["per_expert"]["rank"])

    def test_rank_floor_never_exceeds_the_budget(self):
        for bpw in (0.5, 1.0, 1.5, 2.0):
            for d_out, d_in in ((512, 1024), (1024, 512), (64, 48)):
                r = gm.expert_rank(bpw, d_out, d_in)
                self.assertLessEqual(lb.total_bits(r, d_out, d_in), bpw * d_out * d_in + 1e-9 if r > 1 else 1e30)


class TestFactorizeExperts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.w = (rng.standard_normal((5, 14, 20)) / 4).astype(np.float32)
        self.r = 4

    def test_each_expert_equals_its_own_factorization(self):
        f = gm.factorize_experts(self.w, self.r, residual=True, latent=True, workers=1)
        for e in range(5):
            ref = lb.factorize(self.w[e], self.r, residual=True, latent=True)
            for k in ("u_sign", "v_sign", "h", "g", "l", "u_lat", "v_lat"):
                np.testing.assert_array_equal(f[k][e], ref[k], err_msg=f"expert {e} {k}")
                np.testing.assert_array_equal(f["res"][k][e], ref["res"][k], err_msg=f"expert {e} res {k}")

    def test_threads_do_not_change_the_result(self):
        a = gm.factorize_experts(self.w, self.r, workers=1)
        b = gm.factorize_experts(self.w, self.r, workers=4)
        for k in a:
            if k != "res":
                np.testing.assert_array_equal(a[k], b[k])

    def test_experts_differ(self):
        f = gm.factorize_experts(self.w, self.r)
        self.assertGreater((f["u_sign"][0] != f["u_sign"][1]).mean(), 0.2)  # a vacuous stack would repeat one expert
        self.assertGreater(np.abs(f["h"][0] - f["h"][1]).max(), 1e-4)

    def test_stack_reconstruction_matches_per_expert_dense(self):
        f = gm.factorize_experts(self.w, self.r)
        recon = gm.dense_from_stack(f)
        for e in range(5):
            np.testing.assert_array_equal(recon[e], lb.dense_from_factors(gm.expert_slice(f, e)))
        # and it approximates the weights (rank 4 of 14x20 with a residual path): error well below 1
        err = np.linalg.norm(recon - self.w) / np.linalg.norm(self.w)
        self.assertLess(err, 0.9)
        self.assertGreater(err, 0.0)

    def test_rejects_a_2d_matrix(self):
        with self.assertRaises(ValueError):
            gm.factorize_experts(self.w[0], self.r)


class TestConvert(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = cls.tmp.name
        cls.src = os.path.join(d, "src.gguf")
        fx.write_dense(cls.src)
        cls.out = os.path.join(d, "lb.gguf")
        cls.dense = os.path.join(d, "dense.gguf")
        cls.stats = gm.convert(cls.src, cls.out, 2.0, dense_out=cls.dense, log=lambda *_: None)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _tensors(self, path):
        import gguf

        r = gguf.GGUFReader(path)
        return r, {t.name: t for t in r.tensors}

    def test_names_shapes_and_types(self):
        r, t = self._tensors(self.out)
        for il in range(fx.N_LAYER):
            for kind, d_out, d_in in (("gate", fx.N_FF, fx.N_EMBD), ("up", fx.N_FF, fx.N_EMBD), ("down", fx.N_EMBD, fx.N_FF)):
                name = f"blk.{il}.ffn_{kind}_exps.weight"
                self.assertNotIn(name, t, "the dense stack must be gone")
                rank = int(t[name + ".lb.l"].shape[0])
                rb = (rank + 7) // 8
                self.assertEqual(rank, gm.expert_rank(2.0, d_out, d_in))
                # ggml order: fastest first, expert dimension last
                self.assertEqual([int(x) for x in t[name + ".lb.u_sign"].shape], [rb, d_out, fx.N_EXPERT])
                self.assertEqual([int(x) for x in t[name + ".lb.v_sign"].shape], [rb, d_in, fx.N_EXPERT])
                self.assertEqual([int(x) for x in t[name + ".lb.h"].shape], [d_out, fx.N_EXPERT])
                self.assertEqual([int(x) for x in t[name + ".lb.g"].shape], [d_in, fx.N_EXPERT])
                self.assertEqual([int(x) for x in t[name + ".lb.l"].shape], [rank, fx.N_EXPERT])
                self.assertEqual(t[name + ".lb.u_sign"].tensor_type.name, "I8")
                self.assertEqual(t[name + ".lb.h"].tensor_type.name, "F16")
                self.assertIn(name + ".lb_res.l", t)
        self.assertIn("blk.0.attn_q.weight.lb.u_sign", t)
        self.assertEqual(self.stats["n_stacks"], 3 * fx.N_LAYER)

    def test_bits_are_the_factors_of_each_expert(self):
        # re-factorize the source with the same procedure and compare the packed bits through an independent unpacker
        import gguf

        _, src = self._tensors(self.src)
        _, t = self._tensors(self.out)
        name = "blk.1.ffn_up_exps.weight"
        w = np.asarray(src[name].data, dtype=np.float32)
        f = gm.factorize_experts(w, gm.expert_rank(2.0, fx.N_FF, fx.N_EMBD), workers=1)
        rank = f["l"].shape[1]
        u = np.asarray(t[name + ".lb.u_sign"].data).view(np.uint8)       # [E, d_out, rb]
        v = np.asarray(t[name + ".lb.v_sign"].data).view(np.uint8)
        for e in range(fx.N_EXPERT):
            np.testing.assert_array_equal(_unpack(u[e], rank), f["u_sign"][e], err_msg=f"expert {e} U")
            np.testing.assert_array_equal(_unpack(v[e], rank), f["v_sign"][e], err_msg=f"expert {e} V")
        np.testing.assert_array_equal(np.asarray(t[name + ".lb.h"].data, dtype=np.float32), f["h"])
        del gguf

    def test_metadata_router_and_norms(self):
        import gguf

        r, t = self._tensors(self.out)
        _, src = self._tensors(self.src)
        self.assertEqual(r.get_field("littlebit.blk.0.ffn_gate_exps.weight.n_expert").contents(), fx.N_EXPERT)
        self.assertEqual(r.get_field("littlebit.blk.0.ffn_gate_exps.weight.residual").contents(), True)
        self.assertEqual(r.get_field("general.architecture").contents(), "granitemoe")
        self.assertAlmostEqual(r.get_field("granitemoe.embedding_scale").contents(), 2.0, places=5)  # mup keys carried over
        self.assertAlmostEqual(r.get_field("granitemoe.logit_scale").contents(), 3.0, places=5)
        for n in ("blk.0.ffn_gate_inp.weight", "blk.1.ffn_norm.weight", "token_embd.weight", "output_norm.weight"):
            np.testing.assert_array_equal(np.asarray(t[n].data), np.asarray(src[n].data), err_msg=n)
        del gguf

    def test_dense_out_is_the_per_expert_reconstruction(self):
        _, t = self._tensors(self.out)
        _, d = self._tensors(self.dense)
        name = "blk.0.ffn_down_exps.weight"
        self.assertEqual([int(x) for x in d[name].shape], [fx.N_FF, fx.N_EMBD, fx.N_EXPERT])
        # independent reconstruction from the stored bits and F16 scales (float64)
        rank = int(t[name + ".lb.l"].shape[0])
        recon = np.zeros((fx.N_EXPERT, fx.N_EMBD, fx.N_FF))
        for pre in ("lb", "lb_res"):
            u = np.asarray(t[f"{name}.{pre}.u_sign"].data).view(np.uint8)
            v = np.asarray(t[f"{name}.{pre}.v_sign"].data).view(np.uint8)
            h, g, l = (np.asarray(t[f"{name}.{pre}.{k}"].data, dtype=np.float64) for k in "hgl")
            r_ = int(t[f"{name}.{pre}.l"].shape[0])
            for e in range(fx.N_EXPERT):
                U, V = _unpack(u[e], r_).astype(np.float64), _unpack(v[e], r_).astype(np.float64)
                recon[e] += (h[e][:, None] * U * l[e][None, :]) @ (V * g[e][:, None]).T
        got = np.asarray(d[name].data, dtype=np.float64)
        np.testing.assert_allclose(got, recon, rtol=1e-5, atol=1e-6)
        self.assertGreater(rank, 0)

    def test_size_is_the_stored_layout(self):
        # exact bytes of the stored tensors: signs are padded to whole bytes per row, scales are F16
        _, t = self._tensors(self.out)
        name = "blk.0.ffn_up_exps.weight"
        total = sum(int(t[f"{name}.{p}.{k}"].n_bytes) for p in ("lb", "lb_res") for k in ("u_sign", "v_sign", "h", "g", "l"))
        rank = int(t[name + ".lb.l"].shape[0])
        rb = (rank + 7) // 8
        expect = 2 * fx.N_EXPERT * (rb * (fx.N_FF + fx.N_EMBD) + 2 * (fx.N_FF + fx.N_EMBD + rank))
        self.assertEqual(total, expect)
        # and it is what the bit budget says up to the byte padding of the rank (here rank % 8 != 0 on purpose)
        budget_bytes = fx.N_EXPERT * lb.total_bits(rank, fx.N_FF, fx.N_EMBD, True) / 8
        self.assertLess(total / budget_bytes, 1.0 + 8.0 / rank)
        self.assertLessEqual(budget_bytes, fx.N_EXPERT * fx.N_FF * fx.N_EMBD * 2.0 / 8)   # within the 2 bpw budget


if __name__ == "__main__":
    unittest.main()
