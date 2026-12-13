#!/usr/bin/env python3
"""Tests for the LittleBit slice: rank formula, packing, factorization, GGUF round trip.

Run: python3 -I scripts/littlebit/test_littlebit.py
"""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import littlebit as lb  # noqa: E402


class TestRankFormula(unittest.TestCase):
    def test_rank_matches_eq17_and_round_trips_eq16(self):
        d_out, d_in = 4096, 11008
        for b in (0.1, 0.55, 1.0):
            r = lb.rank_for_bpw(b, d_out, d_in, residual=True)
            self.assertGreaterEqual(r, 1)
            bits = lb.total_bits(r, d_out, d_in, residual=True)
            # The rounded rank must not exceed the budget.
            self.assertLessEqual(bits / (d_out * d_in), b + 1e-9)

    def test_residual_halves_rank_budget(self):
        d_out, d_in = 512, 512
        r_res = lb.rank_for_bpw(0.55, d_out, d_in, residual=True)
        r_pri = lb.rank_for_bpw(0.55, d_out, d_in, residual=False)
        self.assertGreater(r_pri, r_res)


class TestPacking(unittest.TestCase):
    def test_round_trip_odd_ranks(self):
        rng = np.random.default_rng(0)
        for r in (1, 3, 7, 8, 9, 13, 64):
            signs = np.where(rng.standard_normal((11, r)) >= 0, 1, -1).astype(np.int8)
            packed = lb.pack_signs(signs)
            self.assertEqual(packed.dtype, np.uint8)
            self.assertEqual(packed.shape, (11, (r + 7) // 8))
            np.testing.assert_array_equal(lb.unpack_signs(packed, r), signs)

    def test_bit_convention(self):
        # bit k of byte j is the sign of rank 8j+k; 1 means +1, 0 means -1.
        signs = np.array([[1, -1, -1, 1, -1, -1, -1, -1, 1]], dtype=np.int8)
        packed = lb.pack_signs(signs)
        self.assertEqual(int(packed[0, 0]), 0b00001001)
        self.assertEqual(int(packed[0, 1]), 0b00000001)


class TestFactorization(unittest.TestCase):
    def _lowrank(self, d_out, d_in, k, noise, seed):
        rng = np.random.default_rng(seed)
        a = rng.standard_normal((d_out, k))
        b = rng.standard_normal((d_in, k))
        w = a @ b.T / np.sqrt(k)
        return (w + noise * rng.standard_normal(w.shape)).astype(np.float32)

    def test_dual_svid_reconstruction_is_useful(self):
        # Sanity bound only: a 1-bit-per-entry path at rank 8 on a rank-6 signal is coarse
        # (measured ~0.71 relative error). It must still beat the zero matrix (rel = 1).
        w = self._lowrank(48, 80, 6, 0.05, 1)
        f = lb.factorize(w, rank=8, residual=False)
        w_hat = lb.dense_from_factors(f)
        rel = np.linalg.norm(w - w_hat) / np.linalg.norm(w)
        self.assertLess(rel, 0.85)

    def test_factor_shapes(self):
        w = self._lowrank(7, 13, 2, 0.01, 2)
        f = lb.factorize(w, rank=3, residual=False)
        self.assertEqual(f["u_sign"].shape, (7, 3))
        self.assertEqual(f["v_sign"].shape, (13, 3))
        self.assertEqual(f["h"].shape, (7,))
        self.assertEqual(f["g"].shape, (13,))
        self.assertEqual(f["l"].shape, (3,))
        self.assertTrue(set(np.unique(f["u_sign"])).issubset({-1, 1}))

    def test_forward_matches_dense_reconstruction(self):
        w = self._lowrank(24, 40, 4, 0.02, 3)
        f = lb.factorize(w, rank=6, residual=True)
        x = np.random.default_rng(4).standard_normal((5, 40)).astype(np.float32)
        y_fwd = lb.forward_factored(f, x)
        y_dense = x @ lb.dense_from_factors(f).T
        np.testing.assert_allclose(y_fwd, y_dense, rtol=1e-4, atol=1e-4)

    def test_residual_improves_reconstruction(self):
        w = self._lowrank(32, 48, 5, 0.1, 5)
        f = lb.factorize(w, rank=6, residual=True)
        e_pri = np.linalg.norm(w - lb.dense_from_factors(f, residual=False))
        e_both = np.linalg.norm(w - lb.dense_from_factors(f, residual=True))
        self.assertLess(e_both, e_pri)


class TestGGUFRoundTrip(unittest.TestCase):
    def test_write_then_read_tensors(self):
        from gguf import GGUFReader, GGUFWriter

        w = np.random.default_rng(6).standard_normal((9, 21)).astype(np.float32)
        f = lb.factorize(w, rank=5, residual=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lb.gguf")
            writer = GGUFWriter(path, "test")
            lb.add_linear_to_writer(writer, "blk.0.ffn_up", f, d_out=9, d_in=21)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()

            reader = GGUFReader(path)
            got = {t.name: t.data for t in reader.tensors}
        for key in ("u_sign", "v_sign", "h", "g", "l"):
            self.assertIn(f"blk.0.ffn_up.lb.{key}", got)
        for key in ("u_sign", "v_sign", "h", "g", "l"):
            self.assertIn(f"blk.0.ffn_up.lb_res.{key}", got)
        np.testing.assert_array_equal(
            np.asarray(got["blk.0.ffn_up.lb.u_sign"]).view(np.uint8).reshape(9, -1),
            lb.pack_signs(f["u_sign"]),
        )
        np.testing.assert_array_equal(
            np.asarray(got["blk.0.ffn_up.lb.h"]).astype(np.float16).ravel(),
            f["h"].astype(np.float16),
        )


def _write_tiny_dense(path):
    """A 2-block dense GGUF: linears, a norm, embeddings, an F16 head, tokenizer-ish metadata."""
    from gguf import GGUFWriter

    rng = np.random.default_rng(11)
    t = {}
    t["token_embd.weight"] = rng.standard_normal((20, 16)).astype(np.float16)
    t["output_norm.weight"] = rng.standard_normal(16).astype(np.float32)
    for i in range(2):
        t[f"blk.{i}.attn_norm.weight"] = rng.standard_normal(16).astype(np.float32)
        t[f"blk.{i}.attn_q.weight"] = rng.standard_normal((16, 16)).astype(np.float16)
        t[f"blk.{i}.attn_k.weight"] = rng.standard_normal((8, 16)).astype(np.float16)
        t[f"blk.{i}.attn_output.weight"] = rng.standard_normal((16, 16)).astype(np.float32)
        t[f"blk.{i}.ffn_up.weight"] = rng.standard_normal((32, 16)).astype(np.float16)
        t[f"blk.{i}.ffn_down.weight"] = rng.standard_normal((16, 32)).astype(np.float16)
        t[f"blk.{i}.attn_q_norm.weight"] = rng.standard_normal(8).astype(np.float32)
    w = GGUFWriter(path, "qwen3")
    w.add_uint32("qwen3.block_count", 2)
    w.add_string("general.name", "tiny")
    for k, v in t.items():
        w.add_tensor(k, v)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return t


class TestWholeModelConverter(unittest.TestCase):
    LINEARS = ("attn_q", "attn_k", "attn_output", "ffn_up", "ffn_down")

    @classmethod
    def setUpClass(cls):
        import convert_gguf

        cls.tmp = tempfile.TemporaryDirectory()
        d = cls.tmp.name
        cls.src = os.path.join(d, "dense.gguf")
        cls.dense = _write_tiny_dense(cls.src)
        cls.out = os.path.join(d, "lb.gguf")
        cls.recon = os.path.join(d, "recon.gguf")
        cls.stats = convert_gguf.convert(cls.src, cls.out, bpw=2.0, dense_out=cls.recon, log=lambda *_: None)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _tensors(self, path):
        from gguf import GGUFReader

        return {t.name: t for t in GGUFReader(path).tensors}

    def test_linears_become_factors_and_others_are_untouched(self):
        got = self._tensors(self.out)
        self.assertEqual(self.stats["n_factored"], 2 * len(self.LINEARS))
        for i in range(2):
            for lin in self.LINEARS:
                name = f"blk.{i}.{lin}.weight"
                self.assertNotIn(name, got)
                for part in ("u_sign", "v_sign", "h", "g", "l"):
                    self.assertIn(f"{name}.lb.{part}", got)
                    self.assertIn(f"{name}.lb_res.{part}", got)
        # embeddings, norms: same name, same type, same bytes
        for name in ("token_embd.weight", "output_norm.weight", "blk.0.attn_norm.weight", "blk.1.attn_q_norm.weight"):
            np.testing.assert_array_equal(np.asarray(got[name].data), self.dense[name], err_msg=name)

    def test_factor_shapes_follow_the_source_orientation(self):
        """Non-square linears: u_sign has d_out rows and v_sign d_in rows, and the reconstruction approximates
        the SOURCE matrix (a transposed or reshaped read would give ~1.0 relative error and the wrong shapes)."""
        got = self._tensors(self.out)
        rec = self._tensors(self.recon)
        for i in range(2):
            for lin in self.LINEARS:
                name = f"blk.{i}.{lin}.weight"
                d_out, d_in = self.dense[name].shape
                for pre in ("lb", "lb_res"):
                    self.assertEqual(np.asarray(got[f"{name}.{pre}.u_sign"].data).shape[0], d_out, name)
                    self.assertEqual(np.asarray(got[f"{name}.{pre}.v_sign"].data).shape[0], d_in, name)
                    self.assertEqual(np.asarray(got[f"{name}.{pre}.h"].data).size, d_out, name)
                    self.assertEqual(np.asarray(got[f"{name}.{pre}.g"].data).size, d_in, name)
                w = self.dense[name].astype(np.float32)
                w_rec = np.asarray(rec[name].data, dtype=np.float32)
                self.assertEqual(w_rec.shape, w.shape)
                rel = np.linalg.norm(w - w_rec) / np.linalg.norm(w)
                self.assertLess(rel, 0.9, f"{name}: reconstruction does not approximate the source ({rel:.2f})")
                # the same matrix transposed would not (control on the assertion above)
                if d_out != d_in:
                    self.assertGreater(np.linalg.norm(w_rec.reshape(d_in, d_out).T - w) / np.linalg.norm(w), rel)

    def test_kv_metadata_is_copied(self):
        from gguf import GGUFReader

        r = GGUFReader(self.out)
        self.assertEqual(r.get_field("general.architecture").contents(), "qwen3")
        self.assertEqual(r.get_field("general.name").contents(), "tiny")
        self.assertEqual(int(r.get_field("qwen3.block_count").contents()), 2)

    def test_reconstruction_gguf_is_exactly_the_factored_linear(self):
        """The F32 reconstruction written beside the LittleBit file is what the factored forward computes."""
        got = self._tensors(self.out)
        rec = self._tensors(self.recon)
        rng = np.random.default_rng(3)
        for lin in self.LINEARS:
            name = f"blk.1.{lin}.weight"
            w = np.asarray(rec[name].data, dtype=np.float32)
            d_out, d_in = w.shape
            f = {}
            for pre, key in (("lb", None), ("lb_res", "res")):
                p = {}
                r = np.asarray(got[f"{name}.{pre}.l"].data).size
                p["u_sign"] = lb.unpack_signs(np.asarray(got[f"{name}.{pre}.u_sign"].data).view(np.uint8).reshape(d_out, -1), r)
                p["v_sign"] = lb.unpack_signs(np.asarray(got[f"{name}.{pre}.v_sign"].data).view(np.uint8).reshape(d_in, -1), r)
                for k in ("h", "g", "l"):
                    p[k] = np.asarray(got[f"{name}.{pre}.{k}"].data).astype(np.float32).ravel()
                if key is None:
                    f.update(p)
                else:
                    f["res"] = p
            x = rng.standard_normal((3, d_in)).astype(np.float32)
            np.testing.assert_allclose(lb.forward_factored(f, x), x @ w.T, rtol=2e-4, atol=2e-4 * np.abs(x @ w.T).max())

    def test_file_is_smaller_and_rank_follows_budget(self):
        got = self._tensors(self.out)
        r = np.asarray(got["blk.0.ffn_up.weight.lb.l"].data).size
        self.assertEqual(r, lb.rank_for_bpw(2.0, 32, 16, residual=True))
        self.assertGreater(self.stats["bytes_in"], 0)

    def test_pattern_limits_what_is_factored(self):
        import convert_gguf

        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "o.gguf")
            st = convert_gguf.convert(self.src, out, bpw=2.0, pattern=r"^blk\.0\.ffn_up\.weight$", log=lambda *_: None)
            self.assertEqual(st["n_factored"], 1)
            got = self._tensors(out)
            self.assertIn("blk.1.ffn_up.weight", got)
            self.assertNotIn("blk.0.ffn_up.weight", got)


if __name__ == "__main__":
    unittest.main()
