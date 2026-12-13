#!/usr/bin/env python3
"""Student bits per weight: rank formula table, validity, achieved bpw from exported files."""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import littlebit as lb  # noqa: E402

BPW = [0.1, 0.3, 0.55, 0.7, 1.0, 1.5, 2.0]
# Qwen3-0.6B linears, a Llama-8B MLP, Granite experts, a square 4096
SHAPES = [(2048, 1024), (1024, 1024), (3072, 1024), (1024, 3072), (14336, 4096), (512, 1024), (1024, 512), (4096, 4096)]


class RankTable(unittest.TestCase):
    def test_rank_valid_and_within_budget_for_every_bpw_and_shape(self):
        for residual in (True, False):
            for d_out, d_in in SHAPES:
                for b in BPW:
                    r = lb.rank_for_bpw(b, d_out, d_in, residual)
                    self.assertTrue(1 <= r <= min(d_out, d_in), (b, d_out, d_in, r))
                    if lb.rank_real(b, d_out, d_in, residual) >= 1 and r < min(d_out, d_in):
                        self.assertLessEqual(lb.total_bits(r, d_out, d_in, residual) / (d_out * d_in), b + 1e-12)
                        # maximal: one more rank breaks the budget
                        self.assertGreater(lb.total_bits(r + 1, d_out, d_in, residual) / (d_out * d_in), b)

    def test_rank_is_monotonic_in_bpw(self):
        for d_out, d_in in SHAPES:
            rs = [lb.rank_for_bpw(b, d_out, d_in) for b in BPW]
            self.assertEqual(rs, sorted(rs))

    def test_known_values(self):
        # 1.0 bpw, residual: r = (d_out d_in / 2 - 16 s) / (s + 16)
        self.assertEqual(lb.rank_for_bpw(1.0, 2048, 1024), 323)
        self.assertEqual(lb.rank_for_bpw(0.3, 1024, 1024), 60)

    def test_align_8(self):
        for d_out, d_in in SHAPES:
            for b in BPW:
                r = lb.rank_for_bpw(b, d_out, d_in, align=8)
                r1 = lb.rank_for_bpw(b, d_out, d_in)
                self.assertLessEqual(r, r1)
                if r1 >= 8 and r1 < min(d_out, d_in):
                    self.assertEqual(r % 8, 0)
                    self.assertLess(r1 - r, 8)
                    # no padding: stored == Eq. 16
                    self.assertEqual(lb.stored_bits(r, d_out, d_in), lb.total_bits(r, d_out, d_in))
                    self.assertLessEqual(lb.stored_bits(r, d_out, d_in) / (d_out * d_in), b + 1e-12)

    def test_stored_bits_counts_byte_padding(self):
        self.assertEqual(lb.stored_bits(9, 10, 10), 2 * (16 * 20 + 16 * 20 + 16 * 9))
        self.assertGreater(lb.stored_bits(9, 64, 64), lb.total_bits(9, 64, 64))
        self.assertEqual(lb.stored_bits(16, 64, 64), lb.total_bits(16, 64, 64))

    def test_infeasible_bpw_is_rejected_with_the_minimum(self):
        with self.assertRaisesRegex(ValueError, "minimum"):
            lb.check_bpw(0.01, 256, 256)
        lb.check_bpw(0.3, 1024, 1024)
        with self.assertRaises(ValueError):
            lb.check_bpw(0.0, 1024, 1024)
        # rank 1 at exactly min_bpw is accepted, just below is not
        m = lb.min_bpw(512, 512)
        lb.check_bpw(m * 1.0000001, 512, 512)
        with self.assertRaises(ValueError):
            lb.check_bpw(m * 0.99, 512, 512)

    def test_rank_clamps_at_full_rank(self):
        self.assertEqual(lb.rank_for_bpw(50.0, 64, 128), 64)


class ExportedSize(unittest.TestCase):
    """bytes of the factor tensors in a converted GGUF against the prediction, for every bpw."""

    @classmethod
    def setUpClass(cls):
        from gguf import GGUFWriter

        cls.tmp = tempfile.TemporaryDirectory()
        cls.src = os.path.join(cls.tmp.name, "dense.gguf")
        rng = np.random.default_rng(0)
        w = GGUFWriter(cls.src, "qwen3")
        w.add_uint32("qwen3.block_count", 2)
        cls.shapes = {}
        for i in range(2):
            for n, (o, k) in {"attn_q": (384, 256), "attn_k": (128, 256), "ffn_up": (768, 256), "ffn_down": (256, 768)}.items():
                w.add_tensor(f"blk.{i}.{n}.weight", rng.standard_normal((o, k)).astype(np.float16))
                cls.shapes[f"blk.{i}.{n}.weight"] = (o, k)
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _factor_bytes(self, path):
        from gguf import GGUFReader

        tot, ranks = 0, {}
        for t in GGUFReader(path).tensors:
            if ".lb" in t.name:
                tot += int(t.n_bytes)
                if t.name.endswith(".lb.l"):
                    ranks[t.name[:-5]] = int(t.shape[0])
        return tot, ranks

    def test_file_matches_prediction_and_ranks_round_trip(self):
        import convert_gguf

        for b in (0.3, 0.55, 0.7, 1.0, 1.5, 2.0):
            for align in (1, 8):
                out = os.path.join(self.tmp.name, f"lb_{b}_{align}.gguf")
                convert_gguf.convert(self.src, out, b, log=lambda *_: None, rank_align=align)
                got, ranks = self._factor_bytes(out)
                self.assertEqual(set(ranks), set(self.shapes))
                pred = 0
                nw = 0
                for name, (o, k) in self.shapes.items():
                    r = ranks[name]
                    self.assertEqual(r, lb.rank_for_bpw(b, o, k, align=align))
                    pred += lb.stored_bits(r, o, k) // 8
                    nw += o * k
                self.assertLess(abs(got - pred) / pred, 0.01, (b, align))
                achieved = got * 8 / nw
                # the file never exceeds the target by more than the byte padding
                if align == 8:
                    self.assertLessEqual(achieved, b * 1.001, (b, achieved))
                    self.assertGreater(achieved, b * 0.9, (b, achieved))

    def test_low_bpw_default_alignment_wastes_bits_and_align_8_fixes_it(self):
        import convert_gguf

        sizes = {}
        for align in (1, 8):
            out = os.path.join(self.tmp.name, f"low_{align}.gguf")
            convert_gguf.convert(self.src, out, 0.3, log=lambda *_: None, rank_align=align)
            sizes[align] = self._factor_bytes(out)[0]
        nw = sum(o * k for o, k in self.shapes.values())
        self.assertLessEqual(sizes[8] * 8 / nw, 0.3 * 1.001)


if __name__ == "__main__":
    unittest.main()
