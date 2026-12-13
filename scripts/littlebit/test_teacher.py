#!/usr/bin/env python3
"""Teacher precision (teacher.py): torch dequantizers vs gguf-py, quantizers vs gguf-py, loaders, VRAM, init error."""
import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf  # noqa: E402
import teacher as T  # noqa: E402

QT = gguf.GGMLQuantizationType
# byte offsets of the F16 scale fields inside one block (random bytes there would give inf / nan)
SCALE_AT = {"Q8_0": [0], "Q4_0": [0], "Q4_1": [0, 2], "Q5_0": [0], "Q5_1": [0, 2], "Q4_K": [0, 2], "Q5_K": [0, 2], "Q6_K": [208]}


def random_blocks(fmt, rows, nb, seed=0):
    be, bs = T.FORMATS[fmt]
    rng = np.random.default_rng(seed)
    b = rng.integers(0, 256, size=(rows, nb, bs), dtype=np.uint8)
    for off in SCALE_AT[fmt]:
        h = (rng.random((rows, nb)) * 0.2 - 0.1).astype(np.float16)
        b[:, :, off:off + 2] = h.view(np.uint8).reshape(rows, nb, 2)
    return b


class DequantVsGguf(unittest.TestCase):
    def test_every_format_matches_gguf_py_on_random_bytes(self):
        for fmt in T.FORMATS:
            be, bs = T.FORMATS[fmt]
            raw = random_blocks(fmt, 5, 3, seed=sorted(T.FORMATS).index(fmt))
            ref = gguf.quants.dequantize(raw.reshape(5, 3 * bs), QT[fmt])
            got = T.dequant_blocks(fmt, torch.from_numpy(raw)).reshape(5, 3 * be).numpy()
            np.testing.assert_allclose(got, ref, rtol=0, atol=0, err_msg=fmt)

    def test_quantizers_are_bit_exact_to_gguf_py(self):
        rng = np.random.default_rng(1)
        w = (rng.standard_normal((16, 128)) * 0.05).astype(np.float32)
        w[3, :32] = 0.0  # a zero block
        for fmt, q in (("Q8_0", T.quantize_q8_0), ("Q4_0", T.quantize_q4_0)):
            ref = gguf.quants.quantize(w, QT[fmt])
            got = q(torch.from_numpy(w)).reshape(16, -1).numpy()
            np.testing.assert_array_equal(got, ref, err_msg=fmt)

    def test_fake_quantize_error_orders_by_bits(self):
        rng = np.random.default_rng(2)
        w = torch.from_numpy((rng.standard_normal((64, 256)) * 0.05).astype(np.float32))
        e8 = (T.fake_quantize(w, 8) - w).norm() / w.norm()
        e4 = (T.fake_quantize(w, 4) - w).norm() / w.norm()
        self.assertLess(float(e8), 0.01)
        self.assertGreater(float(e4), 5 * float(e8))
        self.assertLess(float(e4), 0.2)

    def test_fake_quantize_3d_expert_stack(self):
        w = torch.randn(4, 8, 64)
        q = T.fake_quantize(w, 8)
        self.assertEqual(q.shape, w.shape)
        np.testing.assert_array_equal(q[2].numpy(), T.fake_quantize(w[2], 8).numpy())

    def test_rejects_unquantizable_width(self):
        with self.assertRaises(ValueError):
            T.fake_quantize(torch.randn(4, 33), 8)

    def test_qlinear_forward_equals_dense_forward(self):
        w = torch.randn(48, 96) * 0.1
        q = T.QLinear("Q8_0", T.quantize_q8_0(w), 48, 96)
        x = torch.randn(5, 96)
        np.testing.assert_allclose(q(x).numpy(), (x @ T.fake_quantize(w, 8).T).numpy(), rtol=1e-5, atol=1e-6)

    def test_qlinear_storage_bits(self):
        w = torch.randn(64, 256)
        self.assertAlmostEqual(T.QLinear("Q8_0", T.quantize_q8_0(w), 64, 256).weight_bytes * 8 / w.numel(), 8.5)
        self.assertAlmostEqual(T.QLinear("Q4_0", T.quantize_q4_0(w), 64, 256).weight_bytes * 8 / w.numel(), 4.5)


class Loaders(unittest.TestCase):
    def test_gguf_teacher_round_trip_and_class(self):
        import tempfile
        rng = np.random.default_rng(3)
        w = (rng.standard_normal((32, 64)) * 0.05).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.gguf")
            wr = gguf.GGUFWriter(p, "llama")
            wr.add_tensor("blk.0.ffn_up.weight", gguf.quants.quantize(w, QT.Q8_0), raw_dtype=QT.Q8_0)
            wr.add_tensor("blk.0.ffn_down.weight", w.T.copy())  # F32 passes through the dense path
            wr.write_header_to_file(); wr.write_kv_data_to_file(); wr.write_tensors_to_file(); wr.close()
            ent = T.read_teacher_gguf(p, r"^blk\.\d+\.(ffn_up|ffn_down)\.weight$")
            self.assertEqual(ent["blk.0.ffn_up.weight"][0], "Q8_0")
            self.assertIsNone(ent["blk.0.ffn_down.weight"][0])
            bits, cnt = T.teacher_class_of_gguf(ent)
            self.assertEqual(bits, 8)  # 32x64 Q8_0 weights outnumber... both have 2048 weights: first by count wins; see cnt
            self.assertEqual(cnt, {"Q8_0": 2048, "F32": 2048})
            fmt, payload, shape = ent["blk.0.ffn_up.weight"]
            blk = T.blocks_from_gguf(payload, fmt, 32, 64)
            np.testing.assert_array_equal(T.dequant_blocks(fmt, blk).reshape(32, 64).numpy(),
                                          T.fake_quantize(torch.from_numpy(w), 8).numpy())


class TinyModel(unittest.TestCase):
    def _model(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.manual_seed(0)
        cfg = Qwen3Config(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                          num_key_value_heads=2, head_dim=16, vocab_size=96, tie_word_embeddings=True)
        return Qwen3ForCausalLM(cfg).eval()

    def test_quantized_teacher_logits_follow_precision_and_init_dense_is_the_dequantized_teacher(self):
        m = self._model()
        x = torch.randint(0, 96, (2, 12))
        with torch.no_grad():
            ref = m(input_ids=x).logits
            errs = {}
            for bits in (8, 4):
                q = self._model()
                q.load_state_dict(m.state_dict())
                stats, dense = T.quantize_hf_linears(q, bits)
                self.assertEqual(stats["n_packed"], 2 * 7)
                out = q(input_ids=x).logits
                errs[bits] = float((out - ref).norm() / ref.norm())
                # the dict Dual-SVID starts from is exactly what the packed layers compute with
                w = q.model.layers[0].mlp.up_proj.dense()
                np.testing.assert_array_equal(dense["blk.0.ffn_up.weight"], w.numpy())
        self.assertLess(errs[8], 0.02)
        self.assertGreater(errs[4], errs[8])

    def test_init_error_is_measured_against_the_teachers_own_weights(self):
        """Dual-SVID starts from the dequantized teacher; at ~1 bpw its error is the rank truncation (about 0.9 of the
        weight norm on Gaussian weights), which the teacher's own quantization noise (0.3 % at 8 bit, 10 % at 4 bit)
        barely moves: the error against the teacher's weights is the same to within 3 %, whichever precision it has."""
        import littlebit as lb
        rng = np.random.default_rng(4)
        w = (rng.standard_normal((64, 128)) * 0.05).astype(np.float32)
        noise, init_err = {}, {}
        for bits in (8, 4):
            wq = T.fake_quantize(torch.from_numpy(w), bits).numpy()
            noise[bits] = float(np.linalg.norm(wq - w) / np.linalg.norm(w))
            f = lb.factorize(wq, lb.rank_for_bpw(1.0, 64, 128))
            init_err[bits] = float(np.linalg.norm(wq - lb.dense_from_factors(f)) / np.linalg.norm(wq))
        self.assertLess(noise[8], 0.01)
        self.assertGreater(noise[4], 5 * noise[8])
        self.assertAlmostEqual(init_err[8], init_err[4], delta=0.03 * init_err[8])
        self.assertTrue(0.5 < init_err[8] < 1.0)


class MoETeacher(unittest.TestCase):
    def test_expert_stacks_are_fake_quantized_in_place_and_norms_untouched(self):
        from transformers import GraniteMoeConfig, GraniteMoeForCausalLM
        torch.manual_seed(0)
        m = GraniteMoeForCausalLM(GraniteMoeConfig(vocab_size=64, hidden_size=64, intermediate_size=64, num_hidden_layers=1,
                                                   num_attention_heads=4, num_key_value_heads=2, num_local_experts=4,
                                                   num_experts_per_tok=2)).eval()
        before = {n: p.detach().clone() for n, p in m.named_parameters()}
        n = T.fake_quantize_params_(m, 4, names=lambda p: ".layers." in p and "norm" not in p and "router" not in p)
        self.assertGreater(n, 0)
        for name, p in m.named_parameters():
            changed = not torch.equal(before[name], p.detach())
            if "norm" in name or "router" in name or p.ndim < 2:
                self.assertFalse(changed, name)
            elif ".layers." in name:
                self.assertTrue(changed, name)
        with self.assertRaises(ValueError):
            T.fake_quantize(torch.randn(2, 4, 33), 8)


class ConverterHook(unittest.TestCase):
    def test_teacher_precision_changes_the_factors_and_default_does_not(self):
        import tempfile
        import convert_gguf as cg
        rng = np.random.default_rng(5)
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "s.gguf")
            w = gguf.GGUFWriter(src, "qwen3")
            w.add_tensor("blk.0.ffn_up.weight", (rng.standard_normal((64, 64)) * 0.05).astype(np.float32))
            w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
            outs = {}
            for bits in (None, 32, 8, 4):
                o = os.path.join(d, f"o{bits}.gguf")
                with cg.teacher_precision(bits):
                    cg.convert(src, o, 1.0, log=lambda *_: None)
                outs[bits] = {t.name: np.asarray(t.data).copy() for t in gguf.GGUFReader(o).tensors}
            k = "blk.0.ffn_up.weight.lb.h"
            np.testing.assert_array_equal(outs[None][k], outs[32][k])
            self.assertFalse(np.array_equal(outs[None][k], outs[4][k]))
            self.assertIsNone(cg._TEACHER_BITS)
        with self.assertRaises(ValueError):
            cg.teacher_precision(5)


if __name__ == "__main__":
    unittest.main()
