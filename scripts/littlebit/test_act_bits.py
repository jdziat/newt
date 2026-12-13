#!/usr/bin/env python3
"""Student activation precision in the trainer and the exporter (act_quant.py, docs/littlebit/format.md "Activation bits")."""
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import act_quant as aq  # noqa: E402
import littlebit as lb  # noqa: E402
import qat  # noqa: E402


def reference_forward(f, x, bits):
    """Inference semantics in numpy float32: per path, Q(x g) V, * l, Q(.) U^T, * h; paths summed."""
    def path(p):
        t = aq.quantize_np(x * p["g"][None, :], bits)
        a = (t @ p["v_sign"].astype(np.float32)) * p["l"][None, :]
        a = aq.quantize_np(a, bits)
        return (a @ p["u_sign"].astype(np.float32).T) * p["h"][None, :]
    y = path(f)
    if "res" in f:
        y = y + path(f["res"])
    return y


class Forward(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.w = torch.randn(24, 40, generator=g) / np.sqrt(40)
        self.x = torch.randn(5, 40, generator=g)
        self.x[2] = 0.0

    def test_16_is_the_old_forward(self):
        m = qat.LBLinear.from_dense(self.w, 6)
        m16 = qat.LBLinear.from_dense(self.w, 6, act_bits=16)
        np.testing.assert_array_equal(m(self.x).detach().numpy(), m16(self.x).detach().numpy())

    def test_training_forward_equals_the_inference_reference_for_every_act_bits(self):
        for bits in (8, 6, 4):
            m = qat.LBLinear.from_dense(self.w, 6, act_bits=bits)
            f = m.export_factors()
            got = m.forward_f16_scales(self.x).detach().numpy()
            want = reference_forward(f, self.x.numpy(), bits)
            np.testing.assert_allclose(got, want, rtol=2e-5, atol=2e-6, err_msg=str(bits))
            np.testing.assert_array_equal(got[2], 0.0)

    def test_quantization_changes_the_output_and_error_grows_as_bits_drop(self):
        base = qat.LBLinear.from_dense(self.w, 6)(self.x).detach()
        errs = []
        for bits in (8, 6, 4):
            y = qat.LBLinear.from_dense(self.w, 6, act_bits=bits)(self.x).detach()
            errs.append(float((y - base).norm() / base.norm()))
        self.assertGreater(errs[0], 0.0)
        self.assertLess(errs[0], errs[2])

    def test_gradients_flow_through_the_quantizers(self):
        m = qat.LBLinear.from_dense(self.w, 6, act_bits=4)
        m(self.x).square().sum().backward()
        for n, p in m.named_parameters():
            self.assertIsNotNone(p.grad, n)
            self.assertGreater(float(p.grad.abs().sum()), 0.0, n)

    def test_rejects_unsupported_bits(self):
        with self.assertRaises(ValueError):
            qat.LBLinear.from_dense(self.w, 6, act_bits=5)


class Export(unittest.TestCase):
    def _dense(self, d):
        from gguf import GGUFWriter
        rng = np.random.default_rng(0)
        p = os.path.join(d, "dense.gguf")
        w = GGUFWriter(p, "qwen3")
        w.add_tensor("blk.0.ffn_up.weight", rng.standard_normal((32, 64)).astype(np.float32))
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
        return p

    def _kv(self, path, key):
        from gguf import GGUFReader
        f = GGUFReader(path).get_field(key)
        return None if f is None else int(f.contents())

    def test_act_bits_metadata_round_trip_and_old_files_stay_a16(self):
        import convert_gguf
        with tempfile.TemporaryDirectory() as d:
            src = self._dense(d)
            for bits, expect in ((16, None), (8, 8), (4, 4)):
                out = os.path.join(d, f"o{bits}.gguf")
                convert_gguf.convert(src, out, 1.0, log=lambda *_: None, act_bits=bits)
                self.assertEqual(self._kv(out, "littlebit.act_bits"), expect)
                self.assertEqual(self._kv(out, "littlebit.format_minor"), None if bits == 16 else 1)
            with self.assertRaises(ValueError):
                convert_gguf.convert(src, os.path.join(d, "bad.gguf"), 1.0, log=lambda *_: None, act_bits=5)


class Train(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import test_teacher_train as TT  # noqa: F401  (installs the 64-wide fixture)
        cls.TT, cls.TD = TT, TT.TD
        TT.Fx.get()

    def run_t(self, name, extra, **kw):
        return self.TT.Fx.run(name, extra=extra, steps=3, **kw)

    def test_w1a8_and_w1a4_train_export_and_resume_guard(self):
        from gguf import GGUFReader
        for bits in (8, 4):
            out = self.run_t(f"a{bits}", ["--act-bits", str(bits), "--export-out", os.path.join(self.TT.Fx.d, f"a{bits}.gguf")])
            ck = self.TD._factors(out)
            self.assertEqual(ck["meta"]["act_bits"], bits)
            steps = [r for r in self.TD._log(out) if "loss" in r]
            self.assertTrue(all(np.isfinite(r["loss"]) for r in steps))
            r = GGUFReader(os.path.join(self.TT.Fx.d, f"a{bits}.gguf"))
            self.assertEqual(int(r.get_field("littlebit.act_bits").contents()), bits)
        # a resume with a different --act-bits is refused
        with self.assertRaises(RuntimeError) as cm:
            self.run_t("a_bad", ["--act-bits", "8", "--resume", os.path.join(self.TT.Fx.d, "a4", "factors.pt")])
        self.assertIn("--act-bits 4", str(cm.exception))

    def test_default_run_has_no_act_key_and_16_meta(self):
        from gguf import GGUFReader
        out = self.run_t("a16", ["--export-out", os.path.join(self.TT.Fx.d, "a16.gguf")])
        self.assertEqual(self.TD._factors(out)["meta"]["act_bits"], 16)
        self.assertIsNone(GGUFReader(os.path.join(self.TT.Fx.d, "a16.gguf")).get_field("littlebit.act_bits"))


if __name__ == "__main__":
    unittest.main()
