#!/usr/bin/env python3
"""qat.py train with every teacher precision (CPU, tiny Qwen3): runs, logs the teacher, rejects nonsense."""
import os
import shutil
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf  # noqa: E402
import test_qat_dist as TD  # noqa: E402

Fx = TD.Fixture
_orig_make = TD._make_fixture


def _make64(d):
    return _build(d)


def _build(d):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=96, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, tie_word_embeddings=True,
                      max_position_embeddings=64)
    m = Qwen3ForCausalLM(cfg)
    hf = os.path.join(d, "hf")
    m.save_pretrained(hf)
    names = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
             "self_attn.o_proj": "attn_output", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up",
             "mlp.down_proj": "ffn_down"}
    w = gguf.GGUFWriter(os.path.join(d, "dense.gguf"), "qwen3")
    for i, layer in enumerate(m.model.layers):
        for hf_name, g in names.items():
            w.add_tensor(f"blk.{i}.{g}.weight", layer.get_submodule(hf_name).weight.detach().numpy().astype(np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    rng = np.random.default_rng(1)
    motif = rng.integers(0, 96, size=40)
    ids = np.concatenate([np.roll(motif, int(k)) for k in rng.integers(0, 40, size=60)]).astype(np.int32)
    np.save(os.path.join(d, "train.npy"), ids[:2000])
    np.save(os.path.join(d, "val.npy"), ids[2000:2400])
    return hf


TD._make_fixture = _make64


def _qgguf(path, qtype):
    """The tiny dense GGUF with its linears stored in `qtype`."""
    src = gguf.GGUFReader(os.path.join(Fx.d, "dense.gguf"))
    w = gguf.GGUFWriter(path, "qwen3")
    for t in src.tensors:
        arr = np.asarray(t.data, dtype=np.float32).reshape(tuple(reversed([int(x) for x in t.shape])))
        w.add_tensor(t.name, gguf.quants.quantize(arr, qtype), raw_dtype=qtype)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def _teacher_log(out):
    return [r for r in TD._log(out) if "teacher" in r][0]["teacher"]


class TeacherTrain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        Fx.get()

    def run_t(self, name, extra, **kw):
        return Fx.run(name, extra=extra, steps=3, **kw)

    def test_bits_32_16_8_4_all_train_and_report_resident_bytes(self):
        res = {}
        for bits in (32, 16, 8, 4):
            out = self.run_t(f"b{bits}", ["--teacher-bits", str(bits)])
            res[bits] = _teacher_log(out)
            self.assertEqual(res[bits]["bits"], bits)
            self.assertEqual(TD._factors(out)["meta"]["teacher_bits"], bits)
            ppl = [r["val_ppl"] for r in TD._log(out) if "val_ppl" in r]
            self.assertTrue(all(np.isfinite(ppl)))
        # packed linears: Q8_0 = 8.5 bit, Q4_0 = 4.5 bit per weight
        self.assertGreater(res[8]["packed_bytes"], 0)
        self.assertAlmostEqual(res[4]["packed_bytes"] / res[8]["packed_bytes"], 18 / 34, places=3)
        self.assertEqual(res[8]["n_packed"], 14)

    def test_init_from_quantized_teacher_differs_from_dense_init(self):
        a = TD._factors(self.run_t("i_t", ["--teacher-bits", "4"]))["linears"]
        b = TD._factors(self.run_t("i_d", ["--teacher-bits", "4", "--init-from", "dense"]))["linears"]
        k = next(iter(a))
        self.assertFalse(all(torch.equal(a[k][n], b[k][n]) for n in a[k]))

    def test_gguf_teacher_q8_and_q4k_like_and_bits_mismatch(self):
        p = os.path.join(Fx.d, "q8.gguf")
        _qgguf(p, gguf.GGMLQuantizationType.Q8_0)
        out = self.run_t("g8", ["--teacher-gguf", p])
        # tiny widths (48, 80) are not multiples of 32: Q8_0 needs 32; the fixture widths must allow it
        self.assertEqual(_teacher_log(out)["bits"], 8)
        with self.assertRaises(RuntimeError) as cm:
            self.run_t("g8bad", ["--teacher-gguf", p, "--teacher-bits", "4"])
        self.assertIn("8-bit class", str(cm.exception))

    def test_nonsense_combinations_are_rejected_with_clear_errors(self):
        cases = [
            (["--teacher-bits", "8", "--teacher-fmt", "f16"], "only applies to --teacher-bits 16"),
            (["--teacher-bits", "4", "--teacher-offload"], "packed"),
            (["--bpw", "0.01"], "below the minimum"),
            (["--bpw", "-1"], "must be > 0"),
            (["--teacher-bits", "8", "--init-from", "dense", "--dense-gguf", os.path.join(Fx.d, "dense.gguf"), "--rank-align", "0"], "rank-align"),
        ]
        for i, (extra, msg) in enumerate(cases):
            with self.assertRaises(RuntimeError, msg=extra) as cm:
                self.run_t(f"bad{i}", extra)
            self.assertIn(msg, str(cm.exception))

    def test_grad_checkpointing_trains_with_frozen_embedding(self):
        # regression: the reentrant checkpoint gave no gradient to the factors (backward failed) with a frozen embedding
        out = self.run_t("gck", ["--teacher-bits", "8", "--grad-ckpt"])
        steps = [r for r in TD._log(out) if "loss" in r]
        self.assertTrue(steps and all(np.isfinite(r["loss"]) for r in steps))
        self.assertGreater(max(float(r.get("gnorm", 0.0)) for r in steps), 0.0)

    def test_rank_align_8_gives_multiples_of_8(self):
        out = self.run_t("al", ["--rank-align", "8", "--bpw", "3.0"])
        for name, sd in TD._factors(out)["linears"].items():
            r = sd["pri_l"].shape[0]
            self.assertTrue(r % 8 == 0 or r < 8 or r == min(sd["pri_u"].shape[0], sd["pri_v"].shape[0]), (name, r))


class Sweep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        Fx.get()

    def test_sweep_trains_each_bpw_and_reads_back_the_exported_file(self):
        import subprocess
        out = os.path.join(Fx.d, "sweep")
        cmd = [sys.executable, os.path.join(TD.HERE, "sweep.py"), "--hf", Fx.hf, "--dense-gguf", os.path.join(Fx.d, "dense.gguf"),
               "--text", os.path.join(Fx.d, "train.npy"), "--val-text", os.path.join(Fx.d, "val.npy"), "--out", out,
               "--bpw", "2.0", "3.0", "--steps", "2", "--teacher-bits", "8", "--export", "--rank-align", "8", "--",
               "--seq", "16", "--batch", "4", "--dtype", "fp32", "--device", "cpu", "--val-seqs", "4", "--save-every", "2",
               "--eval-every", "2"]
        r = subprocess.run(cmd, env=TD._env(), capture_output=True, text=True, timeout=600)
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        import json
        rows = json.load(open(os.path.join(out, "sweep.json")))
        self.assertEqual([x["bpw"] for x in rows], [2.0, 3.0])
        for x in rows:
            self.assertTrue(np.isfinite(x["val_ppl"]))
            self.assertGreater(x["file_bytes"], 0)
            self.assertLessEqual(x["achieved_bpw_stored"], x["bpw"] * 1.001)  # align 8: no padding, never above target
            self.assertEqual(x["teacher"]["bits"], 8)
        self.assertLess(rows[0]["file_bytes"], rows[1]["file_bytes"])

    def test_init_only_error_decreases_with_bpw(self):
        import subprocess, json
        out = os.path.join(Fx.d, "sweep_init")
        cmd = [sys.executable, os.path.join(TD.HERE, "sweep.py"), "--dense-gguf", os.path.join(Fx.d, "dense.gguf"), "--out", out,
               "--bpw", "1.0", "2.0", "3.0", "--init-only", "--teacher-bits", "4"]
        r = subprocess.run(cmd, env=TD._env(), capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        e = [x["init_rel_err"] for x in json.load(open(os.path.join(out, "sweep.json")))]
        self.assertGreater(e[0], e[2])


if __name__ == "__main__":
    try:
        unittest.main()
    finally:
        if Fx.d:
            shutil.rmtree(Fx.d, ignore_errors=True)
