"""Unit and integration tests for GSQ (arXiv:2604.18556) and RCO (arXiv:2605.00649) support."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_LB_DIR = str(Path(__file__).resolve().parent)
if _LB_DIR not in sys.path:
    sys.path.insert(0, _LB_DIR)
_GGUF_PY = str(Path(__file__).resolve().parents[2] / "gguf-py")
if _GGUF_PY not in sys.path:
    sys.path.insert(0, _GGUF_PY)

import gguf  # noqa: E402
import glm53_moe  # noqa: E402
import gpu_init as gi  # noqa: E402
import gsq_rco as gr  # noqa: E402
import qat  # noqa: E402
import qwen4_moe  # noqa: E402
from safetensors.numpy import save_file as np_save_file  # noqa: E402


class TestGSQ(unittest.TestCase):
    def test_anneal_schedule_and_binary_sign(self):
        k1, n1 = gr.gsq_anneal_schedule(1, 100, k_start=8.0, k_end=48.0, noise_start=0.012, noise_cutoff_frac=0.70)
        k_mid, n_mid = gr.gsq_anneal_schedule(35, 100, k_start=8.0, k_end=48.0, noise_start=0.012, noise_cutoff_frac=0.70)
        k_end, n_end = gr.gsq_anneal_schedule(100, 100, k_start=8.0, k_end=48.0, noise_start=0.012, noise_cutoff_frac=0.70)
        self.assertAlmostEqual(k1, 8.0, places=5)
        self.assertGreater(k_mid, k1)
        self.assertAlmostEqual(k_end, 48.0, places=5)
        self.assertAlmostEqual(n1, 0.012, places=6)
        self.assertLess(n_mid, n1)
        self.assertEqual(n_end, 0.0)

        x = torch.randn(32, 32, requires_grad=True)
        y = gr.GsqBinarySign.apply(x, 12.0, 0.01)
        self.assertTrue(torch.all((y == 1.0) | (y == -1.0)))
        y.pow(2).sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_scalar_quantize_beats_naive_rtn(self):
        torch.manual_seed(42)
        w = torch.randn(32, 128) * 0.1
        x_cal = torch.randn(64, 128) * torch.linspace(0.2, 4.0, 128)
        half = 1.5
        sc_rtn = (w.abs().amax(dim=-1, keepdim=True) / half).clamp_min(1e-6)
        grid = torch.linspace(-half, half, 4)
        idx_rtn = (w.unsqueeze(-1) / sc_rtn.unsqueeze(-1) - grid).abs().argmin(dim=-1)
        w_rtn = grid[idx_rtn] * sc_rtn
        err_rtn = float(((w - w_rtn) @ x_cal.t()).pow(2).mean())

        w_gsq, q_codes, sc_gsq = gr.gsq_scalar_quantize(w, bits=2, group_size=128, steps=120, x_cal=x_cal, seed=42)
        err_gsq = float(((w - w_gsq) @ x_cal.t()).pow(2).mean())
        self.assertEqual(q_codes.shape, (32, 1, 128))
        self.assertEqual(sc_gsq.shape, (32, 1, 1))
        self.assertLess(err_gsq, err_rtn)

    def test_qat_lblinear_gsq_mode_and_eval_deterministic(self):
        torch.manual_seed(0)
        w = torch.randn(32, 32) * 0.1
        lin = qat.LBLinear.from_dense(w, rank=8, residual=True, k=12.0)
        lin.noise_scale = 0.02
        x = torch.randn(4, 32)
        lin.train()
        y_tr = lin(x)
        y_tr.pow(2).mean().backward()
        self.assertTrue(torch.isfinite(lin.pri_u.grad).all())
        # In eval mode, noise_scale must not inject stochasticity
        lin.eval()
        y_e1 = lin(x)
        y_e2 = lin(x)
        torch.testing.assert_close(y_e1, y_e2, rtol=0.0, atol=0.0)


class TestRCO(unittest.TestCase):
    def test_exact_budget_bpw_schedule_and_expert_mask(self):
        tiers = [1.5, 2.0, 2.5, 3.0]
        base_err = torch.tensor([1.0, 0.5, 0.25, 0.1])
        layer_w = torch.tensor([10.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 10.0])
        sens = layer_w.unsqueeze(-1) * base_err.unsqueeze(0)
        sched, info = gr.solve_rco_bpw_schedule(sens, tiers, avg_bpw_budget=2.0, steps=200)
        self.assertLessEqual(info["avg_bpw"], 2.0 + 1e-5)
        self.assertGreater(sched[0], sched[3])
        self.assertGreater(sched[7], sched[4])

        # Uniform-per-layer expert mask
        imp = torch.arange(16, dtype=torch.float32).unsqueeze(0).expand(4, 16).clone()
        mask, minfo = gr.solve_rco_expert_mask(imp, keep_per_layer=8, steps=150)
        self.assertEqual(mask.shape, (4, 16))
        self.assertEqual(mask.dtype, torch.bool)
        self.assertEqual(minfo["total_kept"], 32)
        for l in range(4):
            kept = (~mask[l]).nonzero(as_tuple=False).squeeze(-1).tolist()
            self.assertEqual(kept, list(range(8, 16)))

        # Global expert mask
        gmask, ginfo = gr.solve_rco_expert_mask(imp, total_keep=24, steps=150)
        self.assertLessEqual(ginfo["total_kept"], 24)
        self.assertEqual(gmask.shape, (4, 16))

    def test_cli_solve_bpw_and_solve_experts_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sens_p = td_p / "sens.json"
            sens_p.write_text(json.dumps([[10.0, 4.0, 1.0], [1.0, 0.8, 0.7], [1.0, 0.8, 0.7], [10.0, 4.0, 1.0]]))
            sched_p = td_p / "sched.json"
            gr.main(["solve-bpw", "--sensitivities", str(sens_p), "--tiers", "1.5,2.0,2.5",
                     "--budget", "2.0", "--first-layer", "3", "--out", str(sched_p)])
            sched = gr.load_bpw_schedule(sched_p)
            self.assertEqual(sorted(sched.keys()), [3, 4, 5, 6])
            self.assertLessEqual(sum(sched.values()) / 4.0, 2.0 + 1e-5)
            self.assertGreater(sched[3], sched[4])

            imp_p = td_p / "imp.pt"
            torch.save(torch.tensor([[0.1, 0.9, 0.2, 0.8], [0.8, 0.1, 0.9, 0.2]]), imp_p)
            mask_p = td_p / "mask.pt"
            gr.main(["solve-experts", "--importance", str(imp_p), "--keep-per-layer", "2", "--out", str(mask_p)])
            keep = gr.load_rco_keep_indices(mask_p, first_sparse_layer=3)
            self.assertEqual(keep[3].tolist(), [1, 3])
            self.assertEqual(keep[4].tolist(), [0, 2])

    def test_hg_als_refinement_lowers_init_error(self):
        torch.manual_seed(0)
        w = torch.randn(2, 64, 48) * 0.1
        sd0 = gi.factorize_stack_gpu(w, 24, residual=False, device="cpu", refine_hg=0, round_f16=False)
        sd3 = gi.factorize_stack_gpu(w, 24, residual=False, device="cpu", refine_hg=3, round_f16=False)
        e0 = float((w - gi.dense_from_factors_gpu(
            {"u_lat": sd0["pri_u"], "v_lat": sd0["pri_v"], "h": sd0["pri_h"], "g": sd0["pri_g"], "l": sd0["pri_l"]}
        )).norm())
        e3 = float((w - gi.dense_from_factors_gpu(
            {"u_lat": sd3["pri_u"], "v_lat": sd3["pri_v"], "h": sd3["pri_h"], "g": sd3["pri_g"], "l": sd3["pri_l"]}
        )).norm())
        self.assertLess(e3, e0)

    def test_repack_rco_mask_slices_routers_and_expert_count(self):
        for arch, mod in (("qwen4exp", qwen4_moe), ("glm-dsa", glm53_moe)):
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                teacher_p = td_p / f"teacher_{arch}.gguf"
                art_p = td_p / "art.safetensors"
                mask_p = td_p / "rco_mask.pt"
                out_p = td_p / f"out_{arch}.gguf"

                E_orig, E_kept, H, I, rk = 4, 2, 32, 16, 8
                w = gguf.GGUFWriter(str(teacher_p), arch)
                w.add_uint32(f"{arch}.block_count", 1)
                w.add_uint32(f"{arch}.expert_count", E_orig)
                router_w = np.arange(E_orig * H, dtype=np.float32).reshape(E_orig, H)
                router_b = np.arange(E_orig, dtype=np.float32)
                w.add_tensor("blk.0.ffn_gate_inp.weight", router_w)
                w.add_tensor("blk.0.exp_probs_b.bias", router_b)
                w.add_tensor("blk.0.ffn_gate_exps.weight", np.zeros((E_orig, I, H), dtype=np.float32))
                w.add_tensor("blk.0.ffn_up_exps.weight", np.zeros((E_orig, I, H), dtype=np.float32))
                w.add_tensor("blk.0.ffn_down_exps.weight", np.zeros((E_orig, H, I), dtype=np.float32))
                w.write_header_to_file()
                w.write_kv_data_to_file()
                w.write_tensors_to_file()
                w.close()

                # RCO mask keeping experts [1, 3]
                mask = torch.tensor([[True, False, True, False]], dtype=torch.bool)
                gr.save_rco_mask(mask, mask_p)

                # Trained artifact with E_kept=2 experts
                rb = (rk + 7) // 8
                lk = "model.language_model.layers.0.mlp.experts"
                tensors = {
                    f"{lk}.gate_up.pri.u_bits": np.zeros((E_kept, 2 * I, rb), dtype=np.uint8),
                    f"{lk}.gate_up.pri.v_bits": np.zeros((E_kept, H, rb), dtype=np.uint8),
                    f"{lk}.gate_up.pri.h": np.ones((E_kept, 2 * I), dtype=np.float16),
                    f"{lk}.gate_up.pri.g": np.ones((E_kept, H), dtype=np.float16),
                    f"{lk}.gate_up.pri.l": np.ones((E_kept, rk), dtype=np.float16),
                    f"{lk}.down.pri.u_bits": np.zeros((E_kept, H, rb), dtype=np.uint8),
                    f"{lk}.down.pri.v_bits": np.zeros((E_kept, I, rb), dtype=np.uint8),
                    f"{lk}.down.pri.h": np.ones((E_kept, H), dtype=np.float16),
                    f"{lk}.down.pri.g": np.ones((E_kept, I), dtype=np.float16),
                    f"{lk}.down.pri.l": np.ones((E_kept, rk), dtype=np.float16),
                }
                stacks = {
                    f"{lk}.gate_up": {"rank": rk, "d_out": 2 * I, "d_in": H, "experts": E_kept, "paths": ["pri"]},
                    f"{lk}.down": {"rank": rk, "d_out": H, "d_in": I, "experts": E_kept, "paths": ["pri"]},
                }
                np_save_file(tensors, str(art_p), metadata={"format": "lb-inkling-experts-v1", "stacks": json.dumps(stacks)})

                mod.repack(str(art_p), str(teacher_p), str(out_p), rco_mask=str(mask_p), log=lambda *a, **kw: None)

                rd = gguf.GGUFReader(str(out_p))
                self.assertEqual(int(rd.get_field(f"{arch}.expert_count").contents()), E_kept)
                self.assertTrue(bool(rd.get_field("littlebit.rco_pruned").contents()))
                tmap = {t.name: t for t in rd.tensors}
                rw_out = np.asarray(tmap["blk.0.ffn_gate_inp.weight"].data, dtype=np.float32).reshape(E_kept, H)
                rb_out = np.asarray(tmap["blk.0.exp_probs_b.bias"].data, dtype=np.float32).reshape(E_kept)
                np.testing.assert_allclose(rw_out, router_w[[1, 3]])
                np.testing.assert_allclose(rb_out, router_b[[1, 3]])


if __name__ == "__main__":
    unittest.main()
