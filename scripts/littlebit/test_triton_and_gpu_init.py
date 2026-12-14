"""Unit tests for fused Triton optimizers, host-offload FP32-master AdamW, GPU Dual-SVID, FP8 dequant, and FSDP helpers."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fp8_dequant as f8  # noqa: E402
import gpu_init as gi  # noqa: E402
import granite_moe as gm  # noqa: E402
import littlebit as lb  # noqa: E402
import memory_model as mm  # noqa: E402
import offload_opt as oo  # noqa: E402
import qat_dist as qd  # noqa: E402
import qat_opt as qo  # noqa: E402
import triton_opt as to  # noqa: E402


class TestGPUInit(unittest.TestCase):
    def test_matrix_parity_cpu_and_gpu(self):
        torch.manual_seed(0)
        w = torch.randn(128, 96, dtype=torch.float32)
        ref = lb.factorize(w.numpy(), 48, residual=True, latent=True)
        ref_rec = lb.dense_from_factors(ref, residual=True)
        ref_err = float(np.linalg.norm(w.numpy() - ref_rec) / np.linalg.norm(w.numpy()))

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        got = gi.factorize_matrix_gpu(w, 48, residual=True, latent=True, device=dev)
        got_rec = lb.dense_from_factors(got, residual=True)
        got_err = float(np.linalg.norm(w.numpy() - got_rec) / np.linalg.norm(w.numpy()))
        self.assertLess(abs(ref_err - got_err), 5e-3)

    def test_expert_stack_parity_and_lowrank(self):
        torch.manual_seed(1)
        w = torch.randn(4, 128, 96, dtype=torch.float32)
        ref = gm.factorize_experts(w.numpy(), 32, residual=True, latent=True, workers=1, device="cpu")
        ref_rec = gm.dense_from_stack(ref, residual=True)
        ref_err = float(np.linalg.norm(w.numpy() - ref_rec) / np.linalg.norm(w.numpy()))

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        got = gi.factorize_experts_gpu(w, 32, residual=True, latent=True, device=dev, chunk=2)
        got_rec = gm.dense_from_stack(got, residual=True)
        got_err = float(np.linalg.norm(w.numpy() - got_rec) / np.linalg.norm(w.numpy()))
        self.assertLess(abs(ref_err - got_err), 5e-3)

        # lowrank mode on larger matrix
        w2 = torch.randn(2, 256, 256, dtype=torch.float32)
        sd_lr = gi.factorize_stack_gpu(w2, 32, residual=False, device=dev, svd_mode="lowrank", svd_extra=32, svd_niter=4)
        self.assertEqual(tuple(sd_lr["pri_u"].shape), (2, 256, 32))
        self.assertNotIn("res_u", sd_lr)


class TestFP8Dequant(unittest.TestCase):
    def test_roundtrip_non_multiple_shape(self):
        torch.manual_seed(2)
        w = torch.randn(200, 300, dtype=torch.float32)
        w_fp8, sc = f8.quantize_fp8(w, block=(128, 128))
        self.assertEqual(w_fp8.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(sc.shape), (2, 3))
        rec = f8.dequant_fp8(w_fp8, sc, block=(128, 128))
        rel_err = float((w - rec).norm() / w.norm())
        self.assertLess(rel_err, 0.05)

    def test_teacher_fp8_block_linear_module(self):
        import teacher as th
        torch.manual_seed(21)
        m = torch.nn.Sequential(torch.nn.Linear(192, 160, bias=False))
        w = m[0].weight.detach().clone()
        w_fp8, sc = f8.quantize_fp8(w, block=(128, 128))
        stats = th.replace_linears_with_fp8_blocks(m, {"0": (w_fp8, sc)}, block_size=128, log=None)
        self.assertEqual(stats["n_packed"], 1)
        self.assertIsInstance(m[0], th.FP8BlockLinear)
        self.assertLess(m[0].weight_bytes, w.numel() * 2)  # ~1 byte/elem vs 2 B/elem BF16
        x = torch.randn(4, 192)
        y_fp8 = m(x)
        y_ref = torch.nn.functional.linear(x, f8.dequant_fp8(w_fp8, sc, block=(128, 128)))
        torch.testing.assert_close(y_fp8, y_ref, rtol=1e-5, atol=1e-5)


class TestOffloadMasterAdamW(unittest.TestCase):
    def test_eliminates_bf16_ulp_deadzone(self):
        # At lr=1e-5 on values around 1.0, naive bf16 update stalls completely; FP32 master accumulates sub-ULP drift.
        torch.manual_seed(3)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        p0 = torch.ones(256, dtype=torch.bfloat16, device=dev)
        p = torch.nn.Parameter(p0.clone())
        opt = oo.OffloadMasterAdamW(
            [{"params": [p], "lr": 1e-4, "cpu_state": True, "fp32_master": True, "bf16_moments": True, "cautious": True}],
        )
        for _ in range(80):
            p.grad = torch.ones_like(p)
            opt.step()
        # 80 steps * 1e-4 = 0.008 -> must move past 1.0 - 0.0078125 (bf16 ULP at 1.0 is 0.0078125)
        self.assertLess(float(p.detach().float().mean()), 0.995)
        self.assertGreater(opt.state_bytes(), 0)


class TestTritonOptimizers(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available() and to.HAS_TRITON, "Requires CUDA/ROCm GPU + Triton")
    def test_fused_cautious_modes_and_checkpoint_roundtrip(self):
        for mode in ("c_adamw_bf16", "c_adamw8bit", "c_zipsr4"):
            torch.manual_seed(4)
            target = torch.randn(512, device="cuda", dtype=torch.float32)
            p = torch.nn.Parameter(torch.zeros(512, device="cuda", dtype=torch.bfloat16))
            opt = to.FusedCautiousOpt([p], mode=mode, lr=2e-2, block=128, seed=7)
            loss0 = float((p.detach().float() - target).pow(2).mean())
            for _ in range(40):
                opt.zero_grad(set_to_none=True)
                loss = (p.float() - target).pow(2).mean()
                loss.backward()
                opt.step()
            loss1 = float((p.detach().float() - target).pow(2).mean())
            self.assertLess(loss1, loss0 * 0.25, f"{mode} failed to converge: {loss0:.4f} -> {loss1:.4f}")

            # Verify state_flat / load_state_flat round-trip
            fqn_of = {p: "w"}
            flat = opt.state_flat(fqn_of)
            opt2 = to.FusedCautiousOpt([p], mode=mode, lr=2e-2, block=128, seed=7)
            opt2.load_state_flat(flat, {"w": p})
            self.assertEqual(opt.state_bytes(), opt2.state_bytes())

    @unittest.skipUnless(torch.cuda.is_available() and to.HAS_TRITON, "Requires CUDA/ROCm GPU + Triton")
    def test_lbopt_triton_dispatch_matches_eager_trajectory(self):
        for rule in ("adamw", "adamw8bit", "adamw4bit"):
            torch.manual_seed(5)
            target = torch.randn(256, device="cuda", dtype=torch.float32)
            pe = torch.nn.Parameter(torch.zeros(256, device="cuda", dtype=torch.float32))
            pt = torch.nn.Parameter(torch.zeros(256, device="cuda", dtype=torch.float32))
            oe = qo.LBOpt([dict(params=[pe], rule=rule, lr=2e-2, cautious=True)], seed=11, block=128, use_triton=False)
            ot = qo.LBOpt([dict(params=[pt], rule=rule, lr=2e-2, cautious=True)], seed=11, block=128, use_triton=True)
            for _ in range(25):
                for p, o in ((pe, oe), (pt, ot)):
                    o.zero_grad(set_to_none=True)
                    ((p - target) ** 2).mean().backward()
                    o.step()
            cos = float(torch.nn.functional.cosine_similarity(pe.detach(), pt.detach(), dim=0))
            self.assertGreater(cos, 0.99, f"{rule} Triton vs eager diverged: cos={cos:.4f}")


class TestQatDistHelpersAndMemoryModel(unittest.TestCase):
    def test_cpu_mmap_embedding_and_missing_keys_guard(self):
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = torch.nn.Embedding(64, 16)

        m = TinyModel()
        with tempfile.TemporaryDirectory() as td:
            tables = qd.prepare_cpu_mmap_tables(m, lambda n, mod: isinstance(mod, torch.nn.Embedding), td)
            self.assertIn("emb", tables)
            wrap = qd.CpuMmapEmbedding(tables["emb"])
            # Must not register any parameters or buffers (invisible to FSDP)
            self.assertEqual(len(list(wrap.parameters())), 0)
            self.assertEqual(len(list(wrap.buffers())), 0)
            idx = torch.tensor([1, 5, 10])
            out = wrap(idx)
            ref = torch.nn.functional.embedding(idx, m.emb.weight.detach().to(torch.bfloat16))
            self.assertTrue(torch.equal(out, ref))

        qd.assert_no_missing_non_expert_keys(["model.layers.3.mlp.experts.0.gate_proj.weight"])
        with self.assertRaises(RuntimeError):
            qd.assert_no_missing_non_expert_keys(["model.layers.3.attn_hc.scale"])

    def test_moe_stage_memory_ordering(self):
        kw = dict(n_moe_layers=42, n_experts=288, hidden_size=4096, moe_intermediate=2048, bpw=1.5, ep_world=8)
        m_t2a = mm.moe_stage_memory(active_layers=0, optimizer="adamw8bit", **kw)
        m_t2b_4 = mm.moe_stage_memory(active_layers=6, optimizer="adamw4bit", **kw)
        m_t2b_8 = mm.moe_stage_memory(active_layers=6, optimizer="adamw8bit", **kw)
        m_t2b_32 = mm.moe_stage_memory(active_layers=6, optimizer="adamw", **kw)
        self.assertLess(m_t2a["per_rank_gib"], m_t2b_4["per_rank_gib"])
        self.assertLess(m_t2b_4["per_rank_gib"], m_t2b_8["per_rank_gib"])
        self.assertLess(m_t2b_8["per_rank_gib"], m_t2b_32["per_rank_gib"])


if __name__ == "__main__":
    unittest.main()
