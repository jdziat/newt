"""Comprehensive unit and end-to-end tests for advanced QAT techniques (Items 1-8):
  1. Activation-Aware / Whitened Dual-SVID Init (ASVD diag + SVD-LLM Cholesky)
  2. Fused Chunked lm_head Linear + Top-K KL / CE (CCE/Liger pattern)
  3. Cautious Lion 4-bit / 8-bit / BF16 Optimizers (0.52 / 1.02 / 2.00 B/p, Triton + eager)
  4. QuEST Trust-Region Gradient Estimator + FWHT & RMSNorm Offline Rotation Folding
  5. Skewed Forward/Reverse KL & Generalized JSD
  6. Tier 2 Cross-Expert Shared Basis + Expert Residuals (Python + GGUF repack)
  7. Expert-Frequency-Weighted Per-Expert RCO (block-separable per-layer & global)
  8. Activation-Offloaded Gradient Checkpointing + Router-Logit Preservation Loss
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_LB_DIR = str(Path(__file__).resolve().parent)
if _LB_DIR not in sys.path:
    sys.path.insert(0, _LB_DIR)
_GGUF_PY = str(Path(__file__).resolve().parents[2] / "gguf-py")
if _GGUF_PY not in sys.path:
    sys.path.insert(0, _GGUF_PY)

import act_offload as ao  # noqa: E402
import fused_losses as fl  # noqa: E402
import gguf  # noqa: E402
import glm53_moe  # noqa: E402
import gpu_init as gi  # noqa: E402
import gsq_rco as gr  # noqa: E402
import qat_opt as qo  # noqa: E402
import quest_hadamard as qh  # noqa: E402
import qwen4_moe  # noqa: E402
import triton_opt as to  # noqa: E402
from moe_pipeline.adapters import SyntheticMoEAdapter  # noqa: E402
from moe_pipeline.stage1 import run_stage1  # noqa: E402
from moe_pipeline.stage2 import run_cache_teacher, run_train_e2e  # noqa: E402


class TestWhitenedDualSVID(unittest.TestCase):
    def test_asvd_diag_and_cholesky_svd_llm_beat_unweighted_output_error(self):
        torch.manual_seed(7)
        E, d_out, d_in, r = 2, 64, 48, 16
        w = torch.randn(E, d_out, d_in) * 0.1

        # Strongly anisotropic + correlated activations
        u_basis = torch.linalg.qr(torch.randn(d_in, d_in))[0]
        eig_sqrt = torch.cat([torch.full((8,), 12.0), torch.full((d_in - 8,), 0.15)])
        x_cal = torch.randn(128, d_in) * eig_sqrt
        x_corr = x_cal @ u_basis.T  # correlated covariance H = U diag(eig) U^T

        def output_err(sd, x):
            rec = gi.dense_from_factors_gpu(
                {"u_lat": sd["pri_u"], "v_lat": sd["pri_v"], "h": sd["pri_h"], "g": sd["pri_g"], "l": sd["pri_l"]}
            )
            if "res_u" in sd:
                rec = rec + gi.dense_from_factors_gpu(
                    {"u_lat": sd["res_u"], "v_lat": sd["res_v"], "h": sd["res_h"], "g": sd["res_g"], "l": sd["res_l"]}
                )
            y_ref = torch.einsum("eok,nk->eno", w, x)
            y_hat = torch.einsum("eok,nk->eno", rec, x)
            return float((y_ref - y_hat).norm() / y_ref.norm())

        # 1. ASVD / AWQ diagonal on axis-aligned anisotropic activations
        sd_plain = gi.factorize_stack_gpu(w, r, residual=True, device="cpu", round_f16=False)
        rms = x_cal.pow(2).mean(dim=0).sqrt()
        sd_diag = gi.factorize_stack_gpu(w, r, residual=True, device="cpu", round_f16=False, act_rms=rms, act_alpha=1.0)
        self.assertLess(output_err(sd_diag, x_cal), output_err(sd_plain, x_cal))

        # 2. Cholesky SVD-LLM / IO-SVD on rotated correlated activations (non-diagonal H)
        L = gi.compute_whiten_chol(x_corr, damp=1e-4)
        sd_chol = gi.factorize_stack_gpu(w, r, residual=True, device="cpu", round_f16=False, whiten_chol=L, refine_hg=2)
        self.assertLess(output_err(sd_chol, x_corr), output_err(sd_plain, x_corr))

        # 3. Rank-deficient / singular activation batch handled cleanly via adaptive damping
        x_sing = torch.randn(4, d_in)
        L_sing = gi.compute_whiten_chol(x_sing, damp=1e-6)
        self.assertTrue(torch.isfinite(L_sing).all())

    def test_compute_expert_act_stats_diag_and_cholesky(self):
        torch.manual_seed(1)
        x = torch.randn(4, 16, 32)
        idx = torch.randint(0, 4, (4, 16, 2))
        gu = torch.randn(2, 32, 32) * 0.1
        g_rms, d_rms = gi.compute_expert_act_stats(x, idx, 0, 2, mode="diag", gu_local=gu)
        self.assertEqual(g_rms.shape, (2, 32))
        self.assertEqual(d_rms.shape, (2, 16))
        g_ch, d_ch = gi.compute_expert_act_stats(x, idx, 0, 2, mode="cholesky", gu_local=gu)
        self.assertEqual(g_ch.shape, (2, 32, 32))
        self.assertEqual(d_ch.shape, (2, 16, 16))


class TestFusedChunkedLMHeadAndDivergences(unittest.TestCase):
    def test_all_divergences_zero_at_match_and_chunked_parity(self):
        torch.manual_seed(3)
        N, H, V, K = 23, 32, 97, 16  # prime N and V to test uneven chunks
        h_base = torch.randn(N, H)
        w_base = torch.randn(V, H) * 0.2
        b_base = torch.randn(V) * 0.05
        t_logits = torch.randn(N, V) * 1.5
        logp_t = F.log_softmax(t_logits, dim=-1)
        t_vals, t_idx = torch.topk(logp_t, k=K, dim=-1)
        targets = torch.randint(0, V, (N,))

        for lt in fl.LOSS_TYPES:
            # Zero at exact match
            d0 = fl.topk_divergence_loss(t_logits, t_idx, t_vals, loss_type=lt)
            self.assertLess(abs(float(d0.item())), 1e-4, f"{lt} not ~0 at match: {d0}")
            d1 = fl.topk_divergence_loss(t_logits + 0.5 * torch.randn_like(t_logits), t_idx, t_vals, loss_type=lt)
            self.assertGreater(float(d1.item()), 1e-3, f"{lt} did not increase on perturbation")
            f0 = fl.full_vocab_divergence_loss(t_logits, t_logits, loss_type=lt)
            self.assertLess(abs(float(f0.item())), 1e-5)

            # Exact forward & backward gradient parity between chunked lm_head (chunk=7) and naive full [N, V]
            h1 = h_base.clone().requires_grad_(True)
            w1 = w_base.clone().requires_grad_(True)
            b1 = b_base.clone().requires_grad_(True)
            logits_full = F.linear(h1, w1, b1)
            div_ref = fl.topk_divergence_loss(logits_full, t_idx, t_vals, loss_type=lt)
            ce_ref = F.cross_entropy(logits_full, targets)
            loss_ref = 0.85 * div_ref + 0.15 * ce_ref
            loss_ref.backward()

            h2 = h_base.clone().requires_grad_(True)
            w2 = w_base.clone().requires_grad_(True)
            b2 = b_base.clone().requires_grad_(True)
            loss_ch, div_ch, ce_ch = fl.chunked_lm_head_topk_loss(
                h2, w2, t_idx, t_vals, targets=targets, lm_head_bias=b2,
                ce_weight=0.15, loss_type=lt, chunk_size=7,
            )
            loss_ch.backward()

            torch.testing.assert_close(loss_ch.detach(), loss_ref.detach(), rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(div_ch.detach(), div_ref.detach(), rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(ce_ch.detach(), ce_ref.detach(), rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(h2.grad, h1.grad, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(w2.grad, w1.grad, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(b2.grad, b1.grad, rtol=1e-4, atol=1e-5)


class TestCautiousLion(unittest.TestCase):
    def test_eager_lion_4bit_8bit_budgets_cautious_and_convergence(self):
        for rule, max_bpp in (("lion", 4.1), ("lion8bit", 1.06), ("lion4bit", 0.56)):
            torch.manual_seed(0)
            p = nn.Parameter(torch.randn(512, dtype=torch.bfloat16))
            target = torch.zeros(512, dtype=torch.float32)
            opt = qo.LBOpt([dict(params=[p], rule=rule, lr=5e-2, cautious=True, sr_bf16=True)],
                           lr=5e-2, block=128, seed=7, use_triton=False)
            loss0 = float((p.detach().float() - target).pow(2).mean())
            for _ in range(40):
                opt.zero_grad()
                loss = (p.float() - target).pow(2).mean()
                loss.backward()
                opt.step()
            loss1 = float((p.detach().float() - target).pow(2).mean())
            bpp = qo.state_bytes(opt) / p.numel()
            self.assertLessEqual(bpp, max_bpp, f"{rule}: bpp={bpp:.3f} > {max_bpp}")
            self.assertLess(loss1, loss0 * 0.25, f"{rule} failed to converge ({loss0:.4f} -> {loss1:.4f})")

        # Cautious mask zeroes misaligned momentum step on lion4bit
        p = nn.Parameter(torch.ones(128, dtype=torch.float32))
        opt = qo.LBOpt([dict(params=[p], rule="lion4bit", lr=0.1, betas=(0.95, 0.99), cautious=True)],
                       lr=0.1, block=128, seed=1, use_triton=False)
        p.grad = torch.ones_like(p)
        opt.step()
        after1 = p.detach().clone()
        p.grad = torch.full_like(p, -1e-4)  # m > 0, g < 0 -> interp > 0 -> upd=+1, upd*g < 0 -> masked to 0
        opt.step()
        torch.testing.assert_close(p.detach(), after1, rtol=0.0, atol=0.0)

    @unittest.skipUnless(torch.cuda.is_available() and to.HAS_TRITON, "Requires CUDA/ROCm GPU + Triton")
    def test_triton_cautious_lion_modes_budgets_and_convergence(self):
        for mode, max_bpp in (("c_lion_bf16", 2.05), ("c_lion8bit", 1.06), ("c_lion4bit", 0.56)):
            torch.manual_seed(4)
            target = torch.randn(512, device="cuda", dtype=torch.float32)
            p = nn.Parameter(torch.zeros(512, device="cuda", dtype=torch.bfloat16))
            opt = to.FusedCautiousOpt([p], mode=mode, lr=5e-2, block=128, seed=7)
            loss0 = float((p.detach().float() - target).pow(2).mean())
            for _ in range(40):
                opt.zero_grad(set_to_none=True)
                loss = (p.float() - target).pow(2).mean()
                loss.backward()
                opt.step()
            loss1 = float((p.detach().float() - target).pow(2).mean())
            bpp = opt.state_bytes() / p.numel()
            self.assertLessEqual(bpp, max_bpp, f"{mode}: bpp={bpp:.3f} > {max_bpp}")
            self.assertLess(loss1, loss0 * 0.25, f"{mode} failed to converge ({loss0:.4f} -> {loss1:.4f})")


class TestQuESTAndHadamard(unittest.TestCase):
    def test_quest_trust_sign_masks_outliers_and_passes_inliers(self):
        # Row with inliers around +-1.0 and extreme outlier at +20.0
        vals = torch.tensor([[1.0, -1.0, 0.8, -0.8, 1.1, -1.1, 0.9, 20.0]], dtype=torch.float32, requires_grad=True)
        y = qh.QuestTrustSign.apply(vals, 0.0, 0.0, 1.5)
        self.assertTrue(torch.all((y == 1.0) | (y == -1.0)))
        y.sum().backward()
        # Outlier at index 7 has |20/s - 1| >> 1.5 -> gradient strictly 0
        self.assertEqual(float(vals.grad[0, 7].item()), 0.0)
        # Inliers near boundary have non-zero gradients
        self.assertGreater(float(vals.grad[0, 0].abs().item()), 0.0)

    def test_fwht_orthogonality_and_rmsnorm_offline_folding(self):
        torch.manual_seed(9)
        for d in (64, 128, 192):  # 192 tests block-diagonal power-of-2 divisor (64)
            x = torch.randn(5, d)
            y = qh.fwht(x)
            x_rec = qh.fwht(y)
            torch.testing.assert_close(x_rec, x, rtol=1e-5, atol=1e-5)

            signs = qh.rademacher_signs(d, seed=42)
            w = torch.randn(32, d)
            w_rot = qh.hadamard_rotate_weight_in(w, signs=signs)
            x_rot = qh.hadamard_transform_input(x, signs=signs)
            torch.testing.assert_close(F.linear(x_rot, w_rot), F.linear(x, w), rtol=1e-4, atol=1e-4)

        # Offline SpinQuant/QuaRot RMSNorm pair folding: W_prev -> RMSNorm(gamma) -> [W_q, W_k]
        d = 64
        x = torch.randn(4, d)
        w_prev = torch.randn(d, d) * 0.2
        gamma = torch.rand(d) + 0.5
        w_q = torch.randn(32, d) * 0.2
        w_k = torch.randn(16, d) * 0.2

        def rmsnorm(t, g, eps=1e-6):
            return t * torch.rsqrt(t.pow(2).mean(dim=-1, keepdim=True) + eps) * g

        h_ref = rmsnorm(F.linear(x, w_prev), gamma)
        q_ref = F.linear(h_ref, w_q)
        k_ref = F.linear(h_ref, w_k)

        signs = qh.rademacher_signs(d, seed=11)
        w_prev_r, gamma_ones, [w_q_r, w_k_r] = qh.fold_hadamard_rmsnorm_pair(w_prev, gamma, [w_q, w_k], signs=signs)
        h_rot = rmsnorm(F.linear(x, w_prev_r), gamma_ones)
        torch.testing.assert_close(F.linear(h_rot, w_q_r), q_ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(F.linear(h_rot, w_k_r), k_ref, rtol=1e-4, atol=1e-4)


class TestSharedBasisAndPerExpertRCO(unittest.TestCase):
    def test_shared_basis_reduces_error_on_correlated_experts(self):
        torch.manual_seed(5)
        E, d_out, d_in = 8, 64, 48
        # Structured shared subspace (rank 12) + per-expert variation (realistic MoE redundancy)
        w_common = (torch.randn(d_out, 12) @ torch.randn(12, d_in)) * 0.2
        alphas = torch.linspace(0.5, 1.5, E)
        w = alphas.view(E, 1, 1) * w_common.unsqueeze(0) + torch.randn(E, d_out, d_in) * 0.05

        sd_ind = gi.factorize_stack_gpu(w, rank=4, residual=False, device="cpu", round_f16=False)
        rec_ind = gi.dense_from_factors_gpu(
            {"u_lat": sd_ind["pri_u"], "v_lat": sd_ind["pri_v"], "h": sd_ind["pri_h"], "g": sd_ind["pri_g"], "l": sd_ind["pri_l"]}
        )
        err_ind = float((w - rec_ind).norm() / w.norm())

        sd_sh = gi.factorize_stack_shared_basis_gpu(w, rank=4, shared_rank=16, residual=False, device="cpu", round_f16=False)
        rec_exp = gi.dense_from_factors_gpu(
            {"u_lat": sd_sh["pri_u"], "v_lat": sd_sh["pri_v"], "h": sd_sh["pri_h"], "g": sd_sh["pri_g"], "l": sd_sh["pri_l"]}
        )
        rec_base = gi.dense_from_factors_gpu({
            "u_lat": sd_sh["shared_u"].unsqueeze(0),
            "v_lat": sd_sh["shared_v"].unsqueeze(0),
            "h": sd_sh["shared_h"].unsqueeze(0),
            "g": sd_sh["shared_g"].unsqueeze(0),
            "l": sd_sh["shared_l"].unsqueeze(0),
        })[0]
        rec_sh = rec_exp + sd_sh["shared_alpha"].view(E, 1, 1) * rec_base.unsqueeze(0)
        err_sh = float((w - rec_sh).norm() / w.norm())
        self.assertLess(err_sh, err_ind * 0.80, f"shared basis err {err_sh:.4f} did not beat independent {err_ind:.4f}")

    def test_frequency_weighted_per_expert_rco_global_and_per_layer(self):
        tiers = [0.0, 0.5, 1.0, 1.5, 2.0]
        base_err = torch.tensor([2.0, 1.0, 0.5, 0.25, 0.1])
        sens = base_err.view(1, 1, 5).expand(2, 8, 5).clone()
        # Power-law skewed frequencies: experts 0,1 are 100x hotter than 6,7
        freq = torch.tensor([
            [100.0, 100.0, 40.0, 40.0, 5.0, 5.0, 1.0, 1.0],
            [1.0, 1.0, 5.0, 5.0, 40.0, 40.0, 100.0, 100.0],
        ])
        for per_layer in (True, False):
            sched, info = gr.solve_rco_per_expert_bpw(
                sens, tiers, avg_bpw_budget=1.0, expert_freq=freq, per_layer_budget=per_layer, steps=200,
            )
            self.assertLessEqual(info["avg_bpw"], 1.0 + 1e-5)
            # Layer 0 hot experts (0,1) > cold experts (6,7); Layer 1 reversed
            self.assertGreater(sched[0][0], sched[0][7])
            self.assertGreater(sched[1][7], sched[1][0])
            if per_layer:
                for l in (0, 1):
                    self.assertLessEqual(sum(sched[l]) / 8.0, 1.0 + 1e-5)

        # CLI round-trip
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sp, fp, op = td_p / "sens.pt", td_p / "freq.pt", td_p / "exp_bpw.json"
            torch.save(sens, sp)
            torch.save(freq, fp)
            gr.main(["solve-expert-bpw", "--sensitivities", str(sp), "--freq", str(fp),
                     "--tiers", "0.0,0.5,1.0,1.5,2.0", "--budget", "1.0", "--per-layer", "--out", str(op)])
            loaded = gr.load_expert_bpw_schedule(op)
            self.assertEqual(sorted(loaded.keys()), [0, 1])
            self.assertGreater(loaded[0][0], loaded[0][7])


class TestActivationOffloadRouterKLAndEndToEnd(unittest.TestCase):
    def test_activation_offload_exact_gradients(self):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(0)
        net1 = nn.Sequential(nn.Linear(128, 256), nn.SiLU(), nn.Linear(256, 128)).to(dev)
        net2 = nn.Sequential(nn.Linear(128, 256), nn.SiLU(), nn.Linear(256, 128)).to(dev)
        net2.load_state_dict(net1.state_dict())
        x = torch.randn(32, 128, device=dev)

        y1 = net1(x)
        y1.pow(2).mean().backward()

        ctx = ao.ActivationOffloadContext.for_model(net2, enabled=True, min_bytes=64)
        with ctx:
            y2 = net2(x)
        y2.pow(2).mean().backward()

        for p1, p2 in zip(net1.parameters(), net2.parameters()):
            torch.testing.assert_close(p2.grad, p1.grad, rtol=1e-5, atol=1e-6)
        if dev.type == "cuda":
            self.assertGreater(ctx.stats["n_offloaded"], 0)
            self.assertEqual(ctx.stats["n_restored"], ctx.stats["n_offloaded"])

    def test_full_end_to_end_stage1_stage2_repack_all_8_features(self):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            model_dir = SyntheticMoEAdapter.create_fixture(
                td_p / "model", seed=11, vocab=128, hidden=64, inter=32, n_layers=2, n_experts=4, top_k=2,
            )
            torch.manual_seed(12)
            train_ids = torch.randint(0, 128, (8, 32), dtype=torch.int32)
            eval_by_dom = {"code": torch.randint(0, 128, (4, 32), dtype=torch.int32)}
            corpus_pt, eval_pt = td_p / "train.pt", td_p / "eval.pt"
            torch.save(train_ids, corpus_pt)
            torch.save(eval_by_dom, eval_pt)

            # Per-expert RCO BPW schedule
            exp_bpw_p = td_p / "exp_bpw.json"
            gr.save_expert_bpw_schedule({0: [2.0, 2.0, 1.0, 1.0], 1: [1.0, 2.0, 2.0, 1.0]}, exp_bpw_p)

            adapter = SyntheticMoEAdapter()
            lat_dir = td_p / "latents"
            # Stage 1: Cholesky whitening + Shared Basis (rank=8) + QuEST trust + GSQ + Cautious Lion 4-bit + per-expert RCO
            s1_res = run_stage1(
                adapter, model_dir=str(model_dir), corpus_path=str(corpus_pt), out_dir=td_p / "s1",
                bpw=2.0, residual=True, cal_seqs=8, steps=12, batch_tokens=128,
                optimizer="c_lion4bit", lr=5e-3, scale_lr=2e-3, block=32,
                save_latents_dir=str(lat_dir),
                init_whiten="cholesky", whiten_damp=1e-3, refine_hg=2,
                gsq_anneal=True, trust_radius=1.5, shared_rank=8,
                expert_bpw_schedule=str(exp_bpw_p),
                device=dev, log=lambda *a, **kw: None,
            )
            self.assertTrue(Path(s1_res["artifact"]).exists())

            # Stage 2 cache-teacher WITH router logit caching
            topk_dir = td_p / "topk"
            run_cache_teacher(
                adapter, model_dir=str(model_dir), corpus_path=str(corpus_pt), eval_corpus_path=str(eval_pt),
                out_dir=topk_dir, topk=32, n_seqs=8, shard_sz=4, cache_router_logits=True,
                device=dev, log=lambda *a, **kw: None,
            )
            sh0 = torch.load(topk_dir / "topk_shard_000.pt", map_location="cpu", weights_only=True)
            self.assertIn("router_logits", sh0)

            # Stage 2 train-e2e WITH chunked lm_head + JSD + Cautious Lion 8-bit + QuEST + GSQ + activation offload + router KL
            s2_art = td_p / "stage2_all8.safetensors"
            r2 = run_train_e2e(
                adapter, model_dir=str(model_dir), artifact_path=s1_res["artifact"],
                topk_dir=str(topk_dir), out_path=s2_art, eval_corpus_path=str(eval_pt),
                latents_dir=str(lat_dir), window_start=0, window_end=1,
                steps=6, grad_accum=2, micro_batch=2, optimizer="c_lion8bit",
                lr=2e-3, scale_lr=2e-3, ce_weight=0.1,
                loss_type="jsd", jsd_beta=0.5, chunked_lm_head=True, lm_head_chunk_size=19,
                gsq_anneal=True, trust_radius=1.5,
                offload_activations=True, offload_min_mb=0.001, router_kl_weight=0.1,
                block=32, device=dev, log=lambda *a, **kw: None,
            )
            self.assertTrue(s2_art.exists())
            self.assertLess(r2["kl_last"], 10.0)

            # Verify GGUF repack emits lb_shared tensors + shared_rank KV cleanly on both qwen4exp and glm-dsa
            for arch, mod in (("qwen4exp", qwen4_moe), ("glm-dsa", glm53_moe)):
                t_gguf = td_p / f"teacher_{arch}.gguf"
                o_gguf = td_p / f"out_{arch}.gguf"
                w = gguf.GGUFWriter(str(t_gguf), arch)
                w.add_uint32(f"{arch}.block_count", 2)
                w.add_uint32(f"{arch}.expert_count", 4)
                for L in (0, 1):
                    w.add_tensor(f"blk.{L}.ffn_gate_inp.weight", np.zeros((4, 64), dtype=np.float32))
                    w.add_tensor(f"blk.{L}.ffn_gate_exps.weight", np.zeros((4, 32, 64), dtype=np.float32))
                    w.add_tensor(f"blk.{L}.ffn_up_exps.weight", np.zeros((4, 32, 64), dtype=np.float32))
                    w.add_tensor(f"blk.{L}.ffn_down_exps.weight", np.zeros((4, 64, 32), dtype=np.float32))
                w.write_header_to_file()
                w.write_kv_data_to_file()
                w.write_tensors_to_file()
                w.close()

                mod.repack(str(s2_art), str(t_gguf), str(o_gguf), log=lambda *a, **kw: None)
                rd = gguf.GGUFReader(str(o_gguf))
                names = {t.name for t in rd.tensors}
                self.assertIn("blk.0.ffn_gate_exps.weight.lb_shared.u_sign", names)
                self.assertIn("blk.0.ffn_gate_exps.weight.lb_shared.alpha", names)
                self.assertIn("blk.1.ffn_down_exps.weight.lb_shared.u_sign", names)
                self.assertEqual(int(rd.get_field("littlebit.blk.0.ffn_down_exps.weight.shared_rank").contents()), 8)


if __name__ == "__main__":
    unittest.main()
