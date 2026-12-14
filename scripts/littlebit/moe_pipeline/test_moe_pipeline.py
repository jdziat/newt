"""End-to-end integration test for the unified two-stage decoupled MoE LittleBit QAT pipeline.

Runs on a tiny 2-layer 4-expert synthetic MoE (`$0`, ~3 seconds on CPU or GPU):
  1. Stage 1: dual-stream error-compensating layerwise QAT with `c_adamw8bit` + continuous BF16 latent save
  2. Stage 2 `cache-teacher`: caches exact Top-K teacher log-probs + held-out per-domain NLL
  3. Stage 2 Tier 2A: all-layer packed-sign FP32 scale calibration via `topk_tail_kl_loss`
  4. Stage 2 Tier 2B: sliding-window `[1..1]` latent polish with `c_zipsr4` resuming continuous Stage-1 BF16 latents
  5. Verifies the exported `lb-inkling-experts-v1` artifact is directly readable by both `qwen4_moe` and `glm53_moe` repackers
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

_LB_DIR = str(Path(__file__).resolve().parents[1])
if _LB_DIR not in sys.path:
    sys.path.insert(0, _LB_DIR)

import glm53_moe  # noqa: E402
import gsq_rco as gr  # noqa: E402
import qwen4_moe  # noqa: E402
from moe_pipeline.adapters import SyntheticMoEAdapter  # noqa: E402
from moe_pipeline.common import (  # noqa: E402
    EPShardedTQ158Experts,
    SignFlipTracker,
    apply_outlier_channel_split,
    compute_outlier_split_indices,
    q4k_roundtrip_tensor,
    topk_tail_kl_loss,
)
from moe_pipeline.stage1 import build_arg_parser as build_stage1_parser, run_stage1  # noqa: E402
from moe_pipeline.stage2 import (  # noqa: E402
    build_arg_parser as build_stage2_parser,
    expanded_teacher_topk,
    rco_safe_router_kl_loss,
    resolve_stop_token_ids,
    rotate_periodic_checkpoints,
    run_cache_teacher,
    run_train_e2e,
    weighted_chunked_lm_head_topk_loss,
    weighted_topk_divergence_loss,
)


class TestTwoStageMoEPipeline(unittest.TestCase):
    def test_topk_tail_kl_exact_zero_when_identical(self):
        torch.manual_seed(0)
        logits = torch.randn(16, 128)
        logp = torch.nn.functional.log_softmax(logits, dim=-1)
        vals, idx = torch.topk(logp, k=32, dim=-1)
        kl = topk_tail_kl_loss(logits, idx, vals)
        self.assertLess(abs(float(kl.item())), 1e-5)

        kl_diff = topk_tail_kl_loss(logits + 0.5 * torch.randn_like(logits), idx, vals)
        self.assertGreater(float(kl_diff.item()), 1e-3)

    def test_stage1_to_stage2_tier2a_and_tier2b_with_continuous_latents(self):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            model_dir = SyntheticMoEAdapter.create_fixture(td_p / "model", seed=0, vocab=128, hidden=64, inter=32, n_layers=2, n_experts=4, top_k=2)

            torch.manual_seed(1)
            train_ids = torch.randint(0, 128, (8, 32), dtype=torch.int32)
            eval_by_dom = {
                "code": torch.randint(0, 128, (4, 32), dtype=torch.int32),
                "prose": torch.randint(0, 128, (4, 32), dtype=torch.int32),
            }
            corpus_pt = td_p / "train.pt"
            eval_pt = td_p / "eval.pt"
            torch.save(train_ids, corpus_pt)
            torch.save(eval_by_dom, eval_pt)

            adapter = SyntheticMoEAdapter()
            lat_dir = td_p / "stage1_latents"

            # 1. Stage 1: layer-by-layer error-compensating QAT + save continuous BF16 latents
            s1_res = run_stage1(
                adapter, model_dir=str(model_dir), corpus_path=str(corpus_pt), out_dir=td_p / "s1",
                bpw=2.0, residual=True, cal_seqs=8, steps=20, batch_tokens=128,
                optimizer="c_adamw8bit", lr=2e-3, scale_lr=2e-3, block=32,
                save_latents_dir=str(lat_dir), device=dev, log=lambda *a, **kw: None,
            )
            self.assertTrue(Path(s1_res["artifact"]).exists())
            self.assertTrue((lat_dir / "latents_L00.safetensors").exists())
            self.assertTrue((lat_dir / "latents_L01.safetensors").exists())
            for lkey in ("L00", "L01"):
                m = s1_res["metrics"][lkey]
                self.assertGreater(m["cos1"], m["cos0"], f"Stage 1 {lkey} did not improve cosine: {m}")

            # 2. Stage 2 Pass 0: cache Top-32 teacher logits
            topk_dir = td_p / "topk"
            t_res = run_cache_teacher(
                adapter, model_dir=str(model_dir), corpus_path=str(corpus_pt), eval_corpus_path=str(eval_pt),
                out_dir=topk_dir, topk=32, n_seqs=8, shard_sz=4, device=dev, log=lambda *a, **kw: None,
            )
            self.assertEqual(t_res["n_shards"], 2)
            self.assertIn("code", t_res["teacher_eval"])
            self.assertIn("prose", t_res["teacher_eval"])

            # 3. Stage 2 Tier 2A: all-layer packed-sign scale calibration
            t2a_art = td_p / "stage2a.safetensors"
            r2a = run_train_e2e(
                adapter, model_dir=str(model_dir), artifact_path=s1_res["artifact"],
                topk_dir=str(topk_dir), out_path=t2a_art, eval_corpus_path=str(eval_pt),
                window_start=-1, window_end=-1, steps=10, grad_accum=2, micro_batch=2,
                scale_lr=2e-3, ce_weight=0.05, device=dev, log=lambda *a, **kw: None,
            )
            self.assertTrue(t2a_art.exists())
            self.assertTrue(os.path.isfile(str(t2a_art)))
            self.assertLess(r2a["kl_last"], 10.0)

            # 4. Stage 2 Tier 2B: sliding-window L1..L1 resuming continuous Stage-1 BF16 latents + c_zipsr4
            t2b_art = td_p / "stage2b.safetensors"
            logs = []
            r2b = run_train_e2e(
                adapter, model_dir=str(model_dir), artifact_path=str(t2a_art),
                topk_dir=str(topk_dir), out_path=t2b_art, eval_corpus_path=str(eval_pt),
                latents_dir=str(lat_dir), window_start=1, window_end=1,
                steps=8, grad_accum=2, micro_batch=2, optimizer="c_zipsr4",
                lr=2e-3, scale_lr=2e-3, block=32, device=dev, log=logs.append,
            )
            self.assertTrue(t2b_art.exists())
            self.assertTrue(any("Loaded continuous Stage-1 BF16 latents" in line for line in logs))
            self.assertIn("overall_ppl", r2b["eval1"])

            # 5. Artifact format parity with both llama repackers
            q_stacks = qwen4_moe._artifact_layer_stacks(str(t2b_art))
            g_stacks = glm53_moe._artifact_layer_stacks(str(t2b_art))
            self.assertEqual(sorted(q_stacks.keys()), [0, 1])
            self.assertEqual(sorted(g_stacks.keys()), [0, 1])
            self.assertEqual(q_stacks[0]["gate_up"]["info"]["experts"], 4)

    def test_stage1_and_stage2_with_rco_bpw_schedule_rco_mask_and_gsq(self):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            model_dir = SyntheticMoEAdapter.create_fixture(
                td_p / "model", seed=3, vocab=128, hidden=64, inter=32, n_layers=2, n_experts=4, top_k=2,
            )
            torch.manual_seed(4)
            train_ids = torch.randint(0, 128, (8, 32), dtype=torch.int32)
            eval_by_dom = {"code": torch.randint(0, 128, (4, 32), dtype=torch.int32)}
            corpus_pt, eval_pt = td_p / "train.pt", td_p / "eval.pt"
            torch.save(train_ids, corpus_pt)
            torch.save(eval_by_dom, eval_pt)

            # Build RCO mixed-BPW schedule (L0=1.5, L1=2.5) and RCO expert mask (4 -> 2 kept experts/layer)
            sched_path = td_p / "bpw_schedule.json"
            gr.save_bpw_schedule({0: 1.5, 1: 2.5}, sched_path)
            imp = torch.tensor([[0.1, 0.9, 0.2, 0.8], [0.9, 0.1, 0.8, 0.2]])
            mask, minfo = gr.solve_rco_expert_mask(imp, keep_per_layer=2, steps=120)
            self.assertEqual(minfo["total_kept"], 4)
            mask_path = td_p / "rco_mask.pt"
            gr.save_rco_mask(mask, mask_path, meta=minfo)

            adapter = SyntheticMoEAdapter()
            lat_dir = td_p / "s1_latents"
            s1_res = run_stage1(
                adapter, model_dir=str(model_dir), corpus_path=str(corpus_pt), out_dir=td_p / "s1",
                bpw=2.0, residual=True, cal_seqs=8, steps=15, batch_tokens=128,
                optimizer="c_adamw8bit", lr=2e-3, scale_lr=2e-3, block=32,
                save_latents_dir=str(lat_dir),
                per_expert_weight=0.25, refine_hg=2,
                gsq_anneal=True, gsq_k_start=8.0, gsq_k_end=48.0,
                gsq_noise_start=0.012, gsq_noise_cutoff=0.70,
                rco_mask=str(mask_path), bpw_schedule=str(sched_path),
                device=dev, log=lambda *a, **kw: None,
            )
            q_stacks = qwen4_moe._artifact_layer_stacks(s1_res["artifact"])
            self.assertEqual(q_stacks[0]["gate_up"]["info"]["experts"], 2)
            self.assertEqual(q_stacks[1]["gate_up"]["info"]["experts"], 2)
            self.assertLess(q_stacks[0]["gate_up"]["info"]["rank"], q_stacks[1]["gate_up"]["info"]["rank"])

            # Teacher cache uses unpruned 4-expert teacher; student Stage 2 applies RCO mask + GSQ annealing
            topk_dir = td_p / "topk"
            run_cache_teacher(
                adapter, model_dir=str(model_dir), corpus_path=str(corpus_pt), eval_corpus_path=str(eval_pt),
                out_dir=topk_dir, topk=32, n_seqs=8, shard_sz=4, device=dev, log=lambda *a, **kw: None,
            )
            t2b_art = td_p / "stage2_rco_gsq.safetensors"
            r2b = run_train_e2e(
                adapter, model_dir=str(model_dir), artifact_path=s1_res["artifact"],
                topk_dir=str(topk_dir), out_path=t2b_art, eval_corpus_path=str(eval_pt),
                latents_dir=str(lat_dir), window_start=0, window_end=1,
                steps=8, grad_accum=2, micro_batch=2, optimizer="c_adamw8bit",
                lr=2e-3, scale_lr=2e-3, block=32,
                gsq_anneal=True, gsq_k_start=8.0, gsq_k_end=48.0,
                rco_mask=str(mask_path), device=dev, log=lambda *a, **kw: None,
            )
            self.assertTrue(t2b_art.exists())
            self.assertLess(r2b["kl_last"], 10.0)
            s2_stacks = qwen4_moe._artifact_layer_stacks(str(t2b_art))
            self.assertEqual(s2_stacks[0]["gate_up"]["info"]["experts"], 2)
            self.assertLess(s2_stacks[0]["gate_up"]["info"]["rank"], s2_stacks[1]["gate_up"]["info"]["rank"])

    def test_stage1_only_scheduled_q4k_skip_e8_and_bitcos_pack(self):
        dev = torch.device("cpu")
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            model_dir = SyntheticMoEAdapter.create_fixture(
                td_p / "model", seed=11, vocab=64, hidden=32, inter=16, n_layers=4, n_experts=4, top_k=2,
            )
            torch.manual_seed(12)
            corpus_pt = td_p / "train.pt"
            torch.save(torch.randint(0, 64, (4, 16), dtype=torch.int32), corpus_pt)

            # Schedule only L1 in bpw_schedule; L0=q4k, L1=littlebit (scheduled), L2=e8, L3=skip
            sched_path = td_p / "sched.json"
            gr.save_bpw_schedule({1: 2.0}, sched_path)

            adapter = SyntheticMoEAdapter()
            res = run_stage1(
                adapter, model_dir=str(model_dir), corpus_path=str(corpus_pt), out_dir=td_p / "s1",
                bpw=1.5, residual=True, cal_seqs=4, steps=5, batch_tokens=64,
                optimizer="c_adamw8bit", lr=1e-3, scale_lr=1e-3, block=16,
                bpw_schedule=str(sched_path), only_scheduled_layers=True,
                q4k_layers="0", e8_layers="2", e8_q=4, e8_group_size=16, skip_layers="3",
                device=dev, log=lambda *a, **kw: None,
            )
            self.assertEqual(res["metrics"]["L00"]["format"], "q4_k")
            self.assertEqual(res["metrics"]["L01"]["format"], "littlebit")
            self.assertEqual(res["metrics"]["L02"]["format"], "nestquant_e8_q4")
            self.assertEqual(res["metrics"]["L03"]["format"], "skip")
            self.assertFalse((td_p / "s1" / "packed_L00.safetensors").exists())
            self.assertTrue((td_p / "s1" / "packed_L01.safetensors").exists())
            self.assertTrue((td_p / "s1" / "packed_L02.safetensors").exists())
            self.assertFalse((td_p / "s1" / "packed_L03.safetensors").exists())

            with safe_open(res["artifact"], framework="np") as f:
                md = f.metadata()
                stacks = json.loads(md["stacks"])
                meta = json.loads(md["meta"])
                self.assertEqual(meta["q4k_layers"], [0])
                self.assertEqual(meta["e8_layers"], [2])
                self.assertEqual(meta["skip_layers"], [3])
                self.assertTrue(meta["only_scheduled_layers"])
                self.assertNotIn("model.language_model.layers.0.mlp.experts.gate_up", stacks)
                self.assertIn("model.language_model.layers.1.mlp.experts.gate_up", stacks)
                self.assertIn("model.language_model.layers.2.mlp.experts.gate_up", stacks)
                self.assertEqual(stacks["model.language_model.layers.2.mlp.experts.gate_up"]["format"], "nestquant_e8_q4")
                self.assertNotIn("model.language_model.layers.3.mlp.experts.gate_up", stacks)

            # Verify --bitcos-pack attaches BITCOS tensors + metadata on TQ1_58 layers
            res_tq = run_stage1(
                adapter, model_dir=str(model_dir), corpus_path=str(corpus_pt), out_dir=td_p / "s1_tq",
                quant_format="tq158", tq158_layers="1", only_scheduled_layers=True,
                bitcos_pack=True, se_topk=1, se_quant="q4_k", spqr_ratio=0.05,
                cal_seqs=4, steps=5, batch_tokens=64, optimizer="c_adamw8bit",
                lr=1e-3, scale_lr=1e-3, block=16, device=dev, log=lambda *a, **kw: None,
            )
            with safe_open(res_tq["artifact"], framework="np") as f:
                keys = set(f.keys())
                stacks = json.loads(f.metadata()["stacks"])
                base = "model.language_model.layers.1.mlp.experts.gate_up"
                self.assertIn(f"{base}.bitcos.bitmap", keys)
                self.assertIn(f"{base}.bitcos.signs", keys)
                self.assertIn(f"{base}.bitcos.row_nz_off", keys)
                self.assertTrue(stacks[base]["bitcos"])
                self.assertEqual(stacks[base]["se_quant"], "q4_k")
                self.assertEqual(len(stacks), 2)

    def test_outlier_channel_splitting_exact_forward_invariance_and_peak_reduction(self):
        torch.manual_seed(17)
        E, H, I = 4, 32, 24
        w_gu = torch.randn(E, 2 * I, H) * 0.2
        w_dn = torch.randn(E, H, I) * 0.2
        # Inject strong outlier channels at 3 and 11
        w_dn[:, :, 3] *= 15.0
        w_dn[:, :, 11] *= 12.0
        peak_before = float(w_dn.abs().max().item())

        split_idx = compute_outlier_split_indices(w_dn, split_ratio=0.10)
        self.assertGreaterEqual(int(split_idx.numel()), 2)
        self.assertIn(3, split_idx.tolist())
        self.assertIn(11, split_idx.tolist())

        gu_s, dn_s = apply_outlier_channel_split(w_gu, w_dn, split_idx)
        k = int(split_idx.numel())
        self.assertEqual(tuple(gu_s.shape), (E, 2 * (I + k), H))
        self.assertEqual(tuple(dn_s.shape), (E, H, I + k))

        peak_after = float(dn_s.abs().max().item())
        self.assertAlmostEqual(peak_after, 0.5 * peak_before, places=5)

        # Verify exact SwiGLU forward invariance
        x = torch.randn(8, H)
        for e in range(E):
            g0, u0 = torch.nn.functional.linear(x, w_gu[e]).chunk(2, dim=-1)
            y0 = torch.nn.functional.linear(torch.nn.functional.silu(g0) * u0, w_dn[e])
            g1, u1 = torch.nn.functional.linear(x, gu_s[e]).chunk(2, dim=-1)
            y1 = torch.nn.functional.linear(torch.nn.functional.silu(g1) * u1, dn_s[e])
            self.assertTrue(torch.allclose(y0, y1, atol=1e-5, rtol=1e-5))

    def test_q4k_roundtrip_accuracy_and_se_quant_q4k(self):
        torch.manual_seed(23)
        w = torch.randn(4, 32, 64, dtype=torch.float32) * 0.3
        w_q = q4k_roundtrip_tensor(w)
        rel_err = float((w - w_q).pow(2).mean().sqrt() / w.pow(2).mean().sqrt())
        self.assertLess(rel_err, 0.12)
        self.assertEqual(tuple(w_q.shape), tuple(w.shape))

        # Verify EPShardedTQ158Experts with se_quant="q4_k" matches exact Q4_K roundtripped SE output
        E, H, I = 4, 32, 32
        gu = torch.randn(E, 2 * I, H) * 0.25
        dn = torch.randn(E, H, I) * 0.25
        mod_q4k = EPShardedTQ158Experts.from_dense(
            gu, dn, 0, E, se_ids=[1], se_quant="q4_k", live_latents=True, latent_dtype=torch.float32,
        )
        mod_fp16 = EPShardedTQ158Experts.from_dense(
            gu, dn, 0, E, se_ids=[1], se_quant="fp16", live_latents=True, latent_dtype=torch.float32,
        )
        x = torch.randn(6, H)
        idx = torch.ones((6, 1), dtype=torch.int64)
        wt = torch.ones((6, 1), dtype=torch.float32)
        with torch.no_grad():
            y_q4k = mod_q4k.forward_local(x, idx, wt, eval_packed=True)
            y_fp16 = mod_fp16.forward_local(x, idx, wt, eval_packed=True)
            gu_ref = torch.nn.functional.linear(x, q4k_roundtrip_tensor(gu[1].half().float()))
            g_r, u_r = gu_ref.chunk(2, dim=-1)
            y_ref = torch.nn.functional.linear(
                torch.nn.functional.silu(g_r) * u_r, q4k_roundtrip_tensor(dn[1].half().float())
            )
            self.assertTrue(torch.allclose(y_q4k, y_ref, atol=1e-4, rtol=1e-4))
            self.assertFalse(torch.allclose(y_q4k, y_fp16, atol=1e-4, rtol=1e-4))

    def test_spqr_no_double_counting_and_tq_bias_base_preservation_on_promotion(self):
        torch.manual_seed(31)
        E, H, I = 4, 32, 16
        gu = torch.randn(E, 2 * I, H) * 0.2
        dn = torch.randn(E, H, I) * 0.2
        # Inject strong outliers so SpQR CSR carries large entries
        gu[0, 1, 2] = 6.5
        dn[2, 3, 4] = -7.0

        mod_s1 = EPShardedTQ158Experts.from_dense(
            gu, dn, 0, E, spqr_ratio=0.05, tequila_lambda=0.02,
            bias_mode=True, live_latents=True, kbvq_bias=True, latent_dtype=torch.float32,
        )
        mod_s1.set_kbvq_bias(torch.randn(E, 2 * I) * 0.05, torch.randn(E, H) * 0.05)
        pack = mod_s1.pack_local_cpu()

        # Packed Tier-2A module (ground truth)
        mod_packed = EPShardedTQ158Experts.from_packed(
            pack, 0, E, d_in=H, d_gu_out=2 * I, d_dn_out=H, d_mid=I,
            live_latents=False, tequila_lambda=0.02, bias_mode=True,
        )
        x = torch.randn(10, H)
        idx = torch.randint(0, E, (10, 2), dtype=torch.int64)
        wt = torch.full((10, 2), 0.5)
        with torch.no_grad():
            y_packed = mod_packed.forward_local(x, idx, wt, eval_packed=True)

        # Case 1: promote_to_live_latents from reconstructed full weights (includes SpQR) -> MUST subtract SpQR!
        w_full_gu, _ = mod_packed.reconstruct_local_weights("gu", eval_packed=True)
        w_full_dn, _ = mod_packed.reconstruct_local_weights("dn", eval_packed=True)
        mod_prom = mod_packed.promote_to_live_latents(
            w_lat_gu=w_full_gu, w_lat_dn=w_full_dn, subtract_spqr=True, latent_dtype=torch.float32,
        )
        self.assertIsNotNone(mod_prom.gu_tq_bias_base)
        self.assertIsNotNone(mod_prom.dn_tq_bias_base)
        self.assertTrue(torch.allclose(mod_prom.gu_tq_bias_base, mod_packed.gu_tq_bias))
        self.assertTrue(torch.allclose(mod_prom.gu_kbvq_bias, mod_packed.gu_kbvq_bias))
        with torch.no_grad():
            y_prom = mod_prom.forward_local(x, idx, wt, eval_packed=True)
        self.assertTrue(
            torch.allclose(y_prom, y_packed, atol=1e-4, rtol=1e-4),
            f"SpQR double-counted or bias lost! max diff={(y_prom - y_packed).abs().max().item()}",
        )

        # Case 2: from_packed(..., live_latents=True, latents_init=unsubtracted_full) -> auto-subtracts SpQR & keeps tq_bias_base!
        mod_from_pk = EPShardedTQ158Experts.from_packed(
            pack, 0, E, d_in=H, d_gu_out=2 * I, d_dn_out=H, d_mid=I,
            live_latents=True,
            latents_init={"gate_up": {"w_lat": w_full_gu}, "down": {"w_lat": w_full_dn}},
            tequila_lambda=0.02, bias_mode=True, latent_dtype=torch.float32,
        )
        self.assertIsNotNone(mod_from_pk.gu_tq_bias_base)
        with torch.no_grad():
            y_fpk = mod_from_pk.forward_local(x, idx, wt, eval_packed=True)
        self.assertTrue(
            torch.allclose(y_fpk, y_packed, atol=1e-4, rtol=1e-4),
            f"from_packed promotion mismatch! max diff={(y_fpk - y_packed).abs().max().item()}",
        )

    def test_window_to_window_router_persistence_auto_and_explicit(self):
        dev = torch.device("cpu")
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            model_dir = SyntheticMoEAdapter.create_fixture(
                td_p / "model", seed=41, vocab=64, hidden=32, inter=16, n_layers=2, n_experts=4, top_k=2,
            )
            torch.manual_seed(42)
            corpus_pt = td_p / "train.pt"
            torch.save(torch.randint(0, 64, (4, 16), dtype=torch.int32), corpus_pt)
            adapter = SyntheticMoEAdapter()

            s1 = run_stage1(
                adapter, model_dir=str(model_dir), corpus_path=str(corpus_pt), out_dir=td_p / "s1",
                bpw=2.0, residual=True, cal_seqs=4, steps=5, batch_tokens=64,
                optimizer="c_adamw8bit", lr=1e-3, scale_lr=1e-3, block=16, device=dev, log=lambda *a, **kw: None,
            )
            topk_dir = td_p / "topk"
            run_cache_teacher(
                adapter, model_dir=str(model_dir), corpus_path=str(corpus_pt),
                out_dir=topk_dir, topk=16, n_seqs=4, shard_sz=4, device=dev, log=lambda *a, **kw: None,
            )

            # Window 2A trains routers aggressively so they diverge from raw teacher
            art_2a = td_p / "stage2a.safetensors"
            r2a = run_train_e2e(
                adapter, model_dir=str(model_dir), artifact_path=s1["artifact"],
                topk_dir=str(topk_dir), out_path=art_2a,
                window_start=-1, window_end=-1, steps=6, grad_accum=1, micro_batch=2,
                scale_lr=1e-3, train_routers=True, router_lr=5e-2, device=dev, log=lambda *a, **kw: None,
            )
            self.assertIn("routers_artifact", r2a)
            routers_2a_path = Path(r2a["routers_artifact"])
            self.assertTrue(routers_2a_path.exists())

            with safe_open(str(routers_2a_path), framework="np") as f:
                r0_2a = f.get_tensor("blk.0.ffn_gate_inp.weight").copy()
            raw_m = adapter.load_non_expert_backbone(str(model_dir), log=lambda *a, **kw: None)
            r0_raw = raw_m.model.language_model.layers[0].router.weight.detach().float().numpy()
            self.assertGreater(float(np.abs(r0_2a - r0_raw).max()), 1e-4)

            # Window 2B with train_routers=False auto-reloads routers from art_2a AND preserves them on export!
            art_2b_auto = td_p / "stage2b_auto.safetensors"
            r2b_auto = run_train_e2e(
                adapter, model_dir=str(model_dir), artifact_path=str(art_2a),
                topk_dir=str(topk_dir), out_path=art_2b_auto,
                window_start=1, window_end=1, steps=2, grad_accum=1, micro_batch=2,
                optimizer="c_adamw8bit", lr=1e-3, scale_lr=1e-3, block=16,
                train_routers=False, device=dev, log=lambda *a, **kw: None,
            )
            self.assertGreaterEqual(r2b_auto["routers_loaded"], 2)
            with safe_open(str(art_2b_auto), framework="np") as f:
                r0_2b_auto = f.get_tensor("blk.0.ffn_gate_inp.weight")
            self.assertTrue(np.allclose(r0_2b_auto, r0_2a, atol=1e-6))

            # Explicit --init-routers overrides raw artifact without routers
            art_2b_init = td_p / "stage2b_init.safetensors"
            r2b_init = run_train_e2e(
                adapter, model_dir=str(model_dir), artifact_path=s1["artifact"],
                topk_dir=str(topk_dir), out_path=art_2b_init,
                init_routers=str(routers_2a_path),
                window_start=1, window_end=1, steps=2, grad_accum=1, micro_batch=2,
                optimizer="c_adamw8bit", lr=1e-3, scale_lr=1e-3, block=16,
                train_routers=False, device=dev, log=lambda *a, **kw: None,
            )
            self.assertGreaterEqual(r2b_init["routers_loaded"], 2)
            with safe_open(str(art_2b_init), framework="np") as f:
                r0_2b_init = f.get_tensor("blk.0.ffn_gate_inp.weight")
            self.assertTrue(np.allclose(r0_2b_init, r0_2a, atol=1e-6))

    def test_rco_safe_router_kl_zero_oob_and_renormalization(self):
        torch.manual_seed(51)
        # E_orig=8 -> E_kept=4 (kept global expert IDs: [1, 3, 5, 7])
        keep = {0: torch.tensor([1, 3, 5, 7], dtype=torch.int64)}
        # Student has 4 kept experts (requires_grad=True)
        s_logits = torch.randn(2, 6, 4, requires_grad=True)
        # Teacher top-3 router_idx spans full [0..7], including pruned experts (0, 2, 4, 6) AND an all-pruned token!
        t_idx = torch.tensor([
            [[0, 1, 3], [2, 4, 6], [1, 5, 7], [0, 2, 7], [3, 5, 6], [1, 2, 4]],
            [[7, 0, 1], [3, 4, 5], [0, 2, 4], [5, 6, 7], [1, 3, 5], [2, 6, 7]],
        ], dtype=torch.int32)
        t_vals = torch.randn(2, 6, 3)

        loss = rco_safe_router_kl_loss(
            {0: s_logits},
            teacher_router_idx={0: t_idx},
            teacher_router_vals={0: t_vals},
            vals_mode="logits",
            rco_keep=keep,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(float(loss.item()), 0.0)
        loss.backward()
        self.assertIsNotNone(s_logits.grad)
        self.assertTrue(torch.isfinite(s_logits.grad).all())

        # Exact zero check when student distribution matches renormalized surviving teacher distribution
        t_idx_exact = torch.tensor([[[0, 1, 5]]], dtype=torch.int32)  # 0 pruned, 1->local 0, 5->local 2
        t_probs = torch.tensor([[[0.5, 0.2, 0.3]]], dtype=torch.float32)  # surviving renorm: [0.4, 0.0, 0.6, 0.0]
        s_exact = torch.log(torch.tensor([[[0.4, 1e-9, 0.6, 1e-9]]], dtype=torch.float32))
        kl_zero = rco_safe_router_kl_loss(
            {0: s_exact},
            teacher_router_idx={0: t_idx_exact},
            teacher_router_vals={0: t_probs},
            vals_mode="probs",
            rco_keep=keep,
        )
        self.assertLess(abs(float(kl_zero.item())), 1e-5)

    def test_stop_token_boost_active_when_ce_weight_zero(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            tok_json = {
                "added_tokens": [
                    {"id": 7, "content": "<|im_end|>"},
                    {"id": 11, "content": "</think>"},
                    {"id": 13, "content": "<|content_model_end_sampling|>"},
                    {"id": 17, "content": "<|content_text|>"},
                ],
                "model": {"vocab": {}},
            }
            (td_p / "tokenizer.json").write_text(json.dumps(tok_json))
            resolved = resolve_stop_token_ids(model_dir=str(td_p))
            self.assertEqual(resolved, [7, 11, 13, 17])

        torch.manual_seed(61)
        N, H, V, K = 8, 16, 32, 8
        h = torch.randn(N, H, requires_grad=True)
        w = torch.randn(V, H) * 0.2
        logits_t = torch.randn(N, V)
        # Make token 0 (stop token) have high divergence and tokens 1..7 have ~0 divergence
        logits_s = h @ w.t()
        logits_t[1:] = logits_s[1:].detach()
        logits_t[0] = -logits_s[0].detach()
        logp_t = torch.nn.functional.log_softmax(logits_t, dim=-1)
        vals, idx = torch.topk(logp_t, k=K, dim=-1)

        tw_uniform = torch.ones(N)
        tw_boosted = torch.ones(N)
        tw_boosted[0] = 10.0

        # Non-chunked path with ce_weight=0
        l_unif = weighted_topk_divergence_loss(logits_s, idx, vals, token_weights=tw_uniform)
        l_boost = weighted_topk_divergence_loss(logits_s, idx, vals, token_weights=tw_boosted)
        self.assertGreater(float(l_boost.item()), 2.0 * float(l_unif.item()))

        # Chunked lm_head path with ce_weight=0.0 MUST match non-chunked loss & grad!
        h_a = h.detach().clone().requires_grad_(True)
        tot_c, div_c, ce_c = weighted_chunked_lm_head_topk_loss(
            h_a, w, idx, vals, tw_boosted, targets=None, ce_weight=0.0, chunk_size=3,
        )
        self.assertAlmostEqual(float(ce_c.item()), 0.0, places=6)
        self.assertAlmostEqual(float(tot_c.item()), float(l_boost.item()), places=4)
        self.assertAlmostEqual(float(div_c.item()), float(l_boost.item()), places=4)
        tot_c.backward()
        g_ref = torch.autograd.grad(l_boost, h)[0]
        self.assertTrue(torch.allclose(h_a.grad, g_ref, atol=1e-4, rtol=1e-4))

    def test_sign_flip_tracker_dampening_and_late_freeze(self):
        p = torch.nn.Parameter(torch.tensor([1.0, 1.0, -1.0, 1.0]))
        tracker = SignFlipTracker(ema_decay=0.5)
        tracker.track_step([p])
        # Oscillate indices 0 and 1 repeatedly; keep indices 2 and 3 stable
        for step in range(6):
            with torch.no_grad():
                sign = -1.0 if (step % 2 == 0) else 1.0
                p[0] = sign
                p[1] = sign
            stats = tracker.track_step([p])
        self.assertAlmostEqual(stats["global_flip_rate"], 0.5, places=5)
        self.assertGreater(stats["max_osc_ema"], 0.5)

        # Before start_frac=0.75: zero dampening
        p.grad = torch.ones_like(p)
        n0 = tracker.apply_flip_dampening([p], progress=0.5, start_frac=0.75, osc_threshold=0.15, damp_factor=0.1)
        self.assertEqual(n0, 0)
        self.assertTrue(torch.allclose(p.grad, torch.ones_like(p)))

        # Between start_frac=0.75 and freeze_frac=0.90: oscillating indices scaled by 0.1
        p.grad = torch.ones_like(p)
        n1 = tracker.apply_flip_dampening([p], progress=0.80, start_frac=0.75, osc_threshold=0.15, damp_factor=0.1, freeze_frac=0.90)
        self.assertEqual(n1, 2)
        self.assertTrue(torch.allclose(p.grad, torch.tensor([0.1, 0.1, 1.0, 1.0])))

        # After freeze_frac=0.90: oscillating indices frozen (0.0 grad), stable untouched
        p.grad = torch.ones_like(p)
        n2 = tracker.apply_flip_dampening([p], progress=0.95, start_frac=0.75, osc_threshold=0.15, damp_factor=0.1, freeze_frac=0.90)
        self.assertEqual(n2, 2)
        self.assertTrue(torch.allclose(p.grad, torch.tensor([0.0, 0.0, 1.0, 1.0])))

    def test_expanded_teacher_topk_restore_and_periodic_checkpoint_rotation(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            model_dir = SyntheticMoEAdapter.create_fixture(
                td_p / "model", seed=71, vocab=64, hidden=32, inter=16, n_layers=2, n_experts=6, top_k=2,
            )
            adapter = SyntheticMoEAdapter()
            model = adapter.load_non_expert_backbone(str(model_dir), log=lambda *a, **kw: None)
            self.assertEqual(model.config.num_experts_per_tok, 2)
            self.assertEqual(model.model.language_model.layers[0].top_k, 2)

            with expanded_teacher_topk(model, expand=2) as patched:
                self.assertGreater(len(patched), 0)
                self.assertEqual(model.config.num_experts_per_tok, 4)
                self.assertEqual(model.model.language_model.layers[0].top_k, 4)
                self.assertEqual(model.model.language_model.layers[1].top_k, 4)
            # Restored cleanly on normal exit
            self.assertEqual(model.config.num_experts_per_tok, 2)
            self.assertEqual(model.model.language_model.layers[0].top_k, 2)

            # Restored cleanly even on exception
            try:
                with expanded_teacher_topk(model, mult=2.0):
                    self.assertEqual(model.config.num_experts_per_tok, 4)
                    raise RuntimeError("boom")
            except RuntimeError:
                pass
            self.assertEqual(model.config.num_experts_per_tok, 2)
            self.assertEqual(model.model.language_model.layers[1].top_k, 2)

            # Verify periodic/best checkpoint rotation (max_keep=2)
            out_p = td_p / "stage2.safetensors"
            best_p = td_p / "stage2_best.safetensors"
            best_p.write_bytes(b"best")
            for st in (10, 20, 30, 40):
                cp = td_p / f"stage2_step{st:04d}.safetensors"
                cp.write_bytes(b"ckpt")
                cp.with_name(f"{cp.stem}.routers.safetensors").write_bytes(b"r")
                rotate_periodic_checkpoints(out_p, max_keep=2)
            remaining = sorted(p.name for p in td_p.glob("stage2_step*.safetensors"))
            self.assertEqual(
                remaining,
                [
                    "stage2_step0030.routers.safetensors",
                    "stage2_step0030.safetensors",
                    "stage2_step0040.routers.safetensors",
                    "stage2_step0040.safetensors",
                ],
            )
            self.assertTrue(best_p.exists())

    def test_cli_parsers_accept_all_new_flags(self):
        a1 = build_stage1_parser().parse_args([
            "--adapter", "synthetic", "--model-dir", "/m", "--corpus", "/c.pt", "--out-dir", "/o",
            "--only-scheduled-layers", "--skip-layers", "26,36-39", "--q4k-layers", "0-3",
            "--e8-layers", "4-5", "--e8-q", "3", "--bitcos-pack",
            "--outlier-split-ratio", "0.01", "--se-quant", "q4_k",
        ])
        self.assertTrue(a1.only_scheduled_layers)
        self.assertEqual(a1.skip_layers, "26,36-39")
        self.assertEqual(a1.q4k_layers, "0-3")
        self.assertEqual(a1.e8_layers, "4-5")
        self.assertTrue(a1.bitcos_pack)
        self.assertAlmostEqual(a1.outlier_split_ratio, 0.01)
        self.assertEqual(a1.se_quant, "q4_k")

        a2 = build_stage2_parser().parse_args([
            "--adapter", "synthetic", "--mode", "train-e2e", "--model-dir", "/m", "--out", "/o.safetensors",
            "--init-routers", "/r.safetensors", "--se-quant", "q4_k",
            "--stop-token-boost", "4.0", "--stop-token-ids", "151645,151668",
            "--track-flips", "--flip-dampen-start", "0.75", "--flip-osc-threshold", "0.15", "--flip-damp-factor", "0.1",
            "--teacher-topk-expand", "4", "--teacher-topk-mult", "1.5",
            "--no-save-periodic-ckpts", "--max-periodic-ckpts", "2",
            "--s3-sync-prefix", "runs/test", "--s3-bucket", "my-bkt",
        ])
        self.assertEqual(a2.init_routers, "/r.safetensors")
        self.assertEqual(a2.se_quant, "q4_k")
        self.assertAlmostEqual(a2.stop_token_boost, 4.0)
        self.assertTrue(a2.track_flips)
        self.assertEqual(a2.teacher_topk_expand, 4)
        self.assertFalse(a2.save_periodic_ckpts)
        self.assertEqual(a2.max_periodic_ckpts, 2)
        self.assertEqual(a2.s3_sync_prefix, "runs/test")


if __name__ == "__main__":
    unittest.main()
