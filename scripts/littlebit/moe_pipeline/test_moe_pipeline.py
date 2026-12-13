"""End-to-end integration test for the unified two-stage decoupled MoE LittleBit QAT pipeline.

Runs on a tiny 2-layer 4-expert synthetic MoE (`$0`, ~3 seconds on CPU or GPU):
  1. Stage 1: dual-stream error-compensating layerwise QAT with `c_adamw8bit` + continuous BF16 latent save
  2. Stage 2 `cache-teacher`: caches exact Top-K teacher log-probs + held-out per-domain NLL
  3. Stage 2 Tier 2A: all-layer packed-sign FP32 scale calibration via `topk_tail_kl_loss`
  4. Stage 2 Tier 2B: sliding-window `[1..1]` latent polish with `c_zipsr4` resuming continuous Stage-1 BF16 latents
  5. Verifies the exported `lb-inkling-experts-v1` artifact is directly readable by both `qwen4_moe` and `glm53_moe` repackers
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch

_LB_DIR = str(Path(__file__).resolve().parents[1])
if _LB_DIR not in sys.path:
    sys.path.insert(0, _LB_DIR)

import glm53_moe  # noqa: E402
import gsq_rco as gr  # noqa: E402
import qwen4_moe  # noqa: E402
from moe_pipeline.adapters import SyntheticMoEAdapter  # noqa: E402
from moe_pipeline.common import topk_tail_kl_loss  # noqa: E402
from moe_pipeline.stage1 import run_stage1  # noqa: E402
from moe_pipeline.stage2 import run_cache_teacher, run_train_e2e  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
