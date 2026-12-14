#!/usr/bin/env python3
"""Unit & integration tests for MoE Pipeline v2 upgrades:
  1. Sub-MoE K-Group Clustering (K=4 bases) in gpu_init, common, stage1, stage2, glm53_moe, qwen4_moe
  2. Fast Vectorized Stage 2 torch.bmm + int8 pre-unpack parity & FP8/BF16 -0.0 signbit preservation
  3. Joint MoE Router Retuning (--train-routers, GEMQ) gradient flow & GGUF export
  4. Per-Layer Hybrid Quantization + EvoPress/DP Global KL Search + Super-Expert detection + Channel Bias Correction
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file as pt_save_file

_LB_DIR = str(Path(__file__).resolve().parent)
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
for p in (_LB_DIR, str(Path(_REPO_ROOT) / "gguf-py")):
    if p not in sys.path:
        sys.path.insert(0, p)

import gguf  # noqa: E402
import glm53_moe  # noqa: E402
import gpu_init as gi  # noqa: E402
import hybrid_evopress as he  # noqa: E402
import qwen4_moe  # noqa: E402
from moe_pipeline.adapters import SyntheticMoEAdapter  # noqa: E402
from moe_pipeline.common import (  # noqa: E402
    LocalEPExperts,
    PackedEPExperts,
    load_continuous_latents_slice,
    preserve_signbit_nonzero,
)
from moe_pipeline.stage1 import run_stage1  # noqa: E402
from moe_pipeline.stage2 import attach_artifact_to_model, run_cache_teacher, run_train_e2e  # noqa: E402


def _make_clustered_experts(n_experts: int, d_out: int, d_in: int, n_clusters: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    bases = torch.randn((n_clusters, d_out, d_in), generator=g) * 0.3
    out = []
    for e in range(n_experts):
        c = e % n_clusters
        sign = 1.0 if (e % 2 == 0) else -1.0
        noise = torch.randn((d_out, d_in), generator=g) * 0.03
        out.append(sign * bases[c] + noise)
    return torch.stack(out, 0).contiguous()


class TestSubMoEAndVectorizedBMM(unittest.TestCase):
    def test_gpu_init_submoe_k4_and_k1_backward_compat(self):
        w = _make_clustered_experts(8, 32, 48, n_clusters=4, seed=7)

        # K=1 backward compatibility
        sd1 = gi.factorize_stack_shared_basis_gpu(w, rank=8, shared_rank=8, residual=True, n_groups=1, device="cpu")
        self.assertEqual(tuple(sd1["shared_u"].shape), (32, 8))
        self.assertEqual(tuple(sd1["shared_v"].shape), (48, 8))
        self.assertEqual(tuple(sd1["shared_h"].shape), (32,))
        self.assertEqual(tuple(sd1["shared_l"].shape), (8,))
        self.assertEqual(tuple(sd1["shared_alpha"].shape), (8,))
        self.assertNotIn("shared_group_ids", sd1)

        # K=4 Sub-MoE clustering
        sd4 = gi.factorize_stack_shared_basis_gpu(w, rank=8, shared_rank=8, residual=True, n_groups=4, device="cpu")
        self.assertEqual(tuple(sd4["shared_u"].shape), (4, 32, 8))
        self.assertEqual(tuple(sd4["shared_v"].shape), (4, 48, 8))
        self.assertEqual(tuple(sd4["shared_h"].shape), (4, 32))
        self.assertEqual(tuple(sd4["shared_g"].shape), (4, 48))
        self.assertEqual(tuple(sd4["shared_l"].shape), (4, 8))
        self.assertEqual(tuple(sd4["shared_alpha"].shape), (8,))
        self.assertIn("shared_group_ids", sd4)
        self.assertEqual(sd4["shared_group_ids"].dtype, torch.int32)
        self.assertEqual(tuple(sd4["shared_group_ids"].shape), (8,))
        self.assertTrue(bool(((sd4["shared_group_ids"] >= 0) & (sd4["shared_group_ids"] < 4)).all()))
        # K=4 clustered bases should achieve strictly lower residual energy than K=1 on 4-cluster weights
        w_res1 = w - sd1["shared_alpha"].view(-1, 1, 1) * gi.dense_from_factors_gpu({
            "u_lat": sd1["shared_u"].unsqueeze(0), "v_lat": sd1["shared_v"].unsqueeze(0),
            "h": sd1["shared_h"].unsqueeze(0), "g": sd1["shared_g"].unsqueeze(0), "l": sd1["shared_l"].unsqueeze(0),
        })
        b4 = gi.dense_from_factors_gpu({
            "u_lat": sd4["shared_u"], "v_lat": sd4["shared_v"],
            "h": sd4["shared_h"], "g": sd4["shared_g"], "l": sd4["shared_l"],
        })
        w_res4 = w - sd4["shared_alpha"].view(-1, 1, 1) * b4[sd4["shared_group_ids"].long()]
        self.assertLess(float(w_res4.norm()), float(w_res1.norm()))

    def test_fast_bmm_matches_reference_loop_k1_and_k4(self):
        torch.manual_seed(11)
        E, H, I = 8, 48, 24
        for n_groups in (1, 4):
            w_gu = _make_clustered_experts(E, 2 * I, H, n_clusters=max(1, n_groups), seed=10 + n_groups)
            w_dn = _make_clustered_experts(E, H, I, n_clusters=max(1, n_groups), seed=20 + n_groups)
            gu_init = gi.factorize_stack_shared_basis_gpu(
                w_gu, rank=8, shared_rank=8, residual=True, n_groups=n_groups, device="cpu",
            )
            dn_init = gi.factorize_stack_shared_basis_gpu(
                w_dn, rank=8, shared_rank=8, residual=True, n_groups=n_groups, device="cpu",
            )
            loc_mod = LocalEPExperts(gu_init, dn_init, 0, E, swiglu_limit=10.0, latent_dtype=torch.float32)

            x = torch.randn(2, 13, H, dtype=torch.float32)
            idx = torch.randint(0, E, (2, 13, 2), dtype=torch.int64)
            wt = torch.softmax(torch.randn(2, 13, 2), dim=-1)

            # LocalEPExperts vectorized bmm vs loop reference
            x_flat = x.reshape(-1, H)
            idx_flat = idx.reshape(-1, 2)
            wt_flat = wt.reshape(-1, 2)
            y_loc_bmm = loc_mod.forward_local(x_flat, idx_flat, wt_flat, eval_packed=True)

            # Pack into PackedEPExperts
            layer_pack = loc_mod.pack_local_cpu()
            p_ref = PackedEPExperts(layer_pack, 0, E, r_gu=8, r_dn=8, swiglu_limit=10.0, train_scales=False, fast_bmm=False)
            p_bmm = PackedEPExperts(layer_pack, 0, E, r_gu=8, r_dn=8, swiglu_limit=10.0, train_scales=False, fast_bmm=True)

            y_ref = p_ref(x, idx, wt)
            y_bmm_lazy = p_bmm(x, idx, wt)
            p_bmm.enable_fast_bmm("cpu")
            y_bmm_i8 = p_bmm(x, idx, wt)

            self.assertLess((y_bmm_lazy - y_ref).abs().max().item(), 1e-4)
            self.assertLess((y_bmm_i8 - y_ref).abs().max().item(), 1e-4)
            self.assertLess((y_loc_bmm.reshape_as(y_ref) - y_ref).abs().max().item(), 1e-4)

            # Verify pack_local_cpu still matches bit-for-bit after enable_fast_bmm()
            repacked = p_bmm.pack_local_cpu()
            for sname in ("gate_up", "down"):
                np.testing.assert_array_equal(repacked[sname]["pri.u_bits"], layer_pack[sname]["pri.u_bits"])
                np.testing.assert_array_equal(repacked[sname]["shared.u_bits"], layer_pack[sname]["shared.u_bits"])
                if n_groups > 1:
                    np.testing.assert_array_equal(repacked[sname]["shared.group_ids"], layer_pack[sname]["shared.group_ids"])

            # Verify gradient flow through PackedEPExperts fast_bmm when train_scales=True
            p_tr = PackedEPExperts(layer_pack, 0, E, r_gu=8, r_dn=8, swiglu_limit=10.0, train_scales=True, fast_bmm=True)
            p_tr.enable_fast_bmm("cpu")
            loss = p_tr(x, idx, wt).pow(2).mean()
            loss.backward()
            self.assertIsNotNone(p_tr.gu_pri_h.grad)
            self.assertIsNotNone(p_tr.gu_shared_alpha.grad)
            self.assertGreater(float(p_tr.gu_pri_h.grad.abs().sum().item()), 0.0)


class TestFP8SignbitFix(unittest.TestCase):
    def test_preserve_signbit_nonzero_and_latent_load(self):
        vals = torch.tensor([-1.5, -0.0, +0.0, 0.25, -0.0, 0.0], dtype=torch.float32)
        self.assertTrue(bool(torch.signbit(vals[1]).item()))
        self.assertFalse(bool(torch.signbit(vals[2]).item()))

        fixed_f32 = preserve_signbit_nonzero(vals)
        self.assertTrue(bool(torch.equal(fixed_f32 >= 0.0, ~torch.signbit(vals))))
        self.assertAlmostEqual(float(fixed_f32[1].item()), -5e-4, places=7)
        self.assertAlmostEqual(float(fixed_f32[2].item()), 5e-4, places=7)

        # BF16 -0.0 preservation
        vals_bf16 = vals.to(torch.bfloat16)
        fixed_bf16 = preserve_signbit_nonzero(vals_bf16)
        self.assertTrue(bool(torch.equal(fixed_bf16 >= 0.0, ~torch.signbit(vals))))

        # FP8 E4M3 -0.0 preservation (when torch supports float8_e4m3fn)
        if hasattr(torch, "float8_e4m3fn"):
            tiny_neg = torch.tensor([-1e-7, -0.0, +0.0, 1e-7, -0.5, 0.5], dtype=torch.float32)
            fp8 = tiny_neg.to(torch.float8_e4m3fn)
            # tiny_neg[0] underflows to -0.0 in FP8 E4M3, keeping negative signbit!
            fixed_fp8 = preserve_signbit_nonzero(fp8)
            self.assertTrue(bool(torch.equal(fixed_fp8 >= 0.0, ~torch.signbit(tiny_neg))))

        # Round-trip through load_continuous_latents_slice
        with tempfile.TemporaryDirectory() as td:
            lat_dir = Path(td)
            u_raw = torch.tensor([[[0.5, -0.0], [-0.0, +0.0]]], dtype=torch.bfloat16)
            v_raw = torch.tensor([[[-0.0, 0.2], [+0.0, -0.3]]], dtype=torch.bfloat16)
            sd = {}
            for sname in ("gate_up", "down"):
                sd[f"{sname}.pri.u"] = u_raw.clone()
                sd[f"{sname}.pri.v"] = v_raw.clone()
                sd[f"{sname}.pri.h"] = torch.ones((1, 2), dtype=torch.float32)
                sd[f"{sname}.pri.g"] = torch.ones((1, 2), dtype=torch.float32)
                sd[f"{sname}.pri.l"] = torch.ones((1, 2), dtype=torch.float32)
                sd[f"{sname}.shared.u"] = u_raw.clone()
                sd[f"{sname}.shared.v"] = v_raw.clone()
                sd[f"{sname}.shared.h"] = torch.ones((1, 2), dtype=torch.float32)
                sd[f"{sname}.shared.g"] = torch.ones((1, 2), dtype=torch.float32)
                sd[f"{sname}.shared.l"] = torch.ones((1, 2), dtype=torch.float32)
                sd[f"{sname}.shared.alpha"] = torch.ones((1,), dtype=torch.float32)
                sd[f"{sname}.shared.group_ids"] = torch.zeros((1,), dtype=torch.int32)
            pt_save_file(sd, str(lat_dir / "latents_L00.safetensors"))

            loaded = load_continuous_latents_slice(lat_dir, 0, 0, 1, world=1, rank=0, prefixes=("pri",))
            self.assertIsNotNone(loaded)
            u_ld = loaded["gate_up"]["pri_u"]
            v_ld = loaded["gate_up"]["pri_v"]
            self.assertTrue(bool(torch.equal(u_ld >= 0.0, ~torch.signbit(u_raw.float()))))
            self.assertTrue(bool(torch.equal(v_ld >= 0.0, ~torch.signbit(v_raw.float()))))
            self.assertEqual(loaded["gate_up"]["shared_group_ids"].dtype, torch.int32)


class TestEndToEndSubMoERoutersAndRepack(unittest.TestCase):
    def test_stage1_submoe_k4_stage2_train_routers_and_gguf_repack(self):
        dev = torch.device("cpu")
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            model_dir = SyntheticMoEAdapter.create_fixture(
                td_p / "model", seed=3, vocab=96, hidden=64, inter=32, n_layers=2, n_experts=8, top_k=2,
            )
            torch.manual_seed(5)
            corpus_pt = td_p / "train.pt"
            eval_pt = td_p / "eval.pt"
            torch.save(torch.randint(0, 96, (8, 16)), corpus_pt)
            torch.save({"dom": torch.randint(0, 96, (4, 16))}, eval_pt)

            adapter = SyntheticMoEAdapter()
            lat_dir = td_p / "latents"
            s1_res = run_stage1(
                adapter, model_dir=str(model_dir), corpus_path=str(corpus_pt), out_dir=td_p / "s1",
                bpw=2.0, residual=True, cal_seqs=8, steps=6, batch_tokens=64,
                optimizer="fp32_adamw", lr=1e-3, scale_lr=1e-3,
                save_latents_dir=str(lat_dir),
                shared_rank=8, shared_groups=4,
                device=dev, log=lambda *a, **kw: None,
            )
            art1 = Path(s1_res["artifact"])
            self.assertTrue(art1.exists())
            with safe_open(str(art1), framework="np") as f:
                stacks_md = json.loads(f.metadata()["stacks"])
                k0 = "model.language_model.layers.0.mlp.experts.gate_up"
                self.assertEqual(stacks_md[k0]["shared_rank"], 8)
                self.assertEqual(stacks_md[k0]["shared_groups"], 4)
                self.assertIn(f"{k0}.shared.group_ids", f.keys())
                gids = f.get_tensor(f"{k0}.shared.group_ids")
                self.assertEqual(gids.shape, (8,))
                self.assertEqual(gids.dtype, np.int32)

            # Capture initial router weights before Stage 2
            m0 = adapter.load_non_expert_backbone(str(model_dir))
            r0_before = m0.model.language_model.layers[0].router.weight.detach().clone()

            # Stage 2: cache teacher + train-e2e WITH --train-routers
            topk_dir = td_p / "topk"
            run_cache_teacher(
                adapter, model_dir=str(model_dir), corpus_path=str(corpus_pt), eval_corpus_path=str(eval_pt),
                out_dir=topk_dir, topk=32, n_seqs=8, shard_sz=4,
                device=dev, log=lambda *a, **kw: None,
            )
            art2 = td_p / "stage2_v2.safetensors"
            r2 = run_train_e2e(
                adapter, model_dir=str(model_dir), artifact_path=str(art1),
                topk_dir=str(topk_dir), out_path=art2, eval_corpus_path=str(eval_pt),
                latents_dir=str(lat_dir), window_start=-1, window_end=-1,
                steps=5, grad_accum=1, micro_batch=2, optimizer="fp32_adamw",
                lr=1e-3, scale_lr=1e-3, ce_weight=0.1,
                train_routers=True, router_lr=5e-2,
                device=dev, log=lambda *a, **kw: None,
            )
            self.assertTrue(art2.exists())
            self.assertIn("routers_artifact", r2)
            r_art = Path(r2["routers_artifact"])
            self.assertTrue(r_art.exists())
            with safe_open(str(r_art), framework="np") as rf:
                self.assertIn("blk.0.ffn_gate_inp.weight", rf.keys())
                r0_after = torch.from_numpy(rf.get_tensor("blk.0.ffn_gate_inp.weight"))
                # Router weights MUST have moved under gradient flow!
                self.assertGreater(float((r0_after - r0_before).abs().max().item()), 1e-5)

            # Verify _split_gate_up & _write_lb_stack K=4 GGUF layout on BOTH glm53_moe and qwen4_moe
            stacks_parsed = glm53_moe._artifact_layer_stacks(str(art2))
            gate_p, up_p, n_ff = glm53_moe._split_gate_up(stacks_parsed[0]["gate_up"])
            self.assertEqual(n_ff, 32)
            self.assertEqual(gate_p["shared"]["u_bits"].shape, (4, 32, 1))
            self.assertEqual(up_p["shared"]["u_bits"].shape, (4, 32, 1))
            self.assertEqual(gate_p["shared"]["h"].shape, (4, 32))
            self.assertEqual(up_p["shared"]["h"].shape, (4, 32))
            self.assertEqual(gate_p["shared"]["group_ids"].shape, (8,))
            np.testing.assert_array_equal(gate_p["shared"]["group_ids"], up_p["shared"]["group_ids"])

            for arch, mod in (("qwen4exp", qwen4_moe), ("glm-dsa", glm53_moe)):
                t_gguf = td_p / f"teacher_{arch}.gguf"
                o_gguf = td_p / f"out_{arch}.gguf"
                w = gguf.GGUFWriter(str(t_gguf), arch)
                w.add_uint32(f"{arch}.block_count", 2)
                w.add_uint32(f"{arch}.expert_count", 8)
                for L in (0, 1):
                    w.add_tensor(f"blk.{L}.ffn_gate_inp.weight", np.zeros((8, 64), dtype=np.float32))
                    w.add_tensor(f"blk.{L}.ffn_gate_exps.weight", np.zeros((8, 32, 64), dtype=np.float32))
                    w.add_tensor(f"blk.{L}.ffn_up_exps.weight", np.zeros((8, 32, 64), dtype=np.float32))
                    w.add_tensor(f"blk.{L}.ffn_down_exps.weight", np.zeros((8, 64, 32), dtype=np.float32))
                w.write_header_to_file()
                w.write_kv_data_to_file()
                w.write_tensors_to_file()
                w.close()

                extra_kw = {}
                if arch == "glm-dsa":
                    # Also verify optional channel bias (*.lb.bias) and Super-Expert bypass (*.se_ids/*.se_weights)
                    extra_kw["bias_correction"] = {
                        0: {"down": np.full((8, 64), 0.25, dtype=np.float32)},
                    }
                    extra_kw["super_experts"] = {
                        0: {"down": {"se_ids": np.array([1, 5], dtype=np.int32), "se_weights": np.ones((2, 64, 32), dtype=np.float16)}},
                    }
                mod.repack(str(art2), str(t_gguf), str(o_gguf), log=lambda *a, **kw: None, **extra_kw)
                rd = gguf.GGUFReader(str(o_gguf))
                tmap = {t.name: t for t in rd.tensors}
                self.assertIn("blk.0.ffn_gate_exps.weight.lb_shared.group_ids", tmap)
                self.assertEqual(tmap["blk.0.ffn_gate_exps.weight.lb_shared.group_ids"].tensor_type, gguf.GGMLQuantizationType.I32)
                self.assertEqual(tuple(int(x) for x in tmap["blk.0.ffn_gate_exps.weight.lb_shared.l"].shape), (8, 4))
                self.assertEqual(tuple(int(x) for x in tmap["blk.0.ffn_gate_exps.weight.lb_shared.u_sign"].shape), (1, 32, 4))
                self.assertEqual(int(rd.get_field("littlebit.blk.0.ffn_gate_exps.weight.shared_groups").contents()), 4)
                self.assertEqual(int(rd.get_field("littlebit.blk.0.ffn_gate_exps.weight.shared_rank").contents()), 8)
                # Trained router was written into the repacked GGUF
                np.testing.assert_allclose(
                    np.asarray(tmap["blk.0.ffn_gate_inp.weight"].data, dtype=np.float32).reshape(8, 64),
                    r0_after.numpy(),
                    atol=1e-5,
                )
                if arch == "glm-dsa":
                    self.assertIn("blk.0.ffn_down_exps.weight.lb.bias", tmap)
                    self.assertIn("blk.0.ffn_down_exps.weight.se_ids", tmap)
                    self.assertIn("blk.0.ffn_down_exps.weight.se_weights", tmap)
                    self.assertEqual(int(rd.get_field("littlebit.blk.0.ffn_down_exps.weight.n_super_experts").contents()), 2)


class TestHybridEvoPressSuperExpertsBiasAndRepack(unittest.TestCase):
    def test_spectrum_flatness_and_global_kl_search_dp_and_evopress(self):
        torch.manual_seed(0)
        # Easy low-rank matrices vs flat-spectrum cliff matrices
        u = torch.randn(64, 4)
        v = torch.randn(4, 64)
        w_easy = u @ v + 0.01 * torch.randn(64, 64)
        w_cliff = torch.linalg.qr(torch.randn(64, 64)).Q

        sp_easy = he.compute_spectrum_flatness(w_easy, top_r=8)
        sp_cliff = he.compute_spectrum_flatness(w_cliff, top_r=8)
        self.assertLess(sp_easy["spectral_flatness"], sp_cliff["spectral_flatness"] * 0.25)
        self.assertLess(sp_easy["normalized_eff_rank"], sp_cliff["normalized_eff_rank"] * 0.5)

        # Build a 42-layer GLM-5.3-like problem (L03..L24 easy, L25..L44 cliff) under 60 GiB budget
        layers = list(range(3, 45))
        spectra = {L: (sp_easy if L < 25 else sp_cliff) for L in layers}
        kl_curves = he.estimate_layer_kl_curves_from_spectrum(spectra)
        byte_costs = he.build_layer_byte_table(layers, n_experts=288, d_in=4096, d_mid=2048, lb_bpw=1.25)

        budget_gib = 60.0
        fixed_gib = 15.0
        dp_plan = he.solve_hybrid_plan(kl_curves, byte_costs, budget_gib=budget_gib, fixed_gib=fixed_gib, method="dp")
        self.assertTrue(dp_plan["summary"]["feasible"])
        self.assertLessEqual(dp_plan["summary"]["total_bytes"], dp_plan["summary"]["budget_bytes"])

        # Cliff layers (L25..L44) must receive strictly higher average bit-width than easy layers (L03..L24)
        easy_bpw = np.mean([he.FORMAT_DEFAULT_BPW[dp_plan["layers"][str(L)]] for L in range(3, 25)])
        cliff_bpw = np.mean([he.FORMAT_DEFAULT_BPW[dp_plan["layers"][str(L)]] for L in range(25, 45)])
        self.assertGreater(cliff_bpw, easy_bpw)

        # EvoPress with custom non-additive interaction evaluator
        def non_additive_eval(plan: dict[int, str]) -> float:
            base = sum(kl_curves[L][fmt] for L, fmt in plan.items())
            # Mild smoothness bonus for consistent cliff-layer precision
            switches = sum(1 for i in range(len(layers) - 1) if plan[layers[i]] != plan[layers[i + 1]])
            return base + 0.005 * switches

        evo_plan = he.solve_hybrid_plan(
            kl_curves, byte_costs, budget_gib=budget_gib, fixed_gib=fixed_gib,
            method="evopress", eval_fn=non_additive_eval, generations=25, population=8, offspring=16, seed=7,
        )
        self.assertTrue(evo_plan["summary"]["feasible"])
        self.assertLessEqual(evo_plan["summary"]["total_bytes"], evo_plan["summary"]["budget_bytes"])
        self.assertIn("eval_kl", evo_plan["summary"])

    def test_super_expert_detection_and_channel_bias_correction(self):
        torch.manual_seed(13)
        E, N, D = 16, 32, 48
        acts = torch.randn(E, N, D)
        acts[3, 5, 7] = 85.0
        acts[11, 2, 19] = -60.0
        det = he.detect_super_experts(acts, top_k=2)
        self.assertEqual(det["se_ids"].tolist(), [3, 11])
        self.assertGreater(float(det["outlier_ratios"][3].item()), 5.0)

        # Routed detection
        routed_outs = torch.randn(64, 2, D)
        routed_idx = torch.randint(0, E, (64, 2))
        routed_idx[10, 0] = 7
        routed_outs[10, 0, 3] = 99.0
        routed_idx[20, 1] = 14
        routed_outs[20, 1, 5] = -77.0
        det_r = he.detect_super_experts_from_routed(routed_outs, routed_idx, n_experts=E, top_k=2)
        self.assertEqual(det_r["se_ids"].tolist(), [7, 14])

        # Channel-wise bias correction (global & per-expert)
        true_bias = torch.randn(D) * 0.5
        y_q = torch.randn(128, D)
        y_t = y_q + true_bias + 0.01 * torch.randn(128, D)
        b_hat = he.fit_channel_bias_correction(y_t, y_q)
        self.assertEqual(tuple(b_hat.shape), (D,))
        mse_before = float((y_t - y_q).pow(2).mean().item())
        mse_after = float((y_t - (y_q + b_hat)).pow(2).mean().item())
        self.assertLess(mse_after, mse_before * 0.01)

        # Per-expert channel bias correction
        eids = torch.arange(128) % 4
        exp_bias = torch.randn(4, D)
        y_t_e = y_q + exp_bias[eids]
        b_exp = he.fit_channel_bias_correction(y_t_e, y_q, expert_ids=eids, n_experts=4, damping=0.0)
        self.assertLess(float((b_exp - exp_bias).abs().max().item()), 1e-5)

    def test_glm53_hybrid_repack_cliff_and_gdn_quant(self):
        dev = torch.device("cpu")
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Use d_in=256, d_mid=256 so GGML QK_K=256 block quantizers (Q4_K, TQ1_0) apply cleanly!
            model_dir = SyntheticMoEAdapter.create_fixture(
                td_p / "model", seed=9, vocab=64, hidden=256, inter=256, n_layers=2, n_experts=4, top_k=2,
            )
            torch.manual_seed(17)
            corpus_pt = td_p / "train.pt"
            torch.save(torch.randint(0, 64, (4, 8)), corpus_pt)
            adapter = SyntheticMoEAdapter()
            s1 = run_stage1(
                adapter, model_dir=str(model_dir), corpus_path=str(corpus_pt), out_dir=td_p / "s1",
                bpw=1.5, residual=False, cal_seqs=4, steps=2, batch_tokens=16,
                optimizer="fp32_adamw", shared_rank=8, shared_groups=2,
                device=dev, log=lambda *a, **kw: None,
            )

            t_gguf = td_p / "teacher_glm.gguf"
            o_gguf = td_p / "hybrid_glm.gguf"
            rng = np.random.default_rng(0)
            w = gguf.GGUFWriter(str(t_gguf), "glm-dsa")
            w.add_uint32("glm-dsa.block_count", 2)
            w.add_uint32("glm-dsa.expert_count", 4)
            for L in (0, 1):
                # GDN 2D dense projections -> should quantize to Q4_K with --gdn-type q4_k
                w.add_tensor(f"blk.{L}.attn_q.weight", rng.standard_normal((256, 256)).astype(np.float32))
                w.add_tensor(f"blk.{L}.ssm_out.weight", rng.standard_normal((256, 256)).astype(np.float32))
                # Sensitive tensors -> MUST stay FP32!
                w.add_tensor(f"blk.{L}.ssm_a", rng.standard_normal((1, 1, 16, 1)).astype(np.float32))
                w.add_tensor(f"blk.{L}.ssm_conv1d_q.weight", rng.standard_normal((1, 256, 1, 4)).astype(np.float32))
                w.add_tensor(f"blk.{L}.hc_attn_fn.weight", rng.standard_normal((256, 256)).astype(np.float32))
                w.add_tensor(f"blk.{L}.attn_norm.weight", np.ones((256,), dtype=np.float32))
                w.add_tensor(f"blk.{L}.ffn_gate_inp.weight", rng.standard_normal((4, 256)).astype(np.float32))
                # Routed expert stacks
                w.add_tensor(f"blk.{L}.ffn_gate_exps.weight", rng.standard_normal((4, 256, 256)).astype(np.float32))
                w.add_tensor(f"blk.{L}.ffn_up_exps.weight", rng.standard_normal((4, 256, 256)).astype(np.float32))
                w.add_tensor(f"blk.{L}.ffn_down_exps.weight", rng.standard_normal((4, 256, 256)).astype(np.float32))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()

            plan_path = td_p / "hybrid_plan.json"
            he.save_hybrid_plan({"layers": {"0": "littlebit_submoe", "1": "tq1_58"}}, plan_path)

            st = glm53_moe.repack(
                s1["artifact"], str(t_gguf), str(o_gguf),
                hybrid_plan=str(plan_path), gdn_type="q4_k",
                log=lambda *a, **kw: None,
            )
            self.assertEqual(st["hybrid_cliff_layers"], 1)
            self.assertEqual(st["gdn_quantized"], 4)

            rd = gguf.GGUFReader(str(o_gguf))
            tmap = {t.name: t for t in rd.tensors}
            # Layer 0 -> LittleBit Sub-MoE
            self.assertIn("blk.0.ffn_gate_exps.weight.lb.u_sign", tmap)
            self.assertIn("blk.0.ffn_gate_exps.weight.lb_shared.group_ids", tmap)
            self.assertNotIn("blk.0.ffn_gate_exps.weight", tmap)
            # Layer 1 -> Cliff layer quantized to TQ1_0
            self.assertIn("blk.1.ffn_gate_exps.weight", tmap)
            self.assertEqual(tmap["blk.1.ffn_gate_exps.weight"].tensor_type, gguf.GGMLQuantizationType.TQ1_0)
            self.assertNotIn("blk.1.ffn_gate_exps.weight.lb.u_sign", tmap)
            # GDN 2D dense projections -> Q4_K
            self.assertEqual(tmap["blk.0.attn_q.weight"].tensor_type, gguf.GGMLQuantizationType.Q4_K)
            self.assertEqual(tmap["blk.0.ssm_out.weight"].tensor_type, gguf.GGMLQuantizationType.Q4_K)
            # Sensitive tensors -> untouched F32
            for keep_nm in ("blk.0.ssm_a", "blk.0.ssm_conv1d_q.weight", "blk.0.hc_attn_fn.weight",
                            "blk.0.attn_norm.weight", "blk.0.ffn_gate_inp.weight"):
                self.assertEqual(tmap[keep_nm].tensor_type, gguf.GGMLQuantizationType.F32)

    def test_stage1_se_bias_and_stage2_hybrid_cliff(self):
        dev = torch.device("cpu")
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            model_dir = SyntheticMoEAdapter.create_fixture(
                td_p / "model", seed=21, vocab=64, hidden=64, inter=32, n_layers=2, n_experts=4, top_k=2,
            )
            torch.manual_seed(22)
            corpus_pt = td_p / "train.pt"
            eval_pt = td_p / "eval.pt"
            torch.save(torch.randint(0, 64, (4, 8)), corpus_pt)
            torch.save({"code": torch.randint(0, 64, (2, 8))}, eval_pt)
            adapter = SyntheticMoEAdapter()

            # Stage 1 trains ONLY layer 0 (leaving layer 1 for --cliff-teacher) + extracts SE + KBVQ bias
            s1 = run_stage1(
                adapter, model_dir=str(model_dir), corpus_path=str(corpus_pt), out_dir=td_p / "s1",
                bpw=1.5, residual=False, cal_seqs=4, steps=3, batch_tokens=16,
                optimizer="fp32_adamw", shared_rank=8, shared_groups=2,
                super_experts_k=1, fit_bias_correction=True,
                start_layer=0, end_layer=0,
                device=dev, log=lambda *a, **kw: None,
            )
            self.assertTrue(Path(s1["super_experts"]).exists())
            self.assertTrue(Path(s1["bias_correction"]).exists())

            # Build cliff-teacher GGUF providing layer 1 expert weights
            cliff_gguf = td_p / "cliff_L1.gguf"
            rng = np.random.default_rng(7)
            w = gguf.GGUFWriter(str(cliff_gguf), "glm-dsa")
            w.add_uint32("glm-dsa.block_count", 2)
            w.add_uint32("glm-dsa.expert_count", 4)
            w.add_tensor("blk.1.ffn_gate_exps.weight", rng.standard_normal((4, 32, 64)).astype(np.float16))
            w.add_tensor("blk.1.ffn_up_exps.weight", rng.standard_normal((4, 32, 64)).astype(np.float16))
            w.add_tensor("blk.1.ffn_down_exps.weight", rng.standard_normal((4, 64, 32)).astype(np.float16))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()

            # Verify PackedEPExperts bmm vs loop parity with BOTH SE bypass and KBVQ bias
            model = adapter.load_non_expert_backbone(str(model_dir), log=lambda *a, **kw: None)
            attach_artifact_to_model(
                adapter, model, s1["artifact"], 0, 4, dev,
                cliff_teacher=str(cliff_gguf),
                super_experts=s1["super_experts"],
                bias_correction=s1["bias_correction"],
                log=lambda *a, **kw: None,
            )
            p0 = adapter.get_layer_experts(model, 0)
            self.assertIsNotNone(p0.dn_se_local_ids)
            self.assertIsNotNone(p0.dn_bias)
            x_t = torch.randn(2, 8, 64)
            idx_t = torch.randint(0, 4, (2, 8, 2))
            w_t = torch.softmax(torch.randn(2, 8, 2), dim=-1)
            p0.use_fast_bmm = False
            y_loop = p0(x_t, idx_t, w_t)
            p0.use_fast_bmm = True
            y_bmm = p0(x_t, idx_t, w_t)
            self.assertLess(float((y_loop - y_bmm).abs().max().item()), 1e-4)

            # Cache teacher top-k logits & run hybrid Stage 2 (layer 0 LittleBit+SE+bias, layer 1 cliff, routers trained)
            run_cache_teacher(
                adapter, model_dir=str(model_dir), corpus_path=str(corpus_pt),
                eval_corpus_path=str(eval_pt), out_dir=td_p / "topk", topk=8, n_seqs=4,
                device=dev, log=lambda *a, **kw: None,
            )
            s2_out = td_p / "s2_hybrid.safetensors"
            s2 = run_train_e2e(
                adapter, model_dir=str(model_dir), artifact_path=s1["artifact"],
                topk_dir=str(td_p / "topk"), out_path=s2_out, eval_corpus_path=str(eval_pt),
                cliff_teacher=str(cliff_gguf),
                super_experts=s1["super_experts"],
                bias_correction=s1["bias_correction"],
                steps=2, grad_accum=1, micro_batch=2, optimizer="fp32_adamw",
                train_routers=True, router_lr=1e-4,
                device=dev, log=lambda *a, **kw: None,
            )
            self.assertTrue(s2_out.exists())
            self.assertTrue(Path(s2["routers_artifact"]).exists())


if __name__ == "__main__":
    unittest.main()
