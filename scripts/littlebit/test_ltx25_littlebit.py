#!/usr/bin/env python3
"""Comprehensive Python tests for Lightricks/LTX-2.5 LittleBit conversion, repacking,
official safetensors conversion, flow-matching LoRA training, and two-stage LittleBit QAT.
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

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
if os.path.join(_REPO_ROOT, "gguf-py") not in sys.path:
    sys.path.insert(1, os.path.join(_REPO_ROOT, "gguf-py"))

import gguf  # noqa: E402
import ltx25  # noqa: E402
import ltx25_qat  # noqa: E402


TINY_LTX25_CONFIG = {
    "transformer": {
        "num_layers": 2,
        "num_attention_heads": 4,
        "attention_head_dim": 16,
        "audio_num_attention_heads": 4,
        "audio_attention_head_dim": 8,
        "cross_attention_dim": 64,
        "audio_cross_attention_dim": 32,
        "caption_channels": 32,
        "in_channels": 16,
        "out_channels": 16,
        "audio_out_channels": 16,
        "norm_eps": 1e-6,
        "positional_embedding_theta": 10000.0,
        "rope_type": "split",
        "timestep_scale_multiplier": 1000.0,
        "av_ca_timestep_scale_multiplier": 1000.0,
        "connector_num_layers": 1,
        "connector_num_learnable_registers": 4,
        "connector_num_attention_heads": 4,
        "audio_connector_num_attention_heads": 4,
        "connector_norm_output": True,
        "connector_max_sequence_length": 8,
        "use_audio_video_cross_attention": True,
        "use_embeddings_connector": True,
        "causal_temporal_positioning": True,
        "use_middle_indices_grid": True,
        "use_keyframes_abs_pos_embedding": False,
        "norm_elementwise_affine": False,
        "text_encoder_norm_type": "PER_TOKEN_RMS",
        "positional_embedding_max_pos": [20, 2048, 2048],
        "audio_positional_embedding_max_pos": [20],
        "connector_positional_embedding_max_pos": [4096],
    },
    "scheduler": {
        "_class_name": "RectifiedFlowScheduler",
        "num_train_timesteps": 1000,
        "sampler": "LinearQuadratic",
        "shifting": None,
        "base_resolution": None,
    },
}


def build_tiny_ltx25_tensors(seed: int = 123, diffusers_names: bool = False) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    DIM_V, DIM_A, NH_V, NH_A = 64, 32, 4, 4
    IN_CH, OUT_CH, FF_V, FF_A = 16, 16, 64, 32
    tensors: dict[str, np.ndarray] = {}

    def add2d(name: str, out_d: int, in_d: int, scale: float = 0.08):
        tensors[name] = (rng.standard_normal((out_d, in_d)) * scale).astype(np.float32)

    def add1d(name: str, d: int, val: float = 0.0, jitter: float = 0.01):
        tensors[name] = (np.full((d,), val, dtype=np.float32) + rng.standard_normal((d,)) * jitter).astype(np.float32)

    def add_adaln(pre: str, dim: int, n_out: int):
        add2d(f"{pre}.emb.timestep_embedder.linear_1.weight", dim, 256, 0.05)
        add1d(f"{pre}.emb.timestep_embedder.linear_1.bias", dim)
        add2d(f"{pre}.emb.timestep_embedder.linear_2.weight", dim, dim, 0.05)
        add1d(f"{pre}.emb.timestep_embedder.linear_2.bias", dim)
        add2d(f"{pre}.linear.weight", n_out, dim, 0.05)
        add1d(f"{pre}.linear.bias", n_out)

    def add_attn(pre: str, dq: int, dkv: int, inner: int, dout: int, nh: int):
        qnk = "norm_q" if diffusers_names else "q_norm"
        knk = "norm_k" if diffusers_names else "k_norm"
        add2d(f"{pre}.to_q.weight", inner, dq, 0.1)
        add1d(f"{pre}.to_q.bias", inner)
        add2d(f"{pre}.to_k.weight", inner, dkv, 0.1)
        add1d(f"{pre}.to_k.bias", inner)
        add2d(f"{pre}.to_v.weight", inner, dkv, 0.1)
        add1d(f"{pre}.to_v.bias", inner)
        add2d(f"{pre}.to_out.0.weight", dout, inner, 0.1)
        add1d(f"{pre}.to_out.0.bias", dout)
        add1d(f"{pre}.{qnk}.weight", inner, 1.0, 0.02)
        add1d(f"{pre}.{knk}.weight", inner, 1.0, 0.02)
        add2d(f"{pre}.to_gate_logits.weight", nh, dq, 0.05)
        add1d(f"{pre}.to_gate_logits.bias", nh)

    p_in = "proj_in" if diffusers_names else "patchify_proj"
    ap_in = "audio_proj_in" if diffusers_names else "audio_patchify_proj"
    add2d(f"{p_in}.weight", DIM_V, IN_CH, 0.1)
    add1d(f"{p_in}.bias", DIM_V)
    add2d(f"{ap_in}.weight", DIM_A, IN_CH, 0.1)
    add1d(f"{ap_in}.bias", DIM_A)
    add2d("proj_out.weight", OUT_CH, DIM_V, 0.1)
    add1d("proj_out.bias", OUT_CH)
    add2d("audio_proj_out.weight", OUT_CH, DIM_A, 0.1)
    add1d("audio_proj_out.bias", OUT_CH)
    add2d("scale_shift_table", 2, DIM_V, 0.02)
    add2d("audio_scale_shift_table", 2, DIM_A, 0.02)

    adaln_names = [
        ("time_embed" if diffusers_names else "adaln_single", DIM_V, 9 * DIM_V),
        ("audio_time_embed" if diffusers_names else "audio_adaln_single", DIM_A, 9 * DIM_A),
        ("prompt_adaln" if diffusers_names else "prompt_adaln_single", DIM_V, 2 * DIM_V),
        ("audio_prompt_adaln" if diffusers_names else "audio_prompt_adaln_single", DIM_A, 2 * DIM_A),
        ("av_cross_attn_video_scale_shift" if diffusers_names else "av_ca_video_scale_shift_adaln_single", DIM_V, 4 * DIM_V),
        ("av_cross_attn_video_a2v_gate" if diffusers_names else "av_ca_a2v_gate_adaln_single", DIM_V, DIM_V),
        ("av_cross_attn_audio_scale_shift" if diffusers_names else "av_ca_audio_scale_shift_adaln_single", DIM_A, 4 * DIM_A),
        ("av_cross_attn_audio_v2a_gate" if diffusers_names else "av_ca_v2a_gate_adaln_single", DIM_A, DIM_A),
    ]
    for nm, dim, nout in adaln_names:
        add_adaln(nm, dim, nout)

    for bi in range(2):
        p = f"transformer_blocks.{bi}"
        add_attn(f"{p}.attn1", DIM_V, DIM_V, DIM_V, DIM_V, NH_V)
        add_attn(f"{p}.attn2", DIM_V, DIM_V, DIM_V, DIM_V, NH_V)
        add_attn(f"{p}.audio_attn1", DIM_A, DIM_A, DIM_A, DIM_A, NH_A)
        add_attn(f"{p}.audio_attn2", DIM_A, DIM_A, DIM_A, DIM_A, NH_A)
        add_attn(f"{p}.audio_to_video_attn", DIM_V, DIM_A, DIM_A, DIM_V, NH_A)
        add_attn(f"{p}.video_to_audio_attn", DIM_A, DIM_V, DIM_A, DIM_A, NH_A)
        add2d(f"{p}.ff.net.0.proj.weight", FF_V, DIM_V, 0.1)
        add2d(f"{p}.ff.net.2.weight", DIM_V, FF_V, 0.1)
        add2d(f"{p}.audio_ff.net.0.proj.weight", FF_A, DIM_A, 0.1)
        add1d(f"{p}.audio_ff.net.0.proj.bias", FF_A)
        add2d(f"{p}.audio_ff.net.2.weight", DIM_A, FF_A, 0.1)
        add1d(f"{p}.audio_ff.net.2.bias", DIM_A)
        add2d(f"{p}.scale_shift_table", 9, DIM_V, 0.02)
        add2d(f"{p}.audio_scale_shift_table", 9, DIM_A, 0.02)
        add2d(f"{p}.prompt_scale_shift_table", 2, DIM_V, 0.02)
        add2d(f"{p}.audio_prompt_scale_shift_table", 2, DIM_A, 0.02)
        v_a2v = "video_a2v_cross_attn_scale_shift_table" if diffusers_names else "scale_shift_table_a2v_ca_video"
        a_a2v = "audio_a2v_cross_attn_scale_shift_table" if diffusers_names else "scale_shift_table_a2v_ca_audio"
        add2d(f"{p}.{v_a2v}", 5, DIM_V, 0.02)
        add2d(f"{p}.{a_a2v}", 5, DIM_A, 0.02)

    for mname, dim, nh in (("video", DIM_V, NH_V), ("audio", DIM_A, NH_A)):
        pre = f"{mname}_connector" if diffusers_names else f"{mname}_embeddings_connector"
        blk_kw = "transformer_blocks" if diffusers_names else "transformer_1d_blocks"
        add2d(f"{pre}.learnable_registers", 4, dim, 0.05)
        bp = f"{pre}.{blk_kw}.0"
        add_attn(f"{bp}.attn1", dim, dim, dim, dim, nh)
        add2d(f"{bp}.ff.net.0.proj.weight", dim, dim, 0.1)
        add1d(f"{bp}.ff.net.0.proj.bias", dim)
        add2d(f"{bp}.ff.net.2.weight", dim, dim, 0.1)
        add1d(f"{bp}.ff.net.2.bias", dim)
    return tensors


def write_tiny_ltx25_gguf(path: str, seed: int = 123) -> None:
    tensors = build_tiny_ltx25_tensors(seed=seed, diffusers_names=False)
    w = gguf.GGUFWriter(path, "ltxv")
    w.add_string("config", json.dumps(TINY_LTX25_CONFIG))
    for name, arr in tensors.items():
        w.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def make_samples(n: int = 3, n_cond_frames: int = 1, seed: int = 42) -> list[dict]:
    rng = np.random.default_rng(seed)
    return [
        {
            "vid_x0": (rng.standard_normal((3, 2, 2, 16)) * 0.5).astype(np.float32),
            "aud_x0": (rng.standard_normal((4, 16)) * 0.5).astype(np.float32),
            "cond_v": (rng.standard_normal((4, 64)) * 0.5).astype(np.float32),
            "cond_a": (rng.standard_normal((4, 32)) * 0.5).astype(np.float32),
            "n_cond_frames": n_cond_frames,
        }
        for _ in range(n)
    ]


class TestLTX25LittleBitAndTraining(unittest.TestCase):
    def test_convert_gguf_and_safetensors_and_inspect(self):
        with tempfile.TemporaryDirectory() as td:
            dense_gguf = os.path.join(td, "dense.gguf")
            lb_gguf = os.path.join(td, "lb.gguf")
            lb_conn_gguf = os.path.join(td, "lb_conn.gguf")
            recon_gguf = os.path.join(td, "recon.gguf")
            lat_gguf = os.path.join(td, "lat.gguf")
            write_tiny_ltx25_gguf(dense_gguf, seed=101)

            stats = ltx25.convert_gguf_to_littlebit(
                in_path=dense_gguf,
                out_path=lb_gguf,
                bpw=2.0,
                residual=True,
                rank_align=8,
                act_bits=8,
                init_device="auto",
                dense_out=recon_gguf,
                save_latents=lat_gguf,
                log=lambda _: None,
            )
            self.assertEqual(stats["n_factored"], 56)
            self.assertGreater(stats["stored_bpw"], 0.5)
            info = ltx25.inspect_gguf(lb_gguf)
            self.assertEqual(info["architecture"], "ltxv")
            self.assertEqual(info["n_littlebit_linears"], 56)
            self.assertEqual(info["n_littlebit_residual"], 56)
            self.assertEqual(info["act_bits"], 8)

            # With --include-connectors (adds 2 connectors x 1 layer x 6 linears = 12 more = 68)
            stats_c = ltx25.convert_gguf_to_littlebit(
                in_path=dense_gguf, out_path=lb_conn_gguf, bpw=2.0, include_connectors=True,
                init_device="cpu", log=lambda _: None,
            )
            self.assertEqual(stats_c["n_factored"], 68)

            # Official Diffusers/ComfyUI safetensors -> LittleBit GGUF directly
            from safetensors.torch import save_file
            sf_path = os.path.join(td, "ltx25_diffusers.safetensors")
            sf_tensors = {k: torch.from_numpy(v) for k, v in build_tiny_ltx25_tensors(seed=202, diffusers_names=True).items()}
            save_file(sf_tensors, sf_path, metadata={"config": json.dumps(TINY_LTX25_CONFIG)})
            sf_out = os.path.join(td, "from_sf_lb.gguf")
            sf_stats = ltx25.convert_safetensors_to_gguf(
                [sf_path], sf_out, littlebit_bpw=2.0, init_device="auto", log=lambda _: None,
            )
            self.assertEqual(sf_stats["n_factored"], 56)
            sf_info = ltx25.inspect_gguf(sf_out)
            self.assertEqual(sf_info["n_littlebit_linears"], 56)

    def test_ltxs_roundtrip_and_lora_training_with_cond_mask(self):
        with tempfile.TemporaryDirectory() as td:
            dense_gguf = os.path.join(td, "dense.gguf")
            samp_path = os.path.join(td, "samples.ltxs")
            lora_out = os.path.join(td, "lora.gguf")
            write_tiny_ltx25_gguf(dense_gguf, seed=303)
            samples = make_samples(n=3, n_cond_frames=1, seed=7)
            ltx25_qat.save_ltxs_samples(samp_path, samples)
            loaded = ltx25_qat.load_ltxs_samples(samp_path)
            self.assertEqual(len(loaded), 3)
            np.testing.assert_allclose(loaded[0]["vid_x0"], samples[0]["vid_x0"])

            losses = ltx25_qat.train_lora(
                dense_gguf, loaded, lora_out, rank=4, alpha=8.0, targets="all", steps=8, lr=5e-3, device_str="auto"
            )
            self.assertEqual(len(losses), 8)
            self.assertTrue(all(np.isfinite(x) for x in losses))
            reader = gguf.GGUFReader(lora_out)
            self.assertEqual(len(reader.tensors), 56 * 2)  # 56 lora_a + 56 lora_b

    def test_stage1_sequential_distill_and_stage2_scales_only_and_e2e_qat(self):
        with tempfile.TemporaryDirectory() as td:
            dense_gguf = os.path.join(td, "dense.gguf")
            s1_pt = os.path.join(td, "stage1_factors.pt")
            s2_scales_gguf = os.path.join(td, "stage2_scales.gguf")
            s2_full_gguf = os.path.join(td, "stage2_full.gguf")
            write_tiny_ltx25_gguf(dense_gguf, seed=404)
            samples = make_samples(n=2, n_cond_frames=1, seed=11)

            # Stage 1: sequential error-compensating block distillation
            r1 = ltx25_qat.stage1_sequential_block_distill(
                dense_gguf, samples, s1_pt, bpw=2.0, residual=True, rank_align=8,
                steps_per_block=6, lr=5e-3, device_str="auto",
            )
            self.assertEqual(r1["n_factored"], 56)
            for first_l, last_l in r1["block_losses"]:
                self.assertLess(last_l, first_l)

            # Stage 2 Tier 2A: scales-only calibration starting from Stage 1 factors
            r2a = ltx25_qat.stage2_e2e_qat(
                dense_gguf, samples, s2_scales_gguf, init_factors_pt=s1_pt,
                bpw=2.0, scales_only=True, steps=10, lr=5e-3, flow_weight=0.0, device_str="auto",
            )
            self.assertLess(r2a["eval_after"], r2a["eval_before"])
            self.assertEqual(ltx25.inspect_gguf(s2_scales_gguf)["n_littlebit_linears"], 56)

            # Stage 2 Tier 2B: full latents with GSQ + RelaxQAT + QuEST
            r2b = ltx25_qat.stage2_e2e_qat(
                dense_gguf, samples, s2_full_gguf, init_factors_pt=s1_pt,
                bpw=2.0, scales_only=False, steps=10, lr=5e-3, flow_weight=0.0,
                gsq_anneal=True, relax_start=0.2, trust_radius=2.0, export_act_bits=8, device_str="auto",
            )
            self.assertLess(r2b["eval_after"], r2b["eval_before"])
            info_b = ltx25.inspect_gguf(s2_full_gguf)
            self.assertEqual(info_b["n_littlebit_linears"], 56)
            self.assertEqual(info_b["act_bits"], 8)


if __name__ == "__main__":
    unittest.main()
