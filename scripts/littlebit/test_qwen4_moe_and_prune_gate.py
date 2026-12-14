"""Unit tests for native Llama `qwen4_moe.py` hybrid repacker (plus `glm53_moe` / `inkling_moe`
BITCOS + bias folding) and `prune_gate.py` multi-domain RCO pruning gate + BITCOS/E8 DP budget planner.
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
from safetensors.numpy import save_file as st_save_np

_LB_DIR = str(Path(__file__).resolve().parent)
if _LB_DIR not in sys.path:
    sys.path.insert(0, _LB_DIR)
_GGUF_PY = str(Path(__file__).resolve().parents[2] / "gguf-py")
if _GGUF_PY not in sys.path:
    sys.path.insert(0, _GGUF_PY)

import gguf  # noqa: E402
import glm53_moe  # noqa: E402
import inkling_moe  # noqa: E402
import prune_gate as pg  # noqa: E402
import qwen4_moe  # noqa: E402
import tequila_paretoq as tp  # noqa: E402


def _write_synthetic_qwen4_teacher(
    path: Path,
    *,
    n_layers: int = 4,
    n_experts: int = 4,
    d_model: int = 256,
    d_ff: int = 256,
    arch: str = "qwen4exp",
    seed: int = 123,
) -> dict[str, np.ndarray]:
    """Create a minimal valid synthetic GGUF teacher with realistic dense, GDN, router, and MoE tensors."""
    rng = np.random.default_rng(seed)
    writer = gguf.GGUFWriter(str(path), arch)
    writer.add_uint32(f"{arch}.block_count", n_layers)
    writer.add_uint32(f"{arch}.embedding_length", d_model)
    writer.add_uint32(f"{arch}.expert_count", n_experts)
    writer.add_uint32(f"{arch}.expert_feed_forward_length", d_ff)
    if arch == "qwen4exp":
        # GDN config: nk=2, nv=4 (v_per_k=2), hk=32, inner=128 -> hv=32 -> qkv_out = 2*2*32 + 128 = 256
        writer.add_uint32(f"{arch}.ssm.group_count", 2)
        writer.add_uint32(f"{arch}.ssm.time_step_rank", 4)
        writer.add_uint32(f"{arch}.ssm.state_size", 32)
        writer.add_uint32(f"{arch}.ssm.inner_size", 128)
    elif arch == "inkling2_loop":
        writer.add_uint32(f"{arch}.loop_num_passes", 3)

    tensors: dict[str, np.ndarray] = {}
    tensors["token_embd.weight"] = rng.standard_normal((32, d_model)).astype(np.float32) * 0.1
    tensors["per_layer_token_embd.weight"] = rng.standard_normal((32, d_model)).astype(np.float32) * 0.1
    tensors["output.weight"] = rng.standard_normal((32, d_model)).astype(np.float32) * 0.1
    for nm, arr in tensors.items():
        writer.add_tensor(nm, arr)

    for L in range(n_layers):
        layer_tensors = {
            f"blk.{L}.attn_norm.weight": np.ones((d_model,), dtype=np.float32),
            f"blk.{L}.attn_q.weight": rng.standard_normal((d_model, d_model)).astype(np.float32) * 0.1,
            f"blk.{L}.attn_qkv.weight": rng.standard_normal((d_model, d_model)).astype(np.float32) * 0.1,
            f"blk.{L}.ssm_a": rng.standard_normal((4,)).astype(np.float32) * 0.1,
            f"blk.{L}.ssm_dt.bias": rng.standard_normal((4,)).astype(np.float32) * 0.1,
            f"blk.{L}.ffn_gate_inp.weight": rng.standard_normal((n_experts, d_model)).astype(np.float32) * 0.1,
            f"blk.{L}.ffn_gate_exps.weight": rng.standard_normal((n_experts, d_ff, d_model)).astype(np.float32) * 0.1,
            f"blk.{L}.ffn_up_exps.weight": rng.standard_normal((n_experts, d_ff, d_model)).astype(np.float32) * 0.1,
            f"blk.{L}.ffn_down_exps.weight": rng.standard_normal((n_experts, d_model, d_ff)).astype(np.float32) * 0.1,
        }
        for nm, arr in layer_tensors.items():
            tensors[nm] = arr
            writer.add_tensor(nm, arr)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return tensors


def _build_synthetic_hybrid_artifact(
    path: Path,
    *,
    n_experts: int = 4,
    d_model: int = 256,
    d_ff: int = 256,
    tq_layers: tuple[int, ...] = (1, 2),
    lb_layers: tuple[int, ...] = (3,),
    seed: int = 77,
) -> dict[str, dict[str, np.ndarray]]:
    """Build a synthetic safetensors artifact containing TQ1_58 (+tq158.bias +lb.bias +SE +SpQR) and LittleBit layers."""
    rng = np.random.default_rng(seed)
    st_tensors: dict[str, np.ndarray] = {}
    stacks_meta: dict[str, dict] = {}
    tq_d_in: dict[str, int] = {}
    truth: dict[str, dict[str, np.ndarray]] = {}

    for L in tq_layers:
        for kind, d_out, d_in in (("gate_up", 2 * d_ff, d_model), ("down", d_model, d_ff)):
            stem = f"model.layers.{L}.mlp.experts.{kind}"
            u = rng.random((n_experts, d_out, d_in))
            trits = np.where(u < 0.52, 0, np.where(u < 0.76, 1, -1)).astype(np.int8)
            packed = tp.pack_5trits_rows(trits)
            scales = (rng.uniform(0.05, 0.25, size=(n_experts, d_out))).astype(np.float16)
            tq_b = (rng.standard_normal((n_experts, d_out)) * 0.05).astype(np.float32)
            kb_b = (rng.standard_normal((n_experts, d_out)) * 0.03).astype(np.float32)
            se_ids = np.array([0], dtype=np.int32)
            se_w = (rng.standard_normal((1, d_out, d_in)) * 0.1).astype(np.float16)

            # Simple 1-nnz-per-row SpQR CSR
            total_rows = n_experts * d_out
            row_ptr = np.arange(total_rows + 1, dtype=np.int32)
            col_idx = (np.arange(total_rows, dtype=np.int32) % d_in).astype(np.int32)
            val = np.full((total_rows,), 0.25, dtype=np.float16)

            st_tensors[f"{stem}.tq158.packed"] = packed
            st_tensors[f"{stem}.tq158.scales"] = scales
            st_tensors[f"{stem}.tq158.bias"] = tq_b
            st_tensors[f"{stem}.lb.bias"] = kb_b
            st_tensors[f"{stem}.se_ids"] = se_ids
            st_tensors[f"{stem}.se_weights"] = se_w
            st_tensors[f"{stem}.lb.sparse_row_ptr"] = row_ptr
            st_tensors[f"{stem}.lb.sparse_col_idx"] = col_idx
            st_tensors[f"{stem}.lb.sparse_val"] = val
            stacks_meta[stem] = {"format": "tq158", "experts": n_experts, "d_out": d_out, "d_in": d_in}
            tq_d_in[stem] = d_in

            if kind == "gate_up":
                truth[f"blk.{L}.ffn_gate_exps.weight"] = {
                    "trits": trits[:, :d_ff, :],
                    "scales": scales[:, :d_ff],
                    "tq_bias": tq_b[:, :d_ff],
                    "lb_bias": kb_b[:, :d_ff],
                }
                truth[f"blk.{L}.ffn_up_exps.weight"] = {
                    "trits": trits[:, d_ff:, :],
                    "scales": scales[:, d_ff:],
                    "tq_bias": tq_b[:, d_ff:],
                    "lb_bias": kb_b[:, d_ff:],
                }
            else:
                truth[f"blk.{L}.ffn_down_exps.weight"] = {
                    "trits": trits,
                    "scales": scales,
                    "tq_bias": tq_b,
                    "lb_bias": kb_b,
                }

    for L in lb_layers:
        rank = 8
        sh_rank = 8
        sh_groups = 2
        for kind, d_out, d_in in (("gate_up", 2 * d_ff, d_model), ("down", d_model, d_ff)):
            stem = f"model.layers.{L}.mlp.experts.{kind}"
            for pname in ("pri", "res"):
                st_tensors[f"{stem}.{pname}.u_bits"] = rng.integers(-128, 128, size=(n_experts, d_out, rank // 8), dtype=np.int8)
                st_tensors[f"{stem}.{pname}.v_bits"] = rng.integers(-128, 128, size=(n_experts, d_in, rank // 8), dtype=np.int8)
                st_tensors[f"{stem}.{pname}.h"] = rng.standard_normal((n_experts, d_out)).astype(np.float16)
                st_tensors[f"{stem}.{pname}.g"] = rng.standard_normal((n_experts, d_in)).astype(np.float16)
                st_tensors[f"{stem}.{pname}.l"] = rng.standard_normal((n_experts, rank)).astype(np.float16)
            st_tensors[f"{stem}.shared.u_bits"] = rng.integers(-128, 128, size=(sh_groups, d_out, sh_rank // 8), dtype=np.int8)
            st_tensors[f"{stem}.shared.v_bits"] = rng.integers(-128, 128, size=(sh_groups, d_in, sh_rank // 8), dtype=np.int8)
            st_tensors[f"{stem}.shared.h"] = rng.standard_normal((sh_groups, d_out)).astype(np.float16)
            st_tensors[f"{stem}.shared.g"] = rng.standard_normal((sh_groups, d_in)).astype(np.float16)
            st_tensors[f"{stem}.shared.l"] = rng.standard_normal((sh_groups, sh_rank)).astype(np.float16)
            st_tensors[f"{stem}.shared.alpha"] = np.ones((n_experts,), dtype=np.float32)
            st_tensors[f"{stem}.shared.group_ids"] = np.array([e % sh_groups for e in range(n_experts)], dtype=np.int32)
            st_tensors[f"{stem}.lb.bias"] = (rng.standard_normal((n_experts, d_out)) * 0.02).astype(np.float32)
            stacks_meta[stem] = {
                "format": "littlebit",
                "experts": n_experts,
                "d_out": d_out,
                "d_in": d_in,
                "rank": rank,
                "paths": ["pri", "res"],
                "shared_rank": sh_rank,
            }

    st_save_np(
        st_tensors,
        str(path),
        metadata={"stacks": json.dumps(stacks_meta), "tequila_d_in": json.dumps(tq_d_in)},
    )
    return truth


class TestQwen4HybridRepacker(unittest.TestCase):
    def test_qwen4_hybrid_mixed_formats_folded_bias_se_spqr_routers_healed(self):
        with tempfile.TemporaryDirectory(prefix="qwen4_hybrid_") as td:
            tmp = Path(td)
            teacher_gguf = tmp / "teacher_qwen4.gguf"
            artifact_st = tmp / "artifact.safetensors"
            routers_st = tmp / "routers.safetensors"
            healed_st = tmp / "healed_fp32.safetensors"
            out_gguf = tmp / "out_hybrid.gguf"

            teacher_tensors = _write_synthetic_qwen4_teacher(
                teacher_gguf, n_layers=4, n_experts=4, d_model=256, d_ff=256, arch="qwen4exp",
            )
            truth = _build_synthetic_hybrid_artifact(
                artifact_st, n_experts=4, d_model=256, d_ff=256, tq_layers=(1, 2), lb_layers=(3,),
            )

            # Trained router override for L1
            new_router_l1 = (teacher_tensors["blk.1.ffn_gate_inp.weight"] + 0.05).astype(np.float32)
            st_save_np({"blk.1.ffn_gate_inp.weight": new_router_l1}, str(routers_st))

            # Healing LoRA overrides for L0 attn_q and GDN attn_qkv (in HF grouped V-head layout -> must reorder cleanly!)
            w_q_healed = (teacher_tensors["blk.0.attn_q.weight"] * 1.01 + 1e-4).astype(np.float32)
            # Build HF-ordered qkv so that after _transform_healed_for_gguf (grouped -> tiled) it matches teacher closely!
            # Note: swapping axes (nk=2, v_per_k=2) is an involution, so applying reorder to donor gives HF layout!
            ssm_cfg = {"num_k_heads": 2, "num_v_heads": 4, "head_k_dim": 32, "head_v_dim": 32}
            w_qkv_hf = qwen4_moe._transform_healed_for_gguf(
                "blk.0.attn_qkv.weight", teacher_tensors["blk.0.attn_qkv.weight"] * 1.01, ssm_cfg
            )
            st_save_np(
                {
                    "model.layers.0.self_attn.q_proj.weight": w_q_healed,
                    "model.layers.0.linear_attn.in_proj_qkv.weight": w_qkv_hf,
                },
                str(healed_st),
            )

            stats = qwen4_moe.repack(
                str(artifact_st),
                str(teacher_gguf),
                str(out_gguf),
                q4k_layers="0",
                hybrid_plan={2: "bitcos"},
                routers=str(routers_st),
                healed_fp32=str(healed_st),
                se_quant="q4_k",
                dense_quant="q4_k",
                fold_bias=True,
                log=lambda *a, **k: None,
            )

            self.assertTrue(stats["has_tq158"])
            self.assertTrue(stats["has_bitcos"])
            self.assertTrue(stats["has_littlebit"])
            self.assertEqual(stats["stack_counts"]["q4_k"], 3)
            self.assertEqual(stats["stack_counts"]["tq158"], 3)
            self.assertEqual(stats["stack_counts"]["bitcos"], 3)
            self.assertEqual(stats["stack_counts"]["littlebit"], 3)
            self.assertEqual(stats["folded_bias_stacks"], 6)  # L1 (3) + L2 (3)
            self.assertEqual(stats["routers_replaced"], 1)
            self.assertEqual(stats["healed_replaced"], 2)

            reader = gguf.GGUFReader(str(out_gguf))
            tmap = {t.name: t for t in reader.tensors}

            # Metadata flags
            self.assertTrue(bool(reader.get_field("tequila.enabled").contents()))
            self.assertTrue(bool(reader.get_field("bitcos.enabled").contents()))
            self.assertTrue(bool(reader.get_field("littlebit.enabled").contents()))

            # L0: Native Q4_K cliff layer
            for kind in ("gate", "up", "down"):
                nm = f"blk.0.ffn_{kind}_exps.weight"
                self.assertIn(nm, tmap)
                self.assertEqual(tmap[nm].tensor_type, gguf.GGMLQuantizationType.Q4_K)

            # L1: TQ1_58 + folded bias (lb.bias dropped!) + SE (Q4_K) + SpQR + trained router
            np.testing.assert_allclose(
                np.asarray(tmap["blk.1.ffn_gate_inp.weight"].data, dtype=np.float32),
                new_router_l1,
                atol=1e-5,
            )
            for kind in ("gate", "up", "down"):
                base = f"blk.1.ffn_{kind}_exps.weight"
                self.assertIn(f"{base}.tq158.packed", tmap)
                self.assertEqual(tmap[f"{base}.tq158.packed"].tensor_type, gguf.GGMLQuantizationType.I8)
                self.assertIn(f"{base}.tq158.bias", tmap)
                self.assertNotIn(f"{base}.lb.bias", tmap)  # Folded into tq158.bias!
                expected_bias = truth[base]["tq_bias"] + truth[base]["lb_bias"]
                got_bias = np.asarray(tmap[f"{base}.tq158.bias"].data, dtype=np.float32).reshape(expected_bias.shape)
                np.testing.assert_allclose(got_bias, expected_bias, rtol=1e-5, atol=1e-6)
                self.assertIn(f"{base}.se_ids", tmap)
                self.assertEqual(tmap[f"{base}.se_weights"].tensor_type, gguf.GGMLQuantizationType.Q4_K)
                self.assertIn(f"{base}.lb.sparse_row_ptr", tmap)

            # L2: BITCOS + folded bias (lb.bias dropped!) + SE (Q4_K) + SpQR + exact bit unpack
            for kind in ("gate", "up", "down"):
                base = f"blk.2.ffn_{kind}_exps.weight"
                self.assertNotIn(f"{base}.tq158.packed", tmap)
                self.assertNotIn(f"{base}.lb.bias", tmap)  # Folded into bitcos.bias!
                self.assertIn(f"{base}.bitcos.bitmap", tmap)
                self.assertEqual(tmap[f"{base}.bitcos.bitmap"].tensor_type, gguf.GGMLQuantizationType.I8)
                self.assertEqual(tmap[f"{base}.bitcos.signs"].tensor_type, gguf.GGMLQuantizationType.I8)
                self.assertEqual(tmap[f"{base}.bitcos.row_nz_off"].tensor_type, gguf.GGMLQuantizationType.I32)
                self.assertEqual(tmap[f"{base}.bitcos.scales"].tensor_type, gguf.GGMLQuantizationType.F16)
                self.assertEqual(tmap[f"{base}.bitcos.bias"].tensor_type, gguf.GGMLQuantizationType.F32)
                self.assertEqual(int(reader.get_field(f"bitcos.d_in.{base}").contents()), 256)
                self.assertEqual(int(reader.get_field(f"tequila.d_in.{base}").contents()), 256)

                bm = np.asarray(tmap[f"{base}.bitcos.bitmap"].data).reshape(4, 256, 32)
                sg = np.asarray(tmap[f"{base}.bitcos.signs"].data).reshape(-1)
                off = np.asarray(tmap[f"{base}.bitcos.row_nz_off"].data).reshape(-1)
                np.testing.assert_array_equal(tp.bitcos_unpack_stack(bm, sg, off, 256), truth[base]["trits"])
                expected_bias = truth[base]["tq_bias"] + truth[base]["lb_bias"]
                got_bias = np.asarray(tmap[f"{base}.bitcos.bias"].data, dtype=np.float32).reshape(expected_bias.shape)
                np.testing.assert_allclose(got_bias, expected_bias, rtol=1e-5, atol=1e-6)
                self.assertIn(f"{base}.se_ids", tmap)
                self.assertIn(f"{base}.lb.sparse_row_ptr", tmap)

            # L3: LittleBit + Sub-MoE shared group_ids + separate lb.bias preserved
            for kind in ("gate", "up", "down"):
                base = f"blk.3.ffn_{kind}_exps.weight"
                self.assertIn(f"{base}.lb.u_sign", tmap)
                self.assertIn(f"{base}.lb_res.u_sign", tmap)
                self.assertIn(f"{base}.lb_shared.group_ids", tmap)
                self.assertIn(f"{base}.lb.bias", tmap)

            # Dense quant safety: output.weight stays >= Q6_K; embeddings, PLE, norms, ssm_* scalars stay F32
            self.assertEqual(tmap["blk.0.attn_q.weight"].tensor_type, gguf.GGMLQuantizationType.Q4_K)
            self.assertEqual(tmap["output.weight"].tensor_type, gguf.GGMLQuantizationType.Q6_K)
            self.assertEqual(tmap["token_embd.weight"].tensor_type, gguf.GGMLQuantizationType.F32)
            self.assertEqual(tmap["per_layer_token_embd.weight"].tensor_type, gguf.GGMLQuantizationType.F32)
            self.assertEqual(tmap["blk.0.attn_norm.weight"].tensor_type, gguf.GGMLQuantizationType.F32)
            self.assertEqual(tmap["blk.0.ssm_a"].tensor_type, gguf.GGMLQuantizationType.F32)
            self.assertEqual(tmap["blk.0.ssm_dt.bias"].tensor_type, gguf.GGMLQuantizationType.F32)

    def test_qwen4_no_fold_bias_opt_out_and_healed_cosine_guard(self):
        with tempfile.TemporaryDirectory(prefix="qwen4_optout_") as td:
            tmp = Path(td)
            teacher_gguf = tmp / "teacher.gguf"
            artifact_st = tmp / "artifact.safetensors"
            out_gguf = tmp / "out_unfolded.gguf"

            teacher_tensors = _write_synthetic_qwen4_teacher(
                teacher_gguf, n_layers=2, n_experts=2, d_model=64, d_ff=64, arch="qwen4exp",
            )
            _build_synthetic_hybrid_artifact(
                artifact_st, n_experts=2, d_model=64, d_ff=64, tq_layers=(0, 1), lb_layers=(),
            )

            # fold_bias=False must keep separate lb.bias alongside tq158.bias
            qwen4_moe.repack(
                str(artifact_st), str(teacher_gguf), str(out_gguf),
                fold_bias=False, log=lambda *a, **k: None,
            )
            reader = gguf.GGUFReader(str(out_gguf))
            tmap = {t.name: t for t in reader.tensors}
            self.assertIn("blk.0.ffn_down_exps.weight.tq158.bias", tmap)
            self.assertIn("blk.0.ffn_down_exps.weight.lb.bias", tmap)

            # Bad healed tensor (negated -> cos == -1.0 < 0.90) must fail cosine guard
            bad_healed = tmp / "bad_healed.safetensors"
            st_save_np({"model.layers.0.self_attn.q_proj.weight": -teacher_tensors["blk.0.attn_q.weight"]}, str(bad_healed))
            with self.assertRaises(ValueError):
                qwen4_moe.repack(
                    str(artifact_st), str(teacher_gguf), str(tmp / "fail.gguf"),
                    healed_fp32=str(bad_healed), log=lambda *a, **k: None,
                )

    def test_qwen4_hybrid_nestquant_e8_layer_repack(self):
        with tempfile.TemporaryDirectory(prefix="qwen4_e8_") as td:
            tmp = Path(td)
            teacher_gguf = tmp / "teacher_e8.gguf"
            artifact_st = tmp / "art_e8.safetensors"
            out_gguf = tmp / "out_e8.gguf"

            _write_synthetic_qwen4_teacher(
                teacher_gguf, n_layers=2, n_experts=2, d_model=64, d_ff=64, arch="qwen4exp",
            )
            _build_synthetic_hybrid_artifact(
                artifact_st, n_experts=2, d_model=64, d_ff=64, tq_layers=(0,), lb_layers=(),
            )

            stats = qwen4_moe.repack(
                str(artifact_st),
                str(teacher_gguf),
                str(out_gguf),
                bitcos=True,
                e8_layers="1",
                e8_group_size=64,
                log=lambda *a, **k: None,
            )
            self.assertEqual(stats["stack_counts"]["bitcos"], 3)
            self.assertEqual(stats["stack_counts"]["nestquant_e8"], 3)
            reader = gguf.GGUFReader(str(out_gguf))
            tmap = {t.name: t for t in reader.tensors}
            self.assertIn("blk.0.ffn_down_exps.weight.bitcos.bitmap", tmap)
            self.assertTrue(any(k.startswith("blk.1.ffn_down_exps.weight.e8.") for k in tmap))

    def test_glm53_and_inkling_bitcos_and_folded_bias(self):
        with tempfile.TemporaryDirectory(prefix="glm_inkling_bc_") as td:
            tmp = Path(td)
            artifact_st = tmp / "art.safetensors"
            truth = _build_synthetic_hybrid_artifact(
                artifact_st, n_experts=2, d_model=64, d_ff=64, tq_layers=(0, 1), lb_layers=(),
            )

            # GLM-5.3 BITCOS repack
            glm_teacher = tmp / "glm_teacher.gguf"
            glm_out = tmp / "glm_bitcos.gguf"
            _write_synthetic_qwen4_teacher(glm_teacher, n_layers=2, n_experts=2, d_model=64, d_ff=64, arch="glm-dsa")
            st_g = glm53_moe.repack(
                str(artifact_st), str(glm_teacher), str(glm_out),
                bitcos=True, fold_bias=True, log=lambda *a, **k: None,
            )
            self.assertTrue(st_g["has_bitcos"])
            self.assertEqual(st_g["folded_bias_stacks"], 6)
            rg = gguf.GGUFReader(str(glm_out))
            tg = {t.name: t for t in rg.tensors}
            base = "blk.0.ffn_down_exps.weight"
            self.assertTrue(bool(rg.get_field("bitcos.enabled").contents()))
            self.assertIn(f"{base}.bitcos.bitmap", tg)
            self.assertNotIn(f"{base}.lb.bias", tg)
            self.assertIn(f"{base}.se_ids", tg)
            self.assertIn(f"{base}.lb.sparse_row_ptr", tg)
            np.testing.assert_allclose(
                np.asarray(tg[f"{base}.bitcos.bias"].data, dtype=np.float32).reshape(2, 64),
                truth[base]["tq_bias"] + truth[base]["lb_bias"],
                rtol=1e-5, atol=1e-6,
            )

            # Inkling-2-Loop BITCOS repack
            ink_teacher = tmp / "ink_teacher.gguf"
            ink_out = tmp / "ink_bitcos.gguf"
            _write_synthetic_qwen4_teacher(ink_teacher, n_layers=2, n_experts=2, d_model=64, d_ff=64, arch="inkling2_loop")
            st_i = inkling_moe.repack(
                str(ink_teacher), str(artifact_st), str(ink_out),
                bitcos=True, fold_bias=True, log=lambda *a, **k: None,
            )
            self.assertTrue(st_i["has_bitcos"])
            self.assertFalse(st_i["has_tq158"])
            self.assertEqual(st_i["n_folded_bias_stacks"], 6)
            ri = gguf.GGUFReader(str(ink_out))
            ti = {t.name: t for t in ri.tensors}
            self.assertTrue(bool(ri.get_field("bitcos.enabled").contents()))
            self.assertIn(f"{base}.bitcos.bitmap", ti)
            self.assertNotIn(f"{base}.lb.bias", ti)
            self.assertIn(f"{base}.se_ids", ti)
            self.assertIn(f"{base}.lb.sparse_row_ptr", ti)


class _SyntheticDomainMoE(nn.Module):
    """Lightweight deterministic MoE model where different domains route to specific experts."""

    def __init__(self, n_experts: int = 8, vocab: int = 16) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.vocab = vocab
        self.keep_mask: torch.Tensor | None = None
        # Each expert outputs a distinct signature vector over vocab
        gen = torch.Generator().manual_seed(2026)
        self.expert_logits = nn.Parameter(torch.randn(n_experts, vocab, generator=gen) * 2.5, requires_grad=False)

    def set_keep_mask(self, masks: dict[int, torch.Tensor] | None) -> None:
        self.keep_mask = None if masks is None else masks[0].bool()

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        # input_ids encodes the target expert index per token (in [0, n_experts))
        # Router gives sharp score +5.0 to input_ids and 0.0 to other experts.
        b, s = input_ids.shape
        router_logits = torch.zeros(b, s, self.n_experts, device=input_ids.device)
        router_logits.scatter_(-1, input_ids.unsqueeze(-1), 5.0)
        if self.keep_mask is not None:
            pruned = ~self.keep_mask.to(input_ids.device)
            router_logits[..., pruned] = -1e9
        probs = torch.softmax(router_logits, dim=-1)
        return probs @ self.expert_logits.to(input_ids.device)


class TestPruneGateAndBudgetPlanner(unittest.TestCase):
    def test_bitcos_saves_over_200_mib_and_promotes_cliff_layer_on_qwen4_40l(self):
        sens = pg.DEFAULT_QWEN4_40L_SENSITIVITY
        self.assertEqual(len(sens), 40)

        # 1. On 40L Qwen4-35B-A3B (128E, 6.25 GiB budget), BITCOS + bias folding saves >200 MiB vs unfolded TQ1_58
        plan_128_q4k_bc = pg.plan_hybrid_moe_budget(
            sens,
            n_experts=128,
            d_model=2048,
            d_ff=512,
            budget_gib=6.25,
            dense_gib=1.72,
            allowed_formats=("q4_k", "bitcos"),
            se_topk=8,
            se_quant="q4_k",
            spqr_ratio=0.0015,
            fold_bias=True,
        )
        plan_128_q4k_tq = pg.plan_hybrid_moe_budget(
            sens,
            n_experts=128,
            d_model=2048,
            d_ff=512,
            budget_gib=6.25,
            dense_gib=1.72,
            allowed_formats=("q4_k", "tq158"),
            se_topk=8,
            se_quant="q4_k",
            spqr_ratio=0.0015,
            fold_bias=True,
        )
        self.assertLessEqual(plan_128_q4k_bc["bytes"]["total_bytes"], plan_128_q4k_bc["bytes"]["budget_bytes"])
        self.assertGreater(plan_128_q4k_bc["summary"]["bitcos_plus_fold_savings_mib_all_layers"], 200.0)
        # Promotes >=1 extra cliff layer to Q4_K (7 vs 6)!
        self.assertGreaterEqual(len(plan_128_q4k_bc["q4k_layers"]), len(plan_128_q4k_tq["q4k_layers"]) + 1)
        self.assertLess(plan_128_q4k_bc["summary"]["weighted_error"], plan_128_q4k_tq["summary"]["weighted_error"])

        # 2. With NestQuant E8 mid-tier enabled under 6.25 GiB, BITCOS promotes >=1 extra layer to NestQuant E8!
        plan_128_e8_bc = pg.plan_hybrid_moe_budget(
            sens,
            n_experts=128,
            d_model=2048,
            d_ff=512,
            budget_gib=6.25,
            dense_gib=1.72,
            allowed_formats=("q4_k", "nestquant_e8", "bitcos"),
            se_topk=8,
            se_quant="q4_k",
            spqr_ratio=0.0015,
            fold_bias=True,
        )
        plan_128_e8_tq = pg.plan_hybrid_moe_budget(
            sens,
            n_experts=128,
            d_model=2048,
            d_ff=512,
            budget_gib=6.25,
            dense_gib=1.72,
            allowed_formats=("q4_k", "nestquant_e8", "tq158"),
            se_topk=8,
            se_quant="q4_k",
            spqr_ratio=0.0015,
            fold_bias=True,
        )
        self.assertGreaterEqual(len(plan_128_e8_bc["e8_layers"]), len(plan_128_e8_tq["e8_layers"]) + 1)
        self.assertLess(plan_128_e8_bc["summary"]["weighted_error"], plan_128_e8_tq["summary"]["weighted_error"])

        # 3. On 160E 40L Qwen4-35B-A3B, BITCOS alone saves >200 MiB over TQ1_58 and lowers error across 128E vs 160E
        cmp = pg.compare_expert_counts(sens, (128, 160), budget_gib=6.25, dense_gib=1.72)
        self.assertGreater(cmp[160]["with_bitcos"]["summary"]["bitcos_savings_mib_all_layers"], 200.0)
        self.assertGreater(cmp[160]["weighted_error_delta"], 0.0)
        self.assertGreater(cmp[128]["weighted_error_delta"], 0.0)

    def test_multidomain_pruning_gate_picks_160e_when_128e_violates_domain_kl(self):
        # 8 logical expert buckets representing 256E -> 160E -> 128E:
        # Experts 0..3 used by prose/tools/reasoning; expert 4 specialized for code; experts 5..7 unused/rare.
        model = _SyntheticDomainMoE(n_experts=8, vocab=16)
        eval_by_domain = {
            "prose": torch.tensor([[0, 1, 0, 1, 0, 1]], dtype=torch.long),
            "tools": torch.tensor([[1, 2, 1, 2, 1, 2]], dtype=torch.long),
            "reasoning": torch.tensor([[2, 3, 2, 3, 2, 3]], dtype=torch.long),
            "code": torch.tensor([[4, 4, 4, 0, 4, 4]], dtype=torch.long),  # heavily relies on expert 4!
        }

        # 256E: keep all 8; 160E: keep experts 0..4 (drops unused 5..7); 128E: keep only 0..3 (drops code expert 4!)
        keep_masks_by_e = {
            256: {0: torch.tensor([True, True, True, True, True, True, True, True])},
            160: {0: torch.tensor([True, True, True, True, True, False, False, False])},
            128: {0: torch.tensor([True, True, True, True, False, False, False, False])},
        }

        report = pg.evaluate_pruning_candidates(
            model,
            eval_by_domain,
            keep_masks_by_e,
            max_kl_regression=0.05,
            max_domain_kl=0.10,
            log=lambda *a, **k: None,
        )

        self.assertTrue(report["gate_passed"])
        self.assertEqual(report["recommended_e"], 160)
        self.assertTrue(report["candidates"][256]["passed"])
        self.assertTrue(report["candidates"][160]["passed"])
        self.assertFalse(report["candidates"][128]["passed"])
        self.assertEqual(report["candidates"][128]["worst_domain"], "code")
        self.assertGreater(report["candidates"][128]["per_domain"]["code"]["kl"], 0.10)
        self.assertLess(report["candidates"][160]["per_domain"]["code"]["kl"], 0.05)
        self.assertGreaterEqual(report["candidates"][160]["mean_top1_agreement"], 0.99)
        # Ensure model state was cleanly restored to unpruned after evaluation
        self.assertIsNone(model.keep_mask)

        # When 128E ALSO keeps code expert 4 (only dropping unused experts), gate picks highest compression (128E)
        keep_masks_pass_128 = {
            256: keep_masks_by_e[256],
            160: keep_masks_by_e[160],
            128: {0: torch.tensor([True, True, True, True, True, False, False, False])},
        }
        report2 = pg.evaluate_pruning_candidates(
            model,
            eval_by_domain,
            keep_masks_pass_128,
            max_kl_regression=0.05,
            max_domain_kl=0.10,
            log=lambda *a, **k: None,
        )
        self.assertTrue(report2["gate_passed"])
        self.assertEqual(report2["recommended_e"], 128)


if __name__ == "__main__":
    unittest.main()
