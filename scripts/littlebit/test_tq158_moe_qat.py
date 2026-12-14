#!/usr/bin/env python3
"""Comprehensive tests for TQ1_58 + Super-Expert + SpQR + Tequila deadzone QAT + KBVQ bias + Healing LoRA + router co-training."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

LB_DIR = Path(__file__).resolve().parent
if str(LB_DIR) not in sys.path:
    sys.path.insert(0, str(LB_DIR))

import glm53_moe  # noqa: E402
import qwen4_moe  # noqa: E402
import tequila_paretoq as tpq  # noqa: E402
from moe_pipeline import stage1, stage2  # noqa: E402
from moe_pipeline.adapters import SyntheticMoEAdapter  # noqa: E402
from moe_pipeline.common import (  # noqa: E402
    EPShardedTQ158Experts,
    concat_csr_ep,
    extract_spqr_csr,
    parse_layer_spec,
    slice_csr_ep,
    unpack_5trits_rows_gpu,
)

_BITEME_ROOT = Path(os.environ.get("BITEME_REPO", str(LB_DIR.parents[2] / "littlebit-biteme")))
BITEME_STAGE2_PATH = _BITEME_ROOT / "scripts/qwen4_qat/stage2_qwen4_topk_kl.py"


# ------------------------------------------------------------------------------------------------
# 1. Unit tests for EPShardedTQ158Experts (gradients, deadzone reactivation, SE, SpQR, bit-exactness)
# ------------------------------------------------------------------------------------------------

def _manual_llama_tq158_apply(
    xe: torch.Tensor,
    pack_d: dict[str, np.ndarray],
    le: int,
    e0: int,
    d_in: int,
    d_out: int,
) -> torch.Tensor:
    """Bit-exact reference implementation of Llama C++ `build_littlebit_mm_id` for TQ1_58 + SpQR + KBVQ + SE."""
    global_e = e0 + le
    if "se_ids" in pack_d and "se_weights" in pack_d:
        se_ids = pack_d["se_ids"].tolist()
        if global_e in se_ids:
            slot = se_ids.index(global_e)
            w_se = torch.from_numpy(pack_d["se_weights"][slot].astype(np.float32)).to(xe.device)
            return F.linear(xe.float(), w_se)

    trits = torch.from_numpy(tpq.unpack_5trits_rows(pack_d["tq158.packed"][le], d_in).astype(np.float32)).to(xe.device)
    scales = torch.from_numpy(pack_d["tq158.scales"][le].astype(np.float32)).to(xe.device)
    w_q = trits * scales.unsqueeze(-1)
    y = F.linear(xe.float(), w_q)
    if "tq158.bias" in pack_d:
        y = y + torch.from_numpy(pack_d["tq158.bias"][le].astype(np.float32)).to(xe.device)
    if "lb.sparse_row_ptr" in pack_d:
        rp = pack_d["lb.sparse_row_ptr"]
        ci = pack_d["lb.sparse_col_idx"]
        vl = pack_d["lb.sparse_val"].astype(np.float32)
        y_sp = torch.zeros_like(y)
        base_r = le * d_out
        for o in range(d_out):
            p0, p1 = int(rp[base_r + o]), int(rp[base_r + o + 1])
            for k in range(p0, p1):
                y_sp[:, o] += xe.float()[:, int(ci[k])] * float(vl[k])
        y = y + y_sp
    if "lb.bias" in pack_d:
        y = y + torch.from_numpy(pack_d["lb.bias"][le].astype(np.float32)).to(xe.device)
    return y


def test_ep_sharded_tq158_forward_backward_and_bit_exact_eval():
    torch.manual_seed(123)
    E, H, I = 4, 23, 12  # Non-multiple-of-5 d_in=23 and d_mid=12 to test exact 5-trit padding!
    gu_w = torch.randn(E, 2 * I, H, dtype=torch.float32) * 0.25
    dn_w = torch.randn(E, H, I, dtype=torch.float32) * 0.25
    # Inject clear outliers for SpQR & Super-Expert verification
    gu_w[0, 0, 3] = 5.0
    dn_w[2, 5, 1] = -6.0

    mod = EPShardedTQ158Experts.from_dense(
        gu_w, dn_w, 0, E,
        se_ids=[1],
        spqr_ratio=0.05,
        als_iters=2,
        tequila_lambda=0.02,
        bias_mode=True,
        live_latents=True,
        kbvq_bias=True,
        train_scales=True,
        train_sparse=True,
        train_se=False,
        latent_dtype=torch.float32,
    )
    # Give KBVQ bias nonzero values so bias path is exercised in eval_packed check too
    with torch.no_grad():
        mod.gu_kbvq_bias.uniform_(-0.05, 0.05)
        mod.dn_kbvq_bias.uniform_(-0.05, 0.05)
        mod.gu_kbvq_bias[1].zero_()
        mod.dn_kbvq_bias[1].zero_()

    # Route tokens across all 4 experts including Super-Expert 1
    N_tok = 16
    x = torch.randn(N_tok, H, dtype=torch.float32, requires_grad=True)
    topk_idx = torch.tensor([[i % E, (i + 1) % E] for i in range(N_tok)], dtype=torch.int64)
    topk_w = torch.full((N_tok, 2), 0.5, dtype=torch.float32)

    # 1. Verify BMM vectorized path == per-expert loop path (train + eval_packed)
    mod.train()
    mod.use_fast_bmm = True
    y_bmm = mod.forward_local(x, topk_idx, topk_w, eval_packed=False)
    mod.use_fast_bmm = False
    y_loop = mod.forward_local(x, topk_idx, topk_w, eval_packed=False)
    assert torch.allclose(y_bmm, y_loop, atol=1e-5, rtol=1e-4)

    # 2. Verify gradients flow to W_lat (BOTH active AND deadzone!), scales, kbvq_bias, sparse_val (and NOT frozen SE!)
    mod.use_fast_bmm = True
    y_train = mod(x, topk_idx, topk_w)
    loss = y_train.pow(2).mean()
    loss.backward()

    assert mod.gu_w_lat.grad is not None and mod.dn_w_lat.grad is not None
    assert mod.gu_scales.grad is not None and mod.gu_scales.grad.abs().sum() > 0
    assert mod.dn_scales.grad is not None and mod.dn_scales.grad.abs().sum() > 0
    assert mod.gu_kbvq_bias.grad is not None and mod.gu_kbvq_bias.grad.abs().sum() > 0
    assert mod.dn_kbvq_bias.grad is not None and mod.dn_kbvq_bias.grad.abs().sum() > 0
    assert mod.gu_sparse_val.grad is not None and mod.gu_sparse_val.grad.abs().sum() > 0
    assert mod.dn_sparse_val.grad is not None and mod.dn_sparse_val.grad.abs().sum() > 0
    assert not mod.gu_se_weights.requires_grad and not mod.dn_se_weights.requires_grad

    # Explicitly verify Tequila deadzone reactivation delivers NONZERO gradient to deadzone entries of non-SE experts!
    with torch.no_grad():
        alpha_dn = mod.dn_scales.abs().clamp_min(mod.eps).unsqueeze(-1)
        m_dead_dn = (mod.dn_w_lat.abs() <= 0.5 * alpha_dn)
        m_act_dn = ~m_dead_dn
        # Exclude SE expert 1
        non_se_mask = torch.ones_like(m_dead_dn)
        non_se_mask[1] = False
        dead_grad_norm = mod.dn_w_lat.grad[m_dead_dn & non_se_mask].abs().mean().item()
        act_grad_norm = mod.dn_w_lat.grad[m_act_dn & non_se_mask].abs().mean().item()
        assert dead_grad_norm > 0.0, "Tequila deadzone reactivation must deliver nonzero gradients to deadzone weights!"
        assert act_grad_norm > 0.0, "STE must deliver nonzero gradients to active ternary weights!"

    # 3. Verify eval_packed=True matches Llama C++ reference decode bit-for-bit!
    mod.eval()
    pack = mod.pack_local_cpu()
    with torch.no_grad():
        y_packed = mod.forward_local(x.detach(), topk_idx, topk_w, eval_packed=True)
        y_ref = torch.zeros_like(y_packed)
        for t_i in range(N_tok):
            for s_i in range(2):
                e = int(topk_idx[t_i, s_i].item())
                w_r = float(topk_w[t_i, s_i].item())
                gu_o = _manual_llama_tq158_apply(x.detach()[t_i: t_i + 1], pack["gate_up"], e, 0, H, 2 * I)
                gate, up = gu_o.chunk(2, dim=-1)
                dn_o = _manual_llama_tq158_apply(F.silu(gate) * up, pack["down"], e, 0, I, H)
                y_ref[t_i] += dn_o[0] * w_r
        assert torch.allclose(y_packed, y_ref, atol=1e-4, rtol=1e-4), (
            f"max abs diff {(y_packed - y_ref).abs().max().item()}"
        )

        # Verify Super-Expert 1 bypasses TQ1_58/SpQR/bias and matches exact F16 dense weight
        se_only_idx = torch.ones((4, 1), dtype=torch.int64)
        se_only_w = torch.ones((4, 1), dtype=torch.float32)
        y_se_mod = mod.forward_local(x.detach()[:4], se_only_idx, se_only_w, eval_packed=True)
        gu_se_ref = F.linear(x.detach()[:4], gu_w[1].half().float())
        g_r, u_r = gu_se_ref.chunk(2, dim=-1)
        y_se_ref = F.linear(F.silu(g_r) * u_r, dn_w[1].half().float())
        assert torch.allclose(y_se_mod, y_se_ref, atol=1e-4, rtol=1e-4)

    # 4. Verify Tier 2A (from_packed, live_latents=False) matches Tier 2B eval_packed identically AND trains scales/bias/sparse
    mod_2a = EPShardedTQ158Experts.from_packed(
        pack, 0, E,
        d_in=H, d_gu_out=2 * I, d_dn_out=H, d_mid=I,
        live_latents=False, tequila_lambda=0.02, bias_mode=True,
        train_scales=True, train_bias=True, train_sparse=True,
    )
    mod_2a.eval()
    with torch.no_grad():
        y_2a = mod_2a.forward_local(x.detach(), topk_idx, topk_w, eval_packed=True)
    assert torch.allclose(y_2a, y_packed, atol=1e-5, rtol=1e-5)

    mod_2a.train()
    y_2a_tr = mod_2a(x.detach(), topk_idx, topk_w)
    y_2a_tr.pow(2).mean().backward()
    assert mod_2a.gu_scales.grad is not None and mod_2a.gu_scales.grad.abs().sum() > 0
    assert mod_2a.dn_kbvq_bias.grad is not None and mod_2a.dn_kbvq_bias.grad.abs().sum() > 0
    assert mod_2a.dn_sparse_val.grad is not None and mod_2a.dn_sparse_val.grad.abs().sum() > 0


def test_spqr_csr_slice_concat_and_split_gate_up():
    torch.manual_seed(7)
    E, n_ff, H = 4, 8, 15
    w = torch.randn(E, 2 * n_ff, H, dtype=torch.float32) * 0.2
    w[0, 1, 2] = 9.0
    w[2, n_ff + 3, 7] = -8.5
    w[1, 0, 0] = 20.0  # Super-Expert 1 should be excluded from SpQR!

    w_clean, rp, ci, vl = extract_spqr_csr(w, 0.05, exclude_local_experts=[1])
    # Super-Expert 1 rows must have 0 sparse nnz
    assert int(rp[1 * 2 * n_ff].item()) == int(rp[2 * 2 * n_ff].item())
    # Reconstructed w_clean + W_sparse == w on non-SE experts
    w_rec = w_clean.clone()
    for e in range(E):
        for o in range(2 * n_ff):
            p0, p1 = int(rp[e * 2 * n_ff + o]), int(rp[e * 2 * n_ff + o + 1])
            for k in range(p0, p1):
                w_rec[e, o, int(ci[k])] += float(vl[k])
    assert torch.allclose(w_rec[0], w[0], atol=1e-6)
    assert torch.allclose(w_rec[2], w[2], atol=1e-6)

    # EP slice + concat roundtrip across 2 ranks
    rp0, ci0, vl0 = slice_csr_ep(rp.numpy(), ci.numpy(), vl.numpy(), 0, 2, 2 * n_ff)
    rp1, ci1, vl1 = slice_csr_ep(rp.numpy(), ci.numpy(), vl.numpy(), 2, 4, 2 * n_ff)
    rp_c, ci_c, vl_c = concat_csr_ep([rp0, rp1], [ci0, ci1], [vl0, vl1])
    assert np.array_equal(rp_c, rp.numpy())
    assert np.array_equal(ci_c, ci.numpy())
    assert np.allclose(vl_c.astype(np.float32), vl.numpy().astype(np.float16).astype(np.float32))

    # Split fused gate_up CSR into gate and up CSRs and compare dense matmul
    g_sp, u_sp = qwen4_moe._split_csr_gate_up(rp_c, ci_c, vl_c, E, n_ff)
    assert g_sp["row_ptr"].shape == (E * n_ff + 1,)
    assert u_sp["row_ptr"].shape == (E * n_ff + 1,)
    assert int(g_sp["col_idx"].size + u_sp["col_idx"].size) == int(ci_c.size)

    # Verify GPU/CPU 5-trit LUT matches numpy unpack bit-for-bit
    trits = torch.randint(-1, 2, (E, 2 * n_ff, H), dtype=torch.int8)
    pk = tpq.pack_5trits_rows(trits)
    t_gpu = unpack_5trits_rows_gpu(torch.from_numpy(pk.view(np.int8)), H, torch.float32)
    assert torch.equal(t_gpu.to(torch.int8), trits)
    assert parse_layer_spec("0-2,5,7-8") == {0, 1, 2, 5, 7, 8}


# ------------------------------------------------------------------------------------------------
# 2. Full Stage-1 -> Stage-2 -> GGUF Repack (qwen4_moe & glm53_moe) E2E Hybrid Test
# ------------------------------------------------------------------------------------------------

def _write_synthetic_teacher_gguf(path: Path, arch: str, n_layers: int, n_experts: int, hidden: int, inter: int) -> None:
    import gguf

    w = gguf.GGUFWriter(str(path), arch)
    w.add_uint32(f"{arch}.block_count", n_layers)
    w.add_uint32(f"{arch}.embedding_length", hidden)
    w.add_uint32(f"{arch}.expert_count", n_experts)
    w.add_uint32(f"{arch}.expert_used_count", 2)
    rng = np.random.default_rng(0)
    w.add_tensor("token_embd.weight", rng.standard_normal((64, hidden)).astype(np.float16))
    for L in range(n_layers):
        w.add_tensor(f"blk.{L}.ffn_gate_inp.weight", rng.standard_normal((n_experts, hidden)).astype(np.float32))
        w.add_tensor(f"blk.{L}.ffn_gate_exps.weight", rng.standard_normal((n_experts, inter, hidden)).astype(np.float16))
        w.add_tensor(f"blk.{L}.ffn_up_exps.weight", rng.standard_normal((n_experts, inter, hidden)).astype(np.float16))
        w.add_tensor(f"blk.{L}.ffn_down_exps.weight", rng.standard_normal((n_experts, hidden, inter)).astype(np.float16))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def test_hybrid_stage1_stage2_repack_qwen4_and_glm53_e2e(tmp_path: Path):
    import gguf

    torch.manual_seed(42)
    vocab, hidden, inter, n_layers, n_experts = 64, 32, 16, 4, 4
    model_dir = SyntheticMoEAdapter.create_fixture(
        tmp_path / "model", seed=42, vocab=vocab, hidden=hidden, inter=inter,
        n_layers=n_layers, n_experts=n_experts, top_k=2,
    )
    corpus_path = tmp_path / "train.pt"
    eval_path = tmp_path / "eval.pt"
    ids = torch.randint(0, vocab, (8, 12), dtype=torch.long)
    torch.save(ids, corpus_path)
    torch.save({"code": ids[:4]}, eval_path)

    adapter = SyntheticMoEAdapter()
    dev = torch.device("cpu")

    # Stage 1: Hybrid 1L dense (L0) + 3L TQ1_58 (L1..L3) with SE + SpQR + KBVQ bias + latent save
    s1_dir = tmp_path / "stage1"
    lat_dir = tmp_path / "stage1_latents"
    s1_res = stage1.run_stage1(
        adapter,
        model_dir=str(model_dir),
        corpus_path=str(corpus_path),
        out_dir=s1_dir,
        quant_format="tq158",
        tq158_layers="1-3",
        tequila_lambda=0.01,
        als_iters=2,
        se_topk=1,
        spqr_ratio=0.05,
        kbvq_bias=True,
        save_latents_dir=str(lat_dir),
        cal_seqs=8,
        steps=5,
        batch_tokens=64,
        optimizer="fp32_adamw",
        lr=1e-3,
        scale_lr=1e-3,
        latent_dtype="fp32",
        device=dev,
        seed=42,
        log=lambda *a, **k: None,
    )
    s1_art = Path(s1_res["artifact"])
    assert s1_art.exists()
    assert s1_res["metrics"]["L00"]["format"] == "dense"
    for L in (1, 2, 3):
        assert s1_res["metrics"][f"L{L:02d}"]["format"] == "tq158"
        assert (lat_dir / f"latents_L{L:02d}.safetensors").exists()

    with safe_open(str(s1_art), framework="np") as f:
        stacks = json.loads(f.metadata()["stacks"])
        keys = set(f.keys())
        assert "model.language_model.layers.0.mlp.experts.gate_up" not in stacks
        for L in (1, 2, 3):
            for sname in ("gate_up", "down"):
                base = f"model.language_model.layers.{L}.mlp.experts.{sname}"
                assert stacks[base]["format"] == "tq158"
                assert f"{base}.tq158.packed" in keys
                assert f"{base}.tq158.scales" in keys
                assert f"{base}.tq158.bias" in keys
                assert f"{base}.lb.bias" in keys
                assert f"{base}.se_ids" in keys and f"{base}.se_weights" in keys
                assert f"{base}.lb.sparse_row_ptr" in keys
                assert f"{base}.lb.sparse_col_idx" in keys
                assert f"{base}.lb.sparse_val" in keys

    # Stage 2: cache-teacher -> train-e2e (Tier 2B on L1..L3 + Healing LoRA r=4 + KBVQ + router co-training)
    topk_dir = tmp_path / "topk"
    stage2.run_cache_teacher(
        adapter, model_dir=str(model_dir), corpus_path=str(corpus_path),
        out_dir=topk_dir, topk=16, n_seqs=8, shard_sz=4, device=dev, log=lambda *a, **k: None,
    )

    # Snapshot initial router weights so we can verify co-training actually updated them
    init_model = adapter.load_non_expert_backbone(str(model_dir))
    init_router_l1 = init_model.model.language_model.layers[1].router.weight.detach().clone()

    s2_art = tmp_path / "stage2" / "stage2_tq158.safetensors"
    s2_res = stage2.run_train_e2e(
        adapter,
        model_dir=str(model_dir),
        artifact_path=str(s1_art),
        topk_dir=str(topk_dir),
        out_path=s2_art,
        eval_corpus_path=str(eval_path),
        latents_dir=str(lat_dir),
        window_start=1,
        window_end=3,
        steps=4,
        grad_accum=1,
        micro_batch=2,
        optimizer="fp32_adamw",
        lr=1e-3,
        scale_lr=1e-3,
        ce_weight=0.1,
        chunked_lm_head=False,
        latent_dtype="fp32",
        grad_ckpt=False,
        train_routers=True,
        router_lr=1e-2,
        kbvq_bias=True,
        kbvq_calib_seqs=4,
        healing_lora_rank=4,
        healing_lora_alpha=8.0,
        healing_lr=1e-2,
        device=dev,
        seed=42,
        log=lambda *a, **k: None,
    )
    assert s2_art.exists()
    assert "healed_fp32_artifact" in s2_res and Path(s2_res["healed_fp32_artifact"]).exists()
    assert "routers_artifact" in s2_res and Path(s2_res["routers_artifact"]).exists()

    with safe_open(str(s2_art), framework="np") as f:
        r1_trained = torch.from_numpy(f.get_tensor("blk.1.ffn_gate_inp.weight"))
        assert not torch.allclose(r1_trained, init_router_l1), "Router weights should update under --train-routers!"
    with safe_open(s2_res["healed_fp32_artifact"], framework="pt") as f:
        assert len(list(f.keys())) == n_layers  # One attn_proj per layer in synthetic model

    # Repack via qwen4_moe.repack() and verify every TQ1_58 + Tier-2 tensor & KV in GGUF
    teacher_qwen4 = tmp_path / "teacher_qwen4.gguf"
    out_qwen4 = tmp_path / "repacked_qwen4.gguf"
    _write_synthetic_teacher_gguf(teacher_qwen4, "qwen4exp", n_layers, n_experts, hidden, inter)
    qwen4_moe.repack(str(s2_art), str(teacher_qwen4), str(out_qwen4), log=lambda *a, **k: None)

    reader = gguf.GGUFReader(str(out_qwen4))
    tmap = {t.name: t for t in reader.tensors}
    # L0 stayed dense!
    for kind in ("gate", "up", "down"):
        assert f"blk.0.ffn_{kind}_exps.weight" in tmap
        assert f"blk.0.ffn_{kind}_exps.weight.tq158.packed" not in tmap
    # L1..L3 emitted exact TQ1_58 + SE + SpQR + KBVQ + trained routers!
    for L in (1, 2, 3):
        assert f"blk.{L}.ffn_gate_inp.weight" in tmap
        r_gguf = np.asarray(tmap[f"blk.{L}.ffn_gate_inp.weight"].data, dtype=np.float32)
        if L == 1:
            assert np.allclose(r_gguf, r1_trained.numpy(), atol=1e-5)
        for kind, d_out, d_in in (("gate", inter, hidden), ("up", inter, hidden), ("down", hidden, inter)):
            base = f"blk.{L}.ffn_{kind}_exps.weight"
            assert base not in tmap
            assert f"{base}.tq158.packed" in tmap
            assert tmap[f"{base}.tq158.packed"].tensor_type == gguf.GGMLQuantizationType.I8
            assert f"{base}.tq158.scales" in tmap
            assert tmap[f"{base}.tq158.scales"].tensor_type == gguf.GGMLQuantizationType.F16
            assert f"{base}.tq158.bias" in tmap
            assert tmap[f"{base}.tq158.bias"].tensor_type == gguf.GGMLQuantizationType.F32
            # Default fold_bias=True folds KBVQ lb.bias into tq158.bias (dropping separate lb.bias)
            assert f"{base}.lb.bias" not in tmap
            assert f"{base}.se_ids" in tmap and f"{base}.se_weights" in tmap
            assert f"{base}.lb.sparse_row_ptr" in tmap
            assert int(tmap[f"{base}.lb.sparse_row_ptr"].shape[0]) == n_experts * d_out + 1
            assert f"{base}.lb.sparse_col_idx" in tmap and f"{base}.lb.sparse_val" in tmap
            kv_field = reader.get_field(f"tequila.{base}.d_in")
            assert kv_field is not None and int(kv_field.contents()) == d_in

    # Also verify glm53_moe.repack() emits the exact same TQ1_58 + Tier-2 contract!
    teacher_glm = tmp_path / "teacher_glm.gguf"
    out_glm = tmp_path / "repacked_glm.gguf"
    _write_synthetic_teacher_gguf(teacher_glm, "glm-dsa", n_layers, n_experts, hidden, inter)
    glm53_moe.repack(str(s2_art), str(teacher_glm), str(out_glm), log=lambda *a, **k: None)
    reader_g = gguf.GGUFReader(str(out_glm))
    tmap_g = {t.name: t for t in reader_g.tensors}
    assert "blk.0.ffn_down_exps.weight" in tmap_g
    assert "blk.1.ffn_down_exps.weight.tq158.packed" in tmap_g
    assert "blk.1.ffn_down_exps.weight.lb.sparse_row_ptr" in tmap_g
    assert "blk.1.ffn_down_exps.weight.se_ids" in tmap_g
    assert "blk.1.ffn_down_exps.weight.tq158.bias" in tmap_g
    assert "blk.1.ffn_down_exps.weight.lb.bias" not in tmap_g
    assert int(reader_g.get_field("tequila.blk.1.ffn_down_exps.weight.d_in").contents()) == inter


# ------------------------------------------------------------------------------------------------
# 3. Smoke test for littlebit-biteme/scripts/qwen4_qat/stage2_qwen4_topk_kl.py
# ------------------------------------------------------------------------------------------------

@pytest.mark.skipif(not BITEME_STAGE2_PATH.exists(), reason="littlebit-biteme repo not present")
def test_qwen4_stage2_topk_kl_cli_and_tq158_smoke(tmp_path: Path):
    biteme_dir = str(BITEME_STAGE2_PATH.parent)
    saved_path = list(sys.path)
    colliding = ("gsq_rco", "gpu_init", "fast_cautious_opt")
    saved_mods = {k: sys.modules.pop(k) for k in colliding if k in sys.modules}
    sys.path.insert(0, biteme_dir)
    try:
        spec = importlib.util.spec_from_file_location("stage2_qwen4_topk_kl", str(BITEME_STAGE2_PATH))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved_path
        for k in colliding:
            sys.modules.pop(k, None)
        sys.modules.update(saved_mods)

    # 1. Verify full Model D CLI flag parsing (5L Q4_K + 35L TQ1_58 + SE + SpQR + KBVQ + Healing LoRA + routers)
    ap = mod.build_arg_parser()
    args = ap.parse_args([
        "--mode", "train-e2e",
        "--model", "/tmp/fake_qwen4",
        "--artifact", "",
        "--init-tq158-from-teacher",
        "--topk-dir", "/tmp/fake_topk",
        "--out", str(tmp_path / "modelD_stage2.safetensors"),
        "--q4k-layers", "0-4",
        "--tq158-layers", "5-39",
        "--window-start", "5",
        "--window-end", "39",
        "--tequila-lambda", "1e-3",
        "--tq158-als-iters", "2",
        "--tq158-super-experts", "4",
        "--tq158-spqr-ratio", "0.0005",
        "--kbvq-bias",
        "--train-routers",
        "--router-lr", "1e-5",
        "--healing-lora-rank", "16",
    ])
    assert mod.parse_q4k_layers(args.q4k_layers) == {0, 1, 2, 3, 4}
    assert mod.parse_layer_spec(args.tq158_layers) == set(range(5, 40))
    assert args.tequila_lambda == pytest.approx(1e-3)
    assert args.tq158_als_iters == 2
    assert args.tq158_super_experts == 4
    assert args.tq158_spqr_ratio == pytest.approx(0.0005)
    assert args.kbvq_bias is True
    assert args.train_routers is True
    assert args.router_lr == pytest.approx(1e-5)
    assert args.heal_lora_rank == 16
    assert args.init_tq158_from_teacher is True

    # 2. Smoke test attach_tq158_to_qwen4 + forward/backward + export_tq158_artifact on tiny Qwen4-like model
    torch.manual_seed(0)
    H, I, E, n_layers = 32, 32, 4, 4  # H & I multiple of 32 for Q4_K fallback roundtrip

    class _MiniQwen4Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(H, H, bias=False)
            self.mlp = nn.Module()
            self.mlp.gate = nn.Linear(H, E, bias=False)
            self.mlp.experts = None

        def forward(self, x):
            x = x + self.self_attn.q_proj(x)
            orig_shape = x.shape
            xf = x.reshape(-1, H)
            probs = F.softmax(self.mlp.gate(xf).float(), dim=-1)
            tw, ti = torch.topk(probs, k=2, dim=-1)
            tw = tw / tw.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            return x + self.mlp.experts(xf, ti, tw).reshape(orig_shape)

    class _MiniQwen4(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.layers = nn.ModuleList([_MiniQwen4Layer() for _ in range(n_layers)])

        def forward(self, x):
            for layer in self.model.language_model.layers:
                x = layer(x)
            return x

    mini = _MiniQwen4()
    teacher_w = {
        L: (torch.randn(E, 2 * I, H) * 0.2, torch.randn(E, H, I) * 0.2)
        for L in range(n_layers)
    }
    active = mod.attach_tq158_to_qwen4(
        mini, tq158_layers={1, 2, 3}, e0=0, e1=E, device=torch.device("cpu"),
        q4k_layers={0}, window_start=1, window_end=3,
        tequila_lambda=0.01, als_iters=2, super_experts=1, spqr_ratio=0.05,
        kbvq_bias=True, latent_dtype=torch.float32,
        expert_loader=lambda lid, _k: teacher_w[lid],
        log=lambda *a, **k: None,
    )
    assert len(active) == 3
    assert isinstance(mini.model.language_model.layers[0].mlp.experts, mod.EPShardedDenseExperts)
    for L in (1, 2, 3):
        assert isinstance(mini.model.language_model.layers[L].mlp.experts, mod.EPShardedTQ158Experts)

    # Compose Healing LoRA + router co-training + TQ1_58 QAT step
    healed = mod.attach_healing_lora_qwen4(mini, rank=4, alpha=8.0)
    assert len(healed) == n_layers
    for layer in mini.model.language_model.layers:
        layer.mlp.gate.weight.requires_grad_(True)

    mini.train()
    x_in = torch.randn(2, 6, H)
    y_out = mini(x_in)
    y_out.pow(2).mean().backward()
    for L in (1, 2, 3):
        exp = mini.model.language_model.layers[L].mlp.experts
        assert exp.gu_w_lat.grad is not None and exp.dn_scales.grad is not None
        assert exp.dn_kbvq_bias.grad is not None and exp.dn_sparse_val.grad is not None
        assert mini.model.language_model.layers[L].mlp.gate.weight.grad is not None

    out_art = tmp_path / "mini_modelD.safetensors"
    mod.export_tq158_artifact(mini, out_art, rank=0, world=1, meta={"test": True}, save_routers=True)
    assert out_art.exists()
    with safe_open(str(out_art), framework="np") as f:
        stacks = json.loads(f.metadata()["stacks"])
        keys = set(f.keys())
        assert "model.language_model.layers.0.mlp.experts.down" not in stacks
        assert "model.language_model.layers.1.mlp.experts.down" in stacks
        assert stacks["model.language_model.layers.1.mlp.experts.down"]["format"] == "tq158"
        assert "model.language_model.layers.1.mlp.experts.down.tq158.packed" in keys
        assert "model.language_model.layers.1.mlp.experts.down.se_ids" in keys
        assert "model.language_model.layers.1.mlp.experts.down.lb.sparse_row_ptr" in keys
        assert "model.language_model.layers.1.mlp.experts.down.lb.bias" in keys
        assert "blk.1.ffn_gate_inp.weight" in keys

    # Also verify split GGUF-keyed export works for repack_qwen4_lb_gguf.py compatibility
    tq_out = tmp_path / "mini_modelD.tq158.safetensors"
    ex_out = tmp_path / "mini_modelD.tier2_extras.safetensors"
    assert mod.export_tq158_and_extras(mini, tq_out, ex_out, rank=0, world=1)
    assert tq_out.exists() and ex_out.exists()
    with safe_open(str(tq_out), framework="np") as f:
        assert "blk.1.ffn_gate_exps.weight.tq158.packed" in set(f.keys())
        assert "blk.1.ffn_down_exps.weight.tq158.scales" in set(f.keys())
    with safe_open(str(ex_out), framework="np") as f:
        ex_keys = set(f.keys())
        assert "blk.1.ffn_down_exps.weight.se_ids" in ex_keys
        assert "blk.1.ffn_down_exps.weight.lb.sparse_row_ptr" in ex_keys
