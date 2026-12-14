"""End-to-end pytest suite for TriS-MoE Null-Space Projection, Shared Spectral Backbone,
KBVQ-MoE Channel Bias Correction, and Sub-1-Bit Entropy Codecs (Golomb-Rice, rANS, NWC)
plumbed into Stage-1 and Stage-2 MoE LittleBit pipelines.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open

_LB_DIR = str(Path(__file__).resolve().parent)
if _LB_DIR not in sys.path:
    sys.path.insert(0, _LB_DIR)

import glm53_moe  # noqa: E402
import gpu_init as gi  # noqa: E402
import qwen4_moe  # noqa: E402
import trismoe_entropy as te  # noqa: E402
from moe_pipeline.adapters import SyntheticMoEAdapter  # noqa: E402
from moe_pipeline.common import LocalEPExperts, unpack_signs_nd  # noqa: E402
from moe_pipeline import stage1, stage2  # noqa: E402


# ------------------------------------------------------------------------------------------------
# 1. CLI Argument Parsing Tests
# ------------------------------------------------------------------------------------------------

def test_stage1_cli_argument_parsing_defaults_and_flags():
    ap = stage1.build_arg_parser()
    base_argv = [
        "--adapter", "synthetic",
        "--model-dir", "/tmp/m",
        "--corpus", "/tmp/c.pt",
        "--out-dir", "/tmp/o",
    ]
    d = ap.parse_args(base_argv)
    assert d.trismoe_nullspace is False
    assert d.trismoe_act_rank == 32
    assert d.trismoe_energy_keep == pytest.approx(0.99)
    assert d.trismoe_shared_backbone_rank == 0
    assert d.kbvq_bias is False
    assert d.entropy_codec == "none"
    assert d.nwc_latent_dim == 4
    assert d.nwc_latent_bits == 3
    assert d.nwc_steps == 40

    for codec in ("golomb_rice", "rans", "nwc"):
        a = ap.parse_args(base_argv + [
            "--trismoe-nullspace",
            "--trismoe-act-rank", "16",
            "--trismoe-energy-keep", "0.95",
            "--trismoe-shared-backbone-rank", "8",
            "--kbvq-bias",
            "--entropy-codec", codec,
            "--nwc-latent-dim", "6",
            "--nwc-latent-bits", "4",
            "--nwc-steps", "20",
        ])
        assert a.trismoe_nullspace is True
        assert a.trismoe_act_rank == 16
        assert a.trismoe_energy_keep == pytest.approx(0.95)
        assert a.trismoe_shared_backbone_rank == 8
        assert a.kbvq_bias is True
        assert a.entropy_codec == codec
        assert a.nwc_latent_dim == 6
        assert a.nwc_latent_bits == 4
        assert a.nwc_steps == 20

    with pytest.raises(SystemExit):
        ap.parse_args(base_argv + ["--entropy-codec", "invalid_codec"])


def test_stage2_cli_argument_parsing_kbvq_bias():
    ap = stage2.build_arg_parser()
    base_argv = [
        "--adapter", "synthetic",
        "--mode", "train-e2e",
        "--model-dir", "/tmp/m",
        "--out", "/tmp/out.safetensors",
    ]
    d = ap.parse_args(base_argv)
    assert d.kbvq_bias is False
    assert d.kbvq_calib_seqs == 8

    a = ap.parse_args(base_argv + ["--kbvq-bias", "--kbvq-calib-seqs", "16"])
    assert a.kbvq_bias is True
    assert a.kbvq_calib_seqs == 16


# ------------------------------------------------------------------------------------------------
# 2. Null-Space Projection Activation-Space MSE Reduction
# ------------------------------------------------------------------------------------------------

def test_trismoe_nullspace_projection_reduces_activation_mse():
    torch.manual_seed(7)
    n_experts, d_in, d_mid = 4, 64, 32
    d_gu_out = 2 * d_mid
    n_seq, seq_len, top_k = 4, 32, 2

    gu_w = torch.randn(n_experts, d_gu_out, d_in, dtype=torch.float32) * 0.25
    dn_w = torch.randn(n_experts, d_in, d_mid, dtype=torch.float32) * 0.25

    # Low-rank routed activations living in an 8-dim active subspace per expert
    basis = torch.randn(8, d_in, dtype=torch.float32)
    coeffs = torch.randn(n_seq, seq_len, 8, dtype=torch.float32)
    x_moe = coeffs @ basis
    topk_idx = torch.randint(0, n_experts, (n_seq, seq_len, top_k), dtype=torch.int32)

    gu_proj, dn_proj, ns_metrics = stage1.apply_trismoe_nullspace_projection(
        gu_w, dn_w, x_moe, topk_idx, 0, n_experts,
        act_rank=12, energy_keep=0.99, n_iters=12,
    )
    assert ns_metrics["gate_up"]["experts_projected"] == n_experts
    assert ns_metrics["down"]["experts_projected"] == n_experts
    assert ns_metrics["gate_up"]["err_projected"] < ns_metrics["gate_up"]["err_naive"]
    assert ns_metrics["down"]["err_projected"] < ns_metrics["down"]["err_naive"]

    # Verify Dual-SVID initialization on null-space-projected weights yields lower activation-space MSE
    dev = torch.device("cpu")
    r_gu = 8
    init_raw = gi.factorize_stack_shared_basis_gpu(
        gu_w, r_gu, shared_rank=0, residual=False, device=dev, svd_mode="exact", latent_dtype=torch.float32,
    )
    init_ns = gi.factorize_stack_shared_basis_gpu(
        gu_proj, r_gu, shared_rank=0, residual=False, device=dev, svd_mode="exact", latent_dtype=torch.float32,
    )
    dn_dummy = gi.factorize_stack_shared_basis_gpu(
        dn_w, 8, shared_rank=0, residual=False, device=dev, svd_mode="exact", latent_dtype=torch.float32,
    )
    mod_raw = LocalEPExperts(init_raw, dn_dummy, 0, n_experts, latent_dtype=torch.float32)
    mod_ns = LocalEPExperts(init_ns, dn_dummy, 0, n_experts, latent_dtype=torch.float32)

    w_hat_raw = stage1.reconstruct_local_expert_weights(mod_raw, "gu", eval_packed=True)
    w_hat_ns = stage1.reconstruct_local_expert_weights(mod_ns, "gu", eval_packed=True)

    x_flat = x_moe.reshape(-1, d_in)
    mse_raw = 0.0
    mse_ns = 0.0
    for e in range(n_experts):
        y_true = F.linear(x_flat, gu_w[e])
        mse_raw += float(F.mse_loss(F.linear(x_flat, w_hat_raw[e]), y_true))
        mse_ns += float(F.mse_loss(F.linear(x_flat, w_hat_ns[e]), y_true))
    assert mse_ns < mse_raw, f"Expected null-space MSE {mse_ns:.6f} < raw MSE {mse_raw:.6f}"
    assert te.fit_shared_spectral_backbone is te.extract_shared_spectral_backbone
    assert te.NWCSharedDecoder is te.NWCWeightDecoder


# ------------------------------------------------------------------------------------------------
# 3. Direct Unit Test of Stage-1 Hooks (Shared Backbone + KBVQ Bias + Entropy Codecs)
# ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("codec", ["golomb_rice", "rans", "nwc"])
def test_stage1_hooks_shared_backbone_kbvq_and_entropy_roundtrip(codec: str):
    torch.manual_seed(11)
    n_experts, d_in, d_mid = 4, 32, 16
    d_gu_out = 2 * d_mid
    dev = torch.device("cpu")

    gu_w = torch.randn(n_experts, d_gu_out, d_in, dtype=torch.float32) * 0.25
    dn_w = torch.randn(n_experts, d_in, d_mid, dtype=torch.float32) * 0.25
    # Non-zero mean activations so systematic quantization bias drift is significant
    x_moe = torch.randn(4, 16, d_in, dtype=torch.float32) + 1.5
    topk_idx = torch.randint(0, n_experts, (4, 16, 2), dtype=torch.int32)
    topk_w = torch.full((4, 16, 2), 0.5, dtype=torch.float32)

    gu_init = gi.factorize_stack_shared_basis_gpu(
        gu_w, 8, shared_rank=0, residual=True, device=dev, svd_mode="exact", latent_dtype=torch.float32,
    )
    dn_init = gi.factorize_stack_shared_basis_gpu(
        dn_w, 8, shared_rank=0, residual=True, device=dev, svd_mode="exact", latent_dtype=torch.float32,
    )
    mod = LocalEPExperts(gu_init, dn_init, 0, n_experts, latent_dtype=torch.float32)
    layer_key = "model.language_model.layers.0.mlp.experts"

    res = stage1.apply_trismoe_stage1_hooks(
        mod, gu_w, dn_w, x_moe, topk_idx, topk_w, 0, n_experts,
        layer_key=layer_key,
        trismoe_shared_backbone_rank=4,
        kbvq_bias=True,
        entropy_codec=codec,
        nwc_latent_dim=4,
        nwc_latent_bits=3,
        nwc_steps=12,
    )

    extras = res["extra_tensors"]
    assert f"{layer_key}.gate_up.lb.bias" in extras
    assert f"{layer_key}.down.lb.bias" in extras
    assert extras[f"{layer_key}.gate_up.lb.bias"].shape == (n_experts, d_gu_out)
    assert extras[f"{layer_key}.gate_up.lb.bias"].dtype == np.float32
    assert extras[f"{layer_key}.down.lb.bias"].shape == (n_experts, d_in)
    assert extras[f"{layer_key}.down.lb.bias"].dtype == np.float32

    assert f"{layer_key}.gate_up.trismoe.B_shared" in extras
    assert extras[f"{layer_key}.gate_up.trismoe.B_shared"].shape == (4, d_in)
    assert extras[f"{layer_key}.gate_up.trismoe.U_shared"].shape == (n_experts, d_gu_out, 4)
    assert f"{layer_key}.down.trismoe.B_shared" in extras
    assert extras[f"{layer_key}.down.trismoe.B_shared"].shape == (4, d_mid)
    assert extras[f"{layer_key}.down.trismoe.U_shared"].shape == (n_experts, d_in, 4)

    kb = res["metrics"]["kbvq_bias"]
    assert kb["experts_fitted"] == n_experts
    assert kb["down_mse_after"] <= kb["down_mse_before"] + 1e-7
    assert kb["down_mean_drift_after"] < 1e-4

    # Verify entropy payload roundtrip
    payload = res["entropy_payload"]
    esum = res["entropy_summary"]
    assert len(payload) > 0
    assert esum["bpw_total"] > 0.0
    decoded = stage1.decode_layer_entropy_payload(payload, esum)
    assert len(decoded) > 0
    if codec in ("golomb_rice", "rans"):
        local_packed = mod.pack_local_cpu()
        for sname, rk in (("gate_up", mod.r_gu), ("down", mod.r_dn)):
            for pfx in mod.prefixes:
                for leaf in ("u_bits", "v_bits"):
                    tname = f"{layer_key}.{sname}.{pfx}.{leaf}"
                    expected = unpack_signs_nd(local_packed[sname][f"{pfx}.{leaf}"], rk).astype(np.int16)
                    np.testing.assert_array_equal(decoded[tname], expected)
    else:
        assert f"{layer_key}.gate_up" in decoded
        assert f"{layer_key}.down" in decoded
        assert decoded[f"{layer_key}.gate_up"].shape == (n_experts, d_gu_out, d_in)
        assert decoded[f"{layer_key}.down"].shape == (n_experts, d_in, d_mid)
        assert np.all(np.isfinite(decoded[f"{layer_key}.gate_up"]))
        assert np.all(np.isfinite(decoded[f"{layer_key}.down"]))


# ------------------------------------------------------------------------------------------------
# 4. End-to-End Synthetic Stage-1 Run (All TriS-MoE + KBVQ + Entropy Features)
# ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("codec", ["golomb_rice", "rans", "nwc"])
def test_stage1_end_to_end_synthetic_trismoe_kbvq_and_entropy(tmp_path: Path, codec: str):
    dev = torch.device("cpu")
    model_dir = SyntheticMoEAdapter.create_fixture(
        tmp_path / "model", seed=2, vocab=64, hidden=32, inter=16, n_layers=2, n_experts=4, top_k=2,
    )
    torch.manual_seed(3)
    train_ids = torch.randint(0, 64, (6, 24), dtype=torch.int32)
    corpus_pt = tmp_path / "train.pt"
    torch.save(train_ids, corpus_pt)

    out_dir = tmp_path / f"s1_{codec}"
    adapter = SyntheticMoEAdapter()
    s1_res = stage1.run_stage1(
        adapter,
        model_dir=str(model_dir),
        corpus_path=str(corpus_pt),
        out_dir=out_dir,
        bpw=2.0,
        residual=True,
        cal_seqs=6,
        steps=6,
        batch_tokens=64,
        optimizer="fp32_adamw",
        lr=2e-3,
        scale_lr=2e-3,
        block=16,
        latent_dtype="fp32",
        trismoe_nullspace=True,
        trismoe_act_rank=8,
        trismoe_energy_keep=0.99,
        trismoe_shared_backbone_rank=4,
        kbvq_bias=True,
        entropy_codec=codec,
        nwc_latent_dim=4,
        nwc_latent_bits=3,
        nwc_steps=10,
        device=dev,
        log=lambda *a, **kw: None,
    )

    art_path = Path(s1_res["artifact"])
    assert art_path.exists()
    assert Path(s1_res["entropy_bin"]).exists()
    assert Path(s1_res["entropy_json"]).exists()

    # Check safetensors contents: .lb.bias + .trismoe.B_shared/.U_shared
    with safe_open(str(art_path), framework="np") as f:
        keys = set(f.keys())
        stacks = json.loads(f.metadata()["stacks"])
        for L in (0, 1):
            base = f"model.language_model.layers.{L}.mlp.experts"
            for kind, d_out in (("gate_up", 32), ("down", 32)):
                assert f"{base}.{kind}.lb.bias" in keys
                b_arr = f.get_tensor(f"{base}.{kind}.lb.bias")
                assert b_arr.shape == (4, d_out)
                assert b_arr.dtype == np.float32
                assert f"{base}.{kind}.trismoe.B_shared" in keys
                assert f"{base}.{kind}.trismoe.U_shared" in keys
                assert "trismoe_shared_backbone" in stacks[f"{base}.{kind}"]

    # Verify repackers automatically discover `<name>.lb.bias`
    q_stacks = qwen4_moe._artifact_layer_stacks(str(art_path))
    g_stacks = glm53_moe._artifact_layer_stacks(str(art_path))
    for st_map in (q_stacks, g_stacks):
        for L in (0, 1):
            assert "bias" in st_map[L]["gate_up"]["paths"]
            assert "bias" in st_map[L]["down"]["paths"]
            assert st_map[L]["gate_up"]["paths"]["bias"].shape == (4, 32)
            assert st_map[L]["down"]["paths"]["bias"].shape == (4, 32)

    # Verify disk entropy artifact roundtrip
    decoded_all = stage1.decode_entropy_artifact(s1_res["entropy_bin"], s1_res["entropy_json"])
    assert set(decoded_all.keys()) == {"L00", "L01"}
    if codec in ("golomb_rice", "rans"):
        with safe_open(str(art_path), framework="np") as f:
            stacks = json.loads(f.metadata()["stacks"])
            for L, lkey in ((0, "L00"), (1, "L01")):
                base = f"model.language_model.layers.{L}.mlp.experts"
                for kind in ("gate_up", "down"):
                    rk = int(stacks[f"{base}.{kind}"]["rank"])
                    for pfx in stacks[f"{base}.{kind}"]["paths"]:
                        for leaf in ("u_bits", "v_bits"):
                            tname = f"{base}.{kind}.{pfx}.{leaf}"
                            exp = unpack_signs_nd(f.get_tensor(tname), rk).astype(np.int16)
                            np.testing.assert_array_equal(decoded_all[lkey][tname], exp)
    else:
        for lkey in ("L00", "L01"):
            for arr in decoded_all[lkey].values():
                assert np.all(np.isfinite(arr))

    # Verify per-layer metrics recorded
    for lkey in ("L00", "L01"):
        lm = s1_res["metrics"][lkey]
        assert "trismoe_nullspace" in lm
        assert "trismoe_shared_backbone" in lm
        assert "kbvq_bias" in lm
        assert "entropy_codec" in lm
        assert lm["kbvq_bias"]["down_mean_drift_after"] < 1e-4


# ------------------------------------------------------------------------------------------------
# 5. Stage-2 KBVQ Bias Calibration Helper & End-to-End Export
# ------------------------------------------------------------------------------------------------

def test_stage2_kbvq_bias_calibration_and_export(tmp_path: Path):
    dev = torch.device("cpu")
    model_dir = SyntheticMoEAdapter.create_fixture(
        tmp_path / "model", seed=5, vocab=64, hidden=32, inter=16, n_layers=2, n_experts=4, top_k=2,
    )
    torch.manual_seed(6)
    train_ids = torch.randint(0, 64, (6, 24), dtype=torch.int32)
    eval_by_dom = {"code": torch.randint(0, 64, (4, 24), dtype=torch.int32)}
    corpus_pt = tmp_path / "train.pt"
    eval_pt = tmp_path / "eval.pt"
    torch.save(train_ids, corpus_pt)
    torch.save(eval_by_dom, eval_pt)

    adapter = SyntheticMoEAdapter()
    s1_res = stage1.run_stage1(
        adapter,
        model_dir=str(model_dir),
        corpus_path=str(corpus_pt),
        out_dir=tmp_path / "s1",
        bpw=2.0,
        residual=True,
        cal_seqs=6,
        steps=5,
        batch_tokens=64,
        optimizer="fp32_adamw",
        lr=2e-3,
        scale_lr=2e-3,
        block=16,
        latent_dtype="fp32",
        device=dev,
        log=lambda *a, **kw: None,
    )

    topk_dir = tmp_path / "topk"
    stage2.run_cache_teacher(
        adapter,
        model_dir=str(model_dir),
        corpus_path=str(corpus_pt),
        eval_corpus_path=str(eval_pt),
        out_dir=topk_dir,
        topk=16,
        n_seqs=6,
        shard_sz=3,
        device=dev,
        log=lambda *a, **kw: None,
    )

    # End-to-end Stage-2 Tier 2A with --kbvq-bias enabled
    out_art = tmp_path / "stage2_kbvq.safetensors"
    s2_res = stage2.run_train_e2e(
        adapter,
        model_dir=str(model_dir),
        artifact_path=s1_res["artifact"],
        topk_dir=str(topk_dir),
        out_path=out_art,
        eval_corpus_path=str(eval_pt),
        window_start=-1,
        window_end=-1,
        steps=4,
        grad_accum=2,
        micro_batch=2,
        optimizer="fp32_adamw",
        scale_lr=2e-3,
        ce_weight=0.05,
        kbvq_bias=True,
        kbvq_calib_seqs=4,
        device=dev,
        log=lambda *a, **kw: None,
    )

    assert out_art.exists()
    assert "kbvq_bias" in s2_res
    for lkey in ("L00", "L01"):
        km = s2_res["kbvq_bias"][lkey]
        assert km["experts_fitted"] > 0
        assert km["down_mse_after"] <= km["down_mse_before"] + 1e-7
        assert km["down_mean_drift_after"] < 1e-4

    # Check `<name>.lb.bias` saved in Stage-2 safetensors & readable by both repackers
    with safe_open(str(out_art), framework="np") as f:
        keys = set(f.keys())
        meta = json.loads(f.metadata()["meta"])
        assert meta["kbvq_bias"] is True
        for L in (0, 1):
            base = f"model.language_model.layers.{L}.mlp.experts"
            assert f"{base}.gate_up.lb.bias" in keys
            assert f"{base}.down.lb.bias" in keys
            assert f.get_tensor(f"{base}.gate_up.lb.bias").shape == (4, 32)
            assert f.get_tensor(f"{base}.down.lb.bias").shape == (4, 32)

    q_stacks = qwen4_moe._artifact_layer_stacks(str(out_art))
    g_stacks = glm53_moe._artifact_layer_stacks(str(out_art))
    for st_map in (q_stacks, g_stacks):
        for L in (0, 1):
            assert "bias" in st_map[L]["gate_up"]["paths"]
            assert "bias" in st_map[L]["down"]["paths"]

    # Direct call to `calibrate_kbvq_biases_stage2` helper
    model = adapter.load_non_expert_backbone(str(model_dir), log=lambda *a, **kw: None)
    stage2.attach_artifact_to_model(
        adapter, model, s1_res["artifact"], 0, 4, dev, train_scales_only=False, log=lambda *a, **kw: None,
    )
    bias_tensors, bias_metrics = stage2.calibrate_kbvq_biases_stage2(
        adapter, model, str(model_dir), train_ids[:4], 0, 4, dev, batch_seqs=2, log=lambda *a, **kw: None,
    )
    assert len(bias_tensors) == 4  # 2 layers x (gate_up, down)
    for lkey in ("L00", "L01"):
        assert bias_metrics[lkey]["down_mean_drift_after"] < 1e-4
        assert bias_metrics[lkey]["down_mse_after"] <= bias_metrics[lkey]["down_mse_before"] + 1e-7
