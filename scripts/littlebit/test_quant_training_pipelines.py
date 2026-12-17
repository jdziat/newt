"""CPU unit tests for Quantization & Training Pipelines.

Covers:
  - TD-MoE 3D Cross-Expert Tucker Decomposition (`td_moe.py`)
  - FlatQuant + OSTQuant Learnable Kronecker Affine Flattening (`flatquant.py`)
  - ScaleSearch + Stochastic-Rounding NVFP4 (`nvfp4_scalesearch.py`)
  - QDA Reasoning-KL Recipe Search + WinQ Saddle-Point QAT (`qda_winq.py`)
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flatquant import (
    OSTQuantTransform,
    apply_exported_flatquant_ost,
    calibrate_flatquant_ost,
    export_flatquant_ost_tensors,
    fit_flatquant_kronecker,
    kurtosis_loss,
)
from nvfp4_scalesearch import (
    FP4AllTheWayLinear,
    e2m1_quantize_rtn,
    e4m3_quantize_unsigned,
    nvfp4_dequantize,
    nvfp4_naive_quantize,
    nvfp4_scalesearch_quantize,
    nvfp4_stochastic_round,
)
from qda_winq import (
    QDA_FORMAT_BPW,
    QDARecipeSearcher,
    WinQOptimizer,
    build_kl_curves_from_sensitivity,
    reasoning_weighted_kl,
    save_hybrid_plan,
)
from td_moe import (
    allocate_tdmoe_ranks,
    compute_layer_tucker_spectra,
    detect_tdmoe_super_experts,
    export_tdmoe_to_gguf_tensors,
    forward_tdmoe_expert,
    reconstruct_from_gguf_tensors,
    reconstruct_tdmoe,
    tucker_decompose_experts,
)

# ------------------------------------------------------------------------------------------------
# TD-MoE Tests
# ------------------------------------------------------------------------------------------------


def test_tdmoe_whitening_se_gguf_and_rank_alloc():
    torch.manual_seed(6001)
    n_exp, d_out, d_in = 12, 32, 48
    r_out, r_in = 12, 12

    # Construct anisotropic input activation distribution (strong 10-dim active subspace)
    active_basis, _ = torch.linalg.qr(torch.randn(d_in, d_in))
    eig_sqrt = torch.cat([torch.full((10,), 5.0), torch.full((d_in - 10,), 0.15)])
    n_tok = 160
    x_calib = (torch.randn(n_tok, d_in) * eig_sqrt.unsqueeze(0)) @ active_basis.T + 0.35
    x_mean = x_calib.mean(dim=0)
    cov_in = (x_calib.T @ x_calib) / float(n_tok)

    # Experts with shared structure plus distinct noise in inactive directions
    u_true = torch.randn(d_out, 10)
    v_true = torch.randn(d_in, 10)
    experts = torch.stack([
        (u_true @ torch.randn(10, 10) @ v_true.T) / 10.0 + 0.35 * torch.randn(d_out, d_in)
        for _ in range(n_exp)
    ], dim=0)

    # 1) Activation-aware whitening beats unwhitened Tucker in output space ||(W - W_hat) X||
    res_plain = tucker_decompose_experts(experts, r_out=r_out, r_in=r_in, cov_in=None, n_iters=10)
    res_white = tucker_decompose_experts(experts, r_out=r_out, r_in=r_in, cov_in=cov_in, damping=1e-4, n_iters=10)

    w_plain = reconstruct_tdmoe(res_plain)
    w_white = reconstruct_tdmoe(res_white)

    y_ref = torch.einsum("eoi,ni->eno", experts, x_calib)
    err_plain = float((y_ref - torch.einsum("eoi,ni->eno", w_plain, x_calib)).norm().item())
    err_white = float((y_ref - torch.einsum("eoi,ni->eno", w_white, x_calib)).norm().item())
    assert err_white < err_plain * 0.85, f"Expected whitened error < 0.85 * plain: {err_white:.4f} vs {err_plain:.4f}"

    # 2) Super-Expert exemption gives exact reconstruction on SE experts & protects normal experts
    experts_se = experts.clone()
    experts_se[2] = 25.0 * torch.randn(d_out, d_in)
    experts_se[9] = 30.0 * torch.randn(d_out, d_in)
    detected_se = detect_tdmoe_super_experts(experts_se, top_k=2)
    assert detected_se == [2, 9], f"Expected detected SE [2, 9], got {detected_se}"

    res_no_se = tucker_decompose_experts(experts_se, r_out=r_out, r_in=r_in, cov_in=cov_in, se_ids=None)
    res_se = tucker_decompose_experts(
        experts_se, r_out=r_out, r_in=r_in, cov_in=cov_in, se_ids=detected_se, x_mean=x_mean
    )
    w_se = reconstruct_tdmoe(res_se)
    w_no_se = reconstruct_tdmoe(res_no_se)

    # Exact reconstruction on Super-Experts
    for sid in detected_se:
        se_err = float((w_se[sid] - experts_se[sid]).abs().max().item())
        assert se_err < 1e-5, f"SE expert {sid} reconstruction error too high: {se_err}"

    # Non-SE experts also reconstructed more accurately when SE outliers are exempted
    normal_ids = [e for e in range(n_exp) if e not in detected_se]
    err_norm_with_se = float((w_se[normal_ids] - experts_se[normal_ids]).norm().item())
    err_norm_no_se = float((w_no_se[normal_ids] - experts_se[normal_ids]).norm().item())
    assert err_norm_with_se < err_norm_no_se, "SE exemption should improve normal expert reconstruction"

    # KBVQ lb.bias removes mean output drift on normal experts
    assert res_se.lb_bias is not None and res_se.lb_bias.shape == (n_exp, d_out)
    for e in normal_ids[:3]:
        y_true_mean = (x_calib @ experts_se[e].T).mean(dim=0)
        y_fact_mean = forward_tdmoe_expert(x_calib, res_se, e).mean(dim=0)
        assert float((y_true_mean - y_fact_mean).abs().max().item()) < 1e-4

    # 3) GGUF export shapes & exact round-trip reconstruction (< 1e-5 in f32 export)
    base = "blk.0.ffn_down_exps"
    gguf_t = export_tdmoe_to_gguf_tensors(base, res_se, uv_dtype="f32", core_dtype="f32", se_dtype="f32")
    assert tuple(gguf_t[f"{base}.tdmoe.u"].shape) == (d_out, r_out)
    assert tuple(gguf_t[f"{base}.tdmoe.v"].shape) == (r_in, d_in)
    assert tuple(gguf_t[f"{base}.tdmoe.core"].shape) == (n_exp, r_out, r_in)
    assert tuple(gguf_t[f"{base}.se_ids"].shape) == (2,)
    assert tuple(gguf_t[f"{base}.se_weights"].shape) == (2, d_out, d_in)
    assert tuple(gguf_t[f"{base}.lb.bias"].shape) == (n_exp, d_out)

    w_gguf, b_gguf = reconstruct_from_gguf_tensors(base, gguf_t)
    assert float((w_gguf - w_se).abs().max().item()) < 1e-5
    assert b_gguf is not None and float((b_gguf - res_se.lb_bias).abs().max().item()) < 1e-6

    # Also verify K-group clustering & quantized core modes work cleanly
    res_k2 = tucker_decompose_experts(experts, r_out=8, r_in=8, n_groups=2, core_quant="q4_k")
    gguf_k2 = export_tdmoe_to_gguf_tensors("blk.1.ffn_gate_exps", res_k2, uv_dtype="f32", core_dtype="f32")
    assert tuple(gguf_k2["blk.1.ffn_gate_exps.tdmoe.u"].shape) == (2, d_out, 8)
    assert tuple(gguf_k2["blk.1.ffn_gate_exps.tdmoe.v"].shape) == (2, 8, d_in)
    w_k2_gguf, _ = reconstruct_from_gguf_tensors("blk.1.ffn_gate_exps", gguf_k2)
    assert float((w_k2_gguf - reconstruct_tdmoe(res_k2)).abs().max().item()) < 1e-5

    # 4) 3D Rank Allocator respects budget and prioritizes flat-spectrum layer
    e_low = torch.stack([torch.randn(d_out, 4) @ torch.randn(4, d_in) for _ in range(n_exp)])
    e_flat = torch.randn(n_exp, d_out, d_in)
    spectra = {
        0: compute_layer_tucker_spectra(e_low),
        1: compute_layer_tucker_spectra(e_flat),
    }
    alloc = allocate_tdmoe_ranks(spectra, target_bpw=3.2, core_bpw=4.5, rank_step=4, min_rank=4)
    assert alloc["feasible"] is True
    assert alloc["avg_bpw"] <= 3.2 + 1e-4
    r0_o, r0_i = alloc["ranks"][0]
    r1_o, r1_i = alloc["ranks"][1]
    assert r1_o * r1_i > r0_o * r0_i, f"Flat-spectrum layer should get larger core rank: L0={(r0_o, r0_i)}, L1={(r1_o, r1_i)}"


# ------------------------------------------------------------------------------------------------
# FlatQuant + OSTQuant Tests
# ------------------------------------------------------------------------------------------------


def test_flatquant_ostquant():
    torch.manual_seed(7001)
    n_tok, d_in, d_out = 96, 64, 48

    # Heavy-tailed outlier activations + heterogeneous column-scale weights
    x = 0.25 * torch.randn(n_tok, d_in)
    x[:, 3] *= 32.0
    x[:, 17] *= 28.0
    x[:, 41] *= 24.0

    w = 0.20 * torch.randn(d_out, d_in)
    w[:, 11] *= 10.0
    w[:, 53] *= 12.0
    bias = 0.05 * torch.randn(d_out)

    # Backwards compatibility check on legacy FlatQuant API
    tr_legacy = fit_flatquant_kronecker(x, orthogonal=True, steps=40, lr=0.06)
    assert float(kurtosis_loss(tr_legacy(x)).item()) < float(kurtosis_loss(x).item()) * 0.45

    # Exact inverse on OSTQuantTransform (both orthogonal and non-orthogonal)
    for orth in (True, False):
        tr = OSTQuantTransform(dim=d_in, orthogonal=orth, use_pre_scale=True)
        with torch.no_grad():
            tr.log_s_post.uniform_(-0.7, 0.7)
            assert tr.log_s_pre is not None
            tr.log_s_pre.uniform_(-0.7, 0.7)
        x_t = tr(x, inverse=False)
        x_rec = tr(x_t, inverse=True)
        assert float((x - x_rec).abs().max().item()) < 1e-4, f"OSTQuant inverse mismatch (orth={orth})"

        w_t = tr.transform_weight(w)
        y_ref = x @ w.T
        y_t = x_t @ w_t.T
        assert float((y_ref - y_t).abs().max().item()) < 1e-4, f"W'X' != WX (orth={orth})"

    # Calibrate FlatQuant + OSTQuant for W4A4 quantization on heavy-tailed outliers
    mod, stats = calibrate_flatquant_ost(
        w, x, bias=bias, w_bits=4, a_bits=4, orthogonal=True, use_pre_scale=True, steps=120, lr=0.06
    )
    assert stats["pre_quant_max_err"] < 1e-4, f"Pre-quant equivalence failed: {stats['pre_quant_max_err']}"
    assert stats["mse_after"] < stats["mse_before"] * 0.35, f"Expected >65% MSE drop: {stats}"
    assert stats["snr_gain_db"] > 4.0, f"Expected >4 dB SNR gain on heavy-tailed outliers, got {stats['snr_gain_db']:.2f} dB"

    # GGUF export convention & exact forward reconstruction from exported tensors
    base = "blk.0.attn_q"
    exported = export_flatquant_ost_tensors(base, mod)
    assert tuple(exported[f"{base}.weight.fq.pl"].shape) == (mod.transform.d_l, mod.transform.d_l)
    assert tuple(exported[f"{base}.weight.fq.pr"].shape) == (mod.transform.d_r, mod.transform.d_r)
    assert tuple(exported[f"{base}.weight.ost.scale"].shape) == (d_in,)
    assert tuple(exported[f"{base}.weight"].shape) == (d_out, d_in)
    assert tuple(exported[f"{base}.bias"].shape) == (d_out,)

    y_exported = apply_exported_flatquant_ost(base, exported, x)
    y_true = x @ w.T + bias
    assert float((y_exported - y_true).abs().max().item()) < 1e-4


# ------------------------------------------------------------------------------------------------
# ScaleSearch + Stochastic-Rounding NVFP4 Tests
# ------------------------------------------------------------------------------------------------


def test_nvfp4_scalesearch_sr_and_guard():
    torch.manual_seed(8001)

    # 1) Exact E2M1 & E4M3FN spot checks
    sample = torch.tensor([-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    _, dq_e2m1 = e2m1_quantize_rtn(sample)
    assert torch.allclose(sample, dq_e2m1, atol=1e-7)

    sc_vals = torch.tensor([0.0, 2.0 ** -9, 1.0, 1.875, 448.0])
    sc_codes, sc_dq = e4m3_quantize_unsigned(sc_vals, mode="nearest")
    assert torch.allclose(sc_vals, sc_dq, atol=1e-7)
    assert int(sc_codes[-1].item()) == 126

    # 2) ScaleSearch beats naive absmax NVFP4 MSE by >10% on Gaussian and heavy-tailed outlier tensors
    n = 4096
    x_gauss = torch.randn(64, 64)
    dq_naive_g, packed_naive_g = nvfp4_naive_quantize(x_gauss, return_packed=True)
    dq_ss_g, packed_ss_g = nvfp4_scalesearch_quantize(x_gauss, refine_global=True, return_packed=True)

    # Verify exact 4.5 bpw packing and bit-exact dequantize roundtrip
    assert packed_ss_g.packed_nibbles.shape == (n // 16, 8)
    assert packed_ss_g.block_scales_e4m3.shape == (n // 16,)
    assert torch.allclose(nvfp4_dequantize(packed_ss_g), dq_ss_g, atol=1e-7)
    assert torch.allclose(nvfp4_dequantize(packed_naive_g), dq_naive_g, atol=1e-7)

    mse_naive_g = float((x_gauss - dq_naive_g).pow(2).mean().item())
    mse_ss_g = float((x_gauss - dq_ss_g).pow(2).mean().item())
    rel_gain_g = 1.0 - mse_ss_g / mse_naive_g
    assert rel_gain_g > 0.10, f"ScaleSearch Gaussian MSE gain too small: {rel_gain_g * 100:.2f}%"

    x_out = torch.distributions.StudentT(3.0).sample((64, 64))
    dq_naive_o = nvfp4_naive_quantize(x_out)
    dq_ss_o = nvfp4_scalesearch_quantize(x_out, alpha_min=0.75, alpha_max=1.05, n_steps=31, refine_global=True)
    mse_naive_o = float((x_out - dq_naive_o).pow(2).mean().item())
    mse_ss_o = float((x_out - dq_ss_o).pow(2).mean().item())
    rel_gain_o = 1.0 - mse_ss_o / mse_naive_o
    assert rel_gain_o > 0.10, f"ScaleSearch heavy-tailed outlier MSE gain too small: {rel_gain_o * 100:.2f}%"

    # 3) Stochastic rounding is unbiased over repeated draws
    x_sr = torch.randn(128)
    x_sr[::16] *= 5.0
    gen = torch.Generator().manual_seed(8002)
    trials = 400
    acc = torch.zeros_like(x_sr)
    for _ in range(trials):
        acc += nvfp4_stochastic_round(x_sr, generator=gen) / float(trials)
    rel_bias = float((acc - x_sr).norm().item() / x_sr.norm().item())
    assert rel_bias < 0.025, f"NVFP4 stochastic rounding bias too high: {rel_bias:.4f}"

    # 4) FP4AllTheWayLinear forward/backward + sqrt(3)*sigma gradient-norm guard
    layer = FP4AllTheWayLinear(32, 16, bias=True, use_scalesearch_weights=True, grad_noise_floor=1e-3)
    inp = torch.randn(8, 32, requires_grad=True)

    # Normal gradient magnitude -> uses FP4 SR backward
    y = layer(inp)
    g_normal = torch.randn_like(y) * 1.0
    y.backward(g_normal)
    assert layer.fp4_backward_count == 1
    assert layer.guard_fallback_count == 0
    assert layer.last_guard_triggered is False
    assert inp.grad is not None and layer.weight.grad is not None

    # Tiny gradient magnitude (||g||_2 < sqrt(3) * sigma_q) -> triggers BF16/FP32 guard fallback
    layer.zero_grad()
    inp2 = torch.randn(8, 32, requires_grad=True)
    y2 = layer(inp2)
    g_tiny = torch.randn_like(y2) * 1e-5
    y2.backward(g_tiny)
    assert layer.guard_fallback_count == 1
    assert layer.last_guard_triggered is True
    # Verify fallback used exact FP32 backward: grad_input == g_tiny @ W
    expected_dx = g_tiny @ layer.weight.detach()
    assert torch.allclose(inp2.grad, expected_dx, atol=1e-7)


# ------------------------------------------------------------------------------------------------
# QDA Recipe Search + WinQ Saddle-Point QAT Tests
# ------------------------------------------------------------------------------------------------


def test_qda_recipe_search_and_winq():
    torch.manual_seed(9001)

    # 1) Verify exact 2026 Newt format catalog BPWs
    expected_bpw = {
        "q4_k": 4.50,
        "q4_k_se4": 4.65,
        "qtip_4b": 4.15,
        "flute_4b": 4.25,
        "flute_4b_svdq16": 4.40,
        "td_moe_q4k": 2.80,
        "qtip_2b": 2.15,
        "bitcos": 1.48,
        "tq1_58": 1.60,
        "nestquant_e8_q4": 2.25,
    }
    for fmt, bpw in expected_bpw.items():
        assert abs(QDA_FORMAT_BPW[fmt] - bpw) < 1e-9

    # 2) Reasoning-weighted KL upweights high-entropy fork & <think> tokens
    n_tok, vocab = 40, 32
    teacher = torch.zeros(n_tok, vocab)
    # First 32 tokens: sharp/confident low-entropy tokens
    teacher[:32, 0] = 8.0
    # Last 8 tokens: high-entropy reasoning fork tokens inside <think>
    teacher[32:, :6] = 2.0
    think_mask = torch.zeros(n_tok, dtype=torch.bool)
    think_mask[32:] = True

    # Perturb either 8 low-entropy tokens or 8 high-entropy fork tokens with identical logit shift
    cand_low = teacher.clone()
    cand_low[:8] += 0.6 * torch.randn(8, vocab)
    cand_fork = teacher.clone()
    cand_fork[32:] += 0.6 * torch.randn(8, vocab)

    kl_low = reasoning_weighted_kl(teacher, cand_low, think_mask=think_mask)
    kl_fork = reasoning_weighted_kl(teacher, cand_fork, think_mask=think_mask)
    assert kl_fork > kl_low * 2.0, f"Fork token divergence should dominate reasoning KL: {kl_fork:.4f} vs {kl_low:.4f}"

    # 3) QDARecipeSearcher respects strict GiB budget & protects cliff layers
    n_layers = 16
    params_per_layer = 200_000_000  # 200M expert params/layer -> 3.2B expert params total
    # Layers 0, 1, 15 are extreme reasoning cliff layers; middle layers are insensitive
    sens = {lid: (15.0 if lid in (0, 1, 15) else 0.5) for lid in range(n_layers)}
    kl_curves = build_kl_curves_from_sensitivity(sens)
    searcher = QDARecipeSearcher()

    # Budget allows ~2.45 bpw average (~0.915 GiB experts + 0.25 GiB overhead = 1.165 GiB)
    budget_gib = 1.15
    fixed_overhead_gib = 0.25
    plan = searcher.search_optimal_recipe(
        kl_curves,
        params_per_layer,
        budget_gib=budget_gib,
        fixed_overhead_gib=fixed_overhead_gib,
        dp_bins=800,
        evo_generations=30,
        seed=9002,
    )
    assert plan["feasible"] is True
    assert plan["total_gib"] <= budget_gib + 1e-6, f"Budget violated: {plan['total_gib']:.4f} > {budget_gib}"
    assert set(plan["layers"].keys()) == {str(i) for i in range(n_layers)}

    # Cliff layers must receive higher-precision formats than insensitive layers
    cliff_bpw = sum(QDA_FORMAT_BPW[plan["layers"][str(i)]] for i in (0, 1, 15)) / 3.0
    bulk_bpw = sum(QDA_FORMAT_BPW[plan["layers"][str(i)]] for i in range(2, 15)) / 13.0
    assert cliff_bpw > bulk_bpw + 1.5, f"Expected cliff layers >> bulk BPW: {cliff_bpw:.2f} vs {bulk_bpw:.2f}"

    # Verify JSON export matches qwen4_moe.py hybrid_plan schema
    with tempfile.TemporaryDirectory() as td:
        p = save_hybrid_plan(plan, os.path.join(td, "hybrid_plan.json"))
        loaded = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(loaded["layers"], dict) and len(loaded["layers"]) == n_layers

    # 4) WinQOptimizer detects synthetic quantization-boundary saddle points and reduces flip rate / loss
    # Synthetic quantized quadratic where true optimum sits slightly beyond a quantization boundary
    # and a high-variance alternating boundary gradient traps plain STE AdamW in oscillation.
    def _run_saddle_sim(use_winq: bool) -> tuple[float, float, dict]:
        torch.manual_seed(9003)
        q_step = 0.20
        # Target sits at +0.20 (bin +1), while latent weights start right on the boundary +0.10
        # with an oscillating curvature ridge along the boundary.
        w_init = torch.full((64,), 0.1001)
        w = nn.Parameter(w_init.clone())
        base_opt = torch.optim.AdamW([w], lr=0.015, weight_decay=0.0)
        opt = (
            WinQOptimizer(
                base_opt,
                quant_step=q_step,
                flip_threshold=0.20,
                var_ratio_threshold=0.50,
                escape_scale=0.35,
                hysteresis_steps=6,
                hysteresis_damp=0.10,
                warmup_steps=6,
                cooldown_steps=3,
                seed=9004,
            )
            if use_winq
            else base_opt
        )

        flips_late = 0
        prev_bin = torch.round(w.detach() / q_step).to(torch.int32)
        losses: list[float] = []
        n_steps = 80

        for step in range(n_steps):
            opt.zero_grad()
            # Quantized STE value on uniform grid of step 0.20:
            # bin 0 -> 0.0, bin 1 -> 0.20. Put target at 0.105 so bin 0 gives grad -0.105 (pushes up)
            # and bin 1 gives grad +0.095 (pushes down) -> classic QAT boundary oscillation saddle!
            # Plus asymmetric double-well reward once weight commits past 0.14 into bin 1.
            wq = q_step * torch.round(w / q_step)
            wq_ste = w + (wq - w).detach()
            target = 0.105
            base_loss = (wq_ste - target).pow(2).mean()
            # Lower true loss when committed cleanly to bin 1 (|w| > 0.15)
            commit_bonus = -0.004 * torch.sigmoid(25.0 * (w - 0.14)).mean()
            loss = base_loss + commit_bonus
            loss.backward()
            if use_winq:
                opt.step(loss=loss)
            else:
                opt.step()

            cur_bin = torch.round(w.detach() / q_step).to(torch.int32)
            if step >= 30:
                flips_late += int((cur_bin != prev_bin).sum().item())
            prev_bin = cur_bin
            losses.append(float(loss.detach().item()))

        late_flip_rate = flips_late / float((n_steps - 30) * w.numel())
        late_loss = sum(losses[-20:]) / 20.0
        diag = opt.diagnostics() if use_winq else {}
        return late_flip_rate, late_loss, diag

    flip_base, loss_base, _ = _run_saddle_sim(use_winq=False)
    flip_winq, loss_winq, diag_winq = _run_saddle_sim(use_winq=True)

    assert diag_winq["saddle_events"] > 0, f"WinQ failed to detect saddle points: {diag_winq}"
    assert flip_winq < flip_base * 0.5, f"WinQ did not reduce flip rate: {flip_winq:.4f} vs {flip_base:.4f}"
    assert loss_winq < loss_base, f"WinQ did not improve late loss: {loss_winq:.6f} vs {loss_base:.6f}"


def main() -> None:
    t0 = time.perf_counter()
    tests = [
        ("TD-MoE", test_tdmoe_whitening_se_gguf_and_rank_alloc),
        ("FlatQuant+OSTQuant", test_flatquant_ostquant),
        ("ScaleSearch+SR NVFP4", test_nvfp4_scalesearch_sr_and_guard),
        ("QDA+WinQ", test_qda_recipe_search_and_winq),
    ]
    for name, fn in tests:
        ts = time.perf_counter()
        fn()
        print(f"[PASS] {name} ({time.perf_counter() - ts:.2f}s)")
    print(f"All {len(tests)} test suites passed in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
