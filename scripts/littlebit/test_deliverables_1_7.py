"""Tests for Deliverables 1-7 (BoA/CASP/OATS, FlatQuant, NABF/RelaxQAT, EBSS/Hybrid RCO, Sub-MoE, Optimizers, MXFP4 MS-EDEN)."""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flatquant import (
    fit_flatquant_kronecker,
    fold_flatquant_rmsnorm_pair,
    kurtosis_loss,
)
from moe_calib import (
    agq_weighted_covariance,
    ebss_select_sequences,
    router_l2_hybrid_rco,
)
from mxfp4_eden import (
    MXFP4EdenLinear,
    e2m1_naive_sr,
    mxfp4_eden_ste,
    mxfp4_ms_eden_quantize,
)
from nabf_relax import (
    RelaxQATLinear,
    nabf_dual_svid,
    relax_qat_alpha,
)
from nextgen_opt import ADOPT, ApolloMini, Dion
from sparse_attn_factor import (
    boa_attention_weights,
    boa_weighted_covariance,
    casp_projection_sensitivities,
    oats_sparse_dual_svid,
)
from submoe import submoe_decompose_experts


def test_deliverable_1_boa_casp_oats():
    torch.manual_seed(2026)
    seq_len, n_head, n_head_kv, head_dim = 24, 4, 2, 16
    q = 0.2 * torch.randn(seq_len, n_head * head_dim)
    k = 0.2 * torch.randn(seq_len, n_head_kv * head_dim)
    k[0, :] = 4.0
    q[:, :] = 1.5 + 0.1 * torch.randn_like(q)

    boa = boa_attention_weights(q, k, n_head=n_head, n_head_kv=n_head_kv)
    assert boa.attn_sparsity > 0.5
    assert float(boa.tok_w_v[0]) > 3.0 * float(boa.tok_w_v[-1])

    x = torch.randn(seq_len, 32)
    h_v = boa_weighted_covariance(x, boa.tok_w_v)
    assert h_v.shape == (32, 32)
    assert torch.allclose(h_v, h_v.T, atol=1e-5)

    sens = casp_projection_sensitivities(boa.attn_sparsity)
    assert sens["attn_v"] > sens["attn_q"]
    assert sens["ffn_down"] > sens["attn_k"]

    d_out, d_in = 48, 48
    w = 0.2 * torch.randn(d_out, d_in)
    idx = torch.arange(0, 23) * 97 % (d_out * d_in)
    w.view(-1)[idx] = torch.where((torch.arange(23) % 2) == 1, 5.0, -5.0)

    _, _, w_dense = oats_sparse_dual_svid(w, rank=8, residual=True, sparse_ratio=0.0, sparse_iters=1)
    _, sp, w_oats = oats_sparse_dual_svid(w, rank=8, residual=True, sparse_ratio=0.015, sparse_iters=2)
    e_dense = float((w - w_dense).norm() / w.norm())
    e_oats = float((w - w_oats).norm() / w.norm())
    assert e_oats < e_dense * 0.65
    # 1.5% nnz at 48 b/nnz + 32*(48+1)/(48*48) ~= 1.40 bpw on a tiny 48x48 matrix (row_ptr amortizes to ~0 on large dims)
    assert sp.effective_bpw() < 1.5


def test_deliverable_2_flatquant():
    torch.manual_seed(42)
    n_tok, dim, d_in, d_out = 32, 64, 32, 48
    x = 0.25 * torch.randn(n_tok, dim)
    x[:, 3] *= 25.0
    x[:, 19] *= 25.0

    k_before = float(kurtosis_loss(x).item())
    tr = fit_flatquant_kronecker(x, orthogonal=True, steps=80, lr=0.08)
    y = tr(x)
    k_after = float(kurtosis_loss(y).item())
    assert k_after < k_before * 0.35

    x_rec = tr(y, inverse=True)
    assert torch.allclose(x, x_rec, atol=1e-4)

    w_prev = 0.2 * torch.randn(dim, d_in)
    w_next = 0.2 * torch.randn(d_out, dim)
    gamma = 1.0 + 0.3 * torch.randn(dim)
    h = torch.randn(8, d_in)

    def run_pair(wp, gam, wn):
        mid = h @ wp.T
        rms = (mid.pow(2).mean(dim=-1, keepdim=True) + 1e-6).rsqrt()
        return (mid * rms * gam.unsqueeze(0)) @ wn.T

    ref = run_pair(w_prev, gamma, w_next)
    wn_f, gam_f, wp_f = fold_flatquant_rmsnorm_pair(tr, w_next, gamma, w_prev)
    folded = run_pair(wp_f, gam_f, wn_f)
    assert torch.allclose(ref, folded, atol=1e-4)

    # Non-orthogonal affine mode also invertible and lowers kurtosis
    tr_aff = fit_flatquant_kronecker(x, orthogonal=False, steps=60, lr=0.05)
    y_aff = tr_aff(x)
    assert float(kurtosis_loss(y_aff).item()) < k_before * 0.35
    assert torch.allclose(x, tr_aff(y_aff, inverse=True), atol=1e-4)


def test_deliverable_3_nabf_relax():
    torch.manual_seed(303)
    d_out, d_in, rank, active_dim, n_tok = 48, 48, 6, 10, 64
    basis = torch.randn(d_in, active_dim)
    x = basis @ torch.randn(active_dim, n_tok)  # [d_in, n_tok]
    cov_h = (x @ x.T) / float(n_tok)
    w = 0.25 * torch.randn(d_out, d_in)

    _, _, w_base = oats_sparse_dual_svid(w, rank=rank, residual=True, sparse_ratio=0.0, sparse_iters=1)
    _, w_nabf = nabf_dual_svid(w, rank=rank, cov_h=cov_h, residual=True, null_thresh=1e-3, nabf_iters=2)

    y_ref = w @ x
    e_base = float((y_ref - w_base @ x).norm() / y_ref.norm())
    e_nabf = float((y_ref - w_nabf @ x).norm() / y_ref.norm())
    assert e_nabf < e_base * 0.7

    assert abs(relax_qat_alpha(0, 20, 0.4, 0.5) - 0.4) < 1e-6
    assert 0.05 < relax_qat_alpha(5, 20, 0.4, 0.5) < 0.35
    assert relax_qat_alpha(15, 20, 0.4, 0.5) == 0.0

    student_lin = torch.nn.Linear(d_in, d_out, bias=False)
    wrapped = RelaxQATLinear(student_lin, w)
    inp = torch.randn(4, d_in)
    wrapped.relax_alpha = 1.0
    assert torch.allclose(wrapped(inp), inp @ w.T, atol=1e-5)
    wrapped.relax_alpha = 0.0
    assert torch.allclose(wrapped(inp), student_lin(inp), atol=1e-5)


def test_deliverable_4_ebss_hybrid_rco():
    torch.manual_seed(404)
    n_seq, n_exp, n_sel = 128, 32, 24
    hits = torch.zeros(n_seq, n_exp)
    hits[:, :16] = 20.0
    for s in range(64, n_seq):
        hits[s, 16 + (s % 16)] += 15.0
        hits[s, 16 + ((s + 5) % 16)] += 10.0

    naive_min = float(hits[:n_sel].sum(dim=0).min().item())
    selected, _cov, min_cov = ebss_select_sequences(hits, n_sel)
    assert len(selected) == n_sel and len(set(selected)) == n_sel
    assert naive_min == 0.0 and min_cov >= 25.0

    n_tok, d_in = 96, 32
    x = torch.randn(n_tok, d_in)
    x[:24, :8] *= 3.0
    x[:24, 8:] *= 0.05
    x[24:, :8] *= 0.05
    x[24:, 8:] *= 3.0
    aff = torch.cat([torch.full((24,), 0.9), torch.full((72,), 0.05)])
    h_agq, d_agq = agq_weighted_covariance(x, aff)
    _h_unw, d_unw = agq_weighted_covariance(x, torch.ones_like(aff))
    assert float(d_agq[:8].mean()) > float(d_agq[8:].mean()) * 5.0
    assert float(d_unw[8:].mean()) > float(d_unw[:8].mean()) * 1.5
    assert torch.allclose(h_agq, h_agq.T, atol=1e-5)

    sens = [[1.0, 1.0, 1.0, 1.0]]
    freq = [[0.50, 0.45, 0.025, 0.025]]
    rl2 = [[1.0, 1.0, 4.0, 0.4]]
    cnts = [[1.0, 1.0, 1.0, 1.0]]
    b_freq = router_l2_hybrid_rco(sens, freq, rl2, cnts, target_bpw=1.0, w_freq=1.0, w_router=0.0)[0]
    b_hyb = router_l2_hybrid_rco(sens, freq, rl2, cnts, target_bpw=1.0, w_freq=0.4, w_router=0.6)[0]
    assert abs(sum(b_hyb) / 4.0 - 1.0) < 1e-4
    assert b_hyb[2] > b_freq[2] + 0.25
    assert b_hyb[2] > b_hyb[3] + 0.3


def test_deliverable_5_submoe():
    torch.manual_seed(505)
    n_exp, n_groups, d_out, d_in = 18, 3, 32, 32
    r_true = 6
    bases = torch.stack([
        (torch.randn(d_out, r_true) @ torch.randn(r_true, d_in)) / (r_true ** 0.5)
        for _ in range(n_groups)
    ])
    experts = torch.empty(n_exp, d_out, d_in)
    for e in range(n_exp):
        scale = 1.0 if (e % 2 == 0) else -0.85
        experts[e] = scale * bases[e // 6] + 0.12 * torch.randn(d_out, d_in)

    res_k3 = submoe_decompose_experts(experts, n_groups=3, rank_shared=18, rank_expert=2, seed=1337)
    res_k1 = submoe_decompose_experts(experts, n_groups=1, rank_shared=18, rank_expert=4, seed=1337)

    gids = res_k3["group_ids"]
    for g in range(n_groups):
        cid = int(gids[g * 6].item())
        for m in range(1, 6):
            assert int(gids[g * 6 + m].item()) == cid

    err_k3 = float((experts - res_k3["w_hat"]).norm() / experts.norm())
    err_k1 = float((experts - res_k1["w_hat"]).norm() / experts.norm())
    assert err_k3 < err_k1 * 0.90


def test_deliverable_6_optimizers():
    torch.manual_seed(606)
    d_out, d_in = 32, 32
    x_data = torch.randn(48, d_in)
    w_target = 0.4 * torch.randn(d_out, d_in)
    y_target = x_data @ w_target.T

    for cls, kwargs in [
        (ADOPT, {"lr": 0.05, "betas": (0.9, 0.5), "cautious": True}),
        (ApolloMini, {"lr": 0.05, "rank": 1}),
        (Dion, {"lr": 0.25, "rho": 0.5, "rank": 16, "cautious": True}),
    ]:
        torch.manual_seed(607)
        w = torch.nn.Parameter(0.3 * torch.randn(d_out, d_in))
        opt = cls([w], **kwargs)
        l0 = float(((x_data @ w.T - y_target) ** 2).mean().item())
        for _ in range(60):
            opt.zero_grad()
            loss = ((x_data @ w.T - y_target) ** 2).mean()
            loss.backward()
            opt.step()
        l1 = float(((x_data @ w.T - y_target) ** 2).mean().item())
        assert l1 < 0.25 * l0, f"{cls.__name__} failed to converge: {l0:.4f} -> {l1:.4f}"
        if cls is ApolloMini:
            st = opt.state[w]
            assert st["m_sub"].numel() + st["v_sub"].numel() == 2 * d_in


def test_deliverable_7_mxfp4_eden():
    torch.manual_seed(707)
    n = 256
    x = torch.randn(n)
    x[::16] *= 8.0

    for bsz in (16, 32):
        gen = torch.Generator().manual_seed(708 + bsz)
        trials = 300
        acc = torch.zeros_like(x)
        mse_eden = 0.0
        mse_sr = 0.0
        xb = x.view(-1, bsz)
        s0 = (xb.abs().amax(dim=-1, keepdim=True) / 6.0).clamp_min(1e-30)
        if bsz > 16:
            mant, exp = torch.frexp(s0)
            s0 = torch.where(mant > 0.5, torch.ldexp(torch.ones_like(mant), exp), torch.ldexp(torch.full_like(mant, 0.5), exp))
        for _ in range(trials):
            qe = mxfp4_ms_eden_quantize(x, block_size=bsz, use_hadamard=True, generator=gen)
            qs = (s0 * e2m1_naive_sr(xb / s0, generator=gen)).reshape(-1)
            acc += qe / float(trials)
            mse_eden += float((qe - x).pow(2).sum().item())
            mse_sr += float((qs - x).pow(2).sum().item())
        rel_bias = float((acc - x).norm() / x.norm())
        assert rel_bias < 0.035, f"B={bsz} bias {rel_bias:.4f}"
        assert mse_sr / max(mse_eden, 1e-24) > 1.35

    x_req = x.clone().requires_grad_(True)
    w_grad = torch.randn_like(x)
    loss = (mxfp4_eden_ste(x_req, block_size=16) * w_grad).sum()
    loss.backward()
    assert x_req.grad is not None and torch.allclose(x_req.grad, w_grad, atol=1e-6)

    lin = MXFP4EdenLinear(torch.nn.Linear(32, 16, bias=False), block_size=16)
    inp = torch.randn(4, 32, requires_grad=True)
    lin(inp).sum().backward()
    assert inp.grad is not None and lin.linear.weight.grad is not None
