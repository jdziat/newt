#!/usr/bin/env python3
"""3D (Cross-Expert) & 4D (Cross-Layer x Cross-Expert) Tucker Compression for Newt MoE.

Compresses MoE expert stacks [E, d_out, d_in] (3D) or layer-group stacks [L_g, E, d_out, d_in] (4D)
into a shared input/output Tucker subspace + low-rank core + per-expert residual:

    W[l, e] = scale[l, e] * U_out[g] @ C_eff[l, e] @ U_in[g]^T  +  DeltaW_res[l, e]

where C_eff[l, e] is either:
  - Direct per-expert core (r_e == E, u_e is None):    core [E, r_out, r_in]
  - Mode-3 / Mode-4 factorized core (r_e < E or 4D):   sum_k u_e[l, e, k] * core[k]

Per ICML 2026 "Rethinking Tensor Decompositions", rigid shared subspaces hurt heterogeneous
specialized experts; this implementation therefore:
  1. Excludes Super-Experts (`exclude_experts`) from the shared-subspace fit and zeroes their gate.
  2. Computes an adaptive per-expert gate `scale[e]` that zeroes out the shared subspace for any
     heterogeneous expert whose explained variance falls below `min_explained_var`.
  3. Optionally folds `scale[e]` directly into `core[e]` or `u_e[e]` (`fold_scale=True`) so no
     runtime `.tucker.scale` multiply or tensor is emitted.
  4. Returns the exact quantized-factor residual `DeltaW_res = W - W_tucker_hat` so any Newt
     per-expert quantizer (QTIP 2b/4b, FLUTE 2b/4b, NestQuant E8, TQ1_58, BITCOS, LittleBit, Q4_K)
     quantizes only the lower-variance residual, while Super-Experts retain full-precision bypass.

GGUF tensor layout (matches `llama-model.cpp` & `llama_build_tucker_mm_id` bit-for-bit):
  - u_in  : NumPy [r_in, d_in]       -> GGML [d_in, r_in]       (F16 / Q8_0 / F32)
  - u_out : NumPy [d_out, r_out]     -> GGML [r_out, d_out]     (F16 / Q8_0 / F32)
  - core  : NumPy [r_e, r_out, r_in] -> GGML [r_in, r_out, r_e] (F16 / Q8_0 / Q4_K / F32)
  - u_e   : NumPy [E, r_e]           -> GGML [r_e, E]           (F32 / F16, optional)
  - scale : NumPy [E]                -> GGML [E]                (F32 / F16, optional)
  - 4D shared tensors: `tucker_group.{g}.{proj}.{u_in,u_out[,core]}` with metadata `tucker.layer_group_size`
    or per-layer `tucker.group.<base>`.
  - Joint Gate+Up input basis: `blk.{l}.ffn_gu_exps.weight.tucker.u_in` or
    `tucker_group.{g}.ffn_gu_exps.weight.u_in` (projected once and shared across gate and up).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch


def _round_factor(t: torch.Tensor, factor_dtype: str) -> torch.Tensor:
    """Simulate target GGUF storage precision (`f16`, `f32`, or `q8_0` rowwise) in FP32."""
    if factor_dtype == "f32":
        return t.float()
    if factor_dtype == "f16":
        return t.to(torch.float16).float()
    if factor_dtype == "q8_0":
        # Exact GGML Q8_0 32-element block symmetric quantization simulation along last dim
        x = t.float()
        orig = x.shape
        k = orig[-1]
        if k % 32 != 0:
            return x.to(torch.float16).float()
        xb = x.reshape(-1, k // 32, 32)
        amax = xb.abs().amax(dim=-1, keepdim=True)
        d = (amax / 127.0).to(torch.float16).float()
        inv_d = torch.where(d > 0.0, 1.0 / d.clamp_min(1e-30), torch.zeros_like(d))
        q = torch.clamp(torch.round(xb * inv_d), -127.0, 127.0)
        return (q * d).reshape(orig)
    raise ValueError(f"Unsupported factor_dtype: {factor_dtype!r}")


def _top_eigh_basis(gram: torch.Tensor, rank: int) -> torch.Tensor:
    """Return top-`rank` orthonormal eigenvectors [dim, rank] of symmetric PSD matrix `gram`."""
    dim = gram.shape[0]
    r = max(1, min(int(rank), int(dim)))
    sym = 0.5 * (gram.float() + gram.float().T)
    _evals, evecs = torch.linalg.eigh(sym)
    return evecs[:, -r:].flip(dims=[-1]).contiguous()


def _make_act_metric(
    act_gram: torch.Tensor,
    device: torch.device,
    act_damp: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build symmetric square root H_reg^{1/2} and inverse H_reg^{-1/2} for activation-weighted Tucker."""
    h = 0.5 * (act_gram.float().to(device) + act_gram.float().to(device).T)
    evals, evecs = torch.linalg.eigh(h)
    damp = max(1e-6, float(act_damp)) * evals.clamp_min(0.0).mean().clamp_min(1e-6)
    evals_c = evals.clamp_min(0.0) + damp
    h_sqrt = (evecs * evals_c.sqrt().unsqueeze(0)) @ evecs.T
    h_inv_sqrt = (evecs * evals_c.rsqrt().unsqueeze(0)) @ evecs.T
    return h_sqrt, h_inv_sqrt


def _fit_shared_uv_hooi(
    w_flat: torch.Tensor,  # [N, d_out, d_in] float32 (already filtered to non-excluded experts)
    r_in: int,
    r_out: int,
    *,
    hooi_iters: int = 3,
    h_sqrt: torch.Tensor | None = None,
    h_inv_sqrt: torch.Tensor | None = None,
    fixed_v_in: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fit orthonormal shared bases `U_in [d_in, r_in]` and `U_out [d_out, r_out]` via HOSVD + HOOI.

    Returns `(u_in_col, u_out_col, v_in_weighted, r_in_transform)`:
      - When `h_sqrt` is None: `v_in_weighted == u_in_col` and `r_in_transform is None`.
      - When `h_sqrt` is given: `H_inv_sqrt @ v_in_weighted = u_in_col @ r_in_transform` via QR, so
        `U_out @ (C_tilde @ R^T) @ u_in_col^T == (U_out @ C_tilde @ V_in^T) @ H_inv_sqrt` is the exact
        `H_reg`-metric optimum while keeping `u_in_col` strictly orthonormal for clean F16/Q8_0 storage.
    """
    _n, d_out, d_in = w_flat.shape
    r_in = max(1, min(int(r_in), int(d_in)))
    r_out = max(1, min(int(r_out), int(d_out)))

    w_work = torch.einsum("noi,ij->noj", w_flat, h_sqrt) if h_sqrt is not None else w_flat

    if fixed_v_in is not None:
        v_in = fixed_v_in.to(device=w_work.device, dtype=torch.float32)
        p_in = torch.einsum("noi,ir->nor", w_work, v_in)
        g_out = torch.einsum("nor,npr->op", p_in, p_in)
        u_out = _top_eigh_basis(g_out, r_out)
    else:
        g_in = torch.einsum("noi,noj->ij", w_work, w_work)
        v_in = _top_eigh_basis(g_in, r_in)

        g_out = torch.einsum("noi,npi->op", w_work, w_work)
        u_out = _top_eigh_basis(g_out, r_out)

        for _ in range(max(0, int(hooi_iters))):
            p_in = torch.einsum("noi,ir->nor", w_work, v_in)
            g_out = torch.einsum("nor,npr->op", p_in, p_in)
            u_out = _top_eigh_basis(g_out, r_out)

            p_out = torch.einsum("or,noi->nri", u_out, w_work)
            g_in = torch.einsum("nri,nrj->ij", p_out, p_out)
            v_in = _top_eigh_basis(g_in, r_in)

    if h_inv_sqrt is not None:
        q_in, r_mat = torch.linalg.qr(h_inv_sqrt @ v_in, mode="reduced")
        return q_in.contiguous(), u_out.contiguous(), v_in.contiguous(), r_mat.contiguous()

    return v_in.contiguous(), u_out.contiguous(), v_in.contiguous(), None


@dataclass
class Tucker3DResult:
    u_in: np.ndarray               # [r_in, d_in]
    u_out: np.ndarray              # [d_out, r_out]
    core: np.ndarray               # [r_e, r_out, r_in]
    u_e: np.ndarray | None         # [E, r_e] if factorized else None
    scale: np.ndarray              # [E] float32 adaptive per-expert gate (all 1.0 when folded)
    recon: torch.Tensor            # [E, d_out, d_in] float32
    residual: torch.Tensor         # [E, d_out, d_in] float32
    explained_var: float           # fraction of non-excluded Frobenius energy captured
    per_expert_var: list[float]    # explained variance ratio per expert
    factor_dtype: str


@dataclass
class Tucker4DGroupResult:
    group_id: int
    u_in: np.ndarray               # [r_in, d_in] shared across group layers
    u_out: np.ndarray              # [d_out, r_out] shared across group layers
    shared_core: np.ndarray | None # [r_le, r_out, r_in] if share_core else None
    layer_cores: list[np.ndarray | None]  # per-layer [r_e, r_out, r_in] if not share_core
    layer_u_e: list[np.ndarray | None]    # per-layer [E, r_e/r_le]
    layer_scales: list[np.ndarray]        # per-layer [E] float32 (all 1.0 when folded)
    layer_recons: list[torch.Tensor]      # per-layer [E, d_out, d_in] float32
    layer_residuals: list[torch.Tensor]   # per-layer [E, d_out, d_in] float32
    explained_var: float
    factor_dtype: str


def _compute_expert_gate(
    w_f: torch.Tensor,
    recon_raw: torch.Tensor,
    excl: set[int],
    min_explained_var: float,
    h_sqrt: torch.Tensor | None,
) -> tuple[np.ndarray, list[float], float, float]:
    E = w_f.shape[0]
    scale_arr = np.ones((E,), dtype=np.float32)
    per_exp_var: list[float] = []
    tot_orig = 0.0
    tot_err = 0.0
    for e in range(E):
        w_e = w_f[e]
        r_e_mat = recon_raw[e]
        if h_sqrt is not None:
            w_m = w_e @ h_sqrt
            err_m = (w_e - r_e_mat) @ h_sqrt
            w_sq = float((w_m * w_m).sum().item())
            err_sq = float((err_m * err_m).sum().item())
        else:
            w_sq = float((w_e * w_e).sum().item())
            err_sq = float(((w_e - r_e_mat) ** 2).sum().item())
        ev = 1.0 - (err_sq / max(1e-12, w_sq))
        per_exp_var.append(ev)
        if e in excl or ev < float(min_explained_var):
            scale_arr[e] = 0.0
        else:
            tot_orig += w_sq
            tot_err += err_sq
    return scale_arr, per_exp_var, tot_orig, tot_err


@torch.no_grad()
def fit_tucker_3d(
    weights: torch.Tensor,  # [E, d_out, d_in]
    r_in: int,
    r_out: int,
    *,
    r_e: int | None = None,
    exclude_experts: Sequence[int] | None = None,
    hooi_iters: int = 3,
    min_explained_var: float = 0.05,
    factor_dtype: str = "f16",
    act_gram: torch.Tensor | None = None,
    act_damp: float = 0.05,
    fold_scale: bool = True,
    fixed_v_in: torch.Tensor | None = None,
) -> Tucker3DResult:
    """Fit 3D Cross-Expert Tucker decomposition over `[E, d_out, d_in]`."""
    assert weights.ndim == 3, f"Expected [E, d_out, d_in], got {tuple(weights.shape)}"
    E, d_out, d_in = weights.shape
    w_f = weights.float()
    excl = set(int(i) for i in (exclude_experts or ()))
    fit_ids = [e for e in range(E) if e not in excl] or list(range(E))

    h_sqrt, h_inv_sqrt = _make_act_metric(act_gram, w_f.device, act_damp=act_damp) if act_gram is not None else (None, None)
    u_in_col, u_out_col, v_in_w, r_in_mat = _fit_shared_uv_hooi(
        w_f[fit_ids], r_in, r_out, hooi_iters=hooi_iters, h_sqrt=h_sqrt, h_inv_sqrt=h_inv_sqrt, fixed_v_in=fixed_v_in
    )
    if h_sqrt is not None and r_in_mat is not None:
        hv_in = h_sqrt @ v_in_w
        cores_tilde = torch.einsum("or,eoi,ik->erk", u_out_col, w_f, hv_in)
    else:
        cores_tilde = torch.einsum("or,eoi,ik->erk", u_out_col, w_f, u_in_col)

    u_e_t: torch.Tensor | None = None
    eff_r_e = E if (r_e is None or r_e <= 0 or r_e >= E) else int(r_e)
    if eff_r_e < E:
        c_fit = cores_tilde[fit_ids].reshape(len(fit_ids), -1)
        k = min(eff_r_e, c_fit.shape[0], c_fit.shape[1])
        _u, _s, vh = torch.linalg.svd(c_fit, full_matrices=False)
        basis_tilde = vh[:k].reshape(k, cores_tilde.shape[1], cores_tilde.shape[2]).contiguous()
        c_all_flat = cores_tilde.reshape(E, -1)
        u_e_t = (c_all_flat @ vh[:k].T).contiguous()
        core_store_t = torch.einsum("kri,ji->krj", basis_tilde, r_in_mat) if r_in_mat is not None else basis_tilde
    else:
        core_store_t = torch.einsum("eri,ji->erj", cores_tilde, r_in_mat) if r_in_mat is not None else cores_tilde.contiguous()

    u_in_row_q = _round_factor(u_in_col.T, factor_dtype)
    u_out_row_q = _round_factor(u_out_col, factor_dtype)
    core_q = _round_factor(core_store_t, factor_dtype)
    u_e_q = u_e_t.float() if u_e_t is not None else None

    c_eff = torch.einsum("ek,kri->eri", u_e_q, core_q) if u_e_q is not None else core_q
    recon_raw = torch.einsum("or,eri,ij->eoj", u_out_row_q, c_eff, u_in_row_q)

    scale_arr, per_exp_var, tot_orig, tot_err = _compute_expert_gate(
        w_f, recon_raw, excl, min_explained_var, h_sqrt
    )
    scale_t = torch.from_numpy(scale_arr).to(w_f.device).view(E, 1, 1)

    if fold_scale:
        if u_e_q is not None:
            u_e_q = u_e_q * scale_t.view(E, 1)
            c_eff = torch.einsum("ek,kri->eri", u_e_q, core_q)
        else:
            core_q = core_q * scale_t
            c_eff = core_q
        recon = torch.einsum("or,eri,ij->eoj", u_out_row_q, c_eff, u_in_row_q)
        scale_out = np.ones((E,), dtype=np.float32)
    else:
        recon = recon_raw * scale_t
        scale_out = scale_arr

    residual = w_f - recon
    explained = 1.0 - (tot_err / max(1e-12, tot_orig)) if tot_orig > 0 else 0.0

    np_dt = np.float16 if factor_dtype == "f16" else np.float32
    return Tucker3DResult(
        u_in=u_in_row_q.cpu().numpy().astype(np_dt),
        u_out=u_out_row_q.cpu().numpy().astype(np_dt),
        core=core_q.cpu().numpy().astype(np_dt),
        u_e=u_e_q.cpu().numpy().astype(np.float32) if u_e_q is not None else None,
        scale=scale_out,
        recon=recon,
        residual=residual,
        explained_var=float(explained),
        per_expert_var=per_exp_var,
        factor_dtype=factor_dtype,
    )


@torch.no_grad()
def fit_tucker_3d_joint_gu(
    w_gate: torch.Tensor,  # [E, d_ff, d_in]
    w_up: torch.Tensor,    # [E, d_ff, d_in]
    r_in: int,
    r_out: int,
    *,
    r_e: int | None = None,
    exclude_experts: Sequence[int] | None = None,
    hooi_iters: int = 3,
    min_explained_var: float = 0.05,
    factor_dtype: str = "f16",
    act_gram: torch.Tensor | None = None,
    act_damp: float = 0.05,
    fold_scale: bool = True,
) -> tuple[Tucker3DResult, Tucker3DResult]:
    """Fit 3D Tucker for Gate and Up sharing ONE identical input basis `U_in`.

    Both projections receive the same input activation `x`, so sharing `U_in` cuts
    Gate+Up input projection VRAM and compute in half at inference time.
    """
    assert w_gate.shape == w_up.shape and w_gate.ndim == 3
    E, _d_ff, d_in = w_gate.shape
    excl = set(int(i) for i in (exclude_experts or ()))
    fit_ids = [e for e in range(E) if e not in excl] or list(range(E))
    dev = w_gate.device

    h_sqrt, _h_inv = _make_act_metric(act_gram, dev, act_damp=act_damp) if act_gram is not None else (None, None)
    wg_fit = w_gate[fit_ids].float()
    wu_fit = w_up[fit_ids].float()
    if h_sqrt is not None:
        wg_fit = torch.einsum("noi,ij->noj", wg_fit, h_sqrt)
        wu_fit = torch.einsum("noi,ij->noj", wu_fit, h_sqrt)
    g_in = torch.einsum("noi,noj->ij", wg_fit, wg_fit) + torch.einsum("noi,noj->ij", wu_fit, wu_fit)
    v_in_joint = _top_eigh_basis(g_in, min(int(r_in), int(d_in)))

    res_gate = fit_tucker_3d(
        w_gate, r_in, r_out, r_e=r_e, exclude_experts=exclude_experts, hooi_iters=hooi_iters,
        min_explained_var=min_explained_var, factor_dtype=factor_dtype, act_gram=act_gram,
        act_damp=act_damp, fold_scale=fold_scale, fixed_v_in=v_in_joint,
    )
    res_up = fit_tucker_3d(
        w_up, r_in, r_out, r_e=r_e, exclude_experts=exclude_experts, hooi_iters=hooi_iters,
        min_explained_var=min_explained_var, factor_dtype=factor_dtype, act_gram=act_gram,
        act_damp=act_damp, fold_scale=fold_scale, fixed_v_in=v_in_joint,
    )
    return res_gate, res_up


@torch.no_grad()
def fit_tucker_4d(
    layer_weights: Sequence[torch.Tensor],  # list of L_g tensors, each [E, d_out, d_in]
    r_in: int,
    r_out: int,
    *,
    group_id: int = 0,
    r_e: int | None = None,
    share_core: bool = False,
    exclude_experts_by_layer: Sequence[Sequence[int]] | None = None,
    hooi_iters: int = 3,
    min_explained_var: float = 0.05,
    factor_dtype: str = "f16",
    act_grams: Sequence[torch.Tensor | None] | None = None,
    act_damp: float = 0.05,
    fold_scale: bool = True,
) -> Tucker4DGroupResult:
    """Fit 4D Cross-Layer x Cross-Expert Tucker decomposition over `[L_g, E, d_out, d_in]`."""
    L_g = len(layer_weights)
    assert L_g >= 1, "Need at least one layer"
    E, d_out, d_in = layer_weights[0].shape
    dev = layer_weights[0].device

    excl_sets = [
        set(int(i) for i in (exclude_experts_by_layer[li] if exclude_experts_by_layer and li < len(exclude_experts_by_layer) else ()))
        for li in range(L_g)
    ]

    fit_slices: list[torch.Tensor] = []
    for li, w_l in enumerate(layer_weights):
        assert w_l.shape == (E, d_out, d_in), f"Layer {li} shape mismatch {tuple(w_l.shape)}"
        ids = [e for e in range(E) if e not in excl_sets[li]] or list(range(E))
        fit_slices.append(w_l[ids].float())
    w_pool = torch.cat(fit_slices, dim=0)

    avg_gram = None
    if act_grams is not None:
        valid_g = [g.float().to(dev) for g in act_grams if g is not None]
        if valid_g:
            avg_gram = sum(valid_g) / float(len(valid_g))

    h_sqrt, h_inv_sqrt = _make_act_metric(avg_gram, dev, act_damp=act_damp) if avg_gram is not None else (None, None)
    u_in_col, u_out_col, v_in_w, r_in_mat = _fit_shared_uv_hooi(
        w_pool, r_in, r_out, hooi_iters=hooi_iters, h_sqrt=h_sqrt, h_inv_sqrt=h_inv_sqrt
    )
    u_in_row_q = _round_factor(u_in_col.T, factor_dtype)
    u_out_row_q = _round_factor(u_out_col, factor_dtype)

    if h_sqrt is not None and r_in_mat is not None:
        hv_in = h_sqrt @ v_in_w
        all_cores = [torch.einsum("or,eoi,ik->erk", u_out_col, w_l.float(), hv_in) for w_l in layer_weights]
    else:
        all_cores = [torch.einsum("or,eoi,ik->erk", u_out_col, w_l.float(), u_in_col) for w_l in layer_weights]

    shared_core_q: torch.Tensor | None = None
    layer_cores_t: list[torch.Tensor | None] = [None] * L_g
    layer_ue_t: list[torch.Tensor | None] = [None] * L_g
    layer_c_eff: list[torch.Tensor] = []
    np_dt = np.float16 if factor_dtype == "f16" else np.float32

    if share_core:
        fit_cores = torch.cat(
            [all_cores[li][[e for e in range(E) if e not in excl_sets[li]] or list(range(E))] for li in range(L_g)],
            dim=0,
        )
        r_le_req = int(r_e) if (r_e is not None and r_e > 0) else min(L_g * E, max(E, 16))
        c_fit_flat = fit_cores.reshape(fit_cores.shape[0], -1)
        k = min(r_le_req, c_fit_flat.shape[0], c_fit_flat.shape[1])
        _u, _s, vh = torch.linalg.svd(c_fit_flat, full_matrices=False)
        shared_core_tilde = vh[:k].reshape(k, all_cores[0].shape[1], all_cores[0].shape[2]).contiguous()
        shared_core_t = torch.einsum("kri,ji->krj", shared_core_tilde, r_in_mat) if r_in_mat is not None else shared_core_tilde
        shared_core_q = _round_factor(shared_core_t, factor_dtype)
        for li in range(L_g):
            ue_l = (all_cores[li].reshape(E, -1) @ vh[:k].T).contiguous().float()
            layer_ue_t[li] = ue_l
            layer_c_eff.append(torch.einsum("ek,kri->eri", ue_l, shared_core_q))
    else:
        for li in range(L_g):
            c_l = all_cores[li]
            eff_r_e = E if (r_e is None or r_e <= 0 or r_e >= E) else int(r_e)
            if eff_r_e < E:
                ids = [e for e in range(E) if e not in excl_sets[li]] or list(range(E))
                c_fit = c_l[ids].reshape(len(ids), -1)
                k = min(eff_r_e, c_fit.shape[0], c_fit.shape[1])
                _u, _s, vh = torch.linalg.svd(c_fit, full_matrices=False)
                core_l_tilde = vh[:k].reshape(k, c_l.shape[1], c_l.shape[2]).contiguous()
                core_l_t = torch.einsum("kri,ji->krj", core_l_tilde, r_in_mat) if r_in_mat is not None else core_l_tilde
                core_l_q = _round_factor(core_l_t, factor_dtype)
                ue_l = (c_l.reshape(E, -1) @ vh[:k].T).contiguous().float()
                layer_cores_t[li] = core_l_q
                layer_ue_t[li] = ue_l
                layer_c_eff.append(torch.einsum("ek,kri->eri", ue_l, core_l_q))
            else:
                core_l_t = torch.einsum("eri,ji->erj", c_l, r_in_mat) if r_in_mat is not None else c_l.contiguous()
                core_l_q = _round_factor(core_l_t, factor_dtype)
                layer_cores_t[li] = core_l_q
                layer_c_eff.append(core_l_q)

    layer_scales: list[np.ndarray] = []
    layer_recons: list[torch.Tensor] = []
    layer_residuals: list[torch.Tensor] = []
    tot_orig = 0.0
    tot_err = 0.0
    for li in range(L_g):
        w_f = layer_weights[li].float()
        recon_raw = torch.einsum("or,eri,ij->eoj", u_out_row_q, layer_c_eff[li], u_in_row_q)
        scale_arr, _pe, o_l, e_l = _compute_expert_gate(w_f, recon_raw, excl_sets[li], min_explained_var, h_sqrt)
        tot_orig += o_l
        tot_err += e_l
        sc_t = torch.from_numpy(scale_arr).to(dev).view(E, 1, 1)
        if fold_scale:
            if layer_ue_t[li] is not None:
                layer_ue_t[li] = layer_ue_t[li] * sc_t.view(E, 1)
                c_bank = shared_core_q if share_core else layer_cores_t[li]
                c_eff_l = torch.einsum("ek,kri->eri", layer_ue_t[li], c_bank)
            else:
                layer_cores_t[li] = layer_cores_t[li] * sc_t
                c_eff_l = layer_cores_t[li]
            recon_l = torch.einsum("or,eri,ij->eoj", u_out_row_q, c_eff_l, u_in_row_q)
            layer_scales.append(np.ones((E,), dtype=np.float32))
        else:
            recon_l = recon_raw * sc_t
            layer_scales.append(scale_arr)
        layer_recons.append(recon_l)
        layer_residuals.append(w_f - recon_l)

    layer_cores_np = [c.cpu().numpy().astype(np_dt) if c is not None else None for c in layer_cores_t]
    layer_ue_np = [u.cpu().numpy().astype(np.float32) if u is not None else None for u in layer_ue_t]

    explained = 1.0 - (tot_err / max(1e-12, tot_orig)) if tot_orig > 0 else 0.0
    return Tucker4DGroupResult(
        group_id=int(group_id),
        u_in=u_in_row_q.cpu().numpy().astype(np_dt),
        u_out=u_out_row_q.cpu().numpy().astype(np_dt),
        shared_core=shared_core_q.cpu().numpy().astype(np_dt) if shared_core_q is not None else None,
        layer_cores=layer_cores_np,
        layer_u_e=layer_ue_np,
        layer_scales=layer_scales,
        layer_recons=layer_recons,
        layer_residuals=layer_residuals,
        explained_var=float(explained),
        factor_dtype=factor_dtype,
    )


def tucker_forward_torch(
    x: torch.Tensor,          # [N, d_in]
    expert_id: int,
    u_in: torch.Tensor,       # [r_in, d_in]
    u_out: torch.Tensor,      # [d_out, r_out]
    core: torch.Tensor,       # [r_e, r_out, r_in]
    u_e: torch.Tensor | None = None,   # [E, r_e]
    scale: torch.Tensor | None = None, # [E]
) -> torch.Tensor:
    """Reference PyTorch forward matching `llama_build_tucker_mm_id` bit-for-bit."""
    xf = x.float()
    z_in = xf @ u_in.float().T
    if u_e is None:
        z_core = z_in @ core[expert_id].float().T
    else:
        c_e = torch.einsum("k,kri->ri", u_e[expert_id].float(), core.float())
        z_core = z_in @ c_e.T
    y = z_core @ u_out.float().T
    if scale is not None:
        y = y * scale[expert_id].float()
    return y.to(x.dtype)


def _write_tucker_factor(writer: Any, name: str, arr: np.ndarray, factor_dtype: str) -> None:
    """Write a Tucker factor/core tensor in its target GGUF storage type (`f16`, `f32`, or `q8_0`)."""
    if factor_dtype == "q8_0":
        if arr.shape[-1] % 32 == 0:
            try:
                import gguf
            except ImportError:
                from pathlib import Path
                import sys

                gguf_py = Path(__file__).resolve().parents[2] / "gguf-py"
                if gguf_py.is_dir() and str(gguf_py) not in sys.path:
                    sys.path.insert(0, str(gguf_py))
                import gguf

            q = gguf.quants.quantize(np.ascontiguousarray(arr, dtype=np.float32), gguf.GGMLQuantizationType.Q8_0)
            writer.add_tensor(name, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
            return
        writer.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float16))
        return
    np_dt = np.float16 if factor_dtype == "f16" else np.float32
    writer.add_tensor(name, np.ascontiguousarray(arr, dtype=np_dt))


def add_tucker_3d_to_gguf(
    writer: Any,
    base_name: str,
    res: Tucker3DResult,
    *,
    write_u_in: bool = True,
) -> int:
    """Write 3D per-layer Tucker tensors for `<base_name>` into a GGUFWriter. Returns tensor count."""
    n = 0
    if write_u_in:
        _write_tucker_factor(writer, f"{base_name}.tucker.u_in", res.u_in, res.factor_dtype)
        n += 1
    _write_tucker_factor(writer, f"{base_name}.tucker.u_out", res.u_out, res.factor_dtype)
    _write_tucker_factor(writer, f"{base_name}.tucker.core", res.core, res.factor_dtype)
    n += 2
    if res.u_e is not None:
        writer.add_tensor(f"{base_name}.tucker.u_e", np.ascontiguousarray(res.u_e, dtype=np.float32))
        n += 1
    if not np.allclose(res.scale, 1.0):
        writer.add_tensor(f"{base_name}.tucker.scale", np.ascontiguousarray(res.scale, dtype=np.float32))
        n += 1
    return n


def add_tucker_3d_joint_gu_to_gguf(
    writer: Any,
    layer_id: int,
    res_gate: Tucker3DResult,
    res_up: Tucker3DResult,
) -> int:
    """Write joint Gate+Up 3D Tucker tensors sharing a single `blk.{L}.ffn_gu_exps.weight.tucker.u_in`."""
    _write_tucker_factor(writer, f"blk.{layer_id}.ffn_gu_exps.weight.tucker.u_in", res_gate.u_in, res_gate.factor_dtype)
    n = 1
    n += add_tucker_3d_to_gguf(writer, f"blk.{layer_id}.ffn_gate_exps.weight", res_gate, write_u_in=False)
    n += add_tucker_3d_to_gguf(writer, f"blk.{layer_id}.ffn_up_exps.weight", res_up, write_u_in=False)
    return n


def add_tucker_4d_group_to_gguf(
    writer: Any,
    proj_suffix: str,  # e.g. "ffn_gate_exps.weight"
    layer_ids: Sequence[int],
    res: Tucker4DGroupResult,
) -> int:
    """Write 4D cross-layer shared Tucker group tensors + per-layer cores/u_e/scales into a GGUFWriter."""
    g = int(res.group_id)
    grp_prefix = f"tucker_group.{g}.{proj_suffix}"
    _write_tucker_factor(writer, f"{grp_prefix}.u_in", res.u_in, res.factor_dtype)
    _write_tucker_factor(writer, f"{grp_prefix}.u_out", res.u_out, res.factor_dtype)
    n = 2
    if res.shared_core is not None:
        _write_tucker_factor(writer, f"{grp_prefix}.core", res.shared_core, res.factor_dtype)
        n += 1
    for idx, lid in enumerate(layer_ids):
        base = f"blk.{lid}.{proj_suffix}"
        writer.add_uint32(f"tucker.group.{base}", g)
        if res.layer_cores[idx] is not None:
            _write_tucker_factor(writer, f"{base}.tucker.core", res.layer_cores[idx], res.factor_dtype)
            n += 1
        if res.layer_u_e[idx] is not None:
            writer.add_tensor(f"{base}.tucker.u_e", np.ascontiguousarray(res.layer_u_e[idx], dtype=np.float32))
            n += 1
        if not np.allclose(res.layer_scales[idx], 1.0):
            writer.add_tensor(f"{base}.tucker.scale", np.ascontiguousarray(res.layer_scales[idx], dtype=np.float32))
            n += 1
    return n
