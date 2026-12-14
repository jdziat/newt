"""Pure-GPU batched Dual-SVID factorizer for LittleBit dense linears and MoE expert stacks.

Supports:
  - Plain Dual-SVID (Frobenius-optimal)
  - ASVD / AWQ diagonal activation-aware Dual-SVID (`act_rms`, `act_alpha`), folding `S^{-1}` directly
    into LittleBit's input scale vector `g` (0 extra inference bytes, 0 extra runtime ops)
  - SVD-LLM / IO-SVD full Cholesky activation-whitened Dual-SVID (`whiten_chol` from `H = X^T X = L L^T`),
    un-whitening right singular vectors via `L^{-T}` before binarization plus exact Hessian-weighted `(h, g)`
    ALS refinement minimizing `||(W - W_hat) X^T||_F^2` (0 extra inference bytes, 0 extra runtime ops)
"""
from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def batched_rank1_nonneg(m: torch.Tensor, niter: int = 25) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank-1 SVD of non-negative batch m [B, R, C] via Perron-Frobenius power iteration.

    Returns (a [B, R], b [B, C]) with m ~= a b^T and sign convention matching `littlebit._rank1` (a.sum() >= 0).
    """
    b = m.sum(dim=1)  # strictly positive init for non-zero non-negative matrices
    bn = b.norm(dim=-1, keepdim=True)
    # Fallback to L2 column norms if sum was degenerate
    b = torch.where(bn > 1e-12, b / bn.clamp_min(1e-12), m.norm(dim=1) / m.norm(dim=1).norm(dim=-1, keepdim=True).clamp_min(1e-12))
    for _ in range(niter):
        a = torch.bmm(m, b.unsqueeze(-1)).squeeze(-1)
        a = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        b = torch.bmm(m.transpose(1, 2), a.unsqueeze(-1)).squeeze(-1)
        b = b / b.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    mb = torch.bmm(m, b.unsqueeze(-1)).squeeze(-1)
    s0 = mb.norm(dim=-1, keepdim=True)
    a = mb / s0.clamp_min(1e-12)
    neg = a.sum(dim=-1, keepdim=True) < 0
    a = torch.where(neg, -a, a)
    b = torch.where(neg, -b, b)
    return a * s0, b


@torch.no_grad()
def compute_whiten_chol(
    x_or_cov: torch.Tensor,
    *,
    is_cov: bool = False,
    damp: float = 1e-4,
) -> torch.Tensor:
    """Compute regularized lower-triangular Cholesky factor `L` of `H = X^T X / N + damp * diag_mean * I`.

    Args:
      x_or_cov: activations `[..., N, d_in]` when `is_cov=False`, or Gram matrix `[..., d_in, d_in]` when `is_cov=True`.
      damp: relative diagonal Tikhonov damping (automatically escalated on non-SPD fallback).
    Returns:
      `L` `[..., d_in, d_in]` float32 satisfying `L @ L.T ≈ H`.
    """
    t = x_or_cov.float()
    if is_cov:
        h = 0.5 * (t + t.transpose(-1, -2))
    else:
        n = max(1, int(t.shape[-2]))
        h = torch.matmul(t.transpose(-1, -2), t) / float(n)
    d = h.shape[-1]
    eye = torch.eye(d, dtype=torch.float32, device=h.device)
    diag_mean = h.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
    cur_damp = max(float(damp), 1e-7)
    for _ in range(6):
        h_reg = h + (cur_damp * diag_mean) * eye
        L, info = torch.linalg.cholesky_ex(h_reg)
        if int((info != 0).sum().item()) == 0:
            return L
        cur_damp *= 10.0
    # Final fallback: diagonal RMS Cholesky
    diag_rms = h.diagonal(dim1=-2, dim2=-1).clamp_min(1e-6).sqrt()
    return torch.diag_embed(diag_rms)


@torch.no_grad()
def compute_expert_act_stats(
    x_moe_cpu: torch.Tensor,
    topk_idx_cpu: torch.Tensor,
    e0: int,
    e1: int,
    *,
    mode: str = "diag",
    gu_local: torch.Tensor | None = None,
    swiglu_limit: float | None = None,
    max_tokens_per_expert: int = 4096,
    damp: float = 1e-4,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute per-expert activation statistics for `gate_up` (and optionally `down`) on `[e0, e1)`.

    Returns:
      - If `mode == "diag"`: `(gu_rms [n_loc, d_in], dn_rms [n_loc, d_mid] | None)`
      - If `mode == "cholesky"`: `(gu_chol [n_loc, d_in, d_in], dn_chol [n_loc, d_mid, d_mid] | None)`
    """
    if mode not in ("diag", "cholesky"):
        raise ValueError(f"mode must be 'diag' or 'cholesky', got {mode!r}")
    dev = torch.device(device)
    n_loc = e1 - e0
    H = x_moe_cpu.shape[-1]
    xf = x_moe_cpu.reshape(-1, H)
    ti = topk_idx_cpu.reshape(-1, topk_idx_cpu.shape[-1])

    # Layer-pooled fallback stats for experts with too few routed tokens
    sample_n = min(xf.shape[0], max_tokens_per_expert)
    x_pool = xf[:sample_n].to(dev, torch.float32)
    pool_rms = x_pool.pow(2).mean(dim=0).clamp_min(1e-8).sqrt()
    pool_chol = compute_whiten_chol(x_pool, damp=damp) if mode == "cholesky" else None

    mask = (ti >= e0) & (ti < e1)
    tok_ids, slot_ids = torch.nonzero(mask, as_tuple=True)
    le_all = ti[tok_ids, slot_ids] - e0

    gu_stats = []
    dn_stats = [] if gu_local is not None else None

    for le in range(n_loc):
        sel_pos = (le_all == le).nonzero(as_tuple=False).squeeze(-1)
        if sel_pos.numel() >= 8:
            if sel_pos.numel() > max_tokens_per_expert:
                sel_pos = sel_pos[:max_tokens_per_expert]
            xe = xf.index_select(0, tok_ids[sel_pos]).to(dev, torch.float32)
            if mode == "diag":
                gu_stats.append(xe.pow(2).mean(dim=0).clamp_min(1e-8).sqrt().cpu())
            else:
                gu_stats.append(compute_whiten_chol(xe, damp=damp).cpu())
        else:
            xe = x_pool
            gu_stats.append(pool_rms.cpu() if mode == "diag" else pool_chol.cpu())

        if gu_local is not None:
            gu_out = torch.nn.functional.linear(xe, gu_local[le].to(dev, torch.float32))
            g_part, u_part = gu_out.chunk(2, dim=-1)
            if swiglu_limit is not None and swiglu_limit > 0:
                act = torch.nn.functional.silu(g_part.clamp(max=swiglu_limit)) * u_part.clamp(min=-swiglu_limit, max=swiglu_limit)
            else:
                act = torch.nn.functional.silu(g_part) * u_part
            if mode == "diag":
                dn_stats.append(act.pow(2).mean(dim=0).clamp_min(1e-8).sqrt().cpu())
            else:
                dn_stats.append(compute_whiten_chol(act, damp=damp).cpu())

    gu_out_t = torch.stack(gu_stats, 0).contiguous()
    dn_out_t = torch.stack(dn_stats, 0).contiguous() if dn_stats is not None else None
    return gu_out_t, dn_out_t


@torch.no_grad()
def dual_svid_batch_gpu(
    w: torch.Tensor,
    rank: int,
    *,
    svd_mode: str = "exact",
    svd_extra: int = 64,
    svd_niter: int = 6,
    rank1_iters: int = 25,
    round_f16: bool = True,
    refine_hg: int = 0,
    whiten_chol: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Dual-SVID on a batch of matrices `w [B, d_out, d_in]` in float32 on `w.device`.

    If `whiten_chol` (`L [d_in, d_in]` or `[B, d_in, d_in]` where `L @ L.T = H = X^T X / N`) is provided,
    runs SVD-LLM / IO-SVD activation-whitened factorization (`W_tilde = W @ L`, un-whitening `V_lat = L^{-T} V_tilde`
    before binarization) and optional Hessian-weighted `(h, g)` ALS refinement minimizing `||(W - W_hat) L||_F^2`.

    Returns dict with keys: u_lat [B, d_out, r], v_lat [B, d_in, r], h [B, d_out], g [B, d_in], l [B, r].
    """
    B, d_out, d_in = w.shape
    if not 1 <= rank <= min(d_out, d_in):
        raise ValueError(f"rank {rank} out of range for shape {(d_out, d_in)}")
    wf = w.float()
    L = None
    if whiten_chol is not None:
        L = whiten_chol.to(wf.device, torch.float32)
        if L.ndim == 2:
            L = L.unsqueeze(0).expand(B, -1, -1)
        w_svd = torch.bmm(wf, L)
    else:
        w_svd = wf

    if svd_mode == "lowrank" and min(d_out, d_in) > rank + svd_extra:
        q = min(rank + svd_extra, min(d_out, d_in))
        u_full, s_full, v_full = torch.svd_lowrank(w_svd, q=q, niter=svd_niter)
        u = u_full[:, :, :rank]
        s = s_full[:, :rank]
        v = v_full[:, :, :rank]
    else:
        u_full, s_full, vh_full = torch.linalg.svd(w_svd, full_matrices=False)
        u = u_full[:, :, :rank]
        s = s_full[:, :rank]
        v = vh_full[:, :rank, :].transpose(1, 2)

    root = s.clamp_min(0.0).sqrt().unsqueeze(1)  # [B, 1, r]
    u_lat = u * root                             # [B, d_out, r]
    v_lat = v * root                             # [B, d_in, r]
    if L is not None:
        # Un-whiten right singular factor before binarization: (U_r S_r V_r^T) L^{-1} = U_lat (L^{-T} V_lat)^T
        v_lat = torch.linalg.solve_triangular(L.transpose(1, 2), v_lat, upper=True)

    h, l_u = batched_rank1_nonneg(u_lat.abs(), niter=rank1_iters)
    g, l_v = batched_rank1_nonneg(v_lat.abs(), niter=rank1_iters)
    l = l_u * l_v

    if refine_hg > 0:
        su = torch.where(u_lat >= 0, 1.0, -1.0)
        sv = torch.where(v_lat >= 0, 1.0, -1.0)
        ul = su * l.unsqueeze(1)
        if L is not None:
            # Exact Hessian-weighted ALS minimizing ||(W - W_hat) L||_F^2
            H_mat = torch.bmm(L, L.transpose(1, 2))                  # [B, d_in, d_in]
            WL = torch.bmm(wf, L)                                    # [B, d_out, d_in]
            WH = torch.bmm(wf, H_mat)                                # [B, d_out, d_in]
            eye = torch.eye(d_in, dtype=torch.float32, device=wf.device).unsqueeze(0)
            for _ in range(refine_hg):
                vg = sv * g.unsqueeze(-1)
                M_L = torch.bmm(torch.bmm(ul, vg.transpose(1, 2)), L)
                h = (WL * M_L).sum(dim=2) / (M_L * M_L).sum(dim=2).clamp_min(1e-12)
                # Solve ((A^T A) * H + eps*I) g = (A * WH).sum(dim=1)
                A = torch.bmm(ul * h.unsqueeze(-1), sv.transpose(1, 2))  # [B, d_out, d_in]
                AtA = torch.bmm(A.transpose(1, 2), A)                    # [B, d_in, d_in]
                lhs = AtA * H_mat
                d_reg = lhs.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-8)
                lhs = lhs + (1e-5 * d_reg) * eye
                rhs = (A * WH).sum(dim=1).unsqueeze(-1)                  # [B, d_in, 1]
                g = torch.linalg.solve(lhs, rhs).squeeze(-1)
        else:
            for _ in range(refine_hg):
                vg = sv * g.unsqueeze(-1)
                m_mat = torch.bmm(ul, vg.transpose(1, 2))
                h = (wf * m_mat).sum(dim=2) / (m_mat * m_mat).sum(dim=2).clamp_min(1e-12)
                uhl = ul * h.unsqueeze(-1)
                n_mat = torch.bmm(uhl, sv.transpose(1, 2))
                g = (wf * n_mat).sum(dim=1) / (n_mat * n_mat).sum(dim=1).clamp_min(1e-12)

    if round_f16:
        h = h.half().float()
        g = g.half().float()
        l = l.half().float()
    return {"u_lat": u_lat, "v_lat": v_lat, "h": h, "g": g, "l": l}


@torch.no_grad()
def dense_from_factors_gpu(f: dict[str, torch.Tensor]) -> torch.Tensor:
    """Reconstruct dense W [B, d_out, d_in] float32 from sign(u_lat), sign(v_lat), h, g, l."""
    su = torch.where(f["u_lat"] >= 0, 1.0, -1.0)
    sv = torch.where(f["v_lat"] >= 0, 1.0, -1.0)
    lhs = (su * f["h"].unsqueeze(-1)) * f["l"].unsqueeze(1)
    rhs = (sv * f["g"].unsqueeze(-1)).transpose(1, 2)
    return torch.bmm(lhs, rhs)


@torch.no_grad()
def factorize_stack_gpu(
    w: torch.Tensor,
    rank: int,
    *,
    residual: bool = True,
    device: torch.device | str | None = None,
    chunk: int = 32,
    svd_mode: str = "exact",
    svd_extra: int = 64,
    svd_niter: int = 6,
    latent_dtype: torch.dtype = torch.float32,
    round_f16: bool = True,
    refine_hg: int = 0,
    act_rms: torch.Tensor | None = None,
    act_alpha: float = 0.5,
    whiten_chol: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Factorize an expert weight stack w [E, d_out, d_in] on GPU in chunks of `chunk` experts.

    Supports optional activation-aware initialization:
      - `act_rms` (`[d_in]` or `[E, d_in]`): ASVD/AWQ diagonal column scaling `W_tilde = W * diag(rms^alpha)`
        with `diag(rms^-alpha)` folded directly into LittleBit's input scale vector `g` (0 extra ops/bytes).
      - `whiten_chol` (`[d_in, d_in]` or `[E, d_in, d_in]`): SVD-LLM/IO-SVD Cholesky whitening `W_tilde = W @ L`
        with `L^{-T}` un-whitening before binarization + Hessian-weighted `(h, g)` ALS (0 extra ops/bytes).

    Returns a flat CPU state dict with keys `{pri,res}_{u,v,h,g,l}` (u, v in `latent_dtype`; h, g, l in float32).
    """
    if device is None:
        dev = w.device if w.is_cuda else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    else:
        dev = torch.device(device)

    E, d_out, d_in = w.shape
    keys = ["pri_u", "pri_v", "pri_h", "pri_g", "pri_l"]
    if residual:
        keys += ["res_u", "res_v", "res_h", "res_g", "res_l"]
    out: dict[str, list[torch.Tensor]] = {k: [] for k in keys}

    scale_col = None
    if act_rms is not None and whiten_chol is None:
        rms = act_rms.float()
        if rms.ndim == 1:
            rms = rms.unsqueeze(0).expand(E, -1)
        scale_col = rms.clamp_min(1e-6) ** float(act_alpha)
        scale_col = scale_col / scale_col.mean(dim=-1, keepdim=True).clamp_min(1e-6)

    for e0 in range(0, E, chunk):
        e1 = min(e0 + chunk, E)
        wb = w[e0:e1].to(dev, dtype=torch.float32)
        L_chunk = None
        if whiten_chol is not None:
            L_chunk = whiten_chol[e0:e1] if whiten_chol.ndim == 3 else whiten_chol

        if scale_col is not None:
            sc = scale_col[e0:e1].to(dev)
            wb_in = wb * sc.unsqueeze(1)
        else:
            sc = None
            wb_in = wb

        pri = dual_svid_batch_gpu(
            wb_in, rank, svd_mode=svd_mode, svd_extra=svd_extra, svd_niter=svd_niter,
            round_f16=False if sc is not None else round_f16, refine_hg=refine_hg,
            whiten_chol=L_chunk,
        )
        if sc is not None:
            pri["g"] = pri["g"] / sc
            if round_f16:
                pri["h"] = pri["h"].half().float()
                pri["g"] = pri["g"].half().float()
                pri["l"] = pri["l"].half().float()

        out["pri_u"].append(pri["u_lat"].to(latent_dtype).cpu())
        out["pri_v"].append(pri["v_lat"].to(latent_dtype).cpu())
        out["pri_h"].append(pri["h"].cpu())
        out["pri_g"].append(pri["g"].cpu())
        out["pri_l"].append(pri["l"].cpu())
        if residual:
            rem = wb - dense_from_factors_gpu(pri)
            rem_in = (rem * sc.unsqueeze(1)) if sc is not None else rem
            res = dual_svid_batch_gpu(
                rem_in, rank, svd_mode=svd_mode, svd_extra=svd_extra, svd_niter=svd_niter,
                round_f16=False if sc is not None else round_f16, refine_hg=refine_hg,
                whiten_chol=L_chunk,
            )
            if sc is not None:
                res["g"] = res["g"] / sc
                if round_f16:
                    res["h"] = res["h"].half().float()
                    res["g"] = res["g"].half().float()
                    res["l"] = res["l"].half().float()
            out["res_u"].append(res["u_lat"].to(latent_dtype).cpu())
            out["res_v"].append(res["v_lat"].to(latent_dtype).cpu())
            out["res_h"].append(res["h"].cpu())
            out["res_g"].append(res["g"].cpu())
            out["res_l"].append(res["l"].cpu())

    return {k: torch.cat(v, dim=0).contiguous() for k, v in out.items()}


@torch.no_grad()
def _build_submoe_bases_local(
    wf: torch.Tensor,
    group_ids: torch.Tensor,
    n_groups: int,
    als_iters: int = 2,
) -> torch.Tensor:
    """Compute sign-aligned, ALS-refined cluster consensus bases `[K, d_out, d_in]` from local experts `wf`."""
    K = int(n_groups)
    d_out, d_in = int(wf.shape[1]), int(wf.shape[2])
    bases = torch.zeros((K, d_out, d_in), dtype=torch.float32, device=wf.device)
    for c in range(K):
        members = torch.nonzero(group_ids == c, as_tuple=False).squeeze(-1)
        if members.numel() == 0:
            continue
        wm = wf.index_select(0, members)
        ref = wm[0]
        dots = (wm * ref.unsqueeze(0)).sum(dim=(1, 2))
        sgns = torch.where(dots >= 0.0, 1.0, -1.0).view(-1, 1, 1)
        b_c = (sgns * wm).mean(dim=0)
        for _ in range(als_iters):
            b2 = float((b_c * b_c).sum().item())
            if b2 <= 1e-24:
                break
            a_m = (wm * b_c.unsqueeze(0)).sum(dim=(1, 2)) / b2
            a2 = float((a_m * a_m).sum().item())
            if a2 > 1e-24:
                b_c = (a_m.view(-1, 1, 1) * wm).sum(dim=0) / a2
        bases[c] = b_c
    return bases


@torch.no_grad()
def compute_submoe_consensus_ep(
    w_local: torch.Tensor,
    n_groups: int,
    *,
    iters: int = 20,
    seed: int = 1337,
    sketch_r: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute global Sub-MoE K-group cluster consensus bases `[K, d_out, d_in]` and local `group_ids [E_local]`.

    Supports both single-rank (`world == 1`) and multi-rank EP (`world > 1`, `torch.distributed` initialized)
    by gathering compact two-sided random sketches `[E_local, sketch_r^2]` across EP ranks, running spherical
    k-means++ identically on rank 0, broadcasting `group_ids`, and all-reducing sign-aligned cluster centroids.
    """
    import torch.distributed as dist
    from submoe import submoe_cluster_experts

    wf = w_local.detach().float()
    dev = wf.device
    e_loc, d_out, d_in = wf.shape
    world = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
    rank = dist.get_rank() if world > 1 else 0
    e_total = e_loc * world
    K = max(1, min(int(n_groups), e_total))

    if world == 1:
        gids = submoe_cluster_experts(wf, n_groups=K, iters=iters, seed=seed).to(torch.int32)
        bases = _build_submoe_bases_local(wf, gids, K)
        return bases, gids

    # Separable two-sided Johnson-Lindenstrauss sketch: [E_local, s1 * s2] (identical seed on all ranks)
    s1 = min(int(sketch_r), d_out)
    s2 = min(int(sketch_r), d_in)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 9973)
    proj_l = torch.randn((s1, d_out), generator=gen, dtype=torch.float32).to(dev) / float(d_out ** 0.5)
    proj_r = torch.randn((d_in, s2), generator=gen, dtype=torch.float32).to(dev) / float(d_in ** 0.5)
    sk_loc = torch.matmul(torch.matmul(proj_l.unsqueeze(0), wf), proj_r.unsqueeze(0)).reshape(e_loc, s1 * s2).contiguous()

    sk_list = [torch.empty_like(sk_loc) for _ in range(world)]
    dist.all_gather(sk_list, sk_loc)
    sk_all = torch.cat(sk_list, dim=0)  # [E_total, s1 * s2]

    all_gids = torch.empty((e_total,), dtype=torch.int32, device=dev)
    if rank == 0:
        all_gids.copy_(submoe_cluster_experts(sk_all, n_groups=K, iters=iters, seed=seed).to(torch.int32))
    dist.broadcast(all_gids, src=0)

    # Consistent per-cluster sign reference in sketch space so all EP ranks align orientations identically
    sk_unit = sk_all / sk_all.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    c_ref = torch.zeros((K, s1 * s2), dtype=torch.float32, device=dev)
    for c in range(K):
        m = torch.nonzero(all_gids == c, as_tuple=False).squeeze(-1)
        if m.numel() > 0:
            c_ref[c] = sk_unit[m[0]]

    e0 = rank * e_loc
    gids_loc = all_gids[e0: e0 + e_loc].contiguous()
    sk_loc_unit = sk_unit[e0: e0 + e_loc]
    dots = (sk_loc_unit * c_ref.index_select(0, gids_loc.long())).sum(dim=-1)
    sgns = torch.where(dots >= 0.0, 1.0, -1.0).view(-1, 1, 1)

    bases_sum = torch.zeros((K, d_out, d_in), dtype=torch.float32, device=dev)
    counts = torch.zeros((K,), dtype=torch.float32, device=dev)
    for c in range(K):
        m = torch.nonzero(gids_loc == c, as_tuple=False).squeeze(-1)
        if m.numel() > 0:
            bases_sum[c] = (wf.index_select(0, m) * sgns.index_select(0, m)).sum(dim=0)
            counts[c] = float(m.numel())
    dist.all_reduce(bases_sum, op=dist.ReduceOp.SUM)
    dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    bases = bases_sum / counts.clamp_min(1.0).view(K, 1, 1)
    return bases.contiguous(), gids_loc


@torch.no_grad()
def factorize_stack_shared_basis_gpu(
    w: torch.Tensor,
    rank: int,
    shared_rank: int,
    *,
    residual: bool = True,
    device: torch.device | str | None = None,
    chunk: int = 32,
    svd_mode: str = "exact",
    svd_extra: int = 64,
    svd_niter: int = 6,
    latent_dtype: torch.dtype = torch.float32,
    round_f16: bool = True,
    refine_hg: int = 0,
    act_rms: torch.Tensor | None = None,
    act_alpha: float = 0.5,
    whiten_chol: torch.Tensor | None = None,
    shared_consensus: torch.Tensor | None = None,
    n_groups: int = 1,
    shared_group_ids: torch.Tensor | None = None,
    cluster_iters: int = 20,
    cluster_seed: int = 1337,
) -> dict[str, torch.Tensor]:
    """Cross-Expert Shared Basis (K=1) or Sub-MoE K-Group Clustered Bases (`n_groups > 1`) + Expert Residuals.

    When `n_groups <= 1` (backward-compatible global basis):
      - Factors 2D consensus `W_bar [d_out, d_in]` -> 2D `shared_u [d_out, r_s]`, `shared_v [d_in, r_s]`,
        1D `shared_{h,g,l}`, and `shared_alpha [E_local]`.
    When `n_groups > 1` (Sub-MoE K-group bases):
      - Partitions experts into `K` functional clusters via `submoe.submoe_cluster_experts` (or uses
        EP-gathered `shared_consensus [K, d_out, d_in]` + `shared_group_ids [E_local]`).
      - Factors all `K` bases -> 3D `shared_u [K, d_out, r_s]`, `shared_v [K, d_in, r_s]`,
        2D `shared_h [K, d_out]`, `shared_g [K, d_in]`, `shared_l [K, r_s]`,
        `shared_alpha [E_local]` (float32), and `shared_group_ids [E_local]` (int32 in `[0, K)`).
    """
    if shared_rank <= 0:
        return factorize_stack_gpu(
            w, rank, residual=residual, device=device, chunk=chunk, svd_mode=svd_mode,
            svd_extra=svd_extra, svd_niter=svd_niter, latent_dtype=latent_dtype,
            round_f16=round_f16, refine_hg=refine_hg, act_rms=act_rms,
            act_alpha=act_alpha, whiten_chol=whiten_chol,
        )
    if device is None:
        dev = w.device if w.is_cuda else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    else:
        dev = torch.device(device)

    wf = w.to(dev, dtype=torch.float32)
    use_multi_group = (
        int(n_groups) > 1
        or (shared_consensus is not None and shared_consensus.ndim == 3)
        or (shared_group_ids is not None)
    )

    if use_multi_group:
        if shared_consensus is not None and shared_consensus.ndim == 3:
            bases = shared_consensus.to(dev, dtype=torch.float32)
            K = int(bases.shape[0])
            if shared_group_ids is not None:
                group_ids = shared_group_ids.to(dev, dtype=torch.int32).reshape(-1)
                if group_ids.numel() != wf.shape[0]:
                    raise ValueError(f"shared_group_ids length {group_ids.numel()} != n_experts {wf.shape[0]}")
                if int(group_ids.min().item()) < 0 or int(group_ids.max().item()) >= K:
                    raise ValueError(
                        f"shared_group_ids values [{int(group_ids.min().item())}, {int(group_ids.max().item())}] "
                        f"out of range [0, {K})"
                    )
            else:
                b_flat = bases.reshape(K, -1)
                b_unit = b_flat / b_flat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                w_flat = wf.reshape(wf.shape[0], -1)
                sims = (w_flat @ b_unit.t()).abs()
                group_ids = sims.argmax(dim=-1).to(torch.int32)
        else:
            from submoe import submoe_cluster_experts

            if shared_group_ids is not None:
                group_ids = shared_group_ids.to(dev, dtype=torch.int32).reshape(-1)
                if group_ids.numel() != wf.shape[0]:
                    raise ValueError(f"shared_group_ids length {group_ids.numel()} != n_experts {wf.shape[0]}")
                K = max(1, int(n_groups))
                g_min = int(group_ids.min().item())
                g_max = int(group_ids.max().item())
                if g_min < 0 or g_max >= K:
                    raise ValueError(
                        f"shared_group_ids values [{g_min}, {g_max}] out of range [0, {K}) "
                        "(pass matching n_groups >= max(shared_group_ids) + 1)"
                    )
            else:
                K = max(1, min(int(n_groups), int(wf.shape[0])))
                group_ids = submoe_cluster_experts(wf, n_groups=K, iters=cluster_iters, seed=cluster_seed).to(dev, torch.int32)
            bases = _build_submoe_bases_local(wf, group_ids, K)

        sh_r = min(int(shared_rank), int(bases.shape[1]), int(bases.shape[2]))
        sh_chol = whiten_chol.mean(dim=0) if (whiten_chol is not None and whiten_chol.ndim == 3) else whiten_chol
        sh_sd = dual_svid_batch_gpu(
            bases, sh_r, svd_mode=svd_mode, svd_extra=svd_extra, svd_niter=svd_niter,
            round_f16=round_f16, refine_hg=refine_hg, whiten_chol=sh_chol,
        )
        b_hat = dense_from_factors_gpu(sh_sd)  # [K, d_out, d_in]
        gids_l = group_ids.long()
        b_norm2 = (b_hat * b_hat).sum(dim=(1, 2)).clamp_min(1e-12)  # [K]
        b_sel = b_hat.index_select(0, gids_l)  # [E_local, d_out, d_in]
        alpha = (wf * b_sel).sum(dim=(1, 2)) / b_norm2.index_select(0, gids_l)  # [E_local]
        rem = wf - alpha.view(-1, 1, 1) * b_sel

        sd = factorize_stack_gpu(
            rem, rank, residual=residual, device=dev, chunk=chunk, svd_mode=svd_mode,
            svd_extra=svd_extra, svd_niter=svd_niter, latent_dtype=latent_dtype,
            round_f16=round_f16, refine_hg=refine_hg, act_rms=act_rms,
            act_alpha=act_alpha, whiten_chol=whiten_chol,
        )
        sd["shared_u"] = sh_sd["u_lat"].to(latent_dtype).cpu().contiguous()
        sd["shared_v"] = sh_sd["v_lat"].to(latent_dtype).cpu().contiguous()
        sd["shared_h"] = sh_sd["h"].cpu().contiguous()
        sd["shared_g"] = sh_sd["g"].cpu().contiguous()
        sd["shared_l"] = sh_sd["l"].cpu().contiguous()
        sd["shared_alpha"] = alpha.float().cpu().contiguous()
        sd["shared_group_ids"] = group_ids.to(torch.int32).cpu().contiguous()
        return sd

    if shared_consensus is not None:
        w_bar = shared_consensus.to(dev, dtype=torch.float32)
    else:
        # Sign-aligned consensus: align each expert's orientation to the leading expert mean
        ref = wf.mean(dim=0)
        if float(ref.norm().item()) < 1e-8:
            ref = wf[0]
        dots = (wf * ref.unsqueeze(0)).sum(dim=(1, 2))
        orient = torch.where(dots >= 0.0, 1.0, -1.0).view(-1, 1, 1)
        w_bar = (wf * orient).mean(dim=0)

    sh_r = min(int(shared_rank), int(w_bar.shape[0]), int(w_bar.shape[1]))
    sh_chol = whiten_chol.mean(dim=0) if (whiten_chol is not None and whiten_chol.ndim == 3) else whiten_chol
    sh_sd = dual_svid_batch_gpu(
        w_bar.unsqueeze(0), sh_r, svd_mode=svd_mode, svd_extra=svd_extra, svd_niter=svd_niter,
        round_f16=round_f16, refine_hg=refine_hg, whiten_chol=sh_chol,
    )
    w_sh = dense_from_factors_gpu(sh_sd)[0]  # [d_out, d_in]
    denom = float((w_sh * w_sh).sum().clamp_min(1e-12).item())
    alpha = (wf * w_sh.unsqueeze(0)).sum(dim=(1, 2)) / denom  # [E]
    rem = wf - alpha.view(-1, 1, 1) * w_sh.unsqueeze(0)

    sd = factorize_stack_gpu(
        rem, rank, residual=residual, device=dev, chunk=chunk, svd_mode=svd_mode,
        svd_extra=svd_extra, svd_niter=svd_niter, latent_dtype=latent_dtype,
        round_f16=round_f16, refine_hg=refine_hg, act_rms=act_rms,
        act_alpha=act_alpha, whiten_chol=whiten_chol,
    )
    sd["shared_u"] = sh_sd["u_lat"][0].to(latent_dtype).cpu().contiguous()
    sd["shared_v"] = sh_sd["v_lat"][0].to(latent_dtype).cpu().contiguous()
    sd["shared_h"] = sh_sd["h"][0].cpu().contiguous()
    sd["shared_g"] = sh_sd["g"][0].cpu().contiguous()
    sd["shared_l"] = sh_sd["l"][0].cpu().contiguous()
    sd["shared_alpha"] = alpha.float().cpu().contiguous()
    return sd


@torch.no_grad()
def factorize_matrix_gpu(
    w,
    rank: int,
    *,
    residual: bool = True,
    latent: bool = False,
    device: torch.device | str | None = None,
    svd_mode: str = "exact",
    refine_hg: int = 0,
    act_rms: torch.Tensor | None = None,
    act_alpha: float = 0.5,
    whiten_chol: torch.Tensor | None = None,
) -> dict:
    """Drop-in GPU-accelerated equivalent of `littlebit.factorize(w, rank, residual=..., latent=...)`."""
    t = w if torch.is_tensor(w) else torch.from_numpy(np.asarray(w, dtype=np.float32))
    sd = factorize_stack_gpu(
        t.unsqueeze(0), rank, residual=residual, device=device, chunk=1, svd_mode=svd_mode,
        refine_hg=refine_hg, act_rms=act_rms, act_alpha=act_alpha, whiten_chol=whiten_chol,
    )

    def _to_lb_dict(pfx: str) -> dict:
        u = sd[f"{pfx}_u"][0].float().numpy()
        v = sd[f"{pfx}_v"][0].float().numpy()
        d = {
            "u_sign": np.where(u >= 0, 1, -1).astype(np.int8),
            "v_sign": np.where(v >= 0, 1, -1).astype(np.int8),
            "h": sd[f"{pfx}_h"][0].float().numpy(),
            "g": sd[f"{pfx}_g"][0].float().numpy(),
            "l": sd[f"{pfx}_l"][0].float().numpy(),
        }
        if latent:
            d["u_lat"] = u.astype(np.float32)
            d["v_lat"] = v.astype(np.float32)
        return d

    primary = _to_lb_dict("pri")
    if residual:
        primary["res"] = _to_lb_dict("res")
    return primary


@torch.no_grad()
def factorize_experts_gpu(
    w_stack,
    rank: int,
    *,
    residual: bool = True,
    latent: bool = False,
    device: torch.device | str | None = None,
    chunk: int = 32,
    svd_mode: str = "exact",
) -> dict:
    """Drop-in GPU-accelerated equivalent of `granite_moe.factorize_experts(w_stack, rank, ...)`."""
    t = w_stack if torch.is_tensor(w_stack) else torch.from_numpy(np.asarray(w_stack, dtype=np.float32))
    sd = factorize_stack_gpu(t, rank, residual=residual, device=device, chunk=chunk, svd_mode=svd_mode)

    def _to_stack_dict(pfx: str) -> dict:
        u = sd[f"{pfx}_u"].float().numpy()
        v = sd[f"{pfx}_v"].float().numpy()
        d = {
            "u_sign": np.where(u >= 0, 1, -1).astype(np.int8),
            "v_sign": np.where(v >= 0, 1, -1).astype(np.int8),
            "h": sd[f"{pfx}_h"].float().numpy(),
            "g": sd[f"{pfx}_g"].float().numpy(),
            "l": sd[f"{pfx}_l"].float().numpy(),
        }
        if latent:
            d["u_lat"] = u.astype(np.float32)
            d["v_lat"] = v.astype(np.float32)
        return d

    primary = _to_stack_dict("pri")
    if residual:
        primary["res"] = _to_stack_dict("res")
    return primary
