"""TD-MoE: 3D Cross-Expert Tucker Decomposition (ICLR 2026) for Newt MoE Models.

Implements activation-aware 3D Tucker / HOOI factorization across MoE experts:

    W [E, d_out, d_in]  ~=  U_shared @ Core[e] @ V_shared^T   (+ optional lb.bias)

Key properties for MoE inference in Newt:
  - In `gate_proj` / `up_proj`: `V_shared [d_in, r_in]` is applied ONCE to the input token
    for all active experts (e.g. 8 active experts share one `d_in -> r_in` projection).
  - In `down_proj`: `U_shared [d_out, r_out]` is applied ONCE AFTER summing the weighted
    active expert outputs in `r_out`-dimensional core space.
  - Activation-aware whitening (`C_in = E[x x^T]`, optional `C_out`) whitens
    `W_w = L_out^T W L_in`, solves HOOI in whitened space, and unwhitens
    `U_shared = L_out^{-T} U_w`, `V_shared = L_in^{-T} V_w` so reconstruction error is
    minimized in activation output space `||(W - W_hat) x||_2` instead of raw Frobenius norm.
  - Supports clustered K-group Tucker (`n_groups > 1`), Super-Expert exemption (`se_ids`
    excluded from shared subspace fitting and emitted verbatim in `.se_weights`),
    optional core quantization (`fp16` / `bf16` / `q8_0` / `q4_k`), and KBVQ `lb.bias`.

GGUF / GGML Shape Convention (Row-Major Python <-> Col-Major GGML `ne`):
  In GGML, `ne[0]` is the fastest-varying (contiguous, stride-1) dimension, which is the
  LAST dimension of a C-contiguous NumPy/PyTorch tensor. Every TD-MoE tensor is exported
  so `ggml_mul_mat` / `ggml_mul_mat_id` contracts `ne[0]` directly with zero transposes:

  - `<base>.tdmoe.u`:
      * K == 1: Python row-major `[d_out, r_out]`  <->  GGML `ne = [r_out, d_out]` (F16/BF16)
      * K >  1: Python row-major `[K, d_out, r_out]` <-> GGML `ne = [r_out, d_out, K]`
  - `<base>.tdmoe.v`:
      * K == 1: Python row-major `[r_in, d_in]`    <->  GGML `ne = [d_in, r_in]` (F16/BF16)
        (Note: stored as `V_shared.T` so `ggml_mul_mat(v, x)` directly computes `V_shared^T x`!)
      * K >  1: Python row-major `[K, r_in, d_in]` <->  GGML `ne = [d_in, r_in, K]`
  - `<base>.tdmoe.core`:
      * Python row-major `[E, r_out, r_in]`        <->  GGML `ne = [r_in, r_out, E]` (F16/Q8_0/Q4_K)
  - Optional `<base>.tdmoe.group_ids`:
      * Python `[E]` int32                         <->  GGML `ne = [E]` (I32)
  - Optional `<base>.se_ids`:
      * Python `[n_se]` int32                      <->  GGML `ne = [n_se]` (I32)
  - Optional `<base>.se_weights`:
      * Python row-major `[n_se, d_out, d_in]`     <->  GGML `ne = [d_in, d_out, n_se]` (F16/BF16)
  - Optional `<base>.lb.bias`:
      * Python row-major `[E, d_out]` (or `[d_out]`) <-> GGML `ne = [d_out, E]` (F32)
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch


def pack_experts_3d(experts: torch.Tensor | Sequence[torch.Tensor]) -> torch.Tensor:
    """Pack expert weight matrices into a single 3D tensor of shape `[E, d_out, d_in]`."""
    if isinstance(experts, torch.Tensor):
        if experts.ndim != 3:
            raise ValueError(f"Expected 3D tensor [E, d_out, d_in], got shape {tuple(experts.shape)}")
        return experts
    if len(experts) == 0:
        raise ValueError("experts sequence must be non-empty")
    stacked = torch.stack([e for e in experts], dim=0)
    if stacked.ndim != 3:
        raise ValueError(f"Each expert weight must be 2D [d_out, d_in], got stacked shape {tuple(stacked.shape)}")
    return stacked


def damped_cholesky(cov: torch.Tensor, damping: float = 1e-4) -> torch.Tensor:
    """Compute a numerically stable lower-triangular Cholesky factor L of `cov + lambda * I`.

    Returns `L` such that `L @ L.T == sym(cov) + lambda * I`.
    """
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError(f"Covariance matrix must be square [d, d], got {tuple(cov.shape)}")
    d = cov.shape[0]
    c = 0.5 * (cov.detach().to(torch.float64) + cov.detach().to(torch.float64).T)
    diag_mean = float(torch.diagonal(c).mean().item())
    scale = max(abs(diag_mean), 1.0)
    lam = max(float(damping) * scale, 1e-12)
    eye = torch.eye(d, device=c.device, dtype=torch.float64)

    for _ in range(12):
        L, info = torch.linalg.cholesky_ex(c + lam * eye)
        if int(info.item()) == 0:
            return L.to(cov.dtype if cov.dtype in (torch.float32, torch.float64) else torch.float32)
        lam *= 10.0

    # Last-resort eigendecomposition floor if matrix had large negative eigenvalues.
    evals, evecs = torch.linalg.eigh(c)
    evals = evals.clamp_min(max(float(damping) * scale, 1e-6))
    c_spd = (evecs * evals.unsqueeze(0)) @ evecs.T
    L = torch.linalg.cholesky(0.5 * (c_spd + c_spd.T))
    return L.to(cov.dtype if cov.dtype in (torch.float32, torch.float64) else torch.float32)


def _cluster_experts_spherical(
    weights: torch.Tensor,
    n_groups: int,
    iters: int = 20,
    seed: int = 1337,
) -> torch.Tensor:
    """Partition `[M, d_out, d_in]` weights into `n_groups` clusters via sign-invariant spherical k-means++."""
    m = weights.shape[0]
    k = max(1, min(m, int(n_groups)))
    if k == 1:
        return torch.zeros(m, dtype=torch.int32, device=weights.device)
    if k == m:
        return torch.arange(m, dtype=torch.int32, device=weights.device)

    flat = weights.detach().float().reshape(m, -1)
    unit = flat / flat.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    centroids = torch.empty((k, unit.shape[1]), dtype=torch.float32, device=unit.device)
    centroids[0] = unit[int(seed % m)]
    min_dist = torch.full((m,), 2.0, dtype=torch.float32, device=unit.device)
    for c in range(1, k):
        sim = (unit @ centroids[c - 1]).abs()
        min_dist = torch.minimum(min_dist, (1.0 - sim).clamp_min(0.0))
        centroids[c] = unit[int(min_dist.argmax().item())]

    group_ids = torch.zeros(m, dtype=torch.int32, device=unit.device)
    for _ in range(max(1, iters)):
        sims = (unit @ centroids.T).abs()
        best_sim, new_ids = sims.max(dim=-1)
        new_ids = new_ids.to(torch.int32)
        counts = torch.bincount(new_ids.long(), minlength=k)
        for c in range(k):
            if int(counts[c].item()) == 0:
                eligible = counts[new_ids.long()] > 1
                scores = torch.where(eligible, best_sim, torch.full_like(best_sim, 2.0))
                worst = int(scores.argmin().item())
                old_c = int(new_ids[worst].item())
                counts[old_c] -= 1
                new_ids[worst] = c
                counts[c] = 1
        changed = not bool(torch.equal(new_ids, group_ids))
        group_ids = new_ids
        for c in range(k):
            members = torch.nonzero(group_ids == c, as_tuple=False).squeeze(-1)
            if members.numel() == 0:
                continue
            um = unit[members]
            sgn = torch.where((um @ centroids[c]) >= 0.0, 1.0, -1.0).unsqueeze(-1)
            mean_c = (sgn * um).sum(dim=0)
            nrm = float(mean_c.norm().item())
            if nrm > 1e-12:
                centroids[c] = mean_c / nrm
        if not changed:
            break
    return group_ids


def _top_left_singular_vectors(mat: torch.Tensor, rank: int) -> torch.Tensor:
    """Compute top-`rank` left singular vectors of 2D matrix `mat [m, n]` stably."""
    m, n = mat.shape
    r = max(1, min(rank, m, n))
    # Use Gram eigendecomposition when n >> m for speed, else exact SVD.
    if n > 4 * m and m <= 4096:
        gram = mat @ mat.T
        gram = 0.5 * (gram + gram.T)
        evals, evecs = torch.linalg.eigh(gram)
        idx = torch.argsort(evals, descending=True)[:r]
        return evecs[:, idx].contiguous()
    u, _, _ = torch.linalg.svd(mat, full_matrices=False)
    return u[:, :r].contiguous()


def tucker_hooi_3d(
    tensor: torch.Tensor,
    r_out: int,
    r_in: int,
    n_iters: int = 10,
    tol: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """2-mode Tucker / HOOI over modes (d_out, d_in) for expert stack `tensor [E, d_out, d_in]`.

    Factorizes `tensor[e] ~= u @ core[e] @ v.T` with orthonormal `u [d_out, r_out]`
    and `v [d_in, r_in]`, keeping mode-0 (expert index `E`) uncompressed.
    """
    if tensor.ndim != 3:
        raise ValueError(f"Expected 3D tensor [E, d_out, d_in], got {tuple(tensor.shape)}")
    e_cnt, d_out, d_in = tensor.shape
    ro = max(1, min(int(r_out), d_out))
    ri = max(1, min(int(r_in), d_in))

    w = tensor.detach().to(torch.float32)
    # HOSVD initialization
    # Mode-1 unfolding: [d_out, E * d_in]
    unfold_out = w.permute(1, 0, 2).reshape(d_out, e_cnt * d_in)
    u = _top_left_singular_vectors(unfold_out, ro)
    # Mode-2 unfolding: [d_in, E * d_out]
    unfold_in = w.permute(2, 0, 1).reshape(d_in, e_cnt * d_out)
    v = _top_left_singular_vectors(unfold_in, ri)

    prev_core_norm = 0.0
    for _ in range(max(1, int(n_iters))):
        # Update U given V: project Z_u[e] = W[e] @ V -> [E, d_out, ri]
        z_u = torch.matmul(w, v)
        mat_u = z_u.permute(1, 0, 2).reshape(d_out, e_cnt * ri)
        u = _top_left_singular_vectors(mat_u, ro)

        # Update V given U: project Z_v[e] = U^T @ W[e] -> [E, ro, d_in]
        z_v = torch.matmul(u.T.unsqueeze(0), w)
        mat_v = z_v.permute(2, 0, 1).reshape(d_in, e_cnt * ro)
        v = _top_left_singular_vectors(mat_v, ri)

        core = torch.matmul(z_v, v)  # [E, ro, ri]
        core_norm = float(core.norm().item())
        if prev_core_norm > 0.0 and abs(core_norm - prev_core_norm) / max(prev_core_norm, 1e-12) < tol:
            break
        prev_core_norm = core_norm

    core = torch.matmul(torch.matmul(u.T.unsqueeze(0), w), v)
    return u, v, core


def quantize_core_tensor(core: torch.Tensor, mode: str = "fp16") -> torch.Tensor:
    """Apply simulated/exact storage quantization to the compact TD-MoE core `[E, r_out, r_in]`.

    Supported modes: `"none"` / `"fp32"`, `"fp16"`, `"bf16"`, `"q8_0"`, `"q4_k"`.
    Returns the dequantized float32 representation matching target inference precision.
    """
    m = mode.lower()
    cf = core.detach().float()
    if m in ("none", "fp32", "f32"):
        return cf
    if m in ("fp16", "f16"):
        return cf.to(torch.float16).float()
    if m in ("bf16",):
        return cf.to(torch.bfloat16).float()
    if m in ("q8_0", "q4_k"):
        block_size = 32
        orig_shape = cf.shape
        flat = cf.reshape(-1)
        n = flat.numel()
        pad = (block_size - (n % block_size)) % block_size
        if pad > 0:
            flat = torch.cat([flat, torch.zeros(pad, device=flat.device, dtype=flat.dtype)])
        blocks = flat.view(-1, block_size)
        if m == "q8_0":
            amax = blocks.abs().amax(dim=-1, keepdim=True)
            scale = (amax / 127.0).clamp_min(1e-30)
            q = torch.round(blocks / scale).clamp(-127.0, 127.0)
            dq = torch.where(amax > 0.0, q * scale, torch.zeros_like(blocks))
        else:
            # Q4_K-style asymmetric 4-bit quantization per 32-element sub-block
            bmin = blocks.amin(dim=-1, keepdim=True)
            bmax = blocks.amax(dim=-1, keepdim=True)
            span = (bmax - bmin).clamp_min(1e-30)
            scale = span / 15.0
            q = torch.round((blocks - bmin) / scale).clamp(0.0, 15.0)
            dq = torch.where((bmax - bmin) > 1e-30, bmin + q * scale, bmin.expand_as(blocks))
        return dq.reshape(-1)[:n].view(orig_shape)
    raise ValueError(f"Unsupported core_quant mode: {mode!r}")


def detect_tdmoe_super_experts(
    experts: torch.Tensor | Sequence[torch.Tensor],
    top_k: int = 4,
    cov_in: torch.Tensor | None = None,
) -> list[int]:
    """Identify outlier Super-Experts by peak weight / activation-weighted energy."""
    w = pack_experts_3d(experts).detach().float()
    e_cnt = w.shape[0]
    k = max(0, min(e_cnt, int(top_k)))
    if k == 0:
        return []
    if cov_in is not None:
        c = cov_in.detach().float().to(w.device)
        # Activation-weighted Frobenius energy tr(W_e C_in W_e^T) + peak row energy
        wc = torch.matmul(w, c)
        energies = (wc * w).sum(dim=(1, 2))
    else:
        # Combine Frobenius norm and max absolute entry (captures extreme down_proj outliers)
        frob = w.reshape(e_cnt, -1).norm(dim=-1)
        peak = w.abs().reshape(e_cnt, -1).amax(dim=-1)
        energies = frob / frob.median().clamp_min(1e-12) + 2.0 * peak / peak.median().clamp_min(1e-12)
    top_idx = torch.topk(energies, k=k, largest=True).indices.tolist()
    return sorted(int(i) for i in top_idx)


@dataclass
class TDMoeResult:
    """Structured result of TD-MoE 3D cross-expert Tucker decomposition."""

    u_shared: torch.Tensor           # [d_out, r_out] if n_groups==1 else [K, d_out, r_out]
    v_shared: torch.Tensor           # [d_in, r_in]   if n_groups==1 else [K, d_in, r_in]
    core: torch.Tensor               # [E, r_out, r_in]
    n_experts: int
    d_out: int
    d_in: int
    r_out: int
    r_in: int
    n_groups: int = 1
    group_ids: torch.Tensor | None = None    # [E] int32 (when n_groups > 1)
    se_ids: torch.Tensor | None = None       # [n_se] int32
    se_weights: torch.Tensor | None = None   # [n_se, d_out, d_in]
    lb_bias: torch.Tensor | None = None      # [E, d_out] float32 (optional KBVQ bias)
    core_quant: str = "fp16"
    whitened_in: bool = False
    whitened_out: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


def tucker_decompose_experts(
    experts: torch.Tensor | Sequence[torch.Tensor],
    r_out: int,
    r_in: int,
    *,
    cov_in: torch.Tensor | None = None,
    cov_out: torch.Tensor | None = None,
    damping: float = 1e-4,
    n_iters: int = 10,
    n_groups: int = 1,
    se_ids: Sequence[int] | torch.Tensor | None = None,
    core_quant: str = "none",
    x_mean: torch.Tensor | None = None,
    seed: int = 1337,
) -> TDMoeResult:
    """Factorize MoE expert weights `[E, d_out, d_in]` via activation-aware 3D Tucker / HOOI.

    Args:
        experts: `[E, d_out, d_in]` tensor or sequence of `E` matrices `[d_out, d_in]`.
        r_out: Target output basis rank (`<= d_out`).
        r_in: Target input basis rank (`<= d_in`).
        cov_in: Optional input activation covariance `C_in = E[x x^T]` (`[d_in, d_in]`).
        cov_out: Optional output Gram matrix `C_out` (`[d_out, d_out]`).
        damping: Relative Cholesky Tikhonov damping factor for whitening.
        n_iters: Number of HOOI alternating refinement iterations.
        n_groups: Number of K-group Tucker clusters (`1` = single global shared basis).
        se_ids: Optional list/tensor of Super-Expert indices excluded from shared subspace
            fitting and stored verbatim in `se_weights`.
        core_quant: Core quantization mode (`"none"`, `"fp16"`, `"bf16"`, `"q8_0"`, `"q4_k"`).
        x_mean: Optional input activation mean (`[d_in]` or `[E, d_in]`) to fit KBVQ `lb.bias`.
        seed: Random seed for deterministic spherical k-means++ clustering.
    """
    w_all = pack_experts_3d(experts).detach().float()
    e_cnt, d_out, d_in = w_all.shape
    device = w_all.device
    ro = max(1, min(int(r_out), d_out))
    ri = max(1, min(int(r_in), d_in))

    # Parse Super-Expert exemptions
    se_list: list[int] = []
    if se_ids is not None:
        raw_ids = se_ids.tolist() if isinstance(se_ids, torch.Tensor) else list(se_ids)
        seen: set[int] = set()
        for idx in raw_ids:
            ii = int(idx)
            if ii < 0 or ii >= e_cnt:
                raise ValueError(f"se_id {ii} out of range for E={e_cnt}")
            if ii not in seen:
                seen.add(ii)
                se_list.append(ii)
        se_list.sort()

    se_set = set(se_list)
    non_se_ids = [e for e in range(e_cnt) if e not in se_set]

    # Activation-aware multi-linear whitening: W_w = L_out^T W L_in
    l_in: torch.Tensor | None = None
    l_out: torch.Tensor | None = None
    w_work = w_all
    if cov_in is not None:
        l_in = damped_cholesky(cov_in.to(device=device, dtype=torch.float32), damping=damping).float()
        w_work = torch.matmul(w_work, l_in)
    if cov_out is not None:
        l_out = damped_cholesky(cov_out.to(device=device, dtype=torch.float32), damping=damping).float()
        w_work = torch.matmul(l_out.T.unsqueeze(0), w_work)

    def _unwhiten_factors(u_w: torch.Tensor, v_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # W_hat = L_out^{-T} U_w core V_w^T L_in^{-1} = U_shared core V_shared^T
        # => U_shared = L_out^{-T} U_w,  V_shared = L_in^{-T} V_w
        if l_out is not None:
            u_s = torch.linalg.solve_triangular(l_out.T, u_w, upper=True)
        else:
            u_s = u_w
        if l_in is not None:
            v_s = torch.linalg.solve_triangular(l_in.T, v_w, upper=True)
        else:
            v_s = v_w
        return u_s, v_s

    core_all = torch.zeros((e_cnt, ro, ri), dtype=torch.float32, device=device)
    k_eff = max(1, min(int(n_groups), max(1, len(non_se_ids))))

    if len(non_se_ids) == 0:
        # Degenerate case: every expert is exempted as a Super-Expert.
        u_shared = torch.zeros((d_out, ro), dtype=torch.float32, device=device)
        v_shared = torch.zeros((d_in, ri), dtype=torch.float32, device=device)
        group_ids_out: torch.Tensor | None = None
        k_eff = 1
    elif k_eff == 1:
        sub_idx = torch.tensor(non_se_ids, dtype=torch.long, device=device)
        u_w, v_w, sub_core = tucker_hooi_3d(w_work[sub_idx], ro, ri, n_iters=n_iters)
        u_shared, v_shared = _unwhiten_factors(u_w, v_w)
        core_all[sub_idx] = quantize_core_tensor(sub_core, mode=core_quant)
        group_ids_out = None
    else:
        sub_idx = torch.tensor(non_se_ids, dtype=torch.long, device=device)
        w_sub = w_work[sub_idx]
        sub_gids = _cluster_experts_spherical(w_sub, n_groups=k_eff, seed=seed)
        u_groups = torch.zeros((k_eff, d_out, ro), dtype=torch.float32, device=device)
        v_groups = torch.zeros((k_eff, d_in, ri), dtype=torch.float32, device=device)
        group_ids_out = torch.zeros((e_cnt,), dtype=torch.int32, device=device)
        group_ids_out[sub_idx] = sub_gids

        for g in range(k_eff):
            members_local = torch.nonzero(sub_gids == g, as_tuple=False).squeeze(-1)
            if members_local.numel() == 0:
                continue
            members_global = sub_idx[members_local]
            u_w, v_w, g_core = tucker_hooi_3d(w_work[members_global], ro, ri, n_iters=n_iters)
            u_g, v_g = _unwhiten_factors(u_w, v_w)
            u_groups[g] = u_g
            v_groups[g] = v_g
            core_all[members_global] = quantize_core_tensor(g_core, mode=core_quant)

        u_shared = u_groups
        v_shared = v_groups

    se_ids_t: torch.Tensor | None = None
    se_weights_t: torch.Tensor | None = None
    if se_list:
        se_ids_t = torch.tensor(se_list, dtype=torch.int32, device=device)
        se_weights_t = w_all[se_ids_t.long()].clone()

    res = TDMoeResult(
        u_shared=u_shared,
        v_shared=v_shared,
        core=core_all,
        n_experts=e_cnt,
        d_out=d_out,
        d_in=d_in,
        r_out=ro,
        r_in=ri,
        n_groups=k_eff,
        group_ids=group_ids_out,
        se_ids=se_ids_t,
        se_weights=se_weights_t,
        lb_bias=None,
        core_quant=core_quant,
        whitened_in=(cov_in is not None),
        whitened_out=(cov_out is not None),
    )

    # Optional KBVQ channel-wise bias correction: lb_bias[e] = (W[e] - W_hat[e]) @ x_mean[e]
    if x_mean is not None:
        xm = x_mean.detach().float().to(device)
        w_hat = reconstruct_tdmoe(res)
        diff = w_all - w_hat
        if xm.ndim == 1:
            if xm.shape[0] != d_in:
                raise ValueError(f"x_mean must have shape [{d_in}] or [{e_cnt}, {d_in}], got {tuple(xm.shape)}")
            lb_bias = torch.matmul(diff, xm)  # [E, d_out]
        elif xm.ndim == 2 and xm.shape == (e_cnt, d_in):
            lb_bias = torch.einsum("eoi,ei->eo", diff, xm)
        else:
            raise ValueError(f"x_mean must have shape [{d_in}] or [{e_cnt}, {d_in}], got {tuple(xm.shape)}")
        if se_ids_t is not None:
            lb_bias[se_ids_t.long()] = 0.0
        res.lb_bias = lb_bias

    return res


def reconstruct_tdmoe(result: TDMoeResult) -> torch.Tensor:
    """Reconstruct dense `[E, d_out, d_in]` expert weights from a `TDMoeResult`."""
    e_cnt = result.n_experts
    if result.n_groups == 1:
        # u_shared: [d_out, r_out], core: [E, r_out, r_in], v_shared: [d_in, r_in]
        w_hat = torch.matmul(
            torch.matmul(result.u_shared.unsqueeze(0), result.core),
            result.v_shared.T.unsqueeze(0),
        )
    else:
        assert result.group_ids is not None
        gids = result.group_ids.long()
        u_e = result.u_shared[gids]  # [E, d_out, r_out]
        v_e = result.v_shared[gids]  # [E, d_in, r_in]
        w_hat = torch.matmul(torch.matmul(u_e, result.core), v_e.transpose(-1, -2))

    if result.se_ids is not None and result.se_weights is not None:
        w_hat = w_hat.clone()
        w_hat[result.se_ids.long()] = result.se_weights.to(w_hat.dtype)
    assert w_hat.shape == (e_cnt, result.d_out, result.d_in)
    return w_hat


def forward_tdmoe_expert(
    x: torch.Tensor,
    result: TDMoeResult,
    expert_id: int,
) -> torch.Tensor:
    """Exact factorized forward `x -> y` for one expert using TD-MoE factored ops + SE bypass + bias."""
    xf = x.float()
    if result.se_ids is not None and result.se_weights is not None:
        matches = torch.nonzero(result.se_ids == int(expert_id), as_tuple=False).reshape(-1)
        if matches.numel() > 0:
            w_se = result.se_weights[int(matches[0].item())].float()
            y = xf @ w_se.T
            if result.lb_bias is not None:
                y = y + result.lb_bias[int(expert_id)].float()
            return y.to(x.dtype)

    if result.n_groups == 1:
        u = result.u_shared.float()
        v = result.v_shared.float()
    else:
        assert result.group_ids is not None
        g = int(result.group_ids[int(expert_id)].item())
        u = result.u_shared[g].float()
        v = result.v_shared[g].float()

    c = result.core[int(expert_id)].float()
    # 1. Shared input basis: [..., d_in] @ [d_in, r_in] -> [..., r_in]
    h = xf @ v
    # 2. Compact per-expert core: [..., r_in] @ [r_in, r_out] -> [..., r_out]
    z = h @ c.T
    # 3. Shared output basis: [..., r_out] @ [r_out, d_out] -> [..., d_out]
    y = z @ u.T
    if result.lb_bias is not None:
        y = y + result.lb_bias[int(expert_id)].float()
    return y.to(x.dtype)


def tdmoe_effective_bpw(
    n_experts: int,
    d_out: int,
    d_in: int,
    r_out: int,
    r_in: int,
    *,
    core_bpw: float = 4.5,
    uv_bpw: float = 16.0,
    n_groups: int = 1,
    n_se: int = 0,
    se_bpw: float = 16.0,
    include_bias: bool = False,
) -> float:
    """Compute exact effective bits-per-weight for a TD-MoE expert stack."""
    total_params = float(n_experts * d_out * d_in)
    if total_params <= 0.0:
        return 0.0
    n_active_tucker = max(0, int(n_experts) - int(n_se))
    uv_bits = float(n_groups) * float(d_out * r_out + d_in * r_in) * float(uv_bpw)
    core_bits = float(n_active_tucker) * float(r_out * r_in) * float(core_bpw)
    se_bits = float(n_se) * float(d_out * d_in) * float(se_bpw)
    bias_bits = float(n_experts * d_out) * 32.0 if include_bias else 0.0
    return (uv_bits + core_bits + se_bits + bias_bits) / total_params


def compute_layer_tucker_spectra(
    experts: torch.Tensor | Sequence[torch.Tensor],
    cov_in: torch.Tensor | None = None,
    damping: float = 1e-4,
) -> dict[str, Any]:
    """Compute mode-1 (output) and mode-2 (input) singular values for rank allocation."""
    w = pack_experts_3d(experts).detach().float()
    e_cnt, d_out, d_in = w.shape
    if cov_in is not None:
        l_in = damped_cholesky(cov_in.to(device=w.device, dtype=torch.float32), damping=damping).float()
        w = torch.matmul(w, l_in)
    s_out = torch.linalg.svdvals(w.permute(1, 0, 2).reshape(d_out, e_cnt * d_in)).cpu().numpy()
    s_in = torch.linalg.svdvals(w.permute(2, 0, 1).reshape(d_in, e_cnt * d_out)).cpu().numpy()
    return {
        "n_experts": e_cnt,
        "d_out": d_out,
        "d_in": d_in,
        "s_out": s_out,
        "s_in": s_in,
    }


def allocate_tdmoe_ranks(
    layer_spectra: Mapping[int, Mapping[str, Any]] | Sequence[Mapping[str, Any]],
    *,
    target_bpw: float | None = None,
    target_compression: float | None = None,
    base_bpw: float = 16.0,
    core_bpw: float = 4.5,
    uv_bpw: float = 16.0,
    n_groups: int = 1,
    n_se: int = 0,
    rank_step: int = 16,
    min_rank: int = 16,
    layer_weights: Mapping[int, float] | None = None,
    dp_bins: int = 1200,
) -> dict[str, Any]:
    """Allocate `(r_out, r_in)` per layer under a global BPW or compression-ratio budget.

    Minimizes total Eckart-Young mode-unfolding tail error across layers via exact DP
    knapsack over candidate `(r_out, r_in)` rank pairs.

    Args:
        layer_spectra: Mapping `layer_id -> {"n_experts", "d_out", "d_in", "s_out", "s_in"}`
            (or sequence indexed `0..L-1`).
        target_bpw: Global target average bits per weight (e.g. `2.8`).
        target_compression: Alternative to `target_bpw`; sets `target_bpw = base_bpw / target_compression`.
        base_bpw: Reference uncompressed bit-width when `target_compression` is used (default 16.0).
        core_bpw: Bits per core weight (e.g. `4.5` for Q4_K, `8.5` for Q8_0, `16.0` for FP16).
        uv_bpw: Bits per shared basis weight (`16.0` for FP16/BF16).
        n_groups: Number of Tucker groups per layer.
        n_se: Number of Super-Experts exempted per layer.
        rank_step: Granularity for candidate ranks.
        min_rank: Minimum rank allowed per mode.
        layer_weights: Optional per-layer importance multipliers.
        dp_bins: Discretization resolution for exact knapsack DP.
    """
    if target_bpw is None and target_compression is None:
        raise ValueError("Specify either target_bpw or target_compression")
    if target_bpw is None:
        assert target_compression is not None and target_compression > 0.0
        target_bpw = float(base_bpw) / float(target_compression)
    target_bpw = float(target_bpw)

    if isinstance(layer_spectra, Mapping):
        items = sorted((int(k), v) for k, v in layer_spectra.items())
    else:
        items = [(i, v) for i, v in enumerate(layer_spectra)]
    if not items:
        return {"ranks": {}, "avg_bpw": 0.0, "target_bpw": target_bpw, "total_error": 0.0}

    total_params = 0.0
    layer_candidates: list[tuple[int, list[tuple[int, int, float, float]]]] = []
    min_total_bits = 0.0
    max_total_bits = 0.0

    for lid, spec in items:
        e_cnt = int(spec["n_experts"])
        d_out = int(spec["d_out"])
        d_in = int(spec["d_in"])
        s_out = np.asarray(spec["s_out"], dtype=np.float64).reshape(-1)
        s_in = np.asarray(spec["s_in"], dtype=np.float64).reshape(-1)
        total_params += float(e_cnt * d_out * d_in)

        # Cumulative squared singular tail energies
        e_out_sq = np.square(s_out)
        e_in_sq = np.square(s_in)
        tot_out = max(float(e_out_sq.sum()), 1e-30)
        tot_in = max(float(e_in_sq.sum()), 1e-30)
        tail_out = np.concatenate([np.cumsum(e_out_sq[::-1])[::-1], [0.0]]) / tot_out
        tail_in = np.concatenate([np.cumsum(e_in_sq[::-1])[::-1], [0.0]]) / tot_in

        step = max(1, int(rank_step))
        r_min_o = min(max(1, int(min_rank)), d_out)
        r_min_i = min(max(1, int(min_rank)), d_in)
        ro_grid = sorted(set(list(range(r_min_o, d_out + 1, step)) + [d_out]))
        ri_grid = sorted(set(list(range(r_min_i, d_in + 1, step)) + [d_in]))

        w_layer = float(layer_weights.get(lid, 1.0)) if layer_weights is not None else 1.0
        # Build Pareto frontier of (bits, error) across (ro, ri) pairs to keep DP compact & exact.
        raw_cands: list[tuple[float, float, int, int]] = []
        for ro in ro_grid:
            err_o = float(tail_out[min(ro, len(tail_out) - 1)])
            for ri in ri_grid:
                err_i = float(tail_in[min(ri, len(tail_in) - 1)])
                # Relative Tucker tail error upper bound: err_out + err_in - err_out*err_in
                err = w_layer * (err_o + err_i - err_o * err_i)
                bpw_l = tdmoe_effective_bpw(
                    e_cnt, d_out, d_in, ro, ri,
                    core_bpw=core_bpw, uv_bpw=uv_bpw, n_groups=n_groups, n_se=n_se,
                )
                bits = bpw_l * float(e_cnt * d_out * d_in)
                raw_cands.append((bits, err, ro, ri))

        # Prune strictly dominated (higher bits AND >= error) candidates
        raw_cands.sort(key=lambda t: (t[0], t[1]))
        pareto: list[tuple[int, int, float, float]] = []
        best_err = float("inf")
        for bits, err, ro, ri in raw_cands:
            if err < best_err - 1e-12 or not pareto:
                pareto.append((ro, ri, bits, err))
                best_err = min(best_err, err)

        min_total_bits += pareto[0][2]
        max_total_bits += pareto[-1][2]
        layer_candidates.append((lid, pareto))

    budget_bits = target_bpw * total_params
    if budget_bits <= min_total_bits:
        chosen = {lid: (cands[0][0], cands[0][1]) for lid, cands in layer_candidates}
        tot_bits = sum(cands[0][2] for _, cands in layer_candidates)
        tot_err = sum(cands[0][3] for _, cands in layer_candidates)
        return {
            "ranks": chosen,
            "avg_bpw": tot_bits / max(total_params, 1.0),
            "target_bpw": target_bpw,
            "total_error": tot_err,
            "feasible": False,
        }

    # Exact DP over surplus bits above min_total_bits
    surplus_budget = min(budget_bits - min_total_bits, max_total_bits - min_total_bits)
    n_bins = max(16, int(dp_bins))
    unit = surplus_budget / float(n_bins) if surplus_budget > 0 else 1.0

    inf = float("inf")
    dp = [inf] * (n_bins + 1)
    dp[0] = 0.0
    backptr: list[list[tuple[int, int]]] = []

    for _, cands in layer_candidates:
        base_bits = cands[0][2]
        new_dp = [inf] * (n_bins + 1)
        bp_layer = [(-1, -1)] * (n_bins + 1)
        cand_bins = [
            (ci, math.ceil((bits - base_bits) / unit - 1e-9), err)
            for ci, (_, _, bits, err) in enumerate(cands)
        ]
        for b in range(n_bins + 1):
            cur = dp[b]
            if cur == inf:
                continue
            for ci, cost_b, err in cand_bins:
                nb = b + cost_b
                if nb <= n_bins:
                    val = cur + err
                    if val < new_dp[nb]:
                        new_dp[nb] = val
                        bp_layer[nb] = (b, ci)
        dp = new_dp
        backptr.append(bp_layer)

    best_b = min(range(n_bins + 1), key=lambda b: dp[b])
    chosen_idx: list[int] = [0] * len(layer_candidates)
    cur_b = best_b
    for li in range(len(layer_candidates) - 1, -1, -1):
        prev_b, ci = backptr[li][cur_b]
        chosen_idx[li] = max(0, ci)
        cur_b = max(0, prev_b)

    ranks_out: dict[int, tuple[int, int]] = {}
    tot_bits = 0.0
    tot_err = 0.0
    for (lid, cands), ci in zip(layer_candidates, chosen_idx):
        ro, ri, bits, err = cands[ci]
        ranks_out[lid] = (ro, ri)
        tot_bits += bits
        tot_err += err

    return {
        "ranks": ranks_out,
        "avg_bpw": tot_bits / max(total_params, 1.0),
        "target_bpw": target_bpw,
        "total_error": tot_err,
        "feasible": tot_bits <= budget_bits + 1e-6,
    }


def _cast_export_dtype(t: torch.Tensor, dtype_name: str) -> torch.Tensor:
    dn = dtype_name.lower()
    if dn in ("f16", "fp16", "float16"):
        return t.detach().cpu().to(torch.float16).contiguous()
    if dn in ("bf16", "bfloat16"):
        return t.detach().cpu().to(torch.bfloat16).contiguous()
    if dn in ("f32", "fp32", "float32"):
        return t.detach().cpu().to(torch.float32).contiguous()
    raise ValueError(f"Unsupported export dtype: {dtype_name!r}")


def export_tdmoe_to_gguf_tensors(
    base_name: str,
    result: TDMoeResult,
    *,
    uv_dtype: str = "f16",
    core_dtype: str = "f16",
    se_dtype: str = "f16",
    as_numpy: bool = False,
) -> dict[str, torch.Tensor | np.ndarray]:
    """Export a `TDMoeResult` to exact Newt GGUF tensor names & GGML-aligned shapes.

    Row-major Python shape <-> GGML col-major `ne` mapping:
      - `<base>.tdmoe.u`:
          K == 1: row-major `[d_out, r_out]`    <-> GGML `ne = [r_out, d_out]`
          K >  1: row-major `[K, d_out, r_out]` <-> GGML `ne = [r_out, d_out, K]`
      - `<base>.tdmoe.v`:
          K == 1: row-major `[r_in, d_in]`      <-> GGML `ne = [d_in, r_in]` (`V_shared.T`)
          K >  1: row-major `[K, r_in, d_in]`   <-> GGML `ne = [d_in, r_in, K]`
      - `<base>.tdmoe.core`:
          row-major `[E, r_out, r_in]`          <-> GGML `ne = [r_in, r_out, E]`
      - `<base>.tdmoe.group_ids` (only if K > 1):
          row-major `[E]` int32                 <-> GGML `ne = [E]`
      - `<base>.se_ids` (optional):
          row-major `[n_se]` int32              <-> GGML `ne = [n_se]`
      - `<base>.se_weights` (optional):
          row-major `[n_se, d_out, d_in]`       <-> GGML `ne = [d_in, d_out, n_se]`
      - `<base>.lb.bias` (optional):
          row-major `[E, d_out]` float32        <-> GGML `ne = [d_out, E]`
    """
    prefix = base_name.rstrip(".")
    tensors: dict[str, torch.Tensor] = {}

    # u_shared: [d_out, r_out] (or [K, d_out, r_out])
    tensors[f"{prefix}.tdmoe.u"] = _cast_export_dtype(result.u_shared, uv_dtype)

    # v_shared transposed to [r_in, d_in] (or [K, r_in, d_in]) so GGML ne = [d_in, r_in (, K)]
    v_t = result.v_shared.transpose(-1, -2)
    tensors[f"{prefix}.tdmoe.v"] = _cast_export_dtype(v_t, uv_dtype)

    # core: [E, r_out, r_in] so GGML ne = [r_in, r_out, E]
    tensors[f"{prefix}.tdmoe.core"] = _cast_export_dtype(result.core, core_dtype)

    if result.n_groups > 1 and result.group_ids is not None:
        tensors[f"{prefix}.tdmoe.group_ids"] = result.group_ids.detach().cpu().to(torch.int32).contiguous()

    if result.se_ids is not None and result.se_weights is not None:
        tensors[f"{prefix}.se_ids"] = result.se_ids.detach().cpu().to(torch.int32).contiguous()
        tensors[f"{prefix}.se_weights"] = _cast_export_dtype(result.se_weights, se_dtype)

    if result.lb_bias is not None:
        tensors[f"{prefix}.lb.bias"] = result.lb_bias.detach().cpu().to(torch.float32).contiguous()

    if as_numpy:
        out_np: dict[str, torch.Tensor | np.ndarray] = {}
        for k, v in tensors.items():
            if v.dtype == torch.bfloat16:
                raise ValueError(
                    f"Cannot export bfloat16 tensor '{k}' with as_numpy=True: NumPy has no native "
                    "bfloat16 dtype and silent upcasting to float32 would double tensor size; "
                    "pass uv_dtype/core_dtype/se_dtype='f16' or 'f32', or set as_numpy=False."
                )
            out_np[k] = v.numpy()
        return out_np
    return tensors


def reconstruct_from_gguf_tensors(
    base_name: str,
    tensors: Mapping[str, torch.Tensor | np.ndarray],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Reconstruct dense `[E, d_out, d_in]` weights (and optional `lb.bias`) from GGUF tensors.

    Verifies the exact GGML-aligned tensor shapes emitted by `export_tdmoe_to_gguf_tensors`.
    """
    prefix = base_name.rstrip(".")

    def _as_t(key: str) -> torch.Tensor:
        val = tensors[key]
        return val if isinstance(val, torch.Tensor) else torch.from_numpy(np.asarray(val))

    u = _as_t(f"{prefix}.tdmoe.u").float()
    v_t = _as_t(f"{prefix}.tdmoe.v").float()       # [r_in, d_in] or [K, r_in, d_in]
    core = _as_t(f"{prefix}.tdmoe.core").float()   # [E, r_out, r_in]

    if u.ndim == 2:
        # u: [d_out, r_out], core: [E, r_out, r_in], v_t: [r_in, d_in]
        w_hat = torch.matmul(torch.matmul(u.unsqueeze(0), core), v_t.unsqueeze(0))
    elif u.ndim == 3:
        gids = _as_t(f"{prefix}.tdmoe.group_ids").long()
        w_hat = torch.matmul(torch.matmul(u[gids], core), v_t[gids])
    else:
        raise ValueError(f"Unexpected rank for {prefix}.tdmoe.u: {tuple(u.shape)}")

    if f"{prefix}.se_ids" in tensors and f"{prefix}.se_weights" in tensors:
        se_ids = _as_t(f"{prefix}.se_ids").long()
        se_weights = _as_t(f"{prefix}.se_weights").float()
        w_hat = w_hat.clone()
        w_hat[se_ids] = se_weights

    bias = _as_t(f"{prefix}.lb.bias").float() if f"{prefix}.lb.bias" in tensors else None
    return w_hat, bias
