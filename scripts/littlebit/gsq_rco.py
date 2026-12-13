#!/usr/bin/env python3
"""GSQ (Gumbel-Softmax Quantization, arXiv:2604.18556) and RCO (Riemannian Constrained Optimization
on exact budget manifolds, arXiv:2605.00649) for Llama LittleBit & scalar QAT pipelines.

Provides:
  1. GSQ Binary Relaxation (`GsqBinarySign` + `gsq_anneal_schedule`):
       - Exact 2-class Gumbel-Softmax logistic noise `L = log(U / (1 - U)) = G1 - G2`
         scaled by `noise_scale` (cosine-decayed to 0 at `noise_cutoff_frac`), paired with
         log-ramped SmoothSign sharpness `k(t): k_start -> k_end`.
  2. GSQ Multi-Level Scalar Group Quantization (`gsq_scalar_quantize`):
       - Differentiable Gumbel-Softmax discrete grid assignment + jointly learned per-group
         scales over symmetric `b`-bit scalar grids (optionally weighted by calibration Hessian `X^T X`).
  3. RCO Exact-Budget Manifold Solver (`solve_rco_allocation`, `solve_rco_bpw_schedule`,
     `solve_rco_expert_mask`):
       - Riemannian Adam in the tangent space orthogonal to the budget gradient `v_cost`,
         retracted back onto the exact manifold `sum_i E[c_i] == budget` via bisection at every step,
         followed by greedy overshoot repair on argmax discretization.
       - Supports BOTH per-layer mixed-BPW rank schedules (`--bpw-schedule`) AND MoE expert pruning
         masks (`--rco-mask`, both uniform-per-layer for uniform-E GGUF tensors and global).
  4. RCO Schedule / Mask I/O & Router Slicing (`save_bpw_schedule`, `load_bpw_schedule`,
     `save_rco_mask`, `load_rco_keep_indices`, `slice_router_gate`).

CLI usage:
  python3 scripts/littlebit/gsq_rco.py solve-bpw --sensitivities sens.json --tiers 1.5,2.0,2.5,3.0 --budget 2.0 --out bpw_schedule.json
  python3 scripts/littlebit/gsq_rco.py solve-experts --importance imp.pt --keep-per-layer 160 --out rco_mask.pt
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. GSQ Binary Gumbel-Softmax / Temperature-Annealed SmoothSign
# ---------------------------------------------------------------------------

def gsq_anneal_schedule(
    step: int,
    total_steps: int,
    k_start: float = 8.0,
    k_end: float = 48.0,
    noise_start: float = 0.012,
    noise_cutoff_frac: float = 0.70,
) -> tuple[float, float]:
    """Return `(smooth_k, noise_scale)` for 1-based `step` in `[1, total_steps]`.

    Log-ramps `smooth_k` from soft (`k_start`) to crisp near-binary (`k_end`) while cosine-decaying
    Gumbel/logistic exploration noise smoothly to `0.0` before the final polish phase.
    """
    if k_start <= 0.0 or k_end <= 0.0:
        raise ValueError(f"k_start ({k_start}) and k_end ({k_end}) must be > 0")
    prog = max(0.0, min(1.0, (step - 1) / max(1, total_steps - 1)))
    smooth_k = k_start * ((k_end / k_start) ** prog)
    if prog >= noise_cutoff_frac or noise_start <= 0.0:
        noise = 0.0
    else:
        p_n = prog / max(1e-6, noise_cutoff_frac)
        noise = noise_start * 0.5 * (1.0 + math.cos(math.pi * p_n))
    return float(smooth_k), float(noise)


class GsqBinarySign(torch.autograd.Function):
    """Binary Gumbel-Softmax / SmoothSign straight-through estimator.

    For 2-class `{-1, +1}`, the difference of two i.i.d. Gumbel(0, 1) variables is a standard
    Logistic(0, 1) variable `L = log(U / (1 - U))`. Adding `noise_scale * L` in the forward pass
    implements Gumbel-Softmax sign exploration while the backward pass uses the temperature-annealed
    `d/dx tanh(k * x_noisy) = k * (1 - tanh(k * x_noisy)^2)` (or clipped STE `|x_noisy| <= 1` when `k == 0`).
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, k: float = 100.0, noise_scale: float = 0.0) -> torch.Tensor:
        xf = x.float()
        if noise_scale > 0.0:
            u = torch.empty_like(xf).uniform_(1e-6, 1.0 - 1e-6)
            logistic = torch.log(u) - torch.log1p(-u)
            x_eff = xf + noise_scale * logistic
        else:
            x_eff = xf
        ctx.save_for_backward(x_eff)
        ctx.k = float(k)
        ctx.in_dtype = x.dtype
        out = torch.where(x_eff >= 0.0, torch.ones_like(x_eff), -torch.ones_like(x_eff))
        return out if x.dtype in (torch.float32, torch.float64) else out.float()

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (x_eff,) = ctx.saved_tensors
        if ctx.k == 0.0:
            dx = grad.float() * (x_eff.abs() <= 1.0).float()
        else:
            t = torch.tanh(ctx.k * x_eff)
            dx = grad.float() * (ctx.k * (1.0 - t * t))
        return dx.to(ctx.in_dtype), None, None


# ---------------------------------------------------------------------------
# 2. GSQ Multi-Level Scalar Group Quantization (arXiv:2604.18556)
# ---------------------------------------------------------------------------

def gsq_scalar_quantize(
    w: torch.Tensor,
    bits: int = 2,
    group_size: int = 128,
    steps: int = 200,
    lr_logits: float = 0.15,
    lr_scale: float = 1e-2,
    tau_start: float = 1.0,
    tau_end: float = 0.05,
    x_cal: torch.Tensor | None = None,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable Gumbel-Softmax scalar group quantization (arXiv:2604.18556).

    Jointly optimizes per-coordinate discrete grid assignments (via Gumbel-Softmax relaxation
    with temperature annealing `tau_start -> tau_end`) and per-group scales over a symmetric
    scalar grid `{-qmax, ..., +qmax}` (compatible with GGUF scalar quantizers).

    Args:
      w: `[d_out, d_in]` weight matrix.
      bits: scalar bit-width (e.g. 2, 3, 4).
      group_size: group size along `d_in` (must divide `d_in`).
      x_cal: optional `[N, d_in]` calibration activations; if given, minimizes `|| (W - W_q) X^T ||_F^2`,
             otherwise minimizes weight Frobenius error `|| W - W_q ||_F^2`.

    Returns:
      `(w_q [d_out, d_in], q_codes [d_out, n_groups, group_size] int8, scales [d_out, n_groups, 1])`.
    """
    if bits < 1 or bits > 8:
        raise ValueError(f"bits={bits} must be in 1..8")
    dev = w.device
    d_out, d_in = w.shape
    if d_in % group_size != 0:
        raise ValueError(f"d_in={d_in} must be divisible by group_size={group_size}")
    n_groups = d_in // group_size
    n_levels = 1 << bits
    half = (n_levels - 1) / 2.0
    grid = torch.linspace(-half, half, n_levels, device=dev, dtype=torch.float32)

    wf = w.detach().float()
    wg = wf.view(d_out, n_groups, group_size)
    init_scale = (wg.abs().amax(dim=-1, keepdim=True) / max(half, 1.0)).clamp_min(1e-6)
    scales = nn.Parameter(init_scale.clone())

    normed = wg / init_scale
    dists = (normed.unsqueeze(-1) - grid.view(1, 1, 1, n_levels)).pow(2)
    logits = nn.Parameter((-4.0 * dists).clone())

    if x_cal is not None:
        xf = x_cal.detach().to(dev, torch.float32)
        h_mat = (xf.t() @ xf) / max(1, xf.shape[0])
    else:
        h_mat = None

    opt = torch.optim.Adam([
        {"params": [logits], "lr": lr_logits},
        {"params": [scales], "lr": lr_scale},
    ])
    gen = torch.Generator(device=dev).manual_seed(seed)

    for s in range(1, steps + 1):
        prog = (s - 1) / max(1, steps - 1)
        tau = tau_start * ((tau_end / tau_start) ** prog)
        opt.zero_grad(set_to_none=True)

        if prog < 0.80:
            u = torch.empty_like(logits).uniform_(1e-6, 1.0 - 1e-6, generator=gen)
            gumbel = -torch.log(-torch.log(u))
            y_soft = F.softmax((logits + gumbel) / tau, dim=-1)
        else:
            y_soft = F.softmax(logits / tau, dim=-1)

        idx_hard = y_soft.argmax(dim=-1, keepdim=True)
        y_hard = torch.zeros_like(y_soft).scatter_(-1, idx_hard, 1.0)
        y_st = y_hard - y_soft.detach() + y_soft

        w_q = ((y_st * grid.view(1, 1, 1, n_levels)).sum(dim=-1) * scales.abs()).view(d_out, d_in)
        diff = w_q - wf
        if h_mat is not None:
            loss = (diff @ h_mat * diff).sum() / max(1, d_out)
        else:
            loss = diff.pow(2).mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        q_idx = logits.argmax(dim=-1)
        sc_final = scales.detach().abs()
        w_q_final = (grid[q_idx] * sc_final).view(d_out, d_in)
    return w_q_final.to(w.dtype), q_idx.to(torch.int8), sc_final


# ---------------------------------------------------------------------------
# 3. RCO (Riemannian Constrained Optimization on the Exact Budget Manifold)
# ---------------------------------------------------------------------------

def _retract_exact_budget(
    logits: torch.Tensor,
    costs: torch.Tensor,
    budget: float,
    tau: float = 1.0,
    bisect_iters: int = 60,
) -> torch.Tensor:
    """Retract `logits [M, K]` along `-lam * costs` so `sum_i E_{softmax((logits - lam*c)/tau)}[c_i] == budget`."""
    c_min = float(costs.min(dim=-1).values.sum().item())
    c_max = float(costs.max(dim=-1).values.sum().item())
    target = max(c_min + 1e-9, min(c_max - 1e-9, float(budget)))

    def expected_cost(lam: float) -> float:
        p = F.softmax((logits - lam * costs) / tau, dim=-1)
        return float((p * costs).sum().item())

    # expected_cost(lam) is strictly decreasing in lam (derivative = -sum_i Var_p(c_i) / tau <= 0)
    lo, hi = -1.0, 1.0
    while expected_cost(lo) < target and lo > -1e9:
        lo *= 2.0
    while expected_cost(hi) > target and hi < 1e9:
        hi *= 2.0

    for _ in range(bisect_iters):
        mid = 0.5 * (lo + hi)
        if expected_cost(mid) > target:
            lo = mid
        else:
            hi = mid
    lam_star = 0.5 * (lo + hi)
    return logits - lam_star * costs


def solve_rco_allocation(
    costs: torch.Tensor,
    losses: torch.Tensor,
    budget: float,
    steps: int = 250,
    lr: float = 0.25,
    tau_start: float = 1.0,
    tau_end: float = 0.05,
) -> tuple[torch.Tensor, dict]:
    """Solve discrete budget-constrained allocation via Riemannian Constrained Optimization (RCO).

    Given `M` items (e.g. decoder layers or MoE experts), each with `K` discrete choices having
    cost `costs[i, k]` (bytes / bpw / kept flag) and error/sensitivity `losses[i, k]`, minimizes
    `sum_i E_{p_i}[losses[i, :]]` subject to the EXACT budget manifold `sum_i E_{p_i}[costs[i, :]] = budget`
    using tangent-space gradient projection + bisection retraction at every step.

    Returns:
      `(choice_idx [M] int64, info dict)` where `sum_i costs[i, choice_idx[i]] <= budget + eps`.
    """
    costs = costs.detach().float()
    losses = losses.detach().float()
    M, K = costs.shape
    c_min = float(costs.min(dim=-1).values.sum().item())
    c_max = float(costs.max(dim=-1).values.sum().item())
    if budget < c_min - 1e-6:
        raise ValueError(f"Infeasible budget {budget:.4f} < minimum possible cost {c_min:.4f}")
    if budget >= c_max - 1e-6:
        best = losses.argmin(dim=-1)
        ach = float(costs[torch.arange(M), best].sum().item())
        return best, {
            "budget": float(budget),
            "achieved_cost": ach,
            "expected_manifold_cost": ach,
            "total_loss": float(losses[torch.arange(M), best].sum().item()),
        }

    c_scale = float(costs.abs().mean().clamp_min(1e-8).item())
    l_scale = float(losses.abs().mean().clamp_min(1e-8).item())
    c_n = costs / c_scale
    l_n = losses / l_scale
    b_n = float(budget) / c_scale

    logits = _retract_exact_budget(torch.zeros((M, K), dtype=torch.float32), c_n, b_n, tau=tau_start)
    m_buf = torch.zeros_like(logits)
    v_buf = torch.zeros_like(logits)
    b1, b2, eps = 0.9, 0.999, 1e-8

    for step in range(1, steps + 1):
        prog = (step - 1) / max(1, steps - 1)
        tau = tau_start * ((tau_end / tau_start) ** prog)

        p = F.softmax(logits / tau, dim=-1)
        e_l = (p * l_n).sum(dim=-1, keepdim=True)
        e_c = (p * c_n).sum(dim=-1, keepdim=True)
        g_obj = p * (l_n - e_l) / tau
        v_cost = p * (c_n - e_c) / tau

        v_norm_sq = (v_cost * v_cost).sum().clamp_min(1e-12)
        g_tan = g_obj - ((g_obj * v_cost).sum() / v_norm_sq) * v_cost

        m_buf.mul_(b1).add_(g_tan, alpha=1.0 - b1)
        v_buf.mul_(b2).addcmul_(g_tan, g_tan, value=1.0 - b2)
        m_hat = m_buf / (1.0 - b1 ** step)
        v_hat = v_buf / (1.0 - b2 ** step)
        step_dir = m_hat / (v_hat.sqrt() + eps)
        step_tan = step_dir - ((step_dir * v_cost).sum() / v_norm_sq) * v_cost
        logits = logits - lr * step_tan
        logits = _retract_exact_budget(logits, c_n, b_n, tau=tau)

    p_final = F.softmax(logits / tau_end, dim=-1)
    choice = p_final.argmax(dim=-1)
    cur_cost = float(costs[torch.arange(M), choice].sum().item())
    while cur_cost > budget + 1e-6:
        best_gain = float("inf")
        best_move = None
        for i in range(M):
            ci = int(choice[i].item())
            c_cur = float(costs[i, ci].item())
            l_cur = float(losses[i, ci].item())
            for k in range(K):
                dc = c_cur - float(costs[i, k].item())
                if dc > 1e-9:
                    dl = float(losses[i, k].item()) - l_cur
                    ratio = dl / dc
                    if ratio < best_gain:
                        best_gain = ratio
                        best_move = (i, k, dc)
        if best_move is None:
            break
        i_m, k_m, dc_m = best_move
        choice[i_m] = k_m
        cur_cost -= dc_m

    final_loss = float(losses[torch.arange(M), choice].sum().item())
    return choice, {
        "budget": float(budget),
        "achieved_cost": float(cur_cost),
        "expected_manifold_cost": float((p_final * costs).sum().item()),
        "total_loss": final_loss,
    }


def solve_rco_bpw_schedule(
    layer_sensitivities: torch.Tensor,
    bpw_tiers: list[float],
    avg_bpw_budget: float,
    steps: int = 250,
    layer_indices: list[int] | None = None,
) -> tuple[dict[int, float], dict]:
    """Allocate per-layer mixed LittleBit BPW tiers under an exact average-BPW budget.

    Args:
      layer_sensitivities: `[n_layers, len(bpw_tiers)]` measured error/NLL delta per layer & BPW tier.
      bpw_tiers: candidate BPW options (e.g. `[1.5, 2.0, 2.5, 3.0]`).
      avg_bpw_budget: target average BPW across all layers (exact budget = `avg_bpw_budget * n_layers`).
      layer_indices: optional explicit layer ids (defaults to `range(n_layers)`).
    """
    n_layers = int(layer_sensitivities.shape[0])
    lids = list(range(n_layers)) if layer_indices is None else list(layer_indices)
    if len(lids) != n_layers:
        raise ValueError(f"layer_indices len {len(lids)} != n_layers {n_layers}")
    costs = torch.tensor(bpw_tiers, dtype=torch.float32).unsqueeze(0).expand(n_layers, -1)
    choice, info = solve_rco_allocation(costs, layer_sensitivities, budget=avg_bpw_budget * n_layers, steps=steps)
    schedule = {int(lids[i]): float(bpw_tiers[int(choice[i].item())]) for i in range(n_layers)}
    info["avg_bpw"] = sum(schedule.values()) / max(1, n_layers)
    return schedule, info


def solve_rco_expert_mask(
    expert_importance: torch.Tensor,
    keep_per_layer: int | None = None,
    total_keep: int | None = None,
    steps: int = 250,
) -> tuple[torch.Tensor, dict]:
    """Generate an RCO bool prune mask `[n_layers, n_experts]` (`True=PRUNED, False=KEPT`).

    - If `keep_per_layer` is set: enforces uniform kept expert count per layer (compatible with
      uniform-E GGUF tensors, e.g. 256 -> 160 experts/layer).
    - Otherwise uses `total_keep` globally across all `n_layers * n_experts` via RCO manifold solver.
    """
    imp = expert_importance.detach().float()
    n_layers, n_experts = imp.shape
    if keep_per_layer is not None:
        if not 1 <= keep_per_layer <= n_experts:
            raise ValueError(f"keep_per_layer={keep_per_layer} out of range 1..{n_experts}")
        mask = torch.ones((n_layers, n_experts), dtype=torch.bool)
        for l in range(n_layers):
            c = torch.tensor([[0.0, 1.0]], dtype=torch.float32).expand(n_experts, 2)
            ls = torch.stack([imp[l], torch.zeros_like(imp[l])], dim=-1)
            choice, _ = solve_rco_allocation(c, ls, budget=float(keep_per_layer), steps=steps)
            kept = choice == 1
            n_cur = int(kept.sum().item())
            if n_cur < keep_per_layer:
                pruned_idx = (~kept).nonzero(as_tuple=False).squeeze(-1)
                add = pruned_idx[imp[l, pruned_idx].argsort(descending=True)[: keep_per_layer - n_cur]]
                kept[add] = True
            elif n_cur > keep_per_layer:
                kept_idx = kept.nonzero(as_tuple=False).squeeze(-1)
                drop = kept_idx[imp[l, kept_idx].argsort()[: n_cur - keep_per_layer]]
                kept[drop] = False
            mask[l] = ~kept
        return mask, {"mode": "uniform_per_layer", "keep_per_layer": int(keep_per_layer), "total_kept": int(n_layers * keep_per_layer)}

    if total_keep is None:
        raise ValueError("Provide either keep_per_layer or total_keep")
    flat_imp = imp.reshape(-1)
    M = flat_imp.numel()
    c = torch.tensor([[0.0, 1.0]], dtype=torch.float32).expand(M, 2)
    ls = torch.stack([flat_imp, torch.zeros_like(flat_imp)], dim=-1)
    choice, info = solve_rco_allocation(c, ls, budget=float(total_keep), steps=steps)
    mask = (choice == 0).view(n_layers, n_experts)
    info["mode"] = "global"
    info["total_kept"] = int((~mask).sum().item())
    return mask, info


def project_gradient_per_layer(g_obj: torch.Tensor, v_cost: torch.Tensor) -> torch.Tensor:
    """Block-separable per-layer Riemannian tangent projection for `[L, E, K]` tensors."""
    v_norm_sq = (v_cost * v_cost).sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
    dot = (g_obj * v_cost).sum(dim=(-2, -1), keepdim=True)
    return g_obj - (dot / v_norm_sq) * v_cost


def retraction_per_layer(
    logits: torch.Tensor,
    costs: torch.Tensor,
    budgets: torch.Tensor,
    tau: float = 1.0,
    bisect_iters: int = 60,
) -> torch.Tensor:
    """Block-separable per-layer exact-budget manifold retraction for `[L, E, K]` tensors."""
    L = logits.shape[0]
    out = []
    for l in range(L):
        out.append(_retract_exact_budget(logits[l], costs[l], float(budgets[l].item()), tau=tau, bisect_iters=bisect_iters))
    return torch.stack(out, dim=0)


def solve_rco_per_expert_bpw(
    expert_sensitivities: torch.Tensor,
    bpw_tiers: list[float],
    avg_bpw_budget: float,
    *,
    expert_freq: torch.Tensor | None = None,
    freq_exponent: float = 1.0,
    per_layer_budget: bool = False,
    steps: int = 250,
    lr: float = 0.25,
    tau_start: float = 1.0,
    tau_end: float = 0.05,
    layer_indices: list[int] | None = None,
) -> tuple[dict[int, list[float]], dict]:
    """Expert-frequency-weighted per-expert RCO BPW allocation (global or block-separable per-layer).

    Allocates higher BPW tiers (e.g. 1.5-2.0 bpw) to hot/sensitive experts and drops cold/resilient
    experts to lower BPW tiers (e.g. 0.0-0.5 bpw) while honoring the exact average-BPW budget.

    Args:
      expert_sensitivities: `[n_layers, n_experts, n_tiers]` (or `[n_experts, n_tiers]`).
      bpw_tiers: candidate BPW levels (may include `0.0` for pruning cold experts).
      avg_bpw_budget: target average BPW per expert.
      expert_freq: optional `[n_layers, n_experts]` empirical router token counts / frequencies.
      freq_exponent: exponent applied to normalized frequency weights (default 1.0).
      per_layer_budget: if True, enforces exact `avg_bpw_budget` independently on every layer via
                        `project_gradient_per_layer` + `retraction_per_layer`.
    """
    sens = expert_sensitivities.detach().float()
    if sens.ndim == 2:
        sens = sens.unsqueeze(0)
    if sens.ndim != 3:
        raise ValueError(f"Expected 2D or 3D expert_sensitivities, got shape {tuple(sens.shape)}")
    L, E, K = sens.shape
    if len(bpw_tiers) != K:
        raise ValueError(f"len(bpw_tiers)={len(bpw_tiers)} != sensitivities last dim {K}")
    lids = list(range(L)) if layer_indices is None else list(layer_indices)
    if len(lids) != L:
        raise ValueError(f"len(layer_indices)={len(lids)} != n_layers={L}")

    weighted = sens.clone()
    if expert_freq is not None:
        freq = expert_freq.detach().float()
        if freq.ndim == 1:
            freq = freq.unsqueeze(0).expand(L, -1)
        if freq.shape != (L, E):
            raise ValueError(f"expert_freq shape {tuple(freq.shape)} != {(L, E)}")
        w_f = freq.clamp_min(1e-8) ** float(freq_exponent)
        if per_layer_budget:
            w_f = w_f / w_f.mean(dim=-1, keepdim=True).clamp_min(1e-8)
        else:
            w_f = w_f / w_f.mean().clamp_min(1e-8)
        weighted = weighted * w_f.unsqueeze(-1)

    tier_t = torch.tensor(bpw_tiers, dtype=torch.float32)
    costs_3d = tier_t.view(1, 1, K).expand(L, E, K).clone()

    if per_layer_budget:
        layer_budget = float(avg_bpw_budget) * E
        budgets = torch.full((L,), layer_budget, dtype=torch.float32)
        c_scale = float(costs_3d.abs().mean().clamp_min(1e-8).item())
        l_scale = float(weighted.abs().mean().clamp_min(1e-8).item())
        c_n = costs_3d / c_scale
        l_n = weighted / l_scale
        b_n = budgets / c_scale

        logits = retraction_per_layer(torch.zeros((L, E, K), dtype=torch.float32), c_n, b_n, tau=tau_start)
        m_buf = torch.zeros_like(logits)
        v_buf = torch.zeros_like(logits)
        b1, b2, eps = 0.9, 0.999, 1e-8
        for step in range(1, steps + 1):
            prog = (step - 1) / max(1, steps - 1)
            tau = tau_start * ((tau_end / tau_start) ** prog)
            p = F.softmax(logits / tau, dim=-1)
            e_l = (p * l_n).sum(dim=-1, keepdim=True)
            e_c = (p * c_n).sum(dim=-1, keepdim=True)
            g_obj = p * (l_n - e_l) / tau
            v_cost = p * (c_n - e_c) / tau
            g_tan = project_gradient_per_layer(g_obj, v_cost)
            m_buf.mul_(b1).add_(g_tan, alpha=1.0 - b1)
            v_buf.mul_(b2).addcmul_(g_tan, g_tan, value=1.0 - b2)
            step_dir = (m_buf / (1.0 - b1 ** step)) / ((v_buf / (1.0 - b2 ** step)).sqrt() + eps)
            step_tan = project_gradient_per_layer(step_dir, v_cost)
            logits = retraction_per_layer(logits - lr * step_tan, c_n, b_n, tau=tau)

        p_final = F.softmax(logits / tau_end, dim=-1)
        choice = p_final.argmax(dim=-1)  # [L, E]
        # Greedy overshoot repair per layer
        for l in range(L):
            cur = float(costs_3d[l, torch.arange(E), choice[l]].sum().item())
            while cur > layer_budget + 1e-6:
                best_ratio, best_mv = float("inf"), None
                for e in range(E):
                    ce = int(choice[l, e].item())
                    c_cur, l_cur = float(costs_3d[l, e, ce].item()), float(weighted[l, e, ce].item())
                    for k in range(K):
                        dc = c_cur - float(costs_3d[l, e, k].item())
                        if dc > 1e-9:
                            ratio = (float(weighted[l, e, k].item()) - l_cur) / dc
                            if ratio < best_ratio:
                                best_ratio, best_mv = ratio, (e, k, dc)
                if best_mv is None:
                    break
                choice[l, best_mv[0]] = best_mv[1]
                cur -= best_mv[2]
        schedule = {int(lids[l]): [float(bpw_tiers[int(choice[l, e].item())]) for e in range(E)] for l in range(L)}
        per_layer_avg = {int(lids[l]): sum(schedule[int(lids[l])]) / max(1, E) for l in range(L)}
        avg_all = sum(per_layer_avg.values()) / max(1, L)
        info = {
            "mode": "per_layer_per_expert",
            "budget": float(avg_bpw_budget),
            "avg_bpw": avg_all,
            "per_layer_avg_bpw": per_layer_avg,
            "n_pruned": int(sum(1 for row in schedule.values() for b in row if b <= 0.0)),
        }
        return schedule, info

    # Global per-expert RCO across all L * E experts
    choice_flat, info = solve_rco_allocation(
        costs_3d.reshape(L * E, K), weighted.reshape(L * E, K),
        budget=float(avg_bpw_budget) * (L * E), steps=steps, lr=lr, tau_start=tau_start, tau_end=tau_end,
    )
    choice = choice_flat.view(L, E)
    schedule = {int(lids[l]): [float(bpw_tiers[int(choice[l, e].item())]) for e in range(E)] for l in range(L)}
    info["mode"] = "global_per_expert"
    info["avg_bpw"] = info["achieved_cost"] / max(1, L * E)
    info["n_pruned"] = int(sum(1 for row in schedule.values() for b in row if b <= 0.0))
    return schedule, info


def save_expert_bpw_schedule(schedule: dict[int, list[float]], out_path: str | Path, meta: dict | None = None) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schedule": {str(k): [float(x) for x in v] for k, v in sorted(schedule.items())}, "meta": meta or {}}
    p.write_text(json.dumps(payload, indent=2))


def load_expert_bpw_schedule(path: str | Path) -> dict[int, list[float]]:
    data = json.loads(Path(path).read_text())
    sched = data["schedule"] if isinstance(data, dict) and "schedule" in data else data
    return {int(k): [float(x) for x in v] for k, v in sched.items()}


# ---------------------------------------------------------------------------
# 4. Schedule / Mask I/O and Generic Router Slicing
# ---------------------------------------------------------------------------

def save_bpw_schedule(schedule: dict[int, float], out_path: str | Path, meta: dict | None = None) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schedule": {str(k): float(v) for k, v in sorted(schedule.items())}, "meta": meta or {}}
    p.write_text(json.dumps(payload, indent=2))


def load_bpw_schedule(path: str | Path) -> dict[int, float]:
    data = json.loads(Path(path).read_text())
    sched = data["schedule"] if isinstance(data, dict) and "schedule" in data else data
    return {int(k): float(v) for k, v in sched.items()}


def save_rco_mask(mask: torch.Tensor, out_path: str | Path, meta: dict | None = None) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"prune_mask": mask.detach().cpu().to(torch.bool), "meta": meta or {}}, p)


def load_rco_keep_indices(
    mask_path: str | Path,
    first_sparse_layer: int = 0,
    layer_indices: list[int] | None = None,
    allow_non_uniform: bool = False,
) -> dict[int, torch.Tensor]:
    """Load an RCO prune mask (`[n_layers, n_experts]` bool where `True=PRUNED, False=KEPT`)
    and return `{layer_idx: int64 tensor of kept expert indices}`."""
    obj = torch.load(str(mask_path), map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        for k in ("prune_mask", "mask"):
            if k in obj:
                obj = obj[k]
                break
    if not (isinstance(obj, torch.Tensor) and obj.ndim == 2 and obj.dtype == torch.bool):
        raise ValueError(
            f"Expected 2D bool prune mask, got {type(obj)} {getattr(obj, 'shape', None)} {getattr(obj, 'dtype', None)}"
        )
    if layer_indices is not None:
        if len(layer_indices) != obj.shape[0]:
            raise ValueError(f"Mask rows ({obj.shape[0]}) != len(layer_indices) ({len(layer_indices)})")
        lids = list(layer_indices)
    else:
        lids = [first_sparse_layer + i for i in range(obj.shape[0])]

    keep_by_layer: dict[int, torch.Tensor] = {}
    n_kept_set = set()
    for row_i, L_idx in enumerate(lids):
        keep = (~obj[row_i]).nonzero(as_tuple=False).squeeze(-1).to(torch.long)
        keep_by_layer[int(L_idx)] = keep
        n_kept_set.add(int(keep.numel()))
    if not allow_non_uniform and len(n_kept_set) != 1:
        raise ValueError(f"Non-uniform kept expert counts across layers: {n_kept_set}")
    return keep_by_layer


@torch.no_grad()
def slice_router_gate(gate: nn.Module, keep: torch.Tensor, parent_mlp: nn.Module | None = None) -> int:
    """Slice a router module (`mlp.gate` or `layer.router`) to kept expert indices `keep`."""
    n_kept = int(keep.numel())
    if hasattr(gate, "weight") and gate.weight is not None and gate.weight.shape[0] != n_kept:
        w = gate.weight.detach().index_select(0, keep.to(gate.weight.device)).contiguous()
        gate.weight = nn.Parameter(w, requires_grad=gate.weight.requires_grad)
    if hasattr(gate, "bias") and gate.bias is not None and gate.bias.shape[0] != n_kept:
        b = gate.bias.detach().index_select(0, keep.to(gate.bias.device)).contiguous()
        gate.bias = nn.Parameter(b, requires_grad=gate.bias.requires_grad)
    if hasattr(gate, "e_score_correction_bias") and gate.e_score_correction_bias is not None:
        eb = gate.e_score_correction_bias
        if eb.shape[0] != n_kept:
            sliced = eb.detach().index_select(0, keep.to(eb.device)).contiguous()
            if isinstance(eb, nn.Parameter):
                gate.e_score_correction_bias = nn.Parameter(sliced, requires_grad=eb.requires_grad)
            else:
                gate.register_buffer("e_score_correction_bias", sliced)
    for attr in ("n_routed_experts", "num_local_experts", "num_experts", "out_features"):
        if hasattr(gate, attr):
            setattr(gate, attr, n_kept)
    if parent_mlp is not None:
        for attr in ("n_routed_experts", "num_local_experts", "num_experts"):
            if hasattr(parent_mlp, attr):
                setattr(parent_mlp, attr, n_kept)
    return n_kept


# ---------------------------------------------------------------------------
# 5. CLI Entry Point
# ---------------------------------------------------------------------------

def _load_tensor_or_json(path: str) -> torch.Tensor:
    p = Path(path)
    if p.suffix.lower() == ".json":
        raw = json.loads(p.read_text())
        if isinstance(raw, dict):
            raw = raw.get("sensitivities", raw.get("importance", raw))
        return torch.tensor(raw, dtype=torch.float32)
    obj = torch.load(str(p), map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        for k in ("sensitivities", "importance", "tensor"):
            if k in obj:
                obj = obj[k]
                break
    return torch.as_tensor(obj, dtype=torch.float32)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)

    sb = sp.add_parser("solve-bpw", help="Solve an RCO exact-budget per-layer mixed-BPW schedule")
    sb.add_argument("--sensitivities", required=True, help="JSON or .pt tensor [n_layers, n_tiers]")
    sb.add_argument("--tiers", required=True, help="Comma-separated BPW tiers, e.g. 1.5,2.0,2.5,3.0")
    sb.add_argument("--budget", type=float, required=True, help="Target average BPW across layers")
    sb.add_argument("--first-layer", type=int, default=0, help="Starting layer index (e.g. 3 for GLM-5.3)")
    sb.add_argument("--steps", type=int, default=250)
    sb.add_argument("--out", required=True, help="Output JSON schedule path")

    se = sp.add_parser("solve-experts", help="Solve an RCO exact-budget MoE expert prune mask")
    se.add_argument("--importance", required=True, help="JSON or .pt tensor [n_layers, n_experts]")
    se.add_argument("--keep-per-layer", type=int, default=None, help="Uniform kept experts per layer (GGUF-compatible)")
    se.add_argument("--total-keep", type=int, default=None, help="Global kept experts budget across all layers")
    se.add_argument("--steps", type=int, default=250)
    se.add_argument("--out", required=True, help="Output .pt mask path")

    seb = sp.add_parser("solve-expert-bpw", help="Solve frequency-weighted per-expert RCO BPW schedule")
    seb.add_argument("--sensitivities", required=True, help="JSON or .pt tensor [n_layers, n_experts, n_tiers]")
    seb.add_argument("--freq", default="", help="Optional JSON or .pt router token frequency tensor [n_layers, n_experts]")
    seb.add_argument("--freq-exponent", type=float, default=1.0)
    seb.add_argument("--tiers", required=True, help="Comma-separated BPW tiers, e.g. 0.0,0.5,1.0,1.5,2.0")
    seb.add_argument("--budget", type=float, required=True, help="Target average BPW per expert")
    seb.add_argument("--first-layer", type=int, default=0)
    seb.add_argument("--per-layer", action="store_true", help="Enforce exact budget independently per layer")
    seb.add_argument("--steps", type=int, default=250)
    seb.add_argument("--out", required=True, help="Output JSON per-expert BPW schedule path")

    a = ap.parse_args(argv)
    if a.cmd == "solve-bpw":
        sens = _load_tensor_or_json(a.sensitivities)
        tiers = [float(x.strip()) for x in a.tiers.split(",") if x.strip()]
        lids = [a.first_layer + i for i in range(sens.shape[0])]
        sched, info = solve_rco_bpw_schedule(sens, tiers, avg_bpw_budget=a.budget, steps=a.steps, layer_indices=lids)
        save_bpw_schedule(sched, a.out, meta=info)
        print(f"wrote RCO BPW schedule ({len(sched)} layers, avg_bpw={info['avg_bpw']:.4f} <= {a.budget:.4f}) -> {a.out}")
    elif a.cmd == "solve-experts":
        imp = _load_tensor_or_json(a.importance)
        mask, info = solve_rco_expert_mask(imp, keep_per_layer=a.keep_per_layer, total_keep=a.total_keep, steps=a.steps)
        save_rco_mask(mask, a.out, meta=info)
        print(f"wrote RCO expert mask {tuple(mask.shape)} (kept={info['total_kept']}) -> {a.out}")
    elif a.cmd == "solve-expert-bpw":
        sens = _load_tensor_or_json(a.sensitivities)
        freq = _load_tensor_or_json(a.freq) if a.freq else None
        tiers = [float(x.strip()) for x in a.tiers.split(",") if x.strip()]
        n_l = 1 if sens.ndim == 2 else int(sens.shape[0])
        lids = [a.first_layer + i for i in range(n_l)]
        sched, info = solve_rco_per_expert_bpw(
            sens, tiers, avg_bpw_budget=a.budget, expert_freq=freq,
            freq_exponent=a.freq_exponent, per_layer_budget=a.per_layer,
            steps=a.steps, layer_indices=lids,
        )
        save_expert_bpw_schedule(sched, a.out, meta=info)
        print(f"wrote per-expert RCO BPW schedule ({n_l} layers, avg_bpw={info['avg_bpw']:.4f} <= {a.budget:.4f}, pruned={info['n_pruned']}) -> {a.out}")


if __name__ == "__main__":
    main()
