#!/usr/bin/env python3
"""Per-Layer Hybrid Quantization + EvoPress/QDA Global KL Search, Super-Expert Detection, and Bias Correction.

Provides:
  1. Per-layer hybrid format catalog `{littlebit_submoe, tq1_58, iq2_xxs, iq2_xs, iq2_s, q2_k}` with
     exact GGML block byte costs and singular-value spectrum flatness / effective-rank KL curve estimation.
  2. Exact Dynamic Programming (`allocate_hybrid_formats_dp`) and EvoPress `(mu + lambda)` evolutionary
     search (`allocate_hybrid_formats_evopress`) solving global KL-optimal per-layer format assignment
     under an exact total GiB budget (e.g. 58-62 GiB for 314B GLM-5.3 with all 288 experts intact).
  3. Super-Expert detection (`detect_super_experts`, `detect_super_experts_from_routed`) identifying
     top-K activation-outlier experts from `down_proj` magnitudes for high-precision bypass.
  4. Channel-wise affine / bias correction (`fit_channel_bias_correction`, `fit_channel_affine_correction`)
     eliminating post-quantization output channel mean shift (`*.lb.bias`).

CLI usage:
  python3 scripts/littlebit/hybrid_evopress.py solve --kl-curves curves.json --budget-gib 60.0 --out hybrid_plan.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import torch


# Candidate per-layer expert quantization formats ordered from lowest to highest bit-width.
HYBRID_FORMATS: tuple[str, ...] = (
    "littlebit_submoe",
    "nestquant_e8_q2",
    "tq1_58",
    "iq2_xxs",
    "nestquant_e8_q4",
    "flute_2b",
    "qtip_2b",
    "iq2_xs",
    "iq2_s",
    "q2_k",
    "flute_4b",
)

NESTQUANT_FLUTE_FORMATS: tuple[str, ...] = (
    "nestquant_e8_q2",
    "nestquant_e8_q4",
    "flute_2b",
    "flute_4b",
    "qtip_2b",
)

# Exact GGML block geometry (elements_per_block, bytes_per_block) matching gguf-py/gguf/constants.py.
GGML_FORMAT_BLOCK_BYTES: dict[str, tuple[int, int]] = {
    "tq1_58": (256, 54),   # GGML_TYPE_TQ1_0:   1.6875 bpw
    "tq1_0": (256, 54),
    "iq2_xxs": (256, 66),  # GGML_TYPE_IQ2_XXS: 2.0625 bpw
    "iq2_xs": (256, 74),   # GGML_TYPE_IQ2_XS:  2.3125 bpw
    "iq2_s": (256, 82),    # GGML_TYPE_IQ2_S:   2.5625 bpw
    "q2_k": (256, 84),     # GGML_TYPE_Q2_K:    2.6250 bpw
    "q4_k": (256, 144),    # GGML_TYPE_Q4_K:    4.5000 bpw
    "q6_k": (256, 210),    # GGML_TYPE_Q6_K:    6.5625 bpw
    "q8_0": (32, 34),      # GGML_TYPE_Q8_0:    8.5000 bpw
}

FORMAT_DEFAULT_BPW: dict[str, float] = {
    "littlebit_submoe": 1.25,
    "nestquant_e8_q2": 1.125,   # 1.0 bpw E8/2E8 codes + 16/128 FP16 scale
    "tq1_58": 54 * 8 / 256.0,
    "iq2_xxs": 66 * 8 / 256.0,
    "nestquant_e8_q4": 2.125,   # 2.0 bpw E8/4E8 codes + 16/128 FP16 scale
    "flute_2b": 2.125,          # 2.0 bpw FLUTE codes + 16/128 FP16 scale
    "qtip_2b": 2.25,            # 2.0 bpw QTIP stream + 32/128 FP16 scale & I16 init_state
    "iq2_xs": 74 * 8 / 256.0,
    "iq2_s": 82 * 8 / 256.0,
    "q2_k": 84 * 8 / 256.0,
    "flute_4b": 4.125,          # 4.0 bpw FLUTE codes + 16/128 FP16 scale
}

# Relative distortion factors on low-rank vs flat-spectrum layers for spectrum-based KL surrogate estimation.
_FORMAT_DISTORTION_CURVE: dict[str, tuple[float, float]] = {
    # (base_error_on_low_rank, flat_spectrum_cliff_multiplier)
    "littlebit_submoe": (0.14, 1.85),
    "nestquant_e8_q2":  (0.10, 0.85),
    "tq1_58":           (0.11, 0.92),
    "iq2_xxs":          (0.062, 0.42),
    "nestquant_e8_q4":  (0.040, 0.27),
    "flute_2b":         (0.052, 0.35),
    "qtip_2b":          (0.036, 0.24),
    "iq2_xs":           (0.044, 0.30),
    "iq2_s":            (0.031, 0.21),
    "q2_k":             (0.024, 0.17),
    "flute_4b":         (0.011, 0.08),
}


# ------------------------------------------------------------------------------------------------
# 1. Exact Byte Cost Model & Singular-Value Spectrum Flatness
# ------------------------------------------------------------------------------------------------

def littlebit_submoe_stack_bytes(
    n_experts: int,
    d_out: int,
    d_in: int,
    rank: int,
    *,
    residual: bool = True,
    shared_rank: int = 0,
    shared_groups: int = 1,
    n_super_experts: int = 0,
    include_bias: bool = False,
) -> int:
    """Exact storage bytes for one LittleBit / Sub-MoE expert stack `(gate, up, or down)`."""
    paths = 2 if residual else 1
    rb = (int(rank) + 7) // 8
    per_exp_path = (d_out + d_in) * rb + 2 * (d_out + d_in + int(rank))
    total = int(n_experts) * paths * per_exp_path
    if shared_rank > 0:
        K = max(1, int(shared_groups))
        rb_s = (int(shared_rank) + 7) // 8
        total += K * ((d_out + d_in) * rb_s + 2 * (d_out + d_in + int(shared_rank)))
        total += int(n_experts) * 4  # shared.alpha (f32)
        if K > 1:
            total += int(n_experts) * 4  # shared.group_ids (i32)
    if n_super_experts > 0:
        total += int(n_super_experts) * (4 + 2 * d_out * d_in)  # se_ids (i32) + se_weights (f16)
    if include_bias:
        total += int(n_experts) * d_out * 4  # lb.bias (f32)
    return int(total)


def layer_format_bytes(
    fmt: str,
    n_experts: int,
    d_in: int,
    d_mid: int,
    *,
    lb_bpw: float = 1.25,
    lb_rank_gu: int | None = None,
    lb_rank_dn: int | None = None,
    lb_residual: bool = True,
    shared_rank: int = 32,
    shared_groups: int = 12,
    n_super_experts: int = 0,
    include_bias: bool = False,
    svdquant_rank: int = 0,
    group_size: int = 128,
) -> int:
    """Exact routed-expert byte cost of one MoE layer (`gate + up + down`) in format `fmt`."""
    f_key = fmt.lower()
    n_weights = 3 * int(n_experts) * int(d_in) * int(d_mid)
    if f_key in ("littlebit_submoe", "littlebit"):
        if lb_rank_gu is not None and lb_rank_dn is not None:
            # Separate gate + up stacks in GGUF (each [n_experts, d_mid, d_in]) + down ([n_experts, d_in, d_mid])
            b_gu = 2 * littlebit_submoe_stack_bytes(
                n_experts, d_mid, d_in, lb_rank_gu,
                residual=lb_residual, shared_rank=shared_rank, shared_groups=shared_groups,
                n_super_experts=n_super_experts, include_bias=include_bias,
            )
            b_dn = littlebit_submoe_stack_bytes(
                n_experts, d_in, d_mid, lb_rank_dn,
                residual=lb_residual, shared_rank=shared_rank, shared_groups=shared_groups,
                n_super_experts=n_super_experts, include_bias=include_bias,
            )
            return int(b_gu + b_dn)
        base_bytes = int(math.ceil(n_weights * float(lb_bpw) / 8.0))
        if n_super_experts > 0:
            base_bytes += 3 * int(n_super_experts) * (4 + 2 * d_in * d_mid)
        if include_bias:
            base_bytes += int(n_experts) * (2 * d_mid + d_in) * 4
        return base_bytes
    if f_key in NESTQUANT_FLUTE_FORMATS:
        gs = max(8, int(group_size))
        r_svdq = max(0, int(svdquant_rank))
        # 2 stacks of (d_mid, d_in) for gate/up + 1 stack of (d_in, d_mid) for down
        stacks_dims = ((d_mid, d_in), (d_mid, d_in), (d_in, d_mid))
        total = 0
        for d_o, d_i in stacks_dims:
            gs_eff = min(gs, d_i)
            n_g = max(1, (d_i + gs_eff - 1) // gs_eff)
            if f_key == "nestquant_e8_q2":
                total += int(n_experts) * d_o * (((d_i + 7) // 8) * 1 + n_g * 2)
                if r_svdq > 0:
                    total += int(n_experts) * 2 * r_svdq * (d_o + d_i)
            elif f_key == "nestquant_e8_q4":
                total += int(n_experts) * d_o * (((d_i + 7) // 8) * 2 + n_g * 2)
                if r_svdq > 0:
                    total += int(n_experts) * 2 * r_svdq * (d_o + d_i)
            elif f_key == "flute_2b":
                total += int(n_experts) * d_o * (((d_i + 3) // 4) * 1 + n_g * 2) + 256 * 4 * 4
                if r_svdq > 0:
                    total += int(n_experts) * 2 * r_svdq * (d_o + d_i)
            elif f_key == "flute_4b":
                total += int(n_experts) * d_o * (((d_i + 1) // 2) * 1 + n_g * 2) + 256 * 2 * 4
                if r_svdq > 0:
                    total += int(n_experts) * 2 * r_svdq * (d_o + d_i)
            elif f_key == "qtip_2b":
                total += int(n_experts) * d_o * (((d_i * 2 + 7) // 8) + n_g * 4) + (1 << 10) * 4
        if n_super_experts > 0:
            total += 3 * int(n_super_experts) * (4 + 2 * d_in * d_mid)
        if include_bias:
            total += int(n_experts) * (2 * d_mid + d_in) * 4
        return int(total)
    if f_key in GGML_FORMAT_BLOCK_BYTES:
        blk_elems, blk_bytes = GGML_FORMAT_BLOCK_BYTES[f_key]
        n_blocks = (n_weights + blk_elems - 1) // blk_elems
        return int(n_blocks * blk_bytes)
    raise ValueError(f"Unknown hybrid format {fmt!r}; expected one of {HYBRID_FORMATS}")


def build_layer_byte_table(
    layer_indices: Sequence[int],
    n_experts: int,
    d_in: int,
    d_mid: int,
    *,
    formats: Sequence[str] = HYBRID_FORMATS,
    lb_bpw: float = 1.25,
    shared_rank: int = 32,
    shared_groups: int = 12,
    n_super_experts: int = 0,
    include_bias: bool = False,
    svdquant_rank: int = 0,
    group_size: int = 128,
) -> dict[int, dict[str, int]]:
    """Build `{layer_idx: {fmt: bytes}}` for uniform-geometry MoE layers."""
    per_fmt = {
        fmt: layer_format_bytes(
            fmt, n_experts, d_in, d_mid,
            lb_bpw=lb_bpw, shared_rank=shared_rank, shared_groups=shared_groups,
            n_super_experts=n_super_experts, include_bias=include_bias,
            svdquant_rank=svdquant_rank, group_size=group_size,
        )
        for fmt in formats
    }
    return {int(L): dict(per_fmt) for L in layer_indices}


@torch.no_grad()
def compute_spectrum_flatness(w: torch.Tensor | np.ndarray, *, top_r: int = 32, max_samples: int = 16) -> dict[str, float]:
    """Compute singular-value spectrum flatness & effective rank of a weight matrix or expert stack.

    Args:
      w: `[d_out, d_in]` matrix or `[E, d_out, d_in]` expert stack.
      top_r: reference rank for `top_r_energy` and `tail_energy`.
      max_samples: cap experts sampled when `w` is 3D to keep computation lightweight.

    Returns:
      Dict with `effective_rank`, `normalized_eff_rank` (in `(0, 1]`), `spectral_flatness` (Wiener entropy
      in `[0, 1]`), `top_r_energy`, and `tail_energy` (`1 - top_r_energy`). Higher values indicate a flatter,
      harder-to-factorize cliff spectrum.
    """
    t = w if torch.is_tensor(w) else torch.from_numpy(np.asarray(w))
    tf = t.detach().float()
    if tf.ndim == 2:
        tf = tf.unsqueeze(0)
    elif tf.ndim != 3:
        raise ValueError(f"Expected 2D or 3D weight tensor, got shape {tuple(tf.shape)}")
    E = int(tf.shape[0])
    if E > max_samples:
        idx = torch.linspace(0, E - 1, steps=max_samples).round().long()
        tf = tf.index_select(0, idx)
    min_dim = min(int(tf.shape[1]), int(tf.shape[2]))
    s = torch.linalg.svdvals(tf)  # [B, min_dim]
    s2 = s.pow(2)
    total = s2.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    p = (s2 / total).clamp_min(1e-12)
    entropy = -(p * p.log()).sum(dim=-1)
    eff_rank = entropy.exp()
    norm_eff_rank = eff_rank / float(max(1, min_dim))

    # Wiener spectral flatness = exp(mean(log(s^2))) / mean(s^2) in [0, 1]
    geom_mean = (s2.clamp_min(1e-12).log().mean(dim=-1)).exp()
    arith_mean = s2.mean(dim=-1).clamp_min(1e-12)
    flatness = (geom_mean / arith_mean).clamp(0.0, 1.0)

    r_use = max(1, min(int(top_r), min_dim))
    top_e = (s2[:, :r_use].sum(dim=-1) / total.squeeze(-1)).clamp(0.0, 1.0)
    tail_e = (1.0 - top_e).clamp(0.0, 1.0)

    return {
        "effective_rank": float(eff_rank.mean().item()),
        "normalized_eff_rank": float(norm_eff_rank.mean().item()),
        "spectral_flatness": float(flatness.mean().item()),
        "top_r_energy": float(top_e.mean().item()),
        "tail_energy": float(tail_e.mean().item()),
    }


def estimate_layer_kl_curves_from_spectrum(
    layer_spectra: Mapping[int, Mapping[str, float]],
    *,
    formats: Sequence[str] = HYBRID_FORMATS,
    layer_weights: Mapping[int, float] | None = None,
) -> dict[int, dict[str, float]]:
    """Estimate per-layer per-format KL delta curves from singular-value spectrum metrics.

    Flat-spectrum cliff layers (high `spectral_flatness` / `normalized_eff_rank` / `tail_energy`) receive
    sharply higher KL penalties for low-rank 1-bit factorization (`littlebit_submoe`) relative to 2-bit
    block quantizers (`iq2_xxs`, `iq2_xs`, `iq2_s`, `q2_k`).
    """
    curves: dict[int, dict[str, float]] = {}
    for L_raw, sp in layer_spectra.items():
        L = int(L_raw)
        flat = float(sp.get("spectral_flatness", 0.5))
        nrank = float(sp.get("normalized_eff_rank", 0.5))
        tail = float(sp.get("tail_energy", 0.3))
        # Cliff hardness score in [0, 1+] combining spectral flatness, normalized effective rank, and SVD tail
        hardness = max(0.0, 0.45 * flat + 0.35 * nrank + 0.20 * tail)
        w_l = float(layer_weights.get(L, 1.0)) if layer_weights is not None else 1.0
        row: dict[str, float] = {}
        for fmt in formats:
            base_e, cliff_m = _FORMAT_DISTORTION_CURVE.get(fmt.lower(), (0.05, 0.4))
            # Super-linear cliff penalty when hardness > 0.45 (mirrors L25-L44 GLM-5.3 spectrum cliff)
            cliff_term = (hardness ** 2.2) * cliff_m
            row[fmt] = round(w_l * (base_e + cliff_term), 6)
        curves[L] = row
    return curves


# ------------------------------------------------------------------------------------------------
# 2. Exact DP Knapsack & EvoPress / QDA Evolutionary Global KL Search
# ------------------------------------------------------------------------------------------------

def _normalize_layer_maps(
    kl_curves: Mapping[int | str, Mapping[str, float]],
    byte_costs: Mapping[int | str, Mapping[str, int]],
    formats: Sequence[str],
) -> tuple[list[int], dict[int, dict[str, float]], dict[int, dict[str, int]]]:
    layers = sorted(int(k) for k in kl_curves.keys())
    kl_norm: dict[int, dict[str, float]] = {}
    bc_norm: dict[int, dict[str, int]] = {}
    for L in layers:
        kl_src = kl_curves[L] if L in kl_curves else kl_curves[str(L)]
        bc_src = byte_costs[L] if L in byte_costs else byte_costs[str(L)]
        kl_norm[L] = {f: float(kl_src[f]) for f in formats if f in kl_src and f in bc_src}
        bc_norm[L] = {f: int(bc_src[f]) for f in formats if f in kl_src and f in bc_src}
        if not kl_norm[L]:
            raise ValueError(f"Layer {L} has no overlapping formats between kl_curves and byte_costs")
    return layers, kl_norm, bc_norm


def _summarize_plan(
    assignment: dict[int, str],
    kl_norm: dict[int, dict[str, float]],
    bc_norm: dict[int, dict[str, int]],
    budget_bytes: int,
    fixed_bytes: int,
    method: str,
) -> dict:
    exp_bytes = sum(bc_norm[L][fmt] for L, fmt in assignment.items())
    tot_bytes = int(fixed_bytes) + int(exp_bytes)
    tot_kl = sum(kl_norm[L][fmt] for L, fmt in assignment.items())
    counts: dict[str, int] = {}
    for fmt in assignment.values():
        counts[fmt] = counts.get(fmt, 0) + 1
    return {
        "method": method,
        "layers": {str(L): assignment[L] for L in sorted(assignment.keys())},
        "summary": {
            "total_kl": round(float(tot_kl), 6),
            "expert_bytes": int(exp_bytes),
            "fixed_bytes": int(fixed_bytes),
            "total_bytes": int(tot_bytes),
            "budget_bytes": int(budget_bytes),
            "total_gib": round(tot_bytes / float(1024 ** 3), 4),
            "budget_gib": round(budget_bytes / float(1024 ** 3), 4),
            "feasible": bool(tot_bytes <= budget_bytes),
            "format_counts": counts,
        },
    }


def allocate_hybrid_formats_dp(
    kl_curves: Mapping[int | str, Mapping[str, float]],
    byte_costs: Mapping[int | str, Mapping[str, int]],
    budget_bytes: int,
    *,
    fixed_bytes: int = 0,
    formats: Sequence[str] = HYBRID_FORMATS,
    max_bins: int = 2048,
) -> dict:
    """Exact Dynamic Programming (Multiple-Choice Knapsack) global KL-optimal per-layer format allocator.

    Guarantees `fixed_bytes + sum_L byte_costs[L][fmt_L] <= budget_bytes` (when feasible) by rounding
    up discretized bin costs and verifying exact slack at every step.
    """
    layers, kl_norm, bc_norm = _normalize_layer_maps(kl_curves, byte_costs, formats)
    avail = int(budget_bytes) - int(fixed_bytes)

    min_choice = {L: min(bc_norm[L], key=lambda f: (bc_norm[L][f], kl_norm[L][f])) for L in layers}
    min_total = sum(bc_norm[L][min_choice[L]] for L in layers)
    if avail < min_total:
        return _summarize_plan(min_choice, kl_norm, bc_norm, budget_bytes, fixed_bytes, method="dp")

    # Shift each layer relative to its minimum-byte format so DP only allocates incremental slack
    slack = avail - min_total
    max_inc = sum(max(bc_norm[L].values()) - bc_norm[L][min_choice[L]] for L in layers)
    eff_slack = min(slack, max_inc)
    if eff_slack == 0:
        # Still pick best KL among zero-cost ties
        best = {
            L: min(
                (f for f in bc_norm[L] if bc_norm[L][f] == bc_norm[L][min_choice[L]]),
                key=lambda f: kl_norm[L][f],
            )
            for L in layers
        }
        return _summarize_plan(best, kl_norm, bc_norm, budget_bytes, fixed_bytes, method="dp")

    unit = max(1, (eff_slack + max_bins - 1) // max_bins)
    B = eff_slack // unit

    INF = float("inf")
    dp = [INF] * (B + 1)
    dp[0] = 0.0
    back: list[list[tuple[int, str] | None]] = []

    for L in layers:
        base_b = bc_norm[L][min_choice[L]]
        opts = []
        for f, b_val in bc_norm[L].items():
            inc_b = b_val - base_b
            # Ceil quantization guarantees exact byte constraint is never violated
            bins = (inc_b + unit - 1) // unit if inc_b > 0 else 0
            opts.append((bins, f, kl_norm[L][f]))

        new_dp = [INF] * (B + 1)
        choice_row: list[tuple[int, str] | None] = [None] * (B + 1)
        for prev_b in range(B + 1):
            cur_v = dp[prev_b]
            if cur_v == INF:
                continue
            for db, f, kl_v in opts:
                nb = prev_b + db
                if nb <= B:
                    cand = cur_v + kl_v
                    if cand < new_dp[nb]:
                        new_dp[nb] = cand
                        choice_row[nb] = (prev_b, f)
        dp = new_dp
        back.append(choice_row)

    best_b = min(range(B + 1), key=lambda b: (dp[b], b))
    assignment: dict[int, str] = {}
    cur_b = best_b
    for idx in range(len(layers) - 1, -1, -1):
        prev_b, fmt = back[idx][cur_b]
        assignment[layers[idx]] = fmt
        cur_b = prev_b

    # Greedy post-pass using any residual sub-bin byte slack
    cur_bytes = sum(bc_norm[L][assignment[L]] for L in layers)
    while True:
        best_gain = 0.0
        best_move = None
        rem = avail - cur_bytes
        for L in layers:
            f0 = assignment[L]
            b0, k0 = bc_norm[L][f0], kl_norm[L][f0]
            for f1 in bc_norm[L]:
                db = bc_norm[L][f1] - b0
                dk = k0 - kl_norm[L][f1]
                if db <= rem and dk > 1e-12:
                    ratio = dk / float(max(1, db))
                    if ratio > best_gain:
                        best_gain = ratio
                        best_move = (L, f1, db)
        if best_move is None:
            break
        L_m, f_m, db_m = best_move
        assignment[L_m] = f_m
        cur_bytes += db_m

    return _summarize_plan(assignment, kl_norm, bc_norm, budget_bytes, fixed_bytes, method="dp")


def allocate_hybrid_formats_evopress(
    kl_curves: Mapping[int | str, Mapping[str, float]],
    byte_costs: Mapping[int | str, Mapping[str, int]],
    budget_bytes: int,
    *,
    fixed_bytes: int = 0,
    formats: Sequence[str] = HYBRID_FORMATS,
    eval_fn: Callable[[dict[int, str]], float] | None = None,
    population: int = 12,
    offspring: int = 24,
    generations: int = 60,
    seed: int = 42,
    init_plan: Mapping[int | str, str] | None = None,
) -> dict:
    """EvoPress / QDA `(mu + lambda)` evolutionary global KL-budget layer format search.

    Supports both fast additive per-layer KL curves (`eval_fn=None`) and arbitrary non-additive
    end-to-end calibration KL evaluators `eval_fn(plan: dict[int, str]) -> float`.
    """
    layers, kl_norm, bc_norm = _normalize_layer_maps(kl_curves, byte_costs, formats)
    avail = int(budget_bytes) - int(fixed_bytes)
    rng = random.Random(int(seed))

    # Per-layer formats sorted by increasing byte cost
    sorted_fmts = {
        L: sorted(bc_norm[L].keys(), key=lambda f: (bc_norm[L][f], kl_norm[L][f]))
        for L in layers
    }
    min_total = sum(bc_norm[L][sorted_fmts[L][0]] for L in layers)
    if avail < min_total:
        assignment = {L: sorted_fmts[L][0] for L in layers}
        return _summarize_plan(assignment, kl_norm, bc_norm, budget_bytes, fixed_bytes, method="evopress")

    def plan_bytes(p: dict[int, str]) -> int:
        return sum(bc_norm[L][p[L]] for L in layers)

    def repair(p: dict[int, str]) -> dict[int, str]:
        p = dict(p)
        tot = plan_bytes(p)
        # 1. If over budget, greedily downgrade layers with smallest dKL / dBytes saved
        while tot > avail:
            best_pen = float("inf")
            best_mv = None
            for L in layers:
                f0 = p[L]
                b0, k0 = bc_norm[L][f0], kl_norm[L][f0]
                for f1 in sorted_fmts[L]:
                    saved = b0 - bc_norm[L][f1]
                    if saved > 0:
                        pen = max(0.0, kl_norm[L][f1] - k0) / float(saved)
                        if pen < best_pen:
                            best_pen = pen
                            best_mv = (L, f1, saved)
            if best_mv is None:
                break
            L_m, f_m, saved = best_mv
            p[L_m] = f_m
            tot -= saved

        # 2. If budget slack remains, greedily upgrade layers with largest -dKL / dBytes spent
        while True:
            rem = avail - tot
            best_ratio = 0.0
            best_mv = None
            for L in layers:
                f0 = p[L]
                b0, k0 = bc_norm[L][f0], kl_norm[L][f0]
                for f1 in sorted_fmts[L]:
                    db = bc_norm[L][f1] - b0
                    dk = k0 - kl_norm[L][f1]
                    if 0 <= db <= rem and dk > 1e-12:
                        ratio = dk / float(max(1, db))
                        if ratio > best_ratio:
                            best_ratio = ratio
                            best_mv = (L, f1, db)
            if best_mv is None:
                break
            L_m, f_m, db_m = best_mv
            p[L_m] = f_m
            tot += db_m
        return p

    cache: dict[tuple[str, ...], float] = {}

    def score(p: dict[int, str]) -> float:
        key = tuple(p[L] for L in layers)
        if key not in cache:
            if eval_fn is not None:
                cache[key] = float(eval_fn(dict(p)))
            else:
                cache[key] = float(sum(kl_norm[L][p[L]] for L in layers))
        return cache[key]

    def mutate(parent: dict[int, str]) -> dict[int, str]:
        child = dict(parent)
        op = rng.random()
        if op < 0.45:
            # 1-to-3 random single-layer format hops
            for _ in range(rng.randint(1, min(3, len(layers)))):
                L = rng.choice(layers)
                child[L] = rng.choice(sorted_fmts[L])
        elif op < 0.80 and len(layers) >= 2:
            # 2-layer budget-neutral trade (upgrade one layer, downgrade another)
            L_up, L_dn = rng.sample(layers, 2)
            idx_up = sorted_fmts[L_up].index(child[L_up])
            idx_dn = sorted_fmts[L_dn].index(child[L_dn])
            if idx_up + 1 < len(sorted_fmts[L_up]):
                child[L_up] = sorted_fmts[L_up][idx_up + 1]
            if idx_dn > 0:
                child[L_dn] = sorted_fmts[L_dn][idx_dn - 1]
        else:
            # Contiguous cliff-block shift
            cut = rng.randint(0, len(layers))
            lo_f = sorted_fmts[layers[0]][0]
            hi_idx = rng.randint(1, max(1, len(sorted_fmts[layers[-1]]) - 1))
            for idx, L in enumerate(layers):
                f_list = sorted_fmts[L]
                child[L] = lo_f if (idx < cut and lo_f in f_list) else f_list[min(hi_idx, len(f_list) - 1)]
        return repair(child)

    # Seed population: DP optimum + caller init + uniform + random feasible candidates
    pop: list[dict[int, str]] = []
    dp_res = allocate_hybrid_formats_dp(kl_norm, bc_norm, budget_bytes, fixed_bytes=fixed_bytes, formats=formats)
    pop.append({int(k): v for k, v in dp_res["layers"].items()})
    if init_plan is not None:
        pop.append(repair({int(L): init_plan[L] if L in init_plan else init_plan[str(L)] for L in layers}))
    # Min-byte repaired greedily
    pop.append(repair({L: sorted_fmts[L][0] for L in layers}))
    while len(pop) < max(2, int(population)):
        cand = {L: rng.choice(sorted_fmts[L]) for L in layers}
        pop.append(repair(cand))

    pop_scored = sorted(((score(p), plan_bytes(p), p) for p in pop), key=lambda x: (x[0], x[1]))
    mu = max(2, int(population))
    pop_scored = pop_scored[:mu]

    for _ in range(max(1, int(generations))):
        children = []
        for _ in range(max(1, int(offspring))):
            parent = pop_scored[rng.randrange(len(pop_scored))][2]
            ch = mutate(parent)
            children.append((score(ch), plan_bytes(ch), ch))
        # Deduplicate while keeping top-mu
        seen = set()
        merged = []
        for item in sorted(pop_scored + children, key=lambda x: (x[0], x[1])):
            k = tuple(item[2][L] for L in layers)
            if k not in seen:
                seen.add(k)
                merged.append(item)
                if len(merged) >= mu:
                    break
        pop_scored = merged

    best_score, _, best_plan = pop_scored[0]
    res = _summarize_plan(best_plan, kl_norm, bc_norm, budget_bytes, fixed_bytes, method="evopress")
    if eval_fn is not None:
        res["summary"]["eval_kl"] = round(float(best_score), 6)
    res["summary"]["evaluations"] = len(cache)
    return res


def solve_hybrid_plan(
    kl_curves: Mapping[int | str, Mapping[str, float]],
    byte_costs: Mapping[int | str, Mapping[str, int]],
    budget_gib: float,
    *,
    fixed_gib: float = 0.0,
    formats: Sequence[str] = HYBRID_FORMATS,
    method: str = "auto",
    eval_fn: Callable[[dict[int, str]], float] | None = None,
    seed: int = 42,
    **kwargs,
) -> dict:
    """Unified entry point for global KL-budget hybrid layer format search (`method='dp'|'evopress'|'auto'`)."""
    budget_bytes = int(round(float(budget_gib) * (1024 ** 3)))
    fixed_bytes = int(round(float(fixed_gib) * (1024 ** 3)))
    if method == "dp" or (method == "auto" and eval_fn is None):
        return allocate_hybrid_formats_dp(
            kl_curves, byte_costs, budget_bytes, fixed_bytes=fixed_bytes, formats=formats,
        )
    if method in ("evopress", "auto"):
        return allocate_hybrid_formats_evopress(
            kl_curves, byte_costs, budget_bytes, fixed_bytes=fixed_bytes, formats=formats,
            eval_fn=eval_fn, seed=seed, **kwargs,
        )
    raise ValueError(f"Unknown method {method!r}; expected 'dp', 'evopress', or 'auto'")


def save_hybrid_plan(plan: dict, out_path: str | Path) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(plan, indent=2))
    return p


def load_hybrid_plan(path: str | Path) -> dict[int, str]:
    """Load `{layer_idx: format_str}` from a hybrid plan JSON file (either full plan dict or flat map)."""
    raw = json.loads(Path(path).read_text())
    src = raw["layers"] if (isinstance(raw, dict) and "layers" in raw and isinstance(raw["layers"], dict)) else raw
    return {int(k): str(v).lower() for k, v in src.items()}


# ------------------------------------------------------------------------------------------------
# 3. Super-Expert Detection (down_proj activation outlier magnitudes)
# ------------------------------------------------------------------------------------------------

def _safe_quantile_1d(t: torch.Tensor, q: float) -> float:
    """Compute exact upper quantile without torch.quantile's 2^24-element limit."""
    n = int(t.numel())
    if n == 0:
        return 0.0
    qf = min(max(float(q), 0.0), 1.0)
    k = max(1, min(n, int(round(qf * (n - 1))) + 1))
    return float(torch.kthvalue(t, k).values.item())


@torch.no_grad()
def detect_super_experts(
    down_activations: torch.Tensor | Mapping[int, torch.Tensor],
    top_k: int = 2,
    *,
    stat: str = "max",
    quantile: float = 0.999,
) -> dict[str, torch.Tensor | float]:
    """Detect top-K 'Super Experts' per layer from `down_proj` activation outlier magnitudes.

    Args:
      down_activations: either a tensor `[n_experts, ...]` or a mapping `{expert_id: tensor}` of
        `down_proj` activation outputs (or intermediate inputs).
      top_k: number of Super Experts to flag for high-precision bypass.
      stat: `'max'` (peak absolute magnitude) or `'quantile'` (upper quantile of `|x|`).
      quantile: quantile used when `stat == 'quantile'`.

    Returns:
      Dict with `se_ids` (`int32 [k]`), `scores` (`float32 [n_experts]`), `outlier_ratios` (`float32 [n_experts]`),
      and `median_score` (`float`).
    """
    if isinstance(down_activations, Mapping):
        if not down_activations:
            raise ValueError("down_activations mapping is empty")
        n_exp = max(int(k) for k in down_activations.keys()) + 1
        scores = torch.zeros((n_exp,), dtype=torch.float32)
        for eid, act in down_activations.items():
            a = act.detach().float().abs().reshape(-1)
            if a.numel() == 0:
                continue
            scores[int(eid)] = float(a.max().item()) if stat == "max" else _safe_quantile_1d(a, quantile)
    else:
        t = down_activations.detach().float().abs()
        if t.ndim < 2:
            raise ValueError(f"Expected down_activations with shape [n_experts, ...], got {tuple(t.shape)}")
        n_exp = int(t.shape[0])
        flat = t.reshape(n_exp, -1)
        if stat == "max":
            scores = flat.amax(dim=-1).cpu()
        elif stat == "quantile":
            n_cols = int(flat.shape[-1])
            qf = min(max(float(quantile), 0.0), 1.0)
            k = max(1, min(n_cols, int(round(qf * (n_cols - 1))) + 1))
            scores = torch.kthvalue(flat, k, dim=-1).values.cpu()
        else:
            raise ValueError(f"stat must be 'max' or 'quantile', got {stat!r}")

    k = max(0, min(int(top_k), n_exp))
    med = float(scores.median().item()) if n_exp > 0 else 1.0
    denom = max(med, 1e-8)
    ratios = scores / denom
    if k > 0:
        _, top_idx = torch.topk(scores, k=k, largest=True, sorted=True)
        se_ids = top_idx.to(torch.int32)
    else:
        se_ids = torch.empty((0,), dtype=torch.int32)
    return {
        "se_ids": se_ids,
        "scores": scores.float(),
        "outlier_ratios": ratios.float(),
        "median_score": med,
    }


@torch.no_grad()
def detect_super_experts_from_routed(
    down_outputs: torch.Tensor,
    topk_idx: torch.Tensor,
    n_experts: int,
    top_k: int = 2,
    *,
    stat: str = "max",
    quantile: float = 0.999,
) -> dict[str, torch.Tensor | float]:
    """Detect top-K Super Experts from routed per-token `down_proj` outputs and routing indices.

    Supports either:
      - `down_outputs [N_tok, K, d_out]` with `topk_idx [N_tok, K]`
      - `down_outputs [M, d_out]` with flat `topk_idx [M]`
    """
    outs = down_outputs.detach().float().abs()
    eids = topk_idx.detach().reshape(-1).long()
    if outs.ndim == 3:
        outs = outs.reshape(-1, outs.shape[-1])
    elif outs.ndim != 2:
        raise ValueError(f"Expected 2D or 3D down_outputs, got shape {tuple(outs.shape)}")
    if outs.shape[0] != eids.shape[0]:
        raise ValueError(f"Mismatched routed count: outputs={outs.shape[0]} vs topk_idx={eids.shape[0]}")

    scores = torch.zeros((int(n_experts),), dtype=torch.float32)
    tok_peak = outs.amax(dim=-1)
    for e in range(int(n_experts)):
        m = (eids == e)
        if not bool(m.any().item()):
            continue
        if stat == "max":
            scores[e] = float(tok_peak[m].max().item())
        elif stat == "quantile":
            scores[e] = _safe_quantile_1d(outs[m].reshape(-1), float(quantile))
        else:
            raise ValueError(f"stat must be 'max' or 'quantile', got {stat!r}")

    k = max(0, min(int(top_k), int(n_experts)))
    med = float(scores.median().item()) if n_experts > 0 else 1.0
    ratios = scores / max(med, 1e-8)
    _, top_idx = torch.topk(scores, k=k, largest=True, sorted=True) if k > 0 else (None, torch.empty((0,), dtype=torch.int64))
    return {
        "se_ids": top_idx.to(torch.int32),
        "scores": scores.float(),
        "outlier_ratios": ratios.float(),
        "median_score": med,
    }


# ------------------------------------------------------------------------------------------------
# 4. Channel-Wise Affine / Bias Correction Fitter (`*.lb.bias`)
# ------------------------------------------------------------------------------------------------

@torch.no_grad()
def fit_channel_bias_correction(
    y_teacher: torch.Tensor,
    y_quant: torch.Tensor,
    *,
    expert_ids: torch.Tensor | None = None,
    n_experts: int | None = None,
    damping: float = 0.0,
) -> torch.Tensor:
    """Fit exact output-channel bias correction `b = E[y_teacher - y_quant]` (minimizing output MSE).

    Args:
      y_teacher: teacher outputs `[..., d_out]` (or `[E, N, d_out]` when `expert_ids is None` and 3D).
      y_quant:   quantized outputs matching `y_teacher.shape`.
      expert_ids: optional `[N]` integer expert id per sample to fit per-expert biases `[n_experts, d_out]`.
      n_experts: total experts (required if `expert_ids` is provided and not inferred).
      damping: empirical Bayes shrinkage `n / (n + damping)` preventing noisy estimates on rare experts.

    Returns:
      FP32 bias correction tensor (`[d_out]`, or `[n_experts, d_out]` when per-expert).
    """
    if y_teacher.shape != y_quant.shape:
        raise ValueError(f"Shape mismatch: y_teacher={tuple(y_teacher.shape)} vs y_quant={tuple(y_quant.shape)}")
    diff = y_teacher.detach().float() - y_quant.detach().float()
    d_out = int(diff.shape[-1])

    if expert_ids is not None:
        eids = expert_ids.detach().reshape(-1).long().to(diff.device)
        df = diff.reshape(-1, d_out)
        if df.shape[0] != eids.shape[0]:
            raise ValueError(f"Sample mismatch: diff has {df.shape[0]} rows vs expert_ids {eids.shape[0]}")
        n_e = int(n_experts) if n_experts is not None else int(eids.max().item()) + 1
        bias = torch.zeros((n_e, d_out), dtype=torch.float32, device=diff.device)
        counts = torch.zeros((n_e,), dtype=torch.float32, device=diff.device)
        valid = (eids >= 0) & (eids < n_e)
        if bool(valid.any().item()):
            v_e = eids[valid]
            bias.index_add_(0, v_e, df[valid])
            counts.index_add_(0, v_e, torch.ones_like(v_e, dtype=torch.float32))
        denom = (counts + float(damping)).clamp_min(1.0).unsqueeze(-1)
        bias = torch.where(counts.unsqueeze(-1) > 0, bias / denom, torch.zeros_like(bias))
        return bias.contiguous()

    if diff.ndim == 3:
        # [E, N, d_out] -> per-expert channel bias [E, d_out]
        n = float(diff.shape[1])
        scale = n / (n + float(damping)) if (n + float(damping)) > 0 else 1.0
        return (diff.mean(dim=1) * scale).contiguous()

    df = diff.reshape(-1, d_out)
    n = float(df.shape[0])
    scale = n / (n + float(damping)) if (n + float(damping)) > 0 else 1.0
    return (df.mean(dim=0) * scale).contiguous()


@torch.no_grad()
def fit_channel_affine_correction(
    y_teacher: torch.Tensor,
    y_quant: torch.Tensor,
    *,
    damping: float = 1e-4,
    clamp_scale: tuple[float, float] = (0.5, 2.0),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit per-channel affine correction `(scale, bias)` minimizing `||y_teacher - (scale * y_quant + bias)||^2`."""
    if y_teacher.shape != y_quant.shape:
        raise ValueError(f"Shape mismatch: y_teacher={tuple(y_teacher.shape)} vs y_quant={tuple(y_quant.shape)}")
    yt = y_teacher.detach().float().reshape(-1, y_teacher.shape[-1])
    yq = y_quant.detach().float().reshape(-1, y_quant.shape[-1])
    mt = yt.mean(dim=0)
    mq = yq.mean(dim=0)
    dt = yt - mt
    dq = yq - mq
    var_q = dq.pow(2).mean(dim=0)
    cov = (dt * dq).mean(dim=0)
    scale = (cov + float(damping)) / (var_q + float(damping)).clamp_min(1e-12)
    scale = scale.clamp(min=float(clamp_scale[0]), max=float(clamp_scale[1]))
    bias = mt - scale * mq
    return scale.contiguous(), bias.contiguous()


# ------------------------------------------------------------------------------------------------
# 5. CLI
# ------------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("solve", help="Solve global KL-budget hybrid per-layer quantization plan")
    sp.add_argument("--kl-curves", required=True, help="JSON mapping layer -> {format: kl_delta}")
    sp.add_argument("--byte-costs", default="", help="Optional JSON mapping layer -> {format: bytes}")
    sp.add_argument("--n-experts", type=int, default=288)
    sp.add_argument("--d-in", type=int, default=4096)
    sp.add_argument("--d-mid", type=int, default=2048)
    sp.add_argument("--lb-bpw", type=float, default=1.25)
    sp.add_argument("--budget-gib", type=float, required=True)
    sp.add_argument("--fixed-gib", type=float, default=15.0, help="Non-expert dense/GDN GiB overhead")
    sp.add_argument("--method", choices=["dp", "evopress", "auto"], default="auto")
    sp.add_argument("--cliff-format", default=None,
                    choices=list(HYBRID_FORMATS),
                    help="Optional restricted cliff format (e.g. nestquant_e8_q2, nestquant_e8_q4, flute_2b, flute_4b, qtip_2b)")
    sp.add_argument("--svdquant-rank", type=int, default=0,
                    help="Optional SVDQuant FP16 low-rank outlier branch rank for NestQuant E8 / FLUTE byte accounting")
    sp.add_argument("--generations", type=int, default=60)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--out", required=True)

    a = ap.parse_args(argv)
    if a.cmd == "solve":
        kl_curves = json.loads(Path(a.kl_curves).read_text())
        if a.cliff_format:
            if not any(
                isinstance(per_fmt, dict) and a.cliff_format in per_fmt
                for per_fmt in kl_curves.values()
            ):
                raise ValueError(
                    f"--cliff-format={a.cliff_format!r} has no KL entries in {a.kl_curves}"
                )
        allowed_formats = ("littlebit_submoe", a.cliff_format) if a.cliff_format else HYBRID_FORMATS
        if a.byte_costs:
            byte_costs = json.loads(Path(a.byte_costs).read_text())
        else:
            layers = sorted(int(k) for k in kl_curves.keys())
            byte_costs = build_layer_byte_table(
                layers, a.n_experts, a.d_in, a.d_mid,
                formats=allowed_formats, lb_bpw=a.lb_bpw, svdquant_rank=a.svdquant_rank,
            )
        plan = solve_hybrid_plan(
            kl_curves, byte_costs, budget_gib=a.budget_gib, fixed_gib=a.fixed_gib,
            method=a.method, generations=a.generations, seed=a.seed, formats=allowed_formats,
        )
        if a.svdquant_rank > 0:
            plan["summary"]["svdquant_rank"] = int(a.svdquant_rank)
        save_hybrid_plan(plan, a.out)
        print(json.dumps(plan["summary"], indent=2))


if __name__ == "__main__":
    main()
