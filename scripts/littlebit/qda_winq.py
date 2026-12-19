"""QDA Automated Reasoning-KL Recipe Search + WinQ Saddle-Point QAT Optimizer.

Implements two complementary 2026 Newt quantization tools:
  1. **QDA (`QDARecipeSearcher`, `reasoning_weighted_kl`)**:
     - Full 2026 Newt MoE format catalog with exact bits-per-weight & bytes/param.
     - Reasoning-trace weighted KL scorer (`reasoning_weighted_kl`) that upweights
       high-entropy fork/branch tokens (e.g. `<think>` divergence points) to score
       per-layer quantization sensitivity.
     - Budget-constrained mixed-precision recipe search (`search_optimal_recipe`): exact
       knapsack DP followed by `(mu + lambda)` evolutionary refinement, returning a
       `qwen4_moe.py`-compatible `hybrid_plan.json` dictionary strictly under `budget_gib`.
  2. **WinQ (`WinQOptimizer`)**:
     - Optimizer wrapper compatible with `AdamW`, `NorMuon`, `ResQAdam`, etc.
     - Tracks per-parameter quantization boundary oscillation (bin/sign flip rate EMA +
       gradient-variance ratio `1 - E[g]^2 / E[g^2]`) and optional loss stall to detect
       quantization saddle points.
     - Applies curvature-scaled orthogonal escape perturbations and adaptive threshold
       hysteresis so latent weights cross quantization boundaries cleanly without
       late-stage oscillation.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

BYTES_PER_GIB = float(1024 ** 3)


# ------------------------------------------------------------------------------------------------
# 1. 2026 Newt MoE Format Catalog (Exact BPW & Bytes/Param)
# ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FormatSpec:
    name: str
    bpw: float
    distortion_prior: float  # Relative KL distortion prior (lower = higher fidelity)

    @property
    def bytes_per_param(self) -> float:
        return self.bpw / 8.0


QDA_FORMAT_CATALOG: dict[str, FormatSpec] = {
    "bitcos":          FormatSpec("bitcos",          1.48, 0.220),
    "tq1_58":          FormatSpec("tq1_58",          1.60, 0.190),
    "qtip_2b":         FormatSpec("qtip_2b",         2.15, 0.085),
    "nestquant_e8_q4": FormatSpec("nestquant_e8_q4", 2.25, 0.075),
    "td_moe_q4k":      FormatSpec("td_moe_q4k",      2.80, 0.048),
    "qtip_4b":         FormatSpec("qtip_4b",         4.15, 0.015),
    "flute_4b":        FormatSpec("flute_4b",        4.25, 0.013),
    "flute_4b_svdq16": FormatSpec("flute_4b_svdq16", 4.40, 0.010),
    "q4_k":            FormatSpec("q4_k",            4.50, 0.011),
    "q4_k_se4":        FormatSpec("q4_k_se4",        4.65, 0.006),
}

QDA_FORMAT_BPW: dict[str, float] = {k: v.bpw for k, v in QDA_FORMAT_CATALOG.items()}
QDA_FORMAT_BYTES_PER_PARAM: dict[str, float] = {k: v.bytes_per_param for k, v in QDA_FORMAT_CATALOG.items()}


# ------------------------------------------------------------------------------------------------
# 2. Reasoning-Trace Weighted KL Scorer
# ------------------------------------------------------------------------------------------------


def reasoning_weighted_kl(
    teacher_logits: torch.Tensor,
    candidate_logits: torch.Tensor,
    *,
    think_mask: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    entropy_power: float = 1.0,
    fork_quantile: float = 0.80,
    fork_boost: float = 3.0,
    think_boost: float = 1.5,
    temperature: float = 1.0,
    return_details: bool = False,
) -> float | tuple[float, dict[str, float]]:
    """Compute reasoning-trace weighted KL divergence `D_KL(p_teacher || q_candidate)`.

    Upweights high-entropy fork/branch tokens (top `1 - fork_quantile` entropy quantile)
    and optional `<think>` reasoning span tokens where quantized reasoning models diverge.

    Args:
        teacher_logits: Full-precision teacher logits `[..., vocab]`.
        candidate_logits: Quantized candidate logits `[..., vocab]` (same shape).
        think_mask: Optional boolean/float mask `[...]` marking `<think>` reasoning tokens.
        attention_mask: Optional valid-token mask `[...]` (`1` = valid, `0` = pad).
        entropy_power: Exponent applied to normalized teacher entropy weights.
        fork_quantile: Quantile threshold (`0..1`) defining high-entropy fork tokens.
        fork_boost: Extra weight multiplier for tokens at/above `fork_quantile` entropy.
        think_boost: Extra weight multiplier for tokens inside `think_mask`.
        temperature: Softmax temperature (`> 0`).
        return_details: If True, returns `(weighted_kl, details_dict)`.
    """
    if teacher_logits.shape != candidate_logits.shape:
        raise ValueError(
            f"teacher_logits {tuple(teacher_logits.shape)} != candidate_logits {tuple(candidate_logits.shape)}"
        )
    if teacher_logits.ndim < 1:
        raise ValueError("Logits must have at least 1 dimension [..., vocab]")
    temp = max(float(temperature), 1e-6)

    t_flat = teacher_logits.detach().float().reshape(-1, teacher_logits.shape[-1]) / temp
    c_flat = candidate_logits.detach().float().reshape(-1, candidate_logits.shape[-1]) / temp
    n_tok = t_flat.shape[0]

    log_p = F.log_softmax(t_flat, dim=-1)
    p = log_p.exp()
    log_q = F.log_softmax(c_flat, dim=-1)

    # Token-wise forward KL and teacher Shannon entropy
    kl_tok = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)
    ent_tok = -(p * log_p).sum(dim=-1).clamp_min(0.0)

    if attention_mask is not None:
        valid = attention_mask.detach().float().reshape(-1).to(t_flat.device) > 0.0
    else:
        valid = torch.ones((n_tok,), dtype=torch.bool, device=t_flat.device)

    if not bool(valid.any().item()):
        details = {"weighted_kl": 0.0, "unweighted_kl": 0.0, "fork_kl": 0.0, "mean_entropy": 0.0, "fork_frac": 0.0}
        return (0.0, details) if return_details else 0.0

    ent_valid = ent_tok[valid]
    mean_ent = float(ent_valid.mean().item())
    # Entropy-weighted base score (smoothly handles near-zero entropy)
    norm_ent = (ent_tok + 1e-4) / (mean_ent + 1e-4)
    weights = norm_ent.pow(float(entropy_power))

    # Upweight high-entropy reasoning fork/branch tokens (sort avoids torch.quantile's 2^24 element limit,
    # preserving torch.quantile linear interpolation between adjacent order statistics)
    q_clamped = min(max(float(fork_quantile), 0.0), 1.0)
    sorted_ent, _ = torch.sort(ent_valid)
    n_ent = sorted_ent.numel()
    pos = q_clamped * (n_ent - 1)
    lo = min(int(math.floor(pos)), n_ent - 1)
    hi = min(lo + 1, n_ent - 1)
    frac = pos - lo
    fork_thresh = sorted_ent[lo] + frac * (sorted_ent[hi] - sorted_ent[lo])
    is_fork = (ent_tok >= fork_thresh) & valid
    weights = torch.where(is_fork, weights * float(fork_boost), weights)

    # Upweight tokens inside <think>...</think> reasoning spans
    if think_mask is not None:
        tm = think_mask.detach().float().reshape(-1).to(t_flat.device) > 0.0
        weights = torch.where(tm & valid, weights * float(think_boost), weights)

    weights = torch.where(valid, weights, torch.zeros_like(weights))
    w_sum = float(weights.sum().item())
    weighted_kl = float((weights * kl_tok).sum().item() / max(w_sum, 1e-12)) * (temp * temp)

    if not return_details:
        return weighted_kl

    unweighted_kl = float(kl_tok[valid].mean().item()) * (temp * temp)
    fork_kl = float(kl_tok[is_fork].mean().item()) * (temp * temp) if bool(is_fork.any().item()) else unweighted_kl
    details = {
        "weighted_kl": weighted_kl,
        "unweighted_kl": unweighted_kl,
        "fork_kl": fork_kl,
        "mean_entropy": mean_ent,
        "fork_frac": float(is_fork.float().sum().item() / max(float(valid.float().sum().item()), 1.0)),
    }
    return weighted_kl, details


def score_layer_sensitivity(
    teacher_logits: torch.Tensor,
    layer_candidate_logits: Mapping[int, Mapping[str, torch.Tensor]],
    *,
    think_mask: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    fork_quantile: float = 0.80,
    fork_boost: float = 3.0,
    think_boost: float = 1.5,
) -> dict[int, dict[str, float]]:
    """Evaluate per-layer, per-format reasoning-weighted KL from teacher & candidate logits."""
    curves: dict[int, dict[str, float]] = {}
    for lid, fmt_map in layer_candidate_logits.items():
        curves[int(lid)] = {
            str(fmt).lower(): float(
                reasoning_weighted_kl(
                    teacher_logits,
                    cand_logits,
                    think_mask=think_mask,
                    attention_mask=attention_mask,
                    fork_quantile=fork_quantile,
                    fork_boost=fork_boost,
                    think_boost=think_boost,
                )
            )
            for fmt, cand_logits in fmt_map.items()
        }
    return curves


def build_kl_curves_from_sensitivity(
    layer_sensitivity: Mapping[int, float] | Sequence[float],
    *,
    formats: Sequence[str] | None = None,
    catalog: Mapping[str, FormatSpec] = QDA_FORMAT_CATALOG,
) -> dict[int, dict[str, float]]:
    """Construct calibrated per-layer format KL curves from scalar layer sensitivity scores."""
    fmt_list = [str(f).lower() for f in (formats if formats is not None else catalog.keys())]
    if isinstance(layer_sensitivity, Mapping):
        items = sorted((int(k), float(v)) for k, v in layer_sensitivity.items())
    else:
        items = [(i, float(v)) for i, v in enumerate(layer_sensitivity)]
    curves: dict[int, dict[str, float]] = {}
    for lid, sens in items:
        s = max(sens, 1e-9)
        curves[lid] = {fmt: s * catalog[fmt].distortion_prior for fmt in fmt_list}
    return curves


# ------------------------------------------------------------------------------------------------
# 3. QDA Budget-Constrained Mixed-Precision Recipe Searcher
# ------------------------------------------------------------------------------------------------


class QDARecipeSearcher:
    """Budget-constrained mixed-precision recipe searcher (Exact DP + Evolutionary Refinement).

    Produces `qwen4_moe.py`-compatible `hybrid_plan.json` dicts strictly respecting `budget_gib`.
    """

    def __init__(self, catalog: Mapping[str, FormatSpec] | None = None) -> None:
        self.catalog: dict[str, FormatSpec] = dict(catalog if catalog is not None else QDA_FORMAT_CATALOG)

    def format_bytes(self, fmt: str, n_params: int) -> float:
        spec = self.catalog[fmt.lower()]
        return float(n_params) * spec.bytes_per_param

    def plan_bytes(
        self,
        layers_plan: Mapping[int, str],
        layer_param_counts: Mapping[int, int],
        fixed_overhead_gib: float = 0.0,
    ) -> float:
        expert_bytes = sum(
            self.format_bytes(fmt, int(layer_param_counts[int(lid)]))
            for lid, fmt in layers_plan.items()
        )
        return float(fixed_overhead_gib) * BYTES_PER_GIB + expert_bytes

    def _plan_kl(
        self,
        layers_plan: Mapping[int, str],
        layer_kl_curves: Mapping[int, Mapping[str, float]],
        coupled_eval_fn: Callable[[dict[int, str]], float] | None = None,
    ) -> float:
        if coupled_eval_fn is not None:
            return float(coupled_eval_fn(dict(layers_plan)))
        return sum(float(layer_kl_curves[lid][fmt]) for lid, fmt in layers_plan.items())

    def search_optimal_recipe(
        self,
        layer_kl_curves: Mapping[int, Mapping[str, float]],
        layer_param_counts: Mapping[int, int] | int,
        budget_gib: float,
        *,
        fixed_overhead_gib: float = 0.0,
        allowed_formats: Sequence[str] | None = None,
        dp_bins: int = 2000,
        evo_generations: int = 60,
        evo_pop_size: int = 24,
        evo_offspring: int = 24,
        coupled_eval_fn: Callable[[dict[int, str]], float] | None = None,
        seed: int = 1337,
    ) -> dict[str, Any]:
        """Solve for the minimum reasoning-KL per-layer format assignment under `budget_gib`.

        Stage 1: Exact Knapsack DP over discretized byte budget (strict `<= budget_bytes`).
        Stage 2: `(mu + lambda)` evolutionary refinement with upgrade/downgrade swaps and
                 optional coupled objective evaluation (`coupled_eval_fn`).
        """
        layer_ids = sorted(int(lid) for lid in layer_kl_curves)
        if not layer_ids:
            raise ValueError("layer_kl_curves must be non-empty")

        if isinstance(layer_param_counts, int):
            p_counts = {lid: int(layer_param_counts) for lid in layer_ids}
        else:
            p_counts = {int(lid): int(layer_param_counts[lid]) for lid in layer_ids}

        allowed_set = (
            {str(f).lower() for f in allowed_formats}
            if allowed_formats is not None
            else set(self.catalog.keys())
        )

        # Build per-layer candidate lists sorted by ascending byte cost
        layer_cands: dict[int, list[tuple[str, float, float]]] = {}
        for lid in layer_ids:
            cands: list[tuple[str, float, float]] = []
            for fmt_raw, kl_val in layer_kl_curves[lid].items():
                fmt = str(fmt_raw).lower()
                if fmt not in allowed_set or fmt not in self.catalog:
                    continue
                c_bytes = self.format_bytes(fmt, p_counts[lid])
                cands.append((fmt, c_bytes, float(kl_val)))
            if not cands:
                raise ValueError(f"Layer {lid} has no valid candidate formats in catalog/allowed_formats")
            cands.sort(key=lambda t: (t[1], t[2]))
            layer_cands[lid] = cands

        budget_bytes = float(budget_gib) * BYTES_PER_GIB
        fixed_bytes = float(fixed_overhead_gib) * BYTES_PER_GIB
        expert_budget_bytes = budget_bytes - fixed_bytes

        min_bytes = sum(layer_cands[lid][0][1] for lid in layer_ids)
        max_bytes = sum(layer_cands[lid][-1][1] for lid in layer_ids)

        if expert_budget_bytes < min_bytes - 1e-6:
            # Strict budget infeasible even at minimum formats: return minimum-cost plan & flag feasible=False
            best_plan = {lid: layer_cands[lid][0][0] for lid in layer_ids}
            return self._package_plan(
                best_plan, p_counts, layer_kl_curves, budget_gib, fixed_overhead_gib,
                coupled_eval_fn=coupled_eval_fn, feasible=False,
            )

        # --- Stage 1: Exact Knapsack DP over surplus bytes ---
        surplus_budget = min(expert_budget_bytes - min_bytes, max_bytes - min_bytes)
        n_bins = max(32, int(dp_bins))
        unit = surplus_budget / float(n_bins) if surplus_budget > 0.0 else 1.0

        inf = float("inf")
        dp = [inf] * (n_bins + 1)
        dp[0] = 0.0
        backptr: list[list[tuple[int, int]]] = []

        for lid in layer_ids:
            cands = layer_cands[lid]
            base_b = cands[0][1]
            cand_steps = [
                (ci, math.ceil(max(0.0, cb - base_b) / unit - 1e-9), kl)
                for ci, (_, cb, kl) in enumerate(cands)
            ]
            new_dp = [inf] * (n_bins + 1)
            bp = [(-1, -1)] * (n_bins + 1)
            for b in range(n_bins + 1):
                cur = dp[b]
                if cur == inf:
                    continue
                for ci, step_b, kl in cand_steps:
                    nb = b + step_b
                    if nb <= n_bins:
                        val = cur + kl
                        if val < new_dp[nb]:
                            new_dp[nb] = val
                            bp[nb] = (b, ci)
            dp = new_dp
            backptr.append(bp)

        best_bin = min(range(n_bins + 1), key=lambda b: dp[b])
        dp_plan: dict[int, str] = {}
        cur_b = best_bin
        for idx in range(len(layer_ids) - 1, -1, -1):
            lid = layer_ids[idx]
            prev_b, ci = backptr[idx][cur_b]
            dp_plan[lid] = layer_cands[lid][max(0, ci)][0]
            cur_b = max(0, prev_b)

        # Repair rounding if DP discretization ever overshoots by a few bytes, and greedily fill slack
        dp_plan = self._repair_and_fill(dp_plan, layer_ids, layer_cands, p_counts, expert_budget_bytes)

        # --- Stage 2: (mu + lambda) Evolutionary Refinement ---
        rng = random.Random(int(seed))
        best_plan = dict(dp_plan)
        best_kl = self._plan_kl(best_plan, layer_kl_curves, coupled_eval_fn)

        if evo_generations > 0 and len(layer_ids) >= 2:
            pop: list[tuple[float, dict[int, str]]] = [(best_kl, dict(best_plan))]
            # Seed diverse feasible neighbors around DP solution
            for _ in range(max(1, evo_pop_size - 1)):
                cand = self._mutate_plan(best_plan, layer_ids, layer_cands, p_counts, expert_budget_bytes, rng)
                pop.append((self._plan_kl(cand, layer_kl_curves, coupled_eval_fn), cand))

            for _ in range(int(evo_generations)):
                offspring: list[tuple[float, dict[int, str]]] = []
                for _ in range(int(evo_offspring)):
                    if len(pop) >= 2 and rng.random() < 0.30:
                        p1 = pop[rng.randrange(len(pop))][1]
                        p2 = pop[rng.randrange(len(pop))][1]
                        child = {lid: (p1[lid] if rng.random() < 0.5 else p2[lid]) for lid in layer_ids}
                        child = self._repair_and_fill(child, layer_ids, layer_cands, p_counts, expert_budget_bytes)
                    else:
                        parent = pop[rng.randrange(min(len(pop), max(1, evo_pop_size // 2)))][1]
                        child = self._mutate_plan(parent, layer_ids, layer_cands, p_counts, expert_budget_bytes, rng)
                    kl_c = self._plan_kl(child, layer_kl_curves, coupled_eval_fn)
                    offspring.append((kl_c, child))

                pop.extend(offspring)
                pop.sort(key=lambda t: t[0])
                # Deduplicate plans while keeping top mu
                dedup: list[tuple[float, dict[int, str]]] = []
                seen_keys: set[tuple[str, ...]] = set()
                for kl_v, pl in pop:
                    key = tuple(pl[lid] for lid in layer_ids)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        dedup.append((kl_v, pl))
                    if len(dedup) >= evo_pop_size:
                        break
                pop = dedup
                if pop[0][0] < best_kl - 1e-12:
                    best_kl = pop[0][0]
                    best_plan = dict(pop[0][1])

        return self._package_plan(
            best_plan, p_counts, layer_kl_curves, budget_gib, fixed_overhead_gib,
            coupled_eval_fn=coupled_eval_fn, feasible=True,
        )

    def _repair_and_fill(
        self,
        plan: dict[int, str],
        layer_ids: list[int],
        layer_cands: Mapping[int, list[tuple[str, float, float]]],
        p_counts: Mapping[int, int],
        expert_budget_bytes: float,
    ) -> dict[int, str]:
        out = dict(plan)
        fmt_idx = {lid: [c[0] for c in layer_cands[lid]].index(out[lid]) for lid in layer_ids}
        cur_bytes = sum(layer_cands[lid][fmt_idx[lid]][1] for lid in layer_ids)

        # Downgrade smallest KL-penalty-per-byte-saved while over budget
        while cur_bytes > expert_budget_bytes + 1e-6:
            best_move: tuple[float, int, int, float] | None = None
            for lid in layer_ids:
                ci = fmt_idx[lid]
                if ci <= 0:
                    continue
                _, cb_cur, kl_cur = layer_cands[lid][ci]
                _, cb_lo, kl_lo = layer_cands[lid][ci - 1]
                saved = cb_cur - cb_lo
                if saved <= 1e-9:
                    continue
                ratio = max(0.0, kl_lo - kl_cur) / saved
                if best_move is None or ratio < best_move[0]:
                    best_move = (ratio, lid, ci - 1, saved)
            if best_move is None:
                break
            _, lid, new_ci, saved = best_move
            fmt_idx[lid] = new_ci
            out[lid] = layer_cands[lid][new_ci][0]
            cur_bytes -= saved

        # Greedily spend remaining slack on highest KL-reduction-per-byte upgrades
        while True:
            slack = expert_budget_bytes - cur_bytes
            best_up: tuple[float, int, int, float] | None = None
            for lid in layer_ids:
                ci = fmt_idx[lid]
                cands = layer_cands[lid]
                _, cb_cur, kl_cur = cands[ci]
                for ni in range(ci + 1, len(cands)):
                    _, cb_hi, kl_hi = cands[ni]
                    cost = cb_hi - cb_cur
                    gain = kl_cur - kl_hi
                    if cost <= slack + 1e-6 and gain > 1e-12:
                        score = gain / max(cost, 1.0)
                        if best_up is None or score > best_up[0]:
                            best_up = (score, lid, ni, cost)
            if best_up is None:
                break
            _, lid, new_ci, cost = best_up
            fmt_idx[lid] = new_ci
            out[lid] = layer_cands[lid][new_ci][0]
            cur_bytes += cost

        return out

    def _mutate_plan(
        self,
        plan: dict[int, str],
        layer_ids: list[int],
        layer_cands: Mapping[int, list[tuple[str, float, float]]],
        p_counts: Mapping[int, int],
        expert_budget_bytes: float,
        rng: random.Random,
    ) -> dict[int, str]:
        child = dict(plan)
        n_mut = 1 if rng.random() < 0.5 else 2
        for _ in range(n_mut):
            lid = rng.choice(layer_ids)
            cands = layer_cands[lid]
            if len(cands) > 1:
                child[lid] = rng.choice(cands)[0]
        return self._repair_and_fill(child, layer_ids, layer_cands, p_counts, expert_budget_bytes)

    def _package_plan(
        self,
        plan: dict[int, str],
        p_counts: Mapping[int, int],
        layer_kl_curves: Mapping[int, Mapping[str, float]],
        budget_gib: float,
        fixed_overhead_gib: float,
        *,
        coupled_eval_fn: Callable[[dict[int, str]], float] | None,
        feasible: bool,
    ) -> dict[str, Any]:
        total_params = sum(p_counts.values())
        expert_bytes = sum(self.format_bytes(fmt, p_counts[lid]) for lid, fmt in plan.items())
        total_bytes = expert_bytes + float(fixed_overhead_gib) * BYTES_PER_GIB
        avg_bpw = (8.0 * expert_bytes) / max(float(total_params), 1.0)
        hist: dict[str, int] = {}
        for fmt in plan.values():
            hist[fmt] = hist.get(fmt, 0) + 1
        return {
            "schema": "newt.qda.hybrid_plan.v1",
            "feasible": bool(feasible),
            "budget_gib": float(budget_gib),
            "total_gib": total_bytes / BYTES_PER_GIB,
            "expert_gib": expert_bytes / BYTES_PER_GIB,
            "fixed_overhead_gib": float(fixed_overhead_gib),
            "avg_bpw": avg_bpw,
            "expected_reasoning_kl": self._plan_kl(plan, layer_kl_curves, coupled_eval_fn),
            "format_histogram": dict(sorted(hist.items())),
            "layers": {str(lid): plan[lid] for lid in sorted(plan.keys())},
        }


def save_hybrid_plan(plan: Mapping[str, Any], path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(dict(plan), indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return out_path


# ------------------------------------------------------------------------------------------------
# 4. WinQ Saddle-Point QAT Optimizer Wrapper
# ------------------------------------------------------------------------------------------------


def default_quant_bin_fn(param: torch.Tensor, quant_step: float | None = None) -> torch.Tensor:
    """Map latent weights to integer quantization bin indices for oscillation tracking."""
    pf = param.detach().float()
    if quant_step is not None and quant_step > 0.0:
        return torch.round(pf / float(quant_step)).to(torch.int32)
    # Adaptive ternary/symmetric step based on parameter scale
    scale = float(pf.abs().mean().item())
    delta = max(scale, 1e-4)
    return torch.round(pf / delta).to(torch.int32)


class WinQOptimizer:
    """WinQ Saddle-Point QAT Optimizer Wrapper (compatible with AdamW / NorMuon / ResQAdam).

    Detects quantization saddle points where latent weights oscillate rapidly across
    quantization boundaries with high gradient variance and stalled net progress, then:
      1. Applies a curvature-scaled orthogonal + boundary-crossing escape perturbation so
         stuck weights cleanly commit across the quantization threshold.
      2. Activates adaptive threshold hysteresis (`hysteresis_steps`) that attenuates
         reversing gradients on newly crossed weights to eliminate late-stage oscillation.
    """

    def __init__(
        self,
        base_optimizer: torch.optim.Optimizer,
        *,
        quant_bin_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        quant_step: float | None = None,
        beta_flip: float = 0.80,
        beta_grad: float = 0.85,
        flip_threshold: float = 0.25,
        var_ratio_threshold: float = 0.60,
        escape_scale: float = 0.15,
        hysteresis_steps: int = 5,
        hysteresis_damp: float = 0.20,
        warmup_steps: int = 5,
        cooldown_steps: int = 4,
        stall_patience: int = 6,
        seed: int = 1337,
    ) -> None:
        self.base_optimizer = base_optimizer
        self.quant_bin_fn = quant_bin_fn
        self.quant_step = quant_step
        self.beta_flip = float(beta_flip)
        self.beta_grad = float(beta_grad)
        self.flip_threshold = float(flip_threshold)
        self.var_ratio_threshold = float(var_ratio_threshold)
        self.escape_scale = float(escape_scale)
        self.hysteresis_steps = int(hysteresis_steps)
        self.hysteresis_damp = float(hysteresis_damp)
        self.warmup_steps = int(warmup_steps)
        self.cooldown_steps = int(cooldown_steps)
        self.stall_patience = int(stall_patience)

        self._step_count: int = 0
        self._saddle_events: int = 0
        self._escaped_elements: int = 0
        self._winq_state: dict[int, dict[str, Any]] = {}
        self._loss_ema: float | None = None
        self._best_loss_ema: float = float("inf")
        self._stall_steps: int = 0
        self._seed = int(seed)
        self._gen_by_device: dict[torch.device, torch.Generator] = {}

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self.base_optimizer.param_groups

    @property
    def state(self):
        return self.base_optimizer.state

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.base_optimizer.zero_grad(set_to_none=set_to_none)

    def _generator(self, device: torch.device) -> torch.Generator:
        gen = self._gen_by_device.get(device)
        if gen is None:
            gen = torch.Generator(device=device)
            gen.manual_seed(self._seed)
            self._gen_by_device[device] = gen
        return gen

    def _compute_bins(self, p: torch.Tensor) -> torch.Tensor:
        if self.quant_bin_fn is not None:
            return self.quant_bin_fn(p).detach().to(torch.int32)
        return default_quant_bin_fn(p, quant_step=self.quant_step)

    def _iter_params(self) -> Iterable[tuple[dict[str, Any], torch.Tensor]]:
        for group in self.base_optimizer.param_groups:
            for p in group["params"]:
                if p.requires_grad:
                    yield group, p

    @torch.no_grad()
    def step(
        self,
        closure: Callable[[], torch.Tensor] | None = None,
        *,
        loss: float | torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Perform one WinQ-wrapped optimization step with saddle-point detection & escape.

        When `closure` is supplied, it is evaluated up front so fresh gradients are damped
        and tracked in the gradient-variance EMAs before `base_optimizer.step()` runs.
        """
        self._step_count += 1

        closure_loss = None
        if closure is not None:
            with torch.enable_grad():
                closure_loss = closure()
            if loss is None:
                loss = closure_loss

        # Optional loss stall tracking
        if loss is not None:
            l_val = float(loss.detach().item() if isinstance(loss, torch.Tensor) else loss)
            if self._loss_ema is None:
                self._loss_ema = l_val
                self._best_loss_ema = l_val
                self._stall_steps = 0
            else:
                self._loss_ema = 0.85 * self._loss_ema + 0.15 * l_val
                if self._loss_ema < self._best_loss_ema * 0.999:
                    self._best_loss_ema = self._loss_ema
                    self._stall_steps = 0
                else:
                    self._stall_steps += 1

        # Pre-step: update gradient variance EMAs and apply hysteresis damping to reversing grads
        eps = 1e-8
        for _, p in self._iter_params():
            if p.grad is None:
                continue
            pid = id(p)
            st = self._winq_state.get(pid)
            g = p.grad.detach().float()
            if st is None:
                bins0 = self._compute_bins(p)
                st = {
                    "prev_bin": bins0,
                    "flip_ema": torch.zeros_like(p, dtype=torch.float32),
                    "g_ema": g.clone(),
                    "g2_ema": g * g,
                    "hyst_ttl": torch.zeros_like(p, dtype=torch.int32),
                    "hyst_dir": torch.zeros_like(p, dtype=torch.float32),
                    "cooldown": 0,
                    "last_var_ratio": 0.0,
                }
                self._winq_state[pid] = st
            else:
                st["g_ema"].mul_(self.beta_grad).add_(g, alpha=1.0 - self.beta_grad)
                st["g2_ema"].mul_(self.beta_grad).add_(g * g, alpha=1.0 - self.beta_grad)

                # Adaptive threshold hysteresis: damp gradients that try to reverse a newly committed crossing
                active_hyst = st["hyst_ttl"] > 0
                if bool(active_hyst.any().item()):
                    # Note: optimizer moves in `-grad` direction, so reversing means `(-g) * hyst_dir < 0` => `g * hyst_dir > 0`
                    reversing = active_hyst & ((g * st["hyst_dir"]) > 0.0)
                    if bool(reversing.any().item()):
                        p.grad.copy_(torch.where(reversing, p.grad * self.hysteresis_damp, p.grad))
                    st["hyst_ttl"] = torch.where(active_hyst, st["hyst_ttl"] - 1, st["hyst_ttl"])

        # Base optimizer step (AdamW / NorMuon / ResQAdam / etc.)
        step_out = self.base_optimizer.step()
        out = closure_loss if closure_loss is not None else step_out

        # Post-step: measure boundary flips, detect saddle points, and apply escape + hysteresis
        for group, p in self._iter_params():
            pid = id(p)
            st = self._winq_state.get(pid)
            if st is None:
                continue

            cur_bin = self._compute_bins(p)
            flipped = (cur_bin != st["prev_bin"]).float()
            st["flip_ema"].mul_(self.beta_flip).add_(flipped, alpha=1.0 - self.beta_flip)

            # Directional gradient-variance ratio: 1 - E[g]^2 / E[g^2] in [0, 1]
            # Near 1.0 when gradients flip sign every step (saddle-point oscillation).
            g_ema = st["g_ema"]
            g2_ema = st["g2_ema"]
            var_ratio = (1.0 - (g_ema * g_ema) / (g2_ema + eps)).clamp(0.0, 1.0)
            st["last_var_ratio"] = float(var_ratio.mean().item())

            if st["cooldown"] > 0:
                st["cooldown"] -= 1

            # Identify oscillating saddle-point elements
            stall_boost = 0.85 if self._stall_steps >= self.stall_patience else 1.0
            saddle_mask = (
                (self._step_count >= self.warmup_steps)
                and (st["cooldown"] == 0)
            )
            if saddle_mask:
                elem_saddle = (
                    (st["flip_ema"] >= self.flip_threshold * stall_boost)
                    & (var_ratio >= self.var_ratio_threshold * stall_boost)
                )
                n_stuck = int(elem_saddle.sum().item())
                if n_stuck > 0:
                    self._saddle_events += 1
                    self._escaped_elements += n_stuck
                    st["cooldown"] = self.cooldown_steps

                    # Curvature-scaled orthogonal + boundary-crossing escape perturbation
                    lr = float(group.get("lr", 1e-3))
                    inv_curv = (g2_ema + eps).rsqrt().clamp(0.1, 10.0)
                    gen = self._generator(p.device)
                    noise = torch.randn(p.shape, device=p.device, dtype=torch.float32, generator=gen)

                    # Project noise orthogonal to EMA gradient direction `g_ema`
                    g_norm2 = float((g_ema * g_ema).sum().item())
                    if g_norm2 > 1e-18:
                        proj = float((noise * g_ema).sum().item()) / g_norm2
                        orth_noise = noise - proj * g_ema
                    else:
                        orth_noise = noise
                    orth_unit = orth_noise / orth_noise.norm().clamp_min(1e-12) * math.sqrt(float(p.numel()))

                    # Combine boundary-clearing push (away from threshold along current commit side)
                    # with curvature-scaled orthogonal escape
                    commit_dir = torch.where(
                        cur_bin != st["prev_bin"],
                        (cur_bin - st["prev_bin"]).float().sign(),
                        torch.where(p.detach().float() >= 0.0, 1.0, -1.0),
                    )
                    step_mag = self.escape_scale * max(lr, 1e-4) * inv_curv
                    if self.quant_step is not None and self.quant_step > 0.0:
                        step_mag = torch.maximum(step_mag, torch.full_like(step_mag, 0.35 * float(self.quant_step)))
                    escape_delta = step_mag * (0.75 * commit_dir + 0.25 * orth_unit.clamp(-2.0, 2.0))

                    p.data.add_(torch.where(elem_saddle, escape_delta, torch.zeros_like(escape_delta)).to(p.dtype))

                    # Engage adaptive threshold hysteresis to stop immediate bounce-back
                    st["hyst_ttl"] = torch.where(
                        elem_saddle,
                        torch.full_like(st["hyst_ttl"], self.hysteresis_steps),
                        st["hyst_ttl"],
                    )
                    st["hyst_dir"] = torch.where(elem_saddle, commit_dir, st["hyst_dir"])
                    # Reset flip EMA partially on escaped elements so new oscillation is measured freshly
                    st["flip_ema"] = torch.where(elem_saddle, st["flip_ema"] * 0.25, st["flip_ema"])
                    cur_bin = self._compute_bins(p)

            st["prev_bin"] = cur_bin

        return out

    def diagnostics(self) -> dict[str, float | int]:
        flip_means: list[float] = []
        flip_maxes: list[float] = []
        var_ratios: list[float] = []
        hyst_active = 0
        total_elems = 0
        for st in self._winq_state.values():
            fe = st["flip_ema"]
            flip_means.append(float(fe.mean().item()))
            flip_maxes.append(float(fe.max().item()))
            var_ratios.append(float(st["last_var_ratio"]))
            hyst_active += int((st["hyst_ttl"] > 0).sum().item())
            total_elems += int(fe.numel())
        return {
            "total_steps": self._step_count,
            "saddle_events": self._saddle_events,
            "escaped_elements": self._escaped_elements,
            "mean_flip_rate": sum(flip_means) / max(len(flip_means), 1),
            "max_flip_rate": max(flip_maxes) if flip_maxes else 0.0,
            "mean_grad_var_ratio": sum(var_ratios) / max(len(var_ratios), 1),
            "hysteresis_active_frac": float(hyst_active) / max(float(total_elems), 1.0),
        }

    def state_dict(self) -> dict[str, Any]:
        param_state: dict[str, dict[str, Any]] = {}
        for g_idx, group in enumerate(self.base_optimizer.param_groups):
            for p_idx, p in enumerate(group.get("params", [])):
                st = self._winq_state.get(id(p))
                if st is not None:
                    param_state[f"{g_idx}:{p_idx}"] = {
                        k: (v.detach().clone() if isinstance(v, torch.Tensor) else v)
                        for k, v in st.items()
                    }
        return {
            "base_optimizer": self.base_optimizer.state_dict(),
            "step_count": self._step_count,
            "saddle_events": self._saddle_events,
            "escaped_elements": self._escaped_elements,
            "loss_ema": self._loss_ema,
            "best_loss_ema": self._best_loss_ema,
            "stall_steps": self._stall_steps,
            "winq_param_state": param_state,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.base_optimizer.load_state_dict(state_dict["base_optimizer"])
        self._step_count = int(state_dict.get("step_count", 0))
        self._saddle_events = int(state_dict.get("saddle_events", 0))
        self._escaped_elements = int(state_dict.get("escaped_elements", 0))
        self._loss_ema = state_dict.get("loss_ema", None)
        best_ema = state_dict.get("best_loss_ema", float("inf"))
        self._best_loss_ema = float("inf") if best_ema is None else float(best_ema)
        self._stall_steps = int(state_dict.get("stall_steps", 0))
        self._winq_state.clear()
        saved_params = state_dict.get("winq_param_state", {})
        for g_idx, group in enumerate(self.base_optimizer.param_groups):
            for p_idx, p in enumerate(group.get("params", [])):
                saved = saved_params.get(f"{g_idx}:{p_idx}")
                if saved is not None:
                    self._winq_state[id(p)] = {
                        k: (v.to(device=p.device).clone() if isinstance(v, torch.Tensor) else v)
                        for k, v in saved.items()
                    }
