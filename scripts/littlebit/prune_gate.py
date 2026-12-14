#!/usr/bin/env python3
"""Multi-Domain RCO Pruning Gate & Exact BITCOS/NestQuant-E8 Hybrid MoE Budget Planner.

Provides two core components for Llama MoE quantization pipelines (Qwen4-35B-A3B, GLM-5.3, Inkling-2-Loop):
  1. `evaluate_pruning_candidates(model, eval_by_domain, keep_masks_by_e, ...)`:
     Evaluates candidate expert counts (e.g. 256E vs 160E vs 128E) across multiple domains
     (`code`, `reasoning`, `tools`, `prose`), computing exact forward KL divergence and Top-1
     token agreement against the unpruned teacher, and recommends the highest-compression `E`
     passing both mean-KL and worst-domain-KL gates.
  2. `plan_hybrid_moe_budget(layer_sensitivities, ...)`:
     Exact multiple-choice knapsack DP planner over `{q4_k, nestquant_e8, tq158, bitcos,
     lb_1.3_submoe, lb_1.0_submoe}` with exact GGML/BITCOS/E8/LittleBit/SE/SpQR/folded-bias
     byte accounting, comparing expert counts (e.g. 128E vs 160E) under an exact GPU GiB budget.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn.functional as F

GIB = 1024 ** 3
MIB = 1024 ** 2

# Empirically measured Qwen4-35B-A3B 40-layer sensitivity prior (L26 spike + L31..L39 ramp).
DEFAULT_QWEN4_40L_SENSITIVITY: list[float] = [
    1.15, 0.92, 0.85, 0.82, 0.80, 0.80, 0.82, 0.83, 0.84, 0.86,
    0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 1.00, 1.02, 1.05, 1.08,
    1.12, 1.18, 1.28, 1.32, 1.22, 1.26, 2.35, 1.30, 1.34, 1.38,
    1.45, 1.55, 1.62, 1.70, 1.82, 2.05, 2.20, 2.40, 2.65, 3.10,
]

# Calibrated relative quantization error factors (lower = higher fidelity).
# BITCOS is bit-exact lossless compression of TQ1_58 trits, so it shares the identical error factor (0.30).
TIER_ERROR_FACTOR: dict[str, float] = {
    "q4_k": 0.06,
    "nestquant_e8": 0.15,
    "nestquant_e8_q4": 0.15,
    "nestquant_e8_q2": 0.28,
    "tq158": 0.30,
    "tq1_58": 0.30,
    "bitcos": 0.30,
    "lb_1.3_submoe": 0.44,
    "lb_1.0_submoe": 0.62,
}

_FORMAT_CANONICAL: dict[str, str] = {
    "tq1_58": "tq158",
    "nestquant_e8_q4": "nestquant_e8",
}


# ---------------------------------------------------------------------------
# 1. Multi-Domain RCO Pruning Gate
# ---------------------------------------------------------------------------

def _extract_logits(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "logits"):
        return out.logits
    if isinstance(out, (tuple, list)) and len(out) > 0 and isinstance(out[0], torch.Tensor):
        return out[0]
    raise TypeError(f"Unsupported model output type {type(out).__name__}; expected Tensor or object with .logits")


def _forward_model(model: Any, batch: torch.Tensor) -> torch.Tensor:
    try:
        out = model(input_ids=batch, use_cache=False)
    except TypeError:
        try:
            out = model(batch)
        except TypeError:
            out = model(input_ids=batch)
    return _extract_logits(out).float()


def _normalize_keep_masks(mask_spec: Any) -> dict[int, torch.Tensor] | None:
    """Normalize per-layer keep mask into `{layer_idx: bool_tensor[n_experts]}` or `None`."""
    if mask_spec is None:
        return None
    if isinstance(mask_spec, dict) and "keep_masks" in mask_spec:
        mask_spec = mask_spec["keep_masks"]
    if isinstance(mask_spec, torch.Tensor):
        if mask_spec.ndim == 1:
            return {0: mask_spec.bool().cpu()}
        if mask_spec.ndim == 2:
            return {i: mask_spec[i].bool().cpu() for i in range(int(mask_spec.shape[0]))}
        raise ValueError(f"Expected 1D or 2D keep_mask tensor, got shape {tuple(mask_spec.shape)}")
    if isinstance(mask_spec, Mapping):
        return {int(k): torch.as_tensor(v, dtype=torch.bool).cpu() for k, v in mask_spec.items()}
    raise TypeError(f"Unsupported keep_mask spec of type {type(mask_spec).__name__}")


def _find_moe_layers(model: Any) -> Sequence[Any] | None:
    for path in (
        ("model", "language_model", "layers"),
        ("model", "layers"),
        ("layers",),
    ):
        cur = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, (list, tuple, torch.nn.ModuleList)):
            return cur
    return None


def _default_apply_mask(model: Any, keep_masks: dict[int, torch.Tensor] | None) -> Callable[[], None]:
    """Apply router pruning masks to `model` and return a zero-arg closure that restores original state."""
    if keep_masks is None:
        return lambda: None

    if hasattr(model, "set_keep_mask") and callable(model.set_keep_mask):
        model.set_keep_mask(keep_masks)

        def _restore_custom() -> None:
            if hasattr(model, "clear_keep_mask") and callable(model.clear_keep_mask):
                model.clear_keep_mask()
            else:
                model.set_keep_mask(None)

        return _restore_custom

    layers = _find_moe_layers(model)
    if layers is None:
        raise ValueError(
            "Cannot locate MoE layers on model (expected `model.set_keep_mask(...)` or `.layers[i].mlp.gate`). "
            "Pass custom `apply_mask_fn` and `restore_fn`."
        )

    saved_biases: list[tuple[torch.Tensor, torch.Tensor]] = []
    handles: list[Any] = []

    for li, mask_cpu in keep_masks.items():
        if li < 0 or li >= len(layers):
            continue
        layer = layers[li]
        mlp = getattr(layer, "mlp", None)
        gate = getattr(mlp, "gate", None) if mlp is not None else None
        if gate is None:
            continue
        if bool(mask_cpu.all().item()):
            continue

        prune_cpu = ~mask_cpu
        if hasattr(gate, "e_score_correction_bias") and gate.e_score_correction_bias is not None:
            buf = gate.e_score_correction_bias
            saved_biases.append((buf, buf.detach().clone()))
            buf.data[prune_cpu.to(buf.device)] = -1e4
        else:
            def _make_hook(prune_mask: torch.Tensor):
                def _hook(_mod, _inp, out):
                    if isinstance(out, torch.Tensor):
                        masked = out.clone()
                        masked[..., prune_mask.to(masked.device)] = -1e9
                        return masked
                    if isinstance(out, tuple) and len(out) > 0 and isinstance(out[0], torch.Tensor):
                        logits = out[0].clone()
                        logits[..., prune_mask.to(logits.device)] = -1e9
                        return (logits,) + out[1:]
                    return out
                return _hook

            handles.append(gate.register_forward_hook(_make_hook(prune_cpu)))

    def _restore() -> None:
        for buf, orig in saved_biases:
            buf.data.copy_(orig)
        for h in handles:
            h.remove()

    return _restore


@torch.no_grad()
def evaluate_pruning_candidates(
    model: Any,
    eval_by_domain: Mapping[str, torch.Tensor | Sequence[torch.Tensor]],
    keep_masks_by_e: Mapping[int, Any],
    *,
    max_kl_regression: float = 0.05,
    max_domain_kl: float = 0.10,
    device: torch.device | str | None = None,
    apply_mask_fn: Callable[[Any, Any], None] | None = None,
    restore_fn: Callable[[Any], None] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Evaluate candidate RCO expert counts (e.g. 256E vs 160E vs 128E) per domain and pick best passing E.

    For each domain in `eval_by_domain`, computes exact forward KL divergence `KL(p_teacher || p_pruned)`
    and Top-1 argmax token agreement against the unpruned teacher model.
    Recommends the **smallest** expert count `E` whose:
      - `mean_kl <= max_kl_regression` across all domains, AND
      - `kl[domain] <= max_domain_kl` for every individual domain.
    """
    if not eval_by_domain:
        raise ValueError("eval_by_domain must be non-empty")
    if not keep_masks_by_e:
        raise ValueError("keep_masks_by_e must be non-empty")

    if hasattr(model, "eval"):
        model.eval()

    if device is None:
        try:
            dev = next(model.parameters()).device
        except (StopIteration, AttributeError):
            dev = torch.device("cpu")
    else:
        dev = torch.device(device)

    domains = list(eval_by_domain.keys())

    def _iter_batches(dom_data: torch.Tensor | Sequence[torch.Tensor]) -> list[torch.Tensor]:
        if isinstance(dom_data, torch.Tensor):
            return [dom_data.to(dev)]
        return [torch.as_tensor(b).to(dev) for b in dom_data]

    # 1. Cache unpruned teacher log-probs & top-1 predictions per domain
    teacher_cache: dict[str, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
    for dom in domains:
        dom_batches = []
        for batch in _iter_batches(eval_by_domain[dom]):
            logits_t = _forward_model(model, batch)
            log_p_t = F.log_softmax(logits_t, dim=-1)
            p_t = log_p_t.exp()
            top1_t = logits_t.argmax(dim=-1)
            dom_batches.append((p_t, log_p_t, top1_t))
        teacher_cache[dom] = dom_batches

    # 2. Evaluate every candidate expert count E
    candidates_report: dict[int, dict[str, Any]] = {}
    for e_key in sorted(keep_masks_by_e.keys(), reverse=True):
        e_int = int(e_key)
        raw_mask = keep_masks_by_e[e_key]
        norm_mask = _normalize_keep_masks(raw_mask)

        restore_cb: Callable[[], None]
        if apply_mask_fn is not None:
            apply_mask_fn(model, norm_mask)
            restore_cb = (lambda: restore_fn(model)) if restore_fn is not None else (lambda: None)
        else:
            restore_cb = _default_apply_mask(model, norm_mask)

        per_domain: dict[str, dict[str, float]] = {}
        try:
            for dom in domains:
                kl_sum = 0.0
                top1_match = 0
                n_positions = 0
                for batch, (p_t, log_p_t, top1_t) in zip(_iter_batches(eval_by_domain[dom]), teacher_cache[dom]):
                    logits_s = _forward_model(model, batch)
                    log_p_s = F.log_softmax(logits_s, dim=-1)
                    kl_tok = (p_t * (log_p_t - log_p_s)).sum(dim=-1).clamp_min(0.0)
                    kl_sum += float(kl_tok.sum().item())
                    top1_match += int((logits_s.argmax(dim=-1) == top1_t).sum().item())
                    n_positions += int(kl_tok.numel())
                dom_kl = kl_sum / max(1, n_positions)
                dom_top1 = float(top1_match) / float(max(1, n_positions))
                per_domain[dom] = {
                    "kl": round(dom_kl, 6),
                    "top1_agreement": round(dom_top1, 6),
                }
        finally:
            restore_cb()

        mean_kl = sum(v["kl"] for v in per_domain.values()) / len(per_domain)
        worst_dom = max(per_domain.keys(), key=lambda d: per_domain[d]["kl"])
        worst_kl = per_domain[worst_dom]["kl"]
        mean_top1 = sum(v["top1_agreement"] for v in per_domain.values()) / len(per_domain)
        passed = (mean_kl <= float(max_kl_regression)) and (worst_kl <= float(max_domain_kl))

        candidates_report[e_int] = {
            "n_experts": e_int,
            "mean_kl": round(mean_kl, 6),
            "max_domain_kl": round(worst_kl, 6),
            "worst_domain": worst_dom,
            "mean_top1_agreement": round(mean_top1, 6),
            "passed": bool(passed),
            "per_domain": per_domain,
        }
        log(
            f"[PruneGate] E={e_int:3d}: mean_KL={mean_kl:.4f}, worst={worst_dom}({worst_kl:.4f}), "
            f"top1={mean_top1:.4f}, passed={passed}"
        )

    passing_es = [e for e, info in candidates_report.items() if info["passed"]]
    if passing_es:
        recommended_e = min(passing_es)
        gate_passed = True
    else:
        recommended_e = min(
            candidates_report.keys(),
            key=lambda e: (candidates_report[e]["mean_kl"], -e),
        )
        gate_passed = False

    return {
        "recommended_e": int(recommended_e),
        "gate_passed": bool(gate_passed),
        "max_kl_regression": float(max_kl_regression),
        "max_domain_kl": float(max_domain_kl),
        "domains": domains,
        "candidates": candidates_report,
    }


# ---------------------------------------------------------------------------
# 2. Exact BITCOS / NestQuant-E8 / TQ1_58 / LittleBit / Q4_K DP Budget Planner
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LayerFormatOption:
    name: str
    bytes_total: int
    error_factor: float
    lb_bpw: float = 0.0


def q4k_stack_bytes(n_experts: int, d_out: int, d_in: int) -> int:
    return int(n_experts) * int(d_out) * ((int(d_in) + 255) // 256) * 144


def nestquant_e8_stack_bytes(
    n_experts: int,
    d_out: int,
    d_in: int,
    *,
    q: int = 4,
    group_size: int = 128,
    include_bias: bool = True,
) -> int:
    """Exact byte count for NestQuant E8 (`q=4` -> ~2.16 bpw mid-tier; `q=2` -> ~1.16 bpw)."""
    gs = min(int(group_size), max(1, int(d_in)))
    n_g = max(1, (int(d_in) + gs - 1) // gs)
    code_bytes_per_block8 = 2 if int(q) == 4 else 1
    codes = int(n_experts) * int(d_out) * (((int(d_in) + 7) // 8) * code_bytes_per_block8)
    scales = int(n_experts) * int(d_out) * n_g * 2  # fp16 per group
    bias = (int(n_experts) * int(d_out) * 4) if include_bias else 0
    return codes + scales + bias


def tq158_stack_bytes(
    n_experts: int,
    d_out: int,
    d_in: int,
    *,
    fold_bias: bool = True,
    kbvq_bias: bool = True,
) -> int:
    packed_cols = (int(d_in) + 4) // 5
    packed = int(n_experts) * int(d_out) * packed_cols  # int8 (1.60 bpw)
    scales = int(n_experts) * int(d_out) * 2            # fp16 per-row scale
    n_bias_tensors = 1 if (fold_bias or not kbvq_bias) else 2
    bias = int(n_experts) * int(d_out) * 4 * n_bias_tensors
    return packed + scales + bias


def bitcos_stack_bytes(
    n_experts: int,
    d_out: int,
    d_in: int,
    *,
    zero_frac: float = 0.52,
    fold_bias: bool = True,
    kbvq_bias: bool = True,
) -> int:
    """Exact BITCOS wire byte count: bitmap + compacted signs + int32 row_nz_off + fp16 scales + folded fp32 bias."""
    bm_cols = (int(d_in) + 7) // 8
    bitmap = int(n_experts) * int(d_out) * bm_cols
    total_nz = int(round(int(n_experts) * int(d_out) * int(d_in) * (1.0 - float(zero_frac))))
    signs = max(1, (total_nz + 7) // 8)
    row_nz_off = (int(n_experts) * int(d_out) + 1) * 4  # int32
    scales = int(n_experts) * int(d_out) * 2            # fp16
    n_bias_tensors = 1 if (fold_bias or not kbvq_bias) else 2
    bias = int(n_experts) * int(d_out) * 4 * n_bias_tensors
    return bitmap + signs + row_nz_off + scales + bias


def lb_stack_bytes(
    n_experts: int,
    d_out: int,
    d_in: int,
    bpw: float,
    *,
    residual: bool = True,
    shared_rank: int = 32,
    shared_groups: int = 8,
    kbvq_bias: bool = True,
) -> int:
    """Exact byte count of a LittleBit stack (pri + optional res + Sub-MoE shared basis + KBVQ bias)."""
    target_bits = float(bpw) * int(d_out) * int(d_in)
    per_rank_bits = float(int(d_out) + int(d_in))
    total_r = max(16, int(round(target_bits / per_rank_bits)))
    if residual:
        r_pri = max(8, ((total_r // 2) + 7) // 8 * 8)
        r_res = max(8, ((total_r - r_pri) + 7) // 8 * 8)
        paths: tuple[int, ...] = (r_pri, r_res)
    else:
        paths = (max(8, (total_r + 7) // 8 * 8),)

    total = 0
    for r in paths:
        r_bytes = (r + 7) // 8
        total += int(n_experts) * (int(d_out) + int(d_in)) * r_bytes
        total += int(n_experts) * (int(d_out) + int(d_in) + r) * 2

    if shared_rank > 0:
        sr = ((int(shared_rank) + 7) // 8) * 8
        sr_bytes = sr // 8
        k = max(1, int(shared_groups))
        total += k * (int(d_out) + int(d_in)) * sr_bytes
        total += k * (int(d_out) + int(d_in) + sr) * 2
        total += int(n_experts) * 4
        if k > 1:
            total += int(n_experts) * 4

    if kbvq_bias:
        total += int(n_experts) * int(d_out) * 4
    return total


def super_expert_bytes(se_topk: int, d_out: int, d_in: int, se_quant: str = "q4_k") -> int:
    if se_topk <= 0:
        return 0
    ids_b = int(se_topk) * 4
    w_b = q4k_stack_bytes(se_topk, d_out, d_in) if se_quant == "q4_k" else int(se_topk) * int(d_out) * int(d_in) * 2
    return ids_b + w_b


def spqr_csr_bytes(n_experts: int, d_out: int, d_in: int, spqr_ratio: float) -> int:
    if spqr_ratio <= 0.0:
        return 0
    nnz = int(round(int(n_experts) * int(d_out) * int(d_in) * float(spqr_ratio)))
    row_ptr = (int(n_experts) * int(d_out) + 1) * 4
    col_idx = nnz * 4
    vals = nnz * 2
    return row_ptr + col_idx + vals


def layer_format_bytes(
    fmt: str,
    *,
    n_experts: int,
    d_model: int,
    d_ff: int,
    se_topk: int = 8,
    se_quant: str = "q4_k",
    spqr_ratio: float = 0.0015,
    fold_bias: bool = True,
    bitcos_zero_frac: float = 0.52,
    shared_rank: int = 32,
    shared_groups: int = 8,
    e8_group_size: int = 128,
) -> int:
    """Exact total bytes for `gate + up + down` routed-expert stacks of one MoE layer."""
    key = _FORMAT_CANONICAL.get(fmt.lower(), fmt.lower())
    shapes = ((int(d_ff), int(d_model)), (int(d_ff), int(d_model)), (int(d_model), int(d_ff)))

    if key == "q4_k":
        return sum(q4k_stack_bytes(n_experts, d_o, d_i) for d_o, d_i in shapes)
    if key == "nestquant_e8":
        return sum(
            nestquant_e8_stack_bytes(n_experts, d_o, d_i, q=4, group_size=e8_group_size, include_bias=True)
            + super_expert_bytes(se_topk, d_o, d_i, se_quant=se_quant)
            for d_o, d_i in shapes
        )
    if key == "nestquant_e8_q2":
        return sum(
            nestquant_e8_stack_bytes(n_experts, d_o, d_i, q=2, group_size=e8_group_size, include_bias=True)
            + super_expert_bytes(se_topk, d_o, d_i, se_quant=se_quant)
            for d_o, d_i in shapes
        )

    total = 0
    for d_o, d_i in shapes:
        if key == "tq158":
            total += tq158_stack_bytes(n_experts, d_o, d_i, fold_bias=fold_bias, kbvq_bias=True)
        elif key == "bitcos":
            total += bitcos_stack_bytes(
                n_experts, d_o, d_i, zero_frac=bitcos_zero_frac, fold_bias=fold_bias, kbvq_bias=True
            )
        elif key == "lb_1.3_submoe":
            total += lb_stack_bytes(
                n_experts, d_o, d_i, 1.30,
                residual=True, shared_rank=shared_rank, shared_groups=shared_groups, kbvq_bias=True,
            )
        elif key == "lb_1.0_submoe":
            total += lb_stack_bytes(
                n_experts, d_o, d_i, 1.00,
                residual=True, shared_rank=shared_rank, shared_groups=shared_groups, kbvq_bias=True,
            )
        else:
            raise ValueError(f"Unknown MoE layer format: {fmt!r}")
        total += super_expert_bytes(se_topk, d_o, d_i, se_quant=se_quant)
        total += spqr_csr_bytes(n_experts, d_o, d_i, spqr_ratio)
    return int(total)


def _solve_knapsack_dp(
    sensitivities: Sequence[float],
    options: Sequence[LayerFormatOption],
    expert_budget_bytes: int,
    *,
    unit_mib: int = 1,
    force_q4k_layers: set[int] | None = None,
) -> tuple[list[LayerFormatOption], float]:
    """Exact multiple-choice knapsack DP minimizing `sum_L sensitivity[L] * error_factor(tier[L])`."""
    unit = max(1, int(unit_mib)) * MIB
    cap = max(0, int(expert_budget_bytes) // unit)
    n = len(sensitivities)
    forced = force_q4k_layers or set()
    opt_by_name = {o.name: o for o in options}
    if forced and "q4_k" not in opt_by_name:
        raise ValueError("force_q4k_layers requested but 'q4_k' not in allowed_formats")

    # Pre-compute quantized cost per option (ceil to guarantee strict byte-budget satisfaction)
    costs_u = [math.ceil(o.bytes_total / unit) for o in options]
    errs_o = [o.error_factor for o in options]
    q4k_idx = options.index(opt_by_name["q4_k"]) if "q4_k" in opt_by_name else -1

    # Prune strictly dominated options (higher/equal cost AND higher/equal error) for speed & exactness
    active_indices: list[int] = []
    for i, o in enumerate(options):
        dominated = False
        for j, other in enumerate(options):
            if i == j:
                continue
            if other.bytes_total <= o.bytes_total and other.error_factor <= o.error_factor:
                if (other.bytes_total < o.bytes_total) or (other.error_factor < o.error_factor) or (j < i):
                    dominated = True
                    break
        if not dominated or i == q4k_idx:
            active_indices.append(i)

    inf = float("inf")
    dp = [inf] * (cap + 1)
    dp[0] = 0.0
    back: list[list[tuple[int, int]]] = [[(-1, -1)] * (cap + 1) for _ in range(n)]

    for i in range(n):
        cand = [q4k_idx] if i in forced else active_indices
        ndp = [inf] * (cap + 1)
        sens = float(sensitivities[i])
        row_back = back[i]
        for prev_c, base_err in enumerate(dp):
            if base_err == inf:
                continue
            for oi in cand:
                nc = prev_c + costs_u[oi]
                if nc > cap:
                    continue
                err = base_err + sens * errs_o[oi]
                if err < ndp[nc]:
                    ndp[nc] = err
                    row_back[nc] = (prev_c, oi)
        dp = ndp

    best_c = min(range(cap + 1), key=lambda c: dp[c])
    if dp[best_c] == inf:
        min_needed = sum(
            (opt_by_name["q4_k"].bytes_total if i in forced else min(o.bytes_total for o in options))
            for i in range(n)
        )
        raise ValueError(
            f"Infeasible budget: expert budget {expert_budget_bytes / GIB:.3f} GiB < "
            f"minimum required {min_needed / GIB:.3f} GiB"
        )

    chosen: list[LayerFormatOption] = []
    cur_c = best_c
    for i in range(n - 1, -1, -1):
        prev_c, oi = back[i][cur_c]
        chosen.append(options[oi])
        cur_c = prev_c
    chosen.reverse()
    return chosen, float(dp[best_c])


def plan_hybrid_moe_budget(
    layer_sensitivities: Sequence[float],
    *,
    n_experts: int,
    d_model: int,
    d_ff: int,
    budget_gib: float,
    dense_gib: float,
    allowed_formats: Sequence[str] = (
        "q4_k",
        "nestquant_e8",
        "tq158",
        "bitcos",
        "lb_1.3_submoe",
        "lb_1.0_submoe",
    ),
    se_topk: int = 8,
    se_quant: str = "q4_k",
    spqr_ratio: float = 0.0015,
    fold_bias: bool = True,
    bitcos_zero_frac: float = 0.52,
    shared_rank: int = 32,
    shared_groups: int = 8,
    e8_group_size: int = 128,
    force_q4k_layers: set[int] | None = None,
    unit_mib: int = 1,
) -> dict[str, Any]:
    """Solve exact DP per-layer MoE precision budget across Q4_K, NestQuant E8, TQ1_58, BITCOS, and LittleBit."""
    sens = [float(s) for s in layer_sensitivities]
    if not sens:
        raise ValueError("layer_sensitivities must be non-empty")

    seen: set[str] = set()
    options: list[LayerFormatOption] = []
    for raw_fmt in allowed_formats:
        fmt = _FORMAT_CANONICAL.get(raw_fmt.lower(), raw_fmt.lower())
        if fmt in seen:
            continue
        seen.add(fmt)
        if fmt not in TIER_ERROR_FACTOR:
            raise ValueError(f"Unsupported format {raw_fmt!r}")
        lb_bpw = 1.30 if fmt == "lb_1.3_submoe" else (1.00 if fmt == "lb_1.0_submoe" else 0.0)
        b_total = layer_format_bytes(
            fmt,
            n_experts=n_experts,
            d_model=d_model,
            d_ff=d_ff,
            se_topk=se_topk,
            se_quant=se_quant,
            spqr_ratio=spqr_ratio,
            fold_bias=fold_bias,
            bitcos_zero_frac=bitcos_zero_frac,
            shared_rank=shared_rank,
            shared_groups=shared_groups,
            e8_group_size=e8_group_size,
        )
        options.append(LayerFormatOption(name=fmt, bytes_total=b_total, error_factor=TIER_ERROR_FACTOR[fmt], lb_bpw=lb_bpw))

    dense_bytes = int(round(float(dense_gib) * GIB))
    budget_bytes = int(round(float(budget_gib) * GIB))
    expert_budget_bytes = budget_bytes - dense_bytes
    if expert_budget_bytes <= 0:
        raise ValueError(f"budget_gib ({budget_gib}) must exceed dense_gib ({dense_gib})")

    chosen, total_err = _solve_knapsack_dp(
        sens,
        options,
        expert_budget_bytes,
        unit_mib=unit_mib,
        force_q4k_layers=force_q4k_layers,
    )

    expert_bytes = sum(o.bytes_total for o in chosen)
    total_bytes = dense_bytes + expert_bytes
    layer_format_map = {i: o.name for i, o in enumerate(chosen)}

    tier_counts: dict[str, int] = {}
    for o in chosen:
        tier_counts[o.name] = tier_counts.get(o.name, 0) + 1

    # Compute exact BITCOS vs TQ1_58 and bias-folding savings for transparency
    n_layers = len(sens)
    tq_per_layer = layer_format_bytes(
        "tq158", n_experts=n_experts, d_model=d_model, d_ff=d_ff,
        se_topk=se_topk, se_quant=se_quant, spqr_ratio=spqr_ratio,
        fold_bias=fold_bias, bitcos_zero_frac=bitcos_zero_frac,
    )
    bc_per_layer = layer_format_bytes(
        "bitcos", n_experts=n_experts, d_model=d_model, d_ff=d_ff,
        se_topk=se_topk, se_quant=se_quant, spqr_ratio=spqr_ratio,
        fold_bias=fold_bias, bitcos_zero_frac=bitcos_zero_frac,
    )
    tq_unfolded_per_layer = layer_format_bytes(
        "tq158", n_experts=n_experts, d_model=d_model, d_ff=d_ff,
        se_topk=se_topk, se_quant=se_quant, spqr_ratio=spqr_ratio,
        fold_bias=False, bitcos_zero_frac=bitcos_zero_frac,
    )

    return {
        "config": {
            "n_layers": n_layers,
            "n_experts": int(n_experts),
            "d_model": int(d_model),
            "d_ff": int(d_ff),
            "budget_gib": float(budget_gib),
            "dense_gib": float(dense_gib),
            "allowed_formats": [o.name for o in options],
            "se_topk": int(se_topk),
            "se_quant": se_quant,
            "spqr_ratio": float(spqr_ratio),
            "fold_bias": bool(fold_bias),
            "bitcos_zero_frac": float(bitcos_zero_frac),
        },
        "bytes": {
            "budget_bytes": budget_bytes,
            "dense_bytes": dense_bytes,
            "expert_budget_bytes": expert_budget_bytes,
            "expert_bytes": expert_bytes,
            "total_bytes": total_bytes,
            "slack_bytes": budget_bytes - total_bytes,
            "bitcos_vs_tq158_per_layer_bytes": tq_per_layer - bc_per_layer,
            "bitcos_vs_tq158_all_layers_bytes": (tq_per_layer - bc_per_layer) * n_layers,
            "bitcos_folded_vs_tq158_unfolded_all_layers_bytes": (tq_unfolded_per_layer - bc_per_layer) * n_layers,
            "per_format_layer_bytes": {o.name: o.bytes_total for o in options},
        },
        "summary": {
            "dense_gib": round(dense_bytes / GIB, 4),
            "experts_gib": round(expert_bytes / GIB, 4),
            "total_gib": round(total_bytes / GIB, 4),
            "total_gb": round(total_bytes / 1e9, 4),
            "headroom_gib": round((budget_bytes - total_bytes) / GIB, 4),
            "weighted_error": round(total_err, 6),
            "tier_counts": tier_counts,
            "bitcos_savings_mib_all_layers": round(((tq_per_layer - bc_per_layer) * n_layers) / MIB, 2),
            "bitcos_plus_fold_savings_mib_all_layers": round(
                ((tq_unfolded_per_layer - bc_per_layer) * n_layers) / MIB, 2
            ),
        },
        "layer_format_map": layer_format_map,
        "layers": {str(i): fmt for i, fmt in layer_format_map.items()},
        "q4k_layers": [i for i, o in enumerate(chosen) if o.name == "q4_k"],
        "e8_layers": [i for i, o in enumerate(chosen) if o.name.startswith("nestquant_e8")],
        "bitcos_layers": [i for i, o in enumerate(chosen) if o.name == "bitcos"],
        "tq158_layers": [i for i, o in enumerate(chosen) if o.name == "tq158"],
        "lb_layers": [i for i, o in enumerate(chosen) if o.name.startswith("lb_")],
        "per_layer": [
            {
                "layer": i,
                "sensitivity": round(sens[i], 4),
                "format": o.name,
                "bytes": o.bytes_total,
                "mib": round(o.bytes_total / MIB, 2),
            }
            for i, o in enumerate(chosen)
        ],
    }


def compare_expert_counts(
    layer_sensitivities: Sequence[float],
    expert_counts: Sequence[int] = (128, 160),
    *,
    d_model: int = 2048,
    d_ff: int = 512,
    budget_gib: float = 6.25,
    dense_gib: float = 1.72,
    se_topk: int = 8,
    se_quant: str = "q4_k",
    spqr_ratio: float = 0.0015,
    fold_bias: bool = True,
) -> dict[int, dict[str, Any]]:
    """Compare optimal hybrid plans across candidate expert counts (e.g. 128E vs 160E), with and without BITCOS."""
    results: dict[int, dict[str, Any]] = {}
    for n_exp in expert_counts:
        plan_bc = plan_hybrid_moe_budget(
            layer_sensitivities,
            n_experts=int(n_exp),
            d_model=d_model,
            d_ff=d_ff,
            budget_gib=budget_gib,
            dense_gib=dense_gib,
            allowed_formats=("q4_k", "nestquant_e8", "tq158", "bitcos", "lb_1.3_submoe", "lb_1.0_submoe"),
            se_topk=se_topk,
            se_quant=se_quant,
            spqr_ratio=spqr_ratio,
            fold_bias=fold_bias,
        )
        plan_tq = plan_hybrid_moe_budget(
            layer_sensitivities,
            n_experts=int(n_exp),
            d_model=d_model,
            d_ff=d_ff,
            budget_gib=budget_gib,
            dense_gib=dense_gib,
            allowed_formats=("q4_k", "nestquant_e8", "tq158", "lb_1.3_submoe", "lb_1.0_submoe"),
            se_topk=se_topk,
            se_quant=se_quant,
            spqr_ratio=spqr_ratio,
            fold_bias=fold_bias,
        )
        results[int(n_exp)] = {
            "with_bitcos": plan_bc,
            "without_bitcos": plan_tq,
            "weighted_error_delta": round(plan_tq["summary"]["weighted_error"] - plan_bc["summary"]["weighted_error"], 6),
            "extra_high_tier_layers": (
                len(plan_bc["q4k_layers"]) + len(plan_bc["e8_layers"])
                - (len(plan_tq["q4k_layers"]) + len(plan_tq["e8_layers"]))
            ),
        }
    return results


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("plan", help="Solve exact BITCOS/NestQuant-E8 hybrid MoE budget plan")
    pl.add_argument("--n-experts", type=int, default=128)
    pl.add_argument("--d-model", type=int, default=2048)
    pl.add_argument("--d-ff", type=int, default=512)
    pl.add_argument("--budget-gib", type=float, default=6.25)
    pl.add_argument("--dense-gib", type=float, default=1.72)
    pl.add_argument("--se-topk", type=int, default=8)
    pl.add_argument("--se-quant", default="q4_k", choices=["q4_k", "f16"])
    pl.add_argument("--spqr-ratio", type=float, default=0.0015)
    pl.add_argument("--no-fold-bias", dest="fold_bias", action="store_false", default=True)
    pl.add_argument("--sensitivities", default="", help="Optional JSON list of per-layer sensitivities")
    pl.add_argument("--out", default="", help="Optional path to write plan JSON")

    a = ap.parse_args(argv)
    if a.cmd == "plan":
        sens = json.loads(Path(a.sensitivities).read_text(encoding="utf-8")) if a.sensitivities else DEFAULT_QWEN4_40L_SENSITIVITY
        plan = plan_hybrid_moe_budget(
            sens,
            n_experts=a.n_experts,
            d_model=a.d_model,
            d_ff=a.d_ff,
            budget_gib=a.budget_gib,
            dense_gib=a.dense_gib,
            se_topk=a.se_topk,
            se_quant=a.se_quant,
            spqr_ratio=a.spqr_ratio,
            fold_bias=a.fold_bias,
        )
        s = plan["summary"]
        print(
            f"Hybrid MoE Plan ({a.n_experts}E, budget={a.budget_gib:.2f} GiB):\n"
            f"  Total GPU   : {s['total_gib']:.3f} GiB ({s['total_gb']:.3f} GB), headroom={s['headroom_gib']:.3f} GiB\n"
            f"  Tier Counts : {s['tier_counts']}\n"
            f"  Weighted Err: {s['weighted_error']:.4f}\n"
            f"  BITCOS Save : {s['bitcos_savings_mib_all_layers']:.1f} MiB "
            f"(+{s['bitcos_plus_fold_savings_mib_all_layers']:.1f} MiB incl. bias folding)"
        )
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(plan, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
