#!/usr/bin/env python3
"""Stage-3 On-Policy Rollout-Coupled Trainer: Assistant-Masked ChatML SFT + OPD + RLVR (GRPO / Dr. GRPO / DAPO).

Implements three unified post-quantization recovery & alignment modes for LittleBit / Llama models:
  1. `sft`  : Assistant-masked ChatML SFT with configurable `</think>` & `<|im_end|>` stop-token boost
              (zeroes system/user/pad prompt gradients and eliminates `<think>` rambling).
  2. `opd`  : On-Policy Distillation (GKD / Thinking Machines OPD) — samples rollouts from the live
              quantized student OR a running `llama-server` HTTP endpoint (`--server-url`),
              scores them with teacher logits/Top-K log-probs or a teacher endpoint (`--teacher-url`),
              and optimizes masked mode-seeking Reverse-KL, Generalized JSD, or Per-Token OPD Advantage
              together with optional FP32/BF16 Healing LoRA (`--healing-lora-rank`).
  3. `rlvr` : Critic-Free Reinforcement Learning with Verifiable Rewards supporting:
              - `grpo`    : Standard group-relative advantage `(r - mean) / (std + eps)`, symmetric clip
              - `dr_grpo` : Dr. GRPO (2025) — removes std bias (`r - mean`) and response-length bias
                            (constant token-budget normalization)
              - `dapo`    : DAPO (2025) — decoupled asymmetric clip-higher `[1 - 0.2, 1 + 0.28]`,
                            dynamic sampling (drops all-0 / all-1 zero-variance groups), token-level PG
              - Unbiased, non-negative Schulman K3 KL reference penalty `exp(log_ref - log_pi) - (log_ref - log_pi) - 1`
              - Safe isolated subprocess Python unit-test execution sandbox + math (`\\boxed{...}`) &
                JSON/tool-call schema verifiers + `</think>` / `<|im_end|>` format shaping.

CLI examples:
  python3 scripts/littlebit/stage3_onpolicy_rlvr.py --mode sft --stop-token-boost 3.0 ...
  python3 scripts/littlebit/stage3_onpolicy_rlvr.py --mode opd --opd-loss rkl --healing-lora-rank 16 --server-url http://127.0.0.1:8080 ...
  python3 scripts/littlebit/stage3_onpolicy_rlvr.py --mode rlvr --algo dapo --clip-low 0.2 --clip-high 0.28 --kl-beta 0.04 ...
"""
from __future__ import annotations

import argparse
import contextlib
import fractions
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 1. Assistant-Masked ChatML / Turn Loss Masking
# ============================================================================

def build_assistant_mask(
    token_ids: Sequence[int] | torch.Tensor,
    assistant_prefix_ids: Sequence[int],
    im_end_id: int,
    *,
    think_end_id: int = -1,
    stop_token_boost: float = 1.0,
    think_end_boost: float | None = None,
    pad_id: int = -1,
    shift_for_next_token: bool = False,
) -> torch.Tensor:
    """Build per-token float32 mask for ChatML conversations (`[T]` or `[B, T]`).

    Marks:
      - `0.0` on system, user, assistant-prefix, and pad tokens
      - `1.0` on assistant completion tokens (after `assistant_prefix_ids` through `im_end_id`)
      - `stop_token_boost` on `im_end_id` (`<|im_end|>`)
      - `think_end_boost` (defaults to `stop_token_boost`) on `think_end_id` (`</think>`)

    When `shift_for_next_token=True`, shifts left by 1 (`out[..., t] = raw[..., t + 1]`, last = `0.0`)
    so `out[..., t]` aligns with `logits[..., t, :]` predicting `token_ids[..., t + 1]`.
    """
    if isinstance(token_ids, torch.Tensor) and token_ids.ndim == 2:
        rows = [
            build_assistant_mask(
                row.tolist(),
                assistant_prefix_ids,
                im_end_id,
                think_end_id=think_end_id,
                stop_token_boost=stop_token_boost,
                think_end_boost=think_end_boost,
                pad_id=pad_id,
                shift_for_next_token=shift_for_next_token,
            )
            for row in token_ids
        ]
        return torch.stack(rows, dim=0).to(device=token_ids.device)

    ids = token_ids.tolist() if isinstance(token_ids, torch.Tensor) else list(token_ids)
    n = len(ids)
    prefix = list(assistant_prefix_ids)
    plen = len(prefix)
    raw = [0.0] * n
    if n == 0 or plen == 0 or plen > n:
        return torch.tensor(raw, dtype=torch.float32)

    stop_w = max(0.0, float(stop_token_boost))
    think_w = float(think_end_boost) if (think_end_boost is not None and think_end_boost > 0.0) else stop_w

    i = 0
    while i + plen <= n:
        if ids[i : i + plen] == prefix:
            j = i + plen
            while j < n:
                tok = int(ids[j])
                if pad_id >= 0 and tok == pad_id:
                    break
                w = 1.0
                if think_end_id >= 0 and tok == think_end_id:
                    w *= think_w
                if im_end_id >= 0 and tok == im_end_id:
                    w *= stop_w
                    raw[j] = w
                    j += 1
                    break
                raw[j] = w
                j += 1
            i = j
        else:
            i += 1

    if shift_for_next_token:
        shifted = raw[1:] + [0.0]
        return torch.tensor(shifted, dtype=torch.float32)
    return torch.tensor(raw, dtype=torch.float32)


def assistant_masked_sft_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    assistant_mask: torch.Tensor,
    *,
    already_shifted: bool = False,
    normalizer: float | None = None,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Assistant-masked ChatML next-token cross-entropy loss.

    Args:
      logits:         `[B, T, V]` or `[T, V]`
      input_ids:      `[B, T]` or `[T]` (target IDs if `already_shifted=True`, else full sequence)
      assistant_mask: `[B, T]` or `[T]` float mask (`0` on prompt, `>= 1` on assistant/stop tokens)
      already_shifted: if `False`, aligns `logits[..., :-1, :]` with `input_ids[..., 1:]` and `assistant_mask[..., 1:]`
      normalizer:     optional fixed denominator (`None` -> `mask.sum().clamp_min(1e-6)`)
    """
    if logits.ndim == 2:
        logits = logits.unsqueeze(0)
        input_ids = input_ids.unsqueeze(0)
        assistant_mask = assistant_mask.unsqueeze(0)

    if already_shifted:
        pred_logits = logits
        targets = input_ids.long()
        mask = assistant_mask.float()
    else:
        pred_logits = logits[:, :-1, :]
        targets = input_ids[:, 1:].long()
        mask = assistant_mask[:, 1:].float()

    V = pred_logits.shape[-1]
    ce = F.cross_entropy(
        pred_logits.float().reshape(-1, V),
        targets.reshape(-1),
        reduction="none",
        label_smoothing=float(label_smoothing),
    )
    m_flat = mask.reshape(-1)
    denom = float(normalizer) if (normalizer is not None and normalizer > 0.0) else m_flat.sum().clamp_min(1e-6)
    return (ce * m_flat).sum() / denom


# ============================================================================
# 2. Healing LoRA Adapter (quantization recovery & low-rank Stage-3 tuning)
# ============================================================================

class HealingLoRALinear(nn.Module):
    """FP32/BF16 Healing LoRA wrapper: `y = base(x) + (alpha / rank) * B(A(x))`.

    `B` is zero-initialized so the wrapped module starts bit-exact with `base`.
    """

    def __init__(self, base: nn.Module, rank: int, alpha: float | None = None, freeze_base: bool = True):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"HealingLoRALinear rank must be > 0, got {rank}")
        if hasattr(base, "in_features") and hasattr(base, "out_features"):
            in_features = int(base.in_features)
            out_features = int(base.out_features)
        elif hasattr(base, "weight") and base.weight.ndim == 2:
            out_features, in_features = int(base.weight.shape[0]), int(base.weight.shape[1])
        else:
            raise TypeError(f"Cannot infer (in_features, out_features) from {type(base).__name__}")

        self.base = base
        self.in_features = in_features
        self.out_features = out_features
        self.rank = int(rank)
        self.alpha = float(alpha if alpha is not None else 2.0 * rank)
        self.scale = self.alpha / float(self.rank)
        self._disabled: bool = False

        if freeze_base:
            for p in self.base.parameters():
                p.requires_grad_(False)

        ref_param = next(base.parameters(), None)
        dev = ref_param.device if ref_param is not None else torch.device("cpu")
        dtype = torch.float32 if (ref_param is None or ref_param.dtype == torch.float32) else ref_param.dtype

        self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_features), device=dev, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.rank), device=dev, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if self._disabled:
            return y
        x_l = x.to(self.lora_A.dtype)
        delta = F.linear(F.linear(x_l, self.lora_A), self.lora_B) * self.scale
        return y + delta.to(y.dtype)

    @torch.no_grad()
    def merged_weight_fp32(self) -> torch.Tensor:
        """Return exact FP32 merged weight `base.weight + scale * (lora_B @ lora_A)`."""
        if not hasattr(self.base, "weight"):
            raise TypeError(f"Cannot compute merged weight for {type(self.base).__name__} without .weight")
        w = self.base.weight.detach().float()
        delta = (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scale
        return w + delta

    @torch.no_grad()
    def merge_into_base(self) -> nn.Module:
        """Fold `scale * (lora_B @ lora_A)` directly into `base.weight` when `base` is an `nn.Linear`."""
        if not isinstance(self.base, nn.Linear):
            raise TypeError(f"Cannot merge HealingLoRALinear into non-nn.Linear {type(self.base).__name__}")
        delta = (self.lora_B.float() @ self.lora_A.float()) * self.scale
        self.base.weight.data.add_(delta.to(self.base.weight.dtype))
        self.lora_B.data.zero_()
        return self.base


@contextlib.contextmanager
def disable_healing_lora(model: nn.Module):
    """Temporarily disable all `HealingLoRALinear` adapters in `model` for zero-copy reference forwards."""
    modules = [m for m in model.modules() if isinstance(m, HealingLoRALinear)]
    prev_states = [(m, getattr(m, "_disabled", False)) for m in modules]
    for m in modules:
        m._disabled = True
    try:
        yield model
    finally:
        for m, prev in prev_states:
            m._disabled = prev


def _is_router_module_name(name: str) -> bool:
    """Return True if a module path refers to an MoE router gate (`ffn_gate_inp`, `gate`, `router`)."""
    if not name:
        return False
    parts = name.split(".")
    last = parts[-1]
    return "ffn_gate_inp" in parts or last in ("gate", "router") or name.endswith("ffn_gate_inp")


def _is_router_param_name(name: str) -> bool:
    """Return True if a parameter name belongs to an MoE router gate (excluding dense SwiGLU `gate_proj`/`ffn_gate`)."""
    if not name:
        return False
    parts = name.split(".")
    if "lora_A" in parts or "lora_B" in parts:
        return False
    if "ffn_gate_inp" in parts or "ffn_gate_inp" in name:
        return True
    if len(parts) >= 2 and parts[-1] in ("weight", "bias", "e_score_correction_bias"):
        owner = parts[-2]
        if owner in ("gate", "router"):
            return True
        if owner == "base" and len(parts) >= 3 and parts[-3] in ("gate", "router"):
            return True
    return False


def collect_router_parameters(
    model: nn.Module,
    *,
    unfreeze: bool = True,
    extra_patterns: Sequence[str] | None = None,
) -> list[tuple[str, nn.Parameter]]:
    """Find MoE router gate parameters (`ffn_gate_inp`, `gate.weight`, `router.weight`) and unfreeze them.

    Returns deduplicated `(name, parameter)` pairs suitable for placing in a dedicated GEMQ
    router parameter group during Stage-3 OPD / RLVR training alongside Healing LoRA / scales.
    """
    matched: list[tuple[str, nn.Parameter]] = []
    seen_ids: set[int] = set()
    extras = tuple(extra_patterns) if extra_patterns else ()

    for name, param in model.named_parameters():
        if id(param) in seen_ids:
            continue
        is_router = _is_router_param_name(name) or any(pat in name for pat in extras)
        if not is_router:
            continue
        if unfreeze:
            param.requires_grad_(True)
        seen_ids.add(id(param))
        matched.append((name, param))
    return matched


def attach_healing_lora(
    model: nn.Module,
    rank: int,
    *,
    alpha: float | None = None,
    target_names: Sequence[str] | None = None,
    exclude_names: Sequence[str] | None = None,
    exclude_routers: bool = False,
    freeze_base: bool = True,
) -> list[tuple[str, HealingLoRALinear]]:
    """Wrap matching `nn.Linear` modules in `model` with `HealingLoRALinear`."""
    if rank <= 0:
        return []
    wrapped: list[tuple[str, HealingLoRALinear]] = []
    targets = tuple(target_names) if target_names else None
    excludes = tuple(exclude_names) if exclude_names else None

    for name, module in list(model.named_modules()):
        if not name or not isinstance(module, nn.Linear):
            continue
        if isinstance(module, HealingLoRALinear):
            continue
        if exclude_routers and _is_router_module_name(name):
            continue
        if excludes is not None and any(name.endswith(e) or e in name for e in excludes):
            continue
        if targets is not None and not any(name.endswith(t) or t in name for t in targets):
            continue
        parts = name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        hl = HealingLoRALinear(module, rank=rank, alpha=alpha, freeze_base=freeze_base)
        setattr(parent, parts[-1], hl)
        wrapped.append((name, hl))
    return wrapped


def merge_healing_lora(model: nn.Module) -> int:
    """Merge all `HealingLoRALinear` adapters back into their underlying `nn.Linear` layers."""
    count = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, HealingLoRALinear):
            continue
        base = module.merge_into_base()
        parts = name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], base)
        count += 1
    return count


# ============================================================================
# 3. On-Policy Distillation (GKD / Thinking Machines OPD)
# ============================================================================

def compute_opd_token_advantages(
    student_logp: torch.Tensor,
    teacher_logp: torch.Tensor,
) -> torch.Tensor:
    """Thinking Machines per-token On-Policy Distillation advantage:
       `A_t = log p_T(y_t | x, y_{<t}) - log p_S(y_t | x, y_{<t})`.
    """
    return teacher_logp.float() - student_logp.float()


def _masked_token_reduce(
    per_tok: torch.Tensor,
    token_mask: torch.Tensor | None,
    normalizer: float | None = None,
) -> torch.Tensor:
    if token_mask is None:
        if normalizer is not None and normalizer > 0.0:
            return per_tok.sum() / float(normalizer)
        return per_tok.mean()
    m = token_mask.float().reshape_as(per_tok)
    denom = float(normalizer) if (normalizer is not None and normalizer > 0.0) else m.sum().clamp_min(1e-6)
    return (per_tok * m).sum() / denom


# ============================================================================
# 3b. Step-Aware "Silver Bullet" Divergence-Step Localization
# ============================================================================

@dataclass
class SilverBulletLocalization:
    """Per-rollout divergence-step localization and normalized token weights."""

    weights: torch.Tensor              # [B, L] (or [L] for 1D input) float32, mean 1.0 over active tokens
    fork_positions: torch.Tensor       # [B] long (-1 when no divergence detected)
    fork_detected: torch.Tensor        # [B] bool
    think_loop_detected: torch.Tensor  # [B] bool
    per_token_kl: torch.Tensor         # [B, L] (or [L] for 1D input) float32
    fork_rate: float
    mean_fork_pos: float
    think_loop_rate: float


def _detect_think_loop_position(
    seq: Sequence[int],
    active: Sequence[bool],
    *,
    think_start_id: int = -1,
    think_end_id: int = -1,
    ngram: int = 3,
    min_repeats: int = 2,
) -> int:
    """Return earliest token index where an n-gram repeats inside a `<think>` branch, or `-1`."""
    if think_start_id < 0 and think_end_id < 0:
        return -1
    n = max(1, int(ngram))
    req = max(2, int(min_repeats))
    L = len(seq)
    if L < n:
        return -1

    # If the prompt already opened `<think>` (so only `</think>` appears in the completion),
    # treat positions before the first `</think>` as inside `<think>`.
    has_start = think_start_id >= 0 and any(int(seq[i]) == think_start_id and active[i] for i in range(L))
    has_end = think_end_id >= 0 and any(int(seq[i]) == think_end_id and active[i] for i in range(L))
    in_think = (not has_start) and has_end

    buf_toks: list[int] = []
    buf_pos: list[int] = []
    counts: dict[tuple[int, ...], int] = {}

    for t in range(L):
        if not active[t]:
            continue
        tok = int(seq[t])
        if think_start_id >= 0 and tok == think_start_id:
            in_think = True
            buf_toks.clear()
            buf_pos.clear()
            counts.clear()
            continue
        if think_end_id >= 0 and tok == think_end_id:
            in_think = False
            buf_toks.clear()
            buf_pos.clear()
            counts.clear()
            continue
        if not in_think:
            continue
        buf_toks.append(tok)
        buf_pos.append(t)
        if len(buf_toks) >= n:
            gram = tuple(buf_toks[-n:])
            c = counts.get(gram, 0) + 1
            counts[gram] = c
            if c >= req:
                return buf_pos[-n]
    return -1


@torch.no_grad()
def localize_divergence_steps(
    rollout_ids: torch.Tensor | Sequence[int] | Sequence[Sequence[int]],
    *,
    student_logits: torch.Tensor | None = None,
    teacher_logits: torch.Tensor | None = None,
    student_logprobs: torch.Tensor | None = None,
    teacher_logprobs: torch.Tensor | None = None,
    per_token_kl: torch.Tensor | None = None,
    token_mask: torch.Tensor | None = None,
    kl_thresh: float = 0.5,
    teacher_conf_thresh: float = 0.7,
    window: int | tuple[int, int] = 4,
    pre_ctx: int | None = None,
    post_ctx: int | None = None,
    silver_bullet_boost: float = 4.0,
    silver_bullet_base: float = 0.25,
    think_start_id: int = -1,
    think_end_id: int = -1,
    think_loop_ngram: int = 3,
    think_loop_repeats: int = 2,
    temperature: float = 1.0,
) -> SilverBulletLocalization:
    """Step-Aware 'Silver Bullet' divergence-step localization for OPD and RLVR rollouts.

    Detects per rollout the exact first fork/divergence step `t_div` where:
      1. Per-token `KL(p_teacher || p_student)` exceeds `kl_thresh`, OR
      2. Student and teacher argmax diverge while teacher confidence `max_v p_teacher(v) >= teacher_conf_thresh`, OR
      3. Student enters an overthinking token repetition loop inside `<think>...</think>`.

    Constructs step-aware token weights `w_silver[t]` applying `silver_bullet_boost` inside
    `[t_fork - pre_ctx, t_fork + post_ctx]` around each detected divergence / `<think>` fork point
    and `silver_bullet_base` elsewhere, normalized to mean `1.0` over active assistant tokens.
    """
    if rollout_ids is None:
        ref_t = (
            student_logits
            if student_logits is not None
            else student_logprobs
            if student_logprobs is not None
            else teacher_logits
            if teacher_logits is not None
            else teacher_logprobs
            if teacher_logprobs is not None
            else per_token_kl
        )
        if ref_t is None:
            raise ValueError("localize_divergence_steps requires rollout_ids or a logits/logprobs/kl tensor")
        dev = ref_t.device
        if ref_t.ndim == 1:
            was_1d = True
            B, L = 1, int(ref_t.shape[0])
        elif ref_t.ndim == 2 and (ref_t is per_token_kl or (student_logprobs is not None and student_logprobs.ndim == 2)):
            was_1d = False
            B, L = int(ref_t.shape[0]), int(ref_t.shape[1])
        elif ref_t.ndim == 2:
            was_1d = True
            B, L = 1, int(ref_t.shape[0])
        else:
            was_1d = False
            B, L = int(ref_t.shape[0]), int(ref_t.shape[1])
        ids_2d = None
    else:
        if isinstance(rollout_ids, torch.Tensor):
            ids_t = rollout_ids.detach().long()
            dev = ids_t.device
        else:
            ids_t = torch.tensor(rollout_ids, dtype=torch.long)
            dev = (
                student_logits.device
                if student_logits is not None
                else teacher_logits.device
                if teacher_logits is not None
                else per_token_kl.device
                if per_token_kl is not None
                else torch.device("cpu")
            )
            ids_t = ids_t.to(dev)

        was_1d = ids_t.ndim == 1
        if was_1d:
            ids_2d = ids_t.unsqueeze(0)
        elif ids_t.ndim == 2:
            ids_2d = ids_t
        else:
            raise ValueError(f"rollout_ids must be 1D [L] or 2D [B, L], got shape {tuple(ids_t.shape)}")

        B, L = ids_2d.shape

    if token_mask is not None:
        tm = token_mask.detach().float().to(dev)
        if tm.ndim == 1:
            tm = tm.unsqueeze(0)
        active = tm > 0.0
    else:
        active = torch.ones((B, L), dtype=torch.bool, device=dev)

    temp = max(float(temperature), 1e-4)
    eps = 1e-12
    argmax_fork = torch.zeros((B, L), dtype=torch.bool, device=dev)

    if per_token_kl is not None:
        kl = per_token_kl.detach().float().to(dev)
        if kl.ndim == 1:
            kl = kl.unsqueeze(0)
        kl = kl.clamp_min(0.0)
    elif student_logits is not None and teacher_logits is not None:
        sl = student_logits.detach().float().to(dev)
        tl = teacher_logits.detach().float().to(dev)
        if sl.ndim == 2:
            sl = sl.unsqueeze(0)
        if tl.ndim == 2:
            tl = tl.unsqueeze(0)
        if temp != 1.0:
            sl = sl / temp
            tl = tl / temp
        logp_s = F.log_softmax(sl, dim=-1)
        logp_t = F.log_softmax(tl, dim=-1)
        p_t = logp_t.exp()
        kl = torch.where(p_t > eps, p_t * (logp_t - logp_s), torch.zeros_like(p_t)).sum(dim=-1).clamp_min(0.0)
        t_conf, t_arg = p_t.max(dim=-1)
        s_arg = logp_s.argmax(dim=-1)
        argmax_fork = (s_arg != t_arg) & (t_conf >= float(teacher_conf_thresh))
    elif student_logprobs is not None and teacher_logprobs is not None:
        slp = student_logprobs.detach().float().to(dev)
        tlp = teacher_logprobs.detach().float().to(dev)
        if slp.ndim == 3 or (was_1d and slp.ndim == 2):
            if slp.ndim == 2:
                slp = slp.unsqueeze(0)
            if tlp.ndim == 2:
                tlp = tlp.unsqueeze(0)
            p_t = tlp.exp()
            kl = torch.where(p_t > eps, p_t * (tlp - slp), torch.zeros_like(p_t)).sum(dim=-1).clamp_min(0.0)
            t_conf, t_arg = p_t.max(dim=-1)
            s_arg = slp.argmax(dim=-1)
            argmax_fork = (s_arg != t_arg) & (t_conf >= float(teacher_conf_thresh))
        else:
            if slp.ndim == 1:
                slp = slp.unsqueeze(0)
            if tlp.ndim == 1:
                tlp = tlp.unsqueeze(0)
            kl = schulman_k3_kl(slp, tlp).clamp_min(0.0)
    else:
        kl = torch.zeros((B, L), dtype=torch.float32, device=dev)

    if isinstance(window, (tuple, list)):
        win_pre, win_post = int(window[0]), int(window[1])
    else:
        win_pre = win_post = int(window)
    pre = max(0, int(pre_ctx if pre_ctx is not None else win_pre))
    post = max(0, int(post_ctx if post_ctx is not None else win_post))

    boost_w = max(1e-6, float(silver_bullet_boost))
    base_w = max(1e-6, float(silver_bullet_base))
    thresh = float(kl_thresh)

    dist_fork = active & ((kl > thresh) | argmax_fork)

    weights = torch.zeros((B, L), dtype=torch.float32, device=dev)
    fork_positions = torch.full((B,), -1, dtype=torch.long, device=dev)
    fork_detected = torch.zeros((B,), dtype=torch.bool, device=dev)
    think_loop_detected = torch.zeros((B,), dtype=torch.bool, device=dev)

    ids_cpu = ids_2d.cpu().tolist() if ids_2d is not None else None
    act_cpu = active.cpu().tolist()
    dist_cpu = dist_fork.cpu().tolist()

    for b in range(B):
        t_dist = -1
        for t in range(L):
            if dist_cpu[b][t]:
                t_dist = t
                break
        t_loop = (
            _detect_think_loop_position(
                ids_cpu[b],
                act_cpu[b],
                think_start_id=think_start_id,
                think_end_id=think_end_id,
                ngram=think_loop_ngram,
                min_repeats=think_loop_repeats,
            )
            if ids_cpu is not None
            else -1
        )
        if t_loop >= 0:
            think_loop_detected[b] = True

        fork_pts: list[int] = []
        if t_dist >= 0:
            fork_pts.append(t_dist)
        if t_loop >= 0 and t_loop != t_dist:
            fork_pts.append(t_loop)

        act_b = active[b]
        n_act = int(act_b.sum().item())
        if n_act == 0:
            continue

        if fork_pts:
            t_first = min(fork_pts)
            fork_positions[b] = t_first
            fork_detected[b] = True

            w_row = torch.where(act_b, torch.full((L,), base_w, device=dev), torch.zeros(L, device=dev))
            for fp in fork_pts:
                lo = max(0, fp - pre)
                hi = min(L, fp + post + 1)
                win_mask = torch.zeros(L, dtype=torch.bool, device=dev)
                win_mask[lo:hi] = True
                w_row = torch.where(win_mask & act_b, torch.full((L,), boost_w, device=dev), w_row)

            w_sum = w_row[act_b].sum().clamp_min(1e-12)
            w_row = torch.where(act_b, w_row * (float(n_act) / w_sum), torch.zeros_like(w_row))
            weights[b] = w_row
        else:
            weights[b] = act_b.float()

    fork_rate = float(fork_detected.float().mean().item()) if B > 0 else 0.0
    if bool(fork_detected.any().item()):
        mean_fork_pos = float(fork_positions[fork_detected].float().mean().item())
    else:
        mean_fork_pos = -1.0
    think_loop_rate = float(think_loop_detected.float().mean().item()) if B > 0 else 0.0

    out_weights = weights.squeeze(0) if was_1d else weights
    out_kl = kl.squeeze(0) if was_1d else kl
    return SilverBulletLocalization(
        weights=out_weights,
        fork_positions=fork_positions,
        fork_detected=fork_detected,
        think_loop_detected=think_loop_detected,
        per_token_kl=out_kl,
        fork_rate=fork_rate,
        mean_fork_pos=mean_fork_pos,
        think_loop_rate=think_loop_rate,
    )


def combine_teacher_logprobs(
    teacher_logprobs_list: Sequence[torch.Tensor],
    weights: Sequence[float] | torch.Tensor | None = None,
    *,
    mode: str = "mixture",
    inputs_are_logits: bool = False,
    temperature: float = 1.0,
    renormalize: bool = True,
) -> torch.Tensor:
    """Combine multiple teachers' log-probabilities (or logits) into a single ensemble distribution.

    Enables joint scoring by heterogeneous teachers (e.g., GLM-5.3 FP8 + Qwen3-Coder / DeepSeek).

    Args:
      teacher_logprobs_list: Non-empty sequence of tensors with identical shape (`[..., V]` or `[B, L]`).
      weights: Optional non-negative weights of length `M` (defaults to uniform `1/M`).
      mode:
        - `"mixture"` (default): Log-sum-exp probability mixture `log(sum_m w_m * exp(logp_m))`.
          Preserves exact normalization (`sum_v exp(out) == 1`) and supports both full-vocab
          and per-token scalar log-probs.
        - `"geometric"`: Weighted geometric mean / Product-of-Experts `sum_m w_m * logp_m`,
          re-normalized with `log_softmax(..., dim=-1)` when `renormalize=True` and `ndim >= 1`
          (for full-vocab tensors).
      inputs_are_logits: If `True`, applies `F.log_softmax(t / temperature, dim=-1)` to each input first.
      temperature: Softmax temperature used when `inputs_are_logits=True`.
      renormalize: Whether `"geometric"` mode re-normalizes over the last dimension via `log_softmax`.
    """
    if not teacher_logprobs_list:
        raise ValueError("combine_teacher_logprobs requires at least one teacher tensor")

    M = len(teacher_logprobs_list)
    ref = teacher_logprobs_list[0]
    dev = ref.device
    shape = ref.shape
    temp = max(float(temperature), 1e-4)

    lps: list[torch.Tensor] = []
    for idx, t in enumerate(teacher_logprobs_list):
        if t.shape != shape:
            raise ValueError(f"Teacher {idx} shape {tuple(t.shape)} does not match teacher 0 shape {tuple(shape)}")
        tf = t.detach().float().to(dev)
        if inputs_are_logits:
            tf = F.log_softmax(tf / temp if temp != 1.0 else tf, dim=-1)
        lps.append(tf)

    if weights is None:
        w = torch.full((M,), 1.0 / float(M), dtype=torch.float32, device=dev)
    else:
        w = (
            weights.detach().float().to(dev).reshape(-1)
            if isinstance(weights, torch.Tensor)
            else torch.tensor(list(weights), dtype=torch.float32, device=dev)
        )
        if w.numel() != M:
            raise ValueError(f"Expected {M} teacher weights, got {w.numel()}")
        if bool((w < 0.0).any().item()):
            raise ValueError("Teacher weights must be non-negative")
        w_sum = float(w.sum().item())
        if w_sum <= 0.0:
            raise ValueError("Teacher weights must have a positive sum")
        w = w / w_sum

    if M == 1:
        return F.log_softmax(lps[0], dim=-1) if (mode == "geometric" and renormalize and inputs_are_logits) else lps[0]

    stacked = torch.stack(lps, dim=0)  # [M, ...]
    view_shape = (M,) + (1,) * len(shape)

    if mode == "mixture":
        # Mask out zero-weight teachers to avoid log(0) -> -inf + (-inf) edge cases
        pos_mask = w > 0.0
        w_pos = w[pos_mask]
        s_pos = stacked[pos_mask]
        log_w = torch.log(w_pos).view((w_pos.numel(),) + (1,) * len(shape))
        return torch.logsumexp(s_pos + log_w, dim=0)

    if mode == "geometric":
        weighted = (stacked * w.view(view_shape)).sum(dim=0)
        if renormalize and weighted.ndim >= 1:
            return F.log_softmax(weighted, dim=-1)
        return weighted

    raise ValueError(f"Unknown teacher ensemble mode {mode!r}; expected 'mixture' or 'geometric'")


def compute_opdvr_reward_gates(
    rewards: Sequence[float] | torch.Tensor,
    *,
    pass_threshold: float = 0.5,
    pass_weight: float = 2.0,
    fail_weight: float = 0.5,
    adv_scale: float = 0.25,
    gate_min: float = 0.0,
    gate_max: float = 4.0,
    normalize: bool = True,
) -> torch.Tensor:
    """Compute per-trajectory OPDVR reward gates modulating token-level Reverse-KL.

    Boosts Reverse-KL distillation on verified-pass (`reward >= pass_threshold`) trajectories
    and modulates smoothly by group-standardized advantage when `adv_scale != 0.0`.
    """
    r = (
        rewards.detach().float().reshape(-1)
        if isinstance(rewards, torch.Tensor)
        else torch.tensor(list(rewards), dtype=torch.float32)
    )
    if r.numel() == 0:
        return torch.zeros(0, dtype=torch.float32, device=r.device)

    passed = r >= float(pass_threshold)
    gates = torch.where(
        passed,
        torch.full_like(r, float(pass_weight)),
        torch.full_like(r, float(fail_weight)),
    )
    if adv_scale != 0.0 and r.numel() > 1:
        std_r = float(r.std(unbiased=False).item())
        if std_r > 1e-6:
            adv = (r - r.mean()) / (std_r + 1e-6)
            mod = torch.clamp(1.0 + float(adv_scale) * adv, min=max(0.0, float(gate_min)), max=float(gate_max))
            gates = gates * mod

    gates = gates.clamp(min=max(0.0, float(gate_min)), max=float(gate_max))
    if normalize:
        mean_g = gates.mean()
        if float(mean_g.item()) > 1e-8:
            gates = gates / mean_g
    return gates


def opdvr_reward_gated_rkl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor | None = None,
    *,
    teacher_logprobs: torch.Tensor | None = None,
    rewards: Sequence[float] | torch.Tensor,
    token_mask: torch.Tensor | None = None,
    rollout_ids: torch.Tensor | None = None,
    silver_bullet: bool = False,
    silver_bullet_weights: torch.Tensor | None = None,
    silver_bullet_kl_thresh: float = 0.5,
    silver_bullet_window: int | tuple[int, int] = 4,
    silver_bullet_boost: float = 4.0,
    silver_bullet_base: float = 0.25,
    think_start_id: int = -1,
    think_end_id: int = -1,
    pass_threshold: float = 0.5,
    pass_weight: float = 2.0,
    fail_weight: float = 0.5,
    adv_scale: float = 0.25,
    gate_min: float = 0.0,
    gate_max: float = 4.0,
    normalize_gates: bool = True,
    temperature: float = 1.0,
    normalizer: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """OPDVR Reward-Gated Reverse-KL loss: `E_t [ g(r_i) * w_silver[i, t] * KL(p_student || p_teacher) ]`.

    Gates mode-seeking Reverse-KL by verifiable execution rewards so verified-pass and
    fork-corrected trajectories drive sharper student alignment toward the teacher (or
    multi-teacher ensemble via `teacher_logprobs=combine_teacher_logprobs(...)`).
    """
    if student_logits.ndim == 2:
        student_logits = student_logits.unsqueeze(0)
        if teacher_logits is not None and teacher_logits.ndim == 2:
            teacher_logits = teacher_logits.unsqueeze(0)
        if teacher_logprobs is not None and teacher_logprobs.ndim == 2:
            teacher_logprobs = teacher_logprobs.unsqueeze(0)
        if token_mask is not None and token_mask.ndim == 1:
            token_mask = token_mask.unsqueeze(0)
        if rollout_ids is not None and rollout_ids.ndim == 1:
            rollout_ids = rollout_ids.unsqueeze(0)

    G, L, _ = student_logits.shape
    dev = student_logits.device
    temp = max(float(temperature), 1e-4)
    eps = 1e-12

    zs = student_logits.float() / temp if temp != 1.0 else student_logits.float()
    logp_s = F.log_softmax(zs, dim=-1)
    p_s = logp_s.exp()

    if teacher_logprobs is not None:
        logp_t = teacher_logprobs.detach().float().to(dev)
    elif teacher_logits is not None:
        zt = teacher_logits.detach().float().to(dev)
        logp_t = F.log_softmax(zt / temp if temp != 1.0 else zt, dim=-1)
    else:
        raise ValueError("opdvr_reward_gated_rkl_loss requires teacher_logits or teacher_logprobs")

    p_t = logp_t.exp()
    lp_t_safe = torch.log(p_t.clamp_min(eps))
    per_tok_rkl = torch.where(p_s > eps, p_s * (logp_s - lp_t_safe), torch.zeros_like(p_s)).sum(dim=-1)

    r_t = (
        rewards.detach().float().to(dev).reshape(-1)
        if isinstance(rewards, torch.Tensor)
        else torch.tensor(list(rewards), dtype=torch.float32, device=dev)
    )
    if r_t.numel() != G:
        raise ValueError(f"Expected {G} rewards matching batch dim, got {r_t.numel()}")

    gates = compute_opdvr_reward_gates(
        r_t,
        pass_threshold=pass_threshold,
        pass_weight=pass_weight,
        fail_weight=fail_weight,
        adv_scale=adv_scale,
        gate_min=gate_min,
        gate_max=gate_max,
        normalize=normalize_gates,
    ).to(dev)

    base_mask = token_mask.float().to(dev) if token_mask is not None else torch.ones((G, L), dtype=torch.float32, device=dev)
    sb_w: torch.Tensor | None = None
    if silver_bullet_weights is not None:
        sb_w = silver_bullet_weights.detach().float().to(dev).reshape(G, L)
    elif silver_bullet:
        sb_loc = localize_divergence_steps(
            rollout_ids,
            student_logprobs=logp_s.detach(),
            teacher_logprobs=logp_t.detach(),
            token_mask=base_mask,
            kl_thresh=silver_bullet_kl_thresh,
            window=silver_bullet_window,
            silver_bullet_boost=silver_bullet_boost,
            silver_bullet_base=silver_bullet_base,
            think_start_id=think_start_id,
            think_end_id=think_end_id,
            temperature=temperature,
        )
        sb_w = sb_loc.weights.detach().to(dev).reshape(G, L)

    eff_mask = base_mask * gates.unsqueeze(-1)
    if sb_w is not None:
        eff_mask = eff_mask * sb_w

    # Normalize by base token mass (or explicit normalizer) so per-trajectory reward gates directly
    # modulate gradient strength between verified-pass and failed trajectories.
    if normalizer is not None and normalizer > 0.0:
        denom = float(normalizer)
    else:
        denom = base_mask.sum().clamp_min(1e-6)
    loss = (per_tok_rkl * eff_mask).sum() / denom
    if temp != 1.0:
        loss = loss * (temp * temp)

    passed_mask = r_t >= float(pass_threshold)
    failed_mask = ~passed_mask
    metrics = {
        "rkl_loss": float(loss.detach().item()),
        "mean_reward": float(r_t.mean().item()),
        "pass_rate": float(passed_mask.float().mean().item()),
        "mean_gate": float(gates.mean().item()),
        "pass_gate_mean": float(gates[passed_mask].mean().item()) if bool(passed_mask.any().item()) else 0.0,
        "fail_gate_mean": float(gates[failed_mask].mean().item()) if bool(failed_mask.any().item()) else 0.0,
    }
    return loss, metrics


@torch.no_grad()
def dq_opd_margin_gate(
    student_logprobs: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    *,
    preserve_weight: float = 0.0,
    min_teacher_margin: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Direction-Guided Quantization-Aware OPD (DQ-OPD) per-token gate.

    Given student and teacher log-probabilities (`[..., V]` full/Top-K+tail, or `[...]` scalar):
      - Identifies teacher's preferred token `t_best = argmax(lp_t)` and student's `s_best = argmax(lp_s)`.
      - Computes teacher preference margin `margin_t = lp_t_top1 - lp_t_top2` (>= 0).
      - When quantization *strengthens* the teacher's preferred token (`s_best == t_best` and
        `lp_s[t_best] >= lp_t[t_best]` and `margin_t >= min_teacher_margin`), assigns weight
        `preserve_weight` (default `0.0`); preference-weakening deviations receive full weight `1.0`.

    Returns `(gate, metrics)` where `gate` has shape `student_logprobs.shape[:-1]` (or `shape` for 1D/scalar).
    """
    lp_s = student_logprobs.detach().float()
    lp_t = teacher_logprobs.detach().float().to(lp_s.device)
    pw = max(0.0, float(preserve_weight))
    min_m = max(0.0, float(min_teacher_margin))

    if lp_s.ndim >= 2 and lp_s.shape == lp_t.shape and lp_s.shape[-1] >= 2:
        t_top2 = torch.topk(lp_t, k=2, dim=-1)
        margin_t = (t_top2.values[..., 0] - t_top2.values[..., 1]).clamp_min(0.0)
        t_best = t_top2.indices[..., 0]
        s_best = lp_s.argmax(dim=-1)
        lp_t_best = t_top2.values[..., 0]
        lp_s_best = lp_s.gather(-1, t_best.unsqueeze(-1)).squeeze(-1)
        strengthened = (s_best == t_best) & (lp_s_best >= lp_t_best) & (margin_t >= min_m)
        mean_margin = float(margin_t.mean().item()) if margin_t.numel() > 0 else 0.0
    else:
        strengthened = lp_s >= lp_t
        mean_margin = 0.0

    gate = torch.where(
        strengthened,
        torch.full_like(strengthened, pw, dtype=torch.float32),
        torch.ones_like(strengthened, dtype=torch.float32),
    )
    metrics = {
        "dq_opd_strengthened_frac": float(strengthened.float().mean().item()) if strengthened.numel() > 0 else 0.0,
        "dq_opd_mean_gate": float(gate.mean().item()) if gate.numel() > 0 else 1.0,
        "dq_opd_mean_margin": mean_margin,
    }
    return gate, metrics


@torch.no_grad()
def compute_eopd_fkl_alpha(
    teacher_logprobs: torch.Tensor,
    *,
    entropy_scale: float = 1.0,
    min_fkl: float = 0.0,
    max_fkl: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute per-token Entropy-Aware OPD (EOPD) Forward-KL blend weight `alpha_t in [min_fkl, max_fkl]`.

    Uses normalized teacher Shannon entropy `H_norm = H(p_t) / log(V) in [0, 1]`:
      `alpha_t = min_fkl + (max_fkl - min_fkl) * clamp(H_norm * entropy_scale, 0, 1)`
    so high-entropy planning tokens emphasize Forward-KL (`FKL(p_t || p_s)`) and low-entropy
    syntax/code tokens emphasize mode-seeking Reverse-KL (`RKL(p_s || p_t)`).
    """
    lp_t = teacher_logprobs.detach().float()
    p_t = lp_t.exp()
    eps = 1e-12
    ent = (-torch.where(p_t > eps, p_t * lp_t, torch.zeros_like(p_t)).sum(dim=-1)).clamp_min(0.0)
    vocab = max(2, int(lp_t.shape[-1]))
    h_norm = (ent / math.log(float(vocab))).clamp(0.0, 1.0)

    lo = max(0.0, min(1.0, float(min_fkl)))
    hi = max(lo, min(1.0, float(max_fkl)))
    scale = max(0.0, float(entropy_scale))
    alpha = lo + (hi - lo) * (h_norm * scale).clamp(0.0, 1.0)
    metrics = {
        "eopd_mean_alpha": float(alpha.mean().item()) if alpha.numel() > 0 else lo,
        "eopd_mean_entropy_norm": float(h_norm.mean().item()) if h_norm.numel() > 0 else 0.0,
    }
    return alpha, metrics


def opd_divergence_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor | None = None,
    *,
    teacher_logprobs: torch.Tensor | None = None,
    rollout_ids: torch.Tensor | None = None,
    teacher_topk_idx: torch.Tensor | None = None,
    teacher_topk_logp: torch.Tensor | None = None,
    old_student_logp: torch.Tensor | None = None,
    token_mask: torch.Tensor | None = None,
    loss_type: str = "rkl",
    jsd_beta: float = 0.5,
    temperature: float = 1.0,
    normalizer: float | None = None,
    silver_bullet: bool = False,
    silver_bullet_kl_thresh: float = 0.5,
    silver_bullet_window: int | tuple[int, int] = 4,
    silver_bullet_boost: float = 4.0,
    silver_bullet_base: float = 0.25,
    silver_bullet_weights: torch.Tensor | None = None,
    think_start_id: int = -1,
    think_end_id: int = -1,
    dq_opd: bool = False,
    dq_opd_preserve_weight: float = 0.0,
    dq_opd_min_margin: float = 0.0,
    eopd: bool = False,
    eopd_entropy_scale: float = 1.0,
    eopd_min_fkl: float = 0.0,
    eopd_max_fkl: float = 1.0,
) -> torch.Tensor:
    """Masked On-Policy Distillation loss (`rkl`, `jsd`, `fkl`/`kl`, or `token_adv`).

    Accepts either:
      - Full `teacher_logits` (`[..., V]`), OR
      - Pre-normalized `teacher_logprobs` (`[..., V]`, e.g., from `combine_teacher_logprobs`), OR
      - Sparse Top-K `teacher_topk_idx` (`[..., K]`) + `teacher_topk_logp` (`[..., K]`) with exact tail mass.

    For `loss_type="token_adv"` (Thinking Machines OPD):
      - Requires `rollout_ids` (`[...]`) and either `teacher_logits`, `teacher_logprobs`, or `teacher_topk_logp` at `rollout_ids`.
      - When `old_student_logp` is provided, optimizes `-sg(log p_T(y_t) - old_logp_S(y_t)) * log p_S(y_t)`.
      - Otherwise uses single-pass exact gradient-equivalent `0.5 * (log p_S(y_t) - sg(log p_T(y_t)))^2`
        whose gradient w.r.t. student parameters is identically `-(log p_T(y_t) - log p_S(y_t)) * grad log p_S(y_t)`.

    When `silver_bullet=True` (or `silver_bullet_weights` is provided), concentrates gradient mass
    onto localized divergence / `<think>` fork windows via `localize_divergence_steps`.
    """
    temp = max(float(temperature), 1e-4)
    zs = student_logits.float() / temp if temp != 1.0 else student_logits.float()
    logp_s = F.log_softmax(zs, dim=-1)
    eps = 1e-12

    eff_mask = token_mask
    if silver_bullet_weights is not None:
        sb_w = silver_bullet_weights.detach().float().to(student_logits.device)
        eff_mask = (eff_mask.float() * sb_w) if eff_mask is not None else sb_w
    elif silver_bullet and not (teacher_logits is None and teacher_logprobs is None and teacher_topk_idx is not None):
        if teacher_logprobs is not None:
            sb_loc = localize_divergence_steps(
                rollout_ids,
                student_logprobs=logp_s.detach(),
                teacher_logprobs=teacher_logprobs.detach(),
                token_mask=token_mask,
                kl_thresh=silver_bullet_kl_thresh,
                window=silver_bullet_window,
                silver_bullet_boost=silver_bullet_boost,
                silver_bullet_base=silver_bullet_base,
                think_start_id=think_start_id,
                think_end_id=think_end_id,
                temperature=temperature,
            )
        elif teacher_logits is not None:
            sb_loc = localize_divergence_steps(
                rollout_ids,
                student_logits=student_logits.detach(),
                teacher_logits=teacher_logits.detach(),
                token_mask=token_mask,
                kl_thresh=silver_bullet_kl_thresh,
                window=silver_bullet_window,
                silver_bullet_boost=silver_bullet_boost,
                silver_bullet_base=silver_bullet_base,
                think_start_id=think_start_id,
                think_end_id=think_end_id,
                temperature=temperature,
            )
        elif old_student_logp is not None and teacher_topk_logp is not None and teacher_topk_logp.shape == old_student_logp.shape:
            sb_loc = localize_divergence_steps(
                rollout_ids,
                student_logprobs=old_student_logp.detach(),
                teacher_logprobs=teacher_topk_logp.detach(),
                token_mask=token_mask,
                kl_thresh=silver_bullet_kl_thresh,
                window=silver_bullet_window,
                silver_bullet_boost=silver_bullet_boost,
                silver_bullet_base=silver_bullet_base,
                think_start_id=think_start_id,
                think_end_id=think_end_id,
                temperature=temperature,
            )
        else:
            sb_loc = localize_divergence_steps(
                rollout_ids,
                student_logits=student_logits.detach(),
                token_mask=token_mask,
                kl_thresh=silver_bullet_kl_thresh,
                window=silver_bullet_window,
                silver_bullet_boost=silver_bullet_boost,
                silver_bullet_base=silver_bullet_base,
                think_start_id=think_start_id,
                think_end_id=think_end_id,
                temperature=temperature,
            )
        sb_w = sb_loc.weights.detach().to(student_logits.device)
        eff_mask = (eff_mask.float() * sb_w) if eff_mask is not None else sb_w

    if eopd and loss_type not in ("rkl", "eopd"):
        raise ValueError(
            f"eopd=True conflicts with loss_type={loss_type!r}; EOPD computes entropy-blended FKL/RKL, "
            "so use loss_type='eopd' or the default 'rkl'"
        )

    if loss_type in ("token_adv", "opd_adv"):
        if rollout_ids is None:
            raise ValueError("opd_divergence_loss(loss_type='token_adv') requires rollout_ids")
        y = rollout_ids.long().unsqueeze(-1)
        logp_s_y = logp_s.gather(-1, y).squeeze(-1)
        if teacher_logprobs is not None:
            logp_t_y = teacher_logprobs.detach().float().gather(-1, y).squeeze(-1)
        elif teacher_logits is not None:
            zt = teacher_logits.detach().float() / temp if temp != 1.0 else teacher_logits.detach().float()
            logp_t_y = F.log_softmax(zt, dim=-1).gather(-1, y).squeeze(-1)
        elif teacher_topk_logp is not None and teacher_topk_logp.shape == logp_s_y.shape:
            logp_t_y = teacher_topk_logp.detach().float()
        else:
            raise ValueError("token_adv requires teacher_logits, teacher_logprobs, or per-token teacher_topk_logp")

        if old_student_logp is not None:
            adv = (logp_t_y - old_student_logp.detach().float()).detach()
            per_tok = -adv * logp_s_y
        else:
            per_tok = 0.5 * (logp_s_y - logp_t_y.detach()).pow(2)
        if dq_opd:
            if teacher_logprobs is not None:
                dq_gate, _ = dq_opd_margin_gate(
                    logp_s.detach(), teacher_logprobs.detach(),
                    preserve_weight=dq_opd_preserve_weight, min_teacher_margin=dq_opd_min_margin,
                )
            elif teacher_logits is not None:
                zt_dq = teacher_logits.detach().float() / temp if temp != 1.0 else teacher_logits.detach().float()
                dq_gate, _ = dq_opd_margin_gate(
                    logp_s.detach(), F.log_softmax(zt_dq, dim=-1),
                    preserve_weight=dq_opd_preserve_weight, min_teacher_margin=dq_opd_min_margin,
                )
            else:
                preserve = logp_s_y.detach() >= logp_t_y.detach()
                dq_gate = torch.where(
                    preserve,
                    torch.full_like(logp_s_y, float(dq_opd_preserve_weight)),
                    torch.ones_like(logp_s_y),
                )
            per_tok = per_tok * dq_gate
        return _masked_token_reduce(per_tok, eff_mask, normalizer)

    if teacher_logprobs is not None:
        logp_t = teacher_logprobs.detach().float()
        p_s = logp_s.exp()
        p_t = logp_t.exp()
    elif teacher_logits is not None:
        zt = teacher_logits.detach().float() / temp if temp != 1.0 else teacher_logits.detach().float()
        logp_t = F.log_softmax(zt, dim=-1)
        p_s = logp_s.exp()
        p_t = logp_t.exp()
    elif teacher_topk_idx is not None and teacher_topk_logp is not None:
        idx = teacher_topk_idx.long()
        lp_s_top = logp_s.gather(-1, idx)
        p_s_top = lp_s_top.exp()
        p_s_tail = (1.0 - p_s_top.sum(dim=-1, keepdim=True)).clamp_min(1e-7)
        lp_s_tail = torch.log(p_s_tail)

        lp_t_top = teacher_topk_logp.detach().float()
        p_t_top = lp_t_top.exp()
        p_t_tail = (1.0 - p_t_top.sum(dim=-1, keepdim=True)).clamp_min(1e-7)
        lp_t_tail = torch.log(p_t_tail)

        p_s = torch.cat([p_s_top, p_s_tail], dim=-1)
        logp_s = torch.cat([lp_s_top, lp_s_tail], dim=-1)
        p_t = torch.cat([p_t_top, p_t_tail], dim=-1)
        logp_t = torch.cat([lp_t_top, lp_t_tail], dim=-1)
    else:
        raise ValueError("opd_divergence_loss requires either teacher_logits or (teacher_topk_idx, teacher_topk_logp)")

    use_eopd = bool(eopd) or (loss_type == "eopd")
    if use_eopd:
        lp_t_safe = torch.log(p_t.clamp_min(eps))
        rkl_tok = torch.where(p_s > eps, p_s * (logp_s - lp_t_safe), torch.zeros_like(p_s)).sum(dim=-1)
        fkl_tok = torch.where(p_t > eps, p_t * (logp_t - logp_s), torch.zeros_like(p_t)).sum(dim=-1)
        alpha_t, _ = compute_eopd_fkl_alpha(
            logp_t,
            entropy_scale=eopd_entropy_scale,
            min_fkl=eopd_min_fkl,
            max_fkl=eopd_max_fkl,
        )
        per_tok = alpha_t * fkl_tok + (1.0 - alpha_t) * rkl_tok
    elif loss_type == "rkl":
        lp_t_safe = torch.log(p_t.clamp_min(eps))
        per_tok = torch.where(p_s > eps, p_s * (logp_s - lp_t_safe), torch.zeros_like(p_s)).sum(dim=-1)
    elif loss_type == "jsd":
        b = max(1e-4, min(1.0 - 1e-4, float(jsd_beta)))
        m = (b * p_t + (1.0 - b) * p_s).clamp_min(eps)
        log_m = torch.log(m)
        kl_t = torch.where(p_t > eps, p_t * (logp_t - log_m), torch.zeros_like(p_t)).sum(dim=-1)
        kl_s = torch.where(p_s > eps, p_s * (logp_s - log_m), torch.zeros_like(p_s)).sum(dim=-1)
        per_tok = b * kl_t + (1.0 - b) * kl_s
    elif loss_type in ("fkl", "kl"):
        per_tok = torch.where(p_t > eps, p_t * (logp_t - logp_s), torch.zeros_like(p_t)).sum(dim=-1)
    else:
        raise ValueError(f"Unknown OPD loss_type {loss_type!r}; choose from ('rkl', 'jsd', 'fkl', 'kl', 'eopd', 'token_adv')")

    if dq_opd:
        dq_gate, _ = dq_opd_margin_gate(
            logp_s.detach(),
            logp_t.detach(),
            preserve_weight=dq_opd_preserve_weight,
            min_teacher_margin=dq_opd_min_margin,
        )
        per_tok = per_tok * dq_gate

    if silver_bullet and silver_bullet_weights is None and teacher_logits is None and teacher_logprobs is None and teacher_topk_idx is not None:
        sb_loc = localize_divergence_steps(
            rollout_ids,
            per_token_kl=per_tok.detach(),
            token_mask=token_mask,
            kl_thresh=silver_bullet_kl_thresh,
            window=silver_bullet_window,
            silver_bullet_boost=silver_bullet_boost,
            silver_bullet_base=silver_bullet_base,
            think_start_id=think_start_id,
            think_end_id=think_end_id,
            temperature=temperature,
        )
        sb_w = sb_loc.weights.detach().to(student_logits.device)
        eff_mask = (token_mask.float() * sb_w) if token_mask is not None else sb_w

    loss = _masked_token_reduce(per_tok, eff_mask, normalizer)
    if temp != 1.0:
        loss = loss * (temp * temp)
    return loss


compute_opd_loss = opd_divergence_loss


# ============================================================================
# 4. Critic-Free RLVR Engine (GRPO / Dr. GRPO / DAPO + Schulman K3 KL)
# ============================================================================

@dataclass
class GroupAdvantageResult:
    advantages: torch.Tensor  # [G] float32
    mean_reward: float
    std_reward: float
    min_reward: float
    max_reward: float
    skipped: bool


def compute_group_advantages(
    rewards: Sequence[float] | torch.Tensor,
    *,
    algo: str = "dr_grpo",
    adv_eps: float = 1e-6,
    dynamic_sampling: bool = True,
    dynamic_var_eps: float = 1e-6,
    adv_clip: float = 0.0,
) -> GroupAdvantageResult:
    """Compute group-relative advantages over `G` rollouts for one prompt.

    Algorithms:
      - `grpo`    : `(r_i - mean(r)) / (std(r) + adv_eps)`
      - `dr_grpo` : `r_i - mean(r)` (2025, removes difficulty/std bias!)
      - `dapo`    : `(r_i - mean(r)) / (std(r) + adv_eps)` + mandatory dynamic sampling filter
                    dropping zero-variance (all-0 or all-1) groups.
    """
    r = rewards.detach().float().reshape(-1) if isinstance(rewards, torch.Tensor) else torch.tensor(list(rewards), dtype=torch.float32)
    if r.numel() == 0:
        return GroupAdvantageResult(torch.zeros(0, dtype=torch.float32), 0.0, 0.0, 0.0, 0.0, True)

    mean_r = float(r.mean().item())
    std_r = float(r.std(unbiased=False).item())
    min_r = float(r.min().item())
    max_r = float(r.max().item())

    do_dynamic = (algo == "dapo") or bool(dynamic_sampling)
    if do_dynamic and (max_r - min_r) <= float(dynamic_var_eps):
        return GroupAdvantageResult(torch.zeros_like(r), mean_r, std_r, min_r, max_r, True)

    if algo == "dr_grpo":
        adv = r - mean_r
    elif algo in ("grpo", "dapo"):
        adv = (r - mean_r) / (std_r + float(adv_eps))
    else:
        raise ValueError(f"Unknown RLVR algo {algo!r}; expected 'grpo', 'dr_grpo', or 'dapo'")

    if adv_clip > 0.0:
        adv = adv.clamp(-float(adv_clip), float(adv_clip))
    return GroupAdvantageResult(adv, mean_r, std_r, min_r, max_r, False)


def schulman_k3_kl(
    log_pi: torch.Tensor,
    log_ref: torch.Tensor,
    *,
    delta_clip: float = 20.0,
) -> torch.Tensor:
    """Unbiased, non-negative Schulman K3 KL estimator per token:
       `exp(log_ref - log_pi) - (log_ref - log_pi) - 1`.
    """
    delta = (log_ref.float() - log_pi.float()).clamp(-float(delta_clip), float(delta_clip))
    return torch.expm1(delta) - delta


def rlvr_policy_loss(
    log_pi: torch.Tensor,
    old_log_pi: torch.Tensor | None,
    advantages: torch.Tensor,
    token_mask: torch.Tensor,
    *,
    ref_log_pi: torch.Tensor | None = None,
    algo: str = "dr_grpo",
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    kl_beta: float = 0.04,
    dr_grpo_max_len: int | None = None,
    opd_token_adv: torch.Tensor | None = None,
    opd_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable GRPO / Dr. GRPO / DAPO clipped surrogate + Schulman K3 KL penalty.

    Shapes:
      log_pi:     `[G, L]` (current policy token log-probabilities, requires_grad=True)
      old_log_pi: `[G, L]` (rollout behavior policy log-probs; `None` -> pure on-policy PG)
      advantages: `[G]` or `[G, L]` (group-relative advantages)
      token_mask: `[G, L]` (`0` on prompt/pad, `> 0` on completion/stop tokens)
      ref_log_pi: optional `[G, L]` frozen reference policy log-probs for K3 KL penalty

    Normalization by algorithm:
      - `grpo`    : per-sequence mean over valid tokens, then averaged over `G`
      - `dr_grpo` : constant token-budget `G * dr_grpo_max_len` (eliminates response-length bias!)
      - `dapo`    : token-level policy gradient normalized by total valid tokens `sum(token_mask)`
                    and asymmetric clip-higher `[1 - clip_low, 1 + clip_high]`.
    """
    if log_pi.ndim == 1:
        log_pi = log_pi.unsqueeze(0)
        token_mask = token_mask.unsqueeze(0)
        if old_log_pi is not None and old_log_pi.ndim == 1:
            old_log_pi = old_log_pi.unsqueeze(0)
        if ref_log_pi is not None and ref_log_pi.ndim == 1:
            ref_log_pi = ref_log_pi.unsqueeze(0)

    G, L = log_pi.shape
    mask = token_mask.float()
    adv = advantages.float()
    if adv.ndim == 1:
        adv = adv.unsqueeze(-1).expand(G, L)
    if opd_token_adv is not None and opd_weight != 0.0:
        adv = adv + float(opd_weight) * opd_token_adv.detach().float().reshape(G, L)

    eps_lo = max(0.0, float(clip_low))
    eps_hi = max(0.0, float(clip_high if algo == "dapo" else clip_low))
    r_lo = max(1e-4, 1.0 - eps_lo)
    r_hi = 1.0 + eps_hi

    if old_log_pi is not None:
        log_ratio = (log_pi.float() - old_log_pi.detach().float()).clamp(-20.0, 20.0)
        ratio = torch.exp(log_ratio)
        ratio_clipped = torch.clamp(ratio, r_lo, r_hi)
        surr1 = ratio * adv
        surr2 = ratio_clipped * adv
        pg_tok = -torch.minimum(surr1, surr2)
        with torch.no_grad():
            active = mask > 0.0
            n_act = active.sum().clamp_min(1)
            clipped = ((adv > 0.0) & (ratio > r_hi)) | ((adv < 0.0) & (ratio < r_lo))
            clip_frac = float((clipped & active).float().sum().item() / float(n_act.item()))
            mean_ratio = float((ratio * active.float()).sum().item() / float(n_act.item()))
    else:
        pg_tok = -(log_pi.float() * adv)
        clip_frac = 0.0
        mean_ratio = 1.0

    def _reduce(vals: torch.Tensor) -> torch.Tensor:
        if algo == "grpo":
            seq_den = mask.sum(dim=-1).clamp_min(1e-6)
            seq_means = (vals * mask).sum(dim=-1) / seq_den
            return seq_means.mean()
        if algo == "dr_grpo":
            l_const = float(dr_grpo_max_len if (dr_grpo_max_len is not None and dr_grpo_max_len > 0) else L)
            return (vals * mask).sum() / max(1.0, float(G) * l_const)
        if algo == "dapo":
            return (vals * mask).sum() / mask.sum().clamp_min(1e-6)
        raise ValueError(f"Unknown RLVR algo {algo!r}")

    pg_loss = _reduce(pg_tok)

    if kl_beta > 0.0 and ref_log_pi is not None:
        kl_tok = schulman_k3_kl(log_pi, ref_log_pi.detach())
        kl_loss = _reduce(kl_tok)
        total = pg_loss + float(kl_beta) * kl_loss
        kl_val = float(kl_loss.detach().item())
    else:
        total = pg_loss
        kl_val = 0.0

    metrics = {
        "loss": float(total.detach().item()),
        "pg_loss": float(pg_loss.detach().item()),
        "kl_loss": kl_val,
        "clip_frac": clip_frac,
        "mean_ratio": mean_ratio,
    }
    return total, metrics


# ============================================================================
# 5. Verifiers & Safe Subprocess Python Unit-Test Sandbox
# ============================================================================

@dataclass
class FormatConfig:
    require_think_close: bool = True
    require_im_end: bool = True
    think_bonus: float = 0.10
    im_end_bonus: float = 0.10
    unclosed_think_penalty: float = -0.25
    overlong_penalty: float = -0.20
    soft_max_chars: int = 0


@dataclass
class VerifyResult:
    reward: float
    correctness: float
    format_reward: float
    passed: bool
    extracted: str = ""
    reason: str = ""
    stdout: str = ""
    stderr: str = ""


def _strip_think_and_stop(text: str) -> str:
    out = text
    for close_tok in ("</think>", "<|content_text|>"):
        idx = out.rfind(close_tok)
        if idx != -1:
            out = out[idx + len(close_tok) :]
    for stop_tok in ("<|im_end|>", "<|content_model_end_sampling|>", "<|end_message|>"):
        eidx = out.find(stop_tok)
        if eidx != -1:
            out = out[:eidx]
    return out.strip()


def verify_format_and_stop(
    response: str,
    cfg: FormatConfig | None = None,
) -> tuple[float, str]:
    """Reward balanced `<think>...</think>` (or Inkling `<|content_thinking|>...<|content_text|>`) and clean stop token."""
    c = cfg or FormatConfig()
    score = 0.0
    notes: list[str] = []

    if c.require_think_close:
        t_open = response.find("<think>")
        t_close = response.find("</think>")
        if t_open == -1 and t_close == -1:
            t_open = response.find("<|content_thinking|>")
            t_close = response.find("<|content_text|>")
        if t_open != -1 and t_close == -1:
            score += c.unclosed_think_penalty
            notes.append("unclosed_think")
        elif t_close != -1 and (t_open == -1 or t_open < t_close):
            score += c.think_bonus
            notes.append("think_closed")

    if c.require_im_end:
        stop_tok = ""
        epos = -1
        for cand in ("<|im_end|>", "<|content_model_end_sampling|>", "<|end_message|>"):
            pos = response.find(cand)
            if pos != -1:
                epos = pos
                stop_tok = cand
                break
        if epos != -1:
            after = response[epos + len(stop_tok) :].strip()
            # Inkling may emit <|end_message|> immediately after <|content_model_end_sampling|> (or vice versa)
            for trailing_ok in ("<|end_message|>", "<|content_model_end_sampling|>"):
                after = after.replace(trailing_ok, "").strip()
            if not after:
                score += c.im_end_bonus
                notes.append("clean_im_end")
            else:
                notes.append("trailing_after_im_end")
        else:
            notes.append("missing_im_end")

    if c.soft_max_chars > 0 and len(response) > c.soft_max_chars:
        score += c.overlong_penalty
        notes.append("overlong")

    return float(score), ";".join(notes)


def extract_last_boxed(text: str) -> str:
    """Extract the contents of the last `\\boxed{...}` handling arbitrary nested braces."""
    key = "\\boxed{"
    pos = text.rfind(key)
    if pos == -1:
        return ""
    i = pos + len(key)
    depth = 1
    buf: list[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        i += 1
        if ch == "{":
            depth += 1
            buf.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                buf.append(ch)
        else:
            buf.append(ch)
    return "".join(buf).strip() if depth == 0 else ""


def _parse_numeric_expr(raw: str) -> float | None:
    s = raw.strip().strip("$").strip().rstrip(".")
    if not s:
        return None
    m_frac = re.fullmatch(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", s)
    if m_frac:
        num = _parse_numeric_expr(m_frac.group(1))
        den = _parse_numeric_expr(m_frac.group(2))
        if num is not None and den is not None and abs(den) > 1e-18:
            return num / den
        return None
    clean = s.replace(",", "").replace(" ", "")
    if "/" in clean and clean.count("/") == 1:
        try:
            return float(fractions.Fraction(clean))
        except (ValueError, ZeroDivisionError):
            pass
    try:
        v = float(clean)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def verify_math_answer(
    response: str,
    expected: str,
    *,
    num_tol: float = 1e-6,
    fmt_cfg: FormatConfig | None = None,
) -> VerifyResult:
    """Exact math verifier supporting `\\boxed{...}`, `#### <ans>`, fractions, and numeric tolerance."""
    visible = _strip_think_and_stop(response)
    extracted = extract_last_boxed(visible) or extract_last_boxed(response)
    if not extracted:
        m_hash = re.findall(r"####\s*([^\n]+)", visible)
        if m_hash:
            extracted = m_hash[-1].strip()
        else:
            nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?", visible)
            extracted = nums[-1].strip() if nums else ""

    exp_clean = expected.strip()
    matched = False
    if extracted and exp_clean:
        if extracted == exp_clean:
            matched = True
        else:
            vg = _parse_numeric_expr(extracted)
            ve = _parse_numeric_expr(exp_clean)
            if vg is not None and ve is not None:
                if abs(vg - ve) <= num_tol * max(1.0, abs(ve)):
                    matched = True

    fmt_r, fmt_note = (verify_format_and_stop(response, fmt_cfg) if fmt_cfg is not None else (0.0, ""))
    corr = 1.0 if matched else 0.0
    reason = "math_match" if matched else "math_mismatch"
    if fmt_note:
        reason = f"{reason}:{fmt_note}"
    return VerifyResult(
        reward=corr + fmt_r,
        correctness=corr,
        format_reward=fmt_r,
        passed=matched,
        extracted=extracted,
        reason=reason,
    )


def _extract_json_block(response: str) -> str:
    visible = _strip_think_and_stop(response)
    for start_tag, end_tag in (
        ("<zyphra_tool_call>", "</zyphra_tool_call>"),
        ("<tool_call>", "</tool_call>"),
        ("```json", "```"),
    ):
        a = visible.find(start_tag)
        if a != -1:
            b = visible.find(end_tag, a + len(start_tag))
            if b != -1:
                return visible[a + len(start_tag) : b].strip()
    # Balanced {...} scan
    start = visible.find("{")
    if start == -1:
        return ""
    depth = 0
    in_str = False
    esc = False
    for idx in range(start, len(visible)):
        ch = visible[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return visible[start : idx + 1]
    return ""


def verify_json_tool_call(
    response: str,
    *,
    expected_tool_name: str = "",
    required_arg_keys: Sequence[str] = (),
    expected_arg_values: dict[str, Any] | None = None,
    fmt_cfg: FormatConfig | None = None,
) -> VerifyResult:
    """Validate structured JSON tool calls (`<zyphra_tool_call>`, `<tool_call>`, fenced JSON, or object)."""
    extracted = _extract_json_block(response)
    passed = False
    reason = "no_json_found"

    if extracted:
        try:
            obj = json.loads(extracted)
        except json.JSONDecodeError as exc:
            obj = None
            reason = f"invalid_json:{exc.msg}"

        if isinstance(obj, dict):
            name_ok = (not expected_tool_name) or (obj.get("name") == expected_tool_name)
            args = obj.get("arguments", obj.get("parameters", obj))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = None
            if not isinstance(args, dict):
                reason = "arguments_not_object"
            elif not name_ok:
                reason = "tool_name_mismatch"
            elif not all(k in args for k in required_arg_keys):
                reason = "missing_required_arg"
            elif expected_arg_values and not all(args.get(k) == v for k, v in expected_arg_values.items()):
                reason = "arg_value_mismatch"
            else:
                passed = True
                reason = "tool_schema_ok"
        elif obj is not None:
            reason = "json_not_object"

    fmt_r, fmt_note = (verify_format_and_stop(response, fmt_cfg) if fmt_cfg is not None else (0.0, ""))
    corr = 1.0 if passed else 0.0
    if fmt_note:
        reason = f"{reason}:{fmt_note}"
    return VerifyResult(
        reward=corr + fmt_r,
        correctness=corr,
        format_reward=fmt_r,
        passed=passed,
        extracted=extracted,
        reason=reason,
    )


def extract_python_code(response: str) -> str:
    """Extract Python code block from markdown fences (stripping `<think>...</think>` first)."""
    visible = _strip_think_and_stop(response)
    fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", visible, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced[-1].strip()
    return visible.strip()


def verify_python_code(
    response: str,
    test_code: str,
    *,
    timeout_s: float = 3.0,
    memory_limit_mb: int = 0,
    fmt_cfg: FormatConfig | None = None,
) -> VerifyResult:
    """Execute candidate Python code + unit tests inside an isolated subprocess sandbox.

    Safely handles:
      - SyntaxError (detected fast via `compile()` before spawning)
      - AssertionError & runtime exceptions
      - Infinite loops (enforced via hard wall-clock `timeout_s` + process-group kill)
      - Resource caps (`RLIMIT_CPU`, `RLIMIT_AS`, `RLIMIT_FSIZE`) on POSIX systems
    """
    code = extract_python_code(response)
    fmt_r, fmt_note = (verify_format_and_stop(response, fmt_cfg) if fmt_cfg is not None else (0.0, ""))

    if not code:
        return VerifyResult(
            reward=fmt_r,
            correctness=0.0,
            format_reward=fmt_r,
            passed=False,
            extracted="",
            reason=f"empty_code:{fmt_note}" if fmt_note else "empty_code",
        )

    combined = f"{code}\n\n{test_code}\n"

    # Fast static syntax check before spawning a subprocess
    try:
        compile(combined, "<sandbox>", "exec")
    except SyntaxError as exc:
        reason = f"syntax_error:{exc.msg}"
        if fmt_note:
            reason = f"{reason}:{fmt_note}"
        return VerifyResult(
            reward=fmt_r,
            correctness=0.0,
            format_reward=fmt_r,
            passed=False,
            extracted=code,
            reason=reason,
            stderr=str(exc),
        )

    passed = False
    reason = "runtime_error"
    stdout = ""
    stderr = ""

    def _preexec() -> None:
        os.setsid()
        try:
            import resource

            cpu_lim = max(1, int(math.ceil(timeout_s)) + 1)
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_lim, cpu_lim))
            if memory_limit_mb > 0:
                mem_bytes = int(memory_limit_mb) * 1024 * 1024
                resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
            resource.setrlimit(resource.RLIMIT_FSIZE, (4 * 1024 * 1024, 4 * 1024 * 1024))
        except Exception:
            pass

    with tempfile.TemporaryDirectory(prefix="llama_rlvr_sbx_") as tmpdir:
        script_path = Path(tmpdir) / "solution_test.py"
        script_path.write_text(combined, encoding="utf-8")
        clean_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "HOME": tmpdir,
            "TMPDIR": tmpdir,
        }
        proc = subprocess.Popen(
            [sys.executable, "-I", str(script_path)],
            cwd=tmpdir,
            env=clean_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            preexec_fn=_preexec if os.name == "posix" else None,
        )
        try:
            stdout, stderr = proc.communicate(timeout=float(timeout_s))
            if proc.returncode == 0:
                passed = True
                reason = "tests_passed"
            else:
                if "AssertionError" in stderr:
                    reason = "assertion_failed"
                else:
                    reason = f"exit_code_{proc.returncode}"
        except subprocess.TimeoutExpired:
            try:
                if os.name == "posix":
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                else:
                    proc.kill()
            except ProcessLookupError:
                pass
            stdout, stderr = proc.communicate()
            reason = "timeout"

    corr = 1.0 if passed else 0.0
    if fmt_note:
        reason = f"{reason}:{fmt_note}"
    return VerifyResult(
        reward=corr + fmt_r,
        correctness=corr,
        format_reward=fmt_r,
        passed=passed,
        extracted=code,
        reason=reason,
        stdout=stdout[:2048],
        stderr=stderr[:2048],
    )


def verify_rollout(
    response: str,
    task: dict[str, Any],
    *,
    fmt_cfg: FormatConfig | None = None,
    timeout_s: float = 3.0,
) -> VerifyResult:
    """Unified verifier dispatcher for `code`/`python`, `math`, and `tool`/`json_tool` tasks."""
    kind = str(task.get("kind", "math")).lower()
    if kind in ("code", "python"):
        return verify_python_code(response, str(task.get("tests", "")), timeout_s=timeout_s, fmt_cfg=fmt_cfg)
    if kind in ("tool", "json_tool"):
        return verify_json_tool_call(
            response,
            expected_tool_name=str(task.get("expected_tool_name", "")),
            required_arg_keys=task.get("required_arg_keys", ()),
            expected_arg_values=task.get("expected_arg_values"),
            fmt_cfg=fmt_cfg,
        )
    return verify_math_answer(response, str(task.get("expected", "")), fmt_cfg=fmt_cfg)


# ============================================================================
# 6. Rollout Generators (Local Student & Live `llama-server` HTTP Client)
# ============================================================================

@dataclass
class Rollout:
    prompt: str
    completion: str
    prompt_ids: list[int] = field(default_factory=list)
    completion_ids: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    topk_ids: list[list[int]] = field(default_factory=list)
    topk_logprobs: list[list[float]] = field(default_factory=list)
    finish_reason: str = ""


class LlamaServerClient:
    """Minimal zero-dependency HTTP client for live `llama-server` rollout generation & teacher scoring."""

    def __init__(self, base_url: str, *, api_key: str = "", timeout_s: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = float(timeout_s)

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def generate_rollouts(
        self,
        prompt: str,
        *,
        n_rollouts: int = 4,
        max_tokens: int = 256,
        temperature: float = 0.8,
        top_p: float = 0.95,
        stop: Sequence[str] = ("<|im_end|>",),
        n_probs: int = 0,
        seed_base: int | None = None,
    ) -> list[Rollout]:
        """Sample `n_rollouts` completions from a running `llama-server` (`/completion` with OpenAI fallback)."""
        rollouts: list[Rollout] = []
        for idx in range(int(n_rollouts)):
            payload: dict[str, Any] = {
                "prompt": prompt,
                "n_predict": int(max_tokens),
                "temperature": float(temperature),
                "top_p": float(top_p),
                "stop": list(stop),
                "n_probs": int(n_probs),
                "stream": False,
            }
            if seed_base is not None:
                payload["seed"] = int(seed_base + idx)
            try:
                data = self._post_json("/completion", payload)
                content = str(data.get("content", ""))
                comp_ids: list[int] = []
                comp_lps: list[float] = []
                topk_ids: list[list[int]] = []
                topk_lps: list[list[float]] = []
                for entry in data.get("completion_probabilities", []) or []:
                    if "id" in entry:
                        comp_ids.append(int(entry["id"]))
                    lp = entry.get("logprob")
                    if lp is None and "prob" in entry:
                        lp = math.log(max(float(entry["prob"]), 1e-12))
                    if lp is not None:
                        comp_lps.append(float(lp))
                    probs_list = entry.get("probs") or entry.get("top_logprobs") or []
                    if probs_list:
                        t_ids = [int(p.get("id", -1)) for p in probs_list if "id" in p]
                        t_lps = [
                            float(p["logprob"]) if "logprob" in p else math.log(max(float(p.get("prob", 1e-12)), 1e-12))
                            for p in probs_list
                        ]
                        topk_ids.append(t_ids)
                        topk_lps.append(t_lps)
                finish = "stop" if data.get("stopped_eos") or data.get("stopped_word") else "length"
                rollouts.append(
                    Rollout(
                        prompt=prompt,
                        completion=content,
                        completion_ids=comp_ids,
                        logprobs=comp_lps,
                        topk_ids=topk_ids,
                        topk_logprobs=topk_lps,
                        finish_reason=finish,
                    )
                )
            except urllib.error.HTTPError:
                # Fallback to OpenAI-compatible /v1/completions
                oai = self._post_json(
                    "/v1/completions",
                    {
                        "prompt": prompt,
                        "max_tokens": int(max_tokens),
                        "temperature": float(temperature),
                        "top_p": float(top_p),
                        "stop": list(stop),
                    },
                )
                choice = (oai.get("choices") or [{}])[0]
                rollouts.append(
                    Rollout(
                        prompt=prompt,
                        completion=str(choice.get("text", "")),
                        finish_reason=str(choice.get("finish_reason", "")),
                    )
                )
        return rollouts

    def score_teacher_topk(
        self,
        full_prompt: str | Sequence[int],
        *,
        n_probs: int = 32,
    ) -> list[dict[str, Any]]:
        """Query a live teacher `llama-server` for per-token prompt log-probabilities."""
        prompt_val: str | list[int] = full_prompt if isinstance(full_prompt, str) else [int(t) for t in full_prompt]
        data = self._post_json(
            "/completion",
            {
                "prompt": prompt_val,
                "n_predict": 0,
                "n_probs": int(n_probs),
                "post_sampling_probs": False,
                "stream": False,
            },
        )
        return list(data.get("completion_probabilities", []) or data.get("prompt_probs", []) or [])

    def score_teacher_topk_tensors(
        self,
        full_ids: torch.Tensor,
        comp_len: int,
        *,
        tokenizer: Any = None,
        n_probs: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score `[G, P + L]` rollouts against a live teacher server, returning `(topk_idx, topk_logp)` `[G, L, K]`."""
        dev = full_ids.device
        G = int(full_ids.shape[0])
        L = int(comp_len)
        K = max(1, int(n_probs))
        idx_out = torch.zeros((G, L, K), dtype=torch.long)
        lp_out = torch.full((G, L, K), -100.0, dtype=torch.float32)

        for g in range(G):
            row_ids = full_ids[g].detach().cpu().tolist()
            prompt_payload: str | list[int] = (
                tokenizer.decode(row_ids, skip_special_tokens=False)
                if tokenizer is not None and hasattr(tokenizer, "decode")
                else row_ids
            )
            entries = self.score_teacher_topk(prompt_payload, n_probs=K)
            tail = entries[-L:] if len(entries) >= L else entries
            for t, entry in enumerate(tail):
                probs_list = entry.get("probs") or entry.get("top_logprobs") or []
                if probs_list:
                    for k_i, p in enumerate(probs_list[:K]):
                        if "id" in p:
                            idx_out[g, t, k_i] = int(p["id"])
                        if "logprob" in p:
                            lp_out[g, t, k_i] = float(p["logprob"])
                        elif "prob" in p:
                            lp_out[g, t, k_i] = math.log(max(float(p["prob"]), 1e-12))
                elif "id" in entry:
                    idx_out[g, t, 0] = int(entry["id"])
                    lp = entry.get("logprob")
                    if lp is None and "prob" in entry:
                        lp = math.log(max(float(entry["prob"]), 1e-12))
                    if lp is not None:
                        lp_out[g, t, 0] = float(lp)
        return idx_out.to(dev), lp_out.to(dev)


@torch.no_grad()
def sample_student_rollouts(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    *,
    group_size: int = 4,
    max_new_tokens: int = 32,
    temperature: float = 1.0,
    top_p: float = 1.0,
    eos_token_id: int = -1,
    pad_token_id: int = 0,
    stop_token_boost: float = 1.0,
    think_end_id: int = -1,
) -> dict[str, torch.Tensor]:
    """Autoregressively sample `group_size` on-policy rollouts from a local PyTorch student LM.

    Works with any model whose `model(input_ids)` returns logits `[B, T, V]` (or an object with `.logits`).
    Returns dict with:
      - `full_ids`:        `[G, P + L]` long
      - `completion_ids`:  `[G, L]` long
      - `old_logprobs`:    `[G, L]` float32 (exact behavior-policy log-probs of sampled tokens)
      - `completion_mask`: `[G, L]` float32 (`0` after EOS, `stop_token_boost` on EOS / `</think>`)
      - `prompt_len`:      int scalar tensor
    """
    was_training = model.training
    model.eval()

    if prompt_ids.ndim == 1:
        p = prompt_ids.unsqueeze(0)
    else:
        p = prompt_ids[:1]
    dev = next(model.parameters()).device
    cur = p.to(dev, dtype=torch.long).repeat(int(group_size), 1)
    G, P = cur.shape

    comp_ids = torch.full((G, max_new_tokens), int(pad_token_id), device=dev, dtype=torch.long)
    old_lp = torch.zeros((G, max_new_tokens), device=dev, dtype=torch.float32)
    comp_mask = torch.zeros((G, max_new_tokens), device=dev, dtype=torch.float32)
    finished = torch.zeros(G, device=dev, dtype=torch.bool)
    temp = max(float(temperature), 1e-4)

    for step in range(int(max_new_tokens)):
        out = model(cur)
        logits = out.logits if hasattr(out, "logits") else out
        next_logits = logits[:, -1, :].float()
        log_probs = F.log_softmax(next_logits, dim=-1)

        if temperature <= 0.0:
            tok = next_logits.argmax(dim=-1)
        else:
            samp_logits = next_logits / temp
            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(samp_logits, descending=True, dim=-1)
                cdf = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                drop = cdf > top_p
                drop[:, 1:] = drop[:, :-1].clone()
                drop[:, 0] = False
                sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
                probs_sorted = F.softmax(sorted_logits, dim=-1)
                sampled_rel = torch.multinomial(probs_sorted, num_samples=1).squeeze(-1)
                tok = sorted_idx.gather(-1, sampled_rel.unsqueeze(-1)).squeeze(-1)
            else:
                probs = F.softmax(samp_logits, dim=-1)
                tok = torch.multinomial(probs, num_samples=1).squeeze(-1)

        tok_lp = log_probs.gather(-1, tok.unsqueeze(-1)).squeeze(-1)
        active = ~finished
        tok_written = torch.where(active, tok, torch.full_like(tok, int(pad_token_id)))

        comp_ids[:, step] = tok_written
        old_lp[:, step] = torch.where(active, tok_lp, torch.zeros_like(tok_lp))

        step_w = active.float()
        if think_end_id >= 0:
            step_w = torch.where(active & (tok == think_end_id), step_w * float(stop_token_boost), step_w)
        if eos_token_id >= 0:
            is_eos = active & (tok == eos_token_id)
            step_w = torch.where(is_eos, step_w * float(stop_token_boost), step_w)
            finished = finished | is_eos
        comp_mask[:, step] = step_w

        cur = torch.cat([cur, tok_written.unsqueeze(-1)], dim=1)
        if bool(finished.all().item()):
            actual_l = step + 1
            comp_ids = comp_ids[:, :actual_l]
            old_lp = old_lp[:, :actual_l]
            comp_mask = comp_mask[:, :actual_l]
            break

    if was_training:
        model.train()

    return {
        "full_ids": cur,
        "completion_ids": comp_ids,
        "old_logprobs": old_lp,
        "completion_mask": comp_mask,
        "prompt_len": torch.tensor(P, dtype=torch.long),
    }


# ============================================================================
# 7. Stage-3 Unified Trainer (`sft` | `opd` | `rlvr`)
# ============================================================================

@dataclass
class Stage3Config:
    mode: str = "rlvr"            # "sft" | "opd" | "rlvr"
    algo: str = "dr_grpo"         # "grpo" | "dr_grpo" | "dapo"
    opd_loss: str = "rkl"         # "rkl" | "jsd" | "fkl" | "token_adv"
    jsd_beta: float = 0.5
    temperature: float = 1.0
    rollout_temperature: float = 1.0
    rollout_top_p: float = 0.95
    clip_low: float = 0.2
    clip_high: float = 0.28
    kl_beta: float = 0.04
    stop_token_boost: float = 2.0
    healing_lora_rank: int = 0
    healing_lora_targets: tuple[str, ...] | None = None
    group_size: int = 4
    max_new_tokens: int = 64
    dr_grpo_max_len: int | None = None
    dynamic_sampling: bool = True
    lr: float = 5e-5
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    eos_token_id: int = -1
    think_start_id: int = -1
    think_end_id: int = -1
    pad_token_id: int = 0
    server_url: str = ""
    teacher_url: str = ""
    # Step-Aware "Silver Bullet" divergence-step localization
    silver_bullet: bool = False
    silver_bullet_kl_thresh: float = 0.5
    silver_bullet_window: int = 4
    silver_bullet_boost: float = 4.0
    silver_bullet_base: float = 0.25
    # Joint MoE Router Retuning (GEMQ)
    train_routers: bool = False
    router_lr: float = 1e-5
    # OPDVR Reward-Gated Reverse-KL & Multi-Teacher Ensemble Scoring
    opdvr: bool = False
    opdvr_rkl_weight: float = 0.5
    opdvr_pass_threshold: float = 0.5
    opdvr_pass_weight: float = 2.0
    opdvr_fail_weight: float = 0.5
    opdvr_adv_scale: float = 0.25
    teacher_ensemble_mode: str = "mixture"  # "mixture" | "geometric"
    teacher_weights: tuple[float, ...] | None = None
    # Direction-Guided Quantization-Aware OPD (DQ-OPD)
    dq_opd: bool = False
    dq_opd_preserve_weight: float = 0.0
    dq_opd_min_margin: float = 0.0
    # Entropy-Aware OPD (EOPD)
    eopd: bool = False
    eopd_entropy_scale: float = 1.0
    eopd_min_fkl: float = 0.0
    eopd_max_fkl: float = 1.0
    # Zero-copy reference policy via disable_healing_lora(student) when ref_model is None
    zero_copy_ref: bool = True


def _forward_logits(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    out = model(input_ids)
    return out.logits if hasattr(out, "logits") else out


class Stage3OnPolicyTrainer:
    """Unified Stage-3 trainer for Assistant-Masked SFT, On-Policy Distillation, OPDVR, and RLVR."""

    def __init__(
        self,
        student: nn.Module,
        cfg: Stage3Config,
        *,
        teacher: nn.Module | None = None,
        teachers: Sequence[nn.Module] | None = None,
        teacher_weights: Sequence[float] | None = None,
        ref_model: nn.Module | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        tokenizer: Any = None,
    ):
        self.student = student
        self.tokenizer = tokenizer
        self.teachers: list[nn.Module] = list(teachers) if teachers is not None else ([teacher] if teacher is not None else [])
        self.teacher = self.teachers[0] if self.teachers else None
        self.teacher_weights: tuple[float, ...] | None = (
            tuple(float(w) for w in teacher_weights)
            if teacher_weights is not None
            else cfg.teacher_weights
        )
        self.ref_model = ref_model
        self.cfg = cfg

        self.healed_layers: list[tuple[str, HealingLoRALinear]] = []
        if cfg.healing_lora_rank > 0:
            self.healed_layers = attach_healing_lora(
                self.student,
                rank=cfg.healing_lora_rank,
                target_names=cfg.healing_lora_targets,
                exclude_routers=cfg.train_routers,
                freeze_base=True,
            )

        self.router_named_params: list[tuple[str, nn.Parameter]] = []
        if cfg.train_routers:
            self.router_named_params = collect_router_parameters(self.student, unfreeze=True)
        router_ids = {id(p) for _, p in self.router_named_params}

        for t_mod in self.teachers:
            t_mod.eval()
            for p in t_mod.parameters():
                p.requires_grad_(False)
        if self.ref_model is not None:
            self.ref_model.eval()
            for p in self.ref_model.parameters():
                p.requires_grad_(False)

        base_trainable = [p for p in self.student.parameters() if p.requires_grad and id(p) not in router_ids]
        router_trainable = [p for _, p in self.router_named_params]
        self.trainable_params = base_trainable + router_trainable

        if optimizer is not None:
            self.optimizer = optimizer
        else:
            param_groups: list[dict[str, Any]] = []
            if base_trainable:
                param_groups.append(
                    {"params": base_trainable, "lr": cfg.lr, "weight_decay": cfg.weight_decay, "name": "base"}
                )
            if router_trainable:
                param_groups.append(
                    {"params": router_trainable, "lr": cfg.router_lr, "weight_decay": cfg.weight_decay, "name": "router"}
                )
            self.optimizer = torch.optim.AdamW(
                param_groups if param_groups else self.trainable_params,
                lr=cfg.lr,
                weight_decay=cfg.weight_decay,
            )
        self.server_client = LlamaServerClient(cfg.server_url) if cfg.server_url else None
        self.teacher_client = LlamaServerClient(cfg.teacher_url) if cfg.teacher_url else None
        self._router_ref_snapshots: list[tuple[nn.Parameter, torch.Tensor]] = (
            [(p, p.detach().cpu().clone()) for _, p in self.router_named_params]
            if (self.ref_model is None and cfg.zero_copy_ref and self.router_named_params)
            else []
        )
        self.stats = {"steps": 0, "skipped_groups": 0, "active_groups": 0}

    @torch.no_grad()
    def _score_teacher_logprobs(self, full_ids: torch.Tensor, prompt_len: int, comp_len: int) -> torch.Tensor | None:
        """Compute completion-slice teacher log-probabilities (single teacher or multi-teacher ensemble)."""
        if not self.teachers:
            return None
        temp = max(float(self.cfg.temperature), 1e-4)
        sl = slice(prompt_len - 1, prompt_len - 1 + comp_len)
        if len(self.teachers) == 1:
            t_lg = _forward_logits(self.teachers[0], full_ids)[:, sl, :].float()
            return F.log_softmax(t_lg / temp if temp != 1.0 else t_lg, dim=-1)
        per_teacher_lg = [_forward_logits(tm, full_ids)[:, sl, :].float() for tm in self.teachers]
        vocab_sizes = [int(lg.shape[-1]) for lg in per_teacher_lg]
        if len(set(vocab_sizes)) > 1:
            raise ValueError(
                f"Multi-teacher ensemble requires shared vocabulary size across all teachers, got {vocab_sizes}"
            )
        return combine_teacher_logprobs(
            per_teacher_lg,
            weights=self.teacher_weights,
            mode=self.cfg.teacher_ensemble_mode,
            inputs_are_logits=True,
            temperature=temp,
        )

    def step_sft(self, input_ids: torch.Tensor, assistant_mask: torch.Tensor) -> dict[str, float]:
        """One assistant-masked ChatML SFT optimization step."""
        self.student.train()
        dev = next(self.student.parameters()).device
        x = input_ids.to(dev, dtype=torch.long)
        m = assistant_mask.to(dev, dtype=torch.float32)

        self.optimizer.zero_grad(set_to_none=True)
        logits = _forward_logits(self.student, x)
        loss = assistant_masked_sft_loss(logits, x, m)
        loss.backward()
        if self.cfg.max_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(self.trainable_params, self.cfg.max_grad_norm)
        self.optimizer.step()
        self.stats["steps"] += 1
        return {"loss": float(loss.detach().item())}

    def step_opd(
        self,
        prompt_ids: torch.Tensor,
        *,
        teacher_logits_override: torch.Tensor | None = None,
        teacher_topk_idx: torch.Tensor | None = None,
        teacher_topk_logp: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """One On-Policy Distillation (GKD / OPD) step: rollout from student -> score teacher -> update student."""
        roll = sample_student_rollouts(
            self.student,
            prompt_ids,
            group_size=self.cfg.group_size,
            max_new_tokens=self.cfg.max_new_tokens,
            temperature=self.cfg.rollout_temperature,
            top_p=self.cfg.rollout_top_p,
            eos_token_id=self.cfg.eos_token_id,
            pad_token_id=self.cfg.pad_token_id,
            stop_token_boost=self.cfg.stop_token_boost,
            think_end_id=self.cfg.think_end_id,
        )
        full_ids = roll["full_ids"]           # [G, P + L]
        comp_ids = roll["completion_ids"]     # [G, L]
        comp_mask = roll["completion_mask"]   # [G, L]
        old_lp = roll["old_logprobs"]         # [G, L]
        P = int(roll["prompt_len"].item())
        L = comp_ids.shape[1]

        self.student.train()
        self.optimizer.zero_grad(set_to_none=True)
        s_logits_full = _forward_logits(self.student, full_ids)
        # Predict completion tokens at positions P-1 .. P+L-2
        s_logits_comp = s_logits_full[:, P - 1 : P - 1 + L, :]

        t_logits_comp = teacher_logits_override
        t_logprobs_comp: torch.Tensor | None = None
        if t_logits_comp is None and self.teachers:
            if len(self.teachers) > 1:
                t_logprobs_comp = self._score_teacher_logprobs(full_ids, P, L)
            else:
                with torch.no_grad():
                    t_logits_comp = _forward_logits(self.teachers[0], full_ids)[:, P - 1 : P - 1 + L, :]
        elif (
            t_logits_comp is None
            and teacher_topk_idx is None
            and teacher_topk_logp is None
            and self.teacher_client is not None
        ):
            teacher_topk_idx, teacher_topk_logp = self.teacher_client.score_teacher_topk_tensors(
                full_ids, L, tokenizer=self.tokenizer, n_probs=32,
            )

        sb_loc: SilverBulletLocalization | None = None
        sb_weights: torch.Tensor | None = None
        if self.cfg.silver_bullet:
            sb_kwargs: dict[str, Any] = {
                "token_mask": comp_mask,
                "kl_thresh": self.cfg.silver_bullet_kl_thresh,
                "window": self.cfg.silver_bullet_window,
                "silver_bullet_boost": self.cfg.silver_bullet_boost,
                "silver_bullet_base": self.cfg.silver_bullet_base,
                "think_start_id": self.cfg.think_start_id,
                "think_end_id": self.cfg.think_end_id,
                "temperature": self.cfg.temperature,
            }
            if t_logprobs_comp is not None:
                temp = max(float(self.cfg.temperature), 1e-4)
                s_lp_det = F.log_softmax(s_logits_comp.detach().float() / temp, dim=-1)
                sb_loc = localize_divergence_steps(
                    comp_ids,
                    student_logprobs=s_lp_det,
                    teacher_logprobs=t_logprobs_comp.detach(),
                    **sb_kwargs,
                )
            elif t_logits_comp is not None:
                sb_loc = localize_divergence_steps(
                    comp_ids,
                    student_logits=s_logits_comp.detach(),
                    teacher_logits=t_logits_comp.detach(),
                    **sb_kwargs,
                )
            elif teacher_topk_logp is not None and teacher_topk_logp.shape == old_lp.shape:
                sb_loc = localize_divergence_steps(
                    comp_ids,
                    student_logprobs=old_lp.detach(),
                    teacher_logprobs=teacher_topk_logp.detach(),
                    **sb_kwargs,
                )
            else:
                sb_loc = localize_divergence_steps(comp_ids, **sb_kwargs)
            sb_weights = sb_loc.weights

        loss = opd_divergence_loss(
            s_logits_comp,
            t_logits_comp,
            teacher_logprobs=t_logprobs_comp,
            rollout_ids=comp_ids,
            teacher_topk_idx=teacher_topk_idx,
            teacher_topk_logp=teacher_topk_logp,
            old_student_logp=old_lp if self.cfg.opd_loss in ("token_adv", "opd_adv") else None,
            token_mask=comp_mask,
            loss_type=self.cfg.opd_loss,
            jsd_beta=self.cfg.jsd_beta,
            temperature=self.cfg.temperature,
            silver_bullet_weights=sb_weights,
            dq_opd=self.cfg.dq_opd,
            dq_opd_preserve_weight=self.cfg.dq_opd_preserve_weight,
            dq_opd_min_margin=self.cfg.dq_opd_min_margin,
            eopd=self.cfg.eopd,
            eopd_entropy_scale=self.cfg.eopd_entropy_scale,
            eopd_min_fkl=self.cfg.eopd_min_fkl,
            eopd_max_fkl=self.cfg.eopd_max_fkl,
        )
        loss.backward()
        if self.cfg.max_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(self.trainable_params, self.cfg.max_grad_norm)
        self.optimizer.step()
        self.stats["steps"] += 1
        out: dict[str, float] = {
            "loss": float(loss.detach().item()),
            "active_tokens": float((comp_mask > 0).sum().item()),
        }
        if self.cfg.dq_opd or self.cfg.eopd or self.cfg.opd_loss == "eopd":
            with torch.no_grad():
                temp_m = max(float(self.cfg.temperature), 1e-4)
                lp_s_det = F.log_softmax(s_logits_comp.detach().float() / temp_m, dim=-1)
                lp_t_det = (
                    t_logprobs_comp.detach().float()
                    if t_logprobs_comp is not None
                    else (
                        F.log_softmax(t_logits_comp.detach().float() / temp_m, dim=-1)
                        if t_logits_comp is not None
                        else None
                    )
                )
                if lp_t_det is not None:
                    if self.cfg.dq_opd:
                        _, dq_m = dq_opd_margin_gate(
                            lp_s_det, lp_t_det,
                            preserve_weight=self.cfg.dq_opd_preserve_weight,
                            min_teacher_margin=self.cfg.dq_opd_min_margin,
                        )
                        out.update(dq_m)
                    if self.cfg.eopd or self.cfg.opd_loss == "eopd":
                        _, eo_m = compute_eopd_fkl_alpha(
                            lp_t_det,
                            entropy_scale=self.cfg.eopd_entropy_scale,
                            min_fkl=self.cfg.eopd_min_fkl,
                            max_fkl=self.cfg.eopd_max_fkl,
                        )
                        out.update(eo_m)
        if sb_loc is not None:
            out["fork_rate"] = sb_loc.fork_rate
            out["mean_fork_pos"] = sb_loc.mean_fork_pos
            out["think_loop_rate"] = sb_loc.think_loop_rate
        return out

    def step_opdvr(
        self,
        prompt_ids: torch.Tensor,
        reward_fn: Callable[[list[int]], float],
        *,
        teacher_logprobs_override: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """One standalone OPDVR step: sample student rollouts -> verify rewards -> reward-gated Reverse-KL."""
        roll = sample_student_rollouts(
            self.student,
            prompt_ids,
            group_size=self.cfg.group_size,
            max_new_tokens=self.cfg.max_new_tokens,
            temperature=self.cfg.rollout_temperature,
            top_p=self.cfg.rollout_top_p,
            eos_token_id=self.cfg.eos_token_id,
            pad_token_id=self.cfg.pad_token_id,
            stop_token_boost=self.cfg.stop_token_boost,
            think_end_id=self.cfg.think_end_id,
        )
        full_ids = roll["full_ids"]
        comp_ids = roll["completion_ids"]
        comp_mask = roll["completion_mask"]
        P = int(roll["prompt_len"].item())
        L = comp_ids.shape[1]

        rewards = [float(reward_fn(row.tolist())) for row in comp_ids]
        t_logprobs = teacher_logprobs_override if teacher_logprobs_override is not None else self._score_teacher_logprobs(full_ids, P, L)
        if t_logprobs is None:
            raise ValueError("step_opdvr requires at least one teacher or teacher_logprobs_override")

        self.student.train()
        self.optimizer.zero_grad(set_to_none=True)
        s_logits = _forward_logits(self.student, full_ids)[:, P - 1 : P - 1 + L, :]
        loss, metrics = opdvr_reward_gated_rkl_loss(
            s_logits,
            teacher_logprobs=t_logprobs,
            rewards=rewards,
            token_mask=comp_mask,
            rollout_ids=comp_ids,
            silver_bullet=self.cfg.silver_bullet,
            silver_bullet_kl_thresh=self.cfg.silver_bullet_kl_thresh,
            silver_bullet_window=self.cfg.silver_bullet_window,
            silver_bullet_boost=self.cfg.silver_bullet_boost,
            silver_bullet_base=self.cfg.silver_bullet_base,
            think_start_id=self.cfg.think_start_id,
            think_end_id=self.cfg.think_end_id,
            pass_threshold=self.cfg.opdvr_pass_threshold,
            pass_weight=self.cfg.opdvr_pass_weight,
            fail_weight=self.cfg.opdvr_fail_weight,
            adv_scale=self.cfg.opdvr_adv_scale,
            temperature=self.cfg.temperature,
        )
        loss.backward()
        if self.cfg.max_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(self.trainable_params, self.cfg.max_grad_norm)
        self.optimizer.step()
        self.stats["steps"] += 1
        metrics["loss"] = float(loss.detach().item())
        return metrics

    def step_rlvr(
        self,
        prompt_ids: torch.Tensor,
        reward_fn: Callable[[list[int]], float],
        *,
        ppo_epochs: int = 1,
        opd_weight: float = 0.0,
    ) -> dict[str, float]:
        """One Critic-Free RLVR step (`grpo` | `dr_grpo` | `dapo`) with dynamic zero-variance skipping."""
        roll = sample_student_rollouts(
            self.student,
            prompt_ids,
            group_size=self.cfg.group_size,
            max_new_tokens=self.cfg.max_new_tokens,
            temperature=self.cfg.rollout_temperature,
            top_p=self.cfg.rollout_top_p,
            eos_token_id=self.cfg.eos_token_id,
            pad_token_id=self.cfg.pad_token_id,
            stop_token_boost=self.cfg.stop_token_boost,
            think_end_id=self.cfg.think_end_id,
        )
        full_ids = roll["full_ids"]
        comp_ids = roll["completion_ids"]
        old_lp = roll["old_logprobs"]
        comp_mask = roll["completion_mask"]
        P = int(roll["prompt_len"].item())
        L = comp_ids.shape[1]

        rewards = [float(reward_fn(row.tolist())) for row in comp_ids]
        grp = compute_group_advantages(
            rewards,
            algo=self.cfg.algo,
            dynamic_sampling=self.cfg.dynamic_sampling,
        )

        if grp.skipped:
            self.stats["skipped_groups"] += 1
            return {
                "skipped": 1.0,
                "mean_reward": grp.mean_reward,
                "std_reward": grp.std_reward,
                "loss": 0.0,
            }

        self.stats["active_groups"] += 1
        dev = full_ids.device
        adv = grp.advantages.to(dev)

        ref_lp = None
        if self.cfg.kl_beta > 0.0 or self.cfg.silver_bullet:
            if self.ref_model is not None:
                with torch.no_grad():
                    r_logits = _forward_logits(self.ref_model, full_ids)[:, P - 1 : P - 1 + L, :].float()
                    ref_lp = F.log_softmax(r_logits, dim=-1).gather(-1, comp_ids.unsqueeze(-1)).squeeze(-1)
            elif self.cfg.zero_copy_ref and self.healed_layers:
                was_training = self.student.training
                self.student.eval()
                saved_routers: list[tuple[nn.Parameter, torch.Tensor]] = []
                try:
                    with torch.no_grad(), disable_healing_lora(self.student):
                        for p_r, init_cpu in self._router_ref_snapshots:
                            saved_routers.append((p_r, p_r.data.clone()))
                            p_r.data.copy_(init_cpu.to(device=p_r.device, dtype=p_r.dtype))
                        r_logits = _forward_logits(self.student, full_ids)[:, P - 1 : P - 1 + L, :].float()
                        ref_lp = F.log_softmax(r_logits, dim=-1).gather(-1, comp_ids.unsqueeze(-1)).squeeze(-1)
                finally:
                    with torch.no_grad():
                        for p_r, cur_val in saved_routers:
                            p_r.data.copy_(cur_val)
                    if was_training:
                        self.student.train()

        if self.cfg.opdvr and self.cfg.opdvr_rkl_weight > 0.0 and not self.teachers:
            raise ValueError("step_rlvr with cfg.opdvr=True requires at least one teacher model")
        t_logprobs = None
        opd_adv = None
        if self.teachers and (opd_weight > 0.0 or self.cfg.silver_bullet or self.cfg.opdvr):
            t_logprobs = self._score_teacher_logprobs(full_ids, P, L)
            if opd_weight > 0.0 and t_logprobs is not None:
                t_lp = t_logprobs.gather(-1, comp_ids.unsqueeze(-1)).squeeze(-1)
                opd_adv = compute_opd_token_advantages(old_lp, t_lp)

        eff_comp_mask = comp_mask
        sb_loc: SilverBulletLocalization | None = None
        if self.cfg.silver_bullet:
            sb_kwargs = {
                "token_mask": comp_mask,
                "kl_thresh": self.cfg.silver_bullet_kl_thresh,
                "window": self.cfg.silver_bullet_window,
                "silver_bullet_boost": self.cfg.silver_bullet_boost,
                "silver_bullet_base": self.cfg.silver_bullet_base,
                "think_start_id": self.cfg.think_start_id,
                "think_end_id": self.cfg.think_end_id,
                "temperature": self.cfg.temperature,
            }
            if t_logprobs is not None:
                with torch.no_grad():
                    temp = max(float(self.cfg.temperature), 1e-4)
                    s_logits_ref = _forward_logits(self.student, full_ids)[:, P - 1 : P - 1 + L, :].float()
                    s_lp_ref = F.log_softmax(s_logits_ref / temp if temp != 1.0 else s_logits_ref, dim=-1)
                sb_loc = localize_divergence_steps(
                    comp_ids,
                    student_logprobs=s_lp_ref,
                    teacher_logprobs=t_logprobs,
                    **sb_kwargs,
                )
            elif ref_lp is not None:
                sb_loc = localize_divergence_steps(
                    comp_ids,
                    student_logprobs=old_lp,
                    teacher_logprobs=ref_lp,
                    **sb_kwargs,
                )
            else:
                sb_loc = localize_divergence_steps(comp_ids, **sb_kwargs)
            eff_comp_mask = comp_mask * sb_loc.weights.to(dev)

        last_metrics: dict[str, float] = {}
        self.student.train()
        for _ in range(max(1, int(ppo_epochs))):
            self.optimizer.zero_grad(set_to_none=True)
            s_logits = _forward_logits(self.student, full_ids)[:, P - 1 : P - 1 + L, :].float()
            log_pi = F.log_softmax(s_logits, dim=-1).gather(-1, comp_ids.unsqueeze(-1)).squeeze(-1)
            loss, last_metrics = rlvr_policy_loss(
                log_pi,
                old_lp,
                adv,
                eff_comp_mask,
                ref_log_pi=ref_lp if self.cfg.kl_beta > 0.0 else None,
                algo=self.cfg.algo,
                clip_low=self.cfg.clip_low,
                clip_high=self.cfg.clip_high,
                kl_beta=self.cfg.kl_beta,
                dr_grpo_max_len=self.cfg.dr_grpo_max_len or self.cfg.max_new_tokens,
                opd_token_adv=opd_adv,
                opd_weight=opd_weight,
            )
            if self.cfg.opdvr and t_logprobs is not None and self.cfg.opdvr_rkl_weight > 0.0:
                opdvr_loss, opdvr_m = opdvr_reward_gated_rkl_loss(
                    s_logits,
                    teacher_logprobs=t_logprobs,
                    rewards=rewards,
                    token_mask=comp_mask,
                    rollout_ids=comp_ids,
                    silver_bullet_weights=sb_loc.weights if sb_loc is not None else None,
                    pass_threshold=self.cfg.opdvr_pass_threshold,
                    pass_weight=self.cfg.opdvr_pass_weight,
                    fail_weight=self.cfg.opdvr_fail_weight,
                    adv_scale=self.cfg.opdvr_adv_scale,
                    temperature=self.cfg.temperature,
                )
                loss = loss + float(self.cfg.opdvr_rkl_weight) * opdvr_loss
                last_metrics["loss"] = float(loss.detach().item())
                last_metrics["opdvr_rkl_loss"] = opdvr_m["rkl_loss"]
                last_metrics["opdvr_pass_rate"] = opdvr_m["pass_rate"]
                last_metrics["opdvr_mean_gate"] = opdvr_m["mean_gate"]
            loss.backward()
            if self.cfg.max_grad_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(self.trainable_params, self.cfg.max_grad_norm)
            self.optimizer.step()

        self.stats["steps"] += 1
        last_metrics["skipped"] = 0.0
        last_metrics["mean_reward"] = grp.mean_reward
        last_metrics["std_reward"] = grp.std_reward
        if sb_loc is not None:
            last_metrics["fork_rate"] = sb_loc.fork_rate
            last_metrics["mean_fork_pos"] = sb_loc.mean_fork_pos
            last_metrics["think_loop_rate"] = sb_loc.think_loop_rate
        return last_metrics


OPDTrainer = Stage3OnPolicyTrainer


def stage3_train_step(
    trainer: Stage3OnPolicyTrainer,
    *args: Any,
    **kwargs: Any,
) -> dict[str, float]:
    """Dispatch a single Stage-3 optimization step according to `trainer.cfg.mode` (`sft` | `opd` | `rlvr`)."""
    mode = trainer.cfg.mode
    if mode == "sft":
        return trainer.step_sft(*args, **kwargs)
    if mode == "opd":
        if trainer.cfg.opdvr and (len(args) >= 2 or "reward_fn" in kwargs):
            return trainer.step_opdvr(*args, **kwargs)
        return trainer.step_opd(*args, **kwargs)
    if mode == "opdvr":
        return trainer.step_opdvr(*args, **kwargs)
    if mode == "rlvr":
        return trainer.step_rlvr(*args, **kwargs)
    raise ValueError(f"Unknown Stage-3 mode {mode!r}; expected 'sft', 'opd', 'opdvr', or 'rlvr'")


# ============================================================================
# 8. MoE Architecture Loading, Checkpoint Helpers & CLI Entry Point
# ============================================================================

_LAYER_ROUTER_RE = re.compile(
    r"^(?:model\.(?:language_model\.)?)?layers\.(\d+)\.(?:mlp\.(?:gate|router)|router)\.(weight|bias|e_score_correction_bias)$"
)
_GGUF_ROUTER_RE = re.compile(r"^blk\.(\d+)\.(ffn_gate_inp\.weight|exp_probs_b\.bias)$")


def detect_model_arch(model_path: str | Path) -> str:
    """Detect MoE architecture (`qwen4` | `glm53` | `inkling2_loop` | `synthetic` | `causal_lm`) from `config.json`."""
    p = Path(model_path)
    cfg_path = p / "config.json"
    if cfg_path.is_file():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            raw = {}
        tokens: list[str] = []
        for val in (
            raw.get("model_type"),
            (raw.get("text_config") or {}).get("model_type") if isinstance(raw.get("text_config"), dict) else None,
        ):
            if isinstance(val, str) and val:
                tokens.append(val.lower())
        for arch_name in raw.get("architectures") or []:
            if isinstance(arch_name, str) and arch_name:
                tokens.append(arch_name.lower())
        joined = " ".join(tokens)
        if "qwen4" in joined:
            return "qwen4"
        if any(k in joined for k in ("glm5", "glm_5", "glm-5", "glm_dsa", "glm-dsa")):
            return "glm53"
        if "inkling" in joined:
            return "inkling2_loop"
        return "causal_lm"
    if (p / "backbone.pt").is_file():
        return "synthetic"
    return "causal_lm"


def _strip_model_prefix(name: str) -> str:
    for pfx in ("model.language_model.", "model."):
        if name.startswith(pfx):
            return name[len(pfx) :]
    return name


@torch.no_grad()
def load_healed_fp32_weights(model: nn.Module, path: str | Path) -> int:
    """Load Stage-2 `healed_fp32.safetensors` weights into `model` before attaching Stage-3 Healing LoRA."""
    from safetensors import safe_open

    named = dict(model.named_parameters())
    stripped_index: dict[str, str] = {}
    for pname in named:
        stripped_index.setdefault(_strip_model_prefix(pname), pname)

    loaded = 0
    with safe_open(str(path), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            target_name = k if k in named else stripped_index.get(_strip_model_prefix(k))
            if target_name is None:
                continue
            param = named[target_name]
            tensor = sf.get_tensor(k)
            if tuple(tensor.shape) != tuple(param.shape):
                raise ValueError(
                    f"Shape mismatch loading healed_fp32 key {k!r} into {target_name!r}: "
                    f"file {tuple(tensor.shape)} vs model {tuple(param.shape)}"
                )
            param.data.copy_(tensor.to(device=param.device, dtype=param.dtype))
            loaded += 1
    return loaded


def _router_param_to_export_key(param_name: str) -> str:
    """Map HF MoE router parameter name to GGUF repacker key (`blk.L.ffn_gate_inp.weight` / `blk.L.exp_probs_b.bias`)."""
    m = _LAYER_ROUTER_RE.match(param_name)
    if m:
        layer_idx, leaf = m.group(1), m.group(2)
        if leaf == "weight":
            return f"blk.{layer_idx}.ffn_gate_inp.weight"
        return f"blk.{layer_idx}.exp_probs_b.bias"
    return param_name


@torch.no_grad()
def load_init_routers(model: nn.Module, path: str | Path) -> int:
    """Load Stage-2 `trained_routers.safetensors` (GGUF or HF keys) into `model`."""
    from safetensors import safe_open

    named = dict(model.named_parameters())
    by_layer_kind: dict[tuple[int, str], str] = {}
    for pname in named:
        m = _LAYER_ROUTER_RE.match(pname)
        if m:
            lid = int(m.group(1))
            kind = "weight" if m.group(2) == "weight" else "bias"
            by_layer_kind[(lid, kind)] = pname

    loaded = 0
    with safe_open(str(path), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            target_name: str | None = k if k in named else None
            if target_name is None:
                gm = _GGUF_ROUTER_RE.match(k)
                if gm:
                    lid = int(gm.group(1))
                    kind = "weight" if gm.group(2) == "ffn_gate_inp.weight" else "bias"
                    target_name = by_layer_kind.get((lid, kind))
                else:
                    hm = _LAYER_ROUTER_RE.match(k)
                    if hm:
                        lid = int(hm.group(1))
                        kind = "weight" if hm.group(2) == "weight" else "bias"
                        target_name = by_layer_kind.get((lid, kind))
            if target_name is None:
                continue
            param = named[target_name]
            tensor = sf.get_tensor(k)
            if tuple(tensor.shape) != tuple(param.shape):
                raise ValueError(
                    f"Shape mismatch loading router key {k!r} into {target_name!r}: "
                    f"file {tuple(tensor.shape)} vs model {tuple(param.shape)}"
                )
            param.data.copy_(tensor.to(device=param.device, dtype=param.dtype))
            loaded += 1
    return loaded


@torch.no_grad()
def export_stage3_artifacts(
    student: nn.Module,
    trainer: Stage3OnPolicyTrainer,
    out_dir: str | Path,
    *,
    orig_router_names: Sequence[str] | dict[str, str] | None = None,
) -> dict[str, Path]:
    """Export Stage-3 FP32-merged Healing LoRA (`healed_fp32.safetensors`) and retuned routers
    (`trained_routers.safetensors`) for direct ingestion by GGUF repackers (`qwen4_moe.py`, `glm53_moe.py`, `inkling_moe.py`).
    """
    from safetensors.torch import save_file as pt_save_file

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    exported: dict[str, Path] = {}

    if trainer.healed_layers:
        healed_tensors: dict[str, torch.Tensor] = {}
        for mod_name, hl in trainer.healed_layers:
            if hasattr(hl.base, "weight"):
                healed_tensors[f"{mod_name}.weight"] = hl.merged_weight_fp32().cpu().contiguous()
        if healed_tensors:
            healed_path = out_path / "healed_fp32.safetensors"
            tmp_h = str(healed_path) + ".part"
            pt_save_file(healed_tensors, tmp_h)
            os.replace(tmp_h, healed_path)
            exported["healed_fp32"] = healed_path

    router_tensors: dict[str, torch.Tensor] = {}
    if trainer.router_named_params:
        name_map = orig_router_names if isinstance(orig_router_names, dict) else None
        for pname, param in trainer.router_named_params:
            ekey = name_map[pname] if (name_map is not None and pname in name_map) else _router_param_to_export_key(pname)
            router_tensors[ekey] = param.detach().float().cpu().contiguous()
    elif orig_router_names:
        named = dict(student.named_parameters())
        if isinstance(orig_router_names, dict):
            for pname, ekey in orig_router_names.items():
                if pname in named:
                    router_tensors[ekey] = named[pname].detach().float().cpu().contiguous()
        else:
            for pname in orig_router_names:
                if pname in named:
                    router_tensors[_router_param_to_export_key(pname)] = named[pname].detach().float().cpu().contiguous()

    if router_tensors:
        routers_path = out_path / "trained_routers.safetensors"
        tmp_r = str(routers_path) + ".part"
        pt_save_file(router_tensors, tmp_r)
        os.replace(tmp_r, routers_path)
        exported["trained_routers"] = routers_path

    return exported


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=["sft", "opd", "rlvr"])
    ap.add_argument(
        "--arch",
        default="auto",
        choices=["auto", "causal_lm", "qwen4", "glm53", "inkling2_loop", "synthetic"],
        help="Model architecture loader ('auto' detects Qwen4/GLM-5.3/Inkling from config.json)",
    )
    ap.add_argument("--algo", default="dr_grpo", choices=["grpo", "dr_grpo", "dapo"])
    ap.add_argument("--opd-loss", default="rkl", choices=["rkl", "jsd", "fkl", "eopd", "token_adv"])
    ap.add_argument("--jsd-beta", type=float, default=0.5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--rollout-temperature", type=float, default=0.8)
    ap.add_argument("--rollout-top-p", type=float, default=0.95)
    ap.add_argument("--clip-low", type=float, default=0.2)
    ap.add_argument("--clip-high", type=float, default=0.28)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--stop-token-boost", type=float, default=2.0)
    ap.add_argument("--healing-lora-rank", type=int, default=16)
    ap.add_argument(
        "--zero-copy-ref",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compute RLVR reference logprobs by temporarily disabling Healing LoRA on student (avoids 2nd model copy in VRAM)",
    )
    ap.add_argument("--server-url", default="", help="Optional live llama-server URL for rollout generation")
    ap.add_argument("--teacher-url", default="", help="Optional live teacher llama-server URL for OPD scoring")
    ap.add_argument("--model", default="", help="Student model path or HuggingFace ID")
    ap.add_argument("--artifact", default="", help="Optional Stage-1/2 packed safetensors artifact to attach into MoE student via moe_pipeline")
    ap.add_argument("--rco-mask", default="", help="Optional RCO expert pruning mask (.pt) applied via adapter.apply_rco_mask")
    ap.add_argument("--healed-fp32", default="", help="Optional Stage-2 healed_fp32.safetensors weights loaded into student before Stage-3 LoRA")
    ap.add_argument("--init-routers", default="", help="Optional Stage-2 trained_routers.safetensors loaded into student")
    ap.add_argument("--teacher-model", default="", help="Teacher model path or HuggingFace ID (for OPD/hybrid)")
    ap.add_argument("--dataset", default="", help="JSONL prompt/task or ChatML dataset path")
    ap.add_argument("--out", default="stage3_out", help="Output directory for checkpoints and metrics")
    ap.add_argument(
        "--save-full-model",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Save full HF student_final checkpoint (default: False when --artifact is provided, True otherwise)",
    )
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--dr-grpo-max-len", type=int, default=0)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--no-dynamic-sampling", action="store_true")
    ap.add_argument("--silver-bullet", action="store_true", help="Enable Step-Aware Silver Bullet divergence localization")
    ap.add_argument("--silver-bullet-kl-thresh", type=float, default=0.5, help="Per-token KL threshold for fork detection")
    ap.add_argument("--silver-bullet-window", type=int, default=4, help="Half-window radius around detected fork steps")
    ap.add_argument("--silver-bullet-boost", type=float, default=4.0, help="Relative token weight boost inside fork window")
    ap.add_argument("--silver-bullet-base", type=float, default=0.25, help="Relative token weight outside fork window")
    ap.add_argument("--train-routers", action="store_true", help="Unfreeze MoE router gates into a dedicated GEMQ param group")
    ap.add_argument("--router-lr", type=float, default=1e-5, help="Learning rate for MoE router gates when --train-routers is set")
    ap.add_argument("--opdvr", action="store_true", help="Enable OPDVR reward-gated Reverse-KL distillation")
    ap.add_argument("--opdvr-rkl-weight", type=float, default=0.5, help="Weight of OPDVR reward-gated Reverse-KL term in RLVR")
    ap.add_argument("--opdvr-pass-threshold", type=float, default=0.5, help="Verifiable reward threshold for verified-pass gate")
    ap.add_argument("--opdvr-pass-weight", type=float, default=2.0, help="Reverse-KL gate weight on verified-pass trajectories")
    ap.add_argument("--opdvr-fail-weight", type=float, default=0.5, help="Reverse-KL gate weight on failed trajectories")
    ap.add_argument("--opdvr-adv-scale", type=float, default=0.25, help="Advantage modulation strength for OPDVR reward gates")
    ap.add_argument("--teacher-models", default="", help="Comma-separated list of teacher models for multi-teacher ensemble scoring")
    ap.add_argument("--teacher-weights", default="", help="Comma-separated float weights for --teacher-models")
    ap.add_argument("--teacher-ensemble-mode", default="mixture", choices=["mixture", "geometric"], help="Multi-teacher logprob combination mode")
    ap.add_argument("--dq-opd", action="store_true", help="Enable Direction-Guided Quantization-Aware OPD (mask tokens where student strengthens teacher top-1)")
    ap.add_argument("--dq-opd-preserve-weight", type=float, default=0.0, help="Loss weight on DQ-OPD preference-strengthened tokens (default: 0.0)")
    ap.add_argument("--dq-opd-min-margin", type=float, default=0.0, help="Minimum teacher top1-top2 logprob margin required to apply DQ-OPD gate")
    ap.add_argument("--eopd", action="store_true", help="Enable Entropy-Aware OPD (dynamic FKL/RKL blending by teacher Shannon entropy)")
    ap.add_argument("--eopd-entropy-scale", type=float, default=1.0, help="Scaling multiplier on normalized teacher entropy for EOPD alpha_t")
    ap.add_argument("--eopd-min-fkl", type=float, default=0.0, help="Minimum Forward-KL weight alpha_t on low-entropy tokens")
    ap.add_argument("--eopd-max-fkl", type=float, default=1.0, help="Maximum Forward-KL weight alpha_t on high-entropy tokens")
    ap.add_argument("--sandbox-timeout", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=1337)
    return ap


def config_from_args(args: argparse.Namespace) -> Stage3Config:
    t_weights_raw = getattr(args, "teacher_weights", "")
    t_weights = (
        tuple(float(x.strip()) for x in t_weights_raw.split(",") if x.strip())
        if t_weights_raw
        else None
    )
    return Stage3Config(
        mode=args.mode,
        algo=args.algo,
        opd_loss=args.opd_loss,
        jsd_beta=args.jsd_beta,
        temperature=args.temperature,
        rollout_temperature=args.rollout_temperature,
        rollout_top_p=args.rollout_top_p,
        clip_low=args.clip_low,
        clip_high=args.clip_high,
        kl_beta=args.kl_beta,
        stop_token_boost=args.stop_token_boost,
        healing_lora_rank=args.healing_lora_rank,
        group_size=args.group_size,
        max_new_tokens=args.max_new_tokens,
        dr_grpo_max_len=args.dr_grpo_max_len if args.dr_grpo_max_len > 0 else None,
        dynamic_sampling=not bool(args.no_dynamic_sampling),
        lr=args.lr,
        max_grad_norm=args.max_grad_norm,
        server_url=args.server_url,
        teacher_url=args.teacher_url,
        silver_bullet=bool(args.silver_bullet),
        silver_bullet_kl_thresh=float(args.silver_bullet_kl_thresh),
        silver_bullet_window=int(args.silver_bullet_window),
        silver_bullet_boost=float(args.silver_bullet_boost),
        silver_bullet_base=float(args.silver_bullet_base),
        train_routers=bool(args.train_routers),
        router_lr=float(args.router_lr),
        opdvr=bool(getattr(args, "opdvr", False)),
        opdvr_rkl_weight=float(getattr(args, "opdvr_rkl_weight", 0.5)),
        opdvr_pass_threshold=float(getattr(args, "opdvr_pass_threshold", 0.5)),
        opdvr_pass_weight=float(getattr(args, "opdvr_pass_weight", 2.0)),
        opdvr_fail_weight=float(getattr(args, "opdvr_fail_weight", 0.5)),
        opdvr_adv_scale=float(getattr(args, "opdvr_adv_scale", 0.25)),
        teacher_ensemble_mode=str(getattr(args, "teacher_ensemble_mode", "mixture")),
        teacher_weights=t_weights,
        dq_opd=bool(getattr(args, "dq_opd", False)),
        dq_opd_preserve_weight=float(getattr(args, "dq_opd_preserve_weight", 0.0)),
        dq_opd_min_margin=float(getattr(args, "dq_opd_min_margin", 0.0)),
        eopd=bool(getattr(args, "eopd", False)),
        eopd_entropy_scale=float(getattr(args, "eopd_entropy_scale", 1.0)),
        eopd_min_fkl=float(getattr(args, "eopd_min_fkl", 0.0)),
        eopd_max_fkl=float(getattr(args, "eopd_max_fkl", 1.0)),
        zero_copy_ref=bool(getattr(args, "zero_copy_ref", True)),
    )


def _load_jsonl_tasks(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = config_from_args(args)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "stage3_metrics.jsonl"

    if not args.dataset or not Path(args.dataset).is_file():
        print(
            f"[stage3] parsed config cleanly (mode={cfg.mode}, arch={args.arch}, algo={cfg.algo}, "
            f"clip=[{cfg.clip_low},{cfg.clip_high}], kl_beta={cfg.kl_beta}, "
            f"zero_copy_ref={cfg.zero_copy_ref}, stop_boost={cfg.stop_token_boost}, "
            f"lora_r={cfg.healing_lora_rank}); "
            f"provide --dataset and --model (or --server-url) to execute training.",
            flush=True,
        )
        return 0

    tasks = _load_jsonl_tasks(Path(args.dataset))
    if not tasks:
        raise RuntimeError(f"Empty dataset: {args.dataset}")

    # Server-only RLVR rollout evaluation/collection when --server-url is set without a local PyTorch model
    if args.server_url and not args.model:
        client = LlamaServerClient(args.server_url)
        fmt_cfg = FormatConfig()
        with metrics_path.open("w", encoding="utf-8") as logf:
            for step in range(min(args.steps, len(tasks))):
                task = tasks[step % len(tasks)]
                rollouts = client.generate_rollouts(
                    str(task["prompt"]),
                    n_rollouts=cfg.group_size,
                    max_tokens=cfg.max_new_tokens,
                    temperature=cfg.rollout_temperature,
                    top_p=cfg.rollout_top_p,
                    n_probs=16 if cfg.mode == "opd" else 0,
                    seed_base=args.seed + step * 1000,
                )
                verdicts = [verify_rollout(r.completion, task, fmt_cfg=fmt_cfg, timeout_s=args.sandbox_timeout) for r in rollouts]
                rewards = [v.reward for v in verdicts]
                grp = compute_group_advantages(rewards, algo=cfg.algo, dynamic_sampling=cfg.dynamic_sampling)
                rec = {
                    "step": step + 1,
                    "mode": cfg.mode,
                    "algo": cfg.algo,
                    "mean_reward": grp.mean_reward,
                    "std_reward": grp.std_reward,
                    "skipped": grp.skipped,
                    "pass_rate": sum(1.0 for v in verdicts if v.passed) / max(1, len(verdicts)),
                }
                logf.write(json.dumps(rec) + "\n")
                print(f"[stage3-server] step={step + 1} {rec}", flush=True)
        return 0

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)

    arch = detect_model_arch(args.model) if args.arch == "auto" else args.arch
    if arch in ("qwen4", "glm53", "inkling2_loop", "synthetic"):
        lb_dir = str(Path(__file__).resolve().parent)
        if lb_dir not in sys.path:
            sys.path.insert(0, lb_dir)
        from moe_pipeline.adapters import get_adapter
        from moe_pipeline.stage2 import attach_artifact_to_model

        adapter = get_adapter(arch)
        student = adapter.load_non_expert_backbone(args.model)
        sparse_layers = adapter.sparse_layer_indices(student)
        rco_keep = None
        if args.rco_mask:
            import gsq_rco as gr

            rco_keep = gr.load_rco_keep_indices(args.rco_mask, layer_indices=sparse_layers)
            n_exp = adapter.apply_rco_mask(student, rco_keep)
            print(f"[stage3] Applied RCO mask ({args.rco_mask}): kept {n_exp} experts/layer", flush=True)
        else:
            n_exp = adapter.n_experts(student)

        if args.artifact:
            attach_artifact_to_model(
                adapter,
                student,
                args.artifact,
                0,
                n_exp,
                dev,
                model_dir=args.model,
                rco_keep=rco_keep,
            )
        else:
            for l_idx in sparse_layers:
                keep_l = rco_keep[l_idx] if rco_keep is not None else None
                mod = adapter.build_teacher_experts_module(args.model, None, l_idx, 0, n_exp, dev, keep_indices=keep_l)
                adapter.set_layer_experts(student, l_idx, mod)
            student.to(dev)
    else:
        student = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(dev)

    if args.healed_fp32:
        n_healed = load_healed_fp32_weights(student, args.healed_fp32)
        print(f"[stage3] Loaded {n_healed} Stage-2 healed_fp32 weights from {args.healed_fp32}", flush=True)
    if args.init_routers:
        n_routers = load_init_routers(student, args.init_routers)
        print(f"[stage3] Loaded {n_routers} initial router tensors from {args.init_routers}", flush=True)

    teacher_paths: list[str] = []
    if getattr(args, "teacher_models", ""):
        teacher_paths.extend(p.strip() for p in args.teacher_models.split(",") if p.strip())
    elif args.teacher_model:
        teacher_paths.append(args.teacher_model)
    # When --teacher-url is provided without local --teacher-model(s), score via LlamaServerClient (0 extra VRAM)
    if args.teacher_url and not teacher_paths:
        teachers: list[nn.Module] = []
        print(f"[stage3] Using remote teacher endpoint {args.teacher_url} (0 local teacher VRAM)", flush=True)
    else:
        teachers = [
            AutoModelForCausalLM.from_pretrained(tp, torch_dtype=dtype).to(dev)
            for tp in teacher_paths
        ]

    use_zero_copy_ref = bool(cfg.zero_copy_ref and cfg.healing_lora_rank > 0)
    need_ref = cfg.mode == "rlvr" and (cfg.kl_beta > 0.0 or (cfg.silver_bullet and not teachers))
    if need_ref and use_zero_copy_ref:
        ref_model = None
        print("[stage3] Zero-copy reference logprobs active via disable_healing_lora(student) (0 extra ref VRAM)", flush=True)
    elif need_ref:
        has_student_overrides = bool(args.artifact or args.rco_mask or args.healed_fp32 or args.init_routers)
        if has_student_overrides:
            import copy

            ref_model = copy.deepcopy(student).eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)
        else:
            ref_model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(dev)
    else:
        ref_model = None

    def _special_id(tok_str: str) -> int:
        tid = tok.convert_tokens_to_ids(tok_str)
        if not isinstance(tid, int) or tid < 0:
            return -1
        if tok.unk_token_id is not None and tid == tok.unk_token_id and tok_str != tok.unk_token:
            return -1
        return tid

    inkling_eos = _special_id("<|content_model_end_sampling|>")
    is_inkling_tok = inkling_eos >= 0
    if is_inkling_tok:
        im_end_id = inkling_eos
        think_start_id = _special_id("<|content_thinking|>")
        think_end_id = _special_id("<|content_text|>")
        asst_prefix_ids = tok.encode("<|message_model|>", add_special_tokens=False)
    else:
        im_end_id = _special_id("<|im_end|>")
        if im_end_id < 0:
            im_end_id = tok.eos_token_id if tok.eos_token_id is not None else -1
        think_start_id = _special_id("<think>")
        think_end_id = _special_id("</think>")
        asst_prefix_ids = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
    cfg.eos_token_id = im_end_id
    cfg.think_start_id = think_start_id
    cfg.think_end_id = think_end_id
    cfg.pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else max(0, im_end_id)

    trainer = Stage3OnPolicyTrainer(
        student, cfg, teachers=teachers or None, ref_model=ref_model, tokenizer=tok,
    )
    fmt_cfg = FormatConfig()

    with metrics_path.open("w", encoding="utf-8") as logf:
        for step in range(args.steps):
            t0 = time.time()
            task = tasks[step % len(tasks)]
            if cfg.mode == "sft":
                text = str(task.get("text") or (str(task["prompt"]) + str(task["response"])))
                ids = torch.tensor(tok.encode(text, add_special_tokens=False), dtype=torch.long)
                mask = build_assistant_mask(
                    ids,
                    asst_prefix_ids,
                    im_end_id,
                    think_end_id=think_end_id,
                    stop_token_boost=cfg.stop_token_boost,
                    pad_id=cfg.pad_token_id,
                )
                st = trainer.step_sft(ids.unsqueeze(0), mask.unsqueeze(0))
            elif cfg.mode == "opd":
                p_ids = torch.tensor(tok.encode(str(task["prompt"]), add_special_tokens=False), dtype=torch.long)
                if cfg.opdvr:
                    def _reward_opdvr(comp_tok_ids: list[int], _task: dict[str, Any] = task) -> float:
                        txt = tok.decode(comp_tok_ids, skip_special_tokens=False)
                        return verify_rollout(txt, _task, fmt_cfg=fmt_cfg, timeout_s=args.sandbox_timeout).reward

                    st = trainer.step_opdvr(p_ids, _reward_opdvr)
                else:
                    st = trainer.step_opd(p_ids)
            else:
                p_ids = torch.tensor(tok.encode(str(task["prompt"]), add_special_tokens=False), dtype=torch.long)

                def _reward(comp_tok_ids: list[int], _task: dict[str, Any] = task) -> float:
                    txt = tok.decode(comp_tok_ids, skip_special_tokens=False)
                    return verify_rollout(txt, _task, fmt_cfg=fmt_cfg, timeout_s=args.sandbox_timeout).reward

                st = trainer.step_rlvr(p_ids, _reward)

            st["step"] = step + 1
            st["sec"] = round(time.time() - t0, 3)
            logf.write(json.dumps(st) + "\n")
            if step == 0 or (step + 1) % 10 == 0 or step + 1 == args.steps:
                print(f"[stage3-{cfg.mode}] step={step + 1}/{args.steps} {st}", flush=True)

    exported = export_stage3_artifacts(student, trainer, out_dir)
    if exported:
        print(f"[stage3] Exported Stage-3 artifacts: { {k: str(v) for k, v in exported.items()} }", flush=True)

    if trainer.healed_layers:
        merge_healing_lora(student)

    save_full = (not bool(args.artifact)) if args.save_full_model is None else bool(args.save_full_model)
    if save_full and hasattr(student, "save_pretrained"):
        student.save_pretrained(out_dir / "student_final")
        tok.save_pretrained(out_dir / "student_final")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
