#!/usr/bin/env python3
"""Stage 2: Offline Top-K Teacher Logit-Cached End-to-End KL Distillation for MoE LittleBit.

Three composable, architecture-agnostic modes (EP=W native, zero live teacher in VRAM during training):
  1. `--mode cache-teacher`:
       Loads frozen non-expert backbone + EP-sharded dense/FP8 teacher experts, scores per-domain held-out
       NLL, and caches sharded Top-K (default K=64) exact teacher log-probs + indices.
  2. `--mode eval-student`:
       Evaluates a packed LittleBit artifact using ACTUAL packed 1-bit signs + F16 scales on `eval_by_domain.pt`.
  3. `--mode train-e2e`:
       Loads all sparse layers' packed 1-bit signs into EP VRAM.
       - Tier 2A (`--window-start -1`): keeps ALL layers packed 1-bit and trains ALL layers' FP32 scales
         `(h, g, l)` end-to-end on tail-preserving Top-K KL + small CE anchor.
       - Tier 2B (`--window-start L0 --window-end L1`): promotes layers `[L0..L1]` to live BF16/FP32 latents
         (loading continuous Stage-1 BF16 latents from `--latents-dir` when available to preserve true sign
         margins, falling back to Dual-SVID magnitude restoration `sign * h * sqrt(l)` otherwise) and trains
         with fused Triton `c_zipsr4` / `c_adamw8bit` or `offload_master`.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.numpy import save_file as np_save_file
from safetensors.torch import save_file as pt_save_file

_LB_DIR = str(Path(__file__).resolve().parents[1])
if _LB_DIR not in sys.path:
    sys.path.insert(0, _LB_DIR)

import act_offload as ao  # noqa: E402
import fused_losses as fl  # noqa: E402
import gsq_rco as gr  # noqa: E402
import trismoe_entropy as te  # noqa: E402
from moe_pipeline.adapters import MoEModelAdapter, get_adapter  # noqa: E402
from moe_pipeline.common import (  # noqa: E402
    ActiveWindowEPExperts,
    EPShardedDenseExperts,
    EPShardedTQ158Experts,
    OPTIMIZER_CHOICES,
    PackedEPExperts,
    SE_QUANT_CHOICES,
    SignFlipTracker,
    build_expert_optimizers,
    gather_packed_across_ep,
    gather_packed_stack_tensors,
    load_continuous_latents_slice,
    load_continuous_tq158_latents_slice,
    parse_layer_spec,
    preserve_signbit_nonzero,
    unpack_signs_nd,
    _swiglu,
)


# ------------------------------------------------------------------------------------------------
# MoEvolve Expanded-k Teacher Context, Stop-Token Boost, RCO-Safe Router-KL, Checkpointing & S3
# ------------------------------------------------------------------------------------------------

DEFAULT_STOP_TOKENS: tuple[str, ...] = (
    "<|im_end|>",
    "</think>",
    "<|content_model_end_sampling|>",
    "<|content_text|>",
)


@contextlib.contextmanager
def expanded_teacher_topk(model, expand: int = 0, mult: float = 1.0):
    """MoEvolve: temporarily raise teacher `num_experts_per_tok` / `top_k` during teacher caching and restore on exit."""
    if int(expand) <= 0 and float(mult) <= 1.0:
        yield []
        return

    lm = (
        model.model.language_model
        if (hasattr(model, "model") and hasattr(model.model, "language_model"))
        else getattr(model, "model", model)
    )
    layers = getattr(lm, "layers", None) or []

    def _compute_new_k(orig_k: int, n_exp: int) -> int:
        if int(expand) > 0:
            new_k = orig_k + int(expand)
        else:
            new_k = max(orig_k + 1, int(round(orig_k * float(mult))))
        return max(1, min(max(1, n_exp), new_k))

    def _infer_n_exp(obj, fallback: int) -> int:
        for attr in ("num_experts", "n_routed_experts", "num_local_experts"):
            v = getattr(obj, attr, None)
            if isinstance(v, int) and v > 0:
                return v
        w = getattr(obj, "weight", None)
        if torch.is_tensor(w) and w.ndim >= 2:
            return int(w.shape[0])
        return fallback

    cfg_candidates = []
    for c_obj in (getattr(model, "config", None), getattr(lm, "config", None)):
        if c_obj is not None and all(c_obj is not x for x in cfg_candidates):
            cfg_candidates.append(c_obj)
    global_n_exp = 0
    for c_obj in cfg_candidates:
        global_n_exp = _infer_n_exp(c_obj, global_n_exp)

    saved: list[tuple[object, str, int, int]] = []
    seen_targets: set[tuple[int, str]] = set()

    def _patch(obj, attr: str, n_exp: int) -> None:
        key = (id(obj), attr)
        if key in seen_targets or not hasattr(obj, attr):
            return
        cur = getattr(obj, attr)
        if not isinstance(cur, int) or cur <= 0:
            return
        eff_n = max(cur, n_exp) if n_exp > 0 else cur
        new_k = _compute_new_k(cur, eff_n)
        setattr(obj, attr, new_k)
        saved.append((obj, attr, cur, new_k))
        seen_targets.add(key)

    try:
        for layer in layers:
            mlp = getattr(layer, "mlp", None)
            gate = getattr(mlp, "gate", None) if mlp is not None else None
            router = getattr(layer, "router", None)
            n_exp_l = global_n_exp
            if gate is not None:
                n_exp_l = _infer_n_exp(gate, n_exp_l)
            if router is not None:
                n_exp_l = _infer_n_exp(router, n_exp_l)
            if gate is not None:
                _patch(gate, "top_k", n_exp_l)
                _patch(gate, "num_experts_per_tok", n_exp_l)
            if mlp is not None:
                _patch(mlp, "top_k", n_exp_l)
                _patch(mlp, "num_experts_per_tok", n_exp_l)
            _patch(layer, "top_k", n_exp_l)
            _patch(layer, "num_experts_per_tok", n_exp_l)
        for c_obj in cfg_candidates:
            _patch(c_obj, "num_experts_per_tok", _infer_n_exp(c_obj, global_n_exp))
        yield saved
    finally:
        for obj, attr, orig_k, _new_k in saved:
            setattr(obj, attr, orig_k)


def resolve_stop_token_ids(
    model_dir: str = "",
    explicit_ids: str = "",
    stop_tokens: tuple[str, ...] = DEFAULT_STOP_TOKENS,
) -> list[int]:
    """Resolve stop/end-of-turn token IDs from explicit CSV spec or model tokenizer files."""
    if explicit_ids and str(explicit_ids).strip():
        out = []
        for part in str(explicit_ids).split(","):
            p = part.strip()
            if p:
                out.append(int(p))
        return sorted(set(out))

    if not model_dir:
        return []
    mdir = Path(model_dir)
    found: set[int] = set()

    # Fast pure-JSON resolution from tokenizer.json (no transformers dependency needed)
    tok_json = mdir / "tokenizer.json"
    if tok_json.is_file():
        try:
            data = json.loads(tok_json.read_text())
            added = data.get("added_tokens") or []
            for entry in added:
                content = entry.get("content")
                tid = entry.get("id")
                if content in stop_tokens and isinstance(tid, int) and tid >= 0:
                    found.add(tid)
            vocab = (data.get("model") or {}).get("vocab") or {}
            if isinstance(vocab, dict):
                for tok in stop_tokens:
                    tid = vocab.get(tok)
                    if isinstance(tid, int) and tid >= 0:
                        found.add(tid)
        except Exception:
            pass

    if not found:
        try:
            from transformers import AutoTokenizer

            tok_obj = AutoTokenizer.from_pretrained(str(mdir), trust_remote_code=False)
            for tok in stop_tokens:
                tid = tok_obj.convert_tokens_to_ids(tok)
                if isinstance(tid, int) and tid >= 0 and tid != getattr(tok_obj, "unk_token_id", None):
                    found.add(int(tid))
            eos_id = getattr(tok_obj, "eos_token_id", None)
            if not found and isinstance(eos_id, int) and eos_id >= 0:
                found.add(int(eos_id))
        except Exception:
            pass
    return sorted(found)


def _build_stop_token_weights(
    targets_flat: torch.Tensor,
    stop_ids_t: torch.Tensor | None,
    stop_token_boost: float,
) -> torch.Tensor | None:
    if stop_ids_t is None or stop_ids_t.numel() == 0 or float(stop_token_boost) == 1.0:
        return None
    tok_w = torch.ones((targets_flat.shape[0],), dtype=torch.float32, device=targets_flat.device)
    is_stop = torch.isin(targets_flat.to(torch.int64), stop_ids_t)
    if bool(is_stop.any().item()):
        tok_w = torch.where(is_stop, torch.full_like(tok_w, float(stop_token_boost)), tok_w)
    return tok_w


def weighted_topk_divergence_loss(
    student_logits: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_logp_t: torch.Tensor,
    token_weights: torch.Tensor | None = None,
    *,
    loss_type: str = "kl",
    temperature: float = 1.0,
    jsd_beta: float = 0.5,
    skew_alpha: float = 0.1,
) -> torch.Tensor:
    """Exact tail-preserving Top-K divergence with optional per-token weights `[N]` (active even when `ce_weight == 0`)."""
    if token_weights is None:
        return fl.topk_divergence_loss(
            student_logits, topk_idx, topk_logp_t,
            loss_type=loss_type, temperature=temperature,
            jsd_beta=jsd_beta, skew_alpha=skew_alpha,
        )
    z = student_logits.float()
    if temperature != 1.0:
        z = z / temperature
    logp_s_full = F.log_softmax(z, dim=-1)
    logp_s_top = logp_s_full.gather(-1, topk_idx.to(torch.int64))
    p_s_top = logp_s_top.exp()
    p_s_tail = (1.0 - p_s_top.sum(dim=-1, keepdim=True)).clamp(min=1e-7)
    logp_s_tail = torch.log(p_s_tail)

    logp_t_top = topk_logp_t.float()
    p_t_top = logp_t_top.exp()
    p_t_tail = (1.0 - p_t_top.sum(dim=-1, keepdim=True)).clamp(min=0.0)
    logp_t_tail = torch.log(p_t_tail.clamp(min=1e-12))

    p_t = torch.cat([p_t_top, p_t_tail], dim=-1)
    logp_t = torch.cat([logp_t_top, logp_t_tail], dim=-1)
    p_s = torch.cat([p_s_top, p_s_tail], dim=-1)
    logp_s = torch.cat([logp_s_top, logp_s_tail], dim=-1)

    div_tok = fl._divergence_from_probs(p_t, logp_t, p_s, logp_s, loss_type, jsd_beta=jsd_beta, skew_alpha=skew_alpha)
    tw = token_weights.to(device=div_tok.device, dtype=torch.float32).reshape(-1)
    div = (div_tok * tw).sum() / tw.sum().clamp_min(1e-8)
    if temperature != 1.0:
        div = div * (temperature * temperature)
    return div


class _WeightedChunkedLMHeadTopKLossFn(torch.autograd.Function):
    """Chunked `lm_head` + per-token-weighted Top-K divergence (+ optional CE) with zero `[N, V]` VRAM spikes."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        topk_idx: torch.Tensor,
        topk_logp_t: torch.Tensor,
        targets: torch.Tensor | None,
        token_weights: torch.Tensor,
        ce_weight: float,
        loss_type: str,
        temperature: float,
        jsd_beta: float,
        skew_alpha: float,
        chunk_size: int,
        logit_softcap: float = 0.0,
    ):
        N = hidden.shape[0]
        need_h = hidden.requires_grad
        need_w = weight.requires_grad
        need_b = (bias is not None and bias.requires_grad)

        grad_h = torch.zeros_like(hidden) if need_h else None
        grad_w = torch.zeros_like(weight, dtype=torch.float32) if need_w else None
        grad_b = torch.zeros_like(bias, dtype=torch.float32) if need_b else None

        tw_all = token_weights.detach().float().reshape(-1)
        w_sum_total = float(tw_all.sum().clamp_min(1e-8).item())

        tot_loss = 0.0
        tot_div = 0.0
        tot_ce = 0.0
        w_f32 = weight.detach().float()
        b_f32 = bias.detach().float() if bias is not None else None

        for c0 in range(0, N, chunk_size):
            c1 = min(N, c0 + chunk_size)
            tw_c = tw_all[c0:c1]
            c_frac = float(tw_c.sum().item()) / w_sum_total
            if c_frac <= 0.0:
                continue
            h_c = hidden[c0:c1].detach().float().requires_grad_(need_h)
            w_c = w_f32.requires_grad_(need_w)
            b_c = b_f32.requires_grad_(need_b) if b_f32 is not None else None

            with torch.enable_grad():
                logits_c = F.linear(h_c, w_c, b_c)
                if logit_softcap > 0.0:
                    logits_c = torch.tanh(logits_c / logit_softcap) * logit_softcap
                div_c = weighted_topk_divergence_loss(
                    logits_c, topk_idx[c0:c1], topk_logp_t[c0:c1], tw_c,
                    loss_type=loss_type, temperature=temperature,
                    jsd_beta=jsd_beta, skew_alpha=skew_alpha,
                )
                if ce_weight > 0.0 and targets is not None:
                    ce_tok = F.cross_entropy(logits_c, targets[c0:c1].to(torch.long), reduction="none")
                    ce_c = (ce_tok * tw_c).sum() / tw_c.sum().clamp_min(1e-8)
                    loss_c = ((1.0 - ce_weight) * div_c + ce_weight * ce_c) * c_frac
                    tot_ce += float(ce_c.detach().item()) * c_frac
                else:
                    loss_c = div_c * c_frac

                tot_div += float(div_c.detach().item()) * c_frac
                tot_loss += float(loss_c.detach().item())

                req = []
                if need_h:
                    req.append(h_c)
                if need_w:
                    req.append(w_c)
                if need_b:
                    req.append(b_c)
                if req:
                    grads = torch.autograd.grad(loss_c, req, retain_graph=False, create_graph=False)
                    gi = 0
                    if need_h:
                        grad_h[c0:c1] = grads[gi].to(hidden.dtype)
                        gi += 1
                    if need_w:
                        grad_w.add_(grads[gi])
                        gi += 1
                    if need_b:
                        grad_b.add_(grads[gi])

        ctx.save_for_backward(
            grad_h if grad_h is not None else torch.empty(0),
            grad_w.to(weight.dtype) if grad_w is not None else torch.empty(0),
            grad_b.to(bias.dtype) if grad_b is not None else torch.empty(0),
        )
        ctx.flags = (need_h, need_w, need_b)
        dev = hidden.device
        return (
            torch.tensor(tot_loss, dtype=torch.float32, device=dev),
            torch.tensor(tot_div, dtype=torch.float32, device=dev),
            torch.tensor(tot_ce, dtype=torch.float32, device=dev),
        )

    @staticmethod
    def backward(ctx, grad_loss, _grad_div, _grad_ce):
        gh, gw, gb = ctx.saved_tensors
        need_h, need_w, need_b = ctx.flags
        scale = grad_loss.float()
        out_h = (gh * scale.to(gh.dtype)) if need_h else None
        out_w = (gw * scale.to(gw.dtype)) if need_w else None
        out_b = (gb * scale.to(gb.dtype)) if need_b else None
        return out_h, out_w, out_b, None, None, None, None, None, None, None, None, None, None, None


def weighted_chunked_lm_head_topk_loss(
    hidden_flat: torch.Tensor,
    lm_head_weight: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_logp_t: torch.Tensor,
    token_weights: torch.Tensor,
    *,
    targets: torch.Tensor | None = None,
    lm_head_bias: torch.Tensor | None = None,
    ce_weight: float = 0.0,
    loss_type: str = "kl",
    temperature: float = 1.0,
    jsd_beta: float = 0.5,
    skew_alpha: float = 0.1,
    chunk_size: int = 1024,
    logit_softcap: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _WeightedChunkedLMHeadTopKLossFn.apply(
        hidden_flat, lm_head_weight, lm_head_bias,
        topk_idx, topk_logp_t, targets, token_weights,
        float(ce_weight), str(loss_type), float(temperature),
        float(jsd_beta), float(skew_alpha), int(max(1, chunk_size)),
        float(logit_softcap),
    )


def build_rco_old_to_new(
    keep_idx: torch.Tensor,
    n_orig: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build `[n_orig]` int64 lookup mapping original expert IDs -> kept local IDs `[0..E_kept-1]` (`-1` if pruned)."""
    keep_1d = keep_idx.detach().to(torch.int64).reshape(-1).cpu()
    n_eff = max(int(n_orig), int(keep_1d.max().item()) + 1 if keep_1d.numel() > 0 else 0)
    o2n = torch.full((n_eff,), -1, dtype=torch.int64)
    if keep_1d.numel() > 0:
        o2n[keep_1d] = torch.arange(keep_1d.numel(), dtype=torch.int64)
    return o2n.to(device) if device is not None else o2n


def rco_safe_router_kl_loss(
    student_routers: dict[int, torch.Tensor],
    teacher_routers: dict[int, torch.Tensor] | None = None,
    *,
    teacher_router_idx: dict[int, torch.Tensor] | None = None,
    teacher_router_vals: dict[int, torch.Tensor] | None = None,
    vals_mode: str = "logits",
    rco_keep: dict[int, torch.Tensor] | None = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """RCO-safe mean per-layer Router-KL supporting both full teacher router logits and top-K `(router_idx, vals)`.

    When `--rco-mask` (`rco_keep`) prunes experts (e.g. `256E -> 128E`), maps teacher expert IDs `[0..E_orig-1]`
    onto kept local indices `[0..E_kept-1]` via `old_to_new`, drops pruned experts (ZERO CUDA OOB!), and
    renormalizes the surviving teacher distribution before computing KL(p_T_surv || p_S).
    """
    dev = next((t.device for t in student_routers.values()), torch.device("cpu"))
    temp = float(temperature)
    losses: list[torch.Tensor] = []

    if teacher_router_idx is not None and teacher_router_vals is not None:
        common = sorted(set(student_routers.keys()) & set(teacher_router_idx.keys()) & set(teacher_router_vals.keys()))
        for lid in common:
            zs_raw = student_routers[lid].float()
            e_s = int(zs_raw.shape[-1])
            zs = zs_raw.reshape(-1, e_s)
            t_idx = teacher_router_idx[lid].to(device=zs.device, dtype=torch.int64)
            t_val = teacher_router_vals[lid].detach().to(device=zs.device, dtype=torch.float32)
            k_dim = int(t_idx.shape[-1])
            t_idx = t_idx.reshape(-1, k_dim)
            t_val = t_val.reshape(-1, k_dim)
            n_min = min(zs.shape[0], t_idx.shape[0], t_val.shape[0])
            if n_min == 0:
                continue
            zs, t_idx, t_val = zs[:n_min], t_idx[:n_min], t_val[:n_min]

            if vals_mode == "probs":
                p_raw = t_val.clamp_min(0.0)
            elif vals_mode == "logp":
                p_raw = (t_val / temp).exp() if temp != 1.0 else t_val.exp()
            else:
                p_raw = F.softmax(t_val / temp, dim=-1)

            if rco_keep is not None and lid in rco_keep:
                keep_l = rco_keep[lid]
                max_idx = int(t_idx.max().item()) if t_idx.numel() > 0 else 0
                o2n = build_rco_old_to_new(keep_l, max_idx + 1, device=zs.device)
                in_rng = (t_idx >= 0) & (t_idx < o2n.shape[0])
                safe_raw = t_idx.clamp(0, max(0, o2n.shape[0] - 1))
                mapped = torch.where(in_rng, o2n[safe_raw], torch.full_like(t_idx, -1))
            else:
                mapped = torch.where((t_idx >= 0) & (t_idx < e_s), t_idx, torch.full_like(t_idx, -1))

            valid = (mapped >= 0) & (mapped < e_s)
            p_surv = torch.where(valid, p_raw, torch.zeros_like(p_raw))
            p_sum = p_surv.sum(dim=-1, keepdim=True)
            has_surv = p_sum.squeeze(-1) > 1e-8
            if not bool(has_surv.any().item()):
                continue

            p_norm = p_surv[has_surv] / p_sum[has_surv].clamp_min(1e-12)
            g_idx = mapped[has_surv].clamp(0, max(0, e_s - 1))
            logp_s = F.log_softmax(zs[has_surv] / temp, dim=-1)
            logp_s_sel = logp_s.gather(-1, g_idx)
            logp_t_sel = torch.log(p_norm.clamp_min(1e-12))
            kl = torch.where(p_norm > 1e-12, p_norm * (logp_t_sel - logp_s_sel), torch.zeros_like(p_norm)).sum(dim=-1).mean()
            losses.append(kl)
    elif teacher_routers is not None:
        common = sorted(set(student_routers.keys()) & set(teacher_routers.keys()))
        for lid in common:
            zs = student_routers[lid].float()
            zt = teacher_routers[lid].detach().to(device=zs.device, dtype=torch.float32)
            e_s = int(zs.shape[-1])
            if int(zt.shape[-1]) != e_s and rco_keep is not None and lid in rco_keep:
                keep_l = rco_keep[lid].to(device=zs.device, dtype=torch.int64)
                zt = zt.index_select(-1, keep_l)
            zs_2d = zs.reshape(-1, e_s)
            zt_2d = zt.reshape(-1, int(zt.shape[-1]))
            n_min = min(zs_2d.shape[0], zt_2d.shape[0])
            if n_min == 0 or int(zt_2d.shape[-1]) != e_s:
                continue
            zs_2d, zt_2d = zs_2d[:n_min], zt_2d[:n_min]
            logp_s = F.log_softmax(zs_2d / temp, dim=-1)
            logp_t = F.log_softmax(zt_2d / temp, dim=-1)
            p_t = logp_t.exp()
            kl = (p_t * (logp_t - logp_s)).sum(dim=-1).mean()
            losses.append(kl)

    if not losses:
        return torch.zeros((), dtype=torch.float32, device=dev)
    out = torch.stack(losses).mean()
    if temp != 1.0:
        out = out * (temp * temp)
    return out


def _async_s3_upload(files: list[Path], bucket: str, prefix: str, log=print) -> threading.Thread:
    """Spawn a non-blocking daemon thread uploading checkpoint files to S3-compatible object storage."""
    clean_prefix = prefix.strip("/")
    if clean_prefix:
        clean_prefix += "/"

    def _worker() -> None:
        try:
            import boto3

            s3 = boto3.client(
                "s3",
                endpoint_url=(
                    os.environ.get("S3_ENDPOINT")
                    or os.environ.get("S3_ENDPOINT_URL")
                    or os.environ.get("AWS_ENDPOINT_URL")
                ),
                aws_access_key_id=os.environ.get("S3_RW_ACCESS_KEY_ID") or os.environ.get("AWS_ACCESS_KEY_ID"),
                aws_secret_access_key=(
                    os.environ.get("S3_RW_SECRET_ACCESS_KEY") or os.environ.get("AWS_SECRET_ACCESS_KEY")
                ),
                region_name=os.environ.get("S3_REGION") or "us-east-1",
            )
            bkt = bucket or os.environ.get("S3_BUCKET") or ""
            if not bkt:
                log("[Stage2-S3] Skipping upload: no --s3-bucket or S3_BUCKET configured")
                return
            for p in files:
                if p.exists():
                    key = clean_prefix + p.name
                    s3.upload_file(str(p), bkt, key)
                    log(f"[Stage2-S3] Uploaded {p.name} -> s3://{bkt}/{key}")
        except Exception as exc:
            log(f"[Stage2-S3] Async upload warning: {exc}")

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    return th


def rotate_periodic_checkpoints(out_path: Path, max_keep: int = 3) -> list[Path]:
    """Delete oldest `*_step*.safetensors` periodic checkpoints beyond `max_keep` while ALWAYS keeping `*_best`."""
    if int(max_keep) <= 0:
        return []
    stem = out_path.stem
    suffix = out_path.suffix
    parent = out_path.parent
    import re

    def _step_sort_key(p: Path) -> tuple[int, str]:
        m = re.search(r"_step(\d+)$", p.stem)
        return (int(m.group(1)) if m else -1, p.name)

    # Match only step-tagged main artifact files (exclude companion .routers/.healed_fp32/.loop_gates)
    step_ckpts = sorted(
        (
            p for p in parent.glob(f"{stem}_step*{suffix}")
            if not p.name.endswith((".routers.safetensors", ".healed_fp32.safetensors", ".loop_gates.safetensors"))
        ),
        key=_step_sort_key,
    )
    removed: list[Path] = []
    if len(step_ckpts) > int(max_keep):
        for old_p in step_ckpts[: len(step_ckpts) - int(max_keep)]:
            for cand in (
                old_p,
                old_p.with_name(f"{old_p.stem}.routers.safetensors"),
                old_p.with_suffix(".healed_fp32.safetensors"),
                old_p.with_suffix(".loop_gates.safetensors"),
            ):
                if cand.exists():
                    cand.unlink(missing_ok=True)
                    removed.append(cand)
    return removed


# ------------------------------------------------------------------------------------------------
# Attention + Shared-Expert Healing LoRA (exact FP32 merge, architecture-agnostic)
# ------------------------------------------------------------------------------------------------

class HealingLoRALinear(nn.Module):
    """Wraps a frozen `nn.Linear` with a low-rank FP32 LoRA branch (`B=0` init = exact identity)."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.rank, base.in_features), dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, self.rank), dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return y + delta.to(y.dtype)

    @torch.no_grad()
    def merged_weight_fp32(self) -> torch.Tensor:
        w = self.base.weight.detach().float()
        delta = (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scale
        return w + delta


_HEAL_KEYWORDS = (".self_attn.", ".linear_attn.", ".shared_expert.", ".shared_experts.", ".attn_proj")
_HEAL_SKIP = (
    "indexer", "conv1d", "norm", "shared_expert_gate", "f_a_proj", "f_b_proj",
    "lm_head", ".router", ".mlp.gate", "sink_proj", "sconv.weight_proj", "relative_position_bias",
)


def attach_healing_lora(
    model: nn.Module,
    rank: int = 16,
    alpha: float = 32.0,
) -> list[tuple[str, HealingLoRALinear]]:
    """Attach FP32 `HealingLoRALinear` to attention & shared-expert linears across Qwen4/GLM-5.3/Synthetic models."""
    wrapped: list[tuple[str, HealingLoRALinear]] = []
    targets: list[tuple[nn.Module, str, str, nn.Linear]] = []
    for full_name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if not any(kw in full_name for kw in _HEAL_KEYWORDS):
            continue
        low = full_name.lower()
        if any(sk in low for sk in _HEAL_SKIP):
            continue
        parent_name, leaf = full_name.rsplit(".", 1)
        targets.append((model.get_submodule(parent_name), leaf, full_name, mod))
    for parent, leaf, full_name, lin in targets:
        hl = HealingLoRALinear(lin, rank=rank, alpha=alpha)
        setattr(parent, leaf, hl)
        wrapped.append((full_name, hl))
    return wrapped


@torch.no_grad()
def export_healed_weights_fp32(wrapped: list[tuple[str, HealingLoRALinear]], out_path: Path) -> None:
    """Save exact FP32-merged Healing LoRA base weights to safetensors."""
    tensors = {f"{full_name}.weight": hl.merged_weight_fp32().cpu().contiguous() for full_name, hl in wrapped}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out_path) + ".part"
    pt_save_file(tensors, tmp)
    os.replace(tmp, out_path)


def _select_super_experts_by_weight_norm_ep(
    dn_local: torch.Tensor,
    se_topk: int,
    world: int = 1,
    rank: int = 0,
) -> list[int]:
    """Select top-`se_topk` global Super-Expert IDs from `down_proj` outlier weight norm across EP ranks."""
    if se_topk <= 0:
        return []
    abs_dn = dn_local.detach().float().abs().reshape(dn_local.shape[0], -1)
    scores_loc = (abs_dn.amax(dim=1) * torch.sqrt(abs_dn.pow(2).mean(dim=1) + 1e-12)).cpu().numpy().astype(np.float32)
    if world > 1:
        gathered = [None] * world if rank == 0 else None
        dist.gather_object(scores_loc, gathered, dst=0)
        bcast = [None]
        if rank == 0:
            scores_all = np.concatenate(gathered, axis=0)
            k = min(int(se_topk), int(scores_all.size))
            top_idx = sorted(int(x) for x in np.argsort(-scores_all)[:k].tolist())
            bcast = [top_idx]
        dist.broadcast_object_list(bcast, src=0)
        return bcast[0]
    k = min(int(se_topk), int(scores_loc.size))
    return sorted(int(x) for x in np.argsort(-scores_loc)[:k].tolist())


@torch.no_grad()
def eval_per_domain_nll(
    model,
    eval_by_domain: dict[str, torch.Tensor],
    device: torch.device,
    max_seqs_per_domain: int = 32,
    batch_seqs: int = 2,
) -> dict[str, float]:
    model.eval()
    results = {}
    tot_nll, tot_tok = 0.0, 0
    for dom, seqs in eval_by_domain.items():
        seqs = seqs[:max_seqs_per_domain]
        dom_nll, dom_tok = 0.0, 0
        for s0 in range(0, seqs.shape[0], batch_seqs):
            ids = seqs[s0: s0 + batch_seqs].to(device, torch.long)
            logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :].float()
            targets = ids[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
            dom_nll += float(loss.item())
            dom_tok += int(targets.numel())
        nll = dom_nll / max(1, dom_tok)
        results[dom] = round(nll, 5)
        tot_nll += dom_nll
        tot_tok += dom_tok
    results["overall_nll"] = round(tot_nll / max(1, tot_tok), 5)
    results["overall_ppl"] = round(math.exp(min(20.0, tot_nll / max(1, tot_tok))), 4)
    return results


def _dequant_gguf_expert_slice(tensor, e0: int, e1: int) -> torch.Tensor:
    """Dequantize `[e0:e1]` experts of a 3D GGUF expert tensor `[E, d_out, d_in]` to BF16."""
    import gguf

    arr = tensor.data[e0:e1]
    if tensor.tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
        out = np.asarray(arr, dtype=np.float32)
    else:
        out = gguf.quants.dequantize(arr, tensor.tensor_type).astype(np.float32, copy=False)
    return torch.from_numpy(np.ascontiguousarray(out)).to(torch.bfloat16)


def _load_overlay_maps(
    super_experts_path: str = "",
    bias_correction_path: str = "",
) -> tuple[dict[int, dict[str, np.ndarray]], dict[int, np.ndarray]]:
    """Load optional per-layer down-proj Super-Expert and KBVQ channel bias overlays."""
    import re

    se_map: dict[int, dict[str, np.ndarray]] = {}
    bias_map: dict[int, np.ndarray] = {}
    pat = re.compile(r"(?:layers|blk)\.(\d+)\.(?:mlp\.experts\.)?(?:ffn_)?down")
    if super_experts_path:
        with safe_open(super_experts_path, framework="np") as f:
            keys = set(f.keys())
            for k in sorted(keys):
                if not k.endswith(".se_ids"):
                    continue
                stem = k[:-len(".se_ids")]
                w_key = f"{stem}.se_weights"
                if w_key not in keys:
                    continue
                m = pat.search(stem)
                if m:
                    se_map[int(m.group(1))] = {
                        "se_ids": np.asarray(f.get_tensor(k), dtype=np.int32),
                        "se_weights": np.asarray(f.get_tensor(w_key)),
                    }
    if bias_correction_path:
        with safe_open(bias_correction_path, framework="np") as f:
            for k in f.keys():
                m = pat.search(k)
                if m:
                    bias_map[int(m.group(1))] = np.asarray(f.get_tensor(k), dtype=np.float32)
    return se_map, bias_map


def attach_artifact_to_model(
    adapter: MoEModelAdapter,
    model,
    artifact_path: str,
    e0: int,
    e1: int,
    device: torch.device,
    *,
    window_start: int = -1,
    window_end: int = -1,
    train_scales_only: bool = False,
    latent_dtype: torch.dtype = torch.bfloat16,
    latents_dir: str = "",
    tq158_layers: str = "",
    tequila_lambda: float = 1e-3,
    als_iters: int = 2,
    se_topk: int = 0,
    spqr_ratio: float = 0.0,
    se_quant: str = "fp16",
    kbvq_bias: bool = False,
    model_dir: str = "",
    hf_fp8_dir: str = "",
    rco_keep: dict[int, torch.Tensor] | None = None,
    cliff_teacher: str = "",
    super_experts: str = "",
    bias_correction: str = "",
    world: int = 1,
    rank: int = 0,
    log=print,
):
    """Attach packed LittleBit / TQ1_58 experts (plus optional active Tier 2B window, cliff-teacher layers & overlays) to `model`."""
    for p in model.parameters():
        p.requires_grad_(False)

    lat_p = Path(latents_dir) if latents_dir else None
    sparse = adapter.sparse_layer_indices(model)
    tq_override = parse_layer_spec(tq158_layers)
    se_map, bias_map = _load_overlay_maps(super_experts, bias_correction)
    cliff_tensors = {}
    if cliff_teacher:
        import gguf

        c_reader = gguf.GGUFReader(cliff_teacher)
        cliff_tensors = {ct.name: ct for ct in c_reader.tensors}

    active_mods = []
    packed_mods = []
    n_cliff = 0

    stacks: dict[str, dict] = {}
    all_keys: set[str] = set()
    st_file = safe_open(artifact_path, framework="np") if (artifact_path and os.path.exists(artifact_path)) else None
    try:
        if st_file is not None:
            md = st_file.metadata() or {}
            stacks = json.loads(md.get("stacks", "{}"))
            all_keys = set(st_file.keys())

        for L_idx in sparse:
            layer_key = f"{adapter.prefix_base}.layers.{L_idx}.mlp.experts"
            gu_key = f"{layer_key}.gate_up"
            dn_key = f"{layer_key}.down"
            in_artifact = (st_file is not None) and (gu_key in stacks) and (dn_key in stacks)
            in_window = (window_start <= L_idx <= window_end)

            if in_artifact:
                gu_info = stacks[gu_key]
                dn_info = stacks[dn_key]
                gu_fmt = str(gu_info.get("format", ""))
                if gu_fmt.startswith("nestquant_e8") or f"{gu_key}.e8.codes" in all_keys:
                    import nestquant_flute_export as nqe

                    def _decode_e8_stack(sname: str, sinfo: dict) -> torch.Tensor:
                        base = f"{layer_key}.{sname}"
                        pk_d = {
                            "codes": st_file.get_tensor(f"{base}.e8.codes")[e0:e1],
                            "scales": st_file.get_tensor(f"{base}.e8.scales")[e0:e1],
                            "q": int(sinfo.get("q", 4)),
                            "group_size": int(sinfo.get("group_size", 128)),
                        }
                        return torch.from_numpy(nqe.decode_nestquant_e8(pk_d)).to(torch.bfloat16).contiguous()

                    gu_e8_t = _decode_e8_stack("gate_up", gu_info)
                    dn_e8_t = _decode_e8_stack("down", dn_info)
                    mod = EPShardedDenseExperts(gu_e8_t, dn_e8_t, e0, e1, swiglu_limit=adapter.swiglu_limit)
                    adapter.set_layer_experts(model, L_idx, mod)
                    continue
                is_tq158 = (
                    gu_fmt == "tq158"
                    or f"{gu_key}.tq158.packed" in all_keys
                )
                if is_tq158:
                    layer_pack = {}
                    for sname in ("gate_up", "down"):
                        base = f"{layer_key}.{sname}"
                        d = {
                            "tq158.packed": st_file.get_tensor(f"{base}.tq158.packed"),
                            "tq158.scales": st_file.get_tensor(f"{base}.tq158.scales"),
                        }
                        for opt_leaf in (
                            "tq158.bias", "lb.bias", "se_ids", "se_weights",
                            "lb.sparse_row_ptr", "lb.sparse_col_idx", "lb.sparse_val",
                        ):
                            tk = f"{base}.{opt_leaf}"
                            if tk in all_keys:
                                d[opt_leaf] = st_file.get_tensor(tk)
                        layer_pack[sname] = d

                    tq_lat_init = None
                    if in_window and lat_p is not None:
                        tq_lat_init = load_continuous_tq158_latents_slice(lat_p, L_idx, e0, e1, world, rank)
                        if tq_lat_init is not None:
                            log(f"[Stage2 L{L_idx:02d}] Loaded continuous Stage-1 BF16 TQ1_58 latents from {lat_p}")
                    lam_l = float(gu_info.get("tequila_lambda", tequila_lambda))
                    bmode_l = bool(gu_info.get("bias_mode", True))
                    eff_se_quant = se_quant if se_quant != "fp16" else str(gu_info.get("se_quant", se_quant))
                    has_sp = "lb.sparse_val" in layer_pack["gate_up"] or "lb.sparse_val" in layer_pack["down"]
                    mod = EPShardedTQ158Experts.from_packed(
                        layer_pack, e0, e1,
                        d_in=int(gu_info["d_in"]),
                        d_gu_out=int(gu_info["d_out"]),
                        d_dn_out=int(dn_info["d_out"]),
                        d_mid=int(dn_info["d_in"]),
                        live_latents=in_window,
                        latents_init=tq_lat_init,
                        tequila_lambda=lam_l,
                        bias_mode=bmode_l,
                        train_scales=(in_window or train_scales_only),
                        train_bias=(kbvq_bias and (in_window or train_scales_only)),
                        train_sparse=(has_sp and (in_window or train_scales_only)),
                        swiglu_limit=adapter.swiglu_limit,
                        latent_dtype=latent_dtype,
                        se_quant=eff_se_quant,
                    )
                    if in_window:
                        active_mods.append((L_idx, mod))
                    adapter.set_layer_experts(model, L_idx, mod)
                    continue

                r_gu, r_dn = gu_info["rank"], dn_info["rank"]
                layer_pack = {}
                for sname in ("gate_up", "down"):
                    st_info = stacks[f"{layer_key}.{sname}"]
                    d = {}
                    for pfx in st_info["paths"]:
                        base = f"{layer_key}.{sname}.{pfx}"
                        for leaf in ("u_bits", "v_bits", "h", "g", "l"):
                            d[f"{pfx}.{leaf}"] = st_file.get_tensor(f"{base}.{leaf}")
                    if st_info.get("shared_rank", 0) > 0:
                        sbase = f"{layer_key}.{sname}.shared"
                        for leaf in ("u_bits", "v_bits", "h", "g", "l", "alpha"):
                            d[f"shared.{leaf}"] = st_file.get_tensor(f"{sbase}.{leaf}")
                        if f"{sbase}.group_ids" in all_keys:
                            d["shared.group_ids"] = st_file.get_tensor(f"{sbase}.group_ids").astype(np.int32)
                    layer_pack[sname] = d
                if L_idx in se_map:
                    layer_pack["down"]["se"] = se_map[L_idx]
                if L_idx in bias_map:
                    layer_pack["down"]["bias"] = bias_map[L_idx]

                if in_window:
                    prefixes = tuple(stacks[f"{layer_key}.gate_up"]["paths"])
                    inits = None
                    if lat_p is not None:
                        inits = load_continuous_latents_slice(lat_p, L_idx, e0, e1, world, rank, prefixes)
                        if inits is not None:
                            for sname in ("gate_up", "down"):
                                for k_lat, v_lat in list(inits[sname].items()):
                                    if k_lat.endswith(("_u", "_v")):
                                        inits[sname][k_lat] = preserve_signbit_nonzero(v_lat)
                            log(f"[Stage2 L{L_idx:02d}] Loaded continuous Stage-1 BF16 latents from {lat_p}")
                    if inits is None:
                        inits = {}
                        for sname, rk in (("gate_up", r_gu), ("down", r_dn)):
                            d = layer_pack[sname]
                            init_d = {}
                            for pfx in prefixes:
                                su = torch.from_numpy(unpack_signs_nd(d[f"{pfx}.u_bits"][e0:e1], rk)).float()
                                sv = torch.from_numpy(unpack_signs_nd(d[f"{pfx}.v_bits"][e0:e1], rk)).float()
                                h_t = torch.from_numpy(d[f"{pfx}.h"][e0:e1].astype(np.float32))
                                g_t = torch.from_numpy(d[f"{pfx}.g"][e0:e1].astype(np.float32))
                                l_t = torch.from_numpy(d[f"{pfx}.l"][e0:e1].astype(np.float32))
                                sl = l_t.abs().clamp_min(1e-8).sqrt()
                                init_d[f"{pfx}_u"] = su * (h_t.abs().clamp_min(1e-5).unsqueeze(-1) * sl.unsqueeze(1))
                                init_d[f"{pfx}_v"] = sv * (g_t.abs().clamp_min(1e-5).unsqueeze(-1) * sl.unsqueeze(1))
                                init_d[f"{pfx}_h"] = h_t
                                init_d[f"{pfx}_g"] = g_t
                                init_d[f"{pfx}_l"] = l_t
                            if "shared.u_bits" in d:
                                rk_s = int(d["shared.l"].shape[-1])
                                su_s = torch.from_numpy(unpack_signs_nd(d["shared.u_bits"], rk_s)).float()
                                sv_s = torch.from_numpy(unpack_signs_nd(d["shared.v_bits"], rk_s)).float()
                                hs = torch.from_numpy(d["shared.h"].astype(np.float32))
                                gs = torch.from_numpy(d["shared.g"].astype(np.float32))
                                ls = torch.from_numpy(d["shared.l"].astype(np.float32))
                                sls = ls.abs().clamp_min(1e-8).sqrt()
                                if su_s.ndim == 3:
                                    init_d["shared_u"] = su_s * (hs.abs().clamp_min(1e-5).unsqueeze(-1) * sls.unsqueeze(1))
                                    init_d["shared_v"] = sv_s * (gs.abs().clamp_min(1e-5).unsqueeze(-1) * sls.unsqueeze(1))
                                else:
                                    init_d["shared_u"] = su_s * (hs.abs().clamp_min(1e-5).unsqueeze(-1) * sls.unsqueeze(0))
                                    init_d["shared_v"] = sv_s * (gs.abs().clamp_min(1e-5).unsqueeze(-1) * sls.unsqueeze(0))
                                init_d["shared_h"] = hs
                                init_d["shared_g"] = gs
                                init_d["shared_l"] = ls
                                init_d["shared_alpha"] = torch.from_numpy(d["shared.alpha"][e0:e1].astype(np.float32))
                                if "shared.group_ids" in d:
                                    init_d["shared_group_ids"] = torch.from_numpy(
                                        d["shared.group_ids"][e0:e1].astype(np.int32).copy()
                                    )
                            inits[sname] = init_d
                    mod = ActiveWindowEPExperts(
                        inits["gate_up"], inits["down"], e0, e1,
                        swiglu_limit=adapter.swiglu_limit, latent_dtype=latent_dtype,
                    )
                    active_mods.append((L_idx, mod))
                else:
                    mod = PackedEPExperts(
                        layer_pack, e0, e1, r_gu, r_dn,
                        swiglu_limit=adapter.swiglu_limit, train_scales=train_scales_only,
                        se_quant=se_quant,
                    )
                    packed_mods.append(mod)
                adapter.set_layer_experts(model, L_idx, mod)
                continue

            # Layer absent from artifact: check --cliff-teacher GGUF first, then TQ1_58 override, then frozen dense teacher
            if cliff_teacher:
                g_name = f"blk.{L_idx}.ffn_gate_exps.weight"
                u_name = f"blk.{L_idx}.ffn_up_exps.weight"
                d_name = f"blk.{L_idx}.ffn_down_exps.weight"
                if g_name in cliff_tensors and u_name in cliff_tensors and d_name in cliff_tensors:
                    g_loc = _dequant_gguf_expert_slice(cliff_tensors[g_name], e0, e1)
                    u_loc = _dequant_gguf_expert_slice(cliff_tensors[u_name], e0, e1)
                    gu_loc = torch.cat([g_loc, u_loc], dim=1).contiguous()
                    dn_loc = _dequant_gguf_expert_slice(cliff_tensors[d_name], e0, e1)
                    mod = EPShardedDenseExperts(gu_loc, dn_loc, e0, e1, swiglu_limit=adapter.swiglu_limit)
                    adapter.set_layer_experts(model, L_idx, mod)
                    n_cliff += 1
                    continue
                if not model_dir:
                    raise KeyError(
                        f"Layer {L_idx} missing from {artifact_path} and not provided by --cliff-teacher {cliff_teacher!r}"
                    )
            if not model_dir:
                raise KeyError(
                    f"Layer {L_idx} missing from {artifact_path} and neither --cliff-teacher nor --model-dir was provided"
                )
            keep_l = rco_keep[L_idx] if rco_keep is not None else None
            if L_idx in tq_override:
                gu_d, dn_d = adapter.load_layer_experts_dense(
                    model_dir, hf_fp8_dir or None, L_idx, e0, e1, torch.device("cpu"), keep_indices=keep_l,
                )
                se_ids_l = _select_super_experts_by_weight_norm_ep(dn_d, se_topk, world=world, rank=rank) if se_topk > 0 else []
                mod = EPShardedTQ158Experts.from_dense(
                    gu_d, dn_d, e0, e1,
                    se_ids=se_ids_l if se_ids_l else None,
                    spqr_ratio=spqr_ratio,
                    als_iters=als_iters,
                    tequila_lambda=tequila_lambda,
                    bias_mode=True,
                    live_latents=in_window,
                    kbvq_bias=kbvq_bias,
                    train_scales=(in_window or train_scales_only),
                    train_sparse=(spqr_ratio > 0.0 and (in_window or train_scales_only)),
                    swiglu_limit=adapter.swiglu_limit,
                    latent_dtype=latent_dtype,
                    se_quant=se_quant,
                )
                if in_window:
                    active_mods.append((L_idx, mod))
                adapter.set_layer_experts(model, L_idx, mod)
                log(f"[Stage2 L{L_idx:02d}] Initialized TQ1_58 from teacher (live={in_window}, se={se_ids_l}, spqr={spqr_ratio:g})")
            else:
                mod = adapter.build_teacher_experts_module(
                    model_dir, hf_fp8_dir or None, L_idx, e0, e1, device, keep_indices=keep_l,
                )
                adapter.set_layer_experts(model, L_idx, mod)
                log(f"[Stage2 L{L_idx:02d}] Kept frozen dense teacher experts (hybrid layer)")
    finally:
        if st_file is not None:
            st_file.__exit__(None, None, None)

    model.to(device)
    if device.type == "cuda":
        for pmod in packed_mods:
            pmod.enable_fast_bmm(device)
    if n_cliff > 0 or se_map or bias_map:
        log(f"[Stage2] Attached {len(packed_mods)} packed + {len(active_mods)} active LittleBit layers, "
            f"{n_cliff} cliff-teacher layers, {len(se_map)} SE overlays, {len(bias_map)} bias overlays")
    return active_mods


def find_router_parameters(adapter: MoEModelAdapter, model) -> list[tuple[int, str, torch.nn.Parameter]]:
    """Find MoE router parameters across sparse layers (`mlp.gate`, `router`, or `ffn_gate_inp` name match)."""
    lm = adapter.language_model(model)
    sparse = adapter.sparse_layer_indices(model)
    param_to_name = {id(p): n for n, p in model.named_parameters()}
    seen: set[int] = set()
    found: list[tuple[int, str, torch.nn.Parameter]] = []

    for L_idx in sparse:
        layer = lm.layers[L_idx]
        gate = None
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "gate"):
            gate = layer.mlp.gate
        elif hasattr(layer, "mlp") and hasattr(layer.mlp, "router"):
            gate = layer.mlp.router
        elif hasattr(layer, "router"):
            gate = layer.router
        if gate is None:
            continue
        for p in gate.parameters():
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                found.append((int(L_idx), param_to_name.get(pid, f"layers.{L_idx}.router"), p))

    # Fallback named-parameter match (for custom modules exposing ffn_gate_inp / gate.weight / router)
    if not found:
        for name, p in model.named_parameters():
            if ".experts." in name:
                continue
            if ("ffn_gate_inp" in name) or (".mlp.gate." in name) or (".router." in name):
                pid = id(p)
                if pid not in seen:
                    seen.add(pid)
                    found.append((-1, name, p))
    return found


def export_router_weights(adapter: MoEModelAdapter, model) -> dict[str, np.ndarray]:
    """Export MoE router parameters as FP32 numpy arrays keyed by GGUF-compatible names (`blk.L.ffn_gate_inp.weight`, etc.)."""
    lm = adapter.language_model(model)
    out: dict[str, np.ndarray] = {}
    for L_idx in adapter.sparse_layer_indices(model):
        layer = lm.layers[L_idx]
        gate = None
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "gate"):
            gate = layer.mlp.gate
        elif hasattr(layer, "mlp") and hasattr(layer.mlp, "router"):
            gate = layer.mlp.router
        elif hasattr(layer, "router"):
            gate = layer.router
        if gate is None:
            continue
        for sub_name, p in gate.named_parameters():
            arr = p.detach().float().cpu().numpy().astype(np.float32, copy=True)
            if sub_name == "weight":
                out[f"blk.{L_idx}.ffn_gate_inp.weight"] = arr
            elif sub_name in ("e_score_correction_bias", "bias"):
                out[f"blk.{L_idx}.exp_probs_b.bias"] = arr
            else:
                out[f"blk.{L_idx}.router.{sub_name}"] = arr
    return out


@torch.no_grad()
def load_router_weights_into_model(
    adapter: MoEModelAdapter,
    model,
    path: str | Path,
    *,
    rco_keep: dict[int, torch.Tensor] | None = None,
    log=print,
) -> int:
    """Reload trained MoE router parameters from a safetensors file (either `--init-routers` or an artifact).

    Ensures multi-window Stage 2A -> 2B runs NEVER silently reset trained routers back to the raw teacher.
    """
    p_str = str(path)
    if not p_str or not os.path.exists(p_str):
        return 0
    lm = adapter.language_model(model)
    n_loaded = 0
    with safe_open(p_str, framework="np") as f:
        keys = set(f.keys())
        for L_idx in adapter.sparse_layer_indices(model):
            layer = lm.layers[L_idx]
            gate = None
            if hasattr(layer, "mlp") and hasattr(layer.mlp, "gate"):
                gate = layer.mlp.gate
            elif hasattr(layer, "mlp") and hasattr(layer.mlp, "router"):
                gate = layer.mlp.router
            elif hasattr(layer, "router"):
                gate = layer.router
            if gate is None:
                continue
            for sub_name, param in gate.named_parameters():
                candidates: list[str] = []
                if sub_name == "weight":
                    candidates.extend([
                        f"blk.{L_idx}.ffn_gate_inp.weight",
                        f"{adapter.prefix_base}.layers.{L_idx}.mlp.gate.weight",
                        f"{adapter.prefix_base}.layers.{L_idx}.router.weight",
                    ])
                elif sub_name in ("e_score_correction_bias", "bias"):
                    candidates.extend([
                        f"blk.{L_idx}.exp_probs_b.bias",
                        f"{adapter.prefix_base}.layers.{L_idx}.mlp.gate.{sub_name}",
                        f"{adapter.prefix_base}.layers.{L_idx}.router.{sub_name}",
                    ])
                else:
                    candidates.extend([
                        f"blk.{L_idx}.router.{sub_name}",
                        f"{adapter.prefix_base}.layers.{L_idx}.mlp.gate.{sub_name}",
                        f"{adapter.prefix_base}.layers.{L_idx}.router.{sub_name}",
                    ])
                matched_key = next((ck for ck in candidates if ck in keys), None)
                if matched_key is None:
                    continue
                arr = np.asarray(f.get_tensor(matched_key), dtype=np.float32)
                if tuple(arr.shape) != tuple(param.shape):
                    if (
                        rco_keep is not None
                        and L_idx in rco_keep
                        and arr.ndim >= 1
                        and int(rco_keep[L_idx].numel()) == int(param.shape[0])
                        and int(rco_keep[L_idx].max().item()) < int(arr.shape[0])
                    ):
                        arr = arr[rco_keep[L_idx].cpu().numpy()]
                    else:
                        log(
                            f"[Stage2:routers] Skipping {matched_key}: shape {arr.shape} != param {tuple(param.shape)}"
                        )
                        continue
                param.data.copy_(torch.from_numpy(np.ascontiguousarray(arr)).to(device=param.device, dtype=param.dtype))
                n_loaded += 1
    if n_loaded > 0:
        log(f"[Stage2:routers] Loaded {n_loaded} trained router tensor(s) from {p_str}")
    return n_loaded


def _reconstruct_local_packed_weights(
    local_packed: dict[str, dict[str, np.ndarray]],
    mod,
) -> dict[str, torch.Tensor]:
    """Reconstruct FP32 `[n_local, d_out, d_in]` student weights from `mod.pack_local_cpu()`."""
    out: dict[str, torch.Tensor] = {}
    for sname, d_out, d_in, rk, rk_s in (
        ("gate_up", mod.d_gu_out, mod.d_in, mod.r_gu, getattr(mod, "r_gu_shared", 0)),
        ("down", mod.d_dn_out, mod.d_mid, mod.r_dn, getattr(mod, "r_dn_shared", 0)),
    ):
        d = local_packed[sname]
        n_loc = int(d["pri.h"].shape[0])
        w = np.zeros((n_loc, d_out, d_in), dtype=np.float32)
        for pfx in mod.prefixes:
            su = unpack_signs_nd(d[f"{pfx}.u_bits"], rk).astype(np.float32)
            sv = unpack_signs_nd(d[f"{pfx}.v_bits"], rk).astype(np.float32)
            h = d[f"{pfx}.h"].astype(np.float32)
            g = d[f"{pfx}.g"].astype(np.float32)
            l = d[f"{pfx}.l"].astype(np.float32)
            w += np.einsum("eor,eir->eoi", su * (h[:, :, None] * l[:, None, :]), sv) * g[:, None, :]
        if rk_s > 0 and "shared.u_bits" in d:
            su_s = unpack_signs_nd(d["shared.u_bits"], rk_s).astype(np.float32)
            sv_s = unpack_signs_nd(d["shared.v_bits"], rk_s).astype(np.float32)
            hs = d["shared.h"].astype(np.float32)
            gs = d["shared.g"].astype(np.float32)
            ls = d["shared.l"].astype(np.float32)
            als = d["shared.alpha"].astype(np.float32)
            if su_s.ndim == 3 and "shared.group_ids" in d:
                gids = d["shared.group_ids"].astype(np.int64)
                w_grp = np.einsum("gor,gir->goi", su_s * (hs[:, :, None] * ls[:, None, :]), sv_s) * gs[:, None, :]
                w += w_grp[gids] * als[:, None, None]
            else:
                w_sh = ((su_s * (hs[:, None] * ls[None, :])) @ sv_s.T) * gs[None, :]
                w += w_sh[None, :, :] * als[:, None, None]
        out[sname] = torch.from_numpy(w)
    return out


@torch.no_grad()
def calibrate_kbvq_biases_stage2(
    adapter: MoEModelAdapter,
    model,
    model_dir: str,
    calib_ids: torch.Tensor,
    e0: int,
    e1: int,
    device: torch.device,
    *,
    hf_fp8_dir: str = "",
    rco_keep: dict[int, torch.Tensor] | None = None,
    batch_seqs: int = 2,
    max_tokens_per_expert: int = 2048,
    rank: int = 0,
    world: int = 1,
    log=print,
) -> tuple[dict[str, np.ndarray], dict]:
    """Post-Stage-2 KBVQ-MoE channel-wise bias calibration across all sparse layers.

    Captures routed activations `(x_moe, topk_idx, topk_w)` via forward pre-hooks on each sparse
    layer's expert module, computes exact closed-form channel biases `b_corr = E_w[Y_t - Y_q]` via
    `trismoe_entropy.fit_kbvq_channel_bias`, and returns `<name>.lb.bias` float32 tensors ready for
    Stage-2 safetensors export and automatic GGUF repacking by `glm53_moe.py` / `qwen4_moe.py`.
    """
    was_training = model.training
    model.eval()
    sparse_layers = adapter.sparse_layer_indices(model)
    max_layer_tokens = max(2048, int(max_tokens_per_expert) * 8) if max_tokens_per_expert > 0 else 4096
    captured: dict[int, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {
        L_idx: [] for L_idx in sparse_layers
    }
    captured_counts: dict[int, int] = {L_idx: 0 for L_idx in sparse_layers}
    handles = []
    for L_idx in sparse_layers:
        mod = adapter.get_layer_experts(model, L_idx)

        def _make_hook(lid: int):
            def _hook(_module, inputs):
                rem = max_layer_tokens - captured_counts[lid]
                if rem <= 0 or len(inputs) < 3:
                    return
                hs, tk_idx, tk_w = inputs[0], inputs[1], inputs[2]
                hs_2d = hs.detach().reshape(-1, hs.shape[-1])
                idx_2d = tk_idx.detach().to(torch.int64).reshape(-1, tk_idx.shape[-1])
                w_2d = tk_w.detach().reshape(-1, tk_w.shape[-1])
                local_tok_mask = ((idx_2d >= e0) & (idx_2d < e1)).any(dim=-1)
                if not bool(local_tok_mask.any()):
                    return
                sel = torch.nonzero(local_tok_mask, as_tuple=True)[0]
                if sel.numel() > rem:
                    sel = sel[:rem]
                captured[lid].append((
                    hs_2d.index_select(0, sel).to(torch.bfloat16).cpu(),
                    idx_2d.index_select(0, sel).to(torch.int32).cpu(),
                    w_2d.index_select(0, sel).to(torch.float32).cpu(),
                ))
                captured_counts[lid] += int(sel.numel())
            return _hook

        handles.append(mod.register_forward_pre_hook(_make_hook(L_idx)))

    try:
        n_seqs = int(calib_ids.shape[0])
        for s0 in range(0, n_seqs, max(1, batch_seqs)):
            b_ids = calib_ids[s0: min(n_seqs, s0 + max(1, batch_seqs))].to(device, torch.long)
            model(input_ids=b_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    n_local = e1 - e0
    bias_tensors: dict[str, np.ndarray] = {}
    metrics: dict = {}

    for L_idx in sparse_layers:
        mod = adapter.get_layer_experts(model, L_idx)
        if not hasattr(mod, "pack_local_cpu"):
            captured[L_idx].clear()
            continue
        keep_l = rco_keep[L_idx] if rco_keep is not None else None
        gu_t, dn_t = adapter.load_layer_experts_dense(
            model_dir, hf_fp8_dir or None, L_idx, e0, e1, torch.device("cpu"), keep_indices=keep_l,
        )
        gu_t = gu_t.float()
        dn_t = dn_t.float()
        is_tq158 = isinstance(mod, EPShardedTQ158Experts)
        if is_tq158:
            w_q_gu, b_tq_gu = mod.reconstruct_local_weights("gu", eval_packed=True)
            w_q_dn, b_tq_dn = mod.reconstruct_local_weights("dn", eval_packed=True)
            se_map_gu = getattr(mod, "gu_se_slot_map", None)
            se_map_dn = getattr(mod, "dn_se_slot_map", None)
        else:
            w_q = _reconstruct_local_packed_weights(mod.pack_local_cpu(), mod)
            w_q_gu, w_q_dn = w_q["gate_up"], w_q["down"]
            b_tq_gu = b_tq_dn = None
            se_map_gu = se_map_dn = None

        b_gu_loc = np.zeros((n_local, mod.d_gu_out), dtype=np.float32)
        b_dn_loc = np.zeros((n_local, mod.d_dn_out), dtype=np.float32)

        mse_gu_b = mse_gu_a = mse_dn_b = mse_dn_a = 0.0
        drift_dn_b = drift_dn_a = 0.0
        n_fitted = 0

        if captured[L_idx]:
            x_flat = torch.cat([c[0] for c in captured[L_idx]], dim=0)
            idx_flat = torch.cat([c[1] for c in captured[L_idx]], dim=0).to(torch.int64)
            w_flat = torch.cat([c[2] for c in captured[L_idx]], dim=0)
            captured[L_idx].clear()
            mask = (idx_flat >= e0) & (idx_flat < e1)
            if mask.any():
                tok_ids, slot_ids = torch.nonzero(mask, as_tuple=True)
                le_all = idx_flat[tok_ids, slot_ids] - e0
                order = torch.argsort(le_all)
                le_all, tok_ids, slot_ids = le_all[order], tok_ids[order], slot_ids[order]
                counts = torch.bincount(le_all, minlength=n_local).tolist()
                off = 0
                for le, cnt in enumerate(counts):
                    if cnt == 0:
                        continue
                    tids = tok_ids[off: off + cnt]
                    sids = slot_ids[off: off + cnt]
                    if max_tokens_per_expert > 0 and cnt > max_tokens_per_expert:
                        stride = max(1, cnt // max_tokens_per_expert)
                        tids = tids[::stride][:max_tokens_per_expert]
                        sids = sids[::stride][:max_tokens_per_expert]
                    xe = x_flat.index_select(0, tids).float()
                    rw = w_flat[tids, sids].numpy()
                    wn = np.maximum(0.0, rw.astype(np.float64))
                    wn = wn / max(float(wn.sum()), 1e-30)

                    is_se_gu = (se_map_gu is not None and int(se_map_gu[le].item()) >= 0)
                    is_se_dn = (se_map_dn is not None and int(se_map_dn[le].item()) >= 0)

                    yt_gu = F.linear(xe, gu_t[le]).numpy()
                    yq_gu = F.linear(xe, w_q_gu[le]).numpy()
                    if b_tq_gu is not None and not is_se_gu:
                        yq_gu = yq_gu + b_tq_gu[le].numpy()[None, :]
                    bg = (
                        np.zeros((mod.d_gu_out,), dtype=np.float32) if is_se_gu
                        else np.asarray(te.fit_kbvq_channel_bias(yt_gu, yq_gu, routing_weights=rw), dtype=np.float32)
                    )
                    b_gu_loc[le] = bg
                    mse_gu_b += float(np.sum(wn[:, None] * (yt_gu - yq_gu) ** 2)) / yt_gu.shape[1]
                    mse_gu_a += float(np.sum(wn[:, None] * (yt_gu - (yq_gu + bg[None, :])) ** 2)) / yt_gu.shape[1]

                    act_t = _swiglu(torch.from_numpy(yt_gu), adapter.swiglu_limit)
                    act_q = _swiglu(torch.from_numpy(yq_gu + bg[None, :]), adapter.swiglu_limit)
                    yt_dn = F.linear(act_t, dn_t[le]).numpy()
                    yq_dn = F.linear(act_q, w_q_dn[le]).numpy()
                    if b_tq_dn is not None and not is_se_dn:
                        yq_dn = yq_dn + b_tq_dn[le].numpy()[None, :]
                    bd = (
                        np.zeros((mod.d_dn_out,), dtype=np.float32) if is_se_dn
                        else np.asarray(te.fit_kbvq_channel_bias(yt_dn, yq_dn, routing_weights=rw), dtype=np.float32)
                    )
                    b_dn_loc[le] = bd

                    diff_b = yt_dn - yq_dn
                    diff_a = yt_dn - (yq_dn + bd[None, :])
                    mse_dn_b += float(np.sum(wn[:, None] * diff_b ** 2)) / yt_dn.shape[1]
                    mse_dn_a += float(np.sum(wn[:, None] * diff_a ** 2)) / yt_dn.shape[1]
                    drift_dn_b += float(np.linalg.norm(np.sum(wn[:, None] * diff_b, axis=0)))
                    drift_dn_a += float(np.linalg.norm(np.sum(wn[:, None] * diff_a, axis=0)))
                    n_fitted += 1
                    off += cnt
        if is_tq158:
            mod.set_kbvq_bias(b_gu_loc, b_dn_loc)
        del gu_t, dn_t, w_q_gu, w_q_dn
        captured[L_idx].clear()

        if world > 1:
            g_bg = [None] * world if rank == 0 else None
            g_bd = [None] * world if rank == 0 else None
            dist.gather_object(b_gu_loc, g_bg, dst=0)
            dist.gather_object(b_dn_loc, g_bd, dst=0)
        else:
            g_bg, g_bd = [b_gu_loc], [b_dn_loc]

        if rank == 0:
            layer_key = f"{adapter.prefix_base}.layers.{L_idx}.mlp.experts"
            bias_tensors[f"{layer_key}.gate_up.lb.bias"] = np.ascontiguousarray(np.concatenate(g_bg, axis=0), dtype=np.float32)
            bias_tensors[f"{layer_key}.down.lb.bias"] = np.ascontiguousarray(np.concatenate(g_bd, axis=0), dtype=np.float32)

        denom = max(1, n_fitted)
        lm_m = {
            "experts_fitted": n_fitted,
            "gate_up_mse_before": mse_gu_b / denom,
            "gate_up_mse_after": mse_gu_a / denom,
            "down_mse_before": mse_dn_b / denom,
            "down_mse_after": mse_dn_a / denom,
            "down_mean_drift_before": drift_dn_b / denom,
            "down_mean_drift_after": drift_dn_a / denom,
        }
        metrics[f"L{L_idx:02d}"] = lm_m
        log(f"[Stage2:kbvq-bias L{L_idx:02d}] fitted={n_fitted}/{n_local} "
            f"down_mse {lm_m['down_mse_before']:.5f}->{lm_m['down_mse_after']:.5f} "
            f"mean_drift {lm_m['down_mean_drift_before']:.3e}->{lm_m['down_mean_drift_after']:.3e}")

    return bias_tensors, metrics


def export_full_artifact(
    adapter: MoEModelAdapter,
    model,
    out_path: Path,
    rank: int,
    world: int,
    meta: dict,
    *,
    save_routers: bool = False,
    router_out_path: Path | None = None,
    extra_bias_tensors: dict[str, np.ndarray] | None = None,
    staging_dir: Path | None = None,
) -> Path | None:
    all_tensors = {}
    all_stacks = {}
    all_tq_d_in: dict[str, int] = {}
    for L_idx in adapter.sparse_layer_indices(model):
        mod = adapter.get_layer_experts(model, L_idx)
        if not hasattr(mod, "pack_local_cpu"):
            continue
        local_packed = mod.pack_local_cpu()
        if world > 1:
            mod_dev = next((p.device for p in mod.parameters()), None)
            gathered = gather_packed_across_ep(
                local_packed, rank, world,
                device=mod_dev, staging_dir=staging_dir, layer_tag=f"s2_L{L_idx:02d}",
            )
        else:
            gathered = [local_packed]
        if rank == 0:
            layer_key = f"{adapter.prefix_base}.layers.{L_idx}.mlp.experts"
            l_tensors, l_stacks, l_tq_d_in = gather_packed_stack_tensors(gathered, mod, layer_key)
            all_tensors.update(l_tensors)
            all_stacks.update(l_stacks)
            all_tq_d_in.update(l_tq_d_in)
    saved_router_path = None
    if rank == 0:
        out_md = {
            "format": "lb-inkling-experts-v1",
            "stacks": json.dumps(all_stacks),
            "meta": json.dumps(meta),
        }
        if all_tq_d_in:
            out_md["tequila_d_in"] = json.dumps(all_tq_d_in)
        if extra_bias_tensors:
            all_tensors.update(extra_bias_tensors)
        if save_routers:
            router_tensors = export_router_weights(adapter, model)
            if router_tensors:
                all_tensors.update(router_tensors)
                out_md["routers"] = json.dumps(sorted(router_tensors.keys()))
                rp = router_out_path if router_out_path is not None else out_path.with_name(f"{out_path.stem}.routers.safetensors")
                rp.parent.mkdir(parents=True, exist_ok=True)
                tmp_r = str(rp) + ".part"
                np_save_file(router_tensors, tmp_r, metadata={"format": "lb-routers-v1", "meta": json.dumps(meta)})
                os.replace(tmp_r, rp)
                saved_router_path = rp
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = str(out_path) + ".part"
        np_save_file(all_tensors, tmp, metadata=out_md)
        os.replace(tmp, out_path)
    return saved_router_path


def run_cache_teacher(
    adapter: MoEModelAdapter,
    *,
    model_dir: str,
    hf_fp8_dir: str = "",
    corpus_path: str = "",
    eval_corpus_path: str = "",
    out_dir: str | Path,
    topk: int = 64,
    n_seqs: int = 4000,
    shard_sz: int = 500,
    cache_router_logits: bool = False,
    teacher_topk_expand: int = 0,
    teacher_topk_mult: float = 1.0,
    device: torch.device,
    rank: int = 0,
    world: int = 1,
    log=print,
) -> dict:
    model = adapter.load_non_expert_backbone(model_dir, cache_dir=str(Path(out_dir) / "ple_cache"), log=log)
    n_exp = adapter.n_experts(model)
    per_rank = n_exp // world
    e0, e1 = rank * per_rank, (rank + 1) * per_rank

    for L_idx in adapter.sparse_layer_indices(model):
        mod = adapter.build_teacher_experts_module(model_dir, hf_fp8_dir or None, L_idx, e0, e1, device)
        adapter.set_layer_experts(model, L_idx, mod)
    model.to(device).eval()

    out_p = Path(out_dir)
    if rank == 0:
        out_p.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()

    t_ev = {}
    if eval_corpus_path:
        ev = torch.load(eval_corpus_path, map_location="cpu", weights_only=True)
        t_ev = eval_per_domain_nll(model, ev, device)
        if rank == 0:
            (out_p / "teacher_eval.json").write_text(json.dumps(t_ev, indent=2))
        log(f"[Stage2:cache-teacher] held-out NLL: {json.dumps(t_ev)}")

    n_shards = 0
    if corpus_path:
        seqs = torch.load(corpus_path, map_location="cpu", weights_only=True)[:n_seqs]
        N, T = seqs.shape
        K = min(topk, int(adapter.text_config(model).vocab_size))
        with expanded_teacher_topk(model, expand=teacher_topk_expand, mult=teacher_topk_mult) as exp_info:
            if exp_info:
                sample = exp_info[0]
                log(
                    f"[Stage2:cache-teacher] MoEvolve expanded teacher top_k: "
                    f"{sample[2]} -> {sample[3]} ({len(exp_info)} patched attrs)"
                )
            for sh_id, s0 in enumerate(range(0, N, shard_sz)):
                s1 = min(N, s0 + shard_sz)
                sh_path = out_p / f"topk_shard_{sh_id:03d}.pt"
                n_shards += 1
                if sh_path.exists():
                    continue
                idx_buf = torch.empty((s1 - s0, T - 1, K), dtype=torch.int32)
                lp_buf = torch.empty((s1 - s0, T - 1, K), dtype=torch.float16)
                sparse_l = adapter.sparse_layer_indices(model)
                router_bufs: dict[int, torch.Tensor] | None = {} if cache_router_logits else None
                rcap = ao.RouterLogitCapture(model, sparse_l) if cache_router_logits else None
                with torch.no_grad():
                    for i in range(0, s1 - s0, 2):
                        b_ids = seqs[s0 + i: min(s1, s0 + i + 2)].to(device, torch.long)
                        if rcap is not None:
                            rcap.clear()
                        logits = model(input_ids=b_ids, use_cache=False).logits[:, :-1, :].float()
                        logp = F.log_softmax(logits, dim=-1)
                        vals, inds = torch.topk(logp, k=K, dim=-1)
                        idx_buf[i: i + b_ids.shape[0]] = inds.to(torch.int32).cpu()
                        lp_buf[i: i + b_ids.shape[0]] = vals.to(torch.float16).cpu()
                        if rcap is not None and router_bufs is not None:
                            for lid, rt in rcap.stacked(b_ids.shape[0]).items():
                                if lid not in router_bufs:
                                    router_bufs[lid] = torch.empty((s1 - s0, rt.shape[1], rt.shape[2]), dtype=torch.float16)
                                router_bufs[lid][i: i + b_ids.shape[0]] = rt.detach().to(torch.float16).cpu()
                if rcap is not None:
                    rcap.remove()
                if rank == 0:
                    tmp = str(sh_path) + ".part"
                    payload = {"seq_start": s0, "seq_end": s1, "ids": seqs[s0:s1], "idx": idx_buf, "logp": lp_buf}
                    if router_bufs is not None:
                        payload["router_logits"] = router_bufs
                    torch.save(payload, tmp)
                    os.replace(tmp, sh_path)
                if world > 1:
                    dist.barrier()
    return {"teacher_eval": t_ev, "n_shards": n_shards}


def run_train_e2e(
    adapter: MoEModelAdapter,
    *,
    model_dir: str,
    artifact_path: str,
    topk_dir: str,
    out_path: str | Path,
    eval_corpus_path: str = "",
    latents_dir: str = "",
    init_routers: str = "",
    cliff_teacher: str = "",
    super_experts: str = "",
    bias_correction: str = "",
    window_start: int = -1,
    window_end: int = -1,
    steps: int = 100,
    grad_accum: int = 4,
    micro_batch: int = 1,
    optimizer: str = "c_zipsr4",
    lr: float = 1e-4,
    scale_lr: float = 5e-5,
    ce_weight: float = 0.05,
    stop_token_boost: float = 1.0,
    stop_token_ids: str = "",
    grad_clip: float = 1.0,
    loss_type: str = "kl",
    jsd_beta: float = 0.5,
    skew_alpha: float = 0.1,
    chunked_lm_head: bool = True,
    lm_head_chunk_size: int = 1024,
    block: int = 128,
    latent_dtype: str = "bf16",
    grad_ckpt: bool = True,
    gsq_anneal: bool = False,
    gsq_k_start: float = 8.0,
    gsq_k_end: float = 48.0,
    gsq_noise_start: float = 0.012,
    gsq_noise_cutoff: float = 0.70,
    trust_radius: float = 0.0,
    track_flips: bool = False,
    flip_dampen_start: float = 0.75,
    flip_osc_threshold: float = 0.15,
    flip_damp_factor: float = 0.1,
    flip_freeze_frac: float = 0.90,
    rco_mask: str = "",
    offload_activations: bool = False,
    offload_min_mb: float = 1.0,
    router_kl_weight: float = 0.0,
    train_routers: bool = False,
    router_lr: float = 1e-5,
    hf_fp8_dir: str = "",
    kbvq_bias: bool = False,
    kbvq_calib_seqs: int = 8,
    tq158_layers: str = "",
    tequila_lambda: float = 1e-3,
    als_iters: int = 2,
    se_topk: int = 0,
    spqr_ratio: float = 0.0,
    se_quant: str = "fp16",
    healing_lora_rank: int = 0,
    healing_lora_alpha: float = 32.0,
    healing_lr: float = 1e-4,
    unfreeze_loop_gates: bool = False,
    loop_gate_lr: float = 5e-5,
    eval_every: int = 0,
    save_periodic_ckpts: bool = True,
    max_periodic_ckpts: int = 3,
    s3_sync_prefix: str = "",
    s3_bucket: str = "",
    ep_staging_dir: str = "",
    seed: int = 42,
    device: torch.device,
    rank: int = 0,
    world: int = 1,
    log=print,
) -> dict:
    if se_quant not in SE_QUANT_CHOICES:
        raise ValueError(f"se_quant must be one of {SE_QUANT_CHOICES}, got {se_quant!r}")
    staging_p = Path(ep_staging_dir) if ep_staging_dir else None
    model = adapter.load_non_expert_backbone(model_dir, cache_dir=str(Path(out_path).parent / "ple_cache"), log=log)
    sparse_layers = adapter.sparse_layer_indices(model)
    rco_keep = gr.load_rco_keep_indices(rco_mask, layer_indices=sparse_layers) if rco_mask else None
    if rco_keep is not None:
        n_exp = adapter.apply_rco_mask(model, rco_keep)
        log(f"[Stage2:train-e2e] Applied RCO expert mask ({rco_mask}): kept {n_exp} experts/layer")
    else:
        n_exp = adapter.n_experts(model)
    per_rank = n_exp // world
    e0, e1 = rank * per_rank, (rank + 1) * per_rank

    scales_only = (window_start < 0)
    lat_dt = torch.bfloat16 if latent_dtype == "bf16" else torch.float32
    active_mods = attach_artifact_to_model(
        adapter, model, artifact_path, e0, e1, device,
        window_start=window_start, window_end=window_end,
        train_scales_only=scales_only, latent_dtype=lat_dt,
        latents_dir=latents_dir,
        tq158_layers=tq158_layers, tequila_lambda=tequila_lambda,
        als_iters=als_iters, se_topk=se_topk, spqr_ratio=spqr_ratio,
        se_quant=se_quant,
        kbvq_bias=kbvq_bias, model_dir=model_dir, hf_fp8_dir=hf_fp8_dir,
        rco_keep=rco_keep, cliff_teacher=cliff_teacher,
        super_experts=super_experts, bias_correction=bias_correction,
        world=world, rank=rank, log=log,
    )
    n_routers_loaded = 0
    if artifact_path and os.path.exists(artifact_path):
        n_routers_loaded += load_router_weights_into_model(
            adapter, model, artifact_path, rco_keep=rco_keep, log=log,
        )
    if init_routers:
        if not os.path.exists(init_routers):
            raise FileNotFoundError(f"--init-routers file not found: {init_routers}")
        n_init_r = load_router_weights_into_model(
            adapter, model, init_routers, rco_keep=rco_keep, log=log,
        )
        if n_init_r == 0:
            log(f"[Stage2:routers] WARNING: --init-routers {init_routers!r} matched 0 router parameters")
        n_routers_loaded += n_init_r
    persist_routers = bool(train_routers or n_routers_loaded > 0)
    if trust_radius > 0.0:
        for _, amod in active_mods:
            amod.trust_radius = float(trust_radius)
    healed_wrapped: list[tuple[str, HealingLoRALinear]] = []
    if healing_lora_rank > 0:
        healed_wrapped = attach_healing_lora(model, rank=healing_lora_rank, alpha=healing_lora_alpha)
        log(f"[Stage2:train-e2e] Attached FP32 Healing LoRA (r={healing_lora_rank}, alpha={healing_lora_alpha}) to {len(healed_wrapped)} linears")
    if grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except Exception:
            pass

    router_params: list[torch.nn.Parameter] = []
    router_param_ids: set[int] = set()
    if train_routers:
        r_entries = find_router_parameters(adapter, model)
        for _lid, _rname, rp in r_entries:
            rp.requires_grad_(True)
            router_params.append(rp)
            router_param_ids.add(id(rp))
        log(f"[Stage2:train-e2e] Joint router retuning enabled: unfroze {len(router_params)} router tensors (lr={router_lr:g})")

    loop_gate_params: list[tuple[str, torch.nn.Parameter]] = []
    loop_gate_param_ids: set[int] = set()
    if unfreeze_loop_gates:
        _LOOP_KEYS = ("_message_gate.", "message_input.", "attention_input.", "mlp_input.", "final_input.")
        for pname, p in model.named_parameters():
            if any(k in pname for k in _LOOP_KEYS):
                p.requires_grad_(True)
                loop_gate_params.append((pname, p))
                loop_gate_param_ids.add(id(p))
        log(f"[Stage2:train-e2e] Loop gate retuning enabled: unfroze {len(loop_gate_params)} tensors (lr={loop_gate_lr:g})")

    opt_lat_params, opt_scale_params, opt_heal_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in router_param_ids or id(p) in loop_gate_param_ids:
            continue
        if ".lora_A" in name or ".lora_B" in name:
            opt_heal_params.append(p)
        elif name.endswith(("_u", "_v", "_w_lat")):
            opt_lat_params.append(p)
        else:
            opt_scale_params.append(p)
    opt_lat, opt_scales = build_expert_optimizers(
        opt_lat_params, opt_scale_params, optimizer, lr=lr, scale_lr=scale_lr, block=block, seed=seed,
    )
    opt_routers = torch.optim.AdamW(router_params, lr=router_lr, weight_decay=0.0) if router_params else None
    opt_heal = torch.optim.AdamW(opt_heal_params, lr=healing_lr, weight_decay=0.0) if opt_heal_params else None
    opt_loop = (
        torch.optim.AdamW([p for _, p in loop_gate_params], lr=loop_gate_lr, weight_decay=0.0)
        if loop_gate_params else None
    )

    shards = sorted(Path(topk_dir).glob("topk_shard_*.pt"))
    if not shards:
        raise RuntimeError(f"No topk_shard_*.pt found in {topk_dir}")

    resolved_stop_ids: list[int] = []
    stop_ids_t: torch.Tensor | None = None
    if float(stop_token_boost) != 1.0:
        resolved_stop_ids = resolve_stop_token_ids(model_dir=model_dir, explicit_ids=stop_token_ids)
        if resolved_stop_ids:
            stop_ids_t = torch.tensor(resolved_stop_ids, dtype=torch.int64, device=device)
            log(f"[Stage2:train-e2e] Stop-token boost={stop_token_boost:g}x active on token IDs {resolved_stop_ids} (applied to div+CE)")
        else:
            log(f"[Stage2:train-e2e] WARNING: --stop-token-boost={stop_token_boost:g} requested, but 0 stop token IDs resolved")

    flip_tracker = SignFlipTracker() if track_flips else None
    upload_threads: list[threading.Thread] = []
    warned_missing_routers = False
    skipped_steps = 0

    ev = torch.load(eval_corpus_path, map_location="cpu", weights_only=True) if eval_corpus_path else None
    eval0 = eval_per_domain_nll(model, ev, device, max_seqs_per_domain=16) if ev is not None else {}

    model.train()
    warmup = max(1, int(0.05 * steps))
    cur_shard_idx = (seed % len(shards)) - 1
    cur_shard = None
    seq_cursor = 0
    t0 = time.perf_counter()
    kl_last, ce_last = 0.0, 0.0
    best_eval_nll = float("inf")
    out_p = Path(out_path)

    for step in range(1, steps + 1):
        mult = (step / warmup) if step <= warmup else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))
        if gsq_anneal and active_mods:
            cur_k, cur_noise = gr.gsq_anneal_schedule(
                step, steps,
                k_start=gsq_k_start, k_end=gsq_k_end,
                noise_start=gsq_noise_start, noise_cutoff_frac=gsq_noise_cutoff,
            )
            for _, amod in active_mods:
                amod.smooth_k = cur_k
                amod.noise_scale = cur_noise
        if opt_lat is not None:
            for pg in opt_lat.param_groups:
                pg["lr"] = lr * mult
            opt_lat.zero_grad(set_to_none=True)
        if opt_scales is not None:
            for pg in opt_scales.param_groups:
                pg["lr"] = scale_lr * mult
            opt_scales.zero_grad(set_to_none=True)
        if opt_routers is not None:
            for pg in opt_routers.param_groups:
                pg["lr"] = router_lr * mult
            opt_routers.zero_grad(set_to_none=True)
        if opt_heal is not None:
            for pg in opt_heal.param_groups:
                pg["lr"] = healing_lr * mult
            opt_heal.zero_grad(set_to_none=True)
        if opt_loop is not None:
            for pg in opt_loop.param_groups:
                pg["lr"] = loop_gate_lr * mult
            opt_loop.zero_grad(set_to_none=True)

        lm_head = fl.get_lm_head(model) if chunked_lm_head else None
        rcap_s = ao.RouterLogitCapture(model, sparse_layers) if router_kl_weight > 0.0 else None
        kl_sum, ce_sum, rkl_sum = 0.0, 0.0, 0.0
        for _ in range(grad_accum):
            if cur_shard is None or seq_cursor + micro_batch > cur_shard["ids"].shape[0]:
                cur_shard_idx = (cur_shard_idx + 1) % len(shards)
                cur_shard = torch.load(shards[cur_shard_idx], map_location="cpu", weights_only=True)
                seq_cursor = 0
                if (
                    router_kl_weight > 0.0
                    and not warned_missing_routers
                    and "router_logits" not in cur_shard
                    and "router_idx" not in cur_shard
                ):
                    warned_missing_routers = True
                    log(
                        f"[Stage2:train-e2e] WARNING: --router-kl-weight={router_kl_weight:g} requested, "
                        f"but shard {shards[cur_shard_idx].name} has no router_logits or router_idx "
                        "(re-run cache-teacher with --cache-router-logits)"
                    )
            b_ids = cur_shard["ids"][seq_cursor: seq_cursor + micro_batch].to(device, torch.long)
            b_idx = cur_shard["idx"][seq_cursor: seq_cursor + micro_batch].to(device)
            b_lp = cur_shard["logp"][seq_cursor: seq_cursor + micro_batch].to(device)
            b_rlog = None
            b_ridx = None
            b_rvals = None
            b_rmode = "logits"
            if router_kl_weight > 0.0:
                if "router_idx" in cur_shard:
                    b_ridx = {
                        int(lid): t[seq_cursor: seq_cursor + micro_batch].to(device)
                        for lid, t in cur_shard["router_idx"].items()
                    }
                    if "router_logp" in cur_shard:
                        b_rmode = "logp"
                        b_rvals = {
                            int(lid): t[seq_cursor: seq_cursor + micro_batch].to(device)
                            for lid, t in cur_shard["router_logp"].items()
                        }
                    elif "router_probs" in cur_shard:
                        b_rmode = "probs"
                        b_rvals = {
                            int(lid): t[seq_cursor: seq_cursor + micro_batch].to(device)
                            for lid, t in cur_shard["router_probs"].items()
                        }
                    elif "router_vals" in cur_shard:
                        b_rmode = "logits"
                        b_rvals = {
                            int(lid): t[seq_cursor: seq_cursor + micro_batch].to(device)
                            for lid, t in cur_shard["router_vals"].items()
                        }
                elif "router_logits" in cur_shard:
                    b_rlog = {
                        int(lid): t[seq_cursor: seq_cursor + micro_batch].to(device)
                        for lid, t in cur_shard["router_logits"].items()
                    }
            seq_cursor += micro_batch

            if rcap_s is not None:
                rcap_s.clear()
            act_ctx = ao.ActivationOffloadContext.for_model(
                model, enabled=offload_activations, min_bytes=int(offload_min_mb * 1024 * 1024),
            )
            tgt_flat_all = b_ids[:, 1:].reshape(-1)
            tok_w = _build_stop_token_weights(tgt_flat_all, stop_ids_t, stop_token_boost)
            with act_ctx:
                hid = fl.forward_final_hidden_states(model, b_ids) if lm_head is not None else None
                if hid is not None and lm_head is not None:
                    h_flat = hid[:, :-1, :].reshape(-1, hid.shape[-1])
                    idx_flat = b_idx.reshape(-1, b_idx.shape[-1])
                    lp_flat = b_lp.reshape(-1, b_lp.shape[-1])
                    tgt_flat = tgt_flat_all if ce_weight > 0.0 else None
                    if tok_w is not None:
                        tot_l, div_l, ce_l = weighted_chunked_lm_head_topk_loss(
                            h_flat, lm_head.weight, idx_flat, lp_flat, tok_w,
                            targets=tgt_flat, lm_head_bias=lm_head.bias,
                            ce_weight=ce_weight, loss_type=loss_type,
                            jsd_beta=jsd_beta, skew_alpha=skew_alpha,
                            chunk_size=lm_head_chunk_size,
                            logit_softcap=getattr(adapter, "logit_softcap", 0.0),
                        )
                    else:
                        tot_l, div_l, ce_l = fl.chunked_lm_head_topk_loss(
                            h_flat, lm_head.weight, idx_flat, lp_flat,
                            targets=tgt_flat, lm_head_bias=lm_head.bias,
                            ce_weight=ce_weight, loss_type=loss_type,
                            jsd_beta=jsd_beta, skew_alpha=skew_alpha,
                            chunk_size=lm_head_chunk_size,
                            logit_softcap=getattr(adapter, "logit_softcap", 0.0),
                        )
                    loss = tot_l / grad_accum
                    kl_sum += float(div_l.item()) / grad_accum
                    ce_sum += float(ce_l.item()) / grad_accum
                else:
                    logits = model(input_ids=b_ids, use_cache=False).logits[:, :-1, :]
                    logits_2d = logits.reshape(-1, logits.shape[-1])
                    kl = weighted_topk_divergence_loss(
                        logits_2d,
                        b_idx.reshape(-1, b_idx.shape[-1]),
                        b_lp.reshape(-1, b_lp.shape[-1]),
                        token_weights=tok_w,
                        loss_type=loss_type, jsd_beta=jsd_beta, skew_alpha=skew_alpha,
                    )
                    if ce_weight > 0.0:
                        if tok_w is not None:
                            ce_tok = F.cross_entropy(logits_2d.float(), tgt_flat_all, reduction="none")
                            ce = (ce_tok * tok_w).sum() / tok_w.sum().clamp_min(1e-8)
                        else:
                            ce = F.cross_entropy(logits_2d.float(), tgt_flat_all)
                        loss = ((1.0 - ce_weight) * kl + ce_weight * ce) / grad_accum
                        ce_sum += float(ce.item()) / grad_accum
                    else:
                        loss = kl / grad_accum
                    kl_sum += float(kl.item()) / grad_accum
                if rcap_s is not None and (b_rlog is not None or (b_ridx is not None and b_rvals is not None)):
                    rkl = rco_safe_router_kl_loss(
                        rcap_s.stacked(b_ids.shape[0]),
                        b_rlog,
                        teacher_router_idx=b_ridx,
                        teacher_router_vals=b_rvals,
                        vals_mode=b_rmode,
                        rco_keep=rco_keep,
                    )
                    loss = loss + (router_kl_weight * rkl) / grad_accum
                    rkl_sum += float(rkl.detach().item()) / grad_accum
            loss.backward()
        if rcap_s is not None:
            rcap_s.remove()

        if router_params and world > 1:
            for rp in router_params:
                if rp.grad is not None:
                    dist.all_reduce(rp.grad, op=dist.ReduceOp.SUM)
                    rp.grad.div_(float(world))
        if opt_heal_params and world > 1:
            for hp in opt_heal_params:
                if hp.grad is not None:
                    dist.all_reduce(hp.grad, op=dist.ReduceOp.SUM)
                    hp.grad.div_(float(world))
        if loop_gate_params and world > 1:
            for _, lp in loop_gate_params:
                if lp.grad is not None:
                    dist.all_reduce(lp.grad, op=dist.ReduceOp.SUM)
                    lp.grad.div_(float(world))

        n_dampened = 0
        if flip_tracker is not None and active_mods:
            progress = (step - 1) / max(1, steps - 1)
            n_dampened = flip_tracker.apply_flip_dampening(
                active_mods,
                progress=progress,
                start_frac=flip_dampen_start,
                osc_threshold=flip_osc_threshold,
                damp_factor=flip_damp_factor,
                freeze_frac=flip_freeze_frac,
            )

        gnorm_sq = 0.0
        finite_local = True
        clip_max = float(grad_clip) if float(grad_clip) > 0.0 else float("inf")
        for grp in (
            opt_lat_params,
            opt_scale_params,
            router_params,
            opt_heal_params,
            [p for _, p in loop_gate_params],
        ):
            if grp:
                gn_t = torch.nn.utils.clip_grad_norm_(grp, clip_max)
                gn_v = float(gn_t.item())
                if not math.isfinite(gn_v):
                    finite_local = False
                else:
                    gnorm_sq += gn_v * gn_v
        gnorm = math.sqrt(gnorm_sq) if finite_local else float("nan")
        bad = torch.tensor([0 if finite_local else 1], device=device, dtype=torch.int32)
        if world > 1:
            dist.all_reduce(bad, op=dist.ReduceOp.SUM)
        if int(bad.item()) > 0:
            for opt_i in (opt_lat, opt_scales, opt_routers, opt_heal, opt_loop):
                if opt_i is not None:
                    opt_i.zero_grad(set_to_none=True)
            skipped_steps += 1
            log(f"[Stage2:train-e2e] step {step:4d}/{steps} SKIPPED non-finite gnorm={gnorm}")
            continue

        if opt_lat is not None:
            opt_lat.step()
        if opt_scales is not None:
            opt_scales.step()
        if opt_routers is not None:
            opt_routers.step()
        if opt_heal is not None:
            opt_heal.step()
        if opt_loop is not None:
            opt_loop.step()

        flip_rate = 0.0
        if flip_tracker is not None and active_mods:
            f_stats = flip_tracker.track_step(active_mods)
            flip_rate = float(f_stats.get("global_flip_rate", 0.0))

        kl_last, ce_last = kl_sum, ce_sum
        if step == 1 or step % 10 == 0 or step == steps:
            rkl_str = f" rkl={rkl_sum:.4f}" if router_kl_weight > 0.0 else ""
            flip_str = f" flip={flip_rate*100:.3f}% damp={n_dampened}" if flip_tracker is not None else ""
            log(f"[Stage2:train-e2e] step {step:4d}/{steps} kl={kl_sum:.4f} ce={ce_sum:.4f}{rkl_str}{flip_str} gnorm={gnorm:.2f} ({(time.perf_counter()-t0)/step:.2f}s/st)")
        if eval_every > 0 and step < steps and (step % eval_every == 0):
            if save_periodic_ckpts:
                ckpt_p = out_p.with_name(f"{out_p.stem}_step{step:04d}{out_p.suffix}")
                ckpt_r = export_full_artifact(
                    adapter, model, ckpt_p, rank, world,
                    meta={"adapter": adapter.name, "step": step, "steps": steps},
                    save_routers=persist_routers,
                    staging_dir=staging_p,
                )
                to_upload: list[Path] = [ckpt_p]
                if ckpt_r is not None:
                    to_upload.append(ckpt_r)
                if rank == 0 and healed_wrapped:
                    hp_p = ckpt_p.with_suffix(".healed_fp32.safetensors")
                    export_healed_weights_fp32(healed_wrapped, hp_p)
                    to_upload.append(hp_p)
                if rank == 0 and loop_gate_params:
                    lg_path = ckpt_p.with_suffix(".loop_gates.safetensors")
                    tmp_lg = str(lg_path) + ".part"
                    pt_save_file({k: p.detach().float().cpu().contiguous() for k, p in loop_gate_params}, tmp_lg)
                    os.replace(tmp_lg, lg_path)
                    to_upload.append(lg_path)
                if rank == 0:
                    rotate_periodic_checkpoints(out_p, max_keep=max_periodic_ckpts)
                    if s3_sync_prefix:
                        upload_threads.append(_async_s3_upload(to_upload, s3_bucket, s3_sync_prefix, log=log))
            if ev is not None:
                ev_mid = eval_per_domain_nll(model, ev, device, max_seqs_per_domain=16)
                model.train()
                if "overall_nll" in ev_mid:
                    mean_nll = float(ev_mid["overall_nll"])
                else:
                    nll_vals = [float(v) for k, v in ev_mid.items() if k != "overall_ppl"]
                    mean_nll = sum(nll_vals) / max(1, len(nll_vals))
                log(f"[Stage2:eval step {step}] {json.dumps(ev_mid)}")
                if mean_nll < best_eval_nll:
                    best_eval_nll = mean_nll
                    best_p = out_p.with_name(f"{out_p.stem}_best{out_p.suffix}")
                    best_r = export_full_artifact(
                        adapter, model, best_p, rank, world,
                        meta={"adapter": adapter.name, "step": step, "best_nll": best_eval_nll},
                        save_routers=persist_routers,
                        staging_dir=staging_p,
                    )
                    best_uploads: list[Path] = [best_p]
                    if best_r is not None:
                        best_uploads.append(best_r)
                    if rank == 0 and healed_wrapped:
                        bh_p = best_p.with_suffix(".healed_fp32.safetensors")
                        export_healed_weights_fp32(healed_wrapped, bh_p)
                        best_uploads.append(bh_p)
                    if rank == 0 and loop_gate_params:
                        best_lg = best_p.with_suffix(".loop_gates.safetensors")
                        tmp_blg = str(best_lg) + ".part"
                        pt_save_file(
                            {k: p.detach().float().cpu().contiguous() for k, p in loop_gate_params},
                            tmp_blg,
                        )
                        os.replace(tmp_blg, best_lg)
                        best_uploads.append(best_lg)
                    if rank == 0 and s3_sync_prefix:
                        upload_threads.append(_async_s3_upload(best_uploads, s3_bucket, s3_sync_prefix, log=log))

    eval1 = eval_per_domain_nll(model, ev, device, max_seqs_per_domain=32) if ev is not None else {}
    bias_tensors: dict[str, np.ndarray] | None = None
    kbvq_metrics: dict | None = None
    if kbvq_bias:
        calib_parts = []
        n_got = 0
        for sh_p in shards:
            sh_data = torch.load(sh_p, map_location="cpu", weights_only=True)
            take = min(int(sh_data["ids"].shape[0]), max(1, int(kbvq_calib_seqs)) - n_got)
            if take > 0:
                calib_parts.append(sh_data["ids"][:take])
                n_got += take
            if n_got >= max(1, int(kbvq_calib_seqs)):
                break
        calib_ids = torch.cat(calib_parts, dim=0)
        bias_tensors, kbvq_metrics = calibrate_kbvq_biases_stage2(
            adapter, model, model_dir, calib_ids, e0, e1, device,
            hf_fp8_dir=hf_fp8_dir, rco_keep=rco_keep, batch_seqs=max(1, micro_batch),
            rank=rank, world=world, log=log,
        )

    out_p = Path(out_path)
    meta = dict(
        adapter=adapter.name, window=[window_start, window_end], steps=steps, optimizer=optimizer,
        gsq_anneal=gsq_anneal, rco_mask=bool(rco_keep),
        train_routers=bool(train_routers), router_lr=float(router_lr),
        routers_loaded=int(n_routers_loaded),
        kbvq_bias=bool(kbvq_bias),
        tq158_layers=tq158_layers, tequila_lambda=float(tequila_lambda),
        se_quant=str(se_quant),
        stop_token_boost=float(stop_token_boost),
        stop_token_ids=resolved_stop_ids,
        track_flips=bool(track_flips),
        skipped_steps=int(skipped_steps),
        healing_lora_rank=int(healing_lora_rank),
    )
    saved_router_path = export_full_artifact(
        adapter, model, out_p, rank, world, meta=meta,
        save_routers=persist_routers, extra_bias_tensors=bias_tensors,
        staging_dir=staging_p,
    )
    saved_healed_path: Path | None = None
    if rank == 0 and healed_wrapped:
        saved_healed_path = out_p.with_suffix(".healed_fp32.safetensors")
        export_healed_weights_fp32(healed_wrapped, saved_healed_path)
        log(f"[Stage2:train-e2e] Exported FP32-merged Healing LoRA weights -> {saved_healed_path}")
    saved_loop_path: Path | None = None
    if rank == 0 and loop_gate_params:
        saved_loop_path = out_p.with_suffix(".loop_gates.safetensors")
        tmp_lg = str(saved_loop_path) + ".part"
        pt_save_file({k: p.detach().float().cpu().contiguous() for k, p in loop_gate_params}, tmp_lg)
        os.replace(tmp_lg, saved_loop_path)
        log(f"[Stage2:train-e2e] Exported retuned loop/residual gate weights -> {saved_loop_path}")
    if rank == 0 and eval1:
        out_p.with_suffix(".eval.json").write_text(json.dumps(eval1, indent=2))
    if rank == 0 and s3_sync_prefix:
        final_uploads = [out_p]
        if saved_router_path is not None:
            final_uploads.append(saved_router_path)
        if saved_healed_path is not None:
            final_uploads.append(saved_healed_path)
        if saved_loop_path is not None:
            final_uploads.append(saved_loop_path)
        upload_threads.append(_async_s3_upload(final_uploads, s3_bucket, s3_sync_prefix, log=log))
    for th in upload_threads:
        th.join(timeout=600.0)
        if th.is_alive():
            log("[Stage2-S3] WARNING: S3 upload thread still running after 600s wait")
    ret = {
        "artifact": str(out_p),
        "eval0": eval0,
        "eval1": eval1,
        "kl_last": kl_last,
        "ce_last": ce_last,
        "skipped_steps": skipped_steps,
        "routers_loaded": n_routers_loaded,
    }
    if flip_tracker is not None:
        ret["flip_stats"] = flip_tracker.last_stats
    if saved_router_path is not None:
        ret["routers_artifact"] = str(saved_router_path)
    if saved_healed_path is not None:
        ret["healed_fp32_artifact"] = str(saved_healed_path)
    if saved_loop_path is not None:
        ret["loop_gates_artifact"] = str(saved_loop_path)
    if kbvq_metrics is not None:
        ret["kbvq_bias"] = kbvq_metrics
    return ret


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", required=True, choices=["glm53", "qwen4", "inkling2_loop", "synthetic"])
    ap.add_argument("--mode", required=True, choices=["cache-teacher", "eval-student", "train-e2e"])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--hf-fp8-dir", default="")
    ap.add_argument("--corpus", default="")
    ap.add_argument("--eval-corpus", default="")
    ap.add_argument("--artifact", default="")
    ap.add_argument("--latents-dir", default="", help="Optional Stage-1 continuous BF16 latents dir for Tier 2B")
    ap.add_argument("--init-routers", default="", help="Optional safetensors path of trained routers to reload across windows")
    ap.add_argument("--topk-dir", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--n-seqs", type=int, default=4000)
    ap.add_argument("--teacher-topk-expand", type=int, default=0,
                    help="cache-teacher (MoEvolve): add +K extra active experts per token during teacher caching (0 = off)")
    ap.add_argument("--teacher-topk-mult", type=float, default=1.0,
                    help="cache-teacher (MoEvolve): multiply active experts per token during teacher caching (1.0 = off)")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--micro-batch", type=int, default=1)
    ap.add_argument("--optimizer", default="c_zipsr4", choices=list(OPTIMIZER_CHOICES))
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--scale-lr", type=float, default=5e-5)
    ap.add_argument("--ce-weight", type=float, default=0.05)
    ap.add_argument("--stop-token-boost", type=float, default=1.0,
                    help="Per-token weight multiplier for stop/end-of-turn tokens applied to BOTH divergence and CE (even when --ce-weight 0)")
    ap.add_argument("--stop-token-ids", default="",
                    help="Optional comma-separated stop token IDs (auto-resolved from tokenizer in --model-dir when empty)")
    ap.add_argument("--grad-clip", type=float, default=1.0,
                    help="Max gradient norm for latent, scale, router, and healing parameter groups")
    ap.add_argument("--loss-type", default="kl", choices=list(fl.LOSS_TYPES),
                    help="Distillation divergence: kl (forward), rkl (reverse), jsd (generalized JSD), skew_fkl, skew_rkl")
    ap.add_argument("--jsd-beta", type=float, default=0.5, help="Mixing beta for Generalized JSD")
    ap.add_argument("--skew-alpha", type=float, default=0.1, help="Skew alpha for skew_fkl / skew_rkl")
    ap.add_argument("--no-chunked-lm-head", action="store_true",
                    help="Disable fused chunked lm_head projection (default: enabled to avoid [B,T,V] VRAM spikes)")
    ap.add_argument("--lm-head-chunk-size", type=int, default=1024, help="Tokens per chunk for fused lm_head loss")
    ap.add_argument("--window-start", type=int, default=-1)
    ap.add_argument("--window-end", type=int, default=-1)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--latent-dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--gsq-anneal", action="store_true", help="Enable GSQ logistic noise + temperature-annealed SmoothSign on active Tier 2B layers")
    ap.add_argument("--gsq-k-start", type=float, default=8.0)
    ap.add_argument("--gsq-k-end", type=float, default=48.0)
    ap.add_argument("--gsq-noise-start", type=float, default=0.012)
    ap.add_argument("--gsq-noise-cutoff", type=float, default=0.70)
    ap.add_argument("--trust-radius", type=float, default=0.0, help="QuEST trust-region gradient radius (0 = off, e.g. 1.5)")
    ap.add_argument("--track-flips", action="store_true",
                    help="Enable live SignFlipTracker monitoring + late-stage oscillation gradient dampening")
    ap.add_argument("--flip-dampen-start", type=float, default=0.75,
                    help="Training progress fraction at which sign-flip oscillation dampening activates")
    ap.add_argument("--flip-osc-threshold", type=float, default=0.15,
                    help="Per-weight EMA oscillation rate threshold above which gradients are dampened")
    ap.add_argument("--flip-damp-factor", type=float, default=0.1,
                    help="Gradient scale factor applied to oscillating boundary weights before late freeze")
    ap.add_argument("--flip-freeze-frac", type=float, default=0.90,
                    help="Training progress fraction after which oscillating boundary weights are frozen (0 grad)")
    ap.add_argument("--rco-mask", default="", help="Optional RCO expert prune mask (.pt [n_layers, n_experts] bool)")
    ap.add_argument("--offload-activations", action="store_true",
                    help="Async offload saved checkpointed activations to pinned host RAM (saved_tensors_hooks)")
    ap.add_argument("--offload-min-mb", type=float, default=1.0, help="Min activation tensor size (MiB) to offload")
    ap.add_argument("--cache-router-logits", action="store_true",
                    help="cache-teacher: also cache FP16 per-layer teacher router logits for router KL preservation")
    ap.add_argument("--router-kl-weight", type=float, default=0.0,
                    help="train-e2e: weight of router-logit preservation KL loss (requires --cache-router-logits shards)")
    ap.add_argument("--train-routers", action="store_true",
                    help="train-e2e (GEMQ): unfreeze sparse MoE router weights with a dedicated FP32 AdamW group")
    ap.add_argument("--router-lr", type=float, default=1e-5,
                    help="train-e2e: learning rate for joint MoE router retuning (--train-routers)")
    ap.add_argument("--kbvq-bias", action="store_true",
                    help="train-e2e: enable learnable + post-distillation calibrated KBVQ-MoE channel biases (<name>.lb.bias)")
    ap.add_argument("--kbvq-calib-seqs", type=int, default=8,
                    help="train-e2e: max calibration sequences used for post-Stage-2 KBVQ bias calibration")
    ap.add_argument("--tq158-layers", default="",
                    help="Optional layer spec (e.g. '5-39') to initialize/promote directly to EPShardedTQ158Experts")
    ap.add_argument("--tequila-lambda", type=float, default=1e-3,
                    help="Tequila deadzone reactivation coefficient lambda for TQ1_58 layers")
    ap.add_argument("--als-iters", type=int, default=2,
                    help="AbsMean + ALS per-row scale refinement iterations when initializing TQ1_58 from teacher")
    ap.add_argument("--se-topk", type=int, default=0,
                    help="Top-K Super Experts per layer kept high-precision when initializing TQ1_58 from teacher")
    ap.add_argument("--spqr-ratio", type=float, default=0.0,
                    help="SpQR sparse CSR outlier ratio when initializing TQ1_58 from teacher (e.g. 0.0005)")
    ap.add_argument("--se-quant", choices=list(SE_QUANT_CHOICES), default="fp16",
                    help="Super-Expert weight precision during Stage-2 QAT/eval: fp16 or q4_k")
    ap.add_argument("--healing-lora-rank", "--heal-lora-rank", dest="healing_lora_rank", type=int, default=0,
                    help="If >0, attach FP32 Attention+Shared-Expert Healing LoRA (e.g. 16)")
    ap.add_argument("--healing-lora-alpha", "--heal-lora-alpha", dest="healing_lora_alpha", type=float, default=32.0)
    ap.add_argument("--healing-lr", "--heal-lr", dest="healing_lr", type=float, default=1e-4)
    ap.add_argument("--cliff-teacher", default="",
                    help="Optional quantized cliff-teacher GGUF for sparse layers absent from --artifact")
    ap.add_argument("--super-experts", default="",
                    help="Optional Super-Expert bypass .safetensors (*.se_ids, *.se_weights)")
    ap.add_argument("--bias-correction", default="",
                    help="Optional KBVQ channel-wise affine bias correction .safetensors (*.lb.bias)")
    ap.add_argument("--unfreeze-loop-gates", action="store_true",
                    help="train-e2e (Inkling-2-Loop): unfreeze *_message_gate and block/message residual queries")
    ap.add_argument("--loop-gate-lr", type=float, default=5e-5,
                    help="train-e2e: learning rate for --unfreeze-loop-gates")
    ap.add_argument("--eval-every", type=int, default=0,
                    help="train-e2e: if >0, run held-out eval + save periodic & best checkpoints every N steps")
    ap.add_argument("--save-periodic-ckpts", action=argparse.BooleanOptionalAction, default=True,
                    help="train-e2e: write step-tagged periodic checkpoints at --eval-every (default: enabled)")
    ap.add_argument("--max-periodic-ckpts", type=int, default=3,
                    help="train-e2e: max number of step-tagged periodic checkpoints to keep on disk (always keeps *_best)")
    ap.add_argument("--s3-sync-prefix", default="",
                    help="Optional S3 key prefix for async background upload of periodic/best/final checkpoints")
    ap.add_argument("--s3-bucket", default="",
                    help="Optional S3 bucket name for --s3-sync-prefix (defaults to S3_BUCKET env var)")
    ap.add_argument("--ep-staging-dir", default="",
                    help="Optional local-NVMe staging dir for EP layer gathers during checkpoint export")
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main(argv=None):
    ap = build_arg_parser()
    a = ap.parse_args(argv)

    if "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
        lr_id = int(os.environ.get("LOCAL_RANK", rank))
        device = torch.device(f"cuda:{lr_id}") if torch.cuda.is_available() else torch.device("cpu")
        if device.type == "cuda":
            torch.cuda.set_device(device)
    else:
        rank, world = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log = print if rank == 0 else (lambda *x, **kw: None)
    adapter = get_adapter(a.adapter)

    if a.mode == "cache-teacher":
        run_cache_teacher(
            adapter, model_dir=a.model_dir, hf_fp8_dir=a.hf_fp8_dir, corpus_path=a.corpus,
            eval_corpus_path=a.eval_corpus, out_dir=a.out, topk=a.topk, n_seqs=a.n_seqs,
            cache_router_logits=a.cache_router_logits,
            teacher_topk_expand=a.teacher_topk_expand, teacher_topk_mult=a.teacher_topk_mult,
            device=device, rank=rank, world=world, log=log,
        )
    elif a.mode == "eval-student":
        model = adapter.load_non_expert_backbone(a.model_dir, log=log)
        sparse_layers = adapter.sparse_layer_indices(model)
        rco_keep = None
        if a.rco_mask:
            rco_keep = gr.load_rco_keep_indices(a.rco_mask, layer_indices=sparse_layers)
            n_exp = adapter.apply_rco_mask(model, rco_keep)
            log(f"[Stage2:eval-student] Applied RCO expert mask ({a.rco_mask}): kept {n_exp} experts/layer")
        else:
            n_exp = adapter.n_experts(model)
        per_rank = n_exp // world
        attach_artifact_to_model(
            adapter, model, a.artifact, rank * per_rank, (rank + 1) * per_rank, device,
            tq158_layers=a.tq158_layers, tequila_lambda=a.tequila_lambda,
            als_iters=a.als_iters, se_topk=a.se_topk, spqr_ratio=a.spqr_ratio,
            se_quant=a.se_quant,
            model_dir=a.model_dir, hf_fp8_dir=a.hf_fp8_dir,
            rco_keep=rco_keep,
            cliff_teacher=a.cliff_teacher, super_experts=a.super_experts,
            bias_correction=a.bias_correction, log=log,
        )
        if a.artifact and os.path.exists(a.artifact):
            load_router_weights_into_model(adapter, model, a.artifact, rco_keep=rco_keep, log=log)
        if a.init_routers:
            load_router_weights_into_model(adapter, model, a.init_routers, rco_keep=rco_keep, log=log)
        ev = torch.load(a.eval_corpus, map_location="cpu", weights_only=True)
        res = eval_per_domain_nll(model, ev, device)
        log(f"[Stage2:eval-student] {json.dumps(res)}")
        if rank == 0:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps({"artifact": a.artifact, **res}, indent=2))
    elif a.mode == "train-e2e":
        run_train_e2e(
            adapter, model_dir=a.model_dir, artifact_path=a.artifact, topk_dir=a.topk_dir,
            out_path=a.out, eval_corpus_path=a.eval_corpus, latents_dir=a.latents_dir,
            init_routers=a.init_routers,
            cliff_teacher=a.cliff_teacher, super_experts=a.super_experts,
            bias_correction=a.bias_correction,
            window_start=a.window_start, window_end=a.window_end, steps=a.steps,
            grad_accum=a.grad_accum, micro_batch=a.micro_batch, optimizer=a.optimizer,
            lr=a.lr, scale_lr=a.scale_lr, ce_weight=a.ce_weight,
            stop_token_boost=a.stop_token_boost, stop_token_ids=a.stop_token_ids,
            grad_clip=a.grad_clip,
            loss_type=a.loss_type, jsd_beta=a.jsd_beta, skew_alpha=a.skew_alpha,
            chunked_lm_head=not a.no_chunked_lm_head, lm_head_chunk_size=a.lm_head_chunk_size,
            block=a.block,
            latent_dtype=a.latent_dtype, grad_ckpt=not a.no_grad_ckpt,
            gsq_anneal=a.gsq_anneal, gsq_k_start=a.gsq_k_start, gsq_k_end=a.gsq_k_end,
            gsq_noise_start=a.gsq_noise_start, gsq_noise_cutoff=a.gsq_noise_cutoff,
            trust_radius=a.trust_radius,
            track_flips=a.track_flips, flip_dampen_start=a.flip_dampen_start,
            flip_osc_threshold=a.flip_osc_threshold, flip_damp_factor=a.flip_damp_factor,
            flip_freeze_frac=a.flip_freeze_frac,
            rco_mask=a.rco_mask,
            offload_activations=a.offload_activations, offload_min_mb=a.offload_min_mb,
            router_kl_weight=a.router_kl_weight, train_routers=a.train_routers, router_lr=a.router_lr,
            hf_fp8_dir=a.hf_fp8_dir, kbvq_bias=a.kbvq_bias, kbvq_calib_seqs=a.kbvq_calib_seqs,
            tq158_layers=a.tq158_layers, tequila_lambda=a.tequila_lambda,
            als_iters=a.als_iters, se_topk=a.se_topk, spqr_ratio=a.spqr_ratio,
            se_quant=a.se_quant,
            healing_lora_rank=a.healing_lora_rank, healing_lora_alpha=a.healing_lora_alpha,
            healing_lr=a.healing_lr,
            unfreeze_loop_gates=a.unfreeze_loop_gates, loop_gate_lr=a.loop_gate_lr,
            eval_every=a.eval_every,
            save_periodic_ckpts=a.save_periodic_ckpts, max_periodic_ckpts=a.max_periodic_ckpts,
            s3_sync_prefix=a.s3_sync_prefix, s3_bucket=a.s3_bucket,
            ep_staging_dir=a.ep_staging_dir,
            seed=a.seed,
            device=device, rank=rank, world=world, log=log,
        )
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
