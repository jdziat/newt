"""Shared primitives for the unified two-stage decoupled MoE LittleBit QAT pipeline.

Combines the verified building blocks from glm-5.3-flash-little-bit and littlebit-biteme:
  - Differentiable EP all-reduce (`ep_all_reduce_sum`, zero backward comms)
  - `LocalEPExperts` (trainable SmoothSign factors), `PackedEPExperts` (1-bit uint8 + 256-entry GPU LUT unpack,
    FP32 trainable scales for Tier 2A), `ActiveWindowEPExperts` (Tier 2B sliding-window),
    `EPShardedDenseExperts`, and `EPShardedFP8Experts` (direct HBM FP8 teacher)
  - Exact tail-preserving Top-K KL divergence (`topk_tail_kl_loss`)
  - Continuous BF16 Stage-1 latent save/load (so Tier 2B preserves true sign margins instead of re-inflating 1-bit)
  - Atomic `lb-inkling-experts-v1` per-layer save/load/merge compatible with `qwen4_moe.py` and `glm53_moe.py` repack
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.numpy import save_file as np_save_file
from safetensors.torch import load_file as pt_load_file, save_file as pt_save_file

_LB_DIR = str(Path(__file__).resolve().parents[1])
if _LB_DIR not in sys.path:
    sys.path.insert(0, _LB_DIR)

import fp8_dequant as f8  # noqa: E402
import gsq_rco as gr  # noqa: E402
import offload_opt as oo  # noqa: E402
import qat as Q  # noqa: E402
import qat_opt as qo  # noqa: E402
import quest_hadamard as qh  # noqa: E402
import tequila_paretoq as tpq  # noqa: E402
import triton_opt as to  # noqa: E402


SE_QUANT_CHOICES = ("fp16", "q4_k")


def q4k_roundtrip_tensor(w: torch.Tensor, block_size: int = 32, super_block_size: int = 256) -> torch.Tensor:
    """Block-32 asymmetric 4-bit super-block roundtrip approximation matching GGUF Q4_K.

    Models Q4_K's 256-element super-blocks (8 sub-blocks of 32 weights) with FP16 super-scales
    `(d, dmin)`, 6-bit quantized sub-block `(scale, min)` in `[0..63]`, and 4-bit unsigned quants
    `q in [0..15]`: `w_hat = eff_scale * q - eff_min`. Preserves STE gradients if `w.requires_grad`.
    """
    orig_shape = w.shape
    orig_dtype = w.dtype
    if w.numel() == 0:
        return w.clone()

    with torch.no_grad():
        wf = w.detach().float()
        d_last = int(wf.shape[-1])
        sb_blocks = max(1, int(super_block_size) // int(block_size))
        eff_sb = sb_blocks * int(block_size)
        pad = (eff_sb - (d_last % eff_sb)) % eff_sb
        if pad > 0:
            wf_pad = F.pad(wf, (0, pad), value=0.0)
        else:
            wf_pad = wf

        # Shape: [..., n_sb, sb_blocks, block_size]
        lead_shape = wf_pad.shape[:-1]
        n_sb = int(wf_pad.shape[-1]) // eff_sb
        blk = wf_pad.reshape(*lead_shape, n_sb, sb_blocks, int(block_size))

        b_min = blk.amin(dim=-1, keepdim=True)
        b_max = blk.amax(dim=-1, keepdim=True)
        # Q4_K stores non-negative min offset m = max(0, -min) so w + m >= 0
        m_raw = (-b_min).clamp_min(0.0)
        hi_raw = torch.maximum(b_max, -m_raw)
        span = (hi_raw + m_raw).clamp_min(0.0)
        sc_raw = span / 15.0

        # 6-bit quantization of sub-block scales & mins per 256-weight super-block using FP16 (d, dmin)
        d = (sc_raw.amax(dim=-2, keepdim=True) / 63.0).half().float()
        dmin = (m_raw.amax(dim=-2, keepdim=True) / 63.0).half().float()

        sc_q = torch.where(d > 0.0, torch.round(sc_raw / d.clamp_min(1e-30)).clamp(0.0, 63.0), torch.zeros_like(sc_raw))
        m_q = torch.where(dmin > 0.0, torch.round(m_raw / dmin.clamp_min(1e-30)).clamp(0.0, 63.0), torch.zeros_like(m_raw))

        eff_sc = d * sc_q
        eff_m = dmin * m_q

        q = torch.where(
            eff_sc > 0.0,
            torch.round((blk + eff_m) / eff_sc.clamp_min(1e-30)).clamp(0.0, 15.0),
            torch.zeros_like(blk),
        )
        w_rec = (eff_sc * q - eff_m).reshape(*lead_shape, n_sb * eff_sb)
        if pad > 0:
            w_rec = w_rec[..., :d_last]
        w_q = w_rec.reshape(orig_shape).to(orig_dtype)

    if w.requires_grad:
        return w + (w_q - w).detach()
    return w_q


@torch.no_grad()
def compute_outlier_split_indices(
    w_down: torch.Tensor,
    act_rms: torch.Tensor | None = None,
    split_ratio: float = 0.01,
) -> torch.Tensor:
    """Identify top `split_ratio` intermediate outlier channels of `w_down [..., d_out, d_ff]`."""
    if split_ratio <= 0.0:
        return torch.empty((0,), dtype=torch.int64, device=w_down.device)
    d_ff = int(w_down.shape[-1])
    if d_ff == 0:
        return torch.empty((0,), dtype=torch.int64, device=w_down.device)
    reduce_dims = tuple(range(w_down.ndim - 1))
    score = w_down.detach().float().abs().amax(dim=reduce_dims)
    if act_rms is not None:
        rms = act_rms.detach().float().to(device=score.device).reshape(-1)
        if rms.numel() != d_ff:
            raise ValueError(f"act_rms length {rms.numel()} != w_down last dim {d_ff}")
        score = score * rms.clamp_min(1e-8)
    k = min(d_ff, max(1, int(round(d_ff * float(split_ratio)))))
    idx = torch.topk(score, k=k, largest=True).indices.sort().values
    return idx.to(torch.int64)


@torch.no_grad()
def apply_outlier_channel_split(
    w_up_or_gate: torch.Tensor,
    w_down: torch.Tensor,
    split_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Duplicate top outlier intermediate channels and halve their `w_down` columns (exact forward invariance).

    Supports both single `[..., d_ff, d_in]` projections and fused `[..., 2*d_ff, d_in]` `gate_up_proj`
    weights (duplicating `split_idx` inside both `gate` and `up` halves).
    """
    idx = split_idx.to(device=w_down.device, dtype=torch.int64).reshape(-1)
    if idx.numel() == 0:
        return w_up_or_gate.clone(), w_down.clone()

    d_ff = int(w_down.shape[-1])
    w_down_half = w_down.clone()
    w_down_half[..., idx] = w_down_half[..., idx] * 0.5
    w_down_split = torch.cat([w_down_half, w_down_half.index_select(-1, idx)], dim=-1).contiguous()

    idx_u = idx.to(device=w_up_or_gate.device)
    u_rows = int(w_up_or_gate.shape[-2])
    if u_rows == d_ff:
        w_up_split = torch.cat([w_up_or_gate, w_up_or_gate.index_select(-2, idx_u)], dim=-2).contiguous()
    elif u_rows == 2 * d_ff:
        gate, up = w_up_or_gate.chunk(2, dim=-2)
        gate_s = torch.cat([gate, gate.index_select(-2, idx_u)], dim=-2)
        up_s = torch.cat([up, up.index_select(-2, idx_u)], dim=-2)
        w_up_split = torch.cat([gate_s, up_s], dim=-2).contiguous()
    else:
        raise ValueError(
            f"w_up_or_gate rows {u_rows} must equal d_ff ({d_ff}) or 2*d_ff ({2 * d_ff})"
        )
    return w_up_split, w_down_split


class SignFlipTracker:
    """Live sign-flip rate monitoring + per-element EMA oscillation tracking + late-stage gradient dampening."""

    def __init__(self, ema_decay: float = 0.9) -> None:
        self.ema_decay = float(ema_decay)
        self._prev_signs: dict[int, torch.Tensor] = {}
        self._osc_ema: dict[int, torch.Tensor] = {}
        self.step_count: int = 0
        self.last_stats: dict[str, float] = {}

    @staticmethod
    def _iter_latent_params(modules) -> list[tuple[str, nn.Parameter]]:
        out: list[tuple[str, nn.Parameter]] = []
        if isinstance(modules, nn.Module):
            modules_iter = [modules]
        else:
            modules_iter = list(modules)
        for idx, item in enumerate(modules_iter):
            if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], int):
                lid, mod = item
                key = f"L{lid:02d}"
                if hasattr(mod, "latent_params") and callable(mod.latent_params):
                    for p in mod.latent_params():
                        out.append((key, p))
                elif isinstance(mod, nn.Module):
                    for p in mod.parameters():
                        if p.requires_grad:
                            out.append((key, p))
            elif isinstance(item, nn.Parameter):
                out.append((f"P{idx:02d}", item))
            elif hasattr(item, "latent_params") and callable(item.latent_params):
                for p in item.latent_params():
                    out.append((f"L{idx:02d}", p))
            elif isinstance(item, nn.Module):
                for p in item.parameters():
                    out.append((f"L{idx:02d}", p))
        return out

    @torch.no_grad()
    def track_step(self, modules) -> dict[str, float]:
        """Measure per-layer & global sign-flip rate and update per-element EMA oscillation counters."""
        self.step_count += 1
        layer_flips: dict[str, int] = {}
        layer_totals: dict[str, int] = {}
        total_flips = 0
        total_elems = 0
        ema_sum = 0.0
        ema_max = 0.0

        for key, p in self._iter_latent_params(modules):
            pid = id(p)
            cur_sign = p.detach() >= 0
            n = int(cur_sign.numel())
            if n == 0:
                continue
            if pid not in self._prev_signs or self._prev_signs[pid].shape != cur_sign.shape:
                self._prev_signs[pid] = cur_sign.clone()
                ema_dtype = torch.float16 if (cur_sign.device.type == "cuda" and n > 1_000_000) else torch.float32
                self._osc_ema[pid] = torch.zeros(cur_sign.shape, dtype=ema_dtype, device=cur_sign.device)
                flips = 0
            else:
                prev_sign = self._prev_signs[pid]
                if prev_sign.device != cur_sign.device:
                    prev_sign = prev_sign.to(cur_sign.device)
                    self._prev_signs[pid] = prev_sign
                flipped = cur_sign != prev_sign
                flips = int(flipped.sum().item())
                ema = self._osc_ema[pid]
                if ema.device != cur_sign.device:
                    ema = ema.to(cur_sign.device)
                    self._osc_ema[pid] = ema
                ema.mul_(self.ema_decay).add_(flipped.to(ema.dtype), alpha=1.0 - self.ema_decay)
                prev_sign.copy_(cur_sign)

            ema_t = self._osc_ema[pid]
            ema_sum += float(ema_t.float().sum().item())
            cur_max = float(ema_t.float().max().item())
            if cur_max > ema_max:
                ema_max = cur_max

            layer_flips[key] = layer_flips.get(key, 0) + flips
            layer_totals[key] = layer_totals.get(key, 0) + n
            total_flips += flips
            total_elems += n

        global_rate = float(total_flips) / max(total_elems, 1)
        stats: dict[str, float] = {
            "global_flip_rate": global_rate,
            "flip_rate": global_rate,
            "mean_osc_ema": ema_sum / max(total_elems, 1),
            "max_osc_ema": ema_max,
        }
        for key, tot in layer_totals.items():
            stats[f"{key}_flip_rate"] = float(layer_flips[key]) / max(tot, 1)
        self.last_stats = stats
        return stats

    @torch.no_grad()
    def apply_flip_dampening(
        self,
        modules,
        progress: float,
        start_frac: float = 0.75,
        osc_threshold: float = 0.15,
        damp_factor: float = 0.1,
        freeze_frac: float = 0.90,
    ) -> int:
        """Scale down (or zero after `freeze_frac`) gradients on high-oscillation latent boundary weights."""
        if progress < start_frac:
            return 0
        total_dampened = 0
        scale = 0.0 if progress > freeze_frac else float(damp_factor)
        for _key, p in self._iter_latent_params(modules):
            if p.grad is None:
                continue
            ema = self._osc_ema.get(id(p))
            if ema is None or ema.shape != p.grad.shape:
                continue
            if ema.device != p.grad.device:
                ema = ema.to(p.grad.device)
                self._osc_ema[id(p)] = ema
            high_osc = ema > osc_threshold
            cnt = int(high_osc.sum().item())
            if cnt == 0:
                continue
            if scale == 0.0:
                p.grad.masked_fill_(high_osc, 0.0)
            else:
                p.grad.copy_(torch.where(high_osc, p.grad * scale, p.grad))
            total_dampened += cnt
        return total_dampened


# ------------------------------------------------------------------------------------------------
# Sign packing (N-D along last axis, LSB-first, matching littlebit.pack_signs)
# ------------------------------------------------------------------------------------------------

def pack_signs_nd(signs: np.ndarray) -> np.ndarray:
    """Pack {-1, +1} array [..., r] -> uint8 [..., ceil(r/8)] (LSB-first, bit 1 == +1)."""
    bits = (np.asarray(signs) > 0).astype(np.uint8)
    return np.packbits(bits, axis=-1, bitorder="little")


def unpack_signs_nd(packed: np.ndarray, r: int) -> np.ndarray:
    """Unpack uint8 [..., ceil(r/8)] -> int8 {-1, +1} [..., r]."""
    bits = np.unpackbits(np.asarray(packed, dtype=np.uint8), axis=-1, bitorder="little")[..., :r]
    return np.where(bits == 1, 1, -1).astype(np.int8)


_BIT_LUT_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def unpack_bits_gpu(packed_u8: torch.Tensor, r: int, dtype: torch.dtype) -> torch.Tensor:
    """Fast single-lookup GPU LSB-first bit unpack uint8 [..., ceil(r/8)] -> {-1, +1} [..., r] in `dtype`."""
    key = (packed_u8.device, dtype)
    lut = _BIT_LUT_CACHE.get(key)
    if lut is None:
        vals = torch.arange(256, device=packed_u8.device, dtype=torch.int32).unsqueeze(-1)
        shifts = torch.arange(8, device=packed_u8.device, dtype=torch.int32)
        lut = (((vals >> shifts) & 1) * 2 - 1).to(dtype).contiguous()
        _BIT_LUT_CACHE[key] = lut
    out = lut[packed_u8.to(torch.int64)].reshape(*packed_u8.shape[:-1], -1)
    return out[..., :r] if out.shape[-1] != r else out


def preserve_signbit_nonzero(t: torch.Tensor, eps: float = 5e-4) -> torch.Tensor:
    """Preserve IEEE signbit on FP8 E4M3 / BF16 `-0.0` underflows so `(u >= 0)` matches packed signs 100.0%."""
    tf = t.to(torch.float32)
    return torch.where(tf == 0.0, torch.where(torch.signbit(tf), -float(eps), float(eps)), tf)


# ------------------------------------------------------------------------------------------------
# Differentiable EP All-Reduce (forward sum, backward identity -> zero backward comms)
# ------------------------------------------------------------------------------------------------

class _AllReduceSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            out = x.clone()
            dist.all_reduce(out, op=dist.ReduceOp.SUM)
            return out
        return x

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output


def ep_all_reduce_sum(x: torch.Tensor) -> torch.Tensor:
    return _AllReduceSum.apply(x)


# ------------------------------------------------------------------------------------------------
# Exact Tail-Aware Top-K KL Divergence
# ------------------------------------------------------------------------------------------------

def topk_tail_kl_loss(
    student_logits: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_logp_t: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Exact tail-preserving KL(p_T || p_S) from cached Top-K teacher log-probabilities.

    Args:
      student_logits: [N, V] student logits
      topk_idx:       [N, K] int32/int64 token ids of teacher top-K
      topk_logp_t:    [N, K] teacher log_softmax values at `topk_idx` (computed at `temperature`)
    """
    z = student_logits.float()
    if temperature != 1.0:
        z = z / temperature
    logp_s = F.log_softmax(z, dim=-1)
    logp_s_top = logp_s.gather(-1, topk_idx.to(torch.int64))

    logp_t_top = topk_logp_t.float()
    p_t_top = logp_t_top.exp()
    p_t_tail = (1.0 - p_t_top.sum(dim=-1)).clamp(min=0.0)

    p_s_top = logp_s_top.exp().sum(dim=-1).clamp(max=1.0 - 1e-7)
    logp_s_tail = torch.log((1.0 - p_s_top).clamp(min=1e-7))

    kl_top = (p_t_top * (logp_t_top - logp_s_top)).sum(dim=-1)
    kl_tail = torch.where(
        p_t_tail > 1e-7,
        p_t_tail * (torch.log(p_t_tail.clamp(min=1e-12)) - logp_s_tail),
        torch.zeros_like(p_t_tail),
    )
    loss = (kl_top + kl_tail).mean()
    if temperature != 1.0:
        loss = loss * (temperature * temperature)
    return loss


# ------------------------------------------------------------------------------------------------
# EP-Sharded Expert Modules (Trainable, Packed-Sign, Active-Window, Dense, FP8)
# ------------------------------------------------------------------------------------------------

def _normalize_swiglu_limit(
    limit: float | tuple[float, float] | list[float] | None,
) -> float | tuple[float, float] | None:
    if limit is None:
        return None
    if isinstance(limit, (tuple, list)):
        g, u = float(limit[0]), float(limit[1])
        return (g, u) if (g > 0 and u > 0) else None
    v = float(limit)
    return v if v > 0 else None


def _swiglu(gu: torch.Tensor, limit: float | tuple[float, float] | None) -> torch.Tensor:
    gate, up = gu.chunk(2, dim=-1)
    if isinstance(limit, tuple):
        g_cap, u_cap = limit
        dt = gate.dtype
        g_f, u_f = gate.float(), up.float()
        out = (torch.tanh(g_f / g_cap) * g_cap) * torch.sigmoid(g_f) * (torch.tanh(u_f / u_cap) * u_cap)
        return out.to(dt)
    if limit is not None and limit > 0:
        return F.silu(gate.clamp(max=limit)) * up.clamp(min=-limit, max=limit)
    return F.silu(gate) * up


class LocalEPExperts(nn.Module):
    """Owns a contiguous slice `[e0, e1)` of a sparse layer's routed experts in LittleBit dual/single-path form."""

    def __init__(
        self,
        gu_init: dict[str, torch.Tensor],
        dn_init: dict[str, torch.Tensor],
        e0: int,
        e1: int,
        swiglu_limit: float | None = None,
        latent_dtype: torch.dtype = torch.bfloat16,
        hadamard_block: int = 0,
    ):
        super().__init__()
        self.e0 = int(e0)
        self.e1 = int(e1)
        self.n_local = self.e1 - self.e0
        self.swiglu_limit = _normalize_swiglu_limit(swiglu_limit)
        self.hadamard_block = int(hadamard_block)
        self.residual = "res_u" in gu_init
        self.r_gu = int(gu_init["pri_u"].shape[-1])
        self.r_dn = int(dn_init["pri_u"].shape[-1])
        self.d_gu_out = int(gu_init["pri_u"].shape[1])
        self.d_in = int(gu_init["pri_v"].shape[1])
        self.d_dn_out = int(dn_init["pri_u"].shape[1])
        self.d_mid = int(dn_init["pri_v"].shape[1])
        self.prefixes = ("pri", "res") if self.residual else ("pri",)
        self.has_shared = ("shared_u" in gu_init) and ("shared_u" in dn_init)
        self.r_gu_shared = int(gu_init["shared_u"].shape[-1]) if self.has_shared else 0
        self.r_dn_shared = int(dn_init["shared_u"].shape[-1]) if self.has_shared else 0
        self.n_gu_groups = (
            int(gu_init["shared_u"].shape[0]) if (self.has_shared and gu_init["shared_u"].ndim == 3)
            else (1 if self.has_shared else 0)
        )
        self.n_dn_groups = (
            int(dn_init["shared_u"].shape[0]) if (self.has_shared and dn_init["shared_u"].ndim == 3)
            else (1 if self.has_shared else 0)
        )
        self.shared_groups = max(self.n_gu_groups, self.n_dn_groups)

        for tag, init in (("gu", gu_init), ("dn", dn_init)):
            for pfx in self.prefixes:
                setattr(self, f"{tag}_{pfx}_u", nn.Parameter(init[f"{pfx}_u"].to(latent_dtype).contiguous()))
                setattr(self, f"{tag}_{pfx}_v", nn.Parameter(init[f"{pfx}_v"].to(latent_dtype).contiguous()))
                for lf in ("h", "g", "l"):
                    # Scales are ~0.4% of params and ALWAYS kept FP32 to avoid BF16 ULP dead-zones
                    setattr(self, f"{tag}_{pfx}_{lf}", nn.Parameter(init[f"{pfx}_{lf}"].float().contiguous()))
            if self.has_shared:
                setattr(self, f"{tag}_shared_u", nn.Parameter(init["shared_u"].to(latent_dtype).contiguous()))
                setattr(self, f"{tag}_shared_v", nn.Parameter(init["shared_v"].to(latent_dtype).contiguous()))
                for lf in ("h", "g", "l", "alpha"):
                    setattr(self, f"{tag}_shared_{lf}", nn.Parameter(init[f"shared_{lf}"].float().contiguous()))
                if "shared_group_ids" in init:
                    self.register_buffer(
                        f"{tag}_shared_group_ids",
                        init["shared_group_ids"].to(torch.int32).contiguous(),
                        persistent=True,
                    )

    def latent_params(self) -> list[nn.Parameter]:
        return [p for n, p in self.named_parameters() if n.endswith(("_u", "_v"))]

    def scale_params(self) -> list[nn.Parameter]:
        return [p for n, p in self.named_parameters() if not n.endswith(("_u", "_v"))]

    def _prep_stacks(
        self,
        tag: str,
        eval_packed: bool,
        dt: torch.dtype,
        smooth_k: float = Q.SMOOTHSIGN_K,
        noise_scale: float = 0.0,
        trust_radius: float = 0.0,
    ):
        stacks = []
        for pfx in self.prefixes:
            u = getattr(self, f"{tag}_{pfx}_u")
            v = getattr(self, f"{tag}_{pfx}_v")
            h = getattr(self, f"{tag}_{pfx}_h")
            g = getattr(self, f"{tag}_{pfx}_g")
            l = getattr(self, f"{tag}_{pfx}_l")
            if eval_packed:
                su = torch.where(u >= 0, torch.ones((), dtype=dt, device=u.device), -torch.ones((), dtype=dt, device=u.device))
                sv = torch.where(v >= 0, torch.ones((), dtype=dt, device=v.device), -torch.ones((), dtype=dt, device=v.device))
                h, g, l = h.half().to(dt), g.half().to(dt), l.half().to(dt)
            else:
                if trust_radius > 0.0:
                    su = qh.QuestTrustSign.apply(u, smooth_k, noise_scale, trust_radius).to(dt)
                    sv = qh.QuestTrustSign.apply(v, smooth_k, noise_scale, trust_radius).to(dt)
                elif noise_scale > 0.0 or smooth_k != Q.SMOOTHSIGN_K:
                    su = gr.GsqBinarySign.apply(u, smooth_k, noise_scale).to(dt)
                    sv = gr.GsqBinarySign.apply(v, smooth_k, noise_scale).to(dt)
                else:
                    su = Q.SmoothSign.apply(u, Q.SMOOTHSIGN_K).to(dt)
                    sv = Q.SmoothSign.apply(v, Q.SMOOTHSIGN_K).to(dt)
                h, g, l = h.to(dt), g.to(dt), l.to(dt)
            stacks.append((su, sv, h, g, l))
        return stacks

    def _prep_shared(
        self,
        tag: str,
        eval_packed: bool,
        dt: torch.dtype,
        smooth_k: float = Q.SMOOTHSIGN_K,
        noise_scale: float = 0.0,
        trust_radius: float = 0.0,
    ):
        if not self.has_shared:
            return None
        u = getattr(self, f"{tag}_shared_u")
        v = getattr(self, f"{tag}_shared_v")
        h = getattr(self, f"{tag}_shared_h")
        g = getattr(self, f"{tag}_shared_g")
        l = getattr(self, f"{tag}_shared_l")
        a = getattr(self, f"{tag}_shared_alpha")
        if eval_packed:
            su = torch.where(u >= 0, torch.ones((), dtype=dt, device=u.device), -torch.ones((), dtype=dt, device=u.device))
            sv = torch.where(v >= 0, torch.ones((), dtype=dt, device=v.device), -torch.ones((), dtype=dt, device=v.device))
            h, g, l, a = h.half().to(dt), g.half().to(dt), l.half().to(dt), a.to(dt)
        else:
            if trust_radius > 0.0:
                su = qh.QuestTrustSign.apply(u, smooth_k, noise_scale, trust_radius).to(dt)
                sv = qh.QuestTrustSign.apply(v, smooth_k, noise_scale, trust_radius).to(dt)
            elif noise_scale > 0.0 or smooth_k != Q.SMOOTHSIGN_K:
                su = gr.GsqBinarySign.apply(u, smooth_k, noise_scale).to(dt)
                sv = gr.GsqBinarySign.apply(v, smooth_k, noise_scale).to(dt)
            else:
                su = Q.SmoothSign.apply(u, Q.SMOOTHSIGN_K).to(dt)
                sv = Q.SmoothSign.apply(v, Q.SMOOTHSIGN_K).to(dt)
            h, g, l, a = h.to(dt), g.to(dt), l.to(dt), a.to(dt)
        gids = getattr(self, f"{tag}_shared_group_ids", None)
        return (su, sv, h, g, l, a, gids)

    @staticmethod
    def _apply_from_stacks(x_e: torch.Tensor, le: int, stacks, shared=None) -> torch.Tensor:
        y = None
        for su, sv, h, g, l in stacks:
            z = ((x_e * g[le]) @ sv[le]) * l[le]
            yp = (z @ su[le].t()) * h[le]
            y = yp if y is None else (y + yp)
        if shared is not None:
            if len(shared) == 7:
                su_s, sv_s, h_s, g_s, l_s, a_s, gids = shared
            else:
                su_s, sv_s, h_s, g_s, l_s, a_s = shared
                gids = None
            if gids is not None and su_s.ndim == 3:
                c = int(gids[le].item())
                zs = ((x_e * g_s[c]) @ sv_s[c]) * l_s[c]
                ys = ((zs @ su_s[c].t()) * h_s[c]) * a_s[le]
            else:
                zs = ((x_e * g_s) @ sv_s) * l_s
                ys = ((zs @ su_s.t()) * h_s) * a_s[le]
            y = y + ys
        return y

    @staticmethod
    def _apply_bmm_from_stacks(x_pad: torch.Tensor, stacks, shared=None) -> torch.Tensor:
        y = None
        for su, sv, h, g, l in stacks:
            z = torch.bmm(x_pad * g.unsqueeze(1), sv) * l.unsqueeze(1)
            yp = torch.bmm(z, su.transpose(1, 2)) * h.unsqueeze(1)
            y = yp if y is None else (y + yp)
        if shared is not None:
            if len(shared) == 7:
                su_s, sv_s, h_s, g_s, l_s, a_s, gids = shared
            else:
                su_s, sv_s, h_s, g_s, l_s, a_s = shared
                gids = None
            if gids is not None and su_s.ndim == 3:
                gids_l = gids.long()
                g_e = g_s.index_select(0, gids_l)
                sv_e = sv_s.index_select(0, gids_l)
                l_e = l_s.index_select(0, gids_l)
                su_e = su_s.index_select(0, gids_l)
                h_e = h_s.index_select(0, gids_l)
                zs = torch.bmm(x_pad * g_e.unsqueeze(1), sv_e) * l_e.unsqueeze(1)
                ys = (torch.bmm(zs, su_e.transpose(1, 2)) * h_e.unsqueeze(1)) * a_s.view(-1, 1, 1)
            else:
                x_2d = x_pad.reshape(-1, x_pad.shape[-1])
                zs = ((x_2d * g_s) @ sv_s) * l_s
                ys = ((zs @ su_s.t()) * h_s).reshape(x_pad.shape[0], x_pad.shape[1], -1) * a_s.view(-1, 1, 1)
            y = y + ys
        return y

    def forward_local(
        self,
        x_flat: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_w: torch.Tensor,
        eval_packed: bool = False,
        *,
        smooth_k: float = Q.SMOOTHSIGN_K,
        noise_scale: float = 0.0,
        trust_radius: float = 0.0,
        teacher_gu_dn: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        N_tok, H = x_flat.shape
        dt = x_flat.dtype
        out = torch.zeros((N_tok, H), dtype=dt, device=x_flat.device)
        per_err = torch.zeros((), dtype=torch.float32, device=x_flat.device)
        per_ref = torch.zeros((), dtype=torch.float32, device=x_flat.device)
        mask = (topk_idx >= self.e0) & (topk_idx < self.e1)
        if not mask.any():
            return (out, per_err, per_ref) if teacher_gu_dn is not None else out
        tok_ids, slot_ids = torch.nonzero(mask, as_tuple=True)
        local_e = topk_idx[tok_ids, slot_ids] - self.e0
        weights = topk_w[tok_ids, slot_ids].to(dt)

        order = torch.argsort(local_e)
        local_e, tok_ids, weights = local_e[order], tok_ids[order], weights[order]
        counts_t = torch.bincount(local_e, minlength=self.n_local)
        x_sorted = x_flat.index_select(0, tok_ids)

        gu_stacks = self._prep_stacks("gu", eval_packed, dt, smooth_k=smooth_k, noise_scale=noise_scale, trust_radius=trust_radius)
        dn_stacks = self._prep_stacks("dn", eval_packed, dt, smooth_k=smooth_k, noise_scale=noise_scale, trust_radius=trust_radius)
        gu_shared = self._prep_shared("gu", eval_packed, dt, smooth_k=smooth_k, noise_scale=noise_scale, trust_radius=trust_radius)
        dn_shared = self._prep_shared("dn", eval_packed, dt, smooth_k=smooth_k, noise_scale=noise_scale, trust_radius=trust_radius)

        hb = self.hadamard_block
        max_c = int(counts_t.max().item()) if local_e.numel() > 0 else 0
        # Guard padded bmm against extreme routing skew (OOM hazard if n_local * max_c >> total routed tokens)
        use_bmm_now = (
            teacher_gu_dn is None
            and hb == 0
            and max_c > 0
            and (self.n_local * max_c <= max(4 * int(local_e.numel()), 4096))
        )
        if use_bmm_now:
            starts = torch.cumsum(counts_t, 0) - counts_t
            pos = torch.arange(local_e.numel(), device=x_flat.device) - starts[local_e]
            x_pad = torch.zeros((self.n_local, max_c, H), dtype=dt, device=x_flat.device)
            x_pad[local_e, pos] = x_sorted
            gu_pad = self._apply_bmm_from_stacks(x_pad, gu_stacks, shared=gu_shared)
            act_pad = _swiglu(gu_pad, self.swiglu_limit)
            ye_pad = self._apply_bmm_from_stacks(act_pad, dn_stacks, shared=dn_shared)
            ye = ye_pad[local_e, pos] * weights.unsqueeze(-1)
            out.index_add_(0, tok_ids, ye.to(out.dtype))
            return out

        counts = counts_t.tolist()
        off = 0
        for le, cnt in enumerate(counts):
            if cnt == 0:
                continue
            xe = x_sorted[off: off + cnt]
            xe_in = qh.fwht(xe, block_size=hb) if hb > 0 else xe
            gu = self._apply_from_stacks(xe_in, le, gu_stacks, shared=gu_shared)
            act = _swiglu(gu, self.swiglu_limit)
            act_in = qh.fwht(act, block_size=hb) if hb > 0 else act
            ye_raw = self._apply_from_stacks(act_in, le, dn_stacks, shared=dn_shared)
            if teacher_gu_dn is not None:
                with torch.no_grad():
                    t_gu, t_dn = teacher_gu_dn
                    t_out = F.linear(_swiglu(F.linear(xe, t_gu[le].to(dt)), self.swiglu_limit), t_dn[le].to(dt)).float()
                per_err = per_err + (ye_raw.float() - t_out).pow(2).sum()
                per_ref = per_ref + t_out.pow(2).sum()
            ye = ye_raw * weights[off: off + cnt].unsqueeze(-1)
            out.index_add_(0, tok_ids[off: off + cnt], ye.to(out.dtype))
            off += cnt
        return (out, per_err, per_ref) if teacher_gu_dn is not None else out

    @torch.no_grad()
    def pack_local_cpu(self) -> dict[str, dict[str, np.ndarray]]:
        """Pack local experts `[e0, e1)` into uint8 sign bits + f16 scales on CPU."""
        packed = {}
        for tag, sname in (("gu", "gate_up"), ("dn", "down")):
            d = {}
            for pfx in self.prefixes:
                u = getattr(self, f"{tag}_{pfx}_u").detach().float().cpu().numpy()
                v = getattr(self, f"{tag}_{pfx}_v").detach().float().cpu().numpy()
                d[f"{pfx}.u_bits"] = pack_signs_nd(np.where(u >= 0, 1, -1))
                d[f"{pfx}.v_bits"] = pack_signs_nd(np.where(v >= 0, 1, -1))
                for lf in ("h", "g", "l"):
                    d[f"{pfx}.{lf}"] = getattr(self, f"{tag}_{pfx}_{lf}").detach().float().cpu().numpy().astype(np.float16)
            if self.has_shared:
                us = getattr(self, f"{tag}_shared_u").detach().float().cpu().numpy()
                vs = getattr(self, f"{tag}_shared_v").detach().float().cpu().numpy()
                d["shared.u_bits"] = pack_signs_nd(np.where(us >= 0, 1, -1))
                d["shared.v_bits"] = pack_signs_nd(np.where(vs >= 0, 1, -1))
                for lf in ("h", "g", "l"):
                    d[f"shared.{lf}"] = getattr(self, f"{tag}_shared_{lf}").detach().float().cpu().numpy().astype(np.float16)
                d["shared.alpha"] = getattr(self, f"{tag}_shared_alpha").detach().float().cpu().numpy().astype(np.float32)
                if hasattr(self, f"{tag}_shared_group_ids"):
                    d["shared.group_ids"] = getattr(self, f"{tag}_shared_group_ids").detach().cpu().numpy().astype(np.int32)
            kb = getattr(self, f"{tag}_kbvq_bias", None)
            if kb is not None:
                d["lb.bias"] = kb.detach().float().cpu().numpy().astype(np.float32)
            packed[sname] = d
        return packed

    @torch.no_grad()
    def export_latents_local_cpu(self) -> dict[str, torch.Tensor]:
        """Export continuous BF16 latents + FP32 scales on CPU so Stage 2 Tier 2B can resume exact margins."""
        sd = {}
        for tag, sname in (("gu", "gate_up"), ("dn", "down")):
            for pfx in self.prefixes:
                sd[f"{sname}.{pfx}.u"] = getattr(self, f"{tag}_{pfx}_u").detach().to(torch.bfloat16).cpu().contiguous()
                sd[f"{sname}.{pfx}.v"] = getattr(self, f"{tag}_{pfx}_v").detach().to(torch.bfloat16).cpu().contiguous()
                for lf in ("h", "g", "l"):
                    sd[f"{sname}.{pfx}.{lf}"] = getattr(self, f"{tag}_{pfx}_{lf}").detach().float().cpu().contiguous()
            if self.has_shared:
                sd[f"{sname}.shared.u"] = getattr(self, f"{tag}_shared_u").detach().to(torch.bfloat16).cpu().contiguous()
                sd[f"{sname}.shared.v"] = getattr(self, f"{tag}_shared_v").detach().to(torch.bfloat16).cpu().contiguous()
                for lf in ("h", "g", "l", "alpha"):
                    sd[f"{sname}.shared.{lf}"] = getattr(self, f"{tag}_shared_{lf}").detach().float().cpu().contiguous()
                if hasattr(self, f"{tag}_shared_group_ids"):
                    sd[f"{sname}.shared.group_ids"] = getattr(self, f"{tag}_shared_group_ids").detach().to(torch.int32).cpu().contiguous()
        return sd


class ActiveWindowEPExperts(LocalEPExperts):
    """Tier 2B active-window experts: SmoothSign / GSQ forward + differentiable EP all-reduce."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.smooth_k: float = Q.SMOOTHSIGN_K
        self.noise_scale: float = 0.0
        self.trust_radius: float = 0.0

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x_flat = hidden_states.reshape(-1, orig_shape[-1])
        idx_flat = top_k_index.reshape(-1, top_k_index.shape[-1])
        w_flat = top_k_weights.reshape(-1, top_k_weights.shape[-1])
        use_k = self.smooth_k if self.training else Q.SMOOTHSIGN_K
        use_noise = self.noise_scale if self.training else 0.0
        use_trust = self.trust_radius if self.training else 0.0
        y_loc = self.forward_local(
            x_flat, idx_flat, w_flat,
            eval_packed=not self.training,
            smooth_k=use_k,
            noise_scale=use_noise,
            trust_radius=use_trust,
        )
        return ep_all_reduce_sum(y_loc).reshape(orig_shape)


class PackedEPExperts(nn.Module):
    """Memory-lean EP LittleBit experts storing sign bits packed in 1-bit uint8 (Tier 2A / inactive Tier 2B).

    Supports fast vectorized padded `torch.bmm` with pre-unpacked `int8` sign buffers on GPU (`enable_fast_bmm()`),
    as well as both K=1 global shared bases and K>1 Sub-MoE clustered shared bases.
    """

    def __init__(
        self,
        layer_pack: dict[str, dict[str, np.ndarray]],
        e0: int,
        e1: int,
        r_gu: int,
        r_dn: int,
        swiglu_limit: float | None = None,
        train_scales: bool = False,
        fast_bmm: bool = True,
        se_quant: str = "fp16",
    ):
        super().__init__()
        if se_quant not in SE_QUANT_CHOICES:
            raise ValueError(f"se_quant must be one of {SE_QUANT_CHOICES}, got {se_quant!r}")
        self.e0 = int(e0)
        self.e1 = int(e1)
        self.n_local = self.e1 - self.e0
        self.r_gu = int(r_gu)
        self.r_dn = int(r_dn)
        self.swiglu_limit = _normalize_swiglu_limit(swiglu_limit)
        self.se_quant = str(se_quant)
        self.prefixes = ("pri", "res") if "res.u_bits" in layer_pack["gate_up"] else ("pri",)
        self.has_shared = ("shared.u_bits" in layer_pack["gate_up"]) and ("shared.u_bits" in layer_pack["down"])
        self.r_gu_shared = int(layer_pack["gate_up"]["shared.l"].shape[-1]) if self.has_shared else 0
        self.r_dn_shared = int(layer_pack["down"]["shared.l"].shape[-1]) if self.has_shared else 0
        self.n_gu_groups = (
            int(layer_pack["gate_up"]["shared.u_bits"].shape[0])
            if (self.has_shared and layer_pack["gate_up"]["shared.u_bits"].ndim == 3)
            else (1 if self.has_shared else 0)
        )
        self.n_dn_groups = (
            int(layer_pack["down"]["shared.u_bits"].shape[0])
            if (self.has_shared and layer_pack["down"]["shared.u_bits"].ndim == 3)
            else (1 if self.has_shared else 0)
        )
        self.shared_groups = max(self.n_gu_groups, self.n_dn_groups)
        self.d_gu_out = int(layer_pack["gate_up"]["pri.h"].shape[1])
        self.d_in = int(layer_pack["gate_up"]["pri.g"].shape[1])
        self.d_dn_out = int(layer_pack["down"]["pri.h"].shape[1])
        self.d_mid = int(layer_pack["down"]["pri.g"].shape[1])
        self.use_fast_bmm = bool(fast_bmm)
        self._has_i8 = False
        self._dn_se_local_map: dict[int, int] = {}

        if "bias" in layer_pack["down"]:
            b_arr = np.asarray(layer_pack["down"]["bias"], dtype=np.float32)
            b_loc = b_arr[e0:e1].copy() if b_arr.ndim == 2 else np.broadcast_to(b_arr[None, :], (self.n_local, self.d_dn_out)).copy()
            self.register_buffer("dn_bias", torch.from_numpy(b_loc), persistent=False)
        else:
            self.dn_bias = None

        if "se" in layer_pack["down"]:
            se_ids_all = np.asarray(layer_pack["down"]["se"]["se_ids"], dtype=np.int32).reshape(-1)
            se_w_all = np.asarray(layer_pack["down"]["se"]["se_weights"])
            loc_ids, loc_ws = [], []
            for idx_se, gid in enumerate(se_ids_all.tolist()):
                if self.e0 <= gid < self.e1:
                    le_se = gid - self.e0
                    self._dn_se_local_map[le_se] = len(loc_ids)
                    loc_ids.append(le_se)
                    loc_ws.append(se_w_all[idx_se])
            if loc_ids:
                self.register_buffer("dn_se_local_ids", torch.tensor(loc_ids, dtype=torch.long), persistent=False)
                self.register_buffer(
                    "dn_se_weights",
                    torch.from_numpy(np.stack(loc_ws, axis=0).astype(np.float32)).to(torch.bfloat16).contiguous(),
                    persistent=False,
                )
            else:
                self.dn_se_local_ids = None
                self.dn_se_weights = None
        else:
            self.dn_se_local_ids = None
            self.dn_se_weights = None

        for tag, sname in (("gu", "gate_up"), ("dn", "down")):
            d = layer_pack[sname]
            for pfx in self.prefixes:
                self.register_buffer(f"{tag}_{pfx}_ub", torch.from_numpy(d[f"{pfx}.u_bits"][e0:e1].copy()), persistent=False)
                self.register_buffer(f"{tag}_{pfx}_vb", torch.from_numpy(d[f"{pfx}.v_bits"][e0:e1].copy()), persistent=False)
                for lf in ("h", "g", "l"):
                    t = torch.from_numpy(d[f"{pfx}.{lf}"][e0:e1].astype(np.float32).copy())
                    if train_scales:
                        setattr(self, f"{tag}_{pfx}_{lf}", nn.Parameter(t))
                    else:
                        self.register_buffer(f"{tag}_{pfx}_{lf}", t, persistent=False)
            if self.has_shared:
                self.register_buffer(f"{tag}_shared_ub", torch.from_numpy(d["shared.u_bits"].copy()), persistent=False)
                self.register_buffer(f"{tag}_shared_vb", torch.from_numpy(d["shared.v_bits"].copy()), persistent=False)
                for lf in ("h", "g", "l"):
                    t = torch.from_numpy(d[f"shared.{lf}"].astype(np.float32).copy())
                    if train_scales:
                        setattr(self, f"{tag}_shared_{lf}", nn.Parameter(t))
                    else:
                        self.register_buffer(f"{tag}_shared_{lf}", t, persistent=False)
                ta = torch.from_numpy(d["shared.alpha"][e0:e1].astype(np.float32).copy())
                if train_scales:
                    setattr(self, f"{tag}_shared_alpha", nn.Parameter(ta))
                else:
                    self.register_buffer(f"{tag}_shared_alpha", ta, persistent=False)
                if "shared.group_ids" in d:
                    self.register_buffer(
                        f"{tag}_shared_group_ids",
                        torch.from_numpy(d["shared.group_ids"][e0:e1].astype(np.int32).copy()),
                        persistent=False,
                    )
            if "lb.bias" in d:
                self.register_buffer(
                    f"{tag}_kbvq_bias",
                    torch.from_numpy(d["lb.bias"][e0:e1].astype(np.float32).copy()),
                    persistent=False,
                )

    @torch.no_grad()
    def enable_fast_bmm(self, device: torch.device | str | None = None) -> "PackedEPExperts":
        """Pre-unpack uint8 sign bits into `int8` buffers on `device` while keeping CPU uint8 for `pack_local_cpu()`."""
        if device is None:
            dev = getattr(self, "gu_pri_h").device
        else:
            dev = torch.device(device)
        if self._has_i8:
            if getattr(self, "gu_pri_su_i8").device == dev:
                return self
            for tag in ("gu", "dn"):
                for pfx in self.prefixes:
                    for nm in (f"{tag}_{pfx}_su_i8", f"{tag}_{pfx}_sv_i8"):
                        self.register_buffer(nm, getattr(self, nm).to(dev), persistent=False)
                if self.has_shared:
                    for nm in (f"{tag}_shared_su_i8", f"{tag}_shared_sv_i8"):
                        self.register_buffer(nm, getattr(self, nm).to(dev), persistent=False)
            return self

        for tag, rk, rk_s in (("gu", self.r_gu, self.r_gu_shared), ("dn", self.r_dn, self.r_dn_shared)):
            for pfx in self.prefixes:
                ub_name = f"{tag}_{pfx}_ub"
                vb_name = f"{tag}_{pfx}_vb"
                ub = getattr(self, ub_name)
                vb = getattr(self, vb_name)
                su_i8 = unpack_bits_gpu(ub.to(dev), rk, torch.int8).contiguous()
                sv_i8 = unpack_bits_gpu(vb.to(dev), rk, torch.int8).contiguous()
                self.register_buffer(f"{tag}_{pfx}_su_i8", su_i8, persistent=False)
                self.register_buffer(f"{tag}_{pfx}_sv_i8", sv_i8, persistent=False)
                # Keep packed uint8 off GPU (non-buffer CPU attr) so .to(cuda) never copies it back to VRAM
                ub_cpu = ub.cpu().contiguous()
                vb_cpu = vb.cpu().contiguous()
                self._buffers.pop(ub_name, None)
                self._buffers.pop(vb_name, None)
                setattr(self, ub_name, ub_cpu)
                setattr(self, vb_name, vb_cpu)
            if self.has_shared:
                ub_name = f"{tag}_shared_ub"
                vb_name = f"{tag}_shared_vb"
                ub = getattr(self, ub_name)
                vb = getattr(self, vb_name)
                su_i8 = unpack_bits_gpu(ub.to(dev), rk_s, torch.int8).contiguous()
                sv_i8 = unpack_bits_gpu(vb.to(dev), rk_s, torch.int8).contiguous()
                self.register_buffer(f"{tag}_shared_su_i8", su_i8, persistent=False)
                self.register_buffer(f"{tag}_shared_sv_i8", sv_i8, persistent=False)
                ub_cpu = ub.cpu().contiguous()
                vb_cpu = vb.cpu().contiguous()
                self._buffers.pop(ub_name, None)
                self._buffers.pop(vb_name, None)
                setattr(self, ub_name, ub_cpu)
                setattr(self, vb_name, vb_cpu)
        self._has_i8 = True
        self.use_fast_bmm = True
        return self

    materialize_int8 = enable_fast_bmm

    def _apply_one(self, xe: torch.Tensor, le: int, tag: str, rk: int) -> torch.Tensor:
        dt = xe.dtype
        if tag == "dn" and le in self._dn_se_local_map:
            slot = self._dn_se_local_map[le]
            ws = self.dn_se_weights[slot]
            ws = q4k_roundtrip_tensor(ws.float()).to(dt) if self.se_quant == "q4_k" else ws.to(dt)
            y = F.linear(xe, ws)
            if self.dn_bias is not None:
                y = y + self.dn_bias[le].to(dt)
            return y
        y = None
        for pfx in self.prefixes:
            if self._has_i8:
                su = getattr(self, f"{tag}_{pfx}_su_i8")[le].to(device=xe.device, dtype=dt)
                sv = getattr(self, f"{tag}_{pfx}_sv_i8")[le].to(device=xe.device, dtype=dt)
            else:
                ub = getattr(self, f"{tag}_{pfx}_ub")[le].to(xe.device)
                vb = getattr(self, f"{tag}_{pfx}_vb")[le].to(xe.device)
                su = unpack_bits_gpu(ub, rk, dt)
                sv = unpack_bits_gpu(vb, rk, dt)
            h = getattr(self, f"{tag}_{pfx}_h")[le].to(dt)
            g = getattr(self, f"{tag}_{pfx}_g")[le].to(dt)
            l = getattr(self, f"{tag}_{pfx}_l")[le].to(dt)
            z = ((xe * g) @ sv) * l
            yp = (z @ su.t()) * h
            y = yp if y is None else (y + yp)
        if self.has_shared:
            rk_s = self.r_gu_shared if tag == "gu" else self.r_dn_shared
            gids = getattr(self, f"{tag}_shared_group_ids", None)
            if gids is not None:
                c = int(gids[le].item())
                if self._has_i8:
                    su_s = getattr(self, f"{tag}_shared_su_i8")[c].to(device=xe.device, dtype=dt)
                    sv_s = getattr(self, f"{tag}_shared_sv_i8")[c].to(device=xe.device, dtype=dt)
                else:
                    su_s = unpack_bits_gpu(getattr(self, f"{tag}_shared_ub")[c].to(xe.device), rk_s, dt)
                    sv_s = unpack_bits_gpu(getattr(self, f"{tag}_shared_vb")[c].to(xe.device), rk_s, dt)
                h_s = getattr(self, f"{tag}_shared_h")[c].to(dt)
                g_s = getattr(self, f"{tag}_shared_g")[c].to(dt)
                l_s = getattr(self, f"{tag}_shared_l")[c].to(dt)
            else:
                if self._has_i8:
                    su_s = getattr(self, f"{tag}_shared_su_i8").to(device=xe.device, dtype=dt)
                    sv_s = getattr(self, f"{tag}_shared_sv_i8").to(device=xe.device, dtype=dt)
                else:
                    su_s = unpack_bits_gpu(getattr(self, f"{tag}_shared_ub").to(xe.device), rk_s, dt)
                    sv_s = unpack_bits_gpu(getattr(self, f"{tag}_shared_vb").to(xe.device), rk_s, dt)
                h_s = getattr(self, f"{tag}_shared_h").to(dt)
                g_s = getattr(self, f"{tag}_shared_g").to(dt)
                l_s = getattr(self, f"{tag}_shared_l").to(dt)
            a_s = getattr(self, f"{tag}_shared_alpha")[le].to(dt)
            zs = ((xe * g_s) @ sv_s) * l_s
            y = y + ((zs @ su_s.t()) * h_s) * a_s
        if tag == "dn" and self.dn_bias is not None:
            y = y + self.dn_bias[le].to(dt)
        else:
            kb = getattr(self, f"{tag}_kbvq_bias", None)
            if kb is not None:
                y = y + kb[le].to(dt)
        return y

    def _apply_bmm(self, x_pad: torch.Tensor, tag: str, rk: int) -> torch.Tensor:
        dt = x_pad.dtype
        y = None
        for pfx in self.prefixes:
            if self._has_i8:
                su = getattr(self, f"{tag}_{pfx}_su_i8").to(device=x_pad.device, dtype=dt)
                sv = getattr(self, f"{tag}_{pfx}_sv_i8").to(device=x_pad.device, dtype=dt)
            else:
                su = unpack_bits_gpu(getattr(self, f"{tag}_{pfx}_ub").to(x_pad.device), rk, dt)
                sv = unpack_bits_gpu(getattr(self, f"{tag}_{pfx}_vb").to(x_pad.device), rk, dt)
            h = getattr(self, f"{tag}_{pfx}_h").to(dt)
            g = getattr(self, f"{tag}_{pfx}_g").to(dt)
            l = getattr(self, f"{tag}_{pfx}_l").to(dt)
            z = torch.bmm(x_pad * g.unsqueeze(1), sv) * l.unsqueeze(1)
            yp = torch.bmm(z, su.transpose(1, 2)) * h.unsqueeze(1)
            y = yp if y is None else (y + yp)
        if self.has_shared:
            rk_s = self.r_gu_shared if tag == "gu" else self.r_dn_shared
            if self._has_i8:
                su_s = getattr(self, f"{tag}_shared_su_i8").to(device=x_pad.device, dtype=dt)
                sv_s = getattr(self, f"{tag}_shared_sv_i8").to(device=x_pad.device, dtype=dt)
            else:
                su_s = unpack_bits_gpu(getattr(self, f"{tag}_shared_ub").to(x_pad.device), rk_s, dt)
                sv_s = unpack_bits_gpu(getattr(self, f"{tag}_shared_vb").to(x_pad.device), rk_s, dt)
            h_s = getattr(self, f"{tag}_shared_h").to(dt)
            g_s = getattr(self, f"{tag}_shared_g").to(dt)
            l_s = getattr(self, f"{tag}_shared_l").to(dt)
            a_s = getattr(self, f"{tag}_shared_alpha").to(dt)
            gids = getattr(self, f"{tag}_shared_group_ids", None)
            if gids is not None and su_s.ndim == 3:
                gids_l = gids.long()
                g_e = g_s.index_select(0, gids_l)
                sv_e = sv_s.index_select(0, gids_l)
                l_e = l_s.index_select(0, gids_l)
                su_e = su_s.index_select(0, gids_l)
                h_e = h_s.index_select(0, gids_l)
                zs = torch.bmm(x_pad * g_e.unsqueeze(1), sv_e) * l_e.unsqueeze(1)
                ys = (torch.bmm(zs, su_e.transpose(1, 2)) * h_e.unsqueeze(1)) * a_s.view(-1, 1, 1)
            else:
                x_2d = x_pad.reshape(-1, x_pad.shape[-1])
                zs = ((x_2d * g_s) @ sv_s) * l_s
                ys = ((zs @ su_s.t()) * h_s).reshape(x_pad.shape[0], x_pad.shape[1], -1) * a_s.view(-1, 1, 1)
            y = y + ys
        if tag == "dn" and self.dn_se_local_ids is not None:
            se_x = x_pad.index_select(0, self.dn_se_local_ids)
            w_se = q4k_roundtrip_tensor(self.dn_se_weights.float()).to(dt) if self.se_quant == "q4_k" else self.dn_se_weights.to(dt)
            se_y = torch.bmm(se_x, w_se.transpose(1, 2))
            y = y.clone()
            y.index_copy_(0, self.dn_se_local_ids, se_y)
        if tag == "dn" and self.dn_bias is not None:
            y = y + self.dn_bias.to(dt).unsqueeze(1)
        else:
            kb = getattr(self, f"{tag}_kbvq_bias", None)
            if kb is not None:
                y = y + kb.to(dt).unsqueeze(1)
        return y

    def forward_local(
        self,
        x_flat: torch.Tensor,
        idx_flat: torch.Tensor,
        w_flat: torch.Tensor,
        eval_packed: bool = True,
    ) -> torch.Tensor:
        del eval_packed
        if self.use_fast_bmm and x_flat.is_cuda and not self._has_i8:
            self.enable_fast_bmm(x_flat.device)
        out = torch.zeros_like(x_flat)
        mask = (idx_flat >= self.e0) & (idx_flat < self.e1)
        if mask.any():
            tok_ids, slot_ids = torch.nonzero(mask, as_tuple=True)
            le = idx_flat[tok_ids, slot_ids] - self.e0
            wt = w_flat[tok_ids, slot_ids].to(x_flat.dtype)
            order = torch.argsort(le)
            le, tok_ids, wt = le[order], tok_ids[order], wt[order]
            counts_t = torch.bincount(le, minlength=self.n_local)
            xs = x_flat.index_select(0, tok_ids)
            max_c = int(counts_t.max().item()) if le.numel() > 0 else 0
            use_bmm_now = (
                self.use_fast_bmm
                and max_c > 0
                and (self.n_local * max_c <= max(4 * int(le.numel()), 4096))
            )
            if use_bmm_now:
                starts = torch.cumsum(counts_t, 0) - counts_t
                pos = torch.arange(le.numel(), device=x_flat.device) - starts[le]
                x_pad = torch.zeros((self.n_local, max_c, x_flat.shape[-1]), dtype=x_flat.dtype, device=x_flat.device)
                x_pad[le, pos] = xs
                gu = self._apply_bmm(x_pad, "gu", self.r_gu)
                act = _swiglu(gu, self.swiglu_limit)
                ye_pad = self._apply_bmm(act, "dn", self.r_dn)
                ye = ye_pad[le, pos] * wt.unsqueeze(-1)
                out.index_add_(0, tok_ids, ye.to(out.dtype))
            else:
                counts = counts_t.tolist()
                off = 0
                for e_idx, cnt in enumerate(counts):
                    if cnt == 0:
                        continue
                    xe = xs[off: off + cnt]
                    gu = self._apply_one(xe, e_idx, "gu", self.r_gu)
                    act = _swiglu(gu, self.swiglu_limit)
                    ye = self._apply_one(act, e_idx, "dn", self.r_dn) * wt[off: off + cnt].unsqueeze(-1)
                    out.index_add_(0, tok_ids[off: off + cnt], ye.to(out.dtype))
                    off += cnt
        return out

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x_flat = hidden_states.reshape(-1, orig_shape[-1])
        idx_flat = top_k_index.reshape(-1, top_k_index.shape[-1])
        w_flat = top_k_weights.reshape(-1, top_k_weights.shape[-1])
        return ep_all_reduce_sum(self.forward_local(x_flat, idx_flat, w_flat)).reshape(orig_shape)

    @torch.no_grad()
    def pack_local_cpu(self) -> dict[str, dict[str, np.ndarray]]:
        packed = {}
        for tag, sname in (("gu", "gate_up"), ("dn", "down")):
            d = {}
            for pfx in self.prefixes:
                d[f"{pfx}.u_bits"] = getattr(self, f"{tag}_{pfx}_ub").cpu().numpy()
                d[f"{pfx}.v_bits"] = getattr(self, f"{tag}_{pfx}_vb").cpu().numpy()
                for lf in ("h", "g", "l"):
                    d[f"{pfx}.{lf}"] = getattr(self, f"{tag}_{pfx}_{lf}").detach().float().cpu().numpy().astype(np.float16)
            if self.has_shared:
                d["shared.u_bits"] = getattr(self, f"{tag}_shared_ub").cpu().numpy()
                d["shared.v_bits"] = getattr(self, f"{tag}_shared_vb").cpu().numpy()
                for lf in ("h", "g", "l"):
                    d[f"shared.{lf}"] = getattr(self, f"{tag}_shared_{lf}").detach().float().cpu().numpy().astype(np.float16)
                d["shared.alpha"] = getattr(self, f"{tag}_shared_alpha").detach().float().cpu().numpy().astype(np.float32)
                if hasattr(self, f"{tag}_shared_group_ids"):
                    d["shared.group_ids"] = getattr(self, f"{tag}_shared_group_ids").detach().cpu().numpy().astype(np.int32)
            kb = getattr(self, f"{tag}_kbvq_bias", None)
            if kb is not None:
                d["lb.bias"] = kb.detach().float().cpu().numpy().astype(np.float32)
            packed[sname] = d
        return packed


class EPShardedDenseExperts(nn.Module):
    """EP-sharded dense BF16/FP32 teacher experts holding `[e0, e1)` on this rank."""

    def __init__(self, gu_local: torch.Tensor, dn_local: torch.Tensor, e0: int, e1: int, swiglu_limit: float | None = None):
        super().__init__()
        self.register_buffer("gu", gu_local, persistent=False)
        self.register_buffer("dn", dn_local, persistent=False)
        self.e0, self.e1 = int(e0), int(e1)
        self.n_local = self.e1 - self.e0
        self.swiglu_limit = _normalize_swiglu_limit(swiglu_limit)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x_flat = hidden_states.reshape(-1, orig_shape[-1])
        idx_flat = top_k_index.reshape(-1, top_k_index.shape[-1])
        w_flat = top_k_weights.reshape(-1, top_k_weights.shape[-1])
        out = torch.zeros_like(x_flat)
        mask = (idx_flat >= self.e0) & (idx_flat < self.e1)
        if mask.any():
            tok_ids, slot_ids = torch.nonzero(mask, as_tuple=True)
            le = idx_flat[tok_ids, slot_ids] - self.e0
            wt = w_flat[tok_ids, slot_ids].to(x_flat.dtype)
            order = torch.argsort(le)
            le, tok_ids, wt = le[order], tok_ids[order], wt[order]
            counts_t = torch.bincount(le, minlength=self.n_local)
            xs = x_flat.index_select(0, tok_ids)
            max_c = int(counts_t.max().item()) if le.numel() > 0 else 0
            if max_c > 0 and (self.n_local * max_c <= max(4 * int(le.numel()), 4096)):
                starts = torch.cumsum(counts_t, 0) - counts_t
                pos = torch.arange(le.numel(), device=x_flat.device) - starts[le]
                x_pad = torch.zeros((self.n_local, max_c, x_flat.shape[-1]), dtype=x_flat.dtype, device=x_flat.device)
                x_pad[le, pos] = xs
                gu = torch.bmm(x_pad, self.gu.to(x_flat.dtype).transpose(1, 2))
                act = _swiglu(gu, self.swiglu_limit)
                ye_pad = torch.bmm(act, self.dn.to(x_flat.dtype).transpose(1, 2))
                ye = ye_pad[le, pos] * wt.unsqueeze(-1)
                out.index_add_(0, tok_ids, ye.to(out.dtype))
            else:
                counts = counts_t.tolist()
                off = 0
                for e_idx, cnt in enumerate(counts):
                    if cnt == 0:
                        continue
                    xe = xs[off: off + cnt]
                    gu = F.linear(xe, self.gu[e_idx].to(xe.dtype))
                    act = _swiglu(gu, self.swiglu_limit)
                    ye = F.linear(act, self.dn[e_idx].to(xe.dtype)) * wt[off: off + cnt].unsqueeze(-1)
                    out.index_add_(0, tok_ids[off: off + cnt], ye.to(out.dtype))
                    off += cnt
        return ep_all_reduce_sum(out).reshape(orig_shape)


class EPShardedFP8Experts(nn.Module):
    """HBM-resident FP8 EP-sharded teacher experts (zero 600 GB BF16 disk expansion)."""

    def __init__(
        self,
        gu_fp8: torch.Tensor,
        gu_sc: torch.Tensor,
        dn_fp8: torch.Tensor,
        dn_sc: torch.Tensor,
        e0: int,
        e1: int,
        swiglu_limit: float | None = None,
    ):
        super().__init__()
        self.register_buffer("gu_fp8", gu_fp8, persistent=False)
        self.register_buffer("gu_sc", gu_sc, persistent=False)
        self.register_buffer("dn_fp8", dn_fp8, persistent=False)
        self.register_buffer("dn_sc", dn_sc, persistent=False)
        self.e0, self.e1 = int(e0), int(e1)
        self.n_local = self.e1 - self.e0
        self.swiglu_limit = _normalize_swiglu_limit(swiglu_limit)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x_flat = hidden_states.reshape(-1, orig_shape[-1])
        idx_flat = top_k_index.reshape(-1, top_k_index.shape[-1])
        w_flat = top_k_weights.reshape(-1, top_k_weights.shape[-1])
        out = torch.zeros_like(x_flat)
        mask = (idx_flat >= self.e0) & (idx_flat < self.e1)
        if mask.any():
            tok_ids, slot_ids = torch.nonzero(mask, as_tuple=True)
            le = idx_flat[tok_ids, slot_ids] - self.e0
            wt = w_flat[tok_ids, slot_ids].to(x_flat.dtype)
            order = torch.argsort(le)
            le, tok_ids, wt = le[order], tok_ids[order], wt[order]
            counts = torch.bincount(le, minlength=self.n_local).tolist()
            xs = x_flat.index_select(0, tok_ids)
            off = 0
            dt = x_flat.dtype
            for e_idx, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                xe = xs[off: off + cnt]
                w_gu = f8.dequant_fp8(self.gu_fp8[e_idx], self.gu_sc[e_idx]).to(dt)
                gu = F.linear(xe, w_gu)
                act = _swiglu(gu, self.swiglu_limit)
                w_dn = f8.dequant_fp8(self.dn_fp8[e_idx], self.dn_sc[e_idx]).to(dt)
                ye = F.linear(act, w_dn) * wt[off: off + cnt].unsqueeze(-1)
                out.index_add_(0, tok_ids[off: off + cnt], ye.to(out.dtype))
                off += cnt
        return ep_all_reduce_sum(out).reshape(orig_shape)


# ------------------------------------------------------------------------------------------------
# Tequila 1.58-bit (TQ1_58) + Super-Expert + SpQR Sparse CSR + KBVQ Bias Helpers & Module
# ------------------------------------------------------------------------------------------------

def parse_layer_spec(spec) -> set[int]:
    """Parse layer spec from range/list string (`'5-39'`, `'0,1,38,39'`, `'0-4,10-39'`) or iterable of ints."""
    if spec is None:
        return set()
    if isinstance(spec, (list, tuple, set)):
        return {int(x) for x in spec}
    s = str(spec).strip()
    if not s:
        return set()
    out: set[int] = set()
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.update(range(int(lo.strip()), int(hi.strip()) + 1))
        else:
            out.add(int(part))
    return out


_TRIT5_LUT_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def unpack_5trits_rows_gpu(packed: torch.Tensor, d_in: int, dtype: torch.dtype) -> torch.Tensor:
    """Fast single-lookup GPU/CPU 5-trit/byte row unpack `[..., ceil(d_in/5)] -> {-1, 0, +1} [..., d_in]`."""
    key = (packed.device, dtype)
    lut = _TRIT5_LUT_CACHE.get(key)
    if lut is None:
        vals = torch.arange(256, device=packed.device, dtype=torch.int32)
        v = vals.clamp(max=242)
        cols = []
        for _ in range(5):
            cols.append((v % 3) - 1)
            v = torch.div(v, 3, rounding_mode="floor")
        lut = torch.stack(cols, dim=-1).to(dtype).contiguous()
        _TRIT5_LUT_CACHE[key] = lut
    u8 = packed.view(torch.uint8) if packed.dtype == torch.int8 else packed.to(torch.uint8)
    out = lut[u8.to(torch.int64)].reshape(*packed.shape[:-1], -1)
    return out[..., :d_in] if out.shape[-1] != d_in else out


@torch.no_grad()
def extract_spqr_csr(
    w_f32: torch.Tensor,
    spqr_ratio: float,
    *,
    exclude_local_experts: tuple[int, ...] | list[int] = (),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract top-`spqr_ratio` weight outliers BEFORE AbsMean/ALS so single outliers never squash row scales.

    Args:
      w_f32: `[n_local, d_out, d_in]` FP32 weight stack.
      spqr_ratio: fraction of entries to extract (e.g. `0.0005` = 0.05%, `0.001` = 0.1%).
      exclude_local_experts: local expert indices (e.g. Super Experts) zeroed out before selection so
        100% of sparse budget is spent on quantized experts.

    Returns:
      `(w_clean [n_local, d_out, d_in] FP32, row_ptr [n_local*d_out+1] int32,
        col_idx [nnz] int32, val [nnz] float32)` where `w_clean + W_sparse == w_f32` on quantized experts.
    """
    n_local, d_out, d_in = int(w_f32.shape[0]), int(w_f32.shape[1]), int(w_f32.shape[2])
    total_rows = n_local * d_out
    if spqr_ratio <= 0.0 or total_rows == 0 or d_in == 0:
        return (
            w_f32.clone(),
            torch.zeros((total_rows + 1,), dtype=torch.int32),
            torch.zeros((0,), dtype=torch.int32),
            torch.zeros((0,), dtype=torch.float32),
        )

    w_np = w_f32.detach().float().cpu().numpy()
    sel_np = w_np.copy()
    for le in exclude_local_experts:
        if 0 <= int(le) < n_local:
            sel_np[int(le)] = 0.0

    flat = sel_np.reshape(total_rows, d_in)
    abs_flat = np.abs(flat)
    nnz_target = max(1, int(round(flat.size * float(spqr_ratio))))
    abs_1d = abs_flat.ravel()
    if nnz_target >= abs_1d.size:
        thresh = 0.0
    else:
        kth = abs_1d.size - nnz_target
        thresh = float(np.partition(abs_1d, kth)[kth])

    mask = abs_flat >= max(thresh, 1e-12)
    rows_idx, cols_idx = np.nonzero(mask)
    if rows_idx.size > nnz_target:
        vals_mag = abs_flat[rows_idx, cols_idx]
        keep = np.argpartition(vals_mag, vals_mag.size - nnz_target)[-nnz_target:]
        keep.sort()
        rows_idx = rows_idx[keep]
        cols_idx = cols_idx[keep]

    counts = np.bincount(rows_idx, minlength=total_rows)
    row_ptr = np.empty((total_rows + 1,), dtype=np.int32)
    row_ptr[0] = 0
    np.cumsum(counts, out=row_ptr[1:])
    col_idx = cols_idx.astype(np.int32)
    vals = flat[rows_idx, cols_idx].astype(np.float32)

    w_clean_np = w_np.copy()
    w_clean_flat = w_clean_np.reshape(total_rows, d_in)
    w_clean_flat[rows_idx, cols_idx] = 0.0

    return (
        torch.from_numpy(w_clean_np).to(device=w_f32.device, dtype=torch.float32),
        torch.from_numpy(np.ascontiguousarray(row_ptr)),
        torch.from_numpy(np.ascontiguousarray(col_idx)),
        torch.from_numpy(np.ascontiguousarray(vals)),
    )


def slice_csr_ep(
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    val: np.ndarray,
    e0: int,
    e1: int,
    d_out: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice a global `[E * d_out + 1]` CSR stack to local EP experts `[e0, e1)`."""
    r0 = int(e0) * int(d_out)
    r1 = int(e1) * int(d_out)
    p0 = int(row_ptr[r0])
    p1 = int(row_ptr[r1])
    rp_loc = np.ascontiguousarray(row_ptr[r0: r1 + 1] - p0, dtype=np.int32)
    ci_loc = np.ascontiguousarray(col_idx[p0:p1], dtype=np.int32)
    vl_loc = np.ascontiguousarray(val[p0:p1], dtype=np.float32)
    return rp_loc, ci_loc, vl_loc


def concat_csr_ep(
    rp_list: list[np.ndarray],
    ci_list: list[np.ndarray],
    vl_list: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate per-EP-rank CSR stacks into one global `[E * d_out + 1]` CSR stack."""
    rp_parts = [np.zeros((1,), dtype=np.int32)]
    offset = 0
    for rp in rp_list:
        rp_arr = np.asarray(rp, dtype=np.int32)
        rp_parts.append(rp_arr[1:] + offset)
        offset += int(rp_arr[-1])
    row_ptr = np.ascontiguousarray(np.concatenate(rp_parts, axis=0), dtype=np.int32)
    col_idx = np.ascontiguousarray(
        np.concatenate([np.asarray(c, dtype=np.int32) for c in ci_list], axis=0),
        dtype=np.int32,
    )
    val = np.ascontiguousarray(
        np.concatenate([np.asarray(v, dtype=np.float16) for v in vl_list], axis=0),
        dtype=np.float16,
    )
    return row_ptr, col_idx, val


@torch.no_grad()
def subtract_spqr_csr(
    w_dense: torch.Tensor,
    row_ptr: torch.Tensor | np.ndarray,
    col_idx: torch.Tensor | np.ndarray,
    val: torch.Tensor | np.ndarray,
) -> torch.Tensor:
    """Subtract a local SpQR CSR residual `(row_ptr, col_idx, val)` from dense `[n_local, d_out, d_in]` weights.

    Used during Stage-2 latent promotion so SpQR outliers stored in `lb.sparse_*` are NEVER double-counted
    when promoting a TQ1_58 layer to live trainable `w_lat` latents.
    """
    out = w_dense.clone()
    ci = torch.as_tensor(col_idx, dtype=torch.int64, device=out.device).reshape(-1)
    if ci.numel() == 0:
        return out
    rp = torch.as_tensor(row_ptr, dtype=torch.int64, device=out.device).reshape(-1)
    vl = torch.as_tensor(val, dtype=torch.float32, device=out.device).reshape(-1)
    n_local, d_out = int(out.shape[0]), int(out.shape[1])
    counts = rp[1:] - rp[:-1]
    flat_row = torch.repeat_interleave(torch.arange(n_local * d_out, dtype=torch.int64, device=out.device), counts)
    exp_idx = torch.div(flat_row, d_out, rounding_mode="floor")
    row_idx = flat_row % d_out
    out_f = out.float()
    out_f.index_put_((exp_idx, row_idx, ci), -vl, accumulate=True)
    return out_f.to(out.dtype)


@torch.no_grad()
def tq158_absmean_als_init(
    w_f32: torch.Tensor,
    *,
    als_iters: int = 2,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Initialize TQ1_58 ternary trits `{-1, 0, +1}` and per-row scales via AbsMean + ALS refinement.

    Uses strict `>` threshold (`|w| > 0.5 * alpha`) matching `llama-tequila.h`.
    Returns `(trits_int8 [..., d_out, d_in], scales_f32 [..., d_out])`.
    """
    wf = w_f32.detach().float()
    alpha = wf.abs().mean(dim=-1, keepdim=True).clamp_min(float(eps))
    delta = 0.5 * alpha
    trits = (wf > delta).float() - ((-wf) > delta).float()
    for _ in range(max(0, int(als_iters))):
        num = (wf * trits).sum(dim=-1, keepdim=True)
        den = (trits * trits).sum(dim=-1, keepdim=True)
        alpha = torch.where(den > 0.0, (num / den.clamp_min(1.0)).clamp_min(float(eps)), alpha)
        delta = 0.5 * alpha
        trits = (wf > delta).float() - ((-wf) > delta).float()
    return trits.to(torch.int8), alpha.squeeze(-1).contiguous()


class EPShardedTQ158Experts(nn.Module):
    """Differentiable EP-sharded Tequila 1.58-bit (`TQ1_58`) + Super-Expert + SpQR CSR + KBVQ Bias MoE module.

    100% exportable to Llama's `GGML_OP_TEQUILA_MUL_MAT_ID` + `GGML_OP_SPARSE_CSR_MUL_MAT_ID` +
    `lb.bias` + `se_ids`/`se_weights` with ZERO reactivation drop (`bias_mode=True` by default):
      - Live QAT (Tier 2B / Stage 1, `live_latents=True`):
          * Learnable BF16/FP32 latent weights `gu_w_lat`, `dn_w_lat`
          * Learnable FP32 per-row scales `gu_scales`, `dn_scales` (AbsMean + ALS init)
          * Tequila deadzone reactivation dynamic bias `b_dead = lambda * sum_j (W_lat * M_dead)`
            with STE gradient through both ternary weights and deadzone reactivation
      - Fast Scale+Bias Tuning (Tier 2A, `live_latents=False`):
          * Frozen 5-trit/byte packed `gu_tq_packed`, `dn_tq_packed` (1.60 bpw exact)
          * Learnable FP32 per-row scales + optional KBVQ bias + optional SpQR `sparse_val`
      - Optional intra-layer Super-Expert mixed-precision bypass (`se_ids` + `se_weights`)
      - Optional SpQR / Super-Weights sparse CSR outlier residual (`sparse_row_ptr`, `sparse_col_idx`, `sparse_val`)
      - Optional learnable/calibrated KBVQ channel-wise affine bias (`*.lb.bias`)
    """

    quant_format: str = "tq158"

    def __init__(
        self,
        gu_init: dict[str, torch.Tensor | np.ndarray],
        dn_init: dict[str, torch.Tensor | np.ndarray],
        e0: int,
        e1: int,
        *,
        d_in: int,
        d_gu_out: int,
        d_dn_out: int,
        d_mid: int,
        swiglu_limit: float | None = None,
        tequila_lambda: float = 1e-3,
        bias_mode: bool = True,
        live_latents: bool = True,
        latent_dtype: torch.dtype = torch.bfloat16,
        train_scales: bool = True,
        train_bias: bool = False,
        train_sparse: bool = False,
        train_se: bool = False,
        use_ste: bool = True,
        ste_in_deadzone: bool = False,
        eps: float = 1e-6,
        fast_bmm: bool = True,
        se_quant: str = "fp16",
        bitcos_pack: bool = False,
    ):
        super().__init__()
        if se_quant not in SE_QUANT_CHOICES:
            raise ValueError(f"se_quant must be one of {SE_QUANT_CHOICES}, got {se_quant!r}")
        self.e0 = int(e0)
        self.e1 = int(e1)
        self.n_local = self.e1 - self.e0
        self.d_in = int(d_in)
        self.d_gu_out = int(d_gu_out)
        self.d_dn_out = int(d_dn_out)
        self.d_mid = int(d_mid)
        self.swiglu_limit = _normalize_swiglu_limit(swiglu_limit)
        self.tequila_lambda = float(tequila_lambda)
        self.bias_mode = bool(bias_mode)
        self.live_latents = bool(live_latents)
        self.latent_dtype = latent_dtype
        self.use_ste = bool(use_ste)
        self.ste_in_deadzone = bool(ste_in_deadzone)
        self.eps = float(eps)
        self.use_fast_bmm = bool(fast_bmm)
        self.se_quant = str(se_quant)
        self.bitcos_pack_export = bool(bitcos_pack)

        self.prefixes = ("tq158",)
        self.r_gu = 0
        self.r_dn = 0
        self.has_shared = False
        self.r_gu_shared = 0
        self.r_dn_shared = 0
        self.hadamard_block = 0
        self.smooth_k: float = Q.SMOOTHSIGN_K
        self.noise_scale: float = 0.0
        self.trust_radius: float = 0.0

        self.has_se = False
        self.has_spqr = False
        self.has_kbvq_bias = False

        for tag, init_d, d_out, d_k in (
            ("gu", gu_init, self.d_gu_out, self.d_in),
            ("dn", dn_init, self.d_dn_out, self.d_mid),
        ):
            if self.live_latents:
                w_lat = torch.as_tensor(init_d["w_lat"], dtype=latent_dtype).contiguous()
                setattr(self, f"{tag}_w_lat", nn.Parameter(w_lat))
                if init_d.get("tq_bias_base") is not None:
                    self.register_buffer(
                        f"{tag}_tq_bias_base",
                        torch.as_tensor(init_d["tq_bias_base"], dtype=torch.float32).contiguous(),
                        persistent=True,
                    )
                else:
                    self.register_buffer(f"{tag}_tq_bias_base", None, persistent=False)
            else:
                pk = torch.as_tensor(init_d["tq_packed"]).contiguous()
                if pk.dtype == torch.int8:
                    pk = pk.view(torch.uint8)
                else:
                    pk = pk.to(torch.uint8)
                self.register_buffer(f"{tag}_tq_packed", pk, persistent=True)
                if init_d.get("tq_bias") is not None:
                    self.register_buffer(
                        f"{tag}_tq_bias",
                        torch.as_tensor(init_d["tq_bias"], dtype=torch.float32).contiguous(),
                        persistent=True,
                    )
                else:
                    self.register_buffer(f"{tag}_tq_bias", None, persistent=False)

            sc = torch.as_tensor(init_d["scales"], dtype=torch.float32).contiguous()
            if train_scales:
                setattr(self, f"{tag}_scales", nn.Parameter(sc))
            else:
                self.register_buffer(f"{tag}_scales", sc, persistent=True)

            kb_raw = init_d.get("kbvq_bias")
            if kb_raw is not None or train_bias:
                self.has_kbvq_bias = True
                kb_t = (
                    torch.as_tensor(kb_raw, dtype=torch.float32).contiguous()
                    if kb_raw is not None
                    else torch.zeros((self.n_local, d_out), dtype=torch.float32)
                )
                if train_bias:
                    setattr(self, f"{tag}_kbvq_bias", nn.Parameter(kb_t))
                else:
                    self.register_buffer(f"{tag}_kbvq_bias", kb_t, persistent=True)
            else:
                self.register_buffer(f"{tag}_kbvq_bias", None, persistent=False)

            se_ids_raw = init_d.get("se_ids")
            se_w_raw = init_d.get("se_weights")
            if se_ids_raw is not None and se_w_raw is not None:
                self.has_se = True
                se_ids_t = torch.as_tensor(se_ids_raw, dtype=torch.int32).reshape(-1).contiguous()
                se_w_t = torch.as_tensor(se_w_raw, dtype=latent_dtype if train_se else torch.float16).contiguous()
                self.register_buffer(f"{tag}_se_ids", se_ids_t, persistent=True)
                if train_se:
                    setattr(self, f"{tag}_se_weights", nn.Parameter(se_w_t))
                else:
                    self.register_buffer(f"{tag}_se_weights", se_w_t, persistent=True)
                slot_map = torch.full((self.n_local,), -1, dtype=torch.int64)
                for slot_i, gid in enumerate(se_ids_t.tolist()):
                    if self.e0 <= gid < self.e1:
                        slot_map[gid - self.e0] = slot_i
                self.register_buffer(f"{tag}_se_slot_map", slot_map, persistent=False)
            else:
                self.register_buffer(f"{tag}_se_ids", None, persistent=False)
                self.register_buffer(f"{tag}_se_weights", None, persistent=False)
                self.register_buffer(f"{tag}_se_slot_map", None, persistent=False)

            rp_raw = init_d.get("sparse_row_ptr")
            ci_raw = init_d.get("sparse_col_idx")
            vl_raw = init_d.get("sparse_val")
            if rp_raw is not None and ci_raw is not None and vl_raw is not None:
                self.has_spqr = True
                rp_t = torch.as_tensor(rp_raw, dtype=torch.int32).contiguous()
                ci_t = torch.as_tensor(ci_raw, dtype=torch.int32).contiguous()
                vl_t = torch.as_tensor(vl_raw, dtype=torch.float32).contiguous()
                self.register_buffer(f"{tag}_sparse_row_ptr", rp_t, persistent=True)
                self.register_buffer(f"{tag}_sparse_col_idx", ci_t, persistent=True)
                if train_sparse and vl_t.numel() > 0:
                    setattr(self, f"{tag}_sparse_val", nn.Parameter(vl_t))
                else:
                    self.register_buffer(f"{tag}_sparse_val", vl_t, persistent=True)
                counts = (rp_t[1:] - rp_t[:-1]).to(torch.int64)
                if int(ci_t.numel()) > 0:
                    flat_row = torch.repeat_interleave(
                        torch.arange(self.n_local * d_out, dtype=torch.int64), counts
                    )
                    exp_idx = torch.div(flat_row, d_out, rounding_mode="floor")
                    row_idx = flat_row % d_out
                else:
                    exp_idx = torch.zeros((0,), dtype=torch.int64)
                    row_idx = torch.zeros((0,), dtype=torch.int64)
                self.register_buffer(f"{tag}_sparse_exp_idx", exp_idx, persistent=False)
                self.register_buffer(f"{tag}_sparse_row_idx", row_idx, persistent=False)
                setattr(self, f"_{tag}_spqr_subtracted", bool(init_d.get("spqr_subtracted", True)))
            else:
                self.register_buffer(f"{tag}_sparse_row_ptr", None, persistent=False)
                self.register_buffer(f"{tag}_sparse_col_idx", None, persistent=False)
                self.register_buffer(f"{tag}_sparse_val", None, persistent=False)
                self.register_buffer(f"{tag}_sparse_exp_idx", None, persistent=False)
                self.register_buffer(f"{tag}_sparse_row_idx", None, persistent=False)
                setattr(self, f"_{tag}_spqr_subtracted", False)

    @classmethod
    @torch.no_grad()
    def from_dense(
        cls,
        gu_dense: torch.Tensor,
        dn_dense: torch.Tensor,
        e0: int,
        e1: int,
        *,
        se_ids: list[int] | tuple[int, ...] | np.ndarray | torch.Tensor | None = None,
        spqr_ratio: float = 0.0,
        als_iters: int = 2,
        tequila_lambda: float = 1e-3,
        bias_mode: bool = True,
        live_latents: bool = True,
        kbvq_bias: bool = False,
        train_scales: bool = True,
        train_sparse: bool = False,
        train_se: bool = False,
        swiglu_limit: float | None = None,
        latent_dtype: torch.dtype = torch.bfloat16,
        eps: float = 1e-6,
        se_quant: str = "fp16",
        bitcos_pack: bool = False,
    ) -> "EPShardedTQ158Experts":
        """Build `EPShardedTQ158Experts` directly from dense `[n_local, d_out, d_in]` teacher weights.

        Extracts Super Experts (`se_ids`) and SpQR CSR outliers (`spqr_ratio`) BEFORE AbsMean + ALS
        so extreme outlier weights never squash TQ1_58 row scales.
        """
        n_local, d_gu_out, d_in = int(gu_dense.shape[0]), int(gu_dense.shape[1]), int(gu_dense.shape[2])
        d_dn_out, d_mid = int(dn_dense.shape[1]), int(dn_dense.shape[2])
        assert n_local == (e1 - e0), f"gu_dense experts {n_local} != e1-e0 ({e1 - e0})"

        global_se: list[int] = []
        if se_ids is not None:
            se_arr = se_ids.detach().cpu().tolist() if isinstance(se_ids, torch.Tensor) else list(se_ids)
            global_se = sorted({int(x) for x in se_arr})
        has_se_global = len(global_se) > 0
        local_se_global = [gid for gid in global_se if e0 <= gid < e1]
        local_se_offsets = [gid - e0 for gid in local_se_global]

        def _build_one(w_raw: torch.Tensor) -> dict[str, torch.Tensor | np.ndarray]:
            wf = w_raw.detach().float()
            d_o, d_k = int(wf.shape[1]), int(wf.shape[2])
            d_out_dict: dict[str, torch.Tensor | np.ndarray] = {}
            if has_se_global:
                d_out_dict["se_ids"] = torch.tensor(local_se_global, dtype=torch.int32)
                if local_se_offsets:
                    d_out_dict["se_weights"] = wf[local_se_offsets].to(torch.float16).contiguous()
                else:
                    d_out_dict["se_weights"] = torch.empty((0, d_o, d_k), dtype=torch.float16)

            if spqr_ratio > 0.0:
                w_clean, rp, ci, vl = extract_spqr_csr(wf, spqr_ratio, exclude_local_experts=local_se_offsets)
                d_out_dict["sparse_row_ptr"] = rp
                d_out_dict["sparse_col_idx"] = ci
                d_out_dict["sparse_val"] = vl
            else:
                w_clean = wf

            trits_i8, scales_f32 = tq158_absmean_als_init(w_clean, als_iters=als_iters, eps=eps)
            d_out_dict["scales"] = scales_f32
            if live_latents:
                d_out_dict["w_lat"] = w_clean.to(latent_dtype).contiguous()
            else:
                packed_u8 = tpq.pack_5trits_rows(trits_i8)
                d_out_dict["tq_packed"] = torch.from_numpy(packed_u8)
                if bias_mode and tequila_lambda != 0.0:
                    m_dead = (trits_i8 == 0).float()
                    b_dead = float(tequila_lambda) * (w_clean * m_dead).sum(dim=-1)
                    if local_se_offsets:
                        b_dead[local_se_offsets] = 0.0
                    d_out_dict["tq_bias"] = b_dead.contiguous()
            if kbvq_bias:
                d_out_dict["kbvq_bias"] = torch.zeros((n_local, d_o), dtype=torch.float32)
            return d_out_dict

        gu_init = _build_one(gu_dense)
        dn_init = _build_one(dn_dense)
        return cls(
            gu_init, dn_init, e0, e1,
            d_in=d_in, d_gu_out=d_gu_out, d_dn_out=d_dn_out, d_mid=d_mid,
            swiglu_limit=swiglu_limit, tequila_lambda=tequila_lambda,
            bias_mode=bias_mode, live_latents=live_latents,
            latent_dtype=latent_dtype, train_scales=train_scales,
            train_bias=kbvq_bias, train_sparse=train_sparse, train_se=train_se,
            eps=eps, se_quant=se_quant, bitcos_pack=bitcos_pack,
        )

    @classmethod
    def from_packed(
        cls,
        layer_pack: dict[str, dict[str, np.ndarray]],
        e0: int,
        e1: int,
        *,
        d_in: int,
        d_gu_out: int,
        d_dn_out: int,
        d_mid: int,
        live_latents: bool = False,
        latents_init: dict[str, dict[str, torch.Tensor]] | None = None,
        tequila_lambda: float = 1e-3,
        bias_mode: bool = True,
        train_scales: bool = False,
        train_bias: bool = False,
        train_sparse: bool = False,
        train_se: bool = False,
        swiglu_limit: float | None = None,
        latent_dtype: torch.dtype = torch.bfloat16,
        eps: float = 1e-6,
        se_quant: str = "fp16",
        bitcos_pack: bool = False,
        subtract_spqr: bool | None = None,
    ) -> "EPShardedTQ158Experts":
        """Build `EPShardedTQ158Experts` from a packed safetensors layer dict (global tensors sliced to `[e0:e1]`).

        When promoting to `live_latents=True`:
          - Preserves `tq_bias_base` (from `latents_init` or `tq158.bias`) and `lb.bias` (`kbvq_bias`).
          - Subtracts any attached SpQR CSR `sparse_val` from `w_lat` whenever `subtract_spqr=True` or
            when un-subtracted outliers are detected in `w_lat` (`subtract_spqr=None`), preventing SpQR
            double-counting across Stage-1 -> Stage-2 promotion.
        """
        def _slice_one(sname: str, d_out: int, d_k: int) -> dict[str, torch.Tensor | np.ndarray]:
            src = layer_pack[sname]
            d: dict[str, torch.Tensor | np.ndarray] = {}
            pk_loc = np.ascontiguousarray(src["tq158.packed"][e0:e1])
            sc_loc = np.ascontiguousarray(src["tq158.scales"][e0:e1], dtype=np.float32)
            d["scales"] = sc_loc

            has_csr = (
                "lb.sparse_row_ptr" in src
                and "lb.sparse_col_idx" in src
                and "lb.sparse_val" in src
            )
            rp_l = ci_l = vl_l = None
            if has_csr:
                rp_l, ci_l, vl_l = slice_csr_ep(
                    np.asarray(src["lb.sparse_row_ptr"], dtype=np.int32),
                    np.asarray(src["lb.sparse_col_idx"], dtype=np.int32),
                    np.asarray(src["lb.sparse_val"], dtype=np.float32),
                    e0, e1, d_out,
                )
                d["sparse_row_ptr"] = rp_l
                d["sparse_col_idx"] = ci_l
                d["sparse_val"] = vl_l

            if live_latents:
                if latents_init is not None and sname in latents_init and "w_lat" in latents_init[sname]:
                    w_lat_t = torch.as_tensor(latents_init[sname]["w_lat"], dtype=torch.float32).clone()
                    if "scales" in latents_init[sname]:
                        d["scales"] = latents_init[sname]["scales"]
                    if "tq_bias_base" in latents_init[sname]:
                        d["tq_bias_base"] = latents_init[sname]["tq_bias_base"]
                    elif "tq158.bias" in src:
                        # Preserve loaded tq158.bias if w_lat deadzone does not already encode it
                        sc_eff = torch.as_tensor(d["scales"], dtype=torch.float32).abs().clamp_min(eps).unsqueeze(-1)
                        m_dead = ((w_lat_t <= 0.5 * sc_eff) & ((-w_lat_t) <= 0.5 * sc_eff)).float()
                        if float((w_lat_t * m_dead).abs().sum().item()) == 0.0:
                            d["tq_bias_base"] = np.ascontiguousarray(src["tq158.bias"][e0:e1], dtype=np.float32)
                    already_sub = bool(latents_init[sname].get("spqr_subtracted", False))
                    was_sub = already_sub
                    if has_csr and rp_l is not None and ci_l is not None and vl_l is not None and ci_l.size > 0:
                        do_sub = False
                        if subtract_spqr is True:
                            do_sub = not already_sub
                        elif subtract_spqr is None and not already_sub:
                            rp_t = torch.from_numpy(rp_l).to(torch.int64)
                            ci_t = torch.from_numpy(ci_l).to(torch.int64)
                            vl_t = torch.from_numpy(vl_l).float()
                            counts = rp_t[1:] - rp_t[:-1]
                            flat_r = torch.repeat_interleave(torch.arange((e1 - e0) * d_out, dtype=torch.int64), counts)
                            cur_vals = w_lat_t[torch.div(flat_r, d_out, rounding_mode="floor"), flat_r % d_out, ci_t]
                            denom = float(vl_t.pow(2).sum().item())
                            overlap = float((cur_vals * vl_t).sum().item()) / denom if denom > 1e-12 else 0.0
                            do_sub = overlap > 0.5
                        if do_sub:
                            w_lat_t = subtract_spqr_csr(w_lat_t, rp_l, ci_l, vl_l)
                            was_sub = True
                    d["w_lat"] = w_lat_t
                    d["spqr_subtracted"] = bool(was_sub)
                else:
                    # Unpacked TQ1_58 weights already exclude SpQR outliers (extracted pre-quantization);
                    # never double-subtract sparse_val here.
                    trits_loc = tpq.unpack_5trits_rows(pk_loc, d_k).astype(np.float32)
                    w_lat_t = torch.from_numpy(trits_loc * sc_loc[:, :, None])
                    d["w_lat"] = w_lat_t
                    d["spqr_subtracted"] = bool(has_csr)
                    if "tq158.bias" in src:
                        d["tq_bias_base"] = np.ascontiguousarray(src["tq158.bias"][e0:e1], dtype=np.float32)
            else:
                d["tq_packed"] = pk_loc
                if "tq158.bias" in src:
                    d["tq_bias"] = np.ascontiguousarray(src["tq158.bias"][e0:e1], dtype=np.float32)

            if "lb.bias" in src:
                d["kbvq_bias"] = np.ascontiguousarray(src["lb.bias"][e0:e1], dtype=np.float32)
            elif latents_init is not None and sname in latents_init and "kbvq_bias" in latents_init[sname]:
                d["kbvq_bias"] = latents_init[sname]["kbvq_bias"]

            if "se_ids" in src and "se_weights" in src:
                g_se_ids = np.asarray(src["se_ids"], dtype=np.int32).reshape(-1)
                g_se_w = np.asarray(src["se_weights"])
                keep_mask = (g_se_ids >= e0) & (g_se_ids < e1)
                d["se_ids"] = np.ascontiguousarray(g_se_ids[keep_mask], dtype=np.int32)
                d["se_weights"] = np.ascontiguousarray(g_se_w[keep_mask])

            return d

        gu_init = _slice_one("gate_up", d_gu_out, d_in)
        dn_init = _slice_one("down", d_dn_out, d_mid)
        return cls(
            gu_init, dn_init, e0, e1,
            d_in=d_in, d_gu_out=d_gu_out, d_dn_out=d_dn_out, d_mid=d_mid,
            swiglu_limit=swiglu_limit, tequila_lambda=tequila_lambda,
            bias_mode=bias_mode, live_latents=live_latents,
            latent_dtype=latent_dtype, train_scales=train_scales,
            train_bias=train_bias, train_sparse=train_sparse, train_se=train_se,
            eps=eps, se_quant=se_quant, bitcos_pack=bitcos_pack,
        )

    @torch.no_grad()
    def promote_to_live_latents(
        self,
        *,
        w_lat_gu: torch.Tensor | None = None,
        w_lat_dn: torch.Tensor | None = None,
        subtract_spqr: bool = True,
        train_scales: bool = True,
        train_bias: bool | None = None,
        train_sparse: bool | None = None,
        train_se: bool = False,
        latent_dtype: torch.dtype | None = None,
    ) -> "EPShardedTQ158Experts":
        """Promote a packed (`live_latents=False`) TQ1_58 module to live trainable latents (`live_latents=True`).

        - If dense/reconstructed `w_lat_gu`/`w_lat_dn` are provided and SpQR CSR is attached, subtracts
          `sparse_val` when `subtract_spqr=True` so SpQR outliers are NEVER double-counted.
        - If `w_lat_gu`/`w_lat_dn` are omitted, unpacks ternary `q_trit * alpha` (already excluding SpQR).
        - Preserves `tq_bias_base` (from `tq_bias` or existing `tq_bias_base`), `kbvq_bias` (`lb.bias`),
          Super-Expert weights, `se_quant`, `bitcos_pack_export`, and SpQR CSR tensors.
        """
        dev = self.gu_scales.device
        lat_dt = latent_dtype if latent_dtype is not None else self.latent_dtype
        use_train_bias = self.has_kbvq_bias if train_bias is None else bool(train_bias)
        use_train_sparse = self.has_spqr if train_sparse is None else bool(train_sparse)

        def _build_promoted(tag: str, d_k: int, w_override: torch.Tensor | None) -> dict[str, torch.Tensor]:
            d: dict[str, torch.Tensor] = {}
            scales = getattr(self, f"{tag}_scales").detach().float().clone()
            d["scales"] = scales
            rp = getattr(self, f"{tag}_sparse_row_ptr", None)
            ci = getattr(self, f"{tag}_sparse_col_idx", None)
            vl = getattr(self, f"{tag}_sparse_val", None)
            if rp is not None and ci is not None and vl is not None:
                d["sparse_row_ptr"] = rp.detach().clone()
                d["sparse_col_idx"] = ci.detach().clone()
                d["sparse_val"] = vl.detach().float().clone()

            if w_override is not None:
                w_lat = w_override.detach().float().to(dev).clone()
                if subtract_spqr and rp is not None and ci is not None and vl is not None and ci.numel() > 0:
                    w_lat = subtract_spqr_csr(w_lat, rp, ci, vl)
            elif self.live_latents:
                w_lat = getattr(self, f"{tag}_w_lat").detach().float().clone()
            else:
                pk = getattr(self, f"{tag}_tq_packed")
                q_trit = unpack_5trits_rows_gpu(pk, d_k, torch.float32)
                w_lat = q_trit * scales.abs().clamp_min(self.eps).unsqueeze(-1)
            d["w_lat"] = w_lat.to(lat_dt)

            if self.live_latents:
                if w_override is None:
                    b_base = getattr(self, f"{tag}_tq_bias_base", None)
                    if b_base is not None:
                        d["tq_bias_base"] = b_base.detach().float().clone()
            elif w_override is None:
                tq_b = getattr(self, f"{tag}_tq_bias", None)
                if tq_b is not None:
                    d["tq_bias_base"] = tq_b.detach().float().clone()

            kb = getattr(self, f"{tag}_kbvq_bias", None)
            if kb is not None:
                d["kbvq_bias"] = kb.detach().float().clone()

            se_ids = getattr(self, f"{tag}_se_ids", None)
            se_w = getattr(self, f"{tag}_se_weights", None)
            if se_ids is not None and se_w is not None:
                d["se_ids"] = se_ids.detach().clone()
                d["se_weights"] = se_w.detach().clone()
            return d

        gu_d = _build_promoted("gu", self.d_in, w_lat_gu)
        dn_d = _build_promoted("dn", self.d_mid, w_lat_dn)
        return EPShardedTQ158Experts(
            gu_d, dn_d, self.e0, self.e1,
            d_in=self.d_in, d_gu_out=self.d_gu_out, d_dn_out=self.d_dn_out, d_mid=self.d_mid,
            swiglu_limit=self.swiglu_limit, tequila_lambda=self.tequila_lambda,
            bias_mode=self.bias_mode, live_latents=True,
            latent_dtype=lat_dt, train_scales=train_scales,
            train_bias=use_train_bias, train_sparse=use_train_sparse, train_se=train_se,
            use_ste=self.use_ste, ste_in_deadzone=self.ste_in_deadzone,
            eps=self.eps, fast_bmm=self.use_fast_bmm,
            se_quant=self.se_quant, bitcos_pack=self.bitcos_pack_export,
        ).to(dev)

    def latent_params(self) -> list[nn.Parameter]:
        return [p for n, p in self.named_parameters() if p.requires_grad and n.endswith("_w_lat")]

    def scale_params(self) -> list[nn.Parameter]:
        return [p for n, p in self.named_parameters() if p.requires_grad and not n.endswith("_w_lat")]

    def _effective_weight_and_bias(
        self,
        tag: str,
        eval_packed: bool,
        dt: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Build effective `[n_local, d_out, d_in]` ternary weight and combined `[n_local, d_out]` bias."""
        scales_raw = getattr(self, f"{tag}_scales")
        alpha_f32 = scales_raw.abs().clamp_min(self.eps)
        alpha_eff = alpha_f32.half().to(dt) if eval_packed else alpha_f32.to(dt)

        bias_tot: torch.Tensor | None = None
        if self.live_latents:
            w_lat = getattr(self, f"{tag}_w_lat")
            delta = 0.5 * alpha_f32.detach().unsqueeze(-1)
            with torch.no_grad():
                wf = w_lat.detach().float()
                m_pos = (wf > delta).to(dt)
                m_neg = ((-wf) > delta).to(dt)
                q_trit = m_pos - m_neg
                m_act = m_pos + m_neg
                m_dead = 1.0 - m_act
            w_eff = q_trit * alpha_eff.unsqueeze(-1)
            if not eval_packed and self.use_ste:
                ste_zero = w_lat.to(dt) - w_lat.detach().to(dt)
                if not self.ste_in_deadzone:
                    ste_zero = ste_zero * m_act
                w_eff = w_eff + ste_zero
            if self.tequila_lambda != 0.0:
                if self.bias_mode:
                    b_dead = float(self.tequila_lambda) * (w_lat.to(dt) * m_dead).sum(dim=-1)
                    b_base = getattr(self, f"{tag}_tq_bias_base", None)
                    if b_base is not None:
                        b_dead = b_dead + b_base.to(dt)
                    bias_tot = b_dead
                elif not eval_packed:
                    w_eff = w_eff + float(self.tequila_lambda) * (w_lat.to(dt) * m_dead)
            else:
                b_base = getattr(self, f"{tag}_tq_bias_base", None)
                if b_base is not None:
                    bias_tot = b_base.to(dt)
        else:
            d_k = self.d_in if tag == "gu" else self.d_mid
            pk = getattr(self, f"{tag}_tq_packed")
            q_trit = unpack_5trits_rows_gpu(pk, d_k, dt)
            w_eff = q_trit * alpha_eff.unsqueeze(-1)
            tq_b = getattr(self, f"{tag}_tq_bias", None)
            if tq_b is not None:
                bias_tot = tq_b.to(dt)

        kb = getattr(self, f"{tag}_kbvq_bias", None)
        if kb is not None:
            kb_dt = kb.to(dt)
            bias_tot = kb_dt if bias_tot is None else (bias_tot + kb_dt)
        return w_eff, bias_tot

    def _apply_sparse_one(self, xe: torch.Tensor, le: int, tag: str, eval_packed: bool) -> torch.Tensor | None:
        rp = getattr(self, f"{tag}_sparse_row_ptr", None)
        if rp is None:
            return None
        d_out = self.d_gu_out if tag == "gu" else self.d_dn_out
        p0 = int(rp[le * d_out].item())
        p1 = int(rp[(le + 1) * d_out].item())
        if p1 <= p0:
            return None
        ci = getattr(self, f"{tag}_sparse_col_idx")[p0:p1].to(torch.int64)
        ri = getattr(self, f"{tag}_sparse_row_idx")[p0:p1]
        vl = getattr(self, f"{tag}_sparse_val")[p0:p1]
        vl_dt = vl.half().to(xe.dtype) if eval_packed else vl.to(xe.dtype)
        prod = xe.index_select(1, ci) * vl_dt.unsqueeze(0)
        y_sp = torch.zeros((xe.shape[0], d_out), dtype=xe.dtype, device=xe.device)
        y_sp.index_add_(1, ri, prod)
        return y_sp

    def _apply_sparse_bmm(self, x_pad: torch.Tensor, tag: str, eval_packed: bool) -> torch.Tensor | None:
        rp = getattr(self, f"{tag}_sparse_row_ptr", None)
        if rp is None:
            return None
        ci = getattr(self, f"{tag}_sparse_col_idx")
        nnz = int(ci.numel())
        if nnz == 0:
            return None
        n_loc, max_c, _ = x_pad.shape
        d_out = self.d_gu_out if tag == "gu" else self.d_dn_out
        exp_idx = getattr(self, f"{tag}_sparse_exp_idx")
        row_idx = getattr(self, f"{tag}_sparse_row_idx")
        vl = getattr(self, f"{tag}_sparse_val")
        vl_dt = vl.half().to(x_pad.dtype) if eval_packed else vl.to(x_pad.dtype)
        if nnz * max_c <= 16_000_000:
            x_sel = x_pad[exp_idx, :, ci.to(torch.int64)]
            prod = x_sel * vl_dt.unsqueeze(1)
            y_flat = torch.zeros((n_loc * d_out, max_c), dtype=x_pad.dtype, device=x_pad.device)
            y_flat.index_add_(0, exp_idx * d_out + row_idx, prod)
            return y_flat.view(n_loc, d_out, max_c).transpose(1, 2).contiguous()
        out_list = []
        for le in range(n_loc):
            ys = self._apply_sparse_one(x_pad[le], le, tag, eval_packed)
            if ys is None:
                out_list.append(torch.zeros((max_c, d_out), dtype=x_pad.dtype, device=x_pad.device))
            else:
                out_list.append(ys)
        return torch.stack(out_list, dim=0)

    def _apply_bmm_tag(
        self,
        x_pad: torch.Tensor,
        tag: str,
        w_eff: torch.Tensor,
        bias_tot: torch.Tensor | None,
        eval_packed: bool,
    ) -> torch.Tensor:
        dt = x_pad.dtype
        y_pad = torch.bmm(x_pad, w_eff.transpose(1, 2))
        if bias_tot is not None:
            y_pad = y_pad + bias_tot.unsqueeze(1)
        y_sp = self._apply_sparse_bmm(x_pad, tag, eval_packed)
        if y_sp is not None:
            y_pad = y_pad + y_sp

        se_slot_map = getattr(self, f"{tag}_se_slot_map", None)
        se_w = getattr(self, f"{tag}_se_weights", None)
        if se_slot_map is not None and se_w is not None and int(se_w.shape[0]) > 0:
            se_local_mask = se_slot_map >= 0
            if bool(se_local_mask.any().item()):
                se_le = torch.nonzero(se_local_mask, as_tuple=False).squeeze(-1)
                se_slots = se_slot_map[se_le]
                w_se_sel = se_w.index_select(0, se_slots)
                if self.se_quant == "q4_k":
                    w_se_sel = q4k_roundtrip_tensor(w_se_sel.float()).to(dt)
                else:
                    w_se_sel = w_se_sel.half().to(dt) if eval_packed else w_se_sel.to(dt)
                y_se_sel = torch.bmm(x_pad.index_select(0, se_le), w_se_sel.transpose(1, 2))
                y_se_full = torch.zeros_like(y_pad)
                y_se_full = y_se_full.index_copy(0, se_le, y_se_sel)
                y_pad = torch.where(se_local_mask.view(-1, 1, 1), y_se_full, y_pad)
        return y_pad

    def _apply_one_tag(
        self,
        xe: torch.Tensor,
        le: int,
        tag: str,
        w_eff: torch.Tensor,
        bias_tot: torch.Tensor | None,
        eval_packed: bool,
    ) -> torch.Tensor:
        dt = xe.dtype
        se_slot_map = getattr(self, f"{tag}_se_slot_map", None)
        se_w = getattr(self, f"{tag}_se_weights", None)
        if se_slot_map is not None and se_w is not None and int(se_w.shape[0]) > 0:
            slot = int(se_slot_map[le].item())
            if slot >= 0:
                ws_raw = se_w[slot]
                if self.se_quant == "q4_k":
                    ws = q4k_roundtrip_tensor(ws_raw.float()).to(dt)
                else:
                    ws = ws_raw.half().to(dt) if eval_packed else ws_raw.to(dt)
                return F.linear(xe, ws)
        b_e = bias_tot[le] if bias_tot is not None else None
        y = F.linear(xe, w_eff[le], b_e)
        y_sp = self._apply_sparse_one(xe, le, tag, eval_packed)
        if y_sp is not None:
            y = y + y_sp
        return y

    def forward_local(
        self,
        x_flat: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_w: torch.Tensor,
        eval_packed: bool = False,
        *,
        smooth_k: float = Q.SMOOTHSIGN_K,
        noise_scale: float = 0.0,
        trust_radius: float = 0.0,
        teacher_gu_dn: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        del smooth_k, noise_scale, trust_radius
        N_tok, H = x_flat.shape
        dt = x_flat.dtype
        out = torch.zeros((N_tok, H), dtype=dt, device=x_flat.device)
        per_err = torch.zeros((), dtype=torch.float32, device=x_flat.device)
        per_ref = torch.zeros((), dtype=torch.float32, device=x_flat.device)
        mask = (topk_idx >= self.e0) & (topk_idx < self.e1)
        if not mask.any():
            return (out, per_err, per_ref) if teacher_gu_dn is not None else out

        tok_ids, slot_ids = torch.nonzero(mask, as_tuple=True)
        local_e = topk_idx[tok_ids, slot_ids] - self.e0
        weights = topk_w[tok_ids, slot_ids].to(dt)
        order = torch.argsort(local_e)
        local_e, tok_ids, weights = local_e[order], tok_ids[order], weights[order]
        counts_t = torch.bincount(local_e, minlength=self.n_local)
        x_sorted = x_flat.index_select(0, tok_ids)

        w_gu, b_gu = self._effective_weight_and_bias("gu", eval_packed, dt)
        w_dn, b_dn = self._effective_weight_and_bias("dn", eval_packed, dt)

        max_c = int(counts_t.max().item()) if local_e.numel() > 0 else 0
        use_bmm_now = (
            self.use_fast_bmm
            and teacher_gu_dn is None
            and max_c > 0
            and (self.n_local * max_c <= max(4 * int(local_e.numel()), 4096))
        )
        if use_bmm_now:
            starts = torch.cumsum(counts_t, 0) - counts_t
            pos = torch.arange(local_e.numel(), device=x_flat.device) - starts[local_e]
            x_pad = torch.zeros((self.n_local, max_c, H), dtype=dt, device=x_flat.device)
            x_pad[local_e, pos] = x_sorted
            gu_pad = self._apply_bmm_tag(x_pad, "gu", w_gu, b_gu, eval_packed)
            act_pad = _swiglu(gu_pad, self.swiglu_limit)
            ye_pad = self._apply_bmm_tag(act_pad, "dn", w_dn, b_dn, eval_packed)
            ye = ye_pad[local_e, pos] * weights.unsqueeze(-1)
            out.index_add_(0, tok_ids, ye.to(out.dtype))
            return out

        counts = counts_t.tolist()
        off = 0
        for le, cnt in enumerate(counts):
            if cnt == 0:
                continue
            xe = x_sorted[off: off + cnt]
            gu = self._apply_one_tag(xe, le, "gu", w_gu, b_gu, eval_packed)
            act = _swiglu(gu, self.swiglu_limit)
            ye_raw = self._apply_one_tag(act, le, "dn", w_dn, b_dn, eval_packed)
            if teacher_gu_dn is not None:
                with torch.no_grad():
                    t_gu, t_dn = teacher_gu_dn
                    t_out = F.linear(_swiglu(F.linear(xe, t_gu[le].to(dt)), self.swiglu_limit), t_dn[le].to(dt)).float()
                per_err = per_err + (ye_raw.float() - t_out).pow(2).sum()
                per_ref = per_ref + t_out.pow(2).sum()
            ye = ye_raw * weights[off: off + cnt].unsqueeze(-1)
            out.index_add_(0, tok_ids[off: off + cnt], ye.to(out.dtype))
            off += cnt
        return (out, per_err, per_ref) if teacher_gu_dn is not None else out

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x_flat = hidden_states.reshape(-1, orig_shape[-1])
        idx_flat = top_k_index.reshape(-1, top_k_index.shape[-1])
        w_flat = top_k_weights.reshape(-1, top_k_weights.shape[-1])
        y_loc = self.forward_local(x_flat, idx_flat, w_flat, eval_packed=not self.training)
        return ep_all_reduce_sum(y_loc).reshape(orig_shape)

    @torch.no_grad()
    def reconstruct_local_weights(self, tag: str, eval_packed: bool = True) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Reconstruct effective FP32 `[n_local, d_out, d_in]` weights (including SpQR & SE) and TQ1_58 bias on CPU."""
        w_eff, _ = self._effective_weight_and_bias(tag, eval_packed=eval_packed, dt=torch.float32)
        W = w_eff.detach().float().cpu().clone()
        rp = getattr(self, f"{tag}_sparse_row_ptr", None)
        if rp is not None:
            ci = getattr(self, f"{tag}_sparse_col_idx").detach().cpu()
            vl = getattr(self, f"{tag}_sparse_val").detach().float().cpu()
            if eval_packed:
                vl = vl.half().float()
            if ci.numel() > 0:
                exp_i = getattr(self, f"{tag}_sparse_exp_idx").detach().cpu()
                row_i = getattr(self, f"{tag}_sparse_row_idx").detach().cpu()
                W[exp_i, row_i, ci.to(torch.int64)] += vl

        tq_bias: torch.Tensor | None = None
        if self.live_latents and self.bias_mode and self.tequila_lambda != 0.0:
            w_lat = getattr(self, f"{tag}_w_lat").detach().float().cpu()
            alpha = getattr(self, f"{tag}_scales").detach().float().cpu().abs().clamp_min(self.eps).unsqueeze(-1)
            m_dead = ((w_lat <= 0.5 * alpha) & ((-w_lat) <= 0.5 * alpha)).float()
            tq_bias = float(self.tequila_lambda) * (w_lat * m_dead).sum(dim=-1)
            b_base = getattr(self, f"{tag}_tq_bias_base", None)
            if b_base is not None:
                tq_bias = tq_bias + b_base.detach().float().cpu()
        elif not self.live_latents:
            tb = getattr(self, f"{tag}_tq_bias", None)
            if tb is not None:
                tq_bias = tb.detach().float().cpu().clone()

        se_slot_map = getattr(self, f"{tag}_se_slot_map", None)
        se_w = getattr(self, f"{tag}_se_weights", None)
        if se_slot_map is not None and se_w is not None and int(se_w.shape[0]) > 0:
            se_w_cpu = se_w.detach().float().cpu()
            if self.se_quant == "q4_k":
                se_w_cpu = q4k_roundtrip_tensor(se_w_cpu)
            elif eval_packed:
                se_w_cpu = se_w_cpu.half().float()
            for le in range(self.n_local):
                slot = int(se_slot_map[le].item())
                if slot >= 0:
                    W[le] = se_w_cpu[slot]
                    if tq_bias is not None:
                        tq_bias[le] = 0.0
        return W, tq_bias

    @torch.no_grad()
    def set_kbvq_bias(self, b_gu: torch.Tensor | np.ndarray, b_dn: torch.Tensor | np.ndarray) -> None:
        """Install or update local KBVQ channel-wise biases `[n_local, d_out]` (zeroing Super-Expert rows)."""
        self.has_kbvq_bias = True
        for tag, b_in in (("gu", b_gu), ("dn", b_dn)):
            bt = torch.as_tensor(b_in, dtype=torch.float32).clone()
            se_slot_map = getattr(self, f"{tag}_se_slot_map", None)
            if se_slot_map is not None:
                for le in range(self.n_local):
                    if int(se_slot_map[le].item()) >= 0:
                        bt[le] = 0.0
            cur = getattr(self, f"{tag}_kbvq_bias", None)
            if isinstance(cur, nn.Parameter):
                cur.data.copy_(bt.to(device=cur.device, dtype=cur.dtype))
            else:
                dev = getattr(self, f"{tag}_scales").device
                self.register_buffer(f"{tag}_kbvq_bias", bt.to(dev), persistent=True)

    @torch.no_grad()
    def pack_local_cpu(self) -> dict[str, dict[str, np.ndarray]]:
        """Pack local experts `[e0, e1)` into exact Llama TQ1_58 + Tier-2 GGUF-ready arrays on CPU."""
        packed: dict[str, dict[str, np.ndarray]] = {}
        for tag, sname in (("gu", "gate_up"), ("dn", "down")):
            d: dict[str, np.ndarray] = {}
            scales_f32 = getattr(self, f"{tag}_scales").detach().float().cpu().abs().clamp_min(self.eps)
            d["tq158.scales"] = np.ascontiguousarray(scales_f32.numpy(), dtype=np.float16)

            se_slot_map = getattr(self, f"{tag}_se_slot_map", None)
            se_offsets = (
                [le for le in range(self.n_local) if int(se_slot_map[le].item()) >= 0]
                if se_slot_map is not None else []
            )

            if self.live_latents:
                w_lat = getattr(self, f"{tag}_w_lat").detach().float().cpu()
                delta = 0.5 * scales_f32.unsqueeze(-1)
                m_pos = w_lat > delta
                m_neg = (-w_lat) > delta
                trits = m_pos.to(torch.int8) - m_neg.to(torch.int8)
                pk_u8 = tpq.pack_5trits_rows(trits)
                d["tq158.packed"] = np.ascontiguousarray(pk_u8).view(np.int8)
                if self.bias_mode and self.tequila_lambda != 0.0:
                    m_dead = (~(m_pos | m_neg)).float()
                    b_dead = float(self.tequila_lambda) * (w_lat * m_dead).sum(dim=-1)
                    b_base = getattr(self, f"{tag}_tq_bias_base", None)
                    if b_base is not None:
                        b_dead = b_dead + b_base.detach().float().cpu()
                    if se_offsets:
                        b_dead[se_offsets] = 0.0
                    d["tq158.bias"] = np.ascontiguousarray(b_dead.numpy(), dtype=np.float32)
                else:
                    b_base = getattr(self, f"{tag}_tq_bias_base", None)
                    if b_base is not None:
                        b_np = b_base.detach().float().cpu().numpy().copy()
                        if se_offsets:
                            b_np[se_offsets] = 0.0
                        d["tq158.bias"] = np.ascontiguousarray(b_np, dtype=np.float32)
            else:
                pk_u8 = getattr(self, f"{tag}_tq_packed").detach().cpu().numpy()
                d["tq158.packed"] = np.ascontiguousarray(pk_u8, dtype=np.uint8).view(np.int8)
                tq_b = getattr(self, f"{tag}_tq_bias", None)
                if tq_b is not None:
                    b_np = tq_b.detach().float().cpu().numpy().copy()
                    if se_offsets:
                        b_np[se_offsets] = 0.0
                    d["tq158.bias"] = np.ascontiguousarray(b_np, dtype=np.float32)

            kb = getattr(self, f"{tag}_kbvq_bias", None)
            if kb is not None:
                kb_np = kb.detach().float().cpu().numpy().copy()
                if se_offsets:
                    kb_np[se_offsets] = 0.0
                d["lb.bias"] = np.ascontiguousarray(kb_np, dtype=np.float32)

            se_ids = getattr(self, f"{tag}_se_ids", None)
            se_w = getattr(self, f"{tag}_se_weights", None)
            if se_ids is not None and se_w is not None:
                d["se_ids"] = np.ascontiguousarray(se_ids.detach().cpu().numpy(), dtype=np.int32)
                d["se_weights"] = np.ascontiguousarray(se_w.detach().float().cpu().numpy(), dtype=np.float16)

            rp = getattr(self, f"{tag}_sparse_row_ptr", None)
            if rp is not None:
                d["lb.sparse_row_ptr"] = np.ascontiguousarray(rp.detach().cpu().numpy(), dtype=np.int32)
                d["lb.sparse_col_idx"] = np.ascontiguousarray(
                    getattr(self, f"{tag}_sparse_col_idx").detach().cpu().numpy(), dtype=np.int32
                )
                d["lb.sparse_val"] = np.ascontiguousarray(
                    getattr(self, f"{tag}_sparse_val").detach().float().cpu().numpy(), dtype=np.float16
                )
            packed[sname] = d
        return packed

    @torch.no_grad()
    def export_latents_local_cpu(self) -> dict[str, torch.Tensor]:
        """Export continuous BF16 latents + FP32 scales/biases on CPU for lossless Stage-2 Tier 2B resume."""
        sd: dict[str, torch.Tensor] = {}
        for tag, sname in (("gu", "gate_up"), ("dn", "down")):
            if self.live_latents:
                sd[f"{sname}.w_lat"] = getattr(self, f"{tag}_w_lat").detach().to(torch.bfloat16).cpu().contiguous()
                b_base = getattr(self, f"{tag}_tq_bias_base", None)
                if b_base is not None:
                    sd[f"{sname}.tq_bias_base"] = b_base.detach().float().cpu().contiguous()
            sd[f"{sname}.scales"] = getattr(self, f"{tag}_scales").detach().float().cpu().contiguous()
            kb = getattr(self, f"{tag}_kbvq_bias", None)
            if kb is not None:
                sd[f"{sname}.kbvq_bias"] = kb.detach().float().cpu().contiguous()
            if getattr(self, f"{tag}_sparse_row_ptr", None) is not None and bool(getattr(self, f"_{tag}_spqr_subtracted", True)):
                sd[f"{sname}.spqr_subtracted"] = torch.tensor(1, dtype=torch.uint8)
        return sd


# ------------------------------------------------------------------------------------------------
# Tournament-winner optimizer factory (scales always FP32 AdamW; latents pluggable)
# ------------------------------------------------------------------------------------------------

OPTIMIZER_CHOICES = (
    "c_adamw8bit", "adamw8bit",
    "c_zipsr4", "zipsr4",
    "c_adamw_bf16", "adamw_bf16",
    "c_lion_bf16", "lion_bf16",
    "c_lion8bit", "lion8bit",
    "c_lion4bit", "lion4bit",
    "offload_master", "c_offload_master",
    "fp32_adamw",
    "resqadam", "c_resqadam",
)


def build_expert_optimizers(
    latents: list[nn.Parameter],
    scales: list[nn.Parameter],
    opt_name: str,
    lr: float,
    scale_lr: float,
    *,
    block: int = 128,
    resqadam_rank: int = 32,
    resqadam_interval: int = 200,
    seed: int = 0,
):
    """Build `(opt_lat, opt_scales)` for LittleBit expert training.

    Scales `(h, g, l)` always use FP32 AdamW; latents use the selected bleeding-edge optimizer
    (automatically dispatching to single-pass fused Triton kernels on CUDA/ROCm when available).
    """
    opt_scales = torch.optim.AdamW(scales, lr=scale_lr, weight_decay=0.0) if scales else None
    if not latents:
        return None, opt_scales

    is_bf16 = latents[0].dtype == torch.bfloat16
    use_triton = to.HAS_TRITON and latents[0].is_cuda

    if opt_name in to.FusedCautiousOpt.MODES:
        if use_triton:
            opt_lat = to.FusedCautiousOpt(
                [dict(params=latents, lr=lr, weight_decay=0.0)],
                mode=opt_name, lr=lr, block=block, sr_bf16=is_bf16, seed=seed,
            )
        else:
            cautious = opt_name.startswith("c_")
            base = opt_name[2:] if cautious else opt_name
            rule = {
                "adamw8bit": "adamw8bit", "zipsr4": "adamw4bit", "adamw_bf16": "adamw",
                "lion_bf16": "lion", "lion8bit": "lion8bit", "lion4bit": "lion4bit",
            }[base]
            opt_lat = qo.LBOpt(
                [dict(params=latents, rule=rule, lr=lr, cautious=cautious, sr_bf16=is_bf16)],
                lr=lr, seed=seed, block=block, use_triton=False,
            )
    elif opt_name in ("offload_master", "c_offload_master"):
        opt_lat = oo.OffloadMasterAdamW(
            [dict(params=latents, lr=lr, cpu_state=True, fp32_master=True, bf16_moments=True,
                  sr_write_back=False, cautious=opt_name.startswith("c_"))],
            lr=lr,
        )
    elif opt_name in ("resqadam", "c_resqadam"):
        opt_lat = qo.LBOpt(
            [dict(params=latents, rule="resqadam", lr=lr,
                  resqadam_rank=resqadam_rank, resqadam_interval=resqadam_interval,
                  cautious=opt_name.startswith("c_"), sr_bf16=is_bf16)],
            lr=lr, seed=seed, block=block,
        )
    elif opt_name == "fp32_adamw":
        opt_lat = torch.optim.AdamW(latents, lr=lr, weight_decay=0.0)
    else:
        raise ValueError(f"unknown optimizer {opt_name!r}; expected one of {OPTIMIZER_CHOICES}")
    return opt_lat, opt_scales


# ------------------------------------------------------------------------------------------------
# Artifact I/O (`lb-inkling-experts-v1`) + continuous Stage-1 BF16 latent persistence
# ------------------------------------------------------------------------------------------------

def gather_packed_stack_tensors(
    gathered: list[dict[str, dict[str, np.ndarray]]],
    mod: nn.Module,
    layer_key: str,
) -> tuple[dict[str, np.ndarray], dict[str, dict], dict[str, int]]:
    """Assemble global safetensors arrays, stack metadata, and optional `tequila_d_in` from per-EP-rank packs.

    Supports both LittleBit (`LocalEPExperts` / `PackedEPExperts`) and Tequila 1.58-bit (`EPShardedTQ158Experts`).
    """
    tensors: dict[str, np.ndarray] = {}
    info: dict[str, dict] = {}
    tequila_d_in: dict[str, int] = {}
    is_tq158 = isinstance(mod, EPShardedTQ158Experts) or getattr(mod, "quant_format", "littlebit") == "tq158"

    for sname, tag, d_out, d_in, rk, rk_s in (
        ("gate_up", "gu", mod.d_gu_out, mod.d_in, getattr(mod, "r_gu", 0), getattr(mod, "r_gu_shared", 0)),
        ("down", "dn", mod.d_dn_out, mod.d_mid, getattr(mod, "r_dn", 0), getattr(mod, "r_dn_shared", 0)),
    ):
        g0 = gathered[0][sname]
        base = f"{layer_key}.{sname}"
        has_csr = "lb.sparse_row_ptr" in g0
        for k in g0:
            if k in ("lb.sparse_row_ptr", "lb.sparse_col_idx", "lb.sparse_val"):
                continue
            if k.startswith("shared.") and k not in ("shared.alpha", "shared.group_ids"):
                tensors[f"{base}.{k}"] = g0[k]
            else:
                tensors[f"{base}.{k}"] = np.concatenate([g[sname][k] for g in gathered], axis=0)
        if has_csr:
            rp, ci, vl = concat_csr_ep(
                [g[sname]["lb.sparse_row_ptr"] for g in gathered],
                [g[sname]["lb.sparse_col_idx"] for g in gathered],
                [g[sname]["lb.sparse_val"] for g in gathered],
            )
            tensors[f"{base}.lb.sparse_row_ptr"] = rp
            tensors[f"{base}.lb.sparse_col_idx"] = ci
            tensors[f"{base}.lb.sparse_val"] = vl

        if is_tq158:
            n_exp = int(tensors[f"{base}.tq158.scales"].shape[0])
            st_meta: dict = {
                "format": "tq158",
                "d_out": int(d_out),
                "d_in": int(d_in),
                "experts": n_exp,
                "paths": ["tq158"],
                "tequila_lambda": float(getattr(mod, "tequila_lambda", 1e-3)),
                "bias_mode": bool(getattr(mod, "bias_mode", True)),
                "se_quant": str(getattr(mod, "se_quant", "fp16")),
                "has_se": f"{base}.se_ids" in tensors and int(tensors[f"{base}.se_ids"].size) > 0,
                "has_spqr": has_csr,
                "has_kbvq_bias": f"{base}.lb.bias" in tensors,
            }
            if bool(getattr(mod, "bitcos_pack_export", False)):
                trits_all = tpq.unpack_5trits_rows(tensors[f"{base}.tq158.packed"], int(d_in))
                bc = tpq.bitcos_pack(trits_all.reshape(n_exp * int(d_out), int(d_in)))
                tensors[f"{base}.bitcos.bitmap"] = np.ascontiguousarray(
                    bc["bitmap"].reshape(n_exp, int(d_out), int(bc["bm_row_bytes"])), dtype=np.uint8,
                )
                tensors[f"{base}.bitcos.signs"] = bc["signs"]
                tensors[f"{base}.bitcos.row_nz_off"] = bc["row_nz_off"]
                st_meta["bitcos"] = True
                st_meta["bitcos_total_nz"] = int(bc["total_nz"])
                st_meta["bitcos_zero_frac"] = round(float(bc["zero_frac"]), 6)
                st_meta["bitcos_payload_bpw"] = round(float(bc["payload_bpw"]), 4)
                st_meta["bitcos_effective_bpw"] = round(float(bc["effective_bpw"]), 4)
            tequila_d_in[base] = int(d_in)
        else:
            n_exp = int(tensors[f"{base}.pri.h"].shape[0])
            st_meta = {
                "format": "littlebit",
                "rank": int(rk), "d_out": int(d_out), "d_in": int(d_in),
                "experts": n_exp, "paths": list(mod.prefixes),
            }
            if rk_s > 0:
                st_meta["shared_rank"] = int(rk_s)
                n_grp = int(getattr(mod, f"n_{tag}_groups", getattr(mod, "shared_groups", 1)) or 1)
                st_meta["shared_groups"] = n_grp
        info[base] = st_meta
    return tensors, info, tequila_d_in


def _gather_array_across_ep(
    arr: np.ndarray,
    rank: int,
    world: int,
    *,
    device: torch.device | None = None,
) -> list[np.ndarray] | None:
    """Gather one numpy array across EP ranks using raw tensor `dist.gather` (avoids huge pickle payloads)."""
    arr_c = np.ascontiguousarray(arr)
    if world <= 1:
        return [arr_c]
    # Exchange tiny shape/dtype descriptors only
    meta_loc = (tuple(int(x) for x in arr_c.shape), str(arr_c.dtype))
    metas = [None] * world if rank == 0 else None
    dist.gather_object(meta_loc, metas, dst=0)
    bcast = [metas] if rank == 0 else [None]
    dist.broadcast_object_list(bcast, src=0)
    metas_all = bcast[0]

    # Choose gather backend device (NCCL requires CUDA tensors; Gloo uses CPU)
    backend = dist.get_backend() if dist.is_initialized() else "gloo"
    g_dev = (
        device if (device is not None and device.type == "cuda")
        else (torch.device("cuda", torch.cuda.current_device()) if (backend == "nccl" and torch.cuda.is_available()) else torch.device("cpu"))
    )

    nbytes_list = [int(np.prod(sh, dtype=np.int64)) * int(np.dtype(dt).itemsize) for sh, dt in metas_all]
    max_bytes = max(nbytes_list) if nbytes_list else 0
    if max_bytes == 0:
        if rank == 0:
            return [np.empty(sh, dtype=np.dtype(dt)) for sh, dt in metas_all]
        return None

    raw_u8 = np.frombuffer(arr_c.tobytes(), dtype=np.uint8)
    send_t = torch.zeros((max_bytes,), dtype=torch.uint8, device=g_dev)
    if raw_u8.size > 0:
        send_t[: raw_u8.size].copy_(torch.from_numpy(raw_u8.copy()).to(g_dev))
    recv_list = [torch.empty((max_bytes,), dtype=torch.uint8, device=g_dev) for _ in range(world)] if rank == 0 else None
    dist.gather(send_t, recv_list, dst=0)
    if rank != 0:
        return None

    out: list[np.ndarray] = []
    for r_idx, (sh, dt) in enumerate(metas_all):
        nb = nbytes_list[r_idx]
        buf = recv_list[r_idx][:nb].cpu().numpy()
        out.append(np.frombuffer(buf.tobytes(), dtype=np.dtype(dt)).reshape(sh).copy())
    return out


def gather_packed_across_ep(
    local_packed: dict[str, dict[str, np.ndarray]],
    rank: int,
    world: int,
    *,
    device: torch.device | None = None,
    staging_dir: Path | None = None,
    layer_tag: str = "layer",
) -> list[dict[str, dict[str, np.ndarray]]] | None:
    """Safely gather per-rank packed expert dicts to rank 0 without pickling huge dicts via `dist.gather_object`.

    When `staging_dir` is provided (e.g. single-node shared local NVMe), each rank writes its own safetensors
    shard atomically and rank 0 streams them back and deletes the temp shards. Otherwise falls back to
    tensor-by-tensor raw-byte `dist.gather`, skipping redundant gathers for shared-basis tensors already on rank 0.
    """
    if world <= 1:
        return [local_packed]

    if staging_dir is not None:
        staging_dir = Path(staging_dir)
        if rank == 0:
            staging_dir.mkdir(parents=True, exist_ok=True)
        dist.barrier()
        flat_local: dict[str, np.ndarray] = {}
        for sname, sub in local_packed.items():
            for k, v in sub.items():
                flat_local[f"{sname}__{k}"] = np.ascontiguousarray(v)
        shard_p = staging_dir / f"_{layer_tag}.ep{rank}of{world}.safetensors"
        tmp_p = str(shard_p) + ".part"
        np_save_file(flat_local, tmp_p)
        os.replace(tmp_p, shard_p)
        dist.barrier()
        gathered: list[dict[str, dict[str, np.ndarray]]] | None = None
        if rank == 0:
            gathered = []
            for r_i in range(world):
                rp = staging_dir / f"_{layer_tag}.ep{r_i}of{world}.safetensors"
                d_r: dict[str, dict[str, np.ndarray]] = {sn: {} for sn in local_packed}
                with safe_open(str(rp), framework="np") as sf:
                    for fk in sf.keys():
                        sn, k = fk.split("__", 1)
                        d_r.setdefault(sn, {})[k] = sf.get_tensor(fk)
                gathered.append(d_r)
                rp.unlink(missing_ok=True)
        dist.barrier()
        return gathered

    # Safe tensor-by-tensor raw-byte dist.gather (works across multi-node & single-node, zero huge pickle)
    gathered_list: list[dict[str, dict[str, np.ndarray]]] | None = (
        [{sn: {} for sn in local_packed} for _ in range(world)] if rank == 0 else None
    )
    for sname in sorted(local_packed.keys()):
        sub = local_packed[sname]
        for k in sorted(sub.keys()):
            if k.startswith("shared.") and k not in ("shared.alpha", "shared.group_ids"):
                if rank == 0 and gathered_list is not None:
                    for r_i in range(world):
                        gathered_list[r_i][sname][k] = sub[k]
                continue
            parts = _gather_array_across_ep(sub[k], rank, world, device=device)
            if rank == 0 and parts is not None and gathered_list is not None:
                for r_i in range(world):
                    gathered_list[r_i][sname][k] = parts[r_i]
    return gathered_list


def gather_and_save_layer(
    layer_idx: int,
    mod: LocalEPExperts | EPShardedTQ158Experts,
    out_path: Path,
    rank: int,
    world: int,
    *,
    prefix_base: str = "model.language_model",
    latents_out_path: Path | None = None,
    staging_dir: Path | None = None,
) -> None:
    """Gather packed LittleBit or TQ1_58 experts (and optionally continuous BF16 latents) across EP ranks and save atomically."""
    local_packed = mod.pack_local_cpu()
    if world > 1:
        mod_dev = next((p.device for p in mod.parameters()), None)
        gathered = gather_packed_across_ep(
            local_packed, rank, world,
            device=mod_dev, staging_dir=staging_dir, layer_tag=f"L{layer_idx:02d}",
        )
    else:
        gathered = [local_packed]

    if rank == 0:
        layer_key = f"{prefix_base}.layers.{layer_idx}.mlp.experts"
        tensors, info, tq_d_in = gather_packed_stack_tensors(gathered, mod, layer_key)
        md = {"format": "lb-inkling-experts-v1", "stacks": json.dumps(info)}
        if tq_d_in:
            md["tequila_d_in"] = json.dumps(tq_d_in)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = str(out_path) + ".part"
        np_save_file(tensors, tmp, metadata=md)
        os.replace(tmp, out_path)
        out_path.with_suffix(".done").write_text("ok\n")

    if latents_out_path is not None:
        local_lat = mod.export_latents_local_cpu()
        if world == 1:
            lp = latents_out_path
        else:
            lp = latents_out_path.with_name(f"{latents_out_path.stem}.ep{rank}of{world}{latents_out_path.suffix}")
        lp.parent.mkdir(parents=True, exist_ok=True)
        tmp_l = str(lp) + ".part"
        pt_save_file(local_lat, tmp_l, metadata={"layer": str(layer_idx), "e0": str(mod.e0), "e1": str(mod.e1)})
        os.replace(tmp_l, lp)


def load_continuous_tq158_latents_slice(
    latents_dir: Path,
    layer_idx: int,
    e0: int,
    e1: int,
    world: int,
    rank: int,
) -> dict[str, dict[str, torch.Tensor]] | None:
    """Load saved continuous Stage-1 BF16 TQ1_58 latents for `[e0, e1)` if present, else return None."""
    base = latents_dir / f"latents_L{layer_idx:02d}.safetensors"
    sharded = base.with_name(f"{base.stem}.ep{rank}of{world}{base.suffix}") if world > 1 else base
    if sharded.exists():
        sd = pt_load_file(str(sharded), device="cpu")
        sliced = False
    elif base.exists():
        sd = pt_load_file(str(base), device="cpu")
        sliced = True
    else:
        return None
    if "gate_up.w_lat" not in sd or "down.w_lat" not in sd:
        return None
    inits: dict[str, dict[str, torch.Tensor]] = {}
    for sname in ("gate_up", "down"):
        d: dict[str, torch.Tensor | bool] = {}
        for leaf in ("w_lat", "scales", "kbvq_bias", "tq_bias_base"):
            k = f"{sname}.{leaf}"
            if k in sd:
                t = sd[k]
                d[leaf] = t[e0:e1].clone() if sliced else t.clone()
        if f"{sname}.spqr_subtracted" in sd:
            d["spqr_subtracted"] = bool(int(sd[f"{sname}.spqr_subtracted"].item()) != 0)
        inits[sname] = d
    return inits


def load_continuous_latents_slice(
    latents_dir: Path,
    layer_idx: int,
    e0: int,
    e1: int,
    world: int,
    rank: int,
    prefixes: tuple[str, ...],
) -> dict[str, dict[str, torch.Tensor]] | None:
    """Load saved continuous Stage-1 BF16 latents for `[e0, e1)` if present, else return None."""
    base = latents_dir / f"latents_L{layer_idx:02d}.safetensors"
    sharded = base.with_name(f"{base.stem}.ep{rank}of{world}{base.suffix}") if world > 1 else base
    if sharded.exists():
        sd = pt_load_file(str(sharded), device="cpu")
        sliced = False
    elif base.exists():
        sd = pt_load_file(str(base), device="cpu")
        sliced = True
    else:
        return None
    inits: dict[str, dict[str, torch.Tensor]] = {}
    for sname in ("gate_up", "down"):
        d = {}
        for pfx in prefixes:
            for leaf in ("u", "v", "h", "g", "l"):
                t = sd[f"{sname}.{pfx}.{leaf}"]
                t = t[e0:e1].clone() if sliced else t.clone()
                if leaf in ("u", "v"):
                    t = preserve_signbit_nonzero(t)
                d[f"{pfx}_{leaf}"] = t
        if f"{sname}.shared.u" in sd:
            for leaf in ("u", "v", "h", "g", "l"):
                t = sd[f"{sname}.shared.{leaf}"].clone()
                if leaf in ("u", "v"):
                    t = preserve_signbit_nonzero(t)
                d[f"shared_{leaf}"] = t
            ta = sd[f"{sname}.shared.alpha"]
            d["shared_alpha"] = ta[e0:e1].clone() if sliced else ta.clone()
            if f"{sname}.shared.group_ids" in sd:
                tg = sd[f"{sname}.shared.group_ids"]
                d["shared_group_ids"] = (tg[e0:e1].clone() if sliced else tg.clone()).to(torch.int32)
        inits[sname] = d
    return inits


def merge_packed_layers(layer_dir: Path, out_artifact: Path, meta: dict) -> Path:
    """Merge all `packed_L*.safetensors` into one `lb-inkling-experts-v1` safetensors file."""
    files = sorted(layer_dir.glob("packed_L*.safetensors"))
    if not files:
        raise RuntimeError(f"No packed_L*.safetensors found in {layer_dir}")
    tensors = {}
    stacks = {}
    tequila_d_in: dict[str, int] = {}
    for fp in files:
        with safe_open(str(fp), framework="np") as f:
            md_f = f.metadata() or {}
            stacks.update(json.loads(md_f["stacks"]))
            if "tequila_d_in" in md_f:
                tequila_d_in.update(json.loads(md_f["tequila_d_in"]))
            for k in f.keys():
                tensors[k] = f.get_tensor(k)
    out_artifact.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out_artifact) + ".part"
    out_md = {
        "format": "lb-inkling-experts-v1",
        "stacks": json.dumps(stacks),
        "meta": json.dumps(meta),
    }
    if tequila_d_in:
        out_md["tequila_d_in"] = json.dumps(tequila_d_in)
    np_save_file(tensors, tmp, metadata=out_md)
    os.replace(tmp, out_artifact)
    return out_artifact


def expert_coverage_stats(topk_idx: torch.Tensor, n_experts: int) -> dict:
    """Compute per-expert token assignment stats (min, p5, median, max, zero_count) to flag starved experts."""
    counts = torch.bincount(topk_idx.reshape(-1).to(torch.int64), minlength=n_experts).float()
    return {
        "n_experts": int(n_experts),
        "total_assignments": int(counts.sum().item()),
        "min": int(counts.min().item()),
        "p5": float(torch.quantile(counts, 0.05).item()),
        "median": float(counts.median().item()),
        "max": int(counts.max().item()),
        "zero_experts": int((counts == 0).sum().item()),
    }


def load_layer_from_artifact(
    artifact_path: Path | str,
    layer_idx: int,
    e0: int,
    e1: int,
    device: torch.device,
    *,
    prefix_base: str = "model.language_model",
    swiglu_limit: float | tuple[float, float] | None = None,
    tequila_lambda: float = 1e-3,
) -> nn.Module:
    """Load one packed layer (`EPShardedTQ158Experts` or `PackedEPExperts`) from a Stage-1/2 safetensors file."""
    layer_key = f"{prefix_base}.layers.{layer_idx}.mlp.experts"
    gu_key = f"{layer_key}.gate_up"
    dn_key = f"{layer_key}.down"
    with safe_open(str(artifact_path), framework="np") as st_file:
        md = st_file.metadata() or {}
        stacks = json.loads(md["stacks"])
        all_keys = set(st_file.keys())
        gu_info = stacks[gu_key]
        dn_info = stacks[dn_key]
        is_tq158 = (gu_info.get("format") == "tq158") or (f"{gu_key}.tq158.packed" in all_keys)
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
            return EPShardedTQ158Experts.from_packed(
                layer_pack, e0, e1,
                d_in=int(gu_info["d_in"]),
                d_gu_out=int(gu_info["d_out"]),
                d_dn_out=int(dn_info["d_out"]),
                d_mid=int(dn_info["d_in"]),
                live_latents=False,
                tequila_lambda=float(gu_info.get("tequila_lambda", tequila_lambda)),
                bias_mode=bool(gu_info.get("bias_mode", True)),
                swiglu_limit=swiglu_limit,
                se_quant=str(gu_info.get("se_quant", "fp16")),
            ).to(device)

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
            if f"{layer_key}.{sname}.lb.bias" in all_keys:
                d["lb.bias"] = st_file.get_tensor(f"{layer_key}.{sname}.lb.bias")
            layer_pack[sname] = d
        return PackedEPExperts(
            layer_pack, e0, e1, int(gu_info["rank"]), int(dn_info["rank"]),
            swiglu_limit=swiglu_limit,
        ).to(device)
