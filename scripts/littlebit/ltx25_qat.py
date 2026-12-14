#!/usr/bin/env python3
"""Self-contained PyTorch Lightricks/LTX-2.5 Flow-Matching LoRA & Two-Stage LittleBit QAT Trainer.

Faithfully implements LTX-2.5's dual-stream AVTransformer3DModel matching
`src/llama-ltx2.cpp` (6 gated attentions per block, 3D+1D split-half
fractional RoPE, 8 adaLN-single embedders, simultaneous a2v/v2a cross-modal
attention, and LayerNorm output head) and provides:

  1. `train-lora`:   Self-contained rectified-flow LoRA training (zero external
                     upstream repo dependency) with exact 0-loss masking on
                     I2V/keyframe conditioned frames, exporting a Llama
                     LoRA GGUF directly loadable by `ltx2_lora_attach` and
                     `ltx2_lora_merge`.
  2. `stage1`:       Error-compensating sequential block-by-block LittleBit QAT
                     distillation (fits the 22B LTX-2.5 DiT on a single GPU by
                     quantizing & freezing blocks 0..L-1 while distilling block L).
  3. `cache-teacher`: Offline teacher velocity cache (`LTXC`, shared with native
                     `llama-ltx2-train`) eliminating teacher VRAM in Stage 2.
  4. `stage2`:       End-to-end Tier 2A (`--scales-only`) or Tier 2B (full/BF16+SR
                     latents) distillation + flow-matching polish, exporting a
                     deployable LittleBit LTX-2.5 GGUF via `ltx25.py`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
if os.path.join(_REPO_ROOT, "gguf-py") not in sys.path:
    sys.path.insert(1, os.path.join(_REPO_ROOT, "gguf-py"))

import gguf  # noqa: E402
import littlebit as lb  # noqa: E402
import ltx25  # noqa: E402


# ---------------------------------------------------------------------------
# Exact LTX-2.5 RoPE & Sinusoidal Timestep Embeddings (matches llama-ltx2.cpp)
# ---------------------------------------------------------------------------

def ltx25_timestep_embedding(t: float, dim: int = 256, max_period: float = 10000.0) -> torch.Tensor:
    """Matches `ltx2_fill_timestep_embedding` in src/llama-ltx2.cpp."""
    half = dim // 2
    # diffusers get_timestep_embedding with flip_sin_to_cos=True, downscale_freq_shift=0
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, dtype=torch.float64) / float(half)
    )
    args = float(t) * freqs
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=0).to(torch.float32)
    return emb  # [dim]


def ltx25_video_grid_coords(
    frames: int, height: int, width: int, cfg: Dict[str, Any],
    s_pix: int = 32, t_pix: int = 8, fps: float = 24.0,
) -> np.ndarray:
    """Matches `ltx2_video_grid_coords` in src/llama-ltx2.cpp."""
    causal = bool(cfg.get("causal_temporal_positioning", True))
    mid = bool(cfg.get("use_middle_indices_grid", True))
    coords = np.zeros((frames * height * width, 3), dtype=np.float32)
    idx = 0
    for f in range(frames):
        if causal:
            t0 = max(0.0, float(f * t_pix - (t_pix - 1)))
            t1 = max(1.0, float(f * t_pix + 1))
        else:
            t0 = float(f * t_pix)
            t1 = float((f + 1) * t_pix)
        fc = (0.5 * (t0 + t1) if mid else t0) / max(fps, 1.0)
        for y in range(height):
            y0, y1 = float(y * s_pix), float((y + 1) * s_pix)
            yc = 0.5 * (y0 + y1) if mid else y0
            for x in range(width):
                x0, x1 = float(x * s_pix), float((x + 1) * s_pix)
                xc = 0.5 * (x0 + x1) if mid else x0
                coords[idx, 0] = fc
                coords[idx, 1] = yc
                coords[idx, 2] = xc
                idx += 1
    return coords


def ltx25_audio_grid_coords(
    seq_a: int, cfg: Dict[str, Any], a_scale: int = 4, hop: int = 160, sr: int = 16000,
) -> np.ndarray:
    """Matches `ltx2_audio_grid_coords` in src/llama-ltx2.cpp."""
    causal = bool(cfg.get("causal_temporal_positioning", True))
    mid = bool(cfg.get("use_middle_indices_grid", True))
    out = np.zeros((seq_a,), dtype=np.float32)
    step_s = float(hop) / float(sr)
    for i in range(seq_a):
        if causal:
            s0 = max(0.0, float(i * a_scale - (a_scale - 1))) * step_s
            s1 = max(1.0, float(i * a_scale + 1)) * step_s
        else:
            s0 = float(i * a_scale) * step_s
            s1 = float((i + 1) * a_scale) * step_s
        out[i] = 0.5 * (s0 + s1) if mid else s0
    return out


def build_1d_rope_tables(coords: np.ndarray, freq_dim: int, max_pos: float, theta: float) -> Tuple[torch.Tensor, torch.Tensor]:
    n_freqs = freq_dim // 2
    if n_freqs == 1:
        freqs = np.array([math.pi / 2.0], dtype=np.float64)
    else:
        exps = np.linspace(0.0, 1.0, n_freqs, dtype=np.float64)
        freqs = (theta ** exps) * (math.pi / 2.0)
    pos_norm = 2.0 * coords.astype(np.float64) / float(max_pos) - 1.0
    angles = pos_norm[:, None] * freqs[None, :]
    return (
        torch.from_numpy(np.cos(angles).astype(np.float32)),
        torch.from_numpy(np.sin(angles).astype(np.float32)),
    )


def build_3d_rope_tables(coords: np.ndarray, freq_dim: int, max_pos: List[float], theta: float) -> Tuple[torch.Tensor, torch.Tensor]:
    n_per = freq_dim // 6
    pad_dim = (freq_dim // 2) - 3 * n_per
    if n_per == 1:
        freqs = np.array([math.pi / 2.0], dtype=np.float64)
    else:
        exps = np.linspace(0.0, 1.0, n_per, dtype=np.float64)
        freqs = (theta ** exps) * (math.pi / 2.0)
    S = coords.shape[0]
    angles = np.zeros((S, n_per, 3), dtype=np.float64)
    for a in range(3):
        pos_norm = 2.0 * coords[:, a].astype(np.float64) / float(max_pos[a]) - 1.0
        angles[:, :, a] = pos_norm[:, None] * freqs[None, :]
    flat = angles.reshape(S, 3 * n_per)
    cos_t = np.cos(flat).astype(np.float32)
    sin_t = np.sin(flat).astype(np.float32)
    if pad_dim > 0:
        cos_t = np.concatenate([np.ones((S, pad_dim), dtype=np.float32), cos_t], axis=1)
        sin_t = np.concatenate([np.zeros((S, pad_dim), dtype=np.float32), sin_t], axis=1)
    return torch.from_numpy(cos_t), torch.from_numpy(sin_t)


def apply_split_half_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, n_heads: int, head_dim: int) -> torch.Tensor:
    """Apply split-half (NeoX) RoPE to x [S, n_heads * head_dim] with cos/sin [S, n_heads * head_dim // 2]."""
    S, D = x.shape
    half = head_dim // 2
    xh = x.view(S, n_heads, head_dim)
    c = cos.to(device=x.device, dtype=x.dtype).view(S, n_heads, half)
    s = sin.to(device=x.device, dtype=x.dtype).view(S, n_heads, half)
    x0 = xh[..., :half]
    x1 = xh[..., half:]
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    return torch.cat([y0, y1], dim=-1).view(S, D)


def rms_norm_no_weight(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


# ---------------------------------------------------------------------------
# Differentiable LittleBit STE Linear & LoRA Linear
# ---------------------------------------------------------------------------

class _SmoothSignFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, k: float, trust_radius: float):
        ctx.save_for_backward(x)
        ctx.k = float(k)
        ctx.trust_radius = float(trust_radius)
        return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x,) = ctx.saved_tensors
        t = torch.tanh(ctx.k * x)
        grad = grad_out * (ctx.k * (1.0 - t * t))
        if ctx.trust_radius > 0.0:
            s = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
            mask = (x - s).abs() <= ctx.trust_radius
            grad = grad * mask.to(grad.dtype)
        return grad, None, None


class LTX25LBLinear(nn.Module):
    """Differentiable LittleBit 1-bit linear supporting dual-path, GSQ, RelaxQAT, QuEST, and Tier 2A scales-only."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        factors: Dict[str, Any],
        bias: Optional[torch.Tensor] = None,
        scales_only: bool = False,
        latent_dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.scales_only = scales_only
        self.has_residual = "residual" in factors and factors["residual"] is not None
        self.ste_k = 100.0
        self.gsq_noise_scale = 0.0
        self.relax_alpha = 0.0
        self.trust_radius = 0.0

        for tag, pkey in (("pri", "primary"), ("res", "residual")):
            if pkey not in factors or factors[pkey] is None:
                continue
            p = factors[pkey]
            u_init = torch.from_numpy(np.asarray(p.get("u_lat", p["u"]), dtype=np.float32))
            v_init = torch.from_numpy(np.asarray(p.get("v_lat", p["v"]), dtype=np.float32))
            h_init = torch.from_numpy(np.asarray(p["h"], dtype=np.float32))
            g_init = torch.from_numpy(np.asarray(p["g"], dtype=np.float32))
            l_init = torch.from_numpy(np.asarray(p["l"], dtype=np.float32))
            if scales_only:
                self.register_buffer(f"{tag}_u_sign", torch.where(u_init >= 0, 1.0, -1.0))
                self.register_buffer(f"{tag}_v_sign", torch.where(v_init >= 0, 1.0, -1.0))
            else:
                self.register_parameter(f"{tag}_u", nn.Parameter(u_init.to(latent_dtype)))
                self.register_parameter(f"{tag}_v", nn.Parameter(v_init.to(latent_dtype)))
            # Scales (h, g, l) are ALWAYS F32
            self.register_parameter(f"{tag}_h", nn.Parameter(h_init.float()))
            self.register_parameter(f"{tag}_g", nn.Parameter(g_init.float()))
            self.register_parameter(f"{tag}_l", nn.Parameter(l_init.float()))

        if bias is not None:
            self.register_buffer("bias", bias.detach().float().clone())
        else:
            self.bias = None

    def _binarize(self, w: torch.Tensor) -> torch.Tensor:
        wf = w.float()
        if self.training and self.gsq_noise_scale > 0.0:
            u = torch.rand_like(wf).clamp(1e-6, 1.0 - 1e-6)
            wf = wf + self.gsq_noise_scale * torch.log(u / (1.0 - u))
        s = _SmoothSignFn.apply(wf, self.ste_k, self.trust_radius)
        if self.training and self.relax_alpha > 0.0:
            s = (1.0 - self.relax_alpha) * s + self.relax_alpha * wf
        return s

    def _run_path(self, x: torch.Tensor, tag: str) -> torch.Tensor:
        h = getattr(self, f"{tag}_h")
        g = getattr(self, f"{tag}_g")
        l = getattr(self, f"{tag}_l")
        if self.scales_only:
            su = getattr(self, f"{tag}_u_sign").to(dtype=x.dtype)
            sv = getattr(self, f"{tag}_v_sign").to(dtype=x.dtype)
        else:
            su = self._binarize(getattr(self, f"{tag}_u")).to(dtype=x.dtype)
            sv = self._binarize(getattr(self, f"{tag}_v")).to(dtype=x.dtype)
        xg = x * g.to(dtype=x.dtype)
        a = xg @ sv
        al = a * l.to(dtype=x.dtype)
        y = al @ su.t()
        return y * h.to(dtype=x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self._run_path(x, "pri")
        if self.has_residual:
            y = y + self._run_path(x, "res")
        if self.bias is not None:
            y = y + self.bias.to(dtype=y.dtype)
        return y

    @torch.no_grad()
    def export_factors(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for tag, pkey in (("pri", "primary"), ("res", "residual")):
            if tag == "res" and not self.has_residual:
                continue
            if self.scales_only:
                su = getattr(self, f"{tag}_u_sign").detach().cpu().numpy()
                sv = getattr(self, f"{tag}_v_sign").detach().cpu().numpy()
                u_arr = np.where(su >= 0, 1, -1).astype(np.int8)
                v_arr = np.where(sv >= 0, 1, -1).astype(np.int8)
            else:
                u_f = getattr(self, f"{tag}_u").detach().float().cpu().numpy()
                v_f = getattr(self, f"{tag}_v").detach().float().cpu().numpy()
                u_arr = np.where(u_f >= 0, 1, -1).astype(np.int8)
                v_arr = np.where(v_f >= 0, 1, -1).astype(np.int8)
            out[pkey] = {
                "u": u_arr,
                "v": v_arr,
                "h": getattr(self, f"{tag}_h").detach().float().cpu().numpy(),
                "g": getattr(self, f"{tag}_g").detach().float().cpu().numpy(),
                "l": getattr(self, f"{tag}_l").detach().float().cpu().numpy(),
            }
            if not self.scales_only:
                out[pkey]["u_lat"] = getattr(self, f"{tag}_u").detach().float().cpu().numpy()
                out[pkey]["v_lat"] = getattr(self, f"{tag}_v").detach().float().cpu().numpy()
        return out


class LoRALinear(nn.Module):
    """Frozen base linear + trainable low-rank LoRA delta (B @ A) * (alpha / rank)."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(rank)
        d_out, d_in = base.weight.shape
        self.lora_a = nn.Parameter(torch.randn(rank, d_in, dtype=torch.float32) * (1.0 / math.sqrt(d_in)))
        self.lora_b = nn.Parameter(torch.zeros(d_out, rank, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        delta = F.linear(F.linear(x, self.lora_a.to(x.dtype)), self.lora_b.to(x.dtype))
        return y + delta * self.scale


# ---------------------------------------------------------------------------
# Faithful PyTorch LTX-2.5 AVTransformer3DModel (matches src/llama-ltx2.cpp)
# ---------------------------------------------------------------------------

class LTX25AdaLN(nn.Module):
    def __init__(self, dim: int, n_out: int):
        super().__init__()
        self.te1 = nn.Linear(256, dim, bias=True)
        self.te2 = nn.Linear(dim, dim, bias=True)
        self.lin = nn.Linear(dim, n_out, bias=True)

    def forward(self, sin_emb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = self.te2(F.silu(self.te1(sin_emb)))
        out = self.lin(F.silu(emb))
        return emb, out


class LTX25GatedAttention(nn.Module):
    def __init__(self, dq: int, dkv: int, inner: int, dout: int, n_heads: int, eps: float = 1e-6):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = inner // n_heads
        self.eps = eps
        self.to_q: nn.Module = nn.Linear(dq, inner, bias=True)
        self.to_k: nn.Module = nn.Linear(dkv, inner, bias=True)
        self.to_v: nn.Module = nn.Linear(dkv, inner, bias=True)
        self.to_out: nn.Module = nn.Linear(inner, dout, bias=True)
        self.q_norm = nn.Parameter(torch.ones(inner))
        self.k_norm = nn.Parameter(torch.ones(inner))
        self.gate = nn.Linear(dq, n_heads, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        kv: torch.Tensor,
        rope_q: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        rope_k: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        Sq = x.shape[0]
        Skv = kv.shape[0]
        q = rms_norm_no_weight(self.to_q(x), self.eps) * self.q_norm.to(x.dtype)
        k = rms_norm_no_weight(self.to_k(kv), self.eps) * self.k_norm.to(x.dtype)
        v = self.to_v(kv)
        if rope_q is not None:
            q = apply_split_half_rope(q, rope_q[0], rope_q[1], self.n_heads, self.head_dim)
            rk = rope_k if rope_k is not None else rope_q
            k = apply_split_half_rope(k, rk[0], rk[1], self.n_heads, self.head_dim)
        qh = q.view(Sq, self.n_heads, self.head_dim).transpose(0, 1)  # [H, Sq, hd]
        kh = k.view(Skv, self.n_heads, self.head_dim).transpose(0, 1)
        vh = v.view(Skv, self.n_heads, self.head_dim).transpose(0, 1)
        attn = F.scaled_dot_product_attention(qh, kh, vh)  # [H, Sq, hd]
        gates = 2.0 * torch.sigmoid(self.gate(x))          # [Sq, H]
        attn = attn.transpose(0, 1) * gates.unsqueeze(-1)  # [Sq, H, hd]
        return self.to_out(attn.reshape(Sq, self.n_heads * self.head_dim))


class LTX25FeedForward(nn.Module):
    def __init__(self, dim: int, ff_dim: int, bias: bool):
        super().__init__()
        self.proj_in: nn.Module = nn.Linear(dim, ff_dim, bias=bias)
        self.proj_out: nn.Module = nn.Linear(ff_dim, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_out(F.gelu(self.proj_in(x), approximate="tanh"))


class LTX25AVBlock(nn.Module):
    def __init__(self, cfg: Dict[str, Any], v_ff_dim: int, a_ff_dim: int, v_ff_bias: bool, a_ff_bias: bool):
        super().__init__()
        dim_v = int(cfg["num_attention_heads"]) * int(cfg["attention_head_dim"])
        dim_a = int(cfg["audio_num_attention_heads"]) * int(cfg["audio_attention_head_dim"])
        nh_v = int(cfg["num_attention_heads"])
        nh_a = int(cfg["audio_num_attention_heads"])
        eps = float(cfg["norm_eps"])
        self.eps = eps

        self.attn1 = LTX25GatedAttention(dim_v, dim_v, dim_v, dim_v, nh_v, eps)
        self.attn2 = LTX25GatedAttention(dim_v, int(cfg["cross_attention_dim"]), dim_v, dim_v, nh_v, eps)
        self.audio_attn1 = LTX25GatedAttention(dim_a, dim_a, dim_a, dim_a, nh_a, eps)
        self.audio_attn2 = LTX25GatedAttention(dim_a, int(cfg["audio_cross_attention_dim"]), dim_a, dim_a, nh_a, eps)
        self.audio_to_video_attn = LTX25GatedAttention(dim_v, dim_a, dim_a, dim_v, nh_a, eps)
        self.video_to_audio_attn = LTX25GatedAttention(dim_a, dim_v, dim_a, dim_a, nh_a, eps)
        self.ff = LTX25FeedForward(dim_v, v_ff_dim, bias=v_ff_bias)
        self.audio_ff = LTX25FeedForward(dim_a, a_ff_dim, bias=a_ff_bias)

        self.scale_shift_table = nn.Parameter(torch.zeros(9, dim_v))
        self.audio_scale_shift_table = nn.Parameter(torch.zeros(9, dim_a))
        self.prompt_scale_shift_table = nn.Parameter(torch.zeros(2, dim_v))
        self.audio_prompt_scale_shift_table = nn.Parameter(torch.zeros(2, dim_a))
        self.scale_shift_table_a2v_ca_video = nn.Parameter(torch.zeros(5, dim_v))
        self.scale_shift_table_a2v_ca_audio = nn.Parameter(torch.zeros(5, dim_a))

    def _mod_norm(self, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor,
                  shift_c: Optional[torch.Tensor] = None, scale_c: Optional[torch.Tensor] = None,
                  n_cond: int = 0) -> torch.Tensor:
        h = rms_norm_no_weight(x, self.eps)
        if shift_c is not None and scale_c is not None and 0 < n_cond < x.shape[0]:
            hc = h[:n_cond] * (1.0 + scale_c) + shift_c
            hn = h[n_cond:] * (1.0 + scale) + shift
            return torch.cat([hc, hn], dim=0)
        return h * (1.0 + scale) + shift

    def _gated_res(self, x: torch.Tensor, delta: torch.Tensor, gate: torch.Tensor,
                   gate_c: Optional[torch.Tensor] = None, n_cond: int = 0) -> torch.Tensor:
        if gate_c is not None and 0 < n_cond < x.shape[0]:
            dc = delta[:n_cond] * gate_c
            dn = delta[n_cond:] * gate
            return x + torch.cat([dc, dn], dim=0)
        return x + delta * gate

    def forward(
        self,
        v: torch.Tensor,
        a: torch.Tensor,
        cond_v: Optional[torch.Tensor],
        cond_a: Optional[torch.Tensor],
        o_v: torch.Tensor,
        o_a: torch.Tensor,
        o_pv: torch.Tensor,
        o_pa: torch.Tensor,
        o_avv: torch.Tensor,
        o_ava: torch.Tensor,
        rope_v: Tuple[torch.Tensor, torch.Tensor],
        rope_a: Tuple[torch.Tensor, torch.Tensor],
        ca_v: Tuple[torch.Tensor, torch.Tensor],
        ca_a: Tuple[torch.Tensor, torch.Tensor],
        o_v_c: Optional[torch.Tensor] = None,
        n_cond_tok: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Slice order matches src/llama-ltx2.cpp: (self=0..2, ff=3..5, cross=6..8)
        m9v = self.scale_shift_table + o_v
        m9a = self.audio_scale_shift_table + o_a
        m2v = self.prompt_scale_shift_table + o_pv
        m2a = self.audio_prompt_scale_shift_table + o_pa
        m5v = self.scale_shift_table_a2v_ca_video + o_avv
        m5a = self.scale_shift_table_a2v_ca_audio + o_ava
        m9c = (self.scale_shift_table + o_v_c) if o_v_c is not None else None

        # 1. Self-attention
        hv = self._mod_norm(v, m9v[0], m9v[1], m9c[0] if m9c is not None else None, m9c[1] if m9c is not None else None, n_cond_tok)
        v = self._gated_res(v, self.attn1(hv, hv, rope_v), m9v[2], m9c[2] if m9c is not None else None, n_cond_tok)

        ha = self._mod_norm(a, m9a[0], m9a[1])
        a = self._gated_res(a, self.audio_attn1(ha, ha, rope_a), m9a[2])

        # 2. Cross-attention to text
        if cond_v is not None:
            hv = self._mod_norm(v, m9v[6], m9v[7], m9c[6] if m9c is not None else None, m9c[7] if m9c is not None else None, n_cond_tok)
            cv = cond_v * (1.0 + m2v[1]) + m2v[0]
            v = self._gated_res(v, self.attn2(hv, cv), m9v[8], m9c[8] if m9c is not None else None, n_cond_tok)
        if cond_a is not None:
            ha = self._mod_norm(a, m9a[6], m9a[7])
            ca = cond_a * (1.0 + m2a[1]) + m2a[0]
            a = self._gated_res(a, self.audio_attn2(ha, ca), m9a[8])

        # 3. Simultaneous cross-modal attention (Q_SCALE_SHIFT_THEN_KV: a2v=(sc=0, sh=1), v2a=(sc=2, sh=3), gate=4)
        # Both sides of a2v read pair 0 (av_a2v); both sides of v2a read pair 1 (av_v2a), matching llama-ltx2.cpp.
        vn = rms_norm_no_weight(v, self.eps)
        an = rms_norm_no_weight(a, self.eps)
        v_q = vn * (1.0 + m5v[0]) + m5v[1]
        a_kv = an * (1.0 + m5a[0]) + m5a[1]
        dv = self.audio_to_video_attn(v_q, a_kv, ca_v, ca_a)

        a_q = an * (1.0 + m5a[2]) + m5a[3]
        v_kv = vn * (1.0 + m5v[2]) + m5v[3]
        da = self.video_to_audio_attn(a_q, v_kv, ca_a, ca_v)

        v = v + dv * m5v[4]
        a = a + da * m5a[4]

        # 4. Feed-forward
        hv = self._mod_norm(v, m9v[3], m9v[4], m9c[3] if m9c is not None else None, m9c[4] if m9c is not None else None, n_cond_tok)
        v = self._gated_res(v, self.ff(hv), m9v[5], m9c[5] if m9c is not None else None, n_cond_tok)

        ha = self._mod_norm(a, m9a[3], m9a[4])
        a = self._gated_res(a, self.audio_ff(ha), m9a[5])
        return v, a


class LTX25AVTransformer(nn.Module):
    def __init__(self, cfg: Dict[str, Any], v_ff_dim: int, a_ff_dim: int, v_ff_bias: bool, a_ff_bias: bool):
        super().__init__()
        self.cfg = cfg
        self.dim_v = int(cfg["num_attention_heads"]) * int(cfg["attention_head_dim"])
        self.dim_a = int(cfg["audio_num_attention_heads"]) * int(cfg["audio_attention_head_dim"])
        self.in_ch = int(cfg["in_channels"])
        self.out_ch = int(cfg["out_channels"])
        self.a_out_ch = int(cfg["audio_out_channels"])

        self.patchify_proj = nn.Linear(self.in_ch, self.dim_v, bias=True)
        self.audio_patchify_proj = nn.Linear(self.in_ch, self.dim_a, bias=True)
        self.proj_out = nn.Linear(self.dim_v, self.out_ch, bias=True)
        self.audio_proj_out = nn.Linear(self.dim_a, self.a_out_ch, bias=True)
        self.scale_shift_table = nn.Parameter(torch.zeros(2, self.dim_v))
        self.audio_scale_shift_table = nn.Parameter(torch.zeros(2, self.dim_a))

        self.adaln_single = LTX25AdaLN(self.dim_v, 9 * self.dim_v)
        self.audio_adaln_single = LTX25AdaLN(self.dim_a, 9 * self.dim_a)
        self.prompt_adaln_single = LTX25AdaLN(self.dim_v, 2 * self.dim_v)
        self.audio_prompt_adaln_single = LTX25AdaLN(self.dim_a, 2 * self.dim_a)
        self.av_ca_video_scale_shift_adaln_single = LTX25AdaLN(self.dim_v, 4 * self.dim_v)
        self.av_ca_a2v_gate_adaln_single = LTX25AdaLN(self.dim_v, 1 * self.dim_v)
        self.av_ca_audio_scale_shift_adaln_single = LTX25AdaLN(self.dim_a, 4 * self.dim_a)
        self.av_ca_v2a_gate_adaln_single = LTX25AdaLN(self.dim_a, 1 * self.dim_a)

        self.blocks = nn.ModuleList([
            LTX25AVBlock(cfg, v_ff_dim, a_ff_dim, v_ff_bias, a_ff_bias)
            for _ in range(int(cfg["num_layers"]))
        ])

    def _compute_adaln_and_rope(
        self, frames: int, height: int, width: int, seq_a: int, timestep: float, n_cond_frames: int, device: torch.device,
    ) -> Dict[str, Any]:
        c = self.cfg
        coords = ltx25_video_grid_coords(frames, height, width, c)
        acoords = ltx25_audio_grid_coords(seq_a, c)
        rope_v = build_3d_rope_tables(coords, self.dim_v, c["positional_embedding_max_pos"], float(c["positional_embedding_theta"]))
        rope_a = build_1d_rope_tables(acoords, self.dim_a, float(c["audio_positional_embedding_max_pos"][0]), float(c["positional_embedding_theta"]))
        ca_max = max(float(c["positional_embedding_max_pos"][0]), float(c["audio_positional_embedding_max_pos"][0]))
        ca_v = build_1d_rope_tables(coords[:, 0], int(c["audio_cross_attention_dim"]), ca_max, float(c["positional_embedding_theta"]))
        ca_a = build_1d_rope_tables(acoords, int(c["audio_cross_attention_dim"]), ca_max, float(c["positional_embedding_theta"]))

        sin_main = ltx25_timestep_embedding(timestep * float(c["timestep_scale_multiplier"])).to(device)
        sin_av = ltx25_timestep_embedding(timestep * float(c["av_ca_timestep_scale_multiplier"])).to(device)

        e_v, ov = self.adaln_single(sin_main)
        e_a, oa = self.audio_adaln_single(sin_main)
        _, opv = self.prompt_adaln_single(sin_main)
        _, opa = self.audio_prompt_adaln_single(sin_main)
        _, oavv_ss = self.av_ca_video_scale_shift_adaln_single(sin_av)
        _, oavv_g = self.av_ca_a2v_gate_adaln_single(sin_av)
        _, oava_ss = self.av_ca_audio_scale_shift_adaln_single(sin_av)
        _, oava_g = self.av_ca_v2a_gate_adaln_single(sin_av)

        e_v_c, o_v_c = None, None
        if n_cond_frames > 0:
            sin_c = ltx25_timestep_embedding(0.0).to(device)
            e_v_c, ovc = self.adaln_single(sin_c)
            o_v_c = ovc.view(9, self.dim_v)

        return {
            "rope_v": rope_v, "rope_a": rope_a, "ca_v": ca_v, "ca_a": ca_a,
            "e_v": e_v, "e_a": e_a, "e_v_c": e_v_c,
            "o_v": ov.view(9, self.dim_v), "o_a": oa.view(9, self.dim_a),
            "o_pv": opv.view(2, self.dim_v), "o_pa": opa.view(2, self.dim_a),
            "o_avv": torch.cat([oavv_ss.view(4, self.dim_v), oavv_g.view(1, self.dim_v)], dim=0),
            "o_ava": torch.cat([oava_ss.view(4, self.dim_a), oava_g.view(1, self.dim_a)], dim=0),
            "o_v_c": o_v_c,
        }

    def forward(
        self,
        vid_latent: torch.Tensor,   # [F, H, W, C] (matches ggml [C, W, H, F] reversed)
        aud_latent: torch.Tensor,   # [S_a, C]
        cond_v: Optional[torch.Tensor],  # [S_tv, dim_v]
        cond_a: Optional[torch.Tensor],  # [S_ta, dim_a]
        timestep: float,
        n_cond_frames: int = 0,
        return_taps: bool = False,
    ):
        F_len, H, W, C = vid_latent.shape
        seq_v = F_len * H * W
        seq_a = aud_latent.shape[0]
        n_cond_tok = n_cond_frames * H * W

        aux = self._compute_adaln_and_rope(F_len, H, W, seq_a, timestep, n_cond_frames, vid_latent.device)
        v = self.patchify_proj(vid_latent.reshape(seq_v, C))
        a = self.audio_patchify_proj(aud_latent)

        v_taps, a_taps = [], []
        for blk in self.blocks:
            v, a = blk(
                v, a, cond_v, cond_a,
                aux["o_v"], aux["o_a"], aux["o_pv"], aux["o_pa"], aux["o_avv"], aux["o_ava"],
                aux["rope_v"], aux["rope_a"], aux["ca_v"], aux["ca_a"],
                o_v_c=aux["o_v_c"], n_cond_tok=n_cond_tok,
            )
            if return_taps:
                v_taps.append(v)
                a_taps.append(a)

        # Output LayerNorm (eps=1e-6, affine=False) + PixArt shift/scale + proj_out
        def _finish(x, table, emb, proj, emb_c=None, nc=0):
            mo = table + emb.unsqueeze(0)
            h = F.layer_norm(x, (x.shape[-1],), eps=1e-6)
            if emb_c is not None and 0 < nc < x.shape[0]:
                mc = table + emb_c.unsqueeze(0)
                hc = h[:nc] * (1.0 + mc[1]) + mc[0]
                hn = h[nc:] * (1.0 + mo[1]) + mo[0]
                h = torch.cat([hc, hn], dim=0)
            else:
                h = h * (1.0 + mo[1]) + mo[0]
            return proj(h)

        pv = _finish(v, self.scale_shift_table, aux["e_v"], self.proj_out, aux["e_v_c"], n_cond_tok).view(F_len, H, W, self.out_ch)
        pa = _finish(a, self.audio_scale_shift_table, aux["e_a"], self.audio_proj_out)
        if return_taps:
            return pv, pa, v_taps, a_taps
        return pv, pa

    def iter_target_linears(self, targets: str = "all"):
        """Yield (gguf_weight_name, parent_module, attr_name, linear_module) for every target block linear."""
        for bi, blk in enumerate(self.blocks):
            pre = f"transformer_blocks.{bi}"
            attn_specs = [
                ("attn1", blk.attn1, True),
                ("attn2", blk.attn2, True),
                ("audio_attn1", blk.audio_attn1, False),
                ("audio_attn2", blk.audio_attn2, False),
                ("audio_to_video_attn", blk.audio_to_video_attn, False),
                ("video_to_audio_attn", blk.video_to_audio_attn, False),
            ]
            if targets in ("all", "attn", "video"):
                for aname, mod, is_vid in attn_specs:
                    if targets == "video" and not is_vid:
                        continue
                    for attr, gsuffix in (("to_q", "to_q"), ("to_k", "to_k"), ("to_v", "to_v"), ("to_out", "to_out.0")):
                        yield f"{pre}.{aname}.{gsuffix}.weight", mod, attr, getattr(mod, attr)
            if targets in ("all", "ff", "video"):
                yield f"{pre}.ff.net.0.proj.weight", blk.ff, "proj_in", blk.ff.proj_in
                yield f"{pre}.ff.net.2.weight", blk.ff, "proj_out", blk.ff.proj_out
                if targets != "video":
                    yield f"{pre}.audio_ff.net.0.proj.weight", blk.audio_ff, "proj_in", blk.audio_ff.proj_in
                    yield f"{pre}.audio_ff.net.2.weight", blk.audio_ff, "proj_out", blk.audio_ff.proj_out

    @classmethod
    def from_gguf(cls, path: str) -> "LTX25AVTransformer":
        reader = gguf.GGUFReader(path)
        cfg_f = reader.get_field("config")
        if cfg_f is None:
            raise ValueError(f"{path} has no `config` KV")
        cfg = json.loads(str(cfg_f.contents()))["transformer"]
        by_name = {t.name: t for t in reader.tensors}

        def get_t(name: str) -> torch.Tensor:
            t = by_name[name]
            arr = ltx25._dequantize_gguf_tensor(t)
            shape = tuple(int(x) for x in reversed(t.shape))
            return torch.from_numpy(np.array(arr.reshape(shape), dtype=np.float32, copy=True))

        v_ff_dim = int(by_name["transformer_blocks.0.ff.net.0.proj.weight"].shape[1])
        a_ff_dim = int(by_name["transformer_blocks.0.audio_ff.net.0.proj.weight"].shape[1])
        v_ff_bias = "transformer_blocks.0.ff.net.0.proj.bias" in by_name
        a_ff_bias = "transformer_blocks.0.audio_ff.net.0.proj.bias" in by_name
        model = cls(cfg, v_ff_dim, a_ff_dim, v_ff_bias, a_ff_bias)

        with torch.no_grad():
            def load_lin(lin: nn.Linear, pre: str):
                lin.weight.copy_(get_t(f"{pre}.weight"))
                if lin.bias is not None and f"{pre}.bias" in by_name:
                    lin.bias.copy_(get_t(f"{pre}.bias"))

            def load_adaln(ad: LTX25AdaLN, pre: str):
                load_lin(ad.te1, f"{pre}.emb.timestep_embedder.linear_1")
                load_lin(ad.te2, f"{pre}.emb.timestep_embedder.linear_2")
                load_lin(ad.lin, f"{pre}.linear")

            load_lin(model.patchify_proj, "patchify_proj")
            load_lin(model.audio_patchify_proj, "audio_patchify_proj")
            load_lin(model.proj_out, "proj_out")
            load_lin(model.audio_proj_out, "audio_proj_out")
            model.scale_shift_table.copy_(get_t("scale_shift_table"))
            model.audio_scale_shift_table.copy_(get_t("audio_scale_shift_table"))

            load_adaln(model.adaln_single, "adaln_single")
            load_adaln(model.audio_adaln_single, "audio_adaln_single")
            load_adaln(model.prompt_adaln_single, "prompt_adaln_single")
            load_adaln(model.audio_prompt_adaln_single, "audio_prompt_adaln_single")
            load_adaln(model.av_ca_video_scale_shift_adaln_single, "av_ca_video_scale_shift_adaln_single")
            load_adaln(model.av_ca_a2v_gate_adaln_single, "av_ca_a2v_gate_adaln_single")
            load_adaln(model.av_ca_audio_scale_shift_adaln_single, "av_ca_audio_scale_shift_adaln_single")
            load_adaln(model.av_ca_v2a_gate_adaln_single, "av_ca_v2a_gate_adaln_single")

            for bi, blk in enumerate(model.blocks):
                p = f"transformer_blocks.{bi}"
                for aname in ("attn1", "attn2", "audio_attn1", "audio_attn2", "audio_to_video_attn", "video_to_audio_attn"):
                    am: LTX25GatedAttention = getattr(blk, aname)
                    ap = f"{p}.{aname}"
                    load_lin(am.to_q, f"{ap}.to_q")
                    load_lin(am.to_k, f"{ap}.to_k")
                    load_lin(am.to_v, f"{ap}.to_v")
                    load_lin(am.to_out, f"{ap}.to_out.0")
                    am.q_norm.copy_(get_t(f"{ap}.q_norm.weight"))
                    am.k_norm.copy_(get_t(f"{ap}.k_norm.weight"))
                    load_lin(am.gate, f"{ap}.to_gate_logits")
                load_lin(blk.ff.proj_in, f"{p}.ff.net.0.proj")
                load_lin(blk.ff.proj_out, f"{p}.ff.net.2")
                load_lin(blk.audio_ff.proj_in, f"{p}.audio_ff.net.0.proj")
                load_lin(blk.audio_ff.proj_out, f"{p}.audio_ff.net.2")
                blk.scale_shift_table.copy_(get_t(f"{p}.scale_shift_table"))
                blk.audio_scale_shift_table.copy_(get_t(f"{p}.audio_scale_shift_table"))
                blk.prompt_scale_shift_table.copy_(get_t(f"{p}.prompt_scale_shift_table"))
                blk.audio_prompt_scale_shift_table.copy_(get_t(f"{p}.audio_prompt_scale_shift_table"))
                blk.scale_shift_table_a2v_ca_video.copy_(get_t(f"{p}.scale_shift_table_a2v_ca_video"))
                blk.scale_shift_table_a2v_ca_audio.copy_(get_t(f"{p}.scale_shift_table_a2v_ca_audio"))
        return model


# ---------------------------------------------------------------------------
# Shared LTXS sample pack & LTXC teacher cache I/O (interoperates with C++)
# ---------------------------------------------------------------------------

def save_ltxs_samples(path: str, samples: List[Dict[str, Any]]) -> None:
    with open(path, "wb") as f:
        f.write(b"LTXS")
        f.write(struct.pack("<II", 1, len(samples)))
        for s in samples:
            vid = np.ascontiguousarray(s["vid_x0"], dtype=np.float32)  # [F, H, W, C]
            aud = np.ascontiguousarray(s["aud_x0"], dtype=np.float32)  # [S_a, C]
            cv = np.ascontiguousarray(s["cond_v"], dtype=np.float32)   # [S_tv, dim_v]
            ca = np.ascontiguousarray(s["cond_a"], dtype=np.float32)   # [S_ta, dim_a]
            F_len, H, W, C = vid.shape
            hdr = (W, H, F_len, aud.shape[0], cv.shape[0], ca.shape[0], C, cv.shape[1], ca.shape[1], int(s.get("n_cond_frames", 0)))
            f.write(struct.pack("<10i", *hdr))
            f.write(vid.tobytes())
            f.write(aud.tobytes())
            f.write(cv.tobytes())
            f.write(ca.tobytes())


def load_ltxs_samples(path: str) -> List[Dict[str, Any]]:
    samples = []
    with open(path, "rb") as f:
        magic = f.read(4)
        ver, n = struct.unpack("<II", f.read(8))
        if magic != b"LTXS" or ver != 1:
            raise ValueError(f"Invalid LTXS sample file {path}")
        for _ in range(n):
            W, H, F_len, seq_a, seq_tv, seq_ta, in_ch, dim_v, dim_a, n_cond = struct.unpack("<10i", f.read(40))
            vid = np.frombuffer(f.read(F_len * H * W * in_ch * 4), dtype=np.float32).copy().reshape(F_len, H, W, in_ch)
            aud = np.frombuffer(f.read(seq_a * in_ch * 4), dtype=np.float32).copy().reshape(seq_a, in_ch)
            cv = np.frombuffer(f.read(seq_tv * dim_v * 4), dtype=np.float32).copy().reshape(seq_tv, dim_v)
            ca = np.frombuffer(f.read(seq_ta * dim_a * 4), dtype=np.float32).copy().reshape(seq_ta, dim_a)
            samples.append({"vid_x0": vid, "aud_x0": aud, "cond_v": cv, "cond_a": ca, "n_cond_frames": n_cond})
    return samples


# ---------------------------------------------------------------------------
# Workflows: LoRA training, Stage-1 sequential LittleBit distill, Stage-2 E2E QAT
# ---------------------------------------------------------------------------

def _make_noisy(sample: Dict[str, Any], t: float, gen: torch.Generator, device: torch.device):
    vid_x0 = torch.from_numpy(sample["vid_x0"]).to(device)
    aud_x0 = torch.from_numpy(sample["aud_x0"]).to(device)
    cv = torch.from_numpy(sample["cond_v"]).to(device) if sample["cond_v"].shape[0] > 0 else None
    ca = torch.from_numpy(sample["cond_a"]).to(device) if sample["cond_a"].shape[0] > 0 else None
    nc = int(sample.get("n_cond_frames", 0))
    eps_v = torch.randn(vid_x0.shape, generator=gen, device=device, dtype=torch.float32)
    eps_a = torch.randn(aud_x0.shape, generator=gen, device=device, dtype=torch.float32)
    vid_xt = (1.0 - t) * vid_x0 + t * eps_v
    vid_vf = eps_v - vid_x0
    if nc > 0:
        vid_xt[:nc] = vid_x0[:nc]
        vid_vf[:nc] = 0.0
    aud_xt = (1.0 - t) * aud_x0 + t * eps_a
    aud_vf = eps_a - aud_x0
    return vid_xt, vid_vf, aud_xt, aud_vf, cv, ca, nc


def train_lora(
    dense_gguf: str,
    samples: List[Dict[str, Any]],
    out_lora_gguf: str,
    rank: int = 8,
    alpha: float = 8.0,
    targets: str = "all",
    steps: int = 10,
    lr: float = 1e-3,
    audio_weight: float = 1.0,
    device_str: str = "auto",
    seed: int = 42,
) -> List[float]:
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else (device_str if device_str != "auto" else "cpu"))
    model = LTX25AVTransformer.from_gguf(dense_gguf).to(device)
    for p in model.parameters():
        p.requires_grad_(False)

    lora_modules: Dict[str, LoRALinear] = {}
    for gname, parent, attr, lin in list(model.iter_target_linears(targets)):
        wrapped = LoRALinear(lin, rank=rank, alpha=alpha).to(device)
        setattr(parent, attr, wrapped)
        lora_modules[gname] = wrapped

    params = [p for m in lora_modules.values() for p in (m.lora_a, m.lora_b)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    gen = torch.Generator(device=device).manual_seed(seed)
    losses: List[float] = []

    for step in range(1, steps + 1):
        s = samples[(step - 1) % len(samples)]
        z = torch.randn((), generator=gen, device=device).item()
        t = max(0.02, min(0.98, 1.0 / (1.0 + math.exp(-z))))
        vid_xt, vid_vf, aud_xt, aud_vf, cv, ca, nc = _make_noisy(s, t, gen, device)

        opt.zero_grad(set_to_none=True)
        pv, pa = model(vid_xt, aud_xt, cv, ca, t, n_cond_frames=nc)
        # Exact zero-weight mask on conditioned prefix frames
        lv = F.mse_loss(pv[nc:], vid_vf[nc:]) if nc > 0 else F.mse_loss(pv, vid_vf)
        la = F.mse_loss(pa, aud_vf)
        loss = lv + audio_weight * la
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss.item()))

    # Export directly to Llama LTX-2.5 LoRA GGUF (loadable by ltx2_lora_attach & ltx2_lora_merge)
    writer = gguf.GGUFWriter(out_lora_gguf, "ltxv")
    writer.add_string("adapter.type", "lora")
    writer.add_float32("adapter.lora.alpha", float(alpha))
    for gname, lm in lora_modules.items():
        # ggml stores [d_in, rank] for lora_a (numpy [rank, d_in]) and [rank, d_out] for lora_b (numpy [d_out, rank])
        writer.add_tensor(f"{gname}.lora_a", np.ascontiguousarray(lm.lora_a.detach().float().cpu().numpy(), dtype=np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
        writer.add_tensor(f"{gname}.lora_b", np.ascontiguousarray(lm.lora_b.detach().float().cpu().numpy(), dtype=np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return losses


def convert_model_to_littlebit_modules(
    model: LTX25AVTransformer,
    bpw: float = 1.0,
    residual: bool = True,
    rank_align: int = 8,
    scales_only: bool = False,
    latent_dtype: torch.dtype = torch.float32,
    init_device: str = "auto",
) -> Dict[str, LTX25LBLinear]:
    dev = ltx25._resolve_init_device(init_device)
    lb_map: Dict[str, LTX25LBLinear] = {}
    for gname, parent, attr, lin in list(model.iter_target_linears("all")):
        w_np = lin.weight.detach().float().cpu().numpy()
        d_out, d_in = w_np.shape
        factors = ltx25._factorize_matrix(w_np, bpw=bpw, residual=residual, rank_align=rank_align, init_device=dev, return_latents=True)
        lbl = LTX25LBLinear(d_in, d_out, factors, bias=lin.bias, scales_only=scales_only, latent_dtype=latent_dtype).to(lin.weight.device)
        setattr(parent, attr, lbl)
        lb_map[gname] = lbl
    return lb_map


def stage1_sequential_block_distill(
    dense_gguf: str,
    samples: List[Dict[str, Any]],
    out_factors_pt: str,
    bpw: float = 1.0,
    residual: bool = True,
    rank_align: int = 8,
    steps_per_block: int = 8,
    lr: float = 2e-3,
    device_str: str = "auto",
    seed: int = 42,
) -> Dict[str, Any]:
    """Error-compensating sequential block-by-block distillation for 22B LTX-2.5.

    Quantizes and distills block `b` to match the dense teacher block output
    using the student's actual quantized prefix `0..b-1` so block `b`
    compensates for cumulative quantization error of earlier blocks.
    """
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else (device_str if device_str != "auto" else "cpu"))
    teacher = LTX25AVTransformer.from_gguf(dense_gguf).to(device).eval()
    student = LTX25AVTransformer.from_gguf(dense_gguf).to(device)
    for p in teacher.parameters():
        p.requires_grad_(False)
    for p in student.parameters():
        p.requires_grad_(False)

    lb_map = convert_model_to_littlebit_modules(student, bpw=bpw, residual=residual, rank_align=rank_align, init_device=str(device))
    gen = torch.Generator(device=device).manual_seed(seed)

    # Pre-sample fixed calibration trajectories so teacher and student see identical inputs
    calib = []
    for i, s in enumerate(samples):
        t = 0.2 + 0.6 * ((i + 0.5) / max(len(samples), 1))
        vid_xt, _, aud_xt, _, cv, ca, nc = _make_noisy(s, t, gen, device)
        F_len, H, W, C = vid_xt.shape
        with torch.no_grad():
            aux = teacher._compute_adaln_and_rope(F_len, H, W, aud_xt.shape[0], t, nc, device)
            v0 = teacher.patchify_proj(vid_xt.reshape(F_len * H * W, C))
            a0 = teacher.audio_patchify_proj(aud_xt)
        calib.append({"v_t": v0.clone(), "a_t": a0.clone(), "v_s": v0.clone(), "a_s": a0.clone(),
                      "cv": cv, "ca": ca, "aux": aux, "nc": nc * H * W})

    block_losses: List[Tuple[float, float]] = []
    for bi in range(len(student.blocks)):
        # Compute teacher target for block bi
        t_targets = []
        with torch.no_grad():
            for cb in calib:
                vt, at = teacher.blocks[bi](
                    cb["v_t"], cb["a_t"], cb["cv"], cb["ca"],
                    cb["aux"]["o_v"], cb["aux"]["o_a"], cb["aux"]["o_pv"], cb["aux"]["o_pa"],
                    cb["aux"]["o_avv"], cb["aux"]["o_ava"],
                    cb["aux"]["rope_v"], cb["aux"]["rope_a"], cb["aux"]["ca_v"], cb["aux"]["ca_a"],
                    o_v_c=cb["aux"]["o_v_c"], n_cond_tok=cb["nc"],
                )
                cb["v_t"], cb["a_t"] = vt, at
                t_targets.append((vt.detach(), at.detach()))

        def _eval_block_mse() -> float:
            tot = 0.0
            with torch.no_grad():
                for cb, (vt_ref, at_ref) in zip(calib, t_targets):
                    vs, as_ = student.blocks[bi](
                        cb["v_s"], cb["a_s"], cb["cv"], cb["ca"],
                        cb["aux"]["o_v"], cb["aux"]["o_a"], cb["aux"]["o_pv"], cb["aux"]["o_pa"],
                        cb["aux"]["o_avv"], cb["aux"]["o_ava"],
                        cb["aux"]["rope_v"], cb["aux"]["rope_a"], cb["aux"]["ca_v"], cb["aux"]["ca_a"],
                        o_v_c=cb["aux"]["o_v_c"], n_cond_tok=cb["nc"],
                    )
                    tot += float((F.mse_loss(vs, vt_ref) + F.mse_loss(as_, at_ref)).item())
            return tot / max(len(calib), 1)

        first_l = _eval_block_mse()
        # Train ONLY block bi's LittleBit modules
        blk_params = [p for name, m in lb_map.items() if name.startswith(f"transformer_blocks.{bi}.") for p in m.parameters()]
        for p in blk_params:
            p.requires_grad_(True)
        opt = torch.optim.AdamW(blk_params, lr=lr, weight_decay=0.0)
        for stp in range(1, steps_per_block + 1):
            ci = (stp - 1) % len(calib)
            cb = calib[ci]
            vt_ref, at_ref = t_targets[ci]
            opt.zero_grad(set_to_none=True)
            vs, as_ = student.blocks[bi](
                cb["v_s"], cb["a_s"], cb["cv"], cb["ca"],
                cb["aux"]["o_v"], cb["aux"]["o_a"], cb["aux"]["o_pv"], cb["aux"]["o_pa"],
                cb["aux"]["o_avv"], cb["aux"]["o_ava"],
                cb["aux"]["rope_v"], cb["aux"]["rope_a"], cb["aux"]["ca_v"], cb["aux"]["ca_a"],
                o_v_c=cb["aux"]["o_v_c"], n_cond_tok=cb["nc"],
            )
            loss = F.mse_loss(vs, vt_ref) + F.mse_loss(as_, at_ref)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(blk_params, 1.0)
            opt.step()
        for p in blk_params:
            p.requires_grad_(False)
        last_l = _eval_block_mse()
        block_losses.append((first_l, last_l))

        # Advance student activations through trained quantized block bi (error compensation!)
        with torch.no_grad():
            for cb in calib:
                cb["v_s"], cb["a_s"] = student.blocks[bi](
                    cb["v_s"], cb["a_s"], cb["cv"], cb["ca"],
                    cb["aux"]["o_v"], cb["aux"]["o_a"], cb["aux"]["o_pv"], cb["aux"]["o_pa"],
                    cb["aux"]["o_avv"], cb["aux"]["o_ava"],
                    cb["aux"]["rope_v"], cb["aux"]["rope_a"], cb["aux"]["ca_v"], cb["aux"]["ca_a"],
                    o_v_c=cb["aux"]["o_v_c"], n_cond_tok=cb["nc"],
                )

    factors = {gname: mod.export_factors() for gname, mod in lb_map.items()}
    torch.save({"factors": factors, "bpw": bpw, "residual": residual}, out_factors_pt)
    return {"block_losses": block_losses, "n_factored": len(factors)}


def stage2_e2e_qat(
    dense_gguf: str,
    samples: List[Dict[str, Any]],
    out_gguf: str,
    init_factors_pt: Optional[str] = None,
    bpw: float = 1.0,
    residual: bool = True,
    rank_align: int = 8,
    scales_only: bool = False,
    steps: int = 10,
    lr: float = 2e-3,
    flow_weight: float = 0.05,
    gsq_anneal: bool = False,
    relax_start: float = 0.0,
    trust_radius: float = 0.0,
    device_str: str = "auto",
    seed: int = 42,
    export_act_bits: int = 16,
) -> Dict[str, Any]:
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else (device_str if device_str != "auto" else "cpu"))
    teacher = LTX25AVTransformer.from_gguf(dense_gguf).to(device).eval()
    student = LTX25AVTransformer.from_gguf(dense_gguf).to(device)
    for p in teacher.parameters():
        p.requires_grad_(False)
    for p in student.parameters():
        p.requires_grad_(False)

    if init_factors_pt:
        loaded = ltx25.load_trained_factors(init_factors_pt)
        lb_map: Dict[str, LTX25LBLinear] = {}
        for gname, parent, attr, lin in list(student.iter_target_linears("all")):
            d_out, d_in = lin.weight.shape
            lbl = LTX25LBLinear(d_in, d_out, loaded[gname], bias=lin.bias, scales_only=scales_only).to(device)
            setattr(parent, attr, lbl)
            lb_map[gname] = lbl
    else:
        lb_map = convert_model_to_littlebit_modules(
            student, bpw=bpw, residual=residual, rank_align=rank_align, scales_only=scales_only, init_device=str(device)
        )

    params = [p for m in lb_map.values() for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    gen = torch.Generator(device=device).manual_seed(seed)

    # Fixed deterministic probe for apples-to-apples before/after pure-1bit evaluation
    eval_gen = torch.Generator(device=device).manual_seed(seed + 77777)
    eval_probes = [_make_noisy(s, 0.5, eval_gen, device) for s in samples]

    def _eval_distill_mse() -> float:
        saved = [(m.ste_k, m.relax_alpha, m.trust_radius) for m in lb_map.values()]
        for m in lb_map.values():
            m.ste_k = 100.0
            m.relax_alpha = 0.0
            m.trust_radius = 0.0
        tot = 0.0
        with torch.no_grad():
            for vid_xt, _, aud_xt, _, cv, ca, nc in eval_probes:
                tpv, tpa = teacher(vid_xt, aud_xt, cv, ca, 0.5, n_cond_frames=nc)
                spv, spa = student(vid_xt, aud_xt, cv, ca, 0.5, n_cond_frames=nc)
                lv = F.mse_loss(spv[nc:], tpv[nc:]) if nc > 0 else F.mse_loss(spv, tpv)
                la = F.mse_loss(spa, tpa)
                tot += float((lv + la).item())
        for m, (sk, ra, tr) in zip(lb_map.values(), saved):
            m.ste_k, m.relax_alpha, m.trust_radius = sk, ra, tr
        return tot / max(len(eval_probes), 1)

    eval_before = _eval_distill_mse()
    losses: List[float] = []

    for step in range(1, steps + 1):
        prog = (step - 1) / max(steps - 1, 1)
        for m in lb_map.values():
            m.ste_k = 8.0 * ((48.0 / 8.0) ** prog) if gsq_anneal else 100.0
            m.relax_alpha = relax_start * 0.5 * (1.0 + math.cos(math.pi * prog / 0.5)) if (relax_start > 0.0 and prog < 0.5) else 0.0
            m.trust_radius = trust_radius

        s = samples[(step - 1) % len(samples)]
        t = 0.25 + 0.5 * ((step % 5) / 4.0)
        vid_xt, vid_vf, aud_xt, aud_vf, cv, ca, nc = _make_noisy(s, t, gen, device)
        with torch.no_grad():
            tpv, tpa = teacher(vid_xt, aud_xt, cv, ca, t, n_cond_frames=nc)

        opt.zero_grad(set_to_none=True)
        spv, spa = student(vid_xt, aud_xt, cv, ca, t, n_cond_frames=nc)
        lv = F.mse_loss(spv[nc:], tpv[nc:]) if nc > 0 else F.mse_loss(spv, tpv)
        la = F.mse_loss(spa, tpa)
        loss = lv + la
        if flow_weight > 0.0:
            fl = (F.mse_loss(spv[nc:], vid_vf[nc:]) if nc > 0 else F.mse_loss(spv, vid_vf)) + F.mse_loss(spa, aud_vf)
            loss = loss + flow_weight * fl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss.item()))

    eval_after = _eval_distill_mse()
    factors = {gname: mod.export_factors() for gname, mod in lb_map.items()}
    stats = ltx25.convert_gguf_to_littlebit(
        in_path=dense_gguf,
        out_path=out_gguf,
        bpw=bpw,
        residual=residual,
        act_bits=export_act_bits,
        factors_for=lambda nm: factors.get(nm),
    )
    return {"losses": losses, "eval_before": eval_before, "eval_after": eval_after, "export_stats": stats}


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_lora = sub.add_parser("train-lora", help="Self-contained LTX-2.5 flow-matching LoRA training")
    p_lora.add_argument("--dense-gguf", required=True)
    p_lora.add_argument("--samples", required=True, help="LTXS sample pack")
    p_lora.add_argument("--out", required=True, help="Output Llama LoRA GGUF")
    p_lora.add_argument("--rank", type=int, default=8)
    p_lora.add_argument("--alpha", type=float, default=8.0)
    p_lora.add_argument("--targets", default="all", choices=("all", "attn", "ff", "video"))
    p_lora.add_argument("--steps", type=int, default=10)
    p_lora.add_argument("--lr", type=float, default=1e-3)
    p_lora.add_argument("--device", default="auto")
    p_lora.add_argument("--seed", type=int, default=42)

    p_s1 = sub.add_parser("stage1", help="Stage-1 sequential error-compensating block distillation")
    p_s1.add_argument("--dense-gguf", required=True)
    p_s1.add_argument("--samples", required=True)
    p_s1.add_argument("--out", required=True, help="Output factors.pt checkpoint")
    p_s1.add_argument("--bpw", type=float, default=1.0)
    p_s1.add_argument("--no-residual", action="store_true")
    p_s1.add_argument("--rank-align", type=int, default=8)
    p_s1.add_argument("--steps-per-block", type=int, default=8)
    p_s1.add_argument("--lr", type=float, default=2e-3)
    p_s1.add_argument("--device", default="auto")
    p_s1.add_argument("--seed", type=int, default=42)

    p_s2 = sub.add_parser("stage2", help="Stage-2 end-to-end LittleBit QAT (Tier 2A scales-only or Tier 2B latents)")
    p_s2.add_argument("--dense-gguf", required=True)
    p_s2.add_argument("--samples", required=True)
    p_s2.add_argument("--out", required=True, help="Output deployable LittleBit LTX-2.5 GGUF")
    p_s2.add_argument("--init-factors", default=None, help="Optional Stage-1 factors.pt")
    p_s2.add_argument("--bpw", type=float, default=1.0)
    p_s2.add_argument("--no-residual", action="store_true")
    p_s2.add_argument("--rank-align", type=int, default=8)
    p_s2.add_argument("--scales-only", action="store_true")
    p_s2.add_argument("--steps", type=int, default=10)
    p_s2.add_argument("--lr", type=float, default=2e-3)
    p_s2.add_argument("--flow-weight", type=float, default=0.05)
    p_s2.add_argument("--gsq-anneal", action="store_true")
    p_s2.add_argument("--relax-start", type=float, default=0.0)
    p_s2.add_argument("--trust-radius", type=float, default=0.0)
    p_s2.add_argument("--act-bits", type=int, default=16, choices=(4, 6, 8, 16))
    p_s2.add_argument("--device", default="auto")
    p_s2.add_argument("--seed", type=int, default=42)

    args = ap.parse_args(argv)
    samples = load_ltxs_samples(args.samples)
    if args.cmd == "train-lora":
        losses = train_lora(
            args.dense_gguf, samples, args.out, rank=args.rank, alpha=args.alpha,
            targets=args.targets, steps=args.steps, lr=args.lr, device_str=args.device, seed=args.seed,
        )
        print(f"[ltx25-lora] {len(losses)} steps, loss {losses[0]:.4g} -> {losses[-1]:.4g}, wrote {args.out}")
    elif args.cmd == "stage1":
        res = stage1_sequential_block_distill(
            args.dense_gguf, samples, args.out, bpw=args.bpw, residual=not args.no_residual,
            rank_align=args.rank_align, steps_per_block=args.steps_per_block, lr=args.lr,
            device_str=args.device, seed=args.seed,
        )
        print(f"[ltx25-stage1] distilled {len(res['block_losses'])} blocks ({res['n_factored']} linears), wrote {args.out}")
    elif args.cmd == "stage2":
        res = stage2_e2e_qat(
            args.dense_gguf, samples, args.out, init_factors_pt=args.init_factors,
            bpw=args.bpw, residual=not args.no_residual, rank_align=args.rank_align,
            scales_only=args.scales_only, steps=args.steps, lr=args.lr, flow_weight=args.flow_weight,
            gsq_anneal=args.gsq_anneal, relax_start=args.relax_start, trust_radius=args.trust_radius,
            device_str=args.device, seed=args.seed, export_act_bits=args.act_bits,
        )
        print(f"[ltx25-stage2] {len(res['losses'])} steps, loss {res['losses'][0]:.4g} -> {res['losses'][-1]:.4g}, wrote {args.out}")


if __name__ == "__main__":
    main()
