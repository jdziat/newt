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
import triton_opt as to  # noqa: E402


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
        lut = (((vals >> shifts) & 1).to(dtype) * 2.0 - 1.0).contiguous()
        _BIT_LUT_CACHE[key] = lut
    out = lut[packed_u8.to(torch.int64)].reshape(*packed_u8.shape[:-1], -1)
    return out[..., :r] if out.shape[-1] != r else out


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

def _swiglu(gu: torch.Tensor, limit: float | None) -> torch.Tensor:
    gate, up = gu.chunk(2, dim=-1)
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
        self.swiglu_limit = float(swiglu_limit) if (swiglu_limit is not None and swiglu_limit > 0) else None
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
        return (su, sv, h, g, l, a)

    @staticmethod
    def _apply_from_stacks(x_e: torch.Tensor, le: int, stacks, shared=None) -> torch.Tensor:
        y = None
        for su, sv, h, g, l in stacks:
            z = ((x_e * g[le]) @ sv[le]) * l[le]
            yp = (z @ su[le].t()) * h[le]
            y = yp if y is None else (y + yp)
        if shared is not None:
            su_s, sv_s, h_s, g_s, l_s, a_s = shared
            zs = ((x_e * g_s) @ sv_s) * l_s
            ys = ((zs @ su_s.t()) * h_s) * a_s[le]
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
        counts = torch.bincount(local_e, minlength=self.n_local).tolist()
        x_sorted = x_flat.index_select(0, tok_ids)

        gu_stacks = self._prep_stacks("gu", eval_packed, dt, smooth_k=smooth_k, noise_scale=noise_scale, trust_radius=trust_radius)
        dn_stacks = self._prep_stacks("dn", eval_packed, dt, smooth_k=smooth_k, noise_scale=noise_scale, trust_radius=trust_radius)
        gu_shared = self._prep_shared("gu", eval_packed, dt, smooth_k=smooth_k, noise_scale=noise_scale, trust_radius=trust_radius)
        dn_shared = self._prep_shared("dn", eval_packed, dt, smooth_k=smooth_k, noise_scale=noise_scale, trust_radius=trust_radius)

        hb = self.hadamard_block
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
    """Memory-lean EP LittleBit experts storing sign bits packed in 1-bit uint8 (Tier 2A / inactive Tier 2B)."""

    def __init__(
        self,
        layer_pack: dict[str, dict[str, np.ndarray]],
        e0: int,
        e1: int,
        r_gu: int,
        r_dn: int,
        swiglu_limit: float | None = None,
        train_scales: bool = False,
    ):
        super().__init__()
        self.e0 = int(e0)
        self.e1 = int(e1)
        self.n_local = self.e1 - self.e0
        self.r_gu = int(r_gu)
        self.r_dn = int(r_dn)
        self.swiglu_limit = float(swiglu_limit) if (swiglu_limit is not None and swiglu_limit > 0) else None
        self.prefixes = ("pri", "res") if "res.u_bits" in layer_pack["gate_up"] else ("pri",)
        self.has_shared = ("shared.u_bits" in layer_pack["gate_up"]) and ("shared.u_bits" in layer_pack["down"])
        self.r_gu_shared = int(layer_pack["gate_up"]["shared.l"].shape[0]) if self.has_shared else 0
        self.r_dn_shared = int(layer_pack["down"]["shared.l"].shape[0]) if self.has_shared else 0
        self.d_gu_out = int(layer_pack["gate_up"]["pri.h"].shape[1])
        self.d_in = int(layer_pack["gate_up"]["pri.g"].shape[1])
        self.d_dn_out = int(layer_pack["down"]["pri.h"].shape[1])
        self.d_mid = int(layer_pack["down"]["pri.g"].shape[1])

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

    def _apply_one(self, xe: torch.Tensor, le: int, tag: str, rk: int) -> torch.Tensor:
        dt = xe.dtype
        y = None
        for pfx in self.prefixes:
            ub = getattr(self, f"{tag}_{pfx}_ub")[le]
            vb = getattr(self, f"{tag}_{pfx}_vb")[le]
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
            su_s = unpack_bits_gpu(getattr(self, f"{tag}_shared_ub"), rk_s, dt)
            sv_s = unpack_bits_gpu(getattr(self, f"{tag}_shared_vb"), rk_s, dt)
            h_s = getattr(self, f"{tag}_shared_h").to(dt)
            g_s = getattr(self, f"{tag}_shared_g").to(dt)
            l_s = getattr(self, f"{tag}_shared_l").to(dt)
            a_s = getattr(self, f"{tag}_shared_alpha")[le].to(dt)
            zs = ((xe * g_s) @ sv_s) * l_s
            y = y + ((zs @ su_s.t()) * h_s) * a_s
        return y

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
            for e_idx, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                xe = xs[off: off + cnt]
                gu = self._apply_one(xe, e_idx, "gu", self.r_gu)
                act = _swiglu(gu, self.swiglu_limit)
                ye = self._apply_one(act, e_idx, "dn", self.r_dn) * wt[off: off + cnt].unsqueeze(-1)
                out.index_add_(0, tok_ids[off: off + cnt], ye.to(out.dtype))
                off += cnt
        return ep_all_reduce_sum(out).reshape(orig_shape)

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
        self.swiglu_limit = float(swiglu_limit) if (swiglu_limit is not None and swiglu_limit > 0) else None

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
        self.swiglu_limit = float(swiglu_limit) if (swiglu_limit is not None and swiglu_limit > 0) else None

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

def gather_and_save_layer(
    layer_idx: int,
    mod: LocalEPExperts,
    out_path: Path,
    rank: int,
    world: int,
    *,
    prefix_base: str = "model.language_model",
    latents_out_path: Path | None = None,
) -> None:
    """Gather packed 1-bit experts (and optionally continuous BF16 latents) across EP ranks and save atomically."""
    local_packed = mod.pack_local_cpu()
    if world > 1:
        gathered = [None] * world if rank == 0 else None
        dist.gather_object(local_packed, gathered, dst=0)
    else:
        gathered = [local_packed]

    if rank == 0:
        tensors = {}
        info = {}
        layer_key = f"{prefix_base}.layers.{layer_idx}.mlp.experts"
        for sname, d_out, d_in, rk, rk_s in (
            ("gate_up", mod.d_gu_out, mod.d_in, mod.r_gu, getattr(mod, "r_gu_shared", 0)),
            ("down", mod.d_dn_out, mod.d_mid, mod.r_dn, getattr(mod, "r_dn_shared", 0)),
        ):
            for k in gathered[0][sname]:
                if k.startswith("shared.") and k != "shared.alpha":
                    tensors[f"{layer_key}.{sname}.{k}"] = gathered[0][sname][k]
                else:
                    tensors[f"{layer_key}.{sname}.{k}"] = np.concatenate([g[sname][k] for g in gathered], axis=0)
            n_exp = int(tensors[f"{layer_key}.{sname}.pri.h"].shape[0])
            st_meta = {
                "rank": rk, "d_out": d_out, "d_in": d_in, "experts": n_exp, "paths": list(mod.prefixes),
            }
            if rk_s > 0:
                st_meta["shared_rank"] = rk_s
            info[f"{layer_key}.{sname}"] = st_meta
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = str(out_path) + ".part"
        np_save_file(tensors, tmp, metadata={"format": "lb-inkling-experts-v1", "stacks": json.dumps(info)})
        os.replace(tmp, out_path)
        out_path.with_suffix(".done").write_text("ok\n")

    if latents_out_path is not None:
        # Save per-EP-rank shard or rank-0 full file: rank-sharded keeps memory low and loads directly in Stage 2!
        local_lat = mod.export_latents_local_cpu()
        if world == 1:
            lp = latents_out_path
        else:
            lp = latents_out_path.with_name(f"{latents_out_path.stem}.ep{rank}of{world}{latents_out_path.suffix}")
        lp.parent.mkdir(parents=True, exist_ok=True)
        tmp_l = str(lp) + ".part"
        pt_save_file(local_lat, tmp_l, metadata={"layer": str(layer_idx), "e0": str(mod.e0), "e1": str(mod.e1)})
        os.replace(tmp_l, lp)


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
                d[f"{pfx}_{leaf}"] = t[e0:e1].clone() if sliced else t.clone()
        if f"{sname}.shared.u" in sd:
            for leaf in ("u", "v", "h", "g", "l"):
                d[f"shared_{leaf}"] = sd[f"{sname}.shared.{leaf}"].clone()
            ta = sd[f"{sname}.shared.alpha"]
            d["shared_alpha"] = ta[e0:e1].clone() if sliced else ta.clone()
        inits[sname] = d
    return inits


def merge_packed_layers(layer_dir: Path, out_artifact: Path, meta: dict) -> Path:
    """Merge all `packed_L*.safetensors` into one `lb-inkling-experts-v1` safetensors file."""
    files = sorted(layer_dir.glob("packed_L*.safetensors"))
    if not files:
        raise RuntimeError(f"No packed_L*.safetensors found in {layer_dir}")
    tensors = {}
    stacks = {}
    for fp in files:
        with safe_open(str(fp), framework="np") as f:
            stacks.update(json.loads(f.metadata()["stacks"]))
            for k in f.keys():
                tensors[k] = f.get_tensor(k)
    out_artifact.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out_artifact) + ".part"
    np_save_file(tensors, tmp, metadata={
        "format": "lb-inkling-experts-v1",
        "stacks": json.dumps(stacks),
        "meta": json.dumps(meta),
    })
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
