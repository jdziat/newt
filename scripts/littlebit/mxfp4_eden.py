"""Quartet II / MS-EDEN unbiased MXFP4 (B=32, E8M0) and NVFP4 (B=16, E4M3) quantizer and STE."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def _hadamard_matrix(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    h = torch.ones((1, 1), device=device, dtype=dtype)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(n))


def e2m1_rtn(v: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest E2M1 FP4 grid +/- {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}."""
    s = torch.where(v < 0.0, -1.0, 1.0)
    a = v.abs()
    q = torch.zeros_like(a)
    q = torch.where(a >= 0.25, torch.full_like(q, 0.5), q)
    q = torch.where(a >= 0.75, torch.full_like(q, 1.0), q)
    q = torch.where(a >= 1.25, torch.full_like(q, 1.5), q)
    q = torch.where(a >= 1.75, torch.full_like(q, 2.0), q)
    q = torch.where(a >= 2.50, torch.full_like(q, 3.0), q)
    q = torch.where(a >= 3.50, torch.full_like(q, 4.0), q)
    q = torch.where(a >= 5.00, torch.full_like(q, 6.0), q)
    return s * q


def e2m1_naive_sr(v: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Unbiased per-element stochastic rounding onto E2M1 grid (baseline)."""
    s = torch.where(v < 0.0, -1.0, 1.0)
    a = v.abs().clamp_max(6.0)
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=v.device, dtype=v.dtype)
    idx = torch.bucketize(a, levels, right=True).clamp(1, 7) - 1
    lo = levels[idx]
    hi = levels[idx + 1]
    p_hi = (a - lo) / (hi - lo).clamp_min(1e-12)
    u = torch.rand(a.shape, device=v.device, dtype=v.dtype, generator=generator)
    return s * torch.where(u < p_hi, hi, lo)


def _ceil_e8m0(scale: torch.Tensor) -> torch.Tensor:
    """Smallest power-of-two >= positive scale (OCP MXFP4 E8M0 block scale)."""
    pos = scale > 0.0
    safe = torch.where(pos, scale, torch.ones_like(scale))
    mant, exp = torch.frexp(safe)
    out = torch.where(mant > 0.5, torch.ldexp(torch.ones_like(mant), exp), torch.ldexp(torch.full_like(mant, 0.5), exp))
    return torch.where(pos, out, torch.zeros_like(out))


def _sr_e4m3(scale: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Unbiased stochastic rounding of positive scales onto FP8 E4M3 normal grid."""
    pos = scale > 0.0
    safe = torch.where(pos, scale, torch.ones_like(scale))
    mant, exp = torch.frexp(safe)
    u = torch.rand(scale.shape, device=scale.device, dtype=scale.dtype, generator=generator)
    scaled = (2.0 * mant - 1.0) * 8.0
    idx = torch.floor(scaled)
    frac = scaled - idx
    q_idx = idx + (u < frac).to(scale.dtype)
    out = torch.ldexp(0.5 + 0.0625 * q_idx, exp)
    return torch.where(pos, out, torch.zeros_like(out))


def mxfp4_ms_eden_quantize(
    x: torch.Tensor,
    block_size: int = 16,
    use_hadamard: bool = True,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Quartet II MS-EDEN unbiased NVFP4 (B=16, E4M3) / MXFP4 (B=32, E8M0+E4M3) quantizer."""
    bsz = 16 if block_size <= 16 else 32
    orig_shape = x.shape
    orig_dtype = x.dtype
    xf = x.float().reshape(-1)
    n = xf.numel()
    pad = (bsz - (n % bsz)) % bsz
    if pad > 0:
        xf = torch.cat([xf, torch.zeros(pad, device=xf.device, dtype=xf.dtype)])
    blocks = xf.view(-1, bsz)

    if use_hadamard:
        signs = torch.randint(0, 2, blocks.shape, device=blocks.device, generator=generator).float() * 2.0 - 1.0
        h_mat = _hadamard_matrix(bsz, blocks.device, blocks.dtype)
        u = (blocks * signs) @ h_mat
    else:
        signs = None
        h_mat = None
        u = blocks

    amax = u.abs().amax(dim=-1, keepdim=True)
    nonzero = amax > 1e-30
    s0 = torch.where(nonzero, amax / 6.0, torch.ones_like(amax))
    if bsz > 16:
        s0 = torch.where(nonzero, _ceil_e8m0(s0), torch.ones_like(s0))
    q = e2m1_rtn(u / s0)
    u2 = (u * u).sum(dim=-1, keepdim=True)
    uq = (u * (s0 * q)).sum(dim=-1, keepdim=True)
    if bsz <= 16:
        s_eden = torch.where(uq > 1e-30, s0 * (u2 / uq.clamp_min(1e-30)), s0)
        s_eden = torch.where(nonzero, s_eden, torch.zeros_like(s_eden))
        s_hat = _sr_e4m3(s_eden, generator=generator)
    else:
        c_eden = torch.where(uq > 1e-30, u2 / uq.clamp_min(1e-30), torch.ones_like(s0))
        s_hat = torch.where(nonzero, s0 * _sr_e4m3(c_eden, generator=generator), torch.zeros_like(s0))
    dq = s_hat * q

    if use_hadamard and signs is not None and h_mat is not None:
        dq = (dq @ h_mat) * signs
    return dq.reshape(-1)[:n].view(orig_shape).to(orig_dtype)


class _MXFP4EdenSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, block_size: int, use_hadamard: bool) -> torch.Tensor:
        return mxfp4_ms_eden_quantize(x, block_size=block_size, use_hadamard=use_hadamard)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None, None


def mxfp4_eden_ste(x: torch.Tensor, block_size: int = 16, use_hadamard: bool = True) -> torch.Tensor:
    """Differentiable MS-EDEN NVFP4/MXFP4 STE activation/weight quantizer."""
    return _MXFP4EdenSTE.apply(x, block_size, use_hadamard)


class MXFP4EdenLinear(nn.Module):
    """Wraps a linear module with unbiased MS-EDEN NVFP4/MXFP4 activation STE."""

    def __init__(self, linear: nn.Module, block_size: int = 16, use_hadamard: bool = True) -> None:
        super().__init__()
        self.linear = linear
        self.block_size = 16 if block_size <= 16 else 32
        self.use_hadamard = bool(use_hadamard)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq = mxfp4_eden_ste(x, self.block_size, self.use_hadamard)
        return self.linear(xq)
