#!/usr/bin/env python3
"""Student activation precision for LittleBit (W1Ax): per-token symmetric absmax quantization of the input of every
binary GEMM, with a straight-through gradient in QAT.

Where it is applied (Prop. 1, Eq. 5 of arXiv 2506.13771; each path, primary and residual, separately):
    t = X * g                 -> Q(t)  before the V_sign GEMM          (rows: tokens, d_in values)
    a = Q(t) V_sign           ; b = a * l
    b                         -> Q(b)  before the U_sign GEMM          (rows: tokens, r values, the latent)
    Y = Q(b) U_sign^T * h
The paper's text does not discuss activation precision (checked: abstract and the full HTML text up to Appendix C);
it keeps the activations at 16 bits, so act_bits = 16 means "no quantization" and is the default everywhere.

Quantizer (per row = per token, the last axis):
    qmax  = 2^(bits-1) - 1            (127 for 8 bits, 7 for 4 bits, 31 for 6 bits; the range is symmetric, -qmax..qmax)
    s     = max |row| / qmax          (s = 1 for an all-zero row, so the row stays exactly 0)
    q     = clamp(round_half_even(x / s), -qmax, qmax)
    y     = q * s
Rounding is round-half-to-even (numpy.round and torch.round). Scales are float32; the GGUF-side rounding of the
scales to F16 is not applied (activations are not stored).
"""
import numpy as np

SUPPORTED = (4, 6, 8, 16)


def qmax_for(bits):
    if bits not in SUPPORTED:
        raise ValueError(f"act_bits must be one of {SUPPORTED}, got {bits}")
    return (1 << (bits - 1)) - 1


def quantize_np(x, bits):
    """Reference (numpy, float32). x: [..., n]; returns float32 of the same shape."""
    x = np.asarray(x, dtype=np.float32)
    if bits == 16:
        return x
    qm = np.float32(qmax_for(bits))
    amax = np.max(np.abs(x), axis=-1, keepdims=True)
    s = np.where(amax > 0, amax / qm, np.float32(1.0)).astype(np.float32)
    q = np.clip(np.rint(x / s), -qm, qm)
    return (q * s).astype(np.float32)


def quantize_torch(x, bits):
    """Same function on torch tensors, differentiable with a straight-through estimator (gradient = identity)."""
    import torch

    if bits == 16:
        return x
    qm = qmax_for(bits)
    xd = x.detach()
    amax = xd.abs().amax(dim=-1, keepdim=True)
    s = torch.where(amax > 0, amax / qm, torch.ones_like(amax))
    q = torch.clamp(torch.round(xd / s), -qm, qm)
    return x + (q * s - xd).detach()  # forward = q * s, backward = identity
