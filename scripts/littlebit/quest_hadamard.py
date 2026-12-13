"""QuEST Trust-Region Gradient Estimator (IST-DASLab/QuEST, ICML) and Fast Walsh-Hadamard Transform (FWHT).

Implements:
  1. `QuestTrustSign`:
       - Exact 1-bit sign forward (with optional GSQ 2-class logistic noise `noise_scale`), paired with
         QuEST's trust-region backward mask: zeroes STE/SmoothSign gradients for coordinates whose
         scale-normalized quantization error `|x / s - sign(x)| > trust_radius` (preventing outlier
         weights far from the quantization boundary from receiving destabilizing gradients).
  2. `fwht` / `hadamard_transform_input` / `hadamard_rotate_weight_in`:
       - Vectorized `O(d log b)` orthonormal Fast Walsh-Hadamard Transform along the last dimension
         (full power-of-2 or exact block-diagonal power-of-2 divisor `b = d & -d`), with optional
         Rademacher sign flip vector `D ∈ {-1, +1}^d` (SpinQuant / QuaRot / QuEST incoherence).
  3. `fold_hadamard_rmsnorm_pair`:
       - Exact offline SpinQuant/QuaRot orthogonal rotation absorption across an RMSNorm boundary
         (`W_prev -> RMSNorm(gamma) -> [W_next_0, ...]`), preserving mathematical equivalence with
         ZERO runtime ops.
"""
from __future__ import annotations

import math
import torch


# ---------------------------------------------------------------------------
# 1. QuEST Trust-Region Gradient Estimator (composable with SmoothSign & GSQ)
# ---------------------------------------------------------------------------

class QuestTrustSign(torch.autograd.Function):
    """Binary sign STE / SmoothSign / GSQ with QuEST trust-region gradient masking.

    Forward: `sign(x_eff)` where `x_eff = x + noise_scale * Logistic(0, 1)`.
    Backward: computes per-row scale `s = mean(|x_eff|)` along the last dim, masks out gradients where
    `|x_eff / s - sign(x_eff)| > trust_radius`, and multiplies by the SmoothSign (or clipped STE) derivative.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        k: float = 100.0,
        noise_scale: float = 0.0,
        trust_radius: float = 1.5,
    ) -> torch.Tensor:
        xf = x.float()
        if noise_scale > 0.0:
            u = torch.empty_like(xf).uniform_(1e-6, 1.0 - 1e-6)
            logistic = torch.log(u) - torch.log1p(-u)
            x_eff = xf + noise_scale * logistic
        else:
            x_eff = xf
        q = torch.where(x_eff >= 0.0, torch.ones_like(x_eff), -torch.ones_like(x_eff))
        ctx.save_for_backward(x_eff, q)
        ctx.k = float(k)
        ctx.trust_radius = float(trust_radius)
        ctx.in_dtype = x.dtype
        return q if x.dtype in (torch.float32, torch.float64) else q.float()

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        x_eff, q = ctx.saved_tensors
        if ctx.k == 0.0:
            base = (x_eff.abs() <= 1.0).float()
        else:
            t = torch.tanh(ctx.k * x_eff)
            base = ctx.k * (1.0 - t * t)

        if ctx.trust_radius > 0.0:
            s = x_eff.abs().mean(dim=-1, keepdim=True).clamp_min(1e-6)
            z = x_eff / s
            trust = ((z - q).abs() <= ctx.trust_radius).float()
            dx = grad.float() * base * trust
        else:
            dx = grad.float() * base
        return dx.to(ctx.in_dtype), None, None, None


# ---------------------------------------------------------------------------
# 2. Orthonormal Fast Walsh-Hadamard Transform (FWHT) & Incoherence Rotation
# ---------------------------------------------------------------------------

def largest_pow2_divisor(d: int) -> int:
    """Return the largest power of 2 dividing `d` (`d & -d`)."""
    if d <= 0:
        raise ValueError(f"d must be > 0, got {d}")
    return d & -d


def rademacher_signs(
    d: int,
    seed: int = 0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Deterministic Rademacher sign vector `D ∈ {-1, +1}^d` for randomized Hadamard transform `H @ diag(D)`."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    s = torch.where(torch.randint(0, 2, (d,), generator=gen) == 1, 1.0, -1.0).to(dtype)
    return s.to(device) if device is not None else s


def fwht(
    x: torch.Tensor,
    block_size: int | None = None,
    normalize: bool = True,
) -> torch.Tensor:
    """Orthonormal Fast Walsh-Hadamard Transform along the last dimension (`O(d log b)`).

    Works on arbitrary leading batch dims and is autograd-differentiable (`H^T = H`).
    When `block_size` is None, uses `largest_pow2_divisor(x.shape[-1])` (full FWHT for power-of-2 dims,
    block-diagonal power-of-2 FWHT for non-power-of-2 dims like 1536 or 3072).
    """
    orig_shape = x.shape
    d = orig_shape[-1]
    b = largest_pow2_divisor(d) if block_size is None else int(block_size)
    if b < 1 or (b & (b - 1)) != 0 or d % b != 0:
        raise ValueError(f"block_size={b} must be a power of 2 dividing d={d}")
    if b == 1:
        return x.clone()

    y = x.reshape(-1, d // b, b)
    h = 1
    while h < b:
        y = y.reshape(-1, b // (2 * h), 2, h)
        a = y[:, :, 0, :]
        c = y[:, :, 1, :]
        y = torch.stack((a + c, a - c), dim=2)
        h *= 2
    y = y.reshape(orig_shape)
    if normalize:
        y = y * (1.0 / math.sqrt(float(b)))
    return y


def hadamard_transform_input(
    x: torch.Tensor,
    signs: torch.Tensor | None = None,
    block_size: int | None = None,
) -> torch.Tensor:
    """Apply randomized orthonormal Hadamard transform `Q x = H (D x)` along last dim."""
    if signs is not None:
        x = x * signs.to(device=x.device, dtype=x.dtype)
    return fwht(x, block_size=block_size, normalize=True)


def hadamard_rotate_weight_in(
    w: torch.Tensor,
    signs: torch.Tensor | None = None,
    block_size: int | None = None,
) -> torch.Tensor:
    """Rotate weight matrix `W [..., d_out, d_in]` along input dim `d_in`: `W' = W Q^T = (W D) H`.

    Satisfies `W' @ (Q x) == W @ x` identically for any `x` because `Q^T Q = D H^T H D = I`.
    """
    return hadamard_transform_input(w, signs=signs, block_size=block_size)


def hadamard_rotate_weight_out(
    w: torch.Tensor,
    signs: torch.Tensor | None = None,
    block_size: int | None = None,
) -> torch.Tensor:
    """Rotate weight matrix `W [..., d_out, d_in]` along output dim `d_out`: `W' = Q W = H (D W)`.

    Satisfies `(W' @ x) == Q (W @ x)` identically.
    """
    wt = w.transpose(-2, -1)
    wt_rot = hadamard_transform_input(wt, signs=signs, block_size=block_size)
    return wt_rot.transpose(-2, -1).contiguous()


@torch.no_grad()
def fold_hadamard_rmsnorm_pair(
    w_prev: torch.Tensor,
    rmsnorm_weight: torch.Tensor,
    w_next_list: list[torch.Tensor],
    *,
    signs: torch.Tensor | None = None,
    block_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Offline SpinQuant/QuaRot Hadamard rotation folding across an RMSNorm boundary (0 runtime ops).

    Transforms `w_prev -> RMSNorm(gamma) -> [w_next_0, ...]` into mathematically identical rotated weights:
      1. Absorbs `gamma` into each `w_next_k`: `w_next_k <- w_next_k * gamma` and `gamma' = ones`.
      2. Left-rotates `w_prev`: `w_prev' = Q @ w_prev`.
      3. Right-rotates each `w_next_k`: `w_next_k' = (w_next_k * gamma) @ Q^T`.
    Because `Q` is orthogonal (`||Q y||_2 = ||y||_2`), `RMSNorm_1(Q y) = Q RMSNorm_1(y)` and `Q^T Q = I`.
    """
    gamma = rmsnorm_weight.detach().float()
    w_prev_rot = hadamard_rotate_weight_out(w_prev.detach().float(), signs=signs, block_size=block_size).to(w_prev.dtype)
    w_next_rots = []
    for wn in w_next_list:
        absorbed = wn.detach().float() * gamma.unsqueeze(-2)
        wn_rot = hadamard_rotate_weight_in(absorbed, signs=signs, block_size=block_size).to(wn.dtype)
        w_next_rots.append(wn_rot)
    gamma_ones = torch.ones_like(rmsnorm_weight)
    return w_prev_rot, gamma_ones, w_next_rots
