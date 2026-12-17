"""ScaleSearch + Stochastic-Rounding NVFP4 (IEEE / NVIDIA Blackwell E2M1 + E4M3 Block-16).

Implements:
  1. Exact NVFP4 format:
     - E2M1 FP4 weights/activations: +/- {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
     - Unsigned FP8 E4M3FN block-16 scales (1 byte per 16 elements, max finite = 448.0)
     - Global FP32 tensor scale `s_global`
     - Exact 9 bytes / 16 elements = 4.5 bits per weight (8 bytes packed nibbles + 1 byte E4M3 scale)
  2. `nvfp4_scalesearch_quantize` (arXiv:2605.12464):
     - Per-block L2-optimal scale search over `alpha in [0.75, 1.05]` (with optional global-scale
       refinement), cutting NVFP4 MSE by ~15-30% vs naive absmax with zero inference overhead.
  3. `nvfp4_stochastic_round`:
     - Strictly unbiased stochastic rounding onto E2M1 with ceiling E4M3 block-16 scales so
       `|x / s_eff| <= 6.0` (zero clipping bias) and `E[Q_SR(x)] == x`.
  4. `FP4AllTheWayLinear` (`nn.Module`):
     - Forward: RTN NVFP4 (weights + activations, optional ScaleSearch weights)
     - Backward: unbiased stochastic rounding + `sqrt(3) * sigma_q` gradient-norm guard that
       automatically falls back to BF16/FP32 gradients when `||g||_2 < sqrt(3) * sigma_q`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

NVFP4_BLOCK_SIZE = 16
E2M1_MAX = 6.0
E4M3_MAX = 448.0

# Exact E2M1 positive codebook indexed by 3-bit magnitude code 0..7
E2M1_POS_VALUES: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _build_e4m3_unsigned_table() -> list[float]:
    """Build exact 127-entry unsigned FP8 E4M3FN value table for codes 0x00..0x7E."""
    vals: list[float] = []
    for code in range(127):  # 0x7F is NaN in E4M3FN
        exp = (code >> 3) & 0xF
        mant = code & 0x7
        if exp == 0:
            v = float(mant) * (2.0 ** -9)
        else:
            v = (1.0 + float(mant) / 8.0) * (2.0 ** (exp - 7))
        vals.append(v)
    return vals


_E4M3_UNSIGNED_LIST: list[float] = _build_e4m3_unsigned_table()
_E4M3_TABLE_CACHE: dict[torch.device, torch.Tensor] = {}
_E2M1_TABLE_CACHE: dict[torch.device, torch.Tensor] = {}


def e4m3_unsigned_table(device: torch.device) -> torch.Tensor:
    tbl = _E4M3_TABLE_CACHE.get(device)
    if tbl is None:
        tbl = torch.tensor(_E4M3_UNSIGNED_LIST, dtype=torch.float32, device=device)
        _E4M3_TABLE_CACHE[device] = tbl
    return tbl


def e2m1_pos_table(device: torch.device) -> torch.Tensor:
    tbl = _E2M1_TABLE_CACHE.get(device)
    if tbl is None:
        tbl = torch.tensor(E2M1_POS_VALUES, dtype=torch.float32, device=device)
        _E2M1_TABLE_CACHE[device] = tbl
    return tbl


def e4m3_quantize_unsigned(values: torch.Tensor, *, mode: str = "nearest") -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize non-negative float32 tensor onto the 127-level FP8 E4M3FN unsigned grid.

    Args:
        values: Non-negative float tensor.
        mode: `"nearest"` (round-to-nearest E4M3) or `"ceil"` (smallest E4M3 >= value).

    Returns:
        `(codes_uint8, dequant_fp32)` with the same shape as `values`.
    """
    vf = values.float().clamp(0.0, E4M3_MAX)
    tbl = e4m3_unsigned_table(vf.device)  # sorted ascending, length 127
    idx_hi = torch.searchsorted(tbl, vf, right=False).clamp(0, 126)
    if mode == "ceil":
        codes = idx_hi.to(torch.uint8)
        return codes, tbl[idx_hi]
    if mode != "nearest":
        raise ValueError(f"Unsupported E4M3 rounding mode: {mode!r}")
    idx_lo = (idx_hi - 1).clamp(0, 126)
    v_lo = tbl[idx_lo]
    v_hi = tbl[idx_hi]
    # Tie-to-even on code index
    d_lo = (vf - v_lo).abs()
    d_hi = (v_hi - vf).abs()
    choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((idx_hi & 1) == 0))
    idx = torch.where(choose_hi, idx_hi, idx_lo)
    return idx.to(torch.uint8), tbl[idx]


def e2m1_quantize_rtn(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Round-to-nearest-even onto exact IEEE/Blackwell E2M1 FP4 grid.

    Returns:
        `(nibbles_uint8, dequant_fp32)` where `nibbles` are in `0..15` (bit 3 = sign).
    """
    vf = v.float()
    neg = vf < 0.0
    a = vf.abs()

    # Exact tie-to-even thresholds for {0: 0.0, 1: 0.5, 2: 1.0, 3: 1.5, 4: 2.0, 5: 3.0, 6: 4.0, 7: 6.0}
    mag_code = torch.zeros(a.shape, dtype=torch.int64, device=a.device)
    mag_code = torch.where(a > 0.25, torch.full_like(mag_code, 1), mag_code)
    mag_code = torch.where(a >= 0.75, torch.full_like(mag_code, 2), mag_code)
    mag_code = torch.where(a > 1.25, torch.full_like(mag_code, 3), mag_code)
    mag_code = torch.where(a >= 1.75, torch.full_like(mag_code, 4), mag_code)
    mag_code = torch.where(a > 2.50, torch.full_like(mag_code, 5), mag_code)
    mag_code = torch.where(a >= 3.50, torch.full_like(mag_code, 6), mag_code)
    mag_code = torch.where(a > 5.00, torch.full_like(mag_code, 7), mag_code)

    tbl = e2m1_pos_table(a.device)
    mag_val = tbl[mag_code]
    sign_bit = torch.where(neg & (mag_code > 0), torch.full_like(mag_code, 8), torch.zeros_like(mag_code))
    nibbles = (mag_code | sign_bit).to(torch.uint8)
    dequant = torch.where(neg & (mag_code > 0), -mag_val, mag_val)
    return nibbles, dequant


def pack_e2m1_nibbles(nibbles: torch.Tensor) -> torch.Tensor:
    """Pack `[n_blocks, 16]` uint8 E2M1 nibbles into `[n_blocks, 8]` uint8 bytes (lo=even, hi=odd)."""
    if nibbles.ndim != 2 or nibbles.shape[1] != NVFP4_BLOCK_SIZE:
        raise ValueError(f"Expected nibbles [n_blocks, 16], got {tuple(nibbles.shape)}")
    lo = nibbles[:, 0::2] & 0x0F
    hi = (nibbles[:, 1::2] & 0x0F) << 4
    return (lo | hi).to(torch.uint8).contiguous()


def unpack_e2m1_nibbles(packed: torch.Tensor) -> torch.Tensor:
    """Unpack `[n_blocks, 8]` uint8 bytes into `[n_blocks, 16]` uint8 E2M1 nibbles."""
    if packed.ndim != 2 or packed.shape[1] != NVFP4_BLOCK_SIZE // 2:
        raise ValueError(f"Expected packed [n_blocks, 8], got {tuple(packed.shape)}")
    out = torch.empty((packed.shape[0], NVFP4_BLOCK_SIZE), dtype=torch.uint8, device=packed.device)
    out[:, 0::2] = packed & 0x0F
    out[:, 1::2] = (packed >> 4) & 0x0F
    return out


@dataclass
class NVFP4Packed:
    """Packed NVFP4 tensor payload (exact 4.5 bpw: 1B E4M3 scale + 8B nibbles per 16 elems)."""

    packed_nibbles: torch.Tensor     # [n_blocks, 8] uint8
    block_scales_e4m3: torch.Tensor  # [n_blocks] uint8
    scale_global: float              # FP32 tensor scale
    orig_shape: tuple[int, ...]
    numel: int

    @property
    def n_bytes(self) -> int:
        return int(self.packed_nibbles.numel() + self.block_scales_e4m3.numel()) + 4

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return nvfp4_dequantize(self, dtype=dtype)


def nvfp4_dequantize(packed: NVFP4Packed, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Dequantize a packed NVFP4 tensor back to dense `orig_shape`."""
    device = packed.packed_nibbles.device
    nibbles = unpack_e2m1_nibbles(packed.packed_nibbles).long()
    mag_code = nibbles & 0x07
    neg = (nibbles & 0x08) != 0
    mag_val = e2m1_pos_table(device)[mag_code]
    q_val = torch.where(neg, -mag_val, mag_val)
    s_tbl = e4m3_unsigned_table(device)
    s_block = s_tbl[packed.block_scales_e4m3.long().clamp(0, 126)].unsqueeze(-1)
    dq = q_val * (s_block * float(packed.scale_global))
    return dq.reshape(-1)[: packed.numel].view(packed.orig_shape).to(dtype)


def _pad_to_blocks16(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    flat = x.float().reshape(-1)
    n = flat.numel()
    pad = (NVFP4_BLOCK_SIZE - (n % NVFP4_BLOCK_SIZE)) % NVFP4_BLOCK_SIZE
    if pad > 0:
        flat = torch.cat([flat, torch.zeros(pad, device=flat.device, dtype=torch.float32)])
    return flat.view(-1, NVFP4_BLOCK_SIZE), n


def nvfp4_naive_quantize(
    x: torch.Tensor,
    *,
    return_packed: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, NVFP4Packed]:
    """Standard absmax NVFP4 block-16 quantization (`s_block = amax / (6.0 * s_global)`)."""
    orig_shape = tuple(x.shape)
    orig_dtype = x.dtype
    blocks, n = _pad_to_blocks16(x)
    tensor_amax = float(blocks.abs().amax().item()) if n > 0 else 0.0
    if tensor_amax <= 1e-30:
        dq = torch.zeros_like(x)
        if not return_packed:
            return dq
        nb = blocks.shape[0]
        packed = NVFP4Packed(
            packed_nibbles=torch.zeros((nb, 8), dtype=torch.uint8, device=x.device),
            block_scales_e4m3=torch.zeros((nb,), dtype=torch.uint8, device=x.device),
            scale_global=1.0,
            orig_shape=orig_shape,
            numel=n,
        )
        return dq, packed

    s_global = tensor_amax / (E2M1_MAX * E4M3_MAX)
    b_amax = blocks.abs().amax(dim=-1)
    s_block_raw = b_amax / (E2M1_MAX * s_global)
    s_codes, s_e4m3 = e4m3_quantize_unsigned(s_block_raw, mode="nearest")
    s_eff = (s_e4m3 * s_global).unsqueeze(-1)
    nonzero = s_eff > 1e-30
    scaled = torch.where(nonzero, blocks / s_eff.clamp_min(1e-30), torch.zeros_like(blocks))
    nibbles, q_val = e2m1_quantize_rtn(scaled)
    dq_blocks = torch.where(nonzero, q_val * s_eff, torch.zeros_like(blocks))
    dq = dq_blocks.reshape(-1)[:n].view(orig_shape).to(orig_dtype)

    if not return_packed:
        return dq
    packed = NVFP4Packed(
        packed_nibbles=pack_e2m1_nibbles(nibbles),
        block_scales_e4m3=s_codes,
        scale_global=float(s_global),
        orig_shape=orig_shape,
        numel=n,
    )
    return dq, packed


def _scalesearch_for_global_scale(
    blocks: torch.Tensor,
    s_global: float,
    alphas: torch.Tensor,
    chunk_blocks: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Run vectorized per-block L2-optimal scale search for a fixed global scale `s_global`."""
    n_blocks = blocks.shape[0]
    device = blocks.device
    best_nibbles = torch.empty((n_blocks, NVFP4_BLOCK_SIZE), dtype=torch.uint8, device=device)
    best_s_codes = torch.empty((n_blocks,), dtype=torch.uint8, device=device)
    best_dq = torch.empty_like(blocks)
    total_sse = 0.0

    for start in range(0, n_blocks, chunk_blocks):
        end = min(n_blocks, start + chunk_blocks)
        blk = blocks[start:end]  # [B, 16]
        b_amax = blk.abs().amax(dim=-1, keepdim=True)  # [B, 1]
        # Candidate raw scales [B, S]
        s_raw = (b_amax / (E2M1_MAX * s_global)) * alphas.unsqueeze(0)
        s_codes, s_e4m3 = e4m3_quantize_unsigned(s_raw, mode="nearest")  # [B, S]
        s_eff = (s_e4m3 * s_global).unsqueeze(-1)  # [B, S, 1]
        nonzero = s_eff > 1e-30
        scaled = torch.where(nonzero, blk.unsqueeze(1) / s_eff.clamp_min(1e-30), torch.zeros_like(s_eff).expand(-1, -1, NVFP4_BLOCK_SIZE))
        nib, q_val = e2m1_quantize_rtn(scaled)  # [B, S, 16]
        dq = torch.where(nonzero, q_val * s_eff, torch.zeros_like(q_val))
        err = (blk.unsqueeze(1) - dq).pow(2).sum(dim=-1)  # [B, S]

        best_s_idx = err.argmin(dim=-1)  # [B]
        ar = torch.arange(end - start, device=device)
        best_s_codes[start:end] = s_codes[ar, best_s_idx]
        best_nibbles[start:end] = nib[ar, best_s_idx]
        best_dq[start:end] = dq[ar, best_s_idx]
        total_sse += float(err[ar, best_s_idx].sum().item())

    return best_dq, best_nibbles, best_s_codes, total_sse


def nvfp4_scalesearch_quantize(
    x: torch.Tensor,
    *,
    alpha_min: float = 0.75,
    alpha_max: float = 1.05,
    n_steps: int = 31,
    refine_global: bool = False,
    return_packed: bool = False,
    chunk_blocks: int = 2048,
) -> torch.Tensor | tuple[torch.Tensor, NVFP4Packed]:
    """ScaleSearch NVFP4 quantization (arXiv:2605.12464).

    Searches a grid of candidate scale multipliers `alpha in [alpha_min, alpha_max]` per
    block of 16 weights to minimize exact L2 quantization error `||w - dequant(quant(w, s))||_2^2`.
    Produces standard NVFP4 blocks with zero inference overhead.
    """
    if alpha_min <= 0.0 or alpha_max < alpha_min:
        raise ValueError(f"Invalid alpha range [{alpha_min}, {alpha_max}]")
    orig_shape = tuple(x.shape)
    orig_dtype = x.dtype
    blocks, n = _pad_to_blocks16(x)
    tensor_amax = float(blocks.abs().amax().item()) if n > 0 else 0.0
    if tensor_amax <= 1e-30:
        dq = torch.zeros_like(x)
        if not return_packed:
            return dq
        nb = blocks.shape[0]
        packed = NVFP4Packed(
            packed_nibbles=torch.zeros((nb, 8), dtype=torch.uint8, device=x.device),
            block_scales_e4m3=torch.zeros((nb,), dtype=torch.uint8, device=x.device),
            scale_global=1.0,
            orig_shape=orig_shape,
            numel=n,
        )
        return dq, packed

    steps = max(2, int(n_steps))
    alphas = torch.linspace(float(alpha_min), float(alpha_max), steps, device=blocks.device, dtype=torch.float32)
    # Include headroom for alpha_max so E4M3 scales never saturate prematurely.
    base_s_global = (tensor_amax * max(1.0, float(alpha_max))) / (E2M1_MAX * E4M3_MAX)
    global_candidates = [base_s_global]
    if refine_global:
        global_candidates.extend([
            base_s_global * 0.90,
            base_s_global * 0.95,
            base_s_global * 1.05,
        ])

    best_sse = float("inf")
    best_res: tuple[torch.Tensor, torch.Tensor, torch.Tensor, float] | None = None
    for sg in global_candidates:
        if sg <= 1e-30:
            continue
        dq_b, nib, sc, sse = _scalesearch_for_global_scale(blocks, sg, alphas, chunk_blocks=chunk_blocks)
        if sse < best_sse:
            best_sse = sse
            best_res = (dq_b, nib, sc, sg)

    assert best_res is not None
    dq_blocks, nibbles, s_codes, best_sg = best_res
    dq = dq_blocks.reshape(-1)[:n].view(orig_shape).to(orig_dtype)
    if not return_packed:
        return dq
    packed = NVFP4Packed(
        packed_nibbles=pack_e2m1_nibbles(nibbles),
        block_scales_e4m3=s_codes,
        scale_global=float(best_sg),
        orig_shape=orig_shape,
        numel=n,
    )
    return dq, packed


def nvfp4_stochastic_round(
    x: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
    return_variance: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, float]:
    """Unbiased stochastic rounding onto the NVFP4 E2M1 + E4M3 block-16 grid.

    Uses ceiling E4M3 block scales so `|x / s_eff| <= 6.0` for every element (zero
    clipping bias), ensuring exact unbiasedness `E[Q_SR(x)] == x`.
    If `return_variance=True`, also returns the exact analytic sum of per-element
    SR quantization variances `sum_i E[(Q_SR(x_i) - x_i)^2]`.
    """
    orig_shape = tuple(x.shape)
    orig_dtype = x.dtype
    blocks, n = _pad_to_blocks16(x)
    tensor_amax = float(blocks.abs().amax().item()) if n > 0 else 0.0
    if tensor_amax <= 1e-30:
        zeros = torch.zeros_like(x)
        return (zeros, 0.0) if return_variance else zeros

    # Small headroom (1 + 1e-6) avoids any float rounding pushing block amax above 448.0.
    s_global = (tensor_amax * (1.0 + 1e-6)) / (E2M1_MAX * E4M3_MAX)
    b_amax = blocks.abs().amax(dim=-1)
    s_block_raw = b_amax / (E2M1_MAX * s_global)
    _, s_e4m3 = e4m3_quantize_unsigned(s_block_raw, mode="ceil")
    s_eff = (s_e4m3 * s_global).unsqueeze(-1)  # [n_blocks, 1]
    nonzero = s_eff > 1e-30

    v = torch.where(nonzero, blocks / s_eff.clamp_min(1e-30), torch.zeros_like(blocks))
    sgn = torch.where(v < 0.0, -1.0, 1.0)
    a = v.abs().clamp(0.0, E2M1_MAX)

    levels = e2m1_pos_table(a.device)  # [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    idx = torch.bucketize(a, levels, right=True).clamp(1, 7) - 1
    lo = levels[idx]
    hi = levels[idx + 1]
    span = (hi - lo).clamp_min(1e-12)
    p_hi = ((a - lo) / span).clamp(0.0, 1.0)
    u = torch.rand(a.shape, device=a.device, dtype=torch.float32, generator=generator)
    q_mag = torch.where(u < p_hi, hi, lo)
    dq_blocks = torch.where(nonzero, sgn * q_mag * s_eff, torch.zeros_like(blocks))
    dq = dq_blocks.reshape(-1)[:n].view(orig_shape).to(orig_dtype)

    if not return_variance:
        return dq

    # Exact analytic Bernoulli interval variance: Var = s_eff^2 * (a - lo) * (hi - a)
    var_elem = torch.where(nonzero, (s_eff * s_eff) * (a - lo) * (hi - a), torch.zeros_like(a))
    var_sum = float(var_elem.reshape(-1)[:n].sum().item())
    return dq, var_sum


class _FP4AllTheWayFunction(torch.autograd.Function):
    """Forward RTN NVFP4 + Backward unbiased SR NVFP4 with `sqrt(3)*sigma_q` guard."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        use_scalesearch_weights: bool,
        grad_noise_floor: float,
        stats_box: dict[str, Any],
    ) -> torch.Tensor:
        x_q = nvfp4_naive_quantize(x)
        w_q = nvfp4_scalesearch_quantize(weight) if use_scalesearch_weights else nvfp4_naive_quantize(weight)
        ctx.save_for_backward(x_q, w_q, x, weight)
        ctx.has_bias = bias is not None
        ctx.grad_noise_floor = float(grad_noise_floor)
        ctx.stats_box = stats_box
        return F.linear(x_q, w_q, bias)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_q, w_q, x_fp, w_fp = ctx.saved_tensors
        g_fp = grad_output.float()
        g_norm = float(g_fp.norm().item())

        # Compute unbiased NVFP4 SR of grad_output and its exact analytic quantization noise std
        g_sr, sr_var_sum = nvfp4_stochastic_round(g_fp, return_variance=True)
        floor_var = (ctx.grad_noise_floor ** 2) * float(g_fp.numel())
        sigma_q = math.sqrt(max(sr_var_sum + floor_var, 0.0))
        threshold = math.sqrt(3.0) * sigma_q

        # sqrt(3)*sigma gradient-norm guard: fall back to BF16/FP32 when ||g||_2 < sqrt(3) * sigma_q
        if g_norm < threshold:
            ctx.stats_box["guard_fallback_count"] += 1
            ctx.stats_box["last_guard_triggered"] = True
            ctx.stats_box["last_grad_norm"] = g_norm
            ctx.stats_box["last_sigma_q"] = sigma_q
            g_use = g_fp
            w_use = w_fp.float()
            x_use = x_fp.float()
        else:
            ctx.stats_box["fp4_backward_count"] += 1
            ctx.stats_box["last_guard_triggered"] = False
            ctx.stats_box["last_grad_norm"] = g_norm
            ctx.stats_box["last_sigma_q"] = sigma_q
            g_use = g_sr.float()
            w_use = w_q.float()
            x_use = x_q.float()

        grad_x = torch.matmul(g_use, w_use).to(grad_output.dtype)
        g_2d = g_use.reshape(-1, g_use.shape[-1])
        x_2d = x_use.reshape(-1, x_use.shape[-1])
        grad_w = torch.matmul(g_2d.T, x_2d).to(w_fp.dtype)
        grad_b = g_2d.sum(dim=0).to(grad_output.dtype) if ctx.has_bias else None
        return grad_x, grad_w, grad_b, None, None, None


class FP4AllTheWayLinear(nn.Module):
    """FP4-All-The-Way linear layer: RTN NVFP4 forward + SR NVFP4 backward with `sqrt(3)*sigma` guard."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        use_scalesearch_weights: bool = False,
        grad_noise_floor: float = 1e-4,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.use_scalesearch_weights = bool(use_scalesearch_weights)
        self.grad_noise_floor = float(grad_noise_floor)

        self.weight = nn.Parameter(torch.empty(self.out_features, self.in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_features))
        else:
            self.register_parameter("bias", None)
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5.0))

        self._stats: dict[str, Any] = {
            "guard_fallback_count": 0,
            "fp4_backward_count": 0,
            "last_guard_triggered": False,
            "last_grad_norm": 0.0,
            "last_sigma_q": 0.0,
        }

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        use_scalesearch_weights: bool = False,
        grad_noise_floor: float = 1e-4,
    ) -> FP4AllTheWayLinear:
        mod = cls(
            linear.in_features,
            linear.out_features,
            bias=(linear.bias is not None),
            use_scalesearch_weights=use_scalesearch_weights,
            grad_noise_floor=grad_noise_floor,
        )
        with torch.no_grad():
            mod.weight.copy_(linear.weight)
            if linear.bias is not None and mod.bias is not None:
                mod.bias.copy_(linear.bias)
        return mod

    @property
    def guard_fallback_count(self) -> int:
        return int(self._stats["guard_fallback_count"])

    @property
    def fp4_backward_count(self) -> int:
        return int(self._stats["fp4_backward_count"])

    @property
    def last_guard_triggered(self) -> bool:
        return bool(self._stats["last_guard_triggered"])

    def diagnostics(self) -> dict[str, Any]:
        return dict(self._stats)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _FP4AllTheWayFunction.apply(
            x,
            self.weight,
            self.bias,
            self.use_scalesearch_weights,
            self.grad_noise_floor,
            self._stats,
        )
