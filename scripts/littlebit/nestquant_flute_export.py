#!/usr/bin/env python3
"""Python packers and GGUF exporters for NestQuant E8, FLUTE SRAM-LUT, QTIP Viterbi Trellis VQ,
and SVDQuant FP16 low-rank outlier branches.

Binary layouts and GGUF tensor/metadata names match 1-to-1 with:
  - src/llama-nestquant-qtip.h
  - src/llama-svdquant.h
  - ggml/src/ggml-cpu/ops.cpp
  - ggml/src/ggml-cuda/nestquant-flute.cu
  - src/llama-model.cpp (create_nestquant_e8_linear, create_flute_linear, create_qtip_linear)

All packers accept either a 2D weight matrix `[d_out, d_in]` or a 3D MoE expert stack
`[n_expert, d_out, d_in]` (NumPy/PyTorch row-major order; GGML stores dims reversed).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

CLIFF_CUSTOM_FORMATS: tuple[str, ...] = (
    "nestquant_e8_q2",
    "nestquant_e8_q4",
    "flute_2b",
    "flute_4b",
    "qtip_2b",
)

# ------------------------------------------------------------------------------------------------
# Exact Helpers (SplitMix64, Acklam inv_norm_cdf, group_size selection)
# ------------------------------------------------------------------------------------------------

_MASK64 = (1 << 64) - 1


def _splitmix64_step(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & _MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    z = (z ^ (z >> 31)) & _MASK64
    return state, z


def _inv_norm_cdf(p: float) -> float:
    """Acklam's rational approximation to Phi^{-1}(p), matching llama-nestquant-qtip.h."""
    if p <= 0.0:
        return -8.0
    if p >= 1.0:
        return 8.0
    a = (
        -3.969683028665376e01,  2.209460984245205e02,
        -2.759285104469687e02,  1.383577518672690e02,
        -3.066479806614716e01,  2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,  1.615858368580409e02,
        -1.556989798598866e02,  6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03, -3.223964580411365e-01,
        -2.400758277161838e00,  -2.549732539343734e00,
         4.374664141464968e00,   2.938163982698783e00,
    )
    d = (
         7.784695709041462e-03,  3.224671290700398e-01,
         2.445134137142996e00,   3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / (
            ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q) + 1.0
        )
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q / (
            (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r) + 1.0
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / (
        ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q) + 1.0
    )


def resolve_group_size(d_in: int, requested: int, align: int = 8) -> int:
    """Choose the largest valid group_size <= requested that divides d_in and is a multiple of align."""
    if d_in <= 0 or (d_in % align) != 0:
        raise ValueError(f"d_in={d_in} must be a positive multiple of {align}")
    gs = min(int(requested), int(d_in))
    gs = max(align, (gs // align) * align)
    while gs >= align:
        if (d_in % gs) == 0:
            return gs
        gs -= align
    return align


def _as_3d_f32(w: np.ndarray) -> tuple[np.ndarray, bool]:
    arr = np.asarray(w, dtype=np.float32)
    if arr.ndim == 2:
        return arr[None, :, :], False
    if arr.ndim == 3:
        return arr, True
    raise ValueError(f"Expected 2D [d_out, d_in] or 3D [n_expert, d_out, d_in] tensor, got shape {arr.shape}")


# ------------------------------------------------------------------------------------------------
# 1. SVDQuant Balanced FP16 Low-Rank Outlier Decomposition
# ------------------------------------------------------------------------------------------------

def svdquant_decompose_fp16(
    w: np.ndarray,
    rank: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, int]:
    """Decompose W into balanced FP16 low-rank factors (L1, L2) and smooth residual R = W - L1 @ L2.

    For 2D W [d_out, d_in]: returns (R [d_out, d_in], L1 [d_out, r] f16, L2 [r, d_in] f16, r).
    For 3D W [E, d_out, d_in]: returns (R [E, d_out, d_in], L1 [E, d_out, r] f16, L2 [E, r, d_in] f16, r).
    """
    w3, is_3d = _as_3d_f32(w)
    n_e, d_out, d_in = w3.shape
    r = max(0, min(int(rank), min(d_out, d_in)))
    if r == 0:
        return (w3.copy() if is_3d else w3[0].copy()), None, None, 0

    l1 = np.empty((n_e, d_out, r), dtype=np.float16)
    l2 = np.empty((n_e, r, d_in), dtype=np.float16)
    res = np.empty_like(w3, dtype=np.float32)

    for e in range(n_e):
        u, s, vh = np.linalg.svd(w3[e].astype(np.float64), full_matrices=False)
        sqrt_s = np.sqrt(np.maximum(s[:r], 0.0))
        l1_e = (u[:, :r] * sqrt_s[None, :]).astype(np.float16)
        l2_e = (sqrt_s[:, None] * vh[:r, :]).astype(np.float16)
        l1[e] = l1_e
        l2[e] = l2_e
        # Subtract exact FP16-rounded low-rank branch so FP16 rounding error is absorbed into residual.
        res[e] = (w3[e].astype(np.float64) - l1_e.astype(np.float64) @ l2_e.astype(np.float64)).astype(np.float32)

    if not is_3d:
        return res[0], l1[0], l2[0], r
    return res, l1, l2, r


# ------------------------------------------------------------------------------------------------
# 2. NestQuant 8D Gosset E8 Nested Lattice Codec (E8 / q*E8, q in {2, 3, 4})
# ------------------------------------------------------------------------------------------------

def _d8_closest_int_scaled_vec(y_num: np.ndarray, q: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact vectorized integer D8 closest-point for scaled y_num / (2*q), matching C++/CUDA bit-for-bit."""
    D = 2 * int(q)
    f = (y_num + q) // D  # Python/NumPy // is mathematical floor division toward -inf
    err = y_num - D * f
    odd = (np.sum(f, axis=-1) % 2) != 0
    if np.any(odd):
        err_odd = err[odd]
        best_k = np.argmax(np.abs(err_odd), axis=-1)  # first max matches C++ strict '>'
        rows = np.arange(err_odd.shape[0])
        step = np.where(err_odd[rows, best_k] >= 0, 1, -1).astype(np.int32)
        f_odd = f[odd].copy()
        f_odd[rows, best_k] += step
        f[odd] = f_odd
    e = y_num - D * f
    dist2 = np.sum(e.astype(np.int64) * e.astype(np.int64), axis=-1)
    return f, dist2


def e8_voronoi_decode_vec(u: np.ndarray, q: int) -> np.ndarray:
    """Exact vectorized integer Conway-Sloane Voronoi decoder for E8 / (q * E8).

    Args:
      u: integer array [..., 8] with entries in [0, q).
      q: nesting modulus (2, 3, or 4).
    Returns:
      float32 array [..., 8] bit-identical to llama_e8_voronoi_decode / nqf_e8_voronoi_decode_int.
    """
    ui = np.asarray(u, dtype=np.int32)
    h = ui[..., 7]
    y_2q = np.empty_like(ui, dtype=np.int32)
    y_2q[..., 0] = 4 * ui[..., 0] - 2 * ui[..., 1] + h
    y_2q[..., 1] = 2 * ui[..., 1] - 2 * ui[..., 2] + h
    y_2q[..., 2] = 2 * ui[..., 2] - 2 * ui[..., 3] + h
    y_2q[..., 3] = 2 * ui[..., 3] - 2 * ui[..., 4] + h
    y_2q[..., 4] = 2 * ui[..., 4] - 2 * ui[..., 5] + h
    y_2q[..., 5] = 2 * ui[..., 5] - 2 * ui[..., 6] + h
    y_2q[..., 6] = 2 * ui[..., 6]                  + h
    y_2q[..., 7] =                                   h

    f0, d0 = _d8_closest_int_scaled_vec(y_2q, q)
    g1, d1 = _d8_closest_int_scaled_vec(y_2q - q, q)

    choose0 = (d0 <= d1)[..., None]
    shift = np.where(choose0, 2 * f0, 2 * g1 + 1)
    return (0.5 * (y_2q - q * shift)).astype(np.float32)


def build_e8_q2_lut() -> np.ndarray:
    """Build exact 256-entry [256, 8] FP32 E8 / 2E8 Voronoi codeword table."""
    codes = np.arange(256, dtype=np.uint8)
    u = ((codes[:, None] >> np.arange(8, dtype=np.uint8)[None, :]) & 1).astype(np.int32)
    return e8_voronoi_decode_vec(u, 2)


def _d8_closest_f64_vec(x: np.ndarray) -> np.ndarray:
    f = np.floor(x + 0.5)
    delta = x - f
    odd = (np.sum(f.astype(np.int64), axis=-1) % 2) != 0
    if np.any(odd):
        d_odd = delta[odd]
        best_k = np.argmax(np.abs(d_odd), axis=-1)
        rows = np.arange(d_odd.shape[0])
        step = np.where(d_odd[rows, best_k] >= 0.0, 1.0, -1.0)
        f_odd = f[odd].copy()
        f_odd[rows, best_k] += step
        f[odd] = f_odd
    return f


def _e8_closest_f64_vec(x: np.ndarray) -> np.ndarray:
    p0 = _d8_closest_f64_vec(x)
    p1 = _d8_closest_f64_vec(x - 0.5) + 0.5
    d0 = np.sum((x - p0) ** 2, axis=-1)
    d1 = np.sum((x - p1) ** 2, axis=-1)
    return np.where((d0 <= d1)[..., None], p0, p1)


def _e8_point_to_coords_vec(p: np.ndarray) -> np.ndarray:
    p2 = np.rint(2.0 * p).astype(np.int64)
    c = np.empty_like(p2, dtype=np.int64)
    c[..., 7] = p2[..., 7]
    c[..., 6] = (p2[..., 6] - c[..., 7]) // 2
    c[..., 5] = (p2[..., 5] + 2 * c[..., 6] - c[..., 7]) // 2
    c[..., 4] = (p2[..., 4] + 2 * c[..., 5] - c[..., 7]) // 2
    c[..., 3] = (p2[..., 3] + 2 * c[..., 4] - c[..., 7]) // 2
    c[..., 2] = (p2[..., 2] + 2 * c[..., 3] - c[..., 7]) // 2
    c[..., 1] = (p2[..., 1] + 2 * c[..., 2] - c[..., 7]) // 2
    c[..., 0] = (p2[..., 0] + 2 * c[..., 1] - c[..., 7]) // 4
    return c


def _e8_coset_encode_q34_vec(y: np.ndarray, q: int) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized overload-safe E8 / (q * E8) coset encoder for q in {3, 4}."""
    y64 = np.asarray(y, dtype=np.float64)
    p_raw = _e8_closest_f64_vec(y64)
    coords = _e8_point_to_coords_vec(p_raw)
    u = np.mod(coords, q).astype(np.uint8)
    p_cand = e8_voronoi_decode_vec(u, q)
    in_v = np.all(np.abs(p_cand - p_raw) <= 1e-3, axis=-1)

    if not np.all(in_v):
        ov_idx = np.flatnonzero(~in_v)
        y_ov = y64.reshape(-1, 8)[ov_idx]
        u_best = u.reshape(-1, 8)[ov_idx].copy()
        p_best = p_cand.reshape(-1, 8)[ov_idx].copy()
        best_d2 = np.sum((y_ov - p_best) ** 2, axis=-1)

        lo = np.zeros((y_ov.shape[0],), dtype=np.float64)
        hi = np.ones((y_ov.shape[0],), dtype=np.float64)
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            ym = y_ov * mid[:, None]
            pm_raw = _e8_closest_f64_vec(ym)
            um = np.mod(_e8_point_to_coords_vec(pm_raw), q).astype(np.uint8)
            pm = e8_voronoi_decode_vec(um, q)
            ok = np.all(np.abs(pm - pm_raw) <= 1e-3, axis=-1)
            d2 = np.sum((y_ov - pm) ** 2, axis=-1)
            imp = d2 < best_d2
            if np.any(imp):
                best_d2[imp] = d2[imp]
                u_best[imp] = um[imp]
                p_best[imp] = pm[imp]
            lo = np.where(ok, mid, lo)
            hi = np.where(ok, hi, mid)

        for mult in (0.85, 0.92, 0.97, 1.02, 1.06, 1.12):
            t = lo * mult
            valid = (t > 0.0) & (t < 1.0)
            if not np.any(valid):
                continue
            yt = y_ov[valid] * t[valid, None]
            pt_raw = _e8_closest_f64_vec(yt)
            ut = np.mod(_e8_point_to_coords_vec(pt_raw), q).astype(np.uint8)
            pt = e8_voronoi_decode_vec(ut, q)
            d2 = np.sum((y_ov[valid] - pt) ** 2, axis=-1)
            v_pos = np.flatnonzero(valid)
            imp = d2 < best_d2[v_pos]
            if np.any(imp):
                upd = v_pos[imp]
                best_d2[upd] = d2[imp]
                u_best[upd] = ut[imp]
                p_best[upd] = pt[imp]

        u_flat = u.reshape(-1, 8)
        p_flat = p_cand.reshape(-1, 8)
        u_flat[ov_idx] = u_best
        p_flat[ov_idx] = p_best

    return u, p_cand


def pack_e8_q2_codes(u: np.ndarray) -> np.ndarray:
    """Pack uint8 u[..., 8] (bits in {0,1}) -> uint8 codes[...] matching llama_e8_pack_q2_code."""
    ui = (np.asarray(u, dtype=np.uint8) & 1)
    shifts = np.arange(8, dtype=np.uint8)
    return np.sum(ui << shifts, axis=-1, dtype=np.uint8)


def pack_e8_q4_codes(u: np.ndarray) -> np.ndarray:
    """Pack uint8 u[..., 8] (vals in 0..3) -> uint16 codes[...] matching llama_e8_pack_q4_code."""
    ui = (np.asarray(u, dtype=np.uint16) & 3)
    shifts = (2 * np.arange(8, dtype=np.uint16))
    return np.sum(ui << shifts, axis=-1, dtype=np.uint16)


def pack_e8_q3_codes(u: np.ndarray) -> np.ndarray:
    """Pack uint8 u[..., 8] (vals in 0..2) -> uint16 codes[...] matching llama_e8_pack_q3_code."""
    ui = np.asarray(u, dtype=np.uint16)
    pows = np.array([3**i for i in range(8)], dtype=np.uint16)
    return np.sum(ui * pows, axis=-1, dtype=np.uint16)


def pack_nestquant_e8(
    w: np.ndarray,
    *,
    q: int = 4,
    group_size: int = 128,
    svdquant_rank: int = 0,
) -> dict[str, Any]:
    """Quantize a 2D [d_out, d_in] or 3D [E, d_out, d_in] weight tensor into NestQuant E8 (+ optional SVDQuant)."""
    if q not in (2, 3, 4):
        raise ValueError(f"NestQuant E8 q must be 2, 3, or 4, got {q}")
    w3, is_3d = _as_3d_f32(w)
    n_e, d_out, d_in = w3.shape
    gs = resolve_group_size(d_in, group_size, align=8)

    res_in, l1, l2, rank = svdquant_decompose_fp16(w3, svdquant_rank)
    n_groups = d_in // gs
    grp_blks8 = gs // 8
    n_blocks8 = d_in // 8

    # [n_e, d_out, n_groups, grp_blks8, 8]
    g_w = res_in.reshape(n_e, d_out, n_groups, grp_blks8, 8)
    rms = np.sqrt(np.mean(g_w.astype(np.float64) ** 2, axis=(-2, -1)))  # [n_e, d_out, n_groups]
    nonzero = rms >= 1e-12

    c_q = {2: 1.85, 3: 1.22, 4: 0.90}[q]
    scale_mults = (0.72, 0.82, 0.91, 1.00, 1.10, 1.22, 1.38)

    best_scales_f16 = np.zeros((n_e, d_out, n_groups), dtype=np.float16)
    best_mse = np.full((n_e, d_out, n_groups), np.inf, dtype=np.float64)
    best_codes = np.zeros(
        (n_e, d_out, n_groups, grp_blks8),
        dtype=np.uint8 if q == 2 else np.uint16,
    )

    q2_lut = build_e8_q2_lut() if q == 2 else None
    q2_lut_norm2 = np.sum(q2_lut.astype(np.float32) ** 2, axis=-1) if q == 2 else None

    for mult in scale_mults:
        sc_f16 = np.where(nonzero, (c_q * rms * mult).astype(np.float16), np.float16(0.0)).astype(np.float16)
        sc_f32 = sc_f16.astype(np.float32)
        valid_g = nonzero & (sc_f32 > 0.0)
        if not np.any(valid_g):
            continue

        # Gather only valid groups to avoid dividing by zero
        vg_w = g_w[valid_g]                  # [G, grp_blks8, 8]
        vg_sc = sc_f32[valid_g]              # [G]
        y = vg_w / vg_sc[:, None, None]      # [G, grp_blks8, 8]

        if q == 2:
            # Exact nearest-codebook search over 256 E8/2E8 Voronoi codewords
            y_flat = y.reshape(-1, 8).astype(np.float32)
            # ||y - c||^2 = ||y||^2 + ||c||^2 - 2 y @ c^T
            # Process in chunks to bound peak RAM on large stacks
            n_pts = y_flat.shape[0]
            c_idx = np.empty((n_pts,), dtype=np.uint8)
            chunk = 65536
            for start in range(0, n_pts, chunk):
                end = min(start + chunk, n_pts)
                yc = y_flat[start:end] @ q2_lut.T  # [C, 256]
                d2 = q2_lut_norm2[None, :] - 2.0 * yc
                c_idx[start:end] = np.argmin(d2, axis=-1).astype(np.uint8)
            p = q2_lut[c_idx].reshape(vg_w.shape)
            codes_cand = c_idx.reshape(vg_w.shape[0], grp_blks8)
        else:
            u, p = _e8_coset_encode_q34_vec(y, q)
            codes_cand = pack_e8_q3_codes(u) if q == 3 else pack_e8_q4_codes(u)

        diff = vg_w.astype(np.float64) - (vg_sc[:, None, None].astype(np.float64) * p.astype(np.float64))
        mse = np.sum(diff * diff, axis=(-2, -1))  # [G]

        vg_pos = np.nonzero(valid_g)
        cur_best = best_mse[vg_pos]
        imp = mse < cur_best
        if np.any(imp):
            imp_pos = tuple(idx[imp] for idx in vg_pos)
            best_mse[imp_pos] = mse[imp]
            best_scales_f16[imp_pos] = sc_f16[imp_pos]
            best_codes[imp_pos] = codes_cand[imp]

    codes_out = best_codes.reshape(n_e, d_out, n_blocks8)
    if not is_3d:
        codes_out = codes_out[0]
        scales_out = best_scales_f16[0]
        l1_out = l1[0] if l1 is not None else None
        l2_out = l2[0] if l2 is not None else None
    else:
        scales_out = best_scales_f16
        l1_out = l1
        l2_out = l2

    return {
        "format": f"nestquant_e8_q{q}",
        "codes": codes_out,        # uint8 (q=2) or uint16 (q=3/4) [..., d_out, d_in/8]
        "scales": scales_out,      # float16 [..., d_out, d_in/gs]
        "l1": l1_out,              # optional float16 [..., d_out, rank]
        "l2": l2_out,              # optional float16 [..., rank, d_in]
        "q": int(q),
        "group_size": int(gs),
        "d_in": int(d_in),
        "d_out": int(d_out),
        "rank": int(rank),
        "hadamard_dim": 0,
    }


def decode_nestquant_e8(packed: dict[str, Any]) -> np.ndarray:
    """Dequantize a packed NestQuant E8 dict back to FP32 weights (including optional SVDQuant L1 @ L2)."""
    q = int(packed["q"])
    gs = int(packed["group_size"])
    codes = np.asarray(packed["codes"])
    scales = np.asarray(packed["scales"], dtype=np.float16).astype(np.float32)
    is_3d = codes.ndim == 3
    if not is_3d:
        codes = codes[None, :, :]
        scales = scales[None, :, :]
    n_e, d_out, n_blocks8 = codes.shape
    d_in = n_blocks8 * 8
    n_groups = d_in // gs
    grp_blks8 = gs // 8

    if q == 2:
        lut = build_e8_q2_lut()
        p = lut[codes.view(np.uint8)]  # [E, d_out, n_blocks8, 8]
    elif q == 3:
        v = codes.view(np.uint16).copy()
        u = np.empty(v.shape + (8,), dtype=np.uint8)
        for i in range(8):
            u[..., i] = (v % 3).astype(np.uint8)
            v //= 3
        p = e8_voronoi_decode_vec(u, 3)
    else:
        v = codes.view(np.uint16)
        u = ((v[..., None] >> (2 * np.arange(8, dtype=np.uint16))) & 3).astype(np.uint8)
        p = e8_voronoi_decode_vec(u, 4)

    w = (p.reshape(n_e, d_out, n_groups, grp_blks8, 8) * scales[:, :, :, None, None]).reshape(n_e, d_out, d_in)
    if packed.get("l1") is not None and packed.get("l2") is not None and int(packed.get("rank", 0)) > 0:
        l1 = np.asarray(packed["l1"], dtype=np.float16).astype(np.float32)
        l2 = np.asarray(packed["l2"], dtype=np.float16).astype(np.float32)
        if not is_3d:
            l1 = l1[None, :, :]
            l2 = l2[None, :, :]
        w = w + np.matmul(l1, l2)
    return w.astype(np.float32) if is_3d else w[0].astype(np.float32)


def write_nestquant_e8_gguf(writer: Any, base_name: str, packed: dict[str, Any]) -> None:
    """Write NestQuant E8 (+ optional SVDQuant) tensors & metadata matching src/llama-model.cpp."""
    q = int(packed["q"])
    codes = np.ascontiguousarray(packed["codes"])
    codes_ggml = codes.view(np.int8) if q == 2 else codes.view(np.int16)
    scales = np.ascontiguousarray(packed["scales"], dtype=np.float16)

    writer.add_tensor(f"{base_name}.e8.codes", codes_ggml)
    writer.add_tensor(f"{base_name}.e8.scales", scales)

    rank = int(packed.get("rank", 0))
    if rank > 0 and packed.get("l1") is not None and packed.get("l2") is not None:
        writer.add_tensor(f"{base_name}.svdq.l1", np.ascontiguousarray(packed["l1"], dtype=np.float16))
        writer.add_tensor(f"{base_name}.svdq.l2", np.ascontiguousarray(packed["l2"], dtype=np.float16))

    writer.add_uint32(f"nestquant.{base_name}.q", q)
    writer.add_uint32(f"nestquant.{base_name}.group_size", int(packed["group_size"]))
    writer.add_uint32(f"nestquant.{base_name}.rank", rank)
    writer.add_uint32(f"nestquant.{base_name}.hadamard_dim", int(packed.get("hadamard_dim", 0)))


# ------------------------------------------------------------------------------------------------
# 3. FLUTE Pre-Expanded SRAM-LUT Packing (2-bit & 4-bit + Optional SVDQuant)
# ------------------------------------------------------------------------------------------------

def flute_default_codebook(bits: int) -> np.ndarray:
    """Exact Max (1960) Gaussian Lloyd-Max centroids matching llama_flute_default_codebook."""
    if bits == 2:
        return np.array([-1.5104176, -0.4527800, 0.4527800, 1.5104176], dtype=np.float32)
    if bits == 4:
        return np.array([
            -2.7325900, -2.0690100, -1.6180400, -1.2562000,
            -0.9423400, -0.6567600, -0.3880500, -0.1284000,
             0.1284000,  0.3880500,  0.6567600,  0.9423400,
             1.2562000,  1.6180400,  2.0690100,  2.7325900,
        ], dtype=np.float32)
    raise ValueError(f"FLUTE bits must be 2 or 4, got {bits}")


def flute_build_vec_lut(scalar_lut: np.ndarray, bits: int) -> np.ndarray:
    """Build [256 * (8 // bits)] FP32 pre-expanded byte -> vector LUT matching llama_flute_build_vec_lut."""
    sl = np.asarray(scalar_lut, dtype=np.float32).reshape(-1)
    b = np.arange(256, dtype=np.int32)
    if bits == 2:
        out = np.empty((256, 4), dtype=np.float32)
        out[:, 0] = sl[(b >> 0) & 3]
        out[:, 1] = sl[(b >> 2) & 3]
        out[:, 2] = sl[(b >> 4) & 3]
        out[:, 3] = sl[(b >> 6) & 3]
        return out.reshape(-1)
    if bits == 4:
        out = np.empty((256, 2), dtype=np.float32)
        out[:, 0] = sl[(b >> 0) & 15]
        out[:, 1] = sl[(b >> 4) & 15]
        return out.reshape(-1)
    raise ValueError(f"FLUTE bits must be 2 or 4, got {bits}")


def pack_flute(
    w: np.ndarray,
    *,
    bits: int = 2,
    group_size: int = 128,
    svdquant_rank: int = 0,
    custom_lut: np.ndarray | None = None,
) -> dict[str, Any]:
    """Quantize a 2D [d_out, d_in] or 3D [E, d_out, d_in] tensor into FLUTE SRAM-LUT (+ optional SVDQuant)."""
    if bits not in (2, 4):
        raise ValueError(f"FLUTE bits must be 2 or 4, got {bits}")
    w3, is_3d = _as_3d_f32(w)
    n_e, d_out, d_in = w3.shape
    gs = resolve_group_size(d_in, group_size, align=4)

    res_in, l1, l2, rank = svdquant_decompose_fp16(w3, svdquant_rank)
    scalar_lut = (
        np.asarray(custom_lut, dtype=np.float32).reshape(1 << bits)
        if custom_lut is not None
        else flute_default_codebook(bits)
    )
    vec_lut = flute_build_vec_lut(scalar_lut, bits)

    n_groups = d_in // gs
    vals_per_byte = 8 // bits
    k_bytes = d_in // vals_per_byte

    g_w = res_in.reshape(n_e, d_out, n_groups, gs)
    rms = np.sqrt(np.mean(g_w.astype(np.float64) ** 2, axis=-1))
    nonzero = rms >= 1e-12
    cb_rms = float(math.sqrt(max(float(np.mean(scalar_lut.astype(np.float64) ** 2)), 1e-6)))

    scale = np.where(nonzero, rms / cb_rms, 0.0).astype(np.float32)
    sl64 = scalar_lut.astype(np.float64)

    # 3 iterations of alternating nearest-centroid + closed-form least-squares scale update
    for _ in range(3):
        sc_f16 = scale.astype(np.float16)
        sc = np.where(nonzero, np.maximum(sc_f16.astype(np.float32), 1e-6), 1.0)
        y = g_w / sc[..., None]
        idx = np.argmin(np.abs(y[..., None] - scalar_lut[None, None, None, None, :]), axis=-1)
        c = sl64[idx]
        num = np.sum(g_w.astype(np.float64) * c, axis=-1)
        den = np.sum(c * c, axis=-1)
        upd = nonzero & (den > 1e-12) & (num > 0.0)
        scale = np.where(upd, (num / np.where(upd, den, 1.0)).astype(np.float32), sc)

    scales_f16 = np.where(nonzero, scale.astype(np.float16), np.float16(0.0)).astype(np.float16)
    sc_final = scales_f16.astype(np.float32)
    valid = nonzero & (sc_final > 0.0)
    y_final = np.where(valid[..., None], g_w / np.where(valid, sc_final, 1.0)[..., None], 0.0)
    idx_final = np.where(
        valid[..., None],
        np.argmin(np.abs(y_final[..., None] - scalar_lut[None, None, None, None, :]), axis=-1),
        0,
    ).astype(np.uint8)

    idx_row = idx_final.reshape(n_e, d_out, d_in)
    if bits == 2:
        i4 = idx_row.reshape(n_e, d_out, k_bytes, 4)
        packed_u8 = (
            (i4[..., 0] & 3)
            | ((i4[..., 1] & 3) << 2)
            | ((i4[..., 2] & 3) << 4)
            | ((i4[..., 3] & 3) << 6)
        ).astype(np.uint8)
    else:
        i2 = idx_row.reshape(n_e, d_out, k_bytes, 2)
        packed_u8 = ((i2[..., 0] & 15) | ((i2[..., 1] & 15) << 4)).astype(np.uint8)

    if not is_3d:
        packed_out = packed_u8[0]
        scales_out = scales_f16[0]
        l1_out = l1[0] if l1 is not None else None
        l2_out = l2[0] if l2 is not None else None
    else:
        packed_out = packed_u8
        scales_out = scales_f16
        l1_out = l1
        l2_out = l2

    return {
        "format": f"flute_{bits}b",
        "packed": packed_out,      # uint8 [..., d_out, d_in / vals_per_byte]
        "scales": scales_out,      # float16 [..., d_out, d_in / gs]
        "vec_lut": vec_lut,        # float32 [256 * vals_per_byte]
        "l1": l1_out,              # optional float16 [..., d_out, rank]
        "l2": l2_out,              # optional float16 [..., rank, d_in]
        "bits": int(bits),
        "group_size": int(gs),
        "d_in": int(d_in),
        "d_out": int(d_out),
        "rank": int(rank),
    }


def decode_flute(packed: dict[str, Any]) -> np.ndarray:
    """Dequantize a packed FLUTE dict back to FP32 weights (including optional SVDQuant L1 @ L2)."""
    bits = int(packed["bits"])
    gs = int(packed["group_size"])
    vpb = 8 // bits
    p_u8 = np.asarray(packed["packed"]).view(np.uint8)
    scales = np.asarray(packed["scales"], dtype=np.float16).astype(np.float32)
    vec_lut = np.asarray(packed["vec_lut"], dtype=np.float32).reshape(256, vpb)
    is_3d = p_u8.ndim == 3
    if not is_3d:
        p_u8 = p_u8[None, :, :]
        scales = scales[None, :, :]
    n_e, d_out, k_bytes = p_u8.shape
    d_in = k_bytes * vpb
    n_groups = d_in // gs
    vals = vec_lut[p_u8].reshape(n_e, d_out, n_groups, gs)
    w = (vals * scales[:, :, :, None]).reshape(n_e, d_out, d_in)
    if packed.get("l1") is not None and packed.get("l2") is not None and int(packed.get("rank", 0)) > 0:
        l1 = np.asarray(packed["l1"], dtype=np.float16).astype(np.float32)
        l2 = np.asarray(packed["l2"], dtype=np.float16).astype(np.float32)
        if not is_3d:
            l1 = l1[None, :, :]
            l2 = l2[None, :, :]
        w = w + np.matmul(l1, l2)
    return w.astype(np.float32) if is_3d else w[0].astype(np.float32)


def write_flute_gguf(writer: Any, base_name: str, packed: dict[str, Any]) -> None:
    """Write FLUTE SRAM-LUT (+ optional SVDQuant) tensors & metadata matching src/llama-model.cpp."""
    p_i8 = np.ascontiguousarray(packed["packed"]).view(np.int8)
    scales = np.ascontiguousarray(packed["scales"], dtype=np.float16)
    vec_lut = np.ascontiguousarray(packed["vec_lut"], dtype=np.float32)

    writer.add_tensor(f"{base_name}.flute.packed", p_i8)
    writer.add_tensor(f"{base_name}.flute.scales", scales)
    writer.add_tensor(f"{base_name}.flute.vec_lut", vec_lut)

    rank = int(packed.get("rank", 0))
    if rank > 0 and packed.get("l1") is not None and packed.get("l2") is not None:
        writer.add_tensor(f"{base_name}.svdq.l1", np.ascontiguousarray(packed["l1"], dtype=np.float16))
        writer.add_tensor(f"{base_name}.svdq.l2", np.ascontiguousarray(packed["l2"], dtype=np.float16))

    writer.add_uint32(f"flute.{base_name}.bits", int(packed["bits"]))
    writer.add_uint32(f"flute.{base_name}.group_size", int(packed["group_size"]))
    writer.add_uint32(f"flute.{base_name}.rank", rank)


# ------------------------------------------------------------------------------------------------
# 4. QTIP Viterbi Bitshift Trellis VQ
# ------------------------------------------------------------------------------------------------

def qtip_build_gaussian_codebook(L: int = 10, seed: int = 0x51544950) -> np.ndarray:
    """Build deterministic stratified Gaussian-matched codebook matching llama_qtip_build_gaussian_codebook."""
    n_states = 1 << int(L)
    vals = np.array([_inv_norm_cdf((i + 0.5) / float(n_states)) for i in range(n_states)], dtype=np.float64)
    vals -= vals.mean()
    inv_std = 1.0 / math.sqrt(float(np.mean(vals * vals)))
    cb = (vals * inv_std).astype(np.float32)

    st = (int(seed) ^ 0xA5A5A5A55A5A5A5A) & _MASK64
    for i in range(n_states - 1, 0, -1):
        st, z = _splitmix64_step(st)
        j = z % (i + 1)
        cb[i], cb[j] = cb[j], cb[i]
    return cb


def _pack_qtip_row_symbols(syms: np.ndarray, R: int) -> np.ndarray:
    """Pack symbol indices [..., d_in] (values in 0..2^R-1) LSB-first per row into uint8 [..., ceil(d_in*R/8)]."""
    d_in = syms.shape[-1]
    row_bytes = (d_in * R + 7) // 8
    lead = syms.shape[:-1]
    s_flat = syms.reshape(-1, d_in).astype(np.uint8)
    n_rows = s_flat.shape[0]

    if R == 2 and (d_in % 4) == 0:
        s4 = s_flat.reshape(n_rows, row_bytes, 4)
        out = (
            (s4[:, :, 0] & 3)
            | ((s4[:, :, 1] & 3) << 2)
            | ((s4[:, :, 2] & 3) << 4)
            | ((s4[:, :, 3] & 3) << 6)
        ).astype(np.uint8)
        return out.reshape(lead + (row_bytes,))

    if R == 4 and (d_in % 2) == 0:
        s2 = s_flat.reshape(n_rows, row_bytes, 2)
        out = ((s2[:, :, 0] & 15) | ((s2[:, :, 1] & 15) << 4)).astype(np.uint8)
        return out.reshape(lead + (row_bytes,))

    out = np.zeros((n_rows, row_bytes), dtype=np.uint8)
    for k in range(d_in):
        bit_pos = k * R
        sk = s_flat[:, k]
        for b in range(R):
            bp = bit_pos + b
            out[:, bp >> 3] |= (((sk >> b) & 1) << (bp & 7)).astype(np.uint8)
    return out.reshape(lead + (row_bytes,))


def pack_qtip(
    w: np.ndarray,
    *,
    L: int = 10,
    R: int = 2,
    group_size: int = 256,
    codebook_seed: int = 0x51544950,
) -> dict[str, Any]:
    """Quantize a 2D [d_out, d_in] or 3D [E, d_out, d_in] tensor with exact QTIP Viterbi DP."""
    if not (1 <= R <= 4 and R <= L <= 12):
        raise ValueError(f"Invalid QTIP trellis parameters L={L}, R={R}")
    w3, is_3d = _as_3d_f32(w)
    n_e, d_out, d_in = w3.shape
    gs = resolve_group_size(d_in, group_size, align=4)

    codebook = qtip_build_gaussian_codebook(L, codebook_seed)
    n_states = 1 << L
    n_branch = 1 << R
    n_low = n_states >> R  # 2^(L-R)
    sym_mask = n_branch - 1
    hi_shift = L - R
    n_groups = d_in // gs

    g_w = w3.reshape(-1, gs)  # [B, gs] where B = n_e * d_out * n_groups
    B = g_w.shape[0]
    scales_f16 = np.zeros((B,), dtype=np.float16)
    init_states_u16 = np.zeros((B,), dtype=np.uint16)
    all_syms = np.zeros((B, gs), dtype=np.uint8)

    # Precompute base_prev index for every s_next in [0, n_states): base_prev = s_next >> R
    base_prev_idx = np.arange(n_states, dtype=np.int32) >> R
    cb_f32 = codebook.astype(np.float32)

    # Batch groups in chunks to bound backpointer memory: chunk * gs * n_states * 2 bytes
    target_bytes = 64 * 1024 * 1024
    chunk_b = max(1, min(B, target_bytes // max(1, gs * n_states * 2)))

    for b0 in range(0, B, chunk_b):
        b1 = min(b0 + chunk_b, B)
        gw = g_w[b0:b1]  # [C, gs]
        C = gw.shape[0]
        rms = np.sqrt(np.mean(gw.astype(np.float64) ** 2, axis=-1))
        nz = rms >= 1e-12
        if not np.any(nz):
            continue

        nz_pos = np.flatnonzero(nz)
        gw_nz = gw[nz_pos]  # [M, gs]
        M = gw_nz.shape[0]
        sc = rms[nz_pos].astype(np.float16).astype(np.float32)
        backptr = np.empty((gs, M, n_states), dtype=np.uint16)
        seq_syms = np.empty((M, gs), dtype=np.uint8)
        seq_vals = np.empty((M, gs), dtype=np.float32)
        init_st = np.zeros((M,), dtype=np.uint16)
        rows_m = np.arange(M, dtype=np.int32)

        for _pass in range(2):
            valid = sc > 0.0
            inv_sc = np.where(valid, 1.0 / np.where(valid, sc, 1.0), 0.0).astype(np.float32)
            dp = np.zeros((M, n_states), dtype=np.float32)

            for t in range(gs):
                # dp[:, h * n_low + base] for h in 0..n_branch-1, base in 0..n_low-1
                dp_view = dp.reshape(M, n_branch, n_low)
                best_h = np.argmin(dp_view, axis=1)  # [M, n_low]
                best_c_low = np.take_along_axis(dp_view, best_h[:, None, :], axis=1)[:, 0, :]  # [M, n_low]
                best_p_low = (
                    (best_h.astype(np.uint16) << hi_shift)
                    | np.arange(n_low, dtype=np.uint16)[None, :]
                )  # [M, n_low]

                # Expand across s_next (every group of n_branch consecutive states shares base_prev = s_next >> R)
                best_c = best_c_low[:, base_prev_idx]  # [M, n_states]
                backptr[t] = best_p_low[:, base_prev_idx]

                y_t = gw_nz[:, t] * inv_sc  # [M]
                diff = y_t[:, None] - cb_f32[None, :]
                dp = best_c + diff * diff

            cur_s = np.argmin(dp, axis=1).astype(np.int32)  # [M]
            for t in range(gs - 1, -1, -1):
                seq_syms[:, t] = (cur_s & sym_mask).astype(np.uint8)
                seq_vals[:, t] = cb_f32[cur_s]
                cur_s = backptr[t, rows_m, cur_s].astype(np.int32)
            init_st = cur_s.astype(np.uint16)

            num = np.sum(gw_nz.astype(np.float64) * seq_vals.astype(np.float64), axis=-1)
            den = np.sum(seq_vals.astype(np.float64) ** 2, axis=-1)
            upd = (den > 1e-12) & (num > 0.0)
            next_sc = np.where(upd, (num / np.where(upd, den, 1.0)).astype(np.float16).astype(np.float32), sc)
            sc = next_sc

        scales_f16[b0 + nz_pos] = sc.astype(np.float16)
        init_states_u16[b0 + nz_pos] = init_st
        all_syms[b0 + nz_pos] = seq_syms

    syms_row = all_syms.reshape(n_e, d_out, d_in)
    packed_u8 = _pack_qtip_row_symbols(syms_row, R)
    scales_3d = scales_f16.reshape(n_e, d_out, n_groups)
    init_3d = init_states_u16.reshape(n_e, d_out, n_groups)

    if not is_3d:
        packed_out = packed_u8[0]
        scales_out = scales_3d[0]
        init_out = init_3d[0]
    else:
        packed_out = packed_u8
        scales_out = scales_3d
        init_out = init_3d

    return {
        "format": f"qtip_{R}b",
        "packed": packed_out,          # uint8 [..., d_out, ceil(d_in*R/8)]
        "scales": scales_out,          # float16 [..., d_out, n_groups]
        "init_states": init_out,       # uint16 [..., d_out, n_groups]
        "codebook": codebook,          # float32 [1 << L]
        "d_in": int(d_in),
        "d_out": int(d_out),
        "L": int(L),
        "R": int(R),
        "group_size": int(gs),
    }


def decode_qtip(packed: dict[str, Any]) -> np.ndarray:
    """Dequantize a packed QTIP dict back to FP32 weights."""
    d_in = int(packed["d_in"])
    L = int(packed["L"])
    R = int(packed["R"])
    gs = int(packed["group_size"])
    p_u8 = np.asarray(packed["packed"]).view(np.uint8)
    scales = np.asarray(packed["scales"], dtype=np.float16).astype(np.float32)
    init_states = np.asarray(packed["init_states"]).view(np.uint16)
    codebook = np.asarray(packed["codebook"], dtype=np.float32)

    is_3d = p_u8.ndim == 3
    if not is_3d:
        p_u8 = p_u8[None, :, :]
        scales = scales[None, :, :]
        init_states = init_states[None, :, :]
    n_e, d_out, _ = p_u8.shape
    n_groups = d_in // gs
    state_mask = (1 << L) - 1
    sym_mask = (1 << R) - 1

    # Unpack symbols per row
    p_flat = p_u8.reshape(-1, p_u8.shape[-1])
    n_rows = p_flat.shape[0]
    syms = np.zeros((n_rows, d_in), dtype=np.uint32)
    for k in range(d_in):
        bit_pos = k * R
        byte_i = bit_pos >> 3
        bit_off = bit_pos & 7
        word = p_flat[:, byte_i].astype(np.uint32)
        if bit_off + R > 8:
            word |= p_flat[:, byte_i + 1].astype(np.uint32) << 8
        syms[:, k] = (word >> bit_off) & sym_mask

    syms_g = syms.reshape(n_e, d_out, n_groups, gs)
    st = (init_states.astype(np.uint32) & state_mask).copy()
    out = np.empty((n_e, d_out, n_groups, gs), dtype=np.float32)
    for t in range(gs):
        st = ((st << R) | syms_g[:, :, :, t]) & state_mask
        out[:, :, :, t] = codebook[st]
    w = (out * scales[:, :, :, None]).reshape(n_e, d_out, d_in)
    return w.astype(np.float32) if is_3d else w[0].astype(np.float32)


def write_qtip_gguf(writer: Any, base_name: str, packed: dict[str, Any]) -> None:
    """Write QTIP Viterbi trellis tensors & metadata matching src/llama-model.cpp."""
    writer.add_tensor(f"{base_name}.qtip.packed", np.ascontiguousarray(packed["packed"]).view(np.int8))
    writer.add_tensor(f"{base_name}.qtip.scales", np.ascontiguousarray(packed["scales"], dtype=np.float16))
    writer.add_tensor(f"{base_name}.qtip.init_states", np.ascontiguousarray(packed["init_states"]).view(np.int16))
    writer.add_tensor(f"{base_name}.qtip.codebook", np.ascontiguousarray(packed["codebook"], dtype=np.float32))

    writer.add_uint32(f"qtip.{base_name}.d_in", int(packed["d_in"]))
    writer.add_uint32(f"qtip.{base_name}.L", int(packed["L"]))
    writer.add_uint32(f"qtip.{base_name}.R", int(packed["R"]))
    writer.add_uint32(f"qtip.{base_name}.group_size", int(packed["group_size"]))


# ------------------------------------------------------------------------------------------------
# Unified Dispatcher for glm53_moe.py / hybrid_evopress.py
# ------------------------------------------------------------------------------------------------

def quantize_and_write_gguf(
    writer: Any,
    base_name: str,
    w: np.ndarray,
    *,
    fmt: str,
    group_size: int = 128,
    svdquant_rank: int = 0,
    qtip_L: int = 10,
) -> dict[str, Any]:
    """Quantize `w` into one of `CLIFF_CUSTOM_FORMATS` and emit all tensors & metadata into `writer`."""
    f = fmt.lower()
    if f == "nestquant_e8_q2":
        packed = pack_nestquant_e8(w, q=2, group_size=group_size, svdquant_rank=svdquant_rank)
        write_nestquant_e8_gguf(writer, base_name, packed)
        return packed
    if f == "nestquant_e8_q4":
        packed = pack_nestquant_e8(w, q=4, group_size=group_size, svdquant_rank=svdquant_rank)
        write_nestquant_e8_gguf(writer, base_name, packed)
        return packed
    if f == "flute_2b":
        packed = pack_flute(w, bits=2, group_size=group_size, svdquant_rank=svdquant_rank)
        write_flute_gguf(writer, base_name, packed)
        return packed
    if f == "flute_4b":
        packed = pack_flute(w, bits=4, group_size=group_size, svdquant_rank=svdquant_rank)
        write_flute_gguf(writer, base_name, packed)
        return packed
    if f == "qtip_2b":
        packed = pack_qtip(w, L=qtip_L, R=2, group_size=group_size)
        write_qtip_gguf(writer, base_name, packed)
        return packed
    raise ValueError(f"Unsupported custom cliff format {fmt!r}; expected one of {CLIFF_CUSTOM_FORMATS}")
