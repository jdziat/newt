"""TriS-MoE Null-Space Quantization, Shared Spectral Backbone, KBVQ-MoE Bias,
and Sub-1-Bit Entropy-Coded Weights (Golomb-Rice, 4-Lane rANS, NWC Shared Decoder).

Designed to match the C++17 Llama runtime headers bit-for-bit:
  - src/llama-trismoe.h
  - src/llama-entropy-weights.h
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    _HAS_TORCH = False


ArrayLike = Union[np.ndarray, "torch.Tensor"]


def _to_numpy_f64(x: ArrayLike) -> np.ndarray:
    if _HAS_TORCH and isinstance(x, torch.Tensor):
        return x.detach().cpu().to(torch.float64).numpy()
    return np.asarray(x, dtype=np.float64)


def _to_numpy_f32(x: ArrayLike) -> np.ndarray:
    if _HAS_TORCH and isinstance(x, torch.Tensor):
        return x.detach().cpu().to(torch.float32).numpy()
    return np.asarray(x, dtype=np.float32)


def _match_type(arr: np.ndarray, ref: ArrayLike) -> ArrayLike:
    if _HAS_TORCH and isinstance(ref, torch.Tensor):
        return torch.from_numpy(np.ascontiguousarray(arr)).to(device=ref.device, dtype=ref.dtype)
    return arr.astype(np.asarray(ref).dtype, copy=False)


# =================================================================================================
# 1. TriS-MoE Null-Space Quantization Error Projection
# =================================================================================================


def quantize_1bit_rowwise(W: np.ndarray) -> np.ndarray:
    """1-bit row-wise sign * mean-abs quantizer."""
    w = np.asarray(W, dtype=np.float64)
    scales = np.mean(np.abs(w), axis=-1, keepdims=True)
    signs = np.where(w >= 0.0, 1.0, -1.0)
    return (signs * scales).astype(np.float32)


def quantize_ternary_rowwise(W: np.ndarray, deadzone_factor: float = 0.7) -> np.ndarray:
    """Ternary TQ1_58 row-wise quantizer {-alpha, 0, +alpha}."""
    w = np.asarray(W, dtype=np.float64)
    thresh = deadzone_factor * np.mean(np.abs(w), axis=-1, keepdims=True)
    mask = np.abs(w) > thresh
    nz_cnt = np.maximum(1, np.sum(mask, axis=-1, keepdims=True))
    alpha = np.sum(np.abs(w) * mask, axis=-1, keepdims=True) / nz_cnt
    q = np.where(w > thresh, alpha, np.where(w < -thresh, -alpha, 0.0))
    return q.astype(np.float32)


@dataclass
class ActivationSubspace:
    d_in: int
    k_act: int
    captured_energy: float
    H: np.ndarray       # [d_in, d_in] float64
    eigvals: np.ndarray # [d_in] descending float64
    V_act: np.ndarray   # [d_in, k_act] float64
    P_act: np.ndarray   # [d_in, d_in] float64
    P_null: np.ndarray  # [d_in, d_in] float64


def build_activation_subspace(
    H_or_X: ArrayLike,
    *,
    is_covariance: bool = False,
    energy_thresh: float = 0.99,
    max_k_act: Optional[int] = None,
) -> ActivationSubspace:
    """Compute active-subspace projector P_act = V_act V_act^T and P_null = I - P_act."""
    arr = _to_numpy_f64(H_or_X)
    if arr.ndim != 2:
        raise ValueError("H_or_X must be 2D")
    if is_covariance:
        if arr.shape[0] != arr.shape[1]:
            raise ValueError("Covariance H must be square [d_in, d_in]")
        H = 0.5 * (arr + arr.T)
    else:
        n_tok = arr.shape[0]
        if n_tok <= 0:
            raise ValueError("X must have n_tok > 0")
        H = (arr.T @ arr) / float(n_tok)
        H = 0.5 * (H + H.T)

    d_in = H.shape[0]
    evals, evecs = np.linalg.eigh(H)
    order = np.argsort(evals)[::-1]
    evals = np.maximum(0.0, evals[order])
    evecs = evecs[:, order]

    total = float(np.sum(evals))
    k_cap = d_in if max_k_act is None or max_k_act <= 0 else min(d_in, int(max_k_act))
    thresh = min(1.0, max(0.0, float(energy_thresh)))

    if total > 1e-30:
        csum = np.cumsum(evals[:k_cap]) / total
        hits = np.nonzero(csum >= thresh)[0]
        k_act = int(hits[0] + 1) if len(hits) > 0 else k_cap
        captured = float(csum[k_act - 1])
    else:
        k_act = 0
        captured = 0.0

    V_act = evecs[:, :k_act]
    P_act = V_act @ V_act.T if k_act > 0 else np.zeros((d_in, d_in), dtype=np.float64)
    P_null = np.eye(d_in, dtype=np.float64) - P_act
    return ActivationSubspace(
        d_in=d_in,
        k_act=k_act,
        captured_energy=captured,
        H=H,
        eigvals=evals,
        V_act=V_act,
        P_act=P_act,
        P_null=P_null,
    )


def nullspace_project_quantize(
    W: ArrayLike,
    H_or_X: ArrayLike,
    quant_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    *,
    is_covariance: bool = False,
    energy_thresh: float = 0.99,
    max_k_act: Optional[int] = None,
    n_iters: int = 24,
    step_size: float = 0.7,
    refit_row_scale: bool = True,
) -> Tuple[ArrayLike, dict]:
    """TriS-MoE iterative null-space-projected quantization.

    Projects quantization error E = W - W_hat into the activation null space P_null = I - P_act
    via active-subspace error feedback + alternating projection W_adj = W + (W_hat - W) P_null.
    Returns (W_hat_best, metrics_dict).
    """
    w = _to_numpy_f64(W)
    if w.ndim != 2:
        raise ValueError("W must be 2D [d_out, d_in]")
    sub = build_activation_subspace(
        H_or_X,
        is_covariance=is_covariance,
        energy_thresh=energy_thresh,
        max_k_act=max_k_act,
    )
    if w.shape[1] != sub.d_in:
        raise ValueError(f"W d_in={w.shape[1]} != subspace d_in={sub.d_in}")

    qfn = quant_fn if quant_fn is not None else quantize_1bit_rowwise

    def weighted_err(q: np.ndarray) -> float:
        e = w - q.astype(np.float64)
        return float(np.sqrt(max(0.0, float(np.sum((e @ sub.H) * e)))))

    def maybe_refit(q: np.ndarray) -> np.ndarray:
        if not refit_row_scale:
            return q.astype(np.float32)
        qf = q.astype(np.float64)
        qh = qf @ sub.H
        num = np.sum(w * qh, axis=1, keepdims=True)
        den = np.sum(qf * qh, axis=1, keepdims=True)
        alpha = np.where((den > 1e-24) & (num > 0.0), num / np.maximum(den, 1e-24), 1.0)
        return (qf * alpha).astype(np.float32)

    w_naive = qfn(w.astype(np.float32))
    err_naive = weighted_err(w_naive)
    best_q = w_naive.astype(np.float32)
    best_err = err_naive
    best_iter = -1

    if refit_row_scale:
        cand = maybe_refit(w_naive)
        e0 = weighted_err(cand)
        if e0 < best_err:
            best_err = e0
            best_q = cand
            best_iter = 0

    Z = w @ sub.P_act
    n_it = max(1, int(n_iters))
    for it in range(n_it):
        qz = maybe_refit(qfn(Z.astype(np.float32)))
        ez = weighted_err(qz)
        if ez < best_err:
            best_err = ez
            best_q = qz
            best_iter = it + 1

        w_adj = w + (qz.astype(np.float64) - w) @ sub.P_null
        q_adj = maybe_refit(qfn(w_adj.astype(np.float32)))
        ea = weighted_err(q_adj)
        if ea < best_err:
            best_err = ea
            best_q = q_adj
            best_iter = it + 1

        eta = step_size * (1.0 - 0.5 * it / float(n_it))
        Z = Z + eta * ((w - qz.astype(np.float64)) @ sub.P_act)

    metrics = {
        "k_act": sub.k_act,
        "captured_energy": sub.captured_energy,
        "err_naive": err_naive,
        "err_projected": best_err,
        "best_iter": best_iter,
    }
    return _match_type(best_q, W), metrics


def nullspace_project_quant_error(
    W: ArrayLike,
    H_or_X: ArrayLike,
    quant_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    *,
    W_hat: Optional[ArrayLike] = None,
    is_covariance: bool = False,
    energy_thresh: float = 0.99,
    max_k_act: Optional[int] = None,
    n_iters: int = 24,
    step_size: float = 0.7,
    refit_row_scale: bool = True,
) -> Tuple[ArrayLike, dict]:
    """Project quantization error into the null space of routed activations.

    When `W_hat` is provided, computes the exact single-shot null-space error projection
    `W_adj = W + (W_hat - W) @ P_null` so active-subspace error is zero.
    Otherwise delegates to iterative `nullspace_project_quantize`.
    """
    if W_hat is not None:
        w = _to_numpy_f64(W)
        wh = _to_numpy_f64(W_hat)
        if w.ndim != 2 or wh.shape != w.shape:
            raise ValueError("W and W_hat must be 2D with matching shape [d_out, d_in]")
        sub = build_activation_subspace(
            H_or_X,
            is_covariance=is_covariance,
            energy_thresh=energy_thresh,
            max_k_act=max_k_act,
        )
        if w.shape[1] != sub.d_in:
            raise ValueError(f"W d_in={w.shape[1]} != subspace d_in={sub.d_in}")
        w_adj = w + (wh - w) @ sub.P_null
        e_naive = w - wh
        e_proj = w - w_adj
        err_naive = float(np.sqrt(max(0.0, float(np.sum((e_naive @ sub.H) * e_naive)))))
        err_proj = float(np.sqrt(max(0.0, float(np.sum((e_proj @ sub.H) * e_proj)))))
        metrics = {
            "k_act": sub.k_act,
            "captured_energy": sub.captured_energy,
            "err_naive": err_naive,
            "err_projected": err_proj,
            "best_iter": 0,
        }
        return _match_type(w_adj.astype(np.float32), W), metrics

    return nullspace_project_quantize(
        W,
        H_or_X,
        quant_fn=quant_fn,
        is_covariance=is_covariance,
        energy_thresh=energy_thresh,
        max_k_act=max_k_act,
        n_iters=n_iters,
        step_size=step_size,
        refit_row_scale=refit_row_scale,
    )


# =================================================================================================
# 2. Unquantized Shared Spectral Backbone + Ultra-Low-Bit Per-Expert Deltas
# =================================================================================================


def estimate_backbone_bytes(
    n_layers: int,
    n_experts: int,
    n_projs_per_layer: int,
    d_out: int,
    d_in: int,
    r_shared: int,
    bytes_per_elem: int = 2,
) -> int:
    """Total byte footprint of FP16/FP32 shared spectral backbone across a full MoE model."""
    per_proj = (r_shared * d_in + n_experts * d_out * r_shared) * bytes_per_elem
    return int(n_layers * n_projs_per_layer * per_proj)


def extract_shared_spectral_backbone(
    W_stack: ArrayLike,
    r_shared: int,
    delta_quant_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    *,
    delta_bits_per_weight: float = 1.0,
    backbone_bits_per_elem: int = 16,
) -> dict:
    """Extract globally optimal shared spectral basis B_shared [r_shared, d_in] and per-expert
    coefficients U_shared [E, d_out, r_shared] across W_stack [E, d_out, d_in], plus quantized
    per-expert deltas.
    """
    ws = _to_numpy_f64(W_stack)
    if ws.ndim != 3:
        raise ValueError("W_stack must have shape [E, d_out, d_in]")
    n_experts, d_out, d_in = ws.shape
    r_eff = max(0, min(int(r_shared), d_in))

    if r_eff > 0:
        flat = ws.reshape(-1, d_in)
        G = flat.T @ flat
        G = 0.5 * (G + G.T)
        evals, evecs = np.linalg.eigh(G)
        order = np.argsort(evals)[::-1]
        B_shared = evecs[:, order[:r_eff]].T.astype(np.float32)  # [r_eff, d_in]
    else:
        B_shared = np.zeros((0, d_in), dtype=np.float32)

    qfn = delta_quant_fn if delta_quant_fn is not None else quantize_1bit_rowwise
    B64 = B_shared.astype(np.float64)
    U_shared = np.zeros((n_experts, d_out, r_eff), dtype=np.float32)
    W_deltas_q = np.zeros((n_experts, d_out, d_in), dtype=np.float32)
    W_recon = np.zeros((n_experts, d_out, d_in), dtype=np.float32)

    for e in range(n_experts):
        we = ws[e]
        if r_eff > 0:
            ue_f32 = (we @ B64.T).astype(np.float32)
            U_shared[e] = ue_f32
            shared_e = ue_f32.astype(np.float64) @ B64
        else:
            shared_e = np.zeros_like(we)
        delta_e = (we - shared_e).astype(np.float32)
        dq = qfn(delta_e).astype(np.float32)
        W_deltas_q[e] = dq
        W_recon[e] = shared_e.astype(np.float32) + dq

    mse = float(np.mean((ws - W_recon.astype(np.float64)) ** 2))
    total_w = float(n_experts * d_out * d_in)
    backbone_bits = float(r_eff * d_in + n_experts * d_out * r_eff) * float(backbone_bits_per_elem)
    backbone_bpw = backbone_bits / total_w
    delta_bpw = float(delta_bits_per_weight) + 16.0 / float(d_in)

    return {
        "B_shared": _match_type(B_shared, W_stack),
        "U_shared": _match_type(U_shared, W_stack),
        "W_deltas_q": _match_type(W_deltas_q, W_stack),
        "W_recon": _match_type(W_recon, W_stack),
        "mse_total": mse,
        "backbone_bpw": backbone_bpw,
        "delta_bpw": delta_bpw,
        "total_bpw": backbone_bpw + delta_bpw,
    }


fit_shared_spectral_backbone = extract_shared_spectral_backbone


# =================================================================================================
# 3. KBVQ-MoE Channel-Wise Affine & Bias Correction
# =================================================================================================


def fit_kbvq_channel_bias(
    Y_t: Optional[ArrayLike] = None,
    Y_q: Optional[ArrayLike] = None,
    *,
    W: Optional[ArrayLike] = None,
    W_hat: Optional[ArrayLike] = None,
    mu_x: Optional[ArrayLike] = None,
    routing_weights: Optional[ArrayLike] = None,
) -> ArrayLike:
    """Exact closed-form channel-wise bias b_corr [d_out] canceling systematic expert output drift.

    Supports either:
      - (Y_t, Y_q) with optional routing_weights [n_tok], or
      - (W, W_hat, mu_x) via exact analytical b_corr = (W - W_hat) @ mu_x.
    """
    if Y_t is not None and Y_q is not None:
        yt = _to_numpy_f64(Y_t)
        yq = _to_numpy_f64(Y_q)
        if yt.shape != yq.shape or yt.ndim != 2:
            raise ValueError("Y_t and Y_q must have matching shape [n_tok, d_out]")
        diff = yt - yq
        if routing_weights is not None:
            rw = np.maximum(0.0, _to_numpy_f64(routing_weights).reshape(-1, 1))
            denom = float(np.sum(rw))
            b = np.sum(rw * diff, axis=0) / denom if denom > 1e-30 else np.zeros(yt.shape[1])
        else:
            b = np.mean(diff, axis=0)
        return _match_type(b.astype(np.float32), Y_t)

    if W is not None and W_hat is not None and mu_x is not None:
        w = _to_numpy_f64(W)
        wh = _to_numpy_f64(W_hat)
        mx = _to_numpy_f64(mu_x).reshape(-1)
        b = (w - wh) @ mx
        return _match_type(b.astype(np.float32), W)

    raise ValueError("Provide either (Y_t, Y_q) or (W, W_hat, mu_x)")


def fit_kbvq_channel_affine(
    Y_t: ArrayLike,
    Y_q: ArrayLike,
    routing_weights: Optional[ArrayLike] = None,
    ridge: float = 1e-12,
) -> Tuple[ArrayLike, ArrayLike]:
    """Exact closed-form channel-wise affine calibration Y_corr = scale * Y_q + bias."""
    yt = _to_numpy_f64(Y_t)
    yq = _to_numpy_f64(Y_q)
    if yt.shape != yq.shape or yt.ndim != 2:
        raise ValueError("Y_t and Y_q must have matching shape [n_tok, d_out]")
    if routing_weights is not None:
        rw = np.maximum(0.0, _to_numpy_f64(routing_weights).reshape(-1, 1))
        denom = float(np.sum(rw))
        if denom <= 1e-30:
            ones = np.ones(yt.shape[1], dtype=np.float32)
            zeros = np.zeros(yt.shape[1], dtype=np.float32)
            return _match_type(ones, Y_t), _match_type(zeros, Y_t)
        wn = rw / denom
    else:
        wn = np.full((yt.shape[0], 1), 1.0 / float(yt.shape[0]), dtype=np.float64)

    mean_t = np.sum(wn * yt, axis=0)
    mean_q = np.sum(wn * yq, axis=0)
    dt = yt - mean_t
    dq = yq - mean_q
    cov_tq = np.sum(wn * dt * dq, axis=0)
    var_q = np.sum(wn * dq * dq, axis=0)
    scale = np.where(var_q > ridge, cov_tq / (var_q + ridge), 1.0)
    bias = mean_t - scale * mean_q
    return _match_type(scale.astype(np.float32), Y_t), _match_type(bias.astype(np.float32), Y_t)


# =================================================================================================
# 4. Parallel Block Golomb-Rice Codec (Bit-Exact Wire Match to src/llama-entropy-weights.h)
# =================================================================================================


def _zigzag_encode(v: int) -> int:
    if v == 0:
        return 0
    return (2 * v - 1) if v > 0 else (-2 * v)


def _zigzag_decode(u: int) -> int:
    if u == 0:
        return 0
    return ((u + 1) >> 1) if (u & 1) else -(u >> 1)


class _BitWriter:
    def __init__(self) -> None:
        self.buf = 0
        self.nbits = 0
        self.out = bytearray()

    def write_bits(self, val: int, count: int) -> None:
        if count <= 0:
            return
        mask = (1 << count) - 1
        self.buf |= (val & mask) << self.nbits
        self.nbits += count
        while self.nbits >= 8:
            self.out.append(self.buf & 0xFF)
            self.buf >>= 8
            self.nbits -= 8

    def write_unary(self, q: int) -> None:
        while q >= 24:
            self.write_bits(0xFFFFFF, 24)
            q -= 24
        if q > 0:
            self.write_bits((1 << q) - 1, q)
        self.write_bits(0, 1)

    def write_gr(self, val: int, k: int) -> None:
        self.write_unary(val >> k)
        if k > 0:
            self.write_bits(val, k)

    def finish(self) -> bytes:
        if self.nbits > 0:
            self.out.append(self.buf & 0xFF)
            self.buf = 0
            self.nbits = 0
        return bytes(self.out)


class _BitReader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0
        self.buf = 0
        self.nbits = 0

    def _refill(self) -> None:
        while self.nbits <= 56 and self.pos < len(self.data):
            self.buf |= self.data[self.pos] << self.nbits
            self.pos += 1
            self.nbits += 8

    def read_bits(self, count: int) -> int:
        if count <= 0:
            return 0
        if self.nbits < count:
            self._refill()
        if self.nbits < count:
            raise EOFError("Unexpected EOF in bit reader")
        mask = (1 << count) - 1
        val = self.buf & mask
        self.buf >>= count
        self.nbits -= count
        return val

    def read_unary(self) -> int:
        q = 0
        while True:
            if self.nbits == 0:
                self._refill()
                if self.nbits == 0:
                    raise EOFError("Unexpected EOF in unary code")
            bit = self.buf & 1
            self.buf >>= 1
            self.nbits -= 1
            if bit == 0:
                return q
            q += 1

    def read_gr(self, k: int) -> int:
        q = self.read_unary()
        r = self.read_bits(k) if k > 0 else 0
        return (q << k) | r


def golomb_rice_encode_block(weights: Sequence[int] | np.ndarray) -> bytes:
    """Encode a single block of signed int16 weights using adaptive Golomb-Rice (wire-compatible with C++)."""
    arr = [int(x) for x in np.asarray(weights, dtype=np.int16).ravel()]
    n = len(arr)
    if n == 0:
        return b""

    nz_events: list[Tuple[int, int]] = []
    cur_run = 0
    is_ternary = True
    max_zz = 0
    for w in arr:
        if w == 0:
            cur_run += 1
        else:
            if w not in (-1, 1):
                is_ternary = False
            zz = _zigzag_encode(w)
            if zz > max_zz:
                max_zz = zz
            nz_events.append((cur_run, w))
            cur_run = 0
    trailing_zeros = cur_run

    if not nz_events:
        return b"\x00"

    best_mode, best_pa, best_pb = 3, 0, 0
    best_total_bytes = 1 + 2 * n

    if is_ternary:
        for k_run in range(8):
            bits = sum((r >> k_run) + 1 + k_run + 1 for r, _ in nz_events)
            if trailing_zeros > 0:
                bits += (trailing_zeros >> k_run) + 1 + k_run
            tot = 1 + (bits + 7) // 8
            if tot < best_total_bytes:
                best_total_bytes = tot
                best_mode, best_pa, best_pb = 1, k_run, 7
    elif max_zz <= 4096:
        opt_kr, opt_kr_bits = 0, 1 << 60
        for k_run in range(8):
            bits = sum((r >> k_run) + 1 + k_run for r, _ in nz_events)
            if trailing_zeros > 0:
                bits += (trailing_zeros >> k_run) + 1 + k_run
            if bits < opt_kr_bits:
                opt_kr_bits = bits
                opt_kr = k_run
        opt_kv, opt_kv_bits = 0, 1 << 60
        for k_val in range(7):
            bits = sum(((_zigzag_encode(v) - 1) >> k_val) + 1 + k_val for _, v in nz_events)
            if bits < opt_kv_bits:
                opt_kv_bits = bits
                opt_kv = k_val
        tot = 1 + (opt_kr_bits + opt_kv_bits + 7) // 8
        if tot < best_total_bytes:
            best_total_bytes = tot
            best_mode, best_pa, best_pb = 1, opt_kr, opt_kv

    if max_zz <= 4096:
        zz_all = [_zigzag_encode(w) for w in arr]
        for k in range(8):
            bits = sum((u >> k) + 1 + k for u in zz_all)
            tot = 1 + (bits + 7) // 8
            if tot < best_total_bytes:
                best_total_bytes = tot
                best_mode, best_pa, best_pb = 2, k, 0

    hdr = (best_mode & 0x3) | ((best_pa & 0x7) << 2) | ((best_pb & 0x7) << 5)
    if best_mode == 3:
        return bytes([hdr]) + np.asarray(arr, dtype="<i2").tobytes()

    bw = _BitWriter()
    bw.out.append(hdr)
    if best_mode == 1:
        for run, val in nz_events:
            bw.write_gr(run, best_pa)
            if best_pb == 7:
                bw.write_bits(0 if val > 0 else 1, 1)
            else:
                bw.write_gr(_zigzag_encode(val) - 1, best_pb)
        if trailing_zeros > 0:
            bw.write_gr(trailing_zeros, best_pa)
    else:
        for w in arr:
            bw.write_gr(_zigzag_encode(w), best_pa)
    return bw.finish()


def golomb_rice_decode_block(data: bytes, n: int) -> np.ndarray:
    """Decode a single Golomb-Rice block of n int16 weights."""
    if n == 0:
        return np.zeros(0, dtype=np.int16)
    if not data:
        raise ValueError("Empty Golomb-Rice block")
    hdr = data[0]
    mode = hdr & 0x3
    pa = (hdr >> 2) & 0x7
    pb = (hdr >> 5) & 0x7

    out = np.zeros(n, dtype=np.int16)
    if mode == 0:
        return out
    if mode == 3:
        if len(data) < 1 + 2 * n:
            raise ValueError("Truncated RAW_INT16 Golomb-Rice block")
        return np.frombuffer(data[1 : 1 + 2 * n], dtype="<i2").copy()

    br = _BitReader(data[1:])
    if mode == 1:
        pos = 0
        while pos < n:
            run = br.read_gr(pa)
            pos += run
            if pos >= n:
                break
            if pb == 7:
                sbit = br.read_bits(1)
                out[pos] = 1 if sbit == 0 else -1
            else:
                out[pos] = _zigzag_decode(br.read_gr(pb) + 1)
            pos += 1
        return out

    for i in range(n):
        out[i] = _zigzag_decode(br.read_gr(pa))
    return out


def golomb_rice_encode_trits(
    trits: ArrayLike | Sequence[int],
    block_size: int = 256,
) -> dict:
    """Encode an array of ternary (or int16) weights into parallel independent Golomb-Rice blocks."""
    arr = np.asarray(
        trits.detach().cpu().numpy() if (_HAS_TORCH and isinstance(trits, torch.Tensor)) else trits,
        dtype=np.int16,
    ).ravel()
    n = int(arr.size)
    offsets = [0]
    chunks: list[bytes] = []
    for start in range(0, n, block_size):
        enc = golomb_rice_encode_block(arr[start : start + block_size])
        chunks.append(enc)
        offsets.append(offsets[-1] + len(enc))
    bitstream = b"".join(chunks)
    bpw_payload = (8.0 * len(bitstream) / n) if n > 0 else 0.0
    bpw_total = (8.0 * (len(bitstream) + 4 * len(offsets)) / n) if n > 0 else 0.0
    return {
        "total_weights": n,
        "block_size": int(block_size),
        "block_offsets": np.asarray(offsets, dtype=np.uint32),
        "bitstream": bitstream,
        "bpw_payload": bpw_payload,
        "bpw_total": bpw_total,
    }


def golomb_rice_decode_trits(encoded: dict) -> np.ndarray:
    """Decode parallel Golomb-Rice blocks back into an int16 array."""
    n = int(encoded["total_weights"])
    block_size = int(encoded["block_size"])
    offsets = encoded["block_offsets"]
    bitstream = encoded["bitstream"]
    parts = []
    n_blocks = max(0, len(offsets) - 1)
    for b in range(n_blocks):
        start = b * block_size
        length = min(block_size, n - start)
        off0 = int(offsets[b])
        off1 = int(offsets[b + 1])
        parts.append(golomb_rice_decode_block(bitstream[off0:off1], length))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int16)


# =================================================================================================
# 5. Parallel 4-Lane 32-Bit rANS Codec (12-bit CDF M = 4096, Wire-Compatible with C++)
# =================================================================================================

RANS_PROB_BITS = 12
RANS_M = 1 << RANS_PROB_BITS  # 4096
RANS_BYTE_L = 1 << 23
RANS_LANES = 4


@dataclass
class RANSTable:
    alphabet_size: int
    freq: np.ndarray        # [A] uint16, sum == 4096
    cdf: np.ndarray         # [A] uint16
    slot_to_sym: np.ndarray # [4096] uint16


def rans_build_table(symbols: np.ndarray, alphabet_size: int) -> RANSTable:
    """Build a 12-bit (M = 4096) frequency/CDF table matching C++ llama_rans_build_table."""
    syms = np.asarray(symbols, dtype=np.uint16).ravel()
    A = int(alphabet_size)
    if A <= 0 or A > RANS_M:
        raise ValueError("Invalid alphabet_size")
    counts = np.bincount(syms, minlength=A).astype(np.int64)
    total = int(np.sum(counts))
    freq = np.zeros(A, dtype=np.int64)

    present = np.nonzero(counts > 0)[0]
    if total == 0:
        base = RANS_M // A
        rem = RANS_M - base * A
        freq[:] = base
        freq[:rem] += 1
    elif len(present) == 1:
        freq[present[0]] = RANS_M
    else:
        target = (counts.astype(np.float64) / float(total)) * float(RANS_M)
        for s in present:
            # Half-away-from-zero rounding to match C++ std::llround in llama_rans_build_table.
            freq[s] = max(1, math.floor(float(target[s]) + 0.5))
        sum_f = int(np.sum(freq))
        while sum_f < RANS_M:
            gains = np.where(counts > 0, target * np.log((freq + 1.0) / np.maximum(freq, 1)), -1.0)
            best_s = int(np.argmax(gains))
            freq[best_s] += 1
            sum_f += 1
        while sum_f > RANS_M:
            losses = np.where(freq > 1, target * np.log(freq / np.maximum(freq - 1.0, 1)), float("inf"))
            best_s = int(np.argmin(losses))
            freq[best_s] -= 1
            sum_f -= 1

    cdf = np.zeros(A, dtype=np.uint16)
    slot_to_sym = np.zeros(RANS_M, dtype=np.uint16)
    acc = 0
    for s in range(A):
        f = int(freq[s])
        cdf[s] = acc
        if f > 0:
            slot_to_sym[acc : acc + f] = s
        acc += f
    return RANSTable(alphabet_size=A, freq=freq.astype(np.uint16), cdf=cdf, slot_to_sym=slot_to_sym)


def rans_encode_block(symbols: Sequence[int] | np.ndarray, table: RANSTable) -> bytes:
    """Encode a single block of symbols using 4-lane interleaved 32-bit rANS."""
    syms = [int(x) for x in np.asarray(symbols, dtype=np.uint16).ravel()]
    n = len(syms)
    if n == 0:
        return b""

    state = [RANS_BYTE_L] * RANS_LANES
    rev_bytes = bytearray()
    freq = [int(x) for x in table.freq]
    cdf = [int(x) for x in table.cdf]
    renorm_scale = (RANS_BYTE_L >> RANS_PROB_BITS) << 8

    for idx in range(n - 1, -1, -1):
        s = syms[idx]
        f = freq[s]
        if f == 0:
            raise ValueError(f"Symbol {s} has zero frequency in rANS table")
        c = cdf[s]
        lane = idx & 3
        x = state[lane]
        x_max = renorm_scale * f
        while x >= x_max:
            rev_bytes.append(x & 0xFF)
            x >>= 8
        state[lane] = ((x // f) << RANS_PROB_BITS) + (x % f) + c

    header = struct.pack("<4I", state[0], state[1], state[2], state[3])
    rev_bytes.reverse()
    return header + bytes(rev_bytes)


def rans_decode_block(data: bytes, n: int, table: RANSTable) -> np.ndarray:
    """Decode n symbols from a 4-lane interleaved 32-bit rANS block."""
    if n == 0:
        return np.zeros(0, dtype=np.uint16)
    if len(data) < 16:
        raise ValueError("Truncated rANS block header")

    state = list(struct.unpack("<4I", data[:16]))
    ptr = 16
    mask = RANS_M - 1
    freq = [int(x) for x in table.freq]
    cdf = [int(x) for x in table.cdf]
    lut = table.slot_to_sym
    out = np.empty(n, dtype=np.uint16)

    for i in range(n):
        lane = i & 3
        x = state[lane]
        slot = x & mask
        s = int(lut[slot])
        out[i] = s
        x = freq[s] * (x >> RANS_PROB_BITS) + (slot - cdf[s])
        while x < RANS_BYTE_L:
            x = (x << 8) | data[ptr]
            ptr += 1
        state[lane] = x
    return out


def rans_encode_symbols(
    symbols: ArrayLike | Sequence[int],
    alphabet_size: Optional[int] = None,
    block_size: int = 8192,
) -> dict:
    """Encode integer symbols into parallel independent 4-lane rANS blocks with shared CDF table."""
    syms = np.asarray(
        symbols.detach().cpu().numpy() if (_HAS_TORCH and isinstance(symbols, torch.Tensor)) else symbols,
        dtype=np.uint16,
    ).ravel()
    n = int(syms.size)
    A = int(alphabet_size) if alphabet_size is not None else (int(np.max(syms)) + 1 if n > 0 else 1)
    table = rans_build_table(syms, A)
    offsets = [0]
    chunks: list[bytes] = []
    for start in range(0, n, block_size):
        enc = rans_encode_block(syms[start : start + block_size], table)
        chunks.append(enc)
        offsets.append(offsets[-1] + len(enc))
    bitstream = b"".join(chunks)
    bpw_payload = (8.0 * len(bitstream) / n) if n > 0 else 0.0
    bpw_total = (8.0 * (len(bitstream) + 2 * A + 4 * len(offsets)) / n) if n > 0 else 0.0
    return {
        "total_symbols": n,
        "block_size": int(block_size),
        "table": table,
        "block_offsets": np.asarray(offsets, dtype=np.uint32),
        "bitstream": bitstream,
        "bpw_payload": bpw_payload,
        "bpw_total": bpw_total,
    }


def rans_decode_symbols(encoded: dict) -> np.ndarray:
    """Decode parallel 4-lane rANS blocks back into uint16 symbols."""
    n = int(encoded["total_symbols"])
    block_size = int(encoded["block_size"])
    table = encoded["table"]
    offsets = encoded["block_offsets"]
    bitstream = encoded["bitstream"]
    parts = []
    n_blocks = max(0, len(offsets) - 1)
    for b in range(n_blocks):
        start = b * block_size
        length = min(block_size, n - start)
        off0 = int(offsets[b])
        off1 = int(offsets[b + 1])
        parts.append(rans_decode_block(bitstream[off0:off1], length, table))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint16)


# =================================================================================================
# 6. Neural Weight Compression (NWC) Shared 2-Layer SiLU MLP Decoder
# =================================================================================================


class NWCWeightDecoder:
    """Compact 2-layer SiLU MLP decoder (latent_dim -> hidden_dim -> block_size) shared across all
    experts of a MoE layer, supporting both PyTorch and pure-NumPy workflows plus Llama export.
    """

    def __init__(
        self,
        latent_dim: int = 4,
        hidden_dim: int = 24,
        block_size: int = 32,
        latent_bits: int = 4,
        z_max: float = 2.5,
        seed: int = 1337,
    ) -> None:
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.block_size = int(block_size)
        self.latent_bits = int(latent_bits)
        self.z_max = float(z_max)

        rng = np.random.default_rng(seed)
        self.W1 = (rng.standard_normal((self.hidden_dim, self.latent_dim)) / math.sqrt(self.latent_dim)).astype(np.float32)
        self.b1 = np.zeros(self.hidden_dim, dtype=np.float32)
        self.W2 = (rng.standard_normal((self.block_size, self.hidden_dim)) / math.sqrt(self.hidden_dim)).astype(np.float32)
        self.b2 = np.zeros(self.block_size, dtype=np.float32)

    @property
    def param_count(self) -> int:
        return int(self.W1.size + self.b1.size + self.W2.size + self.b2.size)

    def quantize_latents(self, z: np.ndarray) -> np.ndarray:
        max_q = (1 << self.latent_bits) - 1
        zc = np.clip(z, -self.z_max, self.z_max)
        norm = (zc + self.z_max) / (2.0 * self.z_max)
        return np.clip(np.rint(norm * max_q), 0, max_q).astype(np.uint8)

    def dequantize_latents(self, q: np.ndarray) -> np.ndarray:
        max_q = float((1 << self.latent_bits) - 1)
        if max_q <= 0.0:
            return np.zeros_like(q, dtype=np.float32)
        return (-self.z_max + (q.astype(np.float32) / max_q) * (2.0 * self.z_max)).astype(np.float32)

    def decode_latents_np(self, z: np.ndarray) -> np.ndarray:
        """Forward pass: z [..., latent_dim] -> w_hat [..., block_size]."""
        zf = np.asarray(z, dtype=np.float32)
        h_pre = zf @ self.W1.T + self.b1
        sig = 1.0 / (1.0 + np.exp(-np.clip(h_pre, -30.0, 30.0)))
        h = h_pre * sig
        return (h @ self.W2.T + self.b2).astype(np.float32)

    def _pca_warm_start(self, blocks: np.ndarray, seed: int = 1337) -> np.ndarray:
        """Initialize W1, b1, W2, b2 via exact silu(x) - silu(-x) == x PCA embedding."""
        n_blocks, B = blocks.shape
        D, H = self.latent_dim, self.hidden_dim
        mean = blocks.mean(axis=0)
        centered = blocks - mean
        cov = (centered.T @ centered) / max(1, n_blocks)
        evals, evecs = np.linalg.eigh(0.5 * (cov + cov.T))
        order = np.argsort(evals)[::-1]
        evals = np.maximum(1e-6, evals[order])
        evecs = evecs[:, order]

        n_pca = min(D, B)
        pc_std = np.sqrt(evals[:n_pca])
        Z = np.zeros((n_blocks, D), dtype=np.float32)
        Z[:, :n_pca] = np.clip((centered @ evecs[:, :n_pca]) / pc_std[None, :], -self.z_max, self.z_max)

        rng = np.random.default_rng(seed)
        self.W1.fill(0.0)
        self.b1.fill(0.0)
        self.W2.fill(0.0)
        self.b2 = mean.astype(np.float32)

        n_pairs = min(n_pca, H // 2)
        for d in range(n_pairs):
            self.W1[2 * d, d] = 1.0
            self.W1[2 * d + 1, d] = -1.0
            col = (evecs[:, d] * pc_std[d]).astype(np.float32)
            self.W2[:, 2 * d] = col
            self.W2[:, 2 * d + 1] = -col
        for j in range(2 * n_pairs, H):
            self.W1[j] = (0.5 / math.sqrt(D)) * rng.standard_normal(D)
            self.b1[j] = 0.1 * rng.standard_normal()
            self.W2[:, j] = (0.08 / math.sqrt(H)) * rng.standard_normal(B)
        return Z

    def fit(
        self,
        W_blocks: ArrayLike,
        steps: int = 80,
        lr_decoder: float = 0.025,
        lr_latent: float = 0.06,
        ste_start: int = 25,
        seed: int = 1337,
    ) -> dict:
        """Train shared SiLU decoder + latents on blocks [n_blocks, block_size] with STE Adam."""
        blocks = _to_numpy_f32(W_blocks).reshape(-1, self.block_size)
        if blocks.shape[0] == 0:
            raise ValueError("W_blocks must contain at least one block")
        Z_init = self._pca_warm_start(blocks, seed=seed)

        if _HAS_TORCH:
            with torch.enable_grad():
                device = W_blocks.device if isinstance(W_blocks, torch.Tensor) else torch.device("cpu")
                target = torch.from_numpy(blocks).to(device)
                W1 = nn.Parameter(torch.from_numpy(self.W1.copy()).to(device))
                b1 = nn.Parameter(torch.from_numpy(self.b1.copy()).to(device))
                W2 = nn.Parameter(torch.from_numpy(self.W2.copy()).to(device))
                b2 = nn.Parameter(torch.from_numpy(self.b2.copy()).to(device))
                Z = nn.Parameter(torch.from_numpy(Z_init.copy()).to(device))

                opt = torch.optim.Adam([
                    {"params": [W1, b1, W2, b2], "lr": lr_decoder},
                    {"params": [Z], "lr": lr_latent},
                ])
                max_q = float((1 << self.latent_bits) - 1)
                final_mse = 0.0
                for step in range(1, max(1, steps) + 1):
                    opt.zero_grad()
                    cos_m = 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(1, steps)))
                    opt.param_groups[0]["lr"] = lr_decoder * (0.15 + 0.85 * cos_m)
                    opt.param_groups[1]["lr"] = lr_latent * (0.15 + 0.85 * cos_m)
                    if step >= ste_start:
                        zc = Z.clamp(-self.z_max, self.z_max)
                        q = torch.round((zc + self.z_max) / (2.0 * self.z_max) * max_q)
                        zq = -self.z_max + (q / max_q) * (2.0 * self.z_max)
                        z_eff = zc + (zq - zc).detach()
                    else:
                        z_eff = Z
                    h = F.silu(F.linear(z_eff, W1, b1))
                    y = F.linear(h, W2, b2)
                    loss = F.mse_loss(y, target)
                    loss.backward()
                    opt.step()
                    with torch.no_grad():
                        Z.clamp_(-self.z_max, self.z_max)
                    final_mse = float(loss.item())

            self.W1 = W1.detach().cpu().numpy().astype(np.float32)
            self.b1 = b1.detach().cpu().numpy().astype(np.float32)
            self.W2 = W2.detach().cpu().numpy().astype(np.float32)
            self.b2 = b2.detach().cpu().numpy().astype(np.float32)
            return {"final_mse": final_mse}

        # Pure-NumPy fallback (matches C++ Adam + STE loop)
        Z = Z_init.astype(np.float64)
        W1, b1 = self.W1.astype(np.float64), self.b1.astype(np.float64)
        W2, b2 = self.W2.astype(np.float64), self.b2.astype(np.float64)
        params = [W1, b1, W2, b2, Z]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        n_blocks = blocks.shape[0]
        final_mse = 0.0
        for step in range(1, max(1, steps) + 1):
            z_eff = (
                self.dequantize_latents(self.quantize_latents(Z.astype(np.float32))).astype(np.float64)
                if step >= ste_start
                else Z
            )
            h_pre = z_eff @ W1.T + b1
            sig = 1.0 / (1.0 + np.exp(-np.clip(h_pre, -30.0, 30.0)))
            h = h_pre * sig
            y = h @ W2.T + b2
            diff = y - blocks
            final_mse = float(np.mean(diff ** 2))
            dy = diff / float(blocks.size)
            gW2 = dy.T @ h
            gb2 = np.sum(dy, axis=0)
            dh = dy @ W2
            dh_pre = dh * sig * (1.0 + h_pre * (1.0 - sig))
            gW1 = dh_pre.T @ z_eff
            gb1 = np.sum(dh_pre, axis=0)
            gZ = (dh_pre @ W1) * float(n_blocks)
            grads = [gW1, gb1, gW2, gb2, gZ]
            cos_m = 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(1, steps)))
            lrs = [lr_decoder * (0.15 + 0.85 * cos_m)] * 4 + [lr_latent * (0.15 + 0.85 * cos_m)]
            bc1 = 1.0 - 0.9 ** step
            bc2 = 1.0 - 0.999 ** step
            for i in range(5):
                m[i] = 0.9 * m[i] + 0.1 * grads[i]
                v[i] = 0.999 * v[i] + 0.001 * (grads[i] ** 2)
                params[i] -= lrs[i] * (m[i] / bc1) / (np.sqrt(v[i] / bc2) + 1e-8)
            np.clip(Z, -self.z_max, self.z_max, out=Z)

        self.W1 = W1.astype(np.float32)
        self.b1 = b1.astype(np.float32)
        self.W2 = W2.astype(np.float32)
        self.b2 = b2.astype(np.float32)
        return {"final_mse": final_mse}

    def encode_weights(self, W: ArrayLike, gn_iters: int = 8, discrete_passes: int = 2) -> dict:
        """Encode an expert weight tensor into tightly bit-packed quantized latent codes."""
        flat = _to_numpy_f32(W).ravel()
        n_weights = int(flat.size)
        B = self.block_size
        n_blocks = (n_weights + B - 1) // B
        sum_sq = float(np.sum(flat.astype(np.float64) ** 2)) if n_weights > 0 else 0.0
        rms = float(math.sqrt(sum_sq / float(n_weights))) if (n_weights > 0 and sum_sq > 1e-24) else 1.0
        padded = np.zeros(n_blocks * B, dtype=np.float32)
        padded[:n_weights] = flat / rms
        blocks = padded.reshape(n_blocks, B)

        # Linearized warm-start at z = 0
        sig0 = 1.0 / (1.0 + np.exp(-np.clip(self.b1.astype(np.float64), -30.0, 30.0)))
        sp0 = sig0 * (1.0 + self.b1.astype(np.float64) * (1.0 - sig0))
        J0 = (self.W2.astype(np.float64) * sp0[None, :]) @ self.W1.astype(np.float64)
        J0_pinv = np.linalg.solve(J0.T @ J0 + 1e-3 * np.eye(self.latent_dim), J0.T)
        Z = np.clip((blocks.astype(np.float64) - self.b2[None, :]) @ J0_pinv.T, -self.z_max, self.z_max)

        # Damped Gauss-Newton per block
        W1d = self.W1.astype(np.float64)
        b1d = self.b1.astype(np.float64)
        W2d = self.W2.astype(np.float64)
        b2d = self.b2.astype(np.float64)
        max_q = (1 << self.latent_bits) - 1
        Q_all = np.zeros((n_blocks, self.latent_dim), dtype=np.uint8)

        for idx in range(n_blocks):
            tgt = blocks[idx].astype(np.float64)
            z = Z[idx].copy()
            lam = 1e-2
            for _ in range(gn_iters):
                h_pre = z @ W1d.T + b1d
                sig = 1.0 / (1.0 + np.exp(-np.clip(h_pre, -30.0, 30.0)))
                h = h_pre * sig
                sp = sig * (1.0 + h_pre * (1.0 - sig))
                r = (h @ W2d.T + b2d) - tgt
                cur_mse = float(np.dot(r, r))
                J = (W2d * sp[None, :]) @ W1d
                H_mat = J.T @ J + lam * np.eye(self.latent_dim)
                try:
                    dz = np.linalg.solve(H_mat, -(J.T @ r))
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue
                accepted = False
                alpha = 1.0
                for _ in range(4):
                    zt = np.clip(z + alpha * dz, -self.z_max, self.z_max)
                    yt = self.decode_latents_np(zt.astype(np.float32)).astype(np.float64)
                    if float(np.sum((yt - tgt) ** 2)) < cur_mse:
                        z = zt
                        lam = max(1e-5, lam * 0.5)
                        accepted = True
                        break
                    alpha *= 0.5
                if not accepted:
                    lam *= 4.0
                    if lam > 1e4:
                        break

            q = self.quantize_latents(z.astype(np.float32))
            zq = self.dequantize_latents(q).astype(np.float64)
            best_mse = float(np.sum((self.decode_latents_np(zq.astype(np.float32)) - tgt) ** 2))
            for _ in range(discrete_passes):
                improved = False
                for d in range(self.latent_dim):
                    orig = int(q[d])
                    best_qd = orig
                    for delta in (-1, 1):
                        cand = orig + delta
                        if 0 <= cand <= max_q:
                            zq[d] = float(self.dequantize_latents(np.array([cand], dtype=np.uint8))[0])
                            cmse = float(np.sum((self.decode_latents_np(zq.astype(np.float32)) - tgt) ** 2))
                            if cmse < best_mse:
                                best_mse = cmse
                                best_qd = cand
                                improved = True
                    q[d] = best_qd
                    zq[d] = float(self.dequantize_latents(np.array([best_qd], dtype=np.uint8))[0])
                if not improved:
                    break
            Q_all[idx] = q

        bw = _BitWriter()
        for row in Q_all:
            for qv in row:
                bw.write_bits(int(qv), self.latent_bits)
        packed = bw.finish()
        return {
            "n_weights": n_weights,
            "n_blocks": n_blocks,
            "latent_dim": self.latent_dim,
            "latent_bits": self.latent_bits,
            "expert_scale": rms,
            "packed_latents": packed,
        }

    def decode_expert(self, encoded: dict) -> np.ndarray:
        """Decode bit-packed latent codes back into float32 expert weights."""
        n_weights = int(encoded["n_weights"])
        if n_weights == 0:
            return np.zeros(0, dtype=np.float32)
        n_blocks = int(encoded["n_blocks"])
        br = _BitReader(encoded["packed_latents"])
        Q = np.zeros((n_blocks, self.latent_dim), dtype=np.uint8)
        for b in range(n_blocks):
            for d in range(self.latent_dim):
                Q[b, d] = br.read_bits(self.latent_bits)
        Z = self.dequantize_latents(Q)
        W_hat = self.decode_latents_np(Z).ravel()[:n_weights] * float(encoded["expert_scale"])
        return W_hat.astype(np.float32)

    def effective_bpw(self, experts: Sequence[dict], decoder_bits_per_param: int = 16) -> float:
        total_w = sum(int(e["n_weights"]) for e in experts)
        if total_w == 0:
            return 0.0
        total_bits = self.param_count * int(decoder_bits_per_param)
        for e in experts:
            total_bits += len(e["packed_latents"]) * 8 + 16
        return float(total_bits) / float(total_w)

    def export_binary(self) -> bytes:
        """Export shared decoder parameters in compact little-endian binary format for Llama."""
        hdr = struct.pack(
            "<4sIIIIf",
            b"SNWC",
            self.latent_dim,
            self.hidden_dim,
            self.block_size,
            self.latent_bits,
            self.z_max,
        )
        return (
            hdr
            + np.ascontiguousarray(self.W1, dtype="<f4").tobytes()
            + np.ascontiguousarray(self.b1, dtype="<f4").tobytes()
            + np.ascontiguousarray(self.W2, dtype="<f4").tobytes()
            + np.ascontiguousarray(self.b2, dtype="<f4").tobytes()
        )

    @classmethod
    def from_binary(cls, data: bytes) -> "NWCWeightDecoder":
        """Deserialize a shared decoder previously written by `export_binary()`."""
        hdr_size = struct.calcsize("<4sIIIIf")
        if len(data) < hdr_size:
            raise ValueError("Truncated SNWC binary header")
        magic, latent_dim, hidden_dim, block_size, latent_bits, z_max = struct.unpack("<4sIIIIf", data[:hdr_size])
        if magic != b"SNWC":
            raise ValueError(f"Invalid SNWC magic: {magic!r}")
        dec = cls(
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            block_size=block_size,
            latent_bits=latent_bits,
            z_max=z_max,
        )
        off = hdr_size
        n_w1 = hidden_dim * latent_dim
        n_b1 = hidden_dim
        n_w2 = block_size * hidden_dim
        n_b2 = block_size
        need = (n_w1 + n_b1 + n_w2 + n_b2) * 4
        if len(data) < off + need:
            raise ValueError("Truncated SNWC binary weights")
        dec.W1 = np.frombuffer(data, dtype="<f4", count=n_w1, offset=off).reshape(hidden_dim, latent_dim).copy()
        off += n_w1 * 4
        dec.b1 = np.frombuffer(data, dtype="<f4", count=n_b1, offset=off).copy()
        off += n_b1 * 4
        dec.W2 = np.frombuffer(data, dtype="<f4", count=n_w2, offset=off).reshape(block_size, hidden_dim).copy()
        off += n_w2 * 4
        dec.b2 = np.frombuffer(data, dtype="<f4", count=n_b2, offset=off).copy()
        return dec


NWCSharedDecoder = NWCWeightDecoder
