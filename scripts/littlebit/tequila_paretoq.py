#!/usr/bin/env python3
"""Tequila (ICLR 2026) Trapping-Free Ternary Quantization & ParetoQ Multi-Bit Unified QAT
with Hybrid Per-Layer Precision Policy Solver for Llama.

Matches `src/llama-tequila.h` bit-for-bit:
  1. `TequilaTernaryLinear` & `TequilaDualSVIDLinear`:
       - AbsMean ternary quantization `q(w) = alpha * clamp(round(w / alpha), -1, +1)`
       - Deadzone `D = {i : |w_i| <= 0.5 * alpha}`
       - Tequila reactivation in matrix mode `y = (W_tern + lambda * (W * M_dead)) @ x`
         or ICLR 2026 dynamic-bias mode `y = (W_tern @ x) + lambda * sum_{j in D_row} w_{row,j}`
       - Zero-overhead inference export via folded `b_dead_row` + 5-trit/byte `TQ1_58` packing.
  2. `pack_5trits` / `unpack_5trits`:
       - Exact base-3 5-trit-per-byte packing (`3^5 = 243 <= 255` -> `1.60 bpw` exact).
  3. `ParetoQLinear` & `paretoq_quantize_tensor`:
       - Unified 1-bit, 1.58-bit (Tequila ternary), 2-bit (sym/asym), 3-bit, 4-bit QAT
         with learnable per-row scale `alpha` and smooth/LSQ STE gradient scaling.
  4. `solve_hybrid_layer_plan`:
       - Optimal discrete assignment across `{littlebit_1bit, tequila_1.58bit, paretoq_2bit, q4_k_nvfp4}`
         under an exact byte budget (`target_total_gb` or `target_avg_bpw`).
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Packed 5-Trit-Per-Byte TQ1_58 Codec (3^5 = 243 <= 255 -> 1.60 bpw exact)
# ---------------------------------------------------------------------------

_POW3 = (1, 3, 9, 27, 81)


def packed_tq158_bytes(n_weights: int) -> int:
    """Return exact byte count for `n_weights` packed at 5 trits/byte (1.60 bpw)."""
    if n_weights < 0:
        raise ValueError(f"n_weights must be >= 0, got {n_weights}")
    return (int(n_weights) + 4) // 5


def pack_5trits(trits: torch.Tensor | np.ndarray) -> torch.Tensor:
    """Pack arbitrary-shape trits in `{-1, 0, +1}` at 5 trits/byte (`uint8`, values in `0..242`).

    Base-3 encoding matches `llama_tequila_pack_trits`:
      `d = clamp(t, -1, 1) + 1` in `{0, 1, 2}`,
      `byte = d0 + 3*d1 + 9*d2 + 27*d3 + 81*d4`.
    Trailing padding slots (when `numel % 5 != 0`) are encoded as trit `0` (`d = 1`).
    """
    t = torch.as_tensor(trits, dtype=torch.int32).reshape(-1).cpu()
    n = int(t.numel())
    n_bytes = packed_tq158_bytes(n)
    if n == 0:
        return torch.empty((0,), dtype=torch.uint8)
    d = t.clamp(-1, 1) + 1
    rem = n % 5
    if rem != 0:
        pad = torch.ones((5 - rem,), dtype=torch.int32)
        d = torch.cat([d, pad], dim=0)
    d = d.view(n_bytes, 5)
    weights = torch.tensor(_POW3, dtype=torch.int32).view(1, 5)
    packed = (d * weights).sum(dim=-1).to(torch.uint8)
    return packed


def unpack_5trits(
    packed: torch.Tensor | np.ndarray | bytes,
    shape: int | Sequence[int],
) -> torch.Tensor:
    """Unpack TQ1_58 bytes back into `int8` trits in `{-1, 0, +1}` with the given shape or numel."""
    if isinstance(shape, int):
        out_shape = (shape,)
        n = shape
    else:
        out_shape = tuple(int(s) for s in shape)
        n = 1
        for s in out_shape:
            n *= s
    if n < 0:
        raise ValueError(f"Invalid target shape {shape}")
    if isinstance(packed, (bytes, bytearray)):
        p = torch.frombuffer(bytearray(packed), dtype=torch.uint8).clone()
    else:
        p = torch.as_tensor(packed, dtype=torch.uint8).reshape(-1).cpu()
    req_bytes = packed_tq158_bytes(n)
    if int(p.numel()) < req_bytes:
        raise ValueError(f"packed buffer too small: got {int(p.numel())} bytes, need {req_bytes}")
    if n == 0:
        return torch.empty(out_shape, dtype=torch.int8)
    p_use = p[:req_bytes].to(torch.int32)
    if bool((p_use >= 243).any().item()):
        raise ValueError("Invalid TQ1_58 byte >= 243")
    digits = []
    v = p_use
    for _ in range(5):
        digits.append((v % 3) - 1)
        v = torch.div(v, 3, rounding_mode="floor")
    trits = torch.stack(digits, dim=-1).reshape(-1)[:n].to(torch.int8)
    return trits.reshape(out_shape)


def pack_5trits_rows(trits: torch.Tensor | np.ndarray) -> np.ndarray:
    """Pack trits in `{-1, 0, +1}` along the last axis `d_in` at 5 trits/byte LSB-first.

    Input shape: `(..., d_in)` (e.g. `[d_out, d_in]` for dense 2D linears or
    `[n_expert, d_out, d_in]` for 3D MoE expert stacks).
    Output shape: `(..., ceil(d_in / 5))` contiguous `uint8` with values in `0..242`:
      `byte = sum_{m=0..4} (trit[m] + 1) * 3^m`.
    Trailing padding slots in the last byte of each row (when `d_in % 5 != 0`) encode trit `0` (`d = 1`).
    """
    arr = trits.detach().cpu().numpy() if isinstance(trits, torch.Tensor) else np.asarray(trits)
    if arr.ndim < 1:
        raise ValueError(f"pack_5trits_rows expects at least a 1D array, got shape {arr.shape}")
    prefix_shape = arr.shape[:-1]
    d_in = int(arr.shape[-1])
    packed_cols = packed_tq158_bytes(d_in)
    if d_in == 0:
        return np.empty(prefix_shape + (0,), dtype=np.uint8)
    d = np.clip(arr.astype(np.int32, copy=False), -1, 1) + 1
    rem = d_in % 5
    if rem != 0:
        pad_width = [(0, 0)] * (arr.ndim - 1) + [(0, 5 - rem)]
        d = np.pad(d, pad_width, mode="constant", constant_values=1)
    d = d.reshape(prefix_shape + (packed_cols, 5))
    pow3 = np.array(_POW3, dtype=np.int32)
    packed = (d * pow3).sum(axis=-1).astype(np.uint8)
    return np.ascontiguousarray(packed)


def unpack_5trits_rows(packed: torch.Tensor | np.ndarray, d_in: int) -> np.ndarray:
    """Unpack row-packed TQ1_58 bytes `(..., packed_cols)` back to `int8` trits `(..., d_in)` in `{-1, 0, +1}`."""
    if d_in < 0:
        raise ValueError(f"d_in must be >= 0, got {d_in}")
    arr = packed.detach().cpu().numpy() if isinstance(packed, torch.Tensor) else np.asarray(packed)
    if arr.dtype == np.int8:
        arr = arr.view(np.uint8)
    else:
        arr = arr.astype(np.uint8, copy=False)
    if arr.ndim < 1:
        raise ValueError(f"unpack_5trits_rows expects at least a 1D array, got shape {arr.shape}")
    prefix_shape = arr.shape[:-1]
    req_cols = packed_tq158_bytes(d_in)
    if int(arr.shape[-1]) < req_cols:
        raise ValueError(f"packed last dim {arr.shape[-1]} < required {req_cols} for d_in={d_in}")
    if d_in == 0:
        return np.empty(prefix_shape + (0,), dtype=np.int8)
    v = arr[..., :req_cols].astype(np.int32)
    if bool(np.any(v >= 243)):
        raise ValueError("Invalid TQ1_58 byte >= 243")
    digits = []
    for _ in range(5):
        digits.append((v % 3) - 1)
        v = v // 3
    trits = np.stack(digits, axis=-1).reshape(prefix_shape + (req_cols * 5,))[..., :d_in]
    return np.ascontiguousarray(trits.astype(np.int8))


# ---------------------------------------------------------------------------
# 1b. BITCOS Zero-Density Ternary Packing (~1.48 bpw at 52% zeros)
#     Matches `llama_bitcos_*` in `src/llama-tequila.h` bit-for-bit
# ---------------------------------------------------------------------------

def bitcos_effective_bpw(
    bitmap: np.ndarray | int,
    signs: np.ndarray | int,
    row_nz_off: np.ndarray | int | None,
    d_in: int,
    d_out: int | None = None,
    *,
    include_offsets: bool = True,
) -> float:
    """Compute effective BITCOS bits-per-weight (`1 + (1 - zero_frac)` payload + optional offset table)."""
    bm_bytes = int(bitmap.nbytes) if isinstance(bitmap, np.ndarray) else int(bitmap)
    sg_bytes = int(signs.nbytes) if isinstance(signs, np.ndarray) else int(signs)
    off_bytes = 0
    if include_offsets and row_nz_off is not None:
        off_bytes = int(row_nz_off.nbytes) if isinstance(row_nz_off, np.ndarray) else int(row_nz_off)
    if d_out is None:
        if isinstance(bitmap, np.ndarray) and bitmap.ndim >= 2:
            d_out = int(np.prod(bitmap.shape[:-1]))
        elif isinstance(row_nz_off, np.ndarray) and row_nz_off.size >= 2:
            d_out = int(row_nz_off.size - 1)
        else:
            d_out = 1
    n_weights = int(d_out) * int(d_in)
    if n_weights <= 0:
        return 0.0
    return (8.0 * float(bm_bytes + sg_bytes + off_bytes)) / float(n_weights)


def bitcos_pack(trits: torch.Tensor | np.ndarray) -> dict[str, Any]:
    """Pack a 1D `[d_in]` or 2D `[d_out, d_in]` ternary tensor in `{-1, 0, +1}` into BITCOS layout.

    Exact bit layout matching `llama_bitcos_pack_matrix` in `src/llama-tequila.h`:
      - `bitmap`: `uint8 [d_out, ceil(d_in / 8)]`, LSB-first presence bit (`1` if `trit != 0`, `0` if `0`),
                  trailing bits `>= d_in` zeroed.
      - `signs`:  `uint8 [ceil(total_nz / 8)]`, LSB-first compacted sign stream (`1` for `+1`, `0` for `-1`).
      - `row_nz_off`: `uint32 [d_out + 1]` per-row nonzero bit offsets into `signs`.
    """
    arr = trits.detach().cpu().numpy() if isinstance(trits, torch.Tensor) else np.asarray(trits)
    arr = np.clip(arr, -1, 1).astype(np.int8, copy=False)
    was_1d = arr.ndim == 1
    if was_1d:
        arr_2d = arr.reshape(1, -1)
    elif arr.ndim == 2:
        arr_2d = arr
    else:
        raise ValueError(f"bitcos_pack expects 1D or 2D trits, got shape {arr.shape}")

    d_out, d_in = int(arr_2d.shape[0]), int(arr_2d.shape[1])
    bm_row_bytes = (d_in + 7) // 8
    nz_mask = arr_2d != 0

    if d_in == 0:
        bitmap = np.empty((d_out, 0), dtype=np.uint8)
    else:
        bitmap = np.packbits(nz_mask.astype(np.uint8), axis=-1, bitorder="little")
        assert bitmap.shape == (d_out, bm_row_bytes)

    row_counts = nz_mask.sum(axis=-1, dtype=np.uint64)
    row_nz_off = np.zeros((d_out + 1,), dtype=np.uint32)
    row_nz_off[1:] = np.cumsum(row_counts, dtype=np.uint64).astype(np.uint32)
    total_nz = int(row_nz_off[-1])

    if total_nz == 0:
        signs = np.empty((0,), dtype=np.uint8)
    else:
        nz_vals = arr_2d[nz_mask]
        sign_bits = (nz_vals > 0).astype(np.uint8)
        signs = np.packbits(sign_bits, bitorder="little")

    n_weights = d_out * d_in
    zero_frac = (1.0 - float(total_nz) / float(n_weights)) if n_weights > 0 else 0.0
    payload_bpw = bitcos_effective_bpw(bitmap, signs, row_nz_off, d_in, d_out, include_offsets=False)
    effective_bpw = bitcos_effective_bpw(bitmap, signs, row_nz_off, d_in, d_out, include_offsets=True)

    return {
        "bitmap": np.ascontiguousarray(bitmap, dtype=np.uint8),
        "signs": np.ascontiguousarray(signs, dtype=np.uint8),
        "row_nz_off": np.ascontiguousarray(row_nz_off, dtype=np.uint32),
        "d_out": d_out,
        "d_in": d_in,
        "bm_row_bytes": bm_row_bytes,
        "total_nz": total_nz,
        "zero_frac": zero_frac,
        "payload_bpw": payload_bpw,
        "effective_bpw": effective_bpw,
        "was_1d": was_1d,
    }


def bitcos_unpack(
    bitmap: np.ndarray,
    signs: np.ndarray,
    row_nz_off: np.ndarray,
    d_in: int,
) -> np.ndarray:
    """Unpack BITCOS `(bitmap, signs, row_nz_off, d_in)` back into `int8 [d_out, d_in]` in `{-1, 0, +1}`."""
    if d_in < 0:
        raise ValueError(f"d_in must be >= 0, got {d_in}")
    bm = np.asarray(bitmap, dtype=np.uint8)
    if bm.ndim == 1:
        bm = bm.reshape(1, -1)
    if bm.ndim != 2:
        raise ValueError(f"bitmap must be 1D or 2D, got shape {bm.shape}")
    d_out = int(bm.shape[0])
    req_bm_cols = (d_in + 7) // 8
    if int(bm.shape[1]) < req_bm_cols:
        raise ValueError(f"bitmap cols {bm.shape[1]} < required {req_bm_cols} for d_in={d_in}")

    off = np.asarray(row_nz_off, dtype=np.uint32).reshape(-1)
    if off.size < d_out + 1:
        raise ValueError(f"row_nz_off length {off.size} < d_out + 1 ({d_out + 1})")

    out = np.zeros((d_out, d_in), dtype=np.int8)
    if d_in == 0 or d_out == 0:
        return out

    total_nz = int(off[d_out])
    sg = np.asarray(signs, dtype=np.uint8).reshape(-1)
    req_sign_bytes = (total_nz + 7) // 8
    if sg.size < req_sign_bytes:
        raise ValueError(f"signs length {sg.size} < required {req_sign_bytes} for total_nz={total_nz}")
    if total_nz > 0:
        all_sign_bits = np.unpackbits(sg[:req_sign_bytes], bitorder="little")[:total_nz]
    else:
        all_sign_bits = np.empty((0,), dtype=np.uint8)

    bm_bits = np.unpackbits(bm[:, :req_bm_cols], axis=-1, bitorder="little")[:, :d_in].astype(bool)
    for r in range(d_out):
        s0 = int(off[r])
        s1 = int(off[r + 1])
        if s0 > s1 or s1 > total_nz:
            raise ValueError(f"BITCOS row {r} invalid row_nz_off slice [{s0}, {s1}) for total_nz={total_nz}")
        nz_cols = np.flatnonzero(bm_bits[r])
        if nz_cols.size != (s1 - s0):
            raise ValueError(f"BITCOS row {r} popcount {nz_cols.size} != row_nz_off delta {s1 - s0}")
        if nz_cols.size > 0:
            sbits = all_sign_bits[s0:s1]
            out[r, nz_cols] = np.where(sbits > 0, 1, -1).astype(np.int8)

    return np.ascontiguousarray(out)


def bitcos_pack_stack(trits_3d: torch.Tensor | np.ndarray) -> dict[str, Any]:
    """Pack a 2D `[d_out, d_in]` or 3D `[n_exp, d_out, d_in]` ternary tensor into Llama BITCOS GGUF layout.

    Exact wire contract matching C++/CUDA WS1 (`llama_bitcos_*`):
      - `bitmap`: `uint8` shaped `[d_out, bm_row_bytes]` (2D -> GGML `[bm_row_bytes, d_out]`) or
        `[n_exp, d_out, bm_row_bytes]` (3D -> GGML `[bm_row_bytes, d_out, n_exp]`), LSB-first presence bit (`1` = nonzero).
      - `signs`: 1D `uint8` shaped `[max(1, (total_nz + 7) // 8)]`, LSB-first compacted sign stream (`1` = `+1`, `0` = `-1`)
        across ALL `n_exp * d_out` rows in row-major order `row_idx = e * d_out + r`.
      - `row_nz_off`: 1D `int32` shaped `[n_exp * d_out + 1]`, monotonically non-decreasing prefix bit offsets into `signs`.
    """
    arr = trits_3d.detach().cpu().numpy() if isinstance(trits_3d, torch.Tensor) else np.asarray(trits_3d)
    arr = np.clip(arr, -1, 1).astype(np.int8, copy=False)
    if arr.ndim == 2:
        is_3d = False
        n_exp = 1
        d_out, d_in = int(arr.shape[0]), int(arr.shape[1])
        flat_2d = arr
    elif arr.ndim == 3:
        is_3d = True
        n_exp, d_out, d_in = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
        flat_2d = arr.reshape(n_exp * d_out, d_in)
    else:
        raise ValueError(f"bitcos_pack_stack expects 2D [d_out, d_in] or 3D [n_exp, d_out, d_in], got shape {arr.shape}")

    total_rows = n_exp * d_out
    bm_row_bytes = (d_in + 7) // 8
    nz_mask = flat_2d != 0

    if d_in == 0:
        bm_2d = np.empty((total_rows, 0), dtype=np.uint8)
    else:
        bm_2d = np.packbits(nz_mask.astype(np.uint8), axis=-1, bitorder="little")
        assert bm_2d.shape == (total_rows, bm_row_bytes)

    bitmap = bm_2d.reshape(n_exp, d_out, bm_row_bytes) if is_3d else bm_2d

    row_counts = nz_mask.sum(axis=-1, dtype=np.int64)
    cum = np.cumsum(row_counts, dtype=np.int64)
    total_nz = int(cum[-1]) if cum.size > 0 else 0
    if total_nz > int(np.iinfo(np.int32).max):
        raise ValueError(f"BITCOS total_nz={total_nz} exceeds int32 max")

    row_nz_off = np.zeros((total_rows + 1,), dtype=np.int32)
    if cum.size > 0:
        row_nz_off[1:] = cum.astype(np.int32)

    if total_nz == 0:
        signs = np.zeros((1,), dtype=np.uint8)
    else:
        nz_vals = flat_2d[nz_mask]
        sign_bits = (nz_vals > 0).astype(np.uint8)
        signs = np.packbits(sign_bits, bitorder="little")

    n_weights = total_rows * d_in
    zero_frac = (1.0 - float(total_nz) / float(n_weights)) if n_weights > 0 else 0.0
    payload_bpw = bitcos_effective_bpw(bitmap, signs, row_nz_off, d_in, total_rows, include_offsets=False)
    effective_bpw = bitcos_effective_bpw(bitmap, signs, row_nz_off, d_in, total_rows, include_offsets=True)

    return {
        "bitmap": np.ascontiguousarray(bitmap, dtype=np.uint8),
        "signs": np.ascontiguousarray(signs, dtype=np.uint8),
        "row_nz_off": np.ascontiguousarray(row_nz_off, dtype=np.int32),
        "n_expert": int(n_exp) if is_3d else 0,
        "d_out": int(d_out),
        "d_in": int(d_in),
        "bm_row_bytes": int(bm_row_bytes),
        "total_nz": int(total_nz),
        "zero_frac": float(zero_frac),
        "payload_bpw": float(payload_bpw),
        "effective_bpw": float(effective_bpw),
        "shape": tuple(int(s) for s in arr.shape),
        "is_3d": bool(is_3d),
    }


def bitcos_unpack_stack(
    bitmap: np.ndarray,
    signs: np.ndarray,
    row_nz_off: np.ndarray,
    d_in: int,
) -> np.ndarray:
    """Unpack 2D `[d_out, bm_row_bytes]` or 3D `[n_exp, d_out, bm_row_bytes]` BITCOS stack back to `int8` trits."""
    if d_in < 0:
        raise ValueError(f"d_in must be >= 0, got {d_in}")
    bm_raw = np.asarray(bitmap)
    bm = bm_raw.view(np.uint8) if bm_raw.dtype == np.int8 else bm_raw.astype(np.uint8, copy=False)
    if bm.ndim == 2:
        is_3d = False
        n_exp = 1
        d_out = int(bm.shape[0])
        bm_2d = bm
    elif bm.ndim == 3:
        is_3d = True
        n_exp, d_out = int(bm.shape[0]), int(bm.shape[1])
        bm_2d = bm.reshape(n_exp * d_out, int(bm.shape[2]))
    else:
        raise ValueError(f"bitcos_unpack_stack expects 2D or 3D bitmap, got shape {bm.shape}")

    total_rows = n_exp * d_out
    req_bm_cols = (d_in + 7) // 8
    if int(bm_2d.shape[1]) < req_bm_cols:
        raise ValueError(f"bitmap cols {bm_2d.shape[1]} < required {req_bm_cols} for d_in={d_in}")

    off = np.asarray(row_nz_off, dtype=np.int64).reshape(-1)
    if off.size < total_rows + 1:
        raise ValueError(f"row_nz_off length {off.size} < total_rows + 1 ({total_rows + 1})")

    out_shape = (n_exp, d_out, d_in) if is_3d else (d_out, d_in)
    if d_in == 0 or total_rows == 0:
        return np.zeros(out_shape, dtype=np.int8)

    off_use = off[: total_rows + 1]
    deltas = np.diff(off_use)
    if bool(np.any(off_use < 0)) or bool(np.any(deltas < 0)):
        raise ValueError("BITCOS row_nz_off must be non-negative and monotonically non-decreasing")

    start_bit = int(off_use[0])
    end_bit = int(off_use[total_rows])
    total_nz = end_bit - start_bit

    sg_raw = np.asarray(signs).reshape(-1)
    sg = sg_raw.view(np.uint8) if sg_raw.dtype == np.int8 else sg_raw.astype(np.uint8, copy=False)
    req_sign_bytes = (end_bit + 7) // 8
    if sg.size < req_sign_bytes:
        raise ValueError(f"signs length {sg.size} < required {req_sign_bytes} for end_bit={end_bit}")

    bm_bits = np.unpackbits(bm_2d[:, :req_bm_cols], axis=-1, bitorder="little")[:, :d_in].astype(bool)
    row_counts = bm_bits.sum(axis=-1, dtype=np.int64)
    if not np.array_equal(row_counts, deltas):
        bad = int(np.flatnonzero(row_counts != deltas)[0])
        raise ValueError(f"BITCOS row {bad} popcount {int(row_counts[bad])} != row_nz_off delta {int(deltas[bad])}")

    out_2d = np.zeros((total_rows, d_in), dtype=np.int8)
    if total_nz > 0:
        all_sign_bits = np.unpackbits(sg[:req_sign_bytes], bitorder="little")[start_bit:end_bit]
        out_2d[bm_bits] = np.where(all_sign_bits > 0, 1, -1).astype(np.int8)

    return np.ascontiguousarray(out_2d.reshape(out_shape), dtype=np.int8)


def fold_tequila_and_kbvq_bias(
    tq_bias: torch.Tensor | np.ndarray | None,
    kbvq_bias: torch.Tensor | np.ndarray | None,
) -> np.ndarray | None:
    """Fold Tequila dynamic bias (`tq158.bias`) and KBVQ channel bias (`lb.bias`) into a single FP32 tensor.

    Returns `None` when both inputs are `None`, otherwise returns a contiguous `np.float32` array equal to
    `tq_bias + kbvq_bias` (eliminating separate `lb.bias` storage and extra graph ops at inference).
    """
    if tq_bias is None and kbvq_bias is None:
        return None
    if tq_bias is None:
        return np.ascontiguousarray(_to_numpy(kbvq_bias), dtype=np.float32)
    if kbvq_bias is None:
        return np.ascontiguousarray(_to_numpy(tq_bias), dtype=np.float32)

    a = _to_numpy(tq_bias).astype(np.float32, copy=False)
    b = _to_numpy(kbvq_bias).astype(np.float32, copy=False)
    if a.ndim == b.ndim + 1 and a.shape[-1] == 1:
        a = a[..., 0]
    elif b.ndim == a.ndim + 1 and b.shape[-1] == 1:
        b = b[..., 0]
    if a.shape != b.shape:
        raise ValueError(f"Cannot fold mismatched bias shapes: tq_bias={a.shape} vs kbvq_bias={b.shape}")
    return np.ascontiguousarray(a + b, dtype=np.float32)


# ---------------------------------------------------------------------------
# 2. Tequila Trapping-Free Ternary Quantization (ICLR 2026)
# ---------------------------------------------------------------------------

def _tequila_ternary_weight(
    w: torch.Tensor,
    tequila_lambda: float = 1e-3,
    eps: float = 1e-6,
    per_row_scale: bool = True,
    bias_mode: bool = False,
    use_ste: bool = True,
    ste_in_deadzone: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute effective Tequila ternary weights matching `llama_tequila_ternary_weight`.

    Returns `(w_eff, m_dead, alpha)`.
    """
    if per_row_scale:
        alpha = w.abs().mean(dim=-1, keepdim=True) + float(eps)
    else:
        alpha = w.abs().mean() + float(eps)
    delta = 0.5 * alpha

    # Strict > matches ggml_step(z) = (z > 0 ? 1 : 0); detached masks match ggml ignore_src[0]=true
    with torch.no_grad():
        m_pos = (w > delta).to(w.dtype)
        m_neg = ((-w) > delta).to(w.dtype)
        q_trit = m_pos - m_neg
        m_act = m_pos + m_neg
        m_dead = 1.0 - m_act

    w_eff = q_trit * alpha

    if use_ste:
        ste_zero = w - w.detach()
        if not ste_in_deadzone:
            ste_zero = ste_zero * m_act
        w_eff = w_eff + ste_zero

    if tequila_lambda != 0.0 and not bias_mode:
        w_eff = w_eff + float(tequila_lambda) * (w * m_dead)

    return w_eff, m_dead, alpha


class TequilaTernaryLinear(nn.Module):
    """Tequila (ICLR 2026) Trapping-Free Ternary Linear Layer.

    Standard AbsMean ternary quantization traps weights with `|w| <= 0.5 * alpha` in the deadzone.
    Tequila reactivates deadzone weights via either:
      - `bias_mode=False`: `y = (W_tern_ste + lambda * (W * M_dead)) @ x + b`
      - `bias_mode=True` (ICLR 2026 Eq. 4-5): `y = (W_tern_ste @ x) + b + lambda * sum_{j in D_row} W[row, j]`
        where `b_dead_row` folds cleanly into row bias at inference with zero FLOPs overhead.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        *,
        tequila_lambda: float = 1e-3,
        eps: float = 1e-6,
        per_row_scale: bool = True,
        bias_mode: bool = False,
        use_ste: bool = True,
        ste_in_deadzone: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.tequila_lambda = float(tequila_lambda)
        self.eps = float(eps)
        self.per_row_scale = bool(per_row_scale)
        self.bias_mode = bool(bias_mode)
        self.use_ste = bool(use_ste)
        self.ste_in_deadzone = bool(ste_in_deadzone)

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in = max(1, self.in_features)
            bound = 1.0 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        tequila_lambda: float = 1e-3,
        eps: float = 1e-6,
        per_row_scale: bool = True,
        bias_mode: bool = False,
        use_ste: bool = True,
        ste_in_deadzone: bool = False,
    ) -> "TequilaTernaryLinear":
        mod = cls(
            linear.in_features,
            linear.out_features,
            bias=(linear.bias is not None),
            tequila_lambda=tequila_lambda,
            eps=eps,
            per_row_scale=per_row_scale,
            bias_mode=bias_mode,
            use_ste=use_ste,
            ste_in_deadzone=ste_in_deadzone,
        )
        with torch.no_grad():
            mod.weight.copy_(linear.weight)
            if linear.bias is not None and mod.bias is not None:
                mod.bias.copy_(linear.bias)
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_eff, m_dead, _ = _tequila_ternary_weight(
            self.weight,
            tequila_lambda=self.tequila_lambda,
            eps=self.eps,
            per_row_scale=self.per_row_scale,
            bias_mode=self.bias_mode,
            use_ste=self.use_ste,
            ste_in_deadzone=self.ste_in_deadzone,
        )
        y = F.linear(x, w_eff, self.bias)
        if self.bias_mode and self.tequila_lambda != 0.0:
            b_dead = self.tequila_lambda * (self.weight * m_dead).sum(dim=-1)
            y = y + b_dead
        return y

    @torch.no_grad()
    def deadzone_fraction(self) -> float:
        _, m_dead, _ = _tequila_ternary_weight(
            self.weight,
            tequila_lambda=0.0,
            eps=self.eps,
            per_row_scale=self.per_row_scale,
            bias_mode=False,
            use_ste=False,
        )
        return float(m_dead.mean().item())

    @torch.no_grad()
    def export_tq158(self) -> dict:
        """Export packed 5-trit/byte TQ1_58 weights + scales + folded dynamic bias `b_dead_row`."""
        w = self.weight.detach().float()
        if self.per_row_scale:
            alpha = w.abs().mean(dim=-1, keepdim=True) + self.eps
        else:
            alpha = w.abs().mean().view(1, 1) + self.eps
        delta = 0.5 * alpha
        m_pos = w > delta
        m_neg = (-w) > delta
        trits = (m_pos.to(torch.int8) - m_neg.to(torch.int8))
        m_dead = ~(m_pos | m_neg)
        b_dead_row = self.tequila_lambda * (w * m_dead.float()).sum(dim=-1)
        orig_bias = self.bias.detach().float() if self.bias is not None else None
        if self.bias_mode:
            folded_bias = b_dead_row if orig_bias is None else (orig_bias + b_dead_row)
            w_dead_eff = None
        else:
            # Matrix-mode layers multiply x by lambda * (W * M_dead) rather than adding a constant bias.
            folded_bias = orig_bias
            w_dead_eff = self.tequila_lambda * (w * m_dead.float())
        packed = pack_5trits(trits)
        return {
            "packed": packed,
            "trits": trits,
            "scales": alpha.squeeze(-1) if self.per_row_scale else alpha.reshape(1),
            "b_dead_row": b_dead_row,
            "orig_bias": orig_bias,
            "folded_bias": folded_bias,
            "w_dead_eff": w_dead_eff,
            "bias_mode": self.bias_mode,
            "shape": (self.out_features, self.in_features),
            "per_row_scale": self.per_row_scale,
            "deadzone_frac": float(m_dead.float().mean().item()),
            "effective_bpw": 8.0 * float(packed.numel()) / max(1, self.out_features * self.in_features),
        }

    @staticmethod
    @torch.no_grad()
    def forward_exported(x: torch.Tensor, exported: dict, include_dead_bias: bool = True) -> torch.Tensor:
        """Evaluate packed TQ1_58 inference (zero runtime deadzone FLOPs in bias_mode)."""
        shape = exported["shape"]
        trits = unpack_5trits(exported["packed"], shape).to(x.device, dtype=x.dtype)
        scales = exported["scales"].to(x.device, dtype=x.dtype)
        if exported.get("per_row_scale", True):
            w_tern = trits * scales.view(-1, 1)
        else:
            w_tern = trits * scales.view(1, 1)
        if include_dead_bias and not exported.get("bias_mode", True) and exported.get("w_dead_eff") is not None:
            w_tern = w_tern + exported["w_dead_eff"].to(x.device, dtype=x.dtype)
        raw_bias = exported["folded_bias"] if include_dead_bias else exported.get("orig_bias")
        bias = raw_bias.to(x.device, dtype=x.dtype) if raw_bias is not None else None
        return F.linear(x, w_tern, bias)


@torch.no_grad()
def export_tq158_weights(
    weight: torch.Tensor | np.ndarray,
    *,
    bias: torch.Tensor | np.ndarray | None = None,
    tequila_lambda: float = 1e-3,
    eps: float = 1e-6,
    per_row_scale: bool = True,
    bias_mode: bool = True,
) -> dict[str, Any]:
    """Quantize and export a 2D `[d_out, d_in]` linear or 3D `[n_expert, d_out, d_in]` MoE expert stack to TQ1_58."""
    w = torch.as_tensor(weight, dtype=torch.float32).detach().cpu()
    if w.ndim not in (2, 3):
        raise ValueError(f"export_tq158_weights expects 2D [d_out, d_in] or 3D [n_expert, d_out, d_in], got {tuple(w.shape)}")

    if per_row_scale:
        alpha = w.abs().mean(dim=-1, keepdim=True) + float(eps)
    elif w.ndim == 2:
        alpha = w.abs().mean().view(1, 1) + float(eps)
    else:
        alpha = w.abs().mean(dim=(-2, -1), keepdim=True) + float(eps)

    delta = 0.5 * alpha
    m_pos = w > delta
    m_neg = (-w) > delta
    trits = m_pos.to(torch.int8) - m_neg.to(torch.int8)
    m_dead = ~(m_pos | m_neg)
    b_dead_row = float(tequila_lambda) * (w * m_dead.float()).sum(dim=-1)

    orig_bias = torch.as_tensor(bias, dtype=torch.float32).detach().cpu() if bias is not None else None
    if bias_mode:
        folded_bias = b_dead_row if orig_bias is None else (orig_bias + b_dead_row)
    else:
        folded_bias = orig_bias

    packed_rows = pack_5trits_rows(trits)
    scales_out = alpha.squeeze(-1) if per_row_scale else alpha.reshape(w.shape[:-2] + (1,))
    return {
        "packed": torch.from_numpy(packed_rows),
        "trits": trits,
        "scales": scales_out,
        "b_dead_row": b_dead_row,
        "orig_bias": orig_bias,
        "folded_bias": folded_bias,
        "bias_mode": bool(bias_mode),
        "tequila_lambda": float(tequila_lambda),
        "shape": tuple(int(s) for s in w.shape),
        "per_row_scale": bool(per_row_scale),
        "deadzone_frac": float(m_dead.float().mean().item()),
        "effective_bpw": 8.0 * float(packed_rows.size) / max(1, int(w.numel())),
    }


def _to_numpy(val: torch.Tensor | np.ndarray) -> np.ndarray:
    return val.detach().cpu().numpy() if isinstance(val, torch.Tensor) else np.asarray(val)


def _extract_tq158_arrays(
    exported: dict[str, Any] | TequilaTernaryLinear | Sequence[dict[str, Any] | TequilaTernaryLinear],
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Normalize 2D or 3D TQ1_58 export payloads into `(trits_int8, scales_f16, bias_f32_or_none)`."""
    if isinstance(exported, TequilaTernaryLinear):
        if not exported.bias_mode and float(exported.tequila_lambda) != 0.0:
            raise ValueError(
                "Cannot export matrix-mode (bias_mode=False) TequilaTernaryLinear with nonzero "
                f"tequila_lambda={exported.tequila_lambda} to TQ1_58 GGUF: TQ1_58 kernels have no "
                "dense deadzone reactivation matrix. Train/export with bias_mode=True or tequila_lambda=0.0."
            )
        exported = exported.export_tq158()

    if isinstance(exported, Sequence) and not isinstance(exported, (str, bytes, bytearray)):
        if len(exported) == 0:
            raise ValueError("Cannot export empty expert sequence to TQ1_58 GGUF")
        trits_list: list[np.ndarray] = []
        scales_list: list[np.ndarray] = []
        bias_list: list[np.ndarray | None] = []
        expected_shape: tuple[int, int] | None = None
        for idx, item in enumerate(exported):
            t_e, s_e, b_e = _extract_tq158_arrays(item)
            if t_e.ndim != 2:
                raise ValueError(f"Expert {idx} must be 2D [d_out, d_in], got shape {t_e.shape}")
            if expected_shape is None:
                expected_shape = (int(t_e.shape[0]), int(t_e.shape[1]))
            elif (int(t_e.shape[0]), int(t_e.shape[1])) != expected_shape:
                raise ValueError(f"Expert {idx} shape {t_e.shape} != expert 0 shape {expected_shape}")
            trits_list.append(t_e)
            scales_list.append(s_e)
            bias_list.append(b_e)
        trits_3d = np.ascontiguousarray(np.stack(trits_list, axis=0), dtype=np.int8)
        scales_3d = np.ascontiguousarray(np.stack(scales_list, axis=0), dtype=np.float16)
        if any(b is not None for b in bias_list):
            d_out = expected_shape[0]
            bias_3d = np.ascontiguousarray(
                np.stack(
                    [b if b is not None else np.zeros((d_out,), dtype=np.float32) for b in bias_list],
                    axis=0,
                ),
                dtype=np.float32,
            )
            if bool(np.all(bias_3d == 0.0)):
                bias_3d = None
        else:
            bias_3d = None
        return trits_3d, scales_3d, bias_3d

    if not isinstance(exported, dict):
        raise TypeError(f"Unsupported TQ1_58 export object of type {type(exported).__name__}")

    if exported.get("bias_mode") is False:
        lam = float(exported.get("tequila_lambda", 0.0))
        b_dead = exported.get("b_dead_row")
        has_nonzero_dead = (
            b_dead is not None
            and _to_numpy(b_dead).size > 0
            and float(np.max(np.abs(_to_numpy(b_dead)))) > 0.0
        )
        if lam != 0.0 or has_nonzero_dead:
            raise ValueError(
                "Cannot export matrix-mode (bias_mode=False) TQ1_58 payload with active deadzone "
                "reactivation to GGUF: TQ1_58 kernels do not represent lambda*(W*M_dead)@x. "
                "Export with bias_mode=True or tequila_lambda=0.0."
            )

    if exported.get("trits") is not None:
        trits = np.ascontiguousarray(_to_numpy(exported["trits"]), dtype=np.int8)
        if trits.ndim not in (2, 3):
            raise ValueError(f"trits must be 2D [d_out, d_in] or 3D [n_expert, d_out, d_in], got shape {trits.shape}")
    elif exported.get("packed") is not None and exported.get("shape") is not None:
        shape = tuple(int(s) for s in exported["shape"])
        if len(shape) not in (2, 3):
            raise ValueError(f"shape must be 2D or 3D, got {shape}")
        p_arr = _to_numpy(exported["packed"])
        req_cols = packed_tq158_bytes(shape[-1])
        if p_arr.shape == shape[:-1] + (req_cols,):
            trits = unpack_5trits_rows(p_arr, shape[-1])
        else:
            trits = unpack_5trits(p_arr, shape).numpy()
    else:
        raise ValueError("exported dict must contain 'trits' or ('packed', 'shape')")

    if "scales" not in exported or exported["scales"] is None:
        raise ValueError("exported dict must contain 'scales'")
    scales_raw = _to_numpy(exported["scales"]).astype(np.float32, copy=False)
    is_3d = trits.ndim == 3
    if not is_3d:
        d_out = int(trits.shape[0])
        if scales_raw.ndim == 2 and scales_raw.shape == (d_out, 1):
            scales_arr = scales_raw[:, 0]
        elif scales_raw.size == 1:
            scales_arr = np.full((d_out,), float(scales_raw.reshape(-1)[0]), dtype=np.float32)
        elif scales_raw.shape == (d_out,):
            scales_arr = scales_raw
        else:
            raise ValueError(f"2D scales shape {scales_raw.shape} incompatible with d_out={d_out}")
        expected_bias_shape: tuple[int, ...] = (d_out,)
    else:
        n_expert, d_out = int(trits.shape[0]), int(trits.shape[1])
        if scales_raw.ndim == 3 and scales_raw.shape == (n_expert, d_out, 1):
            scales_arr = scales_raw[:, :, 0]
        elif scales_raw.ndim == 2 and scales_raw.shape == (n_expert, 1):
            scales_arr = np.broadcast_to(scales_raw, (n_expert, d_out)).copy()
        elif scales_raw.ndim == 1 and scales_raw.shape == (n_expert,):
            scales_arr = np.broadcast_to(scales_raw[:, None], (n_expert, d_out)).copy()
        elif scales_raw.size == 1:
            scales_arr = np.full((n_expert, d_out), float(scales_raw.reshape(-1)[0]), dtype=np.float32)
        elif scales_raw.shape == (n_expert, d_out):
            scales_arr = scales_raw
        else:
            raise ValueError(
                f"3D scales shape {scales_raw.shape} incompatible with (n_expert={n_expert}, d_out={d_out})"
            )
        expected_bias_shape = (n_expert, d_out)

    scales_f16 = np.ascontiguousarray(scales_arr, dtype=np.float16)

    raw_bias = None
    if exported.get("bias") is not None:
        raw_bias = exported["bias"]
    elif "folded_bias" in exported:
        raw_bias = exported["folded_bias"]
    elif exported.get("b_dead_row") is not None:
        raw_bias = exported["b_dead_row"]

    bias_f32: np.ndarray | None = None
    if raw_bias is not None:
        b_arr = _to_numpy(raw_bias).astype(np.float32, copy=False)
        if b_arr.ndim == trits.ndim and b_arr.shape[-1] == 1:
            b_arr = b_arr[..., 0]
        if b_arr.shape != expected_bias_shape:
            raise ValueError(f"bias shape {b_arr.shape} != expected {expected_bias_shape}")
        if not bool(np.all(b_arr == 0.0)):
            bias_f32 = np.ascontiguousarray(b_arr, dtype=np.float32)

    return trits, scales_f16, bias_f32


def export_tq158_gguf_tensors(
    name: str,
    exported: dict[str, Any] | TequilaTernaryLinear | Sequence[dict[str, Any] | TequilaTernaryLinear],
    *,
    as_i8: bool = False,
) -> dict[str, Any]:
    """Build GGUF tensor dict and metadata KV matching Llama's C++ `TQ1_58` loader contract.

    Supports both 2D dense linears (`[d_out, d_in]`) and 3D MoE expert stacks (`[n_expert, d_out, d_in]`
    or a sequence of per-expert `export_tq158()` dicts / `TequilaTernaryLinear` modules).

    Emits:
      - `<name>.tq158.packed`: U8 (or I8 view when `as_i8=True`), numpy `[d_out, packed_cols]` or
        `[n_expert, d_out, packed_cols]` (ggml order `[packed_cols, d_out]` or `[packed_cols, d_out, n_expert]`),
        where `packed_cols = ceil(d_in / 5)` packing 5 trits/byte LSB-first:
        `byte = sum_{m=0..4} (trit[m] + 1) * 3^m` in `[0, 242]`.
      - `<name>.tq158.scales`: F16, numpy `[d_out]` or `[n_expert, d_out]` (ggml `[d_out]` or `[d_out, n_expert]`).
      - `<name>.tq158.bias`  : optional F32, numpy `[d_out]` or `[n_expert, d_out]`, omitted when zero/absent.
      - KV `tequila.<name>.d_in` (uint32): exact `d_in` (preserving exact column count when `d_in % 5 != 0`).
    """
    trits, scales_f16, bias_f32 = _extract_tq158_arrays(exported)
    is_3d = trits.ndim == 3
    if is_3d:
        n_expert, d_out, d_in = (int(trits.shape[0]), int(trits.shape[1]), int(trits.shape[2]))
    else:
        n_expert = 0
        d_out, d_in = (int(trits.shape[0]), int(trits.shape[1]))

    packed_u8 = pack_5trits_rows(trits)
    packed_cols = int(packed_u8.shape[-1])
    packed_out = packed_u8.view(np.int8) if as_i8 else packed_u8

    tensors: dict[str, np.ndarray] = {
        f"{name}.tq158.packed": packed_out,
        f"{name}.tq158.scales": scales_f16,
    }
    if bias_f32 is not None:
        tensors[f"{name}.tq158.bias"] = bias_f32

    kv: dict[str, int] = {
        f"tequila.{name}.d_in": int(d_in),
    }
    ggml_shapes = {t_name: tuple(int(s) for s in reversed(arr.shape)) for t_name, arr in tensors.items()}
    return {
        "tensors": tensors,
        "kv": kv,
        "ggml_shapes": ggml_shapes,
        "d_in": int(d_in),
        "d_out": int(d_out),
        "packed_cols": int(packed_cols),
        "n_expert": int(n_expert),
    }


def write_tq158_to_gguf(
    writer: Any,
    base_name: str,
    exported: dict[str, Any] | TequilaTernaryLinear | Sequence[dict[str, Any] | TequilaTernaryLinear],
) -> dict[str, Any]:
    """Write Tequila `TQ1_58` tensors and metadata KV to a `gguf.GGUFWriter` (2D linear or 3D MoE stack).

    Because `gguf-py` has no `U8` tensor type, `<base_name>.tq158.packed` is stored as `I8` with the
    identical raw byte bit-pattern (`0..242` as `uint8_t`), matching `littlebit.py` and `llama-model.cpp`.
    """
    bundle = export_tq158_gguf_tensors(base_name, exported, as_i8=False)
    for t_name, arr in bundle["tensors"].items():
        if t_name.endswith(".tq158.packed") and arr.dtype == np.uint8:
            writer.add_tensor(t_name, arr.view(np.int8))
        else:
            writer.add_tensor(t_name, arr)
    for k, v in bundle["kv"].items():
        writer.add_uint32(k, int(v))
    return bundle


def export_bitcos_tensors(
    weight_or_trits: torch.Tensor | np.ndarray,
    scales: torch.Tensor | np.ndarray | None,
    base_name: str,
    *,
    bias: torch.Tensor | np.ndarray | None = None,
    kbvq_bias: torch.Tensor | np.ndarray | None = None,
    tequila_lambda: float = 0.0,
    eps: float = 1e-6,
) -> dict[str, Any]:
    """Build BITCOS GGUF tensor dict and `d_in_map` matching Llama's C++/CUDA BITCOS contract.

    Accepts 2D `[d_out, d_in]` or 3D `[n_exp, d_out, d_in]` ternary trits in `{-1, 0, +1}` or float weights
    (auto-quantized via AbsMean ternary when `scales is None` or values are not in `{-1, 0, +1}`).
    Folds `bias` (`tq158.bias`) and `kbvq_bias` (`lb.bias`) into a single FP32 `{base_name}.bitcos.bias`.
    """
    arr = _to_numpy(weight_or_trits)
    if arr.ndim not in (2, 3):
        raise ValueError(f"export_bitcos_tensors expects 2D or 3D input, got shape {arr.shape}")
    is_3d = arr.ndim == 3
    if is_3d:
        n_exp, d_out, d_in = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
        expected_row_shape: tuple[int, ...] = (n_exp, d_out)
    else:
        n_exp = 0
        d_out, d_in = int(arr.shape[0]), int(arr.shape[1])
        expected_row_shape = (d_out,)

    def _normalize_scales(s_in: torch.Tensor | np.ndarray) -> np.ndarray:
        sr = _to_numpy(s_in).astype(np.float32, copy=False)
        if not is_3d:
            if sr.ndim == 2 and sr.shape == (d_out, 1):
                sr = sr[:, 0]
            elif sr.size == 1:
                sr = np.full((d_out,), float(sr.reshape(-1)[0]), dtype=np.float32)
            elif sr.shape != (d_out,):
                raise ValueError(f"2D BITCOS scales shape {sr.shape} incompatible with d_out={d_out}")
        else:
            if sr.ndim == 3 and sr.shape == (n_exp, d_out, 1):
                sr = sr[:, :, 0]
            elif sr.ndim == 2 and sr.shape == (n_exp, 1):
                sr = np.broadcast_to(sr, (n_exp, d_out)).copy()
            elif sr.ndim == 1 and sr.shape == (n_exp,):
                sr = np.broadcast_to(sr[:, None], (n_exp, d_out)).copy()
            elif sr.size == 1:
                sr = np.full((n_exp, d_out), float(sr.reshape(-1)[0]), dtype=np.float32)
            elif sr.shape != (n_exp, d_out):
                raise ValueError(f"3D BITCOS scales shape {sr.shape} incompatible with {(n_exp, d_out)}")
        return np.ascontiguousarray(sr, dtype=np.float16)

    dead_bias: np.ndarray | None = None
    if np.issubdtype(arr.dtype, np.integer):
        trits = np.clip(arr, -1, 1).astype(np.int8, copy=False)
        scales_f16 = (
            _normalize_scales(scales)
            if scales is not None
            else np.ones(expected_row_shape, dtype=np.float16)
        )
    else:
        wf = arr.astype(np.float32, copy=False)
        if scales is not None and bool(np.all((wf == -1.0) | (wf == 0.0) | (wf == 1.0))):
            trits = wf.astype(np.int8)
            scales_f16 = _normalize_scales(scales)
        else:
            if scales is None:
                alpha = np.mean(np.abs(wf), axis=-1, keepdims=True) + float(eps)
                scales_f16 = np.ascontiguousarray(alpha[..., 0], dtype=np.float16)
            else:
                scales_f16 = _normalize_scales(scales)
                alpha = scales_f16.astype(np.float32)[..., None]
            delta = 0.5 * alpha
            m_pos = wf > delta
            m_neg = (-wf) > delta
            trits = m_pos.astype(np.int8) - m_neg.astype(np.int8)
            if float(tequila_lambda) != 0.0 and bias is None:
                m_dead = ~(m_pos | m_neg)
                dead_bias = (float(tequila_lambda) * np.sum(wf * m_dead.astype(np.float32), axis=-1)).astype(np.float32)

    tq_bias_in = bias if bias is not None else dead_bias
    folded = fold_tequila_and_kbvq_bias(tq_bias_in, kbvq_bias)
    bias_f32: np.ndarray | None = None
    if folded is not None:
        if folded.ndim == arr.ndim and folded.shape[-1] == 1:
            folded = folded[..., 0]
        if folded.shape != expected_row_shape:
            raise ValueError(f"BITCOS bias shape {folded.shape} != expected {expected_row_shape}")
        if not bool(np.all(folded == 0.0)):
            bias_f32 = np.ascontiguousarray(folded, dtype=np.float32)

    packed = bitcos_pack_stack(trits)
    tensors: dict[str, np.ndarray] = {
        f"{base_name}.bitcos.bitmap": packed["bitmap"],
        f"{base_name}.bitcos.signs": packed["signs"],
        f"{base_name}.bitcos.row_nz_off": packed["row_nz_off"],
        f"{base_name}.bitcos.scales": scales_f16,
    }
    if bias_f32 is not None:
        tensors[f"{base_name}.bitcos.bias"] = bias_f32

    d_in_map = {base_name: int(d_in)}
    kv = {
        f"bitcos.d_in.{base_name}": int(d_in),
        f"bitcos.{base_name}.d_in": int(d_in),
        f"tequila.d_in.{base_name}": int(d_in),
        f"tequila.{base_name}.d_in": int(d_in),
    }
    ggml_shapes = {k: tuple(int(s) for s in reversed(v.shape)) for k, v in tensors.items()}
    return {
        "tensors": tensors,
        "d_in_map": d_in_map,
        "kv": kv,
        "ggml_shapes": ggml_shapes,
        "d_in": int(d_in),
        "d_out": int(d_out),
        "n_expert": int(n_exp),
        "bm_row_bytes": int(packed["bm_row_bytes"]),
        "total_nz": int(packed["total_nz"]),
        "zero_frac": float(packed["zero_frac"]),
        "payload_bpw": float(packed["payload_bpw"]),
        "effective_bpw": float(packed["effective_bpw"]),
    }


def write_bitcos_to_gguf_writer(
    writer: Any,
    tensors: dict[str, Any],
    d_in_map: dict[str, int] | None = None,
    *,
    set_enabled: bool = True,
) -> dict[str, Any]:
    """Write BITCOS tensors and metadata KV to a `gguf.GGUFWriter` matching C++/CUDA WS1 contract.

    Stores `*.bitcos.bitmap` and `*.bitcos.signs` as `I8` (`arr.view(np.int8)` -> `GGML_TYPE_I8`),
    `*.bitcos.row_nz_off` as `I32`, `*.bitcos.scales` as `F16`, and optional `*.bitcos.bias` as `F32`.
    Accepts either `(writer, tensors_dict, d_in_map)` or `(writer, bundle_from_export_bitcos_tensors)`.
    """
    if d_in_map is None and isinstance(tensors, dict) and "tensors" in tensors and "d_in_map" in tensors:
        bundle = tensors
        t_dict = bundle["tensors"]
        din_dict = bundle["d_in_map"]
    else:
        t_dict = tensors
        din_dict = d_in_map or {}

    for t_name, raw_arr in t_dict.items():
        arr = np.ascontiguousarray(raw_arr)
        if t_name.endswith(".bitcos.bitmap") or t_name.endswith(".bitcos.signs"):
            arr_i8 = arr.view(np.int8) if arr.dtype == np.uint8 else arr.astype(np.int8, copy=False)
            writer.add_tensor(t_name, arr_i8)
        elif t_name.endswith(".bitcos.row_nz_off"):
            writer.add_tensor(t_name, arr.astype(np.int32, copy=False))
        elif t_name.endswith(".bitcos.scales"):
            writer.add_tensor(t_name, arr.astype(np.float16, copy=False))
        elif t_name.endswith(".bitcos.bias"):
            writer.add_tensor(t_name, arr.astype(np.float32, copy=False))
        else:
            writer.add_tensor(t_name, arr)

    for base_name, d_in in din_dict.items():
        d_val = int(d_in)
        writer.add_uint32(f"bitcos.d_in.{base_name}", d_val)
        writer.add_uint32(f"bitcos.{base_name}.d_in", d_val)
        writer.add_uint32(f"tequila.d_in.{base_name}", d_val)
        writer.add_uint32(f"tequila.{base_name}.d_in", d_val)

    if set_enabled and hasattr(writer, "add_bool"):
        kv_list = getattr(writer, "kv_data", None)
        already = isinstance(kv_list, list) and any("bitcos.enabled" in kd for kd in kv_list)
        if not already:
            writer.add_bool("bitcos.enabled", True)

    return {"tensors": t_dict, "d_in_map": din_dict}


class TequilaDualSVIDLinear(nn.Module):
    """Ternary Dual-SVID factorized linear combining Tequila reactivation with LittleBit `U, V, h, g, l`.

    Matches `llama_tequila_dual_svid_linear` in `src/llama-tequila.h`:
      `y = sum_p ((((x * g_p) @ TequilaTernary(V_p)) * l_p) @ TequilaTernary(U_p)^T) * h_p`
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        n_paths: int = 1,
        *,
        tequila_lambda: float = 1e-3,
        eps: float = 1e-6,
        per_row_scale: bool = True,
        use_ste: bool = True,
        ste_in_deadzone: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.n_paths = int(n_paths)
        self.tequila_lambda = float(tequila_lambda)
        self.eps = float(eps)
        self.per_row_scale = bool(per_row_scale)
        self.use_ste = bool(use_ste)
        self.ste_in_deadzone = bool(ste_in_deadzone)

        self.u = nn.ParameterList([nn.Parameter(torch.randn(out_features, rank) * 0.1) for _ in range(n_paths)])
        self.v = nn.ParameterList([nn.Parameter(torch.randn(in_features, rank) * 0.1) for _ in range(n_paths)])
        self.h = nn.ParameterList([nn.Parameter(torch.ones(out_features)) for _ in range(n_paths)])
        self.g = nn.ParameterList([nn.Parameter(torch.ones(in_features)) for _ in range(n_paths)])
        self.l = nn.ParameterList([nn.Parameter(torch.ones(rank)) for _ in range(n_paths)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = None
        for pi in range(self.n_paths):
            tv, _, _ = _tequila_ternary_weight(
                self.v[pi],
                tequila_lambda=self.tequila_lambda,
                eps=self.eps,
                per_row_scale=self.per_row_scale,
                bias_mode=False,
                use_ste=self.use_ste,
                ste_in_deadzone=self.ste_in_deadzone,
            )
            tu, _, _ = _tequila_ternary_weight(
                self.u[pi],
                tequila_lambda=self.tequila_lambda,
                eps=self.eps,
                per_row_scale=self.per_row_scale,
                bias_mode=False,
                use_ste=self.use_ste,
                ste_in_deadzone=self.ste_in_deadzone,
            )
            a = (x * self.g[pi]) @ tv
            b = (a * self.l[pi]) @ tu.t()
            yp = b * self.h[pi]
            y = yp if y is None else (y + yp)
        return y


# ---------------------------------------------------------------------------
# 3. ParetoQ Multi-Bit Unified Quantizer (1 / 1.58 / 2 / 3 / 4-bit)
# ---------------------------------------------------------------------------

_PARETOQ_CANONICAL: dict[str | float | int, str] = {
    1: "1bit",
    "1": "1bit",
    "1bit": "1bit",
    1.58: "1.58bit",
    "1.58": "1.58bit",
    "1.58bit": "1.58bit",
    "ternary": "1.58bit",
    2: "2bit",
    "2": "2bit",
    "2bit": "2bit",
    3: "3bit",
    "3": "3bit",
    "3bit": "3bit",
    4: "4bit",
    "4": "4bit",
    "4bit": "4bit",
}

_PARETOQ_GAUSS_STEP: dict[str, float] = {
    "1bit": 0.797885,
    "1.58bit": 1.224000,
    "2bit": 0.995700,
    "3bit": 0.586000,
    "4bit": 0.335200,
}

_PARETOQ_LEVELS: dict[str, int] = {
    "1bit": 2,
    "1.58bit": 3,
    "2bit": 4,
    "3bit": 8,
    "4bit": 16,
}


def normalize_paretoq_mode(bits: int | float | str) -> str:
    if bits in _PARETOQ_CANONICAL:
        return _PARETOQ_CANONICAL[bits]
    if isinstance(bits, float) and abs(bits - 1.58) < 0.05:
        return "1.58bit"
    raise ValueError(f"Unsupported ParetoQ bits/mode {bits!r} (expected 1, 1.58, 2, 3, 4)")


def _paretoq_discretize(
    u: torch.Tensor,
    mode: str,
    asymmetric: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, float]:
    """Discretize normalized tensor `u` using strict `>` thresholds matching `ggml_step`.

    Returns `(q, ste_mask, m_dead_or_none, q_max)` (all masks/codes detached).
    """
    dtype = u.dtype
    use_asym = asymmetric and mode in ("2bit", "3bit", "4bit")
    with torch.no_grad():
        if mode == "1bit":
            q = 2.0 * (u > 0.0).to(dtype) - 1.0
            ste_mask = (u.abs() < (1.0 + 1e-6)).to(dtype)
            return q, ste_mask, None, 1.0
        if mode == "1.58bit":
            m_pos = (u > 0.5).to(dtype)
            m_neg = ((-u) > 0.5).to(dtype)
            q = m_pos - m_neg
            m_act = m_pos + m_neg
            m_dead = 1.0 - m_act
            return q, m_act, m_dead, 1.0

        n_levels = _PARETOQ_LEVELS[mode]
        if not use_asym:
            half = 0.5 * (n_levels - 1)
            half_i = n_levels // 2
            acc = torch.zeros_like(u)
            for t in range(-(half_i - 1), half_i):
                acc = acc + (u > float(t)).to(dtype)
            q = acc - half
            ste_mask = (u.abs() < (half + 0.5)).to(dtype)
            return q, ste_mask, None, half

        q_max = float(n_levels - 1)
        acc = torch.zeros_like(u)
        for k in range(n_levels - 1):
            acc = acc + (u > (float(k) + 0.5)).to(dtype)
        ste_mask = ((u > -0.5) & (u < (q_max + 0.5))).to(dtype)
        return acc, ste_mask, None, q_max


@torch.no_grad()
def paretoq_quantize_tensor(
    w: torch.Tensor,
    bits: int | float | str = 2,
    *,
    asymmetric: bool = False,
    als_iters: int = 2,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Host ParetoQ quantizer with Gaussian/AbsMean scale init + ALS polish.

    Matches `llama_paretoq_quantize_host` in `src/llama-tequila.h`.
    Returns `(w_hat, codes_int8, scales [d_out, 1], zero_points [d_out, 1], mse)`.
    """
    mode = normalize_paretoq_mode(bits)
    wf = w.detach().float()
    if wf.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor [d_out, d_in], got shape {tuple(wf.shape)}")
    d_out, d_in = wf.shape
    use_asym = asymmetric and mode in ("2bit", "3bit", "4bit")
    n_levels = _PARETOQ_LEVELS[mode]

    abs_mean = wf.abs().mean(dim=-1, keepdim=True)
    rms = wf.pow(2).mean(dim=-1, keepdim=True).sqrt()

    if not use_asym:
        if mode == "1bit":
            alpha = abs_mean.clamp_min(eps)
        elif mode == "1.58bit" and als_iters == 0:
            alpha = abs_mean.clamp_min(eps)
        else:
            alpha = (_PARETOQ_GAUSS_STEP[mode] * rms).clamp_min(eps)

        iters = 0 if mode == "1bit" else max(0, int(als_iters))
        for _ in range(iters):
            q, _, _, _ = _paretoq_discretize(wf / alpha, mode, False)
            num = (wf * q).sum(dim=-1, keepdim=True)
            den = (q * q).sum(dim=-1, keepdim=True)
            valid = (den > 1e-12) & (num > 0.0)
            alpha = torch.where(valid, (num / den.clamp_min(1e-12)).clamp_min(eps), alpha)

        q, _, _, _ = _paretoq_discretize(wf / alpha, mode, False)
        w_hat = alpha * q
        zp = torch.zeros_like(alpha)
        if mode == "1bit":
            codes = (q > 0.0).to(torch.int8)
        elif mode == "1.58bit":
            codes = (q + 1.0).round().to(torch.int8)
        else:
            half = 0.5 * (n_levels - 1)
            codes = (q + half).round().to(torch.int8)
    else:
        qmax = float(n_levels - 1)
        rmin = wf.amin(dim=-1, keepdim=True)
        rmax = wf.amax(dim=-1, keepdim=True)
        zp = rmin.clone()
        alpha = ((rmax - rmin) / qmax).clamp_min(eps)
        for _ in range(max(0, int(als_iters))):
            q, _, _, _ = _paretoq_discretize((wf - zp) / alpha, mode, True)
            sum_q = q.sum(dim=-1, keepdim=True)
            sum_qq = (q * q).sum(dim=-1, keepdim=True)
            sum_w = wf.sum(dim=-1, keepdim=True)
            sum_wq = (wf * q).sum(dim=-1, keepdim=True)
            n_d = float(d_in)
            det = n_d * sum_qq - sum_q * sum_q
            new_alpha = (n_d * sum_wq - sum_q * sum_w) / det.clamp_min(1e-12)
            new_zp = (sum_w - new_alpha * sum_q) / n_d
            valid = (det > 1e-12) & (new_alpha > eps)
            alpha = torch.where(valid, new_alpha, alpha)
            zp = torch.where(valid, new_zp, zp)

        q, _, _, _ = _paretoq_discretize((wf - zp) / alpha, mode, True)
        w_hat = zp + alpha * q
        codes = q.round().to(torch.int8)

    mse = float((w_hat - wf).pow(2).mean().item())
    return w_hat.to(w.dtype), codes, alpha, zp, mse


class ParetoQLinear(nn.Module):
    """ParetoQ Multi-Bit Unified QAT Linear Layer (1, 1.58 Tequila, 2, 3, 4-bit).

    Learnable per-row scale `alpha` (plus optional `zero_point` in asymmetric 2/3/4-bit modes)
    and smooth/LSQ STE gradient scaling, matching `llama_paretoq_linear` bit-for-bit.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bits: int | float | str = 2,
        bias: bool = False,
        *,
        asymmetric: bool = False,
        tequila_lambda: float = 1e-3,
        eps: float = 1e-6,
        use_ste: bool = True,
        ste_grad_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.mode = normalize_paretoq_mode(bits)
        self.asymmetric = bool(asymmetric) and self.mode in ("2bit", "3bit", "4bit")
        self.tequila_lambda = float(tequila_lambda)
        self.eps = float(eps)
        self.use_ste = bool(use_ste)
        self.ste_grad_scale = float(ste_grad_scale)

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.alpha = nn.Parameter(torch.ones(out_features, 1))
        if self.asymmetric:
            self.zero_point = nn.Parameter(torch.zeros(out_features, 1))
        else:
            self.register_parameter("zero_point", None)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1.0 / math.sqrt(max(1, self.in_features))
            nn.init.uniform_(self.bias, -bound, bound)
        self.init_scales_from_weight(als_iters=2)

    @torch.no_grad()
    def init_scales_from_weight(self, als_iters: int = 2) -> None:
        _, _, alpha, zp, _ = paretoq_quantize_tensor(
            self.weight, self.mode, asymmetric=self.asymmetric, als_iters=als_iters, eps=self.eps
        )
        self.alpha.copy_(alpha.to(self.alpha.dtype))
        if self.zero_point is not None:
            self.zero_point.copy_(zp.to(self.zero_point.dtype))

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        bits: int | float | str = 2,
        *,
        asymmetric: bool = False,
        tequila_lambda: float = 1e-3,
        eps: float = 1e-6,
        use_ste: bool = True,
        ste_grad_scale: float = 1.0,
        als_iters: int = 2,
    ) -> "ParetoQLinear":
        mod = cls(
            linear.in_features,
            linear.out_features,
            bits=bits,
            bias=(linear.bias is not None),
            asymmetric=asymmetric,
            tequila_lambda=tequila_lambda,
            eps=eps,
            use_ste=use_ste,
            ste_grad_scale=ste_grad_scale,
        )
        with torch.no_grad():
            mod.weight.copy_(linear.weight)
            if linear.bias is not None and mod.bias is not None:
                mod.bias.copy_(linear.bias)
        mod.init_scales_from_weight(als_iters=als_iters)
        return mod

    def quantize_weight(self) -> torch.Tensor:
        w = self.weight
        alpha_pos = self.alpha.clamp(min=self.eps, max=1e30)
        z = self.zero_point if self.asymmetric else None
        w_shifted = (w - z) if z is not None else w
        u = w_shifted / alpha_pos

        q, ste_mask, m_dead, q_max = _paretoq_discretize(u, self.mode, self.asymmetric)
        w_q = q * alpha_pos
        if z is not None:
            w_q = w_q + z

        if self.use_ste:
            g_scale = (
                self.ste_grad_scale
                if self.ste_grad_scale > 0.0
                else (1.0 / math.sqrt(max(1.0, float(self.in_features) * q_max)))
            )
            w_q = w_q + g_scale * (w - w.detach()) * ste_mask

        if self.mode == "1.58bit" and self.tequila_lambda != 0.0 and m_dead is not None:
            w_q = w_q + self.tequila_lambda * (w * m_dead)

        return w_q

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q = self.quantize_weight()
        return F.linear(x, w_q, self.bias)


# ---------------------------------------------------------------------------
# 4. Hybrid Per-Layer Precision Policy Solver (littlebit-biteme Model C)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HybridTier:
    tier_id: int
    name: str
    effective_bpw: float
    distortion_coeff: float


@dataclass(frozen=True)
class HybridLayerPlan:
    """Result of hybrid per-layer precision planning across LittleBit, BITCOS, TQ1_58, ParetoQ-2bit, and Q4_K."""

    tier_ids: list[int]
    tier_names: list[str]
    layer_bpw: list[float]
    layer_bytes: list[float]
    budget_bytes: float
    achieved_bytes: float
    budget_gb: float
    achieved_gb: float
    target_avg_bpw: float
    achieved_avg_bpw: float
    total_distortion: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier_ids": list(self.tier_ids),
            "tier_names": list(self.tier_names),
            "layer_bpw": list(self.layer_bpw),
            "layer_bytes": list(self.layer_bytes),
            "budget_bytes": self.budget_bytes,
            "achieved_bytes": self.achieved_bytes,
            "budget_gb": self.budget_gb,
            "achieved_gb": self.achieved_gb,
            "target_avg_bpw": self.target_avg_bpw,
            "achieved_avg_bpw": self.achieved_avg_bpw,
            "total_distortion": self.total_distortion,
        }

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def __contains__(self, key: str) -> bool:
        return hasattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


def default_hybrid_tiers(*, include_bitcos: bool = True, bitcos_bpw: float = 1.48) -> list[HybridTier]:
    """Default hybrid precision catalog including BITCOS (~1.48 bpw) alongside LittleBit, TQ1_58, ParetoQ-2bit, and Q4_K."""
    tiers = [
        HybridTier(0, "littlebit_1bit", 1.00, 0.3634),
        HybridTier(1, "tequila_1.58bit", 1.60, 0.1900),
        HybridTier(2, "paretoq_2bit", 2.00, 0.1188),
        HybridTier(3, "q4_k_nvfp4", 4.50, 0.0115),
    ]
    if include_bitcos:
        tiers.append(HybridTier(4, "bitcos_1.48bit", float(bitcos_bpw), 0.1900))
    return sorted(tiers, key=lambda t: t.effective_bpw)


def plan_hybrid_layers(
    sensitivities: Sequence[float] | torch.Tensor | np.ndarray,
    param_counts: Sequence[float] | torch.Tensor | np.ndarray,
    *,
    target_total_gb: float = 0.0,
    target_avg_bpw: float = 2.0,
    bytes_per_gb: float = 1e9,
    include_bitcos: bool = True,
    bitcos_bpw: float = 1.48,
    tiers: Sequence[HybridTier] | None = None,
    max_swap_passes: int = 200,
) -> HybridLayerPlan:
    """Solve hybrid per-layer precision assignment returning a typed `HybridLayerPlan` (with BITCOS first-class)."""
    eff_tiers = default_hybrid_tiers(include_bitcos=include_bitcos, bitcos_bpw=bitcos_bpw) if tiers is None else tiers
    res = solve_hybrid_layer_plan(
        sensitivities,
        param_counts,
        target_total_gb=target_total_gb,
        target_avg_bpw=target_avg_bpw,
        bytes_per_gb=bytes_per_gb,
        tiers=eff_tiers,
        max_swap_passes=max_swap_passes,
    )
    return HybridLayerPlan(**res)


def solve_hybrid_layer_plan(
    sensitivities: Sequence[float] | torch.Tensor | np.ndarray,
    param_counts: Sequence[float] | torch.Tensor | np.ndarray,
    *,
    target_total_gb: float = 0.0,
    target_avg_bpw: float = 2.0,
    bytes_per_gb: float = 1e9,
    tiers: Sequence[HybridTier] | None = None,
    max_swap_passes: int = 200,
) -> dict:
    """Solve optimal discrete layer precision assignment under an exact byte budget.

    Matches `llama_paretoq_hybrid_plan` in `src/llama-tequila.h` bit-for-bit.
    Minimizes `sum_i sensitivity[i] * distortion(tier[i])` subject to
    `sum_i param_counts[i] * bpw(tier[i]) / 8 <= budget_bytes`.
    """
    sens = [float(x) for x in (sensitivities.tolist() if hasattr(sensitivities, "tolist") else sensitivities)]
    params = [float(x) for x in (param_counts.tolist() if hasattr(param_counts, "tolist") else param_counts)]
    n = len(sens)
    if n == 0 or len(params) != n:
        raise ValueError("sensitivities and param_counts must be non-empty and equal length")
    if any(p <= 0.0 for p in params):
        raise ValueError("all param_counts must be > 0")

    tier_list = sorted(
        list(default_hybrid_tiers(include_bitcos=False) if tiers is None else tiers),
        key=lambda t: t.effective_bpw,
    )
    K = len(tier_list)
    total_params = sum(params)

    budget_bytes = (
        float(target_total_gb) * float(bytes_per_gb)
        if target_total_gb > 0.0
        else float(target_avg_bpw) * total_params / 8.0
    )

    def cost_of(i: int, k: int) -> float:
        return params[i] * tier_list[k].effective_bpw / 8.0

    def dist_of(i: int, k: int) -> float:
        return max(0.0, sens[i]) * tier_list[k].distortion_coeff

    min_bytes = sum(cost_of(i, 0) for i in range(n))
    max_bytes = sum(cost_of(i, K - 1) for i in range(n))
    tol = max(1e-6, budget_bytes * 1e-12)
    if budget_bytes + tol < min_bytes:
        raise ValueError(
            f"Infeasible byte budget {budget_bytes:.2f} < minimum possible {min_bytes:.2f}"
        )

    choice = [0] * n
    cur_bytes = min_bytes

    if budget_bytes + tol >= max_bytes:
        choice = [K - 1] * n
        cur_bytes = max_bytes
    else:
        def run_greedy_upgrades() -> None:
            nonlocal cur_bytes
            while True:
                best_slope = 0.0
                best_i = n
                best_k = K
                for i in range(n):
                    c = choice[i]
                    c_cost = cost_of(i, c)
                    c_dist = dist_of(i, c)
                    for k in range(c + 1, K):
                        dc = cost_of(i, k) - c_cost
                        if dc <= 0.0 or cur_bytes + dc > budget_bytes + tol:
                            continue
                        dd = c_dist - dist_of(i, k)
                        if dd <= 0.0:
                            continue
                        slope = dd / dc
                        better = (slope > best_slope + 1e-15) or (
                            abs(slope - best_slope) <= 1e-15
                            and best_i < n
                            and (
                                sens[i] > sens[best_i] + 1e-15
                                or (abs(sens[i] - sens[best_i]) <= 1e-15 and i < best_i)
                            )
                        )
                        if better:
                            best_slope = slope
                            best_i = i
                            best_k = k
                if best_i >= n:
                    break
                cur_bytes += cost_of(best_i, best_k) - cost_of(best_i, choice[best_i])
                choice[best_i] = best_k

        run_greedy_upgrades()

        for _ in range(int(max_swap_passes)):
            best_gain = 1e-12
            swap_a = n
            swap_ka = K
            swap_b = n
            swap_kb = K
            for a in range(n):
                if choice[a] == 0:
                    continue
                for ka in range(choice[a]):
                    dc_a = cost_of(a, ka) - cost_of(a, choice[a])
                    dd_a = dist_of(a, ka) - dist_of(a, choice[a])
                    for b in range(n):
                        if b == a or choice[b] + 1 >= K:
                            continue
                        for kb in range(choice[b] + 1, K):
                            dc_b = cost_of(b, kb) - cost_of(b, choice[b])
                            if cur_bytes + dc_a + dc_b > budget_bytes + tol:
                                continue
                            dd_b = dist_of(b, kb) - dist_of(b, choice[b])
                            gain = -(dd_a + dd_b)
                            if gain > best_gain:
                                best_gain = gain
                                swap_a, swap_ka, swap_b, swap_kb = a, ka, b, kb
            if swap_a >= n:
                break
            cur_bytes += (
                (cost_of(swap_a, swap_ka) - cost_of(swap_a, choice[swap_a]))
                + (cost_of(swap_b, swap_kb) - cost_of(swap_b, choice[swap_b]))
            )
            choice[swap_a] = swap_ka
            choice[swap_b] = swap_kb
            run_greedy_upgrades()

    tier_ids = [tier_list[c].tier_id for c in choice]
    tier_names = [tier_list[c].name for c in choice]
    layer_bpw = [tier_list[c].effective_bpw for c in choice]
    layer_bytes = [cost_of(i, choice[i]) for i in range(n)]
    achieved_bytes = sum(layer_bytes)
    total_distortion = sum(dist_of(i, choice[i]) for i in range(n))

    return {
        "tier_ids": tier_ids,
        "tier_names": tier_names,
        "layer_bpw": layer_bpw,
        "layer_bytes": layer_bytes,
        "budget_bytes": budget_bytes,
        "achieved_bytes": achieved_bytes,
        "budget_gb": budget_bytes / float(bytes_per_gb),
        "achieved_gb": achieved_bytes / float(bytes_per_gb),
        "target_avg_bpw": (budget_bytes * 8.0) / total_params,
        "achieved_avg_bpw": (achieved_bytes * 8.0) / total_params,
        "total_distortion": total_distortion,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)

    sh = sp.add_parser("solve-hybrid", help="Solve hybrid per-layer precision plan under exact byte budget")
    sh.add_argument("--sensitivities", required=True, help="JSON list of per-layer sensitivity scores")
    sh.add_argument("--params", required=True, help="JSON list of per-layer parameter counts")
    sh.add_argument("--target-gb", type=float, default=0.0, help="Target total model size in GB (overrides --target-bpw)")
    sh.add_argument("--target-bpw", type=float, default=2.0, help="Target average BPW when --target-gb <= 0")
    sh.add_argument("--out", required=True, help="Output JSON plan path")

    a = ap.parse_args(argv)
    if a.cmd == "solve-hybrid":
        sens = json.loads(Path(a.sensitivities).read_text())
        params = json.loads(Path(a.params).read_text())
        plan = solve_hybrid_layer_plan(sens, params, target_total_gb=a.target_gb, target_avg_bpw=a.target_bpw)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(plan, indent=2))
        print(
            f"wrote hybrid plan ({len(plan['tier_names'])} layers, "
            f"{plan['achieved_gb']:.3f}/{plan['budget_gb']:.3f} GB, "
            f"avg_bpw={plan['achieved_avg_bpw']:.4f}) -> {a.out}"
        )


if __name__ == "__main__":
    main()
