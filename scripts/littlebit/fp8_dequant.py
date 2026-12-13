"""OCP FP8 (E4M3 / E5M2) block-scale dequantizer and quantizer for direct HF FP8 teacher streaming.

Ported from glm-5.3-flash-little-bit/scripts/fp8_dequant.py. Allows LittleBit Stage 1 and Stage 2
pipelines to stream native FP8 HuggingFace shards (e.g. DeepSeek / GLM-5.3 `[128, 128]` block-scale
checkpoints) straight to GPU without materializing a ~600 GB BF16 copy on disk.
"""
from __future__ import annotations

import torch

_FP8_DTYPES = {torch.float8_e4m3fn, torch.float8_e5m2}


def _repeat_blocks(scale: torch.Tensor, out_shape: tuple[int, int], block: tuple[int, int]) -> torch.Tensor:
    """Expand a [ceil(do/b0), ceil(di/b1)] block scale to [do, di]."""
    do, di = out_shape
    b0, b1 = block
    if scale.shape[0] != (do + b0 - 1) // b0 or scale.shape[1] != (di + b1 - 1) // b1:
        raise ValueError(f"scale shape {tuple(scale.shape)} does not cover {out_shape} in blocks of {block}")
    return scale.repeat_interleave(b0, dim=0)[:do].repeat_interleave(b1, dim=1)[:, :di]


def dequant_fp8(w: torch.Tensor, scale_inv: torch.Tensor | None, block: tuple[int, int] = (128, 128)) -> torch.Tensor:
    """Dequantize an FP8 (or float) 2D weight tensor with optional `[128, 128]` block `scale_inv` to float32."""
    wf = w.to(torch.float32)
    if scale_inv is None:
        return wf
    sc = scale_inv.to(wf.device, torch.float32)
    if sc.shape == wf.shape:
        return wf * sc
    if sc.dim() != 2:
        return wf * sc.reshape(-1, 1) if sc.dim() == 1 else wf * sc
    return wf * _repeat_blocks(sc, (wf.shape[0], wf.shape[1]), block)


def dequant_from_state(state: dict, base: str, block: tuple[int, int] = (128, 128)) -> torch.Tensor | None:
    """Read `<base>` + optional `<base>_scale_inv` from a state dict and return float32, or None if absent."""
    if base not in state:
        return None
    return dequant_fp8(state[base], state.get(base + "_scale_inv"), block=block)


def quantize_fp8(w: torch.Tensor, block: tuple[int, int] = (128, 128)) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a float weight [do, di] to e4m3fn with per-block `scale_inv` (inverse of `dequant_fp8`)."""
    wf = w.float()
    do, di = wf.shape
    b0, b1 = block
    nb0, nb1 = (do + b0 - 1) // b0, (di + b1 - 1) // b1
    p0, p1 = nb0 * b0 - do, nb1 * b1 - di
    wp = torch.nn.functional.pad(wf, (0, p1, 0, p0)) if (p0 or p1) else wf
    blocks = wp.reshape(nb0, b0, nb1, b1)
    amax = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-12)
    scale_inv = (amax / 448.0).to(torch.float32)
    sc_full = _repeat_blocks(scale_inv, (do, di), block)
    w_fp8 = (wf / sc_full).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return w_fp8, scale_inv
