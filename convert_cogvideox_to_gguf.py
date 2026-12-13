#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert a CogVideoX diffusers checkpoint (transformer + causal 3-D VAE) to GGUF.

Written against THUDM/CogVideoX-2b, revision
1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01, and diffusers 0.40's
`CogVideoXTransformer3DModel` / `AutoencoderKLCogVideoX`.

Two things this script exists to get right, because getting them wrong is
silent:

1. **Every source tensor is accounted for.** Each key is either mapped into
   the output or classified into a *named* drop bucket. An unrecognised key
   is a hard error. The transformer is 736 tensors and all 736 are emitted;
   the earlier `cogvideo.*` scaffold slotted only 400 of them and invented
   two (`blocks.N.adaln.scale` / `.shift`) that exist in no CogVideoX
   checkpoint, so the timestep was computed and discarded.

2. **The modulation is COMPUTED, not stored.** CogVideoX derives six
   (shift, scale, gate) vectors per block from the time embedding through
   `norm{1,2}.linear` -- a [6*dim, time_embed_dim] matrix. That matrix is
   emitted as `cogvideo.blocks.N.norm{1,2}.linear.weight`; there is no
   per-block stored scale/shift to look for.

Scaling factor: read from the VAE's own config.json and written as a KV, so
one enum can cover 2b (1.15258426) and 5B (0.7) without a hardcoded constant
that is wrong for whichever one you did not test.

Usage:
    python convert_cogvideox_to_gguf.py \
        --model /path/to/models/cogvideox-2b \
        --outdir /path/to/models/cogvideox-2b/gguf
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

if "NO_LOCAL_GGUF" not in os.environ:
    sys.path.insert(1, str(Path(__file__).parent / "gguf-py"))
import gguf
from gguf.constants import GGMLQuantizationType

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def human_bytes(n: int) -> str:
    x = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if x < 1024.0 or unit == "GiB":
            return f"{x:.1f} {unit}"
        x /= 1024.0
    return f"{x:.1f} GiB"


def die(tag: str, msg: str) -> "NoReturn":  # noqa: F821
    raise SystemExit(f"[{tag}] FATAL: {msg}")


def load_json(path: Path, tag: str) -> dict:
    if not path.is_file():
        die(tag, f"missing config: {path}")
    with path.open() as f:
        return json.load(f)


def cfg_need(cfg: dict, key: str, path: Path, tag: str):
    if key not in cfg:
        die(tag, f"{path} has no '{key}'")
    return cfg[key]


# ---------------------------------------------------------------------------
# Transformer tensor mapping
#
# Rules are (regex, replacement) applied in order to the HF key. The first
# match wins. `\1` etc. carry the block index through.
# ---------------------------------------------------------------------------

TRANSFORMER_RULES: list[tuple[re.Pattern, str]] = [
    # --- patch embedding -------------------------------------------------
    # proj is a Conv2d(16 -> 1920, k=2, s=2); over a 2x2 patch that is exactly
    # a linear on the flattened (c, kh, kw) patch vector, so it is reshaped to
    # a [1920, 64] matrix at pack time (see reshape_for_gguf).
    (re.compile(r"^patch_embed\.proj\.(weight|bias)$"), r"cogvideo.patch_embed.proj.\1"),
    (re.compile(r"^patch_embed\.text_proj\.(weight|bias)$"), r"cogvideo.patch_embed.text_proj.\1"),
    # --- timestep MLP (Timesteps sin-cos -> linear_1 -> silu -> linear_2) --
    (re.compile(r"^time_embedding\.linear_(1|2)\.(weight|bias)$"), r"cogvideo.time_embed.linear_\1.\2"),
    # --- per-block: CogVideoXLayerNormZero x2 ----------------------------
    # norm{1,2}.norm  = the plain LayerNorm (elementwise affine)
    # norm{1,2}.linear = the [6*dim, time_embed_dim] modulation projection.
    #   THIS is CogVideoX's modulation. It is a matrix applied to silu(temb),
    #   not a stored scale/shift.
    (re.compile(r"^transformer_blocks\.(\d+)\.norm(1|2)\.norm\.(weight|bias)$"),
     r"cogvideo.blocks.\1.norm\2.norm.\3"),
    (re.compile(r"^transformer_blocks\.(\d+)\.norm(1|2)\.linear\.(weight|bias)$"),
     r"cogvideo.blocks.\1.norm\2.linear.\3"),
    # --- per-block: joint attention over [text; video] -------------------
    (re.compile(r"^transformer_blocks\.(\d+)\.attn1\.to_q\.(weight|bias)$"),
     r"cogvideo.blocks.\1.attn.q_proj.\2"),
    (re.compile(r"^transformer_blocks\.(\d+)\.attn1\.to_k\.(weight|bias)$"),
     r"cogvideo.blocks.\1.attn.k_proj.\2"),
    (re.compile(r"^transformer_blocks\.(\d+)\.attn1\.to_v\.(weight|bias)$"),
     r"cogvideo.blocks.\1.attn.v_proj.\2"),
    (re.compile(r"^transformer_blocks\.(\d+)\.attn1\.to_out\.0\.(weight|bias)$"),
     r"cogvideo.blocks.\1.attn.out_proj.\2"),
    # per-head QK LayerNorm, eps 1e-6, over head_dim (64)
    (re.compile(r"^transformer_blocks\.(\d+)\.attn1\.norm_(q|k)\.(weight|bias)$"),
     r"cogvideo.blocks.\1.attn.norm_\2.\3"),
    # --- per-block: feed-forward (gelu-approximate, NOT geglu) ------------
    (re.compile(r"^transformer_blocks\.(\d+)\.ff\.net\.0\.proj\.(weight|bias)$"),
     r"cogvideo.blocks.\1.ff.linear_1.\2"),
    (re.compile(r"^transformer_blocks\.(\d+)\.ff\.net\.2\.(weight|bias)$"),
     r"cogvideo.blocks.\1.ff.linear_2.\2"),
    # --- output head ------------------------------------------------------
    (re.compile(r"^norm_final\.(weight|bias)$"), r"cogvideo.final_norm.\1"),
    # AdaLayerNorm(chunk_dim=1): linear -> (shift, scale) in THAT order.
    (re.compile(r"^norm_out\.linear\.(weight|bias)$"), r"cogvideo.norm_out.linear.\1"),
    (re.compile(r"^norm_out\.norm\.(weight|bias)$"), r"cogvideo.norm_out.norm.\1"),
    (re.compile(r"^proj_out\.(weight|bias)$"), r"cogvideo.unpatch.\1"),
    # --- CogVideoX-1.5 I2V only; absent from 2b ---------------------------
    (re.compile(r"^ofs_embedding\.linear_(1|2)\.(weight|bias)$"), r"cogvideo.ofs_embed.linear_\1.\2"),
]

# Tensors that must exist or the DiT cannot run. Checked after mapping.
REQUIRED_TRANSFORMER = (
    "cogvideo.patch_embed.proj.weight",
    "cogvideo.patch_embed.text_proj.weight",
    "cogvideo.time_embed.linear_1.weight",
    "cogvideo.time_embed.linear_2.weight",
    "cogvideo.blocks.0.norm1.linear.weight",
    "cogvideo.blocks.0.norm2.linear.weight",
    "cogvideo.blocks.0.attn.norm_q.weight",
    "cogvideo.blocks.0.attn.q_proj.bias",
    "cogvideo.final_norm.weight",
    "cogvideo.norm_out.linear.weight",
    "cogvideo.unpatch.weight",
)

# ---------------------------------------------------------------------------
# VAE tensor mapping
# ---------------------------------------------------------------------------

# The decode path. Names are passed through under a `cogvideo.vae.` prefix so
# the loader can tell them apart from a DiT tensor in a merged file.
VAE_KEEP_PREFIX = "decoder."
# Dropped on purpose, with a reason. CogVideoX's encoder is a causal 3-D
# encoder; nothing in the text-to-video path touches it, and shipping it would
# double the file for weights the decoder loader would then have to exempt from
# its used == total check.
VAE_DROP_PREFIXES = ("encoder.",)

REQUIRED_VAE = (
    "cogvideo.vae.decoder.conv_in.conv.weight",
    "cogvideo.vae.decoder.mid_block.resnets.0.norm1.conv_y.conv.weight",
    "cogvideo.vae.decoder.up_blocks.0.resnets.0.conv1.conv.weight",
    "cogvideo.vae.decoder.up_blocks.0.upsamplers.0.conv.weight",
    "cogvideo.vae.decoder.norm_out.conv_y.conv.weight",
    "cogvideo.vae.decoder.conv_out.conv.weight",
)

# ---------------------------------------------------------------------------
# dtype policy
# ---------------------------------------------------------------------------

# The transformer ships F16. Big 2-D projections are copied through as F16
# (bit-exact, no downcast); everything small and precision-sensitive -- every
# norm, every bias, and the modulation projections whose output is a (1+scale)
# multiplier applied to a whole token -- is widened to F32. The VAE ships F32
# and stays F32: it is 860 MB and it is the stage where a half-ulp becomes a
# visible band in the output frame.

TRANSFORMER_F32_PATTERNS = (
    re.compile(r"\.bias$"),
    re.compile(r"\.norm\.(weight|bias)$"),
    re.compile(r"\.norm_[qk]\.(weight|bias)$"),
    re.compile(r"^cogvideo\.final_norm\."),
    re.compile(r"^cogvideo\.time_embed\."),
    re.compile(r"\.norm[12]\.linear\.weight$"),
    re.compile(r"^cogvideo\.norm_out\.linear\.weight$"),
)


def transformer_out_dtype(name: str, src: str, tag: str) -> str:
    if src not in ("F16", "F32", "BF16"):
        die(tag, f"{name}: unexpected source dtype {src}")
    if any(p.search(name) for p in TRANSFORMER_F32_PATTERNS):
        return "F32"
    return "F16"


def reshape_for_gguf(name: str, t: torch.Tensor) -> torch.Tensor:
    """Normalise a tensor's shape to what the ggml graph wants.

    TWO families need it.

    1. patch_embed.proj, a Conv2d weight [1920, 16, 2, 2] that the DiT applies
       as a linear over the flattened (c, kh, kw) patch vector. PyTorch's
       contiguous layout already has kw varying fastest, so a plain reshape is
       the whole conversion.

    2. EVERY VAE Conv3d weight. THIS IS NOT COSMETIC AND IT WAS A HARD BLOCKER.
       A torch Conv3d weight is 5-D (OC, IC, KD, KH, KW). GGUF caps a tensor at
       GGML_MAX_DIMS = 4 and `gguf_init_from_file` REFUSES the whole file on the
       first 5-D tensor:

           tensor 'cogvideo.vae.decoder.conv_in.conv.weight' has invalid number
           of dimensions: 5 > 4

       Round 1 verified the emitted VAE against the source safetensors and
       reported it bit-exact, which it was -- but nothing had ever opened it
       with a ggml consumer, and no ggml consumer can. The fix is to merge OC
       and IC, which costs nothing because it is a pure reinterpretation of a
       contiguous buffer:

           torch (OC, IC, KD, KH, KW)  ->  numpy (OC*IC, KD, KH, KW)
                                       ->  ggml  ne [KW, KH, KD, IC*OC]

       That is exactly `ggml_conv_3d`'s documented kernel layout ("a: [OC*IC,
       KD, KH, KW]"), with `ic` the fast index inside the merged axis -- the
       same convention `vae_causal_conv3d` in llama-vae.cpp already
       consumes for the Wan VAE. The C++ side therefore needs no reshape at
       all, and there is no second place for the two conventions to drift.

       Conv2d weights (the upsamplers) are already 4-D and are passed through:
       torch (OC, IC, KH, KW) is ggml ne [KW, KH, IC, OC], which is
       `ggml_conv_2d`'s layout unchanged.
    """
    if name == "cogvideo.patch_embed.proj.weight":
        if t.ndim != 4:
            raise SystemExit(f"patch_embed.proj.weight has ndim {t.ndim}, expected 4")
        return t.reshape(t.shape[0], -1).contiguous()
    if t.ndim == 5:
        if not name.startswith("cogvideo.vae."):
            raise SystemExit(f"{name}: 5-D tensor outside the VAE -- refusing to guess a layout")
        oc, ic = t.shape[0], t.shape[1]
        return t.reshape(oc * ic, *t.shape[2:]).contiguous()
    if t.ndim > 5:
        raise SystemExit(f"{name}: ndim {t.ndim} has no GGUF layout")
    return t


def pack(t: torch.Tensor, out_dtype: str) -> np.ndarray:
    t = t.contiguous()
    if out_dtype == "F32":
        return np.ascontiguousarray(t.to(torch.float32).numpy())
    if out_dtype == "F16":
        return np.ascontiguousarray(t.to(torch.float16).numpy())
    raise SystemExit(f"unhandled out dtype {out_dtype}")


def np_dtype_for(out_dtype: str):
    return np.dtype(np.float32) if out_dtype == "F32" else np.dtype(np.float16)


# ---------------------------------------------------------------------------
# KV construction
# ---------------------------------------------------------------------------


def transformer_kv(cfg: dict, sched: dict, vae_cfg: dict, path: Path) -> dict:
    tag = "transformer"
    n_heads = cfg_need(cfg, "num_attention_heads", path, tag)
    head_dim = cfg_need(cfg, "attention_head_dim", path, tag)
    hidden = n_heads * head_dim

    if cfg.get("use_rotary_positional_embeddings", False):
        # 5B uses RoPE and no absolute position embedding; 2b is the reverse.
        # Both are expressible, but the DiT must be told which, and the value
        # must never be assumed from the parameter count.
        pass

    kv = {
        "video.type": "cogvideo15" if cfg.get("patch_size_t") else "cogvideo",
        "cogvideo.hidden_dim": hidden,
        "cogvideo.num_layers": cfg_need(cfg, "num_layers", path, tag),
        "cogvideo.num_heads": n_heads,
        "cogvideo.head_dim": head_dim,
        "cogvideo.patch_size": cfg_need(cfg, "patch_size", path, tag),
        "cogvideo.patch_size_t": int(cfg.get("patch_size_t") or 0),
        "cogvideo.in_channels": cfg_need(cfg, "in_channels", path, tag),
        "cogvideo.out_channels": cfg.get("out_channels") or cfg_need(cfg, "in_channels", path, tag),
        "cogvideo.text_embed_dim": cfg_need(cfg, "text_embed_dim", path, tag),
        "cogvideo.time_embed_dim": cfg_need(cfg, "time_embed_dim", path, tag),
        "cogvideo.max_text_seq_length": cfg_need(cfg, "max_text_seq_length", path, tag),
        "cogvideo.num_frames": cfg_need(cfg, "sample_frames", path, tag),
        "cogvideo.sample_height": cfg_need(cfg, "sample_height", path, tag),
        "cogvideo.sample_width": cfg_need(cfg, "sample_width", path, tag),
        "cogvideo.temporal_compression_ratio": cfg_need(cfg, "temporal_compression_ratio", path, tag),
        "cogvideo.spatial_interpolation_scale": float(cfg_need(cfg, "spatial_interpolation_scale", path, tag)),
        "cogvideo.temporal_interpolation_scale": float(cfg_need(cfg, "temporal_interpolation_scale", path, tag)),
        "cogvideo.norm_eps": float(cfg_need(cfg, "norm_eps", path, tag)),
        "cogvideo.flip_sin_to_cos": int(bool(cfg_need(cfg, "flip_sin_to_cos", path, tag))),
        "cogvideo.freq_shift": float(cfg_need(cfg, "freq_shift", path, tag)),
        "cogvideo.attention_bias": int(bool(cfg_need(cfg, "attention_bias", path, tag))),
        "cogvideo.use_rope": int(bool(cfg.get("use_rotary_positional_embeddings", False))),
        "cogvideo.activation_fn": str(cfg_need(cfg, "activation_fn", path, tag)),
        "cogvideo.timestep_activation_fn": str(cfg_need(cfg, "timestep_activation_fn", path, tag)),
        # --- scheduler: CogVideoXDDIMScheduler --------------------------------
        # Recorded rather than hardcoded. `snr_shift_scale` and
        # `rescale_betas_zero_snr` together drive alphas_cumprod[T] to exactly
        # 0, which makes sigma = sqrt((1-a)/a) infinite at the first step --
        # this schedule cannot be run in sigma space. `scale_model_input` is
        # the identity, so c_in is 1 and must NOT be the 1/sqrt(sigma^2+1)
        # used by the flow-matching families.
        "cogvideo.scheduler.num_train_timesteps": int(sched.get("num_train_timesteps", 1000)),
        "cogvideo.scheduler.beta_start": float(sched.get("beta_start", 0.00085)),
        "cogvideo.scheduler.beta_end": float(sched.get("beta_end", 0.012)),
        "cogvideo.scheduler.beta_schedule": str(sched.get("beta_schedule", "scaled_linear")),
        "cogvideo.scheduler.snr_shift_scale": float(sched.get("snr_shift_scale", 3.0)),
        "cogvideo.scheduler.rescale_betas_zero_snr": int(bool(sched.get("rescale_betas_zero_snr", False))),
        "cogvideo.scheduler.set_alpha_to_one": int(bool(sched.get("set_alpha_to_one", True))),
        "cogvideo.scheduler.timestep_spacing": str(sched.get("timestep_spacing", "trailing")),
        "cogvideo.scheduler.steps_offset": int(sched.get("steps_offset", 0)),
        "cogvideo.scheduler.prediction_type": str(sched.get("prediction_type", "v_prediction")),
        "cogvideo.scheduler.c_in": float(1.0),
        # --- the one constant the scaffold got wrong --------------------------
        "cogvideo.vae.scaling_factor": float(vae_cfg["scaling_factor"]),
        "cogvideo.vae.latent_channels": int(vae_cfg["latent_channels"]),
        "cogvideo.vae.temporal_compression_ratio": int(vae_cfg["temporal_compression_ratio"]),
    }
    return kv


def vae_kv(cfg: dict, path: Path) -> dict:
    tag = "vae"
    return {
        "cogvideo.vae.kind": "cogvideox-causal3d",
        "cogvideo.vae.scaling_factor": float(cfg_need(cfg, "scaling_factor", path, tag)),
        "cogvideo.vae.latent_channels": int(cfg_need(cfg, "latent_channels", path, tag)),
        "cogvideo.vae.out_channels": int(cfg_need(cfg, "out_channels", path, tag)),
        "cogvideo.vae.block_out_channels": [int(x) for x in cfg_need(cfg, "block_out_channels", path, tag)],
        "cogvideo.vae.layers_per_block": int(cfg_need(cfg, "layers_per_block", path, tag)),
        "cogvideo.vae.norm_num_groups": int(cfg_need(cfg, "norm_num_groups", path, tag)),
        "cogvideo.vae.norm_eps": float(cfg_need(cfg, "norm_eps", path, tag)),
        "cogvideo.vae.temporal_compression_ratio": int(cfg_need(cfg, "temporal_compression_ratio", path, tag)),
        "cogvideo.vae.spatial_compression_ratio": 8,
        "cogvideo.vae.use_post_quant_conv": int(bool(cfg.get("use_post_quant_conv", False))),
        "cogvideo.vae.invert_scale_latents": int(bool(cfg.get("invert_scale_latents", False))),
        # diffusers' AutoencoderKLCogVideoX default; the decode is run in
        # chunks of this many latent frames with a carried conv cache, and the
        # chunked result is NOT equal to a single-shot decode (measured
        # max|diff| 5.6e-02 at 6 latent frames) because the temporal upsampler
        # treats the first frame of each chunk specially. Reproducing the
        # reference means reproducing the chunking.
        "cogvideo.vae.num_latent_frames_batch_size": 2,
    }


def write_kv(writer: "gguf.GGUFWriter", kv: dict, tag: str) -> None:
    if not kv:
        die(tag, "empty KV set -- the loader would refuse this file")
    for k, v in kv.items():
        if isinstance(v, list):
            writer.add_array(k, v)
        elif isinstance(v, str):
            writer.add_string(k, v)
        elif isinstance(v, bool):
            writer.add_uint32(k, int(v))
        elif isinstance(v, float):
            writer.add_float32(k, v)
        elif isinstance(v, int):
            writer.add_uint32(k, v)
        else:
            die(tag, f"KV {k}: unhandled python type {type(v)}")


# ---------------------------------------------------------------------------
# the two converters
# ---------------------------------------------------------------------------


def shard_paths(d: Path, tag: str) -> list[Path]:
    fs = sorted(d.glob("*.safetensors"))
    if not fs:
        die(tag, f"no *.safetensors under {d}")
    return fs


def scan(files: list[Path]) -> list[tuple[Path, str, list[int], str]]:
    out = []
    for f in files:
        with safe_open(str(f), framework="pt") as s:
            for k in s.keys():
                sl = s.get_slice(k)
                out.append((f, k, list(sl.get_shape()), sl.get_dtype()))
    out.sort(key=lambda r: r[1])
    return out


def map_transformer_name(key: str) -> str | None:
    for pat, rep in TRANSFORMER_RULES:
        if pat.match(key):
            return pat.sub(rep, key)
    return None


def convert_transformer(model: Path, out_path: Path) -> None:
    tag = "transformer"
    sub = model / "transformer"
    cfg = load_json(sub / "config.json", tag)
    sched = load_json(model / "scheduler" / "scheduler_config.json", tag)
    vae_cfg = load_json(model / "vae" / "config.json", tag)

    entries = scan(shard_paths(sub, tag))
    print(f"[{tag}] {len(entries)} source tensors")

    mapped: list[tuple[Path, str, str, list[int], str]] = []  # file, src, dst, shape, srcdtype
    unknown: list[str] = []
    seen_dst: set[str] = set()
    for f, k, sh, dt in entries:
        dst = map_transformer_name(k)
        if dst is None:
            unknown.append(k)
            continue
        if dst in seen_dst:
            die(tag, f"two source tensors map to {dst} (second was {k})")
        seen_dst.add(dst)
        mapped.append((f, k, dst, sh, dt))

    if unknown:
        die(tag, "unmapped source tensors -- refusing to emit a partial model:\n  "
                 + "\n  ".join(unknown[:40])
                 + (f"\n  ... and {len(unknown) - 40} more" if len(unknown) > 40 else ""))

    missing = [n for n in REQUIRED_TRANSFORMER if n not in seen_dst]
    if missing:
        die(tag, "required tensors absent after mapping: " + ", ".join(missing))

    n_layers = int(cfg["num_layers"])
    for i in range(n_layers):
        need = f"cogvideo.blocks.{i}.norm1.linear.weight"
        if need not in seen_dst:
            die(tag, f"block {i} has no modulation projection ({need}); "
                     "CogVideoX computes shift/scale/gate from the time embedding "
                     "and cannot denoise without it")

    print(f"[{tag}] mapped {len(mapped)}/{len(entries)} (used == total: "
          f"{len(mapped) == len(entries)})")

    kv = transformer_kv(cfg, sched, vae_cfg, sub / "config.json")
    _stream_write(out_path, "cogvideo", kv, mapped, tag,
                  dtype_fn=lambda dst, src: transformer_out_dtype(dst, src, tag))


def convert_vae(model: Path, out_path: Path) -> None:
    tag = "vae"
    sub = model / "vae"
    cfg = load_json(sub / "config.json", tag)
    entries = scan(shard_paths(sub, tag))
    print(f"[{tag}] {len(entries)} source tensors")

    mapped: list[tuple[Path, str, str, list[int], str]] = []
    dropped_bytes = 0
    n_dropped = 0
    unknown: list[str] = []
    for f, k, sh, dt in entries:
        if k.startswith(VAE_KEEP_PREFIX):
            mapped.append((f, k, "cogvideo.vae." + k, sh, dt))
        elif any(k.startswith(p) for p in VAE_DROP_PREFIXES):
            n_dropped += 1
            dropped_bytes += int(np.prod(sh)) * 4
        elif k in ("quant_conv.weight", "quant_conv.bias",
                   "post_quant_conv.weight", "post_quant_conv.bias"):
            # config says use_quant_conv/use_post_quant_conv are false; if a
            # checkpoint ever ships them, do not silently ignore them.
            die(tag, f"{k} present but the config disables quant convs -- refusing")
        else:
            unknown.append(k)

    if unknown:
        die(tag, "unclassified VAE tensors:\n  " + "\n  ".join(unknown[:40]))

    missing = [n for n in REQUIRED_VAE if n not in {d for _, _, d, _, _ in mapped}]
    if missing:
        die(tag, "required decoder tensors absent: " + ", ".join(missing))

    print(f"[{tag}] kept {len(mapped)} decoder tensors; "
          f"dropped {n_dropped} encoder tensors ({human_bytes(dropped_bytes)}) -- "
          f"the text-to-video path has no encoder step")
    print(f"[{tag}] accounted {len(mapped) + n_dropped}/{len(entries)} (all: "
          f"{len(mapped) + n_dropped == len(entries)})")

    _stream_write(out_path, "cogvideo-vae", vae_kv(cfg, sub / "config.json"),
                  mapped, tag, dtype_fn=lambda dst, src: "F32")


def _stream_write(out_path: Path, arch: str, kv: dict,
                  mapped: list[tuple[Path, str, str, list[int], str]],
                  tag: str, dtype_fn) -> None:
    """Two-pass streaming write: register every tensor's metadata first, then
    stream the data one tensor at a time. Peak RAM is one tensor. Output goes
    to a `.partial` (deliberately not `.gguf`, so a crash cannot leave
    something the C++ component scan would pick up) and is renamed only on
    success."""
    tmp = out_path.with_name(out_path.name + ".partial")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(tmp), arch, use_temp_file=False)
    total = 0
    try:
        write_kv(writer, kv, tag)
        plan = []
        for f, src, dst, sh, dt in mapped:
            od = dtype_fn(dst, dt)
            shape = list(sh)
            if dst == "cogvideo.patch_embed.proj.weight":
                shape = [shape[0], int(np.prod(shape[1:]))]
            elif len(shape) == 5:
                # Must agree with reshape_for_gguf's 5-D branch exactly: the
                # metadata pass and the data pass are two passes over the same
                # plan, and a shape registered here that the data pass does not
                # produce writes a file whose header lies about its contents.
                shape = [shape[0] * shape[1]] + shape[2:]
            writer.add_tensor_info(dst, shape, np_dtype_for(od),
                                   int(np.prod(shape)) * (4 if od == "F32" else 2),
                                   GGMLQuantizationType.F32 if od == "F32"
                                   else GGMLQuantizationType.F16)
            plan.append((f, src, dst, od))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()

        handles: dict[Path, object] = {}
        for f, src, dst, od in plan:
            if f not in handles:
                handles[f] = safe_open(str(f), framework="pt")
            t = handles[f].get_tensor(src)
            t = reshape_for_gguf(dst, t)
            data = pack(t, od)
            total += data.nbytes
            writer.write_tensor_data(data)
            del t, data
        writer.close()
        tmp.replace(out_path)
    except BaseException:
        try:
            writer.close()
        except Exception:
            pass
        tmp.unlink(missing_ok=True)
        raise
    print(f"[{tag}] wrote {out_path} -- {len(mapped)} tensors, "
          f"{human_bytes(total)} tensor data, {human_bytes(out_path.stat().st_size)} on disk")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True,
                    help="diffusers checkpoint root (contains transformer/, vae/, scheduler/)")
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--name", default=None, help="output basename (default: model dir name)")
    ap.add_argument("--skip-vae", action="store_true")
    ap.add_argument("--skip-transformer", action="store_true")
    a = ap.parse_args()

    if not a.model.is_dir():
        raise SystemExit(f"--model {a.model} is not a directory")
    base = a.name or a.model.name
    a.outdir.mkdir(parents=True, exist_ok=True)

    if not a.skip_transformer:
        convert_transformer(a.model, a.outdir / f"{base}-dit.gguf")
    if not a.skip_vae:
        convert_vae(a.model, a.outdir / f"{base}-vae-f32.gguf")


if __name__ == "__main__":
    main()
