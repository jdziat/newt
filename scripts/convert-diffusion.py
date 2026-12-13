#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert diffusion model weights from SafeTensors/PyTorch to GGUF format.

Supports:
- Stable Diffusion 1.5 (VAE, U-Net, CLIP text encoder)
- Stable Diffusion XL (VAE, U-Net, CLIP-L + OpenCLIP-G text encoders)
- FLUX (VAE, DiT, T5 + CLIP text encoders)
- SD3 (VAE, MMDiT, CLIP + T5 text encoders)
- PixArt-Sigma (DiT with AdaLN-Single, T5-XXL text encoder)

Usage examples:
    # Convert SD1.5 VAE
    python convert-diffusion.py --model-type vae --arch sd15 \\
        --input sd-v1-5-pruned.safetensors --output sd15-vae.gguf

    # Convert SD1.5 U-Net with Q8_0 quantization
    python convert-diffusion.py --model-type unet --arch sd15 \\
        --input sd-v1-5-pruned.safetensors --output sd15-unet-q8_0.gguf \\
        --outtype q8_0

    # Convert SDXL VAE
    python convert-diffusion.py --model-type vae --arch sdxl \\
        --input sdxl_vae.safetensors --output sdxl-vae.gguf

    # Convert FLUX DiT
    python convert-diffusion.py --model-type dit --arch flux \\
        --input flux1-dev.safetensors --output flux-dit.gguf --outtype f16

    # Convert CLIP text encoder
    python convert-diffusion.py --model-type text_encoder --arch sd15 \\
        --input sd-v1-5-pruned.safetensors --output sd15-clip.gguf

    # Convert full model (all components)
    python convert-diffusion.py --model-type full --arch sd15 \\
        --input sd-v1-5-pruned.safetensors --output-dir ./output/

Author: Llama Project
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import struct
import sys
from enum import Enum, auto
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np

# Add gguf-py to path
if 'NO_LOCAL_GGUF' not in os.environ:
    sys.path.insert(1, str(Path(__file__).parent.parent / 'gguf-py'))

import gguf
from gguf import GGUFWriter, GGMLQuantizationType, Keys

logger = logging.getLogger("convert-diffusion")


class ModelArch(Enum):
    """Supported diffusion model architectures."""
    SD15 = auto()   # Stable Diffusion 1.5
    SDXL = auto()   # Stable Diffusion XL
    FLUX = auto()   # FLUX.1
    FLUX2 = auto()  # FLUX.2 (Klein: 32-ch VAE with BatchNorm, Qwen3 text encoder)
    SD3 = auto()    # Stable Diffusion 3
    WAN = auto()    # Wan 2.1/2.2 (video DiT)
    WAN_MOE = auto()  # Wan 2.2 MoE (dual-expert timestep routing)
    PIXART = auto() # PixArt-Sigma (600M cross-attention DiT)
    HUNYUAN_VIDEO = auto()  # HunyuanVideo 1.0 (13B, FLUX-like for video)
    HUNYUAN_DIT = auto()    # Hunyuan-DiT (1.5B, encoder-decoder cross-attn DiT for image)
    LTX_VIDEO = auto()      # LTX Video v1 (2B, PixArt-like cross-attn DiT for video)
    LUMINA2 = auto()        # Lumina-Image 2.0 (2.6B, joint self-attention DiT)
    MOCHI = auto()          # Mochi (10B, asymmetric dual-stream DiT for video)
    QWEN_IMAGE = auto()     # Qwen-Image (20B, MMDiT with joint img/txt attention)
    QWEN_IMAGE_EDIT = auto()  # Qwen-Image-Edit (same DiT layout, edit-flow loader path)
    QWEN_IMAGE_21 = auto()  # Qwen-Image-2.1 (single-stream 64-channel DiT)
    CHROMA = auto()         # Chroma (8.9B, FLUX-like with ChromaApproximator distilled guidance)
    Z_IMAGE = auto()        # Z-Image (6.15B, S3-DiT single-stream with refiner blocks)
    SANA = auto()           # Sana (cross-attention DiT with GLUMBConv FFN)
    AURAFLOW = auto()       # AuraFlow v0.3 (6.8B, hybrid MMDiT+single-stream)
    KOLORS = auto()         # Kolors (SDXL U-Net + ChatGLM3, bilingual)
    KREA2 = auto()          # Krea-2-Turbo (12B, single-stream DiT + Qwen3-VL text-fusion refiner)
    LTX2 = auto()           # LTX-2.5 (19.0B audio+video DiT -- the "22b" of the community
                            # filenames -- 48 blocks plus two 8-block text connectors)


class ModelType(Enum):
    """Model component types."""
    VAE = auto()
    UNET = auto()
    DIT = auto()
    TEXT_ENCODER = auto()
    FULL = auto()


class OutputType(Enum):
    """Output quantization types. Kept in step with QUANT_TYPES below."""
    F32 = "f32"
    F16 = "f16"
    BF16 = "bf16"
    Q4_0 = "q4_0"
    Q4_1 = "q4_1"
    Q5_0 = "q5_0"
    Q5_1 = "q5_1"
    Q8_0 = "q8_0"
    Q4_K = "q4_k"
    Q5_K = "q5_k"
    Q6_K = "q6_k"


# Quantization type mapping.
#
# WHICH OF THESE CAN ACTUALLY BE WRITTEN is decided by gguf-py, not here:
# `gguf.quants.quantize` implements the legacy block types (Q4_0/Q4_1/Q5_0/
# Q5_1/Q8_0) and raises NotImplementedError for EVERY K-quant. K-quant
# *dequantization* is implemented, which is why reading a community Q4_K_M
# file works and writing one does not.
#
# So q4_k/q5_k/q6_k are listed and accepted but cannot be produced by this
# script. They are kept because `--outtype` has always advertised them and
# silently dropping the names would turn a loud failure into "unknown choice"
# for anyone with an existing command line; `assert_quant_type_writable` refuses
# them explicitly instead. Before 2026-09-15 the exception was swallowed and
# the tensor was written F16, so `--outtype q4_k` produced a full-size F16
# file whose NAME claimed 4-bit -- see the fallback note there.
#
# q4_0 is the working 4-bit option.
QUANT_TYPES = {
    "f32": GGMLQuantizationType.F32,
    "f16": GGMLQuantizationType.F16,
    "bf16": GGMLQuantizationType.BF16,
    "q4_0": GGMLQuantizationType.Q4_0,
    "q4_1": GGMLQuantizationType.Q4_1,
    "q5_0": GGMLQuantizationType.Q5_0,
    "q5_1": GGMLQuantizationType.Q5_1,
    "q8_0": GGMLQuantizationType.Q8_0,
    "q4_k": GGMLQuantizationType.Q4_K,
    "q5_k": GGMLQuantizationType.Q5_K,
    "q6_k": GGMLQuantizationType.Q6_K,
}

# The subset of QUANT_TYPES that gguf.quants.quantize can actually encode.
# Probed once, against the library in use, rather than hardcoded: a gguf-py
# that gains K-quant encoding lifts this restriction automatically.
def _writable_quant_types() -> set:
    probe = np.zeros((1, 256), dtype=np.float32)
    ok = set()
    for t in QUANT_TYPES.values():
        if t in (GGMLQuantizationType.F32, GGMLQuantizationType.F16,
                 GGMLQuantizationType.BF16):
            ok.add(t)
            continue
        try:
            gguf.quants.quantize(probe, t)
            ok.add(t)
        except Exception:
            pass
    return ok


_WRITABLE_QUANT_TYPES: set | None = None


def assert_quant_type_writable(quant_type) -> None:
    """Abort before writing anything if the requested type cannot be encoded.

    The alternative -- what this script did until 2026-09-15 -- is a per-tensor
    `except: write F16`, which produces a file that is named for a quantization
    it does not contain and is the full F16 size. That is not a degraded
    output, it is a mislabelled one: it loads, it renders, and every later
    reader (operator, manifest, bundle preflight) believes it is quantized.
    """
    global _WRITABLE_QUANT_TYPES
    if _WRITABLE_QUANT_TYPES is None:
        _WRITABLE_QUANT_TYPES = _writable_quant_types()
    if quant_type in _WRITABLE_QUANT_TYPES:
        return
    names = sorted(n for n, t in QUANT_TYPES.items() if t in _WRITABLE_QUANT_TYPES)
    raise SystemExit(
        f"--outtype {quant_type.name.lower()} cannot be written: the installed "
        f"gguf-py does not implement quantization for {quant_type.name} "
        f"(gguf.quants.quantize raises NotImplementedError; only dequantization "
        f"exists for the K-quants). Refusing to emit an F16 file under a "
        f"quantized name. Writable types here: {', '.join(names)}."
    )


# =============================================================================
# Tensor Name Mapping
# =============================================================================

class TensorNameMapper:
    """Maps original tensor names to GGUF schema names."""

    # VAE tensor name mappings (common across architectures)
    VAE_ENCODER_MAP = {
        # Input convolution
        r"encoder\.conv_in\.(.+)": r"diffusion.vae.encoder.conv_in.\1",
        # Down blocks
        r"encoder\.down\.(\d+)\.block\.(\d+)\.norm1\.(.+)": r"diffusion.vae.encoder.down.\1.block.\2.norm1.\3",
        r"encoder\.down\.(\d+)\.block\.(\d+)\.conv1\.(.+)": r"diffusion.vae.encoder.down.\1.block.\2.conv1.\3",
        r"encoder\.down\.(\d+)\.block\.(\d+)\.norm2\.(.+)": r"diffusion.vae.encoder.down.\1.block.\2.norm2.\3",
        r"encoder\.down\.(\d+)\.block\.(\d+)\.conv2\.(.+)": r"diffusion.vae.encoder.down.\1.block.\2.conv2.\3",
        r"encoder\.down\.(\d+)\.block\.(\d+)\.nin_shortcut\.(.+)": r"diffusion.vae.encoder.down.\1.block.\2.skip.\3",
        r"encoder\.down\.(\d+)\.downsample\.conv\.(.+)": r"diffusion.vae.encoder.down.\1.downsample.\2",
        # Mid block
        r"encoder\.mid\.block_1\.norm1\.(.+)": r"diffusion.vae.encoder.mid.block1.norm1.\1",
        r"encoder\.mid\.block_1\.conv1\.(.+)": r"diffusion.vae.encoder.mid.block1.conv1.\1",
        r"encoder\.mid\.block_1\.norm2\.(.+)": r"diffusion.vae.encoder.mid.block1.norm2.\1",
        r"encoder\.mid\.block_1\.conv2\.(.+)": r"diffusion.vae.encoder.mid.block1.conv2.\1",
        r"encoder\.mid\.attn_1\.norm\.(.+)": r"diffusion.vae.encoder.mid.attn.norm.\1",
        r"encoder\.mid\.attn_1\.q\.(.+)": r"diffusion.vae.encoder.mid.attn.q.\1",
        r"encoder\.mid\.attn_1\.k\.(.+)": r"diffusion.vae.encoder.mid.attn.k.\1",
        r"encoder\.mid\.attn_1\.v\.(.+)": r"diffusion.vae.encoder.mid.attn.v.\1",
        r"encoder\.mid\.attn_1\.proj_out\.(.+)": r"diffusion.vae.encoder.mid.attn.proj_out.\1",
        r"encoder\.mid\.block_2\.norm1\.(.+)": r"diffusion.vae.encoder.mid.block2.norm1.\1",
        r"encoder\.mid\.block_2\.conv1\.(.+)": r"diffusion.vae.encoder.mid.block2.conv1.\1",
        r"encoder\.mid\.block_2\.norm2\.(.+)": r"diffusion.vae.encoder.mid.block2.norm2.\1",
        r"encoder\.mid\.block_2\.conv2\.(.+)": r"diffusion.vae.encoder.mid.block2.conv2.\1",
        # Output
        r"encoder\.norm_out\.(.+)": r"diffusion.vae.encoder.norm_out.\1",
        r"encoder\.conv_out\.(.+)": r"diffusion.vae.encoder.conv_out.\1",
        # Quant/post-quant conv
        r"quant_conv\.(.+)": r"diffusion.vae.quant_conv.\1",
        # Batch norm (FLUX2: BatchNorm2d(128) for patchified latent normalization)
        r"batch_norm\.running_mean": r"diffusion.vae.batch_norm.running_mean",
        r"batch_norm\.running_var": r"diffusion.vae.batch_norm.running_var",
        r"batch_norm\.num_batches_tracked": r"diffusion.vae.batch_norm.num_batches_tracked",
        # Diffusers-style naming (AutoencoderKL / AutoencoderKLFlux2, e.g. BFL
        # FLUX.2 vae/diffusion_pytorch_model.safetensors and the Comfy-Org
        # split). Same GGUF targets as the compvis patterns above; the index
        # order is 1:1 because the C++ loader auto-detects processing order
        # from which up block carries the upsampler (llama-vae.cpp:2002).
        r"bn\.running_mean": r"diffusion.vae.batch_norm.running_mean",
        r"bn\.running_var": r"diffusion.vae.batch_norm.running_var",
        r"encoder\.down_blocks\.(\d+)\.resnets\.(\d+)\.norm1\.(.+)": r"diffusion.vae.encoder.down.\1.block.\2.norm1.\3",
        r"encoder\.down_blocks\.(\d+)\.resnets\.(\d+)\.conv1\.(.+)": r"diffusion.vae.encoder.down.\1.block.\2.conv1.\3",
        r"encoder\.down_blocks\.(\d+)\.resnets\.(\d+)\.norm2\.(.+)": r"diffusion.vae.encoder.down.\1.block.\2.norm2.\3",
        r"encoder\.down_blocks\.(\d+)\.resnets\.(\d+)\.conv2\.(.+)": r"diffusion.vae.encoder.down.\1.block.\2.conv2.\3",
        r"encoder\.down_blocks\.(\d+)\.resnets\.(\d+)\.conv_shortcut\.(.+)": r"diffusion.vae.encoder.down.\1.block.\2.skip.\3",
        r"encoder\.down_blocks\.(\d+)\.downsamplers\.0\.conv\.(.+)": r"diffusion.vae.encoder.down.\1.downsample.\2",
        r"encoder\.mid_block\.resnets\.0\.norm1\.(.+)": r"diffusion.vae.encoder.mid.block1.norm1.\1",
        r"encoder\.mid_block\.resnets\.0\.conv1\.(.+)": r"diffusion.vae.encoder.mid.block1.conv1.\1",
        r"encoder\.mid_block\.resnets\.0\.norm2\.(.+)": r"diffusion.vae.encoder.mid.block1.norm2.\1",
        r"encoder\.mid_block\.resnets\.0\.conv2\.(.+)": r"diffusion.vae.encoder.mid.block1.conv2.\1",
        r"encoder\.mid_block\.resnets\.1\.norm1\.(.+)": r"diffusion.vae.encoder.mid.block2.norm1.\1",
        r"encoder\.mid_block\.resnets\.1\.conv1\.(.+)": r"diffusion.vae.encoder.mid.block2.conv1.\1",
        r"encoder\.mid_block\.resnets\.1\.norm2\.(.+)": r"diffusion.vae.encoder.mid.block2.norm2.\1",
        r"encoder\.mid_block\.resnets\.1\.conv2\.(.+)": r"diffusion.vae.encoder.mid.block2.conv2.\1",
        r"encoder\.mid_block\.attentions\.0\.group_norm\.(.+)": r"diffusion.vae.encoder.mid.attn.norm.\1",
        r"encoder\.mid_block\.attentions\.0\.to_q\.(.+)": r"diffusion.vae.encoder.mid.attn.q.\1",
        r"encoder\.mid_block\.attentions\.0\.to_k\.(.+)": r"diffusion.vae.encoder.mid.attn.k.\1",
        r"encoder\.mid_block\.attentions\.0\.to_v\.(.+)": r"diffusion.vae.encoder.mid.attn.v.\1",
        r"encoder\.mid_block\.attentions\.0\.to_out\.0\.(.+)": r"diffusion.vae.encoder.mid.attn.proj_out.\1",
        r"encoder\.conv_norm_out\.(.+)": r"diffusion.vae.encoder.norm_out.\1",
    }

    VAE_DECODER_MAP = {
        # Post-quant convolution
        r"post_quant_conv\.(.+)": r"diffusion.vae.post_quant_conv.\1",
        # Input convolution
        r"decoder\.conv_in\.(.+)": r"diffusion.vae.decoder.conv_in.\1",
        # Mid block
        r"decoder\.mid\.block_1\.norm1\.(.+)": r"diffusion.vae.decoder.mid.block1.norm1.\1",
        r"decoder\.mid\.block_1\.conv1\.(.+)": r"diffusion.vae.decoder.mid.block1.conv1.\1",
        r"decoder\.mid\.block_1\.norm2\.(.+)": r"diffusion.vae.decoder.mid.block1.norm2.\1",
        r"decoder\.mid\.block_1\.conv2\.(.+)": r"diffusion.vae.decoder.mid.block1.conv2.\1",
        r"decoder\.mid\.attn_1\.norm\.(.+)": r"diffusion.vae.decoder.mid.attn.norm.\1",
        r"decoder\.mid\.attn_1\.q\.(.+)": r"diffusion.vae.decoder.mid.attn.q.\1",
        r"decoder\.mid\.attn_1\.k\.(.+)": r"diffusion.vae.decoder.mid.attn.k.\1",
        r"decoder\.mid\.attn_1\.v\.(.+)": r"diffusion.vae.decoder.mid.attn.v.\1",
        r"decoder\.mid\.attn_1\.proj_out\.(.+)": r"diffusion.vae.decoder.mid.attn.proj_out.\1",
        r"decoder\.mid\.block_2\.norm1\.(.+)": r"diffusion.vae.decoder.mid.block2.norm1.\1",
        r"decoder\.mid\.block_2\.conv1\.(.+)": r"diffusion.vae.decoder.mid.block2.conv1.\1",
        r"decoder\.mid\.block_2\.norm2\.(.+)": r"diffusion.vae.decoder.mid.block2.norm2.\1",
        r"decoder\.mid\.block_2\.conv2\.(.+)": r"diffusion.vae.decoder.mid.block2.conv2.\1",
        # Up blocks
        r"decoder\.up\.(\d+)\.block\.(\d+)\.norm1\.(.+)": r"diffusion.vae.decoder.up.\1.block.\2.norm1.\3",
        r"decoder\.up\.(\d+)\.block\.(\d+)\.conv1\.(.+)": r"diffusion.vae.decoder.up.\1.block.\2.conv1.\3",
        r"decoder\.up\.(\d+)\.block\.(\d+)\.norm2\.(.+)": r"diffusion.vae.decoder.up.\1.block.\2.norm2.\3",
        r"decoder\.up\.(\d+)\.block\.(\d+)\.conv2\.(.+)": r"diffusion.vae.decoder.up.\1.block.\2.conv2.\3",
        r"decoder\.up\.(\d+)\.block\.(\d+)\.nin_shortcut\.(.+)": r"diffusion.vae.decoder.up.\1.block.\2.skip.\3",
        r"decoder\.up\.(\d+)\.upsample\.conv\.(.+)": r"diffusion.vae.decoder.up.\1.upsample.\2",
        # Output
        r"decoder\.norm_out\.(.+)": r"diffusion.vae.decoder.norm_out.\1",
        r"decoder\.conv_out\.(.+)": r"diffusion.vae.decoder.conv_out.\1",
        # Diffusers-style naming (see the encoder map). up_blocks indices map
        # 1:1: diffusers up_blocks.0 is the post-mid 512-ch block WITH an
        # upsampler, which is exactly the processing-order layout the loader
        # auto-detects (llama-vae.cpp:2002-2007).
        r"decoder\.up_blocks\.(\d+)\.resnets\.(\d+)\.norm1\.(.+)": r"diffusion.vae.decoder.up.\1.block.\2.norm1.\3",
        r"decoder\.up_blocks\.(\d+)\.resnets\.(\d+)\.conv1\.(.+)": r"diffusion.vae.decoder.up.\1.block.\2.conv1.\3",
        r"decoder\.up_blocks\.(\d+)\.resnets\.(\d+)\.norm2\.(.+)": r"diffusion.vae.decoder.up.\1.block.\2.norm2.\3",
        r"decoder\.up_blocks\.(\d+)\.resnets\.(\d+)\.conv2\.(.+)": r"diffusion.vae.decoder.up.\1.block.\2.conv2.\3",
        r"decoder\.up_blocks\.(\d+)\.resnets\.(\d+)\.conv_shortcut\.(.+)": r"diffusion.vae.decoder.up.\1.block.\2.skip.\3",
        r"decoder\.up_blocks\.(\d+)\.upsamplers\.0\.conv\.(.+)": r"diffusion.vae.decoder.up.\1.upsample.\2",
        r"decoder\.mid_block\.resnets\.0\.norm1\.(.+)": r"diffusion.vae.decoder.mid.block1.norm1.\1",
        r"decoder\.mid_block\.resnets\.0\.conv1\.(.+)": r"diffusion.vae.decoder.mid.block1.conv1.\1",
        r"decoder\.mid_block\.resnets\.0\.norm2\.(.+)": r"diffusion.vae.decoder.mid.block1.norm2.\1",
        r"decoder\.mid_block\.resnets\.0\.conv2\.(.+)": r"diffusion.vae.decoder.mid.block1.conv2.\1",
        r"decoder\.mid_block\.resnets\.1\.norm1\.(.+)": r"diffusion.vae.decoder.mid.block2.norm1.\1",
        r"decoder\.mid_block\.resnets\.1\.conv1\.(.+)": r"diffusion.vae.decoder.mid.block2.conv1.\1",
        r"decoder\.mid_block\.resnets\.1\.norm2\.(.+)": r"diffusion.vae.decoder.mid.block2.norm2.\1",
        r"decoder\.mid_block\.resnets\.1\.conv2\.(.+)": r"diffusion.vae.decoder.mid.block2.conv2.\1",
        r"decoder\.mid_block\.attentions\.0\.group_norm\.(.+)": r"diffusion.vae.decoder.mid.attn.norm.\1",
        r"decoder\.mid_block\.attentions\.0\.to_q\.(.+)": r"diffusion.vae.decoder.mid.attn.q.\1",
        r"decoder\.mid_block\.attentions\.0\.to_k\.(.+)": r"diffusion.vae.decoder.mid.attn.k.\1",
        r"decoder\.mid_block\.attentions\.0\.to_v\.(.+)": r"diffusion.vae.decoder.mid.attn.v.\1",
        r"decoder\.mid_block\.attentions\.0\.to_out\.0\.(.+)": r"diffusion.vae.decoder.mid.attn.proj_out.\1",
        r"decoder\.conv_norm_out\.(.+)": r"diffusion.vae.decoder.norm_out.\1",
    }

    # SD1.5/SDXL U-Net tensor mappings
    UNET_SD15_MAP = {
        # Time embedding (SD1.5 uses Sequential indices: 0=linear1, 2=linear2)
        r"time_embed\.0\.(.+)": r"diffusion.unet.time_embed.linear1.\1",
        r"time_embed\.2\.(.+)": r"diffusion.unet.time_embed.linear2.\1",
        # Input blocks
        r"input_blocks\.0\.0\.(.+)": r"diffusion.unet.conv_in.\1",
        r"input_blocks\.(\d+)\.0\.in_layers\.0\.(.+)": r"diffusion.unet.down.\1.resblock.0.norm1.\2",
        r"input_blocks\.(\d+)\.0\.in_layers\.2\.(.+)": r"diffusion.unet.down.\1.resblock.0.conv1.\2",
        r"input_blocks\.(\d+)\.0\.emb_layers\.1\.(.+)": r"diffusion.unet.down.\1.resblock.0.time_emb.\2",
        r"input_blocks\.(\d+)\.0\.out_layers\.0\.(.+)": r"diffusion.unet.down.\1.resblock.0.norm2.\2",
        r"input_blocks\.(\d+)\.0\.out_layers\.3\.(.+)": r"diffusion.unet.down.\1.resblock.0.conv2.\2",
        r"input_blocks\.(\d+)\.0\.skip_connection\.(.+)": r"diffusion.unet.down.\1.resblock.0.skip.\2",
        # Spatial transformers (attention)
        r"input_blocks\.(\d+)\.1\.norm\.(.+)": r"diffusion.unet.down.\1.attn.norm.\2",
        r"input_blocks\.(\d+)\.1\.proj_in\.(.+)": r"diffusion.unet.down.\1.attn.proj_in.\2",
        r"input_blocks\.(\d+)\.1\.transformer_blocks\.(\d+)\.attn1\.to_q\.(.+)": r"diffusion.unet.down.\1.attn.block.\2.self_attn.q.\3",
        r"input_blocks\.(\d+)\.1\.transformer_blocks\.(\d+)\.attn1\.to_k\.(.+)": r"diffusion.unet.down.\1.attn.block.\2.self_attn.k.\3",
        r"input_blocks\.(\d+)\.1\.transformer_blocks\.(\d+)\.attn1\.to_v\.(.+)": r"diffusion.unet.down.\1.attn.block.\2.self_attn.v.\3",
        r"input_blocks\.(\d+)\.1\.transformer_blocks\.(\d+)\.attn1\.to_out\.0\.(.+)": r"diffusion.unet.down.\1.attn.block.\2.self_attn.out.\3",
        r"input_blocks\.(\d+)\.1\.transformer_blocks\.(\d+)\.attn2\.to_q\.(.+)": r"diffusion.unet.down.\1.attn.block.\2.cross_attn.q.\3",
        r"input_blocks\.(\d+)\.1\.transformer_blocks\.(\d+)\.attn2\.to_k\.(.+)": r"diffusion.unet.down.\1.attn.block.\2.cross_attn.k.\3",
        r"input_blocks\.(\d+)\.1\.transformer_blocks\.(\d+)\.attn2\.to_v\.(.+)": r"diffusion.unet.down.\1.attn.block.\2.cross_attn.v.\3",
        r"input_blocks\.(\d+)\.1\.transformer_blocks\.(\d+)\.attn2\.to_out\.0\.(.+)": r"diffusion.unet.down.\1.attn.block.\2.cross_attn.out.\3",
        r"input_blocks\.(\d+)\.1\.transformer_blocks\.(\d+)\.ff\.net\.0\.proj\.(.+)": r"diffusion.unet.down.\1.attn.block.\2.ff.geglu.\3",
        r"input_blocks\.(\d+)\.1\.transformer_blocks\.(\d+)\.ff\.net\.2\.(.+)": r"diffusion.unet.down.\1.attn.block.\2.ff.linear.\3",
        r"input_blocks\.(\d+)\.1\.transformer_blocks\.(\d+)\.norm1\.(.+)": r"diffusion.unet.down.\1.attn.block.\2.norm1.\3",
        r"input_blocks\.(\d+)\.1\.transformer_blocks\.(\d+)\.norm2\.(.+)": r"diffusion.unet.down.\1.attn.block.\2.norm2.\3",
        r"input_blocks\.(\d+)\.1\.transformer_blocks\.(\d+)\.norm3\.(.+)": r"diffusion.unet.down.\1.attn.block.\2.norm3.\3",
        r"input_blocks\.(\d+)\.1\.proj_out\.(.+)": r"diffusion.unet.down.\1.attn.proj_out.\2",
        # Downsampler
        r"input_blocks\.(\d+)\.0\.op\.(.+)": r"diffusion.unet.down.\1.downsample.\2",
        # Middle block
        r"middle_block\.0\.in_layers\.0\.(.+)": r"diffusion.unet.mid.resblock1.norm1.\1",
        r"middle_block\.0\.in_layers\.2\.(.+)": r"diffusion.unet.mid.resblock1.conv1.\1",
        r"middle_block\.0\.emb_layers\.1\.(.+)": r"diffusion.unet.mid.resblock1.time_emb.\1",
        r"middle_block\.0\.out_layers\.0\.(.+)": r"diffusion.unet.mid.resblock1.norm2.\1",
        r"middle_block\.0\.out_layers\.3\.(.+)": r"diffusion.unet.mid.resblock1.conv2.\1",
        r"middle_block\.1\.norm\.(.+)": r"diffusion.unet.mid.attn.norm.\1",
        r"middle_block\.1\.proj_in\.(.+)": r"diffusion.unet.mid.attn.proj_in.\1",
        r"middle_block\.1\.transformer_blocks\.(\d+)\.(.+)": r"diffusion.unet.mid.attn.block.\1.\2",
        r"middle_block\.1\.proj_out\.(.+)": r"diffusion.unet.mid.attn.proj_out.\1",
        r"middle_block\.2\.in_layers\.0\.(.+)": r"diffusion.unet.mid.resblock2.norm1.\1",
        r"middle_block\.2\.in_layers\.2\.(.+)": r"diffusion.unet.mid.resblock2.conv1.\1",
        r"middle_block\.2\.emb_layers\.1\.(.+)": r"diffusion.unet.mid.resblock2.time_emb.\1",
        r"middle_block\.2\.out_layers\.0\.(.+)": r"diffusion.unet.mid.resblock2.norm2.\1",
        r"middle_block\.2\.out_layers\.3\.(.+)": r"diffusion.unet.mid.resblock2.conv2.\1",
        # Output blocks
        r"output_blocks\.(\d+)\.0\.in_layers\.0\.(.+)": r"diffusion.unet.up.\1.resblock.0.norm1.\2",
        r"output_blocks\.(\d+)\.0\.in_layers\.2\.(.+)": r"diffusion.unet.up.\1.resblock.0.conv1.\2",
        r"output_blocks\.(\d+)\.0\.emb_layers\.1\.(.+)": r"diffusion.unet.up.\1.resblock.0.time_emb.\2",
        r"output_blocks\.(\d+)\.0\.out_layers\.0\.(.+)": r"diffusion.unet.up.\1.resblock.0.norm2.\2",
        r"output_blocks\.(\d+)\.0\.out_layers\.3\.(.+)": r"diffusion.unet.up.\1.resblock.0.conv2.\2",
        r"output_blocks\.(\d+)\.0\.skip_connection\.(.+)": r"diffusion.unet.up.\1.resblock.0.skip.\2",
        r"output_blocks\.(\d+)\.1\.norm\.(.+)": r"diffusion.unet.up.\1.attn.norm.\2",
        r"output_blocks\.(\d+)\.1\.proj_in\.(.+)": r"diffusion.unet.up.\1.attn.proj_in.\2",
        r"output_blocks\.(\d+)\.1\.transformer_blocks\.(\d+)\.(.+)": r"diffusion.unet.up.\1.attn.block.\2.\3",
        r"output_blocks\.(\d+)\.1\.proj_out\.(.+)": r"diffusion.unet.up.\1.attn.proj_out.\2",
        r"output_blocks\.(\d+)\.2\.conv\.(.+)": r"diffusion.unet.up.\1.upsample.\2",
        # Upsample at .1.conv when there's no attention block (e.g., output_blocks.2.1.conv at 8px)
        r"output_blocks\.(\d+)\.1\.conv\.(.+)": r"diffusion.unet.up.\1.upsample.\2",
        # Output
        r"out\.0\.(.+)": r"diffusion.unet.norm_out.\1",
        r"out\.2\.(.+)": r"diffusion.unet.conv_out.\1",
    }

    # Kolors U-Net tensor mappings (diffusers naming convention)
    # Kolors uses SDXL U-Net architecture but ships in HuggingFace diffusers format
    # (down_blocks/up_blocks) instead of the original checkpoint format (input_blocks/output_blocks).
    # The map is built programmatically to compute flat block indices from hierarchical indices.
    @staticmethod
    def _build_unet_kolors_map() -> dict[str, str]:
        m: dict[str, str] = {}

        # Time embedding
        m[r"time_embedding\.linear_1\.(.+)"] = r"diffusion.unet.time_embed.linear1.\1"
        m[r"time_embedding\.linear_2\.(.+)"] = r"diffusion.unet.time_embed.linear2.\1"

        # Add embedding (SDXL label embed)
        m[r"add_embedding\.linear_1\.(.+)"] = r"diffusion.unet.label_embed.linear1.\1"
        m[r"add_embedding\.linear_2\.(.+)"] = r"diffusion.unet.label_embed.linear2.\1"

        # Encoder hidden projection (Kolors-specific: ChatGLM3 4096 -> 2048)
        m[r"encoder_hid_proj\.(.+)"] = r"diffusion.unet.encoder_hid_proj.\1"

        # Conv in/out
        m[r"conv_in\.(.+)"] = r"diffusion.unet.conv_in.\1"
        m[r"conv_norm_out\.(.+)"] = r"diffusion.unet.norm_out.\1"
        m[r"conv_out\.(.+)"] = r"diffusion.unet.conv_out.\1"

        # Down blocks: flat_idx = 1 + block * 3 + resnet
        # Block layout: [conv_in=0] [b0r0=1, b0r1=2, b0ds=3] [b1r0=4, b1r1=5, b1ds=6]
        #               [b2r0=7, b2r1=8, b2ds=9] [b3r0=10, b3r1=11]
        num_res = 2
        for b in range(4):
            for r in range(num_res):
                flat = 1 + b * 3 + r
                pfx = rf"down_blocks\.{b}\.resnets\.{r}"
                dst = f"diffusion.unet.down.{flat}.resblock.0"
                m[rf"{pfx}\.norm1\.(.+)"] = rf"{dst}.norm1.\1"
                m[rf"{pfx}\.conv1\.(.+)"] = rf"{dst}.conv1.\1"
                m[rf"{pfx}\.time_emb_proj\.(.+)"] = rf"{dst}.time_emb.\1"
                m[rf"{pfx}\.norm2\.(.+)"] = rf"{dst}.norm2.\1"
                m[rf"{pfx}\.conv2\.(.+)"] = rf"{dst}.conv2.\1"
                m[rf"{pfx}\.conv_shortcut\.(.+)"] = rf"{dst}.skip.\1"

            # Attention at same flat indices as resnets
            for a in range(num_res):
                flat = 1 + b * 3 + a
                pfx = rf"down_blocks\.{b}\.attentions\.{a}"
                dst = f"diffusion.unet.down.{flat}.attn"
                m[rf"{pfx}\.norm\.(.+)"] = rf"{dst}.norm.\1"
                m[rf"{pfx}\.proj_in\.(.+)"] = rf"{dst}.proj_in.\1"
                m[rf"{pfx}\.proj_out\.(.+)"] = rf"{dst}.proj_out.\1"
                # Transformer blocks (self-attn, cross-attn, FFN, norms)
                m[rf"{pfx}\.transformer_blocks\.(\d+)\.attn1\.to_q\.(.+)"] = rf"{dst}.block.\1.self_attn.q.\2"
                m[rf"{pfx}\.transformer_blocks\.(\d+)\.attn1\.to_k\.(.+)"] = rf"{dst}.block.\1.self_attn.k.\2"
                m[rf"{pfx}\.transformer_blocks\.(\d+)\.attn1\.to_v\.(.+)"] = rf"{dst}.block.\1.self_attn.v.\2"
                m[rf"{pfx}\.transformer_blocks\.(\d+)\.attn1\.to_out\.0\.(.+)"] = rf"{dst}.block.\1.self_attn.out.\2"
                m[rf"{pfx}\.transformer_blocks\.(\d+)\.attn2\.to_q\.(.+)"] = rf"{dst}.block.\1.cross_attn.q.\2"
                m[rf"{pfx}\.transformer_blocks\.(\d+)\.attn2\.to_k\.(.+)"] = rf"{dst}.block.\1.cross_attn.k.\2"
                m[rf"{pfx}\.transformer_blocks\.(\d+)\.attn2\.to_v\.(.+)"] = rf"{dst}.block.\1.cross_attn.v.\2"
                m[rf"{pfx}\.transformer_blocks\.(\d+)\.attn2\.to_out\.0\.(.+)"] = rf"{dst}.block.\1.cross_attn.out.\2"
                m[rf"{pfx}\.transformer_blocks\.(\d+)\.ff\.net\.0\.proj\.(.+)"] = rf"{dst}.block.\1.ff.geglu.\2"
                m[rf"{pfx}\.transformer_blocks\.(\d+)\.ff\.net\.2\.(.+)"] = rf"{dst}.block.\1.ff.linear.\2"
                m[rf"{pfx}\.transformer_blocks\.(\d+)\.norm1\.(.+)"] = rf"{dst}.block.\1.norm1.\2"
                m[rf"{pfx}\.transformer_blocks\.(\d+)\.norm2\.(.+)"] = rf"{dst}.block.\1.norm2.\2"
                m[rf"{pfx}\.transformer_blocks\.(\d+)\.norm3\.(.+)"] = rf"{dst}.block.\1.norm3.\2"

            # Downsample (blocks 0-2 only)
            if b < 3:
                ds_flat = 1 + b * 3 + 2
                m[rf"down_blocks\.{b}\.downsamplers\.0\.conv\.(.+)"] = rf"diffusion.unet.down.{ds_flat}.downsample.\1"

        # Mid block
        m[r"mid_block\.resnets\.0\.norm1\.(.+)"] = r"diffusion.unet.mid.resblock1.norm1.\1"
        m[r"mid_block\.resnets\.0\.conv1\.(.+)"] = r"diffusion.unet.mid.resblock1.conv1.\1"
        m[r"mid_block\.resnets\.0\.time_emb_proj\.(.+)"] = r"diffusion.unet.mid.resblock1.time_emb.\1"
        m[r"mid_block\.resnets\.0\.norm2\.(.+)"] = r"diffusion.unet.mid.resblock1.norm2.\1"
        m[r"mid_block\.resnets\.0\.conv2\.(.+)"] = r"diffusion.unet.mid.resblock1.conv2.\1"
        m[r"mid_block\.attentions\.0\.norm\.(.+)"] = r"diffusion.unet.mid.attn.norm.\1"
        m[r"mid_block\.attentions\.0\.proj_in\.(.+)"] = r"diffusion.unet.mid.attn.proj_in.\1"
        m[r"mid_block\.attentions\.0\.transformer_blocks\.(\d+)\.(.+)"] = r"diffusion.unet.mid.attn.block.\1.\2"
        m[r"mid_block\.attentions\.0\.proj_out\.(.+)"] = r"diffusion.unet.mid.attn.proj_out.\1"
        m[r"mid_block\.resnets\.1\.norm1\.(.+)"] = r"diffusion.unet.mid.resblock2.norm1.\1"
        m[r"mid_block\.resnets\.1\.conv1\.(.+)"] = r"diffusion.unet.mid.resblock2.conv1.\1"
        m[r"mid_block\.resnets\.1\.time_emb_proj\.(.+)"] = r"diffusion.unet.mid.resblock2.time_emb.\1"
        m[r"mid_block\.resnets\.1\.norm2\.(.+)"] = r"diffusion.unet.mid.resblock2.norm2.\1"
        m[r"mid_block\.resnets\.1\.conv2\.(.+)"] = r"diffusion.unet.mid.resblock2.conv2.\1"

        # Up blocks: flat_idx = block * 3 + resnet (3 resnets per block = num_res_blocks + 1)
        num_up_res = 3
        for b in range(4):
            for r in range(num_up_res):
                flat = b * 3 + r
                pfx = rf"up_blocks\.{b}\.resnets\.{r}"
                dst = f"diffusion.unet.up.{flat}.resblock.0"
                m[rf"{pfx}\.norm1\.(.+)"] = rf"{dst}.norm1.\1"
                m[rf"{pfx}\.conv1\.(.+)"] = rf"{dst}.conv1.\1"
                m[rf"{pfx}\.time_emb_proj\.(.+)"] = rf"{dst}.time_emb.\1"
                m[rf"{pfx}\.norm2\.(.+)"] = rf"{dst}.norm2.\1"
                m[rf"{pfx}\.conv2\.(.+)"] = rf"{dst}.conv2.\1"
                m[rf"{pfx}\.conv_shortcut\.(.+)"] = rf"{dst}.skip.\1"

            # Attention at same flat indices as resnets
            for a in range(num_up_res):
                flat = b * 3 + a
                pfx = rf"up_blocks\.{b}\.attentions\.{a}"
                dst = f"diffusion.unet.up.{flat}.attn"
                m[rf"{pfx}\.norm\.(.+)"] = rf"{dst}.norm.\1"
                m[rf"{pfx}\.proj_in\.(.+)"] = rf"{dst}.proj_in.\1"
                m[rf"{pfx}\.proj_out\.(.+)"] = rf"{dst}.proj_out.\1"
                m[rf"{pfx}\.transformer_blocks\.(\d+)\.attn1\.to_q\.(.+)"] = rf"{dst}.block.\1.self_attn.q.\2"
                m[rf"{pfx}\.transformer_blocks\.(\d+)\.attn1\.to_k\.(.+)"] = rf"{dst}.block.\1.self_attn.k.\2"
                m[rf"{pfx}\.transformer_blocks\.(\d+)\.attn1\.to_v\.(.+)"] = rf"{dst}.block.\1.self_attn.v.\2"
                m[rf"{pfx}\.transformer_blocks\.(\d+)\.attn1\.to_out\.0\.(.+)"] = rf"{dst}.block.\1.self_attn.out.\2"
                m[rf"{pfx}\.transformer_blocks\.(\d+)\.attn2\.to_q\.(.+)"] = rf"{dst}.block.\1.cross_attn.q.\2"
                m[rf"{pfx}\.transformer_blocks\.(\d+)\.attn2\.to_k\.(.+)"] = rf"{dst}.block.\1.cross_attn.k.\2"
                m[rf"{pfx}\.transformer_blocks\.(\d+)\.attn2\.to_v\.(.+)"] = rf"{dst}.block.\1.cross_attn.v.\2"
                m[rf"{pfx}\.transformer_blocks\.(\d+)\.attn2\.to_out\.0\.(.+)"] = rf"{dst}.block.\1.cross_attn.out.\2"
                m[rf"{pfx}\.transformer_blocks\.(\d+)\.ff\.net\.0\.proj\.(.+)"] = rf"{dst}.block.\1.ff.geglu.\2"
                m[rf"{pfx}\.transformer_blocks\.(\d+)\.ff\.net\.2\.(.+)"] = rf"{dst}.block.\1.ff.linear.\2"
                m[rf"{pfx}\.transformer_blocks\.(\d+)\.norm1\.(.+)"] = rf"{dst}.block.\1.norm1.\2"
                m[rf"{pfx}\.transformer_blocks\.(\d+)\.norm2\.(.+)"] = rf"{dst}.block.\1.norm2.\2"
                m[rf"{pfx}\.transformer_blocks\.(\d+)\.norm3\.(.+)"] = rf"{dst}.block.\1.norm3.\2"

            # Upsample (blocks 0-2 only)
            if b < 3:
                us_flat = b * 3 + 2
                m[rf"up_blocks\.{b}\.upsamplers\.0\.conv\.(.+)"] = rf"diffusion.unet.up.{us_flat}.upsample.\1"

        return m

    UNET_KOLORS_MAP = _build_unet_kolors_map()

    # FLUX DiT tensor mappings
    # FLUX DiT tensor mappings — GGUF output names match C++ loader expectations
    DIT_FLUX_MAP = {
        # Top-level embeddings (renamed to match C++ get_tensor lookups)
        r"x_embedder\.proj\.(.+)": r"img_in.\1",
        r"time_in\.in_layer\.(.+)": r"diffusion.dit.time_embed.mlp.0.\1",
        r"time_in\.out_layer\.(.+)": r"diffusion.dit.time_embed.mlp.2.\1",
        r"vector_in\.in_layer\.(.+)": r"vector_in.in_layer.\1",
        r"vector_in\.out_layer\.(.+)": r"vector_in.out_layer.\1",
        r"guidance_in\.in_layer\.(.+)": r"diffusion.dit.guidance_embed.mlp.0.\1",
        r"guidance_in\.out_layer\.(.+)": r"diffusion.dit.guidance_embed.mlp.2.\1",
        r"txt_in\.(.+)": r"txt_in.\1",
        # Single blocks (pass through — C++ uses bare names)
        r"single_blocks\.(\d+)\.linear1\.(.+)": r"single_blocks.\1.linear1.\2",
        r"single_blocks\.(\d+)\.linear2\.(.+)": r"single_blocks.\1.linear2.\2",
        r"single_blocks\.(\d+)\.norm\.(.+)": r"single_blocks.\1.norm.\2",
        r"single_blocks\.(\d+)\.modulation\.lin\.(.+)": r"single_blocks.\1.modulation.lin.\2",
        # Double blocks (pass through — C++ uses bare names)
        r"double_blocks\.(\d+)\.img_attn\.qkv\.(.+)": r"double_blocks.\1.img_attn.qkv.\2",
        r"double_blocks\.(\d+)\.img_attn\.norm\.(.+)": r"double_blocks.\1.img_attn.norm.\2",
        r"double_blocks\.(\d+)\.img_attn\.proj\.(.+)": r"double_blocks.\1.img_attn.proj.\2",
        r"double_blocks\.(\d+)\.img_mlp\.0\.(.+)": r"double_blocks.\1.img_mlp.0.\2",
        r"double_blocks\.(\d+)\.img_mlp\.2\.(.+)": r"double_blocks.\1.img_mlp.2.\2",
        r"double_blocks\.(\d+)\.img_mod\.lin\.(.+)": r"double_blocks.\1.img_mod.lin.\2",
        r"double_blocks\.(\d+)\.txt_attn\.qkv\.(.+)": r"double_blocks.\1.txt_attn.qkv.\2",
        r"double_blocks\.(\d+)\.txt_attn\.norm\.(.+)": r"double_blocks.\1.txt_attn.norm.\2",
        r"double_blocks\.(\d+)\.txt_attn\.proj\.(.+)": r"double_blocks.\1.txt_attn.proj.\2",
        r"double_blocks\.(\d+)\.txt_mlp\.0\.(.+)": r"double_blocks.\1.txt_mlp.0.\2",
        r"double_blocks\.(\d+)\.txt_mlp\.2\.(.+)": r"double_blocks.\1.txt_mlp.2.\2",
        r"double_blocks\.(\d+)\.txt_mod\.lin\.(.+)": r"double_blocks.\1.txt_mod.lin.\2",
        # Final layer
        r"final_layer\.linear\.(.+)": r"diffusion.dit.final_layer.linear.\1",
        r"final_layer\.adaLN_modulation\.1\.(.+)": r"diffusion.dit.final_layer.adaLN_modulation.1.\1",

        # === HF Diffusers naming (e.g., from HuggingFace FLUX models) ===
        # Top-level embeddings
        r"context_embedder\.(.+)": r"txt_in.\1",
        r"x_embedder\.weight": r"img_in.weight",
        r"x_embedder\.bias": r"img_in.bias",
        r"proj_out\.(.+)": r"proj_out.\1",
        # Double blocks - image attention (separate Q/K/V)
        r"transformer_blocks\.(\d+)\.attn\.to_q\.(.+)": r"double_blocks.\1.img_attn.to_q.\2",
        r"transformer_blocks\.(\d+)\.attn\.to_k\.(.+)": r"double_blocks.\1.img_attn.to_k.\2",
        r"transformer_blocks\.(\d+)\.attn\.to_v\.(.+)": r"double_blocks.\1.img_attn.to_v.\2",
        r"transformer_blocks\.(\d+)\.attn\.norm_q\.weight": r"double_blocks.\1.img_attn.norm.query_norm.scale",
        r"transformer_blocks\.(\d+)\.attn\.norm_k\.weight": r"double_blocks.\1.img_attn.norm.key_norm.scale",
        r"transformer_blocks\.(\d+)\.attn\.to_out\.0\.(.+)": r"double_blocks.\1.img_attn.proj.\2",
        # Double blocks - image MLP
        r"transformer_blocks\.(\d+)\.ff\.net\.0\.proj\.(.+)": r"double_blocks.\1.img_mlp.0.\2",
        r"transformer_blocks\.(\d+)\.ff\.net\.2\.(.+)": r"double_blocks.\1.img_mlp.2.\2",
        # Double blocks - text attention (separate Q/K/V)
        r"transformer_blocks\.(\d+)\.attn\.add_q_proj\.(.+)": r"double_blocks.\1.txt_attn.to_q.\2",
        r"transformer_blocks\.(\d+)\.attn\.add_k_proj\.(.+)": r"double_blocks.\1.txt_attn.to_k.\2",
        r"transformer_blocks\.(\d+)\.attn\.add_v_proj\.(.+)": r"double_blocks.\1.txt_attn.to_v.\2",
        r"transformer_blocks\.(\d+)\.attn\.norm_added_q\.weight": r"double_blocks.\1.txt_attn.norm.query_norm.scale",
        r"transformer_blocks\.(\d+)\.attn\.norm_added_k\.weight": r"double_blocks.\1.txt_attn.norm.key_norm.scale",
        r"transformer_blocks\.(\d+)\.attn\.to_add_out\.(.+)": r"double_blocks.\1.txt_attn.proj.\2",
        # Double blocks - text MLP
        r"transformer_blocks\.(\d+)\.ff_context\.net\.0\.proj\.(.+)": r"double_blocks.\1.txt_mlp.0.\2",
        r"transformer_blocks\.(\d+)\.ff_context\.net\.2\.(.+)": r"double_blocks.\1.txt_mlp.2.\2",
        # Double blocks - modulation
        r"transformer_blocks\.(\d+)\.norm1\.linear\.(.+)": r"double_blocks.\1.img_mod.lin.\2",
        r"transformer_blocks\.(\d+)\.norm1_context\.linear\.(.+)": r"double_blocks.\1.txt_mod.lin.\2",
        # Single blocks - separate Q/K/V + proj_mlp
        r"single_transformer_blocks\.(\d+)\.attn\.to_q\.(.+)": r"single_blocks.\1.attn.to_q.\2",
        r"single_transformer_blocks\.(\d+)\.attn\.to_k\.(.+)": r"single_blocks.\1.attn.to_k.\2",
        r"single_transformer_blocks\.(\d+)\.attn\.to_v\.(.+)": r"single_blocks.\1.attn.to_v.\2",
        r"single_transformer_blocks\.(\d+)\.attn\.norm_q\.weight": r"single_blocks.\1.norm.query_norm.scale",
        r"single_transformer_blocks\.(\d+)\.attn\.norm_k\.weight": r"single_blocks.\1.norm.key_norm.scale",
        r"single_transformer_blocks\.(\d+)\.proj_mlp\.(.+)": r"single_blocks.\1.proj_mlp.\2",
        r"single_transformer_blocks\.(\d+)\.proj_out\.(.+)": r"single_blocks.\1.linear2.\2",
        # Single blocks - modulation
        r"single_transformer_blocks\.(\d+)\.norm\.linear\.(.+)": r"single_blocks.\1.modulation.lin.\2",
    }

    # SD3 MMDiT tensor mappings
    DIT_SD3_MAP = {
        # =====================================================================
        # HuggingFace diffusers format (stabilityai/stable-diffusion-3-*)
        # Uses transformer_blocks.{N}.attn.* naming
        # =====================================================================
        # Patch embedding
        r"pos_embed\.proj\.(.+)": r"diffusion.dit.patch_embed.proj.\1",
        r"pos_embed\.pos_embed": r"diffusion.dit.pos_embed",
        # Time/pooled embedding
        r"time_text_embed\.timestep_embedder\.linear_1\.(.+)": r"diffusion.dit.time_embed.linear1.\1",
        r"time_text_embed\.timestep_embedder\.linear_2\.(.+)": r"diffusion.dit.time_embed.linear2.\1",
        r"time_text_embed\.text_embedder\.linear_1\.(.+)": r"diffusion.dit.pooled_text_embed.linear1.\1",
        r"time_text_embed\.text_embedder\.linear_2\.(.+)": r"diffusion.dit.pooled_text_embed.linear2.\1",
        # Context projection
        r"context_embedder\.(.+)": r"diffusion.dit.context_embed.\1",
        # Joint transformer blocks (diffusers naming)
        r"transformer_blocks\.(\d+)\.norm1\.linear\.(.+)": r"diffusion.dit.block.\1.norm1_modulation.\2",
        r"transformer_blocks\.(\d+)\.norm1_context\.linear\.(.+)": r"diffusion.dit.block.\1.norm1_context_modulation.\2",
        r"transformer_blocks\.(\d+)\.attn\.to_q\.(.+)": r"diffusion.dit.block.\1.attn.q.\2",
        r"transformer_blocks\.(\d+)\.attn\.to_k\.(.+)": r"diffusion.dit.block.\1.attn.k.\2",
        r"transformer_blocks\.(\d+)\.attn\.to_v\.(.+)": r"diffusion.dit.block.\1.attn.v.\2",
        r"transformer_blocks\.(\d+)\.attn\.to_out\.0\.(.+)": r"diffusion.dit.block.\1.attn.proj.\2",
        r"transformer_blocks\.(\d+)\.attn\.add_q_proj\.(.+)": r"diffusion.dit.block.\1.attn.context_q.\2",
        r"transformer_blocks\.(\d+)\.attn\.add_k_proj\.(.+)": r"diffusion.dit.block.\1.attn.context_k.\2",
        r"transformer_blocks\.(\d+)\.attn\.add_v_proj\.(.+)": r"diffusion.dit.block.\1.attn.context_v.\2",
        r"transformer_blocks\.(\d+)\.attn\.to_add_out\.(.+)": r"diffusion.dit.block.\1.attn.context_proj.\2",
        # QK normalization (diffusers naming: norm_q/norm_k for img, norm_added_q/norm_added_k for txt)
        r"transformer_blocks\.(\d+)\.attn\.norm_q\.(.+)": r"diffusion.dit.block.\1.attn.norm_q.\2",
        r"transformer_blocks\.(\d+)\.attn\.norm_k\.(.+)": r"diffusion.dit.block.\1.attn.norm_k.\2",
        r"transformer_blocks\.(\d+)\.attn\.norm_added_q\.(.+)": r"diffusion.dit.block.\1.attn.norm_added_q.\2",
        r"transformer_blocks\.(\d+)\.attn\.norm_added_k\.(.+)": r"diffusion.dit.block.\1.attn.norm_added_k.\2",
        # FFN (diffusers)
        r"transformer_blocks\.(\d+)\.ff\.net\.0\.proj\.(.+)": r"diffusion.dit.block.\1.ff.geglu.\2",
        r"transformer_blocks\.(\d+)\.ff\.net\.2\.(.+)": r"diffusion.dit.block.\1.ff.linear.\2",
        r"transformer_blocks\.(\d+)\.ff_context\.net\.0\.proj\.(.+)": r"diffusion.dit.block.\1.ff_context.geglu.\2",
        r"transformer_blocks\.(\d+)\.ff_context\.net\.2\.(.+)": r"diffusion.dit.block.\1.ff_context.linear.\2",
        # Final layer (diffusers)
        r"norm_out\.linear\.(.+)": r"diffusion.dit.norm_out_modulation.\1",
        r"proj_out\.(.+)": r"diffusion.dit.proj_out.\1",
        # =====================================================================
        # ComfyUI single-file format (model.diffusion_model.joint_blocks.*)
        # Prefix "model.diffusion_model." is stripped by SD15_PREFIXES, leaving joint_blocks.*
        # Uses x_block (image) and context_block (text) naming
        # =====================================================================
        # Joint blocks: image stream (x_block)
        r"joint_blocks\.(\d+)\.x_block\.adaLN_modulation\.1\.(.+)": r"diffusion.dit.block.\1.norm1_modulation.\2",
        r"joint_blocks\.(\d+)\.x_block\.attn\.to_q\.(.+)": r"diffusion.dit.block.\1.attn.q.\2",
        r"joint_blocks\.(\d+)\.x_block\.attn\.to_k\.(.+)": r"diffusion.dit.block.\1.attn.k.\2",
        r"joint_blocks\.(\d+)\.x_block\.attn\.to_v\.(.+)": r"diffusion.dit.block.\1.attn.v.\2",
        r"joint_blocks\.(\d+)\.x_block\.attn\.proj\.(.+)": r"diffusion.dit.block.\1.attn.proj.\2",
        # ComfyUI may have fused QKV as attn.qkv — store as fused
        r"joint_blocks\.(\d+)\.x_block\.attn\.qkv\.(.+)": r"diffusion.dit.block.\1.attn.qkv.\2",
        # QK norm (ComfyUI: ln_q/ln_k)
        r"joint_blocks\.(\d+)\.x_block\.attn\.ln_q\.(.+)": r"diffusion.dit.block.\1.attn.norm_q.\2",
        r"joint_blocks\.(\d+)\.x_block\.attn\.ln_k\.(.+)": r"diffusion.dit.block.\1.attn.norm_k.\2",
        # Image MLP (ComfyUI: mlp.fc1/fc2)
        r"joint_blocks\.(\d+)\.x_block\.mlp\.fc1\.(.+)": r"diffusion.dit.block.\1.ff.geglu.\2",
        r"joint_blocks\.(\d+)\.x_block\.mlp\.fc2\.(.+)": r"diffusion.dit.block.\1.ff.linear.\2",
        # Joint blocks: text stream (context_block)
        r"joint_blocks\.(\d+)\.context_block\.adaLN_modulation\.1\.(.+)": r"diffusion.dit.block.\1.norm1_context_modulation.\2",
        r"joint_blocks\.(\d+)\.context_block\.attn\.to_q\.(.+)": r"diffusion.dit.block.\1.attn.context_q.\2",
        r"joint_blocks\.(\d+)\.context_block\.attn\.to_k\.(.+)": r"diffusion.dit.block.\1.attn.context_k.\2",
        r"joint_blocks\.(\d+)\.context_block\.attn\.to_v\.(.+)": r"diffusion.dit.block.\1.attn.context_v.\2",
        r"joint_blocks\.(\d+)\.context_block\.attn\.proj\.(.+)": r"diffusion.dit.block.\1.attn.context_proj.\2",
        r"joint_blocks\.(\d+)\.context_block\.attn\.qkv\.(.+)": r"diffusion.dit.block.\1.attn.context_qkv.\2",
        r"joint_blocks\.(\d+)\.context_block\.attn\.ln_q\.(.+)": r"diffusion.dit.block.\1.attn.norm_added_q.\2",
        r"joint_blocks\.(\d+)\.context_block\.attn\.ln_k\.(.+)": r"diffusion.dit.block.\1.attn.norm_added_k.\2",
        # Text MLP (ComfyUI: mlp.fc1/fc2)
        r"joint_blocks\.(\d+)\.context_block\.mlp\.fc1\.(.+)": r"diffusion.dit.block.\1.ff_context.geglu.\2",
        r"joint_blocks\.(\d+)\.context_block\.mlp\.fc2\.(.+)": r"diffusion.dit.block.\1.ff_context.linear.\2",
        # ComfyUI final layer (model.diffusion_model.final_layer.*)
        r"final_layer\.adaLN_modulation\.1\.(.+)": r"diffusion.dit.norm_out_modulation.\1",
        r"final_layer\.linear\.(.+)": r"diffusion.dit.proj_out.\1",
        # ComfyUI time embedding (model.diffusion_model.t_embedder.mlp.*)
        r"t_embedder\.mlp\.0\.(.+)": r"diffusion.dit.time_embed.linear1.\1",
        r"t_embedder\.mlp\.2\.(.+)": r"diffusion.dit.time_embed.linear2.\1",
        # ComfyUI pooled text embedding (model.diffusion_model.y_embedder.mlp.*)
        r"y_embedder\.mlp\.0\.(.+)": r"diffusion.dit.pooled_text_embed.linear1.\1",
        r"y_embedder\.mlp\.2\.(.+)": r"diffusion.dit.pooled_text_embed.linear2.\1",
        # ComfyUI patch embedding (model.diffusion_model.x_embedder.proj.*)
        r"x_embedder\.proj\.(.+)": r"diffusion.dit.patch_embed.proj.\1",
        # ComfyUI position embedding (model.diffusion_model.pos_embed)
        r"pos_embed$": r"diffusion.dit.pos_embed",
    }

    # Wan DiT tensor mappings
    # Matches ComfyUI-repackaged naming (model.diffusion_model.* prefix stripped)
    DIT_WAN_MAP = {
        # Time embedding MLP
        r"time_embedding\.0\.(.+)": r"diffusion_model.time_embedding.0.\1",
        r"time_embedding\.2\.(.+)": r"diffusion_model.time_embedding.2.\1",
        # Time projection (extra layer in Wan)
        r"time_projection\.1\.(.+)": r"diffusion_model.time_projection.1.\1",
        # Patch embedding (3D conv: [hidden, in_ch, 1, 2, 2])
        r"patch_embedding\.(.+)": r"diffusion_model.patch_embedding.\1",
        # Text embedding projection (2-layer MLP)
        r"text_embedding\.0\.(.+)": r"diffusion_model.text_embedding.0.\1",
        r"text_embedding\.2\.(.+)": r"diffusion_model.text_embedding.2.\1",
        # Cross-attention blocks - self attention
        r"blocks\.(\d+)\.self_attn\.q\.(.+)": r"diffusion_model.blocks.\1.self_attn.q.\2",
        r"blocks\.(\d+)\.self_attn\.k\.(.+)": r"diffusion_model.blocks.\1.self_attn.k.\2",
        r"blocks\.(\d+)\.self_attn\.v\.(.+)": r"diffusion_model.blocks.\1.self_attn.v.\2",
        r"blocks\.(\d+)\.self_attn\.o\.(.+)": r"diffusion_model.blocks.\1.self_attn.o.\2",
        r"blocks\.(\d+)\.self_attn\.norm_q\.(.+)": r"diffusion_model.blocks.\1.self_attn.norm_q.\2",
        r"blocks\.(\d+)\.self_attn\.norm_k\.(.+)": r"diffusion_model.blocks.\1.self_attn.norm_k.\2",
        # Cross-attention blocks - cross attention
        r"blocks\.(\d+)\.cross_attn\.q\.(.+)": r"diffusion_model.blocks.\1.cross_attn.q.\2",
        r"blocks\.(\d+)\.cross_attn\.k\.(.+)": r"diffusion_model.blocks.\1.cross_attn.k.\2",
        r"blocks\.(\d+)\.cross_attn\.v\.(.+)": r"diffusion_model.blocks.\1.cross_attn.v.\2",
        r"blocks\.(\d+)\.cross_attn\.o\.(.+)": r"diffusion_model.blocks.\1.cross_attn.o.\2",
        r"blocks\.(\d+)\.cross_attn\.norm_q\.(.+)": r"diffusion_model.blocks.\1.cross_attn.norm_q.\2",
        r"blocks\.(\d+)\.cross_attn\.norm_k\.(.+)": r"diffusion_model.blocks.\1.cross_attn.norm_k.\2",
        # Cross-attention blocks - FFN and norms
        r"blocks\.(\d+)\.norm3\.(.+)": r"diffusion_model.blocks.\1.norm3.\2",
        r"blocks\.(\d+)\.ffn\.0\.(.+)": r"diffusion_model.blocks.\1.ffn.0.\2",
        r"blocks\.(\d+)\.ffn\.2\.(.+)": r"diffusion_model.blocks.\1.ffn.2.\2",
        # Per-block modulation (static tensor [1, 6, hidden])
        r"blocks\.(\d+)\.modulation": r"diffusion_model.blocks.\1.modulation",
        # Final layer (head)
        r"head\.head\.(.+)": r"diffusion_model.head.head.\1",
        r"head\.modulation": r"diffusion_model.head.modulation",
    }

    # PixArt-Sigma DiT tensor mappings
    # PixArt uses HuggingFace diffusers names directly (no prefix remapping needed)
    DIT_PIXART_MAP = {
        # AdaLN-Single: shared timestep embedding for all blocks
        r"adaln_single\.(.+)": r"adaln_single.\1",
        # Caption projection: T5 4096 → hidden_size (2-layer GELU MLP)
        r"caption_projection\.(.+)": r"caption_projection.\1",
        # Patch embedding and learned position embedding
        r"pos_embed\.proj\.(.+)": r"pos_embed.proj.\1",
        r"pos_embed\.pos_embed": r"pos_embed.pos_embed",
        # Transformer blocks (28 cross-attention DiT blocks)
        # Self-attention (attn1)
        r"transformer_blocks\.(\d+)\.attn1\.to_q\.(.+)": r"transformer_blocks.\1.attn1.to_q.\2",
        r"transformer_blocks\.(\d+)\.attn1\.to_k\.(.+)": r"transformer_blocks.\1.attn1.to_k.\2",
        r"transformer_blocks\.(\d+)\.attn1\.to_v\.(.+)": r"transformer_blocks.\1.attn1.to_v.\2",
        r"transformer_blocks\.(\d+)\.attn1\.to_out\.0\.(.+)": r"transformer_blocks.\1.attn1.to_out.0.\2",
        # Cross-attention (attn2): Q from image, K/V from text
        r"transformer_blocks\.(\d+)\.attn2\.to_q\.(.+)": r"transformer_blocks.\1.attn2.to_q.\2",
        r"transformer_blocks\.(\d+)\.attn2\.to_k\.(.+)": r"transformer_blocks.\1.attn2.to_k.\2",
        r"transformer_blocks\.(\d+)\.attn2\.to_v\.(.+)": r"transformer_blocks.\1.attn2.to_v.\2",
        r"transformer_blocks\.(\d+)\.attn2\.to_out\.0\.(.+)": r"transformer_blocks.\1.attn2.to_out.0.\2",
        # GEGLU FFN: ff.net.0.proj (fused gate+value), ff.net.2 (down projection)
        r"transformer_blocks\.(\d+)\.ff\.net\.0\.proj\.(.+)": r"transformer_blocks.\1.ff.net.0.proj.\2",
        r"transformer_blocks\.(\d+)\.ff\.net\.2\.(.+)": r"transformer_blocks.\1.ff.net.2.\2",
        # Per-block scale_shift_table: [6, hidden_size] additive modulation
        r"transformer_blocks\.(\d+)\.scale_shift_table": r"transformer_blocks.\1.scale_shift_table",
        # Layer norms (parameterless except weight)
        r"transformer_blocks\.(\d+)\.norm1\.(.+)": r"transformer_blocks.\1.norm1.\2",
        r"transformer_blocks\.(\d+)\.norm2\.(.+)": r"transformer_blocks.\1.norm2.\2",
        # Output
        r"norm_out\.(.+)": r"norm_out.\1",
        r"proj_out\.(.+)": r"proj_out.\1",
        # Top-level output scale_shift_table: [2, hidden_size] (final AdaLN modulation)
        r"scale_shift_table": r"scale_shift_table",
    }

    # HunyuanVideo DiT tensor mappings (HuggingFace diffusers → GGUF names for C++ loader)
    # HF model: hunyuanvideo-community/HunyuanVideo uses diffusers naming
    # C++ loader expects: img_in.*, double_blocks.*, single_blocks.*, etc.
    DIT_HUNYUAN_VIDEO_MAP = {
        # Patch embedding (HF: x_embedder.proj.weight/bias → img_in.proj.weight/bias)
        r"x_embedder\.proj\.(.+)": r"img_in.proj.\1",
        # Text embedding projection (HF: context_embedder.proj_in → txt_in.input_embedder)
        r"context_embedder\.proj_in\.(.+)": r"txt_in.input_embedder.\1",
        # Time embedding (HF: time_text_embed.timestep_embedder → time_in.mlp)
        r"time_text_embed\.timestep_embedder\.linear_1\.(.+)": r"time_in.mlp.0.\1",
        r"time_text_embed\.timestep_embedder\.linear_2\.(.+)": r"time_in.mlp.2.\1",
        # Guidance embedding (HF: time_text_embed.guidance_embedder → guidance_in.mlp)
        r"time_text_embed\.guidance_embedder\.linear_1\.(.+)": r"guidance_in.mlp.0.\1",
        r"time_text_embed\.guidance_embedder\.linear_2\.(.+)": r"guidance_in.mlp.2.\1",
        # Pooled text embedding (HF: time_text_embed.text_embedder → vector_in)
        r"time_text_embed\.text_embedder\.linear_1\.(.+)": r"vector_in.in_layer.\1",
        r"time_text_embed\.text_embedder\.linear_2\.(.+)": r"vector_in.out_layer.\1",
        # Double blocks (HF: transformer_blocks.{N} → double_blocks.{N})
        # Image attention (separate Q/K/V in HF; C++ handles both fused and separate)
        r"transformer_blocks\.(\d+)\.attn\.to_q\.(.+)": r"double_blocks.\1.img_attn.to_q.\2",
        r"transformer_blocks\.(\d+)\.attn\.to_k\.(.+)": r"double_blocks.\1.img_attn.to_k.\2",
        r"transformer_blocks\.(\d+)\.attn\.to_v\.(.+)": r"double_blocks.\1.img_attn.to_v.\2",
        r"transformer_blocks\.(\d+)\.attn\.to_out\.0\.(.+)": r"double_blocks.\1.img_attn.proj.\2",
        # Text attention (HF: add_q_proj/add_k_proj/add_v_proj → txt_attn)
        r"transformer_blocks\.(\d+)\.attn\.add_q_proj\.(.+)": r"double_blocks.\1.txt_attn.to_q.\2",
        r"transformer_blocks\.(\d+)\.attn\.add_k_proj\.(.+)": r"double_blocks.\1.txt_attn.to_k.\2",
        r"transformer_blocks\.(\d+)\.attn\.add_v_proj\.(.+)": r"double_blocks.\1.txt_attn.to_v.\2",
        r"transformer_blocks\.(\d+)\.attn\.to_add_out\.(.+)": r"double_blocks.\1.txt_attn.proj.\2",
        # QK norms - image (HF: norm_q/norm_k → img_attn.q_norm/k_norm)
        r"transformer_blocks\.(\d+)\.attn\.norm_q\.(.+)": r"double_blocks.\1.img_attn.q_norm.\2",
        r"transformer_blocks\.(\d+)\.attn\.norm_k\.(.+)": r"double_blocks.\1.img_attn.k_norm.\2",
        # QK norms - text (HF: norm_added_q/norm_added_k → txt_attn.q_norm/k_norm)
        r"transformer_blocks\.(\d+)\.attn\.norm_added_q\.(.+)": r"double_blocks.\1.txt_attn.q_norm.\2",
        r"transformer_blocks\.(\d+)\.attn\.norm_added_k\.(.+)": r"double_blocks.\1.txt_attn.k_norm.\2",
        # Image MLP (HF: ff.net.0.proj/ff.net.2 → img_mlp.0/2)
        r"transformer_blocks\.(\d+)\.ff\.net\.0\.proj\.(.+)": r"double_blocks.\1.img_mlp.0.\2",
        r"transformer_blocks\.(\d+)\.ff\.net\.2\.(.+)": r"double_blocks.\1.img_mlp.2.\2",
        # Text MLP (HF: ff_context.net.0.proj/ff_context.net.2 → txt_mlp.0/2)
        r"transformer_blocks\.(\d+)\.ff_context\.net\.0\.proj\.(.+)": r"double_blocks.\1.txt_mlp.0.\2",
        r"transformer_blocks\.(\d+)\.ff_context\.net\.2\.(.+)": r"double_blocks.\1.txt_mlp.2.\2",
        # Image modulation (HF: norm1.linear → img_mod.lin)
        r"transformer_blocks\.(\d+)\.norm1\.linear\.(.+)": r"double_blocks.\1.img_mod.lin.\2",
        # Text modulation (HF: norm1_context.linear → txt_mod.lin)
        r"transformer_blocks\.(\d+)\.norm1_context\.linear\.(.+)": r"double_blocks.\1.txt_mod.lin.\2",
        # Single blocks (HF: single_transformer_blocks.{N} → single_blocks.{N})
        # Separate Q/K/V attention (HF uses separate, not fused linear1)
        r"single_transformer_blocks\.(\d+)\.attn\.to_q\.(.+)": r"single_blocks.\1.attn.to_q.\2",
        r"single_transformer_blocks\.(\d+)\.attn\.to_k\.(.+)": r"single_blocks.\1.attn.to_k.\2",
        r"single_transformer_blocks\.(\d+)\.attn\.to_v\.(.+)": r"single_blocks.\1.attn.to_v.\2",
        # QK norms for single blocks
        r"single_transformer_blocks\.(\d+)\.attn\.norm_q\.(.+)": r"single_blocks.\1.q_norm.\2",
        r"single_transformer_blocks\.(\d+)\.attn\.norm_k\.(.+)": r"single_blocks.\1.k_norm.\2",
        # Single block output projection (proj_out)
        r"single_transformer_blocks\.(\d+)\.proj_out\.(.+)": r"single_blocks.\1.linear2.\2",
        # Single block MLP projection (proj_mlp)
        r"single_transformer_blocks\.(\d+)\.proj_mlp\.(.+)": r"single_blocks.\1.proj_mlp.\2",
        # Single block norm + modulation
        r"single_transformer_blocks\.(\d+)\.norm\.linear\.(.+)": r"single_blocks.\1.modulation.lin.\2",
        # Token refiner (HF: context_embedder.token_refiner → txt_in.individual_token_refiner)
        r"context_embedder\.token_refiner\.refiner_blocks\.(\d+)\.attn\.to_q\.(.+)": r"txt_in.individual_token_refiner.blocks.\1.self_attn.to_q.\2",
        r"context_embedder\.token_refiner\.refiner_blocks\.(\d+)\.attn\.to_k\.(.+)": r"txt_in.individual_token_refiner.blocks.\1.self_attn.to_k.\2",
        r"context_embedder\.token_refiner\.refiner_blocks\.(\d+)\.attn\.to_v\.(.+)": r"txt_in.individual_token_refiner.blocks.\1.self_attn.to_v.\2",
        r"context_embedder\.token_refiner\.refiner_blocks\.(\d+)\.attn\.to_out\.0\.(.+)": r"txt_in.individual_token_refiner.blocks.\1.self_attn.proj.\2",
        r"context_embedder\.token_refiner\.refiner_blocks\.(\d+)\.ff\.net\.0\.proj\.(.+)": r"txt_in.individual_token_refiner.blocks.\1.mlp.0.\2",
        r"context_embedder\.token_refiner\.refiner_blocks\.(\d+)\.ff\.net\.2\.(.+)": r"txt_in.individual_token_refiner.blocks.\1.mlp.2.\2",
        r"context_embedder\.token_refiner\.refiner_blocks\.(\d+)\.norm1\.(.+)": r"txt_in.individual_token_refiner.blocks.\1.norm1.\2",
        r"context_embedder\.token_refiner\.refiner_blocks\.(\d+)\.norm2\.(.+)": r"txt_in.individual_token_refiner.blocks.\1.norm2.\2",
        r"context_embedder\.token_refiner\.refiner_blocks\.(\d+)\.norm_out\.linear\.(.+)": r"txt_in.individual_token_refiner.blocks.\1.adaLN_modulation.1.\2",
        # Token refiner timestep embedding (HF: context_embedder.time_text_embed → txt_in.t_embedder)
        r"context_embedder\.time_text_embed\.timestep_embedder\.linear_1\.(.+)": r"txt_in.t_embedder.mlp.0.\1",
        r"context_embedder\.time_text_embed\.timestep_embedder\.linear_2\.(.+)": r"txt_in.t_embedder.mlp.2.\1",
        # Token refiner text embedding (HF: context_embedder.time_text_embed.text_embedder)
        r"context_embedder\.time_text_embed\.text_embedder\.linear_1\.(.+)": r"txt_in.text_embedder.linear_1.\1",
        r"context_embedder\.time_text_embed\.text_embedder\.linear_2\.(.+)": r"txt_in.text_embedder.linear_2.\1",
        # Final layer (HF: norm_out.linear → adaLN modulation, proj_out → linear)
        r"norm_out\.linear\.(.+)": r"final_layer.adaLN_modulation.1.\1",
        r"proj_out\.(.+)": r"final_layer.linear.\1",
        # Also support identity passthrough for already-converted Tencent naming
        r"img_in\.(.+)": r"img_in.\1",
        r"txt_in\.(.+)": r"txt_in.\1",
        r"time_in\.(.+)": r"time_in.\1",
        r"guidance_in\.(.+)": r"guidance_in.\1",
        r"vector_in\.(.+)": r"vector_in.\1",
        r"double_blocks\.(.+)": r"double_blocks.\1",
        r"single_blocks\.(.+)": r"single_blocks.\1",
        r"final_layer\.(.+)": r"final_layer.\1",
        r"individual_token_refiner\.(.+)": r"individual_token_refiner.\1",
    }

    # Hunyuan-DiT tensor mappings (identity mapping — store with Tencent/diffusers names)
    DIT_LTX_VIDEO_MAP = {
        # AdaLN-Single: shared timestep modulation
        r"adaln_single\.(.+)": r"adaln_single.\1",
        # Caption projection (T5 4096 → 2048, 2-layer MLP)
        r"caption_projection\.(.+)": r"caption_projection.\1",
        # Input/output projections (128 ↔ 2048)
        r"proj_in\.(.+)": r"proj_in.\1",
        r"proj_out\.(.+)": r"proj_out.\1",
        # Transformer blocks
        r"transformer_blocks\.(.+)": r"transformer_blocks.\1",
        # Final normalization
        r"norm_out\.(.+)": r"norm_out.\1",
    }

    # =====================================================================
    # LTX-2.5 DiT tensor mappings  (Diffusers module names -> ORIGINAL
    # Lightricks names).  See also ltx2_keep_f32 / ltx2_build_config_kv.
    #
    # NOT an identity map, unlike Krea-2. src/llama-ltx2.cpp resolves
    # every weight by the name the ORIGINAL LTX-2.x export uses, which is what
    # both community GGUFs carry, and the diffusers port renamed fourteen
    # module families on the way in. The rules below are exactly the difference
    # between ~/models/ltx25/diffusers (4091 transformer + 262 connector
    # tensors) and LTX-2.5-Distilled-Q4_K_M.gguf (4349 tensors); see
    # tests/test_convert_ltx2.py, which asserts the emitted name set EQUALS the
    # community file's -- the loader both looks names up and refuses any tensor
    # it did not claim, so a superset is as fatal as a subset.
    #
    # Two source directories feed this map: `transformer/` and the sibling
    # `connectors/` (LTX2TextConnectors), which the community GGUF bundles into
    # the same file as `{video,audio}_embeddings_connector.*`.
    #
    # Families are spelled out rather than caught by `(.+)` so that an unknown
    # tensor returns None and is reported, instead of being copied through.
    DIT_LTX2_MAP = {
        # --- renamed top-level modules ----------------------------------
        # patch embed: diffusers `proj_in` is the original `patchify_proj`
        r"^proj_in\.(weight|bias)$":       r"patchify_proj.\1",
        r"^audio_proj_in\.(weight|bias)$": r"audio_patchify_proj.\1",
        # the four timestep/prompt adaLN embedders; in the original every
        # such module is spelled `<x>_adaln_single`
        r"^time_embed\.(emb\.timestep_embedder\.linear_[12]|linear)\.(weight|bias)$":
            r"adaln_single.\1.\2",
        r"^audio_time_embed\.(emb\.timestep_embedder\.linear_[12]|linear)\.(weight|bias)$":
            r"audio_adaln_single.\1.\2",
        r"^prompt_adaln\.(emb\.timestep_embedder\.linear_[12]|linear)\.(weight|bias)$":
            r"prompt_adaln_single.\1.\2",
        r"^audio_prompt_adaln\.(emb\.timestep_embedder\.linear_[12]|linear)\.(weight|bias)$":
            r"audio_prompt_adaln_single.\1.\2",
        # the four audio<->video cross-attention modulation embedders
        r"^av_cross_attn_video_scale_shift\.(emb\.timestep_embedder\.linear_[12]|linear)\.(weight|bias)$":
            r"av_ca_video_scale_shift_adaln_single.\1.\2",
        r"^av_cross_attn_audio_scale_shift\.(emb\.timestep_embedder\.linear_[12]|linear)\.(weight|bias)$":
            r"av_ca_audio_scale_shift_adaln_single.\1.\2",
        r"^av_cross_attn_video_a2v_gate\.(emb\.timestep_embedder\.linear_[12]|linear)\.(weight|bias)$":
            r"av_ca_a2v_gate_adaln_single.\1.\2",
        r"^av_cross_attn_audio_v2a_gate\.(emb\.timestep_embedder\.linear_[12]|linear)\.(weight|bias)$":
            r"av_ca_v2a_gate_adaln_single.\1.\2",
        # --- unchanged top-level tensors --------------------------------
        r"^(audio_)?proj_out\.(weight|bias)$":  r"\g<0>",
        r"^(audio_)?scale_shift_table$":        r"\g<0>",
        r"^keyframes_abs_pos_embedding$":       r"\g<0>",
        # --- the 48 audio+video blocks ----------------------------------
        # q/k norms: diffusers `norm_q`/`norm_k`, original `q_norm`/`k_norm`.
        # The identity rule that follows deliberately lists only the projection
        # weights, so these are the only rule that can match a norm.
        r"^transformer_blocks\.(\d+)\.(attn1|attn2|audio_attn1|audio_attn2"
        r"|audio_to_video_attn|video_to_audio_attn)\.norm_(q|k)\.weight$":
            r"transformer_blocks.\1.\2.\3_norm.weight",
        r"^transformer_blocks\.(\d+)\.(attn1|attn2|audio_attn1|audio_attn2"
        r"|audio_to_video_attn|video_to_audio_attn)\."
        r"(to_q|to_k|to_v|to_out\.0|to_gate_logits)\.(weight|bias)$": r"\g<0>",
        r"^transformer_blocks\.\d+\.(audio_)?ff\.net\.(0\.proj|2)\.(weight|bias)$": r"\g<0>",
        # the four per-block modulation tables; the a2v pair is reordered
        r"^transformer_blocks\.\d+\.(audio_)?(prompt_)?scale_shift_table$": r"\g<0>",
        r"^transformer_blocks\.(\d+)\.video_a2v_cross_attn_scale_shift_table$":
            r"transformer_blocks.\1.scale_shift_table_a2v_ca_video",
        r"^transformer_blocks\.(\d+)\.audio_a2v_cross_attn_scale_shift_table$":
            r"transformer_blocks.\1.scale_shift_table_a2v_ca_audio",
        # --- the two text connectors ------------------------------------
        # `<m>_connector.transformer_blocks.N` -> `<m>_embeddings_connector.
        # transformer_1d_blocks.N`, and the same norm_q/norm_k swap.
        r"^(video|audio)_connector\.learnable_registers$":
            r"\1_embeddings_connector.learnable_registers",
        r"^(video|audio)_connector\.transformer_blocks\.(\d+)\.attn1\.norm_(q|k)\.weight$":
            r"\1_embeddings_connector.transformer_1d_blocks.\2.attn1.\3_norm.weight",
        r"^(video|audio)_connector\.transformer_blocks\.(\d+)\.attn1\."
        r"(to_q|to_k|to_v|to_out\.0|to_gate_logits)\.(weight|bias)$":
            r"\1_embeddings_connector.transformer_1d_blocks.\2.attn1.\3.\4",
        r"^(video|audio)_connector\.transformer_blocks\.(\d+)\.ff\.net\."
        r"(0\.proj|2)\.(weight|bias)$":
            r"\1_embeddings_connector.transformer_1d_blocks.\2.ff.net.\3.\4",
    }

    # LTX-2.5 source tensors deliberately NOT written to the DiT GGUF.
    #
    # `{video,audio}_text_proj_in.*`: the caption projections, [3840*49 -> 4096]
    # and [3840*49 -> 2048], 4.6 GB of the connectors' 6.3 GB. They run on the
    # TEXT-ENCODER side in llama (~/models/ltx25/text_encoders is a
    # `gemma4-12b-WITH-PROJ` checkpoint, and gguf/ltx2-text-encoder-bf16.gguf is
    # built from it), which is why neither community DiT GGUF carries them --
    # and the loader rejects any tensor it cannot claim, so shipping them here
    # would make the file unloadable.
    DIT_LTX2_IGNORE: tuple[str, ...] = (
        r"^(video|audio)_text_proj_in\.(weight|bias)$",
    )

    DIT_HUNYUAN_DIT_MAP = {
        # Time embedding (2-layer MLP with SiLU)
        r"time_extra_emb\.(.+)": r"time_extra_emb.\1",
        # T5 text projection MLP (mT5-XL 2048 → 1024)
        r"mlp_t5\.(.+)": r"mlp_t5.\1",
        # Learnable text embedding padding [333, 1024]
        r"text_embedding_padding": r"text_embedding_padding",
        # Attention pooler for T5 features
        r"pooler\.(.+)": r"pooler.\1",
        # Extra embedder (pooled text → conditioning) — handled via time_extra_emb
        r"extra_embedder\.(.+)": r"extra_embedder.\1",
        # Patch embedding
        r"x_embedder\.(.+)": r"x_embedder.\1",
        # Transformer blocks (40 encoder-decoder blocks with skip connections)
        r"blocks\.(.+)": r"blocks.\1",
        # Final layer (AdaLN modulation + linear projection)
        r"final_layer\.(.+)": r"final_layer.\1",
    }

    # Lumina-Image 2.0 DiT tensor mappings (identity mapping — store with original names)
    DIT_LUMINA2_MAP = {
        # Timestep embedding (2-layer MLP)
        r"time_caption_embed\.timestep_embedder\.(.+)": r"time_caption_embed.timestep_embedder.\1",
        # Caption embedder (RMSNorm + Linear projection)
        r"time_caption_embed\.caption_embedder\.(.+)": r"time_caption_embed.caption_embedder.\1",
        # Patch embedding (Conv2d)
        r"x_embedder\.(.+)": r"x_embedder.\1",
        # Context refiner blocks (text-only, no modulation)
        r"context_refiner\.(.+)": r"context_refiner.\1",
        # Noise refiner blocks (image-only, with modulation)
        r"noise_refiner\.(.+)": r"noise_refiner.\1",
        # Main transformer layers (joint text+image, with modulation)
        r"layers\.(.+)": r"layers.\1",
        # Output normalization and projection
        r"norm_out\.(.+)": r"norm_out.\1",
    }

    # Mochi DiT tensor mappings (HuggingFace diffusers → GGUF names for C++ loader)
    # HF model: genmo/mochi-1-preview uses diffusers naming with transformer_blocks
    # C++ loader expects: t_embedder, x_embedder, blocks.{N}.attn.*, final_layer.*
    DIT_MOCHI_MAP = {
        # Timestep embedding (HF: time_embed.timestep_embedder.linear_1/2)
        r"time_embed\.timestep_embedder\.linear_1\.(.+)": r"t_embedder.mlp.0.\1",
        r"time_embed\.timestep_embedder\.linear_2\.(.+)": r"t_embedder.mlp.2.\1",
        # Patch embedding (HF: patch_embed.proj.weight/bias)
        r"patch_embed\.proj\.(.+)": r"x_embedder.\1",
        # T5 → text_dim projection (HF: time_embed.caption_proj)
        r"time_embed\.caption_proj\.(.+)": r"t5_y_embedder.\1",
        # T5 attention pooler (HF: time_embed.pooler.to_q/to_kv/to_out)
        r"time_embed\.pooler\.to_q\.(.+)": r"t5_yproj.to_q.\1",
        r"time_embed\.pooler\.to_kv\.(.+)": r"t5_yproj.to_kv.\1",
        r"time_embed\.pooler\.to_out\.(.+)": r"t5_yproj.to_out.\1",
        # Learned per-head 3D RoPE frequencies (same name in both)
        r"pos_frequencies": r"pos_frequencies",
        # Asymmetric blocks (HF: transformer_blocks.{N}.attn1.* → blocks.{N}.attn.*)
        # Visual stream attention (separate Q/K/V in HF)
        r"transformer_blocks\.(\d+)\.attn1\.to_q\.(.+)": r"blocks.\1.attn.q_x.\2",
        r"transformer_blocks\.(\d+)\.attn1\.to_k\.(.+)": r"blocks.\1.attn.k_x.\2",
        r"transformer_blocks\.(\d+)\.attn1\.to_v\.(.+)": r"blocks.\1.attn.v_x.\2",
        r"transformer_blocks\.(\d+)\.attn1\.to_out\.0\.(.+)": r"blocks.\1.attn.proj_x.\2",
        # Text stream attention (HF: add_q_proj/add_k_proj/add_v_proj)
        r"transformer_blocks\.(\d+)\.attn1\.add_q_proj\.(.+)": r"blocks.\1.attn.q_y.\2",
        r"transformer_blocks\.(\d+)\.attn1\.add_k_proj\.(.+)": r"blocks.\1.attn.k_y.\2",
        r"transformer_blocks\.(\d+)\.attn1\.add_v_proj\.(.+)": r"blocks.\1.attn.v_y.\2",
        r"transformer_blocks\.(\d+)\.attn1\.to_add_out\.(.+)": r"blocks.\1.attn.proj_y.\2",
        # QK norms (visual)
        r"transformer_blocks\.(\d+)\.attn1\.norm_q\.(.+)": r"blocks.\1.attn.q_norm_x.\2",
        r"transformer_blocks\.(\d+)\.attn1\.norm_k\.(.+)": r"blocks.\1.attn.k_norm_x.\2",
        # QK norms (text)
        r"transformer_blocks\.(\d+)\.attn1\.norm_added_q\.(.+)": r"blocks.\1.attn.q_norm_y.\2",
        r"transformer_blocks\.(\d+)\.attn1\.norm_added_k\.(.+)": r"blocks.\1.attn.k_norm_y.\2",
        # Modulation (HF: norm1.linear → visual, norm1_context.linear → text)
        r"transformer_blocks\.(\d+)\.norm1\.linear\.(.+)": r"blocks.\1.mod_x.\2",
        r"transformer_blocks\.(\d+)\.norm1_context\.linear\.(.+)": r"blocks.\1.mod_y.\2",
        # Last block has norm1_context.linear_1 instead of linear (different shape)
        r"transformer_blocks\.(\d+)\.norm1_context\.linear_1\.(.+)": r"blocks.\1.mod_y.\2",
        # Visual FFN (SwiGLU: ff.net.0.proj = fused gate+proj w1, ff.net.2 = down w2)
        r"transformer_blocks\.(\d+)\.ff\.net\.0\.proj\.(.+)": r"blocks.\1.mlp_x.w1.\2",
        r"transformer_blocks\.(\d+)\.ff\.net\.2\.(.+)": r"blocks.\1.mlp_x.w2.\2",
        # Text FFN
        r"transformer_blocks\.(\d+)\.ff_context\.net\.0\.proj\.(.+)": r"blocks.\1.mlp_y.w1.\2",
        r"transformer_blocks\.(\d+)\.ff_context\.net\.2\.(.+)": r"blocks.\1.mlp_y.w2.\2",
        # Final output layer (HF: norm_out.linear → adaln mod, proj_out → linear)
        r"norm_out\.linear\.(.+)": r"final_layer.mod.\1",
        r"proj_out\.(.+)": r"final_layer.linear.\1",
        # Also support identity passthrough for already-converted Genmo naming
        r"t_embedder\.(.+)": r"t_embedder.\1",
        r"x_embedder\.(.+)": r"x_embedder.\1",
        r"t5_y_embedder\.(.+)": r"t5_y_embedder.\1",
        r"t5_yproj\.(.+)": r"t5_yproj.\1",
        r"blocks\.(.+)": r"blocks.\1",
        r"final_layer\.(.+)": r"final_layer.\1",
    }

    # Qwen-Image MMDiT tensor mappings (identity mapping — store with original names)
    DIT_QWEN_IMAGE_MAP = {
        # Patch embedding (img_in)
        r"img_in\.(.+)": r"diffusion.dit.img_in.\1",
        # Text embedding (txt_in)
        r"txt_in\.(.+)": r"diffusion.dit.txt_in.\1",
        # Time + text embedder
        r"time_text_embed\.timestep_embedder\.(.+)": r"diffusion.dit.time_text_embed.timestep_embedder.\1",
        r"time_text_embed\.text_embedder\.(.+)": r"diffusion.dit.time_text_embed.text_embedder.\1",
        # Text norm
        r"txt_norm\.(.+)": r"diffusion.dit.txt_norm.\1",
        # Output projection and norm
        r"proj_out\.(.+)": r"diffusion.dit.proj_out.\1",
        r"norm_out\.linear\.(.+)": r"diffusion.dit.norm_out.linear.\1",
        # Transformer blocks
        r"transformer_blocks\.(.+)": r"diffusion.dit.transformer_blocks.\1",
    }

    # Chroma DiT tensor mappings (FLUX base + ChromaApproximator distilled guidance layer)
    # Supports both FLUX-original naming and HF diffusers naming
    # GGUF output names match C++ loader expectations (bare names with get_tensor fallback)
    DIT_CHROMA_MAP = {
        # === FLUX-original naming (e.g., from BFL checkpoint) ===
        # Top-level embeddings
        r"x_embedder\.proj\.(.+)": r"img_in.\1",
        r"time_in\.in_layer\.(.+)": r"diffusion.dit.time_embed.mlp.0.\1",
        r"time_in\.out_layer\.(.+)": r"diffusion.dit.time_embed.mlp.2.\1",
        r"vector_in\.in_layer\.(.+)": r"vector_in.in_layer.\1",
        r"vector_in\.out_layer\.(.+)": r"vector_in.out_layer.\1",
        r"guidance_in\.in_layer\.(.+)": r"diffusion.dit.guidance_embed.mlp.0.\1",
        r"guidance_in\.out_layer\.(.+)": r"diffusion.dit.guidance_embed.mlp.2.\1",
        r"txt_in\.(.+)": r"txt_in.\1",
        # Double blocks (fused QKV)
        r"double_blocks\.(\d+)\.img_attn\.qkv\.(.+)": r"double_blocks.\1.img_attn.qkv.\2",
        r"double_blocks\.(\d+)\.img_attn\.norm\.query_norm\.(.+)": r"double_blocks.\1.img_attn.norm.query_norm.\2",
        r"double_blocks\.(\d+)\.img_attn\.norm\.key_norm\.(.+)": r"double_blocks.\1.img_attn.norm.key_norm.\2",
        r"double_blocks\.(\d+)\.img_attn\.proj\.(.+)": r"double_blocks.\1.img_attn.proj.\2",
        r"double_blocks\.(\d+)\.img_mlp\.0\.(.+)": r"double_blocks.\1.img_mlp.0.\2",
        r"double_blocks\.(\d+)\.img_mlp\.2\.(.+)": r"double_blocks.\1.img_mlp.2.\2",
        r"double_blocks\.(\d+)\.img_mod\.lin\.(.+)": r"double_blocks.\1.img_mod.lin.\2",
        r"double_blocks\.(\d+)\.txt_attn\.qkv\.(.+)": r"double_blocks.\1.txt_attn.qkv.\2",
        r"double_blocks\.(\d+)\.txt_attn\.norm\.query_norm\.(.+)": r"double_blocks.\1.txt_attn.norm.query_norm.\2",
        r"double_blocks\.(\d+)\.txt_attn\.norm\.key_norm\.(.+)": r"double_blocks.\1.txt_attn.norm.key_norm.\2",
        r"double_blocks\.(\d+)\.txt_attn\.proj\.(.+)": r"double_blocks.\1.txt_attn.proj.\2",
        r"double_blocks\.(\d+)\.txt_mlp\.0\.(.+)": r"double_blocks.\1.txt_mlp.0.\2",
        r"double_blocks\.(\d+)\.txt_mlp\.2\.(.+)": r"double_blocks.\1.txt_mlp.2.\2",
        r"double_blocks\.(\d+)\.txt_mod\.lin\.(.+)": r"double_blocks.\1.txt_mod.lin.\2",
        # Single blocks (fused QKV+MLP)
        r"single_blocks\.(\d+)\.linear1\.(.+)": r"single_blocks.\1.linear1.\2",
        r"single_blocks\.(\d+)\.linear2\.(.+)": r"single_blocks.\1.linear2.\2",
        r"single_blocks\.(\d+)\.norm\.(.+)": r"single_blocks.\1.norm.\2",
        r"single_blocks\.(\d+)\.modulation\.lin\.(.+)": r"single_blocks.\1.modulation.lin.\2",
        # Final layer
        r"final_layer\.linear\.(.+)": r"diffusion.dit.final_layer.linear.\1",
        r"final_layer\.adaLN_modulation\.1\.(.+)": r"diffusion.dit.final_layer.adaLN_modulation.1.\1",

        # === HF Diffusers naming (e.g., from HuggingFace Chroma/FLUX) ===
        # Top-level embeddings
        r"context_embedder\.(.+)": r"txt_in.\1",
        r"proj_out\.(.+)": r"proj_out.\1",
        # Double blocks - image attention (separate Q/K/V)
        r"transformer_blocks\.(\d+)\.attn\.to_q\.(.+)": r"double_blocks.\1.img_attn.to_q.\2",
        r"transformer_blocks\.(\d+)\.attn\.to_k\.(.+)": r"double_blocks.\1.img_attn.to_k.\2",
        r"transformer_blocks\.(\d+)\.attn\.to_v\.(.+)": r"double_blocks.\1.img_attn.to_v.\2",
        r"transformer_blocks\.(\d+)\.attn\.norm_q\.weight": r"double_blocks.\1.img_attn.norm.query_norm.scale",
        r"transformer_blocks\.(\d+)\.attn\.norm_k\.weight": r"double_blocks.\1.img_attn.norm.key_norm.scale",
        r"transformer_blocks\.(\d+)\.attn\.to_out\.0\.(.+)": r"double_blocks.\1.img_attn.proj.\2",
        # Double blocks - image MLP
        r"transformer_blocks\.(\d+)\.ff\.net\.0\.proj\.(.+)": r"double_blocks.\1.img_mlp.0.\2",
        r"transformer_blocks\.(\d+)\.ff\.net\.2\.(.+)": r"double_blocks.\1.img_mlp.2.\2",
        # Double blocks - text attention (separate Q/K/V)
        r"transformer_blocks\.(\d+)\.attn\.add_q_proj\.(.+)": r"double_blocks.\1.txt_attn.to_q.\2",
        r"transformer_blocks\.(\d+)\.attn\.add_k_proj\.(.+)": r"double_blocks.\1.txt_attn.to_k.\2",
        r"transformer_blocks\.(\d+)\.attn\.add_v_proj\.(.+)": r"double_blocks.\1.txt_attn.to_v.\2",
        r"transformer_blocks\.(\d+)\.attn\.norm_added_q\.weight": r"double_blocks.\1.txt_attn.norm.query_norm.scale",
        r"transformer_blocks\.(\d+)\.attn\.norm_added_k\.weight": r"double_blocks.\1.txt_attn.norm.key_norm.scale",
        r"transformer_blocks\.(\d+)\.attn\.to_add_out\.(.+)": r"double_blocks.\1.txt_attn.proj.\2",
        # Double blocks - text MLP
        r"transformer_blocks\.(\d+)\.ff_context\.net\.0\.proj\.(.+)": r"double_blocks.\1.txt_mlp.0.\2",
        r"transformer_blocks\.(\d+)\.ff_context\.net\.2\.(.+)": r"double_blocks.\1.txt_mlp.2.\2",
        # Double blocks - modulation (FLUX HF has norm1.linear, Chroma has none)
        r"transformer_blocks\.(\d+)\.norm1\.linear\.(.+)": r"double_blocks.\1.img_mod.lin.\2",
        r"transformer_blocks\.(\d+)\.norm1_context\.linear\.(.+)": r"double_blocks.\1.txt_mod.lin.\2",
        # Single blocks - separate Q/K/V + proj_mlp
        r"single_transformer_blocks\.(\d+)\.attn\.to_q\.(.+)": r"single_blocks.\1.attn.to_q.\2",
        r"single_transformer_blocks\.(\d+)\.attn\.to_k\.(.+)": r"single_blocks.\1.attn.to_k.\2",
        r"single_transformer_blocks\.(\d+)\.attn\.to_v\.(.+)": r"single_blocks.\1.attn.to_v.\2",
        r"single_transformer_blocks\.(\d+)\.attn\.norm_q\.weight": r"single_blocks.\1.norm.query_norm.scale",
        r"single_transformer_blocks\.(\d+)\.attn\.norm_k\.weight": r"single_blocks.\1.norm.key_norm.scale",
        r"single_transformer_blocks\.(\d+)\.proj_mlp\.(.+)": r"single_blocks.\1.proj_mlp.\2",
        r"single_transformer_blocks\.(\d+)\.proj_out\.(.+)": r"single_blocks.\1.linear2.\2",
        # Single blocks - modulation (FLUX HF has norm.linear, Chroma has none)
        r"single_transformer_blocks\.(\d+)\.norm\.linear\.(.+)": r"single_blocks.\1.modulation.lin.\2",
        # ChromaApproximator distilled guidance layer
        # FLUX-original naming
        r"distilled_guidance_layer\.in_proj\.(.+)": r"distilled_guidance_layer.in_proj.\1",
        r"distilled_guidance_layer\.out_proj\.(.+)": r"distilled_guidance_layer.out_proj.\1",
        # HF naming: linear_1/linear_2 (underscore), norms separate from layers
        r"distilled_guidance_layer\.layers\.(\d+)\.linear_1\.(.+)": r"distilled_guidance_layer.layers.\1.linear1.\2",
        r"distilled_guidance_layer\.layers\.(\d+)\.linear_2\.(.+)": r"distilled_guidance_layer.layers.\1.linear2.\2",
        r"distilled_guidance_layer\.norms\.(\d+)\.(.+)": r"distilled_guidance_layer.layers.\1.norm.\2",
        # FLUX-original naming for distilled_guidance_layer.layers (pass through)
        r"distilled_guidance_layer\.layers\.(\d+)\.linear1\.(.+)": r"distilled_guidance_layer.layers.\1.linear1.\2",
        r"distilled_guidance_layer\.layers\.(\d+)\.linear2\.(.+)": r"distilled_guidance_layer.layers.\1.linear2.\2",
        r"distilled_guidance_layer\.layers\.(\d+)\.norm\.(.+)": r"distilled_guidance_layer.layers.\1.norm.\2",
        # HF x_embedder (no .proj. subpath, direct weight/bias)
        r"x_embedder\.weight": r"img_in.weight",
        r"x_embedder\.bias": r"img_in.bias",
    }

    # Z-Image S3-DiT tensor mappings (identity mapping — store with original names)
    DIT_Z_IMAGE_MAP = {
        # Patch embedding (HF: all_x_embedder.{res}.* → x_embedder.*)
        r"all_x_embedder\.[^.]+\.(.+)": r"diffusion.dit.x_embedder.\1",
        r"x_embedder\.(.+)": r"diffusion.dit.x_embedder.\1",
        # Time embedding MLP
        r"t_embedder\.(.+)": r"diffusion.dit.t_embedder.\1",
        # Caption embedding (RMSNorm + Linear)
        r"cap_embedder\.(.+)": r"diffusion.dit.cap_embedder.\1",
        # Padding tokens
        r"cap_pad_token": r"diffusion.dit.cap_pad_token",
        r"x_pad_token": r"diffusion.dit.x_pad_token",
        # Main transformer layers (HF uses adaLN_modulation, keep as-is)
        r"layers\.(.+)": r"diffusion.dit.layers.\1",
        # Noise refiner blocks
        r"noise_refiner\.(.+)": r"diffusion.dit.noise_refiner.\1",
        # Context refiner blocks
        r"context_refiner\.(.+)": r"diffusion.dit.context_refiner.\1",
        # Final output layer (HF: all_final_layer.{res}.* → final_layer.*)
        r"all_final_layer\.[^.]+\.(.+)": r"diffusion.dit.final_layer.\1",
        r"final_layer\.(.+)": r"diffusion.dit.final_layer.\1",
    }

    # Krea-2-Turbo DiT tensor mappings.
    #
    # IDENTITY MAP. The Krea-2-Turbo mirror ships ORIGINAL-KREA tensor names
    # (`first`, `blocks.N.attn.wq`, `last.linear`, `txtfusion`, `txtmlp`), not the
    # diffusers module names, and the llama loader looks them up verbatim --
    # so every family below maps to itself (`\g<0>`). The value of spelling the
    # families out instead of using a catch-all `(.+) -> \1` is coverage: a tensor
    # this map does not know about returns None and is reported as unmapped rather
    # than being copied through blindly. See tests/test_convert_krea2.py.
    #
    # Two conversion-time transforms accompany this map (krea2_transform_tensor):
    # the zero-centered RMSNorm `+1` bake and the AdaLN table reshape.
    DIT_KREA2_MAP = {
        # --- top level ---
        r"^first\.(weight|bias)$": r"\g<0>",                    # patch embed 64 -> 6144
        r"^tmlp\.[02]\.(weight|bias)$": r"\g<0>",               # timestep MLP 256 -> 6144
        r"^tproj\.1\.(weight|bias)$": r"\g<0>",                 # shared 6-way AdaLN proj 6144 -> 36864
        r"^txtmlp\.0\.scale$": r"\g<0>",                      # text projection RMSNorm
        r"^txtmlp\.[13]\.(weight|bias)$": r"\g<0>",             # text projection 2560 -> 6144 -> 6144
        r"^last\.norm\.scale$": r"\g<0>",
        r"^last\.modulation\.lin$": r"\g<0>",                   # final AdaLN table [2, 6144]
        r"^last\.(down|up)\.weight$": r"\g<0>",                 # mirror-only final refine (see below)
        r"^last\.linear\.(weight|bias)$": r"\g<0>",             # output proj 6144 -> 64
        # --- 28 single-stream DiT blocks ---
        r"^blocks\.\d+\.(prenorm|postnorm)\.scale$": r"\g<0>",
        r"^blocks\.\d+\.mod\.lin$": r"\g<0>",                 # AdaLN table; [36864] -> [6, 6144] below
        r"^blocks\.\d+\.attn\.(wq|wk|wv|wo|gate)\.weight$": r"\g<0>",
        r"^blocks\.\d+\.attn\.qknorm\.(qnorm|knorm)\.scale$": r"\g<0>",
        r"^blocks\.\d+\.mlp\.(gate|up|down)\.weight$": r"\g<0>",
        # --- text-fusion refiner (2 layerwise + 2 token blocks + projector) ---
        r"^txtfusion\.(layerwise|refiner)_blocks\.\d+\.(prenorm|postnorm)\.scale$": r"\g<0>",
        r"^txtfusion\.(layerwise|refiner)_blocks\.\d+\.attn\.(wq|wk|wv|wo|gate)\.weight$": r"\g<0>",
        r"^txtfusion\.(layerwise|refiner)_blocks\.\d+\.attn\.qknorm\.(qnorm|knorm)\.scale$": r"\g<0>",
        r"^txtfusion\.(layerwise|refiner)_blocks\.\d+\.mlp\.(gate|up|down)\.weight$": r"\g<0>",
        r"^txtfusion\.projector\.weight$": r"\g<0>",            # Linear(12 -> 1), collapses the tap axis
    }

    # Krea-2-Turbo tensors deliberately NOT written to the GGUF. Empty: all 432
    # mirror tensors are converted, including `last.down`/`last.up`, which the
    # official diffusers port omits -- they are carried so the BF16 build can
    # decide by reference-parity diff whether the final head uses them.
    DIT_KREA2_IGNORE: tuple[str, ...] = ()

    # Sana DiT tensor mappings (GLUMBConv FFN, linear attention, per-block scale/shift table)
    DIT_SANA_MAP = {
        # Patch embed
        r"patch_embed\.proj\.(.+)": r"diffusion.dit.img_in.\1",
        # Caption projection
        r"caption_projection\.linear_1\.(.+)": r"diffusion.dit.txt_in.0.\1",
        r"caption_projection\.linear_2\.(.+)": r"diffusion.dit.txt_in.2.\1",
        r"caption_norm\.(.+)": r"diffusion.dit.txt_in_norm.\1",
        # Timestep embed
        r"time_embed\.emb\.timestep_embedder\.linear_1\.(.+)": r"diffusion.dit.t_embedder.mlp.0.\1",
        r"time_embed\.emb\.timestep_embedder\.linear_2\.(.+)": r"diffusion.dit.t_embedder.mlp.2.\1",
        r"time_embed\.linear\.(.+)": r"diffusion.dit.t_block.\1",
        # Global scale/shift table
        r"^scale_shift_table$": r"diffusion.dit.final_layer.scale_shift_table",
        # Output projection
        r"proj_out\.(.+)": r"diffusion.dit.final_layer.linear.\1",
        # Transformer blocks - self attention (linear)
        r"transformer_blocks\.(\d+)\.attn1\.to_q\.(.+)": r"diffusion.dit.blocks.\1.attn1.to_q.\2",
        r"transformer_blocks\.(\d+)\.attn1\.to_k\.(.+)": r"diffusion.dit.blocks.\1.attn1.to_k.\2",
        r"transformer_blocks\.(\d+)\.attn1\.to_v\.(.+)": r"diffusion.dit.blocks.\1.attn1.to_v.\2",
        r"transformer_blocks\.(\d+)\.attn1\.to_out\.0\.(.+)": r"diffusion.dit.blocks.\1.attn1.to_out.\2",
        r"transformer_blocks\.(\d+)\.attn1\.norm_q\.(.+)": r"diffusion.dit.blocks.\1.attn1.norm_q.\2",
        r"transformer_blocks\.(\d+)\.attn1\.norm_k\.(.+)": r"diffusion.dit.blocks.\1.attn1.norm_k.\2",
        # Transformer blocks - cross attention
        r"transformer_blocks\.(\d+)\.attn2\.to_q\.(.+)": r"diffusion.dit.blocks.\1.attn2.to_q.\2",
        r"transformer_blocks\.(\d+)\.attn2\.to_k\.(.+)": r"diffusion.dit.blocks.\1.attn2.to_k.\2",
        r"transformer_blocks\.(\d+)\.attn2\.to_v\.(.+)": r"diffusion.dit.blocks.\1.attn2.to_v.\2",
        r"transformer_blocks\.(\d+)\.attn2\.to_out\.0\.(.+)": r"diffusion.dit.blocks.\1.attn2.to_out.\2",
        r"transformer_blocks\.(\d+)\.attn2\.norm_q\.(.+)": r"diffusion.dit.blocks.\1.attn2.norm_q.\2",
        r"transformer_blocks\.(\d+)\.attn2\.norm_k\.(.+)": r"diffusion.dit.blocks.\1.attn2.norm_k.\2",
        # Transformer blocks - GLUMBConv FFN
        r"transformer_blocks\.(\d+)\.ff\.conv_inverted\.(.+)": r"diffusion.dit.blocks.\1.ff.conv_up.\2",
        r"transformer_blocks\.(\d+)\.ff\.conv_depth\.(.+)": r"diffusion.dit.blocks.\1.ff.conv_dw.\2",
        r"transformer_blocks\.(\d+)\.ff\.conv_point\.(.+)": r"diffusion.dit.blocks.\1.ff.conv_down.\2",
        # Transformer blocks - per-block scale/shift table
        r"transformer_blocks\.(\d+)\.scale_shift_table": r"diffusion.dit.blocks.\1.scale_shift_table",
    }

    # AuraFlow DiT tensor mappings (hybrid MMDiT+single-stream, HF diffusers naming)
    DIT_AURAFLOW_MAP = {
        # Patch embedding
        r"pos_embed\.pos_embed": r"pos_embed",
        r"proj\.(.+)": r"img_in.\1",
        # Register tokens
        r"register_tokens": r"register_tokens",
        # Context embedder (text projection)
        r"context_embedder\.(.+)": r"context_embedder.\1",
        # Time embedding
        r"time_step_proj\.(.+)": r"diffusion.dit.time_embed.mlp.0.\1",
        r"time_step_embed\.(.+)": r"diffusion.dit.time_embed.mlp.2.\1",
        # Joint (double) blocks - image attention
        r"joint_transformer_blocks\.(\d+)\.attn\.to_q\.(.+)": r"double_blocks.\1.img_attn.to_q.\2",
        r"joint_transformer_blocks\.(\d+)\.attn\.to_k\.(.+)": r"double_blocks.\1.img_attn.to_k.\2",
        r"joint_transformer_blocks\.(\d+)\.attn\.to_v\.(.+)": r"double_blocks.\1.img_attn.to_v.\2",
        r"joint_transformer_blocks\.(\d+)\.attn\.to_out\.0\.(.+)": r"double_blocks.\1.img_attn.proj.\2",
        # Joint blocks - image QK norm (LayerNorm with weight+bias)
        r"joint_transformer_blocks\.(\d+)\.attn\.norm_q\.(.+)": r"double_blocks.\1.img_attn.norm.query_norm.\2",
        r"joint_transformer_blocks\.(\d+)\.attn\.norm_k\.(.+)": r"double_blocks.\1.img_attn.norm.key_norm.\2",
        # Joint blocks - image SwiGLU FFN (3 layers: linear_1, linear_2=gate, out_projection)
        r"joint_transformer_blocks\.(\d+)\.ff\.linear_1\.(.+)": r"double_blocks.\1.img_mlp.0.\2",
        r"joint_transformer_blocks\.(\d+)\.ff\.linear_2\.(.+)": r"double_blocks.\1.img_mlp.1.\2",
        r"joint_transformer_blocks\.(\d+)\.ff\.out_projection\.(.+)": r"double_blocks.\1.img_mlp.2.\2",
        # Joint blocks - image modulation
        r"joint_transformer_blocks\.(\d+)\.norm1\.linear\.(.+)": r"double_blocks.\1.img_mod.lin.\2",
        # Joint blocks - text attention
        r"joint_transformer_blocks\.(\d+)\.attn\.add_q_proj\.(.+)": r"double_blocks.\1.txt_attn.to_q.\2",
        r"joint_transformer_blocks\.(\d+)\.attn\.add_k_proj\.(.+)": r"double_blocks.\1.txt_attn.to_k.\2",
        r"joint_transformer_blocks\.(\d+)\.attn\.add_v_proj\.(.+)": r"double_blocks.\1.txt_attn.to_v.\2",
        r"joint_transformer_blocks\.(\d+)\.attn\.to_add_out\.(.+)": r"double_blocks.\1.txt_attn.proj.\2",
        # Joint blocks - text QK norm
        r"joint_transformer_blocks\.(\d+)\.attn\.norm_added_q\.(.+)": r"double_blocks.\1.txt_attn.norm.query_norm.\2",
        r"joint_transformer_blocks\.(\d+)\.attn\.norm_added_k\.(.+)": r"double_blocks.\1.txt_attn.norm.key_norm.\2",
        # Joint blocks - text SwiGLU FFN
        r"joint_transformer_blocks\.(\d+)\.ff_context\.linear_1\.(.+)": r"double_blocks.\1.txt_mlp.0.\2",
        r"joint_transformer_blocks\.(\d+)\.ff_context\.linear_2\.(.+)": r"double_blocks.\1.txt_mlp.1.\2",
        r"joint_transformer_blocks\.(\d+)\.ff_context\.out_projection\.(.+)": r"double_blocks.\1.txt_mlp.2.\2",
        # Joint blocks - text modulation
        r"joint_transformer_blocks\.(\d+)\.norm1_context\.linear\.(.+)": r"double_blocks.\1.txt_mod.lin.\2",
        # Single blocks - self attention
        r"single_transformer_blocks\.(\d+)\.attn\.to_q\.(.+)": r"single_blocks.\1.attn.to_q.\2",
        r"single_transformer_blocks\.(\d+)\.attn\.to_k\.(.+)": r"single_blocks.\1.attn.to_k.\2",
        r"single_transformer_blocks\.(\d+)\.attn\.to_v\.(.+)": r"single_blocks.\1.attn.to_v.\2",
        r"single_transformer_blocks\.(\d+)\.attn\.to_out\.0\.(.+)": r"single_blocks.\1.attn.to_out.\2",
        # Single blocks - QK norm
        r"single_transformer_blocks\.(\d+)\.attn\.norm_q\.(.+)": r"single_blocks.\1.norm.query_norm.\2",
        r"single_transformer_blocks\.(\d+)\.attn\.norm_k\.(.+)": r"single_blocks.\1.norm.key_norm.\2",
        # Single blocks - SwiGLU FFN
        r"single_transformer_blocks\.(\d+)\.ff\.linear_1\.(.+)": r"single_blocks.\1.mlp.0.\2",
        r"single_transformer_blocks\.(\d+)\.ff\.linear_2\.(.+)": r"single_blocks.\1.mlp.1.\2",
        r"single_transformer_blocks\.(\d+)\.ff\.out_projection\.(.+)": r"single_blocks.\1.mlp.2.\2",
        # Single blocks - modulation
        r"single_transformer_blocks\.(\d+)\.norm1\.linear\.(.+)": r"single_blocks.\1.modulation.lin.\2",
        # Output layers
        r"norm_out\.linear\.(.+)": r"norm_out.linear.\1",
        r"proj_out\.(.+)": r"proj_out.\1",
    }

    # DC-AE VAE tensor mappings (Deep Compression Autoencoder for Sana)
    VAE_DCAE_MAP = {
        # Input projection (ConvLayer wraps Conv2d as .conv submodule)
        r"decoder\.project_in\.conv\.(.+)": r"diffusion.vae.dcae.conv_in.\1",
        # Final output: RMSNorm2d → ReLU6 → ConvLayer
        r"decoder\.final_out\.0\.(.+)": r"diffusion.vae.dcae.norm_out.\1",
        r"decoder\.final_out\.2\.conv\.(.+)": r"diffusion.vae.dcae.conv_out.\1",
        # Stage operations (preserving op_list index for correct upsample/block mapping)
        # DCUpBlock2d upsample conv
        r"decoder\.stages\.(\d+)\.op_list\.(\d+)\.conv\.conv\.(.+)": r"diffusion.vae.dcae.stage.\1.op.\2.conv.\3",
        # ResBlock: conv1(3x3,bias) → SiLU → conv2(3x3,no bias) → RMSNorm → +residual
        r"decoder\.stages\.(\d+)\.op_list\.(\d+)\.conv1\.conv\.(.+)": r"diffusion.vae.dcae.stage.\1.op.\2.conv1.\3",
        r"decoder\.stages\.(\d+)\.op_list\.(\d+)\.conv2\.conv\.(.+)": r"diffusion.vae.dcae.stage.\1.op.\2.conv2.\3",
        r"decoder\.stages\.(\d+)\.op_list\.(\d+)\.norm\.(.+)": r"diffusion.vae.dcae.stage.\1.op.\2.norm.\3",
        # EfficientViTBlock - context_module (SanaMultiscaleLinearAttention)
        r"decoder\.stages\.(\d+)\.op_list\.(\d+)\.context_module\.qkv\.conv\.(.+)": r"diffusion.vae.dcae.stage.\1.op.\2.attn.qkv.\3",
        r"decoder\.stages\.(\d+)\.op_list\.(\d+)\.context_module\.aggreg\.0\.0\.(.+)": r"diffusion.vae.dcae.stage.\1.op.\2.attn.aggreg_dw.\3",
        r"decoder\.stages\.(\d+)\.op_list\.(\d+)\.context_module\.aggreg\.0\.1\.(.+)": r"diffusion.vae.dcae.stage.\1.op.\2.attn.aggreg_pw.\3",
        r"decoder\.stages\.(\d+)\.op_list\.(\d+)\.context_module\.proj\.conv\.(.+)": r"diffusion.vae.dcae.stage.\1.op.\2.attn.proj.\3",
        r"decoder\.stages\.(\d+)\.op_list\.(\d+)\.context_module\.norm\.(.+)": r"diffusion.vae.dcae.stage.\1.op.\2.attn.norm.\3",
        # EfficientViTBlock - local_module (GLUMBConv)
        r"decoder\.stages\.(\d+)\.op_list\.(\d+)\.local_module\.inverted_conv\.conv\.(.+)": r"diffusion.vae.dcae.stage.\1.op.\2.ff.conv_up.\3",
        r"decoder\.stages\.(\d+)\.op_list\.(\d+)\.local_module\.depth_conv\.conv\.(.+)": r"diffusion.vae.dcae.stage.\1.op.\2.ff.conv_dw.\3",
        r"decoder\.stages\.(\d+)\.op_list\.(\d+)\.local_module\.point_conv\.conv\.(.+)": r"diffusion.vae.dcae.stage.\1.op.\2.ff.conv_down.\3",
        r"decoder\.stages\.(\d+)\.op_list\.(\d+)\.local_module\.norm\.(.+)": r"diffusion.vae.dcae.stage.\1.op.\2.ff.norm.\3",
    }

    # CLIP text encoder tensor mappings
    TEXT_ENCODER_CLIP_MAP = {
        # Token embeddings
        r"text_model\.embeddings\.token_embedding\.(.+)": r"diffusion.text_encoder.token_embd.\1",
        r"text_model\.embeddings\.position_embedding\.(.+)": r"diffusion.text_encoder.pos_embd.\1",
        # Transformer layers
        r"text_model\.encoder\.layers\.(\d+)\.self_attn\.q_proj\.(.+)": r"diffusion.text_encoder.block.\1.self_attn.q.\2",
        r"text_model\.encoder\.layers\.(\d+)\.self_attn\.k_proj\.(.+)": r"diffusion.text_encoder.block.\1.self_attn.k.\2",
        r"text_model\.encoder\.layers\.(\d+)\.self_attn\.v_proj\.(.+)": r"diffusion.text_encoder.block.\1.self_attn.v.\2",
        r"text_model\.encoder\.layers\.(\d+)\.self_attn\.out_proj\.(.+)": r"diffusion.text_encoder.block.\1.self_attn.out.\2",
        r"text_model\.encoder\.layers\.(\d+)\.layer_norm1\.(.+)": r"diffusion.text_encoder.block.\1.norm1.\2",
        r"text_model\.encoder\.layers\.(\d+)\.layer_norm2\.(.+)": r"diffusion.text_encoder.block.\1.norm2.\2",
        r"text_model\.encoder\.layers\.(\d+)\.mlp\.fc1\.(.+)": r"diffusion.text_encoder.block.\1.ff.linear1.\2",
        r"text_model\.encoder\.layers\.(\d+)\.mlp\.fc2\.(.+)": r"diffusion.text_encoder.block.\1.ff.linear2.\2",
        # Final layer norm and projection
        r"text_model\.final_layer_norm\.(.+)": r"diffusion.text_encoder.norm_out.\1",
        r"text_projection\.(.+)": r"diffusion.text_encoder.text_projection.\1",
    }

    # Compile mapping functions for each model type
    @classmethod
    def get_mapper(cls, model_type: ModelType, arch: ModelArch) -> dict[str, str]:
        """Get the tensor name mapping dictionary for a model type and architecture."""
        mapping = {}

        if model_type == ModelType.VAE:
            if arch == ModelArch.SANA:
                mapping.update(cls.VAE_DCAE_MAP)
            else:
                mapping.update(cls.VAE_ENCODER_MAP)
                mapping.update(cls.VAE_DECODER_MAP)
        elif model_type == ModelType.UNET:
            if arch in (ModelArch.KOLORS, ModelArch.SDXL):
                mapping.update(cls.UNET_KOLORS_MAP)
            else:
                mapping.update(cls.UNET_SD15_MAP)
        elif model_type == ModelType.DIT:
            if arch in (ModelArch.FLUX, ModelArch.FLUX2):
                mapping.update(cls.DIT_FLUX_MAP)
            elif arch == ModelArch.SD3:
                mapping.update(cls.DIT_SD3_MAP)
            elif arch in (ModelArch.WAN, ModelArch.WAN_MOE):
                mapping.update(cls.DIT_WAN_MAP)
            elif arch == ModelArch.PIXART:
                mapping.update(cls.DIT_PIXART_MAP)
            elif arch == ModelArch.HUNYUAN_VIDEO:
                mapping.update(cls.DIT_HUNYUAN_VIDEO_MAP)
            elif arch == ModelArch.HUNYUAN_DIT:
                mapping.update(cls.DIT_HUNYUAN_DIT_MAP)
            elif arch == ModelArch.LTX_VIDEO:
                mapping.update(cls.DIT_LTX_VIDEO_MAP)
            elif arch == ModelArch.LUMINA2:
                mapping.update(cls.DIT_LUMINA2_MAP)
            elif arch == ModelArch.MOCHI:
                mapping.update(cls.DIT_MOCHI_MAP)
            elif arch == ModelArch.QWEN_IMAGE:
                mapping.update(cls.DIT_QWEN_IMAGE_MAP)
            elif arch in (ModelArch.QWEN_IMAGE_EDIT, ModelArch.QWEN_IMAGE_21):
                # Keep native Qwen tensor names. The C++ Qwen-Image-Edit loader
                # looks up img_in.weight / transformer_blocks.* directly; the
                # diffusion.dit.* prefix used by DIT_QWEN_IMAGE_MAP would make
                # every lookup miss.
                mapping.update({r"(.+)": r"\1"})
            elif arch == ModelArch.CHROMA:
                mapping.update(cls.DIT_CHROMA_MAP)
            elif arch == ModelArch.Z_IMAGE:
                mapping.update(cls.DIT_Z_IMAGE_MAP)
            elif arch == ModelArch.SANA:
                mapping.update(cls.DIT_SANA_MAP)
            elif arch == ModelArch.AURAFLOW:
                mapping.update(cls.DIT_AURAFLOW_MAP)
            elif arch == ModelArch.KREA2:
                mapping.update(cls.DIT_KREA2_MAP)
            elif arch == ModelArch.LTX2:
                mapping.update(cls.DIT_LTX2_MAP)
        elif model_type == ModelType.TEXT_ENCODER:
            mapping.update(cls.TEXT_ENCODER_CLIP_MAP)
        elif model_type == ModelType.FULL:
            if arch == ModelArch.SANA:
                mapping.update(cls.VAE_DCAE_MAP)
            else:
                mapping.update(cls.VAE_ENCODER_MAP)
                mapping.update(cls.VAE_DECODER_MAP)
            if arch in (ModelArch.KOLORS, ModelArch.SDXL):
                mapping.update(cls.UNET_KOLORS_MAP)
            elif arch in [ModelArch.SD15, ModelArch.SDXL]:
                mapping.update(cls.UNET_SD15_MAP)
            else:
                if arch == ModelArch.FLUX:
                    mapping.update(cls.DIT_FLUX_MAP)
                elif arch in (ModelArch.WAN, ModelArch.WAN_MOE):
                    mapping.update(cls.DIT_WAN_MAP)
                elif arch == ModelArch.PIXART:
                    mapping.update(cls.DIT_PIXART_MAP)
                elif arch == ModelArch.HUNYUAN_VIDEO:
                    mapping.update(cls.DIT_HUNYUAN_VIDEO_MAP)
                elif arch == ModelArch.HUNYUAN_DIT:
                    mapping.update(cls.DIT_HUNYUAN_DIT_MAP)
                elif arch == ModelArch.LTX_VIDEO:
                    mapping.update(cls.DIT_LTX_VIDEO_MAP)
                elif arch == ModelArch.LUMINA2:
                    mapping.update(cls.DIT_LUMINA2_MAP)
                elif arch == ModelArch.MOCHI:
                    mapping.update(cls.DIT_MOCHI_MAP)
                elif arch in (ModelArch.QWEN_IMAGE, ModelArch.QWEN_IMAGE_EDIT):
                    mapping.update(cls.DIT_QWEN_IMAGE_MAP)
                elif arch == ModelArch.CHROMA:
                    mapping.update(cls.DIT_CHROMA_MAP)
                elif arch == ModelArch.Z_IMAGE:
                    mapping.update(cls.DIT_Z_IMAGE_MAP)
                elif arch == ModelArch.SANA:
                    mapping.update(cls.DIT_SANA_MAP)
                elif arch == ModelArch.AURAFLOW:
                    mapping.update(cls.DIT_AURAFLOW_MAP)
                else:
                    mapping.update(cls.DIT_SD3_MAP)
            mapping.update(cls.TEXT_ENCODER_CLIP_MAP)

        return mapping

    # Common model prefixes that need to be stripped
    SD15_PREFIXES = [
        "first_stage_model.",       # VAE prefix
        "model.diffusion_model.",   # U-Net / HunyuanVideo prefix
        "diffusion_model.",         # ComfyUI-repackaged prefix
        "cond_stage_model.transformer.",  # CLIP prefix (SD1.5)
        "text_encoders.clip_l.transformer.",  # ComfyUI SD3 CLIP-L
        "text_encoders.clip_g.transformer.",  # ComfyUI SD3 CLIP-G
        "conditioner.embedders.0.transformer.",  # SDXL CLIP-L
        "conditioner.embedders.1.model.",        # SDXL CLIP-G
    ]

    @classmethod
    def map_name(cls, name: str, mapping: dict[str, str]) -> str | None:
        """Map an original tensor name to GGUF schema name."""
        # Try direct match first
        for pattern, replacement in mapping.items():
            match = re.match(pattern, name)
            if match:
                return re.sub(pattern, replacement, name)

        # Try stripping known model prefixes (SD1.5 style)
        for prefix in cls.SD15_PREFIXES:
            if name.startswith(prefix):
                stripped = name[len(prefix):]
                for pattern, replacement in mapping.items():
                    match = re.match(pattern, stripped)
                    if match:
                        return re.sub(pattern, replacement, stripped)

        return None


# =============================================================================
# Krea-2-Turbo conversion policy
# =============================================================================

# Tensors the Krea-2-Turbo mirror stores as F32; they are written F32 regardless
# of --outtype. This is the source checkpoint's own split: BF16 for the block and
# refiner matmuls, F32 for everything else (norm scales, biases, the AdaLN tables,
# the tap projector, and the first/tmlp/tproj/txtmlp/last linears).
#
# The norm scales in particular MUST NOT be stored F16: they are zero-centered and
# krea2_transform_tensor bakes the +1 in, and F16 resolution around 1.0 is ~1e-3 --
# coarse enough to erase the scale entirely.
_KREA2_KEEP_F32_RE = re.compile(
    r"^(?:first|tmlp|tproj|txtmlp|last)\."     # top-level singletons
    r"|^txtfusion\.projector\."
    r"|\.scale$"                                # every Krea2RMSNorm weight
    r"|\.bias$"
    r"|\.mod\.lin$"                             # per-block AdaLN table
)

_KREA2_ADALN_TABLE_RE = re.compile(r"^blocks\.\d+\.mod\.lin$")


def krea2_read_distilled(input_path: Path) -> bool | None:
    """Read `is_distilled` from the Diffusers transformer/config.json beside the weights.

    Krea-2 Turbo and Krea-2 Base are the same architecture, the same tensor names
    and the same `general.architecture` ("krea2"); this flag is the ONLY thing in
    the checkpoint that tells them apart, and it decides the sampler the C++ side
    picks (8 steps / no CFG vs 28 steps / CFG 4.5 / dynamic shift).

    Returns None when there is no config.json or it does not carry the field, so
    the caller can omit the GGUF key entirely rather than guessing -- a missing
    key reads as Turbo, which is what every krea2 GGUF converted before this
    existed actually is.
    """
    cfg_path = input_path.parent / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        with open(cfg_path) as f:
            cfg = json.loads(f.read())
    except (OSError, ValueError) as e:
        logger.warning(f"could not read {cfg_path}: {e}")
        return None
    if "is_distilled" not in cfg:
        return None
    return bool(cfg["is_distilled"])


def krea2_keep_f32(name: str) -> bool:
    """True if this Krea-2-Turbo tensor must be stored F32 (never quantized/F16)."""
    return _KREA2_KEEP_F32_RE.search(name) is not None


def krea2_transform_tensor(name: str, tensor: np.ndarray) -> tuple[str, np.ndarray]:
    """Apply the Krea-2-Turbo conversion-time tensor transforms.

    1. Krea2RMSNorm stores a *zero-centered* scale: the effective multiplier is
       `1 + weight` (transformer_krea2.py, Krea2RMSNorm.forward). llama's
       builders use a plain `ggml_mul`, so the +1 is baked here.
    2. The per-block AdaLN table ships flattened as [6*hidden]; dit_krea2_block
       reads it as [hidden, 6] (ggml ne = [6144, 6]).
    """
    if name.endswith(".scale"):
        tensor = tensor.astype(np.float32) + np.float32(1.0)
    elif _KREA2_ADALN_TABLE_RE.match(name):
        tensor = tensor.reshape(6, -1)
    return name, tensor


# =============================================================================
# LTX-2.5 conversion policy
# =============================================================================

# The ONLY tensors LTX-2.5 quantizes: the attention and feed-forward matmuls of
# the 48 audio+video blocks and of the two 8-block text connectors (1744 of the
# 4349 tensors). Everything else is written F32.
#
# This is not a guess and not "2-D means quantize": it is the split the
# community LTX-2.5-Distilled-Q4_K_M.gguf itself uses, which is what the loader
# runs today and therefore the ground truth for what it tolerates. Several F32
# tensors ARE 2-D matmuls -- patchify_proj/proj_out, every adaLN
# `linear`/`timestep_embedder` weight, the [dim, k] scale_shift tables -- and
# they carry the modulation the whole DiT is steered by; quantizing them is the
# kind of change that renders plausible video off the wrong trajectory.
# tests/test_convert_ltx2.py asserts this set equals the community file's.
_LTX2_QUANTIZE_RE = re.compile(
    r"^(?:transformer_blocks\.\d+"
    r"|(?:video|audio)_embeddings_connector\.transformer_1d_blocks\.\d+)\."
    r"(?:"
    r"(?:attn1|attn2|audio_attn1|audio_attn2|audio_to_video_attn|video_to_audio_attn)\."
    r"(?:to_q|to_k|to_v|to_out\.0|to_gate_logits)\.weight"
    r"|(?:audio_)?ff\.net\.(?:0\.proj|2)\.weight"
    r")$"
)

_LTX2_IGNORE_RE = re.compile("|".join(TensorNameMapper.DIT_LTX2_IGNORE))


def ltx2_keep_f32(name: str) -> bool:
    """True if this LTX-2.5 tensor must be stored F32 (never quantized/F16).

    `name` is the EMITTED (original-Lightricks) name, not the diffusers one.

    The two `learnable_registers` tables are the one place this is stricter
    than the community file, which stores them F16: they are 128 embeddings
    that every padded prompt position reads, ltx2_build_connector upcasts them
    to F32 anyway (ltx2_ensure_f32), and the pair costs 5 MB.
    """
    return _LTX2_QUANTIZE_RE.match(name) is None


def ltx2_is_ignored(name: str) -> bool:
    """True for source tensors deliberately absent from the DiT GGUF."""
    return _LTX2_IGNORE_RE.match(name) is not None


def ltx2_build_config_kv(
    transformer_cfg: dict[str, Any],
    connectors_cfg: dict[str, Any],
    scheduler_cfg: dict[str, Any],
    tensor_names: Sequence[str],
) -> str:
    """Build the string `config` KV that ltx2_load() requires.

    llama-ltx2.cpp:2885 refuses any DiT GGUF without a string `config` KV
    and "takes every architectural constant from it and will not invent
    defaults". The Diffusers repo ships no such file -- its per-component
    config.json's are the diffusers re-spelling -- so the converter builds one.
    Every key below is either copied, renamed from a diffusers key, read off
    the checkpoint's own tensor list, or a constant of the original LTX-2.x
    export with the reference line that establishes it. Nothing is defaulted
    silently: a missing source key raises KeyError.

    `tensor_names` are the SOURCE names (diffusers spelling).
    """
    t = transformer_cfg
    c = connectors_cfg
    s = scheduler_cfg
    names = set(tensor_names)

    # The scheduler. The diffusers repo drives the distilled checkpoint with
    # FlowMatchEulerDiscreteScheduler + an explicit `sigmas=` list, which is the
    # same rectified-flow Euler step ltx2_denoise_step integrates; the loader
    # names it by the original export's class. `shifting`/`base_resolution` must
    # be present and null -- the loader refuses both a missing key (converter
    # divergence) and a non-null one (resolution-dependent shifting, which it
    # does not implement). The distilled scheduler_config.json states
    # use_dynamic_shifting=false, so null is a transcription; if a future
    # checkpoint turns it on, refuse rather than flatten it.
    if s.get("use_dynamic_shifting") or s.get("shift_terminal") is not None:
        raise ValueError(
            "scheduler config asks for sigma shifting (use_dynamic_shifting="
            f"{s.get('use_dynamic_shifting')}, shift_terminal={s.get('shift_terminal')}), "
            "which llama's rectified-flow Euler step does not implement. Writing "
            "\"shifting\": null would silently change the sampling trajectory.")

    scheduler = {
        "_class_name": "RectifiedFlowScheduler",   # the only integrator ltx2_load accepts
        "num_train_timesteps": int(s["num_train_timesteps"]),
        "sampler": "LinearQuadratic",              # as both community LTX-2.5 files carry
        "shifting": None,
        "base_resolution": None,
    }

    transformer = {
        # --- copied verbatim from transformer/config.json ---------------
        "num_layers": int(t["num_layers"]),
        "num_attention_heads": int(t["num_attention_heads"]),
        "attention_head_dim": int(t["attention_head_dim"]),
        "audio_num_attention_heads": int(t["audio_num_attention_heads"]),
        "audio_attention_head_dim": int(t["audio_attention_head_dim"]),
        "cross_attention_dim": int(t["cross_attention_dim"]),
        "audio_cross_attention_dim": int(t["audio_cross_attention_dim"]),
        "caption_channels": int(t["caption_channels"]),
        "in_channels": int(t["in_channels"]),
        "out_channels": int(t["out_channels"]),
        "audio_out_channels": int(t["audio_out_channels"]),
        "norm_eps": float(t["norm_eps"]),
        "norm_elementwise_affine": bool(t["norm_elementwise_affine"]),
        "timestep_scale_multiplier": float(t["timestep_scale_multiplier"]),
        "use_keyframes_abs_pos_embedding": bool(t["use_keyframes_abs_pos_embedding"]),
        "rope_type": str(t["rope_type"]),          # read as a warning check by the loader
        # --- renamed diffusers keys -------------------------------------
        # rope_theta -> positional_embedding_theta (same RoPE base)
        "positional_embedding_theta": float(t["rope_theta"]),
        # the audio<->video cross-attention adaLN timestep scale
        "av_ca_timestep_scale_multiplier": float(t["cross_attn_timestep_scale_multiplier"]),
        # [temporal, height, width] RoPE extents; diffusers splits them into
        # pos_embed_max_pos (20 SECONDS on the temporal axis) and base_h/base_w
        "positional_embedding_max_pos": [
            int(t["pos_embed_max_pos"]), int(t["base_height"]), int(t["base_width"])],
        "audio_positional_embedding_max_pos": [int(t["audio_pos_embed_max_pos"])],
        # causal_offset shifts latent frame 0 to cover one pixel frame
        # (transformer_ltx2.py LTX2AudioVideoRotaryPosEmbed.prepare_video_coords)
        "causal_temporal_positioning": int(t["causal_offset"]) != 0,
        # --- from connectors/config.json --------------------------------
        "connector_num_layers": int(c["video_connector_num_layers"]),
        "connector_num_attention_heads": int(c["video_connector_num_attention_heads"]),
        "audio_connector_num_attention_heads": int(c["audio_connector_num_attention_heads"]),
        "connector_num_learnable_registers": int(c["video_connector_num_learnable_registers"]),
        "connector_positional_embedding_max_pos": [int(c["connector_rope_base_seq_len"])],
        "connector_attention_head_dim": int(c["video_connector_attention_head_dim"]),
        "audio_connector_attention_head_dim": int(c["audio_connector_attention_head_dim"]),
        # LTX2ConnectorTransformer1d.forward ends in an unconditional
        # RMSNorm(elementwise_affine=False) (connectors.py:274,330)
        "connector_norm_output": True,
        # per_modality_projections selects per_token_rms_norm over the 49
        # encoder hidden states (connectors.py:429-431)
        "text_encoder_norm_type": (
            "PER_TOKEN_RMS" if c["per_modality_projections"] else "NONE"),
        # --- read off this checkpoint's own tensors ---------------------
        "use_audio_video_cross_attention": any(
            ".audio_to_video_attn." in n for n in names),
        "use_embeddings_connector": any(n.startswith(("video_connector.", "audio_connector."))
                                        for n in names),
        # --- four flags tests/test-ltx2.cpp reads off this KV -----------
        # (not read by ltx2_config_parse, but test_av_block_against_real_weights
        # asserts each of them before it will run the block at all)
        # separate `ff` and `audio_ff` weights per block -> the two modalities
        # do NOT share one feed-forward
        "share_ff": not (any(".audio_ff.net." in n for n in names)
                         and any(re.search(r"\.\d+\.ff\.net\.", n) for n in names)),
        # attn1 self-attention weights are present, so attention is not
        # cross-only; and attn2 is genuine cross-attention over the caption
        # stream (LTX2TransformerBlock builds it against encoder_hidden_states),
        # not a second self-attention
        "only_cross_attention": not any(".attn1.to_q.weight" in n for n in names),
        "double_self_attention": False,
        # attn2 carries its own q/k RMS norms
        "cross_attention_norm": any(".attn2.norm_q.weight" in n for n in names),
        # --- constants of the original export ---------------------------
        # The reference builds RoPE from the [start, end] pixel span of each
        # patch and uses its midpoint, rather than the span's first index
        # (prepare_video_coords stacks grid and patch_ends); that IS
        # use_middle_indices_grid. No diffusers config key carries it.
        "use_middle_indices_grid": True,
    }

    # cfg_section() finds the FIRST "transformer"/"scheduler" in the string and
    # brace-matches from there, so these two must be the only occurrences.
    return json.dumps({"transformer": transformer, "scheduler": scheduler})


# What a complete LTX-2.5 DiT GGUF holds: 4091 transformer tensors + 262
# connector tensors - 4 ignore-listed caption projections. An ABSOLUTE floor,
# checked as such -- see ltx2_verify_emitted. Both community files carry
# exactly this many, and so must ours.
LTX2_KNOWN_TENSOR_COUNT = 4349


def ltx2_verify_emitted(
    emitted: Sequence[str],
    expected: int,
    use_embeddings_connector: bool,
) -> None:
    """Refuse to write an LTX-2.5 GGUF that would load but be wrong.

    Three failure modes this exists for, all of which produce a file
    ltx2_load() ACCEPTS -- every tensor in it is claimed -- and that only
    misbehaves later, at ltx2_run_connectors or in the render:

    1. A tensor was dropped between the name list and the writer, so the file
       is short. (Unmapped names now abort outright; this catches the rest.)
    2. The SOURCE was short -- a transformer shard that did not download, a
       connectors directory with one of its two shards missing. `expected` is
       derived from the same on-disk scan the conversion ran, so it shrinks in
       lockstep and check 1 cannot see this; only the absolute count can.
    3. The connectors input contributed nothing -- wrong --ltx2-connectors
       directory, or a checkpoint whose connector names this map does not know.
       `use_embeddings_connector` is derived from the SAME name set, so it goes
       false with them, the config KV agrees with the (missing) tensors, and
       the loader is happy with a model that has no text connectors at all.
    """
    # 1. drift between the scan and the writer
    if len(emitted) != expected:
        raise ValueError(
            f"LTX-2.5: {len(emitted)} tensors reached the writer but {expected} were "
            f"expected from this source (a complete LTX-2.5 DiT is "
            f"{LTX2_KNOWN_TENSOR_COUNT} tensors). Refusing to write a short file: "
            "ltx2_load would accept it -- every tensor in it is claimed -- and the loss "
            "would only show up as a wrong render.")

    # 2. a short SOURCE, which check 1 is blind to by construction
    if len(emitted) != LTX2_KNOWN_TENSOR_COUNT:
        raise ValueError(
            f"LTX-2.5: {len(emitted)} tensors would be written, but a complete LTX-2.5 DiT "
            f"GGUF holds {LTX2_KNOWN_TENSOR_COUNT} (4091 transformer + 262 connector - 4 "
            f"ignored caption projections); {LTX2_KNOWN_TENSOR_COUNT - len(emitted)} are "
            "missing. The source itself is short -- an undownloaded transformer shard or "
            "half a connectors directory reduces the scan and the conversion together, so "
            "nothing else here can see it. Check both input directories against their "
            "safetensors index. If you are deliberately converting a DIFFERENT LTX-2.x "
            "checkpoint, update LTX2_KNOWN_TENSOR_COUNT and the fixture with it -- do not "
            "loosen this check.")

    connector = [n for n in emitted if n.startswith(("video_embeddings_connector.",
                                                     "audio_embeddings_connector."))]
    if not use_embeddings_connector:
        raise ValueError(
            f"LTX-2.5: the conversion produced {len(connector)} connector tensors, so the "
            "`config` KV says use_embeddings_connector=false. llama's LTX-2.5 runs the "
            "text conditioning through both embeddings connectors "
            f"({LTX2_KNOWN_TENSOR_COUNT - 4091} tensors); check --ltx2-connectors. A file "
            "written now would LOAD and then fail at ltx2_run_connectors.")

    for pre in ("video_embeddings_connector", "audio_embeddings_connector"):
        reg = pre + ".learnable_registers"
        if reg not in emitted:
            raise ValueError(
                f"LTX-2.5: use_embeddings_connector is true but {reg} was not emitted "
                f"({len(connector)} connector tensors in total); the loader req()s it.")


def ltx2_read_json_configs(
    transformer_dir: Path,
    connectors_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Read the three diffusers config.json's ltx2_build_config_kv needs."""
    def _read(p: Path) -> dict[str, Any]:
        if not p.exists():
            raise FileNotFoundError(f"LTX-2.5 conversion needs {p}")
        with open(p) as f:
            return json.load(f)

    return (_read(transformer_dir / "config.json"),
            _read(connectors_dir / "config.json"),
            _read(transformer_dir.parent / "scheduler" / "scheduler_config.json"))


def ltx2_connectors_dir(input_path: Path, override: Path | None = None) -> Path:
    """Where the LTX2TextConnectors weights live.

    Default: the `connectors/` sibling of the transformer directory, i.e. the
    layout `hf download Lightricks/LTX-2.5-Diffusers` produces. `override`
    (--ltx2-connectors) exists because those shards are 6.3 GB and may sit
    somewhere else on a disk-tight box.
    """
    if override is not None:
        return override
    base = input_path if input_path.is_dir() else input_path.parent
    return base.parent / "connectors"


# =============================================================================
# SafeTensors Loader
# =============================================================================

class SafeTensorsLoader:
    """Load tensors from SafeTensors files."""

    DTYPE_MAP = {
        "F32": np.float32,
        "F16": np.float16,
        "BF16": np.float16,  # Will be converted
        "I64": np.int64,
        "I32": np.int32,
        "I16": np.int16,
        "I8": np.int8,
        "U8": np.uint8,
    }

    def __init__(self, path: Path):
        self.path = path
        self.metadata = {}
        self.tensors = {}
        # Map tensor name -> (file_path, data_start, offsets)
        self._tensor_files = {}
        self._load_metadata()

    def _load_shard(self, shard_path: Path):
        """Load metadata from a single SafeTensors shard."""
        with open(shard_path, "rb") as f:
            metadata_length = struct.unpack("<Q", f.read(8))[0]
            metadata_bytes = f.read(metadata_length)
            metadata = json.loads(metadata_bytes.decode("utf-8"))
            data_start = 8 + metadata_length

            for name, info in metadata.items():
                if name == "__metadata__":
                    self.metadata.update(info)
                    continue
                self.tensors[name] = {
                    "dtype": info["dtype"],
                    "shape": tuple(info["shape"]),
                    "offsets": info["data_offsets"],
                }
                self._tensor_files[name] = (shard_path, data_start)

    def _load_metadata(self):
        """Load SafeTensors metadata, handling sharded models."""
        # Check for sharded index file
        index_path = self.path.parent / (self.path.stem + ".safetensors.index.json")
        if not index_path.exists():
            # Try diffusers-style sharded index
            index_path = self.path.parent / "diffusion_pytorch_model.safetensors.index.json"

        if index_path.exists():
            with open(index_path, "r") as f:
                index = json.loads(f.read())
            shard_files = set(index.get("weight_map", {}).values())
            for shard_name in sorted(shard_files):
                shard_path = self.path.parent / shard_name
                if shard_path.exists():
                    self._load_shard(shard_path)
            if self.tensors:
                return

        # Check for numbered shards in same directory
        parent = self.path.parent
        stem = self.path.stem
        # Match patterns like "file-00001-of-00002.safetensors"
        shards = sorted(parent.glob("*-[0-9][0-9][0-9][0-9][0-9]-of-*.safetensors"))
        if len(shards) > 1:
            for shard in shards:
                self._load_shard(shard)
            if self.tensors:
                return

        # Single file
        self._load_shard(self.path)
        self.data_start = self._tensor_files[next(iter(self._tensor_files))][1] if self._tensor_files else 0

    def get_tensor_names(self) -> list[str]:
        """Get list of all tensor names."""
        return list(self.tensors.keys())

    def get_tensor(self, name: str) -> np.ndarray:
        """Load a tensor by name."""
        if name not in self.tensors:
            raise KeyError(f"Tensor '{name}' not found in {self.path}")

        info = self.tensors[name]
        dtype_str = info["dtype"]
        shape = info["shape"]
        start, end = info["offsets"]

        # Map dtype
        if dtype_str == "F8_E4M3":
            import torch
            file_path, data_start = self._tensor_files[name]
            with open(file_path, "rb") as f:
                f.seek(data_start + start)
                raw = bytearray(f.read(end - start))
            return torch.frombuffer(raw, dtype=torch.float8_e4m3fn).float().numpy().reshape(shape)
        if dtype_str not in self.DTYPE_MAP:
            raise ValueError(f"Unsupported dtype: {dtype_str}")

        dtype = self.DTYPE_MAP[dtype_str]

        # Get the file and data_start for this tensor
        file_path, data_start = self._tensor_files.get(name, (self.path, getattr(self, 'data_start', 0)))

        # Memory-map and load the tensor
        with open(file_path, "rb") as f:
            f.seek(data_start + start)
            data = f.read(end - start)

        # Handle BF16 specially (convert to F16)
        if dtype_str == "BF16":
            # BF16 to F32 conversion
            bf16_data = np.frombuffer(data, dtype=np.uint16).reshape(shape)
            # Shift BF16 to F32 (BF16 is just truncated F32)
            f32_data = (bf16_data.astype(np.uint32) << 16).view(np.float32)
            return f32_data

        tensor = np.frombuffer(data, dtype=dtype).reshape(shape).copy()
        return tensor


class PyTorchLoader:
    """Load tensors from PyTorch checkpoint files."""

    def __init__(self, path: Path):
        self.path = path
        self.tensors = {}
        self._load()

    def _load(self):
        """Load PyTorch checkpoint."""
        try:
            import torch
        except ImportError:
            raise ImportError("PyTorch is required to load .pt/.pth files. Install with: pip install torch")

        checkpoint = torch.load(self.path, map_location="cpu", weights_only=True)

        # Handle different checkpoint formats
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model" in checkpoint:
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint

        for name, tensor in state_dict.items():
            self.tensors[name] = tensor.numpy()

    def get_tensor_names(self) -> list[str]:
        """Get list of all tensor names."""
        return list(self.tensors.keys())

    def get_tensor(self, name: str) -> np.ndarray:
        """Load a tensor by name."""
        if name not in self.tensors:
            raise KeyError(f"Tensor '{name}' not found in {self.path}")
        return self.tensors[name]


# =============================================================================
# GGUF Writer
# =============================================================================

class DiffusionGGUFWriter:
    """Write diffusion model tensors to GGUF format."""

    def __init__(
        self,
        output_path: Path,
        model_type: ModelType,
        arch: ModelArch,
        output_type: str = "f16",
    ):
        self.output_path = output_path
        self.model_type = model_type
        self.arch = arch
        self.output_type = output_type
        self.quant_type = QUANT_TYPES.get(output_type, GGMLQuantizationType.F16)
        assert_quant_type_writable(self.quant_type)

        # Determine architecture name for GGUF
        arch_name = self._get_arch_name()
        self.writer = GGUFWriter(path=None, arch=arch_name)

    def _get_arch_name(self) -> str:
        """Get GGUF architecture name."""
        if self.model_type == ModelType.VAE:
            return "diffusion-vae"
        elif self.model_type == ModelType.UNET:
            return "diffusion-unet"
        elif self.model_type == ModelType.DIT:
            # Krea-2-Turbo tags itself: llama_dit_load_from_gguf() and the
            # server model scanner both accept "krea2" as general.architecture,
            # and diffusion.model_type below carries the same string.
            if self.arch == ModelArch.KREA2:
                return "krea2"
            # LTX-2.5 rides the LTX-Video arch string: that is what both
            # community GGUFs carry (general.architecture=ltxv, no diffusion.*
            # KVs at all) and llama tells the two apart by tensor name.
            if self.arch == ModelArch.LTX2:
                return "ltxv"
            return "diffusion-dit"
        elif self.model_type == ModelType.TEXT_ENCODER:
            return "diffusion-text-encoder"
        else:
            return "diffusion"

    def add_metadata(self, config: dict[str, Any]):
        """Add model metadata to GGUF file."""
        # General metadata
        self.writer.add_string(Keys.General.NAME, config.get("name", "diffusion-model"))
        self.writer.add_string(Keys.General.ARCHITECTURE, self._get_arch_name())

        # LTX-2.5 carries NO diffusion.* KVs, exactly like both community
        # files: ltx2_load() takes every constant from the `config` blob, and
        # get_diffusion_type_from_gguf() reads diffusion.model_type BEFORE
        # general.architecture -- an unrecognised "ltx2" there would sit in
        # front of the `ltxv` mapping that actually routes this file.
        if self.arch == ModelArch.LTX2:
            return

        # Diffusion-specific metadata
        arch_str_map = {
            ModelArch.PIXART: "pixart_sigma",
            ModelArch.HUNYUAN_DIT: "hunyuan_dit",
            ModelArch.LTX_VIDEO: "ltx_video",
            ModelArch.LUMINA2: "lumina2",
            ModelArch.QWEN_IMAGE: "qwen_image",
            ModelArch.QWEN_IMAGE_EDIT: "qwen_image_edit",
            ModelArch.QWEN_IMAGE_21: "qwen_image_21",
            ModelArch.CHROMA: "chroma",
            ModelArch.Z_IMAGE: "z_image",
        }
        arch_str = arch_str_map.get(self.arch, self.arch.name.lower())
        self.writer.add_string(Keys.Diffusion.MODEL_TYPE, arch_str)

        if "prediction_type" in config:
            self.writer.add_string(Keys.Diffusion.PREDICTION_TYPE, config["prediction_type"])

        # Krea-2 only: distilled (Turbo) vs non-distilled (Base). Omitted when the
        # source checkpoint did not say -- see krea2_read_distilled.
        if self.arch == ModelArch.KREA2 and config.get("krea2_distilled") is not None:
            self.writer.add_bool("diffusion.krea2_distilled", bool(config["krea2_distilled"]))

        # VAE metadata
        if self.model_type == ModelType.VAE:
            if "scaling_factor" in config:
                self.writer.add_float32(Keys.Diffusion.VAE.SCALING_FACTOR, config["scaling_factor"])
            if "shift_factor" in config:
                self.writer.add_float32(Keys.Diffusion.VAE.SHIFT_FACTOR, config["shift_factor"])
            if "in_channels" in config:
                self.writer.add_uint32(Keys.Diffusion.VAE.Encoder.IN_CHANNELS, config["in_channels"])
            if "latent_channels" in config:
                self.writer.add_uint32(Keys.Diffusion.VAE.Encoder.OUT_CHANNELS, config["latent_channels"])

        # U-Net metadata
        elif self.model_type == ModelType.UNET:
            if "in_channels" in config:
                self.writer.add_uint32(Keys.Diffusion.UNet.IN_CHANNELS, config["in_channels"])
            if "out_channels" in config:
                self.writer.add_uint32(Keys.Diffusion.UNet.OUT_CHANNELS, config["out_channels"])
            if "model_channels" in config:
                self.writer.add_uint32(Keys.Diffusion.UNet.MODEL_CHANNELS, config["model_channels"])
            if "context_dim" in config:
                self.writer.add_uint32(Keys.Diffusion.UNet.CONTEXT_DIM, config["context_dim"])

        # DiT metadata
        elif self.model_type == ModelType.DIT:
            if "hidden_size" in config:
                self.writer.add_uint32(Keys.Diffusion.DiT.HIDDEN_SIZE, config["hidden_size"])
            if "depth" in config:
                self.writer.add_uint32(Keys.Diffusion.DiT.DEPTH, config["depth"])
            if "num_heads" in config:
                self.writer.add_uint32(Keys.Diffusion.DiT.NUM_HEADS, config["num_heads"])
            if "patch_size" in config:
                self.writer.add_uint32(Keys.Diffusion.DiT.PATCH_SIZE, config["patch_size"])

        # Text encoder metadata
        elif self.model_type == ModelType.TEXT_ENCODER:
            if "hidden_size" in config:
                self.writer.add_uint32(Keys.Diffusion.TextEncoder.HIDDEN_SIZE, config["hidden_size"])
            if "num_layers" in config:
                self.writer.add_uint32(Keys.Diffusion.TextEncoder.NUM_LAYERS, config["num_layers"])
            if "num_heads" in config:
                self.writer.add_uint32(Keys.Diffusion.TextEncoder.NUM_HEADS, config["num_heads"])

        # Scheduler metadata
        if "scheduler_type" in config:
            self.writer.add_string(Keys.Diffusion.Scheduler.TYPE, config["scheduler_type"])
        if "num_train_timesteps" in config:
            self.writer.add_uint32(Keys.Diffusion.Scheduler.TIMESTEPS, config["num_train_timesteps"])

    def add_tensor(self, name: str, tensor: np.ndarray, keep_f32: bool = False):
        """Add a tensor to the GGUF file with quantization.

        keep_f32 forces full precision for tensors whose value range or role
        cannot survive F16/quantization (see krea2_keep_f32).
        """
        if keep_f32:
            self.writer.add_tensor(name, tensor.astype(np.float32))
            return
        # The FLUX2 batch-norm statistics are read back as RAW F32 BYTES by the
        # loader (ggml_backend_tensor_get into float[128], llama-vae.cpp),
        # so an F16 copy aborts the load with a size mismatch. They are exact
        # running statistics, not weights -- store them F32 unconditionally.
        if "batch_norm.running" in name:
            self.writer.add_tensor(name, tensor.astype(np.float32))
            return
        # Determine if we should quantize this tensor
        should_quantize = (
            len(tensor.shape) >= 2 and
            tensor.shape[-1] % 32 == 0 and  # Block size alignment
            self.quant_type not in [GGMLQuantizationType.F32, GGMLQuantizationType.F16, GGMLQuantizationType.BF16]
        )

        if should_quantize:
            # Quantize the tensor
            try:
                tensor = tensor.astype(np.float32)
                quantized = gguf.quants.quantize(tensor, self.quant_type)
                self.writer.add_tensor(name, quantized, raw_dtype=self.quant_type)
            except Exception as e:
                # NO F16 FALLBACK. An unencodable --outtype is refused up front
                # by assert_quant_type_writable; anything reaching here is a
                # genuine per-tensor failure and must stop the conversion.
                # Until 2026-09-15 this swallowed the exception and wrote F16,
                # so `--outtype q4_k` (which gguf-py cannot encode at all)
                # produced a full-size F16 file under a 4-bit name.
                logger.error(f"Failed to quantize tensor {name}: {e!r}")
                raise
        else:
            # Convert to output type
            if self.output_type == "f32":
                tensor = tensor.astype(np.float32)
            elif self.output_type in ["f16", "bf16"]:
                tensor = tensor.astype(np.float16)
            else:
                # For quantized output types, store non-quantizable tensors as F16
                tensor = tensor.astype(np.float16)

            self.writer.add_tensor(name, tensor)

    def add_string_kv(self, key: str, value: str):
        """Write one raw string KV (the LTX-2.5 `config` blob)."""
        self.writer.add_string(key, value)

    def write(self):
        """Write the GGUF file to disk."""
        self.writer.write_header_to_file(self.output_path)
        self.writer.write_kv_data_to_file()
        self.writer.write_tensors_to_file(progress=True)
        self.writer.close()


# =============================================================================
# Model Configuration
# =============================================================================

def get_default_config(model_type: ModelType, arch: ModelArch) -> dict[str, Any]:
    """Get default configuration for a model type and architecture."""
    config = {
        "name": f"{arch.name.lower()}-{model_type.name.lower()}",
        "prediction_type": "epsilon",
    }

    if arch == ModelArch.SD15:
        if model_type == ModelType.VAE:
            config.update({
                "in_channels": 3,
                "latent_channels": 4,
                "scaling_factor": 0.18215,
            })
        elif model_type == ModelType.UNET:
            config.update({
                "in_channels": 4,
                "out_channels": 4,
                "model_channels": 320,
                "context_dim": 768,
            })
        elif model_type == ModelType.TEXT_ENCODER:
            config.update({
                "hidden_size": 768,
                "num_layers": 12,
                "num_heads": 12,
            })

    elif arch == ModelArch.KREA2:
        if model_type == ModelType.DIT:
            # From the mirror's transformer/config.json (Task 1 resolved facts):
            # features=6144, layers=28, heads=48 (kvheads=12), patch=2.
            config.update({
                "hidden_size": 6144,
                "depth": 28,
                "num_heads": 48,
                "patch_size": 2,
            })
            config["prediction_type"] = "flow"

    elif arch == ModelArch.LTX2:
        if model_type == ModelType.DIT:
            # From transformer/config.json: 32 heads x 128 = 4096 wide, 48
            # blocks, patch 1 (LTX-2.5 patchifies in the VAE, not the DiT).
            # These are the generic Keys.Diffusion.DiT.* KVs; the loader reads
            # the `config` blob (ltx2_build_config_kv), not these.
            config.update({
                "hidden_size": 4096,
                "depth": 48,
                "num_heads": 32,
                "patch_size": 1,
            })
            config["prediction_type"] = "flow"

    elif arch == ModelArch.SDXL:
        if model_type == ModelType.VAE:
            config.update({
                "in_channels": 3,
                "latent_channels": 4,
                "scaling_factor": 0.13025,
            })
        elif model_type == ModelType.UNET:
            config.update({
                "in_channels": 4,
                "out_channels": 4,
                "model_channels": 320,
                "context_dim": 2048,
            })
        elif model_type == ModelType.TEXT_ENCODER:
            config.update({
                "hidden_size": 1280,
                "num_layers": 32,
                "num_heads": 20,
            })

    elif arch == ModelArch.FLUX:
        if model_type == ModelType.VAE:
            config.update({
                "in_channels": 3,
                "latent_channels": 16,
                "scaling_factor": 0.3611,
                "shift_factor": 0.1159,
            })
        elif model_type == ModelType.DIT:
            config.update({
                "hidden_size": 3072,
                "depth": 19,
                "num_heads": 24,
                "patch_size": 2,
            })
            config["prediction_type"] = "flow"

    elif arch == ModelArch.FLUX2:
        if model_type == ModelType.VAE:
            config.update({
                "in_channels": 3,
                "latent_channels": 32,
                "scaling_factor": 1.0,
                "shift_factor": 0.0,
            })
        elif model_type == ModelType.DIT:
            config.update({
                "hidden_size": 4096,
                "depth": 8,  # 8 double + 24 single
                "num_heads": 32,
                "patch_size": 1,
            })
            config["prediction_type"] = "flow"

    elif arch == ModelArch.SD3:
        if model_type == ModelType.VAE:
            config.update({
                "in_channels": 3,
                "latent_channels": 16,
                "scaling_factor": 1.5305,
                "shift_factor": 0.0609,
            })
        elif model_type == ModelType.DIT:
            config.update({
                "hidden_size": 1536,
                "depth": 24,
                "num_heads": 24,
                "patch_size": 2,
            })
            config["prediction_type"] = "flow"

    elif arch in (ModelArch.WAN, ModelArch.WAN_MOE):
        if model_type == ModelType.DIT:
            config.update({
                "hidden_size": 5120,
                "depth": 40,
                "num_heads": 40,
                "patch_size": 2,
                "context_dim": 4096,
            })
            config["prediction_type"] = "flow"

    elif arch == ModelArch.PIXART:
        if model_type == ModelType.VAE:
            config.update({
                "in_channels": 3,
                "latent_channels": 4,
                "scaling_factor": 0.13025,  # Uses SDXL VAE
            })
        elif model_type == ModelType.DIT:
            config.update({
                "hidden_size": 1152,
                "depth": 28,
                "num_heads": 16,
                "patch_size": 2,
                "context_dim": 4096,
            })
            config["prediction_type"] = "epsilon"

    elif arch == ModelArch.HUNYUAN_VIDEO:
        if model_type == ModelType.DIT:
            config.update({
                "hidden_size": 3072,
                "depth": 20,            # double blocks
                "depth_single": 40,     # single blocks
                "num_heads": 24,
                "patch_size": 2,
                "context_dim": 4096,    # LLaVA-Llama-3-8B text dim
                "pooled_dim": 768,      # CLIP-L pooled
            })
            config["prediction_type"] = "flow"
            config["dit_type"] = "hunyuan_video"

    elif arch == ModelArch.HUNYUAN_DIT:
        if model_type == ModelType.VAE:
            config.update({
                "in_channels": 3,
                "latent_channels": 4,
                "scaling_factor": 0.13025,  # Uses SDXL VAE
            })
        elif model_type == ModelType.DIT:
            config.update({
                "hidden_size": 1408,
                "depth": 40,            # cross-attn blocks (encoder-decoder)
                "num_heads": 16,
                "head_dim": 88,
                "patch_size": 2,
                "context_dim": 1024,    # bilingual CLIP + mT5 projected
                "out_channels": 8,      # learn_sigma (4 mean + 4 logvar)
            })
            config["prediction_type"] = "v"
            config["dit_type"] = "hunyuan_dit"

    elif arch == ModelArch.LTX_VIDEO:
        if model_type == ModelType.VAE:
            config.update({
                "in_channels": 3,
                "latent_channels": 128,
                "scaling_factor": 1.0,
            })
        elif model_type == ModelType.DIT:
            config.update({
                "hidden_size": 2048,
                "depth": 28,            # cross-attn blocks
                "num_heads": 32,
                "head_dim": 64,
                "patch_size": 1,
                "context_dim": 4096,    # T5-XXL text dim
                "in_channels": 128,
                "out_channels": 128,
            })
            config["prediction_type"] = "flow"
            config["dit_type"] = "ltx_video"

    elif arch == ModelArch.LUMINA2:
        if model_type == ModelType.VAE:
            config.update({
                "in_channels": 3,
                "latent_channels": 16,
                "scaling_factor": 0.3611,   # Uses FLUX VAE
                "shift_factor": 0.1159,
            })
        elif model_type == ModelType.DIT:
            config.update({
                "hidden_size": 2304,
                "depth": 26,            # main joint blocks
                "num_heads": 24,
                "head_dim": 96,
                "patch_size": 2,
                "context_dim": 2304,    # Gemma-2-2B text dim
                "num_kv_heads": 8,      # GQA: 24 Q heads, 8 KV heads
            })
            config["prediction_type"] = "flow"
            config["dit_type"] = "lumina2"

    elif arch == ModelArch.MOCHI:
        if model_type == ModelType.DIT:
            config.update({
                "hidden_size": 3072,
                "depth": 48,            # asymmetric blocks
                "num_heads": 24,
                "head_dim": 128,
                "patch_size": 2,
                "context_dim": 4096,    # T5-XXL text dim
                "in_channels": 12,
                "out_channels": 12,
            })
            config["prediction_type"] = "flow"
            config["dit_type"] = "mochi"

    elif arch == ModelArch.QWEN_IMAGE_21:
        if model_type == ModelType.DIT:
            config.update({"dit_type": "qwen_image_21", "hidden_size": 4096,
                           "depth": 32, "num_heads": 32, "head_dim": 128,
                           "patch_size": 1, "in_channels": 64, "out_channels": 64,
                           "prediction_type": "flow"})

    elif arch in (ModelArch.QWEN_IMAGE, ModelArch.QWEN_IMAGE_EDIT):
        if model_type == ModelType.DIT:
            edit_variant = arch == ModelArch.QWEN_IMAGE_EDIT
            config["dit_type"] = "qwen_image_edit" if edit_variant else "qwen_image"
            config.update({
                "hidden_size": 3072,
                "depth": 60,
                "num_heads": 24,
                "head_dim": 128,
                "patch_size": 2,
                "in_channels": 16,
            })
            config["prediction_type"] = "flow"

    elif arch == ModelArch.CHROMA:
        if model_type == ModelType.VAE:
            config.update({
                "in_channels": 3,
                "latent_channels": 16,
                "scaling_factor": 0.3611,
                "shift_factor": 0.1159,
            })
        elif model_type == ModelType.DIT:
            config.update({
                "hidden_size": 3072,
                "depth": 19,            # double blocks
                "depth_single": 38,     # single blocks
                "num_heads": 24,
                "head_dim": 128,
                "patch_size": 2,
                "in_channels": 16,
            })
            config["prediction_type"] = "flow"
            config["dit_type"] = "chroma"

    elif arch == ModelArch.Z_IMAGE:
        if model_type == ModelType.DIT:
            config.update({
                "hidden_size": 3840,
                "depth": 30,            # main layers
                "num_heads": 30,
                "head_dim": 128,
                "patch_size": 2,
                "in_channels": 16,
            })
            config["prediction_type"] = "flow"
            config["dit_type"] = "z_image"

    elif arch == ModelArch.SANA:
        if model_type == ModelType.DIT:
            config.update({
                "hidden_size": 2240,
                "depth": 20,
                "num_heads": 20,
                "head_dim": 112,
                "patch_size": 1,
                "context_dim": 2048,
                "in_channels": 32,
            })
            config["prediction_type"] = "flow"
            config["dit_type"] = "sana"

    elif arch == ModelArch.AURAFLOW:
        if model_type == ModelType.DIT:
            config.update({
                "hidden_size": 3072,
                "depth": 4,             # joint (double) blocks
                "depth_single": 32,     # single blocks
                "num_heads": 24,
                "head_dim": 128,
                "patch_size": 2,
                "in_channels": 4,
            })
            config["prediction_type"] = "flow"
            config["dit_type"] = "auraflow"

    elif arch == ModelArch.KOLORS:
        if model_type == ModelType.VAE:
            config.update({
                "in_channels": 3,
                "latent_channels": 4,
                "scaling_factor": 0.13025,  # Uses SDXL VAE
            })
        elif model_type == ModelType.UNET:
            config.update({
                "in_channels": 4,
                "out_channels": 4,
                "model_channels": 320,
                "context_dim": 2048,
                "adm_in_channels": 5632,     # pooled_text[4096] + time_ids[1536]
                "encoder_hid_dim": 4096,     # ChatGLM3 hidden size
            })

    return config


def detect_model_config(loader: SafeTensorsLoader | PyTorchLoader) -> dict[str, Any]:
    """Attempt to detect model configuration from tensor shapes."""
    config = {}
    tensor_names = loader.get_tensor_names()

    # Detect VAE
    if any("encoder" in name and "conv_in" in name for name in tensor_names):
        # Check latent channels from encoder output
        for name in tensor_names:
            if "encoder" in name and "conv_out" in name and "weight" in name:
                tensor = loader.get_tensor(name)
                config["latent_channels"] = tensor.shape[0] // 2  # double_z
                break

    # Detect DC-AE VAE (Deep Compression Autoencoder for Sana)
    if any("decoder.project_in" in name for name in tensor_names):
        config["detected_arch"] = "sana"
        config["vae_type"] = "dcae"
        config["latent_channels"] = 32
        config["scaling_factor"] = 0.41407

    # Detect U-Net
    if any("input_blocks" in name for name in tensor_names):
        for name in tensor_names:
            if "input_blocks.0.0.weight" in name:
                tensor = loader.get_tensor(name)
                config["in_channels"] = tensor.shape[1]
                config["model_channels"] = tensor.shape[0]
                break

    # Detect DiT/FLUX (FLUX-original: double_blocks, HF diffusers: transformer_blocks + single_transformer_blocks)
    has_double_blocks = any("double_blocks" in name for name in tensor_names)
    has_single_transformer = any("single_transformer_blocks" in name for name in tensor_names)
    if has_double_blocks or has_single_transformer:
        # FLUX architecture (original or HF diffusers naming)
        if has_double_blocks:
            for name in tensor_names:
                if "double_blocks.0.img_attn.qkv.weight" in name:
                    tensor = loader.get_tensor(name)
                    config["hidden_size"] = tensor.shape[1]
                    break
            block_count = sum(1 for name in tensor_names if "double_blocks" in name and ".img_attn.qkv.weight" in name)
            config["depth"] = block_count
        else:
            # HF diffusers: detect hidden_size from context_embedder or to_q
            for name in tensor_names:
                if "context_embedder.weight" in name:
                    tensor = loader.get_tensor(name)
                    config["hidden_size"] = tensor.shape[0]
                    break
                if "transformer_blocks.0.attn.to_q.weight" in name:
                    tensor = loader.get_tensor(name)
                    config["hidden_size"] = tensor.shape[0]
                    break
            # Count double blocks (transformer_blocks excluding single_transformer_blocks)
            block_count = sum(1 for name in tensor_names
                             if "transformer_blocks." in name
                             and "single_transformer_blocks" not in name
                             and ".attn.to_q.weight" in name)
            config["depth"] = block_count

    # Detect SD3 DiT (diffusers: transformer_blocks.*, ComfyUI: joint_blocks.*)
    elif (any("transformer_blocks" in name for name in tensor_names) or
          any("joint_blocks" in name for name in tensor_names)):
        for name in tensor_names:
            # HF diffusers naming
            if "transformer_blocks.0.attn.to_q.weight" in name:
                tensor = loader.get_tensor(name)
                config["hidden_size"] = tensor.shape[1]
                break
            # ComfyUI naming (after prefix stripping)
            if "joint_blocks.0.x_block.attn.proj.weight" in name:
                tensor = loader.get_tensor(name)
                config["hidden_size"] = tensor.shape[0]
                break
        # Count blocks
        block_count = sum(1 for name in tensor_names
                         if "transformer_blocks." in name and ".attn.to_q.weight" in name)
        if block_count == 0:
            block_count = sum(1 for name in tensor_names
                             if "joint_blocks." in name and ".x_block.attn.proj.weight" in name)
        if block_count > 0:
            config["depth"] = block_count

    # Detect Wan DiT (cross-attention blocks with self_attn + cross_attn)
    if any("blocks" in name and "cross_attn" in name for name in tensor_names):
        for name in tensor_names:
            # Try both .q.weight (ComfyUI) and .q_proj.weight (legacy) naming
            if ("blocks.0.self_attn.q.weight" in name or
                "blocks.0.self_attn.q_proj.weight" in name):
                tensor = loader.get_tensor(name)
                config["hidden_size"] = tensor.shape[0]
                # Wan always uses head_dim=128
                config["num_heads"] = tensor.shape[0] // 128
                break
        block_count = sum(1 for name in tensor_names
                         if "blocks." in name and
                         (".self_attn.q.weight" in name or ".self_attn.q_proj.weight" in name))
        if block_count > 0:
            config["depth"] = block_count

    # Detect PixArt-Sigma DiT (adaln_single + scale_shift_table)
    if any("adaln_single" in name for name in tensor_names):
        for name in tensor_names:
            if "transformer_blocks.0.attn1.to_q.weight" in name:
                tensor = loader.get_tensor(name)
                config["hidden_size"] = tensor.shape[0]
                break
        block_count = sum(1 for name in tensor_names
                         if "transformer_blocks." in name and ".scale_shift_table" in name)
        if block_count > 0:
            config["depth"] = block_count

    # Detect HunyuanVideo DiT (token refiner is unique to HunyuanVideo)
    has_token_refiner = (any("individual_token_refiner" in name for name in tensor_names) or
                         any("context_embedder.token_refiner" in name for name in tensor_names))
    if has_token_refiner:
        for name in tensor_names:
            # HF diffusers naming: transformer_blocks.0.attn.to_q.weight
            if "transformer_blocks.0.attn.to_q.weight" in name:
                tensor = loader.get_tensor(name)
                config["hidden_size"] = tensor.shape[0]
                break
            # Tencent original naming: double_blocks.0.img_attn.qkv.weight
            if "double_blocks.0.img_attn.qkv.weight" in name:
                tensor = loader.get_tensor(name)
                config["hidden_size"] = tensor.shape[1]
                break
        # Count double blocks (try HF diffusers first, then Tencent original)
        double_count = sum(1 for name in tensor_names
                          if "transformer_blocks." in name and ".attn.to_q.weight" in name)
        if double_count == 0:
            double_count = sum(1 for name in tensor_names
                              if "double_blocks." in name and ".img_attn.qkv.weight" in name)
        # Count single blocks
        single_count = sum(1 for name in tensor_names
                          if "single_transformer_blocks." in name and ".attn.to_q.weight" in name)
        if single_count == 0:
            single_count = sum(1 for name in tensor_names
                              if "single_blocks." in name and ".linear1.weight" in name)
        if double_count > 0:
            config["depth"] = double_count
        if single_count > 0:
            config["depth_single"] = single_count
        config["detected_arch"] = "hunyuan_video"

    # Detect Lumina-Image 2.0 DiT (time_caption_embed is unique to Lumina 2.0)
    if any("time_caption_embed." in name for name in tensor_names):
        for name in tensor_names:
            if "layers.0.attn.to_q.weight" in name:
                tensor = loader.get_tensor(name)
                config["hidden_size"] = tensor.shape[0]
                break
        layer_count = sum(1 for name in tensor_names
                         if "layers." in name and ".norm1.linear.weight" in name)
        if layer_count > 0:
            config["depth"] = layer_count
        config["detected_arch"] = "lumina2"

    # Detect Mochi DiT (pos_frequencies is unique learned per-head RoPE tensor)
    if any("pos_frequencies" in name for name in tensor_names):
        for name in tensor_names:
            # HF diffusers naming: transformer_blocks.0.attn1.to_q.weight
            if "transformer_blocks.0.attn1.to_q.weight" in name:
                tensor = loader.get_tensor(name)
                config["hidden_size"] = tensor.shape[0]
                break
            # Genmo original naming: blocks.0.attn.qkv_x.weight
            if "blocks.0.attn.qkv_x.weight" in name:
                tensor = loader.get_tensor(name)
                config["hidden_size"] = tensor.shape[1]
                break
        # Count blocks (try HF diffusers first, then Genmo original)
        block_count = sum(1 for name in tensor_names
                         if "transformer_blocks." in name and ".attn1.to_q.weight" in name)
        if block_count == 0:
            block_count = sum(1 for name in tensor_names
                             if ".mod_x.weight" in name and name.startswith("blocks."))
        if block_count > 0:
            config["depth"] = block_count
        config["detected_arch"] = "mochi"

    # Detect Qwen-Image-2.1 first.  It retains transformer_blocks naming but
    # has shared modulation.1 and txt_in.text_norm instead of per-block img_mod.
    if (any(name == "modulation.1.weight" for name in tensor_names) and
            any(name == "txt_in.text_norm.weight" for name in tensor_names)):
        config["depth"] = sum(1 for name in tensor_names if name.startswith("transformer_blocks.") and ".attn.to_q.weight" in name) or 32
        config["hidden_size"] = 4096
        config["detected_arch"] = "qwen_image_21"

    # Detect Qwen-Image MMDiT (transformer_blocks with img_mod and txt_norm)
    if (any("transformer_blocks.0.img_mod.1.weight" in name for name in tensor_names) and
            any("txt_norm.weight" in name for name in tensor_names)):
        for name in tensor_names:
            if "transformer_blocks.0.attn.to_q.weight" in name:
                tensor = loader.get_tensor(name)
                config["hidden_size"] = tensor.shape[0]
                break
        block_count = sum(1 for name in tensor_names
                         if "transformer_blocks." in name and ".attn.to_q.weight" in name)
        if block_count > 0:
            config["depth"] = block_count
        config["detected_arch"] = "qwen_image"

    # Detect Chroma DiT (FLUX-like with distilled_guidance_layer)
    if any("distilled_guidance_layer.in_proj.weight" in name for name in tensor_names):
        # Detect hidden_size from either FLUX-original or HF diffusers naming
        for name in tensor_names:
            if "double_blocks.0.img_attn.qkv.weight" in name:
                tensor = loader.get_tensor(name)
                config["hidden_size"] = tensor.shape[1]
                break
            elif name == "context_embedder.weight":
                tensor = loader.get_tensor(name)
                config["hidden_size"] = tensor.shape[0]
                break
        # Count blocks from FLUX-original naming
        double_count = sum(1 for name in tensor_names
                          if "double_blocks." in name and ".img_attn.qkv.weight" in name)
        single_count = sum(1 for name in tensor_names
                          if "single_blocks." in name and ".linear1.weight" in name)
        # Fall back to HF diffusers naming (exclude single_transformer_blocks from double count)
        if double_count == 0:
            double_count = sum(1 for name in tensor_names
                              if "transformer_blocks." in name and "single_transformer_blocks." not in name
                              and ".attn.to_q.weight" in name)
        if single_count == 0:
            single_count = sum(1 for name in tensor_names
                              if "single_transformer_blocks." in name and ".attn.to_q.weight" in name)
        if double_count > 0:
            config["depth"] = double_count
        if single_count > 0:
            config["depth_single"] = single_count
        config["detected_arch"] = "chroma"

    # Detect Z-Image S3-DiT (x_embedder + t_embedder.mlp + adaLN_modulation)
    # HF uses all_x_embedder.{res}.weight and adaLN_modulation (capital LN)
    has_x_embedder = any("x_embedder" in name and "weight" in name for name in tensor_names)
    has_t_embedder = any("t_embedder.mlp.0.weight" in name for name in tensor_names)
    has_adaln = any("layers.0.adaLN_modulation" in name or "layers.0.adaln_modulation" in name
                     for name in tensor_names)
    if (has_x_embedder and has_t_embedder and has_adaln):
        for name in tensor_names:
            if "layers.0.attention.to_q.weight" in name or "layers.0.attn.q_proj.weight" in name:
                tensor = loader.get_tensor(name)
                config["hidden_size"] = tensor.shape[0]
                break
        layer_count = sum(1 for name in tensor_names
                         if "layers." in name and (".adaLN_modulation." in name or ".adaln_modulation." in name)
                         and ".0.weight" in name)
        if layer_count > 0:
            config["depth"] = layer_count
        config["detected_arch"] = "z_image"

    # Detect Sana DiT (GLUMBConv FFN is unique to Sana: transformer_blocks.0.ff.conv_inverted.weight)
    if any("transformer_blocks.0.ff.conv_inverted.weight" in name for name in tensor_names):
        for name in tensor_names:
            if "transformer_blocks.0.attn1.to_q.weight" in name:
                tensor = loader.get_tensor(name)
                config["hidden_size"] = tensor.shape[0]
                break
        block_count = sum(1 for name in tensor_names
                         if "transformer_blocks." in name and ".scale_shift_table" in name)
        if block_count > 0:
            config["depth"] = block_count
        config["detected_arch"] = "sana"

    # AuraFlow: has joint_transformer_blocks (unique naming)
    if any(k.startswith("joint_transformer_blocks.") for k in tensor_names):
        config["detected_arch"] = "auraflow"

    # Detect text encoder
    if any("text_model.encoder.layers" in name for name in tensor_names):
        for name in tensor_names:
            if "text_model.encoder.layers.0.self_attn.q_proj.weight" in name:
                tensor = loader.get_tensor(name)
                # Only set hidden_size if not already set by DiT/FLUX/SD3 detector
                if "hidden_size" not in config:
                    config["hidden_size"] = tensor.shape[0]
                break
        # Count layers
        layer_count = sum(1 for name in tensor_names if "text_model.encoder.layers" in name and ".self_attn.q_proj.weight" in name)
        config["num_layers"] = layer_count

    return config


# =============================================================================
# Filter Functions
# =============================================================================

def filter_tensors_by_type(
    tensor_names: list[str],
    model_type: ModelType,
    arch: ModelArch
) -> list[str]:
    """Filter tensor names to only include those for the specified model type."""
    filtered = []

    for name in tensor_names:
        include = False

        if model_type == ModelType.VAE:
            # "bn." is the FLUX2 patchification BatchNorm as BFL ships it
            # (bn.running_mean/var); "batch_norm" is the same thing in older
            # exports. Match "bn." at the start only -- a substring match would
            # also catch names like "attn.bnorm" if one ever appeared.
            #
            # A full SD1.5/SDXL checkpoint also carries CLIP text-encoder
            # tensors whose names contain "encoder"
            # (e.g. cond_stage_model.transformer.text_model.encoder.*).
            # Those have no VAE mapping, so including them aborts the
            # documented "convert the VAE out of a full checkpoint" flow with
            # an "Incomplete conversion" error. Exclude text-encoder names
            # before applying the VAE include test.
            text_encoder_prefixes = (
                "cond_stage_model.",
                "conditioner.embedders.",
                "text_encoders.",
                "text_model.",
            )
            is_text_encoder = "text_model" in name or name.startswith(text_encoder_prefixes)
            include = not is_text_encoder and (
                any(x in name for x in ["encoder", "decoder", "quant_conv", "post_quant_conv", "batch_norm"])
                or name.startswith("bn."))
        elif model_type == ModelType.UNET:
            if arch in (ModelArch.SDXL, ModelArch.KOLORS):
                include = any(x in name for x in [
                    "down_blocks", "mid_block", "up_blocks", "time_embedding",
                    "add_embedding", "conv_in", "conv_out", "conv_norm_out",
                    "encoder_hid_proj"])
            else:
                include = any(x in name for x in ["input_blocks", "middle_block", "output_blocks", "time_embed", "out."])
        elif model_type == ModelType.DIT:
            if arch in (ModelArch.FLUX, ModelArch.FLUX2):
                include = any(x in name for x in [
                    "double_blocks", "single_blocks", "x_embedder", "time_in",
                    "vector_in", "guidance_in", "txt_in", "final_layer",
                    # HF Diffusers naming
                    "transformer_blocks", "single_transformer_blocks",
                    "context_embedder", "proj_out",
                ])
            elif arch == ModelArch.QWEN_IMAGE_21:
                include = name.startswith(("img_in.", "txt_in.", "modulation.",
                                           "norm_out.", "proj_out.", "time_text_embed.",
                                           "transformer_blocks."))
            elif arch == ModelArch.SD3:
                include = any(x in name for x in [
                    "transformer_blocks", "pos_embed", "time_text_embed",
                    "context_embedder", "norm_out", "proj_out",
                    # ComfyUI format (after prefix stripping)
                    "joint_blocks", "final_layer",
                    "t_embedder", "y_embedder", "x_embedder",
                ])
            elif arch in (ModelArch.WAN, ModelArch.WAN_MOE):
                include = any(x in name for x in [
                    "blocks.", "time_embedding", "time_projection",
                    "patch_embedding", "text_embedding",
                    "head.", "final_layer"
                ])
            elif arch == ModelArch.KREA2:
                # Mirror ships original-Krea names; the transformer/ folder holds
                # nothing but DiT tensors, so accept every known top-level family.
                include = name.startswith((
                    "blocks.", "txtfusion.", "txtmlp.", "tmlp.", "tproj.",
                    "first.", "last.",
                ))
            elif arch == ModelArch.LTX2:
                # transformer/ and connectors/ hold nothing but DiT tensors, so
                # the MAP is the filter: everything is offered to it, and a name
                # it does not know aborts the conversion instead of being
                # dropped here where nothing would report it.
                include = True
            elif arch == ModelArch.PIXART:
                include = any(x in name for x in [
                    "adaln_single", "caption_projection",
                    "pos_embed", "transformer_blocks",
                    "norm_out", "proj_out", "scale_shift_table"
                ])
            elif arch == ModelArch.HUNYUAN_VIDEO:
                include = any(x in name for x in [
                    # Tencent original naming
                    "double_blocks", "single_blocks", "img_in",
                    "txt_in", "time_in", "vector_in", "guidance_in",
                    "final_layer", "individual_token_refiner",
                    # HF diffusers naming
                    "transformer_blocks", "single_transformer_blocks",
                    "x_embedder", "context_embedder",
                    "time_text_embed", "norm_out", "proj_out"
                ])
            elif arch == ModelArch.LTX_VIDEO:
                include = any(x in name for x in [
                    "adaln_single", "caption_projection",
                    "proj_in", "proj_out",
                    "transformer_blocks", "norm_out"
                ])
            elif arch == ModelArch.HUNYUAN_DIT:
                include = any(x in name for x in [
                    "blocks.", "time_extra_emb", "mlp_t5",
                    "text_embedding_padding", "pooler.",
                    "extra_embedder", "x_embedder",
                    "final_layer"
                ])
            elif arch == ModelArch.LUMINA2:
                include = any(x in name for x in [
                    "time_caption_embed", "x_embedder",
                    "context_refiner", "noise_refiner",
                    "layers.", "norm_out"
                ])
            elif arch == ModelArch.MOCHI:
                include = any(x in name for x in [
                    # Genmo original naming
                    "blocks.", "t_embedder", "x_embedder",
                    "t5_y_embedder", "t5_yproj",
                    "pos_frequencies", "final_layer",
                    # HF diffusers naming
                    "transformer_blocks", "time_embed.",
                    "patch_embed.", "norm_out", "proj_out"
                ])
            elif arch in (ModelArch.QWEN_IMAGE, ModelArch.QWEN_IMAGE_EDIT):
                include = any(x in name for x in [
                    "transformer_blocks", "img_in",
                    "txt_in", "time_text_embed",
                    "txt_norm", "proj_out", "norm_out"
                ])
            elif arch == ModelArch.CHROMA:
                include = any(x in name for x in [
                    "double_blocks", "single_blocks", "x_embedder", "time_in",
                    "vector_in", "guidance_in", "txt_in", "final_layer",
                    "distilled_guidance_layer",
                    # HF diffusers naming
                    "transformer_blocks", "single_transformer_blocks",
                    "context_embedder", "proj_out",
                ])
            elif arch == ModelArch.Z_IMAGE:
                include = any(x in name for x in [
                    "layers.", "noise_refiner", "context_refiner",
                    "x_embedder", "all_x_embedder", "t_embedder",
                    "cap_embedder", "cap_pad_token", "x_pad_token",
                    "final_layer", "all_final_layer"
                ])
            elif arch == ModelArch.SANA:
                include = any(x in name for x in [
                    "patch_embed", "caption_projection", "caption_norm",
                    "time_embed", "scale_shift_table", "proj_out",
                    "transformer_blocks"
                ])
            elif arch == ModelArch.AURAFLOW:
                include = any(x in name for x in [
                    "joint_transformer_blocks", "single_transformer_blocks",
                    "pos_embed", "proj.", "register_tokens",
                    "context_embedder", "time_step_proj", "time_step_embed",
                    "norm_out", "proj_out",
                ])
        elif model_type == ModelType.TEXT_ENCODER:
            include = any(x in name for x in ["text_model", "text_projection"])
        elif model_type == ModelType.FULL:
            include = True  # Include all tensors

        if include:
            filtered.append(name)

    return filtered


# =============================================================================
# Main Conversion
# =============================================================================

def convert_model(
    input_path: Path,
    output_path: Path,
    model_type: ModelType,
    arch: ModelArch,
    output_type: str = "f16",
    config_override: dict[str, Any] | None = None,
    source_prefix: str | None = None,
    extra_inputs: Sequence[Path] | None = None,
):
    """Convert a diffusion model to GGUF format.

    `extra_inputs` are additional weight files merged into the same output;
    LTX-2.5 uses it for the `connectors/` shards, which the community GGUF
    bundles alongside the transformer.
    """
    logger.info(f"Converting {input_path} to {output_path}")
    logger.info(f"Model type: {model_type.name}, Architecture: {arch.name}, Output type: {output_type}")

    # Load input file (support directories with sharded safetensors)
    if input_path.is_dir():
        st_files = sorted(input_path.glob("*.safetensors"))
        if not st_files:
            raise ValueError(f"No .safetensors files found in directory: {input_path}")
        input_path = st_files[0]
        logger.info(f"Using safetensors file from directory: {input_path}")
    if input_path.suffix == ".safetensors":
        loader = SafeTensorsLoader(input_path)
    elif input_path.suffix in [".pt", ".pth", ".bin"]:
        loader = PyTorchLoader(input_path)
    else:
        raise ValueError(f"Unsupported input format: {input_path.suffix}")

    # Extra weight files merged into the same GGUF (LTX-2.5 connectors).
    loaders = [loader]
    for extra in (extra_inputs or []):
        extra = Path(extra)
        if extra.is_dir():
            extra_files = sorted(extra.glob("*.safetensors"))
            if not extra_files:
                raise ValueError(f"No .safetensors files found in directory: {extra}")
            extra = extra_files[0]
        logger.info(f"Additional input: {extra}")
        loaders.append(SafeTensorsLoader(extra))

    # Get tensor names and filter. `owner` maps every name back to the loader
    # that has it; a name in two inputs is a conversion bug, not a merge.
    owner: dict[str, Any] = {}
    all_tensor_names = []
    for ld in loaders:
        for n in ld.get_tensor_names():
            if n in owner:
                raise ValueError(f"tensor {n!r} is present in more than one input file")
            owner[n] = ld
            all_tensor_names.append(n)
    logger.info(f"Found {len(all_tensor_names)} tensors in input file(s)")

    source_names = {n: n for n in all_tensor_names}

    # Apply source prefix filter (e.g., "text_encoders.clip_l" to extract CLIP-L from ComfyUI SD3)
    if source_prefix:
        all_tensor_names = [n for n in all_tensor_names if n.startswith(source_prefix)]
        # ComfyUI checkpoints commonly wrap the component under a namespace;
        # mappings are expressed relative to that component root.
        if source_prefix.endswith("."):
            source_names = {n[len(source_prefix):]: n for n in all_tensor_names}
            all_tensor_names = list(source_names)
        logger.info(f"Filtered by source prefix '{source_prefix}': {len(all_tensor_names)} tensors")

    tensor_names = filter_tensors_by_type(all_tensor_names, model_type, arch)
    logger.info(f"Filtered to {len(tensor_names)} tensors for {model_type.name}")

    if len(tensor_names) == 0:
        raise ValueError(f"No tensors found for model type {model_type.name}")

    # Get configuration
    config = get_default_config(model_type, arch)
    detected_config = detect_model_config(loader)
    config.update(detected_config)
    if arch == ModelArch.KREA2:
        distilled = krea2_read_distilled(input_path)
        if distilled is None:
            logger.warning(
                "krea2: no is_distilled in transformer/config.json; the GGUF will carry "
                "no diffusion.krea2_distilled key and will load as Krea-2-Turbo")
        else:
            logger.info(f"krea2: is_distilled={distilled} "
                        f"({'Krea-2-Turbo' if distilled else 'Krea-2 Base'})")
            config["krea2_distilled"] = distilled
    if config_override:
        config.update(config_override)

    logger.info(f"Model configuration: {config}")

    # Get tensor name mapping
    mapping = TensorNameMapper.get_mapper(model_type, arch)

    # Create GGUF writer
    writer = DiffusionGGUFWriter(output_path, model_type, arch, output_type)
    writer.add_metadata(config)

    if arch == ModelArch.LTX2:
        # ltx2_load() takes every architectural constant from this one string
        # KV and refuses a file without it.
        conn_dir = (Path(extra_inputs[0]) if extra_inputs else input_path)
        if not conn_dir.is_dir():
            conn_dir = conn_dir.parent
        t_cfg, c_cfg, s_cfg = ltx2_read_json_configs(input_path.parent, conn_dir)
        ltx2_config_kv = ltx2_build_config_kv(t_cfg, c_cfg, s_cfg, all_tensor_names)
        ltx2_cfg = json.loads(ltx2_config_kv)
        writer.add_string_kv("config", ltx2_config_kv)

    # Convert tensors
    converted_count = 0
    skipped_count = 0
    emitted_names: list[str] = []

    for name in tensor_names:
        source_name = source_names[name]
        if arch == ModelArch.KREA2 and name.endswith((".comfy_quant", ".weight_scale")):
            base = name.rsplit(".", 1)[0]
            if base + ".weight" not in source_names:
                raise ValueError(f"Orphan quantization metadata: {name}")
            continue
        if arch == ModelArch.LTX2 and ltx2_is_ignored(name):
            logger.debug(f"Skipping ignore-listed tensor: {name}")
            continue

        # Map tensor name
        gguf_name = TensorNameMapper.map_name(name, mapping)
        if gguf_name is None:
            if arch in (ModelArch.LTX2, ModelArch.KREA2):
                # The loader resolves by name and refuses unclaimed tensors, so a
                # name this map does not know is a divergence, not a spare part.
                # Abort before writer.write(), i.e. before any file exists.
                raise ValueError(
                    f"{arch.name}: no mapping for source tensor {name!r}. Either the map is "
                    "behind this checkpoint or the wrong directory was passed; converting "
                    "without it would silently ship an incomplete model. Add a rule to "
                    "DIT_LTX2_MAP or an entry to DIT_LTX2_IGNORE.")
            logger.debug(f"Skipping unmapped tensor: {name}")
            skipped_count += 1
            continue

        # Load and add tensor
        try:
            tensor = owner[source_name].get_tensor(source_name)
            if arch == ModelArch.KREA2 and name.endswith(".weight"):
                scale_name = source_name[:-len("weight")] + "weight_scale"
                quant_name = source_name[:-len("weight")] + "comfy_quant"
                if quant_name in owner:
                    spec = json.loads(owner[quant_name].get_tensor(quant_name).tobytes())
                    if spec != {"format": "float8_e4m3fn"} or scale_name not in owner:
                        raise ValueError(f"Unsupported quantization metadata for {name}: {spec}")
                if scale_name in owner:
                    scale = owner[scale_name].get_tensor(scale_name)
                    if scale.size != 1 or not np.isfinite(scale).all() or (scale <= 0).any():
                        raise ValueError(f"Invalid FP8 scale for {name}")
                    tensor = tensor.astype(np.float32) * scale
            if not np.isfinite(tensor).all():
                raise ValueError(f"Non-finite tensor: {name}")
            # GGUF only supports up to 4D tensors - reshape 5D Conv3d weights to 2D
            if len(tensor.shape) > 4:
                original_shape = tensor.shape
                tensor = tensor.reshape(tensor.shape[0], -1)
                logger.info(f"Reshaped {gguf_name}: {original_shape} -> {tensor.shape}")
            keep_f32 = False
            if arch == ModelArch.KREA2:
                gguf_name, tensor = krea2_transform_tensor(gguf_name, tensor)
                keep_f32 = krea2_keep_f32(gguf_name)
            elif arch == ModelArch.LTX2:
                keep_f32 = ltx2_keep_f32(gguf_name)
            writer.add_tensor(gguf_name, tensor, keep_f32=keep_f32)
            converted_count += 1
            emitted_names.append(gguf_name)
            logger.debug(f"Converted: {name} -> {gguf_name} {tensor.shape}")
        except Exception as e:
            if arch in (ModelArch.LTX2, ModelArch.KREA2):
                # A per-tensor failure here means the output would be short by
                # exactly that tensor -- and short files still load.
                raise RuntimeError(
                    f"{arch.name}: failed to convert tensor {name!r} -> {gguf_name!r}: {e}") from e
            logger.warning(f"Failed to convert tensor {name}: {e}")
            skipped_count += 1

    logger.info(f"Converted {converted_count} tensors, skipped {skipped_count}")

    if arch == ModelArch.LTX2:
        ltx2_verify_emitted(
            emitted_names,
            expected=sum(1 for n in tensor_names if not ltx2_is_ignored(n)),
            use_embeddings_connector=bool(
                ltx2_cfg["transformer"]["use_embeddings_connector"]))

    if converted_count == 0 or skipped_count:
        raise ValueError(f"Incomplete conversion: {converted_count} converted, {skipped_count} skipped")
    # Write output
    writer.write()
    logger.info(f"Successfully wrote {output_path}")


def convert_full_model(
    input_path: Path,
    output_dir: Path,
    arch: ModelArch,
    output_type: str = "f16",
):
    """Convert all components of a full model to separate GGUF files."""
    if arch == ModelArch.KREA2:
        # This path writes tensors without krea2_transform_tensor (the
        # zero-centered RMSNorm +1 bake), so it would emit a silently wrong
        # model. Krea-2-Turbo converts its DiT on its own.
        raise NotImplementedError(
            "Krea-2-Turbo does not support this conversion path; use --model-type dit --arch krea2")
    if arch == ModelArch.LTX2:
        # This path writes no `config` KV and reads only one input directory,
        # so it cannot produce a loadable LTX-2.5 file.
        raise NotImplementedError(
            "LTX-2.5 does not support this conversion path; use --model-type dit --arch ltx2")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine which components to convert based on architecture
    if arch in [ModelArch.SD15, ModelArch.SDXL, ModelArch.KOLORS]:
        components = [ModelType.VAE, ModelType.UNET, ModelType.TEXT_ENCODER]
    else:
        components = [ModelType.VAE, ModelType.DIT, ModelType.TEXT_ENCODER]

    for component in components:
        output_name = f"{arch.name.lower()}-{component.name.lower()}-{output_type}.gguf"
        output_path = output_dir / output_name

        try:
            convert_model(input_path, output_path, component, arch, output_type)
        except Exception as e:
            logger.warning(f"Failed to convert {component.name}: {e}")


# =============================================================================
# Unified GGUF Output
# =============================================================================

def write_unified_gguf(
    input_path: Path,
    output_path: Path,
    arch: ModelArch,
    output_type: str = "f16",
):
    """
    Write a single unified GGUF file containing all diffusion model components.

    The unified file contains:
    - VAE tensors with prefix "diffusion.vae."
    - Text encoder tensors with prefix "diffusion.text_encoder."
    - Denoiser tensors with prefix "diffusion.unet." or "diffusion.dit." based on model type

    Metadata includes:
    - diffusion.type: Architecture type (sd15, sdxl, flux, sd3)
    - diffusion.components: List of included components
    - diffusion.version: Format version (1)
    """
    if arch == ModelArch.KREA2:
        # This path writes tensors without krea2_transform_tensor (the
        # zero-centered RMSNorm +1 bake), so it would emit a silently wrong
        # model. Krea-2-Turbo converts its DiT on its own.
        raise NotImplementedError(
            "Krea-2-Turbo does not support this conversion path; use --model-type dit --arch krea2")
    if arch == ModelArch.LTX2:
        # This path writes no `config` KV and reads only one input directory,
        # so it cannot produce a loadable LTX-2.5 file.
        raise NotImplementedError(
            "LTX-2.5 does not support this conversion path; use --model-type dit --arch ltx2")
    logger.info(f"Creating unified GGUF: {input_path} -> {output_path}")
    logger.info(f"Architecture: {arch.name}, Output type: {output_type}")

    # Load input file (support directories with sharded safetensors)
    if input_path.is_dir():
        st_files = sorted(input_path.glob("*.safetensors"))
        if not st_files:
            raise ValueError(f"No .safetensors files found in directory: {input_path}")
        input_path = st_files[0]
        logger.info(f"Using safetensors file from directory: {input_path}")
    if input_path.suffix == ".safetensors":
        loader = SafeTensorsLoader(input_path)
    elif input_path.suffix in [".pt", ".pth", ".bin"]:
        loader = PyTorchLoader(input_path)
    else:
        raise ValueError(f"Unsupported input format: {input_path.suffix}")

    all_tensor_names = loader.get_tensor_names()
    logger.info(f"Found {len(all_tensor_names)} tensors in input file")

    # Determine quantization type
    quant_type = QUANT_TYPES.get(output_type, GGMLQuantizationType.F16)
    assert_quant_type_writable(quant_type)

    # Create GGUF writer with arch="diffusion"
    writer = GGUFWriter(path=None, arch="diffusion")

    # Determine which denoiser type based on architecture
    if arch in [ModelArch.SD15, ModelArch.SDXL, ModelArch.KOLORS]:
        denoiser_type = ModelType.UNET
        denoiser_prefix = "diffusion.unet."
    else:
        denoiser_type = ModelType.DIT
        denoiser_prefix = "diffusion.dit."

    # Collect components that are present
    components = []

    # Filter tensors for each component
    vae_tensors = filter_tensors_by_type(all_tensor_names, ModelType.VAE, arch)
    if vae_tensors:
        components.append("vae")

    text_encoder_tensors = filter_tensors_by_type(all_tensor_names, ModelType.TEXT_ENCODER, arch)
    if text_encoder_tensors:
        components.append("text_encoder")

    denoiser_tensors = filter_tensors_by_type(all_tensor_names, denoiser_type, arch)
    if denoiser_tensors:
        components.append("unet" if denoiser_type == ModelType.UNET else "dit")

    logger.info(f"Components found: {components}")

    # Write metadata
    arch_str_map = {ModelArch.PIXART: "pixart_sigma"}
    arch_str = arch_str_map.get(arch, arch.name.lower())
    writer.add_string("diffusion.type", arch_str)
    writer.add_array("diffusion.components", components)
    writer.add_uint32("diffusion.version", 1)

    # Add component presence flags for backward compatibility
    writer.add_bool("diffusion.has_vae", "vae" in components)
    writer.add_bool("diffusion.has_unet", "unet" in components)
    writer.add_bool("diffusion.has_dit", "dit" in components)
    writer.add_bool("diffusion.has_text_encoder", "text_encoder" in components)
    writer.add_bool("diffusion.has_text_encoder_2", "text_encoder_2" in components)

    # Add general metadata
    writer.add_string(Keys.General.NAME, f"{arch_str}-unified")
    writer.add_string(Keys.General.ARCHITECTURE, "diffusion")

    # Add model name for display purposes
    model_names = {
        ModelArch.SD15: "Stable Diffusion 1.5",
        ModelArch.SDXL: "Stable Diffusion XL",
        ModelArch.FLUX: "FLUX.1",
        ModelArch.FLUX2: "FLUX.2",
        ModelArch.SD3: "Stable Diffusion 3",
        ModelArch.WAN: "Wan 2.1/2.2",
        ModelArch.WAN_MOE: "Wan 2.2 MoE",
        ModelArch.PIXART: "PixArt-Sigma",
        ModelArch.HUNYUAN_VIDEO: "HunyuanVideo 1.0",
        ModelArch.HUNYUAN_DIT: "Hunyuan-DiT",
        ModelArch.LTX_VIDEO: "LTX-Video",
        ModelArch.LUMINA2: "Lumina-Image 2.0",
        ModelArch.QWEN_IMAGE: "Qwen-Image",
        ModelArch.CHROMA: "Chroma",
        ModelArch.Z_IMAGE: "Z-Image",
        ModelArch.SANA: "Sana",
        ModelArch.AURAFLOW: "AuraFlow",
        ModelArch.KOLORS: "Kolors",
    }
    writer.add_string("diffusion.model.name", model_names.get(arch, "Unknown"))

    # Get configurations for each component
    vae_config = get_default_config(ModelType.VAE, arch)
    denoiser_config = get_default_config(denoiser_type, arch)
    text_encoder_config = get_default_config(ModelType.TEXT_ENCODER, arch)

    # Add VAE metadata
    if "scaling_factor" in vae_config:
        writer.add_float32(Keys.Diffusion.VAE.SCALING_FACTOR, vae_config["scaling_factor"])
    if "shift_factor" in vae_config:
        writer.add_float32(Keys.Diffusion.VAE.SHIFT_FACTOR, vae_config["shift_factor"])
    if "latent_channels" in vae_config:
        writer.add_uint32(Keys.Diffusion.VAE.Encoder.OUT_CHANNELS, vae_config["latent_channels"])

    # Add denoiser metadata
    if denoiser_type == ModelType.UNET:
        if "in_channels" in denoiser_config:
            writer.add_uint32(Keys.Diffusion.UNet.IN_CHANNELS, denoiser_config["in_channels"])
        if "model_channels" in denoiser_config:
            writer.add_uint32(Keys.Diffusion.UNet.MODEL_CHANNELS, denoiser_config["model_channels"])
        if "context_dim" in denoiser_config:
            writer.add_uint32(Keys.Diffusion.UNet.CONTEXT_DIM, denoiser_config["context_dim"])
    else:
        if "hidden_size" in denoiser_config:
            writer.add_uint32(Keys.Diffusion.DiT.HIDDEN_SIZE, denoiser_config["hidden_size"])
        if "depth" in denoiser_config:
            writer.add_uint32(Keys.Diffusion.DiT.DEPTH, denoiser_config["depth"])
        if "num_heads" in denoiser_config:
            writer.add_uint32(Keys.Diffusion.DiT.NUM_HEADS, denoiser_config["num_heads"])

    # Add text encoder metadata
    if "hidden_size" in text_encoder_config:
        writer.add_uint32(Keys.Diffusion.TextEncoder.HIDDEN_SIZE, text_encoder_config["hidden_size"])
    if "num_layers" in text_encoder_config:
        writer.add_uint32(Keys.Diffusion.TextEncoder.NUM_LAYERS, text_encoder_config["num_layers"])

    # Helper function to add tensors with optional quantization
    def add_tensor_with_quant(name: str, tensor: np.ndarray):
        """Add a tensor with appropriate quantization."""
        should_quantize = (
            len(tensor.shape) >= 2 and
            tensor.shape[-1] % 32 == 0 and
            quant_type not in [GGMLQuantizationType.F32, GGMLQuantizationType.F16, GGMLQuantizationType.BF16]
        )

        if should_quantize:
            try:
                tensor = tensor.astype(np.float32)
                quantized = gguf.quants.quantize(tensor, quant_type)
                writer.add_tensor(name, quantized, raw_dtype=quant_type)
            except Exception as e:
                # NO F16 FALLBACK. An unencodable --outtype is refused up front
                # by assert_quant_type_writable; anything reaching here is a
                # genuine per-tensor failure and must stop the conversion.
                # Until 2026-09-15 this swallowed the exception and wrote F16,
                # so `--outtype q4_k` (which gguf-py cannot encode at all)
                # produced a full-size F16 file under a 4-bit name.
                logger.error(f"Failed to quantize tensor {name}: {e!r}")
                raise
        else:
            if output_type == "f32":
                tensor = tensor.astype(np.float32)
            else:
                tensor = tensor.astype(np.float16)
            writer.add_tensor(name, tensor)

    # Get tensor mappings
    vae_mapping = TensorNameMapper.get_mapper(ModelType.VAE, arch)
    text_encoder_mapping = TensorNameMapper.get_mapper(ModelType.TEXT_ENCODER, arch)
    denoiser_mapping = TensorNameMapper.get_mapper(denoiser_type, arch)

    converted_count = 0
    skipped_count = 0

    # Convert VAE tensors
    logger.info(f"Converting {len(vae_tensors)} VAE tensors...")
    for name in vae_tensors:
        gguf_name = TensorNameMapper.map_name(name, vae_mapping)
        if gguf_name is None:
            logger.debug(f"Skipping unmapped VAE tensor: {name}")
            skipped_count += 1
            continue
        try:
            tensor = loader.get_tensor(name)
            add_tensor_with_quant(gguf_name, tensor)
            converted_count += 1
            logger.debug(f"Converted: {name} -> {gguf_name}")
        except Exception as e:
            logger.warning(f"Failed to convert tensor {name}: {e}")
            skipped_count += 1

    # Convert text encoder tensors
    logger.info(f"Converting {len(text_encoder_tensors)} text encoder tensors...")
    for name in text_encoder_tensors:
        gguf_name = TensorNameMapper.map_name(name, text_encoder_mapping)
        if gguf_name is None:
            logger.debug(f"Skipping unmapped text encoder tensor: {name}")
            skipped_count += 1
            continue
        try:
            tensor = loader.get_tensor(name)
            add_tensor_with_quant(gguf_name, tensor)
            converted_count += 1
            logger.debug(f"Converted: {name} -> {gguf_name}")
        except Exception as e:
            logger.warning(f"Failed to convert tensor {name}: {e}")
            skipped_count += 1

    # Convert denoiser tensors
    logger.info(f"Converting {len(denoiser_tensors)} {denoiser_type.name.lower()} tensors...")
    for name in denoiser_tensors:
        gguf_name = TensorNameMapper.map_name(name, denoiser_mapping)
        if gguf_name is None:
            logger.debug(f"Skipping unmapped denoiser tensor: {name}")
            skipped_count += 1
            continue
        try:
            tensor = loader.get_tensor(name)
            add_tensor_with_quant(gguf_name, tensor)
            converted_count += 1
            logger.debug(f"Converted: {name} -> {gguf_name}")
        except Exception as e:
            logger.warning(f"Failed to convert tensor {name}: {e}")
            skipped_count += 1

    logger.info(f"Converted {converted_count} tensors, skipped {skipped_count}")

    # Write output with proper cleanup
    try:
        writer.write_header_to_file(output_path)
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file(progress=True)
    finally:
        writer.close()

    logger.info(f"Successfully wrote unified GGUF: {output_path}")


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Convert diffusion model weights from SafeTensors/PyTorch to GGUF format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Convert SD1.5 VAE
    python convert-diffusion.py --model-type vae --arch sd15 \\
        --input sd-v1-5-pruned.safetensors --output sd15-vae.gguf

    # Convert SD1.5 U-Net with Q8_0 quantization
    python convert-diffusion.py --model-type unet --arch sd15 \\
        --input sd-v1-5-pruned.safetensors --output sd15-unet-q8_0.gguf \\
        --outtype q8_0

    # Convert FLUX DiT
    python convert-diffusion.py --model-type dit --arch flux \\
        --input flux1-dev.safetensors --output flux-dit.gguf --outtype f16

    # Convert full model to separate files
    python convert-diffusion.py --model-type full --arch sd15 \\
        --input sd-v1-5-pruned.safetensors --output-dir ./output/
        """
    )

    parser.add_argument(
        "--input", "-i",
        type=Path,
        required=True,
        help="Input SafeTensors or PyTorch checkpoint file"
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        help="Output GGUF file path (required unless --model-type full)"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory for full model conversion"
    )
    parser.add_argument(
        "--model-type", "-t",
        type=str,
        choices=["vae", "unet", "dit", "text_encoder", "full"],
        required=True,
        help="Type of model component to convert"
    )
    parser.add_argument(
        "--arch", "-a",
        type=str,
        choices=["sd15", "sdxl", "flux", "flux2", "sd3", "wan", "wan_moe", "pixart", "hunyuan_video", "hunyuan_dit", "ltx_video", "lumina2", "mochi", "qwen_image", "qwen_image_edit", "qwen_image_21", "chroma", "z_image", "sana", "auraflow", "kolors", "krea2", "ltx2"],
        required=True,
        help="Model architecture"
    )
    parser.add_argument(
        "--outtype",
        type=str,
        choices=["f32", "f16", "bf16", "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q4_k", "q5_k", "q6_k"],
        default="f16",
        help="Output quantization type (default: f16)"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output"
    )
    parser.add_argument(
        "--unified",
        action="store_true",
        help="Output single unified GGUF containing all components"
    )
    parser.add_argument(
        "--unified-output",
        type=Path,
        default=None,
        help="Output path for unified GGUF (default: {model_name}-unified.gguf)"
    )
    parser.add_argument(
        "--ltx2-connectors",
        type=Path,
        default=None,
        help="LTX-2.5 only: directory holding the LTX2TextConnectors weights "
             "(default: the `connectors/` sibling of --input)"
    )
    parser.add_argument(
        "--source-prefix",
        type=str,
        default=None,
        help="Only include tensors starting with this prefix (e.g., 'text_encoders.clip_l' to extract CLIP-L from a ComfyUI SD3 file)"
    )

    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # Parse model type and architecture
    model_type = ModelType[args.model_type.upper()]
    arch = ModelArch[args.arch.upper()]

    # Handle unified output mode
    if args.unified:
        # Warn about ignored arguments
        if args.output_dir:
            logger.warning("--output-dir is ignored when --unified is specified")
        if args.output:
            logger.warning("--output is ignored when --unified is specified")

        # Determine output path for unified GGUF
        if args.unified_output:
            unified_output_path = args.unified_output
        else:
            # Default: {input_stem}-unified.gguf
            unified_output_path = args.input.parent / f"{args.input.stem}-unified.gguf"

        write_unified_gguf(args.input, unified_output_path, arch, args.outtype)
        return

    # Validate arguments for non-unified modes
    if model_type == ModelType.FULL:
        if not args.output_dir:
            parser.error("--output-dir is required when --model-type is 'full'")
        convert_full_model(args.input, args.output_dir, arch, args.outtype)
    else:
        if not args.output:
            parser.error("--output is required when --model-type is not 'full'")
        extra_inputs = None
        if arch == ModelArch.LTX2 and model_type == ModelType.DIT:
            extra_inputs = [ltx2_connectors_dir(args.input, args.ltx2_connectors)]
        convert_model(args.input, args.output, model_type, arch, args.outtype,
                      source_prefix=args.source_prefix, extra_inputs=extra_inputs)


if __name__ == "__main__":
    main()
