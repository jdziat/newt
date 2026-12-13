#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert Qwen-Image-2.1 VAE from SafeTensors to GGUF format.

The Qwen-Image VAE is a Causal 3D VAE designed for video/image generation.
Key differences from standard SD VAE:
- 3D convolutions (5D weight tensors: [out_c, in_c, depth, height, width])
- Causal temporal processing with time_conv layers
- Different architecture: downsamples/upsamples with residual blocks
- Uses gamma for normalization (not weight/bias pairs)

Usage:
    python convert-qwen-image-vae.py \
        --input /path/to/qwen_image_vae.safetensors \
        --output /path/to/qwen_image_vae.gguf \
        --outtype f16

Author: Llama Project
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Add gguf-py to path
if 'NO_LOCAL_GGUF' not in os.environ:
    sys.path.insert(1, str(Path(__file__).parent.parent / 'gguf-py'))

import gguf
from gguf import GGUFWriter, GGMLQuantizationType, Keys

logger = logging.getLogger("convert-qwen-image-21-vae")


# Output type mapping
QUANT_TYPES = {
    "f32": GGMLQuantizationType.F32,
    "f16": GGMLQuantizationType.F16,
    "bf16": GGMLQuantizationType.BF16,
}


class SafeTensorsLoader:
    """Load tensors from SafeTensors files."""

    DTYPE_MAP = {
        "F32": np.float32,
        "F16": np.float16,
        "BF16": "bfloat16",  # Special handling
        "I64": np.int64,
        "I32": np.int32,
    }

    def __init__(self, path: Path):
        self.path = path
        self.metadata = {}
        self.tensors = {}
        self._load_metadata()

    def _load_metadata(self):
        """Load SafeTensors metadata from file."""
        with open(self.path, "rb") as f:
            metadata_length = struct.unpack("<Q", f.read(8))[0]
            metadata_bytes = f.read(metadata_length)
            metadata = json.loads(metadata_bytes.decode("utf-8"))
            self.data_start = 8 + metadata_length

            for name, info in metadata.items():
                if name == "__metadata__":
                    self.metadata = info
                    continue
                self.tensors[name] = {
                    "dtype": info["dtype"],
                    "shape": tuple(info["shape"]),
                    "offsets": info["data_offsets"],
                }

    def get_tensor_names(self) -> list[str]:
        return list(self.tensors.keys())

    def get_tensor(self, name: str) -> np.ndarray:
        if name not in self.tensors:
            raise KeyError(f"Tensor '{name}' not found")

        info = self.tensors[name]
        dtype_str = info["dtype"]
        shape = info["shape"]
        start, end = info["offsets"]

        with open(self.path, "rb") as f:
            f.seek(self.data_start + start)
            data = f.read(end - start)

        # Handle BF16 -> F32 conversion
        if dtype_str == "BF16":
            bf16_data = np.frombuffer(data, dtype=np.uint16).reshape(shape)
            f32_data = (bf16_data.astype(np.uint32) << 16).view(np.float32)
            return f32_data

        dtype = self.DTYPE_MAP.get(dtype_str)
        if dtype is None:
            raise ValueError(f"Unsupported dtype: {dtype_str}")

        return np.frombuffer(data, dtype=dtype).reshape(shape).copy()


def map_tensor_name(name: str) -> str:
    """Map SafeTensors tensor name to GGUF schema name.

    Qwen-Image VAE structure:
    - encoder.conv1 -> input conv
    - encoder.downsamples.N.* -> down blocks
    - encoder.middle.* -> mid block
    - encoder.head.* -> output conv/norm
    - decoder.conv1 -> input conv
    - decoder.upsamples.N.* -> up blocks
    - decoder.middle.* -> mid block
    - decoder.head.* -> output conv/norm
    - conv1/conv2 -> latent space convs (post-encoder, pre-decoder)
    """
    # Map to GGUF schema with "diffusion.vae." prefix
    prefix = "diffusion.vae."

    # 2.1 nests blocks by level. Flatten them into the loader's causal-VAE
    # order: encoder has [resnet,resnet,down] for levels 0..3 and two final
    # resnets; decoder has [resnet,resnet,resnet,up] for levels 0..3 and three
    # final resnets. The formula preserves both forms without a brittle table.
    import re
    m = re.match(r"encoder\.downsamples\.(\d+)\.downsamples\.(\d+)\.(.*)", name)
    if m:
        return f"{prefix}encoder.down.{int(m.group(1)) * 3 + int(m.group(2))}.{m.group(3)}"
    m = re.match(r"decoder\.upsamples\.(\d+)\.upsamples\.(\d+)\.(.*)", name)
    if m:
        return f"{prefix}decoder.up.{int(m.group(1)) * 4 + int(m.group(2))}.{m.group(3)}"

    # Direct mappings
    mappings = [
        # Latent space convolutions
        ("conv1.", f"{prefix}quant_conv."),
        ("conv2.", f"{prefix}post_quant_conv."),

        # Encoder
        ("encoder.conv1.", f"{prefix}encoder.conv_in."),
        ("encoder.head.", f"{prefix}encoder.conv_out."),
        ("encoder.downsamples.", f"{prefix}encoder.down."),
        ("encoder.middle.", f"{prefix}encoder.mid."),

        # Decoder
        ("decoder.conv1.", f"{prefix}decoder.conv_in."),
        ("decoder.head.", f"{prefix}decoder.conv_out."),
        ("decoder.upsamples.", f"{prefix}decoder.up."),
        ("decoder.middle.", f"{prefix}decoder.mid."),
    ]

    for orig, new in mappings:
        if name.startswith(orig):
            return name.replace(orig, new, 1)

    # If no mapping found, just add prefix
    return prefix + name


def reshape_5d_to_4d(tensor: np.ndarray, name: str) -> tuple[np.ndarray, str]:
    """Reshape 5D tensor to 4D for GGML compatibility.

    For 3D conv weights with shape [out_c, in_c, D, H, W]:
    - If D=1: squeeze to [out_c, in_c, H, W] (essentially 2D conv)
    - Otherwise: flatten to [out_c, in_c * D, H, W] with suffix indicating original D

    Returns (reshaped_tensor, suffix_for_name) where suffix is empty or "_d{D}"
    """
    if len(tensor.shape) != 5:
        return tensor, ""

    out_c, in_c, d, h, w = tensor.shape

    if d == 1:
        # Keep the causal-conv marker even after squeezing. Qwen-Image-2.1
        # uses temporal kernel one throughout; the runtime still needs to
        # distinguish these weights from ordinary 2D resample convolutions.
        reshaped = tensor.reshape(out_c, in_c, h, w)
        return reshaped, "_d3"
    else:
        # Flatten depth into input channels
        # Store original depth dimension in tensor name
        reshaped = tensor.reshape(out_c, in_c * d, h, w)
        return reshaped, f"_d{d}"


def convert_vae(
    input_path: Path,
    output_path: Path,
    output_type: str = "f16",
):
    """Convert Qwen-Image VAE to GGUF format."""
    logger.info(f"Converting {input_path} to {output_path}")
    logger.info(f"Output type: {output_type}")

    # Load safetensors
    loader = SafeTensorsLoader(input_path)
    tensor_names = loader.get_tensor_names()
    logger.info(f"Found {len(tensor_names)} tensors")

    # Create GGUF writer
    quant_type = QUANT_TYPES.get(output_type, GGMLQuantizationType.F16)
    writer = GGUFWriter(path=None, arch="diffusion-vae")

    # Add metadata
    writer.add_string(Keys.General.NAME, "qwen-image-2.1-vae")
    writer.add_string(Keys.General.ARCHITECTURE, "diffusion-vae")
    writer.add_string(Keys.Diffusion.MODEL_TYPE, "qwen_image_21")

    # Qwen-Image VAE specific metadata
    writer.add_uint32(Keys.Diffusion.VAE.Encoder.IN_CHANNELS, 4)
    writer.add_uint32(Keys.Diffusion.VAE.Encoder.OUT_CHANNELS, 64)
    writer.add_float32(Keys.Diffusion.VAE.SCALING_FACTOR, 1.0)
    writer.add_float32(Keys.Diffusion.VAE.SHIFT_FACTOR, 0.0)

    # Mark as 3D VAE for special handling
    writer.add_bool("diffusion.vae.is_3d", True)
    writer.add_string("diffusion.vae.type", "causal_3d")

    # Convert tensors
    converted = 0
    reshaped_5d = 0
    for name in tensor_names:
        try:
            tensor = loader.get_tensor(name)
            gguf_name = map_tensor_name(name)

            # Handle 5D tensors (3D conv weights) - reshape to 4D for GGML
            if len(tensor.shape) == 5:
                tensor, suffix = reshape_5d_to_4d(tensor, name)
                if suffix:
                    gguf_name = gguf_name + suffix
                reshaped_5d += 1
                logger.debug(f"Reshaped 5D->4D: {name} -> {gguf_name} {tensor.shape}")

            # Convert to output type
            if output_type == "f32":
                tensor = tensor.astype(np.float32)
            else:
                tensor = tensor.astype(np.float16)

            writer.add_tensor(gguf_name, tensor)
            converted += 1
            logger.debug(f"Converted: {name} -> {gguf_name} {tensor.shape}")
        except Exception as e:
            logger.warning(f"Failed to convert {name}: {e}")

    logger.info(f"Reshaped {reshaped_5d} 5D tensors to 4D")

    logger.info(f"Converted {converted}/{len(tensor_names)} tensors")

    # Write output
    writer.write_header_to_file(output_path)
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()

    logger.info(f"Successfully wrote {output_path}")

    # Print file size
    size_mb = output_path.stat().st_size / (1024 * 1024)
    logger.info(f"Output file size: {size_mb:.1f} MB")


def main():
    parser = argparse.ArgumentParser(
        description="Convert Qwen-Image VAE from SafeTensors to GGUF format",
    )
    parser.add_argument(
        "--input", "-i",
        type=Path,
        required=True,
        help="Input SafeTensors file"
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        required=True,
        help="Output GGUF file"
    )
    parser.add_argument(
        "--outtype",
        type=str,
        choices=["f32", "f16", "bf16"],
        default="f16",
        help="Output type (default: f16)"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose output"
    )

    args = parser.parse_args()

    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    convert_vae(args.input, args.output, args.outtype)


if __name__ == "__main__":
    main()
