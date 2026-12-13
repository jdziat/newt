#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert TAESD (Tiny AutoEncoder for Stable Diffusion) from safetensors to GGUF.

Supports all variants from madebyollin:
  - taesd     (SD 1.5/2.x, 4 latent channels)
  - taesdxl   (SDXL, 4 latent channels)
  - taesd3    (SD3, 16 latent channels)
  - taef1     (FLUX.1, 16 latent channels)

Usage:
    # Convert from local safetensors
    python convert-taesd.py --input diffusion_pytorch_model.safetensors \
        --variant taesd --output taesd-sd.gguf

    # Download and convert from HuggingFace
    python convert-taesd.py --variant taesd --output taesd-sd.gguf --download

    # Convert all variants
    python convert-taesd.py --all --output-dir ./taesd-models/

Architecture reference: https://github.com/madebyollin/taesd
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

# Add gguf-py to path
if 'NO_LOCAL_GGUF' not in os.environ:
    sys.path.insert(1, str(Path(__file__).parent.parent / 'gguf-py'))

import gguf
from gguf import GGUFWriter

# TAESD variant configurations
VARIANTS = {
    "taesd": {
        "hf_repo": "madebyollin/taesd",
        "hf_file": "diffusion_pytorch_model.safetensors",
        "latent_channels": 4,
        "taesd_type": 0,  # LLAMA_TAESD_SD
        "output_name": "taesd-sd.gguf",
    },
    "taesdxl": {
        "hf_repo": "madebyollin/taesdxl",
        "hf_file": "diffusion_pytorch_model.safetensors",
        "latent_channels": 4,
        "taesd_type": 1,  # LLAMA_TAESD_SDXL
        "output_name": "taesd-sdxl.gguf",
    },
    "taesd3": {
        "hf_repo": "madebyollin/taesd3",
        "hf_file": "diffusion_pytorch_model.safetensors",
        "latent_channels": 16,
        "taesd_type": 2,  # LLAMA_TAESD_SD3
        "output_name": "taesd-sd3.gguf",
    },
    "taef1": {
        "hf_repo": "madebyollin/taef1",
        "hf_file": "diffusion_pytorch_model.safetensors",
        "latent_channels": 16,
        "taesd_type": 3,  # LLAMA_TAESD_FLUX
        "output_name": "taesd-flux.gguf",
    },
}

# Architecture constants
# num_decoder_blocks = [3, 3, 3, 1]  (per stage)
# num_encoder_blocks = [1, 3, 3, 3]  (per stage)

# Decoder layer indices (from diffusers AutoencoderTiny):
#   0: Conv2d(latent_ch, 64)   -- input
#   1: ReLU                     -- no params
#   2,3,4: Block               -- stage 0 (3 blocks)
#   5: Upsample                 -- no params
#   6: Conv2d(64,64,bias=False) -- post-upsample
#   7,8,9: Block               -- stage 1 (3 blocks)
#  10: Upsample                 -- no params
#  11: Conv2d(64,64,bias=False) -- post-upsample
#  12,13,14: Block             -- stage 2 (3 blocks)
#  15: Upsample                 -- no params
#  16: Conv2d(64,64,bias=False) -- post-upsample
#  17: Block                   -- stage 3 (1 block)
#  18: Conv2d(64,3)            -- output

# Encoder layer indices:
#   0: Conv2d(3, 64)            -- input
#   1: Block                   -- stage 0 (1 block)
#   2: Conv2d(64,64,stride=2,bias=False) -- downsample
#   3,4,5: Block               -- stage 1 (3 blocks)
#   6: Conv2d(64,64,stride=2,bias=False) -- downsample
#   7,8,9: Block               -- stage 2 (3 blocks)
#  10: Conv2d(64,64,stride=2,bias=False) -- downsample
#  11,12,13: Block             -- stage 3 (3 blocks)
#  14: Conv2d(64,latent_ch)    -- output


def load_safetensors(path: str) -> dict[str, np.ndarray]:
    """Load tensors from a safetensors file."""
    try:
        from safetensors.numpy import load_file
        return load_file(path)
    except ImportError:
        print("ERROR: safetensors package required. Install with: pip install safetensors")
        sys.exit(1)


def download_model(hf_repo: str, hf_file: str, cache_dir: str | None = None) -> str:
    """Download a model file from HuggingFace."""
    try:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo_id=hf_repo, filename=hf_file, cache_dir=cache_dir)
        print(f"Downloaded {hf_repo}/{hf_file} to {path}")
        return path
    except ImportError:
        print("ERROR: huggingface_hub package required. Install with: pip install huggingface_hub")
        sys.exit(1)


def remap_tensor_name(diffusers_name: str) -> str:
    """Map diffusers tensor name to GGUF tensor name.

    Diffusers: "decoder.layers.2.conv.0.weight"
    GGUF:      "taesd.decoder.2.conv.0.weight"

    Simply removes "layers." and prepends "taesd."
    """
    # Remove "layers." from the name
    name = diffusers_name.replace(".layers.", ".")
    return f"taesd.{name}"


def convert_taesd(
    input_path: str,
    output_path: str,
    variant_config: dict,
) -> None:
    """Convert a TAESD safetensors file to GGUF."""
    print(f"Loading {input_path}...")
    tensors = load_safetensors(input_path)

    print(f"Found {len(tensors)} tensors")

    # Create GGUF writer
    writer = GGUFWriter(output_path, arch="taesd")

    # Add metadata
    writer.add_uint32("taesd.type", variant_config["taesd_type"])
    writer.add_uint32("taesd.latent_channels", variant_config["latent_channels"])

    # Sort tensors for deterministic output
    tensor_count = 0
    for diffusers_name in sorted(tensors.keys()):
        data = tensors[diffusers_name]
        gguf_name = remap_tensor_name(diffusers_name)

        # GGUFWriter reverses numpy dimensions for ggml column-major layout:
        # NumPy [OC, IC, KH, KW] -> ggml ne=[KW, KH, IC, OC]
        # This matches ggml_conv_2d expectations, so NO transpose needed.

        # Store as F32 (TAESD is tiny, no need for quantization)
        data = data.astype(np.float32)

        print(f"  {gguf_name}: {list(data.shape)} ({data.dtype})")
        writer.add_tensor(gguf_name, data)
        tensor_count += 1

    print(f"\nWriting {tensor_count} tensors to {output_path}...")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    file_size = os.path.getsize(output_path)
    print(f"Done! Output: {output_path} ({file_size / 1024 / 1024:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Convert TAESD safetensors to GGUF")
    parser.add_argument("--input", "-i", type=str, help="Input safetensors file path")
    parser.add_argument("--output", "-o", type=str, help="Output GGUF file path")
    parser.add_argument("--variant", type=str, choices=list(VARIANTS.keys()),
                        help="TAESD variant (taesd, taesdxl, taesd3, taef1)")
    parser.add_argument("--download", action="store_true",
                        help="Download model from HuggingFace instead of using local file")
    parser.add_argument("--all", action="store_true",
                        help="Convert all variants (requires --download and --output-dir)")
    parser.add_argument("--output-dir", type=str,
                        help="Output directory for --all mode")
    parser.add_argument("--cache-dir", type=str, default=None,
                        help="Cache directory for HF downloads")

    args = parser.parse_args()

    if args.all:
        if not args.output_dir:
            parser.error("--output-dir is required with --all")
        os.makedirs(args.output_dir, exist_ok=True)

        for variant_name, config in VARIANTS.items():
            print(f"\n{'='*60}")
            print(f"Converting {variant_name}...")
            print(f"{'='*60}")

            input_path = download_model(config["hf_repo"], config["hf_file"],
                                        cache_dir=args.cache_dir)
            output_path = os.path.join(args.output_dir, config["output_name"])
            convert_taesd(input_path, output_path, config)

        print(f"\nAll variants converted to {args.output_dir}/")
        return

    if not args.variant:
        parser.error("--variant is required (or use --all)")

    config = VARIANTS[args.variant]

    if args.download:
        input_path = download_model(config["hf_repo"], config["hf_file"],
                                    cache_dir=args.cache_dir)
    elif args.input:
        input_path = args.input
    else:
        parser.error("Either --input or --download is required")

    output_path = args.output or config["output_name"]
    convert_taesd(input_path, output_path, config)


if __name__ == "__main__":
    main()
