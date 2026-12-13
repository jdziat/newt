#!/usr/bin/env python3
"""
Convert ControlNet safetensors to Llama GGUF format.

Reads a ControlNet safetensors file (diffusers or A1111 format) and writes
a GGUF file with proper tensor naming for llama_controlnet_load().

The loader supports 4 prefix formats (auto-stripped):
  - controlnet.
  - control_model.
  - model.diffusion_model.
  - diffusion.controlnet.

Expected tensor groups:
  - time_embed.{0,2}.{weight,bias}
  - input_blocks.{0-11}.{0,1}.*  (ResNet + Transformer)
  - input_hint_block.{0,2,4,6,8,10,12,14}.*  (8 conv layers)
  - middle_block.{0,1,2}.*
  - zero_convs.{0-12}.0.{weight,bias}
  - middle_block_out.0.{weight,bias}

Usage:
    python scripts/convert-controlnet.py --input controlnet.safetensors --output controlnet.gguf
"""

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

if 'NO_LOCAL_GGUF' not in os.environ:
    sys.path.insert(1, str(Path(__file__).parent.parent / 'gguf-py'))

import gguf
from gguf import GGUFWriter, GGMLQuantizationType

# Diffusers ControlNet name mapping to CompVis/A1111 format
# The Llama loader expects CompVis-style names (input_blocks, middle_block, etc.)
DIFFUSERS_TO_COMPVIS = {
    # Time embedding
    r"time_embedding\.linear_1\.": "time_embed.0.",
    r"time_embedding\.linear_2\.": "time_embed.2.",
    # Controlnet hint block (MUST be before general conv_in to avoid false match)
    r"controlnet_cond_embedding\.conv_in\.": "input_hint_block.0.",
    r"controlnet_cond_embedding\.blocks\.0\.": "input_hint_block.2.",
    r"controlnet_cond_embedding\.blocks\.1\.": "input_hint_block.4.",
    r"controlnet_cond_embedding\.blocks\.2\.": "input_hint_block.6.",
    r"controlnet_cond_embedding\.blocks\.3\.": "input_hint_block.8.",
    r"controlnet_cond_embedding\.blocks\.4\.": "input_hint_block.10.",
    r"controlnet_cond_embedding\.blocks\.5\.": "input_hint_block.12.",
    r"controlnet_cond_embedding\.conv_out\.": "input_hint_block.14.",
    # Conv in
    r"conv_in\.": "input_blocks.0.0.",
    # Down blocks: resnets
    r"down_blocks\.0\.resnets\.0\.": "input_blocks.1.0.",
    r"down_blocks\.0\.resnets\.1\.": "input_blocks.2.0.",
    r"down_blocks\.1\.resnets\.0\.": "input_blocks.4.0.",
    r"down_blocks\.1\.resnets\.1\.": "input_blocks.5.0.",
    r"down_blocks\.2\.resnets\.0\.": "input_blocks.7.0.",
    r"down_blocks\.2\.resnets\.1\.": "input_blocks.8.0.",
    r"down_blocks\.3\.resnets\.0\.": "input_blocks.10.0.",
    r"down_blocks\.3\.resnets\.1\.": "input_blocks.11.0.",
    # Down blocks: attentions
    r"down_blocks\.0\.attentions\.0\.": "input_blocks.1.1.",
    r"down_blocks\.0\.attentions\.1\.": "input_blocks.2.1.",
    r"down_blocks\.1\.attentions\.0\.": "input_blocks.4.1.",
    r"down_blocks\.1\.attentions\.1\.": "input_blocks.5.1.",
    r"down_blocks\.2\.attentions\.0\.": "input_blocks.7.1.",
    r"down_blocks\.2\.attentions\.1\.": "input_blocks.8.1.",
    # Down blocks: downsamplers
    r"down_blocks\.0\.downsamplers\.0\.conv\.": "input_blocks.3.0.op.",
    r"down_blocks\.1\.downsamplers\.0\.conv\.": "input_blocks.6.0.op.",
    r"down_blocks\.2\.downsamplers\.0\.conv\.": "input_blocks.9.0.op.",
    # Mid block
    r"mid_block\.resnets\.0\.": "middle_block.0.",
    r"mid_block\.attentions\.0\.": "middle_block.1.",
    r"mid_block\.resnets\.1\.": "middle_block.2.",
    # Zero convolutions
    r"controlnet_down_blocks\.(\d+)\.": r"zero_convs.\1.0.",
    r"controlnet_mid_block\.": "middle_block_out.0.",
}

# ResNet sub-layer mapping (diffusers → CompVis)
RESNET_MAP = {
    r"norm1\.": "in_layers.0.",
    r"conv1\.": "in_layers.2.",
    r"time_emb_proj\.": "emb_layers.1.",
    r"norm2\.": "out_layers.0.",
    r"conv2\.": "out_layers.3.",
    r"conv_shortcut\.": "skip_connection.",
}

# Attention sub-layer mapping (diffusers → CompVis)
ATTN_MAP = {
    r"group_norm\.": "norm.",
    r"to_q\.": "attn1.to_q." if False else "",  # handled differently below
}


def is_diffusers_format(keys):
    """Detect if tensor names use diffusers format."""
    for key in keys:
        if "down_blocks." in key or "time_embedding." in key or "controlnet_cond_embedding." in key:
            return True
    return False


def remap_resnet_sublayer(name):
    """Apply ResNet sub-layer name mapping."""
    for pattern, repl in RESNET_MAP.items():
        name = re.sub(pattern, repl, name)
    return name


def remap_tensor_name(name, is_diffusers):
    """Map a ControlNet tensor name to the format expected by llama_controlnet_load()."""
    # Strip common prefixes
    for prefix in ["controlnet.", "control_model.", "model.diffusion_model.", "diffusion.controlnet."]:
        if name.startswith(prefix):
            name = name[len(prefix):]
            break

    if is_diffusers:
        # Apply diffusers→CompVis mapping
        for pattern, repl in DIFFUSERS_TO_COMPVIS.items():
            new_name = re.sub(pattern, repl, name)
            if new_name != name:
                name = new_name
                break

        # Apply ResNet sub-layer mapping for input_blocks and middle_block resnets
        if re.match(r"(input_blocks\.\d+\.0\.|middle_block\.[02]\.)", name):
            name = remap_resnet_sublayer(name)

    # Add controlnet prefix for GGUF (the loader strips it)
    if not name.startswith(("controlnet.", "control_model.", "diffusion.controlnet.")):
        name = "controlnet." + name

    return name


def get_ggml_type(dtype):
    """Map numpy dtype to GGML quantization type."""
    if dtype == np.float32:
        return GGMLQuantizationType.F32
    elif dtype == np.float16:
        return GGMLQuantizationType.F16
    else:
        return GGMLQuantizationType.F32


def main():
    parser = argparse.ArgumentParser(description="Convert ControlNet safetensors to Llama GGUF")
    parser.add_argument("--input", "-i", required=True, help="Input safetensors file")
    parser.add_argument("--output", "-o", required=True, help="Output GGUF file")
    parser.add_argument("--name", help="ControlNet name (default: filename without extension)")
    parser.add_argument("--type", dest="cn_type", help="Control type (canny, depth, pose, etc.)")
    parser.add_argument("--dtype", choices=["f16", "f32"], default="f16", help="Output data type (default: f16)")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: input file not found: {args.input}")
        sys.exit(1)

    cn_name = args.name or Path(args.input).stem

    # Auto-detect control type from name
    cn_type = args.cn_type
    if cn_type is None:
        name_lower = cn_name.lower()
        for t in ["canny", "depth", "pose", "normal", "mlsd", "scribble", "softedge", "hed", "seg", "tile"]:
            if t in name_lower:
                cn_type = t
                break
        if cn_type is None:
            cn_type = "unknown"

    # Open safetensors
    print(f"Loading ControlNet from: {args.input}")
    sf = safe_open(args.input, framework="numpy")
    keys = list(sf.keys())
    print(f"Found {len(keys)} tensors")

    is_diffusers = is_diffusers_format(keys)
    print(f"Format: {'diffusers' if is_diffusers else 'CompVis/A1111'}")

    # Create GGUF writer
    print(f"Writing GGUF to: {args.output}")
    writer = GGUFWriter(args.output, arch="controlnet")

    # Write metadata
    writer.add_string("controlnet.name", cn_name)
    writer.add_string("controlnet.type", cn_type)

    # Process tensors
    out_dtype = np.float16 if args.dtype == "f16" else np.float32
    out_ggml_type = GGMLQuantizationType.F16 if args.dtype == "f16" else GGMLQuantizationType.F32
    n_converted = 0

    for key in sorted(keys):
        tensor = sf.get_tensor(key)
        new_name = remap_tensor_name(key, is_diffusers)

        if tensor.dtype != out_dtype:
            tensor = tensor.astype(out_dtype)

        print(f"  {key} {list(tensor.shape)} -> {new_name}")
        writer.add_tensor(new_name, tensor, raw_dtype=out_ggml_type)
        n_converted += 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    file_size = os.path.getsize(args.output)
    print(f"\nDone! Converted {n_converted} tensors")
    print(f"Output: {args.output} ({file_size / 1024 / 1024:.1f} MB)")
    print(f"ControlNet: name={cn_name}, type={cn_type}")


if __name__ == "__main__":
    main()
