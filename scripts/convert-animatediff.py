#!/usr/bin/env python3
"""
Convert AnimateDiff motion module safetensors to Llama GGUF format.

Reads an AnimateDiff motion module safetensors file and writes a GGUF file
with proper tensor naming and metadata for llama_motion_module_load().

Expected tensor format:
    motion_module.temporal_transformer.{i}.attn1.to_{q,k,v}.weight
    motion_module.temporal_transformer.{i}.attn1.to_out.0.weight
    motion_module.temporal_transformer.{i}.norm1.{weight,bias}
    motion_module.pe

Usage:
    python scripts/convert-animatediff.py --input motion_module.safetensors --output motion.gguf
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

# AnimateDiff has various naming conventions across versions.
# The canonical Llama format uses:
#   motion_module.temporal_transformer.{i}.attn1.to_{q,k,v}.weight

# Common prefixes to strip from AnimateDiff v1/v2/v3
STRIP_PREFIXES = [
    "model.diffusion_model.",
    "unet.",
    "animatediff.",
]

# Name mapping for different AnimateDiff versions
# AnimateDiff v1/v2 safetensors use names like:
#   down_blocks.0.motion_modules.0.temporal_transformer.transformer_blocks.0.attn1.to_q.weight
# We need to remap to:
#   motion_module.temporal_transformer.{global_idx}.attn1.to_q.weight

# Block to global index mapping for SD1.5 AnimateDiff
# AnimateDiff inserts temporal attention at each resolution level:
# down_blocks: [0].motion_modules.[0,1], [1].[0,1], [2].[0,1], [3].[0,1]
# mid_block: motion_module
# up_blocks: [0].[0,1,2], [1].[0,1,2], [2].[0,1,2], [3].[0,1,2]

def build_block_index_map(keys):
    """Build mapping from (block_type, block_idx, module_idx) → global sequential index."""
    # Collect all unique block references
    blocks = set()
    for key in keys:
        # Try diffusers format: down_blocks.X.motion_modules.Y...
        m = re.match(r'(?:.*?)(down_blocks|mid_block|up_blocks)\.(\d+)\.(?:motion_modules?\.)?(\d+)?', key)
        if m:
            block_type = m.group(1)
            block_idx = int(m.group(2))
            module_idx = int(m.group(3)) if m.group(3) else 0
            blocks.add((block_type, block_idx, module_idx))

    if not blocks:
        return {}

    # Sort: down_blocks first, then mid_block, then up_blocks
    order = {"down_blocks": 0, "mid_block": 1, "up_blocks": 2}
    sorted_blocks = sorted(blocks, key=lambda x: (order.get(x[0], 99), x[1], x[2]))

    return {block: idx for idx, block in enumerate(sorted_blocks)}


def remap_tensor_name(name, block_map):
    """Map AnimateDiff tensor name to Llama format."""
    # Strip common prefixes
    for prefix in STRIP_PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix):]
            break

    # Already in canonical format?
    if name.startswith("motion_module.temporal_transformer.") or name == "motion_module.pe":
        return name

    # AnimateDiff v1: {block}.{idx}.motion_modules.{midx}.temporal_transformer.transformer_blocks.0.{rest}
    m = re.match(
        r'(down_blocks|mid_block|up_blocks)\.(\d+)\.(?:motion_modules?\.)?(\d+)?\.?'
        r'temporal_transformer\.transformer_blocks\.0\.(.+)',
        name
    )
    if m:
        block_type, block_idx, module_idx_str, rest = m.groups()
        module_idx = int(module_idx_str) if module_idx_str else 0
        key = (block_type, int(block_idx), module_idx)
        global_idx = block_map.get(key)
        if global_idx is not None:
            return f"motion_module.temporal_transformer.{global_idx}.{rest}"

    # AnimateDiff v2: {block}.{idx}.motion_modules.{midx}.transformer_blocks.0.{rest}
    # (no temporal_transformer prefix)
    m = re.match(
        r'(down_blocks|mid_block|up_blocks)\.(\d+)\.motion_modules\.(\d+)\.'
        r'transformer_blocks\.0\.(.+)',
        name
    )
    if m:
        block_type, block_idx, module_idx_str, rest = m.groups()
        key = (block_type, int(block_idx), int(module_idx_str))
        global_idx = block_map.get(key)
        if global_idx is not None:
            return f"motion_module.temporal_transformer.{global_idx}.{rest}"

    # AnimateDiff v2: module-level tensors (norm, proj_in, proj_out)
    # {block}.{idx}.motion_modules.{midx}.{sublayer}
    m = re.match(
        r'(down_blocks|mid_block|up_blocks)\.(\d+)\.motion_modules\.(\d+)\.'
        r'(norm\..+|proj_in\..+|proj_out\..+)',
        name
    )
    if m:
        block_type, block_idx, module_idx_str, rest = m.groups()
        key = (block_type, int(block_idx), int(module_idx_str))
        global_idx = block_map.get(key)
        if global_idx is not None:
            return f"motion_module.temporal_transformer.{global_idx}.{rest}"

    # Simple format: temporal_transformer.{i}.{rest}
    m = re.match(r'temporal_transformer\.(\d+)\.(.+)', name)
    if m:
        idx, rest = m.groups()
        return f"motion_module.temporal_transformer.{idx}.{rest}"

    # PE tensor
    if name.endswith(".pe") or name == "pe":
        return "motion_module.pe"

    # Positional encoding variants
    if "positional_encoding" in name:
        return "motion_module.pe"

    # Fallback: prefix with motion_module if needed
    if not name.startswith("motion_module."):
        name = "motion_module." + name

    return name


def main():
    parser = argparse.ArgumentParser(description="Convert AnimateDiff motion module to Llama GGUF")
    parser.add_argument("--input", "-i", required=True, help="Input safetensors file")
    parser.add_argument("--output", "-o", required=True, help="Output GGUF file")
    parser.add_argument("--name", help="Motion module name (default: filename without extension)")
    parser.add_argument("--dtype", choices=["f16", "f32"], default="f16", help="Output data type (default: f16)")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: input file not found: {args.input}")
        sys.exit(1)

    module_name = args.name or Path(args.input).stem

    # Open safetensors
    print(f"Loading AnimateDiff motion module from: {args.input}")
    sf = safe_open(args.input, framework="numpy")
    keys = list(sf.keys())
    print(f"Found {len(keys)} tensors")

    # Build block index map for diffusers format
    block_map = build_block_index_map(keys)
    if block_map:
        print(f"Detected diffusers format with {len(block_map)} motion blocks")

    # Auto-detect parameters
    num_layers = 0
    hidden_dim = None
    num_heads = 8  # default

    for key in keys:
        new_name = remap_tensor_name(key, block_map)
        # Count layers
        m = re.match(r'motion_module\.temporal_transformer\.(\d+)\.', new_name)
        if m:
            idx = int(m.group(1))
            num_layers = max(num_layers, idx + 1)
        # Detect hidden dim from attention weight
        if hidden_dim is None and ("to_q.weight" in key or "attn1.to_q.weight" in key):
            tensor = sf.get_tensor(key)
            hidden_dim = tensor.shape[0]  # [hidden_dim, hidden_dim]

    if hidden_dim is None:
        hidden_dim = 320  # SD1.5 default
    if num_layers == 0:
        num_layers = 4  # default

    # Infer num_heads (head_dim is typically 40 for SD1.5)
    head_dim = 40
    num_heads = hidden_dim // head_dim

    print(f"Parameters: num_layers={num_layers}, hidden_dim={hidden_dim}, num_heads={num_heads}")

    # Create GGUF writer
    print(f"Writing GGUF to: {args.output}")
    writer = GGUFWriter(args.output, arch="motion_module")

    # Write metadata
    writer.add_string("motion_module.name", module_name)
    writer.add_uint32("motion_module.num_layers", num_layers)
    writer.add_uint32("motion_module.hidden_dim", hidden_dim)
    writer.add_uint32("motion_module.num_heads", num_heads)

    # Process tensors
    out_dtype = np.float16 if args.dtype == "f16" else np.float32
    out_ggml_type = GGMLQuantizationType.F16 if args.dtype == "f16" else GGMLQuantizationType.F32
    n_converted = 0

    for key in sorted(keys):
        tensor = sf.get_tensor(key)
        new_name = remap_tensor_name(key, block_map)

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
    print(f"Motion module: name={module_name}, layers={num_layers}, hidden={hidden_dim}, heads={num_heads}")


if __name__ == "__main__":
    main()
