#!/usr/bin/env python3
"""
Convert IP-Adapter safetensors/bin to Llama GGUF format.

Reads an IP-Adapter checkpoint (safetensors or bin) and writes a GGUF file
with proper tensor naming for llama_ip_adapter_load().

Supports:
  - Standard IP-Adapter (MLP projection, 4 image tokens)
  - IP-Adapter Plus (Resampler projection, 16 image tokens)
  - SD1.5, SDXL, and FLUX variants

Expected input tensor groups:
  - image_proj.*  (image projection MLP or Resampler)
  - ip_adapter.{layer_idx}.to_k_ip.weight
  - ip_adapter.{layer_idx}.to_v_ip.weight

Output tensor naming:
  - ip_adapter.image_proj.fc1.weight/bias
  - ip_adapter.image_proj.fc2.weight/bias
  - ip_adapter.image_proj.norm.weight/bias
  - ip_adapter.layers.{i}.to_k_ip.weight/bias
  - ip_adapter.layers.{i}.to_v_ip.weight/bias

Usage:
    python scripts/convert-ip-adapter.py --input ip-adapter_sd15.safetensors --output ip-adapter-sd15.gguf
    python scripts/convert-ip-adapter.py --input ip-adapter_sdxl.bin --output ip-adapter-sdxl.gguf
"""

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np

if 'NO_LOCAL_GGUF' not in os.environ:
    sys.path.insert(1, str(Path(__file__).parent.parent / 'gguf-py'))

import gguf
from gguf import GGUFWriter, GGMLQuantizationType


def load_tensors(path):
    """Load tensors from safetensors or bin (torch) file."""
    if path.endswith('.safetensors'):
        from safetensors import safe_open
        sf = safe_open(path, framework="numpy")
        return {k: sf.get_tensor(k) for k in sf.keys()}
    elif path.endswith('.bin'):
        import torch
        state_dict = torch.load(path, map_location="cpu", weights_only=True)
        return {k: v.numpy() for k, v in state_dict.items()}
    else:
        # Try safetensors first, then torch
        try:
            from safetensors import safe_open
            sf = safe_open(path, framework="numpy")
            return {k: sf.get_tensor(k) for k in sf.keys()}
        except Exception:
            import torch
            state_dict = torch.load(path, map_location="cpu", weights_only=True)
            return {k: v.numpy() for k, v in state_dict.items()}


def detect_adapter_type(tensors):
    """Auto-detect IP-Adapter type from tensor shapes."""
    # Find cross_attn_dim from first K projection
    cross_attn_dim = None
    n_layers = 0
    n_image_tokens = 4  # default
    clip_embed_dim = None

    for name, tensor in tensors.items():
        # Count layers
        m = re.match(r'ip_adapter\.(\d+)\.to_k_ip\.weight', name)
        if m:
            idx = int(m.group(1))
            if idx + 1 > n_layers:
                n_layers = idx + 1
            if cross_attn_dim is None:
                cross_attn_dim = tensor.shape[0]  # output dim

        # Detect clip_embed_dim from image_proj
        if 'image_proj' in name and 'proj.0.' in name and 'weight' in name:
            # Standard MLP: image_proj.proj.0.weight [hidden, clip_dim]
            clip_embed_dim = tensor.shape[1]
        elif name == 'image_proj.weight':
            clip_embed_dim = tensor.shape[1]

    # Detect n_image_tokens from fc2 output
    for name, tensor in tensors.items():
        if 'image_proj' in name:
            # proj.3.weight for standard MLP → [cross_attn_dim * n_tokens, hidden]
            if 'proj.3.' in name and 'weight' in name and cross_attn_dim:
                n_image_tokens = tensor.shape[0] // cross_attn_dim
            elif 'proj.2.' in name and 'weight' in name and cross_attn_dim:
                n_image_tokens = tensor.shape[0] // cross_attn_dim

    # Determine type
    adapter_type = "unknown"
    if cross_attn_dim == 768:
        adapter_type = "sd15" if n_image_tokens <= 4 else "sd15_plus"
    elif cross_attn_dim == 2048:
        adapter_type = "sdxl" if n_image_tokens <= 4 else "sdxl_plus"
    elif cross_attn_dim and cross_attn_dim >= 3072:
        adapter_type = "flux"

    return {
        "type": adapter_type,
        "n_layers": n_layers,
        "n_image_tokens": n_image_tokens,
        "cross_attn_dim": cross_attn_dim or 768,
        "clip_embed_dim": clip_embed_dim or 1024,
    }


def remap_tensor_name(name):
    """Map IP-Adapter tensor name to GGUF format expected by llama."""
    # Standard IP-Adapter MLP projection layers:
    #   image_proj.proj.0.weight/bias → ip_adapter.image_proj.fc1.weight/bias
    #   image_proj.proj.2.weight/bias → ip_adapter.image_proj.fc2.weight/bias  (skip GELU at .1)
    #   image_proj.proj.3.weight/bias → ip_adapter.image_proj.fc2.weight/bias  (if 4-layer MLP)
    #   image_proj.norm.weight/bias   → ip_adapter.image_proj.norm.weight/bias
    name = re.sub(r'^image_proj\.proj\.0\.', 'ip_adapter.image_proj.fc1.', name)
    # fc2 can be at index 2 (3-layer: fc1, gelu, fc2) or index 3 (4-layer: fc1, gelu, fc2, norm)
    name = re.sub(r'^image_proj\.proj\.[23]\.', 'ip_adapter.image_proj.fc2.', name)
    name = re.sub(r'^image_proj\.norm\.', 'ip_adapter.image_proj.norm.', name)
    # Simple linear projection: image_proj.weight/bias → fc1 (single layer)
    name = re.sub(r'^image_proj\.weight$', 'ip_adapter.image_proj.fc1.weight', name)
    name = re.sub(r'^image_proj\.bias$', 'ip_adapter.image_proj.fc1.bias', name)

    # Per-layer K,V projections:
    #   ip_adapter.{idx}.to_k_ip.weight → ip_adapter.layers.{idx}.to_k_ip.weight
    #   ip_adapter.{idx}.to_v_ip.weight → ip_adapter.layers.{idx}.to_v_ip.weight
    name = re.sub(r'^ip_adapter\.(\d+)\.to_k_ip\.', r'ip_adapter.layers.\1.to_k_ip.', name)
    name = re.sub(r'^ip_adapter\.(\d+)\.to_v_ip\.', r'ip_adapter.layers.\1.to_v_ip.', name)

    # Ensure ip_adapter prefix
    if not name.startswith('ip_adapter.'):
        name = 'ip_adapter.' + name

    return name


def main():
    parser = argparse.ArgumentParser(description="Convert IP-Adapter to Llama GGUF")
    parser.add_argument("--input", "-i", required=True, help="Input safetensors/bin file")
    parser.add_argument("--output", "-o", required=True, help="Output GGUF file")
    parser.add_argument("--type", dest="adapter_type",
                        choices=["sd15", "sd15_plus", "sdxl", "sdxl_plus", "flux"],
                        help="IP-Adapter type (auto-detected if not specified)")
    parser.add_argument("--scale", type=float, default=0.6, help="Default IP-Adapter scale (default: 0.6)")
    parser.add_argument("--dtype", choices=["f16", "f32"], default="f16", help="Output data type (default: f16)")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: input file not found: {args.input}")
        sys.exit(1)

    # Load tensors
    print(f"Loading IP-Adapter from: {args.input}")
    tensors = load_tensors(args.input)
    print(f"Found {len(tensors)} tensors")

    # Detect adapter properties
    info = detect_adapter_type(tensors)
    if args.adapter_type:
        info["type"] = args.adapter_type

    print(f"Detected: type={info['type']}, layers={info['n_layers']}, "
          f"tokens={info['n_image_tokens']}, cross_dim={info['cross_attn_dim']}, "
          f"clip_dim={info['clip_embed_dim']}")

    # Create GGUF writer
    print(f"Writing GGUF to: {args.output}")
    writer = GGUFWriter(args.output, arch="ip_adapter")

    # Write metadata
    writer.add_string("ip_adapter.type", info["type"])
    writer.add_uint32("ip_adapter.n_layers", info["n_layers"])
    writer.add_uint32("ip_adapter.n_image_tokens", info["n_image_tokens"])
    writer.add_uint32("ip_adapter.cross_attn_dim", info["cross_attn_dim"])
    writer.add_uint32("ip_adapter.clip_embed_dim", info["clip_embed_dim"])
    writer.add_float32("ip_adapter.scale", args.scale)

    # Process tensors
    out_dtype = np.float16 if args.dtype == "f16" else np.float32
    out_ggml_type = GGMLQuantizationType.F16 if args.dtype == "f16" else GGMLQuantizationType.F32
    n_converted = 0

    for key in sorted(tensors.keys()):
        tensor = tensors[key]
        new_name = remap_tensor_name(key)

        # Skip GELU activation "layers" (they have no parameters)
        if 'proj.1.' in key:
            continue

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
    print(f"IP-Adapter: type={info['type']}, layers={info['n_layers']}, "
          f"tokens={info['n_image_tokens']}, scale={args.scale}")


if __name__ == "__main__":
    main()
