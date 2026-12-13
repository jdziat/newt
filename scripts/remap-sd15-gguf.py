#!/usr/bin/env python3
"""
Remap sd.cpp-format SD1.5 GGUF tensor names to Llama format.

Reads an existing GGUF with CompVis tensor naming (first_stage_model.*,
model.diffusion_model.*, cond_stage_model.*) and writes a new GGUF with
Llama namespace naming (diffusion.vae.*, diffusion.unet.*,
diffusion.text_encoder.*) plus required metadata.

Usage:
    python scripts/remap-sd15-gguf.py --input sd15-q8_0.gguf --output sd15-llama.gguf
"""

import argparse
import os
import re
import struct
import sys
from pathlib import Path

# Add gguf-py to path
if 'NO_LOCAL_GGUF' not in os.environ:
    sys.path.insert(1, str(Path(__file__).parent.parent / 'gguf-py'))

import gguf
from gguf import GGUFWriter, GGMLQuantizationType

# Import the name mapper from convert-diffusion.py
sys.path.insert(0, str(Path(__file__).parent))
from importlib import import_module


# CompVis prefixes to strip
SD15_PREFIXES = [
    "first_stage_model.",           # VAE
    "model.diffusion_model.",       # U-Net
    "cond_stage_model.transformer.",  # CLIP text encoder
]

# Tensor name mapping rules (regex pattern → replacement)
# These map stripped CompVis names to Llama namespace names.
NAME_MAP = {}

# VAE Encoder
NAME_MAP.update({
    r"encoder\.conv_in\.(.+)": r"diffusion.vae.encoder.conv_in.\1",
    r"encoder\.down\.(\d+)\.block\.(\d+)\.norm1\.(.+)": r"diffusion.vae.encoder.down.\1.block.\2.norm1.\3",
    r"encoder\.down\.(\d+)\.block\.(\d+)\.conv1\.(.+)": r"diffusion.vae.encoder.down.\1.block.\2.conv1.\3",
    r"encoder\.down\.(\d+)\.block\.(\d+)\.norm2\.(.+)": r"diffusion.vae.encoder.down.\1.block.\2.norm2.\3",
    r"encoder\.down\.(\d+)\.block\.(\d+)\.conv2\.(.+)": r"diffusion.vae.encoder.down.\1.block.\2.conv2.\3",
    r"encoder\.down\.(\d+)\.block\.(\d+)\.nin_shortcut\.(.+)": r"diffusion.vae.encoder.down.\1.block.\2.skip.\3",
    r"encoder\.down\.(\d+)\.downsample\.conv\.(.+)": r"diffusion.vae.encoder.down.\1.downsample.\2",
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
    r"encoder\.norm_out\.(.+)": r"diffusion.vae.encoder.norm_out.\1",
    r"encoder\.conv_out\.(.+)": r"diffusion.vae.encoder.conv_out.\1",
    r"quant_conv\.(.+)": r"diffusion.vae.quant_conv.\1",
})

# VAE Decoder
NAME_MAP.update({
    r"post_quant_conv\.(.+)": r"diffusion.vae.post_quant_conv.\1",
    r"decoder\.conv_in\.(.+)": r"diffusion.vae.decoder.conv_in.\1",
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
    r"decoder\.up\.(\d+)\.block\.(\d+)\.norm1\.(.+)": r"diffusion.vae.decoder.up.\1.block.\2.norm1.\3",
    r"decoder\.up\.(\d+)\.block\.(\d+)\.conv1\.(.+)": r"diffusion.vae.decoder.up.\1.block.\2.conv1.\3",
    r"decoder\.up\.(\d+)\.block\.(\d+)\.norm2\.(.+)": r"diffusion.vae.decoder.up.\1.block.\2.norm2.\3",
    r"decoder\.up\.(\d+)\.block\.(\d+)\.conv2\.(.+)": r"diffusion.vae.decoder.up.\1.block.\2.conv2.\3",
    r"decoder\.up\.(\d+)\.block\.(\d+)\.nin_shortcut\.(.+)": r"diffusion.vae.decoder.up.\1.block.\2.skip.\3",
    r"decoder\.up\.(\d+)\.upsample\.conv\.(.+)": r"diffusion.vae.decoder.up.\1.upsample.\2",
    r"decoder\.norm_out\.(.+)": r"diffusion.vae.decoder.norm_out.\1",
    r"decoder\.conv_out\.(.+)": r"diffusion.vae.decoder.conv_out.\1",
})

# U-Net
NAME_MAP.update({
    r"time_embed\.0\.(.+)": r"diffusion.unet.time_embed.linear1.\1",
    r"time_embed\.2\.(.+)": r"diffusion.unet.time_embed.linear2.\1",
    r"input_blocks\.0\.0\.(.+)": r"diffusion.unet.conv_in.\1",
    r"input_blocks\.(\d+)\.0\.in_layers\.0\.(.+)": r"diffusion.unet.down.\1.resblock.0.norm1.\2",
    r"input_blocks\.(\d+)\.0\.in_layers\.2\.(.+)": r"diffusion.unet.down.\1.resblock.0.conv1.\2",
    r"input_blocks\.(\d+)\.0\.emb_layers\.1\.(.+)": r"diffusion.unet.down.\1.resblock.0.time_emb.\2",
    r"input_blocks\.(\d+)\.0\.out_layers\.0\.(.+)": r"diffusion.unet.down.\1.resblock.0.norm2.\2",
    r"input_blocks\.(\d+)\.0\.out_layers\.3\.(.+)": r"diffusion.unet.down.\1.resblock.0.conv2.\2",
    r"input_blocks\.(\d+)\.0\.skip_connection\.(.+)": r"diffusion.unet.down.\1.resblock.0.skip.\2",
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
    # Downsampler (op.* for stride convolution)
    r"input_blocks\.(\d+)\.0\.op\.(.+)": r"diffusion.unet.down.\1.downsample.\2",
    # Middle block
    r"middle_block\.0\.in_layers\.0\.(.+)": r"diffusion.unet.mid.resblock1.norm1.\1",
    r"middle_block\.0\.in_layers\.2\.(.+)": r"diffusion.unet.mid.resblock1.conv1.\1",
    r"middle_block\.0\.emb_layers\.1\.(.+)": r"diffusion.unet.mid.resblock1.time_emb.\1",
    r"middle_block\.0\.out_layers\.0\.(.+)": r"diffusion.unet.mid.resblock1.norm2.\1",
    r"middle_block\.0\.out_layers\.3\.(.+)": r"diffusion.unet.mid.resblock1.conv2.\1",
    r"middle_block\.1\.norm\.(.+)": r"diffusion.unet.mid.attn.norm.\1",
    r"middle_block\.1\.proj_in\.(.+)": r"diffusion.unet.mid.attn.proj_in.\1",
    r"middle_block\.1\.transformer_blocks\.(\d+)\.attn1\.to_q\.(.+)": r"diffusion.unet.mid.attn.block.\1.self_attn.q.\2",
    r"middle_block\.1\.transformer_blocks\.(\d+)\.attn1\.to_k\.(.+)": r"diffusion.unet.mid.attn.block.\1.self_attn.k.\2",
    r"middle_block\.1\.transformer_blocks\.(\d+)\.attn1\.to_v\.(.+)": r"diffusion.unet.mid.attn.block.\1.self_attn.v.\2",
    r"middle_block\.1\.transformer_blocks\.(\d+)\.attn1\.to_out\.0\.(.+)": r"diffusion.unet.mid.attn.block.\1.self_attn.out.\2",
    r"middle_block\.1\.transformer_blocks\.(\d+)\.attn2\.to_q\.(.+)": r"diffusion.unet.mid.attn.block.\1.cross_attn.q.\2",
    r"middle_block\.1\.transformer_blocks\.(\d+)\.attn2\.to_k\.(.+)": r"diffusion.unet.mid.attn.block.\1.cross_attn.k.\2",
    r"middle_block\.1\.transformer_blocks\.(\d+)\.attn2\.to_v\.(.+)": r"diffusion.unet.mid.attn.block.\1.cross_attn.v.\2",
    r"middle_block\.1\.transformer_blocks\.(\d+)\.attn2\.to_out\.0\.(.+)": r"diffusion.unet.mid.attn.block.\1.cross_attn.out.\2",
    r"middle_block\.1\.transformer_blocks\.(\d+)\.ff\.net\.0\.proj\.(.+)": r"diffusion.unet.mid.attn.block.\1.ff.geglu.\2",
    r"middle_block\.1\.transformer_blocks\.(\d+)\.ff\.net\.2\.(.+)": r"diffusion.unet.mid.attn.block.\1.ff.linear.\2",
    r"middle_block\.1\.transformer_blocks\.(\d+)\.norm1\.(.+)": r"diffusion.unet.mid.attn.block.\1.norm1.\2",
    r"middle_block\.1\.transformer_blocks\.(\d+)\.norm2\.(.+)": r"diffusion.unet.mid.attn.block.\1.norm2.\2",
    r"middle_block\.1\.transformer_blocks\.(\d+)\.norm3\.(.+)": r"diffusion.unet.mid.attn.block.\1.norm3.\2",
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
    r"output_blocks\.(\d+)\.1\.transformer_blocks\.(\d+)\.attn1\.to_q\.(.+)": r"diffusion.unet.up.\1.attn.block.\2.self_attn.q.\3",
    r"output_blocks\.(\d+)\.1\.transformer_blocks\.(\d+)\.attn1\.to_k\.(.+)": r"diffusion.unet.up.\1.attn.block.\2.self_attn.k.\3",
    r"output_blocks\.(\d+)\.1\.transformer_blocks\.(\d+)\.attn1\.to_v\.(.+)": r"diffusion.unet.up.\1.attn.block.\2.self_attn.v.\3",
    r"output_blocks\.(\d+)\.1\.transformer_blocks\.(\d+)\.attn1\.to_out\.0\.(.+)": r"diffusion.unet.up.\1.attn.block.\2.self_attn.out.\3",
    r"output_blocks\.(\d+)\.1\.transformer_blocks\.(\d+)\.attn2\.to_q\.(.+)": r"diffusion.unet.up.\1.attn.block.\2.cross_attn.q.\3",
    r"output_blocks\.(\d+)\.1\.transformer_blocks\.(\d+)\.attn2\.to_k\.(.+)": r"diffusion.unet.up.\1.attn.block.\2.cross_attn.k.\3",
    r"output_blocks\.(\d+)\.1\.transformer_blocks\.(\d+)\.attn2\.to_v\.(.+)": r"diffusion.unet.up.\1.attn.block.\2.cross_attn.v.\3",
    r"output_blocks\.(\d+)\.1\.transformer_blocks\.(\d+)\.attn2\.to_out\.0\.(.+)": r"diffusion.unet.up.\1.attn.block.\2.cross_attn.out.\3",
    r"output_blocks\.(\d+)\.1\.transformer_blocks\.(\d+)\.ff\.net\.0\.proj\.(.+)": r"diffusion.unet.up.\1.attn.block.\2.ff.geglu.\3",
    r"output_blocks\.(\d+)\.1\.transformer_blocks\.(\d+)\.ff\.net\.2\.(.+)": r"diffusion.unet.up.\1.attn.block.\2.ff.linear.\3",
    r"output_blocks\.(\d+)\.1\.transformer_blocks\.(\d+)\.norm1\.(.+)": r"diffusion.unet.up.\1.attn.block.\2.norm1.\3",
    r"output_blocks\.(\d+)\.1\.transformer_blocks\.(\d+)\.norm2\.(.+)": r"diffusion.unet.up.\1.attn.block.\2.norm2.\3",
    r"output_blocks\.(\d+)\.1\.transformer_blocks\.(\d+)\.norm3\.(.+)": r"diffusion.unet.up.\1.attn.block.\2.norm3.\3",
    r"output_blocks\.(\d+)\.1\.proj_out\.(.+)": r"diffusion.unet.up.\1.attn.proj_out.\2",
    # Upsamplers (can be at index 1 or 2 depending on attention presence)
    r"output_blocks\.(\d+)\.2\.conv\.(.+)": r"diffusion.unet.up.\1.upsample.\2",
    r"output_blocks\.(\d+)\.1\.conv\.(.+)": r"diffusion.unet.up.\1.upsample.\2",
    # Final output
    r"out\.0\.(.+)": r"diffusion.unet.norm_out.\1",
    r"out\.2\.(.+)": r"diffusion.unet.conv_out.\1",
})

# CLIP Text Encoder
NAME_MAP.update({
    r"text_model\.embeddings\.token_embedding\.(.+)": r"diffusion.text_encoder.token_embd.\1",
    r"text_model\.embeddings\.position_embedding\.(.+)": r"diffusion.text_encoder.pos_embd.\1",
    r"text_model\.encoder\.layers\.(\d+)\.self_attn\.q_proj\.(.+)": r"diffusion.text_encoder.block.\1.self_attn.q.\2",
    r"text_model\.encoder\.layers\.(\d+)\.self_attn\.k_proj\.(.+)": r"diffusion.text_encoder.block.\1.self_attn.k.\2",
    r"text_model\.encoder\.layers\.(\d+)\.self_attn\.v_proj\.(.+)": r"diffusion.text_encoder.block.\1.self_attn.v.\2",
    r"text_model\.encoder\.layers\.(\d+)\.self_attn\.out_proj\.(.+)": r"diffusion.text_encoder.block.\1.self_attn.out.\2",
    r"text_model\.encoder\.layers\.(\d+)\.layer_norm1\.(.+)": r"diffusion.text_encoder.block.\1.norm1.\2",
    r"text_model\.encoder\.layers\.(\d+)\.layer_norm2\.(.+)": r"diffusion.text_encoder.block.\1.norm2.\2",
    r"text_model\.encoder\.layers\.(\d+)\.mlp\.fc1\.(.+)": r"diffusion.text_encoder.block.\1.ff.linear1.\2",
    r"text_model\.encoder\.layers\.(\d+)\.mlp\.fc2\.(.+)": r"diffusion.text_encoder.block.\1.ff.linear2.\2",
    r"text_model\.final_layer_norm\.(.+)": r"diffusion.text_encoder.norm_out.\1",
    r"text_projection\.(.+)": r"diffusion.text_encoder.text_projection.\1",
})


def map_tensor_name(name: str) -> str | None:
    """Map CompVis tensor name to Llama format."""
    # Try direct match
    for pattern, replacement in NAME_MAP.items():
        if re.match(pattern, name):
            return re.sub(pattern, replacement, name)

    # Try stripping known prefixes
    for prefix in SD15_PREFIXES:
        if name.startswith(prefix):
            stripped = name[len(prefix):]
            for pattern, replacement in NAME_MAP.items():
                if re.match(pattern, stripped):
                    return re.sub(pattern, replacement, stripped)

    return None


# GGML type to gguf GGMLQuantizationType mapping
GGML_TYPE_MAP = {
    0: GGMLQuantizationType.F32,
    1: GGMLQuantizationType.F16,
    2: GGMLQuantizationType.Q4_0,
    3: GGMLQuantizationType.Q4_1,
    6: GGMLQuantizationType.Q5_0,
    7: GGMLQuantizationType.Q5_1,
    8: GGMLQuantizationType.Q8_0,
    9: GGMLQuantizationType.Q8_1,
    10: GGMLQuantizationType.Q2_K,
    11: GGMLQuantizationType.Q3_K,
    12: GGMLQuantizationType.Q4_K,
    13: GGMLQuantizationType.Q5_K,
    14: GGMLQuantizationType.Q6_K,
    15: GGMLQuantizationType.Q8_K,
    28: GGMLQuantizationType.BF16,
}


def write_component(tensors, output_path, arch, metadata_fn):
    """Write a set of tensors as a GGUF file with given metadata."""
    writer = GGUFWriter(output_path, arch=arch)
    metadata_fn(writer)

    count = 0
    for tensor, new_name in tensors:
        data = tensor.data
        tt = tensor.tensor_type
        tensor_type = GGML_TYPE_MAP.get(tt.value if hasattr(tt, 'value') else tt)
        if tensor_type is None:
            print(f"  Warning: unknown tensor type {tt} for {new_name}, skipping")
            continue
        writer.add_tensor(new_name, data, raw_dtype=tensor_type)
        count += 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    output_size = os.path.getsize(output_path)
    print(f"  Wrote {output_path} ({output_size / (1024*1024):.1f} MB, {count} tensors)")


def main():
    parser = argparse.ArgumentParser(description="Remap sd.cpp GGUF tensor names to Llama format")
    parser.add_argument("--input", "-i", required=True, help="Input GGUF file (sd.cpp format)")
    parser.add_argument("--output-dir", "-o", required=True, help="Output directory for split GGUF files")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Reading GGUF: {args.input}")

    from gguf import GGUFReader
    reader = GGUFReader(args.input)

    print(f"  Tensors: {len(reader.tensors)}")
    print(f"  KV pairs: {len(reader.fields)}")

    # Map all tensor names and categorize by component
    vae_tensors = []
    unet_tensors = []
    te_tensors = []
    unmapped = []

    for tensor in reader.tensors:
        name = tensor.name
        new_name = map_tensor_name(name)
        if new_name:
            if new_name.startswith("diffusion.vae."):
                vae_tensors.append((tensor, new_name))
            elif new_name.startswith("diffusion.unet."):
                unet_tensors.append((tensor, new_name))
            elif new_name.startswith("diffusion.text_encoder."):
                te_tensors.append((tensor, new_name))
            else:
                unmapped.append(name)
        else:
            unmapped.append(name)

    print(f"\nMapped: VAE={len(vae_tensors)}, UNet={len(unet_tensors)}, TextEncoder={len(te_tensors)}")
    if unmapped:
        print(f"Unmapped: {len(unmapped)} tensors")
        for name in unmapped[:5]:
            print(f"  - {name}")

    # Write VAE
    def vae_metadata(w):
        w.add_string("diffusion.type", "sd15")
        w.add_float32("diffusion.vae.scaling_factor", 0.18215)
        w.add_uint32("diffusion.vae.encoder.in_channels", 3)
        w.add_uint32("diffusion.vae.encoder.out_channels", 4)

    print("\nWriting VAE...")
    write_component(vae_tensors,
                    os.path.join(args.output_dir, "sd15-vae-q8_0.gguf"),
                    "diffusion-vae", vae_metadata)

    # Write U-Net
    def unet_metadata(w):
        w.add_string("diffusion.type", "sd15")
        w.add_uint32("diffusion.unet.in_channels", 4)
        w.add_uint32("diffusion.unet.out_channels", 4)
        w.add_uint32("diffusion.unet.model_channels", 320)
        w.add_uint32("diffusion.unet.context_dim", 768)

    print("Writing U-Net...")
    write_component(unet_tensors,
                    os.path.join(args.output_dir, "sd15-unet-q8_0.gguf"),
                    "diffusion-unet", unet_metadata)

    # Write Text Encoder
    def te_metadata(w):
        w.add_string("diffusion.type", "sd15")
        w.add_uint32("diffusion.text_encoder.hidden_size", 768)
        w.add_uint32("diffusion.text_encoder.num_layers", 12)
        w.add_uint32("diffusion.text_encoder.num_heads", 12)

    print("Writing Text Encoder...")
    write_component(te_tensors,
                    os.path.join(args.output_dir, "sd15-clip-q8_0.gguf"),
                    "diffusion-text-encoder", te_metadata)

    print("\nDone! Files written to:", args.output_dir)


if __name__ == "__main__":
    main()
