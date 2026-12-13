#!/usr/bin/env python3
"""Compare tensor data between original sd.cpp GGUF and converted llama GGUF for SD3.5 Large."""

import sys
import numpy as np
from gguf import GGUFReader

ORIGINAL_PATH = "/path/to/models/sd3.5_large-Q8_0.gguf"
CONVERTED_PATH = "/path/to/models/sd3.5_large-Q8_0.gguf.llama.gguf"

# Mapping: (original_name, converted_name, description)
TENSOR_PAIRS = [
    (
        "model.diffusion_model.pos_embed",
        "diffusion.dit.pos_embed",
        "Positional embedding",
    ),
    (
        "model.diffusion_model.joint_blocks.0.x_block.attn.qkv.weight",
        "diffusion.dit.block.0.attn.qkv.weight",
        "Block 0 QKV weight",
    ),
    (
        "model.diffusion_model.x_embedder.proj.weight",
        "diffusion.dit.patch_embed.proj.weight",
        "Patch embed projection weight",
    ),
    (
        "model.diffusion_model.final_layer.linear.weight",
        "diffusion.dit.proj_out.weight",
        "Final proj_out weight",
    ),
    (
        "model.diffusion_model.joint_blocks.0.x_block.mlp.fc1.weight",
        "diffusion.dit.block.0.ff.geglu.weight",
        "Block 0 MLP fc1 / GEGLU weight",
    ),
]


def load_tensor_map(reader):
    """Build name -> tensor mapping."""
    return {t.name: t for t in reader.tensors}


def format_bytes(data_bytes, n=32):
    """Format first n bytes as hex string."""
    return " ".join(f"{b:02x}" for b in data_bytes[:n])


def compare_tensor_pair(orig_tensor, conv_tensor, description):
    """Compare two tensors and report findings."""
    print(f"\n{'='*80}")
    print(f"  {description}")
    print(f"{'='*80}")
    print(f"  Original name:  {orig_tensor.name}")
    print(f"  Converted name: {conv_tensor.name}")
    print(f"  Original shape: {list(orig_tensor.shape)}  dtype: {orig_tensor.tensor_type}")
    print(f"  Converted shape:{list(conv_tensor.shape)}  dtype: {conv_tensor.tensor_type}")

    # Get raw byte data
    orig_data = orig_tensor.data
    conv_data = conv_tensor.data

    orig_bytes = orig_data.tobytes()
    conv_bytes = conv_data.tobytes()

    print(f"  Original raw size:  {len(orig_bytes):,} bytes")
    print(f"  Converted raw size: {len(conv_bytes):,} bytes")

    # Shape comparison
    if list(orig_tensor.shape) != list(conv_tensor.shape):
        print(f"  *** SHAPE MISMATCH ***")
        print(f"      Original:  {list(orig_tensor.shape)}")
        print(f"      Converted: {list(conv_tensor.shape)}")
        if sorted(orig_tensor.shape) == sorted(conv_tensor.shape):
            print(f"      -> Shapes are permutations of each other (possible transpose)")

    # Type comparison
    if orig_tensor.tensor_type != conv_tensor.tensor_type:
        print(f"  *** TYPE MISMATCH ***")
        print(f"      Original:  {orig_tensor.tensor_type}")
        print(f"      Converted: {conv_tensor.tensor_type}")

    # Byte-level comparison
    if len(orig_bytes) != len(conv_bytes):
        print(f"  *** SIZE MISMATCH: {len(orig_bytes):,} vs {len(conv_bytes):,} bytes ***")
        print(f"  Original first 32 bytes:  {format_bytes(orig_bytes)}")
        print(f"  Converted first 32 bytes: {format_bytes(conv_bytes)}")
        return False

    if orig_bytes == conv_bytes:
        print(f"  RESULT: EXACT BYTE MATCH")
        return True
    else:
        # Find first differing byte
        diff_count = 0
        first_diff_pos = None
        for i in range(min(len(orig_bytes), 1_000_000)):  # Check first 1MB for speed
            if orig_bytes[i] != conv_bytes[i]:
                diff_count += 1
                if first_diff_pos is None:
                    first_diff_pos = i
        
        # Quick full comparison
        orig_arr = np.frombuffer(orig_bytes, dtype=np.uint8)
        conv_arr = np.frombuffer(conv_bytes, dtype=np.uint8)
        total_diff = int(np.sum(orig_arr != conv_arr))

        pct_diff = (total_diff / len(orig_bytes)) * 100
        print(f"  RESULT: *** MISMATCH ***")
        print(f"      {total_diff:,} / {len(orig_bytes):,} bytes differ ({pct_diff:.2f}%)")
        if first_diff_pos is not None:
            print(f"      First difference at byte offset {first_diff_pos:,}")

            # Show bytes around the first difference
            start = max(0, first_diff_pos - 8)
            end = min(len(orig_bytes), first_diff_pos + 24)
            print(f"      Original bytes [{start}:{end}]:  {format_bytes(orig_bytes[start:end], 32)}")
            print(f"      Converted bytes [{start}:{end}]: {format_bytes(conv_bytes[start:end], 32)}")

        # Try to interpret as float32 for F32 tensors
        type_name = str(orig_tensor.tensor_type)
        if "F32" in type_name:
            try:
                orig_f32 = np.frombuffer(orig_bytes, dtype=np.float32)
                conv_f32 = np.frombuffer(conv_bytes, dtype=np.float32)
                print(f"\n      As F32 first 8 values:")
                print(f"      Original:  {orig_f32[:8]}")
                print(f"      Converted: {conv_f32[:8]}")
                abs_diff = np.abs(orig_f32 - conv_f32)
                print(f"      Max abs diff:  {abs_diff.max():.8e}")
                print(f"      Mean abs diff: {abs_diff.mean():.8e}")
            except Exception as e:
                print(f"      (Could not interpret as F32: {e})")
        elif "F16" in type_name:
            try:
                orig_f16 = np.frombuffer(orig_bytes, dtype=np.float16)
                conv_f16 = np.frombuffer(conv_bytes, dtype=np.float16)
                print(f"\n      As F16 first 8 values:")
                print(f"      Original:  {orig_f16[:8]}")
                print(f"      Converted: {conv_f16[:8]}")
                abs_diff = np.abs(orig_f16.astype(np.float32) - conv_f16.astype(np.float32))
                print(f"      Max abs diff:  {abs_diff.max():.8e}")
                print(f"      Mean abs diff: {abs_diff.mean():.8e}")
            except Exception as e:
                print(f"      (Could not interpret as F16: {e})")

        # Show first 64 bytes of each
        print(f"\n      First 64 bytes of original:  {format_bytes(orig_bytes, 64)}")
        print(f"      First 64 bytes of converted: {format_bytes(conv_bytes, 64)}")

        return False


def main():
    print(f"Loading original GGUF: {ORIGINAL_PATH}")
    orig_reader = GGUFReader(ORIGINAL_PATH)
    print(f"  Found {len(orig_reader.tensors)} tensors")

    print(f"\nLoading converted GGUF: {CONVERTED_PATH}")
    conv_reader = GGUFReader(CONVERTED_PATH)
    print(f"  Found {len(conv_reader.tensors)} tensors")

    orig_map = load_tensor_map(orig_reader)
    conv_map = load_tensor_map(conv_reader)

    # Show a few tensor names from each for reference
    print(f"\n--- Sample original tensor names (first 15) ---")
    for t in orig_reader.tensors[:15]:
        print(f"  {t.name:70s} shape={list(t.shape)} type={t.tensor_type}")

    print(f"\n--- Sample converted tensor names (first 15) ---")
    for t in conv_reader.tensors[:15]:
        print(f"  {t.name:70s} shape={list(t.shape)} type={t.tensor_type}")

    # Compare each pair
    results = {}
    for orig_name, conv_name, desc in TENSOR_PAIRS:
        if orig_name not in orig_map:
            print(f"\n{'='*80}")
            print(f"  {desc}")
            print(f"{'='*80}")
            print(f"  *** Original tensor NOT FOUND: {orig_name}")
            matches = [n for n in orig_map if any(part in n for part in orig_name.split(".")[-2:])]
            if matches:
                print(f"  Possible matches: {matches[:5]}")
            results[desc] = "MISSING_ORIG"
            continue

        if conv_name not in conv_map:
            print(f"\n{'='*80}")
            print(f"  {desc}")
            print(f"{'='*80}")
            print(f"  *** Converted tensor NOT FOUND: {conv_name}")
            matches = [n for n in conv_map if any(part in n for part in conv_name.split(".")[-2:])]
            if matches:
                print(f"  Possible matches: {matches[:5]}")
            results[desc] = "MISSING_CONV"
            continue

        match = compare_tensor_pair(orig_map[orig_name], conv_map[conv_name], desc)
        results[desc] = "MATCH" if match else "MISMATCH"

    # Summary
    print(f"\n\n{'='*80}")
    print(f"  SUMMARY")
    print(f"{'='*80}")
    for desc, result in results.items():
        status = "OK" if result == "MATCH" else "FAIL"
        print(f"  [{status:4s}] {desc}: {result}")

    # Tensor count comparison
    print(f"\n\n--- Tensor count comparison ---")
    print(f"  Original:  {len(orig_reader.tensors)} tensors")
    print(f"  Converted: {len(conv_reader.tensors)} tensors")

    # Check for all pos_embed tensors
    print(f"\n--- All pos_embed tensors ---")
    for t in orig_reader.tensors:
        if "pos_embed" in t.name.lower():
            print(f"  ORIG: {t.name:70s} shape={list(t.shape)} type={t.tensor_type}")
    for t in conv_reader.tensors:
        if "pos_embed" in t.name.lower():
            print(f"  CONV: {t.name:70s} shape={list(t.shape)} type={t.tensor_type}")

    # Check for all patch_embed / x_embedder tensors
    print(f"\n--- All patch_embed / x_embedder tensors ---")
    for t in orig_reader.tensors:
        if "x_embedder" in t.name.lower() or "patch_embed" in t.name.lower():
            print(f"  ORIG: {t.name:70s} shape={list(t.shape)} type={t.tensor_type}")
    for t in conv_reader.tensors:
        if "x_embedder" in t.name.lower() or "patch_embed" in t.name.lower():
            print(f"  CONV: {t.name:70s} shape={list(t.shape)} type={t.tensor_type}")

    # Check for final_layer / proj_out tensors
    print(f"\n--- All final_layer / proj_out tensors ---")
    for t in orig_reader.tensors:
        if "final_layer" in t.name.lower() or "proj_out" in t.name.lower():
            print(f"  ORIG: {t.name:70s} shape={list(t.shape)} type={t.tensor_type}")
    for t in conv_reader.tensors:
        if "final_layer" in t.name.lower() or "proj_out" in t.name.lower():
            print(f"  CONV: {t.name:70s} shape={list(t.shape)} type={t.tensor_type}")


if __name__ == "__main__":
    main()
