#!/usr/bin/env python3
"""Convert a PQ4_0 GGUF model to PQ4_1 format (lossless).

PQ4_0: QK=32, 18 bytes/block (4.5 bpw), 4 sub-blocks per 128-element group
        Each sub-block: { half dr; uint8_t qs[16]; }
        Nibble packing: consecutive-pair: qs[j] = elem[2j] | (elem[2j+1] << 4)

PQ4_1: QK=128, 66 bytes/block (4.125 bpw), single block per 128 elements
        Block: { half dr; uint8_t qs[64]; }
        Nibble packing: first-half/second-half: qs[j] = elem[j] | (elem[j+64] << 4)

The conversion is lossless: same FWHT, same quantization grid, just removes
3 redundant scale copies and repacks nibbles.

Usage:
    python scripts/convert-pq4_0-to-pq4_1.py input-PQ4_0.gguf output-PQ4_1.gguf
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gguf-py"))

from gguf.constants import GGMLQuantizationType, GGML_QUANT_SIZES, GGUFValueType
from gguf.gguf_reader import GGUFReader
from gguf.gguf_writer import GGUFWriter


PQ4_0_BLOCK_SIZE = 18   # 2 (half dr) + 16 (qs)
PQ4_0_QK = 32
PQ4_1_BLOCK_SIZE = 66   # 2 (half dr) + 64 (qs)
PQ4_1_QK = 128
SUBS_PER_GROUP = 4      # 4 PQ4_0 sub-blocks per 128-element group


def repack_pq4_0_to_pq4_1(data: np.ndarray, n_elements: int) -> np.ndarray:
    """Repack PQ4_0 tensor data to PQ4_1 format.

    For each 128-element group (4 PQ4_0 sub-blocks):
    1. Take dr from first sub-block (all 4 are identical)
    2. Unpack all nibbles from consecutive-pair to sequential order
    3. Repack as first-half/second-half into 64-byte qs array
    """
    raw = data.view(np.uint8).ravel()  # flatten reader's multi-dim byte array to 1D
    n_groups = n_elements // PQ4_1_QK
    n_sub_blocks = n_elements // PQ4_0_QK

    assert n_sub_blocks * PQ4_0_BLOCK_SIZE == raw.size, \
        f"Data size mismatch: {raw.size} != {n_sub_blocks} * {PQ4_0_BLOCK_SIZE}"

    # Reshape into sub-blocks: [n_sub_blocks, 18]
    sub_blocks = raw.reshape(n_sub_blocks, PQ4_0_BLOCK_SIZE)

    # Group into 128-element groups: [n_groups, 4, 18]
    groups = sub_blocks.reshape(n_groups, SUBS_PER_GROUP, PQ4_0_BLOCK_SIZE)

    # Extract dr (first 2 bytes) from first sub-block of each group
    # All 4 sub-blocks have the same dr, so just take the first
    dr_bytes = groups[:, 0, 0:2]  # [n_groups, 2]

    # Extract all nibble bytes: 16 bytes per sub-block, 4 sub-blocks
    # qs_pq4_0[g][s][j] for group g, sub-block s, byte j
    qs_all = groups[:, :, 2:]  # [n_groups, 4, 16]

    # Unpack PQ4_0 consecutive-pair nibbles to sequential 4-bit values
    # PQ4_0: qs[j] = elem[2j] | (elem[2j+1] << 4)
    # So for each byte: low nibble = elem[2j], high nibble = elem[2j+1]
    # Each sub-block has 16 bytes -> 32 elements in order: 0,1,2,...,31

    # For each sub-block, extract all 32 elements
    # elements[g][s] = array of 32 4-bit values for group g, sub-block s
    all_elements = np.zeros((n_groups, PQ4_1_QK), dtype=np.uint8)

    for s in range(SUBS_PER_GROUP):
        qs_sub = qs_all[:, s, :]  # [n_groups, 16]
        for j in range(16):
            # PQ4_0 consecutive-pair: qs[j] = elem[2j] | (elem[2j+1] << 4)
            low = qs_sub[:, j] & 0x0F           # elem[2j]
            high = (qs_sub[:, j] >> 4) & 0x0F   # elem[2j+1]
            all_elements[:, s * 32 + 2 * j] = low
            all_elements[:, s * 32 + 2 * j + 1] = high

    # Repack as PQ4_1 first-half/second-half:
    # qs[j] = elem[j] | (elem[j+64] << 4) for j = 0..63
    qs_pq4_1 = np.zeros((n_groups, 64), dtype=np.uint8)
    for j in range(64):
        qs_pq4_1[:, j] = all_elements[:, j] | (all_elements[:, j + 64] << 4)

    # Build PQ4_1 blocks: [n_groups, 66]
    out = np.zeros((n_groups, PQ4_1_BLOCK_SIZE), dtype=np.uint8)
    out[:, 0:2] = dr_bytes
    out[:, 2:66] = qs_pq4_1

    return out.reshape(-1)


def main():
    parser = argparse.ArgumentParser(description="Convert PQ4_0 GGUF to PQ4_1 (lossless)")
    parser.add_argument("input", help="Input PQ4_0 GGUF file")
    parser.add_argument("output", help="Output PQ4_1 GGUF file")
    args = parser.parse_args()

    print(f"Reading {args.input}...")
    reader = GGUFReader(args.input)

    print(f"  Architecture: {reader.fields.get('general.architecture', 'unknown')}")
    print(f"  Tensors: {len(reader.tensors)}")

    # Get architecture from source model
    arch_field = reader.fields.get("general.architecture")
    arch = arch_field.contents() if arch_field else ""
    print(f"  Architecture: {arch}")

    writer = GGUFWriter(args.output, arch=arch)

    # Copy all KV metadata (skip architecture since it's set via arch=)
    for field_name, field in reader.fields.items():
        if field_name.startswith("GGUF.") or field_name == "general.architecture":
            continue
        if not field.types:
            continue
        try:
            vtype = GGUFValueType(field.types[0]) if not isinstance(field.types[0], GGUFValueType) else field.types[0]
            val = field.contents()
            if vtype == GGUFValueType.ARRAY:
                writer.add_array(field_name, val)
            else:
                writer.add_key_value(field_name, val, vtype)
        except Exception as e:
            print(f"  Warning: skipping KV field {field_name}: {e}")

    def element_shape_to_byte_shape(shape, qtype):
        """Convert element shape to byte shape for quantized types.
        quant_shape_from_byte_shape expects the LAST dim to be in bytes."""
        block_size, type_size = GGML_QUANT_SIZES[qtype]
        byte_shape = list(shape)
        byte_shape[-1] = shape[-1] // block_size * type_size
        return byte_shape

    # Convert tensors
    # NOTE on shape conventions:
    #   tensor.shape  = GGUF dims (ne[0] first, column-major order)
    #   tensor.data.shape = numpy dims (reversed, row-major order)
    #   GGUFWriter expects numpy convention and reverses internally to GGUF
    converted = 0
    kept = 0
    for tensor in reader.tensors:
        if tensor.tensor_type == GGMLQuantizationType.PQ4_0:
            # Convert PQ4_0 -> PQ4_1
            new_data = repack_pq4_0_to_pq4_1(tensor.data, tensor.n_elements)
            # Convert GGUF element shape to numpy order, then to PQ4_1 byte shape
            elem_shape_numpy = list(reversed(tensor.shape.tolist()))
            byte_shape = element_shape_to_byte_shape(elem_shape_numpy, GGMLQuantizationType.PQ4_1)
            writer.add_tensor(
                tensor.name,
                new_data,
                raw_shape=byte_shape,
                raw_dtype=GGMLQuantizationType.PQ4_1,
            )
            converted += 1
            if converted <= 3 or converted % 50 == 0:
                old_bytes = tensor.n_elements // PQ4_0_QK * PQ4_0_BLOCK_SIZE
                new_bytes = tensor.n_elements // PQ4_1_QK * PQ4_1_BLOCK_SIZE
                saving = old_bytes - new_bytes
                print(f"  [{converted}] {tensor.name}: PQ4_0 -> PQ4_1 "
                      f"({old_bytes:,} -> {new_bytes:,} bytes, -{saving:,})")
        else:
            # Keep non-PQ4_0 tensors as-is
            qtype = tensor.tensor_type
            block_size = GGML_QUANT_SIZES.get(qtype, (1, 0))[0]
            if block_size > 1:
                # Truly quantized (Q8_0, etc.) — data is uint8 with numpy byte shape
                # tensor.data.shape is already in numpy convention with byte dims
                writer.add_tensor(
                    tensor.name,
                    tensor.data,
                    raw_shape=list(tensor.data.shape),
                    raw_dtype=qtype,
                )
            else:
                # F16/F32/BF16/I32 etc. — pass directly, no shape conversion
                writer.add_tensor(tensor.name, tensor.data)
            kept += 1

    print(f"\nConverted {converted} tensors from PQ4_0 to PQ4_1")
    print(f"Kept {kept} tensors unchanged")

    print(f"Writing {args.output}...")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    in_size = Path(args.input).stat().st_size
    out_size = Path(args.output).stat().st_size
    saving = in_size - out_size
    print(f"\nDone! {in_size / 1e9:.2f} GB -> {out_size / 1e9:.2f} GB ({saving / 1e9:.2f} GB smaller, {saving / in_size * 100:.1f}%)")


if __name__ == "__main__":
    main()
