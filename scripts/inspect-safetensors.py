#!/usr/bin/env python3
"""Inspect tensor names and shapes in a SafeTensors file."""
import sys
import json
import struct
from pathlib import Path

def inspect(path, show_all=False):
    with open(path, "rb") as f:
        metadata_length = struct.unpack("<Q", f.read(8))[0]
        metadata = json.loads(f.read(metadata_length).decode("utf-8"))

    tensors = {}
    for name, info in metadata.items():
        if name == "__metadata__":
            continue
        tensors[name] = {
            "dtype": info["dtype"],
            "shape": info["shape"],
        }

    print(f"File: {path}")
    print(f"Tensors: {len(tensors)}")
    print()

    if show_all:
        for name in sorted(tensors.keys()):
            info = tensors[name]
            print(f"  {name}: {info['dtype']} {info['shape']}")
    else:
        # Show first block and non-block tensors
        for name in sorted(tensors.keys()):
            info = tensors[name]
            # Show block 0 + all non-block tensors
            if "blocks.0." in name or "blocks." not in name:
                print(f"  {name}: {info['dtype']} {info['shape']}")

if __name__ == "__main__":
    inspect(Path(sys.argv[1]))
