#!/usr/bin/env python3
"""Write a LittleBit GGUF fixture plus an input and the Python-computed expected output.

Used by tests/test-littlebit.cpp (run with the fixture directory as argv[1]) to prove the C++
op and the Python packer agree on the bit convention. Output files in --out:
  lb.gguf   factors for tensor "blk.0.ffn_up" (primary and residual path)
  x.bin     F32 [n, d_in] row-major
  y.bin     F32 [n, d_out] row-major, forward_factored(f, x)
  shape.txt "d_out d_in r n"
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import littlebit as lb  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--d-out", type=int, default=37)
    ap.add_argument("--d-in", type=int, default=53)
    ap.add_argument("--rank", type=int, default=11)
    ap.add_argument("--n", type=int, default=5)
    args = ap.parse_args()

    from gguf import GGUFWriter

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(7)
    w = rng.standard_normal((args.d_out, args.d_in)).astype(np.float32)
    f = lb.factorize(w, args.rank, residual=True)
    x = rng.standard_normal((args.n, args.d_in)).astype(np.float32)
    y = lb.forward_factored(f, x).astype(np.float32)

    writer = GGUFWriter(os.path.join(args.out, "lb.gguf"), "littlebit")
    lb.add_linear_to_writer(writer, "blk.0.ffn_up", f, args.d_out, args.d_in)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    x.tofile(os.path.join(args.out, "x.bin"))
    y.tofile(os.path.join(args.out, "y.bin"))
    with open(os.path.join(args.out, "shape.txt"), "w") as fh:
        fh.write(f"{args.d_out} {args.d_in} {args.rank} {args.n}\n")


if __name__ == "__main__":
    main()
