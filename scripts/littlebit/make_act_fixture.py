#!/usr/bin/env python3
"""Write a binary W1Ax fixture: one LittleBit path, its input and the expected output computed with act_quant.py (numpy).

tests/test-littlebit --act-fixture FILE runs ggml_littlebit_mul_mat with ggml_littlebit_set_act_bits on it and compares.
Layout (little endian): int32 d_out, d_in, r, n, act_bits; uint8 u[d_out * rb]; uint8 v[d_in * rb]; float32 h, g, l, x[n * d_in], y[n * d_out].
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import act_quant as aq  # noqa: E402
import littlebit as lb  # noqa: E402


def make(d_out, d_in, r, n, act_bits, seed=0):
    rng = np.random.default_rng(seed)
    w = (rng.standard_normal((d_out, d_in)) / np.sqrt(d_in)).astype(np.float32)
    f = lb.factorize(w, r, residual=False)
    x = rng.standard_normal((n, d_in)).astype(np.float32)
    x[min(1, n - 1)] = 0.0 if n > 1 else x[0]
    t = aq.quantize_np(x * f["g"][None, :], act_bits)
    a = aq.quantize_np((t @ f["v_sign"].astype(np.float32)) * f["l"][None, :], act_bits)
    y = (a @ f["u_sign"].astype(np.float32).T) * f["h"][None, :]
    return f, x, y.astype(np.float32)


def write(path, d_out, d_in, r, n, act_bits, seed=0):
    f, x, y = make(d_out, d_in, r, n, act_bits, seed)
    with open(path, "wb") as fh:
        np.array([d_out, d_in, r, n, act_bits], dtype="<i4").tofile(fh)
        lb.pack_signs(f["u_sign"]).astype(np.uint8).tofile(fh)
        lb.pack_signs(f["v_sign"]).astype(np.uint8).tofile(fh)
        for k in ("h", "g", "l"):
            f[k].astype("<f4").tofile(fh)
        x.astype("<f4").tofile(fh)
        y.astype("<f4").tofile(fh)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for bits in (8, 6, 4):
        for i, (o, k, r, n) in enumerate([(48, 80, 7, 3), (64, 96, 24, 5), (33, 65, 1, 2), (128, 64, 40, 1)]):
            write(os.path.join(a.out, f"act{bits}_{i}.bin"), o, k, r, n, bits, seed=bits * 10 + i)
    print("wrote fixtures to", a.out)
