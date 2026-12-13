#!/usr/bin/env python3
"""Per-expert factors vs experts sharing their input side, on the real weights of one expert stack (init quality, no training).

Compares, at the same bits per weight (granite_moe.budget):
  per_expert  every expert factorized alone (what the converter and the trainer do)
  shared_in   the experts of the stack stacked along d_out into one (E * d_out) x d_in matrix and factorized once: V, g, l shared,
              U and h per expert row block, a much larger rank for the same bits

and reports the relative Frobenius error of the reconstruction, per expert mean and worst. Data: a GGUF of the dense model.

    expert_design_study.py --gguf granite-f16.gguf --layers 0 12 23 --bpw 1.0
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import granite_moe as gm  # noqa: E402
import littlebit as lb  # noqa: E402
import qat_moe as qm  # noqa: E402


def rel(w, recon):
    num = np.linalg.norm((w - recon).reshape(len(w), -1), axis=1)
    den = np.linalg.norm(w.reshape(len(w), -1), axis=1)
    return num / den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--layers", type=int, nargs="+", default=[0])
    ap.add_argument("--kinds", nargs="+", default=["gate", "up", "down"])
    ap.add_argument("--bpw", type=float, default=1.0)
    args = ap.parse_args()
    dense = qm.read_dense(args.gguf)
    print("layer kind  shape            | per-expert: rank  mean-err  worst-err | shared-in: rank  mean-err  worst-err | bpw (pe / si)")
    for il in args.layers:
        for kind in args.kinds:
            name = f"blk.{il}.ffn_{kind}_exps.weight"
            w = dense[name].astype(np.float32)
            E, d_out, d_in = w.shape
            b = gm.budget(d_out, d_in, E, args.bpw)
            f = gm.factorize_experts(w, b["per_expert"]["rank"])
            e1 = rel(w.astype(np.float64), gm.dense_from_stack(f).astype(np.float64))
            big = w.reshape(E * d_out, d_in)
            fs = lb.factorize(big, b["shared_in"]["rank"], residual=True)
            rs = lb.dense_from_factors(fs).reshape(E, d_out, d_in).astype(np.float64)
            e2 = rel(w.astype(np.float64), rs)
            print(f"{il:5d} {kind:5s} {E}x{d_out}x{d_in:<6d} | {b['per_expert']['rank']:14d}  {e1.mean():.4f}  {e1.max():.4f} |"
                  f" {b['shared_in']['rank']:14d}  {e2.mean():.4f}  {e2.max():.4f} | {b['per_expert']['bpw']:.4f} / {b['shared_in']['bpw']:.4f}",
                  flush=True)


if __name__ == "__main__":
    main()
