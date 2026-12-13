#!/usr/bin/env python3
"""Compare two QWEN4EXP_TRAIN_NODEDUMP files (same graph, two backends): print the first nodes whose L2 norm departs by more than --tol, in execution order."""
import argparse

def read(p):
    out = []
    for line in open(p):
        n, op, ne, norm, bad = line.rstrip("\n").split("\t")
        out.append((n, op, ne, float(norm), int(bad)))
    return out

ap = argparse.ArgumentParser()
ap.add_argument("a"); ap.add_argument("b")
ap.add_argument("--tol", type=float, default=2e-2)
ap.add_argument("--show", type=int, default=12)
args = ap.parse_args()
A, B = read(args.a), read(args.b)
print(f"{len(A)} vs {len(B)} nodes")
shown = 0
for i, (x, y) in enumerate(zip(A, B)):
    if x[1] != y[1] or x[2] != y[2]:
        print(f"node {i}: op/shape mismatch {x[:3]} vs {y[:3]} (graphs differ, stop)"); break
    rel = abs(x[3] - y[3]) / (abs(x[3]) + 1e-12)
    if rel > args.tol or x[4] != y[4]:
        print(f"node {i}: {x[0]:28s} {x[1]:14s} ne {x[2]:18s} norm {x[3]:.6e} vs {y[3]:.6e}  rel {rel:.2e}  nonfinite {x[4]}/{y[4]}")
        shown += 1
        if shown >= args.show: break
