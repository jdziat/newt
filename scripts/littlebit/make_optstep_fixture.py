#!/usr/bin/env python3
"""Pin the Python reference trace of the Muon-family optimizer step (plan P6a/P6b).

Runs scripts/littlebit/qat_opt.py (LBOpt, rules meqmuon and normuon, F32, CPU) on fixed latent
matrices with fixed gradients for 100 steps and records the latent and the optimizer state after
step 1 and after step 100. The native op (GGML_OP_OPT_STEP_EX, rules MEQMUON / NORMUON) must reproduce
it: tests/test-opt-step-ex.cpp reads the file this script writes (tests/data/littlebit-optstep.bin).

File layout (little endian):
  magic "LBOS0001", u32 n_cases, then per case:
    char name[32], i32 rule (5 meqmuon, 6 normuon), i32 ne[4] (ggml order: ne[0] = columns), i32 steps_total,
    f32 lr, wd, beta1, beta2, eps, rho,
    f32 x0[n], f32 grads[steps_total][n],
    for each checkpoint in (1, steps_total): f32 x[n], f32 momentum[n], f32 v[L*R] (normuon only, else absent)
Gradients are low rank plus noise, with a per-step amplitude drift and (3-D case) an expert whose gradient is
exactly zero for the first 40 steps, so the zero-matrix and the rank-deficient paths are in the trace.
"""
import argparse
import os
import struct
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qat_opt as qo  # noqa: E402

STEPS = 100
RULE_ID = {"meqmuon": 5, "normuon": 6}


def cases():
    # (name, shape [L, R, C] in torch order or [R, C], seed)
    return [("tall48x6", (48, 6), 1), ("wide6x40", (6, 40), 2), ("square16", (16, 16), 3), ("expert3x20x5", (3, 20, 5), 4)]


def make_grads(shape, seed):
    rng = np.random.default_rng(seed)
    x0 = (rng.standard_normal(shape) * 0.5).astype(np.float32)
    L = shape[0] if len(shape) == 3 else 1
    R, C = shape[-2], shape[-1]
    grads = []
    basis = [(rng.standard_normal((L, R, 3)).astype(np.float32), rng.standard_normal((L, 3, C)).astype(np.float32)) for _ in range(2)]
    for t in range(STEPS):
        a, b = basis[t % 2]
        g = (a @ b) * np.float32(0.05 * (1.0 + 0.5 * np.sin(t / 7.0)))
        g = g + rng.standard_normal((L, R, C)).astype(np.float32) * np.float32(5e-3)
        if len(shape) == 3 and t < 40:
            g[1] = 0.0  # expert 1 sees no tokens for 40 steps
        grads.append(g.reshape(shape).astype(np.float32))
    return x0, grads


def run(rule, shape, seed, lr, wd):
    x0, grads = make_grads(shape, seed)
    p = torch.nn.Parameter(torch.from_numpy(x0.copy()))
    betas = (0.95, 0.0) if rule == "meqmuon" else (0.95, 0.95)
    opt = qo.LBOpt([dict(params=[p], rule=rule, lr=lr, weight_decay=wd, betas=betas)], lr=lr)
    snaps = {}
    for t in range(STEPS):
        p.grad = torch.from_numpy(grads[t].copy())
        opt.step()
        if t + 1 in (1, STEPS):
            st = opt.state[p]
            snaps[t + 1] = (p.detach().numpy().copy(), st["momentum"].numpy().copy(), st["v"].numpy().copy() if "v" in st else None)
    return x0, grads, snaps, betas


def write(path):
    out = bytearray(b"LBOS0001")
    plan = [(r, c) for r in ("meqmuon", "normuon") for c in cases()]
    out += struct.pack("<I", len(plan))
    for rule, (name, shape, seed) in plan:
        lr, wd = 7e-3, 0.01   # lr large enough that 100 steps move the latent far; wd exercises the decay-first order
        x0, grads, snaps, betas = run(rule, shape, seed, lr, wd)
        ne = [shape[-1], shape[-2], shape[0] if len(shape) == 3 else 1, 1]
        out += struct.pack("<32s", f"{rule}-{name}".encode())
        out += struct.pack("<i4ii", RULE_ID[rule], *ne, STEPS)
        out += struct.pack("<6f", lr, wd, betas[0], betas[1], 1e-8, 0.2)
        out += x0.astype("<f4").tobytes()
        for g in grads:
            out += g.astype("<f4").tobytes()
        for t in (1, STEPS):
            x, m, v = snaps[t]
            out += x.astype("<f4").tobytes() + m.astype("<f4").tobytes()
            if rule == "normuon":
                out += v.astype("<f4").tobytes()
    with open(path, "wb") as f:
        f.write(out)
    return len(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=os.path.join(HERE, "..", "..", "tests", "data", "littlebit-optstep.bin"))
    a = ap.parse_args()
    print(a.out, write(a.out), "bytes")
