#!/usr/bin/env python3
"""Compare the logits dumps of test-qwen4exp-multiseq QWEN4EXP_MS_DUMP_CHUNKS runs: chunk_cmp.py V DIR_A DIR_B (per-position max|d| of every chunk size)."""
import sys
import numpy as np

V = int(sys.argv[1])
a, b = sys.argv[2], sys.argv[3]
for ca in (1, 7, 64):
    for cb in (1, 7, 64):
        if (a, ca) > (b, cb):
            continue
        x = np.fromfile(f"{a}/chunk{ca}.f32", dtype=np.float32).reshape(-1, V)
        y = np.fromfile(f"{b}/chunk{cb}.f32", dtype=np.float32).reshape(-1, V)
        d = np.abs(x - y).max(axis=1)
        bad = np.nonzero(d > 1e-2)[0]
        am = int((x.argmax(1) != y.argmax(1)).sum())
        print(f"{a}:{ca} vs {b}:{cb}: max|d| {d.max():.3e} at pos {int(d.argmax())}, first pos > 1e-2: {int(bad[0]) if len(bad) else None}, argmax flips {am}")
