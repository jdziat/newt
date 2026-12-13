"""Compares the stage dumps of q4v-dump-run (C++ clip graph) with vision_ref.py (transformers float32): relative L2 per stage.
  compare_vision.py REF_DIR CPP_DIR TOL [--expect-fail]
Stages: pos, blk_0 .. blk_N, merged. Exit 0 when every stage is below TOL (or, with --expect-fail, when at least one stage is above it: a RED control)."""
import sys
from pathlib import Path

import numpy as np

ref, cpp, tol = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
expect_fail = "--expect-fail" in sys.argv
stages = ["pos"] + sorted((p.stem for p in ref.glob("blk_*.bin")), key=lambda s: int(s.split("_")[1])) + ["merged"]
worst = 0.0
bad = 0
for st in stages:
    a = np.fromfile(ref / f"{st}.bin", "<f4").astype(np.float64)
    f = cpp / f"{st}.bin"
    if not f.exists():
        print(f"{st:8s} MISSING")
        bad += 1
        continue
    b = np.fromfile(f, "<f4").astype(np.float64)
    if a.shape != b.shape:
        print(f"{st:8s} SIZE {a.shape} vs {b.shape}")
        bad += 1
        continue
    rel = np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-30)
    worst = max(worst, rel)
    print(f"{st:8s} rel L2 {rel:.3e}  max|d| {np.abs(a - b).max():.3e}")
    bad += rel > tol
verdict = 'FAIL' if bad else 'OK'
print(f"{ref.name}: worst {worst:.3e} tol {tol:.0e} -> {verdict}" + (f" (RED control: {'rejected as required' if bad else 'NOT rejected, exit 1'})" if expect_fail else ""))
sys.exit((0 if bad else 1) if expect_fail else (1 if bad else 0))
