"""Compares q4v-dump-run --video (C++ video preprocessing + tower) with the HF references (W8d).
  compare_video.py REF_PX_DIR REF_EMB_DIR CPP_DIR PX_TOL EMB_TOL [--expect-fail]
REF_PX_DIR: video_hf.py's ref/ (pixel_values.bin, grid.txt); REF_EMB_DIR: vision_ref.py pixels' output (merged.bin); CPP_DIR: q4v-dump-run's output.
Reports the grid, the pixel_values difference (max abs, share of values off by more than one 8-bit level = 1/127.5, relative L2) and the embeddings' relative L2.
Exit 0 when both are below their tolerance (or, with --expect-fail, when at least one is above: a RED control)."""
import sys
from pathlib import Path

import numpy as np

ref_px, ref_emb, cpp, px_tol, emb_tol = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
expect_fail = "--expect-fail" in sys.argv
g_ref, g_cpp = (tuple(int(v) for v in (d / "grid.txt").read_text().split()) for d in (ref_px, cpp))
bad = 0
if g_ref != g_cpp:
    print(f"grid MISMATCH ref {g_ref} cpp {g_cpp}")
    bad += 1
a = np.fromfile(ref_px / "pixel_values.bin", "<f4").astype(np.float64)
b = np.fromfile(cpp / "pixel_values.bin", "<f4").astype(np.float64)
if a.shape != b.shape:
    print(f"pixel_values SIZE {a.shape} vs {b.shape}")
    bad += 1
else:
    d = np.abs(a - b)
    rel = np.linalg.norm(a - b) / np.linalg.norm(a)
    print(f"pixel_values: rel L2 {rel:.3e}  max|d| {d.max():.4f} (one 8-bit level = {1/127.5:.4f})  values off by > 1 level: {np.mean(d > 1/127.5 + 1e-6):.2e}")
    bad += rel > px_tol
e = np.fromfile(ref_emb / "merged.bin", "<f4").astype(np.float64)
f = np.fromfile(cpp / "merged.bin", "<f4").astype(np.float64)
if e.shape != f.shape:
    print(f"merged SIZE {e.shape} vs {f.shape}")
    bad += 1
else:
    rel = np.linalg.norm(e - f) / np.linalg.norm(e)
    print(f"embeddings:   rel L2 {rel:.3e}  max|d| {np.abs(e - f).max():.3e}   ({e.size // 1} values)")
    bad += rel > emb_tol
print(("FAIL" if bad else "OK") + (f" (RED control: {'rejected as required' if bad else 'NOT rejected'})" if expect_fail else ""))
sys.exit((0 if bad else 1) if expect_fail else (1 if bad else 0))
