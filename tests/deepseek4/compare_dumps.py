#!/usr/bin/env python3
"""Compare two dsv4-dump-run dumps of the SAME model and tokens (Task 11.5: CPU vs Vulkan, `dsv4-dump-run --ngl 0` against `--ngl 99`).

  compare_dumps.py REF_DIR OTHER_DIR [--logits REF.bin OTHER.bin --vocab N] [--max-rel 5e-3]

Per layer: relative L2 error of the residual stream over all tokens (and the worst per-token value), the fraction of tokens whose routed expert set differs,
and (ratio-4 layers) the fraction of tokens whose indexer top-k SET differs. Logits: relative L2, argmax agreement, max abs gap. Exit 1 when a layer's relative L2
exceeds --max-rel or any NaN / Inf shows. Reads only the dump files (numpy, no code from the dump).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("other")
    ap.add_argument("--logits", nargs=2, metavar=("REF", "OTHER"))
    ap.add_argument("--vocab", type=int)
    ap.add_argument("--max-rel", type=float, default=5e-3)
    a = ap.parse_args()
    ref, oth = Path(a.ref), Path(a.other)
    mr, mo = json.loads((ref / "manifest.json").read_text()), json.loads((oth / "manifest.json").read_text())
    if mr["tokens"] != mo["tokens"] or mr["n_embd"] != mo["n_embd"]:
        print("manifests differ (tokens / dims)")
        return 2
    bad = False
    print(f"act_sim ref={mr.get('act_sim')} other={mo.get('act_sim')}")
    print(f"{'layer':>5} {'rel L2':>10} {'worst tok':>10} {'expert-set diff':>16} {'topk-set diff':>14}")
    for lr, lo in zip(mr["layers"], mo["layers"]):
        x = np.fromfile(ref / lr["residual"], dtype=np.float32).reshape(mr["n_tokens"], -1)
        y = np.fromfile(oth / lo["residual"], dtype=np.float32).reshape(mo["n_tokens"], -1)
        finite = np.isfinite(x).all() and np.isfinite(y).all()
        rel = float(np.linalg.norm(y - x) / max(np.linalg.norm(x), 1e-30))
        worst = float(np.max(np.linalg.norm(y - x, axis=1) / np.maximum(np.linalg.norm(x, axis=1), 1e-30)))
        ex = np.fromfile(ref / lr["experts"], dtype=np.int32).reshape(mr["n_tokens"], -1)
        ey = np.fromfile(oth / lo["experts"], dtype=np.int32).reshape(mo["n_tokens"], -1)
        ed = float(np.mean([set(r) != set(s) for r, s in zip(ex, ey)]))
        td = "-"
        if "topk" in lr and "topk" in lo:
            tx = np.fromfile(ref / lr["topk"], dtype=np.int32).reshape(mr["n_tokens"], -1)
            ty = np.fromfile(oth / lo["topk"], dtype=np.int32).reshape(mo["n_tokens"], -1)
            td = f"{float(np.mean([set(r) != set(s) for r, s in zip(tx, ty)])):.4f}"
        flag = "" if (finite and rel <= a.max_rel) else "  <-- FAIL"
        bad |= not (finite and rel <= a.max_rel)
        print(f"{lr['index']:>5} {rel:>10.3e} {worst:>10.3e} {ed:>16.4f} {td:>14}{flag}")
    if a.logits and a.vocab:
        x = np.fromfile(a.logits[0], dtype=np.float32).reshape(-1, a.vocab)
        y = np.fromfile(a.logits[1], dtype=np.float32).reshape(-1, a.vocab)
        rel = float(np.linalg.norm(y - x) / np.linalg.norm(x))
        agree = float(np.mean(x.argmax(1) == y.argmax(1)))
        print(f"logits: rel L2 {rel:.3e}, argmax agreement {agree:.4f} over {x.shape[0]} positions, max abs gap {float(np.max(np.abs(y - x))):.3e}")
        bad |= not np.isfinite(rel) or rel > a.max_rel
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
