#!/usr/bin/env python3
"""Compare two dsv4-tp-logits dumps stream by stream (Task 13 bounded TP-vs-single criterion on real weights).

  compare_logits.py STREAMS.txt REF.f32 TEST.f32 --vocab V [--json OUT]

Per stream (all rows of the stream): gap = max |ref - test| / max |ref| over the stream. Verdict PASS when
  every stream gap < 0.1, at least 80 percent of the streams < 1e-3, the argmax flip rate over all rows <= 2 percent, and each flipped row's
  reference top1 - top2 margin < 2 x the stream's absolute max gap (a flip is only allowed where the two candidates were nearly tied).
Exit 0 PASS, 1 FAIL, 3 bad input. The functions are importable (tests/deepseek4/test_compare_logits.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

GAP_ALL = 0.1
GAP_TIGHT = 1e-3
TIGHT_FRACTION = 0.8
FLIP_RATE = 0.02
MARGIN_FACTOR = 2.0


def compare(rows_per_stream, ref, test):
    """ref/test: float32 arrays [rows, V] (memmaps are fine). Returns the verdict dict."""
    streams, flips, n_rows, r0 = [], [], 0, 0
    for si, n in enumerate(rows_per_stream):
        a, b = np.asarray(ref[r0:r0 + n], dtype=np.float32), np.asarray(test[r0:r0 + n], dtype=np.float32)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            streams.append({"stream": si, "rows": n, "gap": float("inf"), "abs_gap": float("inf"), "nonfinite": True})
            r0 += n
            n_rows += n
            continue
        abs_gap = float(np.abs(a - b).max())
        gap = abs_gap / float(np.abs(a).max())
        am_a, am_b = a.argmax(1), b.argmax(1)
        part = np.partition(a, -2, axis=1)[:, -2:]
        margin = part[:, 1] - part[:, 0]
        for r in np.nonzero(am_a != am_b)[0]:
            flips.append({"stream": si, "row": int(r), "margin": float(margin[r]), "ok": bool(margin[r] < MARGIN_FACTOR * abs_gap)})
        streams.append({"stream": si, "rows": n, "gap": gap, "abs_gap": abs_gap})
        r0 += n
        n_rows += n
    gaps = np.array([s["gap"] for s in streams])
    out = {
        "n_streams": len(streams), "n_rows": n_rows, "max_gap": float(gaps.max()), "median_gap": float(np.median(gaps)),
        "frac_tight": float((gaps < GAP_TIGHT).mean()), "n_flips": len(flips), "flip_rate": len(flips) / max(n_rows, 1),
        "bad_flips": [f for f in flips if not f["ok"]], "streams": streams,
    }
    out["pass"] = bool(gaps.max() < GAP_ALL and out["frac_tight"] >= TIGHT_FRACTION and out["flip_rate"] <= FLIP_RATE and not out["bad_flips"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("streams", type=Path)
    ap.add_argument("ref", type=Path)
    ap.add_argument("test", type=Path)
    ap.add_argument("--vocab", type=int, required=True)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    rows = [len(l.split()) for l in a.streams.read_text().splitlines() if l.strip()]
    total = sum(rows)
    for p in (a.ref, a.test):
        if p.stat().st_size != total * a.vocab * 4:
            print(f"{p}: {p.stat().st_size} bytes, expected {total * a.vocab * 4} ({total} rows x {a.vocab})", file=sys.stderr)
            return 3
    ref = np.memmap(a.ref, dtype=np.float32, mode="r", shape=(total, a.vocab))
    test = np.memmap(a.test, dtype=np.float32, mode="r", shape=(total, a.vocab))
    r = compare(rows, ref, test)
    print(f"streams {r['n_streams']} rows {r['n_rows']}: max gap {r['max_gap']:.3e}, median {r['median_gap']:.3e}, streams < 1e-3: {r['frac_tight']:.3f}, "
          f"argmax flips {r['n_flips']} ({r['flip_rate']:.4f}), flips beyond the margin bound {len(r['bad_flips'])}  =>  {'PASS' if r['pass'] else 'FAIL'}")
    for f in r["bad_flips"][:10]:
        print("  bad flip", f)
    if a.json:
        a.json.write_text(json.dumps(r, indent=1))
    return 0 if r["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
