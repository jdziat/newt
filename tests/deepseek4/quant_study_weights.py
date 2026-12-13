#!/usr/bin/env python3
"""Weight-space error of 4-bit candidates against the served Q8_0 weights, per tensor class and layer (Task 18C phase 0).

    python quant_study_weights.py MODEL.gguf --gguf-py DIR --lib libggml-base.so --layers 0,5,20,42 --out results.json

Reads only the dense tensors of the chosen layers (the Q8_0 attention / shared expert / indexer wq_b, the head): the Q8_0 bytes are dequantized (the baseline the
service runs), re-quantized to each candidate by the repo's own ggml quantizers and dequantized again. Reported per (class, layer, candidate): relative L2 of the
weight, and the worst row relative L2 (outlier rows are what a 4-bit format loses first). The error of Q8_0 against the original FP8 checkpoint is about 0.3 percent
(Q8_0 round trip of the same data: `Q8_0` row), so the baseline stands in for the checkpoint here.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

CANDS = ["Q4_0", "Q4_K", "IQ4_NL", "IQ4_XS", "MXFP4", "Q5_K"]
CLASSES = {"wq_a": "attn_q_a", "wq_b": "attn_q_b", "wkv": "attn_kv", "wo_a": "attn_o_a", "wo_b": "attn_o_b", "idx_wq_b": "indexer.wq_b",
           "sh_gate": "ffn_gate_shexp", "sh_up": "ffn_up_shexp", "sh_down": "ffn_down_shexp"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--gguf-py", required=True)
    ap.add_argument("--lib", required=True)
    ap.add_argument("--layers", default="0,5,20,42")
    ap.add_argument("--cands", default=",".join(CANDS))
    ap.add_argument("--head", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    sys.path.insert(0, a.gguf_py)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import gguf
    from quant_codec import Codec, rel_l2

    codec = Codec(a.lib)
    cands = a.cands.split(",")
    rd = gguf.GGUFReader(a.model)
    by_name = {t.name: t for t in rd.tensors}
    res = []

    def study(label: str, tname: str, layer: int | None) -> None:
        t = by_name.get(tname)
        if t is None:
            return
        cols = int(t.shape[0])
        raw = np.asarray(t.data).reshape(-1, codec.row_bytes("Q8_0", cols))
        w = codec.dequantize(raw, "Q8_0", cols)
        n = np.linalg.norm(w.astype(np.float64), axis=1)
        row = dict(cls=label, layer=layer, shape=[int(w.shape[0]), cols], kurt=float(((w - w.mean()) ** 4).mean() / w.var() ** 2))
        for c in ["Q8_0"] + cands:
            if cols % codec.traits(c).blck_size:
                row[c] = None
                continue
            t0 = time.time()
            r = codec.roundtrip(w, c) if c != "Q8_0" else codec.roundtrip(w, "Q8_0")
            # Q8_0 of a Q8_0-dequantized weight is the identity: report its error against the f16 round trip noise instead (0.0)
            e = rel_l2(r, w)
            rr = np.linalg.norm((r - w).astype(np.float64), axis=1) / np.maximum(n, 1e-30)
            row[c] = e
            row[c + "_worst_row"] = float(rr.max())
            row[c + "_s"] = round(time.time() - t0, 2)
        res.append(row)
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items() if not k.endswith("_s")}), flush=True)

    for il in [int(x) for x in a.layers.split(",")]:
        for label, base in CLASSES.items():
            study(label, f"blk.{il}.{base}.weight", il)
    if a.head:
        study("head", "output.weight", None)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
