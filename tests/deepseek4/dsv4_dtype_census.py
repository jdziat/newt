#!/usr/bin/env python3
"""Byte census of a DeepSeek-V4 GGUF by tensor class and quant type (header only: GGUFReader maps the file, no tensor data is read).

    python -I tests/deepseek4/dsv4_dtype_census.py MODEL.gguf [--json out.json] [--names]

`--gguf-py DIR` overrides the gguf package location (default: <repo>/gguf-py, then the installed gguf).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

# (class, regex on the tensor name without the blk.N. prefix); first match wins
CLASSES = [
    ("attn.wq_a", r"^attn_q_a\.weight"),
    ("attn.wq_b", r"^attn_q_b\.weight"),
    ("attn.wkv", r"^attn_kv\.weight"),
    ("attn.wo_a", r"^attn_o_a\.weight"),
    ("attn.wo_b", r"^attn_o_b\.weight"),
    ("indexer.wq_b", r"^indexer\.wq_b\.weight"),
    ("shared_expert", r"_shexp\."),
    ("routed_experts", r"_exps\."),
    ("embedding", r"token_embd"),
    ("head", r"^output\.weight"),
    ("compressor/indexer small", r"^(compressor|indexer)\."),
    ("router", r"ffn_gate_inp|exp_probs|tid2eid"),
    ("mhc", r"hc_"),
    ("norm/other", r".*"),
]


N_MAIN = 43  # blk.N with N >= N_MAIN are the DSpark stage (draft) blocks


def classify(name: str) -> str:
    m = re.match(r"^blk\.(\d+)\.", name)
    stage = bool(m) and int(m[1]) >= N_MAIN
    base = re.sub(r"^blk\.\d+\.", "", name)
    return ("[stage] " if stage else "") + _classify(base)


def _classify(base: str) -> str:
    for cls, rx in CLASSES:
        if re.search(rx, base):
            return cls
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--json")
    ap.add_argument("--names", action="store_true", help="print one example name per (class, type)")
    ap.add_argument("--gguf-py")
    a = ap.parse_args()
    if a.gguf_py:
        sys.path.insert(0, a.gguf_py)
    elif (Path(__file__).resolve().parents[2] / "gguf-py").is_dir():
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
    import gguf

    rd = gguf.GGUFReader(a.model)
    agg: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0, 0])
    ex: dict[tuple[str, str], str] = {}
    for t in rd.tensors:
        k = (classify(t.name), t.tensor_type.name)
        agg[k][0] += 1
        agg[k][1] += int(t.n_elements)
        agg[k][2] += int(t.n_bytes)
        ex.setdefault(k, t.name)
    tot = sum(v[2] for v in agg.values())
    rows = []
    print(f"{'class':22s} {'type':8s} {'n':>5s} {'elements':>16s} {'bytes':>16s} {'GiB':>8s}")
    for (c, ty), (n, el, by) in sorted(agg.items()):
        print(f"{c:22s} {ty:8s} {n:5d} {el:16d} {by:16d} {by / 2**30:8.3f}" + (f"  {ex[(c, ty)]}" if a.names else ""))
        rows.append(dict(cls=c, type=ty, n=n, elements=el, bytes=by, example=ex[(c, ty)]))
    print(f"total {tot} B = {tot / 2**30:.2f} GiB, {len(rd.tensors)} tensors")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
