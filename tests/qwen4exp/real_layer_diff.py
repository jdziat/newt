#!/usr/bin/env python3
"""Per-layer comparison of qwen4exp implementations against the transformers float32 reference on the real weights.

  real_layer_diff.py HF_DIR IMPL_DIR [IMPL_DIR ...] --layers 0-3 --n-tokens 512 [--sub] [--label A,B,...] [--json-out F]

HF_DIR   hf_layers.py output (l<L>.f32 = wide residual after layer L, float32 [T, hc*d]; l<L>.<sub>.f32 sub-op tensors)
IMPL_DIR q4x-dump-run output of llama or upstream llama.cpp (same file names; `inj_*` there are hc_inject logits, scaled by 1/hc in upstream)

Per layer and implementation, over the first --n-tokens positions: rel L2 = ||x - ref|| / ||ref||, cosine, and p99 of the per-token rel L2.
With --sub the sub-op tensors are compared too (x_attn, y_attn, x_ffn, y_ffn, inject weights 2 * sigmoid(logit / hc)).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HC = 4
D = 2560   # Qwen3.8-Flash-Next; --d 2048 for Qwen4-35B-A3B (W5)


def load(path: Path, n_tokens: int, width: int) -> np.ndarray | None:
    if not path.exists():
        return None
    a = np.fromfile(path, dtype=np.float32)
    if a.size % width:
        return None   # a tensor of another shape under that name (e.g. a dump hook that fires more than once per layer): not comparable
    a = a.reshape(-1, width)
    return a[:n_tokens].astype(np.float64)


def metrics(x: np.ndarray, ref: np.ndarray) -> dict:
    d = x - ref
    rel = float(np.linalg.norm(d) / np.linalg.norm(ref))
    cos = float((x * ref).sum() / (np.linalg.norm(x) * np.linalg.norm(ref)))
    per_tok = np.linalg.norm(d, axis=1) / np.maximum(np.linalg.norm(ref, axis=1), 1e-30)
    return {"rel_l2": rel, "cos": cos, "p50_tok": float(np.percentile(per_tok, 50)), "p99_tok": float(np.percentile(per_tok, 99)), "max_tok": float(per_tok.max()),
            "max_abs": float(np.abs(d).max()), "ref_max_abs": float(np.abs(ref).max())}


def inj_weights(raw: np.ndarray, scaled_by_hc: bool) -> np.ndarray:
    z = raw if scaled_by_hc else raw / HC
    return 2.0 / (1.0 + np.exp(-z))


def parse_layers(s: str) -> list[int]:
    out: list[int] = []
    for p in s.split(","):
        if "-" in p:
            a, b = p.split("-")
            out += list(range(int(a), int(b) + 1))
        elif p:
            out.append(int(p))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("hf", type=Path)
    ap.add_argument("impl", type=Path, nargs="+")
    ap.add_argument("--layers", required=True)
    ap.add_argument("--n-tokens", type=int, required=True)
    ap.add_argument("--sub", action="store_true")
    ap.add_argument("--label", default="")
    ap.add_argument("--upstream", default="", help="comma list of the impl indexes (0-based) whose hc_inject is stored scaled by 1/hc")
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--d", type=int, default=2560, help="hidden size (Qwen4-35B-A3B: 2048)")
    a = ap.parse_args()
    global D
    D = a.d
    labels = a.label.split(",") if a.label else [str(p) for p in a.impl]
    up = {int(i) for i in a.upstream.split(",") if i != ""}
    rows = []
    n = a.n_tokens
    print(f"{'layer':>5} {'what':<10} " + " ".join(f"{lb:>26}" for lb in labels))
    for L in parse_layers(a.layers):
        items = [("resid", f"l{L}.f32", HC * D)]
        if a.sub:
            items = [("x_attn", f"l{L}.x_attn.f32", D), ("y_attn", f"l{L}.y_attn.f32", D), ("inj_attn", None, HC), ("x_ffn", f"l{L}.x_ffn.f32", D),
                     ("y_ffn", f"l{L}.y_ffn.f32", D), ("inj_ffn", None, HC)] + items
        for what, fn, w in items:
            if what.startswith("inj_"):
                ref = load(a.hf / f"l{L}.{what}.f32", n, HC)  # HF: already 2*sigmoid(logit/hc)
            else:
                ref = load(a.hf / fn, n, w)
            if ref is None:
                continue
            cells = []
            for k, d in enumerate(a.impl):
                if what.startswith("inj_"):
                    raw = load(d / f"l{L}.{what}.f32", n, HC)
                    x = None if raw is None else inj_weights(raw, k in up)
                else:
                    x = load(d / fn, n, w)
                if x is None or x.shape != ref.shape:
                    cells.append(f"{'n/a':>26}")
                    rows.append({"layer": L, "what": what, "impl": labels[k], "missing": True})
                    continue
                m = metrics(x, ref)
                rows.append({"layer": L, "what": what, "impl": labels[k], **m})
                cells.append(f"{m['rel_l2']:9.3e} m{m['p50_tok']:.0e} p{m['p99_tok']:.1e}")
            print(f"{L:>5} {what:<10} " + " ".join(f"{c:>26}" for c in cells))
    if a.json_out:
        a.json_out.write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
