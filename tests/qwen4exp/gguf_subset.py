#!/usr/bin/env python3
"""Cut a leading-layer subset (and optionally a dequantized copy) out of an already converted Qwen3.8-Flash-Next (qwen4exp) GGUF.

    python -I tests/qwen4exp/gguf_subset.py FULL.gguf OUT.gguf --layers 0-3 [--dequant-f32 REGEX] [--no-table]

The source is memory-mapped (gguf-py GGUFReader) and the kept tensors are written straight from the map, so a 111 GB source needs page cache,
not RSS. Layers must be a prefix 0..K-1 (the residual of layer K-1 is what is compared; the PLE layer is layer 1, the QSA layers are every
4th): blocks keep their numbers, block_count and the per-layer arrays (compress_ratios) are cut to K, `ple.layers` keeps the entries below K.
Top-level tensors (embedding, output head, final hc mixer, the n-gram table) and the tokenizer are kept.

--dequant-f32 REGEX stores every kept tensor whose name matches REGEX (re.search) as F32 after dequantizing it with gguf-py (Q4_K, Q5_1,
Q8_0, IQ4_NL, BF16 ...): the weights are then exactly the published quantized values, and a run of this file isolates the activation /
arithmetic differences of an implementation from the weight quantization. --no-table drops per_layer_token_embd (a model without the
PLE layer, or K = 1). --scale TENSOR=FACTOR multiplies one F32 tensor (a mutation: the layer comparison must show it).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))

import gguf  # noqa: E402
from gguf import GGUFValueType  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

P = "qwen4exp."

# unsloth fuses some weights that our converter keeps apart (concatenated along the output rows, in the order of the name): fused -> ((part, rows), ...).
# Block-quantized rows are independent, so the raw bytes split exactly. The row counts are those of Qwen4-35B-A3B and are asserted against the file.
UNFUSE = {
    "attn_qkv_gate": (("attn_qkv", 8192), ("attn_gate", 4096)),
    "ssm_beta_alpha": (("ssm_beta", 32), ("ssm_alpha", 32)),
    "hc_attn_down_inject": (("hc_attn_down", 256), ("hc_attn_inject", 4)),
    "hc_ffn_down_inject": (("hc_ffn_down", 256), ("hc_ffn_inject", 4)),
}


def make_subset(src: Path, dst: Path, n_keep: int, f32_re: str | None, no_table: bool, scale: dict[str, float] | None = None,
                tokenizer_pre: str | None = None, unfuse: bool = False, fuse: bool = False) -> None:
    rd = gguf.GGUFReader(str(src))
    # a split source (name-0000N-of-0000M.gguf, as unsloth ships the big quants): the other shards hold more tensors (the n-gram table)
    tensors = list(rd.tensors)
    if m_split := re.fullmatch(r"(.*-)(\d{5})(-of-)(\d{5})(\.gguf)", src.name):
        for i in range(1, int(m_split[4]) + 1):
            if i == int(m_split[2]):
                continue
            other = src.with_name(f"{m_split[1]}{i:05d}{m_split[3]}{m_split[4]}{m_split[5]}")
            tensors += list(gguf.GGUFReader(str(other)).tensors)
    val = lambda k: rd.fields[k].contents()
    arch = val("general.architecture")
    if arch != "qwen4exp":
        raise ValueError(f"gguf_subset: {src} is architecture {arch!r}, not qwen4exp")
    n_layer = int(val(P + "block_count"))
    if not 1 <= n_keep <= n_layer:
        raise ValueError(f"gguf_subset: --layers must keep 1..{n_layer} leading layers")
    ratios = [int(r) for r in val(P + "attention.compress_ratios")]
    ple_layers = [int(i) for i in val(P + "ple.layers")] if P + "ple.layers" in rd.fields else []
    over: dict[str, tuple] = {
        P + "block_count": (n_keep, GGUFValueType.UINT32, None),
        P + "attention.compress_ratios": (ratios[:n_keep], GGUFValueType.ARRAY, GGUFValueType.INT32),
    }
    # cutting the NextN block(s) off the end (a combined trunk + head file, as unsloth ships): the file is then a plain trunk
    n_nextn = int(val(P + "nextn_predict_layers")) if P + "nextn_predict_layers" in rd.fields else 0
    if n_nextn and n_keep <= n_layer - n_nextn:
        over[P + "nextn_predict_layers"] = (0, GGUFValueType.UINT32, None)
    if tokenizer_pre:
        over["tokenizer.ggml.pre"] = (tokenizer_pre, GGUFValueType.STRING, None)
    kept_ple = [i for i in ple_layers if i < n_keep]
    skip = set()
    if P + "ple.layers" in rd.fields:
        if kept_ple:
            over[P + "ple.layers"] = (kept_ple, GGUFValueType.ARRAY, GGUFValueType.INT32)
        else:
            skip.add(P + "ple.layers")

    w = gguf.GGUFWriter(str(dst), arch)
    for key, f in rd.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture" or key in skip or key.startswith("split."):
            continue
        if key in over:
            v, t, sub = over[key]
            w.add_key_value(key, v, t, sub)
        elif f.types[0] == GGUFValueType.ARRAY:
            w.add_key_value(key, f.contents(), GGUFValueType.ARRAY, f.types[-1])
        else:
            w.add_key_value(key, f.contents(), f.types[0])

    by_name = {t.name: t for t in tensors}
    fused_done: set[str] = set()
    kept = n_f32 = 0
    for t in tensors:
        if m := re.fullmatch(r"blk\.(\d+)\.(.+)", t.name):
            if int(m[1]) >= n_keep:
                continue
        if no_table and t.name == "per_layer_token_embd.weight":
            continue
        name = t.name
        if fuse:
            # the inverse of --unfuse (a test fixture in unsloth's layout): the rows of the parts, concatenated in the order of the fused name
            mp = re.fullmatch(r"(blk\.\d+\.)(\w+)\.weight", name)
            grp = next((f for f, parts in UNFUSE.items() if mp and any(mp[2] == pn for pn, _ in parts)
                        and all(mp[1] + pn + ".weight" in by_name for pn, _ in parts)), None)
            if grp:
                if mp[1] + grp not in fused_done:
                    fused_done.add(mp[1] + grp)
                    srcs = [by_name[mp[1] + pn + ".weight"] for pn, _ in UNFUSE[grp]]
                    w.add_tensor(mp[1] + grp + ".weight", np.concatenate([np.asarray(x.data) for x in srcs], axis=0), raw_dtype=t.tensor_type)
                    kept += 1
                continue
        if unfuse:
            mf = re.fullmatch(r"(blk\.\d+\.)(\w+)\.weight", name)
            if mf and mf[2] in UNFUSE:
                parts = UNFUSE[mf[2]]
                raw = np.asarray(t.data)
                if raw.shape[0] != sum(r for _, r in parts):
                    raise ValueError(f"gguf_subset: {name} has {raw.shape[0]} rows, expected {sum(r for _, r in parts)}")
                at = 0
                for pname, rows in parts:
                    w.add_tensor(mf[1] + pname + ".weight", raw[at:at + rows], raw_dtype=t.tensor_type)
                    at += rows
                kept += 1
                continue
            if name.endswith("ffn_gate_inp_shexp.weight") and len(t.shape) == 1:
                w.add_tensor(name, np.asarray(t.data).reshape(1, -1), raw_dtype=t.tensor_type)   # [2048] -> [2048, 1], as our converter writes it
                kept += 1
                continue
        if scale and name in scale:
            # a deliberate mutation (the RED half of the layer comparison): F32 tensors only
            if t.tensor_type != gguf.GGMLQuantizationType.F32:
                raise ValueError(f"gguf_subset: --scale {name}: only F32 tensors can be scaled (it is {t.tensor_type.name})")
            w.add_tensor(name, (np.asarray(t.data, dtype=np.float32) * np.float32(scale[name])).astype(np.float32))
            kept += 1
            continue
        if f32_re and re.search(f32_re, name) and t.tensor_type not in (gguf.GGMLQuantizationType.F32,):
            arr = dequantize(t.data, t.tensor_type).astype(np.float32)
            w.add_tensor(name, arr)
            n_f32 += 1
        else:
            w.add_tensor(name, t.data, raw_dtype=t.tensor_type)
        kept += 1
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    print(f"gguf_subset: kept layers 0..{n_keep - 1} ({kept} of {len(tensors)} tensors, {n_f32} dequantized to F32) -> {dst}", file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--layers", required=True, help="a leading range 0-K-1 (e.g. 0-3)")
    ap.add_argument("--dequant-f32", default=None, metavar="REGEX")
    ap.add_argument("--no-table", action="store_true")
    ap.add_argument("--unfuse", action="store_true", help="split unsloth's fused attn_qkv_gate / ssm_beta_alpha / hc_*_down_inject and reshape ffn_gate_inp_shexp to our layout")
    ap.add_argument("--fuse", action="store_true", help="the inverse of --unfuse: write unsloth's fused tensors (a test fixture)")
    ap.add_argument("--tokenizer-pre", default=None, metavar="NAME", help="rename tokenizer.ggml.pre (a file from another converter: unsloth writes qwen4, ours qwen35)")
    ap.add_argument("--scale", action="append", default=[], metavar="TENSOR=FACTOR", help="multiply an F32 tensor by FACTOR (a deliberate mutation)")
    a = ap.parse_args()
    m = re.fullmatch(r"0-(\d+)", a.layers)
    if not m:
        print("gguf_subset: --layers must be a leading range 0-N", file=sys.stderr)
        return 2
    if a.dst.exists():
        print(f"gguf_subset: {a.dst} exists, refusing to overwrite", file=sys.stderr)
        return 2
    try:
        scale = {k: float(v) for k, v in (x.split("=") for x in a.scale)}
        make_subset(a.src, a.dst, int(m[1]) + 1, a.dequant_f32, a.no_table, scale, a.tokenizer_pre, a.unfuse, a.fuse)
    except ValueError as e:
        print(e, file=sys.stderr)
        a.dst.unlink(missing_ok=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
