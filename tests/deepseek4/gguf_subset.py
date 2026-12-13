#!/usr/bin/env python3
"""Cut a layer subset out of an already converted DeepSeek-V4 GGUF without loading it into RAM.

    python -I tests/deepseek4/gguf_subset.py FULL.gguf OUT.gguf --layers 0-5

`--f16-tensors REGEX` additionally stores the F32 tensors whose name matches REGEX (re.search) as F16 (Task 15: the replicated compressor / indexer / router
matrices are read in full by every rank at every token, F32 doubles those bytes; the checkpoint stores them in bf16, so the F16 values are exactly the checkpoint's except
for the ~0.01 percent of elements below 6e-5 in magnitude, which lose bits of an already negligible absolute value; `--layers` may then be omitted: all layers are kept).

The source is memory-mapped (gguf-py GGUFReader) and the kept tensors are written straight from the map, so a 156 GB source needs page cache, not
RSS. The result is what `convert_hf_to_gguf.py --layers` writes from the checkpoint (the test compares tensor bytes and every key on the tiny
model): blocks are renumbered 0..k-1, the stage blocks (blk.<n_main>+k) follow at blk.<k>+k, top-level tensors (embedding, head, norm, hc_head) and the
tokenizer are kept, and the per-layer metadata follows the kept layers: compress_ratios, n_hash_layers (hash layers are the original layers below
the source's n_hash_layers, a prefix), original_layer_ids (composed with the source's own ids when the source is a subset), dspark target ids.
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

P = "deepseek4."


def parse_layers(spec: str, n_layers: int) -> list[int]:
    """same grammar and errors as DeepseekV4Model.parse_layers"""
    if not spec or not spec.strip():
        raise ValueError("deepseek4: --layers is empty")
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if m := re.fullmatch(r"(\d+)-(\d+)", part):
            lo, hi = int(m[1]), int(m[2])
            if hi < lo:
                raise ValueError(f"deepseek4: --layers: invalid range {part!r}")
            out.extend(range(lo, hi + 1))
        elif re.fullmatch(r"\d+", part):
            out.append(int(part))
        else:
            raise ValueError(f"deepseek4: --layers: invalid item {part!r} in {spec!r}")
    if any(b <= a for a, b in zip(out, out[1:])):
        raise ValueError(f"deepseek4: --layers {spec!r} must list layers in strictly ascending order without repeats")
    if out[-1] >= n_layers:
        raise ValueError(f"deepseek4: --layers {spec!r}: layer {out[-1]} is out of range (the model has {n_layers} layers)")
    return out


def make_subset(src: Path, dst: Path, spec: str | None, f16_re: str | None = None) -> None:
    rd = gguf.GGUFReader(str(src))
    val = lambda k: rd.fields[k].contents()
    arch = val("general.architecture")
    if arch != "deepseek4":
        raise ValueError(f"gguf_subset: {src} is architecture {arch!r}, not deepseek4")
    n_main = int(val(P + "block_count"))
    # None = no --layers given (every layer); an empty / blank spec is an error (parse_layers refuses it), never "all layers"
    sel = parse_layers(spec, n_main) if spec is not None else list(range(n_main))
    remap = {o: i for i, o in enumerate(sel)}

    ratios = [int(r) for r in val(P + "compress_ratios")]
    src_ids = [int(i) for i in val(P + "original_layer_ids")] if P + "original_layer_ids" in rd.fields else list(range(n_main))
    n_hash_src = int(val(P + "n_hash_layers"))
    over: dict[str, tuple] = {
        P + "block_count": (len(sel), GGUFValueType.UINT32, None),
        P + "compress_ratios": ([ratios[o] for o in sel] + ratios[n_main:], GGUFValueType.ARRAY, GGUFValueType.INT32),
        P + "n_hash_layers": (sum(1 for o in sel if o < n_hash_src), GGUFValueType.UINT32, None),
        P + "original_layer_ids": ([src_ids[o] for o in sel], GGUFValueType.ARRAY, GGUFValueType.UINT32),
    }
    tkey = P + "dspark.target_layer_ids"
    targets = [remap[i] for i in (int(x) for x in val(tkey)) if i in remap] if tkey in rd.fields else []
    has_stages = any(t.name == f"blk.{n_main}.attn_norm.weight" for t in rd.tensors)
    if has_stages and tkey in rd.fields and any(int(x) not in remap for x in val(tkey)):
        gone = [int(x) for x in val(tkey) if int(x) not in remap]
        raise ValueError(f"gguf_subset: the DSpark target layer {gone[0]} is not kept; the stage blocks' main_proj reads the hidden states of all of "
                         f"{[int(x) for x in val(tkey)]} (same rule as convert --layers --include-mtp)")
    skip = {tkey} if tkey in rd.fields else set()
    if targets:
        over[tkey] = (targets, GGUFValueType.ARRAY, rd.fields[tkey].types[-1])
        skip.discard(tkey)

    w = gguf.GGUFWriter(str(dst), arch)
    for key, f in rd.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture" or key in skip:
            continue
        if key in over:
            v, t, sub = over[key]
            w.add_key_value(key, v, t, sub)
        elif f.types[0] == GGUFValueType.ARRAY:
            w.add_key_value(key, f.contents(), GGUFValueType.ARRAY, f.types[-1])
        else:
            w.add_key_value(key, f.contents(), f.types[0])
    for key, (v, t, sub) in over.items():
        if key not in rd.fields:
            w.add_key_value(key, v, t, sub)

    kept = 0
    n_f16 = 0
    for t in rd.tensors:
        if m := re.fullmatch(r"blk\.(\d+)\.(.+)", t.name):
            b = int(m[1])
            if b < n_main:
                if b not in remap:
                    continue
                name = f"blk.{remap[b]}.{m[2]}"
            else:
                name = f"blk.{len(sel) + b - n_main}.{m[2]}"     # stage blocks follow the kept layers
        else:
            name = t.name
        if f16_re and t.tensor_type == gguf.GGMLQuantizationType.F32 and re.search(f16_re, t.name):
            w.add_tensor(name, np.asarray(t.data, dtype=np.float32).astype(np.float16))
            n_f16 += 1
        else:
            w.add_tensor(name, t.data, raw_dtype=t.tensor_type)
        kept += 1
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    print(f"gguf_subset: kept layers {sel} ({kept} of {len(rd.tensors)} tensors, {n_f16} stored as F16) -> {dst}", file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--layers", default=None, help="original layer ids, e.g. 0-5 or 0-3,21 (strictly ascending); default: all layers")
    ap.add_argument("--f16-tensors", default=None, metavar="REGEX", help="store the F32 tensors whose name matches REGEX (re.search) as F16")
    a = ap.parse_args()
    if a.dst.exists():
        print(f"gguf_subset: {a.dst} exists, refusing to overwrite", file=sys.stderr)
        return 2
    try:
        make_subset(a.src, a.dst, a.layers, a.f16_tensors)
    except ValueError as e:
        print(e, file=sys.stderr)
        a.dst.unlink(missing_ok=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
