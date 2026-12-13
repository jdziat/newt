#!/usr/bin/env python3
"""Rewrite chosen Q8_0 tensors of a DeepSeek-V4 GGUF in a 4-bit type (Task 18C phase 1); every other tensor and every key is copied byte for byte.

    python gguf_requant.py SRC.gguf DST.gguf --lib libggml-base.so \
        --rule 'attn_(q_a|q_b|kv|o_a|o_b)\\.weight$=Q4_K' --rule 'ffn_(gate|up|down)_shexp\\.weight$=Q4_0' [--layers 0-5] [--dry-run]

* `--rule REGEX=TYPE` (repeatable, first match wins) is matched with re.search against the tensor name; only tensors that are Q8_0 in the source are rewritten (a rule that
  hits a tensor of another type is an error, so a typo cannot silently skip or double-quantize anything).
* The new weights are the ggml quantization (ggml_quantize_chunk, the codec the server's own tools use) of the DEQUANTIZED Q8_0 values: the Q8_0 error against the
  FP8 checkpoint is about 0.3 percent, a 4-bit format adds about 7-9 percent on top (tests/deepseek4/quant_study_weights.py), so the Q8_0 file stands in for the checkpoint.
* The row length of a tensor must be a multiple of the target type's block (256 for the K types and IQ4_XS, 32 for Q4_0 / IQ4_NL); a rule that cannot be applied is an
  error. Note the tensor-parallel slicing (src/llama-tp-shard.cpp tp_check_alignment) cuts ne0 of the row-split tensors at the cluster's shares: the server checks
  the alignment at load and names the tensor.
* The output is written next to nothing else: DST must not exist. The tool needs RAM for the rewritten tensors only (the source is memory-mapped).
* `--dry-run` prints the byte plan (per rule: tensors, source bytes, new bytes) and writes nothing.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--lib", required=True, help="libggml-base.so of a build of this repo (exports ggml_quantize_chunk / ggml_get_type_traits)")
    ap.add_argument("--rule", action="append", default=[], metavar="REGEX=TYPE")
    ap.add_argument("--dry-run", action="store_true")
    here = Path(__file__).resolve()
    ap.add_argument("--gguf-py", default=str(here.parents[2] / "gguf-py") if len(here.parents) > 2 else "gguf-py")
    a = ap.parse_args()
    sys.path.insert(0, a.gguf_py)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import gguf
    from gguf import GGUFValueType
    from quant_codec import TYPES, Codec

    rules = []
    for r in a.rule:
        rx, _, ty = r.rpartition("=")
        if ty not in TYPES or ty in ("F32", "F16"):
            print(f"gguf_requant: --rule {r!r}: unknown or unsupported target type {ty!r}", file=sys.stderr)
            return 2
        rules.append((re.compile(rx), ty))
    if not rules:
        print("gguf_requant: no --rule given", file=sys.stderr)
        return 2
    if a.dst.exists() and not a.dry_run:
        print(f"gguf_requant: {a.dst} exists, refusing to overwrite", file=sys.stderr)
        return 2

    codec = Codec(a.lib)
    rd = gguf.GGUFReader(str(a.src))
    plan = {}
    stats: dict[str, list[int]] = {}
    for t in rd.tensors:
        for rx, ty in rules:
            if rx.search(t.name):
                if t.tensor_type.name != "Q8_0":
                    print(f"gguf_requant: rule {rx.pattern!r} hits {t.name} which is {t.tensor_type.name}, not Q8_0", file=sys.stderr)
                    return 2
                cols = int(t.shape[0])
                if cols % codec.traits(ty).blck_size:
                    print(f"gguf_requant: {t.name}: row length {cols} is not a multiple of the {ty} block {codec.traits(ty).blck_size}", file=sys.stderr)
                    return 2
                plan[t.name] = ty
                s = stats.setdefault(f"{rx.pattern} -> {ty}", [0, 0, 0])
                s[0] += 1
                s[1] += int(t.n_bytes)
                s[2] += int(t.n_elements) // codec.traits(ty).blck_size * codec.traits(ty).type_size
                break
    tot_old = sum(s[1] for s in stats.values())
    tot_new = sum(s[2] for s in stats.values())
    for k, (n, old, new) in stats.items():
        print(f"{k}: {n} tensors, {old / 2**30:.3f} GiB -> {new / 2**30:.3f} GiB")
    print(f"total: {len(plan)} tensors, {tot_old / 2**30:.3f} GiB -> {tot_new / 2**30:.3f} GiB (saves {(tot_old - tot_new) / 2**30:.3f} GiB = {(tot_old - tot_new) / 1e9:.3f} GB)")
    if a.dry_run:
        return 0

    arch = rd.fields["general.architecture"].contents()
    w = gguf.GGUFWriter(str(a.dst), arch)
    for key, f in rd.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        if f.types[0] == GGUFValueType.ARRAY:
            w.add_key_value(key, f.contents(), GGUFValueType.ARRAY, f.types[-1])
        else:
            w.add_key_value(key, f.contents(), f.types[0])
    for t in rd.tensors:
        ty = plan.get(t.name)
        if ty is None:
            w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
            continue
        cols = int(t.shape[0])
        raw = np.asarray(t.data).reshape(-1, codec.row_bytes("Q8_0", cols))
        q = codec.quantize(codec.dequantize(raw, "Q8_0", cols), ty)
        w.add_tensor(t.name, q, raw_dtype=gguf.GGMLQuantizationType(TYPES[ty]))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    print(f"gguf_requant: wrote {a.dst}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
