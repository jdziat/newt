#!/usr/bin/env python3
"""Rewrite a DeepSeek-V4-Flash GGUF in the antirez `ds4` layout (e.g. huihui-ai/Huihui-DeepSeek-V4-Flash-*-GGUF) into the layout llama loads.

    python -I tests/deepseek4/gguf_ds4_to_llama.py SRC.gguf DST.gguf [--chat-template-from LIVE.gguf] [--layers 0-5] [--keep-f16] [--dry-run]

What it does (all of it is a rename, a widening or a copy; nothing is requantized):

* metadata keys: the ds4 names are renamed to the names src/llama-model.cpp reads (deepseek4.hyper_connection.count -> deepseek4.hc_mult, ...).
  `swiglu_clamp_exp` (one value per layer) becomes the scalar `swiglu_limit` (all entries must be equal, else error). compress_ratios is copied
  (44 entries = 43 layers + the nextn entry; llama needs >= block_count and has no stage blocks to look at). Unknown extra keys are kept.
* `tokenizer.ggml.pre` joyai-llm -> deepseek-v3 (llama has no joyai-llm; the token / merge / type arrays are byte-identical to the live V4 GGUF's).
* tensor names: 17 renames (attn_output_a -> attn_o_a, attn_sinks -> attn_sink, attn_compressor_* -> compressor.*, indexer_compressor_* -> indexer.*,
  indexer.attn_q_b -> indexer.wq_b, indexer.proj -> indexer.weights_proj, output_hc_* -> hc_head_*, attn_kv_a_norm -> attn_kv_norm). Shapes are identical.
* tensor types: tensors the ds4 file stores as F16 but the live llama V4 file stores as F32 (hc_attn_fn, hc_ffn_fn, hc_head_fn, the compressor / indexer
  ape, indexer.weights_proj) are widened F16 -> F32: exact (every F16 is an F32). `--keep-f16` leaves them F16. Everything else (Q8_0, MXFP4 experts, I32, F32,
  and the F16 token_embd / indexer.wq_b / compressor kv+gate / router) is copied byte for byte.
* LOSSLESS: every output tensor decodes to exactly the source values. The only non-bit-identical bytes are the widened tensors (same values).
* `--chat-template-from GGUF` takes tokenizer.chat_template from another GGUF (default: keep the source's).
* the source is memory-mapped and streamed: page cache, not RSS. DST must not exist.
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
KEY_RENAMES = {
    "hyper_connection.count": "hc_mult",
    "hyper_connection.sinkhorn_iterations": "hc_sinkhorn_iters",
    "hyper_connection.epsilon": "hc_eps",
    "attention.sliding_window": "sliding_window",
    "attention.output_group_count": "o_groups",
    "attention.output_lora_rank": "o_lora_rank",
    "attention.q_lora_rank": "q_lora_rank",
    "hash_layer_count": "n_hash_layers",
    "expert_weights_scale": "route_scale",
    "attention.compress_rope_freq_base": "compress_rope_theta",
    "attention.indexer.head_count": "indexer.n_head",
    "attention.indexer.key_length": "indexer.head_dim",
    "attention.indexer.top_k": "indexer.top_k",
    "attention.compress_ratios": "compress_ratios",
}
REQUIRED_OUT = ["hc_mult", "hc_sinkhorn_iters", "hc_eps", "sliding_window", "o_groups", "o_lora_rank", "q_lora_rank", "n_hash_layers", "swiglu_limit",
                "route_scale", "compress_rope_theta", "indexer.n_head", "indexer.head_dim", "indexer.top_k", "compress_ratios"]
TENSOR_RENAMES = [
    (r"^(blk\.\d+)\.attn_compressor_ape\.", r"\1.compressor.ape."),
    (r"^(blk\.\d+)\.attn_compressor_gate\.", r"\1.compressor.wgate."),
    (r"^(blk\.\d+)\.attn_compressor_kv\.", r"\1.compressor.wkv."),
    (r"^(blk\.\d+)\.attn_compressor_norm\.", r"\1.compressor.norm."),
    (r"^(blk\.\d+)\.attn_kv_a_norm\.", r"\1.attn_kv_norm."),
    (r"^(blk\.\d+)\.attn_output_a\.", r"\1.attn_o_a."),
    (r"^(blk\.\d+)\.attn_output_b\.", r"\1.attn_o_b."),
    (r"^(blk\.\d+)\.attn_sinks\.", r"\1.attn_sink."),
    (r"^(blk\.\d+)\.indexer\.attn_q_b\.", r"\1.indexer.wq_b."),
    (r"^(blk\.\d+)\.indexer\.proj\.", r"\1.indexer.weights_proj."),
    (r"^(blk\.\d+)\.indexer_compressor_ape\.", r"\1.indexer.ape."),
    (r"^(blk\.\d+)\.indexer_compressor_gate\.", r"\1.indexer.wgate."),
    (r"^(blk\.\d+)\.indexer_compressor_kv\.", r"\1.indexer.wkv."),
    (r"^(blk\.\d+)\.indexer_compressor_norm\.", r"\1.indexer.norm."),
    (r"^output_hc_base\.", "hc_head_base."),
    (r"^output_hc_fn\.", "hc_head_fn."),
    (r"^output_hc_scale\.", "hc_head_scale."),
]
# names (after renaming) the live llama file stores as F32 although the ds4 file has F16
WIDEN_RE = re.compile(r"(^|\.)(hc_attn_fn|hc_ffn_fn|hc_head_fn|compressor\.ape|indexer\.ape|indexer\.weights_proj)\.weight$")


def rename_tensor(name: str) -> str:
    for rx, rep in TENSOR_RENAMES:
        new, n = re.subn(rx, rep, name)
        if n:
            return new
    return name


def _kv(rd, key):
    f = rd.fields[key]
    return f.contents(), f.types


def convert(src: Path, dst: Path, template_from: Path | None = None, keep_f16: bool = False, layers: str | None = None, dry_run: bool = False) -> dict:
    rd = gguf.GGUFReader(str(src))
    arch = rd.fields["general.architecture"].contents()
    if arch != "deepseek4":
        raise ValueError(f"gguf_ds4_to_llama: {src} is architecture {arch!r}, not deepseek4")
    if P + "hc_mult" in rd.fields:
        raise ValueError(f"gguf_ds4_to_llama: {src} already carries deepseek4.hc_mult: it is in the llama layout, nothing to convert")
    if P + "hyper_connection.count" not in rd.fields:
        raise ValueError(f"gguf_ds4_to_llama: {src} has neither deepseek4.hc_mult nor deepseek4.hyper_connection.count: not a ds4-layout V4 file")

    out: list[tuple[str, object, GGUFValueType, GGUFValueType | None]] = []
    consumed = set()
    for key, f in rd.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        short = key[len(P):] if key.startswith(P) else None
        if short in KEY_RENAMES:
            new = P + KEY_RENAMES[short]
            consumed.add(key)
            v, t = f.contents(), f.types
            if t[0] == GGUFValueType.ARRAY:
                out.append((new, v, GGUFValueType.ARRAY, t[-1]))
            else:
                out.append((new, v, t[0], None))
        elif short == "swiglu_clamp_exp":
            vals = [float(x) for x in f.contents()]
            if len(set(vals)) != 1:
                raise ValueError(f"gguf_ds4_to_llama: swiglu_clamp_exp is not uniform ({sorted(set(vals))}); llama has one scalar swiglu_limit")
            out.append((P + "swiglu_limit", vals[0], GGUFValueType.FLOAT32, None))
            consumed.add(key)
        elif key == "tokenizer.ggml.pre":
            v = f.contents()
            out.append((key, "deepseek-v3" if v == "joyai-llm" else v, GGUFValueType.STRING, None))
        elif key == "tokenizer.chat_template" and template_from is not None:
            continue
        else:
            t = f.types
            if t[0] == GGUFValueType.ARRAY:
                out.append((key, f.contents(), GGUFValueType.ARRAY, t[-1]))
            else:
                out.append((key, f.contents(), t[0], None))
    if template_from is not None:
        tv = gguf.GGUFReader(str(template_from)).fields["tokenizer.chat_template"].contents()
        out.append(("tokenizer.chat_template", tv, GGUFValueType.STRING, None))
    have = {k for k, *_ in out}
    missing = [P + r for r in REQUIRED_OUT if P + r not in have]
    if missing:
        raise ValueError(f"gguf_ds4_to_llama: source lacks the keys to build {missing}")

    n_layers = int(rd.fields[P + "block_count"].contents())
    sel = None
    if layers is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from gguf_subset import parse_layers
        sel = parse_layers(layers, n_layers)

    plan = []
    for t in rd.tensors:
        name = rename_tensor(t.name)
        if sel is not None and (m := re.fullmatch(r"blk\.(\d+)\.(.+)", name)):
            b = int(m[1])
            if b not in sel:
                continue
            name = f"blk.{sel.index(b)}.{m[2]}"
        widen = (not keep_f16) and t.tensor_type == gguf.GGMLQuantizationType.F16 and WIDEN_RE.search(name) is not None
        plan.append((t, name, widen))
    names = [n for _, n, _ in plan]
    if len(set(names)) != len(names):
        raise ValueError("gguf_ds4_to_llama: tensor rename produced duplicate names")

    if sel is not None:
        ratios = [int(r) for r in out_get(out, "compress_ratios")]
        n_hash = int(out_get(out, "n_hash_layers"))
        repl = {
            P + "block_count": len(sel),
            P + "compress_ratios": [ratios[o] for o in sel] + ratios[n_layers:],
            P + "n_hash_layers": sum(1 for o in sel if o < n_hash),
        }
        out = [(k, repl.get(k, v), ty, sub) for k, v, ty, sub in out]
        out.append((P + "original_layer_ids", sel, GGUFValueType.ARRAY, GGUFValueType.UINT32))

    stats = {"tensors": len(plan), "renamed": sum(1 for t, n, _ in plan if t.name != n), "widened": sum(1 for *_, w in plan if w), "keys": len(out)}
    if dry_run:
        return stats

    w = gguf.GGUFWriter(str(dst), "deepseek4")
    for key, v, ty, sub in out:
        w.add_key_value(key, v, ty, sub)
    for t, name, widen in plan:
        if widen:
            w.add_tensor(name, np.asarray(t.data, dtype=np.float16).astype(np.float32))
        else:
            w.add_tensor(name, t.data, raw_dtype=t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    return stats


def out_get(out, short):
    for k, v, *_ in out:
        if k == P + short:
            return v
    raise KeyError(short)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--chat-template-from", type=Path, default=None)
    ap.add_argument("--keep-f16", action="store_true")
    ap.add_argument("--layers", default=None, help="keep only these original layers (e.g. 0-5), for a small validation file")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dst.exists() and not a.dry_run:
        print(f"gguf_ds4_to_llama: {a.dst} exists, refusing to overwrite", file=sys.stderr)
        return 2
    try:
        st = convert(a.src, a.dst, a.chat_template_from, a.keep_f16, a.layers, a.dry_run)
    except ValueError as e:
        print(e, file=sys.stderr)
        a.dst.unlink(missing_ok=True)
        return 2
    print(f"gguf_ds4_to_llama: {st} -> {a.dst}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
