#!/usr/bin/env python3
"""LittleBit for DeepSeek V4 Flash expert stacks (GGUF arch `deepseek4`).

Experts-only, matching `scripts/deepseek4_adapter.py`: routed experts (`blk.N.ffn_{gate,up,down}_exps.weight`,
numpy shape [n_expert, d_out, d_in]) are stored in the stacked LittleBit layout of docs/littlebit/format.md,
dispatched by `src/models/deepseek4.cpp` through `build_lora_mm_id` -> `build_littlebit_mm_id`. Everything else
(attention, compressor, indexer, mHC hyper-connections, router `ffn_gate_inp`, shared expert `ffn_*_shexp`,
DSpark stages, norms, embeddings, lm_head) stays dense.

Supports dual-path (`pri+res`) and single-path (`pri`-only) artifacts, fused `gate_up` or separate `gate`/`up`
stacks, mixed per-layer ranks, and optional `--dense-type` quantization of eligible 2D dense projections.

  deepseek4_moe.py convert --in dsv4-bf16.gguf --out dsv4-lb.gguf --bpw 1.0 [--no-residual] [--dense-out recon.gguf]
  deepseek4_moe.py repack  --artifact artifact.safetensors --teacher dsv4-q8_0.gguf --out dsv4-lb.gguf [--dense-type q8_0]
  deepseek4_moe.py budget  --d-out 2048 --d-in 4096 --experts 256 --bpw 1.0
"""
import argparse
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glm53_moe as common
import granite_moe as gm
import littlebit as lb

EXPERT_RE = common.EXPERT_RE

# Sensitive non-expert tensors that must never be re-quantized by --dense-type
# (mHC, routers, tid2eid, compressor, indexer, DSpark, norms, biases).
_KEEP_DENSE_RE = re.compile(
    r"(\.bias$|norm|hc_|ffn_gate_inp|exp_probs|tid2eid|compressor|indexer|dspark)"
)


def is_expert_name(name):
    return EXPERT_RE.match(name) is not None


def _should_requant_dense(name, tensor, qtype):
    if qtype is None or len(tensor.shape) != 2:
        return False
    if _KEEP_DENSE_RE.search(name):
        return False
    return common._quant_block_ok(tensor, qtype)


def convert(in_path, out_path, bpw, residual=True, dense_out=None, align=8, log=print):
    """Dense deepseek4 GGUF -> LittleBit GGUF: routed-expert stacks factored per expert, everything else copied."""
    import gguf
    from convert_gguf import _copy_kv, _dequantize

    reader = gguf.GGUFReader(in_path)
    arch = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    if arch != "deepseek4":
        raise ValueError(f"{in_path}: arch {arch!r} is not deepseek4")
    writer = gguf.GGUFWriter(out_path, arch)
    dense_writer = gguf.GGUFWriter(dense_out, arch) if dense_out else None
    for w in (writer, dense_writer):
        if w is not None:
            _copy_kv(reader, w)
    writer.add_float32("littlebit.bpw", float(bpw))
    writer.add_bool("littlebit.residual", bool(residual))

    stats = {"n_stacks": 0, "n_copied": 0, "rel_err": {}, "bytes_in": 0}
    t0 = time.time()
    for t in reader.tensors:
        stats["bytes_in"] += int(t.n_bytes)
        shape = tuple(int(x) for x in reversed(t.shape))
        if not (is_expert_name(t.name) and len(shape) == 3):
            writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
            if dense_writer is not None:
                dense_writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
            stats["n_copied"] += 1
            continue
        w = _dequantize(t).reshape(shape)
        n_e, d_out, d_in = shape
        rank = lb.rank_for_bpw(bpw, d_out, d_in, residual=residual, align=align)
        f = gm.factorize_experts(w, rank, residual=residual)
        gm.add_expert_stack_to_writer(writer, t.name, f, n_e, d_out, d_in)
        recon = gm.dense_from_stack(f, residual=residual)
        wf = w.reshape(-1, d_out, d_in).astype(np.float64)
        rf = recon.reshape(-1, d_out, d_in).astype(np.float64)
        err = float(np.mean(np.linalg.norm((wf - rf).reshape(n_e, -1), axis=1) /
                            np.maximum(np.linalg.norm(wf.reshape(n_e, -1), axis=1), 1e-30)))
        stats["rel_err"][t.name] = err
        stats["n_stacks"] += 1
        if dense_writer is not None:
            dense_writer.add_tensor(t.name, recon.astype(np.float32))
        log(f"{t.name}: {'x'.join(map(str, shape))} rank {rank} mean rel err {err:.3f} ({time.time() - t0:.0f}s)")

    for w in (writer, dense_writer):
        if w is None:
            continue
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
    stats["bytes_out"] = os.path.getsize(out_path)
    return stats


def repack(artifact, teacher_gguf, out_path, dense_type=None, log=print):
    """Combine a trained DeepSeek V4 Flash LittleBit artifact with a deepseek4 teacher GGUF."""
    import gguf
    from convert_gguf import _copy_kv

    stacks = common._artifact_layer_stacks(artifact)
    n_layers = len(stacks)
    any_res = any("res" in kind_d["paths"] for layer_d in stacks.values() for kind_d in layer_d.values())
    reader = gguf.GGUFReader(teacher_gguf)
    arch = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    if arch != "deepseek4":
        raise ValueError(f"{teacher_gguf}: arch {arch!r} is not deepseek4")

    writer = gguf.GGUFWriter(out_path, arch)
    _copy_kv(reader, writer)
    writer.add_bool("littlebit.residual", any_res)
    writer.add_string("littlebit.source", "deepseek4-trained-artifact")
    if dense_type is not None:
        writer.add_string("littlebit.dense_type", dense_type.lower())

    dense_qtype = common._ggml_qtype(dense_type) if dense_type else None
    written_gate_up = set()
    written_layers = set()
    for t in reader.tensors:
        nm = t.name
        m = EXPERT_RE.match(nm)
        if not m:
            if _should_requant_dense(nm, t, dense_qtype):
                common._add_quantized(writer, nm, t, dense_qtype)
                continue
            writer.add_tensor(nm, t.data, raw_dtype=t.tensor_type)
            continue
        layer, kind = int(m.group(1)), m.group(2)
        if layer not in stacks:
            writer.add_tensor(nm, t.data, raw_dtype=t.tensor_type)
            continue
        layer_d = stacks[layer]
        if kind == "down":
            pack = layer_d["down"]
            common._write_lb_stack(writer, nm, pack["paths"], pack["info"]["experts"])
            written_layers.add(layer)
            log(f"{nm}: trained down factors, rank {pack['info']['rank']}, paths={list(pack['paths'])}")
        elif kind in layer_d:
            pack = layer_d[kind]
            common._write_lb_stack(writer, nm, pack["paths"], pack["info"]["experts"])
            written_layers.add(layer)
            log(f"{nm}: trained {kind} factors, rank {pack['info']['rank']}, paths={list(pack['paths'])}")
        else:
            if layer in written_gate_up:
                continue
            gu = layer_d["gate_up"]
            gate, up, _ = common._split_gate_up(gu)
            common._write_lb_stack(writer, f"blk.{layer}.ffn_gate_exps.weight", gate, gu["info"]["experts"])
            common._write_lb_stack(writer, f"blk.{layer}.ffn_up_exps.weight", up, gu["info"]["experts"])
            written_gate_up.add(layer)
            written_layers.add(layer)
            log(f"blk.{layer}: trained gate(+up) factors, rank {gu['info']['rank']}, paths={list(gu['paths'])}")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    if len(written_layers) != n_layers:
        log(f"[warn] wrote {len(written_layers)} trained layers vs {n_layers} in artifact")
    return {"layers": len(written_layers), "bytes_out": os.path.getsize(out_path)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--in", dest="src", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--bpw", type=float, required=True)
    c.add_argument("--no-residual", dest="residual", action="store_false")
    c.add_argument("--align", type=int, default=8)
    c.add_argument("--dense-out", default=None)
    c.add_argument("--workers", type=int, default=None)
    rp = sub.add_parser("repack")
    rp.add_argument("--artifact", required=True, help="trained LittleBit artifact.safetensors")
    rp.add_argument("--teacher", required=True, help="deepseek4 teacher GGUF (source of all non-expert tensors)")
    rp.add_argument("--out", required=True)
    rp.add_argument("--dense-type", default=None, help="optional ggml quant type for non-expert 2D dense weights (e.g. q8_0, q6_k)")
    b = sub.add_parser("budget")
    b.add_argument("--d-out", type=int, required=True)
    b.add_argument("--d-in", type=int, required=True)
    b.add_argument("--experts", type=int, required=True)
    b.add_argument("--bpw", type=float, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "convert":
        if a.workers:
            os.environ["LB_WORKERS"] = str(a.workers)
        st = convert(a.src, a.out, a.bpw, residual=a.residual, dense_out=a.dense_out, align=a.align)
        print(f"wrote {a.out}: {st['n_stacks']} expert stacks, {st['n_copied']} tensors copied, "
              f"{st['bytes_in']/1e9:.1f}GB -> {st['bytes_out']/1e9:.1f}GB", flush=True)
    elif a.cmd == "repack":
        st = repack(a.artifact, a.teacher, a.out, dense_type=a.dense_type)
        print(f"wrote {a.out}: {st['layers']} layers, {st['bytes_out']/1e9:.1f}GB", flush=True)
    elif a.cmd == "budget":
        print(gm.budget(a.d_out, a.d_in, a.experts, a.bpw))


if __name__ == "__main__":
    main()
