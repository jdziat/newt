#!/usr/bin/env python3
"""LittleBit for ZAYA1.5-8B-Diffusion expert stacks (Zyphra/ZAYA1.5-8B-Diffusion, GGUF arch `zaya`).

Experts-only, matching the Zephra LittleBit trainer partition: the routed experts (`blk.N.ffn_gate_exps`,
`ffn_up_exps`, `ffn_down_exps`, numpy shape [n_expert, d_out, d_in]) across all 40 layers are stored in
the stacked LittleBit layout read by `GGML_OP_LITTLEBIT_MUL_MAT_ID` via `build_lora_mm_id` (Track 1 fused
`pri+res` + OCP MXINT8 `G=32` popcount). Everything else (CCA attention, convs, residual scalers, EDA
cross-layer router, tied embeddings/lm_head, and diffusion draft heads) stays dense.

  zaya_moe.py convert --in zaya-f16.gguf --out zaya-lb.gguf --bpw 2.5 [--no-residual]
  zaya_moe.py repack  --artifact artifact.safetensors --teacher zaya-f16.gguf --out zaya-lb.gguf [--dense-type q8_0]
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import granite_moe as gm  # noqa: E402
import littlebit as lb    # noqa: E402

EXPERT_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
_KEEP_DENSE_RE = re.compile(r"(\.bias$|norm|scale|conv|qk_temp|ffn_gate_|res_h|res_r)")


def is_expert_name(name):
    return EXPERT_RE.match(name) is not None


def _dequant_to_f32(t):
    import gguf

    tt = t.tensor_type
    np_shape = tuple(int(x) for x in reversed(t.shape))
    if tt == gguf.GGMLQuantizationType.BF16:
        u16 = np.asarray(t.data).view(np.uint16).reshape(-1)
        w = (u16.astype(np.uint32) << 16).view(np.float32)
        return w[: int(np.prod(np_shape))].reshape(np_shape)
    if tt in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
        return np.asarray(t.data, dtype=np.float32).reshape(np_shape)
    return gguf.quants.dequantize(t.data, tt).astype(np.float32).reshape(np_shape)


def _should_requant_dense(name, tensor, qtype):
    if qtype is None or len(tensor.shape) != 2:
        return False
    if _KEEP_DENSE_RE.search(name):
        return False
    if int(tensor.shape[0]) % 32 != 0:
        return False
    return True


def _write_lb_stack(writer, gguf_base, pack, n_expert):
    for pname, prefix in (("pri", "lb"), ("res", "lb_res")):
        if pname not in pack:
            continue
        p = pack[pname]
        base = f"{gguf_base}.{prefix}"
        writer.add_tensor(f"{base}.u_sign", np.ascontiguousarray(p["u_bits"]).astype(np.int8))
        writer.add_tensor(f"{base}.v_sign", np.ascontiguousarray(p["v_bits"]).astype(np.int8))
        writer.add_tensor(f"{base}.h", np.ascontiguousarray(p["h"]).astype(np.float16))
        writer.add_tensor(f"{base}.g", np.ascontiguousarray(p["g"]).astype(np.float16))
        writer.add_tensor(f"{base}.l", np.ascontiguousarray(p["l"]).astype(np.float16))
    rank = int(pack["pri"]["l"].shape[1])
    writer.add_uint32(f"littlebit.{gguf_base}.rank", rank)
    writer.add_bool(f"littlebit.{gguf_base}.residual", "res" in pack)
    writer.add_uint32(f"littlebit.{gguf_base}.n_expert", int(n_expert))


def _split_gate_up(pack):
    gate, up = {}, {}
    for p, d in pack["paths"].items():
        u, h = d["u_bits"], d["h"]
        n_ff = u.shape[1] // 2
        gate[p] = {"u_bits": u[:, :n_ff], "v_bits": d["v_bits"], "h": h[:, :n_ff], "g": d["g"], "l": d["l"]}
        up[p] = {"u_bits": u[:, n_ff:], "v_bits": d["v_bits"], "h": h[:, n_ff:], "g": d["g"], "l": d["l"]}
    return gate, up


def _artifact_layer_stacks(path):
    from safetensors import safe_open

    with safe_open(path, "np") as f:
        md = f.metadata() or {}
        stacks = json.loads(md["stacks"])
        out = {}
        for name, info in stacks.items():
            m = re.search(r"layers\.(\d+)\.mlp\.experts\.(gate_up|gate|up|down)$", name)
            if not m:
                raise ValueError(f"{path}: unexpected stack name {name!r}")
            layer, kind = int(m.group(1)), m.group(2)
            paths = {}
            for p in info["paths"]:
                paths[p] = {leaf: np.asarray(f.get_tensor(f"{name}.{p}.{leaf}")) for leaf in ("u_bits", "v_bits", "h", "g", "l")}
            out.setdefault(layer, {})[kind] = {"info": info, "paths": paths}
    return out


def convert(in_path, out_path, bpw, residual=True, align=8, log=print):
    """Dense `zaya` GGUF -> LittleBit `zaya` GGUF (per-expert Dual-SVID)."""
    import gguf
    from convert_gguf import _copy_kv, _dequantize

    reader = gguf.GGUFReader(in_path)
    arch = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    if arch != "zaya":
        raise ValueError(f"{in_path}: arch {arch!r} is not zaya")
    writer = gguf.GGUFWriter(out_path, arch)
    _copy_kv(reader, writer)
    writer.add_float32("littlebit.bpw", float(bpw))
    writer.add_bool("littlebit.residual", bool(residual))

    stats = {"n_stacks": 0, "n_copied": 0}
    t0 = time.time()
    for t in reader.tensors:
        shape = tuple(int(x) for x in reversed(t.shape))
        if not (is_expert_name(t.name) and len(shape) == 3):
            writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
            stats["n_copied"] += 1
            continue
        w = _dequantize(t).reshape(shape)
        n_e, d_out, d_in = shape
        rank = lb.rank_for_bpw(bpw, d_out, d_in, residual=residual, align=align)
        f = gm.factorize_experts(w, rank, residual=residual)
        gm.add_expert_stack_to_writer(writer, t.name, f, n_e, d_out, d_in)
        stats["n_stacks"] += 1
        log(f"{t.name}: {'x'.join(map(str, shape))} rank {rank} ({time.time() - t0:.1f}s)")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    stats["bytes_out"] = os.path.getsize(out_path)
    return stats


def repack(artifact, teacher_gguf, out_path, dense_type=None, log=print):
    """Combine a trained ZAYA1.5 LittleBit artifact with a `zaya` teacher GGUF."""
    import gguf
    from convert_gguf import _copy_kv

    stacks = _artifact_layer_stacks(artifact)
    any_res = any("res" in kind_d["paths"] for layer_d in stacks.values() for kind_d in layer_d.values())
    first_layer = next(iter(stacks.values()))
    first_stack = first_layer.get("gate_up") or first_layer.get("gate") or first_layer.get("up") or first_layer.get("down")
    if first_stack is None:
        raise ValueError(f"{artifact}: empty layer stack entry")
    n_experts = int(first_stack["info"]["experts"])
    reader = gguf.GGUFReader(teacher_gguf)
    arch = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    if arch != "zaya":
        raise ValueError(f"{teacher_gguf}: arch {arch!r} is not zaya")

    writer = gguf.GGUFWriter(out_path, arch)
    _copy_kv(reader, writer)
    writer.add_bool("littlebit.residual", any_res)
    writer.add_string("littlebit.source", "zaya-trained-artifact")
    dense_qtype = getattr(gguf.GGMLQuantizationType, dense_type.upper()) if dense_type else None

    written_gu = set()
    for t in reader.tensors:
        m = EXPERT_RE.match(t.name)
        if not m:
            if _should_requant_dense(t.name, t, dense_qtype):
                w = _dequant_to_f32(t)
                writer.add_tensor(t.name, gguf.quants.quantize(w, dense_qtype), raw_dtype=dense_qtype)
            else:
                writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
            continue
        L, kind = int(m.group(1)), m.group(2)
        if kind in ("gate", "up"):
            if "gate_up" in stacks[L]:
                if L not in written_gu:
                    g_p, u_p = _split_gate_up(stacks[L]["gate_up"])
                    _write_lb_stack(writer, f"blk.{L}.ffn_gate_exps.weight", g_p, n_experts)
                    _write_lb_stack(writer, f"blk.{L}.ffn_up_exps.weight", u_p, n_experts)
                    written_gu.add(L)
            elif kind in stacks[L]:
                _write_lb_stack(writer, f"blk.{L}.ffn_{kind}_exps.weight", stacks[L][kind]["paths"], n_experts)
            else:
                raise KeyError(f"{artifact}: layer {L} missing both 'gate_up' and {kind!r}")
        else:
            _write_lb_stack(writer, f"blk.{L}.ffn_down_exps.weight", stacks[L]["down"]["paths"], n_experts)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    log(f"wrote {out_path} ({os.path.getsize(out_path) / 1e9:.3f} GB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_c = sub.add_parser("convert")
    p_c.add_argument("--in", dest="in_path", required=True)
    p_c.add_argument("--out", required=True)
    p_c.add_argument("--bpw", type=float, default=2.5)
    p_c.add_argument("--no-residual", action="store_true")

    p_r = sub.add_parser("repack")
    p_r.add_argument("--artifact", required=True)
    p_r.add_argument("--teacher", required=True)
    p_r.add_argument("--out", required=True)
    p_r.add_argument("--dense-type", default=None)

    a = ap.parse_args()
    if a.cmd == "convert":
        convert(a.in_path, a.out, a.bpw, residual=not a.no_residual)
    else:
        repack(a.artifact, a.teacher, a.out, dense_type=a.dense_type)


if __name__ == "__main__":
    main()
