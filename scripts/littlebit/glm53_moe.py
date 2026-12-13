#!/usr/bin/env python3
"""LittleBit for GLM-5.3-Flash expert stacks (zai-org/GLM-5.3-Flash, GGUF arch `glm-dsa`).

Experts-only, matching the GLM-5.3-Flash LittleBit trainer partition: the routed experts (`blk.N.ffn_gate_exps`,
`ffn_up_exps`, `ffn_down_exps`, numpy shape [n_expert, d_out, d_in]) on sparse layers (`N >= leading_dense_block_count`)
are stored in the stacked LittleBit layout of docs/littlebit/format.md ("Expert stacks"), read by
GGML_OP_LITTLEBIT_MUL_MAT_ID via build_lora_mm_id. Everything else (leading dense MLPs blk.0..2, attention KDA+DSA,
mHC hyper-connections, router `ffn_gate_inp`, shared expert `ffn_*_shexp`, norms, embeddings, lm_head) stays dense.

Supports both dual-path (pri + res) and single-path (pri only) trained artifacts, as well as per-layer mixed bpw
(each layer stack carries its own rank in metadata).

  glm53_moe.py convert --in glm53-f16.gguf --out glm53-lb.gguf --bpw 1.0 [--no-residual] [--dense-out recon.gguf]
  glm53_moe.py repack  --artifact artifact.safetensors --teacher glm53-q8_0.gguf --out glm53-lb.gguf [--dense-type q8_0]
  glm53_moe.py budget  --d-out 2048 --d-in 4096 --experts 288 --bpw 1.0
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import granite_moe as gm  # noqa: E402
import littlebit as lb  # noqa: E402

# Routed-expert stacks only. Leading dense MLPs (`ffn_{gate,up,down}.weight`), shared experts (`ffn_*_shexp.weight`),
# and routers (`ffn_gate_inp.weight`) do not match.
EXPERT_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
ROUTER_RE = re.compile(r"^blk\.(\d+)\.(ffn_gate_inp\.weight|exp_probs_b\.bias)$")

# Sensitive non-expert tensors that must never be re-quantized by --dense-type (mHC, routers, convs, norms, biases).
_KEEP_DENSE_RE = re.compile(
    r"(\.bias$|norm|hc_|ssm_|ffn_gate_inp|exp_probs|kpool|indexer_)"
)


def is_expert_name(name):
    return EXPERT_RE.match(name) is not None


def _ggml_qtype(name):
    import gguf

    t = getattr(gguf.GGMLQuantizationType, name.upper(), None)
    if t is None:
        raise ValueError(f"unknown ggml quant type {name!r}; e.g. q8_0, q6_k, q4_k, q4_0")
    return t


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


def _add_quantized(writer, name, t, qtype):
    """Dequantize tensor t to f32 (handling BF16 raw bytes) and re-emit it as qtype."""
    import gguf

    w = _dequant_to_f32(t)
    q = gguf.quants.quantize(w, qtype)
    writer.add_tensor(name, q, raw_dtype=qtype)


def convert(in_path, out_path, bpw, residual=True, dense_out=None, align=8, log=print):
    """Dense glm-dsa GGUF -> LittleBit GGUF: routed-expert stacks factored per expert, everything else copied verbatim."""
    import gguf

    from convert_gguf import _copy_kv, _dequantize

    reader = gguf.GGUFReader(in_path)
    arch = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    if arch != "glm-dsa":
        raise ValueError(f"{in_path}: arch {arch!r} is not glm-dsa")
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
        shape = tuple(int(x) for x in reversed(t.shape))  # numpy order [(E,) d_out, d_in]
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


def _artifact_layer_stacks(path):
    """Read trained packed factors from a LittleBit safetensors artifact -> {layer: {'gate_up': ..., 'down': ...}}.

    Also accepts artifacts with separate 'gate' and 'up' stacks in addition to fused 'gate_up'.
    """
    from safetensors import safe_open

    with safe_open(path, "np") as f:
        md = f.metadata() or {}
        if "stacks" not in md:
            raise ValueError(f"{path}: missing 'stacks' metadata")
        stacks = json.loads(md["stacks"])
        out = {}
        for name, info in stacks.items():
            m = re.search(r"\.layers\.(\d+)\.mlp\.experts\.(gate_up|gate|up|down)$", name)
            if not m:
                raise ValueError(f"{path}: unexpected stack name {name!r}")
            layer, kind = int(m.group(1)), m.group(2)
            paths = {}
            for p in info["paths"]:
                d = {leaf: np.asarray(f.get_tensor(f"{name}.{p}.{leaf}")) for leaf in ("u_bits", "v_bits", "h", "g", "l")}
                paths[p] = d
            if info.get("shared_rank", 0) > 0:
                paths["shared"] = {
                    leaf: np.asarray(f.get_tensor(f"{name}.shared.{leaf}"))
                    for leaf in ("u_bits", "v_bits", "h", "g", "l", "alpha")
                }
            out.setdefault(layer, {})[kind] = {"info": info, "paths": paths}
    return out


def _write_lb_stack(writer, gguf_base, pack, n_expert):
    """Write {'pri', optional 'res'} packed factor dict into GGUF tensors + metadata."""
    for pname, prefix in (("pri", "lb"), ("res", "lb_res"), ("shared", "lb_shared")):
        if pname not in pack:
            continue
        p = pack[pname]
        base = f"{gguf_base}.{prefix}"
        writer.add_tensor(f"{base}.u_sign", p["u_bits"].astype(np.int8))
        writer.add_tensor(f"{base}.v_sign", p["v_bits"].astype(np.int8))
        writer.add_tensor(f"{base}.h", p["h"].astype(np.float16))
        writer.add_tensor(f"{base}.g", p["g"].astype(np.float16))
        writer.add_tensor(f"{base}.l", p["l"].astype(np.float16))
        if pname == "shared" and "alpha" in p:
            writer.add_tensor(f"{base}.alpha", p["alpha"].astype(np.float32))
    rank = int(pack["pri"]["l"].shape[1])
    writer.add_uint32(f"littlebit.{gguf_base}.rank", rank)
    writer.add_bool(f"littlebit.{gguf_base}.residual", "res" in pack)
    writer.add_uint32(f"littlebit.{gguf_base}.n_expert", int(n_expert))
    if "shared" in pack:
        writer.add_uint32(f"littlebit.{gguf_base}.shared_rank", int(pack["shared"]["l"].shape[0]))


def _split_gate_up(pack):
    """Split fused gate_up factor pack (d_out = 2*n_ff, [0:n_ff)=gate, [n_ff:2n_ff)=up) into separate gate and up packs."""
    def split(d, is_shared=False):
        u = d["u_bits"]
        h = d["h"]
        if is_shared:
            n_ff = u.shape[0] // 2
            g = {"u_bits": u[:n_ff], "v_bits": d["v_bits"], "h": h[:n_ff], "g": d["g"], "l": d["l"]}
            u_p = {"u_bits": u[n_ff:], "v_bits": d["v_bits"], "h": h[n_ff:], "g": d["g"], "l": d["l"]}
            if "alpha" in d:
                g["alpha"] = d["alpha"]
                u_p["alpha"] = d["alpha"]
            return g, u_p, n_ff
        n_ff = u.shape[1] // 2
        return (
            {"u_bits": u[:, :n_ff], "v_bits": d["v_bits"], "h": h[:, :n_ff], "g": d["g"], "l": d["l"]},
            {"u_bits": u[:, n_ff:], "v_bits": d["v_bits"], "h": h[:, n_ff:], "g": d["g"], "l": d["l"]},
            n_ff,
        )

    gate, up = {}, {}
    n_ff = 0
    for p, d in pack["paths"].items():
        g_d, u_d, n_ff = split(d, is_shared=(p == "shared"))
        gate[p] = g_d
        up[p] = u_d
    return gate, up, n_ff


def _should_requant_dense(name, tensor, qtype):
    """True when --dense-type should re-quantize a non-expert 2D dense weight (not norms, biases, mHC, routers, convs)."""
    if qtype is None or len(tensor.shape) != 2:
        return False
    if _KEEP_DENSE_RE.search(name):
        return False
    # ggml block quant requires ne[0] (the contiguous row length, t.shape[0] in gguf order) divisible by 32
    if int(tensor.shape[0]) % 32 != 0:
        return False
    return True


def repack(artifact, teacher_gguf, out_path, dense_type=None, rco_mask=None, log=print):
    """Combine a trained GLM-5.3 LittleBit artifact with a glm-dsa teacher GGUF into a runnable LittleBit GGUF."""
    import gguf

    from convert_gguf import _copy_kv

    stacks = _artifact_layer_stacks(artifact)
    n_layers = len(stacks)
    any_res = any("res" in kind_d["paths"] for layer_d in stacks.values() for kind_d in layer_d.values())
    rco_keep = None
    n_kept_rco = None
    if rco_mask:
        import gsq_rco as gr
        rco_keep = gr.load_rco_keep_indices(rco_mask, layer_indices=sorted(stacks.keys()))
        n_kept_rco = int(next(iter(rco_keep.values())).numel())
    reader = gguf.GGUFReader(teacher_gguf)
    arch = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    if arch != "glm-dsa":
        raise ValueError(f"{teacher_gguf}: arch {arch!r} is not glm-dsa")

    writer = gguf.GGUFWriter(out_path, arch)
    if n_kept_rco is not None:
        for field in reader.fields.values():
            if field.name == f"{arch}.expert_count" or any(field.name.startswith(p) for p in ("GGUF.", "general.architecture", "littlebit.")):
                continue
            val_type = field.types[0]
            sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
            writer.add_key_value(field.name, field.contents(), val_type, sub_type=sub_type)
        writer.add_uint32(f"{arch}.expert_count", n_kept_rco)
        writer.add_bool("littlebit.rco_pruned", True)
    else:
        _copy_kv(reader, writer)
    writer.add_bool("littlebit.residual", any_res)
    writer.add_string("littlebit.source", "glm53-trained-artifact")
    if dense_type is not None:
        writer.add_string("littlebit.dense_type", dense_type.lower())

    dense_qtype = _ggml_qtype(dense_type) if dense_type else None
    written_gate_up = set()
    written_layers = set()
    for t in reader.tensors:
        nm = t.name
        m = EXPERT_RE.match(nm)
        if not m:
            if rco_keep is not None:
                rm = ROUTER_RE.match(nm)
                if rm and int(rm.group(1)) in rco_keep:
                    keep_np = rco_keep[int(rm.group(1))].numpy()
                    w_r = _dequant_to_f32(t)
                    if w_r.shape[0] != len(keep_np):
                        w_r = np.ascontiguousarray(w_r[keep_np], dtype=np.float32)
                        writer.add_tensor(nm, w_r)
                        log(f"{nm}: RCO-sliced router to {w_r.shape}")
                        continue
            if _should_requant_dense(nm, t, dense_qtype):
                _add_quantized(writer, nm, t, dense_qtype)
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
            _write_lb_stack(writer, nm, pack["paths"], pack["info"]["experts"])
            written_layers.add(layer)
            log(f"{nm}: trained down factors, rank {pack['info']['rank']}, paths={list(pack['paths'])}")
        elif kind in layer_d:
            pack = layer_d[kind]
            _write_lb_stack(writer, nm, pack["paths"], pack["info"]["experts"])
            written_layers.add(layer)
            log(f"{nm}: trained {kind} factors, rank {pack['info']['rank']}, paths={list(pack['paths'])}")
        else:
            if layer in written_gate_up:
                continue
            gu = layer_d["gate_up"]
            gate, up, _ = _split_gate_up(gu)
            _write_lb_stack(writer, f"blk.{layer}.ffn_gate_exps.weight", gate, gu["info"]["experts"])
            _write_lb_stack(writer, f"blk.{layer}.ffn_up_exps.weight", up, gu["info"]["experts"])
            written_gate_up.add(layer)
            written_layers.add(layer)
            log(f"blk.{layer}: trained gate(+up) factors, rank {gu['info']['rank']}, paths={list(gu['paths'])}")

    # Support non-expert-only skeleton teacher GGUFs: emit any trained layers not present in teacher
    for layer in sorted(stacks.keys()):
        if layer in written_layers:
            continue
        layer_d = stacks[layer]
        if "gate_up" in layer_d:
            gu = layer_d["gate_up"]
            gate, up, _ = _split_gate_up(gu)
            _write_lb_stack(writer, f"blk.{layer}.ffn_gate_exps.weight", gate, gu["info"]["experts"])
            _write_lb_stack(writer, f"blk.{layer}.ffn_up_exps.weight", up, gu["info"]["experts"])
        else:
            for k in ("gate", "up"):
                pack = layer_d[k]
                _write_lb_stack(writer, f"blk.{layer}.ffn_{k}_exps.weight", pack["paths"], pack["info"]["experts"])
        dn = layer_d["down"]
        _write_lb_stack(writer, f"blk.{layer}.ffn_down_exps.weight", dn["paths"], dn["info"]["experts"])
        written_layers.add(layer)
        log(f"blk.{layer}: appended trained factors (skeleton teacher)")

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
    rp.add_argument("--teacher", required=True, help="glm-dsa teacher GGUF (source of all non-expert tensors)")
    rp.add_argument("--out", required=True)
    rp.add_argument("--dense-type", default=None, help="optional ggml quant type for non-expert 2D dense weights (e.g. q8_0, q6_k)")
    rp.add_argument("--rco-mask", default=None, help="optional RCO expert prune mask (.pt) to slice routers and update expert_count")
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
        st = repack(a.artifact, a.teacher, a.out, dense_type=a.dense_type, rco_mask=a.rco_mask)
        print(f"wrote {a.out}: {st['layers']} layers, {st['bytes_out']/1e9:.1f}GB", flush=True)
    elif a.cmd == "budget":
        print(gm.budget(a.d_out, a.d_in, a.experts, a.bpw))


if __name__ == "__main__":
    main()
