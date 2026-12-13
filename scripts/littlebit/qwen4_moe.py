#!/usr/bin/env python3
"""LittleBit for Qwen4-MoE expert stacks (Qwen/Qwen4-35B-A3B, GGUF arch `qwen4exp`).

Experts-only, matching how the LittleBit Qwen4 student was distilled: the routed experts (`blk.N.ffn_gate_exps`,
`ffn_up_exps`, `ffn_down_exps`, numpy shape [n_expert, d_out, d_in]) are factored per expert with the Dual-SVID init and
written in the stacked layout of docs/littlebit/format.md ("Expert stacks"), read by GGML_OP_LITTLEBIT_MUL_MAT_ID.
Everything else (attention — hybrid Gated DeltaNet + sparse, router `ffn_gate_inp`, the shared expert `ffn_*_shexp`, the
n-gram PLE table, embeddings, lm_head, MTP) is copied through dense. This is the same partition the PyTorch trainer used
(scripts/qwen4_adapter.py: experts only).

Qwen4 converts its fused `mlp.experts.gate_up_proj` to separate `ffn_gate_exps` + `ffn_up_exps` in convert_hf_to_gguf.py, so
this module sees the two already split and factors each independently — no fused-vs-split translation needed.

  qwen4_moe.py convert --in Qwen4-35B-A3B-f16.gguf --out Qwen4-lb.gguf --bpw 2.0 [--dense-out recon.gguf]
  qwen4_moe.py budget  --d-out 512 --d-in 2048 --experts 256 --bpw 2.0
"""
import argparse
import re
import sys
import time

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import littlebit as lb  # noqa: E402
import granite_moe as gm  # reuse factorize_experts / add_expert_stack_to_writer / budget  # noqa: E402

# routed-expert stacks only. The shared expert is `ffn_*_shexp`, the router is `ffn_gate_inp`; neither matches.
EXPERT_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
LB_EXPERT_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight\.lb(_res|_shared)?\..+$")
ROUTER_RE = re.compile(r"^blk\.(\d+)\.(ffn_gate_inp\.weight|exp_probs_b\.bias)$")


def is_expert_name(name):
    return EXPERT_RE.match(name) is not None


def convert(in_path, out_path, bpw, residual=True, dense_out=None, log=print):
    """Dense qwen4exp GGUF -> LittleBit GGUF: routed-expert stacks factored per expert, everything else copied verbatim."""
    import gguf

    from convert_gguf import _copy_kv, _dequantize

    reader = gguf.GGUFReader(in_path)
    arch = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    if arch != "qwen4exp":
        raise ValueError(f"{in_path}: arch {arch!r} is not qwen4exp")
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
        f = gm.factorize_experts(w, gm.expert_rank(bpw, d_out, d_in, residual), residual=residual)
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
        log(f"{t.name}: {'x'.join(map(str, shape))} rank {f['l'].shape[1]} mean rel err {err:.3f} ({time.time() - t0:.0f}s)")

    for w in (writer, dense_writer):
        if w is None:
            continue
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
    import os
    stats["bytes_out"] = os.path.getsize(out_path)
    return stats


def _artifact_layer_stacks(path):
    """{layer:int -> {'gate_up': f, 'down': f}} of TRAINED packed factors from a LittleBit artifact (our trainer's format).

    Artifact layout (scripts/lb_inkling.py export): safetensors metadata['stacks'] maps
    'model.language_model.layers.N.mlp.experts.<gate_up|down>' -> {rank,d_out,d_in,experts,paths}; tensors are
    '<name>.<pri|res>.{u_bits,v_bits,h,g,l}', with u_bits/v_bits ALREADY sign-packed (uint8, ceil(r/8) bytes) and
    h/g/l already F16. This is exactly the GGUF LittleBit layout, so no repacking is needed."""
    import json
    from safetensors import safe_open

    with safe_open(path, "np") as f:
        stacks = json.loads(f.metadata()["stacks"])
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
    """pack = {'pri'|'res': {u_bits,v_bits,h,g,l}} -> '<gguf_base>.lb[._res].{u_sign,v_sign,h,g,l}' + metadata kv."""
    for pname, prefix in (("pri", "lb"), ("res", "lb_res"), ("shared", "lb_shared")):
        if pname not in pack:
            continue
        p = pack[pname]
        base = f"{gguf_base}.{prefix}"
        writer.add_tensor(f"{base}.u_sign", p["u_bits"].astype(np.int8))    # already sign-packed, same bit layout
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
    """Split a fused gate_up factor pack (d_out = 2*n_ff, rows [0:n_ff)=gate, [n_ff:2n_ff)=up) into gate and up packs.
    Shared v (columns), per-half h (rows) and l (rank); u rows are partitioned. Returns (gate_pack, up_pack, n_ff)."""
    def split(d, is_shared=False):
        u = d["u_bits"]; h = d["h"]
        if is_shared:
            n_ff = u.shape[0] // 2
            g = {"u_bits": u[:n_ff], "v_bits": d["v_bits"], "h": h[:n_ff], "g": d["g"], "l": d["l"]}
            u_p = {"u_bits": u[n_ff:], "v_bits": d["v_bits"], "h": h[n_ff:], "g": d["g"], "l": d["l"]}
            if "alpha" in d:
                g["alpha"] = d["alpha"]
                u_p["alpha"] = d["alpha"]
            return g, u_p, n_ff
        n_ff = u.shape[1] // 2
        return ({"u_bits": u[:, :n_ff], "v_bits": d["v_bits"], "h": h[:, :n_ff], "g": d["g"], "l": d["l"]},
                {"u_bits": u[:, n_ff:], "v_bits": d["v_bits"], "h": h[:, n_ff:], "g": d["g"], "l": d["l"]}, n_ff)
    out = {}
    for p in pack["paths"]:
        out[p] = split(pack["paths"][p], is_shared=(p == "shared"))
    n_ff = out["pri"][2] if "pri" in out else out[list(out)[0]][2]
    gate = {p: out[p][0] for p in out}
    up = {p: out[p][1] for p in out}
    return gate, up, n_ff


def _ple_qtype(name):
    """GGMLQuantizationType for a PLE type name (q8_0, q4_k, ...). The PLE table is a lookup (get_rows), so Q8_0 keeps
    quality near-lossless at 2x, Q4_K ~4x. Anything get_rows cannot handle falls back to Q8_0."""
    import gguf
    t = getattr(gguf.GGMLQuantizationType, name.upper(), None)
    if t is None:
        raise ValueError(f"unknown ple type {name!r}; e.g. q8_0, q4_k, q4_0, q5_k")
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
    """Dequantize tensor t to f32 (handling BF16 raw bytes) and re-emit it as qtype (packed bytes)."""
    import gguf
    w = _dequant_to_f32(t)
    q = gguf.quants.quantize(w, qtype)
    writer.add_tensor(name, q, raw_dtype=qtype)


def _copy_non_lb_kv(reader, writer, skip_keys=()):
    """Copy all non-GGUF / non-architecture / non-littlebit KV pairs so donor LittleBit GGUFs never leak stale keys."""
    import gguf

    skip_prefixes = ("GGUF.", "general.architecture", "littlebit.")
    skip_set = set(skip_keys)
    for field in reader.fields.values():
        if field.name in skip_set or any(field.name.startswith(p) for p in skip_prefixes):
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), val_type, sub_type=sub_type)


def _emit_layer_stacks(writer, layer, layer_d, log=print):
    if "gate_up" in layer_d:
        gu = layer_d["gate_up"]
        gate, up, _ = _split_gate_up(gu)
        _write_lb_stack(writer, f"blk.{layer}.ffn_gate_exps.weight", gate, gu["info"]["experts"])
        _write_lb_stack(writer, f"blk.{layer}.ffn_up_exps.weight", up, gu["info"]["experts"])
        log(f"blk.{layer}: trained gate(+up) factors, rank {gu['info']['rank']}, paths={list(gu['paths'])}")
    else:
        for k in ("gate", "up"):
            pack = layer_d[k]
            _write_lb_stack(writer, f"blk.{layer}.ffn_{k}_exps.weight", pack["paths"], pack["info"]["experts"])
            log(f"blk.{layer}: trained {k} factors, rank {pack['info']['rank']}, paths={list(pack['paths'])}")
    dn = layer_d["down"]
    _write_lb_stack(writer, f"blk.{layer}.ffn_down_exps.weight", dn["paths"], dn["info"]["experts"])
    log(f"blk.{layer}: trained down factors, rank {dn['info']['rank']}, paths={list(dn['paths'])}")


def repack(artifact, teacher_gguf, out_path, ple_type=None, bpw=None, rco_mask=None, log=print):
    """Dense, skeleton, or donor LittleBit qwen4exp GGUF + TRAINED LittleBit artifact -> LittleBit GGUF.

    `ple_type` (e.g. "q8_0", "q4_k"): quantize the 41 GB `per_layer_token_embd.weight` (the n-gram PLE table) to that type
    instead of copying it bf16. It is the single largest tensor and a lookup table, so this is the main size lever.
    `rco_mask`: optional RCO expert prune mask (.pt) to slice router weights (`ffn_gate_inp`, `exp_probs_b`) and update
    `qwen4exp.expert_count` to match an RCO-pruned artifact.

    Copies every non-expert tensor verbatim from `teacher_gguf` (stripping any stale `.lb(_res).*` expert tensors and
    `littlebit.*` KV keys when `teacher_gguf` is an existing LittleBit donor GGUF); for each routed-expert layer writes our
    packed factors as the GGUF LittleBit stacks, and appends any trained layers absent from a non-expert skeleton teacher."""
    import gguf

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
    if arch != "qwen4exp":
        raise ValueError(f"{teacher_gguf}: arch {arch!r} is not qwen4exp")
    writer = gguf.GGUFWriter(out_path, arch)
    _copy_non_lb_kv(reader, writer, skip_keys=(f"{arch}.expert_count",) if n_kept_rco is not None else ())
    if n_kept_rco is not None:
        writer.add_uint32(f"{arch}.expert_count", n_kept_rco)
        writer.add_bool("littlebit.rco_pruned", True)
    if bpw is not None:
        writer.add_float32("littlebit.bpw", float(bpw))
    writer.add_bool("littlebit.residual", any_res)
    writer.add_string("littlebit.source", "qwen4-trained-artifact")
    if ple_type is not None:
        writer.add_string("littlebit.ple_type", ple_type.lower())

    written_gate_up = set()
    written_layers = set()
    ple_qtype = _ple_qtype(ple_type) if ple_type else None
    for t in reader.tensors:
        nm = t.name
        if LB_EXPERT_RE.match(nm):
            continue  # drop stale expert LittleBit stacks from a LittleBit donor GGUF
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
            if ple_qtype is not None and nm == "per_layer_token_embd.weight":
                _add_quantized(writer, nm, t, ple_qtype)
                log(f"{nm}: quantized to {ple_type}")
                continue
            writer.add_tensor(nm, t.data, raw_dtype=t.tensor_type)  # attention/router/shexp/PLE/etc: dense passthrough
            continue
        layer, kind = int(m.group(1)), m.group(2)
        if layer not in stacks:
            writer.add_tensor(nm, t.data, raw_dtype=t.tensor_type)  # no trained factors for this layer: keep teacher
            continue
        layer_d = stacks[layer]
        if kind == "down":
            pack = layer_d["down"]
            _write_lb_stack(writer, nm, pack["paths"], pack["info"]["experts"])
            written_layers.add(layer)
            log(f"{nm}: trained down factors, rank {pack['info']['rank']}")
        elif kind in layer_d:
            pack = layer_d[kind]
            _write_lb_stack(writer, nm, pack["paths"], pack["info"]["experts"])
            written_layers.add(layer)
            log(f"{nm}: trained {kind} factors, rank {pack['info']['rank']}")
        else:
            if layer in written_gate_up:
                continue  # gate handled both halves already
            gu = layer_d["gate_up"]
            gate, up, _ = _split_gate_up(gu)
            _write_lb_stack(writer, f"blk.{layer}.ffn_gate_exps.weight", gate, gu["info"]["experts"])
            _write_lb_stack(writer, f"blk.{layer}.ffn_up_exps.weight", up, gu["info"]["experts"])
            written_gate_up.add(layer)
            written_layers.add(layer)
            log(f"blk.{layer}: trained gate(+up) factors, rank {gu['info']['rank']}")

    # Support donor LittleBit GGUFs and non-expert skeleton teacher GGUFs: emit any trained layers not yet written.
    for layer in sorted(stacks.keys()):
        if layer in written_layers:
            continue
        _emit_layer_stacks(writer, layer, stacks[layer], log=log)
        written_layers.add(layer)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    if len(written_layers) != n_layers:
        log(f"[warn] trained {len(written_layers)} layers vs artifact {n_layers}")
    import os
    return {"layers": len(written_layers), "bytes_out": os.path.getsize(out_path)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--in", dest="src", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--bpw", type=float, required=True)
    c.add_argument("--no-residual", dest="residual", action="store_false")
    c.add_argument("--dense-out", default=None)
    c.add_argument("--workers", type=int, default=None)
    rp = sub.add_parser("repack")
    rp.add_argument("--artifact", required=True, help="trained LittleBit artifact.safetensors")
    rp.add_argument("--teacher", required=True, help="dense, skeleton, or donor LittleBit qwen4exp GGUF")
    rp.add_argument("--out", required=True)
    rp.add_argument("--ple-type", default=None, help="quantize per_layer_token_embd.weight to this ggml type (q8_0, q4_k, ...)")
    rp.add_argument("--bpw", type=float, default=None, help="optional littlebit.bpw KV value to record in output GGUF")
    rp.add_argument("--rco-mask", default=None, help="optional RCO expert prune mask (.pt) to slice routers and update expert_count")
    b = sub.add_parser("budget")
    b.add_argument("--d-out", type=int, required=True)
    b.add_argument("--d-in", type=int, required=True)
    b.add_argument("--experts", type=int, required=True)
    b.add_argument("--bpw", type=float, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "convert":
        if a.workers:
            import os
            os.environ["LB_WORKERS"] = str(a.workers)
        st = convert(a.src, a.out, a.bpw, residual=a.residual, dense_out=a.dense_out)
        print(f"wrote {a.out}: {st['n_stacks']} expert stacks, {st['n_copied']} tensors copied, "
              f"{st['bytes_in']/1e9:.1f}GB -> {st['bytes_out']/1e9:.1f}GB", flush=True)
    elif a.cmd == "repack":
        st = repack(a.artifact, a.teacher, a.out, ple_type=a.ple_type, bpw=a.bpw, rco_mask=a.rco_mask)
        print(f"wrote {a.out}: {st['layers']} layers, {st['bytes_out']/1e9:.1f}GB", flush=True)
    elif a.cmd == "budget":
        st = gm.budget(a.d_out, a.d_in, a.experts, a.bpw)
        print(st)


if __name__ == "__main__":
    main()
