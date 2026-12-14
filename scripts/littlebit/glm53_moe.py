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
LB_EXPERT_RE = re.compile(
    r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight\."
    r"(lb(_res|_shared)?\..+|se_(ids|weights)|e8\..+|flute\..+|qtip\..+|svdq\..+|tq158\..+|bitcos\..+)$"
)
ROUTER_RE = re.compile(r"^blk\.(\d+)\.(ffn_gate_inp\.weight|exp_probs_b\.bias)$")

# Sensitive non-expert tensors that must never be re-quantized by --dense-type or --gdn-type
# (mHC hyper-connections, routers, conv1d, norms, biases, DSA indexer, recurrent-state SSM scalars).
_KEEP_DENSE_RE = re.compile(
    r"(\.bias$|norm|hc_|ffn_gate_inp|exp_probs|kpool|indexer_|"
    r"ssm_(a|dt|beta|alpha|conv1d|norm|d|state)(\.|$))"
)

# GDN / KDA linear-attention 2D dense projection weights eligible for --gdn-type (q4_k / q6_k).
_GDN_DENSE_RE = re.compile(
    r"^blk\.\d+\.(attn_(q|k|v|output|qkv)|ssm_(in|out|f_a|f_b|g_a|g_b|x))\.weight$"
)

_FORMAT_ALIAS = {
    "tq1_58": "tq1_0",
    "littlebit": "littlebit_submoe",
}

_CUSTOM_CLIFF_FORMATS = (
    "nestquant_e8_q2",
    "nestquant_e8_q4",
    "flute_2b",
    "flute_4b",
    "qtip_2b",
)


def is_expert_name(name):
    return EXPERT_RE.match(name) is not None


def _parse_layer_spec(spec):
    """Parse layer list from iterable of ints or range string like '25-44' or '25,27,30-35'."""
    if spec is None:
        return set()
    if isinstance(spec, (list, tuple, set)):
        return {int(x) for x in spec}
    out = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.update(range(int(lo.strip()), int(hi.strip()) + 1))
        else:
            out.add(int(part))
    return out


def _ggml_qtype(name):
    import gguf

    norm = _FORMAT_ALIAS.get(name.lower(), name.lower())
    t = getattr(gguf.GGMLQuantizationType, norm.upper(), None)
    if t is None:
        raise ValueError(f"unknown ggml quant type {name!r}; e.g. q8_0, q6_k, q4_k, q2_k, iq2_xxs, iq2_xs, iq2_s, tq1_0")
    return t


def _qtype_block_size(qtype):
    import gguf

    spec = gguf.GGML_QUANT_SIZES.get(qtype)
    return int(spec[0]) if spec is not None else 32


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


def _quant_block_ok(tensor, qtype):
    """True when tensor's contiguous row length (gguf shape[0]) is divisible by qtype's block size."""
    return int(tensor.shape[0]) % _qtype_block_size(qtype) == 0


def convert(in_path, out_path, bpw, residual=True, dense_out=None, align=8, init_device="auto", log=print):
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
        f = gm.factorize_experts(w, rank, residual=residual, device=init_device)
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
    """Read trained packed factors (LittleBit and/or TQ1_58) from safetensors -> {layer: {'gate_up': ..., 'down': ...}}.

    Supports fused 'gate_up' or separate 'gate'/'up', Sub-MoE K-group `shared.group_ids`, Tequila `tq158.*`,
    optional channel bias `*.lb.bias`, SpQR CSR `*.lb.sparse_*`, and Super-Expert bypass `*.se_ids`/`*.se_weights`.
    """
    from safetensors import safe_open

    with safe_open(path, "np") as f:
        md = f.metadata() or {}
        if "stacks" not in md:
            raise ValueError(f"{path}: missing 'stacks' metadata")
        stacks = json.loads(md["stacks"])
        tq_d_in_map = json.loads(md["tequila_d_in"]) if "tequila_d_in" in md else {}
        all_keys = set(f.keys())
        out = {}
        for name, info in stacks.items():
            m = re.search(r"(?:^|\.)(?:layers|blocks)\.(\d+)\.(?:mlp|ffn)\.experts\.(gate_up|gate|up|down)$", name)
            if not m:
                raise ValueError(f"{path}: unexpected stack name {name!r}")
            layer, kind = int(m.group(1)), m.group(2)
            paths = {}
            is_tq158 = (info.get("format") == "tq158") or (f"{name}.tq158.packed" in all_keys)
            if is_tq158:
                tq_d = {
                    "packed": np.asarray(f.get_tensor(f"{name}.tq158.packed")),
                    "scales": np.asarray(f.get_tensor(f"{name}.tq158.scales")),
                    "d_in": int(tq_d_in_map.get(name, info["d_in"])),
                }
                if f"{name}.tq158.bias" in all_keys:
                    tq_d["bias"] = np.asarray(f.get_tensor(f"{name}.tq158.bias")).astype(np.float32)
                paths["tq158"] = tq_d
            else:
                for p in info["paths"]:
                    d = {leaf: np.asarray(f.get_tensor(f"{name}.{p}.{leaf}")) for leaf in ("u_bits", "v_bits", "h", "g", "l")}
                    paths[p] = d
                if info.get("shared_rank", 0) > 0:
                    sh_d = {
                        leaf: np.asarray(f.get_tensor(f"{name}.shared.{leaf}"))
                        for leaf in ("u_bits", "v_bits", "h", "g", "l", "alpha")
                    }
                    if f"{name}.shared.group_ids" in all_keys:
                        sh_d["group_ids"] = np.asarray(f.get_tensor(f"{name}.shared.group_ids")).astype(np.int32)
                    paths["shared"] = sh_d
            if f"{name}.lb.bias" in all_keys:
                paths["bias"] = np.asarray(f.get_tensor(f"{name}.lb.bias")).astype(np.float32)
            elif f"{name}.bias" in all_keys:
                paths["bias"] = np.asarray(f.get_tensor(f"{name}.bias")).astype(np.float32)
            if f"{name}.se_ids" in all_keys and f"{name}.se_weights" in all_keys:
                paths["se"] = {
                    "se_ids": np.asarray(f.get_tensor(f"{name}.se_ids")).astype(np.int32),
                    "se_weights": np.asarray(f.get_tensor(f"{name}.se_weights")),
                }
            if (
                f"{name}.lb.sparse_row_ptr" in all_keys
                and f"{name}.lb.sparse_col_idx" in all_keys
                and f"{name}.lb.sparse_val" in all_keys
            ):
                paths["sparse"] = {
                    "row_ptr": np.asarray(f.get_tensor(f"{name}.lb.sparse_row_ptr")).astype(np.int32),
                    "col_idx": np.asarray(f.get_tensor(f"{name}.lb.sparse_col_idx")).astype(np.int32),
                    "val": np.asarray(f.get_tensor(f"{name}.lb.sparse_val")),
                }
            out.setdefault(layer, {})[kind] = {"info": info, "paths": paths}
    return out


def _artifact_router_tensors(path):
    """Read optional trained router tensors (`blk.L.ffn_gate_inp.weight`, `blk.L.exp_probs_b.bias`) from safetensors."""
    from safetensors import safe_open

    out = {}
    with safe_open(path, "np") as f:
        for k in f.keys():
            if ROUTER_RE.match(k):
                out[k] = np.asarray(f.get_tensor(k), dtype=np.float32)
    return out


def _split_csr_gate_up(row_ptr, col_idx, val, n_expert, n_ff):
    """Split fused `[E * 2*n_ff + 1]` CSR residual into separate gate `[E*n_ff + 1]` and up `[E*n_ff + 1]` CSRs."""
    rp = np.asarray(row_ptr, dtype=np.int32)
    ci = np.asarray(col_idx, dtype=np.int32)
    vl = np.asarray(val)
    g_rp = [np.zeros((1,), dtype=np.int32)]
    u_rp = [np.zeros((1,), dtype=np.int32)]
    g_ci, g_vl = [], []
    u_ci, u_vl = [], []
    g_off = 0
    u_off = 0
    stride = 2 * n_ff
    for e in range(n_expert):
        r0 = e * stride
        rm = r0 + n_ff
        r1 = r0 + stride
        gp0, gp1 = int(rp[r0]), int(rp[rm])
        up0, up1 = int(rp[rm]), int(rp[r1])
        g_rp.append(rp[r0 + 1: rm + 1] - gp0 + g_off)
        u_rp.append(rp[rm + 1: r1 + 1] - up0 + u_off)
        g_ci.append(ci[gp0:gp1])
        g_vl.append(vl[gp0:gp1])
        u_ci.append(ci[up0:up1])
        u_vl.append(vl[up0:up1])
        g_off += (gp1 - gp0)
        u_off += (up1 - up0)
    gate_sp = {
        "row_ptr": np.ascontiguousarray(np.concatenate(g_rp), dtype=np.int32),
        "col_idx": np.ascontiguousarray(np.concatenate(g_ci) if g_ci else np.zeros((0,), dtype=np.int32), dtype=np.int32),
        "val": np.ascontiguousarray(np.concatenate(g_vl) if g_vl else np.zeros((0,), dtype=np.float16), dtype=np.float16),
    }
    up_sp = {
        "row_ptr": np.ascontiguousarray(np.concatenate(u_rp), dtype=np.int32),
        "col_idx": np.ascontiguousarray(np.concatenate(u_ci) if u_ci else np.zeros((0,), dtype=np.int32), dtype=np.int32),
        "val": np.ascontiguousarray(np.concatenate(u_vl) if u_vl else np.zeros((0,), dtype=np.float16), dtype=np.float16),
    }
    return gate_sp, up_sp


def _write_lb_stack(writer, gguf_base, pack, n_expert, *, bitcos=False, fold_bias=True):
    """Write LittleBit (`pri`/`res`/`shared`), Tequila (`tq158`), OR BITCOS + Tier-2 extras (`bias`, `sparse`, `se`).

    When `fold_bias=True` (default) on a `tq158` stack, any KBVQ `bias` (`lb.bias`) is folded in FP32 into
    `tq158.bias` (or `bitcos.bias` when `bitcos=True`) and redundant `*.lb.bias` is omitted.
    """
    bias_folded = False
    emit_separate_lb_bias = "bias" in pack
    fmt_written = "littlebit"

    if "tq158" in pack:
        import tequila_paretoq as tp

        tq = pack["tq158"]
        tq_bias = tq.get("bias")
        kbvq_bias = pack.get("bias")
        if fold_bias:
            eff_bias = tp.fold_tequila_and_kbvq_bias(tq_bias, kbvq_bias)
            bias_folded = kbvq_bias is not None
            emit_separate_lb_bias = False
        else:
            eff_bias = np.ascontiguousarray(tq_bias, dtype=np.float32) if tq_bias is not None else None

        if bitcos:
            trits = tp.unpack_5trits_rows(tq["packed"], int(tq["d_in"]))
            bundle = tp.export_bitcos_tensors(trits, tq["scales"], gguf_base, bias=eff_bias)
            tp.write_bitcos_to_gguf_writer(writer, bundle["tensors"], bundle["d_in_map"], set_enabled=True)
            fmt_written = "bitcos"
        else:
            pk = np.ascontiguousarray(tq["packed"])
            pk_i8 = pk.view(np.int8) if pk.dtype == np.uint8 else pk.astype(np.int8, copy=False)
            writer.add_tensor(f"{gguf_base}.tq158.packed", pk_i8)
            writer.add_tensor(f"{gguf_base}.tq158.scales", np.ascontiguousarray(tq["scales"], dtype=np.float16))
            if eff_bias is not None and not bool(np.all(eff_bias == 0.0)):
                writer.add_tensor(f"{gguf_base}.tq158.bias", np.ascontiguousarray(eff_bias, dtype=np.float32))
            writer.add_uint32(f"tequila.{gguf_base}.d_in", int(tq["d_in"]))
            fmt_written = "tq158"
    else:
        for pname, prefix in (("pri", "lb"), ("res", "lb_res"), ("shared", "lb_shared")):
            if pname not in pack:
                continue
            p = pack[pname]
            base = f"{gguf_base}.{prefix}"
            writer.add_tensor(f"{base}.u_sign", np.ascontiguousarray(p["u_bits"]).astype(np.int8))
            writer.add_tensor(f"{base}.v_sign", np.ascontiguousarray(p["v_bits"]).astype(np.int8))
            writer.add_tensor(f"{base}.h", np.ascontiguousarray(p["h"]).astype(np.float16))
            writer.add_tensor(f"{base}.g", np.ascontiguousarray(p["g"]).astype(np.float16))
            writer.add_tensor(f"{base}.l", np.ascontiguousarray(p["l"]).astype(np.float16))
            if pname == "shared":
                if "alpha" in p:
                    writer.add_tensor(f"{base}.alpha", np.ascontiguousarray(p["alpha"]).astype(np.float32))
                if "group_ids" in p:
                    writer.add_tensor(f"{base}.group_ids", np.ascontiguousarray(p["group_ids"]).astype(np.int32))
        rank = int(pack["pri"]["l"].shape[-1])
        writer.add_uint32(f"littlebit.{gguf_base}.rank", rank)
        writer.add_bool(f"littlebit.{gguf_base}.residual", "res" in pack)
        writer.add_uint32(f"littlebit.{gguf_base}.n_expert", int(n_expert))
        if "shared" in pack:
            sh_l = pack["shared"]["l"]
            writer.add_uint32(f"littlebit.{gguf_base}.shared_rank", int(sh_l.shape[-1]))
            if sh_l.ndim == 2 or "group_ids" in pack["shared"]:
                sh_groups = int(sh_l.shape[0]) if sh_l.ndim == 2 else 1
                writer.add_uint32(f"littlebit.{gguf_base}.shared_groups", sh_groups)

    if emit_separate_lb_bias:
        writer.add_tensor(f"{gguf_base}.lb.bias", np.ascontiguousarray(pack["bias"], dtype=np.float32))
    if "sparse" in pack:
        sp = pack["sparse"]
        writer.add_tensor(f"{gguf_base}.lb.sparse_row_ptr", np.ascontiguousarray(sp["row_ptr"], dtype=np.int32))
        writer.add_tensor(f"{gguf_base}.lb.sparse_col_idx", np.ascontiguousarray(sp["col_idx"], dtype=np.int32))
        writer.add_tensor(f"{gguf_base}.lb.sparse_val", np.ascontiguousarray(sp["val"], dtype=np.float16))
    if "se" in pack and len(pack["se"]["se_ids"]) > 0:
        se = pack["se"]
        writer.add_tensor(f"{gguf_base}.se_ids", np.ascontiguousarray(se["se_ids"], dtype=np.int32))
        writer.add_tensor(f"{gguf_base}.se_weights", np.ascontiguousarray(se["se_weights"], dtype=np.float16))
        writer.add_uint32(f"littlebit.{gguf_base}.n_super_experts", int(len(se["se_ids"])))
    return {"format": fmt_written, "bias_folded": bias_folded}


def _split_gate_up(pack):
    """Split fused gate_up factor pack (LittleBit or TQ1_58, d_out = 2*n_ff) into separate gate and up packs."""
    def split(d, is_shared=False):
        u = d["u_bits"]
        h = d["h"]
        if is_shared and u.ndim == 2:
            n_ff = u.shape[0] // 2
            g = {"u_bits": np.ascontiguousarray(u[:n_ff]), "v_bits": d["v_bits"], "h": np.ascontiguousarray(h[:n_ff]), "g": d["g"], "l": d["l"]}
            u_p = {"u_bits": np.ascontiguousarray(u[n_ff:]), "v_bits": d["v_bits"], "h": np.ascontiguousarray(h[n_ff:]), "g": d["g"], "l": d["l"]}
            if "alpha" in d:
                g["alpha"] = d["alpha"]
                u_p["alpha"] = d["alpha"]
            if "group_ids" in d:
                g["group_ids"] = d["group_ids"]
                u_p["group_ids"] = d["group_ids"]
            return g, u_p, n_ff
        n_ff = u.shape[1] // 2
        g = {"u_bits": np.ascontiguousarray(u[:, :n_ff]), "v_bits": d["v_bits"], "h": np.ascontiguousarray(h[:, :n_ff]), "g": d["g"], "l": d["l"]}
        u_p = {"u_bits": np.ascontiguousarray(u[:, n_ff:]), "v_bits": d["v_bits"], "h": np.ascontiguousarray(h[:, n_ff:]), "g": d["g"], "l": d["l"]}
        if is_shared:
            if "alpha" in d:
                g["alpha"] = d["alpha"]
                u_p["alpha"] = d["alpha"]
            if "group_ids" in d:
                g["group_ids"] = d["group_ids"]
                u_p["group_ids"] = d["group_ids"]
        return g, u_p, n_ff

    gate, up = {}, {}
    n_ff = int(pack["info"]["d_out"]) // 2 if "info" in pack and "d_out" in pack["info"] else 0
    n_expert = int(pack["info"]["experts"]) if "info" in pack and "experts" in pack["info"] else 0
    for p, d in pack["paths"].items():
        if p == "tq158":
            pk = np.asarray(d["packed"])
            sc = np.asarray(d["scales"])
            half = pk.shape[1] // 2
            n_ff = half
            n_expert = pk.shape[0]
            g_tq = {"packed": np.ascontiguousarray(pk[:, :half, :]), "scales": np.ascontiguousarray(sc[:, :half]), "d_in": d["d_in"]}
            u_tq = {"packed": np.ascontiguousarray(pk[:, half:, :]), "scales": np.ascontiguousarray(sc[:, half:]), "d_in": d["d_in"]}
            if "bias" in d and d["bias"] is not None:
                b = np.asarray(d["bias"])
                g_tq["bias"] = np.ascontiguousarray(b[:, :half])
                u_tq["bias"] = np.ascontiguousarray(b[:, half:])
            gate["tq158"] = g_tq
            up["tq158"] = u_tq
            continue
        if p == "bias":
            b = np.asarray(d)
            if b.ndim == 2:
                half = b.shape[1] // 2
                gate["bias"] = np.ascontiguousarray(b[:, :half])
                up["bias"] = np.ascontiguousarray(b[:, half:])
            else:
                half = b.shape[0] // 2
                gate["bias"] = np.ascontiguousarray(b[:half])
                up["bias"] = np.ascontiguousarray(b[half:])
            continue
        if p == "se":
            w_se = np.asarray(d["se_weights"])
            half = w_se.shape[1] // 2
            gate["se"] = {"se_ids": d["se_ids"], "se_weights": np.ascontiguousarray(w_se[:, :half])}
            up["se"] = {"se_ids": d["se_ids"], "se_weights": np.ascontiguousarray(w_se[:, half:])}
            continue
        if p == "sparse":
            g_sp, u_sp = _split_csr_gate_up(d["row_ptr"], d["col_idx"], d["val"], n_expert, n_ff)
            gate["sparse"] = g_sp
            up["sparse"] = u_sp
            continue
        g_d, u_d, n_ff_p = split(d, is_shared=(p == "shared"))
        if p == "pri" or n_ff == 0:
            n_ff = n_ff_p
        gate[p] = g_d
        up[p] = u_d
    return gate, up, n_ff


def _should_requant_dense(name, tensor, qtype):
    """True when --dense-type should re-quantize a non-expert 2D dense weight (not norms, biases, mHC, routers, convs, SSM scalars)."""
    if qtype is None or len(tensor.shape) != 2:
        return False
    if _KEEP_DENSE_RE.search(name):
        return False
    # ggml block quant requires ne[0] (the contiguous row length, t.shape[0] in gguf order) divisible by qtype's block size
    return _quant_block_ok(tensor, qtype)


def _should_requant_gdn(name, tensor, gdn_qtype):
    """True when --gdn-type should re-quantize a GDN/KDA 2D dense projection (keeping norms, routers, mHC, recurrent state intact)."""
    if gdn_qtype is None or len(tensor.shape) != 2:
        return False
    if _KEEP_DENSE_RE.search(name):
        return False
    if _GDN_DENSE_RE.match(name) is None:
        return False
    if int(tensor.shape[0]) % _qtype_block_size(gdn_qtype) != 0:
        return False
    return True


def _resolve_hybrid_layer_formats(hybrid_plan, cliff_layers, cliff_type):
    """Resolve per-layer format overrides -> {layer_idx: format_str}."""
    plan = {}
    if hybrid_plan is not None:
        if isinstance(hybrid_plan, dict):
            src = hybrid_plan["layers"] if ("layers" in hybrid_plan and isinstance(hybrid_plan["layers"], dict)) else hybrid_plan
            plan = {int(k): str(v).lower() for k, v in src.items()}
        else:
            import hybrid_evopress as he
            plan = he.load_hybrid_plan(hybrid_plan)
    if cliff_layers is not None:
        ctype = (cliff_type or "iq2_xxs").lower()
        for L in _parse_layer_spec(cliff_layers):
            plan[int(L)] = ctype
    return plan


def _apply_optional_overlays(stacks, bias_correction=None, super_experts=None):
    """Attach optional external channel bias (`*.lb.bias`) and Super-Expert (`*.se_ids`/`*.se_weights`) overlays."""
    from safetensors import safe_open

    if bias_correction is not None:
        if isinstance(bias_correction, dict):
            for L, kd in bias_correction.items():
                if int(L) in stacks:
                    for kind, arr in kd.items():
                        if kind in stacks[int(L)]:
                            stacks[int(L)][kind]["paths"]["bias"] = np.asarray(arr, dtype=np.float32)
        else:
            with safe_open(str(bias_correction), "np") as f:
                for k in f.keys():
                    m = re.search(r"(?:layers|blk)\.(\d+)\.(?:mlp\.experts\.)?(?:ffn_)?(gate_up|gate|up|down)", k)
                    if m and int(m.group(1)) in stacks and m.group(2) in stacks[int(m.group(1))]:
                        stacks[int(m.group(1))][m.group(2)]["paths"]["bias"] = np.asarray(f.get_tensor(k), dtype=np.float32)

    if super_experts is not None:
        if isinstance(super_experts, dict):
            for L, kd in super_experts.items():
                if int(L) in stacks:
                    for kind, se_d in kd.items():
                        if kind in stacks[int(L)]:
                            stacks[int(L)][kind]["paths"]["se"] = {
                                "se_ids": np.asarray(se_d["se_ids"], dtype=np.int32),
                                "se_weights": np.asarray(se_d["se_weights"]),
                            }
        else:
            with safe_open(str(super_experts), "np") as f:
                keys = set(f.keys())
                for k in sorted(keys):
                    if not k.endswith(".se_ids"):
                        continue
                    stem = k[:-len(".se_ids")]
                    if f"{stem}.se_weights" not in keys:
                        continue
                    m = re.search(r"(?:layers|blk)\.(\d+)\.(?:mlp\.experts\.)?(?:ffn_)?(gate_up|gate|up|down)", stem)
                    if m and int(m.group(1)) in stacks and m.group(2) in stacks[int(m.group(1))]:
                        stacks[int(m.group(1))][m.group(2)]["paths"]["se"] = {
                            "se_ids": np.asarray(f.get_tensor(k), dtype=np.int32),
                            "se_weights": np.asarray(f.get_tensor(f"{stem}.se_weights")),
                        }


def repack(
    artifact,
    teacher_gguf,
    out_path,
    dense_type=None,
    rco_mask=None,
    hybrid_plan=None,
    cliff_layers=None,
    cliff_type=None,
    cliff_format=None,
    cliff_teacher=None,
    svdquant_rank=0,
    cliff_group_size=128,
    gdn_type=None,
    routers=None,
    bias_correction=None,
    super_experts=None,
    bitcos=False,
    fold_bias=True,
    log=print,
):
    """Combine a trained GLM-5.3 LittleBit/Sub-MoE artifact with a glm-dsa teacher GGUF into a runnable GGUF.

    Supports:
      - Sub-MoE K-group shared bases (`*.lb_shared.group_ids`, `littlebit.*.shared_groups`)
      - Per-layer hybrid quantization (`hybrid_plan` JSON/dict or `cliff_layers` + `cliff_format`/`cliff_type`),
        emitting LittleBit/Sub-MoE on easy layers and `IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`Q2_K`/`TQ1_0`,
        or native `nestquant_e8_q2`/`nestquant_e8_q4`/`flute_2b`/`flute_4b`/`qtip_2b` (+ optional `--svdquant-rank`)
        on cliff layers
      - Optional `--gdn-type q4_k|q6_k` quantization of GDN/KDA 2D dense projections while keeping
        norms, routers, mHC, DSA indexer, and recurrent-state tensors intact
      - Optional Stage-2 trained routers, channel-wise affine bias correction (`*.lb.bias`),
        and Super-Expert bypass (`*.se_ids`, `*.se_weights`)
    """
    import gguf

    eff_cliff_type = cliff_format if cliff_format is not None else cliff_type
    stacks = _artifact_layer_stacks(artifact)
    _apply_optional_overlays(stacks, bias_correction=bias_correction, super_experts=super_experts)
    trained_routers = _artifact_router_tensors(artifact)
    if routers:
        trained_routers.update(_artifact_router_tensors(routers))

    layer_formats = _resolve_hybrid_layer_formats(hybrid_plan, cliff_layers, eff_cliff_type)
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

    cliff_tensors = {}
    if cliff_teacher:
        c_reader = gguf.GGUFReader(cliff_teacher)
        cliff_tensors = {ct.name: ct for ct in c_reader.tensors}

    writer = gguf.GGUFWriter(out_path, arch)
    skip_kv_prefixes = ("GGUF.", "general.architecture", "littlebit.", "tequila.", "bitcos.")
    if n_kept_rco is not None:
        for field in reader.fields.values():
            if field.name == f"{arch}.expert_count" or any(field.name.startswith(p) for p in skip_kv_prefixes):
                continue
            val_type = field.types[0]
            sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
            writer.add_key_value(field.name, field.contents(), val_type, sub_type=sub_type)
        writer.add_uint32(f"{arch}.expert_count", n_kept_rco)
        writer.add_bool("littlebit.rco_pruned", True)
    else:
        for field in reader.fields.values():
            if any(field.name.startswith(p) for p in skip_kv_prefixes):
                continue
            val_type = field.types[0]
            sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
            writer.add_key_value(field.name, field.contents(), val_type, sub_type=sub_type)
    writer.add_bool("littlebit.residual", any_res)
    writer.add_string("littlebit.source", "glm53-trained-artifact")
    if dense_type is not None:
        writer.add_string("littlebit.dense_type", dense_type.lower())
    if gdn_type is not None:
        writer.add_string("littlebit.gdn_type", gdn_type.lower())
    if layer_formats:
        writer.add_bool("littlebit.hybrid", True)
        writer.add_string("littlebit.hybrid_plan", json.dumps({str(k): v for k, v in sorted(layer_formats.items())}))
    if int(svdquant_rank) > 0:
        writer.add_uint32("littlebit.svdquant_rank", int(svdquant_rank))

    dense_qtype = _ggml_qtype(dense_type) if dense_type else None
    gdn_qtype = _ggml_qtype(gdn_type) if gdn_type else None
    written_gate_up = set()
    written_layers = set()
    hybrid_layers_emitted = {}
    gdn_quantized_count = 0
    pending_requant = {}
    has_tq158 = False
    has_bitcos = False
    has_lb = False
    folded_bias_stacks = 0

    def _record_write(w_meta):
        nonlocal has_tq158, has_bitcos, has_lb, folded_bias_stacks
        if w_meta["format"] == "bitcos":
            has_bitcos = True
        elif w_meta["format"] == "tq158":
            has_tq158 = True
        else:
            has_lb = True
        if w_meta.get("bias_folded"):
            folded_bias_stacks += 1

    for t in reader.tensors:
        nm = t.name
        if LB_EXPERT_RE.match(nm):
            continue
        m = EXPERT_RE.match(nm)
        if not m:
            if nm in trained_routers:
                w_r = np.ascontiguousarray(trained_routers[nm], dtype=np.float32)
                if rco_keep is not None:
                    rm = ROUTER_RE.match(nm)
                    if rm and int(rm.group(1)) in rco_keep:
                        keep_np = rco_keep[int(rm.group(1))].numpy()
                        if w_r.shape[0] != len(keep_np):
                            w_r = np.ascontiguousarray(w_r[keep_np], dtype=np.float32)
                writer.add_tensor(nm, w_r)
                log(f"{nm}: replaced with Stage-2 trained router {w_r.shape}")
                continue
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
            if _should_requant_gdn(nm, t, gdn_qtype):
                _add_quantized(writer, nm, t, gdn_qtype)
                gdn_quantized_count += 1
                continue
            if _should_requant_dense(nm, t, dense_qtype):
                _add_quantized(writer, nm, t, dense_qtype)
                continue
            writer.add_tensor(nm, t.data, raw_dtype=t.tensor_type)
            continue

        layer, kind = int(m.group(1)), m.group(2)
        fmt = layer_formats.get(layer, "littlebit_submoe")
        fmt_norm = _FORMAT_ALIAS.get(fmt, fmt)

        # Non-LittleBit cliff layer in hybrid plan: emit NestQuant/FLUTE/QTIP, pre-quantized cliff_teacher, or quantize via gguf
        if fmt_norm != "littlebit_submoe":
            if fmt_norm in _CUSTOM_CLIFF_FORMATS:
                import nestquant_flute_export as nfe

                src_t = cliff_tensors.get(nm, t)
                w_f32 = _dequant_to_f32(src_t)
                nfe.quantize_and_write_gguf(
                    writer,
                    nm,
                    w_f32,
                    fmt=fmt_norm,
                    group_size=int(cliff_group_size),
                    svdquant_rank=int(svdquant_rank),
                )
            elif fmt_norm == "teacher":
                writer.add_tensor(nm, t.data, raw_dtype=t.tensor_type)
            elif nm in cliff_tensors:
                ct = cliff_tensors[nm]
                writer.add_tensor(nm, ct.data, raw_dtype=ct.tensor_type)
            else:
                qtype = _ggml_qtype(fmt_norm)
                if t.tensor_type == qtype:
                    writer.add_tensor(nm, t.data, raw_dtype=t.tensor_type)
                elif int(t.shape[0]) % _qtype_block_size(qtype) == 0:
                    try:
                        _add_quantized(writer, nm, t, qtype)
                    except NotImplementedError:
                        writer.add_tensor(nm, t.data, raw_dtype=t.tensor_type)
                        pending_requant[str(layer)] = fmt
                        log(f"{nm}: gguf-py has no direct {fmt.upper()} quantizer; copied teacher tensor (use --cliff-teacher or llama-quantize)")
                else:
                    writer.add_tensor(nm, t.data, raw_dtype=t.tensor_type)
                    pending_requant[str(layer)] = fmt
            hybrid_layers_emitted[layer] = fmt
            written_layers.add(layer)
            log(f"{nm}: hybrid cliff layer emitted as {fmt}" + (f" (svdq_rank={svdquant_rank})" if int(svdquant_rank) > 0 and fmt_norm in _CUSTOM_CLIFF_FORMATS else ""))
            continue

        if layer not in stacks:
            writer.add_tensor(nm, t.data, raw_dtype=t.tensor_type)
            continue
        layer_d = stacks[layer]
        if kind == "down":
            pack = layer_d["down"]
            _record_write(_write_lb_stack(writer, nm, pack["paths"], pack["info"]["experts"], bitcos=bitcos, fold_bias=fold_bias))
            written_layers.add(layer)
            log(f"{nm}: trained down factors, fmt={pack['info'].get('format', 'littlebit')}, rank={pack['info'].get('rank', 0)}, paths={list(pack['paths'])}")
        elif kind in layer_d:
            pack = layer_d[kind]
            _record_write(_write_lb_stack(writer, nm, pack["paths"], pack["info"]["experts"], bitcos=bitcos, fold_bias=fold_bias))
            written_layers.add(layer)
            log(f"{nm}: trained {kind} factors, fmt={pack['info'].get('format', 'littlebit')}, rank={pack['info'].get('rank', 0)}, paths={list(pack['paths'])}")
        else:
            if layer in written_gate_up:
                continue
            gu = layer_d["gate_up"]
            gate, up, _ = _split_gate_up(gu)
            _record_write(_write_lb_stack(writer, f"blk.{layer}.ffn_gate_exps.weight", gate, gu["info"]["experts"], bitcos=bitcos, fold_bias=fold_bias))
            _record_write(_write_lb_stack(writer, f"blk.{layer}.ffn_up_exps.weight", up, gu["info"]["experts"], bitcos=bitcos, fold_bias=fold_bias))
            written_gate_up.add(layer)
            written_layers.add(layer)
            log(f"blk.{layer}: trained gate(+up) factors, fmt={gu['info'].get('format', 'littlebit')}, rank={gu['info'].get('rank', 0)}, paths={list(gu['paths'])}")

    # Support non-expert-only skeleton teacher GGUFs: emit any trained LittleBit layers not present in teacher
    for layer in sorted(stacks.keys()):
        if layer in written_layers:
            continue
        fmt = layer_formats.get(layer, "littlebit_submoe")
        fmt_norm = _FORMAT_ALIAS.get(fmt, fmt)
        if fmt_norm != "littlebit_submoe":
            expected_cnames = [f"blk.{layer}.ffn_{k_ex}_exps.weight" for k_ex in ("gate", "up", "down")]
            missing_cnames = [cn for cn in expected_cnames if cn not in cliff_tensors]
            if missing_cnames:
                raise ValueError(
                    f"Skeleton teacher GGUF lacks expert tensors for hybrid cliff layer {layer} "
                    f"(format={fmt!r}) and --cliff-teacher did not provide {missing_cnames}. "
                    "Pass --cliff-teacher containing these tensors or keep the layer in littlebit_submoe."
                )
            for cname in expected_cnames:
                ct = cliff_tensors[cname]
                if fmt_norm in _CUSTOM_CLIFF_FORMATS:
                    import nestquant_flute_export as nfe

                    nfe.quantize_and_write_gguf(
                        writer,
                        cname,
                        _dequant_to_f32(ct),
                        fmt=fmt_norm,
                        group_size=int(cliff_group_size),
                        svdquant_rank=int(svdquant_rank),
                    )
                else:
                    writer.add_tensor(cname, ct.data, raw_dtype=ct.tensor_type)
            hybrid_layers_emitted[layer] = fmt
            written_layers.add(layer)
            continue
        layer_d = stacks[layer]
        if "gate_up" in layer_d:
            gu = layer_d["gate_up"]
            gate, up, _ = _split_gate_up(gu)
            _record_write(_write_lb_stack(writer, f"blk.{layer}.ffn_gate_exps.weight", gate, gu["info"]["experts"], bitcos=bitcos, fold_bias=fold_bias))
            _record_write(_write_lb_stack(writer, f"blk.{layer}.ffn_up_exps.weight", up, gu["info"]["experts"], bitcos=bitcos, fold_bias=fold_bias))
        else:
            for k in ("gate", "up"):
                pack = layer_d[k]
                _record_write(_write_lb_stack(writer, f"blk.{layer}.ffn_{k}_exps.weight", pack["paths"], pack["info"]["experts"], bitcos=bitcos, fold_bias=fold_bias))
        dn = layer_d["down"]
        _record_write(_write_lb_stack(writer, f"blk.{layer}.ffn_down_exps.weight", dn["paths"], dn["info"]["experts"], bitcos=bitcos, fold_bias=fold_bias))
        written_layers.add(layer)
        log(f"blk.{layer}: appended trained factors (skeleton teacher)")

    if has_tq158:
        writer.add_bool("tequila.enabled", True)
    if has_bitcos and not any("bitcos.enabled" in kd for kd in getattr(writer, "kv_data", [])):
        writer.add_bool("bitcos.enabled", True)
    if has_lb:
        writer.add_bool("littlebit.enabled", True)
    if pending_requant:
        writer.add_string("littlebit.hybrid_pending_requant", json.dumps(pending_requant))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    if len(written_layers) != n_layers and not layer_formats:
        log(f"[warn] wrote {len(written_layers)} trained layers vs {n_layers} in artifact")
    return {
        "layers": len(written_layers),
        "hybrid_cliff_layers": len(hybrid_layers_emitted),
        "gdn_quantized": gdn_quantized_count,
        "has_tq158": has_tq158,
        "has_bitcos": has_bitcos,
        "has_littlebit": has_lb,
        "folded_bias_stacks": folded_bias_stacks,
        "bytes_out": os.path.getsize(out_path),
    }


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
    c.add_argument("--init-device", choices=["cpu", "cuda", "auto"], default="auto",
                   help="Device for Dual-SVID factorization (auto/cuda uses batched GPU SVD via gpu_init.py)")
    rp = sub.add_parser("repack")
    rp.add_argument("--artifact", required=True, help="trained LittleBit artifact.safetensors")
    rp.add_argument("--teacher", required=True, help="glm-dsa teacher GGUF (source of all non-expert tensors)")
    rp.add_argument("--out", required=True)
    rp.add_argument("--dense-type", default=None, help="optional ggml quant type for non-expert 2D dense weights (e.g. q8_0, q6_k)")
    rp.add_argument("--gdn-type", default=None, choices=["q4_k", "q6_k", "q8_0"],
                    help="optional ggml quant type for GDN/KDA 2D dense projections (keeps norms/routers/mHC/recurrent state intact)")
    rp.add_argument("--hybrid-plan", default=None, help="optional per-layer hybrid format plan JSON (from hybrid_evopress.py)")
    rp.add_argument("--cliff-layers", default=None, help="optional cliff layer range/list (e.g. '25-44') to quantize with --cliff-format/--cliff-type")
    rp.add_argument("--cliff-type", "--cliff-format", dest="cliff_type", default=None,
                    choices=["iq2_xxs", "iq2_xs", "iq2_s", "q2_k", "tq1_58", "tq1_0", "q4_k", "q8_0",
                             "nestquant_e8_q2", "nestquant_e8_q4", "flute_2b", "flute_4b", "qtip_2b"],
                    help="quant format for --cliff-layers (default: iq2_xxs when --cliff-layers is set)")
    rp.add_argument("--svdquant-rank", type=int, default=0,
                    help="optional SVDQuant FP16 low-rank outlier branch rank for NestQuant E8 / FLUTE cliff layers")
    rp.add_argument("--cliff-group-size", type=int, default=128,
                    help="group size for NestQuant E8 / FLUTE / QTIP cliff layers (default: 128)")
    rp.add_argument("--cliff-teacher", default=None, help="optional imatrix-quantized GGUF providing cliff-layer expert tensors verbatim")
    rp.add_argument("--routers", default=None, help="optional Stage-2 trained routers .safetensors override")
    rp.add_argument("--bias-correction", default=None, help="optional channel-wise affine bias correction .safetensors")
    rp.add_argument("--super-experts", default=None, help="optional Super-Expert bypass .safetensors (*.se_ids, *.se_weights)")
    rp.add_argument("--rco-mask", default=None, help="optional RCO expert prune mask (.pt) to slice routers and update expert_count")
    rp.add_argument("--bitcos", action="store_true", help="re-pack TQ1_58 stacks into native BITCOS (~1.48 bpw) GGUF tensors")
    rp.add_argument("--no-fold-bias", dest="fold_bias", action="store_false", default=True,
                    help="disable folding KBVQ lb.bias into tq158.bias / bitcos.bias")
    b = sub.add_parser("budget")
    b.add_argument("--d-out", type=int, required=True)
    b.add_argument("--d-in", type=int, required=True)
    b.add_argument("--experts", type=int, required=True)
    b.add_argument("--bpw", type=float, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "convert":
        if a.workers:
            os.environ["LB_WORKERS"] = str(a.workers)
        st = convert(a.src, a.out, a.bpw, residual=a.residual, dense_out=a.dense_out, align=a.align, init_device=a.init_device)
        print(f"wrote {a.out}: {st['n_stacks']} expert stacks, {st['n_copied']} tensors copied, "
              f"{st['bytes_in']/1e9:.1f}GB -> {st['bytes_out']/1e9:.1f}GB", flush=True)
    elif a.cmd == "repack":
        st = repack(
            a.artifact, a.teacher, a.out,
            dense_type=a.dense_type, rco_mask=a.rco_mask,
            hybrid_plan=a.hybrid_plan, cliff_layers=a.cliff_layers,
            cliff_type=a.cliff_type, cliff_teacher=a.cliff_teacher,
            svdquant_rank=a.svdquant_rank, cliff_group_size=a.cliff_group_size,
            gdn_type=a.gdn_type, routers=a.routers,
            bias_correction=a.bias_correction, super_experts=a.super_experts,
            bitcos=a.bitcos, fold_bias=a.fold_bias,
        )
        print(f"wrote {a.out}: {st['layers']} layers (cliff={st['hybrid_cliff_layers']}, gdn_q={st['gdn_quantized']}), "
              f"{st['bytes_out']/1e9:.1f}GB", flush=True)
    elif a.cmd == "budget":
        print(gm.budget(a.d_out, a.d_in, a.experts, a.bpw))


if __name__ == "__main__":
    main()
