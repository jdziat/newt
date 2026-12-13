#!/usr/bin/env python3
"""LittleBit for MoE expert stacks (IBM Granite 3.x MoE, Hugging Face GraniteMoeForCausalLM, ggml arch `granitemoe`).

The dense converter (convert_gguf.py) factorizes 2D linears. Granite MoE stores each layer's experts as three stacked 3D
tensors (ggml names, from convert_hf_to_gguf.py): `blk.N.ffn_gate_exps.weight`, `ffn_up_exps`, `ffn_down_exps`, numpy shape
[n_expert, d_out, d_in]. This module factorizes every expert of a stack with its OWN factors (U, V, h, g, l, plus the residual
path) and writes the stack in the layout documented in docs/littlebit/format.md ("Expert stacks"): the per-linear tensors of the
2D format with a trailing expert dimension, read by GGML_OP_LITTLEBIT_MUL_MAT_ID. The router (`ffn_gate_inp`), norms and
embeddings stay dense, as before.

Stacked factor dict (the littlebit.factorize layout with a leading expert axis):
    u_sign [E, d_out, r] int8 +-1, v_sign [E, d_in, r], h [E, d_out], g [E, d_in], l [E, r]  (+ "res" with the same keys)

    granite_moe.py convert --in granite-f16.gguf --out granite-lb.gguf --bpw 1.0 [--dense-out recon.gguf]
    granite_moe.py budget  --d-out 512 --d-in 1024 --experts 32 --bpw 1.0
"""
import argparse
import concurrent.futures
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import littlebit as lb  # noqa: E402

EXPERT_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
# the 2D linears of a granitemoe block: attention only (the MLP of every layer is the expert stack)
LINEAR_RE = re.compile(r"^blk\.\d+\.(attn_q|attn_k|attn_v|attn_output|ffn_gate|ffn_up|ffn_down)\.weight$")


def is_expert_name(name):
    return EXPERT_RE.match(name) is not None


# ------------------------------------------------------------------------------------------------ budget


def expert_rank(bpw, d_out, d_in, residual=True):
    """Rank of ONE expert at `bpw` bits per weight of that expert (littlebit.rank_for_bpw on the expert's own shape)."""
    return lb.rank_for_bpw(bpw, d_out, d_in, residual=residual)


def budget(d_out, d_in, n_expert, bpw, residual=True):
    """Bit budget of an expert stack under the two designs compared in docs/littlebit/granite-moe-littlebit.md.

    per_expert: every expert has its own U, V, h, g, l (+ residual path); rank from the expert's own shape.
    shared_in:  the experts of a stack share V, g and l (the input side) and keep U and h per expert, which is a single LittleBit
                linear of shape (n_expert * d_out) x d_in whose row blocks are the experts; rank from that shape.
    Both are sized to the same bits per weight; the numbers are exact bit counts of the stored tensors (F16 scales, 1-bit signs).
    """
    r_e = expert_rank(bpw, d_out, d_in, residual)
    bits_e = lb.total_bits(r_e, d_out, d_in, residual) * n_expert
    r_s = lb.rank_for_bpw(bpw, n_expert * d_out, d_in, residual=residual)
    bits_s = lb.total_bits(r_s, n_expert * d_out, d_in, residual)
    w = n_expert * d_out * d_in
    return {
        "weights": w,
        "per_expert": {"rank": r_e, "bits": bits_e, "bpw": bits_e / w, "bytes": bits_e / 8},
        "shared_in": {"rank": r_s, "bits": bits_s, "bpw": bits_s / w, "bytes": bits_s / 8},
    }


# ------------------------------------------------------------------------------------------------ factorize


def factorize_experts(w, rank, residual=True, latent=False, workers=None, device="cpu"):
    """Factorize every expert of w [E, d_out, d_in] separately (littlebit.factorize per slice) and stack the results.

    Pass `device="cuda"` or `device="auto"` (or set `LB_INIT_DEVICE=cuda`) to use the pure-GPU batched
    Dual-SVID factorizer (`gpu_init.factorize_experts_gpu`, ~50x faster on large MoE stacks).
    """
    dev_env = os.environ.get("LB_INIT_DEVICE", "").strip().lower()
    use_dev = dev_env if (device == "cpu" and dev_env in ("cuda", "auto")) else device
    if use_dev in ("cuda", "auto"):
        import torch
        if use_dev == "cuda" or torch.cuda.is_available():
            import gpu_init
            return gpu_init.factorize_experts_gpu(w, rank, residual=residual, latent=latent, device="cuda")
    w = np.asarray(w, dtype=np.float32)
    if w.ndim != 3:
        raise ValueError(f"expert stack must be [E, d_out, d_in], got {w.shape}")
    workers = workers or min(w.shape[0], os.cpu_count() or 1, 16)
    if workers > 1:  # numpy releases the GIL inside LAPACK, so threads scale
        with concurrent.futures.ThreadPoolExecutor(workers) as ex:
            per = list(ex.map(lambda e: lb.factorize(w[e], rank, residual=residual, latent=latent), range(w.shape[0])))
    else:
        per = [lb.factorize(w[e], rank, residual=residual, latent=latent) for e in range(w.shape[0])]
    return stack_factors(per)


def stack_factors(per_expert):
    """[factors of expert 0, factors of expert 1, ...] -> stacked factors dict."""
    out = {}
    for k in per_expert[0]:
        if k == "res":
            out["res"] = stack_factors([f["res"] for f in per_expert])
        else:
            out[k] = np.stack([f[k] for f in per_expert])
    return out


def expert_slice(f, e):
    """Factors of expert e of a stacked dict, in the littlebit.factorize layout."""
    out = {k: v[e] for k, v in f.items() if k != "res"}
    if "res" in f:
        out["res"] = expert_slice(f["res"], e)
    return out


def dense_from_stack(f, residual=True):
    """Dense float32 reconstruction [E, d_out, d_in] of a stacked factors dict (each expert from its own factors)."""
    n = f["l"].shape[0]
    return np.stack([lb.dense_from_factors(expert_slice(f, e), residual=residual) for e in range(n)])


# ------------------------------------------------------------------------------------------------ GGUF


def add_expert_stack_to_writer(writer, name, f, n_expert, d_out, d_in):
    """Write one expert stack: `<name>.lb.{u_sign,v_sign,h,g,l}` (and `.lb_res.*`) with numpy shape [E, ...], i.e. a trailing
    ggml dimension of n_expert (docs/littlebit/format.md)."""
    paths = [("lb", f)]
    if "res" in f:
        paths.append(("lb_res", f["res"]))
    for prefix, p in paths:
        r = p["l"].shape[1]
        base = f"{name}.{prefix}"
        assert p["u_sign"].shape == (n_expert, d_out, r) and p["v_sign"].shape == (n_expert, d_in, r), (name, p["u_sign"].shape)
        pack = lambda s: np.stack([lb.pack_signs(s[e]) for e in range(n_expert)]).view(np.int8)  # noqa: E731
        writer.add_tensor(f"{base}.u_sign", pack(p["u_sign"]))
        writer.add_tensor(f"{base}.v_sign", pack(p["v_sign"]))
        writer.add_tensor(f"{base}.h", p["h"].astype(np.float16))
        writer.add_tensor(f"{base}.g", p["g"].astype(np.float16))
        writer.add_tensor(f"{base}.l", p["l"].astype(np.float16))
    writer.add_uint32(f"littlebit.{name}.rank", int(f["l"].shape[1]))
    writer.add_bool(f"littlebit.{name}.residual", "res" in f)
    writer.add_uint32(f"littlebit.{name}.n_expert", int(n_expert))


def convert(in_path, out_path, bpw, residual=True, dense_out=None, factors_for=None, log=print):
    """Dense granitemoe GGUF -> LittleBit GGUF with expert stacks. Same contract as convert_gguf.convert (attention linears are
    factorized as 2D linears, expert stacks per expert, everything else is copied). `factors_for(name)` may return trained
    factors (2D layout for linears, stacked layout for expert stacks) instead of a fresh Dual-SVID."""
    import gguf

    from convert_gguf import _copy_kv, _dequantize

    reader = gguf.GGUFReader(in_path)
    arch = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    writer = gguf.GGUFWriter(out_path, arch)
    dense_writer = gguf.GGUFWriter(dense_out, arch) if dense_out else None
    for w in (writer, dense_writer):
        if w is not None:
            _copy_kv(reader, w)
    writer.add_float32("littlebit.bpw", float(bpw))
    writer.add_bool("littlebit.residual", bool(residual))

    stats = {"n_factored": 0, "n_stacks": 0, "rel_err": {}, "bytes_in": 0}
    t0 = time.time()
    for t in reader.tensors:
        stats["bytes_in"] += int(t.n_bytes)
        shape = tuple(int(x) for x in reversed(t.shape))  # numpy order [(E,) d_out, d_in]
        stack = is_expert_name(t.name) and len(shape) == 3
        linear = LINEAR_RE.match(t.name) is not None and len(shape) == 2
        if not (stack or linear):
            writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
            if dense_writer is not None:
                dense_writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
            continue
        w = _dequantize(t).reshape(shape)
        f = factors_for(t.name) if factors_for else None
        if stack:
            n_e, d_out, d_in = shape
            if f is None:
                f = factorize_experts(w, expert_rank(bpw, d_out, d_in, residual), residual=residual)
            add_expert_stack_to_writer(writer, t.name, f, n_e, d_out, d_in)
            recon = dense_from_stack(f, residual=residual)
            stats["n_stacks"] += 1
        else:
            d_out, d_in = shape
            if f is None:
                f = lb.factorize(w, lb.rank_for_bpw(bpw, d_out, d_in, residual=residual), residual=residual)
            lb.add_linear_to_writer(writer, t.name, f, d_out, d_in)
            recon = lb.dense_from_factors(f, residual=residual)
        # per-expert relative error, averaged (a stack is judged by its typical expert, not by the largest tensor)
        wf = w.reshape(-1, *shape[-2:]).astype(np.float64)
        rf = recon.reshape(-1, *shape[-2:]).astype(np.float64)
        err = float(np.mean(np.linalg.norm((wf - rf).reshape(len(wf), -1), axis=1) /
                            np.maximum(np.linalg.norm(wf.reshape(len(wf), -1), axis=1), 1e-30)))
        stats["rel_err"][t.name] = err
        stats["n_factored"] += 1
        if dense_writer is not None:
            dense_writer.add_tensor(t.name, recon.astype(np.float32))
        log(f"{t.name}: {'x'.join(map(str, shape))} rank {f['l'].shape[-1]} mean rel err {err:.3f} ({time.time() - t0:.0f}s)")

    for w in (writer, dense_writer):
        if w is None:
            continue
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
    stats["bytes_out"] = os.path.getsize(out_path)
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--in", dest="src", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--bpw", type=float, required=True)
    c.add_argument("--no-residual", action="store_true")
    c.add_argument("--dense-out")
    c.add_argument("--teacher-bits", type=int, choices=[4, 8, 16, 32], default=None,
                   help="Dual-SVID from the teacher at this precision (4 / 8: a Q4_0 / Q8_0 round trip of the weights first)")
    c.add_argument("--rank-align", type=int, default=1, help="round every rank down to a multiple of this (8: no padding bits)")
    b = sub.add_parser("budget")
    b.add_argument("--d-out", type=int, required=True)
    b.add_argument("--d-in", type=int, required=True)
    b.add_argument("--experts", type=int, required=True)
    b.add_argument("--bpw", type=float, default=1.0)
    b.add_argument("--no-residual", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "budget":
        print(budget(args.d_out, args.d_in, args.experts, args.bpw, not args.no_residual))
        return
    from convert_gguf import teacher_precision

    lb.set_default_align(args.rank_align)
    with teacher_precision(args.teacher_bits):
        st = convert(args.src, args.out, args.bpw, residual=not args.no_residual, dense_out=args.dense_out)
    errs = list(st["rel_err"].values())
    print(f"factorized {st['n_factored']} tensors ({st['n_stacks']} expert stacks), mean rel err {np.mean(errs):.3f}; "
          f"{st['bytes_in'] / 2**20:.1f} MiB -> {st['bytes_out'] / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
