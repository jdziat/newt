#!/usr/bin/env python3
"""Whole-model LittleBit conversion: dense GGUF in, LittleBit GGUF out.

Takes a GGUF written by convert_hf_to_gguf.py (F32, F16, BF16 or a block-quantised type),
factorizes every attention and MLP linear with Dual-SVID plus a residual path (littlebit.py,
format in docs/littlebit/format.md) and copies everything else unchanged: token embeddings,
norms, the output head, and all metadata including the tokenizer. The factors replace the dense
tensor: `blk.0.attn_q.weight` becomes `blk.0.attn_q.weight.lb.{u_sign,v_sign,h,g,l}` and
`blk.0.attn_q.weight.lb_res.*`.

Init only, no QAT: expect a large quality loss (the numbers are a baseline for training).

    convert_gguf.py --in model-f16.gguf --out model-lb.gguf --bpw 1.0
    convert_gguf.py ... --dense-out recon.gguf   # same model with each linear replaced by the
                                                 # dense reconstruction of the SAME factors (F32);
                                                 # the graph-wiring test compares against it
"""
import argparse
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import littlebit as lb  # noqa: E402

# dense 2D linears of a transformer block, in the ggml tensor naming (all architectures that
# build_lora_mm serves). Expert tensors are 3D and are not matched.
DEFAULT_PATTERN = r"^blk\.\d+\.(attn_q|attn_k|attn_v|attn_output|ffn_gate|ffn_up|ffn_down)\.weight$"


_TEACHER_BITS = None  # set by teacher_precision(): 4 / 8 = every dequantized linear goes through a Q4_0 / Q8_0 round trip


class teacher_precision:
    """Context manager: while active, _dequantize (and so the Dual-SVID of convert_gguf.convert, granite_moe.convert and
    the QAT init readers) sees the weights as a Q8_0 (bits 8) / Q4_0 (bits 4) teacher would store them. 16, 32 and None
    leave the weights as they are in the file."""

    def __init__(self, bits):
        if bits not in (None, 4, 8, 16, 32):
            raise ValueError(f"teacher bits must be 4, 8, 16 or 32, got {bits}")
        self.bits = bits

    def __enter__(self):
        global _TEACHER_BITS
        self.prev, _TEACHER_BITS = _TEACHER_BITS, self.bits
        return self

    def __exit__(self, *exc):
        global _TEACHER_BITS
        _TEACHER_BITS = self.prev


def _dequantize(t):
    import gguf

    if t.tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
        w = np.asarray(t.data, dtype=np.float32)
    else:
        w = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32)
    if _TEACHER_BITS in (4, 8):
        import torch
        import teacher as _tp

        shape = tuple(int(x) for x in reversed(t.shape))
        w = _tp.fake_quantize(torch.from_numpy(w.reshape(shape)), _TEACHER_BITS).numpy().reshape(w.shape)
    return w


def _copy_kv(reader, writer):
    import gguf

    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), val_type, sub_type=sub_type)


def convert(in_path, out_path, bpw, residual=True, pattern=DEFAULT_PATTERN, dense_out=None, log=print,
            factors_for=None, rank_align=None, strict_bpw=False, act_bits=16):
    """Returns a dict of statistics (bytes in/out, per-tensor relative error).

    factors_for(name) -> factors dict (littlebit.factorize layout) or None: when given and it returns
    a dict, those factors are written instead of a fresh Dual-SVID. This is how trained (QAT) factors
    are exported with the same layout, metadata and tensor copying as the init-only conversion.
    """
    import gguf

    rx = re.compile(pattern)
    reader = gguf.GGUFReader(in_path)
    arch = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    writer = gguf.GGUFWriter(out_path, arch)
    dense_writer = gguf.GGUFWriter(dense_out, arch) if dense_out else None
    for w in (writer, dense_writer):
        if w is not None:
            _copy_kv(reader, w)
    writer.add_float32("littlebit.bpw", float(bpw))
    writer.add_bool("littlebit.residual", bool(residual))
    if act_bits != 16:  # format minor 1: activation precision of the student (W1Ax); files without the key are A16
        import act_quant

        act_quant.qmax_for(act_bits)
        writer.add_uint32("littlebit.format_minor", 1)
        writer.add_uint32("littlebit.act_bits", int(act_bits))

    stats = {"n_factored": 0, "rel_err": {}, "bytes_in": 0}
    t0 = time.time()
    for t in reader.tensors:
        stats["bytes_in"] += int(t.n_bytes)
        # t.shape is the ggml order [d_in, d_out]; the numpy view of the data is [d_out, d_in]
        shape = tuple(int(x) for x in reversed(t.shape))
        if not rx.match(t.name) or len(shape) != 2:
            writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
            if dense_writer is not None:
                dense_writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
            continue
        w = _dequantize(t).reshape(shape)
        d_out, d_in = w.shape
        f = factors_for(t.name) if factors_for else None
        if f is None:
            if strict_bpw:
                lb.check_bpw(bpw, d_out, d_in, residual, what=t.name)
            r = lb.rank_for_bpw(bpw, d_out, d_in, residual=residual, align=rank_align)
            f = lb.factorize(w, r, residual=residual)
        r = int(f["l"].shape[0])
        lb.add_linear_to_writer(writer, t.name, f, d_out, d_in)
        recon = lb.dense_from_factors(f, residual=residual)
        err = float(np.linalg.norm(w - recon) / max(np.linalg.norm(w), 1e-30))
        stats["rel_err"][t.name] = err
        stats["n_factored"] += 1
        if dense_writer is not None:
            dense_writer.add_tensor(t.name, recon.astype(np.float32))
        log(f"{t.name}: {d_out}x{d_in} rank {r} rel err {err:.3f} ({time.time() - t0:.0f}s)")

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
    ap.add_argument("--in", dest="src", required=True, help="dense GGUF")
    ap.add_argument("--out", required=True, help="LittleBit GGUF")
    ap.add_argument("--bpw", type=float, required=True, help="target bits per weight of each factored linear")
    ap.add_argument("--no-residual", action="store_true")
    ap.add_argument("--pattern", default=DEFAULT_PATTERN, help="regex of the tensors to factorize")
    ap.add_argument("--teacher-bits", type=int, choices=[4, 8, 16, 32], default=None,
                    help="initialise from the teacher at this precision: 4 / 8 = a Q4_0 / Q8_0 round trip of the weights first")
    ap.add_argument("--act-bits", type=int, choices=[4, 6, 8, 16], default=16,
                    help="record the student activation precision (W1Ax) in the GGUF; the runtime then rounds the activations")
    ap.add_argument("--rank-align", type=int, default=1,
                    help="round every rank down to a multiple of this (8 = no padding bits in the packed signs)")
    ap.add_argument("--allow-rank1-overshoot", action="store_true",
                    help="do not reject a --bpw below the minimum of a linear (rank is clamped to 1 and the file exceeds the target)")
    ap.add_argument("--dense-out", help="also write the dense reconstruction of the same factors (F32)")
    args = ap.parse_args(argv)
    with teacher_precision(args.teacher_bits):
        st = convert(args.src, args.out, args.bpw, residual=not args.no_residual, pattern=args.pattern,
                     dense_out=args.dense_out, rank_align=args.rank_align, strict_bpw=not args.allow_rank1_overshoot,
                     act_bits=args.act_bits)
    errs = list(st["rel_err"].values())
    print(f"factorized {st['n_factored']} linears, mean rel err {np.mean(errs):.3f}; "
          f"{st['bytes_in'] / 2**20:.1f} MiB -> {st['bytes_out'] / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
