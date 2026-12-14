#!/usr/bin/env python3
"""Latent factors for the native QAT trainer (tools/lbqat, src/llama-lbqat-train.h).

The native trainer starts from F32 latents and scales in a GGUF (`<linear>.weight.<pri|res>_<u|v|h|g|l>`, the
PyTorch [d_out, r] row-major bytes of qat.py's LBLinear parameters, i.e. ggml ne [r, d_out]). Two ways to make one:

  init          Dual-SVID of a dense GGUF, exactly the init `qat.py train` makes (LBLinear.from_dense; the same code as
                convert_gguf.py). Both trainers start from the SAME file in the quality gate, so the init is not a variable.
  from-factors  the factors.pt of a `qat.py train` run (its init at step 0 or any later checkpoint).
  to-factors    the other direction: a native checkpoint (.gguf) to a factors.pt, so qat.py evaluate / export read a native run.

  python3 export_latents.py init --dense-gguf f16.gguf --bpw 1.0 [--no-residual] [--teacher-bits 8] --out latents.gguf
  python3 export_latents.py from-factors factors.pt --out latents.gguf
  python3 export_latents.py to-factors ckpt.gguf --out factors.pt
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

NAMES = ("u", "v", "h", "g", "l")


def write_latents(table, out, bpw, residual, step=0):
    from gguf import GGUFWriter

    w = GGUFWriter(out, "lbqat")
    for lin, sd in sorted(table.items()):
        for k, v in sd.items():  # k = pri_u, res_h, ...
            w.add_tensor(f"{lin}.{k}", np.ascontiguousarray(v.detach().cpu().numpy() if hasattr(v, "detach") else v, dtype=np.float32))
    w.add_float32("lbqat.bpw", float(bpw))
    w.add_bool("lbqat.residual", bool(residual))
    w.add_uint64("lbqat.step", int(step))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def cmd_init(a):
    import re
    import convert_gguf
    import gsq_rco as gr
    import littlebit as lb
    import qat

    if a.teacher_bits in (4, 8):
        convert_gguf._TEACHER_BITS = a.teacher_bits
    dense = qat._read_dense_linears(a.dense_gguf)
    residual = not a.no_residual
    bpw_sched = gr.load_bpw_schedule(a.bpw_schedule) if a.bpw_schedule else None
    table = {}
    used_bpws = []
    for name, w in sorted(dense.items()):
        m_l = re.match(r"^blk\.(\d+)\.", name)
        l_idx = int(m_l.group(1)) if m_l else None
        layer_bpw = bpw_sched.get(l_idx, a.bpw) if (bpw_sched and l_idx is not None) else a.bpw
        used_bpws.append(layer_bpw)
        r = lb.rank_for_bpw(layer_bpw, w.shape[0], w.shape[1], residual=residual)
        m = qat.LBLinear.from_dense(w, r, residual=residual, init_device=a.init_device)
        table[name] = {k: v for k, v in m.state_dict().items()}
        print(f"{name}: {w.shape[0]}x{w.shape[1]} bpw {layer_bpw:g} rank {r}", flush=True)
    avg_bpw = (sum(used_bpws) / len(used_bpws)) if (bpw_sched and used_bpws) else a.bpw
    write_latents(table, a.out, avg_bpw, residual)


def cmd_from_factors(a):
    import torch

    ck = torch.load(a.factors, map_location="cpu", weights_only=True)
    meta = ck["meta"]
    if meta.get("act_bits", 16) != 16:
        raise SystemExit("the native trainer has no activation quantization (act_bits 16 only)")
    for n, sd in ck["linears"].items():
        if any(v.ndim == 3 for v in sd.values()):
            raise SystemExit(f"{n}: expert stacks are not supported by the native trainer (dense Qwen3 family only)")
    write_latents(ck["linears"], a.out, meta["bpw"], meta["residual"], meta.get("step", 0))


def cmd_to_factors(a):
    import gguf
    import torch

    rd = gguf.GGUFReader(a.ckpt)
    lin = {}
    for t in rd.tensors:
        if t.name.startswith("opt/"):
            continue
        base, _, k = t.name.rpartition(".")
        if k.split("_")[0] not in ("pri", "res"):
            continue
        lin.setdefault(base, {})[k] = torch.from_numpy(np.array(t.data, dtype=np.float32).reshape(tuple(int(x) for x in reversed(t.shape))))
    f = rd.fields
    bpw = float(f["lbqat.bpw"].contents()) if "lbqat.bpw" in f else 1.0
    step = int(f["lbqat.step"].contents()) if "lbqat.step" in f else 0
    res = any("res_u" in sd for sd in lin.values())
    torch.save({"meta": {"bpw": bpw, "residual": res, "step": step, "act_bits": 16, "teacher_bits": 16}, "linears": lin}, a.out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    i = sp.add_parser("init")
    i.add_argument("--dense-gguf", required=True)
    i.add_argument("--bpw", type=float, default=1.0)
    i.add_argument("--bpw-schedule", default="", help="Optional RCO per-layer mixed-BPW JSON schedule from gsq_rco.py solve-bpw")
    i.add_argument("--no-residual", action="store_true")
    i.add_argument("--teacher-bits", type=int, choices=[4, 8, 16, 32], default=None)
    i.add_argument("--init-device", choices=["cpu", "cuda", "auto"], default="auto",
                   help="Device for Dual-SVID factorization (auto/cuda uses batched GPU SVD via gpu_init.py)")
    i.add_argument("--out", required=True)
    i.set_defaults(fn=cmd_init)
    f = sp.add_parser("from-factors")
    f.add_argument("factors")
    f.add_argument("--out", required=True)
    f.set_defaults(fn=cmd_from_factors)
    t = sp.add_parser("to-factors")
    t.add_argument("ckpt")
    t.add_argument("--out", required=True)
    t.set_defaults(fn=cmd_to_factors)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
