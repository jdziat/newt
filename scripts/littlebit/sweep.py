#!/usr/bin/env python3
"""Train / evaluate several student bits-per-weight from one teacher.

    sweep.py --hf DIR --teacher-bits 8 --dense-gguf f16.gguf --text train.txt --val-text valid.txt --out runs/ \
             --bpw 1.0 0.7 0.55 0.3 --steps 1500 [--export] [-- extra qat.py train args]

Runs `qat.py train` once per bpw (sequentially, same teacher options, same seed) into <out>/bpw<X>/ and writes
<out>/sweep.json and sweep.csv: final val perplexity, exported file size, achieved bits per weight of the factored
linears (formula and stored), teacher resident bytes, peak training memory. `--init-only` skips training and reports
the Dual-SVID reconstruction error of every bpw for the chosen teacher precision (seconds, CPU).
"""
import argparse
import csv
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def linear_stats(gguf_path):
    """(weights in the factored linears, formula bits, stored bits, ranks) read back from a LittleBit GGUF."""
    import gguf

    import littlebit as lb

    shapes, ranks = {}, {}
    for t in gguf.GGUFReader(gguf_path).tensors:
        if t.name.endswith(".lb.l"):
            ranks[t.name[:-5]] = int(t.shape[0])
        elif t.name.endswith(".lb.h"):
            shapes.setdefault(t.name[:-5], [0, 0])[0] = int(t.shape[0])
        elif t.name.endswith(".lb.g"):
            shapes.setdefault(t.name[:-5], [0, 0])[1] = int(t.shape[0])
    residual = any(t.name.endswith(".lb_res.l") for t in gguf.GGUFReader(gguf_path).tensors)
    nw = fb = sb = 0
    for name, r in ranks.items():
        d_out, d_in = shapes[name]
        nw += d_out * d_in
        fb += lb.total_bits(r, d_out, d_in, residual)
        sb += lb.stored_bits(r, d_out, d_in, residual)
    return nw, fb, sb, ranks


def parse_log(out):
    with open(os.path.join(out, "log.jsonl")) as fh:
        rows = [json.loads(x) for x in fh]
    res = {"teacher": next((r["teacher"] for r in rows if "teacher" in r), {})}
    vals = [r for r in rows if "val_ppl" in r]
    if vals:
        res["val_ppl"], res["val_step"] = vals[-1]["val_ppl"], vals[-1]["step"]
    steps = [r for r in rows if "peak_mib" in r]
    if steps:
        res["peak_mib"] = max(r["peak_mib"] for r in steps)
        res["step_s"] = steps[-1].get("step_s")
    return res


def init_only(args):
    """Dual-SVID reconstruction error per bpw for the teacher precision (no training)."""
    import numpy as np
    import torch

    import convert_gguf as cg
    import littlebit as lb

    rows = []
    for bpw in args.bpw:
        with cg.teacher_precision(args.teacher_bits):
            import gguf

            errs = []
            for t in gguf.GGUFReader(args.dense_gguf).tensors:
                import re

                if re.match(cg.DEFAULT_PATTERN, t.name) and len(t.shape) == 2:
                    w = cg._dequantize(t).reshape(tuple(int(x) for x in reversed(t.shape)))
                    f = lb.factorize(w, lb.rank_for_bpw(bpw, *w.shape, align=args.rank_align))
                    errs.append(float(np.linalg.norm(w - lb.dense_from_factors(f)) / np.linalg.norm(w)))
                    if len(errs) >= args.max_linears:
                        break
        if not errs:
            raise SystemExit("--init-only: no 2-D linear of the dense GGUF matched (or --max-linears is 0)")
        rows.append({"bpw": bpw, "teacher_bits": args.teacher_bits, "init_rel_err": float(np.mean(errs)), "n": len(errs)})
    return rows


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf")
    ap.add_argument("--dense-gguf")
    ap.add_argument("--teacher-gguf")
    ap.add_argument("--teacher-bits", type=int, choices=[4, 8, 16, 32])
    ap.add_argument("--text")
    ap.add_argument("--val-text")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bpw", type=float, nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--rank-align", type=int, default=1)
    ap.add_argument("--export", action="store_true", help="export each student to <out>/bpw<X>/model.gguf and measure the file")
    ap.add_argument("--init-only", action="store_true")
    ap.add_argument("--max-linears", type=int, default=10**9, help="--init-only: stop after this many linears")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    if args.init_only:
        rows = init_only(args)
    else:
        for need in ("hf", "text"):
            if not getattr(args, need):
                ap.error(f"--{need} is required unless --init-only")
        rows = []
        for bpw in args.bpw:
            out = os.path.join(args.out, f"bpw{bpw}")
            cmd = [sys.executable, os.path.join(HERE, "qat.py"), "train", "--hf", args.hf, "--text", args.text,
                   "--out", out, "--bpw", str(bpw), "--steps", str(args.steps), "--rank-align", str(args.rank_align)]
            for flag, v in (("--dense-gguf", args.dense_gguf), ("--teacher-gguf", args.teacher_gguf),
                            ("--teacher-bits", args.teacher_bits), ("--val-text", args.val_text)):
                if v is not None:
                    cmd += [flag, str(v)]
            if args.export:
                cmd += ["--export-out", os.path.join(out, "model.gguf")]
            subprocess.run(cmd + extra, check=True)
            row = {"bpw": bpw, "teacher_bits": args.teacher_bits, **parse_log(out)}
            gg = os.path.join(out, "model.gguf")
            if args.export and os.path.exists(gg):
                nw, fb, sb, _ = linear_stats(gg)
                if nw == 0:
                    raise SystemExit(f"{gg} holds no LittleBit linears; the export did not factor anything")
                row.update(file_bytes=os.path.getsize(gg), achieved_bpw_formula=fb / nw, achieved_bpw_stored=sb / nw)
            rows.append(row)
    with open(os.path.join(args.out, "sweep.json"), "w") as fh:
        json.dump(rows, fh, indent=1, default=str)
    keys = sorted({k for r in rows for k, v in r.items() if not isinstance(v, dict)})
    with open(os.path.join(args.out, "sweep.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: v for k, v in r.items() if not isinstance(v, dict)})
    for r in rows:
        print({k: v for k, v in r.items() if not isinstance(v, dict)})


if __name__ == "__main__":
    main()
