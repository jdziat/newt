#!/usr/bin/env python3
"""R2 interleaved benchmark: dense vs LittleBit (and any number of binaries / env ablations) on one GPU.

Every repetition runs every arm once per test, in an order that rotates by repetition, so a slow phase of a
shared GPU lands on every arm. GPU contention is recorded around each run (nvidia-smi: utilisation, memory,
compute processes other than this harness), and a run is flagged `contended` when another process holds the
GPU. Output: one JSON line per run (--out), then a summary per test and arm: median, min, max, spread
(max-min)/median, and each arm's median ratio to the --ref arm.

    r2_bench.py --arm dense=/path/bin:/path/dense.gguf --arm lb=/path/bin:/path/lb.gguf \
        --arm lb-group=/path/bin:/path/lb.gguf:GGML_CUDA_LITTLEBIT_ID=group \
        --tests pp128,pp512,pp2048,tg128 --reps 5 --ref dense --out r2.jsonl

arm = label=bindir:model[:ENV=VAL,ENV=VAL]. Tests: ppN (prompt processing, N tokens), tgN (generation, N tokens).
The comparison of the gate is
`--gate base=opt` pairs: for each rep the ratio opt/base is formed from the two runs of that rep.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time


def smi():
    """(util %, mem MiB, [other compute pids]) from nvidia-smi; None fields when it is unavailable."""
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits",
                            "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]],
                           capture_output=True, text=True, timeout=20).stdout.strip().split(",")
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory,name", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        return int(q[0]), int(q[1]), [a.strip() for a in apps if a.strip()]
    except Exception:
        return None, None, []


def parse_arm(s):
    label, rest = s.split("=", 1)
    parts = rest.split(":")
    env = {}
    if len(parts) > 2:
        for kv in parts[2].split(","):
            k, v = kv.split("=", 1)
            env[k] = v
    return {"label": label, "bin": parts[0], "model": parts[1], "env": env}


def run_one(arm, test, extra):
    kind, n = test[:2], int(test[2:])
    args = [os.path.join(arm["bin"], "llama-bench"), "-m", arm["model"], "-ngl", "99", "-fa", "1", "-r", "1", "-o", "jsonl"]
    args += (["-p", str(n), "-n", "0"] if kind == "pp" else ["-p", "0", "-n", str(n)]) + extra
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
               GGML_CUDA_DISABLE_GRAPHS=os.environ.get("GGML_CUDA_DISABLE_GRAPHS", "1"))
    env.update(arm["env"])
    env["LD_LIBRARY_PATH"] = arm["bin"] + ":" + env.get("LD_LIBRARY_PATH", "")
    t0 = time.time()
    p = subprocess.run(args, capture_output=True, text=True, env=env)
    rec = None
    for line in p.stdout.splitlines():
        if line.startswith("{"):
            rec = json.loads(line)
    if p.returncode != 0 or rec is None:
        raise SystemExit(f"run failed: {' '.join(args)}\n{p.stderr[-2000:]}")
    return rec["avg_ts"], time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--tests", default="pp128,pp512,pp2048,tg128")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--ref", default=None, help="arm whose median is the denominator of the ratio column")
    ap.add_argument("--gate", action="append", default=[], help="base=opt: per-rep paired ratio opt/base, median over reps")
    ap.add_argument("--out", default=None)
    ap.add_argument("--bench-arg", action="append", default=[], help="extra llama-bench argument (repeatable)")
    a = ap.parse_args()
    arms = [parse_arm(s) for s in a.arm]
    labels = [x["label"] for x in arms]
    if a.ref is not None and a.ref not in labels:
        ap.error(f"--ref {a.ref} is not an arm label ({labels})")
    for g in a.gate:
        if any(x not in labels for x in g.split("=")):
            ap.error(f"--gate {g}: both sides must be arm labels ({labels})")
    tests = a.tests.split(",")
    runs = []
    out = open(a.out, "a") if a.out else None
    for rep in range(a.reps):
        for test in tests:
            order = arms[rep % len(arms):] + arms[:rep % len(arms)]
            for arm in order:
                u0, m0, apps0 = smi()
                ts, wall = run_one(arm, test, a.bench_arg)
                u1, m1, apps1 = smi()
                # this harness's own process is gone at both samples, so any compute app listed is another job's
                rec = {"rep": rep, "test": test, "arm": arm["label"], "ts": ts, "wall_s": round(wall, 2),
                       "smi_before": {"util": u0, "mem_mib": m0, "apps": apps0}, "smi_after": {"util": u1, "mem_mib": m1, "apps": apps1},
                       "contended": bool(apps0 or apps1)}
                runs.append(rec)
                if out:
                    out.write(json.dumps(rec) + "\n")
                    out.flush()
                print(f"rep {rep} {test:7s} {arm['label']:14s} {ts:10.2f} t/s  contended={rec['contended']} util {u0}/{u1}", flush=True)
    print()
    ref_med = {}
    for test in tests:
        for arm in arms:
            v = [r["ts"] for r in runs if r["test"] == test and r["arm"] == arm["label"]]
            if arm["label"] == a.ref:
                ref_med[test] = statistics.median(v)
    for test in tests:
        for arm in arms:
            rs = [r for r in runs if r["test"] == test and r["arm"] == arm["label"]]
            v = [r["ts"] for r in rs]
            med = statistics.median(v)
            spread = (max(v) - min(v)) / med
            ratio = f"{med / ref_med[test]:.3f} of {a.ref}" if test in ref_med else ""
            print(f"{test:7s} {arm['label']:14s} median {med:10.2f}  min {min(v):10.2f}  max {max(v):10.2f}  spread {spread * 100:5.1f} %  "
                  f"contended runs {sum(r['contended'] for r in rs)}/{len(rs)}  {ratio}")
    for g in a.gate:
        base, opt = g.split("=")
        print(f"\ngate {opt} / {base} (per-rep paired ratios):")
        for test in tests:
            b = {r["rep"]: r["ts"] for r in runs if r["test"] == test and r["arm"] == base}
            o = {r["rep"]: r["ts"] for r in runs if r["test"] == test and r["arm"] == opt}
            ratios = [o[k] / b[k] for k in sorted(b) if k in o]
            print(f"{test:7s} median {statistics.median(ratios):.3f}  min {min(ratios):.3f}  max {max(ratios):.3f}  n={len(ratios)}  "
                  f"({(statistics.median(ratios) - 1) * 100:+.1f} %)")


if __name__ == "__main__":
    sys.exit(main())
