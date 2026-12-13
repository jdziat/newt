#!/usr/bin/env bash
# R1 model-level gate (docs/littlebit/qat.md "Student activation precision").
#
#   The exported W1A8 student (Qwen3-0.6B, the 1500-step recipe of qat.md, `qat.py train --act-bits 8`) evaluated in the C++ runtime
#   on the same held-out text must give a perplexity within REL_TOL of the Python A8 perplexity.
#
# THE TOLERANCE IS COMMITTED HERE, BEFORE ANY MEASUREMENT: REL_TOL = 0.01 (1 % relative, |ppl_cpp - ppl_py| / ppl_py).
# A miss is a failure of R1, not a number to report. Do not edit REL_TOL after a run; change it only in a commit that predates the run.
#
# Phases (run one, or `all`):
#   prep         HF snapshot, dense F16 GGUF
#   train        qat.py train --act-bits 8, 1500 steps, 1 x 2048 tokens, seed 0 (about 15.5 GB peak with --grad-ckpt)
#   export       the A8 student GGUF (littlebit.act_bits = 8)
#   eval-python  qat.py eval on the test text (the A8 student in the QAT forward)
#   eval-cpp     llama-perplexity on the CPU, -ngl 0
#   eval-cuda    the same with -ngl 99 on the CUDA build (R1b), prints which backend ran the plain op
#   compare      REL_TOL check between eval-python and eval-cpp (and eval-cuda when present)
#   speed        interleaved A16 vs A8 bench-littlebit runs on the CUDA device; reported, never gated
#
# Environment: WORK (default /tmp/r1work/gate), HF_ID, DATA (wikitext-2-raw dir), BUILD_CPU, BUILD_CUDA, PY.
# GPU use: train and eval-python need about 15.5 GB; check nvidia-smi first and do not run while the Granite queue holds the card.
set -euo pipefail

REL_TOL="${REL_TOL:-0.01}"            # committed tolerance, see above
[ "$REL_TOL" = "0.01" ] || { echo "REL_TOL is committed as 0.01; refusing $REL_TOL" >&2; exit 2; }

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
WORK="${WORK:-/tmp/r1work/gate}"
HF_ID="${HF_ID:-Qwen/Qwen3-0.6B}"
DATA="${DATA:-$HOME/data/wikitext-2-raw}"
BUILD_CPU="${BUILD_CPU:-$ROOT/build-r1}"
BUILD_CUDA="${BUILD_CUDA:-$ROOT/build-cuda}"
PY="${PY:-python3}"
CTX=512
mkdir -p "$WORK"

HF_DIR="$WORK/hf"
F16="$WORK/qwen3-0.6b-f16.gguf"
RUN="$WORK/run-a8"
STUDENT="$WORK/qwen3-0.6b-lb-a8.gguf"

phase_prep() {
  "$PY" - <<EOF
from huggingface_hub import snapshot_download
snapshot_download("$HF_ID", local_dir="$HF_DIR")
EOF
  "$PY" "$ROOT/convert_hf_to_gguf.py" "$HF_DIR" --outtype f16 --outfile "$F16"
}

phase_train() {
  free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  echo "GPU free: ${free_mib} MiB (the run needs about 15500)"
  [ "$free_mib" -gt 20000 ] || { echo "not enough free GPU memory; leave this pending" >&2; exit 3; }
  # wikitext-2 train (the 18.7 M-token wikitext-103 shard of the qat.md recipe is not bundled; the gate compares Python and C++ on the SAME
  # checkpoint, so the student's own quality is not what the gate measures)
  "$PY" "$HERE/qat.py" train --hf "$HF_DIR" --dense-gguf "$F16" --teacher-bits 16 \
      --text "$DATA/wiki.train.raw" --val-text "$DATA/wiki.valid.raw" --val-seqs 32 \
      --out "$RUN" --bpw 1.0 --act-bits 8 --seq 2048 --batch 1 --steps 1500 --lr 1e-4 --clip 1.0 --grad-ckpt --seed 0 \
      --export-out "$STUDENT" 2>&1 | tee "$WORK/train.log"
}

phase_export() {
  [ -f "$STUDENT" ] || "$PY" "$HERE/qat.py" export --ckpt "$RUN/factors.pt" --dense-gguf "$F16" --out "$STUDENT"
  "$PY" - <<EOF
import gguf
r = gguf.GGUFReader("$STUDENT")
f = r.fields["littlebit.act_bits"]
assert int(f.parts[f.data[0]][0]) == 8, "exported file lacks littlebit.act_bits = 8"
print("littlebit.act_bits = 8 present")
EOF
}

phase_eval_python() {
  "$PY" "$HERE/qat.py" eval --hf "$HF_DIR" --text "$DATA/wiki.test.raw" --ckpt "$RUN/factors.pt" --ctx $CTX --chunks 0 | tee "$WORK/eval-python.json"
}

ppl_cpp() {  # $1 = build dir, $2 = ngl, $3 = out file
  "$1/bin/llama-perplexity" -m "$STUDENT" -f "$DATA/wiki.test.raw" -c $CTX -ngl "$2" 2>&1 | tee "$3"
}

phase_eval_cpp()  { ppl_cpp "$BUILD_CPU" 0 "$WORK/eval-cpp.log"; }
phase_eval_cuda() { ppl_cpp "$BUILD_CUDA" 99 "$WORK/eval-cuda.log"; grep -iE "littlebit|backend|fallback" "$WORK/eval-cuda.log" || true; }

phase_compare() {
  "$PY" - <<EOF
import json, re, sys
tol = $REL_TOL
py = json.load(open("$WORK/eval-python.json"))["student_ctx$CTX"]
def cpp(path):
    m = re.findall(r"Final estimate: PPL = ([0-9.]+)", open(path).read())
    return float(m[-1]) if m else None
bad = False
for name in ("cpp", "cuda"):
    path = "$WORK/eval-%s.log" % name
    try:
        v = cpp(path)
    except FileNotFoundError:
        continue
    if v is None:
        print(name, "no PPL in", path); bad = True; continue
    rel = abs(v - py) / py
    ok = rel <= tol
    print(f"{name}: ppl {v:.4f}  python A8 {py:.4f}  rel diff {rel:.4%}  tolerance {tol:.2%}  {'PASS' if ok else 'FAIL (R1 failure)'}")
    bad = bad or not ok
sys.exit(1 if bad else 0)
EOF
}

phase_speed() {
  # interleaved A16 / A8 pairs, 5 repetitions, shapes of Qwen3-0.6B (d_model 1024, ffn 3072) at rank 420 (1.0 bpw), n = 1 (decode) and 512 (prefill)
  for rep in 1 2 3 4 5; do
    for n in 1 512; do
      for act in 16 8; do
        LB_BENCH_ACT_BITS=$act "$BUILD_CUDA/bin/bench-littlebit" CUDA0 lb 3072 1024 420 $n 16 1 5 | sed "s/^/rep$rep /"
      done
    done
  done
}

run() { echo "=== $1"; "phase_$1"; }
case "${1:-}" in
  prep|train|export) run "$1" ;;
  eval-python) run eval_python ;;
  eval-cpp)    run eval_cpp ;;
  eval-cuda)   run eval_cuda ;;
  compare|speed) run "$1" ;;
  all) for p in prep train export eval_python eval_cpp compare; do run "$p"; done ;;
  *) sed -n 2,25p "$0"; exit 2 ;;
esac
