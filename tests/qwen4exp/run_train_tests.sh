#!/usr/bin/env bash
# qwen4exp training tests (work package W10), CPU, tiny Qwen4-ratio fixtures. No model weights, no GPU.
#   run_train_tests.sh BUILD_DIR WORK_DIR [--hf]
#   per-op finite-difference gradient checks (test-qwen4exp-op-grads)
#   gate, training graph == inference graph, finite-difference gradients, loss decrease, adapter reload (test-qwen4exp-train), dense and sparse QSA
#   GPU=1 (CUDA build, an idle GPU): the same on the device with QWEN4EXP_TRAIN_NGL=99 and GGML_CUDA_DISABLE_GRAPHS=1; the float64 comparison then allows 5e-2 (measured: CUDA 2.1e-2 worst,
#     the same as a CPU run with 1e-4 relative noise injected, because this random 40-layer fixture amplifies forward rounding ~240x, see docs/qwen4.md)
#   --hf: also compares every LoRA gradient with the HF float64 autograd of the real transformers module (needs $QWEN4_REF_VENV, a few minutes)
set -euo pipefail
B=$(realpath "$1"); W=$(realpath -m "$2"); shift 2
HF=0; [ "${1:-}" = "--hf" ] && HF=1
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$W"
PY="python3 -P"
TOL=2e-3
if [ "${GPU:-0}" = 1 ]; then export QWEN4EXP_TRAIN_NGL=99 GGML_CUDA_DISABLE_GRAPHS=1 QWEN4EXP_OPGRAD_BACKEND=gpu; TOL=5e-2; fi
[ -f "$W/q4/fixtures.json" ]  || $PY "$HERE/make_fixtures.py" "$W/q4" --geometry qwen4 >/dev/null
[ -f "$W/q4s/fixtures.json" ] || $PY "$HERE/make_fixtures.py" "$W/q4s" --geometry qwen4 --budget 8 >/dev/null
"$B/bin/test-qwen4exp-op-grads"
QWEN4EXP_TRAIN_DIR="$W/q4" "$B/bin/test-qwen4exp-train"
if [ "$HF" = 1 ]; then
  VENV=${QWEN4_REF_VENV:-$HOME/qwen4-ref-venv}
  for d in q4 q4s; do
    QWEN4EXP_TRAIN_DUMP="$W/dump_$d.bin" QWEN4EXP_TRAIN_NOFIT=1 QWEN4EXP_TRAIN_DIR="$W/$d" QWEN4EXP_TRAIN_ONLY=fd_ "$B/bin/test-qwen4exp-train" | grep dumped
    "$VENV/bin/python" -I "$HERE/hf_autograd_ref.py" "$W/$d/ck" "$W/dump_$d.bin" --dtype float64 --save-grads "$W/hf64_$d.npz" | grep -E "^loss"
    "$VENV/bin/python" -I "$HERE/hf_autograd_ref.py" "$W/$d/ck" "$W/dump_$d.bin" --vs-npz "$W/hf64_$d.npz" --tol "$TOL" | tail -3
  done
fi
echo "qwen4exp training tests: ok"
