#!/usr/bin/env bash
# CPU test pass of qwen4exp at the Qwen4-35B-A3B geometry (work package W2). No model weights, no GPU.
#   run_qwen4_tests.sh BUILD_DIR WORK_DIR [--long N]
# Builds three fixture sets with make_fixtures.py / make_mtp_head.py (Qwen4 file layout, hidden 64, the real per-layer ratios) and runs every
# qwen4exp test on them, RED hooks included. --long N also runs the N-token long-prompt probe of test-qwen4exp-model (N > 65536 crosses 2^16).
# Q4X_1M=1 also runs the 1,048,576-token context check (24 GB of KV cache).
#   qwen4   : 256 experts, indexer budget 2048 (real: QSA keeps every block of a short prompt), 1M-context run, RED variants, MTP head
#   sparse  : the same with budget 8 (QSA selection is sparse from position 11), MTP head
#   q4eps   : the qwen4 set with q/k rows of the GDN in_proj_qkv scaled by 0.003: the sum of squares of the pre-normalisation q / k is of the order of
#             the l2-norm epsilon, as at the first token positions of the real model (W5). A graph that normalises with ggml_l2_norm (x / max(norm, eps))
#             instead of the reference's x * rsqrt(sum(x^2) + eps) fails it: 1.84 max-abs logit difference, 16 argmax mismatches
#   (q4 and q4s also get mm.json from make_mm_fixture.py: the image test test-qwen4exp-mm)
#   qwen4tp : 16 experts of FF 512, 3-rank splittable (16 / 2 heads = 3/3/2 per KV group, 4 GDN key heads = 2/1/1): TP, lockstep, multi-sequence
set -euo pipefail
B=$(realpath "$1"); W=$(realpath -m "$2"); shift 2
LONG=""
if [ "${1:-}" = "--long" ]; then LONG="$2"; fi
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$W"
PY="python3 -P"
$PY "$HERE/make_fixtures.py" "$W/q4" --geometry qwen4 >/dev/null
$PY "$HERE/make_mtp_head.py" "$W/q4" --geometry qwen4 >/dev/null
$PY "$HERE/make_fixtures.py" "$W/q4s" --geometry qwen4 --budget 8 >/dev/null
$PY "$HERE/make_mtp_head.py" "$W/q4s" --geometry qwen4 --budget 8 >/dev/null
$PY "$HERE/make_fixtures.py" "$W/q4eps" --geometry qwen4 --gdn-qk-scale 0.003 >/dev/null
$PY "$HERE/make_fixtures.py" "$W/q4tp" --geometry qwen4tp >/dev/null
$PY "$HERE/make_mm_fixture.py" "$W/q4" >/dev/null
$PY "$HERE/make_mm_fixture.py" "$W/q4s" >/dev/null
# every test runs: a failing one is counted and the script exits nonzero at the end (a single failing control used to stop the script at the first test)
FAILS=0
run() { echo "== $*"; local rc=0; set +e; "$@" 2>&1 | grep -E "FAIL|OK$|^test-|RED|CHECK failed" | tail -12; rc=${PIPESTATUS[0]}; set -e; if [ "$rc" -ne 0 ]; then FAILS=$((FAILS + 1)); echo "   -> exit $rc"; fi; return 0; }
"$B/bin/test-qwen4exp-tp-plan" --geometry qwen4 | tail -1
for d in q4 q4s; do
  QWEN4EXP_TEST_1M=${Q4X_1M:-} QWEN4EXP_TEST_DIR="$W/$d" run "$B/bin/test-qwen4exp-model"
  QWEN4EXP_TEST_DIR="$W/$d" run "$B/bin/test-qwen4exp-mtp"
  for n in 1 2 3; do LLAMA_Q4X_TEST_MTP_RED=$n QWEN4EXP_TEST_DIR="$W/$d" run "$B/bin/test-qwen4exp-mtp"; done
done
QWEN4EXP_TEST_DIR="$W/q4eps" run "$B/bin/test-qwen4exp-model"
# RED half of the red-variant controls: fed the UNBROKEN model they must fail (a control that passes on a healthy model rejects nothing)
if QWEN4EXP_TEST_RED_SELF=1 QWEN4EXP_TEST_DIR="$W/q4" "$B/bin/test-qwen4exp-model" >/dev/null 2>&1; then FAILS=$((FAILS + 1)); echo "== red-variant controls accepted an unbroken model"; fi
# an image between text runs (W8): M-RoPE positions, the image id in the n-gram hash, QSA blocks and predecessors by sequence index
for d in q4 q4s; do QWEN4EXP_TEST_DIR="$W/$d" run "$B/bin/test-qwen4exp-mm"; done
export QWEN4EXP_TP_TEST_DIR="$W/q4tp"
run "$B/bin/test-qwen4exp-tp"
LLAMA_TP_TEST_Q4X_SKIP_AR=1 run "$B/bin/test-qwen4exp-tp"
LLAMA_TP_TEST_Q4X_SKIP_AR=2 run "$B/bin/test-qwen4exp-tp"
LLAMA_TP_TEST_Q4X_SHIFT=1 run "$B/bin/test-qwen4exp-tp"
run "$B/bin/test-qwen4exp-tp-lockstep"
run "$B/bin/test-qwen4exp-multiseq"
if [ -n "$LONG" ]; then QWEN4EXP_TEST_LONG="$LONG" QWEN4EXP_TEST_DIR="$W/q4s" run "$B/bin/test-qwen4exp-model"; fi
# video (W8d): two-frame temporal clips, timestamp tokens, the video kind in the n-gram hash; needs the HF venv + torchvision python, so it is guarded
if [ -x "$HERE/vision/run_video_tests.sh" ] && [ -z "${Q4X_SKIP_VIDEO:-}" ]; then
  run "$HERE/vision/run_video_tests.sh" "$B" "$W/vt"
fi
echo "qwen4exp tests: $FAILS failing run(s)"
[ "$FAILS" -eq 0 ]
