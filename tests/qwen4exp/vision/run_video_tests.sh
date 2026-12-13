#!/usr/bin/env bash
# Qwen4 video input on tiny fixtures, CPU, no weights (W8d): every check has its RED half.
#   run_video_tests.sh BUILD_DIR WORK_DIR
# Needs, besides the build: the qwen4 reference venv (transformers with qwen4_moe, no torchvision) REF_PY (default $QWEN4_REF_VENV/bin/python) and a python with torchvision
# for the HF video processor HF_PY (default python3, run with -P). Prints SKIP and exits 0 when either is missing.
#   1. tower: two DIFFERENT frames in the temporal patch vs the float32 reference (run_vision_gpu.sh on the vid_* refs, CPU); RED: the second frame dropped
#   2. mtmd: the prompt expansion (timestamps, delimiters, token counts, ids, positions) and the frame sizes vs the HF code (test-mtmd-qwen4-video); RED: half the frame
#      rate; the vocabulary of the text fixture must contain digits (Q4X_FULL_ALPHABET), else the comparison proves nothing
#   3. HF video processor -> HF tower -> the C++ preprocessing + tower on the same synthetic clip (pixel_values within one 8-bit level, embeddings 5e-3); RED: the clip
#      whose second frames repeat the first
#   4. the text side (n-gram hash of <|video_pad|> and the 4th position dim) is test-qwen4exp-mm (run_qwen4_tests.sh), the server request path test-server-video-input
set -euo pipefail
B=$(realpath "$1"); W=$(realpath -m "$2")
HERE=$(cd "$(dirname "$0")" && pwd)
REF_PY=${REF_PY:-$HOME/qwen4-ref-venv/bin/python}
HF_PY=${HF_PY:-python3}
if [ ! -x "$REF_PY" ] || ! (cd /tmp && "$HF_PY" -P -c "import torchvision, transformers.models.qwen3_vl.video_processing_qwen3_vl") >/dev/null 2>&1; then
  echo "run_video_tests: SKIP (REF_PY=$REF_PY or a python with torchvision + transformers is missing)"; exit 0
fi
mkdir -p "$W"
export LD_LIBRARY_PATH="$B/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES=
FAILS=0
step() { echo "== $*"; }
fail() { FAILS=$((FAILS + 1)); echo "   -> FAIL: $*"; }

# fixtures: the tiny tower (projector width 64 = the tiny text fixtures' hidden size) and the tiny text model with a vocabulary that has digits
"$REF_PY" -I "$HERE/vision_ref.py" tiny "$W/tv" --out-hidden 64 >/dev/null
python3 -P "$HERE/../../../convert_hf_to_gguf.py" "$W/tv" --mmproj --outtype f32 --outfile "$W/tv/mmproj.gguf" >/dev/null 2>&1
[ -f "$W/q4fa/qwen4exp-tiny-f32.gguf" ] || Q4X_FULL_ALPHABET=1 python3 -P "$HERE/../make_fixtures.py" "$W/q4fa" --geometry qwen4 >/dev/null 2>&1

step "1. tower: a temporal patch of two different frames (tiny tower, CPU)"
GPU_FLAG= bash "$HERE/run_vision_gpu.sh" "$B" "$W/tv" 1e-4 | grep -E "^vid_" || true
GPU_FLAG= bash "$HERE/run_vision_gpu.sh" "$B" "$W/tv" 1e-4 >/dev/null || fail "tower vs reference"
GPU_FLAG= FRAME2_RED=1 bash "$HERE/run_vision_gpu.sh" "$B" "$W/tv" 1e-4 --expect-fail | grep -E "^vid_" || true
# the RED run must reject every video ref (the image refs ignore the control)
if [ "$(GPU_FLAG= FRAME2_RED=1 bash "$HERE/run_vision_gpu.sh" "$B" "$W/tv" 1e-4 --expect-fail | grep -c '^vid_.*rejected as required')" -ne 3 ]; then fail "RED: dropping the second frame was not rejected on every video ref"; fi

step "2. mtmd: prompt expansion and frame sizes vs the HF code"
"$REF_PY" -I "$HERE/video_cases.py" "$W/video_cases.json" >/dev/null
export Q4V_TEST_TEXT="$W/q4fa/qwen4exp-tiny-f32.gguf" Q4V_TEST_MMPROJ="$W/tv/mmproj.gguf" Q4V_TEST_CASES="$W/video_cases.json"
"$B/bin/test-mtmd-qwen4-video" 2>&1 | grep -E "FAIL|cases:" || true
"$B/bin/test-mtmd-qwen4-video" >/dev/null 2>&1 || fail "test-mtmd-qwen4-video"
if Q4V_TEST_RED=1 "$B/bin/test-mtmd-qwen4-video" >/dev/null 2>&1; then fail "RED: half the frame rate was not rejected"; else echo "   RED (half frame rate): rejected as required"; fi

step "3. HF video processor + HF tower vs the C++ preprocessing + tower (tiny tower, 5 frames of 70x50: odd count, resize)"
V="$W/clip"; mkdir -p "$V/cpp" "$V/embref" "$V/red"
(cd /tmp && "$HF_PY" -P "$HERE/video_hf.py" "$V" --frames 5 --width 70 --height 50 --patch 4 | tail -1)
"$REF_PY" -I "$HERE/vision_ref.py" pixels "$W/tv" "$V/ref" "$V/embref" >/dev/null
"$B/bin/q4v-dump-run" "$W/tv/mmproj.gguf" --video "$V/frames.u8" 70 50 5 "$V/cpp" 4 2>/dev/null | tail -1
python3 -P "$HERE/compare_video.py" "$V/ref" "$V/embref" "$V/cpp" 5e-3 5e-3 || fail "video preprocessing + tower vs HF"
# RED: the second frame of every temporal patch replaced by the first, in the reference tower's input
# (the pixel comparison below is cpp against cpp on purpose: the clip is the same, only the reference tower input differs; the EMBEDDING comparison is the one that must trip)
python3 -P - "$V" <<'PY'
import sys, numpy as np
V = sys.argv[1]
px = np.fromfile(V + "/cpp/pixel_values.bin", "<f4").reshape(-1, 3, 2, 16)
px[:, :, 1, :] = px[:, :, 0, :]
px.reshape(-1, 96).astype("<f4").tofile(V + "/red/pixel_values.bin")
open(V + "/red/grid.txt", "w").write(open(V + "/cpp/grid.txt").read())
PY
mkdir -p "$V/embref_red"
"$REF_PY" -I "$HERE/vision_ref.py" pixels "$W/tv" "$V/red" "$V/embref_red" >/dev/null
python3 -P "$HERE/compare_video.py" "$V/cpp" "$V/embref_red" "$V/cpp" 1e-9 5e-5 --expect-fail | tail -1 || fail "RED: a clip with repeated frames was not rejected"

echo "video tests: $FAILS failing step(s)"
[ "$FAILS" -eq 0 ]
