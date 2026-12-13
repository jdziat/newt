#!/usr/bin/env bash
# Qwen4 vision tower on a GPU backend against the float32 transformers reference (W8b). One run per reference image of a fixture directory.
#   run_vision_gpu.sh BUILD_DIR FIXTURE_DIR TOL [--expect-fail]
# FIXTURE_DIR holds mmproj.gguf and ref/<tag>/{image_f32.bin,grid.txt,pos.bin,blk_*.bin,merged.bin} written by vision_ref.py (the tiny fixture:
# `vision_ref.py tiny DIR`, then `convert_hf_to_gguf.py --mmproj --outtype f32 DIR`; PS = pixels per patch, 4 for the tiny tower, 16 for the real one).
# Q4V_FA=1 in the environment runs the flash attention path (a GPU server's default); TOL is a relative L2 per stage.
# GPU_FLAG= (empty) runs the same fixture on the CPU backend. A reference dir that holds image2_f32.bin is a video temporal patch (W8d): the second frame is fed
# through --frame2; FRAME2_RED=1 drops it (--ignore-frame2: the tower sees one frame repeated, as for an image), which must make the comparison FAIL.
set -u -o pipefail
B=$1; D=$2; TOL=$3; shift 3
PS=${PS:-4}
GPU_FLAG=${GPU_FLAG---gpu}
HERE=$(cd "$(dirname "$0")" && pwd)
rc=0
for t in $(ls "$D/ref"); do
  mkdir -p "$D/out/$t"
  read -r _ h w < "$D/ref/$t/grid.txt"
  extra=()
  if [ -f "$D/ref/$t/image2_f32.bin" ]; then extra=(--frame2 "$D/ref/$t/image2_f32.bin"); [ -n "${FRAME2_RED:-}" ] && extra+=(--ignore-frame2); fi
  LD_LIBRARY_PATH=$B/bin "$B/bin/q4v-dump-run" "$D/mmproj.gguf" "$D/ref/$t/image_f32.bin" $((w*PS)) $((h*PS)) "$D/out/$t" 4 $GPU_FLAG "${extra[@]}" >/dev/null 2>"$D/out/$t/err.log" \
    || { echo "$t: run failed"; tail -3 "$D/out/$t/err.log"; rc=1; continue; }
  python3 -P "$HERE/compare_vision.py" "$D/ref/$t" "$D/out/$t" "$TOL" "$@" | tail -1 || rc=1
done
exit $rc
