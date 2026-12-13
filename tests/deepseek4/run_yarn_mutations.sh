#!/bin/sh
# Mutation check for the per-layer-type YaRN of deepseek4 (Task 8.5): each mutation of src/models/deepseek4.cpp must make
# test-deepseek4-model-graph AND test-deepseek4-layers FAIL. The tests have no in-source mutation switch (DSV4_TEST_ONLY only selects tests), so
# the mutations are source edits applied to the file and always restored.
# Usage: run_yarn_mutations.sh BUILD_DIR GGUF_DIR LAYER_FIXTURE_DIR     (the dirs ctest writes: <build>/tests/deepseek4-gguf, <build>/tests/deepseek4-layers)
set -u
BUILD=$1; GGUF=$2; LAYERS=$3
SRC="$(cd "$(dirname "$0")/../.." && pwd)/src/models/deepseek4.cpp"
if [ -e "$SRC.orig" ]; then
    echo "refusing to start: $SRC.orig exists (a previous run was killed before it could restore the source)." >&2
    echo "recover with:  cp '$SRC.orig' '$SRC' && rm '$SRC.orig'   (check 'git diff $SRC' first), then run again" >&2
    exit 2
fi
cp "$SRC" "$SRC.orig"
restore() { cp "$SRC.orig" "$SRC" 2>/dev/null; rm -f "$SRC.orig"; }
trap restore EXIT
trap 'restore; exit 130' INT
trap 'restore; exit 143' TERM
status=0
run() {
    name=$1; shift
    cp "$SRC.orig" "$SRC"
    python3 - "$SRC" "$@" <<'PY'
import sys
p, old, new = sys.argv[1:4]
s = open(p).read()
assert s.count(old) == 1, old
open(p, "w").write(s.replace(old, new))
PY
    cmake --build "$BUILD" -j16 --target test-deepseek4-model-graph test-deepseek4-layers >/dev/null 2>&1 || { echo "$name: build failed"; status=1; return; }
    DSV4_TEST_GGUF=$GGUF "$BUILD/bin/test-deepseek4-model-graph" >/dev/null 2>&1; g=$?
    DSV4_LAYER_FIXTURES=$LAYERS "$BUILD/bin/test-deepseek4-layers" >/dev/null 2>&1; l=$?
    if [ $g -ne 0 ] && [ $l -ne 0 ]; then echo "$name: caught (model-graph rc=$g, layers rc=$l)"; else echo "$name: NOT CAUGHT (model-graph rc=$g, layers rc=$l)"; status=1; fi
}
run "YaRN on ratio-0 layers" '    if (ratio == 0) {
        r.theta = hp.rope_freq_base_train;
        return r;
    }
    r.theta = hp.dsv4_compress_rope_theta;' '    r.theta = ratio == 0 ? hp.rope_freq_base_train : hp.dsv4_compress_rope_theta;'
run "YaRN off for ratio-4/128 layers" 'if (hp.rope_freq_scale_train != 1.0f) {
        r.freq_scale' 'if (false && hp.rope_freq_scale_train != 1.0f) {
        r.freq_scale'
cp "$SRC.orig" "$SRC"
cmake --build "$BUILD" -j16 --target test-deepseek4-model-graph test-deepseek4-layers >/dev/null 2>&1
exit $status
