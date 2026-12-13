#!/bin/sh
# Mutation check for tests/test-deepseek4-yarn.cpp (Task 12.5): each mutation of dsv4_rope_for in src/models/deepseek4.cpp must make the production-value
# YaRN test FAIL. The mutations are source edits applied to the file and always restored (same method as run_yarn_mutations.sh).
# Usage: run_yarn_prod_mutations.sh BUILD_DIR YARN_DIR      (YARN_DIR: the directory written by gen_yarn_table.py, <build>/tests/deepseek4-yarn under ctest)
set -u
BUILD=$1; YARN=$2
SRC="$(cd "$(dirname "$0")/../.." && pwd)/src/models/deepseek4.cpp"
cp "$SRC" "$SRC.orig"
restore() { cp "$SRC.orig" "$SRC" 2>/dev/null; rm -f "$SRC.orig"; }
trap restore EXIT
trap 'restore; exit 130' INT
trap 'restore; exit 143' TERM
status=0
# returns 99 when the build fails, else the test's exit code
build_and_run() {
    cmake --build "$BUILD" -j16 --target test-deepseek4-yarn >/dev/null 2>&1 || return 99
    DSV4_YARN_DIR=$YARN "$BUILD/bin/test-deepseek4-yarn" >/tmp/dsv4-yarn-mut.out 2>&1
}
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
    build_and_run
    rc=$?
    if [ $rc -eq 99 ]; then echo "$name: build failed"; status=1
    elif [ $rc -ne 0 ]; then echo "$name: caught (rc=$rc: $(grep -m1 'CHECK failed' /tmp/dsv4-yarn-mut.out | cut -c1-170))"; else echo "$name: NOT CAUGHT"; status=1; fi
}
# baseline: the unmutated source must pass (otherwise "caught" proves nothing)
build_and_run
if [ $? -eq 0 ]; then echo "baseline: passes"; else echo "baseline: FAILS"; status=1; fi
run "YaRN on ratio-0 layers" '    if (ratio == 0) {
        r.theta = hp.rope_freq_base_train;
        return r;
    }' '    if (ratio == 0) {
        r.theta = hp.rope_freq_base_train;
    }'
run "YaRN off on compressed layers" '    if (hp.rope_freq_scale_train != 1.0f) {' '    if (false) {'
run "ratio-0 theta used on compressed layers" '    r.theta = hp.dsv4_compress_rope_theta;' '    r.theta = hp.rope_freq_base_train;'
run "compress theta used on ratio-0 layers" '        r.theta = hp.rope_freq_base_train;
        return r;' '        r.theta = hp.dsv4_compress_rope_theta;
        return r;'
run "attention factor not cancelled (mscale kept)" '        r.attn       = 1.0f / (1.0f + 0.1f * std::log(1.0f / r.freq_scale));' '        r.attn       = 1.0f;'
run "beta_fast / beta_slow swapped" '        r.beta_fast  = hp.yarn_beta_fast;
        r.beta_slow  = hp.yarn_beta_slow;' '        r.beta_fast  = hp.yarn_beta_slow;
        r.beta_slow  = hp.yarn_beta_fast;'
run "original context taken from n_ctx_train (not 65536)" '        r.n_ctx_orig = (int) hp.n_ctx_orig_yarn;' '        r.n_ctx_orig = (int) hp.n_ctx_train;'
run "YaRN factor 8 instead of 16" '        r.freq_scale = hp.rope_freq_scale_train;' '        r.freq_scale = 2.0f * hp.rope_freq_scale_train;'
exit $status
