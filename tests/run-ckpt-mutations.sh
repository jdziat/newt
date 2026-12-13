#!/usr/bin/env bash
# Mutation checks of the checkpoint code: each mutation breaks one safety property in a COPY of src/llama-ckpt.cpp; tests/test-ckpt.cpp must FAIL against it.
# (A dropped fsync cannot be observed without a power cut, so it is not mutation-tested; the ordering file -> fsync -> manifest -> fsync -> rename is by construction.)
# usage: run-ckpt-mutations.sh [repo-root]
set -u
ROOT="${1:-$(cd "$(dirname "$0")/.." && pwd)}"
W="$(mktemp -d)"; trap 'rm -rf "$W"' EXIT
fail=0
mutate() {   # name, sed expression
    local name="$1" expr="$2"
    sed -E "$expr" "$ROOT/src/llama-ckpt.cpp" > "$W/ckpt.cpp"
    if cmp -s "$W/ckpt.cpp" "$ROOT/src/llama-ckpt.cpp"; then echo "MUTATION $name: sed changed nothing (stale mutation)"; fail=1; return; fi
    cp "$ROOT/src/llama-ckpt.h" "$ROOT/src/llama-hash.h" "$W/"
    if ! g++ -std=c++17 -O1 -I"$W" "$ROOT/tests/test-ckpt.cpp" "$W/ckpt.cpp" "$ROOT/src/llama-hash.cpp" -o "$W/t" 2> "$W/err"; then echo "MUTATION $name: does not compile"; cat "$W/err" | head; fail=1; return; fi
    if "$W/t" >/dev/null 2>&1; then echo "MUTATION $name: SURVIVED (the test does not catch it)"; fail=1; else echo "mutation $name: killed"; fi
}
# the unmutated copy must pass
cp "$ROOT/src/llama-ckpt.cpp" "$W/ckpt.cpp"; cp "$ROOT/src/llama-ckpt.h" "$ROOT/src/llama-hash.h" "$W/"
g++ -std=c++17 -O1 -I"$W" "$ROOT/tests/test-ckpt.cpp" "$W/ckpt.cpp" "$ROOT/src/llama-hash.cpp" -o "$W/t" && "$W/t" >/dev/null || { echo "baseline failed"; exit 1; }
mutate "verify-ignores-sha256"   's/if \(hex != f\.sha256\)/if (false \&\& hex != f.sha256)/'
mutate "verify-ignores-size"     's/if \(sz != f\.size\)/if (false \&\& sz != f.size)/'
mutate "manifest-trailer-unchecked" 's/if \(sal_sha256_hex\(body\) != want\)/if (false \&\& sal_sha256_hex(body) != want)/'
mutate "save-writes-in-place"    's#const std::string tmp_dir = opt.root \+ "/\.tmp-ckpt-" \+ std::to_string\(step\) \+ "-" \+ std::to_string\(\(long\) getpid\(\)\);#const std::string tmp_dir = opt.root + "/" + sckp_dir_name(step);#'
mutate "latest-trusts-newest"    's/if \(sckp_verify\(root \+ "\/" \+ \*it, nullptr, &why\)\)/if (true)/'
exit $fail
