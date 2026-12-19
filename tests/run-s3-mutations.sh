#!/usr/bin/env bash
# Mutation checks of the S3 backup code: each mutation breaks one safety property in a COPY of common/s3-backup.cpp; tests/test-s3-backup.cpp (against the local fake server)
# must FAIL against it. usage: run-s3-mutations.sh REPO_ROOT BUILD_DIR   (the build dir has vendor/cpp-httplib/libcpp-httplib.a)
set -u
ROOT="$1"; BUILD="$2"
W="$(mktemp -d)"; trap 'rm -rf "$W"' EXIT
LIBS="$BUILD/vendor/cpp-httplib/libcpp-httplib.a"
[ -f "$LIBS" ] || { echo "no $LIBS"; exit 1; }
CXXFLAGS="-std=c++17 -O1 -DLLAMA_USE_HTTPLIB -DCPPHTTPLIB_OPENSSL_SUPPORT -I$ROOT/common -I$ROOT/src -I$ROOT/include -I$ROOT/ggml/include -I$ROOT/vendor -I$ROOT/vendor/cpp-httplib"
build() {  # $1 = s3-backup.cpp to use
    g++ $CXXFLAGS "$ROOT/tests/test-s3-backup.cpp" "$1" "$ROOT/src/llama-hash.cpp" "$ROOT/src/llama-ckpt.cpp" "$LIBS" -lssl -lcrypto -lpthread -o "$W/t" 2> "$W/err"
}
fail=0
cp "$ROOT/common/s3-backup.cpp" "$W/orig.cpp"
if ! build "$W/orig.cpp"; then echo "baseline does not compile"; head "$W/err"; exit 1; fi
(cd "$ROOT" && timeout 300 "$W/t" "$ROOT/tests/ckpt/fake_s3.py" >/dev/null 2>&1) || { echo "baseline test fails"; exit 1; }
mutate() {
    local name="$1" expr="$2"
    sed -E "$expr" "$W/orig.cpp" > "$W/m.cpp"
    if cmp -s "$W/m.cpp" "$W/orig.cpp"; then echo "MUTATION $name: sed changed nothing (stale mutation)"; fail=1; return; fi
    if ! build "$W/m.cpp"; then echo "MUTATION $name: does not compile"; head "$W/err"; fail=1; return; fi
    if (cd "$ROOT" && timeout 300 "$W/t" "$ROOT/tests/ckpt/fake_s3.py" >/dev/null 2>&1); then echo "MUTATION $name: SURVIVED (the test does not catch it)"; fail=1; else echo "mutation $name: killed"; fi
}
mutate "part-etag-not-verified"      's/strip_quotes\(rp\.headers\.count\("etag"\) \? rp\.headers\.at\("etag"\) : mh\) == mh/true/'
# three independent layers catch a corrupted body (Content-MD5, the signed payload hash, the returned ETag): the mutation removes all of them
mutate "no-integrity-checks"         's/strip_quotes\(rp\.headers\.count\("etag"\) \? rp\.headers\.at\("etag"\) : (mh|want)\) == (mh|want)/true/g; s/rq\.headers\["content-md5"\] = md5_b64\(data, n\);//; s/pr\.headers\["content-md5"\] = md5_b64\(buf\.data\(\), len\);//; s/payload = tls \? "UNSIGNED-PAYLOAD" : sal_sha256_hex\(r\.body \? r\.body : "", r\.body \? r\.n : 0\);/payload = "UNSIGNED-PAYLOAD";/'
mutate "download-hash-not-checked"   's/if \(!sal_sha256_file\(dest, &hex, nullptr, &e2\) \|\| hex != expect_sha256\)/if (false)/'
mutate "no-retries"                  's/std::max\(1, cfg_\.max_attempts\)/1/g'
mutate "parts-not-reused"            's/if \(it != have\.end\(\) && it->second == mh \+ "\|" \+ std::to_string\(len\)\) continue;/(void) it;/'
mutate "redaction-off"               's/static std::string redact_locked\(std::string s\) \{/static std::string redact_locked(std::string s) { return s;/'
mutate "manifest-uploaded-first"     's/for \(const auto & f : m\.files\) \{   \/\/ the state files first; the manifest is the commit marker and goes last/{ std::string mt0; FILE * f0 = fopen((dir + "\/manifest.json").c_str(), "rb"); char b0[4096]; size_t n0; while (f0 \&\& (n0 = fread(b0, 1, sizeof b0, f0)) > 0) mt0.append(b0, n0); if (f0) fclose(f0); cl_.put_bytes(base + "manifest.json", mt0); }\n    for (const auto \& f : m.files) {/'
mutate "final-etag-not-verified"     's/return !cfg_\.verify_etag \|\| e\.empty\(\) \|\| e == want_etag;/return true;/'
mutate "tls-verification-off"        's/cli\.enable_server_certificate_verification\(true\);/cli.enable_server_certificate_verification(false);/; s/cli\.enable_server_hostname_verification\(true\);/cli.enable_server_hostname_verification(false);/'
mutate "redirects-followed"          's/cli\.set_follow_location\(false\);/cli.set_follow_location(true);/'
mutate "body-cap-off"                's/if \(got > cap\) \{ too_big = true; return false; \}//'
mutate "no-total-deadline"           's/cli\.set_max_timeout\(std::chrono::seconds\(std::max\(1, cfg_\.max_request_s\)\)\);//'
mutate "restore-name-unchecked"      's/^    return n\.size\(\) == 15 && n\.compare\(0, 5, "ckpt-"\) == 0 .*$/    return true;/; s/const bool ok = p\.size\(\) == head\.size\(\) \+ 16 .*$/const bool ok = true;/'
mutate "stale-no-pagination"         's/if \(xml_first\(last\.body, "IsTruncated"\) != "true"\) break;/break;/'
mutate "stale-age-filter-off"        's/if \(t0 < 0 \|\| now - t0 < older_than_s\) continue;//'
mutate "stale-unknown-age-aborted"   's/if \(t0 < 0 \|\| now - t0 < older_than_s\) continue;/if (now - t0 < older_than_s \&\& t0 >= 0) continue;/'
exit $fail
