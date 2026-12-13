// Checkpoint container + manifest + atomic save + digests. Standalone (links only src/llama-hash.cpp and src/llama-ckpt.cpp), so run-ckpt-mutations.sh can
// compile it against deliberately broken copies of the implementation and require this test to FAIL (the mutation checks of the checksum verify and the atomic rename).
#include "llama-ckpt.h"
#include "llama-hash.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

static std::string tmpdir() {
    char t[] = "/tmp/sckp-test-XXXXXX";
    if (!mkdtemp(t)) abort();
    return t;
}
static bool exists(const std::string & p) { struct stat st; return stat(p.c_str(), &st) == 0; }
static std::string slurp(const std::string & p) { FILE * f = fopen(p.c_str(), "rb"); std::string s; char b[4096]; size_t n; while (f && (n = fread(b, 1, sizeof b, f)) > 0) s.append(b, n); if (f) fclose(f); return s; }
static void spit(const std::string & p, const std::string & s) { FILE * f = fopen(p.c_str(), "wb"); fwrite(s.data(), 1, s.size(), f); fclose(f); }

static sckp_identity ident() { sckp_identity i; i.model_id = std::string(64, 'a'); i.config_hash = std::string(64, 'b'); i.world_size = 1; i.layout = "replicated"; return i; }

static bool save_step(sckp_saver & sv, int64_t step, float fill, std::string * dir, std::string * err = nullptr) {
    std::map<std::string, std::string> meta = { { "epoch", "0" }, { "lr_step", std::to_string(step) } };
    std::vector<std::pair<int, std::function<bool(sckp_file_writer &, std::string *)>>> ranks;
    ranks.push_back({ 0, [fill](sckp_file_writer & w, std::string * e) {
        std::vector<float> v(1000, fill);
        std::vector<uint16_t> h(77, 0x3c00);
        return w.add("param.a", "f32", { 10, 100 }, v.data(), v.size() * 4, e) && w.add("opt.m", "bf16", { 77 }, h.data(), h.size() * 2, e) && w.add_blob("rng", "mt19937 state text", e);
    } });
    std::string e2;
    const bool ok = sv.save(step, ident(), meta, ranks, dir, err ? err : &e2);
    return ok;
}

static void test_digests() {
    CHECK(sal_sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sal_sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sal_sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    { sal_sha256 h; std::string a(1000, 'a'); for (int i = 0; i < 1000; ++i) h.update(a.data(), a.size()); CHECK(h.final_hex() == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"); }
    // split updates must equal one update
    { sal_sha256 h; h.update("ab", 2); h.update("c", 1); CHECK(h.final_hex() == sal_sha256_hex("abc")); }
    // RFC 4231 test case 1 and 2
    CHECK(sal_hex(sal_hmac_sha256(std::string(20, '\x0b'), "Hi There").data(), 32) == "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7");
    CHECK(sal_hex(sal_hmac_sha256("Jefe", "what do ya want for nothing?").data(), 32) == "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843");
    // RFC 4231 case 6: a key longer than the block size
    CHECK(sal_hex(sal_hmac_sha256(std::string(131, '\xaa'), "Test Using Larger Than Block-Size Key - Hash Key First").data(), 32) == "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54");
    // RFC 1321
    CHECK(sal_hex(sal_md5_raw("", 0).data(), 16) == "d41d8cd98f00b204e9800998ecf8427e");
    CHECK(sal_hex(sal_md5_raw("abc", 3).data(), 16) == "900150983cd24fb0d6963f7d28e17f72");
    CHECK(sal_hex(sal_md5_raw("12345678901234567890123456789012345678901234567890123456789012345678901234567890", 80).data(), 16) == "57edf4a22be3c955ac49da2e2107b67a");
    CHECK(sal_base64("", 0) == ""); CHECK(sal_base64("f", 1) == "Zg=="); CHECK(sal_base64("fo", 2) == "Zm8="); CHECK(sal_base64("foo", 3) == "Zm9v"); CHECK(sal_base64("foobar", 6) == "Zm9vYmFy");
}

static void test_roundtrip_and_resolve() {
    const std::string root = tmpdir();
    sckp_saver sv; sv.opt.root = root;
    std::string dir;
    CHECK(save_step(sv, 10, 1.5f, &dir));
    CHECK(dir == root + "/ckpt-0000000010");
    sckp_manifest m; std::string err;
    CHECK(sckp_verify(dir, &m, &err));
    CHECK(m.step == 10 && m.files.size() == 1 && m.files[0].rank == 0 && m.meta["lr_step"] == "10");
    sckp_file_reader r;
    CHECK(r.open(dir + "/" + m.files[0].name, &err));
    CHECK(r.entries().size() == 3);
    const sckp_entry * e = r.find("param.a");
    CHECK(e && e->dtype == "f32" && e->shape.size() == 2 && e->shape[1] == 100 && e->nbytes == 4000);
    std::vector<float> v(1000);
    CHECK(e && r.read(*e, v.data(), 4000, &err) && v[0] == 1.5f && v[999] == 1.5f);
    std::string blob; CHECK(r.read_blob("rng", &blob, &err) && blob == "mt19937 state text");
    CHECK(e && !r.read(*e, v.data(), 100, &err));   // a destination that is too small is refused
    // identity
    CHECK(sckp_check_identity(m, ident(), &err));
    sckp_identity w = ident(); w.world_size = 2;     CHECK(!sckp_check_identity(m, w, &err) && err.find("world of 1") != std::string::npos);
    w = ident(); w.model_id = std::string(64, 'c');   CHECK(!sckp_check_identity(m, w, &err) && err.find("different model") != std::string::npos);
    w = ident(); w.config_hash = std::string(64, 'c'); CHECK(!sckp_check_identity(m, w, &err) && err.find("configuration differs") != std::string::npos);
    w = ident(); w.layout = "zero";                   CHECK(!sckp_check_identity(m, w, &err) && err.find("layout") != std::string::npos);
    // resolve
    std::string d2;
    CHECK(save_step(sv, 20, 2.5f, &dir));
    CHECK(sckp_resolve("latest", root, &d2, &err) && d2 == root + "/ckpt-0000000020");
    CHECK(sckp_resolve(root + "/ckpt-0000000010", "", &d2, &err) && d2 == root + "/ckpt-0000000010");
    CHECK(sckp_resolve(root, "", &d2, &err) && d2 == root + "/ckpt-0000000020");
    CHECK(!sckp_resolve("latest", "", &d2, &err));
    CHECK(!sckp_resolve(root + "/nope", "", &d2, &err));
    // saving the same step again keeps the valid one
    CHECK(save_step(sv, 20, 9.0f, &dir));
    CHECK(sckp_verify(dir, &m, &err));
}

static void test_retention() {
    const std::string root = tmpdir();
    sckp_saver sv; sv.opt.root = root; sv.opt.keep_last = 2;
    std::string dir;
    for (int s = 1; s <= 5; ++s) CHECK(save_step(sv, s * 10, (float) s, &dir));
    const auto l = sckp_list(root);
    CHECK(l.size() == 2 && l[0] == "ckpt-0000000040" && l[1] == "ckpt-0000000050");
}

// a crash at every phase of a save leaves the previous checkpoint valid and resume still finds it
static void test_crash_simulation() {
    const char * phases[] = { "file_written", "manifest_written", "before_rename" };
    for (const char * ph : phases) {
        const std::string root = tmpdir();
        sckp_saver sv; sv.opt.root = root;
        std::string dir, err;
        CHECK(save_step(sv, 10, 1.0f, &dir));
        sv.opt.crash_hook = [&](const char * p) { return strcmp(p, ph) != 0; };
        CHECK(!save_step(sv, 20, 2.0f, &dir));
        sv.opt.crash_hook = nullptr;
        CHECK(!exists(root + "/ckpt-0000000020"));                    // the new checkpoint is NOT visible: that is the atomic rename
        std::string latest;
        CHECK(sckp_find_latest(root, &latest, nullptr, &err) && latest == root + "/ckpt-0000000010");
        CHECK(sckp_verify(root + "/ckpt-0000000010", nullptr, &err));
        // the next save sweeps the leftovers and succeeds
        CHECK(save_step(sv, 30, 3.0f, &dir));
        bool tmp_left = false;
        for (const char * n : { ".tmp-ckpt-20" }) { (void) n; }
        FILE * p = popen(("ls -A " + root).c_str(), "r"); char b[256]; while (p && fgets(b, sizeof b, p)) if (strstr(b, ".tmp-ckpt-")) tmp_left = true; if (p) pclose(p);
        CHECK(!tmp_left);
    }
    // after_rename: the new checkpoint is complete
    {
        const std::string root = tmpdir();
        sckp_saver sv; sv.opt.root = root; std::string dir, err;
        CHECK(save_step(sv, 10, 1.0f, &dir));
        sv.opt.crash_hook = [&](const char * p) { return strcmp(p, "after_rename") != 0; };
        save_step(sv, 20, 2.0f, &dir);
        std::string latest;
        CHECK(sckp_find_latest(root, &latest, nullptr, &err) && latest == root + "/ckpt-0000000020");
    }
}

// a real SIGKILL in the middle of a save (the process is killed by the hook, not unwound)
static void test_sigkill_during_save() {
    const std::string root = tmpdir();
    sckp_saver sv; sv.opt.root = root; std::string dir, err;
    CHECK(save_step(sv, 10, 1.0f, &dir));
    const pid_t pid = fork();
    if (pid == 0) {
        sckp_saver s2; s2.opt.root = root;
        s2.opt.crash_hook = [&](const char * p) { if (!strcmp(p, "manifest_written")) kill(getpid(), SIGKILL); return true; };
        std::string d; save_step(s2, 20, 2.0f, &d);
        _exit(0);
    }
    int st = 0; waitpid(pid, &st, 0);
    CHECK(WIFSIGNALED(st) && WTERMSIG(st) == SIGKILL);
    std::string latest;
    CHECK(sckp_find_latest(root, &latest, nullptr, &err) && latest == root + "/ckpt-0000000010");
    CHECK(!exists(root + "/ckpt-0000000020"));
}

static void test_corruption() {
    const std::string root = tmpdir();
    sckp_saver sv; sv.opt.root = root; std::string dir, err;
    CHECK(save_step(sv, 10, 1.0f, &dir));
    std::string good10 = dir;
    CHECK(save_step(sv, 20, 2.0f, &dir));
    const std::string d20 = dir;
    const std::string mpath = d20 + "/manifest.json", spath = d20 + "/state-rank0000.sckp";
    const std::string m0 = slurp(mpath), s0 = slurp(spath);
    CHECK(sckp_verify(d20, nullptr, &err));
    // 1. a flipped byte in the manifest body
    { std::string m = m0; m[m.find("\"step\"") + 9] ^= 1; spit(mpath, m); CHECK(!sckp_verify(d20, nullptr, &err) && err.find("manifest") != std::string::npos); spit(mpath, m0); }
    // 2. a truncated manifest
    { spit(mpath, m0.substr(0, m0.size() / 2)); CHECK(!sckp_verify(d20, nullptr, &err)); spit(mpath, m0); }
    // 3. a manifest with the trailer removed
    { spit(mpath, m0.substr(0, m0.rfind("\nsha256 "))); CHECK(!sckp_verify(d20, nullptr, &err)); spit(mpath, m0); }
    // 4. a manifest with a valid-looking edit and a recomputed trailer is still caught by the file hashes if it lies about the content
    { std::string body = m0.substr(0, m0.rfind("\nsha256 ")); size_t p = body.find("\"sha256\": \"") + 11; body[p] = body[p] == '0' ? '1' : '0';
      spit(mpath, body + "\nsha256 " + sal_sha256_hex(body) + "\n"); CHECK(!sckp_verify(d20, nullptr, &err) && err.find("sha256 mismatch") != std::string::npos); spit(mpath, m0); }
    // 5. one flipped byte in the middle of the state file
    { std::string s = s0; s[s.size() / 2] ^= 0x40; spit(spath, s); CHECK(!sckp_verify(d20, nullptr, &err) && err.find("sha256 mismatch") != std::string::npos); spit(spath, s0); }
    // 6. a truncated state file
    { spit(spath, s0.substr(0, s0.size() - 5)); CHECK(!sckp_verify(d20, nullptr, &err) && err.find("size") != std::string::npos); spit(spath, s0); }
    // 7. a missing state file
    { unlink(spath.c_str()); CHECK(!sckp_verify(d20, nullptr, &err) && err.find("missing") != std::string::npos); spit(spath, s0); }
    // 8. an unsafe file name in a (re-signed) manifest
    { std::string body = m0.substr(0, m0.rfind("\nsha256 ")); body.replace(body.find("state-rank0000.sckp"), 19, "../../etc/passwd..."); spit(mpath, body + "\nsha256 " + sal_sha256_hex(body) + "\n"); CHECK(!sckp_verify(d20, nullptr, &err)); spit(mpath, m0); }
    CHECK(sckp_verify(d20, nullptr, &err));
    // resume skips the corrupt newest checkpoint and reports it
    { std::string s = s0; s[100] ^= 1; spit(spath, s);
      std::string latest; std::vector<std::string> skipped;
      CHECK(sckp_find_latest(root, &latest, &skipped, &err) && latest == good10 && skipped.size() == 1); spit(spath, s0); }
    // the state container itself rejects a garbage file
    { sckp_file_reader r; spit(root + "/junk", std::string(100, 'x')); CHECK(!r.open(root + "/junk", &err)); }
}

// A forged index must not wrap offset + nbytes past the bounds check: such an entry would read outside the payload.
static void test_forged_index_wrap() {
    const std::string dir = tmpdir(), path = dir + "/f.sckp";
    std::string err;
    {
        sckp_file_writer w; std::vector<float> v(4, 1.0f);
        CHECK(w.open(path, &err) && w.add("param.a", "f32", { 4 }, v.data(), 16, &err) && w.close(&err));
    }
    { sckp_file_reader r; CHECK(r.open(path, &err) && r.entries().size() == 1); }   // the unforged file opens
    const std::string good = slurp(path);
    // the last 16 bytes of the index (24 bytes before the end) are nbytes then offset: nbytes = 2^64 - 8 makes offset (8) + nbytes wrap to 0
    std::string bad = good;
    const uint64_t huge = ~(uint64_t) 7;
    memcpy(&bad[bad.size() - 24 - 16], &huge, 8);
    spit(path, bad);
    { sckp_file_reader r; err.clear(); CHECK(!r.open(path, &err) && err.find("corrupt index") != std::string::npos); }
    unlink(path.c_str()); rmdir(dir.c_str());
}

int main() {
    test_digests();
    test_roundtrip_and_resolve();
    test_retention();
    test_crash_simulation();
    test_sigkill_during_save();
    test_corruption();
    test_forged_index_wrap();
    if (g_fail) { fprintf(stderr, "test-ckpt: %d check(s) failed\n", g_fail); return 1; }
    printf("test-ckpt: ok\n");
    return 0;
}
