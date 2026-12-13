// The S3 backup of checkpoints: AWS SigV4 against the published test vectors, then the client and the uploader against a LOCAL fake S3 server (tests/ckpt/fake_s3.py,
// 127.0.0.1 only) that verifies signatures, payload hashes, Content-MD5 and multipart ETags like a real store and injects failures. NOTHING here contacts a real object store.
#include "s3-backup.h"

#include "llama-ckpt.h"
#include "llama-hash.h"

#include <httplib.h>

#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)
#define CHECKM(c, m) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s -- %s\n", __FILE__, __LINE__, #c, std::string(m).c_str()); ++g_fail; } } while (0)

static const char * ACCESS_KEY = "AKIATESTACCESS12345";
static const char * SECRET_KEY = "SeCrEt/ValUe+with=odd&chars~0123456789";   // chars that a URL form of the secret would encode

static std::string g_script;
static std::mutex g_log_mu;
static std::string g_log;
static void sink(const std::string & m) { std::lock_guard<std::mutex> l(g_log_mu); g_log += m + "\n"; }

// ---------------------------------------------------------------------------------------------------------------------------------
// SigV4: the AWS test suite ("get-vanilla") and the examples of the S3 documentation
// ---------------------------------------------------------------------------------------------------------------------------------
static void test_sigv4_vectors() {
    {   // aws-sig-v4-test-suite get-vanilla: AKIDEXAMPLE, us-east-1, service "service"
        sigv4_input in;
        in.method = "GET"; in.canonical_uri = "/"; in.headers = { { "Host", "example.amazonaws.com" }, { "X-Amz-Date", "20150830T123600Z" } };
        in.payload_hash = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
        in.amz_date = "20150830T123600Z"; in.region = "us-east-1"; in.service = "service";
        in.access_key = "AKIDEXAMPLE"; in.secret_key = "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY";
        const sigv4_output o = sigv4_sign(in);
        CHECK(o.canonical_request == "GET\n/\n\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\nhost;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        CHECK(o.string_to_sign == "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\nbb579772317eb040ac9ed261061d46c1f17a8133879d6129b6e1c25292927e63");
        CHECK(o.signature == "5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31");
        CHECK(o.authorization == "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31");
    }
    {   // aws-sig-v4-test-suite get-vanilla-query-order-key-case: parameters are sorted by name
        sigv4_input in;
        in.method = "GET"; in.canonical_uri = "/"; in.query = { { "Param2", "value2" }, { "Param1", "value1" } };
        in.headers = { { "Host", "example.amazonaws.com" }, { "X-Amz-Date", "20150830T123600Z" } };
        in.payload_hash = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
        in.amz_date = "20150830T123600Z"; in.region = "us-east-1"; in.service = "service";
        in.access_key = "AKIDEXAMPLE"; in.secret_key = "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY";
        const sigv4_output o = sigv4_sign(in);
        CHECK(o.canonical_request.find("GET\n/\nParam1=value1&Param2=value2\n") == 0);
        CHECK(o.signature == "b97d918cfa904a5beff61c982a1b6f458b799221646efd99d3219ec94cdf2500");
    }
    const char * S3KEY = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY";
    {   // Amazon S3 docs, "GET Object" with a Range header
        sigv4_input in;
        in.method = "GET"; in.canonical_uri = "/test.txt";
        in.headers = { { "Host", "examplebucket.s3.amazonaws.com" }, { "Range", "bytes=0-9" }, { "x-amz-content-sha256", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" }, { "x-amz-date", "20130524T000000Z" } };
        in.payload_hash = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
        in.amz_date = "20130524T000000Z"; in.region = "us-east-1"; in.service = "s3"; in.access_key = "AKIAIOSFODNN7EXAMPLE"; in.secret_key = S3KEY;
        const sigv4_output o = sigv4_sign(in);
        CHECK(sal_sha256_hex(o.canonical_request) == "7344ae5b7ee6c3e7e6b0fe0640412a37625d1fbfff95c48bbb2dc43964946972");
        CHECK(o.signature == "f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41");
    }
    {   // Amazon S3 docs, "PUT Object" (the key test$file.text is percent-encoded once, a header with a space-free value, a body hash)
        sigv4_input in;
        in.method = "PUT"; in.canonical_uri = "/test%24file.text";
        in.headers = { { "Host", "examplebucket.s3.amazonaws.com" }, { "Date", "Fri, 24 May 2013 00:00:00 GMT" }, { "x-amz-date", "20130524T000000Z" }, { "x-amz-storage-class", "REDUCED_REDUNDANCY" },
                       { "x-amz-content-sha256", "44ce7dd67c959e0d3524ffac1771dfbba87d2b6b4b4e99e42034a8b803f8b072" } };
        in.payload_hash = "44ce7dd67c959e0d3524ffac1771dfbba87d2b6b4b4e99e42034a8b803f8b072";
        in.amz_date = "20130524T000000Z"; in.region = "us-east-1"; in.service = "s3"; in.access_key = "AKIAIOSFODNN7EXAMPLE"; in.secret_key = S3KEY;
        CHECK(sal_sha256_hex("Welcome to Amazon S3.") == in.payload_hash);
        const sigv4_output o = sigv4_sign(in);
        CHECK(o.signature == "98ad721746da40c64f1a55b78f14c238d841ea1380cd77a1b5971af0ece108bd");
        CHECK(s3_uri_encode("/test$file.text", false) == "/test%24file.text");
    }
    {   // Amazon S3 docs, "GET Bucket (List Objects)" with a query string
        sigv4_input in;
        in.method = "GET"; in.canonical_uri = "/"; in.query = { { "max-keys", "2" }, { "prefix", "J" } };
        in.headers = { { "Host", "examplebucket.s3.amazonaws.com" }, { "x-amz-content-sha256", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" }, { "x-amz-date", "20130524T000000Z" } };
        in.payload_hash = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
        in.amz_date = "20130524T000000Z"; in.region = "us-east-1"; in.service = "s3"; in.access_key = "AKIAIOSFODNN7EXAMPLE"; in.secret_key = S3KEY;
        CHECK(sigv4_sign(in).signature == "34b48302e7b5fa45bde8084f4b7868a86f0a534bc59db6670ed5711ef69dc6f7");
    }
    // encoding rules
    CHECK(s3_uri_encode("a b/c~d-e_f.g", true) == "a%20b%2Fc~d-e_f.g");
    CHECK(s3_uri_encode("a b/c", false) == "a%20b/c");
    CHECK(s3_uri_encode("\xc3\xa9", true) == "%C3%A9");
}

// ---------------------------------------------------------------------------------------------------------------------------------
// fake server plumbing
// ---------------------------------------------------------------------------------------------------------------------------------
struct fake_server {
    pid_t pid = -1;
    int   port = 0;
    bool  tls = false;   // started with --tls-cert: only the client under test may talk to it (the admin helpers below speak plain HTTP)
    bool start(const std::string & script, const std::vector<std::string> & extra = {}) {
        int pfd[2];
        if (pipe(pfd) != 0) return false;
        pid = fork();
        if (pid == 0) {
            dup2(pfd[1], 1); close(pfd[0]);
            std::vector<std::string> a = { "python3", "-I", script, "--access-key", ACCESS_KEY, "--secret-key", SECRET_KEY };
            for (auto & e : extra) a.push_back(e);
            std::vector<char *> av;
            for (auto & s : a) av.push_back((char *) s.c_str());
            av.push_back(nullptr);
            execvp("python3", av.data());
            _exit(127);
        }
        close(pfd[1]);
        char buf[64] = {0};
        size_t n = 0;
        while (n < sizeof buf - 1) { char c; if (read(pfd[0], &c, 1) != 1) break; if (c == '\n') break; buf[n++] = c; }
        close(pfd[0]);
        return sscanf(buf, "PORT %d", &port) == 1;
    }
    ~fake_server() { if (pid > 0) { kill(pid, SIGTERM); int st; waitpid(pid, &st, 0); } }
    std::string url() const { return std::string(tls ? "https" : "http") + "://127.0.0.1:" + std::to_string(port); }
    void faults(const std::string & json) { httplib::Client c("127.0.0.1", port); auto r = c.Post("/__fault", json, "application/json"); CHECK(r && r->status == 200); }
    std::string get(const std::string & path) { httplib::Client c("127.0.0.1", port); auto r = c.Get(path); return r ? r->body : ""; }
    int count_requests(const std::string & method, const std::string & contains) {   // from /__stats
        const std::string s = get("/__stats");
        int n = 0;
        size_t p = 0;
        while ((p = s.find("{\"method\": \"" + method + "\"", p)) != std::string::npos) {
            const size_t e = s.find('}', p);
            if (s.substr(p, e - p).find(contains) != std::string::npos) ++n;
            p = e;
        }
        return n;
    }
    std::string object_sha256(const std::string & key) {
        const std::string s = get("/__objects");
        size_t p = s.find("\"" + key + "\"");
        if (p == std::string::npos) return "";
        p = s.find("\"sha256\": \"", p);
        return p == std::string::npos ? "" : s.substr(p + 11, 64);
    }
    bool has_object(const std::string & key) { return get("/__objects").find("\"" + key + "\": {\"size\"") != std::string::npos; }
};

static std::string tmpdir() { char t[] = "/tmp/s3test-XXXXXX"; if (!mkdtemp(t)) abort(); return t; }
static void write_file(const std::string & p, size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::string d(n, '\0');
    for (auto & c : d) c = (char) rng();
    FILE * f = fopen(p.c_str(), "wb"); fwrite(d.data(), 1, d.size(), f); fclose(f);
}
static std::string file_sha(const std::string & p) { std::string h; sal_sha256_file(p, &h, nullptr, nullptr); return h; }

static s3b_config make_cfg(const fake_server & s) {
    s3b_config c;
    c.endpoint = s.url(); c.region = "us-east-1"; c.bucket = "ckpt-bucket"; c.path_style = true;
    c.cred.access_key = ACCESS_KEY; c.cred.secret_key = SECRET_KEY;
    c.part_size = 5u << 20;
    c.backoff_ms = 5; c.backoff_max_ms = 20; c.max_attempts = 5; c.timeout_s = 20;
    if (getenv("S3T_TRACE")) c.fault_hook = [](const std::string & m, const std::string & t, int a) { fprintf(stderr, "  -> %s %s (attempt %d)\n", m.c_str(), t.c_str(), a); return std::string(); };
    return c;
}

static void test_client(fake_server & srv) {
    const std::string d = tmpdir();
    s3b_config cfg = make_cfg(srv);
    s3b_client cl(cfg);
    // small object round trip (the server verified the signature, the payload hash and Content-MD5 or this would be a 403 / 400)
    write_file(d + "/small.bin", 100000, 1);
    s3_result r = cl.upload_file("t/small.bin", d + "/small.bin");
    CHECKM(r.ok && r.attempts == 1, r.error);
    CHECK(srv.object_sha256("t/small.bin") == file_sha(d + "/small.bin"));
    r = cl.download_file("t/small.bin", d + "/small.dl", 100000, file_sha(d + "/small.bin"));
    CHECKM(r.ok, r.error);
    CHECK(file_sha(d + "/small.dl") == file_sha(d + "/small.bin"));
    // a key that needs encoding
    r = cl.put_bytes("t/with space & plus+ünï.txt", "hello");
    CHECKM(r.ok, r.error);
    std::string got; r = cl.get_bytes("t/with space & plus+ünï.txt", &got); CHECK(r.ok && got == "hello");
    // wrong secret: 403 at once, with advice, no retries
    { s3b_config bad = cfg; bad.cred.secret_key = "not-the-secret-000"; s3b_client c2(bad); r = c2.put_bytes("t/x", "x"); CHECK(!r.ok && r.status == 403 && r.attempts == 1 && r.error.find("SignatureDoesNotMatch") != std::string::npos); }
    // multipart assembly: 12 MiB in 5 MiB parts = 3 parts, the object equals the file, the ETag is the MD5-of-MD5s
    write_file(d + "/big.bin", 12u << 20, 2);
    uint64_t sent = 0;
    r = cl.upload_file("t/big.bin", d + "/big.bin", { { "sha256", "abc" } }, &sent);
    CHECKM(r.ok, r.error);
    CHECK(sent == (12u << 20));
    CHECK(srv.object_sha256("t/big.bin") == file_sha(d + "/big.bin"));
    CHECK(srv.get("/__objects").find("-3\"") != std::string::npos);
    CHECK(srv.count_requests("PUT", "partNumber") == 3);
    // download it back with the end-to-end hash
    r = cl.download_file("t/big.bin", d + "/big.dl", 12u << 20, file_sha(d + "/big.bin"));
    CHECKM(r.ok, r.error);
    // listing with pagination (the server pages at 2 keys) and a delimiter
    for (int i = 0; i < 5; ++i) cl.put_bytes("l/ckpt-000" + std::to_string(i) + "/a", "x");
    std::vector<s3_object> objs; std::vector<std::string> pre;
    r = cl.list("l/", "", &objs, nullptr); CHECK(r.ok && objs.size() == 5);
    r = cl.list("l/", "/", nullptr, &pre); CHECK(r.ok && pre.size() == 5 && pre[0] == "l/ckpt-0000/");
    r = cl.delete_object("l/ckpt-0000/a"); CHECK(r.ok); objs.clear(); cl.list("l/", "", &objs, nullptr); CHECK(objs.size() == 4);
    // a missing object
    r = cl.head_object("nope", nullptr, nullptr); CHECK(!r.ok && r.status == 404 && r.attempts == 1);
}

static void test_failure_injection(fake_server & srv) {
    const std::string d = tmpdir();
    s3b_config cfg = make_cfg(srv);
    s3b_client cl(cfg);
    write_file(d + "/f.bin", 12u << 20, 3);
    const std::string want = file_sha(d + "/f.bin");
    struct { const char * name; const char * json; int min_attempts; } cases[] = {
        { "500 on part 2 twice",       "[{\"match\":{\"method\":\"PUT\",\"contains\":\"partNumber=2\"},\"action\":\"status_500\",\"times\":2}]", 3 },
        { "503 SlowDown on part 1",    "[{\"match\":{\"method\":\"PUT\",\"contains\":\"partNumber=1\"},\"action\":\"status_503\",\"times\":1}]", 2 },
        { "connection dropped mid-part","[{\"match\":{\"method\":\"PUT\",\"contains\":\"partNumber=3\"},\"action\":\"drop_mid_body\",\"times\":2}]", 3 },
        { "bit flipped in flight (BadDigest)", "[{\"match\":{\"method\":\"PUT\",\"contains\":\"partNumber=2\"},\"action\":\"corrupt_put\",\"times\":1}]", 2 },
        { "wrong part ETag",           "[{\"match\":{\"method\":\"PUT\",\"contains\":\"partNumber=1\"},\"action\":\"wrong_etag\",\"times\":1}]", 2 },
        { "COMPLETE answers 200 + Error", "[{\"match\":{\"method\":\"POST\",\"contains\":\"uploadId\"},\"action\":\"complete_200_error\",\"times\":1}]", 2 },
        { "wrong final ETag",          "[{\"match\":{\"method\":\"POST\",\"contains\":\"uploadId\"},\"action\":\"wrong_etag\",\"times\":1}]", 2 },
    };
    int ci = 0;
    for (auto & c : cases) {
        const std::string key = "f/obj" + std::to_string(ci++);
        const int parts0 = srv.count_requests("PUT", "partNumber"), completes0 = srv.count_requests("POST", "uploadId");
        srv.faults(c.json);
        uint64_t sent = 0;
        s3_result r = cl.upload_file(key, d + "/f.bin", {}, &sent);
        CHECKM(r.ok, std::string(c.name) + ": " + r.error);
        CHECKM(srv.object_sha256(key) == want, std::string(c.name) + ": the stored object differs from the file");
        // the injected fault must have been SEEN and retried: more requests than a clean upload makes (3 parts + 1 complete)
        const int parts = srv.count_requests("PUT", "partNumber") - parts0, completes = srv.count_requests("POST", "uploadId") - completes0;
        CHECKM(parts + completes > 4, std::string(c.name) + ": no retry happened (" + std::to_string(parts) + " part requests, " + std::to_string(completes) + " complete requests)");
        printf("  %-38s survived (%d part requests for 3 parts, %d complete request(s))\n", c.name, parts, completes);
        srv.faults("[]");
    }
    // every attempt fails: the error says so, after exactly max_attempts
    {
        srv.faults("[{\"match\":{\"method\":\"PUT\",\"contains\":\"partNumber=2\"},\"action\":\"status_500\",\"times\":1000}]");
        const int before_p1 = srv.count_requests("PUT", "partNumber=1");
        s3_result r = cl.upload_file("f/exhaust", d + "/f.bin");
        CHECK(!r.ok && r.attempts == cfg.max_attempts && r.error.find("HTTP 500") != std::string::npos);
        CHECK(!srv.has_object("f/exhaust"));
        // RESUMABLE: part 1 is at the store; the next run, with the store healthy again, does not send it again
        srv.faults("[]");
        r = cl.upload_file("f/exhaust", d + "/f.bin");
        CHECKM(r.ok, r.error);
        CHECK(srv.object_sha256("f/exhaust") == want);
        CHECKM(srv.count_requests("PUT", "partNumber=1") == before_p1 + 1, "part 1 was uploaded " + std::to_string(srv.count_requests("PUT", "partNumber=1") - before_p1) + " times for one object");
    }
    // downloads: a truncated body resumes with a Range request and ends byte-identical
    {
        srv.faults("[{\"match\":{\"method\":\"GET\",\"contains\":\"f/obj0\"},\"action\":\"truncate_get\",\"times\":2}]");
        s3_result r = cl.download_file("f/obj0", d + "/dl0", 12u << 20, want);
        CHECKM(r.ok, r.error);
        CHECK(file_sha(d + "/dl0") == want);
        srv.faults("[]");
    }
    // bit rot at rest: the upload "succeeds", only the end-to-end SHA-256 finds it, and the download refuses to call that a success
    {
        srv.faults("[{\"match\":{\"method\":\"PUT\",\"contains\":\"rot\"},\"action\":\"store_corrupt\",\"times\":1}]");
        write_file(d + "/rot.bin", 50000, 4);
        s3_result r = cl.upload_file("f/rot", d + "/rot.bin");
        CHECK(r.ok);   // MD5 of what was sent matches what the store computed; the store then damaged it
        srv.faults("[]");
        r = cl.download_file("f/rot", d + "/rot.dl", 50000, file_sha(d + "/rot.bin"));
        CHECK(!r.ok && r.error.find("SHA-256") != std::string::npos);
        CHECK(access((d + "/rot.dl").c_str(), F_OK) != 0);   // the bad bytes are not left behind as a download
    }
    // the fault hook of the client itself (used by the trainer tests): a network error before the request
    {
        s3b_config c2 = cfg; int n = 0;
        c2.fault_hook = [&](const std::string &, const std::string &, int) { return ++n <= 2 ? std::string("simulated reset") : std::string(); };
        s3b_client c3(c2);
        s3_result r = c3.put_bytes("f/hook", "abc");
        CHECK(r.ok && r.attempts == 3);
    }
}


// P3d: the retry paths with a 503 SlowDown (and a reply lost AFTER the store acted) on every kind of request, and the paginated stale-upload sweep
static void test_p3_retry_and_stale(fake_server & srv) {
    const std::string d = tmpdir();
    s3b_config cfg = make_cfg(srv);
    s3b_client cl(cfg);
    write_file(d + "/f.bin", 12u << 20, 21);
    const std::string want = file_sha(d + "/f.bin");
    // 503 SlowDown on each verb of an upload / download / list / delete / head: the operation succeeds after retries
    struct { const char * name; const char * json; } slow[] = {
        { "CREATE multipart", "[{\"match\":{\"method\":\"POST\",\"contains\":\"uploads\"},\"action\":\"status_503\",\"times\":2}]" },
        { "COMPLETE",         "[{\"match\":{\"method\":\"POST\",\"contains\":\"uploadId\"},\"action\":\"status_503\",\"times\":2}]" },
        { "every part",       "[{\"match\":{\"method\":\"PUT\",\"contains\":\"partNumber\"},\"action\":\"status_503\",\"times\":3}]" },
        { "HEAD after",       "[{\"match\":{\"method\":\"HEAD\",\"contains\":\"s503\"},\"action\":\"status_503\",\"times\":2}]" },
    };
    int i = 0;
    for (auto & c : slow) {
        const std::string key = "s503/obj" + std::to_string(i++);
        srv.faults(c.json);
        s3_result r = cl.upload_file(key, d + "/f.bin");
        CHECKM(r.ok, std::string(c.name) + ": " + r.error);
        CHECKM(srv.object_sha256(key) == want, std::string(c.name) + ": the object differs");
        srv.faults("[]");
    }
    {   // GET / list / delete under SlowDown
        srv.faults("[{\"match\":{\"method\":\"GET\",\"contains\":\"s503/obj0\"},\"action\":\"status_503\",\"times\":2}]");
        s3_result r = cl.download_file("s503/obj0", d + "/dl", 12u << 20, want);
        CHECKM(r.ok && file_sha(d + "/dl") == want, r.error);
        srv.faults("[{\"match\":{\"method\":\"GET\",\"contains\":\"prefix\"},\"action\":\"status_503\",\"times\":2}]");
        std::vector<s3_object> objs;
        r = cl.list("s503/", "", &objs, nullptr);
        CHECKM(r.ok && objs.size() == 4, r.error);
        srv.faults("[{\"match\":{\"method\":\"DELETE\",\"contains\":\"s503/obj3\"},\"action\":\"status_503\",\"times\":2}]");
        r = cl.delete_object("s503/obj3");
        CHECKM(r.ok, r.error);
        srv.faults("[]");
    }
    // a reply lost AFTER the store acted: COMPLETE took effect, the client never heard, the retry finds the upload gone and the object proves it
    {
        s3b_config c2 = cfg; int lost = 0;
        c2.after_hook = [&](const std::string & m, const std::string & t, int, int) { if (m == "POST" && t.find("uploadId") != std::string::npos && lost++ == 0) return std::string("connection reset after the store completed the upload"); return std::string(); };
        s3b_client c3(c2);
        s3_result r = c3.upload_file("lost/complete", d + "/f.bin");
        CHECKM(r.ok, r.error);
        CHECK(lost >= 2);
        CHECK(srv.object_sha256("lost/complete") == want);
        // DELETE whose answer was lost: the retry gets 404 and that is success (the object is gone)
        int dl = 0;
        c2.after_hook = [&](const std::string & m, const std::string &, int, int) { return (m == "DELETE" && dl++ == 0) ? std::string("reset") : std::string(); };
        s3b_client c4(c2);
        r = c4.delete_object("lost/complete");
        CHECKM(r.ok, r.error);
        CHECK(!srv.has_object("lost/complete"));
    }
    // dropped upload and download connections (client-side fault hook: nothing reaches the store on those attempts) and a download interrupted in the body
    {
        s3b_config c2 = cfg; int n = 0;
        c2.fault_hook = [&](const std::string & m, const std::string & t, int) { return (m == "PUT" && t.find("partNumber=2") != std::string::npos && n++ < 2) ? std::string("dropped upload connection") : std::string(); };
        s3b_client c3(c2);
        s3_result r = c3.upload_file("drop/up", d + "/f.bin");
        CHECKM(r.ok, r.error);
        CHECK(srv.object_sha256("drop/up") == want);
        srv.faults("[{\"match\":{\"method\":\"GET\",\"contains\":\"drop/up\"},\"action\":\"truncate_get\",\"times\":3}]");
        r = cl.download_file("drop/up", d + "/drop.dl", 12u << 20, want);
        CHECKM(r.ok && file_sha(d + "/drop.dl") == want, r.error);   // resumed with Range after each truncation
        srv.faults("[]");
    }
    // exhausted retries end in a bounded, named failure, not a hang
    {
        s3b_config c2 = cfg; c2.max_attempts = 3;
        srv.faults("[{\"match\":{\"method\":\"PUT\",\"contains\":\"never\"},\"action\":\"status_503\",\"times\":100}]");
        s3b_client c3(c2);
        s3_result r = c3.put_bytes("never/ok", "x");
        CHECK(!r.ok && r.attempts == 3 && r.status == 503 && r.error.find("SlowDown") != std::string::npos);
        srv.faults("[]");
    }
    // stale multipart uploads: 7 unfinished uploads, the store lists 3 per page; the sweep follows the markers over every page
    {
        fake_server pg;
        CHECK(pg.start(g_script, { "--max-uploads", "3", "--allow-small-parts" }));
        s3b_config c2 = make_cfg(pg);
        s3b_client c3(c2);
        write_file(d + "/two.bin", 6u << 20, 22);
        int started = 0;
        for (int k = 0; k < 7; ++k) {
            s3b_config c4 = c2; c4.max_attempts = 1;
            c4.fault_hook = [](const std::string & m, const std::string & t, int) { return (m == "PUT" && t.find("partNumber=2") != std::string::npos) ? std::string("crash before part 2") : std::string(); };
            s3b_client c5(c4);
            if (!c5.upload_file("stale/run" + std::to_string(k) + "/state.bin", d + "/two.bin").ok) ++started;
        }
        CHECK(started == 7);
        CHECK(pg.get("/__objects").find("\"__uploads\"") != std::string::npos);
        // the age filter: nothing is older than an hour yet
        int n = -1;
        s3_result r = c3.abort_stale_uploads("stale/", 3600, &n);
        CHECKM(r.ok && n == 0, r.error + " aborted " + std::to_string(n));
        {   httplib::Client hc("127.0.0.1", pg.port); auto rr = hc.Post("/__age_uploads?seconds=7200", "", "application/json"); CHECK(rr && rr->status == 200); }
        int before = pg.count_requests("GET", "uploads");
        r = c3.abort_stale_uploads("stale/", 3600, &n);
        CHECKM(r.ok && n == 7, r.error + " aborted " + std::to_string(n));
        CHECK(pg.count_requests("GET", "uploads") - before >= 3);   // 7 uploads at 3 per page: three listing requests at least
        CHECK(pg.get("/__objects").find("\"parts\"") == std::string::npos);   // nothing left unfinished
        // the uploader does it once at the start (and keeps a recent upload of the same prefix)
        s3b_config c6 = c2; c6.max_attempts = 1;
        c6.fault_hook = [](const std::string & m, const std::string & t, int) { return (m == "PUT" && t.find("partNumber=2") != std::string::npos) ? std::string("crash") : std::string(); };
        s3b_client(c6).upload_file("stale/recent/state.bin", d + "/two.bin");
        ckpt_backup_options o; o.cfg = c2; o.prefix = "stale"; o.async = false; o.stale_upload_age_s = 3600;
        { ckpt_backup bk(o); }
        CHECK(pg.get("/__objects").find("stale/recent/state.bin") != std::string::npos);   // a young upload is kept: it may still be resumed
        {   httplib::Client hc("127.0.0.1", pg.port); auto rr = hc.Post("/__strip_initiated", "", "application/json"); CHECK(rr && rr->status == 200); }
        int m3 = -1;
        CHECK(c3.abort_stale_uploads("stale/", 3600, &m3).ok && m3 == 0);   // no timestamp = unknown age = kept
        int m2 = -1;
        CHECK(c3.abort_stale_uploads("stale/", 0, &m2).ok && m2 == 1);   // age 0 = all
    }
}

static std::string make_ckpt(const std::string & root, int64_t step, size_t bytes) {
    sckp_saver sv; sv.opt.root = root;
    std::vector<std::pair<int, std::function<bool(sckp_file_writer &, std::string *)>>> ranks;
    ranks.push_back({ 0, [&](sckp_file_writer & w, std::string * e) { std::vector<char> v(bytes, (char) step); return w.add("param.x", "u8", { (int64_t) bytes }, v.data(), v.size(), e); } });
    sckp_identity id; id.model_id = "m"; id.config_hash = "c"; id.world_size = 1; id.layout = "replicated";
    std::string dir, err;
    if (!sv.save(step, id, { { "epoch", "0" } }, ranks, &dir, &err)) { fprintf(stderr, "make_ckpt: %s\n", err.c_str()); abort(); }
    return dir;
}

static void test_uploader(fake_server & srv) {
    const std::string d = tmpdir();
    s3b_config cfg = make_cfg(srv);
    // synchronous upload, manifest last, then restore on a "different machine" (a fresh directory)
    {
        ckpt_backup_options o; o.cfg = cfg; o.prefix = "run1"; o.async = false;
        ckpt_backup up(o);
        const std::string c1 = make_ckpt(d + "/local", 10, 7u << 20);
        up.enqueue(c1);
        CHECKM(!up.failed(), up.last_error());
        CHECK(srv.has_object("run1/ckpt-0000000010/manifest.json") && srv.has_object("run1/ckpt-0000000010/state-rank0000.sckp"));
        {   // the manifest is the commit marker: it is the LAST object written of the checkpoint
            const std::string st = srv.get("/__stats");
            const size_t last_state = st.rfind("\"PUT\", \"path\": \"/ckpt-bucket/run1/ckpt-0000000010/state-rank0000.sckp\""), man = st.find("\"PUT\", \"path\": \"/ckpt-bucket/run1/ckpt-0000000010/manifest.json\"");
            CHECK(last_state != std::string::npos && man != std::string::npos && man > last_state);
        }
        // restore
        std::string out, err;
        s3_url u; CHECK(s3_parse_url("s3://ckpt-bucket/run1/ckpt-0000000010", &u, &err));
        CHECKM(s3_restore_checkpoint(cfg, u, d + "/restored", &out, &err), err);
        CHECK(out == d + "/restored/ckpt-0000000010");
        CHECKM(sckp_verify(out, nullptr, &err), err);
        CHECK(file_sha(out + "/state-rank0000.sckp") == file_sha(c1 + "/state-rank0000.sckp"));
        // the prefix form picks the newest complete checkpoint
        const std::string c2 = make_ckpt(d + "/local", 20, 6u << 20);
        up.enqueue(c2);
        s3_url u2; s3_parse_url("s3://ckpt-bucket/run1", &u2, &err);
        CHECKM(s3_restore_checkpoint(cfg, u2, d + "/restored2", &out, &err), err);
        CHECK(out == d + "/restored2/ckpt-0000000020");
        // a checkpoint with files but no manifest (an upload that died before the commit marker) is skipped
        { s3b_client cl(cfg); cl.put_bytes("run1/ckpt-0000000030/state-rank0000.sckp", "junk"); }
        CHECKM(s3_restore_checkpoint(cfg, u2, d + "/restored3", &out, &err), err);
        CHECK(out == d + "/restored3/ckpt-0000000020");
        // bit rot at the store: the restore refuses and leaves no directory under the final name
        srv.faults("[]");
        { httplib::Client c("127.0.0.1", srv.port); std::string junk(6u << 20, 'z'); auto r = c.Post(("/__put?key=" + std::string("run1/ckpt-0000000020/state-rank0000.sckp")).c_str(), junk, "application/octet-stream"); CHECK(r && r->status == 200); }
        err.clear();
        CHECK(!s3_restore_checkpoint(cfg, u2, d + "/restored4", &out, &err));
        CHECKM(err.find("SHA-256") != std::string::npos || err.find("size") != std::string::npos || err.find("truncated") != std::string::npos, err);
        CHECK(access((d + "/restored4/ckpt-0000000020").c_str(), F_OK) != 0);
    }
    // remote retention: keep 2 of 4
    {
        ckpt_backup_options o; o.cfg = cfg; o.prefix = "ret"; o.async = false; o.keep_remote = 2;
        ckpt_backup up(o);
        for (int s = 1; s <= 4; ++s) up.enqueue(make_ckpt(d + "/ret", s * 100, 300000));
        CHECK(!srv.has_object("ret/ckpt-0000000100/manifest.json") && !srv.has_object("ret/ckpt-0000000200/state-rank0000.sckp"));
        CHECK(srv.has_object("ret/ckpt-0000000300/manifest.json") && srv.has_object("ret/ckpt-0000000400/manifest.json"));
    }
    // ASYNC: the trainer is not held up. The store is made slow (one second per request); enqueue returns at once, the upload completes later, and a checkpoint that
    // is queued or being read is pinned against local deletion
    {
        srv.faults("[{\"match\":{\"method\":\"PUT\"},\"action\":\"delay\",\"times\":1000}]");
        ckpt_backup_options o; o.cfg = cfg; o.prefix = "async"; o.async = true; o.max_pending = 2;
        ckpt_backup up(o);
        const std::string c1 = make_ckpt(d + "/as", 1, 200000);
        const auto t0 = std::chrono::steady_clock::now();
        up.enqueue(c1);
        const double blocked = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        CHECKM(blocked < 0.25, "enqueue blocked for " + std::to_string(blocked) + " s while the store takes >= 1 s per request");
        CHECK(up.pinned("ckpt-0000000001"));
        CHECK(!srv.has_object("async/ckpt-0000000001/manifest.json"));   // still in flight
        // three more while the first is uploading: with max_pending 2 the oldest waiting one is dropped, the trainer is never blocked
        const std::string c2 = make_ckpt(d + "/as", 2, 200000), c3 = make_ckpt(d + "/as", 3, 200000), c4 = make_ckpt(d + "/as", 4, 200000);
        const auto t1 = std::chrono::steady_clock::now();
        up.enqueue(c2); up.enqueue(c3); up.enqueue(c4);
        CHECK(std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count() < 0.25);
        CHECK(up.flush(120));
        CHECKM(!up.failed(), up.last_error());
        srv.faults("[]");
        CHECK(srv.has_object("async/ckpt-0000000001/manifest.json") && srv.has_object("async/ckpt-0000000004/manifest.json"));
        CHECK(!srv.has_object("async/ckpt-0000000002/manifest.json"));   // superseded while waiting
        CHECK(!up.pinned("ckpt-0000000001"));
    }
    // a failing upload is reported, does not throw, and does not wedge the queue
    {
        s3b_config bad = cfg; bad.cred.secret_key = "wrong-secret-value-1"; bad.max_attempts = 2;
        ckpt_backup_options o; o.cfg = bad; o.prefix = "bad"; o.async = true;
        ckpt_backup up(o);
        up.enqueue(make_ckpt(d + "/bad", 1, 1000));
        CHECK(up.flush(60));
        CHECK(up.failed() && up.last_error().find("403") != std::string::npos);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// the secret never reaches a log
// ---------------------------------------------------------------------------------------------------------------------------------
static void test_secret_never_logged(fake_server & srv) {
    s3_log_clear_secrets();
    { std::lock_guard<std::mutex> l(g_log_mu); g_log.clear(); }
    s3_set_log_sink(sink);
    const std::string d = tmpdir();
    s3b_config cfg = make_cfg(srv);
    s3_log_register_secret(SECRET_KEY); s3_log_register_secret(ACCESS_KEY);
    std::string everything;   // every error string too
    {
        // verbose failure paths: retries, a 403, a corrupted store, a failing upload
        srv.faults("[{\"match\":{\"method\":\"PUT\"},\"action\":\"status_500\",\"times\":3},{\"match\":{\"method\":\"PUT\"},\"action\":\"drop_mid_body\",\"times\":1}]");
        s3b_client cl(cfg);
        write_file(d + "/a.bin", 6u << 20, 5);
        s3_result r = cl.upload_file("sec/a", d + "/a.bin"); everything += r.error;
        srv.faults("[]");
        s3b_config bad = cfg; bad.cred.secret_key = std::string("x") + SECRET_KEY;   // wrong, but CONTAINS the real secret
        s3b_client c2(bad);
        r = c2.put_bytes("sec/b", "b"); everything += r.error;
        // a message that carries the secret on purpose: the redactor must remove it in every form a URL or header would give it
        s3_log("config dump: secret=%s access=%s", SECRET_KEY, ACCESS_KEY);
        s3_log("url form: %s", s3_uri_encode(SECRET_KEY, true).c_str());
        s3_log("basic form: %s", sal_base64(SECRET_KEY, strlen(SECRET_KEY)).c_str());
        ckpt_backup_options o; o.cfg = bad; o.prefix = "sec"; o.async = false;
        ckpt_backup up(o);
        up.enqueue(make_ckpt(d + "/sec", 1, 1000));
        everything += up.last_error();
    }
    std::string log;
    { std::lock_guard<std::mutex> l(g_log_mu); log = g_log; }
    CHECK(log.size() > 200);   // the scenario really logged (retries, failures)
    CHECK(log.find(SECRET_KEY) == std::string::npos);
    CHECK(log.find(ACCESS_KEY) == std::string::npos);
    CHECK(log.find(s3_uri_encode(SECRET_KEY, true)) == std::string::npos);
    CHECK(log.find(sal_base64(SECRET_KEY, strlen(SECRET_KEY))) == std::string::npos);
    CHECK(everything.find(SECRET_KEY) == std::string::npos && everything.find(ACCESS_KEY) == std::string::npos);
    CHECK(log.find("***") != std::string::npos);
    // the checkpoint files and the manifest carry no credentials either
    const std::string man = d + "/sec/ckpt-0000000001/manifest.json";
    std::string mt; { FILE * f = fopen(man.c_str(), "rb"); char b[4096]; size_t n; while (f && (n = fread(b, 1, sizeof b, f)) > 0) mt.append(b, n); if (f) fclose(f); }
    CHECK(!mt.empty() && mt.find(SECRET_KEY) == std::string::npos && mt.find(ACCESS_KEY) == std::string::npos);
    s3_set_log_sink(nullptr);
}

static void test_credentials() {
    s3_log_clear_secrets();
    for (const char * v : { "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "S3-compatible object storage_S3_ACCESS_KEY", "S3-compatible object storage_S3_SECRET_KEY", "S3-compatible object storage_ACCESS_KEY_ID", "S3-compatible object storage_SECRET_ACCESS_KEY" }) unsetenv(v);
    s3_credentials c; std::string err;
    CHECK(!s3_load_credentials("", &c, &err) && err.find("AWS_ACCESS_KEY_ID") != std::string::npos);
    setenv("S3-compatible object storage_S3_ACCESS_KEY", "ovhak", 1); setenv("S3-compatible object storage_S3_SECRET_KEY", "ovhsecret1", 1);
    CHECK(s3_load_credentials("", &c, &err) && c.access_key == "ovhak" && c.secret_key == "ovhsecret1");
    setenv("AWS_ACCESS_KEY_ID", "awsak", 1); setenv("AWS_SECRET_ACCESS_KEY", "awssecret1", 1);
    CHECK(s3_load_credentials("", &c, &err) && c.access_key == "awsak");   // AWS_* wins over the S3-compatible object storage aliases
    for (const char * v : { "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "S3-compatible object storage_S3_ACCESS_KEY", "S3-compatible object storage_S3_SECRET_KEY" }) unsetenv(v);
    const std::string d = tmpdir();
    FILE * f = fopen((d + "/cred").c_str(), "w"); fputs("[default]\naws_access_key_id = fileak\naws_secret_access_key = filesecret1\n[other]\naws_access_key_id = no\n", f); fclose(f);
    chmod((d + "/cred").c_str(), 0600);
    CHECK(s3_load_credentials(d + "/cred", &c, &err) && c.access_key == "fileak" && c.secret_key == "filesecret1");
    CHECK(s3_redact("x filesecret1 y") == "x *** y");
    CHECK(!s3_load_credentials(d + "/missing", &c, &err));
    s3_url u; CHECK(s3_parse_url("s3://b/p/q/", &u, &err) && u.bucket == "b" && u.prefix == "p/q");
    CHECK(!s3_parse_url("http://b/p", &u, &err));
    s3_log_clear_secrets();
}


// ---------------------------------------------------------------------------------------------------------------------------------
// security: TLS verification, redirects, bounded memory / time, hostile listings and manifests
// ---------------------------------------------------------------------------------------------------------------------------------
static bool sh(const std::string & cmd) { return system((cmd + " >/dev/null 2>&1").c_str()) == 0; }

struct pki {   // a locally generated CA, a server certificate it signed, a SELF-SIGNED server certificate, and a certificate for another host name
    std::string dir;
    bool make() {
        dir = tmpdir();
        const std::string d = dir;
        bool ok = sh("openssl req -x509 -newkey rsa:2048 -nodes -keyout " + d + "/ca.key -out " + d + "/ca.pem -days 2 -subj /CN=llama-test-ca -addext basicConstraints=critical,CA:TRUE -addext keyUsage=critical,keyCertSign");
        auto leaf = [&](const std::string & name, const std::string & san) {
            FILE * f = fopen((d + "/" + name + ".ext").c_str(), "w"); fprintf(f, "subjectAltName=%s\n", san.c_str()); fclose(f);
            return sh("openssl req -newkey rsa:2048 -nodes -keyout " + d + "/" + name + ".key -out " + d + "/" + name + ".csr -subj /CN=" + name) &&
                   sh("openssl x509 -req -in " + d + "/" + name + ".csr -CA " + d + "/ca.pem -CAkey " + d + "/ca.key -CAcreateserial -out " + d + "/" + name + ".pem -days 2 -extfile " + d + "/" + name + ".ext");
        };
        ok = ok && leaf("good", "IP:127.0.0.1,DNS:localhost") && leaf("wronghost", "DNS:other.example");
        ok = ok && sh("openssl req -x509 -newkey rsa:2048 -nodes -keyout " + d + "/self.key -out " + d + "/self.pem -days 2 -subj /CN=localhost -addext subjectAltName=IP:127.0.0.1,DNS:localhost");
        return ok;
    }
    std::string ca() const { return dir + "/ca.pem"; }
};

static void test_tls() {
    pki p;
    if (!p.make()) { fprintf(stderr, "test-s3-backup: SKIP the TLS tests (no openssl command)\n"); return; }
    const std::string script = g_script;
    struct { const char * cert; const char * what; } servers[] = { { "good", "a certificate signed by the test CA" }, { "self", "a self-signed certificate" }, { "wronghost", "a CA-signed certificate for another host name" } };
    for (auto & sv : servers) {
        fake_server srv; srv.tls = true;
        if (!srv.start(script, { "--tls-cert", p.dir + "/" + sv.cert + ".pem", "--tls-key", p.dir + "/" + sv.cert + ".key", "--allow-small-parts" })) { CHECK(false); continue; }
        const bool trusted_ok = std::string(sv.cert) == "good";
        s3b_config cfg = make_cfg(srv);   // https://127.0.0.1:port, nothing else set: the DEFAULT policy
        cfg.max_attempts = 4;
        {   // 1. default: the certificate is verified against the system store (the test CA is not in it): refused, at once (no retry storm), nothing sent
            { std::lock_guard<std::mutex> l(g_log_mu); g_log.clear(); }
            s3b_client cl(cfg);
            const auto t0 = std::chrono::steady_clock::now();
            s3_result r = cl.put_bytes("tls/a", "payload-" + std::string(sv.cert));
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            CHECKM(!r.ok, std::string("default policy accepted ") + sv.what);
            CHECKM(r.attempts == 1 && secs < 3.0, "a certificate failure must not be retried: attempts " + std::to_string(r.attempts));
            CHECKM(r.error.find("certificate") != std::string::npos && r.error.find("--backup-ca-file") != std::string::npos, r.error);
        }
        {   // 2. an explicit CA file: only the certificate that chains to it AND names this host passes
            s3b_config c2 = cfg; c2.ca_file = p.ca();
            s3b_client cl(c2);
            s3_result r = cl.put_bytes("tls/b", "payload-" + std::string(sv.cert));
            CHECKM(r.ok == trusted_ok, std::string(sv.what) + " with the CA file: " + r.error);
            if (trusted_ok) { std::string got; r = cl.get_bytes("tls/b", &got); CHECK(r.ok && got == "payload-good"); }
            else CHECK(r.attempts == 1);
        }
        {   // 3. the explicit opt-out works, and says so
            { std::lock_guard<std::mutex> l(g_log_mu); g_log.clear(); }
            s3b_config c3 = cfg; c3.insecure = true;
            s3b_client cl(c3);
            s3_result r = cl.put_bytes("tls/c", "payload-insecure");
            CHECKM(r.ok, std::string(sv.what) + " with --backup-insecure: " + r.error);
            CHECK(g_log.find("certificate verification is OFF") != std::string::npos);
        }
        // 4. a restore refuses the same way (the whole checkpoint path goes through the same client)
        {
            std::string out, err; s3_url u; s3_parse_url("s3://ckpt-bucket/tls", &u, &err);
            CHECK(!s3_restore_checkpoint(cfg, u, tmpdir() + "/r", &out, &err) && err.find("certificate") != std::string::npos);
        }
    }
    // a good-certificate end to end checkpoint upload + restore over https with the local CA
    {
        fake_server srv; srv.tls = true;
        CHECK(srv.start(script, { "--tls-cert", p.dir + "/good.pem", "--tls-key", p.dir + "/good.key", "--allow-small-parts" }));
        s3b_config cfg = make_cfg(srv); cfg.ca_file = p.ca(); cfg.part_size = 5u << 20;
        const std::string d = tmpdir();
        ckpt_backup_options o; o.cfg = cfg; o.prefix = "tlsrun"; o.async = false;
        ckpt_backup up(o);
        const std::string c1 = make_ckpt(d + "/local", 3, 6u << 20);   // multipart over TLS
        up.enqueue(c1);
        CHECKM(!up.failed(), up.last_error());
        std::string out, err; s3_url u; s3_parse_url("s3://ckpt-bucket/tlsrun", &u, &err);
        CHECKM(s3_restore_checkpoint(cfg, u, d + "/restored", &out, &err), err);
        CHECK(file_sha(out + "/state-rank0000.sckp") == file_sha(c1 + "/state-rank0000.sckp"));
    }
}

static void test_redirect_and_limits(fake_server & srv) {
    const std::string d = tmpdir();
    s3b_config cfg = make_cfg(srv);
    // a redirect is an error, never followed: the signed request (and with it the proof of holding the key) is not replayed at a place the store names
    {
        srv.faults("[{\"match\":{\"method\":\"PUT\"},\"action\":\"redirect\",\"times\":1},{\"match\":{\"method\":\"GET\"},\"action\":\"redirect\",\"times\":1}]");
        s3b_client cl(cfg);
        s3_result r = cl.put_bytes("rd/a", "x");
        CHECK(!r.ok && r.status == 307 && r.attempts == 1);
        CHECKM(r.error.find("redirect") != std::string::npos, r.error);
        std::string got; r = cl.get_bytes("rd/a", &got);
        CHECK(!r.ok && r.status == 307);
        CHECK(srv.count_requests("GET", "__redirected") == 0 && srv.count_requests("PUT", "__redirected") == 0);
        srv.faults("[]");
    }
    // memory: a hostile body is cut at max_body_bytes instead of being collected
    {
        s3b_config c2 = cfg; c2.max_body_bytes = 1u << 20; c2.max_attempts = 2;
        s3b_client cl(c2);
        srv.faults("[{\"match\":{\"method\":\"GET\"},\"action\":\"big_body\",\"times\":5}]");
        std::string got; s3_result r = cl.get_bytes("rd/a", &got);
        CHECK(!r.ok); CHECK(got.size() <= (1u << 20));
        CHECKM(r.error.find("larger than") != std::string::npos, r.error);
        // a download is bounded by the size it expects (the manifest says how large the file is): the file never grows past it
        srv.faults("[{\"match\":{\"method\":\"GET\"},\"action\":\"big_body\",\"times\":5}]");
        r = cl.download_file("rd/a", d + "/dl.bin", 100000, "");
        CHECK(!r.ok);
        struct stat st; CHECK(stat((d + "/dl.bin").c_str(), &st) != 0 || (uint64_t) st.st_size <= 100000);
        srv.faults("[]");
    }
    // time: a store that dribbles bytes is stopped by the whole-request deadline, not held for the read timeout x the number of bytes
    {
        s3b_config c3 = cfg; c3.max_request_s = 2; c3.timeout_s = 20; c3.max_attempts = 1;
        s3b_client cl(c3);
        srv.faults("[{\"match\":{\"method\":\"GET\"},\"action\":\"slow_body\",\"times\":2}]");
        const auto t0 = std::chrono::steady_clock::now();
        std::string got; s3_result r = cl.get_bytes("rd/a", &got);
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        CHECK(!r.ok); CHECKM(secs < 8.0, "the slow store held the client for " + std::to_string(secs) + " s");
        srv.faults("[]");
    }
}

static void test_hostile_store(fake_server & srv) {
    const std::string d = tmpdir();
    s3b_config cfg = make_cfg(srv);
    CHECK(s3_valid_ckpt_name("ckpt-0000000042"));
    for (const char * bad : { "..", ".", "", "ckpt-42", "ckpt-000000004x", "ckpt-0000000042/", "ckpt-0000000042/..", "../ckpt-0000000042", "x-0000000042", "ckpt-00000000421" }) CHECKM(!s3_valid_ckpt_name(bad), bad);
    // 1. a listing that names a "checkpoint" ".." (its manifest is real and verifies): the restore must neither delete nor write anything outside local_root
    {
        const std::string c = make_ckpt(d + "/local", 5, 1000);
        s3b_client cl(cfg);
        const std::string base = "evil/ckpt-0000000005/../";
        std::string man; { FILE * f = fopen((c + "/manifest.json").c_str(), "rb"); char b[4096]; size_t n; while (f && (n = fread(b, 1, sizeof b, f)) > 0) man.append(b, n); if (f) fclose(f); }
        CHECK(cl.put_bytes(base + "manifest.json", man).ok);
        CHECK(cl.upload_file(base + "state-rank0000.sckp", c + "/state-rank0000.sckp").ok);
        const std::string area = tmpdir();
        write_file(area + "/sentinel.txt", 10, 1);
        std::string listing = "<?xml version='1.0'?><ListBucketResult><IsTruncated>false</IsTruncated><CommonPrefixes><Prefix>" + base + "</Prefix></CommonPrefixes></ListBucketResult>";
        { httplib::Client hc("127.0.0.1", srv.port); CHECK(hc.Post("/__listing", listing, "application/xml")); }
        std::string out, err; s3_url u; s3_parse_url("s3://ckpt-bucket/evil", &u, &err);
        const bool ok = s3_restore_checkpoint(cfg, u, area + "/root", &out, &err);
        { httplib::Client hc("127.0.0.1", srv.port); hc.Post("/__listing", "", "application/xml"); }
        struct stat st;
        CHECKM(stat((area + "/sentinel.txt").c_str(), &st) == 0, "a hostile listing made the restore delete outside its directory");
        CHECK(!ok);
        CHECKM(err.find("not a checkpoint name") != std::string::npos || err.find("unsafe") != std::string::npos, err);
        // nothing but (at most) the restore root was created next to the sentinel
        CHECK(stat((area + "/state-rank0000.sckp").c_str(), &st) != 0 && stat((area + "/manifest.json").c_str(), &st) != 0);
    }
    // 2. a listing that returns a prefix outside the one asked for is not followed either
    {
        std::string listing = "<?xml version='1.0'?><ListBucketResult><IsTruncated>false</IsTruncated><CommonPrefixes><Prefix>other/ckpt-0000000007/</Prefix></CommonPrefixes></ListBucketResult>";
        { httplib::Client hc("127.0.0.1", srv.port); CHECK(hc.Post("/__listing", listing, "application/xml")); }
        std::string out, err; s3_url u; s3_parse_url("s3://ckpt-bucket/evil", &u, &err);
        CHECK(!s3_restore_checkpoint(cfg, u, tmpdir() + "/root", &out, &err));
        { httplib::Client hc("127.0.0.1", srv.port); hc.Post("/__listing", "", "application/xml"); }
    }
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const std::string script = argc > 1 ? argv[1] : "tests/ckpt/fake_s3.py";
    g_script = script;
    test_sigv4_vectors();
    test_credentials();
    fake_server srv;
    if (!srv.start(script, { "--max-keys", "2", "--allow-small-parts" })) { fprintf(stderr, "cannot start %s\n", script.c_str()); return 2; }
    if (!getenv("S3T_TRACE")) s3_set_log_sink([](const std::string &) {});   // the retry chatter of the failure tests is not the test output
    test_client(srv);
    test_failure_injection(srv);
    test_p3_retry_and_stale(srv);
    test_uploader(srv);
    // virtual-hosted addressing: the bucket is in the Host header (bucket.127.0.0.1:port), the path has no bucket
    {
        s3b_config cfg = make_cfg(srv); cfg.path_style = false;
        s3b_client cl(cfg);
        s3_result r = cl.put_bytes("vh/obj", "virtual");
        CHECKM(r.ok, r.error);
        std::string got; r = cl.get_bytes("vh/obj", &got); CHECK(r.ok && got == "virtual");
    }
    test_secret_never_logged(srv);
    s3_set_log_sink(sink);
    test_redirect_and_limits(srv);
    test_hostile_store(srv);
    test_tls();
    s3_set_log_sink(nullptr);
    if (g_fail) { fprintf(stderr, "test-s3-backup: %d check(s) failed\n", g_fail); return 1; }
    printf("test-s3-backup: ok\n");
    return 0;
}
