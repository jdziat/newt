// Task 9: the LTX-2.5 pipeline wiring, from llama_video_diffusion_load
// down to the audio the server serves.
//
// This is a SEPARATE binary from test-ltx2 because it tests a different layer:
// test-ltx2 links llama-ltx2 and bites on the model primitives, this one
// links llama-video-diffusion and bites on the routing, the component
// discovery, the readiness rule and the audio hand-off. Nothing here re-tests
// the transformer.
//
// The checks that need real weights skip cleanly when LTX2_DIT_GGUF is unset;
// the routing and hand-off checks run unconditionally.

#include "llama-video-diffusion.h"

#include <cmath>
#include <cstdint>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <sys/stat.h>
#include <unistd.h>

#define TEST_ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAILED: %s\n  %s\n", #cond, msg); \
        return 1; \
    } \
} while(0)

#define TEST_PASS(name) printf("PASSED: %s\n", name)

// ---------------------------------------------------------------------------
// HONEST SKIP ACCOUNTING.
//
// The final whole-branch review counted 22 of this file's 56 checks as
// skippable when the model files are absent -- including EVERY check written to
// catch the lost-input bug and both golden-value regressions -- while main()
// printed "All tests passed" unconditionally. The five LTX2_*_GGUF paths are not
// set anywhere in CMakeLists.txt; they exist only as -D cache entries on the
// machine the work was done on. On any other machine `ctest` went green having
// verified nothing about the model, and nothing in the output said so.
//
// Two changes:
//   * every skip is COUNTED and the total is printed next to the pass line, so
//     a mostly-skipped run cannot look like a full one;
//   * LTX2_REQUIRE_REAL_WEIGHTS=1 turns every skip into a FAILURE, for release
//     gating. That is the mode in which a green result means what it says.
// ---------------------------------------------------------------------------
static int g_skipped = 0;

static bool require_real_weights(void) {
    const char * v = getenv("LTX2_REQUIRE_REAL_WEIGHTS");
    return v && v[0] && strcmp(v, "0") != 0;
}

// Returns what the calling test should return: 0 normally, 1 when real weights
// are required. Callers use `return test_skip(...)`.
static int test_skip(const char * fmt, ...) __attribute__((format(printf, 1, 2)));
static int test_skip(const char * fmt, ...) {
    va_list ap;
    g_skipped++;
    const bool hard = require_real_weights();
    fprintf(hard ? stderr : stdout, hard ? "FAILED (LTX2_REQUIRE_REAL_WEIGHTS=1) SKIPPED:" : "SKIPPED:");
    va_start(ap, fmt);
    vfprintf(hard ? stderr : stdout, fmt, ap);
    va_end(ap);
    return hard ? 1 : 0;
}

#ifndef LTX2_DIT_GGUF
#define LTX2_DIT_GGUF ""
#endif

static const char * real_dit(void) {
    const char * p = getenv("LTX2_DIT_GGUF");
    if (!p || !p[0]) { p = LTX2_DIT_GGUF; }
    if (!p || !p[0]) { return nullptr; }
    struct stat st;
    if (stat(p, &st) != 0) { return nullptr; }
    return p;
}

static int env_int(const char * k, int dflt) {
    const char * v = getenv(k);
    return (v && v[0]) ? atoi(v) : dflt;
}

// The fleet verifier's own silence floor -- MIN_RMS in
// deploy/deployment/roles/llama/files/gen-verify.py. Kept numerically equal on
// purpose: the two consumers must agree on what "silent" means, or a clip can
// pass here and be rejected on the fleet (or worse, the reverse).
static const double LTX2_MIN_AUDIO_RMS = 0.005;

// Standard base64 -> bytes. The test decodes what the CLIENT receives rather
// than reaching into the library, so the encoder and the 16-bit conversion are
// on the measured path too.
static bool b64_decode(const char * in, std::vector<unsigned char> & out) {
    auto val = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') { return c - 'A'; }
        if (c >= 'a' && c <= 'z') { return c - 'a' + 26; }
        if (c >= '0' && c <= '9') { return c - '0' + 52; }
        if (c == '+') { return 62; }
        if (c == '/') { return 63; }
        return -1;
    };
    const size_t n = strlen(in);
    if (n % 4 != 0) { return false; }
    out.clear();
    out.reserve(n / 4 * 3);
    for (size_t i = 0; i < n; i += 4) {
        int q[4];
        int pad = 0;
        for (int k = 0; k < 4; k++) {
            if (in[i + k] == '=') { q[k] = 0; pad++; continue; }
            q[k] = val(in[i + k]);
            if (q[k] < 0 || pad) { return false; }   // '=' may only trail
        }
        if (pad > 2) { return false; }
        const uint32_t v = ((uint32_t) q[0] << 18) | ((uint32_t) q[1] << 12) |
                           ((uint32_t) q[2] << 6)  |  (uint32_t) q[3];
        out.push_back((unsigned char) ((v >> 16) & 0xff));
        if (pad < 2) { out.push_back((unsigned char) ((v >> 8) & 0xff)); }
        if (pad < 1) { out.push_back((unsigned char) (v & 0xff)); }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Each missing component must fail AT LOAD, naming THAT component.
//
// Built by symlinking the real files into a scratch directory and withholding
// exactly one. The files are the real ones, so the only thing that differs
// between the passing case and each failing case is which symlink exists --
// nothing else can be responsible for the refusal.
//
// WHY EACH ONE SEPARATELY, AND WHY THE MESSAGE IS PARSED. Withholding all three
// at once and asserting "it refused" is the check that cannot bite: with the
// discovery gate deleted entirely, ltx2_load would still fail (on an empty
// encoder path, or at the VAE attach) and the test would stay green while the
// operator got an unrelated message from three layers down. So each case
// asserts that the diagnosis names the component that IS missing and does NOT
// name the two that are present.
// ---------------------------------------------------------------------------
static bool cap_stderr_begin(int * saved) {
    fflush(stderr);
    *saved = dup(fileno(stderr));
    if (*saved < 0) { return false; }
    FILE * f = fopen("./ltx2-pipeline-stderr.txt", "w");
    if (!f) { close(*saved); return false; }
    dup2(fileno(f), fileno(stderr));
    fclose(f);
    return true;
}

static std::string cap_stderr_end(int saved) {
    fflush(stderr);
    dup2(saved, fileno(stderr));
    close(saved);
    std::string out;
    FILE * f = fopen("./ltx2-pipeline-stderr.txt", "rb");
    if (f) {
        char buf[4096];
        size_t n;
        while ((n = fread(buf, 1, sizeof(buf), f)) > 0) { out.append(buf, n); }
        fclose(f);
    }
    remove("./ltx2-pipeline-stderr.txt");
    return out;
}

static int test_missing_components_fail_at_load(void) {
    const char * dit = real_dit();
    if (!dit) {
        return test_skip(" test_missing_components_fail_at_load (no LTX2_DIT_GGUF)\n");
    }
    // The three companions, discovered the same way the loader does so this
    // test does not carry its own copy of the filenames.
    std::string base(dit);
    const size_t slash = base.find_last_of('/');
    const std::string src = (slash == std::string::npos ? std::string(".") : base.substr(0, slash))
                            + "/gguf";
    struct { const char * file; const char * names; const char * others[2]; } comp[3] = {
        { "ltx2-text-encoder-bf16.gguf",    "text encoder", { "video VAE", "audio decode chain" } },
        { "ltx2-video-conv-vae-bf16.gguf",  "conv video VAE", { "text encoder", "audio decode chain" } },
        { "ltx2-audio-vae-bf16.gguf",       "audio decode chain", { "text encoder", "conv video VAE" } },
    };
    for (const auto & e : comp) {
        struct stat st;
        if (stat((src + "/" + e.file).c_str(), &st) != 0) {
            return test_skip(" test_missing_components_fail_at_load (%s not on disk)\n", e.file);
        }
    }

    const char * dir = "./ltx2-partial-model";
    mkdir(dir, 0755);
    const std::string ditlink = std::string(dir) + "/LTX-2.5-Distilled-Q4_K_M.gguf";

    for (int withheld = 0; withheld < 3; withheld++) {
        unlink(ditlink.c_str());
        for (const auto & e : comp) { unlink((std::string(dir) + "/" + e.file).c_str()); }
        TEST_ASSERT(symlink(dit, ditlink.c_str()) == 0, "could not symlink the DiT");
        for (int i = 0; i < 3; i++) {
            if (i == withheld) { continue; }
            TEST_ASSERT(symlink((src + "/" + comp[i].file).c_str(),
                                (std::string(dir) + "/" + comp[i].file).c_str()) == 0,
                        "could not symlink a companion");
        }

        int saved = -1;
        TEST_ASSERT(cap_stderr_begin(&saved), "could not capture stderr");
        struct llama_video_ctx * ctx = llama_video_diffusion_load(ditlink.c_str());
        const std::string log = cap_stderr_end(saved);
        const bool refused = (ctx == nullptr);
        if (ctx) { llama_video_diffusion_free(ctx); }

        // Only the ONE line that enumerates the missing components is examined.
        // The surrounding prose mentions all three by design (it explains what
        // each is for), so searching the whole log would make the over-naming
        // check fire on every case and prove nothing.
        std::string listed;
        const size_t at = log.find("missing required component(s):");
        if (at != std::string::npos) {
            const size_t eol = log.find('\n', at);
            listed = log.substr(at, (eol == std::string::npos ? log.size() : eol) - at);
        }
        const bool named = listed.find(comp[withheld].names) != std::string::npos;
        const bool named_others =
            listed.find(comp[withheld].others[0]) != std::string::npos ||
            listed.find(comp[withheld].others[1]) != std::string::npos;
        printf("  withholding the %-19s -> refused=%d, named=%d, over-named=%d\n"
               "    listed: %s\n",
               comp[withheld].names, (int) refused, (int) named, (int) named_others,
               listed.empty() ? "(no component list printed)" : listed.c_str());

        TEST_ASSERT(refused,
                    "LTX-2.5 loaded with one required component missing. It would then have failed\n"
                    "  opaquely during generation, which is the failure this gate exists to prevent");
        TEST_ASSERT(named,
                    "the refusal did not name the component that is actually missing, so the\n"
                    "  operator cannot tell which of the three files to go and produce");
        TEST_ASSERT(!named_others,
                    "the refusal named a component that IS present. It is then not reading the\n"
                    "  discovery result and its naming carries no information");
    }

    unlink(ditlink.c_str());
    for (const auto & e : comp) { unlink((std::string(dir) + "/" + e.file).c_str()); }
    rmdir(dir);
    TEST_PASS("test_missing_components_fail_at_load");
    return 0;
}

// The hand-off is empty until a generation fills it, for every architecture.
// A non-null return here would mean the server could attach a track to a video
// that has none.
static int test_audio_handoff_is_empty_without_a_generation(void) {
    int rate = 12345;
    TEST_ASSERT(llama_video_diffusion_take_audio_wav_base64(nullptr, &rate) == nullptr,
                "the audio hand-off returned something for a null context");
    TEST_ASSERT(rate == 0, "the hand-off must zero the rate when it hands back nothing");

    const char * dit = real_dit();
    if (!dit) {
        printf("  (real-model half skipped: no LTX2_DIT_GGUF)\n");
        TEST_PASS("test_audio_handoff_is_empty_without_a_generation");
        return 0;
    }
    struct llama_video_ctx * ctx = llama_video_diffusion_load(dit);
    TEST_ASSERT(ctx != nullptr, "the real LTX-2.5 model would not load");
    rate = 999;
    char * b64 = llama_video_diffusion_take_audio_wav_base64(ctx, &rate);
    TEST_ASSERT(b64 == nullptr && rate == 0,
                "a freshly loaded context handed back an audio track. Nothing has generated");
    llama_video_diffusion_free(ctx);
    TEST_PASS("test_audio_handoff_is_empty_without_a_generation");
    return 0;
}

// ---------------------------------------------------------------------------
// Two quantisations of one component must not make the model unloadable.
//
// The ambiguity refusal is correct -- picking by directory order is worse than
// failing -- but the spec plans a Q8_0 alongside the bf16, and without a way
// out the operator's only remedy is to move files. The pin has to (a) resolve
// the ambiguity and (b) actually select the file named, not just unblock the
// scan and let it pick the other one.
//
// Built by symlinking a SECOND name for the same real file, which is what makes
// this checkable at all: the two paths differ, so the loader's own report says
// which one it took, and the load still succeeds because the bytes are valid.
// ---------------------------------------------------------------------------
static int test_two_quantisations_are_resolvable(void) {
    const char * dit = real_dit();
    if (!dit) {
        return test_skip(" test_two_quantisations_are_resolvable (no LTX2_DIT_GGUF)\n");
    }
    std::string base(dit);
    const size_t slash = base.find_last_of('/');
    const std::string src = (slash == std::string::npos ? std::string(".") : base.substr(0, slash))
                            + "/gguf";
    const char * files[3] = { "ltx2-text-encoder-bf16.gguf", "ltx2-video-conv-vae-bf16.gguf",
                              "ltx2-audio-vae-bf16.gguf" };
    for (const char * f : files) {
        struct stat st;
        if (stat((src + "/" + f).c_str(), &st) != 0) {
            return test_skip(" test_two_quantisations_are_resolvable (%s not on disk)\n", f);
        }
    }

    const char * dir = "./ltx2-two-quants";
    mkdir(dir, 0755);
    const std::string ditlink = std::string(dir) + "/LTX-2.5-Distilled-Q4_K_M.gguf";
    unlink(ditlink.c_str());
    TEST_ASSERT(symlink(dit, ditlink.c_str()) == 0, "could not symlink the DiT");
    for (const char * f : files) {
        const std::string dst = std::string(dir) + "/" + f;
        unlink(dst.c_str());
        TEST_ASSERT(symlink((src + "/" + f).c_str(), dst.c_str()) == 0, "could not symlink");
    }
    // The second quantisation. Same bytes, a name the same rule matches.
    const std::string dup = std::string(dir) + "/ltx2-video-conv-vae-Q8_0.gguf";
    unlink(dup.c_str());
    TEST_ASSERT(symlink((src + "/ltx2-video-conv-vae-bf16.gguf").c_str(), dup.c_str()) == 0,
                "could not symlink the second quantisation");

    // (a) Without a pin: refused, and the message must offer the way out.
    unsetenv("LLAMA_LTX2_VIDEO_VAE");
    int saved = -1;
    TEST_ASSERT(cap_stderr_begin(&saved), "could not capture stderr");
    struct llama_video_ctx * ctx = llama_video_diffusion_load(ditlink.c_str());
    const std::string log_amb = cap_stderr_end(saved);
    const bool refused = (ctx == nullptr);
    if (ctx) { llama_video_diffusion_free(ctx); }
    printf("  two quantisations, no pin -> refused=%d, names the override=%d\n",
           (int) refused, (int) (log_amb.find("LLAMA_LTX2_VIDEO_VAE") != std::string::npos));
    TEST_ASSERT(refused, "the loader picked between two matching files by directory order");
    TEST_ASSERT(log_amb.find("LLAMA_LTX2_VIDEO_VAE") != std::string::npos,
                "the ambiguity refusal does not tell the operator how to resolve it, which leaves\n"
                "  a routine two-quantisation install permanently unloadable");

    // (b) With a pin: loads, and takes THE PINNED PATH. Pinning the Q8_0 name
    // and then seeing the bf16 in the report would mean the pin only unblocked
    // the scan.
    setenv("LLAMA_LTX2_VIDEO_VAE", dup.c_str(), 1);
    TEST_ASSERT(cap_stderr_begin(&saved), "could not capture stderr");
    ctx = llama_video_diffusion_load(ditlink.c_str());
    const std::string log_pin = cap_stderr_end(saved);
    const bool loaded = (ctx != nullptr) && llama_video_diffusion_is_ready(ctx);
    if (ctx) { llama_video_diffusion_free(ctx); }
    const bool took_pin = log_pin.find("Video VAE:    " + dup) != std::string::npos;
    printf("  two quantisations, pinned  -> loaded=%d, used the pinned path=%d\n",
           (int) loaded, (int) took_pin);
    TEST_ASSERT(loaded, "pinning a component did not make the ambiguous install loadable");
    TEST_ASSERT(took_pin,
                "the pin unblocked the load but the loader did not use the path it was given.\n"
                "  It would then silently be running the other quantisation");
    unsetenv("LLAMA_LTX2_VIDEO_VAE");

    unlink(dup.c_str());
    for (const char * f : files) { unlink((std::string(dir) + "/" + f).c_str()); }
    unlink(ditlink.c_str());
    rmdir(dir);
    TEST_PASS("test_two_quantisations_are_resolvable");
    return 0;
}

// The real four-file load: routed to llama-ltx2, all components found,
// ready. `is_ready` is the flag the server gates on.
// THE ADAPTER CONTRACT, through the public loader. A merge is in place and
// irreversible and a merged model is indistinguishable from the base by
// inspection, so the things a caller can rely on are exactly these:
//   1. a converted adapter loads, and the context reports which file and scale
//   2. scale 0 is a legal identity control, still reported as that adapter
//   3. an adapter with one tensor that matches nothing FAILS THE WHOLE LOAD
//      (returns null) rather than half-applying
//   4. an empty lora_path is a plain load: no adapter reported
// Weight-level parity (scale 0 renders byte-identical to the base, scale 1
// does not) is asserted by the HTTP contract run on a GPU host, since there is
// no public weight accessor and a CPU render of a 15 GB DiT is not a unit test.
static int test_real_lora_merge_contract(void) {
    const char * dit     = real_dit();
    const char * good    = getenv("LTX2_LORA_GGUF");
    const char * partial = getenv("LTX2_LORA_PARTIAL_GGUF");
    if (!dit || !good || !good[0]) {
        return test_skip(" test_real_lora_merge_contract (no LTX2_DIT_GGUF / LTX2_LORA_GGUF)\n");
    }

    // 1. loads, and says so
    struct llama_video_ctx * ctx = llama_video_diffusion_load_with_lora(dit, good, 0.6f);
    TEST_ASSERT(ctx != nullptr, "load_with_lora returned null for a converted LTX-2.5 adapter");
    TEST_ASSERT(llama_video_diffusion_is_ready(ctx), "merged model reported not-ready");
    TEST_ASSERT(strcmp(llama_video_diffusion_lora_path(ctx), good) == 0,
                "lora_path does not report the adapter that was merged");
    TEST_ASSERT(llama_video_diffusion_lora_scale(ctx) == 0.6f,
                "lora_scale does not report the scale that was merged");
    llama_video_diffusion_free(ctx);

    // 2. scale 0 is legal and still identifies the adapter
    ctx = llama_video_diffusion_load_with_lora(dit, good, 0.0f);
    TEST_ASSERT(ctx != nullptr, "scale 0 must be a legal identity control, not a refusal");
    TEST_ASSERT(llama_video_diffusion_lora_scale(ctx) == 0.0f, "scale 0 not reported as 0");
    TEST_ASSERT(strcmp(llama_video_diffusion_lora_path(ctx), good) == 0,
                "scale 0 must still report the adapter it merged");
    llama_video_diffusion_free(ctx);

    // 3. partial adapter fails the whole load
    if (partial && partial[0]) {
        int saved = -1;
        TEST_ASSERT(cap_stderr_begin(&saved), "could not capture stderr");
        ctx = llama_video_diffusion_load_with_lora(dit, partial, 1.0f);
        const std::string log = cap_stderr_end(saved);
        TEST_ASSERT(ctx == nullptr,
                    "an adapter with an unmatched tensor must fail the load, not half-apply");
        TEST_ASSERT(log.find("did not merge cleanly") != std::string::npos ||
                    log.find("refusing") != std::string::npos,
                    "the refusal must say the adapter did not merge, not fail silently");
    } else {
        printf("  (LTX2_LORA_PARTIAL_GGUF unset: partial-adapter refusal not exercised)\n");
    }

    // 4. empty lora_path is a plain load
    ctx = llama_video_diffusion_load_with_lora(dit, "", 1.0f);
    TEST_ASSERT(ctx != nullptr, "empty lora_path must load the base model");
    TEST_ASSERT(llama_video_diffusion_lora_path(ctx)[0] == '\0',
                "a plain load must report no adapter");
    llama_video_diffusion_free(ctx);
    printf("PASSED: test_real_lora_merge_contract (merge, scale 0, %s, plain load)\n",
           (partial && partial[0]) ? "partial adapter refused" : "partial case not exercised");
    return 0;
}

static int test_real_load_is_ready(void) {
    const char * dit = real_dit();
    if (!dit) {
        return test_skip(" test_real_load_is_ready (no LTX2_DIT_GGUF)\n");
    }
    struct llama_video_ctx * ctx = llama_video_diffusion_load(dit);
    TEST_ASSERT(ctx != nullptr, "llama_video_diffusion_load returned null for LTX-2.5");
    TEST_ASSERT(llama_video_diffusion_is_ready(ctx),
                "LTX-2.5 loaded with every component present and still reported not-ready");
    const struct llama_video_params p = llama_video_diffusion_get_params(ctx);
    printf("  loaded LTX-2.5: type=%s %dx%d %d frames @ %d fps, %d steps, scheduler=%d pred=%d\n",
           llama_video_type_name(p.type), p.width, p.height, p.num_frames, p.fps,
           p.default_steps, (int) p.scheduler_type, (int) p.prediction_type);
    TEST_ASSERT(p.type == LLAMA_VIDEO_LTX2, "the model was not typed as LTX-2.5");
    // NOTE ON WHAT THIS CAN AND CANNOT SAY. The message here used to read "the
    // scheduler type did not come from the model's RectifiedFlowScheduler",
    // which names a PROVENANCE this assertion cannot observe:
    // src/llama-video-diffusion.cpp sets scheduler_type unconditionally for
    // LLAMA_VIDEO_LTX2, so the field would read FLOW_MATCH even if the
    // checkpoint's scheduler section were never opened. Provenance is checked in
    // test-ltx2's test_scheduler_config_is_read_not_assumed, which varies the
    // config and requires the loaded values to follow it. What is asserted here
    // is only that the pipeline hands the caller the flow-matching sampler --
    // which is still worth pinning, because an epsilon/DDIM default here would
    // silently run the wrong update rule.
    TEST_ASSERT(p.scheduler_type == LLAMA_SCHEDULER_FLOW_MATCH,
                "the pipeline did not report a flow-matching scheduler for LTX-2.5 (provenance is "
                "checked by test_scheduler_config_is_read_not_assumed, not here)");
    llama_video_diffusion_free(ctx);
    TEST_PASS("test_real_load_is_ready");
    return 0;
}

// ---------------------------------------------------------------------------
// End to end: prompt -> encoder -> connectors -> denoise loop -> both decoders,
// and the audio arrives at the hand-off the server reads.
//
// OFF BY DEFAULT (LTX2_E2E=1 to run) because it is a full generation: the
// 26 GB Gemma-4 tower plus a denoise loop over 48 blocks. LTX2_E2E_STEPS and
// LTX2_E2E_FRAMES keep it to something a test run can afford.
//
// WHAT IT CAN AND CANNOT PROVE. It proves the pieces are connected and that the
// two streams come out at the same duration; it does NOT and cannot assert that
// the video is good, because nothing offline can. The assertions are the ones
// that a broken connection would actually violate.
// ---------------------------------------------------------------------------
// A small deterministic RGB8 image with real structure, so "did the image steer
// it?" is answerable by looking at pixels rather than at a checksum.
static std::vector<unsigned char> make_cond_image(int w, int h) {
    std::vector<unsigned char> px((size_t) w * h * 3);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            unsigned char * p = &px[((size_t) y * w + x) * 3];
            const bool sky = y < h / 2;
            p[0] = (unsigned char) (sky ? 90  + 120 * (h / 2 - y) / (h / 2) : 80);
            p[1] = (unsigned char) (sky ? 150 : 40 + 150 * x / w);
            p[2] = (unsigned char) (sky ? 220 : 60);
            // one hard-edged bright disc, which no prompt would invent here
            const int dx = x - (3 * w) / 4, dy = y - h / 5;
            if (dx * dx + dy * dy < (h / 12) * (h / 12)) { p[0] = 255; p[1] = 240; p[2] = 180; }
        }
    }
    return px;
}

// F1: the server's DEFAULT `size` is derived from this function, so this is the
// thing that decides whether an img2vid request that omits `size` succeeds.
//
// It shipped as a hardcoded "512x512" while LTX-2.5 renders 768x512, which made
// the feature unreachable at its own defaults the moment `size` became
// load-bearing -- the identical bug class the same handler had already fixed for
// `frames`. The bite is that this must report the model's REAL size: a function
// that returned a constant would pass a mere non-zero check.
static int test_frame_size_is_the_models_not_a_constant(void) {
    const char * dit = real_dit();
    if (!dit) {
        return test_skip(" test_frame_size_is_the_models_not_a_constant (no LTX2_DIT_GGUF)\n");
    }
    struct llama_video_ctx * ctx = llama_video_diffusion_load(dit);
    TEST_ASSERT(ctx != nullptr && llama_video_diffusion_is_ready(ctx), "load failed");

    int w = 0, h = 0;
    llama_video_diffusion_frame_size(ctx, &w, &h);
    const struct llama_video_params p = llama_video_diffusion_get_params(ctx);
    printf("  frame_size reports %dx%d; the context renders %dx%d\n", w, h, p.width, p.height);

    TEST_ASSERT(w > 0 && h > 0, "frame_size reported nothing for a loaded context");
    TEST_ASSERT(w == p.width && h == p.height,
                "frame_size does not agree with the context's own render size. The server uses "
                "this BOTH as the default `size` and as the size it names in the 400 for a "
                "mismatched one, so a disagreement here means either the default is rejected by "
                "the very next check or the 400 tells the caller to retype a size that also fails");

    // AND IT MUST NOT BE 512x512 BY COINCIDENCE. That was the hardcoded value,
    // and a regression that reintroduced it would satisfy every check above on a
    // model that happened to render 512x512. LTX-2.5 does not.
    TEST_ASSERT(!(w == 512 && h == 512),
                "LTX-2.5 renders 768x512; a 512x512 here is the hardcoded default coming back, "
                "which makes every img2vid request that omits `size` a 400");

    // The null contract, so a caller cannot read uninitialised ints.
    int nw = 7, nh = 7;
    llama_video_diffusion_frame_size(nullptr, &nw, &nh);
    TEST_ASSERT(nw == 0 && nh == 0, "frame_size must write 0,0 for a null context");

    llama_video_diffusion_free(ctx);
    TEST_PASS("test_frame_size_is_the_models_not_a_constant");
    return 0;
}

// F4 / spec §4.1: the pin-mode refusal, EXECUTED rather than read.
//
// This costs no render, because the refusal is a queryable predicate that the
// generation path itself consults -- so asserting it here asserts the thing the
// render uses, not a copy of it.
//
// TWO-SIDED ON PURPOSE. A one-sided check ("with pin set, it refuses") passes
// just as well on a function that refuses unconditionally, which would take
// img2vid out of service entirely while the test stayed green.
static int test_img2vid_refuses_cond_pin(void) {
    const char * dit = real_dit();
    if (!dit) {
        return test_skip(" test_img2vid_refuses_cond_pin (no LTX2_DIT_GGUF)\n");
    }
    struct llama_video_ctx * ctx = llama_video_diffusion_load(dit);
    TEST_ASSERT(ctx != nullptr && llama_video_diffusion_is_ready(ctx), "load failed");

    char err[512];
    const char * prev = getenv("LLAMA_LTX2_COND_MODE");
    const std::string saved = prev ? prev : "";

    unsetenv("LLAMA_LTX2_COND_MODE");
    TEST_ASSERT(!llama_video_diffusion_ltx2_img2vid_refused(ctx, err, sizeof(err)),
                "img2vid must NOT be refused in the default per-token conditioning mode -- a "
                "predicate that refuses unconditionally takes the feature out of service while "
                "every one-sided test stays green");
    TEST_ASSERT(err[0] == '\0', "the non-refusal still produced a reason");

    setenv("LLAMA_LTX2_COND_MODE", "pin", 1);
    TEST_ASSERT(llama_video_diffusion_ltx2_img2vid_refused(ctx, err, sizeof(err)),
                "LLAMA_LTX2_COND_MODE=pin must refuse an image request rather than silently "
                "rendering an unconditioned segment 0 that ignores the image");
    TEST_ASSERT(strstr(err, "COND_MODE") != nullptr && strstr(err, "pin") != nullptr,
                "the refusal must name the setting that caused it");
    printf("  pin refusal: %.90s...\n", err);

    // And the generation entry point must actually honour it, not just the query.
    const int W = 64, H = 64;
    std::vector<unsigned char> img = make_cond_image(W, H);
    struct llama_video * v = llama_video_diffusion_ltx2_img2vid(
        ctx, "a quiet lake", img.data(), W, H, /*frames=*/9, /*steps=*/1,
        /*cfg_scale=*/0.0f, /*negative_prompt=*/nullptr, /*seed=*/7);
    TEST_ASSERT(v == nullptr,
                "the refusal is reported by the query but the render ran anyway");

    // Another mode value must NOT refuse: the guard is specific to "pin".
    setenv("LLAMA_LTX2_COND_MODE", "per-token", 1);
    TEST_ASSERT(!llama_video_diffusion_ltx2_img2vid_refused(ctx, err, sizeof(err)),
                "only \"pin\" selects the RePaint path; any other value must not refuse");

    if (saved.empty()) { unsetenv("LLAMA_LTX2_COND_MODE"); }
    else               { setenv("LLAMA_LTX2_COND_MODE", saved.c_str(), 1); }
    llama_video_diffusion_free(ctx);
    TEST_PASS("test_img2vid_refuses_cond_pin");
    return 0;
}

// F3 / spec Tier 3 + Tier 4, and F4's "something executes ltx2_img2vid".
//
// Opt-in behind LTX2_E2E like test_end_to_end, because it renders. Two renders:
// one with the image and one WITHOUT at the same seed, which is the control that
// makes the first one mean something.
static int test_img2vid_end_to_end(void) {
    const char * dit = real_dit();
    if (!dit || env_int("LTX2_E2E", 0) == 0) {
        return test_skip(" test_img2vid_end_to_end (set LTX2_E2E=1 and LTX2_DIT_GGUF)\n");
    }
    struct llama_video_ctx * ctx = llama_video_diffusion_load(dit);
    TEST_ASSERT(ctx != nullptr && llama_video_diffusion_is_ready(ctx), "load failed");
    const struct llama_video_params p = llama_video_diffusion_get_params(ctx);

    TEST_ASSERT(llama_video_diffusion_ltx2_last_cond_residual(ctx) < 0.0f,
                "a fresh context must report no conditioning residual, or the assertion below "
                "could be satisfied by a stale value from another render");

    const int frames = env_int("LTX2_E2E_FRAMES", 9);
    const int steps  = env_int("LTX2_E2E_STEPS", 2);
    const int64_t seed = 4242;

    std::vector<unsigned char> img = make_cond_image(p.width, p.height);

    struct llama_video * v = llama_video_diffusion_ltx2_img2vid(
        ctx, "a calm landscape at sunrise, gentle drifting clouds",
        img.data(), p.width, p.height, frames, steps, 0.0f, nullptr, seed);
    TEST_ASSERT(v != nullptr && v->frames != nullptr, "img2vid produced no video");
    TEST_ASSERT(v->num_frames == frames, "the frame count is not what was asked for");
    TEST_ASSERT(v->width == p.width && v->height == p.height, "the frame size is wrong");
    {
        // The size the server would DEFAULT to, checked against what an image
        // render actually produced. This closes the loop F1 left open: the
        // default is only correct if it equals the real output size.
        int fw = 0, fh = 0;
        llama_video_diffusion_frame_size(ctx, &fw, &fh);
        TEST_ASSERT(fw == v->width && fh == v->height,
                    "frame_size (the server's default `size`) does not match the size an image "
                    "render actually emits");
    }

    // ---- TIER 3: the conditioned latent frame is UNCHANGED, byte for byte ---
    //
    // This is the spec's flagged trap. If the per-token timestep goes in but the
    // scheduler-step exclusion does not, the render still completes and frame 0
    // still RESEMBLES the image -- every other assertion in this test passes.
    // The residual is measured on the latent, and it is exact equality rather
    // than a threshold.
    const float resid = llama_video_diffusion_ltx2_last_cond_residual(ctx);
    printf("  conditioning residual on the image segment: %.9f\n", (double) resid);
    TEST_ASSERT(resid >= 0.0f, "the image render reported no conditioning residual at all");
    TEST_ASSERT(resid == 0.0f,
                "the pinned image latent moved during the schedule. The per-token timestep tells "
                "the model to believe that token; the SCHEDULER-STEP EXCLUSION is what keeps it. "
                "Without the exclusion apply_pin still restores the head at the top of every "
                "step, but nothing restores it after the LAST step -- and unlike a carry-forward "
                "head, the image frame is KEPT at the join.");

    // ---- TIER 4: frame 0 must BE the image ---------------------------------
    //
    // Compared against a VAE round trip of the same image rather than against
    // the raw image: the VAE has its own reconstruction error and the raw image
    // would set the bar in the wrong place. The round trip is obtained by
    // encoding and decoding through the very same VAE the render used.
    std::vector<double> f0(( size_t) p.width * p.height * 3);
    for (size_t i = 0; i < f0.size(); i++) { f0[i] = v->frames[0].data[i]; }

    // The control leg: same seed, same prompt, NO image.
    struct llama_video * c = llama_video_diffusion_txt2vid(
        ctx, "a calm landscape at sunrise, gentle drifting clouds", nullptr,
        frames, steps, 0.0f, seed);
    TEST_ASSERT(c != nullptr && c->frames != nullptr, "the control render produced no video");
    TEST_ASSERT(llama_video_diffusion_ltx2_last_cond_residual(ctx) < 0.0f,
                "a text-only render must report NO conditioning residual; a 0 here would mean the "
                "Tier 3 assertion above can be satisfied without any image conditioning at all");

    auto mse_against_image = [&](const struct llama_image * im) {
        double m = 0.0;
        const size_t n = (size_t) p.width * p.height * 3;
        for (size_t i = 0; i < n; i++) {
            const double d = (double) im->data[i] - (double) img[i];
            m += d * d;
        }
        return m / (double) n;
    };
    const double mse_img  = mse_against_image(&v->frames[0]);
    const double mse_ctrl = mse_against_image(&c->frames[0]);
    const double psnr_img  = mse_img  <= 0 ? 99.0 : 10.0 * log10(255.0 * 255.0 / mse_img);
    const double psnr_ctrl = mse_ctrl <= 0 ? 99.0 : 10.0 * log10(255.0 * 255.0 / mse_ctrl);
    printf("  frame 0 vs the input image: image render %.2f dB, control %.2f dB\n",
           psnr_img, psnr_ctrl);

    // The floor is deliberately loose in absolute terms and tight in RELATIVE
    // terms. Absolute PSNR against the raw input is bounded by the VAE's own
    // 32x spatial compression, which on structured content is ~20 dB; what
    // cannot happen by chance is the image leg beating the control by a wide
    // margin. Measured on this box at 768x512: 46.8 dB against 13.4 dB.
    TEST_ASSERT(psnr_img > psnr_ctrl + 10.0,
                "frame 0 of the image render is not markedly closer to the input image than a "
                "same-seed render that never saw it -- the image is not steering the output");

    // ...and the converse: the image must change the clip, not just its first
    // frame. A conditioning path that pinned frame 0 and left the rest identical
    // would pass every assertion above.
    {
        const int mid = frames / 2;
        double m = 0.0;
        const size_t n = (size_t) p.width * p.height * 3;
        for (size_t i = 0; i < n; i++) {
            const double d = (double) v->frames[mid].data[i] - (double) c->frames[mid].data[i];
            m += d * d;
        }
        m /= (double) n;
        const double psnr_mid = m <= 0 ? 99.0 : 10.0 * log10(255.0 * 255.0 / m);
        printf("  frame %d, image vs control at the same seed: %.2f dB\n", mid, psnr_mid);
        TEST_ASSERT(psnr_mid < 35.0,
                    "the middle frame is nearly identical with and without the image, so the "
                    "conditioning is not propagating past frame 0");
    }

    llama_video_diffusion_free_video(v);
    llama_video_diffusion_free_video(c);
    llama_video_diffusion_free(ctx);
    TEST_PASS("test_img2vid_end_to_end");
    return 0;
}

static int test_end_to_end(void) {
    const char * dit = real_dit();
    if (!dit || env_int("LTX2_E2E", 0) == 0) {
        return test_skip(" test_end_to_end (set LTX2_E2E=1 and LTX2_DIT_GGUF)\n");
    }
    struct llama_video_ctx * ctx = llama_video_diffusion_load(dit);
    TEST_ASSERT(ctx != nullptr && llama_video_diffusion_is_ready(ctx), "load failed");
    const struct llama_video_params p = llama_video_diffusion_get_params(ctx);

    const int frames = env_int("LTX2_E2E_FRAMES", p.num_frames);
    const int steps  = env_int("LTX2_E2E_STEPS", 2);
    struct llama_video * v = llama_video_diffusion_txt2vid(
        ctx, "a red balloon drifting over a quiet lake at sunset", nullptr,
        frames, steps, 0.0f, /*seed=*/1234);
    TEST_ASSERT(v != nullptr && v->frames != nullptr, "txt2vid produced no video");
    printf("  video: %d frames of %dx%d @ %d fps\n", v->num_frames, v->width, v->height, v->fps);
    TEST_ASSERT(v->num_frames == frames, "the frame count is not what was asked for");
    TEST_ASSERT(v->width == p.width && v->height == p.height, "the frame size is wrong");
    TEST_ASSERT(v->fps > 0, "a zero fps would travel silently into a muxer");

    // Frames must not be uniform. A decoder that produced a flat image would
    // otherwise satisfy every shape check above.
    for (int f = 0; f < v->num_frames; f++) {
        const struct llama_image * im = &v->frames[f];
        TEST_ASSERT(im->data != nullptr, "a frame has no pixel data");
        unsigned char lo = 255, hi = 0;
        const size_t n = (size_t) im->width * im->height * im->channels;
        for (size_t i = 0; i < n; i++) {
            if (im->data[i] < lo) { lo = im->data[i]; }
            if (im->data[i] > hi) { hi = im->data[i]; }
        }
        if (f == 0 || f == v->num_frames - 1) {
            printf("  frame %d: pixel range [%d, %d]\n", f, (int) lo, (int) hi);
        }
        TEST_ASSERT(hi > lo, "a decoded frame is a single flat colour");
    }

    // Optional lossless frame dump, for viewing a matched pair side by side.
    // PPM because it needs no library and no codec: the whole point of a frame
    // gate is to compare the DECODER's bytes, and x264 would put its own
    // quantisation between the two legs.
    if (const char * dump = getenv("LTX2_E2E_DUMP")) {
        const int want = env_int("LTX2_E2E_DUMP_FRAME", 12);
        if (want >= 0 && want < v->num_frames) {
            const struct llama_image * im = &v->frames[want];
            FILE * fp = fopen(dump, "wb");
            TEST_ASSERT(fp != nullptr, "could not open LTX2_E2E_DUMP for writing");
            fprintf(fp, "P6\n%d %d\n255\n", im->width, im->height);
            for (int y = 0; y < im->height; y++) {
                for (int x = 0; x < im->width; x++) {
                    const unsigned char * px =
                        im->data + ((size_t) y * im->width + x) * im->channels;
                    const unsigned char rgb[3] = {
                        px[0],
                        im->channels > 1 ? px[1] : px[0],
                        im->channels > 2 ? px[2] : px[0],
                    };
                    fwrite(rgb, 1, 3, fp);
                }
            }
            fclose(fp);
            printf("  dumped frame %d (%dx%d, %d ch) to %s\n",
                   want, im->width, im->height, im->channels, dump);
        }
    }

    int rate = 0;
    char * b64 = llama_video_diffusion_take_audio_wav_base64(ctx, &rate);
    TEST_ASSERT(b64 != nullptr, "the generation produced no audio track");
    TEST_ASSERT(rate > 0, "the audio track came back with no sample rate");
    const size_t b64_len = strlen(b64);
    printf("  audio: %zu base64 chars @ %d Hz\n", b64_len, rate);
    TEST_ASSERT(strncmp(b64, "UklGR", 5) == 0, "the audio field is not a base64 RIFF header");

    // NON-SILENCE. The rest of this test measures the audio's LENGTH, and a WAV
    // full of zeros has exactly the right length. A dead audio path -- a decoder
    // that returned its zero-initialised buffer, a vocoder whose graph never
    // ran, an extender that added a residual to nothing -- produces a file that
    // parses cleanly, reports the right duration and rate, and is silent. Every
    // other assertion in this test passes on it.
    //
    // Measured on the DECODED bytes the client would get, not on the float
    // buffer inside the library, so the base64 and the 16-bit conversion are on
    // the path too. The threshold is MIN_RMS from
    // deploy/deployment/roles/llama/files/gen-verify.py, which is the fleet's
    // own definition of digital silence -- one number, two consumers.
    {
        std::vector<unsigned char> wav;
        TEST_ASSERT(b64_decode(b64, wav), "the audio field is not valid base64");
        TEST_ASSERT(wav.size() > 44, "the decoded WAV has no sample data");
        const uint32_t data_n = (uint32_t) wav[40] | ((uint32_t) wav[41] << 8) |
                                ((uint32_t) wav[42] << 16) | ((uint32_t) wav[43] << 24);
        TEST_ASSERT(data_n > 0 && (size_t) data_n + 44 <= wav.size(),
                    "the WAV data chunk length does not fit the file");
        const size_t n = data_n / 2;
        double sq = 0.0;
        int16_t peak = 0;
        for (size_t i = 0; i < n; i++) {
            const int16_t v = (int16_t) ((uint16_t) wav[44 + i * 2] |
                                         ((uint16_t) wav[45 + i * 2] << 8));
            sq += (double) v * (double) v;
            const int16_t a = (int16_t) (v < 0 ? (v == -32768 ? 32767 : -v) : v);
            if (a > peak) { peak = a; }
        }
        const double rms = sqrt(sq / (double) n) / 32768.0;
        printf("  audio non-silence: RMS %.6f (floor %.6f), peak %d of 32767, over %zu samples\n",
               rms, LTX2_MIN_AUDIO_RMS, (int) peak, n);
        TEST_ASSERT(rms >= LTX2_MIN_AUDIO_RMS,
                    "the generated audio is DIGITAL SILENCE. It has the right duration, the right\n"
                    "  sample rate and a valid header, so every other check in this file passes on\n"
                    "  it -- which is exactly why this one exists. Something in the decode chain\n"
                    "  (VAE -> mel -> BigVGAN -> bandwidth extension) produced nothing");
        TEST_ASSERT(peak > 0, "every sample in the generated audio is exactly zero");
    }

    // Duration agreement, from the two things the CLIENT sees. A WAV of
    // n bytes of 16-bit stereo at `rate` runs (n-44)/(4*rate) seconds; the
    // video runs num_frames/fps. If the audio latent length were derived
    // wrongly this is where it shows, and nowhere else.
    const size_t wav_bytes = (b64_len / 4) * 3;   // upper bound, padding aside
    const double asec = (double) (wav_bytes - 44) / (4.0 * (double) rate);
    const double vsec = (double) v->num_frames / (double) v->fps;
    printf("  durations: video %.4f s, audio ~%.4f s\n", vsec, asec);
    // THE TOLERANCE IS 1/fps, NOT A FACTOR OF TWO.
    //
    // A factor-of-two band was asserted here until the final review, and it was
    // arithmetically unreachable: llama-video-diffusion.cpp already returns
    // nullptr unless |vsec - asec| <= 1/fps, and `v != nullptr` was asserted
    // hundreds of lines earlier, so anything this band could reject had already
    // been rejected. What this check is actually for -- and what the production
    // guard cannot do -- is to recompute both durations from the bytes THE
    // CLIENT RECEIVES: the base64 payload's length and the rate it was handed,
    // versus the frame count and fps on the returned video. A defect in the WAV
    // header, the 16-bit packing or the base64 encoder moves the client-visible
    // duration while every internal number stays correct. So the tolerance is
    // set to the production guard's own, applied to different inputs.
    const double dur_tol = 1.0 / (double) v->fps;
    TEST_ASSERT(fabs(asec - vsec) <= dur_tol,
                "the audio and video durations, recomputed from what the CLIENT receives (the\n"
                "  base64 length and the reported rate, against num_frames and fps), differ by\n"
                "  more than one frame. The library's own guard already enforces this on its\n"
                "  internal numbers, so a failure here is the serialisation -- header, packing\n"
                "  or base64 -- not the latent length");

    // TAKEN, not copied: a second call must come back empty, or a stale track
    // could be attached to a later request's video.
    int rate2 = 7;
    char * again = llama_video_diffusion_take_audio_wav_base64(ctx, &rate2);
    TEST_ASSERT(again == nullptr && rate2 == 0,
                "the audio hand-off returned the same track twice");

    free(b64);
    llama_video_diffusion_free_video(v);
    llama_video_diffusion_free(ctx);
    TEST_PASS("test_end_to_end");
    return 0;
}


// Every check runs through RUN so the totals in the summary are the real ones
// and cannot drift as checks are added -- the review's I4 was per-task invisible
// precisely because nobody was counting.
static int g_ran = 0;
#define RUN(f) do { g_ran++; if (f()) { return 1; } } while (0)

int main(void) {
    printf("Running LTX-2.5 pipeline tests...\n\n");
    RUN(test_audio_handoff_is_empty_without_a_generation);
    RUN(test_missing_components_fail_at_load);
    RUN(test_two_quantisations_are_resolvable);
    RUN(test_real_load_is_ready);
    RUN(test_real_lora_merge_contract);
    RUN(test_frame_size_is_the_models_not_a_constant);
    RUN(test_img2vid_refuses_cond_pin);
    RUN(test_img2vid_end_to_end);
    RUN(test_end_to_end);
    printf("\n%d of %d checks ran, %d SKIPPED.\n", g_ran - g_skipped, g_ran, g_skipped);
    if (g_skipped == g_ran) {
        fprintf(stderr, "EVERY check skipped -- this run verified NOTHING. Set the\n"
                        "LTX2_*_GGUF paths, or LTX2_REQUIRE_REAL_WEIGHTS=1 to make this\n"
                        "a hard failure everywhere.\n");
        return 1;
    }
    if (g_skipped) {
        printf("NOT a full pass: %d check(s) did not run (no model files, or opt-in). Release\n"
               "gating must run with LTX2_REQUIRE_REAL_WEIGHTS=1, which turns each into a failure.\n",
               g_skipped);
    }
    printf("All LTX-2.5 pipeline checks that ran passed.\n");
    return 0;
}
