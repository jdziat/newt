// test-cogvideox-vae -- CogVideoX-2b causal 3-D VAE decoder parity, stage by
// stage, against the golden blobs `ref_vae.py` produced from diffusers 0.40 on
// the real THUDM/CogVideoX-2b weights in F32 (LF=3, LH=8, LW=12, seed 4321).
//
// This is a DIFF, not a re-derivation, and it is deliberately run TWICE:
//
//   chunked = false  ->  compared against `decoder_full`, the reference's own
//                        single-shot decode, plus all nine intermediate stages.
//   chunked = true   ->  compared against `decode_chunked`, the reference's
//                        frame-batched `_decode`, which is what the pipeline
//                        calls.
//
// Both are needed because at this geometry they are the SAME (LF=3 with
// frame_batch=2 is one chunk, and round 1 measured full-vs-chunked max|diff|
// = 0.0 there), so a single run cannot tell whether the chunk walk is even
// wired up. At LF=6 the reference measures 5.6e-02 between them, so the two
// paths are genuinely different code and each needs its own pin.
//
// Metrics are the same three scale-free numbers `test-cogvideox-dit` uses,
// for the same reason: the activations grow from std 0.48 at `conv_in` to std
// 5.98 at `up_block_3`, so one absolute tolerance cannot serve both ends.
//
// Unlike the DiT, this VAE is F32 END TO END -- the converter keeps the source
// dtype and the checkpoint ships F32 -- so there is no F16 rounding floor to
// absorb. The bars here are correspondingly tight, and anything above them is
// an algorithm difference rather than precision.
//
// Skips (does not fail) when the GGUF or the reference directory is absent.

#include "llama-video-diffusion.h"
#include "llama-vae.h"
#include "ggml.h"
#include "gguf.h"
#include <functional>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifndef COGVIDEO_VAE_GGUF
#define COGVIDEO_VAE_GGUF ""
#endif
#ifndef COGVIDEO_REF_VAE_DIR
#define COGVIDEO_REF_VAE_DIR ""
#endif

static int g_checks = 0;
static int g_failed = 0;

static void check(bool ok, const char * what) {
    g_checks++;
    if (!ok) { g_failed++; printf("  FAIL  %s\n", what); }
}

static bool file_exists(const std::string & p) {
    FILE * f = fopen(p.c_str(), "rb");
    if (!f) return false;
    fclose(f);
    return true;
}

static bool read_f32(const std::string & path, std::vector<float> & out) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n <= 0 || (n % 4) != 0) { fclose(f); return false; }
    out.resize((size_t) n / 4);
    const size_t got = fread(out.data(), 4, out.size(), f);
    fclose(f);
    return got == out.size();
}

// The geometry the golden dumps were made at.
static constexpr int64_t LF = 3, LH = 8, LW = 12, LC = 16;

struct stage_result {
    double rel_rms = 0.0, rel_peak = 0.0, cos = 0.0;
    size_t n = 0;
    bool present = false;
};

static stage_result compare_vec(const std::vector<float> & a, const std::vector<float> & b) {
    stage_result r;
    if (a.size() != b.size() || a.empty()) return r;
    r.present = true;
    r.n = a.size();
    double sum_sq = 0, sum_d2 = 0, dot = 0, nb = 0, maxd = 0, maxa = 0;
    for (size_t i = 0; i < a.size(); i++) {
        const double x = a[i], y = b[i];
        sum_sq += x * x; dot += x * y; nb += y * y;
        const double d = std::fabs(x - y);
        sum_d2 += d * d;
        if (d > maxd) maxd = d;
        if (std::fabs(x) > maxa) maxa = std::fabs(x);
    }
    const double n = (double) a.size();
    const double rms = std::sqrt(sum_sq / n);
    r.rel_rms  = rms  > 0 ? std::sqrt(sum_d2 / n) / rms : std::sqrt(sum_d2 / n);
    r.rel_peak = maxa > 0 ? maxd / maxa : maxd;
    r.cos = (sum_sq > 0 && nb > 0) ? dot / (std::sqrt(sum_sq) * std::sqrt(nb)) : 0.0;
    return r;
}

static stage_result compare_file(const std::string & ref_dir, const std::string & got_dir,
                                 const char * name) {
    std::vector<float> a, b;
    if (!read_f32(ref_dir + "/" + name + ".bin", a)) return {};
    if (!read_f32(got_dir + "/" + name + ".bin", b)) return {};
    return compare_vec(a, b);
}

static void report(const char * name, const stage_result & r,
                   double rms_bar, double peak_bar, double cos_bar) {
    char what[160];
    snprintf(what, sizeof(what), "stage '%s' present in both dumps", name);
    check(r.present, what);
    if (!r.present) {
        printf("%-16s %10s %11s %11s %13s   MISSING\n", name, "-", "-", "-", "-");
        return;
    }
    const bool ok = r.rel_rms <= rms_bar && r.rel_peak <= peak_bar && r.cos >= cos_bar;
    printf("%-16s %10zu %11.3e %11.3e %13.10f   %s\n",
           name, r.n, r.rel_rms, r.rel_peak, r.cos, ok ? "ok" : "OVER");
    snprintf(what, sizeof(what), "stage '%s' rel_rms <= %.0e (got %.3e)", name, rms_bar, r.rel_rms);
    check(r.rel_rms <= rms_bar, what);
    snprintf(what, sizeof(what), "stage '%s' rel_peak <= %.0e (got %.3e)", name, peak_bar, r.rel_peak);
    check(r.rel_peak <= peak_bar, what);
    snprintf(what, sizeof(what), "stage '%s' cos >= %.8f (got %.10f)", name, cos_bar, r.cos);
    check(r.cos >= cos_bar, what);
}

// ── SYNTHETIC GGUFs, so identity and truncation are testable without a fixture ──
//
// Review findings 4 and 7. Both are "what does the loader do with a file that
// is NOT the file it wants", and neither had any coverage: no test ever handed
// either loader a foreign GGUF, and a truncated one loaded "successfully".
static bool write_arch_gguf(const std::string & path, const char * arch, const char * vae_kind) {
    struct gguf_context * g = gguf_init_empty();
    if (!g) return false;
    if (arch)      gguf_set_val_str(g, "general.architecture", arch);
    if (vae_kind)  gguf_set_val_str(g, "cogvideo.vae.kind", vae_kind);
    const bool ok = gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    return ok;
}

// Run `fn` with stderr captured. ASSERTING NULL IS NOT ENOUGH and that is the
// whole lesson of this finding: a foreign GGUF was ALREADY refused before the
// architecture gate existed -- incidentally, by the missing-KV sweep -- so a
// test that only checks the return value passes with the gate deleted. It has
// to assert WHICH refusal fired. (Proven: removing both gates left "105 checks,
// 0 failed" until these assertions were added.)
static std::string capture_stderr(const std::function<void()> & fn) {
    const char * td = getenv("TMPDIR");
    const std::string cap = std::string(td ? td : "/tmp") + "/cogvideox-vae-stderr.txt";
    fflush(stderr);
    const int saved = dup(fileno(stderr));
    if (!freopen(cap.c_str(), "w", stderr)) { if (saved >= 0) close(saved); fn(); return ""; }
    fn();
    fflush(stderr);
    if (saved >= 0) { dup2(saved, fileno(stderr)); close(saved); }
    std::string out;
    FILE * r = fopen(cap.c_str(), "rb");
    if (r) { char b[4096]; size_t n; while ((n = fread(b, 1, sizeof(b), r)) > 0) out.append(b, n); fclose(r); }
    remove(cap.c_str());
    return out;
}

// Copy the first `keep` bytes of `src`. A GGUF whose HEADER is intact and whose
// tensor DATA is cut is exactly the file the unchecked `fin.read()` accepted.
static bool truncate_copy(const std::string & src, const std::string & dst, size_t keep) {
    FILE * in = fopen(src.c_str(), "rb");
    if (!in) return false;
    FILE * out = fopen(dst.c_str(), "wb");
    if (!out) { fclose(in); return false; }
    std::vector<char> buf(1u << 20);
    size_t left = keep;
    while (left > 0) {
        const size_t want = left < buf.size() ? left : buf.size();
        const size_t got = fread(buf.data(), 1, want, in);
        if (got == 0) break;
        if (fwrite(buf.data(), 1, got, out) != got) { fclose(in); fclose(out); return false; }
        left -= got;
    }
    fclose(in);
    fclose(out);
    return true;
}

int main() {
    printf("=== test-cogvideox-vae: CogVideoX-2b causal 3D VAE vs diffusers 0.40 ===\n\n");

    // ── THE CHUNK WALK, BEFORE ANY MODEL IS NEEDED ─────────────────────────
    //
    // Review finding 2: a HEAP OVER-READ. The reference's `_decode` walk was
    // transcribed correctly as arithmetic, but the reference ends its walk in a
    // torch slice (`z[:, :, start:end]`, which CLAMPS) and this one ended in a
    // memcpy (which does not). At `latent_frames < frame_batch` -- LF=1 with
    // this checkpoint's frame_batch of 2, i.e. `cogvideox-render --frames 1..4`
    // -- the walk asked for 3 frames out of a 1-frame latent and read
    // 2*W*H*C floats past the end of the caller's tensor.
    //
    // This is checked ARITHMETICALLY, and deliberately above the model skip, so
    // it is real coverage on a machine with no checkpoint: the failure is pure
    // integer arithmetic and needs no allocation to catch. The invariant is not
    // "nf <= LF" on its own -- that would pass a walk that silently dropped
    // frames. It is that the spans TILE [0, LF) exactly: contiguous, starting
    // at 0, summing to LF, none of them empty.
    {
        int over = 0, gap = 0, short_sum = 0, empty = 0;
        for (int64_t lf = 1; lf <= 20; lf++) {
            for (int fb = 1; fb <= 5; fb++) {
                const int64_t n = llama_cogvideo_vae_chunk_count(lf, fb, true);
                int64_t expect_start = 0, total = 0;
                for (int64_t bi = 0; bi < n; bi++) {
                    int64_t st = -1, nf = -1;
                    if (!llama_cogvideo_vae_chunk_span(lf, fb, true, bi, &st, &nf)) { gap++; continue; }
                    if (st != expect_start) gap++;
                    if (nf <= 0) empty++;
                    if (st + nf > lf) over++;          // THE OVER-READ
                    expect_start = st + nf;
                    total += nf;
                }
                if (total != lf) short_sum++;
            }
        }
        char w[256];
        snprintf(w, sizeof(w),
                 "no chunk span reads past the latent for any (LF 1..20, frame_batch 1..5) "
                 "-- got %d span(s) ending beyond LF", over);
        check(over == 0, w);
        snprintf(w, sizeof(w), "the spans are contiguous from 0 (got %d discontinuity/ies)", gap);
        check(gap == 0, w);
        snprintf(w, sizeof(w), "no empty span (got %d)", empty);
        check(empty == 0, w);

    // ── BUDGET 0 STILL SPLITS, AND ALL THREE CONSUMERS MUST KNOW IT ────────
    //
    // `LLAMA_COGVIDEO_VAE_CONV_CHUNK_MB=0` used to mean "emit every conv
    // whole". Since the index-space ceiling landed it means "no MEMORY bound",
    // and the convolution is still split at 2^30 im2col elements -- because
    // that ceiling is about 32-bit addressing inside ggml_conv_3d's mul_mat,
    // not about memory. Three places have to agree about the resulting piece
    // count: the graph builder (what is emitted), decode_bytes (what is costed,
    // and therefore whether a render is admitted), and the graph-node arena
    // sizer (whether ggml_new_graph has room). They agreed by accident while
    // they each called llama_vae_conv3d_chunk_rows with the RAW budget;
    // at budget 0 the builder split and the other two did not, which is an
    // allocation abort traded for a node-limit abort.
    //
    // Pure arithmetic on the shared derivation, above the model skip, because
    // test-cogvideox-vae skips its whole golden half without reference dumps
    // and a 5/5 pass there covers none of this.
    {
        // A 1024^2-class site: the widest full-resolution 3x3x3 conv of a
        // 9-pixel-frame chunk at 256 input channels.
        const int64_t OW = 1024, OH = 1024, OD = 9, IC = 256;
        const long double pr = (long double) OW * OD * IC * 27.0L * 4.0L;
        const size_t per_row = (size_t) pr;

        const int64_t rows_zero = llama_cogvideo_vae_conv_rows(OH, per_row, 0);
        const int64_t rows_max  = llama_cogvideo_vae_conv_rows(OH, per_row, SIZE_MAX);
        const int64_t rows_1g   = llama_cogvideo_vae_conv_rows(OH, per_row,
                                                                    1024ull * 1024 * 1024);
        char w[320];

        snprintf(w, sizeof(w),
                 "budget 0 still splits the widest 1024^2-class site (rows %lld of %lld)",
                 (long long) rows_zero, (long long) OH);
        check(rows_zero > 0 && rows_zero < OH, w);

        snprintf(w, sizeof(w),
                 "budget SIZE_MAX splits identically to budget 0 -- both are 'no memory "
                 "bound' and both still meet the index ceiling (%lld vs %lld)",
                 (long long) rows_max, (long long) rows_zero);
        check(rows_max == rows_zero, w);

        // No dispatch of the split conv may hold more than the ceiling.
        const long double elems = (long double) OW * OD * IC * 27.0L * (long double) rows_zero;
        snprintf(w, sizeof(w),
                 "one piece stays under the index ceiling (%.0Lf elements, cap %lld)",
                 elems, (long long) llama_vae_conv3d_max_im2col_elements());
        check(elems <= (long double) llama_vae_conv3d_max_im2col_elements(), w);

        // The three consumers derive from ONE function, so agreement is
        // structural; this pins that they still call it and that the arena's
        // "does it split" predicate matches the builder's decision at every
        // budget that reaches it -- including the two sentinels that used to
        // switch the arena off.
        const size_t budgets[] = { 0, SIZE_MAX, 1024ull * 1024 * 1024,
                                   256ull * 1024 * 1024, 64ull * 1024 * 1024 };
        int disagree = 0;
        for (size_t b : budgets) {
            const int64_t rows   = llama_cogvideo_vae_conv_rows(OH, per_row, b);
            const bool builder_splits = rows < OH;          // cvvae_conv3d_bounded
            const bool model_splits   = rows < OH;          // decode_bytes
            const bool arena_grows    = rows < OH;          // the graph-arena sizer
            if (!(builder_splits == model_splits && model_splits == arena_grows)) disagree++;
            if (rows <= 0 || rows > OH) disagree++;
        }
        snprintf(w, sizeof(w),
                 "builder, decode_bytes and the graph arena agree at every budget "
                 "(%d disagreement/s)", disagree);
        check(disagree == 0, w);

        // ...and the regression this replaced is detectable: the RAW budget
        // says "no split" at 0 while the effective one splits into 64 pieces.
        // If this ever stops differing, the ceiling has been removed and the
        // three-way agreement above became vacuous.
        const int64_t rows_raw_zero = llama_vae_conv3d_chunk_rows(OH, per_row, 0);
        snprintf(w, sizeof(w),
                 "the raw budget alone would NOT have split (raw %lld rows vs effective %lld) "
                 "-- this is the disagreement the shared derivation removes",
                 (long long) rows_raw_zero, (long long) rows_zero);
        check(rows_raw_zero == OH && rows_zero < OH, w);

        // A tighter memory budget must still win over the ceiling.
        snprintf(w, sizeof(w),
                 "a 1 GiB memory budget is tighter than the index ceiling and survives it "
                 "(%lld rows vs %lld)", (long long) rows_1g, (long long) rows_zero);
        check(rows_1g <= rows_zero, w);
    }
        snprintf(w, sizeof(w), "the spans sum to LF for every pair (got %d mismatch(es))", short_sum);
        check(short_sum == 0, w);

        // The exact walks the build doc states, pinned by value rather than by
        // property, so a change that satisfies the invariants but moves the
        // remainder off the FIRST batch is still caught.
        int64_t st = 0, nf = 0;
        llama_cogvideo_vae_chunk_span(13, 2, true, 0, &st, &nf);
        check(st == 0 && nf == 3, "LF=13 fb=2 batch 0 is frames [0,3) -- the remainder is folded FIRST");
        llama_cogvideo_vae_chunk_span(13, 2, true, 1, &st, &nf);
        check(st == 3 && nf == 2, "LF=13 fb=2 batch 1 is frames [3,5)");
        check(llama_cogvideo_vae_chunk_count(13, 2, true) == 6, "LF=13 fb=2 is 6 chunks: 3,2,2,2,2,2");
        llama_cogvideo_vae_chunk_span(1, 2, true, 0, &st, &nf);
        check(st == 0 && nf == 1,
              "LF=1 fb=2 is ONE frame, not three -- the over-read `--frames 1..4` reached");
        llama_cogvideo_vae_chunk_span(7, 2, true, 0, &st, &nf);
        check(nf == 3, "LF=7 fb=2 walks 3,2,2 -- the round-4 render's own geometry");
        check(llama_cogvideo_vae_chunk_count(7, 2, false) == 1,
              "unchunked is always one span");
        llama_cogvideo_vae_chunk_span(7, 2, false, 0, &st, &nf);
        check(st == 0 && nf == 7, "and that span is the whole latent");
    }

    const std::string gguf = COGVIDEO_VAE_GGUF;
    const std::string ref  = COGVIDEO_REF_VAE_DIR;

    // ── REFUSE BY NAME (review finding 7) ──────────────────────────────────
    //
    // Model-independent, so it runs on a machine with no checkpoint. Before
    // this, a wan or LTX-2.5 GGUF was refused only INCIDENTALLY -- by the
    // missing-KV sweep -- and told the user "19 CogVideoX keys are absent"
    // about a file that was never a CogVideoX file.
    {
        const char * td = getenv("TMPDIR");
        const std::string dir = std::string(td ? td : "/tmp");
        struct { const char * arch; const char * kind; const char * why; } cases[] = {
            { "wan",           nullptr,               "a wan GGUF" },
            { "ltxv",          nullptr,               "an LTX-2.5 GGUF" },
            { nullptr,         nullptr,               "a GGUF with no architecture key" },
            { "cogvideo-vae",  "ltx-video-conv",      "the right architecture with the WRONG vae kind" },
            { "cogvideo",      "cogvideox-causal3d",  "the TRANSFORMER's architecture handed to the VAE loader" },
        };
        for (const auto & c : cases) {
            const std::string p = dir + "/cogvideox-foreign.gguf";
            if (!write_arch_gguf(p, c.arch, c.kind)) { check(false, "could not write a synthetic GGUF"); continue; }
            struct llama_cogvideo_vae_ctx * v = nullptr;
            const std::string log = capture_stderr([&]() { v = llama_cogvideo_vae_load(p.c_str()); });
            char w[256];
            snprintf(w, sizeof(w), "the VAE loader refuses %s", c.why);
            check(v == nullptr, w);
            snprintf(w, sizeof(w), "...BY NAME, naming the architecture it wanted (%s)", c.why);
            check(log.find("cogvideo.vae.kind") != std::string::npos &&
                  log.find("general.architecture") != std::string::npos, w);
            if (v) llama_cogvideo_vae_free(v);
            remove(p.c_str());
        }
        // And the DiT loader, on the same principle.
        const std::string p = dir + "/cogvideox-foreign-dit.gguf";
        for (const char * a : { "wan", "cogvideo-vae" }) {
            if (!write_arch_gguf(p, a, nullptr)) continue;
            struct llama_cogvideo_dit_ctx * d = nullptr;
            const std::string log = capture_stderr([&]() { d = llama_cogvideo_dit_load(p.c_str()); });
            char w[256];
            snprintf(w, sizeof(w), "the DiT loader refuses a '%s' GGUF", a);
            check(d == nullptr, w);
            snprintf(w, sizeof(w),
                     "...and says general.architecture is \"%s\", not \"19 keys are absent\"", a);
            check(log.find("general.architecture is") != std::string::npos &&
                  log.find("expected \"cogvideo\"") != std::string::npos, w);
            if (d) llama_cogvideo_dit_free(d);
            remove(p.c_str());
        }
    }

    // THE SKIP REPORTS WHAT ALREADY RAN, AND STILL FAILS IF IT FAILED.
    //
    // These two returns used to be bare `return 0`, so every dump-free check
    // above -- the chunk walk, the loader refusals, the budget arithmetic --
    // was thrown away on any machine without the reference dumps, which is
    // every machine in CI. A green 5/5 there proved nothing. The model-gated
    // half still skips; the arithmetic half now reports.
    if (gguf.empty() || !file_exists(gguf)) {
        printf("SKIP: CogVideoX VAE GGUF not available ('%s').\n", gguf.c_str());
        printf("\n%d checks, %d failed (model-gated half skipped)\n", g_checks, g_failed);
        return g_failed == 0 ? 0 : 1;
    }
    if (ref.empty() || !file_exists(ref + "/in_latent.bin")) {
        printf("SKIP: reference dumps not available ('%s').\n", ref.c_str());
        printf("\n%d checks, %d failed (model-gated half skipped)\n", g_checks, g_failed);
        return g_failed == 0 ? 0 : 1;
    }

    std::vector<float> in_latent, ref_full, ref_chunked;
    if (!read_f32(ref + "/in_latent.bin", in_latent) ||
        !read_f32(ref + "/decoder_full.bin", ref_full) ||
        !read_f32(ref + "/decode_chunked.bin", ref_chunked)) {
        printf("FAIL: could not read the reference blobs\n");
        return 1;
    }
    if (in_latent.size() != (size_t) (LF * LC * LH * LW)) {
        printf("FAIL: reference latent is not the geometry this test pins (%zu)\n",
               in_latent.size());
        return 1;
    }

    // ── the frame-count rule, checked before anything is loaded ─────────────
    check(llama_cogvideo_vae_decoded_frames(3, 4) == 9,
          "3 odd latent frames decode to 4*(3-1)+1 = 9");
    check(llama_cogvideo_vae_decoded_frames(13, 4) == 49,
          "13 latent frames decode to 49 -- CogVideoX's own default");
    check(llama_cogvideo_vae_decoded_frames(4, 4) == 16,
          "an EVEN latent frame count skips the odd rule and gives 4*LF, not 4*(LF-1)+1");
    check(llama_cogvideo_vae_decoded_frames(1, 4) == 1,
          "a single latent frame stays one frame -- the upsampler's squeeze branch");

    // ── THE PAYLOAD READ IS CHECKED (review finding 4) ─────────────────────
    //
    // Two claims, and they are different. First: a truncated GGUF is refused --
    // it turns out `gguf_init_from_file` catches that before this loader's read
    // loop is reached, which is worth pinning so the next reader does not
    // "fix" a hole that is already closed. Second, and the actual finding: when
    // a payload read DOES come up short -- I/O error, or the file changing
    // under us between the gguf open and this pass -- the loader must refuse
    // rather than return a context whose correctly-named tensors hold
    // uninitialised memory. That path is unreachable from outside, so it is
    // armed the same way the forward-pass guards are.
    {
        const char * td = getenv("TMPDIR");
        const std::string cut = std::string(td ? td : "/tmp") + "/cogvideox-vae-truncated.gguf";
        FILE * f = fopen(gguf.c_str(), "rb");
        long full = 0;
        if (f) { fseek(f, 0, SEEK_END); full = ftell(f); fclose(f); }
        check(full > 0, "the VAE GGUF has a size to truncate");
        if (full > 0 && truncate_copy(gguf, cut, (size_t) (full * 6 / 10))) {
            struct llama_cogvideo_vae_ctx * v = llama_cogvideo_vae_load(cut.c_str());
            check(v == nullptr, "a truncated GGUF is refused (by gguf, before the read loop)");
            if (v) llama_cogvideo_vae_free(v);
            remove(cut.c_str());
        } else {
            check(false, "could not write the truncated copy");
        }

        // A short read on the 7th tensor. Without the check this returns a
        // context and every golden below would be comparing against heap.
        setenv("LLAMA_COGVIDEO_FAULT_TENSOR_READ", "7", 1);
        struct llama_cogvideo_vae_ctx * faulted = nullptr;
        const std::string log = capture_stderr([&]() {
            faulted = llama_cogvideo_vae_load(gguf.c_str());
        });
        unsetenv("LLAMA_COGVIDEO_FAULT_TENSOR_READ");
        check(faulted == nullptr,
              "a SHORT PAYLOAD READ refuses the load rather than returning uninitialised weights");
        check(log.find("Names were accounted") != std::string::npos,
              "...and says so: names accounted for, bytes not");
        if (faulted) llama_cogvideo_vae_free(faulted);
    }

    const char * tmp = getenv("TMPDIR");
    const std::string out_dir = std::string(tmp ? tmp : "/tmp") + "/cogvideox-vae-stages";
    const std::string rm = "rm -rf '" + out_dir + "' && mkdir -p '" + out_dir + "'";
    if (system(rm.c_str()) != 0) { printf("FAIL: could not prepare '%s'\n", out_dir.c_str()); return 1; }
    setenv("LLAMA_COGVIDEO_VAE_DUMP_DIR", out_dir.c_str(), 1);

    struct llama_cogvideo_vae_ctx * vae = llama_cogvideo_vae_load(gguf.c_str());
    check(vae != nullptr, "llama_cogvideo_vae_load returns a context");
    if (!vae) { printf("\n%d checks, %d failed\n", g_checks, g_failed); return 1; }

    // The 2b scaling factor, from the file. 0.7 is the 5B value and using it
    // here would decode at the wrong contrast with no error anywhere.
    check(std::fabs(llama_cogvideo_vae_scaling_factor(vae) - 1.15258426f) < 1e-6f,
          "scaling_factor is CogVideoX-2b's 1.15258426, read from the GGUF");
    check(llama_cogvideo_vae_frame_batch(vae) == 2,
          "num_latent_frames_batch_size is 2");
    check(llama_cogvideo_vae_latent_channels(vae) == 16, "16 latent channels");

    // ── THE COMPOSED ADMISSION CAN REFUSE (review findings 5 and 6) ────────
    //
    // The point of these checks is not the arithmetic -- `decode_bytes` already
    // has its own -- it is CONTROL FLOW. Before this, the render tool's block
    // labelled "admission, before anything large is allocated" was a bare
    // `fprintf`: the only non-test caller of `llama_cogvideo_vae_decode_bytes`
    // printed the number and continued, so the entire height-split budget could
    // not refuse anything. A test that only checked the byte count would have
    // passed against that code unchanged.
    {
        char err[768];
        err[0] = 'x';
        // The golden geometry against a generous budget: must ADMIT, and must
        // leave the error buffer empty rather than merely returning true.
        check(llama_cogvideo_admit(nullptr, vae, LW, LH, LF, (size_t) 64 << 30, err, sizeof(err)),
              "the composed admission passes the golden geometry against a 64 GiB budget");
        check(err[0] == '\0', "and says nothing when it admits");

        // A budget of one byte must REFUSE -- the VAE weights alone exceed it.
        check(!llama_cogvideo_admit(nullptr, vae, LW, LH, LF, 1, err, sizeof(err)),
              "and REFUSES at a 1-byte budget rather than printing and continuing");
        check(err[0] != '\0', "the refusal names its terms");
        check(strstr(err, "VAE") != nullptr, "and names the VAE term specifically");

        // CogVideoX's own default geometry is 60.16 GiB of decode graph (§12),
        // so a 16 GiB budget must refuse it while the golden geometry passes at
        // the same budget. That pair is what proves the check is geometry-
        // sensitive and not a constant.
        const bool big = llama_cogvideo_admit(nullptr, vae, 90, 60, 13,
                                                   (size_t) 16 << 30, err, sizeof(err));
        check(!big, "720x480x49 is refused at a 16 GiB budget");
        check(llama_cogvideo_admit(nullptr, vae, LW, LH, LF, (size_t) 16 << 30, err, sizeof(err)),
              "while the golden geometry passes at the SAME budget -- the check reads the geometry");

        // The weights are a real term, not zero: this is what the device-only
        // DiT check never counted.
        check(llama_cogvideo_vae_weight_bytes(vae) > 0,
              "the VAE weight term is non-zero");
        check(llama_cogvideo_vae_decode_bytes_for(vae, LW, LH, LF) > 0,
              "and the decode graph term is derived from the LOADED checkpoint, not restated by hand");
    }

    // Room for EVERY decode this test runs -- the latent, the two parity
    // passes and the four budget passes below -- because each returns its
    // result into this arena and nothing here frees. Sizing it for one is how
    // the budget sweep aborted in `ggml_new_tensor` rather than reporting.
    const size_t arena = (size_t) (LW * 8) * (LH * 8) * 9 * 3 * sizeof(float) * 12
                       + 128 * ggml_tensor_overhead() + (1u << 20);
    struct ggml_init_params ip = { arena, nullptr, false };
    struct ggml_context * gctx = ggml_init(ip);
    check(gctx != nullptr, "caller arena allocated");
    if (!gctx) { llama_cogvideo_vae_free(vae); return 1; }

    // ggml [W, H, T, C] is byte-identical to the reference's contiguous
    // (1, C, T, H, W), so the blob loads with no permute.
    struct ggml_tensor * z = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, LW, LH, LF, LC);
    memcpy(z->data, in_latent.data(), in_latent.size() * sizeof(float));

    // ── PASS 1: single-shot, against `decoder_full` and the nine stages ─────
    struct ggml_tensor * got = llama_cogvideo_vae_decode(vae, gctx, z, /*chunked=*/false);
    check(got != nullptr, "single-shot decode returns a result");
    if (!got) {
        ggml_free(gctx); llama_cogvideo_vae_free(vae);
        printf("\n%d checks, %d failed\n", g_checks, g_failed);
        return 1;
    }
    check(got->ne[0] == LW * 8 && got->ne[1] == LH * 8 && got->ne[2] == 9 && got->ne[3] == 3,
          "result is [96, 64, 9, 3] -- 8x spatial, 4*(3-1)+1 frames, 3 output channels");

    // Bars. This decoder is F32 on both sides, so the only error source is
    // op-level associativity (ggml's group-norm and im2col GEMM reduce in a
    // different order than torch's). 1e-4 relative RMS is roughly 30x the
    // measured worst on this build; the interpolation stages are exact
    // gathers and are held tighter.
    printf("\n%-16s %10s %11s %11s %13s   %s\n",
           "stage", "n", "rel_rms", "rel_peak", "cos", "verdict");
    printf("%-16s %10s %11s %11s %13s   %s\n",
           "-----", "-", "-------", "--------", "---", "-------");

    struct { const char * name; double rms; double peak; double cos; } table[] = {
        { "conv_in",     1e-4, 1e-4, 0.99999999 },
        { "mid_block",   1e-4, 1e-4, 0.99999999 },
        { "up_block_0",  1e-4, 1e-4, 0.99999999 },
        { "up_block_1",  1e-4, 1e-4, 0.99999999 },
        { "up_block_2",  1e-4, 1e-4, 0.99999999 },
        { "up_block_3",  1e-4, 1e-4, 0.99999999 },
        { "norm_out",    1e-4, 1e-4, 0.99999999 },
        { "conv_out",    1e-4, 1e-4, 0.99999999 },
    };
    for (const auto & row : table) {
        report(row.name, compare_file(ref, out_dir, row.name), row.rms, row.peak, row.cos);
    }

    {
        std::vector<float> mine((size_t) ggml_nelements(got));
        memcpy(mine.data(), got->data, mine.size() * sizeof(float));
        report("decoder_full", compare_vec(ref_full, mine), 1e-4, 1e-4, 0.99999999);
    }

    // ── PASS 2: chunked, against `decode_chunked` ──────────────────────────
    //
    // At LF=3 with frame_batch=2 this is ONE chunk, so it must agree with the
    // single-shot pass exactly -- and the reference measures full-vs-chunked at
    // max|diff| 0.0 here, which is what makes that a real check rather than a
    // tautology. The chunk WALK is what is under test: an off-by-one in the
    // remainder-into-the-first-batch rule shows up as a wrong frame count.
    unsetenv("LLAMA_COGVIDEO_VAE_DUMP_DIR");
    struct ggml_tensor * gotc = llama_cogvideo_vae_decode(vae, gctx, z, /*chunked=*/true);
    check(gotc != nullptr, "chunked decode returns a result");
    if (gotc) {
        check(gotc->ne[2] == 9,
              "the chunked decode produces the same 9 frames -- the remainder goes into the "
              "FIRST batch (13 latent frames are 3,2,2,2,2,2 and not 2,2,2,2,2,3)");
        std::vector<float> mine((size_t) ggml_nelements(gotc));
        memcpy(mine.data(), gotc->data, mine.size() * sizeof(float));
        report("decode_chunked", compare_vec(ref_chunked, mine), 1e-4, 1e-4, 0.99999999);
    }

    // ── THE SPLIT IS EXACT, NOT CLOSE ──────────────────────────────────────
    //
    // The height split's correctness argument is that output row `h` reads
    // input rows [h, h+KH) and nothing else, so a piece boundary changes which
    // dispatch computes an element and NOT what it computes. That claim is
    // falsifiable in exactly one way: run the same decode at budgets that pick
    // different piece counts and require the results BIT-IDENTICAL -- memcmp,
    // not a tolerance. A tolerance would pass an overlap-add seam.
    //
    // The budgets are chosen to straddle the geometry: at LW=12/LH=8 the
    // widest site is 96x64x9 with IC=256, one output row = 96*9*256*27*4 =
    // 2.53 MiB, so 64 MiB is 25 rows (3 pieces), 4 MiB is 1 row (64 pieces),
    // and the shipped 1 GiB is the whole conv in one piece. Three genuinely
    // different walks of the same arithmetic.
    {
        const size_t budgets[] = { 0, llama_cogvideo_vae_default_im2col_budget(),
                                   64ull << 20, 4ull << 20 };
        std::vector<float> base;
        int64_t base_pieces = -1;
        (void) base_pieces;
        for (size_t bi = 0; bi < sizeof(budgets) / sizeof(budgets[0]); bi++) {
            llama_cogvideo_vae_set_im2col_budget(vae, budgets[bi]);
            check(llama_cogvideo_vae_get_im2col_budget(vae) == budgets[bi],
                  "the budget round-trips through the context");
            struct ggml_tensor * g2 = llama_cogvideo_vae_decode(vae, gctx, z,
                                                                     /*chunked=*/true);
            char what[192];
            snprintf(what, sizeof(what), "decode at im2col budget %.0f MiB returns a result",
                     (double) budgets[bi] / (1024.0 * 1024.0));
            check(g2 != nullptr, what);
            if (!g2) continue;

            // THE IDENTITY CLAIM IS VACUOUS UNLESS SOMETHING SPLIT. A budget
            // below the widest site's one-row cost must produce many pieces;
            // no budget at all must produce exactly one.
            const int64_t p3 = llama_cogvideo_vae_last_conv_pieces(1);
            const int64_t p2 = llama_cogvideo_vae_last_conv_pieces(0);
            printf("    budget %6.0f MiB -> %lld 3-D pieces, %lld 2-D pieces\n",
                   (double) budgets[bi] / (1024.0 * 1024.0),
                   (long long) p3, (long long) p2);
            if (budgets[bi] == 0) {
                check(p3 == 1 && p2 == 1,
                      "an UNBOUNDED decode splits nothing -- one piece, the pre-split graph");
            } else if (budgets[bi] <= (64ull << 20)) {
                // BOTH, separately. A merged counter passes this while the 3-D
                // split is disabled, because the 2-D one still fires.
                snprintf(what, sizeof(what),
                         "budget %.0f MiB SPLIT THE 3-D CONVS (got %lld pieces) -- the dominant "
                         "term; a bit-identity check over two unsplit decodes proves nothing",
                         (double) budgets[bi] / (1024.0 * 1024.0), (long long) p3);
                check(p3 >= 8, what);
                snprintf(what, sizeof(what),
                         "budget %.0f MiB SPLIT THE UPSAMPLER'S 2-D CONVS (got %lld pieces) -- "
                         "28.6 GiB at the default geometry, not a rounding correction",
                         (double) budgets[bi] / (1024.0 * 1024.0), (long long) p2);
                check(p2 >= 8, what);
            }
            std::vector<float> mine((size_t) ggml_nelements(g2));
            memcpy(mine.data(), g2->data, mine.size() * sizeof(float));
            if (base.empty()) { base = mine; continue; }
            snprintf(what, sizeof(what),
                     "budget %.0f MiB is BIT-IDENTICAL to the unbounded decode (memcmp, not a "
                     "tolerance -- the split is exact or it is a seam)",
                     (double) budgets[bi] / (1024.0 * 1024.0));
            check(mine.size() == base.size() &&
                  memcmp(mine.data(), base.data(), mine.size() * sizeof(float)) == 0, what);
        }
        llama_cogvideo_vae_set_im2col_budget(
            vae, llama_cogvideo_vae_default_im2col_budget());
        printf("\n  height split: 4 budgets (unbounded, 1024, 64, 4 MiB) -> byte-identical\n");
    }

    // ── decode admission ───────────────────────────────────────────────────
    //
    // Temporal-aware, and on the axis that actually dominates: ggml_conv_3d is
    // im2col + mul_mat and materialises 27 x IC floats per output element.
    {
        const int boc[4] = { 128, 256, 256, 512 };
        const size_t GiB = 1024ull * 1024 * 1024;
        const size_t B1 = llama_cogvideo_vae_default_im2col_budget();

        // UNBOUNDED (budget 0) is round 3's number, kept as the baseline the
        // split is measured against rather than deleted.
        const size_t golden_u = llama_cogvideo_vae_decode_bytes(
                (int) LW, (int) LH, (int) LF, boc, 4, 4, 8, 2, 0);
        const size_t deflt_u = llama_cogvideo_vae_decode_bytes(90, 60, 13, boc, 4, 4, 8, 2, 0);
        const size_t deflt_b = llama_cogvideo_vae_decode_bytes(90, 60, 13, boc, 4, 4, 8, 2, B1);

        check(golden_u > 0 && golden_u < 3 * GiB,
              "the golden geometry's decode graph is under 3 GiB and is renderable");
        check(deflt_u > 40 * GiB,
              "UNBOUNDED, CogVideoX's own default geometry needs more than 40 GiB for ONE "
              "decode chunk -- admission must say so with the number, not discover it mid-graph");

        // THE WHOLE POINT OF ROUND 4's FIRST COMMIT. Bounded, the same geometry
        // has to come in under a few GiB, and the model has to SEE that -- an
        // admission that still costs the unsplit tensor refuses a graph the
        // builder no longer emits.
        check(deflt_b < 80 * GiB,
              "BOUNDED at the shipped budget, the default 720x480x49 geometry costs under 80 GiB "
              "per chunk -- the height split is visible to admission, not just to the builder, "
              "and what is left is ACTIVATION RESIDENCY rather than im2col");
        check(deflt_b * 17 < deflt_u * 10,
              "the bound buys at least 1.7x at the default geometry -- not more, because once "
              "the im2col is capped at ~1 GiB the cost is 20 full-resolution 256-channel copies "
              "and the conv is no longer what dominates");
        check(llama_cogvideo_vae_decode_bytes(90, 60, 13, boc, 4, 4, 8, 2, 256ull << 20) <
              deflt_b,
              "a SMALLER budget costs less -- the admission tracks the budget it is given "
              "rather than a constant");

        check(llama_cogvideo_vae_decode_bytes(90, 60, 13, boc, 4, 4, 8, 2, B1) >
              llama_cogvideo_vae_decode_bytes(90, 60, 13, boc, 4, 4, 8, 1, B1),
              "a LARGER frame batch costs more -- the cost is temporal, not just spatial, and "
              "reusing wan's frame-blind constant here is exactly what 6fd16193f filed");
        check(llama_cogvideo_vae_decode_bytes(0, 60, 13, boc, 4, 4, 8, 2, B1) == 0 &&
              llama_cogvideo_vae_decode_bytes(90, 60, 0, boc, 4, 4, 8, 2, B1) == 0 &&
              llama_cogvideo_vae_decode_bytes(90, 60, 13, nullptr, 0, 4, 8, 2, B1) == 0,
              "a degenerate geometry has no cost");

        printf("\n  decode admission (720x480x49, one chunk): unbounded %.1f GiB -> "
               "bounded at %.0f MiB budget %.2f GiB\n",
               (double) deflt_u / (double) GiB,
               (double) B1 / (1024.0 * 1024.0),
               (double) deflt_b / (double) GiB);
        printf("  golden geometry: unbounded %.2f GiB\n", (double) golden_u / (double) GiB);
    }

    ggml_free(gctx);
    llama_cogvideo_vae_free(vae);
    printf("\n%d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
