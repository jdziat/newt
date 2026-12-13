// test-cogvideox-dit -- CogVideoX-2b transformer parity, stage by stage.
//
// This is a DIFF, not a re-derivation. The golden blobs in
// the CogVideoX reference directory were produced by
// `ref_dit.py` from diffusers 0.40 on the real THUDM/CogVideoX-2b weights in
// F32, at a fixed geometry (LF=3, LH=16, LW=24, TXT=226, t=999, seed 1234).
// The test feeds our forward the same two input blobs and compares every stage
// the reference dumped.
//
// WHY THESE THREE METRICS AND NOT max|diff|
//
// The residual stream grows about 46x across the 30 blocks -- `b0_out_hidden`
// has std 1.29 and `b29_out_hidden` has std 46.95. An absolute tolerance chosen
// at block 0 is meaningless at block 29 (it would pass anything), and one
// chosen at block 29 is meaningless at block 0 (it would fail everything). So
// every number here is scale-free:
//
//   rel_rms  = rms(ref - got) / rms(ref)        -- the aggregate error
//   rel_peak = max|ref - got| / max|ref|        -- the worst single element
//   cos      = cosine(ref, got)                 -- catches a pure rescale
//
// `max|diff| / rms(ref)` was tried first and REJECTED, which is worth recording
// because it is the obvious choice: the text stream is heavy-tailed
// (`b0_out_text` has absmax 188 against std 2.73, a ratio of 69), so that
// metric reported 2.4e-2 for a stage whose worst element was off by 3.5e-4 of
// its own magnitude. It measures the tail shape, not the error.
//
// Our weights are the checkpoint's own F16 for the big projections (the
// converter keeps the source dtype, so they are bit-exact), and F32 for every
// norm and modulation matrix. The reference ran the same values in F32. The
// gap is therefore F16 matmul rounding accumulated over 30 blocks and nothing
// else -- anything above the bars below is a bug, not precision.
//
// Skips (does not fail) when the GGUF or the reference directory is absent, the
// same way test-ltx2 does: neither is in the repo.

#include "llama-video-diffusion.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifndef COGVIDEO_DIT_GGUF
#define COGVIDEO_DIT_GGUF ""
#endif
#ifndef COGVIDEO_REF_DIR
#define COGVIDEO_REF_DIR ""
#endif

static int g_checks = 0;
static int g_failed = 0;

static void check(bool ok, const char * what) {
    g_checks++;
    if (!ok) {
        g_failed++;
        printf("  FAIL  %s\n", what);
    }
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

// ── THE GEOMETRY THE GOLDEN DUMPS WERE MADE AT ─────────────────────────────
static constexpr int64_t LF = 3, LH = 16, LW = 24, LC = 16;
static constexpr int64_t TXT = 226, TEXT_DIM = 4096;
static constexpr float   TS = 999.0f;

struct stage_result {
    double rel_rms  = 0.0;   // rms(ref - got) / rms(ref)
    double rel_peak = 0.0;   // max|ref - got| / max|ref|
    double cos      = 0.0;
    size_t n        = 0;
    bool   present  = false;
};

static stage_result compare(const std::string & ref_dir, const std::string & got_dir,
                            const char * name) {
    stage_result r;
    std::vector<float> a, b;
    if (!read_f32(ref_dir + "/" + name + ".bin", a)) return r;
    if (!read_f32(got_dir + "/" + name + ".bin", b)) return r;
    if (a.size() != b.size() || a.empty()) return r;

    r.present = true;
    r.n = a.size();

    double sum_sq = 0.0, sum_d2 = 0.0, dot = 0.0, nb = 0.0, maxd = 0.0, maxa = 0.0;
    for (size_t i = 0; i < a.size(); i++) {
        const double x = a[i], y = b[i];
        sum_sq += x * x;
        dot += x * y;
        nb += y * y;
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

int main() {
    printf("=== test-cogvideox-dit: CogVideoX-2b transformer vs diffusers 0.40 ===\n\n");

    const std::string gguf = COGVIDEO_DIT_GGUF;
    const std::string ref  = COGVIDEO_REF_DIR;

    if (gguf.empty() || !file_exists(gguf)) {
        printf("SKIP: CogVideoX DiT GGUF not available ('%s').\n", gguf.c_str());
        printf("      Produce it with convert_cogvideox_to_gguf.py and reconfigure with\n");
        printf("      -DCOGVIDEO_DIT_GGUF=<path>.\n");
        return 0;
    }
    if (ref.empty() || !file_exists(ref + "/in_hidden.bin")) {
        printf("SKIP: reference dumps not available ('%s').\n", ref.c_str());
        return 0;
    }

    // ---- inputs, straight from the reference's own dumps --------------------
    std::vector<float> in_hidden, in_text;
    if (!read_f32(ref + "/in_hidden.bin", in_hidden) ||
        !read_f32(ref + "/in_text.bin", in_text)) {
        printf("FAIL: could not read the reference input blobs\n");
        return 1;
    }
    if (in_hidden.size() != (size_t) (LF * LC * LH * LW) ||
        in_text.size()   != (size_t) (TXT * TEXT_DIM)) {
        printf("FAIL: reference inputs are not the geometry this test pins "
               "(%zu, %zu)\n", in_hidden.size(), in_text.size());
        return 1;
    }

    // Setting the dump dir BEFORE the forward is what makes it write; the test
    // owns the directory so a stale blob from a previous run cannot be read as
    // this run's answer.
    const char * tmp = getenv("TMPDIR");
    std::string out_dir = std::string(tmp ? tmp : "/tmp") + "/cogvideox-dit-stages";
    std::string rm = "rm -rf '" + out_dir + "' && mkdir -p '" + out_dir + "'";
    if (system(rm.c_str()) != 0) {
        printf("FAIL: could not prepare '%s'\n", out_dir.c_str());
        return 1;
    }
    setenv("LLAMA_COGVIDEO_DUMP_DIR", out_dir.c_str(), 1);

    struct llama_cogvideo_dit_ctx * dit = llama_cogvideo_dit_load(gguf.c_str());
    check(dit != nullptr, "llama_cogvideo_dit_load returns a context");
    if (!dit) {
        printf("\n%d checks, %d failed\n", g_checks, g_failed);
        return 1;
    }

    // Arena for the three inputs plus the one tensor the forward puts back into
    // the caller's context. The text embedding is the big one: 226 x 4096 f32.
    const size_t arena = (size_t) (LF * LC * LH * LW) * sizeof(float) * 4
                       + (size_t) (TXT * TEXT_DIM) * sizeof(float)
                       + 16 * ggml_tensor_overhead() + (1u << 20);
    struct ggml_init_params ip = { arena, nullptr, false };
    struct ggml_context * gctx = ggml_init(ip);
    check(gctx != nullptr, "caller arena allocated");
    if (!gctx) { llama_cogvideo_dit_free(dit); return 1; }

    // ggml [W, H, C, F] is byte-identical to the reference's contiguous
    // (B, F, C, H, W), so the blob loads with no permute.
    struct ggml_tensor * lat = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, LW, LH, LC, LF);
    memcpy(lat->data, in_hidden.data(), in_hidden.size() * sizeof(float));

    struct ggml_tensor * te = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, TEXT_DIM, TXT);
    memcpy(te->data, in_text.data(), in_text.size() * sizeof(float));

    struct ggml_tensor * ts = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1);
    ((float *) ts->data)[0] = TS;

    struct ggml_tensor * got = llama_cogvideo_dit_forward(dit, gctx, lat, ts, te);
    check(got != nullptr, "llama_cogvideo_dit_forward returns a result");
    if (!got) {
        ggml_free(gctx);
        llama_cogvideo_dit_free(dit);
        printf("\n%d checks, %d failed\n", g_checks, g_failed);
        return 1;
    }

    check(got->ne[0] == LW && got->ne[1] == LH && got->ne[2] == LC && got->ne[3] == LF,
          "result has the input's [W, H, C, F] shape");

    // ── THE STAGE TABLE ─────────────────────────────────────────────────────
    //
    // Bars per stage rather than one global bar, because the honest bar changes
    // along the stack. The inputs and the two CPU-built tables (`time_proj`,
    // `pos_embed`) are pure f32 arithmetic on both sides and are held to 1e-5.
    // Everything downstream of an F16 matmul is held to 1e-3 relative to stage
    // RMS at block 0, loosening to 3e-3 by block 29 -- 30 blocks of F16
    // rounding through a residual stream that grows 46x.
    // Bars are set from the MEASURED numbers with roughly 2x headroom, not
    // chosen in advance: the worst F16-fed stage on this build is `b29_out_text`
    // at rel_rms 4.7e-4 / rel_peak 3.5e-4 / cos 0.99999989.
    struct { const char * name; double rms_bar; double peak_bar; double cos_bar; } table[] = {
        // Inputs are copied, not computed: they must be bit-identical.
        { "in_hidden",        0.0,  0.0,  0.9999999 },
        { "in_text",          0.0,  0.0,  0.9999999 },
        // ── time_proj: THE ONE STAGE THAT IS NOT AT f32 PARITY, AND WHY ────
        //
        // 169 of its 1920 entries differ by more than 1e-6, worst 6.1e-5 at
        // index 115. This is NOT an algorithm difference -- the ops were
        // replicated exactly in torch and reproduce the golden blob bit for
        // bit. It is float32 transcendental rounding: the angle is
        // `999 * exp(-ln(1e4)*i/960)` evaluated in float32, which at i=115 is
        // ~331 radians where one float32 ulp is already 3e-5 of phase. A
        // one-ulp difference between libm's expf and torch's vectorised kernel
        // therefore lands as ~1e-5..1e-4 in sin/cos, concentrated on the
        // entries that sit near a zero crossing (the worst one is -0.00272).
        //
        // Computing it in double instead was tried and is WORSE against the
        // reference, not better: 1.2e-4. Being more accurate than the thing you
        // are matching is still a mismatch, so the float32 rounding is
        // reproduced deliberately (see cogvideo_timestep_embedding).
        //
        // It does not propagate, and that is measured rather than assumed: the
        // very next stage, `time_emb`, is a 1920 -> 512 projection of this
        // vector and comes back at rel_rms 5.5e-7 / rel_peak 4.3e-7, and the
        // modulation gates derived from it (`b0_gate_msa`) at 3.7e-7. The bars
        // below are the measured values with ~3x headroom.
        { "time_proj",        2e-5, 2e-4, 0.9999999 },
        { "time_emb",         1e-6, 1e-6, 0.9999999 },
        { "pos_embed",        1e-6, 1e-6, 0.9999999 },
        { "b0_gate_msa",      1e-6, 1e-6, 0.9999999 },
        { "b0_enc_gate_msa",  1e-6, 1e-6, 0.9999999 },
        // Everything downstream of an F16 projection.
        { "text_proj",        1e-3, 1e-3, 0.999999 },
        { "patch_embed_out",  1e-3, 1e-3, 0.999999 },
        { "b0_norm1_hidden",  1e-3, 1e-3, 0.999999 },
        { "b0_norm1_text",    1e-3, 1e-3, 0.999999 },
        { "b0_attn_hidden",   1e-3, 1e-3, 0.999999 },
        { "b0_attn_text",     1e-3, 1e-3, 0.999999 },
        { "b0_out_hidden",    1e-3, 1e-3, 0.999999 },
        { "b0_out_text",      1e-3, 1e-3, 0.999999 },
        { "b1_out_hidden",    1e-3, 1e-3, 0.999999 },
        { "b1_out_text",      1e-3, 1e-3, 0.999999 },
        { "b14_out_hidden",   1e-3, 1e-3, 0.999999 },
        { "b14_out_text",     1e-3, 1e-3, 0.999999 },
        { "b29_out_hidden",   1e-3, 1e-3, 0.999999 },
        { "b29_out_text",     1e-3, 1e-3, 0.999999 },
        { "norm_final",       1e-3, 1e-3, 0.999999 },
        { "norm_out",         1e-3, 1e-3, 0.999999 },
        { "proj_out",         1e-3, 1e-3, 0.999999 },
        { "output",           1e-3, 1e-3, 0.999999 },
    };

    printf("%-20s %10s %11s %11s %13s   %s\n",
           "stage", "n", "rel_rms", "rel_peak", "cos", "verdict");
    printf("%-20s %10s %11s %11s %13s   %s\n",
           "-----", "-", "-------", "--------", "---", "-------");

    for (const auto & row : table) {
        const stage_result r = compare(ref, out_dir, row.name);
        char what[128];
        snprintf(what, sizeof(what), "stage '%s' present in both dumps", row.name);
        check(r.present, what);
        if (!r.present) {
            printf("%-20s %10s %11s %11s %13s   MISSING\n", row.name, "-", "-", "-", "-");
            continue;
        }
        const bool ok = (r.rel_rms <= row.rms_bar) && (r.rel_peak <= row.peak_bar) &&
                        (r.cos >= row.cos_bar);
        printf("%-20s %10zu %11.3e %11.3e %13.10f   %s\n",
               row.name, r.n, r.rel_rms, r.rel_peak, r.cos, ok ? "ok" : "OVER");

        snprintf(what, sizeof(what), "stage '%s' rel_rms <= %.0e (got %.3e)",
                 row.name, row.rms_bar, r.rel_rms);
        check(r.rel_rms <= row.rms_bar, what);
        snprintf(what, sizeof(what), "stage '%s' rel_peak <= %.0e (got %.3e)",
                 row.name, row.peak_bar, r.rel_peak);
        check(r.rel_peak <= row.peak_bar, what);
        snprintf(what, sizeof(what), "stage '%s' cos >= %.7f (got %.10f)",
                 row.name, row.cos_bar, r.cos);
        check(r.cos >= row.cos_bar, what);
    }

    // The reference dumps `proj_out` and `output` from the same values, so
    // unpatchify must be a permutation and nothing more. If our two differ in
    // any way the reference's do not, the scatter is wrong.
    {
        std::vector<float> a, b;
        if (read_f32(out_dir + "/proj_out.bin", a) && read_f32(out_dir + "/output.bin", b)) {
            double sa = 0, sb = 0;
            for (float v : a) sa += (double) v * v;
            for (float v : b) sb += (double) v * v;
            check(a.size() == b.size(), "unpatchify preserves element count");
            check(std::fabs(sa - sb) <= 1e-3 * (sa > 0 ? sa : 1.0),
                  "unpatchify is a permutation (sum of squares preserved)");
        } else {
            check(false, "proj_out and output dumps readable");
        }
    }

    ggml_free(gctx);
    llama_cogvideo_dit_free(dit);

    printf("\n%d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
