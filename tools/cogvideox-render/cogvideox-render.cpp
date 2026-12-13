// cogvideox-render -- a CogVideoX-2b text-to-video render, composed from the
// four components this branch verified one at a time.
//
// WHY THIS IS A STANDALONE TOOL AND NOT A BRANCH IN
// `llama_video_diffusion_generate_video`.
//
// The shared pipeline entry point is one 11k-line translation unit that eight
// other architectures route through, and CogVideoX needs THREE separate GGUFs
// (transformer, VAE, T5) where `llama_video_diffusion_load` takes one
// path. Adding a fourth conditioning scheme, a third latent layout and a
// multi-file loader to that function in the same change that produces the
// first render would make a failed render un-bisectable: the bug could be in
// the model or in the plumbing, and there would be no way to tell which.
//
// This tool calls the four PUBLIC, INDIVIDUALLY GOLDEN-TESTED entry points and
// nothing else:
//
//   llama_cogvideo_encode_prompt   test-cogvideox-t5    20 checks
//   llama_cogvideo_schedule_*      test-cogvideox-schedule 93 checks
//   llama_cogvideo_dit_forward     test-cogvideox-dit  106 checks x2
//   llama_cogvideo_vae_decode      test-cogvideox-vae   76 checks
//
// so a wrong render localises to the composition, which is this file, and the
// per-stage goldens stay the instrument.
//
// ── THE THREE THINGS THE COMPOSITION ITSELF HAS TO GET RIGHT ───────────────
//
// 1. c_in COMES FROM THE DEDICATED FUNCTION.
//    `llama_cogvideo_schedule_input_scale`, never
//    `llama_scheduler_get_input_scale`. Round 1's finding: this schedule
//    rescales to ZERO TERMINAL SNR, so alphas_cumprod[999] is exactly 0 and
//    sigma = sqrt((1-a)/a) is not large but UNDEFINED. The reference's
//    `scale_model_input` is the identity and `init_noise_sigma` is 1.0. The
//    shared sigma-space helper would divide by sqrt(inf^2 + 1).
//
// 2. THE TWO LATENT LAYOUTS ARE NOT THE SAME, AND NEITHER IS A BUG.
//    The DiT takes [W, H, C, F] -- byte-identical to torch (B, F, C, H, W).
//    The VAE takes [W, H, T, C] -- byte-identical to torch (B, C, T, H, W).
//    Both were pinned that way against their own golden dumps, so the handoff
//    between them is a real transpose of the two interior axes and not an
//    oversight to be normalised away.
//
// 3. CFG IS THE PLAIN FORMULA, AT THE PLAIN SCALE.
//    Read out of `pipeline_cogvideox.py` rather than assumed:
//      noise_pred = uncond + guidance_scale * (text - uncond)
//    with `guidance_scale = 6` and -- the part worth checking, because some
//    CogVideoX configs do use it -- `use_dynamic_cfg` DEFAULTING TO FALSE on
//    this pipeline. The dynamic form
//      1 + g * (1 - cos(pi * ((N - t)/N)^5)) / 2
//    is implemented here behind an explicit flag so the default path is the
//    reference default and the alternative is available rather than folklore.
//
// Usage:
//   cogvideox-render --dit D.gguf --vae V.gguf --t5 T.gguf --out DIR \
//                    [--prompt P] [--negative P] [--width W] [--height H] \
//                    [--frames N] [--steps N] [--cfg F] [--seed N] \
//                    [--dynamic-cfg] [--conv-chunk-mb N]

#include "llama-video-diffusion.h"
#include "llama-text-encoder.h"
#include "llama-media.h"
#include "ggml.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <random>
#include <string>
#include <vector>

namespace {

struct opts {
    std::string dit, vae, t5, out = "cogvideox-render";
    std::string prompt =
        "A giant orange panda sitting on a wooden bench in a bamboo forest, "
        "slowly eating a green bamboo shoot, warm afternoon sunlight, "
        "gentle camera push-in.";
    std::string negative;
    // THE TRAJECTORY INSTRUMENT (round 5). `--init-latent` replaces the seeded
    // noise with a file, so this tool and the reference pipeline share an INPUT
    // rather than sharing a seed and hoping two RNGs agree; `--dump-dir` writes
    // the per-timestep latent and both CFG branches. Together they turn "the
    // render looks wrong" into "the two trajectories first differ at step N".
    std::string init_latent, dump_dir;
    int   width = 720, height = 480, frames = 49, steps = 50, seed = 42;
    float cfg = 6.0f;
    bool  dynamic_cfg = false;
    long  conv_chunk_mb = -1;
};

// Raw little-endian f32, in ggml memory order -- the same convention every
// `ref_*.py` dump on this branch uses, so a diff is a memcmp-shaped operation
// and not a format negotiation.
bool dump_bin(const std::string & dir, const char * name, const float * p, size_t n) {
    if (dir.empty()) return true;
    char path[1200];
    snprintf(path, sizeof(path), "%s/%s.bin", dir.c_str(), name);
    FILE * f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "render: cannot write '%s'\n", path); return false; }
    const bool ok = fwrite(p, sizeof(float), n, f) == n;
    fclose(f);
    return ok;
}

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// CogVideoX's frame-count rule, on the ENCODE side. The VAE decodes LF latent
// frames to `r*(LF-1)+1` pixel frames when LF is odd, so a request of 49
// frames is 13 latent frames and a request that does not land on that lattice
// is snapped rather than silently rounded somewhere downstream.
int64_t latent_frames_for(int frames, int r) {
    if (frames <= 1) return 1;
    return (int64_t) ((frames - 1) / r) + 1;
}

}  // namespace

int main(int argc, char ** argv) {
    opts o;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * { return (i + 1 < argc) ? argv[++i] : ""; };
        if      (a == "--dit")      o.dit = next();
        else if (a == "--vae")      o.vae = next();
        else if (a == "--t5")       o.t5 = next();
        else if (a == "--out")      o.out = next();
        else if (a == "--prompt")   o.prompt = next();
        else if (a == "--negative") o.negative = next();
        else if (a == "--width")    o.width = atoi(next());
        else if (a == "--height")   o.height = atoi(next());
        else if (a == "--frames")   o.frames = atoi(next());
        else if (a == "--steps")    o.steps = atoi(next());
        else if (a == "--cfg")      o.cfg = (float) atof(next());
        else if (a == "--seed")     o.seed = atoi(next());
        else if (a == "--init-latent") o.init_latent = next();
        else if (a == "--dump-dir")    o.dump_dir = next();
        else if (a == "--dynamic-cfg") o.dynamic_cfg = true;
        else if (a == "--conv-chunk-mb") o.conv_chunk_mb = atol(next());
        else { fprintf(stderr, "unknown argument '%s'\n", a.c_str()); return 1; }
    }
    // DECODE-ONLY MODE. `--steps 0 --init-latent L.bin` decodes L and stops:
    // no T5, no DiT, no schedule. It exists because "the latent is wrong" and
    // "the decoder is wrong" are two claims and this separates them in four
    // minutes -- decode the REFERENCE's final latent through OUR VAE and the
    // question is answered without another 20-minute denoise.
    // REVIEW FINDING 3, and it is worth spelling out because the shape of the
    // bug is the shape of a whole class of them. `--steps -1` used to be
    // accepted: `llama_cogvideo_schedule_set_steps` returns -1 as its
    // ERROR SENTINEL, the guard below compared `!= o.steps`, and -1 != -1 is
    // false -- so the refusal did not fire, the `for (i < o.steps)` loop never
    // ran, and the tool decoded the raw seed noise and reported success. A
    // sentinel that collides with a legal-looking input value is only caught by
    // validating the INPUT, so the input is validated here, before anything is
    // loaded.
    if (o.steps < 0) {
        fprintf(stderr, "render: --steps %d is not a step count. Use a positive number, or 0 "
                        "with --init-latent for decode-only.\n", o.steps);
        return 1;
    }
    const bool decode_only = (o.steps == 0);
    if (decode_only && o.init_latent.empty()) {
        fprintf(stderr, "render: --steps 0 is decode-only and needs --init-latent\n");
        return 1;
    }
    if (o.vae.empty() || (!decode_only && (o.dit.empty() || o.t5.empty()))) {
        fprintf(stderr, "usage: cogvideox-render --dit D --vae V --t5 T --out DIR [...]\n"
                        "       cogvideox-render --vae V --steps 0 --init-latent L.bin --out DIR\n");
        return 1;
    }

    // ── geometry, refused up front rather than discovered mid-graph ────────
    const int sp = 8, tr = 4, patch = 2;
    if (o.width % (sp * patch) || o.height % (sp * patch)) {
        fprintf(stderr,
                "render: %dx%d does not land on CogVideoX's grid. The latent is width/%d and "
                "the DiT patchifies by %d, so both dimensions must be multiples of %d.\n",
                o.width, o.height, sp, patch, sp * patch);
        return 1;
    }
    const int64_t LW = o.width / sp, LH = o.height / sp;
    const int64_t LF = latent_frames_for(o.frames, tr);
    const int64_t out_frames = llama_cogvideo_vae_decoded_frames(LF, tr);
    if (out_frames != o.frames) {
        fprintf(stderr,
                "render: %d frames snapped to %lld -- the decoder produces r*(LF-1)+1 frames "
                "from %lld latent frames and nothing in between.\n",
                o.frames, (long long) out_frames, (long long) LF);
        o.frames = (int) out_frames;
    }

    fprintf(stderr, "render: %dx%d, %d frames (latent %lldx%lldx%lld), %d steps, cfg %.1f%s, seed %d\n",
            o.width, o.height, o.frames, (long long) LW, (long long) LH, (long long) LF,
            o.steps, o.cfg, o.dynamic_cfg ? " (dynamic)" : "", o.seed);

    // ── load ───────────────────────────────────────────────────────────────
    double t0 = now_s();
    struct llama_cogvideo_dit_ctx * dit = nullptr;
    if (!decode_only) {
        dit = llama_cogvideo_dit_load(o.dit.c_str());
        if (!dit) { fprintf(stderr, "render: DiT load failed\n"); return 1; }
    }
    struct llama_cogvideo_vae_ctx * vae = llama_cogvideo_vae_load(o.vae.c_str());
    if (!vae) { fprintf(stderr, "render: VAE load failed\n"); return 1; }
    if (o.conv_chunk_mb >= 0) {
        llama_cogvideo_vae_set_im2col_budget(vae, (size_t) o.conv_chunk_mb * 1024 * 1024);
    }

    const int TXT  = dit ? llama_cogvideo_dit_max_text_seq_length(dit) : 0;
    const int TDIM = dit ? llama_cogvideo_dit_text_embed_dim(dit) : 0;
    const float sf = llama_cogvideo_vae_scaling_factor(vae);
    fprintf(stderr, "render: text window %d x %d, VAE scaling_factor %.8f (READ FROM THE GGUF, "
                    "not the 0.7 that belongs to the 5B checkpoint)\n", TXT, TDIM, sf);

    // ── admission, before anything large is allocated ──────────────────────
    //
    // REVIEW FINDING 5. This block used to be a bare `fprintf` under this exact
    // heading: it computed `llama_cogvideo_vae_decode_bytes` -- the only
    // non-test caller of it -- printed the number, and continued. The whole
    // height-split budget produced an honest figure that no control flow read,
    // under a comment promising it was checked.
    //
    // It is now `llama_cogvideo_admit`, which is also review finding 6:
    // ONE refusal, charging the DiT weights, the VAE weights and the LARGER of
    // the two graphs against one budget. It also stops the tool restating the
    // checkpoint's `block_out_channels` and compression ratios by hand -- those
    // now come from the loaded VAE, so a checkpoint with different ones cannot
    // be costed against 2b's.
    {
        char err[768];
        if (!llama_cogvideo_admit(dit, vae, (int) LW, (int) LH, (int) LF,
                                       /*budget=*/0, err, sizeof(err))) {
            fprintf(stderr, "render: REFUSED -- %s\n", err);
            llama_cogvideo_vae_free(vae);
            llama_cogvideo_dit_free(dit);
            return 1;
        }
        fprintf(stderr,
                "render: admission passed -- DiT weights %.2f GiB, VAE weights %.2f GiB, "
                "VAE decode graph %.2f GiB at a %.0f MiB im2col budget, against a %.2f GiB "
                "budget\n",
                (double) llama_cogvideo_dit_weight_bytes(dit) / (1024.0*1024.0*1024.0),
                (double) llama_cogvideo_vae_weight_bytes(vae) / (1024.0*1024.0*1024.0),
                (double) llama_cogvideo_vae_decode_bytes_for(vae, (int) LW, (int) LH, (int) LF)
                    / (1024.0*1024.0*1024.0),
                (double) llama_cogvideo_vae_get_im2col_budget(vae) / (1024.0*1024.0),
                (double) llama_video_diffusion_decode_budget_bytes() / (1024.0*1024.0*1024.0));
    }

    // ── T5 conditioning ────────────────────────────────────────────────────
    std::vector<float> cond_h, unc_h;
    if (!decode_only) {
    const size_t txt_arena = (size_t) TXT * TDIM * 4 * 4 + 64 * ggml_tensor_overhead() + (1u << 20);
    struct ggml_init_params tip = { txt_arena, nullptr, false };
    struct ggml_context * tctx = ggml_init(tip);

    struct llama_text_encoder_params tp =
        llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_T5_XXL);
    struct llama_text_encoder_ctx * te =
        llama_text_encoder_load_with_params(o.t5.c_str(), tp);
    if (!te) { fprintf(stderr, "render: T5 load failed\n"); return 1; }

    struct ggml_tensor * cond = llama_cogvideo_encode_prompt(te, tctx, o.prompt.c_str(), TXT);
    // `negative_prompt or ""` -- the empty string is a real encode, not a zero
    // tensor, and it is half of the guidance direction.
    struct ggml_tensor * uncond = (o.cfg > 1.0f)
        ? llama_cogvideo_encode_prompt(te, tctx, o.negative.c_str(), TXT)
        : nullptr;
    if (!cond || (o.cfg > 1.0f && !uncond)) {
        fprintf(stderr, "render: prompt encoding failed\n");
        return 1;
    }
    // T5 is ~5 GB resident and is not needed again. Freed before the denoise
    // loop so it is not competing with the DiT for a CPU render's RAM.
    cond_h.resize((size_t) ggml_nelements(cond));
    memcpy(cond_h.data(), cond->data, cond_h.size() * sizeof(float));
    if (uncond) {
        unc_h.resize((size_t) ggml_nelements(uncond));
        memcpy(unc_h.data(), uncond->data, unc_h.size() * sizeof(float));
    }
    ggml_free(tctx);
    llama_text_encoder_free(te);
    fprintf(stderr, "render: conditioning done (%.1f s)\n", now_s() - t0);
    }  // !decode_only

    // ── schedule ───────────────────────────────────────────────────────────
    //
    // The five arguments are the 2b `scheduler_config.json`: 1000 train steps,
    // beta 0.00085 -> 0.012 scaled_linear, snr_shift_scale 3.0, zero-terminal-
    // SNR rescale on, set_alpha_to_one on.
    struct llama_cogvideo_schedule * sch = nullptr;
    if (!decode_only) {
        sch = llama_cogvideo_schedule_create(1000, 0.00085f, 0.012f, 3.0f, 1, 1);
        // `<= 0 ||` FIRST: see the note on --steps above. Testing the return
        // value against a positive floor before comparing it to the request is
        // what stops an error sentinel from ever matching the request again.
        const int got = sch ? llama_cogvideo_schedule_set_steps(sch, o.steps) : -1;
        if (!sch || got <= 0 || got != o.steps) {
            fprintf(stderr, "render: schedule refused %d steps (set_steps returned %d)\n",
                    o.steps, got);
            return 1;
        }
    }

    // ── the latent ─────────────────────────────────────────────────────────
    //
    // DiT layout [W, H, C, F]. `init_noise_sigma` is 1.0 on this scheduler, so
    // the seed is unit-variance Gaussian with NO sigma multiply -- the same
    // zero-terminal-SNR fact that makes c_in 1.
    const int64_t LC = llama_cogvideo_vae_latent_channels(vae);
    const size_t  N  = (size_t) LW * LH * LC * LF;
    std::vector<float> lat(N), pred_c(N), pred_u(N), pred(N);
    if (!o.init_latent.empty()) {
        // The reference pipeline takes `latents=` too, so this is the only way
        // to make the two trajectories comparable element by element: a seed is
        // not a shared input across two different RNGs.
        FILE * f = fopen(o.init_latent.c_str(), "rb");
        if (!f) { fprintf(stderr, "render: cannot open --init-latent '%s'\n", o.init_latent.c_str()); return 1; }
        fseek(f, 0, SEEK_END);
        const long bytes = ftell(f);
        fseek(f, 0, SEEK_SET);
        if ((size_t) bytes != N * sizeof(float)) {
            fprintf(stderr, "render: --init-latent is %ld bytes; this geometry needs %zu "
                            "([W,H,C,F] = %lldx%lldx%lldx%lld f32)\n",
                    bytes, N * sizeof(float), (long long) LW, (long long) LH,
                    (long long) LC, (long long) LF);
            fclose(f);
            return 1;
        }
        if (fread(lat.data(), sizeof(float), N, f) != N) {
            fprintf(stderr, "render: short read on --init-latent\n"); fclose(f); return 1;
        }
        fclose(f);
        fprintf(stderr, "render: initial latent read from %s (seed ignored)\n", o.init_latent.c_str());
    } else {
        std::mt19937 rng((uint32_t) o.seed);
        std::normal_distribution<float> g(0.0f, 1.0f);
        for (size_t i = 0; i < N; i++) lat[i] = g(rng);
    }
    if (!o.dump_dir.empty()) {
        char mk[1200];
        snprintf(mk, sizeof(mk), "mkdir -p '%s'", o.dump_dir.c_str());
        if (system(mk) != 0) { fprintf(stderr, "render: cannot create dump dir\n"); return 1; }
        if (!dump_bin(o.dump_dir, "init", lat.data(), N)) return 1;
    }

    const size_t step_arena = N * sizeof(float) * 6
                            + (size_t) TXT * TDIM * sizeof(float) * 2
                            + 64 * ggml_tensor_overhead() + (4u << 20);

    // ── denoise ────────────────────────────────────────────────────────────
    const double t_denoise0 = now_s();
    for (int i = 0; i < o.steps; i++) {
        const int t = llama_cogvideo_schedule_timestep(sch, i);

        // THE DEDICATED INPUT SCALE. Not the shared sigma-space one.
        const float c_in = llama_cogvideo_schedule_input_scale(sch, t);

        struct ggml_init_params sip = { step_arena, nullptr, false };
        struct ggml_context * sctx = ggml_init(sip);
        if (!sctx) { fprintf(stderr, "render: step arena failed\n"); return 1; }

        struct ggml_tensor * lt = ggml_new_tensor_4d(sctx, GGML_TYPE_F32, LW, LH, LC, LF);
        float * ld = (float *) lt->data;
        for (size_t k = 0; k < N; k++) ld[k] = lat[k] * c_in;

        struct ggml_tensor * ts = ggml_new_tensor_1d(sctx, GGML_TYPE_F32, 1);
        ((float *) ts->data)[0] = (float) t;

        struct ggml_tensor * tc = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, TDIM, TXT);
        memcpy(tc->data, cond_h.data(), cond_h.size() * sizeof(float));

        struct ggml_tensor * pc = llama_cogvideo_dit_forward(dit, sctx, lt, ts, tc);
        if (!pc) { fprintf(stderr, "render: DiT forward failed at step %d\n", i); return 1; }
        memcpy(pred_c.data(), pc->data, N * sizeof(float));

        if (o.cfg > 1.0f) {
            struct ggml_tensor * tu = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, TDIM, TXT);
            memcpy(tu->data, unc_h.data(), unc_h.size() * sizeof(float));
            struct ggml_tensor * pu = llama_cogvideo_dit_forward(dit, sctx, lt, ts, tu);
            if (!pu) { fprintf(stderr, "render: uncond forward failed at step %d\n", i); return 1; }
            memcpy(pred_u.data(), pu->data, N * sizeof(float));

            float g = o.cfg;
            if (o.dynamic_cfg) {
                // The reference's own expression, verbatim, including that it
                // uses the RAW timestep against the STEP COUNT -- the ratio is
                // not in [0,1] and that is what the reference computes.
                const double r = (double) (o.steps - t) / (double) o.steps;
                g = 1.0f + o.cfg * (float) ((1.0 - std::cos(M_PI * std::pow(r, 5.0))) / 2.0);
            }
            for (size_t k = 0; k < N; k++) {
                pred[k] = pred_u[k] + g * (pred_c[k] - pred_u[k]);
            }
        } else {
            pred = pred_c;
        }

        if (!o.dump_dir.empty()) {
            char nm[64];
            snprintf(nm, sizeof(nm), "lat_%02d",    i); dump_bin(o.dump_dir, nm, lat.data(),    N);
            snprintf(nm, sizeof(nm), "pred_c_%02d", i); dump_bin(o.dump_dir, nm, pred_c.data(), N);
            if (o.cfg > 1.0f) {
                snprintf(nm, sizeof(nm), "pred_u_%02d", i); dump_bin(o.dump_dir, nm, pred_u.data(), N);
            }
            snprintf(nm, sizeof(nm), "pred_%02d", i);   dump_bin(o.dump_dir, nm, pred.data(),   N);
        }

        // v-prediction DDIM, in alpha space. `prev` may alias `sample`.
        if (!llama_cogvideo_schedule_step(sch, pred.data(), t, lat.data(), lat.data(), N)) {
            fprintf(stderr, "render: schedule step refused at i=%d t=%d\n", i, t);
            return 1;
        }
        ggml_free(sctx);

        const double el = now_s() - t_denoise0;
        fprintf(stderr, "render: step %d/%d (t=%d, c_in=%.3f) %.1f s elapsed, ~%.1f s remaining\n",
                i + 1, o.steps, t, c_in, el, el / (i + 1) * (o.steps - i - 1));
    }
    llama_cogvideo_schedule_free(sch);
    llama_cogvideo_dit_free(dit);
    if (!o.dump_dir.empty()) dump_bin(o.dump_dir, "latents", lat.data(), N);

    // ── decode ─────────────────────────────────────────────────────────────
    //
    // TWO TRANSFORMS, and both are load-bearing.
    //
    // 1. `1 / scaling_factor`. The VAE was trained on latents scaled by
    //    1.15258426 (2b's own number, read from the GGUF above -- 0.7 is the
    //    5B value and using it decodes at uniformly the wrong contrast with no
    //    error anywhere).
    // 2. [W, H, C, F] -> [W, H, T, C]. The DiT's layout and the VAE's differ
    //    in their two interior axes; see the note at the top.
    const double t_dec0 = now_s();
    const size_t dec_arena = (size_t) o.width * o.height * o.frames * 3 * sizeof(float)
                           + (size_t) N * sizeof(float)
                           + 64 * ggml_tensor_overhead() + (8u << 20);
    struct ggml_init_params dip = { dec_arena, nullptr, false };
    struct ggml_context * dctx = ggml_init(dip);
    struct ggml_tensor * z = ggml_new_tensor_4d(dctx, GGML_TYPE_F32, LW, LH, LF, LC);
    {
        float * zd = (float *) z->data;
        const float inv = (sf != 0.0f) ? 1.0f / sf : 1.0f;
        for (int64_t c = 0; c < LC; c++) {
            for (int64_t f = 0; f < LF; f++) {
                const float * src = lat.data() + (size_t) (f * LC + c) * LW * LH;
                float * dst = zd + (size_t) (c * LF + f) * LW * LH;
                for (int64_t k = 0; k < LW * LH; k++) dst[k] = src[k] * inv;
            }
        }
    }

    struct ggml_tensor * px = llama_cogvideo_vae_decode(vae, dctx, z, /*chunked=*/true);
    if (!px) { fprintf(stderr, "render: VAE decode failed\n"); return 1; }
    fprintf(stderr, "render: decode done (%.1f s), result [%lld,%lld,%lld,%lld]\n",
            now_s() - t_dec0, (long long) px->ne[0], (long long) px->ne[1],
            (long long) px->ne[2], (long long) px->ne[3]);

    // ── write ──────────────────────────────────────────────────────────────
    //
    // The decoder's range is [-1, 1] (the reference's own
    // `VideoProcessor.postprocess_video` does (x/2 + 0.5).clamp(0,1)).
    const int64_t OW = px->ne[0], OH = px->ne[1], OF = px->ne[2], OC = px->ne[3];
    const float * pd = (const float *) px->data;
    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "mkdir -p '%s'", o.out.c_str());
    if (system(cmd) != 0) { fprintf(stderr, "render: could not create '%s'\n", o.out.c_str()); return 1; }

    double gmin = 1e30, gmax = -1e30, gsum = 0;
    std::vector<unsigned char> rgb((size_t) OW * OH * 3);
    for (int64_t f = 0; f < OF; f++) {
        for (int64_t y = 0; y < OH; y++) {
            for (int64_t x = 0; x < OW; x++) {
                for (int64_t c = 0; c < 3; c++) {
                    const int64_t ci = c < OC ? c : OC - 1;
                    const double v = pd[((ci * OF + f) * OH + y) * OW + x];
                    if (v < gmin) gmin = v;
                    if (v > gmax) gmax = v;
                    gsum += v;
                    double u = v * 0.5 + 0.5;
                    if (u < 0) u = 0;
                    if (u > 1) u = 1;
                    rgb[((size_t) y * OW + x) * 3 + c] = (unsigned char) (u * 255.0 + 0.5);
                }
            }
        }
        struct llama_image img = {};
        img.width = (int) OW; img.height = (int) OH; img.channels = 3;
        img.format = LLAMA_PIXEL_FORMAT_RGB;
        img.data = rgb.data();
        char p[1024];
        snprintf(p, sizeof(p), "%s/frame_%03d.png", o.out.c_str(), (int) f);
        if (!llama_image_save(p, &img, LLAMA_IMAGE_FORMAT_PNG, 100)) {
            fprintf(stderr, "render: failed to write '%s'\n", p);
            return 1;
        }
    }

    // Printed because "it produced files" and "it produced a picture" are
    // different claims. A decoder that has gone flat reports a near-zero range
    // here and the frames are grey; a saturated one clips at +-1.
    fprintf(stderr,
            "render: wrote %lld frames to %s/ -- pixel range [%.4f, %.4f], mean %.4f "
            "(a live decode is roughly [-1, 1] with a mean near 0; a flat range is a dead one)\n",
            (long long) OF, o.out.c_str(), gmin, gmax,
            gsum / (double) (OW * OH * OF * 3));
    fprintf(stderr, "render: total %.1f s\n", now_s() - t0);

    ggml_free(dctx);
    llama_cogvideo_vae_free(vae);
    return 0;
}
